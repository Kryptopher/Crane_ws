#include <SPI.h>
#if !defined(__AVR_ATmega2560__)
#error "Select Arduino Mega or Mega 2560 for this sketch"
#endif
#include <nRF24L01.h>
#include <RF24.h>

// ================= Magnetic Encoder Pins =================
// Hardware SPI bus shared with nRF24L01:
//   SCK  -> D52
//   MOSI -> D51
//   MISO -> D50
// Chip selects (one per encoder):
#define PITCH_CS 2
#define ROLL_CS  3

// 21-bit absolute encoders
const long ENCODER_CPR      = 2097152L;  // 2^21
const long ENCODER_HALF_CPR = 1048576L;  // 2^20

// MT6835 tolerates 16 MHz; 2 MHz is conservative and reliable on
// jumper wires. Datasheet timing: CPOL=1, CPHA=1 -> SPI_MODE3.
SPISettings encoderSPI(2000000, MSBFIRST, SPI_MODE3);

// The nRF24 library drives its own SPISettings internally, so the two
// devices coexist as long as every encoder access is wrapped in its own
// beginTransaction()/endTransaction() pair.

// ================= Encoder State =================
// Absolute encoders report position directly, but we are interested in
// relative swing, not absolute shaft angle. Raw angle is unwrapped into a
// continuous signed count whose origin is whatever position the encoder
// happened to be in when it was last zeroed. Whether that is 0 deg, 270 deg
// or anywhere else on the dial is irrelevant -- the origin is captured as a
// raw reference and every subsequent count is a delta from it.
long pitch_count = 0;
long roll_count  = 0;

uint32_t lastPitchRaw = 0;
uint32_t lastRollRaw  = 0;

// Encoder samples are scheduled against a fixed deadline instead of waiting
// 5 ms after the previous loop iteration. This prevents SPI/radio/serial work
// from accumulating into a slower, drifting sample clock. The timestamp is
// captured immediately before the two encoder reads and sent to the Jetson so
// USB packet batching cannot masquerade as encoder timing jitter.
// Sample period is switchable at runtime over serial so the host can choose
// the rate without a reflash: 'S' = 100 Hz (boot default, the original
// behaviour), 'F' = 200 Hz. Each command is acknowledged with a
// "# encoder_period_us=<n>" comment line, which the ROS reader ignores.
const uint32_t ENCODER_PERIOD_100HZ_US = 10000UL;
const uint32_t ENCODER_PERIOD_200HZ_US = 5000UL;
uint32_t encoder_sample_period_us = ENCODER_PERIOD_100HZ_US;
uint32_t next_encoder_sample_us = 0;
uint32_t encoder_sequence = 0;

// Both encoders share a single readiness gate. Streaming does not begin
// until both have produced a run of agreeing CRC-valid readings, so their
// origins are captured in the same pass and are trustworthy.
bool encoders_ready = false;

// Running count of CRC-failed reads per encoder, since boot. These are
// emitted as CSV columns: a count that climbs while the reported position
// stays constant means the encoder is silent, not stationary.
uint32_t pitch_crc_fails = 0;
uint32_t roll_crc_fails  = 0;

// ---- Seeding parameters ----
// The MT6835 needs time after power-up before its angle output is valid.
// Nothing is read before this many milliseconds have elapsed since boot.
// CHECK THIS AGAINST YOUR DATASHEET REVISION and raise it if in doubt --
// the observed symptom was ~60 ms of CRC failures, so 100 ms is chosen as
// a comfortable margin rather than a marginal pass.
const unsigned long ENCODER_POWERUP_MS = 100;

// The origin is only accepted after this many consecutive CRC-valid reads
// from BOTH encoders whose raw values all agree within SEED_TOLERANCE.
const uint8_t SEED_CONSECUTIVE_REQUIRED = 5;

// Agreement window, in encoder counts. 200 of 2097152 counts is ~0.034 deg,
// tight enough to reject a settling transient but loose enough to tolerate
// sensor noise and a hand resting on the joint.
const long SEED_TOLERANCE = 200;

// Spacing between seed samples. 5 x 2 ms spans ~10 ms of real time, so a
// slow drift cannot creep through by agreeing with itself instantly.
const unsigned long SEED_SAMPLE_INTERVAL_MS = 2;

// Pacing for background re-seed attempts if the power-up seed failed.
const unsigned long SEED_RETRY_MS = 250;
unsigned long last_seed_attempt_ms = 0;

// ================= IMU Gyro Conversion =================
// MPU6050 GYRO_CONFIG = 0x00 means +/-250 deg/s
// Sensitivity = 131 LSB per deg/s
const int32_t GYRO_LSB_PER_DPS = 131L;

// ================= nRF24 Receiver =================
// CE = 9, CSN = 10
RF24 radio(9, 10, 2000000); // Conservative shared-bus SPI clock
const byte address[6] = "00001";

// Protocol v2: two uint32_t metadata fields + twelve int16_t = 32 bytes.
struct MPUData {
  uint32_t sequence;
  uint32_t sample_us; // TX micros() at start of I2C acquisition, not a synchronized clock
  int16_t ax1, ay1, az1, gx1, gy1, gz1;
  int16_t ax2, ay2, az2, gx2, gy2, gz2;
};

static_assert(sizeof(MPUData) == 32, "RF packet must be 32 bytes");
MPUData data;

bool radio_ok = false;
uint8_t radio_error = 0; // 1=begin failed, 2=data rate rejected, 3=readback mismatch
bool packet_seen = false;

unsigned long last_packet_ms = 0;
unsigned long last_radio_attempt_ms = 0;
unsigned long last_radio_health_ms = 0;
uint32_t radio_attempts = 0;
uint32_t packets_received = 0;
const unsigned long RADIO_RECOVER_MS = 2000;

// Retry initial failures and fully restore configuration after prolonged silence.
bool initializeRadio() {
  last_radio_attempt_ms = millis();
  ++radio_attempts;
  digitalWrite(PITCH_CS, HIGH);
  digitalWrite(ROLL_CS, HIGH);
  digitalWrite(9, LOW);
  packet_seen = false;
  radio_ok = false;
  radio_error = 1;
  if (!radio.begin()) return false;
  radio.stopListening();
  radio.setAddressWidth(5);
  radio.setChannel(100);
  radio_error = 2;
  if (!radio.setDataRate(RF24_1MBPS)) return false;
  radio.setPALevel(RF24_PA_LOW);
  radio.setRetries(1, 1); // 500 us retry delay, one retry; prefer a fresh next sample
  radio.setCRCLength(RF24_CRC_16);
  radio.setAutoAck(true);
  radio.disableDynamicPayloads();
  radio.setPayloadSize(sizeof(MPUData));
  radio.openReadingPipe(0, address);
  radio.flush_rx();
  radio.flush_tx();
  radio_error = 3;
  radio_ok = radio.isChipConnected() && radio.getChannel() == 100 &&
             radio.getDataRate() == RF24_1MBPS &&
             radio.getPayloadSize() == sizeof(MPUData) &&
             radio.getCRCLength() == RF24_CRC_16;
  if (radio_ok) { radio_error = 0; radio.startListening(); }
  return radio_ok;
}

// Only printed on '?' request; normal output is the updated Jetson reader's 16-field CSV.
void printRadioStatus() {
  Serial.print(F("# radio_ok=")); Serial.print(radio_ok);
  Serial.print(F(" init_error=")); Serial.print(radio_error);
  Serial.print(F(" init_attempts=")); Serial.print(radio_attempts);
  Serial.print(F(" packets_received=")); Serial.print(packets_received);
  Serial.print(F(" packet_age_ms="));
  if (packet_seen) Serial.print(millis() - last_packet_ms);
  else Serial.print(F("nan"));
  Serial.print(F(" sequence=")); Serial.print(data.sequence);
  Serial.println(F(" channel=100 rate_kbps=1000 payload=32"));
}

const unsigned long IMU_STALE_MS = 20; // Four missed 200 Hz periods
uint32_t rx_packet_us = 0;
uint32_t sequence_gaps = 0;
uint32_t last_sequence = 0;
bool have_sequence = false;

// ================= Encoder Read =================
// CRC-8, polynomial 0x07, initial value 0x00 (MT6835 burst-read checksum).
uint8_t crc8(const uint8_t *buf, uint8_t len) {
  uint8_t crc = 0x00;

  for (uint8_t i = 0; i < len; i++) {
    crc ^= buf[i];

    for (uint8_t bit = 0; bit < 8; bit++) {
      if (crc & 0x80) {
        crc = (uint8_t)((crc << 1) ^ 0x07);
      } else {
        crc <<= 1;
      }
    }
  }

  return crc;
}

// Reads one encoder. Returns true on a CRC-valid read and writes the
// 21-bit angle to *raw_out. On failure the caller keeps the last good
// value rather than injecting a bogus jump into the count.
//
// MT6835 burst angle read: command nibble 0xA, 12-bit start address
// 0x003, then clock out ANGLE[20:13], ANGLE[12:5], ANGLE[4:0]+status,
// then the CRC byte.
// fail_counter may be NULL; when supplied it is incremented on every read
// whose CRC does not check out.
bool readEncoderRaw(uint8_t cs_pin, uint32_t *raw_out, uint32_t *fail_counter) {
  uint8_t rx[4];

  SPI.beginTransaction(encoderSPI);
  digitalWrite(cs_pin, LOW);

  SPI.transfer(0xA0);  // command 0xA | address high nibble (0x003 >> 8)
  SPI.transfer(0x03);  // address low byte

  rx[0] = SPI.transfer(0x00);  // 0x003: ANGLE[20:13]
  rx[1] = SPI.transfer(0x00);  // 0x004: ANGLE[12:5]
  rx[2] = SPI.transfer(0x00);  // 0x005: ANGLE[4:0] << 3 | status
  rx[3] = SPI.transfer(0x00);  // CRC over the three bytes above

  digitalWrite(cs_pin, HIGH);
  SPI.endTransaction();

  if (crc8(rx, 3) != rx[3]) {
    if (fail_counter != NULL && *fail_counter < 0xFFFFFFFFUL) {
      (*fail_counter)++;  // saturates rather than wrapping to zero
    }

    return false;
  }

  uint32_t angle = ((uint32_t)rx[0] << 13) |
                   ((uint32_t)rx[1] << 5)  |
                   ((uint32_t)(rx[2] >> 3));

  *raw_out = angle & 0x1FFFFF;  // mask to 21 bits
  return true;
}

// Unwraps a raw absolute angle into a continuous count. Any apparent jump
// larger than half a revolution is treated as a wrap in the shorter
// direction, which is correct as long as the joint moves less than half a
// turn between samples (at 100 Hz that is ~30000 rpm of headroom).
void updateCount(uint32_t raw, uint32_t *last_raw, long *count) {
  long delta = (long)raw - (long)(*last_raw);

  if (delta > ENCODER_HALF_CPR) {
    delta -= ENCODER_CPR;
  } else if (delta < -ENCODER_HALF_CPR) {
    delta += ENCODER_CPR;
  }

  *count += delta;
  *last_raw = raw;
}

void updateEncoders() {
  uint32_t raw;

  if (readEncoderRaw(PITCH_CS, &raw, &pitch_crc_fails)) {
    updateCount(raw, &lastPitchRaw, &pitch_count);
  }

  if (readEncoderRaw(ROLL_CS, &raw, &roll_crc_fails)) {
    updateCount(raw, &lastRollRaw, &roll_count);
  }
}

// Captures the current physical position as the new origin for BOTH axes.
// Both encoders are read back to back inside one call and the counts are
// cleared together, so neither axis carries residual swing from before the
// reset. Returns false if either read failed, in which case nothing is
// changed -- a half-applied reset would be worse than none.
// Shortest signed distance between two raw angles, accounting for the
// wrap at 0/2^21. Needed so a joint sitting right on the wrap boundary
// does not look like it is jumping a full revolution between samples.
long rawDistance(uint32_t a, uint32_t b) {
  long d = (long)a - (long)b;

  if (d > ENCODER_HALF_CPR) {
    d -= ENCODER_CPR;
  } else if (d < -ENCODER_HALF_CPR) {
    d += ENCODER_CPR;
  }

  return d;
}

// Reads both encoders once. Returns true only if BOTH reads pass CRC, and
// writes the raw angles out. Does not touch any state.
bool readBothRaw(uint32_t *pitch_raw, uint32_t *roll_raw) {
  if (!readEncoderRaw(PITCH_CS, pitch_raw, &pitch_crc_fails)) {
    return false;
  }

  if (!readEncoderRaw(ROLL_CS, roll_raw, &roll_crc_fails)) {
    return false;
  }

  return true;
}

// Captures the current physical position as the new origin for BOTH axes,
// but only once the encoders have proved themselves: SEED_CONSECUTIVE_REQUIRED
// back-to-back passes in which both encoders pass CRC and both raw angles
// stay within SEED_TOLERANCE of the first pass in the run. Any CRC failure
// or any excursion outside the tolerance window resets the run to zero.
//
// This is what stops a settling transient from being latched as the origin.
// The old code accepted the first CRC-valid read, which on a cold start is
// often a value the sensor is still walking away from; the count then
// absorbed that walk as if it were real motion (the observed ~960k/~1017k
// single-sample jumps, below ENCODER_HALF_CPR and so not seen as wraps).
//
// Returns false on timeout, in which case nothing is changed -- a
// half-applied reset would be worse than none.
bool zeroEncoders(unsigned long timeout_ms) {
  unsigned long start = millis();

  uint32_t ref_pitch = 0, ref_roll = 0;
  uint32_t pitch_raw, roll_raw;
  uint8_t agree_count = 0;

  while (millis() - start < timeout_ms) {
    if (readBothRaw(&pitch_raw, &roll_raw)) {
      if (agree_count == 0) {
        // First sample of a candidate run becomes the reference.
        ref_pitch = pitch_raw;
        ref_roll  = roll_raw;
        agree_count = 1;
      } else if (labs(rawDistance(pitch_raw, ref_pitch)) <= SEED_TOLERANCE &&
                 labs(rawDistance(roll_raw,  ref_roll))  <= SEED_TOLERANCE) {
        agree_count++;
      } else {
        // Still moving or still settling. Restart the run using the newest
        // sample as the reference rather than discarding it outright.
        ref_pitch = pitch_raw;
        ref_roll  = roll_raw;
        agree_count = 1;
      }

      if (agree_count >= SEED_CONSECUTIVE_REQUIRED) {
        // Seed from the most recent sample, not the reference: it is the
        // freshest, and by construction it is within tolerance of the rest.
        lastPitchRaw = pitch_raw;
        lastRollRaw  = roll_raw;

        pitch_count = 0;
        roll_count  = 0;

        return true;
      }
    } else {
      agree_count = 0;  // a bad read breaks the run
    }

    delay(SEED_SAMPLE_INTERVAL_MS);
  }

  return false;
}

// First seed after power-up. Holds off until the MT6835's settling time has
// elapsed *since boot* before touching the bus at all, then requires the
// corroborated run above. timeout_ms bounds the corroboration phase only.
bool seedEncoders(unsigned long timeout_ms) {
  while (millis() < ENCODER_POWERUP_MS) {
    delay(1);
  }

  return zeroEncoders(timeout_ms);
}

void printGyroDpsOrNan(bool valid, int16_t raw_gyro) {
  if (!valid) {
    Serial.print("nan");
    return;
  }

  // Avoid six costly AVR floating-point conversions on every telemetry row.
  // The +/-250 dps MPU6050 setting resolves only 1/131 = 0.00763 dps, so
  // three decimal places retain all sensor information. Calculate and print
  // signed milli-degrees/second using integer arithmetic.
  int32_t numerator = (int32_t)raw_gyro * 1000L;
  numerator += numerator >= 0 ? 65L : -65L;  // nearest, not truncated
  int32_t milli_dps = numerator / GYRO_LSB_PER_DPS;
  if (milli_dps < 0) {
    Serial.print('-');
    milli_dps = -milli_dps;
  }
  Serial.print(milli_dps / 1000L);
  Serial.print('.');
  uint16_t fraction = (uint16_t)(milli_dps % 1000L);
  if (fraction < 100) Serial.print('0');
  if (fraction < 10) Serial.print('0');
  Serial.print(fraction);
}

// ================= Setup =================
void setup() {
  // Important: this must match ROS config.
  Serial.begin(500000);

  memset(&data, 0, sizeof(data));

  // Deassert both encoder chip selects before the bus comes up, so neither
  // device is listening while the nRF24 is initialised.
  pinMode(PITCH_CS, OUTPUT);
  pinMode(ROLL_CS, OUTPUT);
  digitalWrite(PITCH_CS, HIGH);
  digitalWrite(ROLL_CS, HIGH);

  pinMode(9, OUTPUT);
  digitalWrite(9, LOW);
  pinMode(10, OUTPUT);
  digitalWrite(10, HIGH);
  // Mega hardware SS must stay an OUTPUT for SPI master operation.
  digitalWrite(53, HIGH);
  pinMode(53, OUTPUT);
  SPI.begin();
  initializeRadio();

  // Header first, so the consumer knows the schema even if seeding stalls.
  // 18 fields: legacy 13, IMU transport metadata, then encoder sequence and
  // the Mega micros() timestamp captured at encoder acquisition.
  Serial.println("time_ms,pitch_count,roll_count,gx1_dps,gy1_dps,gz1_dps,gx2_dps,gy2_dps,gz2_dps,packet_age_ms,packet_seen,pitch_crc_fails,roll_crc_fails,imu_sequence,tx_sample_us,rx_packet_us,encoder_sequence,encoder_sample_us");

  // Establish the shared origin. Nothing is streamed until this succeeds,
  // so the first CSV row emitted always has both axes at zero -- and that
  // zero now corresponds to a position the sensor has actually held still
  // at, not to whatever it happened to report mid-settle.
  encoders_ready = seedEncoders(1000);
  if (radio_ok) radio.flush_rx(); // Discard packets queued during blocking seeding.
  packet_seen = false;

  if (!encoders_ready) {
    Serial.println("# encoder seed failed - check wiring and CS pins");
  }

  next_encoder_sample_us = micros();
}

// ================= Loop =================
void loop() {
  // Re-zero on demand: send 'z' over the serial link to make the current
  // position the new origin for both axes.
  while (Serial.available()) {
    char c = Serial.read();

    if (c == '?') printRadioStatus();

    if (c == 'F' || c == 'S') {
      encoder_sample_period_us =
          (c == 'F') ? ENCODER_PERIOD_200HZ_US : ENCODER_PERIOD_100HZ_US;
      next_encoder_sample_us = micros();
      Serial.print(F("# encoder_period_us="));
      Serial.println(encoder_sample_period_us);
    }

    if (c == 'z' || c == 'Z') {
      // Same corroboration requirement as the power-up seed: a manual
      // re-zero taken while the joint is still swinging is just as wrong
      // as a re-zero taken mid-settle.
      bool zero_ok = zeroEncoders(200);
      if (radio_ok) radio.flush_rx();
      packet_seen = false;
      if (zero_ok) {
        encoders_ready = true;
      } else {
        Serial.println("# re-zero rejected - readings did not settle");
      }
    }
  }

  // If the encoders never seeded, keep retrying in the background rather
  // than streaming counts against an origin that was never established.
  // Short timeout and a retry interval so this cannot monopolise the loop.
  if (!encoders_ready && millis() - last_seed_attempt_ms >= SEED_RETRY_MS) {
    last_seed_attempt_ms = millis();

    encoders_ready = zeroEncoders(50);
    if (radio_ok) radio.flush_rx();
    packet_seen = false;
  }

  unsigned long radio_now = millis();
  if (radio_ok && radio_now - last_radio_health_ms >= 1000) {
    last_radio_health_ms = radio_now;
    radio_ok = radio.isChipConnected() && radio.getChannel() == 100 &&
               radio.getDataRate() == RF24_1MBPS &&
               radio.getPayloadSize() == sizeof(MPUData) &&
               radio.getCRCLength() == RF24_CRC_16;
  }
  if (radio_ok) {
    // Bound work per pass so radio traffic cannot starve the encoders.
    for (uint8_t n = 0; n < 3 && radio.available(); ++n) {
      radio.read(&data, sizeof(data));
      if (have_sequence) {
        uint32_t step = data.sequence - last_sequence;
        if (step > 0 && step < 0x80000000UL) sequence_gaps += step - 1;
      }
      last_sequence = data.sequence;
      have_sequence = true;
      rx_packet_us = micros();
      packet_seen = true;
      last_packet_ms = millis();
      ++packets_received;
    }
  }
  radio_now = millis();
  if ((!radio_ok || !packet_seen || radio_now - last_packet_ms >= RADIO_RECOVER_MS) &&
      radio_now - last_radio_attempt_ms >= RADIO_RECOVER_MS) {
    initializeRadio();
  }

  // Sample and print at the selected rate; never catch up by replaying old samples.
  // No CSV rows are emitted until the origin has been established, so a
  // consumer never sees counts referenced to an origin that does not exist.
  uint32_t scheduler_now_us = micros();
  if (encoders_ready &&
      (int32_t)(scheduler_now_us - next_encoder_sample_us) >= 0) {
    // This is the timestamp of the physical encoder acquisition, not of the
    // later USB write. Pitch is read first and roll immediately afterward.
    uint32_t encoder_sample_us = micros();

    next_encoder_sample_us += encoder_sample_period_us;
    // If some blocking operation made us miss a complete period, resume from
    // now. Do not emit a burst of duplicated/catch-up samples.
    if ((int32_t)(encoder_sample_us - next_encoder_sample_us) >= 0) {
      next_encoder_sample_us = encoder_sample_us + encoder_sample_period_us;
    }

    updateEncoders();

    // No ISRs touch these any more, so no critical section is needed.
    long p = pitch_count;
    long r = roll_count;

    // Keep the legacy millisecond clock for radio packet-age arithmetic.
    // encoder_sample_us below is the precise acquisition timestamp.
    unsigned long now = millis();
    uint32_t this_encoder_sequence = encoder_sequence++;

    bool imu_valid = false;
    unsigned long packet_age_ms = 0;

    if (radio_ok && packet_seen) {
      packet_age_ms = now - last_packet_ms;

      if (packet_age_ms <= IMU_STALE_MS) {
        imu_valid = true;
      }
    }

    Serial.print(now);
    Serial.print(",");
    Serial.print(p);
    Serial.print(",");
    Serial.print(r);
    Serial.print(",");

    // IMU 1 gyro only, in deg/s
    printGyroDpsOrNan(imu_valid, data.gx1); Serial.print(",");
    printGyroDpsOrNan(imu_valid, data.gy1); Serial.print(",");
    printGyroDpsOrNan(imu_valid, data.gz1); Serial.print(",");

    // IMU 2 gyro only, in deg/s
    printGyroDpsOrNan(imu_valid, data.gx2); Serial.print(",");
    printGyroDpsOrNan(imu_valid, data.gy2); Serial.print(",");
    printGyroDpsOrNan(imu_valid, data.gz2); Serial.print(",");

    if (imu_valid) {
      Serial.print(packet_age_ms);
    } else {
      Serial.print("nan");
    }

    Serial.print(",");
    // Legacy column name packet_seen means packet FRESH, not ever seen.
    Serial.print(imu_valid ? 1 : 0);

    // Observability: cumulative CRC failures since boot, per encoder. If
    // these climb while pitch_count/roll_count stay put, the count is
    // frozen because reads are failing -- not because the joint is still.
    Serial.print(",");
    Serial.print(pitch_crc_fails);
    Serial.print(",");
    Serial.print(roll_crc_fails);
    Serial.print(","); Serial.print(data.sequence);
    Serial.print(","); Serial.print(data.sample_us);
    Serial.print(","); Serial.print(rx_packet_us);
    Serial.print(","); Serial.print(this_encoder_sequence);
    Serial.print(","); Serial.println(encoder_sample_us);
  }
}
