#!/usr/bin/env python3
"""
encoder_serial_node — Arduino payload encoder bridge.

pitch_count/roll_count are the 21-bit magnetic encoders' absolute shaft
readings, so they wrap: the firmware reports them sign-extended into
[-counts_per_rev/2, +counts_per_rev/2), and a swing across that boundary makes
the reported count step by a full revolution. This node unwraps them (see
`unwrap_counts`) before applying its own software origin and rescaling to
degrees, so everything published downstream is continuous.

Reads lines from USB serial, either the original encoder-only format:
  millis,pitch_count,roll_count

or the current encoder+gyro(dps)+radio-status format:
  millis,pitch_count,roll_count,gx1_dps,gy1_dps,gz1_dps,gx2_dps,gy2_dps,gz2_dps,packet_age_ms,packet_seen

or that same format with two trailing CRC-fail counters (not currently
surfaced downstream, just tolerated so the line still parses):
  millis,pitch_count,roll_count,gx1_dps,gy1_dps,gz1_dps,gx2_dps,gy2_dps,gz2_dps,packet_age_ms,packet_seen,pitch_crc_fails,roll_crc_fails

or the legacy encoder+IMU(accel+gyro raw counts)[+radio-status] format, kept for
backward compatibility (accel/gyro here are raw counts, not dps — imu*_dps
fields are published as NaN for these lines since there's no known conversion
factor from raw counts to dps):
  millis,pitch_count,roll_count,ax1,ay1,az1,gx1,gy1,gz1,ax2,ay2,az2,gx2,gy2,gz2[,packet_age_ms,packet_seen]

Also accepts 16 columns: the 13-field format plus imu_sequence, tx_sample_us,
rx_packet_us; these are published on /payload/imu_transport. The current Mega
firmware adds encoder_sequence and encoder_sample_us as columns 17--18. The
encoder clock is unwrapped and anchored to host monotonic time so derivatives
use acquisition timing rather than jittery USB arrival timing. The clocks are
unsynchronized; IMU timestamp differences are NOT absolute latency measures.

Publishes the existing dashboard/logger-compatible topics:
  /payload/pose_e
  /payload/pose_e_rel
  /payload/encoder/diagnostics
"""

from __future__ import annotations

import math
import glob
import os
import threading
import time
from collections import deque
from typing import Optional, Tuple

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
qos_profile_sensor_data = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)
from rcl_interfaces.msg import SetParametersResult
from std_msgs.msg import Float64MultiArray, MultiArrayDimension
from std_srvs.srv import Trigger

try:
  import serial
except ImportError:  # pragma: no cover - runtime dependency on Jetson
  serial = None


POSE_E_FIELDS = ('time', 'pitch_deg', 'roll_deg', 'pitch_count', 'roll_count')
POSE_E_REL_FIELDS = (
  'time', 'pitch_deg', 'roll_deg',
  'x_rel_m', 'y_rel_m', 'z_rel_m',
  'vx_rel_m_s', 'vy_rel_m_s', 'vz_rel_m_s',
  'vx_rel_raw_m_s', 'vy_rel_raw_m_s', 'vz_rel_raw_m_s',
  'sample_age_ms',
)
IMU_RAW_FIELDS = (
  'time',
  'arduino_ms',
  'imu1_gx_dps',
  'imu1_gy_dps',
  'imu1_gz_dps',
  'imu2_gx_dps',
  'imu2_gy_dps',
  'imu2_gz_dps',
  'packet_age_ms',
  'packet_seen',
)
DIAG_FIELDS = (
  'time',
  'arduino_ms',
  'pitch_raw',
  'roll_raw',
  'pitch_count',
  'roll_count',
  'imu1_gx_dps',
  'imu1_gy_dps',
  'imu1_gz_dps',
  'imu2_gx_dps',
  'imu2_gy_dps',
  'imu2_gz_dps',
  'packet_age_ms',
  'packet_seen',
  'serial_lines',
  'parse_errors',
  'stale',
  'wrap_events',
  'sample_age_ms',
  'encoder_sequence',
  'encoder_sample_us',
  'device_timestamp_active',
  'dropped_queued_samples',
  'device_period_us',
)


class EncoderSerialNode(Node):
  def __init__(self):
    super().__init__('encoder_serial_node')

    self.declare_parameter('serial_port', '/dev/ttyACM0')
    self.declare_parameter('baud', 500000)
    self.declare_parameter('publish_rate_hz', 100.0)
    self.declare_parameter('zero_on_start', True)
    self.declare_parameter('counts_per_rev', 2097152)
    self.declare_parameter('unwrap_counts', True)
    self.declare_parameter('invert_pitch', False)
    self.declare_parameter('invert_roll', False)
    self.declare_parameter('rope_length_m', 1.20)
    self.declare_parameter('rel_vel_ema_alpha', 0.35)
    self.declare_parameter('rel_vel_min_dt_s', 0.003)
    self.declare_parameter('rel_sign_x', 1.0)
    self.declare_parameter('rel_sign_y', 1.0)
    self.declare_parameter('stale_timeout_s', 0.025)
    # Publish every serial sample as soon as it is parsed, instead of the newest
    # one per publish_rate_hz timer tick. The timer then only runs at 10 Hz for
    # diagnostics and stale-link handling.
    self.declare_parameter('publish_on_sample', False)
    # Ask the Mega for a sample rate (needs the rate-switchable firmware in
    # ops/payload_encoder_firmware): 0 = leave it at its boot default
    # (100 Hz), 100 or 200 = command that rate and re-send until the
    # measured device sample period matches.
    self.declare_parameter('device_rate_hz', 0.0)
    # rel_vel_ema_alpha is a per-sample weight, so its time constant scales
    # with the sample period. With a reference dt > 0 the weight is rescaled
    # per sample to keep the time constant it has at that dt
    # (alpha_eff = 1 - (1 - alpha)^(dt / ref_dt)). 0 = constant weight.
    self.declare_parameter('rel_vel_ema_ref_dt_s', 0.0)

    self._configured_port = str(self.get_parameter('serial_port').value)
    # Provisional; _open_serial_with_retry() picks and verifies the real port.
    self._port = self._configured_port
    self._baud = int(self.get_parameter('baud').value)
    publish_hz = float(self.get_parameter('publish_rate_hz').value)
    self._publish_hz = max(5.0, min(publish_hz, 200.0))
    self._zero_on_start = bool(self.get_parameter('zero_on_start').value)
    self._counts_per_rev = max(1, int(self.get_parameter('counts_per_rev').value))
    self._deg_per_count = 360.0 / self._counts_per_rev
    self._unwrap_counts = (
      bool(self.get_parameter('unwrap_counts').value) and self._counts_per_rev > 1)
    self._invert_pitch = bool(self.get_parameter('invert_pitch').value)
    self._invert_roll = bool(self.get_parameter('invert_roll').value)
    self._rope_length_m = max(0.05, float(self.get_parameter('rope_length_m').value))
    self._rel_vel_alpha = max(
      0.0, min(float(self.get_parameter('rel_vel_ema_alpha').value), 1.0))
    self._rel_vel_min_dt_s = max(
      1e-4, float(self.get_parameter('rel_vel_min_dt_s').value))
    self._rel_sign_x = (
      1.0 if float(self.get_parameter('rel_sign_x').value) >= 0.0 else -1.0)
    self._rel_sign_y = (
      1.0 if float(self.get_parameter('rel_sign_y').value) >= 0.0 else -1.0)
    self._stale_timeout_s = max(
      0.005, float(self.get_parameter('stale_timeout_s').value))
    rate = float(self.get_parameter('device_rate_hz').value)
    if rate not in (0.0, 100.0, 200.0):
      raise ValueError('device_rate_hz must be 0, 100 or 200')
    self._device_rate_hz = rate
    self._device_rate_cmd = {100.0: b'S', 200.0: b'F'}.get(rate)
    self._device_rate_sent_mono = 0.0
    self._device_rate_confirmed = False
    self._device_period_us = float('nan')
    self._rel_vel_ref_dt_s = max(
      0.0, float(self.get_parameter('rel_vel_ema_ref_dt_s').value))

    self._lock = threading.Lock()
    self._stop = threading.Event()
    self._ser = None
    self._arduino_ms = 0
    self._pitch_raw = 0
    self._roll_raw = 0
    # Last count exactly as the firmware reported it (still wrapped), used to
    # accumulate self._pitch_raw / self._roll_raw as continuous values.
    self._pitch_wrapped: Optional[int] = None
    self._roll_wrapped: Optional[int] = None
    self._wrap_events = 0
    self._transport = [float('nan')] * 3
    self._encoder_sequence = float('nan')
    self._encoder_sample_us = float('nan')
    self._device_timestamp_active = False
    self._device_prev_sequence: Optional[int] = None
    self._device_prev_raw_us: Optional[int] = None
    self._device_unwrapped_us = 0
    self._device_anchor_us = 0
    self._device_anchor_mono = 0.0
    self._device_clock_pll_gain = 0.002
    self._device_clock_max_correction_s = 50e-6
    self._serial_pending = b''
    self._gyro_dps = [float('nan')] * 6
    self._packet_age_ms = float('nan')
    self._packet_seen = float('nan')
    self._pitch_zero: Optional[int] = None
    self._roll_zero: Optional[int] = None
    self._last_rx_mono = 0.0
    self._last_sample_mono = 0.0
    self._serial_lines = 0
    self._parse_errors = 0
    # One-shot: report which serial format the Arduino is actually sending, so
    # a missing IMU can be told apart from an IMU whose fields are discarded.
    self._logged_serial_format = False
    self._prev_rel_t: Optional[float] = None
    self._prev_rel_pos: Optional[Tuple[float, float, float]] = None
    self._prev_rel_vel: Optional[Tuple[float, float, float]] = None
    self._last_raw_rel_vel: Optional[Tuple[float, float, float]] = None
    # The serial reader and ROS publisher both run at approximately 100 Hz.
    # A single "latest sample" slot loses packets whenever their independent
    # clocks cross. Keep a short FIFO so the ROS timer can catch up on the next
    # tick without publishing a stale sample as current data.
    self._sample_queue = deque(maxlen=max(32, int(2.0 * self._publish_hz)))
    self._dropped_queued_samples = 0
    self._publish_tick_count = 0
    self._t0 = time.monotonic()

    self.pub = self.create_publisher(
      Float64MultiArray, '/payload/pose_e', qos_profile_sensor_data)
    self.pub_rel = self.create_publisher(
      Float64MultiArray, '/payload/pose_e_rel', qos_profile_sensor_data)
    self.pub_imu = self.create_publisher(
      Float64MultiArray, '/payload/imu_raw', qos_profile_sensor_data)
    self.pub_transport = self.create_publisher(
      Float64MultiArray, '/payload/imu_transport', qos_profile_sensor_data)
    self.pub_diag = self.create_publisher(
      Float64MultiArray, '/payload/encoder/diagnostics', qos_profile_sensor_data)
    self.create_service(
      Trigger, '/payload/encoder/reset_origin', self._on_reset_origin)
    self.add_on_set_parameters_callback(self._on_set_parameters)

    if serial is None:
      raise RuntimeError('python3-serial/pyserial is not installed')

    self._ser = self._open_serial_with_retry()
    self._publish_on_sample = bool(self.get_parameter('publish_on_sample').value)
    # _publish runs on the reader thread (publish_on_sample) and on the timer;
    # it carries relative-velocity filter state, so one call at a time.
    self._publish_lock = threading.Lock()
    self._reader = threading.Thread(target=self._read_loop, daemon=True)
    self._reader.start()
    timer_hz = 10.0 if self._publish_on_sample else self._publish_hz
    self._timer = self.create_timer(1.0 / timer_hz, self._publish)

    self.get_logger().info(
      f'Arduino encoder serial ready port={self._port} baud={self._baud} '
      + (' publishing every sample as it arrives,'
         if self._publish_on_sample else f' @ {self._publish_hz:.1f} Hz')
      + f' deg/count={self._deg_per_count:.6f} '
      f'({self._counts_per_rev} counts/rev, '
      f'unwrap={"on" if self._unwrap_counts else "off"}, '
      f'L={self._rope_length_m:.2f} m)')

  @staticmethod
  def _looks_like_encoder_line(line: str) -> bool:
    """True if a serial line has the encoder CSV shape (millis + counts + ...)."""
    line = line.strip()
    if not line or line.startswith('#') or line.lower().startswith('time_ms,'):
      return False
    parts = line.split(',')
    if len(parts) not in (3, 11, 13, 15, 16, 17, 18):
      return False
    try:
      float(parts[0])
      float(parts[1])
      float(parts[2])
    except ValueError:
      return False
    return True

  def _port_speaks_encoder(self, ser, probe_s: float = 1.5) -> bool:
    """Read briefly and check the stream is the encoder protocol, not another
    serial device found by the port scan."""
    try:
      ser.reset_input_buffer()
    except Exception:
      pass
    deadline = time.monotonic() + probe_s
    saw_any = False
    while time.monotonic() < deadline:
      try:
        raw = ser.readline()
      except Exception:
        return False
      if not raw:
        continue
      saw_any = True
      if self._looks_like_encoder_line(raw.decode('ascii', errors='ignore')):
        return True
    # No traffic at all → can't tell; let the caller keep this port and retry.
    return not saw_any

  def _candidate_ports(self) -> list:
    if os.path.exists(self._configured_port):
      ordered = [self._configured_port]
    else:
      ordered = []
    for pattern in (
      '/dev/serial/by-id/*', '/dev/serial/by-path/*',
      '/dev/ttyUSB*', '/dev/ttyACM*',
    ):
      for path in sorted(glob.glob(pattern)):
        if path not in ordered and os.path.exists(path):
          ordered.append(path)
    return ordered

  def _open_serial_with_retry(self):
    deadline = time.monotonic() + 12.0
    last_exc: Exception | None = None
    last_port = self._configured_port
    while time.monotonic() < deadline:
      candidates = self._candidate_ports()
      if not candidates:
        self.get_logger().warning(
          f'No serial ports match {self._configured_port}; waiting')
        time.sleep(0.5)
        continue
      for port in candidates:
        last_port = port
        try:
          ser = serial.Serial(port, self._baud, timeout=0.1)
        except Exception as exc:
          last_exc = exc
          continue
        # Reject a wrong-but-openable device (a second CH340 running some other
        # firmware) unless it is the only thing we can try.
        if len(candidates) > 1 and not self._port_speaks_encoder(ser):
          self.get_logger().warning(
            f'{port} opened but did not produce encoder-format lines; '
            'trying the next candidate')
          ser.close()
          continue
        if port != self._configured_port:
          self.get_logger().warning(
            f'Configured serial port {self._configured_port} unavailable; '
            f'using {port} (verified encoder stream)')
        self._port = port
        return ser
      time.sleep(0.5)

    if last_exc is not None:
      raise RuntimeError(
        f'could not open encoder serial port {self._configured_port} '
        f'(last tried {last_port}) after 12s: {last_exc}')
    raise RuntimeError(
      f'could not find an encoder serial port matching {self._configured_port} '
      'after 12s')

  def _on_set_parameters(self, params):
    for param in params:
      if param.name == 'rope_length_m':
        value = float(param.value)
        if value < 0.05:
          return SetParametersResult(
            successful=False,
            reason='rope_length_m must be >= 0.05 m',
          )
        self._rope_length_m = value
        self.get_logger().info(f'rope_length_m updated to {value:.3f} m')
      elif param.name == 'rel_sign_x':
        self._rel_sign_x = 1.0 if float(param.value) >= 0.0 else -1.0
      elif param.name == 'rel_sign_y':
        self._rel_sign_y = 1.0 if float(param.value) >= 0.0 else -1.0
    return SetParametersResult(successful=True)

  def _read_loop(self):
    while not self._stop.is_set():
      try:
        # Drop excessive backlog rather than assigning old data a fresh timestamp.
        waiting = self._ser.in_waiting
        if waiting > 4096:
          self._ser.reset_input_buffer()
          self._serial_pending = b''
          with self._lock:
            self._last_rx_mono = 0.0
            self._last_sample_mono = 0.0
          continue
        # Process exactly one complete row per pass. readline() returns
        # immediately while the OS buffer contains rows, so bursts are drained
        # without silently keeping only the last row in a USB batch.
        raw = self._ser.readline()
      except Exception as exc:
        self.get_logger().warning(f'Serial read failed: {exc}')
        time.sleep(0.25)
        continue
      if not raw:
        continue
      try:
        line = raw.decode('ascii', errors='ignore').strip()
        if not line or line.startswith('#') or line.lower().startswith('time_ms,'):
          continue
        parts = line.split(',')
        if len(parts) not in (3, 11, 13, 15, 16, 17, 18):
          raise ValueError(
            'expected 3, 11, 13, 15, 16, 17, or 18 comma-separated fields')
        transport = (
          [float(v) for v in parts[13:16]]
          if len(parts) in (16, 18) else [float('nan')] * 3)
        encoder_sequence = float(parts[16]) if len(parts) == 18 else float('nan')
        encoder_sample_us = float(parts[17]) if len(parts) == 18 else float('nan')
        arduino_ms = float(parts[0])
        pitch_raw = int(float(parts[1]))
        roll_raw = int(float(parts[2]))
        if len(parts) in (11, 13, 16, 18):
          # 13-field format appends pitch_crc_fails,roll_crc_fails, which
          # this node doesn't currently surface downstream.
          gyro_dps = [float(value) for value in parts[3:9]]
          packet_age_ms = float(parts[9])
          packet_seen = float(parts[10])
        else:
          # Legacy accel+gyro raw-count format (or encoder-only): no dps
          # reading available.
          gyro_dps = [float('nan')] * 6
          packet_age_ms = float(parts[15]) if len(parts) >= 17 else float('nan')
          packet_seen = float(parts[16]) if len(parts) >= 17 else float('nan')
      except Exception:
        with self._lock:
          self._parse_errors += 1
        continue

      if not self._logged_serial_format:
        self._logged_serial_format = True
        shape = {
          3: 'encoder only -- firmware sends no IMU fields',
          11: 'encoder + gyro(dps) + radio status',
          13: 'encoder + gyro(dps) + radio status + CRC counters',
          16: 'encoder + gyro + CRC + sequence/timestamps',
          18: 'encoder + gyro + CRC + IMU transport + encoder acquisition timestamp',
          15: 'legacy encoder + IMU raw counts (dps discarded: no scale factor)',
          17: 'legacy encoder + IMU raw counts + radio status '
              '(dps discarded: no scale factor)',
        }.get(len(parts), 'unrecognised')
        gyro_state = (
          'gyro fields are NaN' if all(value != value for value in gyro_dps)
          else 'gyro fields carry values')
        self.get_logger().info(
          f'Serial format: {len(parts)} fields -- {shape}; {gyro_state}; '
          f'packet_seen={packet_seen}')
        self.get_logger().info(f'First parsed line: {line}')

      rx_mono = time.monotonic()
      sample_mono = self._map_device_sample_time(
        encoder_sequence, encoder_sample_us, rx_mono)

      with self._lock:
        self._arduino_ms = arduino_ms
        self._pitch_raw, self._roll_raw = self._unwrap_locked(pitch_raw, roll_raw)
        self._pitch_wrapped = pitch_raw
        self._roll_wrapped = roll_raw
        self._transport = transport
        self._encoder_sequence = encoder_sequence
        self._encoder_sample_us = encoder_sample_us
        self._gyro_dps = gyro_dps
        self._packet_age_ms = packet_age_ms
        self._packet_seen = packet_seen
        if self._zero_on_start and self._pitch_zero is None:
          self._pitch_zero = self._pitch_raw
          self._roll_zero = self._roll_raw
        self._last_rx_mono = rx_mono
        self._last_sample_mono = sample_mono
        self._serial_lines += 1
        pitch, roll = self._relative_counts_locked()
        self._sample_queue.append((
          self._arduino_ms,
          pitch,
          roll,
          list(self._transport),
          list(self._gyro_dps),
          self._packet_age_ms,
          self._packet_seen,
          sample_mono,
          rx_mono,
          self._serial_lines,
        ))
      self._service_device_rate(rx_mono)
      if self._publish_on_sample:
        self._publish()

  def _service_device_rate(self, now: float) -> None:
    """Command the requested Mega sample rate until it is observed."""
    if self._device_rate_cmd is None or self._device_rate_confirmed:
      return
    period = self._device_period_us
    target_us = 1e6 / self._device_rate_hz
    if (self._device_rate_sent_mono > 0.0 and math.isfinite(period)
        and now - self._device_rate_sent_mono > 0.5
        and abs(period - target_us) < 0.05 * target_us):
      self._device_rate_confirmed = True
      self.get_logger().info(
        f'Encoder device rate confirmed: {1e6 / period:.1f} Hz '
        f'(period {period:.0f} us)')
      return
    if now - self._device_rate_sent_mono >= 1.0:
      if self._device_rate_sent_mono > 0.0:
        self.get_logger().warning(
          f'Encoder still at period {period:.0f} us after requesting '
          f'{self._device_rate_hz:.0f} Hz; re-sending (firmware without '
          'rate switching ignores this)', throttle_duration_sec=10.0)
      try:
        self._ser.write(self._device_rate_cmd)
      except Exception as exc:
        self.get_logger().warning(f'Encoder rate command failed: {exc}')
      self._device_rate_sent_mono = now

  def _map_device_sample_time(
    self, sequence: float, sample_us: float, rx_mono: float
  ) -> float:
    """Map the Mega's uint32 micros() acquisition clock to host monotonic.

    The first valid sample anchors the two clocks. Subsequent timestamps use
    only the Mega's elapsed microseconds, removing variable USB/serial arrival
    delay from sample spacing. uint32 wrap is handled explicitly. A firmware
    restart or implausible clock mismatch starts a new anchor.
    """
    if not (math.isfinite(sequence) and math.isfinite(sample_us)):
      self._device_timestamp_active = False
      return rx_mono

    seq = int(sequence) & 0xFFFFFFFF
    raw_us = int(sample_us) & 0xFFFFFFFF
    reset = self._device_prev_raw_us is None
    if self._device_prev_sequence is not None:
      seq_step = (seq - self._device_prev_sequence) & 0xFFFFFFFF
      if seq_step > 0x7FFFFFFF:
        reset = True

    if not reset:
      step_us = (raw_us - self._device_prev_raw_us) & 0xFFFFFFFF
      if step_us > 0x7FFFFFFF:
        reset = True
      elif seq_step == 1:
        prev = self._device_period_us
        self._device_period_us = (
          float(step_us) if not math.isfinite(prev)
          else prev + 0.05 * (float(step_us) - prev))

    if reset:
      self._device_unwrapped_us = raw_us
      self._device_anchor_us = raw_us
      self._device_anchor_mono = rx_mono
      # A Mega restart reverts it to its boot-default rate; ask again.
      self._device_period_us = float('nan')
      self._device_rate_confirmed = False
      self._device_rate_sent_mono = 0.0
    else:
      self._device_unwrapped_us += step_us

    mapped = (
      self._device_anchor_mono
      + 1e-6 * (self._device_unwrapped_us - self._device_anchor_us))
    # A reset not caught by sequence metadata, or extreme clock disagreement,
    # must not create a non-monotonic/multi-second timestamp error.
    if abs(mapped - rx_mono) > 2.0:
      self._device_unwrapped_us = raw_us
      self._device_anchor_us = raw_us
      self._device_anchor_mono = rx_mono
      mapped = rx_mono
    elif not reset:
      # Discipline the Mega clock rate slowly toward the Jetson monotonic
      # clock. A fixed 1:1 mapping turns normal oscillator error into a queue
      # delay that grows forever. The low gain rejects millisecond USB arrival
      # jitter while correcting only a few microseconds per sample of drift.
      phase_error_s = rx_mono - mapped
      if abs(phase_error_s) <= 0.1:
        correction_s = max(
          -self._device_clock_max_correction_s,
          min(
            self._device_clock_max_correction_s,
            self._device_clock_pll_gain * phase_error_s,
          ),
        )
        self._device_anchor_mono += correction_s
        mapped += correction_s

    self._device_prev_sequence = seq
    self._device_prev_raw_us = raw_us
    self._device_timestamp_active = True
    return mapped

  def _unwrap_locked(self, pitch_wrapped: int, roll_wrapped: int) -> Tuple[int, int]:
    """Accumulate wrapped absolute counts into continuous counts.

    The 21-bit encoders report an absolute shaft angle, so the count jumps by a
    full revolution whenever the payload swings across the firmware's wrap
    point. Folding each sample-to-sample delta back into
    (-counts_per_rev/2, +counts_per_rev/2] removes those jumps. At the ~100 Hz
    serial rate a genuine half-revolution between samples would be 18000 deg/s,
    so no real payload motion is misread as a wrap.
    """
    if not self._unwrap_counts:
      return pitch_wrapped, roll_wrapped

    cpr = self._counts_per_rev
    half = cpr // 2
    if self._pitch_wrapped is None or self._roll_wrapped is None:
      return pitch_wrapped, roll_wrapped

    d_pitch = ((pitch_wrapped - self._pitch_wrapped + half) % cpr) - half
    d_roll = ((roll_wrapped - self._roll_wrapped + half) % cpr) - half
    if abs(pitch_wrapped - self._pitch_wrapped) > half:
      self._wrap_events += 1
    if abs(roll_wrapped - self._roll_wrapped) > half:
      self._wrap_events += 1
    return self._pitch_raw + d_pitch, self._roll_raw + d_roll

  def _relative_counts_locked(self) -> Tuple[int, int]:
    pitch_zero = self._pitch_zero if self._pitch_zero is not None else 0
    roll_zero = self._roll_zero if self._roll_zero is not None else 0
    pitch = int(self._pitch_raw - pitch_zero)
    roll = int(self._roll_raw - roll_zero)
    if self._invert_pitch:
      pitch *= -1
    if self._invert_roll:
      roll *= -1
    return pitch, roll

  def _counts_to_degrees(self, counts: int) -> float:
    return float(counts) * self._deg_per_count

  def _payload_relative_from_angles(
    self, pitch_deg: float, roll_deg: float
  ) -> Tuple[float, float, float]:
    pitch = math.radians(pitch_deg)
    roll = math.radians(roll_deg)
    L = self._rope_length_m
    x_rel = self._rel_sign_x * L * math.sin(pitch)
    y_rel = self._rel_sign_y * L * math.sin(roll)
    z_rel = -L * math.cos(pitch) * math.cos(roll)
    return x_rel, y_rel, z_rel

  def _payload_relative_velocity(
    self, t: float, pos: Tuple[float, float, float]
  ) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    if self._prev_rel_t is None or self._prev_rel_pos is None:
      self._prev_rel_t = t
      self._prev_rel_pos = pos
      nan_velocity = (float('nan'), float('nan'), float('nan'))
      self._last_raw_rel_vel = nan_velocity
      return nan_velocity, nan_velocity
    dt = t - self._prev_rel_t
    if dt < self._rel_vel_min_dt_s:
      filtered = self._prev_rel_vel or (
        float('nan'), float('nan'), float('nan'))
      raw = self._last_raw_rel_vel or filtered
      return filtered, raw
    raw = (
      (pos[0] - self._prev_rel_pos[0]) / dt,
      (pos[1] - self._prev_rel_pos[1]) / dt,
      (pos[2] - self._prev_rel_pos[2]) / dt,
    )
    vx, vy, vz = raw
    if self._prev_rel_vel is not None and self._rel_vel_alpha > 0.0:
      a = self._rel_vel_alpha
      if self._rel_vel_ref_dt_s > 0.0 and a < 1.0:
        a = 1.0 - (1.0 - a) ** (dt / self._rel_vel_ref_dt_s)
      vx = a * vx + (1.0 - a) * self._prev_rel_vel[0]
      vy = a * vy + (1.0 - a) * self._prev_rel_vel[1]
      vz = a * vz + (1.0 - a) * self._prev_rel_vel[2]
    self._prev_rel_t = t
    self._prev_rel_pos = pos
    self._prev_rel_vel = (vx, vy, vz)
    self._last_raw_rel_vel = raw
    return (vx, vy, vz), raw

  def _build_rel_msg(
    self,
    t: float,
    pitch_deg: float,
    roll_deg: float,
    sample_age_ms: float,
  ) -> Float64MultiArray:
    x_rel, y_rel, z_rel = self._payload_relative_from_angles(pitch_deg, roll_deg)
    filtered_velocity, raw_velocity = self._payload_relative_velocity(
      t, (x_rel, y_rel, z_rel))
    vx_rel, vy_rel, vz_rel = filtered_velocity
    vx_raw, vy_raw, vz_raw = raw_velocity
    msg = Float64MultiArray()
    dim = MultiArrayDimension()
    dim.label = ','.join(POSE_E_REL_FIELDS)
    dim.size = len(POSE_E_REL_FIELDS)
    dim.stride = len(POSE_E_REL_FIELDS)
    msg.layout.dim.append(dim)
    msg.data = [
      float(t), float(pitch_deg), float(roll_deg),
      float(x_rel), float(y_rel), float(z_rel),
      float(vx_rel), float(vy_rel), float(vz_rel),
      float(vx_raw), float(vy_raw), float(vz_raw),
      float(sample_age_ms),
    ]
    return msg

  def _build_imu_msg(
    self,
    t: float,
    arduino_ms: float,
    gyro_dps: list[float],
    packet_age_ms: float,
    packet_seen: float,
  ) -> Float64MultiArray:
    msg = Float64MultiArray()
    dim = MultiArrayDimension()
    dim.label = ','.join(IMU_RAW_FIELDS)
    dim.size = len(IMU_RAW_FIELDS)
    dim.stride = len(IMU_RAW_FIELDS)
    msg.layout.dim.append(dim)
    values = list(gyro_dps[:6])
    if len(values) < 6:
      values.extend([float('nan')] * (6 - len(values)))
    msg.data = [
      float(t),
      float(arduino_ms),
      *[float(value) for value in values],
      float(packet_age_ms),
      float(packet_seen),
    ]
    return msg

  def _publish(self):
    # Created on first use so nodes built without __init__ (tests) work too.
    lock = self.__dict__.setdefault('_publish_lock', threading.Lock())
    with lock:
      self._publish_unlocked()

  def _publish_unlocked(self):
    now = time.monotonic()
    with self._lock:
      arduino_ms = self._arduino_ms
      pitch_raw = self._pitch_raw
      roll_raw = self._roll_raw
      transport = list(self._transport)
      gyro_dps = list(self._gyro_dps)
      packet_age_ms = self._packet_age_ms
      packet_seen = self._packet_seen
      pitch, roll = self._relative_counts_locked()
      serial_lines = self._serial_lines
      parse_errors = self._parse_errors
      wrap_events = self._wrap_events
      encoder_sequence = self._encoder_sequence
      encoder_sample_us = self._encoder_sample_us
      device_timestamp_active = self._device_timestamp_active
      stale = self._last_rx_mono <= 0.0 or now - self._last_rx_mono > self._stale_timeout_s
      latest_rx_mono = self._last_rx_mono
      sample_mono = self._last_sample_mono
      if self._sample_queue:
        # Control/ID needs the freshest observation, not an eventually complete
        # replay of old samples. If the ROS timer falls behind the Mega,
        # discard superseded rows and publish the newest one immediately.
        queued_sample = self._sample_queue[-1]
        self._dropped_queued_samples += len(self._sample_queue) - 1
        self._sample_queue.clear()
      else:
        queued_sample = None
      dropped_queued_samples = self._dropped_queued_samples
      device_period_us = self._device_period_us
      self._publish_tick_count += 1
      publish_auxiliary = self._publish_tick_count % 4 == 1

    if math.isfinite(packet_age_ms):
      packet_age_ms += 1000.0 * max(0.0, now - latest_rx_mono)
      if packet_age_ms > 20.0:
        gyro_dps = [float('nan')] * 6
        packet_seen = 0.0
    if stale:
      # Never republish a frozen IMU sample as if it were live — downstream
      # loggers key off message arrival, not on serial health, so a dead link
      # would otherwise be recorded as a long run of valid constant readings.
      gyro_dps = [float('nan')] * 6
      packet_age_ms = float('nan')
      packet_seen = float('nan')

    # Diagnostics describe the most recently received serial packet.
    t = sample_mono - self._t0
    sample_age_ms = 1000.0 * max(0.0, now - sample_mono)
    pitch_deg = self._counts_to_degrees(pitch)
    roll_deg = self._counts_to_degrees(roll)

    # Publish one queued serial observation per timer tick. New firmware rows
    # use the Mega acquisition time; legacy rows fall back to serial receipt.
    # Link freshness always uses receipt time. This preserves every healthy
    # sample stream without making a disconnected encoder look live.
    if queued_sample is not None:
      (
        queued_arduino_ms,
        queued_pitch,
        queued_roll,
        queued_transport,
        queued_gyro_dps,
        queued_packet_age_ms,
        queued_packet_seen,
        queued_sample_mono,
        queued_rx_mono,
        _queued_serial_line,
      ) = queued_sample
      queued_age_s = max(0.0, now - queued_sample_mono)
      queued_rx_age_s = max(0.0, now - queued_rx_mono)
      queued_stale = queued_rx_age_s > self._stale_timeout_s
      if math.isfinite(queued_packet_age_ms):
        queued_packet_age_ms += 1000.0 * queued_rx_age_s
        if queued_packet_age_ms > 20.0:
          queued_gyro_dps = [float('nan')] * 6
          queued_packet_seen = 0.0
      queued_t = queued_sample_mono - self._t0
      queued_pitch_deg = self._counts_to_degrees(queued_pitch)
      queued_roll_deg = self._counts_to_degrees(queued_roll)

    if queued_sample is not None and not queued_stale:
      msg = Float64MultiArray()
      dim = MultiArrayDimension()
      dim.label = ','.join(POSE_E_FIELDS)
      dim.size = len(POSE_E_FIELDS)
      dim.stride = len(POSE_E_FIELDS)
      msg.layout.dim.append(dim)
      msg.data = [
        float(queued_t), queued_pitch_deg, queued_roll_deg,
        float(queued_pitch), float(queued_roll),
      ]
      self.pub.publish(msg)
      self.pub_rel.publish(
        self._build_rel_msg(
          queued_t, queued_pitch_deg, queued_roll_deg,
          1000.0 * queued_age_s))
      if publish_auxiliary:
        transport_msg = Float64MultiArray()
        transport_dim = MultiArrayDimension()
        transport_dim.label = 'arduino_ms,sequence,tx_sample_us,rx_packet_us'
        transport_dim.size = 4
        transport_dim.stride = 4
        transport_msg.layout.dim.append(transport_dim)
        transport_msg.data = [float(queued_arduino_ms), *queued_transport]
        self.pub_transport.publish(transport_msg)
        self.pub_imu.publish(
          self._build_imu_msg(
            queued_t, queued_arduino_ms, queued_gyro_dps,
            queued_packet_age_ms, queued_packet_seen))

    if publish_auxiliary:
      diag = Float64MultiArray()
      dim = MultiArrayDimension()
      dim.label = ','.join(DIAG_FIELDS)
      dim.size = len(DIAG_FIELDS)
      dim.stride = len(DIAG_FIELDS)
      diag.layout.dim.append(dim)
      diag.data = [
        float(t),
        float(arduino_ms),
        float(pitch_raw),
        float(roll_raw),
        float(pitch),
        float(roll),
        *[float(value) for value in gyro_dps],
        float(packet_age_ms),
        float(packet_seen),
        float(serial_lines),
        float(parse_errors),
        1.0 if stale else 0.0,
        float(wrap_events),
        float(sample_age_ms),
        float(encoder_sequence),
        float(encoder_sample_us),
        1.0 if device_timestamp_active else 0.0,
        float(dropped_queued_samples),
        float(device_period_us),
      ]
      self.pub_diag.publish(diag)

  def _on_reset_origin(self, _request, response):
    with self._lock:
      self._pitch_zero = self._pitch_raw
      self._roll_zero = self._roll_raw
      self._prev_rel_t = None
      self._prev_rel_pos = None
      self._prev_rel_vel = None
      self._last_raw_rel_vel = None
      self._sample_queue.clear()
      self._t0 = time.monotonic()
    response.success = True
    response.message = 'Serial encoder origin reset'
    self.get_logger().info('/payload/encoder/reset_origin — serial origin reset')
    return response

  def destroy_node(self):
    self._stop.set()
    if self._ser is not None:
      try:
        self._ser.close()
      except Exception:
        pass
    super().destroy_node()


def main(args=None):
  rclpy.init(args=args)
  node: Optional[EncoderSerialNode] = None
  try:
    node = EncoderSerialNode()
    rclpy.spin(node)
  except KeyboardInterrupt:
    pass
  except Exception as exc:
    print(f'[encoder_serial_node] Fatal: {exc}')
  finally:
    if node is not None:
      node.destroy_node()
    if rclpy.ok():
      rclpy.shutdown()


if __name__ == '__main__':
  main()
