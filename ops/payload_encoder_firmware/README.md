# Payload encoder receiver firmware (Arduino Mega 2560)

`Receiver_Mega_Encoders/` is the crane copy of Sean's receiver sketch
(`~/sean_ws/imu_rf_deploy_20260908/IMU_RF_Updated/Receiver_Mega_Encoders`),
with one change: the encoder sample rate can be switched over serial.

| Command | Rate | Notes |
|---|---|---|
| `S` | 100 Hz | boot default, same behaviour as the original sketch |
| `F` | 200 Hz | |

Each command is acknowledged with a `# encoder_period_us=<n>` comment line.
The CSV format (18 fields) is unchanged.

`encoder_serial_node` sends the command itself when launched with
`encoder_device_rate_hz:=200.0`, re-sends it after a Mega reset, and reports
the measured period as `device_period_us` (last field of
`/payload/encoder/diagnostics`). Without that flag the Mega stays at 100 Hz,
so the paper setup is unchanged.

Build: `arduino-cli compile --fqbn arduino:avr:mega --output-dir build .`
(needs the RF24 library). The flash image that was on the Mega before this
change is backed up in `backup/`.
