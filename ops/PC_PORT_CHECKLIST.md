# Porting crane_ws from the Jetson to the lab PC

Surveyed on the Jetson on 2026-12-09. The Jetson stays as it is until the papers are accepted.

| | Jetson (now) | PC (target) |
|---|---|---|
| OS / ROS | Ubuntu 22.04, ROS 2 Humble, aarch64 | Ubuntu 26.04, ROS 2 Lyrical (ros-base, already installed), x86_64 |
| Kernel | 5.15.148-tegra, not RT | 7.0.0-48-generic after the update, not RT, Secure Boot on |
| User | sanjay | lsms (shared with the LSMS project in `~/lsms_ws`) |

## Hardware the crane uses

| Device | USB ID | Jetson driver / node | Used by | Baud |
|---|---|---|---|---|
| Teknic SC4-Hub (ClearPath motors) | 2890:0213 | out-of-tree Exar `xr_usb_serial_common` -> `/dev/ttyXRUSB0` | `gantry_controller.cpp`, found by `SysManager::FindComHubPorts` | 230400 (`gantry.yaml`) |
| Payload encoder, Arduino Mega | 2341:0042, serial 1344A474130351615686 | `cdc_acm` -> `/dev/ttyACM0` | `encoder_serial.yaml` uses the `/dev/serial/by-id/...` path | 500000 |
| ~~IC cart, Arduino Nano (CH340)~~ | 1a86:7523 | WCH vendor driver from `~/ch341ser_linux` -> `/dev/ttyCH341USB1` | `ic_cart.yaml`, `ic_cart_node.py` | 115200 |

The IC cart is retired (initial conditions now come from swing-up), so it is not ported. After the port, remove it from
crane_ws: `ic_cart_node.py`, `config/ic_cart.yaml`, its CMakeLists entry, `mission_planner.launch.py`, the dashboard
(`crane_dashboard_server.py`, `web/crane_ops.html`), `config/99-crane-arduino-serial.rules`, the IC-cart references in
`encoder_serial_node.py`, and the firmware in `ops/wall_tracker/firmware/arduino_nano_ic_cart_*`. No IC-cart run data was found.
Done on pc-port on 2026-12-09 (task 5), including `srv/IcCartMove.srv`, except the firmware: `ops/wall_tracker` is a
submodule (Kryptopher/Payload_tracking), so the `arduino_nano_ic_cart_*` sketches have to be removed in that repo.
The Teensy setup is retired too: `~/teensy_ws`, `~/teensy_projects` and the Arduino Teensy package were deleted on
2026-12-09; the Jetson udev rules `00-teensy.rules` and `99-stepper-arduino.rules` still need `sudo rm`.

Firmware: the encoder Mega runs `Receiver_Mega_Encoders.ino` (500000 baud), which is the colleague's (Sean's) project,
kept on the Jetson in `~/sean_ws/imu_rf_deploy_20260908/IMU_RF_Updated/` and not part of crane_ws. The Nano sketches in
`ops/wall_tracker/firmware/` are older. Everything else on the Jetson outside crane_ws stays there and is ported
only if a task needs it.

## Jetson system files that are not in git

- `/etc/udev/rules.d/99-teknic-clearpath.rules`: binds 2890:0213 to `xr_usb_serial` and tells ModemManager to leave it alone.
- `/etc/modprobe.d/blacklist-teknic.conf`: `install cdc_acm /bin/true`. Do **not** copy this to the PC: it disables
  `cdc_acm` for every device, which would also break the encoder Mega and any LSMS device on ttyACM.
  On the PC the udev rule alone is enough, because the Exar driver claims the hub by ID.
- `/etc/modules-load.d/modules.conf`: loads `xr_usb_serial_common` at boot.
- `/etc/udev/rules.d/99-arduino-stepper.rules` and `99-stepper-arduino.rules`: both create `/dev/arduino_stepper`
  (one for a Mega, one for a Teensy). Not used by crane_ws; do not copy.
- `/etc/security/limits.d/99-crane-rt.conf`: `sanjay - rtprio 95`. The PC already allows rtprio 99 for lsms.
- `/usr/local/lib/libsFoundation20.so{,.1}`: Teknic library.
- `~/.bashrc`: sources Humble and then `ros2_ws`, `vision_ws`, `crane_ws` overlays; `COLCON_LOG_PATH=~/.colcon_log`.
- Jetson-only services, not needed on the PC: `jetson-bridge-ap`, `tailscaled`, `tmate`, the tailscale watchdog cron job.

## PC steps (status 2026-12-09)

1. Done: updates installed, rebooted onto 7.0.0-48.
2. Done: crane_ws copied (rsync of the repo, without log/, build/ and install/), on branch amplitude-bias-correction.
3. Done: `~/.bash_aliases` has `crane` and `lsms` commands. `crane` sets ROS_DOMAIN_ID=42,
   `COLCON_LOG_PATH=~/.colcon_log/crane` and a crane-only Python folder `~/.local/crane-py` (osqp 1.1.3, from pip).
   `lsms` only sources `~/lsms_ws/install` with domain 0, so LSMS works as before. `.bashrc` is unchanged.
4. Done: `colcon build` passes for all 5 packages on Lyrical after two portable fixes (commit 20b82ff):
   `ament_target_dependencies` replaced by target linking, and a NumPy 2 fix in `nonzero_ic_shaper.py`.
   The trial build used sFoundation from `~/teknic` through CMAKE_LIBRARY_PATH.
5. To do (sudo): `sudo bash ~/crane_ws/ops/pc_setup_root.sh`. Installs pandas and dkms, sFoundation to /usr/local/lib,
   the patched Exar driver through DKMS, a udev rule that moves only the hub (2890:0213) from cdc_acm to the Exar
   driver, and starts MOK enrolment if Secure Boot is on (then one reboot with someone at the screen).
   No other udev rules are needed: sFoundation finds the hub itself and the encoder config uses its /dev/serial/by-id path.
6. To do: rebuild with the installed sFoundation, rerun `colcon test` (expected: all pass).
7. To do on hardware: hub found by sFoundation, encoder at 500000 baud, a dry `gantry.launch.py` with
   `controller_rt:=true`, and a timing-jitter comparison with the Jetson.
8. After the port: remove the IC cart code (see above).
