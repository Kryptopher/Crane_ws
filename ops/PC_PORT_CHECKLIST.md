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
The Teensy setup is retired too: `~/teensy_ws`, `~/teensy_projects` and the Arduino Teensy package were deleted on
2026-12-09; the Jetson udev rules `00-teensy.rules` and `99-stepper-arduino.rules` still need `sudo rm`.

Firmware sources are in `ops/wall_tracker/firmware/`.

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

## PC steps

1. Updates installed and rebooted onto 7.0.0-48 (needs sudo, done by the user).
2. Secure Boot: sign out-of-tree modules with a MOK key, or disable Secure Boot. Decision pending.
3. Exar driver: apply `ops/exar_k7.patch`, build and install with DKMS so it rebuilds on kernel updates.
   Udev rule as on the Jetson, without the cdc_acm blacklist.
4. IC cart: retired, not ported. No CH341 driver is needed.
5. Udev symlinks so crane and LSMS devices never swap: `/dev/crane_hub` and `/dev/crane_encoder`,
   matched by USB ID and serial number.
6. sFoundation: build `sFoundation/sFoundation` (builds clean with GCC 15), install to `/usr/local/lib`, `ldconfig`.
7. Python: `python3-pandas` from apt.
8. Workspace: clone `Kryptopher/Crane_ws` to `~/crane_ws`, `rosdep install`, `colcon build`. Port any Humble-only
   API use to Lyrical as the build finds it.
9. Separation from LSMS: `.bashrc` keeps only `/opt/ros/lyrical`. A `crane` shell function sources
   `~/crane_ws/install/setup.bash` and sets `ROS_DOMAIN_ID=42` and `COLCON_LOG_PATH=~/.colcon_log/crane`;
   an `lsms` function does the same for `~/lsms_ws` (domain 0). Dashboard ports 8080, 8081 and 8092 are used by crane nodes;
   check LSMS does not use them.
10. Check on hardware: hub found by sFoundation, encoder at 500000 baud, then a dry `gantry.launch.py`
    with `controller_rt:=true` and a jitter measurement against the Jetson.
