# Handoff: crane_ws port to the lab PC

For the Claude Code session running on the lab PC (user `lsms`, 192.168.0.159). Written 2026-12-09 by the
Claude session on the Jetson (user `sanjay`), which keeps working on the Jetson in parallel.

## Context

crane_ws drives a gantry crane: three Teknic ClearPath motors through an SC4-Hub, and a payload swing encoder on
an Arduino Mega. It has run on a Jetson (Ubuntu 22.04, ROS 2 Humble). It is being moved to this PC
(Ubuntu 26.04, kernel 7.0.0-48, ROS 2 Lyrical ros-base, AMD Ryzen 9 9950X). The Jetson stays in use until the
papers using it are accepted, so every code change must keep working on Humble too.

Read `ops/PC_PORT_CHECKLIST.md` for the hardware, drivers and the status of each step. Read
`ops/PAPER_DATA_MAP.md` before deleting or moving any data.

## Rules

- **This PC is shared with the LSMS project.** Never touch `~/lsms_ws`, `~/.bashrc`, LSMS processes, or ROS domain 0.
  Crane work happens in a terminal set up with the `crane` command (`~/.bash_aliases`): domain 42,
  colcon logs in `~/.colcon_log/crane`, crane-only Python packages in `~/.local/crane-py`.
- Install Python packages for crane only with `pip install --target ~/.local/crane-py --no-deps`, never into
  `~/.local/lib` or system-wide, so LSMS's Python is unchanged.
- **No sudo here.** Anything that needs root goes into a script for the user to run, like `ops/pc_setup_root.sh`.
- **Never command motion** (enable motors, home, jog, run a trajectory) unless the user is at the crane and says so
  in this session. Reading device state, listing ports and launching nodes with motors disabled is fine.
- Git: work on the local branch `pc-port`, branched from `amplitude-bias-correction`. Commit there; do not push
  (the PC has no GitHub key). The Jetson session fetches `pc-port` over SSH and pushes it. Never amend or rewrite
  commits that are already on `amplitude-bias-correction`.
- Commit messages: no `Co-Authored-By` or session lines.
- `~/paper_data_backup` is a backup of paper data from the Jetson. Read it if useful; never modify or delete it.
- `log/` in crane_ws holds experiment run data, not build logs. Don't put generated files there except run output.

## Status when handed over

Done (see `ops/PC_PORT_CHECKLIST.md`, "PC steps"): updates, crane_ws copy, `crane`/`lsms` commands, a `colcon build`
of all 5 packages on Lyrical (with sFoundation found through `CMAKE_LIBRARY_PATH=~/teknic/linux/Linux_Software/sFoundation/sFoundation`),
tests passing except those needing pandas, osqp installed for crane.

Waiting on the user: `sudo bash ~/crane_ws/ops/pc_setup_root.sh` (pandas, dkms, sFoundation to /usr/local/lib,
Exar driver via DKMS, udev rule for the hub), then MOK enrolment at a reboot if Secure Boot is still on.

## Your tasks, in order

1. **After the setup script and reboot:** check `dkms status`, `lsmod | grep xr_usb`, `mokutil --sb-state`,
   `ldconfig -p | grep sFoundation`, `python3 -c "import pandas"`. Report anything that failed with its output.
2. **Clean rebuild** in a `crane` terminal without `CMAKE_LIBRARY_PATH`: remove `build/ install/`, `colcon build --symlink-install`,
   `colcon test`, `colcon test-result --all`. Expected: all 245 tests pass. For a failure, run the same test file on
   the Jetson's numbers first (ask the Jetson session, or note it in the status file) before deciding it is a port bug.
   Fix port bugs portably (Humble + NumPy 1.26 and Lyrical + NumPy 2.3).
3. **Small cleanups found during the port**, one commit each on `pc-port`:
   - `src/hmis/package.xml` declares a dependency `ament_python`, which rosdep can't resolve. Use the
     correct build-type declaration instead.
   - `gantry_controller.hpp` member order causes `-Wreorder` warnings; match the initializer order.
   - `transform_broadcaster.h` is deprecated on Lyrical; use `transform_broadcaster.hpp` if Humble also has it
     (check on the Jetson before changing).
4. **Hardware bring-up, only with the user present.** With the hub and encoder plugged in: the hub should appear as
   `/dev/ttyXRUSB0` bound to `cdc_xr_usb_serial`, and the encoder at its `/dev/serial/by-id/...` path. Then
   `ros2 launch gantry_control gantry.launch.py` with motors disabled, and check that sFoundation finds the hub
   and every node comes up. Measure control-loop timing with `controller_rt:=true` and compare with the Jetson.
5. **Retire the IC cart** (the IC is now set by swing-up). Remove it from crane_ws as listed in
   `ops/PC_PORT_CHECKLIST.md` under "Hardware the crane uses", including the dashboard parts in
   `crane_dashboard_server.py` and `web/crane_ops.html`. Check that the dashboard and `mission_planner.launch.py`
   still start. One commit.

## Talking to the Jetson session

- Status file: `~/crane_port/STATUS.md` on this PC. After each task, append a dated entry: what you did, commits,
  anything for the Jetson side. The Jetson session reads it over SSH and appends its own entries there too.
  Read it at the start of each session.
- If the user has turned on Remote Control in both sessions, you can also message the Jetson session directly
  (its name is shown by ListAgents). The status file stays the record either way.
- The Jetson session will not edit files in this PC's `~/crane_ws`; it only fetches `pc-port`. So you own that
  working tree. The Jetson session owns the Jetson, the paper work and the data.
