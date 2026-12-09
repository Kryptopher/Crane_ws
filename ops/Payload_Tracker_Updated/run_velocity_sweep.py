#!/usr/bin/env python3
"""
run_velocity_sweep.py — manual, human-paced velocity comparison.

Runs the SAME +X displacement at increasing velocities (default 15, 30, 60,
90 mm/s), all starting from the same cart position, so the data isolates
velocity as the only variable. Unlike run_calibration.py this does not drive
the cart into position itself and does not fit anything — it only prompts,
fires the moves, and files the resulting data away.

Workflow:
  1. You home the gantry and jog the cart to the start position yourself.
  2. Run this script. It checks the cart is actually near the start position,
     then prints a one-time reminder to calibrate the camera and encoder
     origin (via the dashboard UI — this script does not call any
     calibration action itself) and waits on Enter.
  3. For each velocity in turn: fires the +displacement move (saved), waits
     for the file to be written and moves it into a dedicated subfolder,
     returns the cart to the start position (unsaved reposition), then
     prompts you to stabilize the payload and press Enter for the next run.
  4. Prints a summary + a ready-to-copy scp command for the whole subfolder.

This does NOT bypass or touch e-stop — it only calls the same
experiment_run/experiment_save/experiment_end actions the dashboard UI
already uses. /state is checked before every move and the run aborts
immediately (no further moves queued) if e-stop trips mid-run.

Usage:
  # Home, jog the cart to (0.350, 0.350), confirm tracking is live, then:
  python3 run_velocity_sweep.py --host 192.168.0.101 --port 8081
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

from map_fov_boundary import DEFAULT_WORKSPACE_MM, LOGS_DIR, DashboardClient
from run_calibration import run_move, tracking_ok

SAVE_POLL_TIMEOUT_S = 8.0
FILE_POLL_TIMEOUT_S = 5.0


def check_start_position(client: DashboardClient, start_x_mm: float,
                          start_y_mm: float, tol_mm: float) -> bool:
    st = client.state()
    pos = st.get("position") or {}
    x_mm = float(pos.get("x", 0.0)) * 1000.0
    y_mm = float(pos.get("y", 0.0)) * 1000.0
    dx, dy = x_mm - start_x_mm, y_mm - start_y_mm
    if (dx * dx + dy * dy) ** 0.5 > tol_mm:
        print(f"[ERROR] Cart is at ({x_mm:.0f}, {y_mm:.0f})mm, expected "
              f"~({start_x_mm:.0f}, {start_y_mm:.0f})mm (tol {tol_mm:.0f}mm) "
              f"— jog it into position first.")
        return False
    return True


def collect_saved_files(client: DashboardClient, slug: str,
                         out_dir: Path) -> list[Path]:
    """After an experiment_save, the file write happens asynchronously on
    the tracker node's side, which flips /state's experiment field to
    "saved" BEFORE it writes anything (png, then _camera.csv, then
    optionally _gantry.csv, one at a time) — so grabbing whatever matches
    the glob the instant it's non-empty can catch the png alone and miss
    the CSVs written a beat later. Poll /state for experiment=="saved" as a
    lower bound, then poll the filesystem until the matched file SET is
    stable across two consecutive polls (proof nothing is still being
    written), then move all of them into out_dir."""
    deadline = time.monotonic() + SAVE_POLL_TIMEOUT_S
    while time.monotonic() < deadline:
        if client.state().get("experiment") == "saved":
            break
        time.sleep(0.25)

    deadline = time.monotonic() + FILE_POLL_TIMEOUT_S
    matches: list[Path] = []
    prev_names: tuple[str, ...] | None = None
    while time.monotonic() < deadline:
        matches = sorted(LOGS_DIR.glob(f"session_*{slug}*"))
        names = tuple(m.name for m in matches)
        if names and names == prev_names:
            break
        prev_names = names
        time.sleep(0.3)

    moved = []
    for src in matches:
        dst = out_dir / src.name
        shutil.move(str(src), str(dst))
        moved.append(dst)
    if not moved:
        print(f"[WARN] No saved files found for slug '{slug}' in "
              f"{LOGS_DIR} — check the dashboard/tracker log.")
    return moved


def run_velocity(client: DashboardClient, vel_mm_s: float, disp_mm: float,
                  out_dir: Path, settle_s: float,
                  move_timeout_margin_s: float) -> bool:
    """One out-and-back run at a given velocity. Returns False only on
    e-stop-grade aborts (matches run_move's contract).

    move_timeout must cover the move itself (disp/vel) PLUS the dashboard's
    mandatory ~10s post-move residual-swing capture before it reports
    awaiting_save — at low velocities (e.g. 15mm/s over 600mm = 40s) a fixed
    timeout copied from the faster calibration sweeps is nowhere near
    enough, so it's computed fresh per run from the actual move time."""
    if not tracking_ok(client):
        print(f"[SKIP] No stable tracking — skipping the {vel_mm_s:.0f}mm/s "
              f"run.")
        return True

    move_timeout_s = disp_mm / vel_mm_s + move_timeout_margin_s

    out_slug = f"velsweep_{vel_mm_s:03.0f}mms_out"
    if not run_move(client, 1.0, disp_mm, vel_mm_s, out_slug, True,
                     move_timeout_s):
        return False
    moved = collect_saved_files(client, out_slug, out_dir)
    for p in moved:
        print(f"[FILE] {p}")
    time.sleep(settle_s)

    return_slug = f"velsweep_{vel_mm_s:03.0f}mms_return"
    if not run_move(client, -1.0, disp_mm, vel_mm_s, return_slug, False,
                     move_timeout_s):
        return False
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", required=True,
                     help="Jetson IP running the dashboard")
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--start-x-mm", type=float, default=350.0)
    ap.add_argument("--start-y-mm", type=float, default=350.0)
    ap.add_argument("--position-tol-mm", type=float, default=15.0,
                     help="How close the cart must already be to the start "
                          "position — this script never gotos there itself")
    ap.add_argument("--displacement-mm", type=float, default=600.0)
    ap.add_argument("--velocities", default="15,30,60,90",
                     help="Comma-separated mm/s, run in the given order")
    ap.add_argument("--settle-s", type=float, default=2.0)
    ap.add_argument("--move-timeout-margin", type=float, default=20.0,
                     help="Seconds added on top of the move's own travel "
                          "time (displacement/velocity) to cover the "
                          "dashboard's mandatory ~10s post-move residual "
                          "capture plus network/overhead. Per-run timeout "
                          "is computed fresh from each run's own velocity, "
                          "since slow runs take far longer to travel than "
                          "fast ones.")
    ap.add_argument("--workspace-mm", type=float, default=DEFAULT_WORKSPACE_MM,
                     help="Hard physical travel limit (mm) per axis from "
                          "homed. Default 1150mm (1.15m, per operator); the "
                          "dashboard's live workspace_m is also honored if "
                          "smaller.")
    ap.add_argument("--out-subdir", default=None,
                     help="Name for the output folder under logs/ (default: "
                          "velocity_sweep_<timestamp>)")
    args = ap.parse_args()

    try:
        velocities = [float(v) for v in args.velocities.split(",") if v.strip()]
    except ValueError:
        print(f"[ERROR] --velocities must be comma-separated numbers, got "
              f"{args.velocities!r}")
        return 1
    if not velocities:
        print("[ERROR] --velocities is empty.")
        return 1

    client = DashboardClient(f"http://{args.host}:{args.port}")
    st = client.state()
    if not (st.get("homed") and st.get("enabled")):
        print("[ERROR] Gantry must be homed and enabled first.")
        return 1
    if st.get("estop"):
        print("[ERROR] e-stop is currently active — clear it first.")
        return 1

    workspace_mm = args.workspace_mm
    if st.get("workspace_m"):
        workspace_mm = min(workspace_mm, float(st["workspace_m"]) * 1000.0)

    if not check_start_position(client, args.start_x_mm, args.start_y_mm,
                                 args.position_tol_mm):
        return 1

    if args.start_x_mm + args.displacement_mm > workspace_mm:
        print(f"[ERROR] start_x_mm ({args.start_x_mm:.0f}) + "
              f"displacement_mm ({args.displacement_mm:.0f}) exceeds the "
              f"workspace limit ({workspace_mm:.0f}mm).")
        return 1

    out_subdir = args.out_subdir or (
        "velocity_sweep_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    out_dir = LOGS_DIR / out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[PLAN] {len(velocities)} run(s) at {velocities} mm/s, "
          f"{args.displacement_mm:.0f}mm displacement each, output -> "
          f"{out_dir}")

    print("\n" + "=" * 58)
    print("Calibrate the camera and encoder origin now (dashboard UI),")
    print("and confirm the payload is settled at the start position.")
    input("Press Enter to begin the velocity sweep...")
    print("=" * 58)

    for i, vel in enumerate(velocities, 1):
        print(f"\n=== Run {i}/{len(velocities)}: velocity={vel:.0f}mm/s, "
              f"displacement={args.displacement_mm:.0f}mm ===")
        if not run_velocity(client, vel, args.displacement_mm, out_dir,
                             args.settle_s, args.move_timeout_margin):
            print("[ABORT] Sweep aborted; no further runs.")
            return 1
        if i < len(velocities):
            input(f"Stabilize the payload, then press Enter for the next "
                  f"run (v={velocities[i]:.0f}mm/s)...")

    files = sorted(out_dir.iterdir())
    print(f"\n[DONE] {len(files)} file(s) in {out_dir}:")
    for f in files:
        print(f"  {f.name}")
    print(f"\nDownload with:\n"
          f"  scp -r sanjay@{args.host}:"
          f"~/crane_ws/ops/Payload_Tracker_Updated/logs/{out_subdir} .")
    return 0


if __name__ == "__main__":
    sys.exit(main())
