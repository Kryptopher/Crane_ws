#!/usr/bin/env python3
"""
map_fov_boundary.py — Script 1 of the two-script calibration workflow.

Maps the camera's actual usable field-of-view boundary by CONTINUOUS
validation, not point sampling: the cart moves smoothly across the full
workspace width at each depth (Y) row while this script polls the dashboard's
/state at ~10 Hz, recording (x, y, tracking) the whole way. Tracking
loss/reacquisition transitions observed mid-motion ARE the boundary points —
the cart never stops to check a planned point, and losing the tag never turns
it around: the visible X band can shift or narrow with depth (the boundary is
arc-shaped, not rectangular), so every row is always swept edge-to-edge and
the sweep itself is the reacquisition search.

Motion mechanics: the dashboard's goto action is asynchronous and runs at the
controller's current mission_move_vel_ms — it has no per-call speed. This
script sets that parameter (via `ros2 param set /gantry_controller ...`,
which works because this box is the dashboard host) to --sweep-vel-mm-s
(default 50) before sweeping and restores the previous value on ANY exit,
so the whole map is driven slow, smooth, and continuous with zero changes to
the dashboard server itself. While a goto runs, /state keeps serving live
position + payload_live, which is what makes sampling-in-motion possible.

Depth (Y) coverage is a plain rectilinear serpentine: full-width X row, small
Y step, full-width row back, and so on — first stepping +Y from wherever the
cart starts, then returning and stepping -Y. A depth direction is exhausted
only after --blind-rows (default 2) CONSECUTIVE rows whose entire full-width
sweep finds no tracking at all, or at the hard workspace edge — one blind row
alone could just be a very narrow band the hysteresis smoothed over, and
"can't see it here" must never masquerade as "out of FOV in Y".

Outputs:
  logs/fov_boundary.json   per-row usable X band + which edges are genuine
                           camera limits vs workspace-edge stops, all raw
                           samples, estimated camera origin — consumed by
                           run_calibration.py (Script 2).
  logs/camera_fov_map.png  the mapped viewable shape, camera at the origin.

This does NOT bypass or touch e-stop in any way — it only calls the same
goto action the dashboard UI already uses, so the physical e-stop button and
the dashboard's own /action/estop remain fully live the entire time. /state
is checked for estop on every poll (~10 Hz) and the script aborts immediately
(no further moves queued) if it trips.

Usage:
  # Home, move the cart anywhere the tag is tracked, then:
  python3 map_fov_boundary.py --host 192.168.0.101 --port 8081
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import requests

LOGS_DIR = Path(__file__).parent / "logs"

# Physical travel limit from homed (0mm), per operator: 1.15m is the TRUE
# limit in both X and Y (matches the dashboard's workspace_m, which rejects
# goto targets beyond it). This is the HARD safety ceiling — independent of
# and in addition to camera tracking, since tracking can still read valid
# right up to the physical end of travel. At startup the dashboard's live
# workspace_m is also read and the SMALLER of the two is used.
DEFAULT_WORKSPACE_MM = 1150.0

VELOCITY_NODE = "/gantry_controller"
VELOCITY_PARAM = "mission_move_vel_ms"


class SweepAbort(Exception):
    """E-stop or unrecoverable move error — stop everything, no more moves."""


class DashboardClient:
    def __init__(self, base_url: str, timeout_s: float = 5.0):
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    def state(self) -> dict:
        r = requests.get(f"{self.base_url}/state", timeout=self.timeout_s)
        r.raise_for_status()
        return r.json()

    def action(self, name: str, data: dict | None = None) -> dict:
        r = requests.post(
            f"{self.base_url}/action/{name}", json=data or {},
            timeout=self.timeout_s)
        r.raise_for_status()
        return r.json()


# ── controller velocity (the "continuous slow motion" knob) ─────────────────

def ros2_param_get(node: str, name: str, attempts: int = 3) -> float | None:
    """Read a double parameter off a live node, or None if unreadable.
    Retries because the FIRST ros2 CLI call in a shell spawns the ros2
    daemon, which alone can blow a short timeout on the Jetson — seen live
    as the get failing while the set right after it succeeded."""
    for _ in range(attempts):
        try:
            out = subprocess.run(
                ["ros2", "param", "get", node, name],
                capture_output=True, text=True, timeout=30.0)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if out.returncode != 0:
            continue
        m = re.search(r"([-+]?\d*\.?\d+)\s*$", out.stdout.strip())
        if m:
            return float(m.group(1))
    return None


def ros2_param_set(node: str, name: str, value: float) -> bool:
    try:
        out = subprocess.run(
            ["ros2", "param", "set", node, name, f"{value:.6f}"],
            capture_output=True, text=True, timeout=30.0)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return out.returncode == 0 and "successful" in out.stdout.lower()


# ── motion + sampling primitives ─────────────────────────────────────────────

def _clamp(v: float, lo: float, hi: float) -> float:
    return min(max(v, lo), hi)


def _read_tracking(st: dict) -> bool:
    """Single-poll tracking check: /payload/state arriving fresh
    (payload_live) AND pose valid. Deliberately NOT camera_live — that tracks
    the raw MJPEG stream, which is unrelated to tracking and off by default
    (enable_stream: false). Per-sample flicker is handled downstream by the
    hysteresis in extract_band, not by multi-polling here — multi-polling
    would throw away the spatial resolution continuous sampling buys."""
    payload = st.get("payload")
    return bool(st.get("payload_live")) and bool(payload) and bool(payload.get("valid"))


def goto_sampled(client: DashboardClient, x_mm: float, y_mm: float,
                  vel_mm_s: float, poll_s: float, workspace_mm: float,
                  sample: bool = True,
                  ) -> list[tuple[float, float, bool]]:
    """Issue one async goto and poll /state until it finishes, recording
    (x_mm, y_mm, tracking) every poll while the cart is IN MOTION — this is
    the continuous-validation core. Returns the samples (empty when
    sample=False, used for short repositioning hops we don't want in the
    boundary data). Raises SweepAbort on e-stop or a goto error."""
    x_mm = _clamp(x_mm, 0.0, workspace_mm)
    y_mm = _clamp(y_mm, 0.0, workspace_mm)

    st = client.state()
    if st.get("estop"):
        raise SweepAbort("e-stop active")
    here = st.get("position", {})
    dist_mm = max(abs(float(here.get("x", 0.0)) * 1000.0 - x_mm),
                  abs(float(here.get("y", 0.0)) * 1000.0 - y_mm))
    if dist_mm < 1.0:
        return []
    timeout_s = dist_mm / max(vel_mm_s, 1.0) * 2.0 + 30.0

    resp = client.action("goto", {"x": x_mm / 1000.0, "y": y_mm / 1000.0})
    if resp.get("status") != "ok":
        raise SweepAbort(f"goto rejected: {resp.get('message')}")

    samples: list[tuple[float, float, bool]] = []
    # The goto thread flips goto_status to 'running' asynchronously — a poll
    # landing before that would still see the PREVIOUS goto's 'done' and end
    # the row instantly. Require seeing 'running' once (or 2s grace) before
    # trusting 'done'.
    seen_running = False
    grace_deadline = time.monotonic() + 2.0
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        st = client.state()
        if st.get("estop"):
            raise SweepAbort("e-stop tripped mid-sweep")
        goto = st.get("goto_status") or {}
        state = goto.get("state")
        if state == "running":
            seen_running = True
        if sample:
            here = st.get("position", {})
            samples.append((float(here.get("x", 0.0)) * 1000.0,
                            float(here.get("y", 0.0)) * 1000.0,
                            _read_tracking(st)))
        if state == "error" and seen_running:
            raise SweepAbort(f"goto failed: {goto.get('message')}")
        if state == "done" and (seen_running or time.monotonic() > grace_deadline):
            return samples
        time.sleep(poll_s)
    raise SweepAbort(f"goto to ({x_mm:.0f}, {y_mm:.0f})mm timed out "
                     f"after {timeout_s:.0f}s")


# ── boundary extraction ──────────────────────────────────────────────────────

def _rle(flags: list[bool]) -> list[list]:
    runs: list[list] = []
    for f in flags:
        if runs and runs[-1][0] == f:
            runs[-1][1] += 1
        else:
            runs.append([f, 1])
    return runs


def debounce_flags(flags: list[bool], min_run: int) -> list[bool]:
    """Kill tracking flickers shorter than min_run consecutive samples by
    flipping them into their neighbors, repeatedly, shortest-first — a lone
    dropped frame mid-band or a lone lucky frame mid-blind-zone must not
    create phantom boundary points."""
    runs = _rle(flags)
    while len(runs) > 1:
        shortest = min(range(len(runs)), key=lambda i: runs[i][1])
        if runs[shortest][1] >= min_run:
            break
        runs[shortest][0] = not runs[shortest][0]
        merged: list[list] = []
        for f, n in runs:
            if merged and merged[-1][0] == f:
                merged[-1][1] += n
            else:
                merged.append([f, n])
        runs = merged
    out: list[bool] = []
    for f, n in runs:
        out.extend([f] * n)
    return out


def extract_band(samples: list[tuple[float, float, bool]], min_run: int,
                  ) -> tuple[float, float, bool, bool] | None:
    """Turn one row's continuous samples into its usable X band:
    (x_min_mm, x_max_mm, x_min_is_camera_limit, x_max_is_camera_limit),
    or None if the whole row saw no (debounced) tracking. Boundary points are
    the midpoint between the last untracked and first tracked sample of the
    debounced transition — i.e. exactly where tracking was lost/reacquired
    during motion. A band edge with no untracked sample beyond it means the
    sweep hit the workspace edge still tracking: NOT a genuine camera limit,
    flagged so the FOV-cone camera-origin fit can exclude it."""
    if not samples:
        return None
    ordered = sorted(samples, key=lambda s: s[0])
    xs = [s[0] for s in ordered]
    flags = debounce_flags([s[2] for s in ordered], min_run)
    if not any(flags):
        return None

    # Longest contiguous tracked run = the row's band (disjoint stubs that
    # survive debouncing are rare; warn so a genuinely split FOV is visible).
    runs = _rle(flags)
    starts, idx = [], 0
    for f, n in runs:
        if f:
            starts.append((n, idx))
        idx += n
    if len(starts) > 1:
        print(f"  [BAND] note: {len(starts)} disjoint tracked bands after "
              f"debounce — keeping the widest.")
    n_best, i0 = max(starts)
    i1 = i0 + n_best - 1

    cam_limit_min = i0 > 0
    cam_limit_max = i1 < len(xs) - 1
    x_min = (xs[i0 - 1] + xs[i0]) / 2.0 if cam_limit_min else xs[i0]
    x_max = (xs[i1] + xs[i1 + 1]) / 2.0 if cam_limit_max else xs[i1]
    return x_min, x_max, cam_limit_min, cam_limit_max


# ── depth serpentine ─────────────────────────────────────────────────────────

def map_fov(client: DashboardClient, vel_mm_s: float, poll_s: float,
             row_step_mm: float, workspace_mm: float, edge_inset_mm: float,
             min_run: int, blind_rows: int,
             ) -> tuple[list[tuple[float, float, float, bool, bool]],
                        list[tuple[float, float, bool]]]:
    """Rectilinear serpentine over depth: sweep the FULL workspace width at
    each Y row (tracking loss never shortens a row — the band may just have
    shifted in X), stepping +Y from the start depth until blind_rows
    consecutive fully-blind rows or the workspace edge, then the same going
    -Y. Returns (rows, all_samples); rows are
    (y_mm, x_min_mm, x_max_mm, cam_limit_min, cam_limit_max), sorted by y."""
    st = client.state()
    here = st.get("position", {})
    y0 = _clamp(float(here.get("y", 0.0)) * 1000.0, 0.0, workspace_mm)
    x_left = edge_inset_mm
    x_right = workspace_mm - edge_inset_mm

    rows: list[tuple[float, float, float, bool, bool]] = []
    all_samples: list[tuple[float, float, bool]] = []
    # Serpentine state: which edge the cart is on flips after every row.
    at_right = abs(float(here.get("x", 0.0)) * 1000.0 - x_right) < abs(
        float(here.get("x", 0.0)) * 1000.0 - x_left)

    def sweep_one_row(y_mm: float) -> bool:
        """Full-width sweep at y_mm; returns True if the row saw tracking."""
        nonlocal at_right
        start = x_right if at_right else x_left
        end = x_left if at_right else x_right
        # Reposition to the row start (short hop: y step and/or edge snap) —
        # unsampled so partial-width motion never pollutes the boundary data.
        goto_sampled(client, start, y_mm, vel_mm_s, poll_s, workspace_mm,
                      sample=False)
        print(f"[ROW] y={y_mm:.0f}mm: sweeping "
              f"{'right→left' if at_right else 'left→right'} "
              f"({abs(end - start):.0f}mm @ {vel_mm_s:.0f}mm/s)...")
        samples = goto_sampled(client, end, y_mm, vel_mm_s, poll_s,
                                workspace_mm)
        at_right = not at_right
        all_samples.extend(samples)
        band = extract_band(samples, min_run)
        if band is None:
            print(f"  [ROW] y={y_mm:.0f}mm: BLIND — no tracking anywhere "
                  f"across the full width.")
            return False
        x_min, x_max, cl_min, cl_max = band
        rows.append((y_mm, x_min, x_max, cl_min, cl_max))
        print(f"  [ROW] y={y_mm:.0f}mm: band X=[{x_min:.0f}, {x_max:.0f}]mm "
              f"(camera-limit: min={cl_min}, max={cl_max}, "
              f"{len(samples)} samples)")
        return True

    for direction, label in ((1.0, "+Y (toward camera)"), (-1.0, "-Y")):
        print(f"\n[MAP] Depth pass {label} from y={y0:.0f}mm...")
        blind_streak = 0
        step_i = 0 if direction > 0 else 1   # y0 row itself only once
        while True:
            y_mm = y0 + direction * step_i * row_step_mm
            if not (0.0 <= y_mm <= workspace_mm):
                print(f"[MAP] {label}: workspace edge reached at "
                      f"y={y_mm:.0f}mm — pass done.")
                break
            if sweep_one_row(y_mm):
                blind_streak = 0
            else:
                blind_streak += 1
                if blind_streak >= blind_rows:
                    print(f"[MAP] {label}: {blind_streak} consecutive blind "
                          f"rows — genuinely out of FOV, pass done.")
                    break
            step_i += 1

    rows.sort(key=lambda r: r[0])
    return rows, all_samples


# ── camera-origin fit + outputs ──────────────────────────────────────────────

def fit_camera_origin(rows: list[tuple[float, float, float, bool, bool]],
                       ) -> tuple[float, float] | None:
    """Estimate the camera's (x, y) in gantry coordinates from the FOV cone:
    under a pinhole model the left and right visible-X boundaries at each
    depth each lie roughly on a line through the camera. Fits both boundary
    lines vs y and returns their intersection. Only boundaries where tracking
    was actually lost (cam_limit flags) qualify — a boundary set by hitting
    the workspace edge isn't on the true FOV cone and would bias the fit."""
    lo_rows = [r for r in rows if r[3]]
    hi_rows = [r for r in rows if r[4]]
    if len(lo_rows) < 2 or len(hi_rows) < 2:
        return None
    m_lo, c_lo = np.polyfit([r[0] for r in lo_rows], [r[1] for r in lo_rows], 1)
    m_hi, c_hi = np.polyfit([r[0] for r in hi_rows], [r[2] for r in hi_rows], 1)
    if abs(m_hi - m_lo) < 1e-9:
        return None
    y_cam = (c_lo - c_hi) / (m_hi - m_lo)
    x_cam = m_hi * y_cam + c_hi
    return float(x_cam), float(y_cam)


def plot_fov_map(samples: list[tuple[float, float, bool]],
                  rows: list[tuple[float, float, float, bool, bool]],
                  cam_xy: tuple[float, float], cam_is_estimate: bool,
                  out_path: Path) -> None:
    """The mapped viewable shape: every continuous sample (green=tracked,
    red=lost), the per-row boundary band filled as the arc it actually is,
    camera at the plot origin."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cam_x, cam_y = cam_xy
    fig, ax = plt.subplots(figsize=(8, 8))

    if len(rows) >= 2:
        ys = [r[0] - cam_y for r in rows]
        lo = [r[1] - cam_x for r in rows]
        hi = [r[2] - cam_x for r in rows]
        ax.fill_betweenx(ys, lo, hi, color="tab:green", alpha=0.15,
                          label="usable FOV band")
        ax.plot(lo, ys, color="tab:blue", linewidth=1.5)
        ax.plot(hi, ys, color="tab:blue", linewidth=1.5,
                label="mapped boundary")

    ok_pts = [(x - cam_x, y - cam_y) for x, y, ok in samples if ok]
    bad_pts = [(x - cam_x, y - cam_y) for x, y, ok in samples if not ok]
    if ok_pts:
        xs, ys = zip(*ok_pts)
        ax.scatter(xs, ys, c="tab:green", s=6, label="tracking OK")
    if bad_pts:
        xs, ys = zip(*bad_pts)
        ax.scatter(xs, ys, c="tab:red", s=6, marker="x", label="lost tracking")
    ax.scatter([0], [0], c="black", marker="*", s=250,
               label=("camera (estimated)" if cam_is_estimate
                      else "sweep start (camera position not fit)"))
    ax.set_xlabel("X relative to camera (mm)")
    ax.set_ylabel("Y / depth relative to camera (mm)")
    ax.set_title("Camera field-of-view map (continuous sweep)")
    ax.axhline(0, color="gray", linewidth=0.5)
    ax.axvline(0, color="gray", linewidth=0.5)
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.3)
    ax.set_aspect("equal", adjustable="datalim")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[PLOT] FOV map saved to {out_path}")


def save_boundary_json(path: Path,
                        rows: list[tuple[float, float, float, bool, bool]],
                        samples: list[tuple[float, float, bool]],
                        cam_xy: tuple[float, float] | None,
                        meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "created": datetime.now().isoformat(timespec="seconds"),
        **meta,
        "camera_xy_mm": list(cam_xy) if cam_xy else None,
        "rows": [
            {"y_mm": y, "x_min_mm": xmin, "x_max_mm": xmax,
             "cam_limit_min": clmin, "cam_limit_max": clmax}
            for y, xmin, xmax, clmin, clmax in rows
        ],
        "samples": [[round(x, 1), round(y, 1), ok] for x, y, ok in samples],
    }
    path.write_text(json.dumps(data, indent=2))
    print(f"[SAVE] Boundary map saved to {path} "
          f"({len(rows)} rows, {len(samples)} samples) — "
          f"run_calibration.py consumes this.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", required=True, help="Jetson IP running the dashboard")
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--sweep-vel-mm-s", type=float, default=50.0,
                     help="Continuous sweep speed — set on the controller's "
                          f"{VELOCITY_PARAM} for the whole run and restored "
                          "afterward. Slow keeps the payload from swinging "
                          "and keeps spatial sampling fine.")
    ap.add_argument("--poll-hz", type=float, default=10.0,
                     help="Tracking-validation rate while moving. At 50mm/s "
                          "and 10Hz, one sample every ~5mm of travel.")
    ap.add_argument("--row-step-mm", type=float, default=100.0,
                     help="Depth (Y) spacing between full-width sweep rows")
    ap.add_argument("--hysteresis-samples", type=int, default=3,
                     help="Consecutive samples needed to accept a tracking "
                          "loss/reacquire as real (~15mm at defaults) — "
                          "single-frame flicker must not fake a boundary")
    ap.add_argument("--blind-rows", type=int, default=2,
                     help="Consecutive fully-blind full-width rows required "
                          "before declaring a depth direction out of FOV — "
                          "one blind row could just be a very narrow band")
    ap.add_argument("--edge-inset-mm", type=float, default=5.0,
                     help="Stay this far inside the hard workspace limit at "
                          "row ends (float-safety, not a tracking margin)")
    ap.add_argument("--workspace-mm", type=float, default=DEFAULT_WORKSPACE_MM,
                     help="Hard physical travel limit (mm) per axis from "
                          "homed — the mechanical end of the rail. Every "
                          "goto is clamped to this; camera tracking loss is "
                          "NEVER relied on to stop before the physical end. "
                          f"Default {DEFAULT_WORKSPACE_MM:.0f}mm (1.15m, "
                          "per operator); the dashboard's live workspace_m "
                          "is also honored if smaller.")
    ap.add_argument("--out-json", default=str(LOGS_DIR / "fov_boundary.json"))
    ap.add_argument("--out-plot", default=str(LOGS_DIR / "camera_fov_map.png"))
    args = ap.parse_args()

    client = DashboardClient(f"http://{args.host}:{args.port}")

    st = client.state()
    if not (st.get("homed") and st.get("enabled")):
        print("[ERROR] Gantry must be homed and enabled first.")
        return 1
    if st.get("estop"):
        print("[ERROR] e-stop is currently active — clear it before starting.")
        return 1
    if not _read_tracking(st):
        print("[ERROR] Camera isn't tracking at the current position — move "
              "the cart somewhere the tag is visible first (the sweep needs "
              "a known-good starting depth).")
        return 1

    # The dashboard rejects goto targets beyond its own workspace_m — use
    # whichever bound is smaller so rows never end in a rejected move.
    dash_ws = st.get("workspace_m")
    workspace_mm = args.workspace_mm
    if dash_ws:
        workspace_mm = min(workspace_mm, float(dash_ws) * 1000.0)
    print(f"[MAP] Workspace limit: {workspace_mm:.0f}mm per axis "
          f"(script {args.workspace_mm:.0f} / dashboard "
          f"{float(dash_ws) * 1000.0 if dash_ws else float('nan'):.0f})")

    # Slow the controller down for the whole sweep; ALWAYS restore, even on
    # e-stop/Ctrl-C/exception — leaving the gantry stuck at 50mm/s would
    # surprise the next dashboard user.
    prev_vel = ros2_param_get(VELOCITY_NODE, VELOCITY_PARAM)
    target_vel = args.sweep_vel_mm_s / 1000.0
    if ros2_param_set(VELOCITY_NODE, VELOCITY_PARAM, target_vel):
        if prev_vel is None:
            # We changed the velocity but couldn't read what it was — never
            # leave the controller stranded at sweep speed: restore to the
            # controller's declared default (gantry_controller.cpp: 0.10).
            prev_vel = 0.10
            print(f"[VEL] [WARN] Could not read the previous "
                  f"{VELOCITY_PARAM} — will restore to the controller "
                  f"default {prev_vel:.2f} m/s on exit.")
        print(f"[VEL] {VELOCITY_PARAM}: {prev_vel} -> {target_vel:.3f} m/s "
              f"(restored on exit)")
    else:
        print(f"[VEL] [WARN] Could not set {VELOCITY_PARAM} on "
              f"{VELOCITY_NODE} — is ROS sourced in this shell? Sweeping at "
              f"the controller's current speed instead; timing estimates "
              f"still assume {args.sweep_vel_mm_s:.0f}mm/s.")
        prev_vel = None   # nothing to restore

    poll_s = 1.0 / max(args.poll_hz, 1.0)
    try:
        rows, samples = map_fov(
            client, args.sweep_vel_mm_s, poll_s, args.row_step_mm,
            workspace_mm, args.edge_inset_mm,
            args.hysteresis_samples, args.blind_rows)
    except SweepAbort as e:
        print(f"\n[ABORT] {e} — no further moves queued.")
        return 1
    except KeyboardInterrupt:
        print("\n[ABORT] interrupted — no further moves queued.")
        return 1
    finally:
        if prev_vel is not None:
            if ros2_param_set(VELOCITY_NODE, VELOCITY_PARAM, prev_vel):
                print(f"[VEL] {VELOCITY_PARAM} restored to {prev_vel:.3f} m/s")
            else:
                print(f"[VEL] [WARN] Failed to restore {VELOCITY_PARAM} to "
                      f"{prev_vel:.3f} — restore it manually: "
                      f"ros2 param set {VELOCITY_NODE} {VELOCITY_PARAM} {prev_vel}")

    if not rows:
        print("[ERROR] No depth row found any tracking — nothing to map.")
        return 1

    cam_xy = fit_camera_origin(rows)
    cam_is_estimate = cam_xy is not None
    if cam_is_estimate:
        print(f"\n[MAP] Estimated camera position: X={cam_xy[0]:.0f}mm, "
              f"Y={cam_xy[1]:.0f}mm (fit from the FOV cone across "
              f"{len(rows)} rows)")
        plot_origin = cam_xy
    else:
        here = client.state().get("position", {})
        plot_origin = (float(here.get("x", 0.0)) * 1000.0,
                       float(here.get("y", 0.0)) * 1000.0)
        print(f"\n[MAP] [WARN] Not enough genuine camera-limit boundaries to "
              f"fit the camera position (need >=2 rows per side) — plotting "
              f"relative to the cart's current position instead.")

    save_boundary_json(Path(args.out_json), rows, samples, cam_xy, {
        "sweep_vel_mm_s": args.sweep_vel_mm_s,
        "row_step_mm": args.row_step_mm,
        "workspace_mm": workspace_mm,
        "hysteresis_samples": args.hysteresis_samples,
    })
    plot_fov_map(samples, rows, plot_origin, cam_is_estimate, Path(args.out_plot))

    print(f"\n[DONE] FOV boundary mapped: {len(rows)} usable depth rows, "
          f"y=[{rows[0][0]:.0f}, {rows[-1][0]:.0f}]mm. Next: "
          f"python3 run_calibration.py --host {args.host} --port {args.port}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
