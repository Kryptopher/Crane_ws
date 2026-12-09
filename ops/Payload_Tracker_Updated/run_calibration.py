#!/usr/bin/env python3
"""
run_calibration.py — Script 2 of the two-script calibration workflow.
Run map_fov_boundary.py (Script 1) first.

Reads the FOV boundary map Script 1 saved (logs/fov_boundary.json) and runs
the camera-vs-encoder swing calibration at 36 points — a 6x6 grid in the
sense of 6 depth rows x 6 anchors per row, but deliberately NOT a square:
the usable area is arc-shaped, so each row's 6 anchors are spread across
THAT row's own measured X band (interpolated from the boundary map and inset
by a safety margin). Rows near the camera come out narrow and tightly
clustered, far rows wide — the grid follows the arc, spanning the entire
depth range Script 1 found.

At each anchor the proven 4-move pattern runs via the dashboard's
experiment_run (+D saved, return unsaved, -D saved, return unsaved) at a slow
velocity (default 60mm/s — faster speeds left residual swing that degraded
the fit). D is per-anchor: as large as fits inside the row's inset band and
the hard workspace limit, capped at --max-displacement-mm, so no test move
can carry the payload out of tracking or the cart past the rail.

When the grid completes (or with --fit-only, using data already on disk),
the script fits the position-dependent scale model with
fit_camera_encoder_calibration's machinery, prints the full per-position
report, and APPLIES the result: writes `scale_vs_x: {m, c}` into
face_config.yaml's calibration section (after backing the file up to
face_config.yaml.bak). Restart the tracker / mission planner afterward so it
takes effect. --no-apply skips the write.

This does NOT bypass or touch e-stop in any way — it only calls the same
goto/experiment_run/experiment_save actions the dashboard UI already uses.
/state is checked before every move and the run aborts (no further moves
queued) if e-stop is set.

Usage:
  python3 run_calibration.py --host 192.168.0.101 --port 8081
  python3 run_calibration.py --fit-only            # refit + apply, no moves
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from map_fov_boundary import (
    DEFAULT_WORKSPACE_MM, LOGS_DIR, DashboardClient, _clamp,
)
from fit_camera_encoder_calibration import (
    find_pairs, group_by_position, fit_bucket, fit_position_model,
)

FACE_CONFIG = Path(__file__).parent / "face_config.yaml"


# ── anchor planning from the FOV boundary map ────────────────────────────────

@dataclass
class Anchor:
    x_mm: float
    y_mm: float
    disp_mm: float


def plan_anchors(fov: dict, grid_rows: int, grid_cols: int, margin_mm: float,
                  min_disp_mm: float, max_disp_mm: float, workspace_mm: float,
                  floor_disp_mm: float = 30.0) -> list[Anchor]:
    """Distribute grid_rows x grid_cols anchors proportionally across the
    arc-shaped viewable area: depths evenly span the full mapped Y range;
    each depth's X band is linearly interpolated from the measured boundary
    rows, inset by a margin, and — because every anchor swings +/-D — inset
    again by min_disp_mm so even edge anchors have room for a real test move.
    Each anchor's D is the largest displacement that stays inside the row's
    inset band AND the hard workspace limit, capped at max_disp_mm.

    The band gets genuinely tiny near the camera, and the whole point of the
    depth grid is covering that region too — so narrow rows degrade
    gracefully instead of vanishing: the margin shrinks proportionally
    (never more than 10% of the band per side), and a row too narrow for a
    grid_cols spread falls back to ONE center anchor with whatever swing
    fits, down to floor_disp_mm. Only below that is a row dropped — a tiny
    clean swing still pins the scale at that depth; a corrupted or absent
    one doesn't."""
    rows = sorted(fov["rows"], key=lambda r: r["y_mm"])
    if len(rows) < 2:
        raise SystemExit("[ERROR] Boundary map has fewer than 2 depth rows — "
                         "re-run map_fov_boundary.py.")
    ys = [r["y_mm"] for r in rows]
    los = [r["x_min_mm"] for r in rows]
    his = [r["x_max_mm"] for r in rows]

    depths = (np.linspace(ys[0], ys[-1], grid_rows) if grid_rows > 1
              else np.array([(ys[0] + ys[-1]) / 2.0]))

    anchors: list[Anchor] = []
    for ri, y_mm in enumerate(depths):
        raw_lo = float(np.interp(y_mm, ys, los))
        raw_hi = float(np.interp(y_mm, ys, his))
        margin_eff = min(margin_mm, 0.1 * (raw_hi - raw_lo))
        band_lo = _clamp(raw_lo + margin_eff, 0.0, workspace_mm)
        band_hi = _clamp(raw_hi - margin_eff, 0.0, workspace_mm)
        a_lo, a_hi = band_lo + min_disp_mm, band_hi - min_disp_mm
        if a_hi < a_lo:
            # Row too narrow for a spread — fall back to a single center
            # anchor with whatever swing fits, rather than losing the depth.
            cx = (band_lo + band_hi) / 2.0
            d = min(max_disp_mm, band_hi - cx, cx - band_lo, cx,
                    workspace_mm - cx)
            if d >= floor_disp_mm:
                anchors.append(Anchor(cx, float(y_mm), d))
                print(f"[PLAN] y={y_mm:.0f}mm: band only "
                      f"{band_hi - band_lo:.0f}mm wide — single center "
                      f"anchor (D={d:.0f}mm) instead of {grid_cols}.")
            else:
                print(f"[PLAN] y={y_mm:.0f}mm: band too narrow for even a "
                      f"{floor_disp_mm:.0f}mm test move — row dropped.")
            continue
        xs = (np.linspace(a_lo, a_hi, grid_cols) if grid_cols > 1
              else np.array([(a_lo + a_hi) / 2.0]))
        if ri % 2 == 1:
            xs = xs[::-1]   # serpentine: consecutive anchors stay adjacent
        for x_mm in xs:
            d = min(max_disp_mm, band_hi - float(x_mm), float(x_mm) - band_lo,
                    float(x_mm), workspace_mm - float(x_mm))
            anchors.append(Anchor(float(x_mm), float(y_mm), float(d)))
    return anchors


# ── dashboard move execution (4-move pattern per anchor) ─────────────────────

def wait_for_experiment_state(client: DashboardClient, target: str,
                               timeout_s: float) -> tuple[bool, str]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        st = client.state()
        if st.get("estop"):
            return False, "estop"
        if st.get("experiment") == target:
            return True, "ok"
        goto = st.get("goto_status") or {}
        if goto.get("status") == "error":
            return False, goto.get("message", "move error")
        time.sleep(0.5)
    return False, f"timed out waiting for experiment={target}"


def goto_xy(client: DashboardClient, x_mm: float, y_mm: float,
             timeout_s: float, workspace_mm: float) -> tuple[bool, str]:
    x_mm = _clamp(x_mm, 0.0, workspace_mm)
    y_mm = _clamp(y_mm, 0.0, workspace_mm)
    st = client.state()
    if st.get("estop"):
        return False, "estop"
    resp = client.action("goto", {"x": x_mm / 1000.0, "y": y_mm / 1000.0})
    if resp.get("status") != "ok":
        return False, f"goto rejected: {resp.get('message')}"
    seen_running = False
    grace_deadline = time.monotonic() + 2.0
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        st = client.state()
        if st.get("estop"):
            return False, "estop"
        goto = st.get("goto_status") or {}
        state = goto.get("state")
        if state == "running":
            seen_running = True
        if state == "error" and seen_running:
            return False, goto.get("message", "goto failed")
        if state == "done" and (seen_running
                                 or time.monotonic() > grace_deadline):
            return True, "ok"
        time.sleep(0.25)
    return False, f"goto to ({x_mm:.0f}, {y_mm:.0f})mm timed out"


def tracking_ok(client: DashboardClient, checks: int = 3,
                 interval_s: float = 0.25) -> bool:
    """Multi-poll tracking check before committing to an anchor's moves —
    payload_live (freshness of /payload/state) AND pose valid, never
    camera_live (that's the disabled MJPEG stream)."""
    for _ in range(checks):
        st = client.state()
        if st.get("estop"):
            return False
        payload = st.get("payload")
        if not st.get("payload_live") or not payload or not payload.get("valid"):
            return False
        time.sleep(interval_s)
    return True


def run_move(client: DashboardClient, direction: float, disp_mm: float,
              vel_mm_s: float, label: str, save: bool,
              move_timeout_s: float) -> bool:
    """One experiment_run move; returns False only on e-stop-grade aborts."""
    st = client.state()
    if st.get("estop"):
        print("[ABORT] e-stop is active — stopping, no further moves queued.")
        return False
    tag = label if save else f"{label} (repositioning, not saved)"
    print(f"[RUN] {tag}: {direction * disp_mm:+.0f}mm X @ {vel_mm_s:.0f}mm/s")
    resp = client.action("experiment_run", {
        "axis": "x", "direction": direction,
        "displacement_mm": disp_mm, "velocity_mm_s": vel_mm_s,
    })
    if resp.get("status") != "ok":
        print(f"[SKIP] experiment_run rejected: {resp.get('message')}")
        return True
    ok, msg = wait_for_experiment_state(client, "awaiting_save", move_timeout_s)
    if msg == "estop":
        print("[ABORT] e-stop tripped during move — stopping.")
        return False
    if not ok:
        print(f"[WARN] {label} did not complete cleanly: {msg} — not saving.")
        client.action("experiment_end")
        return True
    if save:
        save_resp = client.action("experiment_save", {"title": label})
        print(f"[SAVE] {save_resp.get('message')}")
    else:
        client.action("experiment_end")
        print("[RESET] back at anchor, not saved")
    return True


def run_anchor(client: DashboardClient, anchor: Anchor, vel_mm_s: float,
                settle_s: float, move_timeout_s: float, goto_timeout_s: float,
                workspace_mm: float) -> bool:
    """goto the anchor, verify tracking, then the 4-move +D/-D pattern.
    experiment_run displacement is relative to the CURRENT position, so
    explicit unsaved return moves re-anchor between the +D and -D tests.
    Returns False only for whole-run aborts (e-stop / failed goto)."""
    ok, msg = goto_xy(client, anchor.x_mm, anchor.y_mm, goto_timeout_s,
                       workspace_mm)
    if not ok:
        print(f"[STOP] goto to anchor failed ({msg}).")
        return False
    time.sleep(settle_s)
    if not tracking_ok(client):
        print(f"[SKIP] No stable tracking at anchor "
              f"({anchor.x_mm:.0f}, {anchor.y_mm:.0f})mm — boundary "
              f"interpolation was optimistic here; skipping this anchor.")
        return True

    # calib_pos<x>_y<y>_... slug format is what
    # fit_camera_encoder_calibration.py's regexes bucket sessions by.
    base = (f"calib_pos{anchor.x_mm:.0f}_y{anchor.y_mm:.0f}_x_"
            f"{anchor.disp_mm:.0f}mm_{vel_mm_s:.0f}mms")
    seq = [(1.0, f"{base}_pos", True), (-1.0, f"{base}_return1", False),
           (-1.0, f"{base}_neg", True), (1.0, f"{base}_return2", False)]
    for direction, label, save in seq:
        if not run_move(client, direction, anchor.disp_mm, vel_mm_s, label,
                         save, move_timeout_s):
            return False
        time.sleep(settle_s)
    return True


# ── fit + apply ──────────────────────────────────────────────────────────────

def fit_scale_model(logs_dir: Path, max_lag_s: float) -> dict | None:
    """Bucket calib_* session pairs by (pos, y), fit per-bucket scale, then
    the linear scale(x) model across buckets — the same machinery
    fit_camera_encoder_calibration.py uses, minus the holdout ceremony."""
    pairs = find_pairs(logs_dir, "calib_")
    if not pairs:
        print(f"[ERROR] No calib_* session pairs found in {logs_dir}.")
        return None
    buckets = group_by_position(pairs)
    if not buckets:
        print("[ERROR] No session slugs carried pos<x>_y<y> tags — nothing "
              "to place on the scale-vs-position curve.")
        return None

    print(f"\n[FIT] {len(pairs)} session pair(s) in {len(buckets)} "
          f"position bucket(s):")
    bucket_fits: dict = {}
    for key in sorted(buckets):
        f = fit_bucket(buckets[key], max_lag_s)
        pos_mm, y_mm = key
        where = f"pos={pos_mm:.0f}mm" + (f", y={y_mm:.0f}mm" if y_mm is not None else "")
        if f is None:
            print(f"  {where:28s} — could not align, dropped")
            continue
        bucket_fits[key] = f
        print(f"  {where:28s} a={f['a']:.4f}  r2={f['r2']:.3f}  "
              f"rms={f['rms_mm']:.1f}mm  ({len(buckets[key])} run(s))")
    if len(bucket_fits) < 2:
        print("[ERROR] Need at least 2 fitted position buckets for a "
              "scale-vs-x model.")
        return None

    model = fit_position_model(bucket_fits)
    print(f"\n[FIT] Linear model: a(x_mm) = {model['m']:.6g} * x_mm + "
          f"{model['c']:.6g}   (R^2 across buckets = {model['r2']:.3f})")

    # Depth (Y) breakdown: same cart X can carry different scales at
    # different depths — if these spread widely, the x-only linear model is
    # leaving depth error on the table (a y-term would be the next step).
    by_y: dict = {}
    for (pos_mm, y_mm), f in bucket_fits.items():
        by_y.setdefault(y_mm, []).append(f["a"])
    if len(by_y) > 1:
        print("[FIT] Per-depth mean scale (spread here = depth-dependence "
              "the x-only model can't capture):")
        for y_mm in sorted(by_y, key=lambda v: (v is None, v)):
            vals = by_y[y_mm]
            print(f"    y={'untagged' if y_mm is None else f'{y_mm:.0f}mm':>9s}: "
                  f"a={np.mean(vals):.4f} (n={len(vals)})")
    return model


def apply_scale_model(face_config: Path, model: dict) -> bool:
    """Write scale_vs_x: {m, c} into face_config.yaml's calibration section
    with a plain text edit (yaml.dump would destroy the file's comments),
    after backing up to .bak. Replaces any existing uncommented scale_vs_x
    block; the commented template stays as documentation."""
    if not face_config.exists():
        print(f"[ERROR] {face_config} not found — paste manually:\n"
              f"  scale_vs_x:\n    m: {model['m']:.8g}\n    c: {model['c']:.8g}")
        return False
    text = face_config.read_text()
    anchor_re = re.compile(r"(?m)^(  camera_swing_offset_mm:.*)$")
    if not anchor_re.search(text):
        print(f"[ERROR] No 'camera_swing_offset_mm:' line found in "
              f"{face_config} — paste manually:\n"
              f"  scale_vs_x:\n    m: {model['m']:.8g}\n    c: {model['c']:.8g}")
        return False

    backup = face_config.with_suffix(face_config.suffix + ".bak")
    shutil.copy2(face_config, backup)

    text = re.sub(
        r"(?m)^  scale_vs_x:[^\n]*\n(?:^ {4}\S[^\n]*\n)*", "", text)
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    block = (f"\\1\n"
             f"  scale_vs_x:                     # applied by run_calibration.py {stamp}\n"
             f"    m: {model['m']:.8g}\n"
             f"    c: {model['c']:.8g}\n")
    text = anchor_re.sub(block, text, count=1)
    face_config.write_text(text)
    print(f"\n[APPLY] scale_vs_x written to {face_config} "
          f"(backup at {backup.name}).")
    print("[APPLY] Restart the tracker / mission planner so it takes effect.")
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", help="Jetson IP running the dashboard "
                     "(not needed with --fit-only)")
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--fov-file", default=str(LOGS_DIR / "fov_boundary.json"),
                     help="Boundary map from map_fov_boundary.py (Script 1)")
    ap.add_argument("--grid-rows", type=int, default=6,
                     help="Depth rows spanning the mapped Y range")
    ap.add_argument("--grid-cols", type=int, default=6,
                     help="Anchors per depth row, spread across that row's "
                          "own measured X band (arc-shaped, not square)")
    ap.add_argument("--margin-mm", type=float, default=50.0,
                     help="Inset from the mapped boundary — moves stay this "
                          "far inside where tracking was actually lost")
    ap.add_argument("--min-displacement-mm", type=float, default=80.0,
                     help="Minimum swing for anchors in a full-row spread; "
                          "rows too narrow for this fall back to one center "
                          "anchor (see --floor-displacement-mm)")
    ap.add_argument("--floor-displacement-mm", type=float, default=30.0,
                     help="Absolute smallest usable swing — a narrow row "
                          "keeps a single center anchor down to this before "
                          "being dropped entirely")
    ap.add_argument("--max-displacement-mm", type=float, default=400.0)
    ap.add_argument("--velocity-mm-s", type=float, default=60.0,
                     help="Test-move speed — slow, so residual swing damps "
                          "out between moves instead of degrading the fit")
    ap.add_argument("--settle-s", type=float, default=2.0)
    ap.add_argument("--move-timeout", type=float, default=45.0,
                     help="Per-move wait (move + the dashboard's mandatory "
                          "10s residual capture + overhead)")
    ap.add_argument("--goto-timeout", type=float, default=90.0)
    ap.add_argument("--workspace-mm", type=float, default=DEFAULT_WORKSPACE_MM,
                     help="Hard physical travel limit (mm) per axis from "
                          "homed — every anchor AND its swing reach is "
                          "clamped inside this, independent of tracking. "
                          f"Default {DEFAULT_WORKSPACE_MM:.0f}mm (1.15m, "
                          "per operator); the dashboard's live workspace_m "
                          "is also honored if smaller.")
    ap.add_argument("--max-lag-s", type=float, default=0.5)
    ap.add_argument("--fit-only", action="store_true",
                     help="Skip all motion; fit + apply from sessions "
                          "already in logs/")
    ap.add_argument("--no-apply", action="store_true",
                     help="Print the fit but do not modify face_config.yaml")
    args = ap.parse_args()

    if not args.fit_only:
        if not args.host:
            print("[ERROR] --host is required (or use --fit-only).")
            return 1
        fov_path = Path(args.fov_file)
        if not fov_path.exists():
            print(f"[ERROR] {fov_path} not found — run map_fov_boundary.py "
                  f"(Script 1) first.")
            return 1
        fov = json.loads(fov_path.read_text())

        client = DashboardClient(f"http://{args.host}:{args.port}")
        st = client.state()
        if not (st.get("homed") and st.get("enabled")):
            print("[ERROR] Gantry must be homed and enabled first.")
            return 1
        if st.get("estop"):
            print("[ERROR] e-stop is currently active — clear it first.")
            return 1
        # The dashboard rejects/clamps moves beyond its own workspace_m —
        # plan against whichever bound is smaller.
        workspace_mm = args.workspace_mm
        if st.get("workspace_m"):
            workspace_mm = min(workspace_mm,
                               float(st["workspace_m"]) * 1000.0)

        anchors = plan_anchors(fov, args.grid_rows, args.grid_cols,
                                args.margin_mm, args.min_displacement_mm,
                                args.max_displacement_mm, workspace_mm,
                                args.floor_displacement_mm)
        if len(anchors) < 4:
            print(f"[ERROR] Only {len(anchors)} usable anchor(s) fit inside "
                  f"the mapped area — the FOV may be too small for a grid; "
                  f"check {fov_path} / the FOV plot.")
            return 1
        est_min = len(anchors) * 4 * (args.move_timeout / 2 + args.settle_s) / 60.0
        print(f"\n[PLAN] {len(anchors)} anchors across "
              f"{len({a.y_mm for a in anchors})} depth rows "
              f"(target was {args.grid_rows}x{args.grid_cols}), "
              f"displacements {min(a.disp_mm for a in anchors):.0f}-"
              f"{max(a.disp_mm for a in anchors):.0f}mm, "
              f"~{est_min:.0f}min of moves. Watch the cart; hit e-stop at "
              f"any time to abort safely.")

        for i, anchor in enumerate(anchors, 1):
            print(f"\n=== Anchor {i}/{len(anchors)}: "
                  f"({anchor.x_mm:.0f}, {anchor.y_mm:.0f})mm, "
                  f"D={anchor.disp_mm:.0f}mm ===")
            if not run_anchor(client, anchor, args.velocity_mm_s,
                               args.settle_s, args.move_timeout,
                               args.goto_timeout, workspace_mm):
                print("[STOP] Calibration run aborted; fitting whatever was "
                      "collected so far...")
                break
        else:
            print("\n[DONE] All anchors complete.")

    model = fit_scale_model(LOGS_DIR, args.max_lag_s)
    if model is None:
        return 1
    if args.no_apply:
        print("\n[SKIP] --no-apply: face_config.yaml untouched. To apply "
              "manually:\n"
              f"  scale_vs_x:\n    m: {model['m']:.8g}\n    c: {model['c']:.8g}")
        return 0
    return 0 if apply_scale_model(FACE_CONFIG, model) else 1


if __name__ == "__main__":
    sys.exit(main())
