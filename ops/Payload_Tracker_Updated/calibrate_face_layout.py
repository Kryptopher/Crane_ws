#!/usr/bin/env python3
"""
Face layout calibrator — recover the TRUE face-local tag positions by observation.

Why this exists
---------------
phase1_tracker.py needs each tag's centre expressed in a face-local frame
(+X right, +Y up, Z = 0).  Hand-derived values (e.g. read off a cube-body
calibration JSON) are easy to get wrong: an axis swap or sign flip scrambles the
triangle so the pooled solvePnP can never fit, leaving a large irreducible
reprojection error.

This tool sidesteps all of that.  It points the camera at the face, solves each
tag's full 6-DOF pose INDEPENDENTLY, fits the common face plane, and reads the
real X/Y position of every tag straight off that plane.  No assumptions about
which body axis maps to which face axis — the geometry is measured directly.

What it cannot know on its own: absolute scale.  A per-tag PnP solve scales
linearly with the assumed tag_size, so the recovered triangle has the correct
SHAPE but its size is only as right as tag_size_m.  If 115 mm spacing on a
100 mm face looks impossible, tag_size_m is too big.  Measure ONE real
centre-to-centre distance with a ruler and pass it with --known-dist BL BR MM to
pin the scale and back out the true tag_size.

Usage
-----
  python calibrate_face_layout.py                       # reconstruct, centroid origin
  python calibrate_face_layout.py --known-dist 1 2 60   # tags 1↔2 are 60 mm apart
  python calibrate_face_layout.py --frames 300          # average more samples

Hold the face roughly fronto-parallel and STILL with all three tags visible.
Plane-fitting removes residual perspective, so it need not be perfectly square-on.
Ctrl-C (or reaching --frames) prints the final reconstruction + ready YAML.

Coordinate frames
-----------------
  Camera : OpenCV — +X right, +Y down, +Z into scene.
  Face   : +X right (BL→BR), +Y up (bottom→top), +Z out of face toward camera.
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Optional

import cv2
import depthai as dai
import numpy as np
import yaml
from pupil_apriltags import Detector


# ─────────────────────────────────────────────────────────────────────────────
#  Config / camera helpers (standalone — no import from phase1_tracker.py)
# ─────────────────────────────────────────────────────────────────────────────

def load_config(path: Path) -> dict:
    with path.open("r") as f:
        return yaml.safe_load(f) or {}


def camera_socket(name: str):
    try:
        return getattr(dai.CameraBoardSocket, name)
    except AttributeError as exc:
        valid = [n for n in dir(dai.CameraBoardSocket) if n.startswith("CAM_")]
        raise ValueError(f"Unknown socket {name!r}.  Valid: {valid}") from exc


# ─────────────────────────────────────────────────────────────────────────────
#  Geometry
# ─────────────────────────────────────────────────────────────────────────────

def solve_tag_pose(
    corners: np.ndarray, tag_size_m: float, K: np.ndarray
) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """Return (centre_xyz, normal) in camera frame for one tag, or None.

    The corner ordering ambiguity does not matter for the centre (the centroid
    of a square is invariant under any dihedral relabeling).  The normal is the
    tag's local +Z axis (R[:,2]); for a face turned toward the camera its Z
    component is negative.
    """
    h = tag_size_m / 2.0
    square = np.array(
        [[-h, +h, 0.0], [+h, +h, 0.0], [+h, -h, 0.0], [-h, -h, 0.0]],
        dtype=np.float64,
    )
    img = np.asarray(corners, dtype=np.float64).reshape(4, 2)
    flag = (cv2.SOLVEPNP_IPPE_SQUARE
            if hasattr(cv2, "SOLVEPNP_IPPE_SQUARE") else cv2.SOLVEPNP_ITERATIVE)
    try:
        ok, rvec, tvec = cv2.solvePnP(square, img, K, None, flags=flag)
    except cv2.error:
        return None
    if not ok:
        return None
    centre = tvec.reshape(3)
    if float(centre[2]) <= 0:
        return None
    R, _ = cv2.Rodrigues(rvec)
    normal = R[:, 2].reshape(3)
    return centre, normal


def reconstruct_layout(
    centres: dict[int, np.ndarray],
    normals: dict[int, np.ndarray],
    roles: dict[int, str],
) -> dict:
    """Build a face-local frame from measured tag centres + normals.

    Returns a dict with the per-tag 2-D face-local coordinates (metres,
    centroid origin), the basis vectors in camera coords, and the plane normal.
    """
    ids = sorted(centres)
    role_to_id = {roles[i]: i for i in ids}

    # Plane normal: average the per-tag normals (each tag lies flat on the face),
    # then orient it toward the camera (camera looks +Z, so a visible face has
    # a normal with negative Z).
    N = np.mean([normals[i] for i in ids], axis=0)
    N = N / (np.linalg.norm(N) + 1e-12)
    if N[2] > 0:
        N = -N

    # In-plane X axis from the bottom edge (bottom_left → bottom_right), so
    # face +X = "right" exactly as a viewer sees it.  Fall back to PCA if the
    # expected roles are not all present.
    if "bottom_left" in role_to_id and "bottom_right" in role_to_id:
        x_raw = centres[role_to_id["bottom_right"]] - centres[role_to_id["bottom_left"]]
    else:
        # Largest-spread direction among the centres.
        C = np.array([centres[i] for i in ids])
        x_raw = np.linalg.svd(C - C.mean(0))[2][0]
    # Remove any out-of-plane component, normalise.
    x_axis = x_raw - np.dot(x_raw, N) * N
    x_axis = x_axis / (np.linalg.norm(x_axis) + 1e-12)

    # Y completes a right-handed face frame with +Z = N (out toward camera):
    #   Z = X × Y  ⇒  Y = N × X.
    y_axis = np.cross(N, x_axis)
    y_axis = y_axis / (np.linalg.norm(y_axis) + 1e-12)

    # Make +Y point "up": the top_middle tag must sit above the bottom pair.
    if "top_middle" in role_to_id:
        top = centres[role_to_id["top_middle"]]
        bottoms = [centres[role_to_id[r]] for r in ("bottom_left", "bottom_right")
                   if r in role_to_id]
        if bottoms:
            mid = np.mean(bottoms, axis=0)
            if np.dot(top - mid, y_axis) < 0:
                y_axis = -y_axis
                N = -N  # keep frame right-handed (Z = X × Y)

    origin = np.mean([centres[i] for i in ids], axis=0)
    local = {}
    for i in ids:
        d = centres[i] - origin
        local[i] = np.array([float(np.dot(d, x_axis)), float(np.dot(d, y_axis))])

    return {
        "ids": ids,
        "local_m": local,        # id -> (x, y) metres, centroid origin
        "x_axis_cam": x_axis,
        "y_axis_cam": y_axis,
        "normal_cam": N,
        "origin_cam": origin,
    }


def fmt_vec(v: np.ndarray) -> str:
    return "[" + ", ".join(f"{x:+.3f}" for x in v) + "]"


# ─────────────────────────────────────────────────────────────────────────────
#  Report
# ─────────────────────────────────────────────────────────────────────────────

def report(rec: dict, roles: dict[int, str], tag_size_mm: float,
           known: Optional[tuple[int, int, float]]) -> None:
    ids = rec["ids"]
    local = rec["local_m"]

    # Absolute scale.  Per-tag PnP scales with tag_size, so the reconstructed
    # triangle's shape is exact but its size rides on tag_size_mm.  If the user
    # supplies one real centre-to-centre distance, rescale everything to truth
    # and report the corrected tag_size.
    scale = 1.0
    corrected_tag_size = tag_size_mm
    if known is not None:
        a, b, true_mm = known
        if a in local and b in local:
            meas_mm = float(np.linalg.norm(local[a] - local[b])) * 1000.0
            if meas_mm > 1e-6:
                scale = true_mm / meas_mm
                corrected_tag_size = tag_size_mm * scale

    print("\n[CALIB] ══════════════ RECONSTRUCTED FACE LAYOUT ══════════════")
    print(f"[CALIB] Face plane normal  (camera frame): {fmt_vec(rec['normal_cam'])}")
    print(f"[CALIB] Face +X axis 'right'(camera frame): {fmt_vec(rec['x_axis_cam'])}")
    print(f"[CALIB] Face +Y axis 'up'   (camera frame): {fmt_vec(rec['y_axis_cam'])}")
    print("[CALIB] (These tell you exactly how face X/Y/Z map to camera X/Y/Z —")
    print("[CALIB]  if any looks swapped vs. what you expect, that was the bug.)")
    print()

    print(f"[CALIB] Per-tag face-local centre (origin = tag centroid), "
          f"scale ×{scale:.4f}:")
    for i in ids:
        x_mm = local[i][0] * 1000.0 * scale
        y_mm = local[i][1] * 1000.0 * scale
        print(f"[CALIB]   id {i}  {roles.get(i,'?'):13s}  "
              f"center_mm = [{x_mm:+7.1f}, {y_mm:+7.1f}]")

    print()
    print("[CALIB] Reconstructed pair distances (mm):")
    for ai in range(len(ids)):
        for bi in range(ai + 1, len(ids)):
            a, b = ids[ai], ids[bi]
            d = float(np.linalg.norm(local[a] - local[b])) * 1000.0 * scale
            print(f"[CALIB]   {a}↔{b}: {d:6.1f}")

    if known is None:
        print()
        print("[CALIB] NOTE: absolute size assumes tag_size_m is correct.")
        print("[CALIB]   If these distances look too big/small, measure ONE real")
        print("[CALIB]   centre-to-centre distance and re-run, e.g.:")
        print("[CALIB]     python calibrate_face_layout.py --known-dist 1 2 <mm>")
    else:
        print()
        print(f"[CALIB] Scale locked from known {known[0]}↔{known[1]} = {known[2]:.1f} mm")
        print(f"[CALIB]   →  corrected tag_size_m: {corrected_tag_size/1000:.4f}  "
              f"({corrected_tag_size:.1f} mm)")

    # Ready-to-paste YAML (centroid origin).  tag_rotation_deg is irrelevant
    # now — phase1_tracker self-calibrates the corner ordering — but we emit 0.
    print()
    print("[CALIB] ─── paste into face_config.yaml ───")
    if known is not None:
        print(f"  tag_size_m: {corrected_tag_size/1000:.4f}")
    print("  face:")
    print("    tag_rotation_deg: 0")
    print("    tags:")
    for i in ids:
        x_mm = local[i][0] * 1000.0 * scale
        y_mm = local[i][1] * 1000.0 * scale
        print(f"      - id: {i}")
        print(f"        role: {roles.get(i, 'tag_%d' % i)}")
        print(f"        center_mm: [{x_mm:.1f}, {y_mm:.1f}]")
    print("[CALIB] ───────────────────────────────────")
    print("[CALIB] (Origin = tag centroid, so tracker tvec is the tag-centroid")
    print("[CALIB]  position, not the face geometric centre.  Fine for Phase 1.)")


# ─────────────────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Reconstruct face-local tag layout")
    p.add_argument("--config", type=Path,
                   default=Path(__file__).with_name("face_config.yaml"))
    p.add_argument("--ip", default="", help="OAK-D IP (overrides config)")
    p.add_argument("--frames", type=int, default=200,
                   help="Stop and report after this many all-3-visible frames")
    p.add_argument("--known-dist", nargs=3, metavar=("ID_A", "ID_B", "MM"),
                   help="A real centre-to-centre distance to lock absolute scale")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)

    tag_family = cfg.get("tag_family", "tagStandard41h12")
    tag_size_m = float(cfg.get("tag_size_m", 0.040))
    cam = cfg.get("camera", {})
    roles = {int(t["id"]): str(t.get("role", f"tag_{t['id']}"))
             for t in cfg.get("face", {}).get("tags", [])}
    valid_ids = set(roles)
    margin_min = float(cam.get("decision_margin_min", 15.0))

    known = None
    if args.known_dist:
        known = (int(args.known_dist[0]), int(args.known_dist[1]),
                 float(args.known_dist[2]))

    detector = Detector(
        families=tag_family,
        nthreads=int(cam.get("nthreads", 4)),
        quad_decimate=float(cam.get("quad_decimate", 1.5)),
        refine_edges=1,
    )

    ip = args.ip or cam.get("ip", "") or os.environ.get("OAK_IP", "")
    if ip:
        os.environ["DEPTHAI_DEVICE_NAME"] = ip

    socket_name = str(cam.get("socket", "CAM_B"))
    width  = int(cam.get("detect_width", 640))
    height = int(cam.get("detect_height", 400))
    fps    = int(cam.get("detect_fps", 60))
    socket_id = camera_socket(socket_name)

    print(f"[CALIB] family={tag_family}  tag_size={tag_size_m*1000:.1f} mm  "
          f"target ids={sorted(valid_ids)}")
    print(f"[CALIB] Collecting up to {args.frames} frames with ALL tags visible. "
          f"Hold the face still, roughly face-on.  Ctrl-C to stop early.\n")

    # Running means per tag.
    c_sum: dict[int, np.ndarray] = {}
    n_sum: dict[int, np.ndarray] = {}
    count = 0

    # Undistort maps (built once).
    map1 = map2 = None

    with dai.Pipeline() as pipeline:
        cam_node = pipeline.create(dai.node.Camera).build(socket_id)
        out_node = cam_node.requestOutput(
            (width, height), dai.ImgFrame.Type.GRAY8, fps=fps
        )
        q = out_node.createOutputQueue()
        q.setMaxSize(1)
        q.setBlocking(False)

        pipeline.start()
        device = pipeline.getDefaultDevice()
        calib = device.readCalibration()
        K = np.array(calib.getCameraIntrinsics(socket_id, width, height),
                     dtype=np.float64)
        dist = np.array(calib.getDistortionCoefficients(socket_id),
                        dtype=np.float64).reshape(-1)

        prev = time.monotonic()
        try:
            while pipeline.isRunning() and count < args.frames:
                msg = q.tryGet()
                if msg is None:
                    time.sleep(0.001)
                    continue
                gray = msg.getCvFrame()
                if map1 is None:
                    h, w = gray.shape[:2]
                    map1, map2 = cv2.initUndistortRectifyMap(
                        K, dist, None, K, (w, h), cv2.CV_16SC2)
                undist = cv2.remap(gray, map1, map2, cv2.INTER_LINEAR)

                dets = [d for d in detector.detect(undist, estimate_tag_pose=False)
                        if int(d.tag_id) in valid_ids
                        and float(d.decision_margin) >= margin_min]
                got = {}
                for d in dets:
                    pose = solve_tag_pose(d.corners, tag_size_m, K)
                    if pose is not None:
                        got[int(d.tag_id)] = pose

                # Only accept frames where every configured tag is visible, so
                # the centroid and plane are built from a consistent set.
                if len(got) == len(valid_ids):
                    for i, (centre, normal) in got.items():
                        c_sum[i] = c_sum.get(i, np.zeros(3)) + centre
                        n_sum[i] = n_sum.get(i, np.zeros(3)) + normal
                    count += 1

                now = time.monotonic()
                if now - prev >= 1.0:
                    prev = now
                    print(f"[CALIB] samples={count}/{args.frames}  "
                          f"visible_now={sorted(got)}")
        except KeyboardInterrupt:
            print("\n[CALIB] Stopped early by user.")

    if count == 0 or not c_sum:
        print("[CALIB] No frames with all tags visible — nothing to reconstruct.")
        return 1

    centres = {i: c_sum[i] / count for i in c_sum}
    normals = {i: n_sum[i] / count for i in n_sum}
    rec = reconstruct_layout(centres, normals, roles)
    print(f"\n[CALIB] Averaged {count} frames.")
    report(rec, roles, tag_size_m * 1000.0, known)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
