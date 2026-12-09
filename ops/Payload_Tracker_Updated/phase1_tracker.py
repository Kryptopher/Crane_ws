#!/usr/bin/env python3
"""
Payload cube face tracker — Phase 1 (single face, 3 AprilTags, one solvePnP).

All visible tag corners on the configured face are pooled into a SINGLE
cv2.solvePnP call that solves rotation and translation simultaneously as one
rigid body.  This is the key difference from approaches that solve per-tag
and then compare centroid distances: because perspective foreshortening changes
tag-to-tag centroid distances under BOTH rotation and translation, you cannot
cleanly separate them after the fact.  solvePnP solves for R and t as
independent quantities in one optimisation, so they do not conflate.

Usage
-----
  python phase1_tracker.py                      # live tracking
  python phase1_tracker.py --identify           # discover tag IDs, no pose
  python phase1_tracker.py --debug-corners      # draw corner index on each tag
  python phase1_tracker.py --config custom.yaml # alternate config file
  python phase1_tracker.py --ip 192.168.0.153   # explicit OAK-D IP

Browse the MJPEG stream at  http://<host-ip>:8092/

Validation tests (run in order after editing face_config.yaml)
--------------------------------------------------------------
  TEST 1 — Pure rotation
    Rotate face in place, no translation.
    Expected: tvec stays within ±10 mm while euler_deg changes.
    Failure sign: tvec jumps >30 mm during a pure rotation → wrong 3D↔2D
    correspondences.  Check tag IDs, center_mm, and tag_rotation_deg.

  TEST 2 — Pure translation (toward/away from camera)
    Hold face flat and face-on; move it straight in and out.
    Expected: t_z changes; t_x and t_y stay within ±5 mm; euler stays ±3 deg.
    Failure sign: euler_deg drifts during pure depth translation → sign error
    or axis convention mismatch.

  TEST 3 — Combined
    Rotate and translate simultaneously.
    Expected: tvec and euler_deg both change, independently and plausibly.

Coordinate-frame conventions (also printed on startup)
-------------------------------------------------------
  Camera frame : OpenCV standard — +X right, +Y down, +Z into scene
  Face-local   : +X right (looking at face from camera), +Y up, Z = 0
  solvePnP     : X_cam = R @ X_face + t
  tvec         : position of face geometric centre in camera frame, metres
  tvec[2]      : forward depth from camera to face centre
  Euler output : (roll_X, pitch_Y, yaw_Z) from R = Rz @ Ry @ Rx, degrees
  Face normal  : R @ [0, 0, 1]  →  must have negative Z for a visible face
  Corner order : pupil_apriltags det.corners[0..3] in CCW image order:
                 0=BL  1=BR  2=TR  3=TL  (face-local +X right, +Y up)
                 For tag_rotation_deg=0 (upright), corner 0 ↔ face BL (-h,-h).
                 For tag_rotation_deg=180 (upside-down), corner 0 ↔ face TR (+h,+h).

Phase 2 (multi-face) is implemented by CubeEstimator: one detector pass per
frame, detections partitioned by face ID group, one SingleFacePoseEstimator
per face (each with its own corner-perm lock), and the cube centre fused as a
weighted average of every visible face's (tvec − 50 mm · R[:,2]).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import socket
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
from pathlib import Path
from typing import Optional

import cv2
import depthai as dai
import numpy as np
import yaml
from pupil_apriltags import Detector


# ─────────────────────────────────────────────────────────────────────────────
#  Convention message (printed once at startup for sign-flip debugging)
# ─────────────────────────────────────────────────────────────────────────────

_CONV_MSG = """\
[CONV] ── Coordinate-frame conventions ──────────────────────────────────────
[CONV]   Camera frame : OpenCV — +X right, +Y down, +Z into scene
[CONV]   Face-local   : +X right (looking at face), +Y up, Z = 0 (flat face)
[CONV]   solvePnP     : X_cam = R @ X_face + t
[CONV]     tvec = position of face geometric centre in camera frame (metres)
[CONV]     tvec[2] = forward depth to face centre
[CONV]   Euler angles : (roll_X, pitch_Y, yaw_Z)  R = Rz @ Ry @ Rx  (deg)
[CONV]   Face normal in camera frame: R @ [0,0,1] — must have NEGATIVE Z
[CONV]     when face is pointing toward camera.  Positive Z = IPPE flip.
[CONV]   Corner ordering : auto-resolved.  The estimator searches all 8 corner
[CONV]     relabelings (dihedral group) and locks the lowest-reproj one, so the
[CONV]     printed-tag orientation is handled automatically (tag_rotation_deg
[CONV]     is ignored).  Watch for the one-time [CALIB] Locked ... message.
[CONV] ─────────────────────────────────────────────────────────────────────
"""


# ─────────────────────────────────────────────────────────────────────────────
#  Config
# ─────────────────────────────────────────────────────────────────────────────

_DEFAULT_CFG: dict = {
    "tag_family": "tagStandard41h12",
    "tag_size_m": 0.040,
    "camera": {
        "ip": "",
        "socket": "CAM_B",
        "detect_width": 640,
        "detect_height": 400,
        "detect_fps": 60,
        "quad_decimate": 1.5,
        "nthreads": 4,
        "decision_margin_min": 15.0,
    },
    "face": {
        "tag_rotation_deg": 0,
        "tags": [
            {"id": 0, "role": "top_middle",    "center_mm": [0.0,   32.3]},
            {"id": 1, "role": "bottom_left",   "center_mm": [-28.0, -16.2]},
            {"id": 2, "role": "bottom_right",  "center_mm": [28.0,  -16.2]},
        ],
    },
    "solver": {
        "max_reproj_error_px": 6.0,
        "min_visible_tags": 1,
    },
    "display": {
        "stream_port": 8092,
        "axis_length_m": 0.05,
        "jpeg_quality": 72,
    },
}


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: Optional[Path]) -> dict:
    cfg = dict(_DEFAULT_CFG)
    if path is not None:
        with path.open("r") as f:
            user = yaml.safe_load(f) or {}
        cfg = _deep_merge(cfg, user)
    return cfg


# ─────────────────────────────────────────────────────────────────────────────
#  Face layout: precomputed 3D object points per tag
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class TagSpec:
    tag_id: int
    role: str    # "top_middle" | "bottom_left" | "bottom_right"
    cx: float   # face-local X centre, metres
    cy: float   # face-local Y centre, metres


# Base corner offsets in face-local frame (unit half-size = 1).
# This is the proven wall_tracker.py convention: corner j of the canonical
# ordering [TL, TR, BR, BL] with face-local +X right, +Y up.
#
# We do NOT rely on knowing how pupil_apriltags' det.corners[0..3] map onto
# these physical corners (it depends on the printed tag orientation, which is
# 180° on this cube and could differ per assembly).  Instead the estimator
# searches all 8 relabelings (the dihedral group of the square) once at startup
# and locks onto the one with the lowest reprojection error — see
# CORNER_PERMS and SingleFacePoseEstimator._best_solution().
_BASE_CORNERS = np.array([
    [-1.0, +1.0, 0.0],   # TL
    [+1.0, +1.0, 0.0],   # TR
    [+1.0, -1.0, 0.0],   # BR
    [-1.0, -1.0, 0.0],   # BL
], dtype=np.float64)

# All 8 corner relabelings of a square (4 rotations × 2 reflections).
# Each maps detected-corner index → canonical object-corner slot.  Searching
# this set absorbs any tag print rotation/flip so we never have to hand-tune
# tag_rotation_deg or worry about the library's corner ordering.
_CORNER_PERMS: tuple[tuple[int, int, int, int], ...] = (
    (0, 1, 2, 3),  # identity
    (1, 2, 3, 0),  # rot 90
    (2, 3, 0, 1),  # rot 180
    (3, 0, 1, 2),  # rot 270
    (3, 2, 1, 0),  # flip
    (0, 3, 2, 1),  # flip + rot 90
    (1, 0, 3, 2),  # flip + rot 180
    (2, 1, 0, 3),  # flip + rot 270
)


class FaceLayout:
    def __init__(self, cfg: dict) -> None:
        face = cfg["face"]
        self.tag_size_m: float = float(cfg["tag_size_m"])
        self.rotation_deg: float = float(face.get("tag_rotation_deg", 0))
        self.tags: dict[int, TagSpec] = {}
        for t in face["tags"]:
            self.tags[int(t["id"])] = TagSpec(
                tag_id=int(t["id"]),
                role=str(t["role"]),
                cx=float(t["center_mm"][0]) / 1000.0,
                cy=float(t["center_mm"][1]) / 1000.0,
            )
        # 3×3 rotation matrix for tag_rotation_deg (applied to corner offsets)
        a = math.radians(self.rotation_deg)
        c, s = math.cos(a), math.sin(a)
        self._Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    def object_corners(self, tag_id: int) -> np.ndarray:
        """Return 4×3 array of corner 3-D positions in face-local frame.

        The ordering matches pupil_apriltags det.corners[0..3].
        All Z values are 0 (flat face, Phase 1).
        """
        tag = self.tags[tag_id]
        h = self.tag_size_m / 2.0
        offsets = _BASE_CORNERS * h              # scale to real half-size
        rotated = offsets @ self._Rz.T           # apply tag print orientation
        centre = np.array([tag.cx, tag.cy, 0.0])
        return centre + rotated                   # shape (4, 3)

    @property
    def valid_ids(self) -> frozenset[int]:
        return frozenset(self.tags)


# ─────────────────────────────────────────────────────────────────────────────
#  Math helpers
# ─────────────────────────────────────────────────────────────────────────────

def rmat_to_euler_xyz_deg(R: np.ndarray) -> np.ndarray:
    """Decompose R = Rz @ Ry @ Rx → (roll_X, pitch_Y, yaw_Z) in degrees."""
    R = np.asarray(R, dtype=np.float64).reshape(3, 3)
    sy = float(np.clip(-R[2, 0], -1.0, 1.0))
    pitch = math.degrees(math.asin(sy))
    cp = math.cos(math.radians(pitch))
    if abs(cp) > 1e-6:
        roll = math.degrees(math.atan2(float(R[2, 1]), float(R[2, 2])))
        yaw  = math.degrees(math.atan2(float(R[1, 0]), float(R[0, 0])))
    else:  # gimbal lock at pitch ≈ ±90°
        roll = 0.0
        yaw  = math.degrees(math.atan2(-float(R[0, 1]), float(R[1, 1])))
    return np.array([roll, pitch, yaw], dtype=np.float64)


def _rms_reproj(
    obj: np.ndarray,
    img: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    K: np.ndarray,
    dist: Optional[np.ndarray],
) -> float:
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    delta = proj.reshape(-1, 2) - img.reshape(-1, 2)
    return float(np.sqrt(np.mean(np.sum(delta * delta, axis=1))))


# ─────────────────────────────────────────────────────────────────────────────
#  Pose result
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class PoseResult:
    rvec: np.ndarray        # Rodrigues vector, shape (3,)
    tvec: np.ndarray        # metres, shape (3,);  tvec[2] = depth to face centre
    rmat: np.ndarray        # 3×3 rotation matrix
    euler_deg: np.ndarray   # (roll_X, pitch_Y, yaw_Z) degrees
    reproj_px: float        # RMS reprojection error in pixels
    visible_ids: list[int]  # tag IDs used in this solve
    n_corners: int          # number of 2-D↔3-D correspondences used
    ambiguous: bool         # True if IPPE twin solutions scored very close
    cube_tvec: np.ndarray   # metres, shape (3,); cube centre in camera frame
                            #   = tvec - face_to_center_m * R[:,2]  (50 mm into box)


@dataclass
class CubePoseResult(PoseResult):
    """Multi-face solve.  rvec/tvec/rmat/euler/reproj describe the PRIMARY
    (lowest-reprojection) face; cube_tvec is the fused cube centre across all
    visible faces; visible_ids/n_corners span every face used."""
    face_name: str = ""
    face_poses: dict[str, PoseResult] = field(default_factory=dict)


# ─────────────────────────────────────────────────────────────────────────────
#  Motion (absolute velocity + displacement of the cube centre)
# ─────────────────────────────────────────────────────────────────────────────

class MotionTracker:
    """Absolute speed and displacement of a tracked 3-D point.

    Instantaneous frame-to-frame velocity: delta_pos / delta_t between
    consecutive frames.  Works well when the payload is close enough to the
    camera that the tags occupy many pixels (low corner-detection noise).

    Feed this the FACE centre (tvec), not the cube centre: the cube centre is
    the face pushed 50 mm along the normal, so any orientation jitter / IPPE
    flip is amplified by that lever arm into large phantom velocity spikes.

    A tracking gap clears history so we never compute velocity across it.
    """

    def __init__(self, gap_s: float = 0.25, **_kw) -> None:
        self._gap_s = float(gap_s)
        self._prev_pos: Optional[np.ndarray] = None
        self._prev_t: Optional[float] = None
        self._origin: Optional[np.ndarray] = None
        self.vx_mm_s: float = 0.0
        self.vz_mm_s: float = 0.0
        self.displacement_x_mm: float = 0.0
        self.displacement_z_mm: float = 0.0

    def reset_origin(self) -> None:
        if self._prev_pos is not None:
            self._origin = self._prev_pos.copy()
        else:
            # Not currently tracking: drop the old origin so the next update()
            # establishes it at the first reacquired position.  Keeping the
            # stale origin here made a calibration half-apply (new gantry
            # anchor + old camera displacement = large constant offset).
            self._origin = None
        self.displacement_x_mm = 0.0
        self.displacement_z_mm = 0.0

    def update(self, pos_m: np.ndarray, t: float) -> None:
        pos = np.asarray(pos_m, dtype=float).reshape(3)

        if self._prev_t is not None and (t - self._prev_t) >= self._gap_s:
            self._prev_pos = None
            self._prev_t = None

        if self._origin is None:
            self._origin = pos.copy()
        self.displacement_x_mm = -(pos[0] - self._origin[0]) * 1000.0
        # Depth (tvec[2]) decreases as payload approaches camera; negate so
        # positive gantry Y (forward) maps to positive depth displacement.
        self.displacement_z_mm = -(pos[2] - self._origin[2]) * 1000.0

        if self._prev_pos is not None and self._prev_t is not None:
            dt = t - self._prev_t
            if dt > 1e-6:
                self.vx_mm_s = -(pos[0] - self._prev_pos[0]) / dt * 1000.0
                self.vz_mm_s = -(pos[2] - self._prev_pos[2]) / dt * 1000.0
            else:
                self.vx_mm_s = 0.0
                self.vz_mm_s = 0.0
        else:
            self.vx_mm_s = 0.0
            self.vz_mm_s = 0.0

        self._prev_pos = pos.copy()
        self._prev_t = t

    def on_lost(self) -> None:
        self._prev_pos = None
        self._prev_t = None
        self.vx_mm_s = 0.0
        self.vz_mm_s = 0.0


# ─────────────────────────────────────────────────────────────────────────────
#  Single-face pose estimator
# ─────────────────────────────────────────────────────────────────────────────

class SingleFacePoseEstimator:
    def __init__(self, layout: FaceLayout, cfg: dict,
                 detector: Optional[Detector] = None) -> None:
        self.layout = layout
        solver = cfg.get("solver", {})
        cam = cfg.get("camera", {})
        self.max_reproj_px: float = float(solver.get("max_reproj_error_px", 6.0))
        self.min_tags: int = int(solver.get("min_visible_tags", 1))
        self.decision_margin_min: float = float(cam.get("decision_margin_min", 15.0))
        # Distance from the face plane to the cube centre, along the inward
        # normal (half the cube edge for a centred face).
        self.face_to_center_m: float = float(
            cfg.get("cube", {}).get("face_to_center_mm", 50.0)) / 1000.0
        # A shared detector may be passed in (CubeEstimator runs ONE detection
        # pass per frame and partitions the results across face estimators).
        self.detector = detector if detector is not None else Detector(
            families=cfg.get("tag_family", "tagStandard41h12"),
            nthreads=int(cam.get("nthreads", 4)),
            quad_decimate=float(cam.get("quad_decimate", 1.5)),
            refine_edges=1,
        )
        self._prev_rmat: Optional[np.ndarray] = None
        self._map1: Optional[np.ndarray] = None
        self._map2: Optional[np.ndarray] = None
        self._undist_key: Optional[tuple] = None
        # Why the most recent estimate_pose() returned None (for diagnostics).
        self.last_reject: str = "no detections"
        # Corner-ordering self-calibration.  The correct dihedral relabeling can
        # only be told apart when the FULL tag set is visible (a lone tag is a
        # symmetric square that fits every perm to ~0px).  So we (re)select the
        # perm on every full-visibility frame and reuse it for partial views.
        self._perm: Optional[tuple[int, int, int, int]] = None
        self._announced_perm: Optional[tuple[int, int, int, int]] = None
        self._n_required: int = len(layout.valid_ids)

    # ── Undistortion ────────────────────────────────────────────────────────

    def _ensure_undistort_maps(self, gray: np.ndarray, K: np.ndarray, dist: np.ndarray) -> None:
        key = (gray.shape, K.tobytes(), dist.tobytes())
        if self._undist_key == key:
            return
        h, w = gray.shape[:2]
        self._map1, self._map2 = cv2.initUndistortRectifyMap(
            K, dist, None, K, (w, h), cv2.CV_16SC2
        )
        self._undist_key = key

    def undistort(self, gray: np.ndarray, K: np.ndarray, dist: np.ndarray) -> np.ndarray:
        self._ensure_undistort_maps(gray, K, dist)
        return cv2.remap(gray, self._map1, self._map2, cv2.INTER_LINEAR)

    # ── Detection ───────────────────────────────────────────────────────────

    def detect_face(self, undist: np.ndarray) -> list:
        """Detect only the tags configured for this face."""
        all_dets = self.detector.detect(undist, estimate_tag_pose=False)
        return [
            d for d in all_dets
            if int(d.tag_id) in self.layout.valid_ids
            and float(d.decision_margin) >= self.decision_margin_min
        ]

    def detect_all(self, undist: np.ndarray) -> list:
        """Detect every visible AprilTag (for --identify mode)."""
        return self.detector.detect(undist, estimate_tag_pose=False)

    # ── Geometry measurement (--measure) ──────────────────────────────────────

    def measure_tag_centers(
        self, detections: list, K: np.ndarray
    ) -> dict[int, np.ndarray]:
        """Solve each tag's pose INDEPENDENTLY and return its centre in the
        camera frame (metres).  Used to recover the true inter-tag spacing.

        The tag centre is invariant under the corner-ordering ambiguity (all
        dihedral relabelings of a square share the same centroid), so this is
        robust even before the pooled solver has locked its corner perm.
        """
        h = self.layout.tag_size_m / 2.0
        square = np.array(
            [[-h, +h, 0.0], [+h, +h, 0.0], [+h, -h, 0.0], [-h, -h, 0.0]],
            dtype=np.float64,
        )
        centers: dict[int, np.ndarray] = {}
        for d in detections:
            tid = int(d.tag_id)
            if tid not in self.layout.valid_ids:
                continue
            img = np.asarray(d.corners, dtype=np.float64).reshape(4, 2)
            flag = (cv2.SOLVEPNP_IPPE_SQUARE
                    if hasattr(cv2, "SOLVEPNP_IPPE_SQUARE")
                    else cv2.SOLVEPNP_ITERATIVE)
            try:
                ok, _rv, tv = cv2.solvePnP(square, img, K, None, flags=flag)
            except cv2.error:
                ok = False
            if ok and float(tv.reshape(3)[2]) > 0:
                centers[tid] = tv.reshape(3)
        return centers

    # ── Pose estimation ─────────────────────────────────────────────────────

    def estimate_pose(
        self,
        detections: list,
        K: np.ndarray,
    ) -> Optional[PoseResult]:
        """Pool all visible face-tag corners into a single solvePnP call.

        Expects corners detected on an already-undistorted image (produced by
        self.undistort()).  solvePnP is therefore called with dist=None; applying
        the raw distortion coefficients again on undistorted pixel coordinates
        would double-correct and shift the solution, especially near image edges.
        """
        by_id = {int(d.tag_id): d for d in detections}
        visible_ids = sorted(by_id)
        if len(visible_ids) < self.min_tags:
            self.last_reject = f"only {len(visible_ids)} tag(s), need {self.min_tags}"
            return None

        # Pre-fetch canonical object corners and raw image corners per tag.
        obj_by_tag = {tid: self.layout.object_corners(tid) for tid in visible_ids}
        img_by_tag = {
            tid: np.asarray(by_id[tid].corners, dtype=np.float64).reshape(4, 2)
            for tid in visible_ids
        }

        # The corner perm can only be RELIABLY chosen with the full tag set —
        # a lone tag is a symmetric square that fits every relabeling to ~0px,
        # so partial views must NOT pick a perm.
        full_view = len(visible_ids) >= self._n_required

        if full_view:
            # Search the whole dihedral group; with all tags the correct perm
            # wins by a wide margin (≈0.3px vs ≈11px).
            search_perms = _CORNER_PERMS
        elif self._perm is not None:
            # Partial view: trust the perm established from a full-view frame.
            search_perms = (self._perm,)
        else:
            # Partial view, no perm established yet: best-effort search (may be
            # ambiguous — pose is provisional until a full-view frame locks it).
            search_perms = _CORNER_PERMS

        best = None          # (reproj, perm, rvec, tvec, n_candidates, runnerup_gap)
        for perm in search_perms:
            obj_list, img_list = [], []
            for tid in visible_ids:
                obj_list.append(obj_by_tag[tid])
                img_list.append(img_by_tag[tid][list(perm)])
            obj = np.vstack(obj_list).reshape(-1, 3)
            img = np.vstack(img_list).reshape(-1, 2)

            candidates = self._solve(obj, img, K, None)  # None: image is undistorted
            if not candidates:
                continue
            scores = [self._score(rv, tv, rp) for rv, tv, rp in candidates]
            bi = int(np.argmin(scores))
            rvec, tvec, reproj = candidates[bi]
            gap = (sorted(scores)[1] - scores[bi]) if len(candidates) > 1 else 1e9
            if best is None or reproj < best[0]:
                best = (reproj, perm, rvec, tvec, len(candidates), gap)

        if best is None:
            self.last_reject = "solvePnP produced no candidate (all behind camera / cv2 error)"
            return None

        reproj, perm, rvec, tvec, n_cand, gap = best

        if reproj > self.max_reproj_px:
            self.last_reject = (
                f"best reproj {reproj:.1f}px > max {self.max_reproj_px:.1f}px "
                f"with corner perm {perm} "
                f"(check center_mm / tag_size / IDs); ids={visible_ids}"
            )
            return None

        # (Re)affirm the perm only from a clean full-visibility frame.  Doing it
        # every full frame makes it self-healing: a momentarily wrong choice is
        # overwritten by the next good full-view frame rather than latching.
        if full_view and reproj <= self.max_reproj_px:
            if perm != self._perm:
                kind = "Locked" if self._announced_perm is None else "Updated"
                print(f"[CALIB] {kind} corner ordering perm={perm} "
                      f"(reproj {reproj:.2f}px, {len(visible_ids)}/"
                      f"{self._n_required} tags).")
                self._announced_perm = perm
            self._perm = perm

        ambiguous = gap < 2.0

        rmat, _ = cv2.Rodrigues(rvec.reshape(3, 1))
        self._prev_rmat = rmat.copy()

        # Push from the face plane into the box along the inward normal to reach
        # the cube centre.  R[:,2] is the OUTWARD normal (toward camera), so we
        # subtract it: the point moves away from the camera (deeper) by 50 mm.
        tvec_flat = tvec.reshape(3)
        cube_tvec = tvec_flat - self.face_to_center_m * rmat[:, 2]

        return PoseResult(
            rvec=rvec.reshape(3),
            tvec=tvec_flat,
            rmat=rmat,
            euler_deg=rmat_to_euler_xyz_deg(rmat),
            reproj_px=reproj,
            visible_ids=visible_ids,
            n_corners=4 * len(visible_ids),
            ambiguous=ambiguous,
            cube_tvec=cube_tvec,
        )

    def _solve(
        self,
        obj: np.ndarray,
        img: np.ndarray,
        K: np.ndarray,
        dist: Optional[np.ndarray],
    ) -> list[tuple[np.ndarray, np.ndarray, float]]:
        """Run IPPE (returns both solutions for planar targets) + ITERATIVE fallback."""
        cands: list[tuple[np.ndarray, np.ndarray, float]] = []

        # IPPE is the right solver for coplanar points: it explicitly finds the
        # two solutions that are exact for a planar target.  We pick between them
        # via _score().  Prefer this over ITERATIVE when available.
        if hasattr(cv2, "solvePnPGeneric") and hasattr(cv2, "SOLVEPNP_IPPE"):
            try:
                ok, rvecs, tvecs, *_ = cv2.solvePnPGeneric(
                    obj, img, K, dist, flags=cv2.SOLVEPNP_IPPE
                )
                if ok:
                    for rv, tv in zip(rvecs, tvecs):
                        t = tv.reshape(3)
                        if t[2] <= 0:
                            continue  # object must be in front of camera
                        err = _rms_reproj(obj, img, rv, tv, K, dist)
                        cands.append((rv.reshape(3), t, err))
            except cv2.error:
                pass

        # ITERATIVE fallback: always try, gives a third candidate and is the
        # only option when SOLVEPNP_IPPE is not present (older OpenCV builds).
        try:
            ok, rv, tv = cv2.solvePnP(
                obj, img, K, dist, flags=cv2.SOLVEPNP_ITERATIVE
            )
            if ok:
                t = tv.reshape(3)
                if t[2] > 0:
                    err = _rms_reproj(obj, img, rv, tv, K, dist)
                    cands.append((rv.reshape(3), t, err))
        except cv2.error:
            pass

        return cands

    def _score(self, rvec: np.ndarray, tvec: np.ndarray, reproj: float) -> float:
        """Lower is better.  Combines reprojection error with IPPE flip rejection."""
        score = reproj

        rmat, _ = cv2.Rodrigues(rvec.reshape(3, 1))

        # The face outward normal in face-local frame is [0, 0, 1].
        # After applying R: face_normal_cam = R @ [0,0,1] = R[:, 2].
        # For the face to be visible (camera looks along +Z), this vector must
        # point back toward the camera, i.e., its Z component must be NEGATIVE.
        # A positive R[2,2] means the face is pointing away → IPPE flip → heavy penalty.
        if float(rmat[2, 2]) > 0:
            score += 500.0

        # Temporal continuity: mildly prefer orientation close to the previous
        # frame.  Weight is small enough that a large genuine rotation still wins.
        if self._prev_rmat is not None:
            r_delta = rmat @ self._prev_rmat.T
            cos_a = float(np.clip((float(np.trace(r_delta)) - 1.0) / 2.0, -1.0, 1.0))
            score += 0.15 * math.degrees(math.acos(cos_a))

        return score


# ─────────────────────────────────────────────────────────────────────────────
#  Multi-face cube estimator (Phase 2)
# ─────────────────────────────────────────────────────────────────────────────

class CubeEstimator:
    """Track every instrumented face of the cube.

    - ONE detector pass per frame (the pupil_apriltags Detector is shared);
      detections are partitioned by face ID group and fed to one
      SingleFacePoseEstimator per face, so each face keeps its own corner-perm
      lock (a perm may only be chosen from that face's full 3-tag view).
    - Every face reuses the calibrated triangle template from face_config.yaml
      (role → center_mm), re-keyed positionally to that face's tag IDs
      (ids[0]=top_middle, ids[1]=bottom_left, ids[2]=bottom_right).  Per-face
      layouts can later be refined with calibrate_face_layout.py.
    - Each face's cube_tvec (= tvec − face_to_center·R[:,2]) is the SAME
      physical point — the cube centre — so multi-face fusion is a weighted
      average (weight = n_corners / reproj).

    Drop-in API-compatible with SingleFacePoseEstimator for undistort /
    detect_face / detect_all / estimate_pose / last_reject.
    """

    def __init__(self, cfg: dict) -> None:
        template = cfg["face"]["tags"]
        faces_cfg = cfg.get("cube", {}).get("faces") or {}
        if not faces_cfg:
            # Single-face config: behave exactly like Phase 1.
            faces_cfg = {"front": [int(t["id"]) for t in template]}

        self.estimators: dict[str, SingleFacePoseEstimator] = {}
        self._id_to_face: dict[int, str] = {}
        shared_detector: Optional[Detector] = None
        for name, ids in faces_cfg.items():
            ids = [int(i) for i in ids]
            if len(ids) != len(template):
                raise ValueError(
                    f"cube.faces.{name} lists {len(ids)} tag ids but the face "
                    f"template has {len(template)} tags")
            face_cfg = dict(cfg)
            face_cfg["face"] = {
                "tag_rotation_deg": cfg["face"].get("tag_rotation_deg", 0),
                "tags": [
                    {"id": ids[i], "role": t["role"], "center_mm": t["center_mm"]}
                    for i, t in enumerate(template)
                ],
            }
            est = SingleFacePoseEstimator(
                FaceLayout(face_cfg), face_cfg, detector=shared_detector)
            if shared_detector is None:
                shared_detector = est.detector
            self.estimators[name] = est
            for tid in ids:
                if tid in self._id_to_face:
                    raise ValueError(f"tag id {tid} appears in two faces")
                self._id_to_face[tid] = name

        self._primary_est = next(iter(self.estimators.values()))
        self.last_reject: str = "no detections"

    # ── API compatibility with SingleFacePoseEstimator ──────────────────────

    @property
    def layout(self) -> FaceLayout:
        """Primary (first-configured) face layout — for drawing/measure paths."""
        return self._primary_est.layout

    @property
    def valid_ids(self) -> frozenset[int]:
        return frozenset(self._id_to_face)

    def undistort(self, gray: np.ndarray, K: np.ndarray, dist: np.ndarray) -> np.ndarray:
        return self._primary_est.undistort(gray, K, dist)

    def detect_all(self, undist: np.ndarray) -> list:
        return self._primary_est.detect_all(undist)

    def measure_tag_centers(self, detections: list, K: np.ndarray) -> dict[int, np.ndarray]:
        """--measure works on the primary face (the layout-calibration tool)."""
        return self._primary_est.measure_tag_centers(detections, K)

    def detect_face(self, undist: np.ndarray) -> list:
        """One detector pass; keep tags belonging to ANY configured face."""
        all_dets = self._primary_est.detector.detect(undist, estimate_tag_pose=False)
        margin = self._primary_est.decision_margin_min
        return [
            d for d in all_dets
            if int(d.tag_id) in self._id_to_face
            and float(d.decision_margin) >= margin
        ]

    def estimate_pose(self, detections: list, K: np.ndarray) -> Optional[CubePoseResult]:
        by_face: dict[str, list] = {}
        for d in detections:
            name = self._id_to_face.get(int(d.tag_id))
            if name is not None:
                by_face.setdefault(name, []).append(d)

        results: dict[str, PoseResult] = {}
        rejects: list[str] = []
        for name, dets in by_face.items():
            pose = self.estimators[name].estimate_pose(dets, K)
            if pose is not None:
                results[name] = pose
            else:
                rejects.append(f"{name}: {self.estimators[name].last_reject}")
        if not results:
            self.last_reject = "; ".join(rejects) if rejects else "no face tags detected"
            return None

        primary_name = min(results, key=lambda n: results[n].reproj_px)
        primary = results[primary_name]

        # Fused cube centre: weighted average across visible faces.  More
        # corners and lower reprojection error → more weight.
        acc = np.zeros(3, dtype=np.float64)
        wsum = 0.0
        for pose in results.values():
            w = pose.n_corners / max(pose.reproj_px, 0.05)
            acc += w * pose.cube_tvec
            wsum += w

        return CubePoseResult(
            rvec=primary.rvec,
            tvec=primary.tvec,
            rmat=primary.rmat,
            euler_deg=primary.euler_deg,
            reproj_px=primary.reproj_px,
            visible_ids=sorted(i for p in results.values() for i in p.visible_ids),
            n_corners=sum(p.n_corners for p in results.values()),
            ambiguous=primary.ambiguous,
            cube_tvec=acc / wsum,
            face_name=primary_name,
            face_poses=results,
        )


# ─────────────────────────────────────────────────────────────────────────────
#  Drawing helpers
# ─────────────────────────────────────────────────────────────────────────────

_ROLE_COLORS = {
    "top_middle":   (0,  200, 255),
    "bottom_left":  (255, 100,  0),
    "bottom_right": (0,  255, 100),
}
_DEFAULT_DET_COLOR = (180, 180, 180)


def draw_identify(undist: np.ndarray, all_dets: list, face_ids: frozenset) -> np.ndarray:
    """Draw all detected tags with ID labels; highlight configured face IDs."""
    frame = cv2.cvtColor(undist, cv2.COLOR_GRAY2BGR)
    for d in all_dets:
        tid = int(d.tag_id)
        corners = np.asarray(d.corners, dtype=np.int32)
        in_face = tid in face_ids
        color = (0, 255, 0) if in_face else (0, 140, 255)
        cv2.polylines(frame, [corners], True, color, 2)
        cx = int(corners[:, 0].mean())
        cy = int(corners[:, 1].mean())
        label = f"ID {tid}"
        if in_face:
            label += " ✓"
        cv2.putText(frame, label, (cx - 20, cy), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, color, 2)
        cv2.putText(frame, f"m={d.decision_margin:.0f}",
                    (cx - 20, cy + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    cv2.putText(frame, "--identify mode: no pose estimate--",
                (10, frame.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (220, 220, 0), 2)
    return frame


def draw_tracking(
    undist: np.ndarray,
    detections: list,
    pose: Optional[PoseResult],
    K: np.ndarray,
    layout: FaceLayout,
    axis_len: float,
    debug_corners: bool,
) -> np.ndarray:
    """Minimal overlay: thin outlines of the tracked tags + a small face-centre
    dot.  No labels, axes, or text panel — all telemetry lives in the web page
    section under the video stream.
    """
    frame = cv2.cvtColor(undist, cv2.COLOR_GRAY2BGR)

    # Thin outline of each tracked tag (no labels).
    for d in detections:
        corners = np.asarray(d.corners, dtype=np.int32)
        cv2.polylines(frame, [corners], True, (0, 220, 0), 1)
        if debug_corners:
            for i, corner in enumerate(corners):
                cv2.putText(frame, str(i), tuple(corner),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

    # Small face-centre dot (face-local origin), no label.
    if pose is not None:
        o2d, _ = cv2.projectPoints(
            np.float32([[0, 0, 0]]),
            pose.rvec.reshape(3, 1), pose.tvec.reshape(3, 1), K, None)
        o = tuple(o2d.reshape(2).astype(int))
        cv2.circle(frame, o, 3, (0, 255, 0), -1)
        cv2.circle(frame, o, 6, (0, 255, 0),  1)

    return frame


# ─────────────────────────────────────────────────────────────────────────────
#  MJPEG stream server
# ─────────────────────────────────────────────────────────────────────────────

class _MJPEGStream:
    def __init__(self) -> None:
        self._frame: Optional[bytes] = None
        self._lock = threading.Lock()

    def update(self, frame: np.ndarray, quality: int = 72) -> None:
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if ok:
            with self._lock:
                self._frame = buf.tobytes()

    def get(self) -> Optional[bytes]:
        with self._lock:
            return self._frame


_stream = _MJPEGStream()


class _WebData:
    """Thread-safe latest telemetry for the web page (read by the /data route)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._d: dict = {
            "tracking": False,
            "ids": [],
            "cam_vel": 0.0,
            "cam_disp": 0.0,
            "enc_vel": 0.0,
            "enc_disp": 0.0,
            "enc_active": False,
            "first_responder": "",
            "cube_mm": [0.0, 0.0, 0.0],
            "experiment": "idle",
        }
        self._reset = False
        self._exp_start = False
        self._exp_end = False

    def set(self, **kw) -> None:
        with self._lock:
            self._d.update(kw)

    def json_bytes(self) -> bytes:
        with self._lock:
            return json.dumps(self._d).encode()

    def request_reset(self) -> None:
        with self._lock:
            self._reset = True

    def take_reset(self) -> bool:
        with self._lock:
            r = self._reset
            self._reset = False
            return r

    def request_exp_start(self) -> None:
        with self._lock:
            self._exp_start = True

    def take_exp_start(self) -> bool:
        with self._lock:
            r = self._exp_start
            self._exp_start = False
            return r

    def request_exp_end(self) -> None:
        with self._lock:
            self._exp_end = True

    def take_exp_end(self) -> bool:
        with self._lock:
            r = self._exp_end
            self._exp_end = False
            return r


_webdata = _WebData()


_PAGE_HTML = b"""<!doctype html><html><head><meta charset=utf-8>
<title>Payload Tracker</title><meta name=viewport content="width=device-width,initial-scale=1">
<style>
body{background:#0e0e10;color:#e8e8ea;font-family:system-ui,Segoe UI,Roboto,sans-serif;margin:0;padding:12px}
.wrap{max-width:760px;margin:0 auto}
img{width:100%;border-radius:8px;display:block;background:#000}
.panel{margin-top:12px;background:#17171b;border:1px solid #26262c;border-radius:8px;padding:14px}
.section-title{font-size:13px;color:#7a7a85;text-transform:uppercase;letter-spacing:.06em;margin-bottom:8px;font-weight:600}
.row{display:flex;gap:12px;flex-wrap:wrap}
.card{flex:1 1 140px;background:#1f1f25;border-radius:8px;padding:12px}
.card .lbl{font-size:11px;color:#9a9aa3;text-transform:uppercase;letter-spacing:.05em}
.card .val{font-size:28px;font-weight:600;margin-top:4px;font-variant-numeric:tabular-nums}
.card .unit{font-size:13px;color:#9a9aa3;margin-left:4px}
.card.cam .val{color:#5b9bd5}
.card.enc .val{color:#ed9a46}
.divider{border:0;border-top:1px solid #26262c;margin:12px 0}
.banner{margin-top:10px;padding:8px 12px;border-radius:6px;font-size:13px;font-weight:600;text-align:center}
.banner.cam{background:#1a2a3a;color:#5b9bd5;border:1px solid #2a4a6a}
.banner.enc{background:#2a2010;color:#ed9a46;border:1px solid #4a3a1a}
.banner.none{background:#1a1a1e;color:#6a6a72;border:1px solid #2a2a30}
.status{margin-top:10px;font-size:13px;color:#9a9aa3}
.dot{display:inline-block;width:9px;height:9px;border-radius:50%;background:#e0524d;margin-right:6px;vertical-align:middle}
.dot.on{background:#46c46a}
button{margin-top:12px;background:#2a2a31;color:#e8e8ea;border:1px solid #3a3a42;border-radius:6px;padding:8px 14px;cursor:pointer;font-size:13px}
button:hover{background:#33333b}
</style></head>
<body><div class=wrap>
<img src="/stream" alt="stream">
<div class=panel>
  <div class=section-title>Camera (vision)</div>
  <div class=row>
    <div class="card cam"><div class=lbl>X velocity</div><div class=val><span id=cvel>0.0</span><span class=unit>mm/s</span></div></div>
    <div class="card cam"><div class=lbl>X displacement</div><div class=val><span id=cdisp>0.0</span><span class=unit>mm</span></div></div>
  </div>
  <hr class=divider>
  <div class=section-title>Encoder (cart + swing)</div>
  <div class=row>
    <div class="card enc"><div class=lbl>X velocity</div><div class=val><span id=evel>0.0</span><span class=unit>mm/s</span></div></div>
    <div class="card enc"><div class=lbl>X displacement</div><div class=val><span id=edisp>0.0</span><span class=unit>mm</span></div></div>
  </div>
  <div id=banner class="banner none">Waiting for data...</div>
  <div class=status><span id=dot class=dot></span><span id=stat>waiting...</span></div>
  <button onclick="fetch('/reset')">Reset displacement origin</button>
</div></div>
<script>
async function tick(){
  try{
    const r = await fetch('/data',{cache:'no-store'});
    const d = await r.json();
    document.getElementById('cvel').textContent = d.cam_vel.toFixed(1);
    document.getElementById('cdisp').textContent = d.cam_disp.toFixed(1);
    document.getElementById('evel').textContent = d.enc_vel.toFixed(1);
    document.getElementById('edisp').textContent = d.enc_disp.toFixed(1);
    const b = document.getElementById('banner');
    if(d.first_responder === 'camera'){
      b.className='banner cam'; b.textContent='Camera published first';
    } else if(d.first_responder === 'encoder'){
      b.className='banner enc'; b.textContent='Encoder published first';
    } else {
      b.className='banner none'; b.textContent='Waiting for data...';
    }
    const on = d.tracking;
    document.getElementById('dot').className = 'dot' + (on?' on':'');
    document.getElementById('stat').textContent = on
      ? ('tracking - tags ' + JSON.stringify(d.ids))
      : 'no pose - waiting for tags';
  }catch(e){}
}
setInterval(tick,150); tick();
</script></body></html>"""


class _StreamHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path == "/" or self.path.startswith("/index"):
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(_PAGE_HTML)
        elif self.path.startswith("/data"):
            body = _webdata.json_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path.startswith("/reset"):
            _webdata.request_reset()
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"ok")
        elif self.path.startswith("/experiment/start"):
            _webdata.request_exp_start()
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"ok")
        elif self.path.startswith("/experiment/end"):
            _webdata.request_exp_end()
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"ok")
        elif self.path == "/stream":
            self.send_response(200)
            self.send_header("Content-Type",
                             "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            while True:
                frame = _stream.get()
                if frame is None:
                    time.sleep(0.02)
                    continue
                try:
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n")
                    self.wfile.write(frame)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    break
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, *_) -> None:
        pass


def _start_stream_server(port: int) -> None:
    # ThreadingHTTPServer so the long-lived /stream request does not block the
    # short /data and /reset requests (the web page polls /data continuously).
    class _ReuseServer(ThreadingHTTPServer):
        allow_reuse_address = True
        daemon_threads = True
    try:
        srv = _ReuseServer(("0.0.0.0", port), _StreamHandler)
    except OSError:
        print(f"[STREAM] Port {port} busy; stream disabled.")
        return
    threading.Thread(target=srv.serve_forever, daemon=True).start()


def _configured_dist_mm(layout: "FaceLayout", a: int, b: int) -> float:
    pa = np.array([layout.tags[a].cx, layout.tags[a].cy])
    pb = np.array([layout.tags[b].cx, layout.tags[b].cy])
    return float(np.linalg.norm(pa - pb)) * 1000.0


def _report_measurement(layout, acc: dict, depth: list) -> None:
    """Print measured vs configured inter-tag spacing and suggest a fix."""
    if not acc:
        print("[MEASURE] waiting for ≥2 face tags in view ...")
        return
    print("[MEASURE] ── measured tag-centre spacing (per-tag independent solve) ──")
    ratios = []
    for (a, b), vals in sorted(acc.items()):
        meas = float(np.mean(vals))
        std  = float(np.std(vals))
        cfg  = _configured_dist_mm(layout, a, b)
        r    = meas / cfg if cfg > 1e-6 else float("nan")
        ratios.append(r)
        print(f"[MEASURE]   {a}↔{b}: measured {meas:6.1f} ±{std:4.1f} mm   "
              f"configured {cfg:6.1f} mm   ratio {r:5.3f}   (n={len(vals)})")
    if depth:
        print(f"[MEASURE]   mean depth to face ≈ {np.mean(depth):.0f} mm "
              f"(using tag_size={layout.tag_size_m*1000:.1f} mm)")
    r_mean = float(np.mean(ratios))
    r_spread = float(np.max(ratios) - np.min(ratios))
    print(f"[MEASURE]   mean ratio = {r_mean:.3f}   spread = {r_spread:.3f}")
    if r_spread < 0.06:
        # Uniform scale → triangle shape is correct, only the spacing/size
        # ratio is off.  Two equivalent fixes:
        new_size = layout.tag_size_m * 1000.0 / r_mean
        print("[MEASURE]   Shape matches config (uniform scale).  Pick ONE fix:")
        print(f"[MEASURE]     (A) trust your physical tag_size, scale center_mm "
              f"by ×{r_mean:.3f}:")
        for tid, spec in sorted(layout.tags.items()):
            print(f"[MEASURE]           id {tid}: [{spec.cx*1000*r_mean:+.1f}, "
                  f"{spec.cy*1000*r_mean:+.1f}]")
        print(f"[MEASURE]     (B) trust your center_mm, set "
              f"tag_size_m: {new_size/1000:.4f}  ({new_size:.1f} mm)")
    else:
        print("[MEASURE]   Ratios differ between pairs → the triangle SHAPE in "
              "config is wrong, not just scale.")
        print("[MEASURE]   Re-measure each tag's center_mm on the physical face, "
              "or re-run the cube calibration.")


def _local_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return "127.0.0.1"


# ─────────────────────────────────────────────────────────────────────────────
#  OAK-D helper
# ─────────────────────────────────────────────────────────────────────────────

def _camera_socket(name: str):
    try:
        return getattr(dai.CameraBoardSocket, name)
    except AttributeError as exc:
        valid = [n for n in dir(dai.CameraBoardSocket) if n.startswith("CAM_")]
        raise ValueError(f"Unknown socket {name!r}.  Valid: {valid}") from exc


# ─────────────────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 1 cube face tracker")
    p.add_argument("--config",  type=Path, default=Path(__file__).with_name("face_config.yaml"))
    p.add_argument("--ip",      default="", help="OAK-D IP (overrides config)")
    p.add_argument("--identify", action="store_true",
                   help="Show all detected tag IDs; do not estimate pose")
    p.add_argument("--debug-corners", action="store_true",
                   help="Draw corner index (0-3) on each detected tag")
    p.add_argument("--no-stream", action="store_true",
                   help="Disable MJPEG stream server")
    p.add_argument("--measure", action="store_true",
                   help="Measure actual inter-tag spacing to validate/fix config")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
#  Encoder listener (optional ROS2 subscriber for /payload/pose_e_rel)
# ─────────────────────────────────────────────────────────────────────────────

class GantryListener:
    """Background ROS2 subscriber that logs absolute payload position.

    Absolute payload X = cart_x (from /gantry/state) + x_rel (encoder swing
    offset from /payload/pose_e_rel).  Same for velocity.
    """

    def __init__(self, start_x_mm: float = 350.0) -> None:
        self._log: list[tuple[float, float, float]] = []  # (elapsed_s, disp_x_mm, vx_mm_s)
        self._node = None
        self._thread: Optional[threading.Thread] = None
        self._t0: Optional[float] = None
        self._start_x_m = start_x_mm / 1000.0
        self._lock = threading.Lock()
        self._cart_x: float = 0.0
        self._cart_vx: float = 0.0
        self._swing_x: float = 0.0
        self._swing_vx: float = 0.0
        self._published = False

    def start(self) -> bool:
        try:
            import rclpy
            from rclpy.node import Node
            from std_msgs.msg import Float64MultiArray
            from rclpy.qos import qos_profile_sensor_data
        except ImportError:
            print("[PAYLOAD] rclpy not available — payload overlay disabled.")
            return False

        try:
            rclpy.init()
        except RuntimeError:
            pass

        try:
            from gantry_control.msg import GantryState
        except ImportError:
            print("[PAYLOAD] gantry_control.msg not found — payload overlay disabled.")
            return False

        class _Sub(Node):
            def __init__(self_node):
                super().__init__("tracker_payload_listener")
                self_node.create_subscription(
                    GantryState, "/gantry/state", self._on_gantry, 10)
                self_node.create_subscription(
                    Float64MultiArray, "/payload/pose_e_rel",
                    self._on_encoder, qos_profile_sensor_data)

        self._node = _Sub()

        def _spin():
            try:
                import rclpy as _r
                _r.spin(self._node)
            except Exception:
                pass

        self._thread = threading.Thread(target=_spin, daemon=True)
        self._thread.start()
        print(f"[PAYLOAD] Listening on /gantry/state + /payload/pose_e_rel "
              f"(start_x={self._start_x_m*1000:.0f} mm).")
        return True

    def _on_gantry(self, msg) -> None:
        with self._lock:
            self._cart_x = msg.x
            self._cart_vx = msg.vx
        self._record()

    def _on_encoder(self, msg) -> None:
        d = msg.data
        if len(d) < 9:
            return
        with self._lock:
            self._swing_x = d[3]   # x_rel_m
            self._swing_vx = d[6]  # vx_rel_m_s

    def _record(self) -> None:
        now = time.monotonic()
        if self._t0 is None:
            self._t0 = now
        with self._lock:
            abs_x = self._cart_x + self._swing_x
            abs_vx = self._cart_vx + self._swing_vx
        disp_x_mm = (abs_x - self._start_x_m) * 1000.0
        vx_mm_s = abs_vx * 1000.0
        self._log.append((now - self._t0, disp_x_mm, vx_mm_s))
        if not self._published:
            self._published = True
            with _webdata._lock:
                if not _webdata._d["first_responder"]:
                    _webdata._d["first_responder"] = "encoder"
        _webdata.set(enc_vel=round(vx_mm_s, 1), enc_disp=round(disp_x_mm, 1), enc_active=True)

    @property
    def log(self) -> list[tuple[float, float, float]]:
        return self._log

    @property
    def cart_x_mm(self) -> float:
        """Cart's current absolute X position, for evaluating a
        position-dependent camera_swing_scale (the camera is fixed off-cart,
        so its scale accuracy can vary with where the cart is on the rail)."""
        with self._lock:
            return self._cart_x * 1000.0

    def stop(self) -> None:
        if self._node is not None:
            try:
                self._node.destroy_node()
            except Exception:
                pass
        try:
            import rclpy
            if rclpy.ok():
                rclpy.shutdown()
        except Exception:
            pass


def _slugify(title: str, max_len: int = 40) -> str:
    """Filesystem-safe slug from a user-entered experiment title."""
    slug = "".join(c if c.isalnum() or c in "-_" else "_" for c in title.strip())
    slug = "_".join(filter(None, slug.split("_")))  # collapse runs of _
    return slug[:max_len]


def _save_session_plot(log: list, gantry_log: list,
                       title: Optional[str] = None,
                       disp_name: str = "X displacement from start",
                       vel_name: str = "X velocity (signed)",
                       csv_col: str = "displacement_x_mm") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from datetime import datetime

    arr = np.array(log)
    t = arr[:, 0]
    disp_x = arr[:, 1]
    vx = arr[:, 2]

    has_gantry = len(gantry_log) >= 2
    if has_gantry:
        g_arr = np.array(gantry_log)
        et = g_arr[:, 0]
        e_disp = g_arr[:, 1]
        e_vx = g_arr[:, 2]

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)

    axes[0].plot(t, disp_x, color="tab:blue", linewidth=0.8, label="Camera")
    if has_gantry:
        axes[0].plot(et, e_disp, color="tab:orange", linewidth=0.8, label="Encoder")
        axes[0].legend(loc="upper right")
    axes[0].set_ylabel("Displacement (mm)")
    axes[0].grid(True, alpha=0.3)
    axes[0].axhline(0, color="gray", linewidth=0.5)
    axes[0].set_title(disp_name)

    axes[1].plot(t, vx, color="tab:blue", linewidth=0.8, label="Camera")
    if has_gantry:
        axes[1].plot(et, e_vx, color="tab:orange", linewidth=0.8, label="Encoder")
        axes[1].legend(loc="upper right")
    axes[1].set_ylabel("Velocity (mm/s)")
    axes[1].set_xlabel("Time (s)")
    axes[1].grid(True, alpha=0.3)
    axes[1].axhline(0, color="gray", linewidth=0.5)
    axes[1].set_title(vel_name)

    if title:
        fig.suptitle(title, fontsize=13, fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.96))
    else:
        fig.tight_layout()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = f"session_{stamp}"
    if title:
        slug = _slugify(title)
        if slug:
            base += f"_{slug}"
    out_dir = Path(__file__).parent / "logs"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / f"{base}.png"
    fig.savefig(str(out_path), dpi=150)
    plt.close(fig)
    print(f"[LOG] Saved {len(log)} cam + {len(gantry_log)} gantry samples → {out_path}")

    csv_path = out_dir / f"{base}_camera.csv"
    with csv_path.open("w") as f:
        f.write(f"t_s,{csv_col},vx_mm_s\n")
        for row in log:
            f.write(f"{row[0]:.4f},{row[1]:.2f},{row[2]:.2f}\n")
    print(f"[LOG] Camera CSV  → {csv_path}")

    if has_gantry:
        enc_csv_path = out_dir / f"{base}_gantry.csv"
        with enc_csv_path.open("w") as f:
            f.write(f"t_s,{csv_col},vx_mm_s\n")
            for row in gantry_log:
                f.write(f"{row[0]:.4f},{row[1]:.2f},{row[2]:.2f}\n")
        print(f"[LOG] Gantry CSV → {enc_csv_path}")


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config if args.config.exists() else None)
    if not args.config.exists():
        print(f"[WARN] Config not found at {args.config}; using built-in defaults.")

    print(_CONV_MSG)

    estimator = CubeEstimator(cfg)
    layout    = estimator.layout   # primary face (for --measure / drawing)

    print("[LAYOUT] Configured cube faces:")
    for name, est in estimator.estimators.items():
        for tid, spec in sorted(est.layout.tags.items()):
            print(f"  {name:6s} ID {tid:3d}  {spec.role:15s}  "
                  f"center = ({spec.cx*1000:+.1f}, {spec.cy*1000:+.1f}) mm")
    print(f"[LAYOUT] tag_size = {layout.tag_size_m*1000:.1f} mm  "
          f"tag_rotation_deg = {layout.rotation_deg}")

    disp = cfg["display"]
    if not args.no_stream:
        _start_stream_server(int(disp["stream_port"]))
        print(f"[STREAM] http://{_local_ip()}:{disp['stream_port']}/")

    gantry_listener = GantryListener()
    gantry_listener.start()

    cam_cfg = cfg["camera"]
    ip = args.ip or cam_cfg.get("ip", "") or os.environ.get("OAK_IP", "")
    if ip:
        os.environ["DEPTHAI_DEVICE_NAME"] = ip

    socket_name = str(cam_cfg.get("socket", "CAM_B"))
    width       = int(cam_cfg.get("detect_width",  640))
    height      = int(cam_cfg.get("detect_height", 400))
    fps         = int(cam_cfg.get("detect_fps",     60))
    socket_id   = _camera_socket(socket_name)

    if args.identify:
        print("[MODE] --identify: showing ALL detected tags.  No pose estimation.")
        print("       Point the face at the camera and note which IDs appear.")
        print("       Use --debug-corners to verify corner 0 is at the tag top-left.")

    telemetry_interval = 1.0   # console print rate
    prev_tel = time.monotonic()

    # Absolute velocity + displacement (shown in web page).  Computed from the
    # FACE centre for noise immunity; see MotionTracker docstring.
    mcfg = cfg.get("motion", {})
    motion = MotionTracker(
        gap_s=float(mcfg.get("gap_s", 0.25)),
    )

    # Camera swing correction, from fit_camera_encoder_calibration.py.
    # Applied as swing_mm_corrected = swing_mm * scale + offset_mm at the same
    # point phase1_tracker_node.py applies it, so this script's logged CSVs /
    # plots and the ROS2 node's live state agree on what "camera swing" means.
    #
    # The camera is a fixed tripod camera (not mounted on the cart), so its
    # solvePnP-recovered scale can vary with the cart's absolute position
    # along the rail — a single scale value is only exactly right at whatever
    # position it was fit at. If face_config.yaml has a `scale_vs_x: {m, c}`
    # block (from fit_camera_encoder_calibration.py's position-dependence
    # check, run via run_calibration.py (after map_fov_boundary.py)), evaluate the
    # scale at the cart's live position instead of using one flat constant.
    cal_cfg = cfg.get("calibration", {})
    camera_swing_scale = float(cal_cfg.get("camera_swing_scale", 1.0))
    camera_swing_offset_mm = float(cal_cfg.get("camera_swing_offset_mm", 0.0))
    scale_vs_x = cal_cfg.get("scale_vs_x")

    def current_camera_swing_scale() -> float:
        if scale_vs_x is None:
            return camera_swing_scale
        return (float(scale_vs_x["m"]) * gantry_listener.cart_x_mm
                + float(scale_vs_x["c"]))

    # --measure accumulators
    import itertools
    _measure_pairs = list(itertools.combinations(sorted(layout.tags), 2))
    _measure_acc: dict[tuple[int, int], list[float]] = {}
    _measure_depth: list[float] = []
    # Frame-by-frame log: (elapsed_s, displacement_x_mm, vx_mm_s)
    _log: list[tuple[float, float, float]] = []
    _log_t0: Optional[float] = None

    if args.measure:
        print("[MODE] --measure: solving each tag independently to recover the "
              "true inter-tag spacing.  Hold all 3 tags in view, face-on.")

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
        calib  = device.readCalibration()
        K    = np.array(calib.getCameraIntrinsics(socket_id, width, height), dtype=np.float64)
        dist = np.array(calib.getDistortionCoefficients(socket_id), dtype=np.float64).reshape(-1)

        print(f"[CAMERA] {socket_name} {width}×{height} @ {fps} fps")
        print(f"[CAMERA] fx={K[0,0]:.1f}  fy={K[1,1]:.1f}  "
              f"cx={K[0,2]:.1f}  cy={K[1,2]:.1f}")
        print(f"[CAMERA] dist = {dist.tolist()}")
        print("[MAIN]   Running.  Ctrl-C to stop.\n")

        try:
            while pipeline.isRunning():
                msg = q.tryGet()
                if msg is None:
                    time.sleep(0.001)
                    continue

                gray  = msg.getCvFrame()
                undist = estimator.undistort(gray, K, dist)

                if args.identify:
                    all_dets = estimator.detect_all(undist)
                    frame = draw_identify(undist, all_dets, estimator.valid_ids)
                    _stream.update(frame, quality=int(disp["jpeg_quality"]))

                    now = time.monotonic()
                    if now - prev_tel >= telemetry_interval:
                        prev_tel = now
                        ids = sorted(int(d.tag_id) for d in all_dets)
                        face_ids = [i for i in ids if i in estimator.valid_ids]
                        print(f"[IDENTIFY] all={ids}  in-face={face_ids}  "
                              f"margins={[f'{d.decision_margin:.0f}' for d in sorted(all_dets, key=lambda d: int(d.tag_id))]}")
                    continue

                if args.measure:
                    dets = estimator.detect_face(undist)
                    frame = draw_tracking(
                        undist, dets, None, K, layout=layout,
                        axis_len=float(disp["axis_length_m"]),
                        debug_corners=True,
                    )
                    _stream.update(frame, quality=int(disp["jpeg_quality"]))

                    centers = estimator.measure_tag_centers(dets, K)
                    if len(centers) >= 2:
                        for a, b in _measure_pairs:
                            if a in centers and b in centers:
                                d_mm = float(np.linalg.norm(centers[a] - centers[b])) * 1000.0
                                _measure_acc.setdefault((a, b), []).append(d_mm)
                        _measure_depth.append(
                            float(np.mean([centers[i][2] for i in centers])) * 1000.0
                        )

                    now = time.monotonic()
                    if now - prev_tel >= telemetry_interval:
                        prev_tel = now
                        _report_measurement(layout, _measure_acc, _measure_depth)
                    continue

                # ── Tracking mode ────────────────────────────────────────────
                dets  = estimator.detect_face(undist)
                pose  = estimator.estimate_pose(dets, K)

                frame = draw_tracking(
                    undist, dets, pose, K,
                    layout=layout,
                    axis_len=float(disp["axis_length_m"]),
                    debug_corners=args.debug_corners,
                )
                _stream.update(frame, quality=int(disp["jpeg_quality"]))

                # Update velocity/displacement every frame and publish to the web
                # page.  (A "/reset" from the page re-homes the displacement.)
                if _webdata.take_reset():
                    motion.reset_origin()
                now = time.monotonic()
                if pose is not None:
                    # Motion tracks the fused CUBE CENTRE (face-invariant), so
                    # displacement stays continuous when the tracked face
                    # changes.  A face-centre origin would jump ~50-70 mm on
                    # every face handoff.
                    motion.update(pose.cube_tvec, now)
                    if _log_t0 is None:
                        _log_t0 = now
                        with _webdata._lock:
                            if not _webdata._d["first_responder"]:
                                _webdata._d["first_responder"] = "camera"
                    scale = current_camera_swing_scale()
                    disp_x_mm = motion.displacement_x_mm * scale + camera_swing_offset_mm
                    vx_mm_s = motion.vx_mm_s * scale
                    _log.append((now - _log_t0, disp_x_mm, vx_mm_s))
                    _webdata.set(
                        tracking=True,
                        ids=pose.visible_ids,
                        cam_vel=round(vx_mm_s, 1),
                        cam_disp=round(disp_x_mm, 1),
                        cube_mm=[round(float(v) * 1000.0, 1) for v in pose.cube_tvec],
                    )
                else:
                    motion.on_lost()
                    _webdata.set(tracking=False, ids=[],
                                 cam_vel=0.0,
                                 cam_disp=round(
                                     motion.displacement_x_mm * current_camera_swing_scale()
                                     + camera_swing_offset_mm, 1))

                if now - prev_tel >= telemetry_interval:
                    prev_tel = now
                    if pose is not None:
                        c = pose.cube_tvec * 1000.0   # cube centre, mm
                        e = pose.euler_deg
                        flags = ""
                        if pose.ambiguous:
                            flags += "  [IPPE AMBIGUOUS — check tag layout]"
                        if len(pose.visible_ids) < 3:
                            flags += f"  [partial: {len(pose.visible_ids)}/3 tags]"
                        if isinstance(pose, CubePoseResult):
                            flags += f"  faces={sorted(pose.face_poses)}"
                        print(
                            f"[GOOD] "
                            f"cube=[{c[0]:+7.1f} {c[1]:+7.1f} {c[2]:+7.1f}]mm  "
                            f"vx={motion.vx_mm_s:+7.1f}mm/s  "
                            f"disp_x={motion.displacement_x_mm:+7.1f}mm  "
                            f"euler=[{e[0]:+6.1f} {e[1]:+6.1f} {e[2]:+6.1f}]deg  "
                            f"reproj={pose.reproj_px:.2f}px  ids={pose.visible_ids}{flags}"
                        )
                    else:
                        ids = sorted(int(d.tag_id) for d in dets)
                        print(f"[REACQ] face_tags_detected={ids or 'none'}  "
                              f"reason: {estimator.last_reject}")

        except KeyboardInterrupt:
            print("\n[MAIN] Stopped.")

    gantry_listener.stop()

    if len(_log) >= 2:
        _save_session_plot(_log, gantry_listener.log)
    else:
        print("[LOG] Not enough data to plot.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
