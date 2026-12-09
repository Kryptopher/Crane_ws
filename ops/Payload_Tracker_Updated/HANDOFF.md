# Payload Tracker — Phase 1 Handoff

Standalone OAK-D AprilTag tracker for a 100 mm cube payload on a crane/gantry.
Self-contained ops tool (NOT a ROS package, NOT part of `ops/wall_tracker`).
Location: `ops/Payload_Tracker_Updated/`.

---

## 1. What this does (current state — WORKING)

Tracks **one face** of the cube (3 AprilTags) as a single rigid body and outputs
6-DOF pose every frame, plus absolute velocity/displacement of the payload.

- Pools **all** visible tag corners into **one** `cv2.solvePnP` (IPPE) call so
  rotation and translation are solved as independent quantities. This is the
  whole point of the rewrite — the old approach (per-tag pose + centroid-distance
  comparison) conflated R and t because perspective foreshortening changes
  tag-to-tag distances under *both*.
- Reprojection error holds **~0.3 px** with all 3 tags. Pose is solid.
- Web UI at `http://<host>:8092/`: live MJPEG video (thin tag outlines + small
  face-center dot, no labels) **plus a panel underneath** showing **Cart velocity
  (mm/s)** and **Cart displacement (mm)**, a tracking-status dot, and a
  "Reset displacement origin" button.
- Console prints `[GOOD] cube=[...] vel=... disp=... euler=[...] reproj=...` once/sec.

### Files
- `phase1_tracker.py` — main tracker (the everything file).
- `calibrate_face_layout.py` — standalone calibrator; reconstructs true
  face-local tag positions from observation. `--known-dist A B MM` locks scale.
- `face_config.yaml` — all physical/tuning params, heavily commented.
- `requirements.txt` — depthai, numpy, opencv-python, pupil-apriltags, pyyaml.

### Run
```bash
cd /home/sanjay/crane_ws/ops/Payload_Tracker_Updated
python3 phase1_tracker.py                 # live tracking + web UI
python3 phase1_tracker.py --identify      # list all visible tag IDs
python3 phase1_tracker.py --debug-corners # draw corner indices 0..3
python3 phase1_tracker.py --measure       # per-tag independent solve → inter-tag spacing
python3 calibrate_face_layout.py --known-dist 1 2 57   # recover layout, lock scale to 57 mm
```
Open `http://192.168.0.101:8092/` (IP printed at startup) to see the stream + panel.

---

## 2. Hard-won knowledge — DO NOT re-derive or "fix" these

These each cost real debugging time. They are correct. Read before changing.

1. **`tag_size_m` is a DETECTION constant, not a ruler measurement.**
   For `tagStandard41h12` the corners pupil_apriltags reports sit at the *inner*
   black border, well inside the outer black edge you can measure. The effective
   detected square is **~21.3 mm** even though the outer black measures ~38 mm
   (ratio ≈0.56). Hand-measuring tag_size was the original bug — it inflated all
   distances ~1.78×. Focal length cancels in the per-tag distance math, so
   **only `tag_size_m` sets absolute scale.** Calibrate it via
   `calibrate_face_layout.py --known-dist`, never by ruler on the tag.
   Current value: `tag_size_m: 0.0213`.

2. **Corner ordering is auto-resolved — do NOT hand-tune it.**
   The estimator searches the full **dihedral group** (`_CORNER_PERMS`, 8 corner
   relabelings) and locks the lowest-reprojection one. The front face locks
   `perm=(3,2,1,0)`. This makes `tag_rotation_deg` irrelevant (left at 0). Don't
   reintroduce manual corner-order logic.

3. **The perm is only chosen from FULL-visibility (all-3-tag) frames.**
   A lone tag is a symmetric square that fits every relabeling to ~0 px, so
   partial views must never set the perm — they only *reuse* the locked one.
   A bug where a 2-tag frame locked the wrong perm was fixed this way; the choice
   is also re-affirmed every full frame so it self-heals instead of latching.

4. **Image is pre-undistorted; `solvePnP` is called with `dist=None`.**
   `estimator.undistort()` remaps via `initUndistortRectifyMap` before detection.
   Passing the raw distortion coeffs again to solvePnP double-corrects. Don't.

5. **Face-local frame:** origin = tag centroid (calibrated to `[0,0]`),
   +X right, +Y up, **+Z out of the face toward the camera**. So a visible face
   has `R[2,2] < 0` (outward normal points back at the lens) — the `_score()` flip
   penalty relies on this. "Into the box" is face-local **−Z**.

6. **Cube center = `tvec − 0.050·R[:,2]`** (push 50 mm along the inward normal).
   Validated: offset is always exactly 50 mm and always deeper (z increases).
   The on-screen marker *looks* off at large tilt — that's perspective of a
   behind-the-face point, the 3-D coords are correct.

7. **Velocity/displacement are computed from the FACE center (`tvec`), not the
   cube center.** The cube center adds 50 mm of lever arm, so any orientation
   jitter / IPPE flip becomes a huge phantom velocity spike. `tvec` is the
   directly-solved translation and is immune to orientation noise.

8. **Web server MUST be `ThreadingHTTPServer`.** The `/stream` handler is an
   infinite loop; on a single-threaded server it starves the `/data` polls and
   the velocity/displacement cards freeze at 0. (This was a real bug.)

---

## 3. Calibrated layout (front face, from `calibrate_face_layout.py`)

Tag IDs by face: **Front = 0,1,2** · Right = 3,4,5 · Back = 6,7,8 · Left = 9,10,11.
Front face roles + calibrated `center_mm` (origin = tag centroid, ruler 1↔2 = 57 mm):

| id | role          | center_mm        |
|----|---------------|------------------|
| 0  | top_middle    | `[-1.2, 38.5]`   |
| 1  | bottom_left   | `[-27.9, -19.3]` |
| 2  | bottom_right  | `[29.1, -19.3]`  |

Camera: OAK-D Pro PoE, socket `CAM_B`, 640×400 @ 60 fps, `fx=fy≈397.5`.
Face working depth in tests ≈ 400–700 mm.

---

## 4. Velocity/displacement design (current)

`MotionTracker` in `phase1_tracker.py`. Vision velocity is noisy because it
differentiates position over ~1/60 s (sub-mm jitter → tens of mm/s). Mitigations:
- velocity = **slope across a time window** (`vel_window_s`, default 0.30 s),
  computed on the **low-pass-filtered** position (`pos_ema_alpha`, default 0.4);
- **deadband** (`deadband_mm_s`, default 4.0) zeroes the residual floor so a
  stationary payload reads 0;
- tracking gaps clear the window (no velocity across a dropout).

Verified in sim: rest reads ~0 (encoder-confirmed), 20/50/150 mm/s track to ±0.2.
Trade-off: ~0.15 s lag (half the window).

---

## 5. OPEN ITEM — where we left off (next step)

**The user wants lower-latency ("instantaneous") velocity.** Current floor still
peaks ~10 mm/s at rest with the window approach.

Conclusions reached this session:
- **Larger tags would help** — pose noise scales ~inversely with apparent tag
  size, and the tags are currently only **~12–20 px** across (small). 2× bigger
  tags ≈ ~half the noise. Same effect for free: `quad_decimate: 1.5 → 1.0`
  (sharper corners), camera closer, or higher camera resolution. But this lowers
  the floor; it does NOT remove the lag/noise trade-off.
- **The proper fix is a constant-velocity α–β (or Kalman) filter** to replace the
  window slope — it estimates velocity as a model state, giving low latency *and*
  low noise because it predicts forward. **This is the agreed next implementation
  step.** Keep `vel_window_s` as a fallback so the two can be A/B'd.
- **Sensor fusion is the gold standard:** the user has **encoders on the payload**
  (fast, low-noise velocity); the camera is best for absolute position/displacement
  (which encoders drift on). Consider fusing rather than deriving velocity from
  vision alone.

### TODO (in priority order)
1. **Implement α–β / constant-velocity Kalman velocity** in `MotionTracker`
   (config-selectable vs the current window method). Primary ask.
2. *(Optional)* Add `quad_decimate: 1.0` and/or evaluate a higher camera mode to
   cut source noise; consider reprinting larger tags.
3. **Logger/publisher integration (deferred until velocity is signed off):** the
   user wants to "replace the existing code with it and append velocity and
   displacement to the logger so it can publish." Find the existing
   tracker/logger this is meant to replace (likely under
   `src/payload_perception/` or `ops/wall_tracker/`) and wire `velocity` +
   `displacement` into its published output. ASK the user which node/logger.
4. ~~**Phase 2 — full cube**~~ **DONE (2026-07-01):** `CubeEstimator` in
   `phase1_tracker.py` tracks all 4 faces (0-2, 3-5, 6-8, 9-11) — one detector
   pass per frame partitioned by `tag_id // 3`, one `SingleFacePoseEstimator`
   per face (own corner-perm lock), cube centre fused as a weighted average of
   each face's `tvec − 50 mm·R[:,2]`. Face IDs configured in
   `face_config.yaml` `cube.faces`; every face reuses the calibrated front
   triangle template. Motion/displacement now track the fused CUBE CENTRE
   (face-invariant — no jump on face handoff), superseding note #7's
   face-centre rule for displacement. `MotionTracker.reset_origin()` while
   untracked now re-anchors on the next update instead of keeping a stale
   origin.

---

## 6. Known cosmetic / non-issues (don't "fix" without asking)

- **Roll reads ~±180° at face-on.** Correct: face +Y is up, camera +Y is down, so
  the face-on orientation is a 180° roll about X. Pitch/yaw read ~0 at face-on.
- **`[IPPE AMBIGUOUS]` flag appears near fronto-parallel.** Benign at 0.3 px
  reproj — the normal-direction check still picks the right twin. It only means
  the two planar solutions scored within 2 points. Phase 2 removes it.
- Wild velocity/pose values only happen during **1-tag, partial views** before the
  3-tag lock (single-tag pose is ambiguous). Normal during acquisition.

---

## 7. Tuning knobs (`face_config.yaml`)

- `tag_size_m` — calibrated detection square (currently 0.0213). See note #1.
- `camera.quad_decimate` — 1.5 now; **1.0 sharpens corners** (more CPU).
- `solver.max_reproj_error_px` — 6.0; pose rejected above this.
- `cube.face_to_center_mm` — 50.0 (half cube edge).
- `motion.vel_window_s` / `deadband_mm_s` / `pos_ema_alpha` / `gap_s` — velocity
  smoothing. Lower `vel_window_s` = less lag, more noise.

Environment: Jetson Orin (aarch64), ROS2 workspace `crane_ws`, Python 3.10.
