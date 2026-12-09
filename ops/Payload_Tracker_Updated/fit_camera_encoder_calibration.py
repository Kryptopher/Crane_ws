#!/usr/bin/env python3
"""
fit_camera_encoder_calibration.py

Loads paired camera/encoder swing CSVs produced by the mission-planner
experiment logger (session_<stamp>[_slug]_camera.csv /
session_<stamp>[_slug]_gantry.csv, saved by phase1_tracker.py's
_save_session_plot), aligns them, and fits both a pure-scale model
(encoder ~= a * camera) and an affine model (encoder ~= a * camera + b) with
a robust (Huber) loss so no single large-swing run dominates the fit.

Reports which model is a better fit (R^2 / residual RMS), whether the
residual has leftover amplitude-dependent structure (meaning neither model
fully explains the mismatch), and prints the single-physical-parameter
interpretation (corrected tag_size_m or corrected rope_length_m) for the
scale factor, under the assumption that the *other* sensor is correct.

Usage:
  python3 fit_camera_encoder_calibration.py
  python3 fit_camera_encoder_calibration.py --slug-filter calib_ --holdout 900mm
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares

LOGS_DIR = Path(__file__).parent / "logs"
FACE_CONFIG_TAG_SIZE_M = 0.0213   # face_config.yaml tag_size_m (current value)
ENCODER_ROPE_LENGTH_M = 1.00      # encoder_serial.yaml rope_length_m (current value)

SESSION_RE = re.compile(
    r"^session_(?P<stamp>\d{8}_\d{6})(?:_(?P<slug>.+))?_(?P<kind>camera|gantry|encoder)\.csv$"
)

# run_calibration.py embeds each anchor's absolute cart position in the slug
# as e.g. "calib_pos350_y250_x_150mm_60mms_pos". Sessions without the token
# (e.g. TEST_EXP_*) can't be placed on the scale-vs-position curve.
_POS_RE = re.compile(r"(?:^|_)pos(?P<pos_mm>-?\d+(?:\.\d+)?)(?:_|$)")
# The anchor's depth is embedded as e.g. "calib_pos500_y250_x_150mm_...".
_Y_RE = re.compile(r"(?:^|_)y(?P<y_mm>-?\d+(?:\.\d+)?)(?:_|$)")


def slug_position_mm(slug: str) -> float | None:
    m = _POS_RE.search(slug or "")
    return float(m.group("pos_mm")) if m else None


def slug_y_mm(slug: str) -> float | None:
    m = _Y_RE.search(slug or "")
    return float(m.group("y_mm")) if m else None


@dataclass
class SessionPair:
    stamp: str
    slug: str
    camera_csv: Path
    gantry_csv: Path


def find_pairs(logs_dir: Path, slug_filter: str) -> list[SessionPair]:
    by_key: dict[tuple[str, str], dict[str, Path]] = {}
    for p in logs_dir.glob("session_*.csv"):
        m = SESSION_RE.match(p.name)
        if not m:
            continue
        key = (m.group("stamp"), m.group("slug") or "")
        kind = "gantry" if m.group("kind") in ("gantry", "encoder") else "camera"
        by_key.setdefault(key, {})[kind] = p

    pairs = []
    for (stamp, slug), files in sorted(by_key.items()):
        if slug_filter and slug_filter not in slug:
            continue
        if "camera" in files and "gantry" in files:
            pairs.append(SessionPair(stamp, slug, files["camera"], files["gantry"]))
    return pairs


def load_csv(path: Path) -> np.ndarray:
    return np.loadtxt(path, delimiter=",", skiprows=1)


def find_lag(t_ref: np.ndarray, y_ref: np.ndarray,
             t_query: np.ndarray, y_query: np.ndarray,
             max_lag_s: float, step_s: float = 0.02) -> float:
    """Cross-correlate y_query against y_ref over a lag search window;
    returns the lag (s) that minimizes squared error once y_query is
    interpolated back onto t_ref shifted by that lag."""
    best_lag, best_err = 0.0, float("inf")
    for lag in np.arange(-max_lag_s, max_lag_s + step_s, step_s):
        shifted = np.interp(t_ref + lag, t_query, y_query,
                             left=np.nan, right=np.nan)
        valid = ~np.isnan(shifted)
        if valid.sum() < 10:
            continue
        err = np.mean((shifted[valid] - y_ref[valid]) ** 2)
        if err < best_err:
            best_err, best_lag = err, lag
    return best_lag


def align_pair(pair: SessionPair, max_lag_s: float) -> tuple[np.ndarray, np.ndarray, float] | None:
    cam = load_csv(pair.camera_csv)
    enc = load_csv(pair.gantry_csv)
    if cam.ndim != 2 or enc.ndim != 2 or len(cam) < 5 or len(enc) < 5:
        return None
    t_cam, x_cam = cam[:, 0], cam[:, 1]
    t_enc, x_enc = enc[:, 0], enc[:, 1]

    lag = find_lag(t_enc, x_enc, t_cam, x_cam, max_lag_s)

    t_lo = max(t_cam.min() + lag, t_enc.min())
    t_hi = min(t_cam.max() + lag, t_enc.max())
    if t_hi <= t_lo:
        return None
    t_grid = t_enc[(t_enc >= t_lo) & (t_enc <= t_hi)]
    if len(t_grid) < 5:
        return None
    enc_grid = np.interp(t_grid, t_enc, x_enc)
    cam_grid = np.interp(t_grid - lag, t_cam, x_cam)
    return cam_grid, enc_grid, lag


def fit_scale(camera: np.ndarray, encoder: np.ndarray) -> dict:
    def resid(params):
        a = params[0]
        return a * camera - encoder
    res = least_squares(resid, x0=[1.0], loss="huber", f_scale=5.0)
    a = res.x[0]
    pred = a * camera
    return _score(encoder, pred, {"a": a, "b": 0.0})


def fit_affine(camera: np.ndarray, encoder: np.ndarray) -> dict:
    def resid(params):
        a, b = params
        return a * camera + b - encoder
    res = least_squares(resid, x0=[1.0, 0.0], loss="huber", f_scale=5.0)
    a, b = res.x
    pred = a * camera + b
    return _score(encoder, pred, {"a": a, "b": b})


def _score(encoder: np.ndarray, pred: np.ndarray, params: dict) -> dict:
    resid = encoder - pred
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((encoder - encoder.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    rms = float(np.sqrt(np.mean(resid ** 2)))
    return {**params, "r2": r2, "rms_mm": rms, "residual": resid}


def group_by_position(
    pairs: list[SessionPair],
) -> dict[tuple[float, float | None], list[SessionPair]]:
    """Bucket session pairs by (pos<mm>, y<mm>) tokens in their slug — x is
    required (cart position along the rail), y (depth from the fixed camera,
    if --y-mm was used) is optional and None when not tagged. Pairs with no
    x position token are dropped (can't be placed on the scale-vs-x curve)."""
    buckets: dict[tuple[float, float | None], list[SessionPair]] = {}
    for p in pairs:
        pos_mm = slug_position_mm(p.slug)
        if pos_mm is None:
            continue
        y_mm = slug_y_mm(p.slug)
        buckets.setdefault((pos_mm, y_mm), []).append(p)
    return buckets


def fit_bucket(bucket_pairs: list[SessionPair], max_lag_s: float) -> dict | None:
    """Align + concatenate every run in one position bucket, then fit the
    scale-only model on the pooled data."""
    cam_all, enc_all = [], []
    for p in bucket_pairs:
        aligned = align_pair(p, max_lag_s)
        if aligned is None:
            continue
        cam, enc, _lag = aligned
        cam_all.append(cam)
        enc_all.append(enc)
    if not cam_all:
        return None
    camera = np.concatenate(cam_all)
    encoder = np.concatenate(enc_all)
    return fit_scale(camera, encoder)


def fit_position_model(bucket_fits: dict[tuple[float, float | None], dict]) -> dict:
    """Fit scale(cart_x_mm) = m * x + c across per-position scale fits (pooled
    across whatever y/depth values are present), so the correction can be
    evaluated/interpolated at any cart position instead of using one global
    constant. Linear first; only worth going piecewise/LUT if this fit is
    poor (see printed R^2). Depth (y) dependence is checked separately —
    see the per-y breakdown this is printed alongside."""
    keys = sorted(bucket_fits)
    xs = np.array([k[0] for k in keys])
    ys = np.array([bucket_fits[k]["a"] for k in keys])
    if len(xs) < 2:
        return {"m": 0.0, "c": float(ys[0]) if len(ys) else 1.0, "r2": float("nan")}
    m, c = np.polyfit(xs, ys, deg=1)
    pred = m * xs + c
    ss_res = float(np.sum((ys - pred) ** 2))
    ss_tot = float(np.sum((ys - ys.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {"m": float(m), "c": float(c), "r2": r2}


def eval_position_model(model: dict, x_mm: float) -> float:
    return model["m"] * x_mm + model["c"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--logs-dir", default=str(LOGS_DIR))
    ap.add_argument("--slug-filter", default="calib_",
                     help="Only use session pairs whose slug contains this "
                          "substring (set to '' to use all paired sessions).")
    ap.add_argument("--max-lag-s", type=float, default=0.5)
    ap.add_argument("--holdout", default="",
                     help="Slug substring to exclude from the fit and use as "
                          "the held-out validation set (default: last run "
                          "chronologically). Matching more than one session "
                          "(e.g. 'pos500' matches a whole position bucket) "
                          "holds all of them out together.")
    ap.add_argument("--out-dir", default="")
    args = ap.parse_args()

    logs_dir = Path(args.logs_dir)
    out_dir = Path(args.out_dir) if args.out_dir else logs_dir / "calibration_fit"
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs = find_pairs(logs_dir, args.slug_filter)
    if len(pairs) < 2:
        print(f"[ERROR] Found only {len(pairs)} session pair(s) matching "
              f"slug filter '{args.slug_filter}' in {logs_dir}. Need at "
              f"least 2 (one to hold out for validation).")
        return 1

    if args.holdout:
        holdout_pairs = [p for p in pairs if args.holdout in p.slug]
        if not holdout_pairs:
            print(f"[ERROR] No session matches --holdout '{args.holdout}'")
            return 1
        pairs = [p for p in pairs if p not in holdout_pairs]
    else:
        holdout_pairs = [pairs[-1]]
        pairs = pairs[:-1]

    holdout_desc = ", ".join(p.slug or p.stamp for p in holdout_pairs)
    print(f"[INFO] Fitting on {len(pairs)} run(s), holding out "
          f"{len(holdout_pairs)} run(s) for validation: {holdout_desc}")

    cam_all, enc_all, lags = [], [], []
    for p in pairs:
        aligned = align_pair(p, args.max_lag_s)
        if aligned is None:
            print(f"[WARN] Skipping {p.slug or p.stamp} — could not align "
                  f"(too short or non-overlapping).")
            continue
        cam, enc, lag = aligned
        cam_all.append(cam)
        enc_all.append(enc)
        lags.append(lag)
        print(f"  {p.slug or p.stamp:40s} n={len(cam):5d}  lag={lag:+.3f}s")

    if not cam_all:
        print("[ERROR] No runs could be aligned.")
        return 1

    camera = np.concatenate(cam_all)
    encoder = np.concatenate(enc_all)

    print(f"\n[INFO] Median residual timing lag across runs: "
          f"{np.median(lags):+.3f}s "
          f"(should be ~0 now that the camera JPEG stream is disabled; "
          f"a large consistent lag here means a real sync issue independent "
          f"of the amplitude fit below).")

    scale_fit = fit_scale(camera, encoder)
    affine_fit = fit_affine(camera, encoder)

    print("\n=== Scale-only model: encoder = a * camera ===")
    print(f"  a   = {scale_fit['a']:.4f}")
    print(f"  R^2 = {scale_fit['r2']:.4f}   RMS residual = {scale_fit['rms_mm']:.2f} mm")

    print("\n=== Affine model: encoder = a * camera + b ===")
    print(f"  a   = {affine_fit['a']:.4f}")
    print(f"  b   = {affine_fit['b']:.2f} mm")
    print(f"  R^2 = {affine_fit['r2']:.4f}   RMS residual = {affine_fit['rms_mm']:.2f} mm")

    r2_gain = affine_fit["r2"] - scale_fit["r2"]
    recommend_affine = r2_gain > 0.02 and abs(affine_fit["b"]) > 1.0
    print(f"\n[RECOMMENDATION] "
          f"{'Use the AFFINE model (offset is real).' if recommend_affine else 'Use the SCALE-ONLY model (offset is negligible).'}"
          f"  (R^2 improvement from adding b: {r2_gain:+.4f})")

    chosen = affine_fit if recommend_affine else scale_fit
    a = chosen["a"]
    print(f"\n[PHYSICAL INTERPRETATION] Both tag_size_m and rope_length_m enter "
          f"as pure multiplicative constants, so the fitted scale a={a:.4f} "
          f"can be explained by EITHER one alone (pick whichever the "
          f"held-out validation below best supports):")
    print(f"  - If encoder is correct, camera displacement is low by a factor "
          f"of {a:.4f}. Corrected tag_size_m ~= "
          f"{FACE_CONFIG_TAG_SIZE_M * a:.5f} m "
          f"(currently {FACE_CONFIG_TAG_SIZE_M:.5f} m in face_config.yaml).")
    print(f"  - If camera is correct, encoder displacement is high by a "
          f"factor of {a:.4f}. Corrected rope_length_m ~= "
          f"{ENCODER_ROPE_LENGTH_M / a:.4f} m "
          f"(currently {ENCODER_ROPE_LENGTH_M:.2f} m in encoder_serial.yaml).")
    if recommend_affine:
        print(f"  - The remaining offset b={affine_fit['b']:.2f} mm is NOT "
              f"explained by either constant — check the calibration/zeroing "
              f"moment (_apply_calibration in phase1_tracker_node.py) for a "
              f"snapshot bias instead of trying to fold it into a or b.")

    # --- Position-dependence check ---
    # The camera is a fixed tripod camera, not mounted on the cart, so its
    # solvePnP-recovered scale can drift with the cart's absolute position
    # along the rail. A single global `a` above hides that. If sessions carry
    # a pos<mm> tag (from run_calibration.py (after map_fov_boundary.py)), fit a
    # separate scale per position and see whether it's actually flat.
    position_model = None
    buckets = group_by_position(pairs)
    if len(buckets) >= 2:
        print(f"\n=== Position-dependence check ({len(buckets)} x/y buckets) ===")
        bucket_fits = {}
        for key in sorted(buckets, key=lambda k: (k[0], k[1] if k[1] is not None else 0)):
            pos_mm, y_mm = key
            fit = fit_bucket(buckets[key], args.max_lag_s)
            if fit is None:
                print(f"  pos={pos_mm:+.0f}mm  [WARN] no runs could be aligned")
                continue
            bucket_fits[key] = fit
            y_tag = f"  y={y_mm:+.0f}mm" if y_mm is not None else ""
            print(f"  pos={pos_mm:+7.0f}mm{y_tag}  a={fit['a']:.4f}  "
                  f"R^2={fit['r2']:.4f}  rms={fit['rms_mm']:.2f}mm  "
                  f"n={len(buckets[key])} run(s)")
        if len(bucket_fits) >= 2:
            position_model = fit_position_model(bucket_fits)
            a_span = max(f["a"] for f in bucket_fits.values()) - \
                min(f["a"] for f in bucket_fits.values())
            print(f"\n  Linear model: a(x_mm) = {position_model['m']:.6f} * x_mm "
                  f"+ {position_model['c']:.4f}   (R^2 across positions = "
                  f"{position_model['r2']:.3f})")
            print(f"  Spread in required scale across x positions: {a_span:.4f} "
                  f"({'position-dependent — use the linear model, not a single a' if a_span > 0.05 else 'small — a single global a is probably fine'})")

            y_values = sorted({k[1] for k in bucket_fits if k[1] is not None})
            if len(y_values) >= 2:
                print("\n  Depth (Y) breakdown — mean scale per depth, pooled "
                      "across x positions at that depth:")
                for y_mm in y_values:
                    a_at_y = [f["a"] for k, f in bucket_fits.items() if k[1] == y_mm]
                    print(f"    y={y_mm:+7.0f}mm  mean a={np.mean(a_at_y):.4f}  "
                          f"(n={len(a_at_y)} bucket(s))")
                y_means = [np.mean([f["a"] for k, f in bucket_fits.items() if k[1] == y]) for y in y_values]
                y_span = max(y_means) - min(y_means)
                print(f"  Spread in mean scale across depths: {y_span:.4f} "
                      f"({'depth-dependent too — consider holding Y fixed at whatever depth you calibrate at, or fit scale(x,y)' if y_span > 0.05 else 'small — depth does not look like a big factor'})")
            elif len(y_values) == 1:
                print(f"\n  [INFO] All buckets tagged at a single depth "
                      f"(y={y_values[0]:+.0f}mm) — re-run with a different "
                      f"--y-mm to check depth-dependence too.")
        else:
            print("  [WARN] Fewer than 2 position buckets aligned — cannot "
                  "fit a position model.")
    else:
        print(f"\n[INFO] Position-dependence check skipped — {len(buckets)} "
              f"session(s) carry a pos<mm> tag (need >=2 distinct positions; "
              f"re-run run_calibration.py to get "
              f"this).")

    # --- Diagnostics ---
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(camera, encoder, s=4, alpha=0.3, label="samples")
    xs = np.linspace(camera.min(), camera.max(), 100)
    ax.plot(xs, scale_fit["a"] * xs, color="tab:green",
            label=f"scale: a={scale_fit['a']:.3f}")
    ax.plot(xs, affine_fit["a"] * xs + affine_fit["b"], color="tab:red",
            label=f"affine: a={affine_fit['a']:.3f} b={affine_fit['b']:.1f}")
    ax.set_xlabel("Camera swing (mm)")
    ax.set_ylabel("Encoder swing (mm)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "scatter_fit.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4))
    amp = np.abs(encoder)
    ax.scatter(amp, chosen["residual"], s=4, alpha=0.3)
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.set_xlabel("|encoder swing| (mm, local amplitude proxy)")
    ax.set_ylabel(f"Residual, {'affine' if recommend_affine else 'scale'} model (mm)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "residual_vs_amplitude.png", dpi=150)
    plt.close(fig)

    cam_h_all, enc_h_all = [], []
    for holdout_pair in holdout_pairs:
        aligned = align_pair(holdout_pair, args.max_lag_s)
        if aligned is None:
            print(f"\n[WARN] Could not align held-out run "
                  f"'{holdout_pair.slug or holdout_pair.stamp}' for validation.")
            continue
        cam_h, enc_h, _lag_h = aligned
        cam_h_all.append(cam_h)
        enc_h_all.append(enc_h)

    if cam_h_all:
        cam_h = np.concatenate(cam_h_all)
        enc_h = np.concatenate(enc_h_all)
        raw_rms = float(np.sqrt(np.mean((enc_h - cam_h) ** 2)))
        resid_global = enc_h - (chosen["a"] * cam_h + chosen["b"])
        global_rms = float(np.sqrt(np.mean(resid_global ** 2)))
        print(f"\n[VALIDATION] Held out {holdout_desc}: "
              f"raw RMS mismatch = {raw_rms:.2f} mm, "
              f"global-model RMS residual = {global_rms:.2f} mm.")

        if position_model is not None:
            holdout_pos_mm = {slug_position_mm(p.slug) for p in holdout_pairs}
            holdout_pos_mm.discard(None)
            if len(holdout_pos_mm) == 1:
                x_mm = next(iter(holdout_pos_mm))
                a_pos = eval_position_model(position_model, x_mm)
                resid_pos = enc_h - a_pos * cam_h
                pos_rms = float(np.sqrt(np.mean(resid_pos ** 2)))
                print(f"[VALIDATION] Position model at x={x_mm:+.0f}mm predicts "
                      f"a={a_pos:.4f} -> RMS residual = {pos_rms:.2f} mm "
                      f"({'better' if pos_rms < global_rms else 'not better'} "
                      f"than the single global scale).")
            else:
                print("[INFO] Held-out set spans multiple/no positions — "
                      "skipping position-model comparison.")

        # Representative time-series plot: first held-out run only.
        rep = holdout_pairs[0]
        aligned = align_pair(rep, args.max_lag_s)
        if aligned is not None:
            _cam_h, _enc_h, lag_h = aligned
            cam_full = load_csv(rep.camera_csv)
            enc_full = load_csv(rep.gantry_csv)
            fig, ax = plt.subplots(figsize=(12, 5))
            ax.plot(enc_full[:, 0], enc_full[:, 1], color="tab:orange",
                    linewidth=0.8, label="Encoder (raw)")
            ax.plot(cam_full[:, 0] + lag_h, cam_full[:, 1], color="tab:blue",
                    linewidth=0.8, alpha=0.5, label="Camera (raw)")
            ax.plot(cam_full[:, 0] + lag_h,
                    chosen["a"] * cam_full[:, 1] + chosen["b"],
                    color="tab:green", linewidth=1.0,
                    label="Camera (corrected, global model)")
            ax.set_title(f"Held-out validation: {rep.slug or rep.stamp}")
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Swing (mm)")
            ax.legend()
            ax.grid(alpha=0.3)
            fig.tight_layout()
            fig.savefig(out_dir / "holdout_validation.png", dpi=150)
            plt.close(fig)

    print(f"\n[INFO] Diagnostic plots written to {out_dir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
