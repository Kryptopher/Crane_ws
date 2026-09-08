#!/usr/bin/env python3
"""Track the free-swing frequency estimate as a single decay sweeps amplitude.

A pendulum released at large amplitude oscillates below its small-angle pole
and climbs toward it as the swing decays.  An adaptive input shaper that
identifies its design frequency from such a swing therefore inherits an
amplitude-dependent bias.  This tool measures that bias directly: it slides a
fit window along one long free decay, reports the raw estimate and the
finite-amplitude-corrected estimate at each amplitude, and fits the softening
law across the whole sweep.

The run needs no maneuver -- excite, release, and log:

    ros2 run gantry_control adaptive_paper_tdf_player.py \\
      --profile nonzero-ic --axis x --excite --excite-only \\
      --excite-target-angle-deg 20 --residual-window 420 \\
      --robust-rope-length-m 0.9017 --log-csv <path>

Because the late windows sit at small amplitude, the sweep carries its own
ground truth: the raw estimate there *is* the small-angle pole, with no
separate measurement required.  A correct correction reproduces that value at
every amplitude.
"""

from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from nonzero_ic_shaper import correct_finite_amplitude_frequency  # noqa: E402

IDEAL_COEFFICIENT = 1.0 / 16.0


def fit_damped_window(
    times_s: np.ndarray,
    angle_deg: np.ndarray,
    omega_low: float,
    omega_high: float,
    grid_count: int,
    damping_grid: int,
) -> dict:
    """Least-squares fit of ``b0 + exp(-lam t)(C cos wt + S sin wt)``.

    The envelope term matters: over a window several periods long the swing
    decays measurably, and an undamped fit reports an amplitude somewhere in
    the middle of that decay rather than at a defined instant.
    """
    t0 = float(times_s[0])
    elapsed = times_s - t0
    reference = times_s - times_s[len(times_s) // 2]

    omegas = np.linspace(omega_low, omega_high, grid_count)
    lambdas = np.linspace(0.0, 0.08, damping_grid)

    best = None
    for lam in lambdas:
        envelope = np.exp(-lam * elapsed)
        for omega in omegas:
            basis = np.column_stack((
                np.ones_like(reference),
                envelope * np.cos(omega * reference),
                envelope * np.sin(omega * reference),
            ))
            coefficients, *_ = np.linalg.lstsq(basis, angle_deg, rcond=None)
            residual = basis @ coefficients - angle_deg
            mse = float(np.mean(residual ** 2))
            if best is None or mse < best[0]:
                best = (mse, omega, lam, coefficients)

    mse, omega, lam, coefficients = best
    step = omegas[1] - omegas[0]
    for _ in range(48):
        candidates = []
        envelope = np.exp(-lam * elapsed)
        for trial in (omega - step, omega, omega + step):
            basis = np.column_stack((
                np.ones_like(reference),
                envelope * np.cos(trial * reference),
                envelope * np.sin(trial * reference),
            ))
            coefficients, *_ = np.linalg.lstsq(basis, angle_deg, rcond=None)
            candidates.append((
                float(np.mean((basis @ coefficients - angle_deg) ** 2)),
                trial,
                coefficients,
            ))
        candidates.sort(key=lambda item: item[0])
        mse, omega, coefficients = candidates[0]
        step *= 0.5

    envelope = np.exp(-lam * elapsed)
    basis = np.column_stack((
        np.ones_like(reference),
        envelope * np.cos(omega * reference),
        envelope * np.sin(omega * reference),
    ))
    coefficients, *_ = np.linalg.lstsq(basis, angle_deg, rcond=None)
    residual = basis @ coefficients - angle_deg
    # Amplitude reported at the window midpoint, where the phase reference sits.
    midpoint_elapsed = float(elapsed[len(elapsed) // 2])
    amplitude = math.hypot(coefficients[1], coefficients[2]) * math.exp(
        -lam * midpoint_elapsed)
    rmse = float(np.sqrt(np.mean(residual ** 2)))
    return {
        'omega_rad_s': float(omega),
        'lambda_1_s': float(lam),
        'amplitude_deg': float(amplitude),
        'offset_deg': float(coefficients[0]),
        'rmse_deg': rmse,
        'nrmse': rmse / amplitude if amplitude > 0 else float('nan'),
    }


def find_free_decay(rows: dict) -> np.ndarray:
    """Longest span with zero command and a stationary trolley."""
    command = np.abs(rows['cmd_vx_mm_s'])
    cart = rows['cart_q_mm']
    quiet = command < 0.5
    # The trolley must also not be moving: guards against a logged zero command
    # while the stage is still coasting.
    cart_step = np.abs(np.diff(cart, prepend=cart[0]))
    quiet &= cart_step < 0.5

    best_start = best_length = 0
    start = None
    for index, flag in enumerate(quiet):
        if flag and start is None:
            start = index
        elif not flag and start is not None:
            if index - start > best_length:
                best_start, best_length = start, index - start
            start = None
    if start is not None and len(quiet) - start > best_length:
        best_start, best_length = start, len(quiet) - start
    return np.arange(best_start, best_start + best_length)


def load_run(path: str, angle_column: str) -> dict:
    import csv as csv_module

    columns = ('wall_time_sec', 'cmd_vx_mm_s', 'cart_q_mm', angle_column)
    collected: dict[str, list[float]] = {name: [] for name in columns}
    with open(path, newline='') as handle:
        reader = csv_module.DictReader(handle)
        missing = [name for name in columns if name not in reader.fieldnames]
        if missing:
            raise SystemExit(f'{path}: missing columns {missing}')
        for record in reader:
            try:
                values = [float(record[name]) for name in columns]
            except (TypeError, ValueError):
                continue
            if any(not math.isfinite(value) for value in values):
                continue
            for name, value in zip(columns, values):
                collected[name].append(value)
    arrays = {name: np.asarray(values, dtype=float)
              for name, values in collected.items()}
    order = np.argsort(arrays['wall_time_sec'])
    return {name: values[order] for name, values in arrays.items()}


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('csv')
    parser.add_argument('--angle-column', default='swing_axis_angle_deg')
    parser.add_argument('--rope-length-m', type=float, default=0.9017)
    parser.add_argument('--nonlinearity-gain', type=float, default=1.19)
    parser.add_argument('--window-s', type=float, default=10.0)
    parser.add_argument('--step-s', type=float, default=2.5)
    parser.add_argument('--omega-min', type=float, default=2.6)
    parser.add_argument('--omega-max', type=float, default=4.2)
    parser.add_argument('--grid-count', type=int, default=241)
    parser.add_argument('--damping-grid', type=int, default=33)
    parser.add_argument('--min-amplitude-deg', type=float, default=0.5)
    parser.add_argument('--skip-start-s', type=float, default=2.0,
                        help='Discard this much of the decay, letting the '
                             'trolley transient and any second mode settle.')
    parser.add_argument('--out-csv', default='')
    args = parser.parse_args()

    rows = load_run(args.csv, args.angle_column)
    span = find_free_decay(rows)
    if len(span) < 500:
        raise SystemExit('no usable free-decay span found')

    times = rows['wall_time_sec'][span]
    angles = rows[args.angle_column][span]
    times = times - times[0]
    keep = times >= args.skip_start_s
    times, angles = times[keep], angles[keep]
    duration = float(times[-1] - times[0])
    print(f'free decay: {duration:.1f}s, {len(times)} samples, '
          f'{len(times)/duration:.1f} Hz')

    results = []
    start = float(times[0])
    while start + args.window_s <= times[-1]:
        mask = (times >= start) & (times < start + args.window_s)
        if mask.sum() >= 200:
            fit = fit_damped_window(
                times[mask], angles[mask],
                args.omega_min, args.omega_max,
                args.grid_count, args.damping_grid)
            if fit['amplitude_deg'] >= args.min_amplitude_deg:
                amplitude_mm = (
                    1000.0 * args.rope_length_m
                    * math.sin(math.radians(fit['amplitude_deg'])))
                ideal = correct_finite_amplitude_frequency(
                    fit['omega_rad_s'], amplitude_mm, args.rope_length_m)
                tuned = correct_finite_amplitude_frequency(
                    fit['omega_rad_s'], amplitude_mm, args.rope_length_m,
                    args.nonlinearity_gain)
                fit['center_s'] = start + 0.5 * args.window_s
                fit['corrected_ideal_rad_s'] = ideal.small_angle_omega_rad_s
                fit['corrected_tuned_rad_s'] = tuned.small_angle_omega_rad_s
                results.append(fit)
        start += args.step_s

    if len(results) < 4:
        raise SystemExit('too few usable windows')

    amplitude = np.asarray([r['amplitude_deg'] for r in results])
    omega = np.asarray([r['omega_rad_s'] for r in results])
    ideal = np.asarray([r['corrected_ideal_rad_s'] for r in results])
    tuned = np.asarray([r['corrected_tuned_rad_s'] for r in results])

    print(f'\n{len(results)} windows, amplitude '
          f'{amplitude.max():.2f} -> {amplitude.min():.2f} deg\n')
    header = (f"{'t_mid':>8s} {'amp°':>7s} {'raw ω':>9s} {'corr ideal':>11s} "
              f"{'corr gain':>10s} {'λ':>8s} {'nrmse':>7s}")
    print(header)
    print('-' * len(header))
    for r in results:
        print(f"{r['center_s']:8.1f} {r['amplitude_deg']:7.2f} "
              f"{r['omega_rad_s']:9.4f} {r['corrected_ideal_rad_s']:11.4f} "
              f"{r['corrected_tuned_rad_s']:10.4f} {r['lambda_1_s']:8.5f} "
              f"{r['nrmse']:7.4f}")

    # Fit the softening law omega = omega_0 (1 - c theta^2) over the sweep.
    theta = np.radians(amplitude)
    design = np.column_stack((np.ones_like(theta), -theta ** 2))
    coefficients, *_ = np.linalg.lstsq(design, omega, rcond=None)
    omega_0 = float(coefficients[0])
    coefficient = float(coefficients[1] / coefficients[0])
    prediction = design @ coefficients
    residual = omega - prediction
    dof = max(1, len(omega) - 2)
    sigma2 = float(residual @ residual) / dof
    covariance = sigma2 * np.linalg.inv(design.T @ design)
    omega_0_err = float(np.sqrt(covariance[0, 0]))
    slope_err = float(np.sqrt(covariance[1, 1]))
    coefficient_err = abs(coefficient) * math.hypot(
        slope_err / coefficients[1], omega_0_err / omega_0)

    print('\nsoftening law  omega = omega_0 (1 - c theta^2)')
    print(f'  omega_0            {omega_0:.4f} +/- {omega_0_err:.4f} rad/s')
    print(f'  c                  {coefficient:.4f} +/- {coefficient_err:.4f}'
          f'   (ideal 1/16 = {IDEAL_COEFFICIENT:.4f})')
    print(f'  implied gain       {coefficient / IDEAL_COEFFICIENT:.3f}')
    print(f'  fit rmse           {math.sqrt(sigma2):.5f} rad/s')

    late = amplitude <= max(amplitude.min() * 1.5, 2.0)
    if late.sum() >= 2:
        pole = float(np.mean(omega[late]))
        print(f'\ninternal ground truth (windows below '
              f'{max(amplitude.min()*1.5, 2.0):.2f} deg):')
        print(f'  raw omega there    {pole:.4f} rad/s')
        for label, values in (('ideal', ideal), ('gain', tuned)):
            print(f'  corrected ({label:5s})  spread {values.max()-values.min():.4f}'
                  f'   mean {values.mean():.4f}'
                  f'   offset vs pole {1e2*(values.mean()/pole-1):+.3f}%')
    print(f'\nraw omega spread      {omega.max()-omega.min():.4f} rad/s')
    print(f'corrected spread      ideal {ideal.max()-ideal.min():.4f}'
          f'   gain {tuned.max()-tuned.min():.4f}')

    if args.out_csv:
        import csv as csv_module
        fields = ['center_s', 'amplitude_deg', 'omega_rad_s',
                  'corrected_ideal_rad_s', 'corrected_tuned_rad_s',
                  'lambda_1_s', 'offset_deg', 'rmse_deg', 'nrmse']
        with open(args.out_csv, 'w', newline='') as handle:
            writer = csv_module.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for r in results:
                writer.writerow({name: r[name] for name in fields})
        print(f'\nwrote {args.out_csv}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
