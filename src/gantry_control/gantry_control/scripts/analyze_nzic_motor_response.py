#!/usr/bin/env python3
"""Reconstruct NZIC modal residual from commanded and measured trolley velocity."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def modal_terminal_amplitude_mm(
    time_s: np.ndarray,
    trolley_velocity_mm_s: np.ndarray,
    initial_swing_mm: float,
    initial_payload_velocity_mm_s: float,
    omega_rad_s: float,
) -> float:
    """Return terminal modal amplitude for x'' + w^2*x = -du/dt."""
    t = np.asarray(time_s, dtype=float)
    u = np.asarray(trolley_velocity_mm_s, dtype=float)
    if t.ndim != 1 or u.ndim != 1 or len(t) != len(u) or len(t) < 2:
        raise ValueError('time and velocity must be equal one-dimensional arrays')
    if not np.all(np.isfinite(t)) or not np.all(np.isfinite(u)):
        raise ValueError('time and velocity must be finite')
    if np.any(np.diff(t) <= 0.0):
        raise ValueError('time must be strictly increasing')
    if not math.isfinite(omega_rad_s) or omega_rad_s <= 0.0:
        raise ValueError('omega must be positive and finite')

    edge_time_s = np.concatenate((
        np.asarray((0.0,)),
        0.5 * (t[:-1] + t[1:]),
        np.asarray((t[-1],)),
    ))
    velocity_steps = np.diff(np.concatenate((
        np.asarray((0.0,)), u, np.asarray((0.0,)),
    )))
    initial_modal_velocity = (
        float(initial_payload_velocity_mm_s)
        + 1j * omega_rad_s * float(initial_swing_mm)
    )
    forcing = np.sum(
        velocity_steps * np.exp(-1j * omega_rad_s * edge_time_s)
    )
    terminal_modal_velocity = np.exp(
        1j * omega_rad_s * t[-1]
    ) * (initial_modal_velocity - forcing)
    return float(abs(terminal_modal_velocity) / omega_rad_s)


def amplitude_mm_to_deg(amplitude_mm: np.ndarray, rope_length_m: float) -> np.ndarray:
    ratio = np.clip(np.asarray(amplitude_mm) / (1000.0 * rope_length_m), -1.0, 1.0)
    return np.degrees(np.arcsin(ratio))


def fit_stationary_start_state(
    time_from_start_s: np.ndarray,
    swing_mm: np.ndarray,
    omega_rad_s: float,
) -> tuple[float, float, float]:
    """Fit stationary pre-start swing and evaluate x and xdot at t=0."""
    t = np.asarray(time_from_start_s, dtype=float)
    x = np.asarray(swing_mm, dtype=float)
    if len(t) < 8 or len(t) != len(x):
        raise ValueError('pre-start fit needs at least eight paired samples')
    design = np.column_stack((
        np.ones_like(t),
        t,
        np.cos(omega_rad_s * t),
        np.sin(omega_rad_s * t),
    ))
    coefficients, _, _, _ = np.linalg.lstsq(design, x, rcond=None)
    residual = x - design @ coefficients
    position_mm = float(coefficients[0] + coefficients[2])
    velocity_mm_s = float(coefficients[1] + omega_rad_s * coefficients[3])
    rmse_mm = float(np.sqrt(np.mean(residual * residual)))
    return position_mm, velocity_mm_s, rmse_mm


def _load_run(
    csv_path: Path,
    post_command_tail_s: float,
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    with csv_path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f'CSV is empty: {csv_path}')

    numeric: list[tuple[float, float, float, float, str]] = []
    for row in rows:
        try:
            numeric.append((
                float(row['run_time_sec']),
                float(row['cmd_vx_mm_s']),
                float(row['cart_vx_mm_s']),
                float(row['swing_mm']),
                row['phase'],
            ))
        except (KeyError, TypeError, ValueError):
            continue
    first = next(
        i for i, value in enumerate(numeric)
        if value[4] == 'maneuver' and abs(value[1]) > 1.0e-6
    )
    residual_first = next(
        i for i in range(first + 1, len(numeric))
        if numeric[i][4] == 'residual'
    )
    residual_start_s = numeric[residual_first][0]
    last = next(
        (
            i for i in range(residual_first, len(numeric))
            if numeric[i][0] >= residual_start_s + post_command_tail_s
        ),
        len(numeric) - 1,
    )
    segment = numeric[first:last + 1]
    time_s = np.asarray([value[0] for value in segment], dtype=float)
    time_s -= time_s[0]
    data = {
        'time_s': time_s,
        'command_mm_s': np.asarray([value[1] for value in segment]),
        'measured_mm_s': np.asarray([value[2] for value in segment]),
        'prestart_time_s': np.asarray([
            value[0] - numeric[first][0] for value in numeric[:first]
        ]),
        'prestart_measured_velocity_mm_s': np.asarray([
            value[2] for value in numeric[:first]
        ]),
        'prestart_swing_mm': np.asarray([value[3] for value in numeric[:first]]),
    }

    summary_path = csv_path.with_name(csv_path.stem + '_summary.json')
    if not summary_path.exists():
        raise FileNotFoundError(f'missing run summary: {summary_path}')
    with summary_path.open() as stream:
        summary = json.load(stream)
    return data, summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Compare ideal-command and measured-motor NZIC residual predictions.')
    parser.add_argument('csv', type=Path)
    parser.add_argument('--rope-length-m', type=float, required=True)
    parser.add_argument('--evaluation-omega-rad-s', type=float, default=0.0)
    parser.add_argument('--omega-min-rad-s', type=float, default=2.8)
    parser.add_argument('--omega-max-rad-s', type=float, default=4.1)
    parser.add_argument('--omega-count', type=int, default=401)
    parser.add_argument(
        '--post-command-tail-s',
        type=float,
        default=0.25,
        help=(
            'Measured-velocity tail retained after the command reaches zero. '
            'This must exceed the physical stopping delay (default: 0.25 s).'
        ),
    )
    parser.add_argument(
        '--prestart-fit-window-s',
        type=float,
        default=0.9,
        help='Stationary swing history used to estimate the start IC (default: 0.9 s).',
    )
    parser.add_argument('--output', type=Path)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if args.rope_length_m <= 0.0:
        raise SystemExit('--rope-length-m must be positive')
    if args.omega_count < 3 or args.omega_max_rad_s <= args.omega_min_rad_s:
        raise SystemExit('invalid frequency sweep')
    if not math.isfinite(args.post_command_tail_s) or args.post_command_tail_s <= 0.0:
        raise SystemExit('--post-command-tail-s must be positive and finite')
    if not math.isfinite(args.prestart_fit_window_s) or args.prestart_fit_window_s <= 0.0:
        raise SystemExit('--prestart-fit-window-s must be positive and finite')

    csv_path = args.csv.expanduser().resolve()
    data, summary = _load_run(csv_path, args.post_command_tail_s)
    solver_x = float(summary['initial_swing_mm'])
    solver_v = float(summary['initial_payload_velocity_mm_s'])
    measured_x = float(summary['measured_command_start_swing_mm'])
    measured_v = float(summary['measured_command_start_payload_velocity_mm_s'])
    design_omega = float(summary['shaper_omega_n_rad_s'])
    evaluation_omega = (
        float(args.evaluation_omega_rad_s)
        if args.evaluation_omega_rad_s > 0.0 else design_omega
    )
    omega = np.linspace(
        args.omega_min_rad_s, args.omega_max_rad_s, args.omega_count)

    def sweep(velocity: np.ndarray, x0: float, v0: float) -> np.ndarray:
        return np.asarray([
            modal_terminal_amplitude_mm(
                data['time_s'], velocity, x0, v0, value)
            for value in omega
        ])

    ideal_solver = sweep(data['command_mm_s'], solver_x, solver_v)
    motor_solver = sweep(data['measured_mm_s'], solver_x, solver_v)
    motor_measured = sweep(data['measured_mm_s'], measured_x, measured_v)
    prestart_mask = (
        (data['prestart_time_s'] >= -args.prestart_fit_window_s)
        & (data['prestart_time_s'] < 0.0)
        & (np.abs(data['prestart_measured_velocity_mm_s']) < 5.0)
    )
    prestart_time = data['prestart_time_s'][prestart_mask]
    prestart_swing = data['prestart_swing_mm'][prestart_mask]
    fitted_states = np.asarray([
        fit_stationary_start_state(prestart_time, prestart_swing, value)[:2]
        for value in omega
    ])
    motor_fitted = np.asarray([
        modal_terminal_amplitude_mm(
            data['time_s'],
            data['measured_mm_s'],
            state[0],
            state[1],
            value,
        )
        for value, state in zip(omega, fitted_states)
    ])

    output = args.output or csv_path.with_name(csv_path.stem + '_motor_response.png')
    output = output.expanduser().resolve()
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), constrained_layout=True)
    axes[0].plot(omega, amplitude_mm_to_deg(ideal_solver, args.rope_length_m),
                 label='Commanded velocity, solver IC')
    axes[0].plot(omega, amplitude_mm_to_deg(motor_solver, args.rope_length_m),
                 label='Measured velocity, solver IC')
    axes[0].plot(omega, amplitude_mm_to_deg(motor_measured, args.rope_length_m),
                 label='Measured velocity, measured start IC')
    axes[0].plot(omega, amplitude_mm_to_deg(motor_fitted, args.rope_length_m),
                 label='Measured velocity, fitted pre-start IC')
    axes[0].axvline(design_omega, color='black', linestyle='--', linewidth=1,
                    label=f'design omega={design_omega:.4f}')
    if not math.isclose(evaluation_omega, design_omega):
        axes[0].axvline(evaluation_omega, color='gray', linestyle=':', linewidth=1,
                        label=f'evaluation omega={evaluation_omega:.4f}')
    axes[0].set_xlabel('Assumed modal frequency (rad/s)')
    axes[0].set_ylabel('Predicted residual amplitude (deg)')
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(data['time_s'], data['command_mm_s'], label='Commanded velocity')
    axes[1].plot(data['time_s'], data['measured_mm_s'], label='Measured velocity')
    axes[1].set_xlabel('Time from first command (s)')
    axes[1].set_ylabel('Trolley velocity (mm/s)')
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    fig.suptitle(f'NZIC motor-response reconstruction: {csv_path.stem}')
    fig.savefig(output, dpi=180)
    plt.close(fig)

    def at(value: np.ndarray, frequency: float) -> float:
        return float(np.interp(frequency, omega, value))

    result = {
        'csv': str(csv_path),
        'plot': str(output),
        'design_omega_rad_s': design_omega,
        'evaluation_omega_rad_s': evaluation_omega,
        'solver_initial_state_mm_mm_s': [solver_x, solver_v],
        'measured_initial_state_mm_mm_s': [measured_x, measured_v],
        'fitted_prestart_state_mm_mm_s': [
            float(np.interp(evaluation_omega, omega, fitted_states[:, 0])),
            float(np.interp(evaluation_omega, omega, fitted_states[:, 1])),
        ],
        'predicted_at_evaluation_omega_deg': {
            'commanded_velocity_solver_ic': float(amplitude_mm_to_deg(
                at(ideal_solver, evaluation_omega), args.rope_length_m)),
            'measured_velocity_solver_ic': float(amplitude_mm_to_deg(
                at(motor_solver, evaluation_omega), args.rope_length_m)),
            'measured_velocity_measured_ic': float(amplitude_mm_to_deg(
                at(motor_measured, evaluation_omega), args.rope_length_m)),
            'measured_velocity_fitted_prestart_ic': float(amplitude_mm_to_deg(
                at(motor_fitted, evaluation_omega), args.rope_length_m)),
        },
        'observed_final_5s_half_p2p_deg': (
            0.5 * float(summary['residual_final_5s_p2p_deg'])
        ),
    }
    json_path = output.with_suffix('.json')
    with json_path.open('w') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps(result, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
