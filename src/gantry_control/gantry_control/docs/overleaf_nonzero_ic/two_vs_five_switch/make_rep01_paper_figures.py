#!/usr/bin/env python3
"""Rep01 paper figures for the NZIC two-switch vs. five-switch campaign.

Produces, with identical axis scales across plants:
  fig_rep01_residual_nominal.pdf    residual swing, nominal rope
  fig_rep01_residual_perturbed.pdf  residual swing, shortened rope
  fig_rep01_velocity_profiles.pdf   commanded/measured trolley velocity

Usage: make_rep01_paper_figures.py <extracted campaign dir> [output dir]
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ANGLE = 'swing_axis_angle_deg'
STYLE = {
    'two_switch': dict(color='#D55E00', ls='--', lw=1.0, label='Nonrobust two-switch'),
    'five_switch': dict(color='#0072B2', ls='-', lw=1.0, label='Robust five-switch'),
}
RESIDUAL_T = (0.0, 15.0)
FINAL_WINDOW = (10.0, 15.0)
COLUMN_W = 3.45

plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 8,
    'axes.labelsize': 8,
    'legend.fontsize': 7,
    'xtick.labelsize': 7,
    'ytick.labelsize': 7,
    'axes.linewidth': 0.6,
    'pdf.fonttype': 42,
})


def load(runs: Path, plant: str, method: str):
    stem = f'{plant}_{method}_rep01'
    data = pd.read_csv(runs / f'{stem}.csv', low_memory=False)
    summary = json.loads((runs / f'{stem}_summary.json').read_text())
    return data, summary


def unique_payload(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per encoder sample (the command stream repeats stale samples)."""
    return frame.drop_duplicates('payload_sample_time_s', keep='first')


def residual_trace(data: pd.DataFrame, summary: dict):
    residual = unique_payload(data[data['phase'] == 'residual'])
    t = residual['run_time_sec'].to_numpy()
    angle = residual[ANGLE].to_numpy() - summary['swing_plot_demean_offset_deg']
    return t - t[0], angle


def residual_figure(runs: Path, plant: str, ylim: float, out: Path):
    fig, ax = plt.subplots(figsize=(COLUMN_W, 2.15), constrained_layout=True)
    ax.axvspan(*FINAL_WINDOW, color='0.92', lw=0, zorder=0)
    ax.text(12.5, ylim * 0.88, 'final 5 s', ha='center', va='top', fontsize=6.5, color='0.35')
    for method in ('two_switch', 'five_switch'):
        data, summary = load(runs, plant, method)
        t, angle = residual_trace(data, summary)
        p2p = summary['residual_final_5s_p2p_deg']
        style = dict(STYLE[method])
        style['label'] = f"{style['label']} ({p2p:.3f}$^\\circ$ p2p)"
        ax.plot(t, angle, **style)
    ax.axhline(0.0, color='0.4', lw=0.4)
    ax.set_xlim(*RESIDUAL_T)
    ax.set_ylim(-ylim, ylim)
    ax.set_xlabel('Time after shaped command ends (s)')
    ax.set_ylabel('Residual swing (deg)')
    ax.grid(alpha=0.25, lw=0.4)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=1, frameon=False)
    fig.savefig(out.with_suffix('.pdf'))
    fig.savefig(out.with_suffix('.png'), dpi=300)
    plt.close(fig)


def velocity_figure(runs: Path, out: Path):
    fig, axes = plt.subplots(2, 1, figsize=(COLUMN_W, 2.8), sharex=True,
                             constrained_layout=True)
    for ax, method in zip(axes, ('two_switch', 'five_switch')):
        data, _ = load(runs, 'nominal', method)
        t0 = data.loc[data['phase'] == 'maneuver', 'run_time_sec'].iloc[0]
        window = data[(data['run_time_sec'] >= t0 - 0.3) & (data['run_time_sec'] <= t0 + 3.2)]
        t = window['run_time_sec'].to_numpy() - t0
        ax.step(t, window['cmd_vx_mm_s'], where='post', color=STYLE[method]['color'],
                lw=1.0, label='Commanded')
        ax.plot(t, window['cart_vx_mm_s'], color='0.2', lw=0.8, ls=':', label='Measured')
        ax.set_ylim(-30, 400)
        ax.set_ylabel('$\\dot{x}_i$ (mm/s)')
        ax.set_title(STYLE[method]['label'], fontsize=7.5, loc='left', pad=2)
        ax.grid(alpha=0.25, lw=0.4)
    axes[0].legend(loc='upper right', frameon=False)
    axes[-1].set_xlim(-0.3, 3.2)
    axes[-1].set_xlabel('Time from command start (s)')
    fig.savefig(out.with_suffix('.pdf'))
    fig.savefig(out.with_suffix('.png'), dpi=300)
    plt.close(fig)


def main():
    root = Path(sys.argv[1])
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent
    runs = root / 'runs'
    # One symmetric y-limit shared by both residual figures.
    peak = 0.0
    for plant in ('nominal', 'perturbed'):
        for method in ('two_switch', 'five_switch'):
            _, angle = residual_trace(*load(runs, plant, method))
            peak = max(peak, float(np.nanmax(np.abs(angle))))
    ylim = np.ceil(peak * 1.15 * 4) / 4
    for plant in ('nominal', 'perturbed'):
        residual_figure(runs, plant, ylim, out_dir / f'fig_rep01_residual_{plant}')
    velocity_figure(runs, out_dir / 'fig_rep01_velocity_profiles')
    print(f'shared residual y-limit: +/-{ylim} deg')


if __name__ == '__main__':
    main()
