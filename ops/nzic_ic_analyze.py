#!/usr/bin/env python3
"""Residual metrics and figures for the nonzero-IC campaign (see nzic_ic_campaign.py).

    python3 ops/nzic_ic_analyze.py L090            # metrics.csv + figures for one length
    python3 ops/nzic_ic_analyze.py L090 --reps 1   # only rep 1

Per run, from the CSV (not the player summary):
  gate_x_mm, gate_v_mm_s   state the start gate accepted (offset-free fit)
  amp_deg                  main-swing amplitude after the stop: damped-sinusoid fit
                           from 2 s to 12 s after the stop (ignores the ~10 Hz ringing)
  p2p_deg                  peak-to-peak swing angle from 2 s to 12 s after the stop
  rms_deg                  RMS of the demeaned swing angle over the same window
Writes L<cm>/analysis/metrics.csv, residual_traces.png/.pdf and, with more than one rep,
boxplots.png/.pdf.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nzic_ic_campaign as camp  # noqa: E402

WINDOW = (2.0, 12.0)
CASE_LABEL = {'X': 'X: peak (v0 = 0)', 'V': 'V: bottom (x0 = 0)',
              'XV': 'XV: 45 deg of phase before the peak',
              'XVp': 'XVp: 8 deg, 5 deg/s (11 deg from the peak)'}
SHAPER_LABEL = {'zeroic': 'zero-IC (ZV)', 'icaware': 'IC-aware'}
COLOR = {'zeroic': '#eb6834', 'icaware': '#2a78d6'}


def _column(rows, key):
    out = []
    for row in rows:
        try:
            out.append(float(row[key]))
        except (KeyError, TypeError, ValueError):
            out.append(math.nan)
    return np.asarray(out)


def load_run(path):
    with open(path, newline='') as handle:
        rows = list(csv.DictReader(handle))
    # wall_time_sec runs forward through the whole run; move_time_sec counts
    # backwards before the move. Swing-up commands stay below 50 mm/s.
    t = _column(rows, 'wall_time_sec')
    cmd = _column(rows, 'cmd_vx_mm_s')
    ang = _column(rows, 'swing_pitch_deg')
    ps = _column(rows, 'payload_sample_time_s')
    moving = np.flatnonzero(np.abs(cmd) > 50.0)
    t_start = t[moving[0]] if len(moving) else math.nan
    t_stop = t[moving[-1] + 1] if len(moving) and moving[-1] + 1 < len(t) else math.nan
    _, first = np.unique(ps, return_index=True)
    keep = np.sort(first)
    keep = keep[np.isfinite(ang[keep]) & np.isfinite(t[keep])]
    return t[keep], ang[keep], t_start, t_stop


def metrics(path):
    t, ang, t_start, t_stop = load_run(path)
    m = (t >= t_stop + WINDOW[0]) & (t <= t_stop + WINDOW[1])
    tw, yw = t[m] - t[m][0], ang[m]
    _, _, _, amp = camp.fit_omega(tw, yw, 2.8, 3.8) if len(tw) > 200 else (0, 0, 0, math.nan)
    summary = json.loads(Path(str(path).replace('.csv', '_summary.json')).read_text())
    return dict(
        gate_x_mm=summary.get('predicted_command_start_swing_mm'),
        gate_v_mm_s=summary.get('predicted_command_start_payload_velocity_mm_s'),
        A0=summary.get('A0'), A1=summary.get('A1'), Ts_s=summary.get('switch_time_s'),
        travel_mm=summary.get('travel_mm'),
        amp_deg=amp, p2p_deg=float(np.ptp(yw)),
        rms_deg=float(np.sqrt(np.mean((yw - yw.mean()) ** 2))),
    ), (t - t_start, ang - np.mean(ang[t >= t_stop + WINDOW[0]]), t_stop - t_start)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('length_tag', help='e.g. L090')
    parser.add_argument('--reps', type=int, nargs='*', help='only these reps')
    args = parser.parse_args(argv)
    folder = camp.LOG_ROOT / args.length_tag
    with (folder / 'plan.csv').open() as handle:
        plan = list(csv.DictReader(handle))
    results, traces = [], {}
    for row in plan:
        path = folder / row['csv']
        if not path.exists() or row.get('status') == 'redo':
            continue
        if args.reps and int(row['rep']) not in args.reps:
            continue
        values, trace = metrics(path)
        results.append(dict(order=int(row['order']), case=row['case'], shaper=row['shaper'],
                            rep=int(row['rep']), x0_target_mm=row['x0_mm'],
                            v0_target_mm_s=row['v0_mm_s'], **values))
        traces[(row['case'], row['shaper'], int(row['rep']))] = trace
    if not results:
        print('no finished runs found', file=sys.stderr)
        return 1
    out = folder / 'analysis'
    out.mkdir(exist_ok=True)
    with (out / 'metrics.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        for row in results:
            writer.writerow({k: (round(v, 4) if isinstance(v, float) else v)
                             for k, v in row.items()})
    print(f'{"run":>3} {"case":4} {"shaper":8} {"rep":>3} {"gate x":>7} {"gate v":>7} '
          f'{"amp deg":>8} {"p2p deg":>8}')
    for r in results:
        print(f'{r["order"]:3d} {r["case"]:4} {r["shaper"]:8} {r["rep"]:3d} '
              f'{r["gate_x_mm"]:7.1f} {r["gate_v_mm_s"]:7.1f} {r["amp_deg"]:8.3f} '
              f'{r["p2p_deg"]:8.3f}')
    plot(results, traces, out, args.length_tag)
    print(f'wrote {out}')
    return 0


def plot(results, traces, out, tag):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'pdf.fonttype': 42, 'font.size': 8, 'axes.labelsize': 8,
                         'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7})
    cases = [c for c in ('X', 'V', 'XV') if any(r['case'] == c for r in results)]
    fig, axes = plt.subplots(len(cases), 1, figsize=(7.0, 1.9 * len(cases)), sharex=True,
                             constrained_layout=True)
    axes = np.atleast_1d(axes)
    for ax, case in zip(axes, cases):
        for shaper in ('zeroic', 'icaware'):
            keys = sorted(k for k in traces if k[0] == case and k[1] == shaper)
            for i, key in enumerate(keys):
                t, y, t_stop = traces[key]
                ax.plot(t, y, color=COLOR[shaper], lw=0.8, alpha=0.9 if i == 0 else 0.5,
                        label=SHAPER_LABEL[shaper] if i == 0 else None)
            if keys:
                ax.axvspan(0, traces[keys[0]][2], color='0.92', lw=0)
        ax.set_title(CASE_LABEL[case], loc='left', fontsize=8)
        ax.set_ylabel('swing (deg)')
        ax.axhline(0, color='0.6', lw=0.5)
        ax.grid(alpha=0.3)
        ax.legend(loc='upper right', frameon=False)
    axes[-1].set_xlabel('time from move start (s); shaded: move')
    axes[0].set_xlim(-3, 16)
    fig.suptitle(f'{tag}: swing angle, zero-IC vs IC-aware', fontsize=9)
    for ext in ('png', 'pdf'):
        fig.savefig(out / f'residual_traces.{ext}', dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.5, 2.6), constrained_layout=True)
    for i, case in enumerate(cases):
        for j, shaper in enumerate(('zeroic', 'icaware')):
            vals = [r['amp_deg'] for r in results if r['case'] == case and r['shaper'] == shaper]
            if vals:
                ax.plot(np.full(len(vals), 3 * i + j), vals, 'o', ms=5, color=COLOR[shaper],
                        label=SHAPER_LABEL[shaper] if i == 0 else None)
    ax.set_yscale('log')
    ax.set_xticks([3 * i + 0.5 for i in range(len(cases))], cases)
    ax.set_xlim(-1, 3 * len(cases) - 1)
    ax.set_ylabel('residual amplitude (deg)')
    ax.grid(alpha=0.3, axis='y')
    ax.legend(frameon=False, loc='lower right')
    ax.set_title(f'{tag}: residual swing after the move', fontsize=9)
    for ext in ('png', 'pdf'):
        fig.savefig(out / f'residual_amplitude.{ext}', dpi=200)
    plt.close(fig)

    if max(r['rep'] for r in results) > 1:
        fig, ax = plt.subplots(figsize=(4.5, 2.6), constrained_layout=True)
        positions, data, colors, labels = [], [], [], []
        for i, case in enumerate(cases):
            for j, shaper in enumerate(('zeroic', 'icaware')):
                vals = [r['amp_deg'] for r in results if r['case'] == case and r['shaper'] == shaper]
                if vals:
                    positions.append(3 * i + j)
                    data.append(vals)
                    colors.append(COLOR[shaper])
            labels.append((3 * i + 0.5, case))
        box = ax.boxplot(data, positions=positions, widths=0.7, patch_artist=True,
                         medianprops=dict(color='k'))
        for patch, color in zip(box['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)
        for pos, vals in zip(positions, data):
            ax.plot(np.full(len(vals), pos), vals, 'k.', ms=3)
        ax.set_yscale('log')
        ax.set_xticks([p for p, _ in labels], [c for _, c in labels])
        ax.set_ylabel('residual amplitude (deg)')
        ax.grid(alpha=0.3, axis='y')
        handles = [plt.Rectangle((0, 0), 1, 1, color=COLOR[s], alpha=0.6) for s in COLOR]
        ax.legend(handles, [SHAPER_LABEL[s] for s in COLOR], frameon=False)
        for ext in ('png', 'pdf'):
            fig.savefig(out / f'boxplots.{ext}', dpi=200)
        plt.close(fig)


if __name__ == '__main__':
    sys.exit(main())
