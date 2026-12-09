#!/usr/bin/env python3
"""Nonzero-IC campaign: zero-IC (ZV) vs IC-aware two-switch shaper.

Three initial conditions, set by swing-up and a live-state start gate:
  X   payload at its forward peak:        x0 = L sin(8 deg),  v0 = 0
  V   payload at the bottom, moving +x:   x0 = 0,             v0 = omega * L sin(8 deg)
  XV  45 deg of phase before the peak:   x0 = A cos 45,      v0 = omega * A sin 45
      (same 8 deg swing; A = L sin(8 deg))
  XVp professor's state, used in L090 runs 01 and 06 only:
                                          x0 = L sin(8 deg),  v0 = L * (5 deg/s)
      This is only 11 deg of phase from the peak, so it behaves almost like X.
Positive is the direction of travel. Each IC is run with two non-robust shapers
that start at the same gated state:
  icaware  two-switch closed form designed with the target (x0, v0)
  zeroic   the same solver with (0, 0), which is the ZV shaper
Move: 1100 mm. vmax is set per rope length so the main pulse lasts 1.45 swing
periods: vmax = 1100 * omega / (2 pi * 1.45).

Per rope length:
  1. Launch with rope_length_m:=<L> and the payload hanging still.
  2. Run the swing-up-only command from `plan --length L` (no --omega yet).
  3. python3 ops/nzic_ic_campaign.py omega <that csv>
  4. python3 ops/nzic_ic_campaign.py baseline --length L --omega <value>
     (zero-IC move from rest; should leave about 0.1 deg).
  5. python3 ops/nzic_ic_campaign.py plan --length L --omega <value> --write
     and run the commands in the printed order (6 per repetition).

Files, under ~/crane_ws/log/nzic_ic/L<cm>/:
  sysid/     swing-up-only free swing and its omega fit
  baseline/  zero-IC moves from rest
  runs/      the 30 runs, named L<cm>_run<order>_<case>_<shaper>_rep<n>
  plan.csv   run order with omega and vmax; status and notes are filled in
             as runs are checked
  commands.txt  the printed commands

Set 2, robustness (subcommand `robust`): XV only, non-robust two-switch vs the
professor's robust three-pulse, both designed at the nominal 0.9 m omega and held
fixed while the rope changes (0.8, 0.85, 0.9, 0.95, 1.0 m; changed from 0.5-1.3 m on
2026-12-03 at the co-authors' request), 5 runs each per rope.
Every run uses the same move (1000 mm at 375 mm/s) and the same start state
(x0 66.5 mm, v0 218.8 mm/s: 6 deg of swing, 45 deg before the peak at 0.9 m). The rope's own omega (from its swing test) is used only to swing up,
fit the live state at the gate and size the gate. On ropes other than 0.9 m a
check run (non-robust designed with the rope's own omega) comes first; it should
leave almost no swing, which confirms the start-state measurement on that rope.
Files under L<cm>/MSSPNZIC/, named MSSPNZIC_L<cm>_run<NN>_<shaper>_rep<NN>.csv.

Nothing here talks to ROS or the gantry. It only prints commands and reads CSVs.
"""
from __future__ import annotations

import argparse
import csv
import math
import random
import sys
from pathlib import Path

import numpy as np

LOG_ROOT = Path.home() / 'crane_ws' / 'log' / 'nzic_ic'
XF_MM = 1100.0
PULSE_PERIODS = 1.45
IC_DEG = 8.0
XV_RATE_DEG_S = 5.0
GATE_DEG = 0.2          # gate radius in phase space, as a swing angle
REPS = 1   # one run of each case/shaper pair per length (was 5 for L090)
CASES = ('X', 'V', 'XV')
SHAPERS = ('icaware', 'zeroic')

COMMON = [
    '--profile nonzero-ic', '--axis x',
    # workspace max lowered from 1150 to 1090 on 2026-12-03: after re-homing that day the trolley
    # touched the far end from about x = 1098 mm (1100 mm move from x = 28 mm); Dec 1-2 runs reached
    # 1135 mm cleanly. The player's preflight refuses moves that would end past 1085 mm.
    '--max-travel-mm 1150', '--workspace-min-mm 0', '--workspace-max-mm 1090',
    '--workspace-margin-mm 5', '--stream-rate-hz 100', '--gantry-fresh-timeout 0.25',
    '--require-encoder-health', '--nonzero-ic-max-payload-queue-delay-ms 15',
    '--no-nonzero-ic-adaptive-frequency',
    # Refuse to start without real-time priority, with a rope-length mismatch, a slow
    # encoder or a move that would leave the workspace. Saves <run>_meta.json.
    '--preflight strict',
]
EXCITE = [
    '--excite', '--excite-angle-tolerance-deg 0.15', '--excite-angle-band-deg 0.5',
    '--excite-speed-mm-s 20', '--excite-initial-excursion-mm 3',
    '--excite-excursion-step-mm 0.5', '--excite-travel-budget-mm 40',
    '--excite-position-kp-s 1.5', '--excite-return-speed-mm-s 8',
    '--excite-return-tolerance-mm 0.5', '--excite-slew-mm-s2 100',
    '--excite-timeout-s 120', '--excite-settle-cycles 1', '--excite-standclear-s 5',
    '--excite-abort-angle-deg 15',
]


# Set 2 (robustness). Design point (user, 2026-12-03): XV at 45 deg of phase with a
# 6 deg swing at 0.9 m (94.1 mm). The professor's robust three-pulse has forward-only
# solutions (all A_k >= 0, segments >= 0.4 s) up to about 6.5 deg at this phase; the
# solver's seed grid was widened on 2026-12-03 to find them (T2 of about 3.4 periods).
# Was 5 deg (55.5 mm, 182.5 mm/s) before that; no runs were made with it. vmax 375 / xf 1000 keeps every rope's move away from a whole
# number of its own swing periods (|sin(w_rope*Tp/2)| >= 0.40), where neither shaper
# can affect the swing.
OMEGA_NOM = 3.2895          # 0.9 m rope, L090 sysid
ROBUST_XF_MM = 1000.0
ROBUST_VMAX = 375.0
ROBUST_X0_MM = 66.5
ROBUST_V0_MM_S = 218.8
ROBUST_GATE_MM = 3.0        # gate half-width in x; velocity half-width is omega_rope * this
# Swing up slightly above the target amplitude: the swing then decays (about 0.6 mm
# per period) through the narrow gate instead of possibly stopping just below it.
ROBUST_EXCITE_MARGIN_DEG = 0.1
ROBUST_REPS = 5
# Phase-locked gate (added 2026-12-04): the box gate fired on the first 10 ms callback inside
# the box, i.e. ~8-9 ms early on average (start-state velocity ~+7-11 mm/s high in all 20 nominal
# runs). The phase lock fires at the exact target crossing once |A - A_target| <= tolerance.
PHASELOCK_AMP_TOL_MM = 1.0
PHASELOCK_WINDOW_S = 0.03
PHASELOCK_GATE_MM = 1.5          # box kept as a sanity check, tightened from ROBUST_GATE_MM
PHASELOCK_EXCITE_MARGIN_DEG = 0.2  # swing-up overshoot so the amplitude decays into tolerance
# Free-swing damping for the gate fit only (shapers stay zeta = 0): sigma = 0.0111 1/s from the
# 10 nominal pre-move windows; without it the 1.5 s fit reads the swing ~1 % (~0.9 mm) too big.
PHASELOCK_FIT_ZETA = 0.00336
ROBUST_SHAPERS = ('nonrobust', 'robust')


def length_tag(length_m):
    return f'L{round(length_m * 100):03d}'


def vmax_for(omega):
    return XF_MM * omega / (2.0 * math.pi * PULSE_PERIODS)


def ic_targets(length_m, omega):
    """(x0 mm, v0 mm/s) per case, in the linear swing model the shaper uses."""
    a = 1000.0 * length_m * math.sin(math.radians(IC_DEG))
    return {
        'X': (a, 0.0),
        'V': (0.0, a * omega),
        'XV': (a * math.cos(math.pi / 4), a * omega * math.sin(math.pi / 4)),
        'XVp': (a, 1000.0 * length_m * math.radians(XV_RATE_DEG_S)),
    }


def amplitude_deg(length_m, omega, x0, v0):
    amp_mm = math.hypot(x0, v0 / omega)
    return math.degrees(math.asin(min(1.0, amp_mm / (1000.0 * length_m))))


def command(args_list):
    return 'ros2 run gantry_control adaptive_paper_tdf_player.py \\\n  ' + ' \\\n  '.join(args_list)


def swing_up_command(length_m, omega_guess):
    out = LOG_ROOT / length_tag(length_m) / 'sysid' / f'{length_tag(length_m)}_sysid_rep01.csv'
    # Excite-only: no traverse, but the strict preflight still checks start + target-distance
    # against the 1085 mm workspace, so give it a short 300 mm move (never executed).
    vmax = ROBUST_VMAX
    return command(COMMON + [
        f'--target-distance-mm 300', f'--vmax-mm-s {vmax:.0f}',
        f'--nonzero-ic-max-command-speed-mm-s {vmax:.0f}',
        f'--robust-rope-length-m {length_m:g}',
        f'--nonzero-ic-omega-rad-s {omega_guess:.4f}', '--no-controller-timed-profile',
        *EXCITE, '--excite-only', f'--excite-omega-rad-s {omega_guess:.4f}',
        f'--excite-target-angle-deg {IC_DEG:.1f}', '--residual-window 30',
        '--auto-plot', f'--log-csv {out}',
    ])


def set_dir(vmax_fixed=None):
    """Sub-folder for a run set: '' for vmax per length, fixedv<vmax> for a fixed vmax."""
    return '' if vmax_fixed is None else f'fixedv{vmax_fixed:.0f}'


def run_command(length_m, omega, case, shaper, rep, order, vmax_fixed=None):
    tag = length_tag(length_m)
    vmax = vmax_for(omega) if vmax_fixed is None else vmax_fixed
    x0, v0 = ic_targets(length_m, omega)[case]
    gate_mm = 1000.0 * length_m * math.sin(math.radians(GATE_DEG))
    out = (LOG_ROOT / tag / set_dir(vmax_fixed) / 'runs'
           / f'{tag}_run{order:02d}_{case}_{shaper}_rep{rep:02d}.csv')
    shaper_args = (['--nonzero-ic-direct-use-target-state'] if shaper == 'icaware'
                   else ['--nonzero-ic-design-zero-ic'])
    return command(COMMON + [
        f'--target-distance-mm {XF_MM:.0f}', f'--vmax-mm-s {vmax:.0f}',
        f'--nonzero-ic-max-command-speed-mm-s {vmax:.0f}',
        f'--robust-rope-length-m {length_m:g}',
        f'--nonzero-ic-omega-rad-s {omega:.4f}',
        '--nonzero-ic-two-switch-professor', '--nonzero-ic-two-switch-delay-s 0',
        '--nonzero-ic-direct-state-start', '--no-nonzero-ic-start-at-peak',
        f'--nonzero-ic-direct-target-swing-mm {x0:.1f}',
        f'--nonzero-ic-direct-target-velocity-mm-s {v0:.1f}',
        f'--nonzero-ic-direct-swing-tolerance-mm {gate_mm:.1f}',
        f'--nonzero-ic-direct-velocity-tolerance-mm-s {omega * gate_mm:.1f}',
        '--nonzero-ic-direct-state-min-wait-s 2', '--nonzero-ic-direct-state-timeout-s 90',
        '--nonzero-ic-direct-fit-window-s 1.5',
        *shaper_args,
        '--controller-timed-profile', '--timed-profile-lead-s 0.15',
        '--timed-profile-actuation-lead-ms 14',
        *EXCITE, f'--excite-omega-rad-s {omega:.4f}',
        f'--excite-target-angle-deg {amplitude_deg(length_m, omega, x0, v0):.2f}',
        '--residual-window 15', '--auto-plot', f'--log-csv {out}',
    ])


def baseline_command(length_m, omega, rep):
    """Zero-IC (ZV) move from rest through the controller-timed path."""
    tag = length_tag(length_m)
    vmax = vmax_for(omega)
    gate_mm = 1000.0 * length_m * math.sin(math.radians(GATE_DEG))
    out = LOG_ROOT / tag / 'baseline' / f'{tag}_baseline_zeroic_rest_rep{rep:02d}.csv'
    return command(COMMON + [
        f'--target-distance-mm {XF_MM:.0f}', f'--vmax-mm-s {vmax:.0f}',
        f'--nonzero-ic-max-command-speed-mm-s {vmax:.0f}',
        f'--robust-rope-length-m {length_m:g}',
        f'--nonzero-ic-omega-rad-s {omega:.4f}',
        '--nonzero-ic-two-switch-professor', '--nonzero-ic-two-switch-delay-s 0',
        '--nonzero-ic-direct-state-start', '--no-nonzero-ic-start-at-peak',
        '--nonzero-ic-direct-target-swing-mm 0', '--nonzero-ic-direct-target-velocity-mm-s 0',
        f'--nonzero-ic-direct-swing-tolerance-mm {gate_mm:.1f}',
        f'--nonzero-ic-direct-velocity-tolerance-mm-s {omega * gate_mm:.1f}',
        '--nonzero-ic-direct-state-min-wait-s 2', '--nonzero-ic-direct-state-timeout-s 60',
        '--nonzero-ic-direct-fit-window-s 1.5', '--nonzero-ic-design-zero-ic',
        '--controller-timed-profile', '--timed-profile-lead-s 0.15',
        '--timed-profile-actuation-lead-ms 14',
        '--residual-window 15', '--auto-plot', f'--log-csv {out}',
    ])


def cmd_baseline(args):
    print(f'# {length_tag(args.length)} zero-IC baseline from rest, rep {args.rep}. '
          'Payload hanging still, trolley at x = 20-40 mm.\n')
    print(baseline_command(args.length, args.omega, args.rep))
    return 0


def run_order(length_m, reps=REPS):
    """One block per repetition; each block runs the six case/shaper pairs shuffled."""
    rng = random.Random(round(length_m * 1000))
    order = []
    for rep in range(1, reps + 1):
        block = [(case, shaper) for case in CASES for shaper in SHAPERS]
        rng.shuffle(block)
        order.extend((case, shaper, rep) for case, shaper in block)
    return order


def cmd_plan(args):
    length_m = args.length
    if args.omega is None:
        guess = math.sqrt(9.80665 / length_m)
        print(f'# {length_tag(length_m)}: measure omega first (guess {guess:.4f} rad/s).')
        print('# Launch with rope_length_m:=' f'{length_m:g}, payload hanging still, then:\n')
        print(swing_up_command(length_m, guess))
        print(f'\n# then: python3 {Path(__file__).name} omega <csv above>')
        return 0
    omega = args.omega
    vmax = vmax_for(omega) if args.vmax is None else args.vmax
    targets = ic_targets(length_m, omega)
    periods = omega * XF_MM / vmax / (2.0 * math.pi)
    print(f'# {length_tag(length_m)}  omega {omega:.4f} rad/s  vmax {vmax:.0f} mm/s'
          f'{" (fixed)" if args.vmax is not None else ""}  tp {XF_MM / vmax:.3f} s  '
          f'({periods:.2f} periods)')
    for case in CASES:
        x0, v0 = targets[case]
        print(f'#   {case:2s}: x0 {x0:6.1f} mm  v0 {v0:6.1f} mm/s  '
              f'swing amplitude {amplitude_deg(length_m, omega, x0, v0):.2f} deg')
    print('# Jog the trolley to x = 20-40 mm before every run (the move ends near 1140 mm).\n')
    plan_rows, commands = [], []
    runs = run_order(length_m, args.reps)
    for order, (case, shaper, rep) in enumerate(runs, start=1):
        print(f'# --- run {order:02d}/{len(runs)}: {case} {shaper} rep {rep}')
        text = run_command(length_m, omega, case, shaper, rep, order, args.vmax)
        print(text)
        print()
        commands.append(f'# --- run {order:02d}: {case} {shaper} rep {rep}\n{text}\n')
        plan_rows.append(dict(
            order=order, case=case, shaper=shaper, rep=rep,
            csv=f'runs/{length_tag(length_m)}_run{order:02d}_{case}_{shaper}_rep{rep:02d}.csv'))
    if args.write:
        folder = LOG_ROOT / length_tag(length_m) / set_dir(args.vmax)
        if args.vmax is not None:
            (folder / 'commands.txt').parent.mkdir(parents=True, exist_ok=True)
            (folder / 'commands.txt').write_text('\n'.join(commands))
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / 'plan.csv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=[
                'order', 'case', 'shaper', 'rep', 'x0_mm', 'v0_mm_s', 'length_m',
                'omega', 'vmax_mm_s', 'csv', 'status', 'notes'])
            writer.writeheader()
            for row in plan_rows:
                x0, v0 = targets[row['case']]
                writer.writerow(dict(row, x0_mm=round(x0, 1), v0_mm_s=round(v0, 1),
                                     length_m=length_m, omega=omega,
                                     vmax_mm_s=round(vmax), status='pending', notes=''))
        print(f'# wrote {folder / "plan.csv"}', file=sys.stderr)
    return 0


def robust_run_command(length_m, omega_rope, shaper, out, design_omega=OMEGA_NOM,
                       vmax=ROBUST_VMAX, xf=ROBUST_XF_MM, gate='box',
                       x0=ROBUST_X0_MM, v0=ROBUST_V0_MM_S, fit_zeta=PHASELOCK_FIT_ZETA,
                       zero_ic=False, amp_tol_mm=PHASELOCK_AMP_TOL_MM):
    """One set 2 run. shaper: 'nonrobust' (two-switch) or 'robust' (three-pulse).

    zero_ic=True (set 1 rerun): two-switch designed as if the payload were at rest (ZV),
    started by the same gate at the same target state.

    gate 'box': start on the first callback whose projected state is inside the
    +/-ROBUST_GATE_MM box (all runs up to 2026-12-04). gate 'phaselock': start at
    the exact fitted target-phase crossing once the swing amplitude is within
    PHASELOCK_AMP_TOL_MM, with the box tightened to PHASELOCK_GATE_MM as a check.
    """
    shaper_args = (['--nonzero-ic-three-pulse-professor'] if shaper == 'robust'
                   else ['--nonzero-ic-two-switch-professor'])
    gate_mm = PHASELOCK_GATE_MM if gate == 'phaselock' else ROBUST_GATE_MM
    margin_deg = PHASELOCK_EXCITE_MARGIN_DEG if gate == 'phaselock' else ROBUST_EXCITE_MARGIN_DEG
    lock_args = ([] if gate != 'phaselock' else [
        '--nonzero-ic-direct-phase-lock',
        f'--nonzero-ic-direct-amplitude-tolerance-mm {amp_tol_mm:.1f}',
        f'--nonzero-ic-direct-phase-lock-window-s {PHASELOCK_WINDOW_S:.2f}',
        f'--nonzero-ic-direct-fit-zeta {fit_zeta:.5f}'])
    return command(COMMON + [
        f'--target-distance-mm {xf:.0f}', f'--vmax-mm-s {vmax:.1f}',
        f'--nonzero-ic-max-command-speed-mm-s {vmax:.1f}',
        f'--robust-rope-length-m {length_m:g}',
        f'--nonzero-ic-omega-rad-s {design_omega:.4f}',
        *shaper_args, '--nonzero-ic-two-switch-delay-s 0',
        '--nonzero-ic-direct-state-start', '--no-nonzero-ic-start-at-peak',
        f'--nonzero-ic-direct-target-swing-mm {x0:.1f}',
        f'--nonzero-ic-direct-target-velocity-mm-s {v0:.1f}',
        f'--nonzero-ic-direct-swing-tolerance-mm {gate_mm:.1f}',
        f'--nonzero-ic-direct-velocity-tolerance-mm-s {omega_rope * gate_mm:.1f}',
        *lock_args,
        '--nonzero-ic-direct-state-min-wait-s 2', '--nonzero-ic-direct-state-timeout-s 90',
        '--nonzero-ic-direct-fit-window-s 1.5',
        '--nonzero-ic-design-zero-ic' if zero_ic else '--nonzero-ic-direct-use-target-state',
        '--controller-timed-profile', '--timed-profile-lead-s 0.15',
        '--timed-profile-actuation-lead-ms 14',
        *EXCITE, f'--excite-omega-rad-s {omega_rope:.4f}',
        f'--excite-target-angle-deg '
        f'{amplitude_deg(length_m, omega_rope, x0, v0) + margin_deg:.2f}',
        '--residual-window 15', '--auto-plot', f'--log-csv {out}',
    ])


def robust_run_order(length_m, reps=ROBUST_REPS):
    rng = random.Random(round(length_m * 1000) + 2)
    order = [(shaper, rep) for rep in range(1, reps + 1) for shaper in ROBUST_SHAPERS]
    rng.shuffle(order)
    return order


RUN_SH = r"""#!/usr/bin/env bash
# Run one set-2 run from commands.txt:  ./run.sh 1   (runs "# --- run 01")
#                                       ./run.sh check   (runs "# --- check run")
set -euo pipefail
cd "$(dirname "$0")"
if [ "$1" = check ]; then h="# --- check run"; else h="# --- run $(printf '%02d' "$1"):"; fi
cmd=$(awk -v h="$h" 'index($0,h)==1{f=1;next} f&&/^$/{exit} f' commands.txt)
[ -n "$cmd" ] || { echo "no '$h' in commands.txt"; exit 1; }
csv=$(grep -o '\-\-log-csv [^ ]*' <<<"$cmd" | cut -d' ' -f2)
[ ! -e "$csv" ] || { echo "$csv already exists; not overwriting"; exit 1; }
[ "${ROS_LOCALHOST_ONLY:-0}" = 1 ] || echo "warning: ROS_LOCALHOST_ONLY is not 1 in this terminal"
grep "^$h" commands.txt
eval "$cmd"
"""


def cmd_robust(args):
    length_m = args.length
    tag = length_tag(length_m)
    nominal = abs(length_m - 0.9) < 1e-6
    omega = OMEGA_NOM if (nominal and args.omega is None) else args.omega
    if omega is None:
        guess = math.sqrt(9.80665 / length_m)
        print(f'# {tag} set 2: measure this rope\'s omega first (guess {guess:.4f} rad/s).')
        print(f'# Launch with rope_length_m:={length_m:g}, payload hanging still, then:\n')
        print(swing_up_command(length_m, guess))
        print(f'\n# then: python3 {Path(__file__).name} omega <csv above>')
        print(f'# then: python3 {Path(__file__).name} robust --length {length_m:g} '
              '--omega <value> --write')
        return 0
    vmax, xf, reps, gate = args.vmax, args.xf, args.reps, args.gate
    variant = '' if (vmax == ROBUST_VMAX and xf == ROBUST_XF_MM) else f'_v{vmax:g}_xf{xf:g}'
    x0, v0 = ROBUST_X0_MM, ROBUST_V0_MM_S
    # free-swing damping of this rope (from the omega fit), used only by the phase-lock gate fit
    zeta = PHASELOCK_FIT_ZETA if args.zeta is None else args.zeta
    if args.ic_deg is not None:
        # Start state fixed in mm (same on every rope), defined on the nominal 0.9 m rope:
        # swing amplitude ic_deg, phase ic_phase_deg before the forward peak
        # (0 = at the peak, 90 = at the bottom moving forward, >90 = behind, moving forward).
        amp = 900.0 * math.sin(math.radians(args.ic_deg))
        x0 = round(amp * math.cos(math.radians(args.ic_phase_deg)), 1)
        v0 = round(amp * OMEGA_NOM * math.sin(math.radians(args.ic_phase_deg)), 1)
        variant += f'_ic{args.ic_deg:g}d_ph{args.ic_phase_deg:g}'
    if gate == 'phaselock':
        variant += '_phaselock'
    folder = LOG_ROOT / tag / f'MSSPNZIC{variant}'
    amp_deg = amplitude_deg(length_m, omega, x0, v0)
    print(f'# {tag} set 2 (robustness, XV only). Rope omega {omega:.4f} rad/s '
          f'(ratio to nominal {omega / OMEGA_NOM:.3f}); design omega {OMEGA_NOM:.4f}.')
    print(f'# Move {xf:.0f} mm at {vmax:.1f} mm/s; start state x0 '
          f'{x0:.1f} mm, v0 {v0:.1f} mm/s ({amp_deg:.2f} deg of swing; '
          f'swing-up to {amp_deg + (PHASELOCK_EXCITE_MARGIN_DEG if gate == "phaselock" else ROBUST_EXCITE_MARGIN_DEG):.2f} deg); '
          + (f'phase-locked gate, amplitude +/-{PHASELOCK_AMP_TOL_MM:.1f} mm, box check '
             f'+/-{PHASELOCK_GATE_MM:.1f} mm, +/-{omega * PHASELOCK_GATE_MM:.1f} mm/s.'
             if gate == 'phaselock' else
             f'gate +/-{ROBUST_GATE_MM:.1f} mm, +/-{omega * ROBUST_GATE_MM:.1f} mm/s.'))
    print(f'# Launch with rope_length_m:={length_m:g} controller_rt:=true encoder_rt:=true.')
    print(f'# Jog the trolley to x = 20-40 mm before every run (the move ends near {xf + 40:.0f} mm).\n')
    commands, rows = [], []
    if not nominal:
        out = folder / 'check' / f'MSSPNZIC_{tag}_check_nonrobust_matched.csv'
        text = robust_run_command(length_m, omega, 'nonrobust', out, design_omega=omega,
                                  vmax=vmax, xf=xf, gate=gate, x0=x0, v0=v0, fit_zeta=zeta)
        print('# --- check run: non-robust designed with this rope\'s omega. Expect '
              'almost no residual swing; if not, stop and look before the 10 runs.')
        print(text + '\n')
        commands.append(f'# --- check run (matched omega)\n{text}\n')
    for order, (shaper, rep) in enumerate(robust_run_order(length_m, reps), start=1):
        name = f'MSSPNZIC{variant}_{tag}_run{order:02d}_{shaper}_rep{rep:02d}.csv'
        text = robust_run_command(length_m, omega, shaper, folder / 'runs' / name, vmax=vmax, xf=xf,
                                  gate=gate, x0=x0, v0=v0, fit_zeta=zeta)
        print(f'# --- run {order:02d}/{2 * reps}: {shaper} rep {rep}')
        print(text + '\n')
        commands.append(f'# --- run {order:02d}: {shaper} rep {rep}\n{text}\n')
        rows.append(dict(order=order, shaper=shaper, rep=rep, x0_mm=x0,
                         v0_mm_s=v0, length_m=length_m, omega_rope=omega,
                         omega_design=OMEGA_NOM, gate_fit_zeta=zeta, vmax_mm_s=vmax, xf_mm=xf,
                         csv=f'runs/{name}', status='pending', notes=''))
    if args.write:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / 'commands.txt').write_text('\n'.join(commands))
        with (folder / 'plan.csv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        run_sh = folder / 'run.sh'
        if not run_sh.exists():
            run_sh.write_text(RUN_SH)
            run_sh.chmod(0o755)
        print(f'# wrote {folder / "plan.csv"}, commands.txt and run.sh', file=sys.stderr)
    return 0


# Set 1 rerun (user, 2026-12-07): zero-IC vs IC-aware at 0.9 m with the phase-locked gate, so the
# paper can describe one start mechanism for both sets. Same move as set 2 (the 1100 mm set-1 move
# no longer fits the 1090 mm workspace guard). Phase before the forward peak: 0 = X (peak),
# 90 = V (bottom, moving forward), 45 = XV, -90 = Vneg (bottom, moving back).
SET1_CASES = (('X', 0.0), ('V', 90.0), ('XV', 45.0))
SET1_EXTRA_CASES = (('Vneg', -90.0),)
SET1_SHAPERS = ('zeroic', 'icaware')
# At 8 deg the free swing loses ~2.9 mm between forward peaks (sigma ~0.012 1/s at 125 mm), more
# than the +/-1 mm band set 2 uses at 2.7 deg (~1 mm per period), so the target crossing can skip
# the band (first attempt 2026-12-07 timed out: peaks 127.2 then 124.5 mm, fitted A ~1 mm lower).
# +/-1.5 mm was still missed (run 03, 45 deg): the player's fitted amplitude steps by up to ~3 mm
# within one period, so it sat in the band only ~1.3 s (< one 1.91 s period) and the crossing never
# fell inside. +/-2.5 mm (2.0 % of the 125 mm swing; set 2's 1 mm is 2.4 % of 42 mm) keeps it in band
# for more than a period. Offline replay of the gate: fires on every phase, mean error +1 mm.
SET1_AMP_TOL_MM = 2.5


def cmd_set1(args):
    length_m, omega = 0.9, OMEGA_NOM
    amp = 1000.0 * length_m * math.sin(math.radians(args.ic_deg))
    cases = SET1_CASES + (SET1_EXTRA_CASES if args.vneg else ())
    rng = random.Random(901)
    order = [(c, ph, sh, rep) for rep in range(1, args.reps + 1)
             for (c, ph) in cases for sh in SET1_SHAPERS]
    core = [o for o in order if o[0] != 'Vneg']
    rng.shuffle(core)
    order = core + [o for o in order if o[0] == 'Vneg']   # optional runs last
    folder = LOG_ROOT / length_tag(length_m) / 'set1_phaselock'
    print(f'# L090 set 1 rerun: zero-IC vs IC-aware, {args.ic_deg:g} deg swing, move {args.xf:.0f} mm '
          f'at {args.vmax:.1f} mm/s, phase-locked gate (as set 2).')
    print('# Launch with rope_length_m:=0.9 controller_rt:=true encoder_rt:=true; '
          'trolley at x = 20-40 mm before every run.\n')
    commands, rows = [], []
    for n, (case, ph, shaper, rep) in enumerate(order, start=1):
        x0 = round(amp * math.cos(math.radians(ph)), 1)
        v0 = round(amp * omega * math.sin(math.radians(ph)), 1)
        name = f'L090_set1pl_run{n:02d}_{case}_{shaper}_rep{rep:02d}.csv'
        text = robust_run_command(length_m, omega, 'nonrobust', folder / 'runs' / name,
                                  vmax=args.vmax, xf=args.xf, gate='phaselock', x0=x0, v0=v0,
                                  zero_ic=(shaper == 'zeroic'), amp_tol_mm=SET1_AMP_TOL_MM)
        head = f'# --- run {n:02d}: {case} {shaper} rep {rep} (x0 {x0:.1f} mm, v0 {v0:.1f} mm/s)'
        print(head); print(text + '\n')
        commands.append(f'{head}\n{text}\n')
        rows.append(dict(order=n, case=case, phase_deg=ph, shaper=shaper, rep=rep, x0_mm=x0,
                         v0_mm_s=v0, length_m=length_m, omega=omega, vmax_mm_s=args.vmax,
                         xf_mm=args.xf, csv=f'runs/{name}', status='pending',
                         notes='optional (-v0)' if case == 'Vneg' else ''))
    if args.write:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / 'commands.txt').write_text('\n'.join(commands))
        with (folder / 'plan.csv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        run_sh = folder / 'run.sh'
        if not run_sh.exists():
            run_sh.write_text(RUN_SH)
            run_sh.chmod(0o755)
        print(f'# wrote {folder}/plan.csv, commands.txt and run.sh', file=sys.stderr)
    return 0


def _free_swing(csv_path, skip_s):
    """Payload angle after the last nonzero command, one row per payload sample."""
    with open(csv_path, newline='') as handle:
        rows = list(csv.DictReader(handle))

    def num(row, key):
        try:
            return float(row[key])
        except (KeyError, TypeError, ValueError):
            return math.nan

    moving = [i for i, r in enumerate(rows)
              if abs(num(r, 'cmd_vx_mm_s')) > 1e-6 or abs(num(r, 'cmd_vy_mm_s')) > 1e-6]
    start = (moving[-1] + 1) if moving else 0
    t, y, seen = [], [], set()
    for r in rows[start:]:
        ts, ang = num(r, 'payload_sample_time_s'), num(r, 'swing_pitch_deg')
        if math.isfinite(ts) and math.isfinite(ang) and ts not in seen:
            seen.add(ts)
            t.append(ts)
            y.append(ang)
    t, y = np.asarray(t), np.asarray(y)
    keep = t >= t[0] + skip_s
    return t[keep] - t[keep][0], y[keep]


def fit_omega(t, y, lo=2.2, hi=5.0):
    """Damped-sinusoid least squares: grid over omega, linear in the other terms."""
    def score(omega, sigma):
        env = np.exp(-sigma * t)
        design = np.column_stack([np.ones_like(t), env * np.cos(omega * t),
                                  env * np.sin(omega * t)])
        coef, *_ = np.linalg.lstsq(design, y, rcond=None)
        return float(np.sqrt(np.mean((design @ coef - y) ** 2))), coef

    omegas = np.linspace(lo, hi, 2801)
    best = min(omegas, key=lambda w: score(w, 0.0)[0])
    sigmas = np.linspace(0.0, 0.05, 51)
    fine = np.linspace(best - 0.01, best + 0.01, 401)
    _, omega, sigma = min((score(w, s)[0], w, s) for s in sigmas[::5] for w in fine[::4])
    fine = np.linspace(omega - 0.0005, omega + 0.0005, 201)
    rmse, omega, sigma = min((score(w, s)[0], w, s) for s in sigmas for w in fine)
    coef = score(omega, sigma)[1]
    return omega, sigma, rmse, float(np.hypot(coef[1], coef[2]))


def cmd_omega(args):
    t, y = _free_swing(args.csv, args.skip_s)
    if len(t) < 200:
        print(f'only {len(t)} free-swing samples in {args.csv}', file=sys.stderr)
        return 1
    omega, sigma, rmse, amp = fit_omega(t, y)
    zeta = sigma / omega
    print(f'free swing: {t[-1]:.1f} s, {len(t)} samples, amplitude {amp:.2f} deg at start')
    print(f'omega_d = {omega:.4f} rad/s, zeta = {zeta:.5f}, fit RMSE {rmse:.4f} deg')
    print(f'small-angle model length g/omega^2 = {9.80665 / omega**2:.4f} m')
    print(f'\nnext: python3 {Path(__file__).name} plan --length <L> --omega {omega:.4f} --write')
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('plan', help='print the commands for one rope length')
    p.add_argument('--length', type=float, required=True, help='rope length in m')
    p.add_argument('--omega', type=float, help='measured omega (rad/s); omit to get '
                                               'the swing-up-only command')
    p.add_argument('--write', action='store_true', help='also write plan.csv')
    p.add_argument('--reps', type=int, default=REPS, help=f'repetitions (default {REPS})')
    p.add_argument('--vmax', type=float, help='fixed vmax in mm/s for every length (default: '
                   'scaled so the main pulse lasts 1.45 periods); runs go to L<cm>/fixedv<vmax>/')
    p.set_defaults(func=cmd_plan)
    p = sub.add_parser('baseline', help='zero-IC move from rest (checks omega and timing)')
    p.add_argument('--length', type=float, required=True)
    p.add_argument('--omega', type=float, required=True)
    p.add_argument('--rep', type=int, default=1)
    p.set_defaults(func=cmd_baseline)
    p = sub.add_parser('robust', help='set 2: XV non-robust vs robust three-pulse, '
                       'designed at the nominal 0.9 m omega')
    p.add_argument('--length', type=float, required=True, help='rope length in m')
    p.add_argument('--omega', type=float, help="this rope's measured omega (rad/s); "
                   'not needed at 0.9 m; omit elsewhere to get the swing-test command')
    p.add_argument('--vmax', type=float, default=ROBUST_VMAX, help='move speed (mm/s); a value other '
                   'than the campaign default writes to MSSPNZIC_v<vmax>_xf<xf>/')
    p.add_argument('--xf', type=float, default=ROBUST_XF_MM, help='move length (mm)')
    p.add_argument('--reps', type=int, default=ROBUST_REPS, help='runs per shaper')
    p.add_argument('--gate', choices=['box', 'phaselock'], default='box',
                   help="start gate; 'phaselock' writes to MSSPNZIC..._phaselock/")
    p.add_argument('--zeta', type=float, default=None,
                   help="this rope's free-swing zeta from the omega fit, for the phase-lock gate fit "
                   f'only (shapers stay zeta = 0); default {PHASELOCK_FIT_ZETA} (0.9 m)')
    p.add_argument('--ic-deg', type=float, default=None,
                   help='start-state swing amplitude (deg on the 0.9 m rope); default is the '
                   f'campaign XV state x0 {ROBUST_X0_MM:g} mm, v0 {ROBUST_V0_MM_S:g} mm/s. '
                   'Writes to MSSPNZIC..._ic<deg>d_ph<phase>/')
    p.add_argument('--ic-phase-deg', type=float, default=45.0,
                   help='start-state phase before the forward peak (deg): 0 = peak, 90 = bottom, '
                   '>90 = payload behind the trolley moving forward')
    p.add_argument('--write', action='store_true', help='write MSSPNZIC/plan.csv and commands.txt')
    p.set_defaults(func=cmd_robust)
    p = sub.add_parser('set1', help='set 1 rerun at 0.9 m: zero-IC vs IC-aware, phase-locked gate')
    p.add_argument('--ic-deg', type=float, default=IC_DEG, help='swing amplitude (deg)')
    p.add_argument('--vmax', type=float, default=ROBUST_VMAX)
    p.add_argument('--xf', type=float, default=ROBUST_XF_MM)
    p.add_argument('--reps', type=int, default=1)
    p.add_argument('--vneg', action='store_true', help='add the -v0 case (2 runs, at the end)')
    p.add_argument('--write', action='store_true')
    p.set_defaults(func=cmd_set1)
    p = sub.add_parser('omega', help='fit omega from a swing-up-only CSV')
    p.add_argument('csv')
    p.add_argument('--skip-s', type=float, default=1.0,
                   help='seconds skipped after the last command (default 1)')
    p.set_defaults(func=cmd_omega)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == '__main__':
    sys.exit(main())
