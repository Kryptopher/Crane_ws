#!/bin/bash
# NZIC non-robust (two-switch, IC-aware)
# Method comparison set: 1000 mm X move at vmax 375 mm/s for every method, 0.9 m rope.
# Paper set-2 nominal command (MSSPNZIC_phaselock): swing-up to 6.2 deg, phase-locked start at 66.5 mm / 218.8 mm/s (6 deg at 45 deg phase); only the shaper flag and log path differ.
# Usage: ./run_nzic_nonrobust.sh TAG   (run by the dashboard Runs tab, or by hand in a `crane` shell)
set -e
TAG=${1:?give a tag, e.g. rep01}
DIR=$HOME/crane_ws/log/pc_compare/L090/methods_x1000_v375/runs
mkdir -p "$DIR"
OUT=$DIR/nzic_nonrobust_${TAG}.csv
[ -e "$OUT" ] && { echo "exists: $OUT"; exit 1; }
ros2 run gantry_control adaptive_paper_tdf_player.py \
  --profile nonzero-ic \
  --axis x \
  --max-travel-mm 1150 \
  --workspace-min-mm 0 \
  --workspace-max-mm 1090 \
  --workspace-margin-mm 5 \
  --stream-rate-hz 100 \
  --gantry-fresh-timeout 0.25 \
  --require-encoder-health \
  --nonzero-ic-max-payload-queue-delay-ms 15 \
  --no-nonzero-ic-adaptive-frequency \
  --preflight strict \
  --target-distance-mm 1000 \
  --vmax-mm-s 375.0 \
  --nonzero-ic-max-command-speed-mm-s 375.0 \
  --robust-rope-length-m 0.9 \
  --nonzero-ic-omega-rad-s 3.2895 \
  --nonzero-ic-two-switch-professor \
  --nonzero-ic-two-switch-delay-s 0 \
  --nonzero-ic-direct-state-start \
  --no-nonzero-ic-start-at-peak \
  --nonzero-ic-direct-target-swing-mm 66.5 \
  --nonzero-ic-direct-target-velocity-mm-s 218.8 \
  --nonzero-ic-direct-swing-tolerance-mm 1.5 \
  --nonzero-ic-direct-velocity-tolerance-mm-s 4.9 \
  --nonzero-ic-direct-phase-lock \
  --nonzero-ic-direct-amplitude-tolerance-mm 1.0 \
  --nonzero-ic-direct-phase-lock-window-s 0.03 \
  --nonzero-ic-direct-fit-zeta 0.00336 \
  --nonzero-ic-direct-state-min-wait-s 2 \
  --nonzero-ic-direct-state-timeout-s 90 \
  --nonzero-ic-direct-fit-window-s 1.5 \
  --nonzero-ic-direct-use-target-state \
  --controller-timed-profile \
  --timed-profile-lead-s 0.15 \
  --timed-profile-actuation-lead-ms 14 \
  --excite \
  --excite-angle-tolerance-deg 0.15 \
  --excite-angle-band-deg 0.5 \
  --excite-speed-mm-s 20 \
  --excite-initial-excursion-mm 3 \
  --excite-excursion-step-mm 0.5 \
  --excite-travel-budget-mm 40 \
  --excite-position-kp-s 1.5 \
  --excite-return-speed-mm-s 8 \
  --excite-return-tolerance-mm 0.5 \
  --excite-slew-mm-s2 100 \
  --excite-timeout-s 120 \
  --excite-settle-cycles 1 \
  --excite-standclear-s 5 \
  --excite-abort-angle-deg 15 \
  --excite-omega-rad-s 3.2895 \
  --excite-target-angle-deg 6.20 \
  --residual-window 15 \
  --auto-plot \
  --log-csv "$OUT"
