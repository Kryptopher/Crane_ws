#!/bin/bash
# Adaptive IS2 (online ID)
# Method comparison set: 1000 mm X move at vmax 375 mm/s for every method, 0.9 m rope.
# Paper adaptive run (--profile colleague-paper-closed, A0 0.2, tau 3.7 s, zero-zeta ID). The paper ran it at 150 mm/s; untested at 375. Starts from rest.
# Usage: ./run_adaptive.sh TAG   (run by the dashboard Runs tab, or by hand in a `crane` shell)
set -e
TAG=${1:?give a tag, e.g. rep01}
DIR=$HOME/crane_ws/log/pc_compare/L090/methods_x1000_v375/runs
mkdir -p "$DIR"
OUT=$DIR/adaptive_${TAG}.csv
[ -e "$OUT" ] && { echo "exists: $OUT"; exit 1; }
ros2 run gantry_control adaptive_paper_tdf_player.py --axis x --profile colleague-paper-closed \
  --payload-topic /payload/pose_e_rel --target-distance-mm 1000 --vmax-mm-s 375 \
  --residual-window 15 --max-travel-mm 1050 --stream-rate-hz 100 --print-period 0.25 \
  --a0 0.2 --id-lock-mode best-cond --min-id-duration 0.45 --id-period 4.2 --id-method zero-zeta-ls \
  --eq21-input-model ideal_k --final-id-source zero_zeta --id-lowpass-hz 0 \
  --integral-id-window-s 1.6 --paper2-window-s 1.6 --paper2-history-s 2.5 --paper2-after-s 0.8 \
  --paper2-min-samples 40 --paper2-min-p2p-mm 8 --paper2-min-peak-mm 3 --paper2-min-peak-dt 0.2 \
  --paper2-min-extrema 3 --paper2-smooth-radius 2 --zero-zeta-window-s 0 --zero-zeta-history-s 4.2 \
  --zero-zeta-after-s 0.8 --zero-zeta-update-period-s 0.1 --zero-zeta-min-samples 80 \
  --zero-zeta-t-min 0.45 --zero-zeta-t-max 1.45 --zero-zeta-grid-count 240 --zero-zeta-min-p2p-mm 4 \
  --zero-zeta-min-amp-mm 1 --zero-zeta-max-norm-rmse 1.5 --is2-selection-window-s 0.5 \
  --is2-selection-mode latest --is2-stable-window-s 0.5 --is2-stable-step-s 0.05 \
  --is2-stable-after-s 1 --is2-stable-min-count 12 --is2-stable-slope-weight 1 \
  --is2-stable-max-range-s 0.45 --is2-id-t-min 0 --is2-id-t-max 0 --is2-schedule-margin-s 0.5 \
  --fixed-id-t-sec 0 --fixed-id-rope-length-m 0 --fixed-id-zeta 0 --switch-margin 0.05 \
  --estimate-deadline 3.6 --no-fallback --zv-t-min 0.2 --zv-t-max 1.45 --id-zeta-min -0.25 \
  --zeta-max 0 --accept-valid-count 1 --stability-count 1 --tau 3.7 \
  --auto-plot --log-csv "$OUT"
