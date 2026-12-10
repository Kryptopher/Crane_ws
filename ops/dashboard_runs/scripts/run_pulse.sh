#!/bin/bash
# Unshaped pulse
# Method comparison set: 1000 mm X move at vmax 375 mm/s for every method, 0.9 m rope.
# Unshaped velocity pulse: step to vmax, hold, step to 0 (paper --profile pulse). Starts from rest.
# Usage: ./run_pulse.sh TAG   (run by the dashboard Runs tab, or by hand in a `crane` shell)
set -e
TAG=${1:?give a tag, e.g. rep01}
DIR=$HOME/crane_ws/log/pc_compare/L090/methods_x1000_v375/runs
mkdir -p "$DIR"
OUT=$DIR/pulse_${TAG}.csv
[ -e "$OUT" ] && { echo "exists: $OUT"; exit 1; }
ros2 run gantry_control adaptive_paper_tdf_player.py --axis x --profile pulse \
  --payload-topic /payload/pose_e_rel --target-distance-mm 1000 --vmax-mm-s 375 \
  --residual-window 15 --max-travel-mm 1050 --stream-rate-hz 100 --print-period 0.25 \
  --auto-plot --log-csv "$OUT"
