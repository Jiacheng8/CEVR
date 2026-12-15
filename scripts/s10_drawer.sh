#!/usr/bin/env bash
# scene10 experiment for one drawer model: same 100 captions (--per-class 10), three harnesses, same finishing,
# then the 9-metric evaluation.
#
#   scripts/s10_drawer.sh run  <model> <budget_c2d> <budget_plain> <budget_ours>   # SPENDS API MONEY (USD caps)
#   scripts/s10_drawer.sh eval <model>                                             # offline, no API calls
#
# DEVICE=cuda:N overrides the evaluation GPU (default cuda:0); PYTHON overrides the interpreter.
# model: astra-6.2 | sol-6.2 | opus-5.5 | fable-5.2 (registry keys in harness/config.yaml).
# `run` resumes: jobs whose log is complete are skipped. Harnesses run one after another (Blender renders on renderers.paintover.gpu;
# under heavy host load renders time out, so pause and resume rather than running drawers in parallel; C2I_MAX_LOAD=<n>
# holds new images while the 1-minute load average is above n).
set -euo pipefail
PY=${PYTHON:-python}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
MODE=${1:?run|eval}; MODEL=${2:?model key}

case "$MODE" in
run)
  B_C2D=${3:?budget for canvas2d}; B_PLAIN=${4:?budget for blender_plain}; B_OURS=${5:?budget for ours}
  cd "$ROOT/harness"
  for pair in "canvas2d:$B_C2D" "blender_plain:$B_PLAIN" "paintover_judge_tools:$B_OURS"; do
    H=${pair%%:*}; B=${pair##*:}
    mkdir -p outputs/report
    $PY run.py --config config.yaml --harness "$H" --model "$MODEL" --per-class 10 --tag scene10 \
      --budget-usd "$B" 2>&1 | tee -a "outputs/report/run_scene10_${MODEL}_${H}.log"
  done
  ;;
eval)
  cd "$ROOT"
  # 1. s10_{canvas2d,plain,ours}_fin/<model>/ (+ _raw for the baselines), same camera_jpeg finishing for all;
  #    s10_real_src/<model>/ = the source photographs of the same captions (needs IMAGENET_ROOT)
  mkdir -p harness/outputs/report
  $PY scripts/build_s10.py --model "$MODEL" --real
  # 2. CMMD / KD / KID with CIs in the standard evaluation report (harness/outputs/report/eval_scene10/)
  $PY evaluation/evaluate.py --config evaluation/config.yaml \
    --harness s10_canvas2d_fin s10_plain_fin s10_ours_fin --model "$MODEL" --turns final --no-plot --device "${DEVICE:-cuda:0}" \
    2>&1 | tee -a "harness/outputs/report/eval_scene10_${MODEL}.log"
  # 3. all distribution metrics + paired bootstrap; rebuilds main_table.{md,csv} and main_table_rows.tex
  $PY scripts/metric_battery.py --model "$MODEL" --device "${DEVICE:-cuda:0}" \
    2>&1 | tee -a "harness/outputs/report/metric_battery_${MODEL}.log"
  ;;
*) echo "usage: $0 run <model> <b_c2d> <b_plain> <b_ours> | eval <model>" >&2; exit 2 ;;
esac
