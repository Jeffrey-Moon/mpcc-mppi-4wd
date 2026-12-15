#!/usr/bin/env bash
# PER car stage: archive the placeholder-car results, retune every controller on the PER car (CMA-ES warm-started
# from the placeholder-car optimum), rerun E1 and E2, then validate on PER's real tracks.
#   nohup bash run_per.sh >/dev/null 2>&1 &        progress: tail -f results/per.log
# Safe to rerun: archives once; tuning resumes from results/tuning/<ctrl>.pkl.
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python
mkdir -p results
exec > >(tee -a results/per.log) 2>&1
echo "=== PER car start $(date)"
if [ ! -d results/placeholder_car ]; then
  mkdir -p results/placeholder_car
  for d in tuning e1 e2 tuning_week6 e1_week6 tuning_week7_mppi_st_rejected diagnose; do
    [ -d results/$d ] && mv results/$d results/placeholder_car/
  done
  mkdir -p results/tuning
fi
filter() { grep --line-buffered -v -e "SQP_RTI" -e "QP iteration" -e "^$" -e "NVIDIA"; }
for c in accel_pi baseline tvlqr mppi_st mpcc mppi_dt; do
  echo "=== tuning $c $(date)"
  $PY tuning.py --ctrl "$c" 2>&1 | filter || [ "${PIPESTATUS[0]}" -eq 0 ]
done
echo "=== validate $(date)"
$PY experiments/validate.py 2>&1 | filter || [ "${PIPESTATUS[0]}" -eq 0 ]
echo "=== E1 $(date)"
$PY experiments/e1.py 2>&1 | filter || [ "${PIPESTATUS[0]}" -eq 0 ]
echo "=== E2 $(date)"
$PY experiments/e2.py 2>&1 | filter || [ "${PIPESTATUS[0]}" -eq 0 ]
echo "=== PER car done $(date)"
