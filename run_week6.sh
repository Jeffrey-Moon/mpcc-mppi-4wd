#!/usr/bin/env bash
# Week 6: CMA-ES tuning (150 candidates x 5 tuning tracks per controller), then E1 on the 20 test tracks.
# Launch outside Claude so it can't be reaped:   nohup bash run_week6.sh >/dev/null 2>&1 &
# Progress:                                      tail -f results/week6.log
# Safe to rerun after a crash or Ctrl-C: tuning resumes from results/tuning/<ctrl>.pkl.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p results
PY=.venv/bin/python
exec > >(tee -a results/week6.log) 2>&1
echo "=== week 6 start $(date)"
for c in accel_pi baseline tvlqr mppi_st mpcc mppi_dt; do   # cheapest first
  echo "=== tuning $c $(date)"
  $PY tuning.py --ctrl "$c" 2>&1 | grep --line-buffered -v -e "SQP_RTI" -e "QP iteration" -e "^$" -e "NVIDIA" \
    || [ "${PIPESTATUS[0]}" -eq 0 ]   # the exit status is python's, not grep's
done
echo "=== E1 $(date)"
$PY experiments/e1.py 2>&1 | grep --line-buffered -v -e "SQP_RTI" -e "QP iteration" -e "^$" -e "NVIDIA" \
  || [ "${PIPESTATUS[0]}" -eq 0 ]
echo "=== week 6 done $(date)"
