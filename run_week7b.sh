#!/usr/bin/env bash
# Week 7b: the week-7 MPPI-st retune landed worse than week 6 (1.653 vs 1.259 on the tuning tracks), so MPPI-st
# keeps its week-6 parameters (tail = 0). Rerun only MPPI-st in E1 and E2; other rows are kept.
#   nohup bash run_week7b.sh >/dev/null 2>&1 &      progress: tail -f results/week7.log
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python
exec > >(tee -a results/week7.log) 2>&1
filter() { grep --line-buffered -v -e "SQP_RTI" -e "QP iteration" -e "^$" -e "NVIDIA"; }
echo "=== week 7b start $(date)"
$PY experiments/e1.py --only mppi_st 2>&1 | filter || [ "${PIPESTATUS[0]}" -eq 0 ]
echo "=== E2 mppi_st $(date)"
$PY experiments/e2.py --only mppi_st 2>&1 | filter || [ "${PIPESTATUS[0]}" -eq 0 ]
echo "=== week 7b done $(date)"
