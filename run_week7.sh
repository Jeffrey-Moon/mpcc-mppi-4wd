#!/usr/bin/env bash
# Week 7: retune the controllers whose tuning space grew (MPCC: SQP iterations + damping; both MPPIs: end-speed
# value), rerun E1, then E2 + E3. Baseline, TV-LQR and launch PI keep their week-6 tuning.
# Launch outside Claude:   nohup bash run_week7.sh >/dev/null 2>&1 &
# Progress:                tail -f results/week7.log
# Safe to rerun: week-6 results are archived once; tuning resumes from results/tuning/<ctrl>.pkl.
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python
exec > >(tee -a results/week7.log) 2>&1
echo "=== week 7 start $(date)"
if [ ! -d results/tuning_week6 ]; then        # archive week 6 once
  cp -r results/tuning results/tuning_week6
  cp -r results/e1 results/e1_week6
  for c in mpcc mppi_st mppi_dt; do rm -f results/tuning/$c.{pkl,csv,json}; done
fi
filter() { grep --line-buffered -v -e "SQP_RTI" -e "QP iteration" -e "^$" -e "NVIDIA"; }
for c in mppi_st mpcc mppi_dt; do
  echo "=== tuning $c $(date)"
  $PY tuning.py --ctrl "$c" 2>&1 | filter || [ "${PIPESTATUS[0]}" -eq 0 ]
done
echo "=== E1 $(date)"
$PY experiments/e1.py 2>&1 | filter || [ "${PIPESTATUS[0]}" -eq 0 ]
echo "=== E2 $(date)"
$PY experiments/e2.py 2>&1 | filter || [ "${PIPESTATUS[0]}" -eq 0 ]
echo "=== week 7 done $(date)"
