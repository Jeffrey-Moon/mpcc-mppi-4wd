# E1: Trackdrive (10 laps) on 20 test tracks

| controller | finished | median gap | IQR | mean cones | solve p99 (serial) |
|---|---|---|---|---|---|
| baseline | 18/20 | 26.9% | 24.8-28.1% | 1.2 | - |
| mpcc | 17/20 | 35.8% | 32.9-38.8% | 1.1 | 10.9 ms |
| mppi_st | 20/20 | 26.9% | 25.1-29.4% | 2.1 | 13.3 ms |
| mppi_dt | 20/20 | 28.2% | 25.9-34.5% | 3.1 | 30.3 ms |
| tvlqr | 20/20 | 3.1% | 2.3-4.7% | 1.4 | - |

## H1: MPCC vs MPPI, paired over tracks both finish (Wilcoxon signed-rank on gap)
- mpcc vs mppi_st: 17 tracks, median difference +8.9 points (MPPI faster), p = 0.00316
- mpcc vs mppi_dt: 17 tracks, median difference +7.6 points (MPPI faster), p = 3.05e-05

## Acceleration (75 m)
| controller | time | peak slip |
|---|---|---|
| value_iteration | 3.629 s | 5.68 |
| full_torque_pi | 3.608 s | 5.68 |

VI model's own prediction: 3.524 s
