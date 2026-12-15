# E1: Trackdrive (10 laps) on 20 test tracks

| controller | finished | median gap | IQR | mean cones | solve p99 (serial) |
|---|---|---|---|---|---|
| baseline | 18/20 | 26.9% | 24.8-28.1% | 1.2 | - |
| mpcc | 16/20 | 36.1% | 34.1-36.7% | 1.4 | 11.1 ms |
| mppi_st | 20/20 | 26.9% | 25.1-29.4% | 2.1 | 18.1 ms |
| mppi_dt | 20/20 | 27.2% | 24.4-31.5% | 4.5 | 23.4 ms |
| tvlqr | 20/20 | 3.1% | 2.3-4.7% | 1.4 | - |

## H1: MPCC vs MPPI, paired over tracks both finish (Wilcoxon signed-rank on gap)
- mpcc vs mppi_st: 16 tracks, median difference +8.0 points (MPPI faster), p = 0.00516
- mpcc vs mppi_dt: 16 tracks, median difference +8.3 points (MPPI faster), p = 3.05e-05

## Acceleration (75 m)
| controller | time | peak slip |
|---|---|---|
| value_iteration | 3.584 s | 4.98 |
| full_torque_pi | 3.608 s | 5.68 |

VI model's own prediction: 3.484 s
