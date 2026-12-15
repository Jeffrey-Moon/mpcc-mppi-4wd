# E1: Trackdrive (10 laps) on 20 test tracks

| controller | finished | median gap | IQR | mean cones | solve p99 (serial) |
|---|---|---|---|---|---|
| baseline | 18/20 | 18.2% | 16.8-19.5% | 1.4 | - |
| mpcc | 19/20 | 32.4% | 30.1-34.2% | 1.1 | 11.1 ms |
| mppi_st | 20/20 | 19.3% | 18.9-20.3% | 0.7 | 13.2 ms |
| mppi_dt | 20/20 | 30.2% | 27.8-34.6% | 3.4 | 23.0 ms |
| tvlqr | 20/20 | 2.0% | 1.8-2.4% | 0.2 | - |

## H1: MPCC vs MPPI, paired over tracks both finish (Wilcoxon signed-rank on gap)
- mpcc vs mppi_st: 19 tracks, median difference +11.9 points (MPPI faster), p = 3.81e-06
- mpcc vs mppi_dt: 19 tracks, median difference +0.7 points (MPPI faster), p = 0.541

## Acceleration (75 m)
| controller | time | peak slip |
|---|---|---|
| value_iteration | 3.984 s | 2.43 |
| full_torque_pi | 4.071 s | 11.77 |

VI model's own prediction: 3.840 s
