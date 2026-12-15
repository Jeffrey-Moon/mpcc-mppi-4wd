# Validation on PER's real tracks (PER car)

## Model check: optimum vs SuboptimumG (same car, same track)
| track | our optimum, flying | SuboptimumG lapsim | difference |
|---|---|---|---|
| per_endurance | 46.57 s | 59.21 s | -21.4% |
| per_skidpad | 4.90 s | 5.06 s | -3.1% |
| per_skidpad_cw | 4.90 s | 5.06 s | -3.1% |

Endurance: SuboptimumG with the 22.7 m/s endurance speed limit 62.48 s; real driver 65.00 s (Endurence-20thJun12-30-50.csv).

## per_endurance: last (flying) lap
| controller | finished | median last lap | vs optimum | vs SuboptimumG | vs real driver | mean cones | mean off-course |
|---|---|---|---|---|---|---|---|
| baseline | 1/1 | 62.85 s | +35.0% | +6.1% | -3.3% | 3.0 | 0.0 |
| mpcc | 1/1 | 71.55 s | +53.7% | +20.8% | +10.1% | 0.0 | 0.0 |
| mppi_st | 0/3 | nan s | +nan% | +nan% | +nan% | 8.0 | 1.3 |
| mppi_dt | 3/3 | 64.07 s | +37.6% | +8.2% | -1.4% | 2.0 | 0.0 |
| tvlqr | 1/1 | 49.30 s | +5.9% | -16.7% | -24.2% | 4.0 | 0.0 |

## per_skidpad: last (flying) lap
| controller | finished | median last lap | vs optimum | vs SuboptimumG | vs real driver | mean cones | mean off-course |
|---|---|---|---|---|---|---|---|
| baseline | 1/1 | 5.54 s | +13.0% | +9.5% | - | 12.0 | 0.0 |
| mpcc | 1/1 | 5.22 s | +6.5% | +3.1% | - | 0.0 | 0.0 |
| mppi_st | 3/3 | 5.94 s | +21.2% | +17.4% | - | 0.0 | 0.0 |
| mppi_dt | 3/3 | 5.85 s | +19.3% | +15.6% | - | 0.0 | 0.0 |
| tvlqr | 1/1 | 5.01 s | +2.2% | -1.0% | - | 0.0 | 0.0 |

## per_skidpad_cw: last (flying) lap
| controller | finished | median last lap | vs optimum | vs SuboptimumG | vs real driver | mean cones | mean off-course |
|---|---|---|---|---|---|---|---|
| baseline | 1/1 | 5.54 s | +13.0% | +9.5% | - | 12.0 | 0.0 |
| mpcc | 1/1 | 5.18 s | +5.7% | +2.4% | - | 0.0 | 0.0 |
| mppi_st | 3/3 | 5.99 s | +22.2% | +18.4% | - | 0.0 | 0.0 |
| mppi_dt | 3/3 | 5.89 s | +20.2% | +16.4% | - | 0.0 | 0.0 |
| tvlqr | 1/1 | 5.01 s | +2.2% | -1.0% | - | 0.0 | 0.0 |

## Skidpad, FSAE scoring (mean of left and right flying circle)
| controller | left | right | mean | vs optimum | vs SuboptimumG | vs FSAE best |
|---|---|---|---|---|---|---|
| baseline | 5.54 s | 5.54 s | 5.54 s | +13.0% | +9.5% | +15.9% |
| mpcc | 5.22 s | 5.18 s | 5.20 s | +6.1% | +2.7% | +8.7% |
| mppi_st | 5.94 s | 5.99 s | 5.96 s | +21.7% | +17.9% | +24.7% |
| mppi_dt | 5.85 s | 5.89 s | 5.87 s | +19.8% | +16.0% | +22.8% |
| tvlqr | 5.01 s | 5.01 s | 5.01 s | +2.2% | -1.0% | +4.8% |

Optimum 4.90 s, SuboptimumG 5.06 s, FSAE best 4.782 s.

## Acceleration (75 m)
| controller | time | vs SuboptimumG | vs FSAE best |
|---|---|---|---|
| value_iteration | 3.984 s | +6.1% | +7.8% |
| full_torque_pi | 4.071 s | +8.4% | +10.1% |

SuboptimumG 3.757 s, FSAE best 3.697 s.
