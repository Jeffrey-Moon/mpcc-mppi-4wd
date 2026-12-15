# When Does MPCC Stop Winning?
### MPCC vs. MPPI at the friction limit on Penn Electric Racing's 4WD car — full project report

MEAM 5170, Fall 2026, Group 15 (Jeffrey Moon). This document covers the project from the first harness to the final real-data validation: what was built, every experiment, every result, the bugs found along the way, and where each figure and number comes from. All numbers below are read from files in `results/` and `data/per/`; the figure files are in `figures/` (see §12).

---

## 1. Question and hypotheses

Autonomous race cars at the friction limit run either **gradient-based** MPC (MPCC, model predictive contouring control, solved by sequential quadratic programming) or **sampling-based** MPC (MPPI, model predictive path integral control). At the limit the vehicle model is wrong (tire friction is uncertain) and information is late (perception, estimation and actuation delay). Penn Electric Racing's driverless car has four independent motors, which adds a yaw-moment input (torque vectoring, TV) that either method can use.

**Question.** Where does MPCC stop beating MPPI as friction mismatch and latency grow, and does torque vectoring change the answer?

| | Hypothesis | Verdict (§8–§10) |
|---|---|---|
| H1 | MPCC is faster than MPPI at nominal conditions | **Rejected** on both cars |
| H2 | MPPI overtakes MPCC as μ mismatch and latency grow (a crossover) | **Not supported** — MPCC is never ahead, so there is nothing to cross |
| H3 | Torque vectoring helps, and helps MPCC more | **Partly supported** — TV helps MPCC's pace and robustness; for MPPI, four torques buy robustness but cost pace |

---

## 2. System overview (Fig. `system`)

One closed loop in Python. Every controller exposes `step(observation) → (steer, 4 wheel torques)` and runs unchanged on the same plant.

| Block | What it is |
|---|---|
| **Plant** (`plant.py`) | Double-track 4WD model in JAX, RK4 at 1 ms. Body states (x, y, ψ, vx, vy, r), four wheel speeds, lagged load transfer (τ = 20 ms, stands in for pitch/roll). Pacejka magic-formula tire on combined slip, aero downforce and drag, rolling resistance, per-wheel motor torque, power and speed limits. Plays "the real car"; controllers never see its equations. |
| **Tire (PER car)** | PER's tire-test fit μ(Fz) = 1.67 − 2.83·10⁻⁴ Fz − 7.66·10⁻⁸ Fz², longitudinal μx = 0.87 μy (friction ellipse). Slip-curve shape B = 10, C = 1.5, E = 0.5 (estimate). |
| **Sensing** (`perception.py`, `ekf.py`) | Synthetic cone detector (range/FOV window, range-dependent noise, dropouts, colour swaps, false positives), IMU and wheel speeds, EKF on [vx, vy, r]. Built and tested with the baseline (week 2), but **every reported result (tuning, E1, E2, E3, validation) runs on the true state and the known track map**. Delay is the only sensing error in those results. |
| **Latency** (`harness.py`) | Observation-delay queue, 0–150 ms (E2). |
| **Controllers** (`controllers/`) | Pure pursuit, MPCC, MPPI 1-torque, MPPI 4-torque, TV-LQR, value-iteration launch, PI launch. 20 Hz (50 ms period). |
| **Allocation** (`allocation.py`) | `load_split`: drive force split front/rear by axle load, yaw moment as a left/right torque difference. Used by MPCC and MPPI 1-torque. A bounded least-squares allocator (`allocate`) also exists, used only in the week-3 skidpad study and off in all reported results. |
| **Optimum** (`reference.py`) | Minimum-time optimal control problem on the plant's own double-track model (CasADi + IPOPT, 1 m spatial grid, per-wheel slip as control, the car's four corners and side midpoints inside the cones). Gives `t_opt` for scoring and the plan TV-LQR tracks. |
| **Scorer** (`scoring.py`) | Lap time + FS penalties (2 s per cone, 10 s per off-course), gap to optimum = t / t_opt − 1. |
| **Tracks** (`tracks.py`) | Random FS-rule closed tracks (200–500 m, straights ≤ 80 m, hairpins ≥ 9 m outer diameter, width 3 m): 5 tuning seeds (0–4) and 20 held-out test seeds (100–119), frozen before tuning. PER's real tracks (§7) are validation only. |
| **Tuning** (`tuning.py`) | CMA-ES, 15 generations × 10 candidates = 150 per controller, on the 5 tuning tracks, 2 laps, objective t / t_opt (DNF = 5). |

The look-ahead of every online planner is frozen at the 20 m cone range (MPCC: 20 stages of 1 m; MPPI: 20 steps of 50 ms = 1 s). The end-of-horizon speed is bounded by the map speed profile so a 20 m plan can still brake for a hairpin.

---

## 3. Controllers

| Controller | Method | Key settings |
|---|---|---|
| **Pure pursuit** (baseline) | Steers toward a point L₀ + k·v ahead; target speed √(s·μ·g/κ) with a forward/backward friction-circle pass; PI speed loop clipped to the grip left after lateral acceleration; torques split by axle load, no vectoring. | Tuned: look-ahead, gain, safety factor s, PI gains, preview. Same tuning budget, so it is a fair floor. |
| **MPCC** | Progress-maximising contouring control, single-track model + yaw-moment input, acados SQP-RTI. TV on/off variant (E3). | Tuned: grip scale, cone margin, steer/force/yaw-moment rate weights, SQP iterations (1–3) and Levenberg–Marquardt damping (added week 7). |
| **MPPI 1-torque** | 1,024 sampled 1 s control sequences (AR(1) smoothed noise), exponentially weighted, JAX `jit`+`vmap`. Samples drive force + steer; the force is split by axle load, no yaw moment. | Tuned: grip, margin, temperature λ, progress/friction/rate weights, sampling σ, end-of-horizon speed value `tail` (added week 7). |
| **MPPI 4-torque** | Same, but samples all four wheel torques directly on a double-track prediction model. | Same space. |
| **TV-LQR** | Time-varying LQR tracking the offline optimum (with a 0.2 m margin). A near-oracle upper bound: it knows the optimal plan. | Tuned: lateral/heading/vy/yaw-rate weights, steer weight. |
| **Value iteration** (acceleration) | Grid over (x, v, slip), lumped longitudinal model with per-axle load-sensitive μ and per-wheel torque/power clipping; time cost. | — |
| **Full torque + PI** (acceleration) | Full torque, PI on the worst wheel slip cuts it above the slip target. | Tuned: kp, ki, slip target. |

### 3.1 Basic implementation

About 2,200 lines of Python. Most modules have a `__main__` self-check (`python plant.py`, `python allocation.py`, ...); `config.py`, `scoring.py` and `controllers/baseline.py` do not.

**The closed loop** (`harness.py`, `run(controller, track, ...)`): every 50 ms

```
u = controller.step(obs_q[0])         # oldest observation in the delay FIFO -> [steer, T_FL, T_FR, T_RL, T_RR]
act_q.append(u)                       # optional actuation delay FIFO
x = plant.step(x, act_q[0])           # 50 x RK4 at 1 ms, input held (zero-order hold)
obs_q.append(observe(x))              # true state in all reported results (cones + EKF are optional)
```

Each FIFO holds round(delay / 50 ms) + 1 entries. The loop stops when progress reaches the requested laps, when the car is more than 2 m outside the track edge (DNF), or at `t_max`. Its output (`x` every 10 ms, `u`, lap time, finished) goes to `scoring.py` for penalties and the gap t / t_opt − 1.

**Plant** (`plant.py`, JAX, 64-bit): state `[X, Y, ψ, vx, vy, r, ω_FL..ω_RR, ax_f, ay_f]`.
- Per wheel: slip ratio from ω and the contact-patch speed; slip angle from steer and the body rates.
- Normal load: static + aero (½ρ·ClA·v², ClA = 3.5 m²) + load transfer from the lagged accelerations `ax_f, ay_f` (τ = 20 ms).
- Tire: Pacejka magic formula on combined slip, scaled by the load-dependent peak μ(Fz) (`config.mu_fz`), μx = 0.87 μy.
- Body forces: sum of the rotated tire forces minus drag and rolling resistance. The wheels spin up from motor torque minus R·Fx. Motor torque is clipped to the torque, power and max-rpm limits (`motor_limits`).
- `jax.jit` compiles the 50-step `lax.scan`, which keeps the simulation fast.

**Shared prediction model.** MPCC and MPPI 1-torque use a path-frame single-track model with states `[s, n, ξ, vx, vy, r]` (progress, lateral offset, heading error).
- Inputs are steer and drive force Fx. MPCC adds a yaw moment Mz; MPPI 1-torque has none.
- It includes downforce and drag but a **constant μ**. Only the plant and the optimum use the load-dependent μ(Fz) and μx = 0.87 μy, so the controllers' model is slightly wrong even at friction ratio 1.0.
- The tire code is written once with numpy-style names (`_axle_fy`), so it runs in JAX (MPPI) and as CasADi symbols (MPCC). The optimum has its own double-track model, matched to the plant.
- MPPI 4-torque uses a double-track version with four torque inputs.

**Offline optimum** (`reference.py`). Direct collocation in arc length (1 m grid) on the double-track path model, solved by CasADi + IPOPT.
- Minimises Σ ds / ṡ.
- Constraints: per-wheel slip and torque limits, power, and the car's footprint (four corners and side midpoints) inside the cones.
- It gives `t_opt` for scoring and the plan that TV-LQR tracks. It is cached, keyed on the track and the full car parameters.

**MPCC** (`controllers/mpcc.py`, acados). The same minimum-time problem, cut to a 20 m look-ahead, re-solved every 50 ms.
- 20 spatial stages of 1 m. State `[n, ξ, vx, vy, r, δ, Fx, Mz]`; inputs are the rates of δ, Fx, Mz.
- Stage cost: time per metre plus small rate penalties.
- Constraints: footprint in the cones, per-axle friction, power, per-wheel torque. All are soft (slack penalties), so the QP is never infeasible.
- End speed is bounded by the map speed profile, so the car can brake for corners past the horizon.
- Solver: SQP-RTI with a Gauss–Newton Hessian, an implicit Runge–Kutta integrator and HPIPM, warm-started by shifting the last solution.
- (Fx, Mz) is split into four torques by axle load (`load_split`); the least-squares allocator is off (`qp=False`). With TV off, Mz is fixed at 0.

**MPPI** (`controllers/mppi.py`, JAX). Each step:
1. Draw K = 1,024 noise sequences over H = 20 steps (1 s), low-pass filtered (AR(1), β = 0.7) so the samples are smooth. Sample 0 is the nominal plan itself.
2. Roll all of them out in parallel (`jax.vmap` over `lax.scan`, 5 Euler substeps per step).
3. Cost per rollout:
   - minus the progress, plus `tail` × the end speed (capped at the brakeable speed);
   - a penalty for the footprint outside the cones and a large crash penalty;
   - a penalty for friction use above the tuned `grip`;
   - input smoothness;
   - a penalty for speed above the map profile past the look-ahead.
4. Weight each sample by exp(−(J − J_min)/(λ·(median J − J_min))) and average the sequences.
5. Apply the first input and shift the plan by one step.
- 1-torque samples [δ, Fx] and splits Fx by axle load. 4-torque samples [δ, T₁..T₄] directly.

**TV-LQR** (`controllers/tvlqr.py`). Resample the optimum in time and linearise the plant model along it (`plant.linearize`).
- A periodic backward Riccati pass gives one gain per point.
- Online, the gain and reference point are looked up by the car's arc length s (not by time), so the controller does not wind up when it falls behind the plan.

**Pure pursuit** (`controllers/baseline.py`). Steers to a point L₀ + k·v ahead.
- Speed target comes from a forward/backward friction-circle pass over the curvature.
- A PI loop tracks it.

**Least-squares torque allocation** (`allocation.py`, week-3 skidpad study only; off in all reported results). Box-constrained least squares (`scipy.optimize.lsq_linear`, BVLS): min ‖G F − [Fx, Mz]‖² + ε‖F − F_nom‖².
- Each wheel's force is bounded by what its friction circle has left after the estimated lateral force, and by the motor torque and power limits.
- A feasible request is met exactly; an infeasible one saturates the bounds.

**Value-iteration launch** (`controllers/value_iteration.py`).
- Grid over (position, speed, slip) on a lumped longitudinal model with per-axle μ(Fz) and per-wheel torque and power clipping.
- Cost is time; the policy is a lookup table.

**Tuning** (`tuning.py`). CMA-ES (`cma` package), 15 generations × 10 candidates per controller.
- Each candidate runs 2 laps on 5 tuning tracks in a process pool.
- Objective: mean t / t_opt, with a DNF scored as 5.

**Experiments** (`experiments/e1.py`, `e2.py`, `validate.py`). Each one loops controller × track (× μ ratio × latency) through `harness.run` in a process pool.
- Each run is written to `results/<exp>/runs.csv`.
- Validation also saves the state traces (`results/validate/trace_<ctrl>_<track>_<seed>.npz`, one row per 100 ms), which the speed and g-g figures read.

---

## 4. Timeline and what each week produced

| Week | Work | Outcome |
|---|---|---|
| 1 | Harness with latency queues, double-track plant, track generator, scorer, pure pursuit | Peak steady a_y = 0.91 μg; stable at 1 ms; baseline finishes all 5 tuning tracks; 0.1–0.5 s wall time per lap. |
| 2 | Cone sensor, EKF, centerline estimator; offline optimum (CasADi + IPOPT) | Baseline finishes all tuning tracks on cones + EKF (2.6–3.8 s slower than with the map, 0–2 cones). Optimum 22–29% faster than the baseline. Cross-check vs. TUM's global race-trajectory optimiser: 8% apart (different model). |
| 3 | Skidpad trim + LQR + region-of-attraction (ROA) estimate; torque-allocation QP; collocation + TV-LQR | TV raises the steady skidpad limit 5% (1.50 → 1.65 g). ROA the same with and without yaw moment (96–98% of 400 starts recover). TV-LQR within 1.7–2.9% of the optimum on 5 tracks, 0 cones. |
| 4 | MPCC in acados | Real-time (mean 9 ms, max 20 ms); finishes all tuning tracks, still 3–26% slower than the baseline before tuning. |
| 5 | MPPI 1- and 4-torque in JAX; value-iteration launch; code review | 4-torque MPPI finishes all tracks and seeds (12–24 ms at 1,024 samples). Review found 9 bugs (§11). |
| 6 | Frozen look-ahead and test tracks; CMA-ES tuning of all 6 controllers; E1 | E1 on the placeholder car: H1 not supported (§8). Runtime 4 h 8 min. |
| 7 | Diagnosis of the ~30% gap; VI fix; retune + E1 rerun; E2 + E3 | Diagnosis (§9); E1 v2; E2/E3 on the placeholder car. MPPI 1-torque retune landed worse than week 6 and kept its week-6 weights (§11). |
| PER | PER car + tire from SuboptimumG; real tracks; retune all; E1, E2, validation | All PER results (§8–§10). One 5 h 14 min run (12:18–17:32, Dec 1). |

---

## 5. Experimental protocol

- **Fairness.** Same plant, constraints, look-ahead (20 m) and CMA-ES budget (150 candidates on 5 tuning tracks) for every controller. Weights stay fixed during the sweeps. For the PER car, CMA-ES starts every controller from its placeholder-car optimum (same rule for all; a cold start landed worse in week 7).
- **E1 — nominal head-to-head.** 10 laps of Trackdrive on each of the 20 held-out tracks, true friction, no latency. Metric: gap to the optimum including penalties. H1 is tested with a paired Wilcoxon signed-rank test over tracks both controllers finish.
- **E2 — robustness sweep.** μ_plant/μ_model × observation latency on 5 test tracks (100–104), 2 laps, MPPI with 3 sampling seeds, deterministic controllers once. Placeholder car: 6 × 5 grid (0.7–1.2 × 0–250 ms). PER car: 5 × 4 grid (0.8–1.2 × 0–150 ms; the 0.7 row and 250 ms column were dropped because every controller crashed there on the placeholder car). The gap is measured against the optimum solved with the *true* friction.
- **E3 — torque vectoring.** Inside E2: MPCC with TV on vs. off, MPPI with 4 torques vs. 1.
- **Validation (PER car only).** PER's real endurance lap and skidpad, plus 75 m acceleration, never used for tuning (§7, §10).
- **Real-time.** Serial timing pass (one process, no CPU contention) on 3 test tracks; 99th-percentile solve time vs. the 50 ms period.

---

## 6. The two cars

The study ran first on a **placeholder car** (all values flagged as placeholders), then on the **PER car** imported from the team's lap simulator SuboptimumG.

| Parameter | Placeholder car | PER car | Source (PER) |
|---|---|---|---|
| Mass | 250 kg | 275 kg | `car.yaml` mass |
| Yaw inertia | 110 kg m² | 121 kg m² | estimate (placeholder scaled by mass) |
| CG → front / rear axle | 0.80 / 0.75 m | 0.780 / 0.750 m | wheelbase 1.53 m × rear weight share 0.51 |
| Track width | 1.20 m | 1.176 m | mean front/rear track |
| CG height | 0.28 m | 0.264 m | `cg_h` |
| Front roll-stiffness share | 0.50 | 0.53 | 275.6 / (275.6 + 244.4) |
| Wheel radius | 0.20 m | 0.1994 m | 7.85 in |
| Wheel + drivetrain inertia | 0.30 kg m² | 0.186 kg m² | rim + tire + gearbox + motor × ratio² |
| Tire μ | 1.5, load-independent | 1.398 at Fz_ref = 793 N, load-sensitive, μx = 0.87 μy | TTC fit in SuboptimumG `tire.py` |
| Downforce C_L·A / drag C_D·A | 3.0 / 1.2 m² | 3.5 / 1.7 m² | `aero` |
| Rolling resistance | — | 0.02 | `rolling_coeff` |
| Drive torque per wheel | 300 Nm | 343.7 Nm | 32 Nm DTI motor × 10.96 × 0.98 chain |
| Power | 80 kW | 70.6 kW at the wheels | 79 kW DC limit × 0.97 × 0.94 × 0.98 |
| Wheel speed cap | — | 191.1 rad/s (38.1 m/s) | 20,000 rpm / 10.96 |
| Max steer | 0.40 rad | 0.474 rad | mean road-wheel angle at full lock (29.4° / 24.9°) |

The import is reproducible: `tools/per_import.py` runs inside a separate Python 3.12 venv (`.venv_subg`, SuboptimumG needs `perda@main`) and writes `data/per/car.json`, `data/per/tracks/*.npz` and `data/per/lapsim.json`. All 22 imported fields match `config.Car` to 0.1%.

---

## 7. Real PER tracks and the model check

**Tracks** (from SuboptimumG `parameters/tracks/`):
- **Endurance** (`endurance_2026-06-20.yaml`): a GPS lap of a human driver, 1,006 m path, closed to 0.15 m, real lap time **65.00 s** (log `Endurence-20thJun12-30-50.csv`). Used as a centerline with the 3 m driverless lane. Smoothed (3 m moving average, 2 m spline knots) to 996 m with a minimum radius of 4.4 m; its curvature matches PER's IMU-derived radius at 0.93 correlation (10 m averages).
- **Skidpad** (`michigan2023_skidpad.yaml`): a 9.125 m circle. FSAE times one right and one left circle; we run the CCW circle and its CW mirror and average them (figure-8 scoring; the transition between circles is not timed by FSAE and not simulated).
- **Acceleration**: 75 m straight.
- Autocross (open course, start and finish 80 m apart) was left as future work.

**Model check — our optimum vs. SuboptimumG on the same car** (Fig. `waterfall`, `data/per/model_check.json`):

| Step | Endurance lap | Change |
|---|---|---|
| Our optimum, 3 m lane | 46.6 s | |
| Our optimum held to the GPS line (±0.29 m) | 51.5 s | +11% — path freedom |
| SuboptimumG on our smoothed line | 57.3 s | +11% — the two solvers on the same line |
| SuboptimumG on PER's IMU-radius track (1,036 m) | 59.2 s | +3% — track representation |
| SuboptimumG with the 22.7 m/s endurance speed limit | 62.5 s | +6% |
| Human driver (GPS log) | 65.0 s | +4% |

Skidpad: our optimum 4.90 s vs. SuboptimumG 5.06 s (−3%, about what the 3 m lane is worth). The 11% solver gap is plausibly SuboptimumG's quasi-steady method: fixed 0.69 brake bias, braking limited by the least-grippy tire, no torque vectoring, no transient load transfer.

Before PER's tire was added (constant μ = 1.40), our endurance optimum was 43.7 s (−26%); adding the load-sensitive, anisotropic tire and rolling resistance brought it to 46.6 s.

---

## 8. E1 — nominal head-to-head (Fig. `e1_box`)

Median gap to the optimum (10 laps, incl. penalties), finished runs out of 20:

| Controller | Placeholder car | PER car |
|---|---|---|
| TV-LQR | 3.1% (20/20) | **2.0%** (20/20) |
| Pure pursuit | 26.9% (18/20) | 18.2% (18/20) |
| MPPI 1-torque | 26.9% (20/20) | 19.3% (20/20) |
| MPPI 4-torque | 27.2% (20/20) | 30.2% (20/20) |
| MPCC | 36.1% (16/20) | 32.4% (19/20) |

Paired Wilcoxon, MPCC minus MPPI (positive = MPPI faster):

| | Placeholder car | PER car |
|---|---|---|
| vs. MPPI 1-torque | +8.0 points, p = 0.005 (16 tracks) | **+11.9 points, p = 4·10⁻⁶** (19 tracks) |
| vs. MPPI 4-torque | +8.3 points, p = 3·10⁻⁵ (16 tracks) | +0.7 points, p = 0.54 — a tie (19 tracks) |

**H1 rejected.** MPCC is never faster than MPPI. On the PER car, pure pursuit with a tuned speed profile matches the best MPPI, and a tracker on the offline plan (TV-LQR) is within 2% of the optimum.

Tuning objectives (2-lap time / optimum on the tuning tracks; Fig. `tuning`):

| Controller | Placeholder car | PER car | Notable tuned values (PER) |
|---|---|---|---|
| TV-LQR | 1.047 | 1.021 | |
| Pure pursuit | 1.250 | 1.171 | speed safety factor 0.885 |
| MPPI 1-torque | 1.259 | 1.187 | end-speed value `tail` 0.42 (used) |
| MPCC | 1.341 | 1.308 | SQP iterations → 1, damping 0.0086 (week-7 options unused) |
| MPPI 4-torque | 1.273 | 1.314 | progress weight 9.1, `tail` 0.09 |
| Full torque + PI | 1.031 | 1.163 | |

---

## 9. Why is everyone ~20–30% off the optimum? (week-7 diagnosis, Fig. `diagnosis`)

Done on the tuning tracks only (test tracks stayed held out), after E1 had been seen — disclosed on the page and in the report.

- **Not the cause:** the map speed profile used as the end-of-horizon speed cap (an oracle cap from the optimum made every controller *worse*, e.g. MPPI 1-torque 25.8% → 55.6%); a longer 30–40 m look-ahead (worse); cone margin (costs the optimum only 1.4–2.4%). A downforce-aware speed profile made the baseline crash and was dropped.
- **MPCC is under-converged.** One damped SQP-RTI step per 50 ms tick: its plans accelerate gently and its plan's end speed sits well below the cap. Three iterations took track 1 from 27% to 21% but added cones (p99 32 ms).
- **MPPI values speed only inside its 1 s horizon.** On a straight its cost is lowest at ~70% of the available traction.
- **Fix attempted, left to the tuner:** SQP iterations and damping added to MPCC's tuning space; an end-of-horizon speed value added to MPPI's. On the placeholder car CMA-ES chose 1 iteration and ≈ 0 end-speed value; on the PER car MPPI 1-torque used it (0.42), MPCC still chose 1 iteration.

The PER endurance trace (Fig. `endurance_speed`) shows the same pattern: MPPI 4-torque stays near 21 m/s on straights where the optimum reaches 37 m/s; MPCC brakes much deeper into corners; TV-LQR follows the optimum.

---

## 10. Robustness, torque vectoring, real data

### 10.1 E2 — friction mismatch × latency (Fig. `e2_maps`, PER car)

Median gap [%] (finished/runs); × in the figure = fewer than half finished.

| μ ratio | latency | Pure pursuit | MPCC | MPCC, TV off | MPPI 1-torque | MPPI 4-torque |
|---|---|---|---|---|---|---|
| 1.0 | 0 ms | 17.7 (5/5) | 30.7 (5/5) | 37.1 (3/5) | 18.8 (15/15) | 37.2 (15/15) |
| 1.0 | 50 ms | DNF (0/5) | 40.5 (5/5) | 90.0 (2/5) | 20.6 (15/15) | 44.4 (15/15) |
| 1.0 | 100 ms | DNF (0/5) | DNF (0/5) | DNF (0/5) | DNF (0/15) | 57.3 (14/15) |
| 1.0 | 150 ms | DNF | DNF | DNF | DNF | 143.2 (3/15) |
| 0.9 | 0 ms | DNF (0/5) | 65.1 (3/5) | 169.7 (1/5) | 42.6 (15/15) | 54.2 (15/15) |
| 0.8 | 0 ms | DNF (0/5) | 109.4 (2/5) | DNF (0/5) | 87.0 (3/15) | 91.3 (7/15) |
| 1.1 | 100 ms | DNF (0/5) | 82.7 (4/5) | DNF (0/5) | DNF (0/15) | 50.9 (15/15) |
| 1.2 | 100 ms | DNF (0/5) | 68.5 (4/5) | DNF (0/5) | DNF (0/15) | 36.7 (15/15) |
| 1.2 | 150 ms | DNF | 315.3 (1/5) | DNF | 831.3 (2/15) | 113.8 (12/15) |

(Full grid: `results/e2/summary.md`.)

- **Latency is the wall.** No controller in this sweep compensates for delay (§10.6 adds that). Pure pursuit fails at 50 ms; MPCC and MPPI 1-torque fail at 100 ms (MPCC finishes only with 10–20% extra grip); only MPPI 4-torque still finishes at 100 ms (14/15 at nominal friction) and partly at 150 ms.
- **Friction.** 10% less grip than modelled: the MPPIs survive (15/15), pure pursuit (0/5) and MPCC (3/5) do not. 20% less breaks almost everything. With more grip than modelled every controller loses ground to the (faster) true-friction optimum: none uses the extra grip.
- **H2 not supported.** In every cell where both finish, MPCC is behind the best MPPI (crossover map: +12 to +32 points). MPCC is never ahead, so there is no crossover.
- Some runs "finish" with 500–1,200% gaps by weaving through 50–80 cones (2 s each): they count as finished under FS rules.

Placeholder car (same story): latency dominated, MPCC never ahead of the best MPPI; MPPI 4-torque the most latency-tolerant (14/15 at 100 ms nominal).

### 10.2 E3 — torque vectoring (Fig. `e3_tv`)

- **MPCC, TV on vs. off:** nominal 30.7% vs. 37.1% (5/5 vs. 3/5 finished); at 0.9 μ 3/5 vs. 1/5; at 100 ms with extra grip 4/5 vs. 0/5. TV makes MPCC faster and much more robust.
- **MPPI, 4 torques vs. 1:** nominal 37.2% vs. 18.8% — four torques are slower; but at 100 ms 14/15 vs. 0/15 and at 0.8 μ 7/15 vs. 3/15 — four torques buy delay and low-grip tolerance.
- Week 3 skidpad (placeholder car): TV raised the steady limit 5% but did not enlarge the LQR region of attraction.
- **H3 partly supported:** TV helps robustness for both; it helps pace only for MPCC.

### 10.3 Validation on real PER data (PER car; Figs. `endurance_speed`, `skidpad`, `accel`, `gallery`, `endurance_map`)

**Endurance, flying lap (3rd of 3 laps; MPPI median of 3 seeds):**

| Controller | Lap | vs. human driver (65.0 s) | Cones |
|---|---|---|---|
| TV-LQR | 49.30 s | −24% | 4 |
| Pure pursuit | 62.85 s | −3% | 3 |
| MPPI 4-torque | 64.07 s (62.9–64.6) | −1% | 2 each |
| MPCC | 71.55 s | +10% | 0 |
| MPPI 1-torque | DNF on all 3 seeds | — | 4–13, off-course 1–2 |
| *Our optimum* | *46.57 s* | | |
| *SuboptimumG* | *59.21 s* (62.48 s with the 22.7 m/s limit) | | |

**Skidpad, FSAE scoring (mean of left + right flying circle):**

| Controller | Left | Right | Mean | vs. FSAE 2026 best (4.782 s) |
|---|---|---|---|---|
| TV-LQR | 5.01 s | 5.01 s | **5.01 s** | +4.8% |
| MPCC | 5.22 s | 5.18 s | **5.20 s** | +8.7% (best online planner) |
| Pure pursuit | 5.54 s | 5.54 s | 5.54 s | +15.9%, 12 cones per lap |
| MPPI 4-torque | 5.85 s | 5.89 s | 5.87 s | +22.8% |
| MPPI 1-torque | 5.94 s | 5.99 s | 5.96 s | +24.7% |
| *Optimum / SuboptimumG* | | | *4.90 s / 5.06 s* | |

MPCC wins steady-state cornering, the one place where its model-based plan is accurate and the horizon covers the whole manoeuvre.

**Acceleration, 75 m:** value-iteration policy 3.984 s (its own prediction 3.840 s), tuned full torque + PI 4.071 s; SuboptimumG 3.757 s; FSAE best 3.697 s. VI beats the PI launch (also on the placeholder car: 3.584 vs. 3.608 s after the week-7 fix). It wins while letting the lightly-loaded front wheel slip far past the MF peak (0.23), which its lumped model cannot see; the PI holds slip near its target.

### 10.4 Real-time (Fig. `realtime`)

Serial 99th-percentile solve times, 50 ms budget:

| | Placeholder car | PER car |
|---|---|---|
| MPCC | 11 ms | 11 ms |
| MPPI 1-torque | 18 ms | 13 ms |
| MPPI 4-torque | 23 ms | 23 ms |

All controllers are real-time on one CPU core. (Times logged during the parallel E1 runs are about 2× higher because 6 worker processes run at once on 8 cores; they are not used.)


### 10.5 Grip use: the g-g and g-g-V diagram (Fig. `gg`)

**What it is.** A g-g diagram plots each instant's longitudinal acceleration against its lateral acceleration, in units of g.
- Every point the car can reach lies inside its friction envelope, roughly an ellipse of radius μ·(load)/(m·g).
- A driver or controller at the limit fills the edge of that envelope:
  - braking at the bottom,
  - cornering at the left and right,
  - drive at the top, which is flattened by the motor power limit.
- Points well inside the envelope are grip left unused.

The **g-g-V** diagram adds speed as a third axis, or equivalently one g-g slice per speed band. Speed matters because:
- **Downforce grows with v².** The envelope grows with speed: ½ρ·ClA·v² is 210 N at 10 m/s and 1,890 N at 30 m/s, against a 2,700 N weight.
- **Tire load sensitivity pulls the other way.** μ(Fz) falls from 1.42 to 1.25 over the same range.
- **Drive is power-limited.** The top of the envelope shrinks as speed rises.

Lap simulators such as PER's SuboptimumG are built on a g-g-V envelope. Ignoring load transfer and drag, our tire and aero give a lateral limit of about:

| Speed | 10 m/s | 15 m/s | 20 m/s | 25 m/s | 30 m/s |
|---|---|---|---|---|---|
| Lateral limit | 1.54 g | 1.64 g | 1.78 g | 1.95 g | 2.12 g |

**How it is computed** (`poster/figures.py`, `gg()`).
- Read the endurance traces `results/validate/trace_{mpcc, mppi_dt, tvlqr}_per_endurance_0.npz`.
- Drop the first lap (standing start), keeping the flying laps.
- Plot plant states 10 (`ax_f`, longitudinal) and 11 (`ay_f`, lateral) divided by g. These are the CG accelerations, lagged by 20 ms. They are the true plant accelerations, not the controller's estimate.
- Dotted circles mark 1 g and 2 g. For the g-g-V numbers below, the same points are binned by vx (state 3).

**Results, PER endurance flying laps:**

| Controller | 95th pct. \|a\| | Mean \|a\| | Peak lateral | Peak drive | Peak braking | Top speed | p95 \|a\| at 0–10 / 10–15 / 15–20 / > 20 m/s |
|---|---|---|---|---|---|---|---|
| TV-LQR | 1.67 g | 1.22 g | 1.76 g | 1.17 g | 2.02 g | 36.3 m/s | 1.39 / 1.48 / 1.57 / **1.86** g |
| Pure pursuit | 1.33 g | 1.02 g | 1.44 g | 1.16 g | 1.31 g | 30.0 m/s | 1.32 / 1.37 / 1.33 / 1.27 g |
| MPPI 4-torque | 1.24 g | 0.69 g | 1.39 g | 0.59 g | 0.81 g | 20.9 m/s | 1.13 / 1.30 / 1.21 / **0.79** g |
| MPCC | 1.18 g | 0.69 g | 1.36 g | 0.78 g | 0.96 g | 30.3 m/s | 1.06 / 1.30 / 1.12 / 1.04 g |

(MPPI 1-torque left the course on every seed; its trace is too short to include.)

**What it shows.**
- **The tracker uses the whole envelope, and its use grows with speed the way downforce does.** TV-LQR follows a plan that was optimised on the full g-g-V envelope:
  - its high-speed points reach 1.86 g, close to the ~2 g aero-assisted limit;
  - it brakes at 2 g.
- **The online planners stay well inside the envelope.**
  - MPCC and MPPI 4-torque average 0.69 g, against 1.22 g for TV-LQR.
  - Above 20 m/s, MPPI 4-torque uses only 0.79 g, and it never goes faster than 20.9 m/s.
  - Both peak at about 1.3 g in the 10–15 m/s band (the corners), so they can corner near the limit.
  - What they give away is braking (0.8–1.0 g against 2.0 g) and straight-line speed. The look-ahead is not the cause: 30–40 m was worse on the tuning tracks (§9). The causes found there are MPCC's single damped solver step per tick and MPPI's cost, which values speed only inside its 1 s horizon.
  - This matches the week-7 diagnosis (§9): the time is lost on the straights, not in the corners.
- **Pure pursuit** fills more of the envelope than either MPC, because its speed profile is a friction-circle pass over the whole known map. It pays for that with cone hits (3 per lap).
- **Takeaway for the poster.** The gap between online planners and the optimum is a gap in how much of the g-g-V envelope they use, mostly at high speed and under braking. A longer look-ahead did not fix it (§9).

---

### 10.6 Delay follow-up (`experiments/e4_delay.py`, Figs. `delay_why`, `delay_aware`, PER car)

Added after seeing E2, with no retuning. Same 5 tracks, 2 laps, 3 MPPI seeds; 765 runs in `results/e4/runs.csv`.

**Why 4-torque MPPI survives 100 ms** (nominal friction, delay ignored):

| Variant | Finished | Cones per finisher |
|---|---|---|
| 1-torque | 0/15 | – |
| 1-torque with the 4-torque weights | 0/15 | – |
| 4-torque | 14/15 | 3.8 |
| 4-torque with the 1-torque weights | 15/15 | 4.3 |
| 4-torque, left = right torque (no yaw moment) | 12/15 | 6.8 |
| no yaw moment, 1-torque weights | 15/15 | 10.2 |

The tuned weights do not explain it, and the yaw moment is not needed to finish, though it roughly halves the cone hits. What remains is the double-track planner as a package (load transfer, per-wheel friction limits and penalty, front/rear torques, noise scale). The ablation does not separate those parts.

**Delay-aware controllers** (`controllers/delay.py`). The wrapper replays the commands already sent through the nominal double-track model and gives the controller the predicted current state. Median gap (finished):

| μ ratio | delay | Pure pursuit | MPCC | MPPI 1-torque | MPPI 4-torque |
|---|---|---|---|---|---|
| 1.0 | 50 ms | 18.0 (5/5) | 30.7 (5/5) | 18.7 (15/15) | 36.9 (15/15) |
| 1.0 | 100 ms | 18.0 (5/5) | 30.7 (5/5) | 18.8 (15/15) | 38.9 (15/15) |
| 1.0 | 150 ms | 71.3 (2/5) | 30.9 (5/5) | 18.7 (15/15) | 43.7 (15/15) |
| 0.9 | 100 ms | DNF (0/5) | 185.6 (4/5) | 47.4 (15/15) | 53.6 (15/15) |
| 0.9 | 150 ms | DNF (0/5) | 260.6 (2/5) | 51.6 (15/15) | 63.3 (15/15) |

At nominal friction MPCC and 1-torque MPPI recover their zero-delay gap up to 150 ms, so 1-torque MPPI becomes the best online planner under delay. With 10% less grip both MPPIs still finish every run; MPCC and pure pursuit do not, as at zero delay. The delay is known exactly and the state is noise-free, so this is an optimistic case.

---

## 11. Bugs found and fixed (and what was reverted)

| When | Bug | Fix |
|---|---|---|
| Week 5 review | Brakes reversed a stopped car (−12 m/s after 1 s) | Brake torque fades near standstill |
| Week 5 review | Reference cache ignored car parameters | Cache keyed on the full car |
| Week 5 review | EKF read the true μ | EKF uses the model μ |
| Week 5 review | Single-track model pushed a parked car sideways when steered | Kinematic blend at low speed |
| Week 5 review | Load split used demanded, not achievable, force (96% of a launch to the rear) | Split by achievable force |
| Week 5 review | PI launch baseline wound up | Anti-windup |
| Week 5 review | MPCC: per-wheel torque limits, solver guard, wheel inertia missing | Added |
| Week 7 | Diagnosis script leaked look-ahead between pool workers | Set per job |
| Week 7 | VI lumped model ignored per-wheel torque/power clipping (VI lost to PI) | Clipping modelled; VI now beats PI |
| Week 7 | MPPI 1-torque retune landed worse (1.653 vs. 1.259; week-6 weights reproduce exactly) | Kept the better of the two runs; disclosed |
| PER | A brake torque on a wheel that had locked and spun backwards counted as drive torque and reversed the car (exposed by the lighter PER wheels) | Negative torque is always braking, fading with forward wheel speed |
| PER | Plant top speed 40.9 m/s above the motors' 38.1 m/s | Max-rpm cap in plant and optimum |
| Reverted | Downforce-aware speed profile (baseline crashed); predictive VI load split (worse launches); oracle speed cap (worse) | — |

---

## 12. Figure index (for the poster) — `figures/`

Each figure is in `figures/<name>.svg` (vector — best for PowerPoint), `.png` (300 dpi) and `.pdf`. Sized for a 12.4 in poster column with 24 pt text; half-width figures are 6.2 in.

| File | Width | Shows | Suggested caption |
|---|---|---|---|
| `system` | full | Closed-loop block diagram | Plant at 1 ms, controllers at 20 Hz behind a latency queue; offline optimum and CMA-ES tuning. |
| `gallery` | full | 3 tuning tracks, PER endurance, PER skidpad (figure 8), coloured by optimum speed | Random FS-rule tracks for tuning/testing; PER's real tracks for validation. |
| `endurance_map` | tall, ~5.6 in | PER endurance coloured by optimum speed, start marked | Real 1 km endurance GPS lap. |
| `e1_box` | full | (a) placeholder, (b) PER car gap box plots + Wilcoxon results | E1: gap to the optimum over 20 held-out tracks, 10 laps. |
| `e2_maps` | full | Median gap heatmaps per controller + MPCC − best MPPI | E2: friction mismatch × latency, PER car. |
| `e3_tv` | full | MPCC TV on/off; MPPI 4 vs. 1 torque, per μ | E3: torque vectoring at zero latency. |
| `diagnosis` | full | Speed traces vs. optimum and map profile, tuning track 0 | Why online planners lose ~25%: speed left on the straights. |
| `endurance_speed` | full | Speed vs. distance: optimum, SuboptimumG, MPPI 4-torque, MPCC, TV-LQR, speed limit | PER endurance flying lap. |
| `waterfall` | full | 46.6 → 51.5 → 57.3 → 59.2 → 62.5 → 65.0 s | Where our optimum gains on PER's lap simulator. |
| `skidpad` | half | Mean of left + right circle per controller vs. optimum, SuboptimumG, FSAE best | Skidpad, FSAE scoring. |
| `accel` | half | Speed vs. time, VI vs. PI, wheel-slip inset | 75 m acceleration, PER car. |
| `realtime` | half | Serial p99 solve time per MPC, both cars, vs. 50 ms | Real-time on one CPU core. |
| `tuning` | half | CMA-ES best-so-far vs. candidates, PER car | Equal tuning budget per controller. |
| `gg` | half | Longitudinal vs. lateral acceleration on the PER endurance flying laps, MPCC / MPPI 4-torque / TV-LQR, 1 g and 2 g circles | Grip used on endurance (§10.5). |
| `latency` | half | Share of runs finished vs. sensing delay at the true μ, per controller | Finishing under delay: the latency wall (§10.1). |

Colours are fixed per controller in every figure (Okabe–Ito): MPCC blue, MPPI 1-torque vermillion, MPPI 4-torque green, TV-LQR pink, pure pursuit orange; references in black/grey.

**Suggested poster flow** (40 × 30 in, 3 columns): Intro/question/hypotheses → Background (controllers) → Methods (`system`, fairness protocol, `gallery`, PER car table) | Results: `e1_box` + H1 box, `e2_maps`, `e3_tv` + H2/H3 box | Real data: `endurance_speed`, `waterfall`, `skidpad` + `accel`, conclusions.

---

## 13. Conclusions

1. **H1 rejected.** Under an equal tuning budget, MPCC never beats MPPI on lap time over held-out tracks (PER car: 11.9 points behind MPPI 1-torque, tied with MPPI 4-torque).
2. **No crossover (H2).** MPCC is never ahead, under any friction mismatch or latency.
3. **Latency, not friction mismatch, breaks online planners.** At 100 ms only MPPI 4-torque still finishes reliably when delay is ignored. Predicting over a known delay restores MPCC and MPPI 1-torque to their zero-delay gap at nominal friction, and makes 1-torque the best online planner (§10.6).
4. **Torque vectoring (H3)** makes MPCC faster and much more robust; for MPPI, four torques trade pace for robustness.
5. **Steady cornering is MPCC's niche:** best online planner on the skidpad (5.20 s).
6. **On a real endurance lap** MPPI 4-torque (64.1 s) and pure pursuit (62.9 s) match a human driver (65.0 s); MPCC is 10% slower.
7. **Plan offline, track online:** TV-LQR on the minimum-time plan beats every online planner everywhere (2.0% gap, 49.3 s endurance, 5.01 s skidpad), but it needs the map and the optimum in advance.

## 14. Limitations

- Simulation only; the plant is our own double-track model with PER's parameters, not the car.
- Yaw inertia, the tire's slip-curve shape (B, C, E) and brake torque are estimates.
- The endurance "track" is the driver's GPS line used as a centerline with a 3 m lane; a surveyed cone map would replace it. The optimum's freedom inside that lane explains 11 points of its gap to SuboptimumG.
- Our optimum is ~11% faster than SuboptimumG on the same line; a real speed trace from the source log would calibrate the tire and inertia.
- E2's PER grid omits 0.7 μ and 250 ms (all DNF on the placeholder car).
- The study was redesigned once after seeing E1 (week 7); this is disclosed, and fixes were given to the tuner rather than hand-set.
- Skidpad is scored without simulating the transition between circles.

## 15. Future work

Delay compensation with an unknown or varying delay and a noisy state; online friction estimation; MPC traction control for the launch; Autocross with perception in the loop (open course); calibrating the tire and yaw inertia against a logged speed trace; a horizon and sample-count sweep, E5 (sensing quality), E6 (speed–safety Pareto front).

## 16. Reproducing everything

```bash
# PER data (separate venv; SuboptimumG needs Python ≥ 3.12 and perda@main)
uv venv .venv_subg --python 3.12 && uv pip install -p .venv_subg -r ~/workspace/per/SuboptimumG/requirements.txt
.venv_subg/bin/python tools/per_import.py          # data/per/{car.json,lapsim.json,tracks/}
.venv/bin/python tools/model_check.py               # data/per/model_check.json

# full PER-car run: retune all → validate → E1 → E2 (5 h 14 min on 8 cores)
bash run_per.sh                                     # log: results/per.log

# figures (svg/png/pdf) and the numbers used in poster/report text
.venv/bin/python poster/figures.py                  # → figures/, poster/numbers.tex
```

Result files: `results/tuning/*.json` (tuned weights), `results/e1/summary.md`, `results/e2/summary.md`, `results/validate/summary.md`, `results/placeholder_car/` (all placeholder-car results), `data/per/model_check.json`. Module self-checks: `python plant.py`, `python tracks.py`, `python -m controllers.mpcc`, `python -m controllers.mppi`, `python -m controllers.value_iteration`, `python harness.py`.
