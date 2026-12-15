# Study guide (for you, not for submission)

Contents: 1 setup, 2 car, 3 controllers, 4 definitions, 5 delay findings, 6 script, 7 likely questions, 8 traps.

## 1. The problem in plain words

A race car wants to drive at the edge of what its tires can do. A planner needs a model to know where that edge is, and a current state to know where the car is. Both are imperfect: grip is uncertain, and sensing plus computing takes time.

We ask which controller loses the least time, and how that changes when the grip guess is wrong or the state is old.

One control tick (50 ms, [harness.py](../harness.py)):
1. The controller gets the **true state from n ticks ago** (n = 0 to 3, so 0 to 150 ms).
2. It returns steering and four wheel torques.
3. The simulated car runs 50 steps of 1 ms with those commands held.

There is no noise and no estimator in any reported result. The cone detector and EKF exist in the repo but are bypassed. Every controller also knows the track map.

**Intuition for why delay hurts.** At 15 m/s, 100 ms is 1.5 m, on a 3 m wide track. The controller corrects an error that the car has already partly corrected, so it overshoots, then corrects the overshoot. That is ordinary phase lag in a feedback loop.

### The four events

| Event | Layout (2026 rules) | What limits the car | In this study |
|---|---|---|---|
| Acceleration | 75 m straight, at least 4.9 m wide | longitudinal grip at launch, then motor power | value iteration and PI launch control (3.98 s and 4.07 s) |
| Skidpad | figure 8, inner circles 15.25 m across, 3 m path. Two right laps then two left, second of each timed | steady lateral grip | all five controllers, MPCC best online planner (5.20 s) |
| Autocross | one lap, 200 to 500 m, at least 3 m wide | everything, with no earlier lap to learn from | **not simulated** |
| Trackdrive | ten laps, same layout rules | everything, but the map can be reused | **main test**, 20 unseen tracks |

- A cone costs 2 s, except on skidpad where it costs 0.125 s. Leaving the track costs 10 s on autocross and trackdrive, and is a DNF on the other two.
- The tracks drawn for autocross and trackdrive are two of our random tracks, not real courses.
- The nominal result is 10 laps. The friction and delay results are 2 laps.
- Sources: [Formula SAE Rules 2026](https://www.fsaeonline.com/cdsweb/gen/DownloadDocument.aspx?DocumentID=7de1794b-82d2-4ccd-ad4d-92fd2745bb89) D.9 and D.10, and the [Driverless Supplement](https://www.fsaeonline.com/cdsweb/gen/DownloadDocument.aspx?DocumentID=cdd0c30e-662c-4c1a-b8a7-512b4e86f8ab) DD.4.

### Reading the problem slide

- f is the real (simulated) car with real grip µ. π is the controller. It sees the state from τ seconds ago and assumes grip µ̂.
- µ = µ̂ and τ = 0 is the "no delay" slide. The heatmap varies both.
- No controller solves this problem exactly. Each solves a short-horizon stand-in with its own cost, and the score is always the full one.

## 2. The simulated car ([plant.py](../plant.py))

- Double track: four wheels, each with its own load, slip and force. 12 states: position, heading, vx, vy, yaw rate, four wheel speeds, two lagged accelerations for load transfer.
- Tire: Pacejka curve with combined slip. Peak grip falls as load rises, and longitudinal grip is 0.87 of lateral.
- **Reading the equations.** The r·v_y and r·v_x terms appear because velocity is measured in the car's rotating frame. They are not forces.
- **Yaw.** Each wheel's force times its lever arm turns the car. Lateral forces act through the distance to the axle, and left/right drive differences act through the track width. That second part is torque vectoring.
- **Wheel spin.** Motor torque minus tire force times radius. Too much torque makes the wheel spin up, and slip past the peak gives less force.
- **Tire limit.** A wheel has one grip budget for both directions. Using it to brake leaves less to corner.
- **Why load matters.** Grip per unit load drops as load rises, so shifting load onto the outside wheels costs total grip.
- **F_drag** on the slide is air drag plus rolling resistance. The superscript w means the wheel's own frame, which is rotated by the steering angle at the front.
- Mass 275 kg, µ 1.398 at reference load, 70.6 kW at the wheels, 343.7 Nm per wheel. From PER data.
- **Estimated, not measured:** yaw inertia, the tire curve shape (B, C, E), brake torque.

## 3. What each controller does

| | Knows | Decides | How |
|---|---|---|---|
| Pure pursuit | centerline, constant µ | steering, total drive torque | aim at a point ahead, PI on a speed profile |
| MPCC | 20 m ahead, single track plus yaw moment, constant µ | rates of steering, drive force, yaw moment | one SQP step per tick (acados) |
| MPPI 1-torque | 20 m ahead, single track, no yaw moment, constant µ | steering, total drive force | 1,024 random plans, weighted average |
| MPPI 4-torque | 20 m ahead, double track, constant µ | steering, four torques | same |
| TV-LQR | the whole optimal lap in advance | correction around that lap | Riccati gains, scheduled by position |

Because the controllers use a constant µ and the car does not, there is some model error even at "ratio 1.0".

**MPCC** ([controllers/mpcc.py](../controllers/mpcc.py)). It minimizes time over the next 20 m, in 20 stages of 1 m. Working in distance turns time into a cost, 1/ṡ per metre, and keeps the plan inside what the car can see. It adds a penalty on input rates.
- Constraints: car footprint inside the cones, friction ellipse per axle, power, wheel torque, and a final speed it can still brake from. These are soft, so the problem always has a solution.
- Tuned: grip 0.921, margin 0.30 m, 1 iteration, damping 0.0086.
- Strictly, this is minimum-time MPC in path coordinates. Classic MPCC (Liniger) has a virtual progress state and contouring and lag errors. **Know this difference. It is a fair question.**

**MPPI** ([controllers/mppi.py](../controllers/mppi.py)). Take the last plan, add smooth random noise 1,024 times, simulate each for 1 s, and average them with weight exp(-cost / temperature). No gradients are needed.
- Cost: minus progress, plus penalties for leaving the lane, exceeding the grip limit, jerky inputs and arriving too fast at the end of the known track.

| Tuned weight | 1-torque | 4-torque |
|---|---|---|
| grip | 0.893 | 0.896 |
| margin [m] | 0.40 | 0.18 |
| progress weight | 53 | 9.1 |
| friction weight | 889 | 219 |
| steering noise [rad] | 0.058 | 0.036 |
| force noise | 791 N total | 37 Nm per wheel |

**TV-LQR** ([controllers/tvlqr.py](../controllers/tvlqr.py)). The optimal lap is solved offline with CasADi and IPOPT ([reference.py](../reference.py)), then linearized along the lap. It wins by about 16 points or more, but it needs the map and an accurate model beforehand. It was **not** in the friction and delay experiments.

**Tuning** ([tuning.py](../tuning.py)). CMA-ES, 150 candidates per controller, on 5 tuning tracks, with zero delay and correct friction. Test tracks were not used for tuning.

## 4. Definitions

- **Gap:** (time with penalties) / (optimal time) - 1. Penalties are 2 s per cone and 10 s per off-course. The optimal time uses the true friction.
- **DNF:** more than 2 m outside the track edge, a non-finite state, or 120 s in the 2-lap runs. Heatmap cells show DNF if fewer than half the runs finish.
- **Friction ratio:** real grip / assumed grip. It is constant for a whole run and only the simulated car changes.
- **Medians are over finishers only.** A controller that crashes on hard tracks can look better than it is, so always read the finish count too.
- **Cones matter.** At zero delay, 4-torque takes 43.7 s raw and 1-torque 41.2 s (2-lap medians). 4-torque also averages 1.6 cones against 0.13. Both effects make up the 37% vs 19% gap.

## 5. The new delay experiments ([experiments/e4_delay.py](../experiments/e4_delay.py), 765 runs)

### 5.1 Why does 4-torque survive 100 ms?

The two MPPIs differ in weights, yaw authority and planning model, so we changed these one at a time. 15 runs each, correct friction, 100 ms, delay ignored:

| Variant | Finished | Cones per finisher | Steering rate RMS, 0 to 100 ms [rad/s] |
|---|---|---|---|
| 1-torque | 0/15 | none | 0.41 to 0.96 |
| 1-torque with 4-torque weights | 0/15 | none | 0.25 to 0.74 |
| 4-torque | 14/15 | 3.8 | 0.38 to 0.52 |
| 4-torque with 1-torque weights | 15/15 | 4.3 | 0.62 to 0.78 |
| 4-torque, left = right torque | 12/15 | 6.8 | 0.38 to 0.62 |
| same, with 1-torque weights | 15/15 | 10.2 | 0.60 to 0.92 |

What this **shows**:
- Tuned weights are not the reason. Swapping them does not rescue 1-torque or break 4-torque.
- The yaw moment is not needed to finish. Without it the car hits about twice as many cones (6.8 vs 3.8, and 10.2 vs 4.3).
- What separates 0/15 from at least 12/15 is the remaining package: double-track planning.

What it does **not** show is which part of that package matters. These parts still change together:
- left/right load transfer and per-wheel grip limits in the prediction;
- the friction penalty, summed over four wheels instead of two axles;
- separate front and rear torque, and a different force noise.

My **inference**, not tested: the double-track model sees the lightly loaded inside wheels saturate early, so it plans calmer corners and leaves more grip spare for late corrections. In support, the 4-torque variants are slower in raw time at zero delay (42.2 to 45.3 s against 40.3 to 41.2 s). But slowness alone is not enough: MPCC is also slow (44.5 s) and goes 0/5 at 100 ms.

The steering rates fit an oscillation story: 1-torque's more than doubles with delay, 4-torque's rises by about a third. Crashed runs are included in those numbers, so some of the rise is the crash itself.

At 150 ms 4-torque fails too (3/15). It is more tolerant, not immune.

### 5.2 What if the controllers know the delay?

The wrapper ([controllers/delay.py](../controllers/delay.py)) keeps the commands already sent, replays them from the old state through the 4-torque MPPI's car model, and hands the controller the predicted current state. The controller itself is unchanged and was not retuned.

Correct friction, median gap (finished):

| | 0 ms | 100 ms ignoring | 100 ms predicting | 150 ms predicting |
|---|---|---|---|---|
| Pure pursuit | 18% (5/5) | 0/5 | 18% (5/5) | 71% (2/5) |
| MPCC | 31% (5/5) | 0/5 | 31% (5/5) | 31% (5/5) |
| MPPI 1-torque | 19% (15/15) | 0/15 | 19% (15/15) | 19% (15/15) |
| MPPI 4-torque | 37% (15/15) | 57% (14/15) | 39% (15/15) | 44% (15/15) |

- **The ranking flips.** Once delay is handled, 1-torque is the best online planner under delay. 4-torque's advantage was tolerance to a problem we can mostly remove.
- **Why it works so well here:** no noise, exactly known delay, good model. The prediction was within 2 mm after 100 ms in a spot check, against 1.7 to 2.0 m with no prediction. A real car will be worse.
- **Correctness check:** with the true car as predictor, a delayed run matches the zero-delay run exactly.

**With 10% less grip than assumed:**
- Both MPPIs still finish 15/15 at every delay, at 45 to 63%. At 100 ms without prediction they finished 0/15 and 7/15.
- MPCC is unreliable: 2/5, 4/5 and 2/5. It was already 3/5 with no delay.
- Pure pursuit is 0/5, as it was with no delay.

So prediction removes the delay problem and leaves the friction problem.

### 5.3 Strength of evidence

- Strong for this simulator: the 0/15 against 12 to 15/15 split, and the recovery with prediction.
- Weak: MPCC and pure pursuit have 5 runs per cell. 2/5 against 4/5 means little.
- The 15 MPPI runs are 5 tracks times 3 seeds, so they are not 15 independent tracks.
- The experiment was designed **after** seeing the earlier delay result. Say so if asked.

## 6. Script (rehearse with a timer)

**1. Context.** Formula SAE is a competition where students build and race a car. In the driverless class, nobody is in it, and the track is marked only by cones. This project is for Penn Electric Racing's next car, which has one motor per wheel.

**2. Events.** There are four driving events. Acceleration is a 75 meter straight, so it's about traction. Skidpad is a figure eight, which tests steady cornering. Autocross is one lap with no warm-up, and trackdrive is ten laps. I focus on trackdrive, where each cone costs two seconds and leaving the track costs ten.

**3. Problem.** The goal is the lowest time including penalties. Twenty times a second, the controller picks steering and four wheel torques. Two things go wrong. The real grip, mu, isn't what the controller assumes. And the state it sees is old by tau. A winning team reported about 300 milliseconds. So which controller loses the least time, and when does that change?

**4. Dynamics.** The simulated car has four wheels, each with its own load, slip and force. The key limit is the tire. Braking and cornering share the same grip, and that grip depends on the load. Different torques left and right also turn the car, which is torque vectoring. The controllers plan with simpler models.

**5. Setup.** Every controller sees the state through a delay and sends steering and four torques to the simulated car. Everyone gets the same tuning budget, 150 CMA-ES candidates, and is tested on unseen tracks. The solvers, CMA-ES and JAX are third party. I used Claude Code for code, experiments, figures and slides. [Say here what you decided and checked yourself.]

**6. Assumptions.** Before solving anything, I fix what the controllers get. They see the true state, only delayed, and the delay is a whole number of 50 millisecond ticks. The map is known, but the online planners only use the next 20 meters, which I assume is the reliable cone range. The track is flat and 3 meters wide, and the controllers plan with a constant grip guess.

**7. Baselines.** Pure pursuit doesn't optimize anything online. It steers toward a point ahead and follows a speed profile from curvature and grip. TV-LQR solves the minimum-time lap offline, then an LQR around that lap gives a feedback gain for each point.

**8. MPCC.** Every 50 milliseconds MPCC minimizes the time to cover the next 20 meters, subject to the car model, the cones, each axle's friction limit and the motor limits. It must end slow enough to brake for what it can't see. It solves for 20 input rates, with one SQP step per tick.

**9. MPPI.** MPPI samples 1024 noisy versions of its last plan, simulates each for one second, and scores progress minus penalties. The weighted average becomes the new plan. The 1-torque version plans one drive force, and the 4-torque version plans each wheel on a four-wheel model.

**10. No delay, trackdrive.** This is time lost against the best possible lap over 10 laps. I expected MPCC to win, and it didn't. It loses 32 percent, and one-torque MPPI loses 19. TV-LQR is best at 2 percent, but it follows a lap computed in advance.

**11. Delay, trackdrive.** Going right is more delay, and going down is less grip. At 100 milliseconds with correct grip, almost everything crashes. The exception is four-torque MPPI, which finishes 14 of 15.

**12. Why.** Swapping tuned weights changes nothing: one-torque still never finishes, four-torque still does. Removing torque vectoring still finishes most runs but doubles cone hits. So it's the four-wheel planner, though I can't yet say which part of it.

**13. Telling the controller about the delay.** The controller sees the state from n ticks ago, but it remembers the n commands it sent since then. It replays them through the four-torque MPPI's car model to predict the current state, and plans from there. Nothing in the controller changes. This assumes the delay is known exactly. With the true car as the model, the delayed run matches the zero-delay run exactly, which checks the code.

**14. Result.** With correct grip, every controller is back to about its no-delay time. With ten percent less grip, only the MPPIs finish every run.

**15. What worked and didn't.** Offline planning with tracking worked best, and delay prediction was cheap. MPCC only beat MPPI on the skidpad. Limits are simulation, perfect state and known delay. Next is online friction estimation, live perception, then the real car.

**16. Conclusions.** MPCC wasn't the best online planner here. Delay mattered more than which controller we picked. Predicting it brought everyone back, and wrong grip is what remains. So compensate for delay first, then choose the controller.

**Timing.** About 790 words, roughly 5.5 minutes, so it is over. Cut first: say one sentence each for slides 7 to 9 and point at the equations, and merge 14 into 13 and 15 into 16. Tuned values are now on a backup slide.

## 7. Likely questions

**Is this really MPCC?** It is a minimum-time version in path coordinates with a 20 m horizon. Liniger's MPCC has a virtual progress state with contouring and lag costs. Both trade progress against staying on track over a receding horizon.

**Why does MPCC lose?** The evidence points to one damped solver step per tick, which leaves the plan under-converged, so it accelerates gently. More iterations were allowed in tuning, but the tuner chose one. A longer look-ahead was worse on the tuning tracks.

**Does this prove MPPI is better than MPCC?** No. It holds for these implementations, this budget and this simulator.

**Why does pure pursuit do so well?** With perfect state and a known map, a tuned speed profile is close to the limit. It has no margin for error: at 50 ms delay or 10% less grip it goes 0/5.

**Why 4-torque if 1-torque is faster?** With delay handled, I would start with 1-torque on these tracks. But 1-torque crashed on all 3 seeds of the real endurance lap, where 4-torque ran 64.1 s against a driver's 65.0 s. With 20% less grip and no delay, 4-torque also finishes more (7/15 against 3/15).

**Does torque vectoring help?** Yes for MPCC (31% and 5/5, against 37% and 3/5 without). For MPPI it cuts cone hits under delay.

**Is your predictor fair if it uses the double-track model?** It is the same for every controller, and it uses only nominal parameters. But MPCC and 1-torque then benefit from a better model than they plan with.

**What if the delay is unknown or varies?** Not tested. The wrapper assumes a constant, known number of ticks. On a car you would timestamp the measurements.

**How is this different from Kalaria et al.?** Same idea of shifting the state forward using past commands. They also add robustness to uncertainty, which I did not.

**Does it run in real time?** 99th-percentile solve times are 11 ms (MPCC), 13 ms and 23 ms (MPPI), inside 50 ms on one CPU core. The predictor's own time was not measured.

**Why not test TV-LQR under delay?** It was the offline reference for what is possible. Testing it is a fair next step.

**How do you know the simulator is right?** I don't, fully. It uses PER parameters and was compared with PER's lap simulator. Our optimum is about 11% faster on the same line. Yaw inertia and tire shape are estimates.

**Is this a real event in the US?** The 2026 [Formula SAE Driverless Supplement](https://www.fsaeonline.com/cdsweb/gen/DownloadDocument.aspx?DocumentID=cdd0c30e-662c-4c1a-b8a7-512b4e86f8ab) has acceleration, skidpad and a one-lap autocross. Trackdrive (10 laps), the format of our main test, was **not run in 2026** but is expected in future years. The supplement also gives the 3 m minimum width and the 2 s and 10 s penalties.

## 8. Traps

- Do not say trackdrive was a 2026 Formula SAE event.
- Do not say the EKF or cone detector was used in the results.
- Do not say MPCC uses the least-squares torque allocator. It is off, and a direct load-based split is used.
- Do not say 1-torque MPPI has a yaw moment.
- Do not say a longer look-ahead would fix the time loss.
- Do not say "MPCC never wins". It wins the skidpad among online planners (5.20 s).
- The poster's system diagram and the Dec 1 report show or describe the EKF, cones and allocator as part of the loop. If asked, say they were built but bypassed in the reported runs.

**Check yourself:** without looking, explain why swapping the weights was a necessary test before saying anything about the model. Then try this open question. Which single experiment would separate "the double-track model predicts better" from "it just drives more carefully"?
