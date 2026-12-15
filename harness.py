"""Closed loop: plant -> sensors -> (delay) -> controller -> (delay) -> plant.

obs = {"x": true state or EKF estimate (12-vector), "cones": car-frame detections (M, 3) or None}
"""
from collections import deque
import time

import numpy as np

import plant
from config import CAR, DT_CTRL
from tracks import DS, project


def run(controller, tr, p=CAR, obs_delay=0.0, act_delay=0.0, t_max=120.0, laps=1,
        sensing="truth", estimator="truth", seed=0, x0=None, p_model=None):
    """x0: start state (flying start); default is standing at the track start.
    p: the true car (plant). p_model: what the estimator believes (E2 friction mismatch); default p."""
    from ekf import EKF
    from perception import ConeSensor, imu, wheel_speeds

    rng = np.random.default_rng(seed)
    x = plant.init_state(*tr.xy[0], tr.psi[0], 0.0, p) if x0 is None else plant.jnp.asarray(x0, float)
    sensor = ConeSensor(tr, rng) if sensing == "cones" else None
    ekf = EKF(np.asarray(x), p if p_model is None else p_model) if estimator == "ekf" else None

    def observe(x_np, u):
        x_obs = x_np if ekf is None else ekf.step(imu(x_np, u, rng, p), wheel_speeds(x_np, rng, p), u[0])
        return {"x": x_obs, "cones": None if sensor is None else sensor.detect(x_np)}

    n_o, n_a = round(obs_delay / DT_CTRL), round(act_delay / DT_CTRL)
    obs_q = deque([observe(np.asarray(x), np.zeros(5))] * (n_o + 1), maxlen=n_o + 1)
    act_q = deque([np.zeros(5)] * (n_a + 1), maxlen=n_a + 1)
    L, i, prog = tr.length, 0, 0.0
    xs, us, finished, lap_time = [], [], False, None
    for k in range(int(t_max / DT_CTRL)):
        u = np.asarray(controller.step(obs_q[0]), dtype=float)
        act_q.append(u)
        x, sub = plant.step(x, act_q[0], p)
        xs.append(np.asarray(sub[9::10]))
        us.append(u)
        x_np = np.asarray(x)
        obs_q.append(observe(x_np, act_q[0]))
        j, n = project(tr, x_np[:2], i)
        prog += ((j - i) * DS + L / 2) % L - L / 2   # wrapped progress
        i = j
        if abs(n) > tr.width / 2 + 2.0 or not np.isfinite(x_np).all():
            break   # left the track for good: DNF
        if prog >= laps * L:
            finished, lap_time = True, (k + 1) * DT_CTRL
            break
    return dict(x=np.concatenate(xs), u=np.array(us), finished=finished, lap_time=lap_time)


if __name__ == "__main__":
    from controllers.baseline import PurePursuit
    from scoring import score
    from tracks import TUNING_SEEDS, generate

    plant.step(plant.init_state(0, 0, 0), np.zeros(5))   # JIT warm-up, not timed
    for seed in TUNING_SEEDS:
        tr = generate(seed)
        for name, kw, ctrl in [("map + truth  ", {}, PurePursuit(tr)),
                               ("cones + EKF  ", dict(sensing="cones", estimator="ekf"), PurePursuit(None))]:
            t0 = time.perf_counter()
            r = run(ctrl, tr, seed=seed, **kw)
            res = score(r, tr)
            print(f"seed {seed} {name}: lap {res['lap_time']}  cones {res['cones_hit']}  off {res['off_course']}"
                  f"  margin {res['min_edge_margin']:+.2f}  wall {time.perf_counter() - t0:.2f} s")
            assert res["finished"], f"baseline DNF on tuning track {seed} ({name.strip()})"
    r = run(PurePursuit(tr), tr, obs_delay=0.1, act_delay=0.05)   # latency path runs
    print(f"seed {seed} map + truth, 150 ms latency: finished={r['finished']}")
    print("harness OK")
