"""E4 (added after E2 was seen): why does 4-torque MPPI tolerate delay, and what if the controllers know the delay?

Part "why": nominal friction, MPPI variants that separate yaw authority, tuned weights and prediction model.
Part "aware": E2's controllers behind controllers/delay.py (the delay is known), at three friction ratios.
Same 5 test tracks, 2 laps, seeds and tuned weights as E2. No retuning. Unaware numbers: results/e2/runs.csv.

    python experiments/e4_delay.py [--smoke]
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import tuning  # noqa: E402  (single-thread env first)

import argparse  # noqa: E402
import csv  # noqa: E402
import multiprocessing as mp  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e2 import CTRLS, t_opt  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "results" / "e4"
# label: (base controller, weights taken from, left/right torques tied)
WHY = {"mppi_st": ("mppi_st", "mppi_st", False), "mppi_dt": ("mppi_dt", "mppi_dt", False),   # = E2, rerun with metrics
       "st_dtw": ("mppi_st", "mppi_dt", False), "dt_stw": ("mppi_dt", "mppi_st", False),
       "tied": ("mppi_dt", "mppi_dt", True), "tied_stw": ("mppi_dt", "mppi_st", True)}
FIELDS = ["part", "controller", "track", "ratio", "latency", "seed", "finished", "time", "penalized", "t_opt", "gap_pct",
          "cones", "off_course", "v_mean", "steer_rate_rms", "yaw_rate_rms", "ay_rms", "t_end"]


def job(a):
    part, label, seed, ratio, lat, cs, laps = a
    from config import CAR, DT_CTRL
    from controllers.delay import Predict
    from harness import run
    from scoring import score
    from tracks import generate
    tr = generate(seed)
    tr.seed = seed
    if part == "why":
        base, weights, tied = WHY[label]
        # force noise keeps the controller's own scale: N on the car (1-torque) vs Nm per wheel (4-torque)
        prm = {**tuning.tuned(weights), "sig_force": tuning.tuned(base)["sig_force"]}
        c, x0 = tuning.make(base, prm, tr, seed=cs)
        if tied:
            c.variant = "dt_tied"
    else:
        base, over = next((b, o) for lab, b, o in CTRLS if lab == label)
        c, x0 = tuning.make(base, {**tuning.tuned(base), **over}, tr, seed=cs)
        c = Predict(c, round(lat / DT_CTRL))
    p_true = CAR._replace(mu=ratio * CAR.mu)
    r = run(c, tr, p=p_true, p_model=CAR, obs_delay=lat, laps=laps, t_max=60.0 * laps, x0=x0)
    to = t_opt(seed, p_true.mu, laps)
    sc = score(r, tr, t_opt=to)
    X, U = r["x"], r["u"]
    rms = lambda v: float(np.sqrt(np.mean(v**2)))   # noqa: E731
    return dict(part=part, controller=label, track=seed, ratio=ratio, latency=lat, seed=cs, finished=r["finished"],
                time=r["lap_time"], penalized=sc.get("time"), t_opt=to,
                gap_pct=sc.get("gap_pct") if r["finished"] else None, cones=sc["cones_hit"],
                off_course=sc["off_course"], v_mean=float(X[:, 3].mean()),
                steer_rate_rms=rms(np.diff(U[:, 0]) / DT_CTRL), yaw_rate_rms=rms(X[:, 5]), ay_rms=rms(X[:, 11]),
                t_end=len(U) * DT_CTRL)


def jobs(smoke):
    from tracks import TEST_SEEDS
    seeds, laps = (TEST_SEEDS[:1], 2) if smoke else (TEST_SEEDS[:5], 2)
    n_cs = 1 if smoke else 3
    lats = [0.0, 0.10] if smoke else [0.0, 0.05, 0.10, 0.15]
    J = [("why", lab, s, 1.0, L, cs, laps) for lab in WHY for L in lats for s in seeds for cs in range(n_cs)]
    J += [("aware", lab, s, q, L, cs, laps) for lab, base, _ in CTRLS for q in ([1.0] if smoke else [0.9, 1.0, 1.1])
          for L in lats if L > 0 for s in seeds for cs in range(n_cs if base.startswith("mppi") else 1)]
    return J


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    J = jobs(a.smoke)
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as pool, \
            open(OUT / f"runs{'_smoke' if a.smoke else ''}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        for i, fut in enumerate(as_completed([pool.submit(job, j) for j in J])):
            r = fut.result()
            w.writerow(r)
            f.flush()
            if i % 25 == 0 or a.smoke:
                print(f"{i + 1}/{len(J)} {r['part']} {r['controller']} track {r['track']} ratio {r['ratio']} latency "
                      f"{r['latency']}: finished {r['finished']} gap {r['gap_pct']} cones {r['cones']}", flush=True)
    print("E4 DONE", flush=True)
