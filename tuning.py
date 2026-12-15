"""CMA-ES tuning, equal budget per controller, on the tuning tracks only (Trackdrive; Acceleration for the PI).

Objective: mean over tuning tracks of (time with penalties) / t_opt for `laps` laps from a standing start
(lap 2 is flying, where MPCC used to fail). DNF scores 5.0, worse than any finish. Parameters live in [0, 1]
(log scale for weights). Checkpointed every generation: rerun the same command to resume.

    python tuning.py --ctrl mpcc            # full budget: pop 10 x 15 generations = 150 candidates
    python tuning.py --ctrl mpcc --smoke    # pop 4, 1 generation, 2 tracks, 1 lap: plumbing check
"""
import os

# one thread per worker: workers run in parallel, and XLA/BLAS thread pools would fight over the cores.
# Set before numpy/jax load (workers start with "spawn", re-importing this module first).
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import pickle  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

OUT = Path(__file__).parent / "results" / "tuning"
PRIOR = OUT.parent / "placeholder_car" / "tuning"   # warm start: placeholder-car optimum (same for every controller)
DNF_SCORE = 5.0   # above any finish: a finished run with many cones can reach 3x t_opt

# name, low, high, log scale, default (the hand-set values from weeks 1-5)
SPACES = {
    "baseline": [("lookahead", 1.0, 6.0, False, 2.5), ("la_gain", 0.05, 0.5, False, 0.25),
                 ("safety", 0.6, 1.0, False, 0.8), ("kp", 0.05, 2.0, True, 0.3), ("ki", 0.01, 1.0, True, 0.1),
                 ("preview", 0.0, 0.8, False, 0.3)],
    "mpcc": [("grip", 0.8, 1.0, False, 0.95), ("margin", 0.05, 0.4, False, 0.25),
             ("w_steer", 1e-2, 1e1, True, 1.0), ("w_fx", 1e-5, 1e-1, True, 1e-3), ("w_mz", 1e-4, 1.0, True, 1e-2),
             ("iters", 0.51, 3.49, False, 1.0), ("lm", 1e-3, 1e-1, True, 1e-2)],   # week 7: iters rounds to 1-3
    "mppi_st": [("grip", 0.8, 1.0, False, 0.95), ("margin", 0.05, 0.4, False, 0.25),
                ("lam", 5e-3, 0.3, True, 0.03), ("w_prog", 5.0, 200.0, True, 30.0),
                ("w_fric", 1e2, 1e4, True, 1e3), ("w_du", 1e-3, 1.0, True, 0.05),
                ("sig_steer", 0.01, 0.15, True, 0.05), ("sig_force", 50.0, 800.0, True, 150.0),
                ("tail", 0.0, 2.0, False, 0.0)],   # week 7: value of end speed [s]
    "mppi_dt": [("grip", 0.8, 1.0, False, 0.95), ("margin", 0.05, 0.4, False, 0.25),
                ("lam", 5e-3, 0.3, True, 0.03), ("w_prog", 5.0, 200.0, True, 30.0),
                ("w_fric", 1e2, 1e4, True, 1e3), ("w_du", 1e-3, 1.0, True, 0.05),
                ("sig_steer", 0.01, 0.15, True, 0.05), ("sig_force", 5.0, 80.0, True, 15.0),
                ("tail", 0.0, 2.0, False, 0.0)],   # week 7: value of end speed [s]
    "tvlqr": [("q_n", 10.0, 1e3, True, 100.0), ("q_xi", 50.0, 2e3, True, 400.0), ("q_vy", 0.4, 40.0, True, 4.0),
              ("q_r", 2.5, 250.0, True, 25.0), ("r_delta", 100.0, 1e4, True, 1000.0)],
    "accel_pi": [("kp", 0.5, 20.0, True, 4.0), ("ki", 4.0, 200.0, True, 40.0), ("s_ref", 0.05, 0.4, False, 0.23)],
}


def decode(name, x):
    out = {}
    for (k, lo, hi, log, _), v in zip(SPACES[name], np.clip(x, 0, 1)):
        out[k] = float(lo * (hi / lo) ** v if log else lo + v * (hi - lo))
    return out


def encode(name, params):
    x = []
    for k, lo, hi, log, _ in SPACES[name]:
        v = params[k]
        x.append(np.log(v / lo) / np.log(hi / lo) if log else (v - lo) / (hi - lo))
    return np.array(x)


def defaults(name):
    return {k: d for k, _, _, _, d in SPACES[name]}


def tuned(name):
    """Best known parameters: this car's tuning run, else the placeholder-car tuning, else the defaults."""
    for f in (OUT / f"{name}.json", PRIOR / f"{name}.json"):
        if f.exists():
            return {**defaults(name), **json.loads(f.read_text())["params"]}
    return defaults(name)


def make(name, prm, tr, seed=0):
    """Controller instance from decoded parameters. Returns (controller, x0 or None)."""
    from config import CONE_RANGE, LOOKAHEAD
    L = LOOKAHEAD["trackdrive"]
    if name == "baseline":
        from controllers.baseline import PurePursuit
        kv = min(prm["la_gain"], (CONE_RANGE - prm["lookahead"]) / 32.0)   # look-ahead <= R up to 32 m/s
        return PurePursuit(tr, lookahead=prm["lookahead"], la_gain=kv, safety=prm["safety"], kp=prm["kp"],
                           ki=prm["ki"], preview=prm["preview"]), None
    if name == "mpcc":
        from controllers.mpcc import MPCC
        return MPCC(tr, lookahead=L, grip=prm["grip"], margin=prm["margin"], tv=prm.get("tv", True),
                    w_rate=(prm["w_steer"], prm["w_fx"], prm["w_mz"]), iters=int(round(prm.get("iters", 1))),
                    lm=prm.get("lm", 1e-2)), None
    if name.startswith("mppi"):
        from controllers.mppi import MPPI
        v = name.split("_")[1]
        sig = [prm["sig_steer"], prm["sig_force"]] if v == "st" else [prm["sig_steer"], *[prm["sig_force"]] * 4]
        return MPPI(tr, v, lookahead=L, grip=prm["grip"], margin=prm["margin"], lam=prm["lam"], sigma=sig,
                    seed=seed, w=(prm["w_prog"], 1e3, prm["w_fric"], prm["w_du"], 10.0), tail=prm.get("tail", 0.0)), None
    if name == "tvlqr":
        import controllers.tvlqr as T
        from reference import reference
        ref = reference(tr.seed, standing=False, margin=T.MARGIN)
        Q = T.Q.copy()
        Q[0, 0], Q[1, 1], Q[3, 3], Q[4, 4] = prm["q_n"], prm["q_xi"], prm["q_vy"], prm["q_r"]
        R = T.R.copy()
        R[0, 0] = prm["r_delta"]
        c = T.TVLQR(tr, ref, Q=Q, R=R)
        return c, c.x0()   # tracks the flying-lap optimum: flying start
    raise ValueError(name)


def t_opt(seed, laps, flying_start=False):
    from reference import reference
    t_fly = float(reference(seed, standing=False)["t_lap"])
    t_st = t_fly if flying_start else float(reference(seed)["t_lap"])
    return t_st + (laps - 1) * t_fly


def evaluate(job):
    """One (controller, parameters, track) evaluation; returns normalized time (DNF = DNF_SCORE)."""
    name, prm, seed, laps = job
    if name == "accel_pi":
        from controllers.value_iteration import FullTorquePI, accel_run
        t, _ = accel_run(FullTorquePI(**prm))
        return DNF_SCORE if t is None else t / 3.5          # ~ the VI policy's time, for scale only
    from harness import run
    from scoring import score
    from tracks import generate
    tr = generate(seed)
    tr.seed = seed
    c, x0 = make(name, prm, tr)
    r = run(c, tr, laps=laps, t_max=60.0 * laps, x0=x0)
    sc = score(r, tr)
    if not r["finished"]:
        return DNF_SCORE
    return sc["time"] / t_opt(seed, laps, flying_start=x0 is not None)


def tune(name, pop=10, gens=15, workers=None, laps=2, seeds=None, tag=""):
    import cma
    from tracks import TUNING_SEEDS
    seeds = list(TUNING_SEEDS if seeds is None else seeds)
    if name == "accel_pi":
        seeds = [None]                                     # one straight; deterministic
    else:
        for s in seeds:                                    # solve references in the parent: no cache races
            t_opt(s, laps)
            if name == "tvlqr":
                import controllers.tvlqr as T
                from reference import reference
                reference(s, standing=False, margin=T.MARGIN)
    OUT.mkdir(parents=True, exist_ok=True)
    ck, log = OUT / f"{name}{tag}.pkl", OUT / f"{name}{tag}.csv"
    if ck.exists():
        es = pickle.loads(ck.read_bytes())
        print(f"{name}: resuming at generation {es.countiter}", flush=True)
    else:
        prior = PRIOR / f"{name}.json"
        x0 = {**defaults(name), **json.loads(prior.read_text())["params"]} if prior.exists() else defaults(name)
        print(f"{name}: CMA-ES starts from {'the placeholder-car optimum' if prior.exists() else 'defaults'}", flush=True)
        es = cma.CMAEvolutionStrategy(np.clip(encode(name, x0), 0.0, 1.0), 0.2,
                                      {"bounds": [0, 1], "popsize": pop, "seed": 1, "verbose": -9})
        with open(log, "w", newline="") as f:
            csv.writer(f).writerow(["gen", "cand", *[k for k, *_ in SPACES[name]], *[f"track{s}" for s in seeds],
                                    "objective"])
    workers = workers or max(1, (os.cpu_count() or 2) - 2)
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
        while es.countiter < gens:
            t0 = time.perf_counter()
            X = es.ask()
            P = [decode(name, x) for x in X]
            jobs = [(name, p, s, laps) for p in P for s in seeds]
            res = np.array(list(pool.map(evaluate, jobs))).reshape(len(P), len(seeds))
            J = res.mean(1)
            es.tell(X, J.tolist())
            with open(log, "a", newline="") as f:
                w = csv.writer(f)
                for i, (p, r) in enumerate(zip(P, res)):
                    w.writerow([es.countiter, i, *p.values(), *r, J[i]])
            ck.write_bytes(pickle.dumps(es))
            best = decode(name, es.result.xbest)
            (OUT / f"{name}{tag}.json").write_text(json.dumps(
                {"params": best, "objective": float(es.result.fbest), "generations": es.countiter,
                 "evaluations": int(es.result.evaluations), "laps": laps, "tracks": seeds}, indent=1))
            print(f"{name}: gen {es.countiter}/{gens}  best {es.result.fbest:.4f}  gen-mean {J.mean():.4f}  "
                  f"DNFs {int((res == DNF_SCORE).sum())}/{res.size}  {time.perf_counter() - t0:.0f} s", flush=True)
    return decode(name, es.result.xbest), float(es.result.fbest)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctrl", required=True, choices=list(SPACES))
    ap.add_argument("--pop", type=int, default=10)
    ap.add_argument("--gens", type=int, default=15)
    ap.add_argument("--laps", type=int, default=2)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--smoke", action="store_true", help="pop 4, 1 generation, 2 tracks, 1 lap; writes *_smoke.*")
    a = ap.parse_args()
    if a.smoke:
        best, f = tune(a.ctrl, pop=4, gens=1, workers=a.workers or 4, laps=1, seeds=[0, 1], tag="_smoke")
    else:
        best, f = tune(a.ctrl, a.pop, a.gens, a.workers, a.laps)
    # the best parameters must rebuild a working controller
    back = decode(a.ctrl, encode(a.ctrl, best))
    assert all(np.isclose(back[k], v) for k, v in best.items())
    print(f"{a.ctrl}: best objective {f:.4f}, params {json.dumps(best)}")
