"""Validation on PER's real tracks (never tuned on) with the PER car: endurance (a GPS lap of the driver's line)
and skidpad, plus acceleration. References: our minimum-time optimum, SuboptimumG's quasi-steady-state lap sim
(PER's own tool, data/per/lapsim.json), the real driver's endurance lap, FSAE best times.

    python experiments/validate.py [--smoke]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import tuning  # noqa: E402  (single-thread env first)

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import os  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "validate"
TRACKS = ("per_endurance", "per_skidpad", "per_skidpad_cw")   # skidpad: left (CCW) and right (CW) circle
CTRLS = ["baseline", "mpcc", "mppi_st", "mppi_dt", "tvlqr"]
FIELDS = ["controller", "track", "seed", "finished", "last_lap", "total", "penalized", "t_opt", "gap_pct", "cones",
          "off_course"]


def prep(name):
    from controllers.tvlqr import MARGIN
    from reference import reference
    reference(name)
    reference(name, standing=False)
    reference(name, standing=False, margin=MARGIN)
    return name


def lap_times(r, tr):
    """Time of each completed lap, from track progress unwrapped over the 10 ms states."""
    from tracks import DS, project
    N, L = len(tr.xy), tr.length
    i, prog, out, k_prev = 0, 0.0, [], 0
    for k, xy in enumerate(r["x"][:, :2]):
        j, _ = project(tr, xy, i)
        prog += ((j - i) * DS + L / 2) % L - L / 2
        i = j
        if prog >= (len(out) + 1) * L:
            out.append((k - k_prev) * 0.01)
            k_prev = k
    return out


def job(a):
    name, track, seed, laps = a
    from harness import run
    from scoring import score
    from tracks import generate
    tr = generate(track)
    tr.seed = track
    c, x0 = tuning.make(name, tuning.tuned(name), tr, seed=seed)
    r = run(c, tr, laps=laps, t_max=150.0 * laps, x0=x0)
    to = tuning.t_opt(track, laps, flying_start=x0 is not None)
    sc = score(r, tr, t_opt=to)
    lt = lap_times(r, tr) if r["finished"] else []
    np.savez(OUT / f"trace_{name}_{track}_{seed}.npz", x=r["x"][::10])
    return dict(controller=name, track=track, seed=seed, finished=r["finished"], last_lap=lt[-1] if lt else None,
                total=r["lap_time"], penalized=sc.get("time"), t_opt=to, gap_pct=sc.get("gap_pct"),
                cones=sc["cones_hit"], off_course=sc["off_course"])


def summary(rows, refs, lap, accel):
    L = ["# Validation on PER's real tracks (PER car)\n",
         "## Model check: optimum vs SuboptimumG (same car, same track)",
         "| track | our optimum, flying | SuboptimumG lapsim | difference |", "|---|---|---|---|"]
    for t, key in (("per_endurance", "endurance_flying"), ("per_skidpad", "skidpad"), ("per_skidpad_cw", "skidpad")):
        L.append(f"| {t} | {refs[t]:.2f} s | {lap[key]:.2f} s | {100 * (refs[t] / lap[key] - 1):+.1f}% |")
    L += [f"\nEndurance: SuboptimumG with the {lap['speed_limit']} m/s endurance speed limit "
          f"{lap['endurance_flying_speed_limit']:.2f} s; real driver {lap['real_endurance_lap']:.2f} s "
          f"({lap['real_endurance_log']}).", ""]
    for t in TRACKS:
        L += [f"## {t}: last (flying) lap", "| controller | finished | median last lap | vs optimum | "
              "vs SuboptimumG | vs real driver | mean cones | mean off-course |", "|---|---|---|---|---|---|---|---|"]
        ref_s = lap["endurance_flying"] if t == "per_endurance" else lap["skidpad"]
        for c in CTRLS:
            rs = [r for r in rows if r["controller"] == c and r["track"] == t]
            if not rs:
                continue
            ll = [r["last_lap"] for r in rs if r["last_lap"]]
            m = np.median(ll) if ll else np.nan
            drv = f"{100 * (m / lap['real_endurance_lap'] - 1):+.1f}%" if t == "per_endurance" else "-"
            L.append(f"| {c} | {sum(r['finished'] for r in rs)}/{len(rs)} | {m:.2f} s | "
                     f"{100 * (m / refs[t] - 1):+.1f}% | {100 * (m / ref_s - 1):+.1f}% | {drv} | "
                     f"{np.mean([r['cones'] for r in rs]):.1f} | {np.mean([r['off_course'] for r in rs]):.1f} |")
        L.append("")
    # FSAE skidpad: one timed right and one timed left circle, averaged (the figure-8 transition is not timed)
    L += ["## Skidpad, FSAE scoring (mean of left and right flying circle)",
          "| controller | left | right | mean | vs optimum | vs SuboptimumG | vs FSAE best |", "|---|---|---|---|---|---|---|"]
    opt = (refs["per_skidpad"] + refs["per_skidpad_cw"]) / 2
    for c in CTRLS:
        side = []
        for t in ("per_skidpad", "per_skidpad_cw"):
            ll = [r["last_lap"] for r in rows if r["controller"] == c and r["track"] == t and r["last_lap"]]
            side.append(np.median(ll) if ll else np.nan)
        m = np.mean(side)
        L.append(f"| {c} | {side[0]:.2f} s | {side[1]:.2f} s | {m:.2f} s | {100 * (m / opt - 1):+.1f}% | "
                 f"{100 * (m / lap['skidpad'] - 1):+.1f}% | {100 * (m / lap['fsae_best_skidpad'] - 1):+.1f}% |")
    L.append(f"\nOptimum {opt:.2f} s, SuboptimumG {lap['skidpad']:.2f} s, FSAE best {lap['fsae_best_skidpad']:.3f} s.\n")
    if accel:
        L += ["## Acceleration (75 m)", "| controller | time | vs SuboptimumG | vs FSAE best |", "|---|---|---|---|"]
        for a in accel:
            L.append(f"| {a['controller']} | {a['time']:.3f} s | {100 * (a['time'] / lap['accel'] - 1):+.1f}% | "
                     f"{100 * (a['time'] / lap['fsae_best_accel'] - 1):+.1f}% |")
        L.append(f"\nSuboptimumG {lap['accel']:.3f} s, FSAE best {lap['fsae_best_accel']:.3f} s.")
    return "\n".join(L) + "\n"


def figure(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from reference import reference
    from tracks import DS, generate, project
    tr = generate("per_endurance")
    ref = reference("per_endurance", standing=False)
    fig, ax = plt.subplots(figsize=(13, 4))
    ax.plot(ref["s"], ref["v"], "k", lw=1.2, label="optimum (flying)")
    for c in CTRLS:
        f = OUT / f"trace_{c}_per_endurance_0.npz"
        if not f.exists():
            continue
        X = np.load(f)["x"]                                    # 0.1 s samples
        i, s = None, []
        for xy in X[:, :2]:
            i, _ = project(tr, xy, i)
            s.append(i * DS)
        s, v = np.array(s), X[:, 3]
        wraps = np.flatnonzero(np.diff(s) < -tr.length / 2)     # plot the last lap only
        k = wraps[-1] + 1 if wraps.size else 0
        ax.plot(s[k:], v[k:], lw=0.8, label=c)
    ax.set_xlabel("s [m]")
    ax.set_ylabel("v [m/s]")
    ax.legend(fontsize=7, ncol=3)
    fig.tight_layout()
    fig.savefig(OUT / "speed_endurance.png", dpi=120)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="1 lap, seed 0, no acceleration")
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    laps = 1 if a.smoke else 3
    lap = json.loads((ROOT / "data" / "per" / "lapsim.json").read_text())
    workers = a.workers or max(1, (os.cpu_count() or 2) - 2)
    jobs = [(c, t, s, laps) for c in CTRLS for t in TRACKS
            for s in ((0,) if a.smoke or not c.startswith("mppi") else (0, 1, 2))]
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
        list(pool.map(prep, TRACKS))
        rows = []
        for r in pool.map(job, jobs):
            rows.append(r)
            print(f"{r['controller']:9s} {r['track']} seed {r['seed']}: finished {r['finished']}, last lap "
                  f"{r['last_lap']}, cones {r['cones']}, off {r['off_course']}", flush=True)
    tag = "_smoke" if a.smoke else ""
    with open(OUT / f"runs{tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    from reference import reference
    refs = {t: float(reference(t, standing=False)["t_lap"]) for t in TRACKS}
    accel = None
    if not a.smoke:
        from e1 import acceleration
        accel = acceleration(True)
    md = summary(rows, refs, lap, accel)
    (OUT / f"summary{tag}.md").write_text(md)
    figure(rows)
    print(md)
