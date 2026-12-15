"""Week 7 diagnosis: where do the tuned predictive controllers lose ~30% to the optimum? Tuning tracks only.

Variants per controller (week-6 tuned params, 2 laps from a standing start):
  base    as tuned
  oracle  terminal speed bound (baseline: target speed) from the optimum's own speed profile -- not a legal
          controller, only shows whether the map speed profile is the bottleneck
  L30/L40 longer look-ahead (diagnostic only; L stays frozen at R)
Lap-2 (flying) time lost vs the flying optimum is split into corners (R < 30 m) and straights.

    python experiments/diagnose.py [--tracks 0 1 2 3 4] [--variants base oracle L30 L40]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import tuning  # noqa: E402  (single-thread env first)

import argparse  # noqa: E402
import csv  # noqa: E402
import multiprocessing as mp  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "results" / "diagnose"
CTRLS = ["baseline", "mpcc", "mppi_st", "mppi_dt"]
R_CORNER = 30.0


def v_opt_on_grid(tr, ref):
    return np.interp(tr.s, ref["s"], ref["v"], period=tr.length)


def lap2(r, tr):
    """Per centerline index: time spent and mean speed on lap 2 (from the 10 ms states)."""
    from tracks import DS, project
    X = r["x"]
    N, L = len(tr.xy), tr.length
    i, prog, idx = 0, 0.0, []
    for xy in X[:, :2]:
        j, _ = project(tr, xy, i)
        prog += ((j - i) * DS + L / 2) % L - L / 2
        i = j
        idx.append((j, prog))
    idx = np.array(idx)
    m = (idx[:, 1] >= L) & (idx[:, 1] < 2 * L)
    t = np.bincount(idx[m, 0].astype(int), minlength=N) * 0.01
    v = np.bincount(idx[m, 0].astype(int), weights=X[m, 3], minlength=N) / np.maximum(
        np.bincount(idx[m, 0].astype(int), minlength=N), 1)
    return t, v


def job(a):
    name, seed, variant = a
    import config
    from harness import run
    from reference import reference
    from scoring import score
    from tracks import generate
    # set every job: pool workers are reused, so a previous job's look-ahead would leak into this one
    config.LOOKAHEAD["trackdrive"] = float(variant[1:]) if variant.startswith("L") else config.CONE_RANGE
    tr = generate(seed)
    tr.seed = seed
    c, x0 = tuning.make(name, tuning.tuned(name), tr)
    ref_f = reference(seed, standing=False)
    if variant == "oracle":
        vo = v_opt_on_grid(tr, ref_f)
        if name == "baseline":
            c.v_map = vo
        else:
            c.v_prof = vo
    r = run(c, tr, laps=2, t_max=120.0, x0=x0)
    sc = score(r, tr, t_opt=tuning.t_opt(seed, 2))
    out = dict(controller=name, track=seed, variant=variant, finished=r["finished"], gap_pct=sc.get("gap_pct"),
               cones=sc["cones_hit"])
    if r["finished"]:
        t, v = lap2(r, tr)
        t_ref = np.diff(np.interp(np.r_[tr.s, tr.length], ref_f["s"], ref_f["t"]))
        corner = np.abs(tr.kappa) > 1 / R_CORNER
        T = float(ref_f["t_lap"])
        out.update(lap2_gap_pct=100 * (t.sum() / T - 1),
                   lost_corner_pct=100 * (t[corner].sum() - t_ref[corner].sum()) / T,
                   lost_straight_pct=100 * (t[~corner].sum() - t_ref[~corner].sum()) / T,
                   v_max=float(r["x"][:, 3].max()), v_opt_max=float(ref_f["v"].max()))
        if seed == 0 and variant == "base":
            np.savez(OUT / f"trace_{name}.npz", v=v, s=tr.s, v_opt=v_opt_on_grid(tr, ref_f),
                     v_prof=getattr(c, "v_prof", getattr(c, "v_map", None)), kappa=tr.kappa)
    return out


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(len(CTRLS), 1, figsize=(10, 2.4 * len(CTRLS)), sharex=True)
    for ax, name in zip(axs, CTRLS):
        f = OUT / f"trace_{name}.npz"
        if not f.exists():
            continue
        d = np.load(f)
        v = np.where(d["v"] > 0, d["v"], np.nan)
        ax.plot(d["s"], d["v_opt"], "k", lw=1, label="optimum (flying)")
        ax.plot(d["s"], d["v_prof"], "C1--", lw=1, label="map speed profile")
        ax.plot(d["s"], v, "C0", lw=1, label=f"{name}, lap 2")
        ax.set_ylabel("v [m/s]")
        ax.legend(loc="lower right", fontsize=7)
    axs[-1].set_xlabel("s [m] (track 0)")
    fig.tight_layout()
    fig.savefig(OUT / "speed_track0.png", dpi=120)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--variants", nargs="+", default=["base", "oracle", "L30", "L40"])
    ap.add_argument("--ctrls", nargs="+", default=CTRLS)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(c, s, v) for c in a.ctrls for v in a.variants for s in a.tracks
            if not (c == "baseline" and v.startswith("L"))]
    rows = []
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as pool:
        for r in pool.map(job, jobs):
            rows.append(r)
            print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[-1]).index(k) if k in rows[-1] else 99)
    with open(OUT / "runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    print("\n| controller | variant | finished | median gap | lap-2 lost in corners | on straights |")
    print("|---|---|---|---|---|---|")
    for c in a.ctrls:
        for v in a.variants:
            rs = [r for r in rows if r["controller"] == c and r["variant"] == v]
            if not rs:
                continue
            ok = [r for r in rs if r["finished"]]
            med = lambda k: np.median([r[k] for r in ok]) if ok else np.nan  # noqa: E731
            print(f"| {c} | {v} | {len(ok)}/{len(rs)} | {med('gap_pct'):.1f}% | {med('lost_corner_pct'):.1f} pts "
                  f"| {med('lost_straight_pct'):.1f} pts |")
    figure()
