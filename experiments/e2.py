"""E2 (H2): friction mismatch x latency sweep -> crossover map. E3 (H3) rides along: MPCC with/without the yaw
moment, and 1-torque (no yaw moment) vs 4-torque MPPI, on the same grid.

The controllers keep their tuned weights and believe mu_model = CAR.mu; the plant has mu_plant = ratio * CAR.mu.
Latency is injected as observation delay (whole 50 ms ticks). Gap is against the optimum on the TRUE friction
(standing lap + flying laps), so it measures what the controller lost by being wrong.

    python experiments/e2.py            # 6 ratios x 5 latencies x 5 test tracks, 2 laps
    python experiments/e2.py --smoke    # 2 x 2 cells, 1 track, 1 lap
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import tuning  # noqa: E402  (single-thread env first)

import argparse  # noqa: E402
import csv  # noqa: E402
import multiprocessing as mp  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "results" / "e2"
# PER car: 0.7 and 250 ms dropped -- every controller DNF'd there on the placeholder car (results/placeholder_car/e2)
RATIOS = [0.8, 0.9, 1.0, 1.1, 1.2]
LATENCIES = [0.0, 0.05, 0.10, 0.15]
# (label, tuned parameter set, overrides); MPPI runs 3 sampling seeds, the deterministic ones run once
CTRLS = [("baseline", "baseline", {}), ("mpcc", "mpcc", {}), ("mpcc_notv", "mpcc", {"tv": False}),
         ("mppi_st", "mppi_st", {}), ("mppi_dt", "mppi_dt", {})]
FIELDS = ["controller", "track", "ratio", "latency", "seed", "finished", "time", "penalized", "t_opt", "gap_pct",
          "cones", "off_course"]


def t_opt(seed, mu, laps):
    from reference import reference
    return float(reference(seed, mu=mu)["t_lap"]) + (laps - 1) * float(reference(seed, mu=mu, standing=False)["t_lap"])


def prep(a):
    seed, mu = a
    t_opt(seed, mu, 2)
    return a


def job(a):
    label, base, over, seed, ratio, lat, ctrl_seed, laps = a
    from config import CAR
    from harness import run
    from scoring import score
    from tracks import generate
    tr = generate(seed)
    tr.seed = seed
    c, x0 = tuning.make(base, {**tuning.tuned(base), **over}, tr, seed=ctrl_seed)
    p_true = CAR._replace(mu=ratio * CAR.mu)
    r = run(c, tr, p=p_true, p_model=CAR, obs_delay=lat, laps=laps, t_max=60.0 * laps, x0=x0)
    to = t_opt(seed, p_true.mu, laps)
    sc = score(r, tr, t_opt=to)
    return dict(controller=label, track=seed, ratio=ratio, latency=lat, seed=ctrl_seed, finished=r["finished"],
                time=r["lap_time"], penalized=sc.get("time"), t_opt=to,
                gap_pct=sc.get("gap_pct") if r["finished"] else None, cones=sc["cones_hit"],
                off_course=sc["off_course"])


def cell_stats(rows):
    """{(controller, ratio, latency): (median gap over finished runs, finished, total)}."""
    out = {}
    for r in rows:
        out.setdefault((r["controller"], r["ratio"], r["latency"]), []).append(r)
    return {k: (float(np.median([r["gap_pct"] for r in v if r["finished"]])) if any(r["finished"] for r in v)
                else np.nan, sum(r["finished"] for r in v), len(v)) for k, v in out.items()}


def summary(rows, ratios, lats):
    st = cell_stats(rows)
    names = sorted({r["controller"] for r in rows}, key=[c[0] for c in CTRLS].index)
    lines = ["# E2: friction mismatch x latency (median gap to the true-friction optimum; finished/runs)\n"]
    for n in names:
        lines += [f"## {n}", "| mu_plant/mu_model | " + " | ".join(f"{1e3 * L:.0f} ms" for L in lats) + " |",
                  "|---|" + "---|" * len(lats)]
        for q in ratios:
            cells = []
            for L in lats:
                g, f, t = st.get((n, q, L), (np.nan, 0, 0))
                cells.append(f"{g:.1f}% ({f}/{t})")
            lines.append(f"| {q:.1f} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def heatmaps(rows, ratios, lats, tag=""):
    """Difference maps: negative = the first controller is faster. Cells where either side finished fewer than
    half its runs are blank and marked DNF."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    st = cell_stats(rows)
    pairs = [("mpcc", "best MPPI", "H2: MPCC - best MPPI"), ("mpcc", "mpcc_notv", "H3: MPCC TV on - off"),
             ("mppi_dt", "mppi_st", "H3: MPPI 4-torque - 1-torque")]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, (a, b, title) in zip(axs, pairs):
        D = np.full((len(ratios), len(lats)), np.nan)
        bad = np.zeros_like(D, bool)
        for i, q in enumerate(ratios):
            for j, L in enumerate(lats):
                ga, fa, ta = st.get((a, q, L), (np.nan, 0, 1))
                if b == "best MPPI":
                    cand = [st.get((m, q, L), (np.nan, 0, 1)) for m in ("mppi_st", "mppi_dt")]
                    gb, fb, tb = min(cand, key=lambda c: np.inf if np.isnan(c[0]) else c[0])
                else:
                    gb, fb, tb = st.get((b, q, L), (np.nan, 0, 1))
                bad[i, j] = fa < ta / 2 or fb < tb / 2   # most runs crashed: no meaningful difference
                D[i, j] = np.nan if bad[i, j] else ga - gb
        lim = np.nanmax(np.abs(D)) if np.isfinite(D).any() else 1.0
        im = ax.imshow(D, cmap="RdBu_r", vmin=-lim, vmax=lim, origin="lower", aspect="auto")
        for i in range(len(ratios)):
            for j in range(len(lats)):
                ax.text(j, i, "DNF" if bad[i, j] else f"{D[i, j]:+.0f}", ha="center", va="center", fontsize=8)
        ax.set_xticks(range(len(lats)), [f"{1e3 * L:.0f}" for L in lats])
        ax.set_yticks(range(len(ratios)), [f"{q:.1f}" for q in ratios])
        ax.set_xlabel("latency [ms]")
        ax.set_ylabel("mu_plant / mu_model")
        ax.set_title(f"{title} [gap points]", fontsize=10)
        fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(OUT / f"crossover{tag}.png", dpi=120)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--only", nargs="+", default=None, help="rerun these controllers; keep the others' rows")
    a = ap.parse_args()
    from config import CAR
    from tracks import TEST_SEEDS
    ratios, lats = ([0.8, 1.0], [0.0, 0.10]) if a.smoke else (RATIOS, LATENCIES)
    seeds, laps = (TEST_SEEDS[:1], 1) if a.smoke else (TEST_SEEDS[:5], 2)
    workers = a.workers or max(1, (os.cpu_count() or 2) - 2)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "_smoke" if a.smoke else ""
    keep = []
    if a.only:
        from e1 import read_rows
        keep = [r for r in read_rows(OUT / f"runs{tag}.csv") if r["controller"] not in a.only]
    jobs = [(lab, base, over, s, q, L, cs, laps) for lab, base, over in CTRLS
            if not a.only or lab in a.only for q in ratios for L in lats
            for s in seeds for cs in ((0, 1, 2) if base.startswith("mppi") else (0,))]
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
        for s, mu in pool.map(prep, [(s, q * CAR.mu) for s in seeds for q in ratios]):
            print(f"references ready: track {s}, mu {mu:.2f}", flush=True)
        rows = []
        with open(OUT / f"runs{tag}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, FIELDS)
            w.writeheader()
            w.writerows(keep)
            for i, r in enumerate(pool.map(job, jobs)):
                rows.append(r)
                w.writerow(r)
                f.flush()
                if i % 25 == 0 or a.smoke:
                    print(f"{i + 1}/{len(jobs)} {r['controller']} track {r['track']} ratio {r['ratio']} "
                          f"latency {r['latency']}: gap {r['gap_pct']}", flush=True)
    rows = keep + rows
    md = summary(rows, ratios, lats)
    (OUT / f"summary{tag}.md").write_text(md)
    heatmaps(rows, ratios, lats, tag)
    print(md)
