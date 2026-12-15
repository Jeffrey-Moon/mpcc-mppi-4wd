"""E1: nominal head-to-head on the 20 held-out test tracks (H1). Trackdrive + Acceleration.

Trackdrive: 10 laps from a standing start, map + true state (perception lap 1 comes in week 7). TV-LQR tracks the
flying-lap optimum, so it starts flying and is compared against 10 flying optimum laps.
Gap = (time + penalties) / t_opt - 1 with t_opt = standing lap + 9 flying laps of the offline optimum.
Solve times under the parallel pool are inflated by contention, so real-time is judged in a separate serial
timing pass (--timing tracks, 2 laps each).

    python experiments/e1.py            # all tuned controllers (results/tuning/*.json), 20 test tracks
    python experiments/e1.py --smoke    # 2 test tracks, 1 lap: plumbing check
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import tuning  # noqa: E402  (sets single-thread env before numpy/jax load)

import argparse  # noqa: E402
import csv  # noqa: E402
import multiprocessing as mp  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "results" / "e1"
TD_CTRLS = ["baseline", "mpcc", "mppi_st", "mppi_dt", "tvlqr"]
FIELDS = ["controller", "track", "finished", "time", "penalized", "t_opt", "gap_pct", "cones", "off_course",
          "solve_mean_ms", "solve_p99_ms", "over_50ms_frac"]


def read_rows(path):
    """Rows of a results CSV with their types back (for merging a partial rerun)."""
    def conv(k, v):
        if v == "":
            return None
        if v in ("True", "False"):
            return v == "True"
        try:
            return int(float(v)) if k in ("track", "seed", "cones", "off_course") else float(v)
        except ValueError:
            return v
    with open(path) as f:
        return [{k: conv(k, v) for k, v in r.items()} for r in csv.DictReader(f)]


def prep(job):
    """Optimum references for one test track (standing, flying, and the TV-LQR plan)."""
    from controllers.tvlqr import MARGIN
    from reference import reference
    reference(job)
    reference(job, standing=False)
    reference(job, standing=False, margin=MARGIN)
    return job


def trackdrive(job):
    name, seed, laps, use_tuned = job
    from harness import run
    from scoring import score
    from tracks import generate
    tr = generate(seed)
    tr.seed = seed
    prm = tuning.tuned(name) if use_tuned else tuning.defaults(name)
    c, x0 = tuning.make(name, prm, tr)
    r = run(c, tr, laps=laps, t_max=60.0 * laps, x0=x0)
    t_opt = tuning.t_opt(seed, laps, flying_start=x0 is not None)
    sc = score(r, tr, t_opt=t_opt)
    st = np.array(c.solve_times[1:]) * 1e3 if hasattr(c, "solve_times") else np.array([])   # [1:]: JIT/build call
    return dict(controller=name, track=seed, finished=r["finished"], time=r["lap_time"],
                penalized=sc.get("time"), t_opt=t_opt, gap_pct=sc.get("gap_pct") if r["finished"] else None,
                cones=sc["cones_hit"], off_course=sc["off_course"],
                solve_mean_ms=float(np.mean(st)) if st.size else None,
                solve_p99_ms=float(np.percentile(st, 99)) if st.size else None,
                over_50ms_frac=float(np.mean(st > 50)) if st.size else None)   # gap_pct includes penalties


def acceleration(use_tuned):
    from controllers.value_iteration import FullTorquePI, VIPolicy, accel_run
    vi = VIPolicy()
    pi = FullTorquePI(**(tuning.tuned("accel_pi") if use_tuned else {}))
    rows = []
    for name, c in (("value_iteration", vi), ("full_torque_pi", pi)):
        t, peak = accel_run(c)
        rows.append(dict(controller=name, time=t, peak_slip=peak, vi_predicted=float(vi.V[0, 0, 1])))
    return rows


def summary(rows, accel, timing, laps):
    from scipy.stats import wilcoxon
    lines = [f"# E1: Trackdrive ({laps} laps) on {len({r['track'] for r in rows})} test tracks\n",
             "| controller | finished | median gap | IQR | mean cones | solve p99 (serial) |",
             "|---|---|---|---|---|---|"]
    by = {}
    for r in rows:
        by.setdefault(r["controller"], []).append(r)
    for name, rs in by.items():
        g = np.array([r["gap_pct"] for r in rs if r["finished"]], float)
        q = np.percentile(g, [25, 50, 75]) if g.size else [np.nan] * 3
        tp = timing.get(name)
        lines.append(f"| {name} | {sum(r['finished'] for r in rs)}/{len(rs)} | {q[1]:.1f}% | {q[0]:.1f}-{q[2]:.1f}% "
                     f"| {np.mean([r['cones'] for r in rs]):.1f} | {'-' if tp is None else f'{tp:.1f} ms'} |")
    lines += ["", "## H1: MPCC vs MPPI, paired over tracks both finish (Wilcoxon signed-rank on gap)"]
    gap = {(r["controller"], r["track"]): r["gap_pct"] for r in rows if r["finished"]}
    for other in ("mppi_st", "mppi_dt"):
        t = sorted(k for c, k in gap if c == "mpcc" and (other, k) in gap)
        if len(t) < 6:
            lines.append(f"- mpcc vs {other}: {len(t)} common finishes, too few for a test")
            continue
        d = np.array([gap[("mpcc", k)] - gap[(other, k)] for k in t])
        p = wilcoxon(d).pvalue
        lines.append(f"- mpcc vs {other}: {len(t)} tracks, median difference {np.median(d):+.1f} points "
                     f"({'MPCC faster' if np.median(d) < 0 else 'MPPI faster'}), p = {p:.3g}")
    lines += ["", "## Acceleration (75 m)", "| controller | time | peak slip |", "|---|---|---|"]
    for a in accel:
        lines.append(f"| {a['controller']} | {a['time']:.3f} s | {a['peak_slip']:.2f} |")
    lines.append(f"\nVI model's own prediction: {accel[0]['vi_predicted']:.3f} s")
    return "\n".join(lines) + "\n"


def timing_pass(ctrls, seeds, use_tuned):
    """Serial runs (no pool contention) for honest solve times: p99 per controller over the given tracks."""
    out = {}
    for name in ctrls:
        if name in ("baseline", "tvlqr"):
            continue
        st = []
        for s in seeds:
            from harness import run
            from tracks import generate
            tr = generate(s)
            tr.seed = s
            c, x0 = tuning.make(name, tuning.tuned(name) if use_tuned else tuning.defaults(name), tr)
            run(c, tr, laps=2, t_max=120.0, x0=x0)
            st += list(np.array(c.solve_times[1:]) * 1e3)
        out[name] = float(np.percentile(st, 99))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--laps", type=int, default=10)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--only", nargs="+", default=None, help="rerun these controllers; keep the others' rows")
    a = ap.parse_args()
    from tracks import TEST_SEEDS
    seeds = list(TEST_SEEDS[:2] if a.smoke else TEST_SEEDS)
    laps = 1 if a.smoke else a.laps
    use_tuned = not a.smoke
    workers = a.workers or max(1, (os.cpu_count() or 2) - 2)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "_smoke" if a.smoke else ""
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
        for s in pool.map(prep, seeds):
            print(f"references ready: track {s}", flush=True)
        jobs = [(c, s, laps, use_tuned) for c in (a.only or TD_CTRLS) for s in seeds]
        rows = []
        for r in pool.map(trackdrive, jobs):
            rows.append(r)
            print(f"{r['controller']:9s} track {r['track']}: finished {r['finished']}, time {r['time']}, "
                  f"gap {r['gap_pct']}, cones {r['cones']}", flush=True)
    if a.only:
        rows = sorted([r for r in read_rows(OUT / f"trackdrive{tag}.csv") if r["controller"] not in a.only] + rows,
                      key=lambda r: TD_CTRLS.index(r["controller"]))
    with open(OUT / f"trackdrive{tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    accel = acceleration(use_tuned)
    with open(OUT / f"acceleration{tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(accel[0]))
        w.writeheader()
        w.writerows(accel)
    timing = timing_pass(TD_CTRLS, seeds[:1] if a.smoke else seeds[:3], use_tuned)
    md = summary(rows, accel, timing, laps)
    (OUT / f"summary{tag}.md").write_text(md)
    print(md)
