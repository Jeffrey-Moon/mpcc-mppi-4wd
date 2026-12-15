"""Poster figures, at print size (12.4 in column, >= 24 pt text). Every number comes from results/ or data/per/.
PER-car results are used when present, else the placeholder-car results (titled as such).
    python poster/figures.py [names...]
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

OUT = ROOT / "figures"   # svg (vector, best for PowerPoint), png at 300 dpi, pdf
RES = ROOT / "results"
OLD = RES / "placeholder_car"
W = 12.4   # column width [in]

# fixed entity colors: Okabe-Ito (colorblind-safe, print-safe); references in black/grey
C = {"mpcc": "#7FA7D9", "mppi_st": "#F0A07E", "mppi_dt": "#7CCBA2", "tvlqr": "#B79AD6", "baseline": "#F2CF73",
     "mpcc_notv": "#BFD4EE", "optimum": "#000000", "subg": "#555555", "driver": "#000000"}   # pastel
NAME = {"baseline": "Pure pursuit", "mpcc": "MPCC", "mppi_st": "MPPI 1-torque", "mppi_dt": "MPPI 4-torque",
        "tvlqr": "TV-LQR", "mpcc_notv": "MPCC, TV off"}
CTRLS = ["baseline", "mpcc", "mppi_st", "mppi_dt", "tvlqr"]
SPEED = LinearSegmentedColormap.from_list("speed", ["#EEF3FA", "#7FA7D9", "#2F5A8F"])     # one hue, light -> dark
DIVERGE = LinearSegmentedColormap.from_list("div", ["#7FA7D9", "#F2F2F2", "#F0A07E"])  # MPCC faster | MPPI faster

from matplotlib import font_manager  # noqa: E402

for _f in Path("/usr/share/texmf/fonts/opentype/public/tex-gyre").glob("texgyreheros-*.otf"):
    font_manager.fontManager.addfont(str(_f))   # same face as the poster text (LaTeX tgheros)
plt.rcParams.update({   # research-paper look: full box, inward ticks, no chart junk
    "font.family": "sans-serif", "font.sans-serif": ["TeX Gyre Heros", "DejaVu Sans"], "mathtext.fontset": "stixsans",
    "font.size": 24, "axes.titlesize": 24, "axes.labelsize": 24, "xtick.labelsize": 21, "ytick.labelsize": 21,
    "legend.fontsize": 19, "lines.linewidth": 2.5, "axes.linewidth": 1.3, "axes.edgecolor": "black",
    "axes.titleweight": "normal", "axes.grid": False, "grid.color": "#dddddd", "grid.linestyle": ":",
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 6, "ytick.major.size": 6, "xtick.major.width": 1.2, "ytick.major.width": 1.2,
    "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.06,
    "axes.axisbelow": True, "hatch.linewidth": 0.8})


def rows(path):
    if not path.exists():
        return None
    with open(path) as f:
        out = []
        for r in csv.DictReader(f):
            for k, v in r.items():
                if v in ("True", "False"):
                    r[k] = v == "True"
                elif v == "":
                    r[k] = None
                else:
                    try:
                        r[k] = float(v)
                    except ValueError:
                        pass
            out.append(r)
        return out


def pick(rel):
    """PER-car result if it exists, else the placeholder-car one. Returns (path, is_per)."""
    p = RES / rel
    return (p, True) if p.exists() else (OLD / rel, False)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg"):
        fig.savefig(OUT / f"{name}.{ext}")
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)
    print("wrote", name, flush=True)


def colored_line(ax, xy, v, vmin, vmax, lw=5):
    seg = np.stack([xy[:-1], xy[1:]], axis=1)
    lc = LineCollection(seg, cmap=SPEED, norm=plt.Normalize(vmin, vmax), linewidths=lw, capstyle="round")
    lc.set_array(v[:-1])
    ax.add_collection(lc)
    return lc


# ---------------------------------------------------------------------------------------------------------------
def system():
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    fig, ax = plt.subplots(figsize=(W, 6.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(-12, 50)
    ax.axis("off")
    ax.grid(False)

    def box(x, y, w, h, title, sub, fc="white", ec="black", ls="-"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=0.8", fc=fc, ec=ec, lw=1.8,
                                    ls=ls))
        ax.text(x + w / 2, y + h * 0.70, title, ha="center", va="center", fontsize=20, weight="bold")
        ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center", fontsize=15, color="#222222")

    def arrow(a, b, txt="", off=(0, 2.2), rad=0.0):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=24, lw=1.8, color="black",
                                     connectionstyle=f"arc3,rad={rad}"))
        if txt:
            ax.text((a[0] + b[0]) / 2 + off[0], (a[1] + b[1]) / 2 + off[1], txt, ha="center", fontsize=17,
                    style="italic")

    box(1, 30, 25, 15, "Plant (truth)", "4WD double track\nRK4 1 ms, PER tire")
    box(37, 30, 25, 15, "Sensing", "cones, IMU, wheels\nEKF")
    box(73, 30, 25, 15, "Latency", "observation delay\n0 to 150 ms", fc="#f2f2f2")
    box(73, 4, 25, 15, "Controller", "MPCC, MPPI, TV-LQR\nor pure pursuit, 20 Hz")
    box(37, 4, 25, 15, "Allocation", "$(F_x, M_z)$ to 4 torques\nper-wheel limits")
    box(1, 4, 25, 15, "Offline", "optimal lap (IPOPT)\nCMA-ES tuning", ls="--")
    arrow((27.5, 37.5), (35.5, 37.5), "state", off=(0, 3.0))
    arrow((63.5, 37.5), (71.5, 37.5), "estimate", off=(0, 3.0))
    arrow((85.5, 29), (85.5, 20.5))
    arrow((71.5, 11.5), (63.5, 11.5), "u", off=(0, 3.0))
    arrow((44, 20.5), (20, 28.5), "torques", off=(-1, 3.2))
    arrow((13.5, 2.6), (85.5, 2.6), "", rad=0.18)
    ax.text(49, -10.5, "optimal lap, TV-LQR plan, tuned weights", ha="center", fontsize=15, color="#333333",
            style="italic")
    save(fig, "system")


def gallery():
    from reference import reference
    from tracks import generate
    names = [(0, "tuning track 0"), (1, "tuning track 1"), (2, "tuning track 2"), ("per_endurance", "PER endurance"),
             ("per_skidpad", "PER skidpad")]
    fig, axs = plt.subplots(1, 5, figsize=(W, 3.2), gridspec_kw=dict(width_ratios=[1, 1, 1, 0.9, 0.95]))
    vmax = 30
    for ax, (seed, label) in zip(axs, names):
        # skidpad: FSAE figure 8 = left (CCW) and right (CW) circle, tangent at the timing line
        parts = [(seed, 0.0)] if seed != "per_skidpad" else [("per_skidpad", -1.0), ("per_skidpad_cw", 1.0)]
        for name, side in parts:
            tr = generate(name)
            R = 1 / np.abs(tr.kappa).mean()
            off = np.array([side * R, 0.0])
            ref = reference(name, standing=False)
            v = np.interp(tr.s, ref["s"], ref["v"], period=tr.length)
            lc = colored_line(ax, np.r_[tr.xy, tr.xy[:1]] + off, np.r_[v, v[:1]], 5, vmax, lw=3.0)
            if name != "per_endurance":   # 1 km of cones would blacken the outline at this scale
                for cones in (tr.blue, tr.yellow):
                    ax.plot(*(cones + off).T, ".", ms=2.2, color="#555555")
        ax.set_aspect("equal")
        ax.autoscale()
        ax.axis("off")
        ax.set_title(label, fontsize=18)
    cb = fig.colorbar(lc, ax=axs, shrink=0.75, pad=0.01)
    cb.set_label("$v_\\mathrm{opt}$ [m/s]", fontsize=19)
    cb.ax.tick_params(labelsize=17)
    save(fig, "gallery")


def endurance_map():
    from reference import reference
    from tracks import generate
    tr = generate("per_endurance")
    ref = reference("per_endurance", standing=False)
    fig, ax = plt.subplots(figsize=(5.6, 12.0))
    ax.plot(*tr.blue.T, ".", ms=2, color="#bbbbbb")
    ax.plot(*tr.yellow.T, ".", ms=2, color="#bbbbbb")
    v = np.interp(tr.s, ref["s"], ref["v"], period=tr.length)
    lc = colored_line(ax, np.r_[tr.xy, tr.xy[:1]], np.r_[v, v[:1]], 5, 37, lw=7)
    ax.set_aspect("equal")
    ax.autoscale()
    ax.axis("off")
    cb = fig.colorbar(lc, ax=ax, shrink=0.5, pad=0.02)
    cb.set_label("$v_\\mathrm{opt}$ [m/s]")
    ax.annotate("start", tr.xy[0], xytext=(tr.xy[0][0] - 75, tr.xy[0][1] + 25), fontsize=20,
                arrowprops=dict(arrowstyle="->", lw=1.5))
    save(fig, "endurance_map")


def endurance_speed():
    from reference import reference
    from tracks import DS, generate, project
    tr = generate("per_endurance")
    ref = reference("per_endurance", standing=False)
    lap = json.loads((ROOT / "data" / "per" / "lapsim.json").read_text())
    fig, ax = plt.subplots(figsize=(W, 3.5))
    sv = ROOT / "data" / "per" / "tracks" / "endurance_lapsim.npz"
    if sv.exists():   # SuboptimumG's s runs over its 1,036 m IMU grid: plot against lap fraction
        d = np.load(sv)
        ax.plot(d["s"] / d["s"][-1] * tr.length, d["v"], "--", color=C["subg"], lw=2.5,
                label=f"SuboptimumG lap sim ({lap['endurance_flying']:.1f} s)")
    ax.plot(ref["s"], ref["v"], color=C["optimum"], lw=3.5, label=f"optimum ({float(ref['t_lap']):.1f} s)")
    vrows = rows(RES / "validate" / "runs.csv") or []
    for c in ("mppi_dt", "mpcc", "tvlqr"):
        f = RES / "validate" / f"trace_{c}_per_endurance_0.npz"
        if not f.exists():
            continue
        X = np.load(f)["x"]
        i, s = None, []
        for xy in X[:, :2]:
            i, _ = project(tr, xy, i)
            s.append(i * DS)
        s = np.array(s)
        k = np.flatnonzero(np.diff(s) < -tr.length / 2)
        k = k[-1] + 1 if k.size else 0
        lt = [r["last_lap"] for r in vrows if r["controller"] == c and r["track"] == "per_endurance" and r["seed"] == 0]
        ax.plot(s[k:], X[k:, 3], color=C[c], lw=2.5, label=f"{NAME[c]} ({lt[0]:.1f} s)" if lt and lt[0] else NAME[c])
    ax.axhline(lap["speed_limit"], color="black", lw=1.5, ls=":",
               label=f"endurance speed limit (human driver {lap['real_endurance_lap']:.1f} s)")
    ax.set_xlim(0, tr.length)
    ax.set_xlabel("distance along lap [m]")
    ax.set_ylabel("speed [m/s]")
    ax.set_ylim(0, 42)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3, fontsize=15, columnspacing=1.0,
              handlelength=1.8)
    save(fig, "endurance_speed")


def waterfall():
    f = ROOT / "data" / "per" / "model_check.json"
    if not f.exists():
        print("skip waterfall: no model_check.json")
        return
    m = json.loads(f.read_text())
    steps = [("ours,\nfull lane", m["optimum_full_lane"], "#3D5A80"),
             ("ours,\nGPS line", m["optimum_on_line"], "#7FA7D9"),
             ("PER sim,\nour line", m["lapsim_our_track"], "#A9C3E6"),
             ("PER sim,\nPER map", m["lapsim_per_track"], "#C9D8EE"),
             ("PER sim,\nspeed cap", m["lapsim_speed_limit"], "#E3EBF6"),
             ("human\ndriver", m["real_driver"], "#F0A07E")]
    fig, ax = plt.subplots(figsize=(W / 2, 4.2))
    x = np.arange(len(steps))
    t = [s[1] for s in steps]
    ax.bar(x, t, color=[s[2] for s in steps], width=0.66, edgecolor="#444444", linewidth=1.0)
    for i, v in enumerate(t):
        ax.text(i, v + 0.8, f"{v:.1f}", ha="center", fontsize=15)
    ax.set_xticks(x, [s[0] for s in steps], fontsize=11)
    ax.set_ylim(35, max(t) + 9)
    ax.set_ylabel("endurance lap time [s]", fontsize=20)
    ax.set_title("Optimal lap vs. PER's simulator", fontsize=19)
    ax.tick_params(axis="x", top=False, length=0)
    save(fig, "waterfall")


def e1_box():
    from scipy.stats import wilcoxon
    sets = []
    for label, path in (("placeholder car", OLD / "e1" / "trackdrive.csv"), ("PER car", RES / "e1" / "trackdrive.csv")):
        r = rows(path)
        if r:
            sets.append((label, r))
    fig, axs = plt.subplots(1, len(sets), figsize=(W, 4.9), sharey=True, squeeze=False)
    for k, (ax, (label, r)) in enumerate(zip(axs[0], sets)):
        data, fin = [], []
        for c in CTRLS:
            g = [x["gap_pct"] for x in r if x["controller"] == c and x["finished"]]
            data.append(g)
            fin.append(f"{len(g)}/{sum(x['controller'] == c for x in r)}")
        bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=True,
                        medianprops=dict(color="black", lw=2.2), flierprops=dict(marker="o", ms=5, mfc="none"),
                        whiskerprops=dict(lw=1.3), capprops=dict(lw=1.3))
        for patch, c in zip(bp["boxes"], CTRLS):
            patch.set(facecolor=matplotlib.colors.to_rgba(C[c], 0.75), edgecolor="#444444", lw=1.5)
        for i, (g, fn) in enumerate(zip(data, fin)):
            ax.text(i + 1, -6, fn, ha="center", fontsize=17, color="#333333")
        ax.set_xticks(range(1, 6), ["Pure\npursuit", "MPCC", "MPPI\n1-torque", "MPPI\n4-torque", "TV-LQR"],
                      fontsize=13)
        ax.set_title(f"({'ab'[k]}) {label}", pad=56, fontsize=21)
        gap = {(x["controller"], x["track"]): x["gap_pct"] for x in r if x["finished"]}
        txt = []
        for o, short in (("mppi_st", "1-torque"), ("mppi_dt", "4-torque")):
            t = [k for c, k in gap if c == "mpcc" and (o, k) in gap]
            if len(t) >= 6:
                d = np.array([gap[("mpcc", k)] - gap[(o, k)] for k in t])
                pv = wilcoxon(d).pvalue
                txt.append(f"MPCC vs MPPI {short} +{np.median(d):.1f} points, "
                           + (f"p = {pv:.1g}" if pv < 0.05 else "not significant"))
        ax.text(0.5, 1.0, "\n".join(txt), transform=ax.transAxes, va="bottom", ha="center", fontsize=14,
                color="#333333")
        ax.tick_params(axis="x", top=False)
    axs[0][0].set_ylabel("slower than optimal lap [%]")
    axs[0][0].set_ylim(-10, None)
    save(fig, "e1_box")


def e2_maps():
    path, per = pick("e2/runs.csv")
    r = rows(path)
    ratios = sorted({x["ratio"] for x in r})
    lats = sorted({x["latency"] for x in r})
    names = ["baseline", "mpcc", "mppi_st", "mppi_dt"]

    def cell(c, q, L):
        rs = [x for x in r if x["controller"] == c and x["ratio"] == q and x["latency"] == L]
        g = [x["gap_pct"] for x in rs if x["finished"]]
        return (np.median(g) if len(g) >= len(rs) / 2 and g else np.nan), len(g) / max(len(rs), 1)

    fig, axs = plt.subplots(1, 5, figsize=(W, 4.5), gridspec_kw=dict(width_ratios=[1, 1, 1, 1, 1.0], wspace=0.12))
    short = {"baseline": "Pure pursuit", "mpcc": "MPCC", "mppi_st": "MPPI 1-torque", "mppi_dt": "MPPI 4-torque"}
    for ax, c in zip(axs[:4], names):
        G = np.array([[cell(c, q, L)[0] for L in lats] for q in ratios])
        Fr = np.array([[cell(c, q, L)[1] for L in lats] for q in ratios])
        im = ax.imshow(np.clip(G, 0, 150), cmap=SPEED, vmin=0, vmax=150, origin="lower", aspect="auto")
        for i in range(len(ratios)):
            for j in range(len(lats)):
                ax.text(j, i, "DNF" if np.isnan(G[i, j]) else f"{G[i, j]:.0f}", ha="center", va="center", zorder=3,
                        bbox=dict(fc="white", ec="none", alpha=0.75, pad=0.8) if Fr[i, j] < 1 and np.isfinite(G[i, j])
                        else None,
                        fontsize=15 if np.isfinite(G[i, j]) else 11,
                        color="white" if np.nan_to_num(G[i, j]) > 80 and Fr[i, j] >= 1 else
                        ("#777777" if np.isnan(G[i, j]) else "black"))
                if Fr[i, j] < 1 and np.isfinite(G[i, j]):
                    ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, hatch="//", ec="#888888", lw=0,
                                               zorder=1))
        ax.set_xticks(range(len(lats)), [f"{1e3 * L:.0f}" for L in lats], fontsize=15)
        ax.set_yticks(range(len(ratios)), [f"{q:.1f}" for q in ratios] if c == "baseline" else [], fontsize=15)
        ax.set_title(short[c], fontsize=15)
        ax.tick_params(top=False, right=False, length=0)
        ax.grid(False)
        ax.set_xlabel("latency [ms]", fontsize=16)
    axs[0].set_ylabel("actual / assumed grip", fontsize=18)
    # crossover: MPCC - best MPPI, cells where both finish at least half
    D = np.full((len(ratios), len(lats)), np.nan)
    for i, q in enumerate(ratios):
        for j, L in enumerate(lats):
            a = cell("mpcc", q, L)[0]
            b = np.nanmin([cell("mppi_st", q, L)[0], cell("mppi_dt", q, L)[0]]) if not np.all(np.isnan(
                [cell("mppi_st", q, L)[0], cell("mppi_dt", q, L)[0]])) else np.nan
            D[i, j] = a - b
    lim = np.nanmax(np.abs(D)) if np.isfinite(D).any() else 1
    axs[4].imshow(D, cmap=DIVERGE, vmin=-lim, vmax=lim, origin="lower", aspect="auto")
    for i in range(len(ratios)):
        for j in range(len(lats)):
            axs[4].text(j, i, "-" if np.isnan(D[i, j]) else f"{D[i, j]:+.0f}", ha="center", va="center", fontsize=14)
    axs[4].set_xticks(range(len(lats)), [f"{1e3 * L:.0f}" for L in lats], fontsize=15)
    axs[4].set_yticks([])
    axs[4].set_title("MPCC minus best MPPI", fontsize=14)
    axs[4].tick_params(top=False, right=False, length=0)
    axs[4].set_xlabel("latency [ms]", fontsize=16)
    axs[4].grid(False)
    cb = fig.colorbar(im, ax=list(axs), shrink=0.65, pad=0.2, location="bottom", aspect=60)
    cb.set_label("slower than optimal lap [%]    DNF: most runs did not finish    hatched: some did not finish"
                 "    right panel: positive = MPPI faster", fontsize=15)
    cb.ax.tick_params(labelsize=15)
    if not per:
        fig.suptitle("placeholder car", fontsize=18, color="#95001A", y=1.0)
    save(fig, "e2_maps")


def e3_tv():
    path, per = pick("e2/runs.csv")
    r = rows(path)
    ratios = sorted({x["ratio"] for x in r})
    fig, axs = plt.subplots(1, 2, figsize=(W, 3.4), sharey=True)
    for ax, (a, b, title) in zip(axs, (("mpcc", "mpcc_notv", "MPCC with and without torque vectoring"),
                                       ("mppi_dt", "mppi_st", "MPPI with four wheel torques vs one"))):
        for k, (c, lab) in enumerate(((a, NAME[a] if a != "mpcc" else "TV on"), (b, NAME[b] if b != "mpcc_notv" else "TV off"))):
            med, fr = [], []
            for q in ratios:
                rs = [x for x in r if x["controller"] == c and x["ratio"] == q and x["latency"] == 0]
                g = [x["gap_pct"] for x in rs if x["finished"]]
                med.append(np.median(g) if g else np.nan)
                fr.append(f"{len(g)}/{len(rs)}")
            x = np.arange(len(ratios)) + (k - 0.5) * 0.38
            ax.bar(x, np.nan_to_num(med), width=0.36, color=C[c], label=lab, edgecolor="#444444", lw=1.0)
            for xi, m, f in zip(x, med, fr):
                ax.text(xi, (0 if np.isnan(m) else min(m, 190)) + 3, f, ha="center", fontsize=13, rotation=90,
                        va="bottom")
        ax.set_xticks(range(len(ratios)), [f"{q:.1f}" for q in ratios])
        ax.set_title(title, fontsize=17)
        ax.legend(loc="upper right", fontsize=17)
        ax.tick_params(axis="x", top=False)
        ax.set_ylim(0, 260)
    axs[0].set_ylabel("slower than optimal [%]\n(runs finished on bars)")
    fig.supxlabel("actual / assumed grip (no latency)", fontsize=22, y=-0.1)
    if not per:
        fig.suptitle("placeholder car", fontsize=18, color="#95001A", y=1.02)
    save(fig, "e3_tv")


def diagnosis():
    d0 = OLD / "diagnose"
    if not (d0 / "trace_mppi_st.npz").exists():
        return
    fig, ax = plt.subplots(figsize=(W, 4.4))
    d = np.load(d0 / "trace_mppi_st.npz")
    ax.plot(d["s"], d["v_opt"], color=C["optimum"], lw=3.5, label="optimum")
    ax.plot(d["s"], d["v_prof"], ":", color=C["subg"], lw=2.5, label="map speed profile")
    for c in ("mpcc", "mppi_st", "baseline"):
        e = np.load(d0 / f"trace_{c}.npz")
        ax.plot(e["s"], np.where(e["v"] > 0, e["v"], np.nan), color=C[c], lw=2.5, label=NAME[c])
    ax.set_xlabel("distance [m] (tuning track 0, lap 2)")
    ax.set_ylabel("speed [m/s]")
    ax.legend(ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.5))
    save(fig, "diagnosis")


def accel():
    import plant
    from config import CAR, DT_CTRL, DT_PLANT
    from controllers.value_iteration import X_END, FullTorquePI, VIPolicy
    import tuning
    lap = json.loads((ROOT / "data" / "per" / "lapsim.json").read_text())
    fig, ax0 = plt.subplots(figsize=(W / 2, 4.0))
    axs = [ax0, ax0.inset_axes([0.62, 0.1, 0.35, 0.27])]   # slip as an inset
    for name, ctrl, col in (("Value iteration", VIPolicy(), C["tvlqr"]),
                            ("Full torque + PI", FullTorquePI(**tuning.tuned("accel_pi")), C["baseline"])):
        x = plant.init_state(0, 0, 0, 0.0, CAR)
        T, V, S = [], [], []
        for k in range(int(6 / DT_CTRL)):
            x, sub = plant.step(x, np.asarray(ctrl.step({"x": np.asarray(x)}), float), CAR)
            sub = np.asarray(sub)
            T += list(k * DT_CTRL + np.arange(1, len(sub) + 1) * DT_PLANT)
            V += list(sub[:, 3])
            S += list(np.max((sub[:, 6:10] * CAR.R - sub[:, 3:4]) / np.maximum(sub[:, 3:4], CAR.v_eps), 1))
            if sub[-1, 0] >= X_END:
                hit = np.flatnonzero(sub[:, 0] >= X_END)[0]
                t75 = k * DT_CTRL + (hit + 1) * DT_PLANT
                break
        axs[0].plot(T, V, color=col, lw=3, label=f"{name} {t75:.2f} s")
        axs[1].plot(T, np.clip(S, -0.1, 1.0), color=col, lw=2.5, label=name)
    axs[0].set_xlabel("time [s]")
    axs[0].set_ylabel("speed [m/s]")
    axs[0].set_title("75 m acceleration", fontsize=21)
    axs[0].legend(frameon=False, loc="upper left", fontsize=14,
                  title=f"SuboptimumG {lap['accel']:.2f} s, FSAE best {lap['fsae_best_accel']:.2f} s", title_fontsize=13)
    axs[0].set_ylim(0, 48)
    axs[1].set_title("max wheel slip", fontsize=13)
    axs[1].tick_params(top=False, right=False)
    axs[1].set_xlim(0, 1.5)
    axs[1].tick_params(labelsize=11)
    axs[1].grid(False)
    save(fig, "accel")


def skidpad():
    r = rows(RES / "validate" / "runs.csv")
    if not r:
        print("skip skidpad: no validation yet")
        return
    from reference import reference
    lap = json.loads((ROOT / "data" / "per" / "lapsim.json").read_text())
    opt = np.mean([float(reference(t, standing=False)["t_lap"]) for t in ("per_skidpad", "per_skidpad_cw")])
    fig, ax = plt.subplots(figsize=(W / 2, 4.0))
    vals = []
    for c in CTRLS:
        side = [np.median([x["last_lap"] for x in r if x["controller"] == c and x["track"] == t and x["last_lap"]]
                          or [np.nan]) for t in ("per_skidpad", "per_skidpad_cw")]
        vals.append(np.mean(side))
    x = np.arange(len(CTRLS))
    ax.bar(x, vals, color=[C[c] for c in CTRLS], width=0.6, edgecolor="#444444", lw=1.0)
    for xi, v in zip(x, vals):
        ax.text(xi, v + 0.05, f"{v:.2f}", ha="center", va="bottom", fontsize=16, zorder=5,
                bbox=dict(fc="white", ec="none", pad=1.5))
    for v, lab, col, ls in ((opt, "optimum", "black", "-"), (lap["skidpad"], "SuboptimumG", "#555555", "--"),
                            (lap["fsae_best_skidpad"], "FSAE 2026 best", "black", ":")):
        ax.axhline(v, color=col, ls=ls, lw=1.6, label=f"{lab} {v:.2f} s")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, fontsize=12, columnspacing=0.8,
              handlelength=1.6)
    ax.tick_params(axis="x", top=False)
    ax.set_xticks(x, ["Pure\npursuit", "MPCC", "MPPI\n1-torque", "MPPI\n4-torque", "TV-LQR"], fontsize=13)
    ax.set_ylim(4.0, max(np.nanmax(vals), 5.2) + 0.45)
    ax.set_ylabel("mean of L + R circle [s]", fontsize=20)
    ax.set_title("Skidpad (FSAE scoring)", fontsize=21)
    save(fig, "skidpad")


def realtime():
    """Serial-timing-pass p99 (E1 summary.md): the pooled runs' solve times include CPU contention."""
    import re
    names = ["mpcc", "mppi_st", "mppi_dt"]
    fig, ax = plt.subplots(figsize=(W / 2, 4.4))
    for k, (label, path, hatch) in enumerate((("placeholder car", OLD / "e1" / "summary.md", "//"),
                                              ("PER car", RES / "e1" / "summary.md", ""))):
        if not path.exists():
            continue
        txt = path.read_text()
        cells = {ln.split("|")[1].strip(): ln.split("|")[6].strip() for ln in txt.splitlines()
                 if ln.startswith("| m")}
        v = [float(cells[c].split()[0]) for c in names]
        x = np.arange(len(names)) + (k - 0.5) * 0.36
        ax.bar(x, v, width=0.34, color=[C[c] for c in names], edgecolor="#444444", lw=1.0, hatch=hatch,
               alpha=0.55 if hatch else 1.0, label=label)
        for xi, vi in zip(x, v):
            ax.text(xi, vi + 0.8, f"{vi:.0f}", ha="center", fontsize=15)
    ax.axhline(50, color="black", lw=1.5, ls="--")
    ax.text(2.45, 51.2, "50 ms control period", ha="right", fontsize=16)
    ax.set_xticks(range(3), ["MPCC", "MPPI\n1-torque", "MPPI\n4-torque"], fontsize=18)
    ax.set_ylabel("solve time, 99th pct. [ms]")
    ax.set_ylim(0, 58)
    ax.tick_params(axis="x", top=False, length=0)
    leg = ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.84), fontsize=15)
    for h in leg.legend_handles:
        h.set_facecolor("white")
    save(fig, "realtime")


def tuning_curves():
    d = RES / "tuning" if (RES / "tuning" / "mpcc.csv").exists() else OLD / "tuning"
    fig, ax = plt.subplots(figsize=(W / 2, 4.8))
    for c in CTRLS:
        r = rows(d / f"{c}.csv")
        if not r:
            continue
        j = np.minimum.accumulate([x["objective"] for x in r])
        ax.plot(np.arange(1, len(j) + 1), j, color=C[c], lw=3, label=NAME[c])
    ax.set_xlabel("candidates evaluated")
    ax.set_ylabel("best objective\n(time / optimum)")
    ax.set_title("CMA-ES tuning", fontsize=22)
    ax.set_ylim(1.0, 1.6)
    ax.legend(frameon=False, fontsize=15, loc="upper right")
    save(fig, "tuning")


def numbers():
    """poster/numbers.tex: every number quoted in the poster text, from the results files (?? if missing)."""
    from scipy.stats import wilcoxon
    N = {}

    def e1(path, tag):
        r = rows(path)
        for o in ("mppi_st", "mppi_dt"):
            N[f"{tag}diff{o}"] = N[f"{tag}p{o}"] = "??"
        for c in CTRLS:
            g = [x["gap_pct"] for x in r if x["controller"] == c and x["finished"]] if r else []
            N[f"{tag}gap{c}"] = f"{np.median(g):.1f}" if g else "??"
            N[f"{tag}fin{c}"] = f"{len(g)}/{sum(x['controller'] == c for x in r)}" if r else "??"
        if r:
            gap = {(x["controller"], x["track"]): x["gap_pct"] for x in r if x["finished"]}
            for o in ("mppi_st", "mppi_dt"):
                t = [k for c, k in gap if c == "mpcc" and (o, k) in gap]
                if len(t) >= 6:
                    d = np.array([gap[("mpcc", k)] - gap[(o, k)] for k in t])
                    N[f"{tag}diff{o}"], N[f"{tag}p{o}"] = f"{np.median(d):+.1f}", f"{wilcoxon(d).pvalue:.1g}"
    e1(OLD / "e1" / "trackdrive.csv", "old")
    import re
    sm, _ = pick("e1/summary.md")   # serial timing pass: the pooled runs' solve times include CPU contention
    for c in ("mpcc", "mppi_st", "mppi_dt"):
        m = re.search(rf"\| {c} \|.*\| ([0-9.]+) ms \|", sm.read_text()) if sm.exists() else None
        N[f"rt{c}"] = f"{float(m.group(1)):.0f}" if m else "??"
    e1(RES / "e1" / "trackdrive.csv", "per")
    f = ROOT / "data" / "per" / "model_check.json"
    if f.exists():
        for k, v in json.loads(f.read_text()).items():
            N["mc" + k.replace("_", "")] = f"{v:.1f}"
    lap = json.loads((ROOT / "data" / "per" / "lapsim.json").read_text())
    N.update(subgaccel=f"{lap['accel']:.2f}", subgskid=f"{lap['skidpad']:.2f}", fsaeaccel=f"{lap['fsae_best_accel']:.2f}",
             fsaeskid=f"{lap['fsae_best_skidpad']:.2f}", driver=f"{lap['real_endurance_lap']:.1f}")
    v = rows(RES / "validate" / "runs.csv")
    for c in CTRLS:
        for t, key in (("per_endurance", "end"), ("per_skidpad", "skl"), ("per_skidpad_cw", "skr")):
            ll = [x["last_lap"] for x in v if x["controller"] == c and x["track"] == t and x["last_lap"]] if v else []
            N[f"{key}{c}"] = f"{np.median(ll):.2f}" if ll else "??"
        try:
            N[f"skid{c}"] = f"{(float(N[f'skl{c}']) + float(N[f'skr{c}'])) / 2:.2f}"
        except ValueError:
            N[f"skid{c}"] = "??"
    for c in ("value_iteration", "full_torque_pi"):
        N["acc" + c.replace("_", "")] = "??"
    if (RES / "validate" / "summary.md").exists():
        import re
        for c in ("value_iteration", "full_torque_pi"):
            m = re.search(rf"\| {c} \| ([0-9.]+) s", (RES / "validate" / "summary.md").read_text())
            if m:
                N["acc" + c.replace("_", "")] = m.group(1)
    key = lambda k: "".join(ch if ch.isalpha() else {"_": ""}.get(ch, "") for ch in k)  # noqa: E731
    lines = [f"\\newcommand{{\\N{key(k)}}}{{{v}}}" for k, v in sorted(N.items())]
    OUT.mkdir(parents=True, exist_ok=True)
    (ROOT / "poster" / "numbers.tex").write_text("\n".join(lines) + "\n")
    print("wrote numbers.tex", len(lines), "numbers")


def latency():
    """Share of runs finished vs observation latency at the true friction (the latency wall)."""
    path, per = pick("e2/runs.csv")
    r = [x for x in rows(path) if x["ratio"] == 1.0]
    lats = sorted({x["latency"] for x in r})
    fig, ax = plt.subplots(figsize=(W / 2, 3.6))
    for k, (c, mk) in enumerate((("baseline", "s"), ("mpcc", "o"), ("mpcc_notv", "o"), ("mppi_st", "^"),
                                  ("mppi_dt", "D"))):
        f = [100 * np.mean([x["finished"] for x in r if x["controller"] == c and x["latency"] == L]) for L in lats]
        ax.plot([1e3 * L + 3 * (k - 2) for L in lats], f, marker=mk, ms=10, lw=3, color=C[c], label=NAME[c],
                mec="#444444", mew=1.0, ls="--" if c == "mpcc_notv" else "-")
    ax.set_xticks([1e3 * L for L in lats])
    ax.set_xlabel("sensing delay [ms]")
    ax.set_ylabel("runs finished [%]")
    ax.set_ylim(-5, 105)
    ax.set_title("Finishing under delay", fontsize=19)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=3, fontsize=12, columnspacing=0.8,
              handlelength=1.6)
    save(fig, "latency")


def gg():
    """Friction use on the real endurance lap: longitudinal vs lateral acceleration (g-g diagram)."""
    from config import G
    fig, ax = plt.subplots(figsize=(W / 2, 4.2))
    th = np.linspace(0, 2 * np.pi, 200)
    for g in (1, 2):
        ax.plot(g * np.cos(th), g * np.sin(th), color="#bbbbbb", lw=1, ls=":")
        ax.text(g * 0.74, -g * 0.74, f"{g} g", color="#888888", fontsize=12, ha="left", va="top")
    for c in ("mpcc", "mppi_dt", "tvlqr"):
        f = RES / "validate" / f"trace_{c}_per_endurance_0.npz"
        if f.exists():
            X = np.load(f)["x"]
            X = X[len(X) // 3:]                         # flying laps only
            ax.scatter(X[:, 11] / G, X[:, 10] / G, s=5, color=C[c], alpha=0.5, lw=0, label=NAME[c])
    ax.set_aspect("equal")
    ax.set_xlim(-2.4, 2.4)
    ax.set_ylim(-2.4, 1.4)
    ax.set_xlabel("lateral acceleration [g]")
    ax.set_ylabel("longitudinal [g]")
    ax.set_title("Grip used on endurance", fontsize=19)
    leg = ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=12, markerscale=4, ncol=3,
                    columnspacing=0.6, handletextpad=0.2)
    for h in leg.legend_handles:
        h.set_alpha(1)
    save(fig, "gg")


# ---- slides (slides/slides.tex): one message each, larger text --------------------------------------------------
def problem():
    """Problem-definition slide: cones, the optimal line and the 20 m a planner sees (test track 100)."""
    from config import CONE_RANGE
    from reference import reference
    from tracks import generate
    tr, ref = generate(100), reference(100, standing=False)
    xy = np.asarray(ref["xy"])
    fig, ax = plt.subplots(figsize=(W / 2, 6.0))
    ax.plot(*np.r_[xy, xy[:1]].T, color="#999999", lw=2, label="optimal line")
    ax.plot(*tr.blue.T, "o", ms=4.5, color="#4F7FBF", label="left cones")
    ax.plot(*tr.yellow.T, "o", ms=4.5, color="#E3B23C", label="right cones")
    s = np.asarray(ref["s"])
    i = (s >= 30) & (s <= 30 + CONE_RANGE)
    ax.plot(*xy[i].T, color="#D9603F", lw=7, solid_capstyle="round", label="20 m look-ahead")
    ax.plot(*xy[i][0], "s", ms=13, color="black", label="car")
    ax.set_aspect("equal")
    ax.axis("off")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=18, handlelength=1.2, columnspacing=1.2)
    save(fig, "problem")


def events():
    """The four driverless events. Acceleration and skidpad: FSAE Rules 2026 D.9, D.10; the other two: our tracks."""
    from tracks import circle, generate
    blue, yel = "#4F7FBF", "#E3B23C"
    fig, axs = plt.subplots(1, 4, figsize=(W, 4.0), gridspec_kw=dict(wspace=0.12, width_ratios=[0.7, 1.15, 1, 1]))
    y = np.arange(0, 76, 6.25)
    axs[0].plot(np.full_like(y, -2.45), y, "o", ms=5, color=blue)
    axs[0].plot(np.full_like(y, 2.45), y, "o", ms=5, color=yel)
    axs[0].annotate("", (0, 72), (0, 3), arrowprops=dict(arrowstyle="-|>", lw=2.5, color="#555555", mutation_scale=22))
    axs[0].set_xlim(-18, 18)
    for side, cw in ((-1, False), (1, True)):     # left circle is driven CCW, right circle CW
        c = circle(cw=cw)
        off = np.array([side * 9.125, 0])
        for cones, col in ((c.blue, blue), (c.yellow, yel)):
            q = cones + off
            q = q[np.hypot(q[:, 0] + side * 9.125, q[:, 1]) > 10.7]   # keep the crossing between the circles open
            axs[1].plot(*q.T, "o", ms=5, color=col)
        axs[1].plot(*(np.r_[c.xy, c.xy[:1]] + off).T, color="#999999", lw=1.8)
    for ax, seed in ((axs[2], 103), (axs[3], 100)):
        t = generate(seed)
        ax.plot(*np.r_[t.xy, t.xy[:1]].T, color="#999999", lw=1.8)
        ax.plot(*t.blue.T, "o", ms=3, color=blue)
        ax.plot(*t.yellow.T, "o", ms=3, color=yel)
    for ax in axs:
        ax.set_aspect("equal")
        ax.axis("off")
    save(fig, "events")


def e1_slide():
    r = rows(RES / "e1" / "trackdrive.csv")
    fig, ax = plt.subplots(figsize=(W, 5.2))
    data = [[x["gap_pct"] for x in r if x["controller"] == c and x["finished"]] for c in CTRLS]
    bp = ax.boxplot(data, widths=0.5, patch_artist=True, medianprops=dict(color="black", lw=2.4),
                    flierprops=dict(marker="o", ms=6, mfc="none"), whiskerprops=dict(lw=1.4), capprops=dict(lw=1.4))
    for patch, c in zip(bp["boxes"], CTRLS):
        patch.set(facecolor=C[c], edgecolor="#444444", lw=1.5)
    for i, (c, g) in enumerate(zip(CTRLS, data)):
        ax.text(i + 1.31, np.median(g), f"{np.median(g):.0f}%", va="center", fontsize=23)
    ax.set_xticks(range(1, 6), [f"{NAME[c]}\n{len(g)}/{sum(x['controller'] == c for x in r)} finished"
                                for c, g in zip(CTRLS, data)], fontsize=19)
    ax.set_ylabel("slower than\noptimal lap [%]")
    ax.set_ylim(0, None)
    ax.set_xlim(0.5, 5.7)
    ax.tick_params(axis="x", top=False, length=0)
    save(fig, "e1_slide")


def _heat(ax, cells, xt, yt, title, fs=21):
    """cells[i][j] = list of runs. Median gap of the finishers, DNF if fewer than half finish, n/N if some did not."""
    G = np.full((len(cells), len(cells[0])), np.nan)
    for i, row in enumerate(cells):
        for j, rs in enumerate(row):
            g = [x["gap_pct"] for x in rs if x["finished"]]
            if len(g) >= len(rs) / 2:
                G[i, j] = np.median(g)
            txt = "DNF" if np.isnan(G[i, j]) else f"{G[i, j]:.0f}"
            dark = np.nan_to_num(G[i, j]) > 85
            col = "#777777" if np.isnan(G[i, j]) else "white" if dark else "black"
            part = 0 < len(g) < len(rs)
            ax.text(j, i + (0.13 if part else 0), txt, ha="center", va="center", color=col,
                    fontsize=fs if np.isfinite(G[i, j]) else fs - 5)
            if part:
                ax.text(j, i - 0.27, f"{len(g)}/{len(rs)}", ha="center", va="center", fontsize=fs - 8, color=col)
    ax.imshow(np.clip(G, 0, 150), cmap=SPEED, vmin=0, vmax=150, origin="lower", aspect="auto")
    ax.set_xticks(range(len(xt)), xt, fontsize=20)
    ax.set_yticks(range(len(yt)), yt, fontsize=20)
    for k in range(1, len(xt)):
        ax.axvline(k - .5, color="white", lw=2)
    for k in range(1, len(yt)):
        ax.axhline(k - .5, color="white", lw=2)
    ax.set_title(title, fontsize=21, pad=10)
    ax.tick_params(top=False, right=False, length=0)


def e2_slide():
    r = rows(RES / "e2" / "runs.csv")
    ratios, lats = sorted({x["ratio"] for x in r}), sorted({x["latency"] for x in r})
    fig, axs = plt.subplots(1, 4, figsize=(W, 5.2), gridspec_kw=dict(wspace=0.07))
    for k, (ax, c) in enumerate(zip(axs, ("baseline", "mpcc", "mppi_st", "mppi_dt"))):
        cells = [[[x for x in r if (x["controller"], x["ratio"], x["latency"]) == (c, q, L)] for L in lats]
                 for q in ratios]
        _heat(ax, cells, [f"{1e3 * L:.0f}" for L in lats], [f"{q:.1f}" for q in ratios] if k == 0 else [""] * 5,
              NAME[c])
    axs[0].set_ylabel("actual / assumed grip", fontsize=22)
    fig.supxlabel("sensing delay [ms]", fontsize=22, y=-0.03)
    save(fig, "e2_slide")


WHY = (("mppi_st", "1-torque", "mppi_st"), ("st_dtw", "1-torque, weights swapped", "mppi_st"),
       ("mppi_dt", "4-torque", "mppi_dt"), ("dt_stw", "4-torque, weights swapped", "mppi_dt"),
       ("tied", "4-torque, no yaw moment", "mppi_dt"), ("tied_stw", "no yaw moment, weights swapped", "mppi_dt"))


def delay_why():
    """E4 ablation at 100 ms, nominal friction, controllers unaware of the delay."""
    r = [x for x in rows(RES / "e4" / "runs.csv") if x["part"] == "why" and x["latency"] == 0.1]
    fig, axs = plt.subplots(1, 2, figsize=(W, 5.2), sharey=True, gridspec_kw=dict(wspace=0.08))
    y = [0, 1, 2.4, 3.4, 4.4, 5.4]
    for yy, (c, _, col) in zip(y, WHY):
        rs = [x for x in r if x["controller"] == c]
        f = [x for x in rs if x["finished"]]
        axs[0].barh(yy, len(f), 0.7, color=C[col], ec="#444444")
        axs[0].text(len(f) + 0.3, yy, f"{len(f)}/{len(rs)}", va="center", fontsize=20)
        if f:
            m = np.mean([x["cones"] for x in f])
            axs[1].barh(yy, m, 0.7, color=C[col], ec="#444444")
            axs[1].text(m + 0.2, yy, f"{m:.1f}", va="center", fontsize=20)
        else:
            axs[1].text(0.2, yy, "none finished", va="center", fontsize=17, color="#777777")
    axs[0].set_yticks(y, [w[1] for w in WHY], fontsize=19)
    axs[0].invert_yaxis()
    axs[0].set_xlim(0, 18.5)
    axs[0].set_xticks([0, 5, 10, 15])
    axs[1].set_xlim(0, 12.5)
    axs[0].set_xlabel("runs finished")
    axs[1].set_xlabel("cones hit per finished run")
    for ax in axs:
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", top=False)
    save(fig, "delay_why")


def delay_aware():
    """Unaware (E2) vs delay-aware (E4) at nominal friction, and delay-aware with 10% less grip than assumed."""
    e2, e4 = rows(RES / "e2" / "runs.csv"), [x for x in rows(RES / "e4" / "runs.csv") if x["part"] == "aware"]
    names, lats = ["mppi_dt", "mppi_st", "mpcc", "baseline"], [0.0, 0.05, 0.1, 0.15]
    fig, axs = plt.subplots(1, 3, figsize=(W, 4.9), gridspec_kw=dict(wspace=0.07))
    for k, (ax, aware, q, title) in enumerate(zip(axs, (0, 1, 1), (1.0, 1.0, 0.9),
                                                  ("ignores delay", "predicts over delay", "predicts, 10% less grip"))):
        cells = [[[x for x in (e4 if aware and L > 0 else e2)
                   if (x["controller"], x["ratio"], x["latency"]) == (c, q, L)] for L in lats] for c in names]
        _heat(ax, cells, [f"{1e3 * L:.0f}" for L in lats], [NAME[c] for c in names] if k == 0 else [""] * 4, title, 23)
    fig.supxlabel("sensing delay [ms]", fontsize=22, y=-0.04)
    save(fig, "delay_aware")


ALL = dict(system=system, gallery=gallery, endurance_map=endurance_map, endurance_speed=endurance_speed,
           waterfall=waterfall, e1_box=e1_box, e2_maps=e2_maps, e3_tv=e3_tv, diagnosis=diagnosis, accel=accel,
           skidpad=skidpad, realtime=realtime, tuning=tuning_curves, latency=latency, gg=gg, numbers=numbers,
           problem=problem, events=events, e1_slide=e1_slide, e2_slide=e2_slide, delay_why=delay_why, delay_aware=delay_aware)

if __name__ == "__main__":
    for n in sys.argv[1:] or ALL:
        try:
            ALL[n]()
        except Exception as e:   # one missing input must not stop the other figures
            print(f"FAILED {n}: {type(e).__name__}: {e}", flush=True)
