"""Random FS-rule-compliant closed tracks + centerline projection."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from config import TRACK_WIDTH

TUNING_SEEDS = tuple(range(5))          # frozen: tune only on these
TEST_SEEDS = tuple(range(100, 120))     # frozen: held out for results

DS = 0.5               # centerline resolution [m]
CONE_SPACING = 5.0     # FS max cone spacing [m]
MAX_STRAIGHT = 80.0    # [m]
HAIRPIN_OUTER_R = 4.5  # 9 m minimum outer diameter [m]
LENGTH = (200.0, 500.0)


@dataclass
class Track:
    xy: np.ndarray       # (N, 2) centerline, uniform spacing DS, closed (point N wraps to 0)
    psi: np.ndarray      # heading
    kappa: np.ndarray    # curvature, + = left
    length: float
    width: float
    blue: np.ndarray     # left cones (M, 2)
    yellow: np.ndarray   # right cones (M, 2)

    @property
    def s(self):
        return np.arange(len(self.xy)) * DS


def _from_spline(pts, width):
    pts = np.vstack([pts, pts[:1]])
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    cs = CubicSpline(t, pts, bc_type="periodic")
    u = np.linspace(0, t[-1], 20000)
    S = np.r_[0, np.cumsum(np.linalg.norm(np.diff(cs(u), axis=0), axis=1))]
    n = int(S[-1] // DS)
    ui = np.interp(np.arange(n) * DS * S[-1] / (n * DS), S, u)   # n points evenly over the loop
    xy, d1, d2 = cs(ui), cs(ui, 1), cs(ui, 2)
    psi = np.arctan2(d1[:, 1], d1[:, 0])
    kappa = (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.linalg.norm(d1, axis=1) ** 3
    # cones every CONE_SPACING, halved in corners tighter than 15 m radius (as real layouts do)
    idx, i = [], 0
    while i < n:
        idx.append(i)
        i += int((CONE_SPACING / 2 if np.abs(kappa[i:i + 10]).max() > 1 / 15 else CONE_SPACING) / DS)
    nrm = np.c_[-np.sin(psi), np.cos(psi)][idx]
    return Track(xy, psi, kappa, n * DS, width,
                 xy[idx] + width / 2 * nrm, xy[idx] - width / 2 * nrm)


def check(tr):
    """Return list of rule violations (empty = compliant)."""
    bad = []
    if not LENGTH[0] <= tr.length <= LENGTH[1]:
        bad.append(f"length {tr.length:.0f}")
    if np.abs(tr.kappa).max() > 1 / (HAIRPIN_OUTER_R - tr.width / 2):
        bad.append(f"radius {1 / np.abs(tr.kappa).max():.1f}")
    straight = np.abs(tr.kappa) < 1 / 100
    if straight.all():
        bad.append("all straight")
    else:   # longest run of straight samples, with wrap-around
        r = np.roll(straight, -np.argmin(straight))
        runs = np.diff(np.flatnonzero(np.diff(np.r_[0, r, 0])))[::2]
        if runs.size and runs.max() * DS > MAX_STRAIGHT:
            bad.append(f"straight {runs.max() * DS:.0f}")
    # self-overlap: points far apart along the track must stay > width + 2 m apart
    p = tr.xy[::4]
    d = np.linalg.norm(p[:, None] - p[None], axis=-1)
    i = np.arange(len(p))
    arc = np.abs(i[:, None] - i[None]) * 4 * DS
    arc = np.minimum(arc, tr.length - arc)
    if (d[arc > 15.0] < tr.width + 2.0).any():
        bad.append("overlap")
    return bad


REAL = ("per_endurance", "per_skidpad", "per_skidpad_cw")   # PER's real tracks (data/per): validation only
# skidpad: FSAE times one right and one left circle; per_skidpad is the left (CCW) one, _cw its mirror
PER_DIR = Path(__file__).resolve().parent / "data" / "per" / "tracks"


def real(name, width=TRACK_WIDTH, smooth=3.0, step=2.0):
    """PER track from x/y samples (endurance: a GPS lap of the driver's line, not a surveyed centerline).
    Periodic moving average over `smooth` m, then a spline through points every `step` m."""
    d = np.load(PER_DIR / f"{name.removeprefix('per_').removesuffix('_cw')}.npz")
    if np.ptp(d["radius"]) < 1e-6:                          # skidpad: an exact circle needs no smoothing
        return circle(float(d["radius"][0]), width, cw=name.endswith("_cw"))
    xy = np.c_[d["x"], d["y"]]
    if np.linalg.norm(xy[0] - xy[-1]) < 1.0:
        xy = xy[:-1]                                        # closing point duplicates the first
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0, append=xy[:1]), axis=1))]
    L = s[-1]
    u = np.arange(0, L, 0.1)                                # uniform 0.1 m resampling (GPS spacing varies)
    xy = np.c_[np.interp(u, s, np.r_[xy[:, 0], xy[0, 0]]), np.interp(u, s, np.r_[xy[:, 1], xy[0, 1]])]
    k = max(1, int(smooth / 0.1))
    ker = np.ones(k) / k
    xy = np.c_[[np.convolve(np.r_[c[-k:], c, c[:k]], ker, "same")[k:-k] for c in xy.T]].T
    return _from_spline(xy[::int(step / 0.1)], width)


def generate(seed, width=TRACK_WIDTH):
    if isinstance(seed, str):
        return real(seed, width)
    rng = np.random.default_rng(seed)
    while True:   # rejection sampling
        k = int(rng.integers(10, 17))
        ang = (np.arange(k) + rng.uniform(-0.3, 0.3, k)) * 2 * np.pi / k
        rad = rng.uniform(15, 60, k)
        tr = _from_spline(np.c_[rad * np.cos(ang), rad * np.sin(ang)], width)
        if not check(tr):
            return tr


def circle(R=9.125, width=TRACK_WIDTH, cw=False):
    """Skidpad circle about the origin, starting at (R, 0): CCW (left turn), or CW if cw. FS: 15.25 m inner
    diameter."""
    a = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    return _from_spline(R * np.c_[np.cos(a), (-1 if cw else 1) * np.sin(a)], width)


def project(tr, xy, i_guess=None, back=20, fwd=60):
    """Nearest centerline index and signed lateral offset (+ = left). Windowed if i_guess given."""
    N = len(tr.xy)
    idx = np.arange(N) if i_guess is None else (i_guess + np.arange(-back, fwd)) % N
    i = idx[np.argmin(((tr.xy[idx] - xy) ** 2).sum(1))]
    d = xy - tr.xy[i]
    return int(i), float(-np.sin(tr.psi[i]) * d[0] + np.cos(tr.psi[i]) * d[1])


if __name__ == "__main__":
    for seed in TUNING_SEEDS + TEST_SEEDS:
        tr = generate(seed)
        assert not check(tr)
        seg = np.linalg.norm(np.diff(tr.xy, axis=0, append=tr.xy[:1]), axis=1)
        assert np.abs(seg - DS).max() < 0.05, np.abs(seg - DS).max()
        print(f"seed {seed:3d}: {tr.length:5.0f} m, min R {1 / np.abs(tr.kappa).max():5.1f} m, {len(tr.blue)} cone pairs")
    i, n = project(tr, tr.xy[10] + 1.0 * np.r_[-np.sin(tr.psi[10]), np.cos(tr.psi[10])])
    assert i == 10 and abs(n - 1.0) < 1e-6
    for name in REAL if PER_DIR.exists() else ():   # PER data is not in the public repo
        # PER's radius is IMU curvature on its own distance grid (3% longer, locally shifted by metres), so
        # compare 10 m averages of |kappa| over normalized distance; length must match the GPS path
        tr, d = real(name), np.load(PER_DIR / f"{name.removeprefix('per_').removesuffix('_cw')}.npz")
        sp = np.arange(len(d["radius"])) * float(d["ds"])
        k_per = np.interp(tr.s / tr.length, sp / sp[-1], 1 / d["radius"])
        avg = lambda k: np.convolve(np.r_[k[-10:], k, k[:10]], np.ones(21) / 21, "same")[10:-10]  # noqa: E731
        c = np.corrcoef(avg(np.abs(tr.kappa)), avg(k_per))[0, 1] if np.ptp(k_per) > 0 else \
            1 - np.abs(np.abs(tr.kappa) / k_per - 1).max()   # circle: radius itself
        L_per = np.linalg.norm(np.diff(np.c_[d["x"], d["y"]], axis=0), axis=1).sum()
        print(f"{name}: {tr.length:.0f} m (PER path {L_per:.0f}), min R {1 / np.abs(tr.kappa).max():.1f} m, "
              f"turning {tr.kappa.sum() * DS / 2 / np.pi:+.3f} rev, 10 m-avg |kappa| corr with PER {c:.3f}")
        assert c > 0.9 and abs(tr.length / L_per - 1) < 0.015 and abs(abs(tr.kappa.sum() * DS) / 2 / np.pi - 1) < 0.01
    print("tracks OK")
