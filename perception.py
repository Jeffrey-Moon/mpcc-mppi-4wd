"""Synthetic sensors (cones, IMU, wheel speeds) and the cone -> centerline estimator. Everything car-frame."""
import jax
import numpy as np
from scipy.interpolate import splev, splprep
from scipy.spatial import Delaunay

import plant
from config import CAR, CONE_RANGE, SENSOR
from tracks import DS

_deriv = jax.jit(plant.deriv)


def to_car(xy, x):
    c, s = np.cos(x[2]), np.sin(x[2])
    d = xy - x[:2]
    return np.c_[c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]]


class ConeSensor:
    def __init__(self, track, rng, R=CONE_RANGE, cfg=SENSOR, noise=True):
        self.cones = np.r_[track.blue, track.yellow]
        self.color = np.r_[np.zeros(len(track.blue)), np.ones(len(track.yellow))]
        self.rng, self.R, self.c, self.noise = rng, R, cfg, noise

    def detect(self, x):
        """(M, 3): car-frame x, y, color (0 blue, 1 yellow)."""
        c, rng = self.c, self.rng
        p = to_car(self.cones, x)
        r, b = np.hypot(p[:, 0], p[:, 1]), np.arctan2(p[:, 1], p[:, 0])
        m = (r < self.R) & (np.abs(b) < c["fov"])
        r, b, col = r[m], b[m], self.color[m]
        if self.noise:
            keep = rng.random(len(r)) > c["p_drop"]
            r, b, col = r[keep], b[keep], col[keep]
            r = r + rng.normal(0, c["range_sigma"][0] + c["range_sigma"][1] * r)
            b = b + rng.normal(0, c["bearing_sigma"], len(b))
            col = np.where(rng.random(len(col)) < c["p_swap"], 1 - col, col)
            k = rng.poisson(c["fp_rate"])
            r = np.r_[r, rng.uniform(1, self.R, k)]
            b = np.r_[b, rng.uniform(-c["fov"], c["fov"], k)]
            col = np.r_[col, rng.integers(0, 2, k)]
        return np.c_[r * np.cos(b), r * np.sin(b), col]


def imu(x, u, rng, p=CAR, cfg=SENSOR):
    """Accelerometer (body ax, ay) and gyro r, with white noise."""
    d = np.asarray(_deriv(x, u, p))
    ax, ay = d[3] - x[5] * x[4], d[4] + x[5] * x[3]
    return np.r_[ax, ay, x[5]] + rng.normal(0, [cfg["acc_sigma"], cfg["acc_sigma"], cfg["gyro_sigma"]])


def wheel_speeds(x, rng, p=CAR, cfg=SENSOR):
    return np.asarray(x[6:10]) * p.R + rng.normal(0, cfg["wheel_sigma"], 4)


def curvature(xy):
    d1 = np.gradient(xy, DS, axis=0)
    d2 = np.gradient(d1, DS, axis=0)
    return (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.maximum(np.linalg.norm(d1, axis=1) ** 3, 1e-9)


def centerline(cones, max_edge=6.0, max_jump=6.0, max_turn=1.2):
    """Car-frame centerline from colored cones: Delaunay -> blue-yellow edge midpoints -> greedy order -> spline.
    Returns None when it cannot build one; the caller decides what to do (a guess here is worse)."""
    if cones is None or len(cones) < 3 or len(np.unique(cones[:, 2])) < 2:
        return None
    try:
        tri = Delaunay(cones[:, :2])
    except Exception:   # collinear / degenerate
        return None
    e = np.sort(np.r_[tri.simplices[:, [0, 1]], tri.simplices[:, [1, 2]], tri.simplices[:, [0, 2]]], axis=1)
    e = np.unique(e, axis=0)
    a, b = cones[e[:, 0]], cones[e[:, 1]]
    ok = (a[:, 2] != b[:, 2]) & (np.linalg.norm(a[:, :2] - b[:, :2], axis=1) < max_edge)
    mid = (a[ok, :2] + b[ok, :2]) / 2
    mid = mid[mid[:, 0] > -1.0]
    # greedy ordering from the car; a step may not turn more than max_turn from the last heading
    # (rejects midpoints made by color swaps / false positives, which sit off to the side)
    pts, cur, head, left = [np.zeros(2)], np.zeros(2), 0.0, list(range(len(mid)))
    while left:
        v = mid[left] - cur
        d = np.linalg.norm(v, axis=1)
        turn = np.abs((np.arctan2(v[:, 1], v[:, 0]) - head + np.pi) % (2 * np.pi) - np.pi)
        cand = np.flatnonzero((d < (max_jump + 2 if len(pts) == 1 else max_jump)) & (turn < max_turn) & (d > 0.3))
        if not cand.size:
            break
        j = cand[np.argmin(d[cand])]
        head = np.arctan2(*(mid[left[j]] - cur)[::-1])
        cur = mid[left.pop(j)]
        pts.append(cur)
    pts = np.array(pts)
    if len(pts) < 3:
        return None
    tck, u = splprep(pts.T, s=len(pts) * 0.05, k=min(3, len(pts) - 1))
    dense = np.array(splev(np.linspace(0, 1, 400), tck)).T
    S = np.r_[0, np.cumsum(np.linalg.norm(np.diff(dense, axis=0), axis=1))]
    si = np.arange(0, S[-1], DS)
    return np.c_[np.interp(si, S, dense[:, 0]), np.interp(si, S, dense[:, 1])]


if __name__ == "__main__":
    from tracks import TUNING_SEEDS, generate

    clean_err, noisy_err = [], []
    for seed in TUNING_SEEDS:
        tr = generate(seed)
        for i in range(0, len(tr.xy), 37):   # poses along the centerline
            x = np.r_[tr.xy[i], tr.psi[i]]
            truth = to_car(tr.xy, x)
            ahead = truth[(truth[:, 0] > -2) & (np.hypot(*truth.T) < CONE_RANGE)]
            clean = ConeSensor(tr, None, noise=False).detect(x)
            pc = to_car(np.r_[tr.blue, tr.yellow], x)
            r, b = np.hypot(*pc.T), np.arctan2(pc[:, 1], pc[:, 0])
            assert len(clean) == ((r < CONE_RANGE) & (np.abs(b) < SENSOR["fov"])).sum()

            def err(path, upto):
                if path is None:
                    return np.inf
                q = path[np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))] <= upto]
                return np.min(np.linalg.norm(q[:, None] - ahead[None], axis=-1), axis=1).max()

            clean_err.append(err(centerline(clean), CONE_RANGE - 8))
            noisy = ConeSensor(tr, np.random.default_rng(seed * 1000 + i)).detect(x)
            noisy_err.append(err(centerline(noisy), 10.0))
    def q(e):
        e = np.asarray(e)
        f = e[np.isfinite(e)]
        return "median {:.2f} / p90 {:.2f} / max {:.2f} m, no path in {:.1%} of frames".format(
            *np.percentile(f, [50, 90, 100]), 1 - len(f) / len(e))
    print(f"centerline error, noiseless (first {CONE_RANGE - 8:.0f} m): {q(clean_err)}")
    print(f"centerline error, noisy     (first 10 m): {q(noisy_err)}")
    # noisy outliers = false positive next to a real cone of the other color; no tracker by design
    noisy = np.asarray(noisy_err)
    assert max(clean_err) < 0.5 and np.median(noisy) < 0.3 and np.percentile(noisy, 90) < 1.0
    assert np.isfinite(noisy).mean() > 0.95
    print("perception OK")
