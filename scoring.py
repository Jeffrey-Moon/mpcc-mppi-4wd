"""Run scoring: lap time, cone/off-course penalties, safety margins, gap to optimum."""
import numpy as np

from config import CAR_LENGTH, CAR_WIDTH
from tracks import project

CONE_R = 0.114                  # FS small cone base radius [m]
PEN_CONE, PEN_OFF = 2.0, 10.0   # [s] per DOO / OC -- verify against the current FS-Driverless rules


def score(run, tr, t_opt=None):
    X = run["x"]                                     # (T, 12) at 10 ms
    pose = X[:, :3]
    cones = np.vstack([tr.blue, tr.yellow])
    d = cones[None] - pose[:, None, :2]              # (T, C, 2)
    c, s = np.cos(pose[:, 2:3]), np.sin(pose[:, 2:3])
    lx, ly = c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]
    dx = np.maximum(np.abs(lx) - CAR_LENGTH / 2, 0.0)   # cone centre to the car rectangle
    dy = np.maximum(np.abs(ly) - CAR_WIDTH / 2, 0.0)
    hit = (dx**2 + dy**2 < CONE_R**2).any(0)

    i, n = None, np.empty(len(X))
    for k, xy in enumerate(pose[:, :2]):
        i, n[k] = project(tr, xy, i)
    out = np.abs(n) > tr.width / 2 + CAR_WIDTH / 2   # whole car outside the lines
    off = int(np.sum(np.diff(np.r_[0, out.astype(int)]) == 1))

    res = dict(finished=run["finished"], lap_time=run["lap_time"], cones_hit=int(hit.sum()),
               off_course=off, min_edge_margin=float((tr.width / 2 - np.abs(n) - CAR_WIDTH / 2).min()))
    if run["finished"]:
        res["time"] = run["lap_time"] + PEN_CONE * res["cones_hit"] + PEN_OFF * off
        if t_opt:
            res["gap_pct"] = 100 * (res["time"] / t_opt - 1)
    return res
