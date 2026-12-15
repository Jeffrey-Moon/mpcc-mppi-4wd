"""Naive baseline: pure pursuit + curvature speed profile + PI speed loop.
Torque split front/rear by quasi-static axle load, even left/right (no vectoring).

Map mode (track given): follows the known centerline in the world frame (Trackdrive from lap 2, truth tests).
Perception mode (track=None): each tick builds the centerline from obs["cones"] in the car frame and plans a
speed profile that can stop by the end of what it sees."""
import numpy as np

from config import CAR, DT_CTRL, G
from perception import centerline, curvature
from tracks import DS, project


def speed_profile(kappa, mu, safety, v_max=30.0, closed=True):
    """v <= sqrt(s*mu*g/|kappa|), then forward/backward passes with the longitudinal accel left inside the
    friction circle: a_lon = a*sqrt(1 - (v^2*kappa/a)^2). closed: lap (wraps); open: v = 0 at the end."""
    a = safety * mu * G
    k = np.abs(kappa)
    v = np.minimum(np.sqrt(a / np.maximum(k, 1e-6)), v_max)
    n = len(v)

    def nxt(v_prev, i):
        a_lon = a * np.sqrt(max(1 - (v_prev**2 * k[i] / a) ** 2, 0.0))
        return np.sqrt(v_prev**2 + 2 * a_lon * DS)

    if not closed:
        v[-1] = 0.0
        for i in range(1, n):
            v[i] = min(v[i], nxt(v[i - 1], i - 1))
        for i in range(n - 2, -1, -1):
            v[i] = min(v[i], nxt(v[i + 1], i + 1))
        return v
    for _ in range(2):   # two laps settle the wrap-around
        for i in range(1, 2 * n):
            v[i % n] = min(v[i % n], nxt(v[(i - 1) % n], (i - 1) % n))
        for i in range(2 * n - 2, -1, -1):
            v[i % n] = min(v[i % n], nxt(v[(i + 1) % n], (i + 1) % n))
    return v


# defaults: coarse grid on the tuning tracks only (map mode); CMA-ES replaces them in week 6
class PurePursuit:
    def __init__(self, track, p=CAR, lookahead=2.5, la_gain=0.25, safety=0.8, kp=0.3, ki=0.1, preview=0.3, mu_model=None):
        self.tr, self.p = track, p
        self.L0, self.kv, self.kp, self.ki, self.safety = lookahead, la_gain, kp, ki, safety
        self.mu = p.mu if mu_model is None else mu_model
        self.v_map = None if track is None else speed_profile(track.kappa, self.mu, safety)
        self.preview = preview   # [s] speed target taken this far ahead, covers loop lag
        self.i, self.I, self.delta = None, 0.0, 0.0

    def step(self, obs):
        x = obs["x"]
        vx = x[3]
        Ld = self.L0 + self.kv * max(vx, 0.0)
        ahead = int(Ld / DS)
        look = int(self.preview * max(vx, 0.0) / DS)
        if self.tr is not None:   # world frame, known map
            self.i, _ = project(self.tr, np.asarray(x[:2]), self.i)
            n = len(self.tr.xy)
            tx, ty = self.tr.xy[(self.i + ahead) % n] - x[:2]
            c, s = np.cos(x[2]), np.sin(x[2])
            tx, ty = c * tx + s * ty, -s * tx + c * ty   # into the car frame
            v_target = self.v_map[(self.i + look) % n]
        else:                     # car frame, path starts at the car
            path = centerline(obs["cones"])
            if path is not None:
                tx, ty = path[min(ahead, len(path) - 1)]
                v_ref = speed_profile(curvature(path), self.mu, self.safety, closed=False)
                v_target = v_ref[min(look, len(v_ref) - 1)]
            else:                 # lost the track: hold steering, brake
                tx, ty, v_target = None, None, 0.0
        p = self.p
        if tx is not None:
            self.delta = np.arctan2(2 * (p.lf + p.lr) * np.sin(np.arctan2(ty, tx)), Ld)
        delta = self.delta
        e = v_target - vx
        self.I = np.clip(self.I + e * DT_CTRL, -5.0, 5.0)
        ay = vx * x[5] / G   # measured lateral accel [g]; long. command gets what is left of the model circle
        a_lon = np.sqrt(max(self.mu**2 - ay**2, 0.0))
        a = G * np.clip(self.kp * e + self.ki * self.I, -a_lon, a_lon)
        front = np.clip((G * p.lr - a * p.h) / (G * (p.lf + p.lr)), 0.0, 1.0)   # front axle load share
        Tf, Tr = p.m * a * p.R * front / 2, p.m * a * p.R * (1 - front) / 2
        return np.r_[delta, Tf, Tf, Tr, Tr]
