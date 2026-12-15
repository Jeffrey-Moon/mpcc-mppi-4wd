"""Collocation + TV-LQR: track the offline flying-lap optimum (reference.py) on the plant.

The reference is resampled in time at DT_CTRL; gains come from a periodic backward Riccati pass on the
path-frame linearization (plant.linearize). Online the gain is scheduled by arc length s, not time.
"""
import casadi as ca
import numpy as np

import plant
from config import CAR, DT_CTRL
from reference import dyn
from tracks import DS, project

# Bryson scales as the skidpad LQR, then a small grid on the 5 tuning tracks: n 0.1 m, xi 0.05 rad, steering
# weight 1000. Cheap steering (6) asked for up to 4 rad at the limit, where the tires sit at their force peak
Q = np.diag([100, 400, 1, 4, 25, *[0.04] * 4, 1e-6, 1e-6])
R = np.diag([1000, *[1 / 300**2] * 4])
MARGIN = 0.2   # [m] plan with this much extra cone clearance; t_opt (the gap metric) still uses 0


def plant_reference(ref, p=CAR):
    """OCP nodes -> path states z (11) and plant inputs [delta, T x4]: w = v_lon (1 + sx)/R, T = R Fx."""
    zs, us = ca.SX.sym("z", 5), ca.SX.sym("u", 5)
    _, Fxw, _, vlon = dyn(zs, us, p)
    f = ca.Function("f", [zs, us], [ca.vertcat(*Fxw), ca.vertcat(*vlon)])
    X, U = np.asarray(ref["X"]), np.asarray(ref["U"])
    Z, Up = [], []
    for k in range(X.shape[1]):
        Fx, vl = (np.asarray(a).ravel() for a in f(X[2:, k], U[:, k]))
        Z.append(np.r_[X[:2, k], X[2:5, k], vl * (1 + U[1:, k]) / p.R, X[5:, k]])
        Up.append(np.r_[U[0, k], p.R * Fx])
    return np.array(Z), np.array(Up)


class TVLQR:
    def __init__(self, tr, ref, p=CAR, laps=3, Q=Q, R=R):
        self.tr, self.p = tr, p
        Z, U = plant_reference(ref, p)
        t, s = np.asarray(ref["t"]), np.asarray(ref["s"])
        self.t_lap = float(ref["t_lap"])
        tk = np.arange(0, self.t_lap, DT_CTRL)
        self.s_k = np.interp(tk, t, s)
        self.z_k = np.array([np.interp(tk, t, Z[:, j]) for j in range(Z.shape[1])]).T
        self.u_k = np.array([np.interp(tk, t, U[:, j]) for j in range(U.shape[1])]).T
        w_dot = (np.roll(self.z_k[:, 5:9], -1, 0) - np.roll(self.z_k[:, 5:9], 1, 0)) / (2 * DT_CTRL)
        self.u_k[:, 1:] += p.Iw * w_dot          # feedforward: the OCP's torques leave out wheel spin-up
        kap = np.interp(self.s_k, tr.s, tr.kappa, period=tr.length)
        AB = [plant.linearize(z, u, k, p) for z, u, k in zip(self.z_k, self.u_k, kap)]
        n = len(tk)
        P, self.K = Q.copy(), [None] * n
        for _ in range(laps):   # periodic: iterate the lap backward until the gains settle
            for k in range(n - 1, -1, -1):
                A, B = AB[k]
                self.K[k] = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
                P = Q + A.T @ P @ (A - B @ self.K[k])
        self.i = None

    def x0(self):
        """Plant state at the reference's s = 0 (flying start)."""
        return plant.to_world(self.z_k[0], self.tr.xy[0], self.tr.psi[0])

    def step(self, obs):
        x = np.asarray(obs["x"])
        self.i, n = project(self.tr, x[:2], self.i)
        xi = (x[2] - self.tr.psi[self.i] + np.pi) % (2 * np.pi) - np.pi
        k = int(np.searchsorted(self.s_k, (self.i * DS) % self.tr.length)) % len(self.s_k)
        e = np.r_[n, xi, x[3:]] - self.z_k[k]
        e[1] = (e[1] + np.pi) % (2 * np.pi) - np.pi
        return self.u_k[k] - self.K[k] @ e


if __name__ == "__main__":
    from harness import run
    from reference import reference
    from scoring import score
    from tracks import TUNING_SEEDS, generate

    for seed in TUNING_SEEDS:
        tr = generate(seed)
        t_opt = float(reference(seed, standing=False)["t_lap"])
        ref = reference(seed, standing=False, margin=MARGIN)
        c = TVLQR(tr, ref)
        r = run(c, tr, x0=c.x0())
        sc = score(r, tr, t_opt=t_opt)
        i_n = np.array([project(tr, xy) for xy in r["x"][::5, :2]])
        dn = np.abs(i_n[:, 1] - np.interp(i_n[:, 0] * DS, ref["s"], ref["n"]))
        print(f"seed {seed}: t_opt {t_opt:.2f} s, plan {c.t_lap:.2f} s, TV-LQR lap {r['lap_time']}, "
              f"gap {sc.get('gap_pct', np.nan):.1f}% (with cone penalties), "
              f"cones {sc['cones_hit']}, off {sc['off_course']}, max |n - n_ref| {dn.max():.2f} m")
        assert r["finished"] and sc["off_course"] == 0, sc
    tr = generate(0)
    c = TVLQR(tr, reference(0, standing=False, margin=MARGIN))
    r = run(c, tr, x0=c.x0(), laps=10, t_max=400)
    sc = score(r, tr)
    print(f"seed 0 Trackdrive, 10 flying laps: {r['lap_time']:.2f} s ({r['lap_time'] / 10:.2f} s/lap vs plan "
          f"{c.t_lap:.2f}), cones {sc['cones_hit']}")
    assert r["finished"]
    print("tvlqr OK")
