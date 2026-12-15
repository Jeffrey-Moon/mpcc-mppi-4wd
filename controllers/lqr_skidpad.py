"""Skidpad: steady-cornering trim, LQR around it, region-of-attraction estimate (E3 / H3).

Circle CCW about the origin (tracks.circle). Path state z (11) = [n, xi, vx, vy, r, w x4, ax_f, ay_f].
LQR inputs are virtual: TV off v = [delta, Fx], TV on v = [delta, Fx, Mz], mapped to 4 torques by a fixed
linear split (front/rear by static axle load, Mz as +-Mz/(2 tw) right/left). qp=True sends (Fx, Mz) through
the allocation QP instead, which respects each tire's friction circle.
"""
import casadi as ca
import jax
import numpy as np
from scipy.linalg import solve_discrete_are

import plant
from allocation import allocate, effect, input_map
from config import CAR, G, TRACK_WIDTH
from reference import dyn

R_SKID = 9.125


def trim(R=R_SKID, V=None, tv=True, p=CAR):
    """Steady circle of radius R. V=None: fastest one. Else at speed V with the least longitudinal slip."""
    opti = ca.Opti()
    z, u = opti.variable(5), opti.variable(5)        # [vx, vy, r, axf, ayf], [delta, sx x4]
    dz, Fxw, Fz, vlon = dyn(z, u, p)
    Vt = ca.sqrt(z[0] ** 2 + z[1] ** 2)
    opti.subject_to(dz == 0)
    opti.subject_to(z[2] * R == Vt)                  # xi = -atan(vy/vx) keeps n = 0, so r = V/R
    for i in range(4):
        opti.subject_to(opti.bounded(-p.T_brake, p.R * Fxw[i], p.T_max))
        opti.subject_to(Fxw[i] * vlon[i] * (1 + u[1 + i]) <= p.P_max / 4)
        opti.subject_to(Fz[i] >= 0)
    if not tv:
        opti.subject_to(Fxw[0] == Fxw[1])
        opti.subject_to(Fxw[2] == Fxw[3])
    opti.subject_to(z[0] >= 1)
    opti.subject_to(opti.bounded(-p.max_steer, u[0], p.max_steer))
    opti.subject_to(opti.bounded(-0.3, u[1:], 0.3))
    slip = ca.sumsqr(u[1:])
    if V is None:
        opti.minimize(-Vt + 1e-3 * slip)
    else:
        opti.subject_to(Vt == V)
        opti.minimize(slip)
    v0 = 8.0 if V is None else V
    opti.set_initial(z, [v0, 0, v0 / R, 0, v0**2 / R])
    opti.set_initial(u, [(p.lf + p.lr) / R, 0.01, 0.01, 0.01, 0.01])
    opti.solver("ipopt", {"print_time": False, "ipopt.print_level": 0, "ipopt.sb": "yes"})
    sol = opti.solve()
    zs, us = sol.value(z), sol.value(u)
    Fx = np.array([sol.value(f) for f in Fxw])
    vl = np.array([sol.value(v) for v in vlon])
    zp = np.r_[0.0, -np.arctan2(zs[1], zs[0]), zs[:3], vl * (1 + us[1:]) / p.R, zs[3:]]
    return dict(V=float(sol.value(Vt)), z=zp, u=np.r_[us[0], p.R * Fx], Fx=Fx)


def to_path(X, R=R_SKID):
    """Batch (N, 12) plant states -> (N, 11) path states on the circle."""
    X = np.atleast_2d(X)
    th = np.arctan2(X[:, 1], X[:, 0])
    xi = (X[:, 2] - th - np.pi / 2 + np.pi) % (2 * np.pi) - np.pi
    return np.c_[R - np.hypot(X[:, 0], X[:, 1]), xi, X[:, 3:]]


# Bryson weights: 1/max^2 (n 0.5 m, xi 0.1 rad, vx 1, vy 0.5 m/s, r 0.2 rad/s, w 5 rad/s; delta 0.4, Fx 3 kN,
# Mz 100 Nm). Mz at 1 kNm (1e-6) asks ~2.6 kNm per wheel in transients, saturates the motors and halves the ROA;
# 1e-4 is the cheapest weight that doesn't (1e-4..1e-2 give the same ROA).
Q = np.diag([4, 100, 1, 4, 25, *[0.04] * 4, 1e-6, 1e-6])
RV = np.diag([6, 1e-7, 1e-4])


class SkidpadLQR:
    def __init__(self, R=R_SKID, tv=True, v_frac=0.9, qp=False, p=CAR):
        self.Rc, self.tv, self.qp, self.p = R, tv, qp, p
        self.vmax = trim(R, tv=False, p=p)["V"]      # same speed for TV on/off: only the yaw input differs
        t = trim(R, V=v_frac * self.vmax, tv=False, p=p)   # one trim for both: TV adds only the Mz input
        self.z0, self.u0 = t["z"], t["u"]
        A, B = plant.linearize(self.z0, self.u0, 1 / R, p)
        self.M = input_map(tv, p)
        Bv, Rv = B @ self.M, RV[: self.M.shape[1], : self.M.shape[1]]
        self.P = solve_discrete_are(A, Bv, Q, Rv)
        self.K = np.linalg.solve(Rv + Bv.T @ self.P @ Bv, Bv.T @ self.P @ A)
        self.A_cl = A - Bv @ self.K
        self.resid = np.abs(np.asarray(plant.path_deriv(self.z0, self.u0, 1 / R, p))).max()

    def control(self, X):
        """Batch (N, 12) -> (N, 5) plant inputs."""
        X = np.atleast_2d(X)
        v = -(to_path(X, self.Rc) - self.z0) @ self.K.T
        U = self.u0 + v @ self.M.T
        if self.qp:
            for j in range(len(U)):   # same (Fx, Mz) the linear split asks for, but inside the friction circles
                F_lin = U[j, 1:] / self.p.R
                U[j, 1:] = allocate(*(effect(U[j, 0], self.p) @ F_lin), X[j], U[j, 0], F_lin, self.p)
        return U

    def step(self, obs):
        return self.control(obs["x"])[0]

    def x0(self):
        return plant.to_world(self.z0, (self.Rc, 0.0), np.pi / 2)


def roa(ctrl, n=400, t_sim=5.0, seed=0):
    """Largest level set rho of V = e'Pe (on the [n, xi, vy, r] slice) from which every sampled start recovers.
    Returns (rho, slice volume, fraction recovered). Volume is comparable across controllers, rho is not."""
    from config import DT_CTRL
    idx = [0, 1, 3, 4]
    rng = np.random.default_rng(seed)
    from config import CAR_WIDTH
    d = rng.normal(size=(4 * n, 4))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    E = d * np.array([0.75, 0.3, 2.0, 1.0]) * 10 ** rng.uniform(-2, 0.5, (4 * n, 1))
    E = E[np.abs(E[:, 0]) <= TRACK_WIDTH / 2 - CAR_WIDTH / 2][:n]   # the car starts on the track
    Z = np.tile(ctrl.z0, (n, 1))
    Z[:, idx] += E
    X = np.array([plant.to_world(z, (ctrl.Rc, 0.0), np.pi / 2) for z in Z])
    Pss = ctrl.P[np.ix_(idx, idx)]
    V0 = np.einsum("ni,ij,nj->n", E, Pss, E)
    step = jax.jit(jax.vmap(lambda x, u: plant.step(x, u, ctrl.p)[0]))
    ok = np.ones(n, bool)
    for _ in range(int(t_sim / DT_CTRL)):
        X = np.array(step(X, ctrl.control(X)))
        bad = ~np.isfinite(X).all(1)
        X[bad] = np.tile(ctrl.x0(), (bad.sum(), 1))  # park blown-up rows; already counted as failed
        ok &= ~bad & (np.abs(to_path(X, ctrl.Rc)[:, 0]) <= TRACK_WIDTH / 2)
    e = to_path(X, ctrl.Rc) - ctrl.z0
    ok &= (np.abs(e[:, 0]) < 0.1) & (np.abs(e[:, 3]) < 0.1) & (np.abs(e[:, 4]) < 0.05)
    rho = V0[~ok].min() if (~ok).any() else V0.max()   # no failure seen: lower bound only
    vol = np.pi**2 / 2 * rho**2 / np.sqrt(np.linalg.det(Pss))
    return float(rho), float(vol), float(ok.mean())


if __name__ == "__main__":
    from controllers.baseline import PurePursuit
    from harness import run
    from scoring import score
    from tracks import circle

    for tv in (False, True):
        V = trim(tv=tv)["V"]
        print(f"TV {'on ' if tv else 'off'}: V_max {V:.2f} m/s (ay {V**2 / R_SKID / G:.2f} g, lap {2 * np.pi * R_SKID / V:.3f} s)")
    tr = circle()
    print(f"{'V/Vmax':>6} {'variant':>10} {'rho':>9} {'volume':>9} {'recov':>6} {'lap [s]':>8} cones")
    for frac in (0.8, 0.9, 0.95):
        for name, kw in [("TV off", dict(tv=False)), ("TV on", dict(tv=True)), ("TV on+QP", dict(tv=True, qp=True))]:
            c = SkidpadLQR(v_frac=frac, **kw)
            assert c.resid < 1e-6, c.resid
            assert np.abs(np.linalg.eigvals(c.A_cl)).max() < 1
            rho, vol, rec = roa(c)
            r = run(c, tr, x0=c.x0(), laps=2)
            s = score(r, tr)
            lap = r["lap_time"] / 2 if r["finished"] else float("nan")
            print(f"{frac:6.2f} {name:>10} {rho:9.3g} {vol:9.3g} {rec:6.2f} {lap:8.3f} {s['cones_hit']}")
            if frac == 0.9:
                assert r["finished"] and s["cones_hit"] == 0, (name, s)
    c = SkidpadLQR(tv=False, v_frac=0.9)
    r = run(PurePursuit(tr), tr, x0=c.x0(), laps=2)
    s = score(r, tr)
    print(f"baseline pure pursuit (from the 0.9 trim): lap {r['lap_time'] / 2 if r['finished'] else None}, "
          f"cones {s['cones_hit']}")
    print("lqr_skidpad OK")
