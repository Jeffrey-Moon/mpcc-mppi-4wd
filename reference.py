"""Offline minimum-time lap on the plant's own double-track model (CasADi + IPOPT, trapezoidal collocation in s).

Model = plant.py with quasi-steady wheels: per-wheel longitudinal slip is a control and tire forces come from
the same combined-slip magic formula, so forces match the plant exactly; motor torque T = R*Fx + Iw*ax/R
(wheel spin-up, 12% of the car's mass in rotating inertia) and power limits become constraints. States: n, xi, vx, vy, r, ax_f, ay_f. Controls: delta, sx[4].
"""
from pathlib import Path

import casadi as ca
import numpy as np

from config import CAR, CAR_LENGTH, CAR_WIDTH, G, mu_fz
from scoring import CONE_R
from tracks import DS

CACHE = Path(__file__).parent / "results" / "reference"


def _xy_rot(p):
    xi = [p.lf, p.lf, -p.lr, -p.lr]
    yi = [p.tw / 2, -p.tw / 2, p.tw / 2, -p.tw / 2]
    return xi, yi


def dyn(z, u, p):
    """Time-domain derivative of [vx, vy, r, ax_f, ay_f] plus per-wheel (Fx_w, Fz, v_lon). Works on SX/MX/float."""
    vx, vy, r, axf, ayf = z[0], z[1], z[2], z[3], z[4]
    delta, sx = u[0], [u[1], u[2], u[3], u[4]]
    L = p.lf + p.lr
    xi, yi = _xy_rot(p)
    W = p.m * G + 0.5 * p.rho * p.ClA * vx**2
    dlon = p.m * axf * p.h / L
    Fzf, Fzr = W * p.lr / L - dlon, W * p.lf / L + dlon
    dlf = p.m * ayf * p.h / p.tw * p.rsd_f
    dlr = p.m * ayf * p.h / p.tw * (1 - p.rsd_f)
    Fz = [Fzf / 2 - dlf, Fzf / 2 + dlf, Fzr / 2 - dlr, Fzr / 2 + dlr]
    FX = FY = MZ = 0
    Fxw, vlon = [], []
    for i in range(4):
        d = delta if i < 2 else 0
        c, s = ca.cos(d), ca.sin(d)
        vwx, vwy = vx - r * yi[i], vy + r * xi[i]
        vl, vt = vwx * c + vwy * s, -vwx * s + vwy * c
        sy = -vt / vl                      # vl > 0 enforced by vx bounds
        sig = ca.sqrt(sx[i] ** 2 + sy**2 + 1e-12)
        Bs = p.B * sig
        F = mu_fz(Fz[i], p) * Fz[i] * ca.sin(p.C * ca.atan(Bs - p.E * (Bs - ca.atan(Bs))))
        fx, fy = p.mu_x * F * sx[i] / sig, F * sy / sig
        fxb, fyb = fx * c - fy * s, fx * s + fy * c
        FX, FY, MZ = FX + fxb, FY + fyb, MZ + xi[i] * fyb - yi[i] * fxb
        Fxw.append(fx)
        vlon.append(vl)
    ax = (FX - 0.5 * p.rho * p.CdA * vx * ca.fabs(vx) - p.Crr * p.m * G) / p.m   # vx > 0 here
    ay = FY / p.m
    dz = ca.vertcat(ax + r * vy, ay - r * vx, MZ / p.Iz, (ax - axf) / p.tau_lt, (ay - ayf) / p.tau_lt)
    return dz, Fxw, Fz, vlon


def footprint(n, xi, kappa):
    """Lateral offsets of the car's 4 corners and 2 side midpoints (the innermost points on a curve):
    heading error + chord sag. Bound each by the cone line, as scoring checks the whole car."""
    return [n + lx * ca.sin(xi) + ly * ca.cos(xi) - kappa * lx**2 / 2
            for lx in (CAR_LENGTH / 2, 0.0, -CAR_LENGTH / 2) for ly in (CAR_WIDTH / 2, -CAR_WIDTH / 2)]


def min_time(tr, p=CAR, standing=True, tv=True, ds=1.0, verbose=False, margin=0.0):
    """tv=False: equal longitudinal force left/right on each axle (no torque vectoring).
    margin: extra clearance to the cones [m] (a plan for a tracker; t_opt uses 0)."""
    N = int(round(tr.length / ds))
    ds = tr.length / N
    s_grid = np.arange(N + 1) * ds
    kap = np.interp(s_grid, tr.s, tr.kappa, period=tr.length)
    lim = tr.width / 2 - CONE_R - margin    # every corner of the car clears the cone bases (as scoring checks)

    opti = ca.Opti()
    X = opti.variable(7, N + 1)      # n, xi, vx, vy, r, axf, ayf
    U = opti.variable(5, N + 1)      # delta, sx[4]

    def g(x, u, k):
        """d(state)/ds and dt/ds."""
        n, xi, vx, vy = x[0], x[1], x[2], x[3]
        dz, Fxw, Fz, vlon = dyn(x[2:], u, p)
        sdot = (vx * ca.cos(xi) - vy * ca.sin(xi)) / (1 - n * k)
        sf = 1 / sdot
        f = ca.vertcat(vx * ca.sin(xi) + vy * ca.cos(xi), x[4] - k * sdot, dz)
        return f * sf, sf, Fxw, Fz, vlon

    sf, J_reg = [], 0
    for k in range(N + 1):
        fk, sfk, Fxw, Fz, vlon = g(X[:, k], U[:, k], kap[k])
        sf.append(sfk)
        ax = fk[2] / sfk                     # dvx/dt
        for i in range(4):
            T = p.R * Fxw[i] + p.Iw * ax / p.R   # tire force + spinning up the wheel (w_dot ~ ax/R)
            opti.subject_to(opti.bounded(-p.T_brake, T, p.T_max))
            opti.subject_to(T * vlon[i] * (1 + U[1 + i, k]) / p.R <= p.P_max / 4)   # T*w <= P/4
            opti.subject_to(vlon[i] * (1 + U[1 + i, k]) <= p.R * p.w_max)            # max motor rpm
            opti.subject_to(Fz[i] >= 0)
        for nc in footprint(X[0, k], X[1, k], kap[k]):
            opti.subject_to(opti.bounded(-lim, nc, lim))
        if not tv and (standing or k < N):   # at k = N the periodic ties already imply it
            opti.subject_to(Fxw[0] == Fxw[1])
            opti.subject_to(Fxw[2] == Fxw[3])
        if k < N:
            fk1 = g(X[:, k + 1], U[:, k + 1], kap[k + 1])[0]
            opti.subject_to(X[:, k + 1] == X[:, k] + ds / 2 * (fk + fk1))
            du = U[:, k + 1] - U[:, k]
            J_reg += 10 * du[0] ** 2 + 0.1 * ca.sumsqr(du[1:])
    T_lap = sum(ds / 2 * (sf[k] + sf[k + 1]) for k in range(N))
    opti.minimize(T_lap + J_reg)

    opti.subject_to(opti.bounded(-1.0, X[1, :], 1.0))
    opti.subject_to(opti.bounded(1.0, X[2, :], 45.0))
    opti.subject_to(opti.bounded(-p.max_steer, U[0, :], p.max_steer))
    opti.subject_to(opti.bounded(-0.3, U[1:, :], 0.3))
    if standing:
        opti.subject_to(X[:, 0] == ca.vertcat(0, 0, 1.0, 0, 0, 0, 0))   # vx = 1 m/s: spatial form needs v > 0
    else:
        opti.subject_to(X[:, N] == X[:, 0])
        opti.subject_to(U[:, N] == U[:, 0])

    # warm start: centerline + baseline speed profile
    from controllers.baseline import speed_profile
    v0 = np.maximum(np.interp(s_grid, tr.s, speed_profile(tr.kappa, p.mu, 0.8), period=tr.length), 1.0)
    opti.set_initial(X[2, :], v0)
    opti.set_initial(X[4, :], v0 * kap)
    opti.set_initial(X[6, :], v0**2 * kap)
    opti.set_initial(U[0, :], (p.lf + p.lr) * kap)
    opti.set_initial(U[1:, :], 0.01)

    opti.solver("ipopt", {"print_time": verbose, "ipopt.print_level": 5 if verbose else 0, "ipopt.sb": "yes",
                          "ipopt.max_iter": 3000}, )
    sol = opti.solve()
    Xs, Us = sol.value(X), sol.value(U)
    n_s = Xs[0]
    i = np.round(s_grid / DS).astype(int) % len(tr.xy)
    nrm = np.c_[-np.sin(tr.psi[i]), np.cos(tr.psi[i])]
    t_s = np.r_[0, np.cumsum([ds / 2 * (sol.value(sf[k]) + sol.value(sf[k + 1])) for k in range(N)])]
    return dict(s=s_grid, n=n_s, v=Xs[2], t=t_s, t_lap=float(sol.value(T_lap)), X=Xs, U=Us,
                xy=tr.xy[i] + n_s[:, None] * nrm, standing=standing,
                iters=sol.stats()["iter_count"], status=sol.stats()["return_status"])


def reference(seed, mu=None, standing=True, tv=True, p=CAR, margin=0.0):
    """Cached optimum for track `seed` with true friction `mu`. Files carry the car parameters and are re-solved
    when they change (PER's numbers replacing the placeholders); a change to this file's code still needs
    `rm results/reference/*.npz`."""
    from tracks import generate
    p = p if mu is None else p._replace(mu=mu)
    f = CACHE / f"{seed}_mu{p.mu:.3f}_{'standing' if standing else 'flying'}{'' if tv else '_notv'}{f'_m{margin:.2f}' if margin else ''}.npz"
    if f.exists():
        res = dict(np.load(f, allow_pickle=True))
        if "car" not in res:   # written before the key existed: CAR with this file's mu, i.e. this p
            res["car"] = repr(p)
            np.savez(f, **res)
        if str(res["car"]) == repr(p):
            return res
    res = min_time(generate(seed), p, standing, tv, margin=margin)
    res["car"] = repr(p)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(f, **res)
    return res


def _check_against_plant(p=CAR, n=200, seed=0):
    """dyn() must equal plant.deriv when wheel speeds are set to the OCP's slips."""
    import jax.numpy as jnp
    import plant
    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(n):
        vx, vy, r = rng.uniform(5, 30), rng.uniform(-1, 1), rng.uniform(-1, 1)
        axf, ayf = rng.uniform(-8, 8), rng.uniform(-12, 12)
        u = np.r_[rng.uniform(-0.2, 0.2), rng.uniform(-0.1, 0.1, 4)]
        z = np.r_[vx, vy, r, axf, ayf]
        dz, _, Fz, vlon = dyn(z, u, p)
        vlon = np.array([float(v) for v in vlon])
        if min(float(f) for f in Fz) <= 0:
            continue
        w = vlon * (1 + u[1:]) / p.R           # sx = (w R - vlon)/vlon
        x = jnp.array([0, 0, 0, vx, vy, r, *w, axf, ayf])
        d = np.asarray(plant.deriv(x, jnp.array([u[0], 0, 0, 0, 0]), p))
        ref = np.r_[d[3], d[4], d[5], d[10], d[11]]
        worst = max(worst, np.max(np.abs(np.asarray(dz).ravel() - ref) / (1 + np.abs(ref))))
    return worst


if __name__ == "__main__":
    import time

    from controllers.baseline import PurePursuit
    from harness import run
    from tracks import TUNING_SEEDS, generate

    err = _check_against_plant()
    print(f"OCP model vs plant.deriv: max rel. error {err:.1e}")
    assert err < 1e-6
    for seed in TUNING_SEEDS:
        tr = generate(seed)
        t0 = time.perf_counter()
        ref = reference(seed)
        wall = time.perf_counter() - t0
        base = run(PurePursuit(tr), tr)["lap_time"]
        print(f"seed {seed}: t_opt {ref['t_lap']:.2f} s (standing), baseline {base:.2f} s, "
              f"gap {100 * (base / ref['t_lap'] - 1):.0f}%, v_max {ref['v'].max():.1f} m/s, "
              f"|n|max {np.abs(ref['n']).max():.2f} m, solve {wall:.1f} s")
        assert ref["t_lap"] < base
    print("reference OK")
