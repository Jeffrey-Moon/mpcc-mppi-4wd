"""MPPI in JAX (jit + vmap rollouts), two prediction models.

variant="st" (1-torque): the shared single-track model (as MPCC, no yaw moment); inputs [delta, Fx], Fx split
    front/rear by axle load on the car.
variant="dt" (4-torque): double-track, quasi-steady wheels; inputs [delta, T x4]. Per wheel: Fz from static +
    aero + quasi-static load transfer, Fy from the slip angle (Pacejka), Fx = T/R, total clipped to mu*Fz.
variant="dt_tied" (ablation, experiments/e4_delay.py): "dt" with left = right torque on each axle.
State (path frame): [s, n, xi, vx, vy, r, ax, ay] (ax, ay: last accelerations, for load transfer).
Look-ahead rule: curvature is looked up only within s0 + L (clamped beyond); once a rollout passes s0 + L its speed
must be at most the map speed profile there (as MPCC's terminal bound): nothing past R is used.
Cost: -progress + footprint inside the cones + crash + friction use above `grip` + input smoothness + that speed bound.
"""
import time
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from allocation import load_split
from config import CAR, CAR_LENGTH, CAR_WIDTH, CONE_RANGE, DT_CTRL, G
from controllers.baseline import speed_profile
from scoring import CONE_R
from tracks import DS, project

jax.config.update("jax_enable_x64", True)

N_SUB = 5
CORNERS = [(lx, ly) for lx in (CAR_LENGTH / 2, 0.0, -CAR_LENGTH / 2) for ly in (CAR_WIDTH / 2, -CAR_WIDTH / 2)]


def _mf(p, a, np_=jnp):
    Ba = p.B * a
    return np_.sin(p.C * np_.arctan(Ba - p.E * (Ba - np_.arctan(Ba))))


def _m_lon(p):
    """Longitudinal mass incl. the 4 wheels' rotating inertia (12% of the car here; leaving it out made the
    week-3 optimum untrackable)."""
    return p.m + 4 * p.Iw / p.R**2


def _axle_fy(p, mu, Fzf, Fzr, d, vx, vy, r, np_=jnp):
    """Axle lateral forces from wheel-frame slip -v_lat/v_lon (as the plant): zero for a car at rest, even with
    the wheels steered (an angle-based delta - atan(...) with a speed floor would push a parked car sideways)."""
    vf = vy + p.lf * r
    vlon_f, vlat_f = vx * np_.cos(d) + vf * np_.sin(d), -vx * np_.sin(d) + vf * np_.cos(d)
    Fyf = mu * Fzf * _mf(p, -vlat_f / np_.sqrt(vlon_f**2 + 1.0), np_)
    Fyr = mu * Fzr * _mf(p, -(vy - p.lr * r) / np_.sqrt(vx**2 + 1.0), np_)
    return Fyf, Fyr


def _st(p, z, u, mu, kap):
    """Single-track (shared model). Returns d/dt of the 8-state and friction use per axle."""
    s, n, xi, vx, vy, r = z[:6]
    d, Fx = u
    L = p.lf + p.lr
    vxe = jnp.sqrt(vx**2 + 1.0)
    Fx = jnp.minimum(Fx, p.P_max / vxe)                                  # power
    W = p.m * G + 0.5 * p.rho * p.ClA * vx**2
    Fzf, Fzr = W * p.lr / L - Fx * p.h / L, W * p.lf / L + Fx * p.h / L
    Fxf = Fzf / W * Fx
    Fxr = Fx - Fxf
    Fyf, Fyr = _axle_fy(p, mu, Fzf, Fzr, d, vx, vy, r)
    use = jnp.sqrt(jnp.array([Fxf**2 + Fyf**2, Fxr**2 + Fyr**2])) / (mu * jnp.maximum(jnp.array([Fzf, Fzr]), 1.0))
    kf, kr = jnp.minimum(1.0, 1.0 / use)                                 # axle saturates at mu*Fz (as dt)
    Fxf, Fyf, Fxr, Fyr = Fxf * kf, Fyf * kf, Fxr * kr, Fyr * kr
    ax = (Fxf * jnp.cos(d) - Fyf * jnp.sin(d) + Fxr - 0.5 * p.rho * p.CdA * vx**2) / _m_lon(p)
    ay = (Fxf * jnp.sin(d) + Fyf * jnp.cos(d) + Fyr) / p.m
    rd = (p.lf * (Fxf * jnp.sin(d) + Fyf * jnp.cos(d)) - p.lr * Fyr) / p.Iz
    return _kin(z, kap, ax, ay, rd), use


def _dt(p, z, u, mu, kap):
    """Double-track, quasi-steady wheels, 4 torques. Load transfer from the previous accelerations z[6:8]."""
    s, n, xi, vx, vy, r, axp, ayp = z
    d, T = u[0], u[1:]
    L = p.lf + p.lr
    xi_w = jnp.array([p.lf, p.lf, -p.lr, -p.lr])
    yi_w = jnp.array([p.tw, -p.tw, p.tw, -p.tw]) / 2
    W = p.m * G + 0.5 * p.rho * p.ClA * vx**2
    dlon = p.m * axp * p.h / L
    Fzf, Fzr = W * p.lr / L - dlon, W * p.lf / L + dlon
    dlf, dlr = p.m * ayp * p.h / p.tw * p.rsd_f, p.m * ayp * p.h / p.tw * (1 - p.rsd_f)
    Fz = jnp.maximum(jnp.array([Fzf / 2 - dlf, Fzf / 2 + dlf, Fzr / 2 - dlr, Fzr / 2 + dlr]), 1.0)
    dd = jnp.array([d, d, 0.0, 0.0])
    c, sn = jnp.cos(dd), jnp.sin(dd)
    vwx, vwy = vx - r * yi_w, vy + r * xi_w
    vlon, vlat = vwx * c + vwy * sn, -vwx * sn + vwy * c
    vle = jnp.sqrt(vlon**2 + 1.0)
    T = jnp.minimum(T, p.P_max / 4 * p.R / vle)                         # power per wheel (w ~ v/R)
    Fx = T / p.R
    Fy = mu * Fz * _mf(p, -vlat / vle)
    mag = jnp.sqrt(Fx**2 + Fy**2 + 1e-9)
    use = mag / (mu * Fz)
    k = jnp.minimum(1.0, 1.0 / use)                                      # wheel spins / slides: force capped
    Fx, Fy = Fx * k, Fy * k
    Fxb, Fyb = Fx * c - Fy * sn, Fx * sn + Fy * c
    ax = (Fxb.sum() - 0.5 * p.rho * p.CdA * vx**2) / _m_lon(p)
    ay = Fyb.sum() / p.m
    rd = (xi_w * Fyb - yi_w * Fxb).sum() / p.Iz
    return _kin(z, kap, ax, ay, rd), use


def _kin(z, kap, ax, ay, rd):
    s, n, xi, vx, vy, r = z[:6]
    sdot = (vx * jnp.cos(xi) - vy * jnp.sin(xi)) / jnp.maximum(1 - n * kap, 0.1)
    return jnp.array([sdot, vx * jnp.sin(xi) + vy * jnp.cos(xi), r - kap * sdot,
                      ax + r * vy, ay - r * vx, rd, 0.0, 0.0]), ax, ay


@partial(jax.jit, static_argnames=("variant", "K", "H", "p"))
def _mppi(Unom, key, z0, kwin, v_term, prm, variant, K, H, p):
    """One MPPI iteration. prm = [mu, grip, lim, width, L, lam, w_prog, w_bound, w_fric, w_du, w_term, tail]
    plus sigma (len m) and u_lo, u_hi (len m) appended."""
    m = Unom.shape[1]
    mu, grip, lim, width, L, lam, w_prog, w_bound, w_fric, w_du, w_term, tail = prm[:12]
    sigma, lo, hi = prm[12:12 + m], prm[12 + m:12 + 2 * m], prm[12 + 2 * m:12 + 3 * m]
    f = _st if variant == "st" else _dt
    J_win = kwin.shape[0] - 1

    def kappa(s):
        q = jnp.clip(s / DS, 0.0, J_win - 1e-6)
        i = jnp.floor(q).astype(int)
        return kwin[i] + (q - i) * (kwin[i + 1] - kwin[i])

    # AR(1) low-pass noise along the horizon: smooth samples, so the update is smooth
    w = jax.random.normal(key, (K, H, m)) * sigma
    beta = 0.7

    def ar(e, wk):
        e = beta * e + jnp.sqrt(1 - beta**2) * wk
        return e, e
    _, eps = jax.lax.scan(ar, jnp.zeros((K, m)), jnp.swapaxes(w, 0, 1))
    eps = jnp.swapaxes(eps, 0, 1).at[0].set(0.0)                          # sample 0 = the nominal itself
    V = jnp.clip(Unom[None] + eps, lo, hi)
    if variant == "dt_tied":   # ablation: left = right torque per axle, so no yaw moment; same total-force noise
        V = V.at[..., 1:].set(jnp.repeat((V[..., 1::2] + V[..., 2::2]) / 2, 2, axis=-1))

    def rollout(v):
        def stage(carry, uk):
            z, u_prev = carry
            h = DT_CTRL / N_SUB

            def sub(z, _):
                (dz, ax, ay), use = f(p, z, uk, mu, kappa(z[0]))
                z = z + h * dz
                return z.at[6].set(ax).at[7].set(ay), use
            z, use = jax.lax.scan(sub, z, None, length=N_SUB)
            kap = kappa(z[0])
            nc = jnp.array([z[1] + lx * jnp.sin(z[2]) + ly * jnp.cos(z[2]) - kap * lx**2 / 2 for lx, ly in CORNERS])
            c = (w_bound * jnp.sum(jnp.maximum(jnp.abs(nc) - lim, 0.0) ** 2)
                 + 1e4 * (jnp.abs(z[1]) > width / 2)
                 + w_fric * jnp.sum(jnp.maximum(use - grip, 0.0) ** 2)
                 + w_du * jnp.sum(((uk - u_prev) / sigma) ** 2)
                 + w_term * (z[0] > L) * jnp.maximum(z[3] - v_term, 0.0) ** 2)   # past what it can see
            return (z, uk), c
        (zH, _), cs = jax.lax.scan(stage, (z0, Unom[0]), v)
        # progress, plus the distance the end speed covers in `tail` seconds after the horizon (capped at the
        # brakeable v_term): a 1 s horizon alone values extra speed at only a*T^2/2 and under-accelerates
        return jnp.sum(cs) - w_prog * (zH[0] + tail * jnp.minimum(zH[3], v_term))

    J = jax.vmap(rollout)(V)
    J = jnp.where(jnp.isfinite(J), J, 1e12)
    Jmin = J.min()
    wts = jnp.exp(-(J - Jmin) / (lam * (jnp.median(J) - Jmin) + 1e-9))
    wts = wts / wts.sum()
    U = jnp.einsum("k,khm->hm", wts, V)
    return U, Jmin, 1.0 / jnp.sum(wts**2)


class MPPI:
    def __init__(self, track, variant="st", samples=1024, horizon=20, p=CAR, lookahead=CONE_RANGE, mu_model=None,
                 grip=0.95, margin=0.25, lam=0.03, sigma=None, seed=0,
                 w=(30.0, 1e3, 1e3, 0.05, 10.0), tail=0.0):
        """w = (progress per m, footprint, friction excess, input smoothness, speed past the look-ahead).
        Defaults: a hand grid on tuning tracks 0-1 (CMA-ES replaces it in week 6). More progress weight is faster
        but crashes; the 4-torque variant needs small per-wheel noise (independent wheel noise is yaw noise)."""
        self.tr, self.p, self.variant, self.K, self.H, self.L = track, p, variant, samples, horizon, lookahead
        self.mu = p.mu if mu_model is None else mu_model
        self.v_prof = speed_profile(track.kappa, self.mu, grip, v_max=45.0)
        if variant == "st":
            sigma = [0.05, 150.0] if sigma is None else sigma
            lo, hi = [-p.max_steer, -4 * p.T_brake / p.R], [p.max_steer, 4 * p.T_max / p.R]
        else:
            sigma = [0.05, *[15.0] * 4] if sigma is None else sigma
            lo, hi = [-p.max_steer, *[-p.T_brake] * 4], [p.max_steer, *[p.T_max] * 4]
        lim = track.width / 2 - CONE_R - margin
        self.prm = jnp.array([self.mu, grip, lim, track.width, lookahead, lam, *w, tail, *sigma, *lo, *hi])
        self.U = jnp.zeros((horizon, len(sigma)))
        self.key = jax.random.PRNGKey(seed)
        self.n_win = int(np.ceil(lookahead / DS)) + 2
        self.i = None
        self.solve_times, self.status, self.ess = [], [], []

    def step(self, obs):
        x = np.asarray(obs["x"])
        tr = self.tr
        self.i, n = project(tr, x[:2], self.i)
        t_hat = np.array([np.cos(tr.psi[self.i]), np.sin(tr.psi[self.i])])
        s0 = self.i * DS + (x[:2] - tr.xy[self.i]) @ t_hat
        xi = (x[2] - tr.psi[self.i] + np.pi) % (2 * np.pi) - np.pi
        z0 = jnp.array([0.0, n, xi, x[3], x[4], x[5], x[10], x[11]])
        kwin = jnp.asarray(np.interp((s0 + np.arange(self.n_win) * DS) % tr.length, tr.s, tr.kappa,
                                     period=tr.length))
        v_term = float(np.interp((s0 + self.L) % tr.length, tr.s, self.v_prof, period=tr.length))
        self.key, k = jax.random.split(self.key)
        t0 = time.perf_counter()
        U, Jmin, ess = _mppi(self.U, k, z0, kwin, v_term, self.prm, self.variant, self.K, self.H, self.p)
        U = np.asarray(U)   # blocks until done: the timing includes the solve
        self.solve_times.append(time.perf_counter() - t0)
        self.status.append(int(float(Jmin) >= 1e4))   # 1: even the best sample crashes
        self.ess.append(float(ess))
        u0 = U[0]
        self.U = jnp.asarray(np.r_[U[1:], U[-1:]])    # shift for the next tick
        if self.variant == "st":
            return load_split(u0[0], u0[1], 0.0, x[3], self.p)
        return u0


if __name__ == "__main__":
    from harness import run
    from reference import reference
    from scoring import score
    from tracks import TUNING_SEEDS, generate

    def report(name, c, r, tr, t_opt):
        sc = score(r, tr, t_opt=t_opt)
        st = np.array(c.solve_times[1:]) * 1e3        # first call includes JIT compile
        print(f"{name}: lap {r['lap_time']}, cones {sc['cones_hit']}, off {sc['off_course']}, "
              f"gap {sc.get('gap_pct', np.nan):.1f}% (incl. penalties); solve mean {st.mean():.1f} / "
              f"p99 {np.percentile(st, 99):.1f} ms, ESS median {np.median(c.ess):.0f}/{c.K}", flush=True)
        return sc, st

    for variant in ("st", "dt"):
        for seed in TUNING_SEEDS:
            tr = generate(seed)
            c = MPPI(tr, variant)
            r = run(c, tr)
            sc, st = report(f"{variant} seed {seed}", c, r, tr, float(reference(seed)["t_lap"]))
            assert np.percentile(st, 99) < 50, "not real-time"
            if variant == "dt":
                assert r["finished"] and sc["off_course"] == 0, sc
    tr = generate(0)
    t0 = float(reference(0)["t_lap"])
    for variant in ("st", "dt"):    # robustness over the sampling noise; st is a known open issue on track 0
        for K in (1024, 2048):
            res = []
            for sd in (1, 2, 3):
                c = MPPI(tr, variant, samples=K, seed=sd)
                r = run(c, tr)
                res.append(r["finished"])
                report(f"{variant} track 0, K={K}, noise seed {sd}", c, r, tr, t0)
            if variant == "dt":
                assert all(res), "4-torque MPPI not robust to its sampling noise"
    print("mppi OK")
