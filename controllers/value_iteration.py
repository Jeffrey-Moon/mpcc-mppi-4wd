"""Acceleration (75 m from standstill): value-iteration launch policy (E4's optimality anchor) + PI slip baseline.

Lumped longitudinal model: all 4 wheels at one slip sigma, torque split by axle load. Total force =
mu_x * sum_axles mu(Fz) Fz * MF(sigma), with the axle loads from the acceleration (PER's load-sensitive tire).
Wheel spin-up: 4 Iw w_dot = T - R F.
State grid (x, v, sigma), sigma = (wR - v)/max(v, v_eps) as in the plant; control: total torque per 50 ms tick.
Transitions are simulated at 1 ms (RK4, as the plant: slip dynamics are sub-millisecond), cost = time.
"""
import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.ndimage import map_coordinates

import plant
from allocation import loads
from config import CAR, DT_CTRL, DT_PLANT, G, mu_fz

jax.config.update("jax_enable_x64", True)

X_END = 75.0
XG = np.linspace(0.0, X_END, 76)
VG = np.linspace(0.0, 35.0, 36)
SG = np.r_[-0.05, 0.0, np.arange(0.02, 0.21, 0.02), 0.25, 0.3, 0.4, 0.5, 0.7, 1.0, 1.5, 2.5, 5.0]   # wide: a launch spin is wR - v in m/s
N_U = 21


def _mf(p, s):
    Bs = p.B * s
    return jnp.sin(p.C * jnp.arctan(Bs - p.E * (Bs - jnp.arctan(Bs))))


def sigma_peak(p=CAR):
    s = np.linspace(0, 1, 100001)
    return float(s[np.argmax(np.asarray(_mf(p, s)))])


def t_applied(T, v, a, wR, p=CAR):
    """Total torque the plant applies for a request T under the load split: each wheel gets T * Fz_i / W and is
    clipped to T_max and P_max/4 at its own speed (as the plant). The loaded rear wheels clip first; a larger
    request still adds torque at the front."""
    L = p.lf + p.lr
    W = p.m * G + 0.5 * p.rho * p.ClA * v**2
    Fzr = jnp.clip(W * p.lf / L + p.m * a * p.h / L, 0.0, W)
    w = jnp.maximum(wR, 1e-3) / p.R
    lim = jnp.minimum(p.T_max, p.P_max / 4 / w)
    return 2 * jnp.minimum(T * (W - Fzr) / (2 * W), lim) + 2 * jnp.minimum(T * Fzr / (2 * W), lim)


def _f(p, y, T):
    """y = [v, wR]: lumped car + wheels."""
    v, wR = y
    den = jnp.maximum(v, p.v_eps)
    s = (wR - v) / den
    W = p.m * G + 0.5 * p.rho * p.ClA * v**2
    L = p.lf + p.lr
    res = 0.5 * p.rho * p.CdA * v**2 + p.Crr * p.m * G * jnp.tanh(v / 0.5)
    vd = (p.mu_x * mu_fz(W / 4, p) * W * _mf(p, s) - res) / p.m
    for _ in range(2):   # load-sensitive mu: the axle loads depend on the acceleration (fixed point)
        Fzf, Fzr = (W * p.lr / L - p.m * vd * p.h / L) / 2, (W * p.lf / L + p.m * vd * p.h / L) / 2
        F = p.mu_x * 2 * (mu_fz(Fzf, p) * Fzf + mu_fz(Fzr, p) * Fzr) * _mf(p, s)
        vd = (F - res) / p.m
    T = t_applied(T, v, vd, wR, p)
    wRd = (T - p.R * F) * p.R / (4 * p.Iw)
    return jnp.array([vd, wRd])


def _tick(p, v, s, T):
    """One control tick from (v, sigma) with total torque T held: returns dx, v', sigma'."""
    y = jnp.array([v, v + s * jnp.maximum(v, p.v_eps)])

    def sub(carry, _):
        y, x = carry
        h = DT_PLANT
        k1 = _f(p, y, T)
        k2 = _f(p, y + h / 2 * k1, T)
        k3 = _f(p, y + h / 2 * k2, T)
        k4 = _f(p, y + h * k3, T)
        yn = jnp.maximum(y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4), 0.0)
        return (yn, x + h * (y[0] + yn[0]) / 2), None
    (y, dx), _ = jax.lax.scan(sub, (y, 0.0), None, length=round(DT_CTRL / DT_PLANT))
    return dx, y[0], (y[1] - y[0]) / jnp.maximum(y[0], p.v_eps)


def solve(p=CAR, tol=1e-4, max_iter=500):
    """Value iteration. Returns V (x, v, sigma) = time to 75 m, policy T(x, v, sigma), iterations."""
    U = np.linspace(0.0, 2 * p.T_max * (p.lf + p.lr) / p.lr, N_U)   # up to all-rear-clipped + front at T_max
    v, s, u = np.meshgrid(VG, SG, U, indexing="ij")
    tick = jax.jit(jax.vmap(lambda v, s, u: _tick(p, v, s, u)))
    dx, v1, s1 = (np.asarray(a).reshape(v.shape) for a in tick(v.ravel(), s.ravel(), u.ravel()))
    # fractional grid indices of each successor, for multilinear interpolation of V
    iv = np.interp(np.clip(v1, VG[0], VG[-1]), VG, np.arange(len(VG)))
    i_s = np.interp(np.clip(s1, SG[0], SG[-1]), SG, np.arange(len(SG)))
    xn = XG[:, None, None, None] + dx[None]                               # (x, v, sigma, u)
    ix = np.interp(np.clip(xn, 0, X_END), XG, np.arange(len(XG)))
    done = xn >= X_END
    # time used this tick: the full tick, or the fraction until x crosses 75 m
    t_tick = np.where(done, DT_CTRL * (X_END - XG[:, None, None, None]) / np.maximum(dx[None], 1e-9), DT_CTRL)
    coords = jnp.asarray(np.stack([ix, np.broadcast_to(iv, xn.shape), np.broadcast_to(i_s, xn.shape)]))
    done, t_tick = jnp.asarray(done), jnp.asarray(t_tick)

    @jax.jit
    def bellman(V):
        Vn = map_coordinates(V, list(coords), order=1, mode="nearest")
        Q = t_tick + jnp.where(done, 0.0, Vn)
        return Q.min(-1), Q.argmin(-1)

    V = jnp.zeros((len(XG), len(VG), len(SG)))
    for it in range(max_iter):
        Vn, a = bellman(V)
        delta = float(jnp.abs(Vn - V).max())
        V = Vn
        if delta < tol:
            break
    return np.asarray(V), U[np.asarray(a)], it + 1, delta


def split_by_load(T, x, p=CAR):
    """Each wheel's torque in proportion to its current normal load (lagged load transfer, as the plant), so all
    four run at one slip: the VI model's assumption. Same split for both launch controllers."""
    Fz, _ = loads(x, p)
    return np.r_[0.0, T * Fz / Fz.sum()]


class VIPolicy:
    def __init__(self, p=CAR):
        self.p = p
        self.V, self.pi, self.iters, self.delta = solve(p)

    def torque(self, X, v, s):
        c = [np.interp(np.clip(X, 0, X_END), XG, np.arange(len(XG))),
             np.interp(np.clip(v, VG[0], VG[-1]), VG, np.arange(len(VG))),
             np.interp(np.clip(s, SG[0], SG[-1]), SG, np.arange(len(SG)))]
        return float(map_coordinates(jnp.asarray(self.pi), [jnp.array([q]) for q in c], order=1, mode="nearest")[0])

    def step(self, obs):
        x = np.asarray(obs["x"])
        v = x[3]
        s = float(np.mean((x[6:10] * self.p.R - v) / max(v, self.p.v_eps)))
        return split_by_load(self.torque(x[0], v, s), x, self.p)


class FullTorquePI:
    """Naive launch: full torque; a PI loop on the worst wheel slip cuts it above the MF peak."""
    def __init__(self, p=CAR, kp=4.0, ki=40.0, s_ref=None):
        self.p, self.kp, self.ki, self.I = p, kp, ki, 0.0
        self.s_ref = sigma_peak(p) if s_ref is None else s_ref

    def step(self, obs):
        x = np.asarray(obs["x"])
        v = x[3]
        s = np.max((x[6:10] * self.p.R - v) / max(v, self.p.v_eps))
        e = self.s_ref - s
        self.I = np.clip(self.I + e * DT_CTRL, -1.0 / self.ki, 0.0)   # only cuts torque; anti-windup at k = 0
        k = np.clip(1.0 + min(self.kp * e, 0.0) + self.ki * self.I, 0.0, 1.0)
        return split_by_load(k * 4 * self.p.T_max, x, self.p)


def accel_run(ctrl, p=CAR, t_max=10.0):
    """Straight line on the plant until X >= 75 m. Returns time (interpolated at 10 ms), peak wheel slip."""
    x = plant.init_state(0, 0, 0, 0.0, p)
    peak = 0.0
    for k in range(int(t_max / DT_CTRL)):
        x, sub = plant.step(x, np.asarray(ctrl.step({"x": np.asarray(x)}), float), p)
        sub = np.asarray(sub)
        v = np.maximum(sub[:, 3:4], p.v_eps)
        peak = max(peak, float(np.max((sub[:, 6:10] * p.R - sub[:, 3:4]) / v)))
        hit = np.flatnonzero(sub[:, 0] >= X_END)
        if hit.size:
            return k * DT_CTRL + (hit[0] + 1) * DT_PLANT, peak
    return None, peak


if __name__ == "__main__":
    import time
    t0 = time.perf_counter()
    vi = VIPolicy()
    print(f"value iteration: {vi.iters} sweeps, last change {vi.delta:.1e} s, {time.perf_counter() - t0:.1f} s; "
          f"predicted time to 75 m {vi.V[0, 0, 1]:.3f} s")
    assert vi.delta < 1e-4
    t_vi, pk_vi = accel_run(vi)
    t_pi, pk_pi = accel_run(FullTorquePI())
    print(f"plant, VI policy:       {t_vi:.3f} s (peak slip {pk_vi:.2f})")
    print(f"plant, full torque + PI: {t_pi:.3f} s (peak slip {pk_pi:.2f}), MF peak slip {sigma_peak():.3f}")
    assert t_vi is not None and t_vi <= 1.02 * t_pi
    print("value_iteration OK")
