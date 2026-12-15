"""Double-track 4WD plant: Pacejka combined slip, quasi-static load transfer, wheel spin.

State x (12): X, Y, psi, vx, vy, r, w_FL, w_FR, w_RL, w_RR, ax_f, ay_f
  (ax_f, ay_f: lagged CG accelerations driving load transfer)
Input u (5):  delta, T_FL, T_FR, T_RL, T_RR   (wheel torques, + = drive)
"""
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from config import CAR, DT_CTRL, DT_PLANT, G, mu_fz  # noqa: E402

N_SUB = round(DT_CTRL / DT_PLANT)


def tire_forces(x, u, p):
    """Per-wheel forces in the body frame plus normal loads. Returns (Fxb, Fyb, Fx_wheel, Fz)."""
    vx, vy, r = x[3], x[4], x[5]
    w, axf, ayf = x[6:10], x[10], x[11]
    delta = u[0]
    L = p.lf + p.lr
    xi = jnp.array([p.lf, p.lf, -p.lr, -p.lr])
    yi = jnp.array([p.tw, -p.tw, p.tw, -p.tw]) / 2

    # normal loads: static + aero (split like static) + lagged longitudinal/lateral transfer
    W = p.m * G + 0.5 * p.rho * p.ClA * vx**2
    dlon = p.m * axf * p.h / L
    Fzf, Fzr = W * p.lr / L - dlon, W * p.lf / L + dlon
    dlat_f = p.m * ayf * p.h / p.tw * p.rsd_f
    dlat_r = p.m * ayf * p.h / p.tw * (1 - p.rsd_f)
    Fz = jnp.maximum(jnp.array([Fzf / 2 - dlat_f, Fzf / 2 + dlat_f,
                                Fzr / 2 - dlat_r, Fzr / 2 + dlat_r]), 0.0)

    # wheel-frame velocities and slips
    d = jnp.array([delta, delta, 0.0, 0.0])
    c, s = jnp.cos(d), jnp.sin(d)
    vwx, vwy = vx - r * yi, vy + r * xi
    vlon, vlat = vwx * c + vwy * s, -vwx * s + vwy * c
    den = jnp.maximum(jnp.abs(vlon), p.v_eps)
    sx = (w * p.R - vlon) / den
    sy = -vlat / den
    sig = jnp.sqrt(sx**2 + sy**2 + 1e-12)
    Bs = p.B * sig
    F = mu_fz(Fz, p) * Fz * jnp.sin(p.C * jnp.arctan(Bs - p.E * (Bs - jnp.arctan(Bs))))
    Fxw, Fyw = p.mu_x * F * sx / sig, F * sy / sig   # combined slip: inside the mu_x/1 friction ellipse
    return Fxw * c - Fyw * s, Fxw * s + Fyw * c, Fxw, Fz


def motor_limits(T, w, p):
    T = jnp.clip(T, -p.T_brake, p.T_max)
    Tp = p.P_max / 4 / jnp.maximum(jnp.abs(w), 1e-3)   # power limit, driving only
    # T < 0 is always braking (no reverse drive), fading out as the wheel's forward speed goes to zero: a friction
    # brake can't spin a wheel backwards (a locked wheel at w <= 0 used to read as drive torque and reverse the car)
    fade = jnp.clip(w * p.R / 0.5, 0.0, 1.0)
    return jnp.where(T > 0, jnp.minimum(T, Tp) * (w < p.w_max), T * fade)   # no drive past max rpm


def deriv(x, u, p):
    psi, vx, vy, r = x[2], x[3], x[4], x[5]
    w = x[6:10]
    u = u.at[0].set(jnp.clip(u[0], -p.max_steer, p.max_steer))
    T = motor_limits(u[1:5], w, p)
    Fxb, Fyb, Fxw, _ = tire_forces(x, u, p)
    xi = jnp.array([p.lf, p.lf, -p.lr, -p.lr])
    yi = jnp.array([p.tw, -p.tw, p.tw, -p.tw]) / 2
    ax = (Fxb.sum() - 0.5 * p.rho * p.CdA * vx * jnp.abs(vx) - p.Crr * p.m * G * jnp.tanh(vx / 0.5)) / p.m
    ay = Fyb.sum() / p.m
    return jnp.concatenate([
        jnp.array([vx * jnp.cos(psi) - vy * jnp.sin(psi),
                   vx * jnp.sin(psi) + vy * jnp.cos(psi),
                   r,
                   ax + r * vy,
                   ay - r * vx,
                   (xi * Fyb - yi * Fxb).sum() / p.Iz]),
        (T - p.R * Fxw) / p.Iw,
        jnp.array([(ax - x[10]) / p.tau_lt, (ay - x[11]) / p.tau_lt]),
    ])


def rk4(x, u, p, dt=DT_PLANT):
    k1 = deriv(x, u, p)
    k2 = deriv(x + dt / 2 * k1, u, p)
    k3 = deriv(x + dt / 2 * k2, u, p)
    k4 = deriv(x + dt * k3, u, p)
    return x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


@jax.jit
def step(x, u, p=CAR):
    """Advance one control period (N_SUB plant steps, input held). Returns (x_next, substep states)."""
    def body(x, _):
        x = rk4(x, u, p)
        return x, x
    return jax.lax.scan(body, x, None, length=N_SUB)


def path_deriv(z, u, kappa, p=CAR):
    """Path-frame dynamics. z (11) = [n, xi, vx, vy, r, w x4, ax_f, ay_f] (n + left, xi = heading error)."""
    z, u = jnp.asarray(z, float), jnp.asarray(u, float)
    d = deriv(jnp.concatenate([jnp.zeros(3), z[2:]]), u, p)   # body dynamics don't depend on pose
    n, xi, vx, vy, r = z[0], z[1], z[2], z[3], z[4]
    sdot = (vx * jnp.cos(xi) - vy * jnp.sin(xi)) / (1 - n * kappa)
    return jnp.concatenate([jnp.array([vx * jnp.sin(xi) + vy * jnp.cos(xi), r - kappa * sdot]), d[3:]])


_jac = jax.jit(jax.jacfwd(path_deriv, argnums=(0, 1)))


def linearize(z, u, kappa, p=CAR, dt=DT_CTRL):
    """Zero-order-hold discretization of path_deriv at (z, u): returns Ad (11x11), Bd (11x5)."""
    from scipy.linalg import expm
    A, B = (np.asarray(m) for m in _jac(jnp.asarray(z, float), jnp.asarray(u, float), kappa, p))
    nz, nu = B.shape
    E = expm(np.block([[A, B], [np.zeros((nu, nz + nu))]]) * dt)
    return E[:nz, :nz], E[:nz, nz:]


def to_world(z, xy0, psi0):
    """Plant state from path state z, relative to centerline point xy0 with heading psi0."""
    z = np.asarray(z, float)
    nrm = np.array([-np.sin(psi0), np.cos(psi0)])
    return np.r_[np.asarray(xy0) + z[0] * nrm, psi0 + z[1], z[2:]]


def init_state(X, Y, psi, v=0.0, p=CAR):
    return jnp.array([X, Y, psi, v, 0, 0, *[v / p.R] * 4, 0, 0], dtype=float)


def _ramp_steer(p, v_ref=15.0, t_end=30.0):
    """Constant-speed ramp steer; returns max steady lateral accel vx*r seen."""
    x = init_state(0, 0, 0, v_ref, p)
    ay_max = 0.0
    for k in range(int(t_end / DT_CTRL)):
        t = k * DT_CTRL
        T = 200.0 * (v_ref - float(x[3]))
        u = jnp.array([0.25 * t / t_end, T, T, T, T])
        x, _ = step(x, u, p)
        assert np.all(np.isfinite(np.asarray(x))), f"blow-up at t={t:.2f}"
        ay_max = max(ay_max, abs(float(x[3] * x[5])))
    return ay_max


if __name__ == "__main__":
    p = CAR._replace(ClA=0.0, mu_k1=0.0, mu_k2=0.0)   # no downforce, load-independent mu: limit ~ mu*g
    ay = _ramp_steer(p)
    ratio = ay / (p.mu * G)
    print(f"max steady ay = {ay:.2f} m/s^2 = {ratio:.3f} mu*g  (=> v = sqrt({ratio:.3f}*mu*g*R) on a circle)")
    assert 0.9 < ratio < 1.02, ratio
    ay = _ramp_steer(CAR._replace(ClA=0.0))
    print(f"PER load-sensitive tire: {ay:.2f} m/s^2 = {ay / (CAR.mu * G):.3f} mu_ref*g (load transfer costs grip)")
    # 60 s straight-line full throttle, with aero: must stay finite and sensible
    x = init_state(0, 0, 0, 0.0)
    for _ in range(int(60 / DT_CTRL)):
        x, _ = step(x, jnp.array([0.0, 300, 300, 300, 300]))
    assert np.all(np.isfinite(np.asarray(x))) and 20 < float(x[3]) < 60, x
    print(f"60 s full throttle: vx = {float(x[3]):.1f} m/s (drag/power-limited)")
    x = init_state(0, 0, 0, 0.0)
    for _ in range(20):   # 1 s of brake torque on a standing car must not drive it backwards
        x, _ = step(x, jnp.array([0.0, -300, -300, -300, -300]))
    assert float(x[3]) > -0.05, float(x[3])
    x = init_state(0, 0, 0, 10.0)
    for _ in range(20):   # ...but must still stop a moving one
        x, _ = step(x, jnp.array([0.0, -300, -300, -300, -300]))
    assert abs(float(x[3])) < 0.3, float(x[3])
    print(f"braking: stops from 10 m/s, no reversing (vx {float(x[3]):+.2f} m/s)")
    print("plant OK")
