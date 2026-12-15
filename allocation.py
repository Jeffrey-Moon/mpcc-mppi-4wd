"""Torque allocation: (Fx, Mz) request -> 4 wheel torques, inside each tire's friction circle.

Box-constrained least squares (a QP): min |G F - [Fx, Mz]|^2 + eps |F - F_nom|^2, F = wheel longitudinal forces.
Bounds per wheel: friction circle left over by the estimated lateral force, motor torque, drive power.
"""
import numpy as np
from scipy.optimize import lsq_linear

from config import CAR, G

XI = lambda p: np.array([p.lf, p.lf, -p.lr, -p.lr])          # noqa: E731
YI = lambda p: np.array([p.tw, -p.tw, p.tw, -p.tw]) / 2      # noqa: E731


def loads(x, p=CAR):
    """Quasi-static normal loads (as in the plant) and lateral force shares from the state's lagged accels."""
    vx, axf, ayf = x[3], x[10], x[11]
    L = p.lf + p.lr
    W = p.m * G + 0.5 * p.rho * p.ClA * vx**2
    dlon = p.m * axf * p.h / L
    Fzf, Fzr = W * p.lr / L - dlon, W * p.lf / L + dlon
    dlf, dlr = p.m * ayf * p.h / p.tw * p.rsd_f, p.m * ayf * p.h / p.tw * (1 - p.rsd_f)
    Fz = np.maximum([Fzf / 2 - dlf, Fzf / 2 + dlf, Fzr / 2 - dlr, Fzr / 2 + dlr], 0.0)
    return Fz, p.m * ayf * Fz / max(Fz.sum(), 1.0)


def effect(delta, p=CAR):
    """G: wheel longitudinal forces -> (body Fx, yaw moment Mz)."""
    d = np.array([delta, delta, 0.0, 0.0])
    return np.vstack([np.cos(d), XI(p) * np.sin(d) - YI(p) * np.cos(d)])


def bounds(x, p=CAR):
    Fz, Fy = loads(x, p)
    fmax = np.sqrt(np.maximum((p.mu * Fz) ** 2 - Fy**2, 0.0))
    Tp = p.P_max / 4 / np.maximum(np.abs(x[6:10]), 1e-3)
    hi = np.minimum.reduce([fmax, np.full(4, p.T_max / p.R), Tp / p.R])
    lo = np.maximum(-fmax, -p.T_brake / p.R)
    return lo, np.maximum(hi, lo + 1e-6)


def input_map(tv, p=CAR):
    """M (5 x k): virtual input -> [delta, T x4]."""
    front = p.lr / (p.lf + p.lr)
    M = np.zeros((5, 3))
    M[0, 0] = 1
    M[1:, 1] = p.R * np.r_[front, front, 1 - front, 1 - front] / 2
    M[1:, 2] = p.R * np.r_[-1, 1, -1, 1] / (2 * p.tw)
    return M if tv else M[:, :2]


def load_split(delta, Fx, Mz, vx, p=CAR):
    """[delta, Fx N, Mz Nm] -> [delta, T x4]: Fx front/rear by quasi-static axle load, Mz as +-Mz/(2 tw).
    The load transfer comes from the force the tires can deliver (|Fx| <= mu W), not the request: a 6 kN launch
    request would otherwise 'transfer' 2.4 g and send 96% of the torque to the rear, which then spins."""
    L = p.lf + p.lr
    W = p.m * G + 0.5 * p.rho * p.ClA * vx**2
    F_ach = np.clip(Fx, -p.mu * W, p.mu * W)
    front = np.clip((W * p.lr / L - F_ach * p.h / L) / W, 0.0, 1.0)
    M = input_map(True, p)
    M[1:, 1] = p.R * np.r_[front, front, 1 - front, 1 - front] / 2
    return M @ np.r_[delta, Fx, Mz]


def allocate(Fx, Mz, x, delta, F_nom, p=CAR, eps=1e-4):
    """Returns 4 wheel torques. F_nom: preferred forces (e.g. a fixed linear split); met exactly when feasible."""
    lo, hi = bounds(x, p)
    s = np.sqrt(eps)
    A = np.vstack([effect(delta, p), s * np.eye(4)])
    b = np.r_[Fx, Mz, s * np.asarray(F_nom, float)]
    return p.R * lsq_linear(A, b, bounds=(lo, hi), method="bvls").x


if __name__ == "__main__":
    import plant
    x = np.array(plant.init_state(0, 0, 0, 10.0))
    x[11] = 8.0                                         # cornering left at 8 m/s^2
    Fn = np.array([200.0, 300.0, 250.0, 400.0])
    Gm = effect(0.1)
    T = allocate(*(Gm @ Fn), x, 0.1, Fn)
    assert np.allclose(T / CAR.R, Fn, atol=1e-3), T      # feasible request met exactly, at F_nom
    lo, hi = bounds(x)
    T = allocate(1e5, 0.0, x, 0.1, Fn)                  # far beyond the tires: every bound must hold
    F = T / CAR.R
    assert np.all(F <= hi + 1e-6) and np.all(F >= lo - 1e-6) and np.allclose(F, hi, rtol=1e-3), (F, hi)
    print(f"bounds at 8 m/s^2: {np.round(hi)} N; saturated request -> {np.round(F)} N")
    print("allocation OK")
