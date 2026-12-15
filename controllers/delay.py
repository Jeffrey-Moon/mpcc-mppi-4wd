"""Delay-aware wrapper: predict the current state from the old observation, then run the controller unchanged.

The observation at tick k is the state of tick k - n. The wrapper replays the n commands sent since then through a
prediction model. Default model: MPPI's double-track model (constant nominal mu, quasi-steady wheels), i.e. what a
controller may know. model="plant" replays the true plant: the ceiling, used only as a correctness check.
"""
import sys
from collections import deque
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import plant  # noqa: E402
from config import CAR, DT_CTRL  # noqa: E402
from controllers.mppi import _dt  # noqa: E402

N_SUB = 10


@partial(jax.jit, static_argnames="p")
def _tick(x, u, p):
    """One control period of the controller model, in the world frame (path frame with zero curvature)."""
    u = jnp.r_[jnp.clip(u[0], -p.max_steer, p.max_steer), jnp.clip(u[1:], -p.T_brake, p.T_max)]
    h = DT_CTRL / N_SUB

    def sub(z, _):
        (dz, ax, ay), _ = _dt(p, z, u, p.mu, 0.0)
        z = z + h * dz
        return z.at[3].max(0.0).at[6].set(ax).at[7].set(ay), None   # brakes never reverse the car
    z = jnp.r_[x[0], x[1], x[2], x[3], x[4], x[5], x[10], x[11]]
    z, _ = jax.lax.scan(sub, z, None, length=N_SUB)
    return jnp.r_[z[:6], jnp.full(4, z[3] / p.R), z[6:]]


class Predict:
    def __init__(self, controller, n_ticks, p=CAR, model="dt"):
        self.c, self.p, self.model = controller, p, model
        self.sent = deque(maxlen=n_ticks)   # starts empty: the first ticks replay only commands really sent

    def step(self, obs):
        x = jnp.asarray(obs["x"], float)
        for u in self.sent:
            x = plant.step(x, u, self.p)[0] if self.model == "plant" else _tick(x, u, self.p)
        u = np.asarray(self.c.step({**obs, "x": np.asarray(x)}), dtype=float)
        self.sent.append(jnp.asarray(u))
        return u


if __name__ == "__main__":
    import tuning
    from harness import run
    from tracks import generate
    tr = generate(0)
    tr.seed = 0
    for name in ("baseline", "mppi_dt", "mpcc"):
        mk = lambda: tuning.make(name, tuning.tuned(name), tr)[0]   # noqa: E731
        r0 = run(mk(), tr, t_max=6.0)
        r1 = run(Predict(mk(), 2, model="plant"), tr, obs_delay=0.1, t_max=6.0)
        err = np.abs(r0["x"] - r1["x"]).max()
        assert err < 1e-6, (name, err)   # a perfect predictor must cancel the delay exactly
        k = 60
        x = jnp.asarray(r0["x"][5 * k - 1])     # state at the end of tick k-1, then commands k, k+1
        z = x
        for u in r0["u"][k:k + 2]:
            z = _tick(z, jnp.asarray(u), CAR)
        e = np.abs(np.asarray(z) - r0["x"][5 * (k + 2) - 1])
        hold = np.abs(np.asarray(x) - r0["x"][5 * (k + 2) - 1])
        print(f"{name}: plant predictor {err:.1e}; controller model after 100 ms: position {np.hypot(*e[:2]):.3f} m "
              f"(no prediction {np.hypot(*hold[:2]):.2f} m), heading {e[2]:.4f} rad, yaw rate {e[5]:.3f} rad/s")
    print("delay OK")
