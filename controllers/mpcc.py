"""MPCC in acados (SQP-RTI): the offline minimum-time problem cut to a look-ahead of L metres, re-solved at 20 Hz.

Spatial horizon: N stages of ds = L/N in arc length s, so the plan never extends past what the sensor can see.
Stage cost = time (1/s_dot) + input-rate regularization. Prediction model (shared by all controllers):
single-track + yaw moment, Pacejka pure-slip lateral forces, Fx split front/rear by axle load, friction ellipse per
axle (with the yaw-moment force difference on the worse wheel), car footprint inside the cones, power limit.
State x = [n, xi, vx, vy, r, delta, Fx, Mz] (Fx in kN, Mz in kNm: QP scaling); u = d/dt of [delta, Fx, Mz];
parameters [kappa, mu].
"""
import ctypes
import os
import time
from pathlib import Path

import casadi as ca
import numpy as np

ACADOS = Path(os.environ.setdefault("ACADOS_SOURCE_DIR", str(Path.home() / "workspace" / "acados")))
for _lib in ("libblasfeo.so", "libhpipm.so", "libacados.so"):   # instead of LD_LIBRARY_PATH
    ctypes.CDLL(str(ACADOS / "lib" / _lib), mode=ctypes.RTLD_GLOBAL)
from acados_template import AcadosModel, AcadosOcp, AcadosOcpSolver  # noqa: E402

from allocation import allocate, load_split  # noqa: E402
from controllers.mppi import _axle_fy, _m_lon  # noqa: E402
from config import CAR, CONE_RANGE, DT_CTRL, G  # noqa: E402
from controllers.baseline import speed_profile  # noqa: E402
from reference import footprint  # noqa: E402
from scoring import CONE_R  # noqa: E402
from tracks import DS, project  # noqa: E402

BUILD = Path(__file__).resolve().parent.parent / "build"


class _CA:   # casadi with numpy's names, so the shared tire code runs symbolically
    sin, cos, sqrt, arctan = ca.sin, ca.cos, ca.sqrt, ca.atan
N_STAGES = 20
RATE = [4.0, 50.0, 20.0]   # |d/dt| bounds: rad/s, kN/s, kNm/s (generous: the plant has no rate limits)


def model(p=CAR):
    n, xi, vx, vy, r, d, Fx, Mz = (ca.SX.sym(k) for k in ("n", "xi", "vx", "vy", "r", "delta", "Fx", "Mz"))
    x = ca.vertcat(n, xi, vx, vy, r, d, Fx, Mz)
    Fx, Mz = 1e3 * Fx, 1e3 * Mz              # model in N, decision variables in kN / kNm
    u = ca.SX.sym("u", 3)
    kap, mu = ca.SX.sym("kappa"), ca.SX.sym("mu")
    L = p.lf + p.lr
    W = p.m * G + 0.5 * p.rho * p.ClA * vx**2
    Fzf, Fzr = W * p.lr / L - Fx * p.h / L, W * p.lf / L + Fx * p.h / L
    front = Fzf / W                          # Fx split by axle load, so both axles use the same friction share

    Fyf, Fyr = _axle_fy(p, mu, Fzf, Fzr, d, vx, vy, r, _CA)   # shared with MPPI: no force on a parked car
    Fxf, Fxr = front * Fx, (1 - front) * Fx
    ax = (Fxf * ca.cos(d) - Fyf * ca.sin(d) + Fxr - 0.5 * p.rho * p.CdA * vx**2) / _m_lon(p)   # + wheel inertia
    sdot = ca.fmax((vx * ca.cos(xi) - vy * ca.sin(xi)) / (1 - n * kap), 0.5)   # floor: no NaN if a plan turns sideways
    f_t = ca.vertcat(vx * ca.sin(xi) + vy * ca.cos(xi), r - kap * sdot, ax + r * vy,
                     (Fxf * ca.sin(d) + Fyf * ca.cos(d) + Fyr) / p.m - r * vx,
                     (p.lf * (Fxf * ca.sin(d) + Fyf * ca.cos(d)) - p.lr * Fyr + Mz) / p.Iz)
    m = AcadosModel()
    m.name = "mpcc"
    m.x, m.u, m.p = x, u, ca.vertcat(kap, mu)
    m.f_expl_expr = ca.vertcat(f_t, u) / sdot                       # d/ds; input rates are per second
    m.xdot = ca.SX.sym("xdot", 8)
    m.f_impl_expr = m.xdot - m.f_expl_expr   # implicit integrator: per metre the tires get stiff as 1/v^2
    dF = Mz / p.tw                                                   # extra force on the worse wheel's axle pair
    fric = [((Fa + sgn * dF) ** 2 + Fy**2) / (mu * Fz) ** 2
            for Fa, Fy, Fz in ((Fxf, Fyf, Fzf), (Fxr, Fyr, Fzr)) for sgn in (1, -1)]
    # per-wheel torque [kNm] on each axle's worse wheel: load-based split plus the yaw-moment difference
    T_wheel = [1e-3 * p.R * (Fa / 2 + sgn * Mz / (2 * p.tw)) for Fa in (Fxf, Fxr) for sgn in (1, -1)]
    m.con_h_expr = ca.vertcat(*footprint(n, xi, kap), *fric, Fx * vx * 1e-3, *T_wheel)   # power in kW
    m.cost_y_expr = ca.vertcat(ca.sqrt(1 / sdot), u)                # residual^2 = dt/ds = time per metre
    return m


def build(p=CAR, lookahead=CONE_RANGE, margin=0.1, width=3.0):
    ocp = AcadosOcp()
    ocp.model = model(p)
    ocp.solver_options.N_horizon = N_STAGES
    ocp.solver_options.tf = lookahead
    ocp.parameter_values = np.array([0.0, p.mu])
    ocp.cost.cost_type = "NONLINEAR_LS"
    ocp.cost.W = np.diag([1.0, 1.0, 1e-3, 1e-2])                     # time; steer, Fx [kN], Mz [kNm] rates per s
    ocp.cost.yref = np.zeros(4)
    ocp.cost.cost_type_e = "LINEAR_LS"
    ocp.cost.Vx_e, ocp.cost.W_e, ocp.cost.yref_e = np.zeros((1, 8)), np.zeros((1, 1)), np.zeros(1)
    c = ocp.constraints
    c.x0 = np.zeros(8)
    Fmax, Fmin, Mmax = 4e-3 * p.T_max / p.R, -4e-3 * p.T_brake / p.R, 2e-3 * p.tw * p.T_max / p.R
    c.idxbx = np.array([1, 2, 5, 6, 7])
    c.lbx = np.array([-1.0, 1.0, -p.max_steer, Fmin, -Mmax])
    c.ubx = np.array([1.0, 45.0, p.max_steer, Fmax, Mmax])
    c.idxbu = np.arange(3)
    c.lbu, c.ubu = -np.array(RATE), np.array(RATE)
    lim = width / 2 - CONE_R - margin
    c.lh = np.r_[[-lim] * 6, [-1e9] * 4, -1e9, [-1e-3 * p.T_brake] * 4]
    c.uh = np.r_[[lim] * 6, [1.0] * 4, p.P_max * 1e-3, [1e-3 * p.T_max] * 4]
    nh = len(c.lh)
    c.idxsh = np.arange(nh)                                          # all soft: never infeasible
    c.idxbx_e, c.lbx_e, c.ubx_e = np.array([2]), np.array([1.0]), np.array([45.0])   # terminal speed (set per solve)
    c.idxsbx_e = np.array([0])
    ocp.cost.zl = ocp.cost.zu = np.r_[[100.0] * 6, [1e3] * 4, 1.0, [10.0] * 4]
    ocp.cost.Zl = ocp.cost.Zu = np.r_[[1e3] * 6, [1e4] * 4, 1e-2, [100.0] * 4]
    ocp.cost.zl_e = ocp.cost.zu_e = np.array([1e3])   # terminal speed: brakeable for what lies past the horizon
    ocp.cost.Zl_e = ocp.cost.Zu_e = np.array([1e3])
    o = ocp.solver_options
    o.qp_solver = "PARTIAL_CONDENSING_HPIPM"
    o.nlp_solver_type = "SQP_RTI"
    o.hessian_approx = "GAUSS_NEWTON"
    o.integrator_type = "IRK"
    o.sim_method_num_stages, o.sim_method_num_steps = 2, 3   # 1 step/stage: the plan zig-zags on integration error
    o.qp_solver_iter_max = 100
    o.hpipm_mode = "ROBUST"
    o.levenberg_marquardt = 1e-2   # the GN Hessian only sees time and input rates: regularize the rest
    d = BUILD / f"acados_mpcc_L{lookahead:g}_{os.getpid()}"   # per process: parallel workers would race on one dir
    ocp.code_export_directory = str(d)
    return AcadosOcpSolver(ocp, verbose=False)


_SOLVERS, _OWNER = {}, {}


class MPCC:
    def __init__(self, track, p=CAR, tv=True, qp=False, lookahead=CONE_RANGE, mu_model=None, grip=0.95, iters=1,
                 margin=0.25, w_rate=(1.0, 1e-3, 1e-2), lm=1e-2):
        """grip: fraction of the model friction the plan may use (ellipse and terminal speed); E6's knob.
        margin: extra clearance to the cones [m]. w_rate: cost on steer, Fx [kN], Mz [kNm] rates per second
        (per metre of horizon; the time term is ~1 s over the horizon). iters: SQP iterations per tick, lm:
        Levenberg-Marquardt damping. One damped RTI step leaves the plan under-converged (week-7 diagnosis: it
        accelerates gently); more iterations / less damping are faster but less robust and cost solve time."""
        self.tr, self.p, self.tv, self.qp, self.L, self.iters = track, p, tv, qp, lookahead, iters
        self.mu = p.mu if mu_model is None else mu_model
        key = (p, lookahead)
        if key not in _SOLVERS:
            _SOLVERS[key] = build(p, lookahead, width=track.width)
        self.S = _SOLVERS[key]
        _OWNER[key] = self     # one live MPCC per solver: a second one would silently share its state
        self.key = key
        self.S.reset()
        self.S.options_set("levenberg_marquardt", lm)   # set every time: the solver is shared per process
        self.ds = lookahead / N_STAGES
        self.v_prof = speed_profile(track.kappa, self.mu, grip, v_max=45.0)
        for k in range(N_STAGES):
            self.S.cost_set(k, "W", np.diag([1.0, *w_rate]))
        lim = track.width / 2 - CONE_R - margin
        for k in range(1, N_STAGES):
            self.S.constraints_set(k, "uh", np.r_[[lim] * 6, [grip**2] * 4, p.P_max * 1e-3, [1e-3 * p.T_max] * 4])
        self.cmd = np.zeros(3)                       # last [delta, Fx, Mz]
        self.i, self.s_prev, self.warm, self.plan, self.plan_s = None, None, False, None, 0.0
        self.solve_times, self.status = [], []
        for k in range(N_STAGES):   # TV off: Mz starts at 0 (cmd) and its rate is held ~0 (lb == ub trips HPIPM)
            self.S.constraints_set(k, "lbu", -np.array(RATE) * [1, 1, 1 if tv else 1e-4])
            self.S.constraints_set(k, "ubu", np.array(RATE) * [1, 1, 1 if tv else 1e-4])

    def torques(self, cmd, vx):
        """[delta, Fx kN, Mz kNm] -> [delta, T x4], with the model's load-based front/rear split."""
        return load_split(cmd[0], 1e3 * cmd[1], 1e3 * cmd[2], vx, self.p)

    def step(self, obs):
        assert _OWNER[self.key] is self, "another MPCC with the same (car, look-ahead) took over this solver"
        x = np.asarray(obs["x"])
        tr, S, N, ds = self.tr, self.S, N_STAGES, self.ds
        self.i, n = project(tr, x[:2], self.i)
        t_hat = np.array([np.cos(tr.psi[self.i]), np.sin(tr.psi[self.i])])
        s = (self.i * DS + (x[:2] - tr.xy[self.i]) @ t_hat) % tr.length
        xi = (x[2] - tr.psi[self.i] + np.pi) % (2 * np.pi) - np.pi
        x0 = np.r_[n, xi, max(x[3], 1.0), x[4], x[5], self.cmd]
        if not self.warm:
            for k in range(N + 1):
                S.set(k, "x", x0)
            self.warm = True
        else:   # shift the last plan by the distance travelled
            sh = int(round(((s - self.s_prev) % tr.length) / ds))
            if 0 < sh < N:
                xs = [S.get(k, "x") for k in range(N + 1)]
                us = [S.get(k, "u") for k in range(N)]
                for k in range(N + 1):
                    S.set(k, "x", xs[min(k + sh, N)])
                for k in range(N):
                    S.set(k, "u", us[min(k + sh, N - 1)])
        self.s_prev = s
        S.set(0, "lbx", x0)
        S.set(0, "ubx", x0)
        for k in range(N + 1):
            kap = np.interp((s + k * ds) % tr.length, tr.s, tr.kappa, period=tr.length)
            S.set(k, "p", np.array([kap, self.mu]))
        v_term = np.interp((s + self.L) % tr.length, tr.s, self.v_prof, period=tr.length)
        S.constraints_set(N, "ubx", np.array([max(v_term, 1.0)]))
        t0 = time.perf_counter()
        for _ in range(self.iters):   # iters > 1: repeated RTI = SQP iterations
            st = S.solve()
        self.status.append(st)
        self.solve_times.append(time.perf_counter() - t0)
        kf_next = max(x[3], 1.0) * DT_CTRL / ds
        if self.status[-1] not in (0, 2):   # QP failed: drop the iterate, re-init next tick, follow the last good plan
            S.reset()
            self.warm = False
            if self.plan is not None:
                kf = min(((s - self.plan_s) % tr.length) / ds + kf_next, N)
                self.cmd = np.array([np.interp(kf, np.arange(N + 1), self.plan[:, j]) for j in range(3)])
            return self.torques(self.cmd, x[3])
        self.plan = np.array([S.get(k, "x")[5:] for k in range(N + 1)])
        self.plan_s = s
        # command at the distance covered during the next control period
        kf = min(kf_next, N)
        k0 = int(kf)
        a, b = S.get(k0, "x")[5:], S.get(min(k0 + 1, N), "x")[5:]
        self.cmd = a + (kf - k0) * (b - a)
        if not self.tv:
            self.cmd[2] = 0.0
        if x[3] < 1.0:   # the plan clamps vx >= 1; never brake a car that has stopped
            self.cmd[1] = max(self.cmd[1], 0.0)
        u = self.torques(self.cmd, x[3])
        if self.qp:
            from allocation import effect
            F_lin = u[1:] / self.p.R
            u[1:] = allocate(*(effect(u[0], self.p) @ F_lin), x, u[0], F_lin, self.p)
        return u


if __name__ == "__main__":
    import tuning
    from harness import run
    from reference import reference
    from scoring import score
    from tracks import TUNING_SEEDS, generate

    def report(name, c, r, tr, t_opt):
        sc = score(r, tr, t_opt=t_opt)
        st = np.array(c.solve_times) * 1e3
        print(f"{name}: lap {r['lap_time']}, gap {sc.get('gap_pct', np.nan):.1f}% (incl. penalties), cones "
              f"{sc['cones_hit']}, off {sc['off_course']}; solve mean {st.mean():.1f} / p99 {np.percentile(st, 99):.1f}"
              f" / max {st.max():.1f} ms, {np.sum(st > 50)} over 50 ms, {np.sum(np.array(c.status) != 0)} non-zero status")
        return sc, st

    for seed in TUNING_SEEDS:
        tr = generate(seed)
        c, _ = tuning.make("mpcc", tuning.tuned("mpcc"), tr)   # best known weights (defaults were the week-5 car's)
        r = run(c, tr)
        sc, st = report(f"seed {seed}", c, r, tr, float(reference(seed)["t_lap"]))
        assert r["finished"] and sc["off_course"] == 0, sc
        assert np.percentile(st, 99) < 50, "not real-time"
    # known open issues (week 6 tuning): printed, not asserted
    tr = generate(0)
    t_fly = float(reference(0, standing=False)["t_lap"])
    c, _ = tuning.make("mpcc", tuning.tuned("mpcc"), tr)
    r = run(c, tr, laps=10, t_max=400)
    report("seed 0, 10 laps", c, r, tr, None)
    print(f"  finished {r['finished']}; flying t_opt {t_fly:.2f} s/lap")
    c = MPCC(tr, lookahead=60.0)
    r = run(c, tr)
    report("seed 0, 60 m look-ahead", c, r, tr, float(reference(0)["t_lap"]))
    print("mpcc OK")
