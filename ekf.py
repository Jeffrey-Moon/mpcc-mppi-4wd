"""Velocity EKF on [vx, vy, r]: predict with the accelerometer, update with gyro, wheel speeds and a
linear-rear-tire vy pseudo-measurement. Pose is dead-reckoned outside the filter (drifts; fine in car frame)."""
import numpy as np

from config import CAR, DT_CTRL, SENSOR


class EKF:
    def __init__(self, x0, p=CAR, dt=DT_CTRL, cfg=SENSOR,
                 q=(0.5, 0.5, 0.5), r_vy=0.3, slip_gain=0.05):
        self.p, self.dt = p, dt
        self.pose = np.array(x0[:3], dtype=float)
        self.z = np.array(x0[3:6], dtype=float)
        self.P = np.eye(3) * 0.1
        self.Q = np.diag(np.square(q)) * dt
        self.r_w, self.k_slip, self.r_vy, self.r_g = cfg["wheel_sigma"], slip_gain, r_vy, cfg["gyro_sigma"]
        L = p.lf + p.lr
        self.Cr = p.B * p.C * p.mu * p.m * 9.81 * p.lf / L   # rear axle cornering stiffness (MF slope at 0)

    def step(self, imu, wheels, delta):
        """imu = (ax, ay, r) body frame; wheels = 4 surface speeds; returns a 12-vector shaped like the plant state."""
        vx, vy, r = self.z
        ax, ay, dt = imu[0], imu[1], self.dt
        self.z = self.z + dt * np.array([ax + r * vy, ay - r * vx, 0.0])
        F = np.eye(3) + dt * np.array([[0, r, vy], [-r, 0, -vx], [0, 0, 0]])
        self.P = F @ self.P @ F.T + self.Q
        p = self.p
        L = p.lf + p.lr
        # all wheels slip under drive/brake: least-slipping wheel, noise grows with |ax| (slip ~ force)
        vx_w = np.min(wheels) if ax > 0 else np.max(wheels)
        # steady rear axle in its linear range: Fy_r = Cr*(lr*r - vy)/vx = m*ay*lf/L
        vy_ps = p.lr * imu[2] - p.m * ay * p.lf * max(vx, 1.0) / (L * self.Cr)
        R = np.diag([self.r_w**2 + (self.k_slip * ax) ** 2, self.r_vy**2 + (0.05 * ay) ** 2, self.r_g**2])
        y = np.array([vx_w, vy_ps, imu[2]]) - self.z          # H = I
        K = self.P @ np.linalg.inv(self.P + R)
        self.z = self.z + K @ y
        self.P = (np.eye(3) - K) @ self.P
        vx, vy, r = self.z
        X, Y, psi = self.pose
        self.pose += dt * np.array([vx * np.cos(psi) - vy * np.sin(psi), vx * np.sin(psi) + vy * np.cos(psi), r])
        return np.r_[self.pose, self.z, np.asarray(wheels) / p.R, ax, ay]


if __name__ == "__main__":
    # one baseline lap on truth; the EKF rides along on the logged states and inputs
    import plant
    from controllers.baseline import PurePursuit
    from harness import run
    from perception import imu, wheel_speeds
    from tracks import generate

    tr = generate(0)
    res = run(PurePursuit(tr), tr)
    rng = np.random.default_rng(0)
    xs, us = res["x"][4::5], res["u"]          # log is 10 ms; state at the end of each 50 ms tick
    f = EKF(np.asarray(plant.init_state(*tr.xy[0], tr.psi[0])))
    est = np.array([f.step(imu(x, u, rng), wheel_speeds(x, rng), u[0]) for x, u in zip(xs, us)])
    err = est[:, 3:6] - xs[:, 3:6]
    rms = np.sqrt((err ** 2).mean(0))
    print(f"EKF RMS error: vx {rms[0]:.3f} m/s, vy {rms[1]:.3f} m/s, r {rms[2]:.4f} rad/s; "
          f"dead-reckoned pose drift after lap {np.linalg.norm(est[-1, :2] - xs[-1, :2]):.1f} m")
    # bounds are placeholders; wheel-speed-only vx is slip-limited (~0.4 m/s RMS on a hard lap)
    assert np.isfinite(est).all() and rms[0] < 0.5 and rms[1] < 0.5 and rms[2] < 0.02
    print("ekf OK")
