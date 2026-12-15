"""Shared settings. Values marked PLACEHOLDER must be replaced with PER data."""
from typing import NamedTuple

G = 9.81
DT_PLANT = 1e-3   # plant integration step [s]
DT_CTRL = 0.05    # control period, 20 Hz [s]

TRACK_WIDTH = 3.0   # FS minimum [m]
CONE_RANGE = 20.0   # PLACEHOLDER: reliable cone range R [m], from real sensor
LATENCY = 0.10      # PLACEHOLDER: measured pipeline delay [s]
CAR_LENGTH, CAR_WIDTH = 2.9, 1.4   # PLACEHOLDER footprint for cone-hit checks [m]

# FROZEN before tuning (week 6): planning look-ahead per event [m], never past the cone range R
LOOKAHEAD = {"trackdrive": CONE_RANGE}


class Car(NamedTuple):
    """PER 4WD car, from SuboptimumG parameters/car.yaml + vehicle_setup.yaml via tools/per_import.py
    (data/per/car.json). ESTIMATE marks values PER does not record. Placeholder-car results: results/placeholder_car/."""
    m: float = 275.0        # mass [kg]
    Iz: float = 121.0       # ESTIMATE: yaw inertia, placeholder 110 scaled by mass [kg m^2]
    lf: float = 0.7803      # CG -> front axle = wb * rear weight share [m]
    lr: float = 0.7497      # CG -> rear axle [m]
    tw: float = 1.176       # mean of front/rear track [m]
    h: float = 0.264        # CG height [m]
    rsd_f: float = 0.53     # front roll stiffness share (275.6 / 520)
    R: float = 0.1994       # 7.85 in tire radius [m]
    Iw: float = 0.1864      # rim + tire + gearbox + motor * ratio^2 [kg m^2]
    # tire, Pacejka magic formula on combined slip: F = mu(Fz)*Fz*sin(C*atan(B*s - E*(B*s - atan(B*s)))), with the
    # longitudinal component scaled by mu_x. mu(Fz) = PER's TTC fit 1.67 - 2.82666e-4 Fz - 7.66113e-8 Fz^2,
    # written about Fz_ref so mu is the value at Fz_ref (E2 scales the whole curve). Plant + optimum only:
    # controller models use the constant mu (their tuned grip absorbs the difference).
    mu: float = 1.398       # mu_lat at Fz_ref
    Fz_ref: float = 792.6   # static + 15 m/s aero load per wheel [N]
    mu_k1: float = -2.8909e-4   # d(mu/mu_ref)/dFz at Fz_ref [1/N]
    mu_k2: float = -5.4807e-8   # [1/N^2]
    mu_x: float = 0.87      # mu_long / mu_lat
    B: float = 10.0         # ESTIMATE (shape not in PER data)
    C: float = 1.5          # ESTIMATE
    E: float = 0.5          # ESTIMATE
    # aero
    rho: float = 1.2
    ClA: float = 3.5        # cl * frontal area [m^2]
    CdA: float = 1.7        # cd * frontal area [m^2]
    Crr: float = 0.02       # rolling resistance coefficient (car.yaml rolling_coeff)
    # motors (per wheel, at the wheel)
    T_max: float = 343.7    # 32 Nm DTI motor * 10.96 gear ratio * 0.98 chain [Nm]
    T_brake: float = 600.0  # ESTIMATE: braking torque; brakes are grip-limited in practice [Nm]
    P_max: float = 70.59e3  # 79 kW DC-bus limit * 0.97 * 0.94 * 0.98 drive efficiency, at the wheels [W]
    w_max: float = 191.1    # wheel speed cap: 20000 rpm motor / 10.96 gear ratio (38.1 m/s) [rad/s]
    max_steer: float = 0.474  # mean road-wheel angle at full lock (29.4 / 24.9 deg) [rad]
    # numerics
    tau_lt: float = 0.02    # load-transfer lag, stands in for pitch/roll dynamics [s]
    v_eps: float = 1.0      # slip denominator floor at low speed [m/s]


CAR = Car()


def mu_fz(Fz, p):
    """Peak friction coefficient at normal load Fz (numpy, jax and casadi alike)."""
    d = Fz - p.Fz_ref
    return p.mu * (1 + p.mu_k1 * d + p.mu_k2 * d * d)

# PLACEHOLDER sensor noise: fit cone values from the CV-course detector, IMU/wheel from datasheets
SENSOR = dict(
    fov=1.05,              # half field of view [rad] (~60 deg)
    range_sigma=(0.03, 0.01),   # range noise sigma = a + b*range [m]
    bearing_sigma=0.005,   # [rad]
    p_drop=0.05,           # per-cone miss probability per frame
    p_swap=0.02,           # color swap probability
    fp_rate=0.2,           # mean false positives per frame (Poisson)
    acc_sigma=0.2,         # accelerometer [m/s^2]
    gyro_sigma=0.005,      # [rad/s]
    wheel_sigma=0.05,      # wheel surface speed w*R [m/s]
)
