"""Import PER's car and real tracks from SuboptimumG (the team's lap sim) into data/per/.

Runs in its own venv (SuboptimumG needs Python >= 3.12 and perda@main); our code only reads the outputs:
    uv venv .venv_subg --python 3.12 && uv pip install -p .venv_subg -r ~/workspace/per/SuboptimumG/requirements.txt
    .venv_subg/bin/python tools/per_import.py [--subg ~/workspace/per/SuboptimumG]
Writes data/per/car.json (our Car fields), tracks/<event>.npz (x, y, their filtered radius) and lapsim.json
(SuboptimumG's quasi-steady-state lap times: an independent check of our minimum-time optimum).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent.parent / "data" / "per"
G = 9.81


def car_fields(car, ack):
    """Our config.Car fields from SuboptimumG's vehicle model. Iz, B/C/E, T_brake, tau_lt, v_eps stay ours."""
    v = car.params
    mot, pw, tire = v.pwrtn.motor, v.pwrtn, v.tires
    R = tire.tire_radius * 0.0254
    eta_mech = mot.chain_efficiency                                        # motor shaft -> wheel
    eta_dc = mot.moc_efficiency * mot.motor_efficiency * mot.chain_efficiency   # DC bus -> wheel
    L = v.wb
    # their TTC fit (suboptimumg/vehicle/suspension/tire.py) mu_lat = c0 + c1 Fz + c2 Fz^2, rewritten about the
    # static + 15 m/s aero load per wheel: mu(Fz) = mu * (1 + k1 d + k2 d^2), d = Fz - Fz_ref (config.mu_fz)
    rho, c1, c2 = 1.2, -2.82666e-4, -7.66113e-8
    Fz = (v.mass * G + 0.5 * rho * v.aero.cl * v.aero.front_area * 15.0**2) / 4
    mu = tire.mu_lat_zero_load + c1 * Fz + c2 * Fz**2
    kf, kr = v.sus.front_roll_stiffness_k, v.sus.rear_roll_stiffness_k
    return dict(
        m=float(v.mass),
        Iz=round(110.0 * v.mass / 250.0, 1),          # ESTIMATE: placeholder scaled by mass (not in car.yaml)
        lf=float(L * v.w_distr_b), lr=float(L * (1 - v.w_distr_b)),
        tw=float(v.track), h=float(v.cg_h),
        rsd_f=float(kf / (kf + kr)),
        R=float(R),
        Iw=float(tire.moi_rim + tire.moi_tire + pw.moi_gb + mot.moi_motor * pw.ratio**2),
        mu=float(mu), Fz_ref=float(Fz), mu_k1=float((c1 + 2 * c2 * Fz) / mu), mu_k2=float(c2 / mu),
        mu_x=float(tire.mu_long_lat_ratio),
        rho=rho,
        Crr=float(v.rolling_coeff),
        ClA=float(v.aero.cl * v.aero.front_area), CdA=float(v.aero.cd * v.aero.front_area),
        T_max=float(mot.max_torque * pw.ratio * eta_mech),
        P_max=float(v.accum.total_pow_lim * eta_dc),
        w_max=float(mot.max_rpm / pw.ratio * 2 * np.pi / 60),
        max_steer=float(np.deg2rad(np.mean(np.abs(ack[[0, -1], 1])))),   # mean wheel angle at full lock
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subg", default=str(Path.home() / "workspace/per/SuboptimumG"))
    ap.add_argument("--lapsim-track", help="npz (x, y, radius, ds): print SuboptimumG's flying lap on it and exit")
    a = ap.parse_args()
    sys.path.insert(0, a.subg)
    import yaml
    from suboptimumg.compsim.lap import lapsim
    from suboptimumg.yaml import load_competition_from_yaml
    par = Path(a.subg) / "parameters"
    comp = load_competition_from_yaml(str(par / "car.yaml"), str(par / "competition.yaml"))
    car = comp.mycar
    if a.lapsim_track:   # tools/model_check.py: their lap sim on our smoothed track
        from suboptimumg.track import SampledTrackInput, from_sampled
        d = np.load(a.lapsim_track)
        tr = from_sampled(SampledTrackInput(distance_step=float(d["ds"]), radius=d["radius"].tolist(),
                                            x_m=d["x"].tolist(), y_m=d["y"].tolist()), 0.1)
        print(json.dumps(dict(t_lap=float(lapsim(car, tr).lap_t[-1]))))
        return
    (OUT / "tracks").mkdir(parents=True, exist_ok=True)

    ack = np.array(yaml.safe_load(open(par / "vehicle_setup.yaml"))["steering"]["ackermann"]["data"])
    fields = car_fields(car, ack)
    (OUT / "car.json").write_text(json.dumps(fields, indent=1))
    for ev in ("endurance", "skidpad", "accel"):
        tr = getattr(comp, ev)
        np.savez(OUT / "tracks" / f"{ev}.npz", x=tr.x_m, y=tr.y_m, radius=tr.radius, ds=tr.distance_step)

    r = lapsim(car, comp.endurance)   # speed trace for the v(s) figure
    np.savez(OUT / "tracks" / "endurance_lapsim.npz", s=np.cumsum(r.lap_dxs), v=r.lap_vels, t=r.lap_t)
    src = yaml.safe_load(open(par / yaml.safe_load(open(par / "competition.yaml"))["tracks"]["endurance"]["path"]))
    sc = comp.scoring
    lap = dict(
        accel=comp.accel_event().tyour,
        skidpad=comp.skidpad_event().tyour,
        endurance_standing=float(lapsim(car, comp.endurance, initial_velocity=1.0).lap_t[-1]),
        endurance_flying=float(lapsim(car, comp.endurance).lap_t[-1]),
        endurance_flying_speed_limit=float(lapsim(car, comp.endurance, use_speed_limit=True).lap_t[-1]),
        speed_limit=float(car.params.pwrtn.speed_limit),
        real_endurance_lap=float(src["source"]["lap_time_s"]), real_endurance_log=src["source"]["log_name"],
        fsae_best_accel=sc.accel.event_best_time, fsae_best_skidpad=sc.skidpad.event_best_time,
        source_commit=_commit(a.subg),
    )
    (OUT / "lapsim.json").write_text(json.dumps(lap, indent=1))
    print(json.dumps(fields, indent=1))
    print(json.dumps(lap, indent=1))


def _commit(repo):
    import subprocess
    return subprocess.run(["git", "-C", repo, "log", "-1", "--format=%h %ad", "--date=short"],
                          capture_output=True, text=True).stdout.strip()


if __name__ == "__main__":
    main()
