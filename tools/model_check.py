"""Where does our endurance optimum gain on SuboptimumG? Writes data/per/model_check.json:
full-lane optimum -> optimum held near the GPS line -> SuboptimumG on our track -> SuboptimumG on PER's track
(their IMU-radius grid) -> real driver. Needs .venv_subg (tools/per_import.py).
    python tools/model_check.py
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

from config import CAR  # noqa: E402
from reference import min_time, reference  # noqa: E402
from tracks import DS, real  # noqa: E402

LINE_MARGIN = 0.4   # leaves +-0.29 m for the car's centre (0.6 is infeasible in the 4.4 m corners)

if __name__ == "__main__":
    tr = real("per_endurance")
    f = ROOT / "data" / "per" / "tracks" / "endurance_ours.npz"
    np.savez(f, x=tr.xy[:, 0], y=tr.xy[:, 1], radius=np.minimum(1 / np.maximum(np.abs(tr.kappa), 1e-9), 300.0), ds=DS)
    out = subprocess.run([str(ROOT / ".venv_subg" / "bin" / "python"), str(ROOT / "tools" / "per_import.py"),
                          "--lapsim-track", str(f)], capture_output=True, text=True, check=True).stdout
    lap = json.loads((ROOT / "data" / "per" / "lapsim.json").read_text())
    res = dict(
        optimum_full_lane=float(reference("per_endurance", standing=False)["t_lap"]),
        optimum_on_line=float(min_time(tr, CAR, standing=False, margin=LINE_MARGIN)["t_lap"]),
        lapsim_our_track=json.loads(out.strip().splitlines()[-1])["t_lap"],
        lapsim_per_track=lap["endurance_flying"],
        lapsim_speed_limit=lap["endurance_flying_speed_limit"],
        real_driver=lap["real_endurance_lap"],
        our_track_m=tr.length,
    )
    (ROOT / "data" / "per" / "model_check.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
