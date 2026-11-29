"""24 h error budget (covariance sensitivity analysis) -> docs/navgrade_budget.json.

    cd python && python docs/navgrade_budget.py --imu nav_marine --align 4
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from pynavego.navgrade import NavConfig, run  # noqa: E402
from pynavego.navgrade.budget import error_budget  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--imu", default="nav_marine")
ap.add_argument("--scheme", default="dual")
ap.add_argument("--align", type=float, default=4.0)
ap.add_argument("--out", default=os.path.join(HERE, "navgrade_budget.json"))
a = ap.parse_args()
cfg = NavConfig(imu=a.imu, scheme=a.scheme, t_align=a.align * 3600, record_model=True, record_every=60)
r = run(cfg)
t, b, tot = error_budget(r, every=1800)
key = f"{a.imu}:{a.scheme}:{a.align:g}"
db = json.load(open(a.out)) if os.path.exists(a.out) else {}
db[key] = dict(t_h=((t - cfg.t_align) / 3600).tolist(), total=tot.tolist(),
               parts={n: v.tolist() for n, v in b.items()}, final_err=r.final_horiz())
json.dump(db, open(a.out, "w"), indent=1)
print(key, "sigma(24h) =", round(tot[-1]), "m")
for n, v in sorted(b.items(), key=lambda x: -x[1][-1]):
    print(f"  {n:50s} {v[-1]:7.0f} m")
