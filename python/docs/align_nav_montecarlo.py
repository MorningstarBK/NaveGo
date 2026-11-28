"""Monte Carlo: navigation after static alignment (examples/example_static_alignment.run_case).

Run from python/:  python docs/align_nav_montecarlo.py [n_seeds]  -> docs/align_nav_montecarlo.json
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "examples"))
from example_static_alignment import run_case  # noqa: E402


def one(args):
    seed, aid = args
    out = run_case(aid=aid, seed=seed)
    return aid, {m: dict(yaw0=r["yaw_err0"], tilt0=r["tilt_err0"], hor_end=float(r["hor"][-1]),
                         hor_max=float(r["hor"].max()), yaw_end=float(r["att"][-1, 2]))
                 for m, r in out.items()}


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    jobs = [(s, aid) for aid in ("none", "mag") for s in range(n)]
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(one, jobs))
    data = {}
    for aid, r in res:
        for m, v in r.items():
            data.setdefault(aid, {}).setdefault(m, []).append(v)
    json.dump(data, open(os.path.join(HERE, "align_nav_montecarlo.json"), "w"))
    for aid, d in data.items():
        print("aid:", aid)
        for m, runs in d.items():
            y0 = np.array([x["yaw0"] for x in runs]); he = np.array([x["hor_end"] for x in runs])
            ye = np.array([x["yaw_end"] for x in runs])
            print(f"  {m:14s} yaw0 rms {np.sqrt(np.mean(y0**2)):7.2f}  yaw_end rms {np.sqrt(np.mean(ye**2)):7.2f}"
                  f"  hor_end median {np.median(he):8.0f}  p90 {np.percentile(he, 90):8.0f}")
