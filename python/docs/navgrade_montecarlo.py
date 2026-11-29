"""Monte Carlo of the navigation-grade RINS over 24 h free inertial -> docs/navgrade_mc.json.

    cd python && python docs/navgrade_montecarlo.py --runs 12 --cases nav_high:dual nav_high:none
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from pynavego.navgrade import NavConfig, run  # noqa: E402


def job(args):
    imu, scheme, align, seed, hours = args
    cfg = NavConfig(imu=imu, scheme=scheme, seed=seed, t_align=align * 3600, t_free=hours * 3600,
                    record_every=60.0)
    r = run(cfg)
    i = r.t >= cfg.t_align
    step = 10  # 10 min
    return dict(imu=imu, scheme=scheme, align=align, seed=seed, case=f"{imu}:{scheme}:{align:g}",
                t_h=((r.t[i][::step] - cfg.t_align) / 3600).round(4).tolist(),
                horiz=r.horiz[i][::step].round(1).tolist(),
                sigma=np.hypot(r.sig_ned[i, 0], r.sig_ned[i, 1])[::step].round(1).tolist(),
                final=float(r.horiz[-1]), max=float(r.horiz[i].max()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=12)
    ap.add_argument("--hours", type=float, default=24.0)
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--cases", nargs="+", default=["nav_high:dual:4"],
                    help="imu:scheme:align_hours[:runs]")
    ap.add_argument("--out", default=os.path.join(HERE, "navgrade_mc.json"))
    a = ap.parse_args()
    jobs = []
    for c in a.cases:
        f = c.split(":")
        n = int(f[3]) if len(f) > 3 else a.runs
        jobs += [(f[0], f[1], float(f[2]), s, a.hours) for s in range(n)]
    res = json.load(open(a.out)) if os.path.exists(a.out) else []
    with Pool(a.procs) as p:
        for d in p.imap_unordered(job, jobs):
            res = [x for x in res if not (x["case"] == d["case"] and x["seed"] == d["seed"])] + [d]
            json.dump(res, open(a.out, "w"))
            print(f"{d['case']:18s} seed={d['seed']:2d} final={d['final']:8.1f} m "
                  f"max={d['max']:8.1f} m", flush=True)
    for c in a.cases:
        key = ":".join(c.split(":")[:3])
        f = np.array([x["final"] for x in res if x["case"] == key])
        print(f"{c}: n={len(f)} median={np.median(f):.0f} m  95%={np.percentile(f, 95):.0f} m  "
              f"max={f.max():.0f} m  P(<1nmi)={np.mean(f < 1852):.2f}")
