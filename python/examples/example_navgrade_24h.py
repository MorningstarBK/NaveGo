"""Navigation-grade RINS: 4 h GNSS-aided alignment at the quay, then 24 h free inertial.

    cd python && python examples/example_navgrade_24h.py [--scheme dual|single|none]
                 [--imu nav_high|nav_marine|nav] [--hours 24] [--seed 0] [--no-plot]

Target: horizontal position error < 1 nmi (1852 m) after 24 h without GNSS.
One 25 h run takes a few minutes (100 Hz IMU, exact truth generation).
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from pynavego.navgrade import NMI, NavConfig, run  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--scheme", default="dual")
ap.add_argument("--imu", default="nav_high")
ap.add_argument("--hours", type=float, default=24.0)
ap.add_argument("--align", type=float, default=4.0, help="GNSS-aided alignment (h)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--no-plot", action="store_true")
a = ap.parse_args()

cfg = NavConfig(imu=a.imu, scheme=a.scheme, t_align=a.align * 3600, t_free=a.hours * 3600,
                seed=a.seed, verbose=True)
t0 = time.time()
r = run(cfg)
s = r.summary()
print(f"\nIMU={a.imu}  rotation={a.scheme}  free-inertial {a.hours:.0f} h")
print(f"  final horizontal error : {s['final_m']:8.1f} m = {s['final_nmi']:.3f} nmi")
print(f"  max error (free phase) : {s['max_free_m']:8.1f} m = {s['max_free_m'] / NMI:.3f} nmi")
print(f"  filter 1-sigma (final) : {s['final_sigma_m']:8.1f} m")
print(f"  target 1 nmi           : {'MET' if s['final_m'] < NMI else 'NOT MET'}")
print(f"  run time {time.time() - t0:.0f} s")

if not a.no_plot:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    th = (r.t - cfg.t_align) / 3600
    fig, ax = plt.subplots(3, 1, figsize=(9, 9), sharex=True)
    ax[0].plot(th, r.horiz / NMI, label="horizontal error")
    ax[0].plot(th, 2 * np.hypot(r.sig_ned[:, 0], r.sig_ned[:, 1]) / NMI, "--", label="filter 2σ")
    ax[0].axhline(1.0, color="r", lw=0.8, label="1 nmi")
    ax[0].set_ylabel("nmi"); ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[1].plot(th, r.err_ned[:, 0], label="north"); ax[1].plot(th, r.err_ned[:, 1], label="east")
    ax[1].set_ylabel("m"); ax[1].legend(); ax[1].grid(alpha=0.3)
    ax[2].plot(th, np.rad2deg(r.err_att) * 3600)
    ax[2].set_ylabel("attitude err (arcsec)"); ax[2].legend(["N", "E", "D"]); ax[2].grid(alpha=0.3)
    ax[2].set_xlabel("time since GNSS loss (h)")
    fig.suptitle(f"{a.imu}, rotation={a.scheme}")
    fig.tight_layout()
    out = f"navgrade_{a.imu}_{a.scheme}.png"
    fig.savefig(out, dpi=120)
    print("  figure:", out)
