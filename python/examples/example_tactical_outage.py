"""Tactical-grade IMU, ground vehicle, 440 s, GNSS lost for good after 40 s, nothing else aiding.

Run from the python/ folder:  python examples/example_tactical_outage.py [--mc 10] [--no-plot]
Scenarios:
  A. INS only                          (no aiding at all; upper bound)
  B. INS/GNSS, GNSS lost after 40 s    (main scenario)
  C. INS/GNSS, GNSS never lost         (reference; lower bound)
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from pynavego.fusion import initial_state, run_fusion  # noqa: E402
from pynavego.metrics import nav_errors, rmse  # noqa: E402
from pynavego.sim import generate_ground_trajectory, simulate_gnss, simulate_imu  # noqa: E402


def run_scenarios(ref, seed, outage_start):
    imu, _ = simulate_imu(ref, "tactical", seed=seed)
    init = initial_state(ref)
    gnss_out = simulate_gnss(ref, outages=[(outage_start, ref.t[-1] + 1.0)], seed=seed + 1000)
    gnss_full = simulate_gnss(ref, seed=seed + 1000)
    res = {
        "A: INS only": run_fusion(imu, init),
        "B: INS/GNSS, outage": run_fusion(imu, init, gnss=gnss_out),
        "C: INS/GNSS, no outage": run_fusion(imu, init, gnss=gnss_full),
    }
    return {k: (r, nav_errors(r, ref)) for k, r in res.items()}, imu, gnss_out


def stats(err, ref, t_out):
    after = ref.t >= t_out
    return dict(hor_rmse=rmse(err["horizontal"], after), hor_end=err["horizontal"][-1],
                h_rmse=rmse(err["h"], after), h_end=err["h"][-1],
                vel_end=float(np.linalg.norm(err["vel"][-1])),
                yaw_end=float(np.rad2deg(err["att"][-1, 2])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outage-start", type=float, default=40.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mc", type=int, default=0, help="extra Monte Carlo runs (seeds 1..N)")
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--out", default="tactical_outage_results.png")
    a = ap.parse_args()

    ref = generate_ground_trajectory()
    print(f"Tactical IMU, ground vehicle, {ref.t[-1]:.0f} s, GNSS lost after {a.outage_start:.0f} s "
          f"(altitude range {ref.h.max() - ref.h.min():.1f} m)")
    results, imu, gnss = run_scenarios(ref, a.seed, a.outage_start)
    print(f"Statistics after t >= {a.outage_start:.0f} s (seed {a.seed}):")
    print(f"{'scenario':<24}{'hor RMSE':>10}{'hor end':>9}{'h RMSE':>8}{'h end':>8}{'|dv| end':>10}{'yaw end':>9}")
    for name, (_, err) in results.items():
        s = stats(err, ref, a.outage_start)
        print(f"{name:<24}{s['hor_rmse']:>10.1f}{s['hor_end']:>9.1f}{s['h_rmse']:>8.1f}"
              f"{s['h_end']:>8.1f}{s['vel_end']:>10.2f}{s['yaw_end']:>9.2f}")
    print("(m, m/s, deg)")

    if a.mc:
        ends = {k: [] for k in results}
        for sd in range(1, a.mc + 1):
            r, _, _ = run_scenarios(ref, sd, a.outage_start)
            for k, (_, err) in r.items():
                ends[k].append(err["horizontal"][-1])
        print(f"Monte Carlo ({a.mc} seeds), final horizontal error (m):")
        for k, v in ends.items():
            print(f"  {k:<24} mean {np.mean(v):8.1f}  median {np.median(v):8.1f}  max {np.max(v):8.1f}")

    if a.no_plot:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    RM = 6.37e6
    north = (ref.lat - ref.lat[0]) * RM
    east = (ref.lon - ref.lon[0]) * RM * np.cos(ref.lat[0])
    ax[0, 0].plot(east, north, "k", label="reference")
    for name, (res, _) in results.items():
        ax[0, 0].plot((res.lon - ref.lon[0]) * RM * np.cos(ref.lat[0]), (res.lat - ref.lat[0]) * RM, label=name)
    ax[0, 0].set_aspect("equal"); ax[0, 0].set_xlabel("east (m)"); ax[0, 0].set_ylabel("north (m)")
    for name, (_, err) in results.items():
        ax[0, 1].semilogy(ref.t, np.maximum(err["horizontal"], 1e-2), label=name)
        ax[1, 0].plot(ref.t, err["h"], label=name)
        ax[1, 1].plot(ref.t, np.rad2deg(err["att"][:, 2]), label=name)
    ax[0, 1].set_ylabel("horizontal error (m)")
    ax[1, 0].set_ylabel("altitude error (m)")
    ax[1, 1].set_ylabel("yaw error (deg)")
    for x in ax.flat:
        x.grid(True, alpha=0.3); x.legend(fontsize=8)
        if x is not ax[0, 0]:
            x.set_xlabel("time (s)"); x.axvspan(a.outage_start, ref.t[-1], color="0.9", zorder=0)
    fig.suptitle("Tactical IMU, ground vehicle - shaded = no GNSS")
    fig.tight_layout()
    fig.savefig(a.out, dpi=120)
    print("saved", a.out)


if __name__ == "__main__":
    main()
