"""INS only (no GNSS/baro/mag/ZUPT), ground vehicle, 440 s: which gyro axes need to be precise?

Run from the python/ folder:  python examples/example_gyro_grade_ins.py [--mc 10] [--no-plot]

IMU cases (accelerometers are tactical grade in all of them):
  T    tactical gyros on all axes                       (baseline)
  Z    gyro Z navigation-grade, gyro X/Y tactical
  XY   gyro X and Y navigation-grade, gyro Z tactical
  XYZ  navigation-grade gyros on all axes               (reference lower bound)
Conditions (what limits INS drift):
  1. tactical accelerometers, initial attitude error (0.2, 0.2, 1.0) deg   -> realistic
  2. tactical accelerometers, perfect initial attitude
  3. ideal accelerometers,    perfect initial attitude                     -> gyro effect only
All cases share the same random draws (common random numbers) so differences come from the
gyro grade alone.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from pynavego.fusion import initial_state, run_fusion  # noqa: E402
from pynavego.metrics import nav_errors  # noqa: E402
from pynavego.sim import generate_ground_trajectory, simulate_imu  # noqa: E402

NAV = "navigation"
CASES = {
    "T   (tactical)": None,
    "Z   (gyro Z nav)": {2: NAV},
    "XY  (gyro X,Y nav)": {0: NAV, 1: NAV},
    "XYZ (all nav)": {0: NAV, 1: NAV, 2: NAV},
}
CONDITIONS = {
    "1. tactical accel, initial att error": dict(accel_scale=1.0, att0=(0.2, 0.2, 1.0)),
    "2. tactical accel, perfect init att": dict(accel_scale=1.0, att0=(0.0, 0.0, 0.0)),
    "3. ideal accel, perfect init att": dict(accel_scale=0.0, att0=(0.0, 0.0, 0.0)),
}


def run_case(ref, seed, gyro_axes, accel_scale, att0):
    imu, _ = simulate_imu(ref, "tactical", seed=seed, gyro_axes=gyro_axes, accel_scale=accel_scale)
    res = run_fusion(imu, initial_state(ref, att_err_deg=att0))
    return res, nav_errors(res, ref)


def summary(err):
    return dict(hor_end=err["horizontal"][-1], hor_max=err["horizontal"].max(),
                hor_rmse=float(np.sqrt(np.mean(err["horizontal"] ** 2))),
                h_end=abs(err["h"][-1]), vel_end=float(np.linalg.norm(err["vel"][-1])),
                roll_end=abs(np.rad2deg(err["att"][-1, 0])), pitch_end=abs(np.rad2deg(err["att"][-1, 1])),
                yaw_end=abs(np.rad2deg(err["att"][-1, 2])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mc", type=int, default=10, help="number of random seeds")
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--out", default="gyro_grade_ins_results.png")
    a = ap.parse_args()

    ref = generate_ground_trajectory()
    print(f"INS only, ground vehicle, {ref.t[-1]:.0f} s, altitude range {np.ptp(ref.h):.1f} m, "
          f"{a.mc} seeds (mean | median over seeds)")
    table = {}
    keep = {}
    for cname, cond in CONDITIONS.items():
        print(f"\n== {cname}")
        print(f"{'case':<20}{'hor end':>8}{'|':>2}{'med':>7}{'hor RMSE':>10}{'h end':>8}"
              f"{'|dv| end':>10}{'roll':>7}{'pitch':>7}{'yaw':>7}")
        for kname, gax in CASES.items():
            rows = []
            for sd in range(a.mc):
                res, err = run_case(ref, sd, gax, cond["accel_scale"], cond["att0"])
                rows.append(summary(err))
                if sd == 0:
                    keep[(cname, kname)] = err
            m = {k: np.mean([r[k] for r in rows]) for k in rows[0]}
            med = np.median([r["hor_end"] for r in rows])
            table[(cname, kname)] = (m, med)
            print(f"{kname:<20}{m['hor_end']:>8.0f}{'|':>2}{med:>7.0f}{m['hor_rmse']:>10.0f}{m['h_end']:>8.0f}"
                  f"{m['vel_end']:>10.2f}{m['roll_end']:>7.3f}{m['pitch_end']:>7.3f}{m['yaw_end']:>7.3f}")
    print("\nunits: m, m/s, deg (end = at t = 440 s, attitude columns are |error|)")

    if a.no_plot:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    for j, cname in enumerate(CONDITIONS):
        for kname in CASES:
            err = keep[(cname, kname)]
            ax[0, j].semilogy(ref.t, np.maximum(err["horizontal"], 1e-3), label=kname)
        ax[0, j].set_title(cname, fontsize=9)
    for kname in CASES:
        err = keep[(list(CONDITIONS)[0], kname)]
        ax[1, 0].plot(ref.t, np.rad2deg(err["att"][:, 0]), label=kname)
        ax[1, 1].plot(ref.t, np.rad2deg(err["att"][:, 1]), label=kname)
        ax[1, 2].plot(ref.t, np.rad2deg(err["att"][:, 2]), label=kname)
    ax[0, 0].set_ylabel("horizontal error (m)")
    for i, n in enumerate(("roll", "pitch", "yaw")):
        ax[1, i].set_ylabel(f"{n} error (deg), condition 1")
        ax[1, i].set_xlabel("time (s)")
    for x in ax.flat:
        x.grid(True, alpha=0.3); x.legend(fontsize=7)
    fig.suptitle(f"INS only, tactical IMU with navigation-grade gyro axes (seed 0)")
    fig.tight_layout()
    fig.savefig(a.out, dpi=120)
    print("saved", a.out)


if __name__ == "__main__":
    main()
