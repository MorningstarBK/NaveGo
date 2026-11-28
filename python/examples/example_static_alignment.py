"""Stationary alignment of a rotating IMU at a known position, then GNSS-free navigation.

Run from python/:  python examples/example_static_alignment.py [--axis z] [--align 300] [--nav 300]

The vehicle stands still for `--align` s at a precisely known position (no GNSS afterwards),
the IMU turns on the turntable (encoder read), then the vehicle drives for `--nav` s.
Initialisers compared (pure INS by default; --aid mag adds the magnetometer, whose
real field is given a --mag-decl-err declination error w.r.t. the model):
  fixed-classic : fixed IMU, MAP static alignment (= accel levelling + gyrocompassing)
  rot-MAP       : rotating IMU, align.align_static (MAP / CRLB) -> EKF starts at end of alignment
  rot-MAP+EKF   : rot-MAP started at t=0, then the EKF runs through the static phase with
                  ZUPT + known-position pseudo-measurements and continues into navigation
  repo-default  : fusion.initial_state(truth, 0.2/0.2/1.0 deg) - the "oracle" used by the
                  other examples, as a reference
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from pynavego.align import align_static, zupt_pseudo_gnss  # noqa: E402
from pynavego.attitude import wrap_angle  # noqa: E402
from pynavego.fusion import initial_state, run_fusion  # noqa: E402
from pynavego.metrics import nav_errors  # noqa: E402
from pynavego.sim import (MAG_PRESET, ImuData, earth_field_ned, generate_trajectory, rotate_trajectory, rotation_angle,  # noqa: E402
                          simulate_encoder, simulate_imu, simulate_mag, vehicle_attitude)


def _slice(imu, k):
    return ImuData(imu.t[k:], imu.wb[k:], imu.fb[k:], imu.err)


def _cut(sd, t0):
    from pynavego.sim import SensorData
    m = sd.t >= t0 - 1e-9
    return SensorData(sd.t[m], {k: v[m] for k, v in sd.data.items()}, sd.params)


def run_case(axis="z", t_align=300.0, t_nav=300.0, imu_type="industrial", rate=36.0, aid="none", seed=0,
             mag_decl_err=1.0,
             methods=("fixed-classic", "rot-MAP", "rot-MAP+EKF", "repo-default")):
    T = t_align + t_nav
    ref = generate_trajectory(duration=T, still=t_align)      # static for t < t_align
    lat, lon, h = ref.lat[0], ref.lon[0], ref.h[0]
    ka = int(round(t_align * ref.freq))
    th = rotation_angle(ref.t, rate)
    enc = simulate_encoder(ref.t, th, seed=100 + seed)
    out = {}
    for m in methods:
        rot = m != "fixed-classic"
        ax = axis if rot else None
        sref = rotate_trajectory(ref, th, ax) if rot else ref
        eth = enc.theta if rot else np.zeros_like(ref.t)
        imu, _ = simulate_imu(sref, imu_type, seed=seed)
        # real field differs from the model (local anomaly): declination off by mag_decl_err deg
        mag = simulate_mag(sref, dict(decl_deg=MAG_PRESET["decl_deg"] + mag_decl_err), seed=300 + seed)
        mag.params["m_n"] = earth_field_ned(MAG_PRESET["F"], MAG_PRESET["incl_deg"], MAG_PRESET["decl_deg"])
        kw = dict(mag=mag) if aid == "mag" else {}
        if m in ("fixed-classic", "rot-MAP"):
            a = align_static(imu, lat, h, eth if rot else None, ax, t_window=(0.0, t_align))
            init = a.nav_state(ref.lat[ka], ref.lon[ka], ref.h[ka], eth[ka])
            if "mag" in kw:
                kw["mag"] = _cut(mag, ref.t[ka])
            res = run_fusion(_slice(imu, ka), init, P0=a.fusion_P0(imu.err), bias0=(a.gb, a.ab), **kw)
            t0 = ka
        elif m == "rot-MAP+EKF":
            a = align_static(imu, lat, h, eth, ax, t_window=(0.0, t_align))
            P0 = a.fusion_P0(imu.err)
            P0[0:3, 0:3] = np.diag(np.maximum(3 * a.sigma, np.deg2rad(0.05))**2)   # loosen (same data)
            P0[0:3, 9:15] = P0[9:15, 0:3] = 0.0
            zupt = zupt_pseudo_gnss(ref.t[:ka + 1], lat, lon, h)
            res = run_fusion(imu, a.nav_state(lat, lon, h, eth[0]), gnss=zupt, P0=P0, bias0=(a.gb, a.ab), **kw)
            t0 = 0
        else:  # repo-default oracle
            zupt = zupt_pseudo_gnss(ref.t[:ka + 1], lat, lon, h)
            res = run_fusion(imu, initial_state(sref), gnss=zupt, **kw)
            t0 = 0
        sl = slice(ka - t0, None)
        sub_ref = type(ref)(ref.t[ka:], ref.lat[ka:], ref.lon[ka:], ref.h[ka:], ref.vel[ka:], ref.euler[ka:],
                            ref.C_nb[ka:])
        res_t = type(res)(*(getattr(res, f)[sl] for f in res.__dataclass_fields__))
        err = nav_errors(res_t, sub_ref)
        att = wrap_angle(vehicle_attitude(res_t.euler[::10], eth[ka::10], ax or "x") - sub_ref.euler[::10])
        out[m] = dict(t=sub_ref.t, hor=err["horizontal"], yaw_err0=float(np.rad2deg(att[0, 2])),
                      tilt_err0=float(np.rad2deg(np.hypot(att[0, 0], att[0, 1]))),
                      att=np.rad2deg(att), t_att=sub_ref.t[::10])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--axis", default="z", choices=["x", "y", "z"])
    ap.add_argument("--align", type=float, default=300.0)
    ap.add_argument("--nav", type=float, default=300.0)
    ap.add_argument("--imu", default="industrial", choices=["tactical", "industrial", "consumer", "sch16t"])
    ap.add_argument("--rate", type=float, default=36.0)
    ap.add_argument("--aid", default="none", choices=["mag", "none"])
    ap.add_argument("--mag-decl-err", type=float, default=1.0, help="true-vs-model declination error (deg)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="static_alignment.png")
    ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args()
    out = run_case(a.axis, a.align, a.nav, a.imu, a.rate, a.aid, a.seed, a.mag_decl_err)
    print(f"IMU {a.imu}, static {a.align:.0f} s (axis {a.axis.upper()}, {a.rate:.0f} deg/s), then {a.nav:.0f} s "
          f"driving without GNSS, aiding: {a.aid}")
    print(f"| {'initialiser':<14}| {'yaw err at start (deg)':>22} | {'tilt err (deg)':>14} | {'hor. err end (m)':>16} |")
    for m, r in out.items():
        print(f"| {m:<14}| {r['yaw_err0']:>22.3f} | {r['tilt_err0']:>14.4f} | {r['hor'][-1]:>16.1f} |")
    if a.no_plot:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    for m, r in out.items():
        ax[0].plot(r["t"], r["hor"], label=m)
        ax[1].plot(r["t_att"], r["att"][:, 2], label=m)
    ax[0].set_yscale("log"); ax[0].set_ylabel("horizontal error (m)")
    ax[1].set_ylabel("yaw error (deg)"); ax[1].set_xlabel("time (s)")
    for x in ax:
        x.grid(True, alpha=0.3); x.legend(fontsize=8)
    fig.suptitle(f"Navigation after static alignment ({a.imu} IMU, aid={a.aid})")
    fig.tight_layout(); fig.savefig(a.out, dpi=120)
    print("saved", a.out)


if __name__ == "__main__":
    main()
