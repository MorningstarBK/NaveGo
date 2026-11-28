"""Monte Carlo of the stationary alignment of a rotating IMU at a known position.

Run from python/:  python docs/align_montecarlo.py [n_seeds]   -> docs/align_montecarlo.json
Each case: vehicle static with random yaw (uniform), roll/pitch ~ N(0, 2 deg), IMU errors
and encoder noise drawn from the seed; estimator = align.align_static (MAP, CRLB covariance).
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from pynavego.align import align_static  # noqa: E402
from pynavego.attitude import dcm2rotvec  # noqa: E402
from pynavego.sim import (rotate_trajectory, rotation_angle, simulate_encoder, simulate_imu,  # noqa: E402
                          simulate_mag, static_trajectory)

BASE = dict(axis="z", rate=36.0, mode="continuous", T=300.0, imu="industrial", mag=False)
CASES = {
    # axis study
    "Cố định": dict(axis=None), "Quay X": dict(axis="x"), "Quay Y": dict(axis="y"), "Quay Z": {},
    "Quay X + Mag": dict(axis="x", mag=True), "Quay Y + Mag": dict(axis="y", mag=True),
    "Cố định + Mag": dict(axis=None, mag=True), "Quay Z + Mag": dict(mag=True),
    # turntable profile (Z)
    "Z 6°/s": dict(rate=6.0), "Z 18°/s": dict(rate=18.0), "Z 90°/s": dict(rate=90.0),
    "Z luân phiên ±360° (20 s)": dict(mode="alternate"),
    # alignment time (Z)
    "Z T=60 s": dict(T=60.0), "Z T=120 s": dict(T=120.0), "Z T=600 s": dict(T=600.0),
    # IMU grade
    "Z tactical": dict(imu="tactical"), "Cố định tactical": dict(axis=None, imu="tactical"),
    "Z consumer": dict(imu="consumer"), "Cố định consumer": dict(axis=None, imu="consumer"),
}


def one(args):
    seed, name = args
    c = dict(BASE, **CASES[name])
    rng = np.random.default_rng(1000 + seed)
    yaw = rng.uniform(-180, 180)
    roll, pitch = rng.normal(0, 2.0, 2)
    ref = static_trajectory(c["T"], roll_deg=roll, pitch_deg=pitch, yaw_deg=yaw)
    ax = c["axis"]
    th = rotation_angle(ref.t, c["rate"], c["mode"]) if ax else np.zeros_like(ref.t)
    enc = simulate_encoder(ref.t, th, seed=100 + seed)
    sref = rotate_trajectory(ref, th, ax) if ax else ref
    imu, _ = simulate_imu(sref, c["imu"], seed=seed)
    mag = simulate_mag(sref, seed=300 + seed) if c["mag"] else None
    r = align_static(imu, ref.lat[0], ref.h[0], enc.theta if ax else None, ax, mag=mag)
    phi = dcm2rotvec(r.C_nb @ ref.C_nb[0].T)
    gbt = imu.err["gb_true"][:-1].mean(0)
    abt = imu.err["ab_true"][:-1].mean(0)
    return name, dict(yaw=float(yaw), phi=np.rad2deg(phi).tolist(), sig=np.rad2deg(r.sigma).tolist(),
                      dgb=((r.gb - gbt) * 180 / np.pi * 3600).tolist(),
                      dab=((r.ab - abt) / 9.80665e-3).tolist(),
                      nees=float(phi @ np.linalg.solve(r.P[:3, :3], phi)))


def summarize(data):
    rows = {}
    for name, runs in data.items():
        phi = np.array([d["phi"] for d in runs]); sig = np.array([d["sig"] for d in runs])
        dgb = np.array([d["dgb"] for d in runs]); dab = np.array([d["dab"] for d in runs])
        tilt = np.hypot(phi[:, 0], phi[:, 1])
        yaw = np.abs(phi[:, 2])
        rows[name] = dict(
            tilt_rms=float(np.sqrt(np.mean(tilt**2))), yaw_rms=float(np.sqrt(np.mean(yaw**2))),
            yaw_p50=float(np.median(yaw)), yaw_p95=float(np.percentile(yaw, 95)),
            yaw_gross=float(np.mean(yaw > 10.0)), yaw_sig=float(np.sqrt(np.mean(sig[:, 2]**2))),
            gb_rms=np.sqrt(np.mean(dgb**2, 0)).tolist(), ab_rms=np.sqrt(np.mean(dab**2, 0)).tolist(),
            nees=float(np.mean([d["nees"] for d in runs])))
    return rows


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    jobs = [(s, m) for m in CASES for s in range(n)]
    with ProcessPoolExecutor() as ex:
        out = list(ex.map(one, jobs, chunksize=4))
    data = {}
    for name, v in out:
        data.setdefault(name, []).append(v)
    summ = summarize(data)
    json.dump(dict(n=n, base=BASE, runs=data, summary=summ), open(os.path.join(HERE, "align_montecarlo.json"), "w"),
              ensure_ascii=False)
    print(f"{'case':28s} {'tilt rms':>9s} {'yaw rms':>8s} {'yaw p50':>8s} {'yaw p95':>8s} {'>10deg':>6s} "
          f"{'CRLB yaw':>8s} {'NEES':>5s}  gb rms (deg/h)        ab rms (mg)")
    for k, r in summ.items():
        print(f"{k:28s} {r['tilt_rms']:9.4f} {r['yaw_rms']:8.2f} {r['yaw_p50']:8.2f} {r['yaw_p95']:8.2f} "
              f"{100*r['yaw_gross']:5.0f}% {r['yaw_sig']:8.2f} {r['nees']:5.2f}  "
              f"{' '.join('%5.2f' % v for v in r['gb_rms'])}   {' '.join('%6.3f' % v for v in r['ab_rms'])}")
