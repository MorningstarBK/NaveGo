"""Study: deep (INS-aided) integration of an FMCW radar altimeter with a ROTATING IMU.

Run from the python/ folder:
    python examples/example_radalt_deep.py --snr -16                 # 1 run per config
    python examples/example_radalt_deep.py --snr -10 -16 -20 --mc 6 --no-plot   # Monte Carlo

Radar modes (baro + DEM-based terrain-referenced aiding in every radar run):
  none      INS + baro only after the GNSS loss
  loose     stand-alone altimeter: own alpha-beta tracker, full-range search / re-acquisition,
            leading-edge detector; the EKF only receives its range
  deep      the EKF steers the radar every cycle:
              * range gate centred on the INS/DEM-predicted leading edge, +- k sqrt(HPH'+R),
                widened progressively after missed detections; extended towards short range
                when the signal is already above threshold at the gate start (integrity)
              * constant-Pfa CFAR (same Pfa per window as stand-alone -> lower threshold)
              * sweep motion compensation with the INS-predicted range rate -u . v_ins
              * track-before-detect: last K spectra shifted by the INS-integrated range change
  deep-tpl  as deep, but the range is estimated by correlating the measured profile with the
            profile predicted from the DEM at the INS pose (uses the whole return, not only the
            weak leading edge)
Rotating IMU: the IMU turns about the vehicle Z axis (rotation modulation averages the
horizontal gyro/accel biases); the radar antenna is body-fixed, so the filter predicts the
radar geometry with C_nb = C_ns R_z(theta_enc)^T.
"""
import argparse
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")          # one BLAS/FFT thread per worker process
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from pynavego.attitude import wrap_angle  # noqa: E402
from pynavego.fusion import FilterConfig, initial_state, run_fusion  # noqa: E402
from pynavego.metrics import nav_errors, rmse  # noqa: E402
from pynavego.sim import (RadarLink, Terrain, generate_trajectory, rotate_trajectory,  # noqa: E402
                          rotation_angle, simulate_baro, simulate_encoder, simulate_gnss,
                          simulate_imu, vehicle_attitude)

A = None   # parsed arguments (set in main, inherited by the forked worker processes)
MOUNTS = ("Fixed", "Rot. Z")
RADARS = ("none", "loose", "deep", "deep-tpl")


def run(case):
    mount, radar, snr, seed = case
    ref = generate_trajectory(duration=A.duration, h0=A.h0, climb_amp=A.climb)
    terrain = Terrain((ref.lat[0], ref.lon[0]))
    if mount == "Rot. Z":
        theta = rotation_angle(ref.t, A.rate, "continuous")
        enc = simulate_encoder(ref.t, theta, bits=16, seed=4 + seed)
        sref = rotate_trajectory(ref, theta, "z")
        encoder = (enc.theta, "z")
        th = enc.theta
    else:
        sref, encoder, th = ref, None, np.zeros_like(ref.t)
    imu, _ = simulate_imu(sref, A.imu, seed=seed)
    baro = simulate_baro(ref, seed=100 + seed)
    gnss = simulate_gnss(ref, outages=[(A.gnss_until + 1e-6, A.duration + 1)], seed=200 + seed)
    kw = dict(gnss=gnss, baro=baro, encoder=encoder)
    cfg = FilterConfig()
    link = None
    if radar != "none":
        rp = dict(snr_ref_db=snr, n_sweeps=16, dwell=0.1, pfa=1e-3,
                  n_int_epochs=A.k_int if radar.startswith("deep") else 1,
                  retrack="template" if radar == "deep-tpl" else "leading_edge")
        link = RadarLink(ref, terrain, rp, seed=300 + seed, aided=radar.startswith("deep"))
        kw.update(radalt=link, dem=terrain.with_bias(A.dem_bias))
        if radar == "deep-tpl":
            cfg = FilterConfig(radalt_noise_std=1.5)
    res = run_fusion(imu, initial_state(sref), cfg=cfg, **kw)
    err = nav_errors(res, ref)
    att = wrap_angle(vehicle_attitude(res.euler, th, "z") - ref.euler)
    m = ref.t > A.gnss_until
    out = dict(mount=mount, radar=radar, snr=snr, seed=seed,
               h_rmse=rmse(err["h"], m), hor_rmse=rmse(err["horizontal"], m),
               hor_end=err["horizontal"][-1], yaw_rmse=np.rad2deg(rmse(att[:, 2], m)))
    if link is not None:
        L = link.log
        rm = link.t > A.gnss_until
        e = (L["r"] - link.params["bias"] - L["r_min"])[rm]
        ok = np.isfinite(e)
        out.update(det=100 * ok.mean(), outl=100 * np.mean(np.abs(e[ok]) > 5) if ok.any() else 0.0,
                   used=100 * np.sum(res.radalt_used > A.gnss_until) / rm.sum())
    if seed == 0:    # keep time series of the first run for the plots
        out.update(t=ref.t, h=err["h"], hor=err["horizontal"])
        if link is not None:
            out.update(rt=link.t, r_err=L["r"] - link.params["bias"] - L["r_min"], gate=L["gate"])
    return out


def main():
    global A
    ap = argparse.ArgumentParser()
    ap.add_argument("--imu", default="industrial", choices=["tactical", "industrial", "consumer"])
    ap.add_argument("--duration", type=float, default=300.0)
    ap.add_argument("--gnss-until", type=float, default=100.0)
    ap.add_argument("--h0", type=float, default=300.0)
    ap.add_argument("--climb", type=float, default=6.0, help="vertical speed amplitude (m/s)")
    ap.add_argument("--snr", type=float, nargs="+", default=[-16.0],
                    help="radar per-sample SNR over flat ground at 300 m (dB)")
    ap.add_argument("--k-int", type=int, default=5, help="deep: epochs integrated (track-before-detect)")
    ap.add_argument("--rate", type=float, default=36.0, help="turntable rate (deg/s)")
    ap.add_argument("--dem-bias", type=float, default=2.0)
    ap.add_argument("--mc", type=int, default=1, help="Monte Carlo runs (seeds 0..mc-1)")
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--out", default="radalt_deep_results.png")
    A = ap.parse_args()

    cases = [(mo, ra, snr, sd) for snr in A.snr for sd in range(A.mc) for mo in MOUNTS for ra in RADARS]
    with Pool(min(A.jobs, len(cases))) as pool:
        results = pool.map(run, cases, chunksize=1)

    print(f"IMU {A.imu}, GNSS lost after {A.gnss_until:.0f} s (outage {A.duration - A.gnss_until:.0f} s), "
          f"turntable {A.rate:.0f} deg/s about Z, baro + DEM (bias {A.dem_bias} m), "
          f"{A.mc} Monte Carlo run(s): median [p10-p90] over runs")
    hdr = ("| SNR (dB) | IMU mount | Radar | Det. (%) | Outliers >5 m (%) | Updates used (%) "
           "| Alt. RMSE (m) | Hor. RMSE (m) | Hor. end (m) | Yaw RMSE (deg) |")
    print(hdr)
    print("|" + "|".join("---" for _ in hdr.split("|")[1:-1]) + "|")

    def stat(rs, key, fmt):
        v = np.array([r[key] for r in rs])
        if len(v) == 1:
            return fmt % v[0]
        return (fmt + " [" + fmt + "-" + fmt + "]") % (np.median(v), np.percentile(v, 10), np.percentile(v, 90))

    for snr in A.snr:
        for mo in MOUNTS:
            for ra in RADARS:
                rs = [r for r in results if r["snr"] == snr and r["mount"] == mo and r["radar"] == ra]
                radar = ("- | - | -" if ra == "none" else
                         f"{stat(rs, 'det', '%.0f')} | {stat(rs, 'outl', '%.1f')} | {stat(rs, 'used', '%.0f')}")
                print(f"| {snr:+.0f} | {mo} | {ra} | {radar} | {stat(rs, 'h_rmse', '%.2f')} "
                      f"| {stat(rs, 'hor_rmse', '%.1f')} | {stat(rs, 'hor_end', '%.1f')} "
                      f"| {stat(rs, 'yaw_rmse', '%.3f')} |")
    print("(statistics over the GNSS outage only; outliers relative to the true closest-terrain range)")

    if A.no_plot:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    snr = A.snr[0]
    first = [r for r in results if r["seed"] == 0 and r["snr"] == snr]
    t = first[0]["t"]
    fig, ax = plt.subplots(2, 2, figsize=(13, 8.5))
    colors = {"none": "0.5", "loose": "C3", "deep": "C0", "deep-tpl": "C2"}
    for r in first:
        ls = "-" if r["mount"] == "Rot. Z" else "--"
        lbl = f"{r['mount']} / {r['radar']}"
        ax[0, 0].semilogy(t, np.maximum(r["hor"], 1e-2), ls, color=colors[r["radar"]], lw=1, label=lbl)
        ax[0, 1].plot(t, r["h"], ls, color=colors[r["radar"]], lw=1, label=lbl)
    rot = {r["radar"]: r for r in first if r["mount"] == "Rot. Z"}
    for name, mk in (("loose", "."), ("deep", "x"), ("deep-tpl", "+")):
        ax[1, 0].plot(rot[name]["rt"], rot[name]["r_err"], mk, ms=2.5, color=colors[name],
                      label=f"{name}: measured - closest terrain")
    ax[1, 0].fill_between(rot["deep"]["rt"], -rot["deep"]["gate"], rot["deep"]["gate"], color="C0",
                          alpha=0.12, label="deep: INS-steered gate (+-)")
    ax[1, 0].set_ylim(-20, 40); ax[1, 0].set_ylabel("radar range error (m)")
    ax[1, 0].set_title("Rotating IMU: radar measurements (gaps = no detection)")
    for name in ("loose", "deep", "deep-tpl"):
        for mo, ls in (("Fixed", "--"), ("Rot. Z", "-")):
            r = [x for x in first if x["radar"] == name and x["mount"] == mo][0]
            ok = np.isfinite(r["r_err"]).astype(float)
            w = 50
            ax[1, 1].plot(r["rt"][w - 1:], np.convolve(ok, np.ones(w) / w, "valid") * 100, ls,
                          color=colors[name], label=f"{mo} / {name}")
    ax[1, 1].set_ylabel("detection rate, 5 s window (%)")
    ax[0, 0].set_ylabel("horizontal error (m)"); ax[0, 1].set_ylabel("altitude error (m)")
    ax[0, 1].set_ylim(-5, 5)
    for x in ax.flat:
        x.axvspan(A.gnss_until, A.duration, color="0.93", zorder=0)
        x.grid(True, alpha=0.3); x.legend(fontsize=6.5); x.set_xlabel("time (s)")
    fig.suptitle(f"Loose vs deep radar-altimeter integration, {A.imu} IMU fixed (--) / rotating about Z (-), "
                 f"SNR {snr:+.0f} dB (shaded: no GNSS)")
    fig.tight_layout()
    fig.savefig(A.out, dpi=120)
    print("saved", A.out)


if __name__ == "__main__":
    main()
