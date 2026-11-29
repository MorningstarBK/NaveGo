"""Demo: FMCW radar altimeter simulated at signal level + INS / GNSS / baro / radar fusion.

Run from the python/ folder:  python examples/example_radalt.py [--imu tactical] [--no-plot]

Radar chain (pynavego/sim/radalt.py): triangular FMCW sweep -> IQ beat signal of a speckled,
beam-limited terrain return -> Hann + zero-padded FFT -> CFAR -> leading-edge (closest
terrain) -> up/down combination (cancels Doppler) -> alpha-beta tracker.

Fusion scenarios during a long GNSS outage:
  INS+GNSS                     altitude and position drift in the outage
  +Baro                        altitude bounded by the baro (bias calibrated before outage)
  +RadAlt (flat ground)        radar AGL with the terrain height as a fast offset state
  +Baro+RadAlt (flat)          baro gives MSL, radar AGL -> the state is the terrain height
  +RadAlt+DEM  (TRN)           radar range predicted from a DEM: altitude AND horizontal aiding
  +Baro+RadAlt+DEM             best: everything
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from pynavego.fusion import FilterConfig, initial_state, run_fusion  # noqa: E402
from pynavego.metrics import nav_errors, rmse  # noqa: E402
from pynavego.sim import (FmcwRadarAltimeter, Terrain, generate_trajectory, simulate_baro,  # noqa: E402
                          simulate_gnss, simulate_imu, simulate_radalt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--imu", default="tactical", choices=["tactical", "industrial", "consumer"])
    ap.add_argument("--duration", type=float, default=600.0)
    ap.add_argument("--outage", type=float, nargs=2, default=(200.0, 500.0))
    ap.add_argument("--h0", type=float, default=300.0)
    ap.add_argument("--dem-bias", type=float, default=2.0)
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--out", default="radalt_results.png")
    a = ap.parse_args()

    ref = generate_trajectory(duration=a.duration, h0=a.h0)
    terrain = Terrain((ref.lat[0], ref.lon[0]))
    imu, _ = simulate_imu(ref, a.imu, seed=0)
    baro = simulate_baro(ref, seed=1)
    gnss = simulate_gnss(ref, outages=[tuple(a.outage)], seed=2)
    print("simulating FMCW radar altimeter ...")
    rad = simulate_radalt(ref, terrain, seed=7)
    d = rad.data
    v = d["valid"]
    err = d["r"] - rad.params["bias"] - d["r_min"]
    print(f"radar: valid {100 * v.mean():.1f} %, leading-edge error vs closest terrain "
          f"mean {np.mean(err[v]):.2f} m, std {np.std(err[v]):.2f} m, median |e| {np.median(abs(err[v])):.2f} m; "
          f"range bin {rad.params['range_bin']:.2f} m")
    init = initial_state(ref)
    dem = terrain.with_bias(a.dem_bias)

    flat = FilterConfig(radalt_bias_std=30.0, radalt_bias_corr=20.0, radalt_bias0=50.0,
                        radalt_noise_std=3.0, radalt_gate=4.0)
    trn = FilterConfig()
    scenarios = {
        "INS+GNSS": dict(gnss=gnss),
        "+Baro": dict(gnss=gnss, baro=baro),
        "+RadAlt(flat)": dict(gnss=gnss, radalt=rad, cfg=flat),
        "+Baro+RadAlt(flat)": dict(gnss=gnss, baro=baro, radalt=rad, cfg=flat),
        "+RadAlt+DEM": dict(gnss=gnss, radalt=rad, dem=dem, cfg=trn),
        "+Baro+RadAlt+DEM": dict(gnss=gnss, baro=baro, radalt=rad, dem=dem, cfg=trn),
    }
    m = (ref.t >= a.outage[0]) & (ref.t <= a.outage[1])
    print(f"IMU {a.imu}, GNSS outage {a.outage[0]:.0f}-{a.outage[1]:.0f} s, AGL "
          f"{d['agl'].min():.0f}-{d['agl'].max():.0f} m, DEM bias {a.dem_bias} m")
    print(f"{'scenario':<20}{'h RMSE':>9}{'h out':>9}{'hor out':>10}{'hor max out':>13}")
    results = {}
    for name, kw in scenarios.items():
        res = run_fusion(imu, init, **kw)
        e = nav_errors(res, ref)
        results[name] = (res, e)
        print(f"{name:<20}{rmse(e['h']):>9.2f}{rmse(e['h'], m):>9.2f}{rmse(e['horizontal'], m):>10.2f}"
              f"{np.max(e['horizontal'][m]):>13.2f}")

    if a.no_plot:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # one radar cycle to show the beat spectrum
    alt = FmcwRadarAltimeter(seed=3)
    k = int(np.argmin(abs(ref.t - 120.0)))
    n0, e0 = terrain.ne(ref.lat[k], ref.lon[k])
    alt.measure(float(n0), float(e0), ref.h[k], ref.C_nb[k], ref.vel[k], terrain, 0.1)
    sp = alt.last[0]
    r_axis = np.arange(alt.nfft) * alt.dr

    fig, ax = plt.subplots(2, 2, figsize=(13, 8.5))
    x = ax[0, 0]
    x.plot(r_axis, 10 * np.log10(sp["P"]), lw=0.8, label="beat spectrum (up-chirp, 8 sweeps avg)")
    x.axhline(10 * np.log10(sp["noise"] * 10 ** (alt.p["cfar_db"] / 10)), color="r", ls="--", label="CFAR threshold")
    x.axvline(sp["r"], color="g", label=f"leading edge {sp['r']:.1f} m")
    x.axvline(d["r_min"][int(round(ref.t[k] * rad.params["freq"]))], color="k", ls=":", label="closest terrain (truth)")
    x.set_xlim(sp["r"] - 60, sp["r"] + 200)
    x.set_xlabel("range = c f_beat / (2 S)  (m)"); x.set_ylabel("power (dB)")
    x.set_title("FMCW altimeter: range profile of one measurement")
    x.legend(fontsize=7)

    x = ax[0, 1]
    x.plot(rad.t, d["r"] - rad.params["bias"] - d["r_min"], ".", ms=2, label="leading-edge range error")
    x.plot(rad.t, d["r_trk"] - rad.params["bias"] - d["r_min"], lw=0.8, label="alpha-beta tracker output error")
    x.plot(rad.t, d["agl"] - d["r_min"], lw=0.8, label="vertical AGL - closest range (geometry)")
    x.set_ylim(-15, 30); x.set_xlabel("time (s)"); x.set_ylabel("m"); x.legend(fontsize=7)
    x.set_title("radar altimeter errors")

    for name, (res, e) in results.items():
        ax[1, 0].plot(ref.t, e["h"], lw=0.9, label=name)
        ax[1, 1].semilogy(ref.t, np.maximum(e["horizontal"], 1e-2), lw=0.9, label=name)
    ax[1, 0].set_ylim(-20, 20); ax[1, 0].set_ylabel("altitude error (m)")
    ax[1, 1].set_ylabel("horizontal error (m)")
    for x in ax[1]:
        x.axvspan(*a.outage, color="0.88", zorder=0)
        x.set_xlabel("time (s)"); x.legend(fontsize=7); x.grid(True, alpha=0.3)
    fig.suptitle(f"pynavego - FMCW radar altimeter + {a.imu} IMU (shaded: GNSS outage)")
    fig.tight_layout()
    fig.savefig(a.out, dpi=120)
    print("saved", a.out)


if __name__ == "__main__":
    main()
