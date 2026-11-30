import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from pynavego.attitude import dcm2euler, dcm2rotvec, euler2dcm, rotvec2dcm  # noqa: E402
from pynavego.earth import gravity_magnitude  # noqa: E402
from pynavego.fusion import initial_state, run_fusion  # noqa: E402
from pynavego.ins import ins_step  # noqa: E402
from pynavego.metrics import nav_errors, rmse  # noqa: E402
from pynavego.sim import (generate_trajectory, simulate_baro, simulate_gnss,  # noqa: E402
                          simulate_imu, true_imu_from_trajectory)


@pytest.fixture(scope="module")
def ref():
    return generate_trajectory(duration=120.0)


def test_gravity():
    assert gravity_magnitude(0.0, 0.0) == pytest.approx(9.7803, abs=1e-3)
    assert gravity_magnitude(np.pi / 2, 0.0) == pytest.approx(9.8322, abs=1e-3)


def test_attitude_roundtrip():
    e = np.array([0.3, -0.2, 2.5])
    assert np.allclose(dcm2euler(euler2dcm(*e)), e)
    r = np.array([0.1, -0.4, 0.25])
    assert np.allclose(dcm2rotvec(rotvec2dcm(r)), r)


def test_perfect_imu_reproduces_trajectory(ref):
    imu = true_imu_from_trajectory(ref)
    s = initial_state(ref, att_err_deg=(0, 0, 0))
    for k in range(len(ref.t) - 1):
        s, _ = ins_step(s, imu.wb[k], imu.fb[k], ref.t[k + 1] - ref.t[k])
    assert abs(s.h - ref.h[-1]) < 1e-6
    assert abs(s.lat - ref.lat[-1]) * 6.4e6 < 1e-6
    assert np.allclose(s.C_nb, ref.C_nb[-1], atol=1e-9)


def test_baro_bounds_altitude(ref):
    imu, _ = simulate_imu(ref, "industrial", seed=0)
    baro = simulate_baro(ref, seed=1)
    init = initial_state(ref)
    e_ins = nav_errors(run_fusion(imu, init), ref)
    e_baro = nav_errors(run_fusion(imu, init, baro=baro), ref)
    # Baro-aided altitude stays within the (unobservable) baro bias + a few metres.
    assert rmse(e_baro["h"]) < 8.0
    assert rmse(e_baro["h"]) < rmse(e_ins["h"]) / 5


def test_gnss_estimates_baro_bias(ref):
    imu, _ = simulate_imu(ref, "industrial", seed=0)
    baro = simulate_baro(ref, seed=1)
    gnss = simulate_gnss(ref, seed=2)
    res = run_fusion(imu, initial_state(ref), baro=baro, gnss=gnss)
    assert abs(res.baro_bias[-1] - baro.data["bias_true"][-1]) < 1.5
    assert rmse(nav_errors(res, ref)["h"]) < 2.0


@pytest.mark.parametrize("axis", ["x", "y", "z"])
def test_encoder_recovers_vehicle_attitude(ref, axis):
    from pynavego.attitude import wrap_angle
    from pynavego.sim import rotate_trajectory, rotation_angle, simulate_encoder, vehicle_attitude
    theta = rotation_angle(ref.t, 36.0)
    sref = rotate_trajectory(ref, theta, axis)
    imu = true_imu_from_trajectory(sref)
    i = "xyz".index(axis)   # that gyro sees the turntable rate on top of vehicle motion
    assert np.mean(imu.wb[:-1, i]) == pytest.approx(np.deg2rad(36.0), abs=0.01)
    s = initial_state(sref, att_err_deg=(0, 0, 0))
    for k in range(len(ref.t) - 1):
        s, _ = ins_step(s, imu.wb[k], imu.fb[k], 0.01)
    enc = simulate_encoder(ref.t, theta)
    att = vehicle_attitude(np.array([dcm2euler(s.C_nb)]), enc.theta[-1:], axis)
    assert np.all(np.abs(wrap_angle(att[0] - ref.euler[-1])) < np.deg2rad(0.01))


def test_mag_bounds_heading(ref):
    from pynavego.attitude import wrap_angle
    from pynavego.sim import simulate_mag
    imu, _ = simulate_imu(ref, "consumer", seed=0)
    gnss = simulate_gnss(ref, outages=[(30.0, 1e9)], seed=2)
    init = initial_state(ref)
    yaw = lambda r: rmse(nav_errors(r, ref)["att"][3000:, 2])
    y_ins = yaw(run_fusion(imu, init, gnss=gnss))
    y_mag = yaw(run_fusion(imu, init, gnss=gnss, mag=simulate_mag(ref)))
    assert y_mag < np.deg2rad(1.0) and y_mag < y_ins


def test_los_range_reduces_drift(ref):
    from pynavego.sim import simulate_los
    imu, _ = simulate_imu(ref, "industrial", seed=0)
    gnss = simulate_gnss(ref, outages=[(40.0, 1e9)], seed=2)
    init = initial_state(ref)
    los = simulate_los(ref)
    e0 = nav_errors(run_fusion(imu, init, gnss=gnss), ref)
    e1 = nav_errors(run_fusion(imu, init, gnss=gnss, los=los), ref)
    assert rmse(e1["horizontal"]) < rmse(e0["horizontal"])


def test_fmcw_radalt_flat_ground_unbiased():
    from pynavego.sim import FmcwRadarAltimeter, Terrain
    flat = Terrain((0.0, 0.0), waves=((0.0, 1e3, 0.0, 0.0),))
    alt = FmcwRadarAltimeter(dict(bias=0.0), seed=1)
    C = euler2dcm(np.deg2rad(5.0), np.deg2rad(-3.0), 0.0)
    r = []
    for k in range(60):
        alt.reset()
        r.append(alt.measure(10.0 * k, 0.0, 250.0, C, np.array([30.0, 0.0, 3.0]), flat, 0.1)["r"])
    r = np.array(r)
    # leading edge = closest ground = vertical height (tilt inside the beam); Doppler cancelled
    assert abs(np.mean(r) - 250.0) < 0.3 and np.std(r) < 0.6


def test_radalt_dem_bounds_altitude_and_position():
    from pynavego.sim import Terrain, simulate_radalt
    ref = generate_trajectory(duration=150.0, h0=300.0)
    terrain = Terrain((ref.lat[0], ref.lon[0]))
    imu, _ = simulate_imu(ref, "tactical", seed=0)
    gnss = simulate_gnss(ref, outages=[(60.0, 150.0)], seed=2)
    rad = simulate_radalt(ref, terrain, dict(freq=5.0), seed=7)
    init = initial_state(ref)
    m = ref.t >= 60.0
    e0 = nav_errors(run_fusion(imu, init, gnss=gnss), ref)
    e1 = nav_errors(run_fusion(imu, init, gnss=gnss, radalt=rad, dem=terrain.with_bias(2.0)), ref)
    assert rmse(e1["h"], m) < 1.5
    assert rmse(e1["horizontal"], m) < rmse(e0["horizontal"], m)


def test_deep_radar_integration_rotating_imu():
    """INS-steered radar (deep) detects more and has fewer outliers than the stand-alone
    altimeter at low SNR; the rotating IMU uses the encoder for the body-fixed antenna."""
    from pynavego.sim import RadarLink, Terrain, rotate_trajectory, rotation_angle, simulate_encoder
    ref = generate_trajectory(duration=90.0, h0=300.0)
    terrain = Terrain((ref.lat[0], ref.lon[0]))
    theta = rotation_angle(ref.t, 36.0)
    enc = simulate_encoder(ref.t, theta)
    sref = rotate_trajectory(ref, theta, "z")
    imu, _ = simulate_imu(sref, "industrial", seed=0)
    gnss = simulate_gnss(ref, outages=[(45.0, 100.0)], seed=2)
    stats = {}
    for aided in (False, True):
        link = RadarLink(ref, terrain, dict(snr_ref_db=-12.0, n_sweeps=16, dwell=0.1, pfa=1e-3,
                                            n_int_epochs=5, freq=5.0), seed=3, aided=aided)
        res = run_fusion(imu, initial_state(sref), gnss=gnss, radalt=link, dem=terrain,
                         encoder=(enc.theta, "z"))
        e = link.log["r"] - link.params["bias"] - link.log["r_min"]
        ok = np.isfinite(e)
        stats[aided] = (ok.mean(), np.mean(np.abs(e[ok]) > 5), rmse(nav_errors(res, ref)["h"], ref.t > 45))
    assert stats[True][1] < stats[False][1]          # fewer outliers
    assert stats[True][0] > 0.6                      # INS keeps the radar in track
    assert stats[True][2] < 3.0
