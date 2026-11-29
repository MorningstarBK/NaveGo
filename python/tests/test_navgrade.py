"""Tests for the navigation-grade RINS (pynavego.navgrade)."""
import numpy as np
import pytest

from pynavego.navgrade.earth import GravityModel, normal_gravity, radii
from pynavego.navgrade.imu_model import Quantizer
from pynavego.navgrade.kalman import NX, error_dynamics, gyro_G
from pynavego.navgrade.navigator import GravityConfig, NavConfig, run
from pynavego.navgrade.rotation import RotationScheme
from pynavego.navgrade.ship import ShipTrajectory
from pynavego.navgrade.strapdown import Strapdown, orthonormalize, rotvec2dcm
from pynavego.navgrade.truth import TruthSimulator


def test_normal_gravity_wgs84():
    assert normal_gravity(0.0, 0.0)[2] == pytest.approx(9.7803253359, abs=1e-9)
    assert normal_gravity(np.pi / 2, 0.0)[2] == pytest.approx(9.8321849378, abs=1e-8)
    # free-air gradient ~ -3.086e-6 s^-2
    d = normal_gravity(0.7, 100.0)[2] - normal_gravity(0.7, 0.0)[2]
    assert d / 100.0 == pytest.approx(-3.086e-6, rel=0.01)


def test_dual_axis_scheme_modulates_all_biases():
    sc = RotationScheme("dual", 10.0, 50.0)
    t = np.arange(0.0, sc.period, 0.05)
    thz, thx, _, _ = sc.angles(t)
    C = sc.C_bs(thz, thx)
    assert np.abs(C.mean(axis=0)).max() < 1e-3          # every bias axis averages out
    z, x, _, _ = sc.angles(np.array([sc.period]))
    assert abs(z[0]) < 1e-12 and abs(x[0]) < 1e-12      # back to the start orientation
    s1 = RotationScheme("single")
    C1 = s1.C_bs(*s1.angles(np.arange(0, s1.period, 0.05))[:2]).mean(axis=0)
    assert C1[2, 2] == pytest.approx(1.0)                # single axis cannot modulate z


def test_quantizer_carry_bounded():
    q = Quantizer(1e-3)
    x = np.random.default_rng(0).normal(0, 3e-4, (5000, 3))
    y = np.vstack([q(x[i:i + 500]) for i in range(0, 5000, 500)])
    assert np.abs(np.cumsum(y - x, axis=0)).max() <= 0.5e-3 + 1e-12


def _perfect_run(minutes, scheme="dual"):
    traj = ShipTrajectory(t_moor=300.0, t_accel=120.0)
    ts = TruthSimulator(traj, RotationScheme(scheme), GravityModel(), 100.0)
    ch = ts.chunk(60 * 100 * minutes)
    sd = Strapdown(ch.lat[0], ch.lon[0], ch.h[0], ch.vel[0], ch.C_ns[0])
    for e in range(60 * minutes):
        Cb, dV = sd.body_increments(ch.dtheta[e * 100:(e + 1) * 100], ch.dv[e * 100:(e + 1) * 100])
        for j in range(10):
            sd.nav_step(Cb[j], dV[j])
        sd.C = orthonormalize(sd.C)
        k = (e + 1) * 100
        sd.h, sd.vel[2] = ch.h[k], ch.vel[k, 2]       # vertical channel slaved (unstable)
    RM, RN = radii(ch.lat[-1])
    dn = (sd.lat - ch.lat[-1]) * RM
    de = (sd.lon - ch.lon[-1]) * RN * np.cos(ch.lat[-1])
    E = sd.C @ ch.C_ns[-1].T
    return np.hypot(dn, de), np.abs([E[1, 2], E[2, 0], E[0, 1]]).max()


def test_perfect_imu_algorithm_error_small():
    """Exact truth increments through the INS: only algorithm error remains."""
    horiz, att = _perfect_run(15)
    assert horiz < 0.2                       # m after 15 min with 36 deg/s indexing + waves
    assert att < np.deg2rad(0.01 / 3600)     # < 0.01 arcsec


def test_error_model_matches_nonlinear_ins():
    """Linearised 31-state model vs. difference of two nonlinear INS runs (300 s)."""
    traj = ShipTrajectory(t_moor=0.0, t_accel=120.0)
    ts = TruthSimulator(traj, RotationScheme("dual"), GravityModel(), 100.0)
    ch = ts.chunk(300 * 100)
    ref = Strapdown(ch.lat[0], ch.lon[0], ch.h[0], ch.vel[0], ch.C_ns[0])
    x0 = np.zeros(NX)
    x0[0:3] = np.deg2rad([5, -4, 20]) / 3600          # attitude (rad)
    x0[3:6] = [0.01, -0.02, 0.0]
    x0[6] = 2.0 / 6.4e6; x0[7] = -3.0 / 6.4e6
    bg = np.deg2rad([0.01, -0.02, 0.015]) / 3600       # true - est gyro bias
    ba = np.array([30e-6, -20e-6, 10e-6]) * 9.8
    x0[9:12] = bg; x0[12:15] = ba
    pert = Strapdown(ch.lat[0] + x0[6], ch.lon[0] + x0[7], ch.h[0], ch.vel[0] + x0[3:6],
                     rotvec2dcm(-x0[0:3]) @ ch.C_ns[0])
    Phi = np.eye(NX)
    for e in range(300):
        sl = slice(e * 100, (e + 1) * 100)
        dth, dv = ch.dtheta[sl], ch.dv[sl]
        Cb, dV = ref.body_increments(dth, dv)
        Cbp, dVp = pert.body_increments(dth + bg * 0.01, dv + ba * 0.01)  # residual = +bg
        C_sum = np.zeros((3, 3)); CG = np.zeros((3, 9)); CF = np.zeros((3, 3)); fn = np.zeros(3)
        w = dth.reshape(10, 10, 3).sum(1) / 0.1
        for j in range(10):
            C0 = ref.C
            fn += ref.nav_step(Cb[j], dV[j])
            pert.nav_step(Cbp[j], dVp[j])
            Cm = 0.5 * (C0 + ref.C)
            C_sum += Cm; CG += Cm @ gyro_G(w[j]); CF += Cm * (dV[j] / 0.1)[None]
        # vertical channel of both slaved to truth (it is unstable and not under test here)
        k = (e + 1) * 100
        for s in (ref, pert):
            s.h, s.vel[2] = ch.h[k], ch.vel[k, 2]
        F = error_dynamics(ref.lat, ref.h, ref.vel, fn / 10, C_sum / 10, CG / 10, CF / 10, 3600.0, 2500.0)
        F[5, :] = 0.0; F[8, :] = 0.0
        Phi = (np.eye(NX) + F + 0.5 * F @ F) @ Phi
    x_lin = Phi @ x0
    E = pert.C @ ref.C.T
    phi = np.array([E[1, 2], E[2, 0], E[0, 1]])
    dvel = pert.vel - ref.vel
    assert np.allclose(phi, x_lin[0:3], atol=0.02 * np.abs(x_lin[0:3]).max())
    assert np.allclose(dvel[:2], x_lin[3:5], atol=0.03 * np.abs(x_lin[3:5]).max())
    assert (pert.lat - ref.lat) == pytest.approx(x_lin[6], rel=0.03)
    assert (pert.lon - ref.lon) == pytest.approx(x_lin[7], rel=0.03)


def test_short_scenario_filter_consistent():
    cfg = NavConfig(t_align=1200.0, t_free=900.0, chunk_s=300.0,
                    gravity=GravityConfig(), seed=3)
    r = run(cfg)
    sig = np.hypot(r.sig_ned[-1, 0], r.sig_ned[-1, 1])
    assert r.final_horiz() < 4.0 * sig
    assert r.final_horiz() < 150.0
