import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from pynavego.fusion import initial_state, run_fusion  # noqa: E402
from pynavego.ins import ins_step  # noqa: E402
from pynavego.metrics import nav_errors  # noqa: E402
from pynavego.sim import generate_ground_trajectory, simulate_imu, true_imu_from_trajectory  # noqa: E402


@pytest.fixture(scope="module")
def ref():
    return generate_ground_trajectory()


def test_ground_trajectory_shape(ref):
    assert ref.t[-1] == pytest.approx(440.0)
    assert np.ptp(ref.h) < 4.0                                  # nearly flat
    assert np.rad2deg(np.abs(ref.euler[:, 1]).max()) < 1.0      # pitch
    assert np.hypot(ref.vel[:, 0], ref.vel[:, 1]).max() < 16.0
    assert np.abs(ref.vel[:, 2]).max() < 0.2                    # vertical speed


def test_perfect_imu_reproduces_ground_trajectory(ref):
    imu = true_imu_from_trajectory(ref)
    s = initial_state(ref, att_err_deg=(0, 0, 0))
    for k in range(len(ref.t) - 1):
        s, _ = ins_step(s, imu.wb[k], imu.fb[k], ref.t[k + 1] - ref.t[k])
    assert abs(s.h - ref.h[-1]) < 1e-6
    assert abs(s.lat - ref.lat[-1]) * 6.4e6 < 1e-6
    assert np.allclose(s.C_nb, ref.C_nb[-1], atol=1e-9)


def test_gyro_axes_override_uses_common_random_numbers(ref):
    base, true = simulate_imu(ref, "tactical", seed=3)
    over, _ = simulate_imu(ref, "tactical", seed=3, gyro_axes={2: "navigation"})
    assert np.array_equal(base.fb, over.fb)                      # accelerometers untouched
    assert np.array_equal(base.wb[:, :2], over.wb[:, :2])        # gyro X/Y untouched
    dz_base = np.std(base.wb[:, 2] - true.wb[:, 2])
    dz_over = np.std(over.wb[:, 2] - true.wb[:, 2])
    assert dz_over < dz_base / 20                                # gyro Z much more accurate


def test_accel_scale_zero_gives_ideal_accelerometers(ref):
    imu, true = simulate_imu(ref, "tactical", seed=3, accel_scale=0.0)
    assert np.array_equal(imu.fb, true.fb)


def test_xy_gyros_matter_more_than_z_for_ground_ins(ref):
    """Flat ground trajectory: tilt (roll/pitch) errors drive INS drift, heading errors barely do."""
    init = initial_state(ref, att_err_deg=(0, 0, 0))
    end = {}
    for name, gax in (("z", {2: "navigation"}), ("xy", {0: "navigation", 1: "navigation"})):
        imu, _ = simulate_imu(ref, "tactical", seed=0, gyro_axes=gax, accel_scale=0.0)
        end[name] = nav_errors(run_fusion(imu, init), ref)["horizontal"][-1]
    assert end["xy"] < end["z"] / 5


def _bias_only_error(ref, bias):
    """Horizontal INS error with a constant gyro bias (rad/s), ideal accel, perfect init."""
    from pynavego.earth import radius
    true = true_imu_from_trajectory(ref)
    s = initial_state(ref, att_err_deg=(0, 0, 0))
    out = np.zeros(len(ref.t))
    for k in range(len(ref.t) - 1):
        s, _ = ins_step(s, true.wb[k] + bias, true.fb[k], ref.t[k + 1] - ref.t[k])
        RM, RN = radius(ref.lat[k + 1])
        out[k + 1] = np.hypot((s.lat - ref.lat[k + 1]) * (RM + ref.h[k + 1]),
                              (s.lon - ref.lon[k + 1]) * (RN + ref.h[k + 1]) * np.cos(ref.lat[k + 1]))
    return out


def test_horizontal_gyro_bias_error_grows_like_t_cubed(ref):
    eps = np.deg2rad(1.0) / 3600.0
    ex = _bias_only_error(ref, np.array([eps, 0.0, 0.0]))
    ez = _bias_only_error(ref, np.array([0.0, 0.0, eps]))
    i1, i2 = np.searchsorted(ref.t, [200.0, 440.0])
    slope = np.log(ex[i2] / ex[i1]) / np.log(ref.t[i2] / ref.t[i1])
    assert 2.5 < slope < 3.2                                     # ~ t^3
    theory = 9.80665 * eps * 440.0**3 / 6.0                      # g * eps * t^3 / 6
    assert 0.5 * theory < ex[-1] < 1.1 * theory                  # body bias partly averages out in turns
    assert ez[-1] < ex[-1] / 50                                  # heading gyro: weak coupling on flat ground
