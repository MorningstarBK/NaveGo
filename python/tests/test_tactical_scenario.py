import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from pynavego.fusion import initial_state, run_fusion  # noqa: E402
from pynavego.ins import ins_step  # noqa: E402
from pynavego.metrics import nav_errors, rmse  # noqa: E402
from pynavego.sim import (generate_ground_trajectory, simulate_gnss, simulate_imu,  # noqa: E402
                          true_imu_from_trajectory)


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


def test_gnss_outage_and_drift(ref):
    gnss = simulate_gnss(ref, outages=[(40.0, ref.t[-1] + 1.0)], seed=2)
    assert gnss.t.max() < 40.0 and len(gnss.t) == 40
    imu, _ = simulate_imu(ref, "tactical", seed=0)
    init = initial_state(ref)
    after = ref.t >= 40.0
    e_ins = nav_errors(run_fusion(imu, init), ref)
    e_out = nav_errors(run_fusion(imu, init, gnss=gnss), ref)
    assert rmse(e_out["horizontal"], after) < rmse(e_ins["horizontal"], after) / 3
    assert e_out["horizontal"][-1] > 5.0   # drifts without GNSS
