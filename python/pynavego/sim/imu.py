"""Inertial sensor simulation (cf. NaveGo simulation/acc_gen.m, gyro_gen.m, conversions/imu_si_errors.m).

Error model per axis: measured = true + static (turn-on) bias + Gauss-Markov dynamic bias
(bias instability) + white noise (ARW / VRW).
"""
from dataclasses import dataclass

import numpy as np

from ..attitude import dcm2rotvec
from ..earth import earth_rate, gravity, radius, transport_rate

G0 = 9.80665
D2R = np.pi / 180.0

# Datasheet-style units: arw deg/sqrt(h), vrw m/s/sqrt(h), gyro biases deg/h,
# accel biases mg, correlation times s.  Values are representative, not exact datasheets.
IMU_PRESETS = {
    "tactical": dict(arw=0.15, vrw=0.05, gb_sta=1.0, ab_sta=1.0, gb_dyn=0.5, ab_dyn=0.05,
                     gb_corr=300.0, ab_corr=300.0),
    # Navigation-grade (ring-laser/FOG class) gyros; accelerometers ~ 0.05 mg.
    "navigation": dict(arw=0.002, vrw=0.01, gb_sta=0.01, ab_sta=0.05, gb_dyn=0.005, ab_dyn=0.01,
                       gb_corr=300.0, ab_corr=300.0),
    "industrial": dict(arw=0.3, vrw=0.03, gb_sta=10.0, ab_sta=5.0, gb_dyn=6.25, ab_dyn=0.1,
                       gb_corr=100.0, ab_corr=100.0),
    "consumer": dict(arw=0.6, vrw=0.3, gb_sta=200.0, ab_sta=30.0, gb_dyn=20.0, ab_dyn=1.0,
                     gb_corr=100.0, ab_corr=100.0),
}


def imu_errors_si(spec):
    """Convert datasheet units to SI (rad/s/sqrt(Hz), m/s^2/sqrt(Hz), rad/s, m/s^2)."""
    return dict(
        arw=spec["arw"] * D2R / 60.0,
        vrw=spec["vrw"] / 60.0,
        gb_sta=spec["gb_sta"] * D2R / 3600.0,
        ab_sta=spec["ab_sta"] * 1e-3 * G0,
        gb_dyn=spec["gb_dyn"] * D2R / 3600.0,
        ab_dyn=spec["ab_dyn"] * 1e-3 * G0,
        gb_corr=float(spec["gb_corr"]),
        ab_corr=float(spec["ab_corr"]),
    )


@dataclass
class ImuData:
    t: np.ndarray    # (N,)
    wb: np.ndarray   # (N,3) rad/s; sample k covers [t_k, t_k+1)
    fb: np.ndarray   # (N,3) m/s^2
    err: dict        # SI error parameters (empty for a perfect IMU)

    @property
    def freq(self):
        return 1.0 / (self.t[1] - self.t[0])


def true_imu_from_trajectory(ref):
    """Error-free gyro/accelerometer outputs that make ins_step reproduce `ref`."""
    N = len(ref.t)
    dt = ref.t[1] - ref.t[0]
    wb = np.zeros((N, 3)); fb = np.zeros((N, 3))
    for k in range(N - 1):
        C0, C1 = ref.C_nb[k], ref.C_nb[k + 1]
        lat, h, v = ref.lat[k], ref.h[k], ref.vel[k]
        RM, RN = radius(lat)
        w_ie = earth_rate(lat)
        w_en = transport_rate(lat, v, h, RM, RN)
        wb[k] = dcm2rotvec(C0.T @ C1) / dt + C0.T @ (w_ie + w_en)
        f_n = (ref.vel[k + 1] - v) / dt - gravity(lat, h) + np.cross(2.0 * w_ie + w_en, v)
        fb[k] = np.linalg.solve(0.5 * (C0 + C1), f_n)
    wb[-1], fb[-1] = wb[-2], fb[-2]
    return ImuData(ref.t.copy(), wb, fb, {})


def gauss_markov(n, sigma, tau, dt, rng):
    """First-order Gauss-Markov process (n,3) with steady-state std `sigma`."""
    a = np.exp(-dt / tau)
    q = sigma * np.sqrt(1.0 - a * a)
    out = np.empty((n, 3))
    b = rng.normal(0.0, sigma, 3)
    for k in range(n):
        out[k] = b
        b = a * b + q * rng.normal(size=3)
    return out


def _as_spec(spec):
    return IMU_PRESETS[spec] if isinstance(spec, str) else spec


def simulate_imu(ref, spec="industrial", seed=0, gyro_axes=None, accel_scale=1.0):
    """Return (ImuData with errors, true ImuData). `spec` is a preset name or a datasheet dict.

    gyro_axes: optional {axis: preset-or-dict} giving individual gyro axes (0=x, 1=y, 2=z, body
        frame) their own error spec, e.g. {2: "navigation"}. The random draws are the same as
        without the override and are only rescaled per axis (common random numbers), so runs that
        differ only in gyro_axes are directly comparable. Correlation times must match `spec`.
    accel_scale: multiplies every accelerometer error (0 = ideal accelerometers).
    """
    spec = _as_spec(spec)
    e = imu_errors_si(spec)
    gs = {k: np.ones(3) for k in ("arw", "gb_sta", "gb_dyn")}
    for ax, sp in (gyro_axes or {}).items():
        ea = imu_errors_si(_as_spec(sp))
        if ea["gb_corr"] != e["gb_corr"]:
            raise ValueError("gyro_axes specs must share gb_corr with the base spec")
        for k in gs:
            gs[k][ax] = ea[k] / e[k]
    rng = np.random.default_rng(seed)
    true = true_imu_from_trajectory(ref)
    N = len(ref.t); dt = ref.t[1] - ref.t[0]; fs = 1.0 / dt

    gb_sta = e["gb_sta"] * rng.choice([-1.0, 1.0], 3) * gs["gb_sta"]
    ab_sta = e["ab_sta"] * rng.choice([-1.0, 1.0], 3) * accel_scale
    gb_true = gb_sta + gauss_markov(N, e["gb_dyn"], e["gb_corr"], dt, rng) * gs["gb_dyn"]
    ab_true = ab_sta + gauss_markov(N, e["ab_dyn"], e["ab_corr"], dt, rng) * accel_scale
    wb = true.wb + gb_true + e["arw"] * gs["arw"] * np.sqrt(fs) * rng.normal(size=(N, 3))
    fb = true.fb + ab_true + accel_scale * e["vrw"] * np.sqrt(fs) * rng.normal(size=(N, 3))
    e["gb_sta_vec"], e["ab_sta_vec"] = gb_sta, ab_sta
    e["gb_true"], e["ab_true"] = gb_true, ab_true      # total bias time series (sensor frame)
    return ImuData(ref.t.copy(), wb, fb, e), true
