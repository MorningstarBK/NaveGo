"""Navigation-grade IMU error model (truth side) applied to ideal increments.

Gyro (sensor frame s, per IMU interval dt):
  dtheta_m = Q[(I + S_g + M_g) dtheta + G_g dv + b_g(t) dt + n_arw]
  b_g(t)   = b_turn-on + GM (bias instability) + rate random walk + k_T,g (T(t) - T0)
Accelerometer (axis i at lever arm r_i from the IMU centre -> size effect):
  dv_m     = Q[(I + S_a + M_a) dv_size + K2 (dv_size^2 / dt) + b_a(t) dt + n_vrw]
Q = quantizer with residual carry (pulse output).  S = diagonal scale-factor errors,
M = non-orthogonality / misalignment (off-diagonal), G_g = g-sensitive drift,
K2 = second-order accelerometer nonlinearity.

Units in the spec dicts: deg/h, deg/sqrt(h), deg/h/sqrt(h), ppm, arcsec, deg/h/g,
ug, ug/sqrt(Hz), ug/g^2, ug/degC, deg/h/degC, mm, s.
"""
from dataclasses import dataclass

import numpy as np

from .earth import ARCSEC, G0

DPH = np.pi / 180.0 / 3600.0          # deg/h -> rad/s
UG = 1e-6 * G0                        # micro-g -> m/s^2

PRESETS = {
    # High-end navigation-grade RLG/FOG IMU of the class used in marine RINS.
    "nav_high": dict(
        gb_turnon=0.005, gb_gm=0.001, gb_tau=3600.0, arw=0.0008, rrw=0.0001,
        gb_temp=0.0001, g_sens=0.0003, gsf_ppm=2.0, gmis_arcsec=3.0, gquant_arcsec=0.1,
        ab_turnon=30.0, ab_gm=5.0, ab_tau=3600.0, vrw=5.0, ab_temp=0.5, asf_ppm=20.0,
        amis_arcsec=5.0, k2=5.0, aquant=2e-5, lever_mm=25.0, lever_err_mm=0.3),
    # Top-end navigation grade (marine RINS class): nav_high with ARW 0.0005 deg/sqrt(h).
    "nav_marine": None,
    # Typical (standard) navigation-grade strapdown IMU (~0.01 deg/h, ~1 nmi/h class).
    "nav": dict(
        gb_turnon=0.01, gb_gm=0.003, gb_tau=3600.0, arw=0.002, rrw=0.0003,
        gb_temp=0.0003, g_sens=0.0005, gsf_ppm=5.0, gmis_arcsec=5.0, gquant_arcsec=0.2,
        ab_turnon=50.0, ab_gm=10.0, ab_tau=3600.0, vrw=10.0, ab_temp=1.0, asf_ppm=40.0,
        amis_arcsec=10.0, k2=10.0, aquant=5e-5, lever_mm=30.0, lever_err_mm=0.5),
}


PRESETS["nav_marine"] = dict(PRESETS["nav_high"], arw=0.0005)


def si_params(spec):
    """Spec (datasheet units) -> SI values used by both the simulator and the filter."""
    s = dict(spec)
    return dict(
        gb_turnon=s["gb_turnon"] * DPH, gb_gm=s["gb_gm"] * DPH, gb_tau=s["gb_tau"],
        arw=s["arw"] * np.pi / 180.0 / 60.0, rrw=s["rrw"] * DPH / 60.0,
        gb_temp=s["gb_temp"] * DPH, g_sens=s["g_sens"] * DPH / G0,
        gsf=s["gsf_ppm"] * 1e-6, gmis=s["gmis_arcsec"] * ARCSEC, gquant=s["gquant_arcsec"] * ARCSEC,
        ab_turnon=s["ab_turnon"] * UG, ab_gm=s["ab_gm"] * UG, ab_tau=s["ab_tau"],
        vrw=s["vrw"] * UG, ab_temp=s["ab_temp"] * UG, asf=s["asf_ppm"] * 1e-6,
        amis=s["amis_arcsec"] * ARCSEC, k2=s["k2"] * UG / G0**2, aquant=s["aquant"],
        lever=s["lever_mm"] * 1e-3, lever_err=s["lever_err_mm"] * 1e-3)


def _gm_series(n, sigma, tau, dt, rng):
    a = np.exp(-dt / tau)
    q = sigma * np.sqrt(1.0 - a * a)
    w = rng.normal(size=(n, 3)) * q
    out = np.empty((n, 3))
    b = rng.normal(0.0, sigma, 3)
    for k in range(n):
        out[k] = b
        b = a * b + w[k]
    return out


class Quantizer:
    """Pulse output with residual carry: the integrated error stays within one quantum."""

    def __init__(self, q):
        self.q = q
        self.res = np.zeros(3)

    def __call__(self, x):
        if self.q <= 0:
            return x
        c = np.cumsum(x, axis=0) + self.res
        Q = np.round(c / self.q) * self.q
        out = np.diff(np.vstack((np.zeros((1, 3)), Q)), axis=0)
        self.res = c[-1] - Q[-1]
        return out


@dataclass
class TemperatureProfile:
    """Residual (after factory thermal compensation) temperature excursion of the IMU (degC)."""
    warmup: float = 4.0
    warmup_tau: float = 1800.0
    daily: float = 3.0

    def __call__(self, t):
        return (self.warmup * (1.0 - np.exp(-t / self.warmup_tau))
                + self.daily * np.sin(2 * np.pi * t / 86400.0 + 0.7))


class NavGradeIMU:
    """Truth error generator for one IMU realisation (one Monte Carlo seed)."""

    def __init__(self, spec="nav_high", duration=90000.0, fs=100.0, seed=0, temperature=None,
                 enable=None):
        self.spec = PRESETS[spec] if isinstance(spec, str) else dict(spec)
        p = self.p = si_params(self.spec)
        on = dict(bias=True, noise=True, sf=True, mis=True, gsens=True, k2=True, temp=True,
                  quant=True, size=True)
        if enable is not None:
            on.update(enable)
        self.on = on
        rng = np.random.default_rng(seed)
        self.fs, self.dt = fs, 1.0 / fs
        sgn = lambda: rng.choice([-1.0, 1.0], 3) * rng.uniform(0.5, 1.0, 3)
        # Constant (per-run) error parameters.
        self.gb0 = p["gb_turnon"] * sgn()
        self.ab0 = p["ab_turnon"] * sgn()
        self.Sg = np.diag(rng.normal(0, p["gsf"], 3))
        self.Sa = np.diag(rng.normal(0, p["asf"], 3))
        off = lambda s: (lambda M: M - np.diag(np.diag(M)))(rng.normal(0, s, (3, 3)))
        self.Mg = off(p["gmis"])
        self.Ma = off(p["amis"])
        self.Gg = rng.normal(0, p["g_sens"], (3, 3))
        self.K2 = rng.normal(0, p["k2"], 3)
        self.kTg = p["gb_temp"] * sgn()
        self.kTa = p["ab_temp"] * sgn()
        # Accelerometer lever arms (size effect): nominal geometry + unknown calibration error.
        L = p["lever"]
        self.r_nom = np.array([[0.0, L, -L], [-L, 0.0, L], [L, -L, 0.0]]).T  # column i = r_i
        self.r_true = self.r_nom + rng.normal(0, p["lever_err"], (3, 3))
        # Slow bias processes at 1 Hz (interpolated to the IMU rate).
        n1 = int(duration) + 2
        self.t1 = np.arange(n1, dtype=float)
        self.gb_slow = _gm_series(n1, p["gb_gm"], p["gb_tau"], 1.0, rng) \
            + np.cumsum(rng.normal(0, p["rrw"], (n1, 3)), axis=0)
        self.ab_slow = _gm_series(n1, p["ab_gm"], p["ab_tau"], 1.0, rng)
        self.temp = temperature or TemperatureProfile()
        self.qg = Quantizer(p["gquant"] if on["quant"] else 0.0)
        self.qa = Quantizer(p["aquant"] if on["quant"] else 0.0)
        self.rng = np.random.default_rng(seed + 1_000_003)

    def bias_at(self, t):
        """Total true gyro and accel bias (rad/s, m/s^2) at times t, shape (N,3)."""
        gb = np.zeros((len(t), 3)); ab = np.zeros((len(t), 3))
        if self.on["bias"]:
            gb += self.gb0 + np.column_stack([np.interp(t, self.t1, self.gb_slow[:, i]) for i in range(3)])
            ab += self.ab0 + np.column_stack([np.interp(t, self.t1, self.ab_slow[:, i]) for i in range(3)])
        if self.on["temp"]:
            T = self.temp(t)[:, None]
            gb += self.kTg * T
            ab += self.kTa * T
        return gb, ab

    def measure(self, ch):
        """Measured (dtheta, dv) for a TruthChunk."""
        dt, on, p = self.dt, self.on, self.p
        tm = 0.5 * (ch.t[1:] + ch.t[:-1])
        n = len(tm)
        dth, dv = ch.dtheta, ch.dv
        if on["size"]:
            # Accelerometer i senses e_i . (f + dw/dt x r_i + w x (w x r_i)).
            trW = np.trace(ch.W, axis1=1, axis2=2)
            add = np.empty_like(dv)
            for i in range(3):
                r = self.r_true[:, i]
                v = np.cross(ch.dw, r) + ch.W @ r - trW[:, None] * r
                add[:, i] = v[:, i]
            dv = dv + add
        gb, ab = self.bias_at(tm)
        Kg = np.eye(3) + (self.Sg if on["sf"] else 0) + (self.Mg if on["mis"] else 0)
        Ka = np.eye(3) + (self.Sa if on["sf"] else 0) + (self.Ma if on["mis"] else 0)
        g = dth @ Kg.T + gb * dt
        a = dv @ Ka.T + ab * dt
        if on["gsens"]:
            g = g + dv @ self.Gg.T
        if on["k2"]:
            a = a + self.K2 * dv**2 / dt
        if on["noise"]:
            g = g + self.p["arw"] * np.sqrt(dt) * self.rng.normal(size=(n, 3))
            a = a + self.p["vrw"] * np.sqrt(dt) * self.rng.normal(size=(n, 3))
        return self.qg(g), self.qa(a)
