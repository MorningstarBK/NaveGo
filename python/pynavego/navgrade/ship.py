"""Analytic ship trajectory (reference motion) with sea-state wave motion.

All quantities and their time derivatives are closed form, so the truth IMU signal can be
computed exactly (no numerical differentiation of the trajectory).

Phases: moored (alignment, reduced wave motion, zero speed) -> acceleration -> cruise with
course changes.  Wave motion: roll (two components), pitch, yaw and heave.
"""
from dataclasses import dataclass, field

import numpy as np

D2R = np.pi / 180.0


def qstep(t, t0, T):
    """Quintic smooth step from 0 to 1 over [t0, t0+T]: value, 1st and 2nd derivative."""
    x = np.clip((np.asarray(t, float) - t0) / T, 0.0, 1.0)
    s = x**3 * (10.0 - 15.0 * x + 6.0 * x * x)
    ds = 30.0 * x * x * (1.0 - x) ** 2 / T
    dds = 60.0 * x * (1.0 - x) * (1.0 - 2.0 * x) / T**2
    return s, ds, dds


@dataclass
class Kinematics:
    euler: np.ndarray       # (N,3) roll, pitch, yaw (rad) of vehicle body b w.r.t. NED
    euler_dot: np.ndarray   # (N,3)
    vel: np.ndarray         # (N,3) NED velocity (m/s)
    acc: np.ndarray         # (N,3) d/dt of NED velocity components (m/s^2)


@dataclass
class ShipTrajectory:
    lat0_deg: float = 15.0
    lon0_deg: float = 112.0
    h0: float = 0.0
    t_moor: float = 3600.0          # moored (alignment) duration (s)
    t_accel: float = 600.0          # time to reach cruise speed (s)
    speed: float = 6.17             # cruise speed (m/s) ~ 12 kn
    course0_deg: float = 40.0
    # (time after departure (s), course change (deg)); turn rate turn_rate_deg (deg/s)
    turns: list = field(default_factory=lambda: [(3 * 3600, 70.0), (7 * 3600, -110.0),
                                                 (11 * 3600, 150.0), (15 * 3600, -60.0),
                                                 (19 * 3600, 95.0), (22 * 3600, -40.0)])
    turn_rate_deg: float = 0.5
    moored_wave_scale: float = 0.3
    # Wave components: (amplitude, period s, phase rad); angles in deg, heave in m.
    roll_waves: tuple = ((5.0, 10.0, 0.3), (2.0, 13.3, 1.7))
    pitch_waves: tuple = ((2.0, 7.5, 0.9),)
    yaw_waves: tuple = ((1.0, 15.0, 2.1),)
    heave_waves: tuple = ((1.0, 9.0, 0.4),)

    @property
    def lat0(self):
        return self.lat0_deg * D2R

    @property
    def lon0(self):
        return self.lon0_deg * D2R

    def _env(self, t):
        s, ds, dds = qstep(t, self.t_moor, self.t_accel)
        a = self.moored_wave_scale
        return a + (1 - a) * s, (1 - a) * ds, (1 - a) * dds

    def _waves(self, t, comps, scale, env):
        e, de, dde = env
        v = np.zeros_like(t); d = np.zeros_like(t); dd = np.zeros_like(t)
        for amp, per, ph in comps:
            w = 2 * np.pi / per
            s, c = np.sin(w * t + ph), np.cos(w * t + ph)
            A = amp * scale
            v += e * A * s
            d += de * A * s + e * A * w * c
            dd += dde * A * s + 2 * de * A * w * c - e * A * w * w * s
        return v, d, dd

    def course(self, t):
        chi = np.full_like(t, self.course0_deg * D2R); dchi = np.zeros_like(t)
        for ti, dc in self.turns:
            T = max(60.0, abs(dc) / self.turn_rate_deg)
            s, ds, _ = qstep(t, self.t_moor + ti, T)
            chi = chi + dc * D2R * s
            dchi = dchi + dc * D2R * ds
        return chi, dchi

    def kinematics(self, t):
        t = np.asarray(t, float)
        env = self._env(t)
        roll, droll, _ = self._waves(t, self.roll_waves, D2R, env)
        pitch, dpitch, _ = self._waves(t, self.pitch_waves, D2R, env)
        yw, dyw, _ = self._waves(t, self.yaw_waves, D2R, env)
        hv, dhv, ddhv = self._waves(t, self.heave_waves, 1.0, env)
        chi, dchi = self.course(t)
        U, dU, _ = qstep(t, self.t_moor, self.t_accel)
        U, dU = U * self.speed, dU * self.speed
        c, s = np.cos(chi), np.sin(chi)
        vel = np.stack((U * c, U * s, -dhv), axis=-1)
        acc = np.stack((dU * c - U * dchi * s, dU * s + U * dchi * c, -ddhv), axis=-1)
        euler = np.stack((roll, pitch, chi + yw), axis=-1)
        euler_dot = np.stack((droll, dpitch, dchi + dyw), axis=-1)
        return Kinematics(euler, euler_dot, vel, acc)
