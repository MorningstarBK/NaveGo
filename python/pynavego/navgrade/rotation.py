"""IMU rotation modulation (indexing) schemes on a two-axis turntable.

Frames: b = vehicle body, s = IMU sensor frame.  Outer axis = body z, inner axis = x of
the outer gimbal:   C_bs = Rz(theta_z) Rx(theta_x),
                    w_bs^s = [dtheta_x, dtheta_z sin(theta_x), dtheta_z cos(theta_x)].

Each step rotates one axis by +-pi with a smooth profile
    theta = theta0 + delta (x - sin(2 pi x) / 2 pi),  x = tau / t_move,
(zero rate at both ends) followed by a dwell.  The 'dual' 8-step sequence visits the four
orientations I, Rz(pi), Rz(pi)Rx(pi), Rx(pi) twice each, once in each rotation sense:
the dwell-averaged C_bs is zero (all six bias components modulated) and every axis turns
the same angle forward and backward, cancelling scale-factor / misalignment x table-rate
products over a cycle.
"""
from dataclasses import dataclass

import numpy as np

PI = np.pi
SCHEMES = {
    "none": [],
    "single": [("z", PI), ("z", -PI)],
    "dual": [("z", PI), ("x", PI), ("z", -PI), ("x", -PI),
             ("z", -PI), ("x", -PI), ("z", PI), ("x", PI)],
}


def rx(a):
    c, s = np.cos(a), np.sin(a)
    o, z = np.ones_like(a), np.zeros_like(a)
    return np.stack((np.stack((o, z, z), -1), np.stack((z, c, -s), -1), np.stack((z, s, c), -1)), -2)


def rz(a):
    c, s = np.cos(a), np.sin(a)
    o, z = np.ones_like(a), np.zeros_like(a)
    return np.stack((np.stack((c, -s, z), -1), np.stack((s, c, z), -1), np.stack((z, z, o), -1)), -2)


@dataclass
class RotationScheme:
    name: str = "dual"
    t_move: float = 10.0      # s per 180 deg move (peak rate 36 deg/s)
    t_dwell: float = 50.0     # s dwell after each move
    t_start: float = 0.0

    def __post_init__(self):
        self.steps = SCHEMES[self.name]
        n = len(self.steps)
        self.axis = np.array([1 if a == "z" else 0 for a, _ in self.steps], int)
        self.delta = np.array([d for _, d in self.steps], float)
        z0 = np.zeros(n); x0 = np.zeros(n)
        for j in range(1, n):
            z0[j] = z0[j - 1] + (self.delta[j - 1] if self.axis[j - 1] == 1 else 0.0)
            x0[j] = x0[j - 1] + (self.delta[j - 1] if self.axis[j - 1] == 0 else 0.0)
        self.z0, self.x0 = z0, x0
        self.period = n * (self.t_move + self.t_dwell)

    def angles(self, t):
        """theta_z, theta_x, rates and accelerations at times t (arrays)."""
        t = np.asarray(t, float)
        zeros = np.zeros_like(t)
        if not self.steps:
            return zeros, zeros, zeros, zeros
        Ts = self.t_move + self.t_dwell
        ph = np.mod(np.maximum(t - self.t_start, 0.0), self.period)
        j = np.minimum((ph // Ts).astype(int), len(self.steps) - 1)
        tau = ph - j * Ts
        x = np.clip(tau / self.t_move, 0.0, 1.0)
        moving = (tau < self.t_move) & (t >= self.t_start)
        prog = np.where(moving, x - np.sin(2 * PI * x) / (2 * PI), 1.0)
        prog = np.where(t >= self.t_start, prog, 0.0)
        rate = np.where(moving, (1.0 - np.cos(2 * PI * x)) / self.t_move, 0.0)
        d = self.delta[j]; isz = self.axis[j] == 1
        thz = self.z0[j] + np.where(isz, d * prog, 0.0)
        thx = self.x0[j] + np.where(~isz, d * prog, 0.0)
        dthz = np.where(isz, d * rate, 0.0)
        dthx = np.where(~isz, d * rate, 0.0)
        return thz, thx, dthz, dthx

    def C_bs(self, thz, thx):
        return rz(thz) @ rx(thx)

    @staticmethod
    def w_bs(thz, thx, dthz, dthx):
        return np.stack((dthx, dthz * np.sin(thx), dthz * np.cos(thx)), axis=-1)
