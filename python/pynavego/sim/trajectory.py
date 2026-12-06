"""Reference trajectory generator (NaveGo ships none; this one is built for this package).

Velocity/attitude come from smooth analytic profiles (speed, turn rate, climb rate with a
coordinated-turn roll); position is integrated with exactly the same formulas as ins_step.
"""
from dataclasses import dataclass

import numpy as np

from ..attitude import euler2dcm
from ..earth import radius


@dataclass
class Trajectory:
    t: np.ndarray        # (N,)
    lat: np.ndarray      # (N,) rad
    lon: np.ndarray      # (N,) rad
    h: np.ndarray        # (N,) m
    vel: np.ndarray      # (N,3) NED m/s
    euler: np.ndarray    # (N,3) roll, pitch, yaw rad
    C_nb: np.ndarray     # (N,3,3)

    @property
    def freq(self):
        return 1.0 / (self.t[1] - self.t[0])


def _smoothstep(t, t0, t1):
    x = np.clip((t - t0) / (t1 - t0), 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def generate_trajectory(duration=600.0, freq=100.0, lat0_deg=21.0285, lon0_deg=105.8542,
                        h0=20.0, yaw0_deg=30.0, speed=15.0, climb_amp=3.0, still=10.0):
    """Vehicle that stands still for `still` s, then cruises with turns and climbs/descents."""
    dt = 1.0 / freq
    t = np.arange(int(round(duration * freq)) + 1) * dt
    env = _smoothstep(t, still, still + 20.0)

    spd = env * (speed + 5.0 * np.sin(2 * np.pi * t / 200.0))
    yaw_rate = env * 0.04 * np.sin(2 * np.pi * t / 90.0)
    climb = env * climb_amp * np.sin(2 * np.pi * t / 150.0)

    yaw = np.deg2rad(yaw0_deg) + np.concatenate(
        ([0.0], np.cumsum(0.5 * (yaw_rate[1:] + yaw_rate[:-1]) * dt)))
    return _assemble(t, dt, spd, yaw, climb, yaw_rate, lat0_deg, lon0_deg, h0)


def _assemble(t, dt, spd, yaw, climb, yaw_rate, lat0_deg, lon0_deg, h0):
    """Build a Trajectory from speed/yaw/climb profiles (position integrated like ins_step)."""
    pitch = np.arctan2(climb, np.maximum(spd, 1e-6))
    roll = np.arctan(spd * yaw_rate / 9.80)

    vel = np.column_stack((spd * np.cos(yaw), spd * np.sin(yaw), -climb))

    N = len(t)
    lat = np.empty(N); lon = np.empty(N); h = np.empty(N)
    lat[0], lon[0], h[0] = np.deg2rad(lat0_deg), np.deg2rad(lon0_deg), h0
    for k in range(N - 1):
        RM, RN = radius(lat[k])
        va = 0.5 * (vel[k] + vel[k + 1])
        lat[k + 1] = lat[k] + va[0] / (RM + h[k]) * dt
        lon[k + 1] = lon[k] + va[1] / ((RN + h[k]) * np.cos(lat[k])) * dt
        h[k + 1] = h[k] - va[2] * dt

    euler = np.column_stack((roll, pitch, yaw))
    C = np.array([euler2dcm(*e) for e in euler])
    return Trajectory(t, lat, lon, h, vel, euler, C)


# (t_end s, speed m/s, yaw rate deg/s): stand still, drive straight while GNSS is available,
# then a mixed sequence of left/right turns and speed changes.
GROUND_SEGMENTS = (
    (10.0, 0.0, 0.0), (40.0, 12.0, 0.0), (70.0, 12.0, 3.0), (100.0, 14.0, 0.0),
    (140.0, 14.0, -2.5), (180.0, 10.0, 0.0), (220.0, 10.0, 4.0), (250.0, 15.0, 0.0),
    (300.0, 15.0, -3.0), (330.0, 12.0, 0.0), (370.0, 12.0, 2.5), (400.0, 8.0, 0.0),
    (440.0, 8.0, -3.0),
)


def _moving_average(x, n):
    """Centered moving average over n samples with edge padding (smooths segment steps)."""
    if n <= 1:
        return x
    pad = n // 2
    xp = np.concatenate((np.full(pad, x[0]), x, np.full(n - 1 - pad, x[-1])))
    c = np.concatenate(([0.0], np.cumsum(xp)))
    return (c[n:] - c[:-n]) / n


def generate_ground_trajectory(segments=GROUND_SEGMENTS, freq=100.0, lat0_deg=21.0285,
                               lon0_deg=105.8542, h0=20.0, yaw0_deg=30.0, alt_amp=1.5,
                               alt_period=120.0, smooth=6.0):
    """Ground vehicle moving almost entirely in the horizontal plane.

    `segments` is a sequence of (t_end, speed, yaw_rate_deg_s) pieces; steps between pieces are
    smoothed with a `smooth`-second moving average. Altitude only wobbles by +-`alt_amp` m
    (road grade), so pitch stays below ~0.5 deg. Duration = last t_end (440 s by default).
    """
    dt = 1.0 / freq
    duration = segments[-1][0]
    t = np.arange(int(round(duration * freq)) + 1) * dt
    ends = np.array([sg[0] for sg in segments])
    idx = np.minimum(np.searchsorted(ends, t, side="right"), len(segments) - 1)
    n = int(round(smooth * freq))
    spd = _moving_average(np.array([segments[i][1] for i in idx]), n)
    yaw_rate = _moving_average(np.deg2rad(np.array([segments[i][2] for i in idx])), n)

    moving = _smoothstep(t, 10.0, 20.0)  # no grade while standing still
    w = 2 * np.pi / alt_period
    climb = moving * alt_amp * w * np.cos(w * t)
    yaw = np.deg2rad(yaw0_deg) + np.concatenate(
        ([0.0], np.cumsum(0.5 * (yaw_rate[1:] + yaw_rate[:-1]) * dt)))
    return _assemble(t, dt, spd, yaw, climb, yaw_rate, lat0_deg, lon0_deg, h0)
