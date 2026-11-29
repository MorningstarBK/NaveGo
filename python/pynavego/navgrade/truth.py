"""Truth simulation: exact IMU increments for a ship + turntable on the WGS-84 Earth.

For every IMU interval [t_k, t_k+1] the ideal sensor outputs are the integrals
    dtheta = int w_is^s dt,     dv = int f^s dt          (at the IMU centre)
evaluated with 3-point Gauss-Legendre quadrature of the closed-form signals
    w_is^s = C_sb (w_nb^b + C_bn w_in^n) + w_bs^s
    f^n    = dv^n/dt - g_true(lat, lon, h) + (2 w_ie^n + w_en^n) x v^n,   f^s = C_sn f^n
where g_true = WGS-84 normal gravity + gravity disturbance (DOV, anomaly).
The truth position is the integral of the analytic velocity with the same quadrature.
For the accelerometer size effect the generator also returns dw = w(t_k+1) - w(t_k) and
W = int w w^T dt, from which the lever-arm term of an accelerometer at r_i follows exactly:
    int (dw/dt x r + w x (w x r)) dt = dw x r + W r - tr(W) r.
"""
from dataclasses import dataclass

import numpy as np

from .earth import earth_rate, normal_gravity, radii, transport_rate
from .rotation import RotationScheme

GL_C = np.array([0.5 - np.sqrt(15) / 10, 0.5, 0.5 + np.sqrt(15) / 10])
GL_W = np.array([5.0, 8.0, 5.0]) / 18.0


def euler2dcm_batch(e):
    r, p, y = e[..., 0], e[..., 1], e[..., 2]
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.stack((
        np.stack((cp * cy, -cr * sy + sr * sp * cy, sr * sy + cr * sp * cy), -1),
        np.stack((cp * sy, cr * cy + sr * sp * sy, -sr * cy + cr * sp * sy), -1),
        np.stack((-sp, sr * cp, cr * cp), -1)), -2)


def euler_rates_to_body(e, ed):
    """w_nb^b from ZYX Euler angles and their rates."""
    r, p = e[..., 0], e[..., 1]
    dr, dp, dy = ed[..., 0], ed[..., 1], ed[..., 2]
    return np.stack((dr - dy * np.sin(p),
                     dp * np.cos(r) + dy * np.sin(r) * np.cos(p),
                     -dp * np.sin(r) + dy * np.cos(r) * np.cos(p)), -1)


@dataclass
class TruthChunk:
    t: np.ndarray        # (n+1,) grid times
    dtheta: np.ndarray   # (n,3) ideal gyro increments (rad)
    dv: np.ndarray       # (n,3) ideal accelerometer increments at IMU centre (m/s)
    dw: np.ndarray       # (n,3) w(t_k+1) - w(t_k)
    W: np.ndarray        # (n,3,3) int w w^T dt
    lat: np.ndarray      # (n+1,)
    lon: np.ndarray
    h: np.ndarray
    vel: np.ndarray      # (n+1,3)
    C_nb: np.ndarray     # (n+1,3,3) vehicle attitude
    C_ns: np.ndarray     # (n+1,3,3) IMU attitude
    theta: np.ndarray    # (n+1,2) turntable angles (z, x)


class TruthSimulator:
    def __init__(self, traj, scheme=None, gravity=None, fs=100.0):
        self.traj = traj
        self.scheme = scheme or RotationScheme("none")
        self.gravity = gravity
        self.fs = fs
        self.dt = 1.0 / fs
        self.lat, self.lon = traj.lat0, traj.lon0
        self.h = traj.h0 + float(np.sum([a * np.sin(ph) for a, _, ph in traj.heave_waves])) \
            * traj.moored_wave_scale
        self.k = 0

    def _disturbance(self, t, lat, lon):
        """Gravity disturbance on a 1 s grid, linearly interpolated (field scale >> 6 m/s * 1 s)."""
        fields = getattr(self.gravity, "fields", [])
        if not fields:
            return 0.0
        tg = self._tg
        d = sum(f.ned(self._latg, self._long) for f in fields)
        tt = t.ravel()
        out = np.column_stack([np.interp(tt, tg, d[:, c]) for c in range(3)])
        return out.reshape(t.shape + (3,))

    def _signals(self, t, lat, lon, h):
        kin = self.traj.kinematics(t)
        Cnb = euler2dcm_batch(kin.euler)
        w_nb = euler_rates_to_body(kin.euler, kin.euler_dot)
        wie = earth_rate(lat)
        wen = transport_rate(lat, h, kin.vel)
        w_ib = w_nb + np.einsum("...ji,...j->...i", Cnb, wie + wen)
        thz, thx, dthz, dthx = self.scheme.angles(t)
        Cbs = self.scheme.C_bs(thz, thx)
        w_is = np.einsum("...ji,...j->...i", Cbs, w_ib) + self.scheme.w_bs(thz, thx, dthz, dthx)
        Cns = Cnb @ Cbs
        g = normal_gravity(lat, h) + self._disturbance(t, lat, lon)
        fn = kin.acc - g + np.cross(2.0 * wie + wen, kin.vel)
        fs = np.einsum("...ji,...j->...i", Cns, fn)
        return dict(kin=kin, Cnb=Cnb, Cns=Cns, w=w_is, f=fs, th=np.stack((thz, thx), -1))

    def chunk(self, n):
        """Next n IMU intervals."""
        dt = self.dt
        t = (self.k + np.arange(n + 1)) * dt
        tn = t[:-1, None] + GL_C[None, :] * dt                       # (n,3)
        vel_n = self.traj.kinematics(tn).vel                          # (n,3,3)
        # Height: independent of lat/lon.
        dh = -dt * np.einsum("m,km->k", GL_W, vel_n[..., 2])
        h = self.h + np.concatenate(([0.0], np.cumsum(dh)))
        hn = h[:-1, None] + GL_C * (h[1:] - h[:-1])[:, None]
        # Latitude: fixed-point iteration on the radius of curvature.
        lat = np.full(n + 1, self.lat)
        for _ in range(3):
            latn = lat[:-1, None] + GL_C * (lat[1:] - lat[:-1])[:, None]
            RM, _ = radii(latn)
            dl = dt * np.einsum("m,km->k", GL_W, vel_n[..., 0] / (RM + hn))
            lat = self.lat + np.concatenate(([0.0], np.cumsum(dl)))
        latn = lat[:-1, None] + GL_C * (lat[1:] - lat[:-1])[:, None]
        _, RN = radii(latn)
        dlon = dt * np.einsum("m,km->k", GL_W, vel_n[..., 1] / ((RN + hn) * np.cos(latn)))
        lon = self.lon + np.concatenate(([0.0], np.cumsum(dlon)))
        lonn = lon[:-1, None] + GL_C * (lon[1:] - lon[:-1])[:, None]

        step = int(round(self.fs))
        sel = np.unique(np.r_[np.arange(0, n + 1, step), n])
        self._tg, self._latg, self._long = t[sel], lat[sel], lon[sel]
        sn = self._signals(tn, latn, lonn, hn)
        sg = self._signals(t, lat, lon, h)
        w = sn["w"]
        dtheta = dt * np.einsum("m,kmi->ki", GL_W, w)
        dv = dt * np.einsum("m,kmi->ki", GL_W, sn["f"])
        W = dt * np.einsum("m,kmi,kmj->kij", GL_W, w, w)
        dw = sg["w"][1:] - sg["w"][:-1]

        self.k += n
        self.lat, self.lon, self.h = lat[-1], lon[-1], h[-1]
        return TruthChunk(t, dtheta, dv, dw, W, lat, lon, h, sg["kin"].vel, sg["Cnb"], sg["Cns"],
                          sg["th"])
