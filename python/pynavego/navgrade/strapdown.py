"""High-order strapdown mechanization (local-level NED, sensor frame s).

Two-speed structure (Savage 1998; Groves 2013 ch. 5.5):
 * high rate (IMU, e.g. 100 Hz): sensor-error and size-effect compensation, then exact
   sequential accumulation of the body-frame rotation and velocity increment over the
   navigation interval:
       phi_j  = dtheta_j + 1/12 dtheta_{j-1} x dtheta_j               (coning)
       dv'_j  = dv_j + 1/2 dtheta_j x dv_j + 1/12 dtheta_j x (dtheta_j x dv_j)
       dV    += C_acc dv'_j ;  C_acc <- C_acc exp([phi_j x])
   (the dv' expression is the inverse of int_0^1 exp(-s [theta x]) ds, i.e. exact
   rotation compensation for a constant rate inside the sample.)
 * navigation rate (e.g. 10 Hz): Earth/transport-rate frame rotation, gravity, Coriolis
   and position, with a two-pass predictor-corrector for the mid-interval quantities.
"""
import math

import numpy as np

from .earth import A, E2, F, G_EQ, K_SOM, M_RATIO, OMEGA_IE


def rotvec2dcm_batch(r):
    a = np.linalg.norm(r, axis=-1)[..., None, None]
    x, y, z = r[..., 0], r[..., 1], r[..., 2]
    zero = np.zeros_like(x)
    S = np.stack((np.stack((zero, -z, y), -1), np.stack((z, zero, -x), -1),
                  np.stack((-y, x, zero), -1)), -2)
    a2 = a * a
    small = a2 < 1e-12
    sa = np.where(small, 1.0 - a2 / 6.0, np.sin(a) / np.where(small, 1.0, a))
    ca = np.where(small, 0.5 - a2 / 24.0, (1.0 - np.cos(a)) / np.where(small, 1.0, a2))
    return np.eye(3) + sa * S + ca * (S @ S)


def rotvec2dcm(r):
    x, y, z = r
    a2 = x * x + y * y + z * z
    if a2 < 1e-12:
        s, c = 1.0 - a2 / 6.0, 0.5 - a2 / 24.0
    else:
        a = math.sqrt(a2)
        s, c = math.sin(a) / a, (1.0 - math.cos(a)) / a2
    xx, yy, zz, xy, xz, yz = x * x, y * y, z * z, x * y, x * z, y * z
    return np.array([[1 - c * (yy + zz), -s * z + c * xy, s * y + c * xz],
                     [s * z + c * xy, 1 - c * (xx + zz), -s * x + c * yz],
                     [-s * y + c * xz, s * x + c * yz, 1 - c * (xx + yy)]])


def orthonormalize(C):
    return 1.5 * C - 0.5 * C @ C.T @ C


class Strapdown:
    """Navigation solution for the IMU (s) frame; integrates compensated increments."""

    def __init__(self, lat, lon, h, vel, C_ns, fs=100.0, sub=10, gravity_extra=None):
        self.lat, self.lon, self.h = float(lat), float(lon), float(h)
        self.vel = np.array(vel, float)
        self.C = np.array(C_ns, float)
        self.fs, self.sub = fs, sub
        self.T = sub / fs
        self.prev_dth = np.zeros(3)
        self.prev_w = None
        self.gravity_extra = gravity_extra   # callable(lat, lon) -> NED disturbance (map)
        self.r_lever = None                  # (3,3) columns = accel lever arms (size effect)

    # ---------------- high-rate part ----------------
    def size_effect(self, dth, dv):
        """Remove the accelerometer size effect using the gyro rates (array over samples)."""
        if self.r_lever is None:
            return dv
        dt = 1.0 / self.fs
        w = dth / dt
        prev = w[0] if self.prev_w is None else self.prev_w
        dw = np.diff(np.vstack((prev[None], w)), axis=0)
        self.prev_w = w[-1].copy()
        out = dv.copy()
        w2 = np.sum(w * w, axis=1)
        for i in range(3):
            r = self.r_lever[:, i]
            corr = np.cross(dw, r) + (w * (w @ r)[:, None] - w2[:, None] * r) * dt
            out[:, i] -= corr[:, i]
        return out

    def body_increments(self, dth, dv):
        """(m*sub,3) samples -> per nav interval rotation C_{s(k)}^{s(k+1)} (m,3,3) and dV^{s(k)} (m,3).

        The ordered product of the sub-rotations is computed exactly with a parallel
        (Hillis-Steele) prefix scan instead of a sequential loop.
        """
        n = len(dth)
        m, sub = n // self.sub, self.sub
        prev = np.vstack((self.prev_dth[None], dth[:-1]))
        self.prev_dth = dth[-1].copy()
        phi = dth + np.cross(prev, dth) / 12.0
        ax = np.cross(dth, dv)
        dvp = (dv + 0.5 * ax + np.cross(dth, ax) / 12.0).reshape(m, sub, 3)
        P = rotvec2dcm_batch(phi).reshape(m, sub, 3, 3)
        d = 1
        while d < sub:
            Pn = P.copy()
            Pn[:, d:] = P[:, :-d] @ P[:, d:]
            P = Pn
            d *= 2
        dV = dvp[:, 0] + np.einsum("kjab,kjb->ka", P[:, :-1], dvp[:, 1:])
        return P[:, -1], dV

    # ---------------- navigation-rate part ----------------
    def gravity(self, lat, h):
        """Normal gravity (+ optional map disturbance) as (gN, gE, gD)."""
        s2 = math.sin(lat) ** 2
        g0 = G_EQ * (1.0 + K_SOM * s2) / math.sqrt(1.0 - E2 * s2)
        gD = g0 * (1.0 - 2.0 / A * (1.0 + F + M_RATIO - 2.0 * F * s2) * h + 3.0 * h * h / A**2)
        gN = -8.08e-9 * h * math.sin(2.0 * lat)
        if self.gravity_extra is not None:
            d = self._map_value(lat)
            return gN + d[0], d[1], gD + d[2]
        return gN, 0.0, gD

    def _map_value(self, lat):
        # The disturbance varies over tens of km: re-query the map every ~20 m of travel.
        key = getattr(self, "_map_pos", None)
        if key is None or abs(lat - key[0]) + abs(self.lon - key[1]) * math.cos(lat) > 3e-6:
            self._map_pos = (lat, self.lon)
            self._map_val = self.gravity_extra(np.array(lat), np.array(self.lon))
        return self._map_val

    def nav_step(self, Cb, dVb):
        """Advance one navigation interval; returns the mean specific force in NED."""
        T = self.T
        lat0, h0, C0 = self.lat, self.h, self.C
        v0n, v0e, v0d = self.vel
        fs = C0 @ dVb
        latm, hm, vn, ve, vd = lat0, h0, v0n, v0e, v0d
        for _ in range(2):
            sl, cl = math.sin(latm), math.cos(latm)
            den = 1.0 - E2 * sl * sl
            RN = A / math.sqrt(den)
            RM = RN * (1.0 - E2) / den
            wie_n, wie_d = OMEGA_IE * cl, -OMEGA_IE * sl
            wen_n, wen_e, wen_d = ve / (RN + hm), -vn / (RM + hm), -ve * sl / cl / (RN + hm)
            zeta = ((wie_n + wen_n) * T, wen_e * T, (wie_d + wen_d) * T)
            # dv_sf = (I - 1/2 [zeta x]) C dV  (second order in zeta ~ 1e-9 is negligible)
            zx, zy, zz = zeta
            dsn = fs[0] - 0.5 * (zy * fs[2] - zz * fs[1])
            dse = fs[1] - 0.5 * (zz * fs[0] - zx * fs[2])
            dsd = fs[2] - 0.5 * (zx * fs[1] - zy * fs[0])
            gN, gE, gD = self.gravity(latm, hm)
            an, ae, ad = 2.0 * wie_n + wen_n, wen_e, 2.0 * wie_d + wen_d
            v1n = v0n + dsn + (gN - (ae * vd - ad * ve)) * T
            v1e = v0e + dse + (gE - (ad * vn - an * vd)) * T
            v1d = v0d + dsd + (gD - (an * ve - ae * vn)) * T
            vn, ve, vd = 0.5 * (v0n + v1n), 0.5 * (v0e + v1e), 0.5 * (v0d + v1d)
            lat1 = lat0 + vn / (RM + hm) * T
            h1 = h0 - vd * T
            latm, hm = 0.5 * (lat0 + lat1), 0.5 * (h0 + h1)
        self.lon += ve / ((RN + hm) * math.cos(latm)) * T
        self.C = rotvec2dcm((-zx, -zy, -zz)) @ C0 @ Cb
        self.lat, self.h = lat1, h1
        self.vel = np.array((v1n, v1e, v1d))
        return np.array((dsn, dse, dsd)) / T
