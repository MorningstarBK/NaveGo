"""Stationary initial alignment of a rotating (rotation-modulated) IMU at a known position.

Problem: the vehicle stands still at a well-known position (lat, h), the IMU turns on a
single-axis turntable about vehicle axis e (X, Y or Z, see sim/rotation.py) and an encoder
measures the table angle theta.  Unknowns: vehicle attitude C_nb and the constant sensor-frame
biases b_g, b_a (optionally the magnetometer hard-iron bias b_m).

Measurement model (sensor frame s, C_bs = R(theta); identical to the discretisation used by
ins.ins_step / sim.imu.true_imu_from_trajectory):
    gyro   w_s,k = R_k^T C_bn w_ie^n + (dtheta_k/dt) e + b_g + n_g
    accel  f_s,k = M_k^-1 C_bn (-g^n)                 + b_a + n_a,   M_k = (R_k + R_k+1)/2
    mag    m_s,j = R_j^T C_bn m^n                     + b_m + n_m
Rotating the measurements to the vehicle frame (y = R w, M f, R m) turns every sensor bias into
a *modulated* term R_k b, while the Earth-rate / gravity / field terms stay constant: the bias
components perpendicular to e are separated from the attitude information by the rotation.
The components along e are not modulated; they are resolved by
  * accel: the known gravity magnitude |g(lat, h)|  (needs the known position),
  * gyro : the known Earth-rate component along e for the estimated attitude, with the
           turntable rate removed by the encoder total angle (theta_end - theta_0) / T.
For e = vehicle Z (vertical) both are well conditioned, so all 6 biases and the full attitude
are observable; for e horizontal the gyro bias along e trades off against cos(yaw) (heading
ambiguity) unless a magnetometer is used.

The estimator is the MAP solution (Gauss-Newton on the full non-linear model, all samples,
white-noise weights from ARW/VRW, Gaussian bias priors from the sensor spec, multi-start in yaw
so no coarse-heading assumption is needed).  For constant biases and white noise it attains the
Cramer-Rao bound; the returned covariance (inverse Fisher information) is that bound and can be
used as the EKF P0.  `fine_align_ekf` optionally refines the result with the 19-state EKF
(ZUPT + known-position pseudo-measurements), which also models the Gauss-Markov bias drift.
"""
from dataclasses import dataclass

import numpy as np

from .attitude import dcm2euler, euler2dcm, rotvec2dcm, skew
from .earth import earth_rate, gravity
from .ins import NavState

_E = {"x": np.array([1.0, 0.0, 0.0]), "y": np.array([0.0, 1.0, 0.0]), "z": np.array([0.0, 0.0, 1.0])}


def rot_stack(axis, theta):
    """(n,3,3) rotation matrices about vehicle axis 'x'/'y'/'z' (identity if axis is None)."""
    theta = np.atleast_1d(np.asarray(theta, float))
    if axis is None:
        return np.broadcast_to(np.eye(3), (len(theta), 3, 3)).copy()
    K = skew(_E[axis.lower()])
    s, c = np.sin(theta)[:, None, None], np.cos(theta)[:, None, None]
    return np.eye(3) + s * K + (1.0 - c) * (K @ K)


@dataclass
class AlignResult:
    C_nb: np.ndarray        # vehicle body -> NED
    euler: np.ndarray       # vehicle roll, pitch, yaw (rad)
    gb: np.ndarray          # gyro bias, sensor frame (rad/s)
    ab: np.ndarray          # accel bias, sensor frame (m/s^2)
    bm: np.ndarray          # mag bias, sensor frame (uT) or None
    P: np.ndarray           # covariance of [phi (NED, 3), gb (3), ab (3), (bm (3))]
    cost: float
    t0: float
    t1: float
    axis: str

    @property
    def sigma(self):
        """1-sigma of roll, pitch, yaw (rad) - attitude error expressed in NED (tilt N/E, heading D)."""
        return np.sqrt(np.diag(self.P)[0:3])

    def nav_state(self, lat, lon, h, theta_enc):
        """Sensor-frame NavState for the EKF at the time where the encoder reads theta_enc."""
        R = rot_stack(self.axis, [theta_enc])[0]
        return NavState(lat, lon, h, np.zeros(3), self.C_nb @ R)

    def fusion_P0(self, err, nx=19, vel_std=0.02, pos_std=0.1, baro_bias0=5.0, mag_bias0=1.0,
                  inflate_dyn=True):
        """P0 for fusion.run_fusion: alignment covariance (with attitude/bias cross terms).

        The batch estimate is the window-average bias; the Gauss-Markov part at the end of the
        window differs from it, so its variance is added to the bias diagonals (inflate_dyn).
        """
        P = np.zeros((nx, nx))
        idx = np.r_[0:3, 9:12, 12:15]
        P[np.ix_(idx, idx)] = self.P[:9, :9]
        P[3:6, 3:6] = np.eye(3) * vel_std**2
        P[6:9, 6:9] = np.eye(3) * pos_std**2
        if inflate_dyn:
            P[9:12, 9:12] += np.eye(3) * err["gb_dyn"]**2
            P[12:15, 12:15] += np.eye(3) * err["ab_dyn"]**2
        P[15, 15] = baro_bias0**2
        if self.bm is not None and self.P.shape[0] >= 12:
            P[16:19, 16:19] = self.P[9:12, 9:12]
        else:
            P[16:19, 16:19] = np.eye(3) * mag_bias0**2
        return P


def coarse_level(fb_body_mean):
    """Roll/pitch from the mean specific force in the vehicle frame (static: f_b = C_bn [0,0,-g])."""
    f = fb_body_mean
    return np.arctan2(-f[1], -f[2]), np.arctan2(f[0], np.hypot(f[1], f[2]))


def align_static(imu, lat, h, theta=None, axis=None, t_window=None, err=None, mag=None,
                 mag_bias_std=1.0, enc_noise_std_deg=0.002, yaw_starts=8, max_iter=30,
                 prior_scale=1.0):
    """MAP stationary alignment (attitude + sensor biases) for a fixed or rotating IMU.

    imu:      sim.ImuData (sensor frame).  theta: encoder angle at imu.t (rad) for a rotating IMU.
    axis:     'x' | 'y' | 'z' turntable axis in the vehicle frame, or None for a fixed IMU.
    lat, h:   known position (rad, m) -> Earth rate and gravity in NED.
    t_window: (t0, t1) alignment window, default all samples.
    err:      SI error dict (arw, vrw, gb_sta, gb_dyn, ab_sta, ab_dyn); default imu.err.
    mag:      optional SensorData (data['m'], params['m_n'], params['noise_std']) on the sensor.
    """
    err = err or imu.err
    t = imu.t
    dt = t[1] - t[0]
    if t_window is None:
        k0, k1 = 0, len(t) - 1
    else:
        k0 = int(np.searchsorted(t, t_window[0] - 1e-9))
        k1 = min(int(np.searchsorted(t, t_window[1] - 1e-9)), len(t) - 1)
    ks = np.arange(k0, k1)
    n = len(ks)
    if theta is None:
        theta = np.zeros(len(t))
        axis = None

    sg = err["arw"] / np.sqrt(dt)            # per-sample white-noise std
    sa = err["vrw"] / np.sqrt(dt)
    R = rot_stack(axis, theta[ks])
    M = 0.5 * (R + rot_stack(axis, theta[ks + 1]))
    yg = np.einsum("kij,kj->ki", R, imu.wb[ks])
    ya = np.einsum("kij,kj->ki", M, imu.fb[ks])

    w_n = earth_rate(lat)
    f_n = -gravity(lat, h)
    if axis is not None:
        e = _E[axis.lower()]
        Q = np.linalg.svd(np.eye(3) - np.outer(e, e))[0][:, :2]      # basis of the plane _|_ e
        # Axis channel: only its mean is usable (table rate removed with the encoder total angle).
        T = n * dt
        z_ax = np.mean(imu.wb[ks] @ e) - (theta[k1] - theta[k0]) / T
        s_ax = np.sqrt(sg**2 / n + 2.0 * np.deg2rad(enc_noise_std_deg)**2 / T**2)
    else:
        e, Q = None, np.eye(3)
    QR = np.einsum("ia,kij->kaj", Q, R)          # Q^T R_k  (n, q, 3)
    ygq = yg @ Q                                 # (n, q)

    use_mag = mag is not None
    if use_mag:
        jm = np.searchsorted(t, mag.t - 1e-9)
        sel = (jm >= k0) & (jm <= k1)
        jm = jm[sel]
        Rm = rot_stack(axis, theta[jm])
        ym = np.einsum("kij,kj->ki", Rm, mag.data["m"][sel])
        m_n = mag.params["m_n"]
        sm = mag.params["noise_std"]
    nb = 12 if use_mag else 9

    sbg = prior_scale * np.sqrt(err["gb_sta"]**2 + err["gb_dyn"]**2)
    sba = prior_scale * np.sqrt(err["ab_sta"]**2 + err["ab_dyn"]**2)
    prior_s = np.r_[np.full(3, sbg), np.full(3, sba), np.full(3, mag_bias_std)][:nb - 3]

    def residuals(C_nb, b):
        C_bn = C_nb.T
        bg, ba = b[0:3], b[3:6]
        blocks_r, blocks_J = [], []
        # gyro, perpendicular channels
        r = (ygq - (C_bn @ w_n) @ Q - QR @ bg) / sg
        J = np.zeros((n, Q.shape[1], nb))
        J[:, :, 0:3] = -(Q.T @ C_bn @ skew(w_n)) / sg
        J[:, :, 3:6] = -QR / sg
        blocks_r.append(r.ravel()); blocks_J.append(J.reshape(-1, nb))
        if e is not None:
            r = np.array([(z_ax - e @ C_bn @ w_n - e @ bg) / s_ax])
            J = np.zeros((1, nb))
            J[0, 0:3] = -(e @ C_bn @ skew(w_n)) / s_ax
            J[0, 3:6] = -e / s_ax
            blocks_r.append(r); blocks_J.append(J)
        # accelerometer
        r = (ya - C_bn @ f_n - M @ ba) / sa
        J = np.zeros((n, 3, nb))
        J[:, :, 0:3] = -(C_bn @ skew(f_n)) / sa
        J[:, :, 6:9] = -M / sa
        blocks_r.append(r.ravel()); blocks_J.append(J.reshape(-1, nb))
        if use_mag:
            bm = b[6:9]
            r = (ym - C_bn @ m_n - Rm @ bm) / sm
            J = np.zeros((len(jm), 3, nb))
            J[:, :, 0:3] = -(C_bn @ skew(m_n)) / sm
            J[:, :, 9:12] = -Rm / sm
            blocks_r.append(r.ravel()); blocks_J.append(J.reshape(-1, nb))
        # bias priors
        blocks_r.append(b / prior_s)
        J = np.zeros((nb - 3, nb)); J[:, 3:] = np.diag(1.0 / prior_s)
        blocks_J.append(J)
        return np.concatenate(blocks_r), np.vstack(blocks_J)

    roll0, pitch0 = coarse_level(ya.mean(axis=0))
    best = None
    for yaw0 in np.linspace(-np.pi, np.pi, yaw_starts, endpoint=False):
        C = euler2dcm(roll0, pitch0, yaw0)
        b = np.zeros(nb - 3)
        for _ in range(max_iter):
            r, J = residuals(C, b)
            H = J.T @ J
            dx = -np.linalg.solve(H, J.T @ r)
            step = dx[0:3]
            if np.linalg.norm(step) > 0.5:                       # trust region on the rotation
                dx *= 0.5 / np.linalg.norm(step)
            C = rotvec2dcm(dx[0:3]) @ C
            b = b + dx[3:]
            if np.linalg.norm(dx[0:3]) < 1e-10:
                break
        r, J = residuals(C, b)
        cost = float(r @ r)
        if best is None or cost < best[0] - 1e-6:
            best = (cost, C, b, J)
    cost, C, b, J = best
    P = np.linalg.inv(J.T @ J)
    return AlignResult(C, dcm2euler(C), b[0:3], b[3:6], b[6:9] if use_mag else None, P, cost,
                       t[k0], t[k1], axis)


def zupt_pseudo_gnss(t, lat, lon, h, freq=10.0, pos_std=0.1, vel_std=0.01):
    """Zero-velocity + known-position pseudo-measurements in the GNSS SensorData format."""
    from .sim.baro import SensorData
    step = int(round(1.0 / ((t[1] - t[0]) * freq)))
    tt = t[::step]
    n = len(tt)
    return SensorData(tt, {"lat": np.full(n, lat), "lon": np.full(n, lon), "h": np.full(n, h),
                           "vel": np.zeros((n, 3))},
                      dict(freq=freq, stdm=(pos_std,) * 3, stdv=(vel_std,) * 3))


def fine_align_ekf(imu, res, lat, lon, h, theta0, t_end=None, att_std=None, **kw):
    """Forward 19-state EKF over the static window, started at the batch solution.

    att_std: 1-sigma (rad, 3) for the initial attitude; default 3x the batch sigma (the batch
    covariance comes from the same data, so it is loosened to avoid counting it twice).
    Returns the FusionResult; its last sample is the aligned state (Gauss-Markov aware).
    """
    from .fusion import run_fusion
    sl = slice(None) if t_end is None else imu.t <= t_end + 1e-9
    from .sim.imu import ImuData
    sub = ImuData(imu.t[sl], imu.wb[sl], imu.fb[sl], imu.err)
    e = imu.err
    P0 = np.zeros((19, 19))
    s_att = 3.0 * res.sigma if att_std is None else np.asarray(att_std)
    P0[0:3, 0:3] = np.diag(np.maximum(s_att, np.deg2rad(0.05))**2)
    P0[3:6, 3:6] = np.eye(3) * 0.02**2
    P0[6:9, 6:9] = np.eye(3) * 0.1**2
    P0[9:12, 9:12] = np.eye(3) * (e["gb_sta"]**2 + e["gb_dyn"]**2)
    P0[12:15, 12:15] = np.eye(3) * (e["ab_sta"]**2 + e["ab_dyn"]**2)
    P0[15, 15] = 25.0
    P0[16:19, 16:19] = np.eye(3)
    zupt = zupt_pseudo_gnss(sub.t, lat, lon, h, **kw)
    init = res.nav_state(lat, lon, h, theta0)
    return run_fusion(sub, init, gnss=zupt, P0=P0, bias0=(res.gb, res.ab))
