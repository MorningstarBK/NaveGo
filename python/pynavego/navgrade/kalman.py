"""Error-state Kalman filter for the navigation-grade (rotation-modulated) INS.

Error state x (28), all residuals defined as  true - estimated  for sensor errors and
estimated - true  for navigation errors:
   0:3   phi     attitude error, NED  (C_est = (I - [phi x]) C_true)
   3:6   dv      NED velocity error
   6:9   dp      (dlat, dlon, dh)   rad, rad, m
   9:12  bg      gyro bias                (sensor frame s)
  12:15  ba      accelerometer bias
  15:18  sg      gyro scale factor (diagonal)
  18:24  mg      gyro non-orthogonality (mxy, mxz, myx, myz, mzx, mzy)
  24:27  sa      accelerometer scale factor
  27     bh      height-reference bias
  28:31  dg      gravity disturbance not modelled by the INS (NED), Gauss-Markov
Continuous model (psi-angle, Groves 2013 eq. 14.64 extended with calibration states):
  phi'  = -[w_in x] phi + dw_in(dv, dp) - C (bg + G(w) [sg; mg])
  dv'   = [f^n x] phi + C (ba + diag(f^s) sa) + dg(dh) - x_dg - [(2 w_ie + w_en) x] dv
          + [v x] (2 dw_ie + dw_en)
  dp'   = curvilinear position kinematics,  dh' = -dvD
The sensor-frame terms (C, C G(w), C diag(f)) vary quickly on a rotating IMU, so the
caller passes their averages over the propagation interval.
"""
import numpy as np

from .earth import OMEGA_IE, normal_gravity, radii

NX = 31
I_ATT, I_VEL, I_POS, I_BG, I_BA, I_SG, I_MG, I_SA, I_BH = (
    slice(0, 3), slice(3, 6), slice(6, 9), slice(9, 12), slice(12, 15), slice(15, 18),
    slice(18, 24), slice(24, 27), 27)
I_DG = slice(28, 31)


def skew(v):
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def gyro_G(w):
    """3x9 sensitivity of the gyro error to [sg (3); mg (6)]."""
    wx, wy, wz = w
    return np.array([[wx, 0, 0, wy, wz, 0, 0, 0, 0],
                     [0, wy, 0, 0, 0, wx, wz, 0, 0],
                     [0, 0, wz, 0, 0, 0, 0, wx, wy]], float)


def error_dynamics(lat, h, vel, f_n, C_avg, CG_avg, CF_avg, tau_h, tau_g):
    RM, RN = radii(lat)
    rm, rn = RM + h, RN + h
    sL, cL, tL = np.sin(lat), np.cos(lat), np.tan(lat)
    vN, vE, _ = vel
    wie = OMEGA_IE * np.array([cL, 0.0, -sL])
    wen = np.array([vE / rn, -vN / rm, -vE * tL / rn])
    dwie_dL = OMEGA_IE * np.array([-sL, 0.0, -cL])
    dwen_dv = np.array([[0.0, 1.0 / rn, 0.0], [-1.0 / rm, 0.0, 0.0], [0.0, -tL / rn, 0.0]])
    dwen_dL = np.array([0.0, 0.0, -vE / (rn * cL * cL)])
    dwen_dh = np.array([-vE / rn**2, vN / rm**2, vE * tL / rn**2])

    F = np.zeros((NX, NX))
    F[0:3, 0:3] = -skew(wie + wen)
    F[0:3, 3:6] = dwen_dv
    F[0:3, 6] = dwie_dL + dwen_dL
    F[0:3, 8] = dwen_dh
    F[0:3, 9:12] = -C_avg
    F[0:3, 15:24] = -CG_avg
    V = skew(vel)
    F[3:6, 0:3] = skew(f_n)
    F[3:6, 3:6] = -skew(2.0 * wie + wen) + V @ dwen_dv
    F[3:6, 6] = V @ (2.0 * dwie_dL + dwen_dL)
    F[3:6, 8] = V @ dwen_dh
    g = normal_gravity(lat, h)[2]
    F[5, 8] += -2.0 * g / np.sqrt(RM * RN)
    F[3:6, 12:15] = C_avg
    F[3:6, 24:27] = CF_avg
    F[6, 3] = 1.0 / rm
    F[6, 8] = -vN / rm**2
    F[7, 4] = 1.0 / (rn * cL)
    F[7, 6] = vE * tL / (rn * cL)
    F[7, 8] = -vE / (rn**2 * cL)
    F[8, 5] = -1.0
    F[27, 27] = -1.0 / tau_h
    F[3:6, 28:31] = -np.eye(3)
    F[28:31, 28:31] = -np.eye(3) / tau_g
    return F


class ErrorStateKF:
    def __init__(self, P0, Qc):
        self.P = np.array(P0, float)
        self.Qc = np.array(Qc, float)

    def propagate(self, F, dt):
        Fd = F * dt
        Phi = np.eye(NX) + Fd + 0.5 * Fd @ Fd
        Qd = 0.5 * (Phi @ self.Qc @ Phi.T + self.Qc) * dt
        self.P = Phi @ self.P @ Phi.T + Qd
        self.P = 0.5 * (self.P + self.P.T)

    def update(self, H, z, R):
        P = self.P
        S = H @ P @ H.T + R
        K = np.linalg.solve(S, H @ P).T
        x = K @ z
        IKH = np.eye(NX) - K @ H
        self.P = IKH @ P @ IKH.T + K @ R @ K.T
        return x
