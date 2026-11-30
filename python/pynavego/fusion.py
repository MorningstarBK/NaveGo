"""Loosely-coupled error-state EKF: INS aided by barometric altitude and/or GNSS.

Mirrors the structure of NaveGo ins-gnss/ins_gnss.m (closed-loop error-state filter run
at IMU rate, corrections fed back to the INS), extended with a barometer bias state.

Error state (19):
    0:3   phi   attitude error in NED  (C_est = (I - [phi x]) C_true)
    3:6   dv    velocity error NED     (est - true)
    6:9   dp    position error NED (m) (est - true)
    9:12  dgb   residual gyro bias     (true - estimated)
    12:15 dab   residual accel bias
    15    dbb   residual baro bias
    16:19 dbm   residual magnetometer (hard-iron) bias, sensor frame
    19    dbr   residual radar-altimeter offset (range bias + DEM bias, or terrain height
                when no DEM is used)
Radar-altimeter aiding (leading-edge FMCW altimeter, see sim/radalt.py): the measurement is
predicted by ray-casting the onboard DEM from the INS position/attitude to the closest
terrain point inside the beam, r_hat = |p_c - p|; z = r_hat - (r_meas - br_hat) = -u . dp - dbr
with u the unit vector to that point (envelope theorem).  Over sloped terrain u has a
horizontal component, so the altimeter also observes horizontal position (SITAN-style TRN).
Without a DEM, a flat ground plane is used and dbr absorbs the terrain height.
Magnetometer aiding uses the full field vector: z = C_ns^T m_n + bm_hat - m_meas
= -C^T [m_n x] phi - dbm  (bounds heading/tilt error about axes not parallel to m_n).
Without aiding the vertical channel diverges (dvD_dot = 2g/R dpD); the barometer bounds it.
"""
from dataclasses import dataclass

import numpy as np

from .attitude import dcm2euler, orthonormalize, skew
from .earth import A, earth_rate, gravity_magnitude, radius, transport_rate
from .ins import NavState, ins_step

NX = 20


@dataclass
class FilterConfig:
    # Initial 1-sigma uncertainties.
    att0: tuple = (np.deg2rad(0.5), np.deg2rad(0.5), np.deg2rad(2.0))
    vel0: float = 0.2
    pos0: tuple = (3.0, 3.0, 5.0)
    baro_bias0: float = 5.0
    mag_bias0: float = 1.0        # uT, residual hard-iron bias after calibration
    mag_bias_rw: float = 1e-3     # uT/sqrt(s)
    mag_noise_std: float = None   # uT; None -> sensor params
    # Baro bias model (Gauss-Markov) and measurement noise; None -> taken from sensor params.
    baro_drift_std: float = None
    baro_drift_corr: float = None
    baro_noise_std: float = None
    eps: float = 1e-4             # time-matching tolerance (s), cf. gnss.eps in NaveGo
    # Radar altimeter
    radalt_noise_std: float = 1.0     # m (speckle + leading-edge / DEM-model error)
    radalt_bias0: float = 5.0         # m initial uncertainty of the offset state
    radalt_bias_std: float = 3.0      # m, Gauss-Markov steady-state std of the offset
    radalt_bias_corr: float = 600.0   # s
    radalt_beam_deg: float = 25.8     # detection cone half-angle used for the prediction
    radalt_gate: float = 3.0          # innovation gate (sigma); larger innovations rejected
    radalt_ground_h: float = 0.0      # flat-ground height when no DEM is given
    deep_gate_sigma: float = 4.0      # deep integration: radar gate = +- k sqrt(H P H' + R)
    deep_gate_min: float = 3.0        # m, lower bound of that gate


@dataclass
class FusionResult:
    t: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    h: np.ndarray
    vel: np.ndarray
    euler: np.ndarray
    gb: np.ndarray
    ab: np.ndarray
    baro_bias: np.ndarray
    mag_bias: np.ndarray
    P_diag: np.ndarray
    radalt_bias: np.ndarray = None
    radalt_used: np.ndarray = None    # times of accepted radar-altimeter updates


def _F_matrix(s, f_n, tau_g, tau_a, tau_b, tau_r=600.0):
    RM, RN = radius(s.lat)
    w_ie = earth_rate(s.lat)
    w_en = transport_rate(s.lat, s.vel, s.h, RM, RN)
    C = s.C_nb
    F = np.zeros((NX, NX))
    F[0:3, 0:3] = -skew(w_ie + w_en)
    F[0:3, 9:12] = -C
    F[3:6, 0:3] = skew(f_n)
    F[3:6, 3:6] = -skew(2.0 * w_ie + w_en)
    F[3:6, 12:15] = C
    F[5, 8] = 2.0 * gravity_magnitude(s.lat, s.h) / A
    F[6:9, 3:6] = np.eye(3)
    F[9:12, 9:12] = -np.eye(3) / tau_g
    F[12:15, 12:15] = -np.eye(3) / tau_a
    F[15, 15] = -1.0 / tau_b
    # 16:19 magnetometer bias: random walk (F = 0)
    F[19, 19] = -1.0 / tau_r
    return F


def run_fusion(imu, init, baro=None, gnss=None, cfg=None, mag=None, los=None, radalt=None, dem=None,
               encoder=None):
    """Run the filter over all IMU samples.

    imu:  sim.ImuData (with .err SI parameters used for tuning)
    init: NavState at imu.t[0]
    baro: SensorData with data['h'] (optional)
    gnss: SensorData with lat/lon/h/vel (optional)
    mag:  SensorData with data['m'] (N,3) sensor-frame field (uT), params['m_n'] (optional)
    los:  SensorData with data['r'] slant range to params['anchor'] (lat, lon, h) (optional)
    radalt: SensorData with data['r'] (leading-edge range, NaN = no detection) (optional)
    dem:  sim.Terrain used to predict the radar range; None -> flat ground at
          cfg.radalt_ground_h (the offset state then tracks the terrain height)
          radalt may also be a sim.RadarLink: the radar then runs inside the loop and is
          aided by the filter (deep integration: INS-predicted gate and range rate)
    encoder: (theta (N,), axis) turntable angle at the IMU times for a rotating IMU; the
          state attitude is then the sensor frame and C_nb = C_ns R_axis(theta)^T is used
          for the body-fixed radar antenna
    """
    cfg = cfg or FilterConfig()
    e = imu.err
    bp = baro.params if baro is not None else {}
    baro_noise = cfg.baro_noise_std or bp.get("noise_std", 0.5)
    baro_drift = cfg.baro_drift_std or bp.get("drift_std", 1.0)
    tau_b = cfg.baro_drift_corr or bp.get("drift_corr", 300.0)

    t = imu.t
    N = len(t)
    s = init.copy()
    gb = np.zeros(3); ab = np.zeros(3); bb = 0.0; bm = np.zeros(3); br = 0.0
    if radalt is not None:
        from .sim.radalt import closest_terrain
        from .sim.rotation import rot_axis
        from .sim.terrain import Terrain
        if dem is None:
            dem = Terrain((init.lat, init.lon), base=cfg.radalt_ground_h, waves=((0.0, 1e3, 0.0, 0.0),))
        beam = np.deg2rad(cfg.radalt_beam_deg)
    out_br = np.zeros(N); used_r = []
    mag_noise = cfg.mag_noise_std or (mag.params["noise_std"] if mag is not None else 0.2)

    P = np.diag(np.concatenate((
        np.square(cfg.att0), np.full(3, cfg.vel0**2), np.square(cfg.pos0),
        np.full(3, e["gb_sta"]**2 + e["gb_dyn"]**2),
        np.full(3, e["ab_sta"]**2 + e["ab_dyn"]**2),
        [cfg.baro_bias0**2], np.full(3, cfg.mag_bias0**2), [cfg.radalt_bias0**2])))
    Qc = np.diag(np.concatenate((
        np.full(3, e["arw"]**2), np.full(3, e["vrw"]**2), np.zeros(3),
        np.full(3, 2 * e["gb_dyn"]**2 / e["gb_corr"]),
        np.full(3, 2 * e["ab_dyn"]**2 / e["ab_corr"]),
        [2 * baro_drift**2 / tau_b], np.full(3, cfg.mag_bias_rw**2),
        [2 * cfg.radalt_bias_std**2 / cfg.radalt_bias_corr])))
    I = np.eye(NX)

    out = {k: np.zeros((N, 3)) for k in ("vel", "euler", "gb", "ab", "pos")}
    out_bm = np.zeros((N, 3)); out_bb = np.zeros(N); out_P = np.zeros((N, NX))

    def record(k):
        out["pos"][k] = (s.lat, s.lon, s.h)
        out["vel"][k] = s.vel
        out["euler"][k] = dcm2euler(s.C_nb)
        out["gb"][k], out["ab"][k] = gb, ab
        out_bb[k] = bb
        out_bm[k] = bm
        out_P[k] = np.diag(P)
        out_br[k] = br

    record(0)
    jb = jg = jm = jl = jr = 0
    for k in range(N - 1):
        dt = t[k + 1] - t[k]
        s, f_n = ins_step(s, imu.wb[k] - gb, imu.fb[k] - ab, dt)
        if k % 1000 == 0:
            s.C_nb = orthonormalize(s.C_nb)

        F = _F_matrix(s, f_n, e["gb_corr"], e["ab_corr"], tau_b, cfg.radalt_bias_corr)
        Phi = I + F * dt
        P = Phi @ P @ Phi.T + Qc * dt

        tk = t[k + 1]
        H_rows, z, R = [], [], []
        RM, RN = radius(s.lat)

        if baro is not None:
            while jb < len(baro.t) and baro.t[jb] < tk - cfg.eps:
                jb += 1
            if jb < len(baro.t) and abs(baro.t[jb] - tk) <= cfg.eps:
                # z = h_ins - (h_baro - bb_hat) = -dpD - dbb
                Hb = np.zeros(NX); Hb[8] = -1.0; Hb[15] = -1.0
                H_rows.append(Hb); z.append(s.h - (baro.data["h"][jb] - bb)); R.append(baro_noise**2)
                jb += 1

        if mag is not None:
            while jm < len(mag.t) and mag.t[jm] < tk - cfg.eps:
                jm += 1
            if jm < len(mag.t) and abs(mag.t[jm] - tk) <= cfg.eps:
                m_n = mag.params["m_n"]
                Hm = np.zeros((3, NX))
                Hm[:, 0:3] = -s.C_nb.T @ skew(m_n)
                Hm[:, 16:19] = -np.eye(3)
                zm = s.C_nb.T @ m_n + bm - mag.data["m"][jm]
                for i in range(3):
                    H_rows.append(Hm[i]); z.append(zm[i]); R.append(mag_noise**2)
                jm += 1

        if los is not None:
            while jl < len(los.t) and los.t[jl] < tk - cfg.eps:
                jl += 1
            if jl < len(los.t) and abs(los.t[jl] - tk) <= cfg.eps:
                lat0, lon0, h0 = los.params["anchor"]
                R0M, R0N = radius(lat0)
                p = np.array([(s.lat - lat0) * (R0M + h0), (s.lon - lon0) * (R0N + h0) * np.cos(lat0),
                              -(s.h - h0)])
                r = np.linalg.norm(p)
                if r > los.params.get("min_range", 5.0):
                    # z = r_ins - r_meas = u . dp   (u = unit LOS vector, NED)
                    Hl = np.zeros(NX); Hl[6:9] = p / r
                    H_rows.append(Hl); z.append(r - los.data["r"][jl]); R.append(los.params["noise_std"] ** 2)
                jl += 1

        if radalt is not None:
            while jr < len(radalt.t) and radalt.t[jr] < tk - cfg.eps:
                jr += 1
            if jr < len(radalt.t) and abs(radalt.t[jr] - tk) <= cfg.eps:
                # INS prediction of the leading-edge range (antenna fixed to the vehicle body)
                C_body = s.C_nb if encoder is None else s.C_nb @ rot_axis(encoder[1], encoder[0][k + 1]).T
                n0, e0 = dem.ne(s.lat, s.lon)
                r_hat, u = closest_terrain(dem, float(n0), float(e0), s.h, C_body, beam, n_ring=10, n_az=24)
                Hr = np.zeros(NX); Hr[6:9] = -u; Hr[19] = -1.0
                Sr = Hr @ P @ Hr + cfg.radalt_noise_std**2
                if hasattr(radalt, "measure"):
                    # deep integration: the filter steers the radar (gate + motion compensation)
                    aid = dict(r=r_hat + br, r_hat=r_hat, rdot=float(-(s.vel @ u)),
                               gate=max(cfg.deep_gate_sigma * np.sqrt(Sr), cfg.deep_gate_min),
                               pose=(float(n0), float(e0), s.h, C_body, dem))
                    rm = radalt.measure(jr, aid if np.isfinite(r_hat) else None)
                else:
                    rm = radalt.data["r"][jr]
                if np.isfinite(rm) and np.isfinite(r_hat):
                    zr = r_hat - (rm - br)
                    if zr * zr <= cfg.radalt_gate**2 * Sr:            # innovation gate
                        H_rows.append(Hr); z.append(zr); R.append(cfg.radalt_noise_std**2)
                        used_r.append(tk)
                jr += 1

        if gnss is not None:
            while jg < len(gnss.t) and gnss.t[jg] < tk - cfg.eps:
                jg += 1
            if jg < len(gnss.t) and abs(gnss.t[jg] - tk) <= cfg.eps:
                g = gnss.data
                dp = np.array([(s.lat - g["lat"][jg]) * (RM + s.h),
                               (s.lon - g["lon"][jg]) * (RN + s.h) * np.cos(s.lat),
                               -(s.h - g["h"][jg])])
                dv = s.vel - g["vel"][jg]
                for i in range(3):
                    Hp = np.zeros(NX); Hp[6 + i] = 1.0
                    H_rows.append(Hp); z.append(dp[i]); R.append(gnss.params["stdm"][i] ** 2)
                for i in range(3):
                    Hv = np.zeros(NX); Hv[3 + i] = 1.0
                    H_rows.append(Hv); z.append(dv[i]); R.append(gnss.params["stdv"][i] ** 2)
                jg += 1

        if H_rows:
            H = np.array(H_rows); z = np.array(z); Rm = np.diag(R)
            S = H @ P @ H.T + Rm
            K = np.linalg.solve(S, H @ P).T
            x = K @ z
            IKH = I - K @ H
            P = IKH @ P @ IKH.T + K @ Rm @ K.T
            # Closed-loop feedback.
            s.C_nb = (np.eye(3) + skew(x[0:3])) @ s.C_nb
            s.vel = s.vel - x[3:6]
            s.lat -= x[6] / (RM + s.h)
            s.lon -= x[7] / ((RN + s.h) * np.cos(s.lat))
            s.h += x[8]
            gb = gb + x[9:12]
            ab = ab + x[12:15]
            bb += x[15]
            bm = bm + x[16:19]
            br += x[19]

        record(k + 1)

    pos = out["pos"]
    return FusionResult(t, pos[:, 0], pos[:, 1], pos[:, 2], out["vel"], out["euler"],
                        out["gb"], out["ab"], out_bb, out_bm, out_P, out_br, np.array(used_r))


def initial_state(ref, att_err_deg=(0.2, 0.2, 1.0), pos_err=(0.0, 0.0, 0.0), k=0):
    """NavState from a reference trajectory with optional initial errors."""
    from .attitude import euler2dcm
    RM, RN = radius(ref.lat[k])
    e = ref.euler[k] + np.deg2rad(att_err_deg)
    return NavState(ref.lat[k] + pos_err[0] / (RM + ref.h[k]),
                    ref.lon[k] + pos_err[1] / ((RN + ref.h[k]) * np.cos(ref.lat[k])),
                    ref.h[k] - pos_err[2], ref.vel[k].copy(), euler2dcm(*e))
