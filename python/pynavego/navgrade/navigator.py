"""Navigation-grade RINS navigator: truth simulation + IMU errors + INS + error-state KF.

Scenario (default): ship moored for `t_align` s (4 h) with GNSS (fine alignment and in-run
calibration of the rotating IMU), then `t_free` s of free-inertial navigation with only a
height reference for the vertical channel.  The figure of merit is the horizontal
position error at the end (target: < 1 nmi = 1852 m after 24 h).
"""
from dataclasses import dataclass, field

import numpy as np

from .earth import ARCSEC, GravityDisturbance, GravityModel, MGAL, radii
from .imu_model import DPH, UG, NavGradeIMU
from .kalman import NX, ErrorStateKF, error_dynamics, gyro_G, skew
from .rotation import RotationScheme
from .ship import ShipTrajectory
from .strapdown import Strapdown, orthonormalize, rotvec2dcm
from .truth import TruthSimulator

NMI = 1852.0


@dataclass
class GravityConfig:
    """Gravity disturbance: long-wavelength part (representable by a global model/map such
    as EGM2008) and short-wavelength residual.  `use_map` lets the INS compensate the
    long-wavelength part; the residual is never known to the INS."""
    long_dov_arcsec: float = 5.0
    long_anom_mgal: float = 25.0
    long_corr: float = 120e3
    short_dov_arcsec: float = 1.5
    short_anom_mgal: float = 8.0
    short_corr: float = 15e3
    use_map: bool = True
    enabled: bool = True
    seed: int = 7
    kf_tau: float = 2500.0          # time correlation seen by the filter (corr. length / speed)

    def residual_sigma(self):
        """1-sigma NED disturbance not known to the INS (m/s^2)."""
        if not self.enabled:
            return np.zeros(3)
        dov = self.short_dov_arcsec**2 + (0.0 if self.use_map else self.long_dov_arcsec**2)
        an = self.short_anom_mgal**2 + (0.0 if self.use_map else self.long_anom_mgal**2)
        return np.array([np.sqrt(dov) * ARCSEC * 9.80665] * 2 + [np.sqrt(an) * MGAL])


@dataclass
class NavConfig:
    imu: object = "nav_high"
    scheme: str = "dual"
    t_align: float = 4 * 3600.0         # GNSS-aided alignment + calibration at the quay
    t_free: float = 24 * 3600.0
    fs: float = 100.0
    sub: int = 10                       # IMU samples per navigation update (10 Hz)
    seed: int = 0
    imu_enable: dict = None             # switch individual IMU error sources on/off
    gravity: GravityConfig = field(default_factory=GravityConfig)
    traj: ShipTrajectory = None
    t_move: float = 10.0
    t_dwell: float = 50.0
    # Initial (coarse alignment) errors, 1 sigma.
    att0_deg: tuple = (0.02, 0.02, 0.2)
    vel0: float = 0.1
    pos0: float = 3.0
    # GNSS during alignment.
    gnss_pos_white: float = 0.5
    gnss_pos_gm: float = 1.0
    gnss_pos_tau: float = 300.0
    gnss_vel: float = 0.02
    # Height reference (sea surface / baro / depth).
    href_white: float = 0.3
    href_gm: float = 1.0
    href_tau: float = 3600.0
    use_href: bool = True
    estimate_calib: bool = True         # scale factor / misalignment states active
    record_every: float = 10.0
    record_model: bool = False          # keep per-epoch F inputs / measurements (error budget)
    chunk_s: float = 600.0
    verbose: bool = False


@dataclass
class NavResult:
    t: np.ndarray
    err_ned: np.ndarray      # (N,3) m
    err_vel: np.ndarray      # (N,3) m/s
    err_att: np.ndarray      # (N,3) rad (NED attitude error)
    sig_ned: np.ndarray      # (N,3) filter 1-sigma (m)
    sig_att: np.ndarray
    gb_err: np.ndarray       # (N,3) true - estimated gyro bias (rad/s)
    ab_err: np.ndarray
    truth_llh: np.ndarray
    cfg: NavConfig
    model: dict = None       # per-epoch filter model (error budget), see budget.py

    @property
    def horiz(self):
        return np.hypot(self.err_ned[:, 0], self.err_ned[:, 1])

    def final_horiz(self):
        return float(self.horiz[-1])

    def summary(self):
        i = self.t >= self.cfg.t_align
        return dict(final_m=self.final_horiz(), final_nmi=self.final_horiz() / NMI,
                    max_free_m=float(self.horiz[i].max()),
                    final_sigma_m=float(np.hypot(*self.sig_ned[-1, :2])))


def _gm(n, sigma, tau, dt, rng):
    a = np.exp(-dt / tau); q = sigma * np.sqrt(1 - a * a)
    out = np.empty(n); b = rng.normal(0, sigma)
    for k in range(n):
        out[k] = b; b = a * b + q * rng.normal()
    return out


def run(cfg=None):
    cfg = cfg or NavConfig()
    traj = cfg.traj or ShipTrajectory(t_moor=cfg.t_align)
    gc = cfg.gravity
    fields, map_field = [], None
    if gc.enabled:
        lf = GravityDisturbance(traj.lat0, traj.lon0, gc.long_dov_arcsec, gc.long_anom_mgal,
                                gc.long_corr, seed=gc.seed)
        sf = GravityDisturbance(traj.lat0, traj.lon0, gc.short_dov_arcsec, gc.short_anom_mgal,
                                gc.short_corr, seed=gc.seed + 1)
        fields = [lf, sf]
        if gc.use_map:
            map_field = lf.ned
    scheme = RotationScheme(cfg.scheme, cfg.t_move, cfg.t_dwell)
    duration = cfg.t_align + cfg.t_free
    truth = TruthSimulator(traj, scheme, GravityModel(fields), cfg.fs)
    imu = NavGradeIMU(cfg.imu, duration + cfg.chunk_s, cfg.fs, cfg.seed, enable=cfg.imu_enable)
    p = imu.p
    rng = np.random.default_rng(cfg.seed + 55_555)
    fs, sub = int(cfg.fs), cfg.sub
    n_ep = int(round(duration))
    n_chunk = int(cfg.chunk_s)

    # Aiding-sensor error realisations (1 Hz).
    gnss_gm = np.column_stack([_gm(n_ep + 1, cfg.gnss_pos_gm, cfg.gnss_pos_tau, 1.0, rng) for _ in range(3)])
    href_gm = _gm(n_ep + 1, cfg.href_gm, cfg.href_tau, 1.0, rng)

    # Initial state = truth + coarse-alignment errors.
    first = TruthSimulator(traj, scheme, GravityModel(fields), cfg.fs).chunk(1)
    lat0, lon0, h0 = first.lat[0], first.lon[0], first.h[0]
    RM, RN = radii(lat0)
    att0 = np.deg2rad(np.array(cfg.att0_deg)) * rng.normal(size=3)
    C0 = rotvec2dcm(-att0) @ first.C_ns[0]          # C_est = (I - [phi x]) C_true
    dp0 = cfg.pos0 * rng.normal(size=3)
    sd = Strapdown(lat0 + dp0[0] / RM, lon0 + dp0[1] / (RN * np.cos(lat0)), h0 + dp0[2],
                   first.vel[0] + cfg.vel0 * rng.normal(size=3), C0, cfg.fs, sub, map_field)
    sd.r_lever = imu.r_nom.copy() if imu.on["size"] else None

    # Filter tuning.
    P0 = np.zeros(NX)
    P0[0:3] = np.deg2rad(np.array(cfg.att0_deg)) ** 2
    P0[3:6] = cfg.vel0**2
    P0[6] = (cfg.pos0 / RM) ** 2; P0[7] = (cfg.pos0 / (RN * np.cos(lat0))) ** 2; P0[8] = cfg.pos0**2
    P0[9:12] = (p["gb_turnon"] + p["gb_gm"]) ** 2
    P0[12:15] = (p["ab_turnon"] + p["ab_gm"]) ** 2
    P0[15:18] = (2 * p["gsf"]) ** 2 if cfg.estimate_calib else 0.0
    P0[18:24] = (2 * p["gmis"]) ** 2 if cfg.estimate_calib else 0.0
    P0[24:27] = (2 * p["asf"]) ** 2 if cfg.estimate_calib else 0.0
    P0[27] = cfg.href_gm**2
    sg_res = gc.residual_sigma()
    P0[28:31] = np.maximum(sg_res, 1e-7) ** 2
    Qc = np.zeros(NX)
    Qc[0:3] = p["arw"] ** 2
    Qc[3:6] = p["vrw"] ** 2
    Qc[9:12] = 2 * p["gb_gm"] ** 2 / p["gb_tau"] + p["rrw"] ** 2 + (p["gb_temp"] * 3.0 / 3600) ** 2
    Qc[12:15] = 2 * p["ab_gm"] ** 2 / p["ab_tau"] + (p["ab_temp"] * 3.0 / 3600) ** 2
    Qc[27] = 2 * cfg.href_gm**2 / cfg.href_tau
    Qc[28:31] = 2 * np.maximum(sg_res, 1e-7) ** 2 / gc.kf_tau
    kf = ErrorStateKF(np.diag(P0), np.diag(Qc))

    bg = np.zeros(3); ba = np.zeros(3); sg = np.zeros(3); mg = np.zeros(6); sa = np.zeros(3)
    bh = 0.0
    dt = 1.0 / fs

    rec_every = int(cfg.record_every)
    out = {k: [] for k in ("t", "ned", "vel", "att", "sn", "sa", "gb", "ab", "llh")}

    def M_from(mg):
        return np.array([[0.0, mg[0], mg[1]], [mg[2], 0.0, mg[3]], [mg[4], mg[5], 0.0]])

    model = dict(F=[], H=[], R=[], P0=kf.P.copy(), Qc=kf.Qc.copy(), t=[], calib=cfg.estimate_calib) if cfg.record_model else None

    ep = 0
    while ep < n_ep:
        nc = min(n_chunk, n_ep - ep)
        ch = truth.chunk(nc * fs)
        dth_m, dv_m = imu.measure(ch)
        for e in range(nc):
            sl = slice(e * fs, (e + 1) * fs)
            # ---- sensor error compensation (estimated calibration) ----
            Kg = np.eye(3) - np.diag(sg) - M_from(mg)
            Ka = np.eye(3) - np.diag(sa)
            dth = (dth_m[sl] - bg * dt) @ Kg.T
            dv = (dv_m[sl] - ba * dt) @ Ka.T
            dv = sd.size_effect(dth, dv)
            Cb, dV = sd.body_increments(dth, dv)
            C_sum = np.zeros((3, 3)); CG_sum = np.zeros((3, 9)); CF_sum = np.zeros((3, 3))
            fn_sum = np.zeros(3)
            m = len(Cb)
            wavg = dth.reshape(m, sub, 3).sum(axis=1) / sd.T
            for j in range(m):
                Cs = sd.C
                fn_sum += sd.nav_step(Cb[j], dV[j])
                Cm = 0.5 * (Cs + sd.C)
                C_sum += Cm
                CG_sum += Cm @ gyro_G(wavg[j])
                CF_sum += Cm * (dV[j] / sd.T)[None, :]
            sd.C = orthonormalize(sd.C)
            # ---- covariance propagation over the 1 s epoch ----
            F = error_dynamics(sd.lat, sd.h, sd.vel, fn_sum / m, C_sum / m, CG_sum / m,
                               CF_sum / m, cfg.href_tau, gc.kf_tau)
            if not cfg.estimate_calib:
                F[:, 15:27] = 0.0
            kf.propagate(F, 1.0)
            if model is not None:
                model["F"].append((sd.lat, sd.h, sd.vel.copy(), fn_sum / m, C_sum / m, CG_sum / m,
                                   CF_sum / m, cfg.href_tau, gc.kf_tau))
            # ---- measurements at the end of the epoch (grid index) ----
            k = (e + 1) * fs
            tk = ch.t[k]
            k_ep = ep + e + 1
            RM, RN = radii(sd.lat)
            H, z, R = [], [], []
            if tk <= cfg.t_align + 1e-6:
                tl, tn_, th = ch.lat[k], ch.lon[k], ch.h[k]
                pe = gnss_gm[k_ep] + cfg.gnss_pos_white * rng.normal(size=3)
                zpos = np.array([(sd.lat - tl) * (RM + sd.h) - pe[0],
                                 (sd.lon - tn_) * (RN + sd.h) * np.cos(sd.lat) - pe[1],
                                 sd.h - th - pe[2]])
                Hp = np.zeros((3, NX)); Hp[0, 6] = RM + sd.h; Hp[1, 7] = (RN + sd.h) * np.cos(sd.lat)
                Hp[2, 8] = 1.0
                rp = cfg.gnss_pos_white**2 + cfg.gnss_pos_gm**2
                H.append(Hp); z.append(zpos); R += [rp] * 3
                Hv = np.zeros((3, NX)); Hv[:, 3:6] = np.eye(3)
                H.append(Hv); z.append(sd.vel - ch.vel[k] - cfg.gnss_vel * rng.normal(size=3))
                R += [cfg.gnss_vel**2] * 3
            if cfg.use_href:
                hm = ch.h[k] + href_gm[k_ep] + cfg.href_white * rng.normal()
                Hh = np.zeros((1, NX)); Hh[0, 8] = 1.0; Hh[0, 27] = -1.0
                H.append(Hh); z.append(np.array([sd.h - (hm - bh)])); R.append(cfg.href_white**2)
            if model is not None:
                model["H"].append(np.vstack(H) if H else None)
                model["R"].append(np.array(R) if H else None)
                model["t"].append(tk)
            if H:
                x = kf.update(np.vstack(H), np.concatenate(z), np.diag(R))
                if not cfg.estimate_calib:
                    x[15:27] = 0.0
                sd.C = rotvec2dcm(x[0:3]) @ sd.C
                sd.vel = sd.vel - x[3:6]
                sd.lat -= x[6]; sd.lon -= x[7]; sd.h -= x[8]
                bg = bg + x[9:12]; ba = ba + x[12:15]
                sg = sg + x[15:18]; mg = mg + x[18:24]; sa = sa + x[24:27]
                bh += x[27]   # x[28:31] (gravity) is a filter-only state, not fed back
            # ---- record ----
            if k_ep % rec_every == 0:
                RMt, RNt = radii(ch.lat[k])
                out["t"].append(tk)
                out["ned"].append(((sd.lat - ch.lat[k]) * RMt,
                                   (sd.lon - ch.lon[k]) * RNt * np.cos(ch.lat[k]), -(sd.h - ch.h[k])))
                out["vel"].append(sd.vel - ch.vel[k])
                E = sd.C @ ch.C_ns[k].T          # = I - [phi x]
                out["att"].append((E[1, 2], E[2, 0], E[0, 1]))
                Pd = np.diag(kf.P)
                out["sn"].append((np.sqrt(Pd[6]) * RM, np.sqrt(Pd[7]) * RN * np.cos(sd.lat), np.sqrt(Pd[8])))
                out["sa"].append(np.sqrt(Pd[0:3]))
                gbt, abt = imu.bias_at(np.array([tk]))
                out["gb"].append(gbt[0] - bg); out["ab"].append(abt[0] - ba)
                out["llh"].append((ch.lat[k], ch.lon[k], ch.h[k]))
                if cfg.verbose and k_ep % 3600 == 0:
                    hz = np.hypot(*out["ned"][-1][:2])
                    print(f"  t={tk/3600:5.1f} h  horiz err={hz:8.1f} m ({hz/NMI:.3f} nmi)"
                          f"  sigma={np.hypot(*out['sn'][-1][:2]):7.1f} m", flush=True)
        ep += nc
    a = {k: np.array(v) for k, v in out.items()}
    return NavResult(a["t"], a["ned"], a["vel"], a["att"], a["sn"], a["sa"], a["gb"], a["ab"],
                     a["llh"], cfg, model)
