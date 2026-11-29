"""Error budget by covariance sensitivity analysis.

With the gain sequence K_k of the full filter fixed, the covariance of the (linear) error
splits exactly into one part per independent source i:
    P_i <- Phi P_i Phi^T + Qd_i                    (propagation)
    P_i <- (I - K H) P_i (I - K H)^T + K R_i K^T   (update)
with P_i(0) = P0 restricted to the source's states, Qd_i the source's process noise and
R_i its measurement noise.  sum_i P_i equals the full filter covariance.
Run the navigator with NavConfig(record_model=True) to get the model sequence.
"""
import numpy as np

from .kalman import NX, error_dynamics

# name -> (initial-covariance state indices, process-noise state indices, measurement tag)
SOURCES = {
    "initial attitude": (range(0, 3), (), None),
    "initial velocity/position": (range(3, 9), (), None),
    "gyro bias (turn-on + instability + RRW + thermal)": (range(9, 12), range(9, 12), None),
    "accel bias": (range(12, 15), range(12, 15), None),
    "gyro scale factor / misalignment": (range(15, 24), (), None),
    "accel scale factor": (range(24, 27), (), None),
    "gyro angle random walk (ARW)": ((), range(0, 3), None),
    "accel velocity random walk (VRW)": ((), range(3, 6), None),
    "gravity disturbance (residual DOV/anomaly)": (range(28, 31), range(28, 31), None),
    "height reference": ((27,), (27,), "href"),
    "GNSS noise (alignment)": ((), (), "gnss"),
}


def _pos_sigma(P, lat_scale):
    RM, RNc = lat_scale
    return np.sqrt(P[6, 6] * RM**2 + P[7, 7] * RNc**2)


def error_budget(res, sources=SOURCES, every=600):
    """Horizontal 1-sigma (m) per source vs time. Returns (t, dict name -> sigma array, total)."""
    m = res.model
    if m is None:
        raise ValueError("run with NavConfig(record_model=True)")
    from .earth import radii
    P0, Qc = m["P0"], m["Qc"]
    lat = res.truth_llh[:, 0]
    tr = res.t
    I = np.eye(NX)
    names = list(sources)
    Ps = []
    for n in names:
        i0, iq, _ = sources[n]
        P = np.zeros((NX, NX)); idx = list(i0)
        P[np.ix_(idx, idx)] = P0[np.ix_(idx, idx)]
        Ps.append(P)
    Qs = []
    for n in names:
        Q = np.zeros((NX, NX)); iq = list(sources[n][1])
        Q[iq, iq] = np.diag(Qc)[iq]
        Qs.append(Q)
    Pf = P0.copy()
    out_t, out = [], {n: [] for n in names}
    out_tot = []
    for k, args in enumerate(m["F"]):
        F = error_dynamics(*args)
        if not m.get("calib", True):
            F[:, 15:27] = 0.0
        Phi = I + F + 0.5 * F @ F
        Pf = Phi @ Pf @ Phi.T + 0.5 * (Phi @ Qc @ Phi.T + Qc)
        for j in range(len(names)):
            Ps[j] = Phi @ Ps[j] @ Phi.T + 0.5 * (Phi @ Qs[j] @ Phi.T + Qs[j])
        H, R = m["H"][k], m["R"][k]
        if H is not None:
            S = H @ Pf @ H.T + np.diag(R)
            K = np.linalg.solve(S, H @ Pf).T
            A = I - K @ H
            Pf = A @ Pf @ A.T + K @ np.diag(R) @ K.T
            tags = np.array(["href" if (h[27] != 0) else "gnss" for h in H])
            for j, n in enumerate(names):
                tag = sources[n][2]
                Rj = np.diag(np.where(tags == tag, R, 0.0)) if tag else np.zeros((len(R), len(R)))
                Ps[j] = A @ Ps[j] @ A.T + K @ Rj @ K.T
        if (k + 1) % every == 0:
            tk = m["t"][k]
            la = np.interp(tk, tr, lat)
            RM, RN = radii(la)
            sc = (RM, RN * np.cos(la))
            out_t.append(tk)
            for j, n in enumerate(names):
                out[n].append(_pos_sigma(Ps[j], sc))
            out_tot.append(_pos_sigma(Pf, sc))
    return np.array(out_t), {n: np.array(v) for n, v in out.items()}, np.array(out_tot)
