"""FMCW radio (radar) altimeter simulation at signal level.

Processing chain modelled per measurement epoch (what runs inside a real altimeter):

  1. Scene: the antenna (boresight = body +z, i.e. "down") illuminates the terrain.  The
     footprint is sampled with `n_rays` rays drawn uniformly in solid angle; each ray is
     intersected with the terrain and becomes a scatterer with
         power ~ G^2(theta) * sigma0(incidence) / (R^2 cos(incidence))    (beam-limited radar eq.)
     G: Gaussian two-way antenna pattern; sigma0: Kirchhoff/geometric-optics backscatter
     (strong near-specular return, rms slope `rough_slope`).
  2. Transmit a triangular FMCW waveform: up-chirp then down-chirp, bandwidth B over T.
     De-ramped (IQ) beat signal of one scatterer at range R, range-rate Rdot:
         f_up = 2 S R / c + 2 Rdot / lambda,   f_dn = 2 S R / c - 2 Rdot / lambda,  S = B / T
     plus complex white receiver noise (SNR scales as 1/R^2 from `snr_ref_db` at `r_ref`).
  3. Hann window, zero-padded FFT  -> beat spectrum = range profile (bin c/(2B), padded).
  4. CFAR detection: noise floor from the spectrum median, threshold `cfar_db` above it.
  5. Leading-edge tracking: the altimeter reports the CLOSEST terrain in the beam, not the
     spectral peak: first detection -> local peak -> interpolated crossing at `le_frac` of
     that peak, minus a calibrated offset (point-target calibration of window + crossing).
     (mode="peak": parabolic interpolation of the strongest peak, for comparison.)
  6. Triangular combination cancels range-Doppler coupling:
         R = (R_up + R_dn) / 2,     Rdot = lambda S (R_up - R_dn) / (2 c)
  7. Alpha-beta range tracker with a range gate, coasting and lost-lock / re-acquisition.

For leading-edge tracking over locally planar terrain the measured range is the
perpendicular distance to the tangent plane: r = (h - T(n,e)) * cos(alpha), alpha = slope,
valid while the plane normal lies inside the beam.  This is the model the EKF uses.
"""
import numpy as np

from .baro import SensorData
from .terrain import Terrain

C_LIGHT = 299792458.0

RADALT_PRESET = dict(
    freq=10.0,            # measurement rate (Hz)
    f0=4.3e9,             # carrier (4.2-4.4 GHz aeronautical radio-altimeter band)
    B=150e6,              # sweep bandwidth -> range bin c/(2B) ~ 1 m
    T=1.024e-3,           # duration of one chirp (s)
    fs=1.0e6,             # complex (IQ) beat sampling rate -> N = T*fs samples, R_max ~ 1 km
    pad=4,                # zero-padding factor of the FFT
    half_beam_deg=20.0,   # one-way 3 dB half-beamwidth
    n_rays=128,           # scatterers per epoch
    n_sweeps=8,           # up/down sweep pairs averaged (incoherently) per measurement
    rough_slope=0.35,     # rms surface slope for sigma0
    snr_ref_db=0.0,       # per-sample SNR for level flat ground at r_ref (FFT adds +10log10(N))
    r_ref=300.0,
    min_range=3.0,
    cfar_db=8.0,          # detection threshold above the noise floor (Pfa ~1e-9/bin with 8 sweeps)
    le_frac=0.5,          # leading-edge crossing level relative to the first peak
    mode="leading_edge",  # or "peak"
    bias=0.3,             # residual range bias (cables / calibration), m
    gate=15.0,            # tracker gate half-width (m)
    alpha=0.6, beta=0.2,  # alpha-beta tracker gains
    max_coast=5,          # missed detections before lost lock
)


def _cast(terrain, n0, e0, h, d, iters=6):
    t = (h - terrain.height(n0, e0)) / d[2]
    for _ in range(iters):
        t = (h - terrain.height(n0 + t * d[0], e0 + t * d[1])) / d[2]
    return t


def _cone(axis, th, ph):
    u1 = np.cross(axis, [1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.cross(axis, [0.0, 1.0, 0.0])
    u1 /= np.linalg.norm(u1); u2 = np.cross(axis, u1)
    return (np.outer(axis, np.cos(th)) + np.outer(u1, np.sin(th) * np.cos(ph))
            + np.outer(u2, np.sin(th) * np.sin(ph)))


def closest_terrain(terrain, n0, e0, h, C_nb, half_angle, n_ring=16, n_az=36):
    """Closest terrain point inside a cone of `half_angle` around the boresight (body +z).

    This is what a leading-edge altimeter measures.  Returns (range, u) with u the NED unit
    vector from the antenna to that point; by the envelope theorem d(range)/d(p_antenna) = -u,
    which is the EKF measurement Jacobian.  Coarse polar scan + one local refinement.
    """
    b = C_nb[:, 2]
    th = np.repeat(np.linspace(0.0, half_angle, n_ring), n_az)
    ph = np.tile(np.linspace(0, 2 * np.pi, n_az, endpoint=False), n_ring)
    d = _cone(b, th, ph)
    t = _cast(terrain, n0, e0, h, d)
    t = np.where((d[2] > 0.05) & (t > 0), t, np.inf)
    i = int(np.argmin(t))
    # refine around the best ray, staying inside the cone
    dth = half_angle / max(n_ring - 1, 1) * 1.5
    d2 = _cone(d[:, i], np.repeat(np.linspace(0, dth, 8), 24), np.tile(np.linspace(0, 2 * np.pi, 24, endpoint=False), 8))
    d2 = d2[:, np.arccos(np.clip(b @ d2, -1, 1)) <= half_angle + 1e-9]
    t2 = _cast(terrain, n0, e0, h, d2)
    t2 = np.where((d2[2] > 0.05) & (t2 > 0), t2, np.inf)
    j = int(np.argmin(t2))
    if t2[j] < t[i]:
        return float(t2[j]), d2[:, j]
    return float(t[i]), d[:, i]


class FmcwRadarAltimeter:
    def __init__(self, params=None, seed=7):
        self.p = p = dict(RADALT_PRESET, **(params or {}))
        self.rng = np.random.default_rng(seed)
        self.lam = C_LIGHT / p["f0"]
        self.N = int(round(p["T"] * p["fs"]))
        self.S = p["B"] / p["T"]
        self.nfft = self.N * p["pad"]
        self.win = np.hanning(self.N)
        self.n_idx = np.arange(self.N) / p["fs"]
        self.dr = C_LIGHT * p["fs"] / (2.0 * self.S * self.nfft)     # range per padded bin
        self.r_max = C_LIGHT * p["fs"] / (2.0 * self.S)
        self.th3 = np.deg2rad(p["half_beam_deg"])
        self.th_max = 2.2 * self.th3
        # effective detection cone: two-way gain down 10 dB (see closest_terrain)
        self.beam_eff = self.th3 * np.sqrt(np.log(10.0) / (2.0 * np.log(2.0)))
        # mean/median of the averaged noise spectrum (Gamma(M) ~ 1 - 1/(3M); M=1: 1/ln 2)
        M = p["n_sweeps"]
        self.noise_floor_scale = 1.0 / np.log(2.0) if M == 1 else 1.0 / (1.0 - 1.0 / (3.0 * M))
        self._calibrate()
        self.reset()

    # ---------------------------------------------------------------------------------------
    def reset(self):
        self.trk_r = None; self.trk_v = 0.0; self.miss = 0

    def _phasors(self, R, Rdot):
        """Up- and down-chirp beat phasor matrices (N, n_scatterers).

        Scatterer i contributes amp_i * exp(j 2 pi f_i t) to the de-ramped IQ signal."""
        fR = 2.0 * self.S * R / C_LIGHT
        fD = 2.0 * Rdot / self.lam
        out = []
        L = 32                                   # exp(j w n) = exp(j w l) exp(j w L m), n = L m + l
        l = np.arange(L) / self.p["fs"]
        m = np.arange(-(-self.N // L)) * L / self.p["fs"]
        for f in (fR + fD, fR - fD):
            E = np.exp(2j * np.pi * np.outer(m, f))[:, None, :] * np.exp(2j * np.pi * np.outer(l, f))[None]
            out.append(E.reshape(-1, f.size)[:self.N])
        return out

    def _spectra(self, E, n_sweeps, noise=True):
        """Incoherently averaged power spectrum of `n_sweeps` sweeps with fresh speckle."""
        A = (self.rng.normal(size=(E.shape[1], n_sweeps))
             + 1j * self.rng.normal(size=(E.shape[1], n_sweeps))) / np.sqrt(2)
        x = E @ (self._amp[:, None] * A)
        if noise:
            x = x + (self.rng.normal(size=x.shape) + 1j * self.rng.normal(size=x.shape)) / np.sqrt(2)
        X = np.fft.fft(x * self.win[:, None], self.nfft, axis=0)
        return np.mean(np.abs(X) ** 2, axis=1)

    def _calibrate(self):
        """Factory calibration over level flat ground at r_ref:
        amplitude scale giving snr_ref_db, and the detector range offset (window + leading-edge
        threshold bias for an extended, beam-limited return)."""
        flat = Terrain((0.0, 0.0), waves=((0.0, 1e3, 0.0, 0.0),))
        R, Rdot, w = self._rays(0.0, 0.0, self.p["r_ref"], np.eye(3), np.zeros(3), flat, n=4000)
        self.k_amp = 10 ** (self.p["snr_ref_db"] / 10) / np.sum(w)
        self._amp = np.sqrt(self.k_amp * w)
        P = self._spectra(self._phasors(R, Rdot)[0], 64, noise=False)
        self.le_offset = 0.0
        if self.p["mode"] == "peak":
            r = self._peak_interp(P, int(np.argmax(P)))
        else:
            r = self._leading_edge(P, int(np.argmax(P)))
        self.le_offset = r - self.p["r_ref"]

    def _rays(self, n0, e0, h, C_nb, vel, terrain, n=None):
        """Sample the footprint: returns ranges, range rates, power weights (x solid angle).

        Range-stratified importance sampling around the direction of the closest terrain
        point (exact for a plane; an approximation of equal-range rings otherwise): dR = dR_max u^2 with u stratified in [0,1), so the leading-edge bins are densely
        populated; solid angle per ray dOmega = 2 pi R0 / (R0 + dR)^2 * 2 dR_max u / n.
        """
        n = n or self.p["n_rays"]
        rng = self.rng
        # centre the sampling on the closest terrain point inside the beam (leading edge)
        R0, nrm = closest_terrain(terrain, n0, e0, h, C_nb, self.th_max, n_ring=10, n_az=24)
        ring = _cone(C_nb[:, 2], np.full(24, self.th_max), np.linspace(0, 2 * np.pi, 24, endpoint=False))
        ring = ring[:, ring[2] > 0.05]
        R_far = np.max(_cast(terrain, n0, e0, h, ring)) if ring.size else R0 * 2
        dR_max = max(R_far - R0, 5.0) * 1.2
        u = (np.arange(n) + rng.uniform(size=n)) / n                     # stratified in [0,1)
        dR = dR_max * u ** 2                                             # denser near the edge
        tp = np.arccos(R0 / (R0 + dR)); ph = rng.uniform(0, 2 * np.pi, n)
        d = _cone(nrm, np.minimum(tp, np.deg2rad(85.0)), ph)                                           # (3,n) NED unit vectors
        dOm = 2 * np.pi * R0 / (R0 + dR) ** 2 * (2.0 * dR_max * u) / n
        th = np.arccos(np.clip(C_nb[:, 2] @ d, -1, 1))                   # off-boresight angle
        ok = (th < self.th_max) & (d[2] > 0.05)
        d, th, dOm = d[:, ok], th[ok], dOm[ok]
        t = _cast(terrain, n0, e0, h, d)                     # ray / terrain intersection
        ok = t > 0
        d, th, t, dOm = d[:, ok], th[ok], t[ok], dOm[ok]
        gN, gE = terrain.grad(n0 + t * d[0], e0 + t * d[1])
        cinc = np.clip((d[0] * gN + d[1] * gE + d[2]) / np.sqrt(gN ** 2 + gE ** 2 + 1.0), 0.05, 1.0)
        tan2 = 1.0 / cinc ** 2 - 1.0
        sigma0 = np.exp(-tan2 / self.p["rough_slope"] ** 2) / cinc ** 4
        G2 = np.exp(-2.0 * np.log(2.0) * (th / self.th3) ** 2)
        # beam-limited radar equation: P ~ G^2 sigma0 dA / R^4, dA = R^2 dOmega / cos(inc)
        w = G2 * sigma0 * dOm / (t ** 2 * cinc)
        Rdot = -(vel @ d)
        return t, Rdot, w

    def _detect(self, P, noise, gate):
        """Range from one beat spectrum (leading-edge or peak), NaN if nothing detected."""
        nb = self.nfft
        lo = int(np.ceil(self.p["min_range"] / self.dr))
        hi = nb - 2 * self.p["pad"]
        if gate is not None:
            lo = max(lo, int((gate[0] - self.le_offset) / self.dr))
            hi = min(hi, int((gate[1] - self.le_offset) / self.dr) + 1)
        if hi - lo < 3:
            return np.nan
        seg = P[lo:hi]
        thr = noise * 10 ** (self.p["cfar_db"] / 10)
        if self.p["mode"] == "peak":
            i = int(np.argmax(seg)) + lo
            if P[i] < thr or i <= 0 or i >= nb - 1:
                return np.nan
            return self._peak_interp(P, i) - self.le_offset
        det = np.nonzero(seg > thr)[0]
        if det.size == 0:
            return np.nan
        j = det[0] + lo
        while j + 1 < nb and P[j + 1] >= P[j]:              # climb to the first local peak
            j += 1
        return self._leading_edge(P, j) - self.le_offset

    def _peak_interp(self, P, i):
        a, b, c = np.log(P[i - 1:i + 2])
        return (i + 0.5 * (a - c) / (a - 2 * b + c)) * self.dr

    def _leading_edge(self, P, j):
        """Interpolated crossing of le_frac * P[j] on the near side of the peak at bin j."""
        lev = self.p["le_frac"] * P[j]
        i = j
        while i > 0 and P[i - 1] >= lev:                    # walk back down the leading edge
            i -= 1
        if i == 0:
            return np.nan
        frac = (lev - P[i - 1]) / (P[i] - P[i - 1])        # linear interpolation of crossing
        return (i - 1 + frac) * self.dr

    # ---------------------------------------------------------------------------------------
    def measure(self, n0, e0, h, C_nb, vel, terrain, dt):
        """One altimeter cycle. Returns dict(r, r_trk, rdot, snr_db, valid, r_up, r_dn)."""
        R, Rdot, w = self._rays(n0, e0, h, C_nb, vel, terrain)
        keep = R < 0.95 * self.r_max
        R, Rdot, w = R[keep], Rdot[keep], w[keep]
        # each ray stands for many scatterers: complex Gaussian (Rayleigh) speckle amplitude,
        # independent from sweep to sweep (the platform moves many wavelengths between sweeps)
        self._amp = np.sqrt(self.k_amp * w)
        E_all = self._phasors(R, Rdot) if R.size else [np.zeros((self.N, 1), complex)] * 2
        if not R.size:
            self._amp = np.zeros(1)
        ranges = []
        gate = None
        if self.trk_r is not None:
            rp = self.trk_r + self.trk_v * dt
            gate = (rp - self.p["gate"], rp + self.p["gate"])
        snr = -np.inf
        self.last = []                       # spectra of this cycle (for plotting / debugging)
        for E in E_all:
            P = self._spectra(E, self.p["n_sweeps"])
            noise = np.median(P) * self.noise_floor_scale
            snr = max(snr, 10 * np.log10(P.max() / noise))
            ranges.append(self._detect(P, noise, gate))
            self.last.append(dict(P=P, noise=noise, r=ranges[-1], gate=gate))
        r_up, r_dn = ranges
        r = 0.5 * (r_up + r_dn) + self.p["bias"]
        rdot = self.lam * self.S * (r_up - r_dn) / (2.0 * C_LIGHT)
        # alpha-beta tracker
        if self.trk_r is None:
            if np.isfinite(r):
                self.trk_r, self.trk_v, self.miss = r, 0.0, 0
        else:
            rp = self.trk_r + self.trk_v * dt
            if np.isfinite(r):
                res = r - rp
                self.trk_r = rp + self.p["alpha"] * res
                self.trk_v = self.trk_v + self.p["beta"] * res / dt
                self.miss = 0
            else:
                self.trk_r = rp
                self.miss += 1
                if self.miss > self.p["max_coast"]:
                    self.reset()
        valid = bool(np.isfinite(r))
        return dict(r=r, r_trk=self.trk_r if self.trk_r is not None else np.nan, rdot=rdot,
                    snr_db=snr, valid=valid, r_up=r_up, r_dn=r_dn)


def simulate_radalt(ref, terrain, params=None, seed=7):
    """Run the FMCW altimeter along a Trajectory over `terrain`.

    data: r (raw leading-edge range incl. bias, NaN if no detection), r_trk (alpha-beta
          tracker output), rdot (from the up/down difference: ~17 m/s per metre, so very
          noisy - the triangle is there to cancel Doppler, not to measure it), valid, snr_db,
          truth: r_min (closest terrain inside the effective beam = what the EKF predicts),
          agl (h - T at nadir), r_perp (AGL * cos(slope)), rdot_true.
    Feed the raw `r` (white errors) to the EKF, not the tracker output (coloured errors).
    """
    alt = FmcwRadarAltimeter(params, seed)
    p = alt.p
    step = int(round(ref.freq / p["freq"]))
    idx = np.arange(0, len(ref.t), step)
    dt = step / ref.freq
    n, e = terrain.ne(ref.lat[idx], ref.lon[idx])
    keys = ("r", "r_trk", "rdot", "snr_db", "valid", "r_up", "r_dn")
    out = {k: np.empty(len(idx)) for k in keys}
    for j, k in enumerate(idx):
        m = alt.measure(n[j], e[j], ref.h[k], ref.C_nb[k], ref.vel[k], terrain, dt)
        for key in keys:
            out[key][j] = m[key]
    out["valid"] = out["valid"].astype(bool)
    T = terrain.height(n, e)
    gN, gE = terrain.grad(n, e)
    out["agl"] = ref.h[idx] - T
    out["r_min"] = np.array([closest_terrain(terrain, n[j], e[j], ref.h[k], ref.C_nb[k],
                                             alt.beam_eff)[0] for j, k in enumerate(idx)])
    out["r_perp"] = out["agl"] / np.sqrt(1.0 + gN ** 2 + gE ** 2)
    v = ref.vel[idx]
    out["rdot_true"] = (-v[:, 2] - gN * v[:, 0] - gE * v[:, 1]) / np.sqrt(1.0 + gN ** 2 + gE ** 2)
    p = dict(p, beam_eff_deg=float(np.rad2deg(alt.beam_eff)), le_offset=alt.le_offset, range_bin=C_LIGHT / (2 * p["B"]))
    return SensorData(ref.t[idx], out, p)
