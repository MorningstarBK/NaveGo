"""WGS-84 Earth model for navigation-grade mechanization (vectorised).

Everything here is the *normal* Earth: ellipsoid geometry, Earth rotation and the
closed-form WGS-84 normal gravity above the ellipsoid (Groves 2013, eqs. 2.105-2.140;
Titterton & Weston 2004, ch. 3).  The real field also contains the gravity disturbance
(deflection of the vertical + anomaly), see :class:`GravityDisturbance`.
"""
import numpy as np

A = 6378137.0                      # semi-major axis (m)
F = 1.0 / 298.257223563            # flattening
E2 = F * (2.0 - F)                 # first eccentricity squared
B = A * (1.0 - F)                  # semi-minor axis (m)
OMEGA_IE = 7.292115e-5             # Earth rotation rate (rad/s)
GM = 3.986004418e14                # Earth gravitational constant (m^3/s^2)
M_RATIO = OMEGA_IE**2 * A**2 * B / GM
G_EQ = 9.7803253359                # normal gravity at the equator (m/s^2)
K_SOM = 0.00193185265241           # Somigliana constant
G0 = 9.80665
ARCSEC = np.pi / 180.0 / 3600.0
MGAL = 1e-5                        # m/s^2


def radii(lat):
    """Meridian (RM) and transverse (RN) radii of curvature (m)."""
    den = 1.0 - E2 * np.sin(lat) ** 2
    RN = A / np.sqrt(den)
    RM = A * (1.0 - E2) / den ** 1.5
    return RM, RN


def normal_gravity(lat, h):
    """WGS-84 normal gravity vector in NED (m/s^2), shape (..., 3).

    Down component: Somigliana on the ellipsoid with the second-order height expansion
    g(h) = g0 [1 - 2/a (1 + f + m - 2 f sin^2 L) h + 3 h^2 / a^2].
    North component: -8.08e-9 h sin 2L (curvature of the plumb line of the normal field).
    """
    lat = np.asarray(lat, float); h = np.asarray(h, float)
    s2 = np.sin(lat) ** 2
    g0 = G_EQ * (1.0 + K_SOM * s2) / np.sqrt(1.0 - E2 * s2)
    gD = g0 * (1.0 - 2.0 / A * (1.0 + F + M_RATIO - 2.0 * F * s2) * h + 3.0 * h**2 / A**2)
    gN = -8.08e-9 * h * np.sin(2.0 * lat)
    return np.stack((gN, np.zeros_like(gD), gD), axis=-1)


def earth_rate(lat):
    """Earth rotation rate in NED (rad/s), shape (..., 3)."""
    lat = np.asarray(lat, float)
    return OMEGA_IE * np.stack((np.cos(lat), np.zeros_like(lat), -np.sin(lat)), axis=-1)


def transport_rate(lat, h, vel):
    """Transport rate w_en^n (rad/s), shape (..., 3)."""
    RM, RN = radii(lat)
    vel = np.asarray(vel, float)
    vN, vE = vel[..., 0], vel[..., 1]
    return np.stack((vE / (RN + h), -vN / (RM + h), -vE * np.tan(lat) / (RN + h)), axis=-1)


class GravityDisturbance:
    """Smooth random gravity-disturbance field: deflection of the vertical and anomaly.

    Gaussian-covariance random field built from random Fourier features over a local
    tangent plane (x north, y east, metres from (lat0, lon0)):
        d(r) = sigma sqrt(2/N) sum cos(k_i . r + p_i),  k_i ~ N(0, I / L^2)
    It is evaluated in closed form at any position, so the truth simulation and an
    INS 'gravity map' can query the same field.

    Returned vector is the NED disturbance dg^n = [-g xi, -g eta, dg] (m/s^2), i.e. the
    amount the true gravity differs from normal gravity.
    """

    def __init__(self, lat0, lon0, sigma_dov_arcsec=3.0, sigma_anom_mgal=20.0,
                 corr_len=50e3, n_waves=96, seed=0):
        rng = np.random.default_rng(seed)
        self.lat0, self.lon0 = lat0, lon0
        RM, RN = radii(lat0)
        self.sx, self.sy = RM, RN * np.cos(lat0)
        sig = np.array([sigma_dov_arcsec * ARCSEC * G0, sigma_dov_arcsec * ARCSEC * G0,
                        sigma_anom_mgal * MGAL])
        self.k = rng.normal(0.0, 1.0 / corr_len, size=(3, n_waves, 2))
        self.p = rng.uniform(0.0, 2 * np.pi, size=(3, n_waves))
        self.amp = sig[:, None] * np.sqrt(2.0 / n_waves) * np.ones((3, n_waves))
        self.sigma = sig

    def ned(self, lat, lon):
        lat = np.asarray(lat, float); lon = np.asarray(lon, float)
        x = (lat - self.lat0) * self.sx
        y = (lon - self.lon0) * self.sy
        out = np.empty(lat.shape + (3,))
        for c in range(3):
            ph = (x[..., None] * self.k[c, :, 0] + y[..., None] * self.k[c, :, 1] + self.p[c])
            out[..., c] = np.cos(ph) @ self.amp[c]
        return out


class GravityModel:
    """Sum of normal gravity and any number of disturbance fields."""

    def __init__(self, fields=()):
        self.fields = list(fields)

    def __call__(self, lat, lon, h):
        g = normal_gravity(lat, h)
        for f in self.fields:
            g = g + f.ned(lat, lon)
        return g
