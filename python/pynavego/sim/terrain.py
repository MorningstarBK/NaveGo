"""Synthetic terrain (digital elevation model) for radar-altimeter simulation and TRN aiding.

Height above the ellipsoid is a smooth sum of 2-D sinusoids over a local NED plane centred
on an anchor point; `height_ll` / `grad_ll` take geodetic lat/lon so the same object serves
as the "true terrain" in the simulator and as the onboard DEM in the filter.
"""
from dataclasses import dataclass, field

import numpy as np

from ..earth import radius

# (amplitude m, wavelength m, heading deg, phase rad)
TERRAIN_PRESET = ((25.0, 1800.0, 20.0, 0.3), (12.0, 700.0, 110.0, 1.1),
                  (6.0, 320.0, 65.0, 2.0), (3.0, 150.0, 160.0, 0.7))


@dataclass
class Terrain:
    anchor: tuple                       # (lat0, lon0) rad
    base: float = 0.0                   # mean terrain height (m)
    waves: tuple = TERRAIN_PRESET
    bias: float = 0.0                   # constant offset (use to model a biased DEM)
    _k: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        w = np.array(self.waves, float)
        self._amp, self._ph = w[:, 0], w[:, 3]
        ang = np.deg2rad(w[:, 2])
        self._k = (2 * np.pi / w[:, 1])[:, None] * np.column_stack((np.cos(ang), np.sin(ang)))
        RM, RN = radius(self.anchor[0])
        self._sN, self._sE = RM, RN * np.cos(self.anchor[0])

    # --- local NED plane ------------------------------------------------------------------
    def ne(self, lat, lon):
        return ((np.asarray(lat) - self.anchor[0]) * self._sN,
                (np.asarray(lon) - self.anchor[1]) * self._sE)

    def height(self, n, e):
        arg = np.multiply.outer(np.asarray(n), self._k[:, 0]) + np.multiply.outer(np.asarray(e), self._k[:, 1])
        return self.base + self.bias + np.sum(self._amp * np.sin(arg + self._ph), axis=-1)

    def grad(self, n, e):
        """(dT/dN, dT/dE)."""
        arg = np.multiply.outer(np.asarray(n), self._k[:, 0]) + np.multiply.outer(np.asarray(e), self._k[:, 1])
        c = self._amp * np.cos(arg + self._ph)
        return np.sum(c * self._k[:, 0], axis=-1), np.sum(c * self._k[:, 1], axis=-1)

    # --- geodetic convenience ---------------------------------------------------------------
    def height_ll(self, lat, lon):
        return self.height(*self.ne(lat, lon))

    def grad_ll(self, lat, lon):
        return self.grad(*self.ne(lat, lon))

    def with_bias(self, bias):
        return Terrain(self.anchor, self.base, self.waves, bias)
