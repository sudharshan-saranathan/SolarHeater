"""Cylindrical lenslet array embedded in the cover glass.

Modelled as an ideal thin-lens plane at height ``z``: each lenslet is a
cylindrical lens with axis along y, width ``pitch``, focal length ``f``.
A ray crossing the plane at transverse offset u from its lenslet's centre
line has its projected transverse slope changed by the paraxial rule

    tan(theta_x_out) = tan(theta_x_in) - u / f                  (L1)

(so a collimated normal beam converges to a focal line a distance f below
the plane). The y-slope is unaffected: a cylindrical lens does not focus
along its axis, which preserves performance under longitudinal incidence.
Transmission tau lumps Fresnel reflection and bulk absorption; the lost
fraction (1 - tau) is tallied separately in the energy audit.

The same deflection rule is applied to rays crossing in either direction
(an ideal thin lens is symmetric), e.g. light reflected back up by the
mirrors refracts again on the way out.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np


@dataclass
class LensArray:
    z: float                    # height of the lens plane [m]
    focal_length: float         # lenslet focal length [m]
    pitch: float                # lenslet width [m]
    centers_x: np.ndarray       # (K,) lenslet centre lines
    length: float               # extent along y [m], spans [0, length]
    transmission: float = 0.92  # tau

    x_min: float = field(init=False)
    x_max: float = field(init=False)

    def __post_init__(self):
        self.centers_x = np.asarray(self.centers_x, dtype=float)
        if self.focal_length <= 0 or self.pitch <= 0:
            raise ValueError("focal_length and pitch must be positive")
        self.x_min = self.centers_x.min() - self.pitch / 2
        self.x_max = self.centers_x.max() + self.pitch / 2

    @classmethod
    def over_tubes(cls, geom, focal_length, transmission=0.92, margin_pairs=0):
        """One lenslet centred above each tube (pitch = tube pitch), plane
        placed focal_length above the tube axes so foci land on the tubes."""
        return cls(
            z=geom.tube_height + focal_length,
            focal_length=focal_length,
            pitch=geom.tube_spacing,
            centers_x=geom.tube_centers_x.copy(),
            length=geom.tube_length,
            transmission=transmission,
        )

    # ------------------------------------------------------------------ #
    def intersect(self, o: np.ndarray, d: np.ndarray) -> np.ndarray:
        """(N,) distance to the lens plane, inf where missed (outside the
        array extent, travelling parallel, or behind the origin)."""
        EPS = 1e-9
        dz = d[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (self.z - o[:, 2]) / dz
        x = o[:, 0] + t * d[:, 0]
        y = o[:, 1] + t * d[:, 1]
        ok = (
            (np.abs(dz) > EPS) & (t > EPS)
            & (x >= self.x_min) & (x <= self.x_max)
            & (y >= 0.0) & (y <= self.length)
        )
        return np.where(ok, t, np.inf)

    def refract(self, p: np.ndarray, d: np.ndarray) -> np.ndarray:
        """Apply (L1) at hit points p to directions d; returns new unit
        directions. Vectorised; both crossing directions handled."""
        ix = np.argmin(np.abs(p[:, 0:1] - self.centers_x[None, :]), axis=1)
        u = p[:, 0] - self.centers_x[ix]
        dz_mag = np.abs(d[:, 2])
        d_new = d.copy()
        d_new[:, 0] = d[:, 0] - (u / self.focal_length) * dz_mag
        return d_new / np.linalg.norm(d_new, axis=1, keepdims=True)
