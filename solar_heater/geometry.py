"""System geometry: a bundle of parallel horizontal tubes with flat-plate
booster mirrors arranged in a plane below them.

All lengths in metres, angles in radians unless noted otherwise.

Layout (cross-section, looking along +y):

        o   o   o   o   o      <- tubes (circles), axes along y, z = tube_height
      =====  =====  =====      <- flat mirror strips (width mirror_width),
                                  centre-to-centre pitch mirror_spacing,
                                  each tiltable about its own y-axis.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np


@dataclass
class SolarHeaterGeometry:
    # --- tubes -----------------------------------------------------------
    n_tubes: int = 5
    tube_diameter: float = 0.025        # outer diameter [m]
    tube_spacing: float = 0.10          # centre-to-centre pitch [m]
    tube_length: float = 2.0            # [m], tubes run y in [0, L]
    tube_height: float = 0.15           # height of tube axes above mirror plane [m]
    tube_absorptivity: float = 0.92     # absorptance of tube surface coating

    # --- mirrors ---------------------------------------------------------
    n_mirrors: int = 6
    mirror_width: float = 0.09          # strip width [m]
    mirror_spacing: float = 0.10        # centre-to-centre pitch [m]
    mirror_length: float = 2.0          # along y [m]
    mirror_tilts: np.ndarray | float = 0.0  # tilt about y-axis per mirror [rad];
                                            # scalar applies to all. +ve tilts the
                                            # +x edge upward.
    mirror_reflectivity: float = 0.90   # specular reflectance

    # derived, filled in __post_init__
    tube_centers_x: np.ndarray = field(init=False)
    mirror_centers_x: np.ndarray = field(init=False)
    _mirror_tilt_arr: np.ndarray = field(init=False)

    def __post_init__(self):
        self.validate()
        # both arrays centred on x = 0
        self.tube_centers_x = (
            (np.arange(self.n_tubes) - (self.n_tubes - 1) / 2) * self.tube_spacing
        )
        self.mirror_centers_x = (
            (np.arange(self.n_mirrors) - (self.n_mirrors - 1) / 2)
            * self.mirror_spacing
        )
        tilts = np.asarray(self.mirror_tilts, dtype=float)
        if tilts.ndim == 0:
            tilts = np.full(self.n_mirrors, float(tilts))
        if tilts.shape != (self.n_mirrors,):
            raise ValueError(
                f"mirror_tilts must be scalar or length {self.n_mirrors}"
            )
        self._mirror_tilt_arr = tilts

    # ------------------------------------------------------------------ #
    def validate(self):
        if self.tube_diameter <= 0 or self.tube_length <= 0:
            raise ValueError("tube dimensions must be positive")
        if self.n_tubes >= 2 and self.tube_spacing < self.tube_diameter:
            raise ValueError("tube_spacing < tube_diameter: tubes overlap")
        if self.tube_height <= self.tube_diameter / 2:
            raise ValueError("tube_height must exceed tube radius")
        if self.n_mirrors >= 2 and self.mirror_spacing < self.mirror_width * 0.999:
            raise ValueError("mirror_spacing < mirror_width: mirrors overlap")

    # ------------------------------------------------------------------ #
    @property
    def tube_radius(self) -> float:
        return self.tube_diameter / 2

    @property
    def mirror_tilt_array(self) -> np.ndarray:
        return self._mirror_tilt_arr

    @property
    def footprint_x(self) -> tuple[float, float]:
        """Transverse extent (x_min, x_max) of tubes + mirrors."""
        xs = [
            self.tube_centers_x[0] - self.tube_radius,
            self.tube_centers_x[-1] + self.tube_radius,
            self.mirror_centers_x[0] - self.mirror_width / 2,
            self.mirror_centers_x[-1] + self.mirror_width / 2,
        ]
        return min(xs), max(xs)

    @property
    def aperture_width(self) -> float:
        x0, x1 = self.footprint_x
        return x1 - x0

    @property
    def gross_aperture_area(self) -> float:
        """Gross collector aperture: footprint width x tube length [m^2]."""
        return self.aperture_width * self.tube_length

    @property
    def z_top(self) -> float:
        return self.tube_height + self.tube_radius

    # ------------------------------------------------------------------ #
    def mirror_frames(self):
        """Per-mirror orthonormal frame.

        Returns
        -------
        centers : (M, 3) mirror centre points (z = 0 at the centre line,
                  y = mirror_length / 2)
        u       : (M, 3) unit vector across the width (tilted in x-z plane)
        v       : (M, 3) unit vector along the length (+y)
        n       : (M, 3) unit normal (points up for zero tilt)
        """
        M = self.n_mirrors
        t = self._mirror_tilt_arr
        centers = np.zeros((M, 3))
        centers[:, 0] = self.mirror_centers_x
        centers[:, 1] = self.mirror_length / 2.0
        u = np.stack([np.cos(t), np.zeros(M), np.sin(t)], axis=1)
        v = np.tile(np.array([0.0, 1.0, 0.0]), (M, 1))
        n = np.stack([-np.sin(t), np.zeros(M), np.cos(t)], axis=1)
        return centers, u, v, n

    def describe(self) -> str:
        x0, x1 = self.footprint_x
        return (
            f"{self.n_tubes} tubes  D={self.tube_diameter*1e3:.1f} mm, "
            f"pitch={self.tube_spacing*1e3:.0f} mm, L={self.tube_length:.2f} m, "
            f"h={self.tube_height*1e3:.0f} mm | "
            f"{self.n_mirrors} mirrors  w={self.mirror_width*1e3:.0f} mm, "
            f"pitch={self.mirror_spacing*1e3:.0f} mm | "
            f"aperture {x1 - x0:.3f} m x {self.tube_length:.2f} m"
        )
