"""Sun model: beam direction from incidence angles, finite sun-disc cone.

Incidence is parametrised by two projected angles (common for linear
collectors):

* transverse angle  theta_t : projection of the sun vector onto the x-z
  plane, measured from vertical (+ve toward +x).
* longitudinal angle theta_l : projection onto the y-z plane, measured from
  vertical (+ve toward +y).

The (downward) propagation direction is the normalised vector
    d = ( tan(theta_t), tan(theta_l), -1 ) / |.|
so theta_t = theta_l = 0 gives sun at zenith, d = (0, 0, -1).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

SUN_HALF_ANGLE = 4.65e-3  # radians, angular radius of the solar disc


def sun_direction(theta_t: float, theta_l: float = 0.0) -> np.ndarray:
    """Unit propagation direction (pointing downward) for given projected
    incidence angles [rad]."""
    if abs(theta_t) >= np.pi / 2 or abs(theta_l) >= np.pi / 2:
        raise ValueError("incidence angles must be < 90 deg")
    d = np.array([np.tan(theta_t), np.tan(theta_l), -1.0])
    return d / np.linalg.norm(d)


@dataclass
class SunModel:
    """Direct-beam sun.

    Parameters
    ----------
    dni : direct normal irradiance [W/m^2]
    theta_t, theta_l : projected incidence angles [rad]
    half_angle : angular radius of the sun disc [rad]; 0 for a perfectly
        collimated beam.
    """

    dni: float = 900.0
    theta_t: float = 0.0
    theta_l: float = 0.0
    half_angle: float = SUN_HALF_ANGLE

    @property
    def direction(self) -> np.ndarray:
        return sun_direction(self.theta_t, self.theta_l)

    def sample_directions(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """(n, 3) ray directions: central beam perturbed uniformly within the
        sun-disc cone (pillbox model)."""
        d0 = self.direction
        if self.half_angle <= 0.0:
            return np.tile(d0, (n, 1))
        # orthonormal basis perpendicular to d0
        a = np.array([1.0, 0.0, 0.0])
        if abs(d0[0]) > 0.9:
            a = np.array([0.0, 1.0, 0.0])
        e1 = np.cross(d0, a)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(d0, e1)
        # uniform over the disc (pillbox sun shape)
        r = self.half_angle * np.sqrt(rng.random(n))
        phi = 2 * np.pi * rng.random(n)
        dirs = (
            d0[None, :]
            + r[:, None] * (np.cos(phi)[:, None] * e1 + np.sin(phi)[:, None] * e2)
        )
        return dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
