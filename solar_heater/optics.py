"""Vectorized ray-surface intersection and reflection primitives.

All routines operate on batches of rays: origins ``o`` and unit directions
``d`` with shape (N, 3). Surfaces are finite y-aligned cylinders (tubes) and
finite rectangles (mirror strips). Returned hit distances are np.inf where
there is no valid hit.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-9


def reflect(d: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Specular reflection of directions d about unit normals n (both (N,3))."""
    return d - 2.0 * np.sum(d * n, axis=-1, keepdims=True) * n


def intersect_cylinders(
    o: np.ndarray,
    d: np.ndarray,
    centers_x: np.ndarray,
    center_z: float,
    radius: float,
    y0: float,
    y1: float,
) -> np.ndarray:
    """Nearest-hit distances to a set of finite cylinders with axes along y.

    Parameters
    ----------
    o, d : (N, 3) ray origins and unit directions
    centers_x : (M,) x positions of cylinder axes
    center_z : z of all axes
    radius : cylinder radius
    y0, y1 : axial extent

    Returns
    -------
    t : (N, M) hit distance, np.inf if missed. Both quadratic roots are
        examined so a ray may pass through the y-clipped near intersection
        and still register the far one.
    """
    ox = o[:, 0:1] - centers_x[None, :]          # (N, M)
    oz = o[:, 2:3] - center_z
    dx, dy, dz = d[:, 0:1], d[:, 1:2], d[:, 2:3]  # (N, 1)

    a = dx**2 + dz**2                             # (N, 1)
    b = 2.0 * (ox * dx + oz * dz)                 # (N, M)
    c = ox**2 + oz**2 - radius**2                 # (N, M)

    disc = b**2 - 4.0 * a * c
    sqrt_disc = np.sqrt(np.maximum(disc, 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        t_near = (-b - sqrt_disc) / (2.0 * a)
        t_far = (-b + sqrt_disc) / (2.0 * a)

    oy = o[:, 1:2]

    def _valid(t):
        y_hit = oy + t * dy
        ok = (disc > 0.0) & (t > EPS) & (y_hit >= y0) & (y_hit <= y1)
        ok &= np.isfinite(t)
        return np.where(ok, t, np.inf)

    return np.minimum(_valid(t_near), _valid(t_far))


def cylinder_normals(
    p: np.ndarray, centers_x: np.ndarray, center_z: float
) -> np.ndarray:
    """Outward unit normals at points p (N,3) on cylinders whose axis x
    coordinates are centers_x (N,) (one per point)."""
    n = np.zeros_like(p)
    n[:, 0] = p[:, 0] - centers_x
    n[:, 2] = p[:, 2] - center_z
    norm = np.linalg.norm(n, axis=1, keepdims=True)
    return n / np.maximum(norm, EPS)


def intersect_rectangles(
    o: np.ndarray,
    d: np.ndarray,
    centers: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    n: np.ndarray,
    half_width: float,
    length: float,
) -> np.ndarray:
    """Hit distances to a set of finite rectangles (mirror strips).

    Each rectangle m has centre ``centers[m]`` on its long axis midline,
    in-plane unit vectors ``u[m]`` (across width) and ``v[m]`` (along
    length, +y), and unit normal ``n[m]``. The strip spans
    local coords a in [-half_width, +half_width], b in [-length/2, +length/2]
    ... centred at the centre point.

    Returns
    -------
    t : (N, M) hit distance, np.inf if missed.
    """
    # broadcast: rays (N,1,3), surfaces (1,M,3)
    oc = centers[None, :, :] - o[:, None, :]            # (N, M, 3)
    denom = np.sum(d[:, None, :] * n[None, :, :], axis=2)  # (N, M)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.sum(oc * n[None, :, :], axis=2) / denom
    p = o[:, None, :] + t[..., None] * d[:, None, :]    # (N, M, 3)
    rel = p - centers[None, :, :]
    a = np.sum(rel * u[None, :, :], axis=2)
    b = np.sum(rel * v[None, :, :], axis=2)
    ok = (
        (np.abs(denom) > EPS)
        & (t > EPS)
        & (np.abs(a) <= half_width)
        & (np.abs(b) <= length / 2.0)
    )
    return np.where(ok, t, np.inf)
