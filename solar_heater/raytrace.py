"""Full-3D Monte Carlo ray tracer for the tube-bundle + mirror-field system,
optionally with a cylindrical lenslet array in the cover plane.

Rays are launched from above, travel along the (cone-sampled) sun direction,
refract through the lens array (if present), and bounce specularly between
mirror strips and tube surfaces. Tube hits deposit ``absorptivity * weight``
into a per-tube, per-axial-segment tally; the remainder reflects specularly.
Mirror hits attenuate by the mirror reflectivity; lens crossings attenuate
by the lens transmission and deflect by the thin-lens rule.

Energy audit: incident = absorbed + mirror_loss + lens_loss + escaped
+ truncated.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from .geometry import SolarHeaterGeometry
from .solar import SunModel
from . import optics


@dataclass
class RayTraceResult:
    geom: SolarHeaterGeometry
    sun: SunModel
    n_rays: int
    y_edges: np.ndarray                 # (n_bins+1,) axial bin edges [m]
    absorbed_per_bin: np.ndarray        # (n_tubes, n_bins) [W]
    incident_power: float               # beam power through launch aperture [W]
    mirror_loss: float                  # absorbed by imperfect mirrors [W]
    escaped: float                      # left the system [W]
    truncated: float                    # residual weight at cutoff [W]
    direct_absorbed: float              # absorbed on first surface hit [W]
    lens_loss: float = 0.0              # absorbed/reflected by the lens [W]
    paths: list = field(default_factory=list)  # sample ray polylines

    # ------------------------------------------------------------------ #
    @property
    def absorbed_per_tube(self) -> np.ndarray:
        return self.absorbed_per_bin.sum(axis=1)

    @property
    def absorbed_total(self) -> float:
        return float(self.absorbed_per_bin.sum())

    @property
    def optical_efficiency(self) -> float:
        """Absorbed power / beam power through the (margin-padded) launch
        window. For design comparisons prefer gross_efficiency()."""
        return self.absorbed_total / self.incident_power

    def gross_efficiency(self, aperture_area: float | None = None) -> float:
        """Absorbed power / beam power through the gross collector aperture
        (defaults to geom.gross_aperture_area). Aperture-referenced, so it
        does not depend on the launch-window margin."""
        A = aperture_area if aperture_area is not None \
            else self.geom.gross_aperture_area
        cos_z = abs(self.sun.direction[2])
        return self.absorbed_total / (self.sun.dni * A * cos_z)

    @property
    def linear_flux(self) -> np.ndarray:
        """(n_tubes, n_bins) absorbed power per unit tube length [W/m]."""
        dy = np.diff(self.y_edges)
        return self.absorbed_per_bin / dy[None, :]

    def energy_balance_error(self) -> float:
        out = (self.absorbed_total + self.mirror_loss + self.lens_loss
               + self.escaped + self.truncated)
        return abs(out - self.incident_power) / self.incident_power

    def summary(self) -> str:
        P = self.incident_power
        lines = [
            f"rays: {self.n_rays:,}   incident beam power: {P:,.1f} W",
            f"absorbed by tubes : {self.absorbed_total:8.1f} W "
            f"({100 * self.absorbed_total / P:5.1f} %)",
            f"  - on first hit  : {self.direct_absorbed:8.1f} W",
            f"mirror absorption : {self.mirror_loss:8.1f} W "
            f"({100 * self.mirror_loss / P:5.1f} %)",
            f"lens losses       : {self.lens_loss:8.1f} W "
            f"({100 * self.lens_loss / P:5.1f} %)",
            f"escaped           : {self.escaped:8.1f} W "
            f"({100 * self.escaped / P:5.1f} %)",
            f"energy balance err: {self.energy_balance_error():.2e}",
        ]
        per_tube = ", ".join(f"{p:.1f}" for p in self.absorbed_per_tube)
        lines.append(f"per-tube absorbed [W]: [{per_tube}]")
        return "\n".join(lines)


class RayTracer:
    def __init__(
        self,
        geom: SolarHeaterGeometry,
        sun: SunModel,
        lens=None,
        max_bounces: int = 12,
        weight_cutoff: float = 1e-4,
        n_axial_bins: int = 40,
        seed: int | None = 0,
    ):
        self.geom = geom
        self.sun = sun
        self.lens = lens
        self.max_bounces = max_bounces
        self.weight_cutoff = weight_cutoff
        self.n_axial_bins = n_axial_bins
        self.rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------ #
    def _launch(self, n_rays: int):
        """Sample ray origins on a horizontal plane above the system; see
        docs/MODEL.md section 3 for the power normalisation."""
        g, sun = self.geom, self.sun
        d0 = sun.direction
        z_sys = g.z_top if self.lens is None else max(g.z_top, self.lens.z)
        z_launch = z_sys * 1.5 + 0.05
        margin = max(2 * g.tube_diameter, 0.02)

        shift_x = z_launch * abs(d0[0] / d0[2])
        shift_y = z_launch * abs(d0[1] / d0[2])
        x0, x1 = g.footprint_x
        if self.lens is not None:
            x0, x1 = min(x0, self.lens.x_min), max(x1, self.lens.x_max)
        x0 -= margin + shift_x
        x1 += margin + shift_x
        y0 = -margin - shift_y
        y1 = max(g.tube_length, g.mirror_length) + margin + shift_y
        area = (x1 - x0) * (y1 - y0)

        targets = np.empty((n_rays, 3))
        targets[:, 0] = self.rng.uniform(x0, x1, n_rays)
        targets[:, 1] = self.rng.uniform(y0, y1, n_rays)
        targets[:, 2] = 0.0

        dirs = sun.sample_directions(n_rays, self.rng)
        s = z_launch / -d0[2]
        origins = targets - s * d0

        cos_z = abs(d0[2])
        total_power = sun.dni * area * cos_z
        return origins, dirs, total_power / n_rays, total_power

    # ------------------------------------------------------------------ #
    def trace(self, n_rays: int = 200_000, record_paths: int = 0) -> RayTraceResult:
        g = self.geom
        lens = self.lens
        o, d, p_ray, P_total = self._launch(n_rays)
        w = np.full(n_rays, p_ray)
        alive = np.ones(n_rays, dtype=bool)
        first_hit = np.ones(n_rays, dtype=bool)   # no tube/mirror hit yet

        n_bins = self.n_axial_bins
        y_edges = np.linspace(0.0, g.tube_length, n_bins + 1)
        absorbed = np.zeros((g.n_tubes, n_bins))
        mirror_loss = 0.0
        lens_loss = 0.0
        escaped = 0.0
        direct_absorbed = 0.0
        truncated = 0.0

        centers, mu, mv, mn = g.mirror_frames()
        n_tubes, n_mirrors = g.n_tubes, g.n_mirrors
        i_lens = n_tubes + n_mirrors              # lens column index

        rec = min(record_paths, n_rays)
        paths = [[o[i].copy()] for i in range(rec)]
        path_alive = np.zeros(n_rays, dtype=bool)
        path_alive[:rec] = True

        # lens crossings count as interactions; allow extra steps for them
        max_steps = self.max_bounces if lens is None else self.max_bounces + 4

        for _ in range(max_steps):
            idx = np.flatnonzero(alive)
            if idx.size == 0:
                break
            oa, da = o[idx], d[idx]

            t_tube = optics.intersect_cylinders(
                oa, da, g.tube_centers_x, g.tube_height, g.tube_radius,
                0.0, g.tube_length,
            )
            t_mir = optics.intersect_rectangles(
                oa, da, centers, mu, mv, mn, g.mirror_width / 2, g.mirror_length,
            )
            cols = [t_tube, t_mir]
            if lens is not None:
                cols.append(lens.intersect(oa, da)[:, None])
            t_all = np.concatenate(cols, axis=1)
            hit_surf = np.argmin(t_all, axis=1)
            t_hit = t_all[np.arange(idx.size), hit_surf]
            no_hit = ~np.isfinite(t_hit)

            esc = idx[no_hit]
            escaped += w[esc].sum()
            alive[esc] = False
            for i in esc[path_alive[esc]]:
                paths[i].append(o[i] + 1.0 * d[i])
                path_alive[i] = False

            hit = ~no_hit
            ih = idx[hit]
            ph = o[ih] + t_hit[hit, None] * d[ih]
            surf = hit_surf[hit]

            for i_local, i_glob in enumerate(ih):
                if path_alive[i_glob]:
                    paths[i_glob].append(ph[i_local].copy())

            # --- tube hits ------------------------------------------------
            is_tube = surf < n_tubes
            if np.any(is_tube):
                it = ih[is_tube]
                pt = ph[is_tube]
                tube_id = surf[is_tube]
                dep = g.tube_absorptivity * w[it]
                ybin = np.clip(
                    np.searchsorted(y_edges, pt[:, 1], side="right") - 1,
                    0, n_bins - 1,
                )
                np.add.at(absorbed, (tube_id, ybin), dep)
                direct_absorbed += dep[first_hit[it]].sum()
                w[it] *= 1.0 - g.tube_absorptivity
                nrm = optics.cylinder_normals(
                    pt, g.tube_centers_x[tube_id], g.tube_height
                )
                d[it] = optics.reflect(d[it], nrm)
                o[it] = pt + 1e-7 * d[it]
                first_hit[it] = False

            # --- mirror hits ----------------------------------------------
            is_mir = (surf >= n_tubes) & (surf < i_lens)
            if np.any(is_mir):
                im = ih[is_mir]
                pm = ph[is_mir]
                mid = surf[is_mir] - n_tubes
                mirror_loss += ((1.0 - g.mirror_reflectivity) * w[im]).sum()
                w[im] *= g.mirror_reflectivity
                d[im] = optics.reflect(d[im], mn[mid])
                o[im] = pm + 1e-7 * d[im]
                first_hit[im] = False

            # --- lens crossings -------------------------------------------
            if lens is not None:
                is_len = surf == i_lens
                if np.any(is_len):
                    il = ih[is_len]
                    pl = ph[is_len]
                    lens_loss += ((1.0 - lens.transmission) * w[il]).sum()
                    w[il] *= lens.transmission
                    d[il] = lens.refract(pl, d[il])
                    o[il] = pl + 1e-7 * d[il]

            dead = alive & (w < self.weight_cutoff * p_ray)
            truncated += w[dead].sum()
            alive &= ~dead

        truncated += w[alive].sum()
        for i in np.flatnonzero(path_alive & alive):
            paths[i].append(o[i] + 0.3 * d[i])

        return RayTraceResult(
            geom=g,
            sun=self.sun,
            n_rays=n_rays,
            y_edges=y_edges,
            absorbed_per_bin=absorbed,
            incident_power=P_total,
            mirror_loss=float(mirror_loss),
            escaped=float(escaped),
            truncated=float(truncated),
            direct_absorbed=float(direct_absorbed),
            lens_loss=float(lens_loss),
            paths=[np.array(p) for p in paths],
        )
