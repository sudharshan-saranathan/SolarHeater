"""Demo 5: cylindrical lenslet array in the cover glass.

One lenslet per tube (pitch = tube pitch) focuses the beam onto the tube
lines. Acceptance half-angle ~ atan(D/2 / f): short focal lengths buy
angular tolerance at the cost of steeper lens curvature. Produces the
efficiency-vs-angle comparison and a cross-section showing the focusing.
"""

import sys, os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from solar_heater import SolarHeaterGeometry, SunModel, RayTracer, LensArray
from solar_heater.visualize import plot_cross_section
import matplotlib.pyplot as plt

OUT = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUT, exist_ok=True)

F_DESIGN = 0.04   # 40 mm focal length: acceptance ~ +-17 deg


def build():
    geom = SolarHeaterGeometry(
        n_tubes=6, tube_diameter=0.025, tube_spacing=0.10, tube_length=2.0,
        tube_height=0.15, n_mirrors=6, mirror_width=0.09, mirror_spacing=0.10,
        mirror_tilts=0.0)
    lens = LensArray.over_tubes(geom, focal_length=F_DESIGN)
    return geom, lens


def main():
    geom, lens = build()
    A = 6 * geom.tube_spacing * geom.tube_length   # lens-array aperture

    angles = np.arange(0, 31, 2.5)
    eff_lens, eff_bare = [], []
    for at in angles:
        sun = SunModel(dni=900, theta_t=np.radians(at))
        eff_lens.append(RayTracer(geom, sun, lens=lens, seed=5)
                        .trace(80_000).gross_efficiency(A))
        eff_bare.append(RayTracer(geom, sun, seed=5)
                        .trace(80_000).gross_efficiency(A))
        print(f"theta_t={at:5.1f}  lens={eff_lens[-1]:.3f}  bare={eff_bare[-1]:.3f}")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(angles, eff_lens, "o-", label=f"lenslet array (f={F_DESIGN*1e3:.0f} mm)")
    ax.plot(angles, eff_bare, "s-", label="no lens (tubes + mirrors)")
    ax.axhline(0.7, color="r", ls="--", lw=0.8, label="70% target")
    ax.set_xlabel("transverse incidence angle [deg]")
    ax.set_ylabel("gross-aperture optical efficiency")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig(os.path.join(OUT, "lens_efficiency.png"), dpi=150,
                bbox_inches="tight")

    # cross-sections with traced rays, on-axis and off-axis
    for tag, at in [("normal", 0.0), ("offaxis", 10.0)]:
        sun = SunModel(dni=900, theta_t=np.radians(at))
        res = RayTracer(geom, sun, lens=lens, seed=8).trace(
            30_000, record_paths=250)
        fig = plot_cross_section(res, max_rays=250)
        ax = fig.axes[0]
        ax.axhline(lens.z, color="#378ADD", lw=2, alpha=0.6)
        ax.set_ylim(-0.05, lens.z + 0.1)
        fig.savefig(os.path.join(OUT, f"lens_rays_{tag}.png"), dpi=150,
                    bbox_inches="tight")
    print(f"\nplots written to {OUT}/")


if __name__ == "__main__":
    main()
