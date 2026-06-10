"""Demo 1: ray-trace the default system and visualise the optics."""

import sys, os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from solar_heater import SolarHeaterGeometry, SunModel, RayTracer
from solar_heater.visualize import plot_cross_section, plot_flux_map

OUT = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUT, exist_ok=True)


def main():
    geom = SolarHeaterGeometry(
        n_tubes=5,
        tube_diameter=0.025,
        tube_spacing=0.10,
        tube_length=2.0,
        tube_height=0.15,
        n_mirrors=6,
        mirror_width=0.09,
        mirror_spacing=0.10,
        # alternating gentle V-tilts to throw light back up at the tubes
        mirror_tilts=np.radians([8, 4, 1, -1, -4, -8]),
    )
    print(geom.describe())

    sun = SunModel(dni=900.0, theta_t=np.radians(15), theta_l=np.radians(10))
    tracer = RayTracer(geom, sun, seed=42)
    result = tracer.trace(n_rays=300_000, record_paths=200)

    print()
    print(result.summary())

    plot_cross_section(result, fname=os.path.join(OUT, "rays_cross_section.png"))
    plot_flux_map(result, fname=os.path.join(OUT, "flux_map.png"))
    print(f"\nplots written to {OUT}/")


if __name__ == "__main__":
    main()
