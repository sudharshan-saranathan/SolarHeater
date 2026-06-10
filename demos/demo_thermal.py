"""Demo 2: ray-trace then solve the steady-state water temperature."""

import sys, os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from solar_heater import SolarHeaterGeometry, SunModel, RayTracer, ThermalModel
from solar_heater.visualize import plot_temperature_profiles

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
        mirror_tilts=np.radians([8, 4, 1, -1, -4, -8]),
    )
    sun = SunModel(dni=900.0, theta_t=0.0, theta_l=np.radians(15))

    result = RayTracer(geom, sun, seed=7).trace(n_rays=300_000)
    print(result.summary())
    print()

    thermal = ThermalModel(
        mdot_total=0.010,   # 10 g/s total -> 2 g/s per tube (thermosiphon-ish)
        T_in=25.0,
        T_amb=25.0,
        U_loss=8.0,         # bare tube, modest wind
    )
    tres = thermal.solve(result)
    print(tres.summary())

    plot_temperature_profiles(
        tres, fname=os.path.join(OUT, "temperature_profiles.png")
    )
    print(f"\nplot written to {OUT}/")


if __name__ == "__main__":
    main()
