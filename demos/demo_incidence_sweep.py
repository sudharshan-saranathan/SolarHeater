"""Demo 3: sweep the transverse incidence angle and plot the efficiency
curve (incidence-angle modifier of the collector)."""

import sys, os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from solar_heater import SolarHeaterGeometry, SunModel, RayTracer, ThermalModel
from solar_heater.visualize import plot_efficiency_curve

OUT = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUT, exist_ok=True)


def main():
    geom = SolarHeaterGeometry(
        n_tubes=5, tube_diameter=0.025, tube_spacing=0.10, tube_length=2.0,
        tube_height=0.15, n_mirrors=6, mirror_width=0.09, mirror_spacing=0.10,
        mirror_tilts=np.radians([8, 4, 1, -1, -4, -8]),
    )
    thermal = ThermalModel(mdot_total=0.010, T_in=25.0, T_amb=25.0, U_loss=8.0)

    angles = np.arange(0, 61, 10)
    opt_eff, th_eff = [], []
    for a in angles:
        sun = SunModel(dni=900.0, theta_t=np.radians(a))
        res = RayTracer(geom, sun, seed=1).trace(n_rays=150_000)
        tres = thermal.solve(res)
        opt_eff.append(res.optical_efficiency)
        th_eff.append(tres.thermal_efficiency)
        print(
            f"theta_t={a:3d} deg  optical={res.optical_efficiency:.3f}  "
            f"thermal={tres.thermal_efficiency:.3f}  "
            f"T_out(mean)={tres.T_out.mean():.1f} degC"
        )

    plot_efficiency_curve(
        angles, opt_eff, th_eff, fname=os.path.join(OUT, "efficiency_vs_angle.png")
    )
    print(f"\nplot written to {OUT}/")


if __name__ == "__main__":
    main()
