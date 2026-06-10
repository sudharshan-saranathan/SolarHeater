"""Demo 4: 2D sweep over transverse and longitudinal incidence angles
(solar transit map). Produces efficiency heatmaps over the incidence plane.

The system is mirror-symmetric in both +-theta_t (symmetric V mirror tilts)
and +-theta_l, so the [0, 60] x [0, 60] quadrant characterises the full
transit. Results are saved to output/transit_sweep.npz for reuse.
"""

import sys, os, time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from solar_heater import SolarHeaterGeometry, SunModel, RayTracer, ThermalModel
from solar_heater.visualize import plot_efficiency_heatmap

OUT = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUT, exist_ok=True)


def main(n_rays=80_000, step_deg=7.5, max_angle=60.0):
    geom = SolarHeaterGeometry(
        n_tubes=5, tube_diameter=0.025, tube_spacing=0.10, tube_length=2.0,
        tube_height=0.15, n_mirrors=6, mirror_width=0.09, mirror_spacing=0.10,
        mirror_tilts=np.radians([8, 4, 1, -1, -4, -8]),
    )
    thermal = ThermalModel(mdot_total=0.010, T_in=25.0, T_amb=25.0, U_loss=8.0)

    angles = np.arange(0.0, max_angle + 1e-9, step_deg)
    Nt = Nl = len(angles)
    opt = np.zeros((Nl, Nt))   # rows = theta_l, cols = theta_t
    th = np.zeros((Nl, Nt))

    t0 = time.time()
    for i, al in enumerate(angles):
        for j, at in enumerate(angles):
            sun = SunModel(dni=900.0, theta_t=np.radians(at),
                           theta_l=np.radians(al))
            res = RayTracer(geom, sun, seed=100 + 17 * i + j).trace(n_rays)
            opt[i, j] = res.optical_efficiency
            th[i, j] = thermal.solve(res).thermal_efficiency
        print(f"theta_l={al:5.1f} deg done  ({time.time() - t0:5.1f} s)")

    np.savez(os.path.join(OUT, "transit_sweep.npz"),
             angles_deg=angles, optical=opt, thermal=th)
    plot_efficiency_heatmap(
        angles, angles, opt, th,
        fname=os.path.join(OUT, "transit_heatmap.png"),
    )
    print(f"\nbest: opt={opt.max():.3f} at "
          f"theta_t={angles[opt.max(0).argmax()]:.1f}, "
          f"theta_l={angles[opt.max(1).argmax()]:.1f} deg")
    print(f"plot written to {OUT}/transit_heatmap.png")


if __name__ == "__main__":
    main()
