# SolarHeater

Monte Carlo ray-traced thermal simulation of a solar water heater: a bundle of
parallel water-carrying tubes with a field of flat-plate booster mirrors
arranged below them.

## Model

**Coordinates.** `x` transverse (across the bundle), `y` longitudinal (along
the tubes / flow direction), `z` vertical. Mirrors lie near `z = 0`; tube axes
at `z = tube_height`.

**Optics (full 3D, `raytrace.py`).** Rays are launched from a plane above the
system along the sun direction, sampled within the 4.65 mrad solar-disc cone.
Tubes are finite cylinders; mirrors are finite rectangular strips, each
individually tiltable about its long axis. Tube hits deposit
`absorptivity x weight` into a per-tube, per-axial-bin tally and reflect the
remainder specularly; mirror hits attenuate by the specular reflectivity.
Every watt is audited: `incident = absorbed + mirror_loss + escaped +
truncated` (verified to machine precision in the tests).

**Sun (`solar.py`).** Beam direction from two projected incidence angles:
transverse `theta_t` (x-z plane) and longitudinal `theta_l` (y-z plane),
plus DNI in W/m^2.

**Thermal (steady-state 1D, `thermal.py`).** Per tube,

```
mdot cp dT/dy = q'(y) - U pi D (T - T_amb)
```

with `q'(y)` the ray-traced absorbed flux (piecewise constant per bin) and `U`
an overall loss coefficient on the tube outer surface. The linear ODE is
integrated exactly segment by segment, so the solution has no axial
discretisation error beyond the flux binning.

## Parameters

| Parameter | Where | Meaning |
|---|---|---|
| `tube_diameter`, `tube_spacing`, `tube_length`, `tube_height`, `n_tubes` | `SolarHeaterGeometry` | tube bundle layout |
| `tube_absorptivity` | `SolarHeaterGeometry` | coating absorptance |
| `mirror_width`, `mirror_spacing`, `n_mirrors`, `mirror_tilts`, `mirror_reflectivity` | `SolarHeaterGeometry` | mirror field layout |
| `dni`, `theta_t`, `theta_l`, `half_angle` | `SunModel` | irradiance and incidence angles |
| `mdot_total`, `T_in`, `T_amb`, `U_loss`, `cp` | `ThermalModel` | flow and heat-loss parameters |

## Usage

```python
import numpy as np
from solar_heater import SolarHeaterGeometry, SunModel, RayTracer, ThermalModel

geom = SolarHeaterGeometry(
    n_tubes=5, tube_diameter=0.025, tube_spacing=0.10,
    tube_length=2.0, tube_height=0.15,
    n_mirrors=6, mirror_width=0.09, mirror_spacing=0.10,
    mirror_tilts=np.radians([8, 4, 1, -1, -4, -8]),
)
sun = SunModel(dni=900, theta_t=np.radians(15), theta_l=np.radians(10))

optics = RayTracer(geom, sun, seed=0).trace(n_rays=300_000)
print(optics.summary())

water = ThermalModel(mdot_total=0.01, T_in=25, U_loss=8).solve(optics)
print(water.summary())          # outlet temps, efficiencies
```

## Demos

Run from the repo root (plots land in `demos/output/`):

```
python demos/demo_raytrace.py        # optics + ray-path / flux-map plots
python demos/demo_thermal.py         # temperature profiles along tubes
python demos/demo_incidence_sweep.py # efficiency vs incidence angle
```

## Tests

```
python -m pytest tests/ -q
```

Covers intersection geometry, specular reflection, exact energy conservation,
the geometric shadow fraction at normal incidence, and the thermal model
against the analytic no-loss and stagnation limits.

## Notes and limitations

`optical_efficiency` is referenced to the launch window (footprint plus
margin), so it slightly understates efficiency relative to the net collector
aperture — use `RayTraceResult.absorbed_total` with
`geom.gross_aperture_area` for collector-referenced numbers. Tube reflections
are specular (reasonable for glassy/selective coatings); diffuse sky
irradiance, glazing, and conjugate convection inside the tube are not
modelled — `U_loss` lumps all thermal losses.
