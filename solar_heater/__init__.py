"""solar_heater: ray-traced thermal simulation of a tube-bundle solar water
heater with flat-plate booster mirrors below the tubes, and optionally a
cylindrical lenslet array in the cover plane.

Coordinate system
-----------------
x : transverse (across the tube bundle)
y : longitudinal (along the tubes, flow direction)
z : vertical (up). Mirrors lie near z = 0, tubes at z = tube_height.
"""

from .geometry import SolarHeaterGeometry
from .solar import SunModel, sun_direction
from .lens import LensArray
from .raytrace import RayTracer, RayTraceResult
from .thermal import ThermalModel, ThermalResult

__all__ = [
    "SolarHeaterGeometry",
    "SunModel",
    "sun_direction",
    "LensArray",
    "RayTracer",
    "RayTraceResult",
    "ThermalModel",
    "ThermalResult",
]

__version__ = "0.2.0"
