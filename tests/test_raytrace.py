import sys, os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from solar_heater import SolarHeaterGeometry, SunModel, RayTracer


def default_geom(**kw):
    base = dict(
        n_tubes=3, tube_diameter=0.025, tube_spacing=0.10, tube_length=1.0,
        tube_height=0.15, n_mirrors=4, mirror_width=0.09, mirror_spacing=0.10,
        mirror_length=1.0,
    )
    base.update(kw)
    return SolarHeaterGeometry(**base)


def test_energy_conservation():
    geom = default_geom()
    sun = SunModel(dni=1000.0, theta_t=np.radians(20), theta_l=np.radians(10))
    res = RayTracer(geom, sun, seed=3).trace(n_rays=50_000)
    assert res.energy_balance_error() < 1e-10


def test_normal_incidence_direct_hit_fraction():
    """At normal incidence with perfectly absorbing tubes and no mirrors
    (reflectivity 0), absorbed/incident ~= tube shadow fraction of aperture."""
    geom = default_geom(tube_absorptivity=1.0, mirror_reflectivity=0.0)
    sun = SunModel(dni=1000.0, theta_t=0.0, theta_l=0.0, half_angle=0.0)
    tracer = RayTracer(geom, sun, seed=5)
    res = tracer.trace(n_rays=200_000)
    # geometric shadow of 3 tubes on the launch window
    o, d, p_ray, P = tracer._launch(10)
    # recompute the launch-window area exactly as _launch does
    g = geom
    z_launch = g.z_top * 1.5 + 0.05
    margin = max(2 * g.tube_diameter, 0.02)
    x0, x1 = g.footprint_x
    width = (x1 - x0) + 2 * margin
    length = max(g.tube_length, g.mirror_length) + 2 * margin
    shadow_frac = (g.n_tubes * g.tube_diameter * g.tube_length) / (width * length)
    assert abs(res.optical_efficiency - shadow_frac) / shadow_frac < 0.03


def test_mirrors_increase_absorption():
    geom_mirror = default_geom(mirror_reflectivity=0.95)
    geom_dark = default_geom(mirror_reflectivity=0.0)
    sun = SunModel(dni=1000.0, theta_t=np.radians(10))
    a1 = RayTracer(geom_mirror, sun, seed=1).trace(50_000).absorbed_total
    a0 = RayTracer(geom_dark, sun, seed=1).trace(50_000).absorbed_total
    assert a1 > a0 * 1.2  # mirrors must contribute noticeably


def test_longitudinal_tilt_reduces_absorption():
    geom = default_geom()
    r0 = RayTracer(geom, SunModel(theta_l=0.0), seed=2).trace(50_000)
    r45 = RayTracer(geom, SunModel(theta_l=np.radians(45)), seed=2).trace(50_000)
    assert r45.absorbed_total < r0.absorbed_total


def test_flux_tally_matches_total():
    geom = default_geom()
    res = RayTracer(geom, SunModel(theta_t=np.radians(15)), seed=4).trace(30_000)
    assert np.isclose(res.absorbed_per_bin.sum(), res.absorbed_total)
    assert res.absorbed_per_tube.shape == (geom.n_tubes,)
