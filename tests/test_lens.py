import sys, os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from solar_heater import SolarHeaterGeometry, SunModel, RayTracer, LensArray


def geom6(**kw):
    base = dict(
        n_tubes=6, tube_diameter=0.025, tube_spacing=0.10, tube_length=2.0,
        tube_height=0.15, n_mirrors=6, mirror_width=0.09, mirror_spacing=0.10,
        mirror_length=2.0, mirror_tilts=0.0,
    )
    base.update(kw)
    return SolarHeaterGeometry(**base)


def test_thin_lens_focusing():
    """A ray at offset u from a lenslet axis must cross that axis a distance
    f below the lens plane (paraxial)."""
    g = geom6()
    lens = LensArray.over_tubes(g, focal_length=0.06)
    u = 0.02
    p = np.array([[g.tube_centers_x[2] + u, 1.0, lens.z]])
    d = np.array([[0.0, 0.0, -1.0]])
    d2 = lens.refract(p, d)
    # propagate to focal depth
    t = lens.focal_length / -d2[0, 2]
    x_focus = p[0, 0] + t * d2[0, 0]
    assert abs(x_focus - g.tube_centers_x[2]) < 1e-9


def test_lens_energy_conservation():
    g = geom6()
    lens = LensArray.over_tubes(g, focal_length=0.06)
    sun = SunModel(dni=1000.0, theta_t=np.radians(12), theta_l=np.radians(8))
    res = RayTracer(g, sun, lens=lens, seed=2).trace(50_000)
    assert res.energy_balance_error() < 1e-10


def test_lens_concentrates_at_normal_incidence():
    """With the lens, normal-incidence absorption should approach
    tau * alpha of the full aperture, far above the bare shadow fraction."""
    g = geom6()
    lens = LensArray.over_tubes(g, focal_length=0.06)
    sun = SunModel(dni=1000.0, theta_t=0.0, theta_l=0.0, half_angle=0.0)
    with_lens = RayTracer(g, sun, lens=lens, seed=3).trace(100_000)
    no_lens = RayTracer(g, sun, seed=3).trace(100_000)
    assert with_lens.absorbed_total > 2.5 * no_lens.absorbed_total
    eff = with_lens.gross_efficiency(aperture_area=0.6 * g.tube_length)
    assert eff > 0.8 * lens.transmission * g.tube_absorptivity
