import sys, os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from solar_heater import SolarHeaterGeometry, SunModel, ThermalModel
from solar_heater.raytrace import RayTraceResult
from solar_heater.thermal import CP_WATER


def synthetic_result(q_lin_value=100.0, n_tubes=2, n_bins=20, L=2.0):
    """RayTraceResult with uniform prescribed linear flux (no ray tracing)."""
    geom = SolarHeaterGeometry(
        n_tubes=n_tubes, tube_diameter=0.025, tube_spacing=0.1, tube_length=L,
        tube_height=0.15, n_mirrors=2, mirror_width=0.09, mirror_spacing=0.1,
        mirror_length=L,
    )
    y_edges = np.linspace(0, L, n_bins + 1)
    dy = np.diff(y_edges)
    absorbed = np.tile(q_lin_value * dy, (n_tubes, 1))
    return RayTraceResult(
        geom=geom, sun=SunModel(), n_rays=0, y_edges=y_edges,
        absorbed_per_bin=absorbed, incident_power=1000.0,
        mirror_loss=0.0, escaped=0.0, truncated=0.0, direct_absorbed=0.0,
    )


def test_no_loss_analytic():
    """U=0: T_out - T_in = q' * L / (mdot * cp), exactly."""
    q, L = 150.0, 2.0
    rt = synthetic_result(q_lin_value=q, L=L)
    mdot_total = 0.01
    model = ThermalModel(mdot_total=mdot_total, T_in=20.0, U_loss=0.0)
    res = model.solve(rt)
    mdot = mdot_total / 2
    expected = 20.0 + q * L / (mdot * CP_WATER)
    assert np.allclose(res.T_out, expected)


def test_with_loss_approaches_stagnation():
    """Tiny flow + losses: outlet approaches the stagnation temperature
    T_amb + q' / (U * pi * D)."""
    q, U, D = 100.0, 10.0, 0.025
    rt = synthetic_result(q_lin_value=q)
    model = ThermalModel(mdot_total=2e-5, T_in=25.0, T_amb=25.0, U_loss=U)
    res = model.solve(rt)
    T_stag = 25.0 + q / (U * np.pi * D)
    assert np.allclose(res.T_out, T_stag, rtol=1e-3)


def test_loss_reduces_outlet():
    rt = synthetic_result()
    lossless = ThermalModel(mdot_total=0.01, U_loss=0.0).solve(rt)
    lossy = ThermalModel(mdot_total=0.01, U_loss=15.0).solve(rt)
    assert np.all(lossy.T_out < lossless.T_out)


def test_energy_accounting():
    rt = synthetic_result()
    res = ThermalModel(mdot_total=0.01, U_loss=0.0).solve(rt)
    # with U=0, useful power == absorbed power
    assert np.allclose(res.useful_power, res.absorbed_power, rtol=1e-9)


def test_temperature_monotonic_when_heated():
    rt = synthetic_result()
    res = ThermalModel(mdot_total=0.01, T_in=25.0, T_amb=25.0,
                       U_loss=5.0).solve(rt)
    assert np.all(np.diff(res.T) >= -1e-12)
