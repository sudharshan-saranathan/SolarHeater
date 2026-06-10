"""Matplotlib visualisations: cross-section with traced rays, axial flux
maps, water temperature profiles, and incidence-plane efficiency maps."""

from __future__ import annotations

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

from .geometry import SolarHeaterGeometry
from .raytrace import RayTraceResult
from .thermal import ThermalResult


def _draw_cross_section(ax, geom: SolarHeaterGeometry):
    for xc in geom.tube_centers_x:
        ax.add_patch(
            Circle((xc, geom.tube_height), geom.tube_radius,
                   fc="#1f4e79", ec="k", zorder=5)
        )
    for xc, tilt in zip(geom.mirror_centers_x, geom.mirror_tilt_array):
        hw = geom.mirror_width / 2
        dx, dz = hw * np.cos(tilt), hw * np.sin(tilt)
        ax.plot([xc - dx, xc + dx], [-dz, dz], color="#c0c0c0", lw=4,
                solid_capstyle="butt", zorder=4)
    ax.axhline(0, color="0.85", lw=0.5, zorder=1)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("z [m]")
    ax.set_aspect("equal")


def plot_cross_section(result: RayTraceResult, max_rays: int = 150,
                       fname: str | None = None):
    """System cross-section (x-z) with a sample of traced ray paths."""
    geom = result.geom
    fig, ax = plt.subplots(figsize=(9, 5))
    for path in result.paths[:max_rays]:
        if len(path) < 2:
            continue
        ax.plot(path[:, 0], path[:, 2], color="orange", lw=0.5, alpha=0.5,
                zorder=2)
    _draw_cross_section(ax, geom)
    x0, x1 = geom.footprint_x
    pad = 0.1 * (x1 - x0)
    ax.set_xlim(x0 - pad, x1 + pad)
    ax.set_ylim(-0.05, geom.z_top * 2.0)
    ax.set_title(
        f"Ray paths (x-z projection), "
        f"theta_t={np.degrees(result.sun.theta_t):.0f} deg, "
        f"theta_l={np.degrees(result.sun.theta_l):.0f} deg"
    )
    if fname:
        fig.savefig(fname, dpi=150, bbox_inches="tight")
        plt.close(fig)
    return fig


def plot_flux_map(result: RayTraceResult, fname: str | None = None):
    """Heat map of absorbed linear flux [W/m]: tube index vs axial position."""
    fig, ax = plt.subplots(figsize=(9, 3.5))
    q = result.linear_flux
    im = ax.pcolormesh(
        result.y_edges, np.arange(result.geom.n_tubes + 1) - 0.5, q,
        cmap="inferno", shading="flat",
    )
    fig.colorbar(im, ax=ax, label="absorbed flux [W/m]")
    ax.set_xlabel("axial position y [m]")
    ax.set_ylabel("tube index")
    ax.set_yticks(np.arange(result.geom.n_tubes))
    ax.set_title("Absorbed solar flux per tube")
    if fname:
        fig.savefig(fname, dpi=150, bbox_inches="tight")
        plt.close(fig)
    return fig


def plot_temperature_profiles(tr: ThermalResult, fname: str | None = None):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i in range(tr.T.shape[0]):
        ax.plot(tr.y, tr.T[i], label=f"tube {i}")
    ax.axhline(tr.T_amb, color="0.6", ls="--", lw=0.8, label="ambient")
    ax.set_xlabel("axial position y [m]")
    ax.set_ylabel("water temperature [degC]")
    ax.set_title("Steady-state water temperature along each tube")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3)
    if fname:
        fig.savefig(fname, dpi=150, bbox_inches="tight")
        plt.close(fig)
    return fig


def plot_efficiency_heatmap(theta_t_deg, theta_l_deg, opt_eff, th_eff=None,
                            fname: str | None = None):
    """Heatmaps of efficiency over the (theta_t, theta_l) incidence plane.

    Parameters
    ----------
    theta_t_deg : (Nt,) transverse angles [deg] (x axis)
    theta_l_deg : (Nl,) longitudinal angles [deg] (y axis)
    opt_eff : (Nl, Nt) optical efficiency grid
    th_eff : optional (Nl, Nt) thermal efficiency grid (adds second panel)
    """
    n_panels = 2 if th_eff is not None else 1
    fig, axes = plt.subplots(1, n_panels, figsize=(6 * n_panels, 5),
                             squeeze=False)
    grids = [("optical efficiency", opt_eff)]
    if th_eff is not None:
        grids.append(("thermal efficiency", th_eff))
    for ax, (title, grid) in zip(axes[0], grids):
        im = ax.pcolormesh(theta_t_deg, theta_l_deg, grid, cmap="viridis",
                           shading="nearest")
        cs = ax.contour(theta_t_deg, theta_l_deg, grid, colors="w",
                        linewidths=0.7, alpha=0.8)
        ax.clabel(cs, fontsize=7, fmt="%.2f")
        fig.colorbar(im, ax=ax, label=title)
        ax.set_xlabel("transverse angle theta_t [deg]")
        ax.set_ylabel("longitudinal angle theta_l [deg]")
        ax.set_title(title)
    fig.suptitle("Efficiency over the incidence plane", y=1.02)
    fig.tight_layout()
    if fname:
        fig.savefig(fname, dpi=150, bbox_inches="tight")
        plt.close(fig)
    return fig


def plot_efficiency_curve(angles_deg, opt_eff, th_eff=None,
                          fname: str | None = None):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(angles_deg, opt_eff, "o-", label="optical efficiency")
    if th_eff is not None:
        ax.plot(angles_deg, th_eff, "s-", label="thermal efficiency")
    ax.set_xlabel("transverse incidence angle [deg]")
    ax.set_ylabel("efficiency")
    ax.set_title("Efficiency vs incidence angle")
    ax.grid(alpha=0.3)
    ax.legend()
    if fname:
        fig.savefig(fname, dpi=150, bbox_inches="tight")
        plt.close(fig)
    return fig
