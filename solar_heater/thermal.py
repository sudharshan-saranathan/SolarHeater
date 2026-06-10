"""Steady-state 1D thermal model of water flowing through the tube bundle.

Energy balance on a fluid element at axial position s along its flow path:

    mdot * cp * dT/ds = q'(s) - U * pi * D * (T - T_amb)

with q'(s) the absorbed solar power per unit length from the ray tracer
(piecewise constant per axial bin) and U an overall heat-loss coefficient
referenced to the tube outer surface. Within each bin the ODE is linear with
constant coefficients and is integrated exactly:

    T_end = T_ss + (T_start - T_ss) * exp(-k * dy),
    k = U * pi * D / (mdot * cp),     T_ss = T_amb + q' / (U * pi * D)

For U = 0 it reduces to T_end = T_start + q' * dy / (mdot * cp).

Routing
-------
The bundle can be plumbed three ways via ``solve(rt, routing=...)``:

* ``"parallel"`` (default): every tube is its own circuit fed at T_in;
  flow per tube = mdot_total / n_tubes.
* ``"serpentine"``: one circuit through all tubes in order 0, 1, 2, ...,
  alternating flow direction; full mdot_total throughout.
* ``int p``: p tubes per circuit (e.g. p=2 is a two-pass U-circuit: water
  enters and returns on the same side). n_tubes must be divisible by p.
  Circuits are adjacent tube groups; flow per circuit = mdot_total * p
  / n_tubes.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .raytrace import RayTraceResult

CP_WATER = 4186.0  # J/(kg K)


@dataclass
class ThermalResult:
    y: np.ndarray              # (n_bins+1,) axial node positions [m]
    T: np.ndarray              # (n_tubes, n_bins+1) water temperature [degC],
                               # stored in geometric +y order for each tube
    q_linear: np.ndarray       # (n_tubes, n_bins) absorbed flux [W/m]
    circuits: list             # list of circuits, each a list of (tube, flipped)
    mdot_per_circuit: float    # [kg/s]
    T_in: float
    T_amb: float
    T_out_circuit: np.ndarray  # (n_circuits,) outlet temperature per circuit
    useful_power: np.ndarray   # (n_circuits,) mdot*cp*(T_out - T_in) [W]
    absorbed_power: np.ndarray # (n_tubes,) optical input per tube [W]
    incident_power: float

    @property
    def T_out(self) -> np.ndarray:
        """Outlet temperature per circuit (per tube for parallel routing)."""
        return self.T_out_circuit

    @property
    def thermal_efficiency(self) -> float:
        """Useful heat gain / beam power on the launch aperture."""
        return float(self.useful_power.sum() / self.incident_power)

    @property
    def collection_efficiency(self) -> float:
        """Useful heat gain / optically absorbed power."""
        return float(self.useful_power.sum() / self.absorbed_power.sum())

    def summary(self) -> str:
        lines = [
            f"{len(self.circuits)} circuit(s), "
            f"{self.mdot_per_circuit * 1e3:.2f} g/s each, "
            f"inlet {self.T_in:.1f} degC, ambient {self.T_amb:.1f} degC",
            "circuit  tubes            T_out[degC]  gain[W]",
        ]
        for c, (circ, To, P) in enumerate(
            zip(self.circuits, self.T_out_circuit, self.useful_power)
        ):
            tubes = "->".join(str(t) for t, _ in circ)
            lines.append(f"  {c}      {tubes:<15}  {To:7.2f}   {P:7.1f}")
        lines.append(
            f"thermal efficiency (vs incident beam): "
            f"{100 * self.thermal_efficiency:.1f} %"
        )
        lines.append(
            f"collection efficiency (vs absorbed):   "
            f"{100 * self.collection_efficiency:.1f} %"
        )
        return "\n".join(lines)


class ThermalModel:
    """Parameters
    ----------
    mdot_total : total mass flow through the collector [kg/s]
    T_in : inlet water temperature [degC]
    T_amb : ambient temperature [degC]
    U_loss : overall loss coefficient, tube outer surface [W/(m^2 K)]
    cp : fluid specific heat [J/(kg K)]
    """

    def __init__(
        self,
        mdot_total: float = 0.02,
        T_in: float = 25.0,
        T_amb: float = 25.0,
        U_loss: float = 8.0,
        cp: float = CP_WATER,
    ):
        if mdot_total <= 0:
            raise ValueError("mdot_total must be positive")
        self.mdot_total = mdot_total
        self.T_in = T_in
        self.T_amb = T_amb
        self.U_loss = U_loss
        self.cp = cp

    # ------------------------------------------------------------------ #
    @staticmethod
    def _circuits(n_tubes: int, routing) -> list:
        """Each circuit is a list of (tube_index, flipped) in flow order;
        flipped=True means the water traverses that tube in -y."""
        if routing == "parallel":
            return [[(i, False)] for i in range(n_tubes)]
        if routing == "serpentine":
            return [[(i, i % 2 == 1) for i in range(n_tubes)]]
        if isinstance(routing, int):
            p = routing
            if p < 1 or n_tubes % p != 0:
                raise ValueError(
                    f"routing={p}: n_tubes={n_tubes} not divisible by {p}"
                )
            return [
                [(k * p + j, j % 2 == 1) for j in range(p)]
                for k in range(n_tubes // p)
            ]
        raise ValueError(f"unknown routing {routing!r}")

    # ------------------------------------------------------------------ #
    def _march(self, T0: float, qrow: np.ndarray, dy: np.ndarray,
               mdot: float, peri: float):
        """Exact per-bin integration along one tube; returns node array."""
        n = len(dy)
        T = np.empty(n + 1)
        T[0] = T0
        mcp = mdot * self.cp
        if self.U_loss > 0:
            k = self.U_loss * peri / mcp
            for j in range(n):
                T_ss = self.T_amb + qrow[j] / (self.U_loss * peri)
                T[j + 1] = T_ss + (T[j] - T_ss) * np.exp(-k * dy[j])
        else:
            T[1:] = T0 + np.cumsum(qrow * dy) / mcp
        return T

    # ------------------------------------------------------------------ #
    def solve(self, rt: RayTraceResult, routing="parallel") -> ThermalResult:
        g = rt.geom
        n_tubes = g.n_tubes
        circuits = self._circuits(n_tubes, routing)
        n_circ = len(circuits)
        mdot = self.mdot_total / n_circ
        dy = np.diff(rt.y_edges)
        q_lin = rt.linear_flux
        peri = np.pi * g.tube_diameter

        n_bins = q_lin.shape[1]
        T = np.empty((n_tubes, n_bins + 1))
        T_out = np.empty(n_circ)
        for c, circ in enumerate(circuits):
            Tc = self.T_in
            for tube, flipped in circ:
                qrow = q_lin[tube][::-1] if flipped else q_lin[tube]
                prof = self._march(Tc, qrow, dy, mdot, peri)
                Tc = prof[-1]
                T[tube] = prof[::-1] if flipped else prof
            T_out[c] = Tc

        useful = mdot * self.cp * (T_out - self.T_in)
        return ThermalResult(
            y=rt.y_edges,
            T=T,
            q_linear=q_lin,
            circuits=circuits,
            mdot_per_circuit=mdot,
            T_in=self.T_in,
            T_amb=self.T_amb,
            T_out_circuit=T_out,
            useful_power=useful,
            absorbed_power=rt.absorbed_per_tube,
            incident_power=rt.incident_power,
        )
