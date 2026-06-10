# SolarHeater — Model Description

This document derives the physical and numerical model implemented in
`solar_heater/`. Code references point at the module that implements each
equation.

## 1. Geometry and coordinates (`geometry.py`)

Right-handed Cartesian frame:

- `x` — transverse, across the tube bundle
- `y` — longitudinal, along the tubes (flow direction)
- `z` — vertical, up

The tube bundle is `n_tubes` parallel cylinders of outer diameter `D`
(radius `r = D/2`), axes along `y` spanning `y ∈ [0, L]`, at height
`z = h` (`tube_height`), with centre-to-centre pitch `s_t` (`tube_spacing`).
Centres are symmetric about `x = 0`:

```
x_i = (i - (n_tubes - 1)/2) · s_t,   i = 0 … n_tubes-1
```

The mirror field is `n_mirrors` flat rectangular strips of width `w`
(`mirror_width`) and length `L_m`, centre-to-centre pitch `s_m`
(`mirror_spacing`), centred about `x = 0` with centre lines at `z = 0`.
Each strip `m` may be tilted by an angle `t_m` about its own long (`y`)
axis. Its orthonormal frame is

```
u_m = (cos t_m, 0, sin t_m)     across the width
v_m = (0, 1, 0)                 along the length
n_m = (-sin t_m, 0, cos t_m)    unit normal (up for t_m = 0)
```

Validation rules: tubes must not overlap (`s_t ≥ D`), mirrors must not
overlap (`s_m ≥ w`), and the tubes must clear the mirror plane
(`h > r`).

## 2. Sun model (`solar.py`)

Incidence is parametrised by two projected angles, the standard choice for
linear collectors:

- transverse angle `θ_t`: projection of the sun vector onto the x-z plane,
  measured from vertical
- longitudinal angle `θ_l`: projection onto the y-z plane

A direction with these two projections is, up to normalisation,

```
d ∝ (tan θ_t, tan θ_l, -1)                                   (1)
```

pointing downward. One checks directly that atan(d_x/|d_z|) = θ_t and
atan(d_y/|d_z|) = θ_l.

**Finite sun disc.** The sun subtends an angular radius
`δ ≈ 4.65 mrad`. Each ray direction is the central direction `d` plus a
perturbation sampled uniformly over a disc of angular radius `δ` in the
plane perpendicular to `d` (a "pillbox" sun shape): with `ξ₁, ξ₂ ~ U(0,1)`,

```
ρ = δ √ξ₁ ,  φ = 2π ξ₂ ,  d' = normalize(d + ρ(cos φ · e₁ + sin φ · e₂))
```

where `e₁, e₂` complete an orthonormal basis with `d`. The √ξ₁ gives a
uniform density over the disc. Setting `half_angle = 0` recovers a
perfectly collimated beam.

## 3. Ray launch and power normalisation (`raytrace.py::_launch`)

Rays must (i) cover every part of the system the beam can reach and
(ii) carry the correct power so that absolute absorbed watts come out.

A **target window** is defined on the plane `z = 0`: the x-extent of the
footprint (tubes ∪ mirrors) and the y-extent `[0, max(L, L_m)]`, each
expanded by a fixed margin and additionally by the lateral shift an oblique
beam needs to reach the top of the tubes,

```
Δx = z_launch · |d_x / d_z| ,   Δy = z_launch · |d_y / d_z|
```

Target points `p` are sampled uniformly over this window (area `A`), and
origins are back-projected along the central direction to a launch plane
above the system: `o = p - s·d` with `s` such that `o_z = z_launch`.

**Power per ray.** The direct normal irradiance `DNI` is power per unit
area *perpendicular to the beam*. The beam power crossing a horizontal
window of area `A` is therefore

```
P_total = DNI · A · cos θ_z ,   cos θ_z = |d_z|                (2)
```

and each of the `N` rays carries `P_total / N` initially. Because target
points are uniform on the horizontal window, this normalisation is exact —
no per-ray cosine weighting is needed.

Note: `optical_efficiency` is referenced to this (margin-padded) window,
so it slightly understates efficiency relative to the net collector
aperture. For collector-referenced numbers use `absorbed_total` together
with `geom.gross_aperture_area`.

## 4. Intersections (`optics.py`)

All routines are vectorised over (rays × surfaces).

**Finite cylinder, axis along y.** With ray `p(t) = o + t·d`, axis at
`(x_c, ·, z_c)`, the condition `(p_x - x_c)² + (p_z - z_c)² = r²` is a
quadratic `a t² + b t + c = 0` with

```
a = d_x² + d_z²
b = 2[(o_x - x_c) d_x + (o_z - z_c) d_z]
c = (o_x - x_c)² + (o_z - z_c)² - r²
```

Both roots are tested against `t > ε` and the axial clip
`y_hit ∈ [0, L]`; the smallest valid root wins. Testing both roots matters:
a ray can pass the near intersection outside the tube's axial extent and
still legitimately hit the far side within it. The outward surface normal
is the radial vector in the x-z plane:
`n = normalize(p_hit - (x_c, y_hit, z_c))`.

**Finite rectangle (mirror strip).** Plane intersection
`t = (c_m - o)·n_m / (d·n_m)`, rejected if `|d·n_m| < ε` (grazing) or
`t < ε`. The hit point is converted to local in-plane coordinates
`α = (p - c_m)·u_m`, `β = (p - c_m)·v_m` and accepted iff `|α| ≤ w/2` and
`|β| ≤ L_m/2`.

**Hit selection.** Per bounce, distances to all tubes and all mirrors are
assembled into one `(N_active, n_tubes + n_mirrors)` matrix; argmin over
surfaces selects the interaction. Rays with no finite hit escape.

## 5. Surface interactions and energy audit (`raytrace.py::trace`)

Rays carry a continuous weight `w` (watts) — survival weighting rather
than Russian roulette, which keeps tallies low-variance.

**Tube hit** (absorptance `α`): deposit `α·w` into the tally for that tube
and the axial bin containing `y_hit`; the residual `(1-α)·w` reflects
specularly about the cylinder normal: `d' = d - 2(d·n)n`. First-hit
deposits are tracked separately to split direct vs mirror-boosted
absorption.

**Mirror hit** (specular reflectance `ρ`): `(1-ρ)·w` is tallied as mirror
absorption loss; the ray continues with weight `ρ·w` in the mirrored
direction.

**Termination.** A ray ends when it escapes (no hit), its weight falls
below `weight_cutoff × (initial ray power)`, or `max_bounces` is reached.
Residual weights of cutoff/maxed-out rays accumulate in `truncated`.

The audit

```
P_total = absorbed + mirror_loss + escaped + truncated         (3)
```

holds identically (no physics is discarded), and the test suite verifies
it to floating-point round-off (~1e-16 relative).

**Flux output.** The tally divided by bin width gives the absorbed linear
flux `q'_i(y)` [W/m] per tube `i`, piecewise constant over `n_axial_bins`
bins — the source term for the thermal model.

## 6. Steady-state thermal model (`thermal.py`)

Energy balance on a fluid element `dy` in tube `i`, mass flow `ṁ` per
tube (total flow split equally), specific heat `c_p`:

```
ṁ c_p dT/dy = q'_i(y) - U πD (T - T_amb)                       (4)
```

`U` is an overall loss coefficient referenced to the tube outer surface,
lumping convection and radiation. Within one axial bin `q'` is constant,
so (4) is linear with constant coefficients. Define

```
k = U πD / (ṁ c_p)          [1/m]
T_ss = T_amb + q' / (U πD)   local stagnation temperature
```

Then over a bin of length `Δy`,

```
T_end = T_ss + (T_start - T_ss) · exp(-k Δy)                   (5)
```

which is exact — the only discretisation error in the whole thermal
solution is the binning of `q'` itself. For `U = 0`, (4) integrates to
`T_end = T_start + q' Δy / (ṁ c_p)`.

Marching (5) bin by bin from `T(0) = T_in` gives the axial profile and
outlet temperature per tube. Derived quantities:

```
useful power   P_u,i = ṁ c_p (T_out,i - T_in)
thermal eff.   η_th  = Σ P_u,i / P_total          (vs incident beam)
collection eff. η_c  = Σ P_u,i / Σ absorbed_i     (vs absorbed)
```

### Routing

`ThermalModel.solve(rt, routing=...)` supports three plumbing schemes:
`"parallel"` (each tube its own circuit at `mdot_total / n_tubes`),
`"serpentine"` (one circuit through all tubes, alternating direction, full
flow), and an integer `p` (circuits of `p` tubes each, e.g. `p = 2` for a
two-pass U-circuit entering and returning on the same side). The marching
solution (5) is applied along each circuit in flow order, flipping the
flux profile q'(y) for tubes traversed in -y. At equal total flow the
three schemes give nearly identical collection efficiency (the governing
quantity is the total capacity flow m*cp and the inlet-to-outlet
temperature trajectory, which match); they differ in hydraulics and
outlet uniformity rather than thermal performance.

## 6b. Lenslet-array concentrator (`lens.py`)

A cylindrical lenslet array embedded in the cover glass, modelled as an
ideal thin-lens plane at height z_lens: one lenslet of width `pitch`
(= tube pitch) centred above each tube, focal length f, transmission tau
(lumping Fresnel reflection and bulk absorption). A ray crossing at offset
u from its lenslet's centre line obeys the paraxial rule

```
tan(theta_x_out) = tan(theta_x_in) - u / f                     (L1)
```

applied symmetrically in both crossing directions. Cylindrical lenslets do
not focus along y, so longitudinal incidence only slides the focal line
axially (plus end loss). The focal line walks off the tube when
f tan(theta_t) > D/2, giving the acceptance half-angle

```
theta_acc = atan(D / 2f)                                       (L2)
```

With f = 40 mm and D = 25 mm (theta_acc ~ 17 deg) the simulated
gross-aperture optical efficiency is 0.845-0.89 for |theta_t| <= 15 deg
(floor = tau x alpha = 0.92 x 0.92 = 0.846), collapsing beyond
theta_acc as predicted by (L2) - see demos/demo_lens_array.py. The
energy audit gains a `lens_loss` channel and still closes to round-off.

## 7. Validation (`tests/`)

- **Geometry/optics units**: head-on and grazing cylinder hits, axial
  clipping, normals, tilted-rectangle intersection against hand-computed
  values.
- **Energy conservation**: Eq. (3) closes to machine precision at oblique
  incidence with multi-bounce transport.
- **Shadow-fraction limit**: at normal incidence with `α = 1`, `ρ = 0`,
  absorbed/incident equals the geometric tube shadow fraction
  `n_tubes·D·L / A_window` (Monte Carlo agreement < 3%).
- **Mirror contribution**: reflective mirrors raise absorption > 20% over
  blackened mirrors in the test geometry.
- **Thermal limits**: `U = 0` reproduces `ΔT = q'L/(ṁ c_p)` exactly;
  `ṁ → 0` reproduces stagnation `T_out → T_amb + q'/(U πD)`; losses
  strictly reduce outlet temperature.

## 8. Assumptions and limitations

- Direct beam only; no diffuse sky or ground-reflected irradiance.
- Specular tube reflection (reasonable for glassy/selective coatings); no
  diffuse scattering lobe.
- No glazing/cover: refraction and cover absorption are not modelled.
- `U` is a constant lump; in reality it varies with `T`, wind, and
  orientation. Conjugate convection inside the tube (entry length,
  laminar/turbulent transition) is not resolved — the fluid is
  well-mixed over the cross-section.
- Mirrors are perfectly flat (no slope error beyond the sun-disc cone);
  add Gaussian surface-normal perturbations in `optics.reflect` if you
  need slope-error sensitivity.
- Steady state: startup transients and thermal capacitance are out of
  scope (the natural extension is a transient term `ρ_f A_c c_p ∂T/∂t`
  added to (4)).
