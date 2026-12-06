<p align="right"><a href="../en/guide.md">English</a> · <a href="../zh/guide.md">中文</a></p>

# User guide

This page is the reference for what QuaST solves, how it discretises the problem, and what every setting and output means. The [quick start](quickstart.md) is the task-oriented route into a first run, [examples](examples.md) has the runnable cases, [validation](validation.md) carries the measured evidence and the scope, and [architecture](../architecture.md) describes the code layout. The documentation describes QuaST 0.2.0.

<details>
<summary><b>Contents</b></summary>

- [Scope and notation](#scope-and-notation)
- [Governing equations](#governing-equations)
- [Boundary conditions](#boundary-conditions)
- [Discretisation](#discretisation)
- [Adaptive mesh refinement](#adaptive-mesh-refinement)
- [Linear solvers](#linear-solvers)
- [Parameters](#parameters)
- [Output](#output)
- [Restart and checkpoints](#restart-and-checkpoints)
- [Threads and memory](#threads-and-memory)
- [Limits and troubleshooting](#limits-and-troubleshooting)
- [Next](#next)

</details>

## Scope and notation

QuaST solves the equations of thermal convection in a two-dimensional incompressible fluid at infinite Prandtl number. The time dependence is quasi-static: each step solves a Stokes saddle point with the current rheology and then advances the energy equation. The mass form is Boussinesq or, with a reference state, the anelastic forms; the momentum equation may carry a Maxwell viscoelastic stress history; the material model may include yielding, strain weakening, phase transitions with latent heat, and internal heating.

Three geometries are in production use:

- a **Cartesian box** on `[0, Lx] x [0, 1]`, with height `y` and depth `1 - y`. The realistic 2.5 x 1 card, the benchmark cases and the regional cases use this shape;
- a **2-D polar annulus** with inner radius `R0` and outer radius `R1`, height `h = r - R0` and radial gravity. The same class builds a closed ring (`Phi = 2*pi` and a periodic seam in the quadtree), a wedge with symmetry cuts, or a cut ring; the closed ring is the benchmark and demonstration geometry;
- a **deforming ALE free-surface box** (`FreeSurfaceBox`, `src/core/geometry_free_surface.jl`) with $C^2$ cubic-spline top/bottom elevation and Kaus (2010) / Rose et al. (2017) implicit free-surface stabilization (`FSSA`, `src/stokes/fssa.jl`, gate `G309`).

`AffineBox` and `CurvedBox` are validation-only maps used to gate the mapped kernels. [Validation §Scope](validation.md#scope-and-limits) is the single, authoritative list of what the solver does not cover.

All equations are nondimensional internally; use `MantleScales` (`src/physics/scales.jl`, gate `G308`) and `params_from_si` to convert bidirectionally between nondimensional quantities and SI / geodynamic units. The layer depth is the length unit, the imposed temperature drop is the temperature unit, the thermal diffusivity `kappa` fixes the time unit, and the reference viscosity `eta_ref` fixes the viscosity unit.

| Symbol | Meaning |
|---|---|
| $\mathbf u$ | Velocity, with components `u_x` and `u_y`; the Julia arrays are `ux` and `uz`. |
| $p$ | Dynamic pressure: the hydrostatic and conductive contributions are removed analytically. |
| $\eta$ | Viscosity, in units of `eta_ref` unless stated otherwise. |
| $\varepsilon(\mathbf u)$ | Strain-rate tensor, $(\nabla\mathbf u + \nabla\mathbf u^{\mathsf T})/2$. |
| $\theta$ | Temperature anomaly, $T - \bar T$. |
| $\bar T$ | Conductive base state, defined by the heating and the geometry. |
| $\Gamma$ | Phase fraction of a transition; transitions are indexed by `i`. |
| $B$ | Phase buoyancy number, `drho/(rho0*alpha0*dT)`. |
| $Ra$ | Rayleigh number, defined with `eta_ref` and the layer depth. |
| $H$ | Nondimensional volumetric heating, the source of the temperature equation. |
| $Di$ | Dissipation number of the heating terms; `0` switches both off. |
| $t$, $\Delta t$ | Nondimensional time and the step just taken. |
| $d$ | Layer depth: the box height, or the annulus gap `R1 - R0`. |
| $\Delta T$, $\kappa$ | Temperature drop and thermal diffusivity, both `1` in the nondimensional units. |

| Quantity | Nondimensional unit |
|---|---|
| Length | $d$ |
| Temperature | $\Delta T$ |
| Time | $d^2/\kappa$ |
| Velocity | $\kappa/d$ |
| Viscosity | `eta_ref` |

The driver entry point is `run_semquad_simulation`; its public wrapper is in `src/driver/api.jl` and the time loop it forwards to is in `src/driver/run.jl`. The geometry types and their maps live in `src/core/geometry_*.jl`, with `PolarAnnulus` in `src/core/geometry_polar_annulus.jl`; the energy discretisation is in `src/physics/energy*.jl`; the diagnostics are split by quantity under `src/diagnostics/`.

## Governing equations

### Momentum, mass and temperature

In the box the body force is vertical only, `f = (0, f_y)`,

$$
-\nabla\cdot\left(2\eta\,\boldsymbol\varepsilon(\mathbf u)\right) + \nabla p = \mathbf f,
\qquad
\nabla\cdot\mathbf u = 0,
$$

$$
f_y = Ra\,\theta - Ra\sum_i B_i\left[\Gamma_i(y,T) - \Gamma_i(y,\bar T)\right].
$$

The first term is the thermal buoyancy of the anomaly; the sum is the buoyancy of the phase transitions, anchored to the base state so a transition at equilibrium carries no load. On the annulus the same scalar is projected on the radial direction: the body force is `Ra*theta*e_r` plus the radial phase term.

The energy equation advances the anomaly about the conductive base state:

$$
\frac{\partial\theta}{\partial t} + \mathbf u\cdot\nabla\theta
= \nabla^2\theta - u_y\frac{\mathrm d\bar T}{\mathrm dy} + \mathcal S,
$$

where $\mathcal S$ collects the optional heating terms of [Mass, reference state and heating](#mass-reference-state-and-heating). The $+H$ volumetric source is absorbed by the base state and never appears as an explicit term in the assembly.

The flow is quasi-static: the momentum equation has no time derivative and no inertia, and each time step is one Stokes solve followed by one energy step.

### The conductive base state and the Nusselt numbers

The box base state is the internally heated conduction profile

$$
\bar T(y) = (1-y) + \frac H2\,y(1-y),
\qquad
\nabla^2\bar T = -H,
\qquad
\frac{\mathrm d\bar T}{\mathrm dy} = -1 + \frac H2(1-2y).
$$

The two wall Nusselt numbers are the one-sided GLL derivative of the anomaly at the wall, referenced to that base state:

$$
\mathrm{Nu}_{top} = 1 + \frac H2 - \left\langle\frac{\partial\theta}{\partial y}\right\rangle_{top},
\qquad
\mathrm{Nu}_{bot} = 1 - \frac H2 - \left\langle\frac{\partial\theta}{\partial y}\right\rangle_{bot}.
$$

The angle brackets average along the wall. In a purely conductive state the two values are `1 + H/2` and `1 - H/2`; at `H = 10` they are 6 and -4, so a negative bottom value is physical rather than an error. At a steady state the two walls satisfy

$$
\mathrm{Nu}_{top} - \mathrm{Nu}_{bot} = H.
$$

The history column `closure` evaluates how far the current state sits from that identity; [Output](#output) defines the column.

### Mass, reference state and heating

`Params.refstate` is `nothing` on the Boussinesq path, which is what every benchmark and the realistic card use. Supplying a `SemRefState` switches on the reference-state machinery:

| Setting | Effect |
|---|---|
| `refstate = nothing` | Boussinesq: buoyancy `Ra*theta`, mass `div u = 0`. |
| `refstate = SemRefState(...)`, `mass_form = :anelastic` | Anelastic (ALA) mass `div(rho*u) = 0`, with the reference density and its gradient entering the weak form; buoyancy weighted by `rho(y)*alpha(y)`. |
| `refstate = SemRefState(...)`, `mass_form = :boussinesq` | TALA: `div u = 0`, with the reference density entering the buoyancy only. |
| `compress_p = true` | Adds the density-weighted pressure term of the anelastic momentum equation, with coefficient `compress_gamma`. |

`SemRefState` carries the surface temperature, constant `alpha`, `cp`, `g`, `rho0`, an optional `rho_fun(y)`, and an equation of state: `:analytic` (constant properties), `:adams_williamson`, `:murnaghan` with `K0` and `K0prime`, or `:table` driven by a zero-dependency Perple_X / HeFESTo / BurnMan `ThermoTable` (`load_perplex_table`, `load_thermo_table`, `thermo_table_from_functions`) and `MantleScales` (gate `G310`). `rho_ref_weight` weights the energy mass and advection matrices by the reference `rho*cp`.

The optional heating terms are:

| Setting | Term added to the energy equation |
|---|---|
| `H_half_life = t_half` | The radiogenic source decays as `H*2^(-t/t_half)`; the base state keeps the initial `H`, so the anomaly stays exact. Supported on both `:picard` and `:newton` (G306). |
| `rho_heating = true` | The density weighting `rho*H` with `rho = 1 - T`, i.e. the correction `-T*H` relative to the constant source. |
| `rho_cp = true` | Weight the mass and advection matrices by `rho = 1 - T` (or by the reference `rho*cp`). |
| `Di > 0`, `heating_adiabatic = true` | Adiabatic heating `-Di*rho*T*u_y`. |
| `Di > 0`, `heating_dissipation = true` | Viscous dissipation `(Di/Ra)*2*eta*eps:eps`; with `deviatoric = true` the strain-rate contraction uses the 3-D deviatoric projection. |

The wall temperatures are `Twall_top` and `Twall_bot`; the anomaly vanishes on a Dirichlet wall by construction, and `theta0` is the perturbation `T - Tbar`. The side walls are insulating by default; `side_thermal = :fixed` holds them at `Twall_left` and `Twall_right` instead.

### Rheology

`Params.eta_law` selects the viscosity law. All laws return the viscosity in the units of `eta_ref`, unless the card rescales it as [The reference viscosity and the Rayleigh number](#the-reference-viscosity-and-the-rayleigh-number) explains.

| `eta_law` | Viscosity | Parameters |
|---|---|---|
| `:expT` | `eta = exp(-log(deta_T)*T)` | `deta_T` is a viscosity ratio: `eta(0) = 1`, `eta(1) = 1/deta_T`. `deta_T = 1` is constant viscosity. |
| `:expTz` | `eta = exp(-b*T + c*(1-y))` | `eta_b = b`, `eta_c = c`; ASPECT's temperature and depth prefactors. |
| `:arrhenius` | `eta = exp(E*[1/(T+T0) - 1/(1+T0)])` | `eta_E = E`, `eta_T0 = T0 > 0`. |
| `:composite` | Diffusion plus dislocation creep, see below. | `comp_*`, `eta_T0`, `comp_rule`. |
| `:tosi` | The Tosi et al. (2015) viscoplastic law in absolute units. | `tosi = TosiLaw(...)`, which carries its own plastic branch. |
| `:const` | `eta = eta_const`. Accepted by `Params`, rejected by `run_semquad_simulation`; use `:expT` with `deta_T = 1`. | `eta_const`. |

The `:composite` law has two creep mechanisms. Their inverse viscosities, with `T_nd = max(T + eta_T0, comp_Tcut)`, `depth = 1 - y` and `edot` the second invariant of the strain rate, are

$$
\eta_{\mathrm{diff}}^{-1} = A_d\exp\left(-\frac{E_d + V_d\,\mathrm{depth}}{T_{\mathrm{nd}}}\right),
\qquad
\eta_{\mathrm{disl}}^{-1} = A_s\exp\left(-\frac{E_s + V_s\,\mathrm{depth}}{n\,T_{\mathrm{nd}}}\right)\dot\varepsilon^{\frac{n-1}{n}}.
$$

`comp_rule = :isostress` (the default and ASPECT's rule) gives both mechanisms the same stress and solves the scalar equation

$$
k\,x + x^n = 1,
\qquad
k = \frac{\eta_{\mathrm{disl}}}{\eta_{\mathrm{diff}}},
\qquad
\eta = x\,\eta_{\mathrm{disl}},
$$

for $x\in(0,1]$, by Newton with a bisection bracket; `:isostrain` is the legacy harmonic mean at the total strain rate. The `eta_min`/`eta_max` clip applies once, after the combination, and `comp_eps_min` floors the strain rate of the dislocation branch.

Yielding is the depth-dependent Drucker-Prager surface

$$
\tau_y = \min\left(f(\chi)\left[c(d)\cos\phi + \mu(d)\,p\right],\ \tau_{max}\right),
\qquad
c(d) = c_0 + c_{grad}\,d,
\qquad
\mu(d) = \sin\phi + \mu_{grad}\,d,
$$

with `d = 1 - y`, `p` the dynamic pressure, `yield_c = c0`, `yield_phi = phi`, `yield_taumax = tau_max`, and the depth gradients `yield_c_grad` and `yield_mu_grad`. The plastic viscosity is `tau_y/(2*edot)`; the flow solve uses `min(eta_visc, eta_pl)`, after which the `eta_min`/`eta_max` clip applies. `yield_eps_min` floors the strain rate in the plastic branch, and `yield_damper` blends the plastic and viscous branches with an ASPECT-style damper viscosity.

Strain weakening carries a scalar field `chi` in `[0,1]` with the factor `f(chi) = 1 - (1-weak_f)*chi` applied to the yield stress. It is active when `weak_eps_ref > 0`, `weak_f < 1` and a yield surface is set. `weak_eps_ref` is the reference plastic strain, `weak_heal_time` the healing time (`Inf` disables healing) and `weak_mode` selects `:rate` or `:linear` accumulation. The field is transported with its own BDF2 step, clamped to `[0,1]` and checkpointed.

Two hooks multiply a built-in law instead of replacing it: `eta_multiplier(x, y)` (or time-dependent `(x, y, t)`) scales the viscosity after the law (the weak-zone hook, `weak_zone_factor(...)` builds a straight segment of reduced viscosity), and `rho_multiplier(x, y)` (or `(x, y, t)`) scales the density in the buoyancy and mass terms (the sticky-air hook). `eta_soft > 0` replaces the hard lower clip by a smooth floor. `eta_custom`, `supg` and `div_penalty` are stored fields that no solver path reads.

### The reference viscosity and the Rayleigh number

`Ra` is defined with one reference viscosity,

$$
\mathrm{Ra} = \frac{\rho g \alpha\,\Delta T\,d^3}{\kappa\,\eta_{\mathrm{ref}}},
$$

and the flow solve uses the material law divided by `eta_ref` wherever its viscosity enters, through the same wrapper chain that applies `eta_multiplier` and the Maxwell closure. `eta_ref` is `Params.eta_ref`, default `1.0`; the default is the historical convention and leaves every existing run bit-identical.

The convention is consistent only when a rescaled law is paired with the same rescaling of `eta_ref`. Multiplying every viscosity the law returns by `c` requires `eta_ref = c`; with `eta_ref = 1` the same `Ra` describes a different physical Rayleigh number. The bounds `eta_min` and `eta_max` are absolute in the law's units and are applied before the normalisation, so they rescale with the law too.

When `eta_ref != 1` the driver reports the convention once at the first flow solve and once at the end of the run: `Ra`, `eta_ref`, the range and contrast of the normalised field `eta/eta_ref`, `eta_interior` (the volume mean over the interior band `0.25 <= height <= 0.75`), `Ra_interior = Ra/eta_interior`, and, when the card supplies `eta_ref_scale`, the physical reference viscosity `eta_0` in Pa s. The report is diagnostic and changes no number. Both `pic_mode = :picard` and `pic_mode = :newton` apply `eta_ref` consistently (G257, G304).

The nominal `Ra` of a card describes the calibration point, not the convecting interior, because the material law varies by orders of magnitude across the layer. The realistic card's composite law is calibrated so that `eta = 1` at `T = 0.5`, height `0.5` and the reference strain rate `edot_ref = 1.65e3`, which is why its `eta_ref = 1` makes the nominal `Ra = 1e5` the Rayleigh number at that calibration point. Quote the nominal value together with the interior one: the shipped annulus demonstration, for example, reports `Ra_interior = 3.501e7` at the final state of its production run against a nominal `Ra = 1e5`.

### Phase transitions and latent heat

With $y$ the height, the phase fraction of transition $i$ is

$$
\Gamma_i(y,T) = \frac12\left[1 + \tanh\left(\frac{(z_{0,i}-y) - s_i\,(T-T_{\mathrm{ref},i})}{w_i}\right)\right],
$$

where `z0` is the reference height, `width` the width in height, `slope = dz/dT` the Clapeyron slope as a height shift per unit temperature, and `Tref` the reference temperature. The buoyancy number is `B = drho/(rho0*alpha0*dT)`, so a positive `B` pushes excess phase fraction down.

The realistic card carries two transitions that are a worked example of the formula:

| Transition | `z0` | `width` | `slope` | `Tref` | `drho` (kg/m³) | `B` |
|---|---:|---:|---:|---:|---:|---:|
| 410-km | 0.87 | 0.025 | +0.032 | 0.5 | 180 | 1.8182 |
| 660-km | 0.78 | 0.025 | -0.032 | 0.5 | 300 | 3.0303 |

Each transition's latent coefficient is derived from its own slope and density jump:

$$
\gamma_i = \frac{s_i\,\rho_0\,g\,d}{\Delta T},
\qquad
\Delta S_{A,i} = \frac{\gamma_i\,\Delta\rho_i}{\rho_0^2},
\qquad
\lambda_i = -\frac{T_{\mathrm{abs},i}\,\Delta S_{A,i}}{c_p},
$$

with `T_abs` the base-state temperature at the transition in units of the imposed drop, and the scale set `rho_0 = 3300 kg/m³`, `cp = 1000 J/(kg K)`, `g = 9.81 m/s²`, `d = 2.9e6 m`, `dT = 1000 K`. The sign is this code's convention, the opposite of ASPECT's `+T*dS_A*DGamma/Dt`. The energy equation carries the terms as an apparent heat capacity plus an advective source:

$$
\left(1+\sum_i\lambda_i\frac{\partial\Gamma_i}{\partial T}\right)
\left(\frac{\partial\theta}{\partial t} + \mathbf u\cdot\nabla\theta\right)
= \nabla^2\theta - u_y\frac{\mathrm d\bar T}{\mathrm dy} - \sum_i\lambda_i\frac{\partial\Gamma_i}{\partial y}u_y.
$$

For the realistic card the coefficients are -0.059364 at the 410 and +0.130596 at the 660: the 410 heats a downwelling and the 660 cools it. The capacity factor stays inside `[0.88, 1.12]`, and the assembly refuses a negative factor because it would reverse the energy equation in time.

`latent_mode = :per_phase` (the physically correct mode, and the card's default) uses each transition's own coefficient. `latent_mode = :global` applies the historical single `latent_L = 0.11` to both transitions; that coefficient has the wrong sign at the 410 and exists only to replay old runs. `latent_scheme = :implicit` evaluates the capacity and the source at the current nonlinear iterate and `:lagged` at the start-of-step temperature; with `maxpic = 1` the two are the same single sweep.

### Maxwell viscoelasticity

`Params.shear_modulus` is the nondimensional elastic shear modulus `G`; `0` disables every viscoelastic term and leaves the run bit-identical. A positive value carries a deviatoric stress history and replaces the viscosity the flow solve sees by the effective viscosity

$$
\eta_{\mathrm{eff}} = \frac{1}{1/\eta + 1/(G\,\Delta t)},
\qquad
\tau^{n+1} = \frac{\tau^{n} + 2G\,\Delta t\,\hat{\boldsymbol\varepsilon}^{\,n+1}}{1 + \Delta t/\tau_{\mathrm M}},
\qquad
\tau_{\mathrm M} = \eta/G,
$$

where `ehat` is the deviatoric strain rate, `tau` the deviatoric stress, `tau_M` the Maxwell time and `dt` the step the run actually took. The previous step's stress enters the momentum equation as the lagged load `div(a*tau^n)` with `a = eta/(eta + G*dt)`. The stress update is co-rotational (Jaumann), uses the actual variable step, and is first-order consistent on variable step sequences.

The two limits are the behaviour: for $G\Delta t \gg \eta$ the stress relaxes within a step and the flow is the purely viscous one; for $G\Delta t \ll \eta$ the viscosity is capped at $G\Delta t$ and the elastic stress builds up over the early steps.

**The cap changes the problem, not just the cost.** Wherever the material viscosity is well above $G\Delta t$ it is flattened toward it, so the contrast the Stokes solve sees collapses: at the developed production state a material contrast of `3.3e6` came out as an effective contrast of about `5e2`, and that arm ran 33% cheaper. The machinery itself costs about 1% of a step, and a checkpoint grows by the three stress fields (1.730 MB to 2.679 MB at the production state). A viscoelastic card is therefore a softer, different problem with different diagnostics, not its `G = 0` twin plus memory; the driver prints the material and effective ranges and contrasts once at the first stress step and once at the end of the run.

The linearised co-rotation (`maxwell_corotation = :linear`, the default) is valid while `2*|W|*min(dt, tau_M)` is small; `MAXWELL_COROTATION_BOUND = 0.1` quantifies "small". The driver reports the run maxima of `2*|W|*dt`, `2*tau_M*|W|` and the per-step rotation once per run, and warns once at the first step outside the band. It is an accuracy band, not a stability limit: reduce `dt` to get back inside, or select `maxwell_corotation = :exact` to integrate the rotation by the exact 2×2 matrix exponential (`maxwell_stress_corotate_exact`), which preserves trace and Frobenius norm to machine precision at arbitrary rotation angle. `regime_report = false` and `corotation_guard = false` silence the two reports without changing a number.

The stress history is a tensor state carried on the mesh (or on Lagrangian tracers when `tracer_history_stress = true`, gate `G307`); to simulate a moving free surface and dynamic surface relief, use `FreeSurfaceBox` (`src/core/geometry_free_surface.jl`) with Kaus (2010) / Rose et al. (2017) implicit FSSA stabilization (`fs_theta`, `fs_gamma_top`, `fs_gamma_bot`, `fs_kappa_surf`, `fs_scheme`; gate `G309`), or diagnose dynamic topography on fixed boundaries via `semquad_dynamic_topography` (Zhong et al. 1993; gate `G308`).

### Thermochemical composition and PIC tracers

QuaST supports three mutually exclusive compositional transport backends on `CartesianBox`, mapped geometries, `PolarAnnulus` (including `:periodic` rings), and `FreeSurfaceBox` — all orthogonal with `MaterialModel` / `MaterialSpec` multi-lithology property mixing (`src/physics/materials.jl`, arithmetic/harmonic/geometric averaging of creep, yielding, thermal conductivity `k`, radiogenic heating `H`, shear modulus `G`, and buoyancy `B`), spatially/thermally variable `Params.k_fun`/`H_fun`/`G_fun` (gate `G307`), and additive HDF5 checkpointing:

1. **Lagrangian PIC tracers (`tracers = swarm`)**: `TracerSwarm` (`init_tracers`, `advect_tracers!` with `:rk2`/`:rk4`, `project_tracers_to_semquad` with `:lumped`/`:cell_average`, `relocate_tracers!`, `control_tracer_population!`) plus optional particle-borne plastic strain (`tracer_history_weak = true`, `advance_tracer_plastic_strain!`) and objective co-rotated Maxwell stress (`tracer_history_stress = true`, `advance_tracer_stress!`).
2. **Locally conservative Eulerian DG-SEM (`dg_fields`)**: `DGField` (`init_dg_field` with pointwise or sub-cell `L^2` `project = true`, `advance_dg_field!` using `nq = p + 2` Gauss–Legendre volume quadrature, exact `M_e^{-1}`, mortar Lax–Friedrichs upwind fluxes across 2:1 AMR & periodic seams, SSP-RK3 substepping, conservative Zhang & Shu 2010 bound limiter `dg_limit_bounds!`, exact `L^2` 1→4/4→1 AMR transfer `transfer_dg_field`, `dg_mass`, `dg_entrainment`; gate `G310`).
3. **Continuous CG-SEM + scalar Entropy Viscosity (`comp_ev_fields`)**: `solve_semquad_composition_ev` (implicit BDF2/BE with Kronbichler et al. 2012 scalar EV, default `comp_ev_cmax = 0.052`, and optional physical diffusivity `comp_kappa`; gate `G310`).

Single-field cards set `Params.comp_B` and `Params.deta_C` (default `0.0` and `1.0`, bit-identical when no compositional backend is active), and multi-field cards may pass `comp_B_fields`/`deta_C_fields` or a `MaterialModel`:

$$
\mathbf f_{\mathrm{comp}} = -\mathrm{Ra}\sum_k B_k\,C_k\,\nabla h,
\qquad
\eta_{\mathrm{eff}} = \eta\,\prod_k \left(\Delta\eta_{C,k}\right)^{C_k}.
$$

`semquad_entrainment` and `dg_entrainment` measure the fraction of compositional material lifted above a reference height `z_cut` (van Keken et al. 1997; Tackley & King 2003).

### The 2-D polar annulus

The annulus map is `r = R0 + (R1 - R0)*S`, `phi = Phi*T` on the logical square, and the radial height is `h = r - R0`. The physics closures take the nondimensional height `h` in `[0,1]`, so the gap must be one, `R1 - R0 = 1`; the gap is the length unit of `Ra` and of every depth law. The default shape is `R0 = 1.22`, `R1 = 2.22`, a quarter wedge (`Phi = pi/2`, `seam = :wall`); the benchmark and demonstration card pass `Phi = 2*pi` and `seam = :periodic` for the closed ring, which needs a quadtree built with `seam = :periodic`.

The conductive base state is the radial solution of `T'' + T'/r = -H` with `T(R0) = 1` and `T(R1) = 0`:

$$
\bar T(r) = \left(1 - \frac{H(R_1^2-R_0^2)}{4}\right)\frac{\ln(R_1/r)}{\ln(R_1/R_0)} + \frac H4\left(R_1^2-r^2\right),
$$

which reduces to `ln(R1/r)/ln(R1/R0)` for `H = 0`, the published benchmark case. The buoyancy is the radial projection `Ra*theta*e_r` (plus the radial phase term), and the base state's radial gradient sets the per-wall Nusselt normalisation

$$
\mathrm{Nu}_{wall} = \frac{\left\langle -\partial T/\partial r\right\rangle_{wall}}{\left.-\mathrm d\bar T/\mathrm dr\right|_{wall}},
$$

with `Nu_T` the outer circle and `Nu_B` the inner one. The pair is defined only while the H-inclusive base flux points outward at both circles. The inner reference changes sign above

$$
H_{\mathrm{crit}} = \frac{4}{(R_1^2-R_0^2) - 2R_0^2\ln(R_1/R_0)} \approx 2.4127
$$

for the `1.22`/`2.22` ring; at the limit the inner reference is exactly zero, and above it `semquad_nu_walls` refuses the run by design. A demonstration card that does not use the Nusselt diagnostics can pass `nu_undefined = :nan`: the two Nu history columns become `NaN`, one warning names the card and the two wall references, and the steady-state criterion cannot fire, while the state and every other column stay valid.

The periodic seam is topology, not a wall. The driver refuses a tree whose seam does not match the geometry, so a run cannot silently exchange a wall for a periodic edge. On the closed ring the two circles are the only walls; on the wedge the radial cuts are insulating symmetry cuts. The free-slip ring carries the solid-body-rotation gauge together with the nodal pressure pin, and a load with a net torque is refused because no wall can exert one.

The annulus benchmark (`examples/annulus_benchmark.jl`) uses a steady-relaxation mode: a large fixed step with `cfl = 0` makes the time derivative negligible, so each energy solve is the steady advection-diffusion problem and the step sequence becomes a damped Picard iteration for the coupled steady state. [Examples](examples.md) gives the commands and [Validation §The 2-D cylindrical annulus](validation.md#the-2-d-cylindrical-annulus) the ladder and the measured agreement.

### Initial and boundary data

`theta0` is the perturbation `T - Tbar`. On the Boussinesq path it must vanish on every Dirichlet wall (the top and bottom walls in the box, the two circles on the annulus), and the driver checks those wall values on entry; with a reference state the wall target is `Twall - Tad`, so a nonzero wall anomaly is legitimate. The realistic card starts from an analytic seed,

$$
\theta_0(x,y) = 0.05\sin(\pi y)\cos\left(\frac{2\pi x}{L_x}\right) + 0.02\sin(2\pi y)\cos\left(\frac{4\pi x}{L_x}\right),
$$

with `Lx = 2.5`, which vanishes on the top and bottom walls and is symmetric about the mid-plane. `theta_ic(x, y)` re-samples an analytic initial condition after every initial refinement; on the annulus, `annulus_ic = :firedrake` or `:aspect` builds the benchmark's published total temperature and converts it to the anomaly through the annular base state. Boundary data are the subject of the next section.

## Boundary conditions

This section is the reference for the four wall types, the four per-wall data arrays, the traction convention, the pressure and rotation gauges, the corner rule and the refused configurations. The parameter names and defaults are in [Parameters](#parameters).

### The four wall types

The four walls are ordered `(xminus, xplus, yminus, yplus)`, the order of every boundary tuple in the code. `bc` is the global wall type, `:free` or `:rigid`; `wall_bc` overrides it per wall with `:same`, `:free`, `:rigid` or `:open`, where `:same` follows `bc` and is the default.

| Wall type | Normal velocity | Tangential velocity |
|---|---|---|
| `:free` | Dirichlet, zero unless `wall_un` sets it | Free: zero tangential traction unless `wall_t` sets a load |
| `:rigid` | Dirichlet, zero unless `wall_un` sets it | Dirichlet, zero unless `wall_u` sets it |
| `:open` | Free: the natural traction applies, zero normal traction unless `wall_tn` sets a load | Free: zero tangential traction unless `wall_t` sets a load |

Every per-wall entry defaults to `nothing`, so a card that sets nothing follows the closed-wall path.

### The four data arrays

Each data array is a tuple in the wall order, and each entry is either `nothing`, a position-only function `(x, y) -> Float64`, or a time-dependent function `(x, y, t) -> Float64` (evaluated at the step's physical time `t + dt` by `run_semquad_simulation`, or at keyword `t` by `solve_semquad_stokes_var`; 2-argument closures pass through unchanged with zero overhead). The same `(x, y)` / `(x, y, t)` convention also applies to `Params.eta_multiplier` and `Params.rho_multiplier`.

| Field | Prescribes | Accepted on | Value convention |
|---|---|---|---|
| `wall_u` | Tangential velocity | `:rigid` only | The positive coordinate direction |
| `wall_un` | Normal velocity | `:free` and `:rigid` | The positive coordinate direction: `u_x` on an x-wall, `u_y` on a y-wall; not the outward flux `u.n` |
| `wall_t` | Tangential component of the total Cauchy traction, as a boundary load | `:free` and `:open` | `t_x` on a horizontal wall, `t_y` on a vertical wall |
| `wall_tn` | Normal component of the total Cauchy traction, as a boundary load | `:open` only | `t_x` on a vertical wall, `t_y` on a horizontal wall |

An unset `wall_u` or `wall_un` falls back to the legacy global wall-velocity closures; `run_semquad_simulation` passes zero closures, so on the driver path an unset entry is zero. An unset `wall_t` or `wall_tn` is zero traction.

For the **thermal** top/outer and bottom/inner walls, `Params.top_thermal` and `Params.bot_thermal` select `:fixed` (Dirichlet `T = Twall_*`, default), `:flux` (prescribed outward normal heat flux `-dT/dn = qwall_*`, positive outward and negative inward; transient all-Neumann runs with finite `dt` are well-posed through the mass term while steady all-Neumann is refused), or `:robin` (`-dT/dn = robin_alpha_* * (T - Twall_*) + qwall_*` with `robin_alpha_* >= 0`). Both `:flux` and `:robin` work on `CartesianBox` and mapped geometries (including `PolarAnnulus`), preserve free wall values across AMR transfers, and are supported by `semquad_nu_cbf`, `pic_mode = :newton`, `_restart_guard`, and TOML cards.

On a mapped geometry the data are interpreted in the wall frame rather than as global components: `wall_un` is `u.n`, `wall_u` is `u.tau`, and `wall_t`/`wall_tn` are the tangential and normal total-traction components in the same `(n, tau)` frame at the wall GLL node. On the annulus circles the outward normal is `-e_r` at the inner circle and `+e_r` at the outer one.

### The traction convention

Write `t = sigma.n = -p*n + 2*eta*eps(u).n`, with `n` the outward normal. Integration by parts of the momentum equation puts the integral of `t.v` on the right-hand side with a plus sign, and the code adds the prescribed data to the unreduced load vector: the constraints then project it onto the admissible test space. It is data on the free side, never a Dirichlet value.

On an axis-aligned wall the tangential component is the shear stress `sigma_xy`, so `wall_t` is the exact `2*eta*eps(u).n` tangential traction. The normal component carries the pressure, `t_n = -p + 2*eta*eps_nn`, so `wall_tn` is the data that fixes the pressure level on an open boundary.

**`wall_tn` is the dynamic pressure traction.** The pressure this solver computes is the dynamic pressure: the buoyancy acts on the temperature anomaly and the conductive base state is removed analytically. A `wall_tn` value therefore acts on `p` itself, not on a lithostatic or hydrostatic column. Because the traction uses the outward normal, a dynamic pressure `p0` imposed on an open boundary is `wall_tn = -p0` on the top wall, `+p0` on the bottom wall, `+p0` on the xminus wall and `-p0` on the xplus wall.

### The pressure gauge and the rotation gauge

The nodal pressure pin, one pressure degree of freedom fixed to zero with its continuity equation dropped, is exact only while the normal velocity is Dirichlet on the whole boundary. Then the constant pressure is in the null space of the reduced gradient, because the integral of the divergence vanishes for every admissible test function, and the dropped continuity equation is a linear combination of the others. With any `:open` wall a test function with a nonzero normal trace exists, the constant is not in the null space, and pinning one degree of freedom in place of one continuity equation would solve a different problem. The rule is mechanical: **the solver pins one pressure degree of freedom if and only if no wall is `:open`.** The decision is reported as `LAST_SEMSTOKES_PRESSURE_GAUGE`, `:pin` or `:none`; with an open wall the pressure level comes from the `wall_tn` data.

A free-slip curved wall admits a solid-body rotation, which a closed ring has as a genuine null mode of the velocity. The solver removes it with one pinned free degree of freedom plus a zero-net-angular-momentum projection, reported as `LAST_SEMSTOKES_ROTATION_GAUGE`. The box path does not run this gauge, and a load with a net torque on such a configuration is refused.

### The corner rule

A corner node is shared by two walls, and a component cannot take two different Dirichlet values. The walls are processed in the order `(xminus, xplus, yminus, yplus)`: a `:rigid` wall writes both components, a `:free` wall writes its normal component, an `:open` wall writes nothing, and a later write overwrites an earlier one. A rigid top or bottom wall therefore owns the horizontal velocity at its two corners, which is what makes a lid-driven cavity's corners belong to the lid.

### The refused configurations

`Params` runs the well-posedness tests when the card is constructed, and the solver repeats the data-placement checks for a direct library call. The numeric rigid-mode test and the net-flux check run inside the flow solve.

| Refused configuration | Reason |
|---|---|
| `bc = :open` | The global wall type is `:free` or `:rigid`; `:open` exists only as a per-wall entry of `wall_bc`. |
| A `wall_bc` entry other than `:same`, `:free`, `:rigid` or `:open` | The four entries are validated when the card is constructed. |
| All four walls `:open` | The pure traction problem: the velocity is determined only up to a rigid motion, the pressure is not fixed by the boundary, and the data would have to satisfy zero net force and torque. |
| Both x-walls `:open`, or both y-walls `:open` | The corresponding rigid translation is admissible. The solver's numeric test also refuses any other configuration whose rigid-mode Gram matrix is singular, naming the admissible motion. |
| `wall_u` on a resolved `:free` wall | The tangential component is traction-free there; the value would be ignored. |
| `wall_u` or `wall_un` on an `:open` wall | An open wall has no Dirichlet component on either component; use `wall_tn` for a normal traction. |
| `wall_t` on a resolved `:rigid` wall | The tangential component is Dirichlet there; the assembled load would be dropped by the constraints. |
| `wall_tn` on a resolved `:free` or `:rigid` wall | The normal component is Dirichlet there; a normal traction needs the free normal velocity of an open wall. |
| `linear = :schur_cg` or `linear = :lagged` with any `:open` wall | Those paths assume the closed-boundary nodal pin; `:direct`, `:mg` and `:auto` are supported (on both `:picard` and `:newton`, gate G306). |
| Prescribed normal data whose net outward flux does not vanish, when no wall is `:open` | The discrete continuity equations are consistent only when the boundary flux integral is zero. The solver integrates the data it imposes and refuses the tuple when the flux exceeds `1e-12*max(u_max*perimeter, 1)`, reporting the measured value. |

When any wall is `:open` the free normal velocity absorbs a flux imbalance by construction, so the net-flux check is skipped.

## Discretisation

### Mesh and spaces

The mesh is a 2:1-balanced quadtree. A leaf is `(level, ix, iy)`, face neighbours differ by at most one level, refinement splits a quartet of siblings and coarsening merges one. Tree bases are `cells_x x cells_y` logical cells; the realistic card starts from a 5 x 2 base grid refined uniformly three times, which is 640 leaves at level 3. Leaves are square in the production cards, and the AMR rules and the wall strip assume it, so keep `Lx/cells_x = 1/cells_y`.

Velocity and pressure form a Taylor-Hood pair: velocity in `Q_p`, pressure in `Q_{p-1}`, both continuous nodal bases on the Gauss-Legendre-Lobatto (GLL) points of the reference square. Velocity has `p+1` nodes per direction and pressure `p`; the default is `p = 2`, so `Q_2` velocity and `Q_1` pressure. The element integrals use Gauss-Legendre quadrature with `p+2` points per direction, the default `nq = p + 2` of `make_fedata`. There is no mass lumping: the mass matrices are the full consistent ones. The public space constructor requires `p >= 2`; the internal `Q_{p-1}` pressure builder is what `make_semstokes` calls.

The space is built on an `AbstractGeometry` from the geometry layer, and every leaf metric, face normal and volume weight the assembly uses comes from that object. The production geometries are the identity-mapped `CartesianBox`, the `PolarAnnulus`, and the ALE `FreeSurfaceBox`; `AffineBox` and `CurvedBox` are the validation maps the mapped kernels are gated on. The box path keeps its historical arithmetic bit for bit, and a mapped card gets the map's analytic Jacobians, map curvature and face metrics, cached per leaf set and geometry stamp. A checkpoint records the geometry identity and refuses a resume under another geometry.

### Hanging nodes and constraints

A node on the face of a coarser leaf is a hanging node. Its value is whatever the coarse face's GLL interpolation gives, imposed through a sparse constraint matrix `C` that is the identity on free rows. The system is assembled and solved as

$$
C^{\mathsf T} A\,C,
$$

where `A` is the unconstrained assembly. This keeps symmetry and is exact for linear constraints. Boundary values enter the same affine map, and, when the boundary is closed, one pressure degree of freedom is pinned to remove the constant null space; [Boundary conditions](#boundary-conditions) gives the gauge rule. `symmetry = :x` closes the mirror pairs of the AMR passes for a mirror-symmetric problem; it is a logical-x rule and is refused on a mapped geometry.

### Time stepping and nonlinear iteration

The flow is quasi-static: each step solves Stokes once and advances the energy equation once. The energy equation uses variable-step BDF2, with backward Euler on the first step. With the step ratio `w = dt/dt_prev` the update reads

$$
\frac{a}{\Delta t}\theta^{n+1} + \mathbf u\cdot\nabla\theta^{n+1} - \nabla^2\theta^{n+1}
= \frac{b}{\Delta t}\theta^{n} - \frac{c}{\Delta t}\theta^{n-1} + \mathcal S,
$$

$$
a = \frac{2w+1}{1+w}, \qquad b = 1+w, \qquad c = \frac{w^2}{1+w},
$$

and the first step uses `a = b = 1/dt`, `c = 0`. The advection form is `:galerkin` by default; `:skew` is the skew-symmetric form the realistic card uses, and `:conservative` is also available. With latent heat on, the apparent capacity and the advective source are evaluated at the current iterate (`latent_scheme = :implicit`) or at the start-of-step temperature (`:lagged`); with `maxpic = 1` the two are the same sweep.

Each step runs a Picard loop of up to `maxpic` iterations with tolerance `pic_tol`, under-relaxation `pic_relax` and optional rejection when a trial worsens the clamp fraction or the residual. With `maxpic = 1`, which is what the production card uses, viscosity is lagged: the single flow solve uses the start-of-step temperature, so the step is first order in the viscosity coupling and deterministic. `pic_mode = :newton` replaces the loop with a damped Newton–Krylov solve on the coupled residual and falls back to Picard on failure. It supports `linear = :direct`, `linear = :mg` (matrix-free `Kgeo`/`Kp` tangent with an SPD Picard multigrid + Schur preconditioner built once per Newton iteration and Eisenstat–Walker Choice 2 FGMRES, Fraters et al. 2019; gates G304 and G306), and `linear = :auto`, works on `CartesianBox` and mapped geometries (including `PolarAnnulus` and `FreeSurfaceBox`), and supports full orthogonality across per-wall `wall_bc` (including `:open` walls and `(x, y, t)` closures), TALA/ALA `refstate` + `compress_p` + adiabatic/viscous-dissipation heating, exact 3-D `deviatoric = true` tangents, `H_half_life`, `nu_cbf`, `eta_ref`, `eta_multiplier`, `rho_multiplier`, `MaterialModel`, variable `k`/`H`/`G`, compositional buoyancy, and `:flux`/`:robin` thermal BCs.

The step size follows

$$
\Delta t = \mathrm{CFL}\,\frac{h_{\min}}{|\mathbf u|_{\max}},
$$

with `cfl = 0` meaning a fixed `dt0`. The update grows `dt` by at most 5% per step and shrinks it by at most 5% per step, with a hard override when the clamped step would still exceed the CFL limit; it is clamped to `[dtmin, dtmax]` and is computed from the first flow solve of the step, so an AMR pass that zeroes the velocity cannot freeze it. `cfl_tol` aborts the run when `umax*dt/hmin` exceeds a wall-CFL guard.

### Entropy viscosity

Oscillations are controlled by an elementwise entropy viscosity added to the energy operator, one value per leaf:

$$
\nu_e = c_{\mathrm{ev}}\frac{h_e^2 R_e}{\sigma},
\qquad
\nu_{\max} = c_{\max}|\mathbf u|\,h_e,
\qquad
\nu = \min(\nu_e, \nu_{\max}),
\qquad
h_e = \sqrt{2}\,h.
$$

Here `ev` is the entropy-viscosity coefficient, `ev_cmax` the cap coefficient, and `R_e` is the maximum over the leaf's quadrature points of the temperature-equation residual (multiplied by `|T - <T>|` when `ev_alpha = 2`); `sigma` is the global spread of the entropy residual. The viscosity is zero on the wall rows and is recomputed every step; for the first two steps, and whenever a variation vanishes, the code falls back to the maximum value. It is stored in the checkpoint because the previous step's energy operator cannot be rebuilt without it. `ev = 0` switches it off; the production card uses `ev = 0.11`, `ev_cmax = 0.052` and `ev_alpha = 2`.

## Adaptive mesh refinement

### The indicator

The default indicator is the jump in the temperature gradient across leaf faces, plus a one-sided term on the Dirichlet walls:

$$
I_K = \frac{h}{2}\sum_{F\subset\partial K}\int_F [\![\nabla\theta\cdot\mathbf n]\!]^2\,\mathrm ds.
$$

The left and right walls of a box are insulating and contribute nothing; the top and bottom walls contribute a one-sided normal derivative, and that term is what resolves a thermal boundary layer. `amr_indicator = :velocity` applies the same construction to the two velocity components and sums them, and `:both` adds the two per-leaf indicators after each is normalised by its own total:

$$
j_{\mathrm{both}} = j_\theta + \frac{\sum_K j_{\theta,K}}{\sum_K j_{v,K}}\,j_{v,K}.
$$

Neither field dominates the marking, and at rest, where the velocity indicator vanishes, `:both` reduces exactly to `:theta`. `:theta` is the default: it puts the fine leaves in the wall strips, while `:velocity` refines the interior, so the choice follows the observable you intend to report. A measured comparison covered one developed state and does not establish a ranking, so keep the default unless you have a reason.

### The balanced cycle

The only adaptive policy is the balanced cycle. Its thresholds are cumulative error fractions computed exactly by sorting the indicator:

$$
\tau_r = \text{indicator at the } \texttt{refine\_frac}\cdot\text{total point from above},
\qquad
\tau_c = \text{indicator at the } \texttt{coarsen\_frac}\cdot\text{total point from below},
$$

$$
\tau_h = \min(\tau_c,\ 0.5\,\tau_r).
$$

A leaf is refined when its indicator is at least `tau_r`, it is below `max_level` and it is not cooling down. A quartet is merged only when all four children are leaves, none is protected, every child is above the local minimum level, `max(indicator_child) <= tau_h` (the deadband that prevents a just-refined region from being merged straight back), and the mirror quartet passes the same test under `symmetry = :x`.

Coarsening is funded, not unconditional: the cycle pays for a Dörfler refinement set by merging the lowest-error eligible quartets, capping the leaves dropped per cycle at `round(coarsen_frac*n0)`. This is the "budget exchange": refinement is not blocked by `max_leaves`, because a slot is freed by a merge when one is available; only when no eligible quartet is left does the refinement loop stop, and the report marks `budget_limited`. `amr_coarsen_gate = true` adds the 2:1 coarsening pre-check, so a quartet is merged only when its parent's external faces keep the 2:1 rule after the whole pass; the post-merge `balance!` then has nothing to split in the merged region (`recirc == 0`).

`amr_hysteresis` is a cooldown in AMR cycles: a quartet that was just merged is not split again, and a leaf that was just created is not merged again, for that many cycles. It is state, not configuration, and is restored with the mesh on a checkpoint restart.

Two hard limits apply after every cycle: the depth cap `max_level` and the leaf cap `max_leaves`. Against the leaf cap the cycle exchanges budget as described; the driver additionally enforces the cap with a final merge pass if the exchange could not reach it. `amr_passes` reruns the indicator/refine/transfer cycle on the same time level.

### The wall rule

The wall rule forces every leaf within `wall_strip` of a Dirichlet wall, and the wall rows themselves, back to at least `wall_min_level` after every cycle, then enforces the leaf cap. It exists because the indicator alone leaves the top wall under-refined while the interior reaches its highest level, and the pointwise `Nu_top` then differs materially from the wall-refined value. `wall_min_level = 0` turns the rule off. The strip is a physical distance from the wall: the Cartesian rows on the box, the physical height on a mapped geometry.

### The opt-in max-level fallback

`amr_cap_aware` is an **opt-in** fallback for one specific stall: the standard Dörfler marked prefix is entirely at `max_level`, so the cycle can refine nothing and the mesh freezes. When it triggers, the cycle substitutes the capped prefix **one-for-one**: it takes the same number of leaves from the admissible universe (`level < max_level`, not cooling down), highest indicator first, and keeps the standard marked cardinality. The effective refine threshold is the lowest marked indicator and the effective target is the sum of the marked indicators, and those effective values then drive the coarsen gate, the budget exchange and the refine pass. The fallback never rewrites the marking on a cycle that makes progress. It requires `amr_coarsen_gate = true`, and the library keyword defaults to `false`, which leaves every historical trajectory bit for bit unchanged.

This is a **progress fallback, not a standard Dörfler property**: the literature and the mature codes (deal.II and ASPECT) truncate capped marks and accept stagnation, while this fallback fires only on a cycle that would otherwise make zero progress. It is not a fix for a leaf-budget stall (raise `max_leaves`) or a depth rule (raise `max_level`).

The shipped annulus demonstration enables the fallback as its production setting: `examples/annulus_realistic_demo.jl` defaults `ANN_REAL_CAP_AWARE` to on for that card, while the solver keyword it forwards remains off by default. The measured full-window run removed a 28-frame frozen mesh, reached 833 steps to `t = 1.200909e-4` with 29 872 leaves under a 30 000-leaf budget and 43 fallback cycles, and recorded `Ra_interior = 3.501e7`. The option is recorded in the run configuration and compared on restart, so a resume cannot switch it silently.

### The AMR pass and state transfer

Every `amr_every` steps the driver runs one AMR pass: it marks leaves, executes the balanced cycle, enforces the caps, rebuilds the Stokes and energy operators for the new tree, transfers the state, zeroes the velocity and drops stale multigrid tree entries. The fields that move between meshes are the two BDF2 temperature levels, the strain-weakening field at its two levels and the Maxwell stress components; the pressure is not transferred and the entropy-viscosity field is recomputed on the new mesh. `transfer_mode = :nodal` restricts and interpolates pointwise; `transfer_mode = :l2` uses the global L2 projection for coarsening. On a mapped geometry the nodal transfer evaluates the old field at the new node's logical position and is exact for a logical polynomial of the space's degree.

`initial_refine` runs that many balanced cycles on `theta0` before the first time step, which is the clean-protocol path for a high-Rayleigh run: the boundary layer is resolved at `t = 0` instead of being inherited from a coarse start. When `theta_ic` is given, the analytic initial condition is re-sampled on each refined tree instead of transferring the coarse field.

## Linear solvers

### The direct path

The direct path forms the reduced saddle

$$
K_{\mathrm{red}}\,\mathbf u + B^{\mathsf T} p = \mathbf f,
\qquad
B_s\,\mathbf u = 0,
$$

after constraint and boundary elimination, factorises it with UMFPACK, and checks the true reduced residual. A wall-refined free-slip tree can make the unshifted factorisation unstable, so the path walks a diagonal-shift ladder: relative shifts of `1e-12`, then `1e-10`, then `1e-8`. If no rung is accepted, a few GMRES refinement iterations against the unshifted operator, preconditioned by the best rung, polish the iterate. Two smaller shifts, `1e-14` and `1e-13`, are tried first when the unshifted factorisation has lost the solution outright, and again as a last resort before the step fails. `stokes_scaling = :equilibrated` first tries the symmetric equilibration `S -> DSD`, which lifts near-null pressure modes above the round-off floor and engages only on a solve that would otherwise enter the ladder. The direct path is the only bitwise-reproducible one, so a bitwise reference pins it explicitly.

### The matrix-free multigrid path

The multigrid path is a block-triangular preconditioner for flexible GMRES: a geometric V-cycle for the velocity block with h-coarsening of at least 1.5 per level, damped-Jacobi smoothing, and every level built from the leaf-local matrix-free apply; and a three-factor w-BFBT approximation of the pressure Schur complement. FGMRES restarts every 100 iterations and is capped at 500, stopping on the true reduced-saddle residual against `mg_tol`. The matrix-free operator is assembled level by level and its per-level kernels are applied without a global matrix; the level cache reuses hierarchy and operator data when the tree and the sampled viscosity have not moved.

`mg_tol` is independent of the driver's `stokes_tol`: `stokes_tol` is the gate a step must pass and `mg_tol` is the tolerance the Krylov solve aims at. The library defaults are `mg_tol = 1e-10` and `stokes_tol = Inf`; the realistic card passes `1e-8` and `1e-3`. `mg_operator`, `mg_vel_solver`, `mg_smoothing`, `mg_omega`, `mg_threads` and `mg_pressure_eta_tol` control the path; the defaults are the production matrix-free configuration.

### The `:auto` rule

`linear = :auto`, the default, resolves the path before assembly from two properties of the current saddle:

$$
N_{\mathrm{saddle}} = 2N_u + N_p,
$$

with `Nu` the velocity unknowns and `Np` the pressure unknowns, counted before hanging-node constraints and Dirichlet elimination. The contrast is sampled on a fixed `33 x 33` grid of the viscosity field the solve actually uses. The rules, in order, are:

| Condition | Choice |
|---|---|
| `N_saddle >= 20 000` | Multigrid, at any viscosity contrast. |
| Contrast at most 100 and `N_saddle >= 2 000` | Multigrid. |
| Everything else | The direct path, which is also the bitwise path, so ties go there. |

Once `:auto` picks multigrid it also forces `mg_operator = :matrixfree` and `mg_threads = min(8, Threads.nthreads())`. If that solve misses `stokes_tol` or throws, the same solve is redone on the direct path and counted in `LAST_AUTO_FALLBACK`; the run continues and the count is printed as `auto_fallbacks` at the end. An explicit `linear = :mg` has no such net and fails loudly. The resolution is reported in `LAST_SEMSTOKES_AUTO_CHOICE`.

The library also keeps two historical paths: `:schur_cg` (CG on the Schur complement, with `schur_maxiter` and `schur_precond`) and `:lagged` (a reused direct factorisation). Neither is used by the production cards, and both are refused when any wall is `:open` and on a mapped geometry.

## Parameters

The tables below are the lookup: the driver keywords of `run_semquad_simulation` with their library defaults, the fields of the `Params` card, the realistic card's environment variables, the settings that card fixes in code, and its modes. "—" means the library default is used unchanged.

### Driver keywords

| Keyword | Default | Meaning |
|---|---|---|
| `p` | `2` | Velocity polynomial order `Q_p`; pressure is `Q_{p-1}`. Must be at least 2. |
| `geom` | `CartesianBox(qt)` | Geometry: `CartesianBox`, `PolarAnnulus`, another `AbstractGeometry`, or `:annulus` to build one from the next four keywords. |
| `annulus_R0`, `annulus_R1` | `1.22`, `2.22` | Annulus radii; `R1 - R0` must equal 1. |
| `annulus_Phi` | `0.5*pi` | Angular extent, in `(0, 2*pi]`; the closed ring needs `2*pi`. |
| `annulus_seam` | `:wall` | `:wall` (wedge or cut ring) or `:periodic` (closed ring; needs `Phi = 2*pi` and a tree built with `seam = :periodic`). |
| `annulus_ic` | `:none` | `:firedrake` or `:aspect` annular initial condition; needs `geom = :annulus` and cannot be combined with `theta_ic` or `restart_from`. |
| `maxsteps` | `10000` | Absolute step number to stop at. |
| `tstop` | `1e-3` | Stop at this nondimensional time. |
| `dt0` | `1e-4` | Initial step; the first CFL update cuts it immediately when `cfl > 0`. |
| `dtmax`, `dtmin` | `Inf`, `1e-14` | Bounds of the adaptive step. |
| `dt_growth` | `1.05` | Maximum growth factor of `dt` per step. |
| `cfl` | `0.0` | CFL number of the step update; `0` keeps `dt = dt0`. |
| `cfl_tol` | `Inf` | Abort the run when `umax*dt/hmin` exceeds this wall-CFL guard. |
| `maxpic` | `1` | Picard iterations inside a step. |
| `pic_tol` | `1e-6` | Picard convergence tolerance on the temperature change. |
| `pic_relax` | `1.0` | Picard under-relaxation in `(0, 1]`. |
| `pic_adapt`, `pic_relax_min`, `pic_eta_relax`, `pic_u_relax` | `false`, `0.05`, `1.0`, `1.0` | Adaptive relaxation, strain-rate averaging and velocity under-relaxation of the Picard loop. |
| `pic_div_window`, `pic_div_factor` | `0`, `10` | Divergence detector of the Picard loop. |
| `pic_mode` | `:picard` | `:picard` or `:newton`; the Newton path is a research option (see its restrictions in [Discretisation](#discretisation)). |
| `pic_reject`, `pic_reject_clamp`, `pic_reject_res`, `pic_reject_max` | `false`, `0.25`, `10`, `4` | Reject a Picard trial when the clamp fraction or the residual grows, and redo it with a halved relaxation. |
| `pic_diag` | `false` | Record the Picard diagnostics. |
| `newton_maxit`, `newton_krylov`, `newton_restart`, `newton_ls`, `newton_geo_safety` | `15`, `80`, `30`, `8`, `0` | Newton controls, inert while `pic_mode = :picard`. |
| `advection` | `:galerkin` | `:galerkin`, `:skew` or `:conservative` advection of the energy equation. |
| `ev`, `ev_cmax`, `ev_alpha` | `0.0`, `0.052`, `2` | Entropy viscosity: coefficient, maximum cap and residual variant. `ev = 0` switches it off. |
| `mass_form` | `:anelastic` | Mass form with a reference state: `:anelastic` (ALA) or `:boussinesq` (TALA). Inert without a `refstate`. |
| `phases` | `[]` | Vector of `PhaseTransition`; empty switches phase buoyancy and latent heat off. |
| `latent_scheme` | `:implicit` | `:implicit` or `:lagged` evaluation of the latent terms. |
| `weak_chi0` | `0.0` | Initial strain-weakening field; active only when the weakening parameters are set. |
| `amr_every` | `0` | Steps between AMR cycles; `0` freezes the mesh. |
| `amr_indicator` | `:theta` | `:theta`, `:velocity` or `:both` indicator field. |
| `amr_passes` | `1` | Indicator/refine/transfer passes per AMR cycle. |
| `refine_frac`, `coarsen_frac` | `0.2`, `0.0` | Cumulative-error shares of the balanced cycle, from above and from below. |
| `amr_hysteresis` | `1` | Cooldown of the balanced cycle, in AMR cycles. |
| `amr_coarsen_gate` | `true` | The 2:1 coarsening pre-check. |
| `amr_cap_aware` | `false` | Opt-in max-level progress fallback; requires `amr_coarsen_gate = true`. |
| `max_level`, `max_leaves` | no cap | Depth cap and hard leaf cap; no cap by default. |
| `wall_min_level`, `wall_strip` | `0`, `0.1` | Wall rule: minimum level and strip width; `wall_min_level = 0` turns it off. |
| `symmetry` | `:none` | `:none` or `:x` mirror closure of the AMR passes. |
| `transfer_mode` | `:nodal` | `:nodal` or `:l2` transfer between meshes. |
| `initial_refine` | `0` | AMR cycles applied to the initial condition before the first step. |
| `theta_ic` | `nothing` | Analytic initial condition re-sampled on every refined tree. |
| `hotspot_weight`, `hotspot_frac`, `hotspot_min_level`, `hotspot_mode`, `hotspot_zmin` | `0`, `0.5`, `0`, `:theta`, `0` | Hotspot refinement rule; off by default. Refused on a mapped geometry. |
| `top_wall_level`, `top_wall_frac` | `0`, `0.5` | Top-wall refinement rule; off by default. Refused on a mapped geometry. |
| `zero_side_eta`, `side_strip` | `false`, `0.05` | Side-strip viscosity zeroing; off by default. Refused on a mapped geometry. |
| `linear` | `:auto` | `:auto`, `:direct`, `:mg`, or the historical `:schur_cg`/`:lagged`. |
| `stokes_tol` | `Inf` | Abort the step above this true reduced-saddle residual; also the `:auto` fallback and the direct path's acceptance tolerance. |
| `stokes_scaling` | `:none` | `:none` or `:equilibrated` direct-saddle equilibration. |
| `schur_maxiter`, `schur_precond` | `200`, `:mass` | Iteration cap and preconditioner of `linear = :schur_cg`. |
| `mg_operator`, `mg_vel_solver` | `:matrixfree`, `:vcycle` | Multigrid operator and velocity solver. |
| `mg_smoothing`, `mg_omega` | `:auto`, `nothing` | V-cycle schedule and smoothing factor; `nothing` uses the schedule's own value. |
| `mg_tol`, `mg_threads` | `1e-10`, `1` | Outer multigrid tolerance and thread count; `:auto` overrides the thread count to `min(8, nthreads)`. |
| `mg_pressure_eta_tol` | `1.0` | Rebuild threshold of the cached pressure block when the sampled viscosity drifts. |
| `nu_cbf` | `false` | Append the consistent-boundary-flux Nusselt pair to the history (box and mapped geometries, including `PolarAnnulus`). |
| `extdiag` | `false` | Append the exact energy-identity residual `resid_A` to the history (box and mapped geometries, including `PolarAnnulus`). |
| `nu_undefined` | `:refuse` | What the history does when the mapped per-wall Nusselt pair is undefined: `:refuse` or `:nan`. |
| `corotation_guard`, `regime_report` | `true`, `true` | Report the co-rotation validity band and the Maxwell viscosity regime; inert at `shear_modulus = 0`. |
| `eta_ref_scale` | `nothing` | Dimensional scale set `(rho, g, alpha, dT, d, kappa)` for the `eta_ref` report; with it the report also prints `eta_0` in Pa s. |
| `steady_tol`, `steady_window`, `tmin`, `steady_vrms` | `Inf`, `5`, `0.0`, `false` | Steady-state stop: after `t > tmin`, stop once the relative temperature and Nusselt changes (and, with `steady_vrms`, the Vrms change) stay below `steady_tol` for `steady_window` steps. |
| `tavg_start` | `Inf` | Start of the running time average returned as `avg`; `Inf` disables it. |
| `restart_from` | `""` | Checkpoint to resume from. |
| `restart_physics` | `:refuse` | `:refuse` or `:allow` for a checkpoint written with other physics parameter values. |
| `checkpoint_path`, `checkpoint_every` | `""`, `0` | Where and how often to write a checkpoint; `0` writes only at the end. |
| `checkpoint_meta` | empty | Free-form provenance metadata stored in the checkpoint. |
| `callback` | `nothing` | Function called after every step with the current state; the shipped cards use it to write frames. |
| `verbose` | `false` | Print the per-step lines. |
| `profile_steps` | `false` | Fill `SEMQUAD_STEP_PROFILE` with the per-step timing breakdown. |

### The `Params` card

| Field | Default | Meaning |
|---|---|---|
| `Ra`, `H` | `1e4`, `0.0` | Rayleigh number and volumetric heating. |
| `H_half_life` | `Inf` | Half-life of the radiogenic source; `Inf` keeps `H` constant. |
| `eta_law` | `:const` | Viscosity law; `run_semquad_simulation` accepts every law except `:const`. |
| `deta_T`, `eta_b`, `eta_c`, `eta_E`, `eta_T0`, `eta_const` | `1.0`, `0.0`, `0.0`, `0.0`, `0.0`, `1.0` | Parameters of the non-composite laws, each in the units [Rheology](#rheology) states. |
| `comp_Ad`, `comp_Ed`, `comp_Vd`, `comp_As`, `comp_Es`, `comp_Vs` | `0`, `0`, `0`, `0`, `0`, `0` | Composite-law prefactors, activation energies and activation volumes. |
| `comp_n`, `comp_Tcut`, `comp_eps_min` | `3.0`, `0.0`, `1e-12` | Stress exponent, temperature floor and strain-rate floor of the composite law. |
| `comp_rule` | `:isostress` | `:isostress` (ASPECT) or the legacy `:isostrain`. |
| `tosi` | `nothing` | `TosiLaw(...)` for `eta_law = :tosi`; it carries its own plastic branch. |
| `eta_min`, `eta_max` | `-Inf`, `Inf` | Absolute viscosity bounds, applied after the law and before the `eta_ref` normalisation. |
| `eta_soft` | `0.0` | Smooth-floor width of the lower bound; `0` is a hard clip. |
| `eta_ref` | `1.0` | Rayleigh-number reference viscosity. |
| `eta_custom` | `nothing` | Stored but unwired; no solver path reads it. |
| `eta_multiplier` | `nothing` | Multiplicative viscosity factor after the law, e.g. `weak_zone_factor(...)`. |
| `rho_multiplier` | `nothing` | Multiplicative density factor in the buoyancy and mass terms (sticky-air hook). |
| `bc` | `:free` | Global wall type, `:free` or `:rigid`. |
| `wall_bc` | all `:same` | Per-wall override in `(xminus, xplus, yminus, yplus)` order. |
| `wall_u`, `wall_un`, `wall_t`, `wall_tn` | all `nothing` | Per-wall tangential velocity, normal velocity, tangential traction and normal traction; semantics in [Boundary conditions](#boundary-conditions). |
| `Twall_top`, `Twall_bot` | `0.0`, `1.0` | Wall temperatures of the imposed temperature drop. |
| `side_thermal`, `Twall_left`, `Twall_right` | `:insulating`, `0.0`, `0.0` | Side-wall thermal condition and, for `:fixed`, the two temperatures. |
| `rho_heating`, `rho_cp` | `false`, `false` | Density-weighted heating and mass/advection weighting. |
| `Di`, `heating_adiabatic`, `heating_dissipation` | `0.0`, `false`, `false` | Dissipation number and the two heating switches. |
| `refstate` | `nothing` | Adiabatic reference state, `SemRefState(...)`; `nothing` is Boussinesq. |
| `rho_ref_weight` | `false` | Weight the energy matrices by the reference `rho*cp`. |
| `compress_p`, `compress_gamma` | `false`, `1.0` | Density-weighted pressure term of the anelastic momentum equation. |
| `deviatoric` | `false` | Use the 3-D deviatoric strain-rate projection in the stress and shear heating. |
| `yield_c`, `yield_phi`, `yield_taumax` | `Inf`, `0.0`, `Inf` | Drucker-Prager cohesion, friction angle and stress cap; the defaults switch yielding off. |
| `yield_c_grad`, `yield_mu_grad` | `0.0`, `0.0` | Depth gradients of cohesion and friction. |
| `yield_eps_min`, `yield_damper` | `1e-30`, `0.0` | Strain-rate floor and damper viscosity of the plastic branch. |
| `weak_f`, `weak_eps_ref`, `weak_heal_time`, `weak_mode` | `1.0`, `0.0`, `Inf`, `:rate` | Strain-weakening residual factor, reference plastic strain, healing time and accumulation mode. |
| `latent_L`, `latent_mode` | `0.0`, `:global` | Latent coefficient of the historical mode and the `:global`/`:per_phase` switch. |
| `shear_modulus` | `0.0` | Nondimensional elastic shear modulus `G`; `0` disables viscoelasticity. |
| `maxwell_corotation` | `:linear` | Co-rotational Jaumann integration mode: `:linear` (default, first-order) or `:exact` (2×2 matrix exponential `maxwell_stress_corotate_exact`, zero norm drift). |
| `supg`, `div_penalty` | `0.0`, `0.0` | Stored but unwired; no solver path reads them. |

`Params` validates the law and the card when it is constructed:

| Card or law | Refused input |
|---|---|
| `eta_law = :expT` | `deta_T <= 0`. |
| `eta_law = :expTz` | `eta_b <= 0`. |
| `eta_law = :arrhenius` | `eta_E < 0` or `eta_T0 <= 0`. |
| `eta_law = :composite` | missing or negative prefactors, `comp_n <= 0`, `comp_Tcut < 0`, `comp_eps_min <= 0`, `eta_T0 <= 0`, an unknown `comp_rule`, or an active Drucker-Prager yield surface. |
| `eta_law = :tosi` | a `tosi` field that is not a `TosiLaw`, or any of `yield_c`/`yield_phi`/`yield_taumax` set. |
| yielding | `yield_c < 0`, `yield_taumax <= 0`, `yield_eps_min <= 0`, `yield_phi` outside `[0, pi/2)`, depth gradients that make cohesion or friction negative, or an infinite `eta_min`. |
| strain weakening | `weak_eps_ref > 0` and `weak_f < 1` without an active yield surface. |
| `eta_ref` | not finite or not positive. |
| wall data | a value that would be silently dropped by the resolved wall type. |

### The realistic card's environment variables

| Variable | Default | Meaning |
|---|---|---|
| `CASE_OUT` | `out_julia/case_realistic` | Output root. |
| `CASE_STEPS` | `0` | Absolute step budget; `0` selects the mode default. |
| `CASE_FRAME` | `0` | Frame stride; `0` uses 5. |
| `CASE_LX`, `CASE_CX`, `CASE_CY` | `2.5`, `5`, `2` | Box width and base cells; keep `LX/CX = 1/CY` for square leaves. |
| `CASE_MAXLEV`, `CASE_MAXLEAVES` | `7`, `10000` | Depth and leaf caps. |
| `CASE_DT0`, `CASE_DTMAX`, `CASE_DTMIN` | `1e-6`, `5e-5`, `1e-9` | Time-step bounds. |
| `CASE_RA` | `1e5` | Rayleigh number. |
| `CASE_COMP_AD`, `CASE_COMP_AS` | `1.6240183119e5`, `2.6796419238e-1` | Composite prefactors; rescale by `Ra/Ra_new` when changing `Ra`. |
| `CASE_COMP_ED`, `CASE_COMP_ES` | `12`, `17` | Composite activation energies. |
| `CASE_ETA_MIN`, `CASE_ETA_MAX` | `1e-4`, `1e4` | Absolute viscosity bounds. |
| `CASE_ETA_REF` | `1.0` | Rayleigh-number reference viscosity. |
| `CASE_SHEAR_MODULUS` | empty (off) | Nondimensional elastic shear modulus `G`. |
| `CASE_LATENT` | `per_phase` | `per_phase` or the historical `global`. |
| `CASE_EV` | `0.11` | Entropy-viscosity coefficient. |
| `CASE_COARSEN` | `0.05` | Coarsening share of the balanced cycle. |
| `CASE_HYST` | `1` | Hysteresis cooldown. |
| `CASE_AMR_GATE` | `1` | The 2:1 coarsening pre-check; `0` disables it. |
| `CASE_INDICATOR` | `theta` | Indicator field: `theta`, `velocity` or `both`. |
| `CASE_SYMMETRY` | `none` | `none` or `x`. |
| `CASE_LINEAR` | `auto` | `auto`, `direct`, `mg`, `schur_cg` or `lagged`. |
| `CASE_STOKES_SCALING` | `none` | `none` or `equilibrated`. |
| `CASE_EXTDIAG` | `0` | `1` appends the `resid_A` history column; accepted only in a new output directory. |
| `CASE_WALL_BC` | empty (all `same`) | Four entries, each `same`, `free`, `rigid` or `open`. |
| `CASE_WALL_UN`, `CASE_WALL_T`, `CASE_WALL_TN` | empty (all `nothing`) | Four comma-separated constants each: normal velocity, tangential traction and normal traction per wall. |
| `CASE_WALLMIN`, `CASE_WALLSTRIP` | `5`, `0.1` | Wall rule: minimum level and strip width. |

### The realistic card's fixed settings and modes

| Setting | Value |
|---|---|
| `H` | `10` |
| `p` | `2` |
| `tstop` | `Inf` |
| `amr_every`, `refine_frac` | `5`, `0.2` |
| `cfl`, `dt_growth` | `0.5`, `1.05` |
| `maxpic`, `pic_tol` | `1`, `1e-6` |
| `advection`, `mass_form` | `:skew`, `:boussinesq` |
| `phases`, `latent_scheme` | the two transitions of [Governing equations](#phase-transitions-and-latent-heat), `:implicit` |
| `stokes_tol`, `mg_tol` | `1e-3`, `1e-8` |
| `ev_cmax`, `ev_alpha` | `0.052`, `2` |
| `checkpoint_every` | `200` |
| Frame grid | `256 x 256` |

| Mode | Default steps | What it does |
|---|---:|---|
| `(no argument)` | 150 | Runs `short`. |
| `smoke` | 10 | Ten steps from the initial condition, AMR at steps 5 and 10, frames at 1, 6 and 10, no checkpoint. |
| `short` | 150 | Stability check; writes `short.h5` every 200 steps and at the end. |
| `spinup` | 10 000 | Production spin-up with AMR; writes `spinup.h5` every 200 steps and at the end. |
| `freeze <ckpt>` | 20 000 | Copies the checkpoint to `frozen.h5` with `amr_every = 0`, then continues on the frozen mesh. |
| `wallrefine <ckpt>` | 2 000 | Writes a wall-refined seed under `seed/`, then continues it with AMR to `resume.h5`. |
| `resume <ckpt>` | 2 000 | Continues any checkpoint with AMR to `resume.h5`. |
| `symseed <ckpt>` | none | Writes a copy of the checkpoint with `symmetry` rewritten under `seed/`, and runs no steps. |
| default checkpoint argument | — | The four modes that take a checkpoint argument read `$CASE_OUT/spinup.h5` when it is omitted. |

## Output

### Return value and history

`run_semquad_simulation` returns a named tuple: `theta`, `t`, `steps`, `history`, `history_extra`, `qt`, `ss`, `ux`, `uz`, `pv`, `avg`, `weak`, `chi`, `chi_prev`, `txx`, `tyy`, `txy` and `cooldown`. `history` holds one row per step actually run and stays in memory: the shipped card writes it once at exit. `history_extra` names the columns appended after the fixed 18, in row order, so a writer cannot disagree with the row layout.

The fixed columns are:

| Column | Meaning |
|---|---|
| `t` | Nondimensional time at the end of the step. |
| `dt` | The step just taken. |
| `Nu_top`, `Nu_bot` | Wall Nusselt numbers of the box (or the per-wall pair on the annulus), as in [Governing equations](#governing-equations). |
| `Vrms` | Volume RMS of the velocity magnitude. |
| `meanT` | Volume mean of the full temperature `T = Tbar + theta`. |
| `N` | Number of scalar-space nodes on the mesh. |
| `leaves` | Number of quadtree leaves. |
| `div_max` | Maximum pointwise divergence of the velocity at the GLL nodes. |
| `hmin`, `umax` | Smallest leaf height and largest velocity magnitude. |
| `cfl` | `umax*dt/hmin`, the CFL number of the step. |
| `closure` | On the box, `Nu_top - Nu_bot - (H - Ibase)` plus the latent term's time derivative over the area, with `Ibase` the base-advection integral; on a mapped geometry the same steady balance is evaluated with the physical measure. It tends to zero at a steady state and is the enthalpy storage rate plus booking terms at a transient one. It is not a flux error. |
| `usrms_surf`, `umax_surf` | RMS and maximum velocity magnitude on the top wall. |
| `W`, `U` | Volume means of the buoyancy work and the viscous dissipation. |
| `balance` | `(Ra*W - U)/max(|Ra*W|, |U|)`, the relative residual of the mechanical balance. |

Optional columns are appended in this order: `closure_nolatent` when latent heat is active, `Nu_cbf_top` and `Nu_cbf_bot` with `nu_cbf = true`, and `resid_A` with `extdiag = true`. The realistic card has latent heat, so its default history is 19 columns wide: the 18 fixed ones plus `closure_nolatent`. The `Nu_cbf` pair is the steady consistent-boundary-flux family and `resid_A` is the exact residual of the quoted pointwise Nusselt pair against the scheme's own identity; both are opt-in because they change the file layout. A mapped geometry evaluates the same definitions with the physical measure; the annulus card keeps the CBF and exact-residual columns out of its history because its published Nusselt definition is the per-wall pair.

### Frames of the shipped cards

The solver itself does not write frames; the shipped cards do, in their callback, and each card documents its own stream. The realistic card writes one frame per `CASE_FRAME` steps, offset one step past every AMR cycle, plus a final frame:

| File | Content | Format |
|---|---|---|
| `frames/frame_NNNNN_T.bin` | The full temperature on a `256 x 256` grid; `x` varies fastest, then `y`. | Little-endian Float64, 512 KB. |
| `frames/frame_NNNNN_mesh.csv` | One line per leaf in leaf order `(level, ix, iy)`, columns `level,x0,y0,h`. | 17 significant digits. |
| `frames/frame_NNNNN_eta.bin` | `log10` of the viscosity the flow solve uses (`eta/eta_ref`), at the velocity nodes. | Float32, one value per node. |
| `frames/frame_NNNNN_speed.bin` | Velocity magnitude at the velocity nodes. | Float32. |
| `frames/frame_NNNNN_nodes.bin` | Coordinates of the velocity nodes, `x` then `y` per node. | Float32. |
| `frames/frame_meta.csv` | One row per frame: `frame,step,t,dt,N,leaves,nlev,Tmin,Tmax,Tmean,Nu_top,Nu_bot,Vrms,umax,eta_min,eta_max,eta_clip_frac,wall_s,ng`. | Appended and flushed after every frame. |

`nlev` is the number of distinct levels, `eta_clip_frac` the fraction of velocity nodes whose viscosity hit a bound, and `wall_s` the seconds since the frame writer was constructed. The annulus demonstration reuses the benchmark harness's own frame writer, whose stream is documented in that script; it is not the box frame layout.

### Logs and buffering

The program writes to stdout and stderr; `run.log` is a shell redirect and is not created by the program. Stdout is block buffered, and the realistic card's callback flushes it every 100 steps, so a redirected log lags by at most that much; errors go to stderr, unbuffered. The header, the two per-step lines, the AMR records and the closing `DONE`/`final` lines are the card's own format, shown in the [quick start](quickstart.md#smoke-test).

### Checkpoints

A run writes an HDF5 checkpoint when `checkpoint_path` is set, every `checkpoint_every` steps and once at the end. The content and the restart rules are in [Restart and checkpoints](#restart-and-checkpoints).

### ParaView export (VTU / PVD / HDF5+XDMF) and TOML parameter cards

For direct analysis in ParaView, VisIt, or PyVista on both box and mapped geometries (including 2:1-balanced AMR meshes and curved `PolarAnnulus` periodic rings):

- `export_vtu(path, sq; fields, vectors, cell_fields, p_field, sp, mode=:auto, encoding=:binary)` writes standard VTK XML UnstructuredGrid files (`VTK_BIQUADRATIC_QUAD` type `28` at `p = 2` and `p x p` bilinear `VTK_QUAD` type `9` sub-cells for general `p >= 2`), automatically interpolating Taylor–Hood pressure `p_field` from `sp` onto `sq` nodes, writing 3-component vectors `(vx, vy, 0.0)`, and tagging `"leaf_level"` CellData.
- `export_vtu_tracers(path, swarm)` writes a `VTK_VERTEX` (type `1`) point cloud for `TracerSwarm` with every compositional field and `"leaf_level"`.
- `export_pvd(path, entries)` writes a ParaView `.pvd` collection for `.vtu` time series.
- `export_xdmf(h5_path, xdmf_path, sq; ...)` and `export_xdmf_series(xdmf_path, snapshots)` write paired HDF5 heavy data (C-order `(N, 3)` / `(ncells, k)`) and XDMF v2.0 `Quadrilateral_9`/`Quadrilateral` XML metadata supporting varying AMR meshes across timesteps.
- `parse_toml_card`, `load_toml_card`, `save_toml_card`, and `make_card_mesh` provide strictly validated declarative TOML parameter cards (`TOML_CARD_SCHEMA_VERSION = 1`, stdlib `TOML`, zero third-party deps) covering `[meta]`, `[geometry]`, `[mesh]`, `[physics]`, `[rheology]`, `[tosi]`, `[refstate]`, `[[phases]]`, `[driver]`, `[amr]`, and `[tracers]`.

## Restart and checkpoints

### What a checkpoint holds

`restart_from` replaces the mesh, `p` and the initial state with the checkpoint's contents before the first step; `checkpoint_path` writes the continued run to its own file. `maxsteps` and `tstop` stay absolute. A same-card resume is bitwise identical to the uninterrupted run.

The HDF5 file holds the state needed to continue the trajectory:

| Content | Shape or meaning |
|---|---|
| `leaves` | `3 x nleaves` Int32: level, `ix`, `iy` of every leaf, sorted. |
| `theta`, `theta_prev` | The two BDF2 temperature levels on the scalar nodes. |
| `ux`, `uz` | Velocity components on the scalar nodes. |
| `pv` | Pressure on the pressure space. |
| `txx`, `tyy`, `txy` | Optional Maxwell stress history; written when `shear_modulus > 0`. |
| `ev` | Optional entropy-viscosity field, one value per leaf. |
| `weak`, `weak_prev` | Optional strain-weakening field at its two levels. |
| `cooldown_no_refine`, `cooldown_no_coarsen` | Optional AMR hysteresis state, one column per leaf key, plus the integer `cooldown_cycle`. |
| `tracer_x`, `tracer_y`, `tracer_C`, `tracer_names` (+ optional `tracer_chi`, `tracer_txx`/`tracer_tyy`/`tracer_txy`) | Optional Lagrangian PIC tracer coordinates, composition matrix (`nfields x nparticles`), field names, and particle-borne plastic strain / Maxwell stress history; written when `tracers !== nothing`. |
| `fs_xs`, `fs_top_h`, `fs_bot_h` (+ `fs_kind`, `fs_spline_bc`, `fs_ale_smoothing`, `fs_ale_stiff_wall`, `fs_h_res`, and annular `fs_R0`/`fs_R1`/`fs_Phi`/`fs_seam` attributes) | Optional ALE `FreeSurfaceBox` or `FreeSurfaceAnnulus` spline knot coordinates, top/bottom elevations, and harmonic-smoothing metadata; written when running on a free-surface geometry. |
| `dg_vals`, `dg_names`, `dg_bounds` / `comp_ev`, `comp_ev_prev` | Optional Eulerian DG-SEM (`(p+1)^2 x nleaves x nfields`) or CG-EV (`N x nfields`) compositional fields; written when `dg_fields` or `comp_ev_fields` is active. |
| `grain_size`, `grain_size_prev` | Optional paleowattmeter grain-size fields at the two BDF2 levels; written when grain-size evolution is active. |
| Attributes | `format_version`, `quast_version`, `t`, `dt`, `dt_prev`, `step`, `p`, `maxlevel`, `nx0`, `ny0`, `Lx`, `seam`, `cooldown_cycle`, `velocity_stale`, `fs_*`, `T_cmb`, `q_cmb_prev`, `melt_extracted`, free-form metadata (`meta`), and `config`: the trajectory-affecting settings as newline-separated `key=value` strings. |

A checkpoint is about 2 MB at the production state, and about 2.7 MB with a Maxwell stress history. `velocity_stale` marks a final checkpoint whose last step ran an AMR cycle: the stored velocity is a diagnostic re-solve, and a restart zeroes it so the trajectory continues from the state the uninterrupted run would have had.

**Container schema versioning and migration.** `CHECKPOINT_FORMAT_VERSION` (currently `2`, stored in the HDF5 root attribute `format_version`, alongside the informational `quast_version` attribute) versions the on-disk HDF5 container layout separately from `physics_revision` (which lives inside `config` and versions the physical equations). Legacy checkpoints written before explicit versioning carry no `format_version` attribute and are loaded transparently as version `1` with bitwise-identical restarts; `load_semquad_state` exposes the detected integer in its returned `format_version` field. Schema changes are additive, and a checkpoint written by a newer container version (`format_version > CHECKPOINT_FORMAT_VERSION`) or with an invalid/missing required field is refused with an `ArgumentError` rather than silently misread.

### The configuration guard

The guard compares the checkpoint's stored `config` against the settings of the live call, key by key, and refuses to start on any difference:

```text
ArgumentError: restart configuration mismatch in /path/resume.h5:
  symmetry: checkpoint=none, current=x
  wall_min_level: checkpoint=0.0, current=5.0
```

The compared keys cover the AMR policy (`amr_every`, `amr_passes`, `refine_frac`, `coarsen_frac`, `max_leaves`, `max_level`, `wall_min_level`, `wall_strip`, `symmetry`, `transfer_mode`, `amr_hysteresis`, `amr_coarsen_gate`, `amr_cap_aware`, `amr_indicator`, `amr_policy`, the hotspot and top-wall keys, `zero_side_eta`, `side_strip`); the energy step (`advection`, `ev`, `ev_cmax`, `ev_alpha`, `latent_scheme`); the nonlinear and time-step controls (`maxpic`, `pic_tol`, `pic_relax`, `pic_mode`, `pic_reject`, `cfl`, `dtmax`, `dtmin`, `mass_form`, `deviatoric`); the linear-path choice `stokes_scaling`; the geometry identity; the physics revision; and every `Params` value that can reach the equations. A key that an older checkpoint does not carry is skipped by the comparison, which is why adding a key does not invalidate historical files; the comparison also iterates over the checkpoint's keys, so a setting added to the code after the file was written is not compared.

`physics_revision` is a property of the physics code, not of a parameter: a checkpoint written under another revision is refused. A file with no revision marker is resumed with a warning that states whether it carries a Maxwell stress history, the only state the revision change can affect.

`geometry` is a hard refusal in every mode: a checkpoint written under one geometry cannot be resumed under another. A checkpoint without a `geometry` key was written by the box, so it can be resumed by a box run but never by a mapped one.

### Physics changes and `restart_physics`

A differing key whose value is a *physics parameter* means the stored state was produced by other equations. The default `restart_physics = :refuse` raises an `ArgumentError` that names every differing key with its checkpoint and live values. `restart_physics = :allow` is the explicit continuation protocol: it warns once with the same list, resets the first resumed step to `dt0` (keeping `theta_prev` and the rest of the BDF2 history) and continues. The reset is the point of the protocol: a checkpoint's `dt` was CFL-limited for the checkpoint's flow, and inheriting it into stronger physics is a measured blow-up. A numerics or trajectory mismatch, a geometry change and a physics-revision change are refused in both modes.

The settings that are *state* rather than configuration are restored with the file and not compared: `p`, the mesh, the AMR cooldown and the BDF2 levels. `dt0`, `dt_growth`, `initial_refine`, `linear`, `mg_tol`, `mg_threads` and the other solver settings are neither stored nor compared, so a checkpoint can be continued on a different linear path or with a different checkpoint cadence; `stokes_scaling` is the exception, stored with a defined default (`none`) so switching it on for an old chain is refused instead of silently changing a failing solve.

### Seed modes

The realistic card ships three seed modes for the common intentional changes: `freeze` copies a checkpoint and rewrites only `amr_every` to zero; `wallrefine` rewrites `wall_min_level`, `wall_strip`, `max_leaves`, `ev` and `symmetry` and refines the wall strips in the seed; and `symseed` rewrites only `symmetry`. The source checkpoint is never modified, the new file carries the rewritten configuration strings, and the guard then checks everything else against the resumed run. The other card knobs are ordinary restart keys: repeat the stored values or start a new run.

## Threads and memory

Start Julia with `--threads=N`. Single-node multi-threading accelerates the matrix-free V-cycle (`mg_threads`, with `linear = :auto` setting `mg_threads = min(8, Threads.nthreads())`), matrix-free `Kgeo`/`Kgeo'` and energy/viscosity assembly (`assemble_threads`), PIC tracer advection/relocation/history/projection (`tracer_threads`), and DG-SEM advection (`dg_threads`), all deterministically reproducing serial runs bit-for-bit (gate `G315`). The direct factorisation is serial UMFPACK. An explicit `linear = :mg` keeps `mg_threads = 1` unless the caller sets it, and at one thread the auto path warns once and runs the V-cycle serially.

**Concurrent parameter sweeps (`SolverContext`).** To run independent simulations concurrently in one Julia process (e.g., `Threads.@spawn` parameter sweeps across Rayleigh numbers or rheologies), give each task its own `SolverContext()`: pass `context = SolverContext()` to `run_semquad_simulation`, or wrap direct solver calls in `with_solver_context(ctx) do ... end`. Every internal cache, workspace, and diagnostic counter is isolated per context (`current_context()`, `reset_solver_context!`), so concurrent tasks do not race on global state and reproduce serial runs bit for bit; when no custom context is active, calls route to `DEFAULT_CONTEXT` with zero overhead.

The measured production numbers on eight threads, at the 10 000-leaf state, are:

| Measurement | Value |
|---|---|
| Warm Stokes solve, matrix-free multigrid | about 1.36 s |
| Warm Stokes solve, sparse direct | about 3.37 s |
| Warm step, multigrid | about 3.6 s, of which 3.1 s is the Stokes solve, 0.31 s the energy assembly and solve, 0.14 s the work and dissipation terms and 0.04 s the diagnostics |
| Solve speed-up over one thread | 1.30-1.42x for the full solve, 1.77-2.05x for the V-cycle |
| Peak resident memory, multigrid, eight threads | about 1.3 GB |
| Peak resident memory, direct | about 2.4 GB |

The memory figures are process peaks, so they include the Julia runtime and the loaded state. Plan on 2 GB of free memory for a default run and 3 GB for the direct path. At the 10 000-leaf cap the multigrid path needs about half the memory of the direct factorisation, which is the reason to prefer it on a memory-limited machine.

Disk is dominated by frames. Each box frame is five files whose size follows the tree (the temperature grid is fixed at 512 KB), and a checkpoint is about 2 MB. The frame count follows `CASE_FRAME`; a two-thousand-step run at stride 5 writes 401 of them.

The scaling is a single-process story: there is no distributed-memory parallelism, and a problem that does not fit one node's memory does not fit this code at all. The measured per-leaf memory on the annulus ladder grows by 63-69 kB per leaf, which is why the largest recorded benchmark rung (196 608 leaves) needs 13.7 GB.

## Limits and troubleshooting

The [validation scope](validation.md#scope-and-limits) is the full list of what the solver does not implement; the sections of this page state the model's own limits. The table below collects the ones a user is most likely to meet, together with where the answer lives.

| Limit or symptom | What it means | What to do |
|---|---|---|
| Three dimensions, 3-D spherical shell, distributed MPI | Outside the 2-D single-node model class (2-D axisymmetric spherical shell `AxisymmetricShell`, discontinuous pressure `SemDGP`, ALE `FreeSurfaceBox`/`FreeSurfaceAnnulus` + Newton–FSSA, 2-D `ThermoTable`, Katz 2003 melting, two-phase compaction, 1-D core cooling, and discrete adjoints are supported in gates `G309`–`G315`). | [Validation §Scope](validation.md#scope-and-limits). |
| A keyword refused on any mapped geometry | The mapped path supports `linear = :direct`, `:mg` and `:auto`, `pic_mode = :picard` and `:newton`, `symmetry = :none`, `refstate`/EOS, `shear_modulus > 0` (`maxwell_corotation = :linear`/`:exact`), `rho_multiplier`, `nu_cbf`, `extdiag`, `:flux`/`:robin` thermal BCs, and none of the Cartesian-y AMR policies (`top_wall_level`, `hotspot_*`, `zero_side_eta`). | Drop the unsupported keyword or run the box. |
| A keyword refused on the periodic annulus | `side_thermal = :fixed` is supported on `:wall` wedges but refused on `:periodic` rings because the periodic seam is an interior identification, not a boundary wall. | Keep `side_thermal = :insulating` on a closed ring, or use a `:wall` wedge. |
| `annulus` card refused at setup | `R1 - R0` must be 1, the tree seam must match the geometry, and a closed ring needs `Phi = 2*pi` with a periodic tree. | Build the card as [Governing equations](#the-2-d-polar-annulus) describes. |
| Nusselt pair refused on the annulus | The H-inclusive base flux reverses at the inner circle above `H_crit ~ 2.4127`. | Keep `H` below the limit, or pass `nu_undefined = :nan` for a demonstration that does not use the pair. |
| A Nusselt number that moves with resolution | The wall value is a one-sided gradient inside a boundary layer thinner than the wall element. | Use the wall rule, keep at least two (preferably four) wall cells across the layer, and run a resolution check before quoting. |
| `stokes_tol` abort | The step's true reduced residual exceeded the gate. | `linear = :direct`, then `stokes_scaling = :equilibrated`; if a direct solve still misses, the state is hard at this resolution. [Quick start §When something goes wrong](quickstart.md#when-something-goes-wrong) has the recovery. |
| `auto_fallbacks` rising | Each event is one solve redone on the direct path; the run continues. | No action; investigate only if the count grows without bound. |
| Restart refused | A compared setting differs from the checkpoint's. | Repeat the stored values, use a seed mode, or `restart_physics = :allow` for a physics change; [Restart and checkpoints](#restart-and-checkpoints). |
| Out of memory | The process is killed or throws `OutOfMemoryError`. | Stay on `linear = :auto` (multigrid), lower `max_leaves`/`max_level` in a new run, or raise the process memory limit. |
| `closure` not zero at a steady state | It is an enthalpy rate plus booking terms, not a flux error. | [Output](#output) defines the column; use `resid_A` for the exact residual of the quoted pair. |
| A steady-state run that does not stop | `steady_tol` is `Inf` unless the card sets it, and the criterion needs `t > tmin`. | Set `steady_tol`, `steady_window` and `tmin`; on a mapped card with `nu_undefined = :nan` the criterion cannot fire. |
| The full suite | The canonical record of the last run is [test/README.md](../../test/README.md); it includes two documented environment gates that report as `broken`. | Run `julia --project=. --threads=8 test/runtests.jl`. |

**Before quoting any number, run a resolution check on the quantity you intend to quote.** Convergence is necessary and does not by itself validate an answer; the measured deviations and their uncertainties are on the [validation page](validation.md).

## Next

[Examples](examples.md) — the shipped cases, each with its command and the number to check. [Validation](validation.md) — the benchmark and cross-code evidence, the three Nusselt conventions and the scope. [Public API Reference](../api.md) — the stability-tiered index of exported and qualified public symbols. [Architecture](../architecture.md) — the code layout, the six layers and one time step. [FAQ](faq.md) — the questions that remain after the first run.
