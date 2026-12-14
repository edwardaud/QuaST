# Public driver API: `run_semquad_simulation` and the geometry resolver.
# The 293-line user docstring moves verbatim with the wrapper; the internal
# `_run_semquad_simulation(qt, pr, theta0, geom; ...)` stays in run.jl.

"""
    run_semquad_simulation(qt, pr, theta0; p=2, tstop, dt0,
                           geom=CartesianBox(qt), linear=:auto, amr_every=0,
                           refine_frac=0.2, coarsen_frac=0.0, maxsteps=10000,
                           advection=:galerkin, cfl=0.0, verbose=false,
                           kwargs...)

Run the 2-D Boussinesq convection loop on a quadtree.  `theta0` is the
perturbation on the conductive base `Tbar` and must vanish on the top/bottom
walls (the energy solve imposes homogeneous Dirichlet data there); the sides are
insulating, and the velocity is free-slip.  `eta_law` may be `:expT` (temperature
only) or `:expTz` (temperature + depth, ASPECT nondimensional law); `:expTz`
requires `eta_b`/`eta_c`.  `amr_every > 0` triggers one
indicator/refine/coarsen/transfer cycle every `amr_every` steps, using the
balanced policy of [`amr_cycle_balanced!`](@ref) (the only adaptive policy;
`refine_frac`/`coarsen_frac` are its cumulative-error thresholds).
`amr_passes > 1` reruns the
indicator/refine/transfer cycle on the same time level (a numerical budget;
default 1).  `max_leaves` is a hard post-balance leaf budget: the cycle pays for
a refinement by merging the lowest-error eligible quartet, and any over-budget
remainder is merged by the budget pass (default: no cap), so a comparison
against a static mesh can be made at a fixed DOF budget.  `max_level` caps
refinement at that quadtree level
(default: no cap); coarsening is unaffected.  `wall_min_level > 0` forces
leaves within `wall_strip` of the bottom/top walls back to at least that level
after every AMR cycle (the numerical boundary-refinement criterion; default 0).
`symmetry=:x` marks mirror leaves together (for symmetric benchmark/IC tests;
default `:none`).  `transfer_mode=:l2` uses the global L2 projection for
coarsening instead of pointwise nodal restriction (default `:nodal` for
backward-compatible tests).  `initial_refine > 0` runs that many
balanced AMR cycles on `theta0` *before* the first time step;
when `theta_ic(x,y)` is given, the analytic initial condition is re-sampled on
each refined tree instead of transferring the coarse initial field.  This is
the clean-protocol path for high-Ra runs: the boundary layer/plume is resolved
at t=0, rather than being inherited from a coarse static spin-up (default 0).
**Stage 0.5b2:** for the annulus the documented benchmark initial conditions are
selectable directly with `annulus_ic = :firedrake` (Davies et al. 2022 Eq. (41):
`T = (R1-r) + 0.02 cos(4 atan2(y,x)) sin(pi (r-R0))`) or `annulus_ic = :aspect`
(the ASPECT `spherical hexagonal perturbation`, angular mode 4:
`T = s + 0.2 s(1-s) cos(4 atan2(y,x))`, `s = (R1-r)/d`).  Both are *total*
temperatures; the driver converts them to the solver's perturbation
`theta = T - Tbar(r)` through the annulus radial base state and re-samples the
same closure after every AMR cycle.  The knob needs `geom=:annulus`, cannot be
combined with a user `theta_ic` or with `restart_from`, and defaults to `:none`
(the caller's `theta0`).  With `maxpic>1` the flow and energy are Picard-iterated;
`pic_relax` in (0,1] under-relaxes the theta update (`pic_relax=1` is the
original unrelaxed iteration).  With `cfl>0`
the step is updated from the current velocity and mesh (5% growth per step,
free shrink, hard CFL override); with `cfl=0` it stays at `dt0`.  If
`stokes_tol` is finite, the run errors out whenever the Stokes relative
residual exceeds it (default `Inf` keeps the old behaviour); set it to e.g.
`1e-6` for high-Ra production and raise `schur_maxiter` until it passes.
If `cfl_tol` is finite, the run errors out whenever `umax*dt/hmin` exceeds it
(a wall-CFL guard for level comparisons; default `Inf` keeps the old
behaviour).  `linear=:mg` is forwarded with `mg_operator`/`mg_vel_solver`, the smoother
`mg_smoother` (`:auto`/`:jacobi`/`:sgs`/`:vanka`), and
the V-cycle schedule keywords `mg_smoothing` (`:auto`/`:uniform`/`:taper`) and
`mg_omega` (`nothing` = the schedule's own default: 2/3 uniform, 0.55 taper);
before S3 stage 2 the driver only forwarded the first two, so a driver-level
rollback of the tapered schedule (`mg_smoothing=:uniform, mg_omega=2/3`) was
impossible.  `linear=:auto` (S6) is forwarded unchanged and resolved inside
each `solve_semquad_stokes_var` call from the current tree size and the
viscosity contrast of the eta field actually used (`semquad_choose_linear`;
MG additionally forces `mg_operator=:matrixfree` and
`mg_threads=min(8, Threads.nthreads())`).  **`linear=:auto` is the default**
since 2026-11-13: a driver call with no `linear` gets the
measured faster path per solve, and an `:auto` solve that resolves to `:direct`
is bitwise identical to the explicit `:direct` path (G191).  `linear=:direct` and `linear=:mg` remain selectable; `:direct` is the only
bitwise-reproducible path (G150), so a bitwise reference must pin it explicitly.
`pic_mode=:newton` supports `linear=:direct`, `:mg` (matrix-free SPD Picard GMG
+ Eisenstat–Walker FGMRES, G304) and `:auto`.  The decision and its reason are
exposed as `LAST_SEMSTOKES_AUTO_CHOICE` for logging.
`mg_pressure_eta_tol` (default
`SEMQUAD_PRESSURE_DEFAULT_ETA_TOL` = 1.0) is the pressure-block cache
threshold of §13.3/§19.1: the factors are rebuilt when the tree changes or the
sampled viscosity drifts by more than that relative amount (`Inf` = only on a
tree change; only for smoothly evolving viscosity, no phase change / no yield
onset).  `mg_threads > 1` forwards the S5-2 threaded matrix-free V-cycle
(`solve_semquad_stokes_var`'s `mg_threads`; bitwise identical to the serial
V-cycle).  The MG and solver keyword defaults
reproduce the previous behaviour exactly; only the `linear` default moved (to
`:auto`).
`stokes_scaling` (default `:none`) forwards the direct-path symmetric
equilibration to every Stokes solve
(`:equilibrated` enables it; it engages only when the historical unscaled
unshifted solve fails its health check, so a healthy solve stays bitwise
identical).  It is stored in the checkpoint's `run_config` and compared on
restart, because it can change the answer of a failing solve: a checkpoint
written before the keyword existed has no `stokes_scaling` key and is read as
`none`, so switching it on for an existing checkpoint chain is refused unless
that config string is rewritten.  `LAST_SEMSTOKES_SCALED[]` counts the solves
it answered.
`bc` is taken from `pr.bc` (`:free` free-slip or `:rigid`
no-slip, both walls).  `checkpoint_path`/`checkpoint_every` write an HDF5
checkpoint of the full state (quadtree and its maxlevel, theta, theta_prev, t,
dt, dt_prev, step, p) every `checkpoint_every` steps and once at the end; the
`AmrCooldown` hysteresis state (the two
cooldown dicts and the cycle counter) is written too, so a resume restores the
AMR cycle exactly.  `restart_from=<file>` replaces the mesh, p and initial
state with that state before the first step, so a restarted run is
bit-comparable with an uninterrupted one (`tstop`/`maxsteps` stay absolute); a
checkpoint without the cooldown data (every old file) loads an empty cooldown,
which is the historical restart behaviour.  The trajectory-affecting
settings (AMR cadence and fractions, wall/hotspot rules, advection, EV, Picard
controls, cfl, dtmax/dtmin) are stored with the state; a restart raises
`ArgumentError` listing every setting that differs from the live run, so a
resumed run cannot silently continue with another configuration.  The physics
parameter values are stored too, but changing one is an *intentional* kind of
continuation and is governed by `restart_physics` below.  The *physics*
is versioned separately from its parameter values:
`run_config["physics_revision"]` records `PHYSICS_REVISION` (the single source
of truth is `src/physics/revision.jl`, whose comment is the dated changelog),
because a commit can change the behaviour of unchanged parameters (958af5e
projected the Maxwell stress update onto the deviatoric strain rate, 8c27a02
added the co-rotational term).  A checkpoint whose stored revision differs is
refused, since its stress history was produced by the other update.  A
checkpoint with no `physics_revision` key (every file written before the marker
existed) is resumed with a warning that says whether it carries a Maxwell stress
history -- the only state the revision change can affect -- because refusing
would invalidate every historical checkpoint, including the `shear_modulus = 0`
ones whose physics is unchanged.  The cooldown
is state, not configuration, and is not part of that comparison.
`restart_physics` is the continuation protocol for a checkpoint whose *physics
parameter values* differ from the live run (G290/G291).  The checkpoint records
every `Params` value that changes the trajectory -- `Ra`, `eta_law`, `deta_T`,
`eta_b`/`eta_c`, `eta_E`/`eta_T0`/`eta_const`, `eta_min`/`eta_max`, `bc`,
`Twall_top`/`Twall_bot`, and the yield/weak/latent/phase/reference-state set;
`_RESTART_PHYSICS_KEYS` in `src/driver/restart_guard.jl` is the complete list
-- and the guard separates those keys from the numerics/trajectory settings.  A
changed AMR/advection/EV/Picard/CFL/dt-bound setting, a changed `geometry` or
another `physics_revision` is refused in every mode: those are not parameter
values an intentional continuation may override.  A changed *physics* parameter
is refused by default (`restart_physics=:refuse`) with an `ArgumentError` that
names every differing key and its checkpoint/current value; passing
`restart_physics=:allow` makes the continuation explicit: the guard warns once
with the same list, and the driver resets the first resumed time step to `dt0` (`dt =
dt_prev = dt0`, so the CFL ramp restarts from a safe step, while `theta_prev`
and the rest of the BDF2 history are kept).  The reset is the point of the
protocol: a checkpoint's `dt` was CFL-limited for the checkpoint's flow, and
inheriting it into stronger physics is a measured blow-up (Davies et al. case
2.1 at Ra = 1e4 continued at Ra = 1e5; G291).  `:allow` is inert on a
same-physics restart -- the resumed trajectory stays bitwise identical to the
uninterrupted one.  A checkpoint written before a key existed does not carry it
and is resumed as before (the historical silent behaviour).
`phases` adds the phase-transition buoyancy and the latent heat.  The latent
coefficients come from `Params.latent_mode`: `:global` (the
default) applies `pr.latent_L` to every transition — the historical behaviour,
bit for bit — and `:per_phase` uses each `PhaseTransition.latent` (signed, see
`phase_latent_coefficient`), which is the physically correct form because the
sign of the latent term follows the Clapeyron slope (§7.8).  `latent_scheme =
:implicit` (default) evaluates the apparent heat capacity
`1 + sum_i latent_i*dGamma_i/dT` and the advective latent source at the current
iterate of the step, `:lagged` at the start-of-step temperature.  The choice only
exists inside an iterated step: with the default `maxpic = 1` there is no
iterate, so both settings give the same single lagged sweep (bitwise identical,
G199), which is first order in the latent coupling.  `maxpic > 1` and
`pic_mode = :newton` make the step (and with it the latent coupling) implicit
and second order; the measured orders, cost and the benchmark/production
recommendation are measured; `weak_chi0` is the initial value of the
strain-weakening field, which is active only when the `Params` weakening
parameters are set.  The field is clamped to [0,1] and checkpointed with
the state.
`profile_steps=true` fills `SEMQUAD_STEP_PROFILE` with one named tuple per step
(`stokes`, `work`, `energy`, `diag`, `amr`, `callback`, `total`, in seconds,
plus `step`/`t`/`leaves`/`N`); it only adds `time_ns()` calls around the
existing sections and changes nothing numerically.
`extdiag=false` (the default) keeps every output byte-identical.  `extdiag=true`
adds one history column, `resid_A` = `R/A`, the exact residual of the quoted
pointwise Nusselt pair against the scheme's own identity `(ID1)`
(`semquad_exact_residual`). The historical
`closure`/`closure_nolatent` columns are **not** changed by it: on the box they
are the historical formula, which equals `-dH/dt` plus three bookkeeping terms
at a transient state and is not a flux error; on a
mapped geometry the same physical steady-balance residual is evaluated with the
physical measure, `(Ibase + latent_dgdt - flux)/A_phys` (stage-0.5 fix
campaign, audit defect B5; the box formula is its area-1 special case and the
box branch is bit for bit unchanged).  The extra column changes `history.csv`'s
layout, so `examples/case_realistic_2d.jl` only accepts `CASE_EXTDIAG=1` in a
new output directory.
`nu_undefined` (default `:refuse`) selects what the per-step history row does
when the per-wall Nusselt pair is **undefined by construction**.  On a mapped
geometry the pair needs the H-inclusive base conductive flux `-dTbar/dh` to point
outward at both walls (`semquad_base_wall_refs`); the ring reverses it at the
inner circle above
`H_crit = 4/((R1^2-R0^2) - 2 R0^2 ln(R1/R0))` (2.4127 for the 1.22..2.22 ring),
where `semquad_nu_walls` throws by design.  `:refuse` keeps that refusal
verbatim -- every historical card and gate is bit for bit unchanged.  `:nan`
keeps the run alive: the two Nu history columns (columns 3 and 4) are `NaN`, one
`@warn` at the start of the run names the card, `H` and the two wall
references, and the steady-state criterion cannot fire (a NaN Nu never
"settles"; the other columns, and V_rms/meanT in particular, stay valid).  The
keyword is *diagnostic only*: no trajectory, state or `run_config` entry depends
on it (so it is not part of the restart guard), and on the box, or on a mapped
card inside the limit, both settings call the usual diagnostic and are
bit-identical.  It exists for demonstration cards that need `H` above the
normalisable limit and do not use the Nusselt diagnostics -- see
`examples/annulus_realistic_demo.jl` and the G294 gate.
`corotation_guard=true` (the default) checks the **validity band** of the
linearised co-rotational (Jaumann) term, `1 + dt*ad_W` (G254).  The term is
valid where `2|W|dt << 1` (elastic regime) and `2*tau_M*|W|` is not large
(fast-relaxation regime), i.e. where `2|W|*min(dt, tau_M)` is small
(`MAXWELL_COROTATION_BOUND` = 0.1 quantifies it); outside that band the
rotation is not faithful even though the scheme remains consistent.  With
`shear_modulus > 0` the driver reports the run-maximum over the domain of
`2|W|dt`, of `2*tau_M*|W|` and of the per-step rotation
`2|W|*min(dt, tau_M)` once per run at `Info` level, and warns once -- at the
first step that exceeds the bound -- with the measured value, the bound and
what it means.  The run continues: this is an accuracy band, not a stability
limit, so refusing would abort a long run for a quantified accuracy loss;
reduce `dt` (`dtmax`/`cfl`) to get back inside.  The keyword is diagnostic
only: the maxima are accumulated from values the stress update already samples,
no arithmetic result depends on them, and a run with the guard off is
bit-identical (G254).  With `shear_modulus == 0` nothing is sampled or logged.
`regime_report=true` (the default) reports the **Maxwell regime** when
`shear_modulus > 0` (G255): once at the first step that has a stress update and
once at the end of the run, the material viscosity range and contrast, the
effective viscosity range and contrast at that step's `dt` (the 2a closure
`eta_eff = 1/(1/eta + 1/(G dt))`), and the range of `G*dt/eta`.  The record ends
with what the numbers mean: `G*dt` caps the effective viscosity from above, so
the contrast the Stokes solve actually sees can be smaller than the material one
by decades -- a viscoelastic card is a *softer, different* problem than its
`shear_modulus = 0` twin, not the same problem plus memory.  This is diagnostic
only: the ranges are computed from the nodal viscosity field and step the stress
update already uses, `regime_report=false` silences both records and leaves a
run bit-identical (G255), and with `shear_modulus == 0` nothing is sampled or
logged.  It is a separate record from the co-rotation validity report above.
`Params.eta_ref` (default 1.0) is the **Rayleigh-number reference viscosity** in
the units the material law returns (G257): the momentum equation is solved with
`eta_law/eta_ref` wherever the law's viscosity enters -- the same wrapper chain
that applies `eta_multiplier` and the Maxwell closure -- so the run's convention
is `Ra = rho g alpha dT d^3/(kappa eta_ref)`.  Whenever `eta_ref != 1` the
driver reports the convention once at the first flow solve and once at the end
of the run: `Ra`, `eta_ref`, the normalised field `eta/eta_ref` range and
contrast, `eta_interior` (the arithmetic volume mean over the interior band
`0.25 <= z <= 0.75`, the middle half of the layer) and
`Ra_interior = Ra/eta_interior`.  `eta_ref_scale` (default `nothing`) is the
card's dimensional scale set as a `NamedTuple` with positive finite
`rho, g, alpha, dT, d, kappa`; when given, the report also prints
`eta_0 = rho g alpha dT d^3/(Ra kappa)` in Pa s -- the physical viscosity `Ra` is
defined with -- and the physical interior viscosity.  The report is diagnostic
only (it measures the closure the solve used; no arithmetic result depends on
it), and with `eta_ref = 1.0` it logs nothing, so the historical runs stay
bit-identical.  Both `pic_mode = :picard` and `pic_mode = :newton` apply
`eta_ref`, `eta_multiplier`, and `rho_multiplier` consistently.
Returns a named tuple with the final state and history rows
`[t, dt, Nu_top, Nu_bot, Vrms, meanT, N, nleaves]` (plus the opt-in columns
described above; `history_extra` names them).  `txx`/`tyy`/`txy` are the nodal
Maxwell stress-history components (`nothing` unless `pr.shear_modulus > 0`):
state that is advanced once per step, transferred on AMR
and checkpointed.  The tensor is the **deviatoric** stress: the update is driven
by `ehat = eps - (1/3) tr(eps) I` (G249), so the out-of-plane normal stress is
implied by trace zero, `tau_zz = -(tau_xx + tau_yy)`, rather than stored -- the
2-D momentum equation never contains it.  With `shear_modulus > 0` the previous
step's stress also drives the momentum through the 2b elastic force term
`div(a tau^n)` (2b step 2; see `maxwell_force_stress`), so its history feeds the
velocity trajectory.  With `shear_modulus == 0` no elastic path exists at all and
the run is bit-identical to the pre-2b one.  `cooldown` is the run's final
`AmrCooldown` hysteresis state (the two cooldown dicts and the cycle counter): the
driver owns it for the whole run, restores it from a checkpoint on a resume and
writes it back through `save_semquad_state`, so a caller can inspect the state the
last AMR cycle left without reading a module global.

**Steady-state stop (stage 0.5c2).**  `steady_tol`/`steady_window`/`tmin`
select the documented stop criterion: after `t > tmin`, stop once the relative
theta change, the Nu change and (with `steady_vrms = true`) the V_RMS change per
step all stay below `steady_tol` for `steady_window` consecutive steps.  The
arithmetic is `semquad_steady_step`; `steady_vrms` defaults to `false`, which is
the historical criterion bit for bit.  The annulus benchmark card
(`examples/annulus_benchmark.jl`) sets it to `true`, so its published comparison
is taken at a state where both Nu_T and V_RMS have stopped moving.

**Geometry (stage 0.5b1, ring at 0.5c1).**  `geom` selects the geometry:
`geom=:annulus` with `annulus_R0`/`annulus_R1`/`annulus_Phi`/`annulus_seam`
builds the 2-D polar annulus (`PolarAnnulus(R0, R1, Phi; seam=annulus_seam)`;
`seam = :wall` is the wedge/cut ring and needs the default bounded tree;
`seam = :periodic` is the closed ring, requires `annulus_Phi = 2*pi` and a tree
built with `Quadtree(...; seam = :periodic)`), and any `AbstractGeometry` is
accepted unchanged (the stage-0 validation geometries, or a caller-built
`PolarAnnulus`).  The default `CartesianBox(qt)` keeps every historical card
bitwise identical.  An annulus run uses the radial log/H conduction base state,
the two-component radial buoyancy
`+Ra rho alpha theta e_r`, and the per-wall Nusselt normalisation of
ANNULUS_REFS §6.2.  Its contract: `R1 - R0 = 1` (the gap is the physics length
unit and the closures' height is `r - R0`), and `side_thermal=:insulating` on a
periodic ring (`:wall` wedges support `side_thermal=:fixed`, while on a periodic
ring the seam is not a boundary at all).  Both `nu_cbf` and `extdiag` are
supported on mapped geometries and the annulus (Stage U1, G299), while the
published annulus benchmark Nu remains the per-wall pointwise pair.  The
tree/geometry seam agreement is checked
before setup ([`check_seam_compat`](@ref)): a ring geometry on a bounded tree (or
the reverse) is refused instead of silently running a half-glued topology.
"""
function run_semquad_simulation(qt::Quadtree, pr::Params,
                                theta0::Vector{Float64};
                                # Stage 0.5b1: the geometry card knob.  `:annulus`
                                # builds `PolarAnnulus(annulus_R0, annulus_R1,
                                # annulus_Phi; seam=annulus_seam)`; any
                                # `AbstractGeometry` is accepted unchanged.  The box
                                # default keeps every historical card bitwise
                                # identical.
                                geom::Union{Symbol,AbstractGeometry}=CartesianBox(qt),
                                annulus_R0::Real=1.22,
                                annulus_R1::Real=2.22,
                                annulus_Phi::Real=0.5 * pi,
                                # Stage 0.5c1: the seam topology of the annulus
                                # card.  `:wall` is the wedge (or the cut ring at
                                # Phi = 2*pi); `:periodic` is the closed ring and
                                # needs annulus_Phi = 2*pi and a periodic tree.
                                annulus_seam::Symbol=:wall,
                                axisym_phi_min::Real=-0.5 * pi,
                                axisym_phi_max::Real=0.5 * pi,
                                fs_load_top::Union{Nothing,WaterLoadModel,Function}=nothing,
                                fs_load_bot::Union{Nothing,WaterLoadModel,Function}=nothing,
                                fs_surface_process::Union{Nothing,AbstractSurfaceProcess}=nothing,
                                core_cooling::Union{Nothing,CoreCoolingModel}=nothing,
                                melting_model::Union{Nothing,KatzMeltingModel}=nothing,
                                melting_scales::Union{Nothing,MantleScales}=nothing,
                                melting_X_H2O::Real=0.0,
                                assemble_threads::Int=1,
                                tracer_threads::Int=1,
                                dg_threads::Int=1,
                                weak_ev::Real=0.0,
                                weak_ev_cmax::Real=0.052,
                                maxwell_advection::Symbol=:none,
                                maxwell_ev::Real=0.5,
                                maxwell_ev_cmax::Real=0.052,
                                maxwell_kappa::Real=0.0,
                                two_phase::Union{Nothing,TwoPhaseModel}=nothing,
                                porosity0::Union{Nothing,Vector{Float64}}=nothing,
                                volatile0::Union{Nothing,Vector{Float64}}=nothing,
                                context::Union{Nothing,SolverContext}=nothing,
                                kwargs...)
    # The knob is resolved before the implementation body, which is dispatched
    # on the concrete geometry type: a concrete `G` keeps every geometry
    # accessor in the physics closures statically dispatched (the box closures
    # keep the concrete types and zero allocation of the historical path, and
    # the mapped closures are specialised), which is the stage-0 recipe the
    # design uses for the mapped kernels.
    g = _resolve_run_geometry(geom, annulus_R0, annulus_R1, annulus_Phi,
                              annulus_seam, axisym_phi_min, axisym_phi_max)
    fs_hooks = (fs_load_top === nothing && fs_load_bot === nothing &&
                fs_surface_process === nothing) ?
               _NO_FS_HOOKS :
               _FSRunHooks(fs_load_top, fs_load_bot, fs_surface_process)
    xh2o = Float64(melting_X_H2O)
    wev = Float64(weak_ev); wev_cm = Float64(weak_ev_cmax)
    mev = Float64(maxwell_ev); mev_cm = Float64(maxwell_ev_cmax)
    mkap = Float64(maxwell_kappa)
    w5_hooks = (core_cooling === nothing && melting_model === nothing &&
                melting_scales === nothing && xh2o == 0.0 &&
                assemble_threads == 1 && tracer_threads == 1 && dg_threads == 1 &&
                wev == 0.0 && wev_cm == 0.052 &&
                maxwell_advection === :none && mev == 0.5 &&
                mev_cm == 0.052 && mkap == 0.0 &&
                two_phase === nothing && porosity0 === nothing &&
                volatile0 === nothing) ?
               _NO_W5_HOOKS :
               _W5RunHooks(core_cooling, melting_model, melting_scales,
                           xh2o, assemble_threads, tracer_threads, dg_threads,
                           wev, wev_cm, maxwell_advection, mev, mev_cm, mkap,
                           two_phase, porosity0, volatile0)
    if context !== nothing
        return with_solver_context(context) do
            _run_semquad_simulation(qt, pr, theta0, g;
                                    fs_hooks=fs_hooks, w5_hooks=w5_hooks,
                                    kwargs...)
        end
    end
    return _run_semquad_simulation(qt, pr, theta0, g;
                                   fs_hooks=fs_hooks, w5_hooks=w5_hooks,
                                   kwargs...)
end

# Resolve the `geom` card knob: an `AbstractGeometry` passes through; `:annulus`
# builds `PolarAnnulus` and `:axisymmetric_shell` builds `AxisymmetricShell`.
function _resolve_run_geometry(geom::AbstractGeometry, ::Real, ::Real, ::Real,
                               ::Symbol, ::Real=-0.5 * pi, ::Real=0.5 * pi)
    return geom
end
function _resolve_run_geometry(geom::Symbol, R0::Real, R1::Real, Phi::Real,
                               seam::Symbol, phi_min::Real=-0.5 * pi,
                               phi_max::Real=0.5 * pi)
    if geom === :annulus
        return PolarAnnulus(R0, R1, Phi; seam=seam)
    elseif geom === :axisymmetric_shell
        return AxisymmetricShell(R0, R1; phi_min=phi_min, phi_max=phi_max)
    end
    throw(ArgumentError("geom must be :annulus, :axisymmetric_shell, or an AbstractGeometry " *
                        "(got :$geom).  Use geom=:annulus with " *
                        "annulus_R0/annulus_R1/annulus_Phi/annulus_seam, " *
                        "geom=:axisymmetric_shell with annulus_R0/annulus_R1/" *
                        "axisym_phi_min/axisym_phi_max, or pass a geometry object " *
                        "(geom=CartesianBox(qt), geom=PolarAnnulus(...), " *
                        "geom=AxisymmetricShell(...), ...)."))
end
