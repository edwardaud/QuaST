# Architecture

This page describes the final code layout: the six layers, the files that
belong to each, the include order that makes the single Julia module legal, the
dependency direction, and the path of one time step. It is written for a
contributor who is about to change a file; the user-facing equations and
parameter reference are in the [guide](en/guide.md).

`src/` is one Julia module. `src/QuaST.jl` fixes the include order and the
export list; every other file is included by it. The eight folders hold 134
Julia files and 55 631 lines; with `QuaST.jl` (609 lines) the module is 135
files and 56 240 lines (the numbers below are exact
`wc -l`), and `QuaST.jl` is the 135th file. The discrete objects are
Taylor–Hood `Q_p`/`Q_{p-1}` or locally conservative discontinuous-pressure
`Q_p`/`P_{-(p-1)}` (`SemDGP`) pairs on Gauss–Legendre–Lobatto nodes, integrated
with Gauss–Legendre quadrature at `p + 2` points per direction and no mass
lumping; the default is `p = 2`. The tree is grouped by the object a file acts
on, and the six layers below give the second reading: what may call what.

The package needs one external dependency, `HDF5.jl` (pinned by `Project.toml`
and the committed `Manifest.toml`), for checkpoints and XDMF output. The other
entries are the standard library: `Base64`, `LinearAlgebra`, `Printf`, `Random`,
`SHA`, `SparseArrays`, `TOML` and `Test` are used by the module, tests or tools.

## The six layers

| Layer | What it owns | Where it lives |
|---|---|---|
| 1. Data and mathematical primitives | GLL nodes, weights and the Gauss–Legendre rule; the reference element; reentrant `SolverContext`; the 2:1-balanced quadtree and its face table; the scalar `Q_p` space, mass matrix and hanging-node constraints; point evaluation; inter-mesh transfer; threading helpers; named finite/positive guards | `core/` except the geometry files, `poisson.jl` and `wall_strip.jl` |
| 2. Geometry and mapping | `AbstractGeometry` and its seven concrete types (`CartesianBox`, `AffineBox`, `CurvedBox`, `PolarAnnulus`, `AxisymmetricShell`, `FreeSurfaceBox`, `FreeSurfaceAnnulus`); maps, inverses and derivatives; harmonic/weighted-Laplace ALE mesh smoothing (`ale_harmonic.jl`); leaf/face metrics and the metric cache; logical boundary registry, perimeters and seam checks; physical measures/heights/gravity; wall-strip predicates; the annular, axisymmetric-shell, and free-surface base states | `core/geometry_*.jl`, `core/ale_harmonic.jl`, `core/wall_strip.jl`, `physics/annulus_base.jl` |
| 3. Discretization | Taylor–Hood (`Q_p`/`Q_{p-1}`) and discontinuous-pressure (`SemDGP` `P_{-(p-1)}`, `stokes/pressure_dgp.jl`) reference-element and variable-viscosity assembly; divergence/compressibility operators; implicit FSSA stabilization (`stokes/fssa.jl`); two-phase Darcy–Stokes compaction (`physics/two_phase.jl`); boundary-load and wall-row assembly; matrix-free velocity stiffness and `Kgeo`/`Kp` tangent applies (plus `Kgeo'`); `SemStokes`; BDF2 energy operator/step/BCs and entropy viscosity; latent JVP; Eulerian DG-SEM and CG-EV composition (`physics/composition_eulerian.jl`); gradient-jump and weighted `:composite` AMR indicators; verification Poisson operator | `stokes/` (state, `pressure_dgp.jl`, assembly, operators, `fssa.jl`, `kop.jl`, `apply.jl`, `kgeo_mf.jl`, `boundary_loads.jl`, `velocity_bc.jl`, `wall_constraints.jl`, `rotation_gauge.jl`), `physics/energy*.jl`, `physics/entropy_viscosity.jl`, `physics/composition_eulerian.jl`, `physics/two_phase.jl`, `amr/indicator.jl`, `core/poisson.jl` |
| 4. Linear solvers | `:auto` selector, sparse direct saddle with shift ladder, Jacobi diagonals, generic Krylov, multigrid hierarchy/transfer/V-cycle/level cache, pressure block, BFBT diagonal, saddle solve | `stokes/selector.jl`, `stokes/direct.jl`, `stokes/diag.jl`, `stokes/krylov.jl`, the `solve_*` files; `mg/` |
| 5. Physics | Parameter card and validation, viscosity laws (including Peierls creep) and derivatives, true VEP trial-stress return mapping (`maxwell_vep.jl`), paleowattmeter grain-size evolution and damage (`grain_size.jl`), multi-lithology `MaterialModel`/`MaterialSpec` (`materials.jl`), `MantleScales` SI unit converter (`scales.jl`), Perple_X/HeFESTo/BurnMan `ThermoTable` (`thermo_table.jl`), Katz (2003) partial melting (`melting.jl`), 1-D core cooling (`core_cooling.jl`), spatially/thermally variable `k`/`H`/`G`, Drucker–Prager/weak-zone branches, phase transitions and latent heat, reference state/EOS, Maxwell kernels and regime diagnostics, strain weakening, Lagrangian PIC thermochemical tracers and particle-borne history | `physics/` except the discretization files and `annulus_base.jl` |
| 6. Driver and services | Time loop and nonlinear solvers (Picard & full-orthogonality matrix-free Newton–MG including Newton–FSSA), discrete steady and transient Stokes–energy adjoints (`driver/adjoint.jl`), AMR step/policy, HDF5 checkpoints, VTU/VTP/PVD/HDF5+XDMF export, TOML parameter cards, history rows, acceptance and geodynamic diagnostics (`diagnostics/geodynamics.jl`: CBF dynamic topography, gravity/geoid, plateness, seismic velocities), public API/reporting | `driver/`, `amr/` except `indicator.jl`, `io/`, `diagnostics/` |

A file belongs to the discretization layer when it assembles, applies or
evaluates a discrete operator, or holds that operator's state. It belongs to
physics when it states a material/thermodynamic relation on its arguments. It
belongs to geometry when it defines the map between the logical reference
square and physical space, or a quantity that depends on that map (a metric, a
wall normal, a mapped base state). A folder groups files by object, so one
folder can feed more than one layer: `stokes/` and `physics/` feed two layers,
`amr/` gives its indicator to discretization and its policy to services.

## The folders

| Folder | Files | Lines | Layers | What belongs there |
|---|---:|---:|---|---|
| `core/` | 24 | 8 157 | 1, geometry, one verification operator | GLL/quadrature, `FEData`, guards, `SolverContext`, quadtree + face table + balancer, the ten geometry/ALE files (including `AxisymmetricShell`, `FreeSurfaceBox`, `FreeSurfaceAnnulus`, `ale_harmonic.jl`), wall-strip predicates, `SemQuad`/mass/constraints, evaluation, transfer, deterministic threading, Poisson verification |
| `physics/` | 40 | 13 596 | 5, plus energy/composition/two-phase discretization and the mapped base state | `Params` (types/validation/base), `ThermoTable`, `EOS` profile/refstate, `MaterialModel`, `MantleScales`, constitutive/Peierls/η/plastic/weak-zone laws, phases/latent, energy assembly/kernels/step/BC/JVP, entropy viscosity, Maxwell kernels/VEP return mapping/reports, weakening, grain-size evolution/damage, phase buoyancy, Katz (2003) partial melting, two-phase Darcy–Stokes compaction, 1-D core cooling, PIC tracers, Eulerian DG-SEM/CG-EV composition, `annulus_base.jl` |
| `stokes/` | 21 | 11 436 | 3 and 4 | `SemStokes`, discontinuous pressure `SemDGP` (`pressure_dgp.jl`), reference/leaf assembly, variable assembly, implicit FSSA (`fssa.jl`), boundary loads, velocity BC, wall rows, rotation gauge, matrix-free `K`/`Kgeo`/`Kgeo'`/`Kp` operators/applies, Jacobi diagonal, direct solve, Krylov, selector, solve paths |
| `mg/` | 9 | 3 472 | 4 | Hierarchy model and transfer construction, level cache, operator build, V-cycle, pressure block, BFBT diagonal, S1 inner solve, saddle orchestration |
| `amr/` | 10 | 2 971 | 3 (indicator) and 6 (policy) | Gradient-jump and weighted `:composite` AMR indicators, leaf primitives, hard budget, coarsening gate/plan, cooldown, cap-aware fallback, balanced cycle, AMR pass, wall refinement |
| `driver/` | 17 | 9 521 | 6 | Public API, buoyancy load, step control, time loop, Picard/Newton-MG (including Newton–FSSA), discrete steady/transient Stokes–energy adjoints (`adjoint.jl`), strain-rate/Maxwell state and reports, restart guard, diagnostics row, run diagnostics, AMR step |
| `io/` | 6 | 3 410 | 6 | HDF5 checkpoint, config codec, cooldown datasets, tree rebuild, VTU/VTP/PVD/HDF5+XDMF export, TOML parameter cards |
| `diagnostics/` | 7 | 3 068 | 6 | Nusselt/wall flux, flow/volume, energy budget, exact residual, level statistics, consistent boundary flux, geodynamic observables (`geodynamics.jl`: CBF dynamic topography, gravity/geoid, plateness, seismic velocities) |

Outside the module are the `examples/` cards, the `test/` gates and runner,
the `benchmarks/` timings and archived records, the `scripts/` campaign and
documentation tools, and the `aspect_runs/` inputs/plugin. None is loaded by
`QuaST`; the Julia ones call it, and `aspect_runs/` belongs to the other code
in the comparison.

## Include order

`include` is textual insertion into the module body. The order is constrained
only by definition-time references: a struct field type, supertype, method
signature or `const` initializer that names a type from another file. A
function body may call anything defined later, which is why `driver/run.jl` can
call `save_semquad_state` although `io/` is included after it.

```text
physics/   revision tosi_law thermo_table eos_profile refstate params_types
           params_validation params_base constitutive scales melting
           core_cooling materials phase
core/      gll guards fe quadtree quadtree_table quadtree_balance
           geometry_types geometry_map geometry_metrics geometry_measures
           geometry_topology geometry_polar_annulus ale_harmonic
           geometry_free_surface geometry_free_surface_annulus
           geometry_axisymmetric_shell wall_strip
physics/   annulus_base
core/      semquad parallel constraints poisson eval transfer
stokes/    pressure_dgp
amr/       leaf_ops budget indicator
physics/   latent entropy_viscosity energy_workspace energy_kernel_box
           energy_kernel_mapped energy_assembly energy_latent_jvp energy
           energy_bc eta_weak_zone eta_plastic eta_laws
           maxwell_kernels maxwell_band maxwell_regime maxwell_reference
           maxwell_force maxwell_softening maxwell_vep weakening
           phase_buoyancy tracers composition_eulerian grain_size
amr/       cooldown cap_fallback coarsen_gate coarsen_plan cycle
stokes/    state selector direct krylov assembly kop apply kgeo_mf diag
           solve_const assembly_var boundary_loads velocity_bc wall_constraints
           rotation_gauge solve_var_core solve_var_fallback solve_var
physics/   two_phase
stokes/    fssa operators
mg/        hierarchy transfer levelcache build vcycle pressure bfbt saddle s1solve
amr/       wall_refine amr_pass
driver/    strain_rate picard_control newton_tangent step_newton adjoint
           maxwell_state maxwell_reports eta_ref_report restart_guard
           diagnostics_row run_diagnostics
core/      context
driver/    amr_step buoyancy step_control api run mass
io/        checkpoint_cooldown checkpoint_config checkpoint_tree checkpoint
           export_vtk toml_card
diagnostics/ nusselt flow budget exact_residual level_stats flux geodynamics
```

The first `physics/` block is the type layer: `TosiLaw` and `SemRefState` are
field types of `Params`, so `tosi_law.jl`, `eos_profile.jl` and `refstate.jl`
precede `params_types.jl`; `constitutive.jl` and `phase.jl` follow because their
methods annotate `pr::Params`. `revision.jl` opens the sequence. The geometry
group follows the quadtree (`CartesianBox(qt)` names `Quadtree`) and must
precede `core/semquad.jl`; `annulus_base.jl` follows because its methods
dispatch on the concrete geometry types. `entropy_viscosity.jl` precedes the
energy assembly because its `SEMEVGlobals` is a field of the assembly config.
The `amr/` hooks block follows `stokes/` because the AMR pass names
`SemStokes`; `run_diagnostics.jl` follows every producer whose Ref fields it
reads at include time; the three driver service files (`buoyancy`,
`step_control`, `api`) precede `run.jl` and are runtime-resolved from it.

Three seams are worth noting. `core/constraints.jl` owns the affine-constraint
builder used by both the solves and the energy/weakening steps. The geometry
group is split by responsibility (types, map, metrics/cache, measures,
topology, polar annulus), not by geometry type. The generic Krylov solver lives
in `stokes/krylov.jl` even though the multigrid saddle uses it, because the
direct solver and the Newton step are its other consumers.

## The dependency direction

Apart from the accepted cycles below, calls run down the layers, not back up.

| Caller | Depends on | Boundary |
|---|---|---|
| `driver/` | every other layer | nothing calls the driver |
| `amr/` | `core/`; `stokes/` only in `amr_pass.jl`, which rebuilds `SemStokes` after a cycle | assembles no operator |
| `mg/` | `stokes/` for the matrix-free operator and Krylov workspace, `core/` | no physics, no direct factorization of the fine saddle |
| `stokes/` | `core/`, geometry metrics, `mg/` for the preconditioner, material closures handed in by the driver | does not own the time step or build `Params` |
| `physics/` | `core/` when evaluating/assembling a field; geometry in `annulus_base.jl` | assembles no Stokes block |
| geometry files | `core/` for the tree/reference element; `physics/refstate` for the base-state interface | defines a map/metrics; never assembles or solves |
| `io/` | `core/` for tree rebuild; geometry layer for identity | writes no frames/history |
| `diagnostics/` | `core/`, geometry, the card, solved fields | changes no state |

## The boundary-condition implementation map

The boundary conditions cross six files. The card holds and validates the data;
the Stokes boundary layer turns it into wall rows, constraints and a gauge; the
assembly integrates tractions; the driver hands the card fields in.

| Part | File | Responsibility |
|---|---|---|
| Card API and validation | `physics/params_types.jl`, `physics/params_validation.jl` | `Params` carries `bc`, per-wall `wall_bc`, and per-wall `wall_u`/`wall_un`/`wall_t`/`wall_tn`; the keyword constructor resolves `:same` and refuses values that would be silently dropped, the all-open pure-traction case, and unconstrained rigid motions. |
| Wall indices, normal flux and composed boundary barrier | `stokes/velocity_bc.jl` | Wall-index map, mapped normal flux, rigid-mode Gram/check, fixed-DOF lifting, perimeter, and the `_semquad_velocity_boundary` composition. |
| Mapped wall rows and nullspace | `stokes/wall_constraints.jl` | Free-slip `n . u = g`, moving rigid wall-frame data, open-wall rows, hanging-node merge, no-wall sentinel, and the rigid-mode nullspace construction. |
| Rotation gauge | `stokes/rotation_gauge.jl` | Angular-momentum projection onto the rigid-rotation mode and the torque-balance load check for the free-slip ring. |
| Boundary-face load | `stokes/boundary_loads.jl` | Integrates `wall_t`/`wall_tn` over wall faces into the unreduced load; repeats the per-wall validators for direct library calls. |
| Driver hand-off | `driver/run.jl` | Passes the card's `bc`/wall fields to `solve_semquad_stokes_var` in both Picard and Newton–Krylov (`pic_mode = :newton`, gate `G306`) paths, including `:open` walls and time-dependent `(x, y, t)` closures. |

Every per-wall entry defaults to `nothing` and `wall_bc` to `:same`, so a card
that sets none follows the closed-wall path. The geometry layer decides whether
the rows are Cartesian dof rows or mapped wall-frame relations.

## The three deliberate cycles

### Matrix-free operator and multigrid preconditioner

`stokes/solve_var_core.jl` calls `mg/build.jl` for the hierarchy,
`mg/pressure.jl` for the pressure block and `mg/saddle.jl` for the outer solve;
`mg/` calls back into `stokes/kop.jl` (operator build), `stokes/diag.jl`
(reduced diagonal, dense coarse operator), `stokes/apply.jl`
(`_semquad_apply_Kred*`) and `stokes/solve_var.jl`
(`assemble_only=:mg`). The cycle is the structure of matrix-free multigrid: a
V-cycle over the operator cannot hide the operator's per-level kernels without
ceasing to be matrix-free, the same shape as deal.II's
`MatrixFreeOperators`/`MGTransfer` and ASPECT's
`StokesMatrixFree`/`StokesPreconditioner`. Containment: calls from `stokes/`
into `mg/` are confined to `stokes/solve_var_core.jl`, which alone decides
which linear path runs.

### The quadtree as one object in three files

`core/quadtree.jl` holds the tree type and split/merge primitives;
`core/quadtree_table.jl` maintains the flat face table; 
`core/quadtree_balance.jl` holds the 2:1 balancer that reads the table and
calls the primitives. The wall-graded builder calls `balance!` and the balancer
calls `refine!` and table accessors. The cycle is accepted because the three
files share one leaf representation and one legality rule; review them
together.

### Coarsening gate and plan as one policy

`amr/coarsen_gate.jl` and `amr/coarsen_plan.jl` are two halves of one policy and
call each other: the plan asks the gate whether a quartet may merge
(`_merge_allowed`), and the gate reads the plan's ledger (`will_refine`,
`granted`) and `_kids4`. The cycle is accepted because they implement one
policy; they are separate only because the gate is the switchable part
(`amr_coarsen_gate`). A change to merge rules belongs in both.

## Diagnostics are out-parameters

The module reports what a call did through module-level `Ref`s and counters:
the `LAST_SEMSTOKES_*` family (`stokes/state.jl`, `stokes/direct.jl`,
`stokes/selector.jl`, `mg/pressure.jl`), `LAST_AUTO_FALLBACK`; the
`SEMSTOKES_*` assembly/pressure counters; the AMR records `LAST_AMR_STATS`
(`amr/amr_pass.jl`), `LAST_AMR_BALANCED` (`amr/cycle.jl`, including the
cap-aware fields), `LAST_BUDGET_PASS` (`amr/budget.jl`) and
`LAST_MIRROR_CLOSE` (`core/quadtree_balance.jl`); and the per-run records
`SEMQUAD_STEP_PROFILE`/`SEMQUAD_PIC_DIAG` (`driver/run_diagnostics.jl`). These
are out-parameters: the callee writes, the caller reads after the call.

`driver/run_diagnostics.jl` is the driver-owned snapshot: `RunDiagnostics`
holds solver/AMR values, `snapshot!` is the only reader of the producer Refs in
`src/driver`, and the driver re-takes it after each producer call. The
producers still write the module Refs; the snapshot changes the reader side,
not the contract.

Per-call records describe one call and are overwritten by the next; no
arithmetic reads one back. Per-run records span the run and are read afterwards.
Settings are kept apart from records: `SEMQUAD_MG_LEVEL_CACHE`,
`SEMQUAD_MG_SERIAL_DOFS` and the region switches are inputs the solver reads,
while the `LAST_*` family records what it did.

## One time step

The flow is quasi-static: solve the Stokes saddle with the current rheology,
advance the energy equation, repeat.

```text
run_semquad_simulation                         driver/api.jl
  └─ _run_semquad_simulation                   driver/run.jl
       ├─ Picard or Newton iteration           driver/run.jl / step_newton.jl
       │    ├─ solve_flow!, snapshot!          driver/run.jl, run_diagnostics.jl
       │    │    ├─ viscosity closure          physics/ (laws, Maxwell)
       │    │    ├─ buoyancy and phase load    driver/buoyancy.jl
       │    │    └─ solve_semquad_stokes_var   stokes/solve_var.jl
       │    │         ├─ auto selector         stokes/selector.jl
       │    │         ├─ direct: LU + shifts   stokes/direct.jl
       │    │         └─ MG: FGMRES/V-cycle    mg/
       │    └─ solve_semquad_energy            physics/energy.jl
       ├─ Maxwell stress (G > 0), t and step   driver/run.jl
       ├─ history row                          driver/diagnostics_row.jl
       ├─ AMR step, snapshot!                  driver/amr_step.jl, amr/amr_pass.jl
       ├─ callback -> frames/log               examples/case_realistic_2d.jl
       └─ checkpoint                           io/checkpoint.jl
```

1. The step copies the start-of-step temperature and weakening field, then
   enters the Picard loop (`maxpic` iterations; one on the production card).
   Each iteration calls `solve_flow!`, which builds the viscosity closure from
   the current temperature, strain rate, weak zone, `eta/eta_ref` and Maxwell
   effective viscosity, then assembles the buoyancy/phase load in
   `driver/buoyancy.jl` and calls `solve_semquad_stokes_var`; that resolves
   `:auto`, runs direct or matrix-free MG, and publishes residual/path records.
   The driver snapshots them and compares against `stokes_tol`.
2. The CFL update follows the first iteration because the AMR pass zeroes the
   velocity; an end-of-step update could only shrink `dt`.
3. `solve_semquad_energy` assembles mass, stiffness, advection and source
   blocks, adds entropy-viscosity diffusion, latent apparent capacity and
   radiogenic decay, and applies the variable-step BDF2 update. With strain
   weakening on, a BDF2 transport for the weakening field follows.
4. Picard compares the new temperature with its iterate, under-relaxes and
   stops below `pic_tol`; optional rejection restores the previous flow and
   halves the relaxation. `pic_mode=:newton` replaces the loop with a damped
   Newton (`driver/step_newton.jl`, `driver/newton_tangent.jl`) and falls back
   to Picard on failure.
5. After convergence the Maxwell stress advances one backward-Euler step when
   the shear modulus is positive, the BDF2 levels rotate, `t`/`step` advance,
   and `_step_diagnostics` builds the history row from `diagnostics/`.
6. Every `amr_every` steps, `_amr_step!` marks leaves, runs the balanced cycle
   (`amr/cycle.jl`, with the opt-in `amr/cap_fallback.jl` when the marked prefix
   is entirely at the level cap), enforces depth/leaf caps, rebuilds
   `SemStokes`, snapshots AMR records, transfers temperature/weakening/stress,
   zeroes velocity and drops stale MG tree entries. Frames/checkpoint are
   written, then the steady criterion decides whether to stop.
7. The next step starts from the rotated levels, transferred fields and current
   mesh.

**Next:** read [src/README.md](../src/README.md) and `src/QuaST.jl` alongside
this page, then the `README.md` of the folder you are about to change.
