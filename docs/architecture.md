# Architecture

This page describes the code layout: the six layers, the files that belong to
each, the include order that makes the single Julia module legal, the
dependency direction, and the path of one time step. It is written for a
contributor who is about to change a file; the user-facing equations and
parameter reference live in [reference-equations.md](en/reference-equations.md)
and [reference-config.md](en/reference-config.md).

`src/` is one Julia module. `src/QuaST.jl` fixes the include order and the
export list; every other file is included by it. The eight folders hold 216
Julia files and 82 524 lines; with `QuaST.jl` (727 lines) the module is 217
files and 83 251 lines (exact line counts). The discrete objects are Taylor–Hood `Q_p`/`Q_{p-1}` or locally
conservative discontinuous-pressure `Q_p`/`P_{-(p-1)}` (`SemDGP`) pairs on
Gauss–Legendre–Lobatto nodes, integrated with Gauss–Legendre quadrature at
`p + 2` points per direction and no mass lumping; the default is `p = 2`. The
tree is grouped by the object a file acts on, and the six layers below give the
second reading: what may call what.

The package needs one external dependency, `HDF5.jl` (pinned by `Project.toml`
and the committed `Manifest.toml`), for checkpoints and XDMF output. The other
entries are the standard library: `Base64`, `LinearAlgebra`, `Printf`, `Random`,
`SHA`, `SparseArrays`, `TOML` and `Test` are used by the module, tests or tools.

## The six layers

| Layer | What it owns | Where it lives |
|---|---|---|
| 1. Data and mathematical primitives | GLL nodes, weights and the Gauss–Legendre rule; the reference element; reentrant `SolverContext`; the 2:1-balanced quadtree, face table, face queries, global/local balancer; the scalar `Q_p` space (`SemQuad`), discontinuous `P_{-(p-1)}` space (`SemDGP`), mass matrix and hanging-node constraints; point evaluation; inter-mesh transfer; nodal strain-rate/spin reconstructions; threading helpers; named finite/positive guards | `core/` except the geometry/ALE files, `poisson.jl` and `wall_strip.jl` |
| 2. Geometry and mapping | `AbstractGeometry` and its seven concrete types (`CartesianBox`, `AffineBox`, `CurvedBox`, `PolarAnnulus`, `AxisymmetricShell`, `FreeSurfaceBox`, `FreeSurfaceAnnulus`); maps, inverses and derivatives; unified 1-D periodic/natural cubic splines (`ale_spline.jl`); harmonic/weighted-Laplace ALE mesh smoothing (`ale_harmonic.jl`); leaf/face metrics, curvature, and metric cache; logical boundary registry, perimeters and seam checks; physical measures/heights/gravity; compiler `@max_methods` inference budget; wall-strip predicates and wall-graded tree builders; the annular, axisymmetric-shell, and free-surface base states | `core/geometry_*.jl`, `core/ale_spline.jl`, `core/ale_harmonic.jl`, `core/wall_strip.jl`, `physics/annulus_base.jl` |
| 3. Discretization | Taylor–Hood (`Q_p`/`Q_{p-1}`) and discontinuous-pressure (`SemDGP` `P_{-(p-1)}`, `stokes/pressure_dgp_assembly.jl`) reference-element and variable-viscosity assembly (`assembly_var*.jl`); divergence (`operator_B.jl`) and compressibility (`operator_Pcm.jl`) operators; implicit FSSA stabilization (`stokes/fssa.jl`); two-phase Darcy–Stokes compaction (Boussinesq and ALA, `physics/two_phase_*.jl`); boundary-load and wall-row assembly; matrix-free velocity stiffness (`kop*.jl`, `par_region.jl`, `apply.jl`) and `Kgeo`/`Kgeo'`/`Kp`/`Kp'` tangent applies (`kgeo_mf.jl`, `kp_mf.jl`); `SemStokes`; BDF2 energy operator/step/BCs, two-mesh conservative CG ALE (`physics/ale_cg.jl`), and box/mapped entropy viscosity; latent JVP; Eulerian DG-SEM (`dg_*.jl` with Piola ALE GCL and local BFS conservative limiter) and CG-EV (`composition_ev.jl`) composition; gradient-jump, field, and weighted `:composite` AMR indicators; verification Poisson operator | `stokes/` (state, assembly, operators, `fssa.jl`, `kop*.jl`, `par_region.jl`, `apply.jl`, `kgeo_mf.jl`, `kp_mf.jl`, `boundary_loads.jl`, `velocity_bc.jl`, `wall_constraints.jl`, `rotation_gauge.jl`), `physics/ale_cg.jl`, `physics/energy*.jl`, `physics/entropy_viscosity*.jl`, `physics/dg_*.jl`, `physics/composition_ev.jl`, `physics/two_phase_*.jl`, `amr/indicator*.jl`, `core/poisson.jl` |
| 4. Linear solvers | `:auto` selector, sparse direct saddle with shift ladder, Jacobi diagonals, generic Krylov, validation/linear-branch dispatch (`solve_var_*.jl`), multigrid hierarchy/transfer/V-cycle/level cache, overlapping element-patch and coupled `(u, p)` Vanka smoothers (`mg/vanka.jl`), pressure block, BFBT diagonal, S1 inner solves (`s1solve*.jl`), saddle solve with inner V-cycle/CG/GMRES (`semquad_mg_gmres`) and matrix-free `applyKp`/`applyKp_T` | `stokes/selector.jl`, `stokes/direct.jl`, `stokes/diag.jl`, `stokes/krylov.jl`, the `solve_*` files; `mg/` |
| 5. Physics | Parameter card and validation, viscosity/Peierls/composite laws (`constitutive*.jl`) and derivatives, true VEP trial-stress return mapping and exact dissipation (`maxwell_vep.jl`), Eulerian Maxwell stress advection including axisymmetric cylindrical tensor diffusion (`maxwell_advect.jl`), paleowattmeter grain-size kinetics and TR-BDF2 transport (`grain_size_*.jl`), multi-lithology `MaterialModel`/`MaterialSpec` types and mixing (`materials_*.jl`), `MantleScales` SI unit converter (`scales.jl`), Perple_X/HeFESTo/BurnMan `ThermoTable` and loaders (`thermo_table*.jl`), Katz (2003) partial melting (`melting.jl`), 1-D core cooling (`core_cooling.jl`), surface processes (`surface_processes.jl`) and ALE kinematics (`ale_kinematics.jl`), spatially/thermally variable `k`/`H`/`G`, Drucker–Prager/Rankine-tensile/weak-zone branches, phase transitions and latent heat, reference state/EOS, Maxwell kernels and regime diagnostics, strain weakening (with optional EV), volume-weighted conservative Lagrangian PIC thermochemical tracers (`tracer_*.jl`) | `physics/` except the discretization files and `annulus_base.jl` |
| 6. Driver and services | Modular time loop (`run.jl` + `run_*.jl`) and nonlinear solvers (Picard & full-orthogonality matrix-free Newton–MG including Newton–FSSA, `step_newton*.jl`), discrete steady/transient/Revolve-checkpointed Stokes–energy adjoints (direct and matrix-free MG) and L-BFGS inversion (`adjoint_*.jl`), AMR step/policy, HDF5 checkpoints (`checkpoint_*.jl`), VTU/VTP/PVD/HDF5+XDMF export (`export_*.jl`), safe TOML math expressions and declarative TOML cards (`expr_*.jl`, `toml_*.jl`), declarative postprocessors and depth profiles (`diagnostics/postprocess.jl`), history rows, acceptance and geodynamic diagnostics (`geodynamics_wall.jl`, `dynamic_topography.jl`, `gravity_geoid.jl`, `plate_kinematics.jl`, `seismic.jl`, `work_dissipation.jl`, `heat_budget.jl`), public API/reporting | `driver/`, `amr/` except `indicator*.jl`, `io/`, `diagnostics/` |

A file belongs to the discretization layer when it assembles, applies or
evaluates a discrete operator, or holds that operator's state. It belongs to
physics when it states a material/thermodynamic relation on its arguments. It
belongs to geometry when it defines the map between the logical reference
square and physical space, or a quantity that depends on that map (a metric, a
wall normal, a mapped base state). A folder groups files by object, so one
folder can feed more than one layer: `stokes/` and `physics/` feed two layers,
`amr/` gives its indicators to discretization and its policy to services.

## The folders

| Folder | Files | Lines | Layers | What belongs there |
|---|---:|---:|---|---|
| `core/` | 33 | 9 948 | 1, geometry, one verification operator | GLL/quadrature, `FEData`, guards, `SolverContext`, quadtree/faces/table/balance/local-balance (including `:periodic_x` seams), geometry types/map/metrics/face-metrics/curvature/cache/measures/topology/polar-annulus/free-surface/free-surface-annulus/axisymmetric-shell/max-methods, `ale_spline.jl`, `ale_harmonic.jl`, wall-strip predicates & wall-graded builders, `SemQuad`/`SemDGP`, mass, constraints, evaluation, transfer, strain-rate/spin reconstructions (with pole-regularized axisymmetric hoop strain), deterministic threading, Poisson verification |
| `physics/` | 60 | 22 741 | 5, plus energy/composition/two-phase/ALE discretization and the mapped base state | `Params` (types/validation/base), `ThermoTable` & loaders, `EOS` profile/refstate, `MaterialModel` types/mixing, `MantleScales`, constitutive/Peierls/composite/η/plastic (including Rankine tensile cutoff)/weak-zone laws, phases/latent, two-mesh conservative CG ALE (`ale_cg.jl`), energy assembly/kernels/step/BC/JVP, box/mapped entropy viscosity, Maxwell kernels/VEP return mapping & dissipation/stress advection (`maxwell_advect.jl` with axisymmetric cylindrical tensor Laplacian)/reports, weakening (with EV), grain-size kinetics/TR-BDF2 transport, phase buoyancy, surface processes & ALE kinematics, Katz (2003) partial melting, steady & transient Boussinesq/ALA two-phase Darcy–Stokes operators/solves/porosity & volatile transport (`two_phase_transient.jl`), 1-D core cooling, volume-weighted conservative PIC tracers (swarm/advect/projection/history), Eulerian DG-SEM (`dg_*`, including Piola GCL `dg_ale.jl` and local BFS conservative limiter) and CG-EV (`composition_ev.jl`), `annulus_base.jl` |
| `stokes/` | 33 | 12 053 | 3 and 4 | `SemStokes`, discontinuous `SemDGP` assembly (`pressure_dgp_assembly.jl`), reference/leaf assembly, variable assembly (workspace/box/mapped/dispatcher), implicit FSSA (`fssa.jl`), divergence `B` (`operator_B.jl`) and compressibility `Pcm` (`operator_Pcm.jl`), boundary loads, velocity BC, wall rows, rotation & `:x_translation` gauge, matrix-free `K` (`kop*`, `par_region.jl`, `apply.jl`) and `Kgeo`/`Kgeo'`/`Kp`/`Kp'` (`kgeo_mf.jl`, `kp_mf.jl`), Jacobi diagonal, direct solve, Krylov, selector, solve paths (`solve_var*`), Walker–Ni QR Anderson (`anderson.jl`) |
| `mg/` | 13 | 5 288 | 4 | Hierarchy model and transfer construction, level cache, overlapping velocity-patch & standalone coupled `(u, p)` Vanka smoothers (`vanka.jl`), operator build, V-cycle, pressure block, BFBT diagonal, S1 inner solves (`s1solve_level.jl`, `s1solve_cg.jl`, `s1solve.jl`), saddle orchestration (including inner `semquad_mg_gmres`, `SemQuadSaddleWork` and `applyKp`/`applyKp_T`), and symmetric 3-field two-phase GMG + 2×2 Schur FGMRES (`two_phase_saddle.jl`) |
| `amr/` | 12 | 3 274 | 3 (indicators) and 6 (policy) | Gradient-jump (`indicator.jl`), field-level (`indicator_fields.jl`), and weighted `:composite` (`indicator_composite.jl`) indicators; leaf primitives, hard budget, coarsening gate/plan, cooldown, cap-aware fallback, balanced cycle, AMR pass, wall refinement |
| `driver/` | 35 | 19 161 | 6 | Public API, buoyancy/mass closures, step control, modular time loop (`run.jl` + `run_hooks`/`run_state`/`run_validation`/`run_init`/`run_flow`/`run_newton_bridge`/`run_fs_ale`/`run_materials_w5`/`run_barriers`/`run_post_step`), Picard/Newton-MG (`step_newton_residual`/`step_newton_jvp`/`step_newton`), discrete steady/transient/Revolve-checkpointed direct & matrix-free MG adjoints & L-BFGS inversion (`adjoint_jtvp`/`adjoint_workspace`/`adjoint_solve`/`adjoint_sensitivity`/`adjoint_revolve`/`adjoint_inversion`), Maxwell state/reports, `eta_ref` report, `run_config` & `restart_guard`, diagnostics row, run diagnostics, AMR step |
| `io/` | 17 | 5 471 | 6 | HDF5 checkpoint (`checkpoint_schema`/`save`/`load`/`config`/`cooldown`/`tree`, including `tracer_w` and `fs_prev_*` 3-mesh BDF2 ALE restart), VTK/XDMF export (`export_vtk_core`/`vtu`/`vtp_pvd`/`xdmf`), safe math expressions (`expr_eval`/`expr_parse`), TOML cards & runner (`toml_schema`/`toml_parse_ext`/`toml_parse`/`toml_save`/`toml_run`) |
| `diagnostics/` | 13 | 4 588 | 6 | Nusselt/wall flux, flow/volume/local mass conservation, work-dissipation/VEP energy partition & heat budget, exact residual, level statistics, consistent boundary flux, geodynamic observables (`geodynamics_wall`/`dynamic_topography`/`gravity_geoid`/`plate_kinematics`/`seismic`), quadrature-weighted depth profiles & declarative postprocessors (`postprocess.jl`) |

Outside the module are the `examples/` cards, the `test/` gates and runner,
the `benchmarks/` timings and archived records, the `scripts/` campaign and
documentation tools, and the `aspect_runs/` inputs/plugin. None is loaded by
`QuaST`; the Julia ones call it, and `aspect_runs/` belongs to the other code
in the comparison.

## Include order

`include` is textual insertion into the module body. The order is constrained
only by definition-time references: a struct field type, supertype, method
signature or `const` initializer that names a type from another file. A
function body may call anything defined later, which is why `driver/run_post_step.jl`
can call `save_semquad_state` although `io/` is included after it.

```text
physics/     revision tosi_law thermo_table thermo_table_io eos_profile refstate
             params_types params_validation params_base constitutive
             constitutive_peierls constitutive_composite scales melting
             core_cooling materials_types materials_mix phase
core/        gll guards fe quadtree quadtree_table quadtree_faces
             quadtree_balance quadtree_local_balance geometry_types geometry_map
             geometry_metrics geometry_face_metrics geometry_curvature
             geometry_cache geometry_measures geometry_topology
             geometry_polar_annulus ale_spline ale_harmonic geometry_free_surface
             geometry_free_surface_annulus geometry_axisymmetric_shell
             geometry_max_methods wall_strip
physics/     annulus_base
core/        semquad parallel constraints poisson eval transfer strain_rate
             semdgp
amr/         leaf_ops budget indicator
physics/     latent entropy_viscosity entropy_viscosity_mapped energy_workspace
             energy_kernel_box energy_kernel_mapped energy_assembly
             energy_latent_jvp ale_cg energy energy_bc eta_weak_zone eta_plastic
             eta_laws maxwell_kernels maxwell_band maxwell_regime
             maxwell_reference maxwell_force maxwell_softening maxwell_vep
             weakening phase_buoyancy tracer_swarm tracer_advect
             tracer_projection tracer_history dg_field dg_limiter dg_transport
             dg_ale dg_amr composition_ev maxwell_advect grain_size_kinetics
             grain_size_transport surface_processes ale_kinematics
amr/         cooldown cap_fallback coarsen_gate coarsen_plan cycle
stokes/      state selector direct krylov assembly pressure_dgp_assembly kop
             kop_eta kop_kernels_box kop_kernels_mapped par_region apply kgeo_mf
             kp_mf diag solve_const assembly_var_workspace assembly_var_box
             assembly_var_mapped assembly_var boundary_loads velocity_bc
             wall_constraints rotation_gauge solve_var_validate solve_var_linear
             solve_var_core solve_var_fallback solve_var anderson
physics/     two_phase_ops two_phase_solve two_phase_transient
stokes/      fssa operator_B operator_Pcm
mg/          hierarchy transfer levelcache vanka build vcycle pressure bfbt
             saddle two_phase_saddle s1solve_level s1solve_cg s1solve
amr/         wall_refine indicator_fields indicator_composite amr_pass
driver/      run_hooks picard_control newton_tangent step_newton_residual
             step_newton_jvp step_newton adjoint_physics adjoint_jtvp
             adjoint_workspace adjoint_solve adjoint_sensitivity
             adjoint_revolve adjoint_inversion maxwell_state maxwell_reports
             eta_ref_report run_config restart_guard diagnostics_row
             run_diagnostics
core/        context
driver/      amr_step buoyancy step_control run_state run_barriers run_fs_ale
             run_materials_w5 run_validation run_init run_flow run_newton_bridge
             run_post_step api run mass
io/          checkpoint_cooldown checkpoint_config checkpoint_tree
             checkpoint_schema checkpoint_save checkpoint_load export_vtk_core
             export_vtu export_vtp_pvd export_xdmf expr_eval expr_parse
             toml_schema toml_parse_ext toml_parse toml_save toml_run
diagnostics/ nusselt flow work_dissipation heat_budget exact_residual
             level_stats flux geodynamics_wall dynamic_topography gravity_geoid
             plate_kinematics seismic postprocess
```

The first `physics/` block is the type layer: `TosiLaw`, `SemRefProfile` and
`SemRefState` are field types of `Params`, so `tosi_law.jl`, `eos_profile.jl`
and `refstate.jl` precede `params_types.jl`; `constitutive*.jl` and `phase.jl`
follow because their methods annotate `pr::Params`. `revision.jl` opens the
sequence. The geometry group follows the quadtree (`CartesianBox(qt)` names
`Quadtree`) and must precede `core/semquad.jl`; `geometry_max_methods.jl`
raises the compiler `@max_methods` inference budget after all seven geometry
types exist, and `annulus_base.jl` follows because its methods dispatch on the
concrete geometry types. `core/strain_rate.jl` and `core/semdgp.jl` precede
`physics/` so material laws and tracers never reach up into `driver/` or
`stokes/`. `core/context.jl` sits immediately after `driver/run_diagnostics.jl`
so `DEFAULT_CONTEXT` aliases every cached type and diagnostic `Ref` already
defined. Inside `driver/`, `run_state.jl` defines the non-parametric concrete
`_SimConfig` and `_SimLoopState` containers consumed by the modular `run_*.jl`
stages before `api.jl` and `run.jl`.

Three seams are worth noting. `core/constraints.jl` owns the affine-constraint
builder used by both the solves and the energy/weakening steps. The geometry
group is split by responsibility (types, map, metrics/face-metrics/curvature/cache,
measures, topology, concrete geometries, splines/harmonic smoothing). The
generic Krylov solver lives in `stokes/krylov.jl` even though the multigrid
saddle uses it, because the direct solver and the Newton step are its other
consumers.

## The dependency direction

Apart from the accepted cycles below, calls run down the layers, not back up.

| Caller | Depends on | Boundary |
|---|---|---|
| `driver/` | every other layer | nothing calls the driver |
| `amr/` | `core/`, physics/material indicators in `indicator_fields.jl`/`indicator_composite.jl`; `stokes/` only in `amr_pass.jl`, which rebuilds `SemStokes` after a cycle | assembles no operator |
| `mg/` | `stokes/` for the matrix-free operator and Krylov workspace, `core/` | no physics, no direct factorization of the fine saddle |
| `stokes/` | `core/`, geometry metrics, `mg/` for the preconditioner, material closures handed in by the driver | does not own the time step or build `Params` |
| `physics/` | `core/` (including `strain_rate.jl` and `semdgp.jl`) when evaluating/assembling a field; geometry in `annulus_base.jl` | assembles no Stokes block (except two-phase Darcy–Stokes in `two_phase_*.jl`) |
| geometry files | `core/` for the tree/reference element; `physics/refstate` for the base-state interface | defines a map/metrics; never assembles or solves |
| `io/` | `core/` for tree rebuild; geometry layer for identity | writes no frames/history |
| `diagnostics/` | `core/`, geometry, the card, solved fields | changes no state |

## The boundary-condition implementation map

The boundary conditions cross six areas. The card holds and validates the data;
the Stokes boundary layer turns it into wall rows, constraints and a gauge; the
assembly integrates tractions; the driver hands the card fields in.

| Part | File | Responsibility |
|---|---|---|
| Card API and validation | `physics/params_types.jl`, `physics/params_validation.jl` | `Params` carries `bc`, per-wall `wall_bc`, and per-wall `wall_u`/`wall_un`/`wall_t`/`wall_tn`; the keyword constructor resolves `:same` and refuses values that would be silently dropped, the all-open pure-traction case, and unconstrained rigid motions. |
| Wall indices, normal flux and composed boundary barrier | `stokes/velocity_bc.jl` | Wall-index map, mapped normal flux, rigid-mode Gram/check, fixed-DOF lifting, perimeter, and the `_semquad_velocity_boundary` composition. |
| Mapped wall rows and nullspace | `stokes/wall_constraints.jl` | Free-slip `n . u = g`, moving rigid wall-frame data, open-wall rows, hanging-node merge, no-wall sentinel, and the rigid-mode nullspace construction. |
| Rotation and translation gauge | `stokes/rotation_gauge.jl` | Angular-momentum projection onto the rigid-rotation mode on free-slip rings, horizontal `:x_translation` gauge projection on `:periodic_x` boxes (auto-disabled under sloped FSSA), torque-balance load check, and mapped discrete torque-defect projection. |
| Boundary-face load | `stokes/boundary_loads.jl` | Integrates `wall_t`/`wall_tn` over wall faces into the unreduced load; repeats the per-wall validators for direct library calls. |
| Driver hand-off | `driver/run_flow.jl`, `driver/run_newton_bridge.jl`, `driver/run.jl` | Passes the card's `bc`/wall fields to `solve_semquad_stokes_var` in both Picard and Newton–Krylov (`pic_mode = :newton`, gate `G306`) paths, including `:open` walls and time-dependent `(x, y, t)` closures. |

Every per-wall entry defaults to `nothing` and `wall_bc` to `:same`, so a card
that sets none follows the closed-wall path. The geometry layer decides whether
the rows are Cartesian dof rows or mapped wall-frame relations.

## The three deliberate cycles

### Matrix-free operator and multigrid preconditioner

`stokes/solve_var_core.jl` and `stokes/solve_var_linear.jl` call `mg/build.jl`
for the hierarchy, `mg/pressure.jl` for the pressure block and `mg/saddle.jl`
for the outer solve; `mg/` calls back into `stokes/kop.jl` (operator build),
`stokes/diag.jl` (reduced diagonal, dense coarse operator), `stokes/apply.jl`
(`_semquad_apply_Kred*`) and `stokes/solve_var.jl` (`assemble_only=:mg`). The
cycle is the structure of matrix-free multigrid: a V-cycle over the operator
cannot hide the operator's per-level kernels without ceasing to be matrix-free,
the same shape as deal.II's `MatrixFreeOperators`/`MGTransfer` and ASPECT's
`StokesMatrixFree`/`StokesPreconditioner`. Containment: calls from `stokes/`
into `mg/` are confined to `stokes/solve_var_core.jl` and
`stokes/solve_var_linear.jl`.

### The quadtree as one object across its topology files

`core/quadtree.jl` holds the tree type and split/merge primitives;
`core/quadtree_table.jl` maintains the flat face table;
`core/quadtree_faces.jl` answers neighbor and face-pair queries;
`core/quadtree_balance.jl` and `core/quadtree_local_balance.jl` hold the 2:1
balancer and local worklist. Calls among them are cyclic by design because they
share one leaf representation and one legality rule; review them together.

### Coarsening gate and plan as one policy

`amr/coarsen_gate.jl` and `amr/coarsen_plan.jl` are two halves of one policy and
call each other: the plan asks the gate whether a quartet may merge
(`_merge_allowed`), and the gate reads the plan's ledger (`will_refine`,
`granted`) and `_kids4`. The cycle is accepted because they implement one
policy; they are separate only because the gate is the switchable part
(`amr_coarsen_gate`). A change to merge rules belongs in both.

## Diagnostics are out-parameters

The module reports what a call did through module-level `Ref`s and counters
(all isolated per task by `core/context.jl` `SolverContext`):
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
producers still write the context Refs; the snapshot changes the reader side,
not the contract.

Per-call records describe one call and are overwritten by the next; no
arithmetic reads one back. Per-run records span the run and are read afterwards.
Settings are kept apart from records: `SEMQUAD_MG_LEVEL_CACHE`,
`SEMQUAD_MG_SERIAL_DOFS` and the region switches are inputs the solver reads,
while the `LAST_*` family records what it did.

## One time step

The flow is quasi-static: solve the Stokes saddle with the current rheology,
advance the energy equation, advance post-step history/composition/ALE state,
and repeat.

```text
run_semquad_simulation                         driver/api.jl
  └─ _run_semquad_simulation                   driver/run.jl
       ├─ _validate_run_inputs                 driver/run_validation.jl
       ├─ _init_simulation_state               driver/run_init.jl
       ├─ Picard or Newton iteration           driver/run.jl / step_newton*.jl
       │    ├─ _driver_solve_flow!, snapshot!  driver/run_flow.jl, run_diagnostics.jl
       │    │    ├─ viscosity closure          physics/ (constitutive*, eta_*, maxwell_*)
       │    │    ├─ buoyancy and phase load    driver/buoyancy.jl
       │    │    └─ solve_semquad_stokes_var   stokes/solve_var*.jl
       │    │         ├─ auto selector         stokes/selector.jl
       │    │         ├─ direct: LU + shifts   stokes/direct.jl
       │    │         └─ MG: FGMRES/V-cycle    mg/
       │    └─ solve_semquad_energy            physics/energy.jl
       ├─ _driver_advance_post_step!           driver/run_post_step.jl
       ├─ _step_diagnostics                    driver/diagnostics_row.jl
       ├─ _driver_commit_ale! (if ALE)         driver/run_fs_ale.jl
       ├─ _driver_amr_and_project!             driver/run_post_step.jl, driver/amr_step.jl
       ├─ callback -> frames/log               examples/case_realistic_2d.jl
       ├─ _driver_save_checkpoint              driver/run_post_step.jl, io/checkpoint_save.jl
       └─ _driver_finalize_simulation          driver/run_post_step.jl
```

1. `_validate_run_inputs` validates all card/driver options up front,
   `_run_config` builds the canonical restart dictionary, and
   `_init_simulation_state` restores checkpoints or initializes mesh, fields,
   tracers, DG/EV composition, grain size, and `_SimLoopState`.
2. Each time step copies the start-of-step temperature and enters the Picard
   loop (`maxpic` iterations; one on the production card). Each iteration calls
   `_driver_solve_flow!`, which builds the viscosity closure from immutable
   local bindings (material law, weak zone, composition, melt, `eta/eta_ref`,
   Maxwell/VEP), assembles the buoyancy/phase/FSSA load, and calls
   `solve_semquad_stokes_var`. The driver snapshots solver diagnostics and
   checks `stokes_tol`.
3. The CFL update follows the first iteration because the AMR pass zeroes the
   velocity; an end-of-step update could only shrink `dt`.
4. `solve_semquad_energy` assembles mass, stiffness, advection and source
   blocks, adds entropy-viscosity diffusion, latent apparent capacity,
   radiogenic decay, and ALE mesh advection, and applies the variable-step BDF2
   update. With `pic_mode=:newton`, `_driver_invoke_newton` replaces the Picard
   loop with damped Newton–Krylov (`driver/step_newton*.jl`) and falls back to
   Picard on failure.
5. After convergence, `_driver_advance_post_step!` advances Maxwell/VEP stress
   (including optional Eulerian stress advection `maxwell_advect.jl`),
   grain size, tracer plastic history, Katz partial melting, transient
   two-phase porosity and equilibrium volatile transport (`two_phase_transient.jl`),
   PIC tracers, and Eulerian DG/CG-EV composition; `t`/`step` advance,
   `_step_diagnostics` builds the history row, and core cooling updates `T_cmb`.
6. When an ALE free surface is active, `_driver_commit_ale!` commits the new
   surface geometry, evicts stale metric caches, rescales DG fields, and clamps
   tracers. Every `amr_every` steps, `_driver_amr_and_project!` runs
   `_amr_step!`, transfers all active fields/tracers/DG/CG-EV, zeroes velocity,
   and drops stale MG tree entries.
7. Callbacks and checkpoints run, the steady criterion decides whether to stop,
   and `_driver_finalize_simulation` refreshes any stale velocity, writes the
   final checkpoint and regime reports, and returns the result tuple.

**Next:** read [src/README.md](../src/README.md) and `src/QuaST.jl` alongside
this page, then the `README.md` of the folder you are about to change.
