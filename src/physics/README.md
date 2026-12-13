# physics

The material, surface, thermochemical, and energy physics: the parameter card,
the reference state and EOS, 2-D `ThermoTable` thermodynamics, viscosity/Peierls/
composite/plastic/weak-zone laws with derivatives, true VEP return mapping,
grain-size evolution and damage, multi-lithology `MaterialModel` mixing, phase
transitions and latent heat, surface processes and ALE kinematics, Katz (2003)
partial melting, two-phase Darcy–Stokes compaction, 1-D core cooling, Maxwell
viscoelastic updates, PIC tracers, Eulerian DG-SEM/CG-EV composition, and the
BDF2 energy operators. Stokes assembly is in `stokes/`, the time loop in
`driver/` and the mesh policy in `amr/`.

## Files

| File | Lines | Responsibility |
|---|---:|---|
| `ale_kinematics.jl` | 523 | ALE free-surface evolution (`advance_free_surface`, `ale_mesh_velocity`) for `FreeSurfaceBox` (closed and `:periodic_x`) and `FreeSurfaceAnnulus`. |
| `annulus_base.jl` | 316 | Geometry-dispatched base state: radial log/H and spherical-shell profiles, wall references, mapped base curvature, and annular initial conditions. |
| `composition_ev.jl` | 241 | Continuous CG-SEM scalar Entropy Viscosity compositional transport (`solve_semquad_composition_ev`) and conservative solid-frame scalar transport helper. |
| `constitutive.jl` | 117 | Viscosity bounds (`_clip_eta`) and closed-form laws `:expT`, `:expTz`, `:arrhenius` with analytic temperature derivatives. |
| `constitutive_composite.jl` | 464 | `:composite` diffusion–dislocation–Peierls creep (`CompositeIsoState`, `composite_branch_inv`, `eta_composite_at`, `deta_composite_at`), isostress/harmonic rules, and grain-size sensitivity. |
| `constitutive_peierls.jl` | 167 | Peierls low-temperature exponential creep (`COMP_ISO_MAXIT`, `COMP_ISO_TOL`, `composite_Tnd`, `peierls_active`, `peierls_strain_rate`, `peierls_eta_at`). |
| `core_cooling.jl` | 204 | 1-D parameterized core-mantle boundary cooling (`CoreCoolingModel`, inner-core freezing latent heat, radiogenic core heating, `advance_core_temperature`). |
| `dg_amr.jl` | 191 | Locally conservative `1->4` and `4->1` AMR transfer for `DGField` (`transfer_dg_field`). |
| `dg_field.jl` | 352 | `DGField`: Gauss–Legendre `Q_p` discontinuous element space, initialization, total mass, and bounded projection to `SemQuad` (`dg_to_semquad`). |
| `dg_limiter.jl` | 158 | Zhang & Shu (2010) cell-mean-preserving positivity/bound limiter (`dg_limit_bounds!`). |
| `dg_transport.jl` | 510 | Locally conservative upwind DG-SEM flux assembly and SSP-RK3 time stepper (`advance_dg_field!`), box and mapped. |
| `energy.jl` | 178 | `solve_semquad_energy`: the BDF2/backward-Euler energy step, box and mapped (including optional two-phase melt heat advection). |
| `energy_assembly.jl` | 180 | `assemble_semquad_energy`: the public entry that selects the box or mapped block assembler and builds the sparse operators. |
| `energy_bc.jl` | 380 | Energy boundary terms: Dirichlet lifting, Neumann/Robin heat-flux walls, and prescribed wall-flux right-hand side, box and mapped. |
| `energy_kernel_box.jl` | 358 | The historical box energy leaf kernel and its block/thread assembly; the body is kept verbatim so the nine state hashes pin it. |
| `energy_kernel_mapped.jl` | 412 | The mapped energy leaf kernel (including axisymmetric, ALE mesh velocity, and variable `k`/`H` support) and the block dispatcher. |
| `energy_latent_jvp.jl` | 265 | The latent-heat directional derivative (JVP) of the energy operator for the Newton path, box and mapped. |
| `energy_workspace.jl` | 206 | Energy-assembly workspace types (scratch, buffers, config) and the deterministic buffer pool. |
| `entropy_viscosity.jl` | 215 | Entropy-viscosity globals, cell statistics, EV field and EV Nusselt number on `CartesianBox`. |
| `entropy_viscosity_mapped.jl` | 237 | Mapped/axisymmetric entropy-viscosity globals, cell statistics, and EV field. |
| `eos_profile.jl` | 342 | `SemRefProfile`: EOS-integrated reference state (Adams–Williamson, Murnaghan, and `ThermoTable`) and its profile accessors. |
| `eta_laws.jl` | 346 | Quadtree viscosity closures `semquad_eta_at` and their analytic derivatives, the SPD factor and pressure/chi derivative hooks. |
| `eta_plastic.jl` | 266 | Drucker–Prager plastic branch with Rankine/Griffith tensile yield cutoff (`yield_tensile`): yield stress, plastic strain rate and visco-plastic viscosity, plus yield/weak predicates. |
| `eta_weak_zone.jl` | 52 | The multiplicative weak-zone factor. |
| `grain_size_kinetics.jl` | 240 | Austin–Evans (2007) / Bercovici–Ricard (2012) paleowattmeter grain-size growth/reduction kinetics and viscous dissipation rate. |
| `grain_size_transport.jl` | 224 | Positivity-preserving Strang-split log-space grain-size transport (`solve_semquad_grain_size`, CN/BE/BDF2 with EV). |
| `latent.jl` | 77 | Per-transition latent-heat coefficients and latent activity predicates. |
| `materials_mix.jl` | 429 | Multi-lithology volume-fraction normalization and mixing rules (viscosity, `k`, `H`, `G`, `B`, yield, and 2-D `ThermoTable` thermodynamics). |
| `materials_types.jl` | 341 | `MaterialSpec` (with `yield_tensile`) and `MaterialModel` types, constructors, validation, and single-lithology evaluators. |
| `maxwell_advect.jl` | 213 | Operator-split Eulerian Maxwell stress advection (`advect_semquad_maxwell_stress`, CN/BE with optional entropy viscosity and diffusion) preserving deviatoric symmetry. |
| `maxwell_band.jl` | 84 | Validity band of the linearised co-rotational update (`MAXWELL_COROTATION_BOUND`, `maxwell_corotation_band`). |
| `maxwell_force.jl` | 154 | Lagged Maxwell stress as the momentum load `div(a tau^n)`, `a = eta/(eta + G dt)`. |
| `maxwell_kernels.jl` | 129 | Scalar relaxation step and linear / exact 2x2 matrix-exponential Jaumann co-rotational updates (`maxwell_stress_corotate_exact`). |
| `maxwell_reference.jl` | 86 | Analytic Maxwell solutions the gates converge to. |
| `maxwell_regime.jl` | 126 | Material versus effective viscosity regime of a viscoelastic run (measurement only). |
| `maxwell_softening.jl` | 71 | `eta_eff` softening of a Newton viscosity factory, with chain-rule derivatives. |
| `maxwell_vep.jl` | 358 | True viscoelastic-plastic (VEP) trial-stress return mapping (`vep_trial_stress`, `vep_return_mapping_point`, `vep_consistent_tangent_eta`) and exact irreversible dissipation (`vep_dissipation`). |
| `melting.jl` | 396 | Katz et al. (2003) anhydrous/hydrous peridotite partial melting (`KatzMeltingModel`, solidus/liquidus, `katz_melt_fraction`, `nondim_melt_state`, `eta_melt_factor`, `update_melt_depletion!`). |
| `params_base.jl` | 17 | `Tbar`/`dTbar`: scalar internally heated conduction base profiles. |
| `params_types.jl` | 349 | `Params`: parameter card type (including `yield_tensile`) and field-level documentation. |
| `params_validation.jl` | 457 | `Params` keyword constructor: defaults, all card validation and wall-BC rules; throw order and messages are frozen. |
| `phase.jl` | 204 | `PhaseTransition`, phase function and temperature/depth derivatives, and latent coefficient. |
| `phase_buoyancy.jl` | 76 | Phase-anomaly buoyancy load (base state subtracted), box and mapped. |
| `refstate.jl` | 245 | `SemRefState`, adiabat/rho/alpha/cp/`semquad_P_hydro` accessors, scalar base `T` and gradient/Laplacian, mapped-curvature interface. |
| `revision.jl` | 87 | `PHYSICS_REVISION` (behaviour version checked at restart) and `PHYSICS_REVISION_LOG` (structured revision history). |
| `scales.jl` | 331 | Bidirectional `MantleScales` SI / geodynamic unit converter (`params_from_si`, `rayleigh_number`, `dissipation_number`, `mantle_scale_summary`). |
| `surface_processes.jl` | 352 | Surface evolution laws (`AbstractSurfaceProcess`, `LinearDiffusionSurface`, `RoeringNonlinearSurface`, `StreamPowerSurface`) and `WaterLoadModel` / GIA surface loads. |
| `thermo_table.jl` | 400 | `ThermoTable` struct and allocation-free 2-D `(T, P)` bilinear/bicubic `thermo_eval`. |
| `thermo_table_io.jl` | 316 | Zero-dependency Perple_X `.tab`, BurnMan CSV, and HeFESTo ASCII table parsers and unit converters. |
| `tosi_law.jl` | 135 | Tosi et al. (2015) viscoplastic law and derivatives. |
| `tracer_advect.jl` | 474 | Boundary clamping/seam wrapping (closed, `:periodic_x`, `:periodic_theta`), leaf relocation, deterministic threaded RK2/RK4 tracer advection (`advect_tracers!`), and population control (`control_tracer_population!`). |
| `tracer_history.jl` | 299 | Particle-borne plastic strain weakening and co-rotated Maxwell/VEP stress history evolution (`advance_tracer_plastic_strain!`, `advance_tracer_stress!`). |
| `tracer_projection.jl` | 369 | Bounded particle-to-grid projection (`project_tracers_to_semquad`, `project_tracer_property_to_semquad`) and van Keken (1997) entrainment diagnostic. |
| `tracer_swarm.jl` | 182 | `TracerSwarm` type, constructors (`init_tracers`), copying, and length/size helpers. |
| `two_phase_ops.jl` | 404 | McKenzie (1984) / Dannberg–Heister (2016) permeability, compaction viscosity, Darcy flux operators, and boundary helpers. |
| `two_phase_solve.jl` | 262 | Lock-free 3-field two-phase Darcy–Stokes compaction solves (`solve_semquad_darcy_compaction`, `solve_semquad_two_phase_stokes`, `two_phase_fluid_velocity`). |
| `two_phase_transient.jl` | 606 | `TwoPhaseModel` transient Darcy–Stokes driver helpers: conservative solid-frame porosity transport, equilibrium volatile (`X_H2O`) transport, melt heat advection, and closed Eulerian Katz (2003) melting feedback. |
| `weakening.jl` | 392 | Strain weakening: advected chi field, BDF2 step/source/JVP with optional entropy viscosity (`weak_ev`), and `d eta/d chi` block. |

## Notes

- Include order is a type constraint: `Params`' fields name `TosiLaw`,
  `SemRefProfile` and `SemRefState`, so `tosi_law.jl`, `eos_profile.jl` and
  `refstate.jl` precede `params_types.jl`; `constitutive*.jl` and `phase.jl`
  follow because their methods annotate `Params`. `annulus_base.jl` follows the
  core geometry layer because it dispatches on the concrete geometry types.
- The card is split three ways: the type in `params_types.jl`, defaults and
  validation (including wall-BC well-posedness and the frozen throw order) in
  `params_validation.jl`, and the scalar conduction profiles in
  `params_base.jl`.
- The Maxwell update is pinned by `PHYSICS_REVISION`, `PHYSICS_REVISION_LOG`
  (`revision.jl`) and the Revision-2 behavioural golden contract in G252. A
  behaviour edit must bump `PHYSICS_REVISION`, append a dated entry to
  `PHYSICS_REVISION_LOG` and update G252 in the same commit.
- Box bodies are historical, byte-pinned arithmetic and mapped bodies are second
  kernels; energy and entropy viscosity split them cleanly into box/mapped
  files. Change both when a definition changes.
- Where to change: a new parameter in `params_types.jl` + `params_validation.jl`
  (and `driver/run_config.jl` if it changes the trajectory); viscosity/Peierls/
  composite laws in `constitutive*.jl` wired through `eta_laws.jl`; energy
  terms in `energy_kernel_*.jl` + `energy_assembly.jl`; PIC tracers in
  `tracer_*.jl`; DG/EV composition in `dg_*.jl`/`composition_ev.jl`; surface
  processes/ALE kinematics in `surface_processes.jl`/`ale_kinematics.jl`.
