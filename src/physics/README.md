# physics

The material and energy physics: the parameter card, the reference state and EOS,
the viscosity and plastic laws with their derivatives, strain weakening, phase
transitions and latent heat, the Maxwell viscoelastic update, and the energy
operators that assemble and step the BDF2 temperature equation. Stokes assembly
is in `stokes/`, the time loop in `driver/` and the mesh policy in `amr/`; none
of those belongs here.

## Files

| File | Lines | Responsibility |
|---|---:|---|
| `annulus_base.jl` | 316 | Geometry-dispatched base state: radial log/H and spherical-shell profiles, wall references, mapped base curvature, and annular initial conditions. |
| `composition_eulerian.jl` | 1416 | Locally conservative `Q_p` Gauss–Legendre DG-SEM (`DGField`, `advance_dg_field!`, Zhang–Shu limiter, AMR transfer) and continuous CG-SEM scalar Entropy Viscosity (`solve_semquad_composition_ev`). |
| `constitutive.jl` | 750 | Viscosity bounds (`_clip_eta`) and closed-form laws `:expT`, `:expTz`, `:arrhenius`, `:composite` (diffusion–dislocation–Peierls creep, grain-size sensitivity), with analytic derivatives and isostress inversion. |
| `core_cooling.jl` | 204 | 1-D parameterized core-mantle boundary cooling (`CoreCoolingModel`, inner-core freezing latent heat, radiogenic core heating, `advance_core_temperature`). |
| `energy.jl` | 176 | `solve_semquad_energy`: the BDF2/backward-Euler energy step, box and mapped. |
| `energy_assembly.jl` | 179 | `assemble_semquad_energy`: the public entry that selects the box or mapped block assembler and builds the sparse operators. |
| `energy_bc.jl` | 374 | Energy boundary terms: Dirichlet lifting, Neumann/Robin heat-flux walls, and prescribed wall-flux right-hand side, box and mapped. |
| `energy_kernel_box.jl` | 352 | The historical box energy leaf kernel and its block/thread assembly; the body is kept verbatim so the nine state hashes pin it. |
| `energy_kernel_mapped.jl` | 406 | The mapped energy leaf kernel (including axisymmetric, ALE mesh velocity, and variable `k`/`H` support) and the block dispatcher. |
| `energy_latent_jvp.jl` | 265 | The latent-heat directional derivative (JVP) of the energy operator for the Newton path, box and mapped. |
| `energy_workspace.jl` | 191 | Energy-assembly workspace types (scratch, buffers, config) and the deterministic buffer pool. |
| `entropy_viscosity.jl` | 453 | Entropy-viscosity globals, cell statistics, the EV field and the EV Nusselt number, box and mapped. |
| `eos_profile.jl` | 342 | `SemRefProfile`: EOS-integrated reference state (Adams–Williamson, Murnaghan, and `ThermoTable`) and its profile accessors. |
| `eta_laws.jl` | 338 | The quadtree viscosity closures `semquad_eta_at` and their analytic derivatives, the SPD factor and the pressure/chi derivative hooks. |
| `eta_plastic.jl` | 227 | Drucker–Prager plastic branch: yield stress, plastic strain rate and the visco-plastic viscosity, plus the yield/weak predicates. |
| `eta_weak_zone.jl` | 52 | The multiplicative weak-zone factor. |
| `grain_size.jl` | 465 | Austin–Evans (2007) / Bercovici–Ricard (2012) paleowattmeter grain-size evolution and damage (`grain_damage_rate`, `solve_semquad_grain_size`, BDF2/CN/BE advection-growth-reduction). |
| `latent.jl` | 77 | Per-transition latent-heat coefficients and the latent activity predicates. |
| `materials.jl` | 748 | Multi-lithology `MaterialSpec` / `MaterialModel` mixing (viscosity, `k`, `H`, `G`, yield, and 2-D quadrature-point `ThermoTable` thermodynamics). |
| `maxwell_band.jl` | 84 | The validity band of the linearised co-rotational update (`MAXWELL_COROTATION_BOUND`, `maxwell_corotation_band`). |
| `maxwell_force.jl` | 154 | The lagged Maxwell stress as the momentum load `div(a tau^n)`, `a = eta/(eta + G dt)`. |
| `maxwell_kernels.jl` | 129 | Scalar relaxation step and linear / exact 2×2 matrix-exponential Jaumann co-rotational updates (`maxwell_stress_corotate_exact`). |
| `maxwell_reference.jl` | 86 | The analytic Maxwell solutions the gates converge to. |
| `maxwell_regime.jl` | 126 | Material versus effective viscosity regime of a viscoelastic run (measurement only). |
| `maxwell_softening.jl` | 71 | The `eta_eff` softening of a Newton viscosity factory, with its chain-rule derivatives. |
| `maxwell_vep.jl` | 297 | True viscoelastic-plastic (VEP) trial-stress return mapping (`vep_trial_stress`, `vep_return_mapping_point`, `vep_consistent_tangent_eta`). |
| `melting.jl` | 396 | Katz et al. (2003) anhydrous/hydrous peridotite partial melting (`KatzMeltingModel`, solidus/liquidus, `katz_melt_fraction`, `nondim_melt_state`, `eta_melt_factor`, `update_melt_depletion!`). |
| `params_base.jl` | 17 | `Tbar`/`dTbar`: the scalar internally heated conduction base profiles. |
| `params_types.jl` | 344 | `Params`: the parameter card type and its field-level documentation. |
| `params_validation.jl` | 450 | The `Params` keyword constructor: defaults, all card validation and the wall-BC rules; throw order and messages are frozen. |
| `phase.jl` | 204 | `PhaseTransition`, the phase function and its temperature/depth derivatives, and the latent coefficient. |
| `phase_buoyancy.jl` | 76 | The phase-anomaly buoyancy load (the base state is subtracted), box and mapped. |
| `refstate.jl` | 245 | `SemRefState` and the adiabat/rho/alpha/cp/`semquad_P_hydro` accessors, the scalar base `T` and its gradient/Laplacian, plus the mapped-curvature interface. |
| `revision.jl` | 87 | `PHYSICS_REVISION` (the behaviour version checked at restart) and `PHYSICS_REVISION_LOG` (structured revision history). |
| `scales.jl` | 328 | Bidirectional `MantleScales` SI / geodynamic unit converter (`params_from_si`, `rayleigh_number`, `dissipation_number`, `mantle_scale_summary`). |
| `thermo_table.jl` | 717 | Zero-dependency 2-D `(T, P)` `ThermoTable` loaders (Perple_X `.tab`, BurnMan CSV, HeFESTo ASCII) and allocation-free bilinear/bicubic `thermo_eval`. |
| `tosi_law.jl` | 135 | The Tosi et al. (2015) viscoplastic law and its derivatives. |
| `tracers.jl` | 1318 | Deterministic multi-threaded Lagrangian PIC thermochemical tracers (`TracerSwarm`, RK2/RK4 advection, population control, particle-borne plastic strain & co-rotated stress history, projection, entrainment). |
| `two_phase.jl` | 634 | Lock-free McKenzie (1984) / Dannberg–Heister (2016) 3-field two-phase Darcy–Stokes compaction (`solve_semquad_darcy_compaction`, `solve_semquad_two_phase_stokes`, `two_phase_fluid_velocity`). |
| `weakening.jl` | 367 | Strain weakening: the advected chi field, its BDF2 step/source/JVP and the `d eta/d chi` block. |

## Notes

- Include order is a type constraint: `Params`' fields name `TosiLaw`,
  `SemRefProfile` and `SemRefState`, so `tosi_law.jl`, `eos_profile.jl` and
  `refstate.jl` precede `params_types.jl`; `constitutive.jl` and `phase.jl`
  follow because their methods annotate `Params`. `annulus_base.jl` follows the
  core geometry layer because it dispatches on the concrete geometry types.
- The card is split three ways: the type in `params_types.jl`, defaults and
  validation (including wall-BC well-posedness and the frozen throw order) in
  `params_validation.jl`, and the scalar conduction profiles in
  `params_base.jl`.
- The Maxwell update is pinned by `PHYSICS_REVISION`, `PHYSICS_REVISION_LOG`
  (`revision.jl`) and the Revision-2 behavioural golden contract in G252
  (deviatoric `tr/3` projection, Jaumann co-rotation, lagged elastic force and
  Newton viscosity softening). A behaviour edit must bump `PHYSICS_REVISION`,
  append a dated entry to `PHYSICS_REVISION_LOG` and update G252 in the same
  commit.
- Box bodies are historical, byte-pinned arithmetic and mapped bodies are second
  kernels; the energy path splits them into `energy_kernel_box.jl`/
  `energy_kernel_mapped.jl`, and the laws carry the same twins. Change both when
  a definition changes.
- The base state is a function of the geometry: energy, viscosity and diagnostics
  ask `semquad_base_T(pr, g, x, y)`/`semquad_base_gradient(pr, g, x, y)`
  (dispatched in `annulus_base.jl`), not the scalar `semquad_base_T(pr, z)`.
- Where to change: a new parameter in `params_types.jl` + `params_validation.jl`
  (and the driver's `run_config` if it changes the trajectory); a viscosity law
  in `constitutive.jl` or its own law file, wired through `eta_laws.jl`; an
  energy term in the two energy kernels + `energy_assembly.jl`; phase physics in
  `phase.jl`/`phase_buoyancy.jl`/`latent.jl`.
