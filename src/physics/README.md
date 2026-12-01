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
| `annulus_base.jl` | 240 | Geometry-dispatched base state: the annular radial log/H profile, wall references, mapped base curvature, and the `:firedrake`/`:aspect` annular initial conditions. |
| `constitutive.jl` | 464 | Viscosity bounds (`_clip_eta`) and the closed-form laws `:expT`, `:expTz`, `:arrhenius`, `:composite`, with their derivatives and the isostress inversion. |
| `energy.jl` | 134 | `solve_semquad_energy`: the BDF2/backward-Euler energy step, box and mapped. |
| `energy_assembly.jl` | 154 | `assemble_semquad_energy`: the public entry that selects the box or mapped block assembler and builds the sparse operators. |
| `energy_bc.jl` | 190 | Energy boundary terms: the Dirichlet lifting map and the prescribed wall-flux right-hand side, box and mapped. |
| `energy_kernel_box.jl` | 300 | The historical box energy leaf kernel and its block/thread assembly; the body is kept verbatim so the nine state hashes pin it. |
| `energy_kernel_mapped.jl` | 290 | The mapped energy leaf kernel and the block dispatcher; a second body, not a reroute of the box one. |
| `energy_latent_jvp.jl` | 265 | The latent-heat directional derivative (JVP) of the energy operator for the Newton path, box and mapped. |
| `energy_workspace.jl` | 135 | Energy-assembly workspace types (scratch, buffers, config) and the deterministic buffer pool. |
| `entropy_viscosity.jl` | 451 | Entropy-viscosity globals, cell statistics, the EV field and the EV Nusselt number, box and mapped. |
| `eos_profile.jl` | 207 | `SemRefProfile`: the EOS-integrated reference state (Adams–Williamson/Murnaghan) and its profile accessors. |
| `eta_laws.jl` | 319 | The quadtree viscosity closures `semquad_eta_at` and their analytic derivatives, the SPD factor and the pressure/chi derivative hooks. |
| `eta_plastic.jl` | 223 | Drucker–Prager plastic branch: yield stress, plastic strain rate and the visco-plastic viscosity, plus the yield/weak predicates. |
| `eta_weak_zone.jl` | 52 | The multiplicative weak-zone factor. |
| `latent.jl` | 77 | Per-transition latent-heat coefficients and the latent activity predicates. |
| `maxwell_band.jl` | 84 | The validity band of the linearised co-rotational update (`MAXWELL_COROTATION_BOUND`, `maxwell_corotation_band`). |
| `maxwell_force.jl` | 85 | The lagged Maxwell stress as the momentum load `div(a tau^n)`, `a = eta/(eta + G dt)`. |
| `maxwell_kernels.jl` | 94 | The scalar relaxation step and the co-rotational (Jaumann) increment of the objective Maxwell update. |
| `maxwell_reference.jl` | 86 | The analytic Maxwell solutions the gates converge to. |
| `maxwell_regime.jl` | 87 | Material versus effective viscosity regime of a viscoelastic run (measurement only). |
| `maxwell_softening.jl` | 42 | The `eta_eff` softening of a Newton viscosity factory, with its chain-rule derivatives. |
| `params_base.jl` | 17 | `Tbar`/`dTbar`: the scalar internally heated conduction base profiles. |
| `params_types.jl` | 262 | `Params`: the parameter card type and its field-level documentation. |
| `params_validation.jl` | 335 | The `Params` keyword constructor: defaults, all card validation and the wall-BC rules; throw order and messages are frozen. |
| `phase.jl` | 204 | `PhaseTransition`, the phase function and its temperature/depth derivatives, and the latent coefficient. |
| `phase_buoyancy.jl` | 76 | The phase-anomaly buoyancy load (the base state is subtracted), box and mapped. |
| `refstate.jl` | 210 | `SemRefState` and the adiabat/rho/alpha/cp accessors, the scalar base `T` and its gradient/Laplacian, plus the mapped-curvature interface. |
| `revision.jl` | 87 | `PHYSICS_REVISION` (the behaviour version checked at restart) and `PHYSICS_REVISION_LOG` (structured revision history). |
| `tosi_law.jl` | 135 | The Tosi et al. (2015) viscoplastic law and its derivatives. |
| `tracers.jl` | 782 | Lagrangian PIC thermochemical tracers (`TracerSwarm`, `init_tracers`, `advect_tracers!`, `relocate_tracers!`, `control_tracer_population!`, `project_tracers_to_leaves`, `project_tracers_to_semquad`, `semquad_entrainment`) on box and mapped/periodic geometries. |
| `weakening.jl` | 350 | Strain weakening: the advected chi field, its BDF2 step/source/JVP and the `d eta/d chi` block. |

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
