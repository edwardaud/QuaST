"""
    QuaST

2-D spectral-element (`Q_p` / `Q_{p-1}` Taylor–Hood and locally conservative
`Q_p` / `P_{-(p-1)}` `SemDGP` discontinuous-pressure) infinite-Prandtl mantle
convection solver on 2:1-balanced adaptive quadtrees, supporting Cartesian
boxes (closed and horizontally periodic `seam = :periodic_x`), mapped 2-D polar
annuli (wedges and periodic rings), 2-D axisymmetric spherical shells
(`AxisymmetricShell`), and true ALE free surfaces (`FreeSurfaceBox`, closed or
`:periodic_x`, and `FreeSurfaceAnnulus` with Kaus 2010 / Rose et al. 2017
implicit FSSA stabilization, harmonic/anisotropic weighted-Laplace mesh
smoothing, nonlinear/fluvial surface processes, and water/GIA surface loads).
Physics covers Boussinesq and compressible anelastic (TALA/ALA) equations,
composite diffusion–dislocation–Peierls creep, Drucker–Prager plasticity with
Rankine/Griffith tensile yield cutoff (`yield_tensile`), true viscoelastic-
plastic (VEP) trial-stress return mapping with exact irreversible dissipation
(`vep_dissipation`) and Eulerian Maxwell stress advection, paleowattmeter
grain-size evolution and damage, multi-lithology materials
(`MaterialSpec`/`MaterialModel`), spatially/thermally variable `k`/`H`/`G`,
phase transitions with latent heat, co-rotational Maxwell viscoelasticity, Katz
(2003) peridotite partial melting, coupled transient McKenzie (1984) /
Dannberg–Heister (2016) two-phase Darcy–Stokes compaction (`TwoPhaseModel`)
with conservative porosity and equilibrium volatile transport, 1-D
parameterized core-mantle boundary cooling (`CoreCoolingModel`), Lagrangian PIC
thermochemical tracers with particle-borne plastic strain and stress history,
high-resolution Eulerian composition (locally conservative Gauss–Legendre
DG-SEM with Zhang–Shu bound limiting and CG-SEM scalar entropy viscosity), and
2-D quadrature-point multi-lithology zero-dependency Perple_X/HeFESTo/BurnMan
`ThermoTable` EOS and seismic velocity (`Vp`/`Vs`) diagnostics. Services
include VTU/VTP/PVD/HDF5+XDMF export, TOML parameter cards with safe compiled
math expressions (`parse_math_expr`), declarative postprocessing
(`PostprocessConfig`, `semquad_depth_profile`) and the `scripts/quast.jl` CLI,
`:composite` weighted AMR indicators, reentrant `SolverContext`, deterministic
single-node multi-threading, full-orthogonality matrix-free Newton–Krylov + GMG
(with Jacobi, SGS, and overlapping/coupled Vanka smoothers plus Newton–FSSA),
discrete steady/transient Stokes–energy adjoints with Griewank–Walther Revolve
binomial checkpointing and Hilbert-space L-BFGS inversion, time-dependent
`(x, y, t)` BCs, Neumann/Robin thermal BCs, Zhong (1993) CBF dynamic
topography, 2-D Cartesian/cylindrical gravity/geoid anomalies, Tackley (2000)
plate kinematics, and bidirectional `MantleScales` SI unit conversion.

Dependencies are kept minimal: Julia standard libraries (`LinearAlgebra`,
`SparseArrays`, `Printf`, `Random`, `Base64`, `TOML`) plus `HDF5` for versioned
state checkpoints and XDMF output.
See `docs/api.md` (checked by `scripts/check_api.jl`) and `QuaST.API_TIERS` for
the stability-tiered public API surface, and `docs/architecture.md` for the
module layout.
"""
module QuaST

using LinearAlgebra
using SparseArrays
using HDF5
using Printf
using Random
using Base64
using TOML

# ---------------------------------------------------------------------------
# Include order.  `include` is textual insertion into the module body, so the
# order is constrained only by *definition-time* references: a struct field
# type, a supertype, a method/keyword signature, or a `const` initialiser that
# names a type defined in another file.  `physics/` therefore appears in two
# blocks: the parameter and material-law types that `core/semquad.jl` itself
# needs come first, and the laws that *take* a `SemQuad` come after it.
# ---------------------------------------------------------------------------

# The physics revision is a behaviour version, not a parameter: a bare constant
# with no dependencies, so it comes before every file that reads it.
include("physics/revision.jl")

# -- physics: parameter types and the material laws that define them ---------
include("physics/tosi_law.jl")
include("physics/thermo_table.jl")
include("physics/thermo_table_io.jl")
include("physics/eos_profile.jl")
include("physics/refstate.jl")
include("physics/params_types.jl")
include("physics/params_validation.jl")
include("physics/params_base.jl")
include("physics/constitutive.jl")
include("physics/constitutive_peierls.jl")
include("physics/constitutive_composite.jl")
include("physics/scales.jl")
include("physics/melting.jl")
include("physics/core_cooling.jl")
include("physics/materials_types.jl")
include("physics/materials_mix.jl")
include("physics/phase.jl")

# -- core: quadrature, reference element, quadtree, the scalar SEM space -----
# `core/semquad.jl` is split along its top-level boundaries.  The residue (type,
# constructor, leaf metrics, mass matrix) keeps the first and last slices of the
# former file; the other slices follow in their original order (parallel
# utilities, constraints, the Nitsche Poisson demo, point evaluation, transfer).
# Every slice is a contiguous, unedited part of the original file.
include("core/gll.jl")
# Remediation batch P0 part 1: the named finite/positive input guards used by
# the assembly entry points and the driver (AUDIT_VV F5/F6).  No dependency on
# another file, so it is included as early as possible.
include("core/guards.jl")
include("core/fe.jl")
include("core/quadtree.jl")
include("core/quadtree_table.jl")
include("core/quadtree_faces.jl")
include("core/quadtree_balance.jl")
include("core/quadtree_local_balance.jl")
# The geometry/mapping layer (stage 0): the global map, the leaf/face metrics,
# the logical boundary registry and the checkpoint identity.  Included after
# the tree (it names `Quadtree` in `CartesianBox(qt)`) and before the SEM space
# (whose constructors call it).  No card selects a mapped geometry in cut 1.
include("core/geometry_types.jl")
include("core/geometry_map.jl")
include("core/geometry_metrics.jl")
include("core/geometry_face_metrics.jl")
include("core/geometry_curvature.jl")
include("core/geometry_cache.jl")
include("core/geometry_measures.jl")
include("core/geometry_topology.jl")
include("core/geometry_polar_annulus.jl")
include("core/ale_spline.jl")
include("core/ale_harmonic.jl")
include("core/geometry_free_surface.jl")
include("core/geometry_free_surface_annulus.jl")
include("core/geometry_axisymmetric_shell.jl")
include("core/geometry_max_methods.jl")
include("core/wall_strip.jl")
# Stage 0.5b1: the geometry-dependent conductive base state.  It adds methods to
# `semquad_base_T`/`semquad_base_gradient`/`_mapped_base_curvature` (defined in
# `physics/refstate.jl`, which is included before the geometry layer) that
# dispatch on the concrete geometry types, so it must come after
# `core/geometry.jl`.  Nothing earlier calls it at definition time.
include("physics/annulus_base.jl")
include("core/semquad.jl")
include("core/parallel.jl")
include("core/constraints.jl")
include("core/poisson.jl")
include("core/eval.jl")
include("core/transfer.jl")
include("core/strain_rate.jl")
# Stage W3: Discontinuous pressure space `P_{-(p-1)}` (`SemDGP`). Included
# right after `core/transfer.jl` because `physics/` routines (`eta_plastic.jl`,
# `eta_laws.jl`, `weakening.jl`, `tracers.jl`) dispatch on `Union{SemQuad,SemDGP}`.
include("core/semdgp.jl")

# -- AMR leaf primitives, then the physics laws over the SEM field -----------
include("amr/leaf_ops.jl")
include("amr/budget.jl")
# The gradient-jump indicator is SEM data, but its only caller is the AMR pass
# (`amr/hooks.jl`); it depends on the quadtree and `core/semquad.jl` only.
include("amr/indicator.jl")
# A diagnostic product (the entropy-viscosity field), but the energy assembly
# annotates its `evg` argument with `SEMEVGlobals`, so it must come first.
include("physics/latent.jl")
include("physics/entropy_viscosity.jl")
include("physics/entropy_viscosity_mapped.jl")
include("physics/energy_workspace.jl")
include("physics/energy_kernel_box.jl")
include("physics/energy_kernel_mapped.jl")
include("physics/energy_assembly.jl")
include("physics/energy_latent_jvp.jl")
include("physics/ale_cg.jl")
include("physics/energy.jl")
include("physics/energy_bc.jl")
include("physics/eta_weak_zone.jl")
include("physics/eta_plastic.jl")
include("physics/eta_laws.jl")
include("physics/maxwell_kernels.jl")
include("physics/maxwell_band.jl")
include("physics/maxwell_regime.jl")
include("physics/maxwell_reference.jl")
include("physics/maxwell_force.jl")
include("physics/maxwell_softening.jl")
include("physics/maxwell_vep.jl")
include("physics/weakening.jl")
include("physics/phase_buoyancy.jl")
include("physics/tracer_swarm.jl")
include("physics/tracer_advect.jl")
include("physics/tracer_projection.jl")
include("physics/tracer_history.jl")
include("physics/dg_field.jl")
include("physics/dg_limiter.jl")
include("physics/dg_transport.jl")
include("physics/dg_ale.jl")
include("physics/dg_amr.jl")
include("physics/composition_ev.jl")
include("physics/maxwell_advect.jl")
include("physics/grain_size_kinetics.jl")
include("physics/grain_size_transport.jl")
include("physics/surface_processes.jl")
include("physics/ale_kinematics.jl")

# -- AMR policy (needs the quadtree only) ------------------------------------
# `amr/balanced.jl` is split along its top-level boundaries into the cooldown
# state, the 2:1 coarsening gate, the plan search and the cycle.  Each slice is
# a contiguous, unedited part of the former file; the include order is the
# definition order (the `AmrCooldown` type first).
include("amr/cooldown.jl")
include("amr/cap_fallback.jl")
include("amr/coarsen_gate.jl")
include("amr/coarsen_plan.jl")
include("amr/cycle.jl")

# -- stokes: state, selection, assembly, matrix-free operators, solves --------
include("stokes/state.jl")
include("stokes/selector.jl")
include("stokes/direct.jl")
include("stokes/krylov.jl")
include("stokes/assembly.jl")
include("stokes/pressure_dgp_assembly.jl")
include("stokes/kop.jl")
include("stokes/kop_eta.jl")
include("stokes/kop_kernels_box.jl")
include("stokes/kop_kernels_mapped.jl")
include("stokes/par_region.jl")
include("stokes/apply.jl")
include("stokes/kgeo_mf.jl")
include("stokes/kp_mf.jl")
include("stokes/diag.jl")
include("stokes/solve_const.jl")
include("stokes/assembly_var_workspace.jl")
include("stokes/assembly_var_box.jl")
include("stokes/assembly_var_mapped.jl")
include("stokes/assembly_var.jl")
include("stokes/boundary_loads.jl")
include("stokes/velocity_bc.jl")
include("stokes/wall_constraints.jl")
include("stokes/rotation_gauge.jl")
include("stokes/solve_var_validate.jl")
include("stokes/solve_var_linear.jl")
include("stokes/solve_var_core.jl")
include("stokes/solve_var_fallback.jl")
include("stokes/solve_var.jl")
include("stokes/anderson.jl")
include("physics/two_phase_ops.jl")
include("physics/two_phase_solve.jl")
include("physics/two_phase_transient.jl")
include("stokes/fssa.jl")
include("stokes/operator_B.jl")
include("stokes/operator_Pcm.jl")

# -- mg: hierarchy, caches, V-cycle, pressure blocks, saddle Krylov ----------
include("mg/hierarchy.jl")
include("mg/transfer.jl")
include("mg/levelcache.jl")
include("mg/vanka.jl")
include("mg/build.jl")
include("mg/vcycle.jl")
include("mg/pressure.jl")
include("mg/bfbt.jl")
include("mg/saddle.jl")
include("mg/two_phase_saddle.jl")
include("mg/s1solve_level.jl")
include("mg/s1solve_cg.jl")
include("mg/s1solve.jl")

# -- AMR hooks and the driver (the time loop and the per-step Newton path) ---
include("amr/wall_refine.jl")
include("amr/indicator_fields.jl")
include("amr/indicator_composite.jl")
include("amr/amr_pass.jl")
include("driver/run_hooks.jl")
include("driver/picard_control.jl")
include("driver/newton_tangent.jl")
include("driver/step_newton_residual.jl")
include("driver/step_newton_jvp.jl")
include("driver/step_newton.jl")
include("driver/adjoint_physics.jl")
include("driver/adjoint_jtvp.jl")
include("driver/adjoint_workspace.jl")
include("driver/adjoint_solve.jl")
include("driver/adjoint_sensitivity.jl")
include("driver/adjoint_revolve.jl")
include("driver/adjoint_inversion.jl")
include("driver/maxwell_state.jl")
include("driver/maxwell_reports.jl")
include("driver/eta_ref_report.jl")
# `run_semquad_simulation`'s run-config builder and restart guard name only
# types defined above (`Quadtree`, `Params`, `PhaseTransition`) in their
# signatures; the checkpoint functions they call are resolved at run time, like
# every other driver call, so they can be included just before the entry point.
include("driver/run_config.jl")
include("driver/restart_guard.jl")
include("driver/diagnostics_row.jl")
# Stage 1 of the `RunState` refactor: the driver-owned snapshot of the
# solver/AMR diagnostic out-parameters.  It names only the value types of the
# Refs defined in `stokes/` and `amr/` above.
include("driver/run_diagnostics.jl")
# Stage U4: reentrant per-solve `SolverContext` isolating all 59 mutable
# process-level caches, scratch pools, switches, warn flags, and diagnostic
# Refs (included right after `driver/run_diagnostics.jl` so every cached type
# and Ref already exists and `DEFAULT_CONTEXT` aliases them identically).
include("core/context.jl")
# Stage 2 of the `RunState` refactor: the AMR block of the time loop as one
# function.  It calls `semquad_amr_passes!`, `transfer_semquad`, `snapshot!`
# and the MG tree-cache drop, so it comes after `run_diagnostics.jl`.
include("driver/amr_step.jl")
include("driver/buoyancy.jl")
include("driver/step_control.jl")
include("driver/run_state.jl")
include("driver/run_barriers.jl")
include("driver/run_fs_ale.jl")
include("driver/run_materials_w5.jl")
include("driver/run_validation.jl")
include("driver/run_init.jl")
include("driver/run_flow.jl")
include("driver/run_newton_bridge.jl")
include("driver/run_post_step.jl")
include("driver/api.jl")
include("driver/run.jl")
include("driver/mass.jl")

# -- I/O and diagnostics -----------------------------------------------------
include("io/checkpoint_cooldown.jl")
include("io/checkpoint_config.jl")
include("io/checkpoint_tree.jl")
include("io/checkpoint_schema.jl")
include("io/checkpoint_save.jl")
include("io/checkpoint_load.jl")
include("io/export_vtk_core.jl")
include("io/export_vtu.jl")
include("io/export_vtp_pvd.jl")
include("io/export_xdmf.jl")
include("io/expr_eval.jl")
include("io/expr_parse.jl")
include("io/toml_schema.jl")
include("io/toml_parse_ext.jl")
include("io/toml_parse.jl")
include("io/toml_save.jl")
include("io/toml_run.jl")
include("diagnostics/nusselt.jl")
include("diagnostics/flow.jl")
include("diagnostics/work_dissipation.jl")
include("diagnostics/heat_budget.jl")
include("diagnostics/exact_residual.jl")
include("diagnostics/level_stats.jl")
include("diagnostics/flux.jl")
include("diagnostics/geodynamics_wall.jl")
include("diagnostics/dynamic_topography.jl")
include("diagnostics/gravity_geoid.jl")
include("diagnostics/plate_kinematics.jl")
include("diagnostics/seismic.jl")
include("diagnostics/postprocess.jl")

# ---------------------------------------------------------------------------
# Public API surface, organised by stability tier (see `docs/api.md` and
# `CONTRIBUTING.md` -> "Versioning and deprecation").  All 257 historical
# exports remain exported in the 0.2.x line so no caller breaks; `API_TIERS`
# and `PUBLIC_QUALIFIED_SYMBOLS` define the formal stability boundary checked
# by `scripts/check_api.jl` and gate G298.
# ---------------------------------------------------------------------------

# Tier 1 (:core) — primary user-facing driver, configuration, mesh, spaces,
# checkpoints, solvers, AMR entry points, and core diagnostics.
export run_semquad_simulation, Params, PhaseTransition, TosiLaw,
       SemRefState, SemRefProfile,
       Quadtree, refine!, coarsen!, balance!, wall_graded_tree,
       SemQuad, make_semquad, SemDGP, make_semdgp, SemStokes, make_semstokes,
       save_semquad_state, load_semquad_state, CHECKPOINT_FORMAT_VERSION,
       export_vtu, export_vtu_tracers, export_vtp_tracers, export_vtu_dg,
       geodynamic_export_fields, export_vtu_geodynamics, export_vtp_surface,
       export_pvd, export_xdmf, export_xdmf_series,
       TOML_CARD_SCHEMA_VERSION, parse_toml_card, load_toml_card,
       save_toml_card, make_card_mesh,
       AbstractMathExpr, MathExpr2, MathExpr3, parse_math_expr,
       PostprocessConfig, semquad_depth_profile, write_depth_profile_csv,
       write_history_csv, make_postprocess_callback, run_toml_card,
       SolverContext, with_solver_context, current_context,
       reset_solver_context!,
       solve_semquad_stokes_var, solve_semquad_stokes_anderson,
       solve_semquad_energy,
       amr_cycle_balanced!, AmrCooldown, semquad_amr_passes!,
       refine_wall_to_min!, semquad_enforce_leaf_budget!,
       semquad_nu_walls, semquad_nu_cbf, semquad_nu_energy, semquad_vrms,
       semquad_mean_T, semquad_surface_velocity, semquad_heat_budget,
       semquad_work_dissipation, semquad_vep_energy_partition,
       semquad_exact_residual,
       semquad_max_divergence, semquad_local_mass_conservation,
       semquad_level_stats, semquad_cbf_theta_flux,
       semquad_cbf_normal_stress, semquad_dynamic_topography,
       semquad_gravity_geoid, semquad_plate_diagnostics,
       semquad_seismic_velocities,
       semquad_base_advection_integral, semquad_theta2_divu_integral,
       semquad_eval, transfer_semquad, semquad_strain_rate_field,
       semquad_strain_rate_at,
       solve_semquad_darcy_compaction, solve_semquad_two_phase_stokes,
       TwoPhaseModel, solve_semquad_porosity_step,
       solve_semquad_volatile_step, solitary_wave_profile,
       solve_semquad_adjoint_steady, solve_semquad_adjoint_transient,
       semquad_sensitivity_gradient,
       revolve_beta, revolve_actions, solve_semquad_adjoint_revolve,
       lbfgs_minimize, invert_semquad_initial_condition,
       invert_semquad_parameters,
       SemQuadCoupledVanka, make_semquad_vanka, semquad_vanka_smooth!

# Tier 2 (:geometry_physics) — geometry abstraction, metrics/measures, base
# states, EOS, rheology, phases, plasticity, weakening, and Maxwell closures.
export AbstractGeometry, CartesianBox, AffineBox, CurvedBox, PolarAnnulus,
       AxisymmetricShell, FreeSurfaceBox, FreeSurfaceAnnulus,
       fs_top_elevation, fs_bot_elevation, fs_mean_elevation,
       advance_free_surface, ale_mesh_velocity, ale_mesh_velocity_z,
       AbstractSurfaceProcess, NonlinearHillslopeProcess, FluvialPelagicProcess,
       WaterLoadModel,
       LogicalBoundary, BoxLeafMetric, MappedLeafMetric, BoxFaceMetric,
       MappedFaceMetric, boundaries, geometry_name, geometry_identity,
       geometry_stamp, logical_map, element_map, element_inverse,
       element_jacobian, jacobian_inverse, global_logical, leaf_ref,
       locate_leaf, locate_leaf_logical, leaf_metric, quad_weight, quad_point,
       basis_grad, face_metric, face_point, face_weight, face_jacobian,
       face_normal, face_tangent, height, depth, grad_height,
       height_laplacian, gravity, gravity_magnitude, measure_weight,
       perimeter, leaf_measure, total_measure, boundary_measure,
       leaf_min_size, leaf_vertical_size, leaf_normal_size,
       minimum_leaf_size, minimum_leaf_height, nu_wall_sides, upward_velocity,
       Tbar, dTbar, semquad_Tad, semquad_dTad_dz, semquad_base_gradient,
       semquad_base_T, semquad_base_laplacian, semquad_rho, semquad_alpha,
       semquad_cp, semquad_drho_dz, semquad_P_hydro,
       ThermoTable, thermo_table_from_functions, load_perplex_table,
       load_thermo_table, thermo_eval,
       eta_at, deta_dT_at, eta_composite_at, deta_composite_at,
       peierls_active, peierls_strain_rate, peierls_eta_at,
       composite_inv_eta, composite_Tnd, CompositeIsoState,
       composite_isostress_state, semquad_eta_tosi, semquad_deta_tosi,
       semquad_eta_at, semquad_dp_deta_T, semquad_deta_dp,
       semquad_deta_dp_eps, semquad_deta_chi, semquad_visco_plastic_eta,
       phase_gamma, phase_dgamma_dT, phase_dgamma_dz, phase_d2gamma_dT2,
       phase_d2gamma_dzdT, phase_latent_coefficient, per_phase_latent,
       semquad_latent_coeff, semquad_latent_active,
       semquad_latent_coefficients, spd_factor, semquad_phase_buoyancy,
       yield_active, semquad_yield_stress, semquad_yield_cohesion,
       semquad_yield_friction, semquad_plastic_strain_rate, weak_active,
       semquad_weak_factor, weak_zone_factor, semquad_weakening_parts,
       semquad_weakening_source_g, semquad_weakening_jvp,
       solve_semquad_weakening, semquad_weak_stats,
       maxwell_stress_step, maxwell_stress_exact, maxwell_force_stress,
       maxwell_stress_corotate, maxwell_stress_corotate_exact,
       maxwell_stress_exact_corotational,
       vep_stress_invariant, vep_trial_stress, vep_return_map,
       vep_dissipation, vep_nodal_state, solve_semquad_maxwell_advect,
       grain_active, grain_growth_rate, grain_equilibrium_size,
       grain_size_react_step, grain_dislocation_work, solve_semquad_grain_size,
       semquad_spin_component,
       TracerSwarm, init_tracers, advect_tracers!, relocate_tracers!,
       control_tracer_population!, project_tracers_to_leaves,
       project_tracers_to_semquad, project_tracer_property_to_semquad,
       advance_tracer_stress!, advance_tracer_plastic_strain!,
       semquad_entrainment,
       DGField, init_dg_field, advance_dg_field!, dg_limit_bounds!,
       dg_mass, dg_entrainment, dg_to_semquad, transfer_dg_field,
       solve_semquad_composition_ev,
       MaterialSpec, MaterialModel, material_weights!, material_weights,
       material_average, material_eta, material_plastic_strain_rate,
       material_mix_eta, material_mix_k, material_mix_H, material_mix_G,
       material_mix_B, material_mix_thermo,
       MantleScales, rayleigh_number, dissipation_number, mantle_scale_summary,
       params_from_si, eta_ref_namedtuple, latent_scale_namedtuple,
       nd_to_Myr, Myr_to_nd, nd_to_cm_yr, cm_yr_to_nd,
       nd_to_K, K_to_nd, nd_to_MPa, MPa_to_nd,
       nd_to_mW_m2, mW_m2_to_nd, nd_to_km, km_to_nd,
       nd_to_Pa_s, Pa_s_to_nd, si_to_mGal, mGal_to_si,
       KatzMeltingModel, katz_solidus, katz_liquidus_lherz, katz_liquidus,
       katz_melt_fraction, katz_melt_derivatives, nondim_melt_state,
       eta_melt_factor, update_melt_depletion!,
       CoreCoolingModel, core_heat_capacity, core_radiogenic_heating,
       advance_core_temperature

# Tier 3 (:advanced) — low-level GLL/FE/quadtree primitives, assembly,
# matrix-free operators, AMR indicators, Picard/Newton helpers, and caches.
export GLLRule, gll_rule, gauss_legendre, legendre_with_derivs,
       lagrange_eval, lagrange_d2, barycentric_weights, lagrange_eval!,
       lagrange_d2!, lagrange_values, lagrange_values!, FEData, make_fedata,
       neighbors, rebalance_local!, LocalBalance, refine_where!,
       max_face_level_jump, leaf_box, total_area, face_pairs,
       face_pairs_logical, mirror_defect, mirror_close!,
       semquad_constraints, semquad_mass, assemble_semquad_velocity_mass,
       assemble_semquad_pressure_mass, assemble_semquad_energy,
       assemble_semquad_energy_latent_jvp, semquad_stokes_B,
       semquad_stokes_Pcm, compress_block_fun, mass_rho_fun, mass_drho_fun,
       theta_buoyancy_load, buoyancy_mass_matrix, semquad_ev_field,
       AbstractSemQuadKOp, SemQuadKOp, SemQuadKOpMapped, SemQuadKWork,
       semquad_kop, semquad_eta_field, semquad_eta_contrast,
       semquad_choose_linear, semquad_apply_K!, semquad_apply_Kred!,
       SemQuadKGeoData, semquad_kgeo_data, semquad_apply_Kgeo!,
       semquad_apply_Kgeo_transpose!, semquad_apply_Ktan_red!,
       semquad_adjoint_jtvp,
       semquad_gradient_jump, semquad_velocity_jump, semquad_combined_jump,
       semquad_composition_indicator, semquad_plastic_indicator,
       semquad_phase_indicator, semquad_free_surface_indicator,
       semquad_composite_indicator,
       semquad_step_newton, AndersonState, anderson_update!, anderson_reset!,
       blend_field, picard_diverging, picard_adapt_relax,
       assemble_semquad_fssa, evict_geometry_cache!,
       empty_semquad_geometry_cache!, semquad_geometry_cache_stats,
       semquad_mg_level_cache_stats, semquad_mg_level_cache_bytes,
       reset_semquad_mg_level_stats!

# Tier 4 (:diagnostics_state) — constants, singletons/caches, and process-global
# diagnostic out-parameter Refs (read-only after calls; not thread-safe across
# concurrent solves).
export PHYSICS_REVISION, MAXWELL_COROTATION_BOUND, COMP_ISO_MAXIT,
       COMP_ISO_TOL, SEMQUAD_PRESSURE_DEFAULT_ETA_TOL,
       LOCAL_BALANCE, SEMQUAD_MG_LEVEL_CACHE, SEMQUAD_MG_LEVEL_STATS,
       SEMQUAD_PRESSURE_CACHE,
       LAST_MIRROR_CLOSE, LAST_BUDGET_PASS, LAST_AMR_BALANCED,
       LAST_SEMSTOKES_RESIDUAL, LAST_SEMSTOKES_SCHUR_ITERS,
       LAST_SEMSTOKES_VEL_CG_ITERS, LAST_SEMSTOKES_REGULARIZED,
       LAST_SEMSTOKES_PRESSURE_GAUGE, LAST_SEMSTOKES_ROTATION_GAUGE,
       LAST_SEMSTOKES_ROTATION_SHIFT, LAST_SEMSTOKES_RESID_SPLIT,
       LAST_SEMSTOKES_SHIFT, LAST_SEMSTOKES_REFINE_ITERS,
       LAST_SEMSTOKES_LADDER, LAST_SEMSTOKES_LADDER_PHASE,
       LAST_SEMSTOKES_SCALED, SEMSTOKES_K_ASSEMBLIES,
       LAST_SEMSTOKES_LAGGED_ITERS, SEMSTOKES_LAGGED_REFACTORS,
       SEMSTOKES_PRESSURE_BUILDS, SEMSTOKES_PRESSURE_REUSES,
       LAST_SEMSTOKES_PRESSURE_REUSED, LAST_SEMSTOKES_PRESSURE_JUMP,
       LAST_SEMSTOKES_PRESSURE_MODE, LAST_SEMSTOKES_MG_PROFILE,
       LAST_SEMSTOKES_AUTO_CHOICE, LAST_AUTO_FALLBACK,
       SEMQUAD_STEP_PROFILE, SEMQUAD_PIC_DIAG

# Tier 5 (:legacy_deprecated) — legacy verification helpers and symbols
# deprecated in 0.2.x (kept exported for backwards compatibility across 0.2.x).
export eta_of_T, semstokes_eval, semquad_plastic_strain_rate_field,
       LAST_SEMSTOKES_LAGGED_REFACTOR,
       solve_semquad_stokes, assemble_semquad_poisson, solve_semquad_poisson

"""
    API_TIERS

Named tuple partitioning every exported symbol of `QuaST` into five stability
tiers (`:core`, `:geometry_physics`, `:advanced`, `:diagnostics_state`,
`:legacy_deprecated`).  Every exported symbol appears in exactly one tier;
enforced by `scripts/check_api.jl` and gate `G298`.  See `docs/api.md` for
the full reference and `CONTRIBUTING.md` for the deprecation policy.
"""
const API_TIERS = (
    core = (
        :run_semquad_simulation, :Params, :PhaseTransition, :TosiLaw,
        :SemRefState, :SemRefProfile,
        :Quadtree, :refine!, :coarsen!, :balance!, :wall_graded_tree,
        :SemQuad, :make_semquad, :SemDGP, :make_semdgp, :SemStokes, :make_semstokes,
        :save_semquad_state, :load_semquad_state, :CHECKPOINT_FORMAT_VERSION,
        :export_vtu, :export_vtu_tracers, :export_vtp_tracers, :export_vtu_dg,
        :geodynamic_export_fields, :export_vtu_geodynamics, :export_vtp_surface,
        :export_pvd, :export_xdmf, :export_xdmf_series,
        :TOML_CARD_SCHEMA_VERSION, :parse_toml_card, :load_toml_card,
        :save_toml_card, :make_card_mesh,
        :AbstractMathExpr, :MathExpr2, :MathExpr3, :parse_math_expr,
        :PostprocessConfig, :semquad_depth_profile, :write_depth_profile_csv,
        :write_history_csv, :make_postprocess_callback, :run_toml_card,
        :SolverContext, :with_solver_context, :current_context,
        :reset_solver_context!,
        :solve_semquad_stokes_var, :solve_semquad_stokes_anderson,
        :solve_semquad_energy,
        :amr_cycle_balanced!, :AmrCooldown, :semquad_amr_passes!,
        :refine_wall_to_min!, :semquad_enforce_leaf_budget!,
        :semquad_nu_walls, :semquad_nu_cbf, :semquad_nu_energy, :semquad_vrms,
        :semquad_mean_T, :semquad_surface_velocity, :semquad_heat_budget,
        :semquad_work_dissipation, :semquad_vep_energy_partition,
        :semquad_exact_residual,
        :semquad_max_divergence, :semquad_local_mass_conservation,
        :semquad_level_stats, :semquad_cbf_theta_flux,
        :semquad_cbf_normal_stress, :semquad_dynamic_topography,
        :semquad_gravity_geoid, :semquad_plate_diagnostics,
        :semquad_seismic_velocities,
        :semquad_base_advection_integral, :semquad_theta2_divu_integral,
        :semquad_eval, :transfer_semquad, :semquad_strain_rate_field,
        :semquad_strain_rate_at,
        :solve_semquad_darcy_compaction, :solve_semquad_two_phase_stokes,
        :TwoPhaseModel, :solve_semquad_porosity_step,
        :solve_semquad_volatile_step, :solitary_wave_profile,
        :solve_semquad_adjoint_steady, :solve_semquad_adjoint_transient,
        :semquad_sensitivity_gradient,
        :revolve_beta, :revolve_actions, :solve_semquad_adjoint_revolve,
        :lbfgs_minimize, :invert_semquad_initial_condition,
        :invert_semquad_parameters,
        :SemQuadCoupledVanka, :make_semquad_vanka, :semquad_vanka_smooth!,
    ),
    geometry_physics = (
        :AbstractGeometry, :CartesianBox, :AffineBox, :CurvedBox,
        :PolarAnnulus, :AxisymmetricShell, :FreeSurfaceBox, :FreeSurfaceAnnulus,
        :fs_top_elevation, :fs_bot_elevation, :fs_mean_elevation,
        :advance_free_surface, :ale_mesh_velocity, :ale_mesh_velocity_z,
        :AbstractSurfaceProcess, :NonlinearHillslopeProcess, :FluvialPelagicProcess,
        :WaterLoadModel,
        :LogicalBoundary, :BoxLeafMetric, :MappedLeafMetric,
        :BoxFaceMetric, :MappedFaceMetric, :boundaries, :geometry_name,
        :geometry_identity, :geometry_stamp, :logical_map, :element_map,
        :element_inverse, :element_jacobian, :jacobian_inverse,
        :global_logical, :leaf_ref, :locate_leaf, :locate_leaf_logical,
        :leaf_metric, :quad_weight, :quad_point, :basis_grad, :face_metric,
        :face_point, :face_weight, :face_jacobian, :face_normal,
        :face_tangent, :height, :depth, :grad_height, :height_laplacian,
        :gravity, :gravity_magnitude, :measure_weight, :perimeter,
        :leaf_measure, :total_measure, :boundary_measure, :leaf_min_size,
        :leaf_vertical_size, :leaf_normal_size, :minimum_leaf_size,
        :minimum_leaf_height, :nu_wall_sides, :upward_velocity,
        :Tbar, :dTbar, :semquad_Tad, :semquad_dTad_dz, :semquad_base_gradient,
        :semquad_base_T, :semquad_base_laplacian, :semquad_rho,
        :semquad_alpha, :semquad_cp, :semquad_drho_dz, :semquad_P_hydro,
        :ThermoTable, :thermo_table_from_functions, :load_perplex_table,
        :load_thermo_table, :thermo_eval,
        :eta_at, :deta_dT_at, :eta_composite_at, :deta_composite_at,
        :peierls_active, :peierls_strain_rate, :peierls_eta_at,
        :composite_inv_eta, :composite_Tnd, :CompositeIsoState,
        :composite_isostress_state, :semquad_eta_tosi, :semquad_deta_tosi,
        :semquad_eta_at, :semquad_dp_deta_T, :semquad_deta_dp,
        :semquad_deta_dp_eps, :semquad_deta_chi, :semquad_visco_plastic_eta,
        :phase_gamma, :phase_dgamma_dT, :phase_dgamma_dz, :phase_d2gamma_dT2,
        :phase_d2gamma_dzdT, :phase_latent_coefficient, :per_phase_latent,
        :semquad_latent_coeff, :semquad_latent_active,
        :semquad_latent_coefficients, :spd_factor, :semquad_phase_buoyancy,
        :yield_active, :semquad_yield_stress, :semquad_yield_cohesion,
        :semquad_yield_friction, :semquad_plastic_strain_rate, :weak_active,
        :semquad_weak_factor, :weak_zone_factor, :semquad_weakening_parts,
        :semquad_weakening_source_g, :semquad_weakening_jvp,
        :solve_semquad_weakening, :semquad_weak_stats,
        :maxwell_stress_step, :maxwell_stress_exact, :maxwell_force_stress,
        :maxwell_stress_corotate, :maxwell_stress_corotate_exact,
        :maxwell_stress_exact_corotational,
        :vep_stress_invariant, :vep_trial_stress, :vep_return_map,
        :vep_dissipation, :vep_nodal_state, :solve_semquad_maxwell_advect,
        :grain_active, :grain_growth_rate, :grain_equilibrium_size,
        :grain_size_react_step, :grain_dislocation_work, :solve_semquad_grain_size,
        :semquad_spin_component,
        :TracerSwarm, :init_tracers, :advect_tracers!, :relocate_tracers!,
        :control_tracer_population!, :project_tracers_to_leaves,
        :project_tracers_to_semquad, :project_tracer_property_to_semquad,
        :advance_tracer_stress!, :advance_tracer_plastic_strain!,
        :semquad_entrainment,
        :DGField, :init_dg_field, :advance_dg_field!, :dg_limit_bounds!,
        :dg_mass, :dg_entrainment, :dg_to_semquad, :transfer_dg_field,
        :solve_semquad_composition_ev,
        :MaterialSpec, :MaterialModel, :material_weights!, :material_weights,
        :material_average, :material_eta, :material_plastic_strain_rate,
        :material_mix_eta, :material_mix_k, :material_mix_H, :material_mix_G,
        :material_mix_B, :material_mix_thermo,
        :MantleScales, :rayleigh_number, :dissipation_number,
        :mantle_scale_summary, :params_from_si, :eta_ref_namedtuple,
        :latent_scale_namedtuple, :nd_to_Myr, :Myr_to_nd, :nd_to_cm_yr,
        :cm_yr_to_nd, :nd_to_K, :K_to_nd, :nd_to_MPa, :MPa_to_nd,
        :nd_to_mW_m2, :mW_m2_to_nd, :nd_to_km, :km_to_nd, :nd_to_Pa_s,
        :Pa_s_to_nd, :si_to_mGal, :mGal_to_si,
        :KatzMeltingModel, :katz_solidus, :katz_liquidus_lherz, :katz_liquidus,
        :katz_melt_fraction, :katz_melt_derivatives, :nondim_melt_state,
        :eta_melt_factor, :update_melt_depletion!,
        :CoreCoolingModel, :core_heat_capacity, :core_radiogenic_heating,
        :advance_core_temperature,
    ),
    advanced = (
        :GLLRule, :gll_rule, :gauss_legendre, :legendre_with_derivs,
        :lagrange_eval, :lagrange_d2, :barycentric_weights, :lagrange_eval!,
        :lagrange_d2!, :lagrange_values, :lagrange_values!, :FEData,
        :make_fedata, :neighbors, :rebalance_local!, :LocalBalance,
        :refine_where!, :max_face_level_jump, :leaf_box, :total_area,
        :face_pairs, :face_pairs_logical, :mirror_defect, :mirror_close!,
        :semquad_constraints, :semquad_mass, :assemble_semquad_velocity_mass,
        :assemble_semquad_pressure_mass, :assemble_semquad_energy,
        :assemble_semquad_energy_latent_jvp, :semquad_stokes_B,
        :semquad_stokes_Pcm, :compress_block_fun, :mass_rho_fun,
        :mass_drho_fun, :theta_buoyancy_load, :buoyancy_mass_matrix,
        :semquad_ev_field, :AbstractSemQuadKOp, :SemQuadKOp,
        :SemQuadKOpMapped, :SemQuadKWork, :semquad_kop, :semquad_eta_field,
        :semquad_eta_contrast, :semquad_choose_linear, :semquad_apply_K!,
        :semquad_apply_Kred!, :SemQuadKGeoData, :semquad_kgeo_data,
        :semquad_apply_Kgeo!, :semquad_apply_Kgeo_transpose!,
        :semquad_apply_Ktan_red!, :semquad_adjoint_jtvp,
        :semquad_gradient_jump, :semquad_velocity_jump,
        :semquad_combined_jump, :semquad_composition_indicator,
        :semquad_plastic_indicator, :semquad_phase_indicator,
        :semquad_free_surface_indicator, :semquad_composite_indicator, :semquad_step_newton,
        :AndersonState, :anderson_update!, :anderson_reset!, :blend_field,
        :picard_diverging, :picard_adapt_relax,
        :assemble_semquad_fssa, :evict_geometry_cache!,
        :empty_semquad_geometry_cache!, :semquad_geometry_cache_stats,
        :semquad_mg_level_cache_stats, :semquad_mg_level_cache_bytes,
        :reset_semquad_mg_level_stats!,
    ),
    diagnostics_state = (
        :PHYSICS_REVISION, :MAXWELL_COROTATION_BOUND, :COMP_ISO_MAXIT,
        :COMP_ISO_TOL, :SEMQUAD_PRESSURE_DEFAULT_ETA_TOL,
        :LOCAL_BALANCE, :SEMQUAD_MG_LEVEL_CACHE, :SEMQUAD_MG_LEVEL_STATS,
        :SEMQUAD_PRESSURE_CACHE,
        :LAST_MIRROR_CLOSE, :LAST_BUDGET_PASS, :LAST_AMR_BALANCED,
        :LAST_SEMSTOKES_RESIDUAL, :LAST_SEMSTOKES_SCHUR_ITERS,
        :LAST_SEMSTOKES_VEL_CG_ITERS, :LAST_SEMSTOKES_REGULARIZED,
        :LAST_SEMSTOKES_PRESSURE_GAUGE, :LAST_SEMSTOKES_ROTATION_GAUGE,
        :LAST_SEMSTOKES_ROTATION_SHIFT, :LAST_SEMSTOKES_RESID_SPLIT,
        :LAST_SEMSTOKES_SHIFT, :LAST_SEMSTOKES_REFINE_ITERS,
        :LAST_SEMSTOKES_LADDER, :LAST_SEMSTOKES_LADDER_PHASE,
        :LAST_SEMSTOKES_SCALED, :SEMSTOKES_K_ASSEMBLIES,
        :LAST_SEMSTOKES_LAGGED_ITERS, :SEMSTOKES_LAGGED_REFACTORS,
        :SEMSTOKES_PRESSURE_BUILDS, :SEMSTOKES_PRESSURE_REUSES,
        :LAST_SEMSTOKES_PRESSURE_REUSED, :LAST_SEMSTOKES_PRESSURE_JUMP,
        :LAST_SEMSTOKES_PRESSURE_MODE, :LAST_SEMSTOKES_MG_PROFILE,
        :LAST_SEMSTOKES_AUTO_CHOICE, :LAST_AUTO_FALLBACK,
        :SEMQUAD_STEP_PROFILE, :SEMQUAD_PIC_DIAG,
    ),
    legacy_deprecated = (
        :eta_of_T, :semstokes_eval, :semquad_plastic_strain_rate_field,
        :LAST_SEMSTOKES_LAGGED_REFACTOR,
        :solve_semquad_stokes, :assemble_semquad_poisson,
        :solve_semquad_poisson,
    ),
)

"""
    PUBLIC_QUALIFIED_SYMBOLS

Tuple of non-exported `QuaST` bindings that are part of the documented public
qualified API (`QuaST.<name>`).  On Julia 1.11+, these bindings are declared
`public` via `Expr(:public, ...)` (keeping full parse compatibility with
Julia 1.10, without adding external dependencies).
"""
const PUBLIC_QUALIFIED_SYMBOLS = (
    :API_TIERS,
    :PUBLIC_QUALIFIED_SYMBOLS,
    :CHECKPOINT_RESERVED_ATTRS,
    :PHYSICS_REVISION_LOG,
    :LAST_AMR_STATS,
    :check_seam_compat,
    :quad_measure,
)

@static if VERSION >= v"1.11.0-DEV.469"
    eval(Expr(:public, PUBLIC_QUALIFIED_SYMBOLS...))
end

end # module