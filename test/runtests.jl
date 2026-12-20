# The whole gate suite: include every t_g*.jl file in order inside one @testset.
using Test
using QuaST

@testset "QuaST gates" begin
    include("t_g0.jl")
    include("t_g18_quadtree.jl")
    include("t_g24_semquad.jl")
    include("t_g27_semstokes.jl")
    include("t_g28_semstokes_conv.jl")
    include("t_g31_semquad_transfer.jl")
    include("t_g32_semquad_amr.jl")
    include("t_g33_semstokes_var.jl")
    include("t_g35_sparse.jl")
    include("t_g36_semquad_time.jl")
    include("t_g37_semstokes_free.jl")
    include("t_g38_semquad_diag.jl")
    include("t_g39_semquad_convection.jl")
    include("t_g40_semquad_cfl.jl")
    include("t_g41_level_stats.jl")
    include("t_g42_wall_graded.jl")
    include("t_g43_wall_build.jl")
    include("t_g44_semstokes_schur.jl")
    include("t_g45_initial_cfl.jl")
    include("t_g46_amr_consistency.jl")
    include("t_g48_adaptive_static.jl")
    include("t_g49_amr_cfl_growth.jl")
    include("t_g50_semstokes_schur_wall.jl")
    include("t_g52_semquad_divergence.jl")
    include("t_g53_expTz_amr.jl")
    include("t_g55_amr_passes.jl")
    include("t_g56_h5_picard.jl")
    include("t_g59_amr_budget.jl")
    include("t_g60_h5_adaptive_static.jl")
    include("t_g63_hotspot_efficiency.jl")
    include("t_g68_initial_refine.jl")
    include("t_g69_stokes_tol.jl")
    include("t_g71_clean_levels.jl")
    include("t_g73_wall_min_level.jl")
    include("t_g74_error_fraction_clean.jl")
    include("t_g76_cfl_guard.jl")
    include("t_g77_same_state_onestep.jl")
    include("t_g79_symmetry.jl")
    include("t_g80_l2_transfer.jl")
    include("t_g82_returned_velocity.jl")
    include("t_g83_rho_heating.jl")
    include("t_g84_rho_cp.jl")
    include("t_g85_sem_ev.jl")
    include("t_g90_hard_cap.jl")
    include("t_g92_stokes_system.jl")
    include("t_g96_velocity_mass.jl")
    include("t_g97_assemble_only.jl")
    include("t_g112_checkpoint.jl")
    include("t_g113_driver_bc.jl")
    include("t_g114_diagnostics.jl")
    include("t_g115_arrhenius.jl")
    include("t_g116_strain_rate.jl")
    include("t_g117_yielding.jl")
    include("t_g118_picard.jl")
    include("t_g119_tosi_law.jl")
    include("t_g120_tosi_driver.jl")
    include("t_g121_surface.jl")
    include("t_g122_work_dissipation.jl")
    include("t_g123_u_relax.jl")
    include("t_g124_tosi_linear.jl")
    include("t_g125_heating.jl")
    include("t_g126_refstate.jl")
    include("t_g127_tala.jl")
    include("t_g128_budget.jl")
    include("t_g129_Bquad.jl")
    include("t_g130_tala_mass.jl")
    include("t_g131_rho_cp.jl")
    include("t_g132_compress_block.jl")
    include("t_g133_compress_wired.jl")
    include("t_g134_adiabatic_rho.jl")
    include("t_g136_box_aspect.jl")
    include("t_g137_cbf.jl")
    include("t_g138_flux_bc.jl")
    include("t_g139_phase.jl")
    include("t_g140_latent.jl")
    include("t_g141_picard_adapt.jl")
    include("t_g142_picard_stiff.jl")
    include("t_g147_wall_refine.jl")
    include("t_g148_checkpoint.jl")
    include("t_g149_ev_cbf.jl")
    include("t_g150_regression_snapshot.jl")
    include("t_g151_p_convergence.jl")
    include("t_g152_semquad_mg.jl")
    include("t_g153_nonuniform_mg.jl")
    include("t_g154_mms.jl")
    include("t_g156_tosi_geo.jl")
    include("t_g159_mg_bfbt_2b.jl")
    include("t_g162_dp_deta_p.jl")
    include("t_g163_dp_kp.jl")
    include("t_g164_direct_regularized.jl")
    include("t_g165_tosi_linear_tangent.jl")
    include("t_g167_tosi_maxpic_guard.jl")
    include("t_g170_plastic_damper.jl")
    include("t_g173_leaf_budget.jl")
    include("t_g174_lagged.jl")
    include("t_g175_matrixfree.jl")
    include("t_g176_mg_matrixfree.jl")
    include("t_g177_mf_cg.jl")
    include("t_g178_mf_amr.jl")
    include("t_g179_pressure_cache.jl")
    include("t_g180_blocked_kernel.jl")
    include("t_g181_assembly_threads.jl")
    include("t_g192_composite_rheology.jl")
    include("t_g193_step_globalization.jl")
    include("t_g195_depth_dp.jl")
    include("t_g196_strain_weakening.jl")
    include("t_g200_constitutive_card.jl")
    include("t_g201_isostress.jl")
    include("t_g182_pressure_precond.jl")
    include("t_g183_mg_coarsening.jl")
    include("t_g184_mg_smoothing_plumbing.jl")
    include("t_g185_energy_kernel.jl")
    include("t_g186_balance_worklist.jl")
    include("t_g187_loop_guard.jl")
    include("t_g188_kernel_specialisation.jl")
    include("t_g189_pressure_threshold.jl")
    include("t_g190_mg_threads.jl")
    include("t_g191_auto_path.jl")
    include("t_g194_latent_heat.jl")
    include("t_g197_tala_consistency.jl")
    include("t_g198_eos_refstate.jl")
    include("t_g199_latent_order.jl")
    include("t_g202_newton_kernel_bitwise.jl")
    include("t_g203_loop_guards.jl")
    include("t_g204_mirror_cellsx.jl")
    include("t_g205_auto_fallback.jl")
    include("t_g206_latent_sign.jl")
    include("t_g207_direct_shift_ladder.jl")
    include("t_g209_pressure_gauge.jl")
    include("t_g210_amr_balanced.jl")
    include("t_g211_coarsen_allowed.jl")
    include("t_g212_tiny_fallback.jl")
    include("t_g213_cooldown_checkpoint.jl")
    include("t_g214_pressure_equilibration.jl")
    include("t_g215_amr_hotpath.jl")
    include("t_g216_flat_faces.jl")
    include("t_g217_assembly_alloc.jl")
    include("t_g218_mf_diag_constrained.jl")
    include("t_g219_mg_defaults.jl")
    include("t_g220_mg_reduced_assembly.jl")
    include("t_g221_mg_level_cache.jl")
    include("t_g223_mg_region_vcycle.jl")
    include("t_g224_mg_region_phases.jl")
    include("t_g227_s1_inner.jl")
    include("t_g222_mg_kernel_variants.jl")
    include("t_g225_mg_eta_lanes.jl")
    include("t_g226_bfbt_leafdiag.jl")
    include("t_g228_card_mg_tol.jl")
    include("t_g229_default_balanced.jl")
    include("t_g230_default_auto.jl")
    include("t_g231_heating_decay.jl")
    include("t_g232_weak_zone.jl")
    include("t_g233_side_temperature.jl")
    include("t_g234_velocity_indicator.jl")
    include("t_g235_wall_bc.jl")
    include("t_g236_wall_constraints.jl")
    include("t_g238_prescribed_wall.jl")
    include("t_g239_calibration.jl")
    include("t_g240_mixed_amr.jl")
    include("t_g241_card_wall_bc.jl")
    include("t_g242_viscoelastic.jl")
    include("t_g243_per_wall_values.jl")
    include("t_g244_maxwell_step.jl")
    include("t_g245_config_guard.jl")
    include("t_g246_stress_state.jl")
    include("t_g247_elastic_coupling.jl")
    include("t_g248_density_hook.jl")
    include("t_g249_stress_projection.jl")
    include("t_g250_corotation.jl")
    include("t_g251_variable_dt.jl")
    include("t_g252_physics_revision.jl")
    include("t_g253_newton_eta_multiplier.jl")
    include("t_g254_corotation_guard.jl")
    include("t_g255_regime_report.jl")
    include("t_g256_physical_contrast.jl")
    include("t_g257_eta_ref.jl")
    include("t_g258_per_wall_normal_velocity.jl")
    include("t_g259_traction_couette.jl")
    include("t_g260_traction_paths.jl")
    include("t_g261_normal_traction.jl")
    include("t_g262_open_wall_wellposed.jl")
    include("t_g263_open_validation.jl")
    include("t_g264_channel_flow.jl")
    include("t_g265_regional_channel.jl")
    include("t_g266_geometry_identity.jl")
    include("t_g267_affine_stokes.jl")
    include("t_g268_mapped_consistency.jl")
    include("t_g269_curved_energy.jl")
    include("t_g270_mapped_diagnostics.jl")
    include("t_g271_mapped_mg.jl")
    include("t_g272_mapped_amr.jl")
    include("t_g273_annulus_geometry.jl")
    include("t_g274_annulus_conduction.jl")
    include("t_g275_annulus_walls.jl")
    include("t_g276_annulus_ring.jl")
    include("t_g277_annulus_benchmark.jl")
    include("t_g278_indicator_oracle.jl")
    include("t_g279_mapped_fixes.jl")
    include("t_g280_realistic_amr_trajectory.jl")
    # remediation batch P0 part 1 (2026-11-25): code guards and test holes
    include("t_g281_restart_guard_geometry.jl")
    include("t_g282_assembly_input_guards.jl")
    include("t_g283_viscosity_positive.jl")
    include("t_g284_space_order_guard.jl")
    include("t_g285_time_step_validation.jl")
    include("t_g286_ev_known_answer.jl")
    include("t_g287_hanging_rigid_wall.jl")
    include("t_g288_constraint_tolerance.jl")
    # remediation batch P3 (2026-11-26): portable pins, MG convergence criterion
    include("t_g289_mg_convergence.jl")
    # annulus continuation batch (2026-11-26): bitwise ring restart and the
    # physics-aware continuation protocol (G290/G291)
    include("t_g290_annulus_restart.jl")
    include("t_g291_restart_physics.jl")
    # ASPECT -> QuaST annulus state import (the annulus twin of the box path)
    include("t_g292_annulus_import.jl")
    # annulus AMR demonstration figure: demo preset, frame/mesh stream, and the
    # benchmark default path (G293)
    include("t_g293_annulus_demo_frames.jl")
    # realistic-card-on-the-ring pilot: the undefined mapped Nusselt pair and
    # the opt-in nu_undefined=:nan driver keyword (G294)
    include("t_g294_nu_undefined.jl")
    # opt-in max-level Dörfler fallback: synthetic marking/report/default
    # identity (G295) and the driver/API/config contract (G296)
    include("t_g295_cap_aware_amr.jl")
    include("t_g296_cap_aware_driver.jl")
    # HDF5 checkpoint container schema versioning, legacy v1 compatibility,
    # future-version refusal and structural/meta validation (G297)
    include("t_g297_checkpoint_schema.jl")
    # public API stability tiers, Julia 1.11+ `public` (1.10-safe), 100% public
    # docstring coverage, @ref/encoding hygiene and docs/api.md sync (G298)
    include("t_g298_public_api.jl")
    # Stage U1: mapped geometry x existing physics orthogonality (refstate/EOS,
    # Maxwell viscoelasticity + exact 2x2 co-rotation, rho_multiplier, annulus
    # nu_cbf/extdiag, wedge side_thermal=:fixed and wall-target AMR) (G299)
    include("t_g299_mapped_physics_orthogonality.jl")
    # Stage U2: thermochemical composition fields & Lagrangian PIC tracers
    # (RK2/RK4 advection, periodic ring seam wrap, bounded P2G projection,
    # AMR relocation/population control, van Keken 1997 RTI, HDF5 round-trip) (G300)
    include("t_g300_thermochemical_tracers.jl")
    # Stage U3: standard VTU / PVD / HDF5+XDMF export and declarative stdlib
    # TOML parameter cards (G301)
    include("t_g301_vtk_xdmf_toml.jl")
    # Stage U4-A: reentrant SolverContext isolating all 59 mutable globals +
    # concurrent multi-threaded simulations & UPG-014/015 threading fixes (G302)
    include("t_g302_solver_context_reentrant.jl")
    # Stage U4-B: external published literature benchmarks (King et al. 2010
    # TALA/ALA, Davies et al. 2022 Case 2.3, van Keken et al. 1997 Cases 1a/1b) (G303)
    include("t_g303_external_benchmarks.jl")
    # Stage U5 Part 1: matrix-free Newton-Krylov + GMG (SPD Picard tangent,
    # Eisenstat-Walker FGMRES, mapped PolarAnnulus Newton, eta_ref/eta_multiplier
    # Newton parity, UPG-016/017/020 fixes) (G304)
    include("t_g304_newton_mg.jl")
    # Stage U5 Part 2: time-dependent boundary/field closures (x, y, t) and
    # Params-driven Neumann (:flux) / Robin (:robin) thermal BCs (G305)
    include("t_g305_time_flux_bc.jl")
    # Stage V1: Newton-MG full orthogonality (per-wall/:open BCs, TALA/ALA
    # refstate + compress_p + adiabatic/dissipation JVP, deviatoric=true
    # 3-D tr/3 tangents, H_half_life and nu_cbf) (G306)
    include("t_g306_newton_orthogonality.jl")
    # Stage V2: Multi-lithology independent material model (MaterialSpec /
    # MaterialModel), spatially/temperature-varying k_fun/H_fun/G_fun, and
    # particle-borne history variables (chi_p, Maxwell tau_p) + HDF5 restart (G307)
    include("t_g307_materials_varprop_history.jl")
    # Stage V3: Geodynamic observables (Zhong 1993 CBF dynamic topography,
    # 2-D Cartesian/PolarAnnulus gravity & geoid anomalies, Tackley 2000
    # plate kinematics) & MantleScales SI unit converter (G308)
    include("t_g308_geodynamics_scales.jl")
    # Stage V4: True ALE free surface (`FreeSurfaceBox` C^2 cubic spline,
    # Kaus 2010 / Rose 2017 implicit FSSA across sparse/MF/GMG, ALE GCL,
    # Crameri 2012 Cases 1 & 2, tracers & HDF5 checkpoint/restart) (G309)
    include("t_g309_ale_free_surface.jl")
    # Stage V5: High-resolution Eulerian composition (locally conservative
    # DG-SEM with SSP-RK3 + Zhang-Shu limiter on 2:1 AMR & periodic seams,
    # CG-SEM scalar EV, van Keken 1997 3-way parity) & Perple_X/HeFESTo/BurnMan
    # ThermoTable EOS + SemRefState(eos=:table) + seismic diagnostics (G310)
    include("t_g310_eulerian_comp_thermo.jl")
    # Stage W1: 2-D quadrature-point multi-lithology ThermoTable driving
    # (buoyancy, energy rho*cp/alpha_eff, Maxwell latent heat, Newton parity),
    # full V2-V5 TOML card coverage (+ V3-BUG-009 pic_reject::Bool fix),
    # VTK/VTP/DG/geodynamic export (+ V3-BUG-010 NaN-safe seismic filter),
    # and composite weighted AMR indicators (G311)
    include("t_g311_thermo2d_toml_vtk_amr.jl")
    # Stage W2: True VEP trial-stress return mapping (Moresi 2003 / Gerya &
    # Yuen 2007) + co-rotational load, Peierls low-temperature exponential
    # creep (Mei 2010 / Kameyama 1999), and paleowattmeter grain-size evolution
    # & damage (Austin & Evans 2007 / Rozel 2011 / Dannberg 2017) (G312)
    include("t_g312_vep_peierls_grainsize.jl")
    # Stage W3: Locally conservative discontinuous pressure elements Q_p/P_{-(p-1)}
    # (`SemDGP`, Arnold-Boffi-Falk 2002 / ASPECT FE_DGP) and 2-D axisymmetric
    # spherical shell geometry (`AxisymmetricShell`, 2*pi*R measure, hoop strain
    # rate u_R/R, exact 3-D 1/r conduction base state) (G313)
    include("t_g313_dgp_axisymmetric_shell.jl")
    # Stage W4: Generalized ALE free surface (`FreeSurfaceAnnulus` wedge & ring,
    # embedded harmonic/weighted-Laplace internal ALE smoothing, Roering 1999 &
    # Braun-Willett 2013 surface processes, WaterLoadModel & GIA loads, full
    # Newton-FSSA, V3-BUG-002/003/004/007 fixes) (G314)
    include("t_g314_ale_extended.jl")
    # Stage W5: Partial melting & two-phase Darcy-Stokes compaction (Katz 2003 /
    # McKenzie 1984 / Dannberg-Heister 2016), 1-D core cooling (`CoreCoolingModel`),
    # deterministic multi-threaded speedup, and discrete steady/transient
    # Stokes-energy adjoint solver (G315)
    include("t_g315_melting_core_threads_adjoint.jl")
    # Stage X1: Horizontally periodic CartesianBox & FreeSurfaceBox (`seam=:periodic_x`),
    # Eulerian Maxwell stress advection (`maxwell_advection`) & `weak_ev`,
    # Rankine/Griffith tensile yield cutoff (`yield_tensile`), and exact VEP
    # irreversible dissipation (`vep_dissipation`, `semquad_vep_energy_partition`) (G316)
    include("t_g316_x1_periodic_vep_advect.jl")
    # Stage X2: Five modern community geodynamics benchmarks (Hager & O'Connell 1981 /
    # Richards & Hager 1984 response kernels, Crameri et al. 2012 Case 2 rising plume
    # ALE ladder, Schmeling et al. 2008 Case 1 free subduction, Spiegelman et al. 2016 /
    # Kaus 2010 viscoplastic brick, and van Keken et al. 2008 Cases 1a & 2a) (G317)
    include("t_g317_modern_benchmarks.jl")
    # Stage X3: Transient coupled two-phase Darcy-Stokes inside `run_semquad_simulation`
    # (`TwoPhaseModel`), conservative porosity & equilibrium volatile (`X_H2O`) transport,
    # melt heat advection, closed Katz (2003) melting loop, and Dannberg & Heister (2016) /
    # Barcilon & Richter (1986) solitary porosity wave benchmark (G318)
    include("t_g318_x3_two_phase_transient.jl")
    # Stage X4: Safe zero-dependency TOML math expression compiler (`MathExpr2`/
    # `MathExpr3`), TOML v2 sections (`[initial_condition]`, `[core_cooling]`,
    # `[melting]`, `[two_phase]`, `[postprocess]`), quadrature-weighted depth
    # profiles, declarative postprocessors (`run_toml_card`), and unified CLI
    # `scripts/quast.jl` (G319)
    include("t_g319_x4_toml_cli_postprocess.jl")
    # Stage X5: Griewank & Walther (2000) Revolve binomial checkpointing for
    # transient BDF2 adjoints (`solve_semquad_adjoint_revolve`), zero-dependency
    # two-loop L-BFGS + strong Wolfe PDE inversion (`invert_semquad_initial_condition`,
    # `invert_semquad_parameters`), and overlapping element-patch / coupled `(u,p)`
    # Vanka smoothers (`mg_smoother=:vanka`, `make_semquad_vanka`) (G320)
    include("t_g320_x5_revolve_lbfgs_vanka.jl")
    # Campaign R, Stage R1: Core discretization & physics hemostasis (G321)
    include("t_g321_r1_core_fixes.jl")
    # Campaign R, Stage R2: Solver, cache, Vanka, two-phase & VEP Newton closure (G322)
    include("t_g322_r2_solvers_cache.jl")
    # Campaign R, Stage R3: ALE & dynamic AMR high-order transport conservation (G323)
    include("t_g323_r3_transport_ale_amr.jl")
    # Campaign R, Stage R4: Discrete adjoint & inversion 2nd-order consistency (G324)
    include("t_g324_r4_adjoint_consistency.jl")
end
