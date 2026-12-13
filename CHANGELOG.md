# Changelog

All notable changes to this project are recorded here, in Keep a Changelog format with
semantic versioning; in the 0.x series the public API may still change. This is the first
public release: earlier development happened in a private repository.

## [Unreleased]

### Added / Changed

- **Campaign V4 (Stages X1–X5, gates G316–G320; 2-D single-node lithosphere physics, community benchmark validation, transient two-phase magma migration, unified declarative CLI, and inversion/block-smoother solvers, zero new third-party dependencies):**
  - **Stage X5 — Revolve adjoint checkpointing, zero-dependency L-BFGS PDE inversion & Vanka patch smoothers** (`src/driver/adjoint_revolve.jl`, `src/driver/adjoint_inversion.jl`, `src/mg/vanka.jl`, `src/mg/{hierarchy,build,vcycle}.jl`, `src/stokes/solve_var_validate.jl`, gate G320):
    - Added Griewank & Walther (2000) binomial Revolve checkpointing (`revolve_beta`, `revolve_actions`, `solve_semquad_adjoint_revolve`) with `O(log N)` Markov BDF2 checkpoint slots, zero-recomputation base case when `snaps >= Nsteps - 1`, and on-the-fly parameter sensitivity accumulation (`:Ra`, `:H`, `:Twall_bot`, `:eta_field`), matching full-storage `solve_semquad_adjoint_transient` to `< 1e-10`.
    - Added zero-dependency two-loop L-BFGS with strong Wolfe line search and scale-invariant Hilbert-space preconditioning (`lbfgs_minimize`), plus PDE-constrained inversion drivers `invert_semquad_initial_condition` (Tikhonov $L^2$ and Sobolev $H^1$ regularization with Riesz/Sobolev preconditioner) and `invert_semquad_parameters`.
    - Added overlapping element-patch Additive Schwarz velocity smoother `mg_smoother = :vanka` (normalized by the exact greedy patch chromatic number `N_c` for unconditional SPD convergence across sharp `1e6` viscosity jumps and large-amplitude deformed ALE meshes on both `:sparse` and `:matrixfree`, bitwise under `mg_threads`) and coupled `(u_K, p_K)` multiplicative Vanka smoother (`SemQuadCoupledVanka`, `make_semquad_vanka`, `semquad_vanka_smooth!`) supporting both `SemQuad` and `SemDGP` pressure spaces.
  - **Stage X4 — Unified CLI `scripts/quast.jl`, safe TOML math expressions, TOML v2 coverage & declarative postprocessors** (`src/io/{expr_eval,expr_parse,toml_schema,toml_parse_ext,toml_parse,toml_save,toml_run}.jl`, `src/diagnostics/postprocess.jl`, `scripts/quast.jl`, gate G319):
    - Added zero-dependency safe recursive-descent math expression compiler (`AbstractMathExpr <: Function`, `MathExpr2`, `MathExpr3`, `parse_math_expr` with flat `isbits` AST, zero-allocation thread-safe evaluation, pure-Julia `< 2e-15` `erf`/`erfc`, static `_is_time_fn`/`_bind_time_fn`, lossless TOML round-trip, and zero `Meta.parse`/`eval`/`invokelatest`).
    - Extended TOML cards with `[physics]` expression strings (`eta_multiplier`, `rho_multiplier`, `k_fun`, `H_fun`, `G_fun`, `wall_u`, `wall_un`, `wall_t`, `wall_tn`) and five new declarative sections (`[initial_condition]`, `[core_cooling]`, `[melting]`, `[two_phase]`, `[postprocess]`), plus one-command `run_toml_card`.
    - Added exact sub-interval / sub-panel quadrature-weighted depth profiles (`semquad_depth_profile`, `write_depth_profile_csv`), `write_history_csv`, stateful `PostprocessConfig` / `make_postprocess_callback` (VTU/PVD/XDMF cadence, depth profiles, geodynamics summary CSV), and unified CLI `scripts/quast.jl` (`run`, `validate`, `inspect`, `export`).
  - **Stage X3 — Transient coupled two-phase Darcy–Stokes, porosity & volatile transport** (`src/physics/two_phase_transient.jl`, `src/physics/two_phase_{ops,solve}.jl`, `src/driver/run_*.jl`, `src/io/checkpoint_{save,load}.jl`, gate G318):
    - Integrated `TwoPhaseModel` (`:coupled` and MG-compatible `:split` modes) into `run_semquad_simulation` with conservative solid-frame porosity advection (`solve_semquad_porosity_step`, `1.2e-15` mass conservation), equilibrium volatile (`X_H2O`) transport (`solve_semquad_volatile_step`), melt buoyancy/viscosity weakening/heat advection, closed Eulerian Katz (2003) melting feedback, AMR transfer, and additive HDF5 checkpointing (`porosity`/`volatile`).
    - Added exact closed-form Barcilon & Richter (1986) / Dannberg & Heister (2016) 1-D solitary porosity wave profile (`solitary_wave_profile`, ODE residual `3.6e-11`, transient propagation within `2.4%` wave speed and `0.21%` peak amplitude).
  - **Stage X2 — Five modern community geodynamics benchmarks validated & archived** (`examples/benchmark_modern.jl`, `benchmarks/results/quast-modern-benchmarks_x2.md`, gate G317):
    - Verified Hager & O'Connell (1981) / Richards & Hager (1984) dynamic topography and geoid kernels (including 30x layered positive geoid sign reversal to `1.1e-4`), Crameri et al. (2012) Case 2 ALE plume (`h_peak = 615.3 m` at `15.0 Myr`, `< 2%` timestep sensitivity), Schmeling et al. (2008) Case 1 ALE free subduction (`:harmonic > :geometric > :arithmetic` sinking hierarchy), Spiegelman et al. (2016) / Kaus (2010) viscoplastic brick (`44.55°` at `phi = 0`, `33.23°` at `phi = 30°`, Rankine `10 MPa` tensile clamp), and van Keken et al. (2008) Cases 1a & 2a subduction thermal structure (`||T_wedge|| = 1003.23°C` vs `1003.2°C`).
  - **Stage X1 — Horizontally periodic box, Eulerian Maxwell stress advection, Rankine tensile cutoff & exact VEP dissipation** (`src/physics/maxwell_advect.jl`, `src/physics/{maxwell_vep,eta_plastic,weakening}.jl`, `src/core/`, `src/stokes/rotation_gauge.jl`, `src/diagnostics/work_dissipation.jl`, `src/io/export_vtk_core.jl`, gate G316):
    - Added `seam = :periodic_x` on `Quadtree`, `CartesianBox`, and `FreeSurfaceBox` (periodic $C^2$ spline & harmonic ALE smoothing, `:x_translation` gauge with sloped-FSSA auto-detection, periodic Fourier gravity/geoid, and unwrapped VTU/XDMF/VTP export).
    - Added `Params.yield_tensile` (Rankine/Griffith tensile cutoff with exact branch derivatives), exact discrete VEP irreversible dissipation (`vep_dissipation`, `semquad_vep_energy_partition`, `dissipation_fun`), and Eulerian Maxwell stress advection (`solve_semquad_maxwell_advect`, `maxwell_advection`, `weak_ev`) with AMR transfer and HDF5 checkpointing.
- **Structural code refactoring & ground-up bilingual Diátaxis documentation rewrite:**
  - Refactored `src/` from 135 files into 201 single-responsibility files (every implementation file ≤ 650 lines; 1-to-1 match with `src/QuaST.jl`, zero layer violations, eliminated nested `Core.Box` closures in `src/driver/run.jl` via concrete `_SimConfig`/`_SimLoopState`), verified bit-identical across all 234 gate files (`150 306 passed / 0 failed / 2 broken`, ~14% faster wall clock).
  - Rewrote all user-facing public Markdown documentation (`README.md`, `README.zh.md`, `docs/README.md`, `docs/en/*.md`, `docs/zh/*.md`) from scratch using strict single-type Diátaxis architecture (Tutorial, Essentials + 3 thematic How-to booklets, Reference, Explanation), Docker-style intent-driven top-level navigation, uniform page headers, independently authored idiomatic English and Chinese, and live-executed runnable examples; retired monolithic legacy `guide.md` and `faq.md`.
- **Campaign V3 (Stages W1–W5, gates G311–G315; 2-D single-node scientific, geometric, and solver upgrade, zero new third-party dependencies):**
  - **Stage W5 — Partial melting, two-phase Darcy–Stokes compaction, 1-D core cooling, deterministic threading & discrete adjoints** (`src/physics/melting.jl`, `src/physics/two_phase.jl`, `src/physics/core_cooling.jl`, `src/driver/adjoint.jl`, `src/core/parallel.jl`, `src/stokes/{kop,kgeo_mf}.jl`, `src/physics/{energy,tracers,composition_eulerian}.jl`, `src/io/checkpoint.jl`, `src/driver/{api,run,restart_guard}.jl`, gate G315):
    - Added Katz et al. (2003) anhydrous/hydrous peridotite partial melting (`KatzMeltingModel`, `katz_solidus`, `katz_liquidus_lherz`, `katz_liquidus`, `katz_melt_fraction` with $C^1$ smooth solidus option, `katz_melt_derivatives`, `nondim_melt_state`, `eta_melt_factor`, `update_melt_depletion!`) coupled into `run_semquad_simulation` (latent heat cooling, melt weakening, melt/depletion buoyancy, irreversible extraction, HDF5 `melt_extracted` checkpointing & restart guard).
    - Added lock-free 3-field two-phase Darcy–Stokes compaction (`solve_semquad_darcy_compaction`, `solve_semquad_two_phase_stokes`, `two_phase_fluid_velocity`, `two_phase_compaction_viscosity`, `two_phase_permeability`) verified against the 1-D analytical McKenzie (1984) compaction-length benchmark (`< 1e-4` with spectral `p`-convergence), exact reduction at zero porosity, and AMR hanging-node $C^0$ conformity.
    - Added 1-D parameterized core-mantle boundary cooling (`CoreCoolingModel`, `core_heat_capacity`, `core_radiogenic_heating`, `advance_core_temperature`) wired into `run_semquad_simulation` across box, mapped, and AMR geometries with bitwise HDF5 checkpoint/restart (`T_cmb`, `q_cmb_prev`) and restart-guard protection.
    - Added deterministic single-node multi-threading (`assemble_threads`, `tracer_threads`, `dg_threads`, parsed in TOML `[driver]`) for matrix-free `semquad_eta_field`, `semquad_kgeo_data`, `semquad_apply_Kgeo!`, `semquad_apply_Kgeo_transpose!`, energy assembly, PIC tracer advection/relocation/history/projection, and DG-SEM advection, reproducing serial runs bit-identically with `SolverContext` isolation.
    - Added discrete steady and checkpointed reverse-mode BDF2 transient Stokes–energy adjoint solver (`semquad_adjoint_jtvp`, `solve_semquad_adjoint_steady`, `solve_semquad_adjoint_transient`, `semquad_sensitivity_gradient` for `:Ra`, `:H`, `:Twall_bot`, and nodal `:eta_field`) matching forward JVP `< 1e-13` (including `Di > 0` viscous dissipation and Drucker–Prager `dp_fun`) and centered FD gradients `< 1e-7`.
  - **Stage W4 — Generalized ALE free surface: annular free surface, harmonic smoothing, surface processes, water/GIA loads & full Newton–FSSA** (`src/core/ale_harmonic.jl`, `src/core/geometry_free_surface_annulus.jl`, `src/core/geometry_free_surface.jl`, `src/stokes/fssa.jl`, `src/driver/{step_newton,run}.jl`, `src/io/{checkpoint,toml_card}.jl`, gate G314):
    - Added `FreeSurfaceAnnulus <: AbstractGeometry` (radial $C^2$ spline free top/bottom on wedges and closed periodic rings), elliptic harmonic and anisotropic weighted-Laplace internal mesh smoothing (`ale_smoothing = :laplace | :weighted_laplace`), surface processes (`NonlinearHillslopeProcess`, `FluvialPelagicProcess`, plus linear `fs_kappa_surf`), `WaterLoadModel` and time-dependent GIA loads (`fs_load_top`/`fs_load_bot`), and full Newton–FSSA coupling (`pic_mode = :newton`, `linear = :direct | :mg | :auto`) with additive HDF5 checkpointing and TOML support.
  - **Stage W3 — Locally conservative discontinuous pressure `Q_p / P_{-(p-1)}` and 2-D axisymmetric spherical shell** (`src/stokes/pressure_dgp.jl`, `src/core/geometry_axisymmetric_shell.jl`, `src/stokes/`, `src/mg/`, `src/physics/`, `src/diagnostics/`, `src/io/`, gate G313):
    - Added element-local Legendre modal discontinuous pressure `SemDGP` (`pressure = :discontinuous`) eliminating per-element mass-conservation errors across strong density/viscosity jumps (`< 1e-13` local element divergence on box, mapped, and 2:1 AMR meshes; supported across `:direct`, `:mg`, `:auto`, and `pic_mode = :newton`).
    - Added `AxisymmetricShell <: AbstractGeometry` (`2*pi*r_cyl` metric, exact axisymmetric hoop strain `u_x / r_cyl`, spherical conductive base profile, polar-axis free-slip regularity, VTU/TOML/checkpoint integration).
  - **Stage W2 — True VEP return mapping, Peierls creep & paleowattmeter grain-size evolution/damage** (`src/physics/maxwell_vep.jl`, `src/physics/grain_size.jl`, `src/physics/constitutive.jl`, `src/driver/{maxwell_state,run}.jl`, `src/io/{checkpoint,toml_card}.jl`, gate G312):
    - Added exact viscoelastic-plastic trial-stress return mapping (`Params.maxwell_vep = :return_mapping`, `vep_trial_stress`, `vep_return_mapping_point`, `vep_consistent_tangent_eta`, `maxwell_corot_load`) across Picard and Newton paths, low-temperature exponential Peierls creep (`peierls_A/E/V/sigma/p/q/n`, Kameyama et al. 1999 / Mei et al. 2010), and Austin–Evans (2007) / Bercovici–Ricard (2012) paleowattmeter grain-size evolution (`grain_m/p/k/E/V/recryst/min/max/d0`, `solve_semquad_grain_size`, `grain_damage_rate`) with HDF5 checkpointing and AMR transfer.
  - **Stage W1 — 2-D multi-lithology `ThermoTable` driving, full V2–V5 TOML/VTK coverage & `:composite` weighted AMR** (`src/physics/materials.jl`, `src/amr/indicator.jl`, `src/io/{toml_card,export_vtk}.jl`, `src/driver/run.jl`, gate G311):
    - Wired per-lithology 2-D `(T, P)` `ThermoTable` evaluation directly at every Stokes/energy quadrature point (buoyancy, tangent mass, `rho*cp`, `alpha*rho`, latent heat), expanded TOML cards to `[scales]`, `[material_model]`, `[[materials]]`, `[free_surface]`, `[dg_fields]`, `[comp_ev]`, added `export_vtp` / `export_vtu_dg`, and added weighted multi-field `:composite` AMR indicators (`semquad_composite_indicator`).
- **Campaign V2 (Stages V1–V5, gates G306–G310; 2-D single-node scientific & numerical upgrade, zero new third-party dependencies):**
  - **Stage V5 — High-resolution Eulerian composition & thermodynamic lookup tables** (`src/physics/composition_eulerian.jl`, `src/physics/thermo_table.jl`, `src/physics/eos_profile.jl`, `src/physics/refstate.jl`, `src/diagnostics/geodynamics.jl`, `src/io/checkpoint.jl`, gate G310):
    - Added locally conservative `Q_p` Gauss–Legendre DG-SEM (`DGField`, `init_dg_field` with pointwise and exact sub-cell `L^2` `project=true` modes, `advance_dg_field!` with sum-factorized `nq = p + 2` volume quadrature, exact `M_e^{-1}` mass inversion, mortar Lax–Friedrichs upwind fluxes reusing `face_pairs(qt, geom)` across 2:1 AMR and periodic seams, SSP-RK3 substepping, Zhang & Shu 2010 + Bochev–Ridzal–Shashkov 2013 conservative bound limiter `dg_limit_bounds!`, exact `L^2` 1→4/4→1 AMR transfer `transfer_dg_field`, `dg_mass`, `dg_entrainment`, `dg_to_semquad`) and continuous CG-SEM + Kronbichler (2012) scalar Entropy Viscosity (`solve_semquad_composition_ev`), cross-verified three-way (DG-SEM vs CG-EV vs PIC) on van Keken et al. (1997) Case 1a with additive HDF5 checkpoint/restart.
    - Added zero-dependency `ThermoTable`, `thermo_table_from_functions`, `load_perplex_table` (Perple_X 13-line `.tab`, `(T, P)` and `(P, T)` orderings, automatic SI unit conversions), `load_thermo_table` (Perple_X, BurnMan CSV, HeFESTo ASCII), allocation-free `:bilinear` and 2nd-order-boundary `C^1` `:bicubic` `thermo_eval`, `SemRefState(eos=:table, table=..., scale=...)`, `semquad_P_hydro`, and `semquad_seismic_velocities` (`Vp`/`Vs` & tomography anomalies).
  - **Stage V4 — True ALE free surface with implicit FSSA stabilization** (`src/core/geometry_free_surface.jl`, `src/stokes/fssa.jl`, `src/mg/`, `src/physics/energy*.jl`, `src/driver/run.jl`, `src/io/checkpoint.jl`, gate G309):
    - Added `FreeSurfaceBox <: AbstractGeometry` ($C^2$ cubic-spline top/bottom elevation, exact analytical inverse/Jacobian/Hessian, O(1) stamp cache eviction, `@max_methods 5` inference preservation), Kaus (2010) / Rose et al. (2017) symmetric PSD finite-slope implicit FSSA (`assemble_semquad_fssa`) wired through `:direct`, `:mg` (`:sparse` and `:matrixfree`), and Galerkin-restricted MG, `advance_free_surface` (exact normal `:kinematic`, `:semi_implicit` upwind, conservative implicit surface diffusion), `ale_mesh_velocity_z`, exact weak base-state ALE GCL (`<1e-11`), additive HDF5 checkpointing, and Crameri et al. (2012) Cases 1 & 2 verification.
  - **Stage V3 — Geodynamic observables & SI scaling** (`src/diagnostics/geodynamics.jl`, `src/physics/scales.jl`, gate G308):
    - Added Zhong et al. (1993) matrix-free CBF normal stress (`semquad_cbf_normal_stress`) and dynamic topography (`semquad_dynamic_topography`) on `CartesianBox` and `PolarAnnulus`, 2-D Cartesian Fourier and cylindrical harmonic AMR gravity/geoid anomalies & admittance (`semquad_gravity_geoid`), Tackley (2000) surface plate-kinematic diagnostics (`semquad_plate_diagnostics`: mobility, `P_80`, trench/ridge counts), and bidirectional `MantleScales` SI unit conversion (`params_from_si`, `rayleigh_number`, `dissipation_number`, `mantle_scale_summary`).
  - **Stage V2 — Multi-lithology materials, variable `k`/`H`/`G`, and particle-borne history** (`src/physics/materials.jl`, `src/physics/energy*.jl`, `src/physics/tracers.jl`, `src/driver/run.jl`, `src/io/checkpoint.jl`, gate G307):
    - Added `MaterialSpec` / `MaterialModel` (arithmetic/harmonic/geometric averaging across arbitrary lithologies, orthogonal with tracers, DG-SEM, and CG-EV), spatially/thermally varying `Params.k_fun`, `H_fun`, `G_fun` with exact discontinuous-`k` weak form and CBF conservation, and Lagrangian particle-borne plastic strain (`chi`) and co-rotated Maxwell stress (`txx`, `tyy`, `txy`) with additive HDF5 checkpointing.
  - **Stage V1 — Full orthogonality of matrix-free Newton–Krylov + GMG** (`src/stokes/kgeo_mf.jl`, `src/stokes/assembly_var.jl`, `src/mg/`, `src/driver/step_newton.jl`, gate G306):
    - Unlocked `pic_mode = :newton` (`linear = :direct | :mg | :auto`) across per-wall `wall_bc`/`wall_u`/`wall_un`/`wall_t`/`wall_tn` (including `:open` walls and `(x, y, t)` closures), TALA/ALA `refstate` + `compress_p` + `heating_adiabatic` + `heating_dissipation`, exact 3-D `tr/3` `deviatoric=true` tangents (sparse & matrix-free), `H_half_life < Inf`, and `nu_cbf = true` on `CartesianBox` and `PolarAnnulus`.
- Added **matrix-free Newton–Krylov + geometric multigrid (GMG)** (`src/stokes/kgeo_mf.jl`,
  `src/driver/step_newton.jl`, gate G304), **time-dependent boundary/field closures
  `(x, y, t)`**, and **`Params`-driven Neumann (`:flux`) / Robin (`:robin`) thermal
  boundary conditions** (`src/physics/energy_bc.jl`, `src/physics/energy.jl`,
  `src/diagnostics/flux.jl`, gate G305):
  - Exported `SemQuadKGeoData`, `semquad_kgeo_data`, `semquad_apply_Kgeo!`, and
    `semquad_apply_Ktan_red!` (`API_TIERS.advanced`, 100% documented) providing
    exact matrix-free directional strain-rate tangent (`Kgeo`) and Drucker–Prager
    pressure-derivative (`Kp`) operators on both `CartesianBox` and mapped
    geometries (`PolarAnnulus`, `CurvedBox`, `AffineBox`).
  - Wired `pic_mode = :newton` through `linear = :mg` and `:auto` using an SPD
    Picard multigrid hierarchy + pressure Schur preconditioner built once per
    Newton iteration (Fraters et al. 2019) and Eisenstat–Walker Choice 2 FGMRES,
    and lifted previous Newton refusals for mapped geometries (`PolarAnnulus`),
    `Params.eta_ref != 1`, and `Params.eta_multiplier`.
  - Fixed three pre-existing correctness defects discovered during Stage U5
    verification: exact full-space Newton momentum/continuity residuals on
    constrained AMR hanging-node and curved free-slip spaces (`UPG-016`), mapped
    geometry base temperature in `assemble_semquad_energy_latent_jvp` (`UPG-017`),
    and conforming affine projection of the initial Newton iterate on pre-refined
    AMR meshes (`UPG-020`).
  - Extended `solve_semquad_stokes_var(...; t=0.0)` and `run_semquad_simulation`
    so `wall_u`, `wall_un`, `wall_t`, `wall_tn`, `eta_multiplier`, and
    `rho_multiplier` accept either 2-argument `(x, y)` (zero-overhead `===`
    passthrough, bit-identical) or 3-argument `(x, y, t)` closures.
  - Added `top_thermal`, `bot_thermal` (`:fixed | :flux | :robin`), `qwall_top`,
    `qwall_bot`, `robin_alpha_top`, and `robin_alpha_bot` to `Params`,
    `_run_config` / `_RESTART_PHYSICS_KEYS` (G245), TOML cards (G301), energy
    assembly (box + mapped exact Gauss-Legendre face quadrature, transient
    all-Neumann solvability, AMR free-wall preservation), and `semquad_nu_cbf`.
- Added **reentrant `SolverContext` for concurrent multi-threaded solves**
  (`src/core/context.jl`, gate G302) and **external published literature
  benchmarks** (`examples/benchmark_external.jl`, gate G303):
  - Exported `SolverContext`, `with_solver_context`, `current_context`, and
    `reset_solver_context!` (`API_TIERS.core`, 100% documented), and added the
    `context::Union{Nothing,SolverContext}=nothing` keyword to
    `run_semquad_simulation`. All 59 mutable solver caches, workspaces, and
    diagnostic counters are isolated per `SolverContext`, with
    `DEFAULT_CONTEXT` aliasing the legacy module globals (`===`) for 100%
    backward compatibility and zero fast-path overhead when no custom context
    is active.
  - Fixed three intra-solve concurrency hazards caught during multi-threaded
    verification: guarded mapped geometry caches (`geom_lock`) and pre-warmed
    `leaf_metric`/`map_curvature` before threaded loops (`UPG-014`), converted
    viscosity-clamp counters to `Threads.Atomic{Int}` (`UPG-015`), and switched
    5 loop-index-isolated `Threads.@threads :static` block assemblers to
    `:dynamic` so concurrent `Threads.@spawn` simulations run safely and
    reproduce serial references bit for bit (`UPG-018`).
  - Added `examples/benchmark_external.jl`, provenance record
    `benchmarks/results/quast-external-benchmarks_u4.md`, and automated gate
    `G303` validating **King et al. (2010)** 2-D compressible convection (TALA
    and ALA at `Ra = 1e4`, `Di = 0.25, 0.50`: `ALA Di=0.25` lands at
    `Nu_cbf = 4.415`, `Vrms = 39.96`, `<T>-Ts = 0.515`, `work_bal = 9.9e-4`),
    **Davies et al. (2022) Case 2.3** (`BA_Ra103_vv_FS`, `eta = 1000^(-T)`,
    damped steady relaxation at `16 x 192` lands at `Nu_T = 5.115` [+0.25%],
    `Nu_B = 5.108` [-0.26%], `Vrms = 79.31` [-0.40%], `<T> = 0.5793` [-0.46%]
    against published ASPECT ref-7 `1536 x 128`), and **van Keken et al.
    (1997)** Rayleigh–Taylor Cases 1a & 1b (`Case 1a L5`: `Vrms_peak = 0.003122`
    [+1.0% vs `0.00309`] at `t_peak = 218.8`; `Case 1b`: `t_peak = 77.0`,
    `Vrms_peak = 0.00958`).
- Added **standard VTU / PVD / HDF5+XDMF visualisation export** and
  **declarative stdlib TOML parameter cards** (`src/io/export_vtk.jl`,
  `src/io/toml_card.jl`, gate G301; zero third-party dependencies — added Julia
  stdlibs `Base64` and `TOML` to `Project.toml`):
  - Exported `export_vtu` (exact 9-node `VTK_BIQUADRATIC_QUAD` type `28` for
    `p = 2` and `p × p` bilinear `VTK_QUAD` type `9` for general `p ≥ 2`,
    inline base64 binary or ASCII XML, automatic leaf-local `Q_{p-1} -> Q_p`
    pressure interpolation, 3-component VTK vectors, `leaf_level` & per-leaf
    CellData), `export_vtu_tracers` (`VTK_VERTEX` type `1` point clouds for
    `TracerSwarm`), `export_pvd` (ParaView time-series collections),
    `export_xdmf` (paired HDF5 heavy data in C-order `(N, 3)` / `(ncells, k)` +
    XDMF v2.0 `Quadrilateral_9` / `Quadrilateral` XML), and `export_xdmf_series`
    (temporal collections supporting varying AMR meshes across steps).
  - Exported `TOML_CARD_SCHEMA_VERSION`, `parse_toml_card`, `load_toml_card`,
    `save_toml_card`, and `make_card_mesh` (`API_TIERS.core`, 100% documented):
    strictly validated schema covering `[meta]`, `[geometry]`, `[mesh]`,
    `[physics]`, `[rheology]`, `[tosi]`, `[refstate]`, `[[phases]]`, `[driver]`,
    `[amr]`, and `[tracers]`, native TOML `inf`/`-inf` support, deterministic
    round-tripping, and explicit refusal of unknown keys or unserializable Julia
    closures unless `ignore_closures = true`.
- Added **thermochemical composition fields and Lagrangian PIC tracer particles**
  (`src/physics/tracers.jl`, gate G300):
  - Exported `TracerSwarm`, `init_tracers`, `advect_tracers!`,
    `relocate_tracers!`, `control_tracer_population!`,
    `project_tracers_to_leaves`, `project_tracers_to_semquad`, and
    `semquad_entrainment` (`API_TIERS.geometry_physics`, 100% documented).
  - Supports multi-field composition arrays on `CartesianBox`, `AffineBox`,
    `CurvedBox`, and `PolarAnnulus` (both `:wall` wedges and `:periodic` rings
    with automatic seam wrapping), O(1) leaf-hint localization, RK2/RK4
    advection with optional substeps, strictly bound-preserving `Q_1`-on-GLL
    lumped and cell-average particle-to-node projection with hanging-node
    `C^0` conformity, and post-AMR relocation and population control (insertion
    on refinement, deterministic thinning on coarsening).
  - Added `Params.comp_B` (compositional buoyancy ratio) and `Params.deta_C`
    (compositional viscosity factor `deta_C^C`), wired into `_run_config` and
    `_RESTART_PHYSICS_KEYS`, plus driver keywords `tracers`, `tracer_scheme`,
    `tracer_projection`, `tracer_clamp`, `tracer_min_per_leaf`,
    `tracer_max_per_leaf`, `tracer_substeps`, `comp_B_fields`, and
    `deta_C_fields`, and additive optional HDF5 checkpoint datasets
    (`tracer_x`, `tracer_y`, `tracer_C`, `tracer_names`) with bitwise-identical
    restarts; completely inert and bit-identical when `tracers === nothing`.
- Completed **mapped geometry × existing physics orthogonality** across
  `AffineBox`, `CurvedBox`, and `PolarAnnulus` (both `:wall` wedges and
  `:periodic` rings):
  - **Reference state & EOS (`Params.refstate`)**: enabled analytic,
    Adams–Williamson, and Murnaghan EOS reference states (TALA and ALA,
    including `compress_p`, `rho_ref_weight`, `heating_adiabatic`, and
    `heating_dissipation`) on mapped geometries and `PolarAnnulus`. Separated
    additive base wall gradients (`_semquad_base_wall_offsets`) from conductive
    Nusselt denominators (`semquad_base_wall_refs`) so pure radial conduction
    gives `Nu = 1` even when `Tsurf = 0`; fixed `_annulus_ic_theta` scaling for
    non-default `Twall_top`/`Twall_bot`; preserved nonzero wall perturbation
    targets (`Twall - base_T`) across `initial_refine` and in-loop AMR passes;
    fixed missing adiabatic base-curvature integral in mapped `closure` and box
    `semquad_exact_residual`, and fixed box `semquad_base_advection_integral`
    to use `semquad_base_gradient(pr, y)` (leaving `refstate === nothing`
    bit-identical).
  - **Mapped Maxwell viscoelasticity & exact 2×2 co-rotation**: implemented the
    mapped weak elastic load `-int (a tau^n) : eps(v) dV` in
    `_semquad_assemble_block_mapped!` (direct and matrix-free MG) with
    rotation-gauge elastic torque-defect projection (keeping genuine external
    torque refusal intact); added exported `maxwell_stress_corotate_exact` and
    `Params.maxwell_corotation = :linear | :exact` (default `:linear`,
    bit-identical) wired into `_run_config` and `_RESTART_PHYSICS_KEYS`.
  - **Mapped `rho_multiplier`, annulus diagnostics & wedge thermal BCs**:
    unlocked spatially varying `rho_multiplier(x, y)` in mapped
    `semquad_stokes_B` and `semquad_stokes_Pcm`; unlocked `nu_cbf = true` and
    `extdiag = true` on `PolarAnnulus` (consistent with `nu_undefined = :nan`
    above `H_crit`); unlocked `side_thermal = :fixed` on `:wall` wedges while
    enforcing periodic-ring refusal in both driver and direct
    `solve_semquad_energy`. Added gate G299 and updated G272/G274.
- Formalised the public API boundary, repaired corrupted docstrings, and achieved
  100% docstring coverage across all 257 exported and 7 qualified-public
  symbols (`QuaST.API_TIERS` partitions exports into five stability tiers
  `:core`, `:geometry_physics`, `:advanced`, `:diagnostics_state`, and
  `:legacy_deprecated` without dropping any 0.2.x export;
  `QuaST.PUBLIC_QUALIFIED_SYMBOLS` declares qualified `public` bindings on
  Julia 1.11+ via Julia 1.10-safe `Expr(:public, ...)` with zero added
  dependencies). Fixed live GBK mojibake in `src/stokes/velocity_bc.jl`,
  stray mid-file UTF-8 BOMs in `test/t_g92_stokes_system.jl` and
  `test/t_g180_blocked_kernel.jl`, form-feed corruption in
  `src/core/geometry_topology.jl`, misplaced `semquad_amr_passes!` docstring
  on `LAST_AMR_STATS`, stale `src/QuaST.jl` module docstring, truncated
  docstrings, and non-public `@ref` targets. Added deterministic stdlib-only
  reference generator/checker `scripts/check_api.jl`, generated `docs/api.md`,
  and gate G298.
- Replaced fragile source-text regex assertions across all 8 affected gates
  (G228, G241, G245, G252, G255, G256, G257, G263) and the file-byte
  `PHYSICS_SOURCE_HASHES` lock with runtime schema and behavioural tests:
  `examples/case_realistic_2d.jl` and `examples/calib_realistic_2d.jl` guard
  `main()` with `abspath(PROGRAM_FILE) == @__FILE__` and expose pure config /
  header / kwargs builders (`card_config`, `make_params`, `driver_kwargs`,
  `format_card_header`, `reference_viscosity_declaration`); fixed `write_frame!`
  to normalise by `pr.eta_ref` instead of a module global; replaced
  `PHYSICS_SOURCE_HASHES` with structured `PHYSICS_REVISION_LOG` and a
  mutation-verified Revision-2 Maxwell behavioural golden contract in G252;
  added `fieldnames(Params)` exhaustiveness and live legacy/obsolete-key
  restart tests in G245.
- HDF5 checkpoint container schema versioning (`CHECKPOINT_FORMAT_VERSION = 2`):
  `save_semquad_state` writes `format_version` (`Int64`) and `quast_version` as
  HDF5 root attributes (outside `config`), guards reserved root attributes
  (`CHECKPOINT_RESERVED_ATTRS`) against `meta` overrides, and validates vector
  lengths and polynomial order `p`. `load_semquad_state` exposes
  `format_version`, transparently migrates legacy unversioned checkpoints as
  version `1` with bitwise-identical restarts, refuses unknown future or
  invalid `format_version` values and missing/malformed required datasets or
  attributes with named `ArgumentError`s, and reads `theta` once instead of
  repeatedly. `examples/nu_cbf_compare.jl` now uses `CHECKPOINT_RESERVED_ATTRS`
  directly. Documented the migration policy in `src/io/README.md` and
  `docs/{en,zh}/guide.md`; new gate G297.
- Max-level Dörfler fallback (`amr_cap_aware`, cycle `cap_aware`): when the
  standard marked prefix is entirely on leaves at `max_level`, the balanced
  cycle substitutes the capped prefix one-for-one with the highest-eta
  refinable, non-cooled leaves; the effective threshold/target drive the
  coarsen gate, budget exchange and refine pass.  The solver keyword remains
  opt-in (default `false` is bit-for-bit; the AMR-active and inert state
  anchors are identical), and `amr_cap_aware=true` with
  `amr_coarsen_gate=false` is refused.  The annulus production card now
  defaults to theta/refine_frac=0.2 + cap-aware; its full-window run removes
  the measured 28-frame frozen mesh: 833 steps to `t_nd = 1.200909e-4`,
  29,872 leaves (max 29,998 below the 30k budget), 43 fallbacks, no
  identical mesh run beyond the final duplicate frame pair, and no
  cap/exchange cliff.  This is a **progress fallback**, not a standard
  Dörfler property (deal.II/ASPECT truncate capped marks and accept
  stagnation); it is documented as such.  New gates G295/G296; the annulus
  example exposes `ANN_REAL_CAP_AWARE` (production default on, solver
  default off); the opt-in key is recorded in `run_config`.
- The tracked annulus demonstration is now the theta/0.2 + cap-aware production clip: `examples/annulus_realistic_demo.jl` runs the box card's physics on the closed 2-D ring (H = 10, nominal Ra = 1e5 at the composite calibration point, composite isostress rheology, two phase transitions with per-phase latent heat, free slip), and `aspect_runs/annulus_realistic_demo/` is the ASPECT arm (the original box clip's AMR block verbatim, stable on the shell). The QuaST arm now uses the card's theta/refine_frac=0.2 AMR, a 30,000-leaf budget and the cap-aware max-level fallback as its production setting; the fallback unfreezes the measured 28-frame level-7 plateau. The full run reached 833 steps to `t_nd = 1.200909e-4`, 29,872 leaves (max 29,998 below 30k), 43 fallback cycles and measured `Ra_interior = 3.501e7`; the figure and its JSON sidecar are rendered by `scripts/annulus_realistic_video.py` for `t_nd = 1e-6` to `1.2e-4`. The earlier both/0.3 25k clip, the 30k/theta non-cap-aware clip and the 10k full-window clip remain in the repository history. The per-wall Nusselt pair is undefined for H = 10 on the ring, so the plates show `V_rms`, `mean T` and `T_max` and the sidecar states why. The renderer gained 4x master supersampling, `--font-scale` (1.25 for this clip, with the T plate split over two lines), `--plate-alpha` and the no-dither GIF option. The earlier isoviscous annulus clip remains available through `examples/annulus_benchmark.jl demo` and `aspect_runs/annulus_demo/`.
- `examples/annulus_realistic_demo.jl` writes HDF5 checkpoints every 100 steps and resumes with `ANN_REAL_RESTART`; the annulus frame writer can append to an existing stream (`AnnulusFrameWriter(...; resume = true)`), so a resumed production run continues the clip without rewriting frames. The example also exposes `ANN_REAL_INDICATOR` (`theta` default, `both`/`velocity` opt-in), `ANN_REAL_REFINE_FRAC` (`0.2` default) and `ANN_REAL_CAP_AWARE` (production default on for this card; the solver keyword itself defaults off); all values are printed in the run header and recorded in the card meta, so a sidecar cannot claim the default when an experiment overrode it.
- Driver keyword `nu_undefined = :refuse | :nan` (default `:refuse`, bit-for-bit unchanged): a mapped card whose H-inclusive base conductive flux is non-positive at a wall cannot have the per-wall Nusselt pair, and `:nan` lets a demonstration that does not use it run with NaN Nu history columns, one warning and no steady-state criterion. The guide's annulus heating limit is corrected from `4/(R1^2-R0^2)` to the wall-flux condition `H_crit = 4/[(R1^2-R0^2) - 2 R0^2 ln(R1/R0)]` (~2.4127 for the 1.22/2.22 ring). New gate G294.

### Deprecated

Kept exported across the `0.2.x` line for backward compatibility; scheduled for removal after at least one minor release (see `docs/api.md`):

- `eta_of_T`: use `eta_at(T, z, pr)` instead (supports all depth-dependent viscosity laws).
- `semstokes_eval`: use `semquad_eval` on `ss.su` and `ss.sp` instead (supports both boxes and mapped geometries).
- `semquad_plastic_strain_rate_field`: evaluate `semquad_plastic_strain_rate` directly at quadrature or query points instead.
- `LAST_SEMSTOKES_LAGGED_REFACTOR`: track `SEMSTOKES_LAGGED_REFACTORS` across calls instead.

## [0.2.0] - 2026-11-26

### Added

- `examples/benchmark_cases.jl`: one entry point per published case (Blankenbach 1a, 1b,
  1c, 2a, 2b and Tosi 1, 5a), each at a chosen level, with the wall rule and the Rayleigh
  number as environment knobs.
- The validation pages report each benchmark as a convergence table with the level, the
  leaf count and the difference from the published value, instead of a single number.
- `scripts/run_benchmarks.sh` reproduces the whole campaign with the settings the published
  benchmark cards use, and `scripts/benchmark_table.jl` turns its logs into table rows.
- `scripts/check_docs.jl`, run in CI, catches the Markdown constructs that would leave a
  formula rendered literally.
- `Params.eta_multiplier` scales whatever the viscosity law returned, and
  `weak_zone_factor` builds the factor of a straight weak zone: the cheap
  stand-in for a plate boundary, next to the law rather than instead of it.
- `Params.side_thermal = :fixed` holds the side walls at `Twall_left` and
  `Twall_right` instead of insulating them; `:insulating` stays the default.
- `Params.H_half_life` decays the radiogenic source as `H 2^(-t/H_half_life)`, the
  form ASPECT's `Radioactive decay` subsection uses. `Inf` keeps the constant rate
  bit for bit.
- Maxwell viscoelasticity: `Params.shear_modulus` turns on the deviatoric stress history,
  the effective-viscosity closure, the lagged elastic force term and the co-rotational
  update, and the driver reports the viscosity regime it produces. `CASE_SHEAR_MODULUS`
  exposes it on the realistic card.
- `Params.eta_ref` and `CASE_ETA_REF`: the viscosity the Rayleigh number is defined with,
  separate from the viscosity the material law returns. A non-unit value makes the driver
  report the convention, the interior Rayleigh number and the physical reference viscosity.
- `amr_indicator` and `CASE_INDICATOR`: the field the AMR jump estimator is applied to can
  be the temperature (`:theta`, the default), the velocity (`:velocity`), or the two after
  normalizing each by its own total (`:both`).
- Per-wall boundary conditions: `Params.wall_bc` and `Params.wall_u` set each of the four
  walls to free slip, rigid, or a prescribed tangential velocity.
- Per-wall normal velocity (`Params.wall_un`) and tangential traction (`Params.wall_t`):
  the normal component can be prescribed independently on each wall, and a `:free` wall can
  carry a prescribed tangential load (the total Cauchy traction's tangential component,
  assembled as a boundary-face RHS term). `CASE_WALL_UN` and `CASE_WALL_T` expose both on
  the realistic card, and both are recorded by the restart guard.
- Open walls and normal traction: `wall_bc` accepts `:open` (no Dirichlet component on
  either component -- the natural traction condition applies) and `Params.wall_tn`
  prescribes the normal component of the total Cauchy traction on such a wall
  (`CASE_WALL_TN` on the realistic card, recorded by the restart guard). The normal
  component carries the pressure, so an open wall fixes the pressure level and the nodal
  pressure pin becomes **derived**: the solver pins one pressure dof iff no wall is
  `:open`. Ill-posed open configurations (all four walls open; a rigid translation left
  admissible because both walls of a pair are open) are refused with an actionable
  message, the net-flux compatibility check is skipped for open walls, `:schur_cg`/
  `:lagged` are refused there, and the per-step Newton path refuses per-wall boundary
  data instead of silently ignoring it.
- `examples/channel_flow_2d.jl` and guide section 1.10: the regional-channel
  recipe, as a runnable card combining a prescribed normal-velocity inflow, no-slip
  channel walls and an `:open` outflow carrying the exact traction, checked against
  plane Poiseuille. Gate G264 also runs the body-force-driven channel and the
  free-slip outflow variant.
- `Params.rho_multiplier`, the density hook a low-density sticky-air layer needs.
- A physics revision marker (`src/physics/revision.jl`): a checkpoint written under a
  different revision is refused at restart, and a key-less checkpoint is resumed with a
  warning that names what the revision changed.
- `corotation_guard` and `regime_report` keywords, plus `MAXWELL_COROTATION_BOUND`, which
  report how far a run sits from the linearized rotation's validity band and what viscosity
  contrast the effective closure produces.
- The geometry and mapping layer: `AbstractGeometry` with the identity-mapped `CartesianBox`,
  the validation maps `AffineBox` and `CurvedBox`, and the 2-D polar `PolarAnnulus`; mapped
  Stokes and energy assembly, mapped diagnostics, transfer and AMR routing, and a geometry
  identity recorded in the checkpoint config (a checkpoint written under one geometry is
  refused under another). The box card keeps its historical arithmetic bit for bit.
- The 2-D polar annulus as a second production geometry: `geom = :annulus` with
  `annulus_R0`, `annulus_R1`, `annulus_Phi` and `annulus_seam` (the `:wall` wedge or cut
  ring, or the `:periodic` closed ring), the radial log/internally-heated conduction base
  state, the per-wall Nusselt normalisation, the solid-body-rotation gauge on the free-slip
  ring, and curved-wall `:free`/`:rigid`/`:open` conditions in the wall frame.
- `examples/annulus_benchmark.jl` and the published isoviscous `Ra = 1e5` annulus benchmark
  of Davies et al. (2022) and the ASPECT documentation, with its documented steady-state
  criterion and steady-relaxation mode; the validation pages report the ladder, the observed
  order and the GCI.
- The finite/positive input guards: NaN/Inf loads and viscosity are refused at the assembly
  entry points, the driver entry and the per-step entry; `p >= 2` is enforced in the space
  constructor with a corrected message; `dt0 > 0`, `dtmax >= dt0` and `tstop > 0` are
  validated before any work; and the restart guard compares the checkpoint's geometry.
- `benchmarks/results/`: the archived benchmark-evidence campaign — one provenance record per
  quoted number (command, input card and hash, resolution, environment and log SHA-256), the
  compact logs, and `summary.md`/`summary.csv` with the observed order, Richardson value and
  GCI. It covers the Blankenbach 1a/1b/1c/2a ladders, Tosi case 1, the annulus ladder and the
  full-suite totals.
- The licensing and availability files: `NOTICE` with the per-directory licence split,
  `aspect_runs/realistic/LICENSE` (GPL-2.0-or-later for the ASPECT plugin),
  `examples/data/LICENSE` (CC0-1.0 for the data and the benchmark records) and
  `docs/paper/availability.md` (ready-to-paste code and data availability statements per
  journal policy, linked from the documentation map); `CITATION.cff` carries the same facts.
  The launch scripts and examples take `QUAST_ROOT`, `QUAST_JULIA` and `QUAST_OUT` instead of
  hard-coded machine paths.

### Changed

- `examples/benchmark_cases.jl`: the Tosi cases now default to `ra = 100 / eta0` (with
  `eta0 = 0.1`, `Ra = 1000`) instead of `10 / eta0`. The shipped command runs the benchmark's
  equivalent Rayleigh number `Ra_eff = Ra*eta0*eta_ref = 100` and reproduces the published
  state (`Nu_top = 3.4216`); the comment block carries the derivation.
- The validation pages now state what the evidence supports: the annulus ladder reports the
  measured observed order and GCI (1.690 / 0.462 % on `Nu_T`, 1.594 / 0.597 % on `Nu_B`) and
  says the +0.20 % ASPECT deviation is inside the run's own uncertainty rather than an
  accuracy claim; the Blankenbach table cites the archived runs and gives the observed
  order/GCI where one is derivable (1a 1.999 / 0.083 %, 1b 1.652 / 0.560 %, 2a's
  uniform-card study 2.88 %, and none for 1c); the Tosi reference column is labelled as the
  YACC column of Table 2 and the medians are given separately; the two-code spread is
  presented as a spread, with the total comparison uncertainty (~0.5–0.7 %) and the list of
  features that are verified but not validated stated explicitly.
- The guide gains a section on the annulus geometry and the benchmark mode, and the geometry
  keywords; the architecture page is regenerated from the tree (six layers, current file and
  line counts, include order, the geometry layer, the dependency direction and the
  curved-wall part of the boundary-condition map).
- The suite counts are taken from the one committed full-suite record, `test/README.md`
  (207 gate files at that revision); the top-level pages now link that record
  instead of repeating its totals.
- The public documentation no longer cites the untracked engineering record. The only
  pointer left is the documentation-map row that says the record is maintainer material and
  is not tracked; this restates the reference strip of the code, test and benchmark comments
  in the documentation set.
- The Maxwell stress update is deviatoric and co-rotational: the strain rate is projected
  onto its deviatoric part, the old stress is rotated with `dt (W tau - tau W)` before the
  backward-Euler relaxation, and the two changes together move the stress fixed point from
  `2 eta ehat` to `2 eta ehat + tau_M (W tau - tau W)`. A `shear_modulus > 0` run started
  from a checkpoint written before this change is refused by the physics revision guard.
- The `:both` AMR indicator adds the two fields after normalizing each by its own total;
  it used to be a plain sum, which the velocity term dominated by orders of magnitude.
- The user documentation was rewritten in both languages rather than translated, and the
  internal layer labels were removed from every page, comment and gate header. The set is
  now organized by question, one owner per fact, with the same hierarchy in both languages.
- The benchmark drivers now start from ASPECT's own initial fields, which are close to the
  steady state, and take `CASE_CFL` from the cards (`5.0` for the Blankenbach cases).

### Removed

- The steady-state Newton solver: `newton.jl`, `dp_steady.jl`, `tosi_steady.jl`,
  `steady_entry.jl`, the `steady_newton` keyword and the `steady` field of the returned
  state. The solver time-steps; steady state is reached, and detected, by continuing the
  transient, which is what ASPECT and CitcomS do as well.
- The classic AMR policy. `amr_policy` (and with it `:classic` and the
  `:threshold` dispatch), `amr_cycle!` (`src/dgquad.jl`),
  `amr_cycle_hysteresis!` (`src/amr_advanced.jl`), the DG prototype that shared
  `dgquad.jl`, and the classic-only keywords `amr_strategy`, `marking`,
  `refine_thresh`, `coarsen_thresh` and `coarsen_theta_tol` are gone. The
  balanced policy (`amr_cycle_balanced!`) is the only adaptive policy, and
  `run_semquad_simulation`'s `initial_refine` now runs it as well, so a run with
  the old defaults is bit-for-bit unchanged. Checkpoints keep the
  `amr_policy = "balanced"` config key so files written before the removal still
  match the restart guard.
- Sixteen one-off launcher scripts under `scripts/`, superseded by `run_benchmarks.sh`.
- Five Blankenbach 2b example variants (`blankenbach_2b{,_time,_stretch,_wall,_cbf_ev}.jl`),
  superseded by `benchmark_cases.jl`, and `examples/tosi_case5a_cycle.jl`, which the
  ordinary driver reproduces.

### Fixed

- The velocity-based AMR indicator threw at its first adaptation cycle (it read a field the
  pass never received), so every `:velocity` and `:both` run stopped there.
- The benchmark driver passed a full temperature as the anomaly when a case had no ASCII
  field, which drove the Tosi cases into a violent startup.
- The benchmark driver's diagnostics used the mesh from before an adaptation pass, so a
  wall-refined run printed a Nusselt number unrelated to the state.
- The wall rule was silently clipped when the tree depth equalled the interior level, so a
  "wall-refined" run was a uniform mesh.
- The limit-cycle analysis called `minmax` with a splatted slice and crashed after a case
  had finished; the trajectory is now written to a CSV as well.
- The energy step's entropy viscosity lives in `physics/` with the assembly that uses it,
  and the driver's per-step diagnostics row, the run configuration and the restart guard
  each have their own file.

## [0.1.0] - 2026-11-13

### Added

- The solver: Q_p velocity and Q_{p-1} pressure on Gauss-Legendre-Lobatto nodes over a
  quadtree kept 2:1 balanced, exact hanging-node constraints, variable-step BDF2 time
  stepping, entropy viscosity, and a wall strip held at a minimum level.
- The physics stack: composite diffusion-dislocation rheology with the isostress rule,
  depth-dependent Drucker-Prager yielding with strain weakening, phase transitions with
  per-transition latent heat, internal heating, an Adams-Williamson or Murnaghan reference
  state, and the Boussinesq or anelastic mass form.
- Two linear paths behind one `linear` switch: sparse direct factorization with a diagonal
  shift ladder, and matrix-free geometric multigrid with a w-BFBT pressure preconditioner.
  `linear = :auto` selects the multigrid at 20 000 saddle dofs or more at any contrast, and
  at 2 000 or more when the sampled viscosity contrast is at most 100; otherwise it selects
  the direct path and retries a failed multigrid solve there.
- The adaptive policy `amr_policy = :balanced`: Dörfler marking, forward coarsening with
  budget exchange, a hysteresis cooldown, a 2:1 coarsening gate, and the wall rule, with
  `:classic` kept as the historical policy.
- The gate suite of about 220 gate files and 133 600 assertions, run by
  `test/runtests.jl` or `test/run_gates.jl`, and the CI workflow that runs the gates
  expected to pass.
- The validation record, covering Blankenbach 2b, the blob digest, Tosi Cases 1 and 5a and
  the ASPECT constitutive card, and the ASPECT comparison kit in `aspect_runs/realistic/`:
  the `.prm` inputs, the small C++ plugin for ASPECT 2.5, and the analysis scripts.
- The user documentation: README, quickstart, guide, examples, validation, FAQ, and the
  private engineering record kept with the development repository.

### Changed

- The repository is a standard Julia package at the root, so every command uses
  `--project=.`. The package is named `QuaST` (was `MantleSEM` under `julia/`); its UUID is
  unchanged.
- The three monolithic solver files were split into `src/stokes/`, `src/mg/` and
  `src/driver/`. Every chunk is a byte-contiguous slice of the original file, and
  concatenating the chunks in include order reproduces it exactly.
- The Nusselt convention is documented as the code returns it:
  `Nu_top = (1 + H/2) - <dtheta/dy>_top`, which is 6 at the top and -4 at the bottom at the
  conductive state for `H = 10`.

### Fixed

- The checkpoint writer creates the parent directory, so `blankenbach_2b.jl` and
  `blankenbach_2b_wall.jl` no longer fail with an HDF5 error at step 250 or 500 on a first
  run from a clean checkout.
- The Blankenbach 2b wall record: the level-4 family span is 0.22 percent (was stated as
  0.04), and the pre-`266a656` level-3 rows are kept as a labelled historical row.
- Source comments that named note files by old paths were repointed at the volumes of the
  engineering record that absorbed them.

### Removed

- Eight files that no longer had a consumer: `dg2d.jl`, `interp.jl`, `newton.jl`,
  `production.jl`, `semquad_coupled.jl`, `semquad_saturation.jl`, `semquad_vtk.jl`
  and `trust_region.jl`, with the eight gates that pinned only them. None was on
  the solver path; the development repository keeps their history.

### Removed (second pass)

- The uniform structured-mesh solver this code was originally written around:
  `assembly.jl`, `timestep.jl`, `direct.jl`, `mesh.jl`, `bcs.jl`, `projection.jl`,
  `psi_stokes.jl`, `streamfunction.jl`, `rt.jl`, `rt1.jl`, `dg1d.jl`, `mg.jl`,
  `newton_solver.jl`, `refstate.jl`, the uniform-mesh `cbf.jl` and `io.jl`, the
  uniform-mesh diagnostics at the end of `physics.jl`, six examples that drove it,
  and the 31 gates that pinned it. The quadtree solver is unchanged: the ten-step
  production case reproduces `Nu_top = 5.999881`, `leaves = 2644`, `N = 11233`
  bit for bit after the removal, and the suite is 132,886 passing with no failure.

### Removed (third pass)

- The goal-oriented (DWR) AMR kernel `src/amr_dwr.jl` and the seventeen gates that
  pinned it. Nothing on the production path called it. The one function it carried
  that is still used, `assemble_semquad_velocity_mass`, moved verbatim to
  `src/semquad.jl`; `return_system` and `assemble_only` stay because the Newton and
  multigrid stack depends on them.

### Removed (fourth pass)

- `src/physics/rheology.jl`, the SI-unit ASPECT material model the uniform-mesh
  solver used. One function survived and moved to `physics/eta.jl`: `spd_factor`,
  the SPD stabilisation factor of the visco-plastic Jacobian, which the
  variable-viscosity assembly calls.
- The 110 exported names that bound nothing in the package. `export` of a missing
  name is legal Julia, so the whole surface of the earlier structured-grid layer (`Mesh`, `make_mesh`, `DG1D`,
  `rt0`, the psi-omega spaces, `run_simulation`) was still advertised to users and
  failed only when they touched it. The export list is now generated from what the
  module actually defines: 309 names to 199.
- Three ASCII initial conditions (`data/initial_temperature_case{1b,1c,2a}.txt`)
  whose only reader was a deleted gate, and `aspect_runs/realistic/compare.py`,
  superseded by `compare_E.py`. The initial conditions came back later, in
  `examples/data/`, as the benchmark drivers' starting fields.

### Fixed

- `t_g203`'s cost assertion timed a 200 microsecond loop 20 times, so the ratio
  moved between 1.16 and 1.55 on identical code. Both arms are warmed up and timed
  over 200 repetitions now; the 1.5x bound is unchanged.
