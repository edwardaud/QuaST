<p align="right"><a href="../en/reference-config.md">English</a> · <a href="../zh/reference-config.md">中文</a></p>

# Configuration, schemas, and outputs reference

- **Type:** Reference
- **Audience:** Users looking up exact `Params` fields, `run_semquad_simulation` keywords, boundary contracts, TOML/HDF5 schemas, output columns, and `CASE_*` environment variables.
- **Prerequisites:** Basic familiarity with Julia keyword arguments.
- **Outcome:** Complete specification of every input knob, refused configuration, and output format in QuaST 0.2.0.

---

## `Params` fields

All fields are passed as keywords to `Params(...)`. Formulas for each physics parameter live in the [governing equations reference](reference-equations.md).

### Buoyancy, heating, and reference state

| Field | Default | Meaning |
|---|---|---|
| `Ra`, `H` | `1e4`, `0.0` | Rayleigh number (anchored to `eta_ref`) and volumetric internal heating. |
| `H_half_life` | `Inf` | Radiogenic decay half-life in nondimensional time (`Inf` = constant). |
| `H_fun`, `k_fun`, `G_fun` | `nothing` | Optional spatially/thermally/time-varying closures for `H(x,y[,t])`, `k(x,y[,T])`, `G(x,y)`. |
| `Di`, `heating_adiabatic`, `heating_dissipation` | `0.0`, `false`, `false` | Dissipation number and adiabatic / viscous-dissipation switches. |
| `refstate` | `nothing` | `SemRefState(...)` (`:analytic`, `:adams_williamson`, `:murnaghan`, or `:table`). |
| `rho_heating`, `rho_cp`, `rho_ref_weight` | `false`, `false`, `false` | Density-weighted heating and energy mass/advection weighting. |
| `compress_p`, `compress_gamma`, `deviatoric` | `false`, `1.0`, `false` | Anelastic pressure compressibility term and 3-D deviatoric strain projection. |
| `latent_L`, `latent_mode` | `0.0`, `:global` | Historical global latent coefficient vs physically signed `:per_phase`. |
| `comp_B`, `deta_C` | `0.0`, `1.0` | Single-field compositional buoyancy ratio and viscosity factor (`deta_C^C`). |

### Rheology, yielding, viscoelasticity, and grain size

| Field | Default | Meaning |
|---|---|---|
| `eta_law` | `:const` | `:expT`, `:expTz`, `:arrhenius`, `:composite`, `:tosi` (`:const` is rejected by `run_semquad_simulation` unless `material_model` or ALE free surface is active; use `:expT, deta_T = 1.0`). |
| `deta_T`, `eta_b`, `eta_c`, `eta_E`, `eta_T0`, `eta_const` | `1.0`, `0`, `0`, `0`, `0`, `1.0` | Parameters of `:expT`, `:expTz`, `:arrhenius`, and `:const`. |
| `comp_Ad`, `comp_Ed`, `comp_Vd`, `comp_As`, `comp_Es`, `comp_Vs` | all `0.0` | `:composite` diffusion and dislocation prefactors, activation energies/volumes. |
| `comp_n`, `comp_Tcut`, `comp_eps_min`, `comp_rule` | `3.0`, `0.0`, `1e-12`, `:isostress` | Dislocation exponent, temperature/strain-rate floors, `:isostress` vs `:isostrain`. |
| `peierls_A`, `peierls_E`, `peierls_V`, `peierls_sigma`, `peierls_p`, `peierls_q`, `peierls_n` | `0.0`, `0.0`, `0.0`, `1.0`, `0.5`, `1.0`, `2.0` | Peierls exponential creep branch inside `:composite` (`peierls_A > 0` activates). |
| `tosi` | `nothing` | `TosiLaw(...)` struct for `eta_law = :tosi`. |
| `eta_min`, `eta_max`, `eta_soft`, `eta_ref` | `-Inf`, `Inf`, `0.0`, `1.0` | Absolute viscosity bounds (applied before `/ eta_ref`), smooth-floor width, and Ra reference viscosity. |
| `eta_multiplier`, `rho_multiplier` | `nothing` | Multiplicative `(x, y)` or `(x, y, t)` hooks (weak zones, sticky air). |
| `yield_c`, `yield_phi`, `yield_taumax`, `yield_c_grad`, `yield_mu_grad`, `yield_tensile` | `Inf`, `0.0`, `Inf`, `0.0`, `0.0`, `Inf` | Depth-dependent Drucker–Prager yield surface and Rankine/Griffith tensile cutoff (also on `MaterialSpec`). |
| `yield_eps_min`, `yield_damper` | `1e-30`, `0.0` | Plastic strain-rate floor and viscous damper. |
| `weak_f`, `weak_eps_ref`, `weak_heal_time`, `weak_mode` | `1.0`, `0.0`, `Inf`, `:rate` | Strain-weakening residual factor, reference plastic strain, healing time, `:rate`/`:linear`. |
| `shear_modulus`, `maxwell_corotation`, `maxwell_vep`, `maxwell_corot_load` | `0.0`, `:linear`, `:split`, `false` | Elastic modulus `G`, `:linear` vs `:exact` co-rotation, `:split` vs `:return_mapping` VEP, co-rotated elastic load. |
| `grain_m`, `grain_p`, `grain_k`, `grain_E`, `grain_V`, `grain_recryst`, `grain_min`, `grain_max`, `grain_d0` | `0`, `3`, `0`, `0`, `0`, `0`, `1e-3`, `1e2`, `1.0` | Paleowattmeter grain-size evolution and diffusion-creep sensitivity `(d / d0)^m`. |
| `eta_custom` | `nothing` | Custom viscosity closure `(x, y, T, ed, p)` consumed by the discrete adjoint (`eta_law = :custom`); not read by the forward `Params` viscosity dispatch. |
| `supg`, `div_penalty` | `0.0`, `0.0` | Stored legacy fields not read by the solver. |

### Boundary conditions on `Params`

Walls are always ordered `(xminus, xplus, yminus, yplus)` — on `PolarAnnulus` / `FreeSurfaceAnnulus` / `AxisymmetricShell`, index 1 is the inner circle (`R0`), index 2 is the outer circle (`R1`), and indices 3–4 are the angular boundaries (or periodic seam).

| Field | Default | Accepted on / Meaning |
|---|---|---|
| `bc` | `:free` | Global velocity BC: `:free` or `:rigid`. |
| `wall_bc` | `(:same, :same, :same, :same)` | Per-wall override: `:same`, `:free`, `:rigid`, or `:open`. |
| `wall_u` | 4×`nothing` | Tangential velocity `(x,y[,t])`; `:rigid` walls only. |
| `wall_un` | 4×`nothing` | Normal velocity `(x,y[,t])`; `:free` or `:rigid` walls (positive coordinate direction on box, `u . n` on mapped). |
| `wall_t` | 4×`nothing` | Tangential total Cauchy traction `(x,y[,t])`; `:free` or `:open` walls. |
| `wall_tn` | 4×`nothing` | Normal total Cauchy traction `(x,y[,t])`; `:open` walls only (`-p0` on top/`xplus`, `+p0` on bottom/`xminus` for dynamic pressure `p0`). |
| `top_thermal`, `bot_thermal` | `:fixed`, `:fixed` | Top/outer and bottom/inner thermal BC: `:fixed`, `:flux`, or `:robin`. |
| `Twall_top`, `Twall_bot` | `0.0`, `1.0` | Dirichlet / Robin reference wall temperatures. |
| `qwall_top`, `qwall_bot`, `robin_alpha_top`, `robin_alpha_bot` | all `0.0` | Outward normal heat flux `-dT/dn` and Robin heat-transfer coefficients (`>= 0`). |
| `side_thermal`, `Twall_left`, `Twall_right` | `:insulating`, `0.0`, `0.0` | Side-wall thermal BC (`:insulating` or `:fixed`; `:fixed` refused on periodic rings). |

**Corner precedence:** `(xminus, xplus, yminus, yplus)` — later Dirichlet writes overwrite earlier ones, so top/bottom rigid lids own horizontal corner velocities.

**Pressure, rotation & translation gauges:** The solver pins one pressure DOF (`LAST_SEMSTOKES_PRESSURE_GAUGE[] == :pin`) if and only if zero physical walls are `:open`; any `:open` wall removes the pin (`:none`). Curved free-slip rings automatically engage `LAST_SEMSTOKES_ROTATION_GAUGE[] == :rotation` (refusing nonzero net torque); horizontally periodic boxes (`seam = :periodic_x`) with free-slip/open top and bottom engage `LAST_SEMSTOKES_ROTATION_GAUGE[] == :x_translation` (refusing nonzero net horizontal force).

---

## `run_semquad_simulation` keywords

### Geometry, space, and time stepping

| Keyword | Default | Meaning |
|---|---|---|
| `p`, `pressure` | `2`, `:continuous` | Velocity order `Q_p` (`p >= 2`); pressure `:continuous` (`Q_{p-1}`) or `:discontinuous` (`SemDGP` `P_{-(p-1)}`). |
| `geom` | `CartesianBox(qt)` | `AbstractGeometry` instance, `:annulus`, or `:axisymmetric_shell`. |
| `annulus_R0`, `annulus_R1`, `annulus_Phi`, `annulus_seam` | `1.22`, `2.22`, `pi/2`, `:wall` | Annulus builder knobs when `geom = :annulus` (`R1 - R0` must equal 1). |
| `axisym_phi_min`, `axisym_phi_max` | `-pi/2`, `pi/2` | Latitude bounds in `(-pi/2, pi/2)` or `[-pi/2, pi/2]` when `geom = :axisymmetric_shell`. |
| `annulus_ic`, `theta_ic` | `:none`, `nothing` | `:firedrake`/`:aspect` annular IC, or `(x, y)` perturbation re-sampled after `initial_refine`. |
| `maxsteps`, `tstop`, `dt0`, `dtmax`, `dtmin`, `dt_growth` | `10000`, `1e-3`, `1e-4`, `Inf`, `1e-14`, `1.05` | Step count, stop time (`Inf` = stop on `maxsteps`), initial/bounded time step and growth cap. |
| `cfl`, `cfl_tol` | `0.0`, `Inf` | Adaptive CFL step (`0` = fixed `dt0`) and wall-CFL abort guard. |
| `steady_tol`, `steady_window`, `tmin`, `steady_vrms` | `Inf`, `5`, `0.0`, `false` | Steady-state stopping criterion and optional `Vrms` check. |
| `tavg_start` | `Inf` | Start time for running statistics returned in `res.avg`. |

### Nonlinear, linear, energy, and threading controls

| Keyword | Default | Meaning |
|---|---|---|
| `pic_mode`, `maxpic`, `pic_tol`, `pic_relax`, `anderson_m` | `:picard`, `1`, `1e-6`, `1.0`, `5` | `:picard`, `:anderson` (Walker–Ni QR Type-II), or matrix-free `:newton` (Newton–Krylov + GMG/direct, incl. Newton–FSSA). |
| `pic_adapt`, `pic_relax_min`, `pic_eta_relax`, `pic_u_relax`, `pic_div_window`, `pic_div_factor` | `false`, `0.05`, `1.0`, `1.0`, `0`, `10.0` | Picard globalization and divergence guard. |
| `pic_reject`, `pic_reject_clamp`, `pic_reject_res`, `pic_reject_max`, `pic_diag` | `false`, `0.25`, `10.0`, `4`, `false` | Trial-state rejection and diagnostic logging (`current_context().pic_diag[]`). |
| `newton_maxit`, `newton_krylov`, `newton_restart`, `newton_ls`, `newton_geo_safety` | `15`, `80`, `30`, `8`, `0.0` | Damped Newton–Krylov parameters. |
| `linear`, `stokes_tol`, `stokes_scaling` | `:auto`, `Inf`, `:none` | `:auto`, `:direct`, `:mg` (`:schur_cg`/`:lagged` closed-boundary box & mapped geometries; no `:open` walls); residual gate; `:equilibrated` direct scaling. |
| `mg_operator`, `mg_vel_solver`, `mg_smoother`, `mg_smoothing`, `mg_omega`, `mg_pressure_eta_tol`, `mg_tol` | `:matrixfree`, `:vcycle`, `:auto`, `:auto`, `nothing`, `1.0`, `1e-10` | Multigrid velocity/pressure preconditioner controls. `mg_vel_solver` accepts `:vcycle \| :cg \| :gmres` (`:gmres` handles nonsymmetric `K + Kgeo` / `K + Kgeo'` velocity blocks; adjoints also accept `:auto`). `mg_smoother` accepts `:auto \| :jacobi \| :sgs \| :vanka` (`:auto` picks `:jacobi` on boxes and low-contrast mapped meshes, and `:vanka` on mapped curved domains with `p >= 4` or viscosity contrast `>= 1e3`). Standalone coupled `(u_K, p_K)` saddle smoothing uses `make_semquad_vanka` / `semquad_vanka_smooth!`. |
| `mg_threads`, `assemble_threads`, `tracer_threads`, `dg_threads` | all `1` | Deterministic single-node thread counts (`:auto` sets `mg_threads = min(8, Threads.nthreads())`). |
| `context` | `nothing` | Optional `SolverContext()` isolating all caches/counters for concurrent `Threads.@spawn` runs. |
| `advection`, `ev`, `ev_cmax`, `ev_alpha`, `mass_form` | `:galerkin`, `0.0`, `0.052`, `2`, `:anelastic` | Energy advection (`:galerkin`, `:skew`, `:conservative`), entropy viscosity, and mass form (`:anelastic`/`:boussinesq`). |

### AMR, physics modules, diagnostics, and checkpoints

| Keyword | Default | Meaning |
|---|---|---|
| `amr_every`, `amr_passes`, `refine_frac`, `coarsen_frac` | `0`, `1`, `0.2`, `0.0` | Balanced AMR cadence, passes per cycle, and Dörfler fractions. |
| `amr_indicator`, `amr_weights` | `:theta`, `nothing` | `:theta`, `:velocity`, `:both`, or weighted `:composite` (`(theta=..., velocity=..., composition=..., plastic=..., phase=..., free_surface=...)`). |
| `max_level`, `max_leaves`, `wall_min_level`, `wall_strip` | `typemax`, `typemax`, `0`, `0.1` | Hard depth/leaf budgets and wall-strip minimum refinement level. |
| `amr_hysteresis`, `amr_coarsen_gate`, `amr_cap_aware`, `symmetry`, `transfer_mode`, `initial_refine` | `1`, `true`, `false`, `:none`, `:nodal`, `0` | Cooldown, 2:1 coarsening gate, opt-in max-level progress fallback, `:x` mirror (box only), `:nodal`/`:l2`, initial cycles. |
| `phases`, `latent_scheme`, `weak_chi0`, `weak_ev`, `weak_ev_cmax` | `[]`, `:implicit`, `0.0`, `0.0`, `0.052` | Phase-transition vector, latent evaluation scheme, initial weakening field, and entropy-viscosity stabilization for the CG strain-weakening transport solver (one of the six CG transport solvers with energy, composition-EV, Maxwell stress, grain size, and two-phase porosity/volatile; all six support open-wall conservative/skew fluxes and two-mesh ALE). |
| `maxwell_advection`, `maxwell_ev`, `maxwell_ev_cmax`, `maxwell_kappa` | `:none`, `0.5`, `0.052`, `0.0` | Operator-split Eulerian Maxwell stress advection (`:none`, `:cn`, `:be`, `:bdf2`) with optional entropy viscosity and isotropic diffusion (no-op when `shear_modulus == 0` and `G_fun === nothing`). |
| `material_model` | `nothing` | Multi-lithology `MaterialModel` (supports 2-D `ThermoTable`, variable `k`/`H`/`G`, yielding). |
| `tracers`, `tracer_scheme`, `tracer_projection`, `tracer_clamp`, `tracer_min_per_leaf`, `tracer_max_per_leaf`, `tracer_substeps`, `comp_B_fields`, `deta_C_fields`, `tracer_history_weak`, `tracer_history_stress` | `nothing`, `:rk2`, `:lumped`, `nothing`, `0`, `0`, `1`, `nothing`, `nothing`, `false`, `false` | Lagrangian PIC tracers and particle-borne history controls. |
| `dg_fields`, `dg_cfl`, `dg_limit`, `comp_ev_fields`, `comp_ev_c`, `comp_ev_cmax`, `comp_kappa`, `comp_ev_clamp` | `nothing`, `0.5`, `true`, `nothing`, `0.5`, `0.052`, `0.0`, `(0,1)` | Eulerian DG-SEM or CG-EV composition controls (mutually exclusive with `tracers`). |
| `fs_top`, `fs_bot`, `fs_theta`, `fs_gamma_top`, `fs_gamma_bot`, `fs_kappa_surf`, `fs_scheme`, `fs_load_top`, `fs_load_bot`, `fs_surface_process`, `fs_ale_smoothing`, `fs_ale_stiff_wall` | `true`, `false`, `1.0`, `0.0`, `0.0`, `0.0`, `:kinematic`, `nothing`×5 | ALE free-surface FSSA, surface processes, loads, and harmonic/weighted-Laplace smoothing. |
| `grain_d0_field`, `grain_adv_scheme`, `grain_ev`, `grain_kappa` | `nothing`, `:cn`, `0.5`, `0.0` | Microphysical grain-size initial field and transport controls (`grain_adv_scheme`: `:cn`, `:be`, or `:bdf2`). |
| `melting_model`, `melting_scales`, `melting_X_H2O`, `core_cooling` | `nothing`, `nothing`, `0.0`, `nothing` | Katz (2003) partial melting (on tracers `"depletion"`/`"porosity"` or coupled to Eulerian `two_phase`) and 1-D `CoreCoolingModel`. |
| `two_phase`, `porosity0`, `volatile0` | `nothing`, `nothing`, `nothing` | Transient coupled two-phase Darcy–Stokes `TwoPhaseModel` (`:coupled` or `:split`), initial porosity vector/closure, and optional bulk volatile (`X_H2O`) field. |
| `nu_cbf`, `extdiag`, `nu_undefined`, `corotation_guard`, `regime_report`, `eta_ref_scale`, `profile_steps`, `callback`, `verbose` | `false`, `false`, `:refuse`, `true`, `true`, `nothing`, `false`, `nothing`, `false` | Optional history columns, undefined-Nu handling (`:refuse`/`:nan`), Maxwell/`eta_ref` reports, profiling, per-step hook. |
| `restart_from`, `restart_physics`, `checkpoint_path`, `checkpoint_every`, `checkpoint_meta` | `""`, `:refuse`, `""`, `0`, empty | HDF5 checkpointing and restart guard (`:refuse` vs `:allow`). |

---

## Validation refusals

QuaST fails fast with an `ArgumentError` rather than silently ignoring invalid combinations:

- **Boundaries:** `bc = :open`, all physical walls `:open` (four walls on closed boxes, two on `:periodic_x` / `:periodic`), both x-walls or both y-walls `:open` on closed boxes (unless `allow_open_pair = true` is paired with active dual free-surface FSSA `fs_gamma_top > 0 || fs_gamma_bot > 0`), `wall_u` on `:free`/`:open`, `wall_un` on `:open`, `wall_t` on `:rigid`, `wall_tn` on `:free`/`:rigid`, any non-`nothing` wall closure on a periodic seam, nonzero net normal flux on a closed boundary, nonzero net horizontal force under `:x_translation` gauge, `:schur_cg`/`:lagged` with any `:open` wall or TALA/ALA `compress_block`, or `pc_dirichlet_walls`/`pf_dirichlet_walls` targeting periodic seams, polar symmetry axes, or overlapping physical-wall aliases.
- **Geometries:** `R1 - R0 != 1` on `PolarAnnulus`/`FreeSurfaceAnnulus`/`AxisymmetricShell`; mismatched tree/geometry `seam`; `side_thermal = :fixed` on periodic rings or `:periodic_x` boxes; `symmetry = :x` on mapped geometries; `fs_top`/`fs_bot` without `:open` on the active wall; dual free surfaces (`fs_top = true, fs_bot = true`) without positive FSSA stabilization; non-positive `R_obs <= 0` in `semquad_gravity_geoid` (uplifted `FreeSurfaceAnnulus` at default `R_obs = R1` and arbitrary `R_obs > 0` are handled via exact interior/exterior cylindrical multipoles).
- **Physics & composition:** `tracers`, `dg_fields`, and `comp_ev_fields` combined together; `MaterialModel` with `ThermoTable` combined with explicit `phases`, `latent_L`, `MaterialSpec.B`, or `comp_B`; `eta_law = :tosi` combined with Drucker–Prager yielding or `maxpic > 1` (standalone `Params` with `eta_law = :composite` supports Drucker–Prager/tensile yielding, weakening, Peierls creep, and grain-size damage whenever `eta_min` is finite); `melting_model` without `melting_scales` (and without tracer `"depletion"`/`"porosity"` channels unless `two_phase` is active); `two_phase` with `pic_mode = :newton` (`:picard` and `:anderson` are both supported), overlapping `pc_dirichlet_walls`/`pf_dirichlet_walls`, or `TwoPhaseModel(mode = :coupled)` combined with `linear in (:schur_cg, :lagged)` (`:direct`, `:mg` zero-sparse-`K` GMG + 2×2 Schur FGMRES, and `:auto` are supported), `pressure = :discontinuous` paired with non-empty `pc_dirichlet_walls` (`Q_p / Q_{p-1}(p_f) / P_{-(p-1)}(p_c)` with `pf_dirichlet_walls` is supported), or non-empty `pc_dirichlet_walls` on a closed domain with no `:open` wall (use `pf_dirichlet_walls` for permeable melt extraction on closed solid domains; both Boussinesq and compressible anelastic `mass_form = :anelastic` ALA are supported); `tracer_history_stress = true` combined with `maxwell_advection != :none` (with `shear_modulus == 0` and `G_fun === nothing`, `maxwell_advection != :none` is a no-op); `MaterialSpec` with `eta_min <= 0` (unless `-Inf`), `eta_max <= 0`, `eta_const <= 0`, or `eta_min > eta_max`; duplicate `modes` in `semquad_gravity_geoid`; `core_cooling` with `bot_thermal != :fixed`; `SemDGP` with `mg_pressure_mode = :stiffness` or `mg_pressure_precond = :pcd`; `linear = :mg` with `dp_u != nothing` or nonsymmetric `deviatoric = true` + `geo_u != nothing` + `mg_vel_solver = :cg` (use `mg_vel_solver = :gmres` or `:vcycle`).
- **Discrete adjoints & inversion:** `_validate_adjoint_physics` refuses moving-mesh ALE free-surface evolution, `weak_ev > 0`, and bare `make_elastic` / `dissipation_fun` callbacks without `make_elastic_adj` / `make_dissipation_adj`. Supported modes include `advection = :galerkin | :skew | :conservative`, `H_half_life`, time-dependent `(x, y, t)` closures (`wall_*`, `eta_custom`), smooth viscosity floor (`eta_soft > 0`), `latent_scheme = :lagged | :implicit`, entropy viscosity (`ev > 0`, `ev_alpha = 1 | 2`), 4-block strain weakening (`weak_active(pr)`), Maxwell viscoelasticity (`:split`) and VEP return-mapping (`:return_mapping`, including irreversible dissipation and `SemDGP`), frozen-field composition (`comp_B != 0`, `deta_C != 1`) and grain size (`grain_m > 0`), custom buoyancy `make_buoy` paired with `make_buoy_for_pr`, Revolve checkpointed transient adjoints and L-BFGS initial-condition/parameter inversion, and `linear = :direct | :mg | :auto` (zero-sparse-`K` matrix-free MG transpose saddle). Calls omitting `deta_T_fun` on non-constant viscosity with `deta_C != 1` or `grain_m > 0`, omitting `trajectory.chi` or `txx/tyy/txy` when weakening or viscoelasticity is active, omitting `make_buoy_for_pr` for `:Ra`/`:H` sensitivity/inversion when `make_buoy !== nothing`, omitting `make_eta_for_pr` for `:H` inversion on temperature-dependent viscosity, or requesting `linear = :mg` with `mg_smoother = :sgs` or `mg_vel_solver = :cg` on nonsymmetric `K + Kgeo'` are explicitly refused.
- **Restart guard:** any mismatch in numerics/AMR/geometry/`physics_revision`; any mismatch in physics parameters unless `restart_physics = :allow`.

---

## Output structures and file formats

### Return `NamedTuple` of `run_semquad_simulation`

`theta`, `t`, `steps`, `history`, `history_extra`, `qt`, `ss`, `ux`, `uz`, `pv`, `avg`, `weak`, `chi`, `chi_prev`, `txx`, `tyy`, `txy`, `cooldown`, `tracers`, `comp`, `geom`, `dg_fields`, `grain_size`, `T_cmb`, `T_cmb_history`, `melt_extracted`, `porosity`, `volatile`, `ux_f`, `uz_f`, `p_c`, `p_f`.

### `history.csv` columns

18 fixed columns in order:
`1: t`, `2: dt`, `3: Nu_top`, `4: Nu_bot`, `5: Vrms`, `6: meanT`, `7: N`, `8: leaves`, `9: div_max`, `10: hmin`, `11: umax`, `12: cfl`, `13: closure`, `14: usrms_surf`, `15: umax_surf`, `16: W`, `17: U`, `18: balance`.

Optional columns appended in order (listed in `res.history_extra`):
`closure_nolatent` (active latent heat), `Nu_cbf_top`, `Nu_cbf_bot` (`nu_cbf = true`), `resid_A` (`extdiag = true`).

### Box frame files (written by `examples/case_realistic_2d.jl`)

| Path | Format |
|---|---|
| `frames/frame_NNNNN_T.bin` | `256 x 256` little-endian `Float64` full temperature (`x` fastest, NumPy `reshape(256, 256)` with `origin="lower"`). |
| `frames/frame_NNNNN_mesh.csv` | `level,x0,y0,h` per leaf (17 significant digits). |
| `frames/frame_NNNNN_{eta,speed}.bin` | Nodal `Float32` `log10(eta/eta_ref)` and speed at velocity nodes. |
| `frames/frame_NNNNN_nodes.bin` | Interleaved `(x, y)` `Float32` velocity node coordinates. |
| `frames/frame_meta.csv` | `frame,step,t,dt,N,leaves,nlev,Tmin,Tmax,Tmean,Nu_top,Nu_bot,Vrms,umax,eta_min,eta_max,eta_clip_frac,wall_s,ng`. |

### HDF5 checkpoint schema (`CHECKPOINT_FORMAT_VERSION = 2`)

- **Required datasets:** `leaves` (`3 x nleaves` `Int32`), `theta`, `theta_prev`, `ux`, `uz`, `pv`.
- **Optional datasets (written only when active):** `txx`/`tyy`/`txy`, `txx_prev`/`tyy_prev`/`txy_prev`, `ev`, `weak`/`weak_prev`, `cooldown_no_refine`/`cooldown_no_coarsen`, `tracer_x`/`tracer_y`/`tracer_w`/`tracer_C`/`tracer_names` (+ `tracer_chi`, `tracer_txx`/`tyy`/`txy`), `fs_xs`/`fs_top_h`/`fs_bot_h` (+ `fs_prev_top_h`/`fs_prev_bot_h` and `ux_prev_ale`/`uz_prev_ale` for exact 3-mesh BDF2 ALE restart), `dg_vals`/`dg_names`/`dg_bounds`, `comp_ev`/`comp_ev_prev`, `grain_size`/`grain_size_prev`, `porosity`/`porosity_prev`, `volatile`/`volatile_prev`, `melt_depletion`/`melt_depletion_prev`.
- **Root attributes:** `format_version` (`2`), `quast_version`, `t`, `dt`, `dt_prev`, `step`, `p`, `maxlevel`, `nx0`, `ny0`, `Lx`, `seam`, `cooldown_cycle`, `velocity_stale`, `config` (newline-separated `key=value`, including `physics_revision = 2` and `geometry`), optional `fs_*`, `T_cmb`, `q_cmb_prev`, `melt_extracted`, and user `meta`. Legacy v1 files without `format_version` load transparently.

### TOML card schema (`TOML_CARD_SCHEMA_VERSION = 1`)

Strict key-allowlisted sections (22 total) accepted by `parse_toml_card` / `load_toml_card` / `save_toml_card` / `run_toml_card`:
`[meta]`, `[geometry]`, `[mesh]`, `[scales]`, `[physics]`, `[rheology]`, `[tosi]`, `[refstate]`, `[[phases]]`, `[material_model]`, `[[materials]]`, `[free_surface]`, `[driver]`, `[amr]`, `[tracers]`, `[dg_fields]`, `[comp_ev]`, `[initial_condition]`, `[core_cooling]`, `[melting]`, `[two_phase]`, `[postprocess]` (grain-size parameters live inside `[rheology]` and `[driver]`).

- **Compiled math expressions (`parse_math_expr`):** `[physics]` accepts safe math expression strings for `eta_multiplier`, `rho_multiplier`, `k_fun`, `H_fun`, `G_fun`, and 4-element arrays for `wall_u`, `wall_un`, `wall_t`, `wall_tn` (`""` or `"none"` = `nothing`); `[initial_condition]` accepts expressions for `theta_expr`, `T_expr`, `porosity_expr`, `volatile_expr`, `grain_d0_expr`, and expression arrays `tracer_exprs`, `dg_exprs`, `comp_ev_exprs`. Expressions compile to zero-allocation thread-safe bytecode (`MathExpr2` / `MathExpr3`) without `Meta.parse` or `eval`. Allowed variables: `x`, `y` (plus `t` for 3-arg time-dependent hooks; `k_fun` and `G_fun` use spatial `(x, y)` expressions); constants: `pi`, `e`, `inf`; operators: `+`, `-`, `*`, `/`, `^`, `<`, `<=`, `>`, `>=` (including chained comparisons like `0.2 < x < 0.8`), `==`, `!=`, `&&`, `||`, `!`, `?:`; functions: `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2`, `sinh`, `cosh`, `tanh`, `exp`, `log`, `log10`, `sqrt`, `cbrt`, `abs`, `sign`, `floor`, `ceil`, `erf`, `erfc`, `heaviside`, `min`, `max`, `pow`, `mod`, `step`, `hypot`, `clamp`, `smoothstep`, `ifelse`. Source strings round-trip losslessly through `save_toml_card`.
- **Declarative postprocessing (`[postprocess]` / `PostprocessConfig`):** configures `output_dir`, `vtu_every`, `vtu_mode`, `vtu_encoding`, `xdmf_every`, `pvd`, `csv_history`, `depth_profile_every`, `depth_profile_nz`, `geodynamics_every`, and `write_final`. Built into a driver callback via `make_postprocess_callback` (used automatically by `run_toml_card`); quadrature-weighted depth profiles are computed directly by `semquad_depth_profile` and written by `write_depth_profile_csv` / `write_history_csv`.
- **Unified CLI (`scripts/quast.jl`):** provides `run <card.toml>` (`--out`, `--maxsteps`, `--tstop`, `--verbose`, `--quiet`), `validate <card.toml>`, `inspect <checkpoint.h5 | card.toml>`, and `export <checkpoint.h5> <out.vtu | out.xdmf>` (`--card`, `--mode`, `--ascii`; automatically writes companion `<stem>_dg.vtu` when `dg_fields` are present and `<stem>_tracers.vtp` when `tracers` are present).

### `examples/case_realistic_2d.jl` environment variables

| Variable | Default | Meaning |
|---|---|---|
| `CASE_OUT` | `out_julia/case_realistic` | Output directory (always set a fresh absolute path). |
| `CASE_STEPS`, `CASE_FRAME` | mode default, `5` | Absolute stop step and frame stride. |
| `CASE_LX`, `CASE_CX`, `CASE_CY` | `2.5`, `5`, `2` | Box width and base cells (`LX/CX = 1/CY` for square leaves). |
| `CASE_MAXLEV`, `CASE_MAXLEAVES` | `7`, `10000` | Depth and hard leaf caps. |
| `CASE_DT0`, `CASE_DTMAX`, `CASE_DTMIN` | `1e-6`, `5e-5`, `1e-9` | Adaptive step bounds. |
| `CASE_RA`, `CASE_ETA_REF`, `CASE_SHEAR_MODULUS` | `1e5`, `1.0`, off | Rayleigh number, reference viscosity, elastic shear modulus `G`. |
| `CASE_COMP_AD`, `CASE_COMP_AS`, `CASE_COMP_ED`, `CASE_COMP_ES` | `1.6240183119e5`, `2.6796419238e-1`, `12`, `17` | Composite creep parameters. |
| `CASE_ETA_MIN`, `CASE_ETA_MAX`, `CASE_LATENT`, `CASE_EV` | `1e-4`, `1e4`, `per_phase`, `0.11` | Viscosity bounds, latent mode, entropy viscosity. |
| `CASE_COARSEN`, `CASE_HYST`, `CASE_AMR_GATE`, `CASE_INDICATOR`, `CASE_SYMMETRY`, `CASE_WALLMIN`, `CASE_WALLSTRIP` | `0.05`, `1`, `1`, `theta`, `none`, `5`, `0.1` | Balanced AMR knobs. |
| `CASE_LINEAR`, `CASE_STOKES_SCALING`, `CASE_EXTDIAG` | `auto`, `none`, `0` | Linear solver, direct equilibration, exact-residual column. |
| `CASE_WALL_BC`, `CASE_WALL_UN`, `CASE_WALL_T`, `CASE_WALL_TN` | empty | Comma-separated 4-wall overrides. |

---

## See also

- [Governing equations reference](reference-equations.md) — exact mathematical formulas behind these knobs.
- [Public API Reference](../api.md) — every exported and qualified public symbol by stability tier.
- [Essential workflows how-to](howto-essentials.md) — minimal runnable recipes for everyday runs.
