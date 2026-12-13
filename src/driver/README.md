# driver

The top layer and the only place that composes everything: the public entry
point, the modular time loop (`run.jl` + `run_*.jl`), Picard and matrix-free
Newton–MG (including Newton–FSSA) nonlinear solves, discrete steady and
transient Stokes–energy adjoints, step control, buoyancy and mass closures,
Maxwell/VEP stress advance and reports, AMR stepping, history rows, run config
and restart guard, and driver-owned diagnostic snapshots. Physics and linear
algebra stay in their layers; nothing calls the driver.

## Files

| File | Lines | Responsibility |
|---|---:|---|
| `adjoint_inversion.jl` | 472 | Zero-dependency two-loop L-BFGS optimizer (`lbfgs_minimize`) with strong Wolfe line search and Hilbert-space Sobolev/Riesz initial-condition & parameter inversion (`invert_semquad_initial_condition`, `invert_semquad_parameters`). |
| `adjoint_jtvp.jl` | 568 | Discrete reverse-mode Stokes–energy transpose Jacobian-vector product (`semquad_adjoint_jtvp`) and its velocity/viscosity/buoyancy blocks. |
| `adjoint_revolve.jl` | 416 | Griewank & Walther (2000) Revolve optimal binomial checkpointing schedule (`revolve_beta`, `revolve_actions`) and memory-bounded transient adjoint solver (`solve_semquad_adjoint_revolve`). |
| `adjoint_sensitivity.jl` | 153 | Exact discrete parameter sensitivity gradients (`semquad_sensitivity_gradient`) from solved forward states and reverse adjoints. |
| `adjoint_solve.jl` | 279 | Steady (`solve_semquad_adjoint_steady`) and full-storage checkpointed BDF2 transient (`solve_semquad_adjoint_transient`) adjoint solves. |
| `amr_step.jl` | 199 | `_amr_step!`: in-loop AMR block (pass, snapshot, transfers including porosity/volatile, flow invalidation, tree-cache drop). |
| `api.jl` | 398 | Public `run_semquad_simulation` wrapper (documented, argument-validating) and geometry resolver. |
| `buoyancy.jl` | 136 | `_semquad_buoyancy_load`: Boussinesq/thermochemical/`ThermoTable` buoyancy load `Ra rho alpha theta grad h`, box and mapped. |
| `diagnostics_row.jl` | 220 | `_step_diagnostics`: one `history.csv` row from the solved state, with fixed column layout. |
| `eta_ref_report.jl` | 152 | `eta_ref` convention report: normalised field range, interior mean, `Ra_interior`, and optional physical viscosity. |
| `mass.jl` | 100 | TALA/ALA density and compressibility closures for Stokes mass, `rho_multiplier` hooks, and viscosity-range failure diagnostic. |
| `maxwell_reports.jl` | 87 | Report and warning strings for the co-rotation validity band and Maxwell viscosity regime. |
| `maxwell_state.jl` | 263 | Driver-side Maxwell/VEP state: nodal material viscosity and one-step objective/return-mapping stress update. |
| `newton_tangent.jl` | 210 | Matrix-free tangent-vector product (JVP) of velocity stiffness for per-step Newton. |
| `picard_control.jl` | 68 | Picard field blend, divergence test, and adaptive relaxation. |
| `restart_guard.jl` | 235 | `_restart_guard`: checkpoint loading, physics-revision refusal, config diffing, and `restart_physics=:allow` protocol. |
| `run.jl` | 612 | `_run_semquad_simulation`: top-level time-stepping and Picard/Newton orchestrator delegating stage work to `run_*.jl`. |
| `run_barriers.jl` | 418 | Top-level VEP return-mapping/dissipation helpers (`_vep_*`) and `@noinline _ss_*` function barriers isolating `SemStokes` pressure dispatch. |
| `run_config.jl` | 451 | `_run_config` builder and `_RESTART_PHYSICS_KEYS` registry recording every trajectory-changing card and driver setting. |
| `run_diagnostics.jl` | 133 | `RunDiagnostics`/`snapshot!`: driver-owned snapshot of solver/AMR Refs, plus per-run profile records and eta-clamp counters. |
| `run_flow.jl` | 526 | `_driver_solve_flow!` (viscosity chain, buoyancy, FSSA, Stokes or transient two-phase Darcy–Stokes solve, work/dissipation & VEP partition) and `_report_stokes_failure`. |
| `run_fs_ale.jl` | 268 | ALE free-surface Stokes terms (`_build_fs_stokes_terms`), mesh velocity, Newton–FSSA hooks, DG rescaling, tracer clamping, and `_driver_commit_ale!`. |
| `run_hooks.jl` | 124 | Time-dependent closure detection (`_has_time_dep_closures`), concrete `_FSRunHooks`/`_W5RunHooks` containers, and `_copy_params`/`_bind_params_time`. |
| `run_init.jl` | 501 | `_init_simulation_state`: restart restoration, mesh/field/tracer/DG/CG-EV/grain-size/melting/core-cooling/two-phase initialization into `_SimLoopState`. |
| `run_materials_w5.jl` | 254 | Multi-lithology `MaterialModel` weight/thermo/property helpers (`_eval_mm_weights`, `_step_G_fun`, `_step_pr_with_mm`) and W5/X3 core-cooling/Katz-melting/two-phase step hooks. |
| `run_newton_bridge.jl` | 383 | `_driver_invoke_newton`, `_newton_scale_eta_factory`, and `_driver_make_newton_eta*` viscosity factories. |
| `run_post_step.jl` | 572 | `_driver_advance_post_step!` (including Eulerian Maxwell stress advection and two-phase porosity/volatile transport), `_driver_amr_and_project!`, `_driver_save_checkpoint`, and `_driver_finalize_simulation`. |
| `run_state.jl` | 256 | Concrete non-parametric `_SimConfig` and `mutable struct _SimLoopState` holding driver settings and time-loop state. |
| `run_validation.jl` | 513 | `_validate_run_inputs` (up-front refusal of invalid/unsupported combinations) and `_run_initial_refine!`. |
| `step_control.jl` | 35 | `semquad_steady_step`: steady-state stopping criterion. |
| `step_newton.jl` | 636 | `_semquad_step_saddle` and `semquad_step_newton`: damped Newton–Krylov (+ GMG and Newton–FSSA) solver loop and globalization. |
| `step_newton_jvp.jl` | 519 | Phase-buoyancy tangent mass and full coupled Jacobian-vector product `semquad_step_jvp`. |
| `step_newton_residual.jl` | 423 | `_NewtonALEHooks`, `semquad_step_ctx`, and `semquad_step_residual` building the coupled per-step nonlinear residual. |

## Notes

- Non-parametric concrete `_SimConfig` and `_SimLoopState` (`run_state.jl`)
  avoid closure specialization bloat (`V3-BUG-020`), and all quadrature closures
  in `run_flow.jl` and `run_newton_bridge.jl` extract immutable locals before
  forming closures so no `Core.Box` forms (`V3-BUG-017`).
- `run_config.jl` and `restart_guard.jl` are verified behaviourally by
  G245/G252/G257/G263 (including `fieldnames(Params)` exhaustiveness), and
  `maxwell_state.jl` is pinned by G252's Revision-2 behavioural golden contract.
- The public API is `api.jl`; `_run_semquad_simulation` in `run.jl` is internal.
- The history row in `diagnostics_row.jl` is a public format: the first eighteen
  columns are fixed and optional columns are appended in a stated order.
- Where to change: public signature in `api.jl`; input checks in
  `run_validation.jl`; flow solve in `run_flow.jl`; Newton wiring in
  `run_newton_bridge.jl`/`step_newton*.jl`; ALE step commit in `run_fs_ale.jl`;
  post-step/AMR/checkpoints/finalize in `run_post_step.jl`; restart rules in
  `run_config.jl`/`restart_guard.jl`.
