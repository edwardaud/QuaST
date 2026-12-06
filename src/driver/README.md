# driver

The top layer and the only place that composes everything: the public entry
point, the time loop, the Picard/Newton nonlinear solves, step control, the
buoyancy and mass closures, the Maxwell stress advance and its reports, AMR
stepping, the history row, the restart guard, and the driver-owned diagnostic
snapshot. Physics and linear algebra stay in their layers; nothing calls the
driver.

## Files

| File | Lines | Responsibility |
|---|---:|---|
| `adjoint.jl` | 1086 | Discrete steady and checkpointed reverse-mode BDF2 transient Stokes–energy adjoint solver (`semquad_adjoint_jtvp`, `solve_semquad_adjoint_steady`, `solve_semquad_adjoint_transient`, `semquad_sensitivity_gradient`). |
| `amr_step.jl` | 189 | `_amr_step!`: the AMR block of the time loop (pass, snapshot, transfers, flow invalidation, tree-cache drop). |
| `api.jl` | 379 | The public `run_semquad_simulation` wrapper (documented, argument-validating) and the geometry resolver. |
| `buoyancy.jl` | 136 | `_semquad_buoyancy_load`: the Boussinesq/thermochemical/ThermoTable load `Ra rho alpha theta grad h`, box and mapped. |
| `diagnostics_row.jl` | 215 | `_step_diagnostics`: one `history.csv` row from the solved state, with the fixed column layout. |
| `eta_ref_report.jl` | 152 | The `eta_ref` convention report: normalised field range, interior mean, `Ra_interior` and optional physical viscosity. |
| `mass.jl` | 100 | TALA density/compressibility closures for the Stokes mass block, the `rho_multiplier` buoyancy load/mass matrix, and the viscosity-range failure diagnostic. |
| `maxwell_reports.jl` | 87 | Report and warning strings for the co-rotation validity band and the Maxwell viscosity regime. |
| `maxwell_state.jl` | 263 | Driver-side Maxwell/VEP state: nodal material viscosity and the one-step objective/return-mapping update of the stress components. |
| `newton_tangent.jl` | 210 | The matrix-free tangent-vector product (JVP) of the velocity stiffness used by the per-step Newton. |
| `picard_control.jl` | 68 | The Picard field blend, the divergence test and the adaptive relaxation. |
| `restart_guard.jl` | 674 | The `run_config` builder and the restart guard (physics revision, geometry and per-key comparison, including core cooling and partial melting). |
| `run.jl` | 4078 | `_run_semquad_simulation`: the time loop, with `solve_flow!`, Picard/Newton-MG (incl. Newton–FSSA), CFL, Maxwell/VEP/grain-size/melting/core-cooling advances, ALE/tracers/DG/CG-EV, AMR, history, and checkpoints. |
| `run_diagnostics.jl` | 133 | `RunDiagnostics`/`snapshot!`: the driver-owned snapshot of the solver/AMR Refs, plus the per-run profile records and eta-clamp counters. |
| `step_control.jl` | 35 | `semquad_steady_step`: the steady-state criterion. |
| `step_newton.jl` | 1456 | Full-orthogonality damped Newton–Krylov (+ GMG and Newton–FSSA) per-step nonlinear solve and its analytic-Jacobian helpers. |
| `strain_rate.jl` | 260 | Nodal strain-rate components/invariant and the spin component from the SEM velocity, box, mapped, and axisymmetric. |

## Notes

- Frozen boundaries. `amr_step.jl` returns exactly the sixteen values the time
  loop rebinds, and the `run.jl` time loop/`solve_flow!` body is frozen by the
  RunState stage-2 design; do not split either before stage 3.
  `restart_guard.jl` is verified behaviourally by G245/G252/G257/G263
  (including `fieldnames(Params)` exhaustiveness), and `maxwell_state.jl` is
  pinned by G252's Revision-2 behavioural golden contract (see
  [physics/README.md](../physics/README.md)).
- The public API is `api.jl`; `_run_semquad_simulation` in `run.jl` is internal.
  Every other driver file is a service that `run.jl` calls.
- The history row in `diagnostics_row.jl` is a public format: the first eighteen
  columns are fixed and optional columns are appended in a stated order.
- `run_config` records every setting that changes the trajectory. Add a new
  trajectory-changing knob in `restart_guard.jl`'s `_run_config`; a physics value
  that changes the equations also goes in `_RESTART_PHYSICS_KEYS` so a restart
  refuses it by default.
- Where to change: the loop or per-step order in `run.jl`; the public signature
  in `api.jl`; a load closure in `buoyancy.jl`/`mass.jl`; the nonlinear controls
  in `picard_control.jl`; the Newton tangent in `newton_tangent.jl`; a history
  column in `diagnostics_row.jl`; restart rules in `restart_guard.jl`.
