# stokes

The Taylor–Hood Stokes discretization and its linear solves: the `SemStokes`
state, reference and variable-viscosity assembly, the matrix-free velocity
operator and applies, the divergence/compressibility operators, boundary rows
and traction loads, and the direct, Krylov and multigrid paths. The viscosity
closure and the load are handed in by the driver; the hierarchy and V-cycle
machinery are in `mg/`.

## Files

| File | Lines | Responsibility |
|---|---:|---|
| `apply.jl` | 783 | Threaded and region-based apply drivers for the matrix-free velocity operator (`semquad_apply_K!`, `semquad_apply_Kred!`), box and mapped kernels, and the scatter helpers. |
| `assembly.jl` | 227 | Reference Stokes element matrices, `make_semstokes`, and the sparse pressure mass/stiffness operators. |
| `assembly_var.jl` | 709 | Leaf-parallel variable-viscosity assembly with a deterministic per-block COO merge. |
| `boundary_loads.jl` | 435 | Prescribed `wall_t`/`wall_tn` tractions as boundary-face RHS loads, with their direct-call validators. |
| `diag.jl` | 384 | Element and reduced Jacobi diagonals, leaf stiffness and the dense coarse operator the MG hierarchy needs. |
| `direct.jl` | 453 | Sparse direct saddle solve: stale-factor cache, scaling, shift ladder and iterative refinement. |
| `kgeo_mf.jl` | 542 | Matrix-free directional strain-rate tangent (`SemQuadKGeoData`, `semquad_kgeo_data`, `semquad_apply_Kgeo!`, `semquad_apply_Ktan_red!`) and internal matrix-free Drucker–Prager `Kp` on box and mapped geometries. |
| `kop.jl` | 1123 | The matrix-free velocity stiffness: operator types (box/mapped), the cached operator build with sampled eta, and the leaf/block kernels. |
| `krylov.jl` | 242 | Restarted GMRES and flexible GMRES with optional right preconditioning and a reusable workspace. |
| `operators.jl` | 369 | The quadrature divergence matrix `B` (density and `rho_multiplier` aware) and the compressibility block `Pcm`. |
| `rotation_gauge.jl` | 140 | Angular-momentum projection onto the rigid-rotation mode and the torque-balance load check. |
| `selector.jl` | 309 | The `linear=:auto` rule, its constants and thread cap, and the viscosity-contrast sampler. |
| `solve_const.jl` | 288 | The legacy constant-viscosity reference-matrix solve and `semstokes_eval`; box only. |
| `solve_var.jl` | 403 | Public variable-viscosity entry `solve_semquad_stokes_var`: resolves `:auto` and calls the core solve. |
| `solve_var_core.jl` | 951 | The body of every linear path: assembly glue, MG wiring, direct/MG branches and the acceptance test. |
| `solve_var_fallback.jl` | 25 | The `:auto` safety net that redoes an unacceptable MG solve with the direct path. |
| `state.jl` | 174 | `SemStokes` (Q_p velocity, Q_{p-1} pressure) and the `LAST_SEMSTOKES_*` out-parameter records. |
| `velocity_bc.jl` | 472 | Wall-index map, normal-flux check, rigid-mode well-posedness, fixed-DOF lifting and the composed `_semquad_velocity_boundary` barrier. |
| `wall_constraints.jl` | 564 | Curved-wall linear rows for `:free`/`:rigid`/`:open`, hanging-node merge, the no-wall sentinel and the rigid-mode nullspace. |

## Notes

- `:auto` is resolved in `solve_var.jl` before assembly; `solve_var_core.jl` is
  the one place that chooses and wires a linear path and the only `stokes/` file
  that calls into `mg/`. The operator/multigrid cycle is deliberate (see
  [architecture](../../docs/architecture.md)).
- The boundary data crosses files: the card is `physics/params_types.jl` +
  `physics/params_validation.jl`, the wall rows are built in `velocity_bc.jl` +
  `wall_constraints.jl`, the rotation gauge in `rotation_gauge.jl`, the traction
  RHS in `boundary_loads.jl`, and the driver passes the card fields in.
- Assembly and operator kernels are deliberate box/mapped twins: the
  `CartesianBox` bodies are the historical byte-pinned arithmetic and the mapped
  bodies are second kernels, not reroutes. Change both when the math changes.
- `LAST_SEMSTOKES_*` and `LAST_AUTO_FALLBACK` are out-parameters: a solver writes
  them once per call and the driver reads them; no arithmetic reads them back.
- Where to change: an element matrix in `assembly.jl`; a leaf integral in
  `assembly_var.jl`; a matrix-free kernel in `kop.jl`/`apply.jl`; a solver
  strategy in `solve_var_core.jl`/`direct.jl`/`mg/`; a BC row or traction in the
  boundary files above.
