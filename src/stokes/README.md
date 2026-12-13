# stokes

The Taylor–Hood (`Q_p`/`Q_{p-1}`) and discontinuous-pressure (`Q_p`/`P_{-(p-1)}`)
Stokes discretization and its linear solves: the `SemStokes` state, reference
and variable-viscosity assembly, the matrix-free velocity operator and tangent
applies, divergence/compressibility/FSSA operators, boundary rows and traction
loads, and the direct, Krylov and multigrid paths. The viscosity closure and
load are handed in by the driver; the hierarchy and V-cycle machinery live in
`mg/`.

## Files

| File | Lines | Responsibility |
|---|---:|---|
| `apply.jl` | 401 | Matrix-free velocity apply entry points (`semquad_apply_K!`, `_semquad_apply_K_raw!`, `_semquad_apply_Kred*`, threaded and serial). |
| `assembly.jl` | 229 | Reference Stokes element matrices, `make_semstokes`, and sparse pressure mass/stiffness operators. |
| `assembly_var.jl` | 167 | Public variable-viscosity assembly dispatcher (`_semquad_assemble_blocks`) routing box/mapped and serial/threaded paths. |
| `assembly_var_box.jl` | 510 | Historical byte-pinned `CartesianBox` variable-viscosity leaf assembly kernel and block-threaded driver. |
| `assembly_var_mapped.jl` | 385 | Mapped and `AxisymmetricShell` variable-viscosity leaf assembly kernel (continuous and `SemDGP` pressure). |
| `assembly_var_workspace.jl` | 130 | `SemQuadAsmCfg` parameterized configuration, scratch arrays, and deterministic COO block buffers. |
| `boundary_loads.jl` | 435 | Prescribed `wall_t`/`wall_tn` tractions as boundary-face RHS loads, with direct-call validators. |
| `diag.jl` | 426 | Element and reduced Jacobi diagonals, leaf stiffness, and dense coarse operators for the MG hierarchy. |
| `direct.jl` | 462 | Sparse direct saddle solve: stale-factor cache, symmetric equilibration, shift ladder, and iterative refinement. |
| `fssa.jl` | 183 | Kaus (2010) / Rose et al. (2017) symmetric PSD finite-slope implicit FSSA stabilization (`assemble_semquad_fssa`) on `FreeSurfaceBox` and `FreeSurfaceAnnulus`. |
| `kgeo_mf.jl` | 450 | Deterministic multi-threaded matrix-free directional strain-rate tangent (`SemQuadKGeoData`, `semquad_kgeo_data`, `semquad_apply_Kgeo!`, `semquad_apply_Kgeo_transpose!`, `semquad_apply_Ktan_red!`). |
| `kop.jl` | 428 | Matrix-free velocity stiffness types (`SemQuadKOp`, `SEMQUAD_KBLK = 32`) and cached operator construction (`semquad_kop`). |
| `kop_eta.jl` | 141 | Threaded quadrature-point viscosity sampling (`semquad_eta_field`) and SIMD lane packing (`semquad_eta_lanes`). |
| `kop_kernels_box.jl` | 429 | Scalar and blocked SIMD `CartesianBox` matrix-free leaf kernels. |
| `kop_kernels_mapped.jl` | 511 | Scalar and blocked SIMD mapped and `AxisymmetricShell` matrix-free leaf kernels. |
| `kp_mf.jl` | 272 | Matrix-free Drucker–Prager pressure-derivative tangent (`SemQuadKpData`, `semquad_kp_data`, `semquad_apply_Kp!`, `semquad_apply_Kp_red!`). |
| `krylov.jl` | 250 | Restarted GMRES and flexible GMRES with optional right preconditioning and reusable workspace. |
| `operator_B.jl` | 321 | Quadrature divergence matrix `B` (`semquad_stokes_B`: anelastic density, `rho_multiplier`, `AxisymmetricShell`, and `SemDGP` aware). |
| `operator_Pcm.jl` | 224 | ALA compressibility momentum block `Pcm` (`semquad_stokes_compress_block`). |
| `par_region.jl` | 297 | Lock-free region-partitioned parallel scatter (`SemQuadKPar`, region coloring) for threaded matrix-free applies. |
| `pressure_dgp_assembly.jl` | 107 | Element-local `SemDGP` pressure mass matrix (`assemble_semquad_pressure_mass`) and divergence helpers. |
| `rotation_gauge.jl` | 477 | Rigid-rotation (`:rotation`) and horizontal-translation (`:x_translation`) velocity-gauge projections, torque/horizontal-force balance checks, and mapped defect projections. |
| `selector.jl` | 310 | `linear=:auto` rule, constants, thread cap, and viscosity-contrast sampler. |
| `solve_const.jl` | 289 | Legacy constant-viscosity reference-matrix solve and `semstokes_eval`; box only. |
| `solve_var.jl` | 407 | Public variable-viscosity entry `solve_semquad_stokes_var`: resolves `:auto` and calls the core solve. |
| `solve_var_core.jl` | 617 | Core variable-viscosity saddle assembly, constraint reduction, pressure preconditioner setup, residual check, and gauge projection. |
| `solve_var_fallback.jl` | 26 | `:auto` safety net that redoes an unacceptable MG solve with the direct path. |
| `solve_var_linear.jl` | 172 | Strictly typed positional linear-solver branches (`:schur_cg`, `:mg`, `:lagged`, `:direct`) for `_solve_semquad_stokes_var_core`. |
| `solve_var_validate.jl` | 225 | Time-binding closures (`_bind_time_fn`/`_bind_time_tuple`) and strictly typed input validation (`_validate_stokes_var_args`). |
| `state.jl` | 177 | `SemStokes` (`Q_p` velocity, `Q_{p-1}` or `SemDGP` `P_{-(p-1)}` pressure) and `LAST_SEMSTOKES_*` out-parameter records. |
| `velocity_bc.jl` | 502 | Wall-index map, normal-flux check, rigid-mode well-posedness (closed, `:periodic_x`, `:periodic_theta`), fixed-DOF lifting, and `_semquad_velocity_boundary` barrier. |
| `wall_constraints.jl` | 619 | Curved-wall linear rows for `:free`/`:rigid`/`:open`, hanging-node merge, no-wall sentinel, and rigid-mode nullspace. |

## Notes

- `:auto` is resolved in `solve_var.jl` before assembly; `solve_var_core.jl`
  and `solve_var_linear.jl` are the only `stokes/` files that call into `mg/`.
  The operator/multigrid cycle is deliberate (see
  [architecture](../../docs/architecture.md)).
- The boundary data crosses files: the card is `physics/params_types.jl` +
  `physics/params_validation.jl`, wall rows live in `velocity_bc.jl` +
  `wall_constraints.jl`, the rotation gauge in `rotation_gauge.jl`, traction
  RHS in `boundary_loads.jl`, and the driver passes the card fields in.
- Assembly and operator kernels are deliberate box/mapped twins
  (`assembly_var_box.jl`/`assembly_var_mapped.jl`,
  `kop_kernels_box.jl`/`kop_kernels_mapped.jl`): the `CartesianBox` bodies are
  the historical byte-pinned arithmetic. Change both when the math changes.
- `LAST_SEMSTOKES_*` and `LAST_AUTO_FALLBACK` are out-parameters isolated per
  task by `core/context.jl`.
- Where to change: an element matrix in `assembly.jl`; a leaf integral in
  `assembly_var_box.jl`/`assembly_var_mapped.jl`; a matrix-free kernel in
  `kop_kernels_*.jl`/`apply.jl`; a solver branch in
  `solve_var_linear.jl`/`direct.jl`/`mg/`; a BC row or traction in the boundary
  files above.
