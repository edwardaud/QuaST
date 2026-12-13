# mg

Geometric multigrid for the velocity block and the preconditioned saddle solve
behind `linear=:mg`: coarsen the quadtree level by level, assemble each level,
smooth with Jacobi, symmetric Gauss–Seidel, or overlapping element-patch Vanka
(`mg_smoother = :jacobi | :sgs | :vanka`), solve the coarsest level directly,
precondition the pressure block, and wrap the result as a right preconditioner
for flexible GMRES on the reduced saddle. A coupled element-patch `(u, p)` Vanka
smoother (`SemQuadCoupledVanka`) is also provided for direct saddle smoothing.
The Stokes spaces and operators come from `stokes/`; this folder holds solver
machinery only: no physics, and no direct factorisation of the fine saddle.

## Files

| File | Lines | Responsibility |
|---|---:|---|
| `bfbt.jl` | 473 | Leaf-local exact BFBT pressure diagonal and the weighted mass diagonal it needs, with per-block scratch. |
| `build.jl` | 519 | `make_semquad_mg`: geometry-aware hierarchy cache key, per-level operator assembly (including Galerkin-restricted FSSA and Vanka patches), and coarsest factorisation. |
| `hierarchy.jl` | 245 | Hierarchy data model (`SemQuadMG`, `SemQuadMGGeom`), per-tree cache, and smoothing/V-cycle configuration (`mg_smoother`). |
| `levelcache.jl` | 296 | Topology-only per-level cache that survives an AMR cycle, its statistics, and tree-entry drop. |
| `pressure.jl` | 529 | Cached w-BFBT and element-local `SemDGP` pressure-block approximate inverse: mode/eta-tolerance selection, builders, and pressure-block applies. |
| `s1solve.jl` | 68 | Inner `S1` solver dispatcher (`_semquad_make_s1_solver`, `_semquad_s1_solve!`) across exact Cholesky, level-scheduled triangular, and CG/IC paths. |
| `s1solve_cg.jl` | 217 | `SemQuadS1CG`: diagonal- and IC(0)-preconditioned CG inner `S1` solver with deterministic dot products. |
| `s1solve_level.jl` | 305 | `SemQuadS1Level`: level-scheduled parallel forward/backward triangular solves for sparse Cholesky `S1` factors. |
| `saddle.jl` | 185 | CG on the SPD velocity block and flexible outer GMRES on the reduced saddle. |
| `transfer.jl` | 227 | Coarse-tree construction, level trees, free rows, and box/mapped prolongation matrices. |
| `vanka.jl` | 525 | Overlapping chromatic-scaled SPD Additive Schwarz velocity-patch smoother (`SemQuadVankaLevel`, `mg_smoother = :vanka`) and coupled `(u_K, p_K)` saddle smoother (`SemQuadCoupledVanka`, `make_semquad_vanka`, `semquad_vanka_smooth!`). |
| `vcycle.jl` | 450 | Threaded element-wise V-cycle (Jacobi/SGS/Vanka smoothing, residual, restriction, prolongation) and per-level apply. |

## Notes

- The coarsening is logical (leaf-index arithmetic), so a box and a mapped
  geometry on one tree get the same level trees; geometry enters the level
  spaces, operators, prolongation and every cache key instead.
- `levelcache.jl` stores topology only. The sampled eta field, the Jacobi
  diagonal and the coarsest factorisation are rebuilt from the current viscosity
  on every build, so a cache hit cannot reuse stale operator data.
- Call flow: `build.jl` builds levels from `transfer.jl` trees, `vcycle.jl`
  applies them, `pressure.jl` (with `bfbt.jl`/`s1solve*.jl`) is the pressure
  inverse, and `saddle.jl` is the outer Krylov solve; `stokes/krylov.jl` holds
  the GMRES/FGMRES implementation.
- The multigrid hierarchy and the matrix-free operator call each other by
  design; calls from `stokes/` into `mg/` are confined to
  `stokes/solve_var_core.jl` and `stokes/solve_var_linear.jl` (see
  [architecture](../../docs/architecture.md)).
- Where to change: coarsening/transfer in `transfer.jl`; a level operator in
  `build.jl`; smoothing and the V-cycle in `vcycle.jl`; the pressure inverse in
  `pressure.jl`/`bfbt.jl`/`s1solve*.jl`; the outer solver in `saddle.jl`.
