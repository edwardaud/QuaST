# mg

Geometric multigrid for the velocity block and the preconditioned saddle solve
behind `linear=:mg`: coarsen the quadtree level by level, assemble each level,
smooth with Jacobi and solve the coarsest level directly, precondition the
pressure block, and wrap the result as a right preconditioner for flexible
GMRES on the reduced saddle. The Stokes spaces and operators come from
`stokes/`; this folder holds solver machinery only: no physics, and no direct
factorisation of the fine saddle.

## Files

| File | Lines | Responsibility |
|---|---:|---|
| `bfbt.jl` | 473 | Leaf-local exact BFBT pressure diagonal and the weighted mass diagonal it needs, with per-block scratch. |
| `build.jl` | 501 | `make_semquad_mg`: the geometry-aware hierarchy cache key, per-level operator assembly (including Galerkin-restricted FSSA) and the coarsest factorisation. |
| `hierarchy.jl` | 238 | The hierarchy data model (`SemQuadMG`, `SemQuadMGGeom`), the per-tree cache and the smoothing/V-cycle configuration. |
| `levelcache.jl` | 282 | The topology-only per-level cache that survives an AMR cycle, its statistics and its tree-entry drop. |
| `pressure.jl` | 529 | The cached w-BFBT and element-local `SemDGP` pressure-block approximate inverse: mode/eta-tolerance selection, builders and the pressure-block applies. |
| `s1solve.jl` | 588 | Inner `S1` solves of the pressure block: exact Cholesky, level-scheduled triangular solves, and a CG/IC path. |
| `saddle.jl` | 185 | CG on the SPD velocity block and the flexible outer GMRES on the reduced saddle. |
| `transfer.jl` | 227 | Coarse-tree construction, level trees, free rows and the box/mapped prolongation matrices. |
| `vcycle.jl` | 449 | The threaded element-wise V-cycle (smoothing, residual, restriction, prolongation) and the per-level apply. |

## Notes

- The coarsening is logical (leaf-index arithmetic), so a box and a mapped
  geometry on one tree get the same level trees; geometry enters the level
  spaces, operators, prolongation and every cache key instead.
- `levelcache.jl` stores topology only. The sampled eta field, the Jacobi
  diagonal and the coarsest factorisation are rebuilt from the current viscosity
  on every build, so a cache hit cannot reuse stale operator data.
- Call flow: `build.jl` builds levels from `transfer.jl` trees, `vcycle.jl`
  applies them, `pressure.jl` (with `bfbt.jl`/`s1solve.jl`) is the pressure
  inverse, and `saddle.jl` is the outer Krylov solve; `stokes/krylov.jl` holds
  the GMRES/FGMRES implementation.
- The multigrid hierarchy and the matrix-free operator call each other by
  design; the calls from `stokes/` into `mg/` are confined to
  `stokes/solve_var_core.jl` (see [architecture](../../docs/architecture.md)).
- Where to change: coarsening/transfer in `transfer.jl`; a level operator in
  `build.jl`; smoothing and the V-cycle in `vcycle.jl`; the pressure inverse in
  `pressure.jl`/`bfbt.jl`/`s1solve.jl`; the outer solver in `saddle.jl`.
