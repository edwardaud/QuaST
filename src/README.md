# src

One Julia module. `QuaST.jl` fixes the include order and the export list, every
other file is loaded by it, and nothing under `src/` runs on its own. The tree
is eight folders holding 117 files plus `QuaST.jl` (482 lines): 118 files and
37 570 lines. The six layers below say what may call what; the folders group
the files by the object they act on. Read
[architecture](../docs/architecture.md) for the include order, the dependency
rules and the path of one time step.

## Layers

| Layer | Owns | Lives in |
|---|---|---|
| 1 Data and mathematical primitives | GLL/quadrature, `FEData`, guards, `SolverContext`, the quadtree and its face table, the `Q_p` space and constraints, evaluation, transfer, threading | `core/` except the geometry group, `core/wall_strip.jl` and `core/poisson.jl` |
| 2 Geometry and mapping | the four geometry types, maps/metrics/measures/topology, wall strips, the annular base state | `core/geometry_*.jl`, `core/wall_strip.jl`, `physics/annulus_base.jl` |
| 3 Discretization | Stokes assembly and operators (including matrix-free `Kgeo`/`Kp`), energy operators, latent JVP, the AMR indicator, the Poisson verification operator | `stokes/`, `physics/energy*.jl`, `physics/entropy_viscosity.jl`, `amr/indicator.jl`, `core/poisson.jl` |
| 4 Linear solvers | `:auto` selector, direct solve, Krylov, multigrid hierarchy, pressure blocks, saddle solve | `stokes/`, `mg/` |
| 5 Physics | parameter card, EOS/reference state, viscosity/plastic/weak-zone laws, phases and latent heat, the Maxwell update, weakening, thermochemical PIC tracers | `physics/` (except the energy discretization and `annulus_base.jl`) |
| 6 Driver and services | time loop and nonlinear solves (Picard & Newton-MG), AMR policy, checkpoints, VTU/PVD/XDMF export, TOML cards, diagnostics, public API | `driver/`, `amr/` policy, `io/`, `diagnostics/` |

## Folders

| Folder | Files | Lines | Read it for |
|---|---:|---:|---|
| [core/](core/README.md) | 20 | 6 198 | quadrature, quadtree, geometry, `SolverContext`, the `Q_p` space and constraints |
| [physics/](physics/README.md) | 31 | 6 796 | parameter card, material laws, energy operators/BCs, Maxwell update, PIC tracers |
| [stokes/](stokes/README.md) | 19 | 8 852 | Taylor–Hood assembly, matrix-free `K`/`Kgeo`/`Kp` operators, boundary rows, solves |
| [mg/](mg/README.md) | 9 | 3 423 | multigrid hierarchy, V-cycle, pressure preconditioner, saddle Krylov |
| [amr/](amr/README.md) | 10 | 2 273 | gradient-jump indicator and the balanced adaptivity policy |
| [driver/](driver/README.md) | 16 | 5 779 | time loop, Picard/Newton-MG, restart guard, public API |
| [io/](io/README.md) | 6 | 2 135 | HDF5 checkpoint/restart, VTU/PVD/HDF5+XDMF export, TOML parameter cards |
| [diagnostics/](diagnostics/README.md) | 6 | 1 632 | Nusselt, flow/volume, energy budget, exact residual, boundary flux |

## Notes

- `QuaST.jl` is the only place that orders includes: definition-time references
  constrain it, while function bodies may call files included later. `physics/`
  is included in two blocks for that reason.
- Calls run down the layers. The accepted exceptions are the matrix-free
  operator/multigrid cycle (`stokes/` and `mg/`, confined to
  `stokes/solve_var_core.jl`), the three quadtree files that describe one
  object, and the coarsening gate/plan pair in `amr/`.
- Gates live in `test/`, runnable cards in `examples/`, timings in
  `benchmarks/`; none of them is loaded by the module.
