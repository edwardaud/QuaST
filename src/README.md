# src

One Julia module. `QuaST.jl` fixes the include order and the export list, every
other file is loaded by it, and nothing under `src/` runs on its own. The tree
is eight folders holding 124 files plus `QuaST.jl` (545 lines): 125 files and
44 640 lines. The six layers below say what may call what; the folders group
the files by the object they act on. Read
[architecture](../docs/architecture.md) for the include order, the dependency
rules and the path of one time step.

## Layers

| Layer | Owns | Lives in |
|---|---|---|
| 1 Data and mathematical primitives | GLL/quadrature, `FEData`, guards, `SolverContext`, the quadtree and its face table, the `Q_p` space and constraints, evaluation, transfer, threading | `core/` except the geometry group, `core/wall_strip.jl` and `core/poisson.jl` |
| 2 Geometry and mapping | the five geometry types (`CartesianBox`, `AffineBox`, `CurvedBox`, `PolarAnnulus`, `FreeSurfaceBox`), maps/metrics/measures/topology, wall strips, the annular base state | `core/geometry_*.jl`, `core/wall_strip.jl`, `physics/annulus_base.jl` |
| 3 Discretization | Stokes assembly and operators (including matrix-free `Kgeo`/`Kp` and implicit FSSA `fssa.jl`), energy operators, latent JVP, Eulerian DG-SEM/CG-EV composition, the AMR indicator, the Poisson verification operator | `stokes/`, `physics/energy*.jl`, `physics/entropy_viscosity.jl`, `physics/composition_eulerian.jl`, `amr/indicator.jl`, `core/poisson.jl` |
| 4 Linear solvers | `:auto` selector, direct solve, Krylov, multigrid hierarchy, pressure blocks, saddle solve | `stokes/`, `mg/` |
| 5 Physics | parameter card, EOS/reference state and `ThermoTable`, `MantleScales`, viscosity/plastic/weak-zone laws, `MaterialModel` multi-lithology mixing, phases and latent heat, the Maxwell update, weakening, thermochemical PIC tracers and particle-borne history | `physics/` (except the energy/composition discretization and `annulus_base.jl`) |
| 6 Driver and services | time loop and nonlinear solves (Picard & full-orthogonality Newton-MG), AMR policy, checkpoints, VTU/PVD/XDMF export, TOML cards, geodynamic diagnostics (CBF dynamic topography, gravity/geoid, plateness, seismic velocities), public API | `driver/`, `amr/` policy, `io/`, `diagnostics/` |

## Folders

| Folder | Files | Lines | Read it for |
|---|---:|---:|---|
| [core/](core/README.md) | 21 | 6 729 | quadrature, quadtree, geometry (including `FreeSurfaceBox`), `SolverContext`, the `Q_p` space and constraints |
| [physics/](physics/README.md) | 35 | 10 464 | parameter card, material laws, `MaterialModel`, `MantleScales`, `ThermoTable`, energy operators/BCs, Maxwell update, PIC tracers, DG-SEM/CG-EV composition |
| [stokes/](stokes/README.md) | 20 | 9 276 | Taylor–Hood assembly, implicit FSSA (`fssa.jl`), matrix-free `K`/`Kgeo`/`Kp` operators, boundary rows, solves |
| [mg/](mg/README.md) | 9 | 3 466 | multigrid hierarchy, V-cycle, pressure preconditioner, saddle Krylov |
| [amr/](amr/README.md) | 10 | 2 273 | gradient-jump indicator and the balanced adaptivity policy |
| [driver/](driver/README.md) | 16 | 6 732 | time loop, Picard/Newton-MG, restart guard, public API |
| [io/](io/README.md) | 6 | 2 288 | HDF5 checkpoint/restart, VTU/PVD/HDF5+XDMF export, TOML parameter cards |
| [diagnostics/](diagnostics/README.md) | 7 | 2 867 | Nusselt, flow/volume, energy budget, exact residual, boundary flux, geodynamics (CBF topo, gravity/geoid, plateness, seismic velocities) |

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
