# src

One Julia module. `QuaST.jl` fixes the include order and the export list, every
other file is loaded by it, and nothing under `src/` runs on its own. The tree
is eight folders holding 134 files plus `QuaST.jl` (609 lines): 135 files and
56 240 lines. The six layers below say what may call what; the folders group
the files by the object they act on. Read
[architecture](../docs/architecture.md) for the include order, the dependency
rules and the path of one time step.

## Layers

| Layer | Owns | Lives in |
|---|---|---|
| 1 Data and mathematical primitives | GLL/quadrature, `FEData`, guards, `SolverContext`, the quadtree and its face table, the `Q_p` space and constraints, evaluation, transfer, deterministic threading | `core/` except the geometry/ALE group, `core/wall_strip.jl` and `core/poisson.jl` |
| 2 Geometry and mapping | the seven geometry types (`CartesianBox`, `AffineBox`, `CurvedBox`, `PolarAnnulus`, `AxisymmetricShell`, `FreeSurfaceBox`, `FreeSurfaceAnnulus`), maps/metrics/measures/topology, harmonic/weighted-Laplace ALE smoothing, wall strips, the mapped base states | `core/geometry_*.jl`, `core/ale_harmonic.jl`, `core/wall_strip.jl`, `physics/annulus_base.jl` |
| 3 Discretization | Taylor–Hood and discontinuous-pressure (`SemDGP`) Stokes assembly and operators (including matrix-free `Kgeo`/`Kgeo'`/`Kp` and implicit FSSA `fssa.jl`), two-phase Darcy–Stokes compaction, energy operators, latent JVP, Eulerian DG-SEM/CG-EV composition, gradient-jump and `:composite` AMR indicators, the Poisson verification operator | `stokes/`, `physics/energy*.jl`, `physics/entropy_viscosity.jl`, `physics/composition_eulerian.jl`, `physics/two_phase.jl`, `amr/indicator.jl`, `core/poisson.jl` |
| 4 Linear solvers | `:auto` selector, direct solve, Krylov, multigrid hierarchy, pressure blocks, saddle solve | `stokes/`, `mg/` |
| 5 Physics | parameter card, EOS/reference state and `ThermoTable`, `MantleScales`, viscosity/Peierls/plastic/weak-zone laws, VEP return mapping, grain-size evolution/damage, `MaterialModel` multi-lithology mixing, phases and latent heat, Katz (2003) partial melting, 1-D core cooling, Maxwell update, weakening, thermochemical PIC tracers and particle-borne history | `physics/` (except the energy/composition/two-phase discretization and `annulus_base.jl`) |
| 6 Driver and services | time loop and nonlinear solves (Picard & full-orthogonality Newton-MG including Newton–FSSA), discrete steady/transient Stokes–energy adjoints, AMR policy, checkpoints, VTU/VTP/PVD/XDMF export, TOML cards, geodynamic diagnostics (CBF dynamic topography, gravity/geoid, plateness, seismic velocities), public API | `driver/`, `amr/` policy, `io/`, `diagnostics/` |

## Folders

| Folder | Files | Lines | Read it for |
|---|---:|---:|---|
| [core/](core/README.md) | 24 | 8 157 | quadrature, quadtree, geometry (`AxisymmetricShell`, `FreeSurfaceBox`, `FreeSurfaceAnnulus`, `ale_harmonic.jl`), `SolverContext`, `Q_p` space, constraints, deterministic threading |
| [physics/](physics/README.md) | 40 | 13 596 | parameter card, material/Peierls laws, VEP return mapping, grain-size damage, `MaterialModel`, `MantleScales`, `ThermoTable`, energy operators/BCs, Katz melting, two-phase compaction, 1-D core cooling, PIC tracers, DG-SEM/CG-EV |
| [stokes/](stokes/README.md) | 21 | 11 436 | Taylor–Hood and discontinuous `SemDGP` assembly, implicit FSSA (`fssa.jl`), matrix-free `K`/`Kgeo`/`Kgeo'`/`Kp` operators, boundary rows, solves |
| [mg/](mg/README.md) | 9 | 3 472 | multigrid hierarchy, V-cycle, pressure preconditioner, saddle Krylov |
| [amr/](amr/README.md) | 10 | 2 971 | gradient-jump and weighted `:composite` indicators, balanced adaptivity policy |
| [driver/](driver/README.md) | 17 | 9 521 | time loop, Picard/Newton-MG (incl. Newton–FSSA), discrete adjoints, restart guard, public API |
| [io/](io/README.md) | 6 | 3 410 | HDF5 checkpoint/restart, VTU/VTP/PVD/HDF5+XDMF export, TOML parameter cards |
| [diagnostics/](diagnostics/README.md) | 7 | 3 068 | Nusselt, flow/volume, energy budget, exact residual, boundary flux, geodynamics (CBF topo, gravity/geoid, plateness, seismic velocities) |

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
