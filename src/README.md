# src

One Julia module. `QuaST.jl` fixes the include order and the export list, every
other file is loaded by it, and nothing under `src/` runs on its own. The tree
is eight folders holding 200 files plus `QuaST.jl` (676 lines): 201 files and
56 063 lines, with every implementation file under 650 lines. The six layers
below say what may call what; the folders group the files by the object they
act on. Read [architecture](../docs/architecture.md) for the include order, the
dependency rules and the path of one time step.

## Layers

| Layer | Owns | Lives in |
|---|---|---|
| 1 Data and mathematical primitives | GLL/quadrature, `FEData`, guards, `SolverContext`, the quadtree, face table and balancer, the `Q_p` space (`SemQuad`) and discontinuous `P_{-(p-1)}` space (`SemDGP`), constraints, evaluation, transfer, strain-rate/spin reconstructions, deterministic threading | `core/` except the geometry/ALE group, `core/wall_strip.jl` and `core/poisson.jl` |
| 2 Geometry and mapping | the seven geometry types (`CartesianBox`, `AffineBox`, `CurvedBox`, `PolarAnnulus`, `AxisymmetricShell`, `FreeSurfaceBox`, `FreeSurfaceAnnulus`), maps/metrics/face metrics/curvature/cache/measures/topology, unified 1-D ALE splines (`ale_spline.jl`), harmonic/weighted-Laplace ALE smoothing (`ale_harmonic.jl`), inference budget (`geometry_max_methods.jl`), wall strips and wall-graded tree builders, the mapped base states | `core/geometry_*.jl`, `core/ale_spline.jl`, `core/ale_harmonic.jl`, `core/wall_strip.jl`, `physics/annulus_base.jl` |
| 3 Discretization | Taylor–Hood and discontinuous-pressure (`SemDGP`) Stokes assembly and operators (including matrix-free `K`/`Kgeo`/`Kgeo'`/`Kp` and implicit FSSA `fssa.jl`), two-phase Darcy–Stokes compaction, energy operators, latent JVP, Eulerian DG-SEM/CG-EV composition, gradient-jump and weighted `:composite` AMR indicators, the Poisson verification operator | `stokes/`, `physics/energy*.jl`, `physics/entropy_viscosity*.jl`, `physics/dg_*.jl`, `physics/composition_ev.jl`, `physics/two_phase_*.jl`, `amr/indicator*.jl`, `core/poisson.jl` |
| 4 Linear solvers | `:auto` selector, direct solve, Krylov, multigrid hierarchy, pressure blocks, S1 inner solves, saddle solve | `stokes/`, `mg/` |
| 5 Physics | parameter card, EOS/reference state and `ThermoTable` (plus loaders), `MantleScales`, viscosity/Peierls/composite/plastic/weak-zone laws, VEP return mapping, grain-size kinetics/transport, `MaterialModel` multi-lithology types/mixing, phases and latent heat, Katz (2003) partial melting, 1-D core cooling, surface processes and ALE kinematics, Maxwell update, weakening, thermochemical PIC tracers and particle-borne history | `physics/` (except the energy/composition/two-phase discretization and `annulus_base.jl`) |
| 6 Driver and services | time loop and modular run stages (`run_*.jl`), Picard & full-orthogonality Newton-MG (incl. Newton–FSSA), discrete steady/transient Stokes–energy adjoints, AMR policy, checkpoints, VTU/VTP/PVD/XDMF export, TOML cards, geodynamic diagnostics (CBF dynamic topography, gravity/geoid, plateness, seismic velocities), public API | `driver/`, `amr/` policy, `io/`, `diagnostics/` |

## Folders

| Folder | Files | Lines | Read it for |
|---|---:|---:|---|
| [core/](core/README.md) | 33 | 8 715 | quadrature, quadtree/faces/balancer, geometry (`AxisymmetricShell`, `FreeSurfaceBox`, `FreeSurfaceAnnulus`, `ale_spline.jl`, `ale_harmonic.jl`), `SolverContext`, `SemQuad`/`SemDGP` spaces, constraints, strain rate, deterministic threading |
| [physics/](physics/README.md) | 56 | 14 379 | parameter card, material/Peierls/composite laws, VEP return mapping, grain-size kinetics/transport, `MaterialModel`, `MantleScales`, `ThermoTable`, energy operators/BCs, surface processes & ALE kinematics, Katz melting, two-phase compaction, 1-D core cooling, PIC tracers, DG-SEM/CG-EV |
| [stokes/](stokes/README.md) | 32 | 10 281 | Taylor–Hood and discontinuous `SemDGP` assembly, implicit FSSA (`fssa.jl`), matrix-free `K`/`Kgeo`/`Kgeo'`/`Kp` operators & box/mapped kernels, boundary rows, solves |
| [mg/](mg/README.md) | 11 | 3 468 | multigrid hierarchy, V-cycle, pressure preconditioner, S1 inner solves, saddle Krylov |
| [amr/](amr/README.md) | 12 | 2 974 | gradient-jump, field-level, and weighted `:composite` indicators, balanced adaptivity policy |
| [driver/](driver/README.md) | 31 | 9 021 | modular time loop (`run.jl` + `run_*.jl`), Picard/Newton-MG (incl. Newton–FSSA), discrete adjoints, run config & restart guard, public API |
| [io/](io/README.md) | 13 | 3 403 | HDF5 checkpoint schema/save/load, VTU/VTP/PVD/HDF5+XDMF export, TOML schema/parse/save |
| [diagnostics/](diagnostics/README.md) | 12 | 3 146 | Nusselt, flow/volume/local mass conservation, work-dissipation & heat budget, exact residual, boundary flux, geodynamics (wall/CBF topo, gravity/geoid, plateness, seismic velocities) |

## Notes

- `QuaST.jl` is the only place that orders includes: definition-time references
  constrain it, while function bodies may call files included later. `physics/`
  is included in two blocks for that reason.
- Calls run down the layers. The accepted exceptions are the matrix-free
  operator/multigrid cycle (`stokes/` and `mg/`, confined to
  `stokes/solve_var_core.jl` and `stokes/solve_var_linear.jl`), the quadtree
  topology/balancer files that describe one object, and the coarsening
  gate/plan pair in `amr/`.
- Gates live in `test/`, runnable cards in `examples/`, timings in
  `benchmarks/`; none of them is loaded by the module.
