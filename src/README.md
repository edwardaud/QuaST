# src

One Julia module. `QuaST.jl` fixes the include order and the export list, every
other file is loaded by it, and nothing under `src/` runs on its own. The tree
is eight folders holding 210 files plus `QuaST.jl` (717 lines): 211 files and
62 079 lines, with every implementation file under 650 lines. The six layers
below say what may call what; the folders group the files by the object they
act on. Read [architecture](../docs/architecture.md) for the include order, the
dependency rules and the path of one time step.

## Layers

| Layer | Owns | Lives in |
|---|---|---|
| 1 Data and mathematical primitives | GLL/quadrature, `FEData`, guards, `SolverContext`, the quadtree (closed and `:periodic_x` / `:periodic_theta`), face table and balancer, the `Q_p` space (`SemQuad`) and discontinuous `P_{-(p-1)}` space (`SemDGP`), constraints, evaluation, transfer, strain-rate/spin reconstructions, deterministic threading | `core/` except the geometry/ALE group, `core/wall_strip.jl` and `core/poisson.jl` |
| 2 Geometry and mapping | the seven geometry types (`CartesianBox`, `AffineBox`, `CurvedBox`, `PolarAnnulus`, `AxisymmetricShell`, `FreeSurfaceBox`, `FreeSurfaceAnnulus`), maps/metrics/face metrics/curvature/cache/measures/topology, unified 1-D ALE splines (`ale_spline.jl`), harmonic/weighted-Laplace ALE smoothing (`ale_harmonic.jl`), inference budget (`geometry_max_methods.jl`), wall strips and wall-graded tree builders, the mapped base states | `core/geometry_*.jl`, `core/ale_spline.jl`, `core/ale_harmonic.jl`, `core/wall_strip.jl`, `physics/annulus_base.jl` |
| 3 Discretization | Taylor–Hood and discontinuous-pressure (`SemDGP`) Stokes assembly and operators (including matrix-free `K`/`Kgeo`/`Kgeo'`/`Kp` and implicit FSSA `fssa.jl`), coupled transient two-phase Darcy–Stokes compaction, energy operators, latent JVP, Eulerian DG-SEM/CG-EV composition, Eulerian Maxwell stress advection, gradient-jump and weighted `:composite` AMR indicators, the Poisson verification operator | `stokes/`, `physics/energy*.jl`, `physics/entropy_viscosity*.jl`, `physics/dg_*.jl`, `physics/composition_ev.jl`, `physics/maxwell_advect.jl`, `physics/two_phase_*.jl`, `amr/indicator*.jl`, `core/poisson.jl` |
| 4 Linear solvers | `:auto` selector, direct solve, Krylov, multigrid hierarchy with Jacobi/SGS/Vanka patch smoothers, coupled Vanka smoother, pressure blocks, S1 inner solves, saddle solve | `stokes/`, `mg/` |
| 5 Physics | parameter card, EOS/reference state and `ThermoTable` (plus loaders), `MantleScales`, viscosity/Peierls/composite/plastic (with Rankine tensile cutoff)/weak-zone laws, VEP return mapping and exact dissipation, grain-size kinetics/transport, `MaterialModel` multi-lithology types/mixing, phases and latent heat, Katz (2003) partial melting, coupled transient two-phase porosity/volatile transport, 1-D core cooling, surface processes and ALE kinematics, Maxwell update, weakening, thermochemical PIC tracers and particle-borne history | `physics/` (except the energy/composition/stress-advection/two-phase discretization and `annulus_base.jl`) |
| 6 Driver and services | time loop and modular run stages (`run_*.jl`), Picard & full-orthogonality Newton-MG (incl. Newton–FSSA), discrete steady/transient/Revolve Stokes–energy adjoints and Hilbert-space L-BFGS inversion, AMR policy, checkpoints, VTU/VTP/PVD/XDMF export, TOML cards with safe compiled math expressions (`expr_*.jl`, `toml_run.jl`), declarative postprocessing and depth profiles (`postprocess.jl`), geodynamic diagnostics (CBF dynamic topography, gravity/geoid, plateness, seismic velocities), public API | `driver/`, `amr/` policy, `io/`, `diagnostics/` |

## Folders

| Folder | Files | Lines | Read it for |
|---|---:|---:|---|
| [core/](core/README.md) | 33 | 8 830 | quadrature, quadtree/faces/balancer (closed and `:periodic_x`/`:periodic_theta`), geometry (`AxisymmetricShell`, `FreeSurfaceBox`, `FreeSurfaceAnnulus`, `ale_spline.jl`, `ale_harmonic.jl`), `SolverContext`, `SemQuad`/`SemDGP` spaces, constraints, strain rate, deterministic threading |
| [physics/](physics/README.md) | 58 | 15 565 | parameter card, material/Peierls/composite/tensile-plastic laws, VEP return mapping & dissipation, Eulerian Maxwell stress advection, grain-size kinetics/transport, `MaterialModel`, `MantleScales`, `ThermoTable`, energy operators/BCs, surface processes & ALE kinematics, Katz melting, steady/transient two-phase compaction (`TwoPhaseModel`), 1-D core cooling, PIC tracers, DG-SEM/CG-EV |
| [stokes/](stokes/README.md) | 32 | 10 579 | Taylor–Hood and discontinuous `SemDGP` assembly, implicit FSSA (`fssa.jl`), matrix-free `K`/`Kgeo`/`Kgeo'`/`Kp` operators & box/mapped kernels, boundary rows, `:rotation`/`:x_translation` gauges, solves |
| [mg/](mg/README.md) | 12 | 4 039 | multigrid hierarchy, V-cycle, overlapping & coupled Vanka smoothers (`vanka.jl`), pressure preconditioner, S1 inner solves, saddle Krylov |
| [amr/](amr/README.md) | 12 | 2 986 | gradient-jump, field-level, and weighted `:composite` indicators, balanced adaptivity policy |
| [driver/](driver/README.md) | 33 | 10 580 | modular time loop (`run.jl` + `run_*.jl`), Picard/Newton-MG (incl. Newton–FSSA), discrete/Revolve adjoints (`adjoint_revolve.jl`), L-BFGS inversion (`adjoint_inversion.jl`), run config & restart guard, public API |
| [io/](io/README.md) | 17 | 4 930 | HDF5 checkpoint schema/save/load, VTU/VTP/PVD/HDF5+XDMF export, safe math expression compiler (`expr_*.jl`), TOML schema/parse/save/run (`toml_*.jl`) |
| [diagnostics/](diagnostics/README.md) | 13 | 3 853 | Nusselt, flow/volume/local mass conservation, work-dissipation & VEP energy partition, heat budget, exact residual, boundary flux, depth profiles & declarative postprocessors (`postprocess.jl`), geodynamics (wall/CBF topo, gravity/geoid, plateness, seismic velocities) |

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
