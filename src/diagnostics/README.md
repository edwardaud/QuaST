# diagnostics

The acceptance quantities and geodynamic observables read from a solved state.
Every entry point dispatches once on the stored geometry: the `CartesianBox`
body is the historical statement and the mapped body reads the geometry's
metric and physical height. None of these changes the state; the driver
assembles the `history.csv` columns from them in `driver/diagnostics_row.jl`.

## Files

| File | Lines | Responsibility |
|---|---:|---|
| `dynamic_topography.jl` | 198 | Zhong, Gurnis & Hulbert (1993) consistent boundary flux (CBF) normal stress (`semquad_cbf_normal_stress`) and dynamic topography (`semquad_dynamic_topography`). |
| `exact_residual.jl` | 143 | Exact constrained residual of the energy solve and mapped base-curvature integral it subtracts. |
| `flow.jl` | 466 | Base-state advection, `theta^2 div u`, max divergence, surface velocity, `Vrms`, mean temperature, and elementwise `SemDGP` local mass conservation (`semquad_local_mass_conservation`). |
| `flux.jl` | 264 | Consistent boundary flux (CBF) of the temperature equation and CBF Nusselt number. |
| `geodynamics_wall.jl` | 271 | Shared wall-node geometry extraction, arc-length quadrature weights, and Stokes residual assembly helpers for geodynamic observables. |
| `gravity_geoid.jl` | 339 | 2-D Cartesian cosine/Fourier and `PolarAnnulus` cylindrical harmonic gravity/geoid anomalies and admittance (`semquad_gravity_geoid`). |
| `heat_budget.jl` | 397 | Volume integrals of the heat budget including latent and adiabatic terms (`semquad_heat_budget`), box, mapped, and axisymmetric. |
| `level_stats.jl` | 81 | Per-level leaf/DOF and wall-strip statistics of the adaptive tree. |
| `nusselt.jl` | 348 | Wall Nusselt pair from the pointwise wall gradient and the energy Nusselt number, box, mapped, and axisymmetric. |
| `plate_kinematics.jl` | 214 | Tackley (2000) surface plateness, mobility, and convergent/divergent boundary detection (`semquad_plate_diagnostics`). |
| `postprocess.jl` | 560 | Exact quadrature-weighted radial/depth profiles (`semquad_depth_profile`), CSV writers (`write_depth_profile_csv`, `write_history_csv`), and declarative per-step callback builder (`PostprocessConfig`, `make_postprocess_callback`). |
| `seismic.jl` | 278 | 2-D `ThermoTable` seismic velocity (`Vp`/`Vs`) and density/anomaly field diagnostics (`semquad_seismic_velocities`). |
| `work_dissipation.jl` | 294 | Buoyancy work `W`, viscous dissipation `U` (`semquad_work_dissipation`), and exact VEP elastic/viscous/plastic energy partition (`semquad_vep_energy_partition`), box, mapped, and axisymmetric. |

## Notes

- Two different estimators of the same wall flux live here: `nusselt.jl`
  differentiates the temperature at the wall (pointwise, the benchmark
  definition) and `flux.jl` sums the discrete residual (CBF, consistent with the
  budget). Do not compare them as if one were the other.
- Box bodies are historical, byte-pinned arithmetic; mapped bodies use
  `height`, `upward_velocity`, the mapped face metric and `total_measure`.
  Change both when a definition changes.
- `semquad_heat_budget` (`heat_budget.jl`) feeds the history `closure` columns
  and `semquad_nu_cbf` (`flux.jl`) feeds the optional CBF columns; both are
  wired in `driver/diagnostics_row.jl`.
- All diagnostics are read-only with respect to solver state.
- Where to change: wall heat flux in `nusselt.jl`/`flux.jl`; flow/mass
  conservation in `flow.jl`; work/heat budgets in `work_dissipation.jl`/
  `heat_budget.jl`; geodynamic observables in `geodynamics_wall.jl`/
  `dynamic_topography.jl`/`gravity_geoid.jl`/`plate_kinematics.jl`/`seismic.jl`.
