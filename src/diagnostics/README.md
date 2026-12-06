# diagnostics

The acceptance quantities read from a solved state. Every entry point
dispatches once on the stored geometry: the `CartesianBox` body is the
historical statement and the mapped body reads the geometry's metric and
physical height. None of these changes the state; the driver assembles the
`history.csv` columns from them in `driver/diagnostics_row.jl`.

## Files

| File | Lines | Responsibility |
|---|---:|---|
| `budget.jl` | 548 | Work/dissipation and the heat budget including latent and adiabatic terms, box, mapped, and axisymmetric. |
| `exact_residual.jl` | 140 | The exact constrained residual of the energy solve and the mapped base-curvature integral it subtracts. |
| `flow.jl` | 383 | Base-state advection, theta^2 div u, max divergence, surface velocity, Vrms and mean temperature, box, mapped, and axisymmetric. |
| `flux.jl` | 264 | Consistent boundary flux (CBF) of the temperature equation and the CBF Nusselt number. |
| `geodynamics.jl` | 1304 | Geodynamic observables: Zhong (1993) CBF normal stress & dynamic topography, 2-D Cartesian/cylindrical gravity/geoid anomalies & admittance, Tackley (2000) plate kinematics, and `ThermoTable` seismic velocities (`Vp`/`Vs`). |
| `level_stats.jl` | 81 | Per-level leaf/DOF and wall-strip statistics of the adaptive tree. |
| `nusselt.jl` | 348 | Wall Nusselt pair from the pointwise wall gradient and the energy Nusselt number, box, mapped, and axisymmetric. |

## Notes

- Two different estimators of the same wall flux live here: `nusselt.jl`
  differentiates the temperature at the wall (pointwise, the benchmark
  definition) and `flux.jl` sums the discrete residual (CBF, consistent with the
  budget). Do not compare them as if one were the other.
- Box bodies are historical, byte-pinned arithmetic; mapped bodies use
  `height`, `upward_velocity`, the mapped face metric and `total_measure`.
  Change both when a definition changes.
- The mapped bodies take the base state from `semquad_base_T(pr, g, x, y)` and
  `semquad_base_gradient(pr, g, x, y)`, so an annular run sees the radial
  log/H conduction state rather than the Cartesian quadratic in height.
- Sign convention: box wall bodies keep the historical positive-upward sign
  table; mapped wall bodies integrate the outward normal.
- `semquad_heat_budget` (`budget.jl`) feeds the history `closure` columns and
  `semquad_nu_cbf` (`flux.jl`) the optional consistent-boundary-flux columns;
  both are wired in `driver/diagnostics_row.jl`.
- They are read-only with respect to the state: the functions compute scalars or
  a record and write nothing.
- Where to change: a wall quantity in `nusselt.jl`/`flux.jl`, a volume/flow
  quantity in `flow.jl`, the energy bookkeeping in `budget.jl`, the residual in
  `exact_residual.jl`, AMR level output in `level_stats.jl`. New history columns
  are wired in `driver/diagnostics_row.jl`.
