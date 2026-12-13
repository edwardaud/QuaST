# Examples

Runnable cards and checks. Every command runs from the repository root after

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

Run a script as `julia --project=. examples/<script>` plus the arguments its
header documents, and set `CASE_OUT` (box cards) or `ANN_REAL_OUT` (the annulus
demonstration) to a scratch directory. Run output is written under `out_julia/`,
which git ignores.

The command-and-check reference is [docs/en/examples.md](../docs/en/examples.md)
([中文](../docs/zh/examples.md)): it gives the canonical case table, exact CLI
commands, wall clocks, and expected numbers. This page lists what each script
under `examples/` is for; the scripts themselves document their arguments,
settings, and outputs.

| Script | What it is for |
|---|---|
| [`case_realistic_2d.jl`](case_realistic_2d.jl) | The production 2.5 x 1 box card: composite rheology, two phase transitions with latent heat, adaptive mesh, seven modes. |
| [`annulus_realistic_demo.jl`](annulus_realistic_demo.jl) | The production card on the closed 2-D ring, for the tracked QuaST-vs-ASPECT clip; the card and physics helpers are in [`annulus_realistic_card.jl`](annulus_realistic_card.jl). |
| [`annulus_benchmark.jl`](annulus_benchmark.jl) | The published isoviscous 2-D annulus benchmark (Davies et al. 2022 / ASPECT), with the steady-relaxation mode and the `demo` preset of the earlier isoviscous clip. |
| [`benchmark_cases.jl`](benchmark_cases.jl) | One entry point for the published Blankenbach 1a-2b and Tosi 1/5a cases at a chosen level, with the wall rule as a knob. |
| [`benchmark_external.jl`](benchmark_external.jl) | External published benchmarks for compressible convection (King et al. 2010 TALA/ALA), variable-viscosity annulus convection (Davies et al. 2022 Case 2.3), and thermochemical Rayleigh–Taylor instability (van Keken et al. 1997 Cases 1a & 1b). |
| [`benchmark_modern.jl`](benchmark_modern.jl) | Five modern community geodynamics benchmarks: Hager & O'Connell (1981) / Richards & Hager (1984) kernels, Crameri et al. (2012) Case 2 ALE plume, Schmeling et al. (2008) Case 1 ALE free subduction, Spiegelman et al. (2016) / Kaus (2010) viscoplastic brick with tensile cutoff, and van Keken et al. (2008) Cases 1a & 2a subduction zones. |
| [`run_blob_kelly_1024.jl`](run_blob_kelly_1024.jl) | The 25-frame `Ra = 1e8` blob regression that pins the adaptive path. |
| [`channel_flow_2d.jl`](channel_flow_2d.jl) | The regional-channel demonstration: prescribed inflow, no-slip walls and an open outflow carrying the exact traction, against plane Poiseuille. |
| [`subduction_2d.jl`](subduction_2d.jl) | The regional kinematic thermal case, with `validate`, `rheology`, `phases`, `full` and `converge` modes. |
| [`calib_realistic_2d.jl`](calib_realistic_2d.jl) | Derivation of the composite-rheology prefactors that the production card carries as literals. |
| [`import_aspect_state.jl`](import_aspect_state.jl) | Build a QuaST checkpoint from an ASPECT state, for the same-state comparison. |
| [`import_annulus_aspect_state.jl`](import_annulus_aspect_state.jl) | The same import for the closed annulus. |
| [`validate_aspect_mapping.jl`](validate_aspect_mapping.jl) | Check the dimensional mapping of the `:composite` law onto ASPECT's diffusion-dislocation model. |
| [`nusselt_audit.jl`](nusselt_audit.jl) | Arbitration between the three wall-flux definitions against the scheme's own discrete budget. |
| [`nusselt_wall_functional_test.jl`](nusselt_wall_functional_test.jl) | The algebra relating the pointwise and consistent-boundary-flux functionals on one wall element. |
| [`nu_cbf_compare.jl`](nu_cbf_compare.jl) | The earlier pointwise-versus-CBF comparison on the production card, kept as the provenance of that study. |
| [`amr_coarsen_gate_probe.jl`](amr_coarsen_gate_probe.jl) | Coarsening-gate probe for the balanced AMR policy. |
| [`verify100_case.sh`](verify100_case.sh) | Launches one arm of the three-arm run (direct, multigrid, auto), compared against the production G run that shows the two linear paths agree; [`verify100_compare.jl`](verify100_compare.jl) compares the arms and [`verify100_ic_check.jl`](verify100_ic_check.jl) checks the shared initial condition. |
| [`data/`](data/README.md) | The tracked Blankenbach initial-condition fields; CC0-1.0. |

The older one-off Blankenbach 2b variants are gone; `benchmark_cases.jl` covers
them and reports the wall, CBF and energy families.
