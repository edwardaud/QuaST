<p align="right"><a href="../en/examples.md">English</a> · <a href="../zh/examples.md">中文</a></p>

# Shipped examples reference

- **Type:** Reference
- **Audience:** Users looking up the exact CLI commands, modes, environment knobs, expected outputs, and wall clocks of the runnable scripts under `examples/`.
- **Prerequisites:** QuaST instantiated once via `julia --project=. -e 'using Pkg; Pkg.instantiate()'`.
- **Outcome:** Canonical command-and-check catalogue for every shipped example script in QuaST 0.2.0.

---

## Execution conventions

- Run every command from the repository root in a POSIX shell.
- Assign a dedicated scratch directory per run via `CASE_OUT` (box and regional scripts), `ANN_REAL_OUT` (annulus realistic demo), or `BLOB_OUT` (blob regression). Defaults write under `out_julia/`, which git ignores.
- Wall clocks are measured on Julia 1.12 with 8 threads and 25 GB RAM. The first `run_semquad_simulation` call in a fresh process adds ~60–70 s of JIT compilation ("cold"); subsequent calls in the same process are "warm". The direct sparse solver is serial inside the process.
- Full parameter definitions live in [Configuration, schemas, and outputs reference](reference-config.md); benchmark uncertainty and GCI analyses live in [Validation evidence and scope](validation.md).

---

## Canonical runnable catalogue

| Case | Command | 8-thread wall clock | Reference check |
|---|---|---|---|
| Realistic box, smoke | `CASE_OUT=out_julia/demo_smoke julia --project=. --threads=8 examples/case_realistic_2d.jl smoke` | ~2 min cold; 47.6 s warm | `Nu_top = 5.999881`, `leaves = 2644` |
| Realistic card on the annulus | `ANN_REAL_OUT=out_julia/annulus_realistic/quast_theta_cap30 ANN_REAL_STEPS=60000 ANN_REAL_TSTOP=1.2e-4 ANN_REAL_FRAME=5 ANN_REAL_MAXLEAVES=30000 ANN_REAL_LINEAR=direct ANN_REAL_CHECKPOINT=out_julia/annulus_realistic/quast_theta_cap30.h5 ANN_REAL_CHECKPOINT_EVERY=100 julia --project=. --threads=8 examples/annulus_realistic_demo.jl` | 6.6 h | `ANNULUS_REALISTIC_RESULT`, `steps=833`, `leaves_final=29872` |
| Blankenbach 2b, level 3 | `julia --project=. --threads=8 examples/benchmark_cases.jl 2b 3 0.2` | 20 530 s (~5.7 h) | `Nu_top = 7.248805`, `Nu_top`/`Nu_bot` within 0.03% |
| 2-D annulus benchmark, 32×384 | `ANN_CFL=0 ANN_DT0=1e3 ANN_MAXPIC=25 ANN_PIC_RELAX=0.5 ANN_TMIN=0 ANN_WINDOW=3 ANN_TSTOP=1e12 ANN_CKPT_DIR=out_julia/ann_ckpt julia --project=. --threads=8 examples/annulus_benchmark.jl 32x384` | 193 s driver; ~4 min total | `steady=1`, `Nu_T = 9.89994` |
| External benchmarks (King / Davies 2.3 / van Keken) | `julia --project=. --threads=4 examples/benchmark_external.jl king` (or `davies`, `vankeken`, `all`) | ~1–4 min per suite | King ALA `Di=0.25`: `Nu_cbf = 4.4149`, `Vrms = 39.957` |
| Modern community benchmarks (Hager / Crameri / Schmeling / Spiegelman / van Keken 2008) | `julia --project=. --threads=4 examples/benchmark_modern.jl all` (or `hager`, `crameri`, `schmeling`, `spiegelman`, `vankeken`) | ~230 s total (4 threads) | Hager `G(m=1, 30x) = +0.12586`; Crameri `h_peak = 615.3 m`; van Keken 2a `||T_wedge|| = 1003.23 C` |
| Adaptive blob regression | `julia --project=. --threads=8 examples/run_blob_kelly_1024.jl` | 99 s; ~2 min total | `Tmax25 = 1.257959253` + two SHA-256 digests |
| Regional channel (Poiseuille) | `julia --project=. --threads=8 examples/channel_flow_2d.jl` | 0.04 s warm; ~1 min cold | `err_u = 1.832e-14`, `err_p = 4.567e-13` |
| Regional subduction, `validate` | `julia --project=. --threads=8 examples/subduction_2d.jl validate` | 15 s warm | 13 of 13 checks pass |

---

## Production box card (`examples/case_realistic_2d.jl`)

- **Physics & mesh:** 2.5×1 Cartesian box, `H = 10`, nominal `Ra = 1e5` at the composite calibration point, composite isostress rheology, 410 km and 660 km phase transitions with per-phase latent heat, `p = 2` balanced AMR every 5 steps, 10 000-leaf cap.
- **Modes:** `smoke`, `short`, `spinup`, `freeze`, `wallrefine`, `resume`, `symseed`. All `CASE_*` environment variables are listed in [Configuration, schemas, and outputs reference](reference-config.md#examplescase_realistic_2djl-environment-variables).
- **Smoke terminal check:**

```text
[case] final: Nu_top=5.999881 Nu_bot=-4.029590 Vrms=6.808435e+03 meanT=1.333328 closure=-8.794e-04 leaves=2644 N=11233
```

- **Maxwell viscoelastic smoke variant:**

```bash
CASE_OUT=out_julia/demo_ve CASE_STEPS=10 CASE_SHEAR_MODULUS=3.55e6 \
  julia --project=. --threads=8 examples/case_realistic_2d.jl smoke
```

Header prints `eta_ref=1 shear_modulus=3.55e+06`, plus Maxwell regime reports at the first stress step and at exit.

- **Spin-up and continuation modes:** `spinup` checkpoints every 200 steps; `freeze <ckpt.h5>` sets `amr_every = 0` on a fresh `CASE_OUT`; `resume <ckpt.h5>` retains AMR on a fresh `CASE_OUT`. `CASE_STEPS` is an absolute step target.

---

## Realistic card on the annulus

Script: `examples/annulus_realistic_demo.jl`.

- **Physics & mesh:** Production rheology and phase transitions mapped onto a closed periodic ring (`R0 = 1.22`, `R1 = 2.22`, gap `d = 1`, free slip). Helper definitions live in `examples/annulus_realistic_card.jl`.
- **AMR settings:** Balanced cycle every 5 steps, `theta` indicator, `refine_frac = 0.2`, wall strip width `0.1` at minimum level 5, `max_level = 7`, 30 000-leaf cap, **cap-aware max-level fallback enabled** (card default; library default remains `false`).
- **Measured production result (8 threads):** 833 steps to `t_nd = 1.200909e-4`, 29 872 final leaves (peak 29 998), 43 fallback cycles, `Ra_interior = 3.501e7`, 6.6 h wall clock. Checkpoints every 100 steps; resume via `ANN_REAL_RESTART`.
- **Base-flux caveat:** With `H = 10` on the annulus, the conductive radial base flux reverses at `R0`, so `Nu_T` and `Nu_B` are undefined by construction. The script sets `nu_undefined = :nan`, logs one warning, disables steady-state termination, and tracks `V_rms`, mean `T`, and `T_max`. Per-frame provenance is recorded in [quast_vs_aspect_annulus_demo.json](../assets/quast_vs_aspect_annulus_demo.json).

---

## Blankenbach and Tosi benchmarks (`examples/benchmark_cases.jl`)

- **Invocation:** `julia --project=. --threads=8 examples/benchmark_cases.jl <case> <level> <tstop>`
- **Supported cases:** `1a`, `1b`, `1c`, `2a`, `2b`, `tosi1`, `tosi5a`.
- **Optional environment knobs:** `CASE_WALLMIN` (minimum level on wall strip and wall rows), `CASE_INITREF=1` (one initial-condition adaptation pass), `CASE_CKPT_DIR` (directory for checkpoints).
- **Example wall-refined 2b command:**

```bash
CASE_WALLMIN=5 CASE_INITREF=1 julia --project=. --threads=8 examples/benchmark_cases.jl 2b 4 0.2
```

- **Level-3 2b terminal line:**

```text
[2b] steps=5492 t=2.0001e-01 wall=20530 s  Nu_top=7.248805 Nu_bot=7.250974 Vrms=170.213063  leaves=640
```

---

## 2-D annulus benchmark (`examples/annulus_benchmark.jl`)

- **Card:** Isoviscous Boussinesq `Ra = 1e5`, `R0 = 1.22`, `R1 = 2.22`, free slip, periodic ring, Davies et al. (2022) Eq. 41 initial condition.
- **Resolutions:** `16x192`, `32x384`, `64x768`, `128x1536`, plus `demo` (earlier isoviscous visualization clip, not a benchmark).
- **Steady-relaxation environment knobs:** `ANN_CFL=0`, `ANN_DT0=1e3`, `ANN_MAXPIC=25`, `ANN_PIC_RELAX=0.5`, `ANN_TMIN=0`, `ANN_WINDOW=3`, `ANN_TSTOP=1e12`, `ANN_CKPT_DIR` (rerun the same command to resume an interrupted run). Omitting `ANN_*` runs a time-accurate `CFL = 1` transient.
- **32×384 terminal check:**

```text
ANNULUS_RESULT L5 nx=32 ny=384 ... steps=6 ... NuT=9.899941 NuB=9.943853 Vrms=193.25842 meanT=0.382464 ... steady=1 ...
ANNULUS_DEV NuT_vs_aspect=3.6860% ... Vrms_vs_aspect=-0.0582% ... dNu_rel=-0.4426%
```

---

## External published benchmarks (`examples/benchmark_external.jl`)

- **Invocation:** `julia --project=. --threads=4 examples/benchmark_external.jl [king|davies|vankeken|all]`
- **Sub-suites and expected scalars:**

| Selector | Benchmark | Resolution / method | Expected values |
|---|---|---|---|
| `king` | King et al. (2010) compressible convection (`Ra = 1e4`, `Di = 0.25, 0.50`, TALA & ALA) | 16×16 (`L4`), CBF | ALA `Di = 0.25`: `Nu_cbf = 4.4149`, `Vrms = 39.957`; TALA `Di = 0.25`: `4.4248` / `40.048`; ALA `Di = 0.50`: `3.8227` / `35.938` |
| `davies` | Davies et al. (2022) Case 2.3 (`Ra = 1e3`, $\eta = 1000^{-T}$) | 8×96 and 16×192, damped relaxation, CBF | 16×192: `Nu_T = 5.1149`, `Nu_B = 5.1079`, `Vrms = 79.314`, `<T> = 0.5793` |
| `vankeken` | van Keken et al. (1997) Rayleigh–Taylor 1a & 1b (`Lx = 0.9142`, PIC tracers) | 32×32 (`L5`, CLI default) / 16×16 (`L4`), 25 tracers/leaf | 1a (`L5`, `deta_C = 1`): `Vrms_peak = 0.003122` (`t_peak = 218.8`); 1b (`deta_C = 0.1`): `0.009579` (`t_peak = 77.0` at `L4`) / `0.008964` (`t_peak = 74.0` at `L5` `:lumped`) |

---

## Modern community geodynamics benchmarks (`examples/benchmark_modern.jl`)

- **Invocation:** `julia --project=. --threads=4 examples/benchmark_modern.jl [hager|crameri|schmeling|spiegelman|vankeken|all]`
- **Full-suite wall clock:** 229.8 s on 4 threads (Julia 1.12.7, including JIT); full measured tables are archived in [quast-modern-benchmarks_x2.md](../../benchmarks/results/quast-modern-benchmarks_x2.md) and gated by `G317`.

| Selector | Benchmark | Resolution / method | Expected values |
|---|---|---|---|
| `hager` | Hager & O'Connell (1981) / Richards & Hager (1984) topo & geoid kernels | `24×12` `:periodic_x` box (`Q2/Q1`), modes `m = 1, 2, 4` | Isoviscous `max_err_G = 7.95e-5`; 30× layered `G(m=1) = +0.12586` (exact `+0.12597`), `G(m=2) = +0.02230`, `G(m=4) = -0.00199` |
| `crameri` | Crameri et al. (2012) Case 2 rising plume (`0–20 Myr`) | `28×7` + `refine_top=1` (448 leaves), ALE `FreeSurfaceBox` + FSSA + 25 tracers/leaf | `h_peak = 615.3 m` at `15 Myr` (`dt = 0.5 Myr`); `603.7 m` at `dt = 1.0 Myr` (`-1.9%`, FSSA stable) |
| `schmeling` | Schmeling et al. (2008) Case 1 free subduction (`0–15 Myr`) | `30×7` (210 leaves), ALE `FreeSurfaceBox` + FSSA + PIC tracers | `z_tip(15 Myr)`: `580.7 km` (`:harmonic`), `264.8 km` (`:geometric`), `215.2 km` (`:arithmetic`); trench `-6.64` to `-4.42 km` |
| `spiegelman` | Spiegelman et al. (2016) / Kaus (2010) viscoplastic brick (`40×10 km`) | `24×6` (144 leaves), stress-free top `:open`, `:harmonic`/`:perzyna` VP + Rankine cutoff; supports `solver = :picard \| :anderson \| :newton`, `yield_damper_Pa_s`, `refine_center`, `:direct`/`:mg` | Compression `phi=0/30`: `44.55 / 33.23 deg`; extension `phi=30`, `yield_tensile=10 MPa`: `p_min = -10.3 MPa`, `max tau_top` reduced `31%` |
| `vankeken` | van Keken et al. (2008) Cases 1a & 2a subduction thermal structure | `1 469` AMR thermal leaves + `160` body-fitted wedge Stokes leaves | Case 1a Stokes: `371.6 / 498.8 / 857.5 C`; Case 2a olivine diff. creep: `544.6 / 597.5 / 1003.2 C` (`+0.003%` wedge norm) |

---

## Unified TOML & checkpoint CLI (`scripts/quast.jl`)

| Subcommand | Command | Outcome |
|---|---|---|
| `validate` | `julia --project=. scripts/quast.jl validate card.toml` | Validates TOML schema, compiles math expressions, builds mesh, and prints geometry/DOF summary. |
| `run` | `julia --project=. --threads=4 scripts/quast.jl run card.toml --out out_julia/run1` | Executes the card via `run_toml_card` with `[initial_condition]` and `[postprocess]` callbacks (supports `--maxsteps`, `--tstop`, `--verbose`, `--quiet`). |
| `inspect` | `julia --project=. scripts/quast.jl inspect state.h5` | Summarizes HDF5 checkpoint version, time/step, mesh DOFs, active physics channels, and config (also accepts `.toml`). |
| `export` | `julia --project=. scripts/quast.jl export state.h5 out.vtu --mode biquadratic` | Converts an HDF5 checkpoint directly to VTU or paired HDF5+XDMF (`--card`, `--mode`, `--ascii`). |

---

## Adaptive blob regression (`examples/run_blob_kelly_1024.jl`)

- **Card:** 1×1 free-slip box, `Ra = 1e8`, `H = 5`, two-exponent viscosity, Gaussian plume IC, `p = 4`, `:direct`, AMR every 5 steps, `max_level = 6`, `max_leaves = 1024`, 25 frames (`256×256`) every `4e-10` up to `t = 1e-8`.
- **Output knob:** `BLOB_OUT` (cleared automatically at start if it holds only previous blob outputs).
- **Terminal check (126 steps, 550 final leaves, `N = 9461`):**

```text
FINAL frames=25 end_theta_sha256=bfa166c1e41743f5322bd1c808830b7dda359d9206c311084b0f78318976f754 end_u_sha256=159b196c0a2e53eeec2de9c184368e992544dafd4cc4edee455ea2d700a810ee Tmax25=1.257959253
```

The SHA-256 digests pin the exact Julia 1.12 / BLAS / thread stack; `Tmax25` is the portable scalar check across platforms.

---

## Regional channel and subduction (`channel_flow_2d.jl`, `subduction_2d.jl`)

### `examples/channel_flow_2d.jl`

- **Card:** 2×1 constant-viscosity plane Poiseuille channel (`G = 2`, `p_out = 2`): `:rigid` inflow (`wall_un`), no-slip top/bottom, `:open` outflow (`wall_tn` + `wall_t`). Exact on `Q2/Q1`.
- **Terminal check:**

```text
[channel] steps=1 leaves=128 err_u=1.832e-14 err_uz=3.289e-14 err_p=4.567e-13 max|u|=0.250000
```

### `examples/subduction_2d.jl`

- **Card:** 2×1 kinematic thermal box (`Ra = 0`, prescribed inflow/top plate speed, `:open` trench outflow with `CASE_WALL_T=rate`). Outputs `checks.csv` and `history.csv` under `$CASE_OUT/<mode>/` (default `out_julia/regional_channel`).
- **Caveat:** No dipping slab interface, no free surface, and `Ra = 0` prescribes wall-driven flow; not directly comparable with dynamic-buoyancy subduction benchmarks.
- **Modes:**

| Mode | Command | 8-thread wall clock (warm) | Expected check |
|---|---|---|---|
| `validate` | `julia --project=. --threads=8 examples/subduction_2d.jl validate` | 15 s | 13 of 13 analytic checks pass |
| `rheology` | `julia --project=. --threads=8 examples/subduction_2d.jl rheology` | 409 s | `Nu_top = 31.383`, `Nu_bot = 0.212`, `delta(0.8) = 0.0522` |
| `phases` | `julia --project=. --threads=8 examples/subduction_2d.jl phases` | 463 s | Latent coefficients `-0.051193` and `+0.105288` |
| `full` | `julia --project=. --threads=8 examples/subduction_2d.jl full` | 154 s | `Nu_top = 31.374`, `Nu_bot = 0.283`, 7 frames |
| `converge` | `julia --project=. --threads=8 examples/subduction_2d.jl converge` | 149 s (`CASE_STEPS=60`) | Uniform L3 / L4 vs production-tree comparison |

---

## Calibration, import, and audit utilities

| Script | Purpose |
|---|---|
| `examples/calib_realistic_2d.jl` | Derives the composite-rheology prefactors embedded in `case_realistic_2d.jl`. |
| `examples/import_aspect_state.jl` | Converts an ASPECT box state into a QuaST HDF5 checkpoint for same-state comparison. |
| `examples/import_annulus_aspect_state.jl` | Converts an ASPECT closed-annulus state into a QuaST HDF5 checkpoint. |
| `examples/validate_aspect_mapping.jl` | Verifies dimensional mapping between `:composite` and ASPECT's diffusion–dislocation model. |
| `examples/nusselt_audit.jl` | Compares all three Nusselt definitions against the discrete energy budget. |
| `examples/nusselt_wall_functional_test.jl` | Checks algebraic equivalence between pointwise and CBF wall functionals on one element. |
| `examples/nu_cbf_compare.jl` | Historical provenance script comparing pointwise vs CBF flux on the realistic card. |
| `examples/amr_coarsen_gate_probe.jl` | Probes coarsening-gate behavior on the balanced AMR policy. |
| `examples/verify100_case.sh`, `verify100_compare.jl`, `verify100_ic_check.jl` | Three-arm (`:direct`, `:mg`, `:auto`) parity runner and comparator. |
| `examples/data/` | Tracked Blankenbach initial-condition fields (CC0-1.0). |
