<p align="right"><a href="../en/validation.md">English</a> · <a href="../zh/validation.md">中文</a></p>

# Validation evidence and scope

- **Type:** Explanation
- **Audience:** Researchers evaluating how thoroughly QuaST 0.2.0 is verified, how to interpret reported deviations and error bars, and where the solver's tested boundaries lie.
- **Prerequisites:** Familiarity with mantle convection benchmarks (Blankenbach, Tosi, King, Davies, van Keken) and basic grid-convergence concepts.
- **Outcome:** Clear understanding of what QuaST's benchmark and cross-code evidence proves, what remains verification-only, and what lies outside the solver's scope.

---

## How to read the evidence

QuaST's evidence separates into three distinct layers:

1. **Analytic and constitutive verification** confirms that discrete operators match the PDEs and boundary conditions they claim to solve.
2. **Published benchmark comparisons** measure whether the full time-stepping pipeline reproduces community consensus values across resolution ladders.
3. **Cross-code comparisons with ASPECT** measure how far two independent finite-element discretizations diverge on identical physics.

Four rules govern every number on this page:

- **A deviation is not an accuracy claim.** Wherever a uniform refinement ladder exists, QuaST reports the finest rung's Grid Convergence Index (GCI, Roache/Richardson with $r = 2$, $F\_s = 1.25$) alongside its deviation from the published reference. Observed order is quoted only when successive differences decay monotonically with constant sign; otherwise no GCI is claimed.
- **Volume diagnostics converge before wall fluxes.** `V_rms` and mean `T` are large-scale integrals that often match references to `< 0.1%` on coarse meshes. Wall `Nu` is a one-sided derivative inside a thin boundary layer and carries the resolution error.
- **Cross-code spreads include both sides.** Reference codes themselves differ (e.g., Firedrake and ASPECT differ by `0.07%` on annulus `Nu`). Comparison tolerances reflect that combined band, not a single-code error bar.
- **Provenance and baseline.** Every benchmark table below runs with default `eta_ref = 1` and `shear_modulus = 0` on Julia 1.12 (8 threads, 25 GB RAM) with fixed cards and no post-hoc tuning. Provenance records (command, card SHA-256, environment, log SHA-256, status) live in [benchmarks/results/](../../benchmarks/results/README.md); automated gate counts live exclusively in [test/README.md](../../test/README.md); CLI commands live in [Shipped examples reference](examples.md).

---

## Steady benchmarks

### Blankenbach et al. (1989)

All rows report the one-sided GLL top-wall flux (`Nu`, Family A) and volume `Vrms` driven to steady state. Records for 1a–2b are archived under [benchmarks/results/](../../benchmarks/results/README.md).

| Case | `Ra` | Viscosity | Level | Leaves | `Nu` | Reference | $\Delta$ | `Vrms` | $\Delta$ |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| 1a | $10^4$ | constant | 3 | 1 024 | 4.936942 | 4.884409 | +1.08% | 42.8638 | −0.00% |
| 1a | $10^4$ | constant | 4 | 4 096 | 4.897925 | 4.884409 | +0.28% | 42.8616 | −0.01% |
| 1a | $10^4$ | constant | 5 | 16 384 | 4.888163 | 4.884409 | **+0.08%** | 42.8724 | +0.02% |
| 1b | $10^5$ | constant | 3 | 1 024 | 10.988574 | 10.534095 | +4.31% | 193.2127 | −0.00% |
| 1b | $10^5$ | constant | 4 | 4 096 | 10.669987 | 10.534095 | +1.29% | 193.2139 | −0.00% |
| 1b | $10^5$ | constant | 5 | 16 384 | 10.568610 | 10.534095 | **+0.33%** | 193.2137 | −0.00% |
| 1c | $10^6$ | constant | 3 | 1 024 | 23.687756 | 21.972465 | +7.81% | 833.3367 | −0.08% |
| 1c | $10^6$ | constant | 4 | 4 096 | 23.037486 | 21.972465 | +4.85% | 833.9917 | −0.00% |
| 1c | $10^6$ | constant | 5 | 16 384 | 22.315960 | 21.972465 | **+1.56%** | 834.0082 | +0.00% |
| 2a | $10^4$ | $\eta = e^{-\ln(10^3) T}$ | 3 + walls 4 | 1 600 | 10.124814 | 10.066 | **+0.58%** | 479.695 | −0.15% |
| 2b | $10^4$ | temp. & depth | 3 | 640 | 7.248805 | 6.9299 | +4.60% | 170.213 | −0.90% |
| 2b | $10^4$ | temp. & depth | 3 + walls 4 | 1 120 | 7.212885 | 6.9299 | +4.08% | 170.633 | −0.65% |
| 2b | $10^4$ | temp. & depth | 4 + walls 5 | 4 000 | 6.992620 | 6.9299 | **+0.90%** | 171.634 | −0.07% |

- **Discretization uncertainty:** Case 1a measures observed order **1.999** and GCI **0.083%** (Richardson extrapolation `4.884906`, `+0.010%` vs `4.884409`). Case 1b measures order **1.652** and GCI **0.560%** (level-5 deviation `+0.33%` is `0.59 × GCI`). Case 1c is non-monotone across L3–L5, so no observed order or GCI exists; its `+1.56%` deviation is a percent-level bracket. Case 2a's separate uniform L1–L4 study gives order `1.271` and GCI `2.88%` (`Vrms` GCI `1.21%`).
- **Wall-strip impact and 2b caveat:** Uniform level-4 on 2b stalls at `+5.31%`, whereas adding level-5 wall strips reaches `+0.90%` at 4 000 leaves (`Nu_top`/`Nu_bot` agree to `0.39%`). That finest 2b run was terminated by the host OOM killer at step 7 550 before its closing summary ([blankenbach2b_nu-L3toL4_steady.md](../../benchmarks/results/blankenbach2b_nu-L3toL4_steady.md)), making 2b the least certain row in the table.
- **Agreement of the three Nusselt families on 2b (wall-refined L4):** wall gradient `6.9480` (`+0.26%`), steady CBF `6.9325` (`+0.04%`), energy `6.9330` (`+0.05%`) — spanning `0.22%` once the wall layer is resolved. See [Numerical design and solver trade-offs](explanation-architecture-solvers.md#why-three-nusselt-definitions-exist) for why these families differ on coarse walls.

### Tosi et al. (2015) viscoplastic benchmarks

Both cases run on a 32×32 box at $Ra\_{\mathrm{eff}} = Ra\cdot\eta\_0\cdot\eta\_{\mathrm{ref}} = 100$ (shipped default $\eta\_0 = 0.1$, $Ra = 1000$). Case 1 ([tosi1_nu-top-L3_steady.md](../../benchmarks/results/tosi1_nu-top-L3_steady.md)) reaches steady state; Case 5a adds a yield stress and enters a periodic limit cycle.

| Case | Quantity | QuaST | YACC (Table 2) | $\Delta$ (YACC) | 10/11-code median | $\Delta$ (median) |
|---|---|---:|---:|---:|---:|---:|
| 1 | `Nu_top` | 3.4216 | 3.4298 | **−0.24%** | 3.4214 | +0.007% |
| 1 | `Vrms` | 249.37 | 251.80 | **−0.96%** | 249.573 | −0.08% |
| 5a | period | 0.0783 | 0.0792 | **−1.1%** | 0.07686 | +1.9% |
| 5a | `Nu_top` min | 2.6924 | 2.6950 | **−0.1%** | 2.6899 | +0.09% |
| 5a | `Nu_top` max | 7.4889 | 7.2792 | +2.9% | 7.4030 | +1.2% |
| 5a | mean `T` min | 0.6505 | 0.6543 | −0.6% | 0.65102 | −0.08% |
| 5a | mean `T` max | 0.6686 | 0.6722 | −0.5% | 0.66921 | −0.09% |

Case 1 sits squarely on the 11-code median. Case 5a lands inside the 10-code periodic spread on period, `Nu_top` minimum, and mean `T` bounds; its `Nu_top` maximum (`7.4889`) sits `0.8%` above the highest participating code (`7.4314`). Because both runs are single-resolution (32×32 vs 64×64 reference) with no ladder, the community spread is the only available uncertainty band.

---

## The 2-D cylindrical annulus

This is the published isoviscous free-slip `Ra = 1e5` benchmark of Davies et al. (2022) and the ASPECT manual (`R0 = 1.22`, `R1 = 2.22`, closed periodic ring, Eq. 41 IC, Galerkin advection, Q2–Q1–Q2, `:rotation` gauge removing solid-body rotation). Published reference rows are Firedrake (`Nu = 9.541`, `V_RMS = 193.26` at 2048×512) and ASPECT (`Nu_T = 9.548`, `Nu_B = 9.584`, `V_RMS = 193.371`, `<T> = 0.382` at 1536×128).

All rungs run in damped steady-relaxation mode (`pic_relax = 0.5`; step-size invariance verified across `dt = 1e3..1e5` to `6.8e-8` in [annulus_steady-dt_L4_relaxation.md](../../benchmarks/results/annulus_steady-dt_L4_relaxation.md)) using `linear = :auto` (which selects matrix-free `:mg`; verified against `:direct` at 8×96 and 16×192 in [annulus_linear-paths_8x96-16x192.md](../../benchmarks/results/annulus_linear-paths_8x96-16x192.md)).

| Resolution | Leaves | Velocity DOFs | Driver clock | Peak RSS | Outer steps | `Nu_T` | `Nu_B` | `V_RMS` | `<T>` | $\Delta$ `Nu_T` vs ASPECT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16×192 | 3 072 | 25 344 | 113 s | 1.9 GB | 6 | 10.31665 | 10.26887 | 193.1271 | 0.382440 | +8.05% |
| 32×384 | 12 288 | 99 840 | 193 s | 2.3 GB | 6 | 9.89994 | 9.94385 | 193.2584 | 0.382464 | +3.69% |
| 64×768 | 49 152 | 396 288 | 424 s | 4.8 GB | 6 | 9.64611 | 9.66529 | 193.2601 | 0.382466 | +1.03% |
| 128×1536 | 196 608 | 1 579 008 | 1 391 s | 13.7 GB | 6 | 9.56743 | 9.57303 | 193.2599 | 0.382465 | **+0.20%** |

- **Convergence and GCI ([annulus_nu-t_128x1536_rung4.md](../../benchmarks/results/annulus_nu-t_128x1536_rung4.md)):** Observed order for `Nu_T` is **1.690** with finest-rung GCI **0.462%** (`Nu_B`: order `1.594`, GCI `0.597%`). The `+0.2035%` deviation vs ASPECT equals `0.44 × GCI`, consistent inside discretization uncertainty (`0.34–0.46%`; assuming `p = 2` yields Richardson `9.5412`, matching Firedrake's `9.541`). `V_RMS` and `<T>` already agree to `< 0.13%` and `< 5e-4` across all rungs, and the top/bottom flux split shrinks to `0.06%` at 128×1536 (smaller than ASPECT's `0.38%`).
- **Curved-wall pin and invariance checks:** The dropped continuity row ($\int \nabla\cdot\mathbf u\,\mathrm dV$) measures `1e-17–1e-18` of the velocity scale across all rungs. Re-tessellating the base grid moves `Nu_T` by `2e-8` relative; rotating the IC by $\pi/8$ moves it by `-4e-8` relative; switching to `:skew` advection moves it by `+0.018%`.
- **What could not be run:** The 512×2048 Firedrake mesh (1 048 576 leaves) needs **66–72 GB** at the measured `63–69 kB/leaf` footprint against the host's 25 GB RAM. Steady relaxation also does not test the physical transient trajectory.

---

## Boundary conditions

Per-wall velocity (`:free`, `:rigid`, `:open`) and traction/flux data are checked against exact polynomial solutions where `Q2/Q1` discretization error vanishes and only linear-solver round-off remains:

| Check | Exact solution tested | Measured error |
|---|---|---|
| Traction-driven Couette | Top `:free` (`wall_t = 2`), other walls `:rigid`, side `wall_un` = `2y/3`, `eta = 3` | velocity `7.6e-15`, pressure `2.6e-12` |
| Open top normal traction | Rigid box + top `:open`, `wall_tn = T` → `u = 0`, `p = -T` | `max|u| = 3.6e-16`, `max|p+T|/T = 8.7e-15` |
| Open traction on remaining 3 walls | Bottom (`+T`), `xminus` (`+T`), `xplus` (`-T`) | relative `2.7e-15`, `7.3e-15`, `3.4e-15` |
| Plane Poiseuille channel | 2×1 `:rigid` inflow, no-slip top/bot, `:open` outflow (`wall_tn` + `wall_t`) | velocity `9.9e-15`, pressure `2.3e-13`, net flux `1.7e-16` |
| Regional subduction `validate` | 13 gated analytic checks through production driver | **13 / 13 pass** (`u = 1.4e-14`, `p = 1.3e-12`, flux `9.0e-16`) |

`LAST_SEMSTOKES_PRESSURE_GAUGE` automatically resolves to `:none` whenever any wall is `:open` and `:pin` on closed domains.

---

## Cross-code comparisons

### ASPECT 2.5.0-pre pinned runs

ASPECT comparisons ran inside Docker image `gassmoeller/aspect@sha256:e91937f39770efbc478699a62f41a1390644d40aec5d81b347cacbc4dae98cac` (**ASPECT 2.5.0-pre**, deal.II 9.4.0) using the optimized `aspect-release` binary (`17×` faster than the default `DEBUG` build on Blankenbach 2b: `0.0905` vs `1.56 s/step`). Full logs live in [logs/aspect_environment.txt](../../benchmarks/results/logs/aspect_environment.txt).

On matched 3 072-cell Q2–Q1–Q2 meshes (identical 25 344 velocity + 3 264 pressure + 12 672 temperature DOFs), both codes converge to the same interior state (all relative differences computed uniformly as `(QuaST - ASPECT) / ASPECT`):

| Case (3 072 cells) | Quantity | ASPECT ref 4 | QuaST 16×192 | Difference |
|---|---|---:|---:|---:|
| Davies 2.1 (`Ra = 1e4`) | `V_rms` / mean `T` | `46.2422496` / `0.382056192` | `46.24225` / `0.382056` | `+0.000001%` / `−0.00005%` |
| Davies 2.1 (`Ra = 1e4`) | `Nu_T` (CBF vs GLL grad) | `4.699036` | `4.862962` | `+3.49%` |
| Davies 2.2 (`Ra = 1e5`) | `V_rms` / mean `T` | `193.126704` / `0.382437930` | `193.12706` / `0.382440` | `+0.0002%` / `+0.0005%` |
| Davies 2.2 (`Ra = 1e5`) | `Nu_T` (CBF vs GLL grad) | `9.511780` | `10.316646` | `+8.46%` |

The interior state agrees to better than `1e-5` relative; the coarse-mesh `Nu_T` gap reflects Family C (ASPECT CBF) vs Family A (QuaST one-sided GLL derivative) on an under-resolved wall layer, and disappears as the mesh is refined.

- **Same-state realistic box import (`t_nd = 9.586e-4`):** Importing ASPECT's developed realistic state into QuaST and evaluating the same wall functional yields `Nu_top` `5.990543` vs `5.990543` (**0.000%**) and `Nu_bot` `-3.074986` vs `-3.075076` (**+0.003%**). Over the full `t_nd = 1e-3..5e-3` trajectory, top heat loss agrees within `0.005–0.9%` (cross-correlation ≥ `0.994`), while bottom flux reflects divergent boundary-layer histories (`−6.11%` CBF / `−8.44%` gradient early; `+6.05%` / `+5.83%` late).
- **Blob regression (`Ra = 1e8`, frame 25):** Classic QuaST `Tmax = 1.2644` vs ASPECT `1.2531` (`+0.9%`); the current balanced AMR regression (`symmetry = :x`) gives `1.257959253` (`+0.39%` vs ASPECT).
- **ASPECT image limitation:** Shipped ASPECT Davies cards abort at refinement 5 inside this pinned image (`AztecOO::Iterate error code -3`), so reproduced ASPECT records stop at refinement 4 ([aspc-davies-case11_nu-vrms_ref5.md](../../benchmarks/results/aspc-davies-case11_nu-vrms_ref5.md), [aspc-davies-case21_nu-vrms_ref4.md](../../benchmarks/results/aspc-davies-case21_nu-vrms_ref4.md), [aspc-davies-case22_nu-vrms_ref4.md](../../benchmarks/results/aspc-davies-case22_nu-vrms_ref4.md)).

### External literature benchmarks (King 2010, Davies 2.3, van Keken 1997)

Gated by `G303` and archived in [quast-external-benchmarks_u4.md](../../benchmarks/results/quast-external-benchmarks_u4.md):

| Benchmark | Resolution / method | Quantity | QuaST | Literature consensus | $\Delta$ |
|---|---|---|---:|---:|---:|
| King et al. (2010) ALA (`Ra=1e4`, `Di=0.25`) | 16×16 (`L4`, CBF) | `Nu` / `V_rms` / `<T>-T_s` | `4.4149` / `39.957` / `0.5149` | `~4.41` / `39.95–40.10` / `0.515` | `+0.11%` / `~0%` / `−0.01%` |
| King et al. (2010) TALA (`Ra=1e4`, `Di=0.25`) | 16×16 (`L4`, CBF) | `Nu` / `V_rms` / `<T>-T_s` | `4.4248` / `40.048` / `0.5127` | `~4.42` / `~40.05` / `~0.513` | `+0.11%` / `−0.01%` / `−0.05%` |
| King et al. (2010) ALA (`Ra=1e4`, `Di=0.50`) | 16×16 (`L4`, CBF) | `Nu` / `V_rms` | `3.8227` / `35.938` | `~3.82` / `~35.94` | `+0.07%` / `−0.01%` |
| Davies et al. (2022) Case 2.3 ($\eta = 1000^{-T}$) | 16×192 (CBF) | `Nu_T` / `V_rms` / `<T>` | `5.1149` / `79.314` / `0.5793` | `5.102` / `79.632` / `0.582` | `+0.25%` / `−0.40%` / `−0.46%` |
| van Keken et al. (1997) Case 1a (isoviscous RTI) | 32×32 (`L5`, PIC) | `Vrms_peak` / `t_peak` | `0.003122` / `218.8` | `~0.00309` / `208–220` | `+1.0%` (in PIC spread) |
| van Keken et al. (1997) Case 1b (`deta_C = 0.1`) | 16×16 (`L4`, PIC) | `Vrms_peak` / `t_peak` | `0.009579` / `77.0` | `~0.009–0.011` / `70–80` | `2.8×` faster than 1a |

### Modern community geodynamics benchmarks (Hager 1981, Crameri 2012, Schmeling 2008, Spiegelman 2016, van Keken 2008)

Gated by `G317` and archived with full resolution/averaging tables in [quast-modern-benchmarks_x2.md](../../benchmarks/results/quast-modern-benchmarks_x2.md):

| Benchmark | Physics / discretization | Key QuaST result | Published reference / consensus |
|---|---|---|---|
| Hager & O'Connell (1981) / Richards & Hager (1984) | `24×12` `:periodic_x` box, CBF topo & geoid kernels, `m = 1, 2, 4` | Isoviscous `max_err_G = 7.95e-5`; 30× layered `G(m=1) = +0.12586`, `G(m=4) = -0.00199` | Exact 4×4 propagator oracle (`+0.12597`, `-0.00205`), exact long-wavelength sign reversal |
| Crameri et al. (2012) Case 2 | ALE `FreeSurfaceBox` + FSSA + PIC (`28×7` + top ref., `0–20 Myr`) | `h_peak = 615.3 m` (`dt = 0.5 Myr`), `603.7 m` (`dt = 1.0 Myr`, `−1.9%`) | Community peak `~580–620 m` with post-peak decay |
| Schmeling et al. (2008) Case 1 | ALE `FreeSurfaceBox` + FSSA + PIC (`30×7`, `0–15 Myr`) | `z_tip(15 Myr)`: `580.7 km` (`:harmonic`), `264.8 km` (`:geometric`), `215.2 km` (`:arithmetic`) | Expected harmonic > geometric > arithmetic sinking hierarchy and trench depth (`−6.6` to `−4.4 km`) |
| Spiegelman et al. (2016) / Kaus (2010) | `24×6` brick (+ optional `refine_center` AMR), `:open` top, `:harmonic`/`:perzyna` VP + Rankine tensile cutoff (`:picard` / Walker–Ni `:anderson` / `:newton`, `:direct` / `:mg`) | Compression `phi = 0/30`: `44.55 / 33.23 deg`; extension + `10 MPa` cutoff: `p_min = -10.3 MPa`, `−31%` peak stress | Coulomb/Arthur angles (`45 / 30–37.5 deg`), strong localization (`218–635×`), tensile cap active |
| van Keken et al. (2008) Cases 1a & 2a | `1 469` AMR thermal + `160` body-fitted wedge Stokes leaves | Case 1a Stokes: `371.6 / 498.8 / 857.5 C`; Case 2a olivine: `544.6 / 597.5 / 1003.2 C` | Consensus: 1a `388.2 / 503.7 / 854.3 C`; 2a `580.7 / 607.1 / 1003.2 C` (`+0.003%` wedge norm) |

Additionally, transient two-phase Darcy–Stokes porosity migration (`TwoPhaseModel`, `G318`) reproduces the analytic 1-D Barcilon & Richter (1986) / Dannberg & Heister (2016) solitary porosity wave to `2.40%` wave speed and `0.21%` peak amplitude while conserving total porosity mass to `1.2e-15`.

---

## Viscoelasticity, `eta_ref`, and automated regression gates

### Self-consistency checks (`shear_modulus > 0` and `eta_ref`)

- **Maxwell stress transfer & replay:** AMR transfer is **bit-identical**; 20-step history replay from recorded `(dt, u, theta)` is **bit-identical**.
- **Objective co-rotation:** Principal-axis error under solid-body rotation is **1.6e-9 rad** with co-rotation vs $\pi/4$ without it.
- **Variable time steps:** Uniform, 10× alternating, and random step sequences show observed temporal order **1.988–1.997**.
- **Reference-viscosity invariance:** Scaling the viscosity law and `eta_ref` together shifts history by `2.6e-15` (L2-relative) and `theta` by `6.3e-16`; scaling the law alone shifts `Vrms` by `1/c`. Both `:picard` and `:newton` apply `eta_ref` consistently (`G257`, `G304`).

### Automated verification gates and provenance

The automated regression suite ([test/README.md](../../test/README.md)) protects every solver path and extended physics module with analytic checks, manufactured-solution convergence orders, discrete conservation identities, checkpoint round-trips, and nine bitwise state-dump anchors (`0dda6974…545c`, [dump_state-hashes_p2.md](../../benchmarks/results/dump_state-hashes_p2.md)). Dedicated verification gates cover matrix-free Newton–MG orthogonality (including inner GMRES-MG on nonsymmetric `K + Kgeo`), time-dependent and Neumann/Robin thermal BCs, multi-lithology `MaterialModel` + 2-D `ThermoTable` driving, geodynamic observables, ALE `FreeSurfaceBox`/`FreeSurfaceAnnulus` + Newton–FSSA + surface processes + two-mesh conservative CG ALE across all six CG solvers, DG-SEM (with Piola ALE GCL and local BFS conservative limiter)/CG-EV/volume-weighted conservative PIC parity, VEP return mapping + exact dissipation + tensile cutoff + Eulerian stress advection (including axisymmetric cylindrical tensor diffusion) + Peierls + TR-BDF2 grain-size damage, horizontally periodic boxes (`:periodic_x`), `SemDGP` + `AxisymmetricShell`, partial melting, steady and transient Boussinesq/ALA coupled two-phase Darcy–Stokes compaction with porosity/volatile transport, 1-D core cooling, safe compiled TOML expressions + declarative postprocessors + CLI, deterministic threading, overlapping velocity-patch Vanka GMG smoothers (plus standalone coupled `(u, p)` Vanka), Walker–Ni QR Anderson acceleration, and direct plus zero-sparse-`K` matrix-free MG discrete steady/transient/Revolve adjoints with Hilbert-space L-BFGS inversion. See [test/README.md](../../test/README.md) for the exact gate list and [docs/paper/availability.md](../paper/availability.md) for release archive status.

---

## Scope and limits

### What QuaST does not cover

- **Three dimensions:** The quadtree, tensor-product elements, and Stokes assembly are strictly 2-D (2-D axisymmetric spherical shells with exact $2\pi r\_c$ geometry and hoop strain $u\_r/r\_c$ are supported via `AxisymmetricShell`).
- **3-D spherical shells or unstructured meshes:** Supported domains are `CartesianBox`, `AffineBox`, `CurvedBox`, `PolarAnnulus`, `AxisymmetricShell`, `FreeSurfaceBox`, and `FreeSurfaceAnnulus`.
- **Full compressibility:** Boussinesq and anelastic (TALA/ALA, including 2-D `ThermoTable` EOS) only; no acoustic waves or full compressible mass evolution.
- **Finite-strain elasticity:** Infinitesimal co-rotational Maxwell viscoelasticity and true VEP trial-stress return mapping only.
- **Distributed-memory MPI:** Single-node shared-memory threading only. Host RAM sets the mesh ceiling (e.g., 512×2048 annulus exceeds 25 GB).

### Verified vs independently validated

Published external benchmarks validate steady Boussinesq convection (Blankenbach 1a–2b), viscoplastic steady/periodic convection (Tosi 1, 5a), isoviscous and variable-viscosity annular convection (Davies 2.1, 2.2, 2.3), compressible TALA/ALA convection (King 2010), thermochemical Rayleigh–Taylor instability (van Keken 1997 1a/1b), 2-D dynamic topography and geoid kernels (Hager & O'Connell 1981 / Richards & Hager 1984), ALE free-surface plume uplift and spontaneous subduction (Crameri et al. 2012 Case 2; Schmeling et al. 2008 Case 1), viscoplastic shear-band localization (Spiegelman et al. 2016 / Kaus 2010), subduction-zone thermal structure (van Keken et al. 2008 Cases 1a & 2a), and 1-D two-phase compaction solitary waves (Barcilon & Richter 1986 / Dannberg & Heister 2016).

Phase transitions with latent heat, strain weakening, curved-wall `:rigid`/`:open` BCs, nonzero internal heating $H \neq 0$, Maxwell/VEP viscoelasticity (including Eulerian stress advection and exact VEP dissipation), Peierls/grain-size kinetics, Katz partial melting feedback, volatile transport, 1-D core cooling, ALE nonlinear/fluvial surface processes, Revolve/L-BFGS inversion, and AMR impact on steady benchmarks are **verified** by analytic solutions, manufactured convergence, conservation identities, and same-group tests rather than independent published benchmark tables. Always run a resolution check on the target observable before reporting numbers in a new physical regime.
