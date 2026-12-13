# quast-modern-benchmarks: Hager & O'Connell (1981), Crameri et al. (2012) Case 2, Schmeling et al. (2008) Case 1, Spiegelman et al. (2016) Brick, and van Keken et al. (2008) Cases 1a & 2a

- **What was run.** Five modern community geodynamics benchmarks driven by
  `examples/benchmark_modern.jl` and gated by `test/t_g317_modern_benchmarks.jl`:
  1. **Hager & O'Connell (1981, JGR 86:4843-4867) / Richards & Hager (1984, JGR 89:5987-6002)**
     2-D Cartesian dynamic topography (`semquad_cbf_normal_stress`) and geoid
     (`semquad_gravity_geoid`) response kernels on horizontally periodic
     `CartesianBox(2.0; seam=:periodic_x)` (`24 x 12` = 288 leaves, Q2/Q1),
     compared mode-by-mode (`m = 1, 2, 4`) against the exact 4x4 Stokes
     propagator-matrix oracle for both isoviscous (`eta_ratio = 1`) and 30x
     stiffer lower mantle (`eta_ratio = 30`, `z_jump = 0.5`) structures.
  2. **Crameri et al. (2012, GJI 189:38-54) Case 2** rising buoyant plume
     beneath a 100 km viscous lithosphere (`2800 km x 700 km`, `g = 10 m/s^2`,
     `rho_m = 3300 kg/m^3`, `Delta rho_p = -100 kg/m^3`, `eta_lith = 1e23 Pa s`,
     `eta_m = 1e21 Pa s`, `eta_p = 1e20 Pa s`, `r_p = 50 km` at 300 km depth)
     solved with true ALE `FreeSurfaceBox`, implicit FSSA stabilization
     (`fs_theta = 1.0`), and Lagrangian PIC tracers (`per_leaf = 25`,
     `:cell_average`) across resolution (`28 x 7`, `28 x 7 + refine_top=1`) and
     time-step (`dt = 0.5, 1.0 Myr`) rungs from `t = 0` to `20 Myr`.
  3. **Schmeling et al. (2008, PEPI 171:198-223) Case 1** spontaneous free
     subduction of a 100 km dense viscous slab (`3000 km x 700 km`, `g = 9.81`,
     `rho_m = 3200`, `rho_s = 3300`, `eta_m = 1e21`, `eta_s = 1e23 Pa s`,
     pre-bent tip to 200 km depth) with true ALE `FreeSurfaceBox` (`30 x 7` =
     210 leaves, element-aligned to 100 km slab thickness) comparing `:harmonic`,
     `:geometric`, and `:arithmetic` viscosity averaging over `0-15 Myr`.
  4. **Spiegelman, May & Wilson (2016, G3 17:2291-2310) / Kaus (2010, GJI 181:109-120)**
     `40 km x 10 km` viscoplastic brick shear-band benchmark (`24 x 6` = 144
     leaves, `c = 40 MPa`, `phi = 0` and `30 deg`, lithostatic gravity
     `rho = 2700 kg/m^3`, stress-free top `:open`, central weak bottom notch,
     harmonic viscoplastic blend `eta_eff = (1/eta_bg + 1/eta_pl)^(-1)`) in
     compression and extension, including the Stage X1 Rankine/Griffith tensile
     cutoff (`yield_tensile = 10 MPa`).
  5. **van Keken et al. (2008, PEPI 171:187-197) Cases 1a & 2a** subduction
     zone thermal structure (`660 km x 600 km`, `v_slab = 5 cm/yr`,
     `kappa = 7.2727e-7 m^2/s`, `Pe = 1307.13`, 50 km overriding plate,
     50 Myr half-space cooling left inflow, `T_m = 1300 C`) using a corner-refined
     2:1 AMR thermal mesh (`1 469` leaves, `N = 6 203`) coupled to a body-fitted
     `_WedgeTrapezoid` mapped Stokes mesh (`160` leaves) for isoviscous corner
     flow (`case1a_stokes`) and nonlinear olivine diffusion creep (`case2a`,
     `A_d = 1.32043e9 Pa s`, `E = 335 kJ/mol`, harmonic cap `1e26 Pa s`).

- **Measured quantities.**

  **1. Hager & O'Connell (1981) / Richards & Hager (1984), `24 x 12` periodic box (288 leaves, `N = 1 200`):**

  | `eta_ratio` | Mode `m` | `k` | `K_top` (QuaST) | `K_top` (exact) | `K_bot` (QuaST) | `K_bot` (exact) | `G_geoid` (QuaST) | `G_geoid` (exact) | `|G - G_ref|` |
  |---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | 1.0 | 1 | 3.142 | -0.48741 | -0.48741 | -0.48741 | -0.48741 | -0.29801 | -0.29801 | 2.6e-6 |
  | 1.0 | 2 | 6.283 | -0.18263 | -0.18267 | -0.18263 | -0.18267 | -0.13757 | -0.13762 | 4.8e-5 |
  | 1.0 | 4 | 12.566 | -0.01559 | -0.01567 | -0.01559 | -0.01567 | -0.01332 | -0.01340 | 7.9e-5 |
  | 30.0 | 1 | 3.142 | -0.04923 | -0.04899 | -0.81847 | -0.82143 | **+0.12586** | **+0.12597** | 1.1e-4 |
  | 30.0 | 2 | 6.283 | -0.02246 | -0.02255 | -0.34055 | -0.33759 | **+0.02230** | **+0.02222** | 8.1e-5 |
  | 30.0 | 4 | 12.566 | -0.00427 | -0.00432 | -0.02748 | -0.02702 | -0.00199 | -0.00205 | 5.7e-5 |

  Summary: isoviscous `max_rel_Kt = 5.07e-3`, `max_err_G = 7.95e-5`; 30x layered
  `max_rel_Kt = 1.29e-2`, `max_rel_Kb = 1.70e-2`, `max_err_G = 1.13e-4`, exact
  Richards–Hager long-wavelength geoid sign reversal (`G > 0` for `m = 1, 2`,
  `G < 0` for `m = 4`).

  **2. Crameri et al. (2012) Case 2 rising plume ALE free-surface ladder (`0-20 Myr`):**

  | Grid & refinement | `dt` [Myr] | Leaves | `N` | `h_cbf0` [m] | `h_peak` [m] | `t_peak` [Myr] | `h_end` (20 Myr) [m] | Published Crameri (2012) |
  |---|---:|---:|---:|---:|---:|---:|---:|---|
  | `28 x 7`, `refine_top=0` | 0.5 | 196 | 855 | 294.8 | 617.0 | 18.0 | 607.8 | peak `~580-620 m` |
  | `28 x 7`, `refine_top=1` | 0.5 | 448 | 1 925 | 320.5 | **615.3** | 15.0 | 516.8 | peak `~580-620 m`, post-peak decay |
  | `28 x 7`, `refine_top=1` | 1.0 | 448 | 1 925 | 320.5 | **603.7** | 17.0 | 543.0 | FSSA 2x `dt` stability (`-1.9%` vs `dt=0.5`) |

  **3. Schmeling et al. (2008) Case 1 spontaneous free subduction (`30 x 7`, 210 leaves, `N = 915`, `0-15 Myr`):**

  | Viscosity averaging | `z_tip(0)` [km] | `z_tip(15 Myr)` [km] | Mean `v_sink` [cm/yr] | Trench `h_min` [m] | Published Schmeling (2008) behavior |
  |---|---:|---:|---:|---:|---|
  | `:harmonic` | 185.8 | **580.7** | 2.63 | -6 644.9 | fast decoupled sinking, deep trench |
  | `:geometric` | 185.8 | 264.8 | 0.53 | -5 066.0 | intermediate interface coupling |
  | `:arithmetic` | 185.8 | 215.2 | 0.20 | -4 419.2 | stiffened slab-mantle interface |

  **4. Spiegelman et al. (2016) / Kaus (2010) viscoplastic brick (`24 x 6`, 144 leaves, `N = 637`):**

  | Mode | `phi` [deg] | `yield_tensile` [MPa] | Measured `theta` [deg] | Coulomb / Arthur [deg] | Loc. ratio | `p_min` [MPa] | `max tau_top` [MPa] |
  |---|---:|---:|---:|---|---:|---:|---:|
  | `:compression` | 0.0 | `Inf` | **44.55** | 45.0 / 45.0 | 635.2 | +16.4 | 43.9 |
  | `:compression` | 30.0 | `Inf` | **33.23** | 30.0 / 37.5 | 217.7 | +2.8 | 117.5 |
  | `:extension` | 0.0 | `Inf` | **44.55** | 45.0 / 45.0 | 635.2 | -53.2 | 43.9 |
  | `:extension` | 30.0 | `Inf` | **45.22** | 60.0 / 52.5 | 345.2 | -43.4 | 68.9 |
  | `:extension` | 30.0 | 10.0 | **45.22** | 60.0 / 52.5 | 304.6 | **-10.3** | **47.4** (`-31%`) |

  **5. van Keken et al. (2008) subduction zone thermal structure (`1 469` thermal leaves, `N = 6 203`, `160` body-fitted wedge leaves):**

  | Case | Flow solver | Picard iters | `T_{11,11}` [C] | `||T_slab||` [C] | `||T_wedge||` [C] | Published van Keken (2008) consensus |
  |---|---|---:|---:|---:|---:|---|
  | `case1a` | Batchelor exact | 1 | 398.18 (+2.6%) | 510.69 (+1.4%) | 860.68 (+0.75%) | Table 2: `388.2 / 503.7 / 854.3 C` |
  | `case1a_stokes` | `_WedgeTrapezoid` isoviscous | 1 | 371.62 (-4.3%) | 498.79 (-0.97%) | 857.47 (+0.37%) | Table 2: `388.2 / 503.7 / 854.3 C` |
  | `case2a` | `_WedgeTrapezoid` olivine diff. creep | 14 | **544.55** (-6.2%) | **597.54** (-1.57%) | **1003.23** (+0.003%) | Table 3: `580.7 / 607.1 / 1003.2 C` |

- **Command.**
  ```bash
  julia --project=. --threads=4 examples/benchmark_modern.jl all
  julia --project=. --threads=4 test/run_gates.jl t_g317_modern_benchmarks.jl
  ```
- **Input card / fixture.** `examples/benchmark_modern.jl`
  (SHA-256 `78d1f67eea40b81a0970ffb9958691337449f5f15946ce541b2c33148e839651`).
- **Resolution.** Hager 1981: `24 x 12` (288 leaves, `N = 1 200`); Crameri 2012:
  `28 x 7` (196 leaves) and `28 x 7 + refine_top=1` (448 leaves, `N = 1 925`);
  Schmeling 2008: `30 x 7` (210 leaves, `N = 915`); Spiegelman 2016: `24 x 6`
  (144 leaves, `N = 637`); van Keken 2008: `1 469` AMR thermal leaves
  (`N = 6 203`) + `160` body-fitted wedge Stokes leaves.
- **Solver path.** `linear = :direct` on all five benchmarks (`Q2/Q1`
  Taylor-Hood Stokes; Galerkin advection for steady thermal solves; ALE
  `FreeSurfaceBox` + implicit FSSA `fs_theta = 1.0` + PIC tracers for Crameri
  and Schmeling; body-fitted `AbstractGeometry` mapped Stokes for van Keken
  `case1a_stokes` and `case2a`).
- **Wall clock.** `229.81 s` real (`417.23 s` user, `3.69 s` sys) on 4 threads
  for the complete 5-benchmark suite (`examples/benchmark_modern.jl all`,
  including Julia startup and JIT).
- **Environment.** Julia 1.12.7, `Manifest.toml` SHA-256
  `acb374159e8f4762f9aceee7645179ea28a5fc36dcdcf7c85a4bb30a8b13c01a`,
  Ubuntu 24.04 (WSL2), 4 threads.
- **Log.** Inline measured tables above; gated automatically by
  `test/t_g317_modern_benchmarks.jl` (`G317`).
- **Status.** `verified` (all five benchmarks reproduced from a clean run of
  `examples/benchmark_modern.jl all` and asserted by `G317`).
- **Recorded.** 2026-12-13 (Campaign V4, Stage X2).
