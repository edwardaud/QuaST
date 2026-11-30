# quast-external-benchmarks: King et al. (2010), Davies et al. (2022) Case 2.3, and van Keken et al. (1997) Cases 1a & 1b

- **What was run.** External published community benchmarks driven by
  `examples/benchmark_external.jl` and gated by `test/t_g303_external_benchmarks.jl`:
  1. **King et al. (2010, GJI 180:73-87)** 2-D Cartesian compressible convection
     (`1 x 1` free-slip box, `Ra = 1e4`, `Di = 0.25` and `0.50`, `Tsurf = 0.091`,
     `Twall_bot = 1.091`, Adams-Williamson EOS with Gruneisen `gamma = 1`,
     `alpha = cp = rho0 = 1`, `g = Di`), in both TALA (`mass_form = :anelastic`,
     `deviatoric = true`, `compress_p = false`) and ALA (`compress_p = true`,
     `compress_gamma = 1.0`).
  2. **Davies et al. (2022, GMD 15:5127-5166) Case 2.3 (`BA_Ra103_vv_FS`)**
     2-D cylindrical annulus (`R0 = 1.22`, `R1 = 2.22`, `Phi = 2pi`, periodic seam,
     free-slip walls, `Ra = 1e3`, `eta(T) = 1000^(-T)`, `H = 0`) driven to the
     steady fixed point via damped steady relaxation (`cfl = 0`, `dt0 = 1e3`,
     `pic_relax = 0.4`, `pic_tol = 1e-7`, `steady_tol = 1e-6`, `steady_window = 3`).
  3. **van Keken et al. (1997, JGR 102:22477-22495) Cases 1a & 1b** isothermal
     thermochemical Rayleigh-Taylor instability (`Lx = 0.9142`, rigid top/bottom,
     free-slip sides, `y_i(x) = 0.2 + 0.02 cos(pi x / Lx)`, `Ra = 1`,
     `comp_B = -1`, `Twall_top = Twall_bot = 0`, `deta_C = 1.0` for Case 1a and
     `0.1` for Case 1b, Lagrangian PIC tracers with `:rk2` and `:cell_average`
     projection).

- **Measured quantities.**

  **1. King et al. (2010), `Ra = 1e4`, level 4 (`16 x 16` = 256 leaves, Q2/Q1):**

  | Formulation | `Di` | `Nu_top` (CBF) | `Nu_bot` (CBF) | `|Nu_t-Nu_b|/Nu_t` | `V_rms` | `<T> - T_s` | `work_bal` | Published King (2010) consensus |
  |---|---:|---:|---:|---:|---:|---:|---:|---|
  | TALA | 0.25 | 4.42483 | 4.42231 | 5.69e-4 | 40.0478 | 0.51274 | 3.02e-3 | `Nu ~ 4.42`, `Vrms ~ 40.05`, `<T>-Ts ~ 0.513` |
  | TALA | 0.50 | 3.86249 | 3.84571 | 4.35e-3 | 36.3090 | 0.51887 | 1.18e-2 | `Nu ~ 3.85`, `Vrms ~ 36.3` |
  | ALA | 0.25 | 4.41488 | 4.41422 | 1.49e-4 | 39.9572 | 0.51494 | 9.93e-4 | `Nu ~ 4.41`, `Vrms ~ 39.95-40.10`, `<T>-Ts ~ 0.515` |
  | ALA | 0.50 | 3.82266 | 3.81924 | 8.95e-4 | 35.9378 | 0.52247 | 2.58e-3 | `Nu ~ 3.82`, `Vrms ~ 35.94` |

  **2. Davies et al. (2022) Case 2.3 (`BA_Ra103_vv_FS`, `eta = 1000^(-T)`):**

  | Resolution | Leaves | Outer steps | `Nu_T` (CBF) | `Nu_B` (CBF) | `Nu_T` (pt) | `|Nu_T-Nu_B|/Nu_T` | `V_rms` | `<T>` | Δ vs published ASPECT ref-7 (`1536 x 128`) |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---|
  | `8 x 96` | 768 | 6 | 5.21963 | 5.25235 | 5.65548 | 6.27e-3 | 79.2890 | 0.57012 | `Nu_T` +2.31 %, `V_rms` -0.43 %, `<T>` -2.04 % |
  | `16 x 192` | 3 072 | 6 | 5.11494 | 5.10788 | 5.21603 | 1.38e-3 | 79.3139 | 0.57932 | `Nu_T` +0.25 %, `Nu_B` -0.26 %, `V_rms` -0.40 %, `<T>` -0.46 % |
  | Published ASPECT ref-7 | 196 608 | — | 5.102 | 5.121 | — | 3.72e-3 | 79.632 | 0.582 | reference (`aspc-davies-case23_nu-vrms_ref4-unverified.md`) |

  **3. van Keken et al. (1997) Rayleigh-Taylor Cases 1a & 1b (`per_leaf = 25`, `:cell_average`):**

  | Case | Resolution | Leaves | Tracers | `t_peak` | `Vrms_peak` | `entr(t_end)` | Published consensus |
  |---|---|---:|---:|---:|---:|---:|---|
  | 1a (`deta_C = 1.0`) | L5 (`32 x 32`) | 1 024 | 25 600 | 218.75 | 0.003122 | 0.4478 (`t = 260`) | `Vrms_peak ~ 0.00309` (+1.0 %), `t_peak ~ 208-220` |
  | 1a (`per_leaf = 64`, `dtmax = 2`) | L5 (`32 x 32`) | 1 024 | 65 536 | 216.59 | 0.003131 | 0.4231 (`t = 240`) | sensitivity check (`+1.3 %` in `Vrms_peak`) |
  | 1b (`deta_C = 0.1`) | L4 (`16 x 16`) | 256 | 6 400 | 77.02 | 0.009579 | 0.7010 (`t = 140`) | strongly accelerated vs 1a (`t_peak ~ 70-80`, `Vrms ~ 0.009-0.011`) |
  | 1b (`deta_C = 0.1`, `:lumped`) | L5 (`32 x 32`) | 1 024 | 25 600 | 74.03 | 0.008964 | 0.7094 (`t = 120`) | resolution check |

- **Command.**
  ```bash
  julia --project=. --threads=4 examples/benchmark_external.jl all
  julia --project=. --threads=4 test/run_gates.jl t_g303_external_benchmarks.jl
  ```
- **Input card / fixture.** `examples/benchmark_external.jl`
  (SHA-256 `3c4cf869650b3600ecfca75b32098b65229e871e4313336a8ecf7ce55adb358e`).
- **Resolution.** King 2010: `16 x 16` (256 leaves, `Q2/Q1`); Davies 2.3:
  `8 x 96` (768 leaves) and `16 x 192` (3 072 leaves, 25 344 velocity + 3 264
  pressure + 12 672 temperature DOFs); van Keken 1997: `16 x 16` (256 leaves)
  and `32 x 32` (1 024 leaves).
- **Solver path.** King 2010 and van Keken 1997: `linear = :direct`, Galerkin
  advection; Davies 2.3: `linear = :direct` and `linear = :auto` (`-> :mg`)
  reproduce identical steady scalars to 6 digits (`Nu_cbf = 5.11494 / 5.10788`,
  `V_rms = 79.3139`, `<T> = 0.57932` at `16 x 192`).
- **Wall clock.** Davies 2.3 `16 x 192` steady relaxation: 91.9 s (`linear = :direct`,
  6 outer steps, 4 threads); van Keken 1b L4: 24.9 s; full `G303` gate verified
  on 4 threads.
- **Environment.** Julia 1.12.7, `Manifest.toml` SHA-256
  `acb374159e8f4762f9aceee7645179ea28a5fc36dcdcf7c85a4bb30a8b13c01a`,
  Ubuntu 24.04 (WSL2), 4 threads.
- **Log.** Inline summary above; gated automatically by
  `test/t_g303_external_benchmarks.jl`.
- **Status.** `verified` (single-resolution for King 2010 L4 and van Keken 1a
  L5; two-rung convergence `8 x 96 -> 16 x 192` for Davies 2.3).
- **Recorded.** 2026-11-30 (Stage U4-B external benchmark validation).
