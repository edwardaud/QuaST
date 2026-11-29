<p align="right"><a href="../en/examples.md">English</a> · <a href="../zh/examples.md">中文</a></p>

# Examples

These are the runs you can start immediately. The table in [Conventions](#conventions) is the canonical catalogue: one row per case, with the command, the eight-thread wall clock and one number to check. The sections below give the card, the extra commands and the caveats. Every command runs from the repository root in a POSIX shell; [validation](validation.md) carries the evidence behind the numbers and the [guide](guide.md) every setting.

## Conventions

Run once, from the repository root:

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

Each card that writes files takes an output root: `CASE_OUT` for the realistic and regional cards and `ANN_REAL_OUT` for the annulus demonstration; the blob regression uses `BLOB_OUT`, and `benchmark_cases.jl` writes a checkpoint only when `CASE_CKPT_DIR` is set. Set a fresh directory per run, and a scratch path for smoke tests and continuations; otherwise the default location is under `out_julia/`, which git ignores. The wall clocks are wall time on eight Julia threads, not CPU time; the direct solver is serial inside the process, so a run on that path leaves seven threads idle. A first run in a fresh process is dominated by compilation (about 70 s for the first `run_semquad_simulation` call), so a "cold" figure includes it and a "warm" figure does not.

| Case | Command | 8-thread wall clock | What to check |
|---|---|---|---|
| Realistic case, smoke | `CASE_OUT=out_julia/demo_smoke julia --project=. --threads=8 examples/case_realistic_2d.jl smoke` | ~2 min cold; 47.6 s warm | `Nu_top = 5.999881` |
| Realistic card on the annulus | `ANN_REAL_OUT=out_julia/annulus_realistic/quast_theta_cap30 ANN_REAL_STEPS=60000 ANN_REAL_TSTOP=1.2e-4 ANN_REAL_FRAME=5 ANN_REAL_MAXLEAVES=30000 ANN_REAL_LINEAR=direct ANN_REAL_CHECKPOINT=out_julia/annulus_realistic/quast_theta_cap30.h5 ANN_REAL_CHECKPOINT_EVERY=100 julia --project=. --threads=8 examples/annulus_realistic_demo.jl` | 6.6 h | `ANNULUS_REALISTIC_RESULT` with `steps=833` and `leaves_final=29872` |
| Blankenbach 2b, level 3 | `julia --project=. --threads=8 examples/benchmark_cases.jl 2b 3 0.2` | 20 530 s (~5.7 h) | `Nu_top` and `Nu_bot` agree to 0.03%; `Nu_top = 7.248805` |
| 2-D annulus benchmark, 32 x 384 | `ANN_CFL=0 ANN_DT0=1e3 ANN_MAXPIC=25 ANN_PIC_RELAX=0.5 ANN_TMIN=0 ANN_WINDOW=3 ANN_TSTOP=1e12 ANN_CKPT_DIR=out_julia/ann_ckpt julia --project=. --threads=8 examples/annulus_benchmark.jl 32x384` | 193 s driver; ~4 min end to end | `steady=1` and `Nu_T = 9.89994` |
| Blob regression | `julia --project=. --threads=8 examples/run_blob_kelly_1024.jl` | 141 s; ~2.5 min with startup | `Tmax25 = 1.264329738` and the two SHA-256s |
| Regional channel | `julia --project=. --threads=8 examples/channel_flow_2d.jl` | 0.04 s simulation; ~1 min cold | `err_u = 1.832e-14` |
| Regional subduction, `validate` | `julia --project=. --threads=8 examples/subduction_2d.jl validate` | 15 s | 13 of 13 checks pass |
| Programmatic run | `julia --project=. --threads=8 build_and_run.jl` | ~84 s cold | `Nu_top = Nu_bot = 1.000783` (save the block in [Programmatic run](#programmatic-run)) |

## Production card

`examples/case_realistic_2d.jl` is the production card: a 2.5 x 1 box with `H = 10`, a nominal `Ra = 1e5` at the composite calibration point, composite isostress rheology, two phase transitions with per-phase latent heat, and balanced AMR on a `p = 2` tree with a 10 000-leaf cap and a cycle every 5 steps. The card's fixed settings, environment variables and seven modes (`smoke`, `short`, `spinup`, `freeze`, `wallrefine`, `resume`, `symseed`) are tabulated in [guide §Parameters](guide.md#parameters); the physics is in [guide §Governing equations](guide.md#governing-equations).

The smoke row of the canonical table runs the ten-step test. It adapts the mesh at steps 5 and 10, writes `history.csv` and the frames, writes no checkpoint, and ends with `[case] DONE mode=smoke steps=10` followed by

```text
[case] final: Nu_top=5.999881 Nu_bot=-4.029590 Vrms=6.808435e+03 meanT=1.333328 closure=-8.794e-04 leaves=2644 N=11233
```

The conductive reference for this base state is `Nu_top = 6`, so the top flux is right to **2e-5 relative** after ten steps; the bottom sits 0.74% below its −4 reference because the bottom boundary layer is still forming.

`spinup` starts from the same initial condition with AMR on and checkpoints every 200 steps; `freeze` rewrites only `amr_every` to 0 and continues on the frozen mesh, while `resume` keeps adaptation. Give each continuation its own `CASE_OUT`, so its `frames/` and `history.csv` do not collide with the run it starts from:

```bash
CASE_OUT=out_julia/demo CASE_STEPS=2000 \
  julia --project=. --threads=8 examples/case_realistic_2d.jl spinup

CASE_OUT=out_julia/demo_frozen CASE_STEPS=4000 \
  julia --project=. --threads=8 examples/case_realistic_2d.jl freeze \
  out_julia/demo/spinup.h5

CASE_OUT=out_julia/demo_resume CASE_STEPS=4000 \
  julia --project=. --threads=8 examples/case_realistic_2d.jl resume \
  out_julia/demo/spinup.h5
```

`CASE_STEPS` is an absolute step number, so a budget at or below the checkpoint step makes the driver run zero steps and write nothing. Asking `resume` to continue a frozen checkpoint fails the configuration guard, because that mode passes `amr_every = 5`; continue that branch with `freeze` on `frozen.h5`. The restart rules are in [guide §Restart and checkpoints](guide.md#restart-and-checkpoints).

Maxwell viscoelasticity is off by default. The smoke test is the quickest way to see it on:

```bash
CASE_OUT=out_julia/demo_ve CASE_STEPS=10 CASE_SHEAR_MODULUS=3.55e6 \
  julia --project=. --threads=8 examples/case_realistic_2d.jl smoke
```

`G` is nondimensional, scaled by the card's reference viscosity and time unit, so the same physical shear modulus is a different number when `Ra`, the reference viscosity or the scale set changes. The first header line of this run contains `eta_ref=1 shear_modulus=3.55e+06`, followed by the per-wall fields, and with `shear_modulus > 0` the driver adds the two Maxwell regime reports that [guide §Governing equations](guide.md#governing-equations) describes, one at the first stress step and one at the end of the run. The smoke test writes no checkpoint, so the checkpoint cost of the stress history first appears on a spin-up.

## Realistic card on the annulus

`examples/annulus_realistic_demo.jl` runs the production card's physics on the closed ring: `H = 10`, nominal `Ra = 1e5` at the composite calibration point, composite isostress rheology, the two phase transitions with per-phase latent heat, free slip, `R0 = 1.22` and `R1 = 2.22` with gap `d = 1` and a periodic seam, and the annular analogue of the card's seed. The AMR is the production setting: balanced cycles every 5 steps with the `theta` indicator, `refine_frac = 0.2`, the wall rule at level 5 over a strip of 0.1, `max_level = 7`, and a 30 000-leaf budget. The **cap-aware max-level fallback** is the example's production default for this card; the solver keyword itself remains opt-in (library default off), so historical runs and checkpoints are unchanged.

The command is the annulus row of the canonical table; the recorded clip's frame stream is under `out_julia/annulus_realistic/quast_theta02_cap30_count_final` with the equivalent settings. It removes the 28-frame frozen mesh that the non-cap-aware `theta`/0.2 card had: 833 steps to `t_nd = 1.200909e-4`, 29 872 final leaves (a peak of 29 998 below the 30 000 budget), 43 fallback cycles, and `Ra_interior = 3.501e7`, in 6.6 h on eight threads. The run checkpoints every 100 steps and resumes with `ANN_REAL_RESTART`; the frame stream then appends without rewriting frames. The per-frame provenance, the full card and the comparison caveat are in the [JSON sidecar](../assets/quast_vs_aspect_annulus_demo.json) and the [changelog](../../CHANGELOG.md); [guide §Adaptive mesh refinement](guide.md#adaptive-mesh-refinement) documents the fallback itself.

One card detail is deliberate: with `H = 10` the H-inclusive base radial flux reverses at the inner circle, so the per-wall Nusselt pair is undefined by construction. The card passes `nu_undefined = :nan`: the two Nu history columns are NaN, the driver warns once, the steady-state criterion is disabled, and the state and every other column are untouched. The diagnostics of this demonstration are `V_rms`, mean `T` and `T_max`.

## Blankenbach benchmarks

`examples/benchmark_cases.jl` is one entry point for every published Blankenbach case (1a, 1b, 1c, 2a, 2b) and the Tosi cases (`tosi1`, `tosi5a`); the arguments are `case level tstop`, and `CASE_WALLMIN` and `CASE_INITREF` turn on the wall rule. [Validation §Steady benchmarks](validation.md#steady-benchmarks) carries the level-by-level records and the reference values.

The published 2b case is a 2.5 x 1 box with free-slip walls, `Ra = 1e4`, no internal heating, and a viscosity that depends on both temperature and depth:

$$
\eta = \exp(-bT + c(1-z)),
\qquad b = \ln 16384,
\qquad c = \ln 64,
$$

where $T$ is temperature, $z$ is height and $\eta$ is viscosity; the published reference values are `Nu = 6.9299` and `Vrms = 171.755` (Blankenbach et al. 1989, Table 9). The table's 2b row runs level 3, which refines the 5 x 2 base grid three times to 40 x 16 square leaves (640 leaves at `p = 2`); `:auto` resolves to the direct solver at this size ([guide §Linear solvers](guide.md#linear-solvers)). It ends with

```text
[2b] steps=5492 t=2.0001e-01 wall=20530 s  Nu_top=7.248805 Nu_bot=7.250974 Vrms=170.213063  leaves=640
```

The two wall fluxes agree to 0.03%, which is the acceptance test: with no internal heating, a steady state cannot have them differ. The next printed line gives both deviations from the published values.

`Nu` is a one-sided gradient inside the boundary layer, and uniform refinement spends its cells in the interior where nothing depends on them. The wall rule of [guide §Adaptive mesh refinement](guide.md#adaptive-mesh-refinement) fixes that; turn it on with

```bash
CASE_WALLMIN=5 CASE_INITREF=1 julia --project=. --threads=8 examples/benchmark_cases.jl 2b 4 0.2
```

`CASE_WALLMIN` sets the minimum level for the wall strip and the wall rows, and `CASE_INITREF=1` runs one adaptation pass on the initial condition; both are knobs of `benchmark_cases.jl`, not of the realistic card. The measured effect (a uniform level-4 run stops at +5.31%, the wall-refined state reaches +0.90%) and the spread of the three `Nu` definitions are in [validation §Steady benchmarks](validation.md#steady-benchmarks).

## 2-D annulus benchmark

`examples/annulus_benchmark.jl` is the 2-D cylindrical-annulus convection benchmark of Davies et al. (2022) and the ASPECT documentation: isoviscous Boussinesq at `Ra = 1e5`, free slip on both circles, `R0 = 1.22` and `R1 = 2.22` (the gap is the length unit), no internal heating, the paper's Eq. 41 initial condition, and the closed periodic ring. [Validation §The 2-D cylindrical annulus](validation.md#the-2-d-cylindrical-annulus) carries the published values, the tolerances and the resolution record; this section is the command.

The published resolutions are 128 x 1536 (ASPECT-like) and 512 x 2048 (Firedrake-like), and the first is the largest this machine can run (the second needs about 66–72 GB at the measured memory per leaf). Steady state is reached with the documented relaxation mode: a large fixed step makes the time derivative negligible, so every energy solve is the steady advection-diffusion problem and the step sequence is a damped Picard iteration. The canonical table's 32 x 384 row is the command; its measured driver wall clock is 193 s (about four minutes end to end with start-up and compilation), and it ends with

```text
ANNULUS_RESULT L5 nx=32 ny=384 ... steps=6 ... NuT=9.899941 NuB=9.943853 Vrms=193.25842 meanT=0.382464 ... steady=1 ...
ANNULUS_DEV NuT_vs_aspect=3.6860% ... Vrms_vs_aspect=-0.0582% ... dNu_rel=-0.4426%
```

`steady=1` means the stated criterion fired (relative `theta`, `Nu_T` and `V_RMS` changes below `1e-6` for three consecutive outer steps); the numbers to compare are `Nu_T = 9.89994`, `Nu_B = 9.94385`, `V_RMS = 193.258` and `<T> = 0.382464`. The next rungs are 64 x 768 (measured driver wall clock 424 s) and 128 x 1536 (1 391 s, 13.7 GB peak RSS, `Nu_T = 9.56743`, +0.20% from ASPECT); a killed run resumes from `ANN_CKPT_DIR` by rerunning the same command. Without the `ANN_*` settings the script runs the time-accurate `CFL = 1` mode, which is the physical transient and needs thousands of steps at these resolutions; the script header documents every knob and the steady-state criterion. The `demo` token runs the earlier isoviscous clip, not a benchmark.

## Blob regression

The blob is the `Ra = 1e8` regression that pins the adaptive path. The box is 1 x 1, the walls are free slip, the heating is `H = 5`, the viscosity is the same two-exponent law as 2b, and the initial condition is the conductive base state plus one Gaussian:

$$
\theta_0(x,z) = 0.12\exp\left[-\left(\frac{x-0.5}{0.12}\right)^2-\left(\frac{z-0.35}{0.10}\right)^2\right]\sin(\pi z),
$$

where $\theta\_0$ is the initial temperature anomaly and $x$ and $z$ are the horizontal and vertical coordinates. The canonical table's blob row runs it: `p = 4` on the direct solver, an adaptive pass every 5 steps, a hard cap of 1 024 leaves with a largest level of 6, and 256 x 256 frames every `4e-10` up to `t = 1e-8`. It clears its output directory at start when that directory holds nothing but its own output, so point `BLOB_OUT` elsewhere for a different path. It ends at 898 leaves and 25 frames in 126 steps, and prints

```text
FINAL frames=25 end_theta_sha256=a4fb8248558a5c8fb7c776a7d3364a981374f27533528ce56ea105542b8cdeda end_u_sha256=1cfcb5c63a476ed2e9a62e9700917ae718bc3165d9a485a9d54609a4844b0b51 Tmax25=1.264329738
```

The two digests are bitwise pins that hold only on the pinned Julia, BLAS and thread stack; `Tmax25` is the scalar that tolerates a different machine. The comparison of frame 25 with ASPECT is in [validation §Cross-code comparisons](validation.md#cross-code-comparisons).

## Regional channel

`examples/channel_flow_2d.jl` is the combined boundary-condition demonstration: a plane channel whose upstream wall prescribes the normal velocity of the inflow, whose downstream wall is `:open` with the exact total traction, and whose top and bottom are no slip. [Guide §Boundary conditions](guide.md#boundary-conditions) defines the wall types and data conventions; this section composes them into the regional inflow/outflow recipe.

The inflow wall must be `:rigid`: a `:free` wall has zero tangential traction and cannot carry the shear $\eta\,\mathrm du\_x/\mathrm dy$ that a shear-carrying profile has at its entrance, and prescribing the same normal velocity on a `:free` wall gives a genuinely different flow, measured at 5.6 % of the centreline velocity. The open outflow removes the nodal pressure pin, so the pressure level is set by `wall_tn`, the dynamic pressure of the outflow with the sign of the outward normal; it is a dynamic pressure, not a lithostatic one. At least one x-wall and one y-wall keep a Dirichlet normal component, which the rigid inflow, the two channel walls and the open outflow satisfy.

The channel is 2 x 1 with constant viscosity, driven by the pressure gradient `G = 2` with `p_out = 2`; the exact solution is plane Poiseuille and the card carries it as boundary data. Q2 velocity and Q1 pressure contain it exactly, so the run's errors are the linear solve, not the discretisation:

```text
[channel] steps=1 leaves=128 err_u=1.832e-14 err_uz=3.289e-14 err_p=4.567e-13 max|u|=0.250000
```

`err_u` is the maximum profile error divided by the centreline velocity, `err_uz` uses the same scale, and `err_p` is absolute. The simulation itself takes 0.04 s after the driver is compiled; the cost of this case is the first-call compile, about a minute in a fresh process. If the outflow tangential traction is omitted (`wall_t = nothing`), the open wall is a free-slip outlet: the Poiseuille profile is then not the solution, and the difference on this channel is 18 % of the centreline velocity.

## Regional subduction

`examples/subduction_2d.jl` is the production use of the regional-channel recipe. A 2 x 1 box (2 000 x 1 000 km) of asthenosphere enters through the far-field wall at `x = 0`, crosses under the overriding plate and leaves through the open trench-side wall at `x = 2`, while the cold surface grows the plate-cooling boundary layer. It is a kinematic thermal model: `Ra = 0`, so the thermal and phase buoyancy are off and the two phase transitions act through their latent heat only. The inflow wall is `:rigid` with the reference-channel normal velocity, the top is `:rigid` with the plate velocity `U_p`, the base is no slip, and the outflow is `:open` with `wall_tn = -p_out` and the far-field shear traction (`CASE_WALL_T=rate`, the default).

The five modes are staged checks:

```bash
julia --project=. --threads=8 examples/subduction_2d.jl validate
julia --project=. --threads=8 examples/subduction_2d.jl rheology
julia --project=. --threads=8 examples/subduction_2d.jl phases
julia --project=. --threads=8 examples/subduction_2d.jl full
julia --project=. --threads=8 examples/subduction_2d.jl converge
```

| Mode | What it runs | 8-thread wall clock | Check |
|---|---|---|---|
| `validate` | the isoviscous analytic channel on the 512-leaf tree, `linear = :direct` | 15 s | 13 of 13 checks pass |
| `rheology` | the `deta_T = 1e3` plate-cooling stage on the production tree, 240 steps | 409 s | `Nu_top = 31.383`, `Nu_bot = 0.212`, `delta(0.8) = 0.0522` |
| `phases` | the same stage with the 410-km and 660-km transitions and their latent heat, 240 steps | 463 s | latent coefficients `-0.051193` and `+0.105288` |
| `full` | the composite diffusion–dislocation law with frames and the `nu_cbf`/`extdiag` columns, 120 steps | 154 s | `Nu_top = 31.374`, `Nu_bot = 0.283`, 7 frames |
| `converge` | the resolution sequence on the uniform level-3, uniform level-4 and production trees | 149 s at `CASE_STEPS=60` | the production-versus-uniform-4 agreement, once every arm is steady |

The wall clocks exclude the compile that a fresh process pays before the mode starts, about a minute. The checks are classified in the script: the exact identities, the mass-flux conservation identity and the asymptotic plate-cooling profile are gates, while the open-box heat budget and the latent-enthalpy identity are reported as diagnostics, because the fixed side-wall temperature is a Dirichlet reaction and the shipped consistent-boundary-flux family only implements the top and bottom walls. Each mode writes `checks.csv` and `history.csv` under `$CASE_OUT/<mode>/`, and `CASE_OUT` defaults to `out_julia/regional_channel`; the `converge` arms write under their own subdirectories.

The limitations are part of the case: there is no dipping slab interface and no free surface (the trench side is a vertical open wall and the slab sits outside the box), there is no compositional field and no self-consistent slab pull, and `Ra = 0` makes the velocity prescribed at the walls, so the numbers are not directly comparable with published kinematic-subduction models.

## Programmatic run

`run_semquad_simulation` takes a tree, a `Params` card and an initial temperature anomaly. Save this block as `build_and_run.jl`; it is complete and prints one history row per step:

```julia
using QuaST, Printf

# A unit box on a 2 x 2 base grid, three uniform refinements (256 leaves).
qt = Quadtree(3; Lx=1.0, cells_x=2, cells_y=2)
for _ in 1:3, lf in collect(qt.leaves); refine!(qt, lf); end
balance!(qt)

# Boussinesq, constant viscosity, free slip; :expT with deta_T = 1 is the limit.
pr = Params(Ra=1.0e4, H=0.0, eta_law=:expT, deta_T=1.0,
            Twall_top=0.0, Twall_bot=1.0, bc=:free)

# The initial temperature anomaly, zero on both walls.
ss = make_semstokes(qt, 2)
theta0 = [0.01 * cospi(x) * sinpi(y) for (x, y) in ss.su.coords]

# Advance 20 steps, then read the history back.
res = run_semquad_simulation(qt, pr, theta0; p=2, tstop=Inf, maxsteps=20,
                             dt0=1.0e-4, dtmax=1.0e-4, cfl=0.0,
                             linear=:direct, verbose=false)
@printf("steps=%d t=%.6e leaves=%d N=%d\n",
        res.steps, res.t, length(res.qt.leaves), res.ss.su.N)
@printf("%3s %12s %10s %10s %10s\n", "i", "t", "Nu_top", "Nu_bot", "Vrms")
for (i, row) in enumerate(res.history)
    @printf("%3d %12.5e %10.5f %10.5f %10.5f\n", i, row[1], row[3], row[4], row[5])
end
@printf("last row: Nu_top=%.6f Nu_bot=%.6f Vrms=%.6f\n",
        res.history[end][3], res.history[end][4], res.history[end][5])
```

Each history row is `[t, dt, Nu_top, Nu_bot, Vrms, meanT, N, leaves, ...]`, so `row[3]` and `row[4]` are the wall Nusselt numbers and `row[5]` is `Vrms`. The output ends with

```text
steps=20 t=2.000000e-03 leaves=256 N=1089
last row: Nu_top=1.000783 Nu_bot=1.000783 Vrms=2.762497
```

The sharpest check is symmetry: the flow is reflection-symmetric about the mid-plane, so `Nu_top` and `Nu_bot` must print the same value, and a difference above `1e-6` means the Stokes or the energy solve was disturbed. The 0.000783 offset from the conductive value of 1 is the physical transient at `t = 2e-3`, not solver error.

## Where the numbers are checked

The numbers on this page are checks of a recorded environment: Julia 1.12, eight threads and 25 GB RAM. Another machine, BLAS build, thread count or adaptive trajectory will move them; the programmatic block should still agree to `1e-5` in `Nu` and `Vrms` on a different BLAS, but a trajectory-level number such as the blob digest holds only on the pinned stack. [Validation](validation.md) carries the evidence behind every published-value comparison and the uncertainty of each number, [test/README.md](../../test/README.md) is the one committed record of the suite's totals, and the per-number provenance records are under [benchmarks/results/](../../benchmarks/results/README.md).

## Next

The [guide](guide.md) gives the equations, the discretisation and every knob behind these runs.
