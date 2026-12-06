<p align="right"><a href="../en/faq.md">English</a> · <a href="../zh/faq.md">中文</a></p>

# Frequently asked questions

## How do I change the Rayleigh number or the internal heating?

On the shipped card, set `CASE_RA`; the heating is the constant `HHEAT = 10.0` in the card and has no environment variable, and `make_params()` passes it as `H`. In a library run, pass `Params(Ra=..., H=...)` directly. A change of `Ra` also redefines the nondimensional viscosity scale: a run at another Rayleigh number rescales the composite prefactors `comp_Ad` and `comp_As` by the ratio of the old `Ra` to the new one, which the card exposes as `CASE_COMP_AD` and `CASE_COMP_AS`. Both `Ra` and `H` are physics keys in the checkpoint configuration, so a resume that changes either is refused by default; start a new run or use the `restart_physics=:allow` protocol in [guide §Restart and checkpoints](guide.md#restart-and-checkpoints).

## Why is the bottom Nusselt number negative?

The bottom wall flux is referenced to the H-inclusive conductive base state, `Nu_bot = 1 - H/2 - <dtheta/dy>_bot`, and for `H = 10` that reference is `-4`: the base state carries heat downward at the bottom, so its gradient there is positive. A negative bottom Nusselt number is therefore the normal state of this card, not a sign error. At a steady state the two walls satisfy `Nu_top - Nu_bot = H`, and the `closure` column measures how far the current state sits from that identity. Always quote the number with its time window; [guide §Governing equations](guide.md#governing-equations) gives the definitions.

## How do I add a phase transition?

Construct `PhaseTransition(z0, width, slope, Tref, drho, B)` for each transition, collect them in a vector and pass it as `phases=...` to `run_semquad_simulation`. `z0` is a height with 0 at the bottom and 1 at the top, `slope` is the Clapeyron slope `dz/dT`, and `B` is the buoyancy number `drho/(rho0*alpha0*dT)`. For per-transition latent heat, replace the vector with `per_phase_latent(pr, ph; rho_ref=..., cp=..., dT=..., g=..., d=..., T_surface=...)` and set `latent_mode=:per_phase`; the realistic card's 410/660 pair is a ready template. The historical `:global` mode applies one coefficient to every transition; it has the wrong sign at the 410 and exists only to replay old runs. [Guide §Governing equations](guide.md#governing-equations) derives the coefficients.

## How do I use another viscosity law, including my own?

`Params.eta_law` selects `:expT`, `:expTz`, `:arrhenius`, `:composite` or `:tosi`. `:const` is accepted when the `Params` card is constructed but rejected by `run_semquad_simulation`, so the constant-viscosity limit is `:expT` with `deta_T = 1`. `Params.eta_custom` is stored but no solver path reads it, so a custom law means calling `solve_semquad_stokes_var(ss, qt, eta_fun, fx, fz, uDx, uDz; ...)` directly with your closure, or multiplying a built-in law through `eta_multiplier` (for example `weak_zone_factor(...)` for a plate-boundary weak zone). [Guide §Parameters](guide.md#parameters) lists the law parameters and their units.

## What is `eta_ref`, and when should I change it?

`eta_ref` is `Params.eta_ref`, the reference viscosity that defines the Rayleigh number, `Ra = rho*g*alpha*dT*d^3/(kappa*eta_ref)`; the flow solve uses the material law divided by `eta_ref`. The default `1.0` is the historical convention and leaves every existing run bit-identical. Change it only when you rescale the law itself: multiplying every viscosity the law returns by `c` requires `eta_ref = c`, and the bounds `eta_min`/`eta_max` must be rescaled by `c` too because they are absolute in the law's units. A non-unit value makes the driver print the convention, the interior Rayleigh number and the physical reference viscosity at the first flow solve and at the end of the run, and both `pic_mode = :picard` and `pic_mode = :newton` apply `eta_ref` consistently. [Guide §The reference viscosity and the Rayleigh number](guide.md#the-reference-viscosity-and-the-rayleigh-number) gives the convention and the developed-state numbers.

## How do I set an open boundary or prescribe a wall velocity?

Set the wall type per wall with `wall_bc` (`:same`, `:free`, `:rigid` or `:open`), then add data: `wall_un` for the normal velocity, `wall_u` for a tangential velocity on a `:rigid` wall, `wall_t` for a tangential traction load on a `:free` or `:open` wall, and `wall_tn` for a normal traction load on an `:open` wall. An `:open` wall has no Dirichlet component, so it removes the nodal pressure pin and the pressure level comes from `wall_tn`; the solver reports `LAST_SEMSTOKES_PRESSURE_GAUGE = :none`. The configuration must keep a Dirichlet normal velocity on at least one x-wall and one y-wall, all-open is refused, and `:schur_cg`/`:lagged` are refused with an open wall. `examples/channel_flow_2d.jl` is a complete inflow/open-outflow template; [guide §Boundary conditions](guide.md#boundary-conditions) is the reference for the signs and the refusals.

## Does QuaST run in 3-D or in a spherical shell?

No 3-D. The mesh is a two-dimensional quadtree, the elements are two-dimensional tensor elements, and the saddle has two velocity components and one pressure. The production geometries are the Cartesian box, the 2-D polar annulus (closed periodic ring or wedge), the 2-D axisymmetric spherical shell (`AxisymmetricShell`, exact $2\pi r$ metric and hoop strain $u\_x/r$, gate `G313`), and deforming 2-D ALE free surfaces (`FreeSurfaceBox` and `FreeSurfaceAnnulus` with implicit FSSA stabilization, harmonic/weighted-Laplace smoothing, surface processes, water/GIA loads, and full Newton–FSSA, gates `G309` and `G314`). Both continuous Taylor–Hood (`Q_p / Q_{p-1}`) and locally conservative discontinuous (`Q_p / P_{-(p-1)}` `SemDGP`) pressures are supported, alongside thermochemical composition (PIC tracers, DG-SEM, CG-EV), 2-D multi-lithology `ThermoTable` EOS, Katz (2003) partial melting, lock-free two-phase Darcy–Stokes compaction, 1-D core cooling, and discrete Stokes–energy adjoints (`G310`–`G315`). True 3-D spherical shells and distributed-memory MPI are out of scope; [Validation §Scope](validation.md#scope-and-limits) is the single list of what the code does not cover.

## Can a viscoelastic run be cheaper than its `shear_modulus = 0` twin?

Yes, because a positive shear modulus changes the problem rather than adding a cost. The closure `eta_eff = 1/(1/eta + 1/(G*dt))` caps the viscosity at `G*dt`, so material that is much stiffer than `G*dt` is flattened toward it and the contrast the Stokes solve sees collapses: at the developed production state `G*dt = 1.485`, a material contrast of `3.3e6` was realised as an effective contrast of about `5e2`, and that arm ran 33% cheaper. The mechanics themselves are cheap, about 1% of a step, and the checkpoint grows by the three stress fields. A viscoelastic card is a different, softer problem with different diagnostics, so record the realised contrast before comparing it with its `G = 0` twin; [guide §Governing equations](guide.md#governing-equations) gives the closure, the two limits and the reports the driver prints.

## Why did the mesh stop refining?

Read `frames/frame_meta.csv` first: compare `leaves` with `CASE_MAXLEAVES` and `nlev` with `CASE_MAXLEV`. If the leaf count sits at its cap, raise the cap or lower `CASE_COARSEN` so the budget exchange frees fewer cells; if the level sits at its cap, raise `CASE_MAXLEV`, since each level halves the leaf size. If neither is at its cap, check the wall strip set by `CASE_WALLMIN` and `CASE_WALLSTRIP`, and check that `amr_every` is not zero: a `freeze` run has `amr_every = 0` and does not adapt by design. The opt-in cap-aware fallback is unrelated to a leaf-budget stall: it only replaces a Dörfler prefix that is entirely at `max_level` with a count-preserving set of refinable leaves, the solver keyword defaults to off, and the annulus realistic example enables it for that production card; [guide §Adaptive mesh refinement](guide.md#adaptive-mesh-refinement) explains both.

## Are the output numbers dimensional?

Internally, QuaST solves in nondimensional variables: lengths are in the layer depth `d` (the box height or the annulus gap), temperatures in the drop `dT`, time in `d^2/kappa`, viscosity in `eta_ref`, and velocities in `kappa/d`. To convert seamlessly to and from SI / geodynamic units (`Myr`, `cm/yr`, `K`, `MPa`, `mW/m^2`, `km`, `Pa s`, `mGal`) or build `Params` directly from SI laboratory creep parameters, use `MantleScales` (`src/physics/scales.jl`, gate `G308`) and `params_from_si`. `eta_ref_scale` also lets the `eta_ref` report print the physical reference viscosity in Pa s. [Guide §Scope and notation](guide.md#scope-and-notation) gives the full table.

## Why do my numbers differ from the ones on the examples page?

The examples quote values measured on the recorded environment (Julia 1.12, eight threads, and the linear path each case uses), and only the direct path is bitwise reproducible on a different machine or thread stack. The matrix-free multigrid stops at its own tolerance (`mg_tol`), so a multigrid result can differ from the direct one at the few-`1e-6` relative level, which is below the accuracy class the case documents. Wall-clock values also include compilation on a first run and vary with the host. If a Nusselt number moves by more than that solver-level difference, the cause is a changed setting, a different card or an old output directory, not round-off. [Guide §Linear solvers](guide.md#linear-solvers) states which path is bitwise.

## How do I read the output in Python?

`history.csv` is a plain CSV with one row per step, so `pandas.read_csv` or the `csv` module reads it directly. A temperature frame is `np.fromfile("frames/frame_00001_T.bin").reshape(256, 256)`, where `x` varies fastest and the array is indexed `[y, x]`, so a plot uses `origin="lower"`. `frame_NNNNN_eta.bin` and `frame_NNNNN_speed.bin` are Float32 values at the velocity nodes, and `frame_NNNNN_nodes.bin` holds their `x` and `y` coordinates as interleaved pairs. `frame_meta.csv` carries the per-frame scalars when you do not want to reload a field; [guide §Output](guide.md#output) gives every column.

## How do I compare a run with ASPECT?

`aspect_runs/realistic/` holds the ASPECT input card and the GPL-licensed material-model plugin; the exact image digest and the commands are recorded on the [validation page](validation.md#cross-code-comparisons). To compare states rather than trajectories, `examples/import_aspect_state.jl` converts an ASPECT output state into a QuaST checkpoint that both codes can continue from. Compare `Nu_top` first, because the total heat loss of the box is the sharpest shared quantity, and read the comparison uncertainty rather than a single number. The tracked annulus figure's ASPECT arm is `aspect_runs/annulus_realistic_demo/`; the benchmark importer is `aspect_runs/davies_et_al/extract_annulus_state.py` with `examples/import_annulus_aspect_state.jl`.

## Why are the regional-case numbers not comparable with published slab models?

`examples/subduction_2d.jl` is a kinematic thermal model: `Ra = 0`, the inflow, the overriding plate and the far field are prescribed, and the trench side is a vertical open wall. It has no dipping slab interface, no free surface, no compositional field and no self-consistent slab pull. Its numbers are internal benchmarks of that construction, useful for convergence and budget checks, not a reproduction of a published subduction model. The limitations are also part of the [validation scope](validation.md#scope-and-limits).

## Can I run on a cluster, or with MPI?

There is no distributed-memory parallelism: QuaST runs shared-memory threads inside one process, so a cluster run means one large-memory node per simulation. Start Julia with `--threads=N`; the direct sparse factorisation is serial UMFPACK, and the matrix-free V-cycle that `linear=:auto` selects is capped at eight threads. Memory is the binding limit: the production 10 000-leaf state peaks at about 1.3 GB on the multigrid path and 2.4 GB on the direct path, and the measured annulus ladder grows by 63-69 kB per leaf, so the largest recorded rung needs 13.7 GB for 196 608 leaves. Checkpoints make a long run restartable; [guide §Threads and memory](guide.md#threads-and-memory) gives the measurements and the memory plan.

## How do I run the test suite?

From the repository root:

```bash
julia --project=. --threads=8 test/runtests.jl
```

A single gate runs in its own process with `julia --project=. test/run_gates.jl t_g229_default_balanced.jl`; the argument can be any `t_g*.jl` file under `test/`. CI is manual dispatch (`.github/workflows/gates.yml`), because a full run takes tens of minutes of runner time. The committed record of the last full-suite run, including the two documented `broken` environment gates that wait for checkpoint data the repository does not ship, is [test/README.md](../../test/README.md); the gate-file count, assertion totals and the reproduction command live there rather than on this page.

## How do I report a bug or contribute a fix?

Read [CONTRIBUTING.md](../../CONTRIBUTING.md): it covers the development environment, the gate commands, the house rules (bitwise pins for inert changes, same-session A/B timings for performance claims) and the versioning/deprecation policy. A useful report states the Julia version, the thread count, the exact command including the mode and arguments, the last lines of the log or the failing testset, and every `CASE_*` knob that differs from its default. The issue form `.github/ISSUE_TEMPLATE/bug_report.yml` asks for the same fields.

## How do I cite QuaST?

[CITATION.cff](../../CITATION.cff) is the machine-readable record: the title, the author alias `edwardaud`, version 0.2.0 (released 2026-11-26) and the MIT licence. The `v0.2.0` tag exists, but no archived deposit and no DOI has been minted yet, so there is no DOI to cite: cite the repository URL you cloned together with the commit you ran. Whenever you quote a number, also state the Julia version and the thread count, because the bitwise pins depend on those three. The scientific benchmarks keep their own citations: Blankenbach et al. (1989) for the steady cases, Tosi et al. (2015) for the temperature-dependent-viscosity cases, Davies et al. (2022) for the 2-D annulus, and the ASPECT paper for the cross-code comparison.
