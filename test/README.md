# Test suite

The gate suite is one standalone Julia file per gate, `test/t_g<N>_<slug>.jl`;
each file begins with its own `using` and most wrap one `@testset`. Gate numbers
are historical and not contiguous: retired gates left gaps and split gates kept
their number. `test/runtests.jl` includes every gate exactly once inside the
`QuaST gates` testset; `test/run_gates.jl` runs the files named on its command
line in one process.

## Recorded run

Recorded full-suite totals: **155 582 total / 155 580 passed / 0 failed / 2 broken**, 132 m 33.6 s on 8 threads, on 2027-01-02.

This is the canonical (non-superseded) record of a full-suite run; the public pages link here
for the full record. The tree has 270 gate files
and `runtests.jl` includes each of them exactly once.
The run's log is untracked
on the machine that produced it: `out_julia/full_suite_campaign_y_freeze.log`
(the `out_julia/` tree is git-ignored), so it is not part of the repository.

`scripts/check_counts.jl` (run by hand, not part of the suite) checks the
machine-readable totals line above, the gate-file count and the other
documented surfaces against this record. The assertion total is a runtime count
— `@test` sites inside loops expand during the run — so the check validates
agreement with this record rather than re-deriving the number; the limits are
stated in the script header.

## How to run

Run from the repository root after `Pkg.instantiate()`; the development setup is
in [CONTRIBUTING.md](../CONTRIBUTING.md#set-up).

```bash
julia --project=. test/run_gates.jl t_g229_default_balanced.jl             # one gate
julia --project=. test/run_gates.jl t_g136_box_aspect.jl t_g149_ev_cbf.jl  # several
julia --project=. --threads=8 test/runtests.jl                             # full suite
```

A warm kernel gate takes about two seconds; the checkpoint and regression gates
take minutes. The full suite takes about 133 minutes on eight threads (see
Recorded run above). CI runs the same file at four threads via manual workflow
dispatch (`gh workflow run gates`). A failing gate exits non-zero and prints
the failing testset.

## Gate families

The 270 files group by the subsystem they mostly exercise; a gate that spans two
layers is listed once, under the layer it drives. The file counts sum to 270.

| Subsystem | Gate numbers | What it pins | Files |
|---|---|---|---:|
| Core primitives and quadtree | G0, G18, G24, G31–G32, G41–G43, G80, G204, G216, G302 | GLL nodes, quadrature and reference element; quadtree build, face table and 2:1 balance; wall strip; nodal and L2 transfer; flat faces; reentrant `SolverContext` and concurrent multi-threaded solves | 12 |
| Stokes assembly and saddle | G27–G28, G33, G35, G37, G44, G50, G52, G69, G79, G92, G96–G97, G129, G137, G151, G154, G164, G179, G182, G189, G209, G214, G226–G228 | Taylor–Hood assembly; divergence and compressibility blocks; Schur, gauge and BFBT pressure blocks; direct and multigrid accuracy | 26 |
| Time stepping, energy, AMR and checkpoints | G36, G38–G40, G45–G46, G48–G49, G53, G55–G56, G59–G60, G63, G68, G71, G73–G74, G76–G77, G82–G85, G90, G112, G114, G147–G150, G173, G178, G186, G203, G210–G213, G215, G229–G230, G234, G240, G251, G280, G295–G297, G323, G332, G335, G338, G343, G347, G350 | BDF2 and CFL; entropy viscosity and heating; diagnostics rows; AMR marking, budgets, coarsening and wall refinement; checkpoint/restart and schema versioning; cap-aware fallback; Stage R3 ALE/AMR high-order CG/DG/PIC transport conservation; Stage T3 Piola ALE DG GCL, local BFS conservative DG limiter, same-step ALE+AMR ordering/hanging-node C^0 bounds, and two-mesh conservative CG ALE across all six CG transport solvers; Campaign U Stage U1 bounds-safe KOp/Vanka/PIC, scale-invariant GMRES, O(N) DG limiter, paired BDF2 ALE, harmonic ALE GCL, and adjoint/Newton-dissipation closure; Campaign V Stage V1 ALA-weighted DG AMR & ALE rescale, constrained L2 conservation, symmetry=:x mirror admission, wall_graded_tree seam/Lx, harmonic rtsafe, and composable task parallelism; Campaign W Stage W1 cross-order nodal transfer bounds, nonlinear MG/FGMRES/Newton-MG hardening, ALA/ALE transport, and checkpoint/TOML/CLI hardening; Campaign X Stage X2 SemDGP L2 coarsening, Q_2/Q_1 mass/transfer, O(1) quadtree coarsening, PolarAnnulus branch-cut/seam inverse, ALE diagnostics/budget/residual/BDF2 velocity checkpointing, Perple_X spaced headers, and Eulerian ALA DG GCL; Campaign Y Stage Y2 AMR wall_min_level/qt.maxlevel/axisym-indicator fixes, geometry_stamp & nodal conformity guards, periodic_x Newton/FSSA/thick-shell/two-phase fixes, axisym tracers/entrainment/ThermoTable/rectangular-EV/DG-ALE/volatile-ALE fixes, Wolfe/L-BFGS/eta_soft-adjoint fixes, and 2-mesh ALE diagnostics/strict-TOML/checkpoint-tracer relocation | 56 |
| Physics and rheology | G115–G120, G122–G128, G130–G134, G136, G139–G142, G156, G162–G163, G165, G167, G170, G185, G192–G201, G206, G231–G233, G239, G242, G244, G246–G250, G253–G257, G294, G300, G303, G307–G308, G310–G312, G315–G318, G321, G327, G330–G331, G336, G339–G340, G345–G346, G349 | Viscosity laws, yielding (including Rankine/Griffith tensile cutoff) and weak zones, composite/isostress closures (with Drucker–Prager/tensile yielding and analytical `MaterialModel` mixing derivatives), Peierls low-temperature exponential creep, true VEP trial-stress return mapping with exact irreversible dissipation and Eulerian stress advection (including axisymmetric cylindrical tensor diffusion), and paleowattmeter grain-size evolution/damage; phases and latent heat; EOS and reference state; Maxwell viscoelasticity; strain weakening (with optional EV); volume-weighted conservative thermochemical PIC tracers; multi-lithology materials, variable `k`/`H`/`G` and particle-borne history; geodynamic observables (CBF dynamic topography, gravity/geoid including interior/exterior cylindrical multipoles, plateness including axisymmetric spherical divergence) and `MantleScales` SI unit converter; external & modern community benchmarks (King 2010, Davies 2.3, van Keken 1997, Hager & O'Connell 1981, Crameri 2012, Schmeling 2008, Spiegelman 2016, van Keken 2008); high-resolution Eulerian composition (DG-SEM with Zhang–Shu limiter & CG-EV), 2-D multi-lithology Perple_X/HeFESTo/BurnMan thermodynamic tables + seismic velocities, V2–V5 TOML/VTK/VTP/DG coverage, and composite weighted AMR indicators; Katz (2003) partial melting, steady & transient McKenzie (1984)/Dannberg–Heister (2016) compressible anelastic symmetric three-field two-phase Darcy–Stokes compaction (including `pf_dirichlet_walls`, `pic_mode=:anderson`, zero-sparse-`K` matrix-free GMG + 2×2 Schur FGMRES, and mixed `SemDGP` local compaction conservation) with porosity/volatile transport and solitary waves, 1-D core cooling, deterministic multi-threaded speedup, discrete steady/transient Stokes–energy adjoints, horizontally periodic `CartesianBox`/`FreeSurfaceBox`, Stage R1 orthogonal-depth fixes, Stage S2 constitutive/VEP/TALA-ALA/Anderson closure, Stage T1 ALA two-phase/GMRES-MG/axisym-tensor/grain-TR-BDF2 closure, Stage T2 volume-weighted PIC/GL-buoyancy closure, Campaign U Stage U2 H_half_life/dual-FS/VEP-mix/diagnostics/SolverContext/L-BFGS closure, Campaign V Stages V2–V3 multipole gravity/axisym plate divergence/ALE alignment/IO hygiene and composite-yield/two-phase-MG lifts, Campaign W Stage W3 diagnostics/two-phase-walls/Peierls-softplus-GLL/AMR-symmetry/TOML-ThermoTable-safety closure, Campaign X Stage X1 open-wall CG transport boundary fluxes, latent base advection, adjoint VEP `eta_ref` & `:composite`/`:tosi` guards, cancellation-free Peierls inversion, scale-invariant FGMRES, and VEP/plastic UB closure, and Campaign Y Stage Y1 DG-ALE bounds guards, sparse MG coarsest solve, overflow-free VEP/Tosi limits, compressible `rho * lat_src`, hyperbolic solitary-wave profiles, ALE weakening JVP, FreeSurfaceBox/high-H CMB heat flux, Eulerian melting viscosity coupling, and weak-base/`k_fun`/side-wall energy closure | 79 |
| Linear solvers | G152–G153, G159, G174–G177, G180–G181, G183–G184, G187–G188, G190–G191, G202, G205, G207, G217–G225, G289, G304, G306, G320, G322, G324, G328–G329, G333–G334, G341–G342, G344 | `:auto` selection and fallback; matrix-free hierarchy and V-cycle; mapped `linear = :schur_cg` and `:lagged` solvers (including TALA/ALA and `SemDGP`); unweighted SPD calibrated Additive Schwarz overlapping velocity-patch Vanka (`mg_smoother = :vanka`) and standalone coupled `(u, p)` Vanka smoothers; inner GMRES-MG for nonsymmetric `K + Kgeo` / `K + Kgeo'` blocks; Walker–Ni QR Anderson acceleration; matrix-free Newton–Krylov + GMG and full orthogonality (mapped, per-wall/`:open`, TALA/ALA, `deviatoric`, `H_half_life`, `nu_cbf`, Maxwell/VEP, `tracer_history_weak`); Griewank–Walther Revolve checkpointed transient adjoints and L-BFGS PDE inversion (both direct and zero-sparse-`K` matrix-free MG, including implicit latent heat, entropy viscosity `ev > 0`, 4-block strain weakening, and Maxwell `:split` / VEP `:return_mapping` with irreversible dissipation and `SemDGP`); pressure preconditioners, caches and S1 solves; kernel specialisation, threading pins, 0-alloc stack-tuple point evaluation, fused parallel ALE-CG assembly and solve-local adjoint/FGMRES/saddle workspaces; multigrid convergence, Stage R2/R4, Campaign S S3/S4, Campaign T Stage T4–T5, Campaign V Stages V4–V5 discrete adjoint lifts, mapped solver/height-AMR lifts, and CPU hot-path optimization, and Campaign W Stage W2 VEP/pressure-dependent adjoint, `:eta_field`/`:H` sensitivity & Revolve custom-stepper lifts | 40 |
| Boundary conditions and regional cases | G113, G121, G138, G235–G236, G238, G241, G243, G258–G265, G305 | Per-wall free, rigid and open conditions; prescribed normal velocity and traction; time-dependent `(x, y, t)` closures and Neumann/Robin heat-flux BCs; gauge handling; channel and subduction-style cases | 17 |
| Geometry, mapping and annulus | G266–G279, G290, G292–G293, G299, G309, G313–G314, G326 | Affine, curved and generalized ALE free-surface (`FreeSurfaceBox`, `FreeSurfaceAnnulus`, harmonic/weighted-Laplace smoothing, surface processes, water/GIA loads, Newton–FSSA) maps; mapped operators, diagnostics, transfer, AMR and mapped-physics orthogonality (refstate/EOS, Maxwell, rho_multiplier, annulus nu_cbf/extdiag, wedge side_thermal); polar annulus geometry and benchmarks; locally conservative `Q_p / P_{-(p-1)}` discontinuous pressure (`SemDGP`) and 2-D axisymmetric spherical shell (`AxisymmetricShell`); ASPECT state import; demonstration frame stream; Stage S1 gauge/cache/axisym/ALE-DG closure | 22 |
| Guards, restart, API and configuration | G245, G252, G281–G288, G291, G298, G301, G319, G325, G337, G348, G351 | Non-finite and positive-input guards; restart guard, configuration keys and physics revision; restart physics policy; tiered public API, docstrings and reference sync; VTU/PVD/HDF5+XDMF export, TOML parameter cards with safe math expressions, declarative postprocessors/depth profiles, unified `scripts/quast.jl` CLI, Stage R5 orthogonal regression matrix, Campaign U Stage U3 restart/checkpoint/TOML/CLI/eta_ref closure, Campaign X Stage X3 thick-shell diagnostics, AMR hysteresis/self-mirror, anisotropic strain rate, high-order GLL, Nitsche Poisson `kappa`, VTK/PVD/CLI DG+tracer export, TOML/expr/seismic/context contracts, and 7-field checkpoint phases, and Campaign Y Stage Y3 cross-order L2 coarsening quadrature, thick-shell `depth`, stiff `FluvialPelagicProcess`, Poisson/`SemDGP`/BDF2 `dt_prev` guards, atomic checkpoints & partial-stress CLI export, O(N) chained math expressions, `heat_budget.u_grad_theta`, `nusselt_audit.wall_flux_gauss`, and docs/suite sync | 18 |

## Broken entries

The recorded run's two `broken` entries are G209 (`pressure_gauge`) and G214
(`pressure_equilibration`). Each is an explicit `@test_skip` for a data-dependent
realistic state: the step-6600 checkpoint for G209 and the step-7641 checkpoint
for G214, both produced by long runs and not committed. Set `G209_STATE` or
`G214_STATE` to a local checkpoint to run the skipped block. These are the only
two skip sites in the suite, so `0 failed / 2 broken` is the expected record for
a bare checkout.

## Bitwise and behavioural contracts

- **Reference pins.** A gate compares against a stored reference at a relative
  tolerance stated by the gate; the snapshot and regression gates pin the
  values of small deterministic runs, so a refactor that moves a number is
  caught before a benchmark has to be re-run.
- **Bitwise gates.** The suite's A/B gates compare raw IEEE bits, not just
  rounded values: the threaded V-cycle (G190), the Newton kernel (G202),
  checkpoint/resume (G213), assembly allocations (G217), the box and mapped
  kernels (G268) and the annulus restart (G290). A change that only moves code
  must leave every one of them unchanged. G181 checks that threaded assembly is
  deterministic and reports its bitwise matrices, but requires only round-off
  equality there, because the load sum changes association.
- **The nine-array dump.** The box path's canonical state dump is the nine
  arrays `theta`, `ux`, `uz`, `pv`, `hist`, `leaves`, `txx`, `tyy` and `txy`
  from a 6-step card. The per-array SHA-256 values and the SHA-256 of the whole
  dump are archived in
  [benchmarks/results/dump_state-hashes_p2.md](../benchmarks/results/dump_state-hashes_p2.md);
  they stay unchanged through the geometry and mapping work.
- **Schema and behavioural contracts.** G245, G252, G257 and G263 test
  `_run_config` and `_restart_guard` at runtime (including `fieldnames(Params)`
  exhaustiveness against `_RESTART_PHYSICS_KEYS`), and G228, G241, G255, G256
  and G257 include `examples/case_realistic_2d.jl` and
  `examples/calib_realistic_2d.jl` in isolated modules to exercise card parsing,
  `Params` wiring, `driver_kwargs`, `write_frame!` and header formatting
  directly. G252 replaces raw file-byte hashing with `PHYSICS_REVISION_LOG` and
  a Revision-2 behavioural golden contract (with explicit physics-mutant
  discrimination for `_advance_maxwell_stress!`, `maxwell_force_stress` and
  `_ve_soften_eta_factory`). The contributor rules are in
  [CONTRIBUTING.md](../CONTRIBUTING.md#house-rules).

## History

The suite has grown with the code: the first recorded cut had 185 gate files and
the current tree has 267. Earlier assertion totals are superseded by the
recorded run above. Gate numbers are not renumbered when files retire, which is
why the file count is lower than the highest gate number (G348).
