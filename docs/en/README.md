<p align="right"><a href="../en/README.md">English</a> · <a href="../zh/README.md">中文</a></p>

# QuaST Documentation (English)

Choose a document by what you need to accomplish right now. Essentials come first; specialized modeling domains are split into independent topic booklets so you only read what your problem uses.

---

## Learn from scratch (Tutorial)

- [Quickstart tutorial](quickstart.md) — Install QuaST, run the shipped realistic smoke test, write and execute a short Julia convection script, and export a ParaView `.vtu` file.

---

## Accomplish a task (How-to guides)

Start with **Essentials** for core workflows shared across every model, then open only the specialized booklet your study needs:

1. **Essentials (core daily workflows):** [Essential workflows how-to](howto-essentials.md) — Closed/wedge `PolarAnnulus` and `:periodic_x` boxes, per-wall `:open`/`:rigid` and thermal `:robin`/`:flux` BCs, composite AMR, HDF5 checkpoint/restart, TOML cards with compiled math expressions, declarative postprocessing & `scripts/quast.jl` CLI, concurrent `SolverContext` sweeps, ParaView export, and failure recovery.
2. **Booklet 1 — Thermochemical lithosphere & rheology:** [Lithosphere, composition, and rheology how-to](howto-lithosphere-composition.md) — PIC tracers vs DG-SEM vs CG-EV, multi-lithology `MaterialModel` + 2-D `ThermoTable` + `MantleScales`, Peierls creep, true VEP return mapping with Rankine tensile cutoff, Eulerian stress advection and exact VEP dissipation, and paleowattmeter grain-size damage.
3. **Booklet 2 — Free surfaces, spherical shells & planetary physics:** [Free surfaces, spherical shells, and planetary physics how-to](howto-freesurface-planetary.md) — `FreeSurfaceBox` (closed or `:periodic_x`) + FSSA + surface processes + water/GIA loads, `FreeSurfaceAnnulus` + harmonic smoothing, `AxisymmetricShell` + discontinuous-pressure `SemDGP`, Katz (2003) partial melting + 1-D core cooling, and steady/transient coupled two-phase Darcy–Stokes flow with porosity & volatile transport.
4. **Booklet 3 — Performance, inversion & verification:** [Solvers, adjoints, diagnostics, and benchmarks how-to](howto-solvers-adjoints-benchmarks.md) — Matrix-free Newton–Krylov + GMG and Vanka patch smoothers, discrete steady/transient/Revolve adjoints and Hilbert-space L-BFGS inversion, dynamic topography / gravity / geoid / plateness / seismic `Vp`/`Vs`, and ASPECT / external / modern community benchmark workflows.

---

## Look up exact facts (Reference)

- [Governing equations reference](reference-equations.md) — Exact PDEs, sign conventions, constitutive laws, melting/two-phase/core-cooling equations, ALE kinematics, diagnostics, and adjoint definitions.
- [Configuration, schemas, and outputs reference](reference-config.md) — Complete `Params` fields, `run_semquad_simulation` keywords, validation refusals, return struct, `history.csv`, box frames, HDF5 v2 checkpoints, TOML v1 cards, and `CASE_*` env vars.
- [Shipped examples reference](examples.md) — Canonical command table, modes, wall clocks, and expected check numbers for every script in `examples/`.
- [Julia API reference](../api.md) — Generated listing of all exported symbols and docstrings.

---

## Understand design and evidence (Explanation)

- [Numerical design and solver trade-offs](explanation-architecture-solvers.md) — Why `Q_p/Q_{p-1}` vs `SemDGP`, balanced AMR and cap-aware progress, direct vs matrix-free GMG and Vanka smoothers, Picard vs Newton–MG, Revolve checkpointing and Sobolev L-BFGS preconditioning, `eta_ref` and viscoelastic contrast collapse, transient two-phase modes, and why three Nusselt definitions exist.
- [Validation evidence and scope](validation.md) — Blankenbach, Tosi, 2-D annulus, King (2010), Davies 2.3, van Keken (1997 & 2008), Hager (1981), Crameri (2012), Schmeling (2008), Spiegelman (2016), and solitary-wave tables, GCI error bars, ASPECT cross-code analysis, viscoelastic checks, and explicit scope limits.
