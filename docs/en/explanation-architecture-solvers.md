<p align="right"><a href="../en/explanation-architecture-solvers.md">English</a> · <a href="../zh/explanation-architecture-solvers.md">中文</a></p>

# Numerical design and solver trade-offs

- **Type:** Explanation
- **Audience:** Researchers choosing between discretization options, AMR strategies, linear/nonlinear solvers, and thermochemical formulations in QuaST.
- **Prerequisites:** Basic familiarity with finite elements, Stokes saddle-point systems, and mantle convection modeling.
- **Outcome:** A clear mental model of *why* QuaST's numerical components behave as they do, and which trade-offs govern accuracy, stability, and speed.

---

## Continuous vs discontinuous pressure

QuaST provides two inf-sup stable velocity–pressure pairs on Gauss–Legendre–Lobatto (GLL) tensor-product elements, integrated with $p + 2$ Gauss–Legendre quadrature points per direction and no mass lumping:

- **Taylor–Hood `Q_p / Q_{p-1}` (default, `pressure = :continuous`):** Shares pressure degrees of freedom across element edges. It minimizes pressure unknowns, integrates cleanly with the geometric multigrid hierarchy and matrix-free Newton–Krylov solver, and reaches optimal convergence on smooth buoyancy fields.
- **Locally conservative `Q_p / P_{-(p-1)}` (`pressure = :discontinuous`, `SemDGP`):** Uses element-local Legendre pressure modes with no inter-element continuity. Because the constant mode `1` belongs to every leaf's test space, the discrete divergence integrates to machine precision (`~1e-15`) on *every individual element*.

**When to choose each:** Keep `:continuous` for thermally smooth convection or when minimizing pressure unknowns matters most. Switch to `:discontinuous` when sharp compositional density jumps or phase boundaries cause checkerboard pressure oscillations or local mass-balance leakage on `Q_p / Q_{p-1}`. `SemDGP` works with `:direct`, matrix-free `:mg` (default viscosity-weighted pressure mass diagonal; only `mg_pressure_mode = :stiffness` and `mg_pressure_precond = :pcd` are refused), and `pic_mode = :newton`. The trade-off is memory and pressure DOF count: `P_{-(p-1)}` carries `p(p+1)/2` unshared pressure modes per leaf (3 per leaf at `p = 2` vs ~1 shared node). On curved free-slip domains with a pinned pressure gauge, every unpinned leaf satisfies $\int\_K \nabla\cdot\mathbf u\_h\,\mathrm dV = 0$ to machine precision, while the single pinned leaf absorbs the global $O(h^3)$ curved-boundary flux residual.

---

## Balanced AMR and cap-aware progress

QuaST builds meshes on a 2:1-balanced quadtree where adjacent leaves differ by at most one refinement level. Hanging nodes on coarse–fine edges are eliminated algebraically by exact polynomial interpolation from the coarse edge into the fine edge, preserving $C^0$ conformity without modifying element quadrature.

Three design choices shape adaptive behavior:

1. **Why wall strips exist.** In mantle convection, global `V_rms` converges on coarse grids while wall Nusselt numbers depend on sharp gradients inside thin thermal boundary layers. Refining only on interior temperature jumps under-resolves the boundary layers. Holding leaves within `wall_strip` at `wall_min_level` concentrates cells where heat flux is measured without paying for uniform refinement across the interior (measured convergence in [Validation evidence and scope](validation.md#steady-benchmarks)).
2. **Why weighted `:composite` indicators exist.** A temperature-only gradient-jump indicator misses shear bands in viscoplastic lithospheres, phase boundaries, free-surface relief, and compositional interfaces that carry little thermal contrast. Weighted `:composite` scoring normalizes and combines `theta`, `velocity`, `composition`, `plastic`, `phase`, and `free_surface` signals into one refinement criterion.
3. **Why cap-aware max-level fallback exists.** When an adaptive run approaches `max_leaves`, 2:1 balancing cascades can cause every candidate refinement at `max_level` to exceed the budget, freezing the mesh even as plumes migrate. Setting `amr_cap_aware = true` temporarily demotes the refinement ceiling for that cycle so coarser regions can still track moving plumes while staying strictly under `max_leaves`. The library default remains `false` to preserve historical checkpoint trajectories; the realistic annulus demo enables it explicitly.

---

## Linear and nonlinear solver trade-offs

### Direct shift-ladder vs matrix-free geometric multigrid

At each Stokes solve, QuaST solves the indefinite saddle-point system with either:

- **Sparse direct (`linear = :direct`):** Assembles the sparse system and factors it with UMFPACK (optionally with symmetric Ruiz equilibration `stokes_scaling = :equilibrated`). If the unshifted solve fails outright, QuaST first tries priority tiny diagonal shifts (`1e-14`, `1e-13`), followed by the standard shift ladder (`1e-12`, `1e-10`, `1e-8`) until the true saddle residual meets tolerance. Direct factorization is insensitive to viscosity contrast (`10^6+`) and handles `SemDGP`, coupled two-phase compaction, and small meshes (`< 2 000` saddle DOFs) in milliseconds. Its cost scales super-linearly with unknowns and is single-threaded.
- **Matrix-free geometric multigrid (`linear = :mg`):** Uses flexible GMRES with a block-triangular preconditioner: a geometric velocity V-cycle over the quadtree hierarchy (matrix-free operator application + damped Jacobi or overlapping velocity-patch Vanka smoothers, threaded up to `min(8, Threads.nthreads())`; `:sgs` is available with `mg_operator = :sparse`) paired with a BFBT/viscosity-scaled Schur-complement pressure solve. Nonsymmetric `K + Kgeo` (forward) and `K + Kgeo'` (adjoint) velocity blocks under `deviatoric = true` use zero-allocation right-preconditioned inner GMRES (`mg_vel_solver = :gmres`). Memory grows linearly with leaf count, enabling million-DOF runs on a single workstation.

On a 10 000-leaf realistic box (8 threads), warm `:mg` solves Stokes in `1.36 s` (`1.3 GB` RSS) vs `3.37 s` (`2.4 GB` RSS) for `:direct`. The `:auto` heuristic selects `:mg` whenever saddle DOFs reach `>= 20 000` (any viscosity contrast) or `>= 2 000` at contrast `<= 100`, and falls back to `:direct` otherwise.

### Pointwise Jacobi vs overlapping and coupled Vanka smoothers

Diagonal Jacobi smoothing is fast and memory-light for smooth viscosity fields, but its smoothing factor degrades when a sharp `10^6` viscosity inclusion sits inside a coarse patch or when large ALE surface relief distorts element aspect ratios.

- **Overlapping velocity-patch Vanka (`mg_smoother = :vanka`, available on `run_semquad_simulation`, TOML cards, `solve_semquad_stokes_var`, and `QuaST.make_semquad_mg`):** Factors the exact reduced leaf stiffness $A\_K$ on each element patch and combines patch solves as an unweighted SPD Additive Schwarz smoother (`B_0 = sum_K R_K' A_K^{-1} R_K`) using pure-Julia column-major triangular solves. A deterministic power iteration (`16–32` steps) calibrates $\lambda\_{\max}(B\_0 A)$ on each level and scales each sweep by `min(1.5 * omega, 1.0) / (1.10 * lam_max)`, avoiding over-damping on 2:1 AMR meshes while preserving strict positive definiteness for inner CG (`mg_vel_solver = :cg`) and matrix-free or sparse GMG hierarchies.
- **Coupled `(u_K, p_K)` saddle Vanka (`make_semquad_vanka` / `semquad_vanka_smooth!`):** Standalone local coupled velocity–pressure patch smoother on both Taylor–Hood and discontinuous `SemDGP` spaces (not wired inside `SemQuadMG`), targeting strongly coupled local incompressibility errors.

Default `mg_smoother = :auto` keeps `:jacobi` on `CartesianBox` and smooth low-order mapped meshes to minimize setup cost, and automatically selects `:vanka` on mapped curved domains when `p >= 4` or viscosity contrast reaches `>= 1e3`. Pass `mg_smoother = :vanka` explicitly on box problems with sharp `10^6` viscosity inclusions or heavily distorted ALE meshes.

### Picard, Anderson acceleration, and matrix-free Newton–Krylov

Strong strain-rate-dependent rheologies (dislocation creep, Peierls creep, Drucker–Prager yielding) make fixed-point Picard iteration slow or oscillatory.

- **Picard (`pic_mode = :picard`):** Linearizes viscosity at the previous iterate. Each solve is symmetric positive definite in the velocity block and cheap, but convergence is linear and may stall near sharp yield zones without damping (`pic_relax < 1`).
- **Walker–Ni QR Anderson (`pic_mode = :anderson` / `solve_semquad_stokes_anderson`):** Accelerates Picard fixed-point iterates in scaled `(u, p)` space using safeguarded QR Type-II Anderson mixing (`anderson_m`), keeping the Stokes velocity block SPD and compatible with matrix-free `:mg`.
- **Newton–Krylov + GMG (`pic_mode = :newton`):** Adds the directional viscosity derivative to form the full Newton tangent. Because raw non-Newtonian tangents can lose positive definiteness when the stress exponent is large, QuaST uses SPD tangent regularization (projecting local strain-rate derivatives into the SPD cone) and Eisenstat–Walker inexact Krylov tolerances with Armijo backtracking line search. The tangent operator is applied matrix-free and preconditioned by the same GMG hierarchy across Cartesian boxes, mapped annuli, per-wall `:open`/`:rigid` BCs, TALA/ALA compressibility, and ALE free surfaces (Newton–FSSA).

Use Picard for linear or weakly nonlinear rheologies and steady-relaxation benchmarks; switch to `:anderson` for strongly yielding viscoplastic problems where Newton tangents are nonsmooth, or `:newton` for quadratic convergence on smooth nonlinear creep and coupled thermal–mechanical steps.

### Single-node parallelism and memory ceiling

QuaST is a shared-memory single-node solver (no MPI). Deterministic multi-threading accelerates matrix-free MG V-cycles (`mg_threads`), sparse assembly (`assemble_threads`), PIC tracer advection (`tracer_threads`), and DG-SEM transport (`dg_threads`). Concurrent parameter sweeps run safely on separate Julia tasks by passing an explicit `SolverContext()` to each call. Because all data live on one node, host RAM sets the upper mesh limit (~63–69 kB/leaf on the annulus; 128×1536 fits in 13.7 GB, whereas 512×2048 requires 66–72 GB).

### Revolve checkpointing and Sobolev-preconditioned inversion

Full-storage transient adjoints (`solve_semquad_adjoint_transient`) keep every forward step in RAM, so memory grows linearly as $O(N\_{\mathrm{steps}})$. For long convection trajectories, `solve_semquad_adjoint_revolve` implements Griewank & Walther (2000) optimal binomial checkpointing (`revolve_beta`, `revolve_actions`): storing only $s$ Markov checkpoints (`theta`, `theta_prev`, `theta_prev2` for BDF2) cuts memory to $O(\log N\_{\mathrm{steps}})$ while recomputing only the mathematically minimum number of forward segments, producing gradients identical to full storage (`< 1e-10`). Passing `linear = :mg` (or `:auto`) removes sparse velocity assembly across forward Newton, reverse transpose saddle solves (using exact matrix-free `Ktan'` and row-2 `Kp'` operators with FGMRES), sensitivity evaluation, and L-BFGS inversion.

When inverting for an initial temperature field $\theta\_0$ (`invert_semquad_initial_condition`), a naive Euclidean L-BFGS update stalls because `Q_p` GLL mass weights span a `1:4:16` ratio across element corners, edges, and interiors—making the discrete gradient wildly unbalanced in nodal coordinates. Preconditioning the two-loop L-BFGS inverse Hessian with the Hilbert-space Riesz/Sobolev map $H\_0 = (M\_{\mathrm{red}} + \alpha\_1 K\_{H^1})^{-1}$ and scale-invariant Barzilai–Borwein scaling restores mesh-independent convergence.

---

## Reference viscosity, viscoelasticity, and contrast collapse

### Why `eta_ref` anchors `Ra`

In QuaST, `Ra` is defined with `eta_ref`, and every Stokes solve divides the evaluated constitutive viscosity by `eta_ref`. Scaling both the viscosity law and `eta_ref` by a constant leaves the physical flow invariant (verified to round-off in [Validation evidence and scope](validation.md#viscoelasticity-eta_ref-and-automated-regression-gates)). Because composite laws can drop orders of magnitude below the calibration point inside the hot convecting interior, the nominal card `Ra` does not equal the vigor of convection. Always report the developed interior Rayleigh number `Ra_interior` alongside nominal `Ra`.

### How Maxwell viscoelasticity reshapes conditioning

With finite shear modulus `G`, the effective Maxwell viscosity is $\eta\_{\mathrm{eff}} = \eta / (1 + \eta / (G\,\Delta t))$. In stiff cold lithosphere where $\eta \gg G\,\Delta t$, $\eta\_{\mathrm{eff}}$ saturates near $G\,\Delta t$ rather than climbing to `eta_max`. On the developed realistic box card (`G * dt = 1.485`), this elastic cap collapses the active viscosity contrast from `3.3e6` down to `~5e2`, cutting linear-solver work by roughly one third.

Two subtleties govern physical fidelity:

- **Co-rotation and Eulerian stress advection:** `:linear` is accurate only when the rotational step angle $|\omega|\,\Delta t$ is small (monitored via `corotation_guard`). Use `:exact` (matrix exponential rotation) for large rotations. When viscous/plastic material advects rapidly across the Eulerian mesh without tracers, enable operator-split Eulerian stress advection (`maxwell_advection = :cn | :be`) so stored elastic stresses transport with the flow while remaining traceless.
- **VEP coupling, tensile cutoff, and energy partition:** Default `:split` clips viscous stress against the yield surface outside the elastic update. True VEP trial-stress return mapping (`maxwell_vep = :return_mapping`) computes the elastic trial stress first and returns excess stress radially onto the yield surface (including optional Rankine/Griffith tensile cutoff `yield_tensile` to cap unphysical near-surface tension in rifts and trenches). Under `heating_dissipation = true`, QuaST uses the exact irreversible dissipation $\Phi\_{\mathrm{irr}} = \Phi\_{\mathrm{visc}} + \Phi\_{\mathrm{pl}}$ (`vep_dissipation`, `semquad_vep_energy_partition`) rather than total mechanical work, so reversible elastic energy storage $\dot W\_{\mathrm{el}}$ never spuriously heats the lithosphere.

---

## Thermochemical transport and free-surface trade-offs

### Choosing a compositional method

| Method | Strengths | Trade-offs |
|---|---|---|
| **Lagrangian PIC (`tracers`)** | Virtually zero numerical diffusion; carries physical volume weights $w\_p$ with mass-conserving AMR split/merge control and unbiased 2:1 AMR projection; transports per-particle history (plastic strain, stress, depletion, porosity) naturally across AMR. | Particle sampling noise on coarse projection; population control parameters still matter in extreme shear. |
| **Eulerian DG-SEM (`dg_fields`)** | Strictly conservative to machine precision; high-order accurate with Zhang–Shu positivity/bounds limiter, Piola ALE GCL flux splitting, and local face-neighborhood BFS conservative redistribution; fast deterministic threading. | Slight interface smearing over very long overturning times compared to PIC; does not carry Lagrangian point history. |
| **Eulerian CG-EV (`comp_ev_fields`)** | Shares the existing `Q_p` nodal mesh, BDF2 energy machinery, and two-mesh conservative ALE mass operator; minimal memory overhead. | More diffusive across sharp compositional interfaces than PIC or DG-SEM. |

### Sticky-air vs ALE free surface with FSSA

Approximating a free surface with a low-viscosity sticky-air layer introduces a sharp `10^3–10^5` viscosity jump right at the boundary and degrades Krylov conditioning. QuaST's ALE free surfaces (`FreeSurfaceBox`, `FreeSurfaceAnnulus`) move the physical mesh boundary directly and remove the sticky-air layer altogether.

Because explicit free-surface advection suffers from the "drunken-sailor" sloshing instability at mantle time steps, QuaST adds Kaus (2010) / Rose et al. (2017) implicit Free Surface Stabilization Algorithm (FSSA) terms directly into the Stokes bilinear form (`fs_theta`, `fs_gamma_top`). For large topographic relief, harmonic or weighted-Laplace internal mesh smoothing (`ale_smoothing = :laplace` / `:weighted_laplace`) prevents element inversion beneath steep trenches or mountain belts without global remeshing.

### Transient two-phase Darcy–Stokes (`:coupled` vs `:split`)

Coupling melt percolation into `run_semquad_simulation` via `TwoPhaseModel` raises two numerical traps: fluid velocity $\mathbf u\_f = \mathbf u\_s - (K\_D/\phi)(\nabla p\_f - \rho\_f\mathbf g)$ becomes singular as $\phi \to 0$, and strong melt-buoyancy/compaction coupling requires consistent pressure partitioning. QuaST avoids the $\phi \to 0$ singularity by writing porosity transport in solid-frame conservative form driven by the finite compaction source $-p\_c / \xi(\phi)$, conserving total porosity mass (and $\int\bar\rho\phi\,\mathrm dV$ under ALA) to machine precision (`~1e-12–1e-15`). Choose `mode = :coupled` for exact symmetric 3-field `(u_s, p_f, p_c)` compaction waves and high-porosity magma channels under Boussinesq or compressible anelastic ALA (`refstate` with `mass_form = :anelastic`), supporting `:direct`, zero-sparse-`K` matrix-free GMG + 2×2 Schur FGMRES (`linear = :mg` / `:auto`), permeable fluid-pressure boundaries (`pf_dirichlet_walls`), and mixed locally conservative `SemDGP` compaction (`Q_p / Q_{p-1}(p_f) / P_{-(p-1)}(p_c)`). Choose `mode = :split` when you prefer operator-split Darcy solves (`solve_semquad_darcy_compaction`, `darcy_solver = :direct | :cg`). Transient `two_phase` runs support `pic_mode = :picard` and Walker–Ni QR `:anderson`.

---

## Why three Nusselt definitions exist

QuaST exposes three discrete wall-flux families, all defined mathematically in [Governing equations reference](reference-equations.md#nusselt-numbers-and-energy-closure):

1. **Family A — Pointwise GLL wall gradient (`Nu_top`, `Nu_bot`):** Exact derivative of the discrete polynomial at the wall. Second-order accurate and invariant under wall refinement of a fixed field, so it is the standard quantity to quote when the thermal boundary layer spans at least 2–4 wall cells.
2. **Family B — Steady consistent boundary flux (`semquad_nu_cbf`):** Weak residual of the steady diffusion–advection operator summed over wall DOFs. First-order accurate in wall height $h$, differing from Family A by $-\frac{h}{3}\,\theta''\_{\mathrm{wall}}$. Because it integrates interior flux imbalances rather than differentiating a coarse boundary polynomial, it is much closer to the converged flux on coarse walls (as seen on the 16×192 annulus vs ASPECT).
3. **Family C — Transient BDF2 consistent boundary flux:** Same weak residual including the BDF2 time-derivative term (the definition ASPECT's `heat flux statistics` outputs). Use Family C when closing the discrete step-by-step energy budget to solver tolerance.

When the wall boundary layer is well resolved, all three families converge onto one another (see the 2b comparison in [Validation evidence and scope](validation.md#steady-benchmarks)). Reporting `Nu_top`/`Nu_bot` alongside wall cell height `h_wall` and boundary-layer thickness `delta_T` makes resolution adequacy transparent.
