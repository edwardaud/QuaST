<p align="right"><a href="../en/howto-freesurface-planetary.md">English</a> · <a href="../zh/howto-freesurface-planetary.md">中文</a></p>

# Free surfaces, spherical shells, and planetary physics how-to

- **Type:** How-to
- **Audience:** Users modeling deforming topography and GIA loads with ALE free surfaces, 2-D axisymmetric spherical shells with locally conservative discontinuous pressure, Katz (2003) peridotite partial melting, 1-D core cooling, or two-phase Darcy–Stokes compaction.
- **Prerequisites:** Familiarity with [Essential workflows how-to](howto-essentials.md); commands run from the repository root with `julia --project=. --threads=4`.
- **Outcome:** Runnable recipes with expected outputs for `FreeSurfaceBox`, `FreeSurfaceAnnulus`, `AxisymmetricShell` + `SemDGP`, partial melting + core cooling, and two-phase compaction.

---

## Run an ALE free-surface box with FSSA, surface processes, and water loading

Set the top wall to `:open` (`wall_bc = (:free, :free, :rigid, :open)`), enable implicit FSSA (`fs_top = true`, `fs_theta = 1.0`, `fs_gamma_top > 0`), and optionally couple weighted-Laplace mesh smoothing, critical-slope hillslope diffusion (`NonlinearHillslopeProcess`), and ocean/ice loading (`WaterLoadModel`):

```julia
using QuaST, Printf

qt = Quadtree(2; Lx=1.0, cells_x=4, cells_y=4)
g0 = FreeSurfaceBox(; Lx=1.0, nx=17, top_fun=x -> 0.02 * cospi(x),
                    ale_smoothing=:weighted_laplace, ale_stiff_wall=2.0)
pr = Params(Ra=0.0, eta_law=:expT, deta_T=1.0,
            bc=:free, wall_bc=(:free, :free, :rigid, :open))
ss = make_semstokes(qt, 2; geom=g0)

res = run_semquad_simulation(qt, pr, zeros(ss.su.N); geom=g0, p=2,
                             tstop=Inf, maxsteps=5, dt0=0.1, dtmax=0.1,
                             fs_top=true, fs_theta=1.0, fs_gamma_top=10.0,
                             fs_surface_process=NonlinearHillslopeProcess(0.01, 1.0),
                             fs_load_top=WaterLoadModel(3.0; y_sea=0.0),
                             linear=:direct)
h_init = maximum(abs, g0.top_h)
h_end = maximum(abs, res.geom.top_h)
@printf("h_init=%.6f h_end=%.6f decay_ratio=%.4f\n", h_init, h_end, h_end / h_init)
```

**Expected output:**

```text
h_init=0.020000 h_end=0.010973 decay_ratio=0.5486
```

**Options:**
- For a horizontally periodic deforming top surface (e.g., periodic ridge/plume domains), construct both `Quadtree(...; seam=:periodic_x)` and `FreeSurfaceBox(...; seam=:periodic_x)`.
- For coupled subaerial fluvial incision and marine pelagic sedimentation, substitute `FluvialPelagicProcess(K_sp=..., y_sea=0.0, S_pelagic=...)`.
- For time-dependent ice/water surface loads (glacial isostatic adjustment), pass a closure `(x, t) -> load_traction` to `fs_load_top`.
- `pic_mode = :newton` supports full Newton–FSSA coupling on deforming free surfaces.

---

## Deform a closed annular free surface with harmonic mesh smoothing

On `FreeSurfaceAnnulus`, wall 1 is the inner circle (`R0`) and wall 2 is the outer circle (`R1`). Open the outer circle (`wall_bc = (:free, :open, :same, :same)`) and enable harmonic internal mesh smoothing (`ale_smoothing = :laplace`):

```julia
using QuaST, Printf

qt = Quadtree(1; Lx=2.0 / 16.0, cells_x=2, cells_y=16, seam=:periodic)
for lf in collect(qt.leaves); refine!(qt, lf); end
balance!(qt)

g0 = FreeSurfaceAnnulus(; R0=1.22, R1=2.22, Phi=2.0 * pi, nphi=33,
                        seam=:periodic, top_fun=phi -> 0.01 * cos(2.0 * phi),
                        ale_smoothing=:laplace)
pr = Params(Ra=0.0, eta_law=:expT, deta_T=1.0,
            bc=:free, wall_bc=(:free, :open, :same, :same))
ss = make_semstokes(qt, 2; geom=g0)

res = run_semquad_simulation(qt, pr, zeros(ss.su.N); geom=g0, p=2,
                             tstop=Inf, maxsteps=4, dt0=0.05, dtmax=0.05,
                             fs_top=true, fs_theta=1.0, fs_gamma_top=10.0,
                             linear=:direct)
@printf("ann_h_init=%.6f ann_h_end=%.6f\n",
        maximum(abs, g0.top_h), maximum(abs, res.geom.top_h))
```

**Expected output:**

```text
ann_h_init=0.010000 ann_h_end=0.005483
```

---

## Run a 2-D axisymmetric spherical shell with discontinuous pressure (`SemDGP`)

Pair `AxisymmetricShell` (exact $2\pi r\_c$ volume measure and hoop strain $u\_r / r\_c$) with `pressure = :discontinuous` (`Q_p / P_{-(p-1)}`) for machine-precision local element mass conservation:

```julia
using QuaST, Printf

qt = Quadtree(2; Lx=4.0 / 8.0, cells_x=4, cells_y=8)
g = AxisymmetricShell(1.22, 2.22; phi_min=-0.4 * pi, phi_max=0.4 * pi)
pr = Params(Ra=1.0e4, H=0.0, eta_law=:expT, deta_T=1.0, bc=:free)
ss = make_semstokes(qt, 2; geom=g, pressure=:discontinuous)
th0 = [0.02 * sinpi(height(g, x, y)) * cos(2.0 * atan(y, x)) for (x, y) in ss.su.coords]

res = run_semquad_simulation(qt, pr, th0; geom=g, p=2,
                             pressure=:discontinuous, tstop=Inf, maxsteps=5,
                             dt0=1.0e-4, dtmax=1.0e-4, linear=:direct)
lmc = semquad_local_mass_conservation(res.ss, res.ux, res.uz)
@printf("steps=%d Vrms=%.6f unpinned_max_div=%.3e pinned_err=%.3e\n",
        res.steps, res.history[end][5],
        maximum(abs, lmc.leaf_divs[2:end]),
        abs(lmc.leaf_divs[1] - lmc.sum_div))
```

**Expected output:**

```text
steps=5 Vrms=2.834705 unpinned_max_div=7.991e-14 pinned_err=2.555e-14
```

Every unpinned leaf satisfies $\int\_K \nabla\cdot\mathbf u\_h\,\mathrm dV = 0$ to `~1e-14`, while pinned leaf 1 absorbs exactly the global $O(h^3)$ curved free-slip boundary flux `lmc.sum_div`. `SemDGP` also works with `linear = :mg` (default viscosity-weighted pressure mass diagonal) and `pic_mode = :newton`.

---

## Couple Katz (2003) peridotite partial melting with 1-D core cooling

Partial melting requires a `MantleScales` converter and a tracer swarm carrying `"depletion"` and `"porosity"` channels (`nfields = 2`). Add `CoreCoolingModel` to evolve the core–mantle boundary temperature `res.T_cmb` self-consistently with the bottom heat flux:

```julia
using QuaST, Printf

sc = MantleScales(D=2.89e6, dT=2500.0, rho0=3300.0, alpha=3.0e-5,
                  cp=1250.0, kappa=1.0e-6, eta0=1.0e21, g=9.81, T_surf=300.0)
mm_melt = KatzMeltingModel(phi_max=0.02, alpha_melt=25.0)
cc = CoreCoolingModel(; C_core=0.3, T_cmb0=1.0)

qt = Quadtree(2; Lx=1.0, cells_x=4, cells_y=4)
sq = make_semquad(qt, 2)
pr = Params(Ra=1.0e4, H=0.0, eta_law=:expT, deta_T=10.0, bc=:free)
th0 = [0.15 * sinpi(y) * cospi(x) for (x, y) in sq.coords]
swarm = init_tracers(sq, (x, y) -> (0.0, 0.0);
                     nfields=2, names=["depletion", "porosity"],
                     per_leaf=9, seed=11)

res = run_semquad_simulation(qt, pr, th0; p=2, tstop=Inf, maxsteps=4,
                             dt0=5.0e-4, dtmax=5.0e-4, linear=:direct,
                             tracers=swarm, melting_model=mm_melt,
                             melting_scales=sc, core_cooling=cc)
@printf("steps=%d T_cmb=%.6f melt_extracted=%.6e\n",
        res.steps, res.T_cmb, res.melt_extracted)
```

**Expected output:**

```text
steps=4 T_cmb=0.968868 melt_extracted=6.874395e-01
```

**Notes:**
- `CoreCoolingModel` requires `bot_thermal = :fixed` (the default). You can also construct it directly from dimensional core parameters via `CoreCoolingModel(sc; R_c=3.48e6, rho_c=10900.0, c_pc=840.0, T_cmb0_K=...)`.
- Pass `melting_X_H2O > 0` to depress the Katz (2003) hydrous solidus.

---

## Solve coupled two-phase Darcy–Stokes compaction flow

Use `solve_semquad_two_phase_stokes` on either a continuous-pressure (`pressure = :continuous`, $Q\_p / Q\_{p-1} / Q\_{p-1}$) or locally conservative discontinuous-pressure (`pressure = :discontinuous`, $Q\_p / Q\_{p-1}(p\_f) / P\_{-(p-1)}(p\_c)$) `SemStokes` space to solve the symmetric lock-free three-field $(\mathbf u\_s, p\_f, p\_c)$ McKenzie (1984) / Dannberg–Heister (2016) system with `linear = :direct`, `:mg` (zero-sparse-`K` matrix-free GMG + coupled 2×2 Schur FGMRES), or `:auto`, and recover melt migration velocity $(\mathbf u\_f)$:

```julia
using QuaST, Printf

qt = Quadtree(2; Lx=1.0, cells_x=4, cells_y=4)
ss = make_semstokes(qt, 2)
phi_fn(x, y) = 0.05 * exp(-((x - 0.5)^2 + (y - 0.5)^2) / 0.04)

tp = solve_semquad_two_phase_stokes(ss, qt, (x, y) -> 1.0,
                                    (x, y) -> 0.0, (x, y) -> 10.0 * phi_fn(x, y),
                                    phi_fn; k0=1.0, n_perm=3.0, eta_f=1.0e-2,
                                    eta_s=1.0, rho_f_gy=-5.0, deviatoric=true)
@printf("max_us=%.6e max_pc=%.6e max_uf=%.6e\n",
        maximum(hypot.(tp.ux_s, tp.uz_s)), maximum(abs, tp.p_c),
        maximum(hypot.(tp.ux_f, tp.uz_f)))
```

**Expected output:**

```text
max_us=4.990480e-03 max_pc=1.393578e+00 max_uf=1.914711e-01
```

Wherever porosity $\phi = 0$, the compaction block automatically locks free ($p\_c = 0$) and recovers standard incompressible Taylor–Hood Stokes identically.

### Transient coupled magma migration (`TwoPhaseModel`)

To evolve porosity $\phi$ and optional equilibrium bulk volatiles $X\_{\mathrm{H\_2O}}$ directly inside `run_semquad_simulation` (with conservative solid-frame porosity transport and melt heat advection), pass `two_phase = TwoPhaseModel(...)`, `porosity0`, and `volatile0`:

```julia
using QuaST, Printf

qt = Quadtree(2; Lx=1.0, cells_x=4, cells_y=4)
sq = make_semquad(qt, 2)
pr = Params(Ra=1.0e3, H=0.0, eta_law=:expT, deta_T=1.0, bc=:free, deviatoric=true)
th0 = [0.02 * cospi(x) * sinpi(y) for (x, y) in sq.coords]
phi0 = [0.02 + 0.03 * exp(-((x - 0.5)^2 + (y - 0.4)^2) / 0.04) for (x, y) in sq.coords]
vol0 = [0.002 for _ in sq.coords]
tpm = TwoPhaseModel(; mode=:coupled, k0=1.0, n_perm=3.0, eta_f=1.0, eta_s=1.0,
                    drho_melt=5.0, melt_heat_advection=true, volatile_D=0.05)

res = run_semquad_simulation(qt, pr, th0; p=2, tstop=Inf, maxsteps=4,
                             dt0=5.0e-4, dtmax=5.0e-4, linear=:direct,
                             two_phase=tpm, porosity0=phi0, volatile0=vol0)
M = semquad_mass(res.ss.su)
m0 = sum(M * phi0); m1 = sum(M * res.porosity)
@printf("steps=%d max_phi=%.6f max_uf=%.6e mass_rel=%.2e\n",
        res.steps, maximum(res.porosity), maximum(hypot.(res.ux_f, res.uz_f)),
        abs(m1 - m0) / m0)
```

**Expected output:**

```text
steps=4 max_phi=0.049491 max_uf=5.134764e-01 mass_rel=0.00e+00
```

Both `mode = :coupled` and `mode = :split` support `linear = :direct`, matrix-free `:mg`, and `:auto`, as well as `pic_mode = :picard` or `:anderson`, `pressure = :continuous` or `:discontinuous`, and permeable melt-extraction boundaries via `pf_dirichlet_walls = [:top]` even on closed solid domains. You can also combine `two_phase` with `melting_model = KatzMeltingModel(...)` and `melting_scales` for closed Eulerian partial melting without tracers.
