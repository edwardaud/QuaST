<p align="right"><a href="../en/howto-solvers-adjoints-benchmarks.md">English</a> · <a href="../zh/howto-solvers-adjoints-benchmarks.md">中文</a></p>

# Solvers, adjoints, diagnostics, and benchmarks how-to

- **Type:** How-to
- **Audience:** Users accelerating strongly nonlinear runs with matrix-free Newton–Krylov + GMG, computing discrete adjoint sensitivities for data assimilation, extracting geophysical observables, or running ASPECT and external literature comparisons.
- **Prerequisites:** Familiarity with [Essential workflows how-to](howto-essentials.md); commands run from the repository root with `julia --project=. --threads=4`.
- **Outcome:** Runnable recipes with expected outputs for Newton–MG, steady/transient adjoints, geophysical observables (dynamic topography, gravity/geoid, plateness, seismic `Vp`/`Vs`), and cross-code benchmark workflows.

---

## Accelerate nonlinear Stokes–energy steps with matrix-free Newton–MG

Switch from Picard to damped matrix-free Newton–Krylov preconditioned by multi-threaded geometric multigrid (`pic_mode = :newton`, `linear = :mg`), and inspect per-step iteration counts via `pic_diag = true`:

```julia
using QuaST, Printf

qt = Quadtree(3; Lx=1.0, cells_x=2, cells_y=2)
for _ in 1:2, lf in collect(qt.leaves); refine!(qt, lf); end
balance!(qt)
sq = make_semquad(qt, 2)

pr = Params(Ra=1.0e4, eta_law=:expT, deta_T=100.0, bc=:free)
th0 = [0.05 * cospi(x) * sinpi(y) for (x, y) in sq.coords]

res = run_semquad_simulation(qt, pr, th0; p=2, tstop=Inf, maxsteps=4,
                             dt0=1.0e-3, dtmax=1.0e-3,
                             pic_mode=:newton, pic_tol=1.0e-8,
                             linear=:mg, mg_threads=4, pic_diag=true)
iters = [d.iters for d in current_context().pic_diag[]]
@printf("steps=%d newton_iters=%s Nu_top=%.6f Vrms=%.6f\n",
        res.steps, string(iters), res.history[end][3], res.history[end][5])
```

**Expected output:**

```text
steps=4 newton_iters=[1, 1, 5, 5] Nu_top=4.887661 Vrms=327.185267
```

**Tuning knobs:**
- `newton_maxit` (default `15`), `newton_krylov` (`80`), `newton_ls` (`8`), and `newton_geo_safety` (`0.0` — raise slightly if highly non-Newtonian dislocation/yielding tangents stall line search).
- `pic_mode = :newton` works across `PolarAnnulus`, `AxisymmetricShell`, per-wall `:open`/`:rigid` BCs, TALA/ALA compressibility, `SemDGP`, and ALE free surfaces (Newton–FSSA).
- See [Numerical design and solver trade-offs](explanation-architecture-solvers.md#linear-and-nonlinear-solver-trade-offs) for when Newton–MG beats Picard or `:direct`.

### Use the overlapping Vanka patch smoother on `1e6` viscosity jumps

When sharp `10^6` viscosity inclusions or strongly distorted ALE meshes cause diagonal Jacobi smoothing to stall, pass `mg_smoother = :vanka` to `run_semquad_simulation`, `solve_semquad_stokes_var`, or `QuaST.make_semquad_mg` (on mapped curved geometries, `mg_smoother = :auto` already selects `:vanka` automatically for `p >= 4` or contrast `>= 1e3`):

```julia
using QuaST, Printf

qt = Quadtree(2; Lx=1.0, cells_x=4, cells_y=4)
for lf in collect(qt.leaves); refine!(qt, lf); end
balance!(qt)
ss = make_semstokes(qt, 2)
N = ss.su.N

eta_sink(x, y) = (hypot(x - 0.5, y - 0.5) < 0.2) ? 1.0e6 : 1.0
fz_sink(x, y)  = (hypot(x - 0.5, y - 0.5) < 0.2) ? -10.0 : 0.0
z0(x, y) = 0.0

u, pv = solve_semquad_stokes_var(ss, qt, eta_sink, z0, fz_sink, z0, z0;
                                 bc=:free, linear=:mg, mg_smoother=:vanka,
                                 mg_tol=1.0e-9, mg_threads=4)
@printf("vanka_iters=%d vanka_res=%.2e max_u=%.6e\n",
        LAST_SEMSTOKES_SCHUR_ITERS[], LAST_SEMSTOKES_RESIDUAL[],
        maximum(hypot.(u[1:N], u[N+1:2N])))
```

**Expected output:**

```text
vanka_iters=57 vanka_res=1.25e-10 max_u=3.608436e-02
```

For standalone coupled `(u_K, p_K)` element-patch saddle smoothing on `SemQuad` or `SemDGP` spaces, construct a smoother with `make_semquad_vanka` and apply sweeps with `semquad_vanka_smooth!`.

---

## Compute discrete adjoint variables and sensitivity gradients

Solve a converged forward step with `pic_mode = :newton`, call `solve_semquad_adjoint_steady` with the partial derivatives of your objective $\Phi(\mathbf u, p, \theta)$, and evaluate exact discrete parameter gradients (`:Ra`, `:H`, `:Twall_bot`, or nodal `:eta_field`) via `semquad_sensitivity_gradient`:

```julia
using QuaST, Printf

qt = Quadtree(2; Lx=1.0, cells_x=4, cells_y=4)
ss = make_semstokes(qt, 2)
sq = ss.su
pr = Params(Ra=1.0e3, H=0.0, eta_law=:expT, deta_T=10.0, bc=:free)
th0 = [0.05 * cospi(x) * sinpi(y) for (x, y) in sq.coords]

fwd = run_semquad_simulation(qt, pr, th0; p=2, tstop=Inf, maxsteps=1,
                             dt0=1.0e-3, dtmax=1.0e-3, pic_mode=:newton,
                             pic_tol=1.0e-12, linear=:direct)

N = sq.N
make_eta(th, ufull, pfull=nothing) = begin
    eta_f = (x, y) -> eta_at(Tbar(y, pr.H) + semquad_eval(sq, th, x, y), y, pr)[1]
    dT_f  = (x, y) -> deta_dT_at(Tbar(y, pr.H) + semquad_eval(sq, th, x, y), y, pr)
    (eta_f, dT_f, nothing)
end

# Objective: Phi = sum(theta.^2) -> dPhi/dtheta = 2 * theta
dPhi_du = zeros(2 * N)
dPhi_dp = zeros(ss.sp.N)
dPhi_dtheta = 2.0 .* fwd.theta

adj = solve_semquad_adjoint_steady(ss, qt, pr, fwd.theta, fwd.ux, fwd.uz,
                                   fwd.pv, make_eta, dPhi_du, dPhi_dp,
                                   dPhi_dtheta; dt=1.0e-3, theta_n=th0,
                                   theta_nm1=th0, firststep=true)

st_nt = (theta=fwd.theta, ux=fwd.ux, uz=fwd.uz, pv=fwd.pv,
         dt=1.0e-3, dt_prev=1.0e-3, firststep=true, theta_n=th0, theta_nm1=th0)
g_Ra = semquad_sensitivity_gradient(ss, qt, pr, st_nt, adj, make_eta, :Ra)
@printf("adj_rel=%.2e dPhi_dRa=%.6e\n", adj.rel, g_Ra)
```

**Expected output:**

```text
adj_rel=3.19e-12 dPhi_dRa=7.893940e-06
```

**Extending to transient multi-step inversion:**
- Pass a trajectory vector of forward states to `solve_semquad_adjoint_transient` for full-storage reverse-mode adjoints, or use Griewank & Walther (2000) Revolve binomial checkpointing (`solve_semquad_adjoint_revolve`) paired with Sobolev-preconditioned L-BFGS (`invert_semquad_initial_condition`, `invert_semquad_parameters`) for memory-bounded transient inversion:

```julia
using QuaST, Printf

qt = Quadtree(2; Lx=1.0, cells_x=4, cells_y=4)
ss = make_semstokes(qt, 2)
sq = ss.su
pr = Params(Ra=5.0e2, H=0.0, eta_law=:expT, deta_T=5.0, bc=:free)
dts = fill(2.0e-3, 4)

make_eta(th, ufull, pfull=nothing) = begin
    ef = (x, y) -> eta_at(Tbar(y, pr.H) + semquad_eval(sq, th, x, y), y, pr)[1]
    dT = (x, y) -> deta_dT_at(Tbar(y, pr.H) + semquad_eval(sq, th, x, y), y, pr)
    (ef, dT, nothing)
end

th_true = [0.05 * cospi(x) * sinpi(y) for (x, y) in sq.coords]
fwd = solve_semquad_adjoint_revolve(
    ss, qt, pr, th_true, dts, make_eta,
    (n, st) -> (zeros(2 * sq.N), zeros(ss.sp.N),
                n == 4 ? 2.0 .* st.theta : zeros(sq.N));
    snaps=2, sens_params=[:Ra])
th_obs = fwd.final_state.theta

inv = invert_semquad_initial_condition(ss, qt, pr, th_obs, dts, make_eta;
                                       theta_init=0.5 .* th_true,
                                       reg_h1=1.0e-5, snaps=2, maxiter=5)
@printf("revolve_slots=%d recomp=%d dPhi_dRa=%.6e inv_iters=%d misfit=%.3e\n",
        fwd.schedule_stats.max_slots_used, fwd.schedule_stats.recomputations,
        fwd.sens[:Ra], inv.iters, inv.misfit)
```

**Expected output:**

```text
revolve_slots=2 recomp=3 dPhi_dRa=4.635515e-05 inv_iters=4 misfit=2.529e-11
```

To invert scalar controls (`:Ra`, `:H`, `:Twall_bot`) instead of an initial field, supply `target_fn(n, st)` (returning `(phi_n, dPhi_du, dPhi_dp, dPhi_dtheta)`) and keyword `make_eta_for_pr` (required when inverting `:H` with temperature-dependent viscosity):

```julia
pr_guess = Params(Ra=4.0e2, H=0.0, eta_law=:expT, deta_T=5.0, bc=:free)
target_fn(n, st) = n == length(dts) ?
    (0.5 * sum(abs2, st.theta .- th_obs), zeros(2 * sq.N), zeros(ss.sp.N), st.theta .- th_obs) :
    (0.0, zeros(2 * sq.N), zeros(ss.sp.N), zeros(sq.N))
inv_p = invert_semquad_parameters(ss, qt, pr_guess, th_true, dts, make_eta,
                                  target_fn, [:Ra];
                                  make_eta_for_pr=pr_loc -> make_eta,
                                  snaps=2, maxiter=6, gtol=1.0e-10)
```

Pass `linear = :mg` (or `linear = :auto`) to `solve_semquad_adjoint_steady`, `solve_semquad_adjoint_transient`, `solve_semquad_adjoint_revolve`, `invert_semquad_initial_condition`, or `invert_semquad_parameters` to run large-scale adjoints and inversions completely matrix-free in the velocity block (zero sparse `K` assembly, supporting `:vanka` and inner `:gmres` on nonsymmetric `K + Kgeo'` and row-2 `Kp'`). Adjoints also support `advection = :skew | :conservative`, `H_half_life`, time-dependent `(x, y, t)` closures (`t_eval` / `t0`), `latent_scheme = :implicit`, entropy viscosity (`ev > 0`), 4-block strain weakening (`weak_active(pr)`), Maxwell `:split` and VEP `:return_mapping` (with irreversible dissipation and `SemDGP`), frozen-field composition/grain size (with explicit `deta_T_fun`), and custom buoyancy via `make_buoy_for_pr`. Moving-mesh ALE and `weak_ev > 0` remain explicitly refused by `_validate_adjoint_physics`; see [Configuration reference](reference-config.md#validation-refusals).

---

## Compute dynamic topography, gravity/geoid, plateness, and seismic `Vp`/`Vs`

Post-process any simulation state into physical geophysical observables using `MantleScales` and a `ThermoTable`:

```julia
using QuaST, Printf

sc = MantleScales(D=2.89e6, dT=2500.0, rho0=3300.0, alpha=3.0e-5,
                  cp=1250.0, kappa=1.0e-6, eta0=1.0e21, g=9.81, T_surf=300.0)
qt = Quadtree(2; Lx=1.0, cells_x=2, cells_y=2)
for _ in 1:2, lf in collect(qt.leaves); refine!(qt, lf); end
balance!(qt)
pr = Params(Ra=1.0e4, H=0.0, eta_law=:expT, deta_T=10.0, bc=:free)
ss = make_semstokes(qt, 2)
th0 = [0.05 * cospi(x) * sinpi(y) for (x, y) in ss.su.coords]

res = run_semquad_simulation(qt, pr, th0; p=2, tstop=Inf, maxsteps=5,
                             dt0=1.0e-4, dtmax=1.0e-4, linear=:direct)

eta_f = (x, y) -> eta_at(Tbar(y, pr.H) + semquad_eval(res.ss.su, res.theta, x, y), y, pr)[1]

# 1. Zhong (1993) CBF dynamic topography [m]
topo = semquad_dynamic_topography(res.ss, res.qt, pr, res.theta,
                                  res.ux, res.uz, res.pv, eta_f;
                                  wall=:top, scale=sc)

# 2. Spectral 2-D gravity & geoid anomaly [m]
drho = [-sc.rho0 * sc.alpha * sc.dT * res.theta[i] for i in 1:res.ss.su.N]
gg = semquad_gravity_geoid(res.ss.su, res.qt, drho;
                           modes=1:4, h_top=topo, drho_top=sc.rho0, D=sc.D)

# 3. Tackley (2000) surface plate kinematics
pl = semquad_plate_diagnostics(res.ss.su, res.qt, res.ux, res.uz; wall=:top)

# 4. Seismic wavespeeds and lateral anomalies (% dVp, % dVs)
tbl = thermo_table_from_functions(
    range(250.0, 4500.0, length=25), range(0.0, 1.4e11, length=25);
    rho_fun=(T, P) -> 3300.0, alpha_fun=(T, P) -> 3.0e-5, cp_fun=(T, P) -> 1250.0,
    vp_fun=(T, P) -> 8000.0 - 0.5 * (T - 1600.0),
    vs_fun=(T, P) -> 4500.0 - 0.35 * (T - 1600.0), name="demo")
seis = semquad_seismic_velocities(res.ss.su, pr, res.theta, tbl, sc;
                                  pv=res.pv, sp=res.ss.sp)

geoid_rms = sqrt(sum(abs2, gg.geoid) / length(gg.geoid))
@printf("topo_rms_m=%.2f geoid_rms_m=%.4f plateness80=%.4f dvs_max_pct=%.3f\n",
        topo.h_rms, geoid_rms, pl.plateness_80, maximum(abs, seis.dvs_pct))
```

**Expected output:**

```text
topo_rms_m=0.68 geoid_rms_m=224.6718 plateness80=0.2610 dvs_max_pct=1.926
```

- On `PolarAnnulus` or `FreeSurfaceAnnulus`, `semquad_gravity_geoid` automatically switches to cylindrical harmonic modes (`basis = :cylindrical`).
- Multi-lithology seismic anomalies accept a `MaterialModel` directly: `semquad_seismic_velocities(sq, pr, theta, material_model, comp_fields; pv=..., sp=...)`.

---

## Run external literature benchmarks and ASPECT same-state checks

### External literature suites (`King 2010`, `Davies 2.3`, `van Keken 1997`)

Run any single benchmark family or all three from the CLI:

```bash
julia --project=. --threads=4 examples/benchmark_external.jl king
julia --project=. --threads=4 examples/benchmark_external.jl davies
julia --project=. --threads=4 examples/benchmark_external.jl vankeken
```

**Expected checks:** `king` prints `ala Di=0.25 ... Nu_cbf=(4.41488,4.41422) ... Vrms=39.9572`; `davies` prints `16x192 ... Nu_cbf=(5.11494,5.10788) Vrms=79.3139`; `vankeken` prints `case1a L=5 ... t_peak=218.75 Vrms_peak=0.003122`. Full tables live in [Shipped examples reference](examples.md#external-published-benchmarks-examplesbenchmark_externaljl) and [Validation evidence and scope](validation.md#external-literature-benchmarks-king-2010-davies-23-van-keken-1997).

### Modern community geodynamics suite (`Hager 1981`, `Crameri 2012`, `Schmeling 2008`, `Spiegelman 2016`, `van Keken 2008`)

Run any single modern benchmark or all five (~230 s on 4 threads):

```bash
julia --project=. --threads=4 examples/benchmark_modern.jl hager
julia --project=. --threads=4 examples/benchmark_modern.jl crameri
julia --project=. --threads=4 examples/benchmark_modern.jl all
```

**Expected checks:** `hager` reproduces the 30× layered geoid sign reversal (`G(m=1) = +0.12586`, `max_err_G = 1.13e-4`); `crameri` peaks at `h_peak = 615.3 m` (`dt = 0.5 Myr`); `vankeken` Case 2a gives `||T_wedge|| = 1003.23 C`. Full tables live in [Shipped examples reference](examples.md#modern-community-geodynamics-benchmarks-examplesbenchmark_modernjl) and [Validation evidence and scope](validation.md#modern-community-geodynamics-benchmarks-hager-1981-crameri-2012-schmeling-2008-spiegelman-2016-van-keken-2008).

### Verify rheology mapping and import an ASPECT state

For exact same-state wall-flux and operator comparisons against ASPECT 2.5.0-pre:

```bash
# 1. Verify dimensional composite-rheology mapping (runs in ~3 s):
julia --project=. examples/validate_aspect_mapping.jl

# 2. Import an extracted ASPECT Q2 HDF5 state into a QuaST HDF5 checkpoint:
julia --project=. examples/import_aspect_state.jl --state <asp_state.h5> --template <template_ckpt.h5> --out <out_ckpt.h5>
julia --project=. examples/import_annulus_aspect_state.jl --state <asp_ann_state.h5> --template <template_ckpt.h5> --out <out_ckpt.h5>
```

**Expected output for step 1:**

```text
180 points: worst relative difference = 3.523e-06 at (T=0.10, edot=1.0e-04, z=0.00)
```

For step 2, pass the imported checkpoint to `run_semquad_simulation(...; restart_from=<out_ckpt.h5>)`; on the realistic ASPECT box state (`t_nd = 9.586e-4`), `Nu_top` matches to `0.000%` and `Nu_bot` to `+0.003%`. Check the header comments inside each import script for the HDF5 datasets written by `aspect_runs/realistic/extract_aspect_state.py` and `aspect_runs/davies_et_al/extract_annulus_state.py`.
