<p align="right"><a href="../en/howto-essentials.md">English</a> · <a href="../zh/howto-essentials.md">中文</a></p>

# Essential workflows how-to

- **Type:** How-to
- **Audience:** Users who completed the [Quickstart tutorial](quickstart.md) and need core day-to-day recipes covering annuli, custom boundary conditions, adaptive meshes, checkpoints, TOML cards, concurrent sweeps, ParaView export, and failure recovery.
- **Prerequisites:** QuaST instantiated via `Pkg.instantiate()`; commands run from the repository root with `julia --project=. --threads=4`.
- **Outcome:** Standalone runnable Julia recipes with expected outputs for core workflows shared across most QuaST simulations.

---

## Run convection on a closed 2-D polar annulus

Build a quadtree whose aspect ratio matches `cells_x / cells_y` (`Lx = cells_x / cells_y`) and pass `seam = :periodic` to both `Quadtree` and `PolarAnnulus`:

```julia
using QuaST, Printf

qt = Quadtree(2; Lx=2.0 / 24.0, cells_x=2, cells_y=24, seam=:periodic)
for _ in 1:2, lf in collect(qt.leaves); refine!(qt, lf); end
balance!(qt)

g = PolarAnnulus(1.22, 2.22, 2.0 * pi; seam=:periodic)
pr = Params(Ra=1.0e4, H=0.0, eta_law=:expT, deta_T=1.0, bc=:free)
ss = make_semstokes(qt, 2; geom=g)

res = run_semquad_simulation(qt, pr, zeros(ss.su.N); geom=g,
                             annulus_ic=:firedrake, p=2,
                             tstop=Inf, maxsteps=5, dt0=1.0e-4, dtmax=1.0e-4,
                             cfl=0.0, linear=:auto)
r = res.history[end]
@printf("steps=%d leaves=%d Nu_T=%.6f Nu_B=%.6f Vrms=%.6f\n",
        res.steps, length(res.qt.leaves), r[3], r[4], r[5])
```

**Expected output:**

```text
steps=5 leaves=768 Nu_T=1.322297 Nu_B=0.739827 Vrms=4.244236
```

**Adjusting this recipe:**
- For an annular sector (wedge) instead of a closed ring, set `Phi = pi / 2` with `seam = :wall` on `PolarAnnulus` and `seam = :none` (default) on `Quadtree`.
- For a horizontally periodic Cartesian channel (`x` wraps, top and bottom stay physical walls), construct `Quadtree(2; Lx=1.0, cells_x=4, cells_y=4, seam=:periodic_x)` paired with `CartesianBox(1.0; seam=:periodic_x)`.
- `R1 - R0` must equal `1.0` (the nondimensional length unit).
- If internal heating causes the conductive radial base flux to reverse sign at `R0`, pass `nu_undefined = :nan` (see [Configuration reference](reference-config.md#validation-refusals)).

---

## Configure per-wall open/rigid velocity and Robin/flux thermal BCs

Walls follow `(xminus, xplus, yminus, yplus)`. Velocity and traction closures may take `(x, y)` or time-dependent `(x, y, t)`. Opening at least one wall removes the nodal pressure pin (`LAST_SEMSTOKES_PRESSURE_GAUGE[] == :none`) and fixes pressure through `wall_tn`:

```julia
using QuaST, Printf

qt = Quadtree(2; Lx=2.0, cells_x=4, cells_y=2)
for _ in 1:2, lf in collect(qt.leaves); refine!(qt, lf); end
balance!(qt)

pr = Params(Ra=1.0e4, eta_law=:expT, deta_T=10.0, bc=:rigid,
            wall_bc=(:rigid, :open, :rigid, :free),
            wall_un=((x, y, t) -> 1.0 + 0.1 * sin(t), nothing, nothing, nothing),
            wall_tn=(nothing, (x, y) -> 0.0, nothing, nothing),
            top_thermal=:robin, robin_alpha_top=2.0, Twall_top=0.0,
            bot_thermal=:flux, qwall_bot=-1.0)
ss = make_semstokes(qt, 2)

res = run_semquad_simulation(qt, pr, zeros(ss.su.N); p=2,
                             tstop=Inf, maxsteps=5, dt0=1.0e-4, dtmax=1.0e-4,
                             linear=:direct)
@printf("steps=%d meanT=%.6f Vrms=%.6f gauge=%s\n",
        res.steps, res.history[end][6], res.history[end][5],
        LAST_SEMSTOKES_PRESSURE_GAUGE[])
```

**Expected output:**

```text
steps=5 meanT=0.500505 Vrms=1.030603 gauge=none
```

**Key checks:**
- Use `:rigid` (not `:free`) on any shear-carrying inflow wall, and pass `wall_tn = -p0` on `xplus`/`yplus` (`+p0` on `xminus`/`yminus`) to impose dynamic pressure `p0`.
- All boundary sign conventions and refusal rules are listed in [Configuration reference](reference-config.md#boundary-conditions-on-params).

---

## Enable composite AMR and resume from an HDF5 checkpoint

Combine normalized multi-field indicators (`theta`, `velocity`, `composition`, `plastic`, `phase`, `free_surface`) with `amr_indicator = :composite`, save a v2 HDF5 checkpoint, and resume from disk:

```julia
using QuaST, Printf

qt = Quadtree(4; Lx=1.0, cells_x=2, cells_y=2)
for _ in 1:2, lf in collect(qt.leaves); refine!(qt, lf); end
balance!(qt)

pr = Params(Ra=1.0e5, eta_law=:expT, deta_T=100.0, bc=:free)
ss = make_semstokes(qt, 2)
th0 = [0.05 * cospi(x) * sinpi(y) for (x, y) in ss.su.coords]
ckpt = "/tmp/quast_ess_ckpt.h5"

r1 = run_semquad_simulation(qt, pr, th0; p=2, tstop=Inf, maxsteps=4,
                            dt0=5.0e-5, dtmax=5.0e-5, amr_every=2,
                            amr_indicator=:composite,
                            amr_weights=(theta=1.0, velocity=0.5, plastic=0.25),
                            refine_frac=0.2, coarsen_frac=0.05,
                            max_level=4, max_leaves=256,
                            checkpoint_path=ckpt, linear=:direct)

r2 = run_semquad_simulation(qt, pr, th0; p=2, tstop=Inf, maxsteps=8,
                            dt0=5.0e-5, dtmax=5.0e-5, amr_every=2,
                            amr_indicator=:composite,
                            amr_weights=(theta=1.0, velocity=0.5, plastic=0.25),
                            refine_frac=0.2, coarsen_frac=0.05,
                            max_level=4, max_leaves=256,
                            restart_from=ckpt, linear=:direct)
@printf("leg1_step=%d leg1_leaves=%d leg2_step=%d leg2_leaves=%d Nu_top=%.6f\n",
        r1.steps, length(r1.qt.leaves), r2.steps, length(r2.qt.leaves),
        r2.history[end][3])
```

**Expected output:**

```text
leg1_step=4 leg1_leaves=73 leg2_step=8 leg2_leaves=94 Nu_top=4.296022
```

**Continuation tips:**
- `maxsteps` is an **absolute** step number (`r2` runs steps 5–8 to reach `maxsteps = 8`).
- To hold the mesh fixed after spin-up on the realistic CLI card, run `examples/case_realistic_2d.jl freeze <spinup.h5>` with a fresh `CASE_OUT` (see [Shipped examples reference](examples.md#production-box-card-examplescase_realistic_2djl)).
- To intentionally change a physics parameter (e.g., turning on `shear_modulus > 0`) on restart, pass `restart_physics = :allow`. Numerics, geometry, and AMR mismatches are always refused.
- If a high-resolution run stalls at `max_leaves`, enable `amr_cap_aware = true` to allow lower-level refinements while staying strictly below the cap.

---

## Save/load TOML cards and run concurrent parameter sweeps

Persist a declarative TOML parameter card (`schema_version = 1`), reconstruct its mesh with `make_card_mesh`, and execute an independent Rayleigh-number sweep in parallel using one `SolverContext()` per task:

```julia
using QuaST, Printf

pr = Params(Ra=1.0e4, eta_law=:expT, deta_T=10.0, bc=:free)
card_path = "/tmp/quast_card.toml"
save_toml_card(card_path, pr;
               geom=CartesianBox(1.0),
               meta=(name="demo_box", description="Unit box sweep"),
               mesh=(p=2, maxlevel=2, cells_x=2, cells_y=2, uniform_level=2),
               driver=(maxsteps=5, dt0=1.0e-4, linear=:direct))

card = load_toml_card(card_path)
qt_c, sq_c = make_card_mesh(card)

Ras = (1.0e4, 2.0e4, 5.0e4)
tasks = map(Ras) do Ra_val
    Threads.@spawn begin
        ctx = SolverContext()
        qt_i = Quadtree(2; Lx=1.0, cells_x=2, cells_y=2)
        for _ in 1:2, lf in collect(qt_i.leaves); refine!(qt_i, lf); end
        balance!(qt_i)
        sq_i = make_semquad(qt_i, 2)
        th0_i = [0.02 * cospi(x) * sinpi(y) for (x, y) in sq_i.coords]
        pr_i = Params(Ra=Ra_val, eta_law=:expT, deta_T=10.0, bc=:free)
        res = run_semquad_simulation(qt_i, pr_i, th0_i; p=2,
                                     tstop=Inf, maxsteps=5, dt0=1.0e-4,
                                     dtmax=1.0e-4, linear=:direct,
                                     context=ctx)
        (Ra=Ra_val, Vrms=res.history[end][5])
    end
end
out = fetch.(tasks)
@printf("toml_leaves=%d sweep=%s\n", length(qt_c.leaves),
        join([@sprintf("Ra=%.0e:Vrms=%.4f", o.Ra, o.Vrms) for o in out], " | "))
```

**Expected output:**

```text
toml_leaves=64 sweep=Ra=1e+04:Vrms=12.9323 | Ra=2e+04:Vrms=32.9805 | Ra=5e+04:Vrms=153.1654
```

Always pass a distinct `SolverContext()` to every concurrent task so multigrid level caches, metric caches, and solver counters remain strictly thread-isolated.

---

## Run a TOML card with math expressions, depth profiles, and the CLI

TOML cards accept safe compiled math expressions in `[physics]` and `[initial_condition]` (no `Meta.parse` or `eval`), plus declarative `[postprocess]` output schedules executed in one call by `run_toml_card`:

```julia
using QuaST, Printf

toml_str = """
[meta]
name = "expr_post_demo"
schema_version = 1

[geometry]
type = "CartesianBox"
Lx = 1.0
seam = "periodic_x"

[mesh]
p = 2
maxlevel = 2
cells_x = 4
cells_y = 4
seam = "periodic_x"

[physics]
Ra = 1.0e4
eta_multiplier = "1.0 + 0.25 * sin(pi * y)"
bc = "free"

[rheology]
eta_law = "expT"
deta_T = 10.0

[initial_condition]
theta_expr = "0.05 * cos(2 * pi * x) * sin(pi * y)"

[driver]
maxsteps = 4
tstop = inf
dt0 = 1.0e-4
dtmax = 1.0e-4
linear = "direct"

[postprocess]
output_dir = "/tmp/quast_toml_pp"
vtu_every = 2
pvd = true
csv_history = true
depth_profile_every = 2
depth_profile_nz = 8
"""

card = parse_toml_card(toml_str)
res = run_toml_card(card; verbose=false).result
prof = semquad_depth_profile(res.ss.su, res.qt,
                             (theta=res.theta, speed=(res.ux, res.uz)); nz=8)
@printf("steps=%d Nu_top=%.6f Vrms=%.6f mid_theta=%.6f pvd=%s\n",
        res.steps, res.history[end][3], res.history[end][5],
        prof.stats["theta"].mean[4], string(isfile("/tmp/quast_toml_pp/solution.pvd")))
```

**Expected output:**

```text
steps=4 Nu_top=1.002705 Vrms=13.475688 mid_theta=0.000085 pvd=true
```

**Running directly from the shell (`scripts/quast.jl`):**

```bash
julia --project=. scripts/quast.jl validate card.toml
julia --project=. --threads=4 scripts/quast.jl run card.toml --out out_julia/run1
julia --project=. scripts/quast.jl inspect out_julia/run1/ckpt.h5
julia --project=. scripts/quast.jl export out_julia/run1/ckpt.h5 out_julia/run1/final.vtu
```

All allowed expression functions and `[postprocess]` keys live in [Configuration reference](reference-config.md#toml-card-schema-toml_card_schema_version--1).

---

## Export time series to ParaView (VTU, PVD, VTP, HDF5+XDMF)

Use `export_vtu` for single snapshots, `export_pvd` for transient `.vtu` collections, `export_vtp_tracers` for tracer point clouds, and `export_xdmf` for paired binary HDF5 + XDMF v2.0 archives:

```julia
using QuaST, Printf

qt = Quadtree(2; Lx=1.0, cells_x=2, cells_y=2)
for _ in 1:2, lf in collect(qt.leaves); refine!(qt, lf); end
balance!(qt)
sq = make_semquad(qt, 2)
pr = Params(Ra=1.0e4, H=0.0, eta_law=:expT, deta_T=1.0, bc=:free)
th0 = [0.02 * cospi(x) * sinpi(y) for (x, y) in sq.coords]
swarm = init_tracers(sq, (x, y) -> y < 0.3 ? 1.0 : 0.0; per_leaf=9, seed=3)

res = run_semquad_simulation(qt, pr, th0; p=2, tstop=Inf, maxsteps=2,
                             dt0=1.0e-4, dtmax=1.0e-4, linear=:direct,
                             tracers=swarm)

out = "/tmp/quast_paraview_demo"
mkpath(out)
vtu = export_vtu("$out/step_0002.vtu", res.ss.su;
                 fields=Dict("theta" => res.theta),
                 vectors=Dict("velocity" => (res.ux, res.uz)),
                 p_field=res.pv, sp=res.ss.sp)
pvd = export_pvd("$out/series.pvd", [(res.t, "step_0002.vtu")])
vtp = export_vtp_tracers("$out/tracers_0002.vtp", res.tracers)
xdmf = export_xdmf("$out/step_0002.h5", "$out/step_0002.xdmf", res.ss.su;
                   fields=Dict("theta" => res.theta),
                   vectors=Dict("velocity" => (res.ux, res.uz)),
                   p_field=res.pv, sp=res.ss.sp, t=res.t)

@printf("vtu=%dB pvd=%dB vtp=%dB h5=%dB xdmf=%dB\n",
        filesize(vtu), filesize(pvd), filesize(vtp),
        filesize(xdmf.h5), filesize(xdmf.xdmf))
```

**Expected output:**

```text
vtu=29601B pvd=221B vtp=34641B h5=26176B xdmf=1406B
```

Open `series.pvd`, `tracers_0002.vtp`, or `step_0002.xdmf` directly in ParaView. For multi-step XDMF time series across adaptive meshes, pass the saved `.h5` paths to `export_xdmf_series`.

---

## Recover from common runtime failures

| Symptom | Cause | Immediate action |
|---|---|---|
| `ArgumentError: Lx=... is inconsistent with cells_x/cells_y` | Base grid cells on `Quadtree` are non-square. | Set `Lx = cells_x / cells_y` when constructing `Quadtree`. |
| `ArgumentError` on `restart_from` | Parameter, AMR, geometry, or `physics_revision` mismatch with checkpoint. | Match the checkpoint's numerics/AMR/geometry; pass `restart_physics = :allow` only for intentional physics changes; never run `resume` on a `freeze` checkpoint. |
| `STOKES-FAIL` or slow Picard convergence | High viscosity contrast or sharp yield zone stalling Picard. | Switch to `pic_mode = :newton`, or reduce `pic_relax` (e.g., `0.5`) with `pic_adapt = true`; tighten `dtmax`. |
| Process killed (OOM) at large leaf count | Peak RAM scales ~63–69 kB/leaf; `:direct` adds sparse factor memory. | Switch to `linear = :mg` (or `:auto`), lower `max_leaves`, or reduce `mg_threads` if memory is tight. |
| `ArgumentError: Nu is undefined` | Internal heating reverses conductive base flux on an annulus wall. | Pass `nu_undefined = :nan` and diagnose `V_rms`, mean `T`, and `T_max` instead. |
| `corotation_guard` warning / abort | Rotational step angle $|\omega|\,\Delta t$ exceeded linear co-rotation validity. | Set `maxwell_corotation = :exact` or lower `cfl` / `dtmax`. |
