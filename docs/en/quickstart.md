<p align="right"><a href="../en/quickstart.md">English</a> · <a href="../zh/quickstart.md">中文</a></p>

# Quickstart tutorial: your first mantle convection run

- **Type:** Tutorial
- **Audience:** First-time QuaST users who want to install the package, run a verified simulation, and inspect both diagnostic numbers and a ParaView output file.
- **Prerequisites:** Julia 1.10 or later (1.12 recommended), Git, and a POSIX shell (Linux, macOS, or WSL on Windows).
- **Outcome:** You will install QuaST, run the shipped realistic smoke test, execute a short standalone Julia convection script, verify symmetry to six digits, and generate a ParaView-ready `.vtu` file.

---

## Step 1: Clone and instantiate the environment

Clone the repository and install the single external dependency (`HDF5.jl`) pinned in `Manifest.toml`:

```bash
git clone git@github.com:edwardaud/QuaST.git
cd QuaST
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

This step downloads and precompiles `HDF5.jl` once. Subsequent commands reuse the local environment.

---

## Step 2: Run the shipped realistic smoke test

Run ten adaptive time steps of the shipped 2.5×1 composite-rheology mantle card into a scratch directory:

```bash
CASE_OUT=/tmp/quast_smoke julia --project=. --threads=8 examples/case_realistic_2d.jl smoke
```

Always set `CASE_OUT` to a fresh directory so outputs do not accumulate inside the repository's default `out_julia/` folder. The first run in a new Julia session takes roughly two minutes (mostly one-time JIT compilation); a warm run takes under one minute.

### Expected output

The terminal closes with two summary lines:

```text
[case] DONE mode=smoke steps=10
[case] final: Nu_top=5.999881 Nu_bot=-4.029590 Vrms=6.808435e+03 meanT=1.333328 closure=-8.794e-04 leaves=2644 N=11233
```

Check three numbers:

- `leaves=2644` confirms balanced AMR adapted the mesh at steps 5 and 10.
- `Nu_top=5.999881` matches the analytical conductive top flux (`6.0`) to `2e-5` relative during early spin-up.
- `closure=-8.794e-04` confirms the step-level energy balance closes tightly.

Inspect the generated files:

```bash
ls /tmp/quast_smoke
ls /tmp/quast_smoke/frames
```

You should see `history.csv` (one scalar row per step) and `frames/` (binary temperature/viscosity/speed snapshots, mesh leaf tables, and `frame_meta.csv`).

---

## Step 3: Write and run your own Julia script

Next, run QuaST programmatically from Julia and export the result for ParaView. Save the following script as `first_run.jl` in the repository root:

```julia
using QuaST, Printf

# 1. Build a 1 x 1 quadtree refined uniformly three times (256 leaves).
qt = Quadtree(3; Lx=1.0, cells_x=2, cells_y=2)
for _ in 1:3, lf in collect(qt.leaves)
    refine!(qt, lf)
end
balance!(qt)

# 2. Define an isoviscous Boussinesq box (Ra = 1e4, free-slip walls).
pr = Params(Ra=1.0e4, H=0.0, eta_law=:expT, deta_T=1.0,
            Twall_top=0.0, Twall_bot=1.0, bc=:free)

# 3. Seed a small cosine thermal perturbation that vanishes on top/bottom walls.
ss = make_semstokes(qt, 2)
theta0 = [0.01 * cospi(x) * sinpi(y) for (x, y) in ss.su.coords]

# 4. Advance 20 fixed steps of dt = 1e-4.
res = run_semquad_simulation(qt, pr, theta0; p=2, tstop=Inf, maxsteps=20,
                             dt0=1.0e-4, dtmax=1.0e-4, cfl=0.0,
                             linear=:direct)

# 5. Export temperature, velocity, and pressure to a ParaView VTU file.
mkpath("/tmp/quast_first")
vtu_path = export_vtu("/tmp/quast_first/box_step20.vtu", res.ss.su;
                      fields=Dict("theta" => res.theta),
                      vectors=Dict("velocity" => (res.ux, res.uz)),
                      p_field=res.pv, sp=res.ss.sp)

r = res.history[end]
@printf("steps=%d t=%.6e leaves=%d N=%d Nu_top=%.6f Nu_bot=%.6f Vrms=%.6f vtu=%s\n",
        res.steps, res.t, length(res.qt.leaves), res.ss.su.N,
        r[3], r[4], r[5], basename(vtu_path))
```

Execute the script:

```bash
julia --project=. --threads=4 first_run.jl
```

### Expected output

```text
steps=20 t=2.000000e-03 leaves=256 N=1089 Nu_top=1.000783 Nu_bot=1.000783 Vrms=2.762497 vtu=box_step20.vtu
```

What you just verified:

- `Nu_top` and `Nu_bot` both equal `1.000783`. Because the initial perturbation is symmetric across the mid-plane and viscosity is constant, top and bottom heat fluxes must agree to machine precision.
- `Vrms=2.762497` confirms buoyancy-driven convection has started growing from the conductive state.
- `/tmp/quast_first/box_step20.vtu` opens directly in ParaView with scalar `theta`, pressure `p`, and vector `velocity` fields.

---

## Where to go next

- **Daily production workflows** (annular rings, custom BCs, AMR, checkpoints, TOML cards, concurrent sweeps): [Essential workflows how-to](howto-essentials.md).
- **Specialized modeling guides:**
  - [Lithosphere, composition, and rheology how-to](howto-lithosphere-composition.md)
  - [Free surfaces, spherical shells, and planetary physics how-to](howto-freesurface-planetary.md)
  - [Solvers, adjoints, diagnostics, and benchmarks how-to](howto-solvers-adjoints-benchmarks.md)
- **Look up any parameter or output schema:** [Configuration, schemas, and outputs reference](reference-config.md).
