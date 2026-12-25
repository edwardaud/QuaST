# QuaST

<p align="center">
  <b>2-D spectral-element mantle convection solver in Julia</b><br>
  2:1-balanced quadtree AMR · matrix-free geometric multigrid &amp; Newton–Krylov · single-node multi-threaded
</p>

<p align="right"><a href="README.zh.md">中文</a></p>

QuaST solves incompressible Boussinesq and compressible anelastic (TALA/ALA) Stokes–energy equations for 2-D thermochemical mantle and lithosphere dynamics. It runs one spectral-element discretization (`Q_p / Q_{p-1}` Taylor–Hood or locally conservative discontinuous-pressure `Q_p / P_{-(p-1)}` on Gauss–Legendre–Lobatto nodes, BDF2 energy, and two-mesh conservative ALE transport) across Cartesian boxes (closed or horizontally periodic), 2-D polar annuli, 2-D axisymmetric spherical shells, and deforming ALE free surfaces with implicit FSSA stabilization, plus coupled Boussinesq/ALA transient two-phase Darcy–Stokes magma migration.

Nonlinear steps use Picard iteration, Walker–Ni QR Anderson acceleration (`solve_semquad_stokes_anderson`), or matrix-free Newton–Krylov preconditioned by geometric multigrid (with Jacobi, SGS, and overlapping velocity-patch Vanka smoothers, plus inner GMRES for nonsymmetric `K + Kgeo` tangents; standalone coupled `(u, p)` Vanka is available via `make_semquad_vanka`). `linear = :auto` chooses between sparse direct factorization and matrix-free MG from problem size and viscosity contrast. Discrete steady, transient, and Revolve-checkpointed adjoints with L-BFGS inversion also support both sparse direct and zero-sparse-`K` matrix-free MG solves. Workflows run either from Julia scripts or directly from declarative TOML cards with compiled math expressions via `scripts/quast.jl`.

![The same realistic case run by QuaST and by ASPECT](docs/assets/quast_vs_aspect_realistic.gif)

*Realistic 2.5×1 mantle box run by QuaST (top) and ASPECT (bottom) from the same initial state: temperature, horizontal-mean anomaly, logarithmic viscosity, and adaptive mesh level.*

![The realistic mantle card on the closed 2-D annulus](docs/assets/quast_vs_aspect_annulus_demo.gif)

*Same composite-rheology and phase-transition card on the closed 2-D annulus (`theta`/0.2 + cap-aware AMR). Full settings and per-frame provenance live in [quast_vs_aspect_annulus_demo.json](docs/assets/quast_vs_aspect_annulus_demo.json).*

---

## Install and first run

Requires Julia 1.10+ (1.12 used for recorded benchmarks) and one pinned dependency (`HDF5.jl`):

```bash
git clone git@github.com:edwardaud/QuaST.git && cd QuaST
julia --project=. -e 'using Pkg; Pkg.instantiate()'
CASE_OUT=/tmp/quast_smoke julia --project=. --threads=8 examples/case_realistic_2d.jl smoke
```

The smoke run advances 10 adaptive steps (~2 min cold including JIT; ~48 s warm) and prints:

```text
[case] final: Nu_top=5.999881 Nu_bot=-4.029590 Vrms=6.808435e+03 meanT=1.333328 closure=-8.794e-04 leaves=2644 N=11233
```

---

## Choose your starting point

| What you want to do | Go here | Type |
|---|---|---|
| Run your first simulation and export a ParaView VTU file | [Quickstart tutorial](docs/en/quickstart.md) | Tutorial |
| Configure annuli, periodic boxes, BCs, AMR, checkpoints, TOML/CLI, and sweeps | [Essential workflows](docs/en/howto-essentials.md) | How-to |
| Model composition (PIC / DG / EV), `ThermoTable`, Peierls, VEP + tensile cutoff, or grain size | [Lithosphere, composition & rheology](docs/en/howto-lithosphere-composition.md) | How-to |
| Run ALE free surfaces, axisymmetric shells, `SemDGP`, melting, transient two-phase flow, or core cooling | [Free surfaces, shells & planetary physics](docs/en/howto-freesurface-planetary.md) | How-to |
| Tune Newton–MG / Vanka, run Revolve adjoints & L-BFGS inversion, diagnose observables, or run benchmarks | [Solvers, adjoints, diagnostics & benchmarks](docs/en/howto-solvers-adjoints-benchmarks.md) | How-to |
| Look up exact PDEs, sign conventions, constitutive laws, and diagnostics | [Governing equations](docs/en/reference-equations.md) | Reference |
| Look up `Params`, driver keywords, refusals, HDF5/TOML schemas, and outputs | [Configuration, schemas & outputs](docs/en/reference-config.md) | Reference |
| Browse all shipped CLI scripts, modes, wall clocks, and checks | [Shipped examples](docs/en/examples.md) | Reference |
| Understand discretization choices, solver trade-offs, and memory limits | [Numerical design & trade-offs](docs/en/explanation-architecture-solvers.md) | Explanation |
| Evaluate benchmark ladders, GCI error bars, ASPECT spreads, and solver limits | [Validation evidence & scope](docs/en/validation.md) | Explanation |

See [docs/README.md](docs/README.md) for the full documentation map (including [API reference](docs/api.md) and contributor [architecture](docs/architecture.md)).

---

## Verification snapshot

| Benchmark / check | Measured result | Evidence |
|---|---|---|
| Blankenbach et al. (1989) 1a, L5 | `Nu` **+0.08%** vs `4.884409` (own GCI `0.083%`) | [Steady benchmarks](docs/en/validation.md#steady-benchmarks) |
| Davies et al. (2022) 2-D annulus, 128×1536 | `Nu_T` **+0.20%** vs ASPECT `9.548` (inside `0.462%` GCI) | [2-D annulus](docs/en/validation.md#the-2-d-cylindrical-annulus) |
| ASPECT realistic state imported | `Nu_top` **0.000%**, `Nu_bot` **+0.003%** | [Cross-code comparisons](docs/en/validation.md#cross-code-comparisons) |
| Exact BC tests (Couette, Poiseuille, regional) | Couette `u` **7.6e-15**, Poiseuille `u` **9.9e-15**, **13/13** regional | [Boundary conditions](docs/en/validation.md#boundary-conditions) |

External and modern community benchmarks (King 2010 TALA/ALA, Davies 2.3, van Keken 1997 & 2008, Hager 1981, Crameri 2012, Schmeling 2008, Spiegelman 2016) and explicit solver limits (no 3-D, no MPI) are documented in [Validation evidence & scope](docs/en/validation.md#scope-and-limits). Automated gate totals live in [test/README.md](test/README.md).

---

## Version and licence

- **Version:** `0.2.0` (`v0.2.0` tag exists; no Zenodo archive or DOI has been minted yet — DOI fields in [docs/paper/availability.md](docs/paper/availability.md) are placeholders).
- **Licences:** MIT for QuaST source ([LICENSE](LICENSE)); CC0-1.0 for benchmark data and provenance records under `examples/data/` and `benchmarks/results/`; GPL-2.0-or-later for ASPECT material plugins under `aspect_runs/`.
