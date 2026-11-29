# QuaST

<p align="center">
  <b>A spectral-element solver for two-dimensional mantle convection</b><br>
  adaptively refined quadtree · matrix-free multigrid Stokes solve
</p>

<p align="right"><a href="README.zh.md">中文</a></p>

QuaST solves the incompressible Boussinesq or anelastic Stokes and energy
equations for thermal convection in a two-dimensional Cartesian box or on a
closed 2-D annulus. Velocity and pressure are Taylor–Hood elements of degree
`p` and `p - 1` on Gauss–Legendre–Lobatto nodes; the mesh is a 2:1-balanced
quadtree; temperature is advanced with BDF2. Each time step solves the Stokes
saddle with the current rheology and then advances the energy equation. The
saddle is solved by sparse direct factorization or by matrix-free geometric
multigrid, and `linear = :auto` chooses between them from the saddle size and
the viscosity contrast. The same discretization runs on the box and on the
annulus through a geometry/mapping layer that carries the mapped metrics into
the assembly, diagnostics and checkpoint identity.

![The same realistic case run by QuaST and by ASPECT](docs/assets/quast_vs_aspect_realistic.gif)

*The realistic 2.5 × 1 mantle card, run by QuaST (top) and ASPECT (bottom) from
the same initial state: temperature, its anomaly about the horizontal mean,
viscosity on a logarithmic scale, and the mesh by refinement level.*

![The realistic mantle card on the closed 2-D annulus](docs/assets/quast_vs_aspect_annulus_demo.gif)

*The same physics on the closed annulus over the full active window, each code
on its own adaptive mesh. This is the production `theta`/0.2 + cap-aware AMR
setting of the annulus demo, not an accuracy comparison; the card and the
per-frame provenance are in the [JSON sidecar](docs/assets/quast_vs_aspect_annulus_demo.json),
and the evidence is discussed in the [validation page](docs/en/validation.md).*

## At a glance

- **Physics.** Composite diffusion–dislocation creep, depth-dependent
  Drucker–Prager yielding, strain weakening, phase transitions with latent
  heat, internal heating, and Maxwell viscoelasticity.
- **Boundaries.** Per-wall free-slip, no-slip with optional prescribed wall
  velocity, or open conditions; the pressure gauge is derived from the
  configuration and an ill-posed configuration is refused.
- **Adaptivity.** Gradient-jump indicators over temperature, velocity or both;
  balanced quadtree refinement/coarsening; entropy-viscosity stabilization;
  bitwise restart from HDF5 checkpoints.
- **Cases.** The realistic 2.5 × 1 production card, the Blankenbach and 2-D
  annulus benchmarks, the blob regression, and two regional cases (plane
  channel and subduction-style box).

What QuaST deliberately does not cover is listed in the
[Scope section](docs/en/validation.md#scope-and-limits) of the validation page.

## Install and first result

```bash
git clone git@github.com:edwardaud/QuaST.git && cd QuaST
julia --project=. -e 'using Pkg; Pkg.instantiate()'
CASE_OUT=/tmp/quast_smoke julia --project=. examples/case_realistic_2d.jl smoke
```

The third command advances ten steps of the shipped realistic card. It adapts
the mesh at steps 5 and 10, writes `history.csv` and `frames/` under
`CASE_OUT`, and ends with `[case] DONE mode=smoke steps=10`. Set `CASE_OUT` on
every run; otherwise the card writes into the repository's `out_julia/`
directory. The first run takes about two minutes, mostly compilation.

Julia 1.12 is the version used for the recorded checks; `Project.toml` admits
1.10 and later. A smoke test is not a result: the
[quick start](docs/en/quickstart.md) explains the files, the first settings to
change, and the common failures.

## Verification

| Check | Result | Details |
|---|---|---|
| Blankenbach et al. (1989) case 1a at level 5 | `Nu` **+0.08%** vs published 4.884409 (own GCI 0.083%) | [Validation](docs/en/validation.md#steady-benchmarks) |
| 2-D annulus at the ASPECT-like 128 × 1536 resolution | `Nu_T` **+0.20%** vs ASPECT 9.548, inside the run's own 0.462% GCI | [Validation](docs/en/validation.md#the-2-d-cylindrical-annulus) |
| ASPECT-imported state advanced by both codes | `Nu_bot` **+0.003%** | [Validation](docs/en/validation.md#cross-code-comparisons) |
| Boundary conditions against exact solutions | traction Couette `u` **7.6e-15**, `p` **2.6e-12**; Poiseuille `u` **9.9e-15**; 13/13 regional checks | [Validation](docs/en/validation.md#boundary-conditions) |

The [validation page](docs/en/validation.md) gives the convergence behind these
numbers, the three Nusselt conventions, the viscoelastic checks, and the limits
of the evidence. The automated suite is recorded once, in
[test/README.md](test/README.md); it currently has 215 gate files.

## Documentation

The [documentation map](docs/README.md) lists every page and the reading order.
For a task-oriented route, use the [quick start](docs/en/quickstart.md), then
the [examples](docs/en/examples.md), then the relevant sections of the
[guide](docs/en/guide.md). The [validation page](docs/en/validation.md) carries
the evidence, the [FAQ](docs/en/faq.md) the common changes, and the
[architecture page](docs/architecture.md) the code layout.

## Release and licence

The package is MIT-licensed; see [LICENSE](LICENSE). The current version is
**0.2.0**. The `v0.2.0` tag exists, but **no archived deposit and no DOI has
been minted yet**; the `<ZENODO-DOI>`/`<CONCEPT-DOI>` strings in
[docs/paper/availability.md](docs/paper/availability.md) are placeholders. That
page also records the benchmark provenance, the data licence (CC0-1.0) and the
GPL-2.0-or-later licence of the ASPECT plugin.

**Next:** [quick start](docs/en/quickstart.md) · [documentation map](docs/README.md)
