# QuaST

<p align="center">
  <b>A spectral-element solver for two-dimensional mantle convection</b><br>
  adaptively refined quadtree · matrix-free multigrid Stokes solve
</p>

<p align="right"><a href="README.zh.md">中文</a></p>

QuaST solves the incompressible Boussinesq or anelastic (TALA/ALA) Stokes and
energy equations for thermochemical mantle convection in a two-dimensional
Cartesian box, on a 2-D polar annulus (wedge or closed periodic ring), in a 2-D
axisymmetric spherical shell (`AxisymmetricShell`), or on deforming Arbitrary
Lagrangian–Eulerian (ALE) free surfaces (`FreeSurfaceBox` and
`FreeSurfaceAnnulus` with Kaus 2010 / Rose et al. 2017 implicit FSSA
stabilization, harmonic/weighted-Laplace mesh smoothing, surface processes, and
water/GIA loads). Velocity and pressure use Taylor–Hood `Q_p / Q_{p-1}` or
locally conservative discontinuous-pressure `Q_p / P_{-(p-1)}` (`SemDGP`)
elements on Gauss–Legendre–Lobatto nodes; the mesh is a 2:1-balanced quadtree;
temperature is advanced with BDF2. Nonlinear steps use Picard iteration or
full-orthogonality matrix-free Newton–Krylov + GMG (`pic_mode = :newton`,
including Newton–FSSA); the Stokes saddle is solved by sparse direct
factorization or matrix-free geometric multigrid, and `linear = :auto` chooses
between them from the saddle size and viscosity contrast. The same
discretization runs across boxes, annuli, axisymmetric shells, and ALE free
surfaces through a geometry/mapping layer that carries the mapped metrics into
assembly, diagnostics, discrete adjoints, and versioned HDF5 checkpoints.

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

- **Physics.** Boussinesq and compressible anelastic (TALA/ALA) equations,
  composite diffusion–dislocation–Peierls creep, depth-dependent Drucker–Prager
  yielding, strain weakening, true viscoelastic-plastic (VEP) trial-stress
  return mapping, paleowattmeter grain-size evolution and damage,
  multi-lithology `MaterialModel` mixing, spatially/thermally variable
  `k`/`H`/`G`, phase transitions with latent heat, co-rotational Maxwell
  viscoelasticity, Katz (2003) peridotite partial melting, lock-free McKenzie
  (1984) / Dannberg–Heister (2016) two-phase Darcy–Stokes compaction, 1-D core
  cooling (`CoreCoolingModel`), thermochemical composition via Lagrangian PIC
  tracers (with particle-borne plastic strain and stress history) or
  high-resolution Eulerian DG-SEM / CG-EV, and 2-D quadrature-point Perple_X /
  HeFESTo / BurnMan `ThermoTable` EOS.
- **Geometries & boundaries.** Cartesian box, 2-D polar annulus (wedge or
  closed periodic ring), 2-D axisymmetric spherical shell (`AxisymmetricShell`),
  and deforming ALE free surfaces (`FreeSurfaceBox` and `FreeSurfaceAnnulus` +
  implicit FSSA, harmonic/weighted-Laplace smoothing, nonlinear/fluvial surface
  processes, and water/GIA loads); continuous `Q_{p-1}` or locally conservative
  discontinuous `P_{-(p-1)}` (`SemDGP`) pressure; per-wall free-slip, rigid, or
  open conditions with optional time-dependent `(x, y, t)` closures and
  Neumann/Robin thermal BCs.
- **Solvers & adaptivity.** Matrix-free geometric multigrid (`linear = :auto` /
  `:mg`), full-orthogonality matrix-free Newton–Krylov + GMG (`pic_mode =
  :newton`, including Newton–FSSA), discrete steady and transient Stokes–energy
  adjoints, gradient-jump and weighted `:composite` AMR on 2:1-balanced
  quadtrees, deterministic single-node multi-threading, reentrant
  `SolverContext` for concurrent sweeps, VTU/VTP/PVD/HDF5+XDMF export, TOML
  cards, and schema-versioned HDF5 checkpoints.
- **Geodynamics & cases.** Zhong (1993) CBF dynamic topography, 2-D Cartesian /
  cylindrical gravity and geoid anomalies, Tackley (2000) plate kinematics,
  seismic tomography (`Vp`/`Vs`) anomalies, `MantleScales` SI unit conversion,
  plus the realistic 2.5 × 1 card, Blankenbach, King (2010), Davies (2013),
  van Keken (1997), Crameri (2012), and regional subduction/channel cases.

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
[test/README.md](test/README.md).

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
