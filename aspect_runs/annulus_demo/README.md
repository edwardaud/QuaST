# annulus_demo

## Purpose

The ASPECT arm of the earlier isoviscous annulus AMR demonstration: the same
physics run by QuaST and by ASPECT, each on its own adaptive mesh, for the clip
that is no longer the tracked figure (the tracked annulus figure is now the
realistic-card run in
[`../annulus_realistic_demo/`](../annulus_realistic_demo/README.md)). It is a
purpose-configured demonstration of the adaptive path, not a validation and not
a published benchmark, and it makes no accuracy claim.

`demo.prm` is a closed periodic ring (`R0 = 1.22`, `R1 = 2.22`, so the gap
`d = 1` is the length unit) with free slip on both circles, fixed temperatures
`T = 1` inside and `T = 0` outside, Boussinesq physics, radial constant gravity,
no internal heating, and the image's `VoT` material model
`eta = Viscosity * 1000^(-T)`. `Ra = 1e3` at the reference viscosity, so the hot
inner material has local `Ra = 1e6`. The initial condition is ASPECT's
`spherical hexagonal perturbation` at angular mode 4: the same total
temperature the QuaST `demo` preset uses through `ANN_IC=aspect`.

## How to run

The card loads the `VoT` plugin that the image already ships, at
`/home/dealii/aspect/benchmarks/davies_et_al/case-2.3-plugin/libVoT.release.so`.
The tracked `VoT.cc` and `CMakeLists.txt` rebuild it inside the image:

```bash
docker run --rm --entrypoint /bin/bash \
  -v C:/temp/quast_aspect/annulus_demo:/work -w /work \
  gassmoeller/aspect@sha256:e91937f39770efbc478699a62f41a1390644d40aec5d81b347cacbc4dae98cac \
  -c "mkdir -p build && cd build && cmake -DAspect_DIR=/home/dealii/aspect/build .. && make -j4"
```

Run the card from Windows PowerShell with the same ASCII mount (Docker Desktop's
WSL integration is off in the recorded environment, and the mount path cannot
carry the repository's CJK name):

```powershell
docker run --rm --entrypoint /bin/bash `
  -v C:/temp/quast_aspect/annulus_demo:/work -w /work `
  gassmoeller/aspect@sha256:e91937f39770efbc478699a62f41a1390644d40aec5d81b347cacbc4dae98cac `
  -c "mpirun --allow-run-as-root -n 4 /home/dealii/aspect/aspect-release demo.prm"
```

Copy the ASPECT output into `out_julia/annulus_demo/aspect_frames/`: the
`solution/` pieces into `aspect_frames/solution/` and the `statistics` table
into `aspect_frames/statistics`. The QuaST leg and the render are then one
command from the repository root:

```bash
bash scripts/run_annulus_demo.sh
```

It drives the `demo` preset of `examples/annulus_benchmark.jl`, reads the
ASPECT frames from `out_julia/annulus_demo/aspect_frames/` and writes the
rendered clip and its sidecar under the same directory; `RENDER=0` runs only the
QuaST leg.

## What it produces

`output-annulus-demo/` under the mount holds `solution/` (VTU pieces, one per
MPI rank) and the `statistics` table. The tracked card stops at `t = 0.2` with
41 visualisation outputs. The mesh is the two-pass adaptive startup mesh
(1176 cells, levels 3-4) and is held fixed through the time loop. The earlier
clip's recorded ASPECT run continues to `t = 0.3`: 356 time steps in 227 s at
4 MPI ranks with `aspect-release`, and the clip uses its first 41 frames.

## Provenance

`VoT.cc` and `CMakeLists.txt` are the plugin files shipped with the pinned image
under `benchmarks/davies_et_al/case-2.3-plugin/`, tracked with an added
provenance header. They are **GPL-2.0-or-later** because they are derived from
ASPECT; the licence text is in the `LICENSE` file beside them. `demo.prm` and
this page are original work under the repository's MIT licence. The image digest
and both version banners are captured in
[logs/aspect_environment.txt](../../benchmarks/results/logs/aspect_environment.txt).

## Notes

- The card is purpose-configured: `Ra = 1e3` is the largest reference Rayleigh
  number whose CFL-limited trajectory fits the measurement budget with a
  visibly evolving state. `H = 0` because the demonstration does not need
  internal heating, and because at `H = 10` the internal heating reverses the
  sign of the base conductive flux at the inner wall and QuaST's per-wall
  Nusselt normalisation is undefined.
- The mesh is held fixed in time. In this pinned pre-release image an in-loop
  adaptive cycle every 5 steps is measured to drive an unbounded velocity
  spike and a temperature-solver failure, so the tracked card uses the two-pass
  adaptive startup mesh and a much longer refinement interval. The figure
  therefore compares two integrations in which only the QuaST mesh evolves in
  time; it does not compare two meshes.
- The Stokes solver parameters are robustified for the 1000x viscosity contrast
  (no cheap Stokes steps, full A-block preconditioner, tolerance `1e-6`).
