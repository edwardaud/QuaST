# annulus_realistic_demo

## Purpose

The ASPECT arm of the tracked annulus figure,
[`docs/assets/quast_vs_aspect_annulus_demo.gif`](../../docs/assets/quast_vs_aspect_annulus_demo.gif):
the realistic 2.5 x 1 production card ported to the closed 2-D ring and run by
QuaST (top) and ASPECT (bottom) from the same analytic initial state, each on
its own adaptive mesh, over the window shown in the figure,
`t_nd = 1e-6 .. 1.2e-4`.

The tracked figure is the production theta/0.2 + cap-aware run: 833 steps to
`t_nd = 1.200909e-4`, 29 872 final leaves (peak 29 998 below the 30 000 leaf
budget), 43 fallback cycles, measured `Ra_interior = 3.501e7`, in 6.6 h on
eight threads. The GIF is 1200 x 616, 100 frames, 6.28 MB. The QuaST example's
production default enables the cap-aware AMR; the solver keyword itself remains
opt-in (library default `false`), so historical runs and checkpoints are
unchanged.

The figure is a demonstration of one card on two discretisations, not an
accuracy comparison. The QuaST leg, its command and its card are documented in
[docs/en/examples.md](../../docs/en/examples.md#realistic-card-on-the-annulus);
the caveat and the limits of the cross-code evidence are in
[docs/en/validation.md](../../docs/en/validation.md); the per-frame provenance
is in the
[JSON sidecar](../../docs/assets/quast_vs_aspect_annulus_demo.json), and the run
history is in [CHANGELOG.md](../../CHANGELOG.md). This page covers the ASPECT
arm.

## How to run

The card is `annulus_realistic_prod.prm`, the production card;
`annulus_realistic_pilot.prm` (to `t_nd = 1e-5`) and the one-step
`annulus_realistic_probe.prm` are the checks made before it. The port starts
from [`../realistic/verify7000.prm`](../realistic/verify7000.prm) and changes
only six things: the shell geometry, the radial gravity, the free-slip velocity
boundary with net-rotation removal, the spherical-constant temperatures, the
annular initial condition, and the output/cadence. Material model, heating,
phase transitions, formulation, solver tolerances, CFL and maximum time step are
verbatim, and the AMR block is the original box figure's block verbatim.

Build the plugin inside the pinned image. The image's build tree is
`DebugRelease`, so one `cmake` configure builds the debug and release variants;
the card loads the release one:

```powershell
$img = "gassmoeller/aspect@sha256:e91937f39770efbc478699a62f41a1390644d40aec5d81b347cacbc4dae98cac"
docker run --rm --entrypoint /bin/bash -v C:/temp/quast_aspect/realistic_annulus:/work -w /work $img `
  -c "mkdir -p build && cd build && cmake -DAspect_DIR=/home/dealii/aspect/build .. && make -j8"
```

Run the production card from Windows PowerShell with ASCII mounts; the recorded
run writes its output (~3 GB including checkpoints) to the Windows E: drive:

```powershell
$img = "gassmoeller/aspect@sha256:e91937f39770efbc478699a62f41a1390644d40aec5d81b347cacbc4dae98cac"
docker run -d --name quast_aspect_prod --entrypoint /bin/bash `
  -v C:/temp/quast_aspect/realistic_annulus:/work `
  -v E:/temp/quast_aspect_prod:/out -w /out $img `
  -c 'start=$(date +%s); mpirun --allow-run-as-root -n 8 /home/dealii/aspect/aspect-release /work/annulus_realistic_prod.prm > /out/logs/prod.log 2>&1; rc=$?; end=$(date +%s); echo "exit=$rc wall=$((end-start))s" >> /out/logs/prod.log'
```

The finished output directory is `output-annulus-realistic-prod` under `/out`.
The `quast`, `aspect` and `render` stages are packaged in
`scripts/run_annulus_realistic_demo.sh`: the `aspect` stage prints these
commands, and the `render` stage reads the output directory named by
`ASPECT_OUT`.

## What it produces

The tracked production run (2026-11-27, `aspect-release`, 8 MPI ranks) runs
2 666 steps to `End time = 2.6912e15 s` = `t_nd = 3.2e-4` in 14 288 s = 3.97 h,
and ends by the end-time criterion.

| Item | Measured |
|---|---|
| Startup mesh | 16 239 cells after level-5 global refinement plus two adaptive passes |
| AMR | refinement every 5 steps; 535 refinement operations (2 startup passes and 533 in-loop cycles); the mesh peaked at 77 229 cells and ended at 67 866 cells, levels 5-7, after the 0.5% coarsening; stable throughout |
| Output | 161 graphical outputs (1 288 VTU pieces over 8 ranks) and 26 rotating checkpoints, 2.94 GB in total |
| Final state | `u_rms` / `u_max` 1.69e-10 / 1.19e-9 m/s (`u_rms = 490` nondimensional); `T` min/mean/max 500 / 1 739 / 2 285 K (`T_max = 1.785` nondimensional); the two boundary heat fluxes are 9.738e4 W and 2.477e5 W |
| Net rotation | `Remove nullspace = net rotation` active throughout; the pilot measured `omega ~ 1e-21 1/s` against strain rates of order `1e-16 1/s` |

The figure uses the first part of that window, `t_nd = 1e-6 .. 1.2e-4`, matching
the QuaST leg.

## Provenance

The card's provenance is recorded in the header of every
`annulus_realistic_*.prm` file; the port's six changes are listed there and
above. The pinned image and the commands are given on this page, and the
[JSON sidecar](../../docs/assets/quast_vs_aspect_annulus_demo.json) records the
card settings of both arms with each code's frame provenance. The plugin sources
under `../realistic/` are **GPL-2.0-or-later** (see `../../NOTICE`); the `*.prm`
cards here are original work under the repository's MIT licence.

## Notes

- The card has no Nusselt pair by design: with `H = 10` the H-inclusive base
  radial flux reverses at the inner circle, so the per-wall normalisation is
  undefined. The plates carry `V_rms`, mean `T` and `T_max` instead.
- The pilot and probe cards are the tracked record of the stability and cost
  checks made before the production run; their raw run outputs are not tracked.
- The mesh panels show each code's own adaptive mesh: they are not the same
  mesh, and the two codes advance the transient with different integrators and
  time-step sequences.
