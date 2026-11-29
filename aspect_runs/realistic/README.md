# realistic

## Purpose

The ASPECT arm of the 2.5 x 1 realistic-card comparison: the base production
card, the cards derived from it, the `realistic composite` material-model plugin
and the Python scripts that turn ASPECT output into the comparison numbers on
[the validation page](../../docs/en/validation.md). QuaST and ASPECT run the
same case with the same physics and the same initial state; the comparison
measures a cross-code spread, so it is not an accuracy claim, and the numbers
and their interpretation live on the validation page, not here.
`verify7000.prm` is the ASPECT arm of the tracked realistic box figure and the
source card of the annulus production card.

The cards are:

- `realistic.prm` — the base card: 2.5 x 1 box, four free-slip walls, `H = 10`,
  nominal `Ra = 1e5` at the composite calibration point, the plugin's composite
  isostress rheology and two phase transitions with latent heat.
- `realistic_E.prm` — the long from-scratch control to `t_nd = 1.0e-3`
  (`End time = 8.41e15 s`), the independent control for the Julia
  `case_realistic_E` run. `realistic_E6.prm` adds one refinement level to the
  bottom band (`y <= 0.05`).
- `verify100.prm`, `verify7000.prm` — from-scratch arms to `t_nd = 3.3e-5` and
  `t_nd = 3.2e-4`.
- `control_nolatent.prm`, `control_nophase.prm` — controls A and B on the
  level-5 fixed card: latent heat off, and both phase transitions removed.
- `test.prm`, `test2.prm`, `prodtest.prm` — smoke, fixed-level and one-step
  production/MPI checks used while setting the case up.
- `realistic_E_cont.prm`, `realistic_E_long.prm` and `realistic_E6_long.prm`
  (generated continuations of the E and E6 runs), `realistic_ens1.prm` ...
  `realistic_ens3.prm` (generated initial-condition ensemble) and
  `realistic_noav.prm` (generated, artificial viscosity off).

## How to run

Build the plugin against the pinned image. `CMakeLists.txt` builds the
`realistic composite` model, which is ASPECT's `diffusion dislocation` model plus
the two solid-solid phase transitions and their latent heat:

```powershell
$img = "gassmoeller/aspect@sha256:e91937f39770efbc478699a62f41a1390644d40aec5d81b347cacbc4dae98cac"
docker run --rm --entrypoint /bin/bash -v C:/temp/quast_aspect/realistic:/work -w /work $img `
  -c "mkdir -p build && cd build && cmake -DAspect_DIR=/home/dealii/aspect/build .. && make -j4"
```

Run a card from the directory that holds `build/`, with `aspect-release` rather
than the DEBUG default:

```powershell
docker run --rm --entrypoint /bin/bash -v C:/temp/quast_aspect/realistic:/work -w /work $img `
  -c "mpirun --allow-run-as-root -n 4 /home/dealii/aspect/aspect-release verify7000.prm"
```

The build produces the flavour-suffixed libraries
`build/librealistic_composite.debug.so` and
`build/librealistic_composite.release.so` (the image's build tree is
`DebugRelease`). The tracked cards name `build/librealistic_composite.so`, so
point `Additional shared libraries` at the variant that matches the binary you
run: `build/librealistic_composite.release.so` with `aspect-release`. The
`control_*` cards name the debug variant and belong with the debug `aspect`
binary or a card copy that overrides the line. The image and the ASCII-mount
constraint are described on the [parent page](../README.md).

## What it produces

A run writes its `statistics` table (one row per time step), VTU output and,
where the card enables it, HDF5 checkpoints under the card's `Output directory`.
Those outputs are not tracked. The analysis scripts produce the comparison
numbers and diagnostics from them:

| Script | What it does |
|---|---|
| `extract_aspect_state.py` | Reconstructs one ASPECT VTU frame as the exact Q2 field in an HDF5 state file for `examples/import_aspect_state.jl`, with wall diagnostics. |
| `compare_E.py`, `e6_compare.py`, `e6_long_compare.py`, `same_state_compare.py` | Compare a QuaST run with an ASPECT run over a window or at one state. |
| `long_window.py`, `project_E.py`, `project_e6.py` | Project the ASPECT series onto the QuaST time axis. |
| `nu_bot_check.py`, `av_bl_check.py`, `bl_profile_compare.py`, `noav_compare.py` | The bottom-flux gap: its size, the wall profile and the artificial-viscosity sensitivity. |
| `phase_check.py`, `vtu_diagnostics.py` | Field-level checks on the phase transitions and the VTU output. |
| `av_stats.py`, `ensemble_E.py`, `dt_check.py`, `sd_explore.py`, `check_e6_restore.py` | Ensemble spread, time-step sanity and restart checks. |
| `make_cont.py`, `make_long.py`, `make_e6_long.py`, `make_ens.py`, `make_noav.py` | Write the generated cards; do not edit those cards by hand. |

## Provenance

The plugin keeps ASPECT's own `DiffusionDislocation::evaluate` for the
rheology and adds only the phase density jumps and the entropy derivatives that
the `latent heat` heating model needs; the card headers carry the dimensional
scale set that maps the nondimensional card to SI. The annulus arm ports
`verify7000.prm` with six stated changes, recorded in that arm's README.

`realistic_composite.cc` and `CMakeLists.txt` are **GPL-2.0-or-later** (SPDX
header in each file; text in `LICENSE` beside them), because they are built
against and derived from ASPECT. The `*.prm` cards and the Python scripts are
original work under the repository's MIT licence; the benchmark provenance
records are CC0-1.0. [NOTICE](../../NOTICE) records the whole split.

## Notes

- The generated cards are outputs of their `make_*.py` scripts: edit the script
  and regenerate rather than editing the card.
- Nothing here is loaded by the Julia package or run by the gate suite; the
  cards need the pinned ASPECT image, and they are documented here as the
  provenance of the cross-code comparison.
