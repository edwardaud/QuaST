# blankenbach_templates

## Purpose

The ASPECT counterpart cards for the five Blankenbach et al. (1989) benchmark
cases: `tpl_case1a.prm`, `tpl_case1b.prm`, `tpl_case1c.prm`, `tpl_case2a.prm`
and `tpl_case2b.prm`. Each is a stand-alone ASPECT input file for a 1 x 1 box
(2b: 2.5 x 1) with free slip on all walls, `T = 1` at the bottom, `T = 0` at the
top, zero internal heating, and the case's Rayleigh number and viscosity law:

| Card | Case | `Ra` | Viscosity |
|---|---|---:|---|
| `tpl_case1a.prm` | 1a | 1e4 | constant |
| `tpl_case1b.prm` | 1b | 1e5 | constant |
| `tpl_case1c.prm` | 1c | 1e6 | constant |
| `tpl_case2a.prm` | 2a | 1e4 | temperature-dependent, temperature prefactor `ln(1000)` |
| `tpl_case2b.prm` | 2b | 1e4 | temperature prefactor `ln(16384)`, depth prefactor `ln(64)` |

They are starting cards, not finished reproductions: the cards ship with an
initial condition, an adaptive-refinement block and a short `End time`, and a
run that is to quote a published value must choose the resolution, run length
and stop criterion it needs. The QuaST side of the same cases is
`examples/benchmark_cases.jl`; the published references and the recorded QuaST
ladders are on the
[validation page](../../docs/en/validation.md#steady-benchmarks).

## How to run

No plugin is needed. Mount this directory into the pinned image and run a card
with `aspect-release` instead of the DEBUG default:

```powershell
docker run --rm --entrypoint /bin/bash `
  -v C:/temp/quast_aspect/blankenbach:/work -w /work `
  gassmoeller/aspect@sha256:e91937f39770efbc478699a62f41a1390644d40aec5d81b347cacbc4dae98cac `
  -c "/home/dealii/aspect/aspect-release tpl_case1a.prm"
```

The image is described on the [parent page](../README.md).

## What it produces

ASPECT output under the card's `Output directory` (`output-tpl-1a` ...
`output-tpl-2b`): the per-time-step `statistics` table, VTU visualisation output
every `0.02` in time, and the velocity-, temperature- and heat-flux-statistics
columns. These outputs are not tracked.

## Provenance

The cards are hand-written from the published Blankenbach et al. (1989) case
definitions. They are original work under the repository's MIT licence. They are
not the source of a number quoted in the documentation: the recorded
cross-code Blankenbach 2b run uses the pinned image's shipped
`benchmarks/blankenbach/base_case2b.prm` card (see
[aspc-blankenbach2b_nu-vrms_ref3.md](../../benchmarks/results/aspc-blankenbach2b_nu-vrms_ref3.md)).

## Notes

- The templates carry no plugin and no checkpoints; they are minimal ASPECT
  cards for the benchmark physics.
- The refinement strategy in each card is adaptive (`Strategy = temperature`),
  so a run at a fixed resolution needs that block changed.
