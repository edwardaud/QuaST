# ASPECT comparison runs

The ASPECT side of the cross-code comparison: the input cards, the
material-model plugins and the analysis scripts behind the ASPECT numbers in the
[validation page](../docs/en/validation.md), plus the ASPECT arms of the two
tracked QuaST-vs-ASPECT figures. ASPECT itself is not part of this repository.
The comparison measures how far two independent discretisations move on the
same physics; it is not an accuracy reference, and the evidence and its limits
are on the validation page.

## Contents

| Directory | What it is |
|---|---|
| [`realistic/`](realistic/README.md) | The 2.5 x 1 production card, the cards derived from it, the `realistic composite` plugin and the analysis scripts. |
| [`annulus_realistic_demo/`](annulus_realistic_demo/README.md) | The ASPECT arm of the tracked annulus figure, `docs/assets/quast_vs_aspect_annulus_demo.gif`. |
| [`annulus_demo/`](annulus_demo/README.md) | The isoviscous annulus AMR demonstration behind the earlier clip, with the `VoT` benchmark plugin. |
| [`blankenbach_templates/`](blankenbach_templates/README.md) | Hand-written ASPECT cards for the Blankenbach et al. (1989) cases. |
| [`davies_et_al/`](davies_et_al/README.md) | The VTU-to-HDF5 extractor used to import an ASPECT state into the 2-D annulus benchmark. |

## Prerequisites

Docker with the pinned image:

```text
gassmoeller/aspect@sha256:e91937f39770efbc478699a62f41a1390644d40aec5d81b347cacbc4dae98cac
```

It reports ASPECT 2.5.0-pre (main, 340c0d018), deal.II 9.4.0, Trilinos 13.2.0
and p4est 2.2.0. It ships two builds of that commit, `aspect` (DEBUG, the
default on `PATH`) and `aspect-release` (OPTIMIZED), with the ASPECT source tree
and the prebuilt benchmark plugins. The image digest, not the mutable `latest`
tag, identifies the environment; both version banners and the recorded commands
are captured in
[logs/aspect_environment.txt](../benchmarks/results/logs/aspect_environment.txt).

In the recorded environment Docker Desktop's WSL integration is off, so `docker`
is run from Windows PowerShell, and inputs and outputs must live on an ASCII
path: the mount path cannot carry the repository's CJK name.

## Running an arm

Each arm README gives its exact build and run commands. The common shape is:
stage the arm directory on an ASCII mount, build the plugin inside the image
when the arm uses one, then run the card with `aspect-release` rather than the
DEBUG default:

```powershell
$img = "gassmoeller/aspect@sha256:e91937f39770efbc478699a62f41a1390644d40aec5d81b347cacbc4dae98cac"
docker run --rm --entrypoint /bin/bash -v C:/temp/quast_aspect/realistic:/work -w /work $img `
  -c "mpirun --allow-run-as-root -n 4 /home/dealii/aspect/aspect-release realistic.prm"
```

The DEBUG build is about 17x slower per step than `aspect-release` (1.56 s
against 0.0905 s per step, measured on the Blankenbach 2b card); every completed
comparison uses `aspect-release`, and each record states the DEBUG cost beside
it. A run writes its own `statistics` table and VTU output under the card's
`Output directory`; those outputs are not tracked.

## Provenance and licences

- The ASPECT benchmark-card campaign and the annulus state import are recorded
  under [benchmarks/results/](../benchmarks/results/README.md) as `aspc-*.md`
  files: the command, the input card and its SHA-256, the resolution, the wall
  clock, the image digest and the log's SHA-256. The compact logs are under
  `benchmarks/results/logs/`.
- The material-model plugins (`realistic/realistic_composite.cc`,
  `annulus_demo/VoT.cc` and their `CMakeLists.txt`) are **GPL-2.0-or-later**,
  because they are derived from ASPECT. The licence text is in the `LICENSE`
  file beside each plugin, and [NOTICE](../NOTICE) records the split.
- The `*.prm` cards, the templates and the Python analysis scripts are original
  work under the repository's MIT licence; the benchmark provenance records are
  CC0-1.0.
