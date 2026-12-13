# Scripts

Repository tooling, not solver code and not case input: the documentation
checks, the benchmark campaign launchers, and the renderers for the tracked
figures. Run the Julia tools from the repository root after
`julia --project=. -e 'using Pkg; Pkg.instantiate()'`.

## Public tools

| Script | Purpose | Entry point |
|---|---|---|
| `quast.jl` | Unified user CLI for declarative TOML cards and HDF5 checkpoints (`run`, `validate`, `inspect`, `export` to `.vtu`/`.xdmf`). | `julia --project=. scripts/quast.jl --help` |
| `check_docs.jl` | Validates the Markdown layout — display math, code fences, language switchers, inline-math escaping; runs in CI and prints `docs: ok`. | `julia --project=. scripts/check_docs.jl` |
| `check_api.jl` | Verifies the tiered public API boundary (`QuaST.API_TIERS`, `PUBLIC_QUALIFIED_SYMBOLS`), 100% public docstring coverage, `@ref`/encoding hygiene, Julia 1.10 parse compatibility, and `docs/api.md` freshness (`--write` regenerates `docs/api.md`). | `julia --project=. scripts/check_api.jl` |
| `check_counts.jl` | Checks the gate count and recorded suite totals in `test/README.md` against the tree and against `CONTRIBUTING.md`; run by hand, not part of the gate suite. | `julia --project=. scripts/check_counts.jl` |
| `check_manifest.jl` | Verifies the archived benchmark logs against `benchmarks/results/logs/MANIFEST.txt` (size and SHA-256, line endings normalised); run by hand. | `julia --project=. scripts/check_manifest.jl` |
| `benchmark_table.jl` | Turns the campaign logs in `out_julia/benchmarks/` into validation-table rows and labels any run that has not finished. | `julia --project=. scripts/benchmark_table.jl` |
| `run_benchmarks.sh` | Reproduces the validation campaign, one tmux session per case, with the settings the published benchmark cards use. | `bash scripts/run_benchmarks.sh [threads]` |
| `run_one.sh` | Runs one benchmark case in its own Julia process, with its log under `QUAST_OUT/benchmarks/`; the primitive the launchers call. | `bash scripts/run_one.sh <case> <level> <tstop> <threads>` |
| `run_annulus_demo.sh` | Runs the earlier isoviscous annulus AMR demonstration (QuaST leg, then render) and leaves the clip under `QUAST_OUT/annulus_demo/`. | `bash scripts/run_annulus_demo.sh` |
| `run_annulus_realistic_demo.sh` | Rebuilds the tracked realistic annulus figure: the QuaST leg, the printed ASPECT/Docker commands, and the render. | `bash scripts/run_annulus_realistic_demo.sh [quast|aspect|render|all]` |
| `annulus_video.py` | Two-row annulus QuaST-vs-ASPECT renderer (mp4, GIF, poster, JSON sidecar); `--amr --style reference` draws the tracked figure's layout. | `python3 scripts/annulus_video.py --help` |
| `annulus_realistic_video.py` | Renders the tracked annulus figure from the QuaST state stream and the ASPECT VTUs, with `--check` tables and a JSON sidecar. | `python3 scripts/annulus_realistic_video.py --help` |
| `annulus_demo_sidecar.py` | Builds the earlier clip's JSON sidecar from the QuaST log, the frame stream and the ASPECT outputs. | `python3 scripts/annulus_demo_sidecar.py --help` |
| `live_render.py` | Renders new frames to PNG and a self-refreshing page with Nu and Vrms panels. | `python3 scripts/live_render.py --help` |
| `three_row_video.py` | Stacks runs of one case into a labelled comparison video. | `python3 scripts/three_row_video.py --help` |

## Environment and portability

The launchers are Bash scripts and take their paths from the environment:

| Variable | Default | What it sets |
|---|---|---|
| `QUAST_ROOT` | the repository the script lives in | the checkout to run from |
| `QUAST_JULIA` | `julia` from `PATH` | the Julia executable |
| `QUAST_OUT` | `$QUAST_ROOT/out_julia` | the run-output root |
| `QUAST_PY` / `PY` | `python3` from `PATH` | Python 3 interpreter for renderers and `watchdog_case.sh` |

```bash
QUAST_ROOT=/path/to/QuaST QUAST_JULIA=/path/to/julia QUAST_OUT=/scratch/quast \
  bash scripts/run_one.sh 1a 3 0.2 8
```

`run_benchmarks.sh`, `run_parallel.sh`, `run_case.sh`, `queue_level.sh` and
`queue_after_session.sh` need `tmux`; the recorded runs used Ubuntu 24.04.5 under
WSL2. `watchdog_case.sh` inspects `/proc` and is Linux-only. Python 3 is needed
for the renderers, with numpy, matplotlib and Pillow; reading ASPECT's VTU
frames additionally needs scipy and meshio. `watchdog_case.sh` reads `PY` or
`QUAST_PY` (Python with `h5py`; default `python3`), and `run_annulus_realistic_demo.sh`
uses the same `PY`/`QUAST_PY` convention (default `python3`). The video tools
read `QUAST_FFMPEG` or fall back to `ffmpeg` on `PATH`, an `imageio_ffmpeg`
install, or an explicit `--ffmpeg PATH`. The ASPECT arms of the two annulus
demonstrations need Docker on the host: `run_annulus_realistic_demo.sh aspect`
prints the two commands, while `run_annulus_demo.sh` renders from ASPECT frames
produced separately (see `aspect_runs/annulus_demo/README.md`).

Memory: a wall-refined case with several thousand leaves can peak above 15 GB
once the direct factorisation fills in, so run such cases one at a time;
`ps -o rss= -p <pid>` is a better guide than the leaf count.

## Reproducing the tracked figure

The tracked figure is
[docs/assets/quast_vs_aspect_annulus_demo.gif](../docs/assets/quast_vs_aspect_annulus_demo.gif),
with its provenance in the matching `.json` sidecar; the README caption states
the card and the caveats. It is the realistic 2.5 × 1 mantle card on the closed
2-D annulus, run by QuaST and by ASPECT on their own adaptive meshes.

```bash
bash scripts/run_annulus_realistic_demo.sh quast    # QuaST leg; about 6.6 h on 8 threads
bash scripts/run_annulus_realistic_demo.sh aspect   # prints the ASPECT/Docker commands
bash scripts/run_annulus_realistic_demo.sh render   # writes the GIF, poster, mp4 and sidecar
```

The QuaST leg uses the production `theta`/`refine_frac = 0.2` AMR with the
cap-aware max-level fallback, a 30 000-leaf budget, the direct solve and a
checkpoint every 100 steps; `ANN_REAL_RESTART` resumes it. The ASPECT leg uses
the pinned image
`gassmoeller/aspect@sha256:e91937f39770efbc478699a62f41a1390644d40aec5d81b347cacbc4dae98cac`
and is run from the Windows host, following
[aspect_runs/annulus_realistic_demo/README.md](../aspect_runs/annulus_realistic_demo/README.md).
The render stage reads the finished ASPECT output directory (`ASPECT_OUT`) and
writes under `$QUAST_OUT/annulus_realistic/render/`.

The earlier isoviscous clip is reproduced by `bash scripts/run_annulus_demo.sh`;
it is not the tracked figure.

## Internal/campaign scripts

One-offs and probes from the recording campaigns. They encode that machine's
tmux and memory setup, are kept for provenance, and are not a supported
reproduction path.

| Script | What it is |
|---|---|
| `run_parallel.sh` | Starts the five Blankenbach cases at one level, one tmux session each. |
| `run_case.sh` | Starts one case at a level in its own tmux session. |
| `queue_level.sh` | Queues a finer-level run behind the same case's coarser run. |
| `queue_after_session.sh` | Starts a case once an unrelated tmux session has finished, for runs that share a memory budget. |
| `watchdog_case.sh` | Restarts the long realistic-case spin-up after a crash, with checkpoint-freshness checks and an instance lock. |
| `list_files.jl` | Regenerates the local, untracked index of every file and its first descriptive line; do not hand-edit the generated table. |
| `eta_panel.py` | Shared log10-viscosity image helper used by the annulus renderers. |
| `probe_fallback_memory.jl` | Probe the MG-to-direct fallback memory attribution. |
| `probe_rss_growth.jl` | Probe retained-vs-garbage RSS growth. |
| `measure_mg_memory.jl` | Measure per-level MG hierarchy memory. |
