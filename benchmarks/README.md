# Benchmarks

Performance instruments and archived provenance records. The `*.jl` files at
this level time the solver on production checkpoints or on generated uniform
trees and print their own tables or one `RESULT key=value` line. The `results/`
directory holds one record per number quoted in the documentation or in a paper;
its convention, file-naming scheme, template and record index are in
[results/README.md](results/README.md).

## What a record contains

Every `results/*.md` record covers one number, or one tight group of numbers from
the same run, and answers the same fields:

- **Quantity** — the number and what it is.
- **Command** — the exact command line, with the path variables shown when set.
- **Input card or fixture** — the tracked file and its SHA-256, or the generator
  and seed for a generated card.
- **Resolution** — level, leaf count and reported DOF count.
- **Solver path** — `linear=:direct` or `:mg`, and any `CASE_*` knob that differs
  from the card default.
- **Wall clock** — the measured time and the Julia thread count.
- **Environment** — Julia version, `Manifest.toml` hash, OS, CPU and RAM.
- **Log** — file name, SHA-256 and size; the log text itself when it is small,
  otherwise a citation of the release deposit that will hold it, by DOI and
  SHA-256, once the deposit exists.
- **Status** — `verified`, `unverified`, `stale` or `superseded`, with the reason
  for anything but `verified`.
- **Recorded** — the date the record was written and the commit the run used.

A record may say `unverified` or `stale` and give the reason; it may not carry a
number that no run produced. Records are small text files: a raw log that does
not fit under the size convention is not committed here and is archived with the
release deposit, once one exists.

## Index

| Instrument | What it measures | Entry point |
|---|---|---|
| `results/` | Provenance records, one per quoted number; index, roll-up (`summary.md`, `summary.csv`) and log manifest in [results/README.md](results/README.md). | see that page |
| `bench_auto_crossover.jl` | Same-session A/B of the direct and matrix-free multigrid paths over the selector's state classes: uniform `L2`–`L6`, the blob tree and trajectory, `mid`, `F` and `P1`. | `julia --project=. --threads=8 benchmarks/bench_auto_crossover.jl <state>...` |
| `bench_bfbt_leafdiag.jl` | The BFBT weight built two ways, the pressure block and one FGMRES solve with each, compared against the equilibrated direct solve. | `julia --project=. --threads=8 benchmarks/bench_bfbt_leafdiag.jl <F|P1>` |
| `bench_card_mg_tol.jl` | The realistic card's solver at `mg_tol` 1e-10, 1e-8, 1e-6 and 1e-5: iterations, true residual, warm solve time, auto decision and the error against the 1e-10 and direct runs. | `julia --project=. --threads=8 benchmarks/bench_card_mg_tol.jl <F|P1|C> [reps]` |
| `bench_direct_vs_mg.jl` | Direct against matrix-free multigrid in one process: assembly, setup, factorisation, iteration, cold and warm solves, peak resident memory. | `julia --project=. --threads=8 benchmarks/bench_direct_vs_mg.jl <F|P1> [reps]` |
| `bench_mg_apply.jl` | Per-level timing of the matrix-free velocity apply `Cu' K (Cu v)`, its phases, per-leaf and per-dof costs, allocations, the V-cycle and a bandwidth calibration. | `STATE=F julia --project=. --threads=8 benchmarks/bench_mg_apply.jl` |
| `bench_mg_defaults.jl` | Cost and accuracy of the matrix-free multigrid default variants: coarsening factor 1.0 against 2.0, and `:auto`, `:taper` and `:uniform` smoothing. | `julia --project=. --threads=1 benchmarks/bench_mg_defaults.jl <case> <variant> [reps]` |
| `bench_mg_forks.jl` | Fork and join accounting for the per-call and consolidated V-cycles, per-level timings, and with `BENCH_SOLVE=1` the warm step and full solve for both paths. | `BENCH_CASE=F BENCH_THR=8 julia --project=. --threads=8 benchmarks/bench_mg_forks.jl` |
| `bench_mg_level_cache.jl` | Rebuilding against reusing the per-level hierarchy cache over a 30-step AMR trajectory, with the end-to-end step and a bitwise state comparison. | `BENCH_CASE=F julia --project=. --threads=8 benchmarks/bench_mg_level_cache.jl` |
| `bench_mg_reduced_assembly.jl` | Setup and solve cost of the matrix-free path before and after the reduced assembly; `BENCH_NEW=0` runs the same script against the pre-change tree. | `BENCH_CASE=F BENCH_THR=1 BENCH_NEW=1 julia --project=. --threads=1 benchmarks/bench_mg_reduced_assembly.jl` |
| `bench_mg_slice.jl` | Cache and working-set measurement for the cache-blocked leaf kernel: cache sizes, live bytes, per-level kernel times, a flushed-cache control and a bandwidth calibration. | `STATE=F julia --project=. --threads=1 benchmarks/bench_mg_slice.jl` |
| `bench_s1_solve.jl` | The two `chol(S1)` triangular solves in the w-BFBT pressure block: setup split, hot, allocating and flushed solves, multi-right-hand-side fits, alternate factorisation kernels and the structure of `F1`. | `julia --project=. --threads=8 benchmarks/bench_s1_solve.jl <F|P1>` |
| `profile_mg_current.jl` | One warm matrix-free multigrid solve split into assembly, hierarchy build, w-BFBT build, FGMRES iteration and per-iteration components, with the true-residual history. | `MG_PROFILE_CASE=F julia --project=. --threads=8 benchmarks/profile_mg_current.jl` |
| `profile_mg_vcycle.jl` | Component-level profile of one V-cycle and one full `linear=:mg` saddle solve on the `F` state, with the replica loops checked bitwise against the production functions. | `julia --project=. --threads=8 benchmarks/profile_mg_vcycle.jl` |

## Running a benchmark

Run from the repository root with the project instantiated:

```bash
julia --project=. --threads=8 benchmarks/bench_direct_vs_mg.jl F
```

`--threads=N` is the Julia process; a solver thread count may be derived from it
or set by an environment override (`BENCH_THR`, `MG_BENCH_THR`, `MG_PROFILE_THR`)
where the script exposes one, and every result line states the thread count it
ran with. Treat a performance claim as a same-session A/B: absolute seconds move
5 to 12 percent between sessions, so run both arms in one process or one session
and quote the ratio.

Most instruments read a production checkpoint that is not tracked. The recorded
states are `F` (`out_julia/_s7/case/pre_step6131.h5`), `P1`
(`out_julia/s340/ab_none/resume.h5`) and the blob frames under
`out_julia/fresh_blob_kelly_1024/`; the uniform trees (`l5`, `l6`, `L2`–`L6`) are
generated by the instruments. A checkout without those files can generate its own
state with `examples/case_realistic_2d.jl`, or use the environment override the
script header lists (`BENCH_CKPT`, `MG_PROFILE_CKPT`, `CKPT`). Each script that
reads a checkpoint copies it to a temporary directory, opens it read-only and
writes nothing into the repository.

## Provenance

`benchmarks/results/` is the repository-side answer to the requirement that
every reported number has a traceable run. The records are released with the
code under CC0-1.0 (see [NOTICE](../NOTICE)); they are measured data, not
software. `results/logs/` holds the compact committed logs and
`logs/MANIFEST.txt` lists each one with its byte size and SHA-256;
`julia --project=. scripts/check_manifest.jl` verifies them after a checkout or a
line-ending change.

The benchmark numbers in the documentation link to the record that produced
them; link to the record rather than copying its number into prose, and keep the
recorded numbers untouched when editing a page. The campaign entry points are
`scripts/run_benchmarks.sh` for the validation runs,
`examples/benchmark_cases.jl` for one benchmark case and
`examples/annulus_benchmark.jl` for the 2-D annulus. The ASPECT side of the
cross-code records is run from the pinned Docker image cited in each record and
is not redistributed here; the cards, plugins and measured costs are under
`aspect_runs/`.
