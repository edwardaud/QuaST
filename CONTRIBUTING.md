# Contributing

QuaST is a research solver for two-dimensional mantle convection. Changes that
make it faster, more accurate or easier to check are welcome. The commands below
are exact and run from the repository root; the records they point at are the
ones the suite and the CI workflow use.

## Set up

The recorded runs use Julia 1.12.7; `Project.toml` admits Julia 1.10 and later.

```bash
git clone git@github.com:edwardaud/QuaST.git
cd QuaST
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. -e 'using QuaST'
```

`Pkg.instantiate()` installs the versions pinned in `Manifest.toml` and
downloads the HDF5 binaries; on a clean depot it takes five to ten minutes and
under 2 GB. The second command precompiles the package.

## Run the checks

One gate in its own process, or several gates in one process:

```bash
julia --project=. test/run_gates.jl t_g229_default_balanced.jl
julia --project=. test/run_gates.jl t_g229_default_balanced.jl t_g136_box_aspect.jl
```

The full suite:

```bash
julia --project=. --threads=8 test/runtests.jl
```

The suite has 222 gate files. Its canonical record — the latest recorded totals,
date, wall time, thread count, the two documented `broken` entries and the
untracked log path — is [test/README.md](test/README.md); link that page rather
than keeping a second record. Quoted from it, the last recorded full-suite run
reported 147 362 passed, 0 failed and 2 broken. Any failure is a regression.

The documentation and API checks:

```bash
julia --project=. scripts/check_docs.jl
julia --project=. scripts/check_api.jl
julia --project=. scripts/check_counts.jl
julia --project=. scripts/check_manifest.jl
```

`check_docs.jl` runs in CI and prints `docs: ok` when the Markdown layout is
valid. `check_api.jl` checks the tiered public API boundary (`QuaST.API_TIERS`
and `QuaST.PUBLIC_QUALIFIED_SYMBOLS`), 100% public docstring coverage, `@ref`
and encoding hygiene, Julia 1.10 parse compatibility, and `docs/api.md`
freshness (`--write` regenerates `docs/api.md`). `check_counts.jl` checks the
gate count and the recorded suite totals in `test/README.md` against the tree
and against this page, so edit the two together. `check_manifest.jl` verifies
the archived benchmark logs under `benchmarks/results/logs/` against their size
and SHA-256 manifest; run it after touching those logs or checking the
repository out with different line endings.

CI does not run on every push: `.github/workflows/gates.yml` is manual dispatch
only. Start it from the Actions tab, or with `gh workflow run gates`. The gate
job runs at four threads with a 90-minute timeout; the suite takes about 35
minutes at eight threads on the recording machine.

## House rules

1. **Timing claims are same-session A/B.** Absolute seconds move 5 to 12 percent
   between sessions, so report the ratio measured on one machine in one session.
   Build the baseline with `git archive HEAD`, copy `Manifest.toml` into it and
   run the same script and checkpoint against both projects.
2. **A code move is verified bitwise.** A change that only moves or renames code
   must reproduce the pinned states bit for bit. The suite enforces this in its
   A/B gates (for example G190, G202, G213, G217, G268 and G290), and the
   nine-array box state dump — `theta`, `ux`, `uz`, `pv`, `hist`, `leaves`,
   `txx`, `tyy`, `txy` — is archived with its per-array SHA-256 values in
   [benchmarks/results/dump_state-hashes_p2.md](benchmarks/results/dump_state-hashes_p2.md).
   Compare raw IEEE bits (`reinterpret(UInt64, x)`), not `==`, because `==`
   accepts `-0.0` for `0.0`. A change that moves a pinned number is a behaviour
   change, not a code move: re-baseline it and record it in `CHANGELOG.md`.
3. **Restart-guard and card schema contracts are behavioural.** G245, G252,
   G257 and G263 invoke `QuaST._run_config` / `QuaST._restart_guard` directly
   (including `fieldnames(Params)` exhaustiveness against
   `_RESTART_PHYSICS_KEYS`), and G228, G241, G255, G256 and G257 include
   `examples/case_realistic_2d.jl` and `examples/calib_realistic_2d.jl` in
   isolated modules to test `card_config`, `make_params`, `driver_kwargs` and
   `format_card_header` at runtime. Any new `Params` field must be wired into
   `_run_config` and `_RESTART_PHYSICS_KEYS` in the same commit.
4. **The Maxwell update is pinned by `PHYSICS_REVISION` and behavioural golden
   contracts.** G252 verifies `PHYSICS_REVISION_LOG` and exercises
   `_advance_maxwell_stress!` (deviatoric `tr/3` projection and Jaumann
   co-rotation with explicit physics-mutant discrimination),
   `maxwell_force_stress`, and `_ve_soften_eta_factory` at runtime rather than
   hashing raw file bytes. A behaviour edit to the Maxwell equations must bump
   `PHYSICS_REVISION`, append a dated entry to `PHYSICS_REVISION_LOG`, and
   update G252's golden contract in the same commit; benign comment or docstring
   edits do not require a hash refresh.
5. **A default flip is staged and re-baselined.** Pin the dependents, flip the
   default, run the full suite twice, re-baseline the canonical baselines, then
   record the flip in `CHANGELOG.md`.
6. **A commit names its pathspec.** Use `git add -- path` and `git commit --
   path`, one file or directory per commit. Shared checkouts carry untracked run
   data, and `git add -A` can sweep another process's work.

## Where things live

| Path | What is there |
|---|---|
| `src/` | The single `QuaST` module: 113 Julia files and 33 098 lines in eight folders over six layers; `src/QuaST.jl` fixes the include order and the exports. The layer rules and the time-step path are in [docs/architecture.md](docs/architecture.md). |
| `test/` | The 220 gate files and the two runners; [test/README.md](test/README.md) is the canonical suite record. |
| `scripts/` | Documentation and API checks, benchmark campaign launchers and figure renderers; [scripts/README.md](scripts/README.md). |
| `benchmarks/` | Performance instruments and archived provenance records; [benchmarks/README.md](benchmarks/README.md). |
| `examples/` | Runnable cards and demonstration entry points; [examples/README.md](examples/README.md). |
| `docs/` | User pages in `en/` and `zh/`, the generated [Public API Reference](docs/api.md), the architecture page, and the code and data availability statement under `paper/`; [docs/README.md](docs/README.md). |
| `aspect_runs/` | ASPECT input cards, plugins and analysis scripts for the cross-code comparison; the plugins are GPL-2.0-or-later. |
| `out_julia/` | Untracked run outputs and checkpoints. Set `CASE_OUT` to keep each run elsewhere. |

## Versioning and deprecation

The project follows semantic versioning and is in the 0.x series, so a minor
release may change the public surface: the exported names of `QuaST`, the
qualified public bindings in `QuaST.PUBLIC_QUALIFIED_SYMBOLS`, and the
`CASE_*` knobs of the driver. Every exported symbol is classified into one of
five stability tiers in `QuaST.API_TIERS` (`:core`, `:geometry_physics`,
`:advanced`, `:diagnostics_state`, `:legacy_deprecated`; see
[docs/api.md](docs/api.md)):

- **`:core` and `:geometry_physics`** are the primary stable library surface in
  `0.2.x`; breaking changes require a minor release and a `CHANGELOG.md` entry.
- **`:advanced`** exposes lower-level assembly, operator, AMR and cache helpers
  for extensions and verification.
- **`:diagnostics_state`** holds constants, caches and process-global diagnostic
  `Ref`s (read-only after calls; not thread-safe across concurrent solves).
- **`:legacy_deprecated`** holds verification-only legacy entries and names
  deprecated in `0.2.x`.
- **Qualified `public` bindings** (`QuaST.PUBLIC_QUALIFIED_SYMBOLS`, declared
  `public` on Julia 1.11+ via Julia 1.10-safe `Expr(:public, ...)`) are part of
  the documented qualified API (`QuaST.<name>`) without polluting `using QuaST`.
  All other module bindings are internal and may change without notice.

A change that moves a bitwise-pinned trajectory
is a minor release even when it is a fix. `CHANGELOG.md` is the record; every
user-visible change of the next release is written there under `Added`,
`Changed`, `Deprecated`, `Removed` or `Fixed`, with the replacement named for
anything removed. Whenever exports or public docstrings change, regenerate
`docs/api.md` with `julia --project=. scripts/check_api.jl --write` and verify
`scripts/check_api.jl` and gate `G298` pass.

Deprecation keeps the old name working and notes the replacement under
`Deprecated` for at least one minor release before removal. A break that cannot
be kept working — a changed default that a checkpoint guard compares, for
example — is recorded under `Changed` and called out in the release notes. The
gate suite pins the current behaviour, so a planned break includes the gate
re-baselines in the same commit. On-disk HDF5 checkpoint containers follow
additive schema evolution under `CHECKPOINT_FORMAT_VERSION`
([src/io/README.md](src/io/README.md)): keep legacy unversioned (v1) files
readable, bump `CHECKPOINT_FORMAT_VERSION` only for container-schema changes
(separately from `PHYSICS_REVISION`), and refuse unknown future versions loudly.
The current version is 0.2.0; the release and
DOI state is recorded in
[docs/paper/availability.md](docs/paper/availability.md).

## Report a bug

Include:

- the Julia version (`julia --version`) and the thread count (`--threads=N`);
- the gate file, or the example or benchmark script, with its mode or arguments;
- the exact command you ran;
- the last lines of the log, or the testset summary and stack trace.

State any `CASE_*` knob that differs from its default, because the restart guard
and most bitwise pins depend on them. The issue form
`.github/ISSUE_TEMPLATE/bug_report.yml` asks for the same fields. Suspected
security issues are reported through [SECURITY.md](SECURITY.md), not through
this form.
