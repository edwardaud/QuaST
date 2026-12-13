# Code and data availability

This page is the repository-side code and data availability statement for a
manuscript that uses QuaST. It records the release facts, the licence split and
the benchmark provenance, and it carries one reusable statement per journal
policy (Nature Portfolio, Royal Society, GMD/Copernicus and AGU/JGR). Replace
every angle-bracketed placeholder before submission: until then the placeholders
are not citations.

## Status

The package version is **0.2.0**. The annotated tag `v0.2.0` exists on the
release commit (tagged 2026-11-26), but **no archived deposit has been made and
no DOI has been minted**. There is no Zenodo record for this version yet, and
the DOI strings on this page are placeholders.

| Placeholder | Replaced with | Where it appears |
|---|---|---|
| `<ZENODO-DOI>` | the version DOI that Zenodo mints for the `v0.2.0` release, for example `10.5281/zenodo.12345678` | every statement below; the commented `identifiers` block of [CITATION.cff](../../CITATION.cff) |
| `<CONCEPT-DOI>` | the Zenodo concept DOI that resolves to the newest release | statements that cite the "all versions" DOI |
| `<RELEASE-COMMIT>` | the full SHA of the commit the `v0.2.0` tag points at (`git rev-list -n1 v0.2.0`) | statements that quote a commit |

Until the DOI is minted, cite the repository URL and the commit you ran; see
[Citations](#citations). The steps that turn the placeholders into a real
deposit are in [Depositing the release](#depositing-the-release). The earlier
0.1.0 series is recorded in [CHANGELOG.md](../../CHANGELOG.md); this page
describes 0.2.0 only.

## Code

Development and all history live at
<https://github.com/edwardaud/QuaST>. The package is a Julia project at the
repository root; the version in [Project.toml](../../Project.toml) and
[CITATION.cff](../../CITATION.cff) is **0.2.0**.

```bash
git clone https://github.com/edwardaud/QuaST.git
cd QuaST
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. -e 'using QuaST'
```

`Pkg.instantiate()` installs the package set pinned by the committed
`Manifest.toml` and downloads the HDF5 binaries. `Project.toml` admits Julia
1.10 and later; the recorded runs used Julia 1.12.7 (the `julia_version` of the
committed manifest). The source is one module of 211 Julia files and 62 079
lines in six layers; the layer rules, include order and time-step path are in
the [architecture page](../architecture.md). The package has one external
dependency, HDF5.jl, pinned by `Project.toml` and the manifest.

The recorded runs used Ubuntu 24.04.5 (WSL2), Julia 1.12.7 with 8 threads and
25 GB of shared memory on a 13th Gen Intel Core i5-13490F. No container image
is shipped: the environment is the Julia version, the manifest and the thread
count. The ASPECT side of the cross-code comparison used the pinned image
`gassmoeller/aspect@sha256:e91937f39770efbc478699a62f41a1390644d40aec5d81b347cacbc4dae98cac`;
the image is not redistributed here, and the cards, plugins and measured costs
are under `aspect_runs/`.

## Data

The tracked data are:

- the initial-condition fields under [`examples/data/`](../../examples/data/README.md),
  published under CC0-1.0 (see [Licence](#licence));
- the benchmark provenance records and compact logs under
  [`benchmarks/results/`](../../benchmarks/results/README.md), CC0-1.0;
- the tracked figures under `docs/assets/`, with the annulus figure's JSON
  sidecar, which are part of the documentation.

Run outputs are not tracked: checkpoints (HDF5), frame streams, `history.csv`
files and full raw logs are produced by a run, are listed in `.gitignore`, and
are not part of the release. This is deliberate — the raw outputs are large and
regenerable — but no reported number depends on an untracked file alone: each
number's record carries the command, the input card and its SHA-256, the
resolution, the environment and the log's SHA-256, and the compact log itself
where it fits under the record convention. The data are available without
restriction; nothing is available only on request.

## Benchmark provenance

`benchmarks/results/` holds a provenance record for each number in the steady,
annulus and ASPECT tables.  The Tosi 5a, blob cross-code and realistic
same-state rows are single-run comparisons without a tracked record; the
validation page marks those exceptions explicitly. The records follow the convention in
[benchmarks/results/README.md](../../benchmarks/results/README.md): quantity,
exact command, input card and fixture hash, resolution, solver path, wall clock
and thread count, environment, log name/hash/size, status and the date and
commit that produced it. A record may say `unverified`, `stale` or `superseded`
with the reason, but it may not carry a number no run produced.

The compact logs are tracked under `benchmarks/results/logs/`, and
[`logs/MANIFEST.txt`](../../benchmarks/results/logs/MANIFEST.txt) lists each
one with its byte size and SHA-256; `scripts/check_manifest.jl` verifies the
manifest. The roll-up of the campaign is `benchmarks/results/summary.md` and
`summary.csv`, with the observed orders, Richardson values and GCIs. The
campaign entry points are `scripts/run_benchmarks.sh`,
`examples/benchmark_cases.jl`, `examples/annulus_benchmark.jl`,
`examples/benchmark_external.jl` and `examples/benchmark_modern.jl`; the ASPECT
cross-code records cite the pinned image digest as their environment. Raw
ASPECT logs and statistics are multi-megabyte, so each record archives a compact
excerpt plus the SHA-256 and size of the full file rather than shipping it.

## Licence

The repository has a per-directory licence split; [NOTICE](../../NOTICE) is the
authoritative summary.

- **MIT.** The Julia package and its documentation: `src/`, `test/`,
  `Project.toml`, `Manifest.toml`, the documentation, the scripts, the benchmark
  instruments, the examples other than the data files, and the ASPECT cards and
  analysis scripts under `aspect_runs/`. The full text is in
  [LICENSE](../../LICENSE).
- **GPL-2.0-or-later.** The ASPECT material-model plugins
  `aspect_runs/realistic/realistic_composite.cc` and
  `aspect_runs/annulus_demo/VoT.cc` (with their `CMakeLists.txt`), because they
  include ASPECT headers and link against ASPECT, which is GPL-2.0-or-later. The
  licence text is in [aspect_runs/realistic/LICENSE](../../aspect_runs/realistic/LICENSE)
  and [aspect_runs/annulus_demo/LICENSE](../../aspect_runs/annulus_demo/LICENSE).
  ASPECT itself is not distributed with QuaST.
- **CC0-1.0.** The initial-condition fields in `examples/data/` and the
  measured benchmark provenance records in `benchmarks/results/`. The licence
  text is in [examples/data/LICENSE](../../examples/data/LICENSE).

Third-party Julia dependencies are not vendored; they carry their own licences
through the package manager.

## Depositing the release

The release is **not** archived yet. When it is deposited, the order is fixed:
the tag must exist before the release, and the release must exist before the
DOI. The owner keeps the private release checklist; the public steps are:

1. Confirm that the release commit is the one the annotated tag `v0.2.0`
   already points at. Do not move a published tag.
2. In Zenodo, sign in with GitHub and enable the `edwardaud/QuaST` repository
   under Settings → GitHub, so a published GitHub release is archived
   automatically.
3. On GitHub, create the release `QuaST v0.2.0` from the tag, with the release
   notes curated from `CHANGELOG.md`, and publish it.
4. Zenodo will ingest the release within a few minutes and mint a version DOI
   and a concept DOI. Record both.
5. Replace `<ZENODO-DOI>`, `<CONCEPT-DOI>` and `<RELEASE-COMMIT>` on this page,
   uncomment the `identifiers` block in [CITATION.cff](../../CITATION.cff) and
   put the version DOI in it, update the citation entries and any badge, and
   commit the metadata change as a follow-up.
6. Decide on the run data: the compact logs under `benchmarks/results/logs/`
   are tracked with the release, while the full raw logs and the untracked run
   outputs would need a separate deposit with its own DOI if they are to be
   archived. Record that decision here.

After steps 4–5 the statements below are true; before that they are not. The
repository alone is a development site and is not the archival record.

## Reusable statements

Replace every placeholder before use, and use these only once the deposit
exists. Each statement is written for the journal's own section.

### Nature Portfolio

Used as the separate **Code availability** statement that follows the data
availability statement and precedes the references. Nature Portfolio also
requires the code to be deposited in a DOI-minting repository and cited in the
reference list.

```text
Code availability. QuaST v0.2.0 (commit <RELEASE-COMMIT>), an open-source
spectral-element solver for two-dimensional mantle convection, is available at
https://github.com/edwardaud/QuaST; the exact version used for all results in
this paper is archived in Zenodo under DOI <ZENODO-DOI>. The main package is
released under the MIT licence; the ASPECT material-model plugins under
aspect_runs/ are released under GPL-2.0-or-later because they are derived from
ASPECT; the initial-condition data and the benchmark provenance records are
released under CC0-1.0. No registration, request or restriction is involved. The
code was run with Julia 1.12.7, 8 threads and 25 GB of shared memory, with the
environment pinned by the committed Manifest.toml. Every reported number has a
provenance record (command, input card, resolution, wall clock, environment and
raw log) under benchmarks/results/ in the repository and in the archived
release. The archive is cited in the reference list as ref. <N>.
```

### Royal Society

Used as the **Data accessibility** statement. The Society requires the
repository and the DOI in the reference list, an open licence, and read-me
material that describes the files and the data columns; the statement points at
the pages that carry the read-me.

```text
Data accessibility. The code and the data supporting this article are publicly
available at https://github.com/edwardaud/QuaST. The exact version used for all
results is QuaST v0.2.0 (commit <RELEASE-COMMIT>), archived under DOI
<ZENODO-DOI> (<CONCEPT-DOI> resolves to the newest release), and this DOI is
given in the reference list. The code is released under the MIT licence, except
the ASPECT material-model plugins under aspect_runs/, which are
GPL-2.0-or-later because they are derived from ASPECT; the initial-condition
data in examples/data/ and the benchmark provenance records are released under
CC0-1.0. The read-me material is the repository README files,
docs/en/reference-equations.md, and docs/en/reference-config.md, which describe
every output file and every column of history.csv; all reported quantities are
nondimensional and the nondimensionalisation is stated in
docs/en/reference-equations.md. The calculations used Julia
1.12.7 with 8 threads and 25 GB of shared memory under Ubuntu 24.04, with the
environment pinned by the committed Manifest.toml. For each number reported in
the article, benchmarks/results/ records the command, the input card, the
resolution, the wall clock, the environment and the log file. The code and data
are available without restriction from the date of submission; nothing is
available only on request.
```

### GMD (Copernicus)

Used as the **Code and data availability** section that GMD requires at the end
of the paper, before the Acknowledgements. Copernicus requires a persistent
archive of the precise version and states that GitHub is not an archive; the
statement therefore names Zenodo as the archive and GitHub as the development
version, and covers source, manual, configuration, input data and every
run-control script.

```text
Code and data availability. The exact version of QuaST used to produce the
results in this paper is v0.2.0 (commit <RELEASE-COMMIT>), archived on Zenodo
under DOI <ZENODO-DOI>; <CONCEPT-DOI> resolves to the newest release. The model
is developed at https://github.com/edwardaud/QuaST. The licence of the code is
the MIT licence, except the ASPECT material-model plugins under aspect_runs/,
which are GPL-2.0-or-later as a derivative work of ASPECT; the input data in
examples/data/ and the benchmark provenance records are released under
CC0-1.0. The archive contains the complete model source, the documentation
(docs/en and docs/zh), the configuration and boundary-condition cards, the
input data, and the run-control and post-processing scripts for every result in
the paper: scripts/run_benchmarks.sh launches the benchmark campaign,
examples/benchmark_cases.jl is the per-case entry point,
examples/annulus_benchmark.jl runs the annulus benchmark, and benchmarks/results/
gives, for each reported number, the command, the input card, the resolution,
the wall clock, the environment and the log file. The scripts take the
repository root, the Julia executable and the output root from the environment
variables QUAST_ROOT, QUAST_JULIA and QUAST_OUT, so the campaign runs from a
clone at any path; see scripts/README.md. The calculations used Julia 1.12.7
with 8 threads and 25 GB of shared memory under Ubuntu 24.04, with the
environment pinned by the committed Manifest.toml. The archive is cited in the
reference list as ref. <N>.
```

### AGU / JGR

Used in the **Open Research** section, which AGU splits into a Data
Availability Statement and a Software Availability Statement, each backed by a
reference-list citation with a DOI.

```text
Data Availability Statement. The initial-condition data and the benchmark
provenance records behind the figures of this paper are available under
CC0-1.0 in the archived release of QuaST v0.2.0, Zenodo DOI <ZENODO-DOI>
(<CONCEPT-DOI> resolves to the newest release), and in the repository
https://github.com/edwardaud/QuaST; the archived DOI is given in the reference
list. The tracked input data are in examples/data/ and the per-number records
(command, input card, resolution, wall clock, environment and log file) are in
benchmarks/results/. No data are available only on request.

Software Availability Statement. QuaST v0.2.0 (commit <RELEASE-COMMIT>), the
spectral-element solver used for all simulations, is available at
https://github.com/edwardaud/QuaST and is archived in Zenodo under DOI
<ZENODO-DOI>, cited in the reference list. The main package is MIT-licensed;
the ASPECT material-model plugins under aspect_runs/ are GPL-2.0-or-later
because they are derived from ASPECT. The simulations were run with Julia
1.12.7, 8 threads and 25 GB of shared memory, with the environment pinned by
the committed Manifest.toml. Per-number provenance records are in
benchmarks/results/ of the repository and of the archived release. The software
is available without restriction from the date of submission.
```

## Citations

Until the DOI is minted, cite the repository and the commit you ran:

```text
edwardaud (2026). QuaST: a quadtree spectral-element solver for two-dimensional
mantle convection (v0.2.0, commit <RELEASE-COMMIT>). GitHub.
https://github.com/edwardaud/QuaST
```

Once the release is deposited, cite the software as:

```text
edwardaud (2026). QuaST: a quadtree spectral-element solver for two-dimensional
mantle convection (v0.2.0). Zenodo. https://doi.org/<ZENODO-DOI>
```

and the data as:

```text
edwardaud (2026). QuaST v0.2.0 example data and benchmark provenance records
(CC0-1.0). Zenodo. https://doi.org/<ZENODO-DOI>
```

[CITATION.cff](../../CITATION.cff) is the machine-readable form of the same
metadata: the title, the author alias `edwardaud`, version `0.2.0`, the release
date 2026-11-26 and the MIT licence. Its `identifiers` block is commented out
until the DOI is minted.

The scientific benchmarks keep their own citations: Blankenbach et al. (1989)
for the steady cases, Tosi et al. (2015) for the temperature-dependent-viscosity
cases, Davies et al. (2022) for the 2-D annulus, and the ASPECT documentation
for the cross-code comparison. Cite the original benchmark paper alongside this
repository whenever a benchmark number is quoted. The repository's
[CHANGELOG.md](../../CHANGELOG.md) records the release history and
[CONTRIBUTING.md](../../CONTRIBUTING.md) the versioning policy.
