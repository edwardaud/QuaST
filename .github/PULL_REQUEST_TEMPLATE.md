## What changed

<!-- One or two sentences, with the part of the tree it touches. -->

## Checklist

- [ ] **Tests.** Name the gates that pin the changed area, with the command and result; a behaviour change also runs the full suite. The one committed record of a full-suite run is `test/README.md`, so no other count is quoted.
- [ ] **Docs.** Update the page that owns the fact, not a second copy of it; run `julia --project=. scripts/check_docs.jl`, and `julia --project=. scripts/check_counts.jl` when a counted surface moved.
- [ ] **Bitwise anchors.** A change that only moves or renames code reproduces the archived nine-array state dump (`benchmarks/results/dump_state-hashes_p2.md`) and the A/B bitwise gates unchanged; a change that moves a pinned number is a behaviour change, so it is re-baselined and recorded in `CHANGELOG.md`.
- [ ] **Version.** The change is recorded under `Unreleased` in `CHANGELOG.md`. The package version is 0.2.0; the `v0.2.0` tag exists, but there is no archived deposit and no DOI, so the DOI strings in `docs/paper/availability.md` remain placeholders. Version bumps and DOI changes are release work, not part of this change.
