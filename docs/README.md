# Documentation

This page is the map of the documentation. It is organized by what you are
trying to do, not by file tree: start with the entry page, then choose the user
guide, validation, examples, reference or contributing path. The five user
pages exist in English (`en/`) and Chinese (`zh/`); the two language landings
list the same five subjects with the same structure, and the root README files
are separate documents with the same facts and links.

## Where to start

| You want to… | Read |
|---|---|
| See what QuaST is and run a first case | [README](../README.md) · [中文](../README.zh.md) |
| Install, run the smoke test, read the output, recover from a failure | [Quick start (EN)](en/quickstart.md) · [快速开始 (中文)](zh/quickstart.md) |
| Understand the model, discretization, AMR, solvers and every parameter | [Guide (EN)](en/guide.md) · [用户指南 (中文)](zh/guide.md) |
| Run a shipped case and know what number to check | [Examples (EN)](en/examples.md) · [算例 (中文)](zh/examples.md) |
| See what has been verified and how far the evidence reaches | [Validation (EN)](en/validation.md) · [验证 (中文)](zh/validation.md) |
| Make a specific change after the first run | [FAQ (EN)](en/faq.md) · [常见问题 (中文)](zh/faq.md) |
| Browse exported and qualified public symbols by stability tier | [Public API Reference](api.md) |
| Understand the code layout and layer rules | [Architecture](architecture.md) |
| Contribute or reproduce the suite | [CONTRIBUTING](../CONTRIBUTING.md) · [test/README](../test/README.md) |
| Check release, DOI, data and licences | [Code and data availability](paper/availability.md) |

## Reading orders

### New user

1. [README](../README.md) — what the solver is and how to get a first result.
2. [Quick start](en/quickstart.md) — install, smoke test, files, recovery.
3. [Examples](en/examples.md) — one case at a time, with the number to check.
4. [Guide](en/guide.md) — the sections you need; the Parameters section is a lookup.
5. [FAQ](en/faq.md) — common modifications.

### Verifying a number

1. [Validation](en/validation.md) — benchmark, quantity, agreement and scope.
2. [Examples](en/examples.md) — rerun the case behind the number.
3. [Architecture](architecture.md) — follow the code path that produced it.
4. [test/README](../test/README.md) — the automated-suite record and how to
   reproduce it.

## Document families

- **User pages.** `en/` and `zh/` quick start, guide, examples, validation and
  FAQ. These teach and verify; they are not release notes.
- **Reference.** [Public API Reference](api.md), [Architecture](architecture.md),
  [src/README](../src/README.md) and the per-folder README files describe the
  stability-tiered public API surface, the final code tree and the six layers.
- **Repository records.** [CONTRIBUTING](../CONTRIBUTING.md),
  [test/README](../test/README.md), [scripts/README](../scripts/README.md),
  [benchmarks/README](../benchmarks/README.md), [examples/README](../examples/README.md)
  and the `aspect_runs/` READMEs are process/provenance pages. They are linked
  from this map where a user needs them, but they are not part of the learning
  path.
- **Annex.** [Code and data availability](paper/availability.md),
  [CHANGELOG](../CHANGELOG.md) and [SECURITY](../SECURITY.md) cover release,
  history and disclosure.
- Maintainer design notes are kept outside the released tree and are not part of
  this documentation set.

**Next:** [Quick start](en/quickstart.md) · [Documentation in Chinese](zh/README.md)
