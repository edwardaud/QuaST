# io

HDF5 checkpoint/restart, standard ParaView/XDMF visualisation export, and
declarative stdlib TOML parameter cards. `save_semquad_state`/`load_semquad_state`
write and read the complete quadtree state as one deterministic file so a run
resumes bit-identically. `export_vtu`, `export_vtu_tracers`, `export_vtp_surface`,
`export_vtu_dg`, `export_pvd`, `export_xdmf`, and `export_xdmf_series` export
meshes, fields, surfaces, DG fields, and PIC tracer swarms directly for
ParaView/VisIt/PyVista. `parse_toml_card`/`load_toml_card`/`save_toml_card`/`make_card_mesh`/
`run_toml_card` handle strictly validated TOML parameter cards with safe
compiled math expressions (`parse_math_expr`).

## Files

| File | Lines | Responsibility |
|---|---:|---|
| `checkpoint_config.jl` | 24 | Canonical `key=value` spelling of run settings and parser of the stored `config` string. |
| `checkpoint_cooldown.jl` | 63 | Deterministic (sorted `4 x n` Int64 matrix) datasets for the balanced-cycle cooldown and validating reader. |
| `checkpoint_load.jl` | 394 | `load_semquad_state`: backward-compatible v1/v2 validating HDF5 reader restoring mesh, fields, tracers, ALE, DG/CG-EV, grain size, core cooling, melt, stress, porosity, and volatile state. |
| `checkpoint_save.jl` | 322 | `save_semquad_state`: deterministic schema-versioned HDF5 state writer preserving byte-identical layout when optional features are inactive. |
| `checkpoint_schema.jl` | 150 | `CHECKPOINT_FORMAT_VERSION`, `CHECKPOINT_RESERVED_ATTRS`, and typed HDF5 attribute/dataset validators. |
| `checkpoint_tree.jl` | 58 | Validates the stored leaf table and rebuilds the `Quadtree` a checkpoint describes. |
| `export_vtk_core.jl` | 470 | XML escaping, resolution/encoding validation, `SemQuad`/`SemDGP` pressure interpolation, VTK connectivity builder, and binary/ASCII `DataArray` writers. |
| `export_vtp_pvd.jl` | 367 | `export_vtu_tracers`, `export_vtp_tracers`, `export_vtp_surface`, and `export_pvd` time-series collection writers. |
| `export_vtu.jl` | 351 | `export_vtu`, `export_vtu_dg`, `geodynamic_export_fields`, and `export_vtu_geodynamics` unstructured-grid writers. |
| `export_xdmf.jl` | 239 | Paired HDF5 + XDMF v2.0 single-snapshot (`export_xdmf`) and time-series (`export_xdmf_series`) writers. |
| `expr_eval.jl` | 315 | Safe flat-bytecode math expression evaluators (`AbstractMathExpr`, `MathExpr2`, `MathExpr3`), pure-Julia `< 2e-15` `erf`/`erfc`, and thread-safe zero-allocation evaluation. |
| `expr_parse.jl` | 449 | Zero-dependency recursive-descent tokenizer, parser, and AST-to-bytecode compiler (`parse_math_expr`, never invokes `Meta.parse` or `eval`). |
| `toml_parse.jl` | 598 | `parse_toml_card`, `load_toml_card`, `make_card_mesh`, and core section parsers (geometry, physics with math expressions, materials, solver, AMR, tracers, ALE). |
| `toml_parse_ext.jl` | 272 | Extended TOML section parsers (`[initial_condition]`, `[core_cooling]`, `[melting]`, `[two_phase]`, `[postprocess]`). |
| `toml_run.jl` | 151 | `run_toml_card`: one-call driver runner executing a parsed or on-disk TOML card with compiled initial conditions and declarative postprocessors. |
| `toml_save.jl` | 367 | `save_toml_card` and lossless TOML serialization helpers (preserving expression source strings) for round-trip reproducible cards. |
| `toml_schema.jl` | 340 | `TOML_CARD_SCHEMA_VERSION = 1`, allowed section/key allowlists across all 22 sections, and strict key/type validators. |

## Schema versioning and migration policy

- **Container version vs. physics revision.** `CHECKPOINT_FORMAT_VERSION` (currently
  `2`, stored as the `Int64` HDF5 root attribute `format_version`, alongside the
  informational `quast_version` attribute) versions the on-disk HDF5 container
  layout. It is orthogonal to `PHYSICS_REVISION` inside the `config` attribute,
  which versions the physical equations.
- **Version 1 (legacy unversioned):** checkpoints written before explicit format
  versioning carry no `format_version` attribute. `load_semquad_state` maps an
  absent `format_version` attribute to `1` and applies the legacy fallbacks
  (inferring `nx0`/`ny0` from `leaves`, defaulting absent `seam` to `:none`,
  absent `maxlevel` to the deepest leaf, and absent optional datasets to
  `nothing` / empty cooldown / `velocity_stale = false`). Resuming a v1 file
  is bitwise identical to resuming an equivalent v2 file.
- **Version 2 (current):** writes `format_version = Int64(2)` and
  `quast_version` as root attributes, protects `CHECKPOINT_RESERVED_ATTRS` from
  `meta` overrides (refusing `"format_version"` in `meta`), and validates all
  required datasets (`leaves`, `theta`, `theta_prev`, `ux`, `uz`, `pv`) and
  attributes (`t`, `dt`, `dt_prev`, `step`, `p`) with named `ArgumentError`s.
- **Migration policy:** schema evolution is additive. New optional datasets or
  attributes bump `CHECKPOINT_FORMAT_VERSION` only when the container contract
  changes, while the reader keeps lazy backward-compatible loading for versions
  `1..CHECKPOINT_FORMAT_VERSION`. Files declaring a `format_version` newer than
  `CHECKPOINT_FORMAT_VERSION`, non-positive, or non-integer are refused loudly
  with an actionable `ArgumentError`.

## Notes

- One file holds the leaf table, the state arrays and the scalars as HDF5
  datasets/attributes. The tree is stored as the `leaves` dataset plus
  `maxlevel`/`nx0`/`ny0`/`Lx`/`seam` attributes; `checkpoint_tree.jl` rebuilds
  and validates it.
- Writer (`checkpoint_save.jl`) and reader (`checkpoint_load.jl`) share one
  contract (`checkpoint_schema.jl`): update all three together when adding a
  new state dataset.
- Where to change: checkpoint schema/datasets in `checkpoint_schema.jl`/
  `checkpoint_save.jl`/`checkpoint_load.jl`; VTK/XDMF formats in
  `export_vtk_core.jl`/`export_vtu.jl`/`export_vtp_pvd.jl`/`export_xdmf.jl`;
  TOML card schema/parsing/saving in `toml_schema.jl`/`toml_parse.jl`/
  `toml_save.jl`.
