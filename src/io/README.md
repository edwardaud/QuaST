# io

HDF5 checkpoint/restart, standard ParaView/XDMF visualisation export, and
declarative stdlib TOML parameter cards. `save_semquad_state`/`load_semquad_state`
write and read the complete quadtree state as one deterministic file so a run
resumes bit-identically. `export_vtu`, `export_vtu_tracers`, `export_pvd`,
`export_xdmf`, and `export_xdmf_series` export meshes, fields, and PIC tracer
swarms directly for ParaView/VisIt/PyVista. `parse_toml_card`/`load_toml_card`/
`save_toml_card`/`make_card_mesh` handle strictly validated TOML parameter cards.

## Files

| File | Lines | Responsibility |
|---|---:|---|
| `checkpoint.jl` | 813 | `CHECKPOINT_FORMAT_VERSION`, `save_semquad_state`/`load_semquad_state`: schema-versioned HDF5 state (including tracers, free surfaces, DG/CG-EV, grain size, `T_cmb`, `q_cmb_prev`, `melt_extracted`) and its validating reader. |
| `checkpoint_config.jl` | 24 | Canonical `key=value` spelling of run settings and the parser of the stored `config` string. |
| `checkpoint_cooldown.jl` | 63 | Deterministic (sorted `4 x n` Int64 matrix) datasets for the balanced-cycle cooldown, and their validating reader. |
| `checkpoint_tree.jl` | 58 | Validates the stored leaf table and rebuilds the `Quadtree` a checkpoint describes. |
| `export_vtk.jl` | 1333 | Standard VTK XML (`.vtu` `VTK_BIQUADRATIC_QUAD`/`VTK_QUAD`/`VTK_VERTEX`, `.vtp` `export_vtp`, `export_vtu_dg`, `SemDGP` support, `.pvd`) and paired HDF5+XDMF v2.0 exporters. |
| `toml_card.jl` | 1119 | Strictly validated declarative stdlib `TOML` parameter card parser, round-trip writer, and mesh builder (`TOML_CARD_SCHEMA_VERSION = 1`, full V2–V5 + W1–W5 coverage). |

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
  `maxlevel`/`nx0`/`ny0`/`Lx`/`seam` attributes, not as an object;
  `checkpoint_tree.jl` rebuilds and validates it.
- Optional state (EV field, weakening, Maxwell stress, cooldown, PIC tracer
  swarms via `tracer_x`/`tracer_y`/`tracer_C`/`tracer_names`) is written only
  when present, so old files and `shear_modulus = 0` / `tracers = nothing` runs
  stay byte-identical, and the reader accepts the absence. A present but
  wrong-shaped dataset is refused with a named `ArgumentError`.
- Writer and reader are one contract: change a dataset name, shape or attribute
  in `checkpoint.jl` and its reader in the same edit. `checkpoint_cooldown.jl`
  and `checkpoint_tree.jl` are the two independent pieces of that reading.
- `config` is the canonical configuration string built by `checkpoint_config.jl`;
  the driver's restart guard parses it back with `parse_config_string`.
- The EV field is stored rather than recomputed: the next energy assembly and
  the consistent-boundary-flux diagnostic need the exact elementwise values the
  last energy step used.
- Where to change: a new state array in `checkpoint.jl` (writer, reader and the
  `load_semquad_state` named tuple); a new configuration key in `run_config`
  (spelling is generic) and, if its meaning is behaviour, in the restart guard;
  the cooldown encoding in `checkpoint_cooldown.jl`.
