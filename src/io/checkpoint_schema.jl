# Checkpoint / restart for the quadtree SEM convection path.
#
# The full state of `run_semquad_simulation` is the quadtree, the two BDF2
# temperature levels, the velocity/pressure fields, the elementwise entropy
# viscosity (EV) used by the last energy assembly, and the scalars (t, dt,
# dt_prev, step, p).  Writing all of them lets a run resume exactly, instead of
# re-interpolating a visualisation grid (which perturbs the Kelly indicator).
#
# The EV field is elementwise and is *not* a function of the current state: the
# last energy step used theta^n, theta^(n-1) and u^n, and after the step only
# theta^(n+1)/theta^n survive.  The consistent-boundary-flux diagnostic needs
# the exact diffusion operator that produced theta^(n+1), so the EV values must
# be recorded rather than recomputed (see `semquad_flux.jl` and G149).
#
# The file is split by concern -- the state itself here, the cooldown datasets,
# the configuration codec and the tree rebuild in `checkpoint_*.jl` -- so a
# change to one of them cannot disturb the others.

"""
    CHECKPOINT_FORMAT_VERSION

Integer schema version of the HDF5 checkpoint container written by
`save_semquad_state` and read by `load_semquad_state`.

- **Version 1 (legacy unversioned):** checkpoints written before explicit format
  versioning carry no `format_version` root attribute.  `load_semquad_state`
  maps an absent `format_version` attribute to version `1` and applies the
  legacy fallbacks (inferring `nx0`/`ny0` from `leaves`, defaulting absent
  `seam` to `:none`, absent `maxlevel` to the deepest leaf, absent optional
  fields to `nothing` / empty cooldown / `velocity_stale = false`).
- **Version 2 (current):** writes the `Int64` root attribute `format_version = 2`
  and the informational `quast_version` root attribute alongside the additive
  HDF5 layout.

Schema evolution is additive: new optional datasets or attributes may be added
while preserving backward-compatible reading of older versions (`1..2`).  Files
declaring a `format_version` newer than `CHECKPOINT_FORMAT_VERSION` (or an
invalid non-positive / non-integer value) are refused with an `ArgumentError`.

`CHECKPOINT_FORMAT_VERSION` versions the *on-disk HDF5 container schema* and is
orthogonal to `PHYSICS_REVISION`, which versions the *physical equations* inside
the `config` attribute.
"""
const CHECKPOINT_FORMAT_VERSION = 2
const CHECKPOINT_LEGACY_FORMAT_VERSION = 1

"""
    CHECKPOINT_RESERVED_ATTRS

Tuple of HDF5 root attribute names reserved by the QuaST checkpoint container
schema (`format_version`, `quast_version`, state scalars, tree layout metadata,
`cooldown_cycle`, `velocity_stale`, and `config`).  Caller-supplied `meta`
dictionaries in [`save_semquad_state`](@ref) cannot overwrite these attributes
(passing `"format_version"` throws an `ArgumentError`; other reserved keys are
skipped with a warning).
"""
const CHECKPOINT_RESERVED_ATTRS = (
    "format_version", "quast_version",
    "t", "dt", "dt_prev", "step", "p",
    "maxlevel", "nx0", "ny0", "Lx", "seam",
    "cooldown_cycle", "velocity_stale", "config",
    "fs_kind", "fs_spline_bc", "fs_R0", "fs_R1", "fs_Phi", "fs_seam",
    "fs_ale_smoothing", "fs_ale_stiff_wall", "fs_h_res",
    "fs_prev_ale_smoothing", "fs_prev_ale_stiff_wall", "fs_prev_h_res",
    "T_cmb", "q_cmb_prev", "melt_extracted",
)
const _QUAST_VERSION_STR = let v = Base.pkgversion(@__MODULE__)
    v === nothing ? "unknown" : string(v)
end

function _read_checkpoint_format_version(f::HDF5.File, path::AbstractString)
    attrs = HDF5.attrs(f)
    haskey(attrs, "format_version") || return CHECKPOINT_LEGACY_FORMAT_VERSION
    raw = attrs["format_version"]
    if !(raw isa Integer) || raw isa Bool
        throw(ArgumentError("checkpoint $path has invalid format_version = " *
                            "$(repr(raw)) (expected integer in " *
                            "$(CHECKPOINT_LEGACY_FORMAT_VERSION):$(CHECKPOINT_FORMAT_VERSION))"))
    end
    if raw < CHECKPOINT_LEGACY_FORMAT_VERSION
        throw(ArgumentError("checkpoint $path has invalid format_version = $raw " *
                            "(expected integer in " *
                            "$(CHECKPOINT_LEGACY_FORMAT_VERSION):$(CHECKPOINT_FORMAT_VERSION))"))
    elseif raw > CHECKPOINT_FORMAT_VERSION
        throw(ArgumentError("checkpoint $path has unsupported format_version = $raw; " *
                            "this QuaST supports format_version " *
                            "$(CHECKPOINT_LEGACY_FORMAT_VERSION):$(CHECKPOINT_FORMAT_VERSION) " *
                            "(upgrade QuaST to read newer checkpoints)"))
    end
    return Int(raw)
end

function _read_dataset_raw(f::HDF5.File, name::AbstractString, path::AbstractString)
    obj = f[name]
    obj isa HDF5.Dataset ||
        throw(ArgumentError("checkpoint $path has non-dataset object at `$name`"))
    return read(obj)
end

function _require_real_vector(f::HDF5.File, name::AbstractString, path::AbstractString)
    haskey(f, name) ||
        throw(ArgumentError("checkpoint $path is missing required dataset `$name`"))
    v = _read_dataset_raw(f, name, path)
    (v isa AbstractVector{<:Real} && !(eltype(v) <: Bool)) ||
        throw(ArgumentError("checkpoint $path has malformed `$name` dataset " *
                            "(expected 1-D real vector, got $(typeof(v)))"))
    return v
end

function _optional_real_vector(f::HDF5.File, name::AbstractString, path::AbstractString)
    haskey(f, name) || return nothing
    v = _read_dataset_raw(f, name, path)
    (v isa AbstractVector{<:Real} && !(eltype(v) <: Bool)) ||
        throw(ArgumentError("checkpoint $path has malformed `$name` dataset " *
                            "(expected 1-D real vector, got $(typeof(v)))"))
    return v
end

function _as_int_attr(raw, name::AbstractString, path::AbstractString)
    if !(raw isa Integer) || raw isa Bool || raw < typemin(Int) || raw > typemax(Int)
        throw(ArgumentError("checkpoint $path has invalid integer attribute `$name` = $(repr(raw))"))
    end
    return Int(raw)
end

function _as_real_attr(raw, name::AbstractString, path::AbstractString)
    if !(raw isa Real) || raw isa Bool
        throw(ArgumentError("checkpoint $path has invalid numeric attribute `$name` = $(repr(raw))"))
    end
    return Float64(raw)
end

function _as_string_attr(raw, name::AbstractString, path::AbstractString)
    raw isa AbstractString ||
        throw(ArgumentError("checkpoint $path has invalid string attribute `$name` = $(repr(raw))"))
    return String(raw)
end

function _require_int_attr(f::HDF5.File, name::AbstractString, path::AbstractString)
    attrs = HDF5.attrs(f)
    haskey(attrs, name) ||
        throw(ArgumentError("checkpoint $path is missing required attribute `$name`"))
    return _as_int_attr(attrs[name], name, path)
end

function _require_real_attr(f::HDF5.File, name::AbstractString, path::AbstractString)
    attrs = HDF5.attrs(f)
    haskey(attrs, name) ||
        throw(ArgumentError("checkpoint $path is missing required attribute `$name`"))
    return _as_real_attr(attrs[name], name, path)
end
