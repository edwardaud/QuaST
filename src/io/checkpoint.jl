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

"""
    save_semquad_state(path, qt, theta, theta_prev, ux, uz, pv; t, dt, dt_prev,
                       step, p, config=Dict(), meta=Dict(), ev=nothing,
                       weak=nothing, weak_prev=nothing, txx=nothing,
                       tyy=nothing, txy=nothing, cooldown=nothing,
                       velocity_stale=false)

Write a schema-versioned (`format_version = CHECKPOINT_FORMAT_VERSION`) HDF5
checkpoint of the quadtree SEM state.

`config` is the set of run settings that affect the trajectory (AMR cadence and
marking, advection, EV, Picard controls, ...).  It is stored as a compact
`key=value` string and compared against the live settings by
`run_semquad_simulation(restart_from=...)`, so a restart cannot silently
continue with a different configuration.  `meta` is free-form provenance and is
not validated, except that `"format_version"` is refused and reserved state
attributes (`CHECKPOINT_RESERVED_ATTRS`) are always written authoritatively from
the function arguments so `meta` cannot corrupt state metadata.  `ev` is the
elementwise entropy-viscosity field used by the last
energy assembly, aligned with `sort(collect(qt.leaves))`; when omitted, no EV
dataset is written (an EV-free run, or an old checkpoint).  `weak`/`weak_prev`
are the strain-weakening field at the two BDF2 levels of the next step; both
are optional so an old checkpoint still loads.
`txx`/`tyy`/`txy` are the three nodal Maxwell stress-history components; all
three are optional and written only when the
stress history is active, so an old checkpoint (and every `shear_modulus = 0`
run) has none and loads with `nothing`.

`cooldown` is the `AmrCooldown` hysteresis state of the balanced AMR cycle
(`src/amr/cycle.jl`). When supplied it is
written as two integer datasets (`cooldown_no_refine`/`cooldown_no_coarsen`, one
column per key: level, ix, iy, remaining cycles) and the integer attribute
`cooldown_cycle`; they are **state**, not configuration, so they are deliberately
absent from the `config` string and the restart guard.  When omitted (an old
writer, or a caller that does not track the cycle's hysteresis) no cooldown data
is written; `load_semquad_state` then returns an empty cooldown.  The datasets
are optional on read, so old checkpoints load and restart exactly as before.

`velocity_stale` is the optional restart marker for the final checkpoint of a
run: when the last step ran an AMR cycle, the driver re-solves the flow after the
loop so the *returned* velocity belongs to the final mesh, but the uninterrupted
trajectory's next step would start with the zero velocity the AMR pass left.
Storing the re-solved field plus this marker keeps the file useful for
diagnostics while `run_semquad_simulation` restores the trajectory state (zeros)
on restart.  Absent/false is the historical behaviour.
"""
function save_semquad_state(path::AbstractString, qt::Quadtree,
                            theta::AbstractVector{<:Real},
                            theta_prev::AbstractVector{<:Real},
                            ux::AbstractVector{<:Real},
                            uz::AbstractVector{<:Real},
                            pv::AbstractVector{<:Real};
                            t::Real, dt::Real, dt_prev::Real, step::Int, p::Int,
                            config::AbstractDict=Dict{String,Any}(),
                            meta::AbstractDict=Dict{String,Any}(),
                            ev::Union{Nothing,AbstractVector{<:Real}}=nothing,
                            weak::Union{Nothing,AbstractVector{<:Real}}=nothing,
                            weak_prev::Union{Nothing,AbstractVector{<:Real}}=nothing,
                            txx::Union{Nothing,AbstractVector{<:Real}}=nothing,
                            tyy::Union{Nothing,AbstractVector{<:Real}}=nothing,
                            txy::Union{Nothing,AbstractVector{<:Real}}=nothing,
                            tracers::Union{Nothing,TracerSwarm}=nothing,
                            free_surface::Union{Nothing,FreeSurfaceBox,FreeSurfaceAnnulus}=nothing,
                            dg_fields::Union{Nothing,Vector{DGField}}=nothing,
                            comp_ev::Union{Nothing,Vector{Vector{Float64}}}=nothing,
                            comp_ev_prev::Union{Nothing,Vector{Vector{Float64}}}=nothing,
                            grain_size::Union{Nothing,AbstractVector{<:Real}}=nothing,
                            grain_size_prev::Union{Nothing,AbstractVector{<:Real}}=nothing,
                            T_cmb::Union{Nothing,Real}=nothing,
                            q_cmb_prev::Union{Nothing,Real}=nothing,
                            melt_extracted::Union{Nothing,Real}=nothing,
                            cooldown::Union{Nothing,AmrCooldown}=nothing,
                            velocity_stale::Bool=false)
    leaves = sort(collect(qt.leaves))
    nl = length(leaves)
    nl > 0 || throw(ArgumentError("cannot checkpoint an empty tree"))
    ntheta = length(theta)
    ntheta > 0 || throw(ArgumentError("cannot checkpoint an empty theta field"))
    length(theta_prev) == ntheta ||
        throw(ArgumentError("theta_prev field has $(length(theta_prev)) entries, " *
                            "theta has $ntheta"))
    length(ux) == ntheta ||
        throw(ArgumentError("ux field has $(length(ux)) entries, theta has $ntheta"))
    length(uz) == ntheta ||
        throw(ArgumentError("uz field has $(length(uz)) entries, theta has $ntheta"))
    length(pv) > 0 || throw(ArgumentError("cannot checkpoint an empty pressure field"))
    p >= 1 || throw(ArgumentError("checkpoint polynomial order p must be >= 1, got $p"))
    if T_cmb !== nothing
        isfinite(Float64(T_cmb)) ||
            throw(ArgumentError("checkpoint T_cmb must be finite, got $T_cmb"))
    end
    if q_cmb_prev !== nothing
        isfinite(Float64(q_cmb_prev)) ||
            throw(ArgumentError("checkpoint q_cmb_prev must be finite, got $q_cmb_prev"))
    end
    if melt_extracted !== nothing
        isfinite(Float64(melt_extracted)) ||
            throw(ArgumentError("checkpoint melt_extracted must be finite, got $melt_extracted"))
    end
    for (k, _) in meta
        string(k) == "format_version" &&
            throw(ArgumentError("checkpoint meta cannot set reserved attribute \"format_version\""))
    end
    if ev !== nothing
        length(ev) == nl ||
            throw(ArgumentError("EV field has $(length(ev)) entries, tree has $nl leaves"))
    end
    if weak !== nothing
        length(weak) == ntheta ||
            throw(ArgumentError("weakening field has $(length(weak)) entries, " *
                                "the state has $ntheta"))
    end
    if weak_prev !== nothing
        length(weak_prev) == ntheta ||
            throw(ArgumentError("previous weakening field has " *
                                "$(length(weak_prev)) entries, the state has $ntheta"))
    end
    if grain_size !== nothing
        length(grain_size) == ntheta ||
            throw(ArgumentError("grain_size field has $(length(grain_size)) entries, " *
                                "the state has $ntheta"))
    end
    if grain_size_prev !== nothing
        length(grain_size_prev) == ntheta ||
            throw(ArgumentError("grain_size_prev field has $(length(grain_size_prev)) entries, " *
                                "the state has $ntheta"))
    end
    # The three Maxwell stress-history components (2b step 1) are optional and
    # live on the same scalar layout as `theta`; each is validated independently
    # (the driver passes all three or none).
    for (name, val) in (("txx", txx), ("tyy", tyy), ("txy", txy))
        val === nothing && continue
        length(val) == ntheta ||
            throw(ArgumentError("$name Maxwell stress field has " *
                                "$(length(val)) entries, the state has $ntheta"))
    end
    L = Matrix{Int32}(undef, 3, nl)
    for (k, lf) in enumerate(leaves)
        L[1, k] = Int32(lf[1]); L[2, k] = Int32(lf[2]); L[3, k] = Int32(lf[3])
    end
    # A caller that passes a path under a directory that does not exist yet should
    # get the directory created, not an HDF5 error halfway through a run.
    md = dirname(abspath(path))
    isdir(md) || mkpath(md)
    h5open(path, "w") do f
        f["leaves"] = L
        f["theta"] = collect(Float64, theta)
        f["theta_prev"] = collect(Float64, theta_prev)
        f["ux"] = collect(Float64, ux)
        f["uz"] = collect(Float64, uz)
        f["pv"] = collect(Float64, pv)
        ev !== nothing && (f["ev"] = collect(Float64, ev))
        weak !== nothing && (f["weak"] = collect(Float64, weak))
        weak_prev !== nothing && (f["weak_prev"] = collect(Float64, weak_prev))
        grain_size !== nothing && (f["grain_size"] = collect(Float64, grain_size))
        grain_size_prev !== nothing && (f["grain_size_prev"] = collect(Float64, grain_size_prev))
        # Maxwell stress history (2b step 1); absent when the state is off, so
        # an old checkpoint and a `shear_modulus = 0` run stay byte-identical.
        txx !== nothing && (f["txx"] = collect(Float64, txx))
        tyy !== nothing && (f["tyy"] = collect(Float64, tyy))
        txy !== nothing && (f["txy"] = collect(Float64, txy))
        if tracers !== nothing
            f["tracer_x"] = collect(Float64, tracers.x)
            f["tracer_y"] = collect(Float64, tracers.y)
            f["tracer_C"] = collect(Float64, tracers.C)
            f["tracer_names"] = collect(String, tracers.names)
            tracers.chi !== nothing && (f["tracer_chi"] = collect(Float64, tracers.chi))
            if tracers.txx !== nothing
                f["tracer_txx"] = collect(Float64, tracers.txx)
                f["tracer_tyy"] = collect(Float64, tracers.tyy)
                f["tracer_txy"] = collect(Float64, tracers.txy)
            end
        end
        if free_surface !== nothing
            if free_surface isa FreeSurfaceBox
                f["fs_xs"] = collect(Float64, free_surface.xs)
                f["fs_top_h"] = collect(Float64, free_surface.top_h)
                f["fs_bot_h"] = collect(Float64, free_surface.bot_h)
            else
                f["fs_xs"] = collect(Float64, free_surface.phis)
                f["fs_top_h"] = collect(Float64, free_surface.top_h)
                f["fs_bot_h"] = collect(Float64, free_surface.bot_h)
            end
        end
        if dg_fields !== nothing && !isempty(dg_fields)
            ncomp_dg = length(dg_fields)
            nv_dg = (p + 1) * (p + 1)
            dg_arr = Array{Float64,3}(undef, nv_dg, nl, ncomp_dg)
            dg_names = Vector{String}(undef, ncomp_dg)
            dg_bounds = Matrix{Float64}(undef, 2, ncomp_dg)
            for (m, df) in enumerate(dg_fields)
                df.p == p ||
                    throw(ArgumentError("DGField[$m] degree ($(df.p)) != checkpoint p ($p)"))
                size(df.vals, 1) == nv_dg && size(df.vals, 2) == nl ||
                    throw(ArgumentError("DGField[$m] size $(size(df.vals)) != ($nv_dg, $nl)"))
                for (li, lf) in enumerate(leaves)
                    oi = df.leaf_index[lf]
                    @inbounds for k in 1:nv_dg
                        dg_arr[k, li, m] = df.vals[k, oi]
                    end
                end
                dg_names[m] = df.name
                dg_bounds[1, m] = df.bounds[1]
                dg_bounds[2, m] = df.bounds[2]
            end
            f["dg_vals"] = dg_arr
            f["dg_names"] = dg_names
            f["dg_bounds"] = dg_bounds
        end
        if comp_ev !== nothing && !isempty(comp_ev)
            ncomp_ev = length(comp_ev)
            ev_mat = Matrix{Float64}(undef, ntheta, ncomp_ev)
            for (m, v) in enumerate(comp_ev)
                length(v) == ntheta ||
                    throw(ArgumentError("comp_ev[$m] length ($(length(v))) != theta ($ntheta)"))
                ev_mat[:, m] = v
            end
            f["comp_ev"] = ev_mat
            if comp_ev_prev !== nothing && length(comp_ev_prev) == ncomp_ev
                evp_mat = Matrix{Float64}(undef, ntheta, ncomp_ev)
                for (m, v) in enumerate(comp_ev_prev)
                    length(v) == ntheta ||
                        throw(ArgumentError("comp_ev_prev[$m] length ($(length(v))) != theta ($ntheta)"))
                    evp_mat[:, m] = v
                end
                f["comp_ev_prev"] = evp_mat
            end
        end
        if cooldown !== nothing
            # Optional `:balanced` hysteresis state (empty dict -> no dataset).
            isempty(cooldown.no_refine) ||
                (f["cooldown_no_refine"] = _cooldown_matrix(cooldown.no_refine))
            isempty(cooldown.no_coarsen) ||
                (f["cooldown_no_coarsen"] = _cooldown_matrix(cooldown.no_coarsen))
        end
        # Free-form provenance metadata is written first, skipping reserved
        # schema/state keys so authoritative attributes below cannot be spoofed.
        for (k, v) in meta
            ks = string(k)
            ks in CHECKPOINT_RESERVED_ATTRS && continue
            HDF5.attrs(f)[ks] = v
        end
        # Explicit container schema version and informational package version.
        HDF5.attrs(f)["format_version"] = Int64(CHECKPOINT_FORMAT_VERSION)
        HDF5.attrs(f)["quast_version"] = _QUAST_VERSION_STR
        if cooldown !== nothing
            HDF5.attrs(f)["cooldown_cycle"] = Int64(cooldown.cycle)
        end
        # Optional restart marker (final checkpoint after an AMR step): the
        # stored velocity is diagnostic and the trajectory's next step starts
        # from zero.  Absent on old files and on in-loop checkpoints.
        velocity_stale && (HDF5.attrs(f)["velocity_stale"] = Int64(1))
        HDF5.attrs(f)["t"] = Float64(t)
        HDF5.attrs(f)["dt"] = Float64(dt)
        HDF5.attrs(f)["dt_prev"] = Float64(dt_prev)
        HDF5.attrs(f)["step"] = Int64(step)
        HDF5.attrs(f)["p"] = Int64(p)
        # The tree's maxlevel is part of the state: refine! refuses to go below
        # it, so dropping it would silently stop future refinement.
        HDF5.attrs(f)["maxlevel"] = Int64(qt.maxlevel)
        # The base cell counts are part of the geometry: without them a 5x2 tree
        # is rebuilt as a single-root one and the leaves no longer partition the
        # box (see the guard in load_semquad_state).
        HDF5.attrs(f)["nx0"] = Int64(qt.nx0)
        HDF5.attrs(f)["ny0"] = Int64(qt.ny0)
        # A stretched single-root box (cells_x=cells_y=1, Lx != 1) has the same
        # nx0/ny0 as the unit square, so the width must be stored explicitly.
        HDF5.attrs(f)["Lx"] = Float64(qt.Lx)
        # Stage 0.5c1: the tree topology (`:none` or `:periodic`).  A ring
        # checkpoint must rebuild a periodic tree, or the resumed mesh would be
        # the cut ring (T = 0 and T = 1 separate nodes, seam faces as walls).
        # Absent in old files = the bounded topology (`:none`).
        HDF5.attrs(f)["seam"] = String(qt.seam)
        T_cmb !== nothing && (HDF5.attrs(f)["T_cmb"] = Float64(T_cmb))
        q_cmb_prev !== nothing && (HDF5.attrs(f)["q_cmb_prev"] = Float64(q_cmb_prev))
        melt_extracted !== nothing && (HDF5.attrs(f)["melt_extracted"] = Float64(melt_extracted))
        if free_surface !== nothing
            HDF5.attrs(f)["fs_spline_bc"] = String(free_surface.spline_bc)
            if free_surface isa FreeSurfaceAnnulus
                HDF5.attrs(f)["fs_kind"] = "FreeSurfaceAnnulus"
                HDF5.attrs(f)["fs_R0"] = Float64(free_surface.R0)
                HDF5.attrs(f)["fs_R1"] = Float64(free_surface.R1)
                HDF5.attrs(f)["fs_Phi"] = Float64(free_surface.Φ)
                HDF5.attrs(f)["fs_seam"] = String(free_surface.seam)
            end
            if free_surface.harmonic !== nothing
                hf = free_surface.harmonic
                HDF5.attrs(f)["fs_ale_smoothing"] = String(hf.mode)
                HDF5.attrs(f)["fs_ale_stiff_wall"] = Float64(hf.stiff_wall)
                HDF5.attrs(f)["fs_h_res"] = Int64(free_surface isa FreeSurfaceBox ?
                                                  length(hf.t_knots) :
                                                  length(hf.s_knots))
            end
        end
        if !isempty(config)
            HDF5.attrs(f)["config"] = join([string(k, "=", config_value_string(v))
                                            for (k, v) in sort(collect(config), by=first)],
                                           "\n")
        end
    end
    return path
end

"""
    load_semquad_state(path)

Read a checkpoint written by `save_semquad_state` and rebuild the quadtree from
its leaf list.  Returns a named tuple `(qt, theta, theta_prev, ux, uz, pv, t,
dt, dt_prev, step, p, config, ev, weak, weak_prev, txx, tyy, txy, cooldown,
velocity_stale, format_version)`.

`format_version` is the container schema version: legacy checkpoints without a
`format_version` root attribute load as `1` (backward-compatible lazy migration)
and files written by the current writer carry `CHECKPOINT_FORMAT_VERSION` (`2`).
Files with an unsupported future or invalid `format_version`, missing required
datasets/attributes, or malformed shapes are refused with an `ArgumentError`.

`ev` is the elementwise entropy-viscosity field, or `nothing` for checkpoints
written before it was recorded.  Old checkpoints that predate `nx0`/`ny0` are
recovered by inferring the base cells from the leaves: this is what makes the
multi-root 2b checkpoints (5x2 base) loadable.  A stretched single-root box
whose `Lx` was not stored cannot be recovered and falls back to `Lx = 1`; new
checkpoints always store `Lx`.  `weak`/`weak_prev` are the two BDF2 levels of
the strain-weakening field, or `nothing` when weakening is off or the file
predates it.  `txx`/`tyy`/`txy` are the Maxwell stress-history components, or
`nothing` when the stress state is off or the
file predates it.  `cooldown` is the optional `AmrCooldown`
hysteresis state of the balanced AMR cycle; a checkpoint without the cooldown
datasets (every file written before the cooldown existed) returns an **empty**
cooldown (`cycle == 0`), which is exactly the
historical restart behaviour. `velocity_stale`
is the optional marker described in `save_semquad_state`: true means the stored
`ux/uz/pv` are the end-of-run diagnostic re-solve and a restart must zero them to
continue the trajectory (false/absent = use them verbatim).
"""
function load_semquad_state(path::AbstractString)
    isfile(path) || throw(ArgumentError("checkpoint not found: $path"))
    return h5open(path, "r") do f
        attrs = HDF5.attrs(f)
        fmt_ver = _read_checkpoint_format_version(f, path)
        haskey(f, "leaves") ||
            throw(ArgumentError("checkpoint $path has no `leaves` dataset " *
                                "(not a quadtree state file)"))
        L = _read_dataset_raw(f, "leaves", path)
        (L isa AbstractMatrix{<:Integer} && !(eltype(L) <: Bool) && size(L, 1) == 3) ||
            throw(ArgumentError("checkpoint $path has malformed `leaves` dataset " *
                                "(expected 3 x nleaves integer matrix, got $(typeof(L)))"))
        nl = size(L, 2)
        nl > 0 || throw(ArgumentError("checkpoint $path has an empty leaf list"))
        leaves = [(Int(L[1, k]), Int(L[2, k]), Int(L[3, k])) for k in 1:nl]
        maxleaf = Int(maximum(L[1, :]))
        # Old checkpoints (before maxlevel was stored) fall back to the deepest
        # leaf, which was the source of a silent "cannot refine any deeper" bug.
        maxlev = haskey(attrs, "maxlevel") ?
                 _as_int_attr(attrs["maxlevel"], "maxlevel", path) : maxleaf
        maxlev >= maxleaf ||
            throw(ArgumentError("checkpoint maxlevel=$maxlev is below its " *
                                "deepest leaf $maxleaf"))
        has_nx0 = haskey(attrs, "nx0")
        has_ny0 = haskey(attrs, "ny0")
        Lx_attr = haskey(attrs, "Lx") ? _as_real_attr(attrs["Lx"], "Lx", path) : nothing
        # Stage 0.5c1: the stored tree topology.  Old files predate the key and
        # were all bounded, so an absent attribute is `:none`.
        seam = haskey(attrs, "seam") ?
               Symbol(_as_string_attr(attrs["seam"], "seam", path)) : :none
        seam in (:none, :periodic) ||
            throw(ArgumentError("checkpoint $path stores seam = :$seam; only " *
                                ":none and :periodic exist"))
        if has_nx0 && has_ny0
            nx0 = _as_int_attr(attrs["nx0"], "nx0", path)
            ny0 = _as_int_attr(attrs["ny0"], "ny0", path)
            Lx = Lx_attr === nothing ?
                 (nx0 == 1 && ny0 == 1 ? 1.0 : nx0 / ny0) : Lx_attr
            qt = _rebuild_tree(leaves, maxlev; nx0=nx0, ny0=ny0, Lx=Lx, seam=seam)
            qt === nothing &&
                throw(ArgumentError("checkpoint leaf list is not a partition " *
                                    "for the stored base $(nx0)x$(ny0) and " *
                                    "seam = :$seam"))
        else
            # Old format: infer the base cells from the wall leaves.  Try every
            # candidate; a valid pair must rebuild the exact leaf set.
            cx, cy = _checkpoint_leaf_candidates(leaves)
            found = Tuple{Quadtree,Int,Int}[]
            for nx0 in cx, ny0 in cy
                Lx = Lx_attr === nothing ? nx0 / ny0 : Lx_attr
                qt = _rebuild_tree(leaves, maxlev; nx0=nx0, ny0=ny0, Lx=Lx,
                                   seam=seam)
                qt === nothing || push!(found, (qt, nx0, ny0))
            end
            isempty(found) &&
                throw(ArgumentError("checkpoint leaf list is not a partition " *
                                    "for any base cells in $(cx)x$(cy); the " *
                                    "file is corrupt or the tree is not 2:1-balanced"))
            # A single valid candidate is the normal case.  If several bases
            # happen to produce the same leaves (only possible when no leaf
            # touches a wall at full depth), prefer the smallest; the geometry
            # is identical either way, and the leaf set is what is restored.
            qt, nx0, ny0 = found[1]
            if length(found) > 1
                sort!(found, by=x -> (x[1].nx0 * x[1].ny0, x[1].nx0))
                qt, nx0, ny0 = found[1]
            end
        end
        length(qt.leaves) == nl ||
            throw(ArgumentError("checkpoint leaf list is not a partition " *
                                "($(length(qt.leaves)) built vs $nl stored)"))
        theta = _require_real_vector(f, "theta", path)
        ntheta = length(theta)
        ntheta > 0 || throw(ArgumentError("checkpoint $path has an empty `theta` dataset"))
        theta_prev = _require_real_vector(f, "theta_prev", path)
        length(theta_prev) == ntheta ||
            throw(ArgumentError("checkpoint `theta_prev` has $(length(theta_prev)) " *
                                "entries, `theta` has $ntheta"))
        ux = _require_real_vector(f, "ux", path)
        length(ux) == ntheta ||
            throw(ArgumentError("checkpoint `ux` has $(length(ux)) entries, " *
                                "`theta` has $ntheta"))
        uz = _require_real_vector(f, "uz", path)
        length(uz) == ntheta ||
            throw(ArgumentError("checkpoint `uz` has $(length(uz)) entries, " *
                                "`theta` has $ntheta"))
        pv = _require_real_vector(f, "pv", path)
        length(pv) > 0 || throw(ArgumentError("checkpoint $path has an empty `pv` dataset"))
        ev = _optional_real_vector(f, "ev", path)
        ev === nothing || length(ev) == nl ||
            throw(ArgumentError("checkpoint EV field has $(length(ev)) entries, " *
                                "tree has $nl leaves"))
        weak = _optional_real_vector(f, "weak", path)
        weak === nothing || length(weak) == ntheta ||
            throw(ArgumentError("checkpoint weakening field has " *
                                "$(length(weak)) entries, the state has $ntheta"))
        weak_prev = _optional_real_vector(f, "weak_prev", path)
        weak_prev === nothing || length(weak_prev) == ntheta ||
            throw(ArgumentError("checkpoint previous weakening field has " *
                                "$(length(weak_prev)) entries, the state has $ntheta"))
        grain_size = _optional_real_vector(f, "grain_size", path)
        grain_size === nothing || length(grain_size) == ntheta ||
            throw(ArgumentError("checkpoint grain_size field has " *
                                "$(length(grain_size)) entries, the state has $ntheta"))
        grain_size_prev = _optional_real_vector(f, "grain_size_prev", path)
        grain_size_prev === nothing || length(grain_size_prev) == ntheta ||
            throw(ArgumentError("checkpoint grain_size_prev field has " *
                                "$(length(grain_size_prev)) entries, the state has $ntheta"))
        # Maxwell stress history (2b step 1): absent from every checkpoint that
        # predates it (and from every `shear_modulus = 0` run), which loads as
        # `nothing`; the driver then starts the history from zero stress.
        txx = _optional_real_vector(f, "txx", path)
        txx === nothing || length(txx) == ntheta ||
            throw(ArgumentError("checkpoint txx Maxwell stress field has " *
                                "$(length(txx)) entries, the state has $ntheta"))
        tyy = _optional_real_vector(f, "tyy", path)
        tyy === nothing || length(tyy) == ntheta ||
            throw(ArgumentError("checkpoint tyy Maxwell stress field has " *
                                "$(length(tyy)) entries, the state has $ntheta"))
        txy = _optional_real_vector(f, "txy", path)
        txy === nothing || length(txy) == ntheta ||
            throw(ArgumentError("checkpoint txy Maxwell stress field has " *
                                "$(length(txy)) entries, the state has $ntheta"))
        tracers = nothing
        if haskey(f, "tracer_x")
            tx = _require_real_vector(f, "tracer_x", path)
            ty = _require_real_vector(f, "tracer_y", path)
            length(ty) == length(tx) ||
                throw(ArgumentError("checkpoint `tracer_y` has $(length(ty)) entries, " *
                                    "`tracer_x` has $(length(tx))"))
            haskey(f, "tracer_C") ||
                throw(ArgumentError("checkpoint $path has `tracer_x` without `tracer_C`"))
            tC_raw = _read_dataset_raw(f, "tracer_C", path)
            (tC_raw isa AbstractMatrix{<:Real} && !(eltype(tC_raw) <: Bool) &&
             size(tC_raw, 2) == length(tx) && size(tC_raw, 1) >= 1) ||
                throw(ArgumentError("checkpoint $path has malformed `tracer_C` dataset " *
                                    "(expected nfields x $(length(tx)) real matrix)"))
            tC = Matrix{Float64}(tC_raw)
            tnames = if haskey(f, "tracer_names")
                raw_n = _read_dataset_raw(f, "tracer_names", path)
                raw_n isa AbstractVector{<:AbstractString} ||
                    throw(ArgumentError("checkpoint $path has malformed `tracer_names` dataset"))
                String[String(s) for s in raw_n]
            else
                ["C$i" for i in 1:size(tC, 1)]
            end
            length(tnames) == size(tC, 1) ||
                throw(ArgumentError("checkpoint `tracer_names` length ($(length(tnames))) " *
                                    "!= nfields ($(size(tC, 1)))"))
            tchi = _optional_real_vector(f, "tracer_chi", path)
            tchi === nothing || length(tchi) == length(tx) ||
                throw(ArgumentError("checkpoint `tracer_chi` length ($(length(tchi))) != $(length(tx))"))
            ttxx = _optional_real_vector(f, "tracer_txx", path)
            ttyy = _optional_real_vector(f, "tracer_tyy", path)
            ttxy = _optional_real_vector(f, "tracer_txy", path)
            if ttxx !== nothing || ttyy !== nothing || ttxy !== nothing
                (ttxx !== nothing && ttyy !== nothing && ttxy !== nothing) ||
                    throw(ArgumentError("checkpoint $path has partial tracer stress datasets"))
                (length(ttxx) == length(tx) && length(ttyy) == length(tx) &&
                 length(ttxy) == length(tx)) ||
                    throw(ArgumentError("checkpoint tracer stress lengths do not match $(length(tx))"))
                ttxx = collect(Float64, ttxx)
                ttyy = collect(Float64, ttyy)
                ttxy = collect(Float64, ttxy)
            end
            tracers = TracerSwarm(collect(Float64, tx), collect(Float64, ty),
                                  tC, fill((0, 0, 0), length(tx)), tnames,
                                  tchi === nothing ? nothing : collect(Float64, tchi),
                                  ttxx, ttyy, ttxy)
        end
        free_surface = nothing
        if haskey(f, "fs_top_h")
            fs_xs = _require_real_vector(f, "fs_xs", path)
            fs_top = _require_real_vector(f, "fs_top_h", path)
            fs_bot = _optional_real_vector(f, "fs_bot_h", path)
            fs_kind = haskey(attrs, "fs_kind") ?
                      _as_string_attr(attrs["fs_kind"], "fs_kind", path) :
                      "FreeSurfaceBox"
            fs_ale_sm = haskey(attrs, "fs_ale_smoothing") ?
                        Symbol(_as_string_attr(attrs["fs_ale_smoothing"], "fs_ale_smoothing", path)) :
                        :linear
            fs_ale_sw = haskey(attrs, "fs_ale_stiff_wall") ?
                        _as_real_attr(attrs["fs_ale_stiff_wall"], "fs_ale_stiff_wall", path) :
                        0.0
            fs_h_res = haskey(attrs, "fs_h_res") ?
                       _as_int_attr(attrs["fs_h_res"], "fs_h_res", path) : 17
            fs_bot_v = fs_bot === nothing ? zeros(Float64, length(fs_xs)) :
                       collect(Float64, fs_bot)
            if fs_kind == "FreeSurfaceAnnulus"
                fs_R0 = _require_real_attr(f, "fs_R0", path)
                fs_R1 = _require_real_attr(f, "fs_R1", path)
                fs_Phi = _require_real_attr(f, "fs_Phi", path)
                fs_seam = haskey(attrs, "fs_seam") ?
                          Symbol(_as_string_attr(attrs["fs_seam"], "fs_seam", path)) :
                          :wall
                fs_bc = haskey(attrs, "fs_spline_bc") ?
                        Symbol(_as_string_attr(attrs["fs_spline_bc"], "fs_spline_bc", path)) :
                        (fs_seam === :periodic ? :periodic : :clamped)
                free_surface = FreeSurfaceAnnulus(fs_R0, fs_R1, fs_Phi,
                                                  collect(Float64, fs_xs),
                                                  collect(Float64, fs_top);
                                                  bot_h=fs_bot_v,
                                                  seam=fs_seam,
                                                  spline_bc=fs_bc,
                                                  ale_smoothing=fs_ale_sm,
                                                  ale_stiff_wall=fs_ale_sw,
                                                  nr_h=fs_h_res)
            elseif fs_kind == "FreeSurfaceBox"
                fs_bc = haskey(attrs, "fs_spline_bc") ?
                        Symbol(_as_string_attr(attrs["fs_spline_bc"], "fs_spline_bc", path)) :
                        :clamped
                free_surface = FreeSurfaceBox(qt.Lx, collect(Float64, fs_xs),
                                              collect(Float64, fs_top);
                                              bot_h=fs_bot_v, spline_bc=fs_bc,
                                              ale_smoothing=fs_ale_sm,
                                              ale_stiff_wall=fs_ale_sw,
                                              ny_h=fs_h_res)
            else
                throw(ArgumentError("checkpoint $path has unknown fs_kind = $(repr(fs_kind))"))
            end
        end
        cfg = haskey(attrs, "config") ?
              parse_config_string(_as_string_attr(attrs["config"], "config", path)) :
              Dict{String,String}()
        cool = _load_cooldown(f)
        vstale = haskey(attrs, "velocity_stale") &&
                 _as_int_attr(attrs["velocity_stale"], "velocity_stale", path) != 0
        t_val = _require_real_attr(f, "t", path)
        dt_val = _require_real_attr(f, "dt", path)
        dt_prev_val = _require_real_attr(f, "dt_prev", path)
        step_val = _require_int_attr(f, "step", path)
        p_val = _require_int_attr(f, "p", path)
        T_cmb_val = haskey(attrs, "T_cmb") ?
                    _as_real_attr(attrs["T_cmb"], "T_cmb", path) : nothing
        q_cmb_prev_val = haskey(attrs, "q_cmb_prev") ?
                         _as_real_attr(attrs["q_cmb_prev"], "q_cmb_prev", path) : nothing
        melt_ext_val = haskey(attrs, "melt_extracted") ?
                       _as_real_attr(attrs["melt_extracted"], "melt_extracted", path) : nothing
        p_val >= 1 ||
            throw(ArgumentError("checkpoint $path has invalid polynomial order p=$p_val"))
        dg_fields = nothing
        if haskey(f, "dg_vals")
            dg_raw = _read_dataset_raw(f, "dg_vals", path)
            nv_dg = (p_val + 1) * (p_val + 1)
            (dg_raw isa AbstractArray{<:Real,3} && !(eltype(dg_raw) <: Bool) &&
             size(dg_raw, 1) == nv_dg && size(dg_raw, 2) == nl && size(dg_raw, 3) >= 1) ||
                throw(ArgumentError("checkpoint $path has malformed `dg_vals` dataset " *
                                    "(expected ($nv_dg, $nl, ncomp) real array)"))
            ncomp_dg = size(dg_raw, 3)
            dg_names = if haskey(f, "dg_names")
                raw_dn = _read_dataset_raw(f, "dg_names", path)
                raw_dn isa AbstractVector{<:AbstractString} && length(raw_dn) == ncomp_dg ||
                    throw(ArgumentError("checkpoint $path has malformed `dg_names` dataset"))
                String[String(s) for s in raw_dn]
            else
                ["C$m" for m in 1:ncomp_dg]
            end
            dg_bounds = if haskey(f, "dg_bounds")
                raw_db = _read_dataset_raw(f, "dg_bounds", path)
                (raw_db isa AbstractMatrix{<:Real} && size(raw_db) == (2, ncomp_dg)) ||
                    throw(ArgumentError("checkpoint $path has malformed `dg_bounds` dataset"))
                Matrix{Float64}(raw_db)
            else
                repeat([0.0; 1.0], 1, ncomp_dg)
            end
            lidx_dg = Dict{NTuple{3,Int},Int}()
            sizehint!(lidx_dg, nl)
            for (li, lf) in enumerate(leaves)
                lidx_dg[lf] = li
            end
            dg_fields = DGField[
                DGField(p_val, p_val + 1, copy(leaves), copy(lidx_dg),
                        Matrix{Float64}(@view dg_raw[:, :, m]),
                        dg_names[m], (dg_bounds[1, m], dg_bounds[2, m]))
                for m in 1:ncomp_dg
            ]
        end
        comp_ev = nothing
        comp_ev_prev = nothing
        if haskey(f, "comp_ev")
            ev_raw = _read_dataset_raw(f, "comp_ev", path)
            (ev_raw isa AbstractMatrix{<:Real} && !(eltype(ev_raw) <: Bool) &&
             size(ev_raw, 1) == ntheta && size(ev_raw, 2) >= 1) ||
                throw(ArgumentError("checkpoint $path has malformed `comp_ev` dataset"))
            ncomp_ev = size(ev_raw, 2)
            comp_ev = Vector{Float64}[collect(Float64, @view ev_raw[:, m]) for m in 1:ncomp_ev]
            if haskey(f, "comp_ev_prev")
                evp_raw = _read_dataset_raw(f, "comp_ev_prev", path)
                (evp_raw isa AbstractMatrix{<:Real} && !(eltype(evp_raw) <: Bool) &&
                 size(evp_raw) == (ntheta, ncomp_ev)) ||
                    throw(ArgumentError("checkpoint $path has malformed `comp_ev_prev` dataset"))
                comp_ev_prev = Vector{Float64}[collect(Float64, @view evp_raw[:, m]) for m in 1:ncomp_ev]
            end
        end
        (qt = qt,
         theta = theta,
         theta_prev = theta_prev,
         ux = ux,
         uz = uz,
         pv = pv,
         t = t_val,
         dt = dt_val,
         dt_prev = dt_prev_val,
         step = step_val,
         p = p_val,
         config = cfg,
         ev = ev,
         weak = weak,
         weak_prev = weak_prev,
         txx = txx,
         tyy = tyy,
         txy = txy,
         tracers = tracers,
         free_surface = free_surface,
         dg_fields = dg_fields,
         comp_ev = comp_ev,
         comp_ev_prev = comp_ev_prev,
         grain_size = grain_size,
         grain_size_prev = grain_size_prev,
         T_cmb = T_cmb_val,
         q_cmb_prev = q_cmb_prev_val,
         melt_extracted = melt_ext_val,
         cooldown = cool,
         velocity_stale = vstale,
         format_version = fmt_ver)
    end
end
