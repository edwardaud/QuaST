# Declarative TOML parameter cards for QuaST (using Julia stdlib `TOML`, zero
# third-party dependencies).
#
# Strict schema validation:
#   - Every top-level section and every key within a section is checked against
#     an explicit allowlist, throwing an actionable `ArgumentError` on typos or
#     unknown keys (matching ASPECT's ParameterHandler discipline).
#   - Symbolic parameters (`eta_law`, `bc`, `wall_bc`, `side_thermal`,
#     `comp_rule`, `weak_mode`, `latent_mode`, `maxwell_corotation`, `eos`,
#     `seam`, driver modes) are parsed from TOML strings and validated by the
#     underlying `Params`, `SemRefState`, `TosiLaw`, and geometry constructors.
#   - Native TOML v1.0 `inf` / `-inf` literals round-trip cleanly as Float64.

"""
    TOML_CARD_SCHEMA_VERSION

Current schema version integer (`1`) for QuaST declarative TOML parameter cards
read and written by [`parse_toml_card`](@ref), [`load_toml_card`](@ref), and
[`save_toml_card`](@ref).
"""
const TOML_CARD_SCHEMA_VERSION = 1

const _TOML_ALLOWED_SECTIONS = Set([
    "meta", "geometry", "mesh", "physics", "rheology",
    "tosi", "refstate", "phases", "driver", "amr", "tracers",
])

const _TOML_META_KEYS = Set(["name", "description", "schema_version"])
const _TOML_GEOM_KEYS = Set(["type", "Lx", "A", "b", "a", "R0", "R1", "Phi", "seam"])
const _TOML_MESH_KEYS = Set(["p", "maxlevel", "cells_x", "cells_y", "uniform_level", "seam"])

const _TOML_PHYSICS_KEYS = Set([
    "Ra", "H", "H_half_life", "bc", "wall_bc",
    "Twall_top", "Twall_bot", "side_thermal", "Twall_left", "Twall_right",
    "top_thermal", "bot_thermal", "qwall_top", "qwall_bot",
    "robin_alpha_top", "robin_alpha_bot",
    "Di", "heating_adiabatic", "heating_dissipation",
    "rho_heating", "rho_cp", "rho_ref_weight",
    "compress_p", "compress_gamma", "deviatoric",
    "latent_L", "latent_mode",
    "shear_modulus", "maxwell_corotation",
    "comp_B", "deta_C", "supg", "div_penalty",
])

const _TOML_RHEOLOGY_KEYS = Set([
    "eta_law", "deta_T", "eta_b", "eta_c", "eta_E", "eta_T0",
    "eta_const", "eta_min", "eta_max", "eta_soft", "eta_ref",
    "comp_Ad", "comp_Ed", "comp_Vd", "comp_As", "comp_Es", "comp_Vs",
    "comp_n", "comp_Tcut", "comp_eps_min", "comp_rule",
    "yield_c", "yield_phi", "yield_taumax", "yield_eps_min", "yield_damper",
    "yield_c_grad", "yield_mu_grad",
    "weak_f", "weak_eps_ref", "weak_heal_time", "weak_mode",
])

const _TOML_TOSI_KEYS = Set([
    "etaT", "etaZ", "eta_star", "sigma_y", "eta_init",
    "eta0", "eta_min", "eta_max", "z_is_depth",
])

const _TOML_REFSTATE_KEYS = Set([
    "Tsurf", "alpha", "cp", "g", "rho0", "eos", "nz", "K0", "K0prime",
])

const _TOML_PHASE_KEYS = Set([
    "z0", "width", "slope", "Tref", "drho", "B", "latent",
])

const _TOML_DRIVER_KEYS = Set([
    "dt0", "dtmax", "dtmin", "dt_growth", "cfl", "cfl_tol",
    "tstop", "maxsteps", "linear", "stokes_tol", "stokes_scaling",
    "mg_tol", "mg_threads", "maxpic", "pic_tol", "pic_relax",
    "pic_mode", "pic_reject", "advection", "ev", "ev_cmax", "ev_alpha",
    "mass_form", "latent_scheme", "nu_cbf", "extdiag", "nu_undefined",
    "steady_tol", "steady_window", "tmin", "restart_physics",
    "checkpoint_every", "verbose",
])

const _TOML_AMR_KEYS = Set([
    "amr_every", "amr_passes", "initial_refine", "refine_frac", "coarsen_frac",
    "max_leaves", "max_level", "wall_min_level", "wall_strip", "symmetry",
    "transfer_mode", "amr_hysteresis", "amr_coarsen_gate", "amr_cap_aware",
    "amr_indicator", "amr_policy",
])

const _TOML_TRACER_KEYS = Set([
    "per_leaf", "placement", "seed", "names",
    "tracer_scheme", "tracer_projection", "tracer_clamp",
    "tracer_min_per_leaf", "tracer_max_per_leaf", "tracer_substeps",
    "comp_B_fields", "deta_C_fields",
])

const _TOML_SYMBOL_KEYS = Set([
    "eta_law", "bc", "side_thermal", "top_thermal", "bot_thermal",
    "latent_mode", "comp_rule", "weak_mode",
    "maxwell_corotation", "eos", "seam", "linear", "stokes_scaling",
    "pic_mode", "pic_reject", "advection", "mass_form", "latent_scheme",
    "nu_undefined", "restart_physics", "symmetry", "transfer_mode",
    "amr_indicator", "amr_policy", "placement", "tracer_scheme",
    "tracer_projection",
])

function _toml_check_keys(tbl::AbstractDict, allowed::Set{String}, section::String)
    for k in keys(tbl)
        ks = String(k)
        ks in allowed || throw(ArgumentError(
            "unknown key \"$ks\" in TOML section [$section] " *
            "(allowed: $(join(sort(collect(allowed)), ", ")))"))
    end
end

function _toml_get_table(raw::Dict{String,Any}, section::String)
    haskey(raw, section) || return nothing
    v = raw[section]
    v isa AbstractDict || throw(ArgumentError(
        "TOML section [$section] must be a table (got $(typeof(v)))"))
    return v
end

function _toml_as_symbol(v, key::String)
    v isa AbstractString || throw(ArgumentError(
        "TOML key \"$key\" must be a string naming a Symbol (got $(typeof(v)))"))
    isempty(v) && throw(ArgumentError("TOML key \"$key\" must be a non-empty string"))
    return Symbol(v)
end

function _toml_as_float(v, key::String)
    v isa Real && !(v isa Bool) || throw(ArgumentError(
        "TOML key \"$key\" must be a number (got $(typeof(v)))"))
    return Float64(v)
end

function _toml_as_int(v, key::String)
    v isa Integer && !(v isa Bool) || throw(ArgumentError(
        "TOML key \"$key\" must be an integer (got $(typeof(v)))"))
    return Int(v)
end

function _toml_as_bool(v, key::String)
    v isa Bool || throw(ArgumentError(
        "TOML key \"$key\" must be a boolean (got $(typeof(v)))"))
    return v
end

function _toml_parse_geometry(tbl)
    tbl === nothing && return CartesianBox(1.0)
    _toml_check_keys(tbl, _TOML_GEOM_KEYS, "geometry")
    gtype = String(get(tbl, "type", "CartesianBox"))
    if gtype == "CartesianBox"
        for bad in ("A", "b", "a", "R0", "R1", "Phi", "seam")
            haskey(tbl, bad) && throw(ArgumentError(
                "geometry key \"$bad\" is not valid for CartesianBox"))
        end
        Lx = _toml_as_float(get(tbl, "Lx", 1.0), "geometry.Lx")
        return CartesianBox(Lx)
    elseif gtype == "AffineBox"
        for bad in ("a", "R0", "R1", "Phi", "seam")
            haskey(tbl, bad) && throw(ArgumentError(
                "geometry key \"$bad\" is not valid for AffineBox"))
        end
        A_raw = get(tbl, "A", [1.0, 0.0, 0.0, 1.0])
        b_raw = get(tbl, "b", [0.0, 0.0])
        (A_raw isa AbstractVector && length(A_raw) == 4) || throw(ArgumentError(
            "geometry.A must be a 4-element array [A11, A12, A21, A22]"))
        (b_raw isa AbstractVector && length(b_raw) == 2) || throw(ArgumentError(
            "geometry.b must be a 2-element array [b1, b2]"))
        A = ntuple(i -> _toml_as_float(A_raw[i], "geometry.A[$i]"), 4)
        b = ntuple(i -> _toml_as_float(b_raw[i], "geometry.b[$i]"), 2)
        Lx = _toml_as_float(get(tbl, "Lx", 1.0), "geometry.Lx")
        return AffineBox(A, b, Lx)
    elseif gtype == "CurvedBox"
        for bad in ("A", "b", "R0", "R1", "Phi", "seam")
            haskey(tbl, bad) && throw(ArgumentError(
                "geometry key \"$bad\" is not valid for CurvedBox"))
        end
        a = _toml_as_float(get(tbl, "a", 0.0), "geometry.a")
        Lx = _toml_as_float(get(tbl, "Lx", 1.0), "geometry.Lx")
        return CurvedBox(a, Lx)
    elseif gtype == "PolarAnnulus"
        for bad in ("Lx", "A", "b", "a")
            haskey(tbl, bad) && throw(ArgumentError(
                "geometry key \"$bad\" is not valid for PolarAnnulus"))
        end
        R0 = _toml_as_float(get(tbl, "R0", 1.22), "geometry.R0")
        R1 = _toml_as_float(get(tbl, "R1", 2.22), "geometry.R1")
        Phi = _toml_as_float(get(tbl, "Phi", 0.5 * pi), "geometry.Phi")
        seam = _toml_as_symbol(get(tbl, "seam", "wall"), "geometry.seam")
        return PolarAnnulus(R0, R1, Phi; seam=seam)
    else
        throw(ArgumentError(
            "unknown geometry.type \"$gtype\" (expected CartesianBox, AffineBox, CurvedBox, or PolarAnnulus)"))
    end
end

function _toml_parse_mesh(tbl, geom::AbstractGeometry)
    default_seam = (geom isa PolarAnnulus && geom.seam === :periodic) ? :periodic : :none
    if tbl === nothing
        return (p=2, maxlevel=4, cells_x=1, cells_y=1,
                uniform_level=0, seam=default_seam)
    end
    _toml_check_keys(tbl, _TOML_MESH_KEYS, "mesh")
    p = _toml_as_int(get(tbl, "p", 2), "mesh.p")
    p >= 2 || throw(ArgumentError("mesh.p must be >= 2 (got $p)"))
    maxlevel = _toml_as_int(get(tbl, "maxlevel", 4), "mesh.maxlevel")
    maxlevel >= 0 || throw(ArgumentError("mesh.maxlevel must be >= 0 (got $maxlevel)"))
    cells_x = _toml_as_int(get(tbl, "cells_x", 1), "mesh.cells_x")
    cells_y = _toml_as_int(get(tbl, "cells_y", 1), "mesh.cells_y")
    (cells_x >= 1 && cells_y >= 1) || throw(ArgumentError(
        "mesh.cells_x and mesh.cells_y must be >= 1"))
    uniform_level = _toml_as_int(get(tbl, "uniform_level", 0), "mesh.uniform_level")
    (0 <= uniform_level <= maxlevel) || throw(ArgumentError(
        "mesh.uniform_level ($uniform_level) must lie in 0:mesh.maxlevel ($maxlevel)"))
    seam = haskey(tbl, "seam") ? _toml_as_symbol(tbl["seam"], "mesh.seam") : default_seam
    seam in (:none, :periodic) || throw(ArgumentError(
        "mesh.seam must be \"none\" or \"periodic\" (got :$seam)"))
    return (p=p, maxlevel=maxlevel, cells_x=cells_x, cells_y=cells_y,
            uniform_level=uniform_level, seam=seam)
end

function _toml_parse_tosi(tbl)
    tbl === nothing && return nothing
    _toml_check_keys(tbl, _TOML_TOSI_KEYS, "tosi")
    kw = Dict{Symbol,Any}()
    for (k, v) in tbl
        ks = String(k)
        kw[Symbol(ks)] = ks == "z_is_depth" ? _toml_as_bool(v, "tosi.$ks") :
                                              _toml_as_float(v, "tosi.$ks")
    end
    return TosiLaw(; kw...)
end

function _toml_parse_refstate(tbl)
    tbl === nothing && return nothing
    _toml_check_keys(tbl, _TOML_REFSTATE_KEYS, "refstate")
    kw = Dict{Symbol,Any}()
    for (k, v) in tbl
        ks = String(k)
        if ks == "eos"
            kw[:eos] = _toml_as_symbol(v, "refstate.eos")
        elseif ks == "nz"
            kw[:nz] = _toml_as_int(v, "refstate.nz")
        else
            kw[Symbol(ks)] = _toml_as_float(v, "refstate.$ks")
        end
    end
    return SemRefState(; kw...)
end

function _toml_parse_phases(raw::Dict{String,Any})
    haskey(raw, "phases") || return PhaseTransition[]
    arr = raw["phases"]
    arr isa AbstractVector || throw(ArgumentError(
        "TOML [[phases]] must be an array of tables (got $(typeof(arr)))"))
    out = PhaseTransition[]
    for (idx, item) in enumerate(arr)
        item isa AbstractDict || throw(ArgumentError(
            "TOML phases[$idx] must be a table"))
        _toml_check_keys(item, _TOML_PHASE_KEYS, "phases[$idx]")
        for req in ("z0", "width", "slope", "Tref", "drho", "B")
            haskey(item, req) || throw(ArgumentError(
                "TOML phases[$idx] is missing required key \"$req\""))
        end
        lat = haskey(item, "latent") ? _toml_as_float(item["latent"], "phases[$idx].latent") : nothing
        push!(out, PhaseTransition(
            _toml_as_float(item["z0"], "phases[$idx].z0"),
            _toml_as_float(item["width"], "phases[$idx].width"),
            _toml_as_float(item["slope"], "phases[$idx].slope"),
            _toml_as_float(item["Tref"], "phases[$idx].Tref"),
            _toml_as_float(item["drho"], "phases[$idx].drho"),
            _toml_as_float(item["B"], "phases[$idx].B"),
            lat))
    end
    return out
end

function _toml_parse_value(ks::String, v, section::String)
    if ks == "wall_bc"
        (v isa AbstractVector && length(v) == 4) || throw(ArgumentError(
            "TOML $section.wall_bc must be a 4-element string array"))
        return ntuple(i -> _toml_as_symbol(v[i], "$section.wall_bc[$i]"), 4)
    elseif ks == "tracer_clamp"
        (v isa AbstractVector && length(v) == 2) || throw(ArgumentError(
            "TOML $section.tracer_clamp must be a 2-element numeric array [lo, hi]"))
        return (_toml_as_float(v[1], "$section.tracer_clamp[1]"),
                _toml_as_float(v[2], "$section.tracer_clamp[2]"))
    elseif ks in ("comp_B_fields", "deta_C_fields")
        v isa AbstractVector || throw(ArgumentError(
            "TOML $section.$ks must be a numeric array"))
        return Float64[_toml_as_float(x, "$section.$ks") for x in v]
    elseif ks == "names"
        v isa AbstractVector || throw(ArgumentError(
            "TOML $section.names must be an array of strings"))
        for x in v
            x isa AbstractString && !isempty(x) || throw(ArgumentError(
                "TOML $section.names entries must be non-empty strings"))
        end
        return String[String(x) for x in v]
    elseif ks in _TOML_SYMBOL_KEYS
        return _toml_as_symbol(v, "$section.$ks")
    elseif v isa Bool
        return v
    elseif v isa Integer
        return Int(v)
    elseif v isa Real
        return Float64(v)
    else
        throw(ArgumentError(
            "unsupported value type $(typeof(v)) for TOML key \"$section.$ks\""))
    end
end

"""
    parse_toml_card(text::AbstractString) -> NamedTuple

Parse and strictly validate a QuaST TOML parameter card string (using Julia's
standard-library `TOML` parser).

Allowed top-level sections: `[meta]`, `[geometry]`, `[mesh]`, `[physics]`,
`[rheology]`, `[tosi]`, `[refstate]`, `[[phases]]`, `[driver]`, `[amr]`, and
`[tracers]`. Any unknown section or key raises an `ArgumentError`.

Returns a `NamedTuple` with fields:
- `params::Params`: validated physical/rheology parameter card,
- `geom::AbstractGeometry`: constructed domain geometry,
- `phases::Vector{PhaseTransition}`: phase transition list (may be empty),
- `mesh::NamedTuple`: `(p, maxlevel, cells_x, cells_y, uniform_level, seam)`,
- `driver::NamedTuple`: keyword arguments ready to splat into
  [`run_semquad_simulation`](@ref) (merging `[driver]`, `[amr]`, and
  driver-level keys from `[tracers]`),
- `tracers::NamedTuple`: tracer initialisation settings (`per_leaf`, `placement`,
  `seed`, `names`) when `[tracers]` is present (empty `NamedTuple()` otherwise),
- `meta::NamedTuple`: `(name, description, schema_version)`,
- `raw::Dict{String,Any}`: raw parsed TOML dictionary.
"""
function parse_toml_card(text::AbstractString)
    raw = TOML.parse(String(text))
    for k in keys(raw)
        k in _TOML_ALLOWED_SECTIONS || throw(ArgumentError(
            "unknown top-level TOML section [$k] " *
            "(allowed: $(join(sort(collect(_TOML_ALLOWED_SECTIONS)), ", ")))"))
    end

    # [meta]
    meta_tbl = _toml_get_table(raw, "meta")
    meta = (name="", description="", schema_version=TOML_CARD_SCHEMA_VERSION)
    if meta_tbl !== nothing
        _toml_check_keys(meta_tbl, _TOML_META_KEYS, "meta")
        sv = haskey(meta_tbl, "schema_version") ?
             _toml_as_int(meta_tbl["schema_version"], "meta.schema_version") :
             TOML_CARD_SCHEMA_VERSION
        sv == TOML_CARD_SCHEMA_VERSION || throw(ArgumentError(
            "unsupported TOML card schema_version=$sv (supported: $TOML_CARD_SCHEMA_VERSION)"))
        nm = haskey(meta_tbl, "name") ? String(meta_tbl["name"]) : ""
        desc = haskey(meta_tbl, "description") ? String(meta_tbl["description"]) : ""
        meta = (name=nm, description=desc, schema_version=sv)
    end

    # [geometry] & [mesh]
    geom = _toml_parse_geometry(_toml_get_table(raw, "geometry"))
    mesh = _toml_parse_mesh(_toml_get_table(raw, "mesh"), geom)

    # [tosi], [refstate], [[phases]]
    tosi = _toml_parse_tosi(_toml_get_table(raw, "tosi"))
    refstate = _toml_parse_refstate(_toml_get_table(raw, "refstate"))
    phases = _toml_parse_phases(raw)

    # [physics] + [rheology] -> Params
    pkw = Dict{Symbol,Any}()
    phys_tbl = _toml_get_table(raw, "physics")
    if phys_tbl !== nothing
        _toml_check_keys(phys_tbl, _TOML_PHYSICS_KEYS, "physics")
        for (k, v) in phys_tbl
            ks = String(k)
            pkw[Symbol(ks)] = _toml_parse_value(ks, v, "physics")
        end
    end
    rheo_tbl = _toml_get_table(raw, "rheology")
    if rheo_tbl !== nothing
        _toml_check_keys(rheo_tbl, _TOML_RHEOLOGY_KEYS, "rheology")
        for (k, v) in rheo_tbl
            ks = String(k)
            pkw[Symbol(ks)] = _toml_parse_value(ks, v, "rheology")
        end
    end
    tosi !== nothing && (pkw[:tosi] = tosi)
    refstate !== nothing && (pkw[:refstate] = refstate)
    params = Params(; pkw...)

    # [driver] + [amr] + driver-level [tracers] keys -> driver NamedTuple
    dkw = Pair{Symbol,Any}[]
    drv_tbl = _toml_get_table(raw, "driver")
    if drv_tbl !== nothing
        _toml_check_keys(drv_tbl, _TOML_DRIVER_KEYS, "driver")
        for k in sort(collect(keys(drv_tbl)))
            ks = String(k)
            push!(dkw, Symbol(ks) => _toml_parse_value(ks, drv_tbl[k], "driver"))
        end
    end
    amr_tbl = _toml_get_table(raw, "amr")
    if amr_tbl !== nothing
        _toml_check_keys(amr_tbl, _TOML_AMR_KEYS, "amr")
        for k in sort(collect(keys(amr_tbl)))
            ks = String(k)
            push!(dkw, Symbol(ks) => _toml_parse_value(ks, amr_tbl[k], "amr"))
        end
    end
    tr_init_pairs = Pair{Symbol,Any}[]
    tr_tbl = _toml_get_table(raw, "tracers")
    if tr_tbl !== nothing
        _toml_check_keys(tr_tbl, _TOML_TRACER_KEYS, "tracers")
        for k in sort(collect(keys(tr_tbl)))
            ks = String(k)
            val = _toml_parse_value(ks, tr_tbl[k], "tracers")
            if ks in ("per_leaf", "placement", "seed", "names")
                push!(tr_init_pairs, Symbol(ks) => val)
            else
                push!(dkw, Symbol(ks) => val)
            end
        end
    end
    driver_nt = NamedTuple(dkw)
    tracers_nt = NamedTuple(tr_init_pairs)

    return (params=params, geom=geom, phases=phases, mesh=mesh,
            driver=driver_nt, tracers=tracers_nt, meta=meta, raw=raw)
end

"""
    load_toml_card(path::AbstractString) -> NamedTuple

Read a TOML parameter card file from `path` and parse it via
[`parse_toml_card`](@ref).
"""
function load_toml_card(path::AbstractString)
    isfile(path) || throw(ArgumentError("TOML card file not found: $path"))
    return parse_toml_card(read(path, String))
end

"""
    make_card_mesh(card) -> (qt::Quadtree, sq::SemQuad)

Construct the initial [`Quadtree`](@ref) (uniformly refined to
`card.mesh.uniform_level` and checked for seam compatibility with `card.geom`)
and [`SemQuad`](@ref) space described by a parsed TOML card.
"""
function make_card_mesh(card)
    m = card.mesh
    g = card.geom
    qt = if g isa PolarAnnulus
        Quadtree(m.maxlevel; cells_x=m.cells_x, cells_y=m.cells_y, seam=m.seam)
    else
        Quadtree(m.maxlevel; Lx=g.Lx, cells_x=m.cells_x, cells_y=m.cells_y,
                 seam=m.seam)
    end
    check_seam_compat(qt, g)
    for _ in 1:m.uniform_level
        for lf in collect(qt.leaves)
            refine!(qt, lf)
        end
    end
    balance!(qt)
    sq = make_semquad(qt, m.p; geom=g)
    return (qt=qt, sq=sq)
end

# Convert Julia values into TOML-serializable primitives.
function _toml_encode_val(v)
    v isa Symbol && return String(v)
    v isa Tuple && return [_toml_encode_val(x) for x in v]
    v isa AbstractVector && return [_toml_encode_val(x) for x in v]
    return v
end

"""
    save_toml_card(path, pr::Params; geom=CartesianBox(1.0),
                   phases=PhaseTransition[], mesh=nothing, driver=NamedTuple(),
                   tracers=NamedTuple(), meta=NamedTuple(),
                   ignore_closures=false) -> String
    save_toml_card(path, card::NamedTuple; ignore_closures=false) -> String

Serialize a QuaST parameter card to a deterministic TOML v1.0 file that
round-trips cleanly through [`load_toml_card`](@ref).

Because arbitrary Julia function closures (`eta_custom`, `eta_multiplier`,
`rho_multiplier`, `wall_u`, `wall_un`, `wall_t`, `wall_tn`, or
`refstate.rho_fun`) cannot be represented faithfully in static TOML,
`save_toml_card` throws an `ArgumentError` if any of them is active unless
`ignore_closures = true` is passed explicitly.

Returns `String(path)`.
"""
function save_toml_card(path::AbstractString, pr::Params;
                        geom::AbstractGeometry=CartesianBox(1.0),
                        phases::AbstractVector{PhaseTransition}=PhaseTransition[],
                        mesh=nothing, driver=NamedTuple(),
                        tracers=NamedTuple(), meta=NamedTuple(),
                        ignore_closures::Bool=false)
    if !ignore_closures
        bad = String[]
        pr.eta_custom !== nothing && push!(bad, "eta_custom")
        pr.eta_multiplier !== nothing && push!(bad, "eta_multiplier")
        pr.rho_multiplier !== nothing && push!(bad, "rho_multiplier")
        pr.k_fun !== nothing && push!(bad, "k_fun")
        pr.H_fun !== nothing && push!(bad, "H_fun")
        pr.G_fun !== nothing && push!(bad, "G_fun")
        any(!isnothing, pr.wall_u) && push!(bad, "wall_u")
        any(!isnothing, pr.wall_un) && push!(bad, "wall_un")
        any(!isnothing, pr.wall_t) && push!(bad, "wall_t")
        any(!isnothing, pr.wall_tn) && push!(bad, "wall_tn")
        pr.refstate !== nothing && pr.refstate.rho_fun !== nothing &&
            push!(bad, "refstate.rho_fun")
        isempty(bad) || throw(ArgumentError(
            "save_toml_card cannot serialize Julia closure field(s): " *
            "$(join(bad, ", ")). Pass ignore_closures=true to omit them explicitly."))
    end

    root = Dict{String,Any}()

    # [meta]
    meta_d = Dict{String,Any}("schema_version" => TOML_CARD_SCHEMA_VERSION)
    if meta isa NamedTuple || meta isa AbstractDict
        for (k, v) in pairs(meta)
            ks = String(k)
            ks in _TOML_META_KEYS || throw(ArgumentError("unknown meta key \"$ks\""))
            ks == "schema_version" && continue
            isempty(String(v)) || (meta_d[ks] = String(v))
        end
    end
    root["meta"] = meta_d

    # [geometry]
    gd = Dict{String,Any}("type" => String(geometry_name(geom)))
    if geom isa CartesianBox
        gd["Lx"] = geom.Lx
    elseif geom isa AffineBox
        gd["A"] = Float64[geom.A...]
        gd["b"] = Float64[geom.b...]
        gd["Lx"] = geom.Lx
    elseif geom isa CurvedBox
        gd["a"] = geom.a
        gd["Lx"] = geom.Lx
    elseif geom isa PolarAnnulus
        gd["R0"] = geom.R0
        gd["R1"] = geom.R1
        gd["Phi"] = getfield(geom, 3)   # angular span (PolarAnnulus field 3)
        gd["seam"] = String(geom.seam)
    else
        throw(ArgumentError("save_toml_card: unsupported geometry type $(typeof(geom))"))
    end
    root["geometry"] = gd

    # [mesh]
    if mesh !== nothing
        md = Dict{String,Any}()
        for (k, v) in pairs(mesh)
            ks = String(k)
            ks in _TOML_MESH_KEYS || throw(ArgumentError("unknown mesh key \"$ks\""))
            md[ks] = _toml_encode_val(v)
        end
        root["mesh"] = md
    end

    # [physics] & [rheology]
    phys_d = Dict{String,Any}()
    for k in sort(collect(_TOML_PHYSICS_KEYS))
        phys_d[k] = _toml_encode_val(getfield(pr, Symbol(k)))
    end
    root["physics"] = phys_d

    rheo_d = Dict{String,Any}()
    for k in sort(collect(_TOML_RHEOLOGY_KEYS))
        rheo_d[k] = _toml_encode_val(getfield(pr, Symbol(k)))
    end
    root["rheology"] = rheo_d

    # [tosi]
    if pr.tosi !== nothing
        td = Dict{String,Any}()
        for k in sort(collect(_TOML_TOSI_KEYS))
            td[k] = _toml_encode_val(getfield(pr.tosi, Symbol(k)))
        end
        root["tosi"] = td
    end

    # [refstate]
    if pr.refstate !== nothing
        rs = pr.refstate
        rd = Dict{String,Any}(
            "Tsurf" => rs.Tsurf, "alpha" => rs.alpha, "cp" => rs.cp,
            "g" => rs.g, "rho0" => rs.rho0,
        )
        if rs.prof === nothing
            rd["eos"] = "analytic"
        else
            rd["eos"] = String(rs.prof.eos)
            rd["nz"] = length(rs.prof.z)
            if rs.prof.eos === :murnaghan
                rd["K0"] = rs.prof.K0
                rd["K0prime"] = rs.prof.K0prime
            end
        end
        root["refstate"] = rd
    end

    # [[phases]]
    if !isempty(phases)
        pa = Dict{String,Any}[]
        for pt in phases
            pd = Dict{String,Any}(
                "z0" => pt.z0, "width" => pt.width, "slope" => pt.slope,
                "Tref" => pt.Tref, "drho" => pt.drho, "B" => pt.B,
            )
            pt.latent !== nothing && (pd["latent"] = pt.latent)
            push!(pa, pd)
        end
        root["phases"] = pa
    end

    # [driver], [amr], [tracers]
    drv_d = Dict{String,Any}()
    amr_d = Dict{String,Any}()
    tr_d = Dict{String,Any}()
    for (k, v) in pairs(driver)
        v === nothing && continue
        ks = String(k)
        if ks in _TOML_DRIVER_KEYS
            drv_d[ks] = _toml_encode_val(v)
        elseif ks in _TOML_AMR_KEYS
            amr_d[ks] = _toml_encode_val(v)
        elseif ks in _TOML_TRACER_KEYS
            tr_d[ks] = _toml_encode_val(v)
        else
            throw(ArgumentError("unknown driver/amr/tracer key \"$ks\" in save_toml_card"))
        end
    end
    for (k, v) in pairs(tracers)
        v === nothing && continue
        ks = String(k)
        ks in _TOML_TRACER_KEYS || throw(ArgumentError("unknown tracer key \"$ks\""))
        tr_d[ks] = _toml_encode_val(v)
    end
    isempty(drv_d) || (root["driver"] = drv_d)
    isempty(amr_d) || (root["amr"] = amr_d)
    isempty(tr_d) || (root["tracers"] = tr_d)

    dir = dirname(abspath(path))
    isdir(dir) || mkpath(dir)
    open(path, "w") do io
        TOML.print(io, root; sorted=true)
    end
    return String(path)
end

function save_toml_card(path::AbstractString, card::NamedTuple;
                        ignore_closures::Bool=false)
    return save_toml_card(path, card.params;
                          geom=card.geom,
                          phases=card.phases,
                          mesh=card.mesh,
                          driver=card.driver,
                          tracers=card.tracers,
                          meta=card.meta,
                          ignore_closures=ignore_closures)
end
