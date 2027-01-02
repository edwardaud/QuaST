function _toml_parse_geometry(tbl)
    tbl === nothing && return CartesianBox(1.0)
    _toml_check_keys(tbl, _TOML_GEOM_KEYS, "geometry")
    gtype = String(get(tbl, "type", "CartesianBox"))
    if gtype == "CartesianBox"
        for bad in ("A", "b", "a", "R0", "R1", "Phi", "phi_min", "phi_max", "xs", "phis", "top_h", "bot_h", "nx", "nphi", "spline_bc", "ale_smoothing", "ale_stiff_wall", "ny_h", "nr_h")
            haskey(tbl, bad) && throw(ArgumentError(
                "geometry key \"$bad\" is not valid for CartesianBox"))
        end
        Lx = _toml_as_float(get(tbl, "Lx", 1.0), "geometry.Lx")
        seam = _toml_as_symbol(get(tbl, "seam", "none"), "geometry.seam")
        return CartesianBox(Lx; seam=seam)
    elseif gtype == "AffineBox"
        for bad in ("a", "R0", "R1", "Phi", "seam", "phi_min", "phi_max", "xs", "phis", "top_h", "bot_h", "nx", "nphi", "spline_bc", "ale_smoothing", "ale_stiff_wall", "ny_h", "nr_h")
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
        for bad in ("A", "b", "R0", "R1", "Phi", "seam", "phi_min", "phi_max", "xs", "phis", "top_h", "bot_h", "nx", "nphi", "spline_bc", "ale_smoothing", "ale_stiff_wall", "ny_h", "nr_h")
            haskey(tbl, bad) && throw(ArgumentError(
                "geometry key \"$bad\" is not valid for CurvedBox"))
        end
        a = _toml_as_float(get(tbl, "a", 0.0), "geometry.a")
        Lx = _toml_as_float(get(tbl, "Lx", 1.0), "geometry.Lx")
        return CurvedBox(a, Lx)
    elseif gtype == "PolarAnnulus"
        for bad in ("Lx", "A", "b", "a", "phi_min", "phi_max", "xs", "phis", "top_h", "bot_h", "nx", "nphi", "spline_bc", "ale_smoothing", "ale_stiff_wall", "ny_h", "nr_h")
            haskey(tbl, bad) && throw(ArgumentError(
                "geometry key \"$bad\" is not valid for PolarAnnulus"))
        end
        R0 = _toml_as_float(get(tbl, "R0", 1.22), "geometry.R0")
        R1 = _toml_as_float(get(tbl, "R1", 2.22), "geometry.R1")
        seam = _toml_as_symbol(get(tbl, "seam", "wall"), "geometry.seam")
        Phi = _toml_as_float(get(tbl, "Phi", seam === :periodic ? 2.0 * pi : 0.5 * pi), "geometry.Phi")
        return PolarAnnulus(R0, R1, Phi; seam=seam)
    elseif gtype == "AxisymmetricShell"
        for bad in ("Lx", "A", "b", "a", "Phi", "seam", "xs", "phis", "top_h", "bot_h", "nx", "nphi", "spline_bc", "ale_smoothing", "ale_stiff_wall", "ny_h", "nr_h")
            haskey(tbl, bad) && throw(ArgumentError(
                "geometry key \"$bad\" is not valid for AxisymmetricShell"))
        end
        R0 = _toml_as_float(get(tbl, "R0", 1.22), "geometry.R0")
        R1 = _toml_as_float(get(tbl, "R1", 2.22), "geometry.R1")
        phi_min = _toml_as_float(get(tbl, "phi_min", -0.5 * pi), "geometry.phi_min")
        phi_max = _toml_as_float(get(tbl, "phi_max", 0.5 * pi), "geometry.phi_max")
        return AxisymmetricShell(R0, R1; phi_min=phi_min, phi_max=phi_max)
    elseif gtype == "FreeSurfaceBox"
        for bad in ("A", "b", "a", "R0", "R1", "Phi", "phi_min", "phi_max", "phis", "nphi", "nr_h")
            haskey(tbl, bad) && throw(ArgumentError(
                "geometry key \"$bad\" is not valid for FreeSurfaceBox"))
        end
        Lx = _toml_as_float(get(tbl, "Lx", 1.0), "geometry.Lx")
        seam = _toml_as_symbol(get(tbl, "seam", "none"), "geometry.seam")
        is_per = seam in (:periodic, :periodic_x)
        sbc = _toml_as_symbol(get(tbl, "spline_bc", is_per ? "periodic" : "clamped"),
                              "geometry.spline_bc")
        ale_sm = _toml_as_symbol(get(tbl, "ale_smoothing", "linear"), "geometry.ale_smoothing")
        ale_sw = _toml_as_float(get(tbl, "ale_stiff_wall", 0.0), "geometry.ale_stiff_wall")
        ny_h = _toml_as_int(get(tbl, "ny_h", 17), "geometry.ny_h")
        if haskey(tbl, "top_h") || haskey(tbl, "bot_h")
            th_raw = get(tbl, "top_h", nothing)
            bh_raw = get(tbl, "bot_h", nothing)
            th_raw === nothing || th_raw isa AbstractVector ||
                throw(ArgumentError("geometry.top_h must be a numeric array"))
            bh_raw === nothing || bh_raw isa AbstractVector ||
                throw(ArgumentError("geometry.bot_h must be a numeric array"))
            n_k = th_raw !== nothing ? length(th_raw) : length(bh_raw)
            th = th_raw !== nothing ?
                 Float64[_toml_as_float(v, "geometry.top_h") for v in th_raw] :
                 zeros(Float64, n_k)
            bh = bh_raw !== nothing ?
                 Float64[_toml_as_float(v, "geometry.bot_h") for v in bh_raw] :
                 zeros(Float64, n_k)
            if haskey(tbl, "xs")
                xs_raw = tbl["xs"]
                xs_raw isa AbstractVector || throw(ArgumentError("geometry.xs must be a numeric array"))
                xs = Float64[_toml_as_float(v, "geometry.xs") for v in xs_raw]
                return FreeSurfaceBox(Lx, xs, th; bot_h=bh, seam=seam, spline_bc=sbc,
                                      ale_smoothing=ale_sm, ale_stiff_wall=ale_sw, ny_h=ny_h)
            end
            return FreeSurfaceBox(Lx, th; bot_h=bh, seam=seam, spline_bc=sbc,
                                  ale_smoothing=ale_sm, ale_stiff_wall=ale_sw, ny_h=ny_h)
        else
            nx = _toml_as_int(get(tbl, "nx", 33), "geometry.nx")
            return FreeSurfaceBox(; Lx=Lx, nx=nx, seam=seam, spline_bc=sbc,
                                  ale_smoothing=ale_sm, ale_stiff_wall=ale_sw, ny_h=ny_h)
        end
    elseif gtype == "FreeSurfaceAnnulus"
        for bad in ("Lx", "A", "b", "a", "phi_min", "phi_max", "xs", "nx", "ny_h")
            haskey(tbl, bad) && throw(ArgumentError(
                "geometry key \"$bad\" is not valid for FreeSurfaceAnnulus"))
        end
        R0 = _toml_as_float(get(tbl, "R0", 1.22), "geometry.R0")
        R1 = _toml_as_float(get(tbl, "R1", 2.22), "geometry.R1")
        Phi = _toml_as_float(get(tbl, "Phi", 2.0 * pi), "geometry.Phi")
        seam = _toml_as_symbol(get(tbl, "seam", abs(Phi - 2.0 * pi) <= 1.0e-12 ? "periodic" : "wall"),
                               "geometry.seam")
        sbc = _toml_as_symbol(get(tbl, "spline_bc", seam === :periodic ? "periodic" : "clamped"),
                              "geometry.spline_bc")
        ale_sm = _toml_as_symbol(get(tbl, "ale_smoothing", "linear"), "geometry.ale_smoothing")
        ale_sw = _toml_as_float(get(tbl, "ale_stiff_wall", 0.0), "geometry.ale_stiff_wall")
        nr_h = _toml_as_int(get(tbl, "nr_h", 17), "geometry.nr_h")
        if haskey(tbl, "top_h") || haskey(tbl, "bot_h")
            th_raw = get(tbl, "top_h", nothing)
            bh_raw = get(tbl, "bot_h", nothing)
            th_raw === nothing || th_raw isa AbstractVector ||
                throw(ArgumentError("geometry.top_h must be a numeric array"))
            bh_raw === nothing || bh_raw isa AbstractVector ||
                throw(ArgumentError("geometry.bot_h must be a numeric array"))
            n_k = th_raw !== nothing ? length(th_raw) : length(bh_raw)
            th = th_raw !== nothing ?
                 Float64[_toml_as_float(v, "geometry.top_h") for v in th_raw] :
                 zeros(Float64, n_k)
            bh = bh_raw !== nothing ?
                 Float64[_toml_as_float(v, "geometry.bot_h") for v in bh_raw] :
                 zeros(Float64, n_k)
            if haskey(tbl, "phis")
                ph_raw = tbl["phis"]
                ph_raw isa AbstractVector || throw(ArgumentError("geometry.phis must be a numeric array"))
                phis = Float64[_toml_as_float(v, "geometry.phis") for v in ph_raw]
                return FreeSurfaceAnnulus(R0, R1, Phi, phis, th; bot_h=bh,
                                          seam=seam, spline_bc=sbc,
                                          ale_smoothing=ale_sm, ale_stiff_wall=ale_sw, nr_h=nr_h)
            end
            return FreeSurfaceAnnulus(R0, R1, Phi, th; bot_h=bh,
                                      seam=seam, spline_bc=sbc,
                                      ale_smoothing=ale_sm, ale_stiff_wall=ale_sw, nr_h=nr_h)
        else
            nphi = _toml_as_int(get(tbl, "nphi", 65), "geometry.nphi")
            return FreeSurfaceAnnulus(; R0=R0, R1=R1, Phi=Phi, nphi=nphi,
                                      seam=seam, spline_bc=sbc,
                                      ale_smoothing=ale_sm, ale_stiff_wall=ale_sw, nr_h=nr_h)
        end
    else
        throw(ArgumentError(
            "unknown geometry.type \"$gtype\" (expected CartesianBox, AffineBox, CurvedBox, PolarAnnulus, AxisymmetricShell, FreeSurfaceBox, or FreeSurfaceAnnulus)"))
    end
end

function _toml_default_mesh_cells(geom::AbstractGeometry, seam::Symbol)
    if seam === :periodic
        return (1, 2)
    elseif seam === :periodic_x
        if geom isa CartesianBox || geom isa FreeSurfaceBox
            r = rationalize(Int, geom.Lx; tol=1.0e-12)
            num, den = numerator(r), denominator(r)
            if num >= 1 && den >= 1 && max(num, den) <= 64
                k = cld(2, num)
                return (k * num, k * den)
            end
        end
        return (2, 1)
    end
    return (1, 1)
end

function _toml_parse_mesh(tbl, geom::AbstractGeometry)
    default_seam = _geom_tree_seam(geom)
    if tbl === nothing
        def_cx, def_cy = _toml_default_mesh_cells(geom, default_seam)
        return (p=2, pressure=:continuous, maxlevel=4, cells_x=def_cx, cells_y=def_cy,
                uniform_level=0, seam=default_seam)
    end
    _toml_check_keys(tbl, _TOML_MESH_KEYS, "mesh")
    p = _toml_as_int(get(tbl, "p", 2), "mesh.p")
    p >= 2 || throw(ArgumentError("mesh.p must be >= 2 (got $p)"))
    pressure = haskey(tbl, "pressure") ? _toml_as_symbol(tbl["pressure"], "mesh.pressure") : :continuous
    pressure in (:continuous, :discontinuous) || throw(ArgumentError(
        "mesh.pressure must be \"continuous\" or \"discontinuous\" (got :$pressure)"))
    maxlevel = _toml_as_int(get(tbl, "maxlevel", 4), "mesh.maxlevel")
    maxlevel >= 0 || throw(ArgumentError("mesh.maxlevel must be >= 0 (got $maxlevel)"))
    seam = haskey(tbl, "seam") ? _toml_as_symbol(tbl["seam"], "mesh.seam") : default_seam
    seam in (:none, :periodic, :periodic_x) || throw(ArgumentError(
        "mesh.seam must be \"none\", \"periodic\", or \"periodic_x\" (got :$seam)"))
    def_cx, def_cy = _toml_default_mesh_cells(geom, seam)
    cells_x = _toml_as_int(get(tbl, "cells_x", def_cx), "mesh.cells_x")
    cells_y = _toml_as_int(get(tbl, "cells_y", def_cy), "mesh.cells_y")
    (cells_x >= 1 && cells_y >= 1) || throw(ArgumentError(
        "mesh.cells_x and mesh.cells_y must be >= 1"))
    if seam === :periodic && cells_y < 2
        throw(ArgumentError("mesh.seam = \"periodic\" requires mesh.cells_y >= 2 (got $cells_y)"))
    elseif seam === :periodic_x && cells_x < 2
        throw(ArgumentError("mesh.seam = \"periodic_x\" requires mesh.cells_x >= 2 (got $cells_x)"))
    end
    uniform_level = _toml_as_int(get(tbl, "uniform_level", 0), "mesh.uniform_level")
    (0 <= uniform_level <= maxlevel) || throw(ArgumentError(
        "mesh.uniform_level ($uniform_level) must lie in 0:mesh.maxlevel ($maxlevel)"))
    return (p=p, pressure=pressure, maxlevel=maxlevel, cells_x=cells_x,
            cells_y=cells_y, uniform_level=uniform_level, seam=seam)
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

function _toml_parse_scales(tbl)
    tbl === nothing && return nothing
    _toml_check_keys(tbl, _TOML_SCALES_KEYS, "scales")
    kw = Dict{Symbol,Any}()
    for (k, v) in tbl
        ks = String(k)
        kw[Symbol(ks)] = _toml_as_float(v, "scales.$ks")
    end
    return MantleScales(; kw...)
end

function _toml_resolve_path(p::AbstractString, base_dir::AbstractString)
    isempty(p) && throw(ArgumentError("TOML table_path must be a non-empty string"))
    ps = String(p)
    return (isabspath(ps) || isempty(base_dir)) ? ps : normpath(joinpath(base_dir, ps))
end

function _toml_parse_refstate(tbl, scales::Union{Nothing,MantleScales},
                              base_dir::AbstractString)
    tbl === nothing && return nothing
    _toml_check_keys(tbl, _TOML_REFSTATE_KEYS, "refstate")
    kw = Dict{Symbol,Any}()
    tpath = nothing
    tfmt = :auto
    for (k, v) in tbl
        ks = String(k)
        if ks == "eos"
            kw[:eos] = _toml_as_symbol(v, "refstate.eos")
        elseif ks == "nz"
            kw[:nz] = _toml_as_int(v, "refstate.nz")
        elseif ks == "table_path"
            v isa AbstractString || throw(ArgumentError("refstate.table_path must be a string"))
            tpath = _toml_resolve_path(v, base_dir)
        elseif ks == "table_format"
            tfmt = _toml_as_symbol(v, "refstate.table_format")
        elseif ks == "table_interp"
            kw[:table_interp] = _toml_as_symbol(v, "refstate.table_interp")
        else
            kw[Symbol(ks)] = _toml_as_float(v, "refstate.$ks")
        end
    end
    if get(kw, :eos, :analytic) === :table
        tpath !== nothing || throw(ArgumentError(
            "TOML [refstate] with eos = \"table\" requires \"table_path\""))
        scales !== nothing || throw(ArgumentError(
            "TOML [refstate] with eos = \"table\" requires a [scales] section"))
        kw[:table] = load_thermo_table(tpath; format=tfmt)
        kw[:scale] = scales
    end
    return SemRefState(; kw...)
end

function _toml_parse_material_model(mm_tbl, raw::Dict{String,Any},
                                    scales::Union{Nothing,MantleScales},
                                    base_dir::AbstractString)
    has_mats = haskey(raw, "materials")
    if !has_mats
        mm_tbl === nothing && return nothing
        throw(ArgumentError("TOML [material_model] requires at least one [[materials]] entry"))
    end
    arr = raw["materials"]
    arr isa AbstractVector || throw(ArgumentError(
        "TOML [[materials]] must be an array of tables (got $(typeof(arr)))"))
    specs = MaterialSpec[]
    for (idx, item) in enumerate(arr)
        item isa AbstractDict || throw(ArgumentError("TOML materials[$idx] must be a table"))
        _toml_check_keys(item, _TOML_MATERIAL_SPEC_KEYS, "materials[$idx]")
        skw = Dict{Symbol,Any}()
        tpath = nothing
        tfmt = :auto
        for (k, v) in item
            ks = String(k)
            if ks == "name"
                v isa AbstractString || throw(ArgumentError("materials[$idx].name must be a string"))
                skw[:name] = String(v)
            elseif ks == "table_path"
                v isa AbstractString || throw(ArgumentError("materials[$idx].table_path must be a string"))
                tpath = _toml_resolve_path(v, base_dir)
            elseif ks == "table_format"
                tfmt = _toml_as_symbol(v, "materials[$idx].table_format")
            elseif ks in _TOML_SYMBOL_KEYS
                skw[Symbol(ks)] = _toml_as_symbol(v, "materials[$idx].$ks")
            else
                skw[Symbol(ks)] = _toml_as_float(v, "materials[$idx].$ks")
            end
        end
        if tpath !== nothing
            skw[:table] = load_thermo_table(tpath; format=tfmt)
        end
        push!(specs, MaterialSpec(; skw...))
    end
    mkw = Dict{Symbol,Any}()
    if mm_tbl !== nothing
        _toml_check_keys(mm_tbl, _TOML_MATERIAL_MODEL_KEYS, "material_model")
        for (k, v) in mm_tbl
            ks = String(k)
            if ks in _TOML_SYMBOL_KEYS
                mkw[Symbol(ks)] = _toml_as_symbol(v, "material_model.$ks")
            elseif ks == "table_latent"
                mkw[:table_latent] = _toml_as_bool(v, "material_model.table_latent")
            else
                mkw[Symbol(ks)] = _toml_as_float(v, "material_model.$ks")
            end
        end
    end
    scales !== nothing && (mkw[:scale] = scales)
    return MaterialModel(specs; mkw...)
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
    elseif ks in ("tracer_clamp", "comp_ev_clamp", "bounds")
        (v isa AbstractVector && length(v) == 2) || throw(ArgumentError(
            "TOML $section.$ks must be a 2-element numeric array [lo, hi]"))
        return (_toml_as_float(v[1], "$section.$ks[1]"),
                _toml_as_float(v[2], "$section.$ks[2]"))
    elseif ks == "amr_weights"
        v isa AbstractDict || throw(ArgumentError(
            "TOML $section.amr_weights must be a table of component weights"))
        pairs_w = Pair{Symbol,Float64}[]
        for k in sort(collect(keys(v)))
            push!(pairs_w, Symbol(String(k)) => _toml_as_float(v[k], "$section.amr_weights.$k"))
        end
        nt = NamedTuple(pairs_w)
        _validate_amr_weights(nt)
        return nt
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
        sym = _toml_as_symbol(v, "$section.$ks")
        if haskey(_TOML_ENUM_ALLOWED, ks)
            allowed = _TOML_ENUM_ALLOWED[ks]
            sym in allowed || throw(ArgumentError(
                "invalid value :$sym for TOML key \"$section.$ks\" " *
                "(allowed: $(join(string.(allowed), ", ")))"))
        end
        return sym
    elseif ks in _TOML_BOOL_KEYS
        return _toml_as_bool(v, "$section.$ks")
    elseif ks in _TOML_INT_KEYS
        if ks == "mg_threads" && v isa AbstractString && strip(String(v)) == "auto"
            return :auto
        end
        return _toml_as_int(v, "$section.$ks")
    else
        return _toml_as_float(v, "$section.$ks")
    end
end

"""
    parse_toml_card(text::AbstractString; base_dir="") -> NamedTuple

Parse and strictly validate a QuaST TOML parameter card string (using Julia's
standard-library `TOML` parser).

Allowed top-level sections: `[meta]`, `[geometry]`, `[mesh]`, `[scales]`,
`[physics]`, `[rheology]`, `[tosi]`, `[refstate]`, `[[phases]]`,
`[material_model]`, `[[materials]]`, `[free_surface]`, `[driver]`, `[amr]`,
`[tracers]`, `[dg_fields]`, `[comp_ev]`, `[initial_condition]`,
`[core_cooling]`, `[melting]`, `[two_phase]`, and `[postprocess]`. Any unknown
section or key raises an `ArgumentError`.

Spatial and time-dependent mathematical expression strings in `[physics]`
(`eta_multiplier`, `rho_multiplier`, `k_fun`, `H_fun`, `G_fun`, `wall_u`,
`wall_un`, `wall_t`, `wall_tn`), `[initial_condition]`, and `[two_phase]`
(`gamma_fun`) are compiled safely via [`parse_math_expr`](@ref) without
`Meta.parse` or `eval`.

Relative `table_path` entries in `[refstate]` or `[[materials]]` are resolved
against `base_dir` (set automatically to `dirname(abspath(path))` by
[`load_toml_card`](@ref)).

Returns a `NamedTuple` with fields:
- `params::Params`: validated physical/rheology parameter card,
- `geom::AbstractGeometry`: constructed domain geometry (including `FreeSurfaceBox`),
- `phases::Vector{PhaseTransition}`: phase transition list (may be empty),
- `mesh::NamedTuple`: `(p, maxlevel, cells_x, cells_y, uniform_level, seam)`,
- `driver::NamedTuple`: keyword arguments ready to splat into
  [`run_semquad_simulation`](@ref) (merging `[driver]`, `[amr]`,
  `[free_surface]`, `[comp_ev]`, and driver-level keys from `[tracers]` /
  `[dg_fields]`),
- `tracers::NamedTuple`: tracer initialisation settings (`per_leaf`, `placement`,
  `seed`, `names`, `track_chi`, `track_stress`, `chi0`) when `[tracers]` is
  present (empty `NamedTuple()` otherwise),
- `scales::Union{Nothing,MantleScales}`: SI scaling set when `[scales]` is present,
- `material_model::Union{Nothing,MaterialModel}`: multi-lithology material model
  when `[[materials]]` is present,
- `dg_fields::NamedTuple`: DG-SEM initialisation settings (`names`, `bounds`)
  when `[dg_fields]` is present,
- `initial_condition::NamedTuple`: compiled [`MathExpr2`](@ref) initial fields
  when `[initial_condition]` is present (empty `NamedTuple()` otherwise),
- `core_cooling::Union{Nothing,CoreCoolingModel}`: 1-D CMB core cooling model
  when `[core_cooling]` is present,
- `melting::Union{Nothing,NamedTuple}`: `(model::KatzMeltingModel, X_H2O::Float64)`
  when `[melting]` is present,
- `two_phase::Union{Nothing,TwoPhaseModel}`: transient Darcy-Stokes configuration
  when `[two_phase]` is present,
- `postprocess::Union{Nothing,PostprocessConfig}`: declarative postprocessing
  configuration when `[postprocess]` is present,
- `meta::NamedTuple`: `(name, description, schema_version)`,
- `raw::Dict{String,Any}`: raw parsed TOML dictionary.
"""
function parse_toml_card(text::AbstractString; base_dir::AbstractString="")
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

    # [geometry] & [mesh] & [scales]
    geom = _toml_parse_geometry(_toml_get_table(raw, "geometry"))
    mesh = _toml_parse_mesh(_toml_get_table(raw, "mesh"), geom)
    scales = _toml_parse_scales(_toml_get_table(raw, "scales"))

    # [tosi], [refstate], [[phases]], [material_model] / [[materials]]
    tosi = _toml_parse_tosi(_toml_get_table(raw, "tosi"))
    refstate = _toml_parse_refstate(_toml_get_table(raw, "refstate"), scales, base_dir)
    phases = _toml_parse_phases(raw)
    material_model = _toml_parse_material_model(_toml_get_table(raw, "material_model"),
                                                raw, scales, base_dir)

    # [physics] + [rheology] -> Params
    pkw = Dict{Symbol,Any}()
    phys_tbl = _toml_get_table(raw, "physics")
    if phys_tbl !== nothing
        _toml_check_keys(phys_tbl, _TOML_PHYSICS_ALL_KEYS, "physics")
        for (k, v) in phys_tbl
            ks = String(k)
            if ks in _TOML_PHYSICS_EXPR_SCALAR_KEYS
                vars_mode = (ks == "k_fun" || ks == "G_fun") ? :xy : :auto
                pkw[Symbol(ks)] = _toml_parse_expr_scalar(v, "physics.$ks"; vars=vars_mode)
            elseif ks in _TOML_PHYSICS_EXPR_WALL_KEYS
                pkw[Symbol(ks)] = _toml_parse_wall_expr_tuple(v, "physics.$ks")
            else
                pkw[Symbol(ks)] = _toml_parse_value(ks, v, "physics")
            end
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
    fs_tbl_pre = _toml_get_table(raw, "free_surface")
    if (geom isa FreeSurfaceBox || geom isa FreeSurfaceAnnulus) && fs_tbl_pre !== nothing
        fs_top_on = _toml_as_bool(get(fs_tbl_pre, "fs_top", true), "free_surface.fs_top")
        fs_bot_on = _toml_as_bool(get(fs_tbl_pre, "fs_bot", false), "free_surface.fs_bot")
        if fs_top_on && fs_bot_on
            pkw[:allow_open_pair] = true
        end
    end
    params = Params(; pkw...)

    # [driver] + [amr] + [free_surface] + [comp_ev] + driver-level [tracers]/[dg_fields]
    dkw = Pair{Symbol,Any}[]
    drv_tbl = _toml_get_table(raw, "driver")
    if drv_tbl !== nothing
        _toml_check_keys(drv_tbl, _TOML_DRIVER_KEYS, "driver")
        msh_tbl_chk = _toml_get_table(raw, "mesh")
        if haskey(drv_tbl, "pressure")
            dp = _toml_as_symbol(drv_tbl["pressure"], "driver.pressure")
            dp in (:continuous, :discontinuous) || throw(ArgumentError(
                "driver.pressure must be \"continuous\" or \"discontinuous\" (got :$dp)"))
            if msh_tbl_chk !== nothing && haskey(msh_tbl_chk, "pressure")
                mp = _toml_as_symbol(msh_tbl_chk["pressure"], "mesh.pressure")
                dp === mp || throw(ArgumentError(
                    "conflicting pressure settings: mesh.pressure = :$mp vs driver.pressure = :$dp"))
            else
                # Synchronize omitted `mesh.pressure` with explicit `driver.pressure`
                # so `save_toml_card -> load_toml_card` round-trips cleanly (`V6-P1-20a`).
                mesh = merge(mesh, (pressure=dp,))
            end
        end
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
    fs_tbl = _toml_get_table(raw, "free_surface")
    if fs_tbl !== nothing
        _toml_check_keys(fs_tbl, _TOML_FREE_SURFACE_KEYS, "free_surface")
        for k in sort(collect(keys(fs_tbl)))
            ks = String(k)
            push!(dkw, Symbol(ks) => _toml_parse_value(ks, fs_tbl[k], "free_surface"))
        end
    end
    tr_init_pairs = Pair{Symbol,Any}[]
    tr_tbl = _toml_get_table(raw, "tracers")
    if tr_tbl !== nothing
        _toml_check_keys(tr_tbl, _TOML_TRACER_KEYS, "tracers")
        for k in sort(collect(keys(tr_tbl)))
            ks = String(k)
            val = _toml_parse_value(ks, tr_tbl[k], "tracers")
            if ks in ("per_leaf", "placement", "seed", "names",
                      "track_chi", "track_stress", "chi0")
                push!(tr_init_pairs, Symbol(ks) => val)
            else
                push!(dkw, Symbol(ks) => val)
            end
        end
    end
    dg_init_pairs = Pair{Symbol,Any}[]
    dg_tbl = _toml_get_table(raw, "dg_fields")
    if dg_tbl !== nothing
        _toml_check_keys(dg_tbl, _TOML_DG_KEYS, "dg_fields")
        for k in sort(collect(keys(dg_tbl)))
            ks = String(k)
            val = _toml_parse_value(ks, dg_tbl[k], "dg_fields")
            if ks in ("names", "bounds")
                push!(dg_init_pairs, Symbol(ks) => val)
            else
                push!(dkw, Symbol(ks) => val)
            end
        end
    end
    cev_tbl = _toml_get_table(raw, "comp_ev")
    if cev_tbl !== nothing
        _toml_check_keys(cev_tbl, _TOML_COMP_EV_KEYS, "comp_ev")
        for k in sort(collect(keys(cev_tbl)))
            ks = String(k)
            push!(dkw, Symbol(ks) => _toml_parse_value(ks, cev_tbl[k], "comp_ev"))
        end
    end
    driver_nt = NamedTuple(dkw)
    tracers_nt = NamedTuple(tr_init_pairs)
    dg_nt = NamedTuple(dg_init_pairs)
    ic_nt = _toml_parse_initial_condition(_toml_get_table(raw, "initial_condition"))
    cc_mod = _toml_parse_core_cooling(_toml_get_table(raw, "core_cooling"))
    melt_nt = _toml_parse_melting(_toml_get_table(raw, "melting"))
    tp_mod = _toml_parse_two_phase(_toml_get_table(raw, "two_phase"))
    pp_cfg = _toml_parse_postprocess(_toml_get_table(raw, "postprocess"))

    return (params=params, geom=geom, phases=phases, mesh=mesh,
            driver=driver_nt, tracers=tracers_nt,
            scales=scales, material_model=material_model, dg_fields=dg_nt,
            initial_condition=ic_nt, core_cooling=cc_mod, melting=melt_nt,
            two_phase=tp_mod, postprocess=pp_cfg,
            meta=meta, raw=raw)
end

"""
    load_toml_card(path::AbstractString) -> NamedTuple

Read a TOML parameter card file from `path` and parse it via
[`parse_toml_card`](@ref), resolving any relative `table_path` entries against
`dirname(abspath(path))`.
"""
function load_toml_card(path::AbstractString)
    isfile(path) || throw(ArgumentError("TOML card file not found: $path"))
    return parse_toml_card(read(path, String); base_dir=dirname(abspath(path)))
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
    qt = if g isa PolarAnnulus || g isa AxisymmetricShell || g isa FreeSurfaceAnnulus
        Quadtree(m.maxlevel; Lx=m.cells_x / m.cells_y,
                 cells_x=m.cells_x, cells_y=m.cells_y, seam=m.seam)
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
