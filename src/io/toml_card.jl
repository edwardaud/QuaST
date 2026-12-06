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
    "meta", "geometry", "mesh", "scales", "physics", "rheology",
    "tosi", "refstate", "phases", "material_model", "materials",
    "free_surface", "driver", "amr", "tracers", "dg_fields", "comp_ev",
])

const _TOML_META_KEYS = Set(["name", "description", "schema_version"])
const _TOML_GEOM_KEYS = Set([
    "type", "Lx", "A", "b", "a", "R0", "R1", "Phi", "seam",
    "phi_min", "phi_max",
    "xs", "phis", "top_h", "bot_h", "nx", "nphi", "spline_bc",
    "ale_smoothing", "ale_stiff_wall",
])
const _TOML_MESH_KEYS = Set(["p", "pressure", "maxlevel", "cells_x", "cells_y", "uniform_level", "seam"])
const _TOML_SCALES_KEYS = Set([
    "D", "rho0", "g", "alpha", "cp", "k", "kappa",
    "dT", "T_surf", "eta0", "G_grav", "R_gas",
])

const _TOML_PHYSICS_KEYS = Set([
    "Ra", "H", "H_half_life", "bc", "wall_bc",
    "Twall_top", "Twall_bot", "side_thermal", "Twall_left", "Twall_right",
    "top_thermal", "bot_thermal", "qwall_top", "qwall_bot",
    "robin_alpha_top", "robin_alpha_bot",
    "Di", "heating_adiabatic", "heating_dissipation",
    "rho_heating", "rho_cp", "rho_ref_weight",
    "compress_p", "compress_gamma", "deviatoric",
    "latent_L", "latent_mode",
    "shear_modulus", "maxwell_corotation", "maxwell_vep", "maxwell_corot_load",
    "comp_B", "deta_C", "supg", "div_penalty",
])

const _TOML_RHEOLOGY_KEYS = Set([
    "eta_law", "deta_T", "eta_b", "eta_c", "eta_E", "eta_T0",
    "eta_const", "eta_min", "eta_max", "eta_soft", "eta_ref",
    "comp_Ad", "comp_Ed", "comp_Vd", "comp_As", "comp_Es", "comp_Vs",
    "comp_n", "comp_Tcut", "comp_eps_min", "comp_rule",
    "peierls_A", "peierls_E", "peierls_V", "peierls_sigma",
    "peierls_p", "peierls_q", "peierls_n",
    "yield_c", "yield_phi", "yield_taumax", "yield_eps_min", "yield_damper",
    "yield_c_grad", "yield_mu_grad",
    "weak_f", "weak_eps_ref", "weak_heal_time", "weak_mode",
    "grain_m", "grain_p", "grain_k", "grain_E", "grain_V",
    "grain_recryst", "grain_min", "grain_max", "grain_d0",
])

const _TOML_TOSI_KEYS = Set([
    "etaT", "etaZ", "eta_star", "sigma_y", "eta_init",
    "eta0", "eta_min", "eta_max", "z_is_depth",
])

const _TOML_REFSTATE_KEYS = Set([
    "Tsurf", "alpha", "cp", "g", "rho0", "eos", "nz", "K0", "K0prime",
    "table_path", "table_format", "Tsurf_K", "Psurf_Pa", "table_interp",
])

const _TOML_PHASE_KEYS = Set([
    "z0", "width", "slope", "Tref", "drho", "B", "latent",
])

const _TOML_MATERIAL_MODEL_KEYS = Set([
    "eta_averaging", "k_averaging", "G_averaging", "H_averaging", "B_averaging",
    "table_interp", "table_Psurf_Pa", "table_Tsurf_K", "table_latent",
])

const _TOML_MATERIAL_SPEC_KEYS = Set([
    "name", "eta_law", "eta_const", "deta_T", "eta_b", "eta_c", "eta_E", "eta_T0",
    "comp_Ad", "comp_Ed", "comp_Vd", "comp_As", "comp_Es", "comp_Vs",
    "comp_n", "comp_Tcut", "comp_eps_min", "comp_rule",
    "peierls_A", "peierls_E", "peierls_V", "peierls_sigma",
    "peierls_p", "peierls_q", "peierls_n", "grain_m",
    "eta_min", "eta_max", "eta_soft",
    "yield_c", "yield_phi", "yield_taumax", "yield_eps_min", "yield_damper",
    "yield_c_grad", "yield_mu_grad",
    "weak_f", "weak_eps_ref", "weak_heal_time", "weak_mode",
    "shear_modulus", "k", "H", "B", "table_path", "table_format",
])

const _TOML_FREE_SURFACE_KEYS = Set([
    "fs_theta", "fs_gamma_top", "fs_gamma_bot", "fs_kappa_surf",
    "fs_top", "fs_bot", "fs_scheme", "fs_ale_smoothing", "fs_ale_stiff_wall",
])

const _TOML_DRIVER_KEYS = Set([
    "dt0", "dtmax", "dtmin", "dt_growth", "cfl", "cfl_tol",
    "tstop", "maxsteps", "linear", "stokes_tol", "stokes_scaling",
    "schur_maxiter", "schur_precond",
    "mg_operator", "mg_vel_solver", "mg_smoothing", "mg_omega",
    "mg_pressure_eta_tol", "mg_tol", "mg_threads",
    "assemble_threads", "tracer_threads", "dg_threads",
    "maxpic", "pic_tol", "pic_relax", "pic_adapt", "pic_relax_min",
    "pic_eta_relax", "pic_u_relax", "pic_div_window", "pic_div_factor",
    "pic_mode", "pic_reject", "pic_reject_clamp", "pic_reject_res",
    "pic_reject_max", "pic_diag",
    "newton_maxit", "newton_krylov", "newton_restart", "newton_ls",
    "newton_geo_safety",
    "advection", "ev", "ev_cmax", "ev_alpha",
    "mass_form", "latent_scheme", "weak_chi0", "nu_cbf", "extdiag",
    "nu_undefined", "corotation_guard", "regime_report",
    "grain_adv_scheme", "grain_ev", "grain_kappa",
    "tavg_start", "steady_tol", "steady_window", "steady_vrms", "tmin",
    "annulus_ic", "restart_physics", "checkpoint_every", "verbose", "pressure",
])

const _TOML_AMR_KEYS = Set([
    "amr_every", "amr_passes", "initial_refine", "refine_frac", "coarsen_frac",
    "max_leaves", "max_level", "wall_min_level", "wall_strip", "symmetry",
    "transfer_mode", "amr_hysteresis", "amr_coarsen_gate", "amr_cap_aware",
    "amr_indicator", "amr_weights", "amr_policy",
    "hotspot_weight", "hotspot_frac", "hotspot_min_level", "hotspot_mode",
    "hotspot_zmin", "zero_side_eta", "side_strip", "top_wall_level",
    "top_wall_frac",
])

const _TOML_TRACER_KEYS = Set([
    "per_leaf", "placement", "seed", "names",
    "track_chi", "track_stress", "chi0",
    "tracer_scheme", "tracer_projection", "tracer_clamp",
    "tracer_min_per_leaf", "tracer_max_per_leaf", "tracer_substeps",
    "tracer_history_weak", "tracer_history_stress",
    "comp_B_fields", "deta_C_fields",
])

const _TOML_DG_KEYS = Set([
    "names", "bounds", "dg_cfl", "dg_limit",
])

const _TOML_COMP_EV_KEYS = Set([
    "comp_ev_c", "comp_ev_cmax", "comp_kappa", "comp_ev_clamp",
])

const _TOML_SYMBOL_KEYS = Set([
    "eta_law", "bc", "side_thermal", "top_thermal", "bot_thermal",
    "latent_mode", "comp_rule", "weak_mode",
    "maxwell_corotation", "maxwell_vep", "eos", "seam", "spline_bc", "pressure",
    "linear", "stokes_scaling", "schur_precond",
    "mg_operator", "mg_vel_solver", "mg_smoothing",
    "pic_mode", "advection", "mass_form", "latent_scheme",
    "nu_undefined", "annulus_ic", "restart_physics", "grain_adv_scheme",
    "symmetry", "transfer_mode", "amr_indicator", "amr_policy", "hotspot_mode",
    "placement", "tracer_scheme", "tracer_projection",
    "fs_scheme", "fs_ale_smoothing", "ale_smoothing",
    "eta_averaging", "k_averaging", "G_averaging", "H_averaging", "B_averaging",
    "table_interp", "table_format",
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
        for bad in ("A", "b", "a", "R0", "R1", "Phi", "seam", "phi_min", "phi_max", "xs", "phis", "top_h", "bot_h", "nx", "nphi", "spline_bc", "ale_smoothing", "ale_stiff_wall")
            haskey(tbl, bad) && throw(ArgumentError(
                "geometry key \"$bad\" is not valid for CartesianBox"))
        end
        Lx = _toml_as_float(get(tbl, "Lx", 1.0), "geometry.Lx")
        return CartesianBox(Lx)
    elseif gtype == "AffineBox"
        for bad in ("a", "R0", "R1", "Phi", "seam", "phi_min", "phi_max", "xs", "phis", "top_h", "bot_h", "nx", "nphi", "spline_bc", "ale_smoothing", "ale_stiff_wall")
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
        for bad in ("A", "b", "R0", "R1", "Phi", "seam", "phi_min", "phi_max", "xs", "phis", "top_h", "bot_h", "nx", "nphi", "spline_bc", "ale_smoothing", "ale_stiff_wall")
            haskey(tbl, bad) && throw(ArgumentError(
                "geometry key \"$bad\" is not valid for CurvedBox"))
        end
        a = _toml_as_float(get(tbl, "a", 0.0), "geometry.a")
        Lx = _toml_as_float(get(tbl, "Lx", 1.0), "geometry.Lx")
        return CurvedBox(a, Lx)
    elseif gtype == "PolarAnnulus"
        for bad in ("Lx", "A", "b", "a", "phi_min", "phi_max", "xs", "phis", "top_h", "bot_h", "nx", "nphi", "spline_bc", "ale_smoothing", "ale_stiff_wall")
            haskey(tbl, bad) && throw(ArgumentError(
                "geometry key \"$bad\" is not valid for PolarAnnulus"))
        end
        R0 = _toml_as_float(get(tbl, "R0", 1.22), "geometry.R0")
        R1 = _toml_as_float(get(tbl, "R1", 2.22), "geometry.R1")
        Phi = _toml_as_float(get(tbl, "Phi", 0.5 * pi), "geometry.Phi")
        seam = _toml_as_symbol(get(tbl, "seam", "wall"), "geometry.seam")
        return PolarAnnulus(R0, R1, Phi; seam=seam)
    elseif gtype == "AxisymmetricShell"
        for bad in ("Lx", "A", "b", "a", "Phi", "seam", "xs", "phis", "top_h", "bot_h", "nx", "nphi", "spline_bc", "ale_smoothing", "ale_stiff_wall")
            haskey(tbl, bad) && throw(ArgumentError(
                "geometry key \"$bad\" is not valid for AxisymmetricShell"))
        end
        R0 = _toml_as_float(get(tbl, "R0", 1.22), "geometry.R0")
        R1 = _toml_as_float(get(tbl, "R1", 2.22), "geometry.R1")
        phi_min = _toml_as_float(get(tbl, "phi_min", -0.5 * pi), "geometry.phi_min")
        phi_max = _toml_as_float(get(tbl, "phi_max", 0.5 * pi), "geometry.phi_max")
        return AxisymmetricShell(R0, R1; phi_min=phi_min, phi_max=phi_max)
    elseif gtype == "FreeSurfaceBox"
        for bad in ("A", "b", "a", "R0", "R1", "Phi", "seam", "phi_min", "phi_max", "phis", "nphi")
            haskey(tbl, bad) && throw(ArgumentError(
                "geometry key \"$bad\" is not valid for FreeSurfaceBox"))
        end
        Lx = _toml_as_float(get(tbl, "Lx", 1.0), "geometry.Lx")
        sbc = _toml_as_symbol(get(tbl, "spline_bc", "clamped"), "geometry.spline_bc")
        ale_sm = _toml_as_symbol(get(tbl, "ale_smoothing", "linear"), "geometry.ale_smoothing")
        ale_sw = _toml_as_float(get(tbl, "ale_stiff_wall", 0.0), "geometry.ale_stiff_wall")
        if haskey(tbl, "top_h")
            th_raw = tbl["top_h"]
            th_raw isa AbstractVector || throw(ArgumentError("geometry.top_h must be a numeric array"))
            th = Float64[_toml_as_float(v, "geometry.top_h") for v in th_raw]
            bh = if haskey(tbl, "bot_h")
                bh_raw = tbl["bot_h"]
                bh_raw isa AbstractVector || throw(ArgumentError("geometry.bot_h must be a numeric array"))
                Float64[_toml_as_float(v, "geometry.bot_h") for v in bh_raw]
            else
                zeros(Float64, length(th))
            end
            if haskey(tbl, "xs")
                xs_raw = tbl["xs"]
                xs_raw isa AbstractVector || throw(ArgumentError("geometry.xs must be a numeric array"))
                xs = Float64[_toml_as_float(v, "geometry.xs") for v in xs_raw]
                return FreeSurfaceBox(Lx, xs, th; bot_h=bh, spline_bc=sbc,
                                      ale_smoothing=ale_sm, ale_stiff_wall=ale_sw)
            end
            return FreeSurfaceBox(Lx, th; bot_h=bh, spline_bc=sbc,
                                  ale_smoothing=ale_sm, ale_stiff_wall=ale_sw)
        else
            nx = _toml_as_int(get(tbl, "nx", 33), "geometry.nx")
            return FreeSurfaceBox(; Lx=Lx, nx=nx, spline_bc=sbc,
                                  ale_smoothing=ale_sm, ale_stiff_wall=ale_sw)
        end
    elseif gtype == "FreeSurfaceAnnulus"
        for bad in ("Lx", "A", "b", "a", "phi_min", "phi_max", "xs", "nx")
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
        if haskey(tbl, "top_h")
            th_raw = tbl["top_h"]
            th_raw isa AbstractVector || throw(ArgumentError("geometry.top_h must be a numeric array"))
            th = Float64[_toml_as_float(v, "geometry.top_h") for v in th_raw]
            bh = if haskey(tbl, "bot_h")
                bh_raw = tbl["bot_h"]
                bh_raw isa AbstractVector || throw(ArgumentError("geometry.bot_h must be a numeric array"))
                Float64[_toml_as_float(v, "geometry.bot_h") for v in bh_raw]
            else
                zeros(Float64, length(th))
            end
            if haskey(tbl, "phis")
                ph_raw = tbl["phis"]
                ph_raw isa AbstractVector || throw(ArgumentError("geometry.phis must be a numeric array"))
                phis = Float64[_toml_as_float(v, "geometry.phis") for v in ph_raw]
                return FreeSurfaceAnnulus(R0, R1, Phi, phis, th; bot_h=bh,
                                          seam=seam, spline_bc=sbc,
                                          ale_smoothing=ale_sm, ale_stiff_wall=ale_sw)
            end
            return FreeSurfaceAnnulus(R0, R1, Phi, th; bot_h=bh,
                                      seam=seam, spline_bc=sbc,
                                      ale_smoothing=ale_sm, ale_stiff_wall=ale_sw)
        else
            nphi = _toml_as_int(get(tbl, "nphi", 65), "geometry.nphi")
            return FreeSurfaceAnnulus(; R0=R0, R1=R1, Phi=Phi, nphi=nphi,
                                      seam=seam, spline_bc=sbc,
                                      ale_smoothing=ale_sm, ale_stiff_wall=ale_sw)
        end
    else
        throw(ArgumentError(
            "unknown geometry.type \"$gtype\" (expected CartesianBox, AffineBox, CurvedBox, PolarAnnulus, AxisymmetricShell, FreeSurfaceBox, or FreeSurfaceAnnulus)"))
    end
end

function _toml_parse_mesh(tbl, geom::AbstractGeometry)
    default_seam = _geom_periodic(geom) ? :periodic : :none
    if tbl === nothing
        return (p=2, pressure=:continuous, maxlevel=4, cells_x=1, cells_y=1,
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
    parse_toml_card(text::AbstractString; base_dir="") -> NamedTuple

Parse and strictly validate a QuaST TOML parameter card string (using Julia's
standard-library `TOML` parser).

Allowed top-level sections: `[meta]`, `[geometry]`, `[mesh]`, `[scales]`,
`[physics]`, `[rheology]`, `[tosi]`, `[refstate]`, `[[phases]]`,
`[material_model]`, `[[materials]]`, `[free_surface]`, `[driver]`, `[amr]`,
`[tracers]`, `[dg_fields]`, and `[comp_ev]`. Any unknown section or key raises
an `ArgumentError`.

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

    # [driver] + [amr] + [free_surface] + [comp_ev] + driver-level [tracers]/[dg_fields]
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

    return (params=params, geom=geom, phases=phases, mesh=mesh,
            driver=driver_nt, tracers=tracers_nt,
            scales=scales, material_model=material_model, dg_fields=dg_nt,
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

# Convert Julia values into TOML-serializable primitives.
function _toml_encode_val(v)
    v isa Symbol && return String(v)
    v isa NamedTuple && return Dict{String,Any}(String(k) => _toml_encode_val(val) for (k, val) in pairs(v))
    v isa Tuple && return [_toml_encode_val(x) for x in v]
    v isa AbstractVector && return [_toml_encode_val(x) for x in v]
    return v
end

"""
    save_toml_card(path, pr::Params; geom=CartesianBox(1.0),
                   phases=PhaseTransition[], mesh=nothing, driver=NamedTuple(),
                   tracers=NamedTuple(), scales=nothing, material_model=nothing,
                   dg_fields=NamedTuple(), meta=NamedTuple(),
                   ignore_closures=false) -> String
    save_toml_card(path, card::NamedTuple; ignore_closures=false) -> String

Serialize a QuaST parameter card to a deterministic TOML v1.0 file that
round-trips cleanly through [`load_toml_card`](@ref).

Because arbitrary Julia function closures (`eta_custom`, `eta_multiplier`,
`rho_multiplier`, `k_fun`, `H_fun`, `G_fun`, `wall_u`, `wall_un`, `wall_t`,
`wall_tn`, or `refstate.rho_fun`) cannot be represented faithfully in static
TOML, `save_toml_card` throws an `ArgumentError` if any of them is active unless
`ignore_closures = true` is passed explicitly.

Returns `String(path)`.
"""
function save_toml_card(path::AbstractString, pr::Params;
                        geom::AbstractGeometry=CartesianBox(1.0),
                        phases::AbstractVector{PhaseTransition}=PhaseTransition[],
                        mesh=nothing, driver=NamedTuple(),
                        tracers=NamedTuple(),
                        scales::Union{Nothing,MantleScales}=nothing,
                        material_model::Union{Nothing,MaterialModel}=nothing,
                        dg_fields=NamedTuple(),
                        meta=NamedTuple(),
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
    elseif geom isa AxisymmetricShell
        gd["R0"] = geom.R0
        gd["R1"] = geom.R1
        gd["phi_min"] = geom.phi_min
        gd["phi_max"] = geom.phi_max
    elseif geom isa FreeSurfaceBox
        gd["Lx"] = geom.Lx
        gd["xs"] = copy(geom.xs)
        gd["top_h"] = copy(geom.top_h)
        gd["bot_h"] = copy(geom.bot_h)
        gd["spline_bc"] = String(geom.spline_bc)
        if geom.harmonic !== nothing
            gd["ale_smoothing"] = String(geom.harmonic.mode)
            gd["ale_stiff_wall"] = geom.harmonic.stiff_wall
        end
    elseif geom isa FreeSurfaceAnnulus
        gd["R0"] = geom.R0
        gd["R1"] = geom.R1
        gd["Phi"] = geom.Φ
        gd["seam"] = String(geom.seam)
        gd["phis"] = copy(geom.phis)
        gd["top_h"] = copy(geom.top_h)
        gd["bot_h"] = copy(geom.bot_h)
        gd["spline_bc"] = String(geom.spline_bc)
        if geom.harmonic !== nothing
            gd["ale_smoothing"] = String(geom.harmonic.mode)
            gd["ale_stiff_wall"] = geom.harmonic.stiff_wall
        end
    else
        throw(ArgumentError("save_toml_card: unsupported geometry type $(typeof(geom))"))
    end
    root["geometry"] = gd

    # [scales]
    eff_scales = scales !== nothing ? scales :
                 (material_model !== nothing ? material_model.scale : nothing)
    if eff_scales !== nothing
        sd = Dict{String,Any}(
            "D" => eff_scales.D, "rho0" => eff_scales.rho0,
            "g" => eff_scales.g, "alpha" => eff_scales.alpha,
            "cp" => eff_scales.cp, "k" => eff_scales.k,
            "dT" => eff_scales.dT, "T_surf" => eff_scales.T_surf,
            "eta0" => eff_scales.eta0, "G_grav" => eff_scales.G_grav,
            "R_gas" => eff_scales.R_gas,
        )
        root["scales"] = sd
    end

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
        if rs.prof !== nothing && rs.prof.eos === :table
            tm = rs.prof.table_meta
            (tm !== nothing && !isempty(tm.table_path)) || ignore_closures ||
                throw(ArgumentError("save_toml_card cannot serialize an in-memory eos=:table SemRefState without a backing table_path; pass ignore_closures=true to omit it."))
            if tm !== nothing && !isempty(tm.table_path)
                rd = Dict{String,Any}(
                    "eos" => "table",
                    "nz" => length(rs.prof.z),
                    "table_path" => tm.table_path,
                    "table_format" => String(tm.table_format),
                    "Tsurf_K" => tm.Tsurf_K,
                    "Psurf_Pa" => tm.Psurf_Pa,
                    "table_interp" => String(tm.table_interp),
                )
                root["refstate"] = rd
            end
        else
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
    end

    # [material_model] & [[materials]]
    if material_model !== nothing
        mmd = Dict{String,Any}(
            "eta_averaging" => String(material_model.eta_averaging),
            "k_averaging" => String(material_model.k_averaging),
            "G_averaging" => String(material_model.G_averaging),
            "H_averaging" => String(material_model.H_averaging),
            "B_averaging" => String(material_model.B_averaging),
            "table_interp" => String(material_model.table_interp),
            "table_Psurf_Pa" => material_model.table_Psurf_Pa,
            "table_latent" => material_model.table_latent,
        )
        material_model.table_Tsurf_K !== nothing &&
            (mmd["table_Tsurf_K"] = material_model.table_Tsurf_K)
        root["material_model"] = mmd

        ma = Dict{String,Any}[]
        for spec in material_model.materials
            vp = spec.visc_pr
            sd = Dict{String,Any}(
                "name" => spec.name,
                "eta_law" => String(vp.eta_law),
                "eta_const" => vp.eta_const,
                "deta_T" => vp.deta_T,
                "eta_b" => vp.eta_b, "eta_c" => vp.eta_c,
                "eta_E" => vp.eta_E, "eta_T0" => vp.eta_T0,
                "comp_Ad" => vp.comp_Ad, "comp_Ed" => vp.comp_Ed, "comp_Vd" => vp.comp_Vd,
                "comp_As" => vp.comp_As, "comp_Es" => vp.comp_Es, "comp_Vs" => vp.comp_Vs,
                "comp_n" => vp.comp_n, "comp_Tcut" => vp.comp_Tcut,
                "comp_eps_min" => vp.comp_eps_min, "comp_rule" => String(vp.comp_rule),
                "peierls_A" => vp.peierls_A, "peierls_E" => vp.peierls_E,
                "peierls_V" => vp.peierls_V, "peierls_sigma" => vp.peierls_sigma,
                "peierls_p" => vp.peierls_p, "peierls_q" => vp.peierls_q,
                "peierls_n" => vp.peierls_n, "grain_m" => vp.grain_m,
                "eta_min" => spec.eta_min, "eta_max" => spec.eta_max,
                "eta_soft" => spec.eta_soft,
                "yield_c" => spec.yield_c, "yield_phi" => spec.yield_phi,
                "yield_taumax" => spec.yield_taumax, "yield_eps_min" => spec.yield_eps_min,
                "yield_damper" => spec.yield_damper,
                "yield_c_grad" => spec.yield_c_grad, "yield_mu_grad" => spec.yield_mu_grad,
                "weak_f" => spec.weak_f, "weak_eps_ref" => spec.weak_eps_ref,
                "weak_heal_time" => spec.weak_heal_time, "weak_mode" => String(spec.weak_mode),
                "shear_modulus" => spec.shear_modulus,
                "k" => spec.k, "H" => spec.H, "B" => spec.B,
            )
            if spec.table !== nothing
                !isempty(spec.table.source_path) || ignore_closures ||
                    throw(ArgumentError("save_toml_card cannot serialize an in-memory MaterialSpec.table without source_path; pass ignore_closures=true to omit it."))
                if !isempty(spec.table.source_path)
                    sd["table_path"] = spec.table.source_path
                    sd["table_format"] = String(spec.table.format)
                end
            end
            push!(ma, sd)
        end
        root["materials"] = ma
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

    # [driver], [amr], [free_surface], [tracers], [dg_fields], [comp_ev]
    drv_d = Dict{String,Any}()
    amr_d = Dict{String,Any}()
    fs_d = Dict{String,Any}()
    tr_d = Dict{String,Any}()
    dg_d = Dict{String,Any}()
    cev_d = Dict{String,Any}()
    for (k, v) in pairs(driver)
        v === nothing && continue
        ks = String(k)
        if ks in _TOML_DRIVER_KEYS
            drv_d[ks] = _toml_encode_val(v)
        elseif ks in _TOML_AMR_KEYS
            amr_d[ks] = _toml_encode_val(v)
        elseif ks in _TOML_FREE_SURFACE_KEYS
            fs_d[ks] = _toml_encode_val(v)
        elseif ks in _TOML_TRACER_KEYS
            tr_d[ks] = _toml_encode_val(v)
        elseif ks in _TOML_DG_KEYS
            dg_d[ks] = _toml_encode_val(v)
        elseif ks in _TOML_COMP_EV_KEYS
            cev_d[ks] = _toml_encode_val(v)
        else
            throw(ArgumentError("unknown driver/amr/free_surface/tracer/dg/comp_ev key \"$ks\" in save_toml_card"))
        end
    end
    for (k, v) in pairs(tracers)
        v === nothing && continue
        ks = String(k)
        ks in _TOML_TRACER_KEYS || throw(ArgumentError("unknown tracer key \"$ks\""))
        tr_d[ks] = _toml_encode_val(v)
    end
    for (k, v) in pairs(dg_fields)
        v === nothing && continue
        ks = String(k)
        ks in _TOML_DG_KEYS || throw(ArgumentError("unknown dg_fields key \"$ks\""))
        dg_d[ks] = _toml_encode_val(v)
    end
    isempty(drv_d) || (root["driver"] = drv_d)
    isempty(amr_d) || (root["amr"] = amr_d)
    isempty(fs_d) || (root["free_surface"] = fs_d)
    isempty(tr_d) || (root["tracers"] = tr_d)
    isempty(dg_d) || (root["dg_fields"] = dg_d)
    isempty(cev_d) || (root["comp_ev"] = cev_d)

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
                          scales=hasproperty(card, :scales) ? card.scales : nothing,
                          material_model=hasproperty(card, :material_model) ? card.material_model : nothing,
                          dg_fields=hasproperty(card, :dg_fields) ? card.dg_fields : NamedTuple(),
                          meta=card.meta,
                          ignore_closures=ignore_closures)
end
