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
    "yield_c_grad", "yield_mu_grad", "yield_tensile",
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
    "yield_c_grad", "yield_mu_grad", "yield_tensile",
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
    "mass_form", "latent_scheme", "weak_chi0", "weak_ev", "weak_ev_cmax",
    "maxwell_advection", "maxwell_ev", "maxwell_ev_cmax", "maxwell_kappa",
    "nu_cbf", "extdiag",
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
    "maxwell_advection",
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
