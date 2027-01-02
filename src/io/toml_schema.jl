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
    "initial_condition", "core_cooling", "melting", "two_phase", "postprocess",
])

const _TOML_META_KEYS = Set(["name", "description", "schema_version"])
const _TOML_GEOM_KEYS = Set([
    "type", "Lx", "A", "b", "a", "R0", "R1", "Phi", "seam",
    "phi_min", "phi_max",
    "xs", "phis", "top_h", "bot_h", "nx", "nphi", "spline_bc",
    "ale_smoothing", "ale_stiff_wall", "ny_h", "nr_h",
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

const _TOML_PHYSICS_EXPR_SCALAR_KEYS = Set([
    "eta_multiplier", "rho_multiplier", "k_fun", "H_fun", "G_fun",
])

const _TOML_PHYSICS_EXPR_WALL_KEYS = Set([
    "wall_u", "wall_un", "wall_t", "wall_tn",
])

const _TOML_PHYSICS_ALL_KEYS = union(
    _TOML_PHYSICS_KEYS, _TOML_PHYSICS_EXPR_SCALAR_KEYS, _TOML_PHYSICS_EXPR_WALL_KEYS)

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
    "mg_operator", "mg_vel_solver", "mg_smoother", "mg_smoothing", "mg_omega",
    "mg_pressure_eta_tol", "mg_tol", "mg_threads",
    "assemble_threads", "tracer_threads", "dg_threads",
    "maxpic", "pic_tol", "pic_relax", "pic_adapt", "pic_relax_min",
    "pic_eta_relax", "pic_u_relax", "pic_div_window", "pic_div_factor",
    "pic_mode", "anderson_m", "pic_reject", "pic_reject_clamp", "pic_reject_res",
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
    "amr_indicator", "amr_weights",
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

# Keys in driver/amr/tracers/dg_fields/comp_ev/free_surface that expect `Int`
# (all other numeric keys in those sections accept `Float64`, so TOML integer
# literals like `tstop = 1` or `cfl = 0` are promoted cleanly to `Float64`).
const _TOML_INT_KEYS = Set([
    "maxsteps", "schur_maxiter", "mg_threads", "assemble_threads",
    "tracer_threads", "dg_threads", "maxpic", "pic_div_window",
    "anderson_m", "pic_reject_max", "newton_maxit", "newton_krylov",
    "newton_restart", "newton_ls", "ev_alpha", "steady_window",
    "checkpoint_every",
    "amr_every", "amr_passes", "initial_refine", "max_leaves", "max_level",
    "wall_min_level", "amr_hysteresis", "hotspot_min_level", "top_wall_level",
    "per_leaf", "seed", "tracer_min_per_leaf", "tracer_max_per_leaf",
    "tracer_substeps",
])

# Keys expecting strictly `Bool` values across physics/driver/amr/free_surface/
# tracers/dg_fields (`V6-P1-20b`: prevent `Int` / `Float64` / `Bool` cross-coercion).
const _TOML_BOOL_KEYS = Set([
    "heating_adiabatic", "heating_dissipation", "rho_heating", "rho_cp",
    "rho_ref_weight", "compress_p", "deviatoric", "maxwell_corot_load",
    "pic_adapt", "pic_reject", "pic_diag", "nu_cbf", "extdiag",
    "corotation_guard", "regime_report", "steady_vrms", "verbose",
    "amr_coarsen_gate", "amr_cap_aware", "zero_side_eta",
    "fs_top", "fs_bot",
    "track_chi", "track_stress", "tracer_history_weak", "tracer_history_stress",
    "dg_limit",
])

# Allowed Symbol values for driver / AMR / tracer / free-surface enum keys (`V6-P1-20b`).
const _TOML_ENUM_ALLOWED = Dict{String,Tuple{Vararg{Symbol}}}(
    "pressure"          => (:continuous, :discontinuous),
    "linear"            => (:auto, :direct, :mg, :schur_cg, :lagged),
    "stokes_scaling"    => (:none, :equilibrated),
    "schur_precond"     => (:none, :mass),
    "mg_operator"       => (:matrixfree, :sparse),
    "mg_vel_solver"     => (:vcycle, :cg, :gmres),
    "mg_smoother"       => (:auto, :jacobi, :sgs, :vanka),
    "mg_smoothing"      => (:auto, :uniform, :taper),
    "pic_mode"          => (:picard, :anderson, :newton),
    "advection"         => (:galerkin, :skew, :conservative),
    "mass_form"         => (:anelastic, :boussinesq),
    "latent_scheme"     => (:implicit, :lagged),
    "maxwell_advection" => (:none, :cn, :be, :bdf2),
    "nu_undefined"      => (:refuse, :nan),
    "annulus_ic"        => (:none, :firedrake, :aspect),
    "restart_physics"   => (:refuse, :allow),
    "grain_adv_scheme"  => (:cn, :be, :bdf2),
    "symmetry"          => (:none, :x),
    "transfer_mode"     => (:nodal, :l2),
    "amr_indicator"     => (:theta, :velocity, :both, :composite),
    "hotspot_mode"      => (:theta, :anomaly),
    "placement"         => (:jittered, :regular),
    "tracer_scheme"     => (:rk2, :rk4),
    "tracer_projection" => (:lumped, :cell_average),
    "fs_scheme"         => (:kinematic, :semi_implicit, :euler),
    "fs_ale_smoothing"  => (:linear, :laplace, :weighted_laplace),
)

const _TOML_INITIAL_CONDITION_KEYS = Set([
    "theta_expr", "T_expr", "porosity_expr", "volatile_expr",
    "grain_d0_expr", "tracer_exprs", "dg_exprs", "comp_ev_exprs",
])

const _TOML_CORE_COOLING_KEYS = Set([
    "C_core", "T_cmb0", "T_cmb_min", "Q_rad0", "half_life",
    "T_ic_start", "C_ic_scale", "ic_power", "geom_factor",
])

const _TOML_MELTING_KEYS = Set([
    "A1", "A2", "A3", "B1", "B2", "B3", "C1", "C2", "C3",
    "r1", "r2", "M_cpx", "beta1", "beta2",
    "K_H2O", "gamma_H2O", "D_H2O", "chi1", "chi2", "lam_H2O",
    "L_melt", "alpha_melt", "phi_cap", "drho_melt", "drho_dep",
    "phi_max", "smooth_eps", "X_H2O",
])

const _TOML_TWO_PHASE_KEYS = Set([
    "mode", "k0", "n_perm", "eta_f", "eta_s", "phi_min", "phi_max",
    "drho_melt", "alpha_melt", "porosity_scheme", "porosity_ev",
    "porosity_ev_cmax", "porosity_kappa", "porosity_clamp",
    "porosity_advection", "melt_heat_advection",
    "volatile_D", "volatile_ev", "volatile_kappa",
    "pc_dirichlet_walls", "pf_dirichlet_walls", "gamma_fun", "substeps",
])

const _TOML_POSTPROCESS_KEYS = Set([
    "output_dir", "vtu_every", "vtu_mode", "vtu_encoding",
    "xdmf_every", "pvd", "csv_history",
    "depth_profile_every", "depth_profile_nz",
    "geodynamics_every", "write_final",
])

const _TOML_SYMBOL_KEYS = Set([
    "eta_law", "bc", "side_thermal", "top_thermal", "bot_thermal",
    "latent_mode", "comp_rule", "weak_mode",
    "maxwell_corotation", "maxwell_vep", "eos", "seam", "spline_bc", "pressure",
    "linear", "stokes_scaling", "schur_precond",
    "mg_operator", "mg_vel_solver", "mg_smoother", "mg_smoothing",
    "pic_mode", "advection", "mass_form", "latent_scheme",
    "maxwell_advection",
    "nu_undefined", "annulus_ic", "restart_physics", "grain_adv_scheme",
    "symmetry", "transfer_mode", "amr_indicator", "amr_policy", "hotspot_mode",
    "placement", "tracer_scheme", "tracer_projection",
    "fs_scheme", "fs_ale_smoothing", "ale_smoothing",
    "eta_averaging", "k_averaging", "G_averaging", "H_averaging", "B_averaging",
    "table_interp", "table_format",
    "mode", "porosity_scheme", "porosity_advection", "vtu_mode", "vtu_encoding",
])

"""
    PostprocessConfig(; output_dir="output", vtu_every=0, vtu_mode=:auto,
                        vtu_encoding=:binary, xdmf_every=0, pvd=true,
                        csv_history=true, depth_profile_every=0,
                        depth_profile_nz=32, geodynamics_every=0,
                        write_final=true)

Declarative postprocessing schedule for [`make_postprocess_callback`](@ref),
[`run_toml_card`](@ref), and the `[postprocess]` TOML section.

- `output_dir`: directory receiving generated VTU/PVD/XDMF/CSV artifacts.
- `vtu_every`: write a `.vtu` snapshot every `N` steps (`0` disables periodic VTU).
- `vtu_mode`: `:auto`, `:biquadratic`, or `:subquad` (passed to [`export_vtu`](@ref)).
- `vtu_encoding`: `:binary` or `:ascii`.
- `xdmf_every`: write an HDF5+XDMF snapshot every `N` steps (`0` disables).
- `pvd`: maintain a ParaView collection `solution.pvd` for written `.vtu` steps.
- `csv_history`: write `history.csv` on completion.
- `depth_profile_every`: write quadrature-weighted horizontal/radial depth
  profiles (`profiles/profile_NNNNNN.csv`) every `N` steps (`0` disables).
- `depth_profile_nz`: number of vertical/radial bins (`>= 1`, default `32`).
- `geodynamics_every`: append surface/plate/topography diagnostics to
  `geodynamics.csv` every `N` steps (`0` disables).
- `write_final`: emit final snapshot/profile/history on completion even when the
  final step is not a multiple of the cadence.
"""
struct PostprocessConfig
    output_dir::String
    vtu_every::Int
    vtu_mode::Symbol
    vtu_encoding::Symbol
    xdmf_every::Int
    pvd::Bool
    csv_history::Bool
    depth_profile_every::Int
    depth_profile_nz::Int
    geodynamics_every::Int
    write_final::Bool
    function PostprocessConfig(; output_dir::AbstractString="output",
                               vtu_every::Integer=0,
                               vtu_mode::Symbol=:auto,
                               vtu_encoding::Symbol=:binary,
                               xdmf_every::Integer=0,
                               pvd::Bool=true,
                               csv_history::Bool=true,
                               depth_profile_every::Integer=0,
                               depth_profile_nz::Integer=32,
                               geodynamics_every::Integer=0,
                               write_final::Bool=true)
        od = String(output_dir)
        isempty(strip(od)) && throw(ArgumentError(
            "PostprocessConfig: output_dir must be a non-empty string"))
        ve = Int(vtu_every); xe = Int(xdmf_every)
        de = Int(depth_profile_every); dnz = Int(depth_profile_nz)
        ge = Int(geodynamics_every)
        ve >= 0 || throw(ArgumentError("PostprocessConfig: vtu_every must be >= 0 (got $ve)"))
        xe >= 0 || throw(ArgumentError("PostprocessConfig: xdmf_every must be >= 0 (got $xe)"))
        de >= 0 || throw(ArgumentError("PostprocessConfig: depth_profile_every must be >= 0 (got $de)"))
        dnz >= 1 || throw(ArgumentError("PostprocessConfig: depth_profile_nz must be >= 1 (got $dnz)"))
        ge >= 0 || throw(ArgumentError("PostprocessConfig: geodynamics_every must be >= 0 (got $ge)"))
        vtu_mode in (:auto, :biquadratic, :subquad) || throw(ArgumentError(
            "PostprocessConfig: vtu_mode must be :auto, :biquadratic, or :subquad (got :$vtu_mode)"))
        vtu_encoding in (:binary, :ascii) || throw(ArgumentError(
            "PostprocessConfig: vtu_encoding must be :binary or :ascii (got :$vtu_encoding)"))
        return new(od, ve, vtu_mode, vtu_encoding, xe, pvd, csv_history,
                   de, dnz, ge, write_final)
    end
end

Base.:(==)(a::PostprocessConfig, b::PostprocessConfig) =
    a.output_dir == b.output_dir &&
    a.vtu_every == b.vtu_every &&
    a.vtu_mode === b.vtu_mode &&
    a.vtu_encoding === b.vtu_encoding &&
    a.xdmf_every == b.xdmf_every &&
    a.pvd == b.pvd &&
    a.csv_history == b.csv_history &&
    a.depth_profile_every == b.depth_profile_every &&
    a.depth_profile_nz == b.depth_profile_nz &&
    a.geodynamics_every == b.geodynamics_every &&
    a.write_final == b.write_final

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
