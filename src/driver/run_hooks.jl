

# Stage U5: zero-overhead time binding for `(x, y, t)` boundary/field closures.
# Standard 2-argument `(x, y)` closures return `false` here so `_bind_params_time`
# is never entered and the historical `Params` struct is reused untouched.
@inline _is_time_fn(::Nothing) = false
@inline _is_time_fn(f::Function) = applicable(f, 0.0, 0.0, 0.0)

function _has_time_dep_closures(pr::Params)
    return _is_time_fn(pr.eta_custom) ||
           _is_time_fn(pr.eta_multiplier) || _is_time_fn(pr.rho_multiplier) ||
           _is_time_fn(pr.H_fun) ||
           any(_is_time_fn, pr.wall_u) || any(_is_time_fn, pr.wall_un) ||
           any(_is_time_fn, pr.wall_t) || any(_is_time_fn, pr.wall_tn)
end

# Stage W4: top-level `@noinline` ALE free-surface helpers (supports both
# `FreeSurfaceBox` and `FreeSurfaceAnnulus`, water/ice surface loads, harmonic
# internal mesh smoothing, surface processes, and Newton–FSSA; kept top-level
# to avoid nested-closure / union-splitting bloat inside `_run_semquad_simulation`).
# Concrete non-parametric container for free-surface load/process hooks so
# `_run_semquad_simulation` never recompiles for distinct user closures or
# `AbstractSurfaceProcess` subtypes (`V3-BUG-020` compiler hygiene).
struct _FSRunHooks
    load_top::Union{Nothing,WaterLoadModel,Function}
    load_bot::Union{Nothing,WaterLoadModel,Function}
    surface_process::Union{Nothing,AbstractSurfaceProcess}
end
const _NO_FS_HOOKS = _FSRunHooks(nothing, nothing, nothing)

# Stage W5 + X1.3: concrete non-parametric container for core cooling, Katz
# partial melting, deterministic multi-threading, and X1.3 stress/weakening EV
# knobs (keeps `_run_semquad_simulation` below Julia's keyword-sorter / LLVM
# register-allocation cliff, `V3-BUG-020`).
struct _W5RunHooks
    core_cooling::Union{Nothing,CoreCoolingModel}
    melting_model::Union{Nothing,KatzMeltingModel}
    melting_scales::Union{Nothing,MantleScales}
    melting_X_H2O::Float64
    assemble_threads::Int
    tracer_threads::Int
    dg_threads::Int
    weak_ev::Float64
    weak_ev_cmax::Float64
    maxwell_advection::Symbol
    maxwell_ev::Float64
    maxwell_ev_cmax::Float64
    maxwell_kappa::Float64
    two_phase::Union{Nothing,TwoPhaseModel}
    porosity0::Union{Nothing,Vector{Float64}}
    volatile0::Union{Nothing,Vector{Float64}}
end
const _NO_W5_HOOKS = _W5RunHooks(nothing, nothing, nothing, 0.0, 1, 1, 1,
                                 0.0, 0.052, :none, 0.5, 0.052, 0.0,
                                 nothing, nothing, nothing)

# Unified Params clone helper (fixes V3-BUG-012 so every Params field is
# preserved identically by `_bind_params_time` and `_with_kH_params`).
function _copy_params(pr::Params;
                      Ra=pr.Ra,
                      H=pr.H,
                      eta_custom=pr.eta_custom,
                      eta_multiplier=pr.eta_multiplier,
                      rho_multiplier=pr.rho_multiplier,
                      wall_u=pr.wall_u,
                      wall_un=pr.wall_un,
                      wall_t=pr.wall_t,
                      wall_tn=pr.wall_tn,
                      Twall_bot=pr.Twall_bot,
                      k_fun=pr.k_fun,
                      H_fun=pr.H_fun,
                      G_fun=pr.G_fun)
    return Params(
        Float64(Ra), Float64(H), pr.H_half_life, pr.eta_law,
        pr.deta_T, pr.eta_b, pr.eta_c, pr.eta_E, pr.eta_T0,
        pr.yield_c, pr.yield_phi, pr.yield_taumax,
        pr.yield_eps_min, pr.yield_damper, pr.eta_const,
        pr.eta_min, pr.eta_max, pr.bc, pr.supg,
        pr.eta_soft, pr.div_penalty, eta_custom,
        eta_multiplier, rho_multiplier,
        pr.shear_modulus,
        wall_u, wall_un, wall_t, wall_tn,
        pr.rho_heating, pr.rho_cp, pr.tosi, pr.Di,
        pr.heating_adiabatic, pr.heating_dissipation,
        pr.refstate, pr.rho_ref_weight,
        pr.compress_p, pr.compress_gamma,
        pr.Twall_top, Float64(Twall_bot), pr.side_thermal,
        pr.Twall_left, pr.Twall_right, pr.deviatoric,
        pr.latent_L, pr.latent_mode,
        pr.comp_Ad, pr.comp_Ed, pr.comp_Vd,
        pr.comp_As, pr.comp_Es, pr.comp_Vs,
        pr.comp_n, pr.comp_Tcut, pr.comp_eps_min, pr.comp_rule,
        pr.yield_c_grad, pr.yield_mu_grad,
        pr.weak_f, pr.weak_eps_ref, pr.weak_heal_time, pr.weak_mode,
        pr.wall_bc, pr.eta_ref, pr.maxwell_corotation,
        pr.comp_B, pr.deta_C,
        pr.top_thermal, pr.bot_thermal, pr.qwall_top, pr.qwall_bot,
        pr.robin_alpha_top, pr.robin_alpha_bot,
        k_fun, H_fun, G_fun,
        pr.peierls_A, pr.peierls_E, pr.peierls_V,
        pr.peierls_sigma, pr.peierls_p, pr.peierls_q, pr.peierls_n,
        pr.maxwell_vep, pr.maxwell_corot_load,
        pr.grain_m, pr.grain_p, pr.grain_k, pr.grain_E, pr.grain_V,
        pr.grain_recryst, pr.grain_min, pr.grain_max, pr.grain_d0,
        pr.yield_tensile)
end

function _bind_params_time(pr::Params, t::Float64)
    return _copy_params(pr;
                        eta_custom=_bind_time_fn(pr.eta_custom, t),
                        eta_multiplier=_bind_time_fn(pr.eta_multiplier, t),
                        rho_multiplier=_bind_time_fn(pr.rho_multiplier, t),
                        wall_u=_bind_time_tuple(pr.wall_u, t),
                        wall_un=_bind_time_tuple(pr.wall_un, t),
                        wall_t=_bind_time_tuple(pr.wall_t, t),
                        wall_tn=_bind_time_tuple(pr.wall_tn, t),
                        H_fun=_bind_time_fn(pr.H_fun, t))
end

# Stage V2: build a `Params` clone carrying material-derived `k_fun`/`H_fun`
# closures while preserving every other field verbatim.
function _with_kH_params(pr::Params,
                         k_fn::Union{Nothing,Function},
                         H_fn::Union{Nothing,Function})
    return _copy_params(pr; k_fun=k_fn, H_fun=H_fn)
end

