# Globalization of the *per-time-step* nonlinear solve of the quadtree driver.
#
# The driver's step is the fixed point of one Picard sweep
#
#   u(theta)  = Stokes(eta(T(theta), eps(u_lagged))),      (momentum + mass)
#   theta_new = A_E(u)^{-1} rhs(theta, u),                (BDF2 / backward Euler)
#
# with `A_E = (a/dt) M + K + C(u)` and `rhs = (b/dt) M theta + ... + F(u)` (see
# `solve_semquad_energy`).  `pic_mode = :picard` iterates that map; it diverges
# for a strongly strain-rate dependent viscosity because the map's spectral
# radius exceeds one (measured on the composite law: Vrms 19.8 -> 23.2 -> 43.7
# over three iterations).
#
# This file adds the alternative `pic_mode = :newton`: a damped Newton-Krylov
# solve of the *coupled* per-step residual
#
#     r_S = Cu' (fv - K u - Bm' p)              momentum  (eta = eta(T, eps(u)))
#     r_C = gr - Bs uhat                        mass
#     r_E = Cfree' (A_E(u) theta - rhs(theta,u)) energy
#
# with the analytic Jacobian
#
#     d r_S / du = -(Kred + Kgeo)               Kgeo from deta/deps (G156 wiring)
#     d r_S / dth = Cu' (Ra Mv dth - K(deta_T) u)
#     d r_E / du  = Cfree' (C(du) theta - F(du))
#     d r_E / dth = Cfree' (A_E - (b/dt) M) Cfree
#
# i.e. the same blocks as the steady coupled Newton (`semquad_coupled.jl`) but
# with the time-step energy operator and with the strain-rate tangent Kgeo that
# a temperature-only law does not need.  The globalization is a backtracking
# line search on the block-scaled residual that halves on every increase, and a
# Status: supports `linear = :direct`, `linear = :mg` (matrix-free `Kgeo`/`Kp`
# tangent with an SPD Picard multigrid + Schur preconditioner built once per
# Newton iteration and Eisenstat–Walker Choice 2 FGMRES, Fraters et al. 2019;
# G304), and `linear = :auto`, on both `CartesianBox` and mapped geometries
# (including `PolarAnnulus`), with `eta_ref`, `eta_multiplier`, `rho_multiplier`,
# compositional buoyancy, and `:flux`/`:robin` thermal BCs.  Still refuses a
# reference state (TALA/ALA), the compressible momentum term, `nu_cbf`, and
# non-default per-wall velocity/traction data.  A failed Newton falls back to
# Picard in the driver and `pic_diag` records it.
#
# The strain-rate dependence is supplied by the caller through `make_eta`, so
# this file contains no rheology: `make_eta(theta, ufull)` returns
# `(eta_fun, deta_T_fun, deta_eps_fun)` evaluated at the given state
# (`deta_eps_fun = nothing` for a law that does not depend on the strain rate).

"""
    _semquad_step_residual_ctx(ss, qt, pr, theta_nm1, theta_n, theta, ufull,
                               pfull,
                               make_eta, leaves; dt, dt_prev, firststep,
                               advection, ev, ev_cmax, ev_alpha, ev_timestep,
                               geo_spd_safety, phases, latent_scheme)

Assemble the Stokes system and the energy operator of one time step at the state
`(theta, ufull, pfull)` and return the residual `(r_S, r_C, r_E)` together with
everything the Jacobian-vector product and the preconditioner need.  Internal
helper of [`semquad_step_newton`](@ref).

`phases` adds the phase-transition buoyancy to the momentum residual and the
latent heat (apparent heat capacity) to the energy operator.  With
`latent_scheme = :implicit` (default) the capacity/source are evaluated at the
current iterate `theta` (an extra nonlinearity the Jacobian linearises);
`:lagged` freezes them at the start-of-step `theta_n`, so they are linear in the
iterate.  `:lagged` is first order in the latent coupling and is meant as a
diagnostic: the measured orders and the benchmark recommendation are recorded.
"""
@inline _is_unit_constraint(C::SparseMatrixCSC{Float64,Int}) =
    nnz(C) == size(C, 2)

struct _NewtonALEHooks
    vel::Any
    vel_lin::Any
    next_sq::Any
    sq_prev::Union{Nothing,SemQuad}
    ux_prev::Union{Nothing,Vector{Float64}}
    uz_prev::Union{Nothing,Vector{Float64}}
end
_NewtonALEHooks(vel, vel_lin) = _NewtonALEHooks(vel, vel_lin, nothing, nothing, nothing, nothing)
_NewtonALEHooks(vel, vel_lin, next_sq, sq_prev) =
    _NewtonALEHooks(vel, vel_lin, next_sq, sq_prev, nothing, nothing)

@noinline function _eval_ale_vel(h::_NewtonALEHooks, ux::Vector{Float64},
                                 uz::Vector{Float64})::Tuple{Vector{Float64},Vector{Float64}}
    return h.vel(ux, uz)
end

@noinline function _eval_ale_vel_lin(h::_NewtonALEHooks, ux::Vector{Float64},
                                     uz::Vector{Float64}, dux::Vector{Float64},
                                     duz::Vector{Float64})::Tuple{Vector{Float64},Vector{Float64}}
    return h.vel_lin(ux, uz, dux, duz)
end

@noinline function _eval_ale_next_sq(h::_NewtonALEHooks, ux::Vector{Float64},
                                     uz::Vector{Float64})::Union{Nothing,SemQuad}
    h.next_sq === nothing && return nothing
    return h.next_sq(ux, uz)
end

struct _StepCtxOpts
    dt::Float64
    dt_prev::Float64
    firststep::Bool
    advection::Symbol
    ev::Float64
    ev_cmax::Float64
    ev_alpha::Int
    ev_timestep::Int
    geo_spd_safety::Float64
    phases::Vector{PhaseTransition}
    latent_scheme::Symbol
    chi::Any
    chi_n::Any
    chi_nm1::Any
    weak_ev::Float64
    weak_ev_cmax::Float64
    material_model::Any
    comp_fields::Any
    grain_d::Any
    elastic_stress::Any
    make_elastic::Any
    make_elastic_adj::Any
    make_dissipation::Any
    make_dissipation_adj::Any
    comp_buoy::Any
    make_buoy::Any
    rho_cp_fun::Any
    alpha_rho_fun::Any
    mass_form::Symbol
    compress_block::Any
    K_extra::Any
    ale_hooks::Any
    heating_scale::Float64
    use_mg::Bool
    mg_threads::Int
    assemble_threads::Int
end

function _semquad_step_residual_ctx(ss::SemStokes, qt::Quadtree, pr::Params,
                                    theta_nm1::Vector{Float64},
                                    theta_n::Vector{Float64},
                                    theta::Vector{Float64},
                                    ufull::Vector{Float64},
                                    pfull::Vector{Float64},
                                    make_eta::Function,
                                    leaves::Set{NTuple{3,Int}};
                                    dt::Float64, dt_prev::Float64,
                                    firststep::Bool,
                                    advection::Symbol=:galerkin,
                                    ev::Float64=0.0, ev_cmax::Float64=0.052,
                                    ev_alpha::Int=2, ev_timestep::Int=0,
                                    geo_spd_safety::Float64=0.0,
                                    phases::Vector{PhaseTransition}=PhaseTransition[],
                                    latent_scheme::Symbol=:implicit,
                                    chi::Union{Nothing,Vector{Float64}}=nothing,
                                    chi_n::Union{Nothing,Vector{Float64}}=nothing,
                                    chi_nm1::Union{Nothing,Vector{Float64}}=nothing,
                                    weak_ev::Float64=0.0,
                                    weak_ev_cmax::Float64=0.052,
                                    material_model::Union{Nothing,MaterialModel}=nothing,
                                    comp_fields::Union{Nothing,Vector{Vector{Float64}}}=nothing,
                                    grain_d::Union{Nothing,Vector{Float64}}=nothing,
                                    elastic_stress::Union{Nothing,NTuple{3,Vector{Float64}}}=nothing,
                                    make_elastic::Union{Nothing,Function}=nothing,
                                    make_elastic_adj::Union{Nothing,Function}=nothing,
                                    make_dissipation::Union{Nothing,Function}=nothing,
                                    make_dissipation_adj::Union{Nothing,Function}=nothing,
                                    comp_buoy::Union{Nothing,Function}=nothing,
                                    make_buoy::Union{Nothing,Function}=nothing,
                                    rho_cp_fun::Union{Nothing,Function}=nothing,
                                    alpha_rho_fun::Union{Nothing,Function}=nothing,
                                    mass_form::Symbol=:anelastic,
                                    compress_block::Union{Nothing,SparseMatrixCSC{Float64,Int}}=nothing,
                                    K_extra::Union{Nothing,SparseMatrixCSC{Float64,Int}}=nothing,
                                    ale_hooks::Union{Nothing,_NewtonALEHooks}=nothing,
                                    heating_scale::Float64=1.0,
                                    use_mg::Bool=false,
                                    mg_threads::Int=1,
                                    assemble_threads::Int=1)
    opt = _StepCtxOpts(dt, dt_prev, firststep, advection,
                       ev, ev_cmax, ev_alpha, ev_timestep,
                       geo_spd_safety, phases, latent_scheme,
                       chi, chi_n, chi_nm1, weak_ev, weak_ev_cmax,
                       material_model, comp_fields, grain_d,
                       elastic_stress, make_elastic, make_elastic_adj,
                       make_dissipation, make_dissipation_adj,
                       comp_buoy, make_buoy, rho_cp_fun, alpha_rho_fun,
                       mass_form, compress_block, K_extra, ale_hooks,
                       heating_scale, use_mg, mg_threads, assemble_threads)
    return _semquad_step_residual_ctx_impl(
        ss, qt, pr, theta_nm1, theta_n, theta, ufull, pfull,
        Base.inferencebarrier(make_eta), leaves, opt)
end

@noinline function _semquad_step_residual_ctx_impl(
        ss::SemStokes, qt::Quadtree, pr::Params,
        theta_nm1::Vector{Float64},
        theta_n::Vector{Float64},
        theta::Vector{Float64},
        ufull::Vector{Float64},
        pfull::Vector{Float64},
        @nospecialize(make_eta),
        leaves::Set{NTuple{3,Int}},
        opt::_StepCtxOpts)
    dt = opt.dt; dt_prev = opt.dt_prev; firststep = opt.firststep
    advection = opt.advection
    ev = opt.ev; ev_cmax = opt.ev_cmax; ev_alpha = opt.ev_alpha; ev_timestep = opt.ev_timestep
    geo_spd_safety = opt.geo_spd_safety
    phases = opt.phases; latent_scheme = opt.latent_scheme
    chi = opt.chi; chi_n = opt.chi_n; chi_nm1 = opt.chi_nm1
    weak_ev = opt.weak_ev; weak_ev_cmax = opt.weak_ev_cmax
    material_model = opt.material_model; comp_fields = opt.comp_fields; grain_d = opt.grain_d
    elastic_stress = opt.elastic_stress
    make_elastic = opt.make_elastic; make_elastic_adj = opt.make_elastic_adj
    make_dissipation = opt.make_dissipation; make_dissipation_adj = opt.make_dissipation_adj
    comp_buoy = opt.comp_buoy; make_buoy = opt.make_buoy
    rho_cp_fun = opt.rho_cp_fun; alpha_rho_fun = opt.alpha_rho_fun
    mass_form = opt.mass_form; compress_block = opt.compress_block
    K_extra = opt.K_extra; ale_hooks = opt.ale_hooks
    heating_scale = opt.heating_scale; use_mg = opt.use_mg
    mg_threads = opt.mg_threads; assemble_threads = opt.assemble_threads
    latent_scheme in (:implicit, :lagged) ||
        throw(ArgumentError("latent_scheme must be :implicit or :lagged"))
    sq = ss.su
    N = sq.N
    g = sq.geom
    z2 = (x, y) -> 0.0
    # `make_eta(theta, ufull, pfull[, chi])` returns `(eta_fun, deta_T_fun,
    # deta_eps_fun)` and optionally the Drucker-Prager pressure derivative as a
    # fourth entry `deta_dp_fun(x, y, edot, p)` and the
    # weakening derivative as a fifth `deta_dchi_fun(x, y, edot)` (§9.4).  A
    # `make_eta` that does not accept the strain-weakening field is called with
    # three arguments, so the historical contract still works.
    mk = applicable(make_eta, theta, ufull, pfull, chi) ?
         make_eta(theta, ufull, pfull, chi) : make_eta(theta, ufull, pfull)
    length(mk) >= 3 ||
        throw(ArgumentError("make_eta must return at least " *
                            "(eta_fun, deta_T_fun, deta_eps_fun)"))
    eta_fun = mk[1]; deta_T_fun = mk[2]; deta_eps_fun = mk[3]
    if deta_T_fun === nothing && (pr.eta_law === :composite || pr.eta_law === :tosi)
        throw(ArgumentError(
            "Newton/adjoint residual context with strain-rate-dependent eta_law=:$(pr.eta_law) " *
            "requires make_eta to return a non-nothing deta_T_fun"))
    end
    dp_fun = length(mk) >= 4 ? mk[4] : nothing
    dchi_fun = length(mk) >= 5 ? mk[5] : nothing
    deta_u_corr_fun = length(mk) >= 6 ? mk[6] : nothing
    el_stress_use = make_elastic === nothing ? elastic_stress :
                    make_elastic(theta, ufull, pfull, chi)
    diss_fun = make_dissipation === nothing ? nothing :
               make_dissipation(theta, ufull, pfull, chi)
    # Buoyancy load with the density hook (G248), optional TALA/ALA refstate,
    # mapped geometry, or compositional buoyancy: `CartesianBox` without
    # `comp_buoy`/`refstate` keeps the historical vertical closure verbatim.
    th_at = (x, y) -> QuaST._semquad_eval_at(sq, theta, x, y, leaves)
    dbuoy_dth_fn = nothing
    if make_buoy !== nothing
        buoy_fn, dbuoy_dth_fn = make_buoy(theta)
        fx_load, fz_load = _semquad_buoyancy_load(pr, g, th_at, phases;
                                                  comp_buoy=comp_buoy,
                                                  buoy_override=buoy_fn)
    elseif g isa CartesianBox && comp_buoy === nothing && pr.refstate === nothing
        fx_load = z2
        fz_load = if isempty(phases)
            theta_buoyancy_load(pr, th_at)
        else
            m = pr.rho_multiplier
            m === nothing ?
                ((x, y) -> begin
                     th = th_at(x, y)
                     pr.Ra * th + semquad_phase_buoyancy(pr, phases, y, th)
                 end) :
                ((x, y) -> begin
                     th = th_at(x, y)
                     pr.Ra * m(x, y) * th +
                         semquad_phase_buoyancy(pr, phases, y, th)
                 end)
        end
    else
        fx_load, fz_load = _semquad_buoyancy_load(pr, g, th_at, phases;
                                                  comp_buoy=comp_buoy)
    end
    local mrho::Any = mass_rho_fun(pr)
    local mdrho::Any = mass_drho_fun(pr)
    local Pcm::Any = (compress_block === nothing && pr.compress_p) ?
                     compress_block_fun(ss, qt, pr) : compress_block
    local el_arg::Any = el_stress_use
    local kex_arg::Any = K_extra
    local fx_arg::Any = fx_load
    local fz_arg::Any = fz_load
    local eta_arg::Any = eta_fun
    local geo_u_arg::Any = deta_eps_fun === nothing ? nothing : ufull
    local geo_c_arg::Any = deta_eps_fun
    local dp_c_arg::Any = dp_fun
    geo_data = nothing
    kp_data = nothing
    if use_mg
        sys = solve_semquad_stokes_var(ss, qt, eta_arg, fx_arg, fz_arg,
                                       z2, z2;
                                       bc=pr.bc, wall_bc=pr.wall_bc,
                                       wall_u=pr.wall_u, wall_un=pr.wall_un,
                                       wall_t=pr.wall_t, wall_tn=pr.wall_tn,
                                       linear=:mg,
                                       mg_operator=:matrixfree,
                                       mg_threads=mg_threads,
                                       assemble_threads=assemble_threads,
                                       mass_rho=mrho, mass_form=mass_form,
                                       mass_drho=mdrho,
                                       mass_rho_mult=pr.rho_multiplier,
                                       compress_block=Pcm,
                                       deviatoric=pr.deviatoric,
                                       elastic_stress=el_arg,
                                       K_extra=kex_arg,
                                       assemble_only=:mg)
        if deta_eps_fun !== nothing
            geo_data = semquad_kgeo_data(sys.mfop, ufull, deta_eps_fun;
                                         etav=sys.mfetav,
                                         geo_spd_safety=geo_spd_safety,
                                         nthreads=(assemble_threads > 1 ? assemble_threads : mg_threads))
        end
        if dp_fun !== nothing
            kp_data = _semquad_kp_data(sys.mfop, ss.sp, ufull, pfull, dp_fun)
        end
    else
        sys = dp_fun === nothing ?
              solve_semquad_stokes_var(ss, qt, eta_arg, fx_arg, fz_arg,
                                       z2, z2;
                                       bc=pr.bc, wall_bc=pr.wall_bc,
                                       wall_u=pr.wall_u, wall_un=pr.wall_un,
                                       wall_t=pr.wall_t, wall_tn=pr.wall_tn,
                                       linear=:direct,
                                       assemble_threads=assemble_threads,
                                       mass_rho=mrho, mass_form=mass_form,
                                       mass_drho=mdrho,
                                       mass_rho_mult=pr.rho_multiplier,
                                       compress_block=Pcm,
                                       deviatoric=pr.deviatoric,
                                       elastic_stress=el_arg,
                                       K_extra=kex_arg,
                                       assemble_only=true,
                                       geo_u=geo_u_arg,
                                       geo_coef=geo_c_arg,
                                       geo_spd_safety=geo_spd_safety) :
              solve_semquad_stokes_var(ss, qt, eta_arg, fx_arg, fz_arg,
                                       z2, z2;
                                       bc=pr.bc, wall_bc=pr.wall_bc,
                                       wall_u=pr.wall_u, wall_un=pr.wall_un,
                                       wall_t=pr.wall_t, wall_tn=pr.wall_tn,
                                       linear=:direct,
                                       assemble_threads=assemble_threads,
                                       mass_rho=mrho, mass_form=mass_form,
                                       mass_drho=mdrho,
                                       mass_rho_mult=pr.rho_multiplier,
                                       compress_block=Pcm,
                                       deviatoric=pr.deviatoric,
                                       elastic_stress=el_arg,
                                       K_extra=kex_arg,
                                       assemble_only=true,
                                       geo_u=geo_u_arg,
                                       geo_coef=geo_c_arg,
                                       geo_spd_safety=geo_spd_safety,
                                       dp_u=ufull, dp_pfield=pfull, dp_coef=dp_c_arg)
    end
    latent_implicit = semquad_latent_active(pr, phases) &&
                      latent_scheme === :implicit
    gauge_proj = _semquad_gauge_proj_data(g, sq, sys.gauge)
    u_energy = gauge_proj === nothing ? ufull : _semquad_apply_gauge_proj(gauge_proj, ufull)
    local ux_m_use::Any = nothing
    local uz_m_use::Any = nothing
    if ale_hooks !== nothing
        ux_m_use, uz_m_use = _eval_ale_vel(ale_hooks, u_energy[1:N], u_energy[(N + 1):(2N)])
    end
    local diss_arg::Any = diss_fun
    local lat_th_arg::Any = latent_implicit ? theta : nothing
    local rcp_arg::Any = rho_cp_fun
    local ar_arg::Any = alpha_rho_fun
    parts = if ale_hooks === nothing
        solve_semquad_energy(sq, qt, pr, theta_n, theta_nm1,
                             u_energy[1:N], u_energy[(N + 1):(2N)], dt, dt_prev,
                             firststep; advection=advection,
                             heating_scale=heating_scale, ev=ev,
                             ev_cmax=ev_cmax, ev_alpha=ev_alpha,
                             ev_timestep=ev_timestep, eta_fun=eta_arg,
                             dissipation_fun=diss_arg,
                             phases=phases,
                             latent_theta=lat_th_arg,
                             rho_cp_fun=rcp_arg,
                             alpha_rho_fun=ar_arg,
                             mass_form=mass_form,
                             assemble_threads=assemble_threads,
                             return_parts=true)
    else
        local sq_n_ale::Any = (advection === :conservative && ale_hooks.next_sq !== nothing) ?
                   _eval_ale_next_sq(ale_hooks, u_energy[1:N], u_energy[(N + 1):(2N)]) :
                   nothing
        local sq_p_ale::Any = (advection === :conservative && sq_n_ale !== nothing) ?
                   ale_hooks.sq_prev : nothing
        local uxp_ale::Any = sq_p_ale === nothing ? nothing : ale_hooks.ux_prev
        local uzp_ale::Any = sq_p_ale === nothing ? nothing : ale_hooks.uz_prev
        parts_ale = solve_semquad_energy(sq, qt, pr, theta_n, theta_nm1,
                                         u_energy[1:N], u_energy[(N + 1):(2N)], dt, dt_prev,
                                         firststep; advection=advection,
                                         heating_scale=heating_scale, ev=ev,
                                         ev_cmax=ev_cmax, ev_alpha=ev_alpha,
                                         ev_timestep=ev_timestep, eta_fun=eta_arg,
                                         dissipation_fun=diss_arg,
                                         phases=phases,
                                         latent_theta=lat_th_arg,
                                         ux_mesh=ux_m_use, uz_mesh=uz_m_use,
                                         rho_cp_fun=rcp_arg,
                                         alpha_rho_fun=ar_arg,
                                         mass_form=mass_form,
                                         assemble_threads=assemble_threads,
                                         sq_next=sq_n_ale,
                                         sq_prev=sq_p_ale,
                                         ux_prev=uxp_ale,
                                         uz_prev=uzp_ale,
                                         return_parts=true)
        if sq_n_ale !== nothing && sq_n_ale.geom.stamp != sq.geom.stamp
            evict_geometry_cache!(sq_n_ale.geom.stamp)
        end
        parts_ale
    end
    nf = size(sys.Cu, 2)
    nfp = size(sys.Cp, 2)
    nt = size(parts.Cfree, 2)
    if use_mg
        # Matrix-free exact full-space residual (UPG-016): valid on arbitrary
        # hanging-node AMR, curved free-slip walls, open walls, FSSA, and compress_p.
        Ku_full = zeros(Float64, 2 * N)
        if sys.mfpar !== nothing
            _semquad_apply_K_raw_threaded!(Ku_full, sys.mfop, sys.mfetav,
                                           ufull, sys.mfpar)
        else
            _semquad_apply_K_raw!(Ku_full, sys.mfop, sys.mfetav,
                                  ufull, sys.mfwork)
        end
        K_extra === nothing || mul!(Ku_full, K_extra, ufull, 1.0, 1.0)
        Kred_true = nothing
        Bmm_p = sys.Bmm === nothing ? (sys.Bm' * pfull) : (sys.Bmm * pfull)
        rS = sys.Cu' * (sys.fv .- Ku_full .+ Bmm_p)
        rC = sys.Cp' * (sys.Bc * ufull)
    elseif g isa CartesianBox && _is_unit_constraint(sys.Cu) &&
           _is_unit_constraint(sys.Cp)
        # Historical unconstrained box direct path verbatim (bitwise pin).
        uhat = sys.Cu' * (ufull - sys.u0)
        phat = sys.Cp' * (pfull - sys.p0)
        Kred_true = if sys.Kgeo === nothing
            sys.Kred
        elseif sys.K_extra_red === nothing
            sys.Cu' * sys.K * sys.Cu
        else
            sys.Cu' * sys.K * sys.Cu + sys.K_extra_red
        end
        rS = sys.fr - Kred_true * uhat - sys.Bt * phat
        rC = sys.gr - sys.Bs * uhat
    else
        # UPG-016 / V3-BUG-004 fix on direct constrained/mapped/FSSA paths.
        Kred_true = if sys.Kgeo === nothing
            sys.Kred
        elseif sys.K_extra_red === nothing
            sys.Cu' * sys.K * sys.Cu
        else
            sys.Cu' * sys.K * sys.Cu + sys.K_extra_red
        end
        Ku_full = sys.K * ufull
        K_extra === nothing || mul!(Ku_full, K_extra, ufull, 1.0, 1.0)
        Bmm_p = sys.Bmm === nothing ? (sys.Bm' * pfull) : (sys.Bmm * pfull)
        rS = sys.Cu' * (sys.fv .- Ku_full .+ Bmm_p)
        rC = sys.Cp' * (sys.Bc * ufull)
    end
    rE = parts.Cfree' * (parts.A * theta - parts.rhs)
    # `parts.Ar = Cfree' A_E Cfree` is exactly the `d r_E / d theta` block (the
    # mass term of `rhs` belongs to the start-of-step level, so it does not
    # depend on the iterate), and it also defines the Picard-equivalent change.
    FAr = lu(parts.Ar)
    # ---- strain weakening ---------------------------
    # `chi` is the current iterate of the weakening field, `chi_n`/`chi_nm1`
    # the two BDF2 levels (frozen during the step).  With `chi === nothing`
    # every line below is skipped and the system is exactly the 3-block one.
    weak = chi !== nothing
    partsW = nothing
    rW = nothing
    FArW = nothing
    Kchi_red = nothing
    wW = 0.0
    if weak
        (chi_n === nothing || chi_nm1 === nothing) &&
            throw(ArgumentError("the weakening residual needs the two " *
                                "start-of-step levels chi_n and chi_nm1"))
        partsW = solve_semquad_weakening(sq, ss.sp, qt, pr, chi_n, chi_nm1,
                                         theta, u_energy[1:N],
                                         u_energy[(N + 1):(2N)], pfull, dt,
                                         dt_prev, firststep;
                                         advection=advection, chi_src=chi,
                                         ux_mesh=ux_m_use, uz_mesh=uz_m_use,
                                         weak_ev=weak_ev,
                                         weak_ev_cmax=weak_ev_cmax,
                                         material_model=material_model,
                                         comp_fields=comp_fields,
                                         grain_d=grain_d,
                                         return_parts=true)
        rW = partsW.Cfree' * (partsW.A * chi - partsW.rhs)
        FArW = lu(partsW.Ar)
        wW = max(norm(partsW.Cfree' * partsW.rhs), 1.0e-30)
        if dchi_fun !== nothing
            Kchi = assemble_semquad_deta_chi(sq, qt, dchi_fun, ufull;
                                             deviatoric=pr.deviatoric)
            Kchi_red = sys.Cu' * Kchi * partsW.Cfree
        end
    end
    return (sys=sys, parts=parts, eta_fun=eta_fun, deta_T_fun=deta_T_fun,
            deta_eps_fun=deta_eps_fun, dp_fun=dp_fun, dchi_fun=dchi_fun,
            deta_u_corr_fun=deta_u_corr_fun, make_elastic=make_elastic,
            make_elastic_adj=make_elastic_adj,
            dissipation_fun=diss_fun, make_dissipation=make_dissipation,
            make_dissipation_adj=make_dissipation_adj,
            dbuoy_dth_fn=dbuoy_dth_fn,
            gauge_proj=gauge_proj, u_energy=u_energy,
            ux_mesh=ux_m_use, uz_mesh=uz_m_use, mass_form=mass_form,
            heating_scale=heating_scale, advection=advection,
            ev=ev, ev_cmax=ev_cmax, ev_alpha=ev_alpha, ev_timestep=ev_timestep,
            ale_hooks=ale_hooks, dt=dt, dt_prev=dt_prev,
            geo_data=geo_data, kp_data=kp_data, use_mg=use_mg,
            nf=nf, nfp=nfp, nt=nt, FAr=FAr,
            Kred_true=Kred_true, rS=rS, rC=rC, rE=rE, qt=qt, sp=ss.sp,
            pfull=pfull, phases=phases, theta_n=theta_n, theta_nm1=theta_nm1,
            latent_implicit=latent_implicit,
            weak=weak, chi=chi, partsW=partsW, rW=rW, FArW=FArW,
            Kchi_red=Kchi_red, wW=wW,
            weak_ev=weak_ev, weak_ev_cmax=weak_ev_cmax, grain_d=grain_d,
            nw=weak ? size(partsW.Cfree, 2) : 0)
end

"""
    _semquad_step_change(ctx, theta)

The driver's own convergence measure for one step,
`||theta_new - theta|| / max(||theta_new||, 1e-30)` with
`theta_new = A_E^{-1}(rhs)` — identical to the quantity the Picard loop tests
against `pic_tol`, and evaluated from the stored residual so that the Newton and
Picard iteration counts are compared on the same scale.  With a weakening field
the change is the maximum of the temperature and `chi` updates and the residual
gains the `r_W` block.  Returns `(change, scaled_residual)`.
"""
function _semquad_step_change(ctx, theta::Vector{Float64}, wS::Float64,
                              wC::Float64, wE::Float64)
    rEfull = ctx.parts.A * theta - ctx.parts.rhs
    dth = -ctx.parts.Cfree * (ctx.FAr \ (ctx.parts.Cfree' * rEfull))
    change = norm(dth) / max(norm(theta + dth), 1.0e-30)
    res = sqrt((norm(ctx.rS) / max(wS, 1.0e-30))^2 +
               (norm(ctx.rC) / max(wC, 1.0e-30))^2 +
               (norm(ctx.rE) / max(wE, 1.0e-30))^2)
    if ctx.weak
        rWfull = ctx.partsW.A * ctx.chi - ctx.partsW.rhs
        dchi = -ctx.partsW.Cfree *
               (ctx.FArW \ (ctx.partsW.Cfree' * rWfull))
        change = max(change,
                     norm(dchi) / max(norm(ctx.chi + dchi), 1.0e-30))
        res = sqrt(res^2 + (norm(ctx.rW) / max(ctx.wW, 1.0e-30))^2)
    end
    return change, res
end


"""
    semquad_step_residual(ctx, theta)

The full per-step residual `[rS; rC; rE]` of the state that produced `ctx`
(pure function of the state, exposed for the finite-difference check).
"""
semquad_step_residual(ctx, theta::Vector{Float64}) =
    ctx.weak ? vcat(ctx.rS, ctx.rC, ctx.rE, ctx.rW) : vcat(ctx.rS, ctx.rC, ctx.rE)
