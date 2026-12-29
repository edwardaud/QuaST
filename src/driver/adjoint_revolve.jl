# Stage X5: Griewank & Walther (2000, ACM TOMS 26(1):19-45) optimal binomial
# Revolve checkpointing for transient BDF2 discrete adjoints.
#
# Achieves O(snaps) peak memory storage (storing at most `snaps` Markov BDF2
# checkpoints `(step, theta, theta_prev, dt_prev, ux, uz, pv)`) while
# reproducing the exact full-storage `solve_semquad_adjoint_transient` initial
# condition gradient and parameter sensitivities to machine precision (~1e-13).

"""
    revolve_beta(snaps::Int, reps::Int) -> Int

Binomial checkpoint capacity `beta(snaps, reps) = binomial(snaps + reps, reps)`
(Griewank & Walther 2000), the maximum number of time steps that can be
reversed using `snaps` checkpoint slots and at most `reps` forward sweeps per
step.  Overflow-safe (`Int128` clamped to `typemax(Int)`).
"""
function revolve_beta(snaps::Int, reps::Int)::Int
    (snaps < 0 || reps < 0) && return 0
    (snaps == 0 || reps == 0) && return 1
    b = binomial(Int128(snaps) + Int128(reps), Int128(reps))
    return b > Int128(typemax(Int)) ? typemax(Int) : Int(b)
end

function _revolve_optimal_step(len::Int, snaps::Int)::Int
    len <= 1 && return 0
    snaps <= 1 && return 1
    # Smallest repetition count t >= 1 with beta(snaps, t) >= len
    t = 1
    while revolve_beta(snaps, t) < len
        t += 1
        t > 60 && break
    end
    # Exact Pascal split: left [a, a+delta] gets (snaps, t-1), right [a+delta, b] gets (snaps-1, t)
    delta = revolve_beta(snaps, t - 1)
    return clamp(delta, 1, len - 1)
end

"""
    revolve_actions(Nsteps::Int, snaps::Int) -> NamedTuple

Generate the optimal Griewank & Walther (2000) binomial checkpointing schedule
for reversing `Nsteps >= 1` time steps using at most `snaps >= 1` checkpoint
slots.

Returns `(actions, forward_steps, recomputations, max_slots_used)` where each
element of `actions` is a named tuple `(op, from_step, to_step, slot)`:
- `op === :store`: save current state at `from_step` into checkpoint `slot`,
- `op === :advance`: advance forward from `from_step` to `to_step`,
- `op === :restore`: restore checkpoint `slot` (at step `from_step`),
- `op === :reverse`: evaluate reverse adjoint step `to_step`.
"""
function revolve_actions(Nsteps::Int, snaps::Int)
    Nsteps >= 1 || throw(ArgumentError("revolve_actions: Nsteps must be >= 1 (got $Nsteps)"))
    snaps >= 1 || throw(ArgumentError("revolve_actions: snaps must be >= 1 (got $snaps)"))
    eff_snaps = min(snaps, Nsteps)
    ActionT = NamedTuple{(:op, :from_step, :to_step, :slot),Tuple{Symbol,Int,Int,Int}}
    actions = ActionT[]
    fwd_count = Ref(0)
    max_slot = Ref(0)
    slot_step = fill(-1, eff_snaps)

    function _sched!(a::Int, b::Int, avail::Int, slot_idx::Int)
        len = b - a
        if len == 1
            push!(actions, (op=:advance, from_step=a, to_step=b, slot=0))
            fwd_count[] += 1
            push!(actions, (op=:reverse, from_step=b, to_step=b, slot=0))
            return nothing
        end
        if avail >= len - 1
            # Zero-recomputation base case: store states a+1 .. b-1 once,
            # reverse b, then restore and reverse b-1 .. a+1 directly.
            for k in (a + 1):(b - 1)
                push!(actions, (op=:advance, from_step=k - 1, to_step=k, slot=0))
                fwd_count[] += 1
                sl = slot_idx + (k - a - 1)
                push!(actions, (op=:store, from_step=k, to_step=k, slot=sl))
                sl > max_slot[] && (max_slot[] = sl)
            end
            push!(actions, (op=:advance, from_step=b - 1, to_step=b, slot=0))
            fwd_count[] += 1
            push!(actions, (op=:reverse, from_step=b, to_step=b, slot=0))
            for k in (b - 1):-1:(a + 1)
                sl = slot_idx + (k - a - 1)
                push!(actions, (op=:restore, from_step=k, to_step=k, slot=sl))
                push!(actions, (op=:reverse, from_step=k, to_step=k, slot=0))
                slot_step[sl] = -1
            end
            return nothing
        end
        if slot_step[slot_idx] != a
            push!(actions, (op=:store, from_step=a, to_step=a, slot=slot_idx))
            slot_step[slot_idx] = a
            slot_idx > max_slot[] && (max_slot[] = slot_idx)
        end
        if avail <= 1
            # Single remaining slot holding `a`: reverse b, b-1, ..., a+1
            for k in b:-1:(a + 1)
                if k < b
                    push!(actions, (op=:restore, from_step=a, to_step=a, slot=slot_idx))
                end
                push!(actions, (op=:advance, from_step=a, to_step=k, slot=0))
                fwd_count[] += (k - a)
                push!(actions, (op=:reverse, from_step=k, to_step=k, slot=0))
            end
            slot_step[slot_idx] = -1
            return nothing
        end
        delta = _revolve_optimal_step(len, avail)
        mid = a + delta
        push!(actions, (op=:advance, from_step=a, to_step=mid, slot=0))
        fwd_count[] += delta
        _sched!(mid, b, avail - 1, slot_idx + 1)
        push!(actions, (op=:restore, from_step=a, to_step=a, slot=slot_idx))
        _sched!(a, mid, avail, slot_idx)
        slot_step[slot_idx] = -1
        return nothing
    end

    _sched!(0, Nsteps, eff_snaps, 1)
    recomp = max(fwd_count[] - Nsteps, 0)
    return (actions=actions, forward_steps=fwd_count[],
            recomputations=recomp, max_slots_used=max_slot[])
end

# Markov BDF2 checkpoint snapshot stored in one Revolve slot (carries
# `theta_prev2` so restoring step `k >= 1` allows immediate reverse adjoint
# evaluation at step `k` with zero redundant forward recomputation).
struct _RevolveState
    step::Int
    theta::Vector{Float64}
    theta_prev::Vector{Float64}
    theta_prev2::Vector{Float64}
    dt_prev::Float64
    ux::Vector{Float64}
    uz::Vector{Float64}
    pv::Vector{Float64}
    chi::Union{Nothing,Vector{Float64}}
    chi_prev::Union{Nothing,Vector{Float64}}
    chi_prev2::Union{Nothing,Vector{Float64}}
    txx::Union{Nothing,Vector{Float64}}
    tyy::Union{Nothing,Vector{Float64}}
    txy::Union{Nothing,Vector{Float64}}
    txx_prev::Union{Nothing,Vector{Float64}}
    tyy_prev::Union{Nothing,Vector{Float64}}
    txy_prev::Union{Nothing,Vector{Float64}}
end
_RevolveState(step::Int, th::Vector{Float64}, thp::Vector{Float64}, thp2::Vector{Float64},
              dtp::Float64, ux::Vector{Float64}, uz::Vector{Float64}, pv::Vector{Float64}) =
    _RevolveState(step, th, thp, thp2, dtp, ux, uz, pv,
                  nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing)
@inline _rev_copy(v::Nothing) = nothing
@inline _rev_copy(v::Vector{Float64}) = copy(v)

# Default coupled Newton forward step matching `solve_semquad_adjoint_transient`.
function _revolve_default_forward_step(ss::SemStokes, qt::Quadtree, pr::Params,
                                       make_eta::Function,
                                       step_idx::Int,
                                       th_nm1::Vector{Float64},
                                       th_n::Vector{Float64},
                                       dt_n::Float64, dt_prev::Float64,
                                       ux_g::Vector{Float64},
                                       uz_g::Vector{Float64},
                                       pv_g::Vector{Float64};
                                       t_step::Float64=0.0,
                                       heating_scale::Float64=1.0,
                                       advection::Symbol=:galerkin,
                                       ev::Float64=0.0,
                                       ev_cmax::Float64=0.052,
                                       ev_alpha::Int=2,
                                       ev_timestep::Int=0,
                                       newton_tol::Float64=1.0e-11,
                                       newton_maxit::Int=15,
                                       mass_form::Symbol=:anelastic,
                                       phases::Vector{PhaseTransition}=PhaseTransition[],
                                       latent_scheme::Symbol=:lagged,
                                       chi_nm1::Union{Nothing,Vector{Float64}}=nothing,
                                       chi_n::Union{Nothing,Vector{Float64}}=nothing,
                                       txx_n::Union{Nothing,Vector{Float64}}=nothing,
                                       tyy_n::Union{Nothing,Vector{Float64}}=nothing,
                                       txy_n::Union{Nothing,Vector{Float64}}=nothing,
                                       grain_d::Union{Nothing,Vector{Float64}}=nothing,
                                       comp_buoy::Union{Nothing,Function}=nothing,
                                       make_buoy::Union{Nothing,Function}=nothing,
                                       rho_cp_fun::Union{Nothing,Function}=nothing,
                                       alpha_rho_fun::Union{Nothing,Function}=nothing,
                                       K_extra::Union{Nothing,SparseMatrixCSC{Float64,Int}}=nothing,
                                       linear::Symbol=:direct,
                                       mg_smoother::Symbol=:auto,
                                       mg_smoothing::Symbol=:auto,
                                       mg_omega::Union{Nothing,Float64}=nothing,
                                       mg_vel_solver::Symbol=:auto,
                                       mg_tol::Float64=1.0e-8,
                                       mg_pressure_eta_tol::Float64=SEMQUAD_PRESSURE_DEFAULT_ETA_TOL,
                                       mg_threads::Union{Nothing,Int}=nothing,
                                       assemble_threads::Int=1)
    fwd_vel_s = mg_vel_solver === :auto ? (pr.deviatoric ? :gmres : :vcycle) : mg_vel_solver
    is_ve = (pr.shear_modulus > 0.0 || pr.G_fun !== nothing)
    N = ss.su.N
    mv = if is_ve
        tx0 = txx_n === nothing ? zeros(Float64, N) : txx_n
        ty0 = tyy_n === nothing ? zeros(Float64, N) : tyy_n
        tz0 = txy_n === nothing ? zeros(Float64, N) : txy_n
        semquad_maxwell_vep_step_factories(ss, qt, pr, tx0, ty0, tz0, dt_n, make_eta)
    else
        nothing
    end
    local mk_eff::Any = mv === nothing ? make_eta : mv.make_eta_eff
    local mk_el::Any = mv === nothing ? nothing : mv.make_elastic
    local mk_diss::Any = mv === nothing ? nothing : mv.make_dissipation
    local chi_arg::Any = chi_n
    local chin_arg::Any = chi_n
    local chinm1_arg::Any = chi_nm1
    local gd_arg::Any = grain_d
    local cb_arg::Any = comp_buoy
    local mb_arg::Any = make_buoy
    local rcp_arg::Any = rho_cp_fun
    local ar_arg::Any = alpha_rho_fun
    local kex_arg::Any = K_extra
    local mg_om_arg::Any = mg_omega
    local mg_th_arg::Any = mg_threads
    r = semquad_step_newton(ss, qt, pr, th_nm1, th_n, ux_g, uz_g, pv_g, mk_eff;
                            dt=dt_n, dt_prev=dt_prev, firststep=(step_idx == 1),
                            t=t_step, heating_scale=heating_scale,
                            advection=advection,
                            ev=ev, ev_cmax=ev_cmax, ev_alpha=ev_alpha,
                            ev_timestep=ev_timestep,
                            tol=newton_tol, maxit=newton_maxit,
                            mass_form=mass_form,
                            phases=phases, latent_scheme=latent_scheme,
                            chi=chi_arg, chi_n=chin_arg, chi_nm1=chinm1_arg,
                            grain_d=gd_arg,
                            make_elastic=mk_el,
                            make_dissipation=mk_diss,
                            comp_buoy=cb_arg, make_buoy=mb_arg,
                            rho_cp_fun=rcp_arg, alpha_rho_fun=ar_arg,
                            K_extra=kex_arg, linear=linear,
                            mg_smoother=mg_smoother, mg_smoothing=mg_smoothing,
                            mg_omega=mg_om_arg, mg_vel_solver=fwd_vel_s,
                            mg_tol=min(mg_tol, 1.0e-8),
                            mg_pressure_eta_tol=mg_pressure_eta_tol,
                            mg_threads=mg_th_arg,
                            assemble_threads=assemble_threads)
    r.converged || error("Revolve forward step $step_idx failed to converge (res=$(r.res))")
    chi_out = weak_active(pr) ? r.chi : nothing
    if mv !== nothing
        tx1, ty1, tz1 = mv.advance_stress(r.theta, r.ux, r.uz, r.pv, chi_out)
        return (theta=r.theta, ux=r.ux, uz=r.uz, pv=r.pv, chi=chi_out,
                txx=tx1, tyy=ty1, txy=tz1)
    end
    return (theta=r.theta, ux=r.ux, uz=r.uz, pv=r.pv, chi=chi_out,
            txx=nothing, tyy=nothing, txy=nothing)
end

# Shift `theta` passed into `make_eta` by `Tbar(pr_pert) - Tbar(pr_base)` so
# Maxwell/VEP `:H` sensitivity without `make_eta_for_pr` propagates exact base
# temperature shifts through `eta_vep`, elastic load, dissipation & `advance_stress` (`V4-P0-06`).
function _wrap_make_eta_dTbar(sq::SemQuad, pr_base::Params, pr_pert::Params,
                              make_eta::Function)
    g = sq.geom
    is_box = g isa CartesianBox
    dTb = Float64[
        (is_box ? (semquad_base_T(pr_pert, y) - semquad_base_T(pr_base, y)) :
                  (semquad_base_T(pr_pert, g, x, y) - semquad_base_T(pr_base, g, x, y)))
        for (x, y) in sq.coords]
    return (th, uf, pf=nothing, ch=nothing) -> begin
        th_s = th .+ dTb
        return applicable(make_eta, th_s, uf, pf, ch) ? make_eta(th_s, uf, pf, ch) :
               (applicable(make_eta, th_s, uf, pf) ? make_eta(th_s, uf, pf) : make_eta(th_s, uf))
    end
end

# Safely invoke user-supplied `step_forward` in `solve_semquad_adjoint_revolve`,
# forwarding & validating `chi` / `(txx, tyy, txy)` when weakening or Maxwell/VEP
# is active (`V4-P1-12`).
function _revolve_call_step_forward(step_forward::Function, is_weak::Bool, is_ve::Bool,
                                    N::Int, k::Int,
                                    th_nm1_k::Vector{Float64}, th_n_k::Vector{Float64},
                                    dt_k::Float64, dt_p::Float64,
                                    ux::Vector{Float64}, uz::Vector{Float64},
                                    pv::Vector{Float64},
                                    ch_nm1_k, ch_n_k, tx_n_k, ty_n_k, tz_n_k)
    if !is_weak && !is_ve
        return step_forward(k, th_nm1_k, th_n_k, dt_k, dt_p, ux, uz, pv)
    end
    req_kws = Symbol[]
    is_weak && append!(req_kws, (:chi_nm1, :chi_n))
    is_ve && append!(req_kws, (:txx_n, :tyy_n, :txy_n))
    accepts_kw = false
    for m in methods(step_forward, NTuple{8,Any})
        kds = Base.kwarg_decl(m)
        has_var = any(s -> endswith(String(s), "..."), kds)
        if has_var || all(r -> r in kds, req_kws)
            accepts_kw = true
            break
        end
    end
    accepts_kw || throw(ArgumentError(
        "solve_semquad_adjoint_revolve: custom step_forward with weak_active(pr) or " *
        "Maxwell/VEP must accept keyword arguments $(tuple(req_kws...)) and return " *
        "matching state fields ($(is_weak ? ":chi" : "")$(is_weak && is_ve ? ", " : "")" *
        "$(is_ve ? ":txx, :tyy, :txy" : ""))"))
    res_k = if is_weak && is_ve
        step_forward(k, th_nm1_k, th_n_k, dt_k, dt_p, ux, uz, pv;
                     chi_nm1=ch_nm1_k, chi_n=ch_n_k,
                     txx_n=tx_n_k, tyy_n=ty_n_k, txy_n=tz_n_k)
    elseif is_weak
        step_forward(k, th_nm1_k, th_n_k, dt_k, dt_p, ux, uz, pv;
                     chi_nm1=ch_nm1_k, chi_n=ch_n_k)
    else
        step_forward(k, th_nm1_k, th_n_k, dt_k, dt_p, ux, uz, pv;
                     txx_n=tx_n_k, tyy_n=ty_n_k, txy_n=tz_n_k)
    end
    if is_weak
        (hasproperty(res_k, :chi) && res_k.chi isa Vector{Float64} && length(res_k.chi) == N) ||
            throw(ArgumentError("solve_semquad_adjoint_revolve: custom step_forward with " *
                                "weak_active(pr) must return a NamedTuple with `chi::Vector{Float64}` of length $N"))
    end
    if is_ve
        (hasproperty(res_k, :txx) && hasproperty(res_k, :tyy) && hasproperty(res_k, :txy) &&
         res_k.txx isa Vector{Float64} && res_k.tyy isa Vector{Float64} && res_k.txy isa Vector{Float64} &&
         length(res_k.txx) == N && length(res_k.tyy) == N && length(res_k.txy) == N) ||
            throw(ArgumentError("solve_semquad_adjoint_revolve: custom step_forward with " *
                                "Maxwell/VEP must return a NamedTuple with `txx, tyy, txy::Vector{Float64}` of length $N"))
    end
    return res_k
end

# Single-step scalar parameter sensitivity contribution
#   dot(dPhi_dtheta_raw, du0/dm) - lambda' * (dR_n / dm) [+ eta_dH].
function _revolve_step_param_sens(ss::SemStokes, qt::Quadtree, pr::Params,
                                  make_eta::Function, param::Symbol,
                                  n::Int, dt_n::Float64, dt_prev::Float64,
                                  th_nm1::Vector{Float64}, th_n::Vector{Float64},
                                  st::NamedTuple, adj::NamedTuple,
                                  leaves::Set{NTuple{3,Int}};
                                  eps::Float64=1.0e-6,
                                  advection::Symbol=:galerkin,
                                  ev::Float64=0.0,
                                  ev_cmax::Float64=0.052,
                                  ev_alpha::Int=2,
                                  ev_timestep::Int=0,
                                  heating_scale::Float64=1.0,
                                  mass_form::Symbol=:anelastic,
                                  make_eta_for_pr::Union{Nothing,Function}=nothing,
                                  phases::Vector{PhaseTransition}=PhaseTransition[],
                                  latent_scheme::Symbol=:lagged,
                                  chi_nm1::Union{Nothing,Vector{Float64}}=nothing,
                                  chi_n::Union{Nothing,Vector{Float64}}=nothing,
                                  txx_n::Union{Nothing,Vector{Float64}}=nothing,
                                  tyy_n::Union{Nothing,Vector{Float64}}=nothing,
                                  txy_n::Union{Nothing,Vector{Float64}}=nothing,
                                  mu_tau::Union{Nothing,NTuple{3,Vector{Float64}}}=nothing,
                                  grain_d::Union{Nothing,Vector{Float64}}=nothing,
                                  comp_buoy::Union{Nothing,Function}=nothing,
                                  make_buoy::Union{Nothing,Function}=nothing,
                                  make_buoy_for_pr::Union{Nothing,Function}=nothing,
                                  rho_cp_fun::Union{Nothing,Function}=nothing,
                                  alpha_rho_fun::Union{Nothing,Function}=nothing,
                                  K_extra::Union{Nothing,SparseMatrixCSC{Float64,Int}}=nothing,
                                  use_mg::Bool=false,
                                  mg_threads::Int=1,
                                  assemble_threads::Int=1)
    base_val = param === :Ra ? pr.Ra : (param === :H ? pr.H : pr.Twall_bot)
    dm = eps * max(abs(base_val), 1.0)
    pr_p = param === :Ra ? _copy_params(pr; Ra=pr.Ra + dm) :
           (param === :H ? _copy_params(pr; H=pr.H + dm) :
                           _copy_params(pr; Twall_bot=pr.Twall_bot + dm))
    pr_m = param === :Ra ? _copy_params(pr; Ra=pr.Ra - dm) :
           (param === :H ? _copy_params(pr; H=pr.H - dm) :
                           _copy_params(pr; Twall_bot=pr.Twall_bot - dm))
    mk_p = make_eta_for_pr === nothing ? make_eta : make_eta_for_pr(pr_p)
    mk_m = make_eta_for_pr === nothing ? make_eta : make_eta_for_pr(pr_m)
    mb_p = make_buoy_for_pr === nothing ? make_buoy : make_buoy_for_pr(pr_p)
    mb_m = make_buoy_for_pr === nothing ? make_buoy : make_buoy_for_pr(pr_m)
    uf_raw = vcat(st.ux, st.uz)
    uf = _semquad_unproject_gauge(uf_raw, ss.su, adj.ctx.sys.gauge, adj.ctx.sys.gauge_dof)
    firststep = (n == 1)
    is_wk = hasproperty(adj.ctx, :weak) && adj.ctx.weak
    ch_cur = is_wk ? adj.ctx.chi : nothing
    is_ve = (pr.shear_modulus > 0.0 || pr.G_fun !== nothing)
    N = ss.su.N
    ve_shift_H = is_ve && param === :H && make_eta_for_pr === nothing
    mk_p_use = ve_shift_H ? _wrap_make_eta_dTbar(ss.su, pr, pr_p, mk_p) : mk_p
    mk_m_use = ve_shift_H ? _wrap_make_eta_dTbar(ss.su, pr, pr_m, mk_m) : mk_m
    tx0 = is_ve ? (txx_n === nothing ? zeros(Float64, N) : txx_n) : nothing
    ty0 = is_ve ? (tyy_n === nothing ? zeros(Float64, N) : tyy_n) : nothing
    tz0 = is_ve ? (txy_n === nothing ? zeros(Float64, N) : txy_n) : nothing
    mv_p = is_ve ? semquad_maxwell_vep_step_factories(ss, qt, pr_p, tx0, ty0, tz0, dt_n, mk_p_use; leaves=leaves) : nothing
    mv_m = is_ve ? semquad_maxwell_vep_step_factories(ss, qt, pr_m, tx0, ty0, tz0, dt_n, mk_m_use; leaves=leaves) : nothing
    mk_p_eff = mv_p === nothing ? mk_p : mv_p.make_eta_eff
    mk_m_eff = mv_m === nothing ? mk_m : mv_m.make_eta_eff
    opt_p = _StepCtxOpts(dt_n, dt_prev, firststep, advection,
                         ev, ev_cmax, ev_alpha, ev_timestep,
                         0.0, phases, latent_scheme,
                         ch_cur, chi_n, chi_nm1, 0.0, 0.052,
                         nothing, nothing, grain_d,
                         nothing, (mv_p === nothing ? nothing : mv_p.make_elastic), nothing,
                         (mv_p === nothing ? nothing : mv_p.make_dissipation), nothing,
                         comp_buoy, mb_p, rho_cp_fun, alpha_rho_fun,
                         mass_form, nothing, K_extra, nothing,
                         heating_scale, use_mg, mg_threads, assemble_threads)
    opt_m = _StepCtxOpts(dt_n, dt_prev, firststep, advection,
                         ev, ev_cmax, ev_alpha, ev_timestep,
                         0.0, phases, latent_scheme,
                         ch_cur, chi_n, chi_nm1, 0.0, 0.052,
                         nothing, nothing, grain_d,
                         nothing, (mv_m === nothing ? nothing : mv_m.make_elastic), nothing,
                         (mv_m === nothing ? nothing : mv_m.make_dissipation), nothing,
                         comp_buoy, mb_m, rho_cp_fun, alpha_rho_fun,
                         mass_form, nothing, K_extra, nothing,
                         heating_scale, use_mg, mg_threads, assemble_threads)
    cp = _semquad_step_residual_ctx_impl(
        ss, qt, pr_p, th_nm1, th_n, st.theta, uf, st.pv, Base.inferencebarrier(mk_p_eff), leaves, opt_p)
    cm = _semquad_step_residual_ctx_impl(
        ss, qt, pr_m, th_nm1, th_n, st.theta, uf, st.pv, Base.inferencebarrier(mk_m_eff), leaves, opt_m)
    val = 0.0
    th_p_eff = st.theta; th_m_eff = st.theta
    if param === :Twall_bot || (param === :H && pr.side_thermal === :fixed)
        if hasproperty(adj, :dPhi_dtheta_raw) && adj.dPhi_dtheta_raw !== nothing
            val += dot(adj.dPhi_dtheta_raw, (cp.parts.u0 .- cm.parts.u0) ./ (2.0 * dm))
        end
        th_p = cp.parts.u0 + cp.parts.Cfree * st.theta[cp.parts.free]
        th_m = cm.parts.u0 + cm.parts.Cfree * st.theta[cm.parts.free]
        th_p_eff = th_p; th_m_eff = th_m
        thn_p = n >= 2 ? (cp.parts.u0 + cp.parts.Cfree * th_n[cp.parts.free]) : th_n
        thn_m = n >= 2 ? (cm.parts.u0 + cm.parts.Cfree * th_n[cm.parts.free]) : th_n
        thnm1_p = n >= 3 ? (cp.parts.u0 + cp.parts.Cfree * th_nm1[cp.parts.free]) : th_nm1
        thnm1_m = n >= 3 ? (cm.parts.u0 + cm.parts.Cfree * th_nm1[cm.parts.free]) : th_nm1
        cp = _semquad_step_residual_ctx_impl(
            ss, qt, pr_p, thnm1_p, thn_p, th_p, uf, st.pv, Base.inferencebarrier(mk_p_eff), leaves, opt_p)
        cm = _semquad_step_residual_ctx_impl(
            ss, qt, pr_m, thnm1_m, thn_m, th_m, uf, st.pv, Base.inferencebarrier(mk_m_eff), leaves, opt_m)
    end
    rp = semquad_step_residual(cp, st.theta)
    rm = semquad_step_residual(cm, st.theta)
    val -= dot(adj.lambda, (rp .- rm) ./ (2.0 * dm))
    if is_ve && mu_tau !== nothing
        sp_t = mv_p.advance_stress(th_p_eff, st.ux, st.uz, st.pv, ch_cur)
        sm_t = mv_m.advance_stress(th_m_eff, st.ux, st.uz, st.pv, ch_cur)
        inv2 = 0.5 / dm
        val += inv2 * (dot(mu_tau[1], sp_t[1] .- sm_t[1]) +
                       dot(mu_tau[2], sp_t[2] .- sm_t[2]) +
                       dot(mu_tau[3], sp_t[3] .- sm_t[3]))
    end
    if param === :H && make_eta_for_pr === nothing && !is_ve &&
       (adj.ctx.deta_T_fun !== nothing ||
        !(pr.eta_law in (:const, :tosi, :composite)))
        u_e = hasproperty(adj.ctx, :u_energy) ? adj.ctx.u_energy : uf
        val += _semquad_adj_eta_dH(ss.su, ss.q, pr, pr_p, pr_m, dm,
                                   uf, u_e, adj.lambda_u, adj.lambda_theta,
                                   adj.ctx.deta_T_fun; theta=st.theta)
    end
    return val
end

"""
    solve_semquad_adjoint_revolve(ss, qt, pr, theta0, dts, make_eta,
                                  dPhi_step; snaps=..., step_forward=nothing,
                                  sens_params=Symbol[], tol=1.0e-10, ...)
        -> NamedTuple

Memory-optimal reverse-mode discrete adjoint solver over `Nsteps = length(dts)`
BDF2 time steps using Griewank & Walther (2000) binomial Revolve checkpointing
with at most `snaps` stored Markov snapshots (`O(log Nsteps)` memory instead of
`O(Nsteps)`).

Arguments:
- `dts`: vector of positive step sizes `[dt_1, ..., dt_Nsteps]`.
- `dPhi_step(n, state) -> (dPhi_du, dPhi_dp, dPhi_dtheta)`: partial derivatives
  of the objective at step `n` evaluated at `state = (theta, ux, uz, pv, dt)`.
- `snaps`: maximum number of checkpoint slots (default `max(2, ceil(Int, 2*log2(Nsteps + 1)))`).
- `step_forward`: optional custom stepper
  `(step_idx, th_nm1, th_n, dt_n, dt_prev, ux_g, uz_g, pv_g) -> (theta, ux, uz, pv)`;
  defaults to coupled `semquad_step_newton` (`tol = newton_tol`).
- `sens_params`: optional list of sensitivity targets (`:Ra`, `:H`,
  `:Twall_bot`, `:eta_field`) accumulated on the fly during the reverse sweep
  without storing the trajectory.
- `linear`: `:direct` (default), `:mg` (matrix-free forward Newton–MG and
  matrix-free MG transpose adjoint with zero sparse `K` assembly), or `:auto`.

Returns `(grad_theta0, final_state, sens, max_rel, schedule_stats)`.
"""
function solve_semquad_adjoint_revolve(ss::SemStokes, qt::Quadtree, pr::Params,
                                       theta0::Vector{Float64},
                                       dts::AbstractVector{<:Real},
                                       make_eta::Function,
                                       dPhi_step::Function;
                                       snaps::Union{Nothing,Int}=nothing,
                                       step_forward::Union{Nothing,Function}=nothing,
                                       sens_params::AbstractVector{Symbol}=Symbol[],
                                       t0::Float64=0.0,
                                       advection::Symbol=:galerkin,
                                       ev::Float64=0.0,
                                       ev_cmax::Float64=0.052,
                                       ev_alpha::Int=2,
                                       ev_timestep::Union{Int,AbstractVector{Int}}=0,
                                       tol::Float64=1.0e-10,
                                       krylov::Int=80, restart::Int=30,
                                       newton_tol::Float64=1.0e-11,
                                       newton_maxit::Int=15,
                                       eps::Float64=1.0e-6,
                                       linear::Symbol=:direct,
                                       mg_smoother::Symbol=:auto,
                                       mg_smoothing::Symbol=:auto,
                                       mg_omega::Union{Nothing,Float64}=nothing,
                                       mg_vel_solver::Symbol=:auto,
                                       mg_tol::Float64=1.0e-4,
                                       mg_pressure_eta_tol::Float64=SEMQUAD_PRESSURE_DEFAULT_ETA_TOL,
                                       mg_threads::Union{Nothing,Int}=nothing,
                                       assemble_threads::Int=1,
                                       mass_form::Symbol=:anelastic,
                                       make_eta_for_pr::Union{Nothing,Function}=nothing,
                                       phases::Vector{PhaseTransition}=PhaseTransition[],
                                       latent_scheme::Symbol=:lagged,
                                       chi0::Union{Nothing,Vector{Float64}}=nothing,
                                       txx0::Union{Nothing,Vector{Float64}}=nothing,
                                       tyy0::Union{Nothing,Vector{Float64}}=nothing,
                                       txy0::Union{Nothing,Vector{Float64}}=nothing,
                                       grain_d::Union{Nothing,Vector{Float64}}=nothing,
                                       comp_buoy::Union{Nothing,Function}=nothing,
                                       make_buoy::Union{Nothing,Function}=nothing,
                                       make_buoy_for_pr::Union{Nothing,Function}=nothing,
                                       rho_cp_fun::Union{Nothing,Function}=nothing,
                                       alpha_rho_fun::Union{Nothing,Function}=nothing,
                                       K_extra::Union{Nothing,SparseMatrixCSC{Float64,Int}}=nothing)
    _validate_adjoint_physics(pr; mass_form=mass_form, advection=advection,
                              ev=ev, phases=phases, latent_scheme=latent_scheme)
    linear in (:direct, :mg, :auto) ||
        throw(ArgumentError("solve_semquad_adjoint_revolve: linear must be :direct, :mg, or :auto (got :$linear)"))
    mg_smoother in (:auto, :jacobi, :sgs, :vanka) ||
        throw(ArgumentError("mg_smoother must be :auto, :jacobi, :sgs, or :vanka (got :$mg_smoother)"))
    mg_vel_solver in (:auto, :vcycle, :cg, :gmres) ||
        throw(ArgumentError("mg_vel_solver must be :auto, :vcycle, :cg, or :gmres (got :$mg_vel_solver)"))
    (isfinite(mg_tol) && mg_tol > 0.0) ||
        throw(ArgumentError("mg_tol must be finite and > 0 (got $mg_tol)"))
    (linear === :mg && mg_smoother === :sgs) &&
        throw(ArgumentError("matrix-free MG adjoint supports mg_smoother in (:auto, :jacobi, :vanka); got :sgs"))
    Nsteps = length(dts)
    Nsteps >= 1 || throw(ArgumentError("solve_semquad_adjoint_revolve: dts must be non-empty"))
    dt_vec = Float64[Float64(d) for d in dts]
    all(d -> isfinite(d) && d > 0.0, dt_vec) ||
        throw(ArgumentError("solve_semquad_adjoint_revolve: all dts must be finite and > 0"))
    for p_sym in sens_params
        p_sym in (:Ra, :H, :Twall_bot, :eta_field) ||
            throw(ArgumentError("solve_semquad_adjoint_revolve: unsupported sens_param :$p_sym"))
        if make_buoy !== nothing && make_buoy_for_pr === nothing && p_sym in (:Ra, :H)
            throw(ArgumentError("solve_semquad_adjoint_revolve does not support :$p_sym sensitivity with make_buoy !== nothing unless make_buoy_for_pr is supplied"))
        end
    end
    t_steps = Vector{Float64}(undef, Nsteps)
    t_acc = t0
    for k in 1:Nsteps
        t_acc += dt_vec[k]
        t_steps[k] = t_acc
    end
    sq = ss.su
    N = sq.N
    Np = ss.sp.N
    length(theta0) == N || throw(ArgumentError("theta0 length ($(length(theta0))) != sq.N ($N)"))
    sn_eff = snaps === nothing ? max(2, ceil(Int, 2.0 * log2(Nsteps + 1))) : snaps
    sn_eff >= 1 || throw(ArgumentError("snaps must be >= 1 (got $sn_eff)"))

    is_weak = weak_active(pr)
    chi0_use = is_weak ? (chi0 === nothing ? zeros(Float64, N) : copy(chi0)) : nothing
    is_ve = (pr.shear_modulus > 0.0 || pr.G_fun !== nothing)
    txx0_use = is_ve ? (txx0 === nothing ? zeros(Float64, N) : copy(txx0)) : nothing
    tyy0_use = is_ve ? (tyy0 === nothing ? zeros(Float64, N) : copy(tyy0)) : nothing
    txy0_use = is_ve ? (txy0 === nothing ? zeros(Float64, N) : copy(txy0)) : nothing

    sched = revolve_actions(Nsteps, sn_eff)
    leaves = Set(qt.leaves)
    slots = Vector{Union{Nothing,_RevolveState}}(nothing, max(sched.max_slots_used, 1))

    # Initial state at step 0 for warm Newton guesses
    ux0 = zeros(Float64, N); uz0 = zeros(Float64, N); pv0 = zeros(Float64, Np)
    cur = _RevolveState(0, copy(theta0), copy(theta0), copy(theta0), dt_vec[1], ux0, uz0, pv0,
                        _rev_copy(chi0_use), _rev_copy(chi0_use), _rev_copy(chi0_use),
                        _rev_copy(txx0_use), _rev_copy(tyy0_use), _rev_copy(txy0_use),
                        _rev_copy(txx0_use), _rev_copy(tyy0_use), _rev_copy(txy0_use))
    prev_th_nm1 = copy(theta0)
    prev_th_n = copy(theta0)
    prev_chi_nm1 = _rev_copy(chi0_use)
    prev_chi_n = _rev_copy(chi0_use)
    prev_txx_n = _rev_copy(txx0_use)
    prev_tyy_n = _rev_copy(tyy0_use)
    prev_txy_n = _rev_copy(txy0_use)
    final_state = nothing

    # Rolling BDF2 reverse carry (O(N) memory total!)
    next1_M_lth = zeros(Float64, N)
    next2_M_lth = zeros(Float64, N)
    prev_cc_M_lth = zeros(Float64, N)
    cb_1 = 0.0; M_1 = nothing; lth_1 = zeros(Float64, N)
    cc_2 = 0.0; M_2 = nothing; lth_2 = zeros(Float64, N)
    g_lag_1 = nothing
    g_ev_1 = zeros(Float64, N)
    g_ev_2 = zeros(Float64, N)

    next1_MW_lchi = is_weak ? zeros(Float64, N) : Float64[]
    next2_MW_lchi = is_weak ? zeros(Float64, N) : Float64[]
    prev_cc_MW_lchi = is_weak ? zeros(Float64, N) : Float64[]
    cbW_1 = 0.0; MW_1 = nothing; lchi_1 = is_weak ? zeros(Float64, N) : Float64[]
    ccW_2 = 0.0; MW_2 = nothing; lchi_2 = is_weak ? zeros(Float64, N) : Float64[]

    l_txx_carry = is_ve ? zeros(Float64, N) : Float64[]
    l_tyy_carry = is_ve ? zeros(Float64, N) : Float64[]
    l_txy_carry = is_ve ? zeros(Float64, N) : Float64[]

    max_rel = 0.0

    Mv_x_hoist, Mv_hoist = if !_has_time_dep_closures(pr)
        sq.geom isa CartesianBox ? (nothing, buoyancy_mass_matrix(sq, pr)) :
                                   _semquad_mapped_buoyancy_masses(sq, pr)
    else
        (nothing, nothing)
    end

    sens = Dict{Symbol,Any}()
    for p_sym in sens_params
        sens[p_sym] = p_sym === :eta_field ? zeros(Float64, N) : 0.0
    end

    stepper = step_forward !== nothing ? step_forward :
        ((k, th_nm1, th_n, dtn, dtp, uxg, uzg, pvg;
          chi_nm1=nothing, chi_n=nothing, txx_n=nothing, tyy_n=nothing, txy_n=nothing) -> begin
            pr_k, hs_k = _adjoint_step_params(pr, t_steps[k])
            mk_k = make_eta_for_pr === nothing ? make_eta : make_eta_for_pr(pr_k)
            mb_k = make_buoy_for_pr === nothing ? make_buoy : make_buoy_for_pr(pr_k)
            ev_ts_k = ev_timestep isa Int ? ev_timestep : Int(ev_timestep[k])
            _revolve_default_forward_step(
                ss, qt, pr_k, mk_k, k, th_nm1, th_n, dtn, dtp, uxg, uzg, pvg;
                t_step=t_steps[k], heating_scale=hs_k, advection=advection,
                ev=ev, ev_cmax=ev_cmax, ev_alpha=ev_alpha, ev_timestep=ev_ts_k,
                newton_tol=newton_tol, newton_maxit=newton_maxit,
                mass_form=mass_form,
                phases=phases, latent_scheme=latent_scheme,
                chi_nm1=chi_nm1, chi_n=chi_n,
                txx_n=txx_n, tyy_n=tyy_n, txy_n=txy_n, grain_d=grain_d,
                comp_buoy=comp_buoy, make_buoy=mb_k,
                rho_cp_fun=rho_cp_fun, alpha_rho_fun=alpha_rho_fun, K_extra=K_extra,
                linear=linear, mg_smoother=mg_smoother, mg_smoothing=mg_smoothing,
                mg_omega=mg_omega, mg_vel_solver=mg_vel_solver, mg_tol=mg_tol,
                mg_pressure_eta_tol=mg_pressure_eta_tol, mg_threads=mg_threads,
                assemble_threads=assemble_threads)
        end)

    for act in sched.actions
        if act.op === :store
            slots[act.slot] = _RevolveState(
                cur.step, copy(cur.theta), copy(cur.theta_prev), copy(cur.theta_prev2),
                cur.dt_prev, copy(cur.ux), copy(cur.uz), copy(cur.pv),
                _rev_copy(cur.chi), _rev_copy(cur.chi_prev), _rev_copy(cur.chi_prev2),
                _rev_copy(cur.txx), _rev_copy(cur.tyy), _rev_copy(cur.txy),
                _rev_copy(cur.txx_prev), _rev_copy(cur.tyy_prev), _rev_copy(cur.txy_prev))
        elseif act.op === :restore
            rs = slots[act.slot]::_RevolveState
            cur = _RevolveState(
                rs.step, copy(rs.theta), copy(rs.theta_prev), copy(rs.theta_prev2),
                rs.dt_prev, copy(rs.ux), copy(rs.uz), copy(rs.pv),
                _rev_copy(rs.chi), _rev_copy(rs.chi_prev), _rev_copy(rs.chi_prev2),
                _rev_copy(rs.txx), _rev_copy(rs.tyy), _rev_copy(rs.txy),
                _rev_copy(rs.txx_prev), _rev_copy(rs.tyy_prev), _rev_copy(rs.txy_prev))
            prev_th_n = cur.theta_prev
            prev_th_nm1 = cur.theta_prev2
            prev_chi_n = cur.chi_prev
            prev_chi_nm1 = cur.chi_prev2
            prev_txx_n = cur.txx_prev
            prev_tyy_n = cur.tyy_prev
            prev_txy_n = cur.txy_prev
        elseif act.op === :advance
            for k in (act.from_step + 1):act.to_step
                dt_k = dt_vec[k]
                dt_p = k == 1 ? dt_k : dt_vec[k - 1]
                th_nm1_k = k <= 2 ? theta0 : cur.theta_prev
                th_n_k = cur.theta
                ch_nm1_k = is_weak ? (k <= 2 ? chi0_use : cur.chi_prev) : nothing
                ch_n_k = is_weak ? cur.chi : nothing
                tx_n_k = is_ve ? cur.txx : nothing
                ty_n_k = is_ve ? cur.tyy : nothing
                tz_n_k = is_ve ? cur.txy : nothing
                res_k = step_forward !== nothing ?
                        _revolve_call_step_forward(step_forward, is_weak, is_ve, N,
                                                   k, th_nm1_k, th_n_k, dt_k, dt_p,
                                                   cur.ux, cur.uz, cur.pv,
                                                   ch_nm1_k, ch_n_k, tx_n_k, ty_n_k, tz_n_k) :
                        stepper(k, th_nm1_k, th_n_k, dt_k, dt_p, cur.ux, cur.uz, cur.pv;
                                chi_nm1=ch_nm1_k, chi_n=ch_n_k,
                                txx_n=tx_n_k, tyy_n=ty_n_k, txy_n=tz_n_k)
                prev_th_nm1 = th_nm1_k
                prev_th_n = th_n_k
                prev_chi_nm1 = ch_nm1_k
                prev_chi_n = ch_n_k
                prev_txx_n = tx_n_k
                prev_tyy_n = ty_n_k
                prev_txy_n = tz_n_k
                ch_new = hasproperty(res_k, :chi) ? _rev_copy(res_k.chi) : nothing
                tx_new = hasproperty(res_k, :txx) ? _rev_copy(res_k.txx) : nothing
                ty_new = hasproperty(res_k, :tyy) ? _rev_copy(res_k.tyy) : nothing
                tz_new = hasproperty(res_k, :txy) ? _rev_copy(res_k.txy) : nothing
                cur = _RevolveState(k, copy(res_k.theta), copy(th_n_k), copy(th_nm1_k),
                                    dt_k, copy(res_k.ux), copy(res_k.uz), copy(res_k.pv),
                                    ch_new, _rev_copy(ch_n_k), _rev_copy(ch_nm1_k),
                                    tx_new, ty_new, tz_new,
                                    _rev_copy(tx_n_k), _rev_copy(ty_n_k), _rev_copy(tz_n_k))
                if k == Nsteps && final_state === nothing
                    final_state = if is_weak || is_ve
                        (theta=copy(cur.theta), ux=copy(cur.ux),
                         uz=copy(cur.uz), pv=copy(cur.pv), dt=dt_k,
                         chi=_rev_copy(cur.chi),
                         txx=_rev_copy(cur.txx), tyy=_rev_copy(cur.tyy), txy=_rev_copy(cur.txy))
                    else
                        (theta=copy(cur.theta), ux=copy(cur.ux),
                         uz=copy(cur.uz), pv=copy(cur.pv), dt=dt_k)
                    end
                end
            end
        elseif act.op === :reverse
            n = act.to_step
            dt_n = dt_vec[n]
            dt_p = n == 1 ? dt_n : dt_vec[n - 1]
            ev_ts_n = ev_timestep isa Int ? ev_timestep : Int(ev_timestep[n])
            st_n = if is_weak || is_ve
                (theta=cur.theta, ux=cur.ux, uz=cur.uz, pv=cur.pv, dt=dt_n,
                 chi=cur.chi, txx=cur.txx, tyy=cur.tyy, txy=cur.txy)
            else
                (theta=cur.theta, ux=cur.ux, uz=cur.uz, pv=cur.pv, dt=dt_n)
            end
            pr_n, hs_n = _adjoint_step_params(pr, t_steps[n])
            mk_n = make_eta_for_pr === nothing ? make_eta : make_eta_for_pr(pr_n)
            mb_n = make_buoy_for_pr === nothing ? make_buoy : make_buoy_for_pr(pr_n)
            use_mg_n, mg_nt_n = _adjoint_resolve_linear(
                linear, ss, cur.theta, vcat(cur.ux, cur.uz), cur.pv, mk_n,
                mg_smoother, mg_vel_solver, mg_tol, mg_threads)
            opt_r = _StepCtxOpts(dt_n, dt_p, (n == 1), advection,
                                 ev, ev_cmax, ev_alpha, ev_ts_n,
                                 0.0, phases, latent_scheme,
                                 cur.chi, prev_chi_n, prev_chi_nm1, 0.0, 0.052,
                                 nothing, nothing, grain_d,
                                 nothing, nothing, nothing, nothing, nothing,
                                 comp_buoy, mb_n, rho_cp_fun, alpha_rho_fun,
                                 mass_form, nothing, K_extra, nothing,
                                 hs_n, use_mg_n, mg_nt_n, assemble_threads)
            ctx, ufull = _semquad_adjoint_step_ctx_impl(
                ss, qt, pr_n, prev_th_nm1, prev_th_n, cur.theta, cur.ux, cur.uz, cur.pv,
                Base.inferencebarrier(mk_n), leaves, opt_r,
                prev_txx_n, prev_tyy_n, prev_txy_n)
            dphi_res = dPhi_step(n, st_n)
            dPhi_du = copy(dphi_res[1]); dPhi_dp = copy(dphi_res[2]); dPhi_dth = dphi_res[3]
            dPhi_dchi_raw = nothing
            dPhi_dtau_raw = nothing
            if length(dphi_res) >= 5
                dPhi_dchi_raw = dphi_res[4]
                dPhi_dtau_raw = dphi_res[5]
            elseif length(dphi_res) == 4
                if is_weak && !is_ve
                    dPhi_dchi_raw = dphi_res[4]
                elseif is_ve && !is_weak
                    dPhi_dtau_raw = dphi_res[4]
                elseif dphi_res[4] isa Tuple
                    dPhi_dtau_raw = dphi_res[4]
                else
                    dPhi_dchi_raw = dphi_res[4]
                end
            end
            dth_rhs = copy(dPhi_dth)
            dchi_rhs = is_weak ?
                       (dPhi_dchi_raw === nothing ? zeros(Float64, N) : copy(dPhi_dchi_raw)) : nothing
            if n <= Nsteps - 1
                dth_rhs .+= next1_M_lth
                is_weak && ((dchi_rhs::Vector{Float64}) .+= next1_MW_lchi)
            end
            if n <= Nsteps - 2
                dth_rhs .-= next2_M_lth
                is_weak && ((dchi_rhs::Vector{Float64}) .-= next2_MW_lchi)
            end

            sv_n = nothing
            mu_tau_n = nothing
            if is_ve
                mv = ctx.maxwell_vep
                mu_xx = copy(l_txx_carry); mu_yy = copy(l_tyy_carry); mu_xy = copy(l_txy_carry)
                if dPhi_dtau_raw !== nothing
                    mu_xx .+= dPhi_dtau_raw[1]; mu_yy .+= dPhi_dtau_raw[2]; mu_xy .+= dPhi_dtau_raw[3]
                end
                mu_tau_n = (mu_xx, mu_yy, mu_xy)
                sv_n = mv.stress_vjp(cur.theta, ctx.u_energy, cur.pv, cur.chi, mu_xx, mu_yy, mu_xy)
                dPhi_du .+= sv_n.gu
                dPhi_dp .+= sv_n.gp
                dth_rhs .+= sv_n.gth
                is_weak && ((dchi_rhs::Vector{Float64}) .+= sv_n.gchi)
            end

            adj = _solve_adjoint_from_ctx(ctx, ss, qt, pr_n, cur.theta, ufull,
                                          dPhi_du, dPhi_dp, dth_rhs;
                                          dPhi_dtheta_raw=dPhi_dth,
                                          dPhi_dchi=dchi_rhs,
                                          tol=tol, krylov=krylov, restart=restart,
                                          rho_cp_fun=rho_cp_fun,
                                          alpha_rho_fun=alpha_rho_fun,
                                          mg_smoother=mg_smoother,
                                          Mv_pre=Mv_hoist, Mv_x_pre=Mv_x_hoist,
                                          mg_smoothing=mg_smoothing,
                                          mg_omega=mg_omega,
                                          mg_vel_solver=mg_vel_solver,
                                          mg_tol=mg_tol,
                                          mg_pressure_eta_tol=mg_pressure_eta_tol,
                                          mg_threads=mg_nt_n)
            max_rel = max(max_rel, adj.rel)

            # Accumulate on-the-fly parameter sensitivities
            for p_sym in sens_params
                if p_sym === :eta_field
                    if is_ve
                        sens[:eta_field] .+= ctx.maxwell_vep.eta_field_vjp(
                            cur.theta, ufull, ctx.u_energy, cur.pv, cur.chi,
                            adj.lambda_u, adj.lambda_theta, mu_tau_n;
                            gauge=ctx.sys.gauge)
                    else
                        sens[:eta_field] .+= _semquad_adj_eta_kernel(
                            sq, ss.q, pr_n, ufull, adj.lambda_u;
                            w_th=adj.lambda_theta, u_energy=ctx.u_energy)
                    end
                else
                    sens[p_sym] += _revolve_step_param_sens(
                        ss, qt, pr_n, mk_n, p_sym, n, dt_n, dt_p,
                        prev_th_nm1, prev_th_n, st_n, adj, leaves;
                        eps=eps, advection=advection,
                        ev=ev, ev_cmax=ev_cmax, ev_alpha=ev_alpha, ev_timestep=ev_ts_n,
                        heating_scale=hs_n,
                        mass_form=mass_form,
                        make_eta_for_pr=make_eta_for_pr,
                        phases=phases, latent_scheme=latent_scheme,
                        chi_nm1=prev_chi_nm1, chi_n=prev_chi_n,
                        txx_n=prev_txx_n, tyy_n=prev_tyy_n, txy_n=prev_txy_n,
                        mu_tau=mu_tau_n, grain_d=grain_d,
                        comp_buoy=comp_buoy,
                        make_buoy=mb_n, make_buoy_for_pr=make_buoy_for_pr,
                        rho_cp_fun=rho_cp_fun,
                        alpha_rho_fun=alpha_rho_fun, K_extra=K_extra,
                        use_mg=use_mg_n, mg_threads=mg_nt_n,
                        assemble_threads=assemble_threads)
                end
            end

            if is_ve
                mv = ctx.maxwell_vep
                rt = mv.res_tau_vjp(cur.theta, ufull, ctx.u_energy, cur.pv, cur.chi,
                                    adj.lambda_u, adj.lambda_theta; gauge=ctx.sys.gauge)
                l_txx_carry = rt[1] .+ sv_n.g_txx_n
                l_tyy_carry = rt[2] .+ sv_n.g_tyy_n
                l_txy_carry = rt[3] .+ sv_n.g_txy_n
            end

            g_lag_n = _semquad_adj_energy_thn_T(
                sq, pr_n, cur.theta, prev_th_n, prev_th_nm1, ctx.u_energy, adj.lambda_theta,
                ctx.parts.ca, ctx.parts.cb, ctx.parts.cc;
                advection=advection,
                phases=phases, latent_implicit=ctx.latent_implicit,
                rho_cp_fun=rho_cp_fun, alpha_rho_fun=alpha_rho_fun,
                heating_scale=hs_n)

            gthn_ev_n = nothing
            gthnm1_ev_n = nothing
            if ev > 0.0
                _, gthn_ev_n, gthnm1_ev_n = _semquad_adj_ev_T(
                    sq, pr_n, cur.theta, prev_th_n, prev_th_nm1, ctx.u_energy, adj.lambda_theta,
                    dt_n, dt_p;
                    ev=ev, ev_cmax=ev_cmax, ev_alpha=ev_alpha, ev_timestep=ev_ts_n)
            end

            if n == 2
                cc_2 = ctx.parts.cc; M_2 = ctx.parts.M; lth_2 = adj.lambda_theta
                gthnm1_ev_n !== nothing && (g_ev_2 .= gthnm1_ev_n)
                if is_weak
                    ccW_2 = ctx.partsW.cc; MW_2 = ctx.partsW.M; lchi_2 = adj.lambda_chi
                end
            elseif n == 1
                cb_1 = ctx.parts.cb; M_1 = ctx.parts.M; lth_1 = adj.lambda_theta
                g_lag_1 = g_lag_n
                if gthn_ev_n !== nothing
                    @. g_ev_1 = gthn_ev_n + gthnm1_ev_n
                end
                if is_weak
                    cbW_1 = ctx.partsW.cb; MW_1 = ctx.partsW.M; lchi_1 = adj.lambda_chi
                end
            end
            if n >= 2
                next2_M_lth = n <= Nsteps - 1 ? copy(prev_cc_M_lth) : zeros(Float64, N)
                prev_cc_M_lth = ctx.parts.cc * (transpose(ctx.parts.M) * adj.lambda_theta)
                gthnm1_ev_n === nothing || (prev_cc_M_lth .+= gthnm1_ev_n)
                next1_M_lth = ctx.parts.cb * (transpose(ctx.parts.M) * adj.lambda_theta)
                g_lag_n === nothing || (next1_M_lth .+= g_lag_n)
                gthn_ev_n === nothing || (next1_M_lth .-= gthn_ev_n)
                if is_weak
                    next2_MW_lchi = n <= Nsteps - 1 ? copy(prev_cc_MW_lchi) : zeros(Float64, N)
                    prev_cc_MW_lchi = ctx.partsW.cc * (transpose(ctx.partsW.M) * adj.lambda_chi)
                    next1_MW_lchi = ctx.partsW.cb * (transpose(ctx.partsW.M) * adj.lambda_chi)
                end
            end
        end
    end

    grad_theta0 = cb_1 * (transpose(M_1) * lth_1)
    if g_lag_1 !== nothing
        grad_theta0 .+= g_lag_1
    end
    if ev > 0.0
        grad_theta0 .-= g_ev_1
        grad_theta0 .-= g_ev_2
    end
    if M_2 !== nothing && cc_2 != 0.0
        grad_theta0 .-= cc_2 * (transpose(M_2) * lth_2)
    end
    grad_chi0 = if is_weak
        gc = cbW_1 * (transpose(MW_1) * lchi_1)
        if MW_2 !== nothing && ccW_2 != 0.0
            gc .-= ccW_2 * (transpose(MW_2) * lchi_2)
        end
        gc
    else
        nothing
    end
    grad_tau0 = is_ve ? (txx=l_txx_carry, tyy=l_tyy_carry, txy=l_txy_carry) : nothing
    stats = (forward_steps=sched.forward_steps,
             recomputations=sched.recomputations,
             max_slots_used=sched.max_slots_used,
             snaps_requested=sn_eff)
    return (grad_theta0=grad_theta0, grad_chi0=grad_chi0, grad_tau0=grad_tau0,
            final_state=final_state, sens=sens, max_rel=max_rel, schedule_stats=stats)
end
