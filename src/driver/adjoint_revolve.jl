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
end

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
                                       newton_tol::Float64=1.0e-11,
                                       newton_maxit::Int=15,
                                       mass_form::Symbol=:anelastic,
                                       phases::Vector{PhaseTransition}=PhaseTransition[],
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
    r = semquad_step_newton(ss, qt, pr, th_nm1, th_n, ux_g, uz_g, pv_g, make_eta;
                            dt=dt_n, dt_prev=dt_prev, firststep=(step_idx == 1),
                            t=t_step, heating_scale=heating_scale,
                            advection=advection,
                            tol=newton_tol, maxit=newton_maxit,
                            mass_form=mass_form,
                            phases=phases, latent_scheme=:lagged,
                            comp_buoy=comp_buoy, make_buoy=make_buoy,
                            rho_cp_fun=rho_cp_fun, alpha_rho_fun=alpha_rho_fun,
                            K_extra=K_extra, linear=linear,
                            mg_smoother=mg_smoother, mg_smoothing=mg_smoothing,
                            mg_omega=mg_omega, mg_vel_solver=fwd_vel_s,
                            mg_tol=min(mg_tol, 1.0e-8),
                            mg_pressure_eta_tol=mg_pressure_eta_tol,
                            mg_threads=mg_threads,
                            assemble_threads=assemble_threads)
    r.converged || error("Revolve forward step $step_idx failed to converge (res=$(r.res))")
    return (theta=r.theta, ux=r.ux, uz=r.uz, pv=r.pv)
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
                                  heating_scale::Float64=1.0,
                                  mass_form::Symbol=:anelastic,
                                  make_eta_for_pr::Union{Nothing,Function}=nothing,
                                  phases::Vector{PhaseTransition}=PhaseTransition[],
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
    cp = _semquad_step_residual_ctx(
        ss, qt, pr_p, th_nm1, th_n, st.theta, uf, st.pv, mk_p, leaves;
        dt=dt_n, dt_prev=dt_prev, firststep=firststep,
        advection=advection,
        mass_form=mass_form, phases=phases, latent_scheme=:lagged,
        comp_buoy=comp_buoy, make_buoy=mb_p,
        rho_cp_fun=rho_cp_fun, alpha_rho_fun=alpha_rho_fun,
        K_extra=K_extra, heating_scale=heating_scale,
        use_mg=use_mg, mg_threads=mg_threads, assemble_threads=assemble_threads)
    cm = _semquad_step_residual_ctx(
        ss, qt, pr_m, th_nm1, th_n, st.theta, uf, st.pv, mk_m, leaves;
        dt=dt_n, dt_prev=dt_prev, firststep=firststep,
        advection=advection,
        mass_form=mass_form, phases=phases, latent_scheme=:lagged,
        comp_buoy=comp_buoy, make_buoy=mb_m,
        rho_cp_fun=rho_cp_fun, alpha_rho_fun=alpha_rho_fun,
        K_extra=K_extra, heating_scale=heating_scale,
        use_mg=use_mg, mg_threads=mg_threads, assemble_threads=assemble_threads)
    val = 0.0
    if param === :Twall_bot || (param === :H && pr.side_thermal === :fixed)
        if hasproperty(adj, :dPhi_dtheta_raw) && adj.dPhi_dtheta_raw !== nothing
            val += dot(adj.dPhi_dtheta_raw, (cp.parts.u0 .- cm.parts.u0) ./ (2.0 * dm))
        end
        th_p = cp.parts.u0 + cp.parts.Cfree * st.theta[cp.parts.free]
        th_m = cm.parts.u0 + cm.parts.Cfree * st.theta[cm.parts.free]
        thn_p = n >= 2 ? (cp.parts.u0 + cp.parts.Cfree * th_n[cp.parts.free]) : th_n
        thn_m = n >= 2 ? (cm.parts.u0 + cm.parts.Cfree * th_n[cm.parts.free]) : th_n
        thnm1_p = n >= 3 ? (cp.parts.u0 + cp.parts.Cfree * th_nm1[cp.parts.free]) : th_nm1
        thnm1_m = n >= 3 ? (cm.parts.u0 + cm.parts.Cfree * th_nm1[cm.parts.free]) : th_nm1
        cp = _semquad_step_residual_ctx(
            ss, qt, pr_p, thnm1_p, thn_p, th_p, uf, st.pv, mk_p, leaves;
            dt=dt_n, dt_prev=dt_prev, firststep=firststep,
            advection=advection,
            mass_form=mass_form, phases=phases, latent_scheme=:lagged,
            comp_buoy=comp_buoy, make_buoy=mb_p,
            rho_cp_fun=rho_cp_fun, alpha_rho_fun=alpha_rho_fun,
            K_extra=K_extra, heating_scale=heating_scale,
            use_mg=use_mg, mg_threads=mg_threads, assemble_threads=assemble_threads)
        cm = _semquad_step_residual_ctx(
            ss, qt, pr_m, thnm1_m, thn_m, th_m, uf, st.pv, mk_m, leaves;
            dt=dt_n, dt_prev=dt_prev, firststep=firststep,
            advection=advection,
            mass_form=mass_form, phases=phases, latent_scheme=:lagged,
            comp_buoy=comp_buoy, make_buoy=mb_m,
            rho_cp_fun=rho_cp_fun, alpha_rho_fun=alpha_rho_fun,
            K_extra=K_extra, heating_scale=heating_scale,
            use_mg=use_mg, mg_threads=mg_threads, assemble_threads=assemble_threads)
    end
    rp = semquad_step_residual(cp, st.theta)
    rm = semquad_step_residual(cm, st.theta)
    val -= dot(adj.lambda, (rp .- rm) ./ (2.0 * dm))
    if param === :H && make_eta_for_pr === nothing &&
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
                                       comp_buoy::Union{Nothing,Function}=nothing,
                                       make_buoy::Union{Nothing,Function}=nothing,
                                       make_buoy_for_pr::Union{Nothing,Function}=nothing,
                                       rho_cp_fun::Union{Nothing,Function}=nothing,
                                       alpha_rho_fun::Union{Nothing,Function}=nothing,
                                       K_extra::Union{Nothing,SparseMatrixCSC{Float64,Int}}=nothing)
    _validate_adjoint_physics(pr; mass_form=mass_form, advection=advection, phases=phases)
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

    sched = revolve_actions(Nsteps, sn_eff)
    leaves = Set(qt.leaves)
    slots = Vector{Union{Nothing,_RevolveState}}(nothing, max(sched.max_slots_used, 1))

    # Initial Stokes state at step 0 for warm Newton guesses
    ux0 = zeros(Float64, N); uz0 = zeros(Float64, N); pv0 = zeros(Float64, Np)
    cur = _RevolveState(0, copy(theta0), copy(theta0), copy(theta0), dt_vec[1], ux0, uz0, pv0)
    prev_th_nm1 = copy(theta0)
    prev_th_n = copy(theta0)
    final_state = nothing

    # Rolling BDF2 reverse carry (O(N) memory total!)
    next1_M_lth = zeros(Float64, N)
    next2_M_lth = zeros(Float64, N)
    prev_cc_M_lth = zeros(Float64, N) # cc_{n+1} * M_{n+1}' * lth_{n+1} carried one step back
    cb_1 = 0.0; M_1 = nothing; lth_1 = zeros(Float64, N)
    cc_2 = 0.0; M_2 = nothing; lth_2 = zeros(Float64, N)
    g_lag_1 = nothing
    max_rel = 0.0

    sens = Dict{Symbol,Any}()
    for p_sym in sens_params
        sens[p_sym] = p_sym === :eta_field ? zeros(Float64, N) : 0.0
    end

    stepper = step_forward !== nothing ? step_forward :
        ((k, th_nm1, th_n, dtn, dtp, uxg, uzg, pvg) -> begin
            pr_k, hs_k = _adjoint_step_params(pr, t_steps[k])
            mk_k = make_eta_for_pr === nothing ? make_eta : make_eta_for_pr(pr_k)
            mb_k = make_buoy_for_pr === nothing ? make_buoy : make_buoy_for_pr(pr_k)
            _revolve_default_forward_step(
                ss, qt, pr_k, mk_k, k, th_nm1, th_n, dtn, dtp, uxg, uzg, pvg;
                t_step=t_steps[k], heating_scale=hs_k, advection=advection,
                newton_tol=newton_tol, newton_maxit=newton_maxit,
                mass_form=mass_form,
                phases=phases, comp_buoy=comp_buoy, make_buoy=mb_k,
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
                cur.dt_prev, copy(cur.ux), copy(cur.uz), copy(cur.pv))
        elseif act.op === :restore
            rs = slots[act.slot]::_RevolveState
            cur = _RevolveState(
                rs.step, copy(rs.theta), copy(rs.theta_prev), copy(rs.theta_prev2),
                rs.dt_prev, copy(rs.ux), copy(rs.uz), copy(rs.pv))
            prev_th_n = cur.theta_prev
            prev_th_nm1 = cur.theta_prev2
        elseif act.op === :advance
            for k in (act.from_step + 1):act.to_step
                dt_k = dt_vec[k]
                dt_p = k == 1 ? dt_k : dt_vec[k - 1]
                th_nm1_k = k <= 2 ? theta0 : cur.theta_prev
                th_n_k = cur.theta
                res_k = stepper(k, th_nm1_k, th_n_k, dt_k, dt_p, cur.ux, cur.uz, cur.pv)
                prev_th_nm1 = th_nm1_k
                prev_th_n = th_n_k
                cur = _RevolveState(k, copy(res_k.theta), copy(th_n_k), copy(th_nm1_k),
                                    dt_k, copy(res_k.ux), copy(res_k.uz), copy(res_k.pv))
                if k == Nsteps && final_state === nothing
                    final_state = (theta=copy(cur.theta), ux=copy(cur.ux),
                                   uz=copy(cur.uz), pv=copy(cur.pv), dt=dt_k)
                end
            end
        elseif act.op === :reverse
            n = act.to_step
            dt_n = dt_vec[n]
            dt_p = n == 1 ? dt_n : dt_vec[n - 1]
            st_n = (theta=cur.theta, ux=cur.ux, uz=cur.uz, pv=cur.pv, dt=dt_n)
            pr_n, hs_n = _adjoint_step_params(pr, t_steps[n])
            mk_n = make_eta_for_pr === nothing ? make_eta : make_eta_for_pr(pr_n)
            mb_n = make_buoy_for_pr === nothing ? make_buoy : make_buoy_for_pr(pr_n)
            use_mg_n, mg_nt_n = _adjoint_resolve_linear(
                linear, ss, cur.theta, vcat(cur.ux, cur.uz), cur.pv, mk_n,
                mg_smoother, mg_vel_solver, mg_tol, mg_threads)
            ctx, ufull = _semquad_adjoint_step_ctx(
                ss, qt, pr_n, prev_th_nm1, prev_th_n, cur.theta, cur.ux, cur.uz, cur.pv,
                mk_n, leaves;
                dt=dt_n, dt_prev=dt_p, firststep=(n == 1),
                advection=advection,
                mass_form=mass_form, phases=phases,
                comp_buoy=comp_buoy, make_buoy=mb_n,
                rho_cp_fun=rho_cp_fun, alpha_rho_fun=alpha_rho_fun,
                K_extra=K_extra, heating_scale=hs_n,
                use_mg=use_mg_n, mg_threads=mg_nt_n,
                assemble_threads=assemble_threads)
            dPhi_du, dPhi_dp, dPhi_dth = dPhi_step(n, st_n)
            dth_rhs = copy(dPhi_dth)
            n <= Nsteps - 1 && (dth_rhs .+= next1_M_lth)
            n <= Nsteps - 2 && (dth_rhs .-= next2_M_lth)
            adj = _solve_adjoint_from_ctx(ctx, ss, qt, pr_n, cur.theta, ufull,
                                          dPhi_du, dPhi_dp, dth_rhs;
                                          dPhi_dtheta_raw=dPhi_dth,
                                          tol=tol, krylov=krylov, restart=restart,
                                          rho_cp_fun=rho_cp_fun,
                                          alpha_rho_fun=alpha_rho_fun,
                                          mg_smoother=mg_smoother,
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
                    sens[:eta_field] .+= _semquad_adj_eta_kernel(
                        sq, ss.q, pr_n, ufull, adj.lambda_u;
                        w_th=adj.lambda_theta, u_energy=ctx.u_energy)
                else
                    sens[p_sym] += _revolve_step_param_sens(
                        ss, qt, pr_n, mk_n, p_sym, n, dt_n, dt_p,
                        prev_th_nm1, prev_th_n, st_n, adj, leaves;
                        eps=eps, advection=advection, heating_scale=hs_n,
                        mass_form=mass_form,
                        make_eta_for_pr=make_eta_for_pr,
                        phases=phases, comp_buoy=comp_buoy,
                        make_buoy=mb_n, make_buoy_for_pr=make_buoy_for_pr,
                        rho_cp_fun=rho_cp_fun,
                        alpha_rho_fun=alpha_rho_fun, K_extra=K_extra,
                        use_mg=use_mg_n, mg_threads=mg_nt_n,
                        assemble_threads=assemble_threads)
                end
            end

            g_lag_n = _semquad_adj_energy_thn_T(
                sq, pr_n, cur.theta, prev_th_n, prev_th_nm1, ctx.u_energy, adj.lambda_theta,
                ctx.parts.ca, ctx.parts.cb, ctx.parts.cc;
                advection=advection,
                phases=phases, rho_cp_fun=rho_cp_fun, alpha_rho_fun=alpha_rho_fun,
                heating_scale=hs_n)

            if n == 2
                cc_2 = ctx.parts.cc; M_2 = ctx.parts.M; lth_2 = adj.lambda_theta
            elseif n == 1
                cb_1 = ctx.parts.cb; M_1 = ctx.parts.M; lth_1 = adj.lambda_theta
                g_lag_1 = g_lag_n
            end
            if n >= 2
                next2_M_lth = n <= Nsteps - 1 ? copy(prev_cc_M_lth) : zeros(Float64, N)
                prev_cc_M_lth = ctx.parts.cc * (transpose(ctx.parts.M) * adj.lambda_theta)
                next1_M_lth = ctx.parts.cb * (transpose(ctx.parts.M) * adj.lambda_theta)
                g_lag_n === nothing || (next1_M_lth .+= g_lag_n)
            end
        end
    end

    grad_theta0 = cb_1 * (transpose(M_1) * lth_1)
    if g_lag_1 !== nothing
        grad_theta0 .+= g_lag_1
    end
    if M_2 !== nothing && cc_2 != 0.0
        grad_theta0 .-= cc_2 * (transpose(M_2) * lth_2)
    end
    stats = (forward_steps=sched.forward_steps,
             recomputations=sched.recomputations,
             max_slots_used=sched.max_slots_used,
             snaps_requested=sn_eff)
    return (grad_theta0=grad_theta0, final_state=final_state,
            sens=sens, max_rel=max_rel, schedule_stats=stats)
end
