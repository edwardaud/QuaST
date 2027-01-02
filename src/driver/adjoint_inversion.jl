# Stage X5: Zero-dependency two-loop L-BFGS optimizer with strong Wolfe line
# search (Nocedal & Wright 2006, Algorithms 3.5, 3.6, 7.4) and PDE-constrained
# discrete-adjoint inversion drivers with Tikhonov (L^2) and Sobolev (H^1)
# regularization.

# Strong Wolfe zoom phase (Nocedal & Wright Alg. 3.6) with safeguarded quadratic
# interpolation and strict `a_lo > 0` Armijo acceptance (`V6-P1-17`).
function _wolfe_zoom(f_and_g::Function, x::Vector{Float64}, d::Vector{Float64},
                     f0::Float64, dg0::Float64,
                     a_lo::Float64, f_lo::Float64, dg_lo::Float64,
                     a_hi::Float64, f_hi::Float64,
                     c1::Float64, c2::Float64, max_zoom::Int)
    xt = similar(x)
    for _ in 1:max_zoom
        # Safeguarded quadratic interpolation when f_hi is finite; bisection otherwise.
        aj = 0.5 * (a_lo + a_hi)
        if isfinite(f_hi) && isfinite(f_lo) && isfinite(dg_lo)
            da = a_hi - a_lo
            denom = 2.0 * (f_hi - f_lo - dg_lo * da)
            if isfinite(denom) && denom != 0.0
                a_q = a_lo - (dg_lo * da * da) / denom
                lo_s = min(a_lo, a_hi) + 0.05 * abs(da)
                hi_s = max(a_lo, a_hi) - 0.05 * abs(da)
                if isfinite(a_q) && lo_s < a_q < hi_s
                    aj = a_q
                end
            end
        end
        @. xt = x + aj * d
        fj, gj = f_and_g(xt)
        valid_j = isfinite(fj) && all(isfinite, gj)
        dgj = valid_j ? dot(gj, d) : NaN
        if !valid_j || fj > f0 + c1 * aj * dg0 || fj >= f_lo
            a_hi = aj
            f_hi = fj
        else
            if abs(dgj) <= -c2 * dg0
                return (alpha=aj, x=copy(xt), f=fj, g=gj, ok=true, a_hi=a_hi)
            end
            if dgj * (a_hi - a_lo) >= 0.0
                a_hi = a_lo
                f_hi = f_lo
            end
            a_lo = aj
            f_lo = fj
            dg_lo = dgj
        end
        abs(a_hi - a_lo) <= 1.0e-14 * max(1.0, abs(a_lo)) && break
    end
    if a_lo > 0.0
        @. xt = x + a_lo * d
        fl, gl = f_and_g(xt)
        ok_l = isfinite(fl) && all(isfinite, gl) && fl <= f0 + c1 * a_lo * dg0
        return (alpha=a_lo, x=copy(xt), f=fl, g=gl, ok=ok_l, a_hi=a_hi)
    end
    return (alpha=0.0, x=copy(x), f=f0, g=zeros(Float64, length(x)), ok=false, a_hi=a_hi)
end

# Strong Wolfe line search (Nocedal & Wright Alg. 3.5) with Armijo fallback.
function _strong_wolfe_ls(f_and_g::Function, x::Vector{Float64},
                          f0::Float64, g0::Vector{Float64}, d::Vector{Float64};
                          c1::Float64=1.0e-4, c2::Float64=0.9,
                          alpha0::Float64=1.0, alpha_max::Float64=20.0,
                          max_evals::Int=12)
    dg0 = dot(g0, d)
    dg0 < 0.0 || return (alpha=0.0, x=copy(x), f=f0, g=copy(g0), ok=false, evals=0)
    a_prev = 0.0
    f_prev = f0
    g_prev = g0
    dg_prev = dg0
    a_cur = alpha0
    a_hi_inf = Inf
    a_bt_cap = alpha0
    xt = similar(x)
    evals = 0
    for _ in 1:max_evals
        @. xt = x + a_cur * d
        f_cur, g_cur = f_and_g(xt)
        evals += 1
        if !isfinite(f_cur) || !all(isfinite, g_cur)
            a_hi_inf = min(a_hi_inf, a_cur)
            a_cur = 0.5 * (a_prev + a_cur)
            abs(a_cur - a_prev) <= 1.0e-14 * max(1.0, abs(a_prev)) && break
            continue
        end
        dg_cur = dot(g_cur, d)
        if f_cur > f0 + c1 * a_cur * dg0 || (a_prev > 0.0 && f_cur >= f_prev)
            zm = _wolfe_zoom(f_and_g, x, d, f0, dg0,
                             a_prev, f_prev, dg_prev, a_cur, f_cur,
                             c1, c2, 20)
            if zm.ok
                return (alpha=zm.alpha, x=zm.x, f=zm.f, g=zm.g, ok=true, evals=evals + 1)
            end
            a_bt_cap = min(a_bt_cap, zm.a_hi > 0.0 ? zm.a_hi : a_cur)
            break
        end
        if abs(dg_cur) <= -c2 * dg0
            return (alpha=a_cur, x=copy(xt), f=f_cur, g=g_cur, ok=true, evals=evals)
        end
        if dg_cur >= 0.0
            zm = _wolfe_zoom(f_and_g, x, d, f0, dg0,
                             a_cur, f_cur, dg_cur, a_prev, f_prev,
                             c1, c2, 20)
            if zm.ok
                return (alpha=zm.alpha, x=zm.x, f=zm.f, g=zm.g, ok=true, evals=evals + 1)
            end
            a_bt_cap = min(a_bt_cap, a_cur)
            break
        end
        a_prev = a_cur
        f_prev = f_cur
        g_prev = g_cur
        dg_prev = dg_cur
        a_cur = isfinite(a_hi_inf) ? (0.5 * (a_prev + a_hi_inf)) : min(2.0 * a_cur, alpha_max)
        abs(a_cur - a_prev) <= 1.0e-14 * max(1.0, abs(a_prev)) && break
    end
    # Prefer the best valid Armijo-satisfying point already bracketed before backtracking
    if a_prev > 0.0 && isfinite(f_prev) && all(isfinite, g_prev) &&
       f_prev <= f0 + c1 * a_prev * dg0
        @. xt = x + a_prev * d
        return (alpha=a_prev, x=copy(xt), f=f_prev, g=g_prev, ok=true, evals=evals)
    end
    # Armijo backtracking safeguard (reaches ~1e-12 for stiff Hessians; `V6-P1-17`)
    a_bt = min(alpha0, a_cur, a_bt_cap)
    for _ in 1:40
        a_bt <= 1.0e-16 && break
        @. xt = x + a_bt * d
        f_bt, g_bt = f_and_g(xt)
        evals += 1
        if isfinite(f_bt) && all(isfinite, g_bt) && f_bt <= f0 + c1 * a_bt * dg0
            return (alpha=a_bt, x=copy(xt), f=f_bt, g=g_bt, ok=true, evals=evals)
        end
        a_bt *= 0.5
    end
    return (alpha=0.0, x=copy(x), f=f0, g=copy(g0), ok=false, evals=evals)
end

"""
    lbfgs_minimize(f_and_grad, x0; m=7, maxiter=40, gtol=1.0e-6, ftol=1.0e-12,
                   c1=1.0e-4, c2=0.9, precond=nothing, verbose=false) -> NamedTuple

Zero-dependency limited-memory BFGS minimizer (Nocedal & Wright 2006, Algorithm
7.4) with strong Wolfe line search (Algorithms 3.5-3.6) and optional SPD
initial-Hessian preconditioner `precond(g) -> H0 * g`.

`f_and_grad(x)` must return `(f::Float64, g::Vector{Float64})`.
Returns `(x, f, g, gnorm, iters, fevals, converged, history)`.
"""
function lbfgs_minimize(f_and_grad::Function, x0::AbstractVector{<:Real};
                        m::Int=7, maxiter::Int=40,
                        gtol::Float64=1.0e-6, ftol::Float64=1.0e-12,
                        c1::Float64=1.0e-4, c2::Float64=0.9,
                        precond::Union{Nothing,Function}=nothing,
                        verbose::Bool=false)
    m >= 1 || throw(ArgumentError("lbfgs_minimize: m must be >= 1 (got $m)"))
    maxiter >= 1 || throw(ArgumentError("lbfgs_minimize: maxiter must be >= 1"))
    (0.0 < c1 < c2 < 1.0) || throw(ArgumentError("lbfgs_minimize: require 0 < c1 < c2 < 1"))
    x = Float64.(collect(x0))
    f, g = f_and_grad(x)
    f = Float64(f); g = Float64.(g)
    fevals = 1
    gn0 = norm(g)
    gn = gn0
    hist = NamedTuple{(:iter, :f, :gnorm, :alpha),Tuple{Int,Float64,Float64,Float64}}[
        (iter=0, f=f, gnorm=gn, alpha=0.0)]
    if !isfinite(f) || !all(isfinite, g)
        return (x=x, f=f, g=g, gnorm=gn, iters=0, fevals=fevals,
                converged=false, history=hist)
    end
    if gn <= gtol
        return (x=x, f=f, g=g, gnorm=gn, iters=0, fevals=fevals,
                converged=true, history=hist)
    end

    S = Vector{Float64}[]
    Y = Vector{Float64}[]
    RHO = Float64[]
    converged = false
    iters = 0

    for it in 1:maxiter
        iters = it
        # Two-loop recursion for H_k * g
        k_mem = length(S)
        q = copy(g)
        alphas = Vector{Float64}(undef, k_mem)
        for i in k_mem:-1:1
            ai = RHO[i] * dot(S[i], q)
            alphas[i] = ai
            @. q -= ai * Y[i]
        end
        r = if precond !== nothing
            Hq = Float64.(precond(q))
            if k_mem > 0
                Hy = Float64.(precond(Y[end]))
                denom = dot(Y[end], Hy)
                gamma = denom > 1.0e-300 ? (dot(S[end], Y[end]) / denom) : 1.0
                gamma .* Hq
            else
                Hq
            end
        elseif k_mem > 0
            gamma = dot(S[end], Y[end]) / max(dot(Y[end], Y[end]), 1.0e-300)
            gamma .* q
        else
            copy(q)
        end
        for i in 1:k_mem
            bi = RHO[i] * dot(Y[i], r)
            @. r += S[i] * (alphas[i] - bi)
        end
        d = -r
        # Descent safeguard: reset memory to steepest descent if numerical drift
        if dot(g, d) >= 0.0
            empty!(S); empty!(Y); empty!(RHO)
            d = precond !== nothing ? -Float64.(precond(g)) : -copy(g)
        end
        alpha0 = (it == 1 && k_mem == 0 && precond === nothing) ?
                 min(1.0, 1.0 / max(gn, 1.0)) : 1.0
        ls = _strong_wolfe_ls(f_and_grad, x, f, g, d; c1=c1, c2=c2, alpha0=alpha0)
        fevals += ls.evals
        if !ls.ok || ls.alpha == 0.0
            break
        end
        s_vec = ls.x .- x
        y_vec = ls.g .- g
        f_old = f
        x = ls.x
        f = ls.f
        g = ls.g
        gn = norm(g)
        push!(hist, (iter=it, f=f, gnorm=gn, alpha=ls.alpha))
        verbose && @printf("  lbfgs %3d: f=%.6e  |g|=%.3e  alpha=%.2e\n", it, f, gn, ls.alpha)

        sy = dot(s_vec, y_vec)
        if sy > 1.0e-14 * norm(s_vec) * norm(y_vec)
            if length(S) == m
                popfirst!(S); popfirst!(Y); popfirst!(RHO)
            end
            push!(S, s_vec); push!(Y, y_vec); push!(RHO, 1.0 / sy)
        end

        if gn <= gtol * max(1.0, gn0) || gn <= gtol
            converged = true
            break
        end
        if abs(f_old - f) <= ftol * max(1.0, abs(f_old)) && gn <= 10.0 * gtol
            converged = true
            break
        end
    end
    return (x=x, f=f, g=g, gnorm=gn, iters=iters, fevals=fevals,
            converged=converged, history=hist)
end

# Assemble scalar stiffness K_diff = int (grad phi_i . grad phi_j) dV on any
# geometry (CartesianBox or mapped) for H^1 Sobolev regularization.
function _assemble_semquad_h1_stiffness(sq::SemQuad)
    g = sq.geom
    p = sq.p
    n = p + 1
    nv = n * n
    fd = make_fedata(p, max(p - 1, 1))
    nq = fd.nq
    is_box = g isa CartesianBox
    I = Int[]; J = Int[]; V = Float64[]
    Ke = Matrix{Float64}(undef, nv, nv)
    gx = Vector{Float64}(undef, nv)
    gz = Vector{Float64}(undef, nv)
    @inbounds for lf in sq.leaves
        ids = sq.elem[lf]
        fill!(Ke, 0.0)
        if is_box
            hx = leaf_hx(sq, lf[1]); hy = leaf_hy(sq, lf[1])
            ihx = 2.0 / hx; ihy = 2.0 / hy
            wfac = 0.25 * hx * hy
            for qy in 1:nq, qx in 1:nq
                w = wfac * fd.gl_w[qx] * fd.gl_w[qy]
                for j in 1:n, i in 1:n
                    k = (j - 1) * n + i
                    gx[k] = fd.dphi_v[i, qx] * fd.phi_v[j, qy] * ihx
                    gz[k] = fd.phi_v[i, qx] * fd.dphi_v[j, qy] * ihy
                end
                for b in 1:nv, a in 1:nv
                    Ke[a, b] += w * (gx[a] * gx[b] + gz[a] * gz[b])
                end
            end
        else
            lm = leaf_metric(g, sq, lf, fd)
            for qy in 1:nq, qx in 1:nq
                w = quad_measure(lm, fd, qx, qy)
                for j in 1:n, i in 1:n
                    k = (j - 1) * n + i
                    gx[k], gz[k] = basis_grad(lm, fd, qx, qy, i, j)
                end
                for b in 1:nv, a in 1:nv
                    Ke[a, b] += w * (gx[a] * gx[b] + gz[a] * gz[b])
                end
            end
        end
        for b in 1:nv, a in 1:nv
            val = Ke[a, b]
            val != 0.0 && (push!(I, ids[a]); push!(J, ids[b]); push!(V, val))
        end
    end
    return sparse(I, J, V, sq.N, sq.N)
end

"""
    invert_semquad_initial_condition(ss, qt, pr, theta_obs, dts, make_eta;
                                     theta_init=nothing, reg_l2=0.0, reg_h1=0.0,
                                     snaps=nothing, m=7, maxiter=20,
                                     gtol=1.0e-6, ftol=1.0e-12,
                                     adj_tol=1.0e-10, newton_tol=1.0e-11,
                                     verbose=false) -> NamedTuple

PDE-constrained discrete-adjoint inversion recovering the initial temperature
perturbation `theta0` (respecting all Dirichlet and hanging-node constraints)
that minimizes:

    J(theta0) = 0.5 * (theta(T) - theta_obs)' M (theta(T) - theta_obs)
              + 0.5 * reg_l2 * theta0' M theta0
              + 0.5 * reg_h1 * theta0' K_H1 theta0

Uses [`solve_semquad_adjoint_revolve`](@ref) (with `snaps` binomial checkpoints
when `snaps !== nothing`, or full-storage `snaps = length(dts)`, and `linear =
:direct | :mg | :auto`) paired with [`lbfgs_minimize`](@ref) and exact discrete
BDF2 adjoint gradients.

Returns `(theta0, final_state, misfit, objective, reg_cost, gnorm, iters,
fevals, converged, history)`.
"""
function invert_semquad_initial_condition(ss::SemStokes, qt::Quadtree, pr::Params,
                                          theta_obs::Vector{Float64},
                                          dts::AbstractVector{<:Real},
                                          make_eta::Function;
                                          theta_init::Union{Nothing,Vector{Float64}}=nothing,
                                          reg_l2::Real=0.0, reg_h1::Real=0.0,
                                          snaps::Union{Nothing,Int}=nothing,
                                          t0::Float64=0.0,
                                          advection::Symbol=:galerkin,
                                          ev::Float64=0.0,
                                          ev_cmax::Float64=0.052,
                                          ev_alpha::Int=2,
                                          ev_timestep::Union{Int,AbstractVector{Int}}=0,
                                          m::Int=7, maxiter::Int=20,
                                          gtol::Float64=1.0e-6,
                                          ftol::Float64=1.0e-12,
                                          adj_tol::Float64=1.0e-10,
                                          newton_tol::Float64=1.0e-11,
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
                                          K_extra::Union{Nothing,SparseMatrixCSC{Float64,Int}}=nothing,
                                          verbose::Bool=false)
    _validate_adjoint_physics(pr; mass_form=mass_form, advection=advection,
                              ev=ev, phases=phases, latent_scheme=latent_scheme)
    sq = ss.su
    N = sq.N
    Np = ss.sp.N
    length(theta_obs) == N || throw(ArgumentError(
        "invert_semquad_initial_condition: theta_obs length ($(length(theta_obs))) != sq.N ($N)"))
    rl2 = Float64(reg_l2); rh1 = Float64(reg_h1)
    (isfinite(rl2) && rl2 >= 0.0 && isfinite(rh1) && rh1 >= 0.0) ||
        throw(ArgumentError("reg_l2 and reg_h1 must be finite and >= 0"))
    Nsteps = length(dts)
    sn_eff = snaps === nothing ? Nsteps : snaps

    # Build temperature constraint space (u0 + Cfree * x_free) and L^2 / H^1 operators
    M = semquad_mass(sq)
    K_h1 = rh1 > 0.0 ? _assemble_semquad_h1_stiffness(sq) : spzeros(Float64, N, N)
    pr_e1, hs_e1 = _adjoint_step_params(pr, t0 + Float64(dts[1]))
    e_parts = solve_semquad_energy(sq, qt, pr_e1, zeros(Float64, N), zeros(Float64, N),
                                   zeros(Float64, N), zeros(Float64, N),
                                   Float64(dts[1]), Float64(dts[1]), true;
                                   advection=advection, heating_scale=hs_e1,
                                   phases=phases, rho_cp_fun=rho_cp_fun,
                                   alpha_rho_fun=alpha_rho_fun,
                                   return_parts=true)
    Cfree = e_parts.Cfree
    u0_bc = e_parts.u0
    free_idx = e_parts.free
    x0 = theta_init === nothing ? zeros(Float64, length(free_idx)) :
         Float64.(theta_init[free_idx])
    z_u = zeros(Float64, 2 * N)
    z_p = zeros(Float64, Np)
    z_th = zeros(Float64, N)
    last_x = Ref{Union{Nothing,Vector{Float64}}}(nothing)
    last_final = Ref{Any}(nothing)
    best_x = Ref{Union{Nothing,Vector{Float64}}}(nothing)
    best_f = Ref(Inf)
    best_final = Ref{Any}(nothing)

    function _f_and_g(x::Vector{Float64})
        th0 = u0_bc .+ Cfree * x
        dPhi_step = (n, st) -> begin
            if n == Nsteps
                diff = st.theta .- theta_obs
                return (z_u, z_p, M * diff)
            end
            return (z_u, z_p, z_th)
        end
        rev = try
            solve_semquad_adjoint_revolve(
                ss, qt, pr, th0, dts, make_eta, dPhi_step;
                snaps=sn_eff, t0=t0, advection=advection,
                ev=ev, ev_cmax=ev_cmax, ev_alpha=ev_alpha, ev_timestep=ev_timestep,
                tol=adj_tol, newton_tol=newton_tol,
                linear=linear, mg_smoother=mg_smoother, mg_smoothing=mg_smoothing,
                mg_omega=mg_omega, mg_vel_solver=mg_vel_solver, mg_tol=mg_tol,
                mg_pressure_eta_tol=mg_pressure_eta_tol, mg_threads=mg_threads,
                assemble_threads=assemble_threads,
                mass_form=mass_form, make_eta_for_pr=make_eta_for_pr,
                phases=phases, latent_scheme=latent_scheme,
                chi0=chi0, txx0=txx0, tyy0=tyy0, txy0=txy0, grain_d=grain_d,
                comp_buoy=comp_buoy,
                make_buoy=make_buoy, make_buoy_for_pr=make_buoy_for_pr,
                rho_cp_fun=rho_cp_fun, alpha_rho_fun=alpha_rho_fun,
                K_extra=K_extra)
        catch err
            if err isa InterruptException || err isa ArgumentError ||
               err isa MethodError || err isa BoundsError ||
               err isa DomainError || err isa OutOfMemoryError ||
               err isa StackOverflowError
                rethrow()
            end
            return (Inf, zeros(Float64, length(x)))
        end
        fs = rev.final_state
        diff = fs.theta .- theta_obs
        mis = 0.5 * dot(diff, M * diff)
        reg = 0.0
        g_full = copy(rev.grad_theta0)
        if rl2 > 0.0
            Mth0 = M * th0
            reg += 0.5 * rl2 * dot(th0, Mth0)
            @. g_full += rl2 * Mth0
        end
        if rh1 > 0.0
            Kth0 = K_h1 * th0
            reg += 0.5 * rh1 * dot(th0, Kth0)
            @. g_full += rh1 * Kth0
        end
        obj = mis + reg
        last_x[] = copy(x)
        last_final[] = fs
        if obj < best_f[]
            best_f[] = obj
            best_x[] = copy(x)
            best_final[] = fs
        end
        g_red = Vector{Float64}(transpose(Cfree) * g_full)
        return (obj, g_red)
    end

    # Riesz / Sobolev preconditioner H0 = (M_red + reg_h1 * K_h1_red)^{-1}
    # eliminates GLL quadrature-weight disparity (1:4:16) for mesh-independent
    # Hilbert-space L-BFGS convergence.
    M_red = SparseMatrixCSC{Float64,Int}(sparse(transpose(Cfree) * M * Cfree))
    P_red = rh1 > 0.0 ?
            SparseMatrixCSC{Float64,Int}(sparse(M_red + rh1 * (transpose(Cfree) * K_h1 * Cfree))) :
            M_red
    F_riesz = cholesky(Symmetric(P_red))
    riesz_precond = v -> (F_riesz \ v)

    opt = lbfgs_minimize(_f_and_g, x0; m=m, maxiter=maxiter, gtol=gtol,
                         ftol=ftol, precond=riesz_precond, verbose=verbose)
    th0_opt = u0_bc .+ Cfree * opt.x
    fs = if last_x[] !== nothing && last_x[] == opt.x
        last_final[]
    elseif best_x[] !== nothing && best_x[] == opt.x
        best_final[]
    else
        # Re-evaluate forward trajectory at accepted opt.x if line search backtracked
        th_nm1_r = copy(th0_opt); th_n_r = copy(th0_opt)
        ux_r = zeros(Float64, N); uz_r = zeros(Float64, N); pv_r = zeros(Float64, Np)
        ch_nm1_r = weak_active(pr) ? (chi0 === nothing ? zeros(Float64, N) : copy(chi0)) : nothing
        ch_n_r = ch_nm1_r === nothing ? nothing : copy(ch_nm1_r)
        is_ve_r = (pr.shear_modulus > 0.0 || pr.G_fun !== nothing)
        tx_r = is_ve_r ? (txx0 === nothing ? zeros(Float64, N) : copy(txx0)) : nothing
        ty_r = is_ve_r ? (tyy0 === nothing ? zeros(Float64, N) : copy(tyy0)) : nothing
        tz_r = is_ve_r ? (txy0 === nothing ? zeros(Float64, N) : copy(txy0)) : nothing
        dt_vec_r = Float64[Float64(d) for d in dts]
        t_acc_r = t0
        for k in 1:Nsteps
            dt_k = dt_vec_r[k]
            dt_p = k == 1 ? dt_k : dt_vec_r[k - 1]
            t_acc_r += dt_k
            pr_kr, hs_kr = _adjoint_step_params(pr, t_acc_r)
            mk_kr = make_eta_for_pr === nothing ? make_eta : make_eta_for_pr(pr_kr)
            mb_kr = make_buoy_for_pr === nothing ? make_buoy : make_buoy_for_pr(pr_kr)
            ev_ts_k = ev_timestep isa Int ? ev_timestep : Int(ev_timestep[k])
            rk = _revolve_default_forward_step(
                ss, qt, pr_kr, mk_kr, k, th_nm1_r, th_n_r, dt_k, dt_p,
                ux_r, uz_r, pv_r; t_step=t_acc_r, heating_scale=hs_kr,
                advection=advection, ev=ev, ev_cmax=ev_cmax, ev_alpha=ev_alpha,
                ev_timestep=ev_ts_k, newton_tol=newton_tol, mass_form=mass_form,
                phases=phases, latent_scheme=latent_scheme,
                chi_nm1=ch_nm1_r, chi_n=ch_n_r,
                txx_n=tx_r, tyy_n=ty_r, txy_n=tz_r, grain_d=grain_d,
                comp_buoy=comp_buoy, make_buoy=mb_kr,
                rho_cp_fun=rho_cp_fun, alpha_rho_fun=alpha_rho_fun,
                K_extra=K_extra, linear=linear, mg_smoother=mg_smoother,
                mg_smoothing=mg_smoothing, mg_omega=mg_omega,
                mg_vel_solver=mg_vel_solver, mg_tol=mg_tol,
                mg_pressure_eta_tol=mg_pressure_eta_tol,
                mg_threads=mg_threads, assemble_threads=assemble_threads)
            th_nm1_r = th_n_r; th_n_r = rk.theta
            ux_r = rk.ux; uz_r = rk.uz; pv_r = rk.pv
            ch_nm1_r = ch_n_r; ch_n_r = rk.chi
            tx_r = rk.txx; ty_r = rk.tyy; tz_r = rk.txy
        end
        (theta=th_n_r, ux=ux_r, uz=uz_r, pv=pv_r, dt=dt_vec_r[end])
    end
    diff_f = fs.theta .- theta_obs
    mis_f = 0.5 * dot(diff_f, M * diff_f)
    reg_f = (rl2 > 0.0 ? 0.5 * rl2 * dot(th0_opt, M * th0_opt) : 0.0) +
            (rh1 > 0.0 ? 0.5 * rh1 * dot(th0_opt, K_h1 * th0_opt) : 0.0)
    return (theta0=th0_opt, final_state=fs, misfit=mis_f, objective=opt.f,
            reg_cost=reg_f, gnorm=opt.gnorm, iters=opt.iters,
            fevals=opt.fevals, converged=opt.converged, history=opt.history)
end

"""
    invert_semquad_parameters(ss, qt, pr, theta0, dts, make_eta, target_fn,
                              params_list; snaps=nothing, reg_prior=0.0,
                              prior=nothing, m=7, maxiter=20,
                              gtol=1.0e-6, ftol=1.0e-12,
                              adj_tol=1.0e-10, newton_tol=1.0e-11,
                              verbose=false) -> NamedTuple

PDE-constrained scalar parameter inversion recovering a subset of physical
parameters `params_list` (subset of `[:Ra, :H, :Twall_bot]`) via exact
discrete adjoint gradients ([`solve_semquad_adjoint_revolve`](@ref), supporting
`linear = :direct | :mg | :auto`) and [`lbfgs_minimize`](@ref).

`target_fn(n, state) -> (phi_n::Float64, dPhi_du, dPhi_dp, dPhi_dtheta)`
returns the per-step objective contribution and nodal partial derivatives.
Returns `(params, values, objective, gnorm, iters, fevals, converged, history)`.
"""
function invert_semquad_parameters(ss::SemStokes, qt::Quadtree, pr::Params,
                                   theta0::Vector{Float64},
                                   dts::AbstractVector{<:Real},
                                   make_eta::Function,
                                   target_fn::Function,
                                   params_list::AbstractVector{Symbol};
                                   snaps::Union{Nothing,Int}=nothing,
                                   reg_prior::Real=0.0,
                                   prior::Union{Nothing,AbstractVector{<:Real}}=nothing,
                                   t0::Float64=0.0,
                                   advection::Symbol=:galerkin,
                                   ev::Float64=0.0,
                                   ev_cmax::Float64=0.052,
                                   ev_alpha::Int=2,
                                   ev_timestep::Union{Int,AbstractVector{Int}}=0,
                                   m::Int=7, maxiter::Int=20,
                                   gtol::Float64=1.0e-6, ftol::Float64=1.0e-12,
                                   adj_tol::Float64=1.0e-10,
                                   newton_tol::Float64=1.0e-11,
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
                                   K_extra::Union{Nothing,SparseMatrixCSC{Float64,Int}}=nothing,
                                   verbose::Bool=false)
    _validate_adjoint_physics(pr; mass_form=mass_form, advection=advection,
                              ev=ev, phases=phases, latent_scheme=latent_scheme)
    isempty(params_list) && throw(ArgumentError("params_list must be non-empty"))
    for p_sym in params_list
        p_sym in (:Ra, :H, :Twall_bot) || throw(ArgumentError(
            "invert_semquad_parameters: unsupported param :$p_sym (expected :Ra, :H, or :Twall_bot)"))
        if make_buoy !== nothing && make_buoy_for_pr === nothing && p_sym in (:Ra, :H)
            throw(ArgumentError(
                "invert_semquad_parameters does not support :$p_sym with make_buoy !== nothing unless make_buoy_for_pr is supplied"))
        end
    end
    if (:H in params_list) && make_eta_for_pr === nothing && pr.eta_law !== :const
        throw(ArgumentError(
            "invert_semquad_parameters with :H and temperature-dependent eta_law=:$(pr.eta_law) " *
            "requires make_eta_for_pr=(pr_loc -> make_eta) so viscosity updates with Tbar(y, H)"))
    end
    rp = Float64(reg_prior)
    (isfinite(rp) && rp >= 0.0) || throw(ArgumentError("reg_prior must be finite and >= 0"))
    x0 = Float64[p_sym === :Ra ? pr.Ra : (p_sym === :H ? pr.H : pr.Twall_bot) for p_sym in params_list]
    x_pr = prior === nothing ? copy(x0) : Float64.(collect(prior))
    length(x_pr) == length(x0) || throw(ArgumentError("prior length must match params_list"))
    Nsteps = length(dts)
    sn_eff = snaps === nothing ? Nsteps : snaps

    function _pr_from_x(xv::Vector{Float64})
        Ra_v = pr.Ra; H_v = pr.H; Tb_v = pr.Twall_bot
        for (k, p_sym) in enumerate(params_list)
            p_sym === :Ra && (Ra_v = xv[k])
            p_sym === :H && (H_v = xv[k])
            p_sym === :Twall_bot && (Tb_v = xv[k])
        end
        return _copy_params(pr; Ra=Ra_v, H=H_v, Twall_bot=Tb_v)
    end

    function _f_and_g(xv::Vector{Float64})
        for (k, p_sym) in enumerate(params_list)
            p_sym === :Ra && xv[k] <= 0.0 && return (Inf, zeros(Float64, length(xv)))
            p_sym === :H && xv[k] < 0.0 && return (Inf, zeros(Float64, length(xv)))
        end
        pr_x = _pr_from_x(xv)
        mk_x = make_eta_for_pr === nothing ? make_eta : make_eta_for_pr(pr_x)
        mb_x = make_buoy_for_pr === nothing ? make_buoy : make_buoy_for_pr(pr_x)
        phi_acc = Ref(0.0)
        dPhi_step = (n, st) -> begin
            res_t = target_fn(n, st)
            phi_acc[] += Float64(res_t[1])
            return res_t[2:end]
        end
        rev = try
            solve_semquad_adjoint_revolve(
                ss, qt, pr_x, theta0, dts, mk_x, dPhi_step;
                snaps=sn_eff, sens_params=params_list,
                t0=t0, advection=advection,
                ev=ev, ev_cmax=ev_cmax, ev_alpha=ev_alpha, ev_timestep=ev_timestep,
                tol=adj_tol, newton_tol=newton_tol,
                linear=linear, mg_smoother=mg_smoother, mg_smoothing=mg_smoothing,
                mg_omega=mg_omega, mg_vel_solver=mg_vel_solver, mg_tol=mg_tol,
                mg_pressure_eta_tol=mg_pressure_eta_tol, mg_threads=mg_threads,
                assemble_threads=assemble_threads,
                mass_form=mass_form, make_eta_for_pr=make_eta_for_pr,
                phases=phases, latent_scheme=latent_scheme,
                chi0=chi0, txx0=txx0, tyy0=tyy0, txy0=txy0, grain_d=grain_d,
                comp_buoy=comp_buoy,
                make_buoy=mb_x, make_buoy_for_pr=make_buoy_for_pr,
                rho_cp_fun=rho_cp_fun, alpha_rho_fun=alpha_rho_fun,
                K_extra=K_extra)
        catch err
            if err isa InterruptException || err isa ArgumentError ||
               err isa MethodError || err isa BoundsError ||
               err isa DomainError || err isa OutOfMemoryError ||
               err isa StackOverflowError
                rethrow()
            end
            return (Inf, zeros(Float64, length(xv)))
        end
        g = Float64[Float64(rev.sens[p_sym]) for p_sym in params_list]
        fval = phi_acc[]
        if rp > 0.0
            for k in eachindex(xv)
                dk = xv[k] - x_pr[k]
                fval += 0.5 * rp * dk * dk
                g[k] += rp * dk
            end
        end
        return (fval, g)
    end

    opt = lbfgs_minimize(_f_and_g, x0; m=m, maxiter=maxiter, gtol=gtol,
                         ftol=ftol, verbose=verbose)
    pr_opt = _pr_from_x(opt.x)
    vals = Dict{Symbol,Float64}(params_list[k] => opt.x[k] for k in eachindex(params_list))
    return (params=pr_opt, values=vals, objective=opt.f, gnorm=opt.gnorm,
            iters=opt.iters, fevals=opt.fevals, converged=opt.converged,
            history=opt.history)
end
