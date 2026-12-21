# Walker & Ni (2011) QR-orthogonalized Type-II Anderson acceleration for
# nonlinear Stokes and coupled mantle-convection fixed-point problems.
#
# Provides:
#   - `AndersonState`, `anderson_reset!`, `anderson_update!`: reusable generic
#     Type-II Anderson accelerator with QR drop-oldest conditioning safeguard,
#     norm-cap safeguard on mixing weights, and residual-growth restart.
#   - `_semquad_stokes_nonlinear_residual`: matrix-free-aware true nonlinear
#     Stokes residual evaluator (zero sparse K assemblies on `linear=:mg`).
#   - `solve_semquad_stokes_anderson`: standalone steady nonlinear Stokes solver
#     accelerating `(u, ps * p)` with fixed pressure scaling `ps` (initialized
#     once on iteration 1 so history differences preserve affine gauge
#     invariance) and verified final state on exit.

"""
    AndersonState(; m=5, beta=0.5, droptol=1e-6, max_gamma=10.0, safeguard=2.0)

Mutable state for Walker & Ni (2011) QR-orthogonalized Type-II Anderson
acceleration of a fixed-point map `x_{k+1} = g(x_k)`.

# Keyword arguments
- `m::Int=5`: history window depth (`m == 0` reduces identically to damped
  Picard `x + beta * (g(x) - x)`).
- `beta::Float64=0.5`: damping / mixing factor in `(0, 1]`.
- `droptol::Float64=1e-6`: QR diagonal conditioning ratio below which the
  oldest secant column is dropped (`r_min <= droptol * r_max`).
- `max_gamma::Float64=10.0`: upper bound on `norm(gamma)` for accepting an
  extrapolated step; larger weights fall back to damped Picard.
- `safeguard::Float64=2.0`: restart threshold; when `norm(f_k) > safeguard *
  best_fk` the secant history is cleared (`Inf` disables restarts).

Use with [`anderson_update!`](@ref) and [`anderson_reset!`](@ref).
"""
mutable struct AndersonState
    m::Int
    beta::Float64
    droptol::Float64
    max_gamma::Float64
    safeguard::Float64
    X_hist::Vector{Vector{Float64}}
    F_hist::Vector{Vector{Float64}}
    x_prev::Vector{Float64}
    f_prev::Vector{Float64}
    best_fk::Float64
    restarts::Int
    drops::Int
end

function AndersonState(; m::Int=5, beta::Real=0.5, droptol::Real=1.0e-6,
                       max_gamma::Real=10.0, safeguard::Real=2.0)
    m >= 0 || throw(ArgumentError("AndersonState: m must be >= 0 (got $m)"))
    bf = Float64(beta)
    (isfinite(bf) && 0.0 < bf <= 1.0) ||
        throw(ArgumentError("AndersonState: beta must be in (0, 1] (got $beta)"))
    dtol = Float64(droptol)
    (isfinite(dtol) && dtol >= 0.0) ||
        throw(ArgumentError("AndersonState: droptol must be finite and >= 0 (got $droptol)"))
    mg = Float64(max_gamma)
    (isfinite(mg) && mg > 0.0) ||
        throw(ArgumentError("AndersonState: max_gamma must be finite and > 0 (got $max_gamma)"))
    sg = Float64(safeguard)
    (isinf(sg) && sg > 0.0 || (isfinite(sg) && sg > 1.0)) ||
        throw(ArgumentError("AndersonState: safeguard must be > 1 or Inf (got $safeguard)"))
    return AndersonState(m, bf, dtol, mg, sg,
                         Vector{Float64}[], Vector{Float64}[],
                         Float64[], Float64[], Inf, 0, 0)
end

"""
    anderson_reset!(st::AndersonState) -> AndersonState

Clear the stored secant history and best-residual tracker of `st` while keeping
its configuration (`m`, `beta`, `droptol`, `max_gamma`, `safeguard`) and
cumulative diagnostic counters (`restarts`, `drops`).
"""
function anderson_reset!(st::AndersonState)
    empty!(st.X_hist)
    empty!(st.F_hist)
    empty!(st.x_prev)
    empty!(st.f_prev)
    st.best_fk = Inf
    return st
end

"""
    anderson_update!(st::AndersonState, xk, gk) -> Vector{Float64}

Compute the next iterate from current iterate `xk` and fixed-point evaluation
`gk = g(xk)` using Walker & Ni (2011) QR-orthogonalized Type-II Anderson
acceleration.  Updates the secant history in `st` in place.

When `st.m == 0` or the secant history is empty, returns the damped Picard step
`xk + st.beta * (gk - xk)` identically.
"""
function anderson_update!(st::AndersonState,
                          xk::AbstractVector{Float64},
                          gk::AbstractVector{Float64})::Vector{Float64}
    n = length(xk)
    length(gk) == n ||
        throw(ArgumentError("anderson_update!: length(gk) ($(length(gk))) != length(xk) ($n)"))
    fk = Vector{Float64}(undef, n)
    @inbounds for i in 1:n
        fk[i] = gk[i] - xk[i]
    end
    nfk = norm(fk)
    if isfinite(st.safeguard) && nfk > st.safeguard * st.best_fk && !isempty(st.F_hist)
        empty!(st.X_hist)
        empty!(st.F_hist)
        st.best_fk = nfk
        st.restarts += 1
    else
        st.best_fk = min(st.best_fk, nfk)
        if !isempty(st.x_prev) && length(st.x_prev) == n && st.m > 0
            dx_k = Vector{Float64}(undef, n)
            df_k = Vector{Float64}(undef, n)
            @inbounds for i in 1:n
                dx_k[i] = xk[i] - st.x_prev[i]
                df_k[i] = fk[i] - st.f_prev[i]
            end
            push!(st.X_hist, dx_k)
            push!(st.F_hist, df_k)
            while length(st.X_hist) > st.m
                popfirst!(st.X_hist)
                popfirst!(st.F_hist)
            end
        end
    end
    st.x_prev = collect(Float64, xk)
    st.f_prev = copy(fk)

    # Default damped Picard fallback
    x_next = Vector{Float64}(undef, n)
    b = st.beta
    @inbounds for i in 1:n
        x_next[i] = xk[i] + b * fk[i]
    end
    isempty(st.F_hist) && return x_next

    while !isempty(st.F_hist)
        mk = length(st.F_hist)
        if mk > 1 && mk > n
            popfirst!(st.X_hist)
            popfirst!(st.F_hist)
            st.drops += 1
            continue
        end
        dF = Matrix{Float64}(undef, n, mk)
        @inbounds for j in 1:mk
            col = st.F_hist[j]
            for i in 1:n
                dF[i, j] = col[i]
            end
        end
        F_qr = qr(dF)
        R = UpperTriangular(F_qr.R)
        rmin = Inf
        rmax = 0.0
        @inbounds for j in 1:mk
            aj = abs(R[j, j])
            aj < rmin && (rmin = aj)
            aj > rmax && (rmax = aj)
        end
        scale_r = max(rmax, 1.0e-30)
        if mk > 1 && rmin <= st.droptol * scale_r
            popfirst!(st.X_hist)
            popfirst!(st.F_hist)
            st.drops += 1
            continue
        end
        if rmin > 1.0e-12 * scale_r
            # Apply Householder Q' directly in O(n * mk) without materializing Q
            qtf = F_qr.Q' * fk
            gam = R \ view(qtf, 1:mk)
            if all(isfinite, gam) && norm(gam) < st.max_gamma
                x_cand = Vector{Float64}(undef, n)
                @inbounds for i in 1:n
                    sx = 0.0
                    sf = 0.0
                    for j in 1:mk
                        gj = gam[j]
                        sx += st.X_hist[j][i] * gj
                        sf += dF[i, j] * gj
                    end
                    x_cand[i] = (xk[i] - sx) + b * (fk[i] - sf)
                end
                if all(isfinite, x_cand)
                    x_next = x_cand
                end
            end
        end
        break
    end
    return x_next
end

# Strip keywords that `_semquad_stokes_nonlinear_residual` controls directly.
function _anderson_clean_stokes_kwargs(stokes_kwargs)
    skip = (:linear, :assemble_only, :return_system, :auto_fallback_tol,
            :geo_u, :geo_coef, :geo_spd_safety, :dp_u, :dp_pfield, :dp_coef)
    out = Pair{Symbol,Any}[]
    for (k, v) in pairs(stokes_kwargs)
        k in skip && continue
        push!(out, k => v)
    end
    return out
end

# True nonlinear Stokes momentum + continuity residual evaluated at `(uv, pvv)`
# with viscosity `eta_fun`.  Uses the matrix-free `K` apply (`assemble_only=:mg`)
# whenever `linear === :mg` (with `mg_operator === :matrixfree`) or `linear === :auto`
# resolves to `:mg`, incurring zero sparse `K` assemblies.
function _semquad_stokes_nonlinear_residual(ss::SemStokes, qt::Quadtree,
                                            eta_fun::Function,
                                            fx::Function, fz::Function,
                                            uDx::Function, uDz::Function,
                                            uv::Vector{Float64},
                                            pvv::Vector{Float64};
                                            linear::Symbol=:direct,
                                            stokes_kwargs...)
    clean_kw = _anderson_clean_stokes_kwargs(stokes_kwargs)
    mg_op = get(stokes_kwargs, :mg_operator, :matrixfree)
    use_mg_mf = if linear === :mg
        mg_op === :matrixfree
    elseif linear === :auto
        sdofs = 2 * ss.su.N + ss.sp.N
        semquad_choose_linear(sdofs, semquad_eta_contrast(ss.su, eta_fun)) === :mg
    else
        false
    end
    if use_mg_mf
        sys = solve_semquad_stokes_var(ss, qt, eta_fun, fx, fz, uDx, uDz;
                                       clean_kw..., linear=:mg,
                                       mg_operator=:matrixfree,
                                       assemble_only=:mg)
        Ku_full = zeros(Float64, length(uv))
        if sys.mfpar !== nothing
            _semquad_apply_K_raw_threaded!(Ku_full, sys.mfop, sys.mfetav,
                                           uv, sys.mfpar)
        else
            _semquad_apply_K_raw!(Ku_full, sys.mfop, sys.mfetav, uv, sys.mfwork)
        end
        K_ex = get(stokes_kwargs, :K_extra, nothing)
        K_ex === nothing || mul!(Ku_full, K_ex, uv, 1.0, 1.0)
    else
        sys = solve_semquad_stokes_var(ss, qt, eta_fun, fx, fz, uDx, uDz;
                                       clean_kw..., linear=:direct,
                                       assemble_only=true)
        Ku_full = sys.K * uv
        K_ex = get(stokes_kwargs, :K_extra, nothing)
        K_ex === nothing || mul!(Ku_full, K_ex, uv, 1.0, 1.0)
    end
    Bmm_p = sys.Bmm === nothing ? (sys.Bm' * pvv) : (sys.Bmm * pvv)
    rS = sys.Cu' * (sys.fv .- Ku_full .+ Bmm_p)
    rC = sys.Cp' * (sys.Bc * uv)
    res = max(norm(rS), norm(rC)) / max(norm(sys.fr), norm(sys.gr), 1.0)
    return (res=res, rS=rS, rC=rC, sys=sys)
end

"""
    solve_semquad_stokes_anderson(ss, qt, make_eta, fx, fz, uDx, uDz;
                                  u0=nothing, p0=nothing, eta0=nothing,
                                  maxiter=100, tol=1e-4, m=5, beta=0.5,
                                  droptol=1e-6, max_gamma=10.0, safeguard=2.0,
                                  res_check_factor=5.0, linear=:direct,
                                  stokes_kwargs...) -> NamedTuple

Solve a steady nonlinear variable-viscosity Stokes problem where the viscosity
closure depends on `(u, p)` (`make_eta(u, p) -> eta_fun(x, y)`) using
Walker & Ni (2011) QR-orthogonalized Type-II Anderson acceleration in scaled
`(u, ps * p)` space.

The pressure scale `ps = max(norm(u_g), 1.0) / max(norm(pv_g), 1.0)` is
initialized once on iteration 1 and held fixed for the entire solve so secant
differences remain affine-invariant.  When `linear = :mg` (or `:auto` selecting
`:mg`), the true nonlinear Stokes residual check uses the matrix-free `K`
operator directly with zero sparse `K` assemblies.  On non-convergence at
`maxiter`, the returned `(u, pv)` is the last verified Stokes iterate `(u_g, pv_g)`
matching `stokes_res` rather than an unverified extrapolation.

Returns a `NamedTuple` `(u, pv, converged, iters, du, dp, stokes_res, ps,
restarts, drops, fixed, cons2, cons_p)`.  Forward any extra Stokes solver
keywords (`bc`, `wall_bc`, `wall_u`, `wall_un`, `deviatoric`, `mg_smoother`,
`mg_tol`, ...) via `stokes_kwargs`.
"""
function solve_semquad_stokes_anderson(ss::SemStokes, qt::Quadtree,
                                       make_eta::Function,
                                       fx::Function, fz::Function,
                                       uDx::Function, uDz::Function;
                                       u0::Union{Nothing,Vector{Float64}}=nothing,
                                       p0::Union{Nothing,Vector{Float64}}=nothing,
                                       eta0::Union{Nothing,Function}=nothing,
                                       maxiter::Int=100,
                                       tol::Real=1.0e-4,
                                       m::Int=5,
                                       beta::Real=0.5,
                                       droptol::Real=1.0e-6,
                                       max_gamma::Real=10.0,
                                       safeguard::Real=2.0,
                                       res_check_factor::Real=5.0,
                                       linear::Symbol=:direct,
                                       stokes_kwargs...)
    maxiter >= 1 || throw(ArgumentError("solve_semquad_stokes_anderson: maxiter must be >= 1"))
    tolf = Float64(tol)
    (isfinite(tolf) && tolf > 0.0) ||
        throw(ArgumentError("solve_semquad_stokes_anderson: tol must be finite and > 0"))
    Nu2 = 2 * ss.su.N
    Np = ss.sp.N
    clean_kw = _anderson_clean_stokes_kwargs(stokes_kwargs)
    local u::Vector{Float64}, pv::Vector{Float64}, fixed, cons2, cons_p
    if u0 !== nothing && p0 !== nothing
        length(u0) == Nu2 ||
            throw(ArgumentError("solve_semquad_stokes_anderson: length(u0) ($(length(u0))) != 2*N ($Nu2)"))
        length(p0) == Np ||
            throw(ArgumentError("solve_semquad_stokes_anderson: length(p0) ($(length(p0))) != Np ($Np)"))
        u = copy(u0)
        pv = copy(p0)
        fixed = nothing; cons2 = nothing; cons_p = nothing
    else
        e_init = eta0 !== nothing ? eta0 : make_eta(zeros(Float64, Nu2), zeros(Float64, Np))
        u, pv, fixed, cons2, cons_p = solve_semquad_stokes_var(
            ss, qt, e_init, fx, fz, uDx, uDz; clean_kw..., linear=linear)
    end
    aa = AndersonState(; m=m, beta=beta, droptol=droptol,
                       max_gamma=max_gamma, safeguard=safeguard)
    ps = NaN
    converged = false
    iters = 0
    du = Inf
    dp = Inf
    stokes_res = Inf
    rcf = Float64(res_check_factor)
    xk = Vector{Float64}(undef, Nu2 + Np)
    gk = Vector{Float64}(undef, Nu2 + Np)

    for it in 1:maxiter
        iters = it
        ef = make_eta(u, pv)
        u_g, pv_g, fixed, cons2, cons_p = solve_semquad_stokes_var(
            ss, qt, ef, fx, fz, uDx, uDz; clean_kw..., linear=linear)
        du = norm(u_g .- u) / max(norm(u_g), 1.0e-30)
        dp = norm(pv_g .- pv) / max(norm(pv_g), 1.0e-30)

        if (du < rcf * tolf && (it > 2 || maxiter <= 2)) || it == maxiter
            ef_g = make_eta(u_g, pv_g)
            rchk = _semquad_stokes_nonlinear_residual(
                ss, qt, ef_g, fx, fz, uDx, uDz, u_g, pv_g;
                linear=linear, stokes_kwargs...)
            stokes_res = rchk.res
            if stokes_res < tolf && (it > 2 || maxiter <= 2 || du < tolf)
                u = u_g
                pv = pv_g
                converged = true
                break
            end
        end
        if it == maxiter
            # Return the last verified Stokes iterate matching `stokes_res`.
            u = u_g
            pv = pv_g
            break
        end
        if !isfinite(ps)
            ps = max(norm(u_g), 1.0) / max(norm(pv_g), 1.0)
        end
        @inbounds for i in 1:Nu2
            xk[i] = u[i]
            gk[i] = u_g[i]
        end
        @inbounds for i in 1:Np
            xk[Nu2 + i] = ps * pv[i]
            gk[Nu2 + i] = ps * pv_g[i]
        end
        x_next = anderson_update!(aa, xk, gk)
        inv_ps = 1.0 / ps
        @inbounds for i in 1:Nu2
            u[i] = x_next[i]
        end
        @inbounds for i in 1:Np
            pv[i] = x_next[Nu2 + i] * inv_ps
        end
    end
    return (u=u, pv=pv, converged=converged, iters=iters, du=du, dp=dp,
            stokes_res=stokes_res, ps=ps, restarts=aa.restarts, drops=aa.drops,
            fixed=fixed, cons2=cons2, cons_p=cons_p)
end
