# Restarted GMRES with optional right preconditioning.
# applyA(v) -> A*v ; precond(v) -> M^{-1} v (optional).

"""
    FGMRESWork

Reusable storage for `fgmres_restarted`: the `n x (m+1)` basis `V` and the
`n x m` blocks `Z` (preconditioned directions) and `W` (`A Z` columns) plus the
Hessenberg `H`.  A saddle solve allocates ~100 MB of these on the 1024-leaf
blob tree, and first-touching fresh pages costs ~0.1 s per solve; reusing one
workspace across solves removes that.  Every entry the algorithm reads is
written in the same step (the only exception, `V[:, k+1]` after an exact
breakdown, is explicitly zeroed), so a reused workspace produces bitwise the
same iterates as a freshly zeroed one.
"""
struct FGMRESWork
    V::Matrix{Float64}
    Z::Matrix{Float64}
    W::Matrix{Float64}
    H::Matrix{Float64}
    dx::Vector{Float64}
    r::Vector{Float64}
    vk::Vector{Float64}
    g_buf::Vector{Float64}
    cs_buf::Vector{Float64}
    sn_buf::Vector{Float64}
    yk_buf::Vector{Float64}
    in_use::Base.RefValue{Bool}
end

FGMRESWork(n::Int, m::Int) = FGMRESWork(zeros(Float64, n, m + 1),
                                        zeros(Float64, n, m),
                                        zeros(Float64, n, m),
                                        zeros(Float64, m + 1, m),
                                        zeros(Float64, n),
                                        zeros(Float64, n),
                                        zeros(Float64, n),
                                        zeros(Float64, m + 1),
                                        zeros(Float64, m),
                                        zeros(Float64, m),
                                        zeros(Float64, m),
                                        Ref(false))

# Separate `@noinline` loop body without `try/finally` so LLVM's late GC
# lowering never builds quadratic unwind-edge dataflow graphs over the 15+
# live vector/matrix roots in the Arnoldi loop (keeps cold JIT < 0.3 s).
@noinline function _fgmres_restarted_body(applyA, b::Vector{Float64},
                                        precond, tol::Float64,
                                        maxit::Int, restart::Int,
                                        x::Vector{Float64}, nb::Float64,
                                        dx::Vector{Float64}, r::Vector{Float64},
                                        vk::Vector{Float64}, g_buf::Vector{Float64},
                                        cs_buf::Vector{Float64}, sn_buf::Vector{Float64},
                                        yk_buf::Vector{Float64},
                                        work::Union{Nothing,FGMRESWork},
                                        reuse_w::Bool,
                                        stagnation::Float64)
    n = length(b)
    nit = 0
    true_rel = Inf
    while nit < maxit
        ax = applyA(x)
        @. r = b - ax
        beta = norm(r)
        true_rel = beta / nb
        true_rel <= tol && break
        m = min(restart, maxit - nit)
        if reuse_w
            wk_r = work::FGMRESWork
            V = wk_r.V; Z = wk_r.Z; W = wk_r.W; H = wk_r.H
        else
            V = zeros(Float64, n, m + 1)
            Z = zeros(Float64, n, m)
            W = zeros(Float64, n, m)
            H = zeros(Float64, m + 1, m)
        end
        @views @. V[:, 1] = r / beta
        fill!(view(g_buf, 1:(m + 1)), 0.0)
        g_buf[1] = beta
        k_used = 0
        true_rel_fresh = false
        for k in 1:m
            nit += 1
            copyto!(vk, 1, V, (k - 1) * n + 1, n)
            z = precond === nothing ? vk : precond(vk)
            @views copyto!(Z[:, k], z)
            w = applyA(z)
            @views copyto!(W[:, k], w)  # copy before the orthogonalisation
            for i in 1:k
                vi = view(V, :, i)
                H[i, k] = dot(w, vi)
                axpy!(-H[i, k], vi, w)
            end
            H[k+1, k] = norm(w)
            if H[k+1, k] > 1e-14
                @views @. V[:, k+1] = w / H[k+1, k]
            else
                # Exact breakdown: `V[:, k+1]` is not a basis vector.  A fresh
                # `zeros` workspace left the column zero; a reused one must be
                # zeroed explicitly to keep the iterates identical.
                @views fill!(V[:, k+1], 0.0)
            end
            hcol_norm = norm(view(H, 1:(k + 1), k))
            for i in 1:k-1
                t = cs_buf[i] * H[i, k] + sn_buf[i] * H[i+1, k]
                H[i+1, k] = -sn_buf[i] * H[i, k] + cs_buf[i] * H[i+1, k]
                H[i, k] = t
            end
            den = hypot(H[k, k], H[k+1, k])
            if den <= 1.0e-14 * max(hcol_norm, 1.0)
                # Degenerate/rank-deficient breakdown (`H[k, k]` & `H[k+1, k]` vanish
                # up to roundoff): `H[1:k, 1:k]` is numerically singular, while
                # `H[1:k-1, 1:k-1]` is nonsingular upper triangular (Saad 2003).
                k_used = k - 1
                true_rel_fresh = false
                break
            end
            cs_buf[k] = H[k, k] / den; sn_buf[k] = H[k+1, k] / den
            H[k, k] = cs_buf[k] * H[k, k] + sn_buf[k] * H[k+1, k]
            H[k+1, k] = 0.0
            g_buf[k+1] = -sn_buf[k] * g_buf[k]
            g_buf[k] = cs_buf[k] * g_buf[k]
            k_used = k
            true_rel_fresh = false
            # ---- true residual of the current iterate x + Z[1:k] y ----
            # Saad (1993): |g[k+1]| == ||b - A(x + Z y)||_2 in exact arithmetic
            # (loss of orthogonality can only underestimate true_rel).  Check
            # the O(k n) true residual once |g[k+1]|/nb is within 10x of `tol`
            # (or <= 1e-8) or at the restart boundary `k == m`.
            if k == m || abs(g_buf[k + 1]) / nb <= max(10.0 * tol, 1.0e-8)
                yk = view(yk_buf, 1:k)
                copyto!(yk, 1, g_buf, 1, k)
                ldiv!(UpperTriangular(view(H, 1:k, 1:k)), yk)
                mul!(dx, view(W, :, 1:k), yk)      # dx = A Z y
                @. dx = r - dx                      # dx = b - A (x + Z y)
                true_rel = norm(dx) / nb
                true_rel_fresh = true
                true_rel <= tol && break
            end
        end
        k_used == 0 && break
        yk = view(yk_buf, 1:k_used)
        copyto!(yk, 1, g_buf, 1, k_used)
        ldiv!(UpperTriangular(view(H, 1:k_used, 1:k_used)), yk)
        if !true_rel_fresh
            mul!(dx, view(W, :, 1:k_used), yk)
            @. dx = r - dx
            true_rel = norm(dx) / nb
        end
        mul!(dx, view(Z, :, 1:k_used), yk)
        x .+= dx
        if stagnation > 0.0 && true_rel > tol
            # S16-style restart stagnation guard: if an entire restart cycle
            # did not reduce the true residual by at least `stagnation`, stop
            # rather than spinning to `maxit`.
            (beta / nb) < stagnation * true_rel && break
        end
    end
    return x, true_rel, nit
end

"""
    fgmres_restarted(applyA, b; precond=nothing, tol=1e-10, maxit=200,
                     restart=30, x0=nothing, work=nothing)

Right-preconditioned **flexible** GMRES (Saad 1993): the preconditioner may be
a different operator at every application (an inner CG whose iteration count
depends on the right-hand side, a V-cycle with a data-dependent smoother, ...).
Standard GMRES cannot do this because it applies the *same* preconditioner to
the final correction.  FGMRES stores each preconditioned direction
`Z[:, k] = M_k^{-1} v_k` and updates `x += Z y`, which stays valid for a
varying `M_k` (this is what ASPECT/deal.II do for the Stokes saddle: FGMRES
outside, CG+AMG/multigrid inside).

The stopping criterion is the **true** residual `norm(b - A x) / norm(b)`,
recomputed from the current iterate at every inner step.  The Hessenberg
estimate `|g[k+1]|` is not used: with a variable preconditioner it can be far
from the true residual, and even with a fixed one it can drift under
finite-precision Arnoldi orthogonalisation.  The true residual is assembled from the stored
`A Z[:, k]` columns, `r_k = r_0 - W[1:k] y`, so it costs `O(k n)` and needs no
extra operator application.  (`applyA` and `precond` may therefore return a
reused scratch vector: the values are copied into `Z`/`W` immediately.)

Returns `(x, true_relres, nit)` with `nit` the number of Arnoldi steps
(iterations).  `maxit` caps `nit`.
"""
function fgmres_restarted(applyA, b::Vector{Float64};
                          precond=nothing, tol::Float64=1e-10,
                          maxit::Int=200, restart::Int=30,
                          x0::Union{Nothing,Vector{Float64}}=nothing,
                          work::Union{Nothing,FGMRESWork}=nothing,
                          stagnation::Float64=0.0)
    n = length(b)
    x = x0 === nothing ? zeros(Float64, n) : copy(x0)
    nb = norm(b)
    nb == 0.0 && return x, 0.0, 0
    m_cap = min(restart, maxit)
    if work !== nothing && size(work.V, 1) == n &&
       size(work.V, 2) >= m_cap + 1 && !work.in_use[]
        wk_r = work::FGMRESWork
        wk_r.in_use[] = true
        try
            return _fgmres_restarted_body(
                applyA, b, precond, tol, maxit, restart, x, nb,
                wk_r.dx, wk_r.r, wk_r.vk, wk_r.g_buf,
                wk_r.cs_buf, wk_r.sn_buf, wk_r.yk_buf,
                wk_r, true, stagnation)
        finally
            wk_r.in_use[] = false
        end
    end
    return _fgmres_restarted_body(
        applyA, b, precond, tol, maxit, restart, x, nb,
        zeros(Float64, n), zeros(Float64, n), zeros(Float64, n),
        zeros(Float64, m_cap + 1), zeros(Float64, m_cap),
        zeros(Float64, m_cap), zeros(Float64, m_cap),
        work, false, stagnation)
end

function gmres_restarted(applyA, b::Vector{Float64};
                         precond=nothing, tol::Float64=1e-10,
                         maxit::Int=200, restart::Int=30,
                         x0::Union{Nothing,Vector{Float64}}=nothing,
                         stagnation::Float64=0.0)
    n = length(b)
    x = x0 === nothing ? zeros(Float64, n) : copy(x0)
    nb = norm(b)
    nb == 0.0 && return x, 0.0, 0
    it_total = 0
    while it_total < maxit
        r = b - applyA(x)
        beta = norm(r)
        beta / nb < tol && break
        # G1: honour `maxit` *inside* the cycle. The
        # historical loop always ran `restart` Arnoldi steps and only tested the
        # budget at the top, so `maxit=80, restart=30` really used 90 vectors.
        m = min(restart, maxit - it_total)
        V = zeros(Float64, n, restart + 1)
        H = zeros(Float64, restart + 1, restart)
        V[:, 1] = r ./ beta
        g = zeros(Float64, restart + 1); g[1] = beta
        cs = zeros(Float64, restart); sn = zeros(Float64, restart)
        k_used = 0
        for k in 1:m
            it_total += 1
            w = precond === nothing ? V[:, k] : precond(V[:, k])
            w = applyA(w)
            for i in 1:k
                H[i, k] = dot(w, V[:, i])
                w .-= H[i, k] .* V[:, i]
            end
            H[k+1, k] = norm(w)
            if H[k+1, k] > 1e-14
                V[:, k+1] = w ./ H[k+1, k]
            end
            for i in 1:k-1
                t = cs[i] * H[i, k] + sn[i] * H[i+1, k]
                H[i+1, k] = -sn[i] * H[i, k] + cs[i] * H[i+1, k]
                H[i, k] = t
            end
            den = hypot(H[k, k], H[k+1, k])
            # G3: a lucky breakdown (both entries
            # zero) made `cs = H[k,k]/den` a NaN that propagated into every
            # later iterate; `fgmres_restarted` already guards this, the
            # non-flexible version did not.  Measured trigger: a diagonal system
            # with a cluster plus 5 tiny outliers returned rel = NaN before this
            # line and 1e-1 after it.  A healthy solve never has den == 0, so
            # nothing else changes.
            if den == 0.0
                # `H[1:k-1,1:k-1]` is still an upper triangular matrix with a
                # nonzero diagonal (every earlier step had `den != 0`), so the
                # correction is taken from the directions built so far instead
                # of dividing by zero.
                k_used = k - 1
                break
            end
            cs[k] = H[k, k] / den; sn[k] = H[k+1, k] / den
            H[k, k] = cs[k] * H[k, k] + sn[k] * H[k+1, k]
            H[k+1, k] = 0.0
            g[k+1] = -sn[k] * g[k]
            g[k] = cs[k] * g[k]
            k_used = k
            abs(g[k+1]) / nb < tol && break
        end
        # No usable Krylov direction at all (complete break-down at the first
        # step): the iterate cannot be improved, so do not spin on the budget.
        # Mirrors the same line in `fgmres_restarted`.
        k_used == 0 && break
        y = H[1:k_used, 1:k_used] \ g[1:k_used]
        dx = V[:, 1:k_used] * y
        x .+= precond === nothing ? dx : precond(dx)
        # G2: a full restart cycle that bought less
        # than a factor `stagnation` cannot reach `tol` in the budget that is
        # left, so stop instead of burning the rest of `maxit`.  The test uses
        # the Hessenberg estimate `|g[k+1]|/nb` (already computed), so the cost
        # is one division and one comparison per *cycle* (measured <0.01% of a
        # cycle).  `stagnation = 0` disables it, and that is the default, so
        # every other caller of this routine is bit for bit unchanged.
        if stagnation > 0.0 && k_used > 0 &&
           abs(g[k_used+1]) / nb > (beta / nb) / stagnation
            break
        end
    end
    return x, norm(b - applyA(x)) / nb, it_total
end

# --- saddle-solve FGMRES workspace -----------------------------------------
# Reusable workspace cache for the MG saddle FGMRES; it belongs with the
# generic FGMRES implementation above (moved verbatim from mg/saddle.jl).
const SEMQUAD_FGMRES_WORK = Ref{Any}(nothing)
const SEMQUAD_FGMRES_OUTER_WORK = Ref{Any}(nothing)

function _semquad_fgmres_work_from!(slot::Base.RefValue{Any}, n::Int, m::Int)::FGMRESWork
    w = slot[]
    if w isa FGMRESWork && size(w.V, 1) == n && size(w.V, 2) >= m + 1
        w.in_use[] || return w
        return FGMRESWork(n, m)
    end
    w_new = FGMRESWork(n, m)
    if !(w isa FGMRESWork && w.in_use[])
        slot[] = w_new
    end
    return w_new
end

"""
    _semquad_fgmres_work(n, m)

The reusable FGMRES workspace of the saddle solve, (re)allocated when the system
size `n` or the block width `m` changes.  A fresh `n x 100` workspace is ~100 MB
on the 1024-leaf blob tree and costs ~0.1 s of page faults per solve, so it is
kept across solves (see `FGMRESWork`).
"""
function _semquad_fgmres_work(n::Int, m::Int)
    return _semquad_fgmres_work_from!(current_context().fgmres_work, n, m)
end

function _semquad_fgmres_outer_work(n::Int, m::Int)
    return _semquad_fgmres_work_from!(current_context().fgmres_outer_work, n, m)
end
