# ============================================================================
# S3 / MF-4: CG on the SPD velocity block + flexible outer GMRES
# ============================================================================

"""
    SemQuadCGWork(n)

Preallocated scratch for `semquad_mg_cg` (the inner velocity CG of MF-4), so the
outer FGMRES does not allocate a handful of length-`n` vectors per preconditioner
application.
"""
struct SemQuadCGWork
    z::Vector{Float64}
    r::Vector{Float64}
    p::Vector{Float64}
    Ap::Vector{Float64}
    w::Vector{Float64}
end

SemQuadCGWork(n::Int) = SemQuadCGWork(zeros(n), zeros(n), zeros(n), zeros(n),
                                      zeros(n))

"""
    semquad_mg_cg(applyK!, b, mg; tol=1.0e-2, maxit=10, work=SemQuadCGWork(length(b)))

Preconditioned conjugate gradients for the SPD reduced velocity block `K z = b`
with the multigrid hierarchy as the preconditioner: one `semquad_mg_apply`
(i.e. `mg.cycles` V-cycles) per CG iteration.  `applyK!` is the matrix-vector
product of `K` (`mul!` on `Kred`, or the matrix-free `semquad_apply_Kred!`).

This is the inner solver of MF-4: the outer FGMRES then sees a *much* better
velocity inverse than a fixed number of V-cycles (two V-cycles are only a ~2%
approximate inverse at p=4 L4), at the cost of a data-dependent iteration
count -- exactly why the outer Krylov method must be flexible.

Returns `(z, iters, relres)` with `z === work.z`.  It bails out (returning the
current iterate) if the preconditioner loses positivity or a search direction
becomes non-positive, so a non-SPD level operator cannot make the outer
iteration diverge silently.
"""
function semquad_mg_cg(applyK!::Function, b::Vector{Float64}, mg::SemQuadMG;
                       tol::Float64=1.0e-2, maxit::Int=10,
                       work::SemQuadCGWork=SemQuadCGWork(length(b)))
    n = length(b)
    z = work.z; r = work.r; p = work.p; Ap = work.Ap; w = work.w
    fill!(z, 0.0)
    copyto!(r, b)
    bn = norm(r)
    bn == 0.0 && return z, 0, 0.0
    rho = 0.0
    rel = 1.0
    it = 0
    for k in 1:maxit
        it = k
        semquad_mg_apply!(w, mg, r)
        rho_new = dot(r, w)
        if !(rho_new > 0.0) || !isfinite(rho_new)
            break                      # preconditioner lost positivity
        end
        if k == 1
            p .= w
        else
            beta = rho_new / rho
            @. p = w + beta * p
        end
        applyK!(Ap, p)
        den = dot(p, Ap)
        if !(den > 0.0) || !isfinite(den)
            break                      # search direction not an ascent direction
        end
        alpha = rho_new / den
        @. z += alpha * p
        @. r -= alpha * Ap
        rho = rho_new
        rel = norm(r) / bn
        rel <= tol && break
    end
    return z, it, rel
end


"""
    SemQuadGMRESWork(n, m)

Preallocated scratch for `semquad_mg_gmres` (right-preconditioned inner GMRES
for nonsymmetric velocity blocks such as `K + Kgeo` under `deviatoric=true`).
"""
struct SemQuadGMRESWork
    z::Vector{Float64}
    V::Matrix{Float64}
    Z::Matrix{Float64}
    w::Vector{Float64}
    H::Matrix{Float64}
    cs::Vector{Float64}
    sn::Vector{Float64}
    g::Vector{Float64}
    y::Vector{Float64}
end

SemQuadGMRESWork(n::Int, m::Int) = SemQuadGMRESWork(
    zeros(Float64, n),
    zeros(Float64, n, m + 1),
    zeros(Float64, n, m),
    zeros(Float64, n),
    zeros(Float64, m + 1, m),
    zeros(Float64, m),
    zeros(Float64, m),
    zeros(Float64, m + 1),
    zeros(Float64, m))

"""
    semquad_mg_gmres(applyK!, b, mg; tol=1.0e-2, maxit=10,
                     work=SemQuadGMRESWork(length(b), maxit))

Right-preconditioned flexible GMRES for a general (possibly nonsymmetric)
reduced velocity block `K z = b` preconditioned by the multigrid hierarchy
(`semquad_mg_apply!`).  Supports nonsymmetric `K + Kgeo` velocity blocks under
`deviatoric=true` where [`semquad_mg_cg`](@ref) cannot be applied.

Returns `(z, iters, relres)` with `z === work.z`.
"""
function semquad_mg_gmres(applyK!::Function, b::Vector{Float64}, mg::SemQuadMG;
                          tol::Float64=1.0e-2, maxit::Int=10,
                          work::SemQuadGMRESWork=SemQuadGMRESWork(length(b), max(maxit, 1)))
    n = length(b)
    m = min(maxit, size(work.Z, 2))
    z = work.z; V = work.V; Z = work.Z; w = work.w
    H = work.H; cs = work.cs; sn = work.sn; g = work.g; y = work.y
    fill!(z, 0.0)
    bn = norm(b)
    (bn == 0.0 || m <= 0) && return z, 0, 0.0
    inv_bn = 1.0 / bn
    @inbounds @simd for i in 1:n
        V[i, 1] = b[i] * inv_bn
    end
    fill!(g, 0.0)
    g[1] = bn
    k = 0
    rel = 1.0
    for j in 1:m
        @inbounds @simd for i in 1:n
            w[i] = V[i, j]
        end
        semquad_mg_apply!(z, mg, w)
        @inbounds @simd for i in 1:n
            Z[i, j] = z[i]
        end
        applyK!(w, z)
        wn0 = norm(w)
        # Modified Gram-Schmidt with selective reorthogonalization
        for i in 1:j
            vi = view(V, :, i)
            hij = dot(vi, w)
            H[i, j] = hij
            @inbounds @simd for r in 1:n
                w[r] -= hij * vi[r]
            end
        end
        hjp1 = norm(w)
        if hjp1 < 0.5 * wn0
            for i in 1:j
                vi = view(V, :, i)
                dh = dot(vi, w)
                H[i, j] += dh
                @inbounds @simd for r in 1:n
                    w[r] -= dh * vi[r]
                end
            end
            hjp1 = norm(w)
        end
        H[j + 1, j] = hjp1
        # Saad (2003) §6.5 / §9.4.1: V[:,1] = b/||b|| has unit norm, so Arnoldi
        # happy breakdown must be judged relative to ||K M^{-1} v_j|| = wn0,
        # never relative to ||b|| (which breaks scale invariance at large ||b||).
        h_tol = 1.0e-14 * wn0
        if hjp1 > h_tol && isfinite(hjp1)
            inv_h = 1.0 / hjp1
            @inbounds @simd for r in 1:n
                V[r, j + 1] = w[r] * inv_h
            end
        end
        @inbounds for i in 1:(j - 1)
            c = cs[i]; s = sn[i]
            t1 = c * H[i, j] + s * H[i + 1, j]
            t2 = -s * H[i, j] + c * H[i + 1, j]
            H[i, j] = t1
            H[i + 1, j] = t2
        end
        rr = hypot(H[j, j], H[j + 1, j])
        if rr <= 0.0 || !isfinite(rr)
            break
        end
        c = H[j, j] / rr
        s = H[j + 1, j] / rr
        cs[j] = c; sn[j] = s
        H[j, j] = rr; H[j + 1, j] = 0.0
        g_next = -s * g[j]
        g[j] = c * g[j]
        g[j + 1] = g_next
        k = j
        rel = abs(g[j + 1]) * inv_bn
        if rel <= tol || !(hjp1 > h_tol && isfinite(hjp1))
            break
        end
    end
    if k == 0
        fill!(z, 0.0)
        return z, 0, 1.0
    end
    # Upper-triangular back-substitution into y[1:k]
    @inbounds for i in k:-1:1
        s = g[i]
        for j in (i + 1):k
            s -= H[i, j] * y[j]
        end
        d = H[i, i]
        y[i] = abs(d) > 1.0e-30 ? (s / d) : 0.0
    end
    mul!(z, view(Z, :, 1:k), view(y, 1:k))
    return z, k, rel
end

mutable struct SemQuadSaddleWork
    nf::Int
    nfp::Int
    wA::Vector{Float64}
    wP::Vector{Float64}
    zc::Vector{Float64}
    rp::Vector{Float64}
    rp2::Vector{Float64}
    s1::Vector{Float64}
    s2::Vector{Float64}
    ku::Vector{Float64}
    vu::Vector{Float64}
    vp_buf::Vector{Float64}
    kpu::Vector{Float64}
    kpt::Vector{Float64}
    cgwork::Union{Nothing,SemQuadCGWork}
    gmreswork::Union{Nothing,SemQuadGMRESWork}
    in_use::Bool
end

function SemQuadSaddleWork(nf::Int, nfp::Int;
                           vel_solver::Symbol=:vcycle, vel_maxit::Int=10,
                           has_kp::Bool=false, has_kp_T::Bool=false)
    nftot = nf + nfp
    return SemQuadSaddleWork(
        nf, nfp,
        zeros(Float64, nftot), zeros(Float64, nftot),
        zeros(Float64, nf), zeros(Float64, nfp), zeros(Float64, nfp),
        zeros(Float64, nf), zeros(Float64, nf), zeros(Float64, nf),
        zeros(Float64, nf), zeros(Float64, nfp),
        has_kp ? zeros(Float64, nf) : Float64[],
        has_kp_T ? zeros(Float64, nfp) : Float64[],
        vel_solver === :cg ? SemQuadCGWork(nf) : nothing,
        vel_solver === :gmres ? SemQuadGMRESWork(nf, max(vel_maxit, 1)) : nothing,
        false)
end

const SEMQUAD_SADDLE_WORK = Ref{Any}(nothing)

function _semquad_saddle_work(nf::Int, nfp::Int, vel_solver::Symbol,
                              vel_maxit::Int, has_kp::Bool, has_kp_T::Bool)::SemQuadSaddleWork
    slot = current_context().saddle_work
    sw = slot[]
    if sw isa SemQuadSaddleWork && sw.nf == nf && sw.nfp == nfp && !sw.in_use
        if has_kp && length(sw.kpu) != nf
            sw.kpu = zeros(Float64, nf)
        end
        if has_kp_T && length(sw.kpt) != nfp
            sw.kpt = zeros(Float64, nfp)
        end
        if vel_solver === :cg && sw.cgwork === nothing
            sw.cgwork = SemQuadCGWork(nf)
        elseif vel_solver === :gmres &&
               (sw.gmreswork === nothing || size((sw.gmreswork::SemQuadGMRESWork).V, 2) < max(vel_maxit, 1) + 1)
            sw.gmreswork = SemQuadGMRESWork(nf, max(vel_maxit, 1))
        end
        return sw
    end
    sw_new = SemQuadSaddleWork(nf, nfp; vel_solver=vel_solver, vel_maxit=vel_maxit,
                               has_kp=has_kp, has_kp_T=has_kp_T)
    if !(sw isa SemQuadSaddleWork && sw.in_use)
        slot[] = sw_new
    end
    return sw_new
end

@noinline function _run_saddle_fgmres_guarded(sw::SemQuadSaddleWork, use_sw::Bool,
                                              applyA, b::Vector{Float64}, precond,
                                              tol::Float64, maxit::Int, restart::Int,
                                              wk::FGMRESWork, stagnation::Float64)
    if use_sw
        try
            return fgmres_restarted(applyA, b; precond=precond, tol=tol,
                                    maxit=maxit, restart=restart,
                                    work=wk, stagnation=stagnation)
        finally
            sw.in_use = false
        end
    end
    return fgmres_restarted(applyA, b; precond=precond, tol=tol,
                            maxit=maxit, restart=restart,
                            work=wk, stagnation=stagnation)
end

"""
    semquad_mg_saddle_solve(Kred, Bs, Bt, Fp, pscale, b, mg; tol, maxit, restart,
                            vel_solver, vel_tol, vel_maxit)

Solve the reduced saddle

    [Kred  Bt] [u]   [fr]
    [Bs    0 ] [p] = [gr]

with flexible GMRES (`fgmres_restarted`) and the block-triangular right
preconditioner

    P = [Khat  Bt]     Khat   = K^{-1} approximated by the multigrid hierarchy,
        [0    -Shat]   Shat^{-1} = pscale * Fp^{-1}

where `Fp` is either the pressure-block Cholesky factor of the mass/stiffness/LSC
mode or the three-factor w-BFBT `(kind=:bfbt, F1, S2)` named tuple.

`vel_solver=:vcycle` (default) uses `mg.cycles` V-cycles; `vel_solver=:cg` uses
inner CG (`semquad_mg_cg`) on SPD velocity blocks; `vel_solver=:gmres` uses
right-preconditioned inner GMRES (`semquad_mg_gmres`) for general or
nonsymmetric velocity blocks (e.g. `K + Kgeo` under `deviatoric=true`).

`applyKp` (optional) adds a matrix-free pressure-to-momentum block `Kp * p` to
row 1 (`[Kred  Bt + Kp; Bs  0]`); `applyKp_T` (optional) adds its exact transpose
`Kp' * u` to row 2 (`[Kred  Bt; Bs + Kp'  0]`) for matrix-free discrete adjoint
saddle solves.

The outer stopping criterion is the **true** reduced-saddle residual
(`fgmres_restarted`), never the preconditioned one.  Returns
`(sol, nit, relres, cgiters)`.
"""
function semquad_mg_saddle_solve(Kred::Union{Nothing,AbstractMatrix{Float64}},
                                 Bs::AbstractMatrix{Float64},
                                 Bt::AbstractMatrix{Float64},
                                 Fp, pscale::Float64, b::Vector{Float64},
                                 mg::SemQuadMG;
                                 tol::Float64=1.0e-10, maxit::Int=500,
                                 restart::Int=100, vel_solver::Symbol=:vcycle,
                                 vel_tol::Float64=1.0e-2, vel_maxit::Int=10,
                                 applyK::Union{Nothing,Function}=nothing,
                                 precond_applyK::Union{Nothing,Function}=nothing,
                                 applyKp::Union{Nothing,Function}=nothing,
                                 applyKp_T::Union{Nothing,Function}=nothing,
                                 work::Union{Nothing,FGMRESWork}=nothing,
                                 saddle_work::Union{Nothing,SemQuadSaddleWork}=nothing,
                                 stagnation::Float64=0.0)
    vel_solver in (:cg, :vcycle, :gmres) ||
        throw(ArgumentError("MG velocity solver must be :cg, :vcycle, or :gmres"))
    nf = size(Bs, 2)
    nfp = size(Bs, 1)
    nftot = nf + nfp
    length(b) == nftot || throw(ArgumentError(
        "MG saddle right-hand side has $(length(b)) entries, expected $nftot"))
    nf == size(mg.geo.Cus[end], 2) || throw(ArgumentError(
        "Kred has $nf rows but the MG fine level has $(size(mg.geo.Cus[end], 2)) rows"))
    # S3 stage C: the velocity operator is either the sparse `Kred` or, on the
    # fully matrix-free path, the leaf-local `Cu' K (Cu v)` apply.
    Kred === nothing && applyK === nothing &&
        throw(ArgumentError("semquad_mg_saddle_solve needs Kred or applyK"))
    applyK! = applyK === nothing ? (out, v) -> mul!(out, Kred, v) : applyK
    prec_applyK! = precond_applyK === nothing ? applyK! : precond_applyK
    cgiters = Ref(0)
    # Reused scratch: FGMRES copies the returned vectors into Z/W immediately,
    # so returning the same buffer every call is safe and keeps the outer
    # iteration allocation-free on the large levels.
    use_sw = saddle_work !== nothing && saddle_work.nf == nf &&
             saddle_work.nfp == nfp && !saddle_work.in_use
    sw = if use_sw
        sw_c = saddle_work::SemQuadSaddleWork
        sw_c.in_use = true
        applyKp !== nothing && length(sw_c.kpu) != nf && (sw_c.kpu = zeros(Float64, nf))
        applyKp_T !== nothing && length(sw_c.kpt) != nfp && (sw_c.kpt = zeros(Float64, nfp))
        vel_solver === :cg && sw_c.cgwork === nothing && (sw_c.cgwork = SemQuadCGWork(nf))
        if vel_solver === :gmres &&
           (sw_c.gmreswork === nothing || size((sw_c.gmreswork::SemQuadGMRESWork).V, 2) < max(vel_maxit, 1) + 1)
            sw_c.gmreswork = SemQuadGMRESWork(nf, max(vel_maxit, 1))
        end
        sw_c
    else
        SemQuadSaddleWork(nf, nfp; vel_solver=vel_solver, vel_maxit=vel_maxit,
                          has_kp=(applyKp !== nothing), has_kp_T=(applyKp_T !== nothing))
    end
    wA = sw.wA; wP = sw.wP; zc = sw.zc; rp = sw.rp; rp2 = sw.rp2
    s1 = sw.s1; s2 = sw.s2; ku = sw.ku; vu = sw.vu; vp_buf = sw.vp_buf
    kpu = sw.kpu; kpt = sw.kpt
    cgwork = sw.cgwork
    gmreswork = sw.gmreswork
    function applyA(v::Vector{Float64})
        copyto!(vu, 1, v, 1, nf)
        applyK!(ku, vu)
        copyto!(wA, 1, ku, 1, nf)
        copyto!(vp_buf, 1, v, nf + 1, nfp)
        mul!(s1, Bt, vp_buf)
        @inbounds @simd for i in 1:nf
            wA[i] += s1[i]
        end
        if applyKp !== nothing
            applyKp(kpu, vp_buf)
            @inbounds @simd for i in 1:nf
                wA[i] += kpu[i]
            end
        end
        mul!(view(wA, (nf + 1):nftot), Bs, vu)
        if applyKp_T !== nothing
            applyKp_T(kpt, vu)
            @inbounds @simd for i in 1:nfp
                wA[nf + i] += kpt[i]
            end
        end
        return wA
    end
    function precond(v::Vector{Float64})
        copyto!(vu, 1, v, 1, nf)
        if vel_solver === :cg
            _, nc, _ = semquad_mg_cg(prec_applyK!, vu, mg; tol=vel_tol,
                                     maxit=vel_maxit, work=cgwork::SemQuadCGWork)
            cgiters[] += nc
            copyto!(zc, (cgwork::SemQuadCGWork).z)
        elseif vel_solver === :gmres
            _, ng, _ = semquad_mg_gmres(prec_applyK!, vu, mg; tol=vel_tol,
                                        maxit=vel_maxit, work=gmreswork::SemQuadGMRESWork)
            cgiters[] += ng
            copyto!(zc, (gmreswork::SemQuadGMRESWork).z)
        else
            semquad_mg_apply!(zc, mg, vu)
        end
        copyto!(wP, 1, zc, 1, nf)
        mul!(rp2, Bs, zc)
        @inbounds @simd for i in 1:nfp
            rp[i] = v[nf + i] - rp2[i]
        end
        _semquad_pressure_block!(wP, rp, rp2, s1, s2, Fp, pscale, nf)
        return wP
    end
    wk = work === nothing ? _semquad_fgmres_work(nftot, min(restart, maxit)) : work
    sol, relres, nit = _run_saddle_fgmres_guarded(
        sw, use_sw, applyA, b, precond, tol, maxit, restart, wk, stagnation)
    return sol, nit, relres, cgiters[]
end

