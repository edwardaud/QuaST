# ---------------------------------------------------------------------------
# :cg -- CG preconditioned by the diagonal or by IC(0)
# ---------------------------------------------------------------------------
"""
    SemQuadS1CG(A; precond=:diag, tol=1e-2, maxit=50)

CG on `A` (the same `S1 + shift I` the factor is built from) to a *relative*
residual `tol`, preconditioned by `Diagonal(A)` (`precond=:diag`) or by an IC(0)
factor of `A` (`precond=:ichol`).  `iters` counts the CG iterations from the
first call on (zero it before a timed run); the tolerance sweep reports its
growth, which is the trade the approximate inner solve makes against the exact
one.
"""
mutable struct SemQuadS1CG
    A::SparseMatrixCSC{Float64,Int}
    precond::Symbol
    diag::Vector{Float64}
    icptr::Vector{Int}
    iccol::Vector{Int}
    icval::Vector{Float64}
    icdiag::Vector{Float64}
    icptrT::Vector{Int}
    icrowT::Vector{Int}
    icvalT::Vector{Float64}
    tol::Float64
    maxit::Int
    iters::Base.RefValue{Int}
    r::Vector{Float64}
    z::Vector{Float64}
    p::Vector{Float64}
    q::Vector{Float64}
end

"""Deterministic dot product (no BLAS, so the result does not depend on threads)."""
_semquad_s1_iters(S::SemQuadS1CG) = S.iters[]

@inline function _s1_dot(x::Vector{Float64}, y::Vector{Float64})
    s = 0.0
    @inbounds @simd for i in eachindex(x)
        s += x[i] * y[i]
    end
    return s
end

@inline function _s1_norm(x::Vector{Float64})
    return sqrt(_s1_dot(x, x))
end

"""IC(0) of `A`: `(ptr, col, val, diag)` of the incomplete factor and its transpose."""
function _s1_ic0(A::SparseMatrixCSC{Float64,Int})
    n = size(A, 1)
    cp = A.colptr; rv = A.rowval; av = nonzeros(A)
    # CSR of the strict lower triangle (ascending columns): entry `(r, c)` of
    # `A` with `r > c` lives in column `c` of the CSC and belongs to row `r`
    ptr = Vector{Int}(undef, n + 1)
    ptr[1] = 1
    cnt = zeros(Int, n)
    @inbounds for c in 1:n
        for p in cp[c]:(cp[c + 1] - 1)
            r = rv[p]
            r > c && (cnt[r] += 1)
        end
    end
    @inbounds for i in 1:n
        ptr[i + 1] = ptr[i] + cnt[i]
    end
    col = Vector{Int}(undef, ptr[n + 1] - 1)
    aval = Vector{Float64}(undef, ptr[n + 1] - 1)
    fillpos = copy(ptr)
    adiag = Vector{Float64}(undef, n)
    @inbounds for c in 1:n
        for p in cp[c]:(cp[c + 1] - 1)
            r = rv[p]
            if r == c
                adiag[c] = av[p]
            elseif r > c
                q = fillpos[r]
                col[q] = c
                aval[q] = av[p]
                fillpos[r] = q + 1
            end
        end
    end
    val = copy(aval)
    diag = Vector{Float64}(undef, n)
    w = zeros(Float64, n)
    mark = zeros(Int, n)
    @inbounds for i in 1:n
        d = adiag[i]
        for p in ptr[i]:(ptr[i + 1] - 1)
            j = col[p]
            s = aval[p]
            for q in ptr[j]:(ptr[j + 1] - 1)
                k = col[q]
                if mark[k] == i
                    s -= w[k] * val[q]
                end
            end
            v = s / diag[j]
            val[p] = v
            w[j] = v
            mark[j] = i
            d -= v * v
        end
        d > 0.0 || throw(ArgumentError("IC(0) of S1 broke down at row $i"))
        diag[i] = sqrt(d)
    end
    # transpose of the strictly-lower pattern (for the backward substitution)
    tptr = Vector{Int}(undef, n + 1)
    tptr[1] = 1
    tcnt = zeros(Int, n)
    @inbounds for i in 1:n, p in ptr[i]:(ptr[i + 1] - 1)
        tcnt[col[p]] += 1
    end
    @inbounds for i in 1:n
        tptr[i + 1] = tptr[i] + tcnt[i]
    end
    trow = Vector{Int}(undef, tptr[n + 1] - 1)
    tval = Vector{Float64}(undef, tptr[n + 1] - 1)
    fillpos = copy(tptr)
    @inbounds for i in 1:n, p in ptr[i]:(ptr[i + 1] - 1)
        j = col[p]
        q = fillpos[j]
        trow[q] = i
        tval[q] = val[p]
        fillpos[j] = q + 1
    end
    return ptr, col, val, diag, tptr, trow, tval
end

"""
    SemQuadS1CG(A; precond=:diag, tol=1e-2, maxit=50)
"""
function SemQuadS1CG(A::SparseMatrixCSC{Float64,Int};
                     precond::Symbol=:diag, tol::Float64=1.0e-2, maxit::Int=50)
    n = size(A, 1)
    precond in (:diag, :ichol) ||
        throw(ArgumentError("S1 CG preconditioner must be :diag or :ichol"))
    diag = Vector{Float64}(undef, n)
    @inbounds for i in 1:n
        diag[i] = A[i, i]
    end
    if precond === :ichol
        ptr, col, val, dg, tptr, trow, tval = _s1_ic0(A)
    else
        ptr = Int[]; col = Int[]; val = Float64[]; dg = Float64[]
        tptr = Int[]; trow = Int[]; tval = Float64[]
    end
    return SemQuadS1CG(A, precond, diag, ptr, col, val, dg, tptr, trow, tval,
                       tol, maxit, Ref(0), zeros(Float64, n), zeros(Float64, n),
                       zeros(Float64, n), zeros(Float64, n))
end

@inline function _s1_precond!(z::Vector{Float64}, S::SemQuadS1CG,
                              r::Vector{Float64})
    if S.precond === :diag
        dg = S.diag
        @inbounds @simd for i in eachindex(r)
            z[i] = r[i] / dg[i]
        end
    else
        ptr = S.icptr; col = S.iccol; val = S.icval; dg = S.icdiag
        n = length(r)
        @inbounds for i in 1:n
            s = r[i]
            for p in ptr[i]:(ptr[i + 1] - 1)
                s -= val[p] * z[col[p]]
            end
            z[i] = s / dg[i]
        end
        tptr = S.icptrT; trow = S.icrowT; tval = S.icvalT
        @inbounds for i in n:-1:1
            s = z[i]
            for p in tptr[i]:(tptr[i + 1] - 1)
                s -= tval[p] * z[trow[p]]
            end
            z[i] = s / dg[i]
        end
    end
    return nothing
end

function _semquad_s1_solve!(x::Vector{Float64}, S::SemQuadS1CG,
                            b::Vector{Float64})
    r = S.r; z = S.z; p = S.p; q = S.q
    fill!(x, 0.0)
    copyto!(r, b)
    nb = _s1_norm(b)
    nb == 0.0 && return x
    _s1_precond!(z, S, r)
    copyto!(p, z)
    rz = _s1_dot(r, z)
    tol = S.tol * nb
    for _ in 1:S.maxit
        mul!(q, S.A, p)
        pq = _s1_dot(p, q)
        pq == 0.0 && break
        al = rz / pq
        @inbounds @simd for i in eachindex(x)
            x[i] += al * p[i]
        end
        @inbounds @simd for i in eachindex(r)
            r[i] -= al * q[i]
        end
        S.iters[] += 1
        _s1_norm(r) <= tol && break
        _s1_precond!(z, S, r)
        rz2 = _s1_dot(r, z)
        be = rz2 / rz
        rz = rz2
        @inbounds @simd for i in eachindex(p)
            p[i] = z[i] + be * p[i]
        end
    end
    return x
end

