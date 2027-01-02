# Production multigrid diagonal and affine-constraint helpers (split from stokes/solve.jl).
"""
    _semquad_diag_full!(d, op, etav)

Diagonal of the **unconstrained** matrix-free velocity stiffness: a scatter-add
of the leaf-local element diagonals
`Kloc_xx[k,k] = sum_q w eta (a2 gx_k^2 + gz_k^2)` (and the mirror for `z`).  It
costs `O(nq^2 n^2)` per leaf once, i.e. the same as a single apply, and is what
lets the matrix-free multigrid build a Jacobi diagonal without any sparse `K`
(MF-3).  The deviatoric `-2/3 div(u) div(v)` term does not touch the diagonal.
"""
function _semquad_diag_full!(d::Vector{Float64}, op::SemQuadKOp,
                             etav::AbstractVector{Float64})
    n = op.n; nq = op.nq; N = op.N
    phi = op.phi; dphi = op.dphi; gl_w = op.gl_w; ids = op.ids
    a2 = op.deviatoric ? 4.0 / 3.0 : 2.0
    dlocx = zeros(Float64, n * n)
    dlocz = zeros(Float64, n * n)
    fill!(d, 0.0)
    nq2 = nq * nq
    @inbounds for li in 1:op.nleaf
        ihx = op.ihx[li]; ihy = op.ihy[li]; wf = op.wfac[li]
        fill!(dlocx, 0.0); fill!(dlocz, 0.0)
        k = (li - 1) * nq2
        for qy in 1:nq, qx in 1:nq
            k += 1
            cw = wf * gl_w[qx] * gl_w[qy] * etav[k]
            for j in 1:n, i in 1:n
                gx = dphi[i, qx] * ihx * phi[j, qy]
                gz = phi[i, qx] * dphi[j, qy] * ihy
                idx = (j - 1) * n + i
                dlocx[idx] += cw * (a2 * gx * gx + gz * gz)
                dlocz[idx] += cw * (a2 * gz * gz + gx * gx)
            end
        end
        for idx in 1:(n * n)
            g = ids[idx, li]
            d[g] += dlocx[idx]
            d[N + g] += dlocz[idx]
        end
    end
    return d
end

"""
    _semquad_diag_full!(d, op::SemQuadKOpMapped, etav)

Cut-5 mapped counterpart of the unconstrained matrix-free Jacobi diagonal.  The
element diagonal is the same `dloc_x[k] = sum_q W (a2 gx_k^2 + gz_k^2)` /
`dloc_z[k] = sum_q W (a2 gz_k^2 + gx_k^2)` with `W = detJ*gl_w*gl_w*eta` and the
physical basis gradient from the cached `J^{-T}` chain rule; the scatter-add and
its order are the box body's.  Used by the mapped MG hierarchy (G271 (e)); it
must equal `diag` of the mapped sparse `K` to round-off.
"""
function _semquad_diag_full!(d::Vector{Float64}, op::SemQuadKOpMapped,
                             etav::AbstractVector{Float64})
    n = op.n; nq = op.nq; N = op.N
    phi = op.phi; dphi = op.dphi; gl_w = op.gl_w; ids = op.ids
    detJ = op.detJ
    j11v = op.j11; j12v = op.j12; j21v = op.j21; j22v = op.j22
    xqv = op.xq
    axisym = op.axisym
    a2 = op.deviatoric ? 4.0 / 3.0 : 2.0
    c2 = op.deviatoric ? 2.0 / 3.0 : 0.0
    dlocx = zeros(Float64, n * n)
    dlocz = zeros(Float64, n * n)
    fill!(d, 0.0)
    nq2 = nq * nq
    @inbounds for li in 1:op.nleaf
        fill!(dlocx, 0.0); fill!(dlocz, 0.0)
        k = (li - 1) * nq2
        for qy in 1:nq, qx in 1:nq
            k += 1
            cw = detJ[k] * gl_w[qx] * gl_w[qy] * etav[k]
            j11 = j11v[k]; j12 = j12v[k]; j21 = j21v[k]; j22 = j22v[k]
            invR = axisym ? (1.0 / xqv[k]) : 0.0
            for j in 1:n, i in 1:n
                dxi = dphi[i, qx] * phi[j, qy]
                deta = phi[i, qx] * dphi[j, qy]
                gx = dxi * j11 + deta * j12
                gz = dxi * j21 + deta * j22
                idx = (j - 1) * n + i
                if axisym
                    prk = phi[i, qx] * phi[j, qy] * invR
                    dlocx[idx] += cw * (a2 * gx * gx + gz * gz +
                                        a2 * prk * prk - 2.0 * c2 * gx * prk)
                else
                    dlocx[idx] += cw * (a2 * gx * gx + gz * gz)
                end
                dlocz[idx] += cw * (a2 * gz * gz + gx * gx)
            end
        end
        for idx in 1:(n * n)
            g = ids[idx, li]
            d[g] += dlocx[idx]
            d[N + g] += dlocz[idx]
        end
    end
    return d
end

"""
    _semquad_diag_reduced(op, Cu, etav; mode::Symbol=:constrained)

Jacobi diagonal of the matrix-free *reduced* level operator `Cu' * K * Cu`.

`mode=:constrained` (the default) is the **exact** reduced diagonal
`diag(Cu' K Cu)`, computed without ever
forming `K` or the product: for every leaf, the constraint rows of its local
dofs give a dense `m x ncol` matrix `W` (`m = 2 n^2` local dofs, `ncol` the
reduced columns that touch the leaf, including the free-row identity entries),
and the leaf contributes `diag(W' K_e W)`.  Summing over leaves is exactly the
diagonal of the assembled product because `K = sum_e K_e` and each `K_e` has no
cross-leaf entries.  Cost is one dense `2n^2 x 2n^2` element matrix per leaf
(the assembler's local block), i.e. a few V-cycle applies' worth of leaf work
once per hierarchy build (measured 0.098 s for all eight levels of the 8188-leaf
production tree).

`mode=:lumped` is the historical `Cu' * diag(K)` approximation (the standard
lumped diagonal), kept for A/B only.  On a hanging-node tree it is *not*
`diag(Cu' K Cu)`: the Lagrange interpolation weights are negative, a hanging row
can cancel to <= 0, and the positivity clip below then makes that row a `1e12`
amplifier in the damped-Jacobi smoother (measured: one V-cycle maps
`||b|| = 1e3` to `||z|| = 1.6e170` on the production tree).
"""
function _semquad_diag_reduced(op::AbstractSemQuadKOp,
                               Cu::SparseMatrixCSC{Float64,Int},
                               etav::AbstractVector{Float64};
                               mode::Symbol=:constrained)
    mode in (:constrained, :lumped) ||
        throw(ArgumentError("MG Jacobi diagonal mode must be :constrained or " *
                            ":lumped (got :$mode)"))
    d = if mode === :lumped || !_semquad_diag_has_hanging(Cu)
        # `:lumped` is the historical path; on a conforming tree `Cu` only
        # selects free rows, so `Cu' * diag(K)` *is* `diag(Cu' K Cu)` and the
        # old arithmetic is kept bit for bit.
        _semquad_diag_reduced_lumped(op, Cu, etav)
    else
        _semquad_diag_reduced_constrained(op, Cu, etav)
    end
    # A constrained diagonal is positive up to round-off; the clip is a guard,
    # not a modelling choice (on the production tree it is never active).
    dmax = maximum(d)
    dmax > 0.0 || throw(ArgumentError("matrix-free Jacobi diagonal is not positive"))
    @inbounds for i in eachindex(d)
        d[i] = max(d[i], 1.0e-12 * dmax)
    end
    return d
end

"""
    _semquad_diag_has_hanging(Cu) -> Bool

`Cu` has a hanging-node (interpolation) row iff it is not a pure row selector:
a conforming `Cu` stores exactly one `1.0` per reduced column and nothing else,
so `nnz(Cu) == size(Cu, 2) && all(isone, nonzeros(Cu))` identifies it exactly
(`semquad_constraints` never emits a one-term hanging row: such a node would
coincide with a coarse node and is skipped).
"""
@inline function _semquad_diag_has_hanging(Cu::SparseMatrixCSC{Float64,Int})
    vals = nonzeros(Cu)
    return !(length(vals) == size(Cu, 2) && all(isone, vals))
end

"""
    _semquad_diag_reduced_lumped(op, Cu, etav)

Historical (defective on hanging rows) `Cu' * diag(K)` diagonal of the reduced
matrix-free operator.  Kept only as the `mode=:lumped` A/B reference of
`_semquad_diag_reduced`.
"""
function _semquad_diag_reduced_lumped(op::AbstractSemQuadKOp,
                                      Cu::SparseMatrixCSC{Float64,Int},
                                      etav::AbstractVector{Float64})
    dfull = zeros(Float64, 2 * op.N)
    _semquad_diag_full!(dfull, op, etav)
    return Vector{Float64}(transpose(Cu) * dfull)
end

"""
    _semquad_leaf_stiffness!(Kloc, op, etav, li, gx, gz)

The `2n^2 x 2n^2` element stiffness of leaf `li`, accumulated exactly like the
assembler's local block in `_semquad_assemble_block!` (same quadrature points,
weights and expression trees).  `gx`/`gz` are length-`n^2` scratch vectors.
"""
function _semquad_leaf_stiffness!(Kloc::Matrix{Float64}, op::SemQuadKOp,
                                  etav::AbstractVector{Float64}, li::Int,
                                  gx::Vector{Float64}, gz::Vector{Float64})
    n = op.n; nq = op.nq; nv = n * n
    phi = op.phi; dphi = op.dphi; gl_w = op.gl_w
    a2 = op.deviatoric ? 4.0 / 3.0 : 2.0
    ihx = op.ihx[li]; ihy = op.ihy[li]; wf = op.wfac[li]
    fill!(Kloc, 0.0)
    k = (li - 1) * nq * nq
    @inbounds for qy in 1:nq, qx in 1:nq
        k += 1
        w = wf * gl_w[qx] * gl_w[qy]
        etaq = etav[k]
        for j in 1:n, i in 1:n
            kk = (j - 1) * n + i
            gx[kk] = dphi[i, qx] * phi[j, qy] * ihx
            gz[kk] = phi[i, qx] * dphi[j, qy] * ihy
        end
        if op.deviatoric
            for l in 1:nv
                xl = gx[l]; zl = gz[l]
                @simd for kk in 1:nv
                    Kloc[kk, l] += etaq * (a2 * gx[kk] * xl + gz[kk] * zl) * w
                    Kloc[kk, nv + l] += etaq * (gz[kk] * xl -
                                                (2.0 / 3.0) * gx[kk] * zl) * w
                    Kloc[nv + kk, l] += etaq * (gx[kk] * zl -
                                                (2.0 / 3.0) * gz[kk] * xl) * w
                    Kloc[nv + kk, nv + l] += etaq * (a2 * gz[kk] * zl +
                                                     gx[kk] * xl) * w
                end
            end
        else
            for l in 1:nv
                xl = gx[l]; zl = gz[l]
                @simd for kk in 1:nv
                    Kloc[kk, l] += etaq * (a2 * gx[kk] * xl + gz[kk] * zl) * w
                    Kloc[kk, nv + l] += etaq * (gz[kk] * xl) * w
                    Kloc[nv + kk, l] += etaq * (gx[kk] * zl) * w
                    Kloc[nv + kk, nv + l] += etaq * (a2 * gz[kk] * zl +
                                                     gx[kk] * xl) * w
                end
            end
        end
    end
    return Kloc
end

"""
    _semquad_leaf_stiffness!(Kloc, op::SemQuadKOpMapped, etav, li, gx, gz)

Cut-5 mapped counterpart of the `2n^2 x 2n^2` element stiffness: the same
accumulation tree as the box body with `w = detJ*gl_w*gl_w` and the physical
gradients from the cached `J^{-T}` chain rule.  Consumed by the exact reduced
diagonal and by the dense coarsest operator of a mapped matrix-free hierarchy;
G271 (e) pins it against the mapped sparse `K`.
"""
function _semquad_leaf_stiffness!(Kloc::Matrix{Float64},
                                  op::SemQuadKOpMapped,
                                  etav::AbstractVector{Float64}, li::Int,
                                  gx::Vector{Float64}, gz::Vector{Float64})
    n = op.n; nq = op.nq; nv = n * n
    phi = op.phi; dphi = op.dphi; gl_w = op.gl_w
    detJ = op.detJ
    j11v = op.j11; j12v = op.j12; j21v = op.j21; j22v = op.j22
    xqv = op.xq
    axisym = op.axisym
    a2 = op.deviatoric ? 4.0 / 3.0 : 2.0
    phir = axisym ? Vector{Float64}(undef, nv) : Float64[]
    fill!(Kloc, 0.0)
    k = (li - 1) * nq * nq
    @inbounds for qy in 1:nq, qx in 1:nq
        k += 1
        w = detJ[k] * gl_w[qx] * gl_w[qy]
        etaq = etav[k]
        j11 = j11v[k]; j12 = j12v[k]; j21 = j21v[k]; j22 = j22v[k]
        invR = axisym ? (1.0 / xqv[k]) : 0.0
        for j in 1:n, i in 1:n
            kk = (j - 1) * n + i
            dxi = dphi[i, qx] * phi[j, qy]
            deta = phi[i, qx] * dphi[j, qy]
            gx[kk] = dxi * j11 + deta * j12
            gz[kk] = dxi * j21 + deta * j22
            axisym && (phir[kk] = phi[i, qx] * phi[j, qy] * invR)
        end
        if axisym
            if op.deviatoric
                c2 = 2.0 / 3.0
                for l in 1:nv
                    xl = gx[l]; zl = gz[l]; pl = phir[l]
                    @simd for kk in 1:nv
                        xk = gx[kk]; zk = gz[kk]; pk = phir[kk]
                        Kloc[kk, l] += etaq * (a2 * xk * xl + zk * zl +
                                               a2 * pk * pl - c2 * (xk * pl + pk * xl)) * w
                        Kloc[kk, nv + l] += etaq * (zk * xl - c2 * (xk + pk) * zl) * w
                        Kloc[nv + kk, l] += etaq * (xk * zl - c2 * zk * (xl + pl)) * w
                        Kloc[nv + kk, nv + l] += etaq * (a2 * zk * zl + xk * xl) * w
                    end
                end
            else
                for l in 1:nv
                    xl = gx[l]; zl = gz[l]; pl = phir[l]
                    @simd for kk in 1:nv
                        Kloc[kk, l] += etaq * (a2 * gx[kk] * xl + gz[kk] * zl +
                                               2.0 * phir[kk] * pl) * w
                        Kloc[kk, nv + l] += etaq * (gz[kk] * xl) * w
                        Kloc[nv + kk, l] += etaq * (gx[kk] * zl) * w
                        Kloc[nv + kk, nv + l] += etaq * (a2 * gz[kk] * zl +
                                                         gx[kk] * xl) * w
                    end
                end
            end
        elseif op.deviatoric
            for l in 1:nv
                xl = gx[l]; zl = gz[l]
                @simd for kk in 1:nv
                    Kloc[kk, l] += etaq * (a2 * gx[kk] * xl + gz[kk] * zl) * w
                    Kloc[kk, nv + l] += etaq * (gz[kk] * xl -
                                                (2.0 / 3.0) * gx[kk] * zl) * w
                    Kloc[nv + kk, l] += etaq * (gx[kk] * zl -
                                                (2.0 / 3.0) * gz[kk] * xl) * w
                    Kloc[nv + kk, nv + l] += etaq * (a2 * gz[kk] * zl +
                                                     gx[kk] * xl) * w
                end
            end
        else
            for l in 1:nv
                xl = gx[l]; zl = gz[l]
                @simd for kk in 1:nv
                    Kloc[kk, l] += etaq * (a2 * gx[kk] * xl + gz[kk] * zl) * w
                    Kloc[kk, nv + l] += etaq * (gz[kk] * xl) * w
                    Kloc[nv + kk, l] += etaq * (gx[kk] * zl) * w
                    Kloc[nv + kk, nv + l] += etaq * (a2 * gz[kk] * zl +
                                                     gx[kk] * xl) * w
                end
            end
        end
    end
    return Kloc
end

"""
    _semquad_diag_reduced_constrained(op, Cu, etav)

Exact `diag(Cu' K Cu)` of the matrix-free reduced velocity operator; see
`_semquad_diag_reduced`.  The reduced columns of a leaf are read from
`transpose(Cu)` (column `g` = the constraint row of full dof `g`), so no
`K`-matrix and no `Cu' K Cu` product is ever formed.
"""
function _semquad_diag_reduced_constrained(op::AbstractSemQuadKOp,
                                           Cu::SparseMatrixCSC{Float64,Int},
                                           etav::AbstractVector{Float64})
    n = op.n; nq = op.nq; N = op.N
    nv = n * n; m = 2 * nv
    nf = size(Cu, 2)
    d = zeros(Float64, nf)
    Ct = SparseMatrixCSC{Float64,Int}(sparse(transpose(Cu)))
    # Per-leaf scratch.  Every local dof contributes at most `p+1` columns
    # (one for a free row, `p+1` for a hanging row), so `(p+2)*m` bounds `ncol`.
    bound = (op.p + 2) * m
    colidx = Vector{Int}(undef, bound)
    Wmat = zeros(Float64, m, bound)
    Kmat = zeros(Float64, m, bound)
    Kloc = zeros(Float64, m, m)
    gx = zeros(Float64, nv)
    gz = zeros(Float64, nv)
    stamp = zeros(Int32, nf)
    slot = zeros(Int32, nf)
    ids = op.ids
    @inbounds for li in 1:op.nleaf
        sid = Int32(li)
        # Reduced columns that this leaf can contribute to.
        ncol = 0
        for a in 1:m
            g = a <= nv ? ids[a, li] : N + ids[a - nv, li]
            for k in nzrange(Ct, g)
                w = Ct.nzval[k]
                w == 0.0 && continue
                i = Ct.rowval[k]
                if stamp[i] != sid
                    stamp[i] = sid
                    ncol += 1
                    colidx[ncol] = i
                    slot[i] = Int32(ncol)
                end
            end
        end
        ncol == 0 && continue
        fill!(Wmat, 0.0)
        for a in 1:m
            g = a <= nv ? ids[a, li] : N + ids[a - nv, li]
            for k in nzrange(Ct, g)
                w = Ct.nzval[k]
                w == 0.0 && continue
                Wmat[a, slot[Ct.rowval[k]]] = w
            end
        end
        _semquad_leaf_stiffness!(Kloc, op, etav, li, gx, gz)
        WC = view(Wmat, :, 1:ncol)
        KC = view(Kmat, :, 1:ncol)
        mul!(KC, Kloc, WC)
        for j in 1:ncol
            s = 0.0
            for a in 1:m
                s += Wmat[a, j] * Kmat[a, j]
            end
            d[colidx[j]] += s
        end
    end
    return d
end

"""
    _semquad_dense_operator(mfops, mfetas, mfwork, Cus, lev, nf)

Materialise the (tiny) coarsest level operator by applying the matrix-free
operator to the unit vectors.  Used by the fully matrix-free hierarchy (MF-3)
in place of the sparse `A[1]`: the coarsest tree has only the base leaves, so
`nf` is `O(100)` and this costs less than one fine-level V-cycle.
"""
function _semquad_dense_operator!(A::Matrix{Float64}, op::AbstractSemQuadKOp,
                                  Cu::SparseMatrixCSC{Float64,Int},
                                  etav::AbstractVector{Float64},
                                  work::SemQuadKWork)
    nf = size(A, 1)
    e = zeros(Float64, nf)
    y = zeros(Float64, nf)
    @inbounds for i in 1:nf
        fill!(e, 0.0)
        e[i] = 1.0
        _semquad_apply_Kred!(y, op, Cu, etav, e, work)
        for j in 1:nf
            A[j, i] = y[j]
        end
    end
    @inbounds for j in 1:nf, i in 1:nf
        A[i, j] = 0.5 * (A[i, j] + A[j, i])
    end
    return A
end

"""
    _semquad_sparse_operator(op, Cu, etav) -> SparseMatrixCSC{Float64,Int}

Assemble the sparse reduced velocity operator `Cu' * K * Cu` directly from a
level's matrix-free operator `op` and quadrature-point viscosity vector `etav`
using `_semquad_leaf_stiffness!`.  Used by the matrix-free MG coarsest solve
when `geo.coarse_direct` is active or `size(Cu, 2) > _MG_DENSE_COARSE_MAX_DOFS`,
avoiding both `O(nf^2)` dense materialisation (`V6-P0-02`) and redundant
`solve_semquad_stokes_var` assembly/validation.
"""
function _semquad_sparse_operator(op::T,
                                  Cu::SparseMatrixCSC{Float64,Int},
                                  etav::AbstractVector{Float64})::SparseMatrixCSC{Float64,Int} where {T<:AbstractSemQuadKOp}
    n = op.n
    nv = n * n
    m = 2 * nv
    N = op.N
    N2 = 2 * N
    nf = size(Cu, 2)
    ids = op.ids
    Kloc = zeros(Float64, m, m)
    gx = zeros(Float64, nv)
    gz = zeros(Float64, nv)
    # Fast path when `Cu` is a pure unit column selector (conforming box):
    # assemble directly into reduced `(nf x nf)` without `Kfull` or `Cu' K Cu`.
    unit_sel = (nnz(Cu) == nf)
    full_to_red = unit_sel ? zeros(Int, N2) : Int[]
    if unit_sel
        rv = rowvals(Cu)
        nz = nonzeros(Cu)
        @inbounds for col in 1:nf
            rng = nzrange(Cu, col)
            if length(rng) != 1
                unit_sel = false
                break
            end
            idx = first(rng)
            r = rv[idx]
            if nz[idx] != 1.0 || full_to_red[r] != 0
                unit_sel = false
                break
            end
            full_to_red[r] = col
        end
    end
    if unit_sel
        est = op.nleaf * m * m
        I = Int[]; J = Int[]; V = Float64[]
        sizehint!(I, est); sizehint!(J, est); sizehint!(V, est)
        loc_r = Vector{Int}(undef, m)
        @inbounds for li in 1:op.nleaf
            _semquad_leaf_stiffness!(Kloc, op, etav, li, gx, gz)
            for a in 1:nv
                g = ids[a, li]
                loc_r[a] = full_to_red[g]
                loc_r[nv + a] = full_to_red[N + g]
            end
            for b in 1:m
                rb = loc_r[b]
                rb == 0 && continue
                for a in 1:m
                    ra = loc_r[a]
                    ra == 0 && continue
                    v = Kloc[a, b]
                    (a == b || v != 0.0) || continue
                    push!(I, ra); push!(J, rb); push!(V, v)
                end
            end
        end
        return SparseMatrixCSC{Float64,Int}(sparse(I, J, V, nf, nf))
    end
    # General path (hanging nodes, mapped free-slip wall rotations, periodic seams)
    ntrip = op.nleaf * m * m
    I = Vector{Int}(undef, ntrip)
    J = Vector{Int}(undef, ntrip)
    V = Vector{Float64}(undef, ntrip)
    loc_g = Vector{Int}(undef, m)
    pos = 0
    @inbounds for li in 1:op.nleaf
        _semquad_leaf_stiffness!(Kloc, op, etav, li, gx, gz)
        for a in 1:nv
            g = ids[a, li]
            loc_g[a] = g
            loc_g[nv + a] = N + g
        end
        for b in 1:m
            gb = loc_g[b]
            for a in 1:m
                pos += 1
                I[pos] = loc_g[a]
                J[pos] = gb
                V[pos] = Kloc[a, b]
            end
        end
    end
    Kfull = sparse(I, J, V, N2, N2)
    return SparseMatrixCSC{Float64,Int}(sparse(Cu' * Kfull * Cu))
end

