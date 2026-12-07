# ---------------------------------------------------------------------------
# :level -- level-scheduled sparse triangular solves over the same factor
# ---------------------------------------------------------------------------
"""
    SemQuadS1Level

The same `F1` factor, applied by two level-scheduled sparse triangular solves.

`L` (from `sparse(F1.L)`, the permuted factor `P S1 P' = L L'`) is renumbered
twice -- once in forward-*row* dependency order and once in backward-*column*
dependency order -- so the rows of one level are a contiguous range in both
orderings.  The solve then sweeps the levels in order; rows inside a level are
independent by construction.

A level runs as one [`SemQuadParRegion`](@ref) phase only when its work pays for
the barrier (`minwork`); otherwise it runs on the calling task with no
synchronisation, which is what most levels need (on `F`: 90 % of the forward
levels and 55 % of the backward ones are narrower than 8 rows).
"""
mutable struct SemQuadS1Level
    n::Int
    fperm::Vector{Int}       # forward position  -> original dof index
    bperm::Vector{Int}       # backward position -> original dof index
    fbmap::Vector{Int}       # backward position -> forward position
    fptr::Vector{Int}        # CSR of the strict lower triangle, forward order
    fcol::Vector{Int}
    fval::Vector{Float64}
    bptr::Vector{Int}        # the same in backward order (columns of L as rows)
    brow::Vector{Int}
    bval::Vector{Float64}
    fdiag::Vector{Float64}
    bdiag::Vector{Float64}
    frows::Vector{NTuple{2,Int}}   # (first,last) row range of each forward level
    fwork::Vector{Int}             # and its nonzero count
    brows::Vector{NTuple{2,Int}}   # the same for the backward levels
    bwork::Vector{Int}
    minwork::Int
    chunkwork::Int
    region::Any              # SemQuadParRegion, or nothing at one thread
    y::Vector{Float64}       # scratch, length n (forward result)
    z::Vector{Float64}       # scratch, length n (backward result)
    iters::Base.RefValue{Int}
end

_semquad_s1_iters(S::SemQuadS1Level) = S.iters[]

"""Forward row-dependency levels of a CSC lower factor."""
function _s1_row_levels(L::SparseMatrixCSC, n::Int)
    rv = L.rowval; cp = L.colptr
    lev = zeros(Int, n); cnt = zeros(Int, n)
    @inbounds for j in 1:n
        lj = lev[j]
        for p in cp[j]:(cp[j + 1] - 1)
            i = rv[p]
            i == j && continue
            cnt[i] += 1
            lev[i] = ifelse(lev[i] > lj, lev[i], lj + 1)
        end
    end
    return lev .+ 1, cnt
end

"""Backward column-dependency levels of a CSC lower factor."""
function _s1_col_levels(L::SparseMatrixCSC, n::Int)
    rv = L.rowval; cp = L.colptr
    lev = zeros(Int, n); cnt = zeros(Int, n)
    @inbounds for i in n:-1:1
        l = 0; c = 0
        for p in cp[i]:(cp[i + 1] - 1)
            j = rv[p]
            j == i && continue
            c += 1
            l = ifelse(lev[j] > l, lev[j], l)
        end
        lev[i] = l + 1
        cnt[i] = c
    end
    return lev, cnt
end

"""Contiguous row ranges of each level in `order`, and each level's nnz work."""
function _s1_level_ranges(lev, order::Vector{Int}, cnt::Vector{Int})
    nl = maximum(lev)
    lo = fill(length(order) + 1, nl)
    hi = zeros(Int, nl)
    work = zeros(Int, nl)
    @inbounds for pos in 1:length(order)
        l = lev[order[pos]]
        lo[l] = min(lo[l], pos)
        hi[l] = max(hi[l], pos)
        work[l] += cnt[order[pos]]
    end
    rows = NTuple{2,Int}[]
    wk = Int[]
    for l in 1:nl
        hi[l] >= lo[l] || continue
        push!(rows, (lo[l], hi[l]))
        push!(wk, work[l])
    end
    return rows, wk
end

"""
    SemQuadS1Level(F1, S1s; nthreads=1, minwork=3000, chunkwork=600)

Build the level schedule of `F1` (the two renumberings and the two CSR copies).
`minwork` is the nonzero count a level must reach before it is worth a region
phase; `chunkwork` is the nnz per chunk handed to one worker.
"""
function SemQuadS1Level(F1, S1s::SparseMatrixCSC{Float64,Int};
                        nthreads::Int=1, minwork::Int=0, chunkwork::Int=0)
    n = size(S1s, 1)
    L = sparse(F1.L)                     # permuted lower factor, CSC
    rv = L.rowval; nz = nonzeros(L); cp = L.colptr
    p = Vector{Int}(F1.p)                # Julia's CHOLMOD `p` is already 1-based
    flev, fcnt = _s1_row_levels(L, n)
    blev, bcnt = _s1_col_levels(L, n)
    forder = sortperm(flev)              # stable: a level keeps ascending order
    border = sortperm(blev)
    finv = invperm(forder)
    binv = invperm(border)
    # --- forward: CSR of the strict lower triangle, forward order ----------
    fptr = Vector{Int}(undef, n + 1)
    fptr[1] = 1
    @inbounds for l in 1:n
        fptr[l + 1] = fptr[l] + fcnt[forder[l]]
    end
    fcol = Vector{Int}(undef, fptr[n + 1] - 1)
    fval = Vector{Float64}(undef, fptr[n + 1] - 1)
    fdiag = Vector{Float64}(undef, n)
    pos = copy(fptr)
    @inbounds for i in 1:n
        for pp in cp[i]:(cp[i + 1] - 1)
            j = rv[pp]
            if j == i
                fdiag[finv[i]] = nz[pp]
                continue
            end
            r = finv[j]                  # L[j, i] belongs to row j
            q = pos[r]
            fcol[q] = finv[i]
            fval[q] = nz[pp]
            pos[r] = q + 1
        end
    end
    # --- backward: rows of L' are columns of L, in backward order ----------
    bptr = Vector{Int}(undef, n + 1)
    bptr[1] = 1
    @inbounds for l in 1:n
        bptr[l + 1] = bptr[l] + bcnt[border[l]]
    end
    brow = Vector{Int}(undef, bptr[n + 1] - 1)
    bval = Vector{Float64}(undef, bptr[n + 1] - 1)
    bdiag = Vector{Float64}(undef, n)
    @inbounds for l in 1:n
        o = border[l]
        q = bptr[l]
        for pp in cp[o]:(cp[o + 1] - 1)
            j = rv[pp]
            if j == o
                bdiag[l] = nz[pp]
                continue
            end
            brow[q] = binv[j]
            bval[q] = nz[pp]
            q += 1
        end
    end
    frows, fwork = _s1_level_ranges(flev, forder, fcnt)
    brows, bwork = _s1_level_ranges(blev, border, bcnt)
    fbmap = Vector{Int}(undef, n)
    @inbounds for l in 1:n
        fbmap[l] = finv[border[l]]
    end
    mw = minwork > 0 ? minwork : 3000
    cw = chunkwork > 0 ? chunkwork : 600
    region = nthreads > 1 ? SemQuadParRegion(nthreads) : nothing
    return SemQuadS1Level(n, p[forder], p[border], fbmap, fptr, fcol, fval, bptr,
                          brow, bval, fdiag, bdiag, frows, fwork, brows, bwork,
                          mw, cw, region, zeros(Float64, n), zeros(Float64, n),
                          Ref(0))
end

@inline function _s1_fwd_rows!(y::Vector{Float64}, S::SemQuadS1Level, lo::Int,
                               hi::Int)
    fptr = S.fptr; fcol = S.fcol; fval = S.fval; dg = S.fdiag
    @inbounds for l in lo:hi
        s = y[l]
        for p in fptr[l]:(fptr[l + 1] - 1)
            s -= fval[p] * y[fcol[p]]
        end
        y[l] = s / dg[l]
    end
    return nothing
end

@inline function _s1_bwd_rows!(x::Vector{Float64}, S::SemQuadS1Level, lo::Int,
                               hi::Int)
    bptr = S.bptr; brow = S.brow; bval = S.bval; dg = S.bdiag
    @inbounds for l in lo:hi
        s = x[l]
        for p in bptr[l]:(bptr[l + 1] - 1)
            s -= bval[p] * x[brow[p]]
        end
        x[l] = s / dg[l]
    end
    return nothing
end

@inline function _s1_fwd_chunk!(y, S, lo, hi, c, nc)
    q = cld(hi - lo + 1, nc)
    a = lo + (c - 1) * q
    b = min(hi, a + q - 1)
    a <= b && _s1_fwd_rows!(y, S, a, b)
    return nothing
end

@inline function _s1_bwd_chunk!(x, S, lo, hi, c, nc)
    q = cld(hi - lo + 1, nc)
    a = lo + (c - 1) * q
    b = min(hi, a + q - 1)
    a <= b && _s1_bwd_rows!(x, S, a, b)
    return nothing
end

"""One forward level: serial on the calling task, or one region phase."""
@inline function _s1_fwd_level!(y, S, lo, hi, work)
    r = S.region
    if r === nothing || work < S.minwork
        _s1_fwd_rows!(y, S, lo, hi)
        return nothing
    end
    nc = clamp(div(work, S.chunkwork), 1, r.nt)
    if nc <= 1
        _s1_fwd_rows!(y, S, lo, hi)
    else
        _semquad_phase!(r, (c, w) -> _s1_fwd_chunk!(y, S, lo, hi, c, nc), nc)
    end
    return nothing
end

"""One backward level: serial on the calling task, or one region phase."""
@inline function _s1_bwd_level!(x, S, lo, hi, work)
    r = S.region
    if r === nothing || work < S.minwork
        _s1_bwd_rows!(x, S, lo, hi)
        return nothing
    end
    nc = clamp(div(work, S.chunkwork), 1, r.nt)
    if nc <= 1
        _s1_bwd_rows!(x, S, lo, hi)
    else
        _semquad_phase!(r, (c, w) -> _s1_bwd_chunk!(x, S, lo, hi, c, nc), nc)
    end
    return nothing
end

"""
    _semquad_s1_solve!(x, S::SemQuadS1Level, b)

`x = S1 \\ b` by level-scheduled forward/backward substitution over the stored
factor.  `x` must not alias `b`.

The whole solve runs as one [`SemQuadParRegion`](@ref) body (one fork/join per
solve, not per level); only levels whose work pays for the barrier are published
as phases, the rest run on the calling task with no synchronisation.
"""
function _semquad_s1_solve!(x::Vector{Float64}, S::SemQuadS1Level,
                            b::Vector{Float64})
    if S.region === nothing
        _s1_sweep!(x, S, b)
    else
        _semquad_region_run!(S.region) do
            _s1_sweep!(x, S, b)
        end
    end
    S.iters[] += 1
    return x
end

function _s1_sweep!(x::Vector{Float64}, S::SemQuadS1Level, b::Vector{Float64})
    n = S.n
    y = S.y; z = S.z
    fp = S.fperm; bp = S.bperm
    @inbounds for l in 1:n
        y[l] = b[fp[l]]
    end
    @inbounds for l in 1:length(S.frows)
        lo, hi = S.frows[l]
        _s1_fwd_level!(y, S, lo, hi, S.fwork[l])
    end
    fb = S.fbmap
    @inbounds for l in 1:n
        z[l] = y[fb[l]]
    end
    @inbounds for l in 1:length(S.brows)
        lo, hi = S.brows[l]
        _s1_bwd_level!(z, S, lo, hi, S.bwork[l])
    end
    @inbounds for l in 1:n
        x[bp[l]] = z[l]
    end
    return nothing
end

