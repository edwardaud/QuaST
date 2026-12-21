# MG transfer construction: coarse-tree copies/layers, hierarchy trees, free
# rows and the box/mapped prolongation matrices.  Moved verbatim from
# hierarchy.jl; hierarchy.jl now holds the data model and V-cycle configuration.
# The dead `_semquad_uniform_level` helper (no callers) is deleted.
"""
    _mg_copy_tree(qt)

An independent copy of `qt` (the leaves set is copied, so merging does not touch
the input tree).  The copy carries the tree's `seam` topology (stage 0.5c1): a
coarse level of a ring hierarchy must stay a ring, or its hanging-node
constraints carry no cross-seam rows and the prolongation/restriction between
the levels would be non-periodic.
"""
function _mg_copy_tree(qt::Quadtree)
    qc = Quadtree(qt.maxlevel; Lx=qt.Lx, cells_x=qt.nx0, cells_y=qt.ny0,
                  seam=qt.seam)
    empty!(qc.leaves)          # the constructor seeds the level-0 base leaves
    for lf in qt.leaves
        push!(qc.leaves, lf)
    end
    _invalidate_faces!(qc)     # the leaves were replaced wholesale
    return qc
end

"""
    _mg_coarsen_layer!(qc)

One *layer* of coarsening, in place: merge complete 2x2 sibling quartets at the
deepest level that has any, then `balance!`, and stop.  Returns `false` (with
`qc` unchanged) when nothing merged, i.e. the hierarchy has bottomed out.
`balance!` may re-refine a merged leaf, but only into its four original
children, so every coarse leaf remains a union of input leaves -- that is what
makes the nodal prolongation exact.
"""
function _mg_coarsen_layer!(qc::Quadtree)
    levels = sort(unique(lf[1] for lf in qc.leaves); rev=true)
    merged = false
    for l in levels
        l == 0 && continue
        for lf in sort(collect(qc.leaves))
            lf in qc.leaves || continue
            lf[1] == l || continue
            coarsen!(qc, lf) && (merged = true)
        end
        merged && break
    end
    merged || return false
    balance!(qc)
    max_face_level_jump(qc) <= 1 ||
        error("MG coarsening produced a tree that is not 2:1-balanced")
    return true
end

"""
    _mg_coarsen_tree(qt; layers=1, factor=1.0)

Coarsen one hierarchy step: `layers` merge+balance layers, and then further
layers while the leaf count has not yet dropped by `factor` (a step never does
fewer than `layers` layers).  Merging exactly one layer per step is the
historical rule (`layers=1, factor=1.0`); on a graded AMR tree one layer near
the fine end coarsens by only ~1.7x, which leaves a barely-coarser level that
costs almost as much as the fine one -- `factor=2.0` merges exactly those extra
layers, while remaining a bitwise no-op on uniform and wall-graded trees (one
layer there already coarsens by 4x / 2.2x).

Returns a tree with no more leaves than `qt`; equality means the hierarchy has
bottomed out.
"""
function _mg_coarsen_tree(qt::Quadtree; layers::Int=1, factor::Float64=1.0)
    layers >= 1 || throw(ArgumentError("MG coarsening needs layers >= 1"))
    (factor >= 1.0 && isfinite(factor)) ||
        throw(ArgumentError("MG coarsening factor must be >= 1"))
    qc = _mg_copy_tree(qt)
    n0 = length(qc.leaves)
    done = 0
    while done < layers || (factor > 1.0 && length(qc.leaves) * factor > n0)
        _mg_coarsen_layer!(qc) || break
        done += 1
    end
    return qc
end

"""
    _mg_hierarchy_trees(qt; layers=1, factor=1.0)

Coarsest-first list of trees obtained by repeated `_mg_coarsen_tree`.  The last
element is `qt` itself.  A uniform tree reduces to the same base leaves in
`maxlevel` steps; a graded tree usually reaches the base in fewer.

With the historical `layers=1, factor=1.0` a uniform 2^k tree gets `k+1` levels
and a graded AMR tree one level per tree layer; `factor=2.0` additionally skips
hierarchy steps that would coarsen by less than 2x.
"""
function _mg_hierarchy_trees(qt::Quadtree; layers::Int=1, factor::Float64=1.0)
    # Defensive copy of the finest tree so cached `SemQuadMGGeom.qts[end]` is
    # never mutated in place by subsequent caller AMR operations.
    q = _mg_copy_tree(qt)
    trees = Quadtree[q]
    for _ in 1:(qt.maxlevel + 2)
        qc = _mg_coarsen_tree(q; layers=layers, factor=factor)
        length(qc.leaves) < length(q.leaves) || break
        pushfirst!(trees, qc)   # trees is coarse-first
        q = qc
        length(q.leaves) == qt.nx0 * qt.ny0 && break
    end
    return trees
end

"""
    _mg_free_rows(Cu, N)

Rows of the affine constraint matrix `Cu` (full -> free) that are free: a free
row has exactly one stored entry, equal to 1.  Hanging-node rows are linear
combinations and `_affine_constraint` skips a constrained node that coincides
with a coarse node, so a single 1 identifies free rows unambiguously.
"""
function _mg_free_rows(Cu::SparseMatrixCSC{Float64,Int}, N::Int)
    nf = size(Cu, 2)
    nf == 0 && return Int[]
    row_nnz = zeros(Int, N)
    row_col = zeros(Int, N)
    row_val = zeros(Float64, N)
    rv = rowvals(Cu)
    nz = nonzeros(Cu)
    @inbounds for col in 1:nf
        for ptr in nzrange(Cu, col)
            r = rv[ptr]
            row_nnz[r] += 1
            row_col[r] = col
            row_val[r] = nz[ptr]
        end
    end
    # Per-column singleton unit rows.  On curved `:free` walls at 3pi/4 and
    # 7pi/4 (`n_x = -n_y`), both the free row and the eliminated partner row
    # have a single `+1.0` entry in the same column; `_affine_constraint` builds
    # `free` strictly ascending, so neighboring unique columns disambiguate them.
    cands = [Int[] for _ in 1:nf]
    @inbounds for i in 1:N
        if row_nnz[i] == 1 && abs(row_val[i] - 1.0) <= 1.0e-14
            push!(cands[row_col[i]], i)
        end
    end
    free = zeros(Int, nf)
    @inbounds for col in 1:nf
        cs = cands[col]
        if length(cs) == 1
            free[col] = cs[1]
        elseif isempty(cs)
            throw(ArgumentError("_mg_free_rows: column $col of Cu has no unit " *
                                "singleton row; pass `fine_free` explicitly"))
        end
    end
    @inbounds for col in 1:nf
        free[col] != 0 && continue
        lo = 0
        for j in (col - 1):-1:1
            if free[j] != 0
                lo = free[j]
                break
            end
        end
        hi = N + 1
        for j in (col + 1):nf
            if free[j] != 0
                hi = free[j]
                break
            end
        end
        cs = cands[col]
        picked = 0
        for r in cs
            if lo < r < hi
                picked = r
                break
            end
        end
        free[col] = picked != 0 ? picked : cs[1]
    end
    return free
end

"""
    _mg_prolongation_full(fine::SemQuad, coarse::SemQuad, p)

Nodal interpolation `Pfull` (2*Nfine x 2*Ncoarse) from the coarse Q_p velocity
space to the fine one.  Every fine GLL node lies in exactly one coarse leaf
(the coarse tree is a coarsening of the fine one), so evaluating the coarse
tensor-product basis there is exact.  Both velocity components share the same
scalar matrix.

Cut 5 dispatches on the geometry: the box body is the historical expression
(physical fine coordinates, physical→reference inversion of the coarse leaf,
bitwise unchanged); a mapped geometry uses **logical** coordinates
(GEOM_DESIGN §2.1 rule 4 / §6.5): the fine node's global logical position comes
from `global_logical` (leaf index + GLL index, never a physical position), the
coarse leaf is located by the O(maxlevel) logical descent, and the coarse
reference abscissa from `leaf_ref`.  The weights are therefore the same 1-D GLL
interpolation weights on every geometry — the map is a global diffeomorphism, so
the coarse/fine logical nesting is unchanged — which is what keeps the coarse
spaces nested and the V-cycle correct on a curved mesh.
"""
function _mg_prolongation_full(fine::SemQuad, coarse::SemQuad, p::Int)
    return (fine.geom isa CartesianBox && fine.geom.seam === :none) ?
           _mg_prolongation_full_box(fine, coarse, p) :
           _mg_prolongation_full_mapped(fine.geom, fine, coarse, p)
end

# Historical box body, verbatim.
function _mg_prolongation_full_box(fine::SemQuad, coarse::SemQuad, p::Int)
    n = p + 1
    rule = gll_rule(p)
    leaves_c = Set(coarse.leaves)
    Nf = fine.N
    Nc = coarse.N
    I = Int[]; J = Int[]; V = Float64[]
    sizehint!(I, 4 * Nf * n * n)
    sizehint!(J, 4 * Nf * n * n)
    sizehint!(V, 4 * Nf * n * n)
    for g in 1:Nf
        x, y = fine.coords[g]
        lf = _semquad_leaf_at(coarse, x, y, leaves_c)
        hx = leaf_hx(coarse, lf[1]); hy = leaf_hy(coarse, lf[1])
        x0 = lf[2] * hx; y0 = lf[3] * hy
        xi = 2.0 * (x - x0) / hx - 1.0
        eta = 2.0 * (y - y0) / hy - 1.0
        Lx, _ = lagrange_eval(rule, xi)
        Ly, _ = lagrange_eval(rule, eta)
        cids = coarse.elem[lf]
        for j in 1:n, i in 1:n
            w = Lx[i] * Ly[j]
            w == 0.0 && continue
            c = cids[(j - 1) * n + i]
            push!(I, g); push!(J, c); push!(V, w)
            push!(I, Nf + g); push!(J, Nc + c); push!(V, w)
        end
    end
    return sparse(I, J, V, 2 * Nf, 2 * Nc)
end

# Mapped body: logical positions only (no physical coordinate is read, so a
# curved face is located by construction, GEOM_DESIGN §6.5).  A node shared by
# several fine leaves must contribute its row **once**: the box body iterates the
# global node list, so it has no duplicates; this body iterates leaf-local nodes,
# so it masks already-emitted rows (a duplicate row is summed by `sparse`, which
# would multiply the interpolation weight of every shared node — the first
# implementation did exactly that and the V-cycle diverged, G271 (d)).
function _mg_prolongation_full_mapped(g::AbstractGeometry, fine::SemQuad,
                                      coarse::SemQuad, p::Int)
    n = p + 1
    rule = gll_rule(p)
    leaves_c = Set(coarse.leaves)
    Nf = fine.N
    Nc = coarse.N
    I = Int[]; J = Int[]; V = Float64[]
    sizehint!(I, 4 * Nf * n * n)
    sizehint!(J, 4 * Nf * n * n)
    sizehint!(V, 4 * Nf * n * n)
    seen = falses(Nf)
    for it in eachindex(fine.leaves)
        lf = fine.leaves[it]
        uids = fine.elem[lf]
        for j in 1:n, i in 1:n
            gid = uids[(j - 1) * n + i]
            seen[gid] && continue
            seen[gid] = true
            S, T = global_logical(fine, lf, rule.nodes[i], rule.nodes[j])
            lc = locate_leaf_logical(coarse, S, T, leaves_c)
            xi, eta = leaf_ref(coarse, lc, S, T)
            Lx, _ = lagrange_eval(rule, xi)
            Ly, _ = lagrange_eval(rule, eta)
            cids = coarse.elem[lc]
            for jj in 1:n, ii in 1:n
                w = Lx[ii] * Ly[jj]
                w == 0.0 && continue
                c = cids[(jj - 1) * n + ii]
                push!(I, gid); push!(J, c); push!(V, w)
                push!(I, Nf + gid); push!(J, Nc + c); push!(V, w)
            end
        end
    end
    return sparse(I, J, V, 2 * Nf, 2 * Nc)
end

# Stage R5 (P1-14): Reduced MG prolongation with exact orthogonal tangential
# projection on oblique curved `:free` walls.  For an oblique curved free-slip
# node where `u_elim = alpha * u_free` (unique 1-entry row in `f_Cu`), raw
# componentwise slicing `Pfull[free_rows, :]` mixes `O(h_coarse^2)` normal
# curvature error into the tangent amplitude.  Multiplying on the left by the
# single-node orthogonal projector `R_proj` (rows `(1, alpha) / (1 + alpha^2)`
# on `(free, elim)`) satisfies `R_proj * f_Cu == I` identically and projects
# every curved-wall interpolated velocity orthogonally onto `(v . tau) tau`.
# Bit-exact fast path `Pfull[f_free_rows, :] * c_Cu` whenever no oblique
# `:free` wall row exists (all CartesianBox, rigid, and axis-aligned solves).
function _mg_prolongation_reduced(Pfull::SparseMatrixCSC{Float64,Int},
                                  f_Cu::SparseMatrixCSC{Float64,Int},
                                  f_free_rows::Vector{Int},
                                  c_Cu::SparseMatrixCSC{Float64,Int})
    nfull = size(f_Cu, 1)
    nf_cu = size(f_Cu, 2)
    nf = length(f_free_rows)
    nf == nf_cu || throw(ArgumentError(
        "_mg_prolongation_reduced: length(f_free_rows) ($nf) != size(f_Cu, 2) ($nf_cu)"))
    iseven(nfull) || throw(ArgumentError(
        "_mg_prolongation_reduced: size(f_Cu, 1) ($nfull) must be even"))
    size(Pfull, 1) == nfull && size(Pfull, 2) == size(c_Cu, 1) ||
        throw(ArgumentError("_mg_prolongation_reduced: Pfull size $(size(Pfull)) " *
                            "incompatible with f_Cu ($nfull) and c_Cu ($(size(c_Cu, 1)))"))
    @inbounds for k in 1:nf
        1 <= f_free_rows[k] <= nfull ||
            throw(ArgumentError("_mg_prolongation_reduced: f_free_rows[$k] = " *
                                "$(f_free_rows[k]) out of 1:$nfull"))
    end
    Nf = nfull >> 1
    row_nnz = zeros(Int, nfull)
    row_col = zeros(Int, nfull)
    row_val = zeros(Float64, nfull)
    rv = rowvals(f_Cu)
    nz = nonzeros(f_Cu)
    @inbounds for col in 1:nf_cu
        for ptr in nzrange(f_Cu, col)
            r = rv[ptr]
            row_nnz[r] += 1
            row_col[r] = col
            row_val[r] = nz[ptr]
        end
    end
    has_oblique = false
    @inbounds for k in 1:nf
        r = f_free_rows[k]
        rp = r <= Nf ? (r + Nf) : (r - Nf)
        if row_nnz[rp] == 1 && row_col[rp] == k && row_val[rp] != 0.0
            has_oblique = true
            break
        end
    end
    has_oblique || return Pfull[f_free_rows, :] * c_Cu
    I = Int[]; J = Int[]; V = Float64[]
    sizehint!(I, 2 * nf); sizehint!(J, 2 * nf); sizehint!(V, 2 * nf)
    @inbounds for k in 1:nf
        r = f_free_rows[k]
        rp = r <= Nf ? (r + Nf) : (r - Nf)
        if row_nnz[rp] == 1 && row_col[rp] == k && row_val[rp] != 0.0
            a = row_val[rp]
            inv1a2 = 1.0 / (1.0 + a * a)
            push!(I, k); push!(J, r); push!(V, inv1a2)
            push!(I, k); push!(J, rp); push!(V, a * inv1a2)
        else
            push!(I, k); push!(J, r); push!(V, 1.0)
        end
    end
    R_proj = sparse(I, J, V, nf, nfull)
    return (R_proj * Pfull) * c_Cu
end
