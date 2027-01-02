# Logical & physical face-pair queries and caches on `Quadtree`.

"""Physical `(x0, y0, hx, hy)` of a leaf."""
function leaf_box(qt::Quadtree, leaf::NTuple{3,Int})
    l, ix, iy = leaf
    hx = leaf_hx(qt, l); hy = leaf_hy(qt, l)
    return (ix * hx, iy * hy, hx, hy)
end


"""
    face_pairs(qt)

Interior sub-faces of the balanced tree, each listed once.  The coarser leaf is
always `leafL` (`leafL[1] <= leafR[1]`); `dir` points from the coarse leaf to
the fine one, and the sub-face runs from `offset` to `offset+len` along the
face (y for x-faces, x for y-faces).  A 2:1 coarse face therefore appears as two
sub-faces, one per fine neighbor.

The list is cached per tree version (see `QuadFaceCache`): the indicator,
constraints and assembly all consume it for the same mesh, and it is a pure
function of the leaf set.  Callers must not mutate the returned vector.

This body is the **bounded-box** topology: its pair direction is decided from
physical face intervals, so a cross-seam pair of a `seam = :periodic` tree would
be silently dropped (the two sides are one period apart).  A periodic tree must
therefore go through [`face_pairs`](@ref)`(qt, geom)` /
[`face_pairs_logical`](@ref) (the mapped path); the accessor refuses instead of
serving an incomplete list.
"""
function face_pairs(qt::Quadtree)
    qt.seam === :none ||
        throw(ArgumentError("face_pairs(qt) is the bounded-box pair list and " *
                            "cannot describe a periodic seam (qt.seam = :$(qt.seam)): " *
                            "a cross-seam pair is one logical period apart, so the " *
                            "physical-interval test would drop it.  Use " *
                            "face_pairs(qt, geom) (or face_pairs_logical(qt)) " *
                            "on a periodic tree."))
    cached = qt.faces.pairs
    cached === nothing || return cached
    out = FacePair[]
    seen = Set{NTuple{7,Int}}()
    for leaf in sort(collect(qt.leaves)), d in 1:4
        id = _table_leaf_id!(qt, leaf)
        id == Int32(0) && continue
        tab = _table_ready!(qt, id)
        o, n = _face_slot(tab, id, d)
        dir = FACE_DIRS[d]
        @inbounds for k in 0:(n - 1)
            nb = tab.keys[tab.pool[o + k]]
            a, b = leaf, nb
            if a[1] > b[1]
                a, b = b, a
            elseif a[1] == b[1] && !(a < b)
                continue
            end
            hxA = leaf_hx(qt, a[1]); hyA = leaf_hy(qt, a[1])
            hxB = leaf_hx(qt, b[1]); hyB = leaf_hy(qt, b[1])
            xa = a[2] * hxA; ya = a[3] * hyA
            xb = b[2] * hxB; yb = b[3] * hyB
            dd = :none
            # the fine interval must be contained in the coarse face interval
            yin = yb >= ya - 1e-12 && yb + hyB <= ya + hyA + 1e-12
            xin = xb >= xa - 1e-12 && xb + hxB <= xa + hxA + 1e-12
            if abs(xb - (xa + hxA)) < 1e-12 && yin
                dd = :xplus
            elseif abs(xa - (xb + hxB)) < 1e-12 && yin
                dd = :xminus
            elseif abs(yb - (ya + hyA)) < 1e-12 && xin
                dd = :yplus
            elseif abs(ya - (yb + hyB)) < 1e-12 && xin
                dd = :yminus
            end
            dd === :none && continue
            is_x = (dd === :xplus || dd === :xminus)
            off = is_x ? yb : xb
            flen = is_x ? hyB : hxB
            key = (a[1], a[2], a[3], b[1], b[2], b[3], dd === :xplus ? 1 : dd === :xminus ? 2 : dd === :yplus ? 3 : 4)
            key in seen && continue
            push!(seen, key)
            push!(out, (leafL=a, leafR=b, dir=dd, offset=off, len=flen))
        end
    end
    qt.faces.pairs = out
    return out
end

"""
    face_pairs_logical(qt)

Interior sub-faces of the balanced tree rebuilt **from the neighbour table**
with index arithmetic only (GEOM_DESIGN §1.5(b)/§4.4): this is the topology the
mapped path uses.  It returns the same [`FacePair`](@ref) list as
[`face_pairs`](@ref) — same pairs, same order, same `dir` — but it never tests a
physical interval: the direction comes from the leaf indices (`b[2] > a[2]` is
`:xplus`, etc.) and the containment is guaranteed by the flat neighbour table.
Because the pair order follows `sort(collect(qt.leaves))` and the table's
increasing-coordinate neighbour order, it equals the historical list exactly on
a box with equal logical and physical units.

`offset` and `len` are **logical** face coordinates here (the fine leaf's start
and extent in `S`/`T`, in `[0,1]`); the historical `face_pairs` stores physical
ones.  The two agree on a square-leaf single-root unit box; a mapped geometry
passes the physical face point/measure to its kernels instead of using these
(the annulus stage).  The current consumers (indicator, constraints, assembly)
read only `leafL`, `leafR` and `dir`, so no caller depends on the units.

Cut 5 caches the list per `(leaf-set fingerprint, layout)` in
[`LOGICAL_FACE_PAIR_CACHE`](@ref); the mapped constraints and every mapped
assembly reuse it, so the warm mapped path does not rebuild it (the cut-2 record
measured that rebuild at ~1.5 MB per call at 1024 leaves).  The key carries no
geometry because the list is topology, not metric.  **Stage 0.5c1** adds the
tree's `seam` flag to the key: a periodic tree has extra cross-seam pairs on the
same leaf set, so a periodic and a bounded tree must never share an entry.

On a `seam = :periodic` tree the two `y` direction tests are **circular**: the
angular index arithmetic is modulo the fine level's column count, so the coarse
last column and the fine first column (and the reverse) are neighbours.  The
`x` tests stay exact as before.  A wrapped pair keeps the same meaning of
`offset`/`len` (the fine leaf's own logical start and extent), which for the
wrapped side is the `T = 0` side of the sector.
"""
@inline function _flip_dir(dir::Symbol)
    dir === :xplus && return :xminus
    dir === :xminus && return :xplus
    dir === :yplus && return :yminus
    return :yplus
end

"""
    LOGICAL_FACE_PAIR_CACHE

Per-tree cache of [`face_pairs_logical`](@ref) (cut 5): the logical pair list is
a pure function of the leaf set, the base cells and (stage 0.5c1) the tree's
`seam` topology — it must not see the geometry
(GEOM_DESIGN §2.1 rule 4) — so it is keyed by the leaf-set fingerprint, the
layout and the seam, and a geometry change never invalidates it (there is
nothing geometric to invalidate).  Same read-only contract as the box
`face_pairs` cache: callers must not mutate the returned vector.

Invalidation rule: a new key is a new leaf set/layout/seam; entries are never
mutated; `empty!(LOGICAL_FACE_PAIR_CACHE)` is the only clearing operation.
"""
const LOGICAL_FACE_PAIR_CACHE = Dict{Any,Vector{FacePair}}()

"""Cache key of one logical face-pair list: leaf set + layout + seam topology."""
function _logical_face_pair_key(qt::Quadtree)
    return (_leafset_hash(qt.leaves), length(qt.leaves), qt.nx0, qt.ny0,
            qt.Lx, qt.seam)
end

"""
    face_pairs_logical(qt::Quadtree) -> Vector{FacePair}

Return the cached interior face-pair list of `qt` computed purely from logical
quadtree neighbour indices (supporting periodic seams and mapped geometries
without testing physical coordinate intervals).  Used by
`face_pairs(qt, geom)` for all non-box geometries.
"""
function face_pairs_logical(qt::Quadtree)
    ctx = current_context()
    key = _logical_face_pair_key(qt)
    cached = lock(ctx.logical_face_lock) do
        get(ctx.logical_face_pair_cache, key, nothing)
    end
    cached === nothing || return cached
    out = _build_face_pairs_logical(qt)
    lock(ctx.logical_face_lock) do
        ctx.logical_face_pair_cache[key] = out
    end
    return out
end

function _build_face_pairs_logical(qt::Quadtree)
    periodic_y = qt.seam === :periodic
    periodic_x = qt.seam === :periodic_x
    out = FacePair[]
    seen = Set{NTuple{7,Int}}()
    for leaf in sort(collect(qt.leaves)), d in 1:4
        id = _table_leaf_id!(qt, leaf)
        id == Int32(0) && continue
        tab = _table_ready!(qt, id)
        o, n = _face_slot(tab, id, d)
        dir = FACE_DIRS[d]
        @inbounds for k in 0:(n - 1)
            nb = tab.keys[tab.pool[o + k]]
            a, b = leaf, nb
            if a[1] > b[1]
                a, b = b, a
            elseif a[1] == b[1] && !(a < b)
                continue
            end
            ddir = a === leaf ? dir : _flip_dir(dir)
            # The direction must agree with the leaf *intervals*: compare the
            # coarse interval (scaled to the fine leaf's index units) with the
            # fine one.  Same level is the sh == 0 case.  No floating point.
            # On a periodic tree the closed direction tests are circular.
            la = a[1]
            lb = b[1]
            sh = lb - la
            sh >= 0 || continue
            if ddir === :xplus || ddir === :xminus
                if periodic_x
                    nside_x = qt.nx0 * (1 << lb)
                    if ddir === :xplus
                        (b[2] == mod((a[2] + 1) << sh, nside_x)) || continue
                    else
                        (mod(b[2] + 1 - mod(a[2] << sh, nside_x), nside_x) == 0) ||
                            continue
                    end
                elseif ddir === :xplus
                    (b[2] == (a[2] + 1) << sh) || continue
                else
                    ((b[2] + 1) == (a[2] << sh)) || continue
                end
                b[3] >= (a[3] << sh) && b[3] + 1 <= ((a[3] + 1) << sh) || continue
            elseif periodic_y
                nside_r = qt.ny0 * (1 << lb)
                # cross-face test: circular in the closed y direction
                if ddir === :yplus
                    (b[3] == mod((a[3] + 1) << sh, nside_r)) || continue
                else
                    (mod(b[3] + 1 - mod(a[3] << sh, nside_r), nside_r) == 0) ||
                        continue
                end
                # along-face extent: x is bounded, so the historical test holds
                b[2] >= (a[2] << sh) && b[2] + 1 <= ((a[2] + 1) << sh) || continue
            elseif ddir === :yplus
                (b[3] == (a[3] + 1) << sh) || continue
                b[2] >= (a[2] << sh) && b[2] + 1 <= ((a[2] + 1) << sh) || continue
            else
                ((b[3] + 1) == (a[3] << sh)) || continue
                b[2] >= (a[2] << sh) && b[2] + 1 <= ((a[2] + 1) << sh) || continue
            end
            if ddir === :xplus || ddir === :xminus
                len = 1.0 / (qt.ny0 * (1 << lb))
                off = b[3] * len
            else
                len = 1.0 / (qt.nx0 * (1 << lb))
                off = b[2] * len
            end
            key = (a[1], a[2], a[3], b[1], b[2], b[3],
                   ddir === :xplus ? 1 : ddir === :xminus ? 2 :
                   ddir === :yplus ? 3 : 4)
            key in seen && continue
            push!(seen, key)
            push!(out, (leafL=a, leafR=b, dir=ddir, offset=off, len=len))
        end
    end
    return out
end


