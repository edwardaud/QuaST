# ---------------------------------------------------------------------------
# 6b. The metric / curvature / face cache (stage 0 cut 5, GEOM_DESIGN §2.5)
# ---------------------------------------------------------------------------
#
# The mapped path evaluates the map and the Jacobian at every leaf/quadrature
# point.  Doing that inside every assembly, energy step, diagnostic and matrix-
# free apply is what made every mapped call allocate a fresh `MappedLeafMetric`
# per leaf (measured +1.9 MB per assembly at 1024 leaves, cut-2/cut-3 records).
# This section caches those tables so a **warm** mapped assembly or apply only
# reads precomputed arrays and allocates nothing of its own.
#
# The key is exactly the design's `(geometry identity, tree identity/hash, p,
# nq)`:
#
#   * `geometry_stamp(g)` — a 64-bit deterministic stamp of the canonical
#     identity (`geometry_identity` hashed through the raw Float64 bits of every
#     shape parameter plus a type tag).  An equal geometry gives an equal stamp;
#     a changed parameter gives a different stamp, so a box and an annulus can
#     never share an entry (the collision class GEOM_DESIGN §8 risk 5 warns
#     about);
#   * `_leafset_hash(leaves)` — the order-independent splitmix64 leaf-set
#     fingerprint the MG caches already use (the same function, one definition);
#   * `nleaf`, `nx0`, `ny0`, `Lx` — the layout, because the leaf hash alone does
#     not say how a `(level, ix, iy)` maps to a logical position;
#   * `p`, `nq` — the polynomial degree and the quadrature-rule size.  `p` is
#     redundant for the *leaf metric* itself (only `nq` enters the rule) but it
#     is in the key as the design specifies and it keeps the entries of two
#     spaces that share a rule size separate rather than aliased.
#
# **Invalidation rule.**  An entry is a pure function of its key and is never
# invalidated: a geometry change, a leaf-set change, a layout change or a
# different rule is a *new key*, so a stale hit is impossible.  There is no
# manual invalidation on the production path (an AMR cycle changes the tree and
# therefore the key).  The only supported clearing operation is
# [`empty_semquad_geometry_cache!`](@ref), for memory management in long
# processes and for gates that want a cold build; the caches grow with the
# number of distinct (geometry, tree) pairs a process sees, which is bounded by
# the tree trajectory.  A future time-dependent (ALE) map must add its state
# version to the stamp — that is the only way an entry could go stale.
#
# The three tables are lazy slots on one entry, so a caller pays only for what
# it uses (a face-only wall loop does not build a volume table, and the entropy
# viscosity's curvature does not build face tables).
#
# The box path never touches any of this: it has its own seven-scalar
# `BoxLeafMetric` methods, which stay the historical expressions.
#
# `SemQuad` is included after this file, so the degree is read generically from
# the layout object (`SemQuad.p`/`Quadtree` has none) at a cache *miss* only.

"""
    geometry_stamp(g::AbstractGeometry) -> UInt64

Deterministic 64-bit stamp of the geometry's canonical identity: a type tag and
the raw bit pattern of every shape parameter.  Equal geometries (same kind, same
`Float64` parameters) give equal stamps; any changed parameter changes the
stamp.  This is the geometry identity every cut-5 cache key carries (the metric
cache, `SEMQUAD_KOP_CACHE`, `SEMQUAD_MG_CACHE`, `SemQuadMGLevelKey` and
`_saddle_key`).  It is a hash, not the identity string, because it must not
allocate on a cache lookup; a 64-bit collision is the same accepted risk as
every other Julia hash key in this code base.
"""
function geometry_stamp(g::CartesianBox)
    g.seam === :none && return hash((UInt8(1), reinterpret(UInt64, g.Lx)))
    return hash((UInt8(1), reinterpret(UInt64, g.Lx), UInt8(2)))
end
function geometry_stamp(g::AffineBox)
    A = g.A
    return hash((UInt8(2), reinterpret(UInt64, A[1]), reinterpret(UInt64, A[2]),
                 reinterpret(UInt64, A[3]), reinterpret(UInt64, A[4]),
                 reinterpret(UInt64, g.b[1]), reinterpret(UInt64, g.b[2]),
                 reinterpret(UInt64, g.Lx)))
end
function geometry_stamp(g::CurvedBox)
    return hash((UInt8(3), reinterpret(UInt64, g.a),
                 reinterpret(UInt64, g.Lx)))
end

"""
    _leafset_hash(leaves) -> UInt64

Deterministic 64-bit fingerprint of a leaf set: the XOR of a splitmix64 mix of
every `(level, ix, iy)` triple.  XOR is order independent, so this is the hash of
the *sorted* leaf set without sorting it; equal leaf sets always give equal
values inside one process.  One definition, shared by the geometry cache and the
MG caches (`_semquad_mg_leaf_hash` forwards here).
"""
function _leafset_hash(leaves)::UInt64
    h = UInt64(0)
    @inbounds for lf in leaves
        z = (UInt64(lf[1]) << 42) ⊻ (UInt64(lf[2]) << 21) ⊻ UInt64(lf[3])
        z += 0x9e3779b97f4a7c15
        z = (z ⊻ (z >> 30)) * 0xbf58476d1ce4e5b9
        z = (z ⊻ (z >> 27)) * 0x94d049bb133111eb
        h ⊻= (z ⊻ (z >> 31))
    end
    return h
end

"""
    GeometryCacheKey

Key of one geometry-cache entry: the design's `(geometry identity, tree
identity/hash, p, nq)` plus the layout dimensions.  All fields are bits values,
so a `Dict` lookup does not allocate.
"""
struct GeometryCacheKey
    geom::UInt64
    tree::UInt64
    nleaf::Int
    nx0::Int
    ny0::Int
    Lx::Float64
    p::Int
    nq::Int
end

Base.:(==)(a::GeometryCacheKey, b::GeometryCacheKey) =
    a.geom == b.geom && a.tree == b.tree && a.nleaf == b.nleaf &&
    a.nx0 == b.nx0 && a.ny0 == b.ny0 && a.Lx == b.Lx && a.p == b.p &&
    a.nq == b.nq
Base.hash(k::GeometryCacheKey, h::UInt) =
    hash(k.nq, hash(k.p, hash(k.tree, hash(k.geom, hash(k.Lx, hash(k.nleaf,
         hash(k.ny0, hash(k.nx0, h))))))))

"""
    GeometryCacheEntry

One cache entry: the canonical leaf order and the lazy tables.  `leaves` is the
**sorted** leaf list (the order `make_semquad` and `semquad_kop` use), `index`
maps a leaf key to its ordinal in that order, and `lm`/`mc`/`fm` are the lazy
per-leaf metric / map-curvature / face tables.  `lay` is kept for the fast path
(a same-object hit skips the key computation) and is not part of the identity.
"""
mutable struct GeometryCacheEntry
    key::GeometryCacheKey
    geom::AbstractGeometry
    lay::Any
    leaves::Vector{NTuple{3,Int}}
    index::Dict{NTuple{3,Int},Int}
    nq::Int
    @atomic lm::Union{Nothing,Vector{MappedLeafMetric}}
    @atomic mc::Union{Nothing,Vector{MappedMapCurvature}}
    fm::Dict{Tuple{Symbol,Int},Any}   # (side, face-parameter count) => (qs, table)
end

# Immutable fast-path memo entry carrying the `Quadtree` mutation stamp so
# in-place `refine!`/`coarsen!`/`balance!` invalidates `SEMQUAD_GEOM_CACHE_LAST`
# immediately while remaining zero-allocation on warm hits.
struct _GeomCacheLast
    entry::GeometryCacheEntry
    geom::AbstractGeometry
    lay::Any
    nq::Int
    stamp::Int
    nleaf::Int
end

# Zero-allocation acquire/release atomic slot eliminating unsynchronized
# cross-thread read/write races on `ctx.geom_cache_last[]`.
mutable struct _AtomicCacheLast
    @atomic val::Any
end
@inline Base.getindex(a::_AtomicCacheLast) = @atomic :acquire a.val
@inline Base.setindex!(a::_AtomicCacheLast, v) = (@atomic :release a.val = v; a)

"""
    SEMQUAD_GEOM_CACHE

The metric / curvature / face cache (`Dict{GeometryCacheKey,GeometryCacheEntry}`,
see the section header for the key and the invalidation rule).
`SEMQUAD_GEOM_CACHE_LAST` is the one-entry fast path consumed by the hot
per-leaf accessors; it is a pure memo, never a second source of truth.
"""
const SEMQUAD_GEOM_CACHE = Dict{GeometryCacheKey,GeometryCacheEntry}()
const SEMQUAD_GEOM_CACHE_LAST = _AtomicCacheLast(nothing)

"""
    empty_semquad_geometry_cache!()

Forget every cached metric/curvature/face table.  This is a memory-management
and gate-support hook only: the caches are keyed by the full geometry+tree
identity, so correctness never depends on calling it (invalidation rule in the
section header).  It returns the number of entries dropped.
"""
function empty_semquad_geometry_cache!()
    ctx = current_context()
    return lock(ctx.geom_lock) do
        n = length(ctx.geom_cache)
        empty!(ctx.geom_cache)
        ctx.geom_cache_last[] = nothing
        return n
    end
end

"""
    evict_geometry_cache!(stamp::UInt64; ctx=current_context()) -> Int

Evict every cached geometry metric/curvature/face table, matrix-free `KOp`, and
multigrid hierarchy entry whose geometry stamp equals `stamp` from `ctx`.
Called after each ALE free-surface update so long time-evolving surface runs
retain `O(1)` cache memory without accumulating obsolete per-step stamps.
Returns the total number of entries removed across `geom_cache`, `kop_cache`,
and `mg_cache`.
"""
function evict_geometry_cache!(stamp::UInt64; ctx=current_context())
    n = 0
    lock(ctx.geom_lock) do
        for k in collect(keys(ctx.geom_cache))
            if k.geom == stamp
                delete!(ctx.geom_cache, k)
                n += 1
            end
        end
        last = ctx.geom_cache_last[]
        if last isa _GeomCacheLast && last.entry.key.geom == stamp
            ctx.geom_cache_last[] = nothing
        end
    end
    for k in collect(keys(ctx.kop_cache))
        if k isa Tuple && length(k) >= 9 && k[9] == stamp
            delete!(ctx.kop_cache, k)
            n += 1
        end
    end
    for k in collect(keys(ctx.mg_cache))
        drop = if k isa Tuple && length(k) >= 10 && k[10] == stamp
            true
        elseif hasproperty(k, :geom) && getproperty(k, :geom) == stamp
            true
        else
            false
        end
        if drop
            delete!(ctx.mg_cache, k)
            n += 1
        end
    end
    return n
end

"""
    semquad_geometry_cache_stats()

Diagnostics for the gates/docs: the number of live entries, how many of them have
the leaf-metric / curvature / face tables built, and the total cached leaf
records.  Read-only; never allocates on the production path.
"""
function semquad_geometry_cache_stats()
    ctx = current_context()
    return lock(ctx.geom_lock) do
        n = length(ctx.geom_cache)
        nlm = 0; nmc = 0; nfm = 0; nleaf = 0
        for (_, e) in ctx.geom_cache
            (@atomic :acquire e.lm) === nothing || (nlm += 1)
            (@atomic :acquire e.mc) === nothing || (nmc += 1)
            nfm += length(e.fm)
            nleaf += length(e.leaves)
        end
        return (entries=n, metric_tables=nlm, curvature_tables=nmc,
                face_tables=nfm, leaves=nleaf)
    end
end

# Degree of the space the layout belongs to: a `SemQuad` has `p`, a bare
# `Quadtree` layout does not (only its `Lx`/base cells are used).  Cold path
# only (cache miss), so the `hasproperty` query never touches a hot loop.
@inline _layout_p(lay) = hasproperty(lay, :p) ? lay.p : 0

@inline function _geom_cache(g::AbstractGeometry, lay, fd::FEData)
    return _geom_cache_nq(g, lay, fd.nq)
end

@inline function _geom_cache_nq(g::AbstractGeometry, lay, nq::Int)
    ctx = current_context()
    last = ctx.geom_cache_last[]
    if last isa _GeomCacheLast && last.geom === g && last.lay === lay &&
       last.nq == nq &&
       (!(lay isa Quadtree) ||
        (last.stamp == lay.faces.stamp && last.nleaf == length(lay.leaves)))
        return last.entry
    end
    return _geom_cache_slow(ctx, g, lay, nq)
end

function _geom_cache_slow(ctx, g::AbstractGeometry, lay, nq::Int)
    key = GeometryCacheKey(geometry_stamp(g), _leafset_hash(lay.leaves),
                           length(lay.leaves), lay.nx0, lay.ny0,
                           Float64(lay.Lx), _layout_p(lay), nq)
    return lock(ctx.geom_lock) do
        t = get(ctx.geom_cache, key, nothing)
        if t === nothing
            leaves = sort(collect(lay.leaves))
            index = Dict{NTuple{3,Int},Int}()
            sizehint!(index, length(leaves))
            @inbounds for (li, lf) in enumerate(leaves)
                index[lf] = li
            end
            t = GeometryCacheEntry(key, g, lay, leaves, index, nq, nothing,
                                   nothing, Dict{Tuple{Symbol,Int},Any}())
            ctx.geom_cache[key] = t
        end
        st = lay isa Quadtree ? lay.faces.stamp : -1
        nl = lay isa Quadtree ? length(lay.leaves) : -1
        ctx.geom_cache_last[] = _GeomCacheLast(t, g, lay, nq, st, nl)
        return t::GeometryCacheEntry
    end
end

# A rule of `nq` points; the metric build only reads `nq` and `gl_x` (the same
# Gauss-Legendre nodes every `make_fedata` builds for that `nq`).
_geom_rule(nq::Int) = make_fedata(2, 2; nq=nq)

function _fill_mapped_leaf_metrics!(lm::Vector{MappedLeafMetric},
                                    g::G, lay, lvs::Vector{NTuple{3,Int}},
                                    fd::FEData, nt::Int) where {G<:AbstractGeometry}
    nl = length(lvs)
    if nt <= 1
        @inbounds for li in 1:nl
            lm[li] = _build_mapped_leaf_metric(g, lay, lvs[li], fd)
        end
    else
        _par_for_chunks!(nl, nt) do _, rng
            @inbounds for li in rng
                lm[li] = _build_mapped_leaf_metric(g, lay, lvs[li], fd)
            end
        end
    end
    return lm
end

function _fill_mapped_map_curvatures!(mc::Vector{MappedMapCurvature},
                                      g::G, lay, lvs::Vector{NTuple{3,Int}},
                                      fd::FEData, nt::Int) where {G<:AbstractGeometry}
    nl = length(lvs)
    if nt <= 1
        @inbounds for li in 1:nl
            mc[li] = _build_mapped_map_curvature(g, lay, lvs[li], fd)
        end
    else
        _par_for_chunks!(nl, nt) do _, rng
            @inbounds for li in rng
                mc[li] = _build_mapped_map_curvature(g, lay, lvs[li], fd)
            end
        end
    end
    return mc
end

function _ensure_leaf_metrics!(t::GeometryCacheEntry; nthreads::Int=1)
    lm0 = @atomic :acquire t.lm
    lm0 === nothing || return lm0
    ctx = current_context()
    return lock(ctx.geom_lock) do
        lm_cur = @atomic :acquire t.lm
        lm_cur === nothing || return lm_cur
        fd = _geom_rule(t.nq)
        nl = length(t.leaves)
        lm = Vector{MappedLeafMetric}(undef, nl)
        nt = _par_thread_count(nthreads, nl)
        _fill_mapped_leaf_metrics!(lm, t.geom, t.lay, t.leaves, fd, nt)
        @atomic :release t.lm = lm
        return lm
    end
end

function _ensure_map_curvatures!(t::GeometryCacheEntry; nthreads::Int=1)
    mc0 = @atomic :acquire t.mc
    mc0 === nothing || return mc0
    ctx = current_context()
    return lock(ctx.geom_lock) do
        mc_cur = @atomic :acquire t.mc
        mc_cur === nothing || return mc_cur
        fd = _geom_rule(t.nq)
        nl = length(t.leaves)
        mc = Vector{MappedMapCurvature}(undef, nl)
        nt = _par_thread_count(nthreads, nl)
        _fill_mapped_map_curvatures!(mc, t.geom, t.lay, t.leaves, fd, nt)
        @atomic :release t.mc = mc
        return mc
    end
end

function _ensure_face_metrics!(t::GeometryCacheEntry, side::Symbol,
                               qs::Vector{Float64})
    ctx = current_context()
    return lock(ctx.geom_lock) do
        key = (side, length(qs))
        slot = get(t.fm, key, nothing)
        if slot !== nothing && slot[1] == qs
            return slot[2]
        end
        fms = Vector{MappedFaceMetric}(undef, length(t.leaves))
        @inbounds for li in eachindex(t.leaves)
            fms[li] = _build_mapped_face_metric(t.geom, t.lay, t.leaves[li], side, qs)
        end
        t.fm[key] = (copy(qs), fms)
        return fms
    end
end

# ---------------------------------------------------------------------------
