# ---------------------------------------------------------------------------
# Local (incremental) 2:1 rebalance
# ---------------------------------------------------------------------------
#
# `balance!` is a global fixed point: it sorts the whole leaf set and re-tests
# every leaf, which is 11-25 ms on a 10 000-leaf tree.  The hard budget pass
# calls it once per merge (14-29 times per cycle) to learn that the one new
# parent usually survives.
#
# The 2:1 condition is local, and the reference
# (verified there) makes the replacement
# exact:
#
#   **Lemma 1.** If `T` is 2:1 and `T'` replaces one complete quartet by its
#   parent `p`, then `p` is the *only* leaf of `T'` that is not 2:1.
#   **Lemma 2.** If a violating leaf `x` is split, the only leaves that can newly
#   violate are the face neighbours of `x` one level coarser than `x`.
#   **Theorem.** With those seeds the queue closes at exactly `balance!`'s leaf
#   set (the least 2:1 refinement), *provided the tree is 2:1 at entry*;
#   without that precondition there is an explicit counterexample.
#
# So the pass keeps a FIFO of leaf ids (`queued` dedups, cleared on pop so a
# leaf tested clean can be re-tested after its neighbour changes), splits only
# actual violators, and stops when the queue is empty.  The entry precondition
# is *checked*, not assumed: a tree that enters unbalanced is repaired by
# seeding the queue with every violator (`all_violations=true`), which makes the
# pass compute the same closure as `balance!` from that tree too.

"""
    LocalBalance()

Reusable work-queue state of [`rebalance_local!`](@ref): the FIFO of leaf ids
(parallel to `QuadFaceTable.ids`), a `queued` bit per live id, a reusable
neighbour buffer, the parents of the leaves the last pass split, and the pass
counters (`ntests`, `nsplits`, `capped`, `unsplittable`).  One instance is
reused for the whole run ([`LOCAL_BALANCE`](@ref)), so a pass allocates nothing
once the vectors are warm.
"""
mutable struct LocalBalance
    queue::Vector{Int32}                 # leaf ids waiting to be tested
    queued::BitVector                    # 1 = id is in the queue
    head::Int                            # FIFO read cursor
    nbs::Vector{NTuple{3,Int}}           # reusable neighbour snapshot
    parents::Vector{NTuple{3,Int}}       # `_pq` of every leaf the pass split
    ntests::Int
    nsplits::Int
    unsplittable::Int
    capped::Bool
end
LocalBalance() = LocalBalance(Int32[], falses(0), 1, NTuple{3,Int}[],
                              NTuple{3,Int}[], 0, 0, 0, false)

"Default work-queue state of [`rebalance_local!`](@ref) (one per process, reused
by every pass: the vectors only grow to the largest tree seen)."
const LOCAL_BALANCE = LocalBalance()

# Structural cap of one pass: every pop either finds a stale entry or tests a
# live leaf, and only a split enqueues new work (<= 4 children + the <= 8 face
# neighbours), so a real closure uses far less than this.  Firing it sets
# `capped` instead of spinning -- the `balance!` `wave == prev` lesson.
@inline _local_test_cap(n::Int) = 64 * max(n, 64) + 1024

@inline function _lb_push!(st::LocalBalance, id::Int32, nid::Int)
    id == Int32(0) && return nothing
    _bitvec_grow!(st.queued, nid)
    st.queued[id] && return nothing
    st.queued[id] = true
    push!(st.queue, id)
    return nothing
end

"""
    _tree_is_21(qt) -> Bool

`true` when no leaf has a face neighbour two or more levels finer: the entry
precondition of [`rebalance_local!`](@ref).  O(#leaves) `Int8` compares on the
flat table (no neighbour lists are built), so the budget pass can afford it
once per pass.
"""
function _tree_is_21(qt::Quadtree)
    tab = _table_ensure_built!(qt)
    for id in Int32(1):Int32(length(tab.keys))
        tab.live[id] || continue
        _table_ready!(qt, id)
        _leaf21(tab, id) && return false
    end
    return true
end

# Split `lf` (a violating leaf) and enqueue its four children and its old face
# neighbours (Lemma 2: only `N(x)` at one level coarser can newly violate).
# `nbs` is the pre-split snapshot of `N(lf)`.
function _lb_split!(qt::Quadtree, st::LocalBalance, tab::QuadFaceTable,
                    lf::NTuple{3,Int})
    l, ix, iy = lf
    if !refine!(qt, lf)
        st.unsplittable += 1            # at `maxlevel`: no refinement can fix it
        return nothing
    end
    st.nsplits += 1
    push!(st.parents, _pq(lf))
    nid = length(tab.keys)
    for dy in 0:1, dx in 0:1
        cid = get(tab.ids, (l + 1, 2ix + dx, 2iy + dy), Int32(0))
        _lb_push!(st, cid, nid)
    end
    for nb in st.nbs
        _lb_push!(st, get(tab.ids, nb, Int32(0)), nid)
    end
    return nothing
end

"""
    rebalance_local!(qt, st=LOCAL_BALANCE; seeds=(), symmetry=:none,
                     all_violations=false) -> (nsplits, ok)

2:1-rebalance `qt` locally, starting from the leaves in `seeds` (and their face
neighbours): split every leaf that faces a neighbour two levels finer, enqueueing
the new children and the old neighbours of every split, until the queue is
empty.  Returns the number of splits and `ok = !capped && unsplittable == 0`.

The result is the leaf set of `balance!(qt)` **provided `qt` was 2:1 before the
mutation that produced the seeds** (the queue is closed under the only two
events that create a violation, and the closure is the unique least 2:1
refinement).  For a tree that
is not 2:1 (a legacy checkpoint, a hand-built test tree) pass
`all_violations=true`: the queue is then seeded with every violator, which makes
the pass compute the same closure as the global scan.

Under `symmetry=:x` a split is pair-atomic: the mirror partner is split too
(when it is a leaf), `:x`-invariant trees stay invariant, and a partner at
`maxlevel` counts as `unsplittable` instead of leaving a one-sided split
silently -- the repair path for a damaged tree remains `mirror_close!`.

`st.parents` lists the parents of every leaf the pass split (per pass): the
budget pass blocks all of them, so a quartet the rebalance undid is never
re-merged (the S16 spin).
"""
function rebalance_local!(qt::Quadtree, st::LocalBalance=current_context().local_balance;
                          seeds::Tuple=(), symmetry::Symbol=:none,
                          all_violations::Bool=false)
    symmetry in (:none, :x) ||
        throw(ArgumentError("symmetry must be :none or :x"))
    tab = _table_ensure_built!(qt)
    nid = length(tab.keys)
    for id in st.queue
        st.queued[id] = false           # a capped pass leaves bits set
    end
    empty!(st.queue)
    empty!(st.parents)
    st.head = 1
    st.ntests = 0
    st.nsplits = 0
    st.unsplittable = 0
    st.capped = false
    # ---- seeds: each requested leaf, its face neighbours, and its mirror ----
    for lf in seeds
        id = get(tab.ids, lf, Int32(0))
        id == Int32(0) && continue
        _lb_push!(st, id, nid)
        _leaf_nbs!(st.nbs, _table_ready!(qt, id), id)
        for nb in st.nbs
            _lb_push!(st, get(tab.ids, nb, Int32(0)), nid)
        end
        if symmetry === :x
            ml = _mirror_leaf(qt, lf)
            if ml != lf
                mid = get(tab.ids, ml, Int32(0))
                if mid != Int32(0)
                    _lb_push!(st, mid, nid)
                    _leaf_nbs!(st.nbs, _table_ready!(qt, mid), mid)
                    for nb in st.nbs
                        _lb_push!(st, get(tab.ids, nb, Int32(0)), nid)
                    end
                end
            end
        end
    end
    # ---- entry precondition: seed every violator of a tree that is not 2:1 --
    if all_violations
        for id in Int32(1):Int32(nid)
            tab.live[id] || continue
            _table_ready!(qt, id)
            _leaf21(tab, id) && _lb_push!(st, id, nid)
        end
    end
    # ---- drain: split the violators, enqueue what a split can affect ---------
    cap = _local_test_cap(nid)
    while st.head <= length(st.queue)
        if st.ntests > cap
            st.capped = true
            break
        end
        id = st.queue[st.head]
        st.head += 1
        st.queued[id] && (st.queued[id] = false)
        id <= length(tab.keys) || continue
        tab.live[id] || continue        # stale entry: the leaf is gone
        lf = tab.keys[id]
        st.ntests += 1
        _table_ready!(qt, id)
        _leaf_nbs!(st.nbs, tab, id)     # snapshot BEFORE the split
        _leaf21(tab, id) || continue
        _lb_split!(qt, st, tab, lf)
        if symmetry === :x
            ml = _mirror_leaf(qt, lf)
            if ml != lf
                mid = get(tab.ids, ml, Int32(0))
                if mid != Int32(0)
                    _table_ready!(qt, mid)
                    _leaf_nbs!(st.nbs, tab, mid)
                    _lb_split!(qt, st, tab, ml)
                end
            end
        end
    end
    return st.nsplits, (!st.capped && st.unsplittable == 0)
end
