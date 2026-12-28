# Threaded, region-based, and public drivers for matrix-free `semquad_apply_K!`.

"""
    SemQuadKPar

Threaded scratch of the leaf-blocked matrix-free apply (`mg_threads > 1`, S5-2).

The leaf list is cut into `nchunks` fixed contiguous blocks; block `c` computes
the *element* vectors of its leaves into the columns `bounds[c]:bounds[c+1]-1`
of `elx`/`elz`, using the scratch of the worker that happens to pull it
(`scr[w]`, one `SemQuadKScratch` per worker).  After the parallel pass the
element vectors are scattered into the node vector **serially, in leaf order**,
which is exactly the order the serial kernel accumulates in, so the threaded
apply is **bitwise identical** to the serial one (G190).  A merge of per-block
*node* buffers in block order -- the `assemble_threads` discipline -- would only
be deterministic, not bitwise: the summation order of a node shared by leaves in
different blocks changes with the block count.

`nchunks = SEMQUAD_MG_CHUNKS_PER_THREAD * nt` (capped at `nleaf`) and every
chunk *starts* on a `SEMQUAD_KBLK` block boundary so the lane table of
[`SemQuadEtaLane`](@ref) covers it exactly; the chunks are pulled dynamically by
the `nt` workers: on a hybrid CPU (P+E cores) or with SMT siblings the per-core
speed differs by up to 2-3x, and one chunk per thread
would let the slowest core set the wall time.  Which worker computes a leaf
never changes its element vectors, so the merge stays bitwise serial regardless
of the assignment.

`elx`/`elz` hold one column per leaf, so their size is `(p+1)^2 x nleaf` per
component (`4096` leaves at p=4: `25 x 4096` doubles each).
"""
struct SemQuadKPar
    nt::Int                      # workers (<= Threads.nthreads())
    nchunks::Int
    bounds::Vector{Int}          # length nchunks+1: chunk c is bounds[c]:bounds[c+1]-1
    scr::Vector{SemQuadKScratch} # one per worker
    elx::Matrix{Float64}         # (n*n, nleaf) leaf-local x outputs
    elz::Matrix{Float64}         # (n*n, nleaf) leaf-local z outputs
    kgeo_vx::Matrix{Float64}     # (n*n, nt) reusable per-worker Kgeo/Kp input scratch
    kgeo_vz::Matrix{Float64}     # (n*n, nt) reusable per-worker Kgeo/Kp input scratch
end


function SemQuadKPar(op::AbstractSemQuadKOp, nt::Int)
    nl = op.nleaf
    nt = clamp(nt, 1, max(nl, 1))
    BLK = SEMQUAD_KBLK
    # Chunk *starts* sit on the `SEMQUAD_KBLK` block grid, so a chunk's leaf
    # window is a whole number of lane-table blocks.
    # The partition stays contiguous, covers 1:nl and is still proportional to
    # the leaf count within one block; it decides only *which worker* computes a
    # leaf, and the element vectors are scattered in leaf order, so the values
    # do not depend on it (G190/G225).  `nchunks` itself is unchanged: the
    # region's phase protocol uses it, and a phase with one chunk runs inline
    # (below a 32-leaf level the chunks after the first are simply empty).
    nchunks = clamp(SEMQUAD_MG_CHUNKS_PER_THREAD * nt, 1, nl)
    bounds = Vector{Int}(undef, nchunks + 1)
    for c in 0:nchunks
        cut = min(cld((c * nl) ÷ nchunks, BLK) * BLK, nl)
        bounds[c + 1] = cut + 1
    end
    scr = [SemQuadKScratch(op.n, op.nq;
                           mapped = op isa SemQuadKOpMapped) for _ in 1:nt]
    nv = op.n * op.n
    return SemQuadKPar(nt, nchunks, bounds, scr, zeros(nv, nl),
                       zeros(nv, nl), zeros(nv, nt), zeros(nv, nt))
end

# `Val(n)` dispatch of the element-buffer kernel (same list as the serial path).
# Two concrete kernel families: the historical box body and the cut-5 mapped
# body; both write the same element-vector buffers in the same leaf order.
function _semquad_kn_blk_store_any!(op::AbstractSemQuadKOp,
                                    etav::AbstractVector{Float64},
                                    v::AbstractVector{Float64},
                                    scr::SemQuadKScratch, lo::Int, hi::Int,
                                    elx::Matrix{Float64}, elz::Matrix{Float64})
    n = op.n
    if op isa SemQuadKOpMapped
        if op.axisym
            n == 2 && return _semquad_kn_blk_axisym_store!(op, etav, v, scr, lo, hi, elx, elz, Val(2))
            n == 3 && return _semquad_kn_blk_axisym_store!(op, etav, v, scr, lo, hi, elx, elz, Val(3))
            n == 4 && return _semquad_kn_blk_axisym_store!(op, etav, v, scr, lo, hi, elx, elz, Val(4))
            n == 5 && return _semquad_kn_blk_axisym_store!(op, etav, v, scr, lo, hi, elx, elz, Val(5))
            n == 6 && return _semquad_kn_blk_axisym_store!(op, etav, v, scr, lo, hi, elx, elz, Val(6))
            n == 7 && return _semquad_kn_blk_axisym_store!(op, etav, v, scr, lo, hi, elx, elz, Val(7))
            n == 8 && return _semquad_kn_blk_axisym_store!(op, etav, v, scr, lo, hi, elx, elz, Val(8))
            return _semquad_kn_blk_axisym_store!(op, etav, v, scr, lo, hi, elx, elz, Val(n))
        end
        n == 2 && return _semquad_kn_blk_mapped_store!(op, etav, v, scr, lo, hi, elx, elz, Val(2))
        n == 3 && return _semquad_kn_blk_mapped_store!(op, etav, v, scr, lo, hi, elx, elz, Val(3))
        n == 4 && return _semquad_kn_blk_mapped_store!(op, etav, v, scr, lo, hi, elx, elz, Val(4))
        n == 5 && return _semquad_kn_blk_mapped_store!(op, etav, v, scr, lo, hi, elx, elz, Val(5))
        n == 6 && return _semquad_kn_blk_mapped_store!(op, etav, v, scr, lo, hi, elx, elz, Val(6))
        n == 7 && return _semquad_kn_blk_mapped_store!(op, etav, v, scr, lo, hi, elx, elz, Val(7))
        n == 8 && return _semquad_kn_blk_mapped_store!(op, etav, v, scr, lo, hi, elx, elz, Val(8))
        return _semquad_kn_blk_mapped_store!(op, etav, v, scr, lo, hi, elx, elz, Val(n))
    end
    n == 2 && return _semquad_kn_blk_store!(op, etav, v, scr, lo, hi, elx, elz, Val(2))
    n == 3 && return _semquad_kn_blk_store!(op, etav, v, scr, lo, hi, elx, elz, Val(3))
    n == 4 && return _semquad_kn_blk_store!(op, etav, v, scr, lo, hi, elx, elz, Val(4))
    n == 5 && return _semquad_kn_blk_store!(op, etav, v, scr, lo, hi, elx, elz, Val(5))
    n == 6 && return _semquad_kn_blk_store!(op, etav, v, scr, lo, hi, elx, elz, Val(6))
    n == 7 && return _semquad_kn_blk_store!(op, etav, v, scr, lo, hi, elx, elz, Val(7))
    n == 8 && return _semquad_kn_blk_store!(op, etav, v, scr, lo, hi, elx, elz, Val(8))
    return _semquad_kn_blk_store!(op, etav, v, scr, lo, hi, elx, elz, Val(n))
end

"""
    _semquad_scatter_elts!(out, op, par, lo=1, hi=op.nleaf)

Serial scatter-add of the element vectors of the leaves `lo:hi` into the node
vector: `out[ids[idx, li]] += elx[idx, li]` in increasing `li`, then increasing
`idx`.  This is the exact accumulation order of the serial kernel.
"""
function _semquad_scatter_elts!(out::Vector{Float64}, op::AbstractSemQuadKOp,
                                par::SemQuadKPar, lo::Int=1, hi::Int=op.nleaf)
    n2 = op.n * op.n
    N_ = op.N
    ids = op.ids
    elx = par.elx; elz = par.elz
    @inbounds for li in lo:hi
        for idx in 1:n2
            g = ids[idx, li]
            out[g] += elx[idx, li]
            out[N_ + g] += elz[idx, li]
        end
    end
    return out
end

"""
    _semquad_apply_K_raw_threaded!(out, op, etav, v, par)

`out .= K * v` with the leaf-local work spread over `par.nchunks` fixed
contiguous leaf blocks (dynamic scheduling) and the scatter-add done serially in
leaf order.  Bitwise identical to `_semquad_apply_K_raw!`; see `SemQuadKPar`.
"""
function _semquad_apply_K_raw_threaded!(out::Vector{Float64}, op::AbstractSemQuadKOp,
                                        etav::AbstractVector{Float64},
                                        v::AbstractVector{Float64},
                                        par::SemQuadKPar)
    fill!(out, 0.0)
    nchunks = par.nchunks
    bounds = par.bounds
    scr = par.scr
    elx = par.elx; elz = par.elz
    if par.nt <= 1
        for c in 1:nchunks
            _semquad_kn_blk_store_any!(op, etav, v, scr[1], bounds[c],
                                       bounds[c + 1] - 1, elx, elz)
        end
    else
        ctx = current_context()
        ctx.mg_forks[] += 1
        ctx.mg_fork_tasks[] += par.nt
        counter = Threads.Atomic{Int}(0)
        Threads.@sync for w in 1:par.nt
            Threads.@spawn _with_ctx_if_custom(ctx) do
                sw = scr[w]
                while true
                    c = Threads.atomic_add!(counter, 1) + 1
                    c > nchunks && break
                    _semquad_kn_blk_store_any!(op, etav, v, sw, bounds[c],
                                               bounds[c + 1] - 1, elx, elz)
                end
            end
        end
    end
    _semquad_scatter_elts!(out, op, par)
    return out
end

"""Leaf chunk `c` of the threaded apply with the worker's own scratch."""
@inline function _semquad_apply_leaf_chunk!(op::AbstractSemQuadKOp,
                                            etav::AbstractVector{Float64},
                                            v::AbstractVector{Float64},
                                            scr::SemQuadKScratch,
                                            par::SemQuadKPar, c::Int)
    b = par.bounds
    _semquad_kn_blk_store_any!(op, etav, v, scr, b[c], b[c + 1] - 1,
                               par.elx, par.elz)
    return nothing
end

"""
    _semquad_apply_K_raw_region!(out, op, etav, v, par, region)

`_semquad_apply_K_raw_threaded!` with its leaf phase published into an already
open `SemQuadParRegion` (S6).  The `fill!` and the serial leaf-order scatter stay
on the calling task; only the leaf compute becomes a phase.  Same chunks, same
kernel, same scatter order as the per-call form, so the result is bitwise equal
(G223); only the task creation moves out of the per-op path.
"""
function _semquad_apply_K_raw_region!(out::Vector{Float64}, op::AbstractSemQuadKOp,
                                      etav::AbstractVector{Float64},
                                      v::AbstractVector{Float64},
                                      par::SemQuadKPar,
                                      region::SemQuadParRegion)
    # One scratch slot per region worker: the region must not have more workers
    # than the apply's scratch set (`_semquad_mg_vcycle_region!` builds it as
    # `SemQuadParRegion(par.nt)`; a level with fewer leaves than `mg.threads`
    # clamps `par.nt`).
    region.nt <= par.nt ||
        throw(ArgumentError("region has $(region.nt) workers but the apply " *
                            "has $(par.nt) scratch slots"))
    fill!(out, 0.0)
    _semquad_phase!(region,
                    (c, w) -> _semquad_apply_leaf_chunk!(op, etav, v, par.scr[w],
                                                         par, c), par.nchunks)
    _semquad_scatter_elts!(out, op, par)
    return out
end

"""
    _semquad_apply_Kred_region!(out, op, Cu, Cut, etav, v, work, par, region)

Constrained apply `out .= Cu' * K * (Cu * v)` inside an open region (the S6
analogue of `_semquad_apply_Kred_threaded!`).  With `SEMQUAD_MG_REGION_CU[]`
(the default) the two sparse `Cu` products are region phases too -- `Cu * v` as
a row gather over `Cut`, `Cu' * y` over the columns of `Cu` -- and the leaf apply
is the existing leaf phase.  The products are output-entry independent and keep
the `mul!` arithmetic, so the result is bitwise both the serial and the
serial-`Cu`/threaded-leaf form (G224).  `SEMQUAD_MG_REGION_CU[] = false` calls
`mul!` on the calling task for the A/B.
"""
function _semquad_apply_Kred_region!(out::Vector{Float64}, op::AbstractSemQuadKOp,
                                     Cu::SparseMatrixCSC{Float64,Int},
                                     Cut::SparseMatrixCSC{Float64,Int},
                                     etav::AbstractVector{Float64},
                                     v::AbstractVector{Float64},
                                     work::SemQuadKWork, par::SemQuadKPar,
                                     region::SemQuadParRegion)
    rcu = current_context().mg_region_cu[]
    if rcu
        _semquad_spmv_region!(work.full, Cut, v, par.nt, region)
    else
        mul!(work.full, Cu, v)
    end
    _semquad_apply_K_raw_region!(work.op_out, op, etav, work.full, par, region)
    if rcu
        _semquad_spmv_at_region!(out, Cu, work.op_out, par.nt, region)
    else
        mul!(out, transpose(Cu), work.op_out)
    end
    return out
end

"""
    _semquad_apply_Kred_threaded!(out, op, Cu, etav, v, work, par)

Constrained threaded apply `out .= Cu' * K * (Cu * v)` (the `mg_threads > 1`
analogue of `_semquad_apply_Kred!`).  The two sparse `Cu` products stay serial
(they are cheap next to the leaf loop and sparse `mul!` is already
deterministic); only the leaf-local part is threaded, and it is bitwise
identical to the serial one.
"""
function _semquad_apply_Kred_threaded!(out::Vector{Float64}, op::AbstractSemQuadKOp,
                                       Cu::SparseMatrixCSC{Float64,Int},
                                       etav::AbstractVector{Float64},
                                       v::AbstractVector{Float64},
                                       work::SemQuadKWork, par::SemQuadKPar)
    mul!(work.full, Cu, v)
    _semquad_apply_K_raw_threaded!(work.op_out, op, etav, work.full, par)
    mul!(out, transpose(Cu), work.op_out)
    return out
end

"""
    _semquad_apply_K_raw!(out, op, etav, v, work; blk=op.blk)

Raw matrix-free apply of the unconstrained velocity stiffness: `out = K * v`,
with `v` the full `2*N` velocity vector (x block first, then z block).  `etav`
is the viscosity at every leaf/quadrature point of `op`.

`blk > 0` selects the leaf-blocked kernel (stage D): `SEMQUAD_KBLK` leaves per
pass with the lane index innermost.  The width is a compile-time constant, so
`blk` only enables the blocked path (any positive value is the same width); it
is not a per-call batch size.  `blk=0` selects the historical scalar kernel,
which is what the correctness gate compares against.
"""
function _semquad_apply_K_raw!(out::Vector{Float64}, op::SemQuadKOp,
                              etav::AbstractVector{Float64},
                              v::AbstractVector{Float64}, work::SemQuadKWork;
                              blk::Int=op.blk)
    nb = (blk > 0 && op.nleaf >= 2) ? blk : 0
    n = op.n
    nb > 0 && return _semquad_apply_K_blk!(out, op, etav, v, work, nb)
    n == 2 && return _semquad_kn!(out, op, etav, v, work, Val(2))
    n == 3 && return _semquad_kn!(out, op, etav, v, work, Val(3))
    n == 4 && return _semquad_kn!(out, op, etav, v, work, Val(4))
    n == 5 && return _semquad_kn!(out, op, etav, v, work, Val(5))
    n == 6 && return _semquad_kn!(out, op, etav, v, work, Val(6))
    n == 7 && return _semquad_kn!(out, op, etav, v, work, Val(7))
    n == 8 && return _semquad_kn!(out, op, etav, v, work, Val(8))
    return _semquad_kn!(out, op, etav, v, work, Val(n))   # rare: dynamic dispatch
end


function _semquad_apply_K_raw!(out::Vector{Float64}, op::SemQuadKOpMapped,
                              etav::AbstractVector{Float64},
                              v::AbstractVector{Float64}, work::SemQuadKWork;
                              blk::Int=op.blk)
    nb = (blk > 0 && op.nleaf >= 2) ? blk : 0
    n = op.n
    nb > 0 && return _semquad_apply_K_blk_mapped!(out, op, etav, v, work, nb)
    if op.axisym
        n == 2 && return _semquad_kn_axisym!(out, op, etav, v, work, Val(2))
        n == 3 && return _semquad_kn_axisym!(out, op, etav, v, work, Val(3))
        n == 4 && return _semquad_kn_axisym!(out, op, etav, v, work, Val(4))
        n == 5 && return _semquad_kn_axisym!(out, op, etav, v, work, Val(5))
        n == 6 && return _semquad_kn_axisym!(out, op, etav, v, work, Val(6))
        n == 7 && return _semquad_kn_axisym!(out, op, etav, v, work, Val(7))
        n == 8 && return _semquad_kn_axisym!(out, op, etav, v, work, Val(8))
        return _semquad_kn_axisym!(out, op, etav, v, work, Val(n))
    end
    n == 2 && return _semquad_kn_mapped!(out, op, etav, v, work, Val(2))
    n == 3 && return _semquad_kn_mapped!(out, op, etav, v, work, Val(3))
    n == 4 && return _semquad_kn_mapped!(out, op, etav, v, work, Val(4))
    n == 5 && return _semquad_kn_mapped!(out, op, etav, v, work, Val(5))
    n == 6 && return _semquad_kn_mapped!(out, op, etav, v, work, Val(6))
    n == 7 && return _semquad_kn_mapped!(out, op, etav, v, work, Val(7))
    n == 8 && return _semquad_kn_mapped!(out, op, etav, v, work, Val(8))
    return _semquad_kn_mapped!(out, op, etav, v, work, Val(n))
end

# `Val(n)` dispatch of the serial blocked mapped kernel.
function _semquad_apply_K_blk_mapped!(out::Vector{Float64},
                                     op::SemQuadKOpMapped,
                                     etav::AbstractVector{Float64},
                                     v::AbstractVector{Float64},
                                     work::SemQuadKWork, nb::Int)
    n = op.n
    if op.axisym
        n == 2 && return _semquad_kn_blk_axisym!(out, op, etav, v, work, nb, Val(2))
        n == 3 && return _semquad_kn_blk_axisym!(out, op, etav, v, work, nb, Val(3))
        n == 4 && return _semquad_kn_blk_axisym!(out, op, etav, v, work, nb, Val(4))
        n == 5 && return _semquad_kn_blk_axisym!(out, op, etav, v, work, nb, Val(5))
        n == 6 && return _semquad_kn_blk_axisym!(out, op, etav, v, work, nb, Val(6))
        n == 7 && return _semquad_kn_blk_axisym!(out, op, etav, v, work, nb, Val(7))
        n == 8 && return _semquad_kn_blk_axisym!(out, op, etav, v, work, nb, Val(8))
        return _semquad_kn_blk_axisym!(out, op, etav, v, work, nb, Val(n))
    end
    n == 2 && return _semquad_kn_blk_mapped!(out, op, etav, v, work, nb, Val(2))
    n == 3 && return _semquad_kn_blk_mapped!(out, op, etav, v, work, nb, Val(3))
    n == 4 && return _semquad_kn_blk_mapped!(out, op, etav, v, work, nb, Val(4))
    n == 5 && return _semquad_kn_blk_mapped!(out, op, etav, v, work, nb, Val(5))
    n == 6 && return _semquad_kn_blk_mapped!(out, op, etav, v, work, nb, Val(6))
    n == 7 && return _semquad_kn_blk_mapped!(out, op, etav, v, work, nb, Val(7))
    n == 8 && return _semquad_kn_blk_mapped!(out, op, etav, v, work, nb, Val(8))
    return _semquad_kn_blk_mapped!(out, op, etav, v, work, nb, Val(n))
end

"""
    semquad_apply_K!(out, ss, qt, eta, v; deviatoric=false, work=nothing)

Matrix-free `out .= K(eta) * v` for the **unconstrained** quadtree velocity
stiffness on `qt` (the operator `solve_semquad_stokes_var` assembles), with `v`
the full `2*N` velocity vector (x block first, then z block).

`eta` is either a function of `(x, y)` -- evaluated at every leaf/quadrature
point on every call -- or a precomputed `Vector` from
`semquad_eta_field(op, eta_fun)` in the ordering of `semquad_kop(ss, qt)`, which
is what the MG smoother uses so the viscosity is sampled once per operator.
`work` reuses the scratch buffers; passing `nothing` allocates them.

The quadrature rule and the viscosity sampling points are the assembler's, so
`out` equals the sparse `K * v` to round-off for any `eta` (G175).
"""
function semquad_apply_K!(out::AbstractVector{Float64}, ss::SemStokes,
                          qt::Quadtree, eta, v::AbstractVector{Float64};
                          deviatoric::Bool=false, work=nothing)
    op = semquad_kop(ss, qt; deviatoric=deviatoric)
    length(v) == 2 * op.N || throw(ArgumentError(
        "v has $(length(v)) entries, expected 2*N = $(2 * op.N)"))
    length(out) == 2 * op.N || throw(ArgumentError(
        "out has $(length(out)) entries, expected 2*N = $(2 * op.N)"))
    w = work === nothing ? SemQuadKWork(op) : work
    etav = _semquad_resolve_eta(op, eta)
    return _semquad_apply_K_raw!(out, op, etav, v, w)
end

"""
    semquad_apply_Kred!(out, ss, qt, Cu, eta, v; deviatoric=false, work=nothing)

Constrained apply `out .= Cu' * K * (Cu * v)` on the reduced (free-dof) velocity
space, i.e. exactly `Kred * v` without ever forming `Kred = Cu' * K * Cu`.  `Cu`
is the velocity affine-constraint matrix returned by
`solve_semquad_stokes_var(...; assemble_only=true)` / the MG geometry; it has at
most `p+1` nonzeros per constrained row, so the two sparse products are
negligible next to the leaf loop.
"""
function semquad_apply_Kred!(out::AbstractVector{Float64}, ss::SemStokes,
                             qt::Quadtree, Cu::SparseMatrixCSC{Float64,Int},
                             eta, v::AbstractVector{Float64};
                             deviatoric::Bool=false, work=nothing)
    op = semquad_kop(ss, qt; deviatoric=deviatoric)
    N2 = 2 * op.N
    w = work === nothing ? SemQuadKWork(op) : work
    nf = size(Cu, 2)
    length(v) == nf || throw(ArgumentError(
        "v has $(length(v)) entries, expected $(nf) free dofs"))
    length(out) == nf || throw(ArgumentError(
        "out has $(length(out)) entries, expected $(nf) free dofs"))
    etav = _semquad_resolve_eta(op, eta)
    return _semquad_apply_Kred!(out, op, Cu, etav, v, w)
end

"""
    _semquad_apply_Kred!(out, op, Cu, etav, v, work)

Allocation-free core of `semquad_apply_Kred!`, taking the resolved operator and
viscosity field.  This is what the matrix-free multigrid levels call.
"""
function _semquad_apply_Kred!(out::Vector{Float64}, op::AbstractSemQuadKOp,
                              Cu::SparseMatrixCSC{Float64,Int},
                              etav::AbstractVector{Float64},
                              v::AbstractVector{Float64}, work::SemQuadKWork)
    mul!(work.full, Cu, v)                     # full-space constrained prolongation
    _semquad_apply_K_raw!(work.op_out, op, etav, work.full, work)
    mul!(out, transpose(Cu), work.op_out)
    return out
end

