# Viscosity sampling and block-major lane tables for matrix-free `SemQuadKOp`.

"""Viscosity sampled once at every leaf/quadrature point of `op`."""
function semquad_eta_field(op::AbstractSemQuadKOp, eta::Function;
                           nthreads::Int=1)
    n = length(op.xq)
    vals = Vector{Float64}(undef, n)
    nt = _par_thread_count(nthreads, n)
    if nt <= 1
        @inbounds for i in 1:n
            x = op.xq[i]
            y = op.yq[i]
            e = eta(x, y)
            # F5/F6 guard (cold throw path): the matrix-free/MG paths sample the raw
            # closure here, so a non-finite or non-positive viscosity must be
            # refused at the sample rather than become part of the operator.
            _require_eta!(e, x, y)
            vals[i] = e
        end
        return vals
    end
    xq = op.xq; yq = op.yq
    _par_for_chunks!(n, nt) do _, rng
        @inbounds for i in rng
            x = xq[i]
            y = yq[i]
            e = eta(x, y)
            _require_eta!(e, x, y)
            vals[i] = e
        end
    end
    return vals
end

@inline function _semquad_resolve_eta(op::AbstractSemQuadKOp, eta)
    eta isa Function && return semquad_eta_field(op, eta)
    length(eta) == length(op.xq) ||
        throw(ArgumentError("eta has $(length(eta)) values, expected one per " *
                            "leaf/quadrature point ($(length(op.xq)))"))
    return eta
end

"""
    SemQuadEtaLane

The viscosity field of one operator, sampled once per leaf/quadrature point and
held in **two layouts**:

* `scalar` -- the leaf-major field `nleaf*nq^2`, i.e. the layout
  [`semquad_eta_field`](@ref) returns and the scalar kernel, the Jacobi diagonal
  and the leaf stiffness read (`etav[(li-1)*nq^2 + kq]`);
* `lane` -- the **lane-major table** the leaf-blocked kernel reads:

      lane[(bi-1)*nq2*BLK + (kq-1)*BLK + b] = scalar[((bi-1)*BLK + b - 1)*nq2 + kq]

  one contiguous `SEMQUAD_KBLK`-lane vector per block and quadrature point.  The
  last block is padded with its **final leaf**, which is exactly the leaf the
  kernel's padded lanes already read (their weight is `0.0`), so the padded
  lanes contribute the same `0.0` as before.

The values are the same `Float64`s in the same order; only the addressing moves
-- a unit-stride lane read instead of the per-lane gather `etav[kofs[b] + kq]`
-- so every apply stays **bitwise** (G225).  This is the
`Table<2,VectorizedArray>` pre-gather of deal.II's step-37 at `SEMQUAD_KBLK = 32`.

Subtyping `AbstractVector{Float64}` (indexing leaf-major, i.e. through `scalar`)
lets every existing eta consumer keep working unchanged.
"""
struct SemQuadEtaLane <: AbstractVector{Float64}
    scalar::Vector{Float64}
    lane::Vector{Float64}
    nleaf::Int
    nq2::Int
end

Base.size(e::SemQuadEtaLane) = (length(e.scalar),)
Base.length(e::SemQuadEtaLane) = length(e.scalar)
Base.IndexStyle(::Type{SemQuadEtaLane}) = IndexLinear()
Base.@propagate_inbounds Base.getindex(e::SemQuadEtaLane, i::Int) = e.scalar[i]
Base.parent(e::SemQuadEtaLane) = e.scalar

"""
    semquad_eta_lanes(op, etav) -> SemQuadEtaLane

Build the lane-major table of `etav` (a leaf-major field of `op`, or an existing
`SemQuadEtaLane`, which is returned unchanged).  Called **once per operator
construction** -- per level in the MG hierarchy -- never per apply: it is a pure
re-layout, so it changes no value and no arithmetic (G225).

Cost: one pass over `nleaf*nq^2` doubles and `nblk*nq^2*BLK` of storage, i.e.
the size of the field rounded up to a whole number of `SEMQUAD_KBLK` blocks
(`F` level 6: 131 008 -> 131 072 doubles, `P1` level 7: 160 000 -> 160 256).
"""
function semquad_eta_lanes(op::AbstractSemQuadKOp, etav::AbstractVector{Float64})
    nq2 = op.nq * op.nq
    nl = op.nleaf
    length(etav) == nl * nq2 ||
        throw(ArgumentError("eta has $(length(etav)) values, expected one per " *
                            "leaf/quadrature point ($(nl * nq2))"))
    BLK = SEMQUAD_KBLK
    nblk = cld(nl, BLK)
    lane = Vector{Float64}(undef, nblk * nq2 * BLK)
    @inbounds for bi in 1:nblk
        lo = (bi - 1) * BLK + 1
        hi = min(nl, bi * BLK)
        tb = (bi - 1) * nq2 * BLK
        for kq in 1:nq2
            kb = tb + (kq - 1) * BLK
            for b in 1:BLK
                # the last block repeats its final leaf: the kernel's padded
                # lane reads the same leaf and is weighted by 0.0
                li = lo + min(b - 1, hi - lo)
                lane[kb + b] = etav[(li - 1) * nq2 + kq]
            end
        end
    end
    scalar = etav isa Vector{Float64} ? etav : collect(etav)
    return SemQuadEtaLane(scalar, lane, nl, nq2)
end

function semquad_eta_lanes(op::AbstractSemQuadKOp, e::SemQuadEtaLane)
    (e.nleaf == op.nleaf && e.nq2 == op.nq * op.nq) ||
        throw(ArgumentError("SemQuadEtaLane was built for $(e.nleaf) leaves x " *
                            "$(e.nq2) quadrature points, but this operator has " *
                            "$(op.nleaf) x $(op.nq * op.nq)"))
    return e
end


"""
    SEMQUAD_MG_ETA_LANES

`true` (the default) has the leaf-blocked kernel read the viscosity through the
block-major lane table of [`SemQuadEtaLane`](@ref) -- one unit-stride
`SEMQUAD_KBLK`-lane read per quadrature point instead of a per-lane gather.
`false` restores the gather form `etav[kofs[b] + kq]` for the A/B; the two read
the same values, so the switch changes the instruction mix only, never a bit.
The switch is consulted only when the eta field
carries a lane table, i.e. never for a plain `Vector{Float64}` field.
"""
const SEMQUAD_MG_ETA_LANES = Ref(true)
