"""
    SEMQUAD_KBLK

Leaves per blocked kernel pass (stage D).  The block index is the innermost
loop index, so the `(p+1)^2` and `nq^2` inner loops become unit-stride vector
operations across `SEMQUAD_KBLK` independent leaves; the leaf-specific scalars
(`2/hx`, `2/hy`, `hx hy/4`, `eta`) are gathered into length-`BLK` vectors first.

**32, not 8**: at `BLK = 8` LLVM fully unrolls the
8-lane loop into scalar `vaddsd`/`vmulsd` and the kernel is 2.0-2.4x slower
than at 16-32 lanes, where the loop survives to the vectoriser and becomes
`vaddpd`/`vmulpd`/`vsubpd` (4-wide AVX2).  32 is the measured best (1 thread,
F: raw apply 2 150 us at 8, 835 at 16, 789 at 32, 891 at 64).  A short final
block is padded with a zero-weight copy of its last leaf, so the padded lanes
contribute exactly `0.0` and the result stays bitwise (G180).
"""
const SEMQUAD_KBLK = 32

# ============================================================================
# S3 / MF-1: matrix-free velocity stiffness `K * v`
# ============================================================================
#
# The assembled `K` of `solve_semquad_stokes_var` is a sum of leaf-local
# operators, and each leaf-local operator is a *tensor product* of 1-D GLL
# operators in the two grid directions.  Nothing about the apply needs the
# matrix: gather the `(p+1)^2` nodal values of each leaf, contract them to the
# four velocity-gradient components at the Gauss points, multiply by the local
# viscosity, and contract back.  That is `O(nq^2 n^2)` work per leaf
# (`n = p+1`, `nq = p+2`) instead of streaming a dense `2n^2 x 2n^2` block.
#
# The quadrature is the *same* Gauss-Legendre rule the assembler uses
# (`make_fedata(p, ss.q)`), and the viscosity is sampled at the same points, so
# `semquad_apply_K!` reproduces `K * v` to round-off for an arbitrary viscosity
# field -- not only for constant eta.  That exactness is what lets the MG
# hierarchy replace the sparse operator outright (MF-3) without changing the
# preconditioner's spectrum.
#
# Hanging constraints are *not* baked in: the operator is the unconstrained
# one, and the caller restricts/prolongs with the existing `Cu`/`Cp`
# (`semquad_apply_Kred!` does `Cu' * (K * (Cu * v))`), so `C'AC` is never
# formed.
#
# Performance: the innermost loop is always one of the Gauss-point directions
# (`nq` long), `phiT`/`dphiT` hold the transposed 1-D tables that the
# accumulation stage needs, and the leaf operator is specialised on the *static*
# polynomial degree (`Val(n)`), which lets LLVM unroll the length-`nq` loops
# (measured: 1.7x over the runtime-sized version, 0.31 ms vs 0.54 ms per apply
# at p=4 on 256 leaves).  The leaf-blocked kernel over `SEMQUAD_KBLK` lanes is
# `_semquad_kn_blk_core!` (stage D); its width is set so the lane axis survives
# to the vectoriser.  The remaining cost is the
# gather/scatter, which stays scalar because a scatter has loop-carried
# dependences through shared nodes.

"""
    AbstractSemQuadKOp

Supertype of the leaf-local matrix-free velocity operators:

* [`SemQuadKOp`](@ref) — the historical box operator, whose per-leaf data are
  the seven box scalars (`2/hx`, `2/hy`, `hx*hy/4`) and the historical point
  map.  Its kernel bodies are the current expressions, character for character
  (GEOM_DESIGN §4: the box path must stay bitwise identical);
* [`SemQuadKOpMapped`](@ref) — the mapped operator of cut 5, whose per-leaf data
  are the cached `det J` and `J^{-T}` arrays plus the physical quadrature points.

Keeping them as two concrete types is what lets every kernel method be a
separate body (the box body is never routed through the general Jacobian,
GEOM_DESIGN §4.3 F1/F5), while the gather/scatter, the eta sampling/lanes, the
threaded block partition and the MG plumbing are shared: they only read the
common fields that both structs declare with the same names.
"""
abstract type AbstractSemQuadKOp end

"""
    SemQuadKOp

Leaf-local geometry and 1-D basis data for the matrix-free velocity stiffness.
`ids[:, lf]` are the velocity-node ids of leaf `lf` in the assembler's
`(j-1)*n + i` order, `ihx`/`ihy` the `2/h` reference-to-physical scalings, and
`xq`/`yq` the quadrature-point coordinates (used only when the viscosity is
supplied as a function).
"""
struct SemQuadKOp <: AbstractSemQuadKOp
    p::Int
    n::Int
    q::Int
    nq::Int
    deviatoric::Bool
    nleaf::Int
    N::Int
    gl_w::Vector{Float64}
    phi::Matrix{Float64}                 # n x nq, basis values at Gauss points
    dphi::Matrix{Float64}                # n x nq, basis derivatives
    phiT::Matrix{Float64}                # nq x n, transposed (accumulation)
    dphiT::Matrix{Float64}
    ids::Matrix{Int}                     # n*n x nleaf
    ihx::Vector{Float64}                 # 2/hx per leaf
    ihy::Vector{Float64}                 # 2/hy per leaf
    wfac::Vector{Float64}                # hx*hy/4 per leaf
    xq::Vector{Float64}                  # nleaf*nq*nq quadrature coordinates
    yq::Vector{Float64}
    blk::Int                             # leaves per blocked kernel (0 = scalar)
end

"""
    SemQuadKOpMapped

Leaf-local data of the **mapped** matrix-free velocity stiffness (cut 5).  It
carries the same gather/scatter and 1-D basis tables as [`SemQuadKOp`](@ref), but
instead of the box scalars it holds the per-leaf/per-quadrature-point metric
from the geometry cache (GEOM_DESIGN §2.5/§2.6):

* `detJ[k]` — the volume factor `det J` at quadrature point `k`;
* `j11..j22[k]` — the four entries of `J^{-T}` in the cut-1 order
  `(xi_x, eta_x, xi_y, eta_y)`;
* `xq/yq[k]` — the physical quadrature point (only for sampling a viscosity
  function, exactly like the box operator's `xq`/`yq`).

The arrays are flat and leaf-major (`(li-1)*nq^2 + k`), so the mapped kernels
index precomputed `Vector{Float64}`s and never evaluate the map inside a loop.
"""
struct SemQuadKOpMapped <: AbstractSemQuadKOp
    p::Int
    n::Int
    q::Int
    nq::Int
    deviatoric::Bool
    nleaf::Int
    N::Int
    gl_w::Vector{Float64}
    phi::Matrix{Float64}
    dphi::Matrix{Float64}
    phiT::Matrix{Float64}
    dphiT::Matrix{Float64}
    ids::Matrix{Int}
    detJ::Vector{Float64}                # nleaf*nq*nq
    j11::Vector{Float64}
    j12::Vector{Float64}
    j21::Vector{Float64}
    j22::Vector{Float64}
    xq::Vector{Float64}
    yq::Vector{Float64}
    blk::Int
    axisym::Bool
end

SemQuadKOpMapped(p::Int, n::Int, q::Int, nq::Int, deviatoric::Bool,
                 nleaf::Int, N::Int, gl_w::Vector{Float64},
                 phi::Matrix{Float64}, dphi::Matrix{Float64},
                 phiT::Matrix{Float64}, dphiT::Matrix{Float64},
                 ids::Matrix{Int}, detJ::Vector{Float64},
                 j11::Vector{Float64}, j12::Vector{Float64},
                 j21::Vector{Float64}, j22::Vector{Float64},
                 xq::Vector{Float64}, yq::Vector{Float64}, blk::Int) =
    SemQuadKOpMapped(p, n, q, nq, deviatoric, nleaf, N, gl_w, phi, dphi,
                     phiT, dphiT, ids, detJ, j11, j12, j21, j22, xq, yq,
                     blk, false)

# The two concrete operator types as a small union: the caches and the MG
# hierarchy store operators in heterogeneous containers, and a `Union` of two
# concrete types lets the compiler union-split the kernel call (a *type-stable*
# dispatch, measured 0 B per apply) where an `::AbstractSemQuadKOp` annotation
# would force a dynamic dispatch (measured 96 B per MG apply, i.e. the box path
# would have regressed against G222's zero-allocation assertion).
const AnySemQuadKOp = Union{SemQuadKOp,SemQuadKOpMapped}

"""
    SemQuadKScratch

The `SEMQUAD_KBLK`-lane scratch of the leaf-blocked kernel: the gathered nodal
values of one block, its velocity gradients at the Gauss points, the
tensor-product intermediate, the weighted gradients and the leaf-local output.
`SemQuadKWork` owns one instance for the serial path; the threaded path
(`SemQuadKPar`, S5-2) owns one per leaf block, so two threads never share a
lane buffer.
"""
struct SemQuadKScratch
    bxv::Matrix{Float64}                 # (BLK, n*n) gathered nodal x values
    bzv::Matrix{Float64}                 # (BLK, n*n) gathered nodal z values
    buxx::Array{Float64,3}               # (BLK, nq, nq) du_x/dx at Gauss points
    buxy::Array{Float64,3}               # (BLK, nq, nq) du_x/dy
    buzx::Array{Float64,3}               # (BLK, nq, nq) du_z/dx
    buzy::Array{Float64,3}               # (BLK, nq, nq) du_z/dy
    bt1::Array{Float64,3}                # (BLK, n, nq) tensor-product work
    bF::Array{Float64,3}                 # (BLK, nq, nq) weighted gradients
    # Cut-5 mapped kernels only; `nothing` on the box path so the box solver
    # allocates exactly the historical scratch (the mapped bodies assert them
    # non-nothing at their first use).
    bF2::Union{Nothing,Array{Float64,3}} # (BLK, nq, nq)
    bF3::Union{Nothing,Array{Float64,3}}
    bF4::Union{Nothing,Array{Float64,3}}
    box::Array{Float64,3}                # (BLK, n, n) leaf-local x output
    boz::Array{Float64,3}                # (BLK, n, n) leaf-local z output
    bshx::Vector{Float64}                # (BLK) 2/hx per block lane
    bshy::Vector{Float64}                # (BLK) 2/hy per block lane
    bswf::Vector{Float64}                # (BLK) hx hy / 4 per block lane
    bone::Vector{Float64}                # (BLK) 1.0, the unit contraction scale
    bkofs::Vector{Int}                   # (BLK) per-lane offset into etav
end

"""
    SemQuadKScratch(n, nq; mapped=false)

The SIMD-block scratch buffers.  `mapped=true` additionally allocates the three
extra weighted-gradient planes the cut-5 mapped blocked kernel needs; the box
kernel keeps the historical set (`mapped=false`), so a box hierarchy build or
apply allocates no mapped-only scratch (measured: exactly the pre-cut-5 bytes).
"""
function SemQuadKScratch(n::Int, nq::Int; mapped::Bool=false)
    B = SEMQUAD_KBLK
    xs = mapped ? (zeros(B, nq, nq), zeros(B, nq, nq), zeros(B, nq, nq)) :
                  (nothing, nothing, nothing)
    SemQuadKScratch(zeros(B, n * n), zeros(B, n * n),
                    zeros(B, nq, nq), zeros(B, nq, nq), zeros(B, nq, nq),
                    zeros(B, nq, nq), zeros(B, n, nq), zeros(B, nq, nq),
                    xs[1], xs[2], xs[3],
                    zeros(B, n, n), zeros(B, n, n),
                    zeros(Float64, B), zeros(Float64, B), zeros(Float64, B),
                    ones(Float64, B), zeros(Int, B))
end

"""
    SemQuadKWork

Preallocated scratch for `semquad_apply_K!`; one per operator, reused by every
smoother sweep so the apply does not allocate.

`bs` is the leaf-blocked scratch of the SIMD kernel (stage D) and is used by the
serial path only; the threaded path holds one `SemQuadKScratch` per block in
`SemQuadKPar` instead.
"""
struct SemQuadKWork
    xv::Matrix{Float64}
    zv::Matrix{Float64}
    uxx::Matrix{Float64}
    uxy::Matrix{Float64}
    uzx::Matrix{Float64}
    uzy::Matrix{Float64}
    t1::Matrix{Float64}
    t2::Matrix{Float64}
    F::Matrix{Float64}
    # Cut-5 mapped kernels only (`nothing` on the box path: the box assembler,
    # hierarchy build and apply allocate exactly the historical scratch).
    F2::Union{Nothing,Matrix{Float64}}
    F3::Union{Nothing,Matrix{Float64}}
    F4::Union{Nothing,Matrix{Float64}}
    ox::Matrix{Float64}
    oz::Matrix{Float64}
    full::Vector{Float64}
    op_out::Vector{Float64}
    bs::SemQuadKScratch
end

function SemQuadKWork(n::Int, nq::Int, N2::Int; mapped::Bool=false)
    Fs = mapped ? (zeros(nq, nq), zeros(nq, nq), zeros(nq, nq)) :
                  (nothing, nothing, nothing)
    SemQuadKWork(zeros(n, n), zeros(n, n), zeros(nq, nq), zeros(nq, nq),
                 zeros(nq, nq), zeros(nq, nq), zeros(n, nq), zeros(n, nq),
                 zeros(nq, nq), Fs[1], Fs[2], Fs[3],
                 zeros(n, n), zeros(n, n), zeros(N2), zeros(N2),
                 SemQuadKScratch(n, nq; mapped=mapped))
end

"""
    SemQuadKWork(op::AbstractSemQuadKOp)

Scratch sized for `op`, with the cut-5 mapped-only buffers allocated iff the
operator is mapped.  This is the constructor the solve/hierarchy builders use, so
a box run allocates exactly the pre-cut-5 scratch and a mapped run has everything
its kernel needs.
"""
function SemQuadKWork(op::AbstractSemQuadKOp)
    return SemQuadKWork(op.n, op.nq, 2 * op.N;
                        mapped = op isa SemQuadKOpMapped)
end

function SemQuadKOp(p::Int, n::Int, q::Int, nq::Int, deviatoric::Bool, nl::Int, N::Int,
                    gl_w::Vector{Float64}, phi::Matrix{Float64},
                    dphi::Matrix{Float64}, phiT::Matrix{Float64},
                    dphiT::Matrix{Float64}, ids::Matrix{Int},
                    ihx::Vector{Float64}, ihy::Vector{Float64},
                    wfac::Vector{Float64}, xq::Vector{Float64}, yq::Vector{Float64})
    SemQuadKOp(p, n, q, nq, deviatoric, nl, N, gl_w, phi, dphi, phiT, dphiT,
               ids, ihx, ihy, wfac, xq, yq, SEMQUAD_KBLK)
end

const SEMQUAD_KOP_CACHE = Dict{Any,AnySemQuadKOp}()

"""
    _semquad_kop_key(ss, qt, deviatoric) -> Tuple

The cache key of [`semquad_kop`](@ref): the historical layout/degree fields, the
leaf-set fingerprint and (cut 5) the geometry stamp.  Exposed so the gate can
assert that two geometries on one tree give two distinct keys (and that the
pre-cut key, which lacks the stamp, did not).
"""
function _semquad_kop_key(ss::SemStokes, qt::Quadtree, deviatoric::Bool)
    su = ss.su
    return (ss.p, ss.q, qt.nx0, qt.ny0, qt.Lx, deviatoric,
            length(qt.leaves), hash(qt.leaves), geometry_stamp(su.geom))
end

"""
    semquad_kop(ss, qt; deviatoric=false) -> AbstractSemQuadKOp

Build (or fetch from cache) the leaf-local data of the matrix-free `K`.

The cache key is the historical `(p, q, nx0, ny0, Lx, deviatoric, nleaf,
leafhash)` **plus the geometry stamp** (GEOM_DESIGN §2.5; cut 5).  Without the
geometry the same tree under two geometries (`CartesianBox` and an annulus, or
two validation geometries) would share one operator: a mapped space would get a
box operator or vice versa — the collision class §8 risk 5 warns about and G271
(d) measures.  The box and the mapped geometry also produce different *types*
(`SemQuadKOp` vs `SemQuadKOpMapped`), so a wrong hit is a wrong operator, not a
wrong buffer.

Invalidation rule: the operator is a pure function of the key (tree leaf set,
layout, degree, viscosity input is passed to the apply, not stored here) and the
entry is never invalidated in place; a tree change or a geometry change is a new
key.  `empty!(SEMQUAD_KOP_CACHE)` (or the process exit) is the only clearing
operation, as before.
"""
function semquad_kop(ss::SemStokes, qt::Quadtree; deviatoric::Bool=false)
    key = _semquad_kop_key(ss, qt, deviatoric)
    cache = current_context().kop_cache
    if haskey(cache, key)
        return cache[key]::AnySemQuadKOp
    end
    op = ss.su.geom isa CartesianBox ?
         _semquad_kop_box(ss, qt, deviatoric) :
         _semquad_kop_mapped(ss, qt, deviatoric)
    cache[key] = op
    return op
end

# Historical box body: the seven box scalars per leaf and the historical point
# map, character for character (GEOM_DESIGN E6).  Never reachable through the
# mapped branch below.
function _semquad_kop_box(ss::SemStokes, qt::Quadtree, deviatoric::Bool)
    su = ss.su
    p = ss.p
    q = ss.q
    fd = make_fedata(p, q)
    n = p + 1
    nq = fd.nq
    leaves = sort(collect(qt.leaves))
    nl = length(leaves)
    ids = Matrix{Int}(undef, n * n, nl)
    ihx = Vector{Float64}(undef, nl)
    ihy = Vector{Float64}(undef, nl)
    wfac = Vector{Float64}(undef, nl)
    xq = Vector{Float64}(undef, nl * nq * nq)
    yq = Vector{Float64}(undef, nl * nq * nq)
    for (li, lf) in enumerate(leaves)
        hx = leaf_hx(su, lf[1]); hy = leaf_hy(su, lf[1])
        x0 = lf[2] * hx; y0 = lf[3] * hy
        uids = su.elem[lf]
        for idx in 1:(n * n)
            ids[idx, li] = uids[idx]
        end
        ihx[li] = 2.0 / hx; ihy[li] = 2.0 / hy; wfac[li] = 0.25 * hx * hy
        k = (li - 1) * nq * nq
        for qy in 1:nq, qx in 1:nq
            k += 1
            xq[k] = x0 + 0.5 * (fd.gl_x[qx] + 1.0) * hx
            yq[k] = y0 + 0.5 * (fd.gl_x[qy] + 1.0) * hy
        end
    end
    return SemQuadKOp(p, n, q, nq, deviatoric, nl, su.N, fd.gl_w,
                      copy(fd.phi_v), copy(fd.dphi_v),
                      Matrix(transpose(fd.phi_v)), Matrix(transpose(fd.dphi_v)),
                      ids, ihx, ihy, wfac, xq, yq, SEMQUAD_KBLK)
end

# Mapped body: the per-leaf/per-quadrature-point metric from the geometry cache
# (GEOM_DESIGN §2.5/§2.6).  The leaf order is the cache's canonical sorted order,
# which is also the box operator's `sort(collect(qt.leaves))` order.
function _semquad_kop_mapped(ss::SemStokes, qt::Quadtree, deviatoric::Bool)
    su = ss.su
    g = su.geom
    p = ss.p
    q = ss.q
    fd = make_fedata(p, q)
    n = p + 1
    nq = fd.nq
    n2 = nq * nq
    table = _geom_cache(g, su, fd)
    lm = @atomic :acquire table.lm
    lm === nothing && (lm = _ensure_leaf_metrics!(table))
    leaves = table.leaves
    nl = length(leaves)
    nl == length(qt.leaves) ||
        throw(ArgumentError("the mapped operator's space has $(nl) leaves but " *
                            "the tree has $(length(qt.leaves))"))
    ids = Matrix{Int}(undef, n * n, nl)
    detJ = Vector{Float64}(undef, nl * n2)
    j11 = Vector{Float64}(undef, nl * n2)
    j12 = Vector{Float64}(undef, nl * n2)
    j21 = Vector{Float64}(undef, nl * n2)
    j22 = Vector{Float64}(undef, nl * n2)
    xq = Vector{Float64}(undef, nl * n2)
    yq = Vector{Float64}(undef, nl * n2)
    @inbounds for li in 1:nl
        lf = leaves[li]
        uids = su.elem[lf]
        for idx in 1:(n * n)
            ids[idx, li] = uids[idx]
        end
        m = (lm::Vector{MappedLeafMetric})[table.index[lf]]
        k0 = (li - 1) * n2
        for k in 1:n2
            detJ[k0 + k] = m.detJ[k]
            j11[k0 + k] = m.jinv[1][k]
            j12[k0 + k] = m.jinv[2][k]
            j21[k0 + k] = m.jinv[3][k]
            j22[k0 + k] = m.jinv[4][k]
            xq[k0 + k] = m.xq[k]
            yq[k0 + k] = m.yq[k]
        end
    end
    return SemQuadKOpMapped(p, n, q, nq, deviatoric, nl, su.N, fd.gl_w,
                            copy(fd.phi_v), copy(fd.dphi_v),
                            Matrix(transpose(fd.phi_v)),
                            Matrix(transpose(fd.dphi_v)), ids,
                            detJ, j11, j12, j21, j22, xq, yq, SEMQUAD_KBLK,
                            g isa AxisymmetricShell)
end

