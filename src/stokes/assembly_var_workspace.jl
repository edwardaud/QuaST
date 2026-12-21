# ---------------------------------------------------------------------------
# S4 stage 1: leaf-level parallel assembly
#
# The Stokes assembler walks `su.leaves` in tree order, accumulates one COO
# triplet list (K, optionally Kgeo/Kp, plus B) and one load vector.  That loop
# is embarrassingly parallel over leaves.  `assemble_threads > 1` cuts the leaf
# list into that many *fixed contiguous* blocks, assembles each block into its
# own COO buffers (one per block), and then concatenates the block buffers in
# block-index order.  The result is deterministic run to run: the leaf->block
# assignment and the merge order do not depend on the scheduler.
#
# It is deterministic run to run: the leaf->block assignment and the merge order
# do not depend on the scheduler.  Because the blocks are contiguous and merged
# in block order, the concatenated COO sequence is exactly the serial leaf
# sequence, so K/Kgeo/Kp/B come out bitwise equal to the serial path (measured;
# G181 only requires <=1e-15 relative).  The one place the summation order does
# change is the load vector: each block accumulates its own `fv` and the block
# sums are then added in order, so `fv` (and hence `fr` and the solution) can
# differ at round-off.  `assemble_threads=1` (the default) keeps the whole path
# bit for bit, so the G150 snapshot still pins direct-solver round-off.
# ---------------------------------------------------------------------------

struct SemQuadAsmScratch
    phi::Vector{Float64}
    gx::Vector{Float64}
    gz::Vector{Float64}
    Kloc::Matrix{Float64}
    Kgloc::Matrix{Float64}
    Bloc::Matrix{Float64}
    floc::Vector{Float64}
    Kploc::Matrix{Float64}
end

struct SemQuadAsmBuf
    IK::Vector{Int}
    JK::Vector{Int}
    VK::Vector{Float64}
    IB::Vector{Int}
    JB::Vector{Int}
    VB::Vector{Float64}
    IG::Vector{Int}
    JG::Vector{Int}
    VG::Vector{Float64}
    IP::Vector{Int}
    JP::Vector{Int}
    VP::Vector{Float64}
    fv::Vector{Float64}
    etaq::Vector{Float64}
    scr::SemQuadAsmScratch
end

# Everything the leaf kernel needs that is not a leaf or a buffer.
#
# `mf_path` is the matrix-free branch: the leaf loop then skips the local
# stiffness block **and** the viscosity closure (both only feed `K`/`Kgeo`/
# `Kp`), so the assembler produces `B`, `fv` and the constraint-free geometry
# data without paying for the operator the caller never stores or forms.
#
# `geo_coef`/`dp_coef` are **type parameters**, not `Union{Nothing,Function}`
# fields. A function *field* is not specialised: the
# `semquad_rho` bug), so `geo_coef(x,y,edot)` inferred as `Any` and the Kgeo
# accumulation `Kgloc[k,l] += gc * Tux_k * Dux_l * w` was a boxed multiplication
# inside the innermost `(k,l)` loop: measured 13.0 of the 15.0 ms of the Kgeo
# branch and 336 MB of the 831 MB allocated by 3 Newton steps (docs/
# NEWTON_AUDIT.md).  With the parameter the call is concrete, `gc::Float64` and
# the loop is monomorphic; the arithmetic (and therefore the result) is
# unchanged, G202 pins it bitwise against the pre-fix worktree.
#
# `elastic` is the same kind of type parameter: `nothing` (the default and every
# `shear_modulus = 0` run) makes the 2b elastic-force branch below compile out
# entirely, so the historical load vector is untouched bit for bit; when it is a
# 3-tuple of nodal Q2 stress components the branch is monomorphic too.
struct SemQuadAsmCfg{G,D,E}
    a2::Float64
    deviatoric::Bool
    mf_path::Bool
    geo_u::Union{Nothing,Vector{Float64}}
    geo_coef::G
    geo_spd_safety::Float64
    dp_u::Union{Nothing,Vector{Float64}}
    dp_pfield::Union{Nothing,Vector{Float64}}
    dp_coef::D
    elastic::E
end

# The historical 9-argument positional form (G181/G188/G202 build it): no
# elastic force term, i.e. the pre-2b-coupling assembly.
SemQuadAsmCfg(a2::Float64, deviatoric::Bool, mf_path::Bool,
              geo_u, geo_coef, geo_spd_safety::Float64, dp_u, dp_pfield,
              dp_coef) =
    SemQuadAsmCfg(a2, deviatoric, mf_path, geo_u, geo_coef, geo_spd_safety,
                  dp_u, dp_pfield, dp_coef, nothing)

function _semquad_asm_buf(nleaf::Int, nv::Int, npq::Int, Nu2::Int;
                          has_K::Bool, has_geo::Bool, has_dp::Bool,
                          nq::Int=0, has_eta::Bool=false)
    IK = Int[]; JK = Int[]; VK = Float64[]
    if has_K
        # Exact counts (4*nv^2 velocity entries per leaf); this is purely an
        # allocation hint, the push! order is unchanged.
        sizehint!(IK, 4 * nv * nv * nleaf)
        sizehint!(JK, 4 * nv * nv * nleaf)
        sizehint!(VK, 4 * nv * nv * nleaf)
    end
    IB = Int[]; JB = Int[]; VB = Float64[]
    sizehint!(IB, 2 * npq * nv * nleaf)
    sizehint!(JB, 2 * npq * nv * nleaf)
    sizehint!(VB, 2 * npq * nv * nleaf)
    IG = Int[]; JG = Int[]; VG = Float64[]
    if has_geo
        sizehint!(IG, 4 * nv * nv * nleaf)
        sizehint!(JG, 4 * nv * nv * nleaf)
        sizehint!(VG, 4 * nv * nv * nleaf)
    end
    IP = Int[]; JP = Int[]; VP = Float64[]
    if has_dp
        sizehint!(IP, 2 * npq * nv * nleaf)
        sizehint!(JP, 2 * npq * nv * nleaf)
        sizehint!(VP, 2 * npq * nv * nleaf)
    end
    n2v = 2 * nv
    scr = SemQuadAsmScratch(zeros(Float64, nv), zeros(Float64, nv),
                            zeros(Float64, nv),
                            zeros(Float64, n2v, n2v),
                            zeros(Float64, n2v, n2v),
                            zeros(Float64, npq, n2v),
                            zeros(Float64, n2v),
                            zeros(Float64, n2v, npq))
    etaq = (has_eta && nq > 0) ? Vector{Float64}(undef, nleaf * nq * nq) : Float64[]
    return SemQuadAsmBuf(IK, JK, VK, IB, JB, VB, IG, JG, VG, IP, JP, VP,
                         zeros(Float64, Nu2), etaq, scr)
end

