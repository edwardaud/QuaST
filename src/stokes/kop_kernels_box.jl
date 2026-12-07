# Matrix-free velocity stiffness element kernels on `CartesianBox` (byte-pinned).

# dest[qx,qy] = sb*sc * sum_{i,j} A[i,j] * B[i,qx] * C[j,qy]
# (one tensor-product gradient contraction; qy is the innermost index)
@inline function _semquad_contract!(dest::Matrix{Float64}, A::Matrix{Float64},
                                    B::Matrix{Float64}, C::Matrix{Float64},
                                    sb::Float64, sc::Float64,
                                    tmp::Matrix{Float64}, ::Val{N}) where {N}
    nq = N + 1
    @inbounds begin
        for qy in 1:nq, i in 1:N
            tmp[i, qy] = 0.0
        end
        for j in 1:N, i in 1:N
            a = A[i, j]
            for qy in 1:nq
                tmp[i, qy] += a * C[j, qy]
            end
        end
        for qy in 1:nq, i in 1:N
            tmp[i, qy] *= sc
        end
        for qy in 1:nq, qx in 1:nq
            dest[qx, qy] = 0.0
        end
        for qx in 1:nq, i in 1:N
            b = B[i, qx] * sb
            for qy in 1:nq
                dest[qx, qy] += tmp[i, qy] * b
            end
        end
    end
    return nothing
end

# dest[i,j] += sum_{qx,qy} B[i,qx] * F[qx,qy] * CT[qy,j]
# (one tensor-product accumulation; j is the innermost index)
@inline function _semquad_accum!(dest::Matrix{Float64}, B::Matrix{Float64},
                                 F::Matrix{Float64}, CT::Matrix{Float64},
                                 tmp::Matrix{Float64}, ::Val{N}) where {N}
    nq = N + 1
    @inbounds begin
        for qy in 1:nq, i in 1:N
            tmp[i, qy] = 0.0
        end
        for qx in 1:nq, i in 1:N
            b = B[i, qx]
            for qy in 1:nq
                tmp[i, qy] += b * F[qx, qy]
            end
        end
        for qy in 1:nq, i in 1:N
            t = tmp[i, qy]
            for j in 1:N
                dest[i, j] += t * CT[qy, j]
            end
        end
    end
    return nothing
end


# dest[b,qx,qy] = sb[b]*sc[b] * sum_{i,j} A[b,(j-1)N+i] * B[i,qx] * C[j,qy]
@inline function _semquad_contract_blk!(dest::Array{Float64,3},
                                        A::Matrix{Float64},
                                        B::Matrix{Float64}, C::Matrix{Float64},
                                        sb::Vector{Float64}, sc::Vector{Float64},
                                        tmp::Array{Float64,3},
                                        ::Val{N}) where {N}
    nq = N + 1
    @inbounds begin
        for qy in 1:nq, i in 1:N
            @simd ivdep for b in 1:SEMQUAD_KBLK
                tmp[b, i, qy] = 0.0
            end
            for j in 1:N
                c = C[j, qy]
                @simd ivdep for b in 1:SEMQUAD_KBLK
                    tmp[b, i, qy] += A[b, (j - 1) * N + i] * c
                end
            end
            @simd ivdep for b in 1:SEMQUAD_KBLK
                tmp[b, i, qy] *= sc[b]
            end
        end
        for qy in 1:nq, qx in 1:nq
            @simd ivdep for b in 1:SEMQUAD_KBLK
                dest[b, qx, qy] = 0.0
            end
            for i in 1:N
                bi = B[i, qx]
                @simd ivdep for b in 1:SEMQUAD_KBLK
                    dest[b, qx, qy] += tmp[b, i, qy] * (bi * sb[b])
                end
            end
        end
    end
    return nothing
end

# dest[b,(j-1)N+i] += sum_{qx,qy} B[i,qx] * F[b,qx,qy] * CT[qy,j]
@inline function _semquad_accum_blk!(dest::Array{Float64,3}, B::Matrix{Float64},
                                     F::Array{Float64,3}, CT::Matrix{Float64},
                                     tmp::Array{Float64,3},
                                     ::Val{N}) where {N}
    nq = N + 1
    @inbounds begin
        for qy in 1:nq, i in 1:N
            @simd ivdep for b in 1:SEMQUAD_KBLK
                tmp[b, i, qy] = 0.0
            end
            for qx in 1:nq
                bi = B[i, qx]
                @simd ivdep for b in 1:SEMQUAD_KBLK
                    tmp[b, i, qy] += bi * F[b, qx, qy]
                end
            end
        end
        for qy in 1:nq, i in 1:N
            for j in 1:N
                ctj = CT[qy, j]
                @simd ivdep for b in 1:SEMQUAD_KBLK
                    dest[b, (j - 1) * N + i] += tmp[b, i, qy] * ctj
                end
            end
        end
    end
    return nothing
end

# The SEMQUAD_KBLK leaves of one block; `nb < BLK` at the end of the leaf list.
# A short final block is padded with a zero-weight copy of its last leaf.
function _semquad_apply_K_blk!(out::Vector{Float64}, op::SemQuadKOp,
                               etav::AbstractVector{Float64},
                               v::AbstractVector{Float64}, work::SemQuadKWork,
                               nb::Int)
    nb = clamp(nb, 1, SEMQUAD_KBLK)
    n = op.n
    n == 2 && return _semquad_kn_blk!(out, op, etav, v, work, nb, Val(2))
    n == 3 && return _semquad_kn_blk!(out, op, etav, v, work, nb, Val(3))
    n == 4 && return _semquad_kn_blk!(out, op, etav, v, work, nb, Val(4))
    n == 5 && return _semquad_kn_blk!(out, op, etav, v, work, nb, Val(5))
    n == 6 && return _semquad_kn_blk!(out, op, etav, v, work, nb, Val(6))
    n == 7 && return _semquad_kn_blk!(out, op, etav, v, work, nb, Val(7))
    n == 8 && return _semquad_kn_blk!(out, op, etav, v, work, nb, Val(8))
    return _semquad_kn_blk!(out, op, etav, v, work, nb, Val(n))
end

"""
    _semquad_kn_blk!(out, op, etav, v, work, nb, ::Val{N})

Leaf-blocked matrix-free velocity stiffness: the same operator as
`_semquad_kn!`, `SEMQUAD_KBLK` leaves per pass with the block index innermost.
Every inner loop has the *constant* trip count `SEMQUAD_KBLK` (the final block
is padded with zero-weight leaves), which is what lets LLVM vectorise across the
block and unroll the `(p+1)^2` / `nq^2` loops.

The per-leaf arithmetic (contraction order, accumulation order) is unchanged, so
the result is **bitwise** identical to the scalar kernel -- G180 checks it.
"""
@noinline function _semquad_kn_blk!(out::Vector{Float64}, op::SemQuadKOp,
                          etav::AbstractVector{Float64},
                          v::AbstractVector{Float64}, work::SemQuadKWork,
                          nbmax::Int, ::Val{N}) where {N}
    return _semquad_kn_blk_core!(out, nothing, nothing, op, etav, v, work.bs,
                                 1, op.nleaf, nbmax, Val(N), Val(false))
end

"""
    _semquad_kn_blk_store!(op, etav, v, scr, lo, hi, elx, elz, ::Val{N})

The element-buffer form of `_semquad_kn_blk!`: process the leaves `lo:hi` of
the block `scr` and write each leaf's element vector into the columns
`lo:hi` of `elx`/`elz` (each `(n*n) x nleaf`, leaf-major) **instead of**
scattering into the node vector.  The arithmetic is the same code
(`_semquad_kn_blk_core!` with `Val(true)`), so the element vectors are bitwise
the ones the serial kernel would have added.  The caller scatters them serially
in leaf order (`_semquad_scatter_elts!`); see `SemQuadKPar`.
"""
@noinline function _semquad_kn_blk_store!(op::SemQuadKOp, etav::AbstractVector{Float64},
                                v::AbstractVector{Float64},
                                scr::SemQuadKScratch, lo::Int, hi::Int,
                                elx::Matrix{Float64}, elz::Matrix{Float64},
                                ::Val{N}) where {N}
    return _semquad_kn_blk_core!(nothing, elx, elz, op, etav, v, scr, lo, hi,
                                 SEMQUAD_KBLK, Val(N), Val(true))
end

# The shared body of the serial blocked kernel and of the threaded
# element-buffer kernel.  `STORE=false` scatters the leaf-local vectors straight
# into `out` (the serial path, unchanged and bitwise); `STORE=true` writes them
# into the `li`-th column of `elx`/`elz`, and `out`/`elx`/`elz` that are not used
# are `nothing` (the branch is on a `Val`, so it disappears at compile time).
function _semquad_kn_blk_core!(out::Union{Vector{Float64},Nothing},
                               elx::Union{Matrix{Float64},Nothing},
                               elz::Union{Matrix{Float64},Nothing},
                               op::SemQuadKOp, etav::AbstractVector{Float64},
                               v::AbstractVector{Float64},
                               scr::SemQuadKScratch, lo::Int, hi::Int,
                               nbmax::Int, ::Val{N},
                               ::Val{STORE}) where {N,STORE}
    # The eta read is the only difference between the two kernel forms and it is
    # a pure addressing choice: with a lane table the
    # lane axis is unit stride, so LLVM emits a vector load instead of the
    # per-lane `vgather` over `etav[kofs[b] + kq]`.  Both read the same
    # `Float64`s, so the result is bitwise (G225).  `SEMQUAD_MG_ETA_LANES =
    # false` picks the gather form for the A/B; a plain `Vector` field has no
    # table and always takes it.
    if etav isa SemQuadEtaLane && current_context().mg_eta_lanes[]
        return _semquad_kn_blk_body!(out, elx, elz, op, etav.lane, v, scr,
                                     lo, hi, nbmax, Val(N), Val(STORE),
                                     Val(true))
    end
    return _semquad_kn_blk_body!(out, elx, elz, op, etav, v, scr, lo, hi,
                                 nbmax, Val(N), Val(STORE), Val(false))
end

# `LANE=true`: eta of lane `b` of block `bi` comes from the block-major lane
# table `etab[(bi-1)*nq2*BLK + (kq-1)*BLK + b]` (unit stride in `b`);
# `LANE=false`: from the leaf-major field `etab[kofs[b] + kq]` (per-lane gather).
@noinline function _semquad_kn_blk_body!(out::Union{Vector{Float64},Nothing},
                               elx::Union{Matrix{Float64},Nothing},
                               elz::Union{Matrix{Float64},Nothing},
                               op::SemQuadKOp, etab::AbstractVector{Float64},
                               v::AbstractVector{Float64},
                               scr::SemQuadKScratch, lo::Int, hi::Int,
                               nbmax::Int, ::Val{N}, ::Val{STORE},
                               ::Val{LANE}) where {N,STORE,LANE}
    BLK = SEMQUAD_KBLK
    nq = N + 1
    N_ = op.N
    n2 = N * N
    nq2 = nq * nq
    phi = op.phi; dphi = op.dphi; phiT = op.phiT; dphiT = op.dphiT
    gl_w = op.gl_w
    ids = op.ids
    a2 = op.deviatoric ? 4.0 / 3.0 : 2.0
    c2 = op.deviatoric ? 2.0 / 3.0 : 0.0
    xv = scr.bxv; zv = scr.bzv
    uxx = scr.buxx; uxy = scr.buxy; uzx = scr.buzx; uzy = scr.buzy
    t1 = scr.bt1
    F = scr.bF; ox = scr.box; oz = scr.boz
    ihx = op.ihx; ihy = op.ihy; wfac = op.wfac
    # per-leaf scalars and per-leaf offsets into `etav`, gathered once.  These
    # live in the scratch (not `zeros(BLK)` here) so the apply is allocation-free.
    shx = scr.bshx; shy = scr.bshy
    swf = scr.bswf
    one = scr.bone
    kofs = scr.bkofs
    STORE || fill!(out, 0.0)
    @inbounds for lb in lo:BLK:hi
        nb = min(BLK, hi - lb + 1)
        lplast = lb + nb - 1
        # lane-table base of this block.  `lb` is on the `SEMQUAD_KBLK` block
        # grid: the serial call starts at 1 and the threaded chunk bounds are
        # block-aligned (`SemQuadKPar`), so `(lb-1) ÷ BLK` is the block index.
        tbase = LANE ? (((lb - 1) ÷ BLK) * (nq2 * BLK)) : 0
        for b in 1:BLK
            # Pad a short final block with a zero-weight copy of its last leaf:
            # the gather stays in bounds and every contribution is exactly 0.0,
            # so the padded lanes do not change the result.
            li = b <= nb ? (lb + b - 1) : lplast
            shx[b] = ihx[li]; shy[b] = ihy[li]
            swf[b] = b <= nb ? wfac[li] : 0.0
            LANE || (kofs[b] = (li - 1) * nq2)
            for idx in 1:n2
                g = ids[idx, li]
                xv[b, idx] = v[g]
                zv[b, idx] = v[N_ + g]
            end
        end
        _semquad_contract_blk!(uxx, xv, dphi, phi, shx, one, t1, Val(N))
        _semquad_contract_blk!(uxy, xv, phi, dphi, one, shy, t1, Val(N))
        _semquad_contract_blk!(uzx, zv, dphi, phi, shx, one, t1, Val(N))
        _semquad_contract_blk!(uzy, zv, phi, dphi, one, shy, t1, Val(N))
        for idx in 1:n2
            # idx outer / b inner: the lane stores are unit-stride
            @simd ivdep for b in 1:BLK
                ox[b, idx] = 0.0
                oz[b, idx] = 0.0
            end
        end
        # same four separable pieces as the scalar kernel
        for qy in 1:nq, qx in 1:nq
            gw = gl_w[qx] * gl_w[qy]
            kq = (qy - 1) * nq + qx
            kb = LANE ? (tbase + (kq - 1) * BLK) : 0
            @simd ivdep for b in 1:BLK
                etaq = LANE ? etab[kb + b] : etab[kofs[b] + kq]
                cw1 = swf[b] * gw * etaq * shx[b]
                F[b, qx, qy] = cw1 * (a2 * uxx[b, qx, qy] - c2 * uzy[b, qx, qy])
            end
        end
        _semquad_accum_blk!(ox, dphi, F, phiT, t1, Val(N))
        for qy in 1:nq, qx in 1:nq
            gw = gl_w[qx] * gl_w[qy]
            kq = (qy - 1) * nq + qx
            kb = LANE ? (tbase + (kq - 1) * BLK) : 0
            @simd ivdep for b in 1:BLK
                etaq = LANE ? etab[kb + b] : etab[kofs[b] + kq]
                cw2 = swf[b] * gw * etaq * shy[b]
                F[b, qx, qy] = cw2 * (uxy[b, qx, qy] + uzx[b, qx, qy])
            end
        end
        _semquad_accum_blk!(ox, phi, F, dphiT, t1, Val(N))
        for qy in 1:nq, qx in 1:nq
            gw = gl_w[qx] * gl_w[qy]
            kq = (qy - 1) * nq + qx
            kb = LANE ? (tbase + (kq - 1) * BLK) : 0
            @simd ivdep for b in 1:BLK
                etaq = LANE ? etab[kb + b] : etab[kofs[b] + kq]
                cw2 = swf[b] * gw * etaq * shy[b]
                F[b, qx, qy] = cw2 * (a2 * uzy[b, qx, qy] - c2 * uxx[b, qx, qy])
            end
        end
        _semquad_accum_blk!(oz, phi, F, dphiT, t1, Val(N))
        for qy in 1:nq, qx in 1:nq
            gw = gl_w[qx] * gl_w[qy]
            kq = (qy - 1) * nq + qx
            kb = LANE ? (tbase + (kq - 1) * BLK) : 0
            @simd ivdep for b in 1:BLK
                etaq = LANE ? etab[kb + b] : etab[kofs[b] + kq]
                cw1 = swf[b] * gw * etaq * shx[b]
                F[b, qx, qy] = cw1 * (uzx[b, qx, qy] + uxy[b, qx, qy])
            end
        end
        _semquad_accum_blk!(oz, dphi, F, phiT, t1, Val(N))
        if STORE
            for b in 1:BLK
                b <= nb || continue          # padded lanes write nothing
                li = lb + b - 1
                for idx in 1:n2
                    elx[idx, li] = ox[b, idx]
                    elz[idx, li] = oz[b, idx]
                end
            end
        else
            for b in 1:BLK
                b <= nb || continue          # padded lanes write nothing
                li = lb + b - 1
                for idx in 1:n2
                    g = ids[idx, li]
                    out[g] += ox[b, idx]
                    out[N_ + g] += oz[b, idx]
                end
            end
        end
    end
    if STORE
        return nothing
    end
    return out
end


@noinline function _semquad_kn!(out::Vector{Float64}, op::SemQuadKOp,
                      etav::AbstractVector{Float64},
                      v::AbstractVector{Float64}, work::SemQuadKWork,
                      ::Val{N}) where {N}
    nq = N + 1
    N_ = op.N
    phi = op.phi; dphi = op.dphi; phiT = op.phiT; dphiT = op.dphiT
    gl_w = op.gl_w
    ids = op.ids
    a2 = op.deviatoric ? 4.0 / 3.0 : 2.0
    c2 = op.deviatoric ? 2.0 / 3.0 : 0.0
    xv = work.xv; zv = work.zv
    uxx = work.uxx; uxy = work.uxy; uzx = work.uzx; uzy = work.uzy
    t1 = work.t1; t2 = work.t2
    F = work.F; ox = work.ox; oz = work.oz
    fill!(out, 0.0)
    nq2 = nq * nq
    @inbounds for li in 1:op.nleaf
        ihx = op.ihx[li]; ihy = op.ihy[li]; wf = op.wfac[li]
        for j in 1:N, i in 1:N
            g = ids[(j - 1) * N + i, li]
            xv[i, j] = v[g]
            zv[i, j] = v[N_ + g]
        end
        # velocity gradients at the Gauss points (2/h carried by sb/sc)
        _semquad_contract!(uxx, xv, dphi, phi, ihx, 1.0, t1, Val(N))
        _semquad_contract!(uxy, xv, phi, dphi, 1.0, ihy, t1, Val(N))
        _semquad_contract!(uzx, zv, dphi, phi, ihx, 1.0, t1, Val(N))
        _semquad_contract!(uzy, zv, phi, dphi, 1.0, ihy, t1, Val(N))
        fill!(ox, 0.0); fill!(oz, 0.0)
        # The assembler's local blocks are
        #   Kxx = a2 gx gx' + gz gz',      Kzz = a2 gz gz' + gx gx'
        #   Kxz = gz gx' - c2 gx gz',      Kzx = gx gz' - c2 gz gx'
        # (c2 = 2/3 for the deviatoric form, 0 otherwise), and each output
        # splits into two separable pieces:
        #   out_x = Dx*(W.ihx.*(a2 ux_x - c2 uz_y))*Ey' + Ex*(W.ihy.*(ux_y + uz_x))*Dy'
        #   out_z = Ex*(W.ihy.*(a2 uz_y - c2 ux_x))*Dy' + Dx*(W.ihx.*(uz_x + ux_y))*Ex'
        k0 = (li - 1) * nq2
        k = k0
        for qy in 1:nq, qx in 1:nq
            k += 1
            cw1 = wf * gl_w[qx] * gl_w[qy] * etav[k] * ihx
            F[qx, qy] = cw1 * (a2 * uxx[qx, qy] - c2 * uzy[qx, qy])
        end
        _semquad_accum!(ox, dphi, F, phiT, t1, Val(N))
        k = k0
        for qy in 1:nq, qx in 1:nq
            k += 1
            cw2 = wf * gl_w[qx] * gl_w[qy] * etav[k] * ihy
            F[qx, qy] = cw2 * (uxy[qx, qy] + uzx[qx, qy])
        end
        _semquad_accum!(ox, phi, F, dphiT, t2, Val(N))
        k = k0
        for qy in 1:nq, qx in 1:nq
            k += 1
            cw2 = wf * gl_w[qx] * gl_w[qy] * etav[k] * ihy
            F[qx, qy] = cw2 * (a2 * uzy[qx, qy] - c2 * uxx[qx, qy])
        end
        _semquad_accum!(oz, phi, F, dphiT, t2, Val(N))
        k = k0
        for qy in 1:nq, qx in 1:nq
            k += 1
            cw1 = wf * gl_w[qx] * gl_w[qy] * etav[k] * ihx
            F[qx, qy] = cw1 * (uzx[qx, qy] + uxy[qx, qy])
        end
        _semquad_accum!(oz, dphi, F, phiT, t1, Val(N))
        for j in 1:N, i in 1:N
            g = ids[(j - 1) * N + i, li]
            out[g] += ox[i, j]
            out[N_ + g] += oz[i, j]
        end
    end
    return out
end
