# Matrix-free velocity stiffness element kernels on mapped & axisymmetric geometries.

"""
    _semquad_kn_blk_mapped!(out, op, etav, v, work, nb, ::Val{N})

Leaf-blocked matrix-free velocity stiffness for the **mapped** operator (cut 5,
GEOM_DESIGN §2.6).  Same block/lane structure, scratch reuse and scatter order as
the box kernel [`_semquad_kn_blk!`](@ref) — only the element arithmetic differs:

* the four tensor-product contractions produce the **raw reference** derivatives
  `u_{x,xi}, u_{x,eta}, u_{z,xi}, u_{z,eta}` (the box kernel folds `2/hx`/`2/hy`
  into the contraction here instead);
* at every quadrature point the physical gradient is the chain rule
  `u_{x,x} = J11 u_{x,xi} + J12 u_{x,eta}`, `u_{x,y} = J21 u_{x,xi} +
  J22 u_{x,eta}` (and likewise for `u_z`) with the cached `J^{-T}`, and the
  weighted reference-space right-hand sides are the design's four pieces

      Fx_xi  = W[(a2 ux_x - c2 uz_y) J11 + (ux_y + uz_x) J21]
      Fx_eta = W[(a2 ux_x - c2 uz_y) J12 + (ux_y + uz_x) J22]
      Fz_xi  = W[(ux_y + uz_x) J11 + (a2 uz_y - c2 ux_x) J21]
      Fz_eta = W[(ux_y + uz_x) J12 + (a2 uz_y - c2 ux_x) J22]

  with `W = detJ * gl_w[qx] * gl_w[qy] * eta`;
* the four accumulations are the box kernel's two separable pieces, so the cost
  is two extra multiply-adds and seven array reads per quadrature point.

The kernel is bitwise-identical to its scalar twin
[`_semquad_kn_mapped!`](@ref) in the sense the box blocked/scalar pair is
(identical per-leaf order, added in leaf order), and it matches the mapped
sparse `K` to round-off (G271 (a)).  The box operator is never routed through
this body (GEOM_DESIGN §4.3 F5).
"""
@noinline function _semquad_kn_blk_mapped!(out::Vector{Float64}, op::SemQuadKOpMapped,
                                 etav::AbstractVector{Float64},
                                 v::AbstractVector{Float64},
                                 work::SemQuadKWork, nbmax::Int,
                                 ::Val{N}) where {N}
    return _semquad_kn_blk_mapped_core!(out, nothing, nothing, op, etav, v,
                                        work.bs, 1, op.nleaf, nbmax, Val(N),
                                        Val(false))
end

"""
    _semquad_kn_blk_mapped_store!(op, etav, v, scr, lo, hi, elx, elz, ::Val{N})

Element-buffer form of [`_semquad_kn_blk_mapped!`](@ref) for the threaded
V-cycle (the S5-2 pattern): the leaves `lo:hi` of the block are computed with
the mapped kernel and their element vectors stored in the columns of
`elx`/`elz`; the caller scatters them serially in leaf order, which is exactly
the serial accumulation order.
"""
@noinline function _semquad_kn_blk_mapped_store!(op::SemQuadKOpMapped,
                                       etav::AbstractVector{Float64},
                                       v::AbstractVector{Float64},
                                       scr::SemQuadKScratch, lo::Int, hi::Int,
                                       elx::Matrix{Float64},
                                       elz::Matrix{Float64},
                                       ::Val{N}) where {N}
    return _semquad_kn_blk_mapped_core!(nothing, elx, elz, op, etav, v, scr,
                                        lo, hi, SEMQUAD_KBLK, Val(N), Val(true))
end

@noinline function _semquad_kn_blk_axisym!(out::Vector{Float64}, op::SemQuadKOpMapped,
                                           etav::AbstractVector{Float64},
                                           v::AbstractVector{Float64},
                                           work::SemQuadKWork, nbmax::Int,
                                           ::Val{N}) where {N}
    if etav isa SemQuadEtaLane && current_context().mg_eta_lanes[]
        return _semquad_kn_blk_axisym_body!(out, nothing, nothing, op, etav.lane, v,
                                            work.bs, 1, op.nleaf, nbmax, Val(N),
                                            Val(false), Val(true))
    end
    return _semquad_kn_blk_axisym_body!(out, nothing, nothing, op, etav, v,
                                        work.bs, 1, op.nleaf, nbmax, Val(N),
                                        Val(false), Val(false))
end

@noinline function _semquad_kn_blk_axisym_store!(op::SemQuadKOpMapped,
                                                 etav::AbstractVector{Float64},
                                                 v::AbstractVector{Float64},
                                                 scr::SemQuadKScratch, lo::Int, hi::Int,
                                                 elx::Matrix{Float64},
                                                 elz::Matrix{Float64},
                                                 ::Val{N}) where {N}
    if etav isa SemQuadEtaLane && current_context().mg_eta_lanes[]
        return _semquad_kn_blk_axisym_body!(nothing, elx, elz, op, etav.lane, v,
                                            scr, lo, hi, SEMQUAD_KBLK, Val(N),
                                            Val(true), Val(true))
    end
    return _semquad_kn_blk_axisym_body!(nothing, elx, elz, op, etav, v,
                                        scr, lo, hi, SEMQUAD_KBLK, Val(N),
                                        Val(true), Val(false))
end

function _semquad_kn_blk_mapped_core!(out::Union{Vector{Float64},Nothing},
                                      elx::Union{Matrix{Float64},Nothing},
                                      elz::Union{Matrix{Float64},Nothing},
                                      op::SemQuadKOpMapped,
                                      etav::AbstractVector{Float64},
                                      v::AbstractVector{Float64},
                                      scr::SemQuadKScratch, lo::Int, hi::Int,
                                      nbmax::Int, ::Val{N},
                                      ::Val{STORE}) where {N,STORE}
    if etav isa SemQuadEtaLane && current_context().mg_eta_lanes[]
        return _semquad_kn_blk_mapped_body!(out, elx, elz, op, etav.lane, v,
                                            scr, lo, hi, nbmax, Val(N),
                                            Val(STORE), Val(true))
    end
    return _semquad_kn_blk_mapped_body!(out, elx, elz, op, etav, v, scr, lo, hi,
                                        nbmax, Val(N), Val(STORE), Val(false))
end

# Axisymmetric 3-D spherical shell blocked matrix-free kernel: adds the hoop
# strain-rate component `eps_phiphi = u_R / R` (`R = op.xq[k] > 0` at interior
# Gauss-Legendre points) with zero extra scratch buffers (reuses `Fx1` for `u_R`
# before overwriting and `uxi_x` for the weighted `Aphi` accumulation).
@noinline function _semquad_kn_blk_axisym_body!(out::Union{Vector{Float64},Nothing},
                                      elx::Union{Matrix{Float64},Nothing},
                                      elz::Union{Matrix{Float64},Nothing},
                                      op::SemQuadKOpMapped,
                                      etab::AbstractVector{Float64},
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
    uxi_x = scr.buxx; ueta_x = scr.buxy
    uxi_z = scr.buzx; ueta_z = scr.buzy
    t1 = scr.bt1
    Fx1 = scr.bF
    Fx2 = scr.bF2::Array{Float64,3}
    Fz1 = scr.bF3::Array{Float64,3}
    Fz2 = scr.bF4::Array{Float64,3}
    ox = scr.box; oz = scr.boz
    one = scr.bone
    kofs = scr.bkofs
    detJ = op.detJ
    j11v = op.j11; j12v = op.j12; j21v = op.j21; j22v = op.j22
    xqv = op.xq
    STORE || fill!(out, 0.0)
    @inbounds for lb in lo:BLK:hi
        nb = min(BLK, hi - lb + 1)
        lplast = lb + nb - 1
        tbase = LANE ? (((lb - 1) ÷ BLK) * (nq2 * BLK)) : 0
        for b in 1:BLK
            li = b <= nb ? (lb + b - 1) : lplast
            kofs[b] = (li - 1) * nq2
            for idx in 1:n2
                g = ids[idx, li]
                xv[b, idx] = v[g]
                zv[b, idx] = v[N_ + g]
            end
        end
        _semquad_contract_blk!(uxi_x, xv, dphi, phi, one, one, t1, Val(N))
        _semquad_contract_blk!(ueta_x, xv, phi, dphi, one, one, t1, Val(N))
        _semquad_contract_blk!(uxi_z, zv, dphi, phi, one, one, t1, Val(N))
        _semquad_contract_blk!(ueta_z, zv, phi, dphi, one, one, t1, Val(N))
        _semquad_contract_blk!(Fx1, xv, phi, phi, one, one, t1, Val(N))
        for idx in 1:n2
            @simd ivdep for b in 1:BLK
                ox[b, idx] = 0.0
                oz[b, idx] = 0.0
            end
        end
        for qy in 1:nq, qx in 1:nq
            gw = gl_w[qx] * gl_w[qy]
            kq = (qy - 1) * nq + qx
            kb = LANE ? (tbase + (kq - 1) * BLK) : 0
            @simd ivdep for b in 1:BLK
                etaq = LANE ? etab[kb + b] : etab[kofs[b] + kq]
                k = kofs[b] + kq
                W = detJ[k] * gw * etaq
                j11 = j11v[k]; j12 = j12v[k]
                j21 = j21v[k]; j22 = j22v[k]
                ax = uxi_x[b, qx, qy]; bx = ueta_x[b, qx, qy]
                az = uxi_z[b, qx, qy]; bz = ueta_z[b, qx, qy]
                invR = 1.0 / xqv[k]
                ephi = Fx1[b, qx, qy] * invR
                uxx = j11 * ax + j12 * bx
                uxy = j21 * ax + j22 * bx
                uzx = j11 * az + j12 * bz
                uzy = j21 * az + j22 * bz
                A = W * (a2 * uxx - c2 * (uzy + ephi))
                Bq = W * (uxy + uzx)
                Az = W * (a2 * uzy - c2 * (uxx + ephi))
                Aphi = W * (a2 * ephi - c2 * (uxx + uzy)) * invR
                Fx1[b, qx, qy] = A * j11 + Bq * j21
                Fx2[b, qx, qy] = A * j12 + Bq * j22
                Fz1[b, qx, qy] = Bq * j11 + Az * j21
                Fz2[b, qx, qy] = Bq * j12 + Az * j22
                uxi_x[b, qx, qy] = Aphi
            end
        end
        _semquad_accum_blk!(ox, dphi, Fx1, phiT, t1, Val(N))
        _semquad_accum_blk!(ox, phi, Fx2, dphiT, t1, Val(N))
        _semquad_accum_blk!(ox, phi, uxi_x, phiT, t1, Val(N))
        _semquad_accum_blk!(oz, dphi, Fz1, phiT, t1, Val(N))
        _semquad_accum_blk!(oz, phi, Fz2, dphiT, t1, Val(N))
        if STORE
            for b in 1:BLK
                b <= nb || continue
                li = lb + b - 1
                for idx in 1:n2
                    elx[idx, li] = ox[b, idx]
                    elz[idx, li] = oz[b, idx]
                end
            end
        else
            for b in 1:BLK
                b <= nb || continue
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

@noinline function _semquad_kn_blk_mapped_body!(out::Union{Vector{Float64},Nothing},
                                      elx::Union{Matrix{Float64},Nothing},
                                      elz::Union{Matrix{Float64},Nothing},
                                      op::SemQuadKOpMapped,
                                      etab::AbstractVector{Float64},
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
    uxi_x = scr.buxx; ueta_x = scr.buxy
    uxi_z = scr.buzx; ueta_z = scr.buzy
    t1 = scr.bt1
    Fx1 = scr.bF
    Fx2 = scr.bF2::Array{Float64,3}
    Fz1 = scr.bF3::Array{Float64,3}
    Fz2 = scr.bF4::Array{Float64,3}
    ox = scr.box; oz = scr.boz
    one = scr.bone
    kofs = scr.bkofs
    detJ = op.detJ
    j11v = op.j11; j12v = op.j12; j21v = op.j21; j22v = op.j22
    STORE || fill!(out, 0.0)
    @inbounds for lb in lo:BLK:hi
        nb = min(BLK, hi - lb + 1)
        lplast = lb + nb - 1
        tbase = LANE ? (((lb - 1) ÷ BLK) * (nq2 * BLK)) : 0
        for b in 1:BLK
            li = b <= nb ? (lb + b - 1) : lplast
            kofs[b] = (li - 1) * nq2
            for idx in 1:n2
                g = ids[idx, li]
                xv[b, idx] = v[g]
                zv[b, idx] = v[N_ + g]
            end
        end
        # raw reference derivatives: no 2/h scaling (the box kernel's ihx/ihy
        # are replaced by the chain rule below), so the scale is 1.0 on both
        # contraction slots.
        _semquad_contract_blk!(uxi_x, xv, dphi, phi, one, one, t1, Val(N))
        _semquad_contract_blk!(ueta_x, xv, phi, dphi, one, one, t1, Val(N))
        _semquad_contract_blk!(uxi_z, zv, dphi, phi, one, one, t1, Val(N))
        _semquad_contract_blk!(ueta_z, zv, phi, dphi, one, one, t1, Val(N))
        for idx in 1:n2
            @simd ivdep for b in 1:BLK
                ox[b, idx] = 0.0
                oz[b, idx] = 0.0
            end
        end
        for qy in 1:nq, qx in 1:nq
            gw = gl_w[qx] * gl_w[qy]
            kq = (qy - 1) * nq + qx
            kb = LANE ? (tbase + (kq - 1) * BLK) : 0
            @simd ivdep for b in 1:BLK
                etaq = LANE ? etab[kb + b] : etab[kofs[b] + kq]
                k = kofs[b] + kq
                W = detJ[k] * gw * etaq
                j11 = j11v[k]; j12 = j12v[k]
                j21 = j21v[k]; j22 = j22v[k]
                ax = uxi_x[b, qx, qy]; bx = ueta_x[b, qx, qy]
                az = uxi_z[b, qx, qy]; bz = ueta_z[b, qx, qy]
                uxx = j11 * ax + j12 * bx
                uxy = j21 * ax + j22 * bx
                uzx = j11 * az + j12 * bz
                uzy = j21 * az + j22 * bz
                A = W * (a2 * uxx - c2 * uzy)
                Bq = W * (uxy + uzx)
                Az = W * (a2 * uzy - c2 * uxx)
                Fx1[b, qx, qy] = A * j11 + Bq * j21
                Fx2[b, qx, qy] = A * j12 + Bq * j22
                Fz1[b, qx, qy] = Bq * j11 + Az * j21
                Fz2[b, qx, qy] = Bq * j12 + Az * j22
            end
        end
        _semquad_accum_blk!(ox, dphi, Fx1, phiT, t1, Val(N))
        _semquad_accum_blk!(ox, phi, Fx2, dphiT, t1, Val(N))
        _semquad_accum_blk!(oz, dphi, Fz1, phiT, t1, Val(N))
        _semquad_accum_blk!(oz, phi, Fz2, dphiT, t1, Val(N))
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


"""
    _semquad_kn_mapped!(out, op, etav, v, work, ::Val{N})

Scalar matrix-free velocity stiffness for the **mapped** operator (cut 5).  The
correctness twin of the blocked mapped kernel
[`_semquad_kn_blk_mapped!`](@ref): it does the four reference-derivative
contractions, the per-quadrature-point chain rule with the cached `J^{-T}`, the
design's four weighted reference-space pieces and the four accumulations, leaf by
leaf.  The box operator is never dispatched here (GEOM_DESIGN §4.3 F5).
"""
@noinline function _semquad_kn_mapped!(out::Vector{Float64}, op::SemQuadKOpMapped,
                             etav::AbstractVector{Float64},
                             v::AbstractVector{Float64}, work::SemQuadKWork,
                             ::Val{N}) where {N}
    nq = N + 1
    N_ = op.N
    nq2 = nq * nq
    phi = op.phi; dphi = op.dphi; phiT = op.phiT; dphiT = op.dphiT
    gl_w = op.gl_w
    ids = op.ids
    a2 = op.deviatoric ? 4.0 / 3.0 : 2.0
    c2 = op.deviatoric ? 2.0 / 3.0 : 0.0
    xv = work.xv; zv = work.zv
    uxi_x = work.uxx; ueta_x = work.uxy
    uxi_z = work.uzx; ueta_z = work.uzy
    t1 = work.t1
    Fx1 = work.F
    Fx2 = work.F2::Matrix{Float64}
    Fz1 = work.F3::Matrix{Float64}
    Fz2 = work.F4::Matrix{Float64}
    ox = work.ox; oz = work.oz
    detJ = op.detJ
    j11v = op.j11; j12v = op.j12; j21v = op.j21; j22v = op.j22
    fill!(out, 0.0)
    @inbounds for li in 1:op.nleaf
        for j in 1:N, i in 1:N
            g = ids[(j - 1) * N + i, li]
            xv[i, j] = v[g]
            zv[i, j] = v[N_ + g]
        end
        _semquad_contract!(uxi_x, xv, dphi, phi, 1.0, 1.0, t1, Val(N))
        _semquad_contract!(ueta_x, xv, phi, dphi, 1.0, 1.0, t1, Val(N))
        _semquad_contract!(uxi_z, zv, dphi, phi, 1.0, 1.0, t1, Val(N))
        _semquad_contract!(ueta_z, zv, phi, dphi, 1.0, 1.0, t1, Val(N))
        k0 = (li - 1) * nq2
        k = k0
        for qy in 1:nq, qx in 1:nq
            k += 1
            W = detJ[k] * gl_w[qx] * gl_w[qy] * etav[k]
            j11 = j11v[k]; j12 = j12v[k]
            j21 = j21v[k]; j22 = j22v[k]
            ax = uxi_x[qx, qy]; bx = ueta_x[qx, qy]
            az = uxi_z[qx, qy]; bz = ueta_z[qx, qy]
            uxx = j11 * ax + j12 * bx
            uxy = j21 * ax + j22 * bx
            uzx = j11 * az + j12 * bz
            uzy = j21 * az + j22 * bz
            A = W * (a2 * uxx - c2 * uzy)
            Bq = W * (uxy + uzx)
            Az = W * (a2 * uzy - c2 * uxx)
            Fx1[qx, qy] = A * j11 + Bq * j21
            Fx2[qx, qy] = A * j12 + Bq * j22
            Fz1[qx, qy] = Bq * j11 + Az * j21
            Fz2[qx, qy] = Bq * j12 + Az * j22
        end
        fill!(ox, 0.0); fill!(oz, 0.0)
        _semquad_accum!(ox, dphi, Fx1, phiT, t1, Val(N))
        _semquad_accum!(ox, phi, Fx2, dphiT, t1, Val(N))
        _semquad_accum!(oz, dphi, Fz1, phiT, t1, Val(N))
        _semquad_accum!(oz, phi, Fz2, dphiT, t1, Val(N))
        for j in 1:N, i in 1:N
            g = ids[(j - 1) * N + i, li]
            out[g] += ox[i, j]
            out[N_ + g] += oz[i, j]
        end
    end
    return out
end

"""
    _semquad_apply_K_raw!(out, op::SemQuadKOpMapped, etav, v, work)

Mapped counterpart of the raw apply: `out = K * v` with the cut-5 mapped kernel
family.  The blocked variant is the default (`blk > 0`), exactly as on the box.
"""
@noinline function _semquad_kn_axisym!(out::Vector{Float64}, op::SemQuadKOpMapped,
                             etav::AbstractVector{Float64},
                             v::AbstractVector{Float64}, work::SemQuadKWork,
                             ::Val{N}) where {N}
    nq = N + 1
    N_ = op.N
    nq2 = nq * nq
    phi = op.phi; dphi = op.dphi; phiT = op.phiT; dphiT = op.dphiT
    gl_w = op.gl_w
    ids = op.ids
    a2 = op.deviatoric ? 4.0 / 3.0 : 2.0
    c2 = op.deviatoric ? 2.0 / 3.0 : 0.0
    xv = work.xv; zv = work.zv
    uxi_x = work.uxx; ueta_x = work.uxy
    uxi_z = work.uzx; ueta_z = work.uzy
    t1 = work.t1
    Fx1 = work.F
    Fx2 = work.F2::Matrix{Float64}
    Fz1 = work.F3::Matrix{Float64}
    Fz2 = work.F4::Matrix{Float64}
    ox = work.ox; oz = work.oz
    detJ = op.detJ
    j11v = op.j11; j12v = op.j12; j21v = op.j21; j22v = op.j22
    xqv = op.xq
    fill!(out, 0.0)
    @inbounds for li in 1:op.nleaf
        for j in 1:N, i in 1:N
            g = ids[(j - 1) * N + i, li]
            xv[i, j] = v[g]
            zv[i, j] = v[N_ + g]
        end
        _semquad_contract!(uxi_x, xv, dphi, phi, 1.0, 1.0, t1, Val(N))
        _semquad_contract!(ueta_x, xv, phi, dphi, 1.0, 1.0, t1, Val(N))
        _semquad_contract!(uxi_z, zv, dphi, phi, 1.0, 1.0, t1, Val(N))
        _semquad_contract!(ueta_z, zv, phi, dphi, 1.0, 1.0, t1, Val(N))
        _semquad_contract!(Fx1, xv, phi, phi, 1.0, 1.0, t1, Val(N))
        k0 = (li - 1) * nq2
        k = k0
        for qy in 1:nq, qx in 1:nq
            k += 1
            W = detJ[k] * gl_w[qx] * gl_w[qy] * etav[k]
            j11 = j11v[k]; j12 = j12v[k]
            j21 = j21v[k]; j22 = j22v[k]
            ax = uxi_x[qx, qy]; bx = ueta_x[qx, qy]
            az = uxi_z[qx, qy]; bz = ueta_z[qx, qy]
            invR = 1.0 / xqv[k]
            ephi = Fx1[qx, qy] * invR
            uxx = j11 * ax + j12 * bx
            uxy = j21 * ax + j22 * bx
            uzx = j11 * az + j12 * bz
            uzy = j21 * az + j22 * bz
            A = W * (a2 * uxx - c2 * (uzy + ephi))
            Bq = W * (uxy + uzx)
            Az = W * (a2 * uzy - c2 * (uxx + ephi))
            Aphi = W * (a2 * ephi - c2 * (uxx + uzy)) * invR
            Fx1[qx, qy] = A * j11 + Bq * j21
            Fx2[qx, qy] = A * j12 + Bq * j22
            Fz1[qx, qy] = Bq * j11 + Az * j21
            Fz2[qx, qy] = Bq * j12 + Az * j22
            uxi_x[qx, qy] = Aphi
        end
        fill!(ox, 0.0); fill!(oz, 0.0)
        _semquad_accum!(ox, dphi, Fx1, phiT, t1, Val(N))
        _semquad_accum!(ox, phi, Fx2, dphiT, t1, Val(N))
        _semquad_accum!(ox, phi, uxi_x, phiT, t1, Val(N))
        _semquad_accum!(oz, dphi, Fz1, phiT, t1, Val(N))
        _semquad_accum!(oz, phi, Fz2, dphiT, t1, Val(N))
        for j in 1:N, i in 1:N
            g = ids[(j - 1) * N + i, li]
            out[g] += ox[i, j]
            out[N_ + g] += oz[i, j]
        end
    end
    return out
end
