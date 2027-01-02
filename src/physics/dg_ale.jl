# ---------------------------------------------------------------------------
# Stage R3 (P0-08): Exact-GCL, Locally Conservative ALE DG-SEM Transport
# ---------------------------------------------------------------------------
#
# Evolves the conserved nodal moments `Q_K(tau) = M_K(tau) * C_K(tau)` over a
# linearly interpolated moving geometry `F(tau) = (1 - tau) F_old + tau F_new`
# (`tau in [0, 1]`) via 3rd-order Shu-Osher SSP-RK3 with GCL-consistent stage
# mass matrices (Kopriva 2006; Persson, Bonet & Peraire 2009):
#
#   d/dt [ M_K(t) C_K(t) ] = Vol_K(C, u - w; t) - Surf_K(C, u - w; t),
#   w(xi, eta) = (F_new(xi, eta) - F_old(xi, eta)) / dt.
#
# Because `det J(tau)` is at most quadratic in `tau` on 2-D moving geometries
# (`FreeSurfaceBox`, `FreeSurfaceAnnulus`), applying the same SSP-RK3 weights
# to `dM_K/dtau` yields stage masses `M_tilde^(s)` with `M_tilde^(3) == M_K(1)`
# to machine precision (`< 1e-15`), guaranteeing BOTH:
#   1. Exact discrete GCL (`C == 1` preserved to `< 1e-14` for `limit=false/true`);
#   2. Exact global mass conservation (`< 1e-14`) on `sq_new` without any
#      post-step `J_old/J_new` rescaling.

# Assemble leaf mass matrix `M_e(tau)` and its `tau`-derivative `dM_e/dtau`
# directly from the old/new leaf metrics at `tau in [0, 1]`.  On
# `AxisymmetricShell`, `lm.detJ` already folds `2*pi*R` whereas `lm.jinv` is
# the bare 2-D inverse Jacobian, so we strip `2*pi*R` before reconstructing
# `(x_xi, x_eta, y_xi, y_eta)` and apply `2*pi*x(tau)` exactly once.
function _dg_ale_leaf_mass_and_dot!(Me::Matrix{Float64}, Mdot::Matrix{Float64},
                                    phi::Vector{Float64},
                                    lm0::MappedLeafMetric, lm1::MappedLeafMetric,
                                    fd::FEData, tau::Float64, is_axisym::Bool;
                                    rho_fun::Union{Nothing,Function}=nothing,
                                    rho_fun_new::Union{Nothing,Function}=nothing)
    n = size(fd.phi_v, 1)
    nv = n * n
    nq = fd.nq
    omt = 1.0 - tau
    fill!(Me, 0.0)
    fill!(Mdot, 0.0)
    @inbounds for qy in 1:nq
        wy = fd.gl_w[qy]
        for qx in 1:nq
            kq = (qy - 1) * nq + qx
            x0 = lm0.xq[kq]; x1 = lm1.xq[kq]
            mw0 = is_axisym ? (2.0 * pi * x0) : 1.0
            mw1 = is_axisym ? (2.0 * pi * x1) : 1.0
            d0 = is_axisym ? (lm0.detJ[kq] / mw0) : lm0.detJ[kq]
            d1 = is_axisym ? (lm1.detJ[kq] / mw1) : lm1.detJ[kq]
            xxi0 = d0 * lm0.jinv[4][kq]; xet0 = -d0 * lm0.jinv[3][kq]
            yxi0 = -d0 * lm0.jinv[2][kq]; yet0 = d0 * lm0.jinv[1][kq]
            xxi1 = d1 * lm1.jinv[4][kq]; xet1 = -d1 * lm1.jinv[3][kq]
            yxi1 = -d1 * lm1.jinv[2][kq]; yet1 = d1 * lm1.jinv[1][kq]
            xxi = omt * xxi0 + tau * xxi1
            xet = omt * xet0 + tau * xet1
            yxi = omt * yxi0 + tau * yxi1
            yet = omt * yet0 + tau * yet1
            det_t = xxi * yet - xet * yxi
            det_d = (xxi1 - xxi0) * yet + xxi * (yet1 - yet0) -
                    (xet1 - xet0) * yxi - xet * (yxi1 - yxi0)
            w_gl = fd.gl_w[qx] * wy
            if is_axisym
                xt = omt * x0 + tau * x1
                w_m = w_gl * (2.0 * pi * xt) * det_t
                w_d = w_gl * (2.0 * pi) * ((x1 - x0) * det_t + xt * det_d)
            else
                w_m = w_gl * det_t
                w_d = w_gl * det_d
            end
            if rho_fun !== nothing
                y0 = lm0.yq[kq]; y1 = lm1.yq[kq]
                if rho_fun_new !== nothing
                    r0 = Float64(rho_fun(x0, y0))
                    r1 = Float64(rho_fun_new(x1, y1))
                    rh = omt * r0 + tau * r1
                    drh_dtau = r1 - r0
                else
                    xt_r = omt * x0 + tau * x1
                    yt_r = omt * y0 + tau * y1
                    rh = Float64(rho_fun(xt_r, yt_r))
                    dx_r = x1 - x0; dy_r = y1 - y0
                    ds_r = hypot(dx_r, dy_r)
                    drh_dtau = if ds_r > 0.0
                        h_tau = min(1.0e-6, 1.0e-6 / ds_r)
                        (Float64(rho_fun(xt_r + h_tau * dx_r, yt_r + h_tau * dy_r)) -
                         Float64(rho_fun(xt_r - h_tau * dx_r, yt_r - h_tau * dy_r))) /
                        (2.0 * h_tau)
                    else
                        0.0
                    end
                end
                w_d = w_d * rh + w_m * drh_dtau
                w_m = w_m * rh
            end
            for j in 1:n
                py = fd.phi_v[j, qy]
                off = (j - 1) * n
                for i in 1:n
                    phi[off + i] = fd.phi_v[i, qx] * py
                end
            end
            for l in 1:nv
                pl = phi[l]
                wml = w_m * pl
                wdl = w_d * pl
                for k in 1:nv
                    pk = phi[k]
                    Me[k, l] += wml * pk
                    Mdot[k, l] += wdl * pk
                end
            end
        end
    end
    return nothing
end

# Closed-form geometric substep upper bound `dtau_max` guaranteeing strictly
# positive quadrature weights `w_1, w_2, w_3 >= 0.5 * w_min > 0` across all
# three GCL-consistent SSP-RK3 stages while preserving exact `< 1e-14` GCL.
function _dg_ale_max_dtau(lm0_list::Vector{MappedLeafMetric},
                          lm1_list::Vector{MappedLeafMetric},
                          nq::Int, is_axisym::Bool;
                          rho_fun::Union{Nothing,Function}=nothing,
                          rho_fun_new::Union{Nothing,Function}=nothing)::Float64
    dtau_max = 1.0
    n2 = nq * nq
    @inbounds for li in eachindex(lm0_list)
        lm0 = lm0_list[li]
        lm1 = lm1_list[li]
        for kq in 1:n2
            x0 = lm0.xq[kq]; x1 = lm1.xq[kq]
            mw0 = is_axisym ? (2.0 * pi * x0) : 1.0
            mw1 = is_axisym ? (2.0 * pi * x1) : 1.0
            d0 = is_axisym ? (lm0.detJ[kq] / mw0) : lm0.detJ[kq]
            d1 = is_axisym ? (lm1.detJ[kq] / mw1) : lm1.detJ[kq]
            xxi0 = d0 * lm0.jinv[4][kq]; xet0 = -d0 * lm0.jinv[3][kq]
            yxi0 = -d0 * lm0.jinv[2][kq]; yet0 = d0 * lm0.jinv[1][kq]
            xxi1 = d1 * lm1.jinv[4][kq]; xet1 = -d1 * lm1.jinv[3][kq]
            yxi1 = -d1 * lm1.jinv[2][kq]; yet1 = d1 * lm1.jinv[1][kq]
            dxxi = xxi1 - xxi0; dxet = xet1 - xet0
            dyxi = yxi1 - yxi0; dyet = yet1 - yet0
            a0 = xxi0 * yet0 - xet0 * yxi0
            a1 = dxxi * yet0 + xxi0 * dyet - dxet * yxi0 - xet0 * dyxi
            a2 = dxxi * dyet - dxet * dyxi
            if is_axisym
                dx = x1 - x0
                c0 = x0 * a0
                c1 = x0 * a1 + dx * a0
                c2 = x0 * a2 + dx * a1
                c3 = dx * a2
            else
                c0 = a0; c1 = a1; c2 = a2; c3 = 0.0
            end
            w_min = min(c0, c0 + c1 + c2 + c3)
            if abs(c3) > 1.0e-15 * max(abs(c0), abs(c1), abs(c2), 1.0e-30)
                disc = c2 * c2 - 3.0 * c3 * c1
                if disc >= 0.0
                    sd = sqrt(disc)
                    for sgn in (-1.0, 1.0)
                        ts = (-c2 + sgn * sd) / (3.0 * c3)
                        if 0.0 < ts < 1.0
                            wt = c0 + ts * (c1 + ts * (c2 + ts * c3))
                            wt < w_min && (w_min = wt)
                        end
                    end
                end
            elseif abs(c2) > 1.0e-15 * max(abs(c0), abs(c1), 1.0e-30)
                ts = -0.5 * c1 / c2
                if 0.0 < ts < 1.0
                    wt = c0 + ts * (c1 + ts * c2)
                    wt < w_min && (w_min = wt)
                end
            end
            w_min > 0.0 ||
                throw(ArgumentError("advance_dg_field!: ALE mesh interpolation " *
                                    "produces non-positive Jacobian (w_min=$w_min)"))
            kp = max(0.0, c2, c2 + 3.0 * c3)
            if kp > 1.0e-14 * w_min
                dtau_max = min(dtau_max, sqrt(0.5 * w_min / kp))
            end
            k3 = max(0.0, -c3)
            if k3 > 1.0e-14 * w_min
                dtau_max = min(dtau_max, cbrt(2.0 * w_min / k3))
            end
            if rho_fun !== nothing
                y0 = lm0.yq[kq]; y1 = lm1.yq[kq]
                r0 = Float64(rho_fun(x0, y0))
                r1 = rho_fun_new !== nothing ? Float64(rho_fun_new(x1, y1)) : Float64(rho_fun(x1, y1))
                dr = abs(r1 - r0)
                rmin = min(r0, r1)
                if dr > 1.0e-14 * rmin
                    dtau_max = min(dtau_max, 0.4 * rmin / dr)
                end
            end
        end
    end
    return dtau_max
end

# Evaluate the uninverted conservative DG ALE residual
# `R_K(C, tau) = Vol_K(C, u - w; tau) - Surf_K(C, u - w; tau)` in place into `res`,
# using pre-fetched leaf/face metric tables (O(N_leaf), zero cache lookups/locks).
function _dg_ale_rhs_uninverted!(res::Matrix{Float64}, C::Matrix{Float64},
                                 dg::DGField, sq_old::SemQuad,
                                 lm0_list::Vector{MappedLeafMetric},
                                 lm1_list::Vector{MappedLeafMetric},
                                 fm0_sides::NTuple{4,Vector{MappedFaceMetric}},
                                 fm1_sides::NTuple{4,Vector{MappedFaceMetric}},
                                 idx0::Vector{Int}, idx1::Vector{Int},
                                 is_axisym::Bool,
                                 ux::Vector{Float64}, uz::Vector{Float64},
                                 dt::Float64, tau::Float64,
                                 fd::FEData, fps::Vector{FacePair},
                                 phi_full::Matrix{Float64},
                                 phi_lo::Matrix{Float64},
                                 phi_hi::Matrix{Float64},
                                 bmask::Vector{UInt8},
                                 inflow_fun::Union{Nothing,Function},
                                 closed_walls::Bool;
                                 rho_fun::Union{Nothing,Function}=nothing,
                                 rho_fun_new::Union{Nothing,Function}=nothing,
                                 nthreads::Int=1)
    fill!(res, 0.0)
    n = dg.n
    nl = length(dg.leaves)
    nq = fd.nq
    phiv = fd.phi_v
    dphiv = fd.dphi_v
    glw = fd.gl_w
    omt = 1.0 - tau
    inv_dt = 1.0 / dt
    nt_l = _par_thread_count(nthreads, nl)

    # --- 1. Volume integral at blended geometry tau -------------------------
    _par_for_chunks!(nl, nt_l) do _, rng
        Tc = Matrix{Float64}(undef, nq, n)
        Tux = Matrix{Float64}(undef, nq, n)
        Tuz = Matrix{Float64}(undef, nq, n)
        Fxi = Matrix{Float64}(undef, nq, nq)
        Feta = Matrix{Float64}(undef, nq, nq)
        Gxi = Matrix{Float64}(undef, nq, n)
        Geta = Matrix{Float64}(undef, nq, n)
        @inbounds for li in rng
            lf = dg.leaves[li]
            ids = sq_old.elem[lf]
            lm0 = lm0_list[li]
            lm1 = lm1_list[li]
            for j in 1:n
                off = (j - 1) * n
                for qx in 1:nq
                    sc = 0.0; sx = 0.0; sz = 0.0
                    for i in 1:n
                        p_iq = phiv[i, qx]
                        k = off + i
                        gid = ids[k]
                        sc += p_iq * C[k, li]
                        sx += p_iq * ux[gid]
                        sz += p_iq * uz[gid]
                    end
                    Tc[qx, j] = sc
                    Tux[qx, j] = sx
                    Tuz[qx, j] = sz
                end
            end
            for qy in 1:nq
                wy = glw[qy]
                for qx in 1:nq
                    cq = 0.0; uxq = 0.0; uzq = 0.0
                    for j in 1:n
                        p_jq = phiv[j, qy]
                        cq += p_jq * Tc[qx, j]
                        uxq += p_jq * Tux[qx, j]
                        uzq += p_jq * Tuz[qx, j]
                    end
                    kq = (qy - 1) * nq + qx
                    x0 = lm0.xq[kq]; x1 = lm1.xq[kq]
                    y0 = lm0.yq[kq]; y1 = lm1.yq[kq]
                    wx_m = (x1 - x0) * inv_dt
                    wy_m = (y1 - y0) * inv_dt
                    mw0 = is_axisym ? (2.0 * pi * x0) : 1.0
                    mw1 = is_axisym ? (2.0 * pi * x1) : 1.0
                    d0 = is_axisym ? (lm0.detJ[kq] / mw0) : lm0.detJ[kq]
                    d1 = is_axisym ? (lm1.detJ[kq] / mw1) : lm1.detJ[kq]
                    yet0 = d0 * lm0.jinv[1][kq]; xet0 = -d0 * lm0.jinv[3][kq]
                    yxi0 = -d0 * lm0.jinv[2][kq]; xxi0 = d0 * lm0.jinv[4][kq]
                    yet1 = d1 * lm1.jinv[1][kq]; xet1 = -d1 * lm1.jinv[3][kq]
                    yxi1 = -d1 * lm1.jinv[2][kq]; xxi1 = d1 * lm1.jinv[4][kq]
                    yet = omt * yet0 + tau * yet1
                    xet = omt * xet0 + tau * xet1
                    yxi = omt * yxi0 + tau * yxi1
                    xxi = omt * xxi0 + tau * xxi1
                    mw_t = is_axisym ? (2.0 * pi * (omt * x0 + tau * x1)) : 1.0
                    w_gl = glw[qx] * wy
                    wq0 = w_gl * mw0
                    wqt = w_gl * mw_t
                    if rho_fun !== nothing
                        r0_v = Float64(rho_fun(x0, y0))
                        wq0 *= r0_v
                        wqt *= rho_fun_new !== nothing ?
                               (omt * r0_v + tau * Float64(rho_fun_new(x1, y1))) :
                               Float64(rho_fun(omt * x0 + tau * x1, omt * y0 + tau * y1))
                    end
                    # Exact Piola-mapped fluid flux on Omega(0) minus blended
                    # tau-metric mesh flux on Omega(tau) (`V2-P1-15`): preserves
                    # BOTH exact tangential-flow GCL (C == 1) and exact global mass.
                    Fxi[qx, qy] = (wq0 * (yet0 * uxq - xet0 * uzq) -
                                   wqt * (yet * wx_m - xet * wy_m)) * cq
                    Feta[qx, qy] = (wq0 * (-yxi0 * uxq + xxi0 * uzq) -
                                    wqt * (-yxi * wx_m + xxi * wy_m)) * cq
                end
            end
            for b in 1:n, qx in 1:nq
                s1 = 0.0; s2 = 0.0
                for qy in 1:nq
                    s1 += phiv[b, qy] * Fxi[qx, qy]
                    s2 += dphiv[b, qy] * Feta[qx, qy]
                end
                Gxi[qx, b] = s1
                Geta[qx, b] = s2
            end
            for b in 1:n
                off = (b - 1) * n
                for a in 1:n
                    s = 0.0
                    for qx in 1:nq
                        s += dphiv[a, qx] * Gxi[qx, b] + phiv[a, qx] * Geta[qx, b]
                    end
                    res[off + a, li] = s
                end
            end
        end
    end

    # --- 2. Interior mortar face fluxes at blended geometry tau -------------
    lidx = dg.leaf_index
    edgeL = Vector{Int}(undef, n)
    edgeR = Vector{Int}(undef, n)
    @inbounds for fp in fps
        lfL = fp.leafL; lfR = fp.leafR
        sideL = fp.dir; sideR = _flip_dir(sideL)
        iL = lidx[lfL]; iR = lidx[lfR]
        sh = lfR[1] - lfL[1]
        phiL = sh == 0 ? phi_full :
               (((sideL === :xplus || sideL === :xminus) ? (lfR[3] & 1) : (lfR[2] & 1)) == 0 ?
                phi_lo : phi_hi)
        for k in 1:n
            edgeL[k] = _dg_face_local_idx(n, sideL, k)
            edgeR[k] = _dg_face_local_idx(n, sideR, k)
        end
        idsR = sq_old.elem[lfR]
        sR = _wall_index(sideR)
        fm0 = fm0_sides[sR][idx0[iR]]
        fm1 = fm1_sides[sR][idx1[iR]]
        for q in 1:nq
            xf0 = fm0.xq[q]; xf1 = fm1.xq[q]
            yf0 = fm0.yq[q]; yf1 = fm1.yq[q]
            mw_f0 = is_axisym ? (2.0 * pi * xf0) : 1.0
            mw_f1 = is_axisym ? (2.0 * pi * xf1) : 1.0
            j0 = is_axisym ? (mw_f0 > 0.0 ? fm0.jac[q] / mw_f0 : 0.0) : fm0.jac[q]
            j1 = is_axisym ? (mw_f1 > 0.0 ? fm1.jac[q] / mw_f1 : 0.0) : fm1.jac[q]
            nsxL0 = -(j0 * fm0.nx[q])
            nsyL0 = -(j0 * fm0.ny[q])
            nsxLt = -(omt * j0 * fm0.nx[q] + tau * j1 * fm1.nx[q])
            nsyLt = -(omt * j0 * fm0.ny[q] + tau * j1 * fm1.ny[q])
            wx_f = (xf1 - xf0) * inv_dt
            wy_f = (yf1 - yf0) * inv_dt
            mw_ft = is_axisym ? (2.0 * pi * (omt * xf0 + tau * xf1)) : 1.0
            cL = 0.0; cR = 0.0; vx = 0.0; vz = 0.0
            for k in 1:n
                pr = phi_full[k, q]
                pl = phiL[k, q]
                cL += pl * C[edgeL[k], iL]
                cR += pr * C[edgeR[k], iR]
                gidR = idsR[edgeR[k]]
                vx += pr * ux[gidR]
                vz += pr * uz[gidR]
            end
            rho_f0 = rho_fun === nothing ? 1.0 : Float64(rho_fun(xf0, yf0))
            rho_ft = if rho_fun === nothing
                1.0
            elseif rho_fun_new !== nothing
                omt * rho_f0 + tau * Float64(rho_fun_new(xf1, yf1))
            else
                Float64(rho_fun(omt * xf0 + tau * xf1, omt * yf0 + tau * yf1))
            end
            un_ds = (mw_f0 * rho_f0) * (vx * nsxL0 + vz * nsyL0) -
                    (mw_ft * rho_ft) * (wx_f * nsxLt + wy_f * nsyLt)
            fn = un_ds >= 0.0 ? (un_ds * cL) : (un_ds * cR)
            wfn = glw[q] * fn
            for k in 1:n
                res[edgeL[k], iL] -= wfn * phiL[k, q]
                res[edgeR[k], iR] += wfn * phi_full[k, q]
            end
        end
    end

    # --- 3. Domain boundary faces at blended geometry tau -------------------
    if !closed_walls
        @inbounds for li in 1:nl
            b = 4 * (li - 1)
            (bmask[b + 1] | bmask[b + 2] | bmask[b + 3] | bmask[b + 4]) != 0x00 ||
                continue
            lf = dg.leaves[li]
            ids = sq_old.elem[lf]
            i0 = idx0[li]; i1 = idx1[li]
            for (s_i, side) in enumerate(LOGICAL_SIDES)
                bmask[b + s_i] != 0x00 || continue
                for k in 1:n
                    edgeL[k] = _dg_face_local_idx(n, side, k)
                end
                fm0 = fm0_sides[s_i][i0]
                fm1 = fm1_sides[s_i][i1]
                for q in 1:nq
                    xf0 = fm0.xq[q]; xf1 = fm1.xq[q]
                    yf0 = fm0.yq[q]; yf1 = fm1.yq[q]
                    mw_f0 = is_axisym ? (2.0 * pi * xf0) : 1.0
                    mw_f1 = is_axisym ? (2.0 * pi * xf1) : 1.0
                    j0 = is_axisym ? (mw_f0 > 0.0 ? fm0.jac[q] / mw_f0 : 0.0) : fm0.jac[q]
                    j1 = is_axisym ? (mw_f1 > 0.0 ? fm1.jac[q] / mw_f1 : 0.0) : fm1.jac[q]
                    nsx0 = j0 * fm0.nx[q]
                    nsy0 = j0 * fm0.ny[q]
                    nsxt = omt * j0 * fm0.nx[q] + tau * j1 * fm1.nx[q]
                    nsyt = omt * j0 * fm0.ny[q] + tau * j1 * fm1.ny[q]
                    wx_f = (xf1 - xf0) * inv_dt
                    wy_f = (yf1 - yf0) * inv_dt
                    xq = omt * xf0 + tau * xf1
                    yq = omt * yf0 + tau * yf1
                    mw_ft = is_axisym ? (2.0 * pi * xq) : 1.0
                    cL = 0.0; vx = 0.0; vz = 0.0
                    for k in 1:n
                        pk = phi_full[k, q]
                        ek = edgeL[k]
                        cL += pk * C[ek, li]
                        gid = ids[ek]
                        vx += pk * ux[gid]
                        vz += pk * uz[gid]
                    end
                    rho_f0 = rho_fun === nothing ? 1.0 : Float64(rho_fun(xf0, yf0))
                    rho_ft = if rho_fun === nothing
                        1.0
                    elseif rho_fun_new !== nothing
                        omt * rho_f0 + tau * Float64(rho_fun_new(xf1, yf1))
                    else
                        Float64(rho_fun(xq, yq))
                    end
                    un_ds = (mw_f0 * rho_f0) * (vx * nsx0 + vz * nsy0) -
                            (mw_ft * rho_ft) * (wx_f * nsxt + wy_f * nsyt)
                    abs(un_ds) <= 1.0e-15 && continue
                    c_ext = (un_ds < 0.0 && inflow_fun !== nothing) ?
                            Float64(inflow_fun(xq, yq)) : cL
                    fn = un_ds >= 0.0 ? (un_ds * cL) : (un_ds * c_ext)
                    wfn = glw[q] * fn
                    for k in 1:n
                        res[edgeL[k], li] -= wfn * phi_full[k, q]
                    end
                end
            end
        end
    end
    return res
end

# Solve `M_list[li] * C[:, li] = Q[:, li]` and compute nodal mass weights `m_out[:, li] = sum_l M_list[li][:, l]`.
function _dg_ale_solve_moments!(C::Matrix{Float64}, m_out::Matrix{Float64},
                                Q::Matrix{Float64},
                                M_list::Vector{Matrix{Float64}})
    nv, nl = size(Q)
    @inbounds for li in 1:nl
        Me = M_list[li]
        F = cholesky(Symmetric(Me))
        vcol = view(C, :, li)
        copyto!(vcol, view(Q, :, li))
        ldiv!(F, vcol)
        for k in 1:nv
            s = 0.0
            for l in 1:nv
                s += Me[k, l]
            end
            m_out[k, li] = s
        end
    end
    return nothing
end

function _dg_ale_moments_from_vals!(Q::Matrix{Float64}, C::Matrix{Float64},
                                    M_list::Vector{Matrix{Float64}})
    nl = size(Q, 2)
    @inbounds for li in 1:nl
        mul!(view(Q, :, li), M_list[li], view(C, :, li))
    end
    return nothing
end

# Exact-GCL conservative SSP-RK3 ALE advance of `dg` from `sq_old` to `sq_new`.
function _advance_dg_field_ale!(dg::DGField, sq_old::SemQuad, sq_new::SemQuad,
                                qt::Quadtree,
                                ux::Vector{Float64}, uz::Vector{Float64},
                                dt::Float64;
                                cfl::Float64=0.5,
                                limit::Bool=true,
                                bounds::Tuple{Real,Real}=dg.bounds,
                                inflow_fun::Union{Nothing,Function}=nothing,
                                closed_walls::Bool=false,
                                rho_fun::Union{Nothing,Function}=nothing,
                                rho_fun_new::Union{Nothing,Function}=nothing,
                                nthreads::Int=1)
    isfinite(dt) && dt > 0.0 ||
        throw(ArgumentError("advance_dg_field!: dt must be finite and > 0 (got $dt)"))
    isfinite(cfl) && cfl > 0.0 ||
        throw(ArgumentError("advance_dg_field!: cfl must be positive (got $cfl)"))
    if rho_fun === nothing && rho_fun_new !== nothing
        throw(ArgumentError("advance_dg_field!: rho_fun_new requires rho_fun !== nothing"))
    end
    # Treat identical Eulerian density references (same object OR distinct
    # closures returning identical values at fixed physical `(x, y)` points) as
    # `rho_fun_new = nothing` so the exact Eulerian `(w . grad rho) * dt` GCL
    # path runs to machine precision even for nonlinear `rho(x, y)` (`V6-P1-15`).
    if rho_fun !== nothing && rho_fun_new !== nothing
        if rho_fun_new === rho_fun
            rho_fun_new = nothing
        else
            same_eul = true
            n_chk = min(sq_old.N, 32)
            step_c = max(1, fld(sq_old.N, n_chk))
            for idx_c in 1:step_c:sq_old.N
                xc, yc = sq_old.coords[idx_c]
                r0c = Float64(rho_fun(xc, yc))
                r1c = Float64(rho_fun_new(xc, yc))
                if abs(r1c - r0c) > 1.0e-13 * max(abs(r0c), 1.0)
                    same_eul = false
                    break
                end
            end
            same_eul && (rho_fun_new = nothing)
        end
    end
    g0 = sq_old.geom
    g1 = sq_new.geom
    (g0 isa AxisymmetricShell) == (g1 isa AxisymmetricShell) ||
        throw(ArgumentError("advance_dg_field!: sq_old and sq_new geometry axisymmetry mismatch"))
    is_axisym = g0 isa AxisymmetricShell
    p = dg.p
    n = dg.n
    nv = n * n
    nl = length(dg.leaves)
    (p == sq_old.p && n == sq_old.p + 1) ||
        throw(ArgumentError("advance_dg_field!: dg degree (p=$p, n=$n) != sq_old degree (p=$(sq_old.p))"))
    dg.leaves == sq_old.leaves ||
        throw(ArgumentError("advance_dg_field!: dg leaves do not match sq_old leaves"))
    size(dg.vals) == (nv, nl) ||
        throw(ArgumentError("advance_dg_field!: dg.vals size $(size(dg.vals)) != ($nv, $nl)"))
    (sq_new.N == sq_old.N && sq_new.p == sq_old.p &&
     sq_new.nx0 == sq_old.nx0 && sq_new.ny0 == sq_old.ny0 &&
     sq_new.leaves == sq_old.leaves) ||
        throw(ArgumentError("advance_dg_field!: sq_new topology (N=$(sq_new.N), p=$(sq_new.p), " *
                            "nx0=$(sq_new.nx0), ny0=$(sq_new.ny0), leaves=$(length(sq_new.leaves))) " *
                            "!= sq_old topology (N=$(sq_old.N), p=$(sq_old.p), " *
                            "nx0=$(sq_old.nx0), ny0=$(sq_old.ny0), leaves=$nl)"))
    (length(ux) == sq_old.N && length(uz) == sq_old.N) ||
        throw(ArgumentError("advance_dg_field!: velocity lengths ($(length(ux)), $(length(uz))) != sq_old.N ($(sq_old.N))"))
    (length(qt.leaves) == nl && all(lf -> haskey(dg.leaf_index, lf), qt.leaves)) ||
        throw(ArgumentError("advance_dg_field!: qt leaves do not match sq_old leaves"))

    # Estimate max relative velocity `(u - w)` for CFL substepping
    inv_dt = 1.0 / dt
    umax = 0.0
    @inbounds for i in 1:sq_old.N
        x0, y0 = sq_old.coords[i]
        x1, y1 = sq_new.coords[i]
        ur = hypot(ux[i] - (x1 - x0) * inv_dt, uz[i] - (y1 - y0) * inv_dt)
        ur > umax && (umax = ur)
    end
    hmin = min(minimum_leaf_size(g0, qt), minimum_leaf_size(g1, qt))
    nsub_cfl = umax == 0.0 ? 1 : max(1, ceil(Int, dt / (cfl * hmin / ((2 * p + 1) * umax))))

    rule = gll_rule_cached(p)
    fd = make_fedata(p, max(p - 1, 1))
    nq = fd.nq
    phi_full = copy(fd.phi_v)
    phi_lo = Matrix{Float64}(undef, n, nq)
    phi_hi = Matrix{Float64}(undef, n, nq)
    @inbounds for q in 1:nq
        llo = lagrange_values(rule, 0.5 * fd.gl_x[q] - 0.5)
        lhi = lagrange_values(rule, 0.5 * fd.gl_x[q] + 0.5)
        for k in 1:n
            phi_lo[k, q] = llo[k]
            phi_hi[k, q] = lhi[k]
        end
    end
    fps = face_pairs(qt, g0)
    adj_lim = limit ? _dg_leaf_adjacency(dg, sq_old; fps=fps) : nothing
    bmask = _semquad_boundary_face_mask(qt, sq_old)

    # Fetch old/new geometry metric tables ONCE (zero per-leaf cache thrashing
    # or geom_lock contention inside the substep/stage loops).
    tab0 = _geom_cache(g0, sq_old, fd)
    tab1 = _geom_cache(g1, sq_new, fd)
    lm0_tab = _ensure_leaf_metrics!(tab0; nthreads=nthreads)::Vector{MappedLeafMetric}
    lm1_tab = _ensure_leaf_metrics!(tab1; nthreads=nthreads)::Vector{MappedLeafMetric}
    idx0 = Int[tab0.index[lf] for lf in dg.leaves]
    idx1 = Int[tab1.index[lf] for lf in dg.leaves]
    lm0_list = MappedLeafMetric[lm0_tab[idx0[li]] for li in 1:nl]
    lm1_list = MappedLeafMetric[lm1_tab[idx1[li]] for li in 1:nl]
    fm0_sides = ntuple(s -> _ensure_face_metrics!(tab0, LOGICAL_SIDES[s], fd.gl_x)::Vector{MappedFaceMetric}, 4)
    fm1_sides = ntuple(s -> _ensure_face_metrics!(tab1, LOGICAL_SIDES[s], fd.gl_x)::Vector{MappedFaceMetric}, 4)

    # Enforce geometric SPD substep bound so GCL stage masses M1, M2, M3 stay
    # strictly positive definite even under severe nonlinear contraction.
    dtau_max = _dg_ale_max_dtau(lm0_list, lm1_list, nq, is_axisym;
                                rho_fun=rho_fun, rho_fun_new=rho_fun_new)
    nsub = max(nsub_cfl, ceil(Int, 1.0 / dtau_max))
    dtau = 1.0 / nsub
    dts = dt * dtau

    # Preallocate per-leaf stage mass matrices & moment arrays
    M0 = [Matrix{Float64}(undef, nv, nv) for _ in 1:nl]
    M1 = [Matrix{Float64}(undef, nv, nv) for _ in 1:nl]
    M2 = [Matrix{Float64}(undef, nv, nv) for _ in 1:nl]
    M3 = [Matrix{Float64}(undef, nv, nv) for _ in 1:nl]
    Md_tmp = Matrix{Float64}(undef, nv, nv)
    Mc_tmp = Matrix{Float64}(undef, nv, nv)
    phi_tmp = Vector{Float64}(undef, nv)

    C0 = dg.vals
    C1 = similar(C0)
    C2 = similar(C0)
    Q0 = similar(C0)
    Q1 = similar(C0)
    Q2 = similar(C0)
    res = similar(C0)
    m_stage = Matrix{Float64}(undef, nv, nl)

    # Initialize M0 = M(0) and Q0 = M(0) * C0
    for li in 1:nl
        _dg_ale_leaf_mass_and_dot!(M0[li], Md_tmp, phi_tmp, lm0_list[li], lm1_list[li],
                                   fd, 0.0, is_axisym; rho_fun=rho_fun, rho_fun_new=rho_fun_new)
    end
    _dg_ale_moments_from_vals!(Q0, C0, M0)

    for isub in 1:nsub
        tau0 = (isub - 1) * dtau
        tau_s1 = tau0 + dtau
        tau_s2 = tau0 + 0.5 * dtau

        # Build GCL-consistent SSP-RK3 stage mass matrices M1, M2, M3 (= M(tau0+dtau))
        for li in 1:nl
            lm0 = lm0_list[li]; lm1 = lm1_list[li]
            _dg_ale_leaf_mass_and_dot!(Mc_tmp, Md_tmp, phi_tmp, lm0, lm1, fd, tau0, is_axisym; rho_fun=rho_fun, rho_fun_new=rho_fun_new)
            @. M1[li] = M0[li] + dtau * Md_tmp
            _dg_ale_leaf_mass_and_dot!(Mc_tmp, Md_tmp, phi_tmp, lm0, lm1, fd, tau_s1, is_axisym; rho_fun=rho_fun, rho_fun_new=rho_fun_new)
            @. M2[li] = 0.75 * M0[li] + 0.25 * (M1[li] + dtau * Md_tmp)
            _dg_ale_leaf_mass_and_dot!(Mc_tmp, Md_tmp, phi_tmp, lm0, lm1, fd, tau_s2, is_axisym; rho_fun=rho_fun, rho_fun_new=rho_fun_new)
            @. M3[li] = (1.0 / 3.0) * M0[li] + (2.0 / 3.0) * (M2[li] + dtau * Md_tmp)
        end

        # Stage 1
        _dg_ale_rhs_uninverted!(res, C0, dg, sq_old, lm0_list, lm1_list,
                                fm0_sides, fm1_sides, idx0, idx1, is_axisym,
                                ux, uz, dt, tau0, fd, fps, phi_full, phi_lo,
                                phi_hi, bmask, inflow_fun, closed_walls;
                                rho_fun=rho_fun, rho_fun_new=rho_fun_new, nthreads=nthreads)
        @. Q1 = Q0 + dts * res
        _dg_ale_solve_moments!(C1, m_stage, Q1, M1)
        if limit
            dg.vals = C1
            dg_limit_bounds!(dg, sq_old; bounds=bounds, masses=m_stage, adj=adj_lim)
            _dg_ale_moments_from_vals!(Q1, C1, M1)
        end

        # Stage 2
        _dg_ale_rhs_uninverted!(res, C1, dg, sq_old, lm0_list, lm1_list,
                                fm0_sides, fm1_sides, idx0, idx1, is_axisym,
                                ux, uz, dt, tau_s1, fd, fps, phi_full, phi_lo,
                                phi_hi, bmask, inflow_fun, closed_walls;
                                rho_fun=rho_fun, rho_fun_new=rho_fun_new, nthreads=nthreads)
        @. Q2 = 0.75 * Q0 + 0.25 * (Q1 + dts * res)
        _dg_ale_solve_moments!(C2, m_stage, Q2, M2)
        if limit
            dg.vals = C2
            dg_limit_bounds!(dg, sq_old; bounds=bounds, masses=m_stage, adj=adj_lim)
            _dg_ale_moments_from_vals!(Q2, C2, M2)
        end

        # Stage 3
        _dg_ale_rhs_uninverted!(res, C2, dg, sq_old, lm0_list, lm1_list,
                                fm0_sides, fm1_sides, idx0, idx1, is_axisym,
                                ux, uz, dt, tau_s2, fd, fps, phi_full, phi_lo,
                                phi_hi, bmask, inflow_fun, closed_walls;
                                rho_fun=rho_fun, rho_fun_new=rho_fun_new, nthreads=nthreads)
        @. Q0 = (1.0 / 3.0) * Q0 + (2.0 / 3.0) * (Q2 + dts * res)
        _dg_ale_solve_moments!(C0, m_stage, Q0, M3)
        dg.vals = C0
        if limit
            dg_limit_bounds!(dg, sq_new; bounds=bounds, masses=m_stage, adj=adj_lim)
            _dg_ale_moments_from_vals!(Q0, C0, M3)
        end
        for li in 1:nl
            copyto!(M0[li], M3[li])
        end
    end
    return dg
end
