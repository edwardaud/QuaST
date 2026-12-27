# ---------------------------------------------------------------------------
# Stage T3 (V2-P2-07): Conservative Two-Mesh CG ALE Operators
# ---------------------------------------------------------------------------
#
# Shared Donea et al. (2004) / Formaggia & Nobile (2004, CMAME 193:4097-4116)
# Reynolds-transport two-mesh CG ALE assembly used across all six CG transport
# solvers (`energy`, `composition_ev`, `porosity`, `volatile`, `maxwell_advect`,
# and `grain_size`):
#
#   (a M(t^{n+1}) y^{n+1} - b M(t^n) y^n + c M(t^{n-1}) y^{n-1}) / dt
#       + (K + C_ale) y = F,
#
# with exact 2-point Gauss-Legendre integration in tau in [0, 1] of the moving
# mesh velocity flux (`tau = 0.5 +/- 1/(2*sqrt(3))`, exact for quadratic/cubic
# det J(tau) and 2*pi*R(tau)*det J(tau)) paired with the Piola-consistent fluid
# flux on Omega(t^n).  Guarantees:
#   1. Exact discrete GCL (y == 1 preserved to < 1e-13 on smooth/polynomial
#      moving domains and to < 1e-15 for :galerkin on arbitrary splines);
#   2. Exact global weighted mass conservation int_{Omega(t)} rho * y dV to
#      < 1e-13 under :conservative on closed/kinematic moving boundaries;
#   3. Exact L^2 energy stability under :skew (Formaggia & Nobile 2004).

# 2-point Gauss-Legendre rule on [0, 1] (exact up to cubic polynomials in tau).
const _ALE_CG_TAU_PTS = (0.5 - 0.5 / sqrt(3.0), 0.5 + 0.5 / sqrt(3.0))
const _ALE_CG_TAU_WTS = (0.5, 0.5)

# Linearly blend two compatible moving ALE geometries at `tau in (0, 1)` for
# intermediate TR-BDF2 / substepping stages.
function _fs_blend_geom(g0::FreeSurfaceBox, g1::FreeSurfaceBox, tau::Float64)
    omt = 1.0 - tau
    top_b = omt .* g0.top_h .+ tau .* g1.top_h
    bot_b = omt .* g0.bot_h .+ tau .* g1.bot_h
    sm = g0.harmonic === nothing ? :linear : g0.harmonic.mode
    sw = g0.harmonic === nothing ? 0.0 : g0.harmonic.stiff_wall
    ny_h = g0.harmonic === nothing ? 17 : length(g0.harmonic.t_knots)
    return FreeSurfaceBox(g0.Lx, g0.xs, top_b, bot_b, g0.spline_bc;
                          seam=g0.seam, ale_smoothing=sm,
                          ale_stiff_wall=sw, ny_h=ny_h)
end

function _fs_blend_geom(g0::FreeSurfaceAnnulus, g1::FreeSurfaceAnnulus, tau::Float64)
    omt = 1.0 - tau
    top_b = omt .* g0.top_h .+ tau .* g1.top_h
    bot_b = omt .* g0.bot_h .+ tau .* g1.bot_h
    sm = g0.harmonic === nothing ? :linear : g0.harmonic.mode
    sw = g0.harmonic === nothing ? 0.0 : g0.harmonic.stiff_wall
    nr_h = g0.harmonic === nothing ? 17 : length(g0.harmonic.s_knots)
    return FreeSurfaceAnnulus(g0.R0, g0.R1, g0.Φ, g0.seam, g0.phis,
                              top_b, bot_b, g0.spline_bc;
                              ale_smoothing=sm, ale_stiff_wall=sw, nr_h=nr_h)
end

function _fs_blend_geom(g0::AbstractGeometry, g1::AbstractGeometry, tau::Float64)
    return tau < 0.5 ? g0 : g1
end

# Validate that `sq_other` shares the exact same topological leaf layout & DOFs as `sq`.
function _ale_cg_check_compat(sq::SemQuad, sq_other::SemQuad, label::AbstractString)
    (sq_other.N == sq.N && sq_other.p == sq.p &&
     length(sq_other.leaves) == length(sq.leaves)) ||
        throw(ArgumentError("$label must match sq topology (N=$(sq.N), p=$(sq.p), leaves=$(length(sq.leaves)); " *
                            "got N=$(sq_other.N), p=$(sq_other.p), leaves=$(length(sq_other.leaves)))"))
    return nothing
end

# Assemble scalar weighted mass matrix `M_{ij} = int_{Omega(sq)} w_q * phi_i * phi_j dV`
# where `w_q = (rho_fun === nothing ? 1.0 : rho_fun(x, y)) * (cap_fn === nothing ? 1.0 : cap_fn(li, lf, ids, qx, qy, x, y, phi))`.
function _ale_cg_mass_matrix(sq::SemQuad, fd::FEData;
                             rho_fun::Union{Nothing,Function}=nothing,
                             cap_fn::Union{Nothing,Function}=nothing)
    g = sq.geom
    N = sq.N
    n = sq.p + 1
    nv = n * n
    IM = Int[]; JM = Int[]; VM = Float64[]
    cap_est = nv * nv * length(sq.leaves)
    sizehint!(IM, cap_est); sizehint!(JM, cap_est); sizehint!(VM, cap_est)
    phi = Vector{Float64}(undef, nv)
    Me = zeros(Float64, nv, nv)
    @inbounds for (li, lf) in enumerate(sq.leaves)
        ids = sq.elem[lf]
        lm = leaf_metric(g, sq, lf, fd)
        for qy in 1:fd.nq, qx in 1:fd.nq
            w = quad_measure(lm, fd, qx, qy)
            for j in 1:n, i in 1:n
                phi[(j - 1) * n + i] = fd.phi_v[i, qx] * fd.phi_v[j, qy]
            end
            if rho_fun !== nothing || cap_fn !== nothing
                xq, yq = quad_point(lm, sq, lf, fd, qx, qy)
                rho_fun !== nothing && (w *= Float64(rho_fun(xq, yq)))
                cap_fn !== nothing && (w *= Float64(cap_fn(li, lf, ids, qx, qy, xq, yq, phi)))
            end
            for l in 1:nv
                wpl = w * phi[l]
                for k in 1:nv
                    Me[k, l] += wpl * phi[k]
                end
            end
        end
        for l in 1:nv, k in 1:nv
            vm = Me[k, l]
            vm != 0.0 && (push!(IM, ids[k]); push!(JM, ids[l]); push!(VM, vm))
        end
        fill!(Me, 0.0)
    end
    return sparse(IM, JM, VM, N, N)
end

# Accumulate exact 2-point tau-GL mesh-velocity advection matrices on interval `sq_a -> sq_b`
# with `w = (x_b - x_a) / dt` and multiplier `coeff` (`a_bdf` or `-c_bdf`):
#   - `C_mesh_gal += coeff * (-sum_r w_r int_{Omega(tau_r)} phi_i (rho w . grad phi_j) dV_r)`
#   - `C_mesh_con += coeff * (+sum_r w_r [ int_{Omega(tau_r)} (grad phi_i . rho w) phi_j dV_r
#                                        - int_{bdy Omega(tau_r)} phi_i phi_j rho (w . n_r) dS_r ])`
function _ale_cg_accum_mesh_interval!(
        IG::Vector{Int}, JG::Vector{Int}, VG::Vector{Float64},
        IC::Vector{Int}, JC::Vector{Int}, VC::Vector{Float64},
        sq_a::SemQuad, sq_b::SemQuad, qt::Quadtree,
        fd::FEData, bmask::Vector{UInt8},
        dt::Float64, coeff::Float64,
        need_gal::Bool, need_con::Bool;
        rho_fun::Union{Nothing,Function}=nothing,
        cap_fn::Union{Nothing,Function}=nothing)
    g_a = sq_a.geom
    g_b = sq_b.geom
    is_axisym = g_a isa AxisymmetricShell
    n = sq_a.p + 1
    nv = n * n
    nq = fd.nq
    nl = length(sq_a.leaves)
    inv_dt = 1.0 / dt

    tab_a = _geom_cache(g_a, sq_a, fd)
    tab_b = _geom_cache(g_b, sq_b, fd)
    lm_a_tab = _ensure_leaf_metrics!(tab_a)::Vector{MappedLeafMetric}
    lm_b_tab = _ensure_leaf_metrics!(tab_b)::Vector{MappedLeafMetric}
    idx_a = Int[tab_a.index[lf] for lf in sq_a.leaves]
    idx_b = Int[tab_b.index[lf] for lf in sq_a.leaves]

    phi = Vector{Float64}(undef, nv)
    dphi_xi = Vector{Float64}(undef, nv)
    dphi_eta = Vector{Float64}(undef, nv)
    Cge = need_gal ? zeros(Float64, nv, nv) : Matrix{Float64}(undef, 0, 0)
    Cce = need_con ? zeros(Float64, nv, nv) : Matrix{Float64}(undef, 0, 0)

    # 1. Volume integral over 2-point Gauss-Legendre in tau in [0, 1]
    @inbounds for li in 1:nl
        lf = sq_a.leaves[li]
        ids = sq_a.elem[lf]
        lm0 = lm_a_tab[idx_a[li]]
        lm1 = lm_b_tab[idx_b[li]]
        for qy in 1:nq
            wy = fd.gl_w[qy]
            for qx in 1:nq
                w_gl = fd.gl_w[qx] * wy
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
                for j in 1:n
                    py = fd.phi_v[j, qy]; dpy = fd.dphi_v[j, qy]
                    off = (j - 1) * n
                    for i in 1:n
                        k = off + i
                        phi[k] = fd.phi_v[i, qx] * py
                        dphi_xi[k] = fd.dphi_v[i, qx] * py
                        dphi_eta[k] = fd.phi_v[i, qx] * dpy
                    end
                end
                for r in 1:2
                    tau = _ALE_CG_TAU_PTS[r]
                    omt = 1.0 - tau
                    wt_r = coeff * _ALE_CG_TAU_WTS[r] * w_gl
                    xt = omt * x0 + tau * x1
                    yt = omt * y0 + tau * y1
                    mw_t = is_axisym ? (2.0 * pi * xt) : 1.0
                    wq = wt_r * mw_t
                    if rho_fun !== nothing
                        wq *= Float64(rho_fun(xt, yt))
                    end
                    if cap_fn !== nothing
                        wq *= Float64(cap_fn(li, lf, ids, qx, qy, xt, yt, phi))
                    end
                    yet = omt * yet0 + tau * yet1
                    xet = omt * xet0 + tau * xet1
                    yxi = omt * yxi0 + tau * yxi1
                    xxi = omt * xxi0 + tau * xxi1
                    # Contravariant mesh velocity J^{cof}(tau) * w:
                    # (w . grad_x phi) * detJ = (yet*wx - xet*wy)*dphi_xi + (-yxi*wx + xxi*wy)*dphi_eta
                    w_xi = wq * (yet * wx_m - xet * wy_m)
                    w_eta = wq * (-yxi * wx_m + xxi * wy_m)
                    if need_gal && need_con
                        for l in 1:nv
                            pl = phi[l]
                            dwl = w_xi * dphi_xi[l] + w_eta * dphi_eta[l]
                            for k in 1:nv
                                Cge[k, l] -= phi[k] * dwl
                                Cce[k, l] += (w_xi * dphi_xi[k] + w_eta * dphi_eta[k]) * pl
                            end
                        end
                    elseif need_gal
                        for l in 1:nv
                            dwl = w_xi * dphi_xi[l] + w_eta * dphi_eta[l]
                            for k in 1:nv
                                Cge[k, l] -= phi[k] * dwl
                            end
                        end
                    elseif need_con
                        for l in 1:nv
                            pl = phi[l]
                            for k in 1:nv
                                Cce[k, l] += (w_xi * dphi_xi[k] + w_eta * dphi_eta[k]) * pl
                            end
                        end
                    end
                end
            end
        end
        if need_gal
            for l in 1:nv, k in 1:nv
                v = Cge[k, l]
                v != 0.0 && (push!(IG, ids[k]); push!(JG, ids[l]); push!(VG, v))
            end
            fill!(Cge, 0.0)
        end
        if need_con
            for l in 1:nv, k in 1:nv
                v = Cce[k, l]
                v != 0.0 && (push!(IC, ids[k]); push!(JC, ids[l]); push!(VC, v))
            end
            fill!(Cce, 0.0)
        end
    end

    # 2. Boundary flux integral `-coeff * sum_r w_r int_{bdy} phi_i phi_j rho (w . n_r) dS_r`
    if need_con
        fm_a_sides = ntuple(s -> _ensure_face_metrics!(tab_a, LOGICAL_SIDES[s], fd.gl_x)::Vector{MappedFaceMetric}, 4)
        fm_b_sides = ntuple(s -> _ensure_face_metrics!(tab_b, LOGICAL_SIDES[s], fd.gl_x)::Vector{MappedFaceMetric}, 4)
        edge_ids = Vector{Int}(undef, n)
        phi_1d = Vector{Float64}(undef, n)
        Be = zeros(Float64, n, n)
        @inbounds for li in 1:nl
            b = 4 * (li - 1)
            (bmask[b + 1] | bmask[b + 2] | bmask[b + 3] | bmask[b + 4]) != 0x00 ||
                continue
            lf = sq_a.leaves[li]
            ids = sq_a.elem[lf]
            ia = idx_a[li]; ib = idx_b[li]
            for (s_i, side) in enumerate(LOGICAL_SIDES)
                bmask[b + s_i] != 0x00 || continue
                for k in 1:n
                    edge_ids[k] = _logical_wall_node(ids, n, side, k)
                end
                fm0 = fm_a_sides[s_i][ia]
                fm1 = fm_b_sides[s_i][ib]
                for q in 1:nq
                    xf0 = fm0.xq[q]; xf1 = fm1.xq[q]
                    yf0 = fm0.yq[q]; yf1 = fm1.yq[q]
                    mw0 = is_axisym ? (2.0 * pi * xf0) : 1.0
                    mw1 = is_axisym ? (2.0 * pi * xf1) : 1.0
                    j0 = is_axisym ? (mw0 > 0.0 ? fm0.jac[q] / mw0 : 0.0) : fm0.jac[q]
                    j1 = is_axisym ? (mw1 > 0.0 ? fm1.jac[q] / mw1 : 0.0) : fm1.jac[q]
                    wx_f = (xf1 - xf0) * inv_dt
                    wy_f = (yf1 - yf0) * inv_dt
                    for k in 1:n
                        phi_1d[k] = fd.phi_v[k, q]
                    end
                    for r in 1:2
                        tau = _ALE_CG_TAU_PTS[r]
                        omt = 1.0 - tau
                        xt = omt * xf0 + tau * xf1
                        yt = omt * yf0 + tau * yf1
                        nsx = omt * j0 * fm0.nx[q] + tau * j1 * fm1.nx[q]
                        nsy = omt * j0 * fm0.ny[q] + tau * j1 * fm1.ny[q]
                        wn = wx_f * nsx + wy_f * nsy
                        abs(wn) <= 1.0e-16 && continue
                        mw_t = is_axisym ? (2.0 * pi * xt) : 1.0
                        wq = -coeff * _ALE_CG_TAU_WTS[r] * fd.gl_w[q] * mw_t * wn
                        if rho_fun !== nothing
                            wq *= Float64(rho_fun(xt, yt))
                        end
                        if cap_fn !== nothing
                            # Evaluate boundary capacity using 1-D edge values
                            wq *= Float64(cap_fn(li, lf, edge_ids, q, s_i, xt, yt, phi_1d))
                        end
                        for l in 1:n
                            wpl = wq * phi_1d[l]
                            for k in 1:n
                                Be[k, l] += wpl * phi_1d[k]
                            end
                        end
                    end
                end
                for l in 1:n, k in 1:n
                    v = Be[k, l]
                    v != 0.0 && (push!(IC, edge_ids[k]); push!(JC, edge_ids[l]); push!(VC, v))
                end
                fill!(Be, 0.0)
            end
        end
    end
    return nothing
end

# Accumulate weighted fluid volume + boundary advection flux on mesh `sq_f`
# with velocity `(ux_f, uz_f)` and scalar multiplier `coeff`.
function _ale_cg_accum_fluid!(IG::Vector{Int}, JG::Vector{Int}, VG::Vector{Float64},
                              IC::Vector{Int}, JC::Vector{Int}, VC::Vector{Float64},
                              sq_f::SemQuad, ux_f::Vector{Float64}, uz_f::Vector{Float64},
                              fd::FEData, bmask::Vector{UInt8}, coeff::Float64,
                              need_gal::Bool, need_con::Bool;
                              rho_fun::Union{Nothing,Function}=nothing,
                              cap_fn::Union{Nothing,Function}=nothing)
    coeff == 0.0 && return nothing
    g0 = sq_f.geom
    n = sq_f.p + 1
    nv = n * n
    nq = fd.nq
    nl = length(sq_f.leaves)

    phi = Vector{Float64}(undef, nv)
    gx = Vector{Float64}(undef, nv)
    gz = Vector{Float64}(undef, nv)
    Cge = need_gal ? zeros(Float64, nv, nv) : Matrix{Float64}(undef, 0, 0)
    Cce = need_con ? zeros(Float64, nv, nv) : Matrix{Float64}(undef, 0, 0)

    # 1. Fluid volume flux on `sq_f`
    @inbounds for (li, lf) in enumerate(sq_f.leaves)
        ids = sq_f.elem[lf]
        lm = leaf_metric(g0, sq_f, lf, fd)
        for qy in 1:nq, qx in 1:nq
            w = coeff * quad_measure(lm, fd, qx, qy)
            uxq = 0.0; uzq = 0.0
            for j in 1:n, i in 1:n
                k = (j - 1) * n + i
                pk = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                phi[k] = pk
                gx[k], gz[k] = basis_grad(lm, fd, qx, qy, i, j)
                gid = ids[k]
                uxq += ux_f[gid] * pk
                uzq += uz_f[gid] * pk
            end
            (uxq == 0.0 && uzq == 0.0) && continue
            if rho_fun !== nothing || cap_fn !== nothing
                xq, yq = quad_point(lm, sq_f, lf, fd, qx, qy)
                rho_fun !== nothing && (w *= Float64(rho_fun(xq, yq)))
                cap_fn !== nothing && (w *= Float64(cap_fn(li, lf, ids, qx, qy, xq, yq, phi)))
            end
            if need_gal && need_con
                for l in 1:nv
                    pl = phi[l]
                    ugl = w * (uxq * gx[l] + uzq * gz[l])
                    for k in 1:nv
                        Cge[k, l] += phi[k] * ugl
                        Cce[k, l] -= w * (uxq * gx[k] + uzq * gz[k]) * pl
                    end
                end
            elseif need_gal
                for l in 1:nv
                    ugl = w * (uxq * gx[l] + uzq * gz[l])
                    for k in 1:nv
                        Cge[k, l] += phi[k] * ugl
                    end
                end
            else
                for l in 1:nv
                    pl = phi[l]
                    for k in 1:nv
                        Cce[k, l] -= w * (uxq * gx[k] + uzq * gz[k]) * pl
                    end
                end
            end
        end
        if need_gal
            for l in 1:nv, k in 1:nv
                v = Cge[k, l]
                v != 0.0 && (push!(IG, ids[k]); push!(JG, ids[l]); push!(VG, v))
            end
            fill!(Cge, 0.0)
        end
        if need_con
            for l in 1:nv, k in 1:nv
                v = Cce[k, l]
                v != 0.0 && (push!(IC, ids[k]); push!(JC, ids[l]); push!(VC, v))
            end
            fill!(Cce, 0.0)
        end
    end

    # 2. Fluid boundary flux `+coeff * int_{bdy Omega(sq_f)} phi_i phi_j rho (u . n) dS`
    if need_con
        tab0 = _geom_cache(g0, sq_f, fd)
        fm0_sides = ntuple(s -> _ensure_face_metrics!(tab0, LOGICAL_SIDES[s], fd.gl_x)::Vector{MappedFaceMetric}, 4)
        edge_ids = Vector{Int}(undef, n)
        phi_1d = Vector{Float64}(undef, n)
        Be = zeros(Float64, n, n)
        @inbounds for li in 1:nl
            b = 4 * (li - 1)
            (bmask[b + 1] | bmask[b + 2] | bmask[b + 3] | bmask[b + 4]) != 0x00 ||
                continue
            lf = sq_f.leaves[li]
            ids = sq_f.elem[lf]
            i0 = tab0.index[lf]
            for (s_i, side) in enumerate(LOGICAL_SIDES)
                bmask[b + s_i] != 0x00 || continue
                for k in 1:n
                    edge_ids[k] = _logical_wall_node(ids, n, side, k)
                end
                fm0 = fm0_sides[s_i][i0]
                for q in 1:nq
                    vx = 0.0; vz = 0.0
                    for k in 1:n
                        pk = fd.phi_v[k, q]
                        phi_1d[k] = pk
                        gid = edge_ids[k]
                        vx += ux_f[gid] * pk
                        vz += uz_f[gid] * pk
                    end
                    un = vx * fm0.nx[q] + vz * fm0.ny[q]
                    abs(un) <= 1.0e-16 && continue
                    wq = coeff * fd.gl_w[q] * fm0.jac[q] * un
                    if rho_fun !== nothing || cap_fn !== nothing
                        xq = fm0.xq[q]; yq = fm0.yq[q]
                        rho_fun !== nothing && (wq *= Float64(rho_fun(xq, yq)))
                        cap_fn !== nothing && (wq *= Float64(cap_fn(li, lf, edge_ids, q, s_i, xq, yq, phi_1d)))
                    end
                    for l in 1:n
                        wpl = wq * phi_1d[l]
                        for k in 1:n
                            Be[k, l] += wpl * phi_1d[k]
                        end
                    end
                end
                for l in 1:n, k in 1:n
                    v = Be[k, l]
                    v != 0.0 && (push!(IC, edge_ids[k]); push!(JC, edge_ids[l]); push!(VC, v))
                end
                fill!(Be, 0.0)
            end
        end
    end
    return nothing
end

# Assemble conservative/Galerkin/skew two-mesh ALE advection matrix `C_ale`
# pairing Piola-consistent fluid flux on `sq_u` (Omega^n) with exact 2-point
# tau-GL moving-mesh flux on `sq -> sq_next` (and `sq_prev -> sq` for BDF2).
# When `ux_prev, uz_prev` are provided on a 3-mesh BDF2 step, fluid fluxes are
# weighted by `a_bdf` on `(sq_u, u^n)` and `-c_bdf * (dt_prev/dt)` on
# `(sq_prev, u^{n-1})` (note `a_bdf - c_bdf * dt_prev / dt == 1`), achieving
# exact pairwise kinematic boundary-flux cancellation even on arbitrarily
# accelerating free surfaces (`V3-P1-05`).
function _ale_cg_advection(sq::SemQuad, sq_next::SemQuad, qt::Quadtree,
                           ux::Vector{Float64}, uz::Vector{Float64},
                           dt::Float64, advection::Symbol,
                           M_next::SparseMatrixCSC{Float64,Int},
                           M_cur::SparseMatrixCSC{Float64,Int};
                           sq_prev::Union{Nothing,SemQuad}=nothing,
                           M_prev::Union{Nothing,SparseMatrixCSC{Float64,Int}}=nothing,
                           sq_u::SemQuad=sq,
                           a_bdf::Float64=1.0,
                           c_bdf::Float64=0.0,
                           dt_prev::Float64=dt,
                           ux_prev::Union{Nothing,Vector{Float64}}=nothing,
                           uz_prev::Union{Nothing,Vector{Float64}}=nothing,
                           rho_fun::Union{Nothing,Function}=nothing,
                           cap_fn::Union{Nothing,Function}=nothing)
    N = sq.N
    n = sq.p + 1
    nv = n * n
    fd = make_fedata(sq.p, max(sq.p - 1, 1))
    nl = length(sq.leaves)
    need_gal = (advection === :galerkin || advection === :skew)
    need_con = (advection === :conservative || advection === :skew)

    IG = Int[]; JG = Int[]; VG = Float64[]
    IC = Int[]; JC = Int[]; VC = Float64[]
    if need_gal
        sizehint!(IG, nv * nv * nl); sizehint!(JG, nv * nv * nl); sizehint!(VG, nv * nv * nl)
    end
    if need_con
        sizehint!(IC, nv * nv * nl); sizehint!(JC, nv * nv * nl); sizehint!(VC, nv * nv * nl)
    end

    bmask = _semquad_boundary_face_mask(qt, sq)

    # 1-2. Fluid volume & boundary fluxes (matched to BDF2 mesh-interval weights
    #      when previous velocity `(ux_prev, uz_prev)` is supplied).
    use_paired_bdf2 = (c_bdf != 0.0 && sq_prev !== nothing &&
                       ux_prev !== nothing && uz_prev !== nothing &&
                       length(ux_prev) == N && length(uz_prev) == N &&
                       dt_prev > 0.0)
    if use_paired_bdf2
        w_prev_f = -c_bdf * (dt_prev / dt)
        _ale_cg_accum_fluid!(IG, JG, VG, IC, JC, VC, sq_u, ux, uz, fd, bmask,
                             a_bdf, need_gal, need_con;
                             rho_fun=rho_fun, cap_fn=cap_fn)
        _ale_cg_accum_fluid!(IG, JG, VG, IC, JC, VC, sq_prev, ux_prev, uz_prev,
                             fd, bmask, w_prev_f, need_gal, need_con;
                             rho_fun=rho_fun, cap_fn=cap_fn)
    else
        _ale_cg_accum_fluid!(IG, JG, VG, IC, JC, VC, sq_u, ux, uz, fd, bmask,
                             1.0, need_gal, need_con;
                             rho_fun=rho_fun, cap_fn=cap_fn)
    end

    # 3. Mesh-velocity interval(s): `a_bdf * C_mesh(sq -> sq_next) - c_bdf * C_mesh(sq_prev -> sq)`
    _ale_cg_accum_mesh_interval!(IG, JG, VG, IC, JC, VC,
                                 sq, sq_next, qt, fd, bmask, dt, a_bdf,
                                 need_gal, need_con;
                                 rho_fun=rho_fun, cap_fn=cap_fn)
    if c_bdf != 0.0 && sq_prev !== nothing
        _ale_cg_accum_mesh_interval!(IG, JG, VG, IC, JC, VC,
                                     sq_prev, sq, qt, fd, bmask, dt, -c_bdf,
                                     need_gal, need_con;
                                     rho_fun=rho_fun, cap_fn=cap_fn)
    end

    C_gal = need_gal ? sparse(IG, JG, VG, N, N) : spzeros(Float64, N, N)
    C_con = need_con ? sparse(IC, JC, VC, N, N) : spzeros(Float64, N, N)
    if need_gal
        # Subtract exact discrete mass-rate `D_eff` so `(D_eff + C_gal) * 1 == 0` identically
        # on any smooth, spline, curved, or 2:1 AMR mesh!
        D_eff = (a_bdf / dt) * (M_next - M_cur)
        if c_bdf != 0.0 && M_prev !== nothing && sq_prev !== nothing
            D_eff = D_eff - (c_bdf / dt) * (M_cur - M_prev)
        end
        C_gal = C_gal - D_eff
    end
    if advection === :galerkin
        return C_gal
    elseif advection === :conservative
        return C_con
    else
        return 0.5 * (C_gal + C_con)
    end
end
