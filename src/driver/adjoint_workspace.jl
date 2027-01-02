# ---------------------------------------------------------------------------
# Stage V5 (V3-P2-10): Solve-Local Adjoint Workspace & Frozen Quadrature Tables
# ---------------------------------------------------------------------------
#
# Precomputes frozen quadrature-point tangent contractions ONCE per adjoint
# solve (`_AdjKuTable`, `_AdjEnergyUTable`) and holds reusable Krylov/precond
# scratch buffers (`_AdjointSolveWorkspace`) with zero global mutable state
# (100% `SolverContext`-reentrant and 0-ULP deterministic across thread counts).

struct _AdjKuTable{G<:AbstractGeometry}
    has_any::Bool
    g::G
    nq::Int
    nleaf::Int
    phi_tab::Matrix{Float64}
    dxi_tab::Matrix{Float64}
    deta_tab::Matrix{Float64}
    lm_tab::Any
    idx::Any
    sxx::Vector{Float64}
    szz::Vector{Float64}
    sxz::Vector{Float64}
    sphi::Vector{Float64}
end

function _build_adj_ku_table(g::G, sq::SemQuad, q::Int, pr::Params,
                             theta::Vector{Float64}, u::Vector{Float64},
                             deta_T_fun::DT, nthreads::Int) where {G<:AbstractGeometry,DT}
    N = sq.N
    p = sq.p
    n = p + 1
    nv = n * n
    fd = make_fedata(p, q)
    nq = fd.nq
    nq2 = nq * nq
    nl = length(sq.leaves)
    is_box = g isa CartesianBox
    is_axisym = g isa AxisymmetricShell
    nt = _par_thread_count(nthreads, nl)
    phi_tab, dxi_tab, deta_tab = _ale_cg_basis_tables(p, fd)

    if deta_T_fun === nothing && pr.eta_law === :const && pr.eta_custom === nothing
        return _AdjKuTable{G}(false, g, nq, nl, phi_tab, dxi_tab, deta_tab,
                              nothing, nothing, Float64[], Float64[], Float64[], Float64[])
    end

    if is_box
        lm_tab = nothing; idx = nothing
    else
        tab = _geom_cache(g, sq, fd)
        lm_tab = _ensure_leaf_metrics!(tab; nthreads=nt)::Vector{MappedLeafMetric}
        idx = Int[tab.index[lf] for lf in sq.leaves]
    end

    tot = nl * nq2
    sxx = zeros(Float64, tot)
    szz = zeros(Float64, tot)
    sxz = zeros(Float64, tot)
    sphi = is_axisym ? zeros(Float64, tot) : Float64[]
    any_flags = fill(false, max(1, nt))
    has_dT = deta_T_fun !== nothing
    dev = pr.deviatoric

    _par_for_chunks!(nl, nt) do tid, rng
        loc_any = false
        @inbounds for li in rng
            lf = sq.leaves[li]
            ids = sq.elem[lf]
            if is_box
                hx = leaf_hx(sq, lf[1]); hy = leaf_hy(sq, lf[1])
                x0 = lf[2] * hx; y0 = lf[3] * hy
                w_box = 0.25 * hx * hy
                ihx = 2.0 / hx; ihy = 2.0 / hy
                lm = nothing
            else
                hx = 0.0; hy = 0.0; x0 = 0.0; y0 = 0.0; w_box = 0.0; ihx = 0.0; ihy = 0.0
                lm = (lm_tab::Vector{MappedLeafMetric})[(idx::Vector{Int})[li]]
            end
            base = (li - 1) * nq2
            for qy in 1:nq
                wy = fd.gl_w[qy]
                for qx in 1:nq
                    kq = (qy - 1) * nq + qx
                    qidx = base + kq
                    if is_box
                        x = x0 + 0.5 * (fd.gl_x[qx] + 1.0) * hx
                        y = y0 + 0.5 * (fd.gl_x[qy] + 1.0) * hy
                        w = w_box * fd.gl_w[qx] * wy
                        j1 = ihx; j2 = 0.0; j3 = 0.0; j4 = ihy
                    else
                        lm_c = lm::MappedLeafMetric
                        x = lm_c.xq[kq]; y = lm_c.yq[kq]
                        w = lm_c.detJ[kq] * fd.gl_w[qx] * wy
                        j1 = lm_c.jinv[1][kq]; j2 = lm_c.jinv[2][kq]
                        j3 = lm_c.jinv[3][kq]; j4 = lm_c.jinv[4][kq]
                    end
                    Tq = 0.0
                    uxx = 0.0; uxz = 0.0; uzx = 0.0; uzz = 0.0; uxq = 0.0
                    for k in 1:nv
                        gid = ids[k]
                        phk = phi_tab[k, kq]
                        dxi = dxi_tab[k, kq]; deta = deta_tab[k, kq]
                        gxk = j1 * dxi + j2 * deta
                        gzk = j3 * dxi + j4 * deta
                        !has_dT && (Tq += theta[gid] * phk)
                        ukx = u[gid]; ukz = u[N + gid]
                        uxx += ukx * gxk; uxz += ukx * gzk
                        uzx += ukz * gxk; uzz += ukz * gzk
                        is_axisym && (uxq += ukx * phk)
                    end
                    deta_v = if has_dT
                        Float64(deta_T_fun(x, y))
                    else
                        h = is_box ? y : height(g, x, y)
                        _semquad_default_deta_T(g, pr, x, y, h, Tq)
                    end
                    deta_v == 0.0 && continue
                    loc_any = true
                    ephi_u = is_axisym ? (uxq / x) : 0.0
                    exz_u = 0.5 * (uxz + uzx)
                    tr3 = dev ? (2.0 / 3.0) * (uxx + uzz + ephi_u) : 0.0
                    cw = deta_v * w
                    sxx[qidx] = cw * (2.0 * uxx - tr3)
                    szz[qidx] = cw * (2.0 * uzz - tr3)
                    sxz[qidx] = cw * (2.0 * exz_u)
                    if is_axisym
                        sphi[qidx] = cw * (2.0 * ephi_u - tr3) / x
                    end
                end
            end
        end
        any_flags[tid] = loc_any
    end
    has_any = any(any_flags)
    return _AdjKuTable{G}(has_any, g, nq, nl, phi_tab, dxi_tab, deta_tab,
                          lm_tab, idx, sxx, szz, sxz, sphi)
end

function _semquad_adj_ku_T!(out::Vector{Float64}, tab::_AdjKuTable{G},
                            sq::SemQuad, v::Vector{Float64},
                            el_out::Matrix{Float64}, nt::Int) where {G<:AbstractGeometry}
    fill!(out, 0.0)
    tab.has_any || return out
    N = sq.N
    nl = tab.nleaf
    nq = tab.nq
    nq2 = nq * nq
    phi_tab = tab.phi_tab
    dxi_tab = tab.dxi_tab
    deta_tab = tab.deta_tab
    nv = size(phi_tab, 1)
    is_box = G <: CartesianBox
    is_axisym = G <: AxisymmetricShell
    lm_tab = tab.lm_tab
    idx = tab.idx
    sxx = tab.sxx; szz = tab.szz; sxz = tab.sxz; sphi = tab.sphi

    _par_for_chunks!(nl, nt) do _, rng
        @inbounds for li in rng
            lf = sq.leaves[li]
            ids = sq.elem[lf]
            for k in 1:nv
                el_out[k, li] = 0.0
            end
            if is_box
                ihx = 2.0 / leaf_hx(sq, lf[1])
                ihy = 2.0 / leaf_hy(sq, lf[1])
                lm = nothing
            else
                ihx = 0.0; ihy = 0.0
                lm = (lm_tab::Vector{MappedLeafMetric})[(idx::Vector{Int})[li]]
            end
            base = (li - 1) * nq2
            for kq in 1:nq2
                qidx = base + kq
                sx = sxx[qidx]; sz = szz[qidx]; sxz_q = sxz[qidx]
                sp_q = is_axisym ? sphi[qidx] : 0.0
                (sx == 0.0 && sz == 0.0 && sxz_q == 0.0 && sp_q == 0.0) && continue
                if is_box
                    j1 = ihx; j2 = 0.0; j3 = 0.0; j4 = ihy
                else
                    lm_c = lm::MappedLeafMetric
                    j1 = lm_c.jinv[1][kq]; j2 = lm_c.jinv[2][kq]
                    j3 = lm_c.jinv[3][kq]; j4 = lm_c.jinv[4][kq]
                end
                vxx = 0.0; vxz = 0.0; vzx = 0.0; vzz = 0.0; vxq = 0.0
                for k in 1:nv
                    gid = ids[k]
                    dxi = dxi_tab[k, kq]; deta = deta_tab[k, kq]
                    gxk = j1 * dxi + j2 * deta
                    gzk = j3 * dxi + j4 * deta
                    vkx = v[gid]; vkz = v[N + gid]
                    vxx += vkx * gxk; vxz += vkx * gzk
                    vzx += vkz * gxk; vzz += vkz * gzk
                    is_axisym && (vxq += vkx * phi_tab[k, kq])
                end
                c = sx * vxx + sz * vzz + sxz_q * (vxz + vzx) + (is_axisym ? sp_q * vxq : 0.0)
                for k in 1:nv
                    el_out[k, li] += c * phi_tab[k, kq]
                end
            end
        end
    end
    @inbounds for li in 1:nl
        ids = sq.elem[sq.leaves[li]]
        for k in 1:nv
            out[ids[k]] += el_out[k, li]
        end
    end
    return out
end

# ---------------------------------------------------------------------------
# Frozen quadrature table for `_semquad_adj_energy_u_T` (when built-in viscous
# dissipation is inactive: advection + base-state + latent + adiabatic terms).
# ---------------------------------------------------------------------------
struct _AdjEnergyUTable{G<:AbstractGeometry}
    g::G
    advection::Symbol
    nq::Int
    nleaf::Int
    phi_tab::Matrix{Float64}
    dxi_tab::Matrix{Float64}
    deta_tab::Matrix{Float64}
    lm_tab::Any
    idx::Any
    c_adv_m::Vector{Float64}
    dthx::Vector{Float64}
    dthz::Vector{Float64}
    th_q::Vector{Float64}
    bx::Vector{Float64}
    bz::Vector{Float64}
    bdy_edge_ids::Matrix{Int}
    bdy_phi1d::Matrix{Float64}
    bdy_wx::Matrix{Float64}
    bdy_wz::Matrix{Float64}
end

function _build_adj_energy_u_table(g::G, sq::SemQuad, pr::Params,
                                   theta::Vector{Float64}, theta_n::Vector{Float64},
                                   advection::Symbol,
                                   phases::Vector{PhaseTransition},
                                   latent_implicit::Bool,
                                   rho_cp_fun::R, alpha_rho_fun::A,
                                   nthreads::Int;
                                   qt::Union{Nothing,Quadtree}=nothing) where {G<:AbstractGeometry,R,A}
    p = sq.p
    n = p + 1
    nv = n * n
    fd = make_fedata(p, p - 1)
    nq = fd.nq
    nq2 = nq * nq
    nl = length(sq.leaves)
    is_box = g isa CartesianBox
    nt = _par_thread_count(nthreads, nl)
    phi_tab, dxi_tab, deta_tab = _ale_cg_basis_tables(p, fd)

    if is_box
        lm_tab = nothing; idx = nothing
    else
        tab = _geom_cache(g, sq, fd)
        lm_tab = _ensure_leaf_metrics!(tab; nthreads=nt)::Vector{MappedLeafMetric}
        idx = Int[tab.index[lf] for lf in sq.leaves]
    end

    do_adiab = pr.Di > 0.0 && pr.heating_adiabatic
    has_rcp_fun = rho_cp_fun !== nothing
    has_ar_fun = alpha_rho_fun !== nothing
    rho_cp_eff = pr.rho_cp || pr.rho_heating
    rho_ref = (pr.rho_ref_weight && pr.refstate !== nothing) ?
              (y -> semquad_rho(pr.refstate, y) * semquad_cp(pr.refstate, y)) : nothing
    lat_active = semquad_latent_active(pr, phases)
    lcoef = lat_active ? semquad_latent_coefficients(pr, phases) : Float64[]
    weak_base = (pr.k_fun !== nothing) || _geom_weak_base(g)
    nodal_weak_base = weak_base && (g isa FreeSurfaceAnnulus ||
                                    (g isa FreeSurfaceBox && g.harmonic !== nothing))

    tot = nl * nq2
    c_adv_m = Vector{Float64}(undef, tot)
    dthx = Vector{Float64}(undef, tot)
    dthz = Vector{Float64}(undef, tot)
    th_q = Vector{Float64}(undef, tot)
    bx = Vector{Float64}(undef, tot)
    bz = Vector{Float64}(undef, tot)

    _par_for_chunks!(nl, nt) do _, rng
        tb_loc = nodal_weak_base ? Vector{Float64}(undef, nv) : Float64[]
        @inbounds for li in rng
            lf = sq.leaves[li]
            ids = sq.elem[lf]
            if is_box
                hx = leaf_hx(sq, lf[1]); hy = leaf_hy(sq, lf[1])
                x0 = lf[2] * hx; y0 = lf[3] * hy
                w_box = 0.25 * hx * hy
                ihx = 2.0 / hx; ihy = 2.0 / hy
                lm = nothing
            else
                hx = 0.0; hy = 0.0; x0 = 0.0; y0 = 0.0; w_box = 0.0; ihx = 0.0; ihy = 0.0
                lm = (lm_tab::Vector{MappedLeafMetric})[(idx::Vector{Int})[li]]
            end
            if nodal_weak_base
                for k in 1:nv
                    xn, yn = sq.coords[ids[k]]
                    tb_loc[k] = semquad_base_T(pr, g, xn, yn)
                end
            end
            base = (li - 1) * nq2
            for qy in 1:nq
                wy = fd.gl_w[qy]
                for qx in 1:nq
                    kq = (qy - 1) * nq + qx
                    qidx = base + kq
                    if is_box
                        x = x0 + 0.5 * (fd.gl_x[qx] + 1.0) * hx
                        y = y0 + 0.5 * (fd.gl_x[qy] + 1.0) * hy
                        w = w_box * fd.gl_w[qx] * wy
                        h = y
                        j1 = ihx; j2 = 0.0; j3 = 0.0; j4 = ihy
                    else
                        lm_c = lm::MappedLeafMetric
                        x = lm_c.xq[kq]; y = lm_c.yq[kq]
                        w = lm_c.detJ[kq] * fd.gl_w[qx] * wy
                        h = height(g, x, y)
                        j1 = lm_c.jinv[1][kq]; j2 = lm_c.jinv[2][kq]
                        j3 = lm_c.jinv[3][kq]; j4 = lm_c.jinv[4][kq]
                    end
                    th_v = 0.0; thn_v = 0.0; gthx = 0.0; gthz = 0.0
                    dTbx = 0.0; dTby = 0.0
                    for k in 1:nv
                        gid = ids[k]
                        phk = phi_tab[k, kq]
                        dxi = dxi_tab[k, kq]; deta = deta_tab[k, kq]
                        gxk = j1 * dxi + j2 * deta
                        gzk = j3 * dxi + j4 * deta
                        thk = theta[gid]
                        th_v += thk * phk
                        gthx += thk * gxk
                        gthz += thk * gzk
                        thn_v += theta_n[gid] * phk
                        if nodal_weak_base
                            tbk = tb_loc[k]
                            dTbx += tbk * gxk
                            dTby += tbk * gzk
                        end
                    end
                    Tbase = is_box ? semquad_base_T(pr, y) : semquad_base_T(pr, g, x, y)
                    Tq = Tbase + thn_v
                    rho = if has_rcp_fun
                        Float64(rho_cp_fun(x, y, Tq))
                    elseif rho_cp_eff
                        max(1.0 - Tq, 1.0e-6)
                    elseif rho_ref !== nothing
                        Float64(rho_ref(h))
                    else
                        1.0
                    end
                    lat_cp = 0.0; lat_z_coef = 0.0
                    if lat_active
                        Tl = Tbase + (latent_implicit ? th_v : thn_v)
                        for i in eachindex(phases)
                            Li = lcoef[i]; pt = phases[i]
                            lat_cp += Li * phase_dgamma_dT(pt, h, Tl)
                            lat_z_coef += Li * phase_dgamma_dz(pt, h, Tl)
                        end
                    end
                    c_adv_q = (1.0 + lat_cp) * rho * w
                    c_adv_m[qidx] = c_adv_q
                    dthx[qidx] = gthx
                    dthz[qidx] = gthz
                    th_q[qidx] = th_v
                    bx_q = 0.0; bz_q = 0.0
                    if nodal_weak_base
                        bx_q += c_adv_q * dTbx
                        bz_q += c_adv_q * dTby
                    elseif is_box
                        bz_q += c_adv_q * semquad_base_gradient(pr, y)
                    else
                        dTb_dh = semquad_base_gradient(pr, g, x, y)
                        ghx, ghy = grad_height(g, x, y)
                        bx_q += c_adv_q * dTb_dh * ghx
                        bz_q += c_adv_q * dTb_dh * ghy
                    end
                    if lat_z_coef != 0.0
                        clat_z = rho * lat_z_coef * w
                        if is_box
                            bz_q += clat_z
                        else
                            ghx, ghy = grad_height(g, x, y)
                            bx_q += clat_z * ghx
                            bz_q += clat_z * ghy
                        end
                    end
                    if do_adiab
                        rho_ad = has_ar_fun ? Float64(alpha_rho_fun(x, y, Tq)) :
                                 (pr.refstate === nothing ? 1.0 :
                                  Float64(semquad_rho(pr.refstate, h) *
                                          semquad_alpha(pr.refstate, h)))
                        cad = pr.Di * rho_ad * Tq * w
                        if is_box
                            bz_q += cad
                        else
                            ghx, ghy = grad_height(g, x, y)
                            bx_q += cad * ghx
                            bz_q += cad * ghy
                        end
                    end
                    bx[qidx] = bx_q
                    bz[qidx] = bz_q
                end
            end
        end
    end
    bdy_edge_ids = Matrix{Int}(undef, 0, 0)
    bdy_phi1d = Matrix{Float64}(undef, 0, 0)
    bdy_wx = Matrix{Float64}(undef, 0, 0)
    bdy_wz = Matrix{Float64}(undef, 0, 0)
    if qt !== nothing && (advection === :skew || advection === :conservative)
        bdy_w = advection === :conservative ? 1.0 : 0.5
        is_axisym = g isa AxisymmetricShell
        bmask = _semquad_boundary_face_mask(qt, sq)
        n_bf = 0
        @inbounds for i in eachindex(bmask)
            bmask[i] != 0x00 && (n_bf += 1)
        end
        if n_bf > 0
            bdy_edge_ids = Matrix{Int}(undef, n, n_bf)
            bdy_phi1d = Matrix{Float64}(undef, n, nq)
            @inbounds for q in 1:nq, k in 1:n
                bdy_phi1d[k, q] = fd.phi_v[k, q]
            end
            bdy_wx = Matrix{Float64}(undef, nq, n_bf)
            bdy_wz = Matrix{Float64}(undef, nq, n_bf)
            bf = 0
            @inbounds for (li, lf) in enumerate(sq.leaves)
                b = 4 * (li - 1)
                (bmask[b + 1] | bmask[b + 2] | bmask[b + 3] | bmask[b + 4]) != 0x00 || continue
                ids = sq.elem[lf]
                for s_i in 1:4
                    bmask[b + s_i] != 0x00 || continue
                    bf += 1
                    side = LOGICAL_SIDES[s_i]
                    for k in 1:n
                        bdy_edge_ids[k, bf] = ids[_logical_wall_local_idx(n, side, k)]
                    end
                    for q in 1:nq
                        xf, yf, jraw, nx, ny = _ale_cg_face_point(g, sq, lf, side, fd.gl_x[q])
                        thq_b = 0.0; thnq_b = 0.0
                        for k in 1:n
                            pk = bdy_phi1d[k, q]
                            gid = bdy_edge_ids[k, bf]
                            thq_b += theta[gid] * pk
                            thnq_b += theta_n[gid] * pk
                        end
                        h_b = is_box ? yf : height(g, xf, yf)
                        Tb_b = is_box ? semquad_base_T(pr, yf) : semquad_base_T(pr, g, xf, yf)
                        Tq_b = Tb_b + thnq_b
                        rho_b = if has_rcp_fun
                            Float64(rho_cp_fun(xf, yf, Tq_b))
                        elseif rho_cp_eff
                            max(1.0 - Tq_b, 1.0e-6)
                        elseif rho_ref !== nothing
                            Float64(rho_ref(h_b))
                        else
                            1.0
                        end
                        lat_cp_b = 0.0
                        if lat_active
                            Tl_b = Tb_b + (latent_implicit ? thq_b : thnq_b)
                            for i in eachindex(phases)
                                lat_cp_b += lcoef[i] * phase_dgamma_dT(phases[i], h_b, Tl_b)
                            end
                        end
                        mw = is_axisym ? (2.0 * pi * max(xf, 0.0)) : 1.0
                        cb_q = bdy_w * fd.gl_w[q] * jraw * mw * (1.0 + lat_cp_b) * rho_b * thq_b
                        bdy_wx[q, bf] = cb_q * nx
                        bdy_wz[q, bf] = cb_q * ny
                    end
                end
            end
        end
    end
    return _AdjEnergyUTable{G}(g, advection, nq, nl, phi_tab, dxi_tab, deta_tab,
                               lm_tab, idx, c_adv_m, dthx, dthz, th_q, bx, bz,
                               bdy_edge_ids, bdy_phi1d, bdy_wx, bdy_wz)
end

function _semquad_adj_energy_u_T!(gu::Vector{Float64}, tab::_AdjEnergyUTable{G},
                                  sq::SemQuad, w_adj::Vector{Float64},
                                  el_x::Matrix{Float64}, el_z::Matrix{Float64},
                                  nt::Int; gauge_proj=nothing) where {G<:AbstractGeometry}
    fill!(gu, 0.0)
    N = sq.N
    nl = tab.nleaf
    nq = tab.nq
    nq2 = nq * nq
    phi_tab = tab.phi_tab
    dxi_tab = tab.dxi_tab
    deta_tab = tab.deta_tab
    nv = size(phi_tab, 1)
    is_box = G <: CartesianBox
    adv = tab.advection
    need_dw = adv !== :galerkin
    lm_tab = tab.lm_tab
    idx = tab.idx
    c_adv_m = tab.c_adv_m
    dthx = tab.dthx; dthz = tab.dthz; th_q = tab.th_q
    bx = tab.bx; bz = tab.bz

    _par_for_chunks!(nl, nt) do _, rng
        @inbounds for li in rng
            lf = sq.leaves[li]
            ids = sq.elem[lf]
            for k in 1:nv
                el_x[k, li] = 0.0
                el_z[k, li] = 0.0
            end
            if need_dw
                if is_box
                    ihx = 2.0 / leaf_hx(sq, lf[1])
                    ihy = 2.0 / leaf_hy(sq, lf[1])
                    lm = nothing
                else
                    ihx = 0.0; ihy = 0.0
                    lm = (lm_tab::Vector{MappedLeafMetric})[(idx::Vector{Int})[li]]
                end
            else
                ihx = 0.0; ihy = 0.0; lm = nothing
            end
            base = (li - 1) * nq2
            for kq in 1:nq2
                qidx = base + kq
                wq = 0.0; dwx = 0.0; dwz = 0.0
                if need_dw
                    if is_box
                        j1 = ihx; j2 = 0.0; j3 = 0.0; j4 = ihy
                    else
                        lm_c = lm::MappedLeafMetric
                        j1 = lm_c.jinv[1][kq]; j2 = lm_c.jinv[2][kq]
                        j3 = lm_c.jinv[3][kq]; j4 = lm_c.jinv[4][kq]
                    end
                    for k in 1:nv
                        wk = w_adj[ids[k]]
                        wq += wk * phi_tab[k, kq]
                        dxi = dxi_tab[k, kq]; deta = deta_tab[k, kq]
                        dwx += wk * (j1 * dxi + j2 * deta)
                        dwz += wk * (j3 * dxi + j4 * deta)
                    end
                    (wq == 0.0 && dwx == 0.0 && dwz == 0.0) && continue
                else
                    for k in 1:nv
                        wq += w_adj[ids[k]] * phi_tab[k, kq]
                    end
                    wq == 0.0 && continue
                end
                cm = c_adv_m[qidx]
                if adv === :galerkin
                    fx_u = (cm * dthx[qidx] + bx[qidx]) * wq
                    fz_u = (cm * dthz[qidx] + bz[qidx]) * wq
                elseif adv === :conservative
                    ct = -cm * th_q[qidx]
                    fx_u = ct * dwx + bx[qidx] * wq
                    fz_u = ct * dwz + bz[qidx] * wq
                else
                    ch = 0.5 * cm
                    fx_u = ch * (wq * dthx[qidx] - th_q[qidx] * dwx) + bx[qidx] * wq
                    fz_u = ch * (wq * dthz[qidx] - th_q[qidx] * dwz) + bz[qidx] * wq
                end
                for k in 1:nv
                    phk = phi_tab[k, kq]
                    el_x[k, li] += fx_u * phk
                    el_z[k, li] += fz_u * phk
                end
            end
        end
    end
    @inbounds for li in 1:nl
        ids = sq.elem[sq.leaves[li]]
        for k in 1:nv
            gid = ids[k]
            gu[gid] += el_x[k, li]
            gu[N + gid] += el_z[k, li]
        end
    end
    n_bf = size(tab.bdy_edge_ids, 2)
    if n_bf > 0
        n1 = size(tab.bdy_edge_ids, 1)
        b_ids = tab.bdy_edge_ids
        b_phi = tab.bdy_phi1d
        b_wx = tab.bdy_wx
        b_wz = tab.bdy_wz
        @inbounds for bf in 1:n_bf
            for q in 1:nq
                wq_b = 0.0
                for k in 1:n1
                    wq_b += w_adj[b_ids[k, bf]] * b_phi[k, q]
                end
                wq_b == 0.0 && continue
                fx_b = wq_b * b_wx[q, bf]
                fz_b = wq_b * b_wz[q, bf]
                for k in 1:n1
                    gid = b_ids[k, bf]
                    pk = b_phi[k, q]
                    gu[gid] += fx_b * pk
                    gu[N + gid] += fz_b * pk
                end
            end
        end
    end
    if gauge_proj !== nothing
        # Apply P_gauge' in place with zero allocations (matches `_semquad_apply_gauge_proj_T`)
        gz = gauge_proj.z::Vector{Float64}
        ga = gauge_proj.a::Vector{Float64}
        c = dot(gz, gu)
        @inbounds @simd for i in eachindex(gu)
            gu[i] -= c * ga[i]
        end
    end
    return gu
end

# Solve-local workspace for `_solve_adjoint_from_ctx` (0 global mutable state).
struct _AdjointSolveWorkspace
    nt_par::Int
    ku_tab::Any
    eu_tab::Any
    y_out::Vector{Float64}
    z_out::Vector{Float64}
    v_u::Vector{Float64}
    w_th::Vector{Float64}
    w_chi::Vector{Float64}
    Ktlu::Vector{Float64}
    gu_E::Vector{Float64}
    g_ku::Vector{Float64}
    g_buoy::Vector{Float64}
    g_tmpN::Vector{Float64}
    rhs_sad::Vector{Float64}
    z_th::Vector{Float64}
    z_chi::Vector{Float64}
    tmp_u::Vector{Float64}
    tmp_p::Vector{Float64}
    tmp_th::Vector{Float64}
    work_kp_p::Vector{Float64}
    el_ku::Matrix{Float64}
    el_ex::Matrix{Float64}
    el_ez::Matrix{Float64}
end

function _build_adjoint_workspace(@nospecialize(ctx), ss::SemStokes, pr::Params,
                                  theta::Vector{Float64}, ufull::Vector{Float64},
                                  rho_cp_fun::Any, alpha_rho_fun::Any,
                                  nthreads::Int)
    sq = ss.su
    N = sq.N
    nf, nfp, nt = ctx.nf, ctx.nfp, ctx.nt
    is_weak = hasproperty(ctx, :weak) && ctx.weak
    nw = is_weak ? ctx.nw : 0
    ntot = nf + nfp + nt + nw
    nl = length(sq.leaves)
    nv = (sq.p + 1)^2
    nt_par = _par_thread_count(nthreads, nl)

    ku_tab = _build_adj_ku_table(sq.geom, sq, ss.q, pr, theta, ufull, ctx.deta_T_fun, nt_par)
    diss_ctx = hasproperty(ctx, :dissipation_fun) ? ctx.dissipation_fun : nothing
    do_diss = pr.Di > 0.0 && pr.heating_dissipation && diss_ctx === nothing
    adv_ctx = hasproperty(ctx, :advection) ? ctx.advection : :galerkin
    eu_tab = do_diss ? nothing :
             _build_adj_energy_u_table(sq.geom, sq, pr, theta, ctx.theta_n,
                                       adv_ctx, ctx.phases, ctx.latent_implicit,
                                       rho_cp_fun, alpha_rho_fun, nt_par; qt=ctx.qt)
    return _AdjointSolveWorkspace(
        nt_par, ku_tab, eu_tab,
        zeros(Float64, ntot), zeros(Float64, ntot),
        zeros(Float64, 2 * N), zeros(Float64, N),
        is_weak ? zeros(Float64, N) : Float64[],
        zeros(Float64, nf), zeros(Float64, 2 * N),
        zeros(Float64, N), zeros(Float64, N), zeros(Float64, N),
        zeros(Float64, nf + nfp),
        zeros(Float64, nt), is_weak ? zeros(Float64, nw) : Float64[],
        zeros(Float64, nf), zeros(Float64, nfp), zeros(Float64, nt),
        zeros(Float64, ss.sp.N),
        Matrix{Float64}(undef, nv, nl),
        Matrix{Float64}(undef, nv, nl),
        Matrix{Float64}(undef, nv, nl))
end

# Zero-allocation in-place `y_out .= J' * lambda` using `_AdjointSolveWorkspace`.
# Safe for `fgmres_restarted` (`:mg` path), which immediately copies `y_out` into `W[:, k]`.
function _semquad_adjoint_jtvp_ws!(ws::_AdjointSolveWorkspace, @nospecialize(ctx),
                                   theta::Vector{Float64}, ufull::Vector{Float64},
                                   lambda::Vector{Float64}, Mv;
                                   N::Int, sq::SemQuad, q::Int, pr::Params,
                                   applyKtan_T::Union{Nothing,Function}=nothing,
                                   applyKp_T::Union{Nothing,Function}=nothing,
                                   Mv_x::Union{Nothing,Any}=nothing,
                                   Mv_phase::Union{Nothing,Any}=nothing,
                                   Mv_buoy::Union{Nothing,Any}=nothing,
                                   rho_cp_fun::Any=nothing,
                                   alpha_rho_fun::Any=nothing,
                                   steady_thn::Bool=false)
    nf, nfp, nt = ctx.nf, ctx.nfp, ctx.nt
    is_weak = hasproperty(ctx, :weak) && ctx.weak
    nw = is_weak ? ctx.nw : 0
    ntot = nf + nfp + nt + nw
    Cu, Cp, Cfree = ctx.sys.Cu, ctx.sys.Cp, ctx.parts.Cfree
    g = sq.geom
    gp_ctx = hasproperty(ctx, :gauge_proj) ? ctx.gauge_proj : nothing
    u_e = hasproperty(ctx, :u_energy) ? ctx.u_energy : ufull
    pfull_ctx = hasproperty(ctx, :pfull) ? ctx.pfull : nothing
    sp_ctx = hasproperty(ctx, :sp) ? ctx.sp : nothing
    chi_ctx = is_weak ? ctx.chi : nothing
    adv_ctx = hasproperty(ctx, :advection) ? ctx.advection : :galerkin
    ev_ctx = hasproperty(ctx, :ev) ? Float64(ctx.ev) : 0.0
    has_el = hasproperty(ctx, :make_elastic) && ctx.make_elastic !== nothing
    diss_ctx = hasproperty(ctx, :dissipation_fun) ? ctx.dissipation_fun : nothing
    mk_diss_adj = hasproperty(ctx, :make_dissipation_adj) ? ctx.make_dissipation_adj : nothing

    lu = @view lambda[1:nf]
    lp = @view lambda[(nf + 1):(nf + nfp)]
    lth = @view lambda[(nf + nfp + 1):(nf + nfp + nt)]
    yu = @view ws.y_out[1:nf]
    yp = @view ws.y_out[(nf + 1):(nf + nfp)]
    yth = @view ws.y_out[(nf + nfp + 1):(nf + nfp + nt)]

    mul!(ws.v_u, Cu, lu)
    mul!(ws.w_th, Cfree, lth)

    # 1. Row u: -Ktan' * lu - Bs' * lp + Cu' * gu_E
    (applyKtan_T::Function)(ws.Ktlu, lu)
    mul!(ws.tmp_u, transpose(ctx.sys.Bs), lp)
    @inbounds @simd for i in 1:nf
        yu[i] = -ws.Ktlu[i] - ws.tmp_u[i]
    end

    gth_diss = nothing
    gp_diss = nothing
    gchi_diss = nothing
    if ws.eu_tab !== nothing
        _semquad_adj_energy_u_T!(ws.gu_E, ws.eu_tab, sq, ws.w_th,
                                 ws.el_ex, ws.el_ez, ws.nt_par;
                                 gauge_proj=gp_ctx)
        mul!(yu, transpose(Cu), ws.gu_E, 1.0, 1.0)
    else
        gu_E_v, gth_diss, gp_diss, gchi_diss = _semquad_adj_energy_u_T(
            sq, pr, theta, ctx.theta_n, u_e, ws.w_th;
            qt=ctx.qt, advection=adv_ctx,
            eta_fun=ctx.eta_fun, deta_T_fun=ctx.deta_T_fun,
            deta_eps_fun=ctx.deta_eps_fun,
            dp_fun=ctx.dp_fun,
            dchi_fun=(hasproperty(ctx, :dchi_fun) ? ctx.dchi_fun : nothing),
            dissipation_fun=diss_ctx,
            pfull=pfull_ctx, sp=sp_ctx,
            phases=ctx.phases, latent_implicit=ctx.latent_implicit,
            rho_cp_fun=rho_cp_fun, alpha_rho_fun=alpha_rho_fun,
            u_stokes=ufull, gauge_proj=gp_ctx)
        mul!(yu, transpose(Cu), gu_E_v, 1.0, 1.0)
    end

    # 2. Row p: -(Bt + Kp)' * lu + Cp' * gp_diss
    mul!(yp, transpose(ctx.sys.Bt), lu, -1.0, 0.0)
    if ctx.sys.Kp_red !== nothing
        mul!(yp, transpose(ctx.sys.Kp_red), lu, -1.0, 1.0)
    elseif applyKp_T !== nothing
        (applyKp_T::Function)(ws.tmp_p, lu)
        @inbounds @simd for i in 1:nfp
            yp[i] -= ws.tmp_p[i]
        end
    end
    if gp_diss !== nothing
        mul!(yp, transpose(Cp), gp_diss, 1.0, 1.0)
    end

    # 3. Row theta: Cfree' * (g_buoy - g_ku + gth_diss) + Ar' * lth
    vx_view = @view ws.v_u[1:N]
    vz_view = @view ws.v_u[(N + 1):(2 * N)]
    if hasproperty(ctx, :dbuoy_dth_fn) && ctx.dbuoy_dth_fn !== nothing
        wb = Mv_buoy
        if g isa CartesianBox
            mul!(ws.g_buoy, transpose(wb), vz_view)
        else
            mul!(ws.g_buoy, transpose(wb[1]), vx_view)
            mul!(ws.g_buoy, transpose(wb[2]), vz_view, 1.0, 1.0)
        end
    elseif isempty(ctx.phases)
        if g isa CartesianBox
            mul!(ws.g_buoy, transpose(Mv), vz_view, pr.Ra, 0.0)
        else
            mul!(ws.g_buoy, transpose(Mv_x), vx_view, pr.Ra, 0.0)
            mul!(ws.g_buoy, transpose(Mv), vz_view, pr.Ra, 1.0)
        end
    else
        wph = Mv_phase
        if g isa CartesianBox
            mul!(ws.g_buoy, transpose(wph), vz_view)
        else
            mul!(ws.g_buoy, transpose(wph[1]), vx_view)
            mul!(ws.g_buoy, transpose(wph[2]), vz_view, 1.0, 1.0)
        end
    end
    _semquad_adj_ku_T!(ws.g_ku, ws.ku_tab, sq, ws.v_u, ws.el_ku, ws.nt_par)
    if gth_diss === nothing
        @inbounds @simd for i in 1:N
            ws.g_tmpN[i] = ws.g_buoy[i] - ws.g_ku[i]
        end
    else
        @inbounds @simd for i in 1:N
            ws.g_tmpN[i] = ws.g_buoy[i] - ws.g_ku[i] + gth_diss[i]
        end
    end
    mul!(yth, transpose(Cfree), ws.g_tmpN)
    mul!(yth, transpose(ctx.parts.Ar), lth, 1.0, 1.0)

    gchi_extra = is_weak ? zeros(Float64, N) : nothing

    if ctx.latent_implicit
        g_lat = _semquad_adj_latent_implicit_T(
            sq, pr, ctx.phases, theta, ctx.theta_n, ctx.theta_nm1,
            u_e, ws.w_th, ctx.parts.ca, ctx.parts.cb, ctx.parts.cc;
            qt=ctx.qt, advection=adv_ctx, rho_cp_fun=rho_cp_fun)
        mul!(yth, transpose(Cfree), g_lat, 1.0, 1.0)
    end
    if ev_ctx > 0.0
        ev_cmax_ctx = hasproperty(ctx, :ev_cmax) ? Float64(ctx.ev_cmax) : 0.052
        ev_alpha_ctx = hasproperty(ctx, :ev_alpha) ? Int(ctx.ev_alpha) : 2
        ev_ts_ctx = hasproperty(ctx, :ev_timestep) ? Int(ctx.ev_timestep) : 0
        gu_ev, gthn_ev, gthnm1_ev = _semquad_adj_ev_T(
            sq, pr, theta, ctx.theta_n, ctx.theta_nm1,
            u_e, ws.w_th, Float64(ctx.dt), Float64(ctx.dt_prev);
            ev=ev_ctx, ev_cmax=ev_cmax_ctx, ev_alpha=ev_alpha_ctx,
            ev_timestep=ev_ts_ctx, gauge_proj=gp_ctx)
        mul!(yu, transpose(Cu), gu_ev, 1.0, 1.0)
        if steady_thn
            @inbounds @simd for i in 1:N
                ws.g_tmpN[i] = gthn_ev[i] + gthnm1_ev[i]
            end
            mul!(yth, transpose(Cfree), ws.g_tmpN, 1.0, 1.0)
        end
    end
    if hasproperty(ctx, :deta_u_corr_fun) && ctx.deta_u_corr_fun !== nothing
        gu_corr = _semquad_adj_ku_vep_corr_T(sq, pr, ufull, ws.v_u, ctx.deta_u_corr_fun::Function)
        mul!(yu, transpose(Cu), gu_corr, -1.0, 1.0)
    end
    if has_el
        gauge_s = hasproperty(ctx.sys, :gauge) ? ctx.sys.gauge : :none
        g_exx, g_eyy, g_exy = _semquad_adj_elastic_load_T(g, sq, ws.v_u; gauge=gauge_s)
        el_adj = (ctx.make_elastic_adj::Function)(theta, ufull, pfull_ctx, chi_ctx,
                                                  g_exx, g_eyy, g_exy)
        mul!(yu, transpose(Cu), el_adj.gu, 1.0, 1.0)
        mul!(yp, transpose(Cp), el_adj.gp, 1.0, 1.0)
        mul!(yth, transpose(Cfree), el_adj.gth, 1.0, 1.0)
        if is_weak && el_adj.gchi !== nothing
            (gchi_extra::Vector{Float64}) .+= el_adj.gchi
        end
    end
    if diss_ctx !== nothing && pr.Di > 0.0 && pr.heating_dissipation
        gu_d, gp_d, gth_d, gchi_d = _semquad_adj_dissipation_fun_T(
            sq, pr, theta, ufull, pfull_ctx, chi_ctx, u_e, ws.w_th, diss_ctx::Function;
            make_dissipation_adj=mk_diss_adj, gauge_proj=gp_ctx)
        mul!(yu, transpose(Cu), gu_d, 1.0, 1.0)
        gp_d === nothing || mul!(yp, transpose(Cp), gp_d, 1.0, 1.0)
        gth_d === nothing || mul!(yth, transpose(Cfree), gth_d, 1.0, 1.0)
        if is_weak && gchi_d !== nothing
            (gchi_extra::Vector{Float64}) .+= gchi_d
        end
    end
    if steady_thn
        hs_ctx = hasproperty(ctx, :heating_scale) ? Float64(ctx.heating_scale) : 1.0
        g_lag = _semquad_adj_energy_thn_T(
            sq, pr, theta, ctx.theta_n, ctx.theta_nm1, u_e, ws.w_th,
            ctx.parts.ca, ctx.parts.cb, ctx.parts.cc;
            qt=ctx.qt, advection=adv_ctx,
            phases=ctx.phases, latent_implicit=ctx.latent_implicit,
            rho_cp_fun=rho_cp_fun, alpha_rho_fun=alpha_rho_fun,
            heating_scale=hs_ctx)
        g_lag === nothing || mul!(yth, transpose(Cfree), g_lag, -1.0, 1.0)
        c_m = ctx.parts.cb - ctx.parts.cc
        if c_m != 0.0
            mul!(ws.g_tmpN, transpose(ctx.parts.M), ws.w_th)
            mul!(yth, transpose(Cfree), ws.g_tmpN, -c_m, 1.0)
        end
    end
    if is_weak
        lchi = @view lambda[(nf + nfp + nt + 1):ntot]
        ychi = @view ws.y_out[(nf + nfp + nt + 1):ntot]
        Cfree_W = ctx.partsW.Cfree
        mul!(ws.w_chi, Cfree_W, lchi)
        gu_W = _semquad_adj_weak_u_T(
            sq, sp_ctx, pr, theta, u_e, pfull_ctx, chi_ctx, ws.w_chi;
            qt=ctx.qt, advection=adv_ctx,
            grain_d=(hasproperty(ctx, :grain_d) ? ctx.grain_d : nothing),
            gauge_proj=gp_ctx)
        mul!(yu, transpose(Cu), gu_W, 1.0, 1.0)
        mul!(ychi, transpose(ctx.partsW.Ar), lchi)
        if ctx.Kchi_red !== nothing
            mul!(ychi, transpose(ctx.Kchi_red), lu, -1.0, 1.0)
        end
        if gchi_diss !== nothing
            mul!(ychi, transpose(Cfree_W), gchi_diss, 1.0, 1.0)
        end
        if gchi_extra !== nothing
            mul!(ychi, transpose(Cfree_W), gchi_extra, 1.0, 1.0)
        end
        if steady_thn
            c_m_w = ctx.partsW.cb - ctx.partsW.cc
            if c_m_w != 0.0
                mul!(ws.g_tmpN, transpose(ctx.partsW.M), ws.w_chi)
                mul!(ychi, transpose(Cfree_W), ws.g_tmpN, -c_m_w, 1.0)
            end
        end
    end
    return ws.y_out
end
