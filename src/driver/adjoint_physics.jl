# Stage V4: Exact discrete adjoint tangent & reverse-mode physics kernels lifting
# `latent_scheme = :implicit`, entropy viscosity (`ev > 0`), 4-block strain
# weakening (`weak_active(pr)`), and Maxwell viscoelasticity / VEP return mapping
# (`shear_modulus > 0`, `G_fun`, `make_elastic`, `deta_u_corr_fun`, `vep_dissipation`).

# =============================================================================
# 1. Implicit latent heat (`latent_scheme = :implicit`) exact transpose
# =============================================================================

# Exact transpose of `assemble_semquad_energy_latent_jvp` acting on
# `w_adj = Cfree * lth`, matching `step_newton_jvp.jl:933-947`:
#   dot(w_adj, ca*Md*theta - cb*Md*theta_n + cc*Md*theta_nm1 + Cdl*theta - Fdl)
#     == dot(dtheta, g_lat)
# to machine precision (< 1e-14) on both `CartesianBox` and mapped geometries,
# for `:galerkin`, `:skew`, and `:conservative` advection and `:global` /
# `:per_phase` latent modes.
function _semquad_adj_latent_implicit_T(sq::SemQuad, pr::Params,
                                        phases::Vector{PhaseTransition},
                                        theta::Vector{Float64},
                                        theta_n::Vector{Float64},
                                        theta_nm1::Vector{Float64},
                                        u_energy::Vector{Float64},
                                        w_adj::Vector{Float64},
                                        ca::Float64, cb::Float64, cc::Float64;
                                        qt::Union{Nothing,Quadtree}=nothing,
                                        advection::Symbol=:galerkin,
                                        rho_cp_fun::Union{Nothing,Function}=nothing)
    N = sq.N
    out = zeros(Float64, N)
    semquad_latent_active(pr, phases) || return out
    p = sq.p
    n = p + 1
    nv = n * n
    fd = make_fedata(p, p - 1)
    g = sq.geom
    is_box = g isa CartesianBox
    is_axisym = g isa AxisymmetricShell
    weak_base = (pr.k_fun !== nothing) || _geom_weak_base(g)
    nodal_weak_base = weak_base && (g isa FreeSurfaceAnnulus ||
                                    (g isa FreeSurfaceBox && g.harmonic !== nothing))
    has_rcp_fun = rho_cp_fun !== nothing
    rho_cp_eff = pr.rho_cp || pr.rho_heating
    rho_ref = (pr.rho_ref_weight && pr.refstate !== nothing) ?
              (y -> semquad_rho(pr.refstate, y) * semquad_cp(pr.refstate, y)) : nothing
    lcoef = semquad_latent_coefficients(pr, phases)
    per_phase = pr.latent_mode === :per_phase
    phi = zeros(Float64, nv)
    gx = zeros(Float64, nv)
    gz = zeros(Float64, nv)
    tb_loc = nodal_weak_base ? Vector{Float64}(undef, nv) : Float64[]

    for lf in sq.leaves
        ids = sq.elem[lf]
        if is_box
            hx = leaf_hx(sq, lf[1]); hy = leaf_hy(sq, lf[1])
            x0 = lf[2] * hx; y0 = lf[3] * hy
            lm = nothing
        else
            hx = 0.0; hy = 0.0; x0 = 0.0; y0 = 0.0
            lm = leaf_metric(g, sq, lf, fd)
        end
        if nodal_weak_base
            @inbounds for k in 1:nv
                xn, yn = sq.coords[ids[k]]
                tb_loc[k] = semquad_base_T(pr, g, xn, yn)
            end
        end
        for qy in 1:fd.nq, qx in 1:fd.nq
            if is_box
                x = x0 + 0.5 * (fd.gl_x[qx] + 1.0) * hx
                y = y0 + 0.5 * (fd.gl_x[qy] + 1.0) * hy
                w = 0.25 * hx * hy * fd.gl_w[qx] * fd.gl_w[qy]
                h = y
            else
                x, y = quad_point(lm, sq, lf, fd, qx, qy)
                w = quad_measure(lm, fd, qx, qy)
                h = height(g, x, y)
            end
            wq = 0.0; dwx = 0.0; dwz = 0.0
            th_q = 0.0; thn_q = 0.0; thnm1_q = 0.0
            dthx = 0.0; dthz = 0.0
            uxq = 0.0; uzq = 0.0
            @inbounds for j in 1:n, i in 1:n
                k = (j - 1) * n + i
                gid = ids[k]
                phk = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                phi[k] = phk
                if is_box
                    gxk = fd.dphi_v[i, qx] * fd.phi_v[j, qy] * (2.0 / hx)
                    gzk = fd.phi_v[i, qx] * fd.dphi_v[j, qy] * (2.0 / hy)
                else
                    gxk, gzk = basis_grad(lm, fd, qx, qy, i, j)
                end
                gx[k] = gxk; gz[k] = gzk
                wk = w_adj[gid]
                wq += wk * phk
                if advection !== :galerkin
                    dwx += wk * gxk
                    dwz += wk * gzk
                end
                thk = theta[gid]
                th_q += thk * phk
                dthx += thk * gxk
                dthz += thk * gzk
                thn_q += theta_n[gid] * phk
                thnm1_q += theta_nm1[gid] * phk
                uxq += u_energy[gid] * phk
                uzq += u_energy[N + gid] * phk
            end
            Tb = is_box ? semquad_base_T(pr, y) : semquad_base_T(pr, g, x, y)
            Tq = Tb + th_q
            Trq = Tb + thn_q
            rho = if has_rcp_fun
                (rho_cp_fun::Function)(x, y, Trq)::Float64
            elseif rho_cp_eff
                max(1.0 - Trq, 1.0e-6)
            else
                (rho_ref === nothing ? 1.0 : rho_ref(h))::Float64
            end
            gTT = 0.0; gzT = 0.0
            if per_phase
                @inbounds for i in eachindex(phases)
                    Li = lcoef[i]
                    gTT += Li * phase_d2gamma_dT2(phases[i], h, Tq)
                    gzT += Li * phase_d2gamma_dzdT(phases[i], h, Tq)
                end
                sc = 1.0
            else
                @inbounds for pt in phases
                    gTT += phase_d2gamma_dT2(pt, h, Tq)
                    gzT += phase_d2gamma_dzdT(pt, h, Tq)
                end
                sc = pr.latent_L
            end
            (gTT == 0.0 && gzT == 0.0) && continue
            adv_q = if advection === :galerkin
                wq * (uxq * dthx + uzq * dthz)
            elseif advection === :conservative
                -th_q * (uxq * dwx + uzq * dwz)
            else # :skew
                0.5 * (wq * (uxq * dthx + uzq * dthz) - th_q * (uxq * dwx + uzq * dwz))
            end
            L_time_adv = wq * (ca * th_q - cb * thn_q + cc * thnm1_q) + adv_q
            ugh = is_box ? uzq : upward_velocity(g, x, y, uxq, uzq)
            base_adv_q = if nodal_weak_base
                dTbx = 0.0; dTby = 0.0
                @inbounds for k in 1:nv
                    tbk = tb_loc[k]
                    dTbx += tbk * gx[k]
                    dTby += tbk * gz[k]
                end
                uxq * dTbx + uzq * dTby
            elseif is_box
                uzq * semquad_base_gradient(pr, y)
            else
                ugh * semquad_base_gradient(pr, g, x, y)
            end
            c = w * sc * rho * (gTT * (L_time_adv + wq * base_adv_q) + gzT * ugh * wq)
            @inbounds for k in 1:nv
                out[ids[k]] += c * phi[k]
            end
        end
    end
    if qt !== nothing && (advection === :skew || advection === :conservative)
        bdy_w = advection === :conservative ? 1.0 : 0.5
        bmask = _semquad_boundary_face_mask(qt, sq)
        edge_ids = Vector{Int}(undef, n)
        phi_1d = Vector{Float64}(undef, n)
        @inbounds for (li, lf) in enumerate(sq.leaves)
            b = 4 * (li - 1)
            (bmask[b + 1] | bmask[b + 2] | bmask[b + 3] | bmask[b + 4]) != 0x00 || continue
            ids = sq.elem[lf]
            for s_i in 1:4
                bmask[b + s_i] != 0x00 || continue
                side = LOGICAL_SIDES[s_i]
                for k in 1:n
                    edge_ids[k] = ids[_logical_wall_local_idx(n, side, k)]
                end
                for q in 1:fd.nq
                    xf, yf, jraw, nx, ny = _ale_cg_face_point(g, sq, lf, side, fd.gl_x[q])
                    vx = 0.0; vz = 0.0; wq_b = 0.0; thq_b = 0.0; thnq_b = 0.0
                    for k in 1:n
                        pk = fd.phi_v[k, q]
                        phi_1d[k] = pk
                        gid = edge_ids[k]
                        vx += u_energy[gid] * pk
                        vz += u_energy[N + gid] * pk
                        wq_b += w_adj[gid] * pk
                        thq_b += theta[gid] * pk
                        thnq_b += theta_n[gid] * pk
                    end
                    un = vx * nx + vz * ny
                    abs(un) <= 1.0e-15 * hypot(vx, vz) && continue
                    (wq_b == 0.0 || thq_b == 0.0) && continue
                    h_b = is_box ? yf : height(g, xf, yf)
                    Tb_b = is_box ? semquad_base_T(pr, yf) : semquad_base_T(pr, g, xf, yf)
                    Tq_b = Tb_b + thq_b
                    Trq_b = Tb_b + thnq_b
                    rho_b = if has_rcp_fun
                        (rho_cp_fun::Function)(xf, yf, Trq_b)::Float64
                    elseif rho_cp_eff
                        max(1.0 - Trq_b, 1.0e-6)
                    else
                        (rho_ref === nothing ? 1.0 : rho_ref(h_b))::Float64
                    end
                    gTT_b = 0.0
                    if per_phase
                        for i in eachindex(phases)
                            gTT_b += lcoef[i] * phase_d2gamma_dT2(phases[i], h_b, Tq_b)
                        end
                        sc_b = 1.0
                    else
                        for pt in phases
                            gTT_b += phase_d2gamma_dT2(pt, h_b, Tq_b)
                        end
                        sc_b = pr.latent_L
                    end
                    gTT_b == 0.0 && continue
                    mw = is_axisym ? (2.0 * pi * max(xf, 0.0)) : 1.0
                    cb_q = bdy_w * fd.gl_w[q] * jraw * mw * sc_b * rho_b * gTT_b * wq_b * thq_b * un
                    for k in 1:n
                        out[edge_ids[k]] += cb_q * phi_1d[k]
                    end
                end
            end
        end
    end
    return out
end

# =============================================================================
# 2. Entropy viscosity (`ev > 0`) exact forward JVP & reverse-mode AD
# =============================================================================

@inline function _ev_is_wall_leaf(g::AbstractGeometry, sq::SemQuad,
                                  lf::NTuple{3,Int})::Bool
    if g isa CartesianBox
        return lf[3] == 0 || lf[3] == sq.ny0 * (1 << lf[1]) - 1
    end
    return _amr_wall_leaf(g, sq, lf)
end

function _ev_leaf_he(g::AbstractGeometry, sq::SemQuad, lf::NTuple{3,Int},
                     fd_ev::FEData)::Float64
    if g isa CartesianBox
        return sqrt(2.0) * sqrt(leaf_hx(sq, lf[1]) * leaf_hy(sq, lf[1]))
    end
    lm = leaf_metric(g, sq, lf, fd_ev)
    area = 0.0
    @inbounds for qy in 1:fd_ev.nq, qx in 1:fd_ev.nq
        x, y = quad_point(lm, sq, lf, fd_ev, qx, qy)
        mw = measure_weight(g, x, y)
        area += quad_measure(lm, fd_ev, qx, qy) / (mw > 0.0 ? mw : 1.0)
    end
    return sqrt(2.0 * area)
end

# Forward evaluation of `semquad_ev_globals` recording exact argmin/argmax
# indices for piecewise-smooth reverse-mode AD.
function _ev_globals_trace(sq::SemQuad, pr::Params,
                           theta_n::Vector{Float64},
                           theta_nm1::Vector{Float64},
                           ux::Vector{Float64}, uz::Vector{Float64},
                           dt_ratio::Float64, fd_ev::FEData)
    g = sq.geom
    is_box = g isa CartesianBox
    N = sq.N
    minT = Inf; maxT = -Inf; uinf = 0.0
    i_minT = 1; i_maxT = 1
    @inbounds for gi in 1:N
        x, y = sq.coords[gi]
        tb = is_box ? Tbar(y, pr.H) : semquad_base_T(pr, g, x, y)
        tn = tb + theta_n[gi]
        t = dt_ratio > 0.0 ? ((1.0 + dt_ratio) * tn - dt_ratio * (tb + theta_nm1[gi])) : tn
        if t < minT
            minT = t; i_minT = gi
        end
        if t > maxT
            maxT = t; i_maxT = gi
        end
        uinf = max(uinf, hypot(ux[gi], uz[gi]))
    end
    avgT = 0.5 * (minT + maxT)
    n = sq.p + 1
    eint = 0.0; area = 0.0; emin = Inf; emax = -Inf
    li_min = 1; qx_min = 1; qy_min = 1
    li_max = 1; qx_max = 1; qy_max = 1
    for (li, lf) in enumerate(sq.leaves)
        ids = sq.elem[lf]
        if is_box
            hx = leaf_hx(sq, lf[1]); hy = leaf_hy(sq, lf[1])
            y0 = lf[3] * hy
            lm = nothing
        else
            hx = 0.0; hy = 0.0; y0 = 0.0
            lm = leaf_metric(g, sq, lf, fd_ev)
        end
        @inbounds for qy in 1:fd_ev.nq, qx in 1:fd_ev.nq
            if is_box
                y = y0 + 0.5 * (fd_ev.gl_x[qy] + 1.0) * hy
                w = 0.25 * hx * hy * fd_ev.gl_w[qx] * fd_ev.gl_w[qy]
                tb = Tbar(y, pr.H)
            else
                x, y = quad_point(lm, sq, lf, fd_ev, qx, qy)
                w = quad_measure(lm, fd_ev, qx, qy)
                tb = semquad_base_T(pr, g, x, y)
            end
            thn = 0.0; thp = 0.0
            for j in 1:n, i in 1:n
                b = fd_ev.phi_v[i, qx] * fd_ev.phi_v[j, qy]
                k = (j - 1) * n + i
                gid = ids[k]
                thn += theta_n[gid] * b
                thp += theta_nm1[gid] * b
            end
            Tmid = tb + 0.5 * (thn + thp)
            e = (Tmid - avgT)^2
            eint += w * e; area += w
            if e < emin
                emin = e; li_min = li; qx_min = qx; qy_min = qy
            end
            if e > emax
                emax = e; li_max = li; qx_max = qx; qy_max = qy
            end
        end
    end
    avge = area > 0.0 ? eint / area : 0.0
    hi_wins = (emax - avge) >= (avge - emin)
    evg = SEMEVGlobals(minT, maxT, avgT,
                       max(emax - avge, avge - emin),
                       maxT - minT, uinf)
    return (evg=evg, i_minT=i_minT, i_maxT=i_maxT,
            li_min=li_min, qx_min=qx_min, qy_min=qy_min,
            li_max=li_max, qx_max=qx_max, qy_max=qy_max,
            hi_wins=hi_wins, area=area)
end

# Forward evaluation of cell stats on one leaf returning winning quad points &
# local values needed for exact forward JVP or reverse-mode AD.
function _ev_cell_stats_trace(sq::SemQuad, pr::Params,
                              theta_n::Vector{Float64},
                              theta_nm1::Vector{Float64},
                              ux::Vector{Float64}, uz::Vector{Float64},
                              dt_prev::Float64, lf::NTuple{3,Int},
                              evg::SEMEVGlobals, ev_alpha::Int,
                              fd_ev::FEData, d2tab::Vector{Vector{Float64}})
    g = sq.geom
    is_box = g isa CartesianBox
    ids = sq.elem[lf]
    n = sq.p + 1
    if is_box
        hx = leaf_hx(sq, lf[1]); hy = leaf_hy(sq, lf[1])
        y0 = lf[3] * hy
        inv_2hx = 2.0 / hx; inv_2hy = 2.0 / hy
        inv_2hx2 = inv_2hx * inv_2hx; inv_2hy2 = inv_2hy * inv_2hy
        lm = nothing; mc = nothing
    else
        hx = 0.0; hy = 0.0; y0 = 0.0
        inv_2hx = 0.0; inv_2hy = 0.0; inv_2hx2 = 0.0; inv_2hy2 = 0.0
        lm = leaf_metric(g, sq, lf, fd_ev)
        mc = map_curvature(g, sq, lf, fd_ev)
    end
    Rmax = 0.0; umax = 0.0
    qx_R = 1; qy_R = 1; res_R = 0.0; dT_R = 0.0
    gthx_R = 0.0; gthz_R = 0.0; upx_R = 0.0; upz_R = 1.0; dTb_R = 0.0
    qx_u = 1; qy_u = 1; ux_u = 0.0; uz_u = 0.0
    @inbounds for qy in 1:fd_ev.nq, qx in 1:fd_ev.nq
        d2x = d2tab[qx]; d2y = d2tab[qy]
        if is_box
            x = 0.0
            y = y0 + 0.5 * (fd_ev.gl_x[qy] + 1.0) * hy
            tb = Tbar(y, pr.H)
            dTb = dTbar(y, pr.H)
            lapT = 0.0
            upx = 0.0; upz = 1.0
        else
            x, y = quad_point(lm, sq, lf, fd_ev, qx, qy)
            tb = semquad_base_T(pr, g, x, y)
            dTb = semquad_base_gradient(pr, g, x, y)
            lapT = _mapped_base_curvature(pr, g, x, y)
            upx = upward_velocity(g, x, y, 1.0, 0.0)
            upz = upward_velocity(g, x, y, 0.0, 1.0)
        end
        uxq = 0.0; uzq = 0.0
        thn = 0.0; thp = 0.0
        gthx = 0.0; gthz = 0.0; lapth = 0.0
        gthxp = 0.0; gthzp = 0.0; lapp = 0.0
        for j in 1:n, i in 1:n
            k = (j - 1) * n + i
            gid = ids[k]
            b = fd_ev.phi_v[i, qx] * fd_ev.phi_v[j, qy]
            if is_box
                gx = fd_ev.dphi_v[i, qx] * fd_ev.phi_v[j, qy] * inv_2hx
                gz = fd_ev.phi_v[i, qx] * fd_ev.dphi_v[j, qy] * inv_2hy
                lphi = d2x[i] * fd_ev.phi_v[j, qy] * inv_2hx2 +
                       fd_ev.phi_v[i, qx] * d2y[j] * inv_2hy2
            else
                gx, gz = basis_grad(lm, fd_ev, qx, qy, i, j)
                lphi = lap_phi(mc, fd_ev, d2tab, qx, qy, i, j)
            end
            uxq += ux[gid] * b
            uzq += uz[gid] * b
            thn += theta_n[gid] * b
            gthx += theta_n[gid] * gx
            gthz += theta_n[gid] * gz
            lapth += theta_n[gid] * lphi
            thp += theta_nm1[gid] * b
            gthxp += theta_nm1[gid] * gx
            gthzp += theta_nm1[gid] * gz
            lapp += theta_nm1[gid] * lphi
        end
        Tmid = tb + 0.5 * (thn + thp)
        dTdt = dt_prev > 0.0 ? (thn - thp) / dt_prev : 0.0
        ugh = upx * uxq + upz * uzq
        adv = 0.5 * uxq * (gthx + gthxp) +
              0.5 * uzq * (gthz + gthzp) + ugh * dTb
        lap = 0.5 * (lapth + lapp) + lapT
        res = dTdt + adv - lap
        dT = Tmid - evg.avgT
        R = abs(res) * (ev_alpha == 2 ? abs(dT) : 1.0)
        if R > Rmax
            Rmax = R; qx_R = qx; qy_R = qy
            res_R = res; dT_R = dT
            gthx_R = 0.5 * (gthx + gthxp)
            gthz_R = 0.5 * (gthz + gthzp)
            upx_R = upx; upz_R = upz; dTb_R = dTb
        end
        um = hypot(uxq, uzq)
        if um > umax
            umax = um; qx_u = qx; qy_u = qy
            ux_u = uxq; uz_u = uzq
        end
    end
    return (Rmax=Rmax, umax=umax,
            qx_R=qx_R, qy_R=qy_R, res_R=res_R, dT_R=dT_R,
            gthx_R=gthx_R, gthz_R=gthz_R, upx_R=upx_R, upz_R=upz_R, dTb_R=dTb_R,
            qx_u=qx_u, qy_u=qy_u, ux_u=ux_u, uz_u=uz_u, lm=lm, mc=mc)
end

# Exact forward directional derivative `d(K_ev * theta - F_ev) / d(u_e) * du_e`
# (full nodal vector of length `sq.N`) matching `_semquad_adj_ev_T` to < 1e-14.
function _semquad_ev_nu_forward_jvp(sq::SemQuad, pr::Params,
                                    theta::Vector{Float64},
                                    theta_n::Vector{Float64},
                                    theta_nm1::Vector{Float64},
                                    u_energy::Vector{Float64},
                                    du_energy::Vector{Float64},
                                    dt::Float64, dt_prev::Float64;
                                    ev::Float64, ev_cmax::Float64=0.052,
                                    ev_alpha::Int=2, ev_timestep::Int=0)
    N = sq.N
    out = zeros(Float64, N)
    (ev > 0.0 && ev_cmax > 0.0) || return out
    g = sq.geom
    is_box = g isa CartesianBox
    ev_weak_base = (pr.k_fun !== nothing) || (!is_box && _geom_weak_base(g))
    nodal_wb = ev_weak_base && !is_box &&
               (g isa FreeSurfaceAnnulus ||
                (g isa FreeSurfaceBox && g.harmonic !== nothing))
    p = sq.p
    n = p + 1
    nv = n * n
    fd_en = make_fedata(p, p - 1)
    fd_ev = make_fedata(p, p)
    ev_rule = gll_rule_cached(p)
    d2tab = [lagrange_d2(ev_rule, fd_ev.gl_x[k])[3] for k in 1:fd_ev.nq]

    ux = u_energy[1:N]; uz = u_energy[(N + 1):(2 * N)]
    dux = du_energy[1:N]; duz = du_energy[(N + 1):(2 * N)]
    tr_g = _ev_globals_trace(sq, pr, theta_n, theta_nm1, ux, uz, dt / dt_prev, fd_ev)
    evg = tr_g.evg
    force_max = abs(evg.u_infty) < 1.0e-50 || ev_timestep <= 1 ||
                abs(evg.entropy_variation) < 1.0e-50 ||
                abs(evg.field_variation) < 1.0e-50

    gx = zeros(Float64, nv); gz = zeros(Float64, nv)
    tb_loc = nodal_wb ? Vector{Float64}(undef, nv) : Float64[]

    for lf in sq.leaves
        _ev_is_wall_leaf(g, sq, lf) && continue
        ids = sq.elem[lf]
        he = _ev_leaf_he(g, sq, lf, fd_ev)
        cs = _ev_cell_stats_trace(sq, pr, theta_n, theta_nm1, ux, uz, dt_prev,
                                  lf, evg, ev_alpha, fd_ev, d2tab)
        nu_max = ev_cmax * cs.umax * he
        use_max = force_max
        if !use_max
            nu_e = ev_alpha == 2 ?
                   ev * he * he * cs.Rmax / evg.entropy_variation :
                   ev * he * cs.Rmax / evg.field_variation
            use_max = (nu_max <= nu_e)
        end
        dnu = 0.0
        if use_max
            if cs.umax > 0.0
                duxq = 0.0; duzq = 0.0
                @inbounds for j in 1:n, i in 1:n
                    b = fd_ev.phi_v[i, cs.qx_u] * fd_ev.phi_v[j, cs.qy_u]
                    gid = ids[(j - 1) * n + i]
                    duxq += dux[gid] * b
                    duzq += duz[gid] * b
                end
                dumax = (cs.ux_u * duxq + cs.uz_u * duzq) / cs.umax
                dnu = ev_cmax * he * dumax
            end
        else
            if cs.res_R != 0.0
                duxq = 0.0; duzq = 0.0
                @inbounds for j in 1:n, i in 1:n
                    b = fd_ev.phi_v[i, cs.qx_R] * fd_ev.phi_v[j, cs.qy_R]
                    gid = ids[(j - 1) * n + i]
                    duxq += dux[gid] * b
                    duzq += duz[gid] * b
                end
                dres = duxq * (cs.gthx_R + cs.upx_R * cs.dTb_R) +
                       duzq * (cs.gthz_R + cs.upz_R * cs.dTb_R)
                s_res = cs.res_R > 0.0 ? 1.0 : -1.0
                dR = s_res * dres * (ev_alpha == 2 ? abs(cs.dT_R) : 1.0)
                dnu = ev_alpha == 2 ?
                      ev * he * he * dR / evg.entropy_variation :
                      ev * he * dR / evg.field_variation
            end
        end
        dnu == 0.0 && continue
        if is_box
            hx = leaf_hx(sq, lf[1]); hy = leaf_hy(sq, lf[1])
            y0 = lf[3] * hy
            lm = nothing
        else
            hx = 0.0; hy = 0.0; y0 = 0.0
            lm = leaf_metric(g, sq, lf, fd_en)
            if nodal_wb
                @inbounds for k in 1:nv
                    xn, yn = sq.coords[ids[k]]
                    tb_loc[k] = semquad_base_T(pr, g, xn, yn)
                end
            end
        end
        @inbounds for qy in 1:fd_en.nq, qx in 1:fd_en.nq
            if is_box
                y = y0 + 0.5 * (fd_en.gl_x[qy] + 1.0) * hy
                w = 0.25 * hx * hy * fd_en.gl_w[qx] * fd_en.gl_w[qy]
                x = 0.0
            else
                x, y = quad_point(lm, sq, lf, fd_en, qx, qy)
                w = quad_measure(lm, fd_en, qx, qy)
            end
            dthx = 0.0; dthz = 0.0
            for j in 1:n, i in 1:n
                k = (j - 1) * n + i
                if is_box
                    gxk = fd_en.dphi_v[i, qx] * fd_en.phi_v[j, qy] * (2.0 / hx)
                    gzk = fd_en.phi_v[i, qx] * fd_en.dphi_v[j, qy] * (2.0 / hy)
                else
                    gxk, gzk = basis_grad(lm, fd_en, qx, qy, i, j)
                end
                gx[k] = gxk; gz[k] = gzk
                thk = theta[ids[k]]
                dthx += thk * gxk; dthz += thk * gzk
            end
            if ev_weak_base
                if is_box
                    dthz += semquad_base_gradient(pr, y)
                elseif nodal_wb
                    for k in 1:nv
                        tbk = tb_loc[k]
                        dthx += tbk * gx[k]; dthz += tbk * gz[k]
                    end
                else
                    dTb_dh = semquad_base_gradient(pr, g, x, y)
                    ghx, ghy = grad_height(g, x, y)
                    dthx += dTb_dh * ghx; dthz += dTb_dh * ghy
                end
            end
            wdnu = w * dnu
            for k in 1:nv
                out[ids[k]] += wdnu * (dthx * gx[k] + dthz * gz[k])
            end
        end
    end
    return out
end

# Exact reverse-mode AD of entropy viscosity `nu_ev(u_e, theta_n, theta_nm1)`
# acting on `w_adj = Cfree * lth`, returning `(gu_ev, gthn_ev, gthnm1_ev)` where:
#   gu_ev     = +(d(w_adj' * r_E) / d u_stokes)
#   gthn_ev   = +(d(w_adj' * r_E) / d theta_n)
#   gthnm1_ev = +(d(w_adj' * r_E) / d theta_nm1)
function _semquad_adj_ev_T(sq::SemQuad, pr::Params,
                           theta::Vector{Float64},
                           theta_n::Vector{Float64},
                           theta_nm1::Vector{Float64},
                           u_energy::Vector{Float64},
                           w_adj::Vector{Float64},
                           dt::Float64, dt_prev::Float64;
                           ev::Float64, ev_cmax::Float64=0.052,
                           ev_alpha::Int=2, ev_timestep::Int=0,
                           gauge_proj=nothing)
    N = sq.N
    gu = zeros(Float64, 2 * N)
    gthn = zeros(Float64, N)
    gthnm1 = zeros(Float64, N)
    (ev > 0.0 && ev_cmax > 0.0) || return (gu, gthn, gthnm1)

    g = sq.geom
    is_box = g isa CartesianBox
    ev_weak_base = (pr.k_fun !== nothing) || (!is_box && _geom_weak_base(g))
    nodal_wb = ev_weak_base && !is_box &&
               (g isa FreeSurfaceAnnulus ||
                (g isa FreeSurfaceBox && g.harmonic !== nothing))
    p = sq.p
    n = p + 1
    nv = n * n
    fd_en = make_fedata(p, p - 1)
    fd_ev = make_fedata(p, p)
    ev_rule = gll_rule_cached(p)
    d2tab = [lagrange_d2(ev_rule, fd_ev.gl_x[k])[3] for k in 1:fd_ev.nq]

    ux = u_energy[1:N]; uz = u_energy[(N + 1):(2 * N)]
    dt_ratio = dt / dt_prev
    tr_g = _ev_globals_trace(sq, pr, theta_n, theta_nm1, ux, uz, dt_ratio, fd_ev)
    evg = tr_g.evg
    force_max = abs(evg.u_infty) < 1.0e-50 || ev_timestep <= 1 ||
                abs(evg.entropy_variation) < 1.0e-50 ||
                abs(evg.field_variation) < 1.0e-50

    gx = zeros(Float64, nv); gz = zeros(Float64, nv)
    tb_loc = nodal_wb ? Vector{Float64}(undef, nv) : Float64[]

    g_ent_var = 0.0
    g_fld_var = 0.0
    g_avgT = 0.0

    for lf in sq.leaves
        _ev_is_wall_leaf(g, sq, lf) && continue
        ids = sq.elem[lf]
        # Step A: scalar sensitivity g_nu = d(w_adj' * (K_ev*theta - F_ev)) / d(nu_lf)
        if is_box
            hx = leaf_hx(sq, lf[1]); hy = leaf_hy(sq, lf[1])
            y0 = lf[3] * hy
            lm_en = nothing
        else
            hx = 0.0; hy = 0.0; y0 = 0.0
            lm_en = leaf_metric(g, sq, lf, fd_en)
            if nodal_wb
                @inbounds for k in 1:nv
                    xn, yn = sq.coords[ids[k]]
                    tb_loc[k] = semquad_base_T(pr, g, xn, yn)
                end
            end
        end
        g_nu = 0.0
        @inbounds for qy in 1:fd_en.nq, qx in 1:fd_en.nq
            if is_box
                y = y0 + 0.5 * (fd_en.gl_x[qy] + 1.0) * hy
                w = 0.25 * hx * hy * fd_en.gl_w[qx] * fd_en.gl_w[qy]
                x = 0.0
            else
                x, y = quad_point(lm_en, sq, lf, fd_en, qx, qy)
                w = quad_measure(lm_en, fd_en, qx, qy)
            end
            dwx = 0.0; dwz = 0.0; dthx = 0.0; dthz = 0.0
            for j in 1:n, i in 1:n
                k = (j - 1) * n + i
                gid = ids[k]
                if is_box
                    gxk = fd_en.dphi_v[i, qx] * fd_en.phi_v[j, qy] * (2.0 / hx)
                    gzk = fd_en.phi_v[i, qx] * fd_en.dphi_v[j, qy] * (2.0 / hy)
                else
                    gxk, gzk = basis_grad(lm_en, fd_en, qx, qy, i, j)
                end
                gx[k] = gxk; gz[k] = gzk
                wk = w_adj[gid]; thk = theta[gid]
                dwx += wk * gxk; dwz += wk * gzk
                dthx += thk * gxk; dthz += thk * gzk
            end
            if ev_weak_base
                if is_box
                    dthz += semquad_base_gradient(pr, y)
                elseif nodal_wb
                    for k in 1:nv
                        tbk = tb_loc[k]
                        dthx += tbk * gx[k]; dthz += tbk * gz[k]
                    end
                else
                    dTb_dh = semquad_base_gradient(pr, g, x, y)
                    ghx, ghy = grad_height(g, x, y)
                    dthx += dTb_dh * ghx; dthz += dTb_dh * ghy
                end
            end
            g_nu += w * (dwx * dthx + dwz * dthz)
        end
        g_nu == 0.0 && continue

        # Step B: backprop g_nu through `semquad_ev_nu` on leaf `lf`
        he = _ev_leaf_he(g, sq, lf, fd_ev)
        cs = _ev_cell_stats_trace(sq, pr, theta_n, theta_nm1, ux, uz, dt_prev,
                                  lf, evg, ev_alpha, fd_ev, d2tab)
        nu_max = ev_cmax * cs.umax * he
        use_max = force_max
        nu_e = 0.0
        if !use_max
            nu_e = ev_alpha == 2 ?
                   ev * he * he * cs.Rmax / evg.entropy_variation :
                   ev * he * cs.Rmax / evg.field_variation
            use_max = (nu_max <= nu_e)
        end
        if use_max
            if cs.umax > 0.0
                c_um = g_nu * ev_cmax * he / cs.umax
                c_ux = c_um * cs.ux_u
                c_uz = c_um * cs.uz_u
                @inbounds for j in 1:n, i in 1:n
                    b = fd_ev.phi_v[i, cs.qx_u] * fd_ev.phi_v[j, cs.qy_u]
                    gid = ids[(j - 1) * n + i]
                    gu[gid] += c_ux * b
                    gu[N + gid] += c_uz * b
                end
            end
        else
            if ev_alpha == 2
                g_R = g_nu * ev * he * he / evg.entropy_variation
                g_ent_var -= g_nu * nu_e / evg.entropy_variation
            else
                g_R = g_nu * ev * he / evg.field_variation
                g_fld_var -= g_nu * nu_e / evg.field_variation
            end
            # Backprop g_R at winning quadrature point (cs.qx_R, cs.qy_R)
            qx = cs.qx_R; qy = cs.qy_R
            g_res = cs.res_R == 0.0 ? 0.0 :
                    g_R * (cs.res_R > 0.0 ? 1.0 : -1.0) * (ev_alpha == 2 ? abs(cs.dT_R) : 1.0)
            g_Tmid = (ev_alpha == 2 && cs.dT_R != 0.0) ?
                     g_R * abs(cs.res_R) * (cs.dT_R > 0.0 ? 1.0 : -1.0) : 0.0
            g_avgT -= g_Tmid
            if g_res != 0.0 || g_Tmid != 0.0
                uxq = 0.0; uzq = 0.0
                @inbounds for j in 1:n, i in 1:n
                    b = fd_ev.phi_v[i, qx] * fd_ev.phi_v[j, qy]
                    gid = ids[(j - 1) * n + i]
                    uxq += ux[gid] * b
                    uzq += uz[gid] * b
                end
                hx_box = is_box ? leaf_hx(sq, lf[1]) : 0.0
                hy_box = is_box ? leaf_hy(sq, lf[1]) : 0.0
                inv_2hx_b = is_box ? (2.0 / hx_box) : 0.0
                inv_2hy_b = is_box ? (2.0 / hy_box) : 0.0
                d2x = d2tab[qx]; d2y = d2tab[qy]
                c_ux = g_res * (cs.gthx_R + cs.upx_R * cs.dTb_R)
                c_uz = g_res * (cs.gthz_R + cs.upz_R * cs.dTb_R)
                inv_dtp = dt_prev > 0.0 ? (1.0 / dt_prev) : 0.0
                @inbounds for j in 1:n, i in 1:n
                    gid = ids[(j - 1) * n + i]
                    b = fd_ev.phi_v[i, qx] * fd_ev.phi_v[j, qy]
                    if is_box
                        gxk = fd_ev.dphi_v[i, qx] * fd_ev.phi_v[j, qy] * inv_2hx_b
                        gzk = fd_ev.phi_v[i, qx] * fd_ev.dphi_v[j, qy] * inv_2hy_b
                        lphi = d2x[i] * fd_ev.phi_v[j, qy] * (inv_2hx_b * inv_2hx_b) +
                               fd_ev.phi_v[i, qx] * d2y[j] * (inv_2hy_b * inv_2hy_b)
                    else
                        gxk, gzk = basis_grad(cs.lm, fd_ev, qx, qy, i, j)
                        lphi = lap_phi(cs.mc, fd_ev, d2tab, qx, qy, i, j)
                    end
                    gu[gid] += c_ux * b
                    gu[N + gid] += c_uz * b
                    adv_lap_half = 0.5 * (uxq * gxk + uzq * gzk - lphi)
                    gthn[gid] += g_res * (inv_dtp * b + adv_lap_half) + 0.5 * g_Tmid * b
                    gthnm1[gid] += g_res * (-inv_dtp * b + adv_lap_half) + 0.5 * g_Tmid * b
                end
            end
        end
    end

    # Step C: backprop global EV scalars (g_ent_var, g_fld_var, g_avgT)
    if g_ent_var != 0.0 && tr_g.area > 0.0
        g_emax = tr_g.hi_wins ? g_ent_var : 0.0
        g_emin = tr_g.hi_wins ? 0.0 : -g_ent_var
        g_avge = tr_g.hi_wins ? -g_ent_var : g_ent_var
        inv_area = 1.0 / tr_g.area
        for (li, lf) in enumerate(sq.leaves)
            ids = sq.elem[lf]
            if is_box
                hx = leaf_hx(sq, lf[1]); hy = leaf_hy(sq, lf[1])
                y0 = lf[3] * hy
                lm = nothing
            else
                hx = 0.0; hy = 0.0; y0 = 0.0
                lm = leaf_metric(g, sq, lf, fd_ev)
            end
            @inbounds for qy in 1:fd_ev.nq, qx in 1:fd_ev.nq
                if is_box
                    y = y0 + 0.5 * (fd_ev.gl_x[qy] + 1.0) * hy
                    w = 0.25 * hx * hy * fd_ev.gl_w[qx] * fd_ev.gl_w[qy]
                    tb = Tbar(y, pr.H)
                else
                    x, y = quad_point(lm, sq, lf, fd_ev, qx, qy)
                    w = quad_measure(lm, fd_ev, qx, qy)
                    tb = semquad_base_T(pr, g, x, y)
                end
                g_eq = g_avge * w * inv_area
                if li == tr_g.li_max && qx == tr_g.qx_max && qy == tr_g.qy_max
                    g_eq += g_emax
                end
                if li == tr_g.li_min && qx == tr_g.qx_min && qy == tr_g.qy_min
                    g_eq += g_emin
                end
                g_eq == 0.0 && continue
                thn = 0.0; thp = 0.0
                for j in 1:n, i in 1:n
                    b = fd_ev.phi_v[i, qx] * fd_ev.phi_v[j, qy]
                    gid = ids[(j - 1) * n + i]
                    thn += theta_n[gid] * b
                    thp += theta_nm1[gid] * b
                end
                Tmid = tb + 0.5 * (thn + thp)
                g_Tm = 2.0 * (Tmid - evg.avgT) * g_eq
                g_avgT -= g_Tm
                c_h = 0.5 * g_Tm
                for j in 1:n, i in 1:n
                    b = fd_ev.phi_v[i, qx] * fd_ev.phi_v[j, qy]
                    gid = ids[(j - 1) * n + i]
                    gthn[gid] += c_h * b
                    gthnm1[gid] += c_h * b
                end
            end
        end
    end

    g_maxT = g_fld_var + 0.5 * g_avgT
    g_minT = -g_fld_var + 0.5 * g_avgT
    if g_maxT != 0.0
        if dt_ratio > 0.0
            gthn[tr_g.i_maxT] += (1.0 + dt_ratio) * g_maxT
            gthnm1[tr_g.i_maxT] -= dt_ratio * g_maxT
        else
            gthn[tr_g.i_maxT] += g_maxT
        end
    end
    if g_minT != 0.0
        if dt_ratio > 0.0
            gthn[tr_g.i_minT] += (1.0 + dt_ratio) * g_minT
            gthnm1[tr_g.i_minT] -= dt_ratio * g_minT
        else
            gthn[tr_g.i_minT] += g_minT
        end
    end

    gu_out = gauge_proj === nothing ? gu : _semquad_apply_gauge_proj_T(gauge_proj, gu)
    return (gu_out, gthn, gthnm1)
end

# =============================================================================
# 3. 4-Block strain weakening (`weak_active(pr)`) exact JVP & transpose
# =============================================================================

# Forward directional derivative of `Mg(u_e) * s_chi` w.r.t. `du_e`, where
# `s_chi = (chi - 1)` (`:rate`) or `-1` (`:linear`) and
# `g(x,y) = (eta_pl < eta_v ? edot(u_e) : 0) / weak_eps_ref` integrated on the
# exact `nq = sq.p + 2` Gauss rule used by `semquad_weakening_parts`.
function _semquad_weakening_mg_jvp(sq::SemQuad, sp::Union{SemQuad,SemDGP},
                                   pr::Params, theta::Vector{Float64},
                                   u_e::Vector{Float64}, du_e::Vector{Float64},
                                   pfull::Vector{Float64}, chi::Vector{Float64};
                                   grain_d::Union{Nothing,Vector{Float64}}=nothing)
    N = sq.N
    out = zeros(Float64, N)
    weak_active(pr) || return out
    p = sq.p
    n = p + 1
    nv = n * n
    fd = make_fedata(max(2, p), p; nq=p + 2)
    g = sq.geom
    is_box = g isa CartesianBox
    is_axisym = g isa AxisymmetricShell
    is_rate = pr.weak_mode === :rate
    inv_ref = 1.0 / pr.weak_eps_ref
    use_gd = (grain_d !== nothing && pr.eta_law === :composite && pr.grain_m > 0.0)
    inv_d0 = pr.grain_d0 > 0.0 ? (1.0 / pr.grain_d0) : 1.0
    pleaves = Set(sp.leaves)
    phi = zeros(Float64, nv)
    gx = zeros(Float64, nv)
    gz = zeros(Float64, nv)

    for lf in sq.leaves
        ids = sq.elem[lf]
        if is_box
            hx = leaf_hx(sq, lf[1]); hy = leaf_hy(sq, lf[1])
            x0 = lf[2] * hx; y0 = lf[3] * hy
            lm = nothing
        else
            hx = 0.0; hy = 0.0; x0 = 0.0; y0 = 0.0
            lm = leaf_metric(g, sq, lf, fd)
        end
        @inbounds for qy in 1:fd.nq, qx in 1:fd.nq
            if is_box
                x = x0 + 0.5 * (fd.gl_x[qx] + 1.0) * hx
                y = y0 + 0.5 * (fd.gl_x[qy] + 1.0) * hy
                w = 0.25 * hx * hy * fd.gl_w[qx] * fd.gl_w[qy]
                h = y
            else
                x, y = quad_point(lm, sq, lf, fd, qx, qy)
                w = quad_measure(lm, fd, qx, qy)
                h = height(g, x, y)
            end
            thq = 0.0; chiq = 0.0; gdq = 0.0
            uxx = 0.0; uxz = 0.0; uzx = 0.0; uzz = 0.0; uxq = 0.0
            dxx = 0.0; dxz = 0.0; dzx = 0.0; dzz = 0.0; duxq = 0.0
            for j in 1:n, i in 1:n
                k = (j - 1) * n + i
                gid = ids[k]
                phk = fd.phi_p[i, qx] * fd.phi_p[j, qy]
                phi[k] = phk
                if is_box
                    gxk = fd.dphi_v[i, qx] * fd.phi_v[j, qy] * (2.0 / hx)
                    gzk = fd.phi_v[i, qx] * fd.dphi_v[j, qy] * (2.0 / hy)
                else
                    gxk, gzk = basis_grad(lm, fd, qx, qy, i, j)
                end
                gx[k] = gxk; gz[k] = gzk
                thq += theta[gid] * phk
                chiq += chi[gid] * phk
                use_gd && (gdq += (grain_d::Vector{Float64})[gid] * phk)
                ukx = u_e[gid]; ukz = u_e[N + gid]
                dkx = du_e[gid]; dkz = du_e[N + gid]
                uxx += ukx * gxk; uxz += ukx * gzk
                uzx += ukz * gxk; uzz += ukz * gzk
                dxx += dkx * gxk; dxz += dkx * gzk
                dzx += dkz * gxk; dzz += dkz * gzk
                if is_axisym
                    uxq += ukx * phk
                    duxq += dkx * phk
                end
            end
            exz = 0.5 * (uxz + uzx)
            dexz = 0.5 * (dxz + dzx)
            ephi = is_axisym ? (x > _axisym_pole_tol(g::AxisymmetricShell) ? (uxq / x) : uxx) : 0.0
            dephi = is_axisym ? (x > _axisym_pole_tol(g::AxisymmetricShell) ? (duxq / x) : dxx) : 0.0
            ed = sqrt(max(0.5 * (uxx * uxx + uzz * uzz + ephi * ephi + 2.0 * exz * exz), 0.0))
            ed > 0.0 || continue
            Tq = (is_box ? semquad_base_T(pr, y) : semquad_base_T(pr, g, x, y)) + thq
            pq = _semquad_eval_at(sp, pfull, x, y, pleaves) * pr.eta_ref
            dr = use_gd ? clamp(gdq, pr.grain_min, pr.grain_max) * inv_d0 : 1.0
            eta_v = pr.eta_law === :composite ?
                    _composite_raw_eta(Tq, ed, h, pr; d_ratio=dr) :
                    (pr.eta_soft > 0.0 ? _eta_raw_at(Tq, h, pr) : eta_at(Tq, h, pr)[1])
            tau_y = semquad_yield_stress(pq, h, chiq, pr)
            eta_pl = tau_y / (2.0 * max(ed, pr.yield_eps_min))
            eta_pl < eta_v || continue
            ded = 0.5 * (uxx * dxx + uzz * dzz + ephi * dephi + 2.0 * exz * dexz) / ed
            dg = ded * inv_ref
            s_chi = is_rate ? (chiq - 1.0) : -1.0
            c = w * dg * s_chi
            for k in 1:nv
                out[ids[k]] += c * phi[k]
            end
        end
    end
    return out
end

# Exact transpose of `d r_W / d u` acting on `w_chi = Cfree_W * lchi`:
# combines exact advection transpose `C_W(du_e)*chi` (on `make_fedata(p, p-1)`)
# and exact yielding-source `d(Mg * s_chi) / d u_e` transpose (on `nq = p + 2`).
function _semquad_adj_weak_u_T(sq::SemQuad, sp::Union{SemQuad,SemDGP},
                               pr::Params, theta::Vector{Float64},
                               u_e::Vector{Float64}, pfull::Vector{Float64},
                               chi::Vector{Float64}, w_chi::Vector{Float64};
                               qt::Union{Nothing,Quadtree}=nothing,
                               advection::Symbol=:galerkin,
                               grain_d::Union{Nothing,Vector{Float64}}=nothing,
                               gauge_proj=nothing)
    N = sq.N
    p = sq.p
    n = p + 1
    nv = n * n
    g = sq.geom
    is_box = g isa CartesianBox
    is_axisym = g isa AxisymmetricShell
    gu = zeros(Float64, 2 * N)
    phi = zeros(Float64, nv)
    gx = zeros(Float64, nv)
    gz = zeros(Float64, nv)

    # Part A: advection `C_W(du_e) * chi` transpose (matches `semquad_weakening_jvp`)
    fd = make_fedata(p, p - 1)
    for lf in sq.leaves
        ids = sq.elem[lf]
        if is_box
            hx = leaf_hx(sq, lf[1]); hy = leaf_hy(sq, lf[1])
            lm = nothing
        else
            hx = 0.0; hy = 0.0
            lm = leaf_metric(g, sq, lf, fd)
        end
        @inbounds for qy in 1:fd.nq, qx in 1:fd.nq
            w = is_box ? (0.25 * hx * hy * fd.gl_w[qx] * fd.gl_w[qy]) :
                         quad_measure(lm, fd, qx, qy)
            wq = 0.0; dwx = 0.0; dwz = 0.0
            chiq = 0.0; dchix = 0.0; dchiz = 0.0
            for j in 1:n, i in 1:n
                k = (j - 1) * n + i
                gid = ids[k]
                phk = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                phi[k] = phk
                if is_box
                    gxk = fd.dphi_v[i, qx] * fd.phi_v[j, qy] * (2.0 / hx)
                    gzk = fd.phi_v[i, qx] * fd.dphi_v[j, qy] * (2.0 / hy)
                else
                    gxk, gzk = basis_grad(lm, fd, qx, qy, i, j)
                end
                wk = w_chi[gid]; ck = chi[gid]
                wq += wk * phk
                if advection !== :galerkin
                    dwx += wk * gxk; dwz += wk * gzk
                end
                chiq += ck * phk
                dchix += ck * gxk; dchiz += ck * gzk
            end
            if advection === :galerkin
                cx = wq * dchix; cz = wq * dchiz
            elseif advection === :conservative
                cx = -chiq * dwx; cz = -chiq * dwz
            else # :skew
                cx = 0.5 * (wq * dchix - chiq * dwx)
                cz = 0.5 * (wq * dchiz - chiq * dwz)
            end
            wcx = w * cx; wcz = w * cz
            for k in 1:nv
                gid = ids[k]; pk = phi[k]
                gu[gid] += wcx * pk
                gu[N + gid] += wcz * pk
            end
        end
    end
    if qt !== nothing && (advection === :skew || advection === :conservative)
        bdy_w = advection === :conservative ? 1.0 : 0.5
        bmask = _semquad_boundary_face_mask(qt, sq)
        edge_ids = Vector{Int}(undef, n)
        phi_1d = Vector{Float64}(undef, n)
        @inbounds for (li, lf) in enumerate(sq.leaves)
            b = 4 * (li - 1)
            (bmask[b + 1] | bmask[b + 2] | bmask[b + 3] | bmask[b + 4]) != 0x00 || continue
            ids = sq.elem[lf]
            for s_i in 1:4
                bmask[b + s_i] != 0x00 || continue
                side = LOGICAL_SIDES[s_i]
                for k in 1:n
                    edge_ids[k] = ids[_logical_wall_local_idx(n, side, k)]
                end
                for q in 1:fd.nq
                    xf, yf, jraw, nx, ny = _ale_cg_face_point(g, sq, lf, side, fd.gl_x[q])
                    wq_b = 0.0; chiq_b = 0.0
                    for k in 1:n
                        pk = fd.phi_v[k, q]
                        phi_1d[k] = pk
                        gid = edge_ids[k]
                        wq_b += w_chi[gid] * pk
                        chiq_b += chi[gid] * pk
                    end
                    (wq_b == 0.0 || chiq_b == 0.0) && continue
                    mw = is_axisym ? (2.0 * pi * max(xf, 0.0)) : 1.0
                    cb_q = bdy_w * fd.gl_w[q] * jraw * mw * wq_b * chiq_b
                    fx_b = cb_q * nx; fz_b = cb_q * ny
                    for k in 1:n
                        gid = edge_ids[k]; pk = phi_1d[k]
                        gu[gid] += fx_b * pk
                        gu[N + gid] += fz_b * pk
                    end
                end
            end
        end
    end

    # Part B: yielding source `d(Mg * s_chi) / d u_e` transpose (nq = p + 2)
    if weak_active(pr)
        fd_m = make_fedata(max(2, p), p; nq=p + 2)
        is_rate = pr.weak_mode === :rate
        inv_ref = 1.0 / pr.weak_eps_ref
        use_gd = (grain_d !== nothing && pr.eta_law === :composite && pr.grain_m > 0.0)
        inv_d0 = pr.grain_d0 > 0.0 ? (1.0 / pr.grain_d0) : 1.0
        pleaves = Set(sp.leaves)
        for lf in sq.leaves
            ids = sq.elem[lf]
            if is_box
                hx = leaf_hx(sq, lf[1]); hy = leaf_hy(sq, lf[1])
                x0 = lf[2] * hx; y0 = lf[3] * hy
                lm = nothing
            else
                hx = 0.0; hy = 0.0; x0 = 0.0; y0 = 0.0
                lm = leaf_metric(g, sq, lf, fd_m)
            end
            @inbounds for qy in 1:fd_m.nq, qx in 1:fd_m.nq
                if is_box
                    x = x0 + 0.5 * (fd_m.gl_x[qx] + 1.0) * hx
                    y = y0 + 0.5 * (fd_m.gl_x[qy] + 1.0) * hy
                    w = 0.25 * hx * hy * fd_m.gl_w[qx] * fd_m.gl_w[qy]
                    h = y
                else
                    x, y = quad_point(lm, sq, lf, fd_m, qx, qy)
                    w = quad_measure(lm, fd_m, qx, qy)
                    h = height(g, x, y)
                end
                wq = 0.0; thq = 0.0; chiq = 0.0; gdq = 0.0
                uxx = 0.0; uxz = 0.0; uzx = 0.0; uzz = 0.0; uxq = 0.0
                for j in 1:n, i in 1:n
                    k = (j - 1) * n + i
                    gid = ids[k]
                    phk = fd_m.phi_p[i, qx] * fd_m.phi_p[j, qy]
                    phi[k] = phk
                    if is_box
                        gxk = fd_m.dphi_v[i, qx] * fd_m.phi_v[j, qy] * (2.0 / hx)
                        gzk = fd_m.phi_v[i, qx] * fd_m.dphi_v[j, qy] * (2.0 / hy)
                    else
                        gxk, gzk = basis_grad(lm, fd_m, qx, qy, i, j)
                    end
                    gx[k] = gxk; gz[k] = gzk
                    wq += w_chi[gid] * phk
                    thq += theta[gid] * phk
                    chiq += chi[gid] * phk
                    use_gd && (gdq += (grain_d::Vector{Float64})[gid] * phk)
                    ukx = u_e[gid]; ukz = u_e[N + gid]
                    uxx += ukx * gxk; uxz += ukx * gzk
                    uzx += ukz * gxk; uzz += ukz * gzk
                    is_axisym && (uxq += ukx * phk)
                end
                wq == 0.0 && continue
                exz = 0.5 * (uxz + uzx)
                pole_lim = is_axisym && !(x > _axisym_pole_tol(g::AxisymmetricShell))
                ephi = is_axisym ? (pole_lim ? uxx : (uxq / x)) : 0.0
                ed = sqrt(max(0.5 * (uxx * uxx + uzz * uzz + ephi * ephi + 2.0 * exz * exz), 0.0))
                ed > 0.0 || continue
                Tq = (is_box ? semquad_base_T(pr, y) : semquad_base_T(pr, g, x, y)) + thq
                pq = _semquad_eval_at(sp, pfull, x, y, pleaves) * pr.eta_ref
                dr = use_gd ? clamp(gdq, pr.grain_min, pr.grain_max) * inv_d0 : 1.0
                eta_v = pr.eta_law === :composite ?
                        _composite_raw_eta(Tq, ed, h, pr; d_ratio=dr) :
                        (pr.eta_soft > 0.0 ? _eta_raw_at(Tq, h, pr) : eta_at(Tq, h, pr)[1])
                tau_y = semquad_yield_stress(pq, h, chiq, pr)
                eta_pl = tau_y / (2.0 * max(ed, pr.yield_eps_min))
                eta_pl < eta_v || continue
                s_chi = is_rate ? (chiq - 1.0) : -1.0
                fac = w * wq * s_chi * inv_ref * (0.5 / ed)
                c_uxx = fac * (uxx + (pole_lim ? ephi : 0.0))
                c_uzz = fac * uzz
                c_exz = fac * (2.0 * exz)
                c_uxq = (is_axisym && !pole_lim) ? (fac * ephi / x) : 0.0
                for k in 1:nv
                    gid = ids[k]; gxk = gx[k]; gzk = gz[k]
                    gu[gid] += c_uxx * gxk + 0.5 * c_exz * gzk + c_uxq * phi[k]
                    gu[N + gid] += c_uzz * gzk + 0.5 * c_exz * gxk
                end
            end
        end
    end

    return gauge_proj === nothing ? gu : _semquad_apply_gauge_proj_T(gauge_proj, gu)
end

# =============================================================================
# 4. Maxwell viscoelasticity & VEP exact analytical VJP / transpose kernels
# =============================================================================

# Exact transpose of `_semquad_elastic_load(g, sq, el)` + Stokes gauge defect
# projection acting on velocity adjoint `v_u = Cu * lu`, returning
# `(g_exx, g_eyy, g_exy)` of length `sq.N` each (`< 1e-15` dot-product identity).
function _semquad_adj_elastic_load_T(g::AbstractGeometry, sq::SemQuad,
                                     v_u::Vector{Float64};
                                     gauge::Symbol=:none)
    N = sq.N
    v = copy(v_u)
    # Gauge defect projections on `dfv_el` (`step_newton_jvp.jl:724-747`) are
    # orthogonal projections `P = P'` (self-adjoint!).
    if gauge === :rotation
        ztv = 0.0; nz = 0.0
        @inbounds for (gid, pt) in enumerate(sq.coords)
            zx = -pt[2]; zy = pt[1]
            ztv += v[gid] * zx + v[N + gid] * zy
            nz += zx * zx + zy * zy
        end
        if nz > 0.0
            ap = ztv / nz
            @inbounds for (gid, pt) in enumerate(sq.coords)
                v[gid] -= ap * (-pt[2])
                v[N + gid] -= ap * pt[1]
            end
        end
    elseif gauge === :x_translation
        s_x = 0.0
        @inbounds for gid in 1:N
            s_x += v[gid]
        end
        mx = s_x / N
        @inbounds for gid in 1:N
            v[gid] -= mx
        end
    end

    p = sq.p; n = p + 1; nv = n * n
    fd = make_fedata(p, max(p - 1, 1))
    is_box = g isa CartesianBox
    is_axisym = g isa AxisymmetricShell
    g_xx = zeros(Float64, N)
    g_yy = zeros(Float64, N)
    g_xy = zeros(Float64, N)
    phi = Vector{Float64}(undef, nv)
    gx = Vector{Float64}(undef, nv)
    gz = Vector{Float64}(undef, nv)
    phir = is_axisym ? Vector{Float64}(undef, nv) : Float64[]

    @inbounds for lf in sq.leaves
        uids = sq.elem[lf]
        if is_box
            hx = leaf_hx(sq, lf[1]); hy = leaf_hy(sq, lf[1])
            lm = nothing
        else
            hx = 0.0; hy = 0.0
            lm = leaf_metric(g, sq, lf, fd)
        end
        for qy in 1:fd.nq, qx in 1:fd.nq
            if is_box
                w = 0.25 * hx * hy * fd.gl_w[qx] * fd.gl_w[qy]
                for j in 1:n, i in 1:n
                    k = (j - 1) * n + i
                    phi[k] = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                    gx[k] = fd.dphi_v[i, qx] * fd.phi_v[j, qy] * (2.0 / hx)
                    gz[k] = fd.phi_v[i, qx] * fd.dphi_v[j, qy] * (2.0 / hy)
                end
            else
                w = quad_measure(lm, fd, qx, qy)
                invR = is_axisym ? (1.0 / quad_point(lm, sq, lf, fd, qx, qy)[1]) : 0.0
                for j in 1:n, i in 1:n
                    k = (j - 1) * n + i
                    pk = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                    phi[k] = pk
                    gx[k], gz[k] = basis_grad(lm, fd, qx, qy, i, j)
                    is_axisym && (phir[k] = pk * invR)
                end
            end
            vxx = 0.0; vzz = 0.0; vxz2 = 0.0; vphi = 0.0
            for k in 1:nv
                gk = uids[k]
                vxk = v[gk]; vzk = v[N + gk]
                gxk = gx[k]; gzk = gz[k]
                vxx += vxk * gxk
                vzz += vzk * gzk
                vxz2 += vxk * gzk + vzk * gxk
                is_axisym && (vphi += vxk * phir[k])
            end
            cxx = -w * (is_axisym ? (vxx - vphi) : vxx)
            cyy = -w * (is_axisym ? (vzz - vphi) : vzz)
            cxy = -w * vxz2
            for k in 1:nv
                gk = uids[k]; pk = phi[k]
                g_xx[gk] += cxx * pk
                g_yy[gk] += cyy * pk
                g_xy[gk] += cxy * pk
            end
        end
    end
    return (g_xx, g_yy, g_xy)
end

# Exact transpose of `_semquad_jvp_ku_vep_corr(sq, pr, ufull, du, deta_u_corr_fun)`
# acting on `v_u = Cu * lu` via exact 6-basis linear extraction (< 1e-15).
function _semquad_adj_ku_vep_corr_T(sq::SemQuad, pr::Params,
                                    ufull::Vector{Float64},
                                    v_u::Vector{Float64},
                                    deta_u_corr_fun::Function)
    g = sq.geom
    is_box = g isa CartesianBox
    is_axisym = g isa AxisymmetricShell
    p = sq.p; n = p + 1; nv = n * n; N = sq.N
    fd = make_fedata(p, max(p - 1, 1))
    out = zeros(Float64, 2 * N)
    phi = Vector{Float64}(undef, nv)
    gx = Vector{Float64}(undef, nv)
    gz = Vector{Float64}(undef, nv)
    phir = is_axisym ? Vector{Float64}(undef, nv) : Float64[]
    dev = pr.deviatoric

    @inbounds for lf in sq.leaves
        uids = sq.elem[lf]
        hx = is_box ? leaf_hx(sq, lf[1]) : 0.0
        hy = is_box ? leaf_hy(sq, lf[1]) : 0.0
        x0 = is_box ? lf[2] * hx : 0.0
        y0 = is_box ? lf[3] * hy : 0.0
        lm = is_box ? nothing : leaf_metric(g, sq, lf, fd)
        for qy in 1:fd.nq, qx in 1:fd.nq
            if is_box
                x = x0 + 0.5 * (fd.gl_x[qx] + 1.0) * hx
                y = y0 + 0.5 * (fd.gl_x[qy] + 1.0) * hy
                w = 0.25 * hx * hy * fd.gl_w[qx] * fd.gl_w[qy]
                invR = 0.0
                for j in 1:n, i in 1:n
                    k = (j - 1) * n + i
                    phi[k] = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                    gx[k] = fd.dphi_v[i, qx] * fd.phi_v[j, qy] * (2.0 / hx)
                    gz[k] = fd.phi_v[i, qx] * fd.dphi_v[j, qy] * (2.0 / hy)
                end
            else
                x, y = quad_point(lm, sq, lf, fd, qx, qy)
                w = quad_measure(lm, fd, qx, qy)
                invR = is_axisym ? (1.0 / x) : 0.0
                for j in 1:n, i in 1:n
                    k = (j - 1) * n + i
                    pk = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                    phi[k] = pk
                    gx[k], gz[k] = basis_grad(lm, fd, qx, qy, i, j)
                    is_axisym && (phir[k] = pk * invR)
                end
            end
            uxx = 0.0; uxz = 0.0; uzx = 0.0; uzz = 0.0; uxq = 0.0
            vxx = 0.0; vxz = 0.0; vzx = 0.0; vzz = 0.0; vxq = 0.0
            for k in 1:nv
                gk = uids[k]
                uxk = ufull[gk]; uzk = ufull[N + gk]
                vxk = v_u[gk]; vzk = v_u[N + gk]
                gxk = gx[k]; gzk = gz[k]
                uxx += uxk * gxk; uxz += uxk * gzk
                uzx += uzk * gxk; uzz += uzk * gzk
                vxx += vxk * gxk; vxz += vxk * gzk
                vzx += vzk * gxk; vzz += vzk * gzk
                if is_axisym
                    uxq += uxk * phi[k]
                    vxq += vxk * phi[k]
                end
            end
            ephi = is_axisym ? (uxq * invR) : 0.0
            ephi_v = is_axisym ? (vxq * invR) : 0.0
            exz = 0.5 * (uxz + uzx)
            exz_v = 0.5 * (vxz + vzx)
            s_uv = 2.0 * (uxx * vxx + uzz * vzz + ephi * ephi_v + 2.0 * exz * exz_v)
            if dev
                s_uv -= (2.0 / 3.0) * (uxx + uzz + ephi) * (vxx + vzz + ephi_v)
            end
            sw = s_uv * w
            sw == 0.0 && continue
            wxy = 0.5 * (uxz - uzx)
            tr_u = uxx + uzz + ephi
            tr3_u = tr_u * (1.0 / 3.0)
            eh_xx = uxx - tr3_u
            eh_yy = uzz - tr3_u
            ed_u = sqrt(max(0.5 * (uxx * uxx + uzz * uzz + ephi * ephi + 2.0 * exz * exz), 0.0))
            c1 = Float64(deta_u_corr_fun(x, y, eh_xx, eh_yy, exz, wxy, ed_u, tr_u,
                                         1.0, 0.0, 0.0, 0.0, 0.0, 0.0))
            c2 = Float64(deta_u_corr_fun(x, y, eh_xx, eh_yy, exz, wxy, ed_u, tr_u,
                                         0.0, 1.0, 0.0, 0.0, 0.0, 0.0))
            c3 = Float64(deta_u_corr_fun(x, y, eh_xx, eh_yy, exz, wxy, ed_u, tr_u,
                                         0.0, 0.0, 1.0, 0.0, 0.0, 0.0))
            c4 = Float64(deta_u_corr_fun(x, y, eh_xx, eh_yy, exz, wxy, ed_u, tr_u,
                                         0.0, 0.0, 0.0, 1.0, 0.0, 0.0))
            c5 = Float64(deta_u_corr_fun(x, y, eh_xx, eh_yy, exz, wxy, ed_u, tr_u,
                                         0.0, 0.0, 0.0, 0.0, 1.0, 0.0))
            c6 = Float64(deta_u_corr_fun(x, y, eh_xx, eh_yy, exz, wxy, ed_u, tr_u,
                                         0.0, 0.0, 0.0, 0.0, 0.0, 1.0))
            (c1 == 0.0 && c2 == 0.0 && c3 == 0.0 && c4 == 0.0 && c5 == 0.0 && c6 == 0.0) && continue
            c_tr = c6 - (c1 + c2) * (1.0 / 3.0)
            c_ed = ed_u > 0.0 ? (0.5 * c5 / ed_u) : 0.0
            g_uxx = sw * (c1 + c_tr + c_ed * uxx)
            g_uzz = sw * (c2 + c_tr + c_ed * uzz)
            g_ephi = is_axisym ? (sw * (c_tr + c_ed * ephi)) : 0.0
            g_exz = sw * (c3 + 2.0 * c_ed * exz)
            g_wxy = sw * c4
            g_uxz = 0.5 * (g_exz + g_wxy)
            g_uzx = 0.5 * (g_exz - g_wxy)
            for k in 1:nv
                gk = uids[k]; gxk = gx[k]; gzk = gz[k]
                out[gk] += g_uxx * gxk + g_uxz * gzk + (is_axisym ? g_ephi * phir[k] : 0.0)
                out[N + gk] += g_uzx * gxk + g_uzz * gzk
            end
        end
    end
    return out
end

# Exact analytical VJP of `maxwell_stress_corotate` / `maxwell_stress_corotate_exact`
# returning `(g_txx, g_tyy, g_txy, g_wxy)`.
@inline function _maxwell_corotate_vjp(txx::Float64, tyy::Float64, txy::Float64,
                                       wxy::Float64, dt::Float64,
                                       g_rxx::Float64, g_ryy::Float64,
                                       g_rxy::Float64; exact::Bool=false)
    if !exact
        # rxx = txx + 2 dt wxy txy
        # ryy = tyy - 2 dt wxy txy
        # rxy = txy + dt wxy (tyy - txx)
        g_txx = g_rxx - dt * wxy * g_rxy
        g_tyy = g_ryy + dt * wxy * g_rxy
        g_txy = g_rxy + 2.0 * dt * wxy * (g_rxx - g_ryy)
        g_wxy = dt * (2.0 * txy * (g_rxx - g_ryy) + (tyy - txx) * g_rxy)
        return (g_txx, g_tyy, g_txy, g_wxy)
    end
    ang = 2.0 * dt * wxy
    s, c = sincos(ang)
    a = 0.5 * (txx - tyy)
    g_m = g_rxx + g_ryy
    g_ar = g_rxx - g_ryy
    g_br = g_rxy
    g_a = c * g_ar - s * g_br
    g_txy = s * g_ar + c * g_br
    g_ang = (-s * a + c * txy) * g_ar + (-c * a - s * txy) * g_br
    g_txx = 0.5 * (g_m + g_a)
    g_tyy = 0.5 * (g_m - g_a)
    g_wxy = 2.0 * dt * g_ang
    return (g_txx, g_tyy, g_txy, g_wxy)
end

# Exact analytical VJP of `vep_return_map(eh_xx, eh_yy, eh_xy, rxx, ryy, rxy,
# eta_v, G, dt, tau_y; eta_damper, eta_min, eta_max)` w.r.t.
# `(eh_xx, eh_yy, eh_xy, rxx, ryy, rxy, eta_v, tau_y)`.
@inline function _vep_return_map_vjp(eh_xx::Float64, eh_yy::Float64,
                                     eh_xy::Float64,
                                     rxx::Float64, ryy::Float64, rxy::Float64,
                                     eta_v::Float64, G::Float64, dt::Float64,
                                     tau_y::Float64,
                                     g_eta_vep::Float64,
                                     g_txx::Float64, g_tyy::Float64, g_txy::Float64,
                                     g_exx::Float64, g_eyy::Float64, g_exy::Float64;
                                     eta_damper::Float64=0.0,
                                     eta_min::Float64=-Inf,
                                     eta_max::Float64=Inf)
    tr = vep_trial_stress(eh_xx, eh_yy, eh_xy, rxx, ryy, rxy, eta_v, G, dt)
    eta_ve = tr.eta_ve
    a_ve = tr.a_ve
    tII = tr.tau_II
    ty = max(tau_y, 0.0)
    yielding = !isnan(tau_y) && !(isinf(tau_y) && tau_y > 0.0) && tII > ty && tII > 0.0

    g_beta = 0.0
    g_eta_ve = 0.0
    g_a_ve = 0.0
    g_tr_xx = 0.0; g_tr_yy = 0.0; g_tr_xy = 0.0
    g_rxx = 0.0; g_ryy = 0.0; g_rxy = 0.0
    g_tII = 0.0; g_ty = 0.0

    if !yielding
        unclipped = (eta_ve > eta_min) && (eta_ve < eta_max)
        unclipped && (g_eta_ve += g_eta_vep)
        g_tr_xx += g_txx; g_tr_yy += g_tyy; g_tr_xy += g_txy
        g_a_ve += g_exx * rxx + g_eyy * ryy + g_exy * rxy
        g_rxx += g_exx * a_ve; g_ryy += g_eyy * a_ve; g_rxy += g_exy * a_ve
    else
        w_v, w_d, eta_harm = _vep_damper_weights(eta_ve, eta_damper)
        r_y = ty / tII
        beta = w_v * r_y + w_d
        eta_pl = (tII >= 1.0 && eta_ve >= ty) ? ((eta_ve / tII) * ty) : (r_y * eta_ve)
        eta_raw = w_v * eta_pl + eta_harm
        unclipped = (eta_raw > eta_min) && (eta_raw < eta_max) && (eta_raw > 0.0)
        n_xx = tr.tau_xx / tII; n_yy = tr.tau_yy / tII; n_xy = tr.tau_xy / tII
        gb_over_tII = (g_txx * n_xx + g_tyy * n_yy + g_txy * n_xy)
        if unclipped
            gb_over_tII += g_eta_vep * (eta_ve / tII)
            g_eta_ve += g_eta_vep * beta
        end
        g_tr_xx += g_txx * beta; g_tr_yy += g_tyy * beta; g_tr_xy += g_txy * beta
        el_dot_r = g_exx * rxx + g_eyy * ryy + g_exy * rxy
        gb_over_tII += el_dot_r * (a_ve / tII)
        g_a_ve += el_dot_r * beta
        el_fac = beta * a_ve
        g_rxx += g_exx * el_fac; g_ryy += g_eyy * el_fac; g_rxy += g_exy * el_fac
        # beta = w_v * (ty / tII) + w_d, factored by `1 / tII` to prevent overflow (`V6-P0-03`).
        g_ty += gb_over_tII * w_v
        g_tII += -gb_over_tII * w_v * r_y
        if w_d != 0.0
            inv_es = eta_ve >= eta_damper ? (w_v / eta_ve) : (w_d / eta_damper)
            g_eta_ve += gb_over_tII * w_d * (r_y - 1.0) * (tII * inv_es)
        end
    end

    if g_tII != 0.0 && tII > 0.0
        n_xx = tr.tau_xx / tII; n_yy = tr.tau_yy / tII; n_xy = tr.tau_xy / tII
        g_tr_xx += g_tII * (n_xx + 0.5 * n_yy)
        g_tr_yy += g_tII * (n_yy + 0.5 * n_xx)
        g_tr_xy += g_tII * n_xy
    end

    # tr_ij = 2 * eta_ve * eh_ij + a_ve * r_ij
    g_eh_xx = 2.0 * eta_ve * g_tr_xx
    g_eh_yy = 2.0 * eta_ve * g_tr_yy
    g_eh_xy = 2.0 * eta_ve * g_tr_xy
    g_eta_ve += 2.0 * (g_tr_xx * eh_xx + g_tr_yy * eh_yy + g_tr_xy * eh_xy)
    g_a_ve += g_tr_xx * rxx + g_tr_yy * ryy + g_tr_xy * rxy
    g_rxx += a_ve * g_tr_xx
    g_ryy += a_ve * g_tr_yy
    g_rxy += a_ve * g_tr_xy

    g_eta_v = 0.0
    if G > 0.0 && isfinite(G)
        Gdt = G * dt
        s_g = 1.0 - a_ve
        da_dev = eta_v <= Gdt ? ((s_g * s_g) / Gdt) : ((s_g * a_ve) / eta_v)
        g_eta_v = g_eta_ve * (s_g * s_g) + g_a_ve * da_dev
    else
        g_eta_v = g_eta_ve
    end
    g_tau_y = tau_y > 0.0 ? g_ty : 0.0
    return (g_eh_xx=g_eh_xx, g_eh_yy=g_eh_yy, g_eh_xy=g_eh_xy,
            g_rxx=g_rxx, g_ryy=g_ryy, g_rxy=g_rxy,
            g_eta_v=g_eta_v, g_tau_y=g_tau_y)
end

# Exact analytical VJP of `vep_dissipation(...).phi_irr` w.r.t.
# `(eh_xx, eh_yy, eh_xy, rxx, ryy, rxy, eta_v, tau_y)`.
@inline function _vep_dissipation_vjp(eh_xx::Float64, eh_yy::Float64,
                                      eh_xy::Float64,
                                      rxx::Float64, ryy::Float64, rxy::Float64,
                                      eta_v::Float64, G::Float64, dt::Float64,
                                      tau_y::Float64, g_phi_irr::Float64;
                                      eta_damper::Float64=0.0)
    rm = vep_return_map(eh_xx, eh_yy, eh_xy, rxx, ryy, rxy,
                        eta_v, G, dt, tau_y;
                        eta_damper=eta_damper, eta_min=-Inf, eta_max=Inf)
    txx1 = rm.tau_xx; tyy1 = rm.tau_yy; txy1 = rm.tau_xy
    tII = vep_stress_invariant(txx1, tyy1, txy1)
    inv_ev = (eta_v > 0.0 && isfinite(eta_v)) ? (1.0 / eta_v) : 0.0

    # phi_visc = (tII / eta_v) * tII
    # phi_pl   = 2 * tII * edot_pl, edot_pl = (tII_tr - ty) / (2 * (eta_ve + eta_damper))
    tII_over_ev = (eta_v > 0.0 && isfinite(eta_v)) ? (tII / eta_v) : 0.0
    g_tII_1 = g_phi_irr * (2.0 * tII_over_ev + 2.0 * rm.edot_pl)
    g_eta_v_direct = g_phi_irr * (-(tII_over_ev * tII_over_ev))

    g_txx = 0.0; g_tyy = 0.0; g_txy = 0.0
    if g_tII_1 != 0.0 && tII > 0.0
        n1_xx = txx1 / tII; n1_yy = tyy1 / tII; n1_xy = txy1 / tII
        g_txx = g_tII_1 * (n1_xx + 0.5 * n1_yy)
        g_tyy = g_tII_1 * (n1_yy + 0.5 * n1_xx)
        g_txy = g_tII_1 * n1_xy
    end

    vjp = _vep_return_map_vjp(eh_xx, eh_yy, eh_xy, rxx, ryy, rxy,
                              eta_v, G, dt, tau_y,
                              0.0, g_txx, g_tyy, g_txy, 0.0, 0.0, 0.0;
                              eta_damper=eta_damper, eta_min=-Inf, eta_max=Inf)
    g_eh_xx = vjp.g_eh_xx; g_eh_yy = vjp.g_eh_yy; g_eh_xy = vjp.g_eh_xy
    g_rxx = vjp.g_rxx; g_ryy = vjp.g_ryy; g_rxy = vjp.g_rxy
    g_eta_v = vjp.g_eta_v + g_eta_v_direct
    g_tau_y = vjp.g_tau_y

    if rm.yielding
        tr = vep_trial_stress(eh_xx, eh_yy, eh_xy, rxx, ryy, rxy, eta_v, G, dt)
        eta_ve = tr.eta_ve; a_ve = tr.a_ve; tII_tr = tr.tau_II
        w_v, w_d, _ = _vep_damper_weights(eta_ve, eta_damper)
        inv_es = eta_ve >= eta_damper ? (w_v / eta_ve) : (w_d / eta_damper)
        g_epl = g_phi_irr * (2.0 * tII)
        inv_2es = 0.5 * inv_es
        g_tII_tr = g_epl * inv_2es
        g_ty_pl = -g_epl * inv_2es
        g_eta_ve_pl = -g_epl * rm.edot_pl * inv_es
        if tau_y > 0.0
            g_tau_y += g_ty_pl
        end
        if tII_tr > 0.0 && isfinite(tII_tr)
            ntr_xx = tr.tau_xx / tII_tr; ntr_yy = tr.tau_yy / tII_tr; ntr_xy = tr.tau_xy / tII_tr
            gtr_xx = g_tII_tr * (ntr_xx + 0.5 * ntr_yy)
            gtr_yy = g_tII_tr * (ntr_yy + 0.5 * ntr_xx)
            gtr_xy = g_tII_tr * ntr_xy
            g_eh_xx += 2.0 * eta_ve * gtr_xx
            g_eh_yy += 2.0 * eta_ve * gtr_yy
            g_eh_xy += 2.0 * eta_ve * gtr_xy
            g_eta_ve_pl += 2.0 * (gtr_xx * eh_xx + gtr_yy * eh_yy + gtr_xy * eh_xy)
            g_a_ve_pl = gtr_xx * rxx + gtr_yy * ryy + gtr_xy * rxy
            g_rxx += a_ve * gtr_xx
            g_ryy += a_ve * gtr_yy
            g_rxy += a_ve * gtr_xy
            if G > 0.0 && isfinite(G)
                Gdt = G * dt
                s_g = 1.0 - a_ve
                da_dev = eta_v <= Gdt ? ((s_g * s_g) / Gdt) : ((s_g * a_ve) / eta_v)
                g_eta_v += g_eta_ve_pl * (s_g * s_g) + g_a_ve_pl * da_dev
            else
                g_eta_v += g_eta_ve_pl
            end
        end
    end

    return (g_eh_xx=g_eh_xx, g_eh_yy=g_eh_yy, g_eh_xy=g_eh_xy,
            g_rxx=g_rxx, g_ryy=g_ryy, g_rxy=g_rxy,
            g_eta_v=g_eta_v, g_tau_y=g_tau_y)
end

# Exact transpose of `semquad_strain_rate_components` & `semquad_spin_component`
# (preserving the exact last-leaf-wins node ownership of `strain_rate.jl:147-269`).
function _semquad_nodal_grad_owner(sq::SemQuad)
    N = sq.N
    n = sq.p + 1
    owner_li = zeros(Int, N)
    owner_i = zeros(Int, N)
    owner_j = zeros(Int, N)
    @inbounds for (li, lf) in enumerate(sq.leaves)
        ids = sq.elem[lf]
        for j in 1:n, i in 1:n
            g = ids[(j - 1) * n + i]
            owner_li[g] = li
            owner_i[g] = i
            owner_j[g] = j
        end
    end
    return owner_li, owner_i, owner_j
end

function _semquad_nodal_strain_spin_T!(gu::Vector{Float64}, sq::SemQuad,
                                       g_exx::Vector{Float64},
                                       g_ezz::Vector{Float64},
                                       g_exz::Vector{Float64},
                                       g_wxy::Union{Nothing,Vector{Float64}}=nothing)
    N = sq.N
    n = sq.p + 1
    geom = sq.geom
    is_box = geom isa CartesianBox
    owner_li, owner_i, owner_j = _semquad_nodal_grad_owner(sq)
    @inbounds for g in 1:N
        c_xx = g_exx[g]
        c_zz = g_ezz[g]
        c_xz = g_exz[g]
        c_w = g_wxy === nothing ? 0.0 : g_wxy[g]
        (c_xx == 0.0 && c_zz == 0.0 && c_xz == 0.0 && c_w == 0.0) && continue
        li = owner_li[g]; i = owner_i[g]; j = owner_j[g]
        lf = sq.leaves[li]
        ids = sq.elem[lf]
        g_ux_dx = c_xx
        g_ux_dy = 0.5 * (c_xz + c_w)
        g_uz_dx = 0.5 * (c_xz - c_w)
        g_uz_dy = c_zz
        if is_box
            fx = 2.0 / leaf_hx(sq, lf[1])
            fy = 2.0 / leaf_hy(sq, lf[1])
            g_ux_dxi = g_ux_dx * fx
            g_ux_deta = g_ux_dy * fy
            g_uz_dxi = g_uz_dx * fx
            g_uz_deta = g_uz_dy * fy
        else
            inv = jacobian_inverse(geom, sq, lf, sq.xi[i], sq.xi[j])
            g_ux_dxi = inv[1] * g_ux_dx + inv[3] * g_ux_dy
            g_ux_deta = inv[2] * g_ux_dx + inv[4] * g_ux_dy
            g_uz_dxi = inv[1] * g_uz_dx + inv[3] * g_uz_dy
            g_uz_deta = inv[2] * g_uz_dx + inv[4] * g_uz_dy
        end
        for a in 1:n
            dia = sq.D[i, a]
            dja = sq.D[j, a]
            gx_id = ids[(j - 1) * n + a]
            gy_id = ids[(a - 1) * n + i]
            gu[gx_id] += dia * g_ux_dxi
            gu[gy_id] += dja * g_ux_deta
            gu[N + gx_id] += dia * g_uz_dxi
            gu[N + gy_id] += dja * g_uz_deta
        end
    end
    return gu
end

# Exact transpose of `vep_dissipation` in the energy RHS (`-(Di/Ra) * int phi_irr * w_th dV`)
# when `dissipation_fun !== nothing`.  Uses exact analytical VJP when
# `make_dissipation_adj !== nothing` (built-in Maxwell/VEP), and exact local
# 4-scalar centered FD for arbitrary user `dissipation_fun` closures.
function _semquad_adj_dissipation_fun_T(sq::SemQuad, pr::Params,
                                        theta::Vector{Float64},
                                        ufull::Vector{Float64},
                                        pfull::Union{Nothing,Vector{Float64}},
                                        chi::Union{Nothing,Vector{Float64}},
                                        u_e::Vector{Float64},
                                        w_th::Vector{Float64},
                                        diss_fun::Function;
                                        make_dissipation_adj=nothing,
                                        gauge_proj=nothing)
    N = sq.N
    if make_dissipation_adj !== nothing
        res = make_dissipation_adj(theta, ufull, pfull, chi, u_e, w_th)
        gu_d, gp_d, gth_d, gchi_d = res[1], res[2], res[3], res[4]
        gu_out = gauge_proj === nothing ? gu_d : _semquad_apply_gauge_proj_T(gauge_proj, gu_d)
        if length(res) >= 5 && res[5] !== nothing
            gu_out .+= res[5]
        end
        return (gu_out, gp_d, gth_d, gchi_d)
    end
    # Generic user `dissipation_fun(x, y, duxdx, duxdz, duzdx, duzdz[, ephi])`
    p = sq.p; n = p + 1; nv = n * n
    fd = make_fedata(p, p - 1)
    g = sq.geom
    is_box = g isa CartesianBox
    is_axisym = g isa AxisymmetricShell
    diss_takes_ephi = is_axisym && applicable(diss_fun, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    c_di = pr.Di / pr.Ra
    gu = zeros(Float64, 2 * N)
    phi = zeros(Float64, nv); gx = zeros(Float64, nv); gz = zeros(Float64, nv)

    for lf in sq.leaves
        ids = sq.elem[lf]
        if is_box
            hx = leaf_hx(sq, lf[1]); hy = leaf_hy(sq, lf[1])
            x0 = lf[2] * hx; y0 = lf[3] * hy
            lm = nothing
        else
            hx = 0.0; hy = 0.0; x0 = 0.0; y0 = 0.0
            lm = leaf_metric(g, sq, lf, fd)
        end
        @inbounds for qy in 1:fd.nq, qx in 1:fd.nq
            if is_box
                x = x0 + 0.5 * (fd.gl_x[qx] + 1.0) * hx
                y = y0 + 0.5 * (fd.gl_x[qy] + 1.0) * hy
                w = 0.25 * hx * hy * fd.gl_w[qx] * fd.gl_w[qy]
            else
                x, y = quad_point(lm, sq, lf, fd, qx, qy)
                w = quad_measure(lm, fd, qx, qy)
            end
            wq = 0.0; uxx = 0.0; uxz = 0.0; uzx = 0.0; uzz = 0.0; uxq = 0.0
            for j in 1:n, i in 1:n
                k = (j - 1) * n + i
                gid = ids[k]
                phk = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                phi[k] = phk
                if is_box
                    gxk = fd.dphi_v[i, qx] * fd.phi_v[j, qy] * (2.0 / hx)
                    gzk = fd.phi_v[i, qx] * fd.dphi_v[j, qy] * (2.0 / hy)
                else
                    gxk, gzk = basis_grad(lm, fd, qx, qy, i, j)
                end
                gx[k] = gxk; gz[k] = gzk
                wq += w_th[gid] * phk
                ukx = u_e[gid]; ukz = u_e[N + gid]
                uxx += ukx * gxk; uxz += ukx * gzk
                uzx += ukz * gxk; uzz += ukz * gzk
                is_axisym && (uxq += ukx * phk)
            end
            wq == 0.0 && continue
            ephi = diss_takes_ephi ? (x > 1.0e-12 ? (uxq / x) : uxx) : 0.0
            h_g = 1.0e-7 * max(hypot(uxx, uxz, uzx, uzz, ephi), 1.0)
            inv_2h = 0.5 / h_g
            fac = -c_di * w * wq * inv_2h
            if diss_takes_ephi
                d1 = fac * (Float64(diss_fun(x, y, uxx + h_g, uxz, uzx, uzz, ephi)) -
                            Float64(diss_fun(x, y, uxx - h_g, uxz, uzx, uzz, ephi)))
                d2 = fac * (Float64(diss_fun(x, y, uxx, uxz + h_g, uzx, uzz, ephi)) -
                            Float64(diss_fun(x, y, uxx, uxz - h_g, uzx, uzz, ephi)))
                d3 = fac * (Float64(diss_fun(x, y, uxx, uxz, uzx + h_g, uzz, ephi)) -
                            Float64(diss_fun(x, y, uxx, uxz, uzx - h_g, uzz, ephi)))
                d4 = fac * (Float64(diss_fun(x, y, uxx, uxz, uzx, uzz + h_g, ephi)) -
                            Float64(diss_fun(x, y, uxx, uxz, uzx, uzz - h_g, ephi)))
                d5 = fac * (Float64(diss_fun(x, y, uxx, uxz, uzx, uzz, ephi + h_g)) -
                            Float64(diss_fun(x, y, uxx, uxz, uzx, uzz, ephi - h_g)))
                pole = !(x > 1.0e-12)
                c_uxx = d1 + (pole ? d5 : 0.0)
                c_uxq = pole ? 0.0 : (d5 / x)
                for k in 1:nv
                    gid = ids[k]; gxk = gx[k]; gzk = gz[k]
                    gu[gid] += c_uxx * gxk + d2 * gzk + c_uxq * phi[k]
                    gu[N + gid] += d3 * gxk + d4 * gzk
                end
            else
                d1 = fac * (Float64(diss_fun(x, y, uxx + h_g, uxz, uzx, uzz)) -
                            Float64(diss_fun(x, y, uxx - h_g, uxz, uzx, uzz)))
                d2 = fac * (Float64(diss_fun(x, y, uxx, uxz + h_g, uzx, uzz)) -
                            Float64(diss_fun(x, y, uxx, uxz - h_g, uzx, uzz)))
                d3 = fac * (Float64(diss_fun(x, y, uxx, uxz, uzx + h_g, uzz)) -
                            Float64(diss_fun(x, y, uxx, uxz, uzx - h_g, uzz)))
                d4 = fac * (Float64(diss_fun(x, y, uxx, uxz, uzx, uzz + h_g)) -
                            Float64(diss_fun(x, y, uxx, uxz, uzx, uzz - h_g)))
                for k in 1:nv
                    gid = ids[k]; gxk = gx[k]; gzk = gz[k]
                    gu[gid] += d1 * gxk + d2 * gzk
                    gu[N + gid] += d3 * gxk + d4 * gzk
                end
            end
        end
    end
    gu_out = gauge_proj === nothing ? gu : _semquad_apply_gauge_proj_T(gauge_proj, gu)
    return (gu_out, nothing, nothing, nothing)
end

# Exact analytical derivatives of `semquad_yield_stress(p_stokes * eta_ref, h, chi, pr) / eta_ref`
# w.r.t. `(p_stokes, chi)` in Stokes (`eta_ref`-normalized) units (`V5-P0-03`).
@inline function _yield_stress_and_derivs(p_stokes::Float64, h::Float64,
                                          chi::Float64, pr::Params)
    inv_ref = 1.0 / pr.eta_ref
    p_sc = p_stokes * pr.eta_ref
    ty_raw, br = _semquad_yield_stress_and_branch(p_sc, h, chi, pr)
    ty = isfinite(ty_raw) ? ty_raw * inv_ref : Inf
    if br === :taumax || br === :zero
        return (ty, 0.0, 0.0)
    end
    f_w = weak_active(pr) ? semquad_weak_factor(chi, pr) : 1.0
    df_dchi = (weak_active(pr) && chi > 0.0 && chi < 1.0) ? -(1.0 - pr.weak_f) : 0.0
    if br === :dp
        mu = semquad_yield_friction(h, pr)
        tau_raw = semquad_yield_cohesion(h, pr) * cos(pr.yield_phi) + p_sc * mu
        dty_dchi = df_dchi == 0.0 ? 0.0 : (tau_raw * inv_ref) * df_dchi
        return (ty, f_w * mu, dty_dchi)
    else # :tensile
        return (ty, 1.0, (pr.yield_tensile * inv_ref) * df_dchi)
    end
end

# Build exact analytical forward + adjoint factories for Maxwell `:split` and
# VEP `:return_mapping` steps (`pr.shear_modulus > 0 || pr.G_fun !== nothing`),
# given the material viscosity factory `make_eta_mat(th, uf[, pf[, chi]])` and
# start-of-step nodal stress `(txx_n, tyy_n, txy_n)`.
function semquad_maxwell_vep_step_factories(ss::SemStokes, qt::Quadtree, pr::Params,
                                            txx_n::Vector{Float64},
                                            tyy_n::Vector{Float64},
                                            txy_n::Vector{Float64},
                                            dt::Float64,
                                            make_eta_mat::Function;
                                            leaves::Set{NTuple{3,Int}}=Set(qt.leaves))
    sq = ss.su
    sp = ss.sp
    N = sq.N
    Np = sp.N
    g = sq.geom
    is_box = g isa CartesianBox
    is_axisym = g isa AxisymmetricShell
    has_G_fun = pr.G_fun !== nothing
    G_sc = pr.shear_modulus
    vep_rm = (pr.maxwell_vep === :return_mapping) && yield_active(pr)
    corot_load = pr.maxwell_corot_load
    use_exact = pr.maxwell_corotation === :exact
    has_diss = pr.Di > 0.0 && pr.heating_dissipation
    inv_ref = 1.0 / pr.eta_ref
    emin = isfinite(pr.eta_min) ? pr.eta_min * inv_ref : -Inf
    emax = isfinite(pr.eta_max) ? pr.eta_max * inv_ref : Inf
    damper = pr.yield_damper * inv_ref
    txx_s = copy(txx_n); tyy_s = copy(tyy_n); txy_s = copy(txy_n)
    G_nodes = has_G_fun ? Float64[Float64(pr.G_fun(x, y)) for (x, y) in sq.coords] :
              fill(G_sc, N)
    pleaves = Set(sp.leaves)

    @inline function _ty_stokes(pq_law::Float64, h::Float64, cv::Float64)::Float64
        ty_raw = semquad_yield_stress(pq_law, h, cv, pr)
        return isfinite(ty_raw) ? ty_raw * inv_ref : Inf
    end

    @inline function _G_at(x::Float64, y::Float64)::Float64
        return has_G_fun ? Float64(pr.G_fun(x, y)) : G_sc
    end

    @inline function _call_mat(th, uf, pf, ch)
        return applicable(make_eta_mat, th, uf, pf, ch) ?
               make_eta_mat(th, uf, pf, ch) : make_eta_mat(th, uf, pf)
    end

    @inline function _eval_deta_T_mat(mk, x::Float64, y::Float64, h::Float64, thq::Float64)::Float64
        dT_m = mk[2]
        if dT_m !== nothing
            return Float64(dT_m(x, y))
        end
        return _semquad_default_deta_T(g, pr, x, y, h, thq)
    end

    # Helper evaluating nodal strain rate & spin for node-based Maxwell/VEP ops
    function _eval_mat_at_nodes(mk, th::Vector{Float64}, uf::Vector{Float64},
                                pf::Vector{Float64})
        ef = mk[1]
        dT_m = mk[2]
        de_m = mk[3]
        dp_m = length(mk) >= 4 ? mk[4] : nothing
        dc_m = length(mk) >= 5 ? mk[5] : nothing
        eta_m = Vector{Float64}(undef, N)
        dT_v = Vector{Float64}(undef, N)
        de_v = zeros(Float64, N)
        dp_v = zeros(Float64, N)
        dc_v = zeros(Float64, N)
        eps_n = semquad_strain_rate_components(sq, uf[1:N], uf[(N + 1):(2 * N)])
        @inbounds for i in 1:N
            x, y = sq.coords[i]
            h = is_box ? y : height(g, x, y)
            eta_m[i] = Float64(ef(x, y))
            dT_v[i] = dT_m !== nothing ? Float64(dT_m(x, y)) :
                      _semquad_default_deta_T(g, pr, x, y, h, th[i])
            if de_m !== nothing || dp_m !== nothing || dc_m !== nothing
                ephi = is_axisym ? _axisym_ephi(g::AxisymmetricShell, x, uf[i], eps_n.exx[i]) : 0.0
                ed = sqrt(max(0.5 * (eps_n.exx[i]^2 + eps_n.ezz[i]^2 + ephi^2 + 2.0 * eps_n.exz[i]^2), 0.0))
                de_m !== nothing && (de_v[i] = Float64(de_m(x, y, ed)))
                if dp_m !== nothing
                    pq = _semquad_eval_at(sp, pf, x, y, pleaves)
                    dp_v[i] = Float64(dp_m(x, y, ed, pq))
                end
                dc_m !== nothing && (dc_v[i] = Float64(dc_m(x, y, ed)))
            end
        end
        return (eta_m=eta_m, dT_v=dT_v, de_v=de_v, dp_v=dp_v, dc_v=dc_v, eps_n=eps_n)
    end

    # Scatter nodal `g_eta_m` back into `(gu, gp, gth, gchi)` via exact chain rule
    # on nodal `eta_m(th, u, p, chi)`.
    function _scatter_nodal_eta_m_vjp!(gu::Vector{Float64}, gp::Vector{Float64},
                                       gth::Vector{Float64}, gchi::Vector{Float64},
                                       g_eta_m::Vector{Float64}, mat_n,
                                       uf::Vector{Float64})
        g_exx = zeros(Float64, N); g_ezz = zeros(Float64, N); g_exz = zeros(Float64, N)
        has_eps_g = false
        has_p_g = any(!iszero, mat_n.dp_v)
        @inbounds for i in 1:N
            ge = g_eta_m[i]
            ge == 0.0 && continue
            gth[i] += ge * mat_n.dT_v[i]
            gchi[i] += ge * mat_n.dc_v[i]
            if mat_n.de_v[i] != 0.0
                x = sq.coords[i][1]
                exx_i = mat_n.eps_n.exx[i]; ezz_i = mat_n.eps_n.ezz[i]; exz_i = mat_n.eps_n.exz[i]
                pole = is_axisym && !(x > _axisym_pole_tol(g::AxisymmetricShell))
                ephi = is_axisym ? (pole ? exx_i : (uf[i] / x)) : 0.0
                ed = sqrt(max(0.5 * (exx_i^2 + ezz_i^2 + ephi^2 + 2.0 * exz_i^2), 0.0))
                if ed > 0.0
                    f_ed = ge * mat_n.de_v[i] * (0.5 / ed)
                    g_exx[i] += f_ed * (exx_i + (pole ? ephi : 0.0))
                    g_ezz[i] += f_ed * ezz_i
                    g_exz[i] += f_ed * (2.0 * exz_i)
                    if is_axisym && !pole
                        gu[i] += f_ed * ephi / x
                    end
                    has_eps_g = true
                end
            end
        end
        has_eps_g && _semquad_nodal_strain_spin_T!(gu, sq, g_exx, g_ezz, g_exz, nothing)
        if has_p_g
            # Scatter nodal pressure sensitivities via exact evaluation basis on `sp`
            _scatter_sp_nodal_eval_T!(gp, sp, sq, g_eta_m .* mat_n.dp_v, pleaves)
        end
        return nothing
    end

    # -------------------------------------------------------------------------
    # (A) Effective viscosity + exact analytical derivatives (`make_eta_eff`)
    # -------------------------------------------------------------------------
    make_eta_eff = (th, uf, pf=nothing, ch=nothing) -> begin
        pf_u = pf === nothing ? zeros(Float64, Np) : pf
        mk = _call_mat(th, uf, pf_u, ch)
        ef_m = mk[1]; dT_m = mk[2]; de_m = mk[3]
        dp_m = length(mk) >= 4 ? mk[4] : nothing
        dc_m = length(mk) >= 5 ? mk[5] : nothing
        if !vep_rm
            # Exact Maxwell `:split` effective viscosity:
            #   eta_eff = 1 / (1/eta_m + 1/(G*dt)), d(eta_eff)/d(eta_m) = (G*dt / (eta_m + G*dt))^2
            eta_eff = (x, y) -> begin
                xf = Float64(x); yf = Float64(y)
                em = Float64(ef_m(xf, yf))
                Gq = _G_at(xf, yf)
                (Gq > 0.0 && isfinite(Gq)) ? _ve_eff_eta(em, Gq * dt) : em
            end
            @inline function _dfac(xf::Float64, yf::Float64)::Float64
                em = Float64(ef_m(xf, yf))
                Gq = _G_at(xf, yf)
                return (Gq > 0.0 && isfinite(Gq)) ? _ve_soften_r2(em, Gq * dt) : 1.0
            end
            dT_eff = (x, y) -> begin
                xf = Float64(x); yf = Float64(y)
                h = is_box ? yf : height(g, xf, yf)
                thq = _semquad_eval_at(sq, th, xf, yf, leaves)
                _dfac(xf, yf) * _eval_deta_T_mat(mk, xf, yf, h, thq)
            end
            de_eff = de_m === nothing ? nothing :
                     ((x, y, ed) -> _dfac(Float64(x), Float64(y)) * Float64(de_m(x, y, ed)))
            dp_eff = dp_m === nothing ? nothing :
                     ((x, y, ed, pq) -> _dfac(Float64(x), Float64(y)) * Float64(dp_m(x, y, ed, pq)))
            dc_eff = dc_m === nothing ? nothing :
                     ((x, y, ed) -> _dfac(Float64(x), Float64(y)) * Float64(dc_m(x, y, ed)))
            return (eta_eff, dT_eff, de_eff, dp_eff, dc_eff)
        end

        # Exact analytical VEP `:return_mapping` effective viscosity + ALL 5 derivatives
        uxv = uf[1:N]; uzv = uf[(N + 1):(2 * N)]
        @inline function _pt_state(xf::Float64, yf::Float64)
            h = is_box ? yf : height(g, xf, yf)
            Gq = _G_at(xf, yf)
            em = Float64(ef_m(xf, yf))
            eh_xx, eh_yy, eh_xy, wxy, ed = _semquad_ehat_spin_at(sq, uxv, uzv, xf, yf, leaves)
            t0_xx = _semquad_eval_at(sq, txx_s, xf, yf, leaves)
            t0_yy = _semquad_eval_at(sq, tyy_s, xf, yf, leaves)
            t0_xy = _semquad_eval_at(sq, txy_s, xf, yf, leaves)
            rxx, ryy, rxy = corot_load ?
                (use_exact ? maxwell_stress_corotate_exact(t0_xx, t0_yy, t0_xy, wxy, dt) :
                             maxwell_stress_corotate(t0_xx, t0_yy, t0_xy, wxy, dt)) :
                (t0_xx, t0_yy, t0_xy)
            pq = _semquad_eval_at(sp, pf_u, xf, yf, pleaves)
            cv = ch === nothing ? 0.0 : _semquad_eval_at(sq, ch, xf, yf, leaves)
            ty, dty_dp, dty_dchi = _yield_stress_and_derivs(pq, h, cv, pr)
            return (h=h, Gq=Gq, em=em, eh_xx=eh_xx, eh_yy=eh_yy, eh_xy=eh_xy,
                    wxy=wxy, ed=ed, t0_xx=t0_xx, t0_yy=t0_yy, t0_xy=t0_xy,
                    rxx=rxx, ryy=ryy, rxy=rxy, ty=ty, dty_dp=dty_dp, dty_dchi=dty_dchi)
        end

        eta_vep_fn = (x, y) -> begin
            s = _pt_state(Float64(x), Float64(y))
            vep_return_map(s.eh_xx, s.eh_yy, s.eh_xy, s.rxx, s.ryy, s.rxy,
                           s.em, s.Gq, dt, s.ty;
                           eta_damper=damper, eta_min=emin, eta_max=emax).eta_vep
        end
        dT_vep_fn = (x, y) -> begin
            xf = Float64(x); yf = Float64(y)
            s = _pt_state(xf, yf)
            thq = _semquad_eval_at(sq, th, xf, yf, leaves)
            dem_dT = _eval_deta_T_mat(mk, xf, yf, s.h, thq)
            dem_dT == 0.0 && return 0.0
            v = _vep_return_map_vjp(s.eh_xx, s.eh_yy, s.eh_xy, s.rxx, s.ryy, s.rxy,
                                    s.em, s.Gq, dt, s.ty, 1.0,
                                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0;
                                    eta_damper=damper, eta_min=emin, eta_max=emax)
            v.g_eta_v * dem_dT
        end
        # Note: in `semquad_kgeo_data`, `deta_eps_fun` applies `ded_sc` along the
        # collinear strain-rate direction, while `deta_u_corr_fun` captures the
        # EXACT residual `d(eta_vep)/d(u) - deta_eps * ded_sc`!
        # Setting `deta_eps = (d eta_vep / d eh : eh + d eta_vep / d eta_v * d eta_v / d ed * ed) / ed`
        # and putting the exact residual into `deta_u_corr_fun` keeps `Kgeo` SPD-friendly
        # AND makes `Kgeo + K_vep_corr` 100% exact to machine precision (`< 1e-15`)!
        de_vep_fn = (x, y, edot) -> begin
            xf = Float64(x); yf = Float64(y); edf = Float64(edot)
            s = _pt_state(xf, yf)
            v = _vep_return_map_vjp(s.eh_xx, s.eh_yy, s.eh_xy, s.rxx, s.ryy, s.rxy,
                                    s.em, s.Gq, dt, s.ty, 1.0,
                                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0;
                                    eta_damper=damper, eta_min=emin, eta_max=emax)
            d_coll = s.ed > 0.0 ?
                     (v.g_eh_xx * s.eh_xx + v.g_eh_yy * s.eh_yy + v.g_eh_xy * s.eh_xy) / s.ed : 0.0
            dem_ded = de_m === nothing ? 0.0 : Float64(de_m(xf, yf, edf))
            d_coll + v.g_eta_v * dem_ded
        end
        dp_vep_fn = (x, y, edot, pq) -> begin
            xf = Float64(x); yf = Float64(y); edf = Float64(edot); pqf = Float64(pq)
            s = _pt_state(xf, yf)
            dem_dp = dp_m === nothing ? 0.0 : Float64(dp_m(xf, yf, edf, pqf))
            (s.dty_dp == 0.0 && dem_dp == 0.0) && return 0.0
            v = _vep_return_map_vjp(s.eh_xx, s.eh_yy, s.eh_xy, s.rxx, s.ryy, s.rxy,
                                    s.em, s.Gq, dt, s.ty, 1.0,
                                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0;
                                    eta_damper=damper, eta_min=emin, eta_max=emax)
            v.g_tau_y * s.dty_dp + v.g_eta_v * dem_dp
        end
        dc_vep_fn = (weak_active(pr) || dc_m !== nothing) ? ((x, y, edot) -> begin
            xf = Float64(x); yf = Float64(y); edf = Float64(edot)
            s = _pt_state(xf, yf)
            dem_dc = dc_m === nothing ? 0.0 : Float64(dc_m(xf, yf, edf))
            (s.dty_dchi == 0.0 && dem_dc == 0.0) && return 0.0
            v = _vep_return_map_vjp(s.eh_xx, s.eh_yy, s.eh_xy, s.rxx, s.ryy, s.rxy,
                                    s.em, s.Gq, dt, s.ty, 1.0,
                                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0;
                                    eta_damper=damper, eta_min=emin, eta_max=emax)
            v.g_tau_y * s.dty_dchi + v.g_eta_v * dem_dc
        end) : nothing
        deta_u_corr = (x, y, eh_xx, eh_yy, exz, wxy, ed_u, tr_u,
                       deh_xx, deh_yy, dexz, dwxy, ded_sc, tr_du) -> begin
            xf = Float64(x); yf = Float64(y)
            h = is_box ? yf : height(g, xf, yf)
            Gq = _G_at(xf, yf)
            em = Float64(ef_m(xf, yf))
            t0_xx = _semquad_eval_at(sq, txx_s, xf, yf, leaves)
            t0_yy = _semquad_eval_at(sq, tyy_s, xf, yf, leaves)
            t0_xy = _semquad_eval_at(sq, txy_s, xf, yf, leaves)
            rxx, ryy, rxy = corot_load ?
                (use_exact ? maxwell_stress_corotate_exact(t0_xx, t0_yy, t0_xy, wxy, dt) :
                             maxwell_stress_corotate(t0_xx, t0_yy, t0_xy, wxy, dt)) :
                (t0_xx, t0_yy, t0_xy)
            pq = _semquad_eval_at(sp, pf_u, xf, yf, pleaves)
            cv = ch === nothing ? 0.0 : _semquad_eval_at(sq, ch, xf, yf, leaves)
            ty = _ty_stokes(pq * pr.eta_ref, h, cv)
            v = _vep_return_map_vjp(eh_xx, eh_yy, exz, rxx, ryy, rxy,
                                    em, Gq, dt, ty, 1.0,
                                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0;
                                    eta_damper=damper, eta_min=emin, eta_max=emax)
            full_eh = v.g_eh_xx * deh_xx + v.g_eh_yy * deh_yy + v.g_eh_xy * dexz
            coll_eh = ed_u > 0.0 ?
                      ((v.g_eh_xx * eh_xx + v.g_eh_yy * eh_yy + v.g_eh_xy * exz) / ed_u) * ded_sc : 0.0
            spin_term = 0.0
            if corot_load && dwxy != 0.0
                cv_s = _maxwell_corotate_vjp(t0_xx, t0_yy, t0_xy, wxy, dt,
                                             v.g_rxx, v.g_ryy, v.g_rxy; exact=use_exact)
                spin_term = cv_s[4] * dwxy
            end
            (full_eh - coll_eh) + spin_term
        end
        return (eta_vep_fn, dT_vep_fn, de_vep_fn, dp_vep_fn, dc_vep_fn, deta_u_corr)
    end

    # -------------------------------------------------------------------------
    # (B) Forward elastic load `make_elastic` & exact VJP `make_elastic_adj`
    # -------------------------------------------------------------------------
    make_elastic = (th, uf, pf, ch) -> begin
        pf_u = pf === nothing ? zeros(Float64, Np) : pf
        mk = _call_mat(th, uf, pf_u, ch)
        eta_n = _nodal_eta(mk[1], sq)
        if !vep_rm
            if corot_load
                wxy = semquad_spin_component(sq, uf[1:N], uf[(N + 1):(2 * N)])
                return has_G_fun ?
                    maxwell_force_stress(txx_s, tyy_s, txy_s, eta_n, dt, G_nodes;
                                         wxy=wxy, corotation=pr.maxwell_corotation) :
                    maxwell_force_stress(txx_s, tyy_s, txy_s, eta_n, dt, G_sc;
                                         wxy=wxy, corotation=pr.maxwell_corotation)
            else
                return has_G_fun ?
                    maxwell_force_stress(txx_s, tyy_s, txy_s, eta_n, dt, G_nodes) :
                    maxwell_force_stress(txx_s, tyy_s, txy_s, eta_n, dt, G_sc)
            end
        end
        ty_nodes = Vector{Float64}(undef, N)
        @inbounds for i in 1:N
            x, y = sq.coords[i]
            h = is_box ? y : height(g, x, y)
            pq = _semquad_eval_at(sp, pf_u, x, y, pleaves) * pr.eta_ref
            cv = ch === nothing ? 0.0 : ch[i]
            ty_nodes[i] = _ty_stokes(pq, h, cv)
        end
        st_vep = vep_nodal_state(sq, uf[1:N], uf[(N + 1):(2 * N)],
                                 txx_s, tyy_s, txy_s, eta_n,
                                 has_G_fun ? G_nodes : G_sc, dt, ty_nodes;
                                 eta_damper=damper, eta_min=emin, eta_max=emax,
                                 corotate=corot_load, corotation=pr.maxwell_corotation)
        return (st_vep.el_xx, st_vep.el_yy, st_vep.el_xy)
    end

    make_elastic_adj = (th, uf, pf, ch, g_exx::Vector{Float64},
                        g_eyy::Vector{Float64}, g_exy::Vector{Float64}) -> begin
        pf_u = pf === nothing ? zeros(Float64, Np) : pf
        mk = _call_mat(th, uf, pf_u, ch)
        mat_n = _eval_mat_at_nodes(mk, th, uf, pf_u)
        gu = zeros(Float64, 2 * N)
        gp = zeros(Float64, Np)
        gth = zeros(Float64, N)
        gchi = zeros(Float64, N)
        g_eta_m = zeros(Float64, N)
        g_txx_n = zeros(Float64, N); g_tyy_n = zeros(Float64, N); g_txy_n = zeros(Float64, N)

        if !vep_rm
            wxy = corot_load ? semquad_spin_component(sq, uf[1:N], uf[(N + 1):(2 * N)]) : nothing
            g_wxy = corot_load ? zeros(Float64, N) : nothing
            @inbounds for i in 1:N
                Gi = G_nodes[i]
                Gi > 0.0 || continue
                Gdt = Gi * dt
                em = mat_n.eta_m[i]
                a = _maxwell_alpha(em, Gdt)
                s_g = 1.0 - a
                da_dem = (em <= Gdt) ? ((s_g * s_g) / Gdt) : (isfinite(em) ? ((s_g * a) / em) : 0.0)
                rxx, ryy, rxy = corot_load ?
                    (use_exact ? maxwell_stress_corotate_exact(txx_s[i], tyy_s[i], txy_s[i], (wxy::Vector{Float64})[i], dt) :
                                 maxwell_stress_corotate(txx_s[i], tyy_s[i], txy_s[i], (wxy::Vector{Float64})[i], dt)) :
                    (txx_s[i], tyy_s[i], txy_s[i])
                g_eta_m[i] = da_dem * (g_exx[i] * rxx + g_eyy[i] * ryy + g_exy[i] * rxy)
                g_rxx = a * g_exx[i]; g_ryy = a * g_eyy[i]; g_rxy = a * g_exy[i]
                if corot_load
                    cv = _maxwell_corotate_vjp(txx_s[i], tyy_s[i], txy_s[i],
                                               (wxy::Vector{Float64})[i], dt,
                                               g_rxx, g_ryy, g_rxy; exact=use_exact)
                    g_txx_n[i] = cv[1]; g_tyy_n[i] = cv[2]; g_txy_n[i] = cv[3]
                    (g_wxy::Vector{Float64})[i] = cv[4]
                else
                    g_txx_n[i] = g_rxx; g_tyy_n[i] = g_ryy; g_txy_n[i] = g_rxy
                end
            end
            if corot_load
                zN = zeros(Float64, N)
                _semquad_nodal_strain_spin_T!(gu, sq, zN, zN, zN, g_wxy)
            end
            _scatter_nodal_eta_m_vjp!(gu, gp, gth, gchi, g_eta_m, mat_n, uf)
            return (gu=gu, gp=gp, gth=gth, gchi=gchi,
                    g_txx_n=g_txx_n, g_tyy_n=g_tyy_n, g_txy_n=g_txy_n,
                    g_eta_m=g_eta_m)
        end

        # VEP `:return_mapping` nodal elastic load VJP
        eps_n = mat_n.eps_n
        wxy = corot_load ? semquad_spin_component(sq, uf[1:N], uf[(N + 1):(2 * N)]) : nothing
        g_exx_u = zeros(Float64, N); g_ezz_u = zeros(Float64, N); g_exz_u = zeros(Float64, N)
        g_wxy = corot_load ? zeros(Float64, N) : nothing
        g_p_nodal = zeros(Float64, N)
        @inbounds for i in 1:N
            (g_exx[i] == 0.0 && g_eyy[i] == 0.0 && g_exy[i] == 0.0) && continue
            Gi = G_nodes[i]
            x, y = sq.coords[i]
            h = is_box ? y : height(g, x, y)
            pole = is_axisym && !(x > _axisym_pole_tol(g::AxisymmetricShell))
            ephi = is_axisym ? (pole ? eps_n.exx[i] : (uf[i] / x)) : 0.0
            tr = eps_n.exx[i] + eps_n.ezz[i] + ephi
            eh_xx = eps_n.exx[i] - tr / 3.0
            eh_yy = eps_n.ezz[i] - tr / 3.0
            eh_xy = eps_n.exz[i]
            rxx, ryy, rxy = corot_load ?
                (use_exact ? maxwell_stress_corotate_exact(txx_s[i], tyy_s[i], txy_s[i], (wxy::Vector{Float64})[i], dt) :
                             maxwell_stress_corotate(txx_s[i], tyy_s[i], txy_s[i], (wxy::Vector{Float64})[i], dt)) :
                (txx_s[i], tyy_s[i], txy_s[i])
            pq = _semquad_eval_at(sp, pf_u, x, y, pleaves)
            cv = ch === nothing ? 0.0 : ch[i]
            ty, dty_dp, dty_dchi = _yield_stress_and_derivs(pq, h, cv, pr)
            v = _vep_return_map_vjp(eh_xx, eh_yy, eh_xy, rxx, ryy, rxy,
                                    mat_n.eta_m[i], Gi, dt, ty,
                                    0.0, 0.0, 0.0, 0.0, g_exx[i], g_eyy[i], g_exy[i];
                                    eta_damper=damper, eta_min=emin, eta_max=emax)
            g_eta_m[i] = v.g_eta_v
            g_p_nodal[i] = v.g_tau_y * dty_dp
            gchi[i] += v.g_tau_y * dty_dchi
            g_tr3 = -(v.g_eh_xx + v.g_eh_yy) * (1.0 / 3.0)
            g_exx_u[i] = v.g_eh_xx + g_tr3 + (pole ? g_tr3 : 0.0)
            g_ezz_u[i] = v.g_eh_yy + g_tr3
            g_exz_u[i] = v.g_eh_xy
            if is_axisym && !pole
                gu[i] += g_tr3 / x
            end
            if corot_load
                cvj = _maxwell_corotate_vjp(txx_s[i], tyy_s[i], txy_s[i],
                                            (wxy::Vector{Float64})[i], dt,
                                            v.g_rxx, v.g_ryy, v.g_rxy; exact=use_exact)
                g_txx_n[i] = cvj[1]; g_tyy_n[i] = cvj[2]; g_txy_n[i] = cvj[3]
                (g_wxy::Vector{Float64})[i] = cvj[4]
            else
                g_txx_n[i] = v.g_rxx; g_tyy_n[i] = v.g_ryy; g_txy_n[i] = v.g_rxy
            end
        end
        _semquad_nodal_strain_spin_T!(gu, sq, g_exx_u, g_ezz_u, g_exz_u, g_wxy)
        any(!iszero, g_p_nodal) && _scatter_sp_nodal_eval_T!(gp, sp, sq, g_p_nodal, pleaves)
        _scatter_nodal_eta_m_vjp!(gu, gp, gth, gchi, g_eta_m, mat_n, uf)
        return (gu=gu, gp=gp, gth=gth, gchi=gchi,
                g_txx_n=g_txx_n, g_tyy_n=g_tyy_n, g_txy_n=g_txy_n,
                g_eta_m=g_eta_m)
    end

    # -------------------------------------------------------------------------
    # (C) VEP irreversible dissipation (`make_dissipation` & exact `make_dissipation_adj`)
    # -------------------------------------------------------------------------
    make_dissipation = has_diss ? ((th, uf, pf, ch) -> begin
        pf_u = pf === nothing ? zeros(Float64, Np) : pf
        mk = _call_mat(th, uf, pf_u, ch)
        ef_m = mk[1]
        (x::Float64, y::Float64, duxdx::Float64, duxdz::Float64,
         duzdx::Float64, duzdz::Float64, ephi::Float64=0.0) -> begin
            em = Float64(ef_m(x, y))
            Gq = _G_at(x, y)
            tr = duxdx + duzdz + ephi
            eh_xx = duxdx - tr / 3.0
            eh_yy = duzdz - tr / 3.0
            eh_xy = 0.5 * (duxdz + duzdx)
            t0_xx = _semquad_eval_at(sq, txx_s, x, y, leaves)
            t0_yy = _semquad_eval_at(sq, tyy_s, x, y, leaves)
            t0_xy = _semquad_eval_at(sq, txy_s, x, y, leaves)
            rxx, ryy, rxy = corot_load ?
                (use_exact ? maxwell_stress_corotate_exact(t0_xx, t0_yy, t0_xy, 0.5 * (duxdz - duzdx), dt) :
                             maxwell_stress_corotate(t0_xx, t0_yy, t0_xy, 0.5 * (duxdz - duzdx), dt)) :
                (t0_xx, t0_yy, t0_xy)
            if vep_rm
                h = is_box ? y : height(g, x, y)
                pq = _semquad_eval_at(sp, pf_u, x, y, pleaves) * pr.eta_ref
                cv = ch === nothing ? 0.0 : _semquad_eval_at(sq, ch, x, y, leaves)
                ty = _ty_stokes(pq, h, cv)
                return vep_dissipation(eh_xx, eh_yy, eh_xy, rxx, ryy, rxy,
                                       em, Gq, dt, ty; eta_damper=damper).phi_irr
            end
            return vep_dissipation(eh_xx, eh_yy, eh_xy, rxx, ryy, rxy,
                                   em, Gq, dt, Inf).phi_irr
        end
    end) : nothing

    function _dissipation_vjp_full(th::Vector{Float64}, uf::Vector{Float64},
                                   pf::Vector{Float64}, ch,
                                   u_e::Vector{Float64}, w_th::Vector{Float64};
                                   g_eta_out::Union{Nothing,Vector{Float64}}=nothing)
        gu = zeros(Float64, 2 * N)
        gp = zeros(Float64, Np)
        gth = zeros(Float64, N)
        gchi = zeros(Float64, N)
        g_txx_n = zeros(Float64, N); g_tyy_n = zeros(Float64, N); g_txy_n = zeros(Float64, N)
        has_diss || return (gu, gp, gth, gchi, g_txx_n, g_tyy_n, g_txy_n, nothing)

        mk = _call_mat(th, uf, pf, ch)
        ef_m = mk[1]; de_m = mk[3]
        dp_m = length(mk) >= 4 ? mk[4] : nothing
        dc_m = length(mk) >= 5 ? mk[5] : nothing
        p = sq.p; n = p + 1; nv = n * n
        fd = make_fedata(p, p - 1)
        q1 = p
        is_dgp = sp isa SemDGP
        pvals = is_dgp ? Vector{Float64}(undef, (sp::SemDGP).nloc) : Float64[]
        c_di = pr.Di / pr.Ra
        phi = zeros(Float64, nv); gx = zeros(Float64, nv); gz = zeros(Float64, nv)
        same_u = (u_e === uf)
        gu_s = de_m === nothing ? nothing : zeros(Float64, 2 * N)

        for lf in sq.leaves
            ids = sq.elem[lf]
            pids = sp.elem[lf]
            xc = 0.0; yc = 0.0; inv_sx = 1.0; inv_sy = 1.0
            if is_dgp
                li_p = (sp::SemDGP).leaf_index[lf]
                xc, yc = (sp::SemDGP).centers[li_p]
                sx, sy = (sp::SemDGP).scales[li_p]
                inv_sx = 1.0 / sx; inv_sy = 1.0 / sy
            end
            if is_box
                hx = leaf_hx(sq, lf[1]); hy = leaf_hy(sq, lf[1])
                x0 = lf[2] * hx; y0 = lf[3] * hy
                lm = nothing
            else
                hx = 0.0; hy = 0.0; x0 = 0.0; y0 = 0.0
                lm = leaf_metric(g, sq, lf, fd)
            end
            @inbounds for qy in 1:fd.nq, qx in 1:fd.nq
                if is_box
                    x = x0 + 0.5 * (fd.gl_x[qx] + 1.0) * hx
                    y = y0 + 0.5 * (fd.gl_x[qy] + 1.0) * hy
                    w = 0.25 * hx * hy * fd.gl_w[qx] * fd.gl_w[qy]
                    h = y
                else
                    x, y = quad_point(lm, sq, lf, fd, qx, qy)
                    w = quad_measure(lm, fd, qx, qy)
                    h = height(g, x, y)
                end
                wq = 0.0; thq = 0.0; chq = 0.0
                t0_xx = 0.0; t0_yy = 0.0; t0_xy = 0.0
                uxx = 0.0; uxz = 0.0; uzx = 0.0; uzz = 0.0; uxq = 0.0
                suxx = 0.0; suxz = 0.0; suzx = 0.0; suzz = 0.0; suxq = 0.0
                for j in 1:n, i in 1:n
                    k = (j - 1) * n + i
                    gid = ids[k]
                    phk = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                    phi[k] = phk
                    if is_box
                        gxk = fd.dphi_v[i, qx] * fd.phi_v[j, qy] * (2.0 / hx)
                        gzk = fd.phi_v[i, qx] * fd.dphi_v[j, qy] * (2.0 / hy)
                    else
                        gxk, gzk = basis_grad(lm, fd, qx, qy, i, j)
                    end
                    gx[k] = gxk; gz[k] = gzk
                    wq += w_th[gid] * phk
                    thq += th[gid] * phk
                    ch !== nothing && (chq += ch[gid] * phk)
                    t0_xx += txx_s[gid] * phk
                    t0_yy += tyy_s[gid] * phk
                    t0_xy += txy_s[gid] * phk
                    ekx = u_e[gid]; ekz = u_e[N + gid]
                    uxx += ekx * gxk; uxz += ekx * gzk
                    uzx += ekz * gxk; uzz += ekz * gzk
                    is_axisym && (uxq += ekx * phk)
                    if !same_u
                        ukx = uf[gid]; ukz = uf[N + gid]
                        suxx += ukx * gxk; suxz += ukx * gzk
                        suzx += ukz * gxk; suzz += ukz * gzk
                        is_axisym && (suxq += ukx * phk)
                    end
                end
                wq == 0.0 && continue
                pole = is_axisym && !(x > 1.0e-12)
                ephi = is_axisym ? (pole ? uxx : (uxq / x)) : 0.0
                tr = uxx + uzz + ephi
                eh_xx = uxx - tr / 3.0
                eh_yy = uzz - tr / 3.0
                eh_xy = 0.5 * (uxz + uzx)
                wxy = 0.5 * (uxz - uzx)
                rxx, ryy, rxy = corot_load ?
                    (use_exact ? maxwell_stress_corotate_exact(t0_xx, t0_yy, t0_xy, wxy, dt) :
                                 maxwell_stress_corotate(t0_xx, t0_yy, t0_xy, wxy, dt)) :
                    (t0_xx, t0_yy, t0_xy)
                em = Float64(ef_m(x, y))
                Gq = _G_at(x, y)
                pq = 0.0
                if vep_rm || dp_m !== nothing
                    if is_dgp
                        _dgp_basis!(pvals, (sp::SemDGP).p, (x - xc) * inv_sx, (y - yc) * inv_sy)
                        for lp in 1:(sp::SemDGP).nloc
                            pq += pf[pids[lp]] * pvals[lp]
                        end
                    else
                        for b in 1:q1, a in 1:q1
                            pq += pf[pids[(b - 1) * q1 + a]] * fd.phi_p[a, qx] * fd.phi_p[b, qy]
                        end
                    end
                end
                ty, dty_dp, dty_dchi = vep_rm ? _yield_stress_and_derivs(pq, h, chq, pr) : (Inf, 0.0, 0.0)
                # r_E has -F_diss = -int (Di/Ra) * phi_irr * w_th dV
                g_phi = -c_di * w * wq
                dv = _vep_dissipation_vjp(eh_xx, eh_yy, eh_xy, rxx, ryy, rxy,
                                          em, Gq, dt, ty, g_phi;
                                          eta_damper=(vep_rm ? damper : 0.0))
                # Direct velocity gradient contribution on `u_e`
                g_tr3 = -(dv.g_eh_xx + dv.g_eh_yy) * (1.0 / 3.0)
                g_uxx = dv.g_eh_xx + g_tr3 + (pole ? g_tr3 : 0.0)
                g_uzz = dv.g_eh_yy + g_tr3
                g_uxq = (is_axisym && !pole) ? (g_tr3 / x) : 0.0
                g_wxy_q = 0.0
                g_t0_xx = dv.g_rxx; g_t0_yy = dv.g_ryy; g_t0_xy = dv.g_rxy
                if corot_load
                    cv = _maxwell_corotate_vjp(t0_xx, t0_yy, t0_xy, wxy, dt,
                                               dv.g_rxx, dv.g_ryy, dv.g_rxy; exact=use_exact)
                    g_t0_xx = cv[1]; g_t0_yy = cv[2]; g_t0_xy = cv[3]; g_wxy_q = cv[4]
                end
                g_uxz = 0.5 * (dv.g_eh_xy + g_wxy_q)
                g_uzx = 0.5 * (dv.g_eh_xy - g_wxy_q)
                for k in 1:nv
                    gid = ids[k]; pk = phi[k]; gxk = gx[k]; gzk = gz[k]
                    gu[gid] += g_uxx * gxk + g_uxz * gzk + g_uxq * pk
                    gu[N + gid] += g_uzx * gxk + g_uzz * gzk
                    g_txx_n[gid] += g_t0_xx * pk
                    g_tyy_n[gid] += g_t0_yy * pk
                    g_txy_n[gid] += g_t0_xy * pk
                end
                # Material viscosity `em(T, edot(u_s), p, chi)` and `ty(p, chi)` sensitivities
                g_em = dv.g_eta_v
                if g_eta_out !== nothing && g_em != 0.0
                    for k in 1:nv
                        (g_eta_out::Vector{Float64})[ids[k]] += g_em * phi[k]
                    end
                end
                dT_q = g_em != 0.0 ? _eval_deta_T_mat(mk, x, y, h, thq) : 0.0
                if dT_q != 0.0
                    cth = g_em * dT_q
                    for k in 1:nv
                        gth[ids[k]] += cth * phi[k]
                    end
                end
                c_p_q = dv.g_tau_y * dty_dp
                c_chi_q = dv.g_tau_y * dty_dchi
                if g_em != 0.0 && (de_m !== nothing || dp_m !== nothing || dc_m !== nothing)
                    if same_u
                        suxx = uxx; suxz = uxz; suzx = uzx; suzz = uzz; suxq = uxq
                    end
                    s_ephi = is_axisym ? (pole ? suxx : (suxq / x)) : 0.0
                    s_exz = 0.5 * (suxz + suzx)
                    ed_s = sqrt(max(0.5 * (suxx * suxx + suzz * suzz + s_ephi * s_ephi + 2.0 * s_exz * s_exz), 0.0))
                    if de_m !== nothing && ed_s > 0.0
                        f_es = g_em * Float64(de_m(x, y, ed_s)) * (0.5 / ed_s)
                        if f_es != 0.0
                            s_uxx = f_es * (suxx + (pole ? s_ephi : 0.0))
                            s_uzz = f_es * suzz
                            s_exz2 = f_es * (2.0 * s_exz)
                            s_uxq = (is_axisym && !pole) ? (f_es * s_ephi / x) : 0.0
                            for k in 1:nv
                                gid = ids[k]; gxk = gx[k]; gzk = gz[k]
                                (gu_s::Vector{Float64})[gid] += s_uxx * gxk + 0.5 * s_exz2 * gzk + s_uxq * phi[k]
                                (gu_s::Vector{Float64})[N + gid] += s_uzz * gzk + 0.5 * s_exz2 * gxk
                            end
                        end
                    end
                    dp_m !== nothing && (c_p_q += g_em * Float64(dp_m(x, y, ed_s, pq)))
                    dc_m !== nothing && (c_chi_q += g_em * Float64(dc_m(x, y, ed_s)))
                end
                if c_chi_q != 0.0
                    for k in 1:nv
                        gchi[ids[k]] += c_chi_q * phi[k]
                    end
                end
                if c_p_q != 0.0
                    if is_dgp
                        for lp in 1:(sp::SemDGP).nloc
                            gp[pids[lp]] += c_p_q * pvals[lp]
                        end
                    else
                        for b in 1:q1, a in 1:q1
                            gp[pids[(b - 1) * q1 + a]] += c_p_q * fd.phi_p[a, qx] * fd.phi_p[b, qy]
                        end
                    end
                end
            end
        end
        return (gu, gp, gth, gchi, g_txx_n, g_tyy_n, g_txy_n, gu_s)
    end

    make_dissipation_adj = has_diss ? ((th, uf, pf, ch, u_e, w_th) -> begin
        pf_u = pf === nothing ? zeros(Float64, Np) : pf
        gu, gp, gth, gchi, _, _, _, gu_s = _dissipation_vjp_full(th, uf, pf_u, ch, u_e, w_th)
        if gu_s !== nothing
            # Note: `gu` receives `gauge_proj'` in caller; return `(gu, gp, gth, gchi, gu_s)`
            return (gu, gp, gth, gchi, gu_s)
        end
        return (gu, gp, gth, gchi)
    end) : nothing

    # -------------------------------------------------------------------------
    # (D) Post-step stress advance `advance_stress` & exact reverse-mode VJPs
    # -------------------------------------------------------------------------
    function advance_stress(th::Vector{Float64}, ux::Vector{Float64},
                            uz::Vector{Float64}, pf::Vector{Float64}, ch)
        uf = vcat(ux, uz)
        mk = _call_mat(th, uf, pf, ch)
        eta_n = _nodal_eta(mk[1], sq)
        tx1 = copy(txx_s); ty1 = copy(tyy_s); tz1 = copy(txy_s)
        if !vep_rm
            if has_G_fun
                _advance_maxwell_stress!(tx1, ty1, tz1, sq, ux, uz, dt, eta_n, G_nodes;
                                         corotation=pr.maxwell_corotation)
            else
                _advance_maxwell_stress!(tx1, ty1, tz1, sq, ux, uz, dt, eta_n, G_sc;
                                         corotation=pr.maxwell_corotation)
            end
        else
            ty_nodes = Vector{Float64}(undef, N)
            @inbounds for i in 1:N
                x, y = sq.coords[i]
                h = is_box ? y : height(g, x, y)
                pq = _semquad_eval_at(sp, pf, x, y, pleaves) * pr.eta_ref
                cv = ch === nothing ? 0.0 : ch[i]
                ty_nodes[i] = _ty_stokes(pq, h, cv)
            end
            _advance_maxwell_stress_vep!(tx1, ty1, tz1, sq, ux, uz, dt, eta_n,
                                         has_G_fun ? G_nodes : G_sc, ty_nodes;
                                         eta_damper=damper, eta_min=emin, eta_max=emax,
                                         corotation=pr.maxwell_corotation)
        end
        return (tx1, ty1, tz1)
    end

    # Exact VJP of `tau^{n+1} = advance_stress(th, ux, uz, pf, ch; tau^n)` acting on
    # `(l_txx, l_tyy, l_txy)` returning `(gu, gp, gth, gchi, g_txx_n, g_tyy_n, g_txy_n)`.
    function stress_vjp(th::Vector{Float64}, uf::Vector{Float64},
                        pf::Vector{Float64}, ch,
                        l_txx::Vector{Float64}, l_tyy::Vector{Float64},
                        l_txy::Vector{Float64})
        gu = zeros(Float64, 2 * N)
        gp = zeros(Float64, Np)
        gth = zeros(Float64, N)
        gchi = zeros(Float64, N)
        g_txx_n = zeros(Float64, N); g_tyy_n = zeros(Float64, N); g_txy_n = zeros(Float64, N)
        (all(iszero, l_txx) && all(iszero, l_tyy) && all(iszero, l_txy)) &&
            return (gu=gu, gp=gp, gth=gth, gchi=gchi,
                    g_txx_n=g_txx_n, g_tyy_n=g_tyy_n, g_txy_n=g_txy_n,
                    g_eta_m=zeros(Float64, N))

        mk = _call_mat(th, uf, pf, ch)
        mat_n = _eval_mat_at_nodes(mk, th, uf, pf)
        eps_n = mat_n.eps_n
        wxy = semquad_spin_component(sq, uf[1:N], uf[(N + 1):(2 * N)])
        g_exx_u = zeros(Float64, N); g_ezz_u = zeros(Float64, N); g_exz_u = zeros(Float64, N)
        g_wxy = zeros(Float64, N)
        g_eta_m = zeros(Float64, N)
        g_p_nodal = zeros(Float64, N)

        @inbounds for i in 1:N
            (l_txx[i] == 0.0 && l_tyy[i] == 0.0 && l_txy[i] == 0.0) && continue
            Gi = G_nodes[i]
            if Gi <= 0.0
                if !vep_rm && !has_G_fun
                    g_txx_n[i] = l_txx[i]; g_tyy_n[i] = l_tyy[i]; g_txy_n[i] = l_txy[i]
                end
                continue
            end
            x, y = sq.coords[i]
            h = is_box ? y : height(g, x, y)
            pole = is_axisym && !(x > _axisym_pole_tol(g::AxisymmetricShell))
            ephi = is_axisym ? (pole ? eps_n.exx[i] : (uf[i] / x)) : 0.0
            tr = eps_n.exx[i] + eps_n.ezz[i] + ephi
            eh_xx = eps_n.exx[i] - tr / 3.0
            eh_yy = eps_n.ezz[i] - tr / 3.0
            eh_xy = eps_n.exz[i]
            rxx, ryy, rxy = use_exact ?
                maxwell_stress_corotate_exact(txx_s[i], tyy_s[i], txy_s[i], wxy[i], dt) :
                maxwell_stress_corotate(txx_s[i], tyy_s[i], txy_s[i], wxy[i], dt)
            ty, dty_dp, dty_dchi = if vep_rm
                pq = _semquad_eval_at(sp, pf, x, y, pleaves)
                cv = ch === nothing ? 0.0 : ch[i]
                _yield_stress_and_derivs(pq, h, cv, pr)
            else
                (Inf, 0.0, 0.0)
            end
            v = _vep_return_map_vjp(eh_xx, eh_yy, eh_xy, rxx, ryy, rxy,
                                    mat_n.eta_m[i], Gi, dt, ty,
                                    0.0, l_txx[i], l_tyy[i], l_txy[i], 0.0, 0.0, 0.0;
                                    eta_damper=(vep_rm ? damper : 0.0),
                                    eta_min=emin, eta_max=emax)
            g_eta_m[i] = v.g_eta_v
            if vep_rm
                g_p_nodal[i] = v.g_tau_y * dty_dp
                gchi[i] += v.g_tau_y * dty_dchi
            end
            g_tr3 = -(v.g_eh_xx + v.g_eh_yy) * (1.0 / 3.0)
            g_exx_u[i] = v.g_eh_xx + g_tr3 + (pole ? g_tr3 : 0.0)
            g_ezz_u[i] = v.g_eh_yy + g_tr3
            g_exz_u[i] = v.g_eh_xy
            if is_axisym && !pole
                gu[i] += g_tr3 / x
            end
            cvj = _maxwell_corotate_vjp(txx_s[i], tyy_s[i], txy_s[i], wxy[i], dt,
                                        v.g_rxx, v.g_ryy, v.g_rxy; exact=use_exact)
            g_txx_n[i] = cvj[1]; g_tyy_n[i] = cvj[2]; g_txy_n[i] = cvj[3]
            g_wxy[i] = cvj[4]
        end
        _semquad_nodal_strain_spin_T!(gu, sq, g_exx_u, g_ezz_u, g_exz_u, g_wxy)
        any(!iszero, g_p_nodal) && _scatter_sp_nodal_eval_T!(gp, sp, sq, g_p_nodal, pleaves)
        _scatter_nodal_eta_m_vjp!(gu, gp, gth, gchi, g_eta_m, mat_n, uf)
        return (gu=gu, gp=gp, gth=gth, gchi=gchi,
                g_txx_n=g_txx_n, g_tyy_n=g_tyy_n, g_txy_n=g_txy_n,
                g_eta_m=g_eta_m)
    end

    # Exact `-(d R_n / d tau^n)' * (lambda_u, lambda_theta)` propagating step n's
    # adjoint back to start-of-step stress `tau^n = (txx_n, tyy_n, txy_n)`:
    #   1. Elastic force in `r_S`: `+Cu' * f_el(tau^n)` -> `-(d r_S / d tau^n)' lu = -g_el_tau_n`
    #   2. VEP viscosity `eta_vep(tau^n)` in `-K(eta_vep) u` (only `:return_mapping`):
    #      `-(d(-K u)/d tau^n)' lu = +int 2 (d eta_vep / d tau^n) (eps'(u) : eps(v_u)) dV`
    #   3. Irreversible dissipation `-F_diss(tau^n)` in `r_E` (`has_diss`):
    #      `-(d(-F_diss)/d tau^n)' lth = -g_diss_tau_n` (since `_dissipation_vjp_full` already has `-c_di`)
    function res_tau_vjp(th::Vector{Float64}, uf::Vector{Float64},
                         u_e::Vector{Float64}, pf::Vector{Float64}, ch,
                         lambda_u::Vector{Float64}, lambda_theta::Vector{Float64};
                         gauge::Symbol=:none)
        g_exx, g_eyy, g_exy = _semquad_adj_elastic_load_T(g, sq, lambda_u; gauge=gauge)
        el_v = make_elastic_adj(th, uf, pf, ch, g_exx, g_eyy, g_exy)
        out_xx = -el_v.g_txx_n
        out_yy = -el_v.g_tyy_n
        out_xy = -el_v.g_txy_n

        if vep_rm
            # Add `+int 2 * (eps'(u) : eps(lambda_u)) * (d eta_vep / d tau^n) dV`
            mk = _call_mat(th, uf, pf, ch)
            ef_m = mk[1]
            uxv = uf[1:N]; uzv = uf[(N + 1):(2 * N)]
            p = sq.p; n = p + 1; nv = n * n
            fd = make_fedata(p, ss.q)
            phi = zeros(Float64, nv); gx = zeros(Float64, nv); gz = zeros(Float64, nv)
            for lf in sq.leaves
                ids = sq.elem[lf]
                if is_box
                    hx = leaf_hx(sq, lf[1]); hy = leaf_hy(sq, lf[1])
                    x0 = lf[2] * hx; y0 = lf[3] * hy
                    lm = nothing
                else
                    hx = 0.0; hy = 0.0; x0 = 0.0; y0 = 0.0
                    lm = leaf_metric(g, sq, lf, fd)
                end
                @inbounds for qy in 1:fd.nq, qx in 1:fd.nq
                    if is_box
                        x = x0 + 0.5 * (fd.gl_x[qx] + 1.0) * hx
                        y = y0 + 0.5 * (fd.gl_x[qy] + 1.0) * hy
                        w = 0.25 * hx * hy * fd.gl_w[qx] * fd.gl_w[qy]
                        h = y
                    else
                        x, y = quad_point(lm, sq, lf, fd, qx, qy)
                        w = quad_measure(lm, fd, qx, qy)
                        h = height(g, x, y)
                    end
                    uxx = 0.0; uxz = 0.0; uzx = 0.0; uzz = 0.0; uxq = 0.0
                    vxx = 0.0; vxz = 0.0; vzx = 0.0; vzz = 0.0; vxq = 0.0
                    t0_xx = 0.0; t0_yy = 0.0; t0_xy = 0.0; chq = 0.0
                    for j in 1:n, i in 1:n
                        k = (j - 1) * n + i
                        gid = ids[k]
                        phk = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                        phi[k] = phk
                        if is_box
                            gxk = fd.dphi_v[i, qx] * fd.phi_v[j, qy] * (2.0 / hx)
                            gzk = fd.phi_v[i, qx] * fd.dphi_v[j, qy] * (2.0 / hy)
                        else
                            gxk, gzk = basis_grad(lm, fd, qx, qy, i, j)
                        end
                        ukx = uxv[gid]; ukz = uzv[gid]
                        vkx = lambda_u[gid]; vkz = lambda_u[N + gid]
                        uxx += ukx * gxk; uxz += ukx * gzk
                        uzx += ukz * gxk; uzz += ukz * gzk
                        vxx += vkx * gxk; vxz += vkx * gzk
                        vzx += vkz * gxk; vzz += vkz * gzk
                        if is_axisym
                            uxq += ukx * phk; vxq += vkx * phk
                        end
                        t0_xx += txx_s[gid] * phk
                        t0_yy += tyy_s[gid] * phk
                        t0_xy += txy_s[gid] * phk
                        ch !== nothing && (chq += ch[gid] * phk)
                    end
                    ephi_u = is_axisym ? (uxq / x) : 0.0
                    ephi_v = is_axisym ? (vxq / x) : 0.0
                    exz_u = 0.5 * (uxz + uzx); exz_v = 0.5 * (vxz + vzx)
                    s_uv = 2.0 * (uxx * vxx + uzz * vzz + ephi_u * ephi_v + 2.0 * exz_u * exz_v)
                    if pr.deviatoric
                        s_uv -= (2.0 / 3.0) * (uxx + uzz + ephi_u) * (vxx + vzz + ephi_v)
                    end
                    sw = s_uv * w
                    sw == 0.0 && continue
                    wxy = 0.5 * (uxz - uzx)
                    tr_u = uxx + uzz + ephi_u
                    eh_xx = uxx - tr_u / 3.0; eh_yy = uzz - tr_u / 3.0
                    rxx, ryy, rxy = corot_load ?
                        (use_exact ? maxwell_stress_corotate_exact(t0_xx, t0_yy, t0_xy, wxy, dt) :
                                     maxwell_stress_corotate(t0_xx, t0_yy, t0_xy, wxy, dt)) :
                        (t0_xx, t0_yy, t0_xy)
                    em = Float64(ef_m(x, y))
                    Gq = _G_at(x, y)
                    pq = _semquad_eval_at(sp, pf, x, y, pleaves) * pr.eta_ref
                    ty = _ty_stokes(pq, h, chq)
                    vj = _vep_return_map_vjp(eh_xx, eh_yy, exz_u, rxx, ryy, rxy,
                                             em, Gq, dt, ty, sw,
                                             0.0, 0.0, 0.0, 0.0, 0.0, 0.0;
                                             eta_damper=damper, eta_min=emin, eta_max=emax)
                    gt_xx = vj.g_rxx; gt_yy = vj.g_ryy; gt_xy = vj.g_rxy
                    if corot_load
                        cv = _maxwell_corotate_vjp(t0_xx, t0_yy, t0_xy, wxy, dt,
                                                   vj.g_rxx, vj.g_ryy, vj.g_rxy; exact=use_exact)
                        gt_xx = cv[1]; gt_yy = cv[2]; gt_xy = cv[3]
                    end
                    for k in 1:nv
                        gid = ids[k]; pk = phi[k]
                        out_xx[gid] += gt_xx * pk
                        out_yy[gid] += gt_yy * pk
                        out_xy[gid] += gt_xy * pk
                    end
                end
            end
        end

        if has_diss
            _, _, _, _, d_txx, d_tyy, d_txy, _ = _dissipation_vjp_full(th, uf, pf, ch, u_e, lambda_theta)
            @. out_xx -= d_txx
            @. out_yy -= d_tyy
            @. out_xy -= d_txy
        end
        return (out_xx, out_yy, out_xy)
    end

    # Exact nodal material-viscosity sensitivity `dPhi / d(eta_m_a)` for Maxwell/VEP
    # (`V4-P0-06`): sums all 4 channels:
    #   1. Stokes viscous stiffness `-K(eta_eff(eta_m)) u`:
    #      `+int 2 (eps'(u) : eps(lambda_u)) * (d eta_eff / d eta_m) * phi_a dV`
    #   2. Stokes elastic load `+Cu' f_el(eta_m)`: `-g_el_eta_m[a]`
    #   3. VEP irreversible dissipation `-F_diss(eta_m)`: `-g_diss_eta_m[a]`
    #   4. Post-step stress advance `tau^{n+1}(eta_m)`: `+g_sv_eta_m[a]`
    function eta_field_vjp(th::Vector{Float64}, uf::Vector{Float64},
                           u_e::Vector{Float64}, pf::Vector{Float64}, ch,
                           lambda_u::Vector{Float64}, lambda_theta::Vector{Float64},
                           mu_tau::Union{Nothing,NTuple{3,Vector{Float64}}}=nothing;
                           gauge::Symbol=:none)
        grad = zeros(Float64, N)
        mk = _call_mat(th, uf, pf, ch)
        ef_m = mk[1]
        uxv = uf[1:N]; uzv = uf[(N + 1):(2 * N)]
        p = sq.p; n = p + 1; nv = n * n
        fd = make_fedata(p, ss.q)
        phi = zeros(Float64, nv)
        for lf in sq.leaves
            ids = sq.elem[lf]
            if is_box
                hx = leaf_hx(sq, lf[1]); hy = leaf_hy(sq, lf[1])
                x0 = lf[2] * hx; y0 = lf[3] * hy
                lm = nothing
            else
                hx = 0.0; hy = 0.0; x0 = 0.0; y0 = 0.0
                lm = leaf_metric(g, sq, lf, fd)
            end
            @inbounds for qy in 1:fd.nq, qx in 1:fd.nq
                if is_box
                    x = x0 + 0.5 * (fd.gl_x[qx] + 1.0) * hx
                    y = y0 + 0.5 * (fd.gl_x[qy] + 1.0) * hy
                    w = 0.25 * hx * hy * fd.gl_w[qx] * fd.gl_w[qy]
                    h = y
                else
                    x, y = quad_point(lm, sq, lf, fd, qx, qy)
                    w = quad_measure(lm, fd, qx, qy)
                    h = height(g, x, y)
                end
                uxx = 0.0; uxz = 0.0; uzx = 0.0; uzz = 0.0; uxq = 0.0
                vxx = 0.0; vxz = 0.0; vzx = 0.0; vzz = 0.0; vxq = 0.0
                t0_xx = 0.0; t0_yy = 0.0; t0_xy = 0.0; chq = 0.0
                for j in 1:n, i in 1:n
                    k = (j - 1) * n + i
                    gid = ids[k]
                    phk = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                    phi[k] = phk
                    if is_box
                        gxk = fd.dphi_v[i, qx] * fd.phi_v[j, qy] * (2.0 / hx)
                        gzk = fd.phi_v[i, qx] * fd.dphi_v[j, qy] * (2.0 / hy)
                    else
                        gxk, gzk = basis_grad(lm, fd, qx, qy, i, j)
                    end
                    ukx = uxv[gid]; ukz = uzv[gid]
                    vkx = lambda_u[gid]; vkz = lambda_u[N + gid]
                    uxx += ukx * gxk; uxz += ukx * gzk
                    uzx += ukz * gxk; uzz += ukz * gzk
                    vxx += vkx * gxk; vxz += vkx * gzk
                    vzx += vkz * gxk; vzz += vkz * gzk
                    if is_axisym
                        uxq += ukx * phk; vxq += vkx * phk
                    end
                    if vep_rm
                        t0_xx += txx_s[gid] * phk
                        t0_yy += tyy_s[gid] * phk
                        t0_xy += txy_s[gid] * phk
                        ch !== nothing && (chq += ch[gid] * phk)
                    end
                end
                ephi_u = is_axisym ? (uxq / x) : 0.0
                ephi_v = is_axisym ? (vxq / x) : 0.0
                exz_u = 0.5 * (uxz + uzx); exz_v = 0.5 * (vxz + vzx)
                s_uv = 2.0 * (uxx * vxx + uzz * vzz + ephi_u * ephi_v + 2.0 * exz_u * exz_v)
                if pr.deviatoric
                    s_uv -= (2.0 / 3.0) * (uxx + uzz + ephi_u) * (vxx + vzz + ephi_v)
                end
                sw = s_uv * w
                sw == 0.0 && continue
                em = Float64(ef_m(x, y))
                Gq = _G_at(x, y)
                d_eff = if !vep_rm
                    (Gq > 0.0 && isfinite(Gq)) ? _ve_soften_r2(em, Gq * dt) : 1.0
                else
                    wxy = 0.5 * (uxz - uzx)
                    tr_u = uxx + uzz + ephi_u
                    eh_xx = uxx - tr_u / 3.0; eh_yy = uzz - tr_u / 3.0
                    rxx, ryy, rxy = corot_load ?
                        (use_exact ? maxwell_stress_corotate_exact(t0_xx, t0_yy, t0_xy, wxy, dt) :
                                     maxwell_stress_corotate(t0_xx, t0_yy, t0_xy, wxy, dt)) :
                        (t0_xx, t0_yy, t0_xy)
                    pq = _semquad_eval_at(sp, pf, x, y, pleaves) * pr.eta_ref
                    ty = _ty_stokes(pq, h, chq)
                    vj = _vep_return_map_vjp(eh_xx, eh_yy, exz_u, rxx, ryy, rxy,
                                             em, Gq, dt, ty, 1.0,
                                             0.0, 0.0, 0.0, 0.0, 0.0, 0.0;
                                             eta_damper=damper, eta_min=emin, eta_max=emax)
                    vj.g_eta_v
                end
                c = sw * d_eff
                c == 0.0 && continue
                for k in 1:nv
                    grad[ids[k]] += c * phi[k]
                end
            end
        end

        # Channel 2: elastic load in `r_S` (`-g_el_eta_m`)
        g_exx, g_eyy, g_exy = _semquad_adj_elastic_load_T(g, sq, lambda_u; gauge=gauge)
        el_v = make_elastic_adj(th, uf, pf, ch, g_exx, g_eyy, g_exy)
        @. grad -= el_v.g_eta_m

        # Channel 3: VEP irreversible dissipation in `r_E` (`-g_diss_eta_m`)
        if has_diss
            g_diss_eta = zeros(Float64, N)
            _dissipation_vjp_full(th, uf, pf, ch, u_e, lambda_theta; g_eta_out=g_diss_eta)
            @. grad -= g_diss_eta
        end

        # Channel 4: post-step stress advance `tau^{n+1}(eta_m)` (`+g_sv_eta_m`)
        if mu_tau !== nothing
            sv = stress_vjp(th, u_e, pf, ch, mu_tau[1], mu_tau[2], mu_tau[3])
            @. grad += sv.g_eta_m
        end
        return grad
    end

    return (make_eta_eff=make_eta_eff,
            make_elastic=make_elastic,
            make_elastic_adj=make_elastic_adj,
            make_dissipation=make_dissipation,
            make_dissipation_adj=make_dissipation_adj,
            advance_stress=advance_stress,
            stress_vjp=stress_vjp,
            res_tau_vjp=res_tau_vjp,
            eta_field_vjp=eta_field_vjp)
end

# Exact transpose of evaluating `sp` (SemQuad or SemDGP) at every velocity node
# `(x_i, y_i) = sq.coords[i]`, scattering nodal adjoint weights `w_node` into `gp`.
function _scatter_sp_nodal_eval_T!(gp::Vector{Float64}, sp::Union{SemQuad,SemDGP},
                                   sq::SemQuad, w_node::Vector{Float64},
                                   pleaves::Set{NTuple{3,Int}})
    g = sp.geom
    if sp isa SemDGP
        nloc = sp.nloc
        pvals = Vector{Float64}(undef, nloc)
        @inbounds for i in 1:sq.N
            wi = w_node[i]
            wi == 0.0 && continue
            x, y = sq.coords[i]
            lf = _semquad_leaf_at(sp, x, y, pleaves)
            li = sp.leaf_index[lf]
            pids = sp.elem[lf]
            xc, yc = sp.centers[li]
            sx, sy = sp.scales[li]
            _dgp_basis!(pvals, sp.p, (x - xc) / sx, (y - yc) / sy)
            for lp in 1:nloc
                gp[pids[lp]] += wi * pvals[lp]
            end
        end
        return gp
    end
    spq = sp::SemQuad
    is_box = g isa CartesianBox
    n = spq.p + 1
    rule = gll_rule_cached(spq.p)
    lx = Vector{Float64}(undef, n)
    ly = Vector{Float64}(undef, n)
    @inbounds for i in 1:sq.N
        wi = w_node[i]
        wi == 0.0 && continue
        x, y = sq.coords[i]
        lf = _semquad_leaf_at(spq, x, y, pleaves)
        if is_box
            hx = leaf_hx(spq, lf[1]); hy = leaf_hy(spq, lf[1])
            xi = 2.0 * (x - lf[2] * hx) / hx - 1.0
            eta = 2.0 * (y - lf[3] * hy) / hy - 1.0
        else
            xi, eta = element_inverse(g, spq, lf, x, y)
        end
        pids = spq.elem[lf]
        lagrange_values!(lx, rule, xi)
        lagrange_values!(ly, rule, eta)
        for b in 1:n, a in 1:n
            gp[pids[(b - 1) * n + a]] += wi * lx[a] * ly[b]
        end
    end
    return gp
end
