# ---------------------------------------------------------------------------
# 5. Continuous CG-SEM + Generalized Scalar Entropy Viscosity (CG-EV)
# ---------------------------------------------------------------------------

# Concrete-typed parallel leaf kernel for Kronbichler et al. (2012) scalar EV.
function _comp_ev_field_kernel!(nu_ev::Vector{Float64}, g::G,
                                sq::SemQuad, fd::FEData,
                                lm_tab::Any, mc_tab::Any, idx::Any,
                                phi_tab::Matrix{Float64},
                                dxi_tab::Matrix{Float64},
                                deta_tab::Matrix{Float64},
                                d2tab::Vector{Vector{Float64}},
                                C_n::Vector{Float64}, C_nm1::Vector{Float64},
                                ux::Vector{Float64}, uz::Vector{Float64},
                                dt_prev::Float64, ev::Float64, ev_cmax::Float64,
                                kappa::Float64, firststep::Bool,
                                cavg::Float64, cvar::Float64,
                                nt::Int) where {G<:AbstractGeometry}
    nl = length(sq.leaves)
    is_box = g isa CartesianBox
    is_axisym = g isa AxisymmetricShell
    n = sq.p + 1
    nv = n * n
    nq = fd.nq
    need_res = !firststep && dt_prev > 0.0
    need_lap = need_res && kappa > 0.0
    inv_dt_prev = need_res ? (1.0 / dt_prev) : 0.0

    _par_for_chunks!(nl, nt) do _, rng
        @inbounds for li in rng
            lf = sq.leaves[li]
            ids = sq.elem[lf]
            if is_box
                hx = leaf_hx(sq, lf[1]); hy = leaf_hy(sq, lf[1])
                ihx = 2.0 / hx; ihy = 2.0 / hy
                ihx2 = ihx * ihx; ihy2 = ihy * ihy
                area = hx * hy
                lm = nothing; mc = nothing
            else
                hx = 0.0; hy = 0.0; ihx = 0.0; ihy = 0.0; ihx2 = 0.0; ihy2 = 0.0
                area = 0.0
                ii = (idx::Vector{Int})[li]
                lm = (lm_tab::Vector{MappedLeafMetric})[ii]
                mc = need_lap ? (mc_tab::Vector{MappedMapCurvature})[ii] : nothing
            end
            umax = 0.0
            rmax = 0.0
            for qy in 1:nq
                wy = fd.gl_w[qy]
                for qx in 1:nq
                    kq = (qy - 1) * nq + qx
                    if !is_box
                        lm_c = lm::MappedLeafMetric
                        w = lm_c.detJ[kq] * fd.gl_w[qx] * wy
                        if is_axisym
                            mw = measure_weight(g, lm_c.xq[kq], lm_c.yq[kq])
                            area += mw > 0.0 ? (w / mw) : 0.0
                        else
                            area += w
                        end
                        j1 = lm_c.jinv[1][kq]; j2 = lm_c.jinv[2][kq]
                        j3 = lm_c.jinv[3][kq]; j4 = lm_c.jinv[4][kq]
                    else
                        j1 = ihx; j2 = 0.0; j3 = 0.0; j4 = ihy
                    end
                    uxq = 0.0; uzq = 0.0
                    cn = 0.0; cp = 0.0
                    gx_n = 0.0; gz_n = 0.0
                    lap_n = 0.0
                    if need_lap
                        for j in 1:n
                            off = (j - 1) * n
                            for i in 1:n
                                k = off + i
                                gid = ids[k]
                                b = phi_tab[k, kq]
                                dxi = dxi_tab[k, kq]; deta = deta_tab[k, kq]
                                gx = j1 * dxi + j2 * deta
                                gz = j3 * dxi + j4 * deta
                                uxq += ux[gid] * b
                                uzq += uz[gid] * b
                                cv = C_n[gid]
                                cn += cv * b
                                cp += C_nm1[gid] * b
                                gx_n += cv * gx
                                gz_n += cv * gz
                                lp = is_box ?
                                     (d2tab[qx][i] * fd.phi_v[j, qy] * ihx2 +
                                      fd.phi_v[i, qx] * d2tab[qy][j] * ihy2) :
                                     lap_phi(mc::MappedMapCurvature, fd, d2tab, qx, qy, i, j)
                                lap_n += cv * lp
                            end
                        end
                    elseif need_res
                        for k in 1:nv
                            gid = ids[k]
                            b = phi_tab[k, kq]
                            dxi = dxi_tab[k, kq]; deta = deta_tab[k, kq]
                            gx = j1 * dxi + j2 * deta
                            gz = j3 * dxi + j4 * deta
                            uxq += ux[gid] * b
                            uzq += uz[gid] * b
                            cv = C_n[gid]
                            cn += cv * b
                            cp += C_nm1[gid] * b
                            gx_n += cv * gx
                            gz_n += cv * gz
                        end
                    else
                        for k in 1:nv
                            gid = ids[k]
                            b = phi_tab[k, kq]
                            uxq += ux[gid] * b
                            uzq += uz[gid] * b
                        end
                    end
                    spd = hypot(uxq, uzq)
                    spd > umax && (umax = spd)
                    if need_res
                        dCdt = (cn - cp) * inv_dt_prev
                        res = abs(dCdt + uxq * gx_n + uzq * gz_n - kappa * lap_n)
                        ent_res = 2.0 * abs(cn - cavg) * res
                        ent_res > rmax && (rmax = ent_res)
                    end
                end
            end
            he = sqrt(2.0 * area)
            nu_max = ev_cmax * umax * he
            if firststep
                nu_ev[li] = nu_max
            else
                nu_e = ev * (he * he) * rmax / cvar
                nu_ev[li] = min(nu_max, nu_e)
            end
        end
    end
    return nu_ev
end

# Compute elementwise Kronbichler et al. (2012) scalar Entropy Viscosity for a
# passive/compositional scalar field C (entropy E(C) = (C - C_avg)^2).
function _comp_ev_field(sq::SemQuad, C_n::Vector{Float64},
                        C_nm1::Vector{Float64},
                        ux::Vector{Float64}, uz::Vector{Float64},
                        dt_prev::Float64, ev::Float64, ev_cmax::Float64,
                        kappa::Float64, firststep::Bool;
                        nthreads::Int=1)
    nl = length(sq.leaves)
    nu_ev = zeros(Float64, nl)
    (ev <= 0.0 || ev_cmax <= 0.0) && return nu_ev
    cmin = minimum(C_n); cmax = maximum(C_n)
    cavg = 0.5 * (cmin + cmax)
    cvar = max((cmax - cavg)^2, 1.0e-30)
    g = sq.geom
    fd = make_fedata(sq.p, sq.p)
    nt = _par_thread_count(nthreads, nl)
    need_lap = !firststep && dt_prev > 0.0 && kappa > 0.0
    d2tab = need_lap ? [lagrange_d2(gll_rule_cached(sq.p), fd.gl_x[k])[3] for k in 1:fd.nq] :
                       Vector{Vector{Float64}}()
    phi_tab, dxi_tab, deta_tab = _ale_cg_basis_tables(sq.p, fd)
    if g isa CartesianBox
        lm_tab = nothing; mc_tab = nothing; idx = nothing
    else
        tab = _geom_cache(g, sq, fd)
        lm_tab = _ensure_leaf_metrics!(tab; nthreads=nt)::Vector{MappedLeafMetric}
        mc_tab = need_lap ? _ensure_map_curvatures!(tab; nthreads=nt)::Vector{MappedMapCurvature} : nothing
        idx = Int[tab.index[lf] for lf in sq.leaves]
    end
    return _comp_ev_field_kernel!(nu_ev, g, sq, fd, lm_tab, mc_tab, idx,
                                  phi_tab, dxi_tab, deta_tab, d2tab,
                                  C_n, C_nm1, ux, uz, dt_prev, ev, ev_cmax,
                                  kappa, firststep, cavg, cvar, nt)
end

# Shared helper: parallel deterministic assembly of scalar isotropic stiffness
# `int (kappa + nu_ev[li]) grad(phi_i).grad(phi_j) dV` on `CartesianBox` or any mapped geometry.
function _assemble_semquad_ev_stiffness_kernel(
        g::G, sq::SemQuad, fd::FEData,
        lm_tab::Any, idx::Any,
        dxi_tab::Matrix{Float64}, deta_tab::Matrix{Float64},
        nu_ev::Vector{Float64}, kappa::Float64,
        nt::Int) where {G<:AbstractGeometry}
    nl = length(sq.leaves)
    is_box = g isa CartesianBox
    nv = size(dxi_tab, 1)
    nq = fd.nq
    nchunks = max(1, nt)
    IKs = Vector{Vector{Int}}(undef, nchunks)
    JKs = Vector{Vector{Int}}(undef, nchunks)
    VKs = Vector{Vector{Float64}}(undef, nchunks)

    _par_for_chunks!(nl, nt) do tid, rng
        cap = length(rng) * nv * nv
        IKb = Int[]; sizehint!(IKb, cap)
        JKb = Int[]; sizehint!(JKb, cap)
        VKb = Float64[]; sizehint!(VKb, cap)
        gx = Vector{Float64}(undef, nv)
        gz = Vector{Float64}(undef, nv)
        Ke = zeros(Float64, nv, nv)
        @inbounds for li in rng
            k_eff = kappa + nu_ev[li]
            k_eff == 0.0 && continue
            lf = sq.leaves[li]
            ids = sq.elem[lf]
            if is_box
                hx = leaf_hx(sq, lf[1]); hy = leaf_hy(sq, lf[1])
                w_box = 0.25 * hx * hy
                ihx = 2.0 / hx; ihy = 2.0 / hy
                lm = nothing
            else
                w_box = 0.0; ihx = 0.0; ihy = 0.0
                lm = (lm_tab::Vector{MappedLeafMetric})[(idx::Vector{Int})[li]]
            end
            for qy in 1:nq
                wy = fd.gl_w[qy]
                for qx in 1:nq
                    kq = (qy - 1) * nq + qx
                    if is_box
                        cK = w_box * fd.gl_w[qx] * wy * k_eff
                        for k in 1:nv
                            gx[k] = dxi_tab[k, kq] * ihx
                            gz[k] = deta_tab[k, kq] * ihy
                        end
                    else
                        lm_c = lm::MappedLeafMetric
                        cK = lm_c.detJ[kq] * fd.gl_w[qx] * wy * k_eff
                        j1 = lm_c.jinv[1][kq]; j2 = lm_c.jinv[2][kq]
                        j3 = lm_c.jinv[3][kq]; j4 = lm_c.jinv[4][kq]
                        for k in 1:nv
                            dxi = dxi_tab[k, kq]; deta = deta_tab[k, kq]
                            gx[k] = j1 * dxi + j2 * deta
                            gz[k] = j3 * dxi + j4 * deta
                        end
                    end
                    for l in 1:nv
                        xl = gx[l]; zl = gz[l]
                        for k in 1:nv
                            Ke[k, l] += cK * (gx[k] * xl + gz[k] * zl)
                        end
                    end
                end
            end
            for l in 1:nv, k in 1:nv
                vk = Ke[k, l]
                vk != 0.0 && (push!(IKb, ids[k]); push!(JKb, ids[l]); push!(VKb, vk))
            end
            fill!(Ke, 0.0)
        end
        IKs[tid] = IKb; JKs[tid] = JKb; VKs[tid] = VKb
    end
    return _ale_cg_merge_sparse(IKs, JKs, VKs, sq.N)
end

function _assemble_semquad_ev_stiffness(sq::SemQuad, nu_ev::Vector{Float64};
                                        kappa::Float64=0.0, nthreads::Int=1)
    g = sq.geom
    nl = length(sq.leaves)
    fd = make_fedata(sq.p, max(sq.p - 1, 1))
    nt = _par_thread_count(nthreads, nl)
    _, dxi_tab, deta_tab = _ale_cg_basis_tables(sq.p, fd)
    if g isa CartesianBox
        lm_tab = nothing; idx = nothing
    else
        tab = _geom_cache(g, sq, fd)
        lm_tab = _ensure_leaf_metrics!(tab; nthreads=nt)::Vector{MappedLeafMetric}
        idx = Int[tab.index[lf] for lf in sq.leaves]
    end
    return _assemble_semquad_ev_stiffness_kernel(g, sq, fd, lm_tab, idx,
                                                 dxi_tab, deta_tab, nu_ev, kappa, nt)
end

# Fused parallel single-sparse non-ALE assembly of `A = ca*M + K + C` and
# `rhs = M * (cb*C_n - cc*C_nm1)` (0-ULP deterministic across thread counts).
function _comp_ev_fused_non_ale_kernel(
        g::G, sq::SemQuad, fd::FEData,
        lm_tab::Any, idx::Any,
        phi_tab::Matrix{Float64}, dxi_tab::Matrix{Float64}, deta_tab::Matrix{Float64},
        nu_ev::Vector{Float64}, kappa::Float64,
        ux::Vector{Float64}, uz::Vector{Float64},
        ux_eff::Vector{Float64}, uz_eff::Vector{Float64},
        c_rhs_src::Vector{Float64},
        ca::Float64, advection::Symbol,
        has_ale::Bool, ale_div_u::Bool, adv_div_w::Float64,
        rho_fun::R, nt::Int) where {G<:AbstractGeometry,R}
    nl = length(sq.leaves)
    is_box = g isa CartesianBox
    is_axisym = g isa AxisymmetricShell
    nv = size(phi_tab, 1)
    nq = fd.nq
    has_rho = rho_fun !== nothing
    nchunks = max(1, nt)
    IAs = Vector{Vector{Int}}(undef, nchunks)
    JAs = Vector{Vector{Int}}(undef, nchunks)
    VAs = Vector{Vector{Float64}}(undef, nchunks)
    el_rhs = Matrix{Float64}(undef, nv, nl)

    _par_for_chunks!(nl, nt) do tid, rng
        cap = length(rng) * nv * nv
        IAb = Int[]; sizehint!(IAb, cap)
        JAb = Int[]; sizehint!(JAb, cap)
        VAb = Float64[]; sizehint!(VAb, cap)
        gx = Vector{Float64}(undef, nv)
        gz = Vector{Float64}(undef, nv)
        Ae = zeros(Float64, nv, nv)
        @inbounds for li in rng
            lf = sq.leaves[li]
            ids = sq.elem[lf]
            k_eff = kappa + nu_ev[li]
            for k in 1:nv
                el_rhs[k, li] = 0.0
            end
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
            for qy in 1:nq
                wy = fd.gl_w[qy]
                for qx in 1:nq
                    kq = (qy - 1) * nq + qx
                    if is_box
                        w = w_box * fd.gl_w[qx] * wy
                        for k in 1:nv
                            gx[k] = dxi_tab[k, kq] * ihx
                            gz[k] = deta_tab[k, kq] * ihy
                        end
                    else
                        lm_c = lm::MappedLeafMetric
                        w = lm_c.detJ[kq] * fd.gl_w[qx] * wy
                        j1 = lm_c.jinv[1][kq]; j2 = lm_c.jinv[2][kq]
                        j3 = lm_c.jinv[3][kq]; j4 = lm_c.jinv[4][kq]
                        for k in 1:nv
                            dxi = dxi_tab[k, kq]; deta = deta_tab[k, kq]
                            gx[k] = j1 * dxi + j2 * deta
                            gz[k] = j3 * dxi + j4 * deta
                        end
                    end
                    uxq = 0.0; uzq = 0.0
                    div_u = 0.0
                    uxp = 0.0; uzp = 0.0
                    cr_q = 0.0
                    for k in 1:nv
                        pk = phi_tab[k, kq]
                        gid = ids[k]
                        uxq += ux_eff[gid] * pk
                        uzq += uz_eff[gid] * pk
                        cr_q += c_rhs_src[gid] * pk
                        if ale_div_u
                            div_u += ux[gid] * gx[k] + uz[gid] * gz[k]
                            if is_axisym || has_rho
                                uxp += ux[gid] * pk
                                uzp += uz[gid] * pk
                            end
                        end
                    end
                    rq = 1.0
                    if has_rho
                        if is_box
                            xq_r = x0 + 0.5 * (fd.gl_x[qx] + 1.0) * hx
                            yq_r = y0 + 0.5 * (fd.gl_x[qy] + 1.0) * hy
                        else
                            lm_c = lm::MappedLeafMetric
                            xq_r = lm_c.xq[kq]; yq_r = lm_c.yq[kq]
                        end
                        rq = Float64(rho_fun(xq_r, yq_r))
                        if ale_div_u
                            is_axisym && (div_u += uxp / xq_r)
                            drx, dry = _rho_grad_at(rho_fun, g, xq_r, yq_r)
                            div_u += (uxp * drx + uzp * dry) / rq
                        end
                    elseif ale_div_u && is_axisym
                        xq = (lm::MappedLeafMetric).xq[kq]
                        div_u += uxp / xq
                    end
                    w_m = w * rq
                    cM = ca * w_m
                    cK = w * k_eff
                    wr = w_m * cr_q
                    for k in 1:nv
                        el_rhs[k, li] += wr * phi_tab[k, kq]
                    end
                    if has_ale || advection === :galerkin
                        for l in 1:nv
                            pl = phi_tab[l, kq]
                            xl = gx[l]; zl = gz[l]
                            cx = uxq * xl + uzq * zl
                            ale_div_u && (cx += adv_div_w * div_u * pl)
                            cm_pl = cM * pl
                            wm_cx = w_m * cx
                            for k in 1:nv
                                pk = phi_tab[k, kq]
                                Ae[k, l] += cm_pl * pk + cK * (gx[k] * xl + gz[k] * zl) + wm_cx * pk
                            end
                        end
                    elseif advection === :conservative
                        # Equivalent to `-C_gal'` on closed/insulating domain
                        for l in 1:nv
                            pl = phi_tab[l, kq]
                            xl = gx[l]; zl = gz[l]
                            cm_pl = cM * pl
                            wm_pl = w_m * pl
                            for k in 1:nv
                                pk = phi_tab[k, kq]
                                c_con = -(uxq * gx[k] + uzq * gz[k])
                                Ae[k, l] += cm_pl * pk + cK * (gx[k] * xl + gz[k] * zl) + wm_pl * c_con
                            end
                        end
                    else
                        # `:skew` = `0.5 * (C_gal - C_gal')`
                        for l in 1:nv
                            pl = phi_tab[l, kq]
                            xl = gx[l]; zl = gz[l]
                            cm_pl = cM * pl
                            adv_l = uxq * xl + uzq * zl
                            for k in 1:nv
                                pk = phi_tab[k, kq]
                                adv_k = uxq * gx[k] + uzq * gz[k]
                                Ae[k, l] += cm_pl * pk + cK * (gx[k] * xl + gz[k] * zl) +
                                            0.5 * w_m * (pk * adv_l - adv_k * pl)
                            end
                        end
                    end
                end
            end
            for l in 1:nv, k in 1:nv
                va = Ae[k, l]
                va != 0.0 && (push!(IAb, ids[k]); push!(JAb, ids[l]); push!(VAb, va))
            end
            fill!(Ae, 0.0)
        end
        IAs[tid] = IAb; JAs[tid] = JAb; VAs[tid] = VAb
    end
    A = _ale_cg_merge_sparse(IAs, JAs, VAs, sq.N)
    rhs = zeros(Float64, sq.N)
    @inbounds for li in 1:nl
        ids = sq.elem[sq.leaves[li]]
        for k in 1:nv
            rhs[ids[k]] += el_rhs[k, li]
        end
    end
    return A, rhs
end

"""
    solve_semquad_composition_ev(sq, qt, C_n, C_nm1, ux, uz, dt, dt_prev,
                                 firststep; ev=0.5, ev_cmax=0.052, kappa=0.0,
                                 advection=:galerkin, clamp_bounds=(0.0, 1.0),
                                 ux_mesh=nothing, uz_mesh=nothing,
                                 assemble_threads=1) -> Vector{Float64}

Advance a continuous `SemQuad` compositional field `C` over one implicit BDF2
(or backward-Euler when `firststep = true`) step solving

    dC/dt + (u - u_mesh) . grad(C) = div((kappa + nu_EV(C)) grad(C))

with homogeneous Neumann (insulating) boundary conditions, generalized
Kronbichler et al. (2012) scalar entropy viscosity `nu_EV(C)`, and optional
physical diffusivity `kappa >= 0` on both `CartesianBox` and mapped geometries.
"""
function solve_semquad_composition_ev(sq::SemQuad, qt::Quadtree,
                                      C_n::Vector{Float64},
                                      C_nm1::Vector{Float64},
                                      ux::Vector{Float64},
                                      uz::Vector{Float64},
                                      dt::Float64, dt_prev::Float64,
                                      firststep::Bool;
                                      ev::Float64=0.5,
                                      ev_cmax::Float64=0.052,
                                      kappa::Float64=0.0,
                                      advection::Symbol=:galerkin,
                                      clamp_bounds::Union{Nothing,Tuple{Real,Real}}=(0.0, 1.0),
                                      ux_mesh::Union{Nothing,Vector{Float64}}=nothing,
                                      uz_mesh::Union{Nothing,Vector{Float64}}=nothing,
                                      rho_fun::Union{Nothing,Function}=nothing,
                                      sq_next::Union{Nothing,SemQuad}=nothing,
                                      sq_prev::Union{Nothing,SemQuad}=nothing,
                                      sq_u::Union{Nothing,SemQuad}=nothing,
                                      ux_prev::Union{Nothing,Vector{Float64}}=nothing,
                                      uz_prev::Union{Nothing,Vector{Float64}}=nothing,
                                      assemble_threads::Int=1)
    advection in (:galerkin, :skew, :conservative) ||
        throw(ArgumentError("advection must be :galerkin, :skew, or :conservative (got :$advection)"))
    isfinite(dt) && dt > 0.0 ||
        throw(ArgumentError("dt must be finite and > 0 (got $dt)"))
    if !firststep && !(isfinite(dt_prev) && dt_prev > 0.0)
        throw(ArgumentError("solve_semquad_composition_ev: BDF2 with firststep=false requires finite dt_prev > 0 (got $dt_prev)"))
    end
    isfinite(kappa) && kappa >= 0.0 ||
        throw(ArgumentError("kappa must be finite and >= 0 (got $kappa)"))
    assemble_threads >= 1 ||
        throw(ArgumentError("assemble_threads must be >= 1 (got $assemble_threads)"))

    # Stage T3 (V2-P2-07) & Stage V5 (V3-P2-10): conservative two-mesh CG ALE path
    if sq_next !== nothing && !(sq.geom isa CartesianBox) && !(sq_next.geom isa CartesianBox)
        _ale_cg_check_compat(sq, sq_next, "solve_semquad_composition_ev: sq_next")
        use_be = firststep || sq_prev === nothing
        sq_prev_use = use_be ? nothing : sq_prev
        sq_prev_use !== nothing &&
            _ale_cg_check_compat(sq, sq_prev_use, "solve_semquad_composition_ev: sq_prev")
        N = sq.N
        inv_dt = 1.0 / dt
        ux_m = ux_mesh !== nothing ? ux_mesh :
               Float64[(sq_next.coords[i][1] - sq.coords[i][1]) * inv_dt for i in 1:N]
        uz_m = uz_mesh !== nothing ? uz_mesh :
               Float64[(sq_next.coords[i][2] - sq.coords[i][2]) * inv_dt for i in 1:N]
        nu_ev = _comp_ev_field(sq, C_n, C_nm1, ux .- ux_m, uz .- uz_m, dt_prev,
                               ev, ev_cmax, kappa, firststep;
                               nthreads=assemble_threads)
        fd = make_fedata(sq.p, max(sq.p - 1, 1))
        if use_be
            a_bdf = 1.0; b_bdf = 1.0; c_bdf = 0.0
        else
            w = dt / dt_prev
            a_bdf = (2.0 * w + 1.0) / (1.0 + w)
            b_bdf = 1.0 + w
            c_bdf = w * w / (1.0 + w)
        end
        sq_u_use = sq_u === nothing ? sq : sq_u
        sq_u_use !== sq &&
            _ale_cg_check_compat(sq, sq_u_use, "solve_semquad_composition_ev: sq_u")
        if advection === :conservative
            # Fused single-sparse LHS `(a_bdf/dt)*M_next + K_next + C_con` + matrix-free RHS
            dummy_M = spzeros(Float64, N, N)
            A = _ale_cg_advection(sq, sq_next, qt, ux, uz, dt, :conservative,
                                  dummy_M, dummy_M;
                                  sq_prev=sq_prev_use, M_prev=nothing,
                                  sq_u=sq_u_use,
                                  a_bdf=a_bdf, c_bdf=c_bdf,
                                  dt_prev=dt_prev, ux_prev=ux_prev, uz_prev=uz_prev,
                                  rho_fun=rho_fun,
                                  nthreads=assemble_threads,
                                  fuse_mass_scale=a_bdf / dt,
                                  fuse_diff_leaf=nu_ev,
                                  fuse_kappa=kappa)
            rhs = _ale_cg_mass_apply(sq, fd, C_n; rho_fun=rho_fun, nthreads=assemble_threads)
            rmul!(rhs, b_bdf / dt)
            if c_bdf != 0.0
                rp = _ale_cg_mass_apply(sq_prev_use === nothing ? sq : sq_prev_use,
                                        fd, C_nm1; rho_fun=rho_fun, nthreads=assemble_threads)
                axpy!(-c_bdf / dt, rp, rhs)
            end
        else
            M_cur = _ale_cg_mass_matrix(sq, fd; rho_fun=rho_fun, nthreads=assemble_threads)
            M_next = _ale_cg_mass_matrix(sq_next, fd; rho_fun=rho_fun, nthreads=assemble_threads)
            M_prev = sq_prev_use === nothing ? M_cur :
                     _ale_cg_mass_matrix(sq_prev_use, fd; rho_fun=rho_fun, nthreads=assemble_threads)
            K_next = _assemble_semquad_ev_stiffness(sq_next, nu_ev; kappa=kappa,
                                                    nthreads=assemble_threads)
            Cmat = _ale_cg_advection(sq, sq_next, qt, ux, uz, dt, advection,
                                     M_next, M_cur;
                                     sq_prev=sq_prev_use, M_prev=M_prev,
                                     sq_u=sq_u_use,
                                     a_bdf=a_bdf, c_bdf=c_bdf,
                                     dt_prev=dt_prev, ux_prev=ux_prev, uz_prev=uz_prev,
                                     rho_fun=rho_fun, nthreads=assemble_threads)
            A = (a_bdf / dt) * M_next + K_next + Cmat
            rhs = (b_bdf / dt) * (M_cur * C_n)
            if c_bdf != 0.0
                axpy!(-c_bdf / dt, M_prev * C_nm1, rhs)
            end
        end
        cons = semquad_constraints(sq_next, qt)
        if isempty(cons)
            C_new = A \ rhs
        else
            _, Cfree, _ = _affine_constraint(N, cons, Dict{Int,Float64}())
            Ar = Cfree' * A * Cfree
            br = Cfree' * rhs
            C_new = Cfree * (Ar \ br)
        end
        if clamp_bounds !== nothing
            lo = Float64(clamp_bounds[1]); hi = Float64(clamp_bounds[2])
            _enforce_hanging_c0_bounded!(C_new, sq_next, cons, lo, hi)
        end
        return C_new
    end

    has_ale = (ux_mesh !== nothing || uz_mesh !== nothing)
    adv_div_w = (advection === :skew ? 0.5 : (advection === :conservative ? 1.0 : 0.0))
    ale_div_u = has_ale && adv_div_w != 0.0
    ux_eff = ux_mesh === nothing ? ux : (ux .- ux_mesh)
    uz_eff = uz_mesh === nothing ? uz : (uz .- uz_mesh)
    nu_ev = _comp_ev_field(sq, C_n, C_nm1, ux_eff, uz_eff, dt_prev, ev, ev_cmax,
                           kappa, firststep; nthreads=assemble_threads)

    if firststep
        ca = 1.0 / dt
        c_rhs_src = ca .* C_n
    else
        w = dt / dt_prev
        ca = ((2.0 * w + 1.0) / (1.0 + w)) / dt
        cb = (1.0 + w) / dt
        cc = (w * w / (1.0 + w)) / dt
        c_rhs_src = cb .* C_n .- cc .* C_nm1
    end

    g = sq.geom
    N = sq.N
    nl = length(sq.leaves)
    fd = make_fedata(sq.p, max(sq.p - 1, 1))
    nt = _par_thread_count(assemble_threads, nl)
    phi_tab, dxi_tab, deta_tab = _ale_cg_basis_tables(sq.p, fd)
    if g isa CartesianBox
        lm_tab = nothing; idx = nothing
    else
        tab = _geom_cache(g, sq, fd)
        lm_tab = _ensure_leaf_metrics!(tab; nthreads=nt)::Vector{MappedLeafMetric}
        idx = Int[tab.index[lf] for lf in sq.leaves]
    end
    A, rhs = _comp_ev_fused_non_ale_kernel(
        g, sq, fd, lm_tab, idx, phi_tab, dxi_tab, deta_tab,
        nu_ev, kappa, ux, uz, ux_eff, uz_eff, c_rhs_src,
        ca, advection, has_ale, ale_div_u, adv_div_w, rho_fun, nt)
    if !has_ale && (advection === :conservative || advection === :skew)
        bdy_w = advection === :conservative ? 1.0 : 0.5
        B_bdy = _assemble_cg_advection_boundary_flux(
            sq, qt, ux_eff, uz_eff, fd, bdy_w; rho_fun=rho_fun)
        B_bdy === nothing || (A = A + B_bdy)
    end

    cons = semquad_constraints(sq, qt)
    if isempty(cons)
        C_new = A \ rhs
    else
        _, Cfree, _ = _affine_constraint(N, cons, Dict{Int,Float64}())
        Ar = Cfree' * A * Cfree
        br = Cfree' * rhs
        C_new = Cfree * (Ar \ br)
    end
    if clamp_bounds !== nothing
        lo = Float64(clamp_bounds[1]); hi = Float64(clamp_bounds[2])
        _enforce_hanging_c0_bounded!(C_new, sq, cons, lo, hi)
    end
    return C_new
end
