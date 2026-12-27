# ---------------------------------------------------------------------------
# 5. Continuous CG-SEM + Generalized Scalar Entropy Viscosity (CG-EV)
# ---------------------------------------------------------------------------

# Compute elementwise Kronbichler et al. (2012) scalar Entropy Viscosity for a
# passive/compositional scalar field C (entropy E(C) = (C - C_avg)^2).
function _comp_ev_field(sq::SemQuad, C_n::Vector{Float64},
                        C_nm1::Vector{Float64},
                        ux::Vector{Float64}, uz::Vector{Float64},
                        dt_prev::Float64, ev::Float64, ev_cmax::Float64,
                        kappa::Float64, firststep::Bool)
    nl = length(sq.leaves)
    nu_ev = zeros(Float64, nl)
    (ev <= 0.0 && ev_cmax <= 0.0) && return nu_ev
    cmin = minimum(C_n); cmax = maximum(C_n)
    cavg = 0.5 * (cmin + cmax)
    cvar = max((cmax - cavg)^2, 1.0e-30)
    g = sq.geom
    is_axisym = g isa AxisymmetricShell
    n = sq.p + 1
    fd = make_fedata(sq.p, sq.p)
    rule = gll_rule_cached(sq.p)
    d2tab = [lagrange_d2(rule, fd.gl_x[k])[3] for k in 1:fd.nq]

    @inbounds for li in 1:nl
        lf = sq.leaves[li]
        ids = sq.elem[lf]
        lm = leaf_metric(g, sq, lf, fd)
        mc = map_curvature(g, sq, lf, fd)
        umax = 0.0
        rmax = 0.0
        area = 0.0
        for qy in 1:fd.nq, qx in 1:fd.nq
            w = quad_measure(lm, fd, qx, qy)
            if is_axisym
                xq, yq = quad_point(lm, sq, lf, fd, qx, qy)
                mw = measure_weight(g, xq, yq)
                area += mw > 0.0 ? (w / mw) : 0.0
            else
                area += w
            end
            uxq = 0.0; uzq = 0.0
            cn = 0.0; cp = 0.0
            gx_n = 0.0; gz_n = 0.0
            lap_n = 0.0
            for j in 1:n, i in 1:n
                k = (j - 1) * n + i
                gid = ids[k]
                b = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                gx, gz = basis_grad(lm, fd, qx, qy, i, j)
                uxq += ux[gid] * b
                uzq += uz[gid] * b
                cn += C_n[gid] * b
                cp += C_nm1[gid] * b
                gx_n += C_n[gid] * gx
                gz_n += C_n[gid] * gz
                if kappa > 0.0
                    lp = lap_phi(mc, fd, d2tab, qx, qy, i, j)
                    lap_n += C_n[gid] * lp
                end
            end
            umax = max(umax, hypot(uxq, uzq))
            if !firststep && dt_prev > 0.0
                dCdt = (cn - cp) / dt_prev
                res = abs(dCdt + uxq * gx_n + uzq * gz_n - kappa * lap_n)
                ent_res = 2.0 * abs(cn - cavg) * res
                rmax = max(rmax, ent_res)
            end
        end
        he = sqrt(2.0 * area)
        nu_max = ev_cmax * umax * he
        if firststep || ev <= 0.0
            nu_ev[li] = nu_max
        else
            nu_e = ev * (he * he) * rmax / cvar
            nu_ev[li] = min(nu_max, nu_e)
        end
    end
    return nu_ev
end

# Shared helper: assemble scalar isotropic stiffness `int (kappa + nu_ev[li]) grad(phi_i).grad(phi_j) dV`
# on `CartesianBox` or any mapped geometry.
function _assemble_semquad_ev_stiffness(sq::SemQuad, nu_ev::Vector{Float64};
                                        kappa::Float64=0.0)
    g = sq.geom
    N = sq.N
    n = sq.p + 1
    nv = n * n
    fd = make_fedata(sq.p, max(sq.p - 1, 1))
    IK = Int[]; JK = Int[]; VK = Float64[]
    gx = Vector{Float64}(undef, nv)
    gz = Vector{Float64}(undef, nv)
    Ke = zeros(Float64, nv, nv)
    @inbounds for (li, lf) in enumerate(sq.leaves)
        k_eff = kappa + nu_ev[li]
        k_eff == 0.0 && continue
        ids = sq.elem[lf]
        lm = leaf_metric(g, sq, lf, fd)
        for qy in 1:fd.nq, qx in 1:fd.nq
            cK = quad_measure(lm, fd, qx, qy) * k_eff
            for j in 1:n, i in 1:n
                k = (j - 1) * n + i
                gx[k], gz[k] = basis_grad(lm, fd, qx, qy, i, j)
            end
            for l in 1:nv
                xl = gx[l]; zl = gz[l]
                for k in 1:nv
                    Ke[k, l] += cK * (gx[k] * xl + gz[k] * zl)
                end
            end
        end
        for l in 1:nv, k in 1:nv
            vk = Ke[k, l]
            vk != 0.0 && (push!(IK, ids[k]); push!(JK, ids[l]); push!(VK, vk))
        end
        fill!(Ke, 0.0)
    end
    return sparse(IK, JK, VK, N, N)
end

"""
    solve_semquad_composition_ev(sq, qt, C_n, C_nm1, ux, uz, dt, dt_prev,
                                 firststep; ev=0.5, ev_cmax=0.052, kappa=0.0,
                                 advection=:galerkin, clamp_bounds=(0.0, 1.0),
                                 ux_mesh=nothing, uz_mesh=nothing) -> Vector{Float64}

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
                                      uz_prev::Union{Nothing,Vector{Float64}}=nothing)
    advection in (:galerkin, :skew, :conservative) ||
        throw(ArgumentError("advection must be :galerkin, :skew, or :conservative (got :$advection)"))
    isfinite(dt) && dt > 0.0 ||
        throw(ArgumentError("dt must be finite and > 0 (got $dt)"))
    isfinite(kappa) && kappa >= 0.0 ||
        throw(ArgumentError("kappa must be finite and >= 0 (got $kappa)"))
    # Stage T3 (V2-P2-07): conservative two-mesh CG ALE path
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
                               ev, ev_cmax, kappa, firststep)
        fd = make_fedata(sq.p, max(sq.p - 1, 1))
        if use_be
            a_bdf = 1.0; b_bdf = 1.0; c_bdf = 0.0
        else
            w = dt / dt_prev
            a_bdf = (2.0 * w + 1.0) / (1.0 + w)
            b_bdf = 1.0 + w
            c_bdf = w * w / (1.0 + w)
        end
        M_cur = _ale_cg_mass_matrix(sq, fd; rho_fun=rho_fun)
        M_next = _ale_cg_mass_matrix(sq_next, fd; rho_fun=rho_fun)
        M_prev = sq_prev_use === nothing ? M_cur :
                 _ale_cg_mass_matrix(sq_prev_use, fd; rho_fun=rho_fun)
        K_next = _assemble_semquad_ev_stiffness(sq_next, nu_ev; kappa=kappa)
        sq_u_use = sq_u === nothing ? sq : sq_u
        sq_u_use !== sq &&
            _ale_cg_check_compat(sq, sq_u_use, "solve_semquad_composition_ev: sq_u")
        Cmat = _ale_cg_advection(sq, sq_next, qt, ux, uz, dt, advection,
                                 M_next, M_cur;
                                 sq_prev=sq_prev_use, M_prev=M_prev,
                                 sq_u=sq_u_use,
                                 a_bdf=a_bdf, c_bdf=c_bdf,
                                 dt_prev=dt_prev, ux_prev=ux_prev, uz_prev=uz_prev,
                                 rho_fun=rho_fun)
        cons = semquad_constraints(sq_next, qt)
        u0, Cfree, _ = _affine_constraint(N, cons, Dict{Int,Float64}())
        A = (a_bdf / dt) * M_next + K_next + Cmat
        rhs = (b_bdf / dt) * (M_cur * C_n) -
              (c_bdf != 0.0 ? (c_bdf / dt) * (M_prev * C_nm1) : zeros(Float64, N))
        Ar = Cfree' * A * Cfree
        br = Cfree' * (rhs - A * u0)
        C_new = u0 + Cfree * (Ar \ br)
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
                           kappa, firststep)

    g = sq.geom
    is_axisym = g isa AxisymmetricShell
    N = sq.N
    n = sq.p + 1
    nv = n * n
    fd = make_fedata(sq.p, max(sq.p - 1, 1))
    IM = Int[]; JM = Int[]; VM = Float64[]
    IK = Int[]; JK = Int[]; VK = Float64[]
    IC = Int[]; JC = Int[]; VC = Float64[]
    phi = Vector{Float64}(undef, nv)
    gx = Vector{Float64}(undef, nv)
    gz = Vector{Float64}(undef, nv)
    Me = zeros(Float64, nv, nv)
    Ke = zeros(Float64, nv, nv)
    Ce = zeros(Float64, nv, nv)

    @inbounds for (li, lf) in enumerate(sq.leaves)
        ids = sq.elem[lf]
        lm = leaf_metric(g, sq, lf, fd)
        k_eff = kappa + nu_ev[li]
        for qy in 1:fd.nq, qx in 1:fd.nq
            w = quad_measure(lm, fd, qx, qy)
            uxq = 0.0; uzq = 0.0
            div_u = 0.0
            uxp = 0.0; uzp = 0.0
            for j in 1:n, i in 1:n
                k = (j - 1) * n + i
                phi[k] = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                gx[k], gz[k] = basis_grad(lm, fd, qx, qy, i, j)
                gid = ids[k]
                uxq += ux_eff[gid] * phi[k]
                uzq += uz_eff[gid] * phi[k]
                if ale_div_u
                    div_u += ux[gid] * gx[k] + uz[gid] * gz[k]
                    if is_axisym || rho_fun !== nothing
                        uxp += ux[gid] * phi[k]
                        uzp += uz[gid] * phi[k]
                    end
                end
            end
            rq = 1.0
            if rho_fun !== nothing
                xq_r, yq_r = quad_point(lm, sq, lf, fd, qx, qy)
                rq = Float64(rho_fun(xq_r, yq_r))
                if ale_div_u
                    is_axisym && (div_u += uxp / xq_r)
                    drx, dry = _rho_grad_at(rho_fun, g, xq_r, yq_r)
                    div_u += (uxp * drx + uzp * dry) / rq
                end
            elseif ale_div_u && is_axisym
                xq, _ = quad_point(lm, sq, lf, fd, qx, qy)
                div_u += uxp / xq
            end
            w_m = w * rq
            cK = w * k_eff
            for l in 1:nv
                pl = phi[l]
                xl = gx[l]; zl = gz[l]
                cx = uxq * xl + uzq * zl
                ale_div_u && (cx += adv_div_w * div_u * pl)
                for k in 1:nv
                    pk = phi[k]
                    Me[k, l] += w_m * pk * pl
                    Ke[k, l] += cK * (gx[k] * xl + gz[k] * zl)
                    Ce[k, l] += w_m * pk * cx
                end
            end
        end
        for l in 1:nv, k in 1:nv
            vm = Me[k, l]
            vm != 0.0 && (push!(IM, ids[k]); push!(JM, ids[l]); push!(VM, vm))
            vk = Ke[k, l]
            vk != 0.0 && (push!(IK, ids[k]); push!(JK, ids[l]); push!(VK, vk))
            vc = Ce[k, l]
            vc != 0.0 && (push!(IC, ids[k]); push!(JC, ids[l]); push!(VC, vc))
        end
        fill!(Me, 0.0); fill!(Ke, 0.0); fill!(Ce, 0.0)
    end

    M = sparse(IM, JM, VM, N, N)
    K = sparse(IK, JK, VK, N, N)
    Cmat = sparse(IC, JC, VC, N, N)
    if !has_ale
        if advection === :skew
            Cmat = 0.5 * (Cmat - Cmat')
        elseif advection === :conservative
            Cmat = -Cmat'
        end
    end

    cons = semquad_constraints(sq, qt)
    u0, Cfree, _ = _affine_constraint(N, cons, Dict{Int,Float64}())
    if firststep
        A = (1.0 / dt) * M + K + Cmat
        rhs = (1.0 / dt) * (M * C_n)
    else
        w = dt / dt_prev
        a = (2.0 * w + 1.0) / (1.0 + w)
        b = 1.0 + w
        c = w * w / (1.0 + w)
        A = (a / dt) * M + K + Cmat
        rhs = (b / dt) * (M * C_n) - (c / dt) * (M * C_nm1)
    end
    Ar = Cfree' * A * Cfree
    br = Cfree' * (rhs - A * u0)
    C_new = u0 + Cfree * (Ar \ br)
    if clamp_bounds !== nothing
        lo = Float64(clamp_bounds[1]); hi = Float64(clamp_bounds[2])
        _enforce_hanging_c0_bounded!(C_new, sq, cons, lo, hi)
    end
    return C_new
end
