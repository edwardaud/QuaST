"""
    _semquad_step_phase_tangent_mass(sq, qt, pr, phases, theta)

Weighted mass matrix `int Ra (1 - sum_phase B dGamma/dT) phi_i phi_j` of the
phase-buoyancy derivative in `theta` (`semquad_phase_buoyancy`'s anomaly term
moves the transition with the temperature).  `nothing` for an empty phase list.
"""
function _semquad_step_phase_tangent_mass(sq::SemQuad, qt::Quadtree, pr::Params,
                                          phases::Vector{PhaseTransition},
                                          theta::Vector{Float64})
    isempty(phases) && return nothing
    leaves = Set(qt.leaves)
    g = sq.geom
    m = pr.rho_multiplier
    rs = pr.refstate
    if g isa CartesianBox
        wfun = (x, y) -> begin
            T = semquad_base_T(pr, y) +
                QuaST._semquad_eval_at(sq, theta, x, y, leaves)
            s = m === nothing ? 1.0 : m(x, y)
            rs === nothing || (s *= semquad_rho(rs, y) * semquad_alpha(rs, y))
            for pt in phases
                s -= pt.B * phase_dgamma_dT(pt, y, T)
            end
            pr.Ra * s
        end
        return assemble_semquad_pressure_mass(sq; weight=wfun)
    end
    wfun_x = (x, y) -> begin
        h = height(g, x, y)
        T = semquad_base_T(pr, g, x, y) +
            QuaST._semquad_eval_at(sq, theta, x, y, leaves)
        s = m === nothing ? 1.0 : m(x, y)
        rs === nothing || (s *= semquad_rho(rs, h) * semquad_alpha(rs, h))
        for pt in phases
            s -= pt.B * phase_dgamma_dT(pt, h, T)
        end
        pr.Ra * s * _buoyancy_up_dir(g, x, y)[1]
    end
    wfun_z = (x, y) -> begin
        h = height(g, x, y)
        T = semquad_base_T(pr, g, x, y) +
            QuaST._semquad_eval_at(sq, theta, x, y, leaves)
        s = m === nothing ? 1.0 : m(x, y)
        rs === nothing || (s *= semquad_rho(rs, h) * semquad_alpha(rs, h))
        for pt in phases
            s -= pt.B * phase_dgamma_dT(pt, h, T)
        end
        pr.Ra * s * _buoyancy_up_dir(g, x, y)[2]
    end
    return (assemble_semquad_pressure_mass(sq; weight=wfun_x),
            assemble_semquad_pressure_mass(sq; weight=wfun_z))
end

function _semquad_mapped_buoyancy_masses(sq::SemQuad, pr::Params)
    g = sq.geom
    m = pr.rho_multiplier
    rs = pr.refstate
    if rs === nothing
        wx = m === nothing ?
             ((x, y) -> _buoyancy_up_dir(g, x, y)[1]) :
             ((x, y) -> m(x, y) * _buoyancy_up_dir(g, x, y)[1])
        wz = m === nothing ?
             ((x, y) -> _buoyancy_up_dir(g, x, y)[2]) :
             ((x, y) -> m(x, y) * _buoyancy_up_dir(g, x, y)[2])
    else
        wx = (x, y) -> begin
            h = height(g, x, y)
            s = semquad_rho(rs, h) * semquad_alpha(rs, h)
            m === nothing || (s *= m(x, y))
            s * _buoyancy_up_dir(g, x, y)[1]
        end
        wz = (x, y) -> begin
            h = height(g, x, y)
            s = semquad_rho(rs, h) * semquad_alpha(rs, h)
            m === nothing || (s *= m(x, y))
            s * _buoyancy_up_dir(g, x, y)[2]
        end
    end
    return (assemble_semquad_pressure_mass(sq; weight=wx),
            assemble_semquad_pressure_mass(sq; weight=wz))
end

function _semquad_step_buoy_tangent_mass(sq::SemQuad, dbuoy_dth_fn::Function)
    g = sq.geom
    if g isa CartesianBox
        return assemble_semquad_pressure_mass(sq; weight=dbuoy_dth_fn)
    end
    wx = (x, y) -> dbuoy_dth_fn(x, y) * _buoyancy_up_dir(g, x, y)[1]
    wz = (x, y) -> dbuoy_dth_fn(x, y) * _buoyancy_up_dir(g, x, y)[2]
    return (assemble_semquad_pressure_mass(sq; weight=wx),
            assemble_semquad_pressure_mass(sq; weight=wz))
end

# Exact Fréchet derivative of the viscous shear-heating source
#   F_diss_i = int (Di/Ra) * 2 * eta(T, edot(u), p, chi) * eed(u) * phi_i dV
# in the direction `(du, dth, dp, dchi)`, where `dth`/`dp`/`dchi` may be
# `nothing` (e.g. for the lower-triangular preconditioner row `d r_E / d u`).
function _semquad_energy_dissipation_jvp(sq::SemQuad, pr::Params,
                                         ufull::Vector{Float64},
                                         du::Vector{Float64},
                                         eta_fun::Function;
                                         dth::Union{Nothing,Vector{Float64}}=nothing,
                                         dp::Union{Nothing,Vector{Float64}}=nothing,
                                         dchi::Union{Nothing,Vector{Float64}}=nothing,
                                         deta_T_fun::Union{Nothing,Function}=nothing,
                                         deta_eps_fun::Union{Nothing,Function}=nothing,
                                         dp_fun::Union{Nothing,Function}=nothing,
                                         dchi_fun::Union{Nothing,Function}=nothing,
                                         pfull::Union{Nothing,Vector{Float64}}=nothing,
                                         sp::Union{Nothing,SemQuad,SemDGP}=nothing,
                                         u_eta::Union{Nothing,Vector{Float64}}=nothing,
                                         du_eta::Union{Nothing,Vector{Float64}}=nothing,
                                         theta::Union{Nothing,Vector{Float64}}=nothing,
                                         dissipation_fun::Union{Nothing,Function}=nothing,
                                         dissipation_fun_p::Union{Nothing,Function}=nothing,
                                         dissipation_fun_m::Union{Nothing,Function}=nothing,
                                         fd_eps::Float64=0.0,
                                         include_direct_u::Bool=true)
    N = sq.N
    dF = zeros(Float64, N)
    (pr.Di > 0.0 && pr.heating_dissipation) || return dF
    p = sq.p
    n = p + 1
    nv = n * n
    fd = make_fedata(p, p - 1)
    q1 = p
    phi = zeros(Float64, nv)
    gx = zeros(Float64, nv)
    gz = zeros(Float64, nv)
    g = sq.geom
    is_box = g isa CartesianBox
    is_axisym = g isa AxisymmetricShell
    c_di = pr.Di / pr.Ra
    u_s = u_eta === nothing ? ufull : u_eta
    du_s = du_eta === nothing ? du : du_eta
    same_u = (u_s === ufull)
    same_du = (du_s === du)
    need_default_dT = (deta_T_fun === nothing && dth !== nothing &&
                       theta !== nothing &&
                       pr.eta_law !== :const && pr.eta_law !== :tosi &&
                       pr.eta_law !== :composite)
    diss_takes_ephi = is_axisym && dissipation_fun !== nothing &&
                      applicable(dissipation_fun, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    need_p = (dp_fun !== nothing && dp !== nothing && pfull !== nothing &&
              sp !== nothing)
    is_dgp = need_p && (sp isa SemDGP)
    pvals = is_dgp ? Vector{Float64}(undef, (sp::SemDGP).nloc) : Float64[]
    for lf in sq.leaves
        ids = sq.elem[lf]
        pids = need_p ? sp.elem[lf] : nothing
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
        for qy in 1:fd.nq, qx in 1:fd.nq
            if is_box
                x = x0 + 0.5 * (fd.gl_x[qx] + 1.0) * hx
                y = y0 + 0.5 * (fd.gl_x[qy] + 1.0) * hy
                w = 0.25 * hx * hy * fd.gl_w[qx] * fd.gl_w[qy]
            else
                x, y = quad_point(lm, sq, lf, fd, qx, qy)
                w = quad_measure(lm, fd, qx, qy)
            end
            duxdx = 0.0; duxdz = 0.0; duzdx = 0.0; duzdz = 0.0
            ddxdx = 0.0; ddxdz = 0.0; ddzdx = 0.0; ddzdz = 0.0
            uxq = 0.0; duxq = 0.0
            suxx = 0.0; suxz = 0.0; suzx = 0.0; suzz = 0.0; suxq = 0.0
            sdxx = 0.0; sdxz = 0.0; sdzx = 0.0; sdzz = 0.0; sdxq = 0.0
            thq = 0.0
            dthq = 0.0; dchiq = 0.0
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
                uxk = ufull[gid]; uzk = ufull[N + gid]
                duxdx += uxk * gxk; duxdz += uxk * gzk
                duzdx += uzk * gxk; duzdz += uzk * gzk
                duxk = du[gid]; duzk = du[N + gid]
                ddxdx += duxk * gxk; ddxdz += duxk * gzk
                ddzdx += duzk * gxk; ddzdz += duzk * gzk
                if is_axisym
                    uxq += uxk * phk
                    duxq += duxk * phk
                end
                if !same_u
                    suxk = u_s[gid]; suzk = u_s[N + gid]
                    suxx += suxk * gxk; suxz += suxk * gzk
                    suzx += suzk * gxk; suzz += suzk * gzk
                    is_axisym && (suxq += suxk * phk)
                end
                if !same_du
                    sdxk = du_s[gid]; sdzk = du_s[N + gid]
                    sdxx += sdxk * gxk; sdxz += sdxk * gzk
                    sdzx += sdzk * gxk; sdzz += sdzk * gzk
                    is_axisym && (sdxq += sdxk * phk)
                end
                need_default_dT && (thq += theta[gid] * phk)
                dth === nothing || (dthq += dth[gid] * phk)
                dchi === nothing || (dchiq += dchi[gid] * phk)
            end
            if dissipation_fun !== nothing
                df_p = dissipation_fun_p === nothing ? dissipation_fun : dissipation_fun_p
                df_m = dissipation_fun_m === nothing ? dissipation_fun : dissipation_fun_m
                ephi = diss_takes_ephi ? (x > 1.0e-12 ? (uxq / x) : duxdx) : 0.0
                dephi = diss_takes_ephi ? (x > 1.0e-12 ? (duxq / x) : ddxdx) : 0.0
                eps_use = fd_eps > 0.0 ? fd_eps : begin
                    gn_u = diss_takes_ephi ? hypot(duxdx, duxdz, duzdx, duzdz, ephi) :
                                             hypot(duxdx, duxdz, duzdx, duzdz)
                    gn_du = diss_takes_ephi ? hypot(ddxdx, ddxdz, ddzdx, ddzdz, dephi) :
                                              hypot(ddxdx, ddxdz, ddzdx, ddzdz)
                    gn_du == 0.0 ? 0.0 : (1.0e-7 * max(gn_u, 1.0) / gn_du)
                end
                if eps_use > 0.0
                    phi_p = diss_takes_ephi ?
                        (df_p(x, y,
                              duxdx + eps_use * ddxdx,
                              duxdz + eps_use * ddxdz,
                              duzdx + eps_use * ddzdx,
                              duzdz + eps_use * ddzdz,
                              ephi + eps_use * dephi)::Float64) :
                        (df_p(x, y,
                              duxdx + eps_use * ddxdx,
                              duxdz + eps_use * ddxdz,
                              duzdx + eps_use * ddzdx,
                              duzdz + eps_use * ddzdz)::Float64)
                    phi_m = diss_takes_ephi ?
                        (df_m(x, y,
                              duxdx - eps_use * ddxdx,
                              duxdz - eps_use * ddxdz,
                              duzdx - eps_use * ddzdx,
                              duzdz - eps_use * ddzdz,
                              ephi - eps_use * dephi)::Float64) :
                        (df_m(x, y,
                              duxdx - eps_use * ddxdx,
                              duxdz - eps_use * ddxdz,
                              duzdx - eps_use * ddzdx,
                              duzdz - eps_use * ddzdz)::Float64)
                    dsrc = c_di * ((phi_p - phi_m) / (2.0 * eps_use)) * w
                    dsrc == 0.0 && continue
                    for k in 1:nv
                        dF[ids[k]] += dsrc * phi[k]
                    end
                end
                continue
            end
            exz = 0.5 * (duxdz + duzdx)
            dexz = 0.5 * (ddxdz + ddzdx)
            ephi = is_axisym ? (uxq / x) : 0.0
            dephi = is_axisym ? (duxq / x) : 0.0
            eed = duxdx * duxdx + duzdz * duzdz + ephi * ephi + 2.0 * exz * exz
            inner_e = duxdx * ddxdx + duzdz * ddzdz + ephi * dephi + 2.0 * exz * dexz
            deed = 2.0 * inner_e
            if pr.deviatoric
                tr_u = duxdx + duzdz + ephi
                tr_du = ddxdx + ddzdz + dephi
                eed -= (1.0 / 3.0) * tr_u * tr_u
                deed -= (2.0 / 3.0) * tr_u * tr_du
            end
            eta_q = eta_fun(x, y)::Float64
            deta = 0.0
            if dth !== nothing
                if deta_T_fun !== nothing
                    deta += deta_T_fun(x, y)::Float64 * dthq
                elseif need_default_dT
                    hq = is_box ? y : height(g, x, y)
                    deta += _semquad_default_deta_T(g, pr, x, y, hq, thq) * dthq
                end
            end
            if same_u
                suxx = duxdx; suxz = duxdz; suzx = duzdx; suzz = duzdz; suxq = uxq
            end
            if same_du
                sdxx = ddxdx; sdxz = ddxdz; sdzx = ddzdx; sdzz = ddzdz; sdxq = duxq
            end
            sexz = 0.5 * (suxz + suzx)
            sephi = is_axisym ? (suxq / x) : 0.0
            edot = sqrt(max(0.5 * (suxx * suxx + suzz * suzz + sephi * sephi +
                                   2.0 * sexz * sexz), 0.0))
            if deta_eps_fun !== nothing && edot > 0.0
                sdexz = 0.5 * (sdxz + sdzx)
                sdephi = is_axisym ? (sdxq / x) : 0.0
                inner_s = suxx * sdxx + suzz * sdzz + sephi * sdephi + 2.0 * sexz * sdexz
                dedot = (0.5 * inner_s) / edot
                deta += deta_eps_fun(x, y, edot)::Float64 * dedot
            end
            if need_p
                pq = 0.0; dpq = 0.0
                if is_dgp
                    _dgp_basis!(pvals, (sp::SemDGP).p, (x - xc) * inv_sx, (y - yc) * inv_sy)
                    @inbounds for lp in 1:length(pvals)
                        pgid = pids[lp]
                        psp = pvals[lp]
                        pq += pfull[pgid] * psp
                        dpq += dp[pgid] * psp
                    end
                else
                    for b in 1:q1, a in 1:q1
                        lp = (b - 1) * q1 + a
                        psp = fd.phi_p[a, qx] * fd.phi_p[b, qy]
                        pgid = pids[lp]
                        pq += pfull[pgid] * psp
                        dpq += dp[pgid] * psp
                    end
                end
                deta += dp_fun(x, y, edot, pq)::Float64 * dpq
            end
            if dchi_fun !== nothing && dchi !== nothing
                deta += dchi_fun(x, y, edot)::Float64 * dchiq
            end
            dsrc = c_di * ((include_direct_u ? (2.0 * eta_q * deed) : 0.0) + 2.0 * deta * eed) * w
            dsrc == 0.0 && continue
            for k in 1:nv
                dF[ids[k]] += dsrc * phi[k]
            end
        end
    end
    return dF
end

"""
    semquad_step_jvp(ctx, theta, ufull, x, Mv; advection, ev, ...)

Analytic Jacobian-vector product of the per-step residual at the state that
produced `ctx` (`x = [xu; xp; xth]` in the reduced unknowns).  Exposed so that
the finite-difference check of the gate (`t_g193`) exercises exactly the matrix
the Newton uses.

The blocks are
`d r_S/d(u,p,theta) = (-Kred-Kgeo)*xu - (Bt+Kp)*xp + Cu'(Ra rho*alpha*(1 - sum B Gamma_T) Mv dtheta - K(deta_T)u)`
(the weighted `Mv` includes the phase-buoyancy derivative when `phases` is
non-empty), `d r_C = -Bs*xu`,
`d r_E = Cfree'(C(du)theta - dF(du, dp, dtheta, dchi)) + Cfree' A_E dtheta + Cfree'(latent tangent)`.

The latent tangent (`latent_implicit`) is the directional derivative of the
apparent-heat-capacity operator and the `-L Gamma_z u_z` source in the
temperature direction: see `assemble_semquad_energy_latent_jvp`.  `Mv_phase` may
be supplied by the caller (the Newton builds it once per iteration); otherwise
it is assembled here from `theta` and `ctx.phases`.
"""
# Exact linear elastic stress load `-int tau : eps(v) dV` (matching
# `assembly_var_box.jl` / `assembly_var_mapped.jl`, including AxisymmetricShell
# deviatoric hoop stress `tau_phiphi = -(tau_RR + tau_zz)`), used by
# `semquad_step_jvp` to differentiate `f_el(theta, u, p, chi)` (`V2-P0-10`).
function _semquad_elastic_load(g::AbstractGeometry, sq::SemQuad,
                               elastic::NTuple{3,Vector{Float64}})
    p = sq.p; n = p + 1; nv = n * n; nu = sq.N
    fd = make_fedata(p, max(p - 1, 1))
    fv = zeros(Float64, 2 * nu)
    phi = Vector{Float64}(undef, nv)
    gx = Vector{Float64}(undef, nv)
    gz = Vector{Float64}(undef, nv)
    txx, tyy, txy = elastic
    if g isa CartesianBox
        @inbounds for lf in sq.leaves
            hx = leaf_hx(sq, lf[1]); hy = leaf_hy(sq, lf[1])
            uids = sq.elem[lf]
            for qy in 1:fd.nq, qx in 1:fd.nq
                w = 0.25 * hx * hy * fd.gl_w[qx] * fd.gl_w[qy]
                for j in 1:n, i in 1:n
                    k = (j - 1) * n + i
                    phi[k] = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                    gx[k] = fd.dphi_v[i, qx] * fd.phi_v[j, qy] * (2.0 / hx)
                    gz[k] = fd.phi_v[i, qx] * fd.dphi_v[j, qy] * (2.0 / hy)
                end
                txx_q = 0.0; tyy_q = 0.0; txy_q = 0.0
                for k in 1:nv
                    pk = phi[k]; gk = uids[k]
                    txx_q += txx[gk] * pk
                    tyy_q += tyy[gk] * pk
                    txy_q += txy[gk] * pk
                end
                for k in 1:nv
                    gk = uids[k]
                    fv[gk] -= w * (txx_q * gx[k] + txy_q * gz[k])
                    fv[nu + gk] -= w * (tyy_q * gz[k] + txy_q * gx[k])
                end
            end
        end
    else
        is_axisym = g isa AxisymmetricShell
        phir = is_axisym ? Vector{Float64}(undef, nv) : Float64[]
        @inbounds for lf in sq.leaves
            uids = sq.elem[lf]
            lm = leaf_metric(g, sq, lf, fd)
            for qy in 1:fd.nq, qx in 1:fd.nq
                w = quad_measure(lm, fd, qx, qy)
                invR = is_axisym ? (1.0 / quad_point(lm, sq, lf, fd, qx, qy)[1]) : 0.0
                for j in 1:n, i in 1:n
                    k = (j - 1) * n + i
                    pk = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                    phi[k] = pk
                    gx[k], gz[k] = basis_grad(lm, fd, qx, qy, i, j)
                    is_axisym && (phir[k] = pk * invR)
                end
                txx_q = 0.0; tyy_q = 0.0; txy_q = 0.0
                for k in 1:nv
                    pk = phi[k]; gk = uids[k]
                    txx_q += txx[gk] * pk
                    tyy_q += tyy[gk] * pk
                    txy_q += txy[gk] * pk
                end
                if is_axisym
                    tpp_q = -(txx_q + tyy_q)
                    for k in 1:nv
                        gk = uids[k]
                        fv[gk] -= w * (txx_q * gx[k] + txy_q * gz[k] + tpp_q * phir[k])
                        fv[nu + gk] -= w * (tyy_q * gz[k] + txy_q * gx[k])
                    end
                else
                    for k in 1:nv
                        gk = uids[k]
                        fv[gk] -= w * (txx_q * gx[k] + txy_q * gz[k])
                        fv[nu + gk] -= w * (tyy_q * gz[k] + txy_q * gx[k])
                    end
                end
            end
        end
    end
    return fv
end

# Non-collinear and spin correction `int 2 * deta_corr * eps'(u) : eps(v) dV`
# for `:return_mapping` VEP Newton JVP (`V2-P0-10`).
function _semquad_jvp_ku_vep_corr(sq::SemQuad, pr::Params,
                                  ufull::Vector{Float64}, du::Vector{Float64},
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
            dxx = 0.0; dxz = 0.0; dzx = 0.0; dzz = 0.0; duxq = 0.0
            for k in 1:nv
                gk = uids[k]
                uxk = ufull[gk]; uzk = ufull[N + gk]
                duxk = du[gk]; duzk = du[N + gk]
                gxk = gx[k]; gzk = gz[k]
                uxx += uxk * gxk; uxz += uxk * gzk
                uzx += uzk * gxk; uzz += uzk * gzk
                dxx += duxk * gxk; dxz += duxk * gzk
                dzx += duzk * gxk; dzz += duzk * gzk
                if is_axisym
                    uxq += uxk * phi[k]
                    duxq += duxk * phi[k]
                end
            end
            ephi = is_axisym ? (uxq * invR) : 0.0
            dephi = is_axisym ? (duxq * invR) : 0.0
            exz = 0.5 * (uxz + uzx)
            dexz = 0.5 * (dxz + dzx)
            wxy = 0.5 * (uxz - uzx)
            dwxy = 0.5 * (dxz - dzx)
            tr_u = uxx + uzz + ephi
            tr_du = dxx + dzz + dephi
            tr3_u = tr_u * (1.0 / 3.0)
            eh_xx = uxx - tr3_u
            eh_yy = uzz - tr3_u
            dtr3 = tr_du * (1.0 / 3.0)
            deh_xx = dxx - dtr3
            deh_yy = dzz - dtr3
            ed_u = sqrt(max(0.5 * (uxx * uxx + uzz * uzz + ephi * ephi + 2.0 * exz * exz), 0.0))
            ded_sc = ed_u > 0.0 ?
                     0.5 * (uxx * dxx + uzz * dzz + ephi * dephi + 2.0 * exz * dexz) / ed_u :
                     0.0
            dc = Float64(deta_u_corr_fun(x, y, eh_xx, eh_yy, exz, wxy, ed_u, tr_u,
                                         deh_xx, deh_yy, dexz, dwxy, ded_sc, tr_du))
            dc == 0.0 && continue
            if dev
                tr3 = (uxx + uzz + ephi) * (1.0 / 3.0)
                sxx = 2.0 * dc * (uxx - tr3)
                szz = 2.0 * dc * (uzz - tr3)
                sphi = is_axisym ? (2.0 * dc * (ephi - tr3)) : 0.0
            else
                sxx = 2.0 * dc * uxx
                szz = 2.0 * dc * uzz
                sphi = is_axisym ? (2.0 * dc * ephi) : 0.0
            end
            sxz = 2.0 * dc * exz
            for k in 1:nv
                gk = uids[k]
                out[gk] += w * (sxx * gx[k] + sxz * gz[k] + (is_axisym ? sphi * phir[k] : 0.0))
                out[N + gk] += w * (szz * gz[k] + sxz * gx[k])
            end
        end
    end
    return out
end

# Exact centered directional derivative of two-mesh conservative CG ALE energy
# residual `Cfree' * (A(u)*theta - rhs(u))` w.r.t. velocity perturbation `du_e`
# (capturing shape derivatives of `M_next(u)`, `K_next(u)`, `C_ale(u)`, `F(u)`).
function _semquad_ale_two_mesh_dE_du(ctx, sq::SemQuad, pr::Params,
                                     theta::Vector{Float64},
                                     u_e::Vector{Float64},
                                     du_e::Vector{Float64},
                                     ale_hooks::_NewtonALEHooks;
                                     advection::Symbol,
                                     ev::Float64=0.0, ev_cmax::Float64=0.052,
                                     ev_alpha::Int=2, ev_timestep::Int=0,
                                     rho_cp_fun::Union{Nothing,Function}=nothing,
                                     alpha_rho_fun::Union{Nothing,Function}=nothing,
                                     assemble_threads::Int=1)
    N = sq.N
    Cfree = ctx.parts.Cfree
    ndu = norm(du_e)
    ndu == 0.0 && return zeros(Float64, size(Cfree, 2))
    eps_u = 1.0e-7 * max(norm(u_e), 1.0) / ndu
    dt_c = Float64(ctx.dt)
    dt_p = Float64(ctx.dt_prev)
    fstep = ctx.parts.firststep
    hs_c = hasproperty(ctx, :heating_scale) ? Float64(ctx.heating_scale) : 1.0
    mf_c = hasproperty(ctx, :mass_form) ? ctx.mass_form : :anelastic
    diss_c = hasproperty(ctx, :dissipation_fun) ? ctx.dissipation_fun : nothing
    ux_p = u_e[1:N] .+ eps_u .* du_e[1:N]
    uz_p = u_e[(N + 1):(2N)] .+ eps_u .* du_e[(N + 1):(2N)]
    ux_m = u_e[1:N] .- eps_u .* du_e[1:N]
    uz_m = u_e[(N + 1):(2N)] .- eps_u .* du_e[(N + 1):(2N)]
    uxm_p, uzm_p = _eval_ale_vel(ale_hooks, ux_p, uz_p)
    uxm_m, uzm_m = _eval_ale_vel(ale_hooks, ux_m, uz_m)
    sq_np = _eval_ale_next_sq(ale_hooks, ux_p, uz_p)
    sq_nm = _eval_ale_next_sq(ale_hooks, ux_m, uz_m)
    pp = solve_semquad_energy(sq, ctx.qt, pr, ctx.theta_n, ctx.theta_nm1,
                              ux_p, uz_p, dt_c, dt_p, fstep;
                              advection=advection, heating_scale=hs_c,
                              ev=ev, ev_cmax=ev_cmax, ev_alpha=ev_alpha,
                              ev_timestep=ev_timestep, eta_fun=ctx.eta_fun,
                              dissipation_fun=diss_c, phases=ctx.phases,
                              latent_theta=ctx.latent_implicit ? theta : nothing,
                              ux_mesh=uxm_p, uz_mesh=uzm_p,
                              rho_cp_fun=rho_cp_fun, alpha_rho_fun=alpha_rho_fun,
                              mass_form=mf_c, assemble_threads=assemble_threads,
                              sq_next=sq_np, sq_prev=ale_hooks.sq_prev,
                              ux_prev=ale_hooks.ux_prev, uz_prev=ale_hooks.uz_prev,
                              return_parts=true)
    pm = solve_semquad_energy(sq, ctx.qt, pr, ctx.theta_n, ctx.theta_nm1,
                              ux_m, uz_m, dt_c, dt_p, fstep;
                              advection=advection, heating_scale=hs_c,
                              ev=ev, ev_cmax=ev_cmax, ev_alpha=ev_alpha,
                              ev_timestep=ev_timestep, eta_fun=ctx.eta_fun,
                              dissipation_fun=diss_c, phases=ctx.phases,
                              latent_theta=ctx.latent_implicit ? theta : nothing,
                              ux_mesh=uxm_m, uz_mesh=uzm_m,
                              rho_cp_fun=rho_cp_fun, alpha_rho_fun=alpha_rho_fun,
                              mass_form=mf_c, assemble_threads=assemble_threads,
                              sq_next=sq_nm, sq_prev=ale_hooks.sq_prev,
                              ux_prev=ale_hooks.ux_prev, uz_prev=ale_hooks.uz_prev,
                              return_parts=true)
    if sq_np !== nothing && sq_np.geom.stamp != sq.geom.stamp
        evict_geometry_cache!(sq_np.geom.stamp)
    end
    if sq_nm !== nothing && sq_nm.geom.stamp != sq.geom.stamp
        evict_geometry_cache!(sq_nm.geom.stamp)
    end
    rp = Cfree' * (pp.A * theta - pp.rhs)
    rm = Cfree' * (pm.A * theta - pm.rhs)
    return (rp .- rm) .* (0.5 / eps_u)
end

function semquad_step_jvp(ctx, theta::Vector{Float64}, ufull::Vector{Float64},
                          x::Vector{Float64}, Mv; N::Int,
                          sq::SemQuad, q::Int, pr::Params,
                          advection::Symbol=:galerkin, ev::Float64=0.0,
                          ev_cmax::Float64=0.052, ev_alpha::Int=2,
                          ev_timestep::Int=0,
                          Kred::Union{Nothing,Any}=nothing,
                          applyKtan::Union{Nothing,Function}=nothing,
                          applyKp::Union{Nothing,Function}=nothing,
                          Mv_x::Union{Nothing,Any}=nothing,
                          Mv_phase::Union{Nothing,Any}=nothing,
                          Mv_buoy::Union{Nothing,Any}=nothing,
                          rho_cp_fun::Union{Nothing,Function}=nothing,
                          alpha_rho_fun::Union{Nothing,Function}=nothing,
                          ale_hooks::Union{Nothing,_NewtonALEHooks}=nothing,
                          assemble_threads::Int=1,
                          latent_tangent::Bool=true,
                          geo_scale::Float64=1.0)
    nf, nfp = ctx.nf, ctx.nfp
    Cu, Cp, Cfree = ctx.sys.Cu, ctx.sys.Cp, ctx.parts.Cfree
    Kred_jac = Kred === nothing ? ctx.sys.Kred : Kred
    # Drucker-Prager: the momentum residual depends on p through the yield
    # stress, so `d r_S/dp = -(Bt + Kp_red)`.  Without a plastic branch
    # `Kp_red === nothing` and the expression is the historical `Bt`.
    Bt_jac = (applyKp !== nothing || ctx.sys.Kp_red === nothing) ? ctx.sys.Bt :
             ctx.sys.Bt + ctx.sys.Kp_red
    xu = x[1:nf]
    xp = x[(nf + 1):(nf + nfp)]
    xth = x[(nf + nfp + 1):(nf + nfp + ctx.nt)]
    dth = Cfree * xth
    du = Cu * xu
    gp_ctx = hasproperty(ctx, :gauge_proj) ? ctx.gauge_proj : nothing
    u_e = hasproperty(ctx, :u_energy) ? ctx.u_energy : ufull
    du_e = gp_ctx === nothing ? du : _semquad_apply_gauge_proj(gp_ctx, du)
    dp = (pr.Di > 0.0 && pr.heating_dissipation && ctx.dp_fun !== nothing) ?
         Cp * xp : nothing
    dchi_jvp = ctx.weak ?
               ctx.partsW.Cfree * x[(nf + nfp + ctx.nt + 1):end] : nothing
    g = sq.geom
    if hasproperty(ctx, :dbuoy_dth_fn) && ctx.dbuoy_dth_fn !== nothing
        wb = Mv_buoy === nothing ?
             _semquad_step_buoy_tangent_mass(sq, ctx.dbuoy_dth_fn) : Mv_buoy
        if g isa CartesianBox
            dfull = vcat(zeros(Float64, N), wb * dth)
        else
            dfull = vcat(wb[1] * dth, wb[2] * dth)
        end
    elseif isempty(ctx.phases)
        if g isa CartesianBox
            dfull = vcat(zeros(Float64, N), pr.Ra * (Mv * dth))
        else
            mx, mz = Mv_x === nothing ? _semquad_mapped_buoyancy_masses(sq, pr) :
                     (Mv_x, Mv)
            dfull = vcat(pr.Ra * (mx * dth), pr.Ra * (mz * dth))
        end
    else
        # d(f_z)/d(theta) = Ra (rho*alpha - sum B Gamma_T): the phase anomaly
        # moves the transition with T.  This is the *weighted* mass matrix of
        # the same `Mv` the constant-buoyancy tangent uses.
        wph = Mv_phase === nothing ?
              _semquad_step_phase_tangent_mass(sq, ctx.qt, pr, ctx.phases,
                                               theta) : Mv_phase
        if g isa CartesianBox
            dfull = vcat(zeros(Float64, N), wph * dth)
        else
            dfull = vcat(wph[1] * dth, wph[2] * dth)
        end
    end
    dKu = _semquad_jvp_ku(sq, q, pr, theta, dth, ufull;
                          deta_T_fun=ctx.deta_T_fun)
    Kxu = if applyKtan !== nothing
        tmp = Vector{Float64}(undef, nf)
        applyKtan(tmp, xu)
        tmp
    else
        Kred_jac * xu
    end
    Btxp = Bt_jac * xp
    if applyKp !== nothing
        kpx = Vector{Float64}(undef, nf)
        applyKp(kpx, xp)
        Btxp .+= kpx
    end
    yS = Cu' * (dfull - dKu) - Kxu - Btxp
    if hasproperty(ctx, :make_elastic) && ctx.make_elastic !== nothing
        mk_el = ctx.make_elastic::Function
        pf_b = hasproperty(ctx, :pfull) ? ctx.pfull : nothing
        dp_el = pf_b === nothing ? nothing : (Cp * xp)
        ch_b = ctx.weak ? ctx.chi : nothing
        scale_el = max(norm(du), norm(dth),
                       dp_el === nothing ? 0.0 : norm(dp_el),
                       dchi_jvp === nothing ? 0.0 : norm(dchi_jvp))
        if scale_el > 0.0
            eps_el = 1.0e-7 * max(norm(ufull), norm(theta), 1.0) / scale_el
            el_p = mk_el(theta .+ eps_el .* dth,
                         ufull .+ eps_el .* du,
                         (pf_b === nothing || dp_el === nothing) ? pf_b : (pf_b .+ eps_el .* dp_el),
                         (ch_b === nothing || dchi_jvp === nothing) ? ch_b : (ch_b .+ eps_el .* dchi_jvp))
            el_m = mk_el(theta .- eps_el .* dth,
                         ufull .- eps_el .* du,
                         (pf_b === nothing || dp_el === nothing) ? pf_b : (pf_b .- eps_el .* dp_el),
                         (ch_b === nothing || dchi_jvp === nothing) ? ch_b : (ch_b .- eps_el .* dchi_jvp))
            inv_2e = 0.5 / eps_el
            d_el = ((el_p[1] .- el_m[1]) .* inv_2e,
                    (el_p[2] .- el_m[2]) .* inv_2e,
                    (el_p[3] .- el_m[3]) .* inv_2e)
            dfv_el = _semquad_elastic_load(g, sq, d_el)
            if hasproperty(ctx.sys, :gauge) && ctx.sys.gauge === :rotation
                ztf = 0.0; nz = 0.0
                @inbounds for (gid, pt) in enumerate(sq.coords)
                    zx = -pt[2]; zy = pt[1]
                    ztf += dfv_el[gid] * zx + dfv_el[N + gid] * zy
                    nz += zx * zx + zy * zy
                end
                if nz > 0.0
                    ap = ztf / nz
                    @inbounds for (gid, pt) in enumerate(sq.coords)
                        dfv_el[gid] -= ap * (-pt[2])
                        dfv_el[N + gid] -= ap * pt[1]
                    end
                end
            elseif hasproperty(ctx.sys, :gauge) && ctx.sys.gauge === :x_translation
                s_x = 0.0
                @inbounds for gid in 1:N
                    s_x += dfv_el[gid]
                end
                mx = s_x / N
                @inbounds for gid in 1:N
                    dfv_el[gid] -= mx
                end
            end
            yS = yS .+ Cu' * dfv_el
        end
    end
    if hasproperty(ctx, :deta_u_corr_fun) && ctx.deta_u_corr_fun !== nothing && geo_scale != 0.0
        dKu_corr = _semquad_jvp_ku_vep_corr(sq, pr, ufull, du, ctx.deta_u_corr_fun::Function)
        yS = yS .- (geo_scale .* (Cu' * dKu_corr))
    end
    yC = -ctx.sys.Bs * xu
    rho_ref = (pr.rho_ref_weight && pr.refstate !== nothing) ?
              (y -> semquad_rho(pr.refstate, y) * semquad_cp(pr.refstate, y)) : nothing
    rho_cp_eff = pr.rho_cp || pr.rho_heating
    mf_ctx = hasproperty(ctx, :mass_form) ? ctx.mass_form : :anelastic
    use_two_mesh_ale_jvp = (advection === :conservative && ale_hooks !== nothing &&
                            ale_hooks.next_sq !== nothing)
    if use_two_mesh_ale_jvp
        yE = _semquad_ale_two_mesh_dE_du(
            ctx, sq, pr, theta, u_e, du_e, ale_hooks;
            advection=advection, ev=ev, ev_cmax=ev_cmax,
            ev_alpha=ev_alpha, ev_timestep=ev_timestep,
            rho_cp_fun=rho_cp_fun, alpha_rho_fun=alpha_rho_fun,
            assemble_threads=assemble_threads) + Cfree' * (ctx.parts.A * dth)
        # `_semquad_ale_two_mesh_dE_du` already differentiates the explicit
        # velocity dependence `2 * eta_frozen * eed(u)` and mesh motion via
        # centered FD; add the constitutive shear-heating derivative
        # `d(eta)/d(theta, u, p, chi)` (or VEP `make_dissipation` closure) with
        # `include_direct_u = false` so direct `u` terms are never double-counted (`V3-P1-10`).
        if pr.Di > 0.0 && pr.heating_dissipation
            sq_diss_ale = _eval_ale_next_sq(ale_hooks, u_e[1:N], u_e[(N + 1):(2N)])
            sq_diss_use = sq_diss_ale === nothing ? sq : sq_diss_ale
            diss_c = hasproperty(ctx, :dissipation_fun) ? ctx.dissipation_fun : nothing
            dF_diss_ale = nothing
            if diss_c !== nothing
                mk_d = hasproperty(ctx, :make_dissipation) ? ctx.make_dissipation : nothing
                if mk_d !== nothing
                    dp_use = hasproperty(ctx, :pfull) && ctx.pfull !== nothing ? (Cp * xp) : nothing
                    s_dir = max(norm(du), norm(dth),
                                dp_use === nothing ? 0.0 : norm(dp_use),
                                dchi_jvp === nothing ? 0.0 : norm(dchi_jvp))
                    if s_dir > 0.0
                        s_ref = max(norm(ufull), norm(theta), 1.0)
                        eps_fd = 1.0e-7 * s_ref / s_dir
                        pf_b = hasproperty(ctx, :pfull) ? ctx.pfull : nothing
                        ch_b = ctx.weak ? ctx.chi : nothing
                        df_p = mk_d(theta .+ eps_fd .* dth,
                                    ufull .+ eps_fd .* du,
                                    (pf_b === nothing || dp_use === nothing) ? pf_b : (pf_b .+ eps_fd .* dp_use),
                                    (ch_b === nothing || dchi_jvp === nothing) ? ch_b : (ch_b .+ eps_fd .* dchi_jvp))
                        df_m = mk_d(theta .- eps_fd .* dth,
                                    ufull .- eps_fd .* du,
                                    (pf_b === nothing || dp_use === nothing) ? pf_b : (pf_b .- eps_fd .* dp_use),
                                    (ch_b === nothing || dchi_jvp === nothing) ? ch_b : (ch_b .- eps_fd .* dchi_jvp))
                        dF_diss_ale = _semquad_energy_dissipation_jvp(
                            sq_diss_use, pr, u_e, zeros(Float64, 2 * N), ctx.eta_fun;
                            dissipation_fun=diss_c,
                            dissipation_fun_p=df_p,
                            dissipation_fun_m=df_m,
                            fd_eps=eps_fd)
                    end
                end
            else
                dF_diss_ale = _semquad_energy_dissipation_jvp(
                    sq_diss_use, pr, u_e, du_e, ctx.eta_fun;
                    dth=dth, dp=dp, dchi=dchi_jvp,
                    deta_T_fun=ctx.deta_T_fun,
                    deta_eps_fun=ctx.deta_eps_fun,
                    dp_fun=ctx.dp_fun,
                    dchi_fun=ctx.dchi_fun,
                    pfull=hasproperty(ctx, :pfull) ? ctx.pfull : nothing,
                    sp=hasproperty(ctx, :sp) ? ctx.sp : nothing,
                    u_eta=ufull, du_eta=du, theta=theta,
                    include_direct_u=false)
            end
            if dF_diss_ale !== nothing
                yE = yE .- (Cfree' * dF_diss_ale)
            end
            if sq_diss_ale !== nothing && sq_diss_ale.geom.stamp != sq.geom.stamp
                evict_geometry_cache!(sq_diss_ale.geom.stamp)
            end
        end
    else
        _, _, Cd, Fdu = if ale_hooks === nothing
            assemble_semquad_energy(
                sq, ctx.qt, pr, du_e[1:N], du_e[(N + 1):(2N)];
                advection=advection, theta=ctx.theta_n,
                theta_lat=ctx.latent_implicit ? theta : nothing,
                rho_cp=rho_cp_eff,
                heating_adiabatic=pr.heating_adiabatic,
                rho_ref=rho_ref,
                rho_cp_fun=rho_cp_fun, alpha_rho_fun=alpha_rho_fun,
                mass_form=mf_ctx,
                ev=ev, ev_cmax=ev_cmax,
                ev_alpha=ev_alpha, ev_timestep=ev_timestep,
                ev_field=ctx.parts.ev_field, phases=ctx.phases,
                assemble_threads=assemble_threads)
        else
            dux_m, duz_m = _eval_ale_vel_lin(ale_hooks, u_e[1:N], u_e[(N + 1):(2N)],
                                             du_e[1:N], du_e[(N + 1):(2N)])
            assemble_semquad_energy(
                sq, ctx.qt, pr, du_e[1:N], du_e[(N + 1):(2N)];
                advection=advection, theta=ctx.theta_n,
                theta_lat=ctx.latent_implicit ? theta : nothing,
                rho_cp=rho_cp_eff,
                heating_adiabatic=pr.heating_adiabatic,
                rho_ref=rho_ref,
                rho_cp_fun=rho_cp_fun, alpha_rho_fun=alpha_rho_fun,
                ux_mesh=dux_m, uz_mesh=duz_m,
                mass_form=mf_ctx,
                ev=ev, ev_cmax=ev_cmax,
                ev_alpha=ev_alpha, ev_timestep=ev_timestep,
                ev_field=ctx.parts.ev_field, phases=ctx.phases,
                assemble_threads=assemble_threads)
        end
        # UPG-022 / V2-BUG-005: on refstate (box or mapped) or curved/affine mapped
        # geometries with H != 0, base-curvature adds a `du`-independent constant
        # offset into `Fdu` that breaks Krylov linearity (`F(0) != 0`); subtract
        # `F(0)` to isolate the exact linear directional derivative `dF/du * du`.
        if pr.refstate !== nothing || (!(sq.geom isa CartesianBox) && pr.H != 0.0) ||
           _geom_weak_base(sq.geom) ||
           pr.k_fun !== nothing || pr.H_fun !== nothing ||
           rho_cp_fun !== nothing || alpha_rho_fun !== nothing
            z0 = zeros(Float64, N)
            _, _, _, F0 = assemble_semquad_energy(
                sq, ctx.qt, pr, z0, z0;
                advection=advection, theta=ctx.theta_n,
                theta_lat=ctx.latent_implicit ? theta : nothing,
                rho_cp=rho_cp_eff,
                heating_adiabatic=pr.heating_adiabatic,
                rho_ref=rho_ref,
                rho_cp_fun=rho_cp_fun, alpha_rho_fun=alpha_rho_fun,
                ev=ev, ev_cmax=ev_cmax,
                ev_alpha=ev_alpha, ev_timestep=ev_timestep,
                ev_field=ctx.parts.ev_field, phases=ctx.phases,
                assemble_threads=assemble_threads)
            Fdu = Fdu .- F0
        end
        if pr.Di > 0.0 && pr.heating_dissipation
            diss_c = hasproperty(ctx, :dissipation_fun) ? ctx.dissipation_fun : nothing
            if diss_c !== nothing
                mk_d = hasproperty(ctx, :make_dissipation) ? ctx.make_dissipation : nothing
                dp_use = hasproperty(ctx, :pfull) && ctx.pfull !== nothing ? (Cp * xp) : nothing
                s_dir = max(norm(du), norm(dth),
                            dp_use === nothing ? 0.0 : norm(dp_use),
                            dchi_jvp === nothing ? 0.0 : norm(dchi_jvp))
                if s_dir > 0.0
                    s_ref = max(norm(ufull), norm(theta), 1.0)
                    eps_fd = 1.0e-7 * s_ref / s_dir
                    if mk_d !== nothing
                        pf_b = hasproperty(ctx, :pfull) ? ctx.pfull : nothing
                        ch_b = ctx.weak ? ctx.chi : nothing
                        df_p = mk_d(theta .+ eps_fd .* dth,
                                    ufull .+ eps_fd .* du,
                                    (pf_b === nothing || dp_use === nothing) ? pf_b : (pf_b .+ eps_fd .* dp_use),
                                    (ch_b === nothing || dchi_jvp === nothing) ? ch_b : (ch_b .+ eps_fd .* dchi_jvp))
                        df_m = mk_d(theta .- eps_fd .* dth,
                                    ufull .- eps_fd .* du,
                                    (pf_b === nothing || dp_use === nothing) ? pf_b : (pf_b .- eps_fd .* dp_use),
                                    (ch_b === nothing || dchi_jvp === nothing) ? ch_b : (ch_b .- eps_fd .* dchi_jvp))
                    else
                        df_p = diss_c
                        df_m = diss_c
                    end
                    dF_diss = _semquad_energy_dissipation_jvp(
                        sq, pr, u_e, du_e, ctx.eta_fun;
                        dissipation_fun=diss_c,
                        dissipation_fun_p=df_p,
                        dissipation_fun_m=df_m,
                        fd_eps=eps_fd)
                    Fdu = Fdu .+ dF_diss
                end
            else
                dF_diss = _semquad_energy_dissipation_jvp(
                    sq, pr, u_e, du_e, ctx.eta_fun;
                    dth=dth, dp=dp, dchi=dchi_jvp,
                    deta_T_fun=ctx.deta_T_fun,
                    deta_eps_fun=ctx.deta_eps_fun,
                    dp_fun=ctx.dp_fun,
                    dchi_fun=ctx.dchi_fun,
                    pfull=hasproperty(ctx, :pfull) ? ctx.pfull : nothing,
                    sp=hasproperty(ctx, :sp) ? ctx.sp : nothing,
                    u_eta=ufull, du_eta=du, theta=theta)
                Fdu = Fdu .+ dF_diss
            end
        end
        yE = Cfree' * (Cd * theta - Fdu) + Cfree' * (ctx.parts.A * dth)
        ev_use = ev > 0.0 ? ev : (hasproperty(ctx, :ev) ? Float64(ctx.ev) : 0.0)
        if ev_use > 0.0 && ale_hooks === nothing
            ev_cmax_use = (ev > 0.0 || !hasproperty(ctx, :ev_cmax)) ? ev_cmax : Float64(ctx.ev_cmax)
            ev_alpha_use = (ev > 0.0 || !hasproperty(ctx, :ev_alpha)) ? ev_alpha : Int(ctx.ev_alpha)
            ev_ts_use = (ev > 0.0 || !hasproperty(ctx, :ev_timestep)) ? ev_timestep : Int(ctx.ev_timestep)
            dE_ev = _semquad_ev_nu_forward_jvp(
                sq, pr, theta, ctx.theta_n, ctx.theta_nm1,
                u_e, du_e, Float64(ctx.dt), Float64(ctx.dt_prev);
                ev=ev_use, ev_cmax=ev_cmax_use, ev_alpha=ev_alpha_use,
                ev_timestep=ev_ts_use)
            yE = yE .+ (Cfree' * dE_ev)
        end
    end
    if ctx.latent_implicit && latent_tangent
        ux_m_lat = hasproperty(ctx, :ux_mesh) ? ctx.ux_mesh : nothing
        uz_m_lat = hasproperty(ctx, :uz_mesh) ? ctx.uz_mesh : nothing
        Md, Cdl, Fdl = assemble_semquad_energy_latent_jvp(
            sq, ctx.qt, pr, ctx.phases, dth, theta, u_e[1:N],
            u_e[(N + 1):(2N)]; advection=advection, rho_ref=rho_ref,
            rho_heating=pr.rho_heating, rho_cp=pr.rho_cp,
            theta_n=ctx.theta_n, rho_cp_fun=rho_cp_fun,
            ux_mesh=ux_m_lat, uz_mesh=uz_m_lat, mass_form=mf_ctx)
        ca, cb, cc = ctx.parts.ca, ctx.parts.cb, ctx.parts.cc
        yE = yE .+ Cfree' * (ca * (Md * theta) -
                             cb * (Md * ctx.theta_n) +
                             cc * (Md * ctx.theta_nm1) +
                             Cdl * theta - Fdl)
    end
    if ctx.weak
        # Strain weakening: the chi block is appended
        # after [u; p; theta].  `d r_S/d chi = -Cu' Kchi Cfree_W` is exact;
        # `d r_W/d chi = Cfree_W' A chi` is exact; `d r_W/du` is the advection
        # of chi by the velocity perturbation (the yielding indicator of the
        # source is lagged, which is the only inexact term).
        nw = ctx.nw
        xw = x[(nf + nfp + ctx.nt + 1):end]
        dchi = dchi_jvp
        ctx.Kchi_red === nothing || (yS = yS .- ctx.Kchi_red * xw)
        yW = if ale_hooks === nothing
            yW0 = ctx.partsW.Cfree' * (ctx.partsW.A * dchi) +
                  semquad_weakening_jvp(ctx.partsW, sq, ctx.qt, pr, du_e[1:N],
                                        du_e[(N + 1):(2N)], ctx.chi;
                                        advection=advection)
            if weak_active(pr) && hasproperty(ctx, :pfull) && ctx.pfull !== nothing
                dMg = _semquad_weakening_mg_jvp(
                    sq, ctx.sp, pr, theta, u_e, du_e, ctx.pfull, ctx.chi;
                    grain_d=(hasproperty(ctx, :grain_d) ? ctx.grain_d : nothing))
                yW0 = yW0 .+ (ctx.partsW.Cfree' * dMg)
            end
            yW0
        else
            dux_mw, duz_mw = _eval_ale_vel_lin(ale_hooks, u_e[1:N],
                                               u_e[(N + 1):(2N)],
                                               du_e[1:N], du_e[(N + 1):(2N)])
            ctx.partsW.Cfree' * (ctx.partsW.A * dchi) +
            semquad_weakening_jvp(ctx.partsW, sq, ctx.qt, pr, du_e[1:N],
                                  du_e[(N + 1):(2N)], ctx.chi;
                                  advection=advection,
                                  ux_mesh=dux_mw, uz_mesh=duz_mw)
        end
        return vcat(yS, yC, yE, yW)
    end
    return vcat(yS, yC, yE)
end
