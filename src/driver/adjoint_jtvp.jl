# Stage W5.4: Discrete Steady & Transient Stokes-Energy Adjoint Solver
# (exact machine-precision transpose of `step_newton.jl`'s coupled residual).
#
# For the coupled per-step (or steady-state) discrete residual
#
#     R(x; m) = [ r_S(u, p, theta; m) ] = 0,
#               [ r_C(u; m)           ]
#               [ r_E(u, p, theta; m) ]
#
# with Jacobian J = dR/dx (applied forward by `semquad_step_jvp`), this file
# provides:
#   - `semquad_adjoint_jtvp`: exact matrix-free transpose `J' * lambda`
#     satisfying `<J v, w> == <v, J' w>` to machine precision (< 1e-13) on both
#     `CartesianBox` and mapped geometries (`PolarAnnulus`, `AxisymmetricShell`,
#     `FreeSurfaceBox`, `FreeSurfaceAnnulus`), with temperature- and
#     strain-rate-dependent viscosity (`Kgeo'`), `deviatoric=true/false`, and
#     optional viscous dissipation / adiabatic heating (`Di > 0`).
#   - `solve_semquad_adjoint_steady`: upper block-triangular preconditioned
#     GMRES solving `J' * lambda = dPhi_dx`.
#   - `solve_semquad_adjoint_transient`: reverse-mode checkpointed Backward Euler
#     / BDF2 adjoint sweep over `n = N:-1:1` returning `(lambdas, grad_theta0)`.
#   - `semquad_sensitivity_gradient`: exact discrete parameter sensitivities
#     `dPhi/dm = dPhi_partial/dm - sum_n lambda_n' * (dR_n/dm)` w.r.t. `:Ra`,
#     `:H`, `:Twall_bot`, and spatially varying nodal viscosity perturbation
#     `:eta_field` (`dPhi/d(eta_node)` via a single O(nleaves) quadrature pass).

# Exact transpose of `d(K(eta) u)/d(theta)` acting on velocity adjoint `v = Cu * lu`:
#   g_a = int 2 * (deta/dT) * (eps'(u) : eps(v)) * phi_a dV
# so that `< -Cu' dKu(dth), lu > = < xth, -Cfree' * g >`.
function _semquad_adj_ku_T(sq::SemQuad, q::Int, pr::Params,
                           theta::Vector{Float64},
                           u::Vector{Float64},
                           v::Vector{Float64};
                           deta_T_fun::Union{Nothing,Function}=nothing)
    N = sq.N
    p = sq.p
    n = p + 1
    nv = n * n
    fd = make_fedata(p, q)
    g = sq.geom
    is_box = g isa CartesianBox
    is_axisym = g isa AxisymmetricShell
    phi = zeros(Float64, nv)
    gx = zeros(Float64, nv)
    gz = zeros(Float64, nv)
    out = zeros(Float64, N)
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
        for qy in 1:fd.nq, qx in 1:fd.nq
            if is_box
                x = x0 + 0.5 * (fd.gl_x[qx] + 1.0) * hx
                y = y0 + 0.5 * (fd.gl_x[qy] + 1.0) * hy
                w = 0.25 * hx * hy * fd.gl_w[qx] * fd.gl_w[qy]
            else
                x, y = quad_point(lm, sq, lf, fd, qx, qy)
                w = quad_measure(lm, fd, qx, qy)
            end
            Tq = 0.0
            uxx = 0.0; uxz = 0.0; uzx = 0.0; uzz = 0.0; uxq = 0.0
            vxx = 0.0; vxz = 0.0; vzx = 0.0; vzz = 0.0; vxq = 0.0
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
                Tq += theta[gid] * phk
                ukx = u[gid]; ukz = u[N + gid]
                vkx = v[gid]; vkz = v[N + gid]
                uxx += ukx * gxk; uxz += ukx * gzk
                uzx += ukz * gxk; uzz += ukz * gzk
                vxx += vkx * gxk; vxz += vkx * gzk
                vzx += vkz * gxk; vzz += vkz * gzk
                if is_axisym
                    uxq += ukx * phk
                    vxq += vkx * phk
                end
            end
            deta = if deta_T_fun !== nothing
                Float64(deta_T_fun(x, y))
            else
                h = is_box ? y : height(g, x, y)
                _semquad_default_deta_T(g, pr, x, y, h, Tq)
            end
            deta == 0.0 && continue
            ephi_u = is_axisym ? (uxq / x) : 0.0
            ephi_v = is_axisym ? (vxq / x) : 0.0
            exz_u = 0.5 * (uxz + uzx)
            exz_v = 0.5 * (vxz + vzx)
            s = 2.0 * (uxx * vxx + uzz * vzz + ephi_u * ephi_v + 2.0 * exz_u * exz_v)
            if pr.deviatoric
                s -= (2.0 / 3.0) * (uxx + uzz + ephi_u) * (vxx + vzz + ephi_v)
            end
            c = deta * s * w
            @inbounds for k in 1:nv
                out[ids[k]] += c * phi[k]
            end
        end
    end
    return out
end

# Spatial sensitivity kernel of `K(eta) u` w.r.t. nodal viscosity perturbation
# `delta_eta(x,y) = sum_a delta_eta_a * phi_a(x,y)`:
#   g_a = int 2 * (eps'(u) : eps(v)) * phi_a dV
function _semquad_adj_eta_kernel(sq::SemQuad, q::Int, pr::Params,
                                 u::Vector{Float64}, v::Vector{Float64};
                                 w_th::Union{Nothing,Vector{Float64}}=nothing,
                                 u_energy::Union{Nothing,Vector{Float64}}=nothing)
    N = sq.N
    p = sq.p
    n = p + 1
    nv = n * n
    fd = make_fedata(p, q)
    g = sq.geom
    is_box = g isa CartesianBox
    is_axisym = g isa AxisymmetricShell
    has_diss = (w_th !== nothing && pr.Di > 0.0 && pr.heating_dissipation)
    split_e = has_diss && u_energy !== nothing && (u_energy !== u)
    c_di = has_diss ? (pr.Di / pr.Ra) : 0.0
    phi = zeros(Float64, nv)
    out = zeros(Float64, N)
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
        for qy in 1:fd.nq, qx in 1:fd.nq
            if is_box
                x = x0 + 0.5 * (fd.gl_x[qx] + 1.0) * hx
                w = 0.25 * hx * hy * fd.gl_w[qx] * fd.gl_w[qy]
            else
                x, _ = quad_point(lm, sq, lf, fd, qx, qy)
                w = quad_measure(lm, fd, qx, qy)
            end
            uxx = 0.0; uxz = 0.0; uzx = 0.0; uzz = 0.0; uxq = 0.0
            vxx = 0.0; vxz = 0.0; vzx = 0.0; vzz = 0.0; vxq = 0.0
            exx = 0.0; exz_g = 0.0; ezx = 0.0; ezz = 0.0; exq = 0.0
            wq = 0.0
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
                ukx = u[gid]; ukz = u[N + gid]
                vkx = v[gid]; vkz = v[N + gid]
                uxx += ukx * gxk; uxz += ukx * gzk
                uzx += ukz * gxk; uzz += ukz * gzk
                vxx += vkx * gxk; vxz += vkx * gzk
                vzx += vkz * gxk; vzz += vkz * gzk
                if is_axisym
                    uxq += ukx * phk
                    vxq += vkx * phk
                end
                if split_e
                    ekx = u_energy[gid]; ekz = u_energy[N + gid]
                    exx += ekx * gxk; exz_g += ekx * gzk
                    ezx += ekz * gxk; ezz += ekz * gzk
                    is_axisym && (exq += ekx * phk)
                end
                has_diss && (wq += w_th[gid] * phk)
            end
            ephi_u = is_axisym ? (uxq / x) : 0.0
            ephi_v = is_axisym ? (vxq / x) : 0.0
            exz_u = 0.5 * (uxz + uzx)
            exz_v = 0.5 * (vxz + vzx)
            s = 2.0 * (uxx * vxx + uzz * vzz + ephi_u * ephi_v + 2.0 * exz_u * exz_v)
            if pr.deviatoric
                s -= (2.0 / 3.0) * (uxx + uzz + ephi_u) * (vxx + vzz + ephi_v)
            end
            if has_diss
                # r_E = Cfree' (A theta - F_diss - ...), so d r_E / d eta_a = -Cfree' dF_diss/d eta_a,
                # hence -lambda_theta' * (d r_E / d eta_a) = +int (Di/Ra) * 2 * eed(u_energy) * lambda_theta * phi_a dV
                if split_e
                    ephi_e = is_axisym ? (exq / x) : 0.0
                    exz_e = 0.5 * (exz_g + ezx)
                    eed = exx * exx + ezz * ezz + ephi_e * ephi_e + 2.0 * exz_e * exz_e
                    if pr.deviatoric
                        tr_e = exx + ezz + ephi_e
                        eed -= (1.0 / 3.0) * tr_e * tr_e
                    end
                else
                    eed = uxx * uxx + uzz * uzz + ephi_u * ephi_u + 2.0 * exz_u * exz_u
                    if pr.deviatoric
                        tr_u = uxx + uzz + ephi_u
                        eed -= (1.0 / 3.0) * tr_u * tr_u
                    end
                end
                s += c_di * 2.0 * eed * wq
            end
            c = s * w
            @inbounds for k in 1:nv
                out[ids[k]] += c * phi[k]
            end
        end
    end
    return out
end

# Exact transpose of `d r_E / d(u, p, theta_diss)` acting on energy adjoint
# `w = Cfree * lth`, returning `(gu_full, gth_diss, gp_diss)`.
# Matches `assemble_semquad_energy` (`advection = :galerkin`, `:skew`, or
# `:conservative`) + `_semquad_energy_dissipation_jvp` to machine precision (~1e-14).
function _semquad_adj_energy_u_T(sq::SemQuad, pr::Params,
                                 theta::Vector{Float64},
                                 theta_n::Vector{Float64},
                                 ufull::Vector{Float64},
                                 w_adj::Vector{Float64};
                                 qt::Union{Nothing,Quadtree}=nothing,
                                 advection::Symbol=:galerkin,
                                 eta_fun::Union{Nothing,Function}=nothing,
                                 deta_T_fun::Union{Nothing,Function}=nothing,
                                 deta_eps_fun::Union{Nothing,Function}=nothing,
                                 dp_fun::Union{Nothing,Function}=nothing,
                                 dchi_fun::Union{Nothing,Function}=nothing,
                                 dissipation_fun::Union{Nothing,Function}=nothing,
                                 pfull::Union{Nothing,Vector{Float64}}=nothing,
                                 sp::Union{Nothing,SemQuad,SemDGP}=nothing,
                                 phases::Vector{PhaseTransition}=PhaseTransition[],
                                 latent_implicit::Bool=false,
                                 rho_cp_fun::Union{Nothing,Function}=nothing,
                                 alpha_rho_fun::Union{Nothing,Function}=nothing,
                                 u_stokes::Union{Nothing,Vector{Float64}}=nothing,
                                 gauge_proj=nothing)
    N = sq.N
    p = sq.p
    n = p + 1
    nv = n * n
    fd = make_fedata(p, p - 1)
    q1 = p
    g = sq.geom
    is_box = g isa CartesianBox
    is_axisym = g isa AxisymmetricShell
    weak_base = (pr.k_fun !== nothing) || _geom_weak_base(g)
    nodal_weak_base = weak_base && (g isa FreeSurfaceAnnulus ||
                                    (g isa FreeSurfaceBox && g.harmonic !== nothing))
    rho_cp_eff = pr.rho_cp || pr.rho_heating
    rho_ref = (pr.rho_ref_weight && pr.refstate !== nothing) ?
              (y -> semquad_rho(pr.refstate, y) * semquad_cp(pr.refstate, y)) : nothing
    has_rcp_fun = rho_cp_fun !== nothing
    has_ar_fun = alpha_rho_fun !== nothing
    lat_active = semquad_latent_active(pr, phases)
    lcoef = lat_active ? semquad_latent_coefficients(pr, phases) : Float64[]
    do_diss = (pr.Di > 0.0 && pr.heating_dissipation &&
               eta_fun !== nothing && dissipation_fun === nothing)
    u_s = u_stokes === nothing ? ufull : u_stokes
    same_u = (u_s === ufull)
    split_eps = (do_diss && deta_eps_fun !== nothing && gauge_proj !== nothing)
    need_default_dT = (deta_T_fun === nothing && pr.eta_law !== :const)
    need_p = (do_diss && dp_fun !== nothing && pfull !== nothing && sp !== nothing)
    need_chi = (do_diss && dchi_fun !== nothing)
    is_dgp = need_p && (sp isa SemDGP)
    pvals = is_dgp ? Vector{Float64}(undef, (sp::SemDGP).nloc) : Float64[]
    do_adiab = (pr.Di > 0.0 && pr.heating_adiabatic)
    c_di = pr.Di / pr.Ra

    phi = zeros(Float64, nv)
    gx = zeros(Float64, nv)
    gz = zeros(Float64, nv)
    tb_loc = nodal_weak_base ? Vector{Float64}(undef, nv) : Float64[]
    gu = zeros(Float64, 2 * N)
    gu_s = split_eps ? zeros(Float64, 2 * N) : nothing
    gth_diss = zeros(Float64, N)
    gp_diss = need_p ? zeros(Float64, sp.N) : nothing
    gchi_diss = need_chi ? zeros(Float64, N) : nothing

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
            wq = 0.0
            dwx = 0.0; dwz = 0.0
            dthx = 0.0; dthz = 0.0
            thn_q = 0.0; th_q = 0.0
            duxdx = 0.0; duxdz = 0.0; duzdx = 0.0; duzdz = 0.0; uxq = 0.0
            suxx = 0.0; suxz = 0.0; suzx = 0.0; suzz = 0.0; suxq = 0.0
            need_dw = advection !== :galerkin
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
                if need_dw
                    dwx += wk * gxk
                    dwz += wk * gzk
                end
                thk = theta[gid]
                th_q += thk * phk
                dthx += thk * gxk
                dthz += thk * gzk
                thn_q += theta_n[gid] * phk
                if do_diss
                    uxk = ufull[gid]; uzk = ufull[N + gid]
                    duxdx += uxk * gxk; duxdz += uxk * gzk
                    duzdx += uzk * gxk; duzdz += uzk * gzk
                    is_axisym && (uxq += uxk * phk)
                    if !same_u
                        suxk = u_s[gid]; suzk = u_s[N + gid]
                        suxx += suxk * gxk; suxz += suxk * gzk
                        suzx += suzk * gxk; suzz += suzk * gzk
                        is_axisym && (suxq += suxk * phk)
                    end
                end
            end
            if !need_dw
                wq == 0.0 && continue
            else
                (wq == 0.0 && dwx == 0.0 && dwz == 0.0) && continue
            end
            Tbase = is_box ? semquad_base_T(pr, y) : semquad_base_T(pr, g, x, y)
            Tq = Tbase + thn_q
            rho = if has_rcp_fun
                Float64(rho_cp_fun(x, y, Tq))
            elseif rho_cp_eff
                max(1.0 - Tq, 1.0e-6)
            elseif rho_ref !== nothing
                Float64(rho_ref(h))
            else
                1.0
            end
            lat_cp = 0.0
            lat_z_coef = 0.0
            if lat_active
                Tl = Tbase + (latent_implicit ? th_q : thn_q)
                for i in eachindex(phases)
                    Li = lcoef[i]; pt = phases[i]
                    lat_cp += Li * phase_dgamma_dT(pt, h, Tl)
                    lat_z_coef += Li * phase_dgamma_dz(pt, h, Tl)
                end
            end
            # Advection C(du)*theta contribution to gu:
            #   :galerkin     -> int (1+lat_cp)*rho * w * (du . grad th) dV
            #   :conservative -> -int (1+lat_cp)*rho * th * (du . grad w) dV
            #   :skew         -> 0.5 * int (1+lat_cp)*rho * (w*(du.grad th) - th*(du.grad w)) dV
            c_adv_m = (1.0 + lat_cp) * rho * w
            if advection === :galerkin
                c_adv = c_adv_m * wq
                fx_u = c_adv * dthx
                fz_u = c_adv * dthz
            elseif advection === :conservative
                c_adv = -c_adv_m * th_q
                fx_u = c_adv * dwx
                fz_u = c_adv * dwz
            else # :skew
                c_half = 0.5 * c_adv_m
                fx_u = c_half * (wq * dthx - th_q * dwx)
                fz_u = c_half * (wq * dthz - th_q * dwz)
            end
            # Minus base-state advection -F_base(du) contribution to gu (`V5-P0-02`):
            #   F_base = -int (1+lat_cp)*rho * (du . grad Tbar) * phi dV
            if wq != 0.0
                if nodal_weak_base
                    dTbx = 0.0; dTby = 0.0
                    @inbounds for k in 1:nv
                        tbk = tb_loc[k]
                        dTbx += tbk * gx[k]
                        dTby += tbk * gz[k]
                    end
                    fx_u += (c_adv_m * wq) * dTbx
                    fz_u += (c_adv_m * wq) * dTby
                elseif is_box
                    dTb_dz = semquad_base_gradient(pr, y)
                    fz_u += (c_adv_m * wq) * dTb_dz
                else
                    dTb_dh = semquad_base_gradient(pr, g, x, y)
                    ghx, ghy = grad_height(g, x, y)
                    fx_u += (c_adv_m * wq) * dTb_dh * ghx
                    fz_u += (c_adv_m * wq) * dTb_dh * ghy
                end
                # Latent advective source: F_lat = -rho * sum Li Gamma_z * ugh -> -F_lat adds +rho * lat_z_coef * ugh (`V6-P0-05`)
                if lat_z_coef != 0.0
                    clat_z = rho * lat_z_coef * wq * w
                    if is_box
                        fz_u += clat_z
                    else
                        ghx, ghy = grad_height(g, x, y)
                        fx_u += clat_z * ghx
                        fz_u += clat_z * ghy
                    end
                end
                # Adiabatic heating: F_ad = -Di * rho_ad * Tq * ugh -> -F_ad adds +Di * rho_ad * Tq * ugh
                if do_adiab
                    rho_ad = has_ar_fun ? Float64(alpha_rho_fun(x, y, Tq)) :
                             (pr.refstate === nothing ? 1.0 :
                              Float64(semquad_rho(pr.refstate, h) *
                                      semquad_alpha(pr.refstate, h)))
                    cad = pr.Di * rho_ad * Tq * wq * w
                    if is_box
                        fz_u += cad
                    else
                        ghx, ghy = grad_height(g, x, y)
                        fx_u += cad * ghx
                        fz_u += cad * ghy
                    end
                end
            end
            @inbounds for k in 1:nv
                gid = ids[k]
                phk = phi[k]
                gu[gid] += fx_u * phk
                gu[N + gid] += fz_u * phk
            end
            # Minus viscous dissipation -dF_diss(du, dth) transpose
            if do_diss && wq != 0.0
                exz = 0.5 * (duxdz + duzdx)
                ephi = is_axisym ? (uxq / x) : 0.0
                eed = duxdx * duxdx + duzdz * duzdz + ephi * ephi + 2.0 * exz * exz
                tr_u = pr.deviatoric ? (duxdx + duzdz + ephi) : 0.0
                if pr.deviatoric
                    eed -= (1.0 / 3.0) * tr_u * tr_u
                end
                if same_u
                    suxx = duxdx; suxz = duxdz; suzx = duzdx; suzz = duzdz; suxq = uxq
                end
                sexz = 0.5 * (suxz + suzx)
                sephi = is_axisym ? (suxq / x) : 0.0
                edot_s = sqrt(max(0.5 * (suxx * suxx + suzz * suzz + sephi * sephi +
                                         2.0 * sexz * sexz), 0.0))
                eta_q = Float64(eta_fun(x, y))
                # Coefficient multiplying `inner_e = eps(u_e) : eps(du_e)` and
                # `-(2/3) tr_u * tr_du` goes into `gu` (projected by P_gauge'),
                # while `d(eta(edot(u_s)))/d(u_s)` goes into `gu_s` (unprojected)
                # when a curved gauge projection is active.
                ce_inner = 4.0 * eta_q
                ce_s = 0.0
                if deta_eps_fun !== nothing && edot_s > 0.0
                    ce_eps = (Float64(deta_eps_fun(x, y, edot_s)) / edot_s) * eed
                    if split_eps
                        ce_s = ce_eps
                    else
                        ce_inner += ce_eps
                    end
                end
                fac = -c_di * wq * w
                # Contribution from ce_inner * inner_e - (4/3)*eta_q*tr_u*tr_du:
                sxx = fac * (ce_inner * duxdx - (pr.deviatoric ? (4.0 / 3.0) * eta_q * tr_u : 0.0))
                szz = fac * (ce_inner * duzdz - (pr.deviatoric ? (4.0 / 3.0) * eta_q * tr_u : 0.0))
                sxz = fac * (ce_inner * exz)
                sphi = is_axisym ?
                       fac * (ce_inner * ephi - (pr.deviatoric ? (4.0 / 3.0) * eta_q * tr_u : 0.0)) / x :
                       0.0
                @inbounds for k in 1:nv
                    gid = ids[k]
                    gxk = gx[k]; gzk = gz[k]
                    gu[gid] += sxx * gxk + sxz * gzk + (is_axisym ? sphi * phi[k] : 0.0)
                    gu[N + gid] += sxz * gxk + szz * gzk
                end
                if split_eps && ce_s != 0.0
                    sxx_s = fac * (ce_s * suxx)
                    szz_s = fac * (ce_s * suzz)
                    sxz_s = fac * (ce_s * sexz)
                    sphi_s = is_axisym ? (fac * (ce_s * sephi) / x) : 0.0
                    @inbounds for k in 1:nv
                        gid = ids[k]
                        gxk = gx[k]; gzk = gz[k]
                        gu_s[gid] += sxx_s * gxk + sxz_s * gzk + (is_axisym ? sphi_s * phi[k] : 0.0)
                        gu_s[N + gid] += sxz_s * gxk + szz_s * gzk
                    end
                end
                if deta_T_fun !== nothing
                    cth = fac * (2.0 * Float64(deta_T_fun(x, y)) * eed)
                    @inbounds for k in 1:nv
                        gth_diss[ids[k]] += cth * phi[k]
                    end
                elseif need_default_dT
                    dT_def = _semquad_default_deta_T(g, pr, x, y, h, th_q)
                    if dT_def != 0.0
                        cth = fac * (2.0 * dT_def * eed)
                        @inbounds for k in 1:nv
                            gth_diss[ids[k]] += cth * phi[k]
                        end
                    end
                end
                if need_p
                    pq = 0.0
                    if is_dgp
                        _dgp_basis!(pvals, (sp::SemDGP).p, (x - xc) * inv_sx, (y - yc) * inv_sy)
                        @inbounds for lp in 1:length(pvals)
                            pq += pfull[pids[lp]] * pvals[lp]
                        end
                        cp_q = fac * (2.0 * Float64(dp_fun(x, y, edot_s, pq)) * eed)
                        @inbounds for lp in 1:length(pvals)
                            gp_diss[pids[lp]] += cp_q * pvals[lp]
                        end
                    else
                        @inbounds for b in 1:q1, a in 1:q1
                            lp = (b - 1) * q1 + a
                            pq += pfull[pids[lp]] * fd.phi_p[a, qx] * fd.phi_p[b, qy]
                        end
                        cp_q = fac * (2.0 * Float64(dp_fun(x, y, edot_s, pq)) * eed)
                        @inbounds for b in 1:q1, a in 1:q1
                            lp = (b - 1) * q1 + a
                            gp_diss[pids[lp]] += cp_q * fd.phi_p[a, qx] * fd.phi_p[b, qy]
                        end
                    end
                end
                if need_chi
                    cchi = fac * (2.0 * Float64(dchi_fun(x, y, edot_s)) * eed)
                    if cchi != 0.0
                        @inbounds for k in 1:nv
                            gchi_diss[ids[k]] += cchi * phi[k]
                        end
                    end
                end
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
                    wq_b = 0.0; thq_b = 0.0; thnq_b = 0.0
                    for k in 1:n
                        pk = fd.phi_v[k, q]
                        phi_1d[k] = pk
                        gid = edge_ids[k]
                        wq_b += w_adj[gid] * pk
                        thq_b += theta[gid] * pk
                        thnq_b += theta_n[gid] * pk
                    end
                    (wq_b == 0.0 || thq_b == 0.0) && continue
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
                    cb_q = bdy_w * fd.gl_w[q] * jraw * mw * (1.0 + lat_cp_b) * rho_b * wq_b * thq_b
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
    gu_out = gauge_proj === nothing ? gu : _semquad_apply_gauge_proj_T(gauge_proj, gu)
    if gu_s !== nothing
        gu_out .+= gu_s
    end
    return gu_out, gth_diss, gp_diss, gchi_diss
end

# Shared Stage R4/T4/V4 explicit validator refusing physics modes whose discrete
# adjoint tangent is not implemented, preventing silent wrong gradients.
# Stage V4 lifted `latent_scheme = :implicit`, entropy viscosity (`ev > 0`),
# 4-block strain weakening (`weak_active(pr)`), and Maxwell viscoelasticity /
# VEP return mapping (`shear_modulus > 0`, `G_fun`, `make_elastic`, `vep_dissipation`).
# Moving-mesh ALE remains explicitly refused.
function _validate_adjoint_physics(pr::Params;
                                   mass_form::Symbol=:anelastic,
                                   advection::Symbol=:galerkin,
                                   ev::Real=0.0,
                                   phases::Vector{PhaseTransition}=PhaseTransition[],
                                   latent_scheme::Symbol=:lagged,
                                   ale_hooks=nothing,
                                   moving_ale::Bool=false)
    mass_form in (:anelastic, :boussinesq) ||
        throw(ArgumentError("discrete adjoint mass_form must be :anelastic or :boussinesq (got :$mass_form)"))
    advection in (:galerkin, :skew, :conservative) ||
        throw(ArgumentError("discrete adjoint advection must be :galerkin, :skew, or :conservative (got :$advection)"))
    latent_scheme in (:lagged, :implicit) ||
        throw(ArgumentError("discrete adjoint latent_scheme must be :lagged or :implicit (got :$latent_scheme)"))
    ev_f = Float64(ev)
    (isfinite(ev_f) && ev_f >= 0.0) ||
        throw(ArgumentError("discrete adjoint ev must be finite and >= 0 (got $ev)"))
    if ale_hooks !== nothing || moving_ale
        throw(ArgumentError("discrete adjoint does not support moving-mesh ALE free-surface evolution"))
    end
    return nothing
end

# Guard against silent `_semquad_default_deta_T` fallback missing frozen
# composition (`deta_C != 1`) or grain-size (`grain_m > 0`) viscosity factors.
function _validate_adjoint_deta_T(pr::Params, deta_T_fun)
    if deta_T_fun === nothing && (pr.eta_law === :composite || pr.eta_law === :tosi)
        throw(ArgumentError(
            "discrete adjoint with strain-rate-dependent eta_law=:$(pr.eta_law) " *
            "requires make_eta to return a non-nothing deta_T_fun"))
    end
    if (pr.deta_C != 1.0 || grain_active(pr)) && deta_T_fun === nothing &&
       pr.eta_law !== :const
        throw(ArgumentError(
            "discrete adjoint with deta_C != 1 or grain_m > 0 and temperature-dependent " *
            "eta_law=:$(pr.eta_law) requires make_eta to return a non-nothing deta_T_fun " *
            "encoding the frozen composition/grain-size field"))
    end
    return nothing
end

"""
    semquad_adjoint_jtvp(ctx, theta, ufull, lambda, Mv;
                         N, sq, q, pr, Kred=nothing, applyKtan_T=nothing,
                         Mv_x=nothing, Mv_phase=nothing, Mv_buoy=nothing,
                         rho_cp_fun=nothing, alpha_rho_fun=nothing,
                         steady_thn=false) -> Vector{Float64}

Exact matrix-free transpose Jacobian-vector product `J' * lambda` corresponding
to `semquad_step_jvp` at the nonlinear state that produced `ctx`, with
`lambda = [lu; lp; lth]` in the reduced `(u, p, theta)` unknowns (`nf + nfp + nt`).

When `steady_thn=true` (used by steady-state solves with `theta_n === theta`),
also includes the steady-state `(d r_E / d theta_n)'` contribution and mass-term
cancellation so `J_steady' * lambda` matches the full steady-state Jacobian.

Satisfies the discrete adjoint dot-product identity `<J v, w> == <v, J' w>` to
machine precision (`< 1e-13`) on both `CartesianBox` and mapped geometries.
"""
function semquad_adjoint_jtvp(ctx, theta::Vector{Float64},
                              ufull::Vector{Float64},
                              lambda::Vector{Float64}, Mv;
                              N::Int, sq::SemQuad, q::Int, pr::Params,
                              Kred::Union{Nothing,Any}=nothing,
                              applyKtan_T::Union{Nothing,Function}=nothing,
                              Mv_x::Union{Nothing,Any}=nothing,
                              Mv_phase::Union{Nothing,Any}=nothing,
                              Mv_buoy::Union{Nothing,Any}=nothing,
                              rho_cp_fun::Union{Nothing,Function}=nothing,
                              alpha_rho_fun::Union{Nothing,Function}=nothing,
                              steady_thn::Bool=false)
    is_weak = (hasproperty(ctx, :weak) && ctx.weak)
    nw = is_weak ? ctx.nw : 0
    if is_weak && hasproperty(ctx, :weak_ev) && Float64(ctx.weak_ev) > 0.0
        throw(ArgumentError("semquad_adjoint_jtvp does not support weak_ev > 0"))
    end
    has_el = hasproperty(ctx, :make_elastic) && ctx.make_elastic !== nothing
    has_el_adj = hasproperty(ctx, :make_elastic_adj) && ctx.make_elastic_adj !== nothing
    if has_el && !has_el_adj
        throw(ArgumentError(
            "semquad_adjoint_jtvp with ctx.make_elastic !== nothing requires " *
            "ctx.make_elastic_adj (pass factories from semquad_maxwell_vep_step_factories)"))
    end
    has_diss = hasproperty(ctx, :dissipation_fun) && ctx.dissipation_fun !== nothing
    has_diss_adj = hasproperty(ctx, :make_dissipation_adj) && ctx.make_dissipation_adj !== nothing
    if has_diss && !has_diss_adj
        throw(ArgumentError(
            "semquad_adjoint_jtvp with ctx.dissipation_fun !== nothing requires " *
            "ctx.make_dissipation_adj (pass factories from semquad_maxwell_vep_step_factories)"))
    end
    mf_ctx = hasproperty(ctx, :mass_form) ? ctx.mass_form : :anelastic
    adv_ctx = hasproperty(ctx, :advection) ? ctx.advection : :galerkin
    ev_ctx = hasproperty(ctx, :ev) ? Float64(ctx.ev) : 0.0
    ale_ctx = hasproperty(ctx, :ale_hooks) ? ctx.ale_hooks : nothing
    mov_ale = (hasproperty(ctx, :ux_mesh) && ctx.ux_mesh !== nothing) ||
              (hasproperty(ctx, :uz_mesh) && ctx.uz_mesh !== nothing)
    _validate_adjoint_physics(pr;
                              mass_form=mf_ctx,
                              advection=adv_ctx,
                              ev=ev_ctx,
                              phases=hasproperty(ctx, :phases) ? ctx.phases : PhaseTransition[],
                              latent_scheme=(ctx.latent_implicit ? :implicit : :lagged),
                              ale_hooks=ale_ctx,
                              moving_ale=mov_ale)
    _validate_adjoint_deta_T(pr, ctx.deta_T_fun)
    nf, nfp, nt = ctx.nf, ctx.nfp, ctx.nt
    expected_len = nf + nfp + nt + nw
    length(lambda) == expected_len || throw(ArgumentError(
        "semquad_adjoint_jtvp: lambda length ($(length(lambda))) != $expected_len"))
    Cu, Cp, Cfree = ctx.sys.Cu, ctx.sys.Cp, ctx.parts.Cfree
    Kred_jac = Kred === nothing ? ctx.sys.Kred : Kred
    Bt_jac = ctx.sys.Kp_red === nothing ? ctx.sys.Bt : (ctx.sys.Bt + ctx.sys.Kp_red)
    lu = lambda[1:nf]
    lp = lambda[(nf + 1):(nf + nfp)]
    lth = lambda[(nf + nfp + 1):(nf + nfp + nt)]
    lchi = is_weak ? lambda[(nf + nfp + nt + 1):expected_len] : nothing

    v_u = Cu * lu
    w_th = Cfree * lth
    w_chi = is_weak ? (ctx.partsW.Cfree * (lchi::Vector{Float64})) : nothing
    g = sq.geom
    gp_ctx = hasproperty(ctx, :gauge_proj) ? ctx.gauge_proj : nothing
    u_e = hasproperty(ctx, :u_energy) ? ctx.u_energy : ufull
    pfull_ctx = hasproperty(ctx, :pfull) ? ctx.pfull : nothing
    sp_ctx = hasproperty(ctx, :sp) ? ctx.sp : nothing
    chi_ctx = is_weak ? ctx.chi : nothing
    diss_ctx = hasproperty(ctx, :dissipation_fun) ? ctx.dissipation_fun : nothing
    mk_diss_adj = hasproperty(ctx, :make_dissipation_adj) ? ctx.make_dissipation_adj : nothing
    gchi_extra = is_weak ? zeros(Float64, N) : nothing

    # 1. Row u of J' * lambda:
    #    -Ktan' * lu - Kvep_corr' * lu - Bs' * lp + (d r_E / d u)' * lth + (d r_W / d u)' * lchi + (d f_el / d u)' * lu
    Ktlu = if applyKtan_T !== nothing
        tmp = Vector{Float64}(undef, nf)
        applyKtan_T(tmp, lu)
        tmp
    elseif Kred_jac !== nothing
        transpose(Kred_jac) * lu
    elseif hasproperty(ctx.sys, :mfop) && ctx.sys.mfop !== nothing &&
           hasproperty(ctx.sys, :mfetav) && ctx.sys.mfetav !== nothing
        tmp = Vector{Float64}(undef, nf)
        geo_mf = hasproperty(ctx, :geo_data) ? ctx.geo_data : nothing
        wk_mf = (hasproperty(ctx.sys, :mfwork) && ctx.sys.mfwork !== nothing) ?
                ctx.sys.mfwork : SemQuadKWork(ctx.sys.mfop)
        par_mf = hasproperty(ctx.sys, :mfpar) ? ctx.sys.mfpar : nothing
        _semquad_apply_Ktan_red_transpose!(tmp, ctx.sys.mfop, Cu,
                                           ctx.sys.mfetav, geo_mf, lu, wk_mf;
                                           scale=1.0, par=par_mf)
        if hasproperty(ctx.sys, :K_extra_red) && ctx.sys.K_extra_red !== nothing
            mul!(tmp, transpose(ctx.sys.K_extra_red), lu, 1.0, 1.0)
        end
        tmp
    else
        throw(ArgumentError("semquad_adjoint_jtvp requires Kred, applyKtan_T, or matrix-free (mfop, mfetav)"))
    end
    gu_E, gth_diss, gp_diss, gchi_diss = _semquad_adj_energy_u_T(
        sq, pr, theta, ctx.theta_n, u_e, w_th;
        qt=ctx.qt, advection=adv_ctx,
        eta_fun=ctx.eta_fun, deta_T_fun=ctx.deta_T_fun,
        deta_eps_fun=ctx.deta_eps_fun,
        dp_fun=ctx.dp_fun,
        dchi_fun=(hasproperty(ctx, :dchi_fun) ? ctx.dchi_fun : nothing),
        dissipation_fun=diss_ctx,
        pfull=pfull_ctx,
        sp=sp_ctx,
        phases=ctx.phases, latent_implicit=ctx.latent_implicit,
        rho_cp_fun=rho_cp_fun, alpha_rho_fun=alpha_rho_fun,
        u_stokes=ufull, gauge_proj=gp_ctx)
    yu = -Ktlu - (transpose(ctx.sys.Bs) * lp) + (Cu' * gu_E)

    # 2. Row p of J' * lambda:
    #    -(Bt + Kp)' * lu + (d r_E / d p)' * lth + (d f_el / d p)' * lu
    yp = -(transpose(Bt_jac) * lu)
    if ctx.sys.Kp_red === nothing && hasproperty(ctx, :kp_data) &&
       ctx.kp_data !== nothing && ctx.kp_data.has_kp
        kp_t = Vector{Float64}(undef, nfp)
        _semquad_apply_Kp_red_transpose!(kp_t, ctx.sys.mfop, Cu, Cp,
                                         ctx.kp_data, lu)
        yp .-= kp_t
    end
    if gp_diss !== nothing
        yp .+= Cp' * gp_diss
    end

    # 3. Row theta of J' * lambda:
    #    (d r_S / d theta)' * lu + Ar' * lth + gth_diss_red + g_lat_red + ...
    if hasproperty(ctx, :dbuoy_dth_fn) && ctx.dbuoy_dth_fn !== nothing
        wb = Mv_buoy === nothing ?
             _semquad_step_buoy_tangent_mass(sq, ctx.dbuoy_dth_fn) : Mv_buoy
        g_buoy = g isa CartesianBox ?
                 (transpose(wb) * v_u[(N + 1):(2 * N)]) :
                 (transpose(wb[1]) * v_u[1:N] + transpose(wb[2]) * v_u[(N + 1):(2 * N)])
    elseif isempty(ctx.phases)
        if g isa CartesianBox
            g_buoy = pr.Ra * (transpose(Mv) * v_u[(N + 1):(2 * N)])
        else
            mx, mz = Mv_x === nothing ? _semquad_mapped_buoyancy_masses(sq, pr) :
                     (Mv_x, Mv)
            g_buoy = pr.Ra * (transpose(mx) * v_u[1:N] + transpose(mz) * v_u[(N + 1):(2 * N)])
        end
    else
        wph = Mv_phase === nothing ?
              _semquad_step_phase_tangent_mass(sq, ctx.qt, pr, ctx.phases, theta) :
              Mv_phase
        g_buoy = g isa CartesianBox ?
                 (transpose(wph) * v_u[(N + 1):(2 * N)]) :
                 (transpose(wph[1]) * v_u[1:N] + transpose(wph[2]) * v_u[(N + 1):(2 * N)])
    end
    g_ku = _semquad_adj_ku_T(sq, q, pr, theta, ufull, v_u;
                             deta_T_fun=ctx.deta_T_fun)
    yth = Cfree' * (g_buoy .- g_ku .+ gth_diss) + (transpose(ctx.parts.Ar) * lth)

    # 3a. Stage V4: implicit latent heat `(d r_E / d theta_lat)' * lth`
    if ctx.latent_implicit
        g_lat = _semquad_adj_latent_implicit_T(
            sq, pr, ctx.phases, theta, ctx.theta_n, ctx.theta_nm1,
            u_e, w_th, ctx.parts.ca, ctx.parts.cb, ctx.parts.cc;
            qt=ctx.qt, advection=adv_ctx, rho_cp_fun=rho_cp_fun)
        yth .+= Cfree' * g_lat
    end

    # 3b. Stage V4: entropy viscosity `nu_ev(u_e, theta_n, theta_nm1)` exact AD
    if ev_ctx > 0.0
        ev_cmax_ctx = hasproperty(ctx, :ev_cmax) ? Float64(ctx.ev_cmax) : 0.052
        ev_alpha_ctx = hasproperty(ctx, :ev_alpha) ? Int(ctx.ev_alpha) : 2
        ev_ts_ctx = hasproperty(ctx, :ev_timestep) ? Int(ctx.ev_timestep) : 0
        gu_ev, gthn_ev, gthnm1_ev = _semquad_adj_ev_T(
            sq, pr, theta, ctx.theta_n, ctx.theta_nm1,
            u_e, w_th, Float64(ctx.dt), Float64(ctx.dt_prev);
            ev=ev_ctx, ev_cmax=ev_cmax_ctx, ev_alpha=ev_alpha_ctx,
            ev_timestep=ev_ts_ctx, gauge_proj=gp_ctx)
        yu .+= Cu' * gu_ev
        if steady_thn
            yth .+= Cfree' * (gthn_ev .+ gthnm1_ev)
        end
    end

    # 3c. Stage V4: VEP non-collinear + spin tangent `-K_vep_corr' * lu`
    if hasproperty(ctx, :deta_u_corr_fun) && ctx.deta_u_corr_fun !== nothing
        gu_corr = _semquad_adj_ku_vep_corr_T(sq, pr, ufull, v_u, ctx.deta_u_corr_fun::Function)
        yu .-= Cu' * gu_corr
    end

    # 3d. Stage V4: Maxwell/VEP elastic load `(d f_el / d(u, p, theta, chi))' * lu`
    if has_el
        gauge_s = hasproperty(ctx.sys, :gauge) ? ctx.sys.gauge : :none
        g_exx, g_eyy, g_exy = _semquad_adj_elastic_load_T(g, sq, v_u; gauge=gauge_s)
        el_adj = (ctx.make_elastic_adj::Function)(theta, ufull, pfull_ctx, chi_ctx,
                                                  g_exx, g_eyy, g_exy)
        yu .+= Cu' * el_adj.gu
        yp .+= Cp' * el_adj.gp
        yth .+= Cfree' * el_adj.gth
        if is_weak && el_adj.gchi !== nothing
            (gchi_extra::Vector{Float64}) .+= el_adj.gchi
        end
    end

    # 3e. Stage V4: VEP irreversible dissipation `(d(-F_diss) / d(u, p, theta, chi))' * lth`
    if diss_ctx !== nothing && pr.Di > 0.0 && pr.heating_dissipation
        gu_d, gp_d, gth_d, gchi_d = _semquad_adj_dissipation_fun_T(
            sq, pr, theta, ufull, pfull_ctx, chi_ctx, u_e, w_th, diss_ctx::Function;
            make_dissipation_adj=mk_diss_adj, gauge_proj=gp_ctx)
        yu .+= Cu' * gu_d
        gp_d === nothing || (yp .+= Cp' * gp_d)
        gth_d === nothing || (yth .+= Cfree' * gth_d)
        if is_weak && gchi_d !== nothing
            (gchi_extra::Vector{Float64}) .+= gchi_d
        end
    end

    # 3f. Steady-state lagged theta_n coupling
    if steady_thn
        hs_ctx = hasproperty(ctx, :heating_scale) ? Float64(ctx.heating_scale) : 1.0
        g_lag = _semquad_adj_energy_thn_T(
            sq, pr, theta, ctx.theta_n, ctx.theta_nm1, u_e, w_th,
            ctx.parts.ca, ctx.parts.cb, ctx.parts.cc;
            qt=ctx.qt, advection=adv_ctx,
            phases=ctx.phases, latent_implicit=ctx.latent_implicit,
            rho_cp_fun=rho_cp_fun,
            alpha_rho_fun=alpha_rho_fun, heating_scale=hs_ctx)
        g_lag === nothing || (yth .-= Cfree' * g_lag)
        c_m = ctx.parts.cb - ctx.parts.cc
        if c_m != 0.0
            yth .-= c_m .* (Cfree' * (transpose(ctx.parts.M) * w_th))
        end
    end

    # 4. Stage V4: 4-block strain weakening (`chi`) adjoint row & velocity coupling
    if is_weak
        Cfree_W = ctx.partsW.Cfree
        gu_W = _semquad_adj_weak_u_T(
            sq, sp_ctx, pr, theta, u_e, pfull_ctx, chi_ctx, w_chi::Vector{Float64};
            qt=ctx.qt, advection=adv_ctx,
            grain_d=(hasproperty(ctx, :grain_d) ? ctx.grain_d : nothing),
            gauge_proj=gp_ctx)
        yu .+= Cu' * gu_W
        ychi = transpose(ctx.partsW.Ar) * (lchi::Vector{Float64})
        if ctx.Kchi_red !== nothing
            ychi .-= transpose(ctx.Kchi_red) * lu
        end
        if gchi_diss !== nothing
            ychi .+= Cfree_W' * gchi_diss
        end
        if gchi_extra !== nothing
            ychi .+= Cfree_W' * gchi_extra
        end
        if steady_thn
            c_m_w = ctx.partsW.cb - ctx.partsW.cc
            if c_m_w != 0.0
                ychi .-= c_m_w .* (Cfree_W' * (transpose(ctx.partsW.M) * (w_chi::Vector{Float64})))
            end
        end
        return vcat(yu, yp, yth, ychi)
    end
    return vcat(yu, yp, yth)
end
