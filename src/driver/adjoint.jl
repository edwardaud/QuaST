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
            elseif is_box
                deta_dT_at(Tbar(y, pr.H) + Tq, y, pr)
            else
                h = height(g, x, y)
                deta_dT_at(semquad_base_T(pr, g, x, y) + Tq, h, pr)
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
                                 w_th::Union{Nothing,Vector{Float64}}=nothing)
    N = sq.N
    p = sq.p
    n = p + 1
    nv = n * n
    fd = make_fedata(p, q)
    g = sq.geom
    is_box = g isa CartesianBox
    is_axisym = g isa AxisymmetricShell
    has_diss = (w_th !== nothing && pr.Di > 0.0 && pr.heating_dissipation)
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
                # hence -lambda_theta' * (d r_E / d eta_a) = +int (Di/Ra) * 2 * eed(u) * lambda_theta * phi_a dV
                eed = uxx * uxx + uzz * uzz + ephi_u * ephi_u + 2.0 * exz_u * exz_u
                if pr.deviatoric
                    tr_u = uxx + uzz + ephi_u
                    eed -= (1.0 / 3.0) * tr_u * tr_u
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
# Matches `assemble_semquad_energy` (`advection = :galerkin`) +
# `_semquad_energy_dissipation_jvp` to machine precision (~1e-14).
function _semquad_adj_energy_u_T(sq::SemQuad, pr::Params,
                                 theta::Vector{Float64},
                                 theta_n::Vector{Float64},
                                 ufull::Vector{Float64},
                                 w_adj::Vector{Float64};
                                 eta_fun::Union{Nothing,Function}=nothing,
                                 deta_T_fun::Union{Nothing,Function}=nothing,
                                 deta_eps_fun::Union{Nothing,Function}=nothing,
                                 dp_fun::Union{Nothing,Function}=nothing,
                                 pfull::Union{Nothing,Vector{Float64}}=nothing,
                                 sp::Union{Nothing,SemQuad,SemDGP}=nothing,
                                 phases::Vector{PhaseTransition}=PhaseTransition[],
                                 latent_implicit::Bool=false,
                                 rho_cp_fun::Union{Nothing,Function}=nothing,
                                 alpha_rho_fun::Union{Nothing,Function}=nothing)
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
    nodal_weak_base = weak_base && (g isa FreeSurfaceAnnulus)
    rho_cp_eff = pr.rho_cp || pr.rho_heating
    rho_ref = (pr.rho_ref_weight && pr.refstate !== nothing) ?
              (y -> semquad_rho(pr.refstate, y) * pr.refstate.cp) : nothing
    has_rcp_fun = rho_cp_fun !== nothing
    has_ar_fun = alpha_rho_fun !== nothing
    lat_active = semquad_latent_active(pr, phases)
    lcoef = lat_active ? semquad_latent_coefficients(pr, phases) : Float64[]
    do_diss = (pr.Di > 0.0 && pr.heating_dissipation && eta_fun !== nothing)
    need_p = (do_diss && dp_fun !== nothing && pfull !== nothing && sp !== nothing)
    is_dgp = need_p && (sp isa SemDGP)
    pvals = is_dgp ? Vector{Float64}(undef, (sp::SemDGP).nloc) : Float64[]
    do_adiab = (pr.Di > 0.0 && pr.heating_adiabatic)
    c_di = pr.Di / pr.Ra

    phi = zeros(Float64, nv)
    gx = zeros(Float64, nv)
    gz = zeros(Float64, nv)
    tb_loc = nodal_weak_base ? Vector{Float64}(undef, nv) : Float64[]
    gu = zeros(Float64, 2 * N)
    gth_diss = zeros(Float64, N)
    gp_diss = need_p ? zeros(Float64, sp.N) : nothing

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
                xc, yc = sq.coords[ids[k]]
                tb_loc[k] = semquad_base_T(pr, g, xc, yc)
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
            dthx = 0.0; dthz = 0.0
            thn_q = 0.0; th_q = 0.0
            duxdx = 0.0; duxdz = 0.0; duzdx = 0.0; duzdz = 0.0; uxq = 0.0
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
                wq += w_adj[gid] * phk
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
                end
            end
            wq == 0.0 && continue
            Tbase = is_box ? semquad_base_T(pr, y) : semquad_base_T(pr, g, x, y)
            Tq = Tbase + thn_q
            rho = if has_rcp_fun
                Float64(rho_cp_fun(x, y, Tq))
            elseif rho_ref !== nothing
                Float64(rho_ref(h))
            elseif rho_cp_eff
                max(1.0 - Tq, 1.0e-6)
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
            #   int (1 + lat_cp) * rho * w_adj * (dthx * dux + dthz * duz) dV
            c_adv = (1.0 + lat_cp) * rho * wq * w
            fx_u = c_adv * dthx
            fz_u = c_adv * dthz
            # Minus base-state advection -F_base(du) contribution to gu:
            #   F_base = -int rho * (du . grad Tbar) * phi dV  ->  -F_base adds +rho * w_adj * grad Tbar
            if nodal_weak_base
                dTbx = 0.0; dTby = 0.0
                @inbounds for k in 1:nv
                    tbk = tb_loc[k]
                    dTbx += tbk * gx[k]
                    dTby += tbk * gz[k]
                end
                fx_u += (rho * wq * w) * dTbx
                fz_u += (rho * wq * w) * dTby
            elseif is_box
                dTb_dz = semquad_base_gradient(pr, y)
                fz_u += (rho * wq * w) * dTb_dz
            else
                dTb_dh = semquad_base_gradient(pr, g, x, y)
                ghx, ghy = grad_height(g, x, y)
                fx_u += (rho * wq * w) * dTb_dh * ghx
                fz_u += (rho * wq * w) * dTb_dh * ghy
            end
            # Latent advective source: F_lat = -sum Li Gamma_z * ugh -> -F_lat adds +lat_z_coef * ugh
            if lat_z_coef != 0.0
                if is_box
                    fz_u += (lat_z_coef * wq * w)
                else
                    ghx, ghy = grad_height(g, x, y)
                    fx_u += (lat_z_coef * wq * w) * ghx
                    fz_u += (lat_z_coef * wq * w) * ghy
                end
            end
            # Adiabatic heating: F_ad = -Di * rho_ad * Tq * ugh -> -F_ad adds +Di * rho_ad * Tq * ugh
            if do_adiab
                rho_ad = has_ar_fun ? Float64(alpha_rho_fun(x, y, Tq)) :
                         (pr.refstate === nothing ? 1.0 : Float64(semquad_rho(pr.refstate, h)))
                cad = pr.Di * rho_ad * Tq * wq * w
                if is_box
                    fz_u += cad
                else
                    ghx, ghy = grad_height(g, x, y)
                    fx_u += cad * ghx
                    fz_u += cad * ghy
                end
            end
            @inbounds for k in 1:nv
                gid = ids[k]
                phk = phi[k]
                gu[gid] += fx_u * phk
                gu[N + gid] += fz_u * phk
            end
            # Minus viscous dissipation -dF_diss(du, dth) transpose
            if do_diss
                exz = 0.5 * (duxdz + duzdx)
                ephi = is_axisym ? (uxq / x) : 0.0
                eed = duxdx * duxdx + duzdz * duzdz + ephi * ephi + 2.0 * exz * exz
                tr_u = pr.deviatoric ? (duxdx + duzdz + ephi) : 0.0
                if pr.deviatoric
                    eed -= (1.0 / 3.0) * tr_u * tr_u
                end
                eta_q = Float64(eta_fun(x, y))
                # Coefficient multiplying `inner_e = duxdx*ddxdx + duzdz*ddzdz + ephi*dephi + 2*exz*dexz`
                # and `-(2/3) tr_u * tr_du`:
                #   dF_diss = c_di * (2 * eta_q * (2*inner_e - (2/3)*tr_u*tr_du) + 2*deta_eps*(0.5*inner_e/edot)*eed) * w
                edot = sqrt(max(0.5 * (duxdx * duxdx + duzdz * duzdz + ephi * ephi +
                                       2.0 * exz * exz), 0.0))
                ce_inner = 4.0 * eta_q
                if deta_eps_fun !== nothing && edot > 0.0
                    ce_inner += (Float64(deta_eps_fun(x, y, edot)) / edot) * eed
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
                if deta_T_fun !== nothing
                    cth = fac * (2.0 * Float64(deta_T_fun(x, y)) * eed)
                    @inbounds for k in 1:nv
                        gth_diss[ids[k]] += cth * phi[k]
                    end
                end
                if need_p
                    pq = 0.0
                    if is_dgp
                        _dgp_basis!(pvals, (sp::SemDGP).p, (x - xc) * inv_sx, (y - yc) * inv_sy)
                        @inbounds for lp in 1:length(pvals)
                            pq += pfull[pids[lp]] * pvals[lp]
                        end
                        cp_q = fac * (2.0 * Float64(dp_fun(x, y, edot, pq)) * eed)
                        @inbounds for lp in 1:length(pvals)
                            gp_diss[pids[lp]] += cp_q * pvals[lp]
                        end
                    else
                        @inbounds for b in 1:q1, a in 1:q1
                            lp = (b - 1) * q1 + a
                            pq += pfull[pids[lp]] * fd.phi_p[a, qx] * fd.phi_p[b, qy]
                        end
                        cp_q = fac * (2.0 * Float64(dp_fun(x, y, edot, pq)) * eed)
                        @inbounds for b in 1:q1, a in 1:q1
                            lp = (b - 1) * q1 + a
                            gp_diss[pids[lp]] += cp_q * fd.phi_p[a, qx] * fd.phi_p[b, qy]
                        end
                    end
                end
            end
        end
    end
    return gu, gth_diss, gp_diss
end

"""
    semquad_adjoint_jtvp(ctx, theta, ufull, lambda, Mv;
                         N, sq, q, pr, Kred=nothing, applyKtan_T=nothing,
                         Mv_x=nothing, Mv_phase=nothing, Mv_buoy=nothing,
                         rho_cp_fun=nothing, alpha_rho_fun=nothing) -> Vector{Float64}

Exact matrix-free transpose Jacobian-vector product `J' * lambda` corresponding
to `semquad_step_jvp` at the nonlinear state that produced `ctx`, with
`lambda = [lu; lp; lth]` in the reduced `(u, p, theta)` unknowns (`nf + nfp + nt`).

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
                              alpha_rho_fun::Union{Nothing,Function}=nothing)
    ctx.latent_implicit && throw(ArgumentError(
        "semquad_adjoint_jtvp does not support latent_scheme=:implicit; " *
        "build ctx with latent_scheme=:lagged"))
    nf, nfp, nt = ctx.nf, ctx.nfp, ctx.nt
    Cu, Cp, Cfree = ctx.sys.Cu, ctx.sys.Cp, ctx.parts.Cfree
    Kred_jac = Kred === nothing ? ctx.sys.Kred : Kred
    Bt_jac = ctx.sys.Kp_red === nothing ? ctx.sys.Bt : (ctx.sys.Bt + ctx.sys.Kp_red)
    lu = lambda[1:nf]
    lp = lambda[(nf + 1):(nf + nfp)]
    lth = lambda[(nf + nfp + 1):(nf + nfp + nt)]

    v_u = Cu * lu
    w_th = Cfree * lth
    g = sq.geom

    # 1. Row u of J' * lambda:
    #    -Ktan' * lu - Bs' * lp + (d r_E / d u)' * lth
    Ktlu = if applyKtan_T !== nothing
        tmp = Vector{Float64}(undef, nf)
        applyKtan_T(tmp, lu)
        tmp
    else
        transpose(Kred_jac) * lu
    end
    gu_E, gth_diss, gp_diss = _semquad_adj_energy_u_T(
        sq, pr, theta, ctx.theta_n, ufull, w_th;
        eta_fun=ctx.eta_fun, deta_T_fun=ctx.deta_T_fun,
        deta_eps_fun=ctx.deta_eps_fun,
        dp_fun=ctx.dp_fun,
        pfull=hasproperty(ctx, :pfull) ? ctx.pfull : nothing,
        sp=hasproperty(ctx, :sp) ? ctx.sp : nothing,
        phases=ctx.phases, latent_implicit=ctx.latent_implicit,
        rho_cp_fun=rho_cp_fun, alpha_rho_fun=alpha_rho_fun)
    yu = -Ktlu - (transpose(ctx.sys.Bs) * lp) + (Cu' * gu_E)

    # 2. Row p of J' * lambda:
    #    -(Bt + Kp)' * lu + (d r_E / d p)' * lth
    yp = -(transpose(Bt_jac) * lu)
    if gp_diss !== nothing
        yp .+= Cp' * gp_diss
    end

    # 3. Row theta of J' * lambda:
    #    (d r_S / d theta)' * lu + Ar' * lth + gth_diss_red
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
    return vcat(yu, yp, yth)
end

"""
    solve_semquad_adjoint_steady(ss, qt, pr, theta, ux, uz, pv, make_eta,
                                 dPhi_du, dPhi_dp, dPhi_dtheta;
                                 theta_n=theta, theta_nm1=theta,
                                 dt=1.0e30, dt_prev=dt, firststep=true,
                                 tol=1.0e-10, krylov=80, restart=30,
                                 phases=PhaseTransition[],
                                 comp_buoy=nothing, make_buoy=nothing,
                                 rho_cp_fun=nothing, alpha_rho_fun=nothing,
                                 K_extra=nothing, heating_scale=1.0)
        -> NamedTuple{(:lambda, :lu, :lp, :lth, :lambda_u, :lambda_p,
                       :lambda_theta, :rel, :iters, :ctx)}

Solve the discrete coupled adjoint linear system `J' * lambda = dPhi_dx` at
state `(theta, ux, uz, pv)` using upper block-triangular preconditioned GMRES
(mirroring [`semquad_step_newton`](@ref)'s lower block-triangular preconditioner).

`dPhi_du` (length `2 * sq.N`), `dPhi_dp` (length `ss.sp.N`), and `dPhi_dtheta`
(length `sq.N`) are the partial derivatives of the scalar objective `Phi` w.r.t.
the full nodal fields `(u, p, theta)`; they are automatically restricted to the
conforming reduced space via `(Cu', Cp', Cfree')`.  Pass a large `dt` (default
`1e30`) for steady-state solves or the exact time-step `(dt, dt_prev, firststep,
theta_n, theta_nm1)` for single-step adjoints.
"""
function solve_semquad_adjoint_steady(ss::SemStokes, qt::Quadtree, pr::Params,
                                      theta::Vector{Float64},
                                      ux::Vector{Float64}, uz::Vector{Float64},
                                      pv::Vector{Float64},
                                      make_eta::Function,
                                      dPhi_du::Vector{Float64},
                                      dPhi_dp::Vector{Float64},
                                      dPhi_dtheta::Vector{Float64};
                                      theta_n::Vector{Float64}=theta,
                                      theta_nm1::Vector{Float64}=theta,
                                      dt::Float64=1.0e30,
                                      dt_prev::Float64=dt,
                                      firststep::Bool=true,
                                      tol::Float64=1.0e-10,
                                      krylov::Int=80, restart::Int=30,
                                      phases::Vector{PhaseTransition}=PhaseTransition[],
                                      comp_buoy::Union{Nothing,Function}=nothing,
                                      make_buoy::Union{Nothing,Function}=nothing,
                                      rho_cp_fun::Union{Nothing,Function}=nothing,
                                      alpha_rho_fun::Union{Nothing,Function}=nothing,
                                      K_extra::Union{Nothing,SparseMatrixCSC{Float64,Int}}=nothing,
                                      heating_scale::Float64=1.0)
    sq = ss.su
    N = sq.N
    g = sq.geom
    length(dPhi_du) == 2 * N || throw(ArgumentError("dPhi_du must have length 2*N = $(2*N)"))
    length(dPhi_dp) == ss.sp.N || throw(ArgumentError("dPhi_dp must have length sp.N = $(ss.sp.N)"))
    length(dPhi_dtheta) == N || throw(ArgumentError("dPhi_dtheta must have length N = $N"))

    leaves = Set(qt.leaves)
    ufull = vcat(ux, uz)
    ctx = _semquad_step_residual_ctx(
        ss, qt, pr, theta_nm1, theta_n, theta, ufull, pv, make_eta, leaves;
        dt=dt, dt_prev=dt_prev, firststep=firststep,
        phases=phases, latent_scheme=:lagged,
        comp_buoy=comp_buoy, make_buoy=make_buoy,
        rho_cp_fun=rho_cp_fun, alpha_rho_fun=alpha_rho_fun,
        K_extra=K_extra, heating_scale=heating_scale, use_mg=false)
    return _solve_adjoint_from_ctx(ctx, ss, qt, pr, theta, ufull,
                                   dPhi_du, dPhi_dp, dPhi_dtheta;
                                   tol=tol, krylov=krylov, restart=restart,
                                   rho_cp_fun=rho_cp_fun,
                                   alpha_rho_fun=alpha_rho_fun)
end

function _solve_adjoint_from_ctx(ctx, ss::SemStokes, qt::Quadtree, pr::Params,
                                 theta::Vector{Float64}, ufull::Vector{Float64},
                                 dPhi_du::Vector{Float64},
                                 dPhi_dp::Vector{Float64},
                                 dPhi_dtheta::Vector{Float64};
                                 tol::Float64=1.0e-10,
                                 krylov::Int=80, restart::Int=30,
                                 rho_cp_fun::Union{Nothing,Function}=nothing,
                                 alpha_rho_fun::Union{Nothing,Function}=nothing)
    sq = ss.su
    N = sq.N
    g = sq.geom
    nf, nfp, nt = ctx.nf, ctx.nfp, ctx.nt
    Cu, Cp, Cfree = ctx.sys.Cu, ctx.sys.Cp, ctx.parts.Cfree

    rhs_u = Cu' * dPhi_du
    rhs_p = Cp' * dPhi_dp
    rhs_th = Cfree' * dPhi_dtheta
    rhs = vcat(rhs_u, rhs_p, rhs_th)

    if norm(rhs) == 0.0
        lam = zeros(Float64, nf + nfp + nt)
        return (lambda=lam, lu=zeros(Float64, nf), lp=zeros(Float64, nfp),
                lth=zeros(Float64, nt),
                lambda_u=zeros(Float64, 2 * N),
                lambda_p=zeros(Float64, ss.sp.N),
                lambda_theta=zeros(Float64, N),
                rel=0.0, iters=0, ctx=ctx)
    end

    if g isa CartesianBox
        Mv_x = nothing
        Mv = buoyancy_mass_matrix(sq, pr)
    else
        Mv_x, Mv = _semquad_mapped_buoyancy_masses(sq, pr)
    end
    Mv_phase = _semquad_step_phase_tangent_mass(sq, qt, pr, ctx.phases, theta)
    Mv_buoy = ctx.dbuoy_dth_fn === nothing ? nothing :
              _semquad_step_buoy_tangent_mass(sq, ctx.dbuoy_dth_fn)

    # Transpose saddle LU `[Kred' Bs'; (Bt+Kp)' 0]` and transpose energy LU `Ar'`
    Bt_jac = ctx.sys.Kp_red === nothing ? ctx.sys.Bt : (ctx.sys.Bt + ctx.sys.Kp_red)
    ST = [transpose(ctx.sys.Kred) transpose(ctx.sys.Bs);
          transpose(Bt_jac) spzeros(Float64, nfp, nfp)]
    dmax = maximum(abs, diag(ST)) + 1.0
    ST_lu = lu(ST + (1.0e-12 * dmax) * I)
    FArT = lu(SparseMatrixCSC{Float64,Int}(transpose(ctx.parts.Ar)))

    jtvp = x -> semquad_adjoint_jtvp(ctx, theta, ufull, x, Mv;
                                     N=N, sq=sq, q=ss.q, pr=pr,
                                     Mv_x=Mv_x, Mv_phase=Mv_phase, Mv_buoy=Mv_buoy,
                                     rho_cp_fun=rho_cp_fun,
                                     alpha_rho_fun=alpha_rho_fun)
    # Upper block-triangular preconditioner:
    #   1) solve Ar' * z_th = b_th
    #   2) solve -S' * [z_u; z_p] = [b_u - (d r_E / du)' z_th; b_p]
    precond = b -> begin
        z = zeros(Float64, nf + nfp + nt)
        zth = FArT \ b[(nf + nfp + 1):end]
        z[(nf + nfp + 1):end] = zth
        gu_E, _, gp_diss = _semquad_adj_energy_u_T(
            sq, pr, theta, ctx.theta_n, ufull, Cfree * zth;
            eta_fun=ctx.eta_fun, deta_T_fun=ctx.deta_T_fun,
            deta_eps_fun=ctx.deta_eps_fun,
            dp_fun=ctx.dp_fun,
            pfull=hasproperty(ctx, :pfull) ? ctx.pfull : nothing,
            sp=hasproperty(ctx, :sp) ? ctx.sp : nothing,
            phases=ctx.phases, latent_implicit=ctx.latent_implicit,
            rho_cp_fun=rho_cp_fun, alpha_rho_fun=alpha_rho_fun)
        rhs_p_adj = gp_diss === nothing ? -b[(nf + 1):(nf + nfp)] :
                    -(b[(nf + 1):(nf + nfp)] .- Cp' * gp_diss)
        rhs_sad = vcat(-(b[1:nf] .- Cu' * gu_E), rhs_p_adj)
        sol_s = ST_lu \ rhs_sad
        z[1:nf] = sol_s[1:nf]
        z[(nf + 1):(nf + nfp)] = sol_s[(nf + 1):end]
        return z
    end

    lam, rel, nit = gmres_restarted(jtvp, rhs; precond=precond,
                                    tol=tol, maxit=krylov, restart=restart)
    lu_v = lam[1:nf]
    lp_v = lam[(nf + 1):(nf + nfp)]
    lth_v = lam[(nf + nfp + 1):end]
    return (lambda=lam, lu=lu_v, lp=lp_v, lth=lth_v,
            lambda_u=Cu * lu_v, lambda_p=Cp * lp_v, lambda_theta=Cfree * lth_v,
            rel=rel, iters=nit, ctx=ctx)
end

"""
    solve_semquad_adjoint_transient(ss, qt, pr, theta0, trajectory, make_eta,
                                    dPhi_du_list, dPhi_dp_list, dPhi_dtheta_list;
                                    tol=1.0e-10, krylov=80, restart=30,
                                    phases=PhaseTransition[],
                                    comp_buoy=nothing, make_buoy=nothing,
                                    rho_cp_fun=nothing, alpha_rho_fun=nothing,
                                    K_extra=nothing)
        -> NamedTuple{(:adjoints, :grad_theta0, :max_rel)}

Reverse-mode checkpointed discrete adjoint solver over a forward transient
trajectory `trajectory = [(theta=..., ux=..., uz=..., pv=..., dt=...), ...]`
of length `Nsteps` (step 1 uses Backward Euler from `theta0`; steps `n >= 2`
use BDF2 with `(dt_n, dt_{n-1})`, matching `semquad_step_newton`).

Returns:
- `adjoints`: `Vector` of length `Nsteps` containing each step's adjoint solve
  result (`lambda_u`, `lambda_p`, `lambda_theta`, `ctx`, `rel`, `iters`).
- `grad_theta0`: exact discrete gradient `dPhi / d(theta0)` (length `sq.N`)
  accounting for both the Backward Euler term at step 1 and the BDF2 `theta_nm1`
  term at step 2.
- `max_rel`: maximum relative GMRES residual across all reverse steps.

Note: lagged-`theta_n` energy-operator coefficients (`heating_adiabatic`,
`rho_cp`, `rho_heating`, `T`-dependent `k_fun`, or lagged phase latent heat)
are treated as frozen per step in the reverse sweep (exact for constant-property
Boussinesq convection and temperature-/strain-rate-dependent viscosity).
"""
function solve_semquad_adjoint_transient(ss::SemStokes, qt::Quadtree, pr::Params,
                                         theta0::Vector{Float64},
                                         trajectory::AbstractVector,
                                         make_eta::Function,
                                         dPhi_du_list::AbstractVector,
                                         dPhi_dp_list::AbstractVector,
                                         dPhi_dtheta_list::AbstractVector;
                                         tol::Float64=1.0e-10,
                                         krylov::Int=80, restart::Int=30,
                                         phases::Vector{PhaseTransition}=PhaseTransition[],
                                         comp_buoy::Union{Nothing,Function}=nothing,
                                         make_buoy::Union{Nothing,Function}=nothing,
                                         rho_cp_fun::Union{Nothing,Function}=nothing,
                                         alpha_rho_fun::Union{Nothing,Function}=nothing,
                                         K_extra::Union{Nothing,SparseMatrixCSC{Float64,Int}}=nothing)
    Nsteps = length(trajectory)
    Nsteps >= 1 || throw(ArgumentError("trajectory must be non-empty"))
    length(dPhi_du_list) == Nsteps && length(dPhi_dp_list) == Nsteps &&
        length(dPhi_dtheta_list) == Nsteps ||
        throw(ArgumentError("dPhi_*_list lengths must match length(trajectory) ($Nsteps)"))
    sq = ss.su
    N = sq.N
    leaves = Set(qt.leaves)
    adjoints = Vector{Any}(undef, Nsteps)
    max_rel = 0.0

    # Reverse sweep n = Nsteps, ..., 1
    next1_M_lth = zeros(Float64, N)   # c_b^{n+1} * (M^{n+1})' * lambda_theta^{n+1}
    next2_M_lth = zeros(Float64, N)   # c_c^{n+2} * (M^{n+2})' * lambda_theta^{n+2}
    cb_1 = 0.0; M_1 = nothing; lth_1 = zeros(Float64, N)
    cc_2 = 0.0; M_2 = nothing; lth_2 = zeros(Float64, N)

    for n in Nsteps:-1:1
        st = trajectory[n]
        th_n = n == 1 ? theta0 : trajectory[n - 1].theta
        th_nm1 = n <= 2 ? theta0 : trajectory[n - 2].theta
        dt_n = Float64(st.dt)
        dt_prev = n == 1 ? dt_n : Float64(trajectory[n - 1].dt)
        firststep = (n == 1)
        ufull = vcat(st.ux, st.uz)
        ctx = _semquad_step_residual_ctx(
            ss, qt, pr, th_nm1, th_n, st.theta, ufull, st.pv, make_eta, leaves;
            dt=dt_n, dt_prev=dt_prev, firststep=firststep,
            phases=phases, latent_scheme=:lagged,
            comp_buoy=comp_buoy, make_buoy=make_buoy,
            rho_cp_fun=rho_cp_fun, alpha_rho_fun=alpha_rho_fun,
            K_extra=K_extra, use_mg=false)
        # Augmented energy RHS from future BDF2 levels (n+1 and n+2):
        #   dPhi/dtheta^n + c_b^{n+1} M_{n+1}' lth_{n+1} - c_c^{n+2} M_{n+2}' lth_{n+2}
        dth_rhs = copy(dPhi_dtheta_list[n])
        if n <= Nsteps - 1
            dth_rhs .+= next1_M_lth
        end
        if n <= Nsteps - 2
            dth_rhs .-= next2_M_lth
        end
        adj = _solve_adjoint_from_ctx(ctx, ss, qt, pr, st.theta, ufull,
                                      dPhi_du_list[n], dPhi_dp_list[n], dth_rhs;
                                      tol=tol, krylov=krylov, restart=restart,
                                      rho_cp_fun=rho_cp_fun,
                                      alpha_rho_fun=alpha_rho_fun)
        adjoints[n] = adj
        max_rel = max(max_rel, adj.rel)

        # Shift reverse BDF2 mass-coupling terms for step n - 1
        # At step n - 1: future step 1 is n (coeff cb_n), future step 2 is n + 1 (coeff cc_{n+1})
        if n == 2
            cc_2 = ctx.parts.cc
            M_2 = ctx.parts.M
            lth_2 = adj.lambda_theta
        elseif n == 1
            cb_1 = ctx.parts.cb
            M_1 = ctx.parts.M
            lth_1 = adj.lambda_theta
        end
        if n >= 2
            if n <= Nsteps - 1
                adj_np1 = adjoints[n + 1]
                next2_M_lth = adj_np1.ctx.parts.cc * (transpose(adj_np1.ctx.parts.M) * adj_np1.lambda_theta)
            else
                fill!(next2_M_lth, 0.0)
            end
            next1_M_lth = ctx.parts.cb * (transpose(ctx.parts.M) * adj.lambda_theta)
        end
    end

    # Gradient w.r.t. initial condition theta0 (enters step 1 via -cb_1 M_1 theta0
    # and step 2 via +cc_2 M_2 theta0)
    grad_theta0 = cb_1 * (transpose(M_1) * lth_1)
    if M_2 !== nothing && cc_2 != 0.0
        grad_theta0 .-= cc_2 * (transpose(M_2) * lth_2)
    end
    return (adjoints=adjoints, grad_theta0=grad_theta0, max_rel=max_rel)
end

"""
    semquad_sensitivity_gradient(ss, qt, pr, states, adjoints, make_eta,
                                 param::Symbol;
                                 theta0=nothing, dPhi_dm_partial=0.0,
                                 eps=1.0e-6, phases=PhaseTransition[],
                                 comp_buoy=nothing, make_buoy=nothing,
                                 rho_cp_fun=nothing, alpha_rho_fun=nothing,
                                 K_extra=nothing)

Compute the exact discrete total derivative `dPhi/dm = dPhi_partial/dm - sum_n lambda_n' * (dR_n/dm)`
from solved forward `states` and reverse `adjoints` (a single state/adjoint
NamedTuple for steady-state, or matching vectors for a transient trajectory).

Supported `param` targets:
- `:Ra`: scalar Rayleigh-number sensitivity `Float64`.
- `:H`: scalar internal-heating sensitivity `Float64`.
- `:Twall_bot`: scalar bottom-wall temperature sensitivity `Float64` (any direct
  dependence of `Phi` on the Dirichlet wall values of `theta` should be included
  in `dPhi_dm_partial`).
- `:eta_field`: nodal viscosity sensitivity field `Vector{Float64}` of length
  `sq.N` (`dPhi / d(eta_a)` for `eta(x,y) -> eta(x,y) + delta_eta_a * phi_a(x,y)`),
  computed analytically in one `O(nleaves)` quadrature loop with zero extra solves.
"""
function semquad_sensitivity_gradient(ss::SemStokes, qt::Quadtree, pr::Params,
                                      states, adjoints,
                                      make_eta::Function,
                                      param::Symbol;
                                      theta0::Union{Nothing,Vector{Float64}}=nothing,
                                      dPhi_dm_partial::Union{Real,Vector{Float64}}=0.0,
                                      eps::Float64=1.0e-6,
                                      phases::Vector{PhaseTransition}=PhaseTransition[],
                                      comp_buoy::Union{Nothing,Function}=nothing,
                                      make_buoy::Union{Nothing,Function}=nothing,
                                      rho_cp_fun::Union{Nothing,Function}=nothing,
                                      alpha_rho_fun::Union{Nothing,Function}=nothing,
                                      K_extra::Union{Nothing,SparseMatrixCSC{Float64,Int}}=nothing)
    param in (:Ra, :H, :Twall_bot, :eta_field) ||
        throw(ArgumentError("semquad_sensitivity_gradient: param must be :Ra, :H, :Twall_bot, or :eta_field (got :$param)"))
    st_list = states isa AbstractVector ? states : [states]
    adj_list = adjoints isa AbstractVector ? adjoints : [adjoints]
    Nsteps = length(st_list)
    length(adj_list) == Nsteps ||
        throw(ArgumentError("states ($Nsteps) and adjoints ($(length(adj_list))) lengths must match"))
    sq = ss.su
    N = sq.N
    leaves = Set(qt.leaves)

    if param === :eta_field
        grad = dPhi_dm_partial isa Vector{Float64} ? copy(dPhi_dm_partial) :
               fill(Float64(dPhi_dm_partial), N)
        # Since r_S = Cu' (fv - K(eta) u + Bm' p), d r_S / d eta_a = -Cu' K(phi_a) u,
        # so -lambda_u' * (d r_S / d eta_a) = +int 2 (eps'(u) : eps(lambda_u)) phi_a dV!
        for n in 1:Nsteps
            st = st_list[n]; adj = adj_list[n]
            uf = vcat(st.ux, st.uz)
            grad .+= _semquad_adj_eta_kernel(sq, ss.q, pr, uf, adj.lambda_u;
                                             w_th=adj.lambda_theta)
        end
        return grad
    end

    # Scalar parameter sensitivity via centered residual derivative dR/dm at fixed state
    # (zero linear solves; exact to O(eps^2) ~ 1e-12 for linear/smooth parameter dependence).
    function _perturb_pr(pr0::Params, delta::Float64)
        if param === :Ra
            return Params(pr0.Ra + delta, pr0.H, pr0.H_half_life, pr0.eta_law,
                          pr0.deta_T, pr0.eta_b, pr0.eta_c, pr0.eta_E, pr0.eta_T0,
                          pr0.yield_c, pr0.yield_phi, pr0.yield_taumax,
                          pr0.yield_eps_min, pr0.yield_damper, pr0.eta_const,
                          pr0.eta_min, pr0.eta_max, pr0.bc, pr0.supg,
                          pr0.eta_soft, pr0.div_penalty, pr0.eta_custom,
                          pr0.eta_multiplier, pr0.rho_multiplier,
                          pr0.shear_modulus,
                          pr0.wall_u, pr0.wall_un, pr0.wall_t, pr0.wall_tn,
                          pr0.rho_heating, pr0.rho_cp, pr0.tosi, pr0.Di,
                          pr0.heating_adiabatic, pr0.heating_dissipation,
                          pr0.refstate, pr0.rho_ref_weight,
                          pr0.compress_p, pr0.compress_gamma,
                          pr0.Twall_top, pr0.Twall_bot, pr0.side_thermal,
                          pr0.Twall_left, pr0.Twall_right, pr0.deviatoric,
                          pr0.latent_L, pr0.latent_mode,
                          pr0.comp_Ad, pr0.comp_Ed, pr0.comp_Vd,
                          pr0.comp_As, pr0.comp_Es, pr0.comp_Vs,
                          pr0.comp_n, pr0.comp_Tcut, pr0.comp_eps_min, pr0.comp_rule,
                          pr0.yield_c_grad, pr0.yield_mu_grad,
                          pr0.weak_f, pr0.weak_eps_ref, pr0.weak_heal_time, pr0.weak_mode,
                          pr0.wall_bc, pr0.eta_ref, pr0.maxwell_corotation,
                          pr0.comp_B, pr0.deta_C,
                          pr0.top_thermal, pr0.bot_thermal, pr0.qwall_top, pr0.qwall_bot,
                          pr0.robin_alpha_top, pr0.robin_alpha_bot,
                          pr0.k_fun, pr0.H_fun, pr0.G_fun,
                          pr0.peierls_A, pr0.peierls_E, pr0.peierls_V,
                          pr0.peierls_sigma, pr0.peierls_p, pr0.peierls_q, pr0.peierls_n,
                          pr0.maxwell_vep, pr0.maxwell_corot_load,
                          pr0.grain_m, pr0.grain_p, pr0.grain_k, pr0.grain_E, pr0.grain_V,
                          pr0.grain_recryst, pr0.grain_min, pr0.grain_max, pr0.grain_d0)
        elseif param === :H
            return Params(pr0.Ra, pr0.H + delta, pr0.H_half_life, pr0.eta_law,
                          pr0.deta_T, pr0.eta_b, pr0.eta_c, pr0.eta_E, pr0.eta_T0,
                          pr0.yield_c, pr0.yield_phi, pr0.yield_taumax,
                          pr0.yield_eps_min, pr0.yield_damper, pr0.eta_const,
                          pr0.eta_min, pr0.eta_max, pr0.bc, pr0.supg,
                          pr0.eta_soft, pr0.div_penalty, pr0.eta_custom,
                          pr0.eta_multiplier, pr0.rho_multiplier,
                          pr0.shear_modulus,
                          pr0.wall_u, pr0.wall_un, pr0.wall_t, pr0.wall_tn,
                          pr0.rho_heating, pr0.rho_cp, pr0.tosi, pr0.Di,
                          pr0.heating_adiabatic, pr0.heating_dissipation,
                          pr0.refstate, pr0.rho_ref_weight,
                          pr0.compress_p, pr0.compress_gamma,
                          pr0.Twall_top, pr0.Twall_bot, pr0.side_thermal,
                          pr0.Twall_left, pr0.Twall_right, pr0.deviatoric,
                          pr0.latent_L, pr0.latent_mode,
                          pr0.comp_Ad, pr0.comp_Ed, pr0.comp_Vd,
                          pr0.comp_As, pr0.comp_Es, pr0.comp_Vs,
                          pr0.comp_n, pr0.comp_Tcut, pr0.comp_eps_min, pr0.comp_rule,
                          pr0.yield_c_grad, pr0.yield_mu_grad,
                          pr0.weak_f, pr0.weak_eps_ref, pr0.weak_heal_time, pr0.weak_mode,
                          pr0.wall_bc, pr0.eta_ref, pr0.maxwell_corotation,
                          pr0.comp_B, pr0.deta_C,
                          pr0.top_thermal, pr0.bot_thermal, pr0.qwall_top, pr0.qwall_bot,
                          pr0.robin_alpha_top, pr0.robin_alpha_bot,
                          pr0.k_fun, pr0.H_fun, pr0.G_fun,
                          pr0.peierls_A, pr0.peierls_E, pr0.peierls_V,
                          pr0.peierls_sigma, pr0.peierls_p, pr0.peierls_q, pr0.peierls_n,
                          pr0.maxwell_vep, pr0.maxwell_corot_load,
                          pr0.grain_m, pr0.grain_p, pr0.grain_k, pr0.grain_E, pr0.grain_V,
                          pr0.grain_recryst, pr0.grain_min, pr0.grain_max, pr0.grain_d0)
        else # :Twall_bot
            return Params(pr0.Ra, pr0.H, pr0.H_half_life, pr0.eta_law,
                          pr0.deta_T, pr0.eta_b, pr0.eta_c, pr0.eta_E, pr0.eta_T0,
                          pr0.yield_c, pr0.yield_phi, pr0.yield_taumax,
                          pr0.yield_eps_min, pr0.yield_damper, pr0.eta_const,
                          pr0.eta_min, pr0.eta_max, pr0.bc, pr0.supg,
                          pr0.eta_soft, pr0.div_penalty, pr0.eta_custom,
                          pr0.eta_multiplier, pr0.rho_multiplier,
                          pr0.shear_modulus,
                          pr0.wall_u, pr0.wall_un, pr0.wall_t, pr0.wall_tn,
                          pr0.rho_heating, pr0.rho_cp, pr0.tosi, pr0.Di,
                          pr0.heating_adiabatic, pr0.heating_dissipation,
                          pr0.refstate, pr0.rho_ref_weight,
                          pr0.compress_p, pr0.compress_gamma,
                          pr0.Twall_top, pr0.Twall_bot + delta, pr0.side_thermal,
                          pr0.Twall_left, pr0.Twall_right, pr0.deviatoric,
                          pr0.latent_L, pr0.latent_mode,
                          pr0.comp_Ad, pr0.comp_Ed, pr0.comp_Vd,
                          pr0.comp_As, pr0.comp_Es, pr0.comp_Vs,
                          pr0.comp_n, pr0.comp_Tcut, pr0.comp_eps_min, pr0.comp_rule,
                          pr0.yield_c_grad, pr0.yield_mu_grad,
                          pr0.weak_f, pr0.weak_eps_ref, pr0.weak_heal_time, pr0.weak_mode,
                          pr0.wall_bc, pr0.eta_ref, pr0.maxwell_corotation,
                          pr0.comp_B, pr0.deta_C,
                          pr0.top_thermal, pr0.bot_thermal, pr0.qwall_top, pr0.qwall_bot,
                          pr0.robin_alpha_top, pr0.robin_alpha_bot,
                          pr0.k_fun, pr0.H_fun, pr0.G_fun,
                          pr0.peierls_A, pr0.peierls_E, pr0.peierls_V,
                          pr0.peierls_sigma, pr0.peierls_p, pr0.peierls_q, pr0.peierls_n,
                          pr0.maxwell_vep, pr0.maxwell_corot_load,
                          pr0.grain_m, pr0.grain_p, pr0.grain_k, pr0.grain_E, pr0.grain_V,
                          pr0.grain_recryst, pr0.grain_min, pr0.grain_max, pr0.grain_d0)
        end
    end

    base_val = param === :Ra ? pr.Ra : (param === :H ? pr.H : pr.Twall_bot)
    dm = eps * max(abs(base_val), 1.0)
    pr_p = _perturb_pr(pr, dm)
    pr_m = _perturb_pr(pr, -dm)
    total = Float64(dPhi_dm_partial)
    for n in 1:Nsteps
        st = st_list[n]; adj = adj_list[n]
        uf = vcat(st.ux, st.uz)
        is_trans = hasproperty(st, :dt)
        dt_n = is_trans ? Float64(st.dt) : 1.0e30
        dt_prev = (is_trans && n > 1) ? Float64(st_list[n - 1].dt) : dt_n
        firststep = (n == 1)
        th_n = if !is_trans
            st.theta
        elseif n == 1
            theta0 === nothing ? st.theta : theta0
        else
            st_list[n - 1].theta
        end
        th_nm1 = if !is_trans
            st.theta
        elseif n <= 2
            theta0 === nothing ? st.theta : theta0
        else
            st_list[n - 2].theta
        end
        # Note: when `Twall_bot` is perturbed, the fixed boundary offset `parts.u0`
        # moves linearly in `Twall_bot`, so `theta_adj = theta - u0_0 + u0_pert`
        # keeps the reduced free unknowns `x_th` fixed while imposing the new BC!
        cp = _semquad_step_residual_ctx(
            ss, qt, pr_p, th_nm1, th_n, st.theta, uf, st.pv, make_eta, leaves;
            dt=dt_n, dt_prev=dt_prev, firststep=firststep,
            phases=phases, latent_scheme=:lagged,
            comp_buoy=comp_buoy, make_buoy=make_buoy,
            rho_cp_fun=rho_cp_fun, alpha_rho_fun=alpha_rho_fun,
            K_extra=K_extra, use_mg=false)
        cm = _semquad_step_residual_ctx(
            ss, qt, pr_m, th_nm1, th_n, st.theta, uf, st.pv, make_eta, leaves;
            dt=dt_n, dt_prev=dt_prev, firststep=firststep,
            phases=phases, latent_scheme=:lagged,
            comp_buoy=comp_buoy, make_buoy=make_buoy,
            rho_cp_fun=rho_cp_fun, alpha_rho_fun=alpha_rho_fun,
            K_extra=K_extra, use_mg=false)
        if param === :Twall_bot || (param === :H && pr.side_thermal === :fixed)
            # For inhomogeneous Dirichlet BC `theta = u0(m) + Cfree * x_th`,
            # holding the reduced unknowns `x_th` fixed means shifting the
            # current state AND any solved previous BDF2 levels (`n >= 2` for
            # `th_n`, `n >= 3` for `th_nm1`, leaving fixed `theta0` untouched).
            th_p = cp.parts.u0 + cp.parts.Cfree * st.theta[cp.parts.free]
            th_m = cm.parts.u0 + cm.parts.Cfree * st.theta[cm.parts.free]
            thn_p = (!is_trans || n >= 2) ?
                    (cp.parts.u0 + cp.parts.Cfree * th_n[cp.parts.free]) : th_n
            thn_m = (!is_trans || n >= 2) ?
                    (cm.parts.u0 + cm.parts.Cfree * th_n[cm.parts.free]) : th_n
            thnm1_p = (!is_trans || n >= 3) ?
                      (cp.parts.u0 + cp.parts.Cfree * th_nm1[cp.parts.free]) : th_nm1
            thnm1_m = (!is_trans || n >= 3) ?
                      (cm.parts.u0 + cm.parts.Cfree * th_nm1[cm.parts.free]) : th_nm1
            cp = _semquad_step_residual_ctx(
                ss, qt, pr_p, thnm1_p, thn_p, th_p, uf, st.pv, make_eta, leaves;
                dt=dt_n, dt_prev=dt_prev, firststep=firststep,
                phases=phases, latent_scheme=:lagged,
                comp_buoy=comp_buoy, make_buoy=make_buoy,
                rho_cp_fun=rho_cp_fun, alpha_rho_fun=alpha_rho_fun,
                K_extra=K_extra, use_mg=false)
            cm = _semquad_step_residual_ctx(
                ss, qt, pr_m, thnm1_m, thn_m, th_m, uf, st.pv, make_eta, leaves;
                dt=dt_n, dt_prev=dt_prev, firststep=firststep,
                phases=phases, latent_scheme=:lagged,
                comp_buoy=comp_buoy, make_buoy=make_buoy,
                rho_cp_fun=rho_cp_fun, alpha_rho_fun=alpha_rho_fun,
                K_extra=K_extra, use_mg=false)
        end
        rp = semquad_step_residual(cp, st.theta)
        rm = semquad_step_residual(cm, st.theta)
        dR_dm = (rp .- rm) ./ (2.0 * dm)
        total -= dot(adj.lambda, dR_dm)
    end
    return total
end
