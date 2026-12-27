# Analytic viscosity-via-Tbar contribution to `:H` sensitivity when the caller's
# `make_eta` closes over unperturbed `pr.H` (`make_eta_for_pr === nothing`):
#   d(eta)/dH = (deta/dT) * (dTbar/dH),
# contributing `+int 2 * (deta/dH) * (eps'(u_s) : eps(lambda_u)) dV` (plus the
# viscous dissipation term when `Di > 0 && heating_dissipation`).
function _semquad_adj_eta_dH(sq::SemQuad, q::Int, pr::Params,
                             pr_p::Params, pr_m::Params, dm::Float64,
                             u_stokes::Vector{Float64},
                             u_energy::Vector{Float64},
                             v::Vector{Float64},
                             w_th::Vector{Float64},
                             deta_T_fun::Union{Nothing,Function};
                             theta::Union{Nothing,Vector{Float64}}=nothing)::Float64
    N = sq.N
    p = sq.p
    n = p + 1
    fd = make_fedata(p, q)
    g = sq.geom
    is_box = g isa CartesianBox
    is_axisym = g isa AxisymmetricShell
    has_diss = pr.Di > 0.0 && pr.heating_dissipation
    use_default_dT = (deta_T_fun === nothing && theta !== nothing &&
                      pr.eta_law !== :const && pr.eta_law !== :tosi &&
                      pr.eta_law !== :composite)
    (deta_T_fun === nothing && !use_default_dT) && return 0.0
    c_di = has_diss ? (pr.Di / pr.Ra) : 0.0
    inv_2dm = 0.5 / dm
    tot = 0.0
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
                dTb_dH = (semquad_base_T(pr_p, y) - semquad_base_T(pr_m, y)) * inv_2dm
            else
                x, y = quad_point(lm, sq, lf, fd, qx, qy)
                w = quad_measure(lm, fd, qx, qy)
                dTb_dH = (semquad_base_T(pr_p, g, x, y) - semquad_base_T(pr_m, g, x, y)) * inv_2dm
            end
            dTb_dH == 0.0 && continue
            deta_dH = 0.0
            if deta_T_fun !== nothing
                deta_dH = Float64(deta_T_fun(x, y)) * dTb_dH
                deta_dH == 0.0 && continue
            end
            uxx = 0.0; uxz = 0.0; uzx = 0.0; uzz = 0.0; uxq = 0.0
            vxx = 0.0; vxz = 0.0; vzx = 0.0; vzz = 0.0; vxq = 0.0
            exx = 0.0; exz_g = 0.0; ezx = 0.0; ezz = 0.0; exq = 0.0; wq = 0.0
            thq = 0.0
            @inbounds for j in 1:n, i in 1:n
                k = (j - 1) * n + i
                gid = ids[k]
                phk = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                if is_box
                    gxk = fd.dphi_v[i, qx] * fd.phi_v[j, qy] * (2.0 / hx)
                    gzk = fd.phi_v[i, qx] * fd.dphi_v[j, qy] * (2.0 / hy)
                else
                    gxk, gzk = basis_grad(lm, fd, qx, qy, i, j)
                end
                ukx = u_stokes[gid]; ukz = u_stokes[N + gid]
                vkx = v[gid]; vkz = v[N + gid]
                uxx += ukx * gxk; uxz += ukx * gzk
                uzx += ukz * gxk; uzz += ukz * gzk
                vxx += vkx * gxk; vxz += vkx * gzk
                vzx += vkz * gxk; vzz += vkz * gzk
                if is_axisym
                    uxq += ukx * phk
                    vxq += vkx * phk
                end
                if has_diss
                    ekx = u_energy[gid]; ekz = u_energy[N + gid]
                    exx += ekx * gxk; exz_g += ekx * gzk
                    ezx += ekz * gxk; ezz += ekz * gzk
                    is_axisym && (exq += ekx * phk)
                    wq += w_th[gid] * phk
                end
                use_default_dT && (thq += theta[gid] * phk)
            end
            if use_default_dT
                hq = is_box ? y : height(g, x, y)
                deta_dH = _semquad_default_deta_T(g, pr, x, y, hq, thq) * dTb_dH
                deta_dH == 0.0 && continue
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
                ephi_e = is_axisym ? (exq / x) : 0.0
                exz_e = 0.5 * (exz_g + ezx)
                eed = exx * exx + ezz * ezz + ephi_e * ephi_e + 2.0 * exz_e * exz_e
                if pr.deviatoric
                    tr_e = exx + ezz + ephi_e
                    eed -= (1.0 / 3.0) * tr_e * tr_e
                end
                s += c_di * 2.0 * eed * wq
            end
            tot += deta_dH * s * w
        end
    end
    return tot
end

"""
    semquad_sensitivity_gradient(ss, qt, pr, states, adjoints, make_eta,
                                 param::Symbol;
                                 theta0=nothing, dPhi_dm_partial=0.0,
                                 eps=1.0e-6, mass_form=:anelastic,
                                 make_eta_for_pr=nothing,
                                 phases=PhaseTransition[],
                                 comp_buoy=nothing, make_buoy=nothing,
                                 rho_cp_fun=nothing, alpha_rho_fun=nothing,
                                 K_extra=nothing)

Compute the exact discrete total derivative `dPhi/dm = dPhi_partial/dm - sum_n lambda_n' * (dR_n/dm)`
from solved forward `states` and reverse `adjoints` (a single state/adjoint
NamedTuple for steady-state, or matching vectors for a transient trajectory).

Supported `param` targets:
- `:Ra`: scalar Rayleigh-number sensitivity `Float64`.
- `:H`: scalar internal-heating sensitivity `Float64` (automatically accounts
  for `d(eta)/dH = (deta/dT) * (dTbar/dH)`, or uses `make_eta_for_pr(pr_pert)`
  when supplied).
- `:Twall_bot`: scalar bottom-wall temperature sensitivity `Float64` (automatically
  includes boundary lifting `dot(dPhi_dtheta_raw, du0/dTwall_bot)` when stored on
  `adjoints`; any additional explicit `dPhi/dTwall_bot` goes in `dPhi_dm_partial`).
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
                                      t0::Float64=0.0,
                                      t_eval::Union{Nothing,Float64}=nothing,
                                      advection::Symbol=:galerkin,
                                      mass_form::Symbol=:anelastic,
                                      make_eta_for_pr::Union{Nothing,Function}=nothing,
                                      phases::Vector{PhaseTransition}=PhaseTransition[],
                                      comp_buoy::Union{Nothing,Function}=nothing,
                                      make_buoy::Union{Nothing,Function}=nothing,
                                      make_buoy_for_pr::Union{Nothing,Function}=nothing,
                                      rho_cp_fun::Union{Nothing,Function}=nothing,
                                      alpha_rho_fun::Union{Nothing,Function}=nothing,
                                      K_extra::Union{Nothing,SparseMatrixCSC{Float64,Int}}=nothing,
                                      mg_threads::Int=1,
                                      assemble_threads::Int=1)
    _validate_adjoint_physics(pr; mass_form=mass_form, advection=advection, phases=phases)
    param in (:Ra, :H, :Twall_bot, :eta_field) ||
        throw(ArgumentError("semquad_sensitivity_gradient: param must be :Ra, :H, :Twall_bot, or :eta_field (got :$param)"))
    if make_buoy !== nothing && make_buoy_for_pr === nothing && param in (:Ra, :H)
        throw(ArgumentError("semquad_sensitivity_gradient does not support :$param sensitivity with make_buoy !== nothing unless make_buoy_for_pr is supplied"))
    end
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
            u_s = _semquad_unproject_gauge(uf, sq, adj.ctx.sys.gauge, adj.ctx.sys.gauge_dof)
            u_e = hasproperty(adj.ctx, :u_energy) ? adj.ctx.u_energy : uf
            grad .+= _semquad_adj_eta_kernel(sq, ss.q, pr, u_s, adj.lambda_u;
                                             w_th=adj.lambda_theta, u_energy=u_e)
        end
        return grad
    end

    # Scalar parameter sensitivity via centered residual derivative dR/dm at fixed state
    # (zero linear solves; exact to O(eps^2) ~ 1e-12 for linear/smooth parameter dependence).
    function _perturb_pr(pr0::Params, delta::Float64)
        if param === :Ra
            return _copy_params(pr0; Ra=pr0.Ra + delta)
        elseif param === :H
            return _copy_params(pr0; H=pr0.H + delta)
        else # :Twall_bot
            return _copy_params(pr0; Twall_bot=pr0.Twall_bot + delta)
        end
    end

    base_val = param === :Ra ? pr.Ra : (param === :H ? pr.H : pr.Twall_bot)
    dm = eps * max(abs(base_val), 1.0)
    theta0_eff = theta0 !== nothing ? theta0 :
                 (Nsteps >= 1 && hasproperty(adj_list[1].ctx, :theta_n) ?
                  adj_list[1].ctx.theta_n : nothing)
    total = Float64(dPhi_dm_partial)
    t_acc = t0
    for n in 1:Nsteps
        st = st_list[n]; adj = adj_list[n]
        uf_raw = vcat(st.ux, st.uz)
        uf = _semquad_unproject_gauge(uf_raw, sq, adj.ctx.sys.gauge, adj.ctx.sys.gauge_dof)
        ctx_dt = hasproperty(adj.ctx, :dt) ? Float64(adj.ctx.dt) : nothing
        is_trans = hasproperty(st, :dt) || (ctx_dt !== nothing && ctx_dt < 1.0e20)
        dt_n = hasproperty(st, :dt) ? Float64(st.dt) : (ctx_dt !== nothing ? ctx_dt : 1.0e30)
        dt_prev = if hasproperty(st, :dt) && n > 1
            Float64(st_list[n - 1].dt)
        elseif hasproperty(adj.ctx, :dt_prev)
            Float64(adj.ctx.dt_prev)
        else
            dt_n
        end
        firststep = if hasproperty(adj.ctx, :parts) && hasproperty(adj.ctx.parts, :cc)
            adj.ctx.parts.cc == 0.0
        else
            (n == 1)
        end
        t_n = if t_eval !== nothing && Nsteps == 1
            t_eval
        elseif hasproperty(adj, :t_eval) && adj.t_eval !== nothing
            Float64(adj.t_eval)
        elseif is_trans
            t_acc += dt_n
            t_acc
        else
            0.0
        end
        pr_n, hs_default = _adjoint_step_params(pr, t_n)
        hs_n = hasproperty(adj.ctx, :heating_scale) ? Float64(adj.ctx.heating_scale) : hs_default
        adv_n = hasproperty(adj.ctx, :advection) ? adj.ctx.advection : advection
        pr_p = _perturb_pr(pr_n, dm)
        pr_m = _perturb_pr(pr_n, -dm)
        mk_p = make_eta_for_pr === nothing ? make_eta : make_eta_for_pr(pr_p)
        mk_m = make_eta_for_pr === nothing ? make_eta : make_eta_for_pr(pr_m)
        mb_p = make_buoy_for_pr === nothing ? make_buoy : make_buoy_for_pr(pr_p)
        mb_m = make_buoy_for_pr === nothing ? make_buoy : make_buoy_for_pr(pr_m)
        th_n = if !is_trans
            st.theta
        elseif n == 1
            theta0_eff === nothing ? st.theta : theta0_eff
        else
            st_list[n - 1].theta
        end
        th_nm1 = if !is_trans
            st.theta
        elseif n == 1
            if theta0 === nothing && hasproperty(adj.ctx, :theta_nm1)
                adj.ctx.theta_nm1
            else
                theta0_eff === nothing ? st.theta : theta0_eff
            end
        elseif n == 2
            theta0_eff === nothing ? st.theta : theta0_eff
        else
            st_list[n - 2].theta
        end
        use_mg_n = hasproperty(adj.ctx, :use_mg) && adj.ctx.use_mg
        cp = _semquad_step_residual_ctx(
            ss, qt, pr_p, th_nm1, th_n, st.theta, uf, st.pv, mk_p, leaves;
            dt=dt_n, dt_prev=dt_prev, firststep=firststep,
            advection=adv_n,
            mass_form=mass_form, phases=phases, latent_scheme=:lagged,
            comp_buoy=comp_buoy, make_buoy=mb_p,
            rho_cp_fun=rho_cp_fun, alpha_rho_fun=alpha_rho_fun,
            K_extra=K_extra, heating_scale=hs_n,
            use_mg=use_mg_n, mg_threads=mg_threads,
            assemble_threads=assemble_threads)
        cm = _semquad_step_residual_ctx(
            ss, qt, pr_m, th_nm1, th_n, st.theta, uf, st.pv, mk_m, leaves;
            dt=dt_n, dt_prev=dt_prev, firststep=firststep,
            advection=adv_n,
            mass_form=mass_form, phases=phases, latent_scheme=:lagged,
            comp_buoy=comp_buoy, make_buoy=mb_m,
            rho_cp_fun=rho_cp_fun, alpha_rho_fun=alpha_rho_fun,
            K_extra=K_extra, heating_scale=hs_n,
            use_mg=use_mg_n, mg_threads=mg_threads,
            assemble_threads=assemble_threads)
        if param === :Twall_bot || (param === :H && pr.side_thermal === :fixed)
            # For inhomogeneous Dirichlet BC `theta = u0(m) + Cfree * x_th`,
            # holding the reduced unknowns `x_th` fixed means shifting the
            # current state AND any solved previous BDF2 levels (`n >= 2` for
            # `th_n`, `n >= 3` for `th_nm1`, leaving fixed `theta0` untouched),
            # AND adding the objective wall-lifting derivative `dPhi/dth . du0/dm`.
            if hasproperty(adj, :dPhi_dtheta_raw) && adj.dPhi_dtheta_raw !== nothing
                du0_dm = (cp.parts.u0 .- cm.parts.u0) ./ (2.0 * dm)
                total += dot(adj.dPhi_dtheta_raw, du0_dm)
            end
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
                ss, qt, pr_p, thnm1_p, thn_p, th_p, uf, st.pv, mk_p, leaves;
                dt=dt_n, dt_prev=dt_prev, firststep=firststep,
                advection=adv_n,
                mass_form=mass_form, phases=phases, latent_scheme=:lagged,
                comp_buoy=comp_buoy, make_buoy=mb_p,
                rho_cp_fun=rho_cp_fun, alpha_rho_fun=alpha_rho_fun,
                K_extra=K_extra, heating_scale=hs_n,
                use_mg=use_mg_n, mg_threads=mg_threads,
                assemble_threads=assemble_threads)
            cm = _semquad_step_residual_ctx(
                ss, qt, pr_m, thnm1_m, thn_m, th_m, uf, st.pv, mk_m, leaves;
                dt=dt_n, dt_prev=dt_prev, firststep=firststep,
                advection=adv_n,
                mass_form=mass_form, phases=phases, latent_scheme=:lagged,
                comp_buoy=comp_buoy, make_buoy=mb_m,
                rho_cp_fun=rho_cp_fun, alpha_rho_fun=alpha_rho_fun,
                K_extra=K_extra, heating_scale=hs_n,
                use_mg=use_mg_n, mg_threads=mg_threads,
                assemble_threads=assemble_threads)
        end
        rp = semquad_step_residual(cp, st.theta)
        rm = semquad_step_residual(cm, st.theta)
        dR_dm = (rp .- rm) ./ (2.0 * dm)
        total -= dot(adj.lambda, dR_dm)
        if param === :H && make_eta_for_pr === nothing &&
           (adj.ctx.deta_T_fun !== nothing ||
            !(pr.eta_law in (:const, :tosi, :composite)))
            u_e = hasproperty(adj.ctx, :u_energy) ? adj.ctx.u_energy : uf
            total += _semquad_adj_eta_dH(sq, ss.q, pr_n, pr_p, pr_m, dm,
                                         uf, u_e, adj.lambda_u, adj.lambda_theta,
                                         adj.ctx.deta_T_fun; theta=st.theta)
        end
    end
    return total
end
