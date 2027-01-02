# Bind time-dependent `(x, y, t)` closures and `H_half_life` radiogenic decay
# scale at step evaluation time `t_step`.
@inline function _adjoint_step_params(pr::Params, t_step::Float64,
                                      hs_override::Union{Nothing,Float64}=nothing)
    pr_t = _has_time_dep_closures(pr) ? _bind_params_time(pr, t_step) : pr
    hs_t = hs_override !== nothing ? hs_override :
           (isfinite(pr.H_half_life) ? exp(-log(2.0) * t_step / pr.H_half_life) : 1.0)
    return pr_t, hs_t
end

# Validate and resolve `linear in (:direct, :mg, :auto)` and MG thread count
# for matrix-free MG discrete adjoints (Stage T5, V2-P2-03).
function _adjoint_resolve_linear(linear::Symbol, ss::SemStokes,
                                 theta::Vector{Float64}, uf::Vector{Float64},
                                 pv::Vector{Float64}, make_eta::Function,
                                 mg_smoother::Symbol,
                                 mg_vel_solver::Symbol,
                                 mg_tol::Float64,
                                 mg_threads::Union{Nothing,Int})
    linear in (:direct, :mg, :auto) ||
        throw(ArgumentError("adjoint linear solver must be :direct, :mg, or :auto (got :$linear)"))
    mg_smoother in (:auto, :jacobi, :sgs, :vanka) ||
        throw(ArgumentError("mg_smoother must be :auto, :jacobi, :sgs, or :vanka (got :$mg_smoother)"))
    mg_vel_solver in (:auto, :vcycle, :cg, :gmres) ||
        throw(ArgumentError("mg_vel_solver must be :auto, :vcycle, :cg, or :gmres (got :$mg_vel_solver)"))
    (isfinite(mg_tol) && mg_tol > 0.0) ||
        throw(ArgumentError("mg_tol must be finite and > 0 (got $mg_tol)"))
    sq = ss.su
    saddle_dofs = 2 * sq.N + ss.sp.N
    use_mg = if linear === :mg
        true
    elseif linear === :auto
        mk0 = applicable(make_eta, theta, uf, pv, nothing) ?
              make_eta(theta, uf, pv, nothing) : make_eta(theta, uf, pv)
        semquad_choose_linear(saddle_dofs, semquad_eta_contrast(sq, mk0[1])) === :mg
    else
        false
    end
    if use_mg && mg_smoother === :sgs
        throw(ArgumentError("matrix-free MG adjoint supports mg_smoother in (:auto, :jacobi, :vanka); got :sgs"))
    end
    mg_nt = mg_threads === nothing ?
            ((use_mg && linear === :auto) ? semquad_auto_mg_threads() : 1) :
            mg_threads
    mg_nt >= 1 || throw(ArgumentError("mg_threads must be >= 1 (got $mg_nt)"))
    return use_mg, mg_nt
end

# Build `_semquad_step_residual_ctx` at a solved forward state `(theta, ux, uz, pv)`,
# automatically recovering the exact pinned Stokes velocity `u_stokes` when a
# `:rotation` or `:x_translation` gauge is active so `ctx.rS/rC` match the
# forward Newton fixed point and `ctx.u_energy == vcat(ux, uz)`.
@noinline function _semquad_adjoint_step_ctx_impl(
        ss::SemStokes, qt::Quadtree, pr::Params,
        th_nm1::Vector{Float64},
        th_n::Vector{Float64},
        theta::Vector{Float64},
        ux::Vector{Float64}, uz::Vector{Float64},
        pv::Vector{Float64},
        @nospecialize(make_eta),
        leaves::Set{NTuple{3,Int}},
        opt::_StepCtxOpts,
        txx_n::Any, tyy_n::Any, txy_n::Any)
    uf = vcat(ux, uz)
    N = ss.su.N
    is_ve = (pr.shear_modulus > 0.0 || pr.G_fun !== nothing)
    mv = if is_ve
        tx0 = txx_n === nothing ? zeros(Float64, N) : txx_n::Vector{Float64}
        ty0 = tyy_n === nothing ? zeros(Float64, N) : tyy_n::Vector{Float64}
        tz0 = txy_n === nothing ? zeros(Float64, N) : txy_n::Vector{Float64}
        semquad_maxwell_vep_step_factories(ss, qt, pr, tx0, ty0, tz0, opt.dt, make_eta;
                                           leaves=leaves)
    else
        nothing
    end
    local mk_eff::Any = mv === nothing ? make_eta : mv.make_eta_eff
    opt_eff = mv === nothing ? opt :
        _StepCtxOpts(opt.dt, opt.dt_prev, opt.firststep, opt.advection,
                     opt.ev, opt.ev_cmax, opt.ev_alpha, opt.ev_timestep,
                     opt.geo_spd_safety, opt.phases, opt.latent_scheme,
                     opt.chi, opt.chi_n, opt.chi_nm1, opt.weak_ev, opt.weak_ev_cmax,
                     opt.material_model, opt.comp_fields, opt.grain_d,
                     opt.elastic_stress, mv.make_elastic, mv.make_elastic_adj,
                     mv.make_dissipation, mv.make_dissipation_adj,
                     opt.comp_buoy, opt.make_buoy, opt.rho_cp_fun, opt.alpha_rho_fun,
                     opt.mass_form, opt.compress_block, opt.K_extra, opt.ale_hooks,
                     opt.heating_scale, opt.use_mg, opt.mg_threads, opt.assemble_threads)
    ctx = _semquad_step_residual_ctx_impl(
        ss, qt, pr, th_nm1, th_n, theta, uf, pv, mk_eff, leaves, opt_eff)
    _validate_adjoint_deta_T(pr, ctx.deta_T_fun)
    if ctx.sys.gauge !== :none && ctx.sys.gauge_dof > 0
        u_s = _semquad_unproject_gauge(uf, ss.su, ctx.sys.gauge, ctx.sys.gauge_dof)
        if u_s !== uf
            ctx = _semquad_step_residual_ctx_impl(
                ss, qt, pr, th_nm1, th_n, theta, u_s, pv, mk_eff, leaves, opt_eff)
            return (mv === nothing ? ctx : merge(ctx, (maxwell_vep=mv,))), u_s
        end
    end
    return (mv === nothing ? ctx : merge(ctx, (maxwell_vep=mv,))), uf
end

function _semquad_adjoint_step_ctx(ss::SemStokes, qt::Quadtree, pr::Params,
                                   th_nm1::Vector{Float64},
                                   th_n::Vector{Float64},
                                   theta::Vector{Float64},
                                   ux::Vector{Float64}, uz::Vector{Float64},
                                   pv::Vector{Float64},
                                   make_eta::Function,
                                   leaves::Set{NTuple{3,Int}};
                                   dt::Float64, dt_prev::Float64,
                                   firststep::Bool,
                                   advection::Symbol=:galerkin,
                                   ev::Float64=0.0,
                                   ev_cmax::Float64=0.052,
                                   ev_alpha::Int=2,
                                   ev_timestep::Int=0,
                                   mass_form::Symbol=:anelastic,
                                   phases::Vector{PhaseTransition}=PhaseTransition[],
                                   latent_scheme::Symbol=:lagged,
                                   chi::Union{Nothing,Vector{Float64}}=nothing,
                                   chi_n::Union{Nothing,Vector{Float64}}=nothing,
                                   chi_nm1::Union{Nothing,Vector{Float64}}=nothing,
                                   txx_n::Union{Nothing,Vector{Float64}}=nothing,
                                   tyy_n::Union{Nothing,Vector{Float64}}=nothing,
                                   txy_n::Union{Nothing,Vector{Float64}}=nothing,
                                   grain_d::Union{Nothing,Vector{Float64}}=nothing,
                                   comp_buoy::Union{Nothing,Function}=nothing,
                                   make_buoy::Union{Nothing,Function}=nothing,
                                   rho_cp_fun::Union{Nothing,Function}=nothing,
                                   alpha_rho_fun::Union{Nothing,Function}=nothing,
                                   K_extra::Union{Nothing,SparseMatrixCSC{Float64,Int}}=nothing,
                                   heating_scale::Float64=1.0,
                                   use_mg::Bool=false,
                                   mg_threads::Int=1,
                                   assemble_threads::Int=1)
    opt = _StepCtxOpts(dt, dt_prev, firststep, advection,
                       ev, ev_cmax, ev_alpha, ev_timestep,
                       0.0, phases, latent_scheme,
                       chi, chi_n, chi_nm1, 0.0, 0.052,
                       nothing, nothing, grain_d,
                       nothing, nothing, nothing, nothing, nothing,
                       comp_buoy, make_buoy, rho_cp_fun, alpha_rho_fun,
                       mass_form, nothing, K_extra, nothing,
                       heating_scale, use_mg, mg_threads, assemble_threads)
    return _semquad_adjoint_step_ctx_impl(
        ss, qt, pr, th_nm1, th_n, theta, ux, uz, pv,
        Base.inferencebarrier(make_eta), leaves, opt, txx_n, tyy_n, txy_n)
end

# Exact transpose of lagged-`theta_n` dependencies inside step n+1's energy
# residual (`heating_adiabatic`, `rho_cp`/`rho_heating`/`rho_cp_fun`,
# `alpha_rho_fun`, lagged phase latent heat, and T-dependent `k_fun(x,y,T)`):
# returns `-(d r_E^{n+1} / d theta_n)' * lambda_theta^{n+1}` (excluding the
# direct `-cb * M * theta_n` term handled by `next1_M_lth`).
# Zero-allocation fast return (`nothing`) on standard Boussinesq runs.
function _semquad_adj_energy_thn_T(sq::SemQuad, pr::Params,
                                   theta::Vector{Float64},
                                   theta_n::Vector{Float64},
                                   theta_nm1::Vector{Float64},
                                   u_energy::Vector{Float64},
                                   w_adj::Vector{Float64},
                                   ca::Float64, cb::Float64, cc::Float64;
                                   qt::Union{Nothing,Quadtree}=nothing,
                                   advection::Symbol=:galerkin,
                                   phases::Vector{PhaseTransition}=PhaseTransition[],
                                   latent_implicit::Bool=false,
                                   rho_cp_fun::Union{Nothing,Function}=nothing,
                                   alpha_rho_fun::Union{Nothing,Function}=nothing,
                                   heating_scale::Float64=1.0)
    do_adiab = pr.Di > 0.0 && pr.heating_adiabatic
    has_rcp_fun = rho_cp_fun !== nothing
    has_ar_fun = alpha_rho_fun !== nothing
    rho_cp_eff = pr.rho_cp || pr.rho_heating
    lat_active = semquad_latent_active(pr, phases)
    k_takes_T = pr.k_fun !== nothing && applicable(pr.k_fun, 0.0, 0.0, 0.0)
    (!do_adiab && !has_rcp_fun && !rho_cp_eff && (!lat_active || latent_implicit) && !k_takes_T) && return nothing

    N = sq.N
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
    rho_ref = (pr.rho_ref_weight && pr.refstate !== nothing) ?
              (y -> semquad_rho(pr.refstate, y) * semquad_cp(pr.refstate, y)) : nothing
    lcoef = lat_active ? semquad_latent_coefficients(pr, phases) : Float64[]
    phi = zeros(Float64, nv)
    gx = zeros(Float64, nv)
    gz = zeros(Float64, nv)
    tb_loc = nodal_weak_base ? Vector{Float64}(undef, nv) : Float64[]
    out = zeros(Float64, N)
    hT = 1.0e-6
    inv_2hT = 0.5 / hT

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
                if k_takes_T || advection !== :galerkin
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
            Tbase = is_box ? semquad_base_T(pr, y) : semquad_base_T(pr, g, x, y)
            Tq = Tbase + thn_q
            ugh = is_box ? uzq : upward_velocity(g, x, y, uxq, uzq)

            rho = 1.0
            drho_dT = 0.0
            if has_rcp_fun
                rho = Float64(rho_cp_fun(x, y, Tq))
                drho_dT = (Float64(rho_cp_fun(x, y, Tq + hT)) -
                           Float64(rho_cp_fun(x, y, Tq - hT))) * inv_2hT
            elseif rho_cp_eff
                rho = max(1.0 - Tq, 1.0e-6)
                drho_dT = Tq < 1.0 - 1.0e-6 ? -1.0 : 0.0
            elseif rho_ref !== nothing
                rho = Float64(rho_ref(h))
            end

            lat_cp = 0.0
            lat_z = 0.0
            dlat_cp_dT = 0.0
            dlat_z_dT = 0.0
            if lat_active
                Tl = Tbase + (latent_implicit ? th_q : thn_q)
                for i in eachindex(phases)
                    Li = lcoef[i]; pt = phases[i]
                    lat_cp += Li * phase_dgamma_dT(pt, h, Tl)
                    lat_z += Li * phase_dgamma_dz(pt, h, Tl)
                    if !latent_implicit
                        dlat_cp_dT += Li * (phase_dgamma_dT(pt, h, Tq + hT) -
                                            phase_dgamma_dT(pt, h, Tq - hT)) * inv_2hT
                        dlat_z_dT += Li * (phase_dgamma_dz(pt, h, Tq + hT) -
                                           phase_dgamma_dz(pt, h, Tq - hT)) * inv_2hT
                    end
                end
            end

            adv_q = if advection === :galerkin
                wq * (uxq * dthx + uzq * dthz)
            elseif advection === :conservative
                -th_q * (uxq * dwx + uzq * dwz)
            else # :skew
                0.5 * (wq * (uxq * dthx + uzq * dthz) - th_q * (uxq * dwx + uzq * dwz))
            end
            L_time_adv = wq * (ca * th_q - cb * thn_q + cc * thnm1_q) + adv_q
            dL_dT = 0.0
            if drho_dT != 0.0 || dlat_cp_dT != 0.0
                r_base = if nodal_weak_base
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
                L_tot = L_time_adv + r_base * wq
                drho_dT != 0.0 && (dL_dT += drho_dT * (1.0 + lat_cp) * L_tot)
                dlat_cp_dT != 0.0 && (dL_dT += dlat_cp_dT * rho * L_tot)
            end
            if drho_dT != 0.0 && lat_z != 0.0
                dL_dT += drho_dT * lat_z * ugh * wq
            end
            if dlat_z_dT != 0.0
                dL_dT += rho * dlat_z_dT * ugh * wq
            end
            if pr.rho_heating
                dL_dT += pr.H * heating_scale * wq
            end
            if do_adiab
                darT_dT = if has_ar_fun
                    ((Float64(alpha_rho_fun(x, y, Tq + hT)) * (Tq + hT)) -
                     (Float64(alpha_rho_fun(x, y, Tq - hT)) * (Tq - hT))) * inv_2hT
                else
                    pr.refstate === nothing ? 1.0 :
                        Float64(semquad_rho(pr.refstate, h) *
                                semquad_alpha(pr.refstate, h))
                end
                dL_dT += pr.Di * darT_dT * ugh * wq
            end
            if k_takes_T
                kf = pr.k_fun::Function
                dk_dT = (Float64(kf(x, y, Tq + hT)) - Float64(kf(x, y, Tq - hT))) * inv_2hT
                if dk_dT != 0.0
                    dTbx = 0.0; dTby = 0.0
                    if nodal_weak_base
                        @inbounds for k in 1:nv
                            tbk = tb_loc[k]
                            dTbx += tbk * gx[k]
                            dTby += tbk * gz[k]
                        end
                    elseif is_box
                        dTby = semquad_base_gradient(pr, y)
                    else
                        dTb_dh = semquad_base_gradient(pr, g, x, y)
                        ghx, ghy = grad_height(g, x, y)
                        dTbx = dTb_dh * ghx
                        dTby = dTb_dh * ghy
                    end
                    dL_dT += dk_dT * (dwx * (dthx + dTbx) + dwz * (dthz + dTby))
                end
            end
            dL_dT == 0.0 && continue
            c = -dL_dT * w
            @inbounds for k in 1:nv
                out[ids[k]] += c * phi[k]
            end
        end
    end
    if qt !== nothing && (advection === :skew || advection === :conservative) &&
       (has_rcp_fun || rho_cp_eff || (lat_active && !latent_implicit))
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
                    Tq_b = Tb_b + thnq_b
                    rho_b = 1.0; drho_b = 0.0
                    if has_rcp_fun
                        rho_b = Float64(rho_cp_fun(xf, yf, Tq_b))
                        drho_b = (Float64(rho_cp_fun(xf, yf, Tq_b + hT)) -
                                  Float64(rho_cp_fun(xf, yf, Tq_b - hT))) * inv_2hT
                    elseif rho_cp_eff
                        rho_b = max(1.0 - Tq_b, 1.0e-6)
                        drho_b = Tq_b < 1.0 - 1.0e-6 ? -1.0 : 0.0
                    elseif rho_ref !== nothing
                        rho_b = Float64(rho_ref(h_b))
                    end
                    lat_cp_b = 0.0; dlat_cp_b = 0.0
                    if lat_active
                        Tl_b = Tb_b + (latent_implicit ? thq_b : thnq_b)
                        for i in eachindex(phases)
                            Li = lcoef[i]; pt = phases[i]
                            lat_cp_b += Li * phase_dgamma_dT(pt, h_b, Tl_b)
                            if !latent_implicit
                                dlat_cp_b += Li * (phase_dgamma_dT(pt, h_b, Tq_b + hT) -
                                                   phase_dgamma_dT(pt, h_b, Tq_b - hT)) * inv_2hT
                            end
                        end
                    end
                    dcap_b = drho_b * (1.0 + lat_cp_b) + dlat_cp_b * rho_b
                    dcap_b == 0.0 && continue
                    mw = is_axisym ? (2.0 * pi * max(xf, 0.0)) : 1.0
                    cb_q = -dcap_b * bdy_w * wq_b * thq_b * un * fd.gl_w[q] * jraw * mw
                    for k in 1:n
                        out[edge_ids[k]] += cb_q * phi_1d[k]
                    end
                end
            end
        end
    end
    return out
end

# Factorize transpose saddle `[Kred' Bs'; (Bt+Kp)' 0]` with extended shift
# ladder `(0, 1e-12, ..., 1e-1)` and factorization solve-residual verification
# so near-singular / strongly yielded pressure blocks do not abort or return
# garbage from pivot blowup.
function _adjoint_saddle_lu(ST::SparseMatrixCSC{Float64,Int};
                            b::Union{Nothing,Vector{Float64}}=nothing,
                            rtol::Float64=1.0e-8)
    n = size(ST, 1)
    dmax = maximum(abs, diag(ST)) + 1.0
    b_chk = if b !== nothing && length(b) == n && norm(b) > 0.0
        b
    else
        Float64[sin(1.7 * i) for i in 1:n]
    end
    bn = max(norm(b_chk), 1.0e-30)
    best_F = nothing
    best_res = Inf
    last_err = nothing
    for sh in (0.0, 1.0e-12, 1.0e-10, 1.0e-8, 1.0e-6, 1.0e-4, 1.0e-2, 1.0e-1)
        S_sh = sh == 0.0 ? ST : (ST + (sh * dmax) * I)
        try
            F = lu(S_sh)
            x_chk = F \ b_chk
            if all(isfinite, x_chk)
                res_fac = norm(S_sh * x_chk - b_chk) / bn
                if res_fac < best_res
                    best_F = F
                    best_res = res_fac
                end
                res_fac <= rtol && return F
            end
        catch err
            err isa SingularException || rethrow()
            last_err = err
        end
    end
    best_F !== nothing && return best_F
    throw(last_err === nothing ? SingularException(1) : last_err)
end

function _check_adjoint_forward_residual(ctx, theta::Vector{Float64},
                                         tol::Float64, step_label::String)
    r_tot = norm(semquad_step_residual(ctx, theta))
    ref_n = max(norm(ctx.sys.fr), norm(ctx.sys.gr),
                norm(ctx.parts.Cfree' * ctx.parts.rhs), 1.0)
    rel_f = r_tot / ref_n
    thr = max(1.0e-4, 1.0e3 * tol)
    if rel_f > thr
        @warn("Adjoint $step_label forward residual is large (rel=$(rel_f) > $(thr)); " *
              "discrete adjoint gradient requires a converged forward Newton state.")
    end
    return rel_f
end

"""
    solve_semquad_adjoint_steady(ss, qt, pr, theta, ux, uz, pv, make_eta,
                                 dPhi_du, dPhi_dp, dPhi_dtheta;
                                 theta_n=nothing, theta_nm1=nothing,
                                 dt=1.0e30, dt_prev=dt, firststep=true,
                                 t_eval=0.0, advection=:galerkin,
                                 ev=0.0, ev_cmax=0.052, ev_alpha=2, ev_timestep=0,
                                 tol=1.0e-10, krylov=80, restart=30,
                                 linear=:direct, mg_smoother=:auto,
                                 mg_smoothing=:auto, mg_omega=nothing,
                                 mg_vel_solver=:auto, mg_tol=1.0e-4,
                                 mg_pressure_eta_tol=SEMQUAD_PRESSURE_DEFAULT_ETA_TOL,
                                 mg_threads=nothing, assemble_threads=1,
                                 mass_form=:anelastic,
                                 make_eta_for_pr=nothing,
                                 phases=PhaseTransition[],
                                 latent_scheme=:lagged,
                                 chi=nothing, chi_n=nothing, chi_nm1=nothing,
                                 dPhi_dchi=nothing,
                                 txx_n=nothing, tyy_n=nothing, txy_n=nothing,
                                 dPhi_dtau=nothing,
                                 grain_d=nothing,
                                 comp_buoy=nothing, make_buoy=nothing,
                                 rho_cp_fun=nothing, alpha_rho_fun=nothing,
                                 K_extra=nothing, heating_scale=nothing,
                                 check_residual=false)
        -> NamedTuple

Solve the discrete coupled adjoint linear system `J' * lambda = dPhi_dx` at
state `(theta, ux, uz, pv)` (and optionally `chi` for 4-block strain weakening
or `(txx_n, tyy_n, txy_n)` for Maxwell/VEP) using upper block-triangular
preconditioned Krylov iteration (mirroring [`semquad_step_newton`](@ref)'s
lower block-triangular preconditioner).

Supports `linear = :direct` (sparse transpose saddle LU), `linear = :mg` (zero
sparse velocity assembly; matrix-free `Ktan'` and `Kp'` transpose operators
with SPD Picard geometric multigrid, Schur preconditioning, and outer FGMRES),
and `linear = :auto` (selecting `:direct` or `:mg` from saddle DOF count and
viscosity contrast).  Also supports `latent_scheme = :implicit`, entropy
viscosity (`ev > 0`, `ev_alpha = 1 | 2`), 4-block strain weakening
(`weak_active(pr)`, `weak_ev = 0.0` only), and Maxwell `:split` / VEP
`:return_mapping` (returning `grad_tau_n` and `mu_tau` when active).

`dPhi_du` (length `2 * sq.N`), `dPhi_dp` (length `ss.sp.N`), and `dPhi_dtheta`
(length `sq.N`) are the partial derivatives of the scalar objective `Phi` w.r.t.
the full nodal fields `(u, p, theta)`; they are automatically restricted to the
conforming reduced space via `(Cu', Cp', Cfree')`.  When `theta_n` and
`theta_nm1` are omitted (`nothing`) with a steady-state `dt >= 1e20` (default
`1e30`), the steady-state Jacobian automatically includes `(d r_E / d theta_n)'`
(for adiabatic heating, `k_fun(x,y,T)`, `rho_cp`, `rho_cp_fun`, and lagged
latent heat).  Pass explicit `(dt, dt_prev, firststep, theta_n, theta_nm1)` for
single-step transient adjoints.
"""
function solve_semquad_adjoint_steady(ss::SemStokes, qt::Quadtree, pr::Params,
                                      theta::Vector{Float64},
                                      ux::Vector{Float64}, uz::Vector{Float64},
                                      pv::Vector{Float64},
                                      make_eta::Function,
                                      dPhi_du::Vector{Float64},
                                      dPhi_dp::Vector{Float64},
                                      dPhi_dtheta::Vector{Float64};
                                      theta_n::Union{Nothing,Vector{Float64}}=nothing,
                                      theta_nm1::Union{Nothing,Vector{Float64}}=nothing,
                                      dt::Float64=1.0e30,
                                      dt_prev::Float64=dt,
                                      firststep::Bool=true,
                                      t_eval::Float64=0.0,
                                      advection::Symbol=:galerkin,
                                      ev::Float64=0.0,
                                      ev_cmax::Float64=0.052,
                                      ev_alpha::Int=2,
                                      ev_timestep::Int=0,
                                      tol::Float64=1.0e-10,
                                      krylov::Int=80, restart::Int=30,
                                      linear::Symbol=:direct,
                                      mg_smoother::Symbol=:auto,
                                      mg_smoothing::Symbol=:auto,
                                      mg_omega::Union{Nothing,Float64}=nothing,
                                      mg_vel_solver::Symbol=:auto,
                                      mg_tol::Float64=1.0e-4,
                                      mg_pressure_eta_tol::Float64=SEMQUAD_PRESSURE_DEFAULT_ETA_TOL,
                                      mg_threads::Union{Nothing,Int}=nothing,
                                      assemble_threads::Int=1,
                                      mass_form::Symbol=:anelastic,
                                      make_eta_for_pr::Union{Nothing,Function}=nothing,
                                      phases::Vector{PhaseTransition}=PhaseTransition[],
                                      latent_scheme::Symbol=:lagged,
                                      chi::Union{Nothing,Vector{Float64}}=nothing,
                                      chi_n::Union{Nothing,Vector{Float64}}=nothing,
                                      chi_nm1::Union{Nothing,Vector{Float64}}=nothing,
                                      dPhi_dchi::Union{Nothing,Vector{Float64}}=nothing,
                                      txx_n::Union{Nothing,Vector{Float64}}=nothing,
                                      tyy_n::Union{Nothing,Vector{Float64}}=nothing,
                                      txy_n::Union{Nothing,Vector{Float64}}=nothing,
                                      dPhi_dtau::Union{Nothing,NTuple{3,Vector{Float64}}}=nothing,
                                      grain_d::Union{Nothing,Vector{Float64}}=nothing,
                                      comp_buoy::Union{Nothing,Function}=nothing,
                                      make_buoy::Union{Nothing,Function}=nothing,
                                      rho_cp_fun::Union{Nothing,Function}=nothing,
                                      alpha_rho_fun::Union{Nothing,Function}=nothing,
                                      K_extra::Union{Nothing,SparseMatrixCSC{Float64,Int}}=nothing,
                                      heating_scale::Union{Nothing,Float64}=nothing,
                                      check_residual::Bool=false)
    _validate_adjoint_physics(pr; mass_form=mass_form, advection=advection,
                              ev=ev, phases=phases, latent_scheme=latent_scheme)
    sq = ss.su
    N = sq.N
    length(dPhi_du) == 2 * N || throw(ArgumentError("dPhi_du must have length 2*N = $(2*N)"))
    length(dPhi_dp) == ss.sp.N || throw(ArgumentError("dPhi_dp must have length sp.N = $(ss.sp.N)"))
    length(dPhi_dtheta) == N || throw(ArgumentError("dPhi_dtheta must have length N = $N"))

    steady_mode = (theta_n === nothing) && (theta_nm1 === nothing) && (dt >= 1.0e20)
    th_n_use = theta_n === nothing ? theta : theta_n
    th_nm1_use = theta_nm1 === nothing ? th_n_use : theta_nm1
    is_weak = weak_active(pr)
    chi_use = is_weak ? (chi === nothing ? zeros(Float64, N) : chi) : nothing
    chi_n_use = is_weak ? (chi_n === nothing ? chi_use : chi_n) : nothing
    chi_nm1_use = is_weak ? (chi_nm1 === nothing ? chi_n_use : chi_nm1) : nothing
    dPhi_dchi_use = is_weak ? (dPhi_dchi === nothing ? zeros(Float64, N) : copy(dPhi_dchi)) : nothing
    pr_t, hs_t = _adjoint_step_params(pr, t_eval, heating_scale)
    mk_t = make_eta_for_pr === nothing ? make_eta : make_eta_for_pr(pr_t)
    use_mg, mg_nt = _adjoint_resolve_linear(
        linear, ss, theta, vcat(ux, uz), pv, mk_t,
        mg_smoother, mg_vel_solver, mg_tol, mg_threads)
    leaves = Set(qt.leaves)
    opt_s = _StepCtxOpts(dt, dt_prev, firststep, advection,
                         ev, ev_cmax, ev_alpha, ev_timestep,
                         0.0, phases, latent_scheme,
                         chi_use, chi_n_use, chi_nm1_use, 0.0, 0.052,
                         nothing, nothing, grain_d,
                         nothing, nothing, nothing, nothing, nothing,
                         comp_buoy, make_buoy, rho_cp_fun, alpha_rho_fun,
                         mass_form, nothing, K_extra, nothing,
                         hs_t, use_mg, mg_nt, assemble_threads)
    ctx, ufull = _semquad_adjoint_step_ctx_impl(
        ss, qt, pr_t, th_nm1_use, th_n_use, theta, ux, uz, pv,
        Base.inferencebarrier(mk_t), leaves, opt_s, txx_n, tyy_n, txy_n)
    check_residual && _check_adjoint_forward_residual(ctx, theta, tol, "steady")
    dPhi_du_use = copy(dPhi_du)
    dPhi_dp_use = copy(dPhi_dp)
    dPhi_dth_use = copy(dPhi_dtheta)
    sv_tau = nothing
    if dPhi_dtau !== nothing && hasproperty(ctx, :maxwell_vep) && ctx.maxwell_vep !== nothing
        mv = ctx.maxwell_vep
        sv_tau = mv.stress_vjp(theta, ctx.u_energy, pv, chi_use,
                               dPhi_dtau[1], dPhi_dtau[2], dPhi_dtau[3])
        dPhi_du_use .+= sv_tau.gu
        dPhi_dp_use .+= sv_tau.gp
        dPhi_dth_use .+= sv_tau.gth
        is_weak && ((dPhi_dchi_use::Vector{Float64}) .+= sv_tau.gchi)
    end
    adj = _solve_adjoint_from_ctx(ctx, ss, qt, pr_t, theta, ufull,
                                  dPhi_du_use, dPhi_dp_use, dPhi_dth_use;
                                  dPhi_dtheta_raw=dPhi_dtheta,
                                  dPhi_dchi=dPhi_dchi_use,
                                  tol=tol, krylov=krylov, restart=restart,
                                  rho_cp_fun=rho_cp_fun,
                                  alpha_rho_fun=alpha_rho_fun,
                                  steady_thn=steady_mode,
                                  mg_smoother=mg_smoother,
                                  mg_smoothing=mg_smoothing,
                                  mg_omega=mg_omega,
                                  mg_vel_solver=mg_vel_solver,
                                  mg_tol=mg_tol,
                                  mg_pressure_eta_tol=mg_pressure_eta_tol,
                                  mg_threads=mg_nt,
                                  t_eval=t_eval)
    if hasproperty(ctx, :maxwell_vep) && ctx.maxwell_vep !== nothing
        mv = ctx.maxwell_vep
        rt = mv.res_tau_vjp(theta, ufull, ctx.u_energy, pv, chi_use,
                            adj.lambda_u, adj.lambda_theta; gauge=ctx.sys.gauge)
        g_txx = sv_tau === nothing ? rt[1] : (rt[1] .+ sv_tau.g_txx_n)
        g_tyy = sv_tau === nothing ? rt[2] : (rt[2] .+ sv_tau.g_tyy_n)
        g_txy = sv_tau === nothing ? rt[3] : (rt[3] .+ sv_tau.g_txy_n)
        return merge(adj, (grad_tau_n=(txx=g_txx, tyy=g_tyy, txy=g_txy),
                           mu_tau=dPhi_dtau))
    end
    return adj
end

@noinline function _solve_adjoint_from_ctx(@nospecialize(ctx), ss::SemStokes, qt::Quadtree, pr::Params,
                                 theta::Vector{Float64}, ufull::Vector{Float64},
                                 dPhi_du::Vector{Float64},
                                 dPhi_dp::Vector{Float64},
                                 dPhi_dtheta::Vector{Float64};
                                 dPhi_dtheta_raw::Vector{Float64}=dPhi_dtheta,
                                 dPhi_dchi::Any=nothing,
                                 tol::Float64=1.0e-10,
                                 krylov::Int=80, restart::Int=30,
                                 rho_cp_fun::Any=nothing,
                                 alpha_rho_fun::Any=nothing,
                                 steady_thn::Bool=false,
                                 mg_smoother::Symbol=:auto,
                                 mg_smoothing::Symbol=:auto,
                                 mg_omega::Any=nothing,
                                 mg_vel_solver::Symbol=:auto,
                                 mg_tol::Float64=1.0e-4,
                                 mg_pressure_eta_tol::Float64=SEMQUAD_PRESSURE_DEFAULT_ETA_TOL,
                                 mg_threads::Int=1,
                                 t_eval::Any=nothing,
                                 Mv_pre::Any=nothing,
                                 Mv_x_pre::Any=nothing)
    sq = ss.su
    N = sq.N
    g = sq.geom
    nf, nfp, nt = ctx.nf, ctx.nfp, ctx.nt
    is_weak = hasproperty(ctx, :weak) && ctx.weak
    nw = is_weak ? ctx.nw : 0
    ntot = nf + nfp + nt + nw
    Cu, Cp, Cfree = ctx.sys.Cu, ctx.sys.Cp, ctx.parts.Cfree
    gp_ctx = hasproperty(ctx, :gauge_proj) ? ctx.gauge_proj : nothing
    u_e = hasproperty(ctx, :u_energy) ? ctx.u_energy : ufull
    dPhi_du_eff = gp_ctx === nothing ? dPhi_du : _semquad_apply_gauge_proj_T(gp_ctx, dPhi_du)
    dth_raw_copy = copy(dPhi_dtheta_raw)
    use_mg = hasproperty(ctx, :use_mg) && ctx.use_mg

    if use_mg
        mg_vel_solver in (:auto, :vcycle, :cg, :gmres) ||
            throw(ArgumentError("mg_vel_solver must be :auto, :vcycle, :cg, or :gmres (got :$mg_vel_solver)"))
        (isfinite(mg_tol) && mg_tol > 0.0) ||
            throw(ArgumentError("mg_tol must be finite and > 0 (got $mg_tol)"))
        has_geo_chk = hasproperty(ctx, :geo_data) && ctx.geo_data !== nothing && ctx.geo_data.has_geo
        ke_chk = hasproperty(ctx.sys, :K_extra_red) ? ctx.sys.K_extra_red : nothing
        ke_nonsym_chk = ke_chk !== nothing &&
                        norm(ke_chk - transpose(ke_chk), Inf) > 1.0e-12 * max(norm(ke_chk, Inf), 1.0)
        if mg_vel_solver === :cg && ((has_geo_chk && pr.deviatoric) || ke_nonsym_chk)
            throw(ArgumentError(
                "matrix-free MG adjoint velocity block (K + Kgeo') is nonsymmetric under " *
                "deviatoric=true (or nonsymmetric K_extra); use mg_vel_solver = :gmres, " *
                ":vcycle, or :auto"))
        end
    end

    rhs_u = Cu' * dPhi_du_eff
    rhs_p = Cp' * dPhi_dp
    rhs_th = Cfree' * dPhi_dtheta
    rhs = if is_weak
        dchi_v = dPhi_dchi === nothing ? zeros(Float64, N) : dPhi_dchi
        vcat(rhs_u, rhs_p, rhs_th, ctx.partsW.Cfree' * dchi_v)
    else
        vcat(rhs_u, rhs_p, rhs_th)
    end

    if norm(rhs) == 0.0
        lam = zeros(Float64, ntot)
        return (lambda=lam, lu=zeros(Float64, nf), lp=zeros(Float64, nfp),
                lth=zeros(Float64, nt),
                lambda_u=zeros(Float64, 2 * N),
                lambda_p=zeros(Float64, ss.sp.N),
                lambda_theta=zeros(Float64, N),
                dPhi_dtheta_raw=dth_raw_copy,
                lchi=(is_weak ? zeros(Float64, nw) : nothing),
                lambda_chi=(is_weak ? zeros(Float64, N) : nothing),
                rel=0.0, iters=0, ctx=ctx, t_eval=t_eval)
    end

    if Mv_pre !== nothing
        Mv_x = Mv_x_pre
        Mv = Mv_pre
    elseif g isa CartesianBox
        Mv_x = nothing
        Mv = buoyancy_mass_matrix(sq, pr)
    else
        Mv_x, Mv = _semquad_mapped_buoyancy_masses(sq, pr)
    end
    Mv_phase = _semquad_step_phase_tangent_mass(sq, qt, pr, ctx.phases, theta)
    Mv_buoy = ctx.dbuoy_dth_fn === nothing ? nothing :
              _semquad_step_buoy_tangent_mass(sq, ctx.dbuoy_dth_fn)

    FArT = transpose(ctx.FAr)
    FArWT = is_weak ? transpose(ctx.FArW) : nothing
    adv_ctx = hasproperty(ctx, :advection) ? ctx.advection : :galerkin
    diss_ctx = hasproperty(ctx, :dissipation_fun) ? ctx.dissipation_fun : nothing
    dchi_ctx = hasproperty(ctx, :dchi_fun) ? ctx.dchi_fun : nothing
    gd_ctx = hasproperty(ctx, :grain_d) ? ctx.grain_d : nothing

    if use_mg
        op_mf = ctx.sys.mfop
        etav_mf = ctx.sys.mfetav
        work_mf = (hasproperty(ctx.sys, :mfwork) && ctx.sys.mfwork !== nothing) ?
                  ctx.sys.mfwork : SemQuadKWork(op_mf)
        par_mf = hasproperty(ctx.sys, :mfpar) ? ctx.sys.mfpar : nothing
        geo_mf = hasproperty(ctx, :geo_data) ? ctx.geo_data : nothing
        has_geo = geo_mf !== nothing && geo_mf.has_geo
        ke_red = hasproperty(ctx.sys, :K_extra_red) ? ctx.sys.K_extra_red : nothing
        ke_red_T = ke_red === nothing ? nothing :
                   SparseMatrixCSC{Float64,Int}(transpose(ke_red))
        ke_nonsym = ke_red !== nothing &&
                    norm(ke_red - ke_red_T, Inf) > 1.0e-12 * max(norm(ke_red, Inf), 1.0)
        is_nonsym_K = (has_geo && pr.deviatoric) || ke_nonsym
        vel_s = mg_vel_solver === :auto ? ((has_geo || is_nonsym_K) ? :gmres : :vcycle) :
                mg_vel_solver
        ws = _build_adjoint_workspace(ctx, ss, pr, theta, ufull,
                                      rho_cp_fun, alpha_rho_fun, mg_threads)

        applyK_pic_T = if ke_red_T === nothing
            ctx.sys.mfapplyK
        elseif par_mf !== nothing
            (out_u, vu) -> begin
                _semquad_apply_Kred_threaded!(out_u, op_mf, Cu, etav_mf, vu, work_mf, par_mf)
                mul!(out_u, ke_red_T, vu, 1.0, 1.0)
                return out_u
            end
        else
            (out_u, vu) -> begin
                _semquad_apply_Kred!(out_u, op_mf, Cu, etav_mf, vu, work_mf)
                mul!(out_u, ke_red_T, vu, 1.0, 1.0)
                return out_u
            end
        end
        applyK_tan_T = if !has_geo
            applyK_pic_T
        elseif ke_red_T === nothing
            (out_u, vu) -> _semquad_apply_Ktan_red_transpose!(
                out_u, op_mf, Cu, etav_mf, geo_mf, vu, work_mf;
                scale=1.0, par=par_mf)
        else
            (out_u, vu) -> begin
                _semquad_apply_Ktan_red_transpose!(
                    out_u, op_mf, Cu, etav_mf, geo_mf, vu, work_mf;
                    scale=1.0, par=par_mf)
                mul!(out_u, ke_red_T, vu, 1.0, 1.0)
                return out_u
            end
        end
        applyKp_T_fn = if hasproperty(ctx, :kp_data) && ctx.kp_data !== nothing &&
                          ctx.kp_data.has_kp
            kpd = ctx.kp_data
            (out_p, vu) -> _semquad_apply_Kp_red_transpose!(
                out_p, op_mf, Cu, Cp, kpd, vu; zero_out=true,
                work_u=work_mf.full, work_p=ws.work_kp_p)
        else
            nothing
        end

        sym_B = (ctx.sys.Bc === ctx.sys.Bm) && !pr.compress_p
        if sym_B
            Bs_adj = ctx.sys.Bs
            Bt_adj = ctx.sys.Bt
        else
            Bs_adj = SparseMatrixCSC{Float64,Int}(transpose(ctx.sys.Bt))
            Bt_adj = SparseMatrixCSC{Float64,Int}(transpose(ctx.sys.Bs))
        end
        mg_hier = make_semquad_mg(ss, qt, ss.p, pr.bc, pr.deviatoric,
                                  ctx.eta_fun, nothing;
                                  wall_bc=pr.wall_bc,
                                  smoother=_semquad_resolve_mg_smoother(
                                      mg_smoother, g, ss.p, etav_mf,
                                      ctx.eta_fun, sq),
                                  coarse_operator=:rediscretize,
                                  operator=:matrixfree,
                                  coarsen_factor=1.5,
                                  smoothing=mg_smoothing,
                                  omega=mg_omega,
                                  mg_threads=mg_threads,
                                  fine_Cu=Cu,
                                  fine_free=ctx.sys.free,
                                  fine_mfop=op_mf,
                                  fine_mfeta=etav_mf,
                                  K_extra_red=ke_red_T,
                                  allow_x_gauge=ctx.sys.allow_x_gauge,
                                  allow_rot_gauge=ctx.sys.allow_rot_gauge,
                                  allow_y_free=ctx.sys.allow_y_free,
                                  allow_all_open=ctx.sys.allow_all_open)
        Pcm_adj = pr.compress_p ? compress_block_fun(ss, qt, pr) : nothing
        base_ntag = _pressure_nonsym_tag(ctx.sys.Bc, ctx.sys.Bm, Pcm_adj, ss.sp)
        nonsym_tag = sym_B ? base_ntag : hash((:adjoint_T, base_ntag))
        cur_sctx = current_context()
        p_cache_ref = sym_B ? cur_sctx.pressure_cache : cur_sctx.pressure_cache_adj
        Fp_mg, pscale_mg = semquad_mg_pressure_precond(
            ss, Cu, Cp, Bs_adj, Bt_adj, nothing, ctx.eta_fun;
            key=_saddle_key(qt, g, ss.p, pr.bc, nf, nfp;
                            wall_bc=pr.wall_bc, nonsym_tag=nonsym_tag,
                            deviatoric=pr.deviatoric),
            eta_tol=mg_pressure_eta_tol,
            bfbt_d=:exact,
            nthreads=_semquad_mg_thread_count(mg_threads),
            applyK=applyK_pic_T,
            etav=etav_mf,
            deviatoric=pr.deviatoric,
            cache_ref=p_cache_ref)

        inner_sad_work = _semquad_fgmres_work(nf + nfp, min(60, 200))
        outer_fgmres_work = _semquad_fgmres_outer_work(ntot, min(restart, krylov))
        sad_ws = _semquad_saddle_work(nf, nfp, vel_s, 12, false, applyKp_T_fn !== nothing)
        inner_tol = clamp(mg_tol, 1.0e-12, 1.0e-1)
        prec_applyK_T = vel_s === :gmres ? applyK_tan_T : applyK_pic_T

        jtvp = x -> _semquad_adjoint_jtvp_ws!(ws, ctx, theta, ufull, x, Mv;
                                              N=N, sq=sq, q=ss.q, pr=pr,
                                              applyKtan_T=applyK_tan_T,
                                              applyKp_T=applyKp_T_fn,
                                              Mv_x=Mv_x, Mv_phase=Mv_phase, Mv_buoy=Mv_buoy,
                                              rho_cp_fun=rho_cp_fun,
                                              alpha_rho_fun=alpha_rho_fun,
                                              steady_thn=steady_thn)
        precond = b -> begin
            z = ws.z_out
            b_th = @view b[(nf + nfp + 1):(nf + nfp + nt)]
            copyto!(ws.tmp_th, b_th)
            ldiv!(ws.z_th, FArT, ws.tmp_th)
            @views copyto!(z[(nf + nfp + 1):(nf + nfp + nt)], ws.z_th)
            mul!(ws.w_th, Cfree, ws.z_th)
            gp_diss = nothing
            if ws.eu_tab !== nothing
                _semquad_adj_energy_u_T!(ws.gu_E, ws.eu_tab, sq, ws.w_th,
                                         ws.el_ex, ws.el_ez, ws.nt_par;
                                         gauge_proj=gp_ctx)
                gu_E_use = ws.gu_E
            else
                gu_E_use, _, gp_diss, _ = _semquad_adj_energy_u_T(
                    sq, pr, theta, ctx.theta_n, u_e, ws.w_th;
                    qt=ctx.qt, advection=adv_ctx,
                    eta_fun=ctx.eta_fun, deta_T_fun=ctx.deta_T_fun,
                    deta_eps_fun=ctx.deta_eps_fun,
                    dp_fun=ctx.dp_fun, dchi_fun=dchi_ctx,
                    dissipation_fun=diss_ctx,
                    pfull=hasproperty(ctx, :pfull) ? ctx.pfull : nothing,
                    sp=hasproperty(ctx, :sp) ? ctx.sp : nothing,
                    phases=ctx.phases, latent_implicit=ctx.latent_implicit,
                    rho_cp_fun=rho_cp_fun, alpha_rho_fun=alpha_rho_fun,
                    u_stokes=ufull, gauge_proj=gp_ctx)
            end
            if is_weak
                b_ch = @view b[(nf + nfp + nt + 1):ntot]
                copyto!(ws.z_chi, b_ch)
                ldiv!(FArWT, ws.z_chi)
                @views copyto!(z[(nf + nfp + nt + 1):ntot], ws.z_chi)
                mul!(ws.w_chi, ctx.partsW.Cfree, ws.z_chi)
                gu_W = _semquad_adj_weak_u_T(
                    sq, ctx.sp, pr, theta, u_e, ctx.pfull, ctx.chi, ws.w_chi;
                    qt=ctx.qt, advection=adv_ctx, grain_d=gd_ctx, gauge_proj=gp_ctx)
                if gu_E_use === ws.gu_E
                    ws.gu_E .+= gu_W
                else
                    gu_E_use = gu_E_use .+ gu_W
                end
            end
            mul!(ws.tmp_u, transpose(Cu), gu_E_use)
            @inbounds @simd for i in 1:nf
                ws.rhs_sad[i] = -(b[i] - ws.tmp_u[i])
            end
            if gp_diss === nothing
                @inbounds @simd for i in 1:nfp
                    ws.rhs_sad[nf + i] = -b[nf + i]
                end
            else
                mul!(ws.tmp_p, transpose(Cp), gp_diss)
                @inbounds @simd for i in 1:nfp
                    ws.rhs_sad[nf + i] = -(b[nf + i] - ws.tmp_p[i])
                end
            end
            sol_s, _, _, _ = semquad_mg_saddle_solve(
                nothing, Bs_adj, Bt_adj, Fp_mg, pscale_mg, ws.rhs_sad, mg_hier;
                tol=inner_tol, maxit=200, restart=60,
                vel_solver=vel_s, vel_tol=1.0e-2, vel_maxit=12,
                applyK=applyK_tan_T,
                precond_applyK=prec_applyK_T,
                applyKp_T=applyKp_T_fn,
                work=inner_sad_work,
                saddle_work=sad_ws)
            copyto!(z, 1, sol_s, 1, nf + nfp)
            return z
        end
        lam, rel, nit = fgmres_restarted(jtvp, rhs; precond=precond,
                                         tol=tol, maxit=krylov, restart=restart,
                                         work=outer_fgmres_work)
    else
        # Transpose saddle LU `[Kred' Bs'; (Bt+Kp)' 0]` with shift ladder and transpose energy LU `Ar'`
        Bt_jac = ctx.sys.Kp_red === nothing ? ctx.sys.Bt : (ctx.sys.Bt + ctx.sys.Kp_red)
        ST = [transpose(ctx.sys.Kred) transpose(ctx.sys.Bs);
              transpose(Bt_jac) spzeros(Float64, nfp, nfp)]
        ST_lu = _adjoint_saddle_lu(ST; b=vcat(-rhs_u, -rhs_p))

        jtvp = x -> semquad_adjoint_jtvp(ctx, theta, ufull, x, Mv;
                                         N=N, sq=sq, q=ss.q, pr=pr,
                                         Mv_x=Mv_x, Mv_phase=Mv_phase, Mv_buoy=Mv_buoy,
                                         rho_cp_fun=rho_cp_fun,
                                         alpha_rho_fun=alpha_rho_fun,
                                         steady_thn=steady_thn)
        # Upper block-triangular preconditioner:
        #   1) solve Ar' * z_th = b_th (and Ar_W' * z_chi = b_chi if weak)
        #   2) solve -S' * [z_u; z_p] = [b_u - (d r_E / du)' z_th - (d r_W / du)' z_chi; b_p]
        precond = b -> begin
            z = zeros(Float64, ntot)
            zth = FArT \ b[(nf + nfp + 1):(nf + nfp + nt)]
            z[(nf + nfp + 1):(nf + nfp + nt)] = zth
            gu_E, _, gp_diss, _ = _semquad_adj_energy_u_T(
                sq, pr, theta, ctx.theta_n, u_e, Cfree * zth;
                qt=ctx.qt, advection=adv_ctx,
                eta_fun=ctx.eta_fun, deta_T_fun=ctx.deta_T_fun,
                deta_eps_fun=ctx.deta_eps_fun,
                dp_fun=ctx.dp_fun, dchi_fun=dchi_ctx,
                dissipation_fun=diss_ctx,
                pfull=hasproperty(ctx, :pfull) ? ctx.pfull : nothing,
                sp=hasproperty(ctx, :sp) ? ctx.sp : nothing,
                phases=ctx.phases, latent_implicit=ctx.latent_implicit,
                rho_cp_fun=rho_cp_fun, alpha_rho_fun=alpha_rho_fun,
                u_stokes=ufull, gauge_proj=gp_ctx)
            if is_weak
                zchi = FArWT \ b[(nf + nfp + nt + 1):ntot]
                z[(nf + nfp + nt + 1):ntot] = zchi
                gu_W = _semquad_adj_weak_u_T(
                    sq, ctx.sp, pr, theta, u_e, ctx.pfull, ctx.chi,
                    ctx.partsW.Cfree * zchi;
                    qt=ctx.qt, advection=adv_ctx, grain_d=gd_ctx, gauge_proj=gp_ctx)
                gu_E = gu_E .+ gu_W
            end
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
    end
    if rel > max(10.0 * tol, 1.0e-6)
        @warn("Adjoint GMRES did not reach tolerance tol=$(tol) (rel=$(rel), iters=$(nit)).")
    end
    lu_v = lam[1:nf]
    lp_v = lam[(nf + 1):(nf + nfp)]
    lth_v = lam[(nf + nfp + 1):(nf + nfp + nt)]
    lchi_v = is_weak ? lam[(nf + nfp + nt + 1):ntot] : nothing
    return (lambda=lam, lu=lu_v, lp=lp_v, lth=lth_v,
            lambda_u=Cu * lu_v, lambda_p=Cp * lp_v, lambda_theta=Cfree * lth_v,
            dPhi_dtheta_raw=dth_raw_copy,
            lchi=lchi_v,
            lambda_chi=(is_weak ? (ctx.partsW.Cfree * (lchi_v::Vector{Float64})) : nothing),
            rel=rel, iters=nit, ctx=ctx, t_eval=t_eval)
end

"""
    solve_semquad_adjoint_transient(ss, qt, pr, theta0, trajectory, make_eta,
                                    dPhi_du_list, dPhi_dp_list, dPhi_dtheta_list;
                                    t0=0.0, advection=:galerkin,
                                    tol=1.0e-10, krylov=80, restart=30,
                                    linear=:direct, mg_smoother=:auto,
                                    mg_smoothing=:auto, mg_omega=nothing,
                                    mg_vel_solver=:auto, mg_tol=1.0e-4,
                                    mg_pressure_eta_tol=SEMQUAD_PRESSURE_DEFAULT_ETA_TOL,
                                    mg_threads=nothing, assemble_threads=1,
                                    mass_form=:anelastic, make_eta_for_pr=nothing,
                                    phases=PhaseTransition[],
                                    comp_buoy=nothing, make_buoy=nothing,
                                    rho_cp_fun=nothing, alpha_rho_fun=nothing,
                                    K_extra=nothing, check_residual=false)
        -> NamedTuple{(:adjoints, :grad_theta0, :max_rel)}

Reverse-mode checkpointed discrete adjoint solver over a forward transient
trajectory `trajectory = [(theta=..., ux=..., uz=..., pv=..., dt=...), ...]`
of length `Nsteps` (step 1 uses Backward Euler from `theta0`; steps `n >= 2`
use BDF2 with `(dt_n, dt_{n-1})`, matching `semquad_step_newton`).  Supports
`linear = :direct`, `:mg` (matrix-free MG transpose saddle), and `:auto`.

Returns:
- `adjoints`: `Vector` of length `Nsteps` containing each step's adjoint solve
  result (`lambda_u`, `lambda_p`, `lambda_theta`, `ctx`, `rel`, `iters`).
- `grad_theta0`: exact discrete gradient `dPhi / d(theta0)` (length `sq.N`)
  accounting for both the Backward Euler term at step 1 and the BDF2 `theta_nm1`
  term at step 2.
- `max_rel`: maximum relative Krylov residual across all reverse steps.

Note: lagged-`theta_n` energy-operator dependencies (`heating_adiabatic`,
`rho_cp`, `rho_heating`, `rho_cp_fun`, `alpha_rho_fun`, `T`-dependent `k_fun`,
and lagged phase latent heat) are propagated automatically across reverse steps
to second-order discrete consistency.
"""
function solve_semquad_adjoint_transient(ss::SemStokes, qt::Quadtree, pr::Params,
                                         theta0::Vector{Float64},
                                         trajectory::AbstractVector,
                                         make_eta::Function,
                                         dPhi_du_list::AbstractVector,
                                         dPhi_dp_list::AbstractVector,
                                         dPhi_dtheta_list::AbstractVector;
                                         t0::Float64=0.0,
                                         advection::Symbol=:galerkin,
                                         ev::Float64=0.0,
                                         ev_cmax::Float64=0.052,
                                         ev_alpha::Int=2,
                                         ev_timestep::Union{Int,AbstractVector{Int}}=0,
                                         tol::Float64=1.0e-10,
                                         krylov::Int=80, restart::Int=30,
                                         linear::Symbol=:direct,
                                         mg_smoother::Symbol=:auto,
                                         mg_smoothing::Symbol=:auto,
                                         mg_omega::Union{Nothing,Float64}=nothing,
                                         mg_vel_solver::Symbol=:auto,
                                         mg_tol::Float64=1.0e-4,
                                         mg_pressure_eta_tol::Float64=SEMQUAD_PRESSURE_DEFAULT_ETA_TOL,
                                         mg_threads::Union{Nothing,Int}=nothing,
                                         assemble_threads::Int=1,
                                         mass_form::Symbol=:anelastic,
                                         make_eta_for_pr::Union{Nothing,Function}=nothing,
                                         phases::Vector{PhaseTransition}=PhaseTransition[],
                                         latent_scheme::Symbol=:lagged,
                                         chi0::Union{Nothing,Vector{Float64}}=nothing,
                                         dPhi_dchi_list::Union{Nothing,AbstractVector}=nothing,
                                         txx0::Union{Nothing,Vector{Float64}}=nothing,
                                         tyy0::Union{Nothing,Vector{Float64}}=nothing,
                                         txy0::Union{Nothing,Vector{Float64}}=nothing,
                                         dPhi_dtau_list::Union{Nothing,AbstractVector}=nothing,
                                         grain_d::Union{Nothing,Vector{Float64}}=nothing,
                                         comp_buoy::Union{Nothing,Function}=nothing,
                                         make_buoy::Union{Nothing,Function}=nothing,
                                         rho_cp_fun::Union{Nothing,Function}=nothing,
                                         alpha_rho_fun::Union{Nothing,Function}=nothing,
                                         K_extra::Union{Nothing,SparseMatrixCSC{Float64,Int}}=nothing,
                                         check_residual::Bool=false)
    _validate_adjoint_physics(pr; mass_form=mass_form, advection=advection,
                              ev=ev, phases=phases, latent_scheme=latent_scheme)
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
    t_steps = Vector{Float64}(undef, Nsteps)
    t_acc = t0
    for k in 1:Nsteps
        t_acc += Float64(trajectory[k].dt)
        t_steps[k] = t_acc
    end
    is_weak = weak_active(pr)
    chi0_use = is_weak ? (chi0 === nothing ? zeros(Float64, N) : chi0) : nothing
    is_ve = (pr.shear_modulus > 0.0 || pr.G_fun !== nothing)
    txx0_use = is_ve ? (txx0 === nothing ? zeros(Float64, N) : txx0) : nothing
    tyy0_use = is_ve ? (tyy0 === nothing ? zeros(Float64, N) : tyy0) : nothing
    txy0_use = is_ve ? (txy0 === nothing ? zeros(Float64, N) : txy0) : nothing
    if is_weak
        for k in 1:Nsteps
            hasproperty(trajectory[k], :chi) || throw(ArgumentError(
                "solve_semquad_adjoint_transient with weak_active(pr) requires trajectory[$k].chi"))
        end
    end
    if is_ve
        for k in 1:Nsteps
            (hasproperty(trajectory[k], :txx) && hasproperty(trajectory[k], :tyy) &&
             hasproperty(trajectory[k], :txy)) || throw(ArgumentError(
                "solve_semquad_adjoint_transient with Maxwell/VEP requires trajectory[$k].(txx, tyy, txy)"))
        end
    end

    # Reverse sweep n = Nsteps, ..., 1
    next1_M_lth = zeros(Float64, N)   # -(d r_E^{n+1}/d theta_n)' lth_{n+1}
    next2_M_lth = zeros(Float64, N)   # +(d r_E^{n+2}/d theta_n)' lth_{n+2}
    prev_cc_M_lth = zeros(Float64, N) # +(d r_E^{n+1}/d theta_{n-1})' lth_{n+1}
    cb_1 = 0.0; M_1 = nothing; lth_1 = zeros(Float64, N)
    cc_2 = 0.0; M_2 = nothing; lth_2 = zeros(Float64, N)
    g_lag_1 = nothing
    g_ev_1 = zeros(Float64, N)
    g_ev_2 = zeros(Float64, N)

    next1_MW_lchi = is_weak ? zeros(Float64, N) : Float64[]
    next2_MW_lchi = is_weak ? zeros(Float64, N) : Float64[]
    prev_cc_MW_lchi = is_weak ? zeros(Float64, N) : Float64[]
    cbW_1 = 0.0; MW_1 = nothing; lchi_1 = is_weak ? zeros(Float64, N) : Float64[]
    ccW_2 = 0.0; MW_2 = nothing; lchi_2 = is_weak ? zeros(Float64, N) : Float64[]

    l_txx_carry = is_ve ? zeros(Float64, N) : Float64[]
    l_tyy_carry = is_ve ? zeros(Float64, N) : Float64[]
    l_txy_carry = is_ve ? zeros(Float64, N) : Float64[]

    Mv_x_hoist, Mv_hoist = if !_has_time_dep_closures(pr)
        sq.geom isa CartesianBox ? (nothing, buoyancy_mass_matrix(sq, pr)) :
                                   _semquad_mapped_buoyancy_masses(sq, pr)
    else
        (nothing, nothing)
    end

    for n in Nsteps:-1:1
        st = trajectory[n]
        th_n = n == 1 ? theta0 : trajectory[n - 1].theta
        th_nm1 = n <= 2 ? theta0 : trajectory[n - 2].theta
        ch_cur = is_weak ? st.chi : nothing
        ch_n = is_weak ? (n == 1 ? chi0_use : trajectory[n - 1].chi) : nothing
        ch_nm1 = is_weak ? (n <= 2 ? chi0_use : trajectory[n - 2].chi) : nothing
        tx_n = is_ve ? (n == 1 ? txx0_use : trajectory[n - 1].txx) : nothing
        ty_n = is_ve ? (n == 1 ? tyy0_use : trajectory[n - 1].tyy) : nothing
        tz_n = is_ve ? (n == 1 ? txy0_use : trajectory[n - 1].txy) : nothing
        dt_n = Float64(st.dt)
        dt_prev = n == 1 ? dt_n : Float64(trajectory[n - 1].dt)
        firststep = (n == 1)
        ev_ts_n = ev_timestep isa Int ? ev_timestep : Int(ev_timestep[n])
        pr_n, hs_n = _adjoint_step_params(pr, t_steps[n])
        mk_n = make_eta_for_pr === nothing ? make_eta : make_eta_for_pr(pr_n)
        use_mg_n, mg_nt_n = _adjoint_resolve_linear(
            linear, ss, st.theta, vcat(st.ux, st.uz), st.pv, mk_n,
            mg_smoother, mg_vel_solver, mg_tol, mg_threads)
        opt_n = _StepCtxOpts(dt_n, dt_prev, firststep, advection,
                             ev, ev_cmax, ev_alpha, ev_ts_n,
                             0.0, phases, latent_scheme,
                             ch_cur, ch_n, ch_nm1, 0.0, 0.052,
                             nothing, nothing, grain_d,
                             nothing, nothing, nothing, nothing, nothing,
                             comp_buoy, make_buoy, rho_cp_fun, alpha_rho_fun,
                             mass_form, nothing, K_extra, nothing,
                             hs_n, use_mg_n, mg_nt_n, assemble_threads)
        ctx, ufull = _semquad_adjoint_step_ctx_impl(
            ss, qt, pr_n, th_nm1, th_n, st.theta, st.ux, st.uz, st.pv,
            Base.inferencebarrier(mk_n), leaves, opt_n, tx_n, ty_n, tz_n)
        check_residual && _check_adjoint_forward_residual(ctx, st.theta, tol, "step $n")

        du_rhs = copy(dPhi_du_list[n])
        dp_rhs = copy(dPhi_dp_list[n])
        dth_rhs = copy(dPhi_dtheta_list[n])
        dchi_rhs = is_weak ?
                   (dPhi_dchi_list === nothing || dPhi_dchi_list[n] === nothing ?
                    zeros(Float64, N) : copy(dPhi_dchi_list[n])) : nothing
        if n <= Nsteps - 1
            dth_rhs .+= next1_M_lth
            is_weak && ((dchi_rhs::Vector{Float64}) .+= next1_MW_lchi)
        end
        if n <= Nsteps - 2
            dth_rhs .-= next2_M_lth
            is_weak && ((dchi_rhs::Vector{Float64}) .-= next2_MW_lchi)
        end

        sv_n = nothing
        if is_ve
            mv = ctx.maxwell_vep
            mu_xx = copy(l_txx_carry); mu_yy = copy(l_tyy_carry); mu_xy = copy(l_txy_carry)
            if dPhi_dtau_list !== nothing && dPhi_dtau_list[n] !== nothing
                dtau_n = dPhi_dtau_list[n]
                mu_xx .+= dtau_n[1]; mu_yy .+= dtau_n[2]; mu_xy .+= dtau_n[3]
            end
            sv_n = mv.stress_vjp(st.theta, ctx.u_energy, st.pv, ch_cur, mu_xx, mu_yy, mu_xy)
            du_rhs .+= sv_n.gu
            dp_rhs .+= sv_n.gp
            dth_rhs .+= sv_n.gth
            is_weak && ((dchi_rhs::Vector{Float64}) .+= sv_n.gchi)
        end

        adj = _solve_adjoint_from_ctx(ctx, ss, qt, pr_n, st.theta, ufull,
                                      du_rhs, dp_rhs, dth_rhs;
                                      dPhi_dtheta_raw=dPhi_dtheta_list[n],
                                      dPhi_dchi=dchi_rhs,
                                      tol=tol, krylov=krylov, restart=restart,
                                      rho_cp_fun=rho_cp_fun,
                                      alpha_rho_fun=alpha_rho_fun,
                                      mg_smoother=mg_smoother,
                                      Mv_pre=Mv_hoist, Mv_x_pre=Mv_x_hoist,
                                      mg_smoothing=mg_smoothing,
                                      mg_omega=mg_omega,
                                      mg_vel_solver=mg_vel_solver,
                                      mg_tol=mg_tol,
                                      mg_pressure_eta_tol=mg_pressure_eta_tol,
                                      mg_threads=mg_nt_n,
                                      t_eval=t_steps[n])
        if is_ve
            mv = ctx.maxwell_vep
            rt = mv.res_tau_vjp(st.theta, ufull, ctx.u_energy, st.pv, ch_cur,
                                adj.lambda_u, adj.lambda_theta; gauge=ctx.sys.gauge)
            l_txx_carry = rt[1] .+ sv_n.g_txx_n
            l_tyy_carry = rt[2] .+ sv_n.g_tyy_n
            l_txy_carry = rt[3] .+ sv_n.g_txy_n
            adj = merge(adj, (mu_tau=(mu_xx, mu_yy, mu_xy),))
        end
        adjoints[n] = adj
        max_rel = max(max_rel, adj.rel)

        g_lag_n = _semquad_adj_energy_thn_T(
            sq, pr_n, st.theta, th_n, th_nm1, ctx.u_energy, adj.lambda_theta,
            ctx.parts.ca, ctx.parts.cb, ctx.parts.cc;
            qt=qt, advection=advection,
            phases=phases, latent_implicit=ctx.latent_implicit,
            rho_cp_fun=rho_cp_fun, alpha_rho_fun=alpha_rho_fun,
            heating_scale=hs_n)

        gthn_ev_n = nothing
        gthnm1_ev_n = nothing
        if ev > 0.0
            _, gthn_ev_n, gthnm1_ev_n = _semquad_adj_ev_T(
                sq, pr_n, st.theta, th_n, th_nm1, ctx.u_energy, adj.lambda_theta,
                dt_n, dt_prev;
                ev=ev, ev_cmax=ev_cmax, ev_alpha=ev_alpha, ev_timestep=ev_ts_n)
        end

        # Shift reverse BDF2 mass-coupling terms for step n - 1
        if n == 2
            cc_2 = ctx.parts.cc; M_2 = ctx.parts.M; lth_2 = adj.lambda_theta
            gthnm1_ev_n !== nothing && (g_ev_2 .= gthnm1_ev_n)
            if is_weak
                ccW_2 = ctx.partsW.cc; MW_2 = ctx.partsW.M; lchi_2 = adj.lambda_chi
            end
        elseif n == 1
            cb_1 = ctx.parts.cb; M_1 = ctx.parts.M; lth_1 = adj.lambda_theta
            g_lag_1 = g_lag_n
            if gthn_ev_n !== nothing
                @. g_ev_1 = gthn_ev_n + gthnm1_ev_n
            end
            if is_weak
                cbW_1 = ctx.partsW.cb; MW_1 = ctx.partsW.M; lchi_1 = adj.lambda_chi
            end
        end
        if n >= 2
            next2_M_lth = n <= Nsteps - 1 ? copy(prev_cc_M_lth) : zeros(Float64, N)
            prev_cc_M_lth = ctx.parts.cc * (transpose(ctx.parts.M) * adj.lambda_theta)
            gthnm1_ev_n === nothing || (prev_cc_M_lth .+= gthnm1_ev_n)
            next1_M_lth = ctx.parts.cb * (transpose(ctx.parts.M) * adj.lambda_theta)
            g_lag_n === nothing || (next1_M_lth .+= g_lag_n)
            gthn_ev_n === nothing || (next1_M_lth .-= gthn_ev_n)
            if is_weak
                next2_MW_lchi = n <= Nsteps - 1 ? copy(prev_cc_MW_lchi) : zeros(Float64, N)
                prev_cc_MW_lchi = ctx.partsW.cc * (transpose(ctx.partsW.M) * adj.lambda_chi)
                next1_MW_lchi = ctx.partsW.cb * (transpose(ctx.partsW.M) * adj.lambda_chi)
            end
        end
    end

    # Gradient w.r.t. initial condition theta0 (enters step 1 via -cb_1 M_1 theta0,
    # lagged theta_n, EV theta_n/theta_nm1; step 2 via +cc_2 M_2 theta0 and EV theta_nm1)
    grad_theta0 = cb_1 * (transpose(M_1) * lth_1)
    if g_lag_1 !== nothing
        grad_theta0 .+= g_lag_1
    end
    if ev > 0.0
        grad_theta0 .-= g_ev_1
        grad_theta0 .-= g_ev_2
    end
    if M_2 !== nothing && cc_2 != 0.0
        grad_theta0 .-= cc_2 * (transpose(M_2) * lth_2)
    end
    grad_chi0 = if is_weak
        gc = cbW_1 * (transpose(MW_1) * lchi_1)
        if MW_2 !== nothing && ccW_2 != 0.0
            gc .-= ccW_2 * (transpose(MW_2) * lchi_2)
        end
        gc
    else
        nothing
    end
    grad_tau0 = is_ve ? (txx=l_txx_carry, tyy=l_tyy_carry, txy=l_txy_carry) : nothing
    return (adjoints=adjoints, grad_theta0=grad_theta0,
            grad_chi0=grad_chi0, grad_tau0=grad_tau0, max_rel=max_rel)
end
