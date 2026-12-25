# Bind time-dependent `(x, y, t)` closures and `H_half_life` radiogenic decay
# scale at step evaluation time `t_step`.
@inline function _adjoint_step_params(pr::Params, t_step::Float64,
                                      hs_override::Union{Nothing,Float64}=nothing)
    pr_t = _has_time_dep_closures(pr) ? _bind_params_time(pr, t_step) : pr
    hs_t = hs_override !== nothing ? hs_override :
           (isfinite(pr.H_half_life) ? exp(-log(2.0) * t_step / pr.H_half_life) : 1.0)
    return pr_t, hs_t
end

# Build `_semquad_step_residual_ctx` at a solved forward state `(theta, ux, uz, pv)`,
# automatically recovering the exact pinned Stokes velocity `u_stokes` when a
# `:rotation` or `:x_translation` gauge is active so `ctx.rS/rC` match the
# forward Newton fixed point and `ctx.u_energy == vcat(ux, uz)`.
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
                                   mass_form::Symbol=:anelastic,
                                   phases::Vector{PhaseTransition}=PhaseTransition[],
                                   comp_buoy::Union{Nothing,Function}=nothing,
                                   make_buoy::Union{Nothing,Function}=nothing,
                                   rho_cp_fun::Union{Nothing,Function}=nothing,
                                   alpha_rho_fun::Union{Nothing,Function}=nothing,
                                   K_extra::Union{Nothing,SparseMatrixCSC{Float64,Int}}=nothing,
                                   heating_scale::Float64=1.0)
    uf = vcat(ux, uz)
    ctx = _semquad_step_residual_ctx(
        ss, qt, pr, th_nm1, th_n, theta, uf, pv, make_eta, leaves;
        dt=dt, dt_prev=dt_prev, firststep=firststep,
        advection=advection,
        mass_form=mass_form, phases=phases, latent_scheme=:lagged,
        comp_buoy=comp_buoy, make_buoy=make_buoy,
        rho_cp_fun=rho_cp_fun, alpha_rho_fun=alpha_rho_fun,
        K_extra=K_extra, heating_scale=heating_scale, use_mg=false)
    _validate_adjoint_deta_T(pr, ctx.deta_T_fun)
    if ctx.sys.gauge !== :none && ctx.sys.gauge_dof > 0
        u_s = _semquad_unproject_gauge(uf, ss.su, ctx.sys.gauge, ctx.sys.gauge_dof)
        if u_s !== uf
            ctx = _semquad_step_residual_ctx(
                ss, qt, pr, th_nm1, th_n, theta, u_s, pv, make_eta, leaves;
                dt=dt, dt_prev=dt_prev, firststep=firststep,
                advection=advection,
                mass_form=mass_form, phases=phases, latent_scheme=:lagged,
                comp_buoy=comp_buoy, make_buoy=make_buoy,
                rho_cp_fun=rho_cp_fun, alpha_rho_fun=alpha_rho_fun,
                K_extra=K_extra, heating_scale=heating_scale, use_mg=false)
            return ctx, u_s
        end
    end
    return ctx, uf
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
                                   advection::Symbol=:galerkin,
                                   phases::Vector{PhaseTransition}=PhaseTransition[],
                                   rho_cp_fun::Union{Nothing,Function}=nothing,
                                   alpha_rho_fun::Union{Nothing,Function}=nothing,
                                   heating_scale::Float64=1.0)
    do_adiab = pr.Di > 0.0 && pr.heating_adiabatic
    has_rcp_fun = rho_cp_fun !== nothing
    has_ar_fun = alpha_rho_fun !== nothing
    rho_cp_eff = pr.rho_cp || pr.rho_heating
    lat_active = semquad_latent_active(pr, phases)
    k_takes_T = pr.k_fun !== nothing && applicable(pr.k_fun, 0.0, 0.0, 0.0)
    (!do_adiab && !has_rcp_fun && !rho_cp_eff && !lat_active && !k_takes_T) && return nothing

    N = sq.N
    p = sq.p
    n = p + 1
    nv = n * n
    fd = make_fedata(p, p - 1)
    g = sq.geom
    is_box = g isa CartesianBox
    weak_base = (pr.k_fun !== nothing) || _geom_weak_base(g)
    nodal_weak_base = weak_base && (g isa FreeSurfaceAnnulus)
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
            dlat_cp_dT = 0.0
            dlat_z_dT = 0.0
            if lat_active
                for i in eachindex(phases)
                    Li = lcoef[i]; pt = phases[i]
                    lat_cp += Li * phase_dgamma_dT(pt, h, Tq)
                    dlat_cp_dT += Li * (phase_dgamma_dT(pt, h, Tq + hT) -
                                        phase_dgamma_dT(pt, h, Tq - hT)) * inv_2hT
                    dlat_z_dT += Li * (phase_dgamma_dz(pt, h, Tq + hT) -
                                       phase_dgamma_dz(pt, h, Tq - hT)) * inv_2hT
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
            if drho_dT != 0.0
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
                dL_dT += drho_dT * ((1.0 + lat_cp) * L_time_adv + r_base * wq)
            end
            if dlat_cp_dT != 0.0 || dlat_z_dT != 0.0
                dL_dT += dlat_cp_dT * rho * L_time_adv + dlat_z_dT * ugh * wq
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
                                 tol=1.0e-10, krylov=80, restart=30,
                                 mass_form=:anelastic,
                                 phases=PhaseTransition[],
                                 comp_buoy=nothing, make_buoy=nothing,
                                 rho_cp_fun=nothing, alpha_rho_fun=nothing,
                                 K_extra=nothing, heating_scale=1.0,
                                 check_residual=false)
        -> NamedTuple{(:lambda, :lu, :lp, :lth, :lambda_u, :lambda_p,
                       :lambda_theta, :dPhi_dtheta_raw, :rel, :iters, :ctx)}

Solve the discrete coupled adjoint linear system `J' * lambda = dPhi_dx` at
state `(theta, ux, uz, pv)` using upper block-triangular preconditioned GMRES
(mirroring [`semquad_step_newton`](@ref)'s lower block-triangular preconditioner).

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
                                      tol::Float64=1.0e-10,
                                      krylov::Int=80, restart::Int=30,
                                      mass_form::Symbol=:anelastic,
                                      make_eta_for_pr::Union{Nothing,Function}=nothing,
                                      phases::Vector{PhaseTransition}=PhaseTransition[],
                                      comp_buoy::Union{Nothing,Function}=nothing,
                                      make_buoy::Union{Nothing,Function}=nothing,
                                      rho_cp_fun::Union{Nothing,Function}=nothing,
                                      alpha_rho_fun::Union{Nothing,Function}=nothing,
                                      K_extra::Union{Nothing,SparseMatrixCSC{Float64,Int}}=nothing,
                                      heating_scale::Union{Nothing,Float64}=nothing,
                                      check_residual::Bool=false)
    _validate_adjoint_physics(pr; mass_form=mass_form, advection=advection, phases=phases)
    sq = ss.su
    N = sq.N
    length(dPhi_du) == 2 * N || throw(ArgumentError("dPhi_du must have length 2*N = $(2*N)"))
    length(dPhi_dp) == ss.sp.N || throw(ArgumentError("dPhi_dp must have length sp.N = $(ss.sp.N)"))
    length(dPhi_dtheta) == N || throw(ArgumentError("dPhi_dtheta must have length N = $N"))

    steady_mode = (theta_n === nothing) && (theta_nm1 === nothing) && (dt >= 1.0e20)
    th_n_use = theta_n === nothing ? theta : theta_n
    th_nm1_use = theta_nm1 === nothing ? th_n_use : theta_nm1
    pr_t, hs_t = _adjoint_step_params(pr, t_eval, heating_scale)
    mk_t = make_eta_for_pr === nothing ? make_eta : make_eta_for_pr(pr_t)
    leaves = Set(qt.leaves)
    ctx, ufull = _semquad_adjoint_step_ctx(
        ss, qt, pr_t, th_nm1_use, th_n_use, theta, ux, uz, pv, mk_t, leaves;
        dt=dt, dt_prev=dt_prev, firststep=firststep,
        advection=advection,
        mass_form=mass_form, phases=phases,
        comp_buoy=comp_buoy, make_buoy=make_buoy,
        rho_cp_fun=rho_cp_fun, alpha_rho_fun=alpha_rho_fun,
        K_extra=K_extra, heating_scale=hs_t)
    check_residual && _check_adjoint_forward_residual(ctx, theta, tol, "steady")
    return _solve_adjoint_from_ctx(ctx, ss, qt, pr_t, theta, ufull,
                                   dPhi_du, dPhi_dp, dPhi_dtheta;
                                   dPhi_dtheta_raw=dPhi_dtheta,
                                   tol=tol, krylov=krylov, restart=restart,
                                   rho_cp_fun=rho_cp_fun,
                                   alpha_rho_fun=alpha_rho_fun,
                                   steady_thn=steady_mode)
end

function _solve_adjoint_from_ctx(ctx, ss::SemStokes, qt::Quadtree, pr::Params,
                                 theta::Vector{Float64}, ufull::Vector{Float64},
                                 dPhi_du::Vector{Float64},
                                 dPhi_dp::Vector{Float64},
                                 dPhi_dtheta::Vector{Float64};
                                 dPhi_dtheta_raw::Vector{Float64}=dPhi_dtheta,
                                 tol::Float64=1.0e-10,
                                 krylov::Int=80, restart::Int=30,
                                 rho_cp_fun::Union{Nothing,Function}=nothing,
                                 alpha_rho_fun::Union{Nothing,Function}=nothing,
                                 steady_thn::Bool=false)
    sq = ss.su
    N = sq.N
    g = sq.geom
    nf, nfp, nt = ctx.nf, ctx.nfp, ctx.nt
    Cu, Cp, Cfree = ctx.sys.Cu, ctx.sys.Cp, ctx.parts.Cfree
    gp_ctx = hasproperty(ctx, :gauge_proj) ? ctx.gauge_proj : nothing
    u_e = hasproperty(ctx, :u_energy) ? ctx.u_energy : ufull
    dPhi_du_eff = gp_ctx === nothing ? dPhi_du : _semquad_apply_gauge_proj_T(gp_ctx, dPhi_du)
    dth_raw_copy = copy(dPhi_dtheta_raw)

    rhs_u = Cu' * dPhi_du_eff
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
                dPhi_dtheta_raw=dth_raw_copy,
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

    # Transpose saddle LU `[Kred' Bs'; (Bt+Kp)' 0]` with shift ladder and transpose energy LU `Ar'`
    Bt_jac = ctx.sys.Kp_red === nothing ? ctx.sys.Bt : (ctx.sys.Bt + ctx.sys.Kp_red)
    ST = [transpose(ctx.sys.Kred) transpose(ctx.sys.Bs);
          transpose(Bt_jac) spzeros(Float64, nfp, nfp)]
    ST_lu = _adjoint_saddle_lu(ST; b=vcat(-rhs_u, -rhs_p))
    FArT = lu(SparseMatrixCSC{Float64,Int}(transpose(ctx.parts.Ar)))

    jtvp = x -> semquad_adjoint_jtvp(ctx, theta, ufull, x, Mv;
                                     N=N, sq=sq, q=ss.q, pr=pr,
                                     Mv_x=Mv_x, Mv_phase=Mv_phase, Mv_buoy=Mv_buoy,
                                     rho_cp_fun=rho_cp_fun,
                                     alpha_rho_fun=alpha_rho_fun,
                                     steady_thn=steady_thn)
    # Upper block-triangular preconditioner:
    #   1) solve Ar' * z_th = b_th
    #   2) solve -S' * [z_u; z_p] = [b_u - (d r_E / du)' z_th; b_p]
    precond = b -> begin
        z = zeros(Float64, nf + nfp + nt)
        zth = FArT \ b[(nf + nfp + 1):end]
        z[(nf + nfp + 1):end] = zth
        adv_ctx = hasproperty(ctx, :advection) ? ctx.advection : :galerkin
        gu_E, _, gp_diss = _semquad_adj_energy_u_T(
            sq, pr, theta, ctx.theta_n, u_e, Cfree * zth;
            advection=adv_ctx,
            eta_fun=ctx.eta_fun, deta_T_fun=ctx.deta_T_fun,
            deta_eps_fun=ctx.deta_eps_fun,
            dp_fun=ctx.dp_fun,
            pfull=hasproperty(ctx, :pfull) ? ctx.pfull : nothing,
            sp=hasproperty(ctx, :sp) ? ctx.sp : nothing,
            phases=ctx.phases, latent_implicit=ctx.latent_implicit,
            rho_cp_fun=rho_cp_fun, alpha_rho_fun=alpha_rho_fun,
            u_stokes=ufull, gauge_proj=gp_ctx)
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
    if rel > max(10.0 * tol, 1.0e-6)
        @warn("Adjoint GMRES did not reach tolerance tol=$(tol) (rel=$(rel), iters=$(nit)).")
    end
    lu_v = lam[1:nf]
    lp_v = lam[(nf + 1):(nf + nfp)]
    lth_v = lam[(nf + nfp + 1):end]
    return (lambda=lam, lu=lu_v, lp=lp_v, lth=lth_v,
            lambda_u=Cu * lu_v, lambda_p=Cp * lp_v, lambda_theta=Cfree * lth_v,
            dPhi_dtheta_raw=dth_raw_copy,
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
                                         tol::Float64=1.0e-10,
                                         krylov::Int=80, restart::Int=30,
                                         mass_form::Symbol=:anelastic,
                                         make_eta_for_pr::Union{Nothing,Function}=nothing,
                                         phases::Vector{PhaseTransition}=PhaseTransition[],
                                         comp_buoy::Union{Nothing,Function}=nothing,
                                         make_buoy::Union{Nothing,Function}=nothing,
                                         rho_cp_fun::Union{Nothing,Function}=nothing,
                                         alpha_rho_fun::Union{Nothing,Function}=nothing,
                                         K_extra::Union{Nothing,SparseMatrixCSC{Float64,Int}}=nothing,
                                         check_residual::Bool=false)
    _validate_adjoint_physics(pr; mass_form=mass_form, advection=advection, phases=phases)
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

    # Reverse sweep n = Nsteps, ..., 1
    next1_M_lth = zeros(Float64, N)   # c_b^{n+1} * (M^{n+1})' * lth + lagged th_n deriv
    next2_M_lth = zeros(Float64, N)   # c_c^{n+2} * (M^{n+2})' * lambda_theta^{n+2}
    cb_1 = 0.0; M_1 = nothing; lth_1 = zeros(Float64, N)
    cc_2 = 0.0; M_2 = nothing; lth_2 = zeros(Float64, N)
    g_lag_1 = nothing

    for n in Nsteps:-1:1
        st = trajectory[n]
        th_n = n == 1 ? theta0 : trajectory[n - 1].theta
        th_nm1 = n <= 2 ? theta0 : trajectory[n - 2].theta
        dt_n = Float64(st.dt)
        dt_prev = n == 1 ? dt_n : Float64(trajectory[n - 1].dt)
        firststep = (n == 1)
        pr_n, hs_n = _adjoint_step_params(pr, t_steps[n])
        mk_n = make_eta_for_pr === nothing ? make_eta : make_eta_for_pr(pr_n)
        ctx, ufull = _semquad_adjoint_step_ctx(
            ss, qt, pr_n, th_nm1, th_n, st.theta, st.ux, st.uz, st.pv, mk_n, leaves;
            dt=dt_n, dt_prev=dt_prev, firststep=firststep,
            advection=advection,
            mass_form=mass_form, phases=phases,
            comp_buoy=comp_buoy, make_buoy=make_buoy,
            rho_cp_fun=rho_cp_fun, alpha_rho_fun=alpha_rho_fun,
            K_extra=K_extra, heating_scale=hs_n)
        check_residual && _check_adjoint_forward_residual(ctx, st.theta, tol, "step $n")
        # Augmented energy RHS from future BDF2 levels (n+1 and n+2):
        #   dPhi/dtheta^n + c_b^{n+1} M_{n+1}' lth_{n+1} + g_lag_{n+1} - c_c^{n+2} M_{n+2}' lth_{n+2}
        dth_rhs = copy(dPhi_dtheta_list[n])
        if n <= Nsteps - 1
            dth_rhs .+= next1_M_lth
        end
        if n <= Nsteps - 2
            dth_rhs .-= next2_M_lth
        end
        adj = _solve_adjoint_from_ctx(ctx, ss, qt, pr_n, st.theta, ufull,
                                      dPhi_du_list[n], dPhi_dp_list[n], dth_rhs;
                                      dPhi_dtheta_raw=dPhi_dtheta_list[n],
                                      tol=tol, krylov=krylov, restart=restart,
                                      rho_cp_fun=rho_cp_fun,
                                      alpha_rho_fun=alpha_rho_fun)
        adjoints[n] = adj
        max_rel = max(max_rel, adj.rel)

        g_lag_n = _semquad_adj_energy_thn_T(
            sq, pr_n, st.theta, th_n, th_nm1, ctx.u_energy, adj.lambda_theta,
            ctx.parts.ca, ctx.parts.cb, ctx.parts.cc;
            advection=advection,
            phases=phases, rho_cp_fun=rho_cp_fun, alpha_rho_fun=alpha_rho_fun,
            heating_scale=hs_n)

        # Shift reverse BDF2 mass-coupling terms for step n - 1
        if n == 2
            cc_2 = ctx.parts.cc
            M_2 = ctx.parts.M
            lth_2 = adj.lambda_theta
        elseif n == 1
            cb_1 = ctx.parts.cb
            M_1 = ctx.parts.M
            lth_1 = adj.lambda_theta
            g_lag_1 = g_lag_n
        end
        if n >= 2
            if n <= Nsteps - 1
                adj_np1 = adjoints[n + 1]
                next2_M_lth = adj_np1.ctx.parts.cc * (transpose(adj_np1.ctx.parts.M) * adj_np1.lambda_theta)
            else
                fill!(next2_M_lth, 0.0)
            end
            next1_M_lth = ctx.parts.cb * (transpose(ctx.parts.M) * adj.lambda_theta)
            g_lag_n === nothing || (next1_M_lth .+= g_lag_n)
        end
    end

    # Gradient w.r.t. initial condition theta0 (enters step 1 via -cb_1 M_1 theta0
    # and lagged theta_n terms, and step 2 via +cc_2 M_2 theta0)
    grad_theta0 = cb_1 * (transpose(M_1) * lth_1)
    if g_lag_1 !== nothing
        grad_theta0 .+= g_lag_1
    end
    if M_2 !== nothing && cc_2 != 0.0
        grad_theta0 .-= cc_2 * (transpose(M_2) * lth_2)
    end
    return (adjoints=adjoints, grad_theta0=grad_theta0, max_rel=max_rel)
end
