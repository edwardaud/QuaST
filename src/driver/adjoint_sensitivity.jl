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
