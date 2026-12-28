@noinline function _driver_invoke_newton(
        cfg::_SimConfig, st::_SimLoopState, geom::AbstractGeometry,
        theta_iter::Vector{Float64},
        newton_make_eta::Function, newton_make_eta_law::Function, _step_G_fun::Function)
    ss = st.ss; qt = st.qt; sq = st.sq
    pr_step = st.pr_step
    fs_geom_ref = st.fs_geom_ref
    fs_top = cfg.fs_top; fs_bot = cfg.fs_bot; fs_theta = cfg.fs_theta
    fs_gamma_top = cfg.fs_gamma_top; fs_gamma_bot = cfg.fs_gamma_bot
    fs_kappa_surf = cfg.fs_kappa_surf; fs_scheme = cfg.fs_scheme
    fs_hooks = cfg.fs_hooks
    fs_ale_sm_eff = cfg.fs_ale_sm_eff; fs_ale_sw_eff = cfg.fs_ale_sw_eff
    theta_prev = st.theta_prev
    ux = st.ux; uz = st.uz; pv = st.pv
    vep_rm_active = cfg.vep_rm_active; has_G_fun = cfg.has_G_fun
    txx = st.txx; tyy = st.tyy; txy = st.txy
    has_mm = cfg.has_mm; has_mm_table = cfg.has_mm_table
    material_model = cfg.material_model
    comp_fields = st.comp_fields; mm_nmat = cfg.mm_nmat; grain_d = st.grain_d
    comp_eta_active = st.comp_eta_active; log_deta_C_vec = st.log_deta_C_vec
    comp_buoy_active = st.comp_buoy_active; comp_B_vec = st.comp_B_vec
    chi_iter = st.chi_iter; chi = st.chi; chi_prev = st.chi_prev
    weak_ev = cfg.w5_hooks.weak_ev; weak_ev_cmax = cfg.w5_hooks.weak_ev_cmax
    dt = st.dt; dt_prev = st.dt_prev; step = st.step; t = st.t
    advection = cfg.advection; ev = cfg.ev; ev_cmax = cfg.ev_cmax; ev_alpha = cfg.ev_alpha
    pic_tol = cfg.pic_tol; newton_maxit = cfg.newton_maxit
    newton_krylov = cfg.newton_krylov; newton_restart = cfg.newton_restart
    newton_ls = cfg.newton_ls; newton_geo_safety = cfg.newton_geo_safety
    phases = cfg.phases; latent_scheme = cfg.latent_scheme
    mass_form = cfg.mass_form; linear = cfg.linear
    mg_threads = cfg.mg_threads_explicit ? cfg.mg_threads : nothing
    assemble_threads = cfg.assemble_threads
    mg_vel_solver = cfg.mg_vel_solver; mg_smoother = cfg.mg_smoother
    mg_smoothing = cfg.mg_smoothing
    mg_omega = cfg.mg_omega; mg_pressure_eta_tol = cfg.mg_pressure_eta_tol
    mg_tol = cfg.mg_tol; verbose = cfg.verbose
    lvs_n = Set(sq.leaves)
    G_fun_n = has_G_fun ? _step_G_fun(lvs_n) : nothing
    local newton_eta_cb::Function = newton_make_eta
    local newton_make_el::Any = nothing
    local newton_make_diss::Any = nothing
    local ve_elastic::Any = nothing
    cur_g_n_base = fs_geom_ref === nothing ? geom : fs_geom_ref[]
    chi_frozen_n = cfg.weak ? nothing : st.chi
    has_melt_n = cfg.melt_active && (cfg.melt_model::KatzMeltingModel).alpha_melt > 0.0 &&
                 comp_fields !== nothing
    melt_m_n = has_melt_n ? (cfg.melt_model::KatzMeltingModel) : nothing
    melt_phi_n = has_melt_n ? comp_fields[st.melt_idx_phi] : nothing
    has_prev_tau_n = txx !== nothing && !(all(iszero, txx) && all(iszero, tyy) && all(iszero, txy))
    if vep_rm_active
        G_vep_n = G_fun_n !== nothing ? G_fun_n : pr_step.shear_modulus
        newton_eta_cb, newton_make_el = _ss_vep_newton_factories(
            sq, ss, pr_step, cur_g_n_base, txx, tyy, txy, dt,
            G_vep_n, material_model, comp_fields, mm_nmat,
            grain_d, comp_eta_active, log_deta_C_vec, lvs_n;
            chi_frozen=chi_frozen_n, melt_model=melt_m_n, melt_phi=melt_phi_n)
    elseif G_fun_n !== nothing && has_prev_tau_n
        G_nodes_n = Float64[G_fun_n(x, y) for (x, y) in sq.coords]
        N_el = sq.N
        newton_make_el = (th_e, uf_e, pf_e, cv_e) -> begin
            eta_mat = newton_make_eta_law(th_e, uf_e, pf_e, cv_e)[1]
            pr_step.maxwell_corot_load ?
                maxwell_force_stress(txx, tyy, txy,
                                     _nodal_eta(eta_mat, sq), dt,
                                     G_nodes_n;
                                     wxy=semquad_spin_component(sq, uf_e[1:N_el], uf_e[(N_el + 1):(2N_el)]),
                                     corotation=pr_step.maxwell_corotation) :
                maxwell_force_stress(txx, tyy, txy,
                                     _nodal_eta(eta_mat, sq), dt,
                                     G_nodes_n)
        end
    elseif pr_step.shear_modulus > 0.0 && has_prev_tau_n
        G_sc_n = pr_step.shear_modulus
        N_el = sq.N
        newton_make_el = (th_e, uf_e, pf_e, cv_e) -> begin
            eta_mat = newton_make_eta_law(th_e, uf_e, pf_e, cv_e)[1]
            pr_step.maxwell_corot_load ?
                maxwell_force_stress(txx, tyy, txy,
                                     _nodal_eta(eta_mat, sq), dt,
                                     G_sc_n;
                                     wxy=semquad_spin_component(sq, uf_e[1:N_el], uf_e[(N_el + 1):(2N_el)]),
                                     corotation=pr_step.maxwell_corotation) :
                maxwell_force_stress(txx, tyy, txy,
                                     _nodal_eta(eta_mat, sq), dt,
                                     G_sc_n)
        end
    end
    if (vep_rm_active || G_fun_n !== nothing || pr_step.shear_modulus > 0.0) &&
       pr_step.heating_dissipation && pr_step.Di > 0.0
        G_diss_cb = G_fun_n !== nothing ? G_fun_n : pr_step.shear_modulus
        N_d = sq.N
        newton_make_diss = (th_d, uf_d, pf_d, cv_d) -> begin
            pv_d = pf_d === nothing ? zeros(Float64, _ss_pN(ss)) : pf_d
            cv_d_eff = cv_d === nothing ? chi_frozen_n : cv_d
            eta_v_d = if vep_rm_active
                _vep_pure_viscous_fn(sq, pr_step, cur_g_n_base, th_d,
                                     uf_d[1:N_d], uf_d[(N_d + 1):(2N_d)],
                                     material_model, comp_fields, mm_nmat,
                                     grain_d, comp_eta_active, log_deta_C_vec,
                                     lvs_n;
                                     melt_model=melt_m_n, melt_phi=melt_phi_n)
            else
                newton_make_eta_law(th_d, uf_d, pf_d, cv_d_eff)[1]
            end
            _ss_make_vep_dissipation_fn(
                sq, ss, pr_step, cur_g_n_base, pv_d, cv_d_eff,
                txx, tyy, txy, dt, eta_v_d, G_diss_cb,
                vep_rm_active, material_model, comp_fields, mm_nmat, lvs_n)
        end
    end
    local newton_comp_buoy::Any = nothing
    mm_B_n = has_mm && _model_has_B(material_model)
    if mm_B_n || (comp_buoy_active && comp_fields !== nothing)
        cf_nb = comp_fields
        cbv_n = comp_B_vec
        mm_nb = material_model
        nm_nb = mm_nmat
        has_cb_n = comp_buoy_active && comp_fields !== nothing
        cb_lo_n, cb_hi_n = _comp_buoy_bounds(cfg, st, cf_nb, has_cb_n ? length(cbv_n) : 0)
        newton_comp_buoy = (x, y) -> begin
            s = 0.0
            if mm_B_n
                s += material_mix_B(mm_nb,
                                    _eval_mm_weights(sq, cf_nb, x, y,
                                                     lvs_n, nm_nb))
            end
            if has_cb_n
                @inbounds for m in eachindex(cbv_n)
                    cbv_n[m] == 0.0 && continue
                    cm = clamp(_semquad_eval_at(sq, cf_nb[m], x, y, lvs_n),
                               cb_lo_n[m], cb_hi_n[m])
                    s += cbv_n[m] * cm
                end
            end
            s
        end
    end
    heat_scale_n = isfinite(pr_step.H_half_life) ?
        exp(-log(2.0) * (t + dt) / pr_step.H_half_life) : 1.0
    local newton_make_buoy::Any = nothing
    local rcp_n::Any = nothing
    local ar_n::Any = nothing
    if has_mm_table
        cur_g_n = fs_geom_ref === nothing ? geom : fs_geom_ref[]
        mm_n = material_model::MaterialModel
        sq_n = sq
        cf_n = comp_fields
        nm_n = mm_nmat
        pr_n = pr_step
        newton_make_buoy = th_v -> _make_mm_thermo_buoy(
            mm_n, sq_n, cf_n, nm_n, pr_n, cur_g_n, th_v, lvs_n)
        rcp_n, ar_n = _make_mm_thermo_energy(
            mm_n, sq_n, cf_n, nm_n, pr_n, cur_g_n, lvs_n)
    end
    pr_newton = pr_step
    local K_fs_n::Any = nothing
    local ale_hooks_n::Any = nothing
    if fs_geom_ref !== nothing
        cur_g_fs_n = fs_geom_ref[]
        eff_wtn_n, K_fs_n = _build_fs_stokes_terms(
            ss, qt, cur_g_fs_n, pr_step.wall_tn, dt, t + dt;
            fs_top=fs_top, fs_bot=fs_bot, fs_theta=fs_theta,
            fs_gamma_top=fs_gamma_top, fs_gamma_bot=fs_gamma_bot,
            fs_load_top=fs_hooks.load_top, fs_load_bot=fs_hooks.load_bot)
        pr_newton = _copy_params(pr_step; wall_tn=eff_wtn_n)
        ale_hooks_n = _make_fs_ale_vel_cbs(
            cur_g_fs_n, sq, dt;
            top=fs_top, bot=fs_bot, kappa_surf=fs_kappa_surf,
            scheme=fs_scheme, surface_process=fs_hooks.surface_process,
            ale_smoothing=fs_ale_sm_eff,
            ale_stiff_wall=fs_ale_sw_eff,
            qt=qt, sq_prev=st.sq_prev_ale,
            ux_prev=st.ux_prev_ale, uz_prev=st.uz_prev_ale)
    end
    # Type-erase optional kwarg containers before `semquad_step_newton` so
    # Julia's SSA inliner does not union-split 2^15 `NamedTuple` combinations
    # inside `Core.kwcall` (runtime dispatch inside `semquad_step_newton` still
    # specializes fully on the concrete types passed at each call).
    local chi_arg::Any = cfg.weak ? chi_iter : nothing
    local chi_n_arg::Any = cfg.weak ? chi : nothing
    local chi_nm1_arg::Any = cfg.weak ? chi_prev : nothing
    local mm_arg::Any = has_mm ? material_model : nothing
    local cf_arg::Any = has_mm ? comp_fields : nothing
    local gd_arg::Any = grain_d
    local mg_thr_arg::Any = mg_threads
    local mg_om_arg::Any = mg_omega
    nrs = semquad_step_newton(ss, qt, pr_newton, theta_prev, theta_iter,
                              ux, uz, pv, Base.inferencebarrier(newton_eta_cb);
                              dt=dt, dt_prev=dt_prev,
                              firststep=(step == 0),
                              advection=advection, ev=ev,
                              ev_cmax=ev_cmax, ev_alpha=ev_alpha,
                              ev_timestep=step, tol=pic_tol,
                              maxit=newton_maxit,
                              krylov=newton_krylov,
                              restart=newton_restart,
                              ls_halvings=newton_ls,
                              geo_spd_safety=newton_geo_safety,
                              phases=phases,
                              latent_scheme=latent_scheme,
                              elastic_stress=ve_elastic,
                              make_elastic=newton_make_el,
                              make_dissipation=newton_make_diss,
                              comp_buoy=newton_comp_buoy,
                              make_buoy=newton_make_buoy,
                              rho_cp_fun=rcp_n,
                              alpha_rho_fun=ar_n,
                              chi=chi_arg,
                              chi_n=chi_n_arg,
                              chi_nm1=chi_nm1_arg,
                              weak_ev=weak_ev,
                              weak_ev_cmax=weak_ev_cmax,
                              material_model=mm_arg,
                              comp_fields=cf_arg,
                              grain_d=gd_arg,
                              mass_form=mass_form,
                              K_extra=K_fs_n,
                              ale_hooks=ale_hooks_n,
                              heating_scale=heat_scale_n,
                              linear=linear,
                              mg_threads=mg_thr_arg,
                              assemble_threads=assemble_threads,
                              mg_vel_solver=mg_vel_solver,
                              mg_smoother=mg_smoother,
                              mg_smoothing=mg_smoothing,
                              mg_omega=mg_om_arg,
                              mg_pressure_eta_tol=mg_pressure_eta_tol,
                              mg_tol=mg_tol,
                              verbose=verbose)
    return nrs, lvs_n
end

function _newton_scale_eta_factory(mk, scale_fn::Function;
                                   emin_s::Float64=-Inf, emax_s::Float64=Inf)
    eta0 = mk[1]; dT0 = mk[2]; de0 = mk[3]
    has_clip = isfinite(emin_s) || isfinite(emax_s)
    eta_s = has_clip ?
            ((x, y) -> clamp(eta0(x, y) * scale_fn(x, y), emin_s, emax_s)) :
            ((x, y) -> eta0(x, y) * scale_fn(x, y))
    dT_s = if dT0 === nothing
        nothing
    elseif has_clip
        (x, y) -> begin
            sv = scale_fn(x, y)
            er = eta0(x, y) * sv
            (er <= emin_s || er >= emax_s) ? 0.0 : dT0(x, y) * sv
        end
    else
        (x, y) -> dT0(x, y) * scale_fn(x, y)
    end
    de_s = if de0 === nothing
        nothing
    elseif has_clip
        (x, y, ed) -> begin
            sv = scale_fn(x, y)
            er = eta0(x, y) * sv
            (er <= emin_s || er >= emax_s) ? 0.0 : de0(x, y, ed) * sv
        end
    else
        (x, y, ed) -> de0(x, y, ed) * scale_fn(x, y)
    end
    if length(mk) <= 3
        return eta_s, dT_s, de_s
    end
    dp0 = mk[4]
    dp_s = if dp0 === nothing
        nothing
    elseif has_clip
        (x, y, ed, pq) -> begin
            sv = scale_fn(x, y)
            er = eta0(x, y) * sv
            (er <= emin_s || er >= emax_s) ? 0.0 : dp0(x, y, ed, pq) * sv
        end
    else
        (x, y, ed, pq) -> dp0(x, y, ed, pq) * scale_fn(x, y)
    end
    if length(mk) == 4
        return eta_s, dT_s, de_s, dp_s
    end
    dc0 = mk[5]
    dc_s = if dc0 === nothing
        nothing
    elseif has_clip
        (x, y, ed) -> begin
            sv = scale_fn(x, y)
            er = eta0(x, y) * sv
            (er <= emin_s || er >= emax_s) ? 0.0 : dc0(x, y, ed) * sv
        end
    else
        (x, y, ed) -> dc0(x, y, ed) * scale_fn(x, y)
    end
    return eta_s, dT_s, de_s, dp_s, dc_s
end

@noinline function _driver_make_newton_eta_law(
        cfg::_SimConfig, st::_SimLoopState, cur_geom::G,
        th::Vector{Float64}, ufull::Vector{Float64},
        pfull::Union{Nothing,Vector{Float64}}=nothing,
        chi_v::Union{Nothing,Vector{Float64}}=nothing) where {G<:AbstractGeometry}
    pr_step = st.pr_step
    pr = pr_step
    ss = st.ss
    sq = st.sq
    lvs = Set(sq.leaves)
    Nn = sq.N
    uxv = ufull[1:Nn]
    uzv = ufull[(Nn + 1):(2Nn)]
    if cur_geom isa CartesianBox
        T_at = (x, y) -> semquad_base_T(pr, y) + _semquad_eval_at(sq, th, x, y, lvs)
        h_at = (x, y) -> y
    else
        T_at = (x, y) -> semquad_base_T(pr, cur_geom, x, y) +
                         _semquad_eval_at(sq, th, x, y, lvs)
        h_at = (x, y) -> height(cur_geom, x, y)
    end
    ed_at(x, y) = semquad_strain_rate_at(sq, uxv, uzv, x, y, lvs)
    mk = if cfg.has_mm
        mm_loc = cfg.material_model
        cf_mm = st.comp_fields
        nm_mm = cfg.mm_nmat
        gd_mm_n = st.grain_d
        inv_d0_mm_n = 1.0 / pr.grain_d0
        dmin_mm_n = pr.grain_min; dmax_mm_n = pr.grain_max
        dr_mm_at = gd_mm_n === nothing ? ((x, y) -> 1.0) :
                   ((x, y) -> clamp(_semquad_eval_at(sq, gd_mm_n, x, y, lvs), dmin_mm_n, dmax_mm_n) * inv_d0_mm_n)
        p_at = (x, y) -> pfull === nothing ? 0.0 :
                         _ss_eval_p(ss, pfull, x, y, lvs) * pr.eta_ref
        chi_use = chi_v === nothing ? st.chi : chi_v
        c_at = chi_use === nothing ? ((x, y) -> 0.0) :
               ((x, y) -> _semquad_eval_at(sq, chi_use, x, y, lvs))
        eta_f = (x, y) -> begin
            w = _eval_mm_weights(sq, cf_mm, x, y, lvs, nm_mm)
            material_mix_eta(mm_loc, w, T_at(x, y), h_at(x, y),
                             ed_at(x, y), p_at(x, y), c_at(x, y);
                             d_ratio=dr_mm_at(x, y))
        end
        dT_f = (x, y) -> begin
            w = _eval_mm_weights(sq, cf_mm, x, y, lvs, nm_mm)
            _material_mix_eta_and_derivs(mm_loc, w, T_at(x, y), h_at(x, y),
                                         ed_at(x, y), p_at(x, y), c_at(x, y);
                                         d_ratio=dr_mm_at(x, y))[2]
        end
        de_f = (x, y, ed) -> begin
            w = _eval_mm_weights(sq, cf_mm, x, y, lvs, nm_mm)
            _material_mix_eta_and_derivs(mm_loc, w, T_at(x, y), h_at(x, y),
                                         ed, p_at(x, y), c_at(x, y);
                                         d_ratio=dr_mm_at(x, y))[3]
        end
        if _model_has_yield(mm_loc)
            dp_f = (x, y, ed, pq) -> begin
                w = _eval_mm_weights(sq, cf_mm, x, y, lvs, nm_mm)
                _material_mix_eta_and_derivs(mm_loc, w, T_at(x, y), h_at(x, y),
                                             ed, pq * pr.eta_ref, c_at(x, y);
                                             d_ratio=dr_mm_at(x, y))[4] * pr.eta_ref
            end
            dchi_f = _model_has_weak(mm_loc) ?
                ((x, y, ed) -> begin
                    w = _eval_mm_weights(sq, cf_mm, x, y, lvs, nm_mm)
                    _material_mix_eta_and_derivs(mm_loc, w, T_at(x, y), h_at(x, y),
                                                 ed, p_at(x, y), c_at(x, y);
                                                 d_ratio=dr_mm_at(x, y))[5]
                end) : nothing
            (eta_f, dT_f, de_f, dp_f, dchi_f)
        else
            (eta_f, dT_f, de_f)
        end
    elseif pr.eta_law === :composite
        has_gd = st.grain_d !== nothing && pr.grain_m > 0.0
        dr_at = if has_gd
            gd_n = st.grain_d
            inv_d0_n = 1.0 / pr.grain_d0
            dmin_n = pr.grain_min; dmax_n = pr.grain_max
            (x, y) -> clamp(_semquad_eval_at(sq, gd_n, x, y, lvs), dmin_n, dmax_n) * inv_d0_n
        else
            (x, y) -> 1.0
        end
        if yield_active(pr)
            p_at = (x, y) -> pfull === nothing ? 0.0 :
                             _ss_eval_p(ss, pfull, x, y, lvs) * pr.eta_ref
            chi_use = chi_v === nothing ? st.chi : chi_v
            c_at = chi_use === nothing ? ((x, y) -> 0.0) :
                   ((x, y) -> _semquad_eval_at(sq, chi_use, x, y, lvs))
            eta_f = (x, y) -> semquad_visco_plastic_eta(T_at(x, y), h_at(x, y),
                                                        ed_at(x, y), p_at(x, y),
                                                        c_at(x, y), pr;
                                                        d_ratio=dr_at(x, y))
            dT_f = (x, y) -> semquad_dp_deta_T(T_at(x, y), h_at(x, y), ed_at(x, y),
                                               p_at(x, y), c_at(x, y), pr;
                                               d_ratio=dr_at(x, y))
            de_f = (x, y, ed) -> semquad_deta_dp_eps(T_at(x, y), h_at(x, y), ed,
                                                     p_at(x, y), c_at(x, y), pr;
                                                     d_ratio=dr_at(x, y))
            dp_f = (x, y, ed, pq) -> semquad_deta_dp(T_at(x, y), h_at(x, y), ed,
                                                     pq * pr.eta_ref,
                                                     c_at(x, y), pr;
                                                     d_ratio=dr_at(x, y)) * pr.eta_ref
            dchi_f = (x, y, ed) -> semquad_deta_chi(T_at(x, y), h_at(x, y), ed,
                                                    p_at(x, y), c_at(x, y), pr;
                                                    d_ratio=dr_at(x, y))
            (eta_f, dT_f, de_f, dp_f, dchi_f)
        elseif has_gd
            eta_f = (x, y) -> eta_composite_at(T_at(x, y), ed_at(x, y), h_at(x, y), pr; d_ratio=dr_at(x, y))[1]
            dT_f = (x, y) -> deta_composite_at(T_at(x, y), ed_at(x, y), h_at(x, y), pr; d_ratio=dr_at(x, y))[1]
            de_f = (x, y, ed) -> deta_composite_at(T_at(x, y), ed, h_at(x, y), pr; d_ratio=dr_at(x, y))[2]
            (eta_f, dT_f, de_f)
        else
            eta_f = (x, y) -> eta_composite_at(T_at(x, y), ed_at(x, y), h_at(x, y), pr)[1]
            dT_f = (x, y) -> deta_composite_at(T_at(x, y), ed_at(x, y), h_at(x, y), pr)[1]
            de_f = (x, y, ed) -> deta_composite_at(T_at(x, y), ed, h_at(x, y), pr)[2]
            (eta_f, dT_f, de_f)
        end
    elseif pr.eta_law === :tosi
        eta_f = (x, y) -> semquad_eta_tosi(T_at(x, y), ed_at(x, y), h_at(x, y),
                                           pr.tosi)[1]
        dT_f = (x, y) -> semquad_deta_tosi(T_at(x, y), ed_at(x, y), h_at(x, y),
                                           pr.tosi)[2]
        de_f = (x, y, ed) -> semquad_deta_tosi(T_at(x, y), ed, h_at(x, y), pr.tosi)[1]
        (eta_f, dT_f, de_f)
    elseif yield_active(pr)
        p_at = (x, y) -> pfull === nothing ? 0.0 :
                         _ss_eval_p(ss, pfull, x, y, lvs) * pr.eta_ref
        chi_use = chi_v === nothing ? st.chi : chi_v
        c_at = chi_use === nothing ? ((x, y) -> 0.0) :
                ((x, y) -> _semquad_eval_at(sq, chi_use, x, y, lvs))
        eta_f = (x, y) -> semquad_visco_plastic_eta(T_at(x, y), h_at(x, y),
                                                    ed_at(x, y), p_at(x, y),
                                                    c_at(x, y), pr)
        dT_f = (x, y) -> semquad_dp_deta_T(T_at(x, y), h_at(x, y), ed_at(x, y),
                                           p_at(x, y), c_at(x, y), pr)
        de_f = (x, y, ed) -> semquad_deta_dp_eps(T_at(x, y), h_at(x, y), ed,
                                                 p_at(x, y), c_at(x, y), pr)
        dp_f = (x, y, ed, pq) -> semquad_deta_dp(T_at(x, y), h_at(x, y), ed,
                                                 pq * pr.eta_ref,
                                                 c_at(x, y), pr) * pr.eta_ref
        dchi_f = (x, y, ed) -> semquad_deta_chi(T_at(x, y), h_at(x, y), ed,
                                                p_at(x, y), c_at(x, y), pr)
        (eta_f, dT_f, de_f, dp_f, dchi_f)
    else
        eta_f = (x, y) -> eta_at(T_at(x, y), h_at(x, y), pr)[1]
        dT_f = (x, y) -> deta_dT_at(T_at(x, y), h_at(x, y), pr)
        (eta_f, dT_f, nothing)
    end
    has_mul = pr_step.eta_multiplier !== nothing
    has_ceta = st.comp_eta_active && st.comp_fields !== nothing
    has_melt_eta = cfg.melt_active && (cfg.melt_model::KatzMeltingModel).alpha_melt > 0.0 &&
                   st.comp_fields !== nothing
    has_ref = pr_step.eta_ref != 1.0
    if has_mul || has_ceta || has_melt_eta || has_ref
        mulf = pr_step.eta_multiplier
        cf_eta = st.comp_fields
        ldc = st.log_deta_C_vec
        inv_ref = 1.0 / pr_step.eta_ref
        mm_mlt_n = has_melt_eta ? cfg.melt_model::KatzMeltingModel : nothing
        phi_mlt_n = has_melt_eta ? st.comp_fields[st.melt_idx_phi] : nothing
        scale_fn = (x, y) -> begin
            s = inv_ref
            mulf === nothing || (s *= mulf(x, y))
            if has_ceta
                exponent = 0.0
                @inbounds for m in eachindex(ldc)
                    ldc[m] == 0.0 && continue
                    exponent += ldc[m] * clamp(_semquad_eval_at(sq, cf_eta[m], x, y, lvs), 0.0, 1.0)
                end
                s *= exp(exponent)
            end
            if mm_mlt_n !== nothing
                s *= eta_melt_factor(mm_mlt_n, _semquad_eval_at(sq, phi_mlt_n, x, y, lvs))
            end
            s
        end
        do_clip = (has_ceta || has_melt_eta) &&
                  (isfinite(pr_step.eta_min) || isfinite(pr_step.eta_max))
        emin_s = do_clip && isfinite(pr_step.eta_min) ? pr_step.eta_min * inv_ref : -Inf
        emax_s = do_clip && isfinite(pr_step.eta_max) ? pr_step.eta_max * inv_ref : Inf
        mk = _newton_scale_eta_factory(mk, scale_fn; emin_s=emin_s, emax_s=emax_s)
    end
    return mk
end

@noinline function _driver_make_newton_eta(
        cfg::_SimConfig, st::_SimLoopState, cur_geom::G,
        th::Vector{Float64}, ufull::Vector{Float64},
        pfull::Union{Nothing,Vector{Float64}}=nothing,
        chi_v::Union{Nothing,Vector{Float64}}=nothing) where {G<:AbstractGeometry}
    mk = _driver_make_newton_eta_law(cfg, st, cur_geom, th, ufull, pfull, chi_v)
    if cfg.has_G_fun
        G_f = _step_G_fun(cfg, st, Set(st.sq.leaves))
        G_f !== nothing && return _ve_soften_eta_factory(mk, G_f, st.dt)
    end
    return _ve_soften_eta_factory(mk, st.pr_step.shear_modulus, st.dt)
end
