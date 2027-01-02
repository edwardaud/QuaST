# Time-stepping orchestrator (`_run_semquad_simulation`) for the adaptive
# quadtree driver.  Configuration/state types, input validation, mesh/field
# initialization, Stokes flow solves, Newton bridging, ALE commits, and
# post-step / AMR / finalization stages live in `driver/run_*.jl`.

@noinline function _driver_solve_energy_step(
        cfg::_SimConfig, st::_SimLoopState, theta_old::Vector{Float64},
        cur_g::AbstractGeometry, heat_scale::Float64,
        ux_mesh_step::Any, uz_mesh_step::Any,
        sq_next_en::Any, sq_prev_en::Any)::Vector{Float64}
    local rcp_e::Any = nothing
    local ar_e::Any = nothing
    if cfg.has_mm_table
        rcp_e, ar_e = _make_mm_thermo_energy(
            cfg.material_model::MaterialModel, st.sq, st.comp_fields,
            cfg.mm_nmat, st.pr_step, cur_g, Set(st.sq.leaves))
    end
    ux_en, uz_en = _driver_tp_energy_vel(cfg, st)
    local ev_arg::Any = st.ev_field
    local eta_arg::Any = st.eta_for_energy
    local diss_arg::Any = st.diss_for_energy
    local lat_arg::Any = st.lat_theta_used
    local uxp_arg::Any = sq_prev_en === nothing ? nothing : st.ux_prev_ale
    local uzp_arg::Any = sq_prev_en === nothing ? nothing : st.uz_prev_ale
    return solve_semquad_energy(st.sq, st.qt, st.pr_step,
                                theta_old, st.theta_prev,
                                ux_en, uz_en, st.dt, st.dt_prev,
                                st.step == 0;
                                advection=cfg.advection,
                                ev=cfg.ev, ev_cmax=cfg.ev_cmax,
                                ev_alpha=cfg.ev_alpha,
                                ev_timestep=st.step,
                                ev_out=ev_arg,
                                eta_fun=eta_arg,
                                dissipation_fun=diss_arg,
                                phases=cfg.phases,
                                latent_theta=lat_arg,
                                heating_scale=heat_scale,
                                ux_mesh=ux_mesh_step,
                                uz_mesh=uz_mesh_step,
                                rho_cp_fun=rcp_e,
                                alpha_rho_fun=ar_e,
                                mass_form=cfg.mass_form,
                                assemble_threads=cfg.assemble_threads,
                                sq_next=sq_next_en,
                                sq_prev=sq_prev_en,
                                ux_prev=uxp_arg,
                                uz_prev=uzp_arg)
end

@noinline function _driver_solve_weak_step(
        cfg::_SimConfig, st::_SimLoopState, theta_new::Vector{Float64},
        ux_mesh_step::Any, uz_mesh_step::Any)::Vector{Float64}
    local mm_arg::Any = cfg.has_mm ? cfg.material_model : nothing
    local cf_arg::Any = cfg.has_mm ? st.comp_fields : nothing
    local gd_arg::Any = st.grain_d
    local chi_src_arg::Any = st.chi_iter
    return _ss_solve_weakening(
        st.sq, st.ss, st.qt, st.pr_step, st.chi, st.chi_prev, theta_new,
        st.ux, st.uz, st.pv, st.dt, st.dt_prev, st.step == 0;
        advection=cfg.advection, chi_src=chi_src_arg,
        ux_mesh=ux_mesh_step, uz_mesh=uz_mesh_step,
        weak_ev=cfg.w5_hooks.weak_ev,
        weak_ev_cmax=cfg.w5_hooks.weak_ev_cmax,
        material_model=mm_arg,
        comp_fields=cf_arg,
        grain_d=gd_arg)
end

@noinline function _driver_anderson_update!(
        cfg::_SimConfig, st::_SimLoopState, aa_st::AndersonState,
        theta_iter::Vector{Float64}, theta_new::Vector{Float64},
        ux_in_aa::Any, uz_in_aa::Any, pv_in_aa::Any,
        chi_target::Any, phi_target::Any,
        aa_need_u::Bool, aa_tp::Bool, it::Int,
        aa_su::Float64, aa_sp::Float64, aa_schi::Float64, aa_sphi::Float64)
    if aa_need_u && it == 1 &&
       all(iszero, ux_in_aa::Vector{Float64}) &&
       all(iszero, uz_in_aa::Vector{Float64})
        theta_next = (1.0 - st.pic_relax) * theta_iter + st.pic_relax * theta_new
        if cfg.weak
            st.chi_iter = (1.0 - st.pic_relax) .* (st.chi_iter::Vector{Float64}) .+
                          st.pic_relax .* (chi_target::Vector{Float64})
        end
        if aa_tp
            st.porosity_iter = (1.0 - st.pic_relax) .* (st.porosity_iter::Vector{Float64}) .+
                               st.pic_relax .* (phi_target::Vector{Float64})
        end
        return theta_next, aa_su, aa_sp, aa_schi, aa_sphi
    end
    aa_st.beta = st.pic_relax
    s_th = max(norm(theta_new), 1.0)
    if aa_need_u && !isfinite(aa_su)
        aa_su = s_th / max(hypot(norm(st.ux), norm(st.uz)), 1.0)
        aa_sp = s_th / max(norm(st.pv), 1.0)
    end
    if cfg.weak && !isfinite(aa_schi)
        aa_schi = s_th / max(norm(chi_target::Vector{Float64}), 1.0)
    end
    if aa_tp && !isfinite(aa_sphi)
        aa_sphi = s_th / max(norm(phi_target::Vector{Float64}), 1.0e-3)
    end
    N_aa = length(theta_iter)
    Np_aa = length(st.pv)
    len_aa = N_aa + (aa_need_u ? (2 * N_aa + Np_aa) : 0) +
             (cfg.weak ? N_aa : 0) + (aa_tp ? N_aa : 0)
    xk_aa = Vector{Float64}(undef, len_aa)
    gk_aa = Vector{Float64}(undef, len_aa)
    off = 0
    @inbounds for i in 1:N_aa
        xk_aa[i] = theta_iter[i]
        gk_aa[i] = theta_new[i]
    end
    off += N_aa
    if aa_need_u
        ux_i = ux_in_aa::Vector{Float64}
        uz_i = uz_in_aa::Vector{Float64}
        pv_i = pv_in_aa::Vector{Float64}
        @inbounds for i in 1:N_aa
            xk_aa[off + i] = aa_su * ux_i[i]
            gk_aa[off + i] = aa_su * st.ux[i]
            xk_aa[off + N_aa + i] = aa_su * uz_i[i]
            gk_aa[off + N_aa + i] = aa_su * st.uz[i]
        end
        off += 2 * N_aa
        @inbounds for i in 1:Np_aa
            xk_aa[off + i] = aa_sp * pv_i[i]
            gk_aa[off + i] = aa_sp * st.pv[i]
        end
        off += Np_aa
    end
    if cfg.weak
        ci_aa = st.chi_iter::Vector{Float64}
        ct_aa = chi_target::Vector{Float64}
        @inbounds for i in 1:N_aa
            xk_aa[off + i] = aa_schi * ci_aa[i]
            gk_aa[off + i] = aa_schi * ct_aa[i]
        end
        off += N_aa
    end
    if aa_tp
        pi_aa = st.porosity_iter::Vector{Float64}
        pt_aa = phi_target::Vector{Float64}
        @inbounds for i in 1:N_aa
            xk_aa[off + i] = aa_sphi * pi_aa[i]
            gk_aa[off + i] = aa_sphi * pt_aa[i]
        end
        off += N_aa
    end
    xn_aa = anderson_update!(aa_st, xk_aa, gk_aa)
    off = 0
    theta_next = xn_aa[1:N_aa]
    off += N_aa
    if aa_need_u
        inv_su = 1.0 / aa_su
        inv_sp = 1.0 / aa_sp
        @inbounds for i in 1:N_aa
            st.ux[i] = xn_aa[off + i] * inv_su
            st.uz[i] = xn_aa[off + N_aa + i] * inv_su
        end
        off += 2 * N_aa
        @inbounds for i in 1:Np_aa
            st.pv[i] = xn_aa[off + i] * inv_sp
        end
        off += Np_aa
    end
    if cfg.weak
        inv_sc = 1.0 / aa_schi
        st.chi_iter = [xn_aa[off + i] * inv_sc for i in 1:N_aa]
        off += N_aa
    end
    if aa_tp
        inv_sphi = 1.0 / aa_sphi
        phi_next_aa = [xn_aa[off + i] * inv_sphi for i in 1:N_aa]
        tp_cl = (cfg.tp_model::TwoPhaseModel).porosity_clamp
        plo = tp_cl === nothing ? 0.0 : Float64(tp_cl[1])
        phi_hi = tp_cl === nothing ? 1.0 : Float64(tp_cl[2])
        _enforce_hanging_c0_bounded!(
            phi_next_aa, st.sq, semquad_constraints(st.sq, st.qt),
            plo, phi_hi)
        st.porosity_iter = phi_next_aa
        off += N_aa
    end
    return theta_next, aa_su, aa_sp, aa_schi, aa_sphi
end

@noinline function _run_semquad_simulation(qt::Quadtree, pr::Params,
                                 theta0::Vector{Float64}, geom::G;
                                 p::Int=2, pressure::Symbol=:continuous,
                                 tstop::Float64=1.0e-3,
                                 dt0::Float64=1.0e-4, amr_every::Int=0,
                                 refine_frac::Float64=0.2,
                                 amr_passes::Int=1,
                                 coarsen_frac::Float64=0.0,
                                 max_leaves::Int=typemax(Int),
                                 max_level::Int=typemax(Int),
                                 wall_min_level::Int=0, wall_strip::Float64=0.1,
                                 symmetry::Symbol=:none,
                                 amr_hysteresis::Int=1,
                                 amr_coarsen_gate::Bool=true,
                                 amr_cap_aware::Bool=false,
                                 amr_indicator::Symbol=:theta,
                                 amr_weights::Union{Nothing,NamedTuple}=nothing,
                                 transfer_mode::Symbol=:nodal,
                                 initial_refine::Int=0,
                                 theta_ic::Union{Nothing,Function}=nothing,
                                 annulus_ic::Symbol=:none,
                                 maxsteps::Int=10000,
                                 advection::Symbol=:galerkin,
                                 ev::Float64=0.0, ev_cmax::Float64=0.052,
                                 ev_alpha::Int=2,
                                 callback::Union{Nothing,Function}=nothing,
                                 hotspot_weight::Float64=0.0, hotspot_frac::Float64=0.5,
                                 hotspot_min_level::Int=0, hotspot_mode::Symbol=:theta,
                                 hotspot_zmin::Float64=0.0, zero_side_eta::Bool=false,
                                 side_strip::Float64=0.05,
                                 top_wall_level::Int=0, top_wall_frac::Float64=0.5,
                                 cfl::Float64=0.0, dtmax::Float64=Inf,
                                 dt_growth::Float64=1.05,
                                 dtmin::Float64=1.0e-14,
                                 maxpic::Int=1, pic_tol::Float64=1.0e-6,
                                 pic_relax::Float64=1.0,
                                 pic_adapt::Bool=false,
                                 pic_relax_min::Float64=0.05,
                                 pic_eta_relax::Float64=1.0,
                                 pic_u_relax::Float64=1.0,
                                 pic_div_window::Int=0,
                                 pic_div_factor::Float64=10.0,
                                 pic_mode::Symbol=:picard,
                                 anderson_m::Int=5,
                                 pic_reject::Bool=false,
                                 pic_reject_clamp::Float64=0.25,
                                 pic_reject_res::Float64=10.0,
                                 pic_reject_max::Int=4,
                                 pic_diag::Bool=false,
                                 newton_maxit::Int=15,
                                 newton_krylov::Int=80,
                                 newton_restart::Int=30,
                                 newton_ls::Int=8,
                                 newton_geo_safety::Float64=0.0,
                                 linear::Symbol=:auto, schur_maxiter::Int=200,
                                 schur_precond::Symbol=:mass,
                                 mg_operator::Symbol=:matrixfree,
                                 mg_vel_solver::Symbol=:vcycle,
                                 mg_smoother::Symbol=:auto,
                                 mg_smoothing::Symbol=:auto,
                                 mg_omega::Union{Nothing,Float64}=nothing,
                                 mg_pressure_eta_tol::Float64=SEMQUAD_PRESSURE_DEFAULT_ETA_TOL,
                                 mg_threads::Union{Nothing,Int}=nothing,
                                 mg_tol::Float64=1.0e-10,
                                 stokes_scaling::Symbol=:none,
                                 profile_steps::Bool=false,
                                 mass_form::Symbol=:anelastic,
                                 phases::Vector{PhaseTransition}=PhaseTransition[],
                                 latent_scheme::Symbol=:implicit,
                                 weak_chi0::Float64=0.0,
                                 nu_cbf::Bool=false,
                                 extdiag::Bool=false,
                                 nu_undefined::Symbol=:refuse,
                                 corotation_guard::Bool=true,
                                 regime_report::Bool=true,
                                 eta_ref_scale::Union{Nothing,NamedTuple}=nothing,
                                 stokes_tol::Float64=Inf,
                                 cfl_tol::Float64=Inf,
                                 tavg_start::Float64=Inf,
                                 steady_tol::Float64=Inf,
                                 steady_window::Int=5,
                                 steady_vrms::Bool=false,
                                 tmin::Float64=0.0,
                                 restart_from::String="",
                                 restart_physics::Symbol=:refuse,
                                 checkpoint_path::String="",
                                 checkpoint_every::Int=0,
                                 checkpoint_meta::AbstractDict=Dict{String,Any}(),
                                 tracers::Union{Nothing,TracerSwarm}=nothing,
                                 tracer_scheme::Symbol=:rk2,
                                 tracer_projection::Symbol=:lumped,
                                 tracer_clamp::Union{Nothing,Tuple{Float64,Float64}}=nothing,
                                 tracer_min_per_leaf::Int=0,
                                 tracer_max_per_leaf::Int=0,
                                 tracer_substeps::Int=1,
                                 comp_B_fields::Union{Nothing,Vector{Float64}}=nothing,
                                 deta_C_fields::Union{Nothing,Vector{Float64}}=nothing,
                                 material_model::Union{Nothing,MaterialModel}=nothing,
                                 tracer_history_weak::Bool=false,
                                 tracer_history_stress::Bool=false,
                                 fs_theta::Float64=1.0,
                                 fs_gamma_top::Float64=0.0,
                                 fs_gamma_bot::Float64=0.0,
                                 fs_kappa_surf::Float64=0.0,
                                 fs_top::Bool=true,
                                 fs_bot::Bool=false,
                                 fs_scheme::Symbol=:kinematic,
                                 fs_hooks::_FSRunHooks=_NO_FS_HOOKS,
                                 fs_ale_smoothing::Union{Nothing,Symbol}=nothing,
                                 fs_ale_stiff_wall::Union{Nothing,Float64}=nothing,
                                 dg_fields::Union{Nothing,DGField,Vector{DGField}}=nothing,
                                 dg_cfl::Float64=0.5,
                                 dg_limit::Bool=true,
                                 comp_ev_fields::Union{Nothing,Vector{Vector{Float64}}}=nothing,
                                 comp_ev_c::Float64=0.5,
                                 comp_ev_cmax::Float64=0.052,
                                 comp_kappa::Float64=0.0,
                                 comp_ev_clamp::Union{Nothing,Tuple{Float64,Float64}}=(0.0, 1.0),
                                 grain_d0_field::Union{Nothing,Vector{Float64}}=nothing,
                                 grain_adv_scheme::Symbol=:cn,
                                 grain_ev::Float64=0.5,
                                 grain_kappa::Float64=0.0,
                                 w5_hooks::_W5RunHooks=_NO_W5_HOOKS,
                                 verbose::Bool=false) where {G<:AbstractGeometry}
    has_mm = material_model !== nothing
    has_mm_table = has_mm && _model_has_table(material_model)
    mm_nmat = has_mm ? length(material_model.materials) : 0
    fs_active = geom isa FreeSurfaceBox || geom isa FreeSurfaceAnnulus
    cc_model = w5_hooks.core_cooling
    cc_active = cc_model !== nothing
    melt_model = w5_hooks.melting_model
    melt_scales = w5_hooks.melting_scales
    melt_X_H2O = w5_hooks.melting_X_H2O
    melt_active = melt_model !== nothing
    tp_model = w5_hooks.two_phase
    tp_active = tp_model !== nothing
    fs_ale_sm_eff = fs_ale_smoothing !== nothing ? fs_ale_smoothing :
                    (fs_active && geom.harmonic !== nothing ? geom.harmonic.mode : :linear)
    fs_ale_sw_eff = fs_ale_stiff_wall !== nothing ? fs_ale_stiff_wall :
                    (fs_active && geom.harmonic !== nothing ? geom.harmonic.stiff_wall : 0.0)
    yielding = yield_active(pr) || (has_mm && _model_has_yield(material_model))
    weak = (weak_active(pr) || (has_mm && _model_has_weak(material_model))) && !tracer_history_weak
    has_G_fun = pr.G_fun !== nothing || (has_mm && _model_has_G(material_model))
    stress = pr.shear_modulus > 0.0 || has_G_fun
    vep_rm_active = (pr.maxwell_vep === :return_mapping) && stress && yielding
    grain_on = grain_active(pr) || grain_d0_field !== nothing ||
               (has_mm && _model_has_grain(material_model))
    zero_walls_theta = (!cc_active && pr.refstate === nothing &&
                        pr.bot_thermal === :fixed &&
                        pr.top_thermal === :fixed && pr.Twall_bot == 1.0 &&
                        pr.Twall_top == 0.0)

    cfg = _SimConfig(
        pr, pressure, tstop, dt0, amr_every, refine_frac, amr_passes,
        coarsen_frac, max_leaves, max_level, wall_min_level, wall_strip,
        symmetry, amr_hysteresis, amr_coarsen_gate, amr_cap_aware,
        amr_indicator, amr_weights, transfer_mode, initial_refine, annulus_ic,
        maxsteps, advection, ev, ev_cmax, ev_alpha, callback,
        hotspot_weight, hotspot_frac, hotspot_min_level, hotspot_mode,
        hotspot_zmin, zero_side_eta, side_strip, top_wall_level, top_wall_frac,
        cfl, dtmax, dt_growth, dtmin, maxpic, pic_tol, pic_relax, pic_adapt,
        pic_relax_min, pic_eta_relax, pic_u_relax, pic_div_window,
        pic_div_factor, pic_mode, anderson_m, pic_reject, pic_reject_clamp, pic_reject_res,
        pic_reject_max, pic_diag, newton_maxit, newton_krylov, newton_restart,
        newton_ls, newton_geo_safety, linear, schur_maxiter, schur_precond,
        mg_operator, mg_vel_solver, mg_smoother, mg_smoothing, mg_omega,
        mg_pressure_eta_tol, (mg_threads === nothing ? 1 : mg_threads),
        (mg_threads !== nothing), mg_tol, stokes_scaling, profile_steps,
        mass_form, phases, latent_scheme, weak_chi0,
        nu_cbf, extdiag,
        nu_undefined, corotation_guard, regime_report, eta_ref_scale,
        stokes_tol, cfl_tol, tavg_start, steady_tol, steady_window,
        steady_vrms, tmin, restart_from, restart_physics, checkpoint_path,
        checkpoint_every, checkpoint_meta, tracer_scheme, tracer_projection,
        tracer_clamp, tracer_min_per_leaf, tracer_max_per_leaf,
        tracer_substeps, comp_B_fields, deta_C_fields, material_model,
        tracer_history_weak, tracer_history_stress, fs_active, fs_theta,
        fs_gamma_top, fs_gamma_bot, fs_kappa_surf, fs_top, fs_bot, fs_scheme,
        fs_hooks, fs_ale_sm_eff, fs_ale_sw_eff, dg_cfl, dg_limit, comp_ev_c,
        comp_ev_cmax, comp_kappa, comp_ev_clamp, grain_adv_scheme, grain_ev,
        grain_kappa, w5_hooks, has_mm, has_mm_table, mm_nmat, cc_model,
        cc_active, melt_model, melt_scales, melt_X_H2O, melt_active,
        tp_model, tp_active,
        w5_hooks.assemble_threads, w5_hooks.tracer_threads,
        w5_hooks.dg_threads, yielding, weak, has_G_fun, stress, vep_rm_active,
        grain_on, pr.eta_law === :tosi, pr.eta_law === :composite,
        _has_time_dep_closures(pr), zero_walls_theta, pic_reject && maxpic > 1,
        verbose, current_context())

    local ti_arg::Any = theta_ic
    local tr_arg::Any = tracers
    local dg_arg::Any = dg_fields
    local ce_arg::Any = comp_ev_fields
    local gd_arg::Any = grain_d0_field
    return _run_semquad_loop(cfg, qt, p, theta0, geom,
                             ti_arg, tr_arg, dg_arg, ce_arg, gd_arg)
end

@noinline function _run_semquad_loop(cfg::_SimConfig, qt::Quadtree, p::Int,
                                     theta0::Vector{Float64}, geom::G,
                                     theta_ic::Any, tracers::Any,
                                     dg_fields::Any, comp_ev_fields::Any,
                                     grain_d0_field::Any) where {G<:AbstractGeometry}
    pr = cfg.pr
    _validate_run_inputs(cfg, qt, geom)

    run_config = _run_config_from_cfg(cfg, geom)

    st = _init_simulation_state(cfg, qt, p, theta0, geom, run_config,
                                theta_ic, tracers, dg_fields, comp_ev_fields,
                                grain_d0_field)
    run_ctx = cfg.run_ctx

    while st.step < cfg.maxsteps && st.t < cfg.tstop
        cur_g = st.cur_geom::G
        _require_step_theta!(st.theta, st.step, st.t)
        tp_step = cfg.profile_steps ? time_ns() : 0
        tprof = cfg.profile_steps ? zeros(Float64, 6) : nothing
        theta_old = copy(st.theta)
        theta_iter = copy(st.theta)
        st.chi_iter = (cfg.weak || cfg.tracer_history_weak) ? copy(st.chi) : nothing
        st.porosity_iter = cfg.tp_active ? copy(st.porosity) : nothing
        pic_changes = Float64[]
        n_reject = 0
        prev_clamp = NaN
        prev_res = NaN
        step_clamp = NaN
        step_res = NaN
        newton_iters = 0
        newton_fallback = false
        newton_res = NaN
        newton_done = false
        local fs_geom_step::Any = cfg.fs_active ? cur_g : nothing
        local ss_next_ale::Any = nothing
        local ux_mesh_step::Any = nothing
        local uz_mesh_step::Any = nothing
        local melt_F_eq_step::Any = nothing
        st.melt_gamma_step = nothing
        local H_melt_step_nodal::Any = nothing
        use_aa = (cfg.pic_mode === :anderson && cfg.maxpic > 1)
        aa_state = use_aa ? AndersonState(; m=cfg.anderson_m, beta=st.pic_relax) : nothing
        aa_need_u = use_aa && (cfg.yielding || cfg.composite || cfg.has_mm || cfg.vep_rm_active)
        aa_su = NaN
        aa_sp = NaN
        aa_schi = NaN
        aa_sphi = NaN
        aa_tp = use_aa && cfg.tp_active
        it = 0
        while it < cfg.maxpic
            it += 1
            st.theta = theta_iter
            ux_in_aa = aa_need_u ? copy(st.ux) : nothing
            uz_in_aa = aa_need_u ? copy(st.uz) : nothing
            pv_in_aa = aa_need_u ? copy(st.pv) : nothing
            if cfg.pic_reject_any
                if length(st.ux_saved) != length(st.ux)
                    st.ux_saved = zeros(Float64, length(st.ux))
                    st.uz_saved = zeros(Float64, length(st.uz))
                    st.pv_saved = zeros(Float64, length(st.pv))
                end
                copyto!(st.ux_saved, st.ux)
                copyto!(st.uz_saved, st.uz)
                copyto!(st.pv_saved, st.pv)
            end
            cfg.pic_diag && (run_ctx.eta_clamp[] = 0; run_ctx.eta_calls[] = 0)
            _driver_solve_flow!(cfg, st, cur_g;
                                stokes_scaling=cfg.stokes_scaling,
                                t_eval=st.t + st.dt)
            snapshot!(st.diag)
            if tprof !== nothing
                tprof[1] += st.stokes_ns / 1.0e9
                tprof[2] += st.work_ns / 1.0e9
            end
            if isfinite(cfg.stokes_tol) && st.diag.residual > cfg.stokes_tol
                _report_stokes_failure(cfg, st)
            end
            cfg.verbose && cfg.linear === :schur_cg &&
                @printf("    Stokes res=%.2e nit=%d\n",
                        st.diag.residual, st.diag.schur_iters)
            if it == 1 && cfg.cfl > 0.0
                umax = maximum(hypot.(st.ux, st.uz))
                if cfg.tp_active && st.ux_f !== nothing
                    umax = max(umax, maximum(hypot.(st.ux_f, st.uz_f)))
                end
                if umax > 0.0
                    hmin = if cur_g isa CartesianBox
                        minimum(min(leaf_hx(st.qt, lf[1]), leaf_hy(st.qt, lf[1]))
                                for lf in st.qt.leaves)
                    else
                        minimum_leaf_size(cur_g, st.qt)
                    end
                    dt_before = st.dt
                    dt_cfl = cfg.cfl * hmin / umax
                    if st.step == 0
                        st.dt = min(st.dt, dt_cfl)
                    else
                        dt_target = min(cfg.dtmax, dt_cfl)
                        st.dt = min(max(dt_target, 0.95 * st.dt),
                                    cfg.dt_growth * st.dt)
                        st.dt > dt_cfl && (st.dt = dt_cfl)
                    end
                    st.dt = min(cfg.dtmax, max(cfg.dtmin, st.dt))
                    cfg.stress && _check_maxwell_cfl_collapse!(cfg, st, dt_before, dt_cfl, umax)
                    if cfg.stress && st.dt != dt_before
                        _driver_solve_flow!(cfg, st, cur_g;
                                            stokes_scaling=cfg.stokes_scaling,
                                            t_eval=st.t + st.dt)
                        snapshot!(st.diag)
                        if tprof !== nothing
                            tprof[1] += st.stokes_ns / 1.0e9
                            tprof[2] += st.work_ns / 1.0e9
                        end
                        if isfinite(cfg.stokes_tol) && st.diag.residual > cfg.stokes_tol
                            _report_stokes_failure(cfg, st)
                        end
                    end
                end
            end
            st.ev_field = cfg.ev > 0.0 ? zeros(Float64, length(st.qt.leaves)) : nothing
            pr_t_step = cfg.has_tdep ? _bind_params_time(pr, st.t + st.dt) : pr
            if cfg.cc_active
                pr_t_step = _copy_params(pr_t_step; Twall_bot=st.T_cmb_cur)
            end
            lvs_step = (cfg.has_mm || cfg.melt_active) ? Set(st.sq.leaves) : nothing
            st.pr_step = cfg.has_mm ? _step_pr_with_mm(cfg, st, pr_t_step, lvs_step) : pr_t_step
            if cfg.melt_active
                if it == 1
                    if st.swarm !== nothing
                        melt_F_eq_step, H_melt_step_nodal = _w5_preview_melting(
                            st.swarm, st.sq, st.qt, st.pr_step, cur_g, theta_old,
                            st.dt, cfg.melt_model::KatzMeltingModel,
                            cfg.melt_scales::MantleScales, cfg.melt_X_H2O,
                            st.melt_idx_dep, st.melt_idx_phi, st.melt_idx_h2o,
                            lvs_step, cfg.tracer_projection, cfg.tracer_threads)
                    elseif cfg.tp_active
                        st.melt_gamma_step, H_melt_step_nodal = _w5_preview_melting_eulerian(
                            st.sq, st.pr_step, cur_g, theta_old,
                            st.melt_depletion::Vector{Float64}, st.volatile,
                            st.dt, cfg.melt_model::KatzMeltingModel,
                            cfg.melt_scales::MantleScales, cfg.melt_X_H2O)
                    end
                end
                if H_melt_step_nodal !== nothing
                    hs_m = isfinite(st.pr_step.H_half_life) ?
                           exp(-log(2.0) * (st.t + st.dt) / st.pr_step.H_half_life) : 1.0
                    st.pr_step = _w5_with_melt_H(st.pr_step, st.sq,
                                                 H_melt_step_nodal, lvs_step, hs_m)
                end
            end
            if cfg.pic_mode === :newton && it == 1
                mk_eta_law = (th_n, u_n, p_n=nothing, c_n=nothing) ->
                    _driver_make_newton_eta_law(cfg, st, cur_g, th_n, u_n, p_n, c_n)
                mk_eta = (th_n, u_n, p_n=nothing, c_n=nothing) ->
                    _driver_make_newton_eta(cfg, st, cur_g, th_n, u_n, p_n, c_n)
                step_G_cb = lvs -> _step_G_fun(cfg, st, lvs)
                nrs, lvs_n = _driver_invoke_newton(
                    cfg, st, cur_g, theta_iter, mk_eta, mk_eta_law, step_G_cb)
                snapshot!(st.diag)
                newton_iters = nrs.iters
                newton_res = nrs.res
                if nrs.converged
                    theta_iter = nrs.theta
                    st.ux .= nrs.ux
                    st.uz .= nrs.uz
                    st.pv .= nrs.pv
                    if cfg.fs_active
                        fs_geom_step, ux_mesh_step, uz_mesh_step = _fs_advance_and_mesh_vel(
                            cur_g, st.sq, st.ux, st.uz, st.dt;
                            top=cfg.fs_top, bot=cfg.fs_bot,
                            kappa_surf=cfg.fs_kappa_surf,
                            scheme=cfg.fs_scheme,
                            surface_process=cfg.fs_hooks.surface_process,
                            ale_smoothing=cfg.fs_ale_sm_eff,
                            ale_stiff_wall=cfg.fs_ale_sw_eff)
                        ss_next_ale = (fs_geom_step !== cur_g) ?
                                      make_semstokes(st.qt, st.p; geom=fs_geom_step,
                                                     pressure=cfg.pressure) : nothing
                    end
                    cfg.weak && (st.chi_iter = nrs.chi)
                    nrs.ev_field === nothing || (st.ev_field = copy(nrs.ev_field))
                    st.eta_for_energy = nrs.eta_fun
                    if cfg.stress
                        if cfg.vep_rm_active
                            melt_phi_ep = _driver_melt_phi_for_eta(cfg, st)
                            st.eta_base_probe = _vep_pure_viscous_fn(
                                st.sq, st.pr_step, cur_g,
                                theta_iter, st.ux, st.uz,
                                cfg.material_model, st.comp_fields, cfg.mm_nmat,
                                st.grain_d, st.comp_eta_active, st.log_deta_C_vec,
                                lvs_n;
                                melt_model=melt_phi_ep !== nothing ? cfg.melt_model : nothing,
                                melt_phi=melt_phi_ep)
                        else
                            st.eta_base_probe = mk_eta_law(theta_iter,
                                                           vcat(st.ux, st.uz),
                                                           st.pv, st.chi_iter)[1]
                        end
                        if st.pr_step.heating_dissipation && st.pr_step.Di > 0.0
                            G_diss_n = cfg.has_G_fun ? _step_G_fun(cfg, st, lvs_n) : st.pr_step.shear_modulus
                            G_diss_n === nothing && (G_diss_n = st.pr_step.shear_modulus)
                            st.diss_for_energy = _ss_make_vep_dissipation_fn(
                                st.sq, st.ss, st.pr_step, cur_g, st.pv, st.chi_iter,
                                st.txx, st.tyy, st.txy, st.dt, st.eta_base_probe, G_diss_n,
                                cfg.vep_rm_active, cfg.material_model, st.comp_fields,
                                cfg.mm_nmat, lvs_n)
                        else
                            st.diss_for_energy = nothing
                        end
                    else
                        st.diss_for_energy = nothing
                    end
                    st.lat_theta_used = cfg.latent_scheme === :lagged ? nothing : theta_iter
                    st.W_last, st.U_last = semquad_work_dissipation(
                        st.sq, st.qt, st.pr_step, theta_iter, st.ux, st.uz,
                        st.eta_for_energy;
                        rho_multiplier=st.pr_step.rho_multiplier,
                        dissipation_fun=st.diss_for_energy)
                    st.bal_last = (pr.Ra * st.W_last - st.U_last) /
                                  max(abs(pr.Ra * st.W_last), abs(st.U_last), 1.0e-300)
                    push!(pic_changes, nrs.change)
                    step_clamp = cfg.pic_diag && run_ctx.eta_calls[] > 0 ?
                                 run_ctx.eta_clamp[] / run_ctx.eta_calls[] : NaN
                    step_res = st.diag.residual
                    newton_done = true
                    break
                end
                newton_fallback = true
                @warn("pic_mode=:newton failed to converge at step $(st.step) " *
                      "(iters=$(nrs.iters), change=$(@sprintf("%.3e", nrs.change)), " *
                      "res=$(@sprintf("%.3e", nrs.res))); falling back to Picard" *
                      (cfg.maxpic == 1 ? " with maxpic=1 (only one sweep; raise maxpic or adjust newton_maxit/dt)" : ""),
                      maxlog=5)
                cfg.verbose && @printf("    Newton failed (change=%.3e res=%.3e); falling back to Picard\n", nrs.change, nrs.res)
            end
            tp = cfg.profile_steps ? time_ns() : 0
            heat_scale = isfinite(st.pr_step.H_half_life) ?
                exp(-log(2.0) * (st.t + st.dt) / st.pr_step.H_half_life) : 1.0
            st.lat_theta_used = cfg.latent_scheme === :lagged ? nothing : theta_iter
            if cfg.fs_active
                old_trial_g = ss_next_ale === nothing ? nothing : ss_next_ale.su.geom
                fs_geom_step, ux_mesh_step, uz_mesh_step = _fs_advance_and_mesh_vel(
                    cur_g, st.sq, st.ux, st.uz, st.dt;
                    top=cfg.fs_top, bot=cfg.fs_bot,
                    kappa_surf=cfg.fs_kappa_surf,
                    scheme=cfg.fs_scheme,
                    surface_process=cfg.fs_hooks.surface_process,
                    ale_smoothing=cfg.fs_ale_sm_eff,
                    ale_stiff_wall=cfg.fs_ale_sw_eff)
                if old_trial_g !== nothing && old_trial_g.stamp != cur_g.stamp &&
                   old_trial_g.stamp != fs_geom_step.stamp
                    evict_geometry_cache!(old_trial_g.stamp; ctx=cfg.run_ctx)
                end
                ss_next_ale = (fs_geom_step !== cur_g) ?
                              make_semstokes(st.qt, st.p; geom=fs_geom_step,
                                             pressure=cfg.pressure) : nothing
            end
            local sq_next_step::Any = ss_next_ale === nothing ? nothing : (ss_next_ale::SemStokes).su
            # Two-mesh conservative ALE mass matrix `M(t^{n+1}) - M(t^n)` on
            # energy is active under `advection = :conservative` (matching
            # `step_newton_residual.jl` 1:1 for Newton-FSSA vs Picard parity).
            local sq_next_en::Any = cfg.advection === :conservative ? sq_next_step : nothing
            local sq_prev_en::Any = cfg.advection === :conservative ? st.sq_prev_ale : nothing
            theta_new = _driver_solve_energy_step(
                cfg, st, theta_old, cur_g, heat_scale,
                ux_mesh_step, uz_mesh_step, sq_next_en, sq_prev_en)
            tprof !== nothing && (tprof[3] += (time_ns() - tp) / 1.0e9)
            change = norm(theta_new - theta_iter) / max(norm(theta_new), 1.0e-30)
            if aa_need_u
                du_aa = hypot(norm(st.ux .- (ux_in_aa::Vector{Float64})),
                              norm(st.uz .- (uz_in_aa::Vector{Float64})))
                nu_aa = max(hypot(norm(st.ux), norm(st.uz)), 1.0e-30)
                change = max(change, du_aa / nu_aa)
            end
            local chi_iter_saved::Any = cfg.weak ? copy(st.chi_iter) : nothing
            local chi_target::Any = nothing
            if cfg.weak
                chi_target = _driver_solve_weak_step(
                    cfg, st, theta_new, ux_mesh_step, uz_mesh_step)
                chi_change = norm((chi_target::Vector{Float64}) - (st.chi_iter::Vector{Float64})) /
                             max(norm(chi_target::Vector{Float64}), 1.0e-30)
                if !use_aa
                    st.chi_iter = (1.0 - st.pic_relax) .* (st.chi_iter::Vector{Float64}) .+
                                  st.pic_relax .* (chi_target::Vector{Float64})
                end
                change = max(change, chi_change)
            end
            local phi_iter_saved::Any = (cfg.tp_active && cfg.maxpic > 1) ? copy(st.porosity_iter) : nothing
            local phi_target::Any = nothing
            if cfg.tp_active && cfg.maxpic > 1
                phi_change, phi_target = _driver_tp_picard_step!(
                    cfg, st, ux_mesh_step, uz_mesh_step;
                    sq_next=sq_next_step, relax=!use_aa)
                change = max(change, phi_change)
            end
            cfg.verbose && @printf("    Picard it=%d change=%.3e\n", it, change)
            push!(pic_changes, change)
            step_clamp = cfg.pic_diag && run_ctx.eta_calls[] > 0 ?
                         run_ctx.eta_clamp[] / run_ctx.eta_calls[] : NaN
            step_res = st.diag.residual
            if cfg.pic_div_window > 0 &&
               picard_diverging(pic_changes; window=cfg.pic_div_window,
                                factor=cfg.pic_div_factor)
                error("Picard iteration is diverging at step $(st.step) " *
                      "(change=$(change)); reduce pic_relax or use a smaller " *
                      "dt / eta relaxation (pic_eta_relax)")
            end
            if cfg.pic_reject_any && it >= 2 && n_reject < cfg.pic_reject_max &&
               st.pic_relax > cfg.pic_relax_min
                clamp_bad = isfinite(step_clamp) &&
                            step_clamp > cfg.pic_reject_clamp &&
                            step_clamp > prev_clamp
                res_bad = isfinite(prev_res) && prev_res > 0.0 &&
                          step_res > cfg.pic_reject_res * prev_res
                if clamp_bad || res_bad
                    copyto!(st.ux, st.ux_saved)
                    copyto!(st.uz, st.uz_saved)
                    copyto!(st.pv, st.pv_saved)
                    cfg.weak && (st.chi_iter = chi_iter_saved)
                    cfg.tp_active && cfg.maxpic > 1 && (st.porosity_iter = phi_iter_saved)
                    pop!(pic_changes)
                    st.pic_relax = max(cfg.pic_relax_min, 0.5 * st.pic_relax)
                    if use_aa
                        anderson_reset!(aa_state::AndersonState)
                        (aa_state::AndersonState).beta = st.pic_relax
                    end
                    n_reject += 1
                    it -= 1
                    cfg.verbose && @printf("    Picard reject (clamp=%.3f res=%.1e) -> pic_relax=%.3g\n", step_clamp, step_res, st.pic_relax)
                    continue
                end
            end
            prev_clamp = step_clamp
            prev_res = step_res
            if use_aa
                if change < cfg.pic_tol || it == cfg.maxpic
                    theta_iter = theta_new
                    cfg.weak && (st.chi_iter = chi_target::Vector{Float64})
                    aa_tp && (st.porosity_iter = phi_target::Vector{Float64})
                    break
                end
                theta_iter, aa_su, aa_sp, aa_schi, aa_sphi = _driver_anderson_update!(
                    cfg, st, aa_state::AndersonState, theta_iter, theta_new,
                    ux_in_aa, uz_in_aa, pv_in_aa, chi_target, phi_target,
                    aa_need_u, aa_tp, it, aa_su, aa_sp, aa_schi, aa_sphi)
                if cfg.pic_adapt && length(pic_changes) >= 2
                    st.pic_relax = picard_adapt_relax(st.pic_relax,
                                                      pic_changes[end - 1],
                                                      pic_changes[end];
                                                      rmin=cfg.pic_relax_min)
                    (aa_state::AndersonState).beta = st.pic_relax
                end
            else
                theta_iter = (1.0 - st.pic_relax) * theta_iter + st.pic_relax * theta_new
                if cfg.pic_adapt && length(pic_changes) >= 2
                    st.pic_relax = picard_adapt_relax(st.pic_relax,
                                                      pic_changes[end - 1],
                                                      pic_changes[end];
                                                      rmin=cfg.pic_relax_min)
                end
                change < cfg.pic_tol && break
            end
        end
        if newton_fallback && !newton_done && !isempty(pic_changes) &&
           last(pic_changes) >= cfg.pic_tol
            @warn("Picard fallback after failed Newton did not reach pic_tol=$(cfg.pic_tol) " *
                  "at step $(st.step) (maxpic=$(cfg.maxpic), last change=$(@sprintf("%.3e", last(pic_changes)))).",
                  maxlog=5)
        end
        if cfg.pic_diag
            push!(run_ctx.pic_diag[],
                  (step=st.step,
                   mode=newton_done ? :newton : (cfg.pic_mode === :anderson ? :anderson : :picard),
                   iters=newton_done ? newton_iters : length(pic_changes),
                   changes=copy(pic_changes), rejects=n_reject,
                   relax=st.pic_relax, clamp_frac=step_clamp,
                   stokes_res=step_res, newton_res=newton_res,
                   fallback=newton_fallback))
        end
        st.theta = theta_iter
        ss_next_ale, dg_ale_done = _driver_advance_post_step!(
            cfg, st, cur_g, ux_mesh_step, uz_mesh_step,
            melt_F_eq_step, fs_geom_step, ss_next_ale, theta_old)
        theta_nm1_used = st.theta_prev
        st.theta_prev = theta_old
        st.t += st.dt
        st.step += 1

        if isfinite(cfg.cfl_tol)
            hmin = if cur_g isa CartesianBox
                minimum(min(leaf_hx(st.qt, lf[1]), leaf_hy(st.qt, lf[1]))
                        for lf in st.qt.leaves)
            else
                minimum_leaf_size(cur_g, st.qt)
            end
            umax = maximum(hypot.(st.ux, st.uz))
            cfl_step = umax * st.dt / hmin
            if cfl_step > cfg.cfl_tol
                error("wall CFL $(cfl_step) exceeds cfl_tol=$(cfg.cfl_tol) at " *
                      "step $(st.step) (dt=$(st.dt), hmin=$hmin, umax=$umax); reduce dt")
            end
        end

        pr_pre_ale = st.pr_step
        local rcp_diag::Any = nothing
        local ar_diag::Any = nothing
        if cfg.has_mm_table
            rcp_diag, ar_diag = _make_mm_thermo_energy(
                cfg.material_model::MaterialModel, st.sq, st.comp_fields,
                cfg.mm_nmat, pr_pre_ale, cur_g, Set(st.sq.leaves))
        end
        local sq_prev_prev_ale::Any = cfg.fs_active ? st.sq_prev_ale : nothing
        local ux_prev_prev_ale::Any = cfg.fs_active ? st.ux_prev_ale : nothing
        local uz_prev_prev_ale::Any = cfg.fs_active ? st.uz_prev_ale : nothing
        if cfg.fs_active
            _driver_commit_ale!(cfg, st, fs_geom_step;
                                ss_next=ss_next_ale,
                                dg_ale_done=dg_ale_done)
            cur_g = st.cur_geom::G
            # Refresh composition & MaterialModel closures onto post-ALE `st.sq`
            # so post-ALE wall-flux (`Nut`/`Nub`) and CMB-cooling queries stay
            # strictly inside `cur_g` (`V5-P1-15`).
            _driver_project_comp_fields!(cfg, st)
            _driver_refresh_mm_pr!(cfg, st)
        end

        tp = cfg.profile_steps ? time_ns() : 0
        local ev_diag::Any = st.ev_field
        local eta_diag::Any = st.eta_for_energy
        local lat_diag::Any = st.lat_theta_used
        local diss_diag::Any = st.diss_for_energy
        local sq_flow_diag::Any = cfg.fs_active ? st.sq_prev_ale : nothing
        local pr_flow_diag::Any = cfg.fs_active ? pr_pre_ale : nothing
        local uxm_diag::Any = cfg.fs_active ? ux_mesh_step : nothing
        local uzm_diag::Any = cfg.fs_active ? uz_mesh_step : nothing
        local sq_next_diag::Any = (cfg.fs_active && !(cur_g isa CartesianBox)) ? st.sq : nothing
        heat_scale_diag = isfinite(pr_pre_ale.H_half_life) ?
                          exp(-log(2.0) * st.t / pr_pre_ale.H_half_life) : 1.0
        stepdiag = _step_diagnostics(st.sq, st.qt, st.pr_step, st.theta,
                                     st.theta_prev, theta_nm1_used,
                                     st.ux, st.uz, st.dt, st.dt_prev,
                                     st.step, st.t, ev_diag, cfg.phases,
                                     cfg.advection, eta_diag,
                                     st.W_last, st.U_last, st.bal_last;
                                     extdiag=cfg.extdiag, nu_cbf=cfg.nu_cbf,
                                     lat_theta_used=lat_diag,
                                     nu_undefined=cfg.nu_undefined,
                                     diss_for_energy=diss_diag,
                                     sq_flow=sq_flow_diag,
                                     pr_flow=pr_flow_diag,
                                     ux_mesh=uxm_diag,
                                     uz_mesh=uzm_diag,
                                     heating_scale=heat_scale_diag,
                                     rho_cp_fun=rcp_diag,
                                     alpha_rho_fun=ar_diag,
                                     mass_form=cfg.mass_form,
                                     sq_next_ale=sq_next_diag,
                                     sq_prev_ale=sq_prev_prev_ale,
                                     ux_prev_ale=ux_prev_prev_ale,
                                     uz_prev_ale=uz_prev_prev_ale)
        Nut = stepdiag.Nut; Nub = stepdiag.Nub; Vr = stepdiag.Vr
        Ta = stepdiag.Ta; closure = stepdiag.closure
        push!(st.hist, stepdiag.row)
        tprof !== nothing && (tprof[4] += (time_ns() - tp) / 1.0e9)
        cfg.verbose && @printf("  step %4d t=%.3e dt=%.2e Nu=%.5f/%.5f Vrms=%.4e N=%d leaves=%d closure=%.3e\n",
                               st.step, st.t, st.dt, Nut, Nub, Vr, st.sq.N,
                               length(st.qt.leaves), closure)

        if cfg.cc_active
            q_cmb_step = _w5_cmb_mean_flux(cur_g, st.pr_step, st.sq, st.theta, Nub)
            st.T_cmb_cur = advance_core_temperature(cfg.cc_model::CoreCoolingModel,
                                                    st.T_cmb_cur, q_cmb_step,
                                                    st.t - st.dt, st.dt;
                                                    q_cmb_prev=st.q_cmb_prev)
            st.q_cmb_prev = q_cmb_step
            push!(st.T_cmb_hist, st.T_cmb_cur)
        end

        if st.t >= cfg.tavg_start
            st.avg_n += 1
            st.avg_sut += Nut; st.avg_sub += Nub; st.avg_sv += Vr; st.avg_st += Ta
            st.avg_sut2 += Nut^2; st.avg_sub2 += Nub^2
            st.avg_sv2 += Vr^2; st.avg_st2 += Ta^2
        end

        _driver_amr_and_project!(cfg, st, cur_g, tprof; already_projected=cfg.fs_active)
        st.dt_prev = st.dt

        if cfg.callback !== nothing
            tp = cfg.profile_steps ? time_ns() : 0
            cfg.callback((step=st.step, t=st.t, dt=st.dt, theta=copy(st.theta),
                          ux=copy(st.ux), uz=copy(st.uz), sq=st.sq, qt=st.qt))
            tprof !== nothing && (tprof[6] += (time_ns() - tp) / 1.0e9)
        end

        if !isempty(cfg.checkpoint_path) && cfg.checkpoint_every > 0 &&
           st.step % cfg.checkpoint_every == 0
            _driver_save_checkpoint(cfg, st, run_config)
        end

        if isfinite(cfg.steady_tol)
            change_t = norm(st.theta - st.theta_prev) / max(norm(st.theta), 1.0e-30)
            nu_ok = isfinite(Nut) && isfinite(Nub)
            dnu = (nu_ok && isfinite(st.Nu_prev)) ? abs(Nut - st.Nu_prev) : Inf
            dvr = isfinite(st.Vr_prev) ? abs(Vr - st.Vr_prev) : Inf
            if st.t > cfg.tmin && nu_ok &&
               semquad_steady_step(change_t, dnu, dvr, Nut, Vr, cfg.steady_tol;
                                   include_vrms=cfg.steady_vrms)
                st.steady_count += 1
                st.steady_count >= cfg.steady_window && break
            else
                st.steady_count = 0
            end
            st.Nu_prev = Nut
            st.Vr_prev = Vr
        end

        if tprof !== nothing
            push!(run_ctx.step_profile[],
                  (step=st.step, t=st.t, dt=st.dt, leaves=length(st.qt.leaves),
                   N=st.sq.N,
                   stokes=tprof[1], work=tprof[2], energy=tprof[3],
                   diag=tprof[4], amr=tprof[5], callback=tprof[6],
                   total=(time_ns() - tp_step) / 1.0e9))
        end
    end

    return _driver_finalize_simulation(cfg, st, st.cur_geom::G, run_config)
end
