# Post-step physics advances (stress, grain size, tracers, melting, DG/EV),
# AMR + projection, checkpoint persistence, and end-of-run finalization for
# `_run_semquad_simulation`.

# Advance porosity field over `dt` (with optional substeps, time-bound `gamma_fun`,
# and Katz equilibrium melting rate coupling when `melting_model` is also active).
# `@noinline` keeps the 15-kwarg `solve_semquad_porosity_step` call out of
# `_run_semquad_simulation`'s LLVM compile unit (`V4-BUG-011`).
# Note: `_driver_ala_rho_fun` is defined earlier in `run_fs_ale.jl`.

@noinline function _driver_step_porosity(cfg::_SimConfig, st::_SimLoopState,
                                         ux_mesh_step, uz_mesh_step, t_mid::Float64,
                                         melt_gamma::Union{Nothing,Vector{Float64}}=nothing;
                                         phi_xi::Union{Nothing,Vector{Float64}}=nothing,
                                         rho_fun::Union{Nothing,Function}=nothing,
                                         sq_next::Union{Nothing,SemQuad}=nothing,
                                         sq_prev::Union{Nothing,SemQuad}=nothing)
    tp_m = cfg.tp_model::TwoPhaseModel
    local sp_pc::Any = tp_m.mode === :coupled ? st.ss.sp : nothing
    gam_fn::Function = if tp_m.gamma_fun !== nothing && melt_gamma !== nothing
        gf = tp_m.gamma_fun
        sq_g = st.sq
        lvs_g = Set(sq_g.leaves)
        is_t = _is_time_fn(gf)
        (x, y) -> (is_t ? Float64(gf(x, y, t_mid)) : Float64(gf(x, y))) +
                  _semquad_eval_at(sq_g, melt_gamma, x, y, lvs_g)
    elseif melt_gamma !== nothing
        sq_g = st.sq
        lvs_g = Set(sq_g.leaves)
        (x, y) -> _semquad_eval_at(sq_g, melt_gamma, x, y, lvs_g)
    elseif tp_m.gamma_fun !== nothing
        gf = tp_m.gamma_fun
        _is_time_fn(gf) ? ((x, y) -> Float64(gf(x, y, t_mid))) : gf
    else
        (x, y) -> 0.0
    end
    nsub = tp_m.substeps
    dt_sub = st.dt / nsub
    phi_cur = st.porosity::Vector{Float64}
    phi_prev = st.porosity_prev::Vector{Float64}
    first_sub = (st.step == 0)
    use_sub_ale = (sq_next !== nothing && !(st.sq.geom isa CartesianBox) &&
                   !(sq_next.geom isa CartesianBox))
    sq_sub_cur = st.sq
    sq_sub_prev = sq_prev
    temp_stamps = UInt64[]
    for k in 1:nsub
        dt_p_k = k == 1 ? st.dt_prev : dt_sub
        sq_sub_next = if !use_sub_ale
            nothing
        elseif k == nsub
            sq_next
        else
            g_k = _fs_blend_geom(st.sq.geom, (sq_next::SemQuad).geom, k / nsub)
            push!(temp_stamps, g_k.stamp)
            make_semquad(st.qt, st.p; geom=g_k)
        end
        local xi_arg::Any = tp_m.xi_fun
        local cl_arg::Any = tp_m.porosity_clamp
        local uxm_arg::Any = (use_sub_ale && nsub > 1) ? nothing : ux_mesh_step
        local uzm_arg::Any = (use_sub_ale && nsub > 1) ? nothing : uz_mesh_step
        local pxi_arg::Any = phi_xi
        local rho_arg::Any = rho_fun
        local sqn_arg::Any = sq_sub_next
        local sqp_arg::Any = sq_sub_prev
        local uxp_arg::Any = k == 1 ? st.ux_prev_ale : st.ux
        local uzp_arg::Any = k == 1 ? st.uz_prev_ale : st.uz
        phi_next = solve_semquad_porosity_step(
            sq_sub_cur, st.qt, phi_cur, phi_prev, st.ux, st.uz, st.p_c::Vector{Float64},
            dt_sub, dt_p_k, first_sub && k == 1;
            sp_pc=sp_pc, eta_s=tp_m.eta_s, xi_fun=xi_arg,
            phi_min=tp_m.phi_min, gamma_src=gam_fn,
            scheme=tp_m.porosity_scheme, ev=tp_m.porosity_ev,
            ev_cmax=tp_m.porosity_ev_cmax, kappa=tp_m.porosity_kappa,
            advection=tp_m.porosity_advection,
            clamp_bounds=cl_arg,
            ux_mesh=uxm_arg,
            uz_mesh=uzm_arg,
            phi_xi=pxi_arg, rho_fun=rho_arg,
            sq_next=sqn_arg, sq_prev=sqp_arg,
            sq_u=st.sq,
            ux_prev=uxp_arg,
            uz_prev=uzp_arg)
        phi_prev = phi_cur
        phi_cur = phi_next
        if use_sub_ale && sq_sub_next !== nothing
            sq_sub_prev = sq_sub_cur
            sq_sub_cur = sq_sub_next
        end
    end
    for stmp in temp_stamps
        evict_geometry_cache!(stmp; ctx=cfg.run_ctx)
    end
    return phi_cur
end

@noinline function _driver_tp_energy_vel(cfg::_SimConfig, st::_SimLoopState)
    if cfg.tp_active && (cfg.tp_model::TwoPhaseModel).melt_heat_advection &&
       st.ux_f !== nothing && st.porosity !== nothing
        phi_h = cfg.maxpic > 1 ? (0.5 .* (st.porosity .+ st.porosity_iter)) : st.porosity
        return (1.0 .- phi_h) .* st.ux .+ phi_h .* st.ux_f,
               (1.0 .- phi_h) .* st.uz .+ phi_h .* st.uz_f
    end
    return st.ux, st.uz
end

@noinline function _driver_tp_picard_step!(cfg::_SimConfig, st::_SimLoopState,
                                           ux_mesh_step, uz_mesh_step;
                                           sq_next::Union{Nothing,SemQuad}=nothing,
                                           relax::Bool=true)::Tuple{Float64,Vector{Float64}}
    phi_flow = 0.5 .* (st.porosity .+ st.porosity_iter)
    rho_tp = _driver_ala_rho_fun(st.pr_step, st.sq.geom, cfg.mass_form)
    phi_target = _driver_step_porosity(cfg, st, ux_mesh_step, uz_mesh_step,
                                       st.t + 0.5 * st.dt, st.melt_gamma_step;
                                       phi_xi=phi_flow, rho_fun=rho_tp,
                                       sq_next=sq_next, sq_prev=st.sq_prev_ale)
    phi_change = norm(phi_target .- st.porosity_iter) /
                 max(norm(phi_target), 1.0e-30)
    if relax
        st.porosity_iter = (1.0 - st.pic_relax) .* st.porosity_iter .+
                           st.pic_relax .* phi_target
    end
    return phi_change, phi_target
end

@noinline function _driver_advance_post_step!(
        cfg::_SimConfig, st::_SimLoopState, cur_geom::G,
        ux_mesh_step, uz_mesh_step, melt_F_eq_step,
        fs_geom_step=nothing,
        ss_next_in=nothing,
        theta_old::Union{Nothing,Vector{Float64}}=nothing) where {G<:AbstractGeometry}
    pr = cfg.pr
    pr_step = st.pr_step
    sq = st.sq
    ss = st.ss
    qt = st.qt
    ux = st.ux
    uz = st.uz
    pv = st.pv
    dt = st.dt
    local ss_next_ale::Any = ss_next_in
    if ss_next_ale === nothing && cfg.fs_active &&
       fs_geom_step !== nothing && fs_geom_step !== cur_geom
        ss_next_ale = make_semstokes(qt, st.p; geom=fs_geom_step, pressure=cfg.pressure)
    end
    local sq_next_ale::Any = ss_next_ale === nothing ? nothing : (ss_next_ale::SemStokes).su
    # Density weight for compressible anelastic (`div(rho_bar u) = 0`) Eulerian
    # scalar/stress/grain/two-phase transport (`V2-P0-08`, `V2-P1-13`).
    local rho_tr::Any = _driver_ala_rho_fun(pr_step, cur_geom, cfg.mass_form)
    if cfg.weak
        st.chi_prev = st.chi
        st.chi = copy(st.chi_iter)
        _enforce_hanging_c0_bounded!(st.chi, sq, semquad_constraints(sq, qt), 0.0, 1.0)
    end
    if cfg.stress && st.eta_base_probe !== nothing
        eta_nodes = _nodal_eta(st.eta_base_probe, sq)
        G_fn_step = cfg.has_G_fun ? _step_G_fun(cfg, st, Set(sq.leaves)) : nothing
        G_nodes_step = G_fn_step === nothing ? nothing :
                       Float64[G_fn_step(x, y) for (x, y) in sq.coords]
        band = nothing
        if cfg.tracer_history_stress
            G_part_eval = if pr.G_fun !== nothing
                pr.G_fun
            elseif cfg.has_mm && _model_has_G(cfg.material_model)
                np_s = length(st.swarm.x)
                gvec = Vector{Float64}(undef, np_s)
                w_tmp = Vector{Float64}(undef, cfg.mm_nmat)
                @inbounds for k in 1:np_s
                    material_weights!(w_tmp, @view(st.swarm.C[:, k]), cfg.mm_nmat)
                    gvec[k] = material_mix_G(cfg.material_model, w_tmp)
                end
                gvec
            else
                pr.shear_modulus
            end
            if cfg.vep_rm_active
                lvs_ts = Set(sq.leaves)
                ty_eval_ts = _ss_vep_tracer_yield_fn(
                    sq, ss, pr_step, cur_geom, pv, st.chi_iter,
                    cfg.material_model, st.comp_fields, cfg.mm_nmat, lvs_ts)
                dm_eval_ts = _ss_vep_tracer_damper_fn(
                    sq, ss, pr_step, cur_geom, pv, st.chi_iter,
                    cfg.material_model, st.comp_fields, cfg.mm_nmat, lvs_ts)
                advance_tracer_stress!(st.swarm, sq, ux, uz, dt,
                                       st.eta_base_probe, G_part_eval;
                                       corotation=pr.maxwell_corotation,
                                       tau_y_eval=ty_eval_ts,
                                       eta_damper=dm_eval_ts,
                                       nthreads=cfg.tracer_threads)
            else
                advance_tracer_stress!(st.swarm, sq, ux, uz, dt,
                                       st.eta_base_probe, G_part_eval;
                                       corotation=pr.maxwell_corotation,
                                       nthreads=cfg.tracer_threads)
            end
        else
            txx_old_adv = nothing; tyy_old_adv = nothing; txy_old_adv = nothing
            if cfg.w5_hooks.maxwell_advection !== :none
                txx_old_adv = copy(st.txx)
                tyy_old_adv = copy(st.tyy)
                txy_old_adv = copy(st.txy)
                local txx_p_arg::Any = st.txx_prev
                local tyy_p_arg::Any = st.tyy_prev
                local txy_p_arg::Any = st.txy_prev
                local sq_p_arg::Any = st.sq_prev_ale
                local uxp_m_arg::Any = st.ux_prev_ale
                local uzp_m_arg::Any = st.uz_prev_ale
                txx_a, tyy_a, txy_a = solve_semquad_maxwell_advect(
                    sq, qt, st.txx, st.tyy, st.txy, ux, uz, dt;
                    txx_nm1=txx_p_arg, tyy_nm1=tyy_p_arg, txy_nm1=txy_p_arg,
                    dt_prev=st.dt_prev, firststep=(st.step == 0),
                    scheme=cfg.w5_hooks.maxwell_advection, ev=cfg.w5_hooks.maxwell_ev,
                    ev_cmax=cfg.w5_hooks.maxwell_ev_cmax, kappa=cfg.w5_hooks.maxwell_kappa,
                    advection=cfg.advection,
                    ux_mesh=ux_mesh_step, uz_mesh=uz_mesh_step,
                    rho_fun=rho_tr,
                    sq_next=sq_next_ale, sq_prev=sq_p_arg,
                    ux_prev=uxp_m_arg, uz_prev=uzp_m_arg)
                copyto!(st.txx, txx_a)
                copyto!(st.tyy, tyy_a)
                copyto!(st.txy, txy_a)
            end
            if cfg.vep_rm_active
                lvs_vep = Set(sq.leaves)
                ty_nodes, dm_nodes = _ss_vep_yield_nodes(sq, ss, pr_step, cur_geom,
                                                         pv, st.chi_iter,
                                                         cfg.material_model,
                                                         st.comp_fields, cfg.mm_nmat,
                                                         lvs_vep)
                emin_vep, emax_vep = _vep_eta_bounds(pr_step, cfg.material_model)
                G_arg_vep = G_nodes_step !== nothing ? G_nodes_step : pr.shear_modulus
                band = _advance_maxwell_stress_vep!(
                    st.txx, st.tyy, st.txy, sq, ux, uz, dt, eta_nodes, G_arg_vep,
                    ty_nodes;
                    eta_damper=dm_nodes, eta_min=emin_vep, eta_max=emax_vep,
                    corotation=pr.maxwell_corotation)
            elseif G_nodes_step !== nothing
                band = _advance_maxwell_stress!(st.txx, st.tyy, st.txy, sq, ux, uz,
                                                dt, eta_nodes, G_nodes_step;
                                                corotation=pr.maxwell_corotation)
            else
                band = _advance_maxwell_stress!(st.txx, st.tyy, st.txy, sq, ux, uz,
                                                dt, eta_nodes, pr.shear_modulus;
                                                corotation=pr.maxwell_corotation)
            end
            if txx_old_adv !== nothing
                st.txx_prev = txx_old_adv
                st.tyy_prev = tyy_old_adv
                st.txy_prev = txy_old_adv
            end
        end
        if cfg.regime_report
            if G_nodes_step !== nothing
                st.regime_last = maxwell_regime(eta_nodes, dt, G_nodes_step)
                st.regime_G_last = maximum(G_nodes_step)
            else
                st.regime_last = maxwell_regime(eta_nodes, dt, pr.shear_modulus)
                st.regime_G_last = pr.shear_modulus
            end
            if !st.regime_reported
                st.regime_reported = true
                @info _maxwell_regime_message(st.regime_last, st.step + 1,
                                              st.t + dt, dt,
                                              st.regime_G_last, false)
            end
        end
        if cfg.corotation_guard && band !== nothing
            st.corot_band = (two_w_dt=max(st.corot_band.two_w_dt, band.two_w_dt),
                             two_taum_w=max(st.corot_band.two_taum_w,
                                            band.two_taum_w),
                             resolved_rotation=max(st.corot_band.resolved_rotation,
                                                   band.resolved_rotation))
            st.corot_band_steps += 1
            if pr.maxwell_corotation === :linear && !st.corot_band_warned &&
               band.resolved_rotation > MAXWELL_COROTATION_BOUND
                st.corot_band_warned = true
                @warn _corotation_band_warning(st.step + 1, st.t + dt,
                                               band.two_w_dt,
                                               band.two_taum_w,
                                               band.resolved_rotation)
            end
        end
    end
    if cfg.grain_on
        gd_old = st.grain_d
        local eta_g_arg::Any = st.eta_for_energy
        local sqp_g_arg::Any = st.sq_prev_ale
        local thn_g_arg::Any = sq_next_ale === nothing ? nothing : theta_old
        st.grain_d = solve_semquad_grain_size(
            sq, qt, pr_step, gd_old, st.grain_d_prev, st.theta, ux, uz,
            dt, st.dt_prev, st.step == 0;
            ev=cfg.grain_ev, ev_cmax=cfg.ev_cmax, kappa=cfg.grain_kappa,
            advection=cfg.advection, adv_scheme=cfg.grain_adv_scheme,
            ux_mesh=ux_mesh_step, uz_mesh=uz_mesh_step,
            eta_fun=eta_g_arg, rho_fun=rho_tr,
            sq_next=sq_next_ale, sq_prev=sqp_g_arg,
            theta_n=thn_g_arg)
        st.grain_d_prev = gd_old
    end
    if cfg.tracer_history_weak && st.swarm !== nothing
        th_tr = (sq_next_ale === nothing || theta_old === nothing) ? st.theta : theta_old
        _ss_advance_tracer_plastic!(st.swarm, sq, ss, ux, uz, pv,
                                    th_tr, pr_step, dt;
                                    material_model=cfg.material_model,
                                    nthreads=cfg.tracer_threads)
    end
    if cfg.melt_active && melt_F_eq_step !== nothing && st.swarm !== nothing
        _, dF_ext_mean = _w5_commit_melting!(st.swarm, sq, melt_F_eq_step,
                                             cfg.melt_model::KatzMeltingModel,
                                             st.melt_idx_dep, st.melt_idx_phi)
        st.melt_extracted_total += dF_ext_mean
    end
    if st.swarm !== nothing
        clamp_g = cfg.fs_active && fs_geom_step !== nothing ? fs_geom_step : nothing
        advect_tracers!(st.swarm, sq, ux, uz, dt; scheme=cfg.tracer_scheme,
                        substeps=cfg.tracer_substeps,
                        clamp_geom=clamp_g,
                        nthreads=cfg.tracer_threads)
    end
    dg_ale_done = false
    if st.dg_vec !== nothing
        dg_closed = !any(f -> f !== nothing, pr.wall_un)
        if dg_closed
            fs_top_w = cfg.fs_active && cfg.fs_top ? (cur_geom isa FreeSurfaceAnnulus ? 2 : 4) : 0
            fs_bot_w = cfg.fs_active && cfg.fs_bot ? (cur_geom isa FreeSurfaceAnnulus ? 1 : 3) : 0
            for wi in 1:4
                (wi == fs_top_w || wi == fs_bot_w) && continue
                if pr.wall_bc[wi] === :open
                    dg_closed = false
                    break
                end
            end
        end
        if dg_closed && cfg.fs_active &&
           (cfg.fs_kappa_surf > 0.0 || cfg.fs_hooks.surface_process !== nothing)
            # Surface diffusion/erosion/deposition makes the free surface
            # non-kinematic ((u - w) . n != 0); keep boundary flux enabled (`V3-P1-07`).
            dg_closed = false
        end
        if sq_next_ale !== nothing
            # Use the step-fixed Eulerian ALA reference density `rho_tr`
            # (matching Stokes continuity `div(rho_n u) = 0` and all 5 CG ALE
            # solvers) so moving-mesh GCL (`C === 1` preserved) and within-step
            # mass conservation both hold simultaneously (`V5-P1-23`).
            for f in st.dg_vec
                advance_dg_field!(f, sq, qt, ux, uz, dt;
                                  cfl=cfg.dg_cfl, limit=cfg.dg_limit,
                                  closed_walls=dg_closed,
                                  sq_new=sq_next_ale,
                                  rho_fun=rho_tr,
                                  nthreads=cfg.dg_threads)
            end
            dg_ale_done = true
        else
            ux_dg = ux_mesh_step === nothing ? ux : (ux .- ux_mesh_step)
            uz_dg = uz_mesh_step === nothing ? uz : (uz .- uz_mesh_step)
            for f in st.dg_vec
                advance_dg_field!(f, sq, qt, ux_dg, uz_dg, dt;
                                  cfl=cfg.dg_cfl, limit=cfg.dg_limit,
                                  closed_walls=dg_closed,
                                  rho_fun=rho_tr,
                                  nthreads=cfg.dg_threads)
            end
        end
    elseif st.comp_ev_active
        local cl_ce_arg::Any = cfg.comp_ev_clamp
        local sqp_ce_arg::Any = st.sq_prev_ale
        local uxp_ce_arg::Any = st.ux_prev_ale
        local uzp_ce_arg::Any = st.uz_prev_ale
        for m in eachindex(st.comp_fields)
            c_old = st.comp_fields[m]
            c_new = solve_semquad_composition_ev(
                sq, qt, c_old, st.comp_ev_prev[m], ux, uz,
                dt, st.dt_prev, st.step == 0;
                ev=cfg.comp_ev_c, ev_cmax=cfg.comp_ev_cmax,
                kappa=cfg.comp_kappa,
                advection=cfg.advection, clamp_bounds=cl_ce_arg,
                ux_mesh=ux_mesh_step, uz_mesh=uz_mesh_step,
                rho_fun=rho_tr,
                sq_next=sq_next_ale, sq_prev=sqp_ce_arg,
                ux_prev=uxp_ce_arg, uz_prev=uzp_ce_arg,
                assemble_threads=cfg.assemble_threads)
            st.comp_ev_prev[m] = c_old
            st.comp_fields[m] = c_new
        end
    end
    if cfg.tp_active
        tp_m = cfg.tp_model::TwoPhaseModel
        phi_old = st.porosity::Vector{Float64}
        if cfg.maxpic > 1 && st.porosity_iter !== nothing
            st.porosity_prev = phi_old
            st.porosity = copy(st.porosity_iter)
        else
            phi_new = _driver_step_porosity(cfg, st, ux_mesh_step, uz_mesh_step,
                                            st.t + 0.5 * dt, st.melt_gamma_step;
                                            rho_fun=rho_tr,
                                            sq_next=sq_next_ale,
                                            sq_prev=st.sq_prev_ale)
            st.porosity_prev = phi_old
            st.porosity = phi_new
        end
        if st.melt_depletion !== nothing
            dep_old = st.melt_depletion::Vector{Float64}
            # Residual mantle depletion obeys the solid material derivative
            # `dF/dt + u_s . grad(F) = Gamma_F` (not a conservative flux, since
            # compacting solid velocity has `div(u_s) = -p_c / xi != 0`).
            local sqp_dep_arg::Any = st.sq_prev_ale
            local uxp_dep_arg::Any = st.ux_prev_ale
            local uzp_dep_arg::Any = st.uz_prev_ale
            dep_new = solve_semquad_composition_ev(
                sq, qt, dep_old, st.melt_depletion_prev::Vector{Float64},
                ux, uz, dt, st.dt_prev, st.step == 0;
                ev=tp_m.porosity_ev, ev_cmax=tp_m.porosity_ev_cmax,
                kappa=tp_m.porosity_kappa, advection=:galerkin,
                clamp_bounds=(0.0, 1.0), ux_mesh=ux_mesh_step,
                uz_mesh=uz_mesh_step, rho_fun=rho_tr,
                sq_next=sq_next_ale, sq_prev=sqp_dep_arg,
                ux_prev=uxp_dep_arg, uz_prev=uzp_dep_arg,
                assemble_threads=cfg.assemble_threads)
            if st.melt_gamma_step !== nothing
                gam_d = st.melt_gamma_step::Vector{Float64}
                @inbounds for i in eachindex(dep_new)
                    dep_new[i] += dt * gam_d[i]
                end
                sq_dep_c = sq_next_ale === nothing ? sq : sq_next_ale
                _enforce_hanging_c0_bounded!(dep_new, sq_dep_c, semquad_constraints(sq_dep_c, qt), 0.0, 1.0)
            end
            st.melt_depletion_prev = dep_old
            st.melt_depletion = dep_new
        end
        if st.volatile !== nothing
            X_old = st.volatile::Vector{Float64}
            X_cur = X_old
            X_prev = st.volatile_prev::Vector{Float64}
            nsub = tp_m.substeps
            dt_sub = dt / nsub
            use_sub_v = (sq_next_ale !== nothing && !(sq.geom isa CartesianBox) &&
                         !(sq_next_ale.geom isa CartesianBox))
            # Compute current-step effective equilibrium volatile velocity
            # `u_eff = (phi*u_f + (1 - phi)*D*u_s) / (phi + (1 - phi)*D)` so
            # two-mesh ALE BDF2 uses `u_eff_prev` rather than solid `u_s` (`V6-P1-16`).
            phi_v = st.porosity::Vector{Float64}
            uxf_v = st.ux_f::Vector{Float64}
            uzf_v = st.uz_f::Vector{Float64}
            Df_v = tp_m.volatile_D
            N_v = sq.N
            ux_veff = Vector{Float64}(undef, N_v)
            uz_veff = Vector{Float64}(undef, N_v)
            @inbounds for i in 1:N_v
                ph = clamp(phi_v[i], 0.0, 1.0)
                wm = ph
                ws = (1.0 - ph) * Df_v
                inv_d = 1.0 / (wm + ws)
                ux_veff[i] = (wm * uxf_v[i] + ws * ux[i]) * inv_d
                uz_veff[i] = (wm * uzf_v[i] + ws * uz[i]) * inv_d
            end
            ux_veff_prev = st.ux_vol_prev_ale !== nothing ? st.ux_vol_prev_ale : ux_veff
            uz_veff_prev = st.uz_vol_prev_ale !== nothing ? st.uz_vol_prev_ale : uz_veff
            sq_vc = sq
            sq_vp = st.sq_prev_ale
            tmp_vstamps = UInt64[]
            for k in 1:nsub
                dt_p_k = k == 1 ? st.dt_prev : dt_sub
                sq_vn = if !use_sub_v
                    nothing
                elseif k == nsub
                    sq_next_ale
                else
                    gk = _fs_blend_geom(sq.geom, (sq_next_ale::SemQuad).geom, k / nsub)
                    push!(tmp_vstamps, gk.stamp)
                    make_semquad(qt, st.p; geom=gk)
                end
                local uxm_v_arg::Any = (use_sub_v && nsub > 1) ? nothing : ux_mesh_step
                local uzm_v_arg::Any = (use_sub_v && nsub > 1) ? nothing : uz_mesh_step
                local sq_vn_arg::Any = sq_vn
                local sq_vp_arg::Any = sq_vp
                X_next = solve_semquad_volatile_step(
                    sq_vc, qt, X_cur, X_prev, phi_v,
                    ux, uz, uxf_v, uzf_v,
                    dt_sub, dt_p_k, (st.step == 0 && k == 1);
                    D_part=Df_v, scheme=tp_m.porosity_scheme,
                    ev=tp_m.volatile_ev, ev_cmax=tp_m.porosity_ev_cmax,
                    kappa=tp_m.volatile_kappa,
                    advection=tp_m.porosity_advection,
                    ux_mesh=uxm_v_arg,
                    uz_mesh=uzm_v_arg,
                    rho_fun=rho_tr,
                    sq_next=sq_vn_arg, sq_prev=sq_vp_arg,
                    ux_prev=(k == 1 ? ux_veff_prev : ux_veff),
                    uz_prev=(k == 1 ? uz_veff_prev : uz_veff),
                    sq_u=st.sq)
                X_prev = X_cur
                X_cur = X_next
                if use_sub_v && sq_vn !== nothing
                    sq_vp = sq_vc
                    sq_vc = sq_vn
                end
            end
            for stmp in tmp_vstamps
                evict_geometry_cache!(stmp; ctx=cfg.run_ctx)
            end
            st.ux_vol_prev_ale = ux_veff
            st.uz_vol_prev_ale = uz_veff
            st.volatile_prev = X_old
            st.volatile = X_cur
        end
    end
    return ss_next_ale, dg_ale_done
end

@noinline function _driver_project_comp_fields!(cfg::_SimConfig, st::_SimLoopState)
    if st.swarm !== nothing
        st.comp_fields = [project_tracers_to_semquad(st.swarm, st.sq, st.qt;
                                                     field=m,
                                                     method=cfg.tracer_projection,
                                                     clamp_bounds=cfg.tracer_clamp,
                                                     nthreads=cfg.tracer_threads)
                          for m in 1:size(st.swarm.C, 1)]
        if cfg.tracer_history_weak
            st.chi = project_tracer_property_to_semquad(st.swarm, st.swarm.chi,
                                                        st.sq, st.qt;
                                                        method=cfg.tracer_projection,
                                                        clamp_bounds=(0.0, 1.0),
                                                        nthreads=cfg.tracer_threads)
            st.chi_prev = copy(st.chi)
            st.chi_iter = copy(st.chi)
        end
        if cfg.tracer_history_stress
            st.txx = project_tracer_property_to_semquad(st.swarm, st.swarm.txx,
                                                        st.sq, st.qt;
                                                        method=cfg.tracer_projection,
                                                        nthreads=cfg.tracer_threads)
            st.tyy = project_tracer_property_to_semquad(st.swarm, st.swarm.tyy,
                                                        st.sq, st.qt;
                                                        method=cfg.tracer_projection,
                                                        nthreads=cfg.tracer_threads)
            st.txy = project_tracer_property_to_semquad(st.swarm, st.swarm.txy,
                                                        st.sq, st.qt;
                                                        method=cfg.tracer_projection,
                                                        nthreads=cfg.tracer_threads)
        end
    elseif st.dg_vec !== nothing
        st.comp_fields = [dg_to_semquad(f, st.sq, st.qt; clamp_bounds=f.bounds)
                          for f in st.dg_vec]
    end
    return nothing
end

@noinline function _driver_refresh_mm_pr!(cfg::_SimConfig, st::_SimLoopState)
    cfg.has_mm || return nothing
    pr_t = cfg.has_tdep ? _bind_params_time(cfg.pr, st.t) : cfg.pr
    cfg.cc_active && (pr_t = _copy_params(pr_t; Twall_bot=st.T_cmb_cur))
    st.pr_step = _step_pr_with_mm(cfg, st, pr_t, Set(st.sq.leaves))
    return nothing
end

@noinline function _driver_amr_and_project!(
        cfg::_SimConfig, st::_SimLoopState, cur_geom::G,
        tprof; already_projected::Bool=false) where {G<:AbstractGeometry}
    if cfg.amr_every > 0 && st.step % cfg.amr_every == 0
        # Stage T3 (V2-P1-16): project advected tracers/DG onto the current
        # post-ALE `st.sq` and refresh `st.pr_step` BEFORE `_amr_step!` so the
        # AMR indicator sees the current-step composition/weakening fields and
        # never dereferences evicted pre-ALE geometry closures.
        if !already_projected
            _driver_project_comp_fields!(cfg, st)
            _driver_refresh_mm_pr!(cfg, st)
        end
        sq_pre_amr_all = st.sq
        sq_pre_amr = (st.dg_vec !== nothing || st.comp_ev_active || cfg.tp_active) ? st.sq : nothing
        amr = _amr_step!(st.ss, st.qt, st.theta, st.theta_prev;
                         diag=st.diag, sq=st.sq,
                         refine_frac=cfg.refine_frac,
                         coarsen_frac=cfg.coarsen_frac,
                         amr_passes=cfg.amr_passes,
                         max_level=cfg.max_level,
                         max_leaves=cfg.max_leaves,
                         wall_min_level=cfg.wall_min_level,
                         wall_strip=cfg.wall_strip,
                         symmetry=cfg.symmetry,
                         transfer_mode=cfg.transfer_mode,
                         hotspot_weight=cfg.hotspot_weight,
                         hotspot_frac=cfg.hotspot_frac,
                         hotspot_min_level=cfg.hotspot_min_level,
                         hotspot_mode=cfg.hotspot_mode,
                         hotspot_zmin=cfg.hotspot_zmin,
                         zero_side_eta=cfg.zero_side_eta,
                         side_strip=cfg.side_strip,
                         top_wall_level=cfg.top_wall_level,
                         top_wall_frac=cfg.top_wall_frac,
                         amr_hysteresis=cfg.amr_hysteresis,
                         amr_coarsen_gate=cfg.amr_coarsen_gate,
                         amr_cap_aware=cfg.amr_cap_aware,
                         amr_cooldown=st.cooldown_state,
                         amr_indicator=cfg.amr_indicator, ux=st.ux, uz=st.uz,
                         amr_weights=cfg.amr_weights,
                         comp_fields=st.comp_fields, dg_fields=st.dg_vec,
                         pr=st.pr_step, pv=st.pv, phases=cfg.phases,
                         material_model=cfg.material_model,
                         fs_top=(cfg.fs_active && cfg.fs_top),
                         fs_bot=(cfg.fs_active && cfg.fs_bot),
                         chi=st.chi, chi_prev=st.chi_prev, chi_iter=st.chi_iter,
                         txx=st.txx, tyy=st.tyy, txy=st.txy,
                         txx_prev=st.txx_prev, tyy_prev=st.tyy_prev, txy_prev=st.txy_prev,
                         weak=cfg.weak, stress=(cfg.stress && !cfg.tracer_history_stress),
                         grain_size=st.grain_d, grain_size_prev=st.grain_d_prev,
                         grain_min=cfg.pr.grain_min, grain_max=cfg.pr.grain_max,
                         linear=cfg.linear,
                         zero_walls=cfg.zero_walls_theta,
                         tprof=tprof, profile_steps=cfg.profile_steps,
                         verbose=cfg.verbose)
        st.ss = amr.ss
        st.theta = amr.theta
        st.theta_prev = amr.theta_prev
        st.sq = amr.sq
        # Only invalidate 3-mesh BDF2 history when AMR actually mutated the
        # quadtree topology (`V3-P1-04`); no-op cycles preserve 2nd-order BDF2.
        if st.sq_prev_ale !== nothing &&
           (amr.sq.N != sq_pre_amr_all.N || amr.sq.leaves != sq_pre_amr_all.leaves)
            prev_stmp = st.sq_prev_ale.geom.stamp
            prev_stmp != cur_geom.stamp &&
                evict_geometry_cache!(prev_stmp; ctx=cfg.run_ctx)
            st.sq_prev_ale = nothing
            st.ux_prev_ale = nothing
            st.uz_prev_ale = nothing
            st.ux_vol_prev_ale = nothing
            st.uz_vol_prev_ale = nothing
        end
        if !cfg.zero_walls_theta
            sq_n = st.sq
            pr_s = st.pr_step
            for gid in 1:sq_n.N
                x = sq_n.coords[gid][1]
                y = sq_n.coords[gid][2]
                h = cur_geom isa CartesianBox ? y : height(cur_geom, x, y)
                if h <= 1.0e-14 && pr_s.bot_thermal === :fixed
                    st.theta[gid] = pr_s.Twall_bot - semquad_base_T(pr_s, cur_geom, x, y)
                elseif h >= 1.0 - 1.0e-14 && pr_s.top_thermal === :fixed
                    st.theta[gid] = pr_s.Twall_top - semquad_base_T(pr_s, cur_geom, x, y)
                end
            end
        end
        st.chi = amr.chi
        st.chi_prev = amr.chi_prev
        st.chi_iter = amr.chi_iter
        st.txx = amr.txx
        st.tyy = amr.tyy
        st.txy = amr.txy
        st.txx_prev = amr.txx_prev
        st.tyy_prev = amr.tyy_prev
        st.txy_prev = amr.txy_prev
        st.grain_d = amr.grain_size
        st.grain_d_prev = amr.grain_size_prev
        if cfg.tp_active
            tp_m_a = cfg.tp_model::TwoPhaseModel
            cons_tp = semquad_constraints(st.sq, st.qt)
            st.porosity = transfer_semquad(sq_pre_amr, st.porosity, st.sq;
                                           mode=cfg.transfer_mode,
                                           zero_walls=false, qt_new=st.qt)
            st.porosity_prev = transfer_semquad(sq_pre_amr, st.porosity_prev, st.sq;
                                                mode=cfg.transfer_mode,
                                                zero_walls=false, qt_new=st.qt)
            if tp_m_a.porosity_clamp !== nothing
                lo_p, hi_p = tp_m_a.porosity_clamp
                _enforce_hanging_c0_bounded!(st.porosity, st.sq, cons_tp,
                                             Float64(lo_p), Float64(hi_p))
                _enforce_hanging_c0_bounded!(st.porosity_prev, st.sq, cons_tp,
                                             Float64(lo_p), Float64(hi_p))
            end
            st.porosity_iter = copy(st.porosity)
            if st.volatile !== nothing
                st.volatile = transfer_semquad(sq_pre_amr, st.volatile, st.sq;
                                               mode=cfg.transfer_mode,
                                               zero_walls=false, qt_new=st.qt)
                st.volatile_prev = transfer_semquad(sq_pre_amr, st.volatile_prev, st.sq;
                                                    mode=cfg.transfer_mode,
                                                    zero_walls=false, qt_new=st.qt)
                _enforce_hanging_c0_bounded!(st.volatile, st.sq, cons_tp, 0.0, Inf)
                _enforce_hanging_c0_bounded!(st.volatile_prev, st.sq, cons_tp, 0.0, Inf)
            end
            if st.melt_depletion !== nothing
                st.melt_depletion = transfer_semquad(sq_pre_amr, st.melt_depletion, st.sq;
                                                     mode=cfg.transfer_mode,
                                                     zero_walls=false, qt_new=st.qt)
                st.melt_depletion_prev = transfer_semquad(sq_pre_amr, st.melt_depletion_prev, st.sq;
                                                          mode=cfg.transfer_mode,
                                                          zero_walls=false, qt_new=st.qt)
                _enforce_hanging_c0_bounded!(st.melt_depletion, st.sq, cons_tp, 0.0, 1.0)
                _enforce_hanging_c0_bounded!(st.melt_depletion_prev, st.sq, cons_tp, 0.0, 1.0)
            end
            st.ux_f = zeros(Float64, st.sq.N)
            st.uz_f = zeros(Float64, st.sq.N)
            np_tp_a = tp_m_a.mode === :coupled ? _ss_pN(st.ss) : st.sq.N
            st.p_c = zeros(Float64, np_tp_a)
            st.p_f = zeros(Float64, np_tp_a)
        end
        st.ux = amr.ux
        st.uz = amr.uz
        st.pv = amr.pv
        st.edot_field = amr.edot_field
        st.ev_field = amr.ev_field
        st.velocity_stale = amr.velocity_stale
        if st.swarm !== nothing
            relocate_tracers!(st.swarm, st.sq; nthreads=cfg.tracer_threads)
            if cfg.tracer_min_per_leaf > 0 || cfg.tracer_max_per_leaf > 0
                control_tracer_population!(st.swarm, st.sq;
                                           min_per_leaf=cfg.tracer_min_per_leaf,
                                           max_per_leaf=cfg.tracer_max_per_leaf,
                                           seed=42 + st.step)
            end
        elseif st.dg_vec !== nothing
            rho_amr = _driver_ala_rho_fun(st.pr_step, cur_geom, cfg.mass_form)
            for m in eachindex(st.dg_vec)
                st.dg_vec[m] = transfer_dg_field(st.dg_vec[m], sq_pre_amr, st.sq,
                                                 st.qt; limit=cfg.dg_limit,
                                                 rho_fun=rho_amr)
            end
        elseif st.comp_ev_active
            cons_ev = cfg.comp_ev_clamp !== nothing ? semquad_constraints(st.sq, st.qt) : nothing
            for m in eachindex(st.comp_fields)
                st.comp_fields[m] = transfer_semquad(sq_pre_amr, st.comp_fields[m],
                                                     st.sq;
                                                     mode=cfg.transfer_mode,
                                                     zero_walls=false, qt_new=st.qt)
                st.comp_ev_prev[m] = transfer_semquad(sq_pre_amr, st.comp_ev_prev[m],
                                                      st.sq;
                                                      mode=cfg.transfer_mode,
                                                      zero_walls=false, qt_new=st.qt)
                if cfg.comp_ev_clamp !== nothing
                    lo_e, hi_e = cfg.comp_ev_clamp
                    _enforce_hanging_c0_bounded!(st.comp_fields[m], st.sq, cons_ev,
                                                 Float64(lo_e), Float64(hi_e))
                    _enforce_hanging_c0_bounded!(st.comp_ev_prev[m], st.sq, cons_ev,
                                                 Float64(lo_e), Float64(hi_e))
                end
            end
        end
        _driver_project_comp_fields!(cfg, st)
        _driver_refresh_mm_pr!(cfg, st)
        return nothing
    end
    already_projected || _driver_project_comp_fields!(cfg, st)
    return nothing
end

@noinline function _driver_save_checkpoint(cfg::_SimConfig, st::_SimLoopState,
                                           run_config::Dict{String,Any};
                                           velocity_stale::Union{Nothing,Bool}=nothing)
    fs_out = st.fs_geom_ref === nothing ? nothing : st.cur_geom
    fs_prev_out = (st.fs_geom_ref === nothing || st.sq_prev_ale === nothing) ?
                  nothing : st.sq_prev_ale.geom
    vs_flag = velocity_stale === nothing ? false : velocity_stale
    save_semquad_state(cfg.checkpoint_path, st.qt, st.theta, st.theta_prev,
                       st.ux, st.uz, st.pv;
                       t=st.t, dt=st.dt, dt_prev=st.dt_prev,
                       step=st.step, p=st.p,
                       config=run_config, meta=cfg.checkpoint_meta,
                       ev=st.ev_field, weak=st.chi, weak_prev=st.chi_prev,
                       txx=st.txx, tyy=st.tyy, txy=st.txy,
                       txx_prev=st.txx_prev, tyy_prev=st.tyy_prev, txy_prev=st.txy_prev,
                       tracers=st.swarm,
                       free_surface=fs_out,
                       free_surface_prev=fs_prev_out,
                       ux_prev_ale=(fs_prev_out === nothing ? nothing : st.ux_prev_ale),
                       uz_prev_ale=(fs_prev_out === nothing ? nothing : st.uz_prev_ale),
                       dg_fields=st.dg_vec,
                       comp_ev=(st.comp_ev_active ? st.comp_fields : nothing),
                       comp_ev_prev=st.comp_ev_prev,
                       grain_size=st.grain_d,
                       grain_size_prev=st.grain_d_prev,
                       T_cmb=(cfg.cc_active ? st.T_cmb_cur : nothing),
                       q_cmb_prev=(cfg.cc_active ? st.q_cmb_prev : nothing),
                       melt_extracted=(cfg.melt_active ? st.melt_extracted_total : nothing),
                       porosity=st.porosity, porosity_prev=st.porosity_prev,
                       volatile=st.volatile, volatile_prev=st.volatile_prev,
                       melt_depletion=st.melt_depletion,
                       melt_depletion_prev=st.melt_depletion_prev,
                       cooldown=st.cooldown_state,
                       velocity_stale=vs_flag)
    return nothing
end

@noinline function _driver_finalize_simulation(
        cfg::_SimConfig, st::_SimLoopState, cur_geom::G,
        run_config::Dict{String,Any}) where {G<:AbstractGeometry}
    pr = cfg.pr
    final_velocity_stale = st.velocity_stale
    if st.velocity_stale && st.step > 0
        _driver_solve_flow!(cfg, st, cur_geom;
                            stokes_scaling=cfg.stokes_scaling, t_eval=st.t)
        snapshot!(st.diag)
    end
    if pr.eta_ref != 1.0 && st.eta_ref_reported && st.eta_probe !== nothing
        stats = _eta_ref_field_stats(st.sq, st.qt, st.eta_probe, pr)
        @info _eta_ref_message(pr, stats, st.step, st.t, true, cfg.eta_ref_scale)
    end
    if !isempty(cfg.checkpoint_path) && st.step > 0
        _driver_save_checkpoint(cfg, st, run_config;
                                velocity_stale=final_velocity_stale)
    end
    if cfg.stress && cfg.regime_report && st.regime_last !== nothing
        @info _maxwell_regime_message(st.regime_last, st.step, st.t, st.dt,
                                      st.regime_G_last, true)
    end
    if cfg.stress && cfg.corotation_guard && st.corot_band_steps > 0
        @info _corotation_band_report(st.corot_band_steps,
                                      st.corot_band.two_w_dt,
                                      st.corot_band.two_taum_w,
                                      st.corot_band.resolved_rotation,
                                      st.corot_band_warned)
    end
    avg = st.avg_n > 0 ? (n=st.avg_n, t_start=cfg.tavg_start,
                          Nu_top=st.avg_sut / st.avg_n,
                          Nu_bot=st.avg_sub / st.avg_n,
                          Vrms=st.avg_sv / st.avg_n,
                          meanT=st.avg_st / st.avg_n,
                          Nu_top_std=sqrt(max(st.avg_sut2 / st.avg_n - (st.avg_sut / st.avg_n)^2, 0.0)),
                          Nu_bot_std=sqrt(max(st.avg_sub2 / st.avg_n - (st.avg_sub / st.avg_n)^2, 0.0)),
                          Vrms_std=sqrt(max(st.avg_sv2 / st.avg_n - (st.avg_sv / st.avg_n)^2, 0.0)),
                          meanT_std=sqrt(max(st.avg_st2 / st.avg_n - (st.avg_st / st.avg_n)^2, 0.0))) : nothing
    hist_extra = String[]
    semquad_latent_active(pr, cfg.phases) && push!(hist_extra, "closure_nolatent")
    cfg.nu_cbf && append!(hist_extra, ["Nu_cbf_top", "Nu_cbf_bot"])
    cfg.extdiag && push!(hist_extra, "resid_A")
    return (theta=st.theta, t=st.t, steps=st.step, history=st.hist,
            history_extra=hist_extra,
            qt=st.qt, ss=st.ss,
            ux=st.ux, uz=st.uz, pv=st.pv, avg=avg,
            weak=(cfg.weak || cfg.tracer_history_weak),
            chi=st.chi, chi_prev=st.chi_prev,
            txx=st.txx, tyy=st.tyy, txy=st.txy,
            cooldown=st.cooldown_state,
            tracers=st.swarm, comp=st.comp_fields,
            geom=st.cur_geom,
            dg_fields=st.dg_vec,
            grain_size=st.grain_d,
            T_cmb=(cfg.cc_active ? st.T_cmb_cur : nothing),
            T_cmb_history=st.T_cmb_hist,
            melt_extracted=st.melt_extracted_total,
            porosity=st.porosity,
            volatile=st.volatile,
            ux_f=st.ux_f, uz_f=st.uz_f,
            p_c=st.p_c, p_f=st.p_f)
end
