# Per-step Stokes flow solve (`_driver_solve_flow!`) and Stokes failure
# diagnostics (`_report_stokes_failure`) hoisted out of `_run_semquad_simulation`.
# Every quadrature closure extracts immutable concrete locals so no `Core.Box`
# ever forms over mutable loop state (`V3-BUG-017`).

# Concrete top-level two-phase helpers.  Typing `eta_fun::Function`,
# `fx::Function`, `fz::Function` behind `@noinline` prevents Julia from
# union-splitting `_driver_solve_flow!`'s 30-kwarg `solve_semquad_stokes_var`
# call across two-phase closures (dropped cold JIT from 113.6s -> ~10s, V4-BUG-011).
@noinline function _tp_buoyancy_closures(cur_geom::AbstractGeometry, sq::SemQuad,
                                         phi_vec::Vector{Float64}, dr_m::Float64,
                                         fx::Function, fz::Function,
                                         leaves::Set{NTuple{3,Int}})
    if dr_m == 0.0
        z2 = (x, y) -> 0.0
        return fx, fz, z2, z2
    end
    if cur_geom isa CartesianBox || cur_geom isa FreeSurfaceBox
        fz_tp = (x, y) -> fz(x, y) + dr_m * clamp(_semquad_eval_at(sq, phi_vec, x, y, leaves), 0.0, 1.0)
        return fx, fz_tp, (x, y) -> 0.0, (x, y) -> dr_m
    end
    fx_tp = (x, y) -> begin
        gx_u, _ = gravity(cur_geom, x, y)
        fx(x, y) - dr_m * gx_u * clamp(_semquad_eval_at(sq, phi_vec, x, y, leaves), 0.0, 1.0)
    end
    fz_tp = (x, y) -> begin
        _, gy_u = gravity(cur_geom, x, y)
        fz(x, y) - dr_m * gy_u * clamp(_semquad_eval_at(sq, phi_vec, x, y, leaves), 0.0, 1.0)
    end
    rf_gx = (x, y) -> -dr_m * gravity(cur_geom, x, y)[1]
    rf_gy = (x, y) -> -dr_m * gravity(cur_geom, x, y)[2]
    return fx_tp, fz_tp, rf_gx, rf_gy
end

@noinline function _driver_tp_flow_entry!(cfg::_SimConfig, st::_SimLoopState,
                                          cur_geom::AbstractGeometry,
                                          pr_loc::Params, eta_in::Function,
                                          fx_in::Function, fz_in::Function,
                                          elastic_stress::Union{Nothing,NTuple{3,Vector{Float64}}},
                                          K_fs::Union{Nothing,SparseMatrixCSC{Float64,Int}},
                                          eff_wall_tn::NTuple{4,Any},
                                          stokes_scaling::Symbol, t_eval::Float64,
                                          leaves::Set{NTuple{3,Int}})
    tp_m = cfg.tp_model::TwoPhaseModel
    sq = st.sq
    phi_flow = (cfg.maxpic > 1 && st.porosity_iter !== nothing) ?
               (0.5 .* (st.porosity .+ st.porosity_iter)) : (st.porosity::Vector{Float64})
    eta_use::Function = eta_in
    fx_tp, fz_tp, rf_gx, rf_gy = _tp_buoyancy_closures(
        cur_geom, sq, phi_flow, tp_m.drho_melt, fx_in, fz_in, leaves)
    if tp_m.mode === :coupled
        cb_c = compress_block_fun(st.ss, st.qt, pr_loc)
        cb_f = (cb_c !== nothing && st.ss.sp isa SemDGP) ?
               compress_block_fun(SemStokes(st.ss.p, st.ss.q, sq,
                                            _make_semquad_space(st.qt, st.ss.q; geom=sq.geom)),
                                  st.qt, pr_loc) : nothing
        mg_thr_opt = cfg.mg_threads_explicit ? cfg.mg_threads : nothing
        so = _TwoPhaseStokesOpts(
            t_eval, elastic_stress, K_fs,
            pr_loc.bc, pr_loc.wall_bc, pr_loc.wall_u, pr_loc.wall_un,
            pr_loc.wall_t, eff_wall_tn, pr_loc.deviatoric,
            mass_rho_fun(pr_loc), cfg.mass_form, mass_drho_fun(pr_loc),
            pr_loc.rho_multiplier, cb_c, cb_f,
            stokes_scaling, cfg.stokes_tol, cfg.stokes_tol,
            cfg.assemble_threads)
        mo = _TwoPhaseMGOpts(
            1, cfg.mg_tol, cfg.mg_smoother, :auto, 1, nothing, 0,
            cfg.mg_smoothing, 2, 2, cfg.mg_omega,
            cfg.mg_operator === nothing ? :matrixfree : cfg.mg_operator,
            cfg.mg_vel_solver, 1.0e-1, 10, 100, 500,
            mg_thr_opt === nothing ? 1 : mg_thr_opt, :constrained)
        tps = _solve_semquad_two_phase_stokes_core(
            st.ss, st.qt, eta_use, fx_tp, fz_tp, phi_flow,
            tp_m.k0, tp_m.n_perm, tp_m.eta_f, tp_m.eta_s,
            tp_m.xi_fun, tp_m.phi_min, rf_gx, rf_gy, 0.0,
            tp_m.pc_dirichlet_walls, tp_m.pf_dirichlet_walls,
            cfg.linear, mg_thr_opt, so, mo)
        st.ux_f = tps.ux_f
        st.uz_f = tps.uz_f
        st.p_c = tps.p_c
        st.p_f = tps.p_f
        return vcat(tps.ux_s, tps.uz_s), tps.p_t, eta_use
    end
    z2 = (x, y) -> 0.0
    u, pp, _, _, _ = solve_semquad_stokes_var(
        st.ss, st.qt, eta_use, fx_tp, fz_tp, z2, z2;
        mass_rho=mass_rho_fun(pr_loc),
        mass_form=cfg.mass_form,
        mass_drho=mass_drho_fun(pr_loc),
        mass_rho_mult=pr_loc.rho_multiplier,
        compress_block=compress_block_fun(st.ss, st.qt, pr_loc),
        deviatoric=pr_loc.deviatoric,
        elastic_stress=elastic_stress,
        K_extra=K_fs,
        bc=pr_loc.bc, linear=cfg.linear,
        wall_bc=pr_loc.wall_bc, wall_u=pr_loc.wall_u,
        wall_un=pr_loc.wall_un, wall_t=pr_loc.wall_t,
        wall_tn=eff_wall_tn,
        stokes_scaling=stokes_scaling,
        auto_fallback_tol=cfg.stokes_tol,
        stokes_accept_tol=cfg.stokes_tol,
        schur_maxiter=cfg.schur_maxiter,
        schur_precond=cfg.schur_precond,
        mg_operator=cfg.mg_operator,
        mg_vel_solver=cfg.mg_vel_solver,
        mg_smoother=cfg.mg_smoother,
        mg_smoothing=cfg.mg_smoothing,
        mg_omega=cfg.mg_omega,
        mg_pressure_eta_tol=cfg.mg_pressure_eta_tol,
        mg_threads=(cfg.mg_threads_explicit ? cfg.mg_threads : nothing),
        assemble_threads=cfg.assemble_threads,
        mg_tol=cfg.mg_tol)
    p_su = _tp_interp_p_to_su(st.ss, pp; qt=st.qt)
    dcs = solve_semquad_darcy_compaction(
        sq, st.qt, u[1:sq.N], u[(sq.N + 1):end], p_su, phi_flow;
        k0=tp_m.k0, n_perm=tp_m.n_perm,
        eta_f=tp_m.eta_f, eta_s=tp_m.eta_s,
        xi_fun=tp_m.xi_fun, phi_min=tp_m.phi_min,
        rho_f_gx=rf_gx, rho_f_gy=rf_gy, gamma_src=0.0,
        pc_dirichlet_walls=tp_m.pc_dirichlet_walls,
        pf_dirichlet_walls=tp_m.pf_dirichlet_walls,
        mass_rho=mass_rho_fun(pr_loc),
        mass_form=cfg.mass_form,
        mass_rho_mult=pr_loc.rho_multiplier)
    st.ux_f = dcs.ux_f
    st.uz_f = dcs.uz_f
    st.p_c = dcs.p_c
    st.p_f = dcs.p_f
    return u, pp, eta_use
end

function _comp_buoy_bounds(cfg::_SimConfig, st::_SimLoopState,
                           cf_b::Union{Nothing,Vector{Vector{Float64}}}, nf::Int)
    lo = Vector{Float64}(undef, nf)
    hi = Vector{Float64}(undef, nf)
    (nf == 0 || cf_b === nothing) && return lo, hi
    @inbounds for m in 1:nf
        if st.swarm !== nothing
            if cfg.tracer_clamp !== nothing
                lo[m] = Float64(cfg.tracer_clamp[1])
                hi[m] = Float64(cfg.tracer_clamp[2])
            else
                lo[m], hi[m] = extrema(cf_b[m])
            end
        elseif st.dg_vec !== nothing && m <= length(st.dg_vec)
            b = st.dg_vec[m].bounds
            lo[m] = Float64(b[1]); hi[m] = Float64(b[2])
        elseif st.comp_ev_active
            if cfg.comp_ev_clamp !== nothing
                lo[m] = Float64(cfg.comp_ev_clamp[1])
                hi[m] = Float64(cfg.comp_ev_clamp[2])
            else
                lo[m], hi[m] = extrema(cf_b[m])
            end
        else
            lo[m], hi[m] = extrema(cf_b[m])
        end
    end
    return lo, hi
end

@noinline function _make_composite_yield_eta(
        sq::SemQuad, ss::SemStokes, cur_geom::AbstractGeometry,
        pr_loc::Params, th::Vector{Float64}, ux::Vector{Float64}, uz::Vector{Float64},
        pv::Vector{Float64}, ed_fld::Union{Nothing,Vector{Float64}},
        chi_cy::Union{Nothing,Vector{Float64}}, gd_cy::Union{Nothing,Vector{Float64}},
        leaves::Set{NTuple{3,Int}}, pic_diag_cy::Bool, rctx_cy)
    inv_d0_cy = 1.0 / pr_loc.grain_d0
    is_box = cur_geom isa CartesianBox
    return (x, y) -> begin
        h = is_box ? y : height(cur_geom, x, y)
        T = (is_box ? semquad_base_T(pr_loc, y) : semquad_base_T(pr_loc, cur_geom, x, y)) +
            _semquad_eval_at(sq, th, x, y, leaves)
        ed = ed_fld === nothing ?
             semquad_strain_rate_at(sq, ux, uz, x, y, leaves) :
             _semquad_eval_at(sq, ed_fld, x, y, leaves)
        pq = _ss_eval_p(ss, pv, x, y, leaves) * pr_loc.eta_ref
        chiv = chi_cy === nothing ? 0.0 :
               _semquad_eval_at(sq, chi_cy, x, y, leaves)
        dr = gd_cy === nothing ? 1.0 :
             clamp(_semquad_eval_at(sq, gd_cy, x, y, leaves),
                   pr_loc.grain_min, pr_loc.grain_max) * inv_d0_cy
        e, cl = _visco_plastic_eta_clipped(T, h, ed, pq, chiv, pr_loc; d_ratio=dr)
        pic_diag_cy && _count_eta_clamp(cl, rctx_cy)
        e
    end
end

@noinline function _driver_solve_flow!(cfg::_SimConfig, st::_SimLoopState,
                                       cur_geom::G;
                                       stokes_scaling::Symbol=:none,
                                       t_eval::Float64=st.t) where {G<:AbstractGeometry}
    pr = cfg.pr
    pr_loc = cfg.has_tdep ? _bind_params_time(pr, t_eval) : pr
    cfg.cc_active && (pr_loc = _copy_params(pr_loc; Twall_bot=st.T_cmb_cur))
    qt = st.qt
    ss = st.ss
    sq = st.sq
    ux = st.ux
    uz = st.uz
    pv = st.pv
    dt_loc = st.dt
    leaves = Set(sq.leaves)
    th = st.theta
    Tfun = (x, y) -> _semquad_eval_at(sq, th, x, y, leaves)
    local eta_fun
    elastic_stress = nothing
    G_fun_loc = cfg.has_G_fun ? _step_G_fun(cfg, st, leaves) : nothing
    tp_alpha_loc = cfg.tp_active ? (cfg.tp_model::TwoPhaseModel).alpha_melt : 0.0
    tp_phi_flow = (cfg.tp_active && tp_alpha_loc > 0.0) ?
                  ((cfg.maxpic > 1 && st.porosity_iter !== nothing) ?
                   (0.5 .* (st.porosity .+ st.porosity_iter)) : (st.porosity::Vector{Float64})) :
                  nothing
    if cfg.vep_rm_active
        has_melt_v = cfg.melt_active && (cfg.melt_model::KatzMeltingModel).alpha_melt > 0.0 &&
                     st.comp_fields !== nothing
        eta_visc = _vep_pure_viscous_fn(sq, pr_loc, cur_geom, th, ux, uz,
                                        cfg.material_model, st.comp_fields,
                                        cfg.mm_nmat, st.grain_d,
                                        st.comp_eta_active, st.log_deta_C_vec,
                                        leaves;
                                        melt_model=has_melt_v ? cfg.melt_model : nothing,
                                        melt_phi=has_melt_v ? st.comp_fields[st.melt_idx_phi] : nothing,
                                        tp_alpha_melt=tp_alpha_loc,
                                        tp_phi=tp_phi_flow)
        st.eta_base_probe = eta_visc
        G_use = G_fun_loc !== nothing ? G_fun_loc : pr_loc.shear_modulus
        eta_fun, elastic_stress = _ss_vep_flow_closures(
            sq, ss, pr_loc, cur_geom, ux, uz, pv, st.chi_iter,
            st.txx, st.tyy, st.txy, dt_loc, eta_visc, G_use,
            cfg.material_model, st.comp_fields, cfg.mm_nmat, leaves)
    else
        if cfg.has_mm
            mm_loc = cfg.material_model
            cf_mm = st.comp_fields
            nm_mm = cfg.mm_nmat
            chi_mm = st.chi_iter
            gd_mm = st.grain_d
            inv_d0_mm = 1.0 / pr_loc.grain_d0
            if cfg.pic_eta_relax < 1.0
                ed_new = semquad_strain_rate_field(sq, ux, uz)
                st.edot_field = st.edot_field === nothing ? ed_new :
                                blend_field(st.edot_field, ed_new, cfg.pic_eta_relax)
            end
            ed_fld_mm = cfg.pic_eta_relax < 1.0 ? st.edot_field : nothing
            eta_fun = (x, y) -> begin
                local T, h
                if cur_geom isa CartesianBox
                    T = semquad_base_T(pr_loc, y) + _semquad_eval_at(sq, th, x, y, leaves)
                    h = y
                else
                    T = semquad_base_T(pr_loc, cur_geom, x, y) +
                        _semquad_eval_at(sq, th, x, y, leaves)
                    h = height(cur_geom, x, y)
                end
                ed = ed_fld_mm === nothing ?
                     semquad_strain_rate_at(sq, ux, uz, x, y, leaves) :
                     _semquad_eval_at(sq, ed_fld_mm, x, y, leaves)
                pq = _ss_eval_p(ss, pv, x, y, leaves) * pr_loc.eta_ref
                chiv = chi_mm === nothing ? 0.0 :
                       _semquad_eval_at(sq, chi_mm, x, y, leaves)
                dr = gd_mm === nothing ? 1.0 :
                     clamp(_semquad_eval_at(sq, gd_mm, x, y, leaves), pr_loc.grain_min, pr_loc.grain_max) * inv_d0_mm
                w = _eval_mm_weights(sq, cf_mm, x, y, leaves, nm_mm)
                material_mix_eta(mm_loc, w, T, h, ed, pq, chiv; d_ratio=dr)
            end
        elseif cfg.tosi
            if cfg.pic_eta_relax >= 1.0
                eta_fun = (x, y) -> begin
                    local T, h
                    if cur_geom isa CartesianBox
                        T = semquad_base_T(pr_loc, y) +
                            _semquad_eval_at(sq, th, x, y, leaves)
                        h = y
                    else
                        T = semquad_base_T(pr_loc, cur_geom, x, y) +
                            _semquad_eval_at(sq, th, x, y, leaves)
                        h = height(cur_geom, x, y)
                    end
                    ed = semquad_strain_rate_at(sq, ux, uz, x, y, leaves)
                    semquad_eta_tosi(T, ed, h, pr_loc.tosi)[1]
                end
            else
                ed_new = semquad_strain_rate_field(sq, ux, uz)
                st.edot_field = st.edot_field === nothing ? ed_new :
                                blend_field(st.edot_field, ed_new, cfg.pic_eta_relax)
                ed_fld_t = st.edot_field
                eta_fun = (x, y) -> begin
                    local T, h
                    if cur_geom isa CartesianBox
                        T = semquad_base_T(pr_loc, y) +
                            _semquad_eval_at(sq, th, x, y, leaves)
                        h = y
                    else
                        T = semquad_base_T(pr_loc, cur_geom, x, y) +
                            _semquad_eval_at(sq, th, x, y, leaves)
                        h = height(cur_geom, x, y)
                    end
                    ed = _semquad_eval_at(sq, ed_fld_t, x, y, leaves)
                    semquad_eta_tosi(T, ed, h, pr_loc.tosi)[1]
                end
            end
        elseif cfg.composite && cfg.yielding
            gd_cy = (st.grain_d !== nothing && pr_loc.grain_m > 0.0) ? st.grain_d : nothing
            if cfg.pic_eta_relax < 1.0
                ed_new = semquad_strain_rate_field(sq, ux, uz)
                st.edot_field = st.edot_field === nothing ? ed_new :
                                blend_field(st.edot_field, ed_new, cfg.pic_eta_relax)
            end
            ed_fld_cy = cfg.pic_eta_relax < 1.0 ? st.edot_field : nothing
            eta_fun = _make_composite_yield_eta(
                sq, ss, cur_geom, pr_loc, th, ux, uz, pv,
                ed_fld_cy, st.chi_iter, gd_cy, leaves, cfg.pic_diag, cfg.run_ctx)
        elseif cfg.yielding
            chi_loc = st.chi_iter
            if cfg.pic_eta_relax >= 1.0
                eta_fun = (x, y) -> _ss_eta_at_vel(sq, th, ux, uz, pv, ss,
                                                   chi_loc, x, y, pr_loc, leaves)
            else
                ed_new = semquad_strain_rate_field(sq, ux, uz)
                st.edot_field = st.edot_field === nothing ? ed_new :
                                blend_field(st.edot_field, ed_new, cfg.pic_eta_relax)
                ed_fld_y = st.edot_field
                eta_fun = (x, y) -> _ss_eta_at_edot(sq, th, ed_fld_y, pv,
                                                    ss, chi_loc, x, y, pr_loc,
                                                    leaves)
            end
        elseif cfg.composite
            gd_c = (st.grain_d !== nothing && pr_loc.grain_m > 0.0) ? st.grain_d : nothing
            inv_d0_c = 1.0 / pr_loc.grain_d0
            pic_diag_c = cfg.pic_diag
            rctx_c = cfg.run_ctx
            if cfg.pic_eta_relax >= 1.0
                eta_fun = (x, y) -> begin
                    local T, h
                    if cur_geom isa CartesianBox
                        T = semquad_base_T(pr_loc, y) +
                            _semquad_eval_at(sq, th, x, y, leaves)
                        h = y
                    else
                        T = semquad_base_T(pr_loc, cur_geom, x, y) +
                            _semquad_eval_at(sq, th, x, y, leaves)
                        h = height(cur_geom, x, y)
                    end
                    ed = semquad_strain_rate_at(sq, ux, uz, x, y, leaves)
                    e, cl = gd_c === nothing ? eta_composite_at(T, ed, h, pr_loc) :
                            eta_composite_at(T, ed, h, pr_loc;
                                             d_ratio=clamp(_semquad_eval_at(sq, gd_c, x, y, leaves),
                                                           pr_loc.grain_min, pr_loc.grain_max) * inv_d0_c)
                    pic_diag_c && _count_eta_clamp(cl, rctx_c)
                    e
                end
            else
                ed_new = semquad_strain_rate_field(sq, ux, uz)
                st.edot_field = st.edot_field === nothing ? ed_new :
                                blend_field(st.edot_field, ed_new, cfg.pic_eta_relax)
                ed_fld_c = st.edot_field
                eta_fun = (x, y) -> begin
                    local T, h
                    if cur_geom isa CartesianBox
                        T = semquad_base_T(pr_loc, y) +
                            _semquad_eval_at(sq, th, x, y, leaves)
                        h = y
                    else
                        T = semquad_base_T(pr_loc, cur_geom, x, y) +
                            _semquad_eval_at(sq, th, x, y, leaves)
                        h = height(cur_geom, x, y)
                    end
                    ed = _semquad_eval_at(sq, ed_fld_c, x, y, leaves)
                    e, cl = gd_c === nothing ? eta_composite_at(T, ed, h, pr_loc) :
                            eta_composite_at(T, ed, h, pr_loc;
                                             d_ratio=clamp(_semquad_eval_at(sq, gd_c, x, y, leaves),
                                                           pr_loc.grain_min, pr_loc.grain_max) * inv_d0_c)
                    pic_diag_c && _count_eta_clamp(cl, rctx_c)
                    e
                end
            end
        else
            eta_fun = (x, y) -> semquad_eta_at(sq, th, x, y, pr_loc, leaves)
        end
        # Stop Julia SSA union-splitting across the 8 sequential wrapper `if`
        # blocks below (prevents 2^8 closure-type combinatorial explosion in
        # `ssa_inlining_pass!` while keeping full runtime specialization inside
        # `solve_semquad_stokes_var`).
        eta_fun = Base.inferencebarrier(eta_fun)
        if pr_loc.eta_multiplier !== nothing
            base_eta = eta_fun
            mulf = pr_loc.eta_multiplier
            eta_fun = (x, y) -> base_eta(x, y) * mulf(x, y)
        end
        if st.comp_eta_active && st.comp_fields !== nothing
            base_ceta = eta_fun
            cf_eta = st.comp_fields
            ldc = st.log_deta_C_vec
            eta_fun = (x, y) -> begin
                exponent = 0.0
                @inbounds for m in eachindex(ldc)
                    ldc[m] == 0.0 && continue
                    exponent += ldc[m] * clamp(_semquad_eval_at(sq, cf_eta[m], x, y, leaves), 0.0, 1.0)
                end
                base_ceta(x, y) * exp(exponent)
            end
        end
        has_melt_eta = cfg.melt_active && (cfg.melt_model::KatzMeltingModel).alpha_melt > 0.0 &&
                       st.comp_fields !== nothing
        if has_melt_eta
            base_meta = eta_fun
            mm_mlt = cfg.melt_model::KatzMeltingModel
            phi_mlt = st.comp_fields[st.melt_idx_phi]
            eta_fun = (x, y) -> base_meta(x, y) * eta_melt_factor(mm_mlt, _semquad_eval_at(sq, phi_mlt, x, y, leaves))
        end
        has_tp_melt_eta = tp_phi_flow !== nothing
        if has_tp_melt_eta
            base_tp_meta = eta_fun
            am_tp_loc = tp_alpha_loc
            phi_tp_loc = tp_phi_flow::Vector{Float64}
            eta_fun = (x, y) -> base_tp_meta(x, y) *
                exp(-am_tp_loc * clamp(_semquad_eval_at(sq, phi_tp_loc, x, y, leaves), 0.0, 1.0))
        end
        if (st.comp_eta_active || has_melt_eta || has_tp_melt_eta) &&
           (isfinite(pr_loc.eta_min) || isfinite(pr_loc.eta_max))
            base_cl = eta_fun
            emin_c = pr_loc.eta_min; emax_c = pr_loc.eta_max
            eta_fun = (x, y) -> clamp(base_cl(x, y), emin_c, emax_c)
        end
        if pr_loc.eta_ref != 1.0
            base_ref = eta_fun
            eta_ref_value = pr_loc.eta_ref
            eta_fun = (x, y) -> base_ref(x, y) / eta_ref_value
        end
        if G_fun_loc !== nothing
            st.eta_base_probe = eta_fun
            base_ve = eta_fun
            G_cl = G_fun_loc
            eta_fun = (x, y) -> begin
                e = base_ve(x, y)
                Gv = G_cl(x, y)::Float64
                (Gv <= 0.0 || !isfinite(Gv)) ? e : 1.0 / (1.0 / e + 1.0 / (Gv * dt_loc))
            end
            G_nodes = Float64[G_cl(x, y) for (x, y) in sq.coords]
            if pr_loc.maxwell_corot_load
                wxy_l = semquad_spin_component(sq, ux, uz)
                elastic_stress = maxwell_force_stress(
                    st.txx, st.tyy, st.txy, _nodal_eta(base_ve, sq), dt_loc, G_nodes;
                    wxy=wxy_l, corotation=pr_loc.maxwell_corotation)
            else
                elastic_stress = maxwell_force_stress(
                    st.txx, st.tyy, st.txy, _nodal_eta(base_ve, sq), dt_loc, G_nodes)
            end
        elseif pr_loc.shear_modulus > 0.0
            st.eta_base_probe = eta_fun
            base_ve = eta_fun
            Gv = pr_loc.shear_modulus
            eta_fun = (x, y) -> begin
                e = base_ve(x, y)
                1.0 / (1.0 / e + 1.0 / (Gv * dt_loc))
            end
            if pr_loc.maxwell_corot_load
                wxy_l = semquad_spin_component(sq, ux, uz)
                elastic_stress = maxwell_force_stress(
                    st.txx, st.tyy, st.txy, _nodal_eta(base_ve, sq), dt_loc, Gv;
                    wxy=wxy_l, corotation=pr_loc.maxwell_corotation)
            else
                elastic_stress = maxwell_force_stress(
                    st.txx, st.tyy, st.txy, _nodal_eta(base_ve, sq), dt_loc, Gv)
            end
        end
        eta_fun = Base.inferencebarrier(eta_fun)
    end
    eta_fun = Base.inferencebarrier(eta_fun)
    st.eta_for_energy = eta_fun
    comp_buoy_fn = nothing
    mm_B_active = cfg.has_mm && _model_has_B(cfg.material_model)
    if mm_B_active || (st.comp_buoy_active && st.comp_fields !== nothing)
        cf_b = st.comp_fields
        cbv = st.comp_B_vec
        mm_b = cfg.material_model
        nm_b = cfg.mm_nmat
        has_cb = st.comp_buoy_active && st.comp_fields !== nothing
        # Precompute per-field bounds to clamp high-order Q_2..Q_4 interior GL
        # Lagrange overshoots/undershoots in compositional buoyancy (`V2-P1-17`).
        cb_lo, cb_hi = _comp_buoy_bounds(cfg, st, cf_b, has_cb ? length(cbv) : 0)
        comp_buoy_fn = (x, y) -> begin
            s = 0.0
            if mm_B_active
                s += material_mix_B(mm_b,
                                    _eval_mm_weights(sq, cf_b, x, y, leaves, nm_b))
            end
            if has_cb
                @inbounds for m in eachindex(cbv)
                    cbv[m] == 0.0 && continue
                    cm = clamp(_semquad_eval_at(sq, cf_b[m], x, y, leaves),
                               cb_lo[m], cb_hi[m])
                    s += cbv[m] * cm
                end
            end
            s
        end
    end
    if cfg.has_mm_table
        buoy_ovr, _ = _make_mm_thermo_buoy(cfg.material_model::MaterialModel, sq,
                                           st.comp_fields, cfg.mm_nmat, pr_loc,
                                           cur_geom, th, leaves)
        fx, fz = _semquad_buoyancy_load(pr_loc, cur_geom, Tfun, cfg.phases;
                                        buoy_override=buoy_ovr)
    else
        fx, fz = _semquad_buoyancy_load(pr_loc, cur_geom, Tfun, cfg.phases;
                                        comp_buoy=comp_buoy_fn)
    end
    eff_wall_tn = pr_loc.wall_tn
    K_fs = nothing
    if cfg.fs_active
        eff_wall_tn, K_fs = _build_fs_stokes_terms(
            ss, qt, cur_geom, pr_loc.wall_tn, dt_loc, t_eval;
            fs_top=cfg.fs_top, fs_bot=cfg.fs_bot, fs_theta=cfg.fs_theta,
            fs_gamma_top=cfg.fs_gamma_top, fs_gamma_bot=cfg.fs_gamma_bot,
            fs_load_top=cfg.fs_hooks.load_top, fs_load_bot=cfg.fs_hooks.load_bot)
    end
    st.eta_probe = eta_fun
    tp = cfg.profile_steps ? time_ns() : 0
    if cfg.tp_active
        u, pp, eta_work = _driver_tp_flow_entry!(
            cfg, st, cur_geom, pr_loc, eta_fun, fx, fz,
            elastic_stress, K_fs, eff_wall_tn, stokes_scaling, t_eval, leaves)
    else
        local mrho_arg::Any = mass_rho_fun(pr_loc)
        local mdrho_arg::Any = mass_drho_fun(pr_loc)
        local mrm_arg::Any = pr_loc.rho_multiplier
        local cb_arg::Any = compress_block_fun(ss, qt, pr_loc)
        local el_arg::Any = elastic_stress
        local kfs_arg::Any = K_fs
        local mg_om_f::Any = cfg.mg_omega
        local mg_thr_f::Any = cfg.mg_threads_explicit ? cfg.mg_threads : nothing
        u, pp, _, _, _ = solve_semquad_stokes_var(ss, qt, eta_fun,
                                                  fx, fz,
                                                  (x, y) -> 0.0, (x, y) -> 0.0;
                                                  mass_rho=mrho_arg,
                                                  mass_form=cfg.mass_form,
                                                  mass_drho=mdrho_arg,
                                                  mass_rho_mult=mrm_arg,
                                                  compress_block=cb_arg,
                                                  deviatoric=pr_loc.deviatoric,
                                                  elastic_stress=el_arg,
                                                  K_extra=kfs_arg,
                                                  bc=pr_loc.bc, linear=cfg.linear,
                                                  wall_bc=pr_loc.wall_bc,
                                                  wall_u=pr_loc.wall_u,
                                                  wall_un=pr_loc.wall_un,
                                                  wall_t=pr_loc.wall_t,
                                                  wall_tn=eff_wall_tn,
                                                  stokes_scaling=stokes_scaling,
                                                  auto_fallback_tol=cfg.stokes_tol,
                                                  stokes_accept_tol=cfg.stokes_tol,
                                                  schur_maxiter=cfg.schur_maxiter,
                                                  schur_precond=cfg.schur_precond,
                                                  mg_operator=cfg.mg_operator,
                                                  mg_vel_solver=cfg.mg_vel_solver,
                                                  mg_smoother=cfg.mg_smoother,
                                                  mg_smoothing=cfg.mg_smoothing,
                                                  mg_omega=mg_om_f,
                                                  mg_pressure_eta_tol=cfg.mg_pressure_eta_tol,
                                                  mg_threads=mg_thr_f,
                                                  assemble_threads=cfg.assemble_threads,
                                                  mg_tol=cfg.mg_tol)
        eta_work = eta_fun
    end
    cfg.profile_steps && (st.stokes_ns = time_ns() - tp)
    if cfg.pic_u_relax >= 1.0
        for g in 1:sq.N
            ux[g] = u[g]
            uz[g] = u[sq.N + g]
        end
    else
        r_u = cfg.pic_u_relax
        for g in 1:sq.N
            ux[g] = (1.0 - r_u) * ux[g] + r_u * u[g]
            uz[g] = (1.0 - r_u) * uz[g] + r_u * u[sq.N + g]
        end
    end
    for g in 1:_ss_pN(ss)
        pv[g] = pp[g]
    end
    st.velocity_stale = false
    if cfg.stress && pr_loc.heating_dissipation && pr_loc.Di > 0.0
        G_diss = G_fun_loc !== nothing ? G_fun_loc : pr_loc.shear_modulus
        st.diss_for_energy = _ss_make_vep_dissipation_fn(
            sq, ss, pr_loc, cur_geom, pv, st.chi_iter,
            st.txx, st.tyy, st.txy, dt_loc, st.eta_base_probe, G_diss,
            cfg.vep_rm_active, cfg.material_model, st.comp_fields,
            cfg.mm_nmat, leaves)
    else
        st.diss_for_energy = nothing
    end
    if pr.eta_ref != 1.0 && !st.eta_ref_reported
        st.eta_ref_reported = true
        calls_before = cfg.run_ctx.eta_calls[]
        clamp_before = cfg.run_ctx.eta_clamp[]
        stats = _eta_ref_field_stats(sq, qt, eta_fun, pr)
        cfg.run_ctx.eta_calls[] = calls_before
        cfg.run_ctx.eta_clamp[] = clamp_before
        @info _eta_ref_message(pr, stats, st.step + 1, st.t, false,
                               cfg.eta_ref_scale)
    end
    tp = cfg.profile_steps ? time_ns() : 0
    W_last, U_last = semquad_work_dissipation(sq, qt, pr_loc, th, ux, uz, eta_work;
                                              rho_multiplier=pr_loc.rho_multiplier,
                                              dissipation_fun=st.diss_for_energy)
    cfg.profile_steps && (st.work_ns = time_ns() - tp)
    st.W_last = W_last
    st.U_last = U_last
    st.bal_last = (pr.Ra * W_last - U_last) /
                  max(abs(pr.Ra * W_last), abs(U_last), 1.0e-300)
    return nothing
end

@noinline function _report_stokes_failure(cfg::_SimConfig, st::_SimLoopState)
    diag = st.diag
    sq = st.sq
    sp = diag.resid_split
    er = st.eta_probe === nothing ? nothing :
         semquad_eta_range(sq, st.eta_probe, cfg.pr)
    @printf(stderr,
            "[case] STOKES-FAIL step=%d res=%.6e (vel=%.3e div=%.3e) stokes_tol=%.1e shift=%.0e refine=%d leaves=%d N=%d saddle=%d eta=[%.3e,%.3e] eta_clip=%.3f%%\n",
            st.step, diag.residual, sp.vel, sp.div,
            cfg.stokes_tol, diag.shift,
            diag.refine_iters, length(st.qt.leaves), sq.N,
            2 * sq.N + _ss_pN(st.ss),
            er === nothing ? NaN : er.min,
            er === nothing ? NaN : er.max,
            er === nothing ? NaN : 100.0 * er.nclip / er.n)
    lad = diag.ladder
    if lad !== nothing
        @printf(stderr, "[case] STOKES-FAIL ladder: %s\n",
                join([r[1] === :refine ? @sprintf("refine:%d:%.3e", diag.refine_iters, r[2]) :
                      r[1] === :equilibrated ? @sprintf("equil:%.3e", r[2]) :
                      @sprintf("%.0e:%.3e", r[1], r[2]) for r in lad], " "))
    end
    flush(stderr)
    auto_eff = diag.auto_choice.effective
    auto_tag = auto_eff === diag.auto_choice.choice ? string(auto_eff) :
               "$(diag.auto_choice.choice) (effective: $auto_eff)"
    fix = cfg.linear === :auto ?
          "the solve auto-selected " *
          auto_tag * "; pass " *
          "linear=:direct explicitly to force the direct shift ladder" :
          cfg.linear === :mg ?
          "raise mg_tol/mg_maxit or pass linear=:direct explicitly" :
          "increase schur_maxiter or use linear=:direct"
    error("Stokes residual $(diag.residual) exceeds " *
          "stokes_tol=$(cfg.stokes_tol) at step $(st.step); $fix (the direct " *
          "shift ladder and its refinement already ran)")
end
