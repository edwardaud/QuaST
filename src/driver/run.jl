

# Stage U5: zero-overhead time binding for `(x, y, t)` boundary/field closures.
# Standard 2-argument `(x, y)` closures return `false` here so `_bind_params_time`
# is never entered and the historical `Params` struct is reused untouched.
@inline _is_time_fn(::Nothing) = false
@inline _is_time_fn(f::Function) = applicable(f, 0.0, 0.0, 0.0)

function _has_time_dep_closures(pr::Params)
    return _is_time_fn(pr.eta_multiplier) || _is_time_fn(pr.rho_multiplier) ||
           _is_time_fn(pr.H_fun) ||
           any(_is_time_fn, pr.wall_u) || any(_is_time_fn, pr.wall_un) ||
           any(_is_time_fn, pr.wall_t) || any(_is_time_fn, pr.wall_tn)
end

# Stage W4: top-level `@noinline` ALE free-surface helpers (supports both
# `FreeSurfaceBox` and `FreeSurfaceAnnulus`, water/ice surface loads, harmonic
# internal mesh smoothing, surface processes, and Newton–FSSA; kept top-level
# to avoid nested-closure / union-splitting bloat inside `_run_semquad_simulation`).
# Concrete non-parametric container for free-surface load/process hooks so
# `_run_semquad_simulation` never recompiles for distinct user closures or
# `AbstractSurfaceProcess` subtypes (`V3-BUG-020` compiler hygiene).
struct _FSRunHooks
    load_top::Union{Nothing,WaterLoadModel,Function}
    load_bot::Union{Nothing,WaterLoadModel,Function}
    surface_process::Union{Nothing,AbstractSurfaceProcess}
end
const _NO_FS_HOOKS = _FSRunHooks(nothing, nothing, nothing)

# Stage W5: concrete non-parametric container for core cooling, Katz partial
# melting, and deterministic multi-threading knobs (keeps `_run_semquad_simulation`
# free of union-splitting / closure specialization bloat).
struct _W5RunHooks
    core_cooling::Union{Nothing,CoreCoolingModel}
    melting_model::Union{Nothing,KatzMeltingModel}
    melting_scales::Union{Nothing,MantleScales}
    melting_X_H2O::Float64
    assemble_threads::Int
    tracer_threads::Int
    dg_threads::Int
end
const _NO_W5_HOOKS = _W5RunHooks(nothing, nothing, nothing, 0.0, 1, 1, 1)

@noinline function _w5_cmb_mean_flux(g::AbstractGeometry, pr::Params,
                                     sq::SemQuad, theta::Vector{Float64},
                                     Nub::Float64)::Float64
    if !(g isa CartesianBox)
        if isfinite(Nub)
            return Nub * semquad_base_wall_refs(pr, g)[1]
        end
        sideb = nu_wall_sides(g)[1]
        kf = pr.k_fun === nothing ? ((x, y) -> 1.0) : pr.k_fun
        sb, wb = _semquad_wall_flux_k(g, sq, theta, sideb, pr, kf)
        return sb / wb
    end
    return Nub
end

@noinline function _w5_preview_melting(
        swarm::TracerSwarm, sq::SemQuad, qt::Quadtree, pr::Params,
        cur_g::AbstractGeometry, theta::Vector{Float64}, dt::Float64,
        mm::KatzMeltingModel, sc::MantleScales, X_H2O_def::Float64,
        idx_dep::Int, idx_phi::Int, idx_h2o::Union{Nothing,Int},
        lvs::Set{NTuple{3,Int}}, tracer_projection::Symbol, nthreads::Int)
    np = length(swarm.x)
    F_eq = Vector{Float64}(undef, np)
    is_box = cur_g isa CartesianBox
    nt = _par_thread_count(nthreads, np)
    if nt == 1
        ew_s = SemQuadEvalWork(sq.p + 1)
        @inbounds for k in 1:np
            xk = swarm.x[k]; yk = swarm.y[k]
            lf = swarm.leaf[k]
            thk = (lf in lvs) ? _semquad_eval_at_leaf!(ew_s, sq, theta, xk, yk, lf) :
                  _semquad_eval_at(sq, theta, xk, yk, lvs)
            h = is_box ? yk : height(cur_g, xk, yk)
            Tb = is_box ? semquad_base_T(pr, h) : semquad_base_T(pr, cur_g, xk, yk)
            xh = idx_h2o === nothing ? X_H2O_def : max(swarm.C[idx_h2o, k], 0.0)
            F_eq[k] = nondim_melt_state(mm, sc, pr, Tb + thk, h; X_H2O=xh).F
        end
    else
        _par_for_chunks!(np, nt) do _, rng
            local ew_t = SemQuadEvalWork(sq.p + 1)
            @inbounds for k in rng
                xk = swarm.x[k]; yk = swarm.y[k]
                lf = swarm.leaf[k]
                thk = (lf in lvs) ? _semquad_eval_at_leaf!(ew_t, sq, theta, xk, yk, lf) :
                      _semquad_eval_at(sq, theta, xk, yk, lvs)
                h = is_box ? yk : height(cur_g, xk, yk)
                Tb = is_box ? semquad_base_T(pr, h) : semquad_base_T(pr, cur_g, xk, yk)
                xh = idx_h2o === nothing ? X_H2O_def : max(swarm.C[idx_h2o, k], 0.0)
                F_eq[k] = nondim_melt_state(mm, sc, pr, Tb + thk, h; X_H2O=xh).F
            end
        end
    end
    dF_gen = Vector{Float64}(undef, np)
    any_melt = false
    @inbounds for k in 1:np
        df = max(F_eq[k] - swarm.C[idx_dep, k], 0.0)
        dF_gen[k] = df
        df > 0.0 && (any_melt = true)
    end
    if !any_melt || mm.L_melt <= 0.0 || dt <= 0.0
        return F_eq, nothing
    end
    c_lat = -(mm.L_melt / (sc.cp * sc.dT)) / dt
    H_p = Vector{Float64}(undef, np)
    @inbounds for k in 1:np
        H_p[k] = c_lat * dF_gen[k]
    end
    H_nodal = project_tracer_property_to_semquad(swarm, H_p, sq, qt;
                                                 method=tracer_projection,
                                                 nthreads=nthreads)
    return F_eq, H_nodal
end

@noinline function _w5_commit_melting!(swarm::TracerSwarm,
                                       F_eq::Vector{Float64},
                                       mm::KatzMeltingModel,
                                       idx_dep::Int, idx_phi::Int)
    dep_v = view(swarm.C, idx_dep, :)
    phi_v = view(swarm.C, idx_phi, :)
    dF_gen, dF_ext = update_melt_depletion!(dep_v, phi_v, F_eq; phi_max=mm.phi_max)
    inv_n = 1.0 / max(length(F_eq), 1)
    return sum(dF_gen) * inv_n, sum(dF_ext) * inv_n
end

@noinline function _w5_with_melt_H(pr_t::Params, sq::SemQuad,
                                   H_nodal::Vector{Float64},
                                   lvs::Set{NTuple{3,Int}},
                                   heating_scale::Float64)
    H_orig = pr_t.H_fun
    H_const = pr_t.H * heating_scale
    H_fn = H_orig === nothing ?
           ((x, y) -> H_const + _semquad_eval_at(sq, H_nodal, x, y, lvs)) :
           ((x, y) -> Float64(H_orig(x, y)) + _semquad_eval_at(sq, H_nodal, x, y, lvs))
    return _copy_params(pr_t; H_fun=H_fn)
end

@inline function _fs_eval_load(load::Function, x::Float64, y::Float64, t::Float64)
    return applicable(load, 0.0, 0.0, 0.0) ? Float64(load(x, y, t)) : Float64(load(x, y))
end

@noinline function _build_fs_stokes_terms(ss::SemStokes, qt::Quadtree,
                                          cur_g::Union{FreeSurfaceBox,FreeSurfaceAnnulus},
                                          base_wall_tn::NTuple{4,Union{Nothing,Function}},
                                          dt::Float64, t_eval::Float64;
                                          fs_top::Bool, fs_bot::Bool,
                                          fs_theta::Float64,
                                          fs_gamma_top::Float64,
                                          fs_gamma_bot::Float64,
                                          fs_load_top::Union{Nothing,WaterLoadModel,Function}=nothing,
                                          fs_load_bot::Union{Nothing,WaterLoadModel,Function}=nothing)
    is_ann = cur_g isa FreeSurfaceAnnulus
    bot_idx = is_ann ? 1 : 3
    top_idx = is_ann ? 2 : 4

    wtn = Union{Nothing,Function}[base_wall_tn[1], base_wall_tn[2],
                                  base_wall_tn[3], base_wall_tn[4]]
    eff_gb::Union{Float64,Function} = fs_bot ? fs_gamma_bot : 0.0
    eff_gt::Union{Float64,Function} = fs_top ? fs_gamma_top : 0.0

    if fs_bot && (fs_gamma_bot > 0.0 || fs_load_bot !== nothing)
        wb_base = wtn[bot_idx]
        gb = fs_gamma_bot
        lb = fs_load_bot
        g_loc = cur_g
        t_loc = t_eval
        wtn[bot_idx] = (x, y) -> begin
            val = wb_base === nothing ? 0.0 : Float64(wb_base(x, y))
            b_el = g_loc isa FreeSurfaceBox ? fs_bot_elevation(g_loc, x) :
                   fs_bot_elevation(g_loc, _fsa_phi_from_xy(g_loc, x, y))
            gb > 0.0 && (val += gb * b_el)
            if lb isa WaterLoadModel
                d_w = lb.y_sea - b_el
                d_w > 0.0 && (val -= lb.gamma_water * d_w)
            elseif lb isa Function
                val -= _fs_eval_load(lb, x, y, t_loc)
            end
            val
        end
        if lb isa WaterLoadModel
            gw = lb.gamma_water; ys = lb.y_sea
            eff_gb = (x, y) -> begin
                b_el = g_loc isa FreeSurfaceBox ? fs_bot_elevation(g_loc, x) :
                       fs_bot_elevation(g_loc, _fsa_phi_from_xy(g_loc, x, y))
                b_el < ys ? max(gb - gw, 0.0) : gb
            end
        end
    end

    if fs_top && (fs_gamma_top > 0.0 || fs_load_top !== nothing)
        wt_base = wtn[top_idx]
        gt = fs_gamma_top
        lt = fs_load_top
        g_loc = cur_g
        t_loc = t_eval
        wtn[top_idx] = (x, y) -> begin
            val = wt_base === nothing ? 0.0 : Float64(wt_base(x, y))
            h_el = g_loc isa FreeSurfaceBox ? fs_top_elevation(g_loc, x) :
                   fs_top_elevation(g_loc, _fsa_phi_from_xy(g_loc, x, y))
            gt > 0.0 && (val -= gt * h_el)
            if lt isa WaterLoadModel
                d_w = lt.y_sea - h_el
                d_w > 0.0 && (val -= lt.gamma_water * d_w)
            elseif lt isa Function
                val -= _fs_eval_load(lt, x, y, t_loc)
            end
            val
        end
        if lt isa WaterLoadModel
            gw = lt.gamma_water; ys = lt.y_sea
            eff_gt = (x, y) -> begin
                h_el = g_loc isa FreeSurfaceBox ? fs_top_elevation(g_loc, x) :
                       fs_top_elevation(g_loc, _fsa_phi_from_xy(g_loc, x, y))
                h_el < ys ? max(gt - gw, 0.0) : gt
            end
        end
    end

    eff_wall_tn = (wtn[1], wtn[2], wtn[3], wtn[4])
    has_fssa = fs_theta > 0.0 &&
               ((eff_gt isa Function) || eff_gt > 0.0 ||
                (eff_gb isa Function) || eff_gb > 0.0)
    K_fs = has_fssa ?
           assemble_semquad_fssa(ss, qt; gamma_top=eff_gt, gamma_bot=eff_gb,
                                 theta_dt=fs_theta * dt) :
           nothing
    return eff_wall_tn, K_fs
end

@noinline function _fs_advance_and_mesh_vel(g_old::FreeSurfaceBox, sq::SemQuad,
                                            ux::Vector{Float64}, uz::Vector{Float64},
                                            dt::Float64;
                                            top::Bool, bot::Bool,
                                            kappa_surf::Float64, scheme::Symbol,
                                            surface_process::Union{Nothing,AbstractSurfaceProcess},
                                            ale_smoothing::Symbol,
                                            ale_stiff_wall::Float64)
    g_new = advance_free_surface(g_old, sq, ux, uz, dt;
                                 top=top, bot=bot, kappa_surf=kappa_surf,
                                 scheme=scheme, surface_process=surface_process,
                                 ale_smoothing=ale_smoothing,
                                 ale_stiff_wall=ale_stiff_wall)
    uz_m = ale_mesh_velocity_z(g_old, g_new, sq, dt)
    return g_new, nothing, uz_m
end

@noinline function _fs_advance_and_mesh_vel(g_old::FreeSurfaceAnnulus, sq::SemQuad,
                                            ux::Vector{Float64}, uz::Vector{Float64},
                                            dt::Float64;
                                            top::Bool, bot::Bool,
                                            kappa_surf::Float64, scheme::Symbol,
                                            surface_process::Union{Nothing,AbstractSurfaceProcess},
                                            ale_smoothing::Symbol,
                                            ale_stiff_wall::Float64)
    g_new = advance_free_surface(g_old, sq, ux, uz, dt;
                                 top=top, bot=bot, kappa_surf=kappa_surf,
                                 scheme=scheme, surface_process=surface_process,
                                 ale_smoothing=ale_smoothing,
                                 ale_stiff_wall=ale_stiff_wall)
    ux_m, uz_m = ale_mesh_velocity(g_old, g_new, sq, dt)
    return g_new, ux_m, uz_m
end

@noinline function _make_fs_ale_vel_cbs(g_old::Union{FreeSurfaceBox,FreeSurfaceAnnulus},
                                        sq::SemQuad, dt::Float64;
                                        top::Bool, bot::Bool,
                                        kappa_surf::Float64, scheme::Symbol,
                                        surface_process::Union{Nothing,AbstractSurfaceProcess},
                                        ale_smoothing::Symbol,
                                        ale_stiff_wall::Float64)::_NewtonALEHooks
    is_linear_zero = (scheme !== :semi_implicit && surface_process === nothing &&
                      kappa_surf == 0.0)
    zN = zeros(Float64, sq.N)
    make_vel = (ux_v::Vector{Float64}, uz_v::Vector{Float64}) -> begin
        _, uxm, uzm = _fs_advance_and_mesh_vel(
            g_old, sq, ux_v, uz_v, dt;
            top=top, bot=bot, kappa_surf=kappa_surf, scheme=scheme,
            surface_process=surface_process, ale_smoothing=ale_smoothing,
            ale_stiff_wall=ale_stiff_wall)
        return (uxm === nothing ? zN : uxm, uzm)
    end
    make_vel_lin = (ux_v::Vector{Float64}, uz_v::Vector{Float64},
                    dux_v::Vector{Float64}, duz_v::Vector{Float64}) -> begin
        s_du = max(maximum(abs, dux_v), maximum(abs, duz_v))
        s_du == 0.0 && return (zN, zN)
        if is_linear_zero
            eps_u = min(1.0, 1.0e-3 / max(dt * s_du, 1.0e-30))
            _, uxm, uzm = _fs_advance_and_mesh_vel(
                g_old, sq, eps_u .* dux_v, eps_u .* duz_v, dt;
                top=top, bot=bot, kappa_surf=0.0, scheme=scheme,
                surface_process=nothing, ale_smoothing=ale_smoothing,
                ale_stiff_wall=ale_stiff_wall)
            inv_e = 1.0 / eps_u
            return (uxm === nothing ? zN : uxm .* inv_e, uzm .* inv_e)
        else
            eps_u = min(1.0e-6 / max(s_du, 1.0), 1.0e-4 / max(dt * s_du, 1.0e-30))
            _, uxmp, uzmp = _fs_advance_and_mesh_vel(
                g_old, sq, ux_v .+ eps_u .* dux_v, uz_v .+ eps_u .* duz_v, dt;
                top=top, bot=bot, kappa_surf=kappa_surf, scheme=scheme,
                surface_process=surface_process, ale_smoothing=ale_smoothing,
                ale_stiff_wall=ale_stiff_wall)
            _, uxmm, uzmm = _fs_advance_and_mesh_vel(
                g_old, sq, ux_v .- eps_u .* dux_v, uz_v .- eps_u .* duz_v, dt;
                top=top, bot=bot, kappa_surf=kappa_surf, scheme=scheme,
                surface_process=surface_process, ale_smoothing=ale_smoothing,
                ale_stiff_wall=ale_stiff_wall)
            inv_2e = 0.5 / eps_u
            return (uxmp === nothing ? zN : (uxmp .- uxmm) .* inv_2e,
                    (uzmp .- uzmm) .* inv_2e)
        end
    end
    return _NewtonALEHooks(make_vel, make_vel_lin)
end

@noinline function _driver_invoke_newton(
        ss::SemStokes, qt::Quadtree, sq::SemQuad,
        pr_step::Params, geom::AbstractGeometry,
        fs_geom_ref, fs_active::Bool,
        fs_top::Bool, fs_bot::Bool, fs_theta::Float64,
        fs_gamma_top::Float64, fs_gamma_bot::Float64,
        fs_kappa_surf::Float64, fs_scheme::Symbol,
        fs_hooks::_FSRunHooks, fs_ale_sm_eff::Symbol, fs_ale_sw_eff::Float64,
        theta_prev::Vector{Float64}, theta_iter::Vector{Float64},
        ux::Vector{Float64}, uz::Vector{Float64}, pv::Vector{Float64},
        newton_make_eta, newton_make_eta_law,
        vep_rm_active::Bool, has_G_fun::Bool, _step_G_fun,
        txx, tyy, txy,
        has_mm::Bool, has_mm_table::Bool, material_model,
        comp_fields, mm_nmat::Int, grain_d,
        comp_eta_active::Bool, log_deta_C_vec,
        comp_buoy_active::Bool, comp_B_vec,
        chi_iter, chi, chi_prev,
        dt::Float64, dt_prev::Float64, step::Int, t::Float64,
        advection::Symbol, ev::Float64, ev_cmax::Float64, ev_alpha::Int,
        pic_tol::Float64, newton_maxit::Int, newton_krylov::Int,
        newton_restart::Int, newton_ls::Int, newton_geo_safety::Float64,
        phases::Vector{PhaseTransition}, latent_scheme::Symbol,
        mass_form::Symbol, linear::Symbol,
        mg_threads::Int, assemble_threads::Int,
        mg_vel_solver::Symbol, mg_smoothing::Symbol,
        mg_omega, mg_pressure_eta_tol::Float64, mg_tol::Float64,
        verbose::Bool)
    lvs_n = Set(sq.leaves)
    G_fun_n = has_G_fun ? _step_G_fun(lvs_n) : nothing
    newton_eta_cb = newton_make_eta
    newton_make_el = nothing
    ve_elastic = nothing
    if vep_rm_active
        cur_g_vep = fs_geom_ref === nothing ? geom : fs_geom_ref[]
        G_vep_n = G_fun_n !== nothing ? G_fun_n : pr_step.shear_modulus
        newton_eta_cb, newton_make_el = _ss_vep_newton_factories(
            sq, ss, pr_step, cur_g_vep, txx, tyy, txy, dt,
            G_vep_n, material_model, comp_fields, mm_nmat,
            grain_d, comp_eta_active, log_deta_C_vec, lvs_n)
    elseif G_fun_n !== nothing
        eta_mat = newton_make_eta_law(theta_iter, vcat(ux, uz), pv)[1]
        G_nodes_n = Float64[G_fun_n(x, y) for (x, y) in sq.coords]
        ve_elastic = pr_step.maxwell_corot_load ?
            maxwell_force_stress(txx, tyy, txy,
                                 _nodal_eta(eta_mat, sq), dt,
                                 G_nodes_n;
                                 wxy=semquad_spin_component(sq, ux, uz),
                                 corotation=pr_step.maxwell_corotation) :
            maxwell_force_stress(txx, tyy, txy,
                                 _nodal_eta(eta_mat, sq), dt,
                                 G_nodes_n)
    elseif pr_step.shear_modulus > 0.0
        eta_mat = newton_make_eta_law(theta_iter, vcat(ux, uz), pv)[1]
        ve_elastic = pr_step.maxwell_corot_load ?
            maxwell_force_stress(txx, tyy, txy,
                                 _nodal_eta(eta_mat, sq), dt,
                                 pr_step.shear_modulus;
                                 wxy=semquad_spin_component(sq, ux, uz),
                                 corotation=pr_step.maxwell_corotation) :
            maxwell_force_stress(txx, tyy, txy,
                                 _nodal_eta(eta_mat, sq), dt,
                                 pr_step.shear_modulus)
    end
    newton_comp_buoy = nothing
    mm_B_n = has_mm && _model_has_B(material_model)
    if mm_B_n || (comp_buoy_active && comp_fields !== nothing)
        cf_nb = comp_fields
        cbv_n = comp_B_vec
        mm_nb = material_model
        nm_nb = mm_nmat
        has_cb_n = comp_buoy_active && comp_fields !== nothing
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
                    s += cbv_n[m] * _semquad_eval_at(sq, cf_nb[m], x, y, lvs_n)
                end
            end
            s
        end
    end
    heat_scale_n = isfinite(pr_step.H_half_life) ?
        exp(-log(2.0) * (t + dt) / pr_step.H_half_life) : 1.0
    newton_make_buoy = nothing
    rcp_n = nothing
    ar_n = nothing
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
    K_fs_n = nothing
    ale_hooks_n = nothing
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
            ale_stiff_wall=fs_ale_sw_eff)
    end
    nrs = semquad_step_newton(ss, qt, pr_newton, theta_prev, theta_iter,
                              ux, uz, pv, newton_eta_cb;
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
                              comp_buoy=newton_comp_buoy,
                              make_buoy=newton_make_buoy,
                              rho_cp_fun=rcp_n,
                              alpha_rho_fun=ar_n,
                              chi=chi_iter, chi_n=chi,
                              chi_nm1=chi_prev,
                              mass_form=mass_form,
                              K_extra=K_fs_n,
                              ale_hooks=ale_hooks_n,
                              heating_scale=heat_scale_n,
                              linear=linear,
                              mg_threads=mg_threads,
                              assemble_threads=assemble_threads,
                              mg_vel_solver=mg_vel_solver,
                              mg_smoothing=mg_smoothing,
                              mg_omega=mg_omega,
                              mg_pressure_eta_tol=mg_pressure_eta_tol,
                              mg_tol=mg_tol,
                              verbose=verbose)
    return nrs, lvs_n
end

@noinline function _dg_ale_rescale!(dg_vec::Vector{DGField},
                                    sq_old::SemQuad, sq_new::SemQuad)
    p = sq_old.p
    fd = make_fedata(p, max(p - 1, 1))
    g_old = sq_old.geom
    g_new = sq_new.geom
    leaves = sq_old.leaves
    nv = (p + 1) * (p + 1)
    tmp = Vector{Float64}(undef, nv)
    @inbounds for (li, lf) in enumerate(leaves)
        Mold = _dg_mapped_mass_matrix(g_old, sq_old, lf, fd)
        Mnew = _dg_mapped_mass_matrix(g_new, sq_new, lf, fd)
        Fnew = cholesky(Symmetric(Mnew))
        for dg in dg_vec
            vcol = view(dg.vals, :, li)
            mul!(tmp, Mold, vcol)
            ldiv!(vcol, Fnew, tmp)
        end
    end
    return dg_vec
end

@noinline function _fs_clamp_tracers!(swarm::TracerSwarm,
                                      g_next::FreeSurfaceBox,
                                      sq::SemQuad; nthreads::Int=1)
    @inbounds for k in eachindex(swarm.x)
        xk = clamp(swarm.x[k], 0.0, g_next.Lx)
        swarm.x[k] = xk
        ylo = fs_bot_elevation(g_next, xk) + 1.0e-12
        yhi = 1.0 + fs_top_elevation(g_next, xk) - 1.0e-12
        swarm.y[k] = clamp(swarm.y[k], ylo, yhi)
    end
    relocate_tracers!(swarm, sq; nthreads=nthreads)
    return swarm
end

@noinline function _fs_clamp_tracers!(swarm::TracerSwarm,
                                      g_next::FreeSurfaceAnnulus,
                                      sq::SemQuad; nthreads::Int=1)
    @inbounds for k in eachindex(swarm.x)
        xk = swarm.x[k]; yk = swarm.y[k]
        phi = _fsa_phi_from_xy(g_next, xk, yk)
        r = hypot(xk, yk)
        rlo = g_next.R0 + fs_bot_elevation(g_next, phi) + 1.0e-12
        rhi = g_next.R1 + fs_top_elevation(g_next, phi) - 1.0e-12
        rc = clamp(r, rlo, rhi)
        sp, cp = sincos(phi)
        swarm.x[k] = rc * cp
        swarm.y[k] = rc * sp
    end
    relocate_tracers!(swarm, sq; nthreads=nthreads)
    return swarm
end

# Unified Params clone helper (fixes V3-BUG-012 so every Params field is
# preserved identically by `_bind_params_time` and `_with_kH_params`).
function _copy_params(pr::Params;
                      eta_multiplier=pr.eta_multiplier,
                      rho_multiplier=pr.rho_multiplier,
                      wall_u=pr.wall_u,
                      wall_un=pr.wall_un,
                      wall_t=pr.wall_t,
                      wall_tn=pr.wall_tn,
                      Twall_bot=pr.Twall_bot,
                      k_fun=pr.k_fun,
                      H_fun=pr.H_fun,
                      G_fun=pr.G_fun)
    return Params(
        pr.Ra, pr.H, pr.H_half_life, pr.eta_law,
        pr.deta_T, pr.eta_b, pr.eta_c, pr.eta_E, pr.eta_T0,
        pr.yield_c, pr.yield_phi, pr.yield_taumax,
        pr.yield_eps_min, pr.yield_damper, pr.eta_const,
        pr.eta_min, pr.eta_max, pr.bc, pr.supg,
        pr.eta_soft, pr.div_penalty, pr.eta_custom,
        eta_multiplier, rho_multiplier,
        pr.shear_modulus,
        wall_u, wall_un, wall_t, wall_tn,
        pr.rho_heating, pr.rho_cp, pr.tosi, pr.Di,
        pr.heating_adiabatic, pr.heating_dissipation,
        pr.refstate, pr.rho_ref_weight,
        pr.compress_p, pr.compress_gamma,
        pr.Twall_top, Float64(Twall_bot), pr.side_thermal,
        pr.Twall_left, pr.Twall_right, pr.deviatoric,
        pr.latent_L, pr.latent_mode,
        pr.comp_Ad, pr.comp_Ed, pr.comp_Vd,
        pr.comp_As, pr.comp_Es, pr.comp_Vs,
        pr.comp_n, pr.comp_Tcut, pr.comp_eps_min, pr.comp_rule,
        pr.yield_c_grad, pr.yield_mu_grad,
        pr.weak_f, pr.weak_eps_ref, pr.weak_heal_time, pr.weak_mode,
        pr.wall_bc, pr.eta_ref, pr.maxwell_corotation,
        pr.comp_B, pr.deta_C,
        pr.top_thermal, pr.bot_thermal, pr.qwall_top, pr.qwall_bot,
        pr.robin_alpha_top, pr.robin_alpha_bot,
        k_fun, H_fun, G_fun,
        pr.peierls_A, pr.peierls_E, pr.peierls_V,
        pr.peierls_sigma, pr.peierls_p, pr.peierls_q, pr.peierls_n,
        pr.maxwell_vep, pr.maxwell_corot_load,
        pr.grain_m, pr.grain_p, pr.grain_k, pr.grain_E, pr.grain_V,
        pr.grain_recryst, pr.grain_min, pr.grain_max, pr.grain_d0)
end

function _bind_params_time(pr::Params, t::Float64)
    return _copy_params(pr;
                        eta_multiplier=_bind_time_fn(pr.eta_multiplier, t),
                        rho_multiplier=_bind_time_fn(pr.rho_multiplier, t),
                        wall_u=_bind_time_tuple(pr.wall_u, t),
                        wall_un=_bind_time_tuple(pr.wall_un, t),
                        wall_t=_bind_time_tuple(pr.wall_t, t),
                        wall_tn=_bind_time_tuple(pr.wall_tn, t),
                        H_fun=_bind_time_fn(pr.H_fun, t))
end

# Stage V2: build a `Params` clone carrying material-derived `k_fun`/`H_fun`
# closures while preserving every other field verbatim.
function _with_kH_params(pr::Params,
                         k_fn::Union{Nothing,Function},
                         H_fn::Union{Nothing,Function})
    return _copy_params(pr; k_fun=k_fn, H_fun=H_fn)
end

# Thread-safe lithology volume-fraction evaluation at physical point `(x, y)`.
function _eval_mm_weights(sq::SemQuad,
                          comp_fields::Union{Nothing,Vector{Vector{Float64}}},
                          x::Float64, y::Float64,
                          leaves::Set{NTuple{3,Int}}, nmat::Int)
    w = Vector{Float64}(undef, nmat)
    if comp_fields === nothing
        fill!(w, 0.0)
        w[1] = 1.0
        return w
    end
    nc = length(comp_fields)
    cvals = Vector{Float64}(undef, nc)
    @inbounds for m in 1:nc
        cvals[m] = _semquad_eval_at(sq, comp_fields[m], x, y, leaves)
    end
    return material_weights!(w, cvals, nmat)
end

# Stage W1: top-level helpers for 2-D multi-lithology ThermoTable driving and
# initial_refine composite AMR (kept top-level to avoid nested closure / Box
# compile-time blowup inside `_run_semquad_simulation`, V3-BUG-017).
function _make_mm_thermo_buoy(mm_loc::MaterialModel, sq_loc::SemQuad,
                              cf_loc::Union{Nothing,Vector{Vector{Float64}}},
                              nm_loc::Int, pr_loc::Params,
                              cur_g::AbstractGeometry,
                              th_vec::Vector{Float64},
                              lvs::Set{NTuple{3,Int}})
    sc = mm_loc.scale::MantleScales
    rmul = pr_loc.rho_multiplier
    is_box = cur_g isa CartesianBox
    c_buoy = -pr_loc.Ra / (sc.rho0 * sc.alpha * sc.dT)
    c_dth = -pr_loc.Ra / (sc.rho0 * sc.alpha)
    buoy_fn = (x, y) -> begin
        h = is_box ? y : height(cur_g, x, y)
        T_nd = (is_box ? semquad_base_T(pr_loc, h) :
                semquad_base_T(pr_loc, cur_g, x, y)) +
               _semquad_eval_at(sq_loc, th_vec, x, y, lvs)
        Tk, Pp = _mm_thermo_TP(pr_loc, mm_loc, T_nd, h)
        w = _eval_mm_weights(sq_loc, cf_loc, x, y, lvs, nm_loc)
        mix = material_mix_thermo(mm_loc, w, Tk, Pp)
        rho_ref_si = _mm_thermo_ref_rho(pr_loc, is_box ? nothing : cur_g,
                                        mm_loc, x, y, h, Pp)
        val = c_buoy * (mix.rho - rho_ref_si)
        rmul === nothing ? val : val * rmul(x, y)
    end
    dbuoy_fn = (x, y) -> begin
        h = is_box ? y : height(cur_g, x, y)
        T_nd = (is_box ? semquad_base_T(pr_loc, h) :
                semquad_base_T(pr_loc, cur_g, x, y)) +
               _semquad_eval_at(sq_loc, th_vec, x, y, lvs)
        Tk, Pp = _mm_thermo_TP(pr_loc, mm_loc, T_nd, h)
        w = _eval_mm_weights(sq_loc, cf_loc, x, y, lvs, nm_loc)
        mix = material_mix_thermo(mm_loc, w, Tk, Pp)
        val = c_dth * mix.drho_dT
        rmul === nothing ? val : val * rmul(x, y)
    end
    return buoy_fn, dbuoy_fn
end

function _make_mm_thermo_energy(mm_loc::MaterialModel, sq_loc::SemQuad,
                                cf_loc::Union{Nothing,Vector{Vector{Float64}}},
                                nm_loc::Int, pr_loc::Params,
                                cur_g::AbstractGeometry,
                                lvs::Set{NTuple{3,Int}})
    sc = mm_loc.scale::MantleScales
    is_box = cur_g isa CartesianBox
    inv_rcp0 = 1.0 / (sc.rho0 * sc.cp)
    inv_ra0 = 1.0 / (sc.rho0 * sc.alpha)
    rcp_fn = (x, y, Tq) -> begin
        h = is_box ? y : height(cur_g, x, y)
        Tk, Pp = _mm_thermo_TP(pr_loc, mm_loc, Tq, h)
        w = _eval_mm_weights(sq_loc, cf_loc, x, y, lvs, nm_loc)
        material_mix_thermo(mm_loc, w, Tk, Pp).rho_cp * inv_rcp0
    end
    ar_fn = (x, y, Tq) -> begin
        h = is_box ? y : height(cur_g, x, y)
        Tk, Pp = _mm_thermo_TP(pr_loc, mm_loc, Tq, h)
        w = _eval_mm_weights(sq_loc, cf_loc, x, y, lvs, nm_loc)
        mix = material_mix_thermo(mm_loc, w, Tk, Pp)
        (mix.rho * mix.alpha) * inv_ra0
    end
    return rcp_fn, ar_fn
end

function _initial_refine_composite_eta(sq::SemQuad, qt::Quadtree, pr::Params,
                                       theta::Vector{Float64},
                                       amr_weights::Union{Nothing,NamedTuple},
                                       tracers, tracer_projection::Symbol,
                                       tracer_clamp, dg_fields, pass::Int,
                                       phases::Vector{PhaseTransition},
                                       material_model, fs_top::Bool, fs_bot::Bool)
    ux0 = zeros(Float64, sq.N)
    comp_ir = nothing
    if tracers !== nothing
        sw_ir = copy(tracers)
        relocate_tracers!(sw_ir, sq)
        comp_ir = [project_tracers_to_semquad(sw_ir, sq, qt; field=m,
                                              method=tracer_projection,
                                              clamp_bounds=tracer_clamp)
                   for m in 1:size(sw_ir.C, 1)]
    elseif dg_fields !== nothing && pass == 1
        dg_ir = dg_fields isa DGField ? DGField[dg_fields] : dg_fields
        if all(f -> length(f.leaves) == length(sq.leaves), dg_ir)
            comp_ir = [dg_to_semquad(f, sq, qt; clamp_bounds=f.bounds) for f in dg_ir]
        end
    end
    return semquad_composite_indicator(
        sq, qt;
        weights=(amr_weights === nothing ? (theta=1.0, velocity=1.0) : amr_weights),
        theta=theta, ux=ux0, uz=ux0, comp=comp_ir,
        pr=pr, phases=phases, material_model=material_model,
        fs_top=fs_top, fs_bot=fs_bot)
end

# Stage W2: top-level VEP trial-stress return-mapping helpers (kept top-level
# to avoid nested closure compile blowup inside `_run_semquad_simulation`).
function _vep_eta_bounds(pr::Params, mm::Union{Nothing,MaterialModel})
    inv_ref = 1.0 / pr.eta_ref
    if mm !== nothing
        emin = minimum(s.eta_min for s in mm.materials)
        emax = maximum(s.eta_max for s in mm.materials)
        return (isfinite(emin) ? emin * inv_ref : -Inf,
                isfinite(emax) ? emax * inv_ref : Inf)
    end
    return (isfinite(pr.eta_min) ? pr.eta_min * inv_ref : -Inf,
            isfinite(pr.eta_max) ? pr.eta_max * inv_ref : Inf)
end

function _vep_yield_at(pr::Params, mm::Union{Nothing,MaterialModel},
                       sq::SemQuad, cf::Union{Nothing,Vector{Vector{Float64}}},
                       nm::Int, lvs::Set{NTuple{3,Int}},
                       x::Float64, y::Float64, h::Float64,
                       pq::Float64, chiv::Float64)
    inv_ref = 1.0 / pr.eta_ref
    if mm !== nothing
        w = _eval_mm_weights(sq, cf, x, y, lvs, nm)
        ty, ed = _material_mix_yield_stress(mm, w, pq, h, chiv)
        return (isfinite(ty) ? ty * inv_ref : Inf, ed * inv_ref)
    end
    ty = semquad_yield_stress(pq, h, chiv, pr)
    return (isfinite(ty) ? ty * inv_ref : Inf, pr.yield_damper * inv_ref)
end

function _vep_yield_nodes(sq::SemQuad, sp::Union{SemQuad,SemDGP}, pr::Params,
                          cur_geom::AbstractGeometry,
                          pv::Vector{Float64},
                          chi_v::Union{Nothing,Vector{Float64}},
                          mm::Union{Nothing,MaterialModel},
                          cf::Union{Nothing,Vector{Vector{Float64}}},
                          nm::Int, lvs::Set{NTuple{3,Int}})
    N = sq.N
    is_box = cur_geom isa CartesianBox
    ty_nodes = Vector{Float64}(undef, N)
    dm_nodes = Vector{Float64}(undef, N)
    @inbounds for g in 1:N
        x, y = sq.coords[g]
        h = is_box ? y : height(cur_geom, x, y)
        pq = _semquad_eval_at(sp, pv, x, y, lvs)
        cv = chi_v === nothing ? 0.0 : chi_v[g]
        ty, dm = _vep_yield_at(pr, mm, sq, cf, nm, lvs, x, y, h, pq, cv)
        ty_nodes[g] = ty
        dm_nodes[g] = dm
    end
    return ty_nodes, dm_nodes
end

function _vep_pure_viscous_fn(sq::SemQuad, pr::Params,
                              cur_geom::AbstractGeometry,
                              th::Vector{Float64},
                              ux::Vector{Float64}, uz::Vector{Float64},
                              mm::Union{Nothing,MaterialModel},
                              cf::Union{Nothing,Vector{Vector{Float64}}},
                              nm::Int, grain_d::Union{Nothing,Vector{Float64}},
                              comp_eta_active::Bool,
                              log_deta_C_vec::Vector{Float64},
                              lvs::Set{NTuple{3,Int}})
    is_box = cur_geom isa CartesianBox
    mulf = pr.eta_multiplier
    inv_ref = 1.0 / pr.eta_ref
    inv_d0 = 1.0 / pr.grain_d0
    dmin = pr.grain_min; dmax = pr.grain_max
    return (x, y) -> begin
        h = is_box ? y : height(cur_geom, x, y)
        T = (is_box ? Tbar(y, pr.H) : semquad_base_T(pr, cur_geom, x, y)) +
            _semquad_eval_at(sq, th, x, y, lvs)
        dr = grain_d === nothing ? 1.0 :
             clamp(_semquad_eval_at(sq, grain_d, x, y, lvs), dmin, dmax) * inv_d0
        e = if mm !== nothing
            ed = semquad_strain_rate_at(sq, ux, uz, x, y, lvs)
            w = _eval_mm_weights(sq, cf, x, y, lvs, nm)
            _material_mix_viscous_eta(mm, w, T, h, ed; d_ratio=dr)
        elseif pr.eta_law === :composite
            ed = semquad_strain_rate_at(sq, ux, uz, x, y, lvs)
            eta_composite_at(T, ed, h, pr; d_ratio=dr)[1]
        else
            eta_at(T, h, pr)[1]
        end
        mulf === nothing || (e *= mulf(x, y))
        if comp_eta_active && cf !== nothing
            ex = 0.0
            @inbounds for m in eachindex(log_deta_C_vec)
                log_deta_C_vec[m] == 0.0 && continue
                ex += log_deta_C_vec[m] * _semquad_eval_at(sq, cf[m], x, y, lvs)
            end
            e *= exp(ex)
        end
        e * inv_ref
    end
end

function _vep_flow_closures(sq::SemQuad, sp::Union{SemQuad,SemDGP}, pr::Params,
                            cur_geom::AbstractGeometry,
                            ux::Vector{Float64}, uz::Vector{Float64},
                            pv::Vector{Float64},
                            chi_v::Union{Nothing,Vector{Float64}},
                            txx::Vector{Float64}, tyy::Vector{Float64},
                            txy::Vector{Float64}, dt::Float64,
                            eta_visc_fn::Function, G_val,
                            mm::Union{Nothing,MaterialModel},
                            cf::Union{Nothing,Vector{Vector{Float64}}},
                            nm::Int, lvs::Set{NTuple{3,Int}})
    is_box = cur_geom isa CartesianBox
    emin, emax = _vep_eta_bounds(pr, mm)
    corot = pr.maxwell_corot_load
    use_exact = pr.maxwell_corotation === :exact
    eta_v_nodes = _nodal_eta(eta_visc_fn, sq)
    G_nodes = G_val isa Function ? Float64[G_val(x, y) for (x, y) in sq.coords] : G_val
    ty_nodes, dm_nodes = _vep_yield_nodes(sq, sp, pr, cur_geom, pv, chi_v,
                                          mm, cf, nm, lvs)
    st = vep_nodal_state(sq, ux, uz, txx, tyy, txy, eta_v_nodes, G_nodes, dt,
                         ty_nodes; eta_damper=dm_nodes, eta_min=emin,
                         eta_max=emax, corotate=corot,
                         corotation=pr.maxwell_corotation)
    eta_vep_fn = (x, y) -> begin
        h = is_box ? y : height(cur_geom, x, y)
        ev = eta_visc_fn(x, y)::Float64
        Gq = G_val isa Function ? Float64(G_val(x, y)) : Float64(G_val)
        eh_xx, eh_yy, eh_xy, wxy, _ = _semquad_ehat_spin_at(sq, ux, uz, x, y, lvs)
        t_xx = _semquad_eval_at(sq, txx, x, y, lvs)
        t_yy = _semquad_eval_at(sq, tyy, x, y, lvs)
        t_xy = _semquad_eval_at(sq, txy, x, y, lvs)
        if corot
            t_xx, t_yy, t_xy = use_exact ?
                maxwell_stress_corotate_exact(t_xx, t_yy, t_xy, wxy, dt) :
                maxwell_stress_corotate(t_xx, t_yy, t_xy, wxy, dt)
        end
        pq = _semquad_eval_at(sp, pv, x, y, lvs)
        cv = chi_v === nothing ? 0.0 : _semquad_eval_at(sq, chi_v, x, y, lvs)
        ty, dm = _vep_yield_at(pr, mm, sq, cf, nm, lvs, x, y, h, pq, cv)
        vep_return_map(eh_xx, eh_yy, eh_xy, t_xx, t_yy, t_xy,
                       ev, Gq, dt, ty; eta_damper=dm,
                       eta_min=emin, eta_max=emax).eta_vep
    end
    return eta_vep_fn, (st.el_xx, st.el_yy, st.el_xy)
end

function _vep_newton_factories(sq::SemQuad, sp::Union{SemQuad,SemDGP}, pr::Params,
                               cur_geom::AbstractGeometry,
                               txx::Vector{Float64}, tyy::Vector{Float64},
                               txy::Vector{Float64}, dt::Float64, G_val,
                               mm::Union{Nothing,MaterialModel},
                               cf::Union{Nothing,Vector{Vector{Float64}}},
                               nm::Int, grain_d::Union{Nothing,Vector{Float64}},
                               comp_eta_active::Bool,
                               log_deta_C_vec::Vector{Float64},
                               lvs::Set{NTuple{3,Int}})
    is_box = cur_geom isa CartesianBox
    emin, emax = _vep_eta_bounds(pr, mm)
    corot = pr.maxwell_corot_load
    use_exact = pr.maxwell_corotation === :exact
    N = sq.N
    make_eta = (th, uf, pf, cv) -> begin
        uxv = uf[1:N]; uzv = uf[(N + 1):(2N)]
        pv_use = pf === nothing ? zeros(Float64, sp.N) : pf
        eta_v = _vep_pure_viscous_fn(sq, pr, cur_geom, th, uxv, uzv,
                                     mm, cf, nm, grain_d,
                                     comp_eta_active, log_deta_C_vec, lvs)
        eta_vep, _ = _vep_flow_closures(sq, sp, pr, cur_geom, uxv, uzv,
                                        pv_use, cv, txx, tyy, txy, dt,
                                        eta_v, G_val, mm, cf, nm, lvs)
        # Temperature derivative via chain rule through vep_return_map (zero
        # when unyielding is purely elastic or when yielded without damper).
        dT_f = (x, y) -> begin
            h = is_box ? y : height(cur_geom, x, y)
            Tq = (is_box ? Tbar(y, pr.H) : semquad_base_T(pr, cur_geom, x, y)) +
                 _semquad_eval_at(sq, th, x, y, lvs)
            hT = 1.0e-6
            ev_p = if mm === nothing && pr.eta_law !== :composite
                eta_at(Tq + hT, h, pr)[1] / pr.eta_ref
            else
                eta_v(x, y)::Float64
            end
            ev_m = if mm === nothing && pr.eta_law !== :composite
                eta_at(Tq - hT, h, pr)[1] / pr.eta_ref
            else
                eta_v(x, y)::Float64
            end
            ev_p == ev_m && return 0.0
            Gq = G_val isa Function ? Float64(G_val(x, y)) : Float64(G_val)
            eh_xx, eh_yy, eh_xy, wxy, _ = _semquad_ehat_spin_at(sq, uxv, uzv, x, y, lvs)
            t_xx = _semquad_eval_at(sq, txx, x, y, lvs)
            t_yy = _semquad_eval_at(sq, tyy, x, y, lvs)
            t_xy = _semquad_eval_at(sq, txy, x, y, lvs)
            if corot
                t_xx, t_yy, t_xy = use_exact ?
                    maxwell_stress_corotate_exact(t_xx, t_yy, t_xy, wxy, dt) :
                    maxwell_stress_corotate(t_xx, t_yy, t_xy, wxy, dt)
            end
            pq = _semquad_eval_at(sp, pv_use, x, y, lvs)
            chiv = cv === nothing ? 0.0 : _semquad_eval_at(sq, cv, x, y, lvs)
            ty, dm = _vep_yield_at(pr, mm, sq, cf, nm, lvs, x, y, h, pq, chiv)
            ep = vep_return_map(eh_xx, eh_yy, eh_xy, t_xx, t_yy, t_xy,
                                ev_p, Gq, dt, ty; eta_damper=dm,
                                eta_min=emin, eta_max=emax).eta_vep
            em = vep_return_map(eh_xx, eh_yy, eh_xy, t_xx, t_yy, t_xy,
                                ev_m, Gq, dt, ty; eta_damper=dm,
                                eta_min=emin, eta_max=emax).eta_vep
            (ep - em) / (2.0 * hT)
        end
        return (eta_vep, dT_f, nothing)
    end
    make_elastic = (th, uf, pf, cv) -> begin
        uxv = uf[1:N]; uzv = uf[(N + 1):(2N)]
        pv_use = pf === nothing ? zeros(Float64, sp.N) : pf
        eta_v = _vep_pure_viscous_fn(sq, pr, cur_geom, th, uxv, uzv,
                                     mm, cf, nm, grain_d,
                                     comp_eta_active, log_deta_C_vec, lvs)
        eta_v_nodes = _nodal_eta(eta_v, sq)
        G_nodes = G_val isa Function ? Float64[G_val(x, y) for (x, y) in sq.coords] : G_val
        ty_nodes, dm_nodes = _vep_yield_nodes(sq, sp, pr, cur_geom, pv_use, cv,
                                              mm, cf, nm, lvs)
        st = vep_nodal_state(sq, uxv, uzv, txx, tyy, txy, eta_v_nodes, G_nodes, dt,
                             ty_nodes; eta_damper=dm_nodes, eta_min=emin,
                             eta_max=emax, corotate=corot,
                             corotation=pr.maxwell_corotation)
        return (st.el_xx, st.el_yy, st.el_xy)
    end
    return make_eta, make_elastic
end

function _vep_tracer_yield_fn(sq::SemQuad, sp::Union{SemQuad,SemDGP}, pr::Params,
                              cur_geom::AbstractGeometry,
                              pv::Vector{Float64},
                              chi_v::Union{Nothing,Vector{Float64}},
                              mm::Union{Nothing,MaterialModel},
                              cf::Union{Nothing,Vector{Vector{Float64}}},
                              nm::Int, lvs::Set{NTuple{3,Int}})
    is_box = cur_geom isa CartesianBox
    return (x, y) -> begin
        h = is_box ? y : height(cur_geom, x, y)
        pq = _semquad_eval_at(sp, pv, x, y, lvs)
        cv = chi_v === nothing ? 0.0 : _semquad_eval_at(sq, chi_v, x, y, lvs)
        _vep_yield_at(pr, mm, sq, cf, nm, lvs, x, y, h, pq, cv)[1]
    end
end

@noinline _ss_pN(ss::SemStokes)::Int = ss.sp.N

@noinline function _ss_eval_p(ss::SemStokes, pv::Vector{Float64},
                              x::Float64, y::Float64,
                              leaves::Set{NTuple{3,Int}})::Float64
    return _semquad_eval_at(ss.sp, pv, x, y, leaves)
end

@noinline function _ss_eta_at_vel(sq::SemQuad, th::Vector{Float64},
                                  ux::Vector{Float64}, uz::Vector{Float64},
                                  pv::Vector{Float64}, ss::SemStokes,
                                  chi::Union{Nothing,Vector{Float64}},
                                  x::Float64, y::Float64, pr::Params,
                                  leaves::Set{NTuple{3,Int}})::Float64
    return semquad_eta_at(sq, th, ux, uz, pv, ss.sp, chi, x, y, pr, leaves)
end

@noinline function _ss_eta_at_edot(sq::SemQuad, th::Vector{Float64},
                                   edot::Vector{Float64}, pv::Vector{Float64},
                                   ss::SemStokes,
                                   chi::Union{Nothing,Vector{Float64}},
                                   x::Float64, y::Float64, pr::Params,
                                   leaves::Set{NTuple{3,Int}})::Float64
    return semquad_eta_at(sq, th, edot, pv, ss.sp, chi, x, y, pr, leaves)
end

@noinline function _ss_solve_weakening(sq::SemQuad, ss::SemStokes, qt::Quadtree,
                                       pr::Params, chi::Vector{Float64},
                                       chi_prev::Vector{Float64},
                                       theta_new::Vector{Float64},
                                       ux::Vector{Float64}, uz::Vector{Float64},
                                       pv::Vector{Float64},
                                       dt::Float64, dt_prev::Float64,
                                       firststep::Bool;
                                       advection::Symbol=:galerkin,
                                       chi_src::Union{Nothing,Vector{Float64}}=nothing)
    return solve_semquad_weakening(sq, ss.sp, qt, pr, chi, chi_prev, theta_new,
                                   ux, uz, pv, dt, dt_prev, firststep;
                                   advection=advection, chi_src=chi_src)
end

@noinline function _ss_advance_tracer_plastic!(swarm::TracerSwarm, sq::SemQuad,
                                               ss::SemStokes,
                                               ux::Vector{Float64},
                                               uz::Vector{Float64},
                                               pv::Vector{Float64},
                                               theta::Vector{Float64},
                                               pr::Params, dt::Float64;
                                               material_model=nothing,
                                               nthreads::Int=1)
    return advance_tracer_plastic_strain!(swarm, sq, ss.sp, ux, uz, pv,
                                          theta, pr, dt;
                                          material_model=material_model,
                                          nthreads=nthreads)
end

@noinline function _ss_vep_yield_nodes(sq::SemQuad, ss::SemStokes, pr::Params,
                                       cur_geom::AbstractGeometry,
                                       pv::Vector{Float64},
                                       chi_v::Union{Nothing,Vector{Float64}},
                                       mm::Union{Nothing,MaterialModel},
                                       cf::Union{Nothing,Vector{Vector{Float64}}},
                                       nm::Int, lvs::Set{NTuple{3,Int}})
    return _vep_yield_nodes(sq, ss.sp, pr, cur_geom, pv, chi_v, mm, cf, nm, lvs)
end

@noinline function _ss_vep_flow_closures(sq::SemQuad, ss::SemStokes, pr::Params,
                                         cur_geom::AbstractGeometry,
                                         ux::Vector{Float64}, uz::Vector{Float64},
                                         pv::Vector{Float64},
                                         chi_v::Union{Nothing,Vector{Float64}},
                                         txx::Vector{Float64}, tyy::Vector{Float64},
                                         txy::Vector{Float64}, dt::Float64,
                                         eta_visc_fn::Function, G_val,
                                         mm::Union{Nothing,MaterialModel},
                                         cf::Union{Nothing,Vector{Vector{Float64}}},
                                         nm::Int, lvs::Set{NTuple{3,Int}})
    return _vep_flow_closures(sq, ss.sp, pr, cur_geom, ux, uz, pv, chi_v,
                              txx, tyy, txy, dt, eta_visc_fn, G_val, mm, cf, nm, lvs)
end

@noinline function _ss_vep_newton_factories(sq::SemQuad, ss::SemStokes, pr::Params,
                                            cur_geom::AbstractGeometry,
                                            txx::Vector{Float64}, tyy::Vector{Float64},
                                            txy::Vector{Float64}, dt::Float64, G_val,
                                            mm::Union{Nothing,MaterialModel},
                                            cf::Union{Nothing,Vector{Vector{Float64}}},
                                            nm::Int, grain_d::Union{Nothing,Vector{Float64}},
                                            comp_eta_active::Bool,
                                            log_deta_C_vec::Vector{Float64},
                                            lvs::Set{NTuple{3,Int}})
    return _vep_newton_factories(sq, ss.sp, pr, cur_geom, txx, tyy, txy, dt, G_val,
                                 mm, cf, nm, grain_d, comp_eta_active, log_deta_C_vec, lvs)
end

@noinline function _ss_vep_tracer_yield_fn(sq::SemQuad, ss::SemStokes, pr::Params,
                                           cur_geom::AbstractGeometry,
                                           pv::Vector{Float64},
                                           chi_v::Union{Nothing,Vector{Float64}},
                                           mm::Union{Nothing,MaterialModel},
                                           cf::Union{Nothing,Vector{Vector{Float64}}},
                                           nm::Int, lvs::Set{NTuple{3,Int}})
    return _vep_tracer_yield_fn(sq, ss.sp, pr, cur_geom, pv, chi_v, mm, cf, nm, lvs)
end

# The implementation body (everything from here to the end of the function was
# the body of `run_semquad_simulation` before stage 0.5b1; the only change is
# that `geom` is now a positional, concretely typed argument).
function _run_semquad_simulation(qt::Quadtree, pr::Params,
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
                                # Opt-in max-level refinement fallback; see
                                # `amr_cycle_balanced!`.  Default false keeps
                                # every historical trajectory bit-for-bit.
                                amr_cap_aware::Bool=false,
                                # :theta (default, historical), :velocity,
                                # :both (normalised sum), or :composite
                                # (weighted multi-physics, Stage W1); see src/amr/indicator.jl
                                amr_indicator::Symbol=:theta,
                                amr_weights::Union{Nothing,NamedTuple}=nothing,
                                transfer_mode::Symbol=:nodal,
                                initial_refine::Int=0,
                                theta_ic::Union{Nothing,Function}=nothing,
                                # Stage 0.5b2: the documented annular initial
                                # condition (:none = the caller's theta0).
                                # `:firedrake` is the published paper's Eq. (41)
                                # (linear in r + a 4-fold perturbation), `:aspect`
                                # the ASPECT `spherical hexagonal perturbation`
                                # at angular mode 4.  Both are *total*
                                # temperatures; the driver converts them to the
                                # perturbation `T - Tbar(r)` of the annulus base
                                # state (see `_annulus_ic_theta`).
                                annulus_ic::Symbol=:none,
                                maxsteps::Int=10000,
                                advection::Symbol=:galerkin,
                                ev::Float64=0.0, ev_cmax::Float64=0.052,
                                ev_alpha::Int=2,
                                callback::Union{Nothing,Function}=nothing,
                                hotspot_weight::Float64=0.0, hotspot_frac::Float64=0.5,
                                hotspot_min_level::Int=0, hotspot_mode::Symbol=:theta,
                                hotspot_zmin::Float64=0.0, zero_side_eta::Bool=false, side_strip::Float64=0.05,
                                top_wall_level::Int=0, top_wall_frac::Float64=0.5, cfl::Float64=0.0, dtmax::Float64=Inf,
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
                                mg_smoothing::Symbol=:auto,
                                mg_omega::Union{Nothing,Float64}=nothing,
                                mg_pressure_eta_tol::Float64=SEMQUAD_PRESSURE_DEFAULT_ETA_TOL,
                                mg_threads::Int=1,
                                # Saddle tolerance of the `linear=:mg` solve.
                                # The default is `solve_semquad_stokes_var`'s,
                                # so a run that does not set it is unchanged;
                                # the trajectory benchmark
                                # (`benchmarks/bench_mg_level_cache.jl`) uses
                                # the documented 1e-6.  Inert on every other
                                # `linear` setting.
                                mg_tol::Float64=1.0e-10,
                                stokes_scaling::Symbol=:none,
                                profile_steps::Bool=false,
                                mass_form::Symbol=:anelastic,
                                phases::Vector{PhaseTransition}=PhaseTransition[],
                                latent_scheme::Symbol=:implicit,
                                weak_chi0::Float64=0.0,
                                nu_cbf::Bool=false,
                                extdiag::Bool=false,
                                # Diagnostic-only opt-in: when the per-wall
                                # Nusselt pair is undefined by construction on
                                # a mapped geometry (the H-inclusive base
                                # conductive flux is non-positive at a wall;
                                # H above H_crit ~2.41 on the ring), `:refuse`
                                # (default) keeps the historical loud refusal
                                # and `:nan` fills the two Nu history columns
                                # with NaN instead, with one warning per run.
                                # It changes no trajectory arithmetic and is
                                # not part of `run_config`/the restart guard.
                                nu_undefined::Symbol=:refuse,
                                # G254: report the validity band of the
                                # linearised co-rotational term and warn when
                                # the run leaves it.  Diagnostic only (no
                                # arithmetic result depends on it); silently
                                # does nothing when `shear_modulus = 0`.
                                corotation_guard::Bool=true,
                                # G255: report the material vs effective
                                # viscosity regime (the contrast collapse of the
                                # `eta_eff = 1/(1/eta + 1/(G dt))` cap) once at
                                # the first stress step and once at the end.
                                # Diagnostic only: `false` silences both records
                                # and leaves the run bit-identical; silently
                                # does nothing when `shear_modulus = 0`.
                                regime_report::Bool=true,
                                # G257: the card's dimensional scale set, used
                                # only by the eta_ref report to print the
                                # reference viscosity in Pa s.  `nothing` (the
                                # default) keeps the report dimensionless.
                                eta_ref_scale::Union{Nothing,NamedTuple}=nothing,
                                stokes_tol::Float64=Inf,
                                cfl_tol::Float64=Inf,
                                tavg_start::Float64=Inf,
                                steady_tol::Float64=Inf,
                                steady_window::Int=5,
                                # Stage 0.5c2: include the V_RMS change per
                                # step in the steady criterion (the annulus
                                # benchmark's documented stop condition: both
                                # Nu_T and V_RMS settled for `steady_window`
                                # consecutive steps).  Default false keeps every
                                # pre-0.5c2 card's stopping arithmetic bit for
                                # bit; a run that sets it gets the criterion of
                                # `semquad_steady_step`.
                                steady_vrms::Bool=false,
                                tmin::Float64=0.0,
                                restart_from::String="",
                                # G291: the protocol for a checkpoint written
                                # with other *physics parameter values*
                                # (`restart_physics=:refuse` = stop, the
                                # default; `:allow` = warn once, continue and
                                # reset the first resumed dt to dt0).  It does
                                # not override a numerics/trajectory mismatch,
                                # the geometry or the physics revision.
                                restart_physics::Symbol=:refuse,
                                checkpoint_path::String="",
                                checkpoint_every::Int=0,
                                checkpoint_meta::AbstractDict=Dict{String,Any}(),
                                # Stage U2: thermochemical PIC tracer particles.
                                # Default `nothing` skips every tracer path bit
                                # for bit.
                                tracers::Union{Nothing,TracerSwarm}=nothing,
                                tracer_scheme::Symbol=:rk2,
                                tracer_projection::Symbol=:lumped,
                                tracer_clamp::Union{Nothing,Tuple{Float64,Float64}}=nothing,
                                tracer_min_per_leaf::Int=0,
                                tracer_max_per_leaf::Int=0,
                                tracer_substeps::Int=1,
                                comp_B_fields::Union{Nothing,Vector{Float64}}=nothing,
                                deta_C_fields::Union{Nothing,Vector{Float64}}=nothing,
                                # Stage V2: multi-lithology MaterialModel and
                                # Lagrangian particle-borne history variables.
                                # Defaults `nothing`/`false` skip every V2 path
                                # bit for bit.
                                material_model::Union{Nothing,MaterialModel}=nothing,
                                tracer_history_weak::Bool=false,
                                tracer_history_stress::Bool=false,
                                # Stage V4 / W4: true ALE free-surface controls
                                # (active only when `geom isa FreeSurfaceBox` or
                                # `geom isa FreeSurfaceAnnulus`; completely inert
                                # on CartesianBox and all other static geometries).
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
                                # Stage V5: High-resolution Eulerian compositional
                                # transport (`DGField` locally conservative DG-SEM
                                # with SSP-RK3 + Zhang-Shu limiter, or CG-SEM +
                                # scalar Entropy Viscosity).  Default `nothing`
                                # skips all V5 paths bit for bit.
                                dg_fields::Union{Nothing,DGField,Vector{DGField}}=nothing,
                                dg_cfl::Float64=0.5,
                                dg_limit::Bool=true,
                                comp_ev_fields::Union{Nothing,Vector{Vector{Float64}}}=nothing,
                                comp_ev_c::Float64=0.5,
                                comp_ev_cmax::Float64=0.052,
                                comp_kappa::Float64=0.0,
                                comp_ev_clamp::Union{Nothing,Tuple{Float64,Float64}}=(0.0, 1.0),
                                # Stage W2: microphysical grain-size evolution
                                # controls (inert unless `grain_active(pr)` or
                                # `grain_d0_field !== nothing`).
                                grain_d0_field::Union{Nothing,Vector{Float64}}=nothing,
                                grain_adv_scheme::Symbol=:cn,
                                grain_ev::Float64=0.5,
                                grain_kappa::Float64=0.0,
                                w5_hooks::_W5RunHooks=_NO_W5_HOOKS,
                                # Stage 0 cut 1: the geometry/mapping layer.
                                # The box default keeps every historical card
                                # bitwise unchanged; a mapped geometry (a
                                # validation geometry, or the annulus) is stored
                                # on the spaces and recorded in the checkpoint
                                # config (`geometry=...`), and a restart under
                                # another geometry is refused.
                                verbose::Bool=false) where {G<:AbstractGeometry}
    has_mm = material_model !== nothing
    has_mm_table = has_mm && _model_has_table(material_model)
    fs_active = geom isa FreeSurfaceBox || geom isa FreeSurfaceAnnulus
    cc_model = w5_hooks.core_cooling
    cc_active = cc_model !== nothing
    melt_model = w5_hooks.melting_model
    melt_scales = w5_hooks.melting_scales
    melt_X_H2O = w5_hooks.melting_X_H2O
    melt_active = melt_model !== nothing
    assemble_threads = w5_hooks.assemble_threads
    tracer_threads = w5_hooks.tracer_threads
    dg_threads = w5_hooks.dg_threads
    assemble_threads >= 1 ||
        throw(ArgumentError("assemble_threads must be >= 1, got $assemble_threads"))
    tracer_threads >= 1 ||
        throw(ArgumentError("tracer_threads must be >= 1, got $tracer_threads"))
    dg_threads >= 1 ||
        throw(ArgumentError("dg_threads must be >= 1, got $dg_threads"))
    if cc_active
        pr.bot_thermal === :fixed ||
            throw(ArgumentError("core_cooling requires pr.bot_thermal === :fixed (got :$(pr.bot_thermal))"))
    end
    if melt_active
        melt_scales !== nothing ||
            throw(ArgumentError("melting_model requires melting_scales::MantleScales"))
        (isfinite(melt_X_H2O) && melt_X_H2O >= 0.0) ||
            throw(ArgumentError("melting_X_H2O must be finite and >= 0, got $melt_X_H2O"))
    end
    fs_ale_sm_eff = fs_ale_smoothing !== nothing ? fs_ale_smoothing :
                    (fs_active && geom.harmonic !== nothing ? geom.harmonic.mode : :linear)
    fs_ale_sw_eff = fs_ale_stiff_wall !== nothing ? fs_ale_stiff_wall :
                    (fs_active && geom.harmonic !== nothing ? geom.harmonic.stiff_wall : 0.0)
    if has_mm_table
        isempty(phases) ||
            throw(ArgumentError("MaterialModel with ThermoTable(s) cannot be combined " *
                                "with explicit PhaseTransition entries: phase density " *
                                "jumps are already tabulated in the ThermoTable(s)."))
        !semquad_latent_active(pr, phases) ||
            throw(ArgumentError("MaterialModel with ThermoTable(s) cannot be combined " *
                                "with explicit phase latent heat (pr.latent_L): use " *
                                "MaterialModel(...; table_latent=true) instead."))
        !_model_has_B(material_model) ||
            throw(ArgumentError("MaterialModel with ThermoTable(s) cannot be combined " *
                                "with nonzero MaterialSpec.B: compositional density " *
                                "contrasts are computed directly from the per-lithology ThermoTable(s)."))
    end
    if !has_mm && !fs_active
        pr.eta_law in (:expT, :expTz, :arrhenius, :tosi, :composite) ||
            throw(ArgumentError("run_semquad_simulation requires eta_law=:expT, " *
                                ":expTz, :arrhenius, :tosi or :composite"))
    else
        pr.eta_law in (:const, :expT, :expTz, :arrhenius, :tosi, :composite) ||
            throw(ArgumentError("run_semquad_simulation: invalid eta_law=:$((pr.eta_law))"))
    end
    if fs_active
        (isfinite(fs_theta) && 0.0 <= fs_theta <= 1.0) ||
            throw(ArgumentError("fs_theta must be in [0, 1] (got $fs_theta)"))
        (isfinite(fs_gamma_top) && fs_gamma_top >= 0.0) ||
            throw(ArgumentError("fs_gamma_top must be finite and >= 0 (got $fs_gamma_top)"))
        (isfinite(fs_gamma_bot) && fs_gamma_bot >= 0.0) ||
            throw(ArgumentError("fs_gamma_bot must be finite and >= 0 (got $fs_gamma_bot)"))
        (isfinite(fs_kappa_surf) && fs_kappa_surf >= 0.0) ||
            throw(ArgumentError("fs_kappa_surf must be finite and >= 0 (got $fs_kappa_surf)"))
        fs_scheme in (:kinematic, :semi_implicit, :euler) ||
            throw(ArgumentError("fs_scheme must be :kinematic, :semi_implicit or :euler (got :$fs_scheme)"))
        fs_ale_sm_eff in (:linear, :laplace, :weighted_laplace) ||
            throw(ArgumentError("fs_ale_smoothing must be :linear, :laplace, or :weighted_laplace (got :$fs_ale_sm_eff)"))
        (isfinite(fs_ale_sw_eff) && fs_ale_sw_eff >= 0.0) ||
            throw(ArgumentError("fs_ale_stiff_wall must be finite and >= 0 (got $fs_ale_sw_eff)"))
        resolved_wbc = ntuple(i -> pr.wall_bc[i] === :same ? pr.bc : pr.wall_bc[i], 4)
        top_widx = geom isa FreeSurfaceAnnulus ? 2 : 4
        bot_widx = geom isa FreeSurfaceAnnulus ? 1 : 3
        if fs_top && resolved_wbc[top_widx] !== :open
            throw(ArgumentError("$(geometry_name(geom)) with fs_top=true requires top/outer wall :open " *
                                "(wall_bc[$top_widx] = :open in Params; got :$(resolved_wbc[top_widx]))"))
        end
        if fs_bot && resolved_wbc[bot_widx] !== :open
            throw(ArgumentError("$(geometry_name(geom)) with fs_bot=true requires bottom/inner wall :open " *
                                "(wall_bc[$bot_widx] = :open in Params; got :$(resolved_wbc[bot_widx]))"))
        end
    end
    tracer_scheme in (:rk2, :rk4) ||
        throw(ArgumentError("tracer_scheme must be :rk2 or :rk4, got :$tracer_scheme"))
    tracer_projection in (:lumped, :cell_average) ||
        throw(ArgumentError("tracer_projection must be :lumped or :cell_average, got :$tracer_projection"))
    tracer_substeps >= 1 ||
        throw(ArgumentError("tracer_substeps must be >= 1, got $tracer_substeps"))
    tracer_min_per_leaf >= 0 && tracer_max_per_leaf >= 0 ||
        throw(ArgumentError("tracer_min_per_leaf and tracer_max_per_leaf must be >= 0"))
    steady_window >= 1 ||
        throw(ArgumentError("steady_window must be >= 1"))
    # Stage 0.5c1: the periodic seam is a tree feature and the closing map a
    # geometry feature.  A mismatch would silently run a half-glued topology
    # (wall rows on the seam, or T = 0/T = 1 identified on a wedge), so it is
    # refused before any setup work.
    check_seam_compat(qt, geom)
    # G257: the optional dimensional scale set of the eta_ref report.  It is
    # only multiplied into physical viscosities (Pa s), but a malformed one
    # would silently print a NaN/Inf, so validate it up front.
    if eta_ref_scale !== nothing
        (eta_ref_scale isa NamedTuple &&
         all(k -> haskey(eta_ref_scale, k) && isfinite(eta_ref_scale[k]) &&
                  eta_ref_scale[k] > 0.0,
             (:rho, :g, :alpha, :dT, :d, :kappa))) ||
            throw(ArgumentError("eta_ref_scale must be `nothing` or a NamedTuple " *
                                "with positive finite entries rho, g, alpha, dT, " *
                                "d, kappa (the dimensional scale set of the " *
                                "card, used to report the reference viscosity in " *
                                "Pa s)"))
    end
    mass_form in (:anelastic, :boussinesq) ||
        throw(ArgumentError("mass_form must be :anelastic or :boussinesq"))
    # Diagnostic-only switch of the per-step Nu history columns (see the
    # `nu_undefined` docstring paragraph and `_nu_pair_or_nan`): validated here
    # so a typo fails before the setup work.
    nu_undefined in (:refuse, :nan) ||
        throw(ArgumentError("nu_undefined must be :refuse (default: the " *
                            "undefined mapped Nusselt pair throws) or :nan " *
                            "(opt-in: fill the two Nu history columns with NaN " *
                            "when the mapped base wall reference is " *
                            "non-positive), got :$nu_undefined"))
    # Forwarded verbatim to `solve_semquad_stokes_var`; validated here so a typo
    # fails before the setup work instead of inside the first Stokes solve.
    linear in (:direct, :schur_cg, :mg, :lagged, :auto) ||
        throw(ArgumentError("linear must be :direct, :schur_cg, :mg, :lagged " *
                            "or :auto"))
    # Same contract as `linear`: validated here, so a typo fails before the
    # setup work instead of inside the first Stokes solve.
    stokes_scaling in SEMSTOKES_SCALINGS ||
        throw(ArgumentError("stokes_scaling must be :none or :equilibrated"))
    mg_smoothing in (:auto, :uniform, :taper) ||
        throw(ArgumentError("mg_smoothing must be :auto, :uniform or :taper"))
    (mg_omega === nothing || 0.0 < mg_omega < 1.0) ||
        throw(ArgumentError("mg_omega must be in (0,1) or `nothing`"))
    tavg_start >= 0.0 ||
        throw(ArgumentError("tavg_start must be >= 0"))
    0.0 < pic_relax <= 1.0 ||
        throw(ArgumentError("pic_relax must be in (0, 1]"))
    0.0 <= pic_eta_relax <= 1.0 ||
        throw(ArgumentError("pic_eta_relax must be in [0, 1]"))
    0.0 < pic_u_relax <= 1.0 ||
        throw(ArgumentError("pic_u_relax must be in (0, 1]"))
    if pr.eta_law === :tosi && maxpic > 1
        # Measured: with the strain-rate weakening of the Tosi law, iterating
        # the Picard loop inside one step grows u until the CFL bound (which is
        # computed at iteration 1) is violated and the energy solve diverges.
        # Even pic_u_relax = 0.3 does not prevent it.  The lagged scheme
        # (maxpic = 1) reproduces the reference trajectory to 5-8%, so require
        # it explicitly instead of diverging silently.
        throw(ArgumentError("eta_law=:tosi requires maxpic=1 (lagged viscosity); " *
                            "iterating within a step diverges"))
    end
    pic_div_window >= 0 ||
        throw(ArgumentError("pic_div_window must be >= 0"))
    pic_div_factor > 1.0 ||
        throw(ArgumentError("pic_div_factor must be > 1"))
    pic_mode in (:picard, :newton) ||
        throw(ArgumentError("pic_mode must be :picard or :newton"))
    latent_scheme in (:implicit, :lagged) ||
        throw(ArgumentError("latent_scheme must be :implicit or :lagged"))
    0.0 <= weak_chi0 <= 1.0 ||
        throw(ArgumentError("weak_chi0 must be in [0, 1]"))
    pic_reject_max >= 0 ||
        throw(ArgumentError("pic_reject_max must be >= 0"))
    0.0 <= pic_reject_clamp < 1.0 ||
        throw(ArgumentError("pic_reject_clamp must be in [0, 1)"))
    pic_reject_res > 1.0 ||
        throw(ArgumentError("pic_reject_res must be > 1"))
    newton_maxit >= 1 || throw(ArgumentError("newton_maxit must be >= 1"))
    newton_krylov >= 1 || throw(ArgumentError("newton_krylov must be >= 1"))
    newton_restart >= 1 || throw(ArgumentError("newton_restart must be >= 1"))
    newton_ls >= 1 || throw(ArgumentError("newton_ls must be >= 1"))
    newton_geo_safety >= 0.0 ||
        throw(ArgumentError("newton_geo_safety must be >= 0"))
    if pic_mode === :newton
        # Stage V1: the per-step Newton path supports `linear=:direct`,
        # `linear=:mg` (matrix-free Newton-Krylov + GMG), and `linear=:auto`,
        # on both `CartesianBox` and mapped geometries (including PolarAnnulus),
        # with per-wall velocity/traction BCs (including `:open` and `(x, y, t)`
        # closures), TALA/ALA `refstate`, `compress_p`, `deviatoric=true`,
        # `H_half_life`, `nu_cbf`, `eta_ref`, and `eta_multiplier`.
        (linear === :direct || linear === :mg || linear === :auto) ||
            throw(ArgumentError("pic_mode=:newton supports linear=:direct, " *
                                "linear=:mg or linear=:auto (got linear=:$linear)"))
    end
    max_leaves >= 1 || throw(ArgumentError("max_leaves must be >= 1"))
    # These three switches decide which physics the run advances; they are
    # evaluated here (they are pure functions of `pr`) because the mapped-run
    # restriction below must refuse the paths that are still box-only, before any
    # setup work.  The fields they unlock are initialised further down.
    yielding = yield_active(pr) || (has_mm && _model_has_yield(material_model))
    weak = weak_active(pr) && !tracer_history_weak
    has_G_fun = pr.G_fun !== nothing || (has_mm && _model_has_G(material_model))
    stress = pr.shear_modulus > 0.0 || has_G_fun
    vep_rm_active = (pr.maxwell_vep === :return_mapping) && stress && yielding
    grain_on = grain_active(pr) || grain_d0_field !== nothing
    grain_adv_scheme in (:cn, :be, :bdf2) ||
        throw(ArgumentError("grain_adv_scheme must be :cn, :be or :bdf2, got :$grain_adv_scheme"))
    (isfinite(grain_ev) && grain_ev >= 0.0) ||
        throw(ArgumentError("grain_ev must be finite and >= 0, got $grain_ev"))
    (isfinite(grain_kappa) && grain_kappa >= 0.0) ||
        throw(ArgumentError("grain_kappa must be finite and >= 0, got $grain_kappa"))
    if tracer_history_stress && !stress
        throw(ArgumentError("tracer_history_stress=true requires shear_modulus > 0, " *
                            "G_fun, or a MaterialModel with shear_modulus > 0"))
    end
    # Stage 0 cut 5: a mapped geometry now runs the fixed-mesh direct **and**
    # multigrid time loop.  Cut 6 additionally routes the adaptive machinery
    # (transfer, indicator, the balanced cycle, wall strips, level limits and the
    # strain-rate reconstructions) through the geometry, so a mapped card may now
    # run `initial_refine > 0`, `amr_every > 0` and the strain-rate-dependent
    # law paths.
    #
    # What is still refused on a mapped geometry is refused because it is **not
    # correct yet**, never because it is unimplemented plumbing:
    #   * `symmetry=:x` -- the mirror is logical-x.  On the box logical x is the
    #     physical x; under a map it is not a physical symmetry (on the annulus it
    #     is the radial direction, so it would mirror the hot boundary layer onto
    #     the cold one).  GEOM_DESIGN §6.5/§8 risk 12 requires the annulus to run
    #     `symmetry=:none`; the AMR mirror passes are pure logical-topology code
    #     and would be *legal* but meaningless on a mapped mesh, and the design
    #     refuses it rather than letting a mapped tree silently acquire a mirror
    #     invariant.  Lift only with a geometry hook that declares the logical
    #     mirror a physical symmetry of that geometry (stage 0.5 decision).
    #   * the Cartesian-y AMR policies (`top_wall_level`, `hotspot_weight`,
    #     `hotspot_min_level`, `zero_side_eta`) -- their wall rows, temperature
    #     bins and side strips are written in the physical Cartesian y/x, not in
    #     `height`; the annulus stage re-expresses them (or drops them).
    #   * the per-step Newton path -- the mapped Newton tangent (`_semquad_jvp_ku`)
    #     was added additively in cut 3 but has no mapped gate yet (cut-3 design
    #     entry C9), so the mapped driver uses Picard.
    #   * the Cartesian-y physics wiring of the reference state / density hook
    #     (`refstate`, `rho_multiplier`) -- the annulus stage re-evaluates those
    #     closures at `height`; the mapped energy assembly of cut 3 already does
    #     for its own closures, but the driver's buoyancy load does not.
    # The strain-rate reconstructions of `driver/strain_rate.jl` are mapped by cut
    # 6 (the box bodies are verbatim), so `:tosi`, `:composite`, yielding and
    # strain weakening are allowed on a mapped geometry in this cut.  The Maxwell
    # stress history is *not* (see the refusal below): only its advance is mapped.
    if !(geom isa CartesianBox)
        gname = geometry_name(geom)
        (linear === :direct || linear === :mg || linear === :auto) ||
            throw(ArgumentError("a mapped geometry ($gname) supports " *
                                "linear=:direct, :mg and :auto in this stage " *
                                "(got linear=:$linear): :schur_cg and :lagged " *
                                "have no mapped gate in the suite, so they are " *
                                "not part of the supported mapped card set.  " *
                                "This is a gate-coverage restriction, not a " *
                                "known box-arithmetic defect: the stage-0.5 fix " *
                                "campaign measured both paths on the annulus " *
                                "ring in a scratch worktree with the guard " *
                                "lifted, and the state agreed with linear=:direct " *
                                "to 1e-12 relative (:lagged) and to its " *
                                "iteration tolerance (:schur_cg)" *
                                ".  Pass " *
                                "linear=:direct, linear=:mg or linear=:auto."))
        symmetry === :none ||
            throw(ArgumentError("a mapped geometry ($gname) does not support " *
                                "symmetry=:x: the mirror is logical-x, which is " *
                                "not a physical symmetry under a mapped geometry " *
                                "(GEOM_DESIGN §6.5/§8 risk 12); on the annulus " *
                                "it is the radial direction.  The logical " *
                                "topology code is correct but the policy is " *
                                "meaningless, so it stays refused by design in " *
                                "stage 0 (a geometry that declares logical-x a " *
                                "physical symmetry would lift it).  Pass " *
                                "symmetry=:none."))
        (top_wall_level == 0 && hotspot_weight == 0.0 &&
         hotspot_min_level == 0 && !zero_side_eta) ||
            throw(ArgumentError("a mapped geometry ($gname) does not support " *
                                "the Cartesian-y AMR policies " *
                                "(top_wall_level, hotspot_weight/" *
                                "hotspot_min_level, zero_side_eta) in stage 0 " *
                                "cut 6: their wall rows and temperature bins are " *
                                "physical Cartesian y/x criteria, while the " *
                                "mapped AMR works in `height`.  Pass " *
                                "top_wall_level=0, hotspot_weight=0.0, " *
                                "hotspot_min_level=0 and zero_side_eta=false."))
    end
    if geom isa PolarAnnulus || geom isa FreeSurfaceAnnulus
        # ------------------------------------------------------------------
        # Stage 0.5b1 / Stage U1: the annulus physics contract.
        # ------------------------------------------------------------------
        # * The closures take the nondimensional height h in [0,1]: the gap is
        #   the length unit of Ra and of every depth law (ANNULUS_REFS §4.1/§4.4,
        #   the stage-0.5a gap contract), so the geometry must have R1-R0 = 1.
        #   The published radii give 1 + 2^-52 in Float64, hence the tolerance.
        abs((geom.R1 - geom.R0) - 1.0) <= 1.0e-12 ||
            throw(ArgumentError("the annulus physics requires R1 - R0 = 1: the " *
                                "nondimensional height the closures take is " *
                                "h = r - R0 in [0,1], i.e. the gap is the length " *
                                "unit of Ra and of every depth law" *
                                ".  Got " *
                                "R1 - R0 = $(geom.R1 - geom.R0) for R0 = " *
                                "$(geom.R0), R1 = $(geom.R1); build the card with " *
                                "gap-1 radii (the published benchmark is " *
                                "R0 = 1.22, R1 = 2.22)."))
        # * A closed periodic ring has no angular boundary at all (the seam
        #   sides are an interior identification, not walls), so
        #   `side_thermal=:fixed` is topologically undefined on a ring.  A
        #   bounded wedge (`seam=:wall`) has two physical radial boundaries and
        #   supports both `:insulating` and `:fixed`.
        if _geom_periodic(geom) && pr.side_thermal !== :insulating
            throw(ArgumentError("a periodic annulus ring does not support " *
                                "side_thermal=:fixed: the periodic seam is an " *
                                "interior identification, not a boundary wall.  " *
                                "Keep side_thermal=:insulating on a ring (or " *
                                "use a bounded wedge with seam=:wall)."))
        end
    elseif geom isa AxisymmetricShell
        abs((geom.R1 - geom.R0) - 1.0) <= 1.0e-12 ||
            throw(ArgumentError("the axisymmetric spherical shell physics requires " *
                                "R1 - R0 = 1: the nondimensional height is " *
                                "h = r - R0 in [0, 1].  Got R1 - R0 = $(geom.R1 - geom.R0) " *
                                "for R0 = $(geom.R0), R1 = $(geom.R1)."))
    end
    pressure in (:continuous, :discontinuous) ||
        throw(ArgumentError("pressure must be :continuous or :discontinuous (got :$pressure)"))
    # One warning per run, before any setup work, when the opt-in `:nan` mode is
    # actually needed.  This is a property of (geometry, H), not of a step: the
    # warning therefore appears exactly once per run and no state is kept.
    if nu_undefined === :nan && !_nu_pair_defined(geom, pr)
        bot_ref, top_ref = semquad_base_wall_refs(pr, geom)
        @warn "nu_undefined=:nan: the per-wall Nusselt pair is undefined on " *
              "$(geometry_name(geom)) with H=$(pr.H).  The H-inclusive base " *
              "conductive flux -dTbar/dh at the two walls is " *
              "($(bot_ref), $(top_ref)); the pair needs both positive (the " *
              "inner circle reverses sign above H_crit ~ 2.4127 for " *
              "R0=1.22/R1=2.22).  The two Nu history columns (3, 4) are NaN " *
              "for this run and the steady-state criterion cannot fire; " *
              "T_max/V_rms/meanT stay valid.  Pass nu_undefined=:refuse (the " *
              "default) to fail loudly instead."
    end
    initial_refine >= 0 || throw(ArgumentError("initial_refine must be >= 0"))
    max_level >= 1 || throw(ArgumentError("max_level must be >= 1"))
    wall_min_level >= 0 || throw(ArgumentError("wall_min_level must be >= 0"))
    0.0 < wall_strip < 0.5 || throw(ArgumentError("wall_strip must be in (0, 0.5)"))
    amr_indicator in (:theta, :velocity, :both, :composite) ||
        throw(ArgumentError("amr_indicator must be :theta, :velocity, :both or :composite"))
    amr_weights !== nothing && _validate_amr_weights(amr_weights)
    symmetry in (:none, :x) ||
        throw(ArgumentError("symmetry must be :none or :x"))
    amr_hysteresis >= 0 ||
        throw(ArgumentError("amr_hysteresis must be >= 0"))
    amr_cap_aware && !amr_coarsen_gate &&
        throw(ArgumentError("amr_cap_aware requires amr_coarsen_gate=true: " *
                            "the legacy gate-off coarsening branch has no " *
                            "mark-protection hook for the fallback marks"))
    transfer_mode in (:nodal, :l2) ||
        throw(ArgumentError("transfer_mode must be :nodal or :l2"))
    checkpoint_every >= 0 ||
        throw(ArgumentError("checkpoint_every must be >= 0"))
    # G291: validated here, so a typo fails before the setup work instead of at
    # the restart comparison; `_restart_guard` repeats the check for direct
    # library calls.
    restart_physics in (:refuse, :allow) ||
        throw(ArgumentError("restart_physics must be :refuse or :allow (got " *
                            ":$restart_physics): :refuse (the default) stops a " *
                            "restart whose physics differs from the checkpoint, " *
                            ":allow continues it deliberately with one warning " *
                            "and a reset first time step."))
    # Settings that change the trajectory.  They are stored in the checkpoint
    # and validated on restart, so a resumed run cannot silently continue with
    # a different AMR/physics/time-integration setup.
    # Radiogenic decay `H_half_life` is supported on both Picard and Newton
    # transient paths (`heating_scale = 2^(-(t+dt)/H_half_life)`).
    if isfinite(pr.H_half_life)
        (mass_form in (:boussinesq, :anelastic)) ||
            throw(ArgumentError("H_half_life requires mass_form=:boussinesq or :anelastic"))
    end

    # P0 part 1 (AUDIT_VV F8): validate the time window and the step controls
    # before any setup work.  Before this guard `dt0 < 0` integrated backwards
    # (t = -0.002 after two steps, finite output, no error) and `dtmax < dt0`
    # silently clamped the first step.  `tstop = 0` is the documented build-only
    # sentinel and is accepted **only** with `maxsteps = 0` (G274 (v) relies on
    # it: a card-validity probe that must not integrate); any run that actually
    # integrates needs `tstop > 0`.
    # `tstop = Inf` is a supported sentinel: with `cfl > 0` (adaptive dt) or an
    # explicit `maxsteps` the step count is the only stop criterion and the
    # historical cards use `tstop = Inf` for it (G213/G221/G256/G257/G265/G280).
    # `tstop = NaN` is refused (any comparison would silently never stop).
    !isnan(tstop) && tstop >= 0.0 ||
        throw(ArgumentError("tstop must be a non-NaN value >= 0 (got " *
            "tstop=$tstop): a negative stop time would integrate the run " *
            "backwards."))
    (tstop > 0.0 || tstop == Inf || maxsteps == 0) ||
        throw(ArgumentError("tstop must be > 0 (or Inf: stop on maxsteps) " *
            "when the run integrates (got tstop=$tstop, maxsteps=$maxsteps): " *
            "the time loop would never advance.  Pass tstop > 0 or Inf, or " *
            "maxsteps = 0 for a build-only run."))
    isfinite(dt0) && dt0 > 0.0 ||
        throw(ArgumentError("dt0 must be finite and > 0 (got dt0=$dt0): a " *
            "negative or zero first step integrates backwards or stalls the " *
            "time loop."))
    dtmax >= dt0 ||
        throw(ArgumentError("dtmax must be >= dt0 (got dt0=$dt0, " *
            "dtmax=$dtmax): the first step would exceed the documented maximum " *
            "step and the step-control clamp would silently shrink it."))
    isfinite(dtmin) && dtmin > 0.0 ||
        throw(ArgumentError("dtmin must be finite and > 0 (got dtmin=$dtmin): " *
            "a zero/negative floor defeats the CFL step control."))
    maxsteps >= 0 ||
        throw(ArgumentError("maxsteps must be >= 0 (got maxsteps=$maxsteps)"))

    # Every setting that changes the trajectory is recorded in one dictionary:
    # the checkpoint stores it and the restart guard compares it.  The builder
    # and the guard live in `restart_guard.jl`; the keywords they read are
    # forwarded here.
    run_config = _run_config(pr;
                             amr_every=amr_every, refine_frac=refine_frac,
                             coarsen_frac=coarsen_frac, amr_passes=amr_passes,
                             max_leaves=max_leaves, max_level=max_level,
                             wall_min_level=wall_min_level,
                             wall_strip=wall_strip, symmetry=symmetry,
                             transfer_mode=transfer_mode,
                             amr_hysteresis=amr_hysteresis,
                             amr_coarsen_gate=amr_coarsen_gate,
                             amr_cap_aware=amr_cap_aware,
                             amr_indicator=amr_indicator,
                             amr_weights=amr_weights,
                             hotspot_weight=hotspot_weight,
                             hotspot_frac=hotspot_frac,
                             hotspot_min_level=hotspot_min_level,
                             hotspot_mode=hotspot_mode,
                             hotspot_zmin=hotspot_zmin,
                             zero_side_eta=zero_side_eta,
                             side_strip=side_strip,
                             top_wall_level=top_wall_level,
                             top_wall_frac=top_wall_frac,
                             advection=advection, ev=ev, ev_cmax=ev_cmax,
                             ev_alpha=ev_alpha, maxpic=maxpic,
                             pic_tol=pic_tol, pic_relax=pic_relax,
                             pic_mode=pic_mode, pic_reject=pic_reject,
                             cfl=cfl, dtmax=dtmax, dtmin=dtmin,
                             mass_form=mass_form,
                             stokes_scaling=stokes_scaling,
                             latent_scheme=latent_scheme, phases=phases,
                             weak_chi0=weak_chi0, geom=geom, pressure=pressure,
                             fs_ale_smoothing=fs_ale_sm_eff,
                             fs_ale_stiff_wall=fs_ale_sw_eff,
                             core_cooling=cc_model,
                             melting_model=melt_model,
                             melting_X_H2O=melt_X_H2O)
    # The restart guard: load the checkpoint, refuse another physics revision,
    # warn for a key-less file, compare the configuration and check theta; it
    # returns the resumed state (the arguments unchanged when there is none).
    # `restart_physics` is the G291 protocol for a checkpoint written with other
    # physics parameter values: `:refuse` throws (default), `:allow` warns once
    # and reports `physics_changed`, which resets the first resumed dt below.
    guard = _restart_guard(qt, p, theta0, run_config, restart_from;
                           restart_physics=restart_physics)
    restart = guard.restart
    physics_changed = guard.physics_changed
    qt = guard.qt
    p = guard.p
    theta0 = guard.theta0
    T_cmb_cur = pr.Twall_bot
    q_cmb_prev = nothing
    T_cmb_hist = nothing
    if cc_active
        cc_m = cc_model::CoreCoolingModel
        T_cmb_cur = (restart !== nothing && hasproperty(restart, :T_cmb) &&
                     restart.T_cmb !== nothing) ? Float64(restart.T_cmb) : cc_m.T_cmb0
        q_cmb_prev = (restart !== nothing && hasproperty(restart, :q_cmb_prev) &&
                      restart.q_cmb_prev !== nothing) ? Float64(restart.q_cmb_prev) : nothing
        T_cmb_hist = Float64[T_cmb_cur]
    end
    fs_geom_ref = fs_active ? Ref{G}(geom) : nothing
    if restart !== nothing && fs_geom_ref !== nothing &&
       hasproperty(restart, :free_surface) && restart.free_surface !== nothing
        fs_geom_ref[] = restart.free_surface::G
    end
    ss = make_semstokes(qt, p; geom=(fs_geom_ref === nothing ? geom : fs_geom_ref[]),
                        pressure=pressure)
    sq = ss.su
    length(theta0) == sq.N ||
        throw(ArgumentError("theta0 has $(length(theta0)) entries, mesh needs $(sq.N)"))
    # Stage 0.5b2: the documented annular initial condition.  Both benchmark
    # initial conditions are **total** temperatures (linear in r plus a 4-fold
    # perturbation vanishing on both circles); the solver's variable is the
    # perturbation `theta = T - Tbar(r)`, so the IC is resampled through the
    # geometry's base state and exposed through the same `theta_ic` hook the AMR
    # re-sampling uses (a refined tree gets the analytic IC again, not a
    # transferred coarse field).  A resumed run carries theta in the checkpoint,
    # so the startup knob is refused with `restart_from`.
    if annulus_ic !== :none
        (geom isa PolarAnnulus || geom isa FreeSurfaceAnnulus) ||
            throw(ArgumentError("annulus_ic=$(annulus_ic) needs the annulus " *
                                "geometry: pass geom=:annulus with " *
                                "annulus_R0/annulus_R1/annulus_Phi (or a " *
                                "PolarAnnulus / FreeSurfaceAnnulus object).  Got $(geometry_name(geom))."))
        theta_ic === nothing ||
            throw(ArgumentError("annulus_ic=$(annulus_ic) builds theta0 from " *
                                "the documented total temperature, so it cannot " *
                                "be combined with a theta_ic(x,y) perturbation " *
                                "closure.  Pass exactly one initial condition."))
        restart === nothing ||
            throw(ArgumentError("annulus_ic=$(annulus_ic) is a startup initial " *
                                "condition and cannot be combined with " *
                                "restart_from: the resumed checkpoint carries " *
                                "theta.  Drop annulus_ic, or restart without it."))
        pr_ic_use = cc_active ? _copy_params(pr; Twall_bot=T_cmb_cur) : pr
        icfun = (x, y) -> _annulus_ic_theta(annulus_ic, geom, pr_ic_use, x, y)
        theta0 = [Float64(icfun(x, y)) for (x, y) in sq.coords]
        theta_ic = icfun
    end
    # F5 guard (driver entry): the initial/resumed temperature field must be
    # finite.  Before this guard a NaN in theta reached the Stokes solve through
    # the buoyancy load and failed 5.8 s later with a bare SingularException
    # (AUDIT_VV F5, robustness.log line 31).
    _require_finite!(theta0, "theta0 (the initial temperature perturbation)",
                     "the driver entry, after restart/annulus_ic resolution")
    # theta0 is the perturbation T-Tbar, so its wall value is Twall - Tbar(wall).
    # For the Boussinesq base (Twall_top=0, Twall_bot=1, Tbar(1)=0, Tbar(0)=1)
    # this is zero, and a nonzero theta0 at a wall is a mistake (it creates a
    # spurious boundary layer and silently invalidates adaptive-vs-static
    # comparisons).  Keep that guard.  With a reference state the wall value is
    # generally nonzero and a cold start (theta0 = 0 there) is a legitimate
    # initial condition, so only the zero-target case is enforced.  The wall of a
    # mapped geometry is a level set of the physical height, and the base state
    # is a function of the height (cut 3 convention), so the guard evaluates
    # `height(g,x,y)`; on the box that accessor is `y` exactly.  Stage 0.5b1:
    # the base temperature is the geometry's base state at the point (the
    # annulus: the radial log/H profile; the box: `Tbar(y,H)` verbatim).
    Tbot_init_chk = cc_active ? T_cmb_cur : pr.Twall_bot
    for gid in 1:sq.N
        x = sq.coords[gid][1]
        y = sq.coords[gid][2]
        h = geom isa CartesianBox ? y : height(geom, x, y)
        wall = (h <= 1.0e-14 && pr.bot_thermal === :fixed) ? Tbot_init_chk :
               ((h >= 1.0 - 1.0e-14 && pr.top_thermal === :fixed) ? pr.Twall_top : NaN)
        isnan(wall) && continue
        target = wall - semquad_base_T(pr, geom, x, y)
        if target == 0.0 && abs(theta0[gid]) > 1.0e-12
            throw(ArgumentError("theta0 is the perturbation T-Tbar and must " *
                                "vanish on the top/bottom walls; node $gid at " *
                                "y=$y has theta0=$(theta0[gid])"))
        end
    end
    theta = copy(theta0)
    # Hysteresis state of the balanced AMR cycle.  It is a local of this call,
    # not a module global: a fresh run starts with an empty cooldown, so it is
    # deterministic and cannot inherit another run's state in the same process.
    # It is created here (before `initial_refine`), restored from the checkpoint
    # further down, passed explicitly to every cycle (the `initial_refine` cycle,
    # `_amr_step!`) and to both checkpoint writes, and returned in the result as
    # `cooldown`.
    # Standard Boussinesq walls have `Twall - base_T == 0` identically; keep the
    # historical `zero_walls=true` path bit-for-bit there, and preserve nonzero
    # wall targets (`Twall - base_T`, e.g. with a reference state, custom wall
    # temperatures, `:flux`/`:robin` walls, or dynamic `core_cooling` where
    # `T_cmb(t)` evolves away from `1.0`, V3-BUG-005) across `initial_refine`
    # and in-loop AMR passes.
    zero_walls_theta = (!cc_active && pr.refstate === nothing &&
                        pr.bot_thermal === :fixed &&
                        pr.top_thermal === :fixed && pr.Twall_bot == 1.0 &&
                        pr.Twall_top == 0.0)
    cooldown_state = AmrCooldown()
    if restart === nothing
        # `initial_refine` runs the balanced cycle -- the only adaptive policy --
        # on the initial condition, with the indicator and the wall-row protect
        # set the first in-loop pass builds in `semquad_amr_passes!`.  The
        # cooldown is the run-local state created above, so a fresh run never
        # inherits earlier state; the time-loop setup below replaces it with a
        # fresh state again for a restart-free start, so the pre-refinement state
        # is not carried into the time loop (each pass still pays its hysteresis,
        # which is what an equal in-loop pass sequence would do).
        for pass in 1:initial_refine
        length(qt.leaves) < max_leaves || break
        # At t = 0 the flow is at rest, so the velocity the in-loop pass receives
        # from the Stokes solve is identically zero.  Pass that zero field
        # explicitly instead of the undefined `ux`/`uz` the old code read here:
        # `:velocity` then sees an all-zero indicator and the cycle returns
        # without refining (there is no velocity error to resolve yet), and
        # `:both` reduces to `:theta` *exactly* (jt + 0), so its initial mesh is
        # the theta one.  That reduction is correct behaviour at rest, not a
        # missing refinement; `run.jl`'s time loop passes the real velocity.
        if amr_indicator === :theta
            eta = semquad_gradient_jump(sq, qt, theta)
        elseif amr_indicator === :composite
            eta = _initial_refine_composite_eta(
                sq, qt, pr, theta, amr_weights, tracers, tracer_projection,
                tracer_clamp, dg_fields, pass, phases, material_model,
                fs_active && fs_top, fs_active && fs_bot)
        else
            ux0 = zeros(Float64, sq.N)
            eta = amr_indicator === :velocity ?
                  semquad_velocity_jump(sq, qt, ux0, ux0) :
                  semquad_combined_jump(sq, qt, theta, ux0, ux0)
        end
        protect = Set{NTuple{3,Int}}()
        # The wall rows the cycle protects are the geometry's physical Dirichlet
        # walls (stage 0 cut 6: the box's historical y rows; a mapped geometry's
        # `nu_wall_sides`, the annulus's inner/outer circles).  The box branch is
        # the historical body and the historical AMR call, so the box path
        # allocates exactly the pre-cut amount.  Stage-0.5 audit D5: `geom` is a
        # required keyword now; the box branch passes its already-concrete
        # `geom` (no default geometry is constructed, so this stays alloc-free).
        if geom isa CartesianBox
            for lf in qt.leaves
                if lf[3] == 0 || lf[3] == qt.ny0 * (1 << lf[1]) - 1
                    push!(protect, lf)
                end
            end
            amr_cycle_balanced!(qt, eta; refine_frac=refine_frac,
                                coarsen_frac=coarsen_frac,
                                max_level=max_level, max_leaves=max_leaves,
                                symmetry=symmetry, protect=protect,
                                wall_min_level=wall_min_level,
                                wall_strip=wall_strip,
                                cooldown=cooldown_state,
                                hysteresis_cycles=amr_hysteresis,
                                coarsen_gate=amr_coarsen_gate,
                                cap_aware=amr_cap_aware, geom=geom)
            refine_wall_to_min!(qt, wall_min_level; strip=wall_strip,
                                symmetry=symmetry, geom=geom)
        else
            for lf in qt.leaves
                if _amr_wall_leaf(geom, qt, lf)
                    push!(protect, lf)
                end
            end
            amr_cycle_balanced!(qt, eta; refine_frac=refine_frac,
                                coarsen_frac=coarsen_frac,
                                max_level=max_level, max_leaves=max_leaves,
                                symmetry=symmetry, protect=protect,
                                wall_min_level=wall_min_level,
                                wall_strip=wall_strip,
                                cooldown=cooldown_state,
                                hysteresis_cycles=amr_hysteresis,
                                coarsen_gate=amr_coarsen_gate,
                                cap_aware=amr_cap_aware, geom=geom)
            refine_wall_to_min!(qt, wall_min_level; strip=wall_strip,
                                symmetry=symmetry, geom=geom)
        end
        # Hard leaf budget.  The cycle itself does not coarsen a quartet that
        # its Dörfler cut did not select, and 2:1 balancing can still add
        # leaves, so merge the lowest-error complete quartets here (the removed
        # classic budget pass called the fraction cycle with zero fractions,
        # whose guard gave up as soon as the first leaf in indicator order could
        # not be merged).
        if symmetry === :x
            mirror_close!(qt; max_level=max_level)
            balance!(qt; symmetry=:x)
        end
        eta_cap = copy(eta)
        for lf in qt.leaves
            get!(eta_cap, lf, 0.0)
        end
        merged, budget_ok = semquad_enforce_leaf_budget!(
            qt, eta_cap; max_leaves=max_leaves, protect=Set{NTuple{3,Int}}(),
            symmetry=symmetry)
        merged > 0 && verbose &&
            @printf("    AMR budget: merged %d quartets -> %d leaves\n", merged,
                    length(qt.leaves))
        budget_ok || @warn "leaf budget not reachable: $(length(qt.leaves)) leaves > max_leaves=$max_leaves (all remaining quartets are protected or unbalanced)"
        ss2 = make_semstokes(qt, p; geom=geom, pressure=pressure)
        if theta_ic === nothing
            theta = transfer_semquad(sq, theta, ss2.su; mode=transfer_mode,
                                     zero_walls=zero_walls_theta, qt_new=qt)
        else
            theta = [Float64(theta_ic(x, y)) for (x, y) in ss2.su.coords]
            # The wall of a mapped geometry is a level set of the physical
            # height (cut 3 convention); on the box the accessor is `y` exactly.
            # Only force zero on walls whose perturbation target `Twall - base`
            # is zero (standard Boussinesq); with a reference state or custom
            # wall temperatures, preserve `theta_ic`'s wall values verbatim.
            if zero_walls_theta
                for gid in 1:ss2.su.N
                    x = ss2.su.coords[gid][1]
                    y = ss2.su.coords[gid][2]
                    h = geom isa CartesianBox ? y : height(geom, x, y)
                    (h <= 1.0e-14 || h >= 1.0 - 1.0e-14) && (theta[gid] = 0.0)
                end
            else
                for gid in 1:ss2.su.N
                    x = ss2.su.coords[gid][1]
                    y = ss2.su.coords[gid][2]
                    h = geom isa CartesianBox ? y : height(geom, x, y)
                    wall = (h <= 1.0e-14 && pr.bot_thermal === :fixed) ? Tbot_init_chk :
                           ((h >= 1.0 - 1.0e-14 && pr.top_thermal === :fixed) ? pr.Twall_top : NaN)
                    isnan(wall) && continue
                    target = wall - semquad_base_T(pr, geom, x, y)
                    target == 0.0 && (theta[gid] = 0.0)
                end
            end
            all(isfinite, theta) ||
                throw(ArgumentError("theta_ic returned a non-finite value"))
        end
        ss = ss2
        sq = ss.su
        # `:auto` may resolve to MG on the new tree, so drop old hierarchies too.
        # Only the per-tree entries are dropped: the per-level cache (G221)
        # keeps the levels whose own leaf set survived the cycle, which is what
        # makes an AMR cycle rebuild only the levels the mesh actually changed.
        (linear === :mg || linear === :auto) && _semquad_mg_drop_tree_entries!()
        end
    end
    hist = Vector{Vector{Float64}}()
    if restart === nothing
        theta_prev = copy(theta)
        dt = dt0
        dt_prev = dt
        t = 0.0
        step = 0
        ux = zeros(Float64, sq.N)
        uz = zeros(Float64, sq.N)
        pv = zeros(Float64, _ss_pN(ss))
    else
        theta = copy(restart.theta)
        theta_prev = copy(restart.theta_prev)
        dt = restart.dt
        dt_prev = restart.dt_prev
        # G291: an intentional physics change continues the stored state under
        # the current equations.  The checkpoint's `dt` was CFL-limited for the
        # checkpoint's (weaker) flow; carrying it into a stronger flow is the
        # inherited-dt blow-up the protocol prevents.  Reset the first resumed
        # step to the live card's `dt0` and make the BDF2 ratio constant-step
        # for that first step; theta_prev and every other field are kept.  A
        # same-physics restart never reaches this branch and stays bit-identical
        # (dt untouched).
        if physics_changed
            dt = dt0
            dt_prev = dt0
            @info "restart physics changed (restart_physics=:allow): the first " *
                  "resumed time step is reset to dt0=$(dt0) (checkpoint dt was " *
                  "$(restart.dt)); theta_prev and the BDF2 history are kept."
        end
        t = restart.t
        step = restart.step
        ux = copy(restart.ux)
        uz = copy(restart.uz)
        pv = copy(restart.pv)
        # A final checkpoint written after the end-of-run diagnostic re-solve
        # carries a velocity that belongs to the final mesh, not to the
        # trajectory: the uninterrupted run would start the next step from the
        # zeros the AMR pass left (the same zeros an in-loop checkpoint stores).
        # The marker is absent on old files and on in-loop checkpoints, so this
        # is a no-op for every historical restart.
        if hasproperty(restart, :velocity_stale) && restart.velocity_stale
            fill!(ux, 0.0); fill!(uz, 0.0); fill!(pv, 0.0)
        end
    end
    # Elementwise EV field of the last energy assembly (nothing when EV is off or
    # the checkpoint predates it); restored for diagnostics, then overwritten by
    # the next step.
    ev_field = (restart !== nothing && ev > 0.0) ? restart.ev : nothing
    velocity_stale = true
    # Hysteresis state of the balanced AMR cycle: this is the run's own local
    # (it replaces the module-global cooldown Ref of the pre-stage-3a driver).  A
    # fresh run starts with an empty cooldown, so it is deterministic and cannot
    # inherit another run's state in the same process.  A checkpoint carries the
    # cooldown (`save_semquad_state`'s optional datasets), and it is restored
    # verbatim so the first AMR cycle after a resume is the one the uninterrupted
    # run would have executed; an old checkpoint without the data loads an empty
    # cooldown, which is exactly the historical restart behaviour
    # The cooldown is state, not configuration:
    # it is not in `run_config` and the restart guard must not compare it.
    cooldown_state =
        (restart !== nothing && restart.cooldown !== nothing) ?
        restart.cooldown : AmrCooldown()

    # P1: running time averages (t >= tavg_start) and steady-state detection.
    avg_n = 0
    avg_sut = 0.0; avg_sub = 0.0; avg_sv = 0.0; avg_st = 0.0
    avg_sut2 = 0.0; avg_sub2 = 0.0; avg_sv2 = 0.0; avg_st2 = 0.0
    steady_count = 0
    Nu_prev = NaN
    # Stage 0.5c2: the V_RMS history of the steady criterion
    # (`steady_vrms = true`); unused on the default path.
    Vr_prev = NaN

    tosi = pr.eta_law === :tosi
    composite = pr.eta_law === :composite
    # Strain-weakening field chi; `nothing` when
    # `weak_active(pr)` is false, in which case every weakening code path is
    # skipped and the run is bit-identical to the pre-weakening behaviour.
    # `chi` is the start-of-step level chi^n, `chi_prev` is chi^(n-1) and
    # `chi_iter` the running nonlinear iterate (the one eta sees).
    chi = nothing
    chi_prev = nothing
    chi_iter = nothing
    if weak
        if restart !== nothing && restart.weak !== nothing
            length(restart.weak) == sq.N ||
                throw(ArgumentError("checkpoint weakening field has " *
                                    "$(length(restart.weak)) entries, mesh " *
                                    "needs $(sq.N)"))
            chi = clamp.(copy(restart.weak), 0.0, 1.0)
            chi_prev = restart.weak_prev === nothing ? copy(chi) :
                       clamp.(copy(restart.weak_prev), 0.0, 1.0)
            length(chi_prev) == sq.N ||
                throw(ArgumentError("checkpoint previous weakening field has " *
                                    "$(length(chi_prev)) entries, mesh needs " *
                                    "$(sq.N)"))
        else
            chi = fill(weak_chi0, sq.N)
            chi_prev = copy(chi)
        end
        chi_iter = copy(chi)
    end
    # Maxwell stress history (2b): three Q2 nodal tensor components `txx`,
    # `tyy`, `txy` on the same scalar layout as `chi`.  `nothing` when
    # `pr.shear_modulus <= 0` (the default), in which case every stress-history
    # code path is skipped and the run is bit-identical to the pre-2b behaviour.
    # They are the *deviatoric* stress: `_advance_maxwell_stress!` projects the
    # strain rate, and the out-of-plane normal stress is implied by trace zero
    # (`tau_zz = -(tau_xx + tau_yy)`), not stored -- no assembly reads it.  They
    # are advanced once per step, and the previous step's value drives the
    # momentum solve through the elastic force term `div(a tau^n)` (2b step 2);
    # they are carried through AMR and the checkpoint exactly like `chi`.
    # (`stress` itself was evaluated with the other two physics switches before
    # the mapped-run restriction above.)
    txx = nothing
    tyy = nothing
    txy = nothing
    if stress
        # A checkpoint written before the stress history existed has none of the
        # three datasets, so `restart.txx` is `nothing`: the history restarts
        # from zero (the only self-consistent choice -- a file without it cannot
        # supply it).  Every file this version writes carries all three.
        any_stress = restart !== nothing &&
                     (restart.txx !== nothing || restart.tyy !== nothing ||
                      restart.txy !== nothing)
        if any_stress
            (restart.txx !== nothing && restart.tyy !== nothing &&
             restart.txy !== nothing) ||
                throw(ArgumentError("checkpoint has a partial Maxwell stress " *
                                    "state: txx/tyy/txy must all be present"))
            length(restart.txx) == sq.N ||
                throw(ArgumentError("checkpoint txx stress field has " *
                                    "$(length(restart.txx)) entries, mesh " *
                                    "needs $(sq.N)"))
            length(restart.tyy) == sq.N ||
                throw(ArgumentError("checkpoint tyy stress field has " *
                                    "$(length(restart.tyy)) entries, mesh " *
                                    "needs $(sq.N)"))
            length(restart.txy) == sq.N ||
                throw(ArgumentError("checkpoint txy stress field has " *
                                    "$(length(restart.txy)) entries, mesh " *
                                    "needs $(sq.N)"))
            txx = copy(restart.txx)
            tyy = copy(restart.tyy)
            txy = copy(restart.txy)
        else
            txx = zeros(Float64, sq.N)
            tyy = zeros(Float64, sq.N)
            txy = zeros(Float64, sq.N)
        end
    end
    # Stage W2: microphysical grain-size field (`nothing` when inactive so every
    # historical run stays bit-for-bit unchanged).
    grain_d = nothing
    grain_d_prev = nothing
    if grain_on
        if restart !== nothing && hasproperty(restart, :grain_size) &&
           restart.grain_size !== nothing
            length(restart.grain_size) == sq.N ||
                throw(ArgumentError("checkpoint grain_size has $(length(restart.grain_size)) " *
                                    "entries, mesh needs $(sq.N)"))
            grain_d = clamp.(copy(restart.grain_size), pr.grain_min, pr.grain_max)
            grain_d_prev = (hasproperty(restart, :grain_size_prev) &&
                            restart.grain_size_prev !== nothing) ?
                           clamp.(copy(restart.grain_size_prev), pr.grain_min, pr.grain_max) :
                           copy(grain_d)
        elseif grain_d0_field !== nothing
            length(grain_d0_field) == sq.N ||
                throw(ArgumentError("grain_d0_field has $(length(grain_d0_field)) entries, " *
                                    "mesh needs $(sq.N)"))
            grain_d = clamp.(copy(grain_d0_field), pr.grain_min, pr.grain_max)
            grain_d_prev = copy(grain_d)
        else
            grain_d = fill(pr.grain_d0, sq.N)
            grain_d_prev = copy(grain_d)
        end
    end
    # Stage U2: thermochemical PIC tracer swarm & projected nodal fields.
    # `swarm === nothing` skips every tracer code path bit for bit.
    swarm = nothing
    comp_fields = nothing
    comp_B_vec = Float64[]
    log_deta_C_vec = Float64[]
    comp_buoy_active = false
    comp_eta_active = false
    if restart !== nothing && hasproperty(restart, :tracers) &&
       restart.tracers !== nothing
        swarm = copy(restart.tracers)
    elseif tracers !== nothing
        swarm = copy(tracers)
    end
    if swarm !== nothing
        ncomp = size(swarm.C, 1)
        if comp_B_fields !== nothing
            length(comp_B_fields) == ncomp ||
                throw(ArgumentError("comp_B_fields has $(length(comp_B_fields)) entries, " *
                                    "swarm has $ncomp fields"))
            comp_B_vec = Float64.(comp_B_fields)
        else
            comp_B_vec = zeros(Float64, ncomp)
            comp_B_vec[1] = pr.comp_B
        end
        if deta_C_fields !== nothing
            length(deta_C_fields) == ncomp ||
                throw(ArgumentError("deta_C_fields has $(length(deta_C_fields)) entries, " *
                                    "swarm has $ncomp fields"))
            all(v -> isfinite(v) && v > 0.0, deta_C_fields) ||
                throw(ArgumentError("all deta_C_fields entries must be finite and > 0"))
            log_deta_C_vec = log.(Float64.(deta_C_fields))
        else
            log_deta_C_vec = zeros(Float64, ncomp)
            log_deta_C_vec[1] = log(pr.deta_C)
        end
        comp_buoy_active = any(v -> v != 0.0, comp_B_vec)
        comp_eta_active = any(v -> v != 0.0, log_deta_C_vec)
        relocate_tracers!(swarm, sq; nthreads=tracer_threads)
        comp_fields = [project_tracers_to_semquad(swarm, sq, qt; field=m,
                                                  method=tracer_projection,
                                                  clamp_bounds=tracer_clamp,
                                                  nthreads=tracer_threads)
                       for m in 1:ncomp]
    end
    melt_idx_dep = 0
    melt_idx_phi = 0
    melt_idx_h2o = nothing
    melt_extracted_total = (melt_active && restart !== nothing &&
                            hasproperty(restart, :melt_extracted) &&
                            restart.melt_extracted !== nothing) ?
                           Float64(restart.melt_extracted) : 0.0
    if melt_active
        swarm !== nothing ||
            throw(ArgumentError("melting_model requires a TracerSwarm with \"depletion\" and \"porosity\" channels"))
        id_dep = findfirst(==("depletion"), swarm.names)
        id_phi = findfirst(==("porosity"), swarm.names)
        (id_dep !== nothing && id_phi !== nothing) ||
            throw(ArgumentError("melting_model requires \"depletion\" and \"porosity\" channels in swarm.names (got $(swarm.names))"))
        melt_idx_dep = id_dep::Int
        melt_idx_phi = id_phi::Int
        melt_idx_h2o = findfirst(==("water"), swarm.names)
        mm_m = melt_model::KatzMeltingModel
        sc_m = melt_scales::MantleScales
        inv_r_a_dT = 1.0 / (sc_m.rho0 * sc_m.alpha * sc_m.dT)
        # Buoyancy convention in `buoyancy.jl`: `fz = fz_th - Ra * comp_buoy`.
        # Positive `drho_melt = rho_s - rho_f` and `drho_dep = rho_fertile - rho_dep`
        # are buoyant (upward force), so their `comp_B_vec` contributions are negative.
        comp_B_vec[melt_idx_phi] -= mm_m.drho_melt * inv_r_a_dT
        comp_B_vec[melt_idx_dep] -= mm_m.drho_dep * inv_r_a_dT
        comp_buoy_active = any(v -> v != 0.0, comp_B_vec)
    end
    # Stage V5: High-resolution Eulerian compositional transport (DG-SEM or
    # CG-SEM + scalar Entropy Viscosity).  Mutually exclusive with PIC tracers.
    dg_vec = if restart !== nothing && hasproperty(restart, :dg_fields) &&
                restart.dg_fields !== nothing
        DGField[deepcopy(f) for f in restart.dg_fields]
    elseif dg_fields !== nothing
        dg_fields isa DGField ? DGField[deepcopy(dg_fields)] :
            DGField[deepcopy(f) for f in dg_fields]
    else
        nothing
    end
    comp_ev_resumed = restart !== nothing && hasproperty(restart, :comp_ev) &&
                      restart.comp_ev !== nothing
    comp_ev_active = comp_ev_resumed || comp_ev_fields !== nothing
    comp_ev_prev = nothing
    n_comp_backends = (swarm !== nothing ? 1 : 0) + (dg_vec !== nothing ? 1 : 0) +
                      (comp_ev_active ? 1 : 0)
    n_comp_backends <= 1 ||
        throw(ArgumentError("tracers, dg_fields, and comp_ev_fields are mutually exclusive compositional backends"))
    if dg_vec !== nothing
        !isempty(dg_vec) || throw(ArgumentError("dg_fields must be non-empty"))
        ncomp = length(dg_vec)
        if comp_B_fields !== nothing
            length(comp_B_fields) == ncomp ||
                throw(ArgumentError("comp_B_fields has $(length(comp_B_fields)) entries, dg_fields has $ncomp"))
            comp_B_vec = Float64.(comp_B_fields)
        else
            comp_B_vec = zeros(Float64, ncomp)
            comp_B_vec[1] = pr.comp_B
        end
        if deta_C_fields !== nothing
            length(deta_C_fields) == ncomp ||
                throw(ArgumentError("deta_C_fields has $(length(deta_C_fields)) entries, dg_fields has $ncomp"))
            all(v -> isfinite(v) && v > 0.0, deta_C_fields) ||
                throw(ArgumentError("all deta_C_fields entries must be finite and > 0"))
            log_deta_C_vec = log.(Float64.(deta_C_fields))
        else
            log_deta_C_vec = zeros(Float64, ncomp)
            log_deta_C_vec[1] = log(pr.deta_C)
        end
        comp_buoy_active = any(v -> v != 0.0, comp_B_vec)
        comp_eta_active = any(v -> v != 0.0, log_deta_C_vec)
        comp_fields = [dg_to_semquad(f, sq, qt; clamp_bounds=f.bounds) for f in dg_vec]
    elseif comp_ev_active
        ev_src = comp_ev_resumed ? restart.comp_ev : comp_ev_fields
        !isempty(ev_src) || throw(ArgumentError("comp_ev_fields must be non-empty"))
        ncomp = length(ev_src)
        for m in 1:ncomp
            length(ev_src[m]) == sq.N ||
                throw(ArgumentError("comp_ev_fields[$m] has $(length(ev_src[m])) entries, mesh needs $(sq.N)"))
        end
        if comp_B_fields !== nothing
            length(comp_B_fields) == ncomp ||
                throw(ArgumentError("comp_B_fields has $(length(comp_B_fields)) entries, comp_ev_fields has $ncomp"))
            comp_B_vec = Float64.(comp_B_fields)
        else
            comp_B_vec = zeros(Float64, ncomp)
            comp_B_vec[1] = pr.comp_B
        end
        if deta_C_fields !== nothing
            length(deta_C_fields) == ncomp ||
                throw(ArgumentError("deta_C_fields has $(length(deta_C_fields)) entries, comp_ev_fields has $ncomp"))
            all(v -> isfinite(v) && v > 0.0, deta_C_fields) ||
                throw(ArgumentError("all deta_C_fields entries must be finite and > 0"))
            log_deta_C_vec = log.(Float64.(deta_C_fields))
        else
            log_deta_C_vec = zeros(Float64, ncomp)
            log_deta_C_vec[1] = log(pr.deta_C)
        end
        comp_buoy_active = any(v -> v != 0.0, comp_B_vec)
        comp_eta_active = any(v -> v != 0.0, log_deta_C_vec)
        comp_fields = [copy(v) for v in ev_src]
        comp_ev_prev = if comp_ev_resumed && hasproperty(restart, :comp_ev_prev) &&
                          restart.comp_ev_prev !== nothing
            [copy(v) for v in restart.comp_ev_prev]
        else
            [copy(v) for v in ev_src]
        end
    end
    # Stage V2/V5: MaterialModel compatibility (works with tracers, dg_fields,
    # or comp_ev_fields) & particle-borne history init.
    mm_nmat = has_mm ? length(material_model.materials) : 0
    if has_mm
        if comp_fields === nothing
            mm_nmat == 1 ||
                throw(ArgumentError("material_model with $mm_nmat materials requires a " *
                                    "compositional backend (tracers, dg_fields, or comp_ev_fields) " *
                                    "with $(mm_nmat - 1) or $mm_nmat fields"))
        else
            nc_s = length(comp_fields)
            (mm_nmat == nc_s || mm_nmat == nc_s + 1) ||
                throw(ArgumentError("material_model has $mm_nmat materials, incompatible " *
                                    "with $nc_s compositional fields " *
                                    "(expected $mm_nmat or $(mm_nmat - 1))"))
        end
        if has_mm_table && comp_buoy_active
            throw(ArgumentError("MaterialModel with ThermoTable(s) cannot be combined " *
                                "with nonzero comp_B / comp_B_fields: compositional density " *
                                "contrasts are computed directly from the per-lithology ThermoTable(s)."))
        end
    end
    if tracer_history_weak
        swarm !== nothing ||
            throw(ArgumentError("tracer_history_weak=true requires a TracerSwarm (pass tracers=...)"))
        if swarm.chi === nothing
            swarm.chi = fill(weak_chi0, length(swarm))
        end
        chi = project_tracer_property_to_semquad(swarm, swarm.chi, sq, qt;
                                                 method=tracer_projection,
                                                 clamp_bounds=(0.0, 1.0),
                                                 nthreads=tracer_threads)
        chi_prev = copy(chi)
        chi_iter = copy(chi)
    end
    if tracer_history_stress
        swarm !== nothing ||
            throw(ArgumentError("tracer_history_stress=true requires a TracerSwarm (pass tracers=...)"))
        if swarm.txx === nothing
            np_s = length(swarm)
            swarm.txx = zeros(Float64, np_s)
            swarm.tyy = zeros(Float64, np_s)
            swarm.txy = zeros(Float64, np_s)
        end
        txx = project_tracer_property_to_semquad(swarm, swarm.txx, sq, qt;
                                                 method=tracer_projection,
                                                 nthreads=tracer_threads)
        tyy = project_tracer_property_to_semquad(swarm, swarm.tyy, sq, qt;
                                                 method=tracer_projection,
                                                 nthreads=tracer_threads)
        txy = project_tracer_property_to_semquad(swarm, swarm.txy, sq, qt;
                                                 method=tracer_projection,
                                                 nthreads=tracer_threads)
    end
    edot_field = nothing
    eta_for_energy = nothing
    W_last = 0.0; U_last = 0.0; bal_last = 0.0
    # Timings of the last `solve_flow!` call for `profile_steps=true`; the Refs
    # keep the closure box-free whether or not profiling is on.
    stokes_ns = Ref(0); work_ns = Ref(0)
    # Viscosity closure of the state the last `solve_flow!` used.  Diagnostics
    # only: the Stokes-failure line reports its eta range.
    # `nothing` before the first solve.
    eta_probe = Ref{Any}(nothing)
    # The same closure *before* the 2a Maxwell effective-viscosity softening.
    # The stress history (2b step 1) advances with the material viscosity, so
    # its Maxwell time is eta/G and not the softened eta_eff/G; `_advance`
    # samples this closure at the nodes after the step has converged.  Only set
    # when `shear_modulus > 0` (the state is `nothing` otherwise).
    eta_base_probe = Ref{Any}(nothing)
    # Co-rotation validity band (G254): run maxima of the three per-step
    # rotations `_advance_maxwell_stress!` returns for the steps that advanced
    # the stress, plus the bookkeeping of the one warning per run.  Pure
    # reporting state: no numeric result reads it, and with `shear_modulus = 0`
    # the stress path never runs (`_advance` is not called), so a G = 0 run pays
    # nothing and logs nothing.
    corot_band = (two_w_dt=0.0, two_taum_w=0.0, resolved_rotation=0.0)
    corot_band_steps = 0
    corot_band_warned = false
    # Maxwell regime (G255): the material/effective viscosity ranges of the last
    # stress step, so the end-of-run record repeats the same measurement as the
    # first-step one.  `nothing` until a stress step has run; with
    # `shear_modulus = 0` (or `regime_report = false`) nothing is computed, so a
    # G = 0 run pays nothing and logs nothing.
    regime_last = nothing
    regime_G_last = pr.shear_modulus
    regime_reported = false
    # eta_ref convention (G257): one report at the first flow solve and one at the
    # end of the run, each a pure measurement of the closure the solve used.  With
    # `Params.eta_ref == 1.0` (the historical convention) nothing is sampled and
    # nothing is logged, so the default path stays bit-identical.
    eta_ref_reported = Ref(false)
    run_ctx = current_context()
    has_tdep = _has_time_dep_closures(pr)
    pr_step = pr

    function _step_G_fun(lvs::Set{NTuple{3,Int}})
        pr.G_fun !== nothing && return pr.G_fun
        if has_mm && _model_has_G(material_model)
            mm_loc = material_model
            cf_loc = comp_fields
            sq_loc = sq
            nm_loc = mm_nmat
            return (x, y) -> material_mix_G(mm_loc,
                                            _eval_mm_weights(sq_loc, cf_loc, x, y,
                                                             lvs, nm_loc))
        end
        return nothing
    end

    function _step_pr_with_mm(pr_t::Params, lvs::Set{NTuple{3,Int}})
        has_mm || return pr_t
        need_k = pr_t.k_fun === nothing && _model_has_var_k(material_model)
        need_H = pr_t.H_fun === nothing && _model_has_var_H(material_model)
        (!need_k && !need_H) && return pr_t
        mm_loc = material_model
        cf_loc = comp_fields
        sq_loc = sq
        nm_loc = mm_nmat
        k_fn = need_k ?
               ((x, y) -> material_mix_k(mm_loc,
                                         _eval_mm_weights(sq_loc, cf_loc, x, y,
                                                          lvs, nm_loc))) :
               pr_t.k_fun
        H_base = pr_t.H
        H_fn = need_H ?
               ((x, y) -> H_base + material_mix_H(mm_loc,
                                                  _eval_mm_weights(sq_loc, cf_loc, x, y,
                                                                   lvs, nm_loc))) :
               pr_t.H_fun
        return _with_kH_params(pr_t, k_fn, H_fn)
    end

    function solve_flow!(; stokes_scaling::Symbol=:none, t_eval::Float64=t)
        pr_loc = has_tdep ? _bind_params_time(pr, t_eval) : pr
        cur_geom = fs_geom_ref === nothing ? geom : fs_geom_ref[]
        leaves = Set(sq.leaves)
        th = theta
        Tfun = (x, y) -> _semquad_eval_at(sq, th, x, y, leaves)
        # With yielding on, the plastic branch needs the strain rate and the
        # pressure of the previous iterate (lagged Picard).  `pic_eta_relax < 1`
        # additionally averages the nodal strain-rate field over the Picard
        # iterations (ASPECT-style damping); the default 1.0 keeps the pointwise
        # evaluation and is bit-identical to the pre-averaging behaviour.
        local eta_fun
        elastic_stress = nothing
        G_fun_loc = has_G_fun ? _step_G_fun(leaves) : nothing
        if vep_rm_active
            eta_visc = _vep_pure_viscous_fn(sq, pr_loc, cur_geom, th, ux, uz,
                                            material_model, comp_fields, mm_nmat,
                                            grain_d, comp_eta_active, log_deta_C_vec,
                                            leaves)
            if melt_active && (melt_model::KatzMeltingModel).alpha_melt > 0.0 && comp_fields !== nothing
                base_mv = eta_visc
                mm_mlt = melt_model::KatzMeltingModel
                phi_mlt = comp_fields[melt_idx_phi]
                eta_visc = (x, y) -> base_mv(x, y) * eta_melt_factor(mm_mlt, _semquad_eval_at(sq, phi_mlt, x, y, leaves))
            end
            eta_base_probe[] = eta_visc
            G_use = G_fun_loc !== nothing ? G_fun_loc : pr_loc.shear_modulus
            eta_fun, elastic_stress = _ss_vep_flow_closures(
                sq, ss, pr_loc, cur_geom, ux, uz, pv, chi_iter,
                txx, tyy, txy, dt, eta_visc, G_use,
                material_model, comp_fields, mm_nmat, leaves)
        else
        if has_mm
            mm_loc = material_model
            cf_mm = comp_fields
            nm_mm = mm_nmat
            chi_mm = chi_iter
            gd_mm = grain_d
            inv_d0_mm = 1.0 / pr.grain_d0
            if pic_eta_relax < 1.0
                ed_new = semquad_strain_rate_field(sq, ux, uz)
                edot_field = edot_field === nothing ? ed_new :
                             blend_field(edot_field, ed_new, pic_eta_relax)
            end
            ed_fld_mm = pic_eta_relax < 1.0 ? edot_field : nothing
            eta_fun = (x, y) -> begin
                local T, h
                if cur_geom isa CartesianBox
                    T = Tbar(y, pr.H) + _semquad_eval_at(sq, th, x, y, leaves)
                    h = y
                else
                    T = semquad_base_T(pr, cur_geom, x, y) +
                        _semquad_eval_at(sq, th, x, y, leaves)
                    h = height(cur_geom, x, y)
                end
                ed = ed_fld_mm === nothing ?
                     semquad_strain_rate_at(sq, ux, uz, x, y, leaves) :
                     _semquad_eval_at(sq, ed_fld_mm, x, y, leaves)
                pq = _ss_eval_p(ss, pv, x, y, leaves)
                chiv = chi_mm === nothing ? 0.0 :
                       _semquad_eval_at(sq, chi_mm, x, y, leaves)
                dr = gd_mm === nothing ? 1.0 :
                     clamp(_semquad_eval_at(sq, gd_mm, x, y, leaves), pr.grain_min, pr.grain_max) * inv_d0_mm
                w = _eval_mm_weights(sq, cf_mm, x, y, leaves, nm_mm)
                material_mix_eta(mm_loc, w, T, h, ed, pq, chiv; d_ratio=dr)
            end
        elseif tosi
            # Tosi et al. (2015) law: needs T, the strain rate and the height.
            # Stage 0.5b1: T is the geometry's base state plus theta and the
            # height argument is `height(g,x,y)` (the box returns exactly
            # `Tbar(y,H)` and `y`, so the historical arithmetic is unchanged).
            if pic_eta_relax >= 1.0
                eta_fun = (x, y) -> begin
                    local T, h
                    if cur_geom isa CartesianBox
                        # Historical box viscosity row (the box path is frozen:
                        # `Tbar(y,H)`/`y`, even with a reference state; see `semquad_eta_at`).
                        T = Tbar(y, pr.H) +
                            _semquad_eval_at(sq, th, x, y, leaves)
                        h = y
                    else
                        T = semquad_base_T(pr, cur_geom, x, y) +
                            _semquad_eval_at(sq, th, x, y, leaves)
                        h = height(cur_geom, x, y)
                    end
                    ed = semquad_strain_rate_at(sq, ux, uz, x, y, leaves)
                    semquad_eta_tosi(T, ed, h, pr.tosi)[1]
                end
            else
                ed_new = semquad_strain_rate_field(sq, ux, uz)
                edot_field = edot_field === nothing ? ed_new :
                             blend_field(edot_field, ed_new, pic_eta_relax)
                eta_fun = (x, y) -> begin
                    local T, h
                    if cur_geom isa CartesianBox
                        T = Tbar(y, pr.H) +
                            _semquad_eval_at(sq, th, x, y, leaves)
                        h = y
                    else
                        T = semquad_base_T(pr, cur_geom, x, y) +
                            _semquad_eval_at(sq, th, x, y, leaves)
                        h = height(cur_geom, x, y)
                    end
                    ed = _semquad_eval_at(sq, edot_field, x, y, leaves)
                    semquad_eta_tosi(T, ed, h, pr.tosi)[1]
                end
            end
        elseif yielding
            if pic_eta_relax >= 1.0
                eta_fun = (x, y) -> _ss_eta_at_vel(sq, th, ux, uz, pv, ss,
                                                   chi_iter, x, y, pr, leaves)
            else
                ed_new = semquad_strain_rate_field(sq, ux, uz)
                edot_field = edot_field === nothing ? ed_new :
                             blend_field(edot_field, ed_new, pic_eta_relax)
                eta_fun = (x, y) -> _ss_eta_at_edot(sq, th, edot_field, pv,
                                                    ss, chi_iter, x, y, pr,
                                                    leaves)
            end
        elseif composite
            # Diffusion + dislocation (+ optional Peierls + grain-size) creep:
            # the law needs the strain rate, so it is evaluated from the current
            # (lagged) velocity; `pic_eta_relax < 1` averages the nodal strain-rate
            # field over the Picard iterations (ASPECT-style damping).
            gd_c = (grain_d !== nothing && pr.grain_m > 0.0) ? grain_d : nothing
            inv_d0_c = 1.0 / pr.grain_d0
            if pic_eta_relax >= 1.0
                eta_fun = (x, y) -> begin
                    local T, h
                    if cur_geom isa CartesianBox
                        # Historical box viscosity row (frozen).
                        T = Tbar(y, pr.H) +
                            _semquad_eval_at(sq, th, x, y, leaves)
                        h = y
                    else
                        T = semquad_base_T(pr, cur_geom, x, y) +
                            _semquad_eval_at(sq, th, x, y, leaves)
                        h = height(cur_geom, x, y)
                    end
                    ed = semquad_strain_rate_at(sq, ux, uz, x, y, leaves)
                    e, cl = gd_c === nothing ? eta_composite_at(T, ed, h, pr) :
                            eta_composite_at(T, ed, h, pr;
                                             d_ratio=clamp(_semquad_eval_at(sq, gd_c, x, y, leaves),
                                                           pr.grain_min, pr.grain_max) * inv_d0_c)
                    pic_diag && _count_eta_clamp(cl, run_ctx)
                    e
                end
            else
                ed_new = semquad_strain_rate_field(sq, ux, uz)
                edot_field = edot_field === nothing ? ed_new :
                             blend_field(edot_field, ed_new, pic_eta_relax)
                eta_fun = (x, y) -> begin
                    local T, h
                    if cur_geom isa CartesianBox
                        T = Tbar(y, pr.H) +
                            _semquad_eval_at(sq, th, x, y, leaves)
                        h = y
                    else
                        T = semquad_base_T(pr, cur_geom, x, y) +
                            _semquad_eval_at(sq, th, x, y, leaves)
                        h = height(cur_geom, x, y)
                    end
                    ed = _semquad_eval_at(sq, edot_field, x, y, leaves)
                    e, cl = gd_c === nothing ? eta_composite_at(T, ed, h, pr) :
                            eta_composite_at(T, ed, h, pr;
                                             d_ratio=clamp(_semquad_eval_at(sq, gd_c, x, y, leaves),
                                                           pr.grain_min, pr.grain_max) * inv_d0_c)
                    pic_diag && _count_eta_clamp(cl, run_ctx)
                    e
                end
            end
        else
            eta_fun = (x, y) -> semquad_eta_at(sq, th, x, y, pr, leaves)
        end
        # Weak-zone hook: one multiplicative factor on whatever the law returned,
        # so no law has to know about it.  `nothing` (the default) leaves the
        # closure untouched, bit for bit.
        if pr_loc.eta_multiplier !== nothing
            base_eta = eta_fun
            mulf = pr_loc.eta_multiplier
            eta_fun = (x, y) -> base_eta(x, y) * mulf(x, y)
        end
        # Stage U2: compositional viscosity factor `prod_m deta_C_m^(C_m(x,y))`.
        # Skipped completely when `comp_fields === nothing` or all factors are 1.
        if comp_eta_active && comp_fields !== nothing
            base_ceta = eta_fun
            cf_eta = comp_fields
            ldc = log_deta_C_vec
            eta_fun = (x, y) -> begin
                exponent = 0.0
                @inbounds for m in eachindex(ldc)
                    ldc[m] == 0.0 && continue
                    exponent += ldc[m] * _semquad_eval_at(sq, cf_eta[m], x, y, leaves)
                end
                base_ceta(x, y) * exp(exponent)
            end
        end
        if melt_active && (melt_model::KatzMeltingModel).alpha_melt > 0.0 && comp_fields !== nothing
            base_meta = eta_fun
            mm_mlt = melt_model::KatzMeltingModel
            phi_mlt = comp_fields[melt_idx_phi]
            eta_fun = (x, y) -> base_meta(x, y) * eta_melt_factor(mm_mlt, _semquad_eval_at(sq, phi_mlt, x, y, leaves))
        end
        # G257: the Rayleigh-number reference viscosity.  `eta_ref` is the
        # viscosity the Ra is defined with, in the units the law returns, so the
        # flow solve uses eta/eta_ref in the same wrapper chain as the weak-zone
        # multiplier and the Maxwell closure below: rescaling the law by c and
        # eta_ref by c cancels exactly, while rescaling the law alone does not.
        # `eta_ref == 1.0` (the default) skips the wrapper, so every historical
        # run stays bit-identical.
        if pr.eta_ref != 1.0
            base_ref = eta_fun
            eta_ref_value = pr.eta_ref
            eta_fun = (x, y) -> base_ref(x, y) / eta_ref_value
        end
        # Maxwell relaxation in the effective-viscosity form.  The step enters, so
        # the closure is rebuilt every step; `shear_modulus <= 0` (the default)
        # skips it and leaves the law bit-identical.
        if G_fun_loc !== nothing
            eta_base_probe[] = eta_fun
            base_ve = eta_fun
            G_cl = G_fun_loc
            eta_fun = (x, y) -> begin
                e = base_ve(x, y)
                Gv = G_cl(x, y)::Float64
                Gv <= 0.0 ? e : 1.0 / (1.0 / e + 1.0 / (Gv * dt))
            end
            G_nodes = Float64[G_cl(x, y) for (x, y) in sq.coords]
            if pr_loc.maxwell_corot_load
                wxy_l = semquad_spin_component(sq, ux, uz)
                elastic_stress = maxwell_force_stress(
                    txx, tyy, txy, _nodal_eta(base_ve, sq), dt, G_nodes;
                    wxy=wxy_l, corotation=pr_loc.maxwell_corotation)
            else
                elastic_stress = maxwell_force_stress(
                    txx, tyy, txy, _nodal_eta(base_ve, sq), dt, G_nodes)
            end
        elseif pr.shear_modulus > 0.0
            # The stress history (2b step 1) relaxes on the *material* Maxwell
            # time eta/G, so keep the law before the softening below.
            eta_base_probe[] = eta_fun
            base_ve = eta_fun
            Gv = pr.shear_modulus
            eta_fun = (x, y) -> begin
                e = base_ve(x, y)
                1.0 / (1.0 / e + 1.0 / (Gv * dt))
            end
            if pr_loc.maxwell_corot_load
                wxy_l = semquad_spin_component(sq, ux, uz)
                elastic_stress = maxwell_force_stress(
                    txx, tyy, txy, _nodal_eta(base_ve, sq), dt, Gv;
                    wxy=wxy_l, corotation=pr_loc.maxwell_corotation)
            else
                elastic_stress = maxwell_force_stress(
                    txx, tyy, txy, _nodal_eta(base_ve, sq), dt, Gv)
            end
        end
        end # if vep_rm_active ... else ...
        eta_for_energy = eta_fun
        # Buoyancy (stage 0.5b1): `+Ra rho alpha theta grad h`, with `grad h` the
        # direction opposite gravity.  On the box this is the historical vertical
        # `fz = Ra T` with `fx = 0` (the box branch of `_semquad_buoyancy_load` is
        # the historical closure verbatim); on a mapped geometry both Cartesian
        # components are non-zero — for the annulus `f = Ra theta e_r`, the
        # radially outward buoyancy of the perturbation.  The conduction base
        # state is not part of the load: the Boussinesq perturbation formulation
        # subtracts it with the hydrostatic pressure it balances, so `theta = 0`
        # is force-free (checked by the annulus hydrostatic gate).  Density hook
        # (G248) and phase-transition anomalies are inside the same upward
        # scalar, so they follow `grad h` too.
        comp_buoy_fn = nothing
        mm_B_active = has_mm && _model_has_B(material_model)
        if mm_B_active || (comp_buoy_active && comp_fields !== nothing)
            cf_b = comp_fields
            cbv = comp_B_vec
            mm_b = material_model
            nm_b = mm_nmat
            has_cb = comp_buoy_active && comp_fields !== nothing
            comp_buoy_fn = (x, y) -> begin
                s = 0.0
                if mm_B_active
                    s += material_mix_B(mm_b,
                                        _eval_mm_weights(sq, cf_b, x, y, leaves, nm_b))
                end
                if has_cb
                    @inbounds for m in eachindex(cbv)
                        cbv[m] == 0.0 && continue
                        s += cbv[m] * _semquad_eval_at(sq, cf_b[m], x, y, leaves)
                    end
                end
                s
            end
        end
        if has_mm_table
            buoy_ovr, _ = _make_mm_thermo_buoy(material_model::MaterialModel, sq,
                                               comp_fields, mm_nmat, pr_loc,
                                               cur_geom, th, leaves)
            fx, fz = _semquad_buoyancy_load(pr_loc, cur_geom, Tfun, phases;
                                            buoy_override=buoy_ovr)
        else
            fx, fz = _semquad_buoyancy_load(pr_loc, cur_geom, Tfun, phases;
                                            comp_buoy=comp_buoy_fn)
        end
        eff_wall_tn = pr_loc.wall_tn
        K_fs = nothing
        if fs_active
            eff_wall_tn, K_fs = _build_fs_stokes_terms(
                ss, qt, cur_geom, pr_loc.wall_tn, dt, t_eval;
                fs_top=fs_top, fs_bot=fs_bot, fs_theta=fs_theta,
                fs_gamma_top=fs_gamma_top, fs_gamma_bot=fs_gamma_bot,
                fs_load_top=fs_hooks.load_top, fs_load_bot=fs_hooks.load_bot)
        end
        # Keep the viscosity closure of the state this solve *used*, so the
        # Stokes-failure diagnostic can report the eta range without rebuilding
        # it from a later state (the error is raised after `solve_flow!`).
        eta_probe[] = eta_fun
        tp = profile_steps ? time_ns() : 0
        u, pp, _, _, _ = solve_semquad_stokes_var(ss, qt, eta_fun,
                                                  fx, fz,
                                                  (x, y) -> 0.0, (x, y) -> 0.0;
                                                  mass_rho=mass_rho_fun(pr_loc),
                                                  mass_form=mass_form,
                                                  mass_drho=mass_drho_fun(pr_loc),
                                                  mass_rho_mult=pr_loc.rho_multiplier,
                                                  compress_block=compress_block_fun(ss, qt, pr_loc),
                                                  deviatoric=pr_loc.deviatoric,
                                                  elastic_stress=elastic_stress,
                                                  K_extra=K_fs,
                                                  bc=pr_loc.bc, linear=linear,
                                                  wall_bc=pr_loc.wall_bc,
                                                  wall_u=pr_loc.wall_u,
                                                  wall_un=pr_loc.wall_un,
                                                  wall_t=pr_loc.wall_t,
                                                  wall_tn=eff_wall_tn,
                                                  stokes_scaling=stokes_scaling,
                                                  auto_fallback_tol=stokes_tol,
                                                  stokes_accept_tol=stokes_tol,
                                                  schur_maxiter=schur_maxiter,
                                                  schur_precond=schur_precond,
                                                  mg_operator=mg_operator,
                                                  mg_vel_solver=mg_vel_solver,
                                                  mg_smoothing=mg_smoothing,
                                                  mg_omega=mg_omega,
                                                  mg_pressure_eta_tol=mg_pressure_eta_tol,
                                                  mg_threads=mg_threads,
                                                  assemble_threads=assemble_threads,
                                                  mg_tol=mg_tol)
        profile_steps && (stokes_ns[] = time_ns() - tp)
        # Under-relax the velocity across Picard iterations.  The strain-rate
        # dependent laws feed eps -> eta -> u back into each iteration, and with
        # pic_u_relax = 1 an iterated solve can diverge; blending the new solve
        # with the previous iterate damps that loop.  1.0 keeps the old
        # behaviour bit for bit.
        if pic_u_relax >= 1.0
            for g in 1:sq.N
                ux[g] = u[g]
                uz[g] = u[sq.N + g]
            end
        else
            for g in 1:sq.N
                ux[g] = (1.0 - pic_u_relax) * ux[g] + pic_u_relax * u[g]
                uz[g] = (1.0 - pic_u_relax) * uz[g] + pic_u_relax * u[sq.N + g]
            end
        end
        for g in 1:_ss_pN(ss)
            pv[g] = pp[g]
        end
        velocity_stale = false
        # G257: the eta_ref convention, reported once at the first flow solve.
        # Gated on `eta_ref != 1.0`, so every default-convention run logs exactly
        # what it logged before.  The measurement samples the closure the solve
        # used (post-solve velocity, start-of-step temperature); the pic_diag eta
        # counters are saved and restored so it cannot change the reported clamp
        # fraction of the run.
        if pr.eta_ref != 1.0 && !eta_ref_reported[]
            eta_ref_reported[] = true
            calls_before = run_ctx.eta_calls[]
            clamp_before = run_ctx.eta_clamp[]
            stats = _eta_ref_field_stats(sq, qt, eta_fun, pr)
            run_ctx.eta_calls[] = calls_before
            run_ctx.eta_clamp[] = clamp_before
            @info _eta_ref_message(pr, stats, step + 1, t, false,
                                   eta_ref_scale)
        end
        # Work and dissipation must be evaluated with the *same* temperature and
        # viscosity the Stokes solve used; using the end-of-step theta would mix
        # a new temperature with an old velocity and break Ra*W = U.
        tp = profile_steps ? time_ns() : 0
        W_last, U_last = semquad_work_dissipation(sq, qt, pr_loc, th, ux, uz, eta_fun;
                                                  rho_multiplier=pr_loc.rho_multiplier)
        profile_steps && (work_ns[] = time_ns() - tp)
        bal_last = (pr.Ra * W_last - U_last) /
                   max(abs(pr.Ra * W_last), abs(U_last), 1.0e-300)
        return nothing
    end

    # Viscosity factory for `pic_mode=:newton`: given a state `(theta, ufull)`
    # (with `ufull = vcat(ux, uz)`) it returns
    # `(eta_fun, deta_T_fun, deta_eps_fun)` evaluated at that state, plus the
    # optional Drucker-Prager entries `deta_dp_fun(x,y,edot,p)` (4th) and
    # `deta_dchi_fun(x,y,edot,p)` (5th) when a plastic branch / weakening field
    # is active. This is the only
    # rheology-dependent part of the per-step Newton (`semquad_step_newton`),
    # so the solver itself is rheology-agnostic.
    # `deta_eps_fun(x, y, edot)` receives the strain rate that the assembler
    # computed from the base velocity, so `Kgeo` sees exactly the field the
    # viscosity was evaluated with.  `pfull` is the current pressure iterate
    # (needed by the Drucker-Prager yield stress); the 2-argument call is kept
    # for a state whose pressure is not available (then p = 0 at the quadrature
    # points, which is only meaningful for a pressure-independent yield).
    # `newton_make_eta_law` is the raw law; the public factory below adds the 2a
    # softening when `shear_modulus > 0` (the Newton residual must be assembled
    # with `eta_eff`, like the Picard sweeps it continues from).
    function _newton_scale_eta_factory(mk, scale_fn::Function)
        eta0 = mk[1]; dT0 = mk[2]; de0 = mk[3]
        eta_s = (x, y) -> eta0(x, y) * scale_fn(x, y)
        dT_s = dT0 === nothing ? nothing : ((x, y) -> dT0(x, y) * scale_fn(x, y))
        de_s = de0 === nothing ? nothing : ((x, y, ed) -> de0(x, y, ed) * scale_fn(x, y))
        if length(mk) <= 3
            return eta_s, dT_s, de_s
        end
        dp0 = mk[4]
        dp_s = dp0 === nothing ? nothing : ((x, y, ed, pq) -> dp0(x, y, ed, pq) * scale_fn(x, y))
        if length(mk) == 4
            return eta_s, dT_s, de_s, dp_s
        end
        dc0 = mk[5]
        dc_s = dc0 === nothing ? nothing : ((x, y, ed) -> dc0(x, y, ed) * scale_fn(x, y))
        return eta_s, dT_s, de_s, dp_s, dc_s
    end

    function newton_make_eta_law(th::Vector{Float64}, ufull::Vector{Float64},
                                 pfull::Union{Nothing,Vector{Float64}}=nothing,
                                 chi_v::Union{Nothing,Vector{Float64}}=nothing)
        lvs = Set(sq.leaves)
        Nn = sq.N
        uxv = ufull[1:Nn]
        uzv = ufull[(Nn + 1):(2Nn)]
        if geom isa CartesianBox
            T_at = (x, y) -> Tbar(y, pr.H) + _semquad_eval_at(sq, th, x, y, lvs)
            h_at = (x, y) -> y
        else
            g_loc = fs_geom_ref === nothing ? geom : fs_geom_ref[]
            T_at = (x, y) -> semquad_base_T(pr, g_loc, x, y) +
                             _semquad_eval_at(sq, th, x, y, lvs)
            h_at = (x, y) -> height(g_loc, x, y)
        end
        ed_at(x, y) = semquad_strain_rate_at(sq, uxv, uzv, x, y, lvs)
        mk = if has_mm
            mm_loc = material_model
            cf_mm = comp_fields
            nm_mm = mm_nmat
            gd_mm_n = grain_d
            inv_d0_mm_n = 1.0 / pr.grain_d0
            dmin_mm_n = pr.grain_min; dmax_mm_n = pr.grain_max
            dr_mm_at = gd_mm_n === nothing ? ((x, y) -> 1.0) :
                       ((x, y) -> clamp(_semquad_eval_at(sq, gd_mm_n, x, y, lvs), dmin_mm_n, dmax_mm_n) * inv_d0_mm_n)
            p_at = (x, y) -> pfull === nothing ? 0.0 :
                             _ss_eval_p(ss, pfull, x, y, lvs)
            chi_use = chi_v === nothing ? chi : chi_v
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
                Tv = T_at(x, y); hv = h_at(x, y); edv = ed_at(x, y)
                pvq = p_at(x, y); cv = c_at(x, y); dr = dr_mm_at(x, y)
                hT = 1.0e-6
                (material_mix_eta(mm_loc, w, Tv + hT, hv, edv, pvq, cv; d_ratio=dr) -
                 material_mix_eta(mm_loc, w, Tv - hT, hv, edv, pvq, cv; d_ratio=dr)) / (2.0 * hT)
            end
            de_f = (x, y, ed) -> begin
                w = _eval_mm_weights(sq, cf_mm, x, y, lvs, nm_mm)
                Tv = T_at(x, y); hv = h_at(x, y)
                pvq = p_at(x, y); cv = c_at(x, y); dr = dr_mm_at(x, y)
                he = max(1.0e-7 * max(ed, 1.0e-6), 1.0e-12)
                e_lo = max(ed - he, 0.0)
                e_hi = ed + he
                (material_mix_eta(mm_loc, w, Tv, hv, e_hi, pvq, cv; d_ratio=dr) -
                 material_mix_eta(mm_loc, w, Tv, hv, e_lo, pvq, cv; d_ratio=dr)) / (e_hi - e_lo)
            end
            if _model_has_yield(mm_loc)
                dp_f = (x, y, ed, pq) -> begin
                    w = _eval_mm_weights(sq, cf_mm, x, y, lvs, nm_mm)
                    Tv = T_at(x, y); hv = h_at(x, y); cv = c_at(x, y); dr = dr_mm_at(x, y)
                    hp = max(1.0e-6 * max(abs(pq), 1.0), 1.0e-8)
                    (material_mix_eta(mm_loc, w, Tv, hv, ed, pq + hp, cv; d_ratio=dr) -
                     material_mix_eta(mm_loc, w, Tv, hv, ed, pq - hp, cv; d_ratio=dr)) / (2.0 * hp)
                end
                dchi_f = _model_has_weak(mm_loc) ?
                    ((x, y, ed) -> begin
                        w = _eval_mm_weights(sq, cf_mm, x, y, lvs, nm_mm)
                        Tv = T_at(x, y); hv = h_at(x, y)
                        pvq = p_at(x, y); cv = c_at(x, y); dr = dr_mm_at(x, y)
                        hc = 1.0e-5
                        c_lo = max(cv - hc, 0.0)
                        c_hi = min(cv + hc, 1.0)
                        (material_mix_eta(mm_loc, w, Tv, hv, ed, pvq, c_hi; d_ratio=dr) -
                         material_mix_eta(mm_loc, w, Tv, hv, ed, pvq, c_lo; d_ratio=dr)) / (c_hi - c_lo)
                    end) : nothing
                (eta_f, dT_f, de_f, dp_f, dchi_f)
            else
                (eta_f, dT_f, de_f)
            end
        elseif pr.eta_law === :composite
            if grain_d !== nothing && pr.grain_m > 0.0
                gd_n = grain_d
                inv_d0_n = 1.0 / pr.grain_d0
                dmin_n = pr.grain_min; dmax_n = pr.grain_max
                dr_at = (x, y) -> clamp(_semquad_eval_at(sq, gd_n, x, y, lvs), dmin_n, dmax_n) * inv_d0_n
                eta_f = (x, y) -> eta_composite_at(T_at(x, y), ed_at(x, y), h_at(x, y), pr; d_ratio=dr_at(x, y))[1]
                dT_f = (x, y) -> deta_composite_at(T_at(x, y), ed_at(x, y), h_at(x, y), pr; d_ratio=dr_at(x, y))[1]
                de_f = (x, y, ed) -> deta_composite_at(T_at(x, y), ed, h_at(x, y), pr; d_ratio=dr_at(x, y))[2]
            else
                eta_f = (x, y) -> eta_composite_at(T_at(x, y), ed_at(x, y), h_at(x, y), pr)[1]
                dT_f = (x, y) -> deta_composite_at(T_at(x, y), ed_at(x, y), h_at(x, y), pr)[1]
                de_f = (x, y, ed) -> deta_composite_at(T_at(x, y), ed, h_at(x, y), pr)[2]
            end
            (eta_f, dT_f, de_f)
        elseif pr.eta_law === :tosi
            eta_f = (x, y) -> semquad_eta_tosi(T_at(x, y), ed_at(x, y), h_at(x, y),
                                               pr.tosi)[1]
            dT_f = (x, y) -> semquad_deta_tosi(T_at(x, y), ed_at(x, y), h_at(x, y),
                                               pr.tosi)[2]
            de_f = (x, y, ed) -> semquad_deta_tosi(T_at(x, y), ed, h_at(x, y), pr.tosi)[1]
            (eta_f, dT_f, de_f)
        elseif yield_active(pr)
            p_at = (x, y) -> pfull === nothing ? 0.0 :
                             _ss_eval_p(ss, pfull, x, y, lvs)
            chi_use = chi_v === nothing ? chi : chi_v
            c_at = chi_use === nothing ? ((x, y) -> 0.0) :
                    ((x, y) -> _semquad_eval_at(sq, chi_use, x, y, lvs))
            eta_f = (x, y) -> semquad_visco_plastic_eta(T_at(x, y), h_at(x, y),
                                                        ed_at(x, y), p_at(x, y),
                                                        c_at(x, y), pr)
            dT_f = (x, y) -> semquad_dp_deta_T(T_at(x, y), h_at(x, y), ed_at(x, y),
                                               p_at(x, y), c_at(x, y), pr)
            de_f = (x, y, ed) -> semquad_deta_dp_eps(T_at(x, y), h_at(x, y), ed,
                                                     p_at(x, y), c_at(x, y), pr)
            dp_f = (x, y, ed, pq) -> semquad_deta_dp(T_at(x, y), h_at(x, y), ed, pq,
                                                     c_at(x, y), pr)
            # The chi-derivative block is assembled on the *state's* pressure
            # (the closure above), so it takes only (x, y, edot).
            dchi_f = (x, y, ed) -> semquad_deta_chi(T_at(x, y), h_at(x, y), ed,
                                                    p_at(x, y), c_at(x, y), pr)
            (eta_f, dT_f, de_f, dp_f, dchi_f)
        else
            eta_f = (x, y) -> eta_at(T_at(x, y), h_at(x, y), pr)[1]
            dT_f = (x, y) -> deta_dT_at(T_at(x, y), h_at(x, y), pr)
            (eta_f, dT_f, nothing)
        end
        has_mul = pr_step.eta_multiplier !== nothing
        has_ceta = comp_eta_active && comp_fields !== nothing
        has_melt_eta = melt_active && (melt_model::KatzMeltingModel).alpha_melt > 0.0 &&
                       comp_fields !== nothing
        has_ref = pr_step.eta_ref != 1.0
        if has_mul || has_ceta || has_melt_eta || has_ref
            mulf = pr_step.eta_multiplier
            cf_eta = comp_fields
            ldc = log_deta_C_vec
            inv_ref = 1.0 / pr_step.eta_ref
            mm_mlt_n = has_melt_eta ? melt_model::KatzMeltingModel : nothing
            phi_mlt_n = has_melt_eta ? comp_fields[melt_idx_phi] : nothing
            scale_fn = (x, y) -> begin
                s = inv_ref
                mulf === nothing || (s *= mulf(x, y))
                if has_ceta
                    exponent = 0.0
                    @inbounds for m in eachindex(ldc)
                        ldc[m] == 0.0 && continue
                        exponent += ldc[m] * _semquad_eval_at(sq, cf_eta[m], x, y, lvs)
                    end
                    s *= exp(exponent)
                end
                if mm_mlt_n !== nothing
                    s *= eta_melt_factor(mm_mlt_n, _semquad_eval_at(sq, phi_mlt_n, x, y, lvs))
                end
                s
            end
            mk = _newton_scale_eta_factory(mk, scale_fn)
        end
        return mk
    end

    # 2a softening for the Newton path: `eta_eff = 1/(1/eta + 1/(G dt))`, with the
    # chain rule on every derivative closure (see `_ve_soften_eta_factory`).
    # `G = 0` returns the raw law unchanged, bit for bit.
    function newton_make_eta(th::Vector{Float64}, ufull::Vector{Float64},
                             pfull::Union{Nothing,Vector{Float64}}=nothing,
                             chi_v::Union{Nothing,Vector{Float64}}=nothing)
        mk = newton_make_eta_law(th, ufull, pfull, chi_v)
        if has_G_fun
            G_f = _step_G_fun(Set(sq.leaves))
            G_f !== nothing && return _ve_soften_eta_factory(mk, G_f, dt)
        end
        return _ve_soften_eta_factory(mk, pr.shear_modulus, dt)
    end

    run_ctx.step_profile[] = profile_steps ? Any[] : nothing
    run_ctx.pic_diag[] = pic_diag ? Any[] : nothing
    # Fresh `:auto` bookkeeping for this run.  `LAST_SEMSTOKES_AUTO_CHOICE` is a
    # process-global Ref, and a run that performs no Stokes solve (maxsteps=0)
    # would otherwise leave a *previous* run's `:mg` decision visible to the
    # caller's logging.  `:none` means
    # "no auto solve happened in this run", which the caller maps to
    # `:direct`; the first real solve overwrites it with its own decision.
    linear === :auto &&
        (run_ctx.last_auto_choice[] = _SEMSTOKES_AUTO_CHOICE_NONE)
    # `pic_reject` needs the previous iterate's flow state; the buffers are
    # re-allocated after an AMR cycle changes `sq.N`.
    pic_reject_any = pic_reject && maxpic > 1
    ux_saved = Float64[]
    uz_saved = Float64[]
    pv_saved = Float64[]
    # Declared in the function scope because it is assigned inside the Picard
    # loop but read by the step diagnostics afterwards (a `while` body is its
    # own scope in Julia); only the opt-in `extdiag` diagnostic reads it.
    lat_theta_used = nothing
    # The driver-owned snapshot of the solver/AMR out-parameter diagnostics
    # (`run_diagnostics.jl`).  Every read of those diagnostics below goes
    # through `diag`, and it is re-taken immediately after each producer call --
    # never carried across one, because the producers overwrite the module Refs
    # in place.
    diag = RunDiagnostics()

    while step < maxsteps && t < tstop
        # F5 guard (per-step entry): a temperature field that went non-finite
        # in the previous step must fail here, naming the step, instead of
        # poisoning the next Stokes solve (which would throw a bare
        # SingularException with no state information).  Step/t are passed as
        # numbers: the check allocates nothing on the success path.
        _require_step_theta!(theta, step, t)
        tp_step = profile_steps ? time_ns() : 0
        tprof = profile_steps ? zeros(Float64, 6) : nothing
        theta_old = copy(theta)
        theta_iter = copy(theta)
        # The weakening iterate starts at the start-of-step level chi^n: the
        # first flow solve of the step uses it (operator splitting; docs/
        # RHEOLOGY.md §9.3).  For maxpic > 1 the chi transport is then iterated
        # inside the Picard loop, so the fixed point is self-consistent.
        chi_iter = (weak || tracer_history_weak) ? copy(chi) : nothing
        pic_changes = Float64[]
        # per-iteration bookkeeping for the two globalization options
        n_reject = 0
        prev_clamp = NaN
        prev_res = NaN
        step_clamp = NaN
        step_res = NaN
        newton_iters = 0
        newton_fallback = false
        newton_res = NaN
        newton_done = false
        fs_geom_step = fs_geom_ref === nothing ? nothing : fs_geom_ref[]
        ux_mesh_step = nothing
        uz_mesh_step = nothing
        melt_F_eq_step = nothing
        H_melt_step_nodal = nothing
        it = 0
        while it < maxpic
            it += 1
            theta = theta_iter
            # `pic_reject` restores the previous iterate's flow state when a
            # trial update is rejected, so it must be saved before `solve_flow!`
            # overwrites it.
            if pic_reject_any
                if length(ux_saved) != length(ux)
                    ux_saved = zeros(Float64, length(ux))
                    uz_saved = zeros(Float64, length(uz))
                    pv_saved = zeros(Float64, length(pv))
                end
                copyto!(ux_saved, ux)
                copyto!(uz_saved, uz)
                copyto!(pv_saved, pv)
            end
            pic_diag && (run_ctx.eta_clamp[] = 0; run_ctx.eta_calls[] = 0)
            solve_flow!(stokes_scaling=stokes_scaling, t_eval=t + dt)
            # The solve wrote the `LAST_SEMSTOKES_*` out-parameters; snapshot
            # them before the outcome block below reads them.
            snapshot!(diag)
            if tprof !== nothing
                tprof[1] += stokes_ns[] / 1.0e9
                tprof[2] += work_ns[] / 1.0e9
            end
            if isfinite(stokes_tol) && diag.residual > stokes_tol
                # The direct path has already escalated its shift ladder and
                # refined; this error is the last resort, so report the numbers that
                # identify the state.  Written to *stderr*, the same unbuffered
                # stream as the error, so it is adjacent to it in a redirected
                # log (the stdout step records are block-buffered, §11.1).
                sp = diag.resid_split
                er = eta_probe[] === nothing ? nothing :
                     semquad_eta_range(sq, eta_probe[], pr)
                @printf(stderr,
                        "[case] STOKES-FAIL step=%d res=%.6e (vel=%.3e div=%.3e) stokes_tol=%.1e shift=%.0e refine=%d leaves=%d N=%d saddle=%d eta=[%.3e,%.3e] eta_clip=%.3f%%\n",
                        step, diag.residual, sp.vel, sp.div,
                        stokes_tol, diag.shift,
                        diag.refine_iters, length(qt.leaves), sq.N,
                        2 * sq.N + _ss_pN(ss),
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
                # Name the fix per path: `schur_maxiter` only caps the
                # `:schur_cg` iteration and is inert on the `:auto`/`:mg`
                # paths, so the old catch-all text misdirected an auto-MG
                # failure.  `linear` here is still the driver's kwarg, i.e.
                # `:auto` when the selector made the choice.
                fix = linear === :auto ?
                      "the solve auto-selected " *
                      "$(diag.auto_choice.choice); pass " *
                      "linear=:direct explicitly to force the direct shift ladder" :
                      linear === :mg ?
                      "raise mg_tol/mg_maxit or pass linear=:direct explicitly" :
                      "increase schur_maxiter or use linear=:direct"
                error("Stokes residual $(diag.residual) exceeds " *
                      "stokes_tol=$stokes_tol at step $step; $fix (the direct " *
                      "shift ladder and its refinement already ran)")
            end
            verbose && linear === :schur_cg &&
                @printf("    Stokes res=%.2e nit=%d\n",
                        diag.residual, diag.schur_iters)
            if it == 1 && cfl > 0.0
                # Update dt on the mesh and velocity of the current step.  This
                # must happen here (not after the AMR block): the AMR block
                # rebuilds the mesh and zeroes ux/uz, so an end-of-step update
                # would see umax=0 and dt could only shrink, never grow.  At
                # step 0 the initial Stokes solve can already give |u|~1e8 at
                # Ra=1e8, so dt0 is cut to the CFL value; later steps follow the
                # same 5%-growth / free-shrink rule as the uniform driver
                # (timestep.jl), with a hard override when the clamped dt would
                # still exceed the CFL limit.
                umax = maximum(hypot.(ux, uz))
                if umax > 0.0
                    hmin = if sq.geom isa CartesianBox
                        # historical E15 expression, bit for bit
                        minimum(min(leaf_hx(qt, lf[1]), leaf_hy(qt, lf[1])) for lf in qt.leaves)
                    else
                        minimum_leaf_size(sq.geom, qt)
                    end
                    dt_cfl = cfl * hmin / umax
                    if step == 0
                        dt = min(dt, dt_cfl)
                    else
                        dt_target = min(dtmax, dt_cfl)
                        dt = min(max(dt_target, 0.95 * dt), dt_growth * dt)
                        dt > dt_cfl && (dt = dt_cfl)
                    end
                    dt = min(dtmax, max(dtmin, dt))
                end
            end
            ev_field = ev > 0.0 ? zeros(Float64, length(qt.leaves)) : nothing
            pr_t_step = has_tdep ? _bind_params_time(pr, t + dt) : pr
            if cc_active
                pr_t_step = _copy_params(pr_t_step; Twall_bot=T_cmb_cur)
            end
            lvs_step = (has_mm || melt_active) ? Set(sq.leaves) : nothing
            pr_step = has_mm ? _step_pr_with_mm(pr_t_step, lvs_step) : pr_t_step
            if melt_active
                if it == 1
                    cur_g_m = fs_geom_ref === nothing ? geom : fs_geom_ref[]
                    melt_F_eq_step, H_melt_step_nodal = _w5_preview_melting(
                        swarm, sq, qt, pr_step, cur_g_m, theta_old, dt,
                        melt_model::KatzMeltingModel, melt_scales::MantleScales,
                        melt_X_H2O, melt_idx_dep, melt_idx_phi, melt_idx_h2o,
                        lvs_step, tracer_projection, tracer_threads)
                end
                if H_melt_step_nodal !== nothing
                    hs_m = isfinite(pr_step.H_half_life) ?
                           exp(-log(2.0) * (t + dt) / pr_step.H_half_life) : 1.0
                    pr_step = _w5_with_melt_H(pr_step, sq, H_melt_step_nodal, lvs_step, hs_m)
                end
            end
            if pic_mode === :newton && it == 1
                # Globalization (ii): damped Newton on the coupled per-step
                # residual, started from the Stokes solution of this first
                # sweep.  The analytic tangents are built by
                # `semquad_step_newton` from the viscosity factory.
                # 2b step 2: the Newton's momentum residual carries the same
                # lagged elastic force `a tau^n` as the Picard sweep it starts
                # from (`tau = txx/tyy/txy` still holds the previous step's
                # stress).  The material viscosity of the start state sets `a`,
                # and it is frozen with the load for the step, exactly like the
                # load itself; the stiffness inside the Newton uses the softened
                # `newton_make_eta`, so this is the same backward-Euler split.
                nrs, lvs_n = _driver_invoke_newton(
                    ss, qt, sq, pr_step, geom,
                    fs_geom_ref, fs_active,
                    fs_top, fs_bot, fs_theta,
                    fs_gamma_top, fs_gamma_bot,
                    fs_kappa_surf, fs_scheme,
                    fs_hooks, fs_ale_sm_eff, fs_ale_sw_eff,
                    theta_prev, theta_iter, ux, uz, pv,
                    newton_make_eta, newton_make_eta_law,
                    vep_rm_active, has_G_fun, _step_G_fun,
                    txx, tyy, txy,
                    has_mm, has_mm_table, material_model,
                    comp_fields, mm_nmat, grain_d,
                    comp_eta_active, log_deta_C_vec,
                    comp_buoy_active, comp_B_vec,
                    chi_iter, chi, chi_prev,
                    dt, dt_prev, step, t,
                    advection, ev, ev_cmax, ev_alpha,
                    pic_tol, newton_maxit, newton_krylov,
                    newton_restart, newton_ls, newton_geo_safety,
                    phases, latent_scheme,
                    mass_form, linear,
                    mg_threads, assemble_threads,
                    mg_vel_solver, mg_smoothing,
                    mg_omega, mg_pressure_eta_tol, mg_tol,
                    verbose)
                # The per-step Newton is the last solver-side call before the
                # residual below is read; snapshot after it, so that read cannot
                # depend on what the Newton did to the module Refs.  (Its own
                # Stokes calls are `assemble_only=true` today and write no
                # per-solve record, so this is normally the value `solve_flow!`
                # left.)
                snapshot!(diag)
                newton_iters = nrs.iters
                newton_res = nrs.res
                if nrs.converged
                    theta_iter = nrs.theta
                    ux .= nrs.ux
                    uz .= nrs.uz
                    pv .= nrs.pv
                    if fs_active
                        fs_geom_step, ux_mesh_step, uz_mesh_step = _fs_advance_and_mesh_vel(
                            fs_geom_ref[], sq, ux, uz, dt;
                            top=fs_top, bot=fs_bot, kappa_surf=fs_kappa_surf,
                            scheme=fs_scheme, surface_process=fs_hooks.surface_process,
                            ale_smoothing=fs_ale_sm_eff,
                            ale_stiff_wall=fs_ale_sw_eff)
                    end
                    weak && (chi_iter = nrs.chi)
                    nrs.ev_field === nothing || (ev_field = copy(nrs.ev_field))
                    eta_for_energy = nrs.eta_fun
                    # V2-BUG-014: refresh the unsoftened material viscosity probe
                    # from the converged Newton state so the end-of-step Maxwell
                    # stress advance uses tau_M = eta(theta^{n+1})/G rather than
                    # the stale sweep-1 start-of-step eta(theta^n).
                    if stress
                        if vep_rm_active
                            ep_vep = _vep_pure_viscous_fn(
                                sq, pr_step,
                                fs_geom_ref === nothing ? geom : fs_geom_ref[],
                                theta_iter, ux, uz,
                                material_model, comp_fields, mm_nmat,
                                grain_d, comp_eta_active, log_deta_C_vec,
                                lvs_n)
                            if melt_active && (melt_model::KatzMeltingModel).alpha_melt > 0.0 && comp_fields !== nothing
                                base_ep_m = ep_vep
                                mm_ep_m = melt_model::KatzMeltingModel
                                phi_ep_m = comp_fields[melt_idx_phi]
                                ep_vep = (x, y) -> base_ep_m(x, y) * eta_melt_factor(mm_ep_m, _semquad_eval_at(sq, phi_ep_m, x, y, lvs_n))
                            end
                            eta_base_probe[] = ep_vep
                        else
                            eta_base_probe[] = newton_make_eta_law(theta_iter,
                                                                   vcat(ux, uz),
                                                                   pv, chi_iter)[1]
                        end
                    end
                    lat_theta_used = latent_scheme === :lagged ? nothing : theta_iter
                    # V2-BUG-011: refresh W_last / U_last / bal_last from the
                    # converged Newton state rather than keeping the stale
                    # pre-Newton sweep-1 solve_flow! values.
                    W_last, U_last = semquad_work_dissipation(
                        sq, qt, pr_step, theta_iter, ux, uz, eta_for_energy;
                        rho_multiplier=pr_step.rho_multiplier)
                    bal_last = (pr.Ra * W_last - U_last) /
                               max(abs(pr.Ra * W_last), abs(U_last), 1.0e-300)
                    push!(pic_changes, nrs.change)
                    step_clamp = pic_diag && run_ctx.eta_calls[] > 0 ?
                                 run_ctx.eta_clamp[] / run_ctx.eta_calls[] :
                                 NaN
                    step_res = diag.residual
                    newton_done = true
                    break
                end
                # Globalization (iii): the Newton failed, so Picard takes over
                # from the start-of-step state (ux/uz/pv are untouched — the
                # Newton works on copies — and `it` stays 1).
                newton_fallback = true
                verbose && @printf("    Newton failed (change=%.3e res=%.3e); falling back to Picard\n", nrs.change, nrs.res)
            end
            tp = profile_steps ? time_ns() : 0
            # `theta_n` is the **start-of-step** temperature, not the current
            # iterate: the BDF2/backward-Euler mass term of the step must use
            # `theta^n`, so the fixed point of the Picard loop is the implicit
            # step itself.  Passing `theta_iter` here (the historical code)
            # makes the fixed point a *different* scheme -- for the first step
            # the mass terms cancel identically and the iteration converges to
            # the steady energy equation, for later steps to a backward-Euler
            # step with dt/c.  `theta_iter == theta_old` on the first iteration,
            # so `maxpic = 1` is bit-identical to the historical behaviour.
            # `lat_theta_used` is the temperature at which this sweep evaluates
            # the latent apparent capacity; the optional exact-residual
            # diagnostic (`extdiag`) rebuilds the operator with the same value.
            # Radiogenic decay: the source is evaluated at the end of the step,
            # which is the time level the BDF2 residual sits on.  `t` is the
            # start-of-step time and is advanced at the end of the loop.
            heat_scale = isfinite(pr_step.H_half_life) ?
                exp(-log(2.0) * (t + dt) / pr_step.H_half_life) : 1.0
            lat_theta_used = latent_scheme === :lagged ? nothing : theta_iter
            if fs_active
                g_old_fs = fs_geom_ref[]
                fs_geom_step, ux_mesh_step, uz_mesh_step = _fs_advance_and_mesh_vel(
                    g_old_fs, sq, ux, uz, dt;
                    top=fs_top, bot=fs_bot, kappa_surf=fs_kappa_surf,
                    scheme=fs_scheme, surface_process=fs_hooks.surface_process,
                    ale_smoothing=fs_ale_sm_eff,
                    ale_stiff_wall=fs_ale_sw_eff)
            end
            rcp_e = nothing
            ar_e = nothing
            if has_mm_table
                cur_g_e = fs_geom_ref === nothing ? geom : fs_geom_ref[]
                rcp_e, ar_e = _make_mm_thermo_energy(material_model::MaterialModel,
                                                     sq, comp_fields, mm_nmat,
                                                     pr_step, cur_g_e, Set(sq.leaves))
            end
            theta_new = solve_semquad_energy(sq, qt, pr_step, theta_old, theta_prev,
                                             ux, uz, dt, dt_prev, step == 0;
                                             advection=advection,
                                             ev=ev, ev_cmax=ev_cmax,
                                             ev_alpha=ev_alpha,
                                             ev_timestep=step,
                                             ev_out=ev_field,
                                             eta_fun=eta_for_energy,
                                             phases=phases,
                                             latent_theta=lat_theta_used,
                                             heating_scale=heat_scale,
                                             ux_mesh=ux_mesh_step,
                                             uz_mesh=uz_mesh_step,
                                             rho_cp_fun=rcp_e,
                                             alpha_rho_fun=ar_e,
                                             assemble_threads=assemble_threads)
            tprof !== nothing && (tprof[3] += (time_ns() - tp) / 1.0e9)
            change = norm(theta_new - theta_iter) / max(norm(theta_new), 1.0e-30)
            # `pic_reject` can undo this sweep; the chi iterate of the state the
            # flow was solved with must then be restored too.
            chi_iter_saved = weak ? copy(chi_iter) : nothing
            # Strain weakening: one implicit BDF2
            # transport with the velocity of this sweep and the *start-of-step*
            # levels chi^n/chi^(n-1); the yielding indicator sees the current
            # iterate chi_iter (the field the flow was solved with).  The update
            # is under-relaxed like theta so the Picard fixed point is the same.
            if weak
                chi_target = _ss_solve_weakening(
                    sq, ss, qt, pr, chi, chi_prev, theta_new, ux, uz, pv,
                    dt, dt_prev, step == 0; advection=advection,
                    chi_src=chi_iter)
                chi_change = norm(chi_target - chi_iter) /
                             max(norm(chi_target), 1.0e-30)
                chi_iter = (1.0 - pic_relax) .* chi_iter .+
                           pic_relax .* chi_target
                change = max(change, chi_change)
            end
            verbose && @printf("    Picard it=%d change=%.3e\n", it, change)
            push!(pic_changes, change)
            # Clamp fraction and Stokes residual of the state this iteration
            # started from (the eta field is the one `solve_flow!` assembled).
            step_clamp = pic_diag && run_ctx.eta_calls[] > 0 ?
                         run_ctx.eta_clamp[] / run_ctx.eta_calls[] : NaN
            step_res = diag.residual
            if pic_div_window > 0 &&
               picard_diverging(pic_changes; window=pic_div_window,
                                factor=pic_div_factor)
                error("Picard iteration is diverging at step $(step) " *
                      "(change=$(change)); reduce pic_relax or use a smaller " *
                      "dt / eta relaxation (pic_eta_relax)")
            end
            if pic_reject_any && it >= 2 && n_reject < pic_reject_max &&
               pic_relax > pic_relax_min
                # Globalization (i): trial-state rejection.  The eta field of the
                # state this iteration started from is clamp-dominated (an
                # absolute fraction above `pic_reject_clamp` that is also worse
                # than the previous iteration) or the Stokes relative residual
                # grew by more than `pic_reject_res`; the update is then
                # rejected, the previous iterate's flow is restored and the
                # iteration is redone with a halved relaxation.
                clamp_bad = isfinite(step_clamp) &&
                            step_clamp > pic_reject_clamp &&
                            step_clamp > prev_clamp
                res_bad = isfinite(prev_res) && prev_res > 0.0 &&
                          step_res > pic_reject_res * prev_res
                if clamp_bad || res_bad
                    copyto!(ux, ux_saved)
                    copyto!(uz, uz_saved)
                    copyto!(pv, pv_saved)
                    weak && (chi_iter = chi_iter_saved)
                    pop!(pic_changes)
                    pic_relax = max(pic_relax_min, 0.5 * pic_relax)
                    n_reject += 1
                    it -= 1
                    verbose && @printf("    Picard reject (clamp=%.3f res=%.1e) -> pic_relax=%.3g\n", step_clamp, step_res, pic_relax)
                    continue
                end
            end
            prev_clamp = step_clamp
            prev_res = step_res
            theta_iter = (1.0 - pic_relax) * theta_iter + pic_relax * theta_new
            if pic_adapt && length(pic_changes) >= 2
                pic_relax = picard_adapt_relax(pic_relax, pic_changes[end - 1],
                                               pic_changes[end];
                                               rmin=pic_relax_min)
            end
            change < pic_tol && break
        end
        if pic_diag
            push!(run_ctx.pic_diag[],
                  (step=step, mode=newton_done ? :newton : :picard,
                   iters=newton_done ? newton_iters : length(pic_changes),
                   changes=copy(pic_changes), rejects=n_reject,
                   relax=pic_relax, clamp_frac=step_clamp,
                   stokes_res=step_res, newton_res=newton_res,
                   fallback=newton_fallback))
        end
        theta = theta_iter
        if weak
            # The converged step supplies the new BDF2 levels: chi^n -> chi.
            chi_prev = chi
            chi = clamp.(chi_iter, 0.0, 1.0)
        end
        # Maxwell stress history (2b): one backward-Euler step with the velocity
        # of the step that just converged, on the mesh it was solved on (the AMR
        # block below transfers the result, exactly like `chi`).  The material
        # viscosity is sampled at the nodes from the closure of the last flow
        # solve, before the 2a effective-viscosity softening, so tau_M = eta/G is
        # the material Maxwell time.  `dt` is this step's step (updated by the
        # CFL block at `it == 1`), the same one the energy solve used.
        #
        # This is deliberately *after* the converged momentum solve: the step's
        # Stokes solve used `a tau^{n-1}` (the elastic force assembled in
        # `solve_flow!`), and the result here is `tau^n`, which only the *next*
        # step's momentum will see.  Advancing before the momentum solve (or
        # re-solving after this line) would feed a same-step elastic stress back
        # into its own momentum; G247 (d) reconstructs both sides of the step and
        # would catch it.  The energy solve of a Picard sweep happens before this
        # line, inside the iteration, but the energy equation reads neither tau
        # nor the elastic load, so the momentum order is what the coupling needs.
        if stress && eta_base_probe[] !== nothing
            eta_nodes = _nodal_eta(eta_base_probe[], sq)
            G_fn_step = has_G_fun ? _step_G_fun(Set(sq.leaves)) : nothing
            G_nodes_step = G_fn_step === nothing ? nothing :
                           Float64[G_fn_step(x, y) for (x, y) in sq.coords]
            band = nothing
            if tracer_history_stress
                G_part_eval = if pr.G_fun !== nothing
                    pr.G_fun
                elseif has_mm && _model_has_G(material_model)
                    np_s = length(swarm.x)
                    gvec = Vector{Float64}(undef, np_s)
                    w_tmp = Vector{Float64}(undef, mm_nmat)
                    @inbounds for k in 1:np_s
                        material_weights!(w_tmp, @view(swarm.C[:, k]), mm_nmat)
                        gvec[k] = material_mix_G(material_model, w_tmp)
                    end
                    gvec
                else
                    pr.shear_modulus
                end
                if vep_rm_active
                    lvs_ts = Set(sq.leaves)
                    cur_g_ts = fs_geom_ref === nothing ? geom : fs_geom_ref[]
                    ty_eval_ts = _ss_vep_tracer_yield_fn(
                        sq, ss, pr_step, cur_g_ts, pv, chi_iter,
                        material_model, comp_fields, mm_nmat, lvs_ts)
                    advance_tracer_stress!(swarm, sq, ux, uz, dt,
                                           eta_base_probe[], G_part_eval;
                                           corotation=pr.maxwell_corotation,
                                           tau_y_eval=ty_eval_ts,
                                           eta_damper=pr.yield_damper / pr.eta_ref,
                                           nthreads=tracer_threads)
                else
                    advance_tracer_stress!(swarm, sq, ux, uz, dt,
                                           eta_base_probe[], G_part_eval;
                                           corotation=pr.maxwell_corotation,
                                           nthreads=tracer_threads)
                end
            elseif vep_rm_active
                cur_g_vep = fs_geom_ref === nothing ? geom : fs_geom_ref[]
                lvs_vep = Set(sq.leaves)
                ty_nodes, dm_nodes = _ss_vep_yield_nodes(sq, ss, pr_step, cur_g_vep,
                                                         pv, chi_iter, material_model,
                                                         comp_fields, mm_nmat, lvs_vep)
                emin_vep, emax_vep = _vep_eta_bounds(pr_step, material_model)
                G_arg_vep = G_nodes_step !== nothing ? G_nodes_step : pr.shear_modulus
                band = _advance_maxwell_stress_vep!(
                    txx, tyy, txy, sq, ux, uz, dt, eta_nodes, G_arg_vep, ty_nodes;
                    eta_damper=dm_nodes, eta_min=emin_vep, eta_max=emax_vep,
                    corotation=pr.maxwell_corotation)
            elseif G_nodes_step !== nothing
                band = _advance_maxwell_stress!(txx, tyy, txy, sq, ux, uz, dt,
                                                eta_nodes, G_nodes_step;
                                                corotation=pr.maxwell_corotation)
            else
                band = _advance_maxwell_stress!(txx, tyy, txy, sq, ux, uz, dt,
                                                eta_nodes, pr.shear_modulus;
                                                corotation=pr.maxwell_corotation)
            end
            # G255: the Maxwell regime, reported once at the first step that has
            # a stress update.  The stress update has just built the *material*
            # nodal viscosity and this step's `dt`, which are exactly the two
            # inputs of the 2a closure `eta_eff = 1/(1/eta + 1/(G dt))`, so the
            # measurement is taken on the field the solve saw and at the step it
            # used.  Diagnostic only: `regime_report = false` skips it and leaves
            # the run bit-identical.
            if regime_report
                if G_nodes_step !== nothing
                    regime_last = maxwell_regime(eta_nodes, dt, G_nodes_step)
                    regime_G_last = maximum(G_nodes_step)
                else
                    regime_last = maxwell_regime(eta_nodes, dt, pr.shear_modulus)
                    regime_G_last = pr.shear_modulus
                end
                if !regime_reported
                    regime_reported = true
                    @info _maxwell_regime_message(regime_last, step + 1,
                                                  t + dt, dt,
                                                  regime_G_last, false)
                end
            end
            # G254: accumulate the validity-band maxima and warn once, at the
            # first step that leaves the band (only for the linearised Jaumann
            # step `:linear`; `:exact` integrates the rotation by the exact 2x2
            # matrix exponential with zero norm drift).  `band` is `nothing`
            # only for G <= 0, which the `stress` guard already excludes; the
            # explicit check keeps this a pure diagnostic either way.
            if corotation_guard && band !== nothing
                corot_band = (two_w_dt=max(corot_band.two_w_dt, band.two_w_dt),
                              two_taum_w=max(corot_band.two_taum_w,
                                             band.two_taum_w),
                              resolved_rotation=max(corot_band.resolved_rotation,
                                                    band.resolved_rotation))
                corot_band_steps += 1
                if pr.maxwell_corotation === :linear && !corot_band_warned &&
                   band.resolved_rotation > MAXWELL_COROTATION_BOUND
                    corot_band_warned = true
                    @warn _corotation_band_warning(step + 1, t + dt,
                                                   band.two_w_dt,
                                                   band.two_taum_w,
                                                   band.resolved_rotation)
                end
            end
        end
        # Stage W2: advance microphysical grain-size field via positivity-
        # preserving Strang-split paleowattmeter reaction + log-space transport
        # BEFORE AMR zeroes `ux`/`uz`.
        if grain_on
            gd_old = grain_d
            grain_d = solve_semquad_grain_size(
                sq, qt, pr_step, gd_old, grain_d_prev, theta, ux, uz,
                dt, dt_prev, step == 0;
                ev=grain_ev, ev_cmax=ev_cmax, kappa=grain_kappa,
                advection=advection, adv_scheme=grain_adv_scheme,
                ux_mesh=ux_mesh_step, uz_mesh=uz_mesh_step,
                eta_fun=eta_for_energy)
            grain_d_prev = gd_old
        end
        # Stage V2: advance particle-borne plastic strain weakening BEFORE
        # advecting particles so each particle samples the velocity/stress state
        # of the step it just deformed through.
        if tracer_history_weak && swarm !== nothing
            _ss_advance_tracer_plastic!(swarm, sq, ss, ux, uz, pv,
                                        theta, pr, dt;
                                        material_model=material_model,
                                        nthreads=tracer_threads)
        end
        # Stage W5: commit irreversible Katz partial melting depletion/porosity
        # update on particles BEFORE advecting them with this step's flow.
        if melt_active && melt_F_eq_step !== nothing && swarm !== nothing
            _, dF_ext_mean = _w5_commit_melting!(swarm, melt_F_eq_step,
                                                 melt_model::KatzMeltingModel,
                                                 melt_idx_dep, melt_idx_phi)
            melt_extracted_total += dF_ext_mean
        end
        # Stage U2: advect Lagrangian PIC tracers with this step's converged
        # velocity and finalized `dt` BEFORE `_amr_step!` zeroes `ux`/`uz`.
        if swarm !== nothing
            advect_tracers!(swarm, sq, ux, uz, dt; scheme=tracer_scheme,
                            substeps=tracer_substeps, nthreads=tracer_threads)
        end
        # Stage V5: advance Eulerian compositional fields (locally conservative
        # DG-SEM or CG-SEM + scalar Entropy Viscosity) BEFORE AMR zeroes `ux`/`uz`.
        if dg_vec !== nothing
            ux_dg = ux_mesh_step === nothing ? ux : (ux .- ux_mesh_step)
            uz_dg = uz_mesh_step === nothing ? uz : (uz .- uz_mesh_step)
            # Active free-surface walls are closed material boundaries
            # `(u - u_mesh) . n = 0`, not open inflow/outflow boundaries.
            dg_closed = !any(f -> f !== nothing, pr.wall_un)
            if dg_closed
                fs_top_w = fs_active && fs_top ? (geom isa FreeSurfaceAnnulus ? 2 : 4) : 0
                fs_bot_w = fs_active && fs_bot ? (geom isa FreeSurfaceAnnulus ? 1 : 3) : 0
                for wi in 1:4
                    (wi == fs_top_w || wi == fs_bot_w) && continue
                    if pr.wall_bc[wi] === :open
                        dg_closed = false
                        break
                    end
                end
            end
            for f in dg_vec
                advance_dg_field!(f, sq, qt, ux_dg, uz_dg, dt;
                                  cfl=dg_cfl, limit=dg_limit,
                                  closed_walls=dg_closed,
                                  nthreads=dg_threads)
            end
        elseif comp_ev_active
            for m in eachindex(comp_fields)
                c_old = comp_fields[m]
                c_new = solve_semquad_composition_ev(
                    sq, qt, c_old, comp_ev_prev[m], ux, uz,
                    dt, dt_prev, step == 0;
                    ev=comp_ev_c, ev_cmax=comp_ev_cmax, kappa=comp_kappa,
                    advection=advection, clamp_bounds=comp_ev_clamp,
                    ux_mesh=ux_mesh_step, uz_mesh=uz_mesh_step)
                comp_ev_prev[m] = c_old
                comp_fields[m] = c_new
            end
        end
        # Keep a handle on the second BDF2 level of the step that just finished:
        # `theta_prev` is overwritten below, and the opt-in exact-residual
        # diagnostic needs theta^(n-1) (no copy; the array is not mutated).
        theta_nm1_used = theta_prev
        theta_prev = theta_old
        t += dt
        step += 1

        if isfinite(cfl_tol)
            hmin = if sq.geom isa CartesianBox
                # historical E15 expression, bit for bit
                minimum(min(leaf_hx(qt, lf[1]), leaf_hy(qt, lf[1])) for lf in qt.leaves)
            else
                minimum_leaf_size(sq.geom, qt)
            end
            umax = maximum(hypot.(ux, uz))
            cfl_step = umax * dt / hmin
            if cfl_step > cfl_tol
                error("wall CFL $(cfl_step) exceeds cfl_tol=$cfl_tol at " *
                      "step $step (dt=$dt, hmin=$hmin, umax=$umax); reduce dt")
            end
        end

        tp = profile_steps ? time_ns() : 0
        stepdiag = _step_diagnostics(sq, qt, pr_step, theta, theta_prev, theta_nm1_used,
                                     ux, uz, dt, dt_prev, step, t, ev_field, phases,
                                     advection, eta_for_energy, W_last, U_last,
                                     bal_last; extdiag=extdiag, nu_cbf=nu_cbf,
                                     lat_theta_used=lat_theta_used,
                                     nu_undefined=nu_undefined)
        row = stepdiag.row
        Nut = stepdiag.Nut; Nub = stepdiag.Nub; Vr = stepdiag.Vr
        Ta = stepdiag.Ta; closure = stepdiag.closure
        push!(hist, row)
        tprof !== nothing && (tprof[4] += (time_ns() - tp) / 1.0e9)
        verbose && @printf("  step %4d t=%.3e dt=%.2e Nu=%.5f/%.5f Vrms=%.4e N=%d leaves=%d closure=%.3e\n",
                           step, t, dt, Nut, Nub, Vr, sq.N, length(qt.leaves), closure)

        # Stage W5: advance 1-D parameterized core temperature from CMB heat flux.
        if cc_active
            cur_g_cc = fs_geom_ref === nothing ? geom : fs_geom_ref[]
            q_cmb_step = _w5_cmb_mean_flux(cur_g_cc, pr_step, sq, theta, Nub)
            T_cmb_cur = advance_core_temperature(cc_model::CoreCoolingModel,
                                                 T_cmb_cur, q_cmb_step,
                                                 t - dt, dt;
                                                 q_cmb_prev=q_cmb_prev)
            q_cmb_prev = q_cmb_step
            push!(T_cmb_hist, T_cmb_cur)
        end

        # Time averages over t >= tavg_start (the diagnostic the earlier structured-grid layer has via
        # `tavg_start`); reported in the result as `avg`.
        if t >= tavg_start
            avg_n += 1
            avg_sut += Nut; avg_sub += Nub; avg_sv += Vr; avg_st += Ta
            avg_sut2 += Nut^2; avg_sub2 += Nub^2
            avg_sv2 += Vr^2; avg_st2 += Ta^2
        end

        # Stage V4: commit the step's ALE free-surface displacement, evict the
        # obsolete geometry stamp from `run_ctx` caches (`V2-BUG-009`), rebuild
        # `(ss, sq)` on the new geometry (logical node indices on `qt` are
        # invariant, so nodal fields require zero re-interpolation), and clamp/
        # relocate Lagrangian tracers into the deformed domain.
        if fs_active
            g_prev_fs = fs_geom_ref[]
            g_next_fs = if fs_geom_step === g_prev_fs
                advance_free_surface(g_prev_fs, sq, ux, uz, dt;
                                     top=fs_top, bot=fs_bot,
                                     kappa_surf=fs_kappa_surf,
                                     scheme=fs_scheme,
                                     surface_process=fs_hooks.surface_process,
                                     ale_smoothing=fs_ale_sm_eff,
                                     ale_stiff_wall=fs_ale_sw_eff)
            else
                fs_geom_step::G
            end
            old_stamp = g_prev_fs.stamp
            fs_geom_ref[] = g_next_fs
            if old_stamp != g_next_fs.stamp
                evict_geometry_cache!(old_stamp; ctx=run_ctx)
            end
            sq_prev_fs = sq
            ss = make_semstokes(qt, p; geom=g_next_fs, pressure=pressure)
            sq = ss.su
            if dg_vec !== nothing
                _dg_ale_rescale!(dg_vec, sq_prev_fs, sq)
                if dg_limit
                    for f in dg_vec
                        dg_limit_bounds!(f, sq; bounds=f.bounds)
                    end
                end
            end
            if swarm !== nothing
                _fs_clamp_tracers!(swarm, g_next_fs, sq; nthreads=tracer_threads)
            end
        end

        # The AMR decision must depend only on `step`, not on whether this is the
        # final step of the run: otherwise a checkpoint written at the last step
        # stores a pre-AMR mesh, and a restart from it is not equivalent to the
        # uninterrupted run (which would have refined that step).
        if amr_every > 0 && step % amr_every == 0
            sq_pre_amr = (dg_vec !== nothing || comp_ev_active) ? sq : nothing
            amr = _amr_step!(ss, qt, theta, theta_prev; diag=diag, sq=sq,
                             refine_frac=refine_frac, coarsen_frac=coarsen_frac,
                             amr_passes=amr_passes, max_level=max_level,
                             max_leaves=max_leaves,
                             wall_min_level=wall_min_level,
                             wall_strip=wall_strip, symmetry=symmetry,
                             transfer_mode=transfer_mode,
                             hotspot_weight=hotspot_weight,
                             hotspot_frac=hotspot_frac,
                             hotspot_min_level=hotspot_min_level,
                             hotspot_mode=hotspot_mode,
                             hotspot_zmin=hotspot_zmin,
                             zero_side_eta=zero_side_eta,
                             side_strip=side_strip,
                             top_wall_level=top_wall_level,
                             top_wall_frac=top_wall_frac,
                             amr_hysteresis=amr_hysteresis,
                             amr_coarsen_gate=amr_coarsen_gate,
                             amr_cap_aware=amr_cap_aware,
                             amr_cooldown=cooldown_state,
                             amr_indicator=amr_indicator, ux=ux, uz=uz,
                             amr_weights=amr_weights,
                             comp_fields=comp_fields, dg_fields=dg_vec,
                             pr=pr_step, pv=pv, phases=phases,
                             material_model=material_model,
                             fs_top=(fs_active && fs_top),
                             fs_bot=(fs_active && fs_bot),
                             chi=chi, chi_prev=chi_prev, chi_iter=chi_iter,
                             txx=txx, tyy=tyy, txy=txy,
                             weak=weak, stress=(stress && !tracer_history_stress),
                             grain_size=grain_d, grain_size_prev=grain_d_prev,
                             grain_min=pr.grain_min, grain_max=pr.grain_max,
                             linear=linear,
                             zero_walls=zero_walls_theta,
                             tprof=tprof, profile_steps=profile_steps,
                             verbose=verbose)
            ss = amr.ss
            theta = amr.theta
            theta_prev = amr.theta_prev
            sq = amr.sq
            if !zero_walls_theta
                # Snap the newly transferred Dirichlet wall nodes to the exact
                # `Twall - base_T` target so curved-wall interpolation leaves
                # zero boundary drift (leave `theta_prev` as transferred so a
                # cold-started first step keeps its true previous level).
                # Non-Dirichlet (`:flux`/`:robin`) walls are left untouched.
                cur_g_amr = fs_geom_ref === nothing ? geom : fs_geom_ref[]
                for gid in 1:sq.N
                    x = sq.coords[gid][1]
                    y = sq.coords[gid][2]
                    h = cur_g_amr isa CartesianBox ? y : height(cur_g_amr, x, y)
                    if h <= 1.0e-14 && pr_step.bot_thermal === :fixed
                        theta[gid] = pr_step.Twall_bot - semquad_base_T(pr_step, cur_g_amr, x, y)
                    elseif h >= 1.0 - 1.0e-14 && pr_step.top_thermal === :fixed
                        theta[gid] = pr_step.Twall_top - semquad_base_T(pr_step, cur_g_amr, x, y)
                    end
                end
            end
            chi = amr.chi
            chi_prev = amr.chi_prev
            chi_iter = amr.chi_iter
            txx = amr.txx
            tyy = amr.tyy
            txy = amr.txy
            grain_d = amr.grain_size
            grain_d_prev = amr.grain_size_prev
            ux = amr.ux
            uz = amr.uz
            pv = amr.pv
            edot_field = amr.edot_field
            ev_field = amr.ev_field
            velocity_stale = amr.velocity_stale
            if swarm !== nothing
                relocate_tracers!(swarm, sq; nthreads=tracer_threads)
                if tracer_min_per_leaf > 0 || tracer_max_per_leaf > 0
                    control_tracer_population!(swarm, sq;
                                               min_per_leaf=tracer_min_per_leaf,
                                               max_per_leaf=tracer_max_per_leaf,
                                               seed=42 + step)
                end
            elseif dg_vec !== nothing
                for m in eachindex(dg_vec)
                    dg_vec[m] = transfer_dg_field(dg_vec[m], sq_pre_amr, sq, qt;
                                                  limit=dg_limit)
                end
            elseif comp_ev_active
                for m in eachindex(comp_fields)
                    comp_fields[m] = transfer_semquad(sq_pre_amr, comp_fields[m], sq;
                                                      mode=transfer_mode,
                                                      zero_walls=false, qt_new=qt)
                    comp_ev_prev[m] = transfer_semquad(sq_pre_amr, comp_ev_prev[m], sq;
                                                       mode=transfer_mode,
                                                       zero_walls=false, qt_new=qt)
                end
            end
        end
        if swarm !== nothing
            comp_fields = [project_tracers_to_semquad(swarm, sq, qt; field=m,
                                                      method=tracer_projection,
                                                      clamp_bounds=tracer_clamp,
                                                      nthreads=tracer_threads)
                           for m in 1:size(swarm.C, 1)]
            if tracer_history_weak
                chi = project_tracer_property_to_semquad(swarm, swarm.chi, sq, qt;
                                                         method=tracer_projection,
                                                         clamp_bounds=(0.0, 1.0),
                                                         nthreads=tracer_threads)
                chi_prev = copy(chi)
                chi_iter = copy(chi)
            end
            if tracer_history_stress
                txx = project_tracer_property_to_semquad(swarm, swarm.txx, sq, qt;
                                                         method=tracer_projection,
                                                         nthreads=tracer_threads)
                tyy = project_tracer_property_to_semquad(swarm, swarm.tyy, sq, qt;
                                                         method=tracer_projection,
                                                         nthreads=tracer_threads)
                txy = project_tracer_property_to_semquad(swarm, swarm.txy, sq, qt;
                                                         method=tracer_projection,
                                                         nthreads=tracer_threads)
            end
        elseif dg_vec !== nothing
            comp_fields = [dg_to_semquad(f, sq, qt; clamp_bounds=f.bounds)
                           for f in dg_vec]
        end

        # The step that just finished used `dt`; that is also the BDF2
        # `dt_prev` of the next step.  It must be updated *before* the
        # checkpoint write: an in-loop checkpoint (the production cadence,
        # e.g. every 200 steps) otherwise stores the previous step's `dt` as
        # `dt_prev`, and a resume would re-run the next BDF2 step with a stale
        # time step even when every other field is exact.  `dt` itself was
        # updated at the CFL block above (`it == 1`), i.e. it is this step's dt.
        dt_prev = dt

        if callback !== nothing
            tp = profile_steps ? time_ns() : 0
            callback((step=step, t=t, dt=dt, theta=copy(theta),
                      ux=copy(ux), uz=copy(uz), sq=sq, qt=qt))
            tprof !== nothing && (tprof[6] += (time_ns() - tp) / 1.0e9)
        end

        if !isempty(checkpoint_path) && checkpoint_every > 0 &&
           step % checkpoint_every == 0
            save_semquad_state(checkpoint_path, qt, theta, theta_prev, ux, uz, pv;
                               t=t, dt=dt, dt_prev=dt_prev, step=step, p=p,
                               config=run_config, meta=checkpoint_meta,
                               ev=ev_field, weak=chi, weak_prev=chi_prev,
                               txx=txx, tyy=tyy, txy=txy, tracers=swarm,
                               free_surface=(fs_geom_ref === nothing ? nothing : fs_geom_ref[]),
                               dg_fields=dg_vec,
                               comp_ev=(comp_ev_active ? comp_fields : nothing),
                               comp_ev_prev=comp_ev_prev,
                               grain_size=grain_d,
                               grain_size_prev=grain_d_prev,
                               T_cmb=(cc_active ? T_cmb_cur : nothing),
                               q_cmb_prev=(cc_active ? q_cmb_prev : nothing),
                               melt_extracted=(melt_active ? melt_extracted_total : nothing),
                               cooldown=cooldown_state)
        end

        # Steady-state detection, same criterion as the uniform driver: the
        # relative theta change and |dNu| must both stay below steady_tol for
        # `steady_window` consecutive steps (only after t > tmin).  Stage 0.5c2
        # adds the opt-in V_RMS condition (`steady_vrms`); the default path
        # evaluates the same arithmetic through `semquad_steady_step` with
        # `include_vrms=false`, so a pre-0.5c2 card is unchanged bit for bit.
        if isfinite(steady_tol)
            change_t = norm(theta - theta_prev) / max(norm(theta), 1.0e-30)
            # `nu_undefined=:nan` runs carry NaN in the two Nu columns (the pair
            # is undefined by construction); a NaN never settles, so make that
            # explicit instead of leaning on IEEE comparison semantics and keep
            # the criterion from firing.  With finite Nu columns `nu_ok` is
            # true and the historical arithmetic is unchanged.
            nu_ok = isfinite(Nut) && isfinite(Nub)
            dnu = (nu_ok && isfinite(Nu_prev)) ? abs(Nut - Nu_prev) : Inf
            dvr = isfinite(Vr_prev) ? abs(Vr - Vr_prev) : Inf
            if t > tmin && nu_ok &&
               semquad_steady_step(change_t, dnu, dvr, Nut, Vr, steady_tol;
                                   include_vrms=steady_vrms)
                steady_count += 1
                steady_count >= steady_window && break
            else
                steady_count = 0
            end
            Nu_prev = Nut
            Vr_prev = Vr
        end

        if tprof !== nothing
            push!(run_ctx.step_profile[],
                  (step=step, t=t, dt=dt, leaves=length(qt.leaves), N=sq.N,
                   stokes=tprof[1], work=tprof[2], energy=tprof[3],
                   diag=tprof[4], amr=tprof[5], callback=tprof[6],
                   total=(time_ns() - tp_step) / 1.0e9))
        end
    end

    # The last AMR cycle resets ux/uz to zero on the new mesh; re-solve so the
    # returned velocity (and any CFL/vorticity diagnostic) belongs to the
    # returned theta/mesh instead of being a zero field.
    # The final checkpoint must describe the *trajectory* state even though the
    # returned velocity is re-solved below: capture the stale marker first and
    # write it into the file, so a restart zeroes the diagnostic velocity again
    # (see `save_semquad_state(velocity_stale=...)`).
    final_velocity_stale = velocity_stale
    if velocity_stale && step > 0
        solve_flow!(stokes_scaling=stokes_scaling, t_eval=t)
        # Keep the invariant that every `solve_flow!` is followed by a fresh
        # snapshot even though this stage's driver reads no diagnostic after
        # this solve (the `RunState` follow-up will).
        snapshot!(diag)
    end

    # G257: the eta_ref convention, once more at the end of the run, on the
    # closure of the last flow solve (the final re-solve above has refreshed it if
    # the last step was an AMR cycle).  The developed state's interior Rayleigh
    # number is the quantity a reader lines a card up with a paper against.  The
    # first report's flag also suppresses this one for a run that solved nothing.
    if pr.eta_ref != 1.0 && eta_ref_reported[] && eta_probe[] !== nothing
        stats = _eta_ref_field_stats(sq, qt, eta_probe[], pr)
        @info _eta_ref_message(pr, stats, step, t, true, eta_ref_scale)
    end

    # Always leave a final checkpoint so a run that hits tstop/maxsteps can be
    # continued even when the last step is not a multiple of checkpoint_every.
    if !isempty(checkpoint_path) && step > 0
        save_semquad_state(checkpoint_path, qt, theta, theta_prev, ux, uz, pv;
                           t=t, dt=dt, dt_prev=dt_prev, step=step, p=p,
                           config=run_config, meta=checkpoint_meta,
                           ev=ev_field, weak=chi, weak_prev=chi_prev,
                           txx=txx, tyy=tyy, txy=txy, tracers=swarm,
                           free_surface=(fs_geom_ref === nothing ? nothing : fs_geom_ref[]),
                           dg_fields=dg_vec,
                           comp_ev=(comp_ev_active ? comp_fields : nothing),
                           comp_ev_prev=comp_ev_prev,
                           grain_size=grain_d,
                           grain_size_prev=grain_d_prev,
                           T_cmb=(cc_active ? T_cmb_cur : nothing),
                           q_cmb_prev=(cc_active ? q_cmb_prev : nothing),
                           melt_extracted=(melt_active ? melt_extracted_total : nothing),
                           cooldown=cooldown_state,
                           velocity_stale=final_velocity_stale)
    end

    # G255: report the Maxwell regime once more at the end of the run, with the
    # last stress step's material field and `dt` (the same measurement the
    # first-step record made, so a card can be diagnosed from either end of its
    # log).  Separate from the co-rotation report below: that one is an accuracy
    # band, this one is what viscosity field the solve actually saw.  A run with
    # `shear_modulus = 0`, and a `regime_report = false` run, log nothing here.
    if stress && regime_report && regime_last !== nothing
        @info _maxwell_regime_message(regime_last, step, t, dt,
                                      regime_G_last, true)
    end

    # G254: report the co-rotation validity band once per run, after every
    # stress step, so a run that stays inside the band still states its
    # measured headroom (the warning above is only for leaving it).  A run with
    # `shear_modulus = 0` never advances the stress, so it logs nothing here.
    if stress && corotation_guard && corot_band_steps > 0
        @info _corotation_band_report(corot_band_steps, corot_band.two_w_dt,
                                      corot_band.two_taum_w,
                                      corot_band.resolved_rotation,
                                      corot_band_warned)
    end

    avg = avg_n > 0 ? (n=avg_n, t_start=tavg_start,
                       Nu_top=avg_sut / avg_n, Nu_bot=avg_sub / avg_n,
                       Vrms=avg_sv / avg_n, meanT=avg_st / avg_n,
                       Nu_top_std=sqrt(max(avg_sut2 / avg_n - (avg_sut / avg_n)^2, 0.0)),
                       Nu_bot_std=sqrt(max(avg_sub2 / avg_n - (avg_sub / avg_n)^2, 0.0)),
                       Vrms_std=sqrt(max(avg_sv2 / avg_n - (avg_sv / avg_n)^2, 0.0)),
                       meanT_std=sqrt(max(avg_st2 / avg_n - (avg_st / avg_n)^2, 0.0))) : nothing
    # Names of the columns that were appended after the 18 base ones, in row
    # order, so a writer can emit a header without duplicating the conditions
    # (examples/case_realistic_2d.jl).  The default run has none.
    hist_extra = String[]
    semquad_latent_active(pr, phases) && push!(hist_extra, "closure_nolatent")
    nu_cbf && append!(hist_extra, ["Nu_cbf_top", "Nu_cbf_bot"])
    extdiag && push!(hist_extra, "resid_A")
    return (theta=theta, t=t, steps=step, history=hist, history_extra=hist_extra,
            qt=qt, ss=ss,
            ux=ux, uz=uz, pv=pv, avg=avg,
            weak=(weak || tracer_history_weak), chi=chi, chi_prev=chi_prev,
            # Maxwell stress history (2b): `nothing` unless
            # `shear_modulus > 0`.  Advanced once per step and, with
            # `shear_modulus > 0`, the previous step's value drives the next
            # Stokes solve through the elastic force term.
            txx=txx, tyy=tyy, txy=txy,
            # Final AMR hysteresis state (state, not configuration): the two
            # cooldown dicts and the cycle counter the driver owned for this run.
            cooldown=cooldown_state,
            # Stage U2: thermochemical PIC tracer swarm and projected nodal
            # compositional fields (`nothing` unless `tracers` was supplied).
            tracers=swarm, comp=comp_fields,
            # Stage V4: final geometry (evolved `FreeSurfaceBox` for ALE runs).
            geom=(fs_geom_ref === nothing ? geom : fs_geom_ref[]),
            # Stage V5: final Eulerian DG compositional fields (`nothing` unless
            # `dg_fields` was supplied).
            dg_fields=dg_vec,
            # Stage W2: final microphysical grain-size field (`nothing` unless
            # grain-size evolution is active).
            grain_size=grain_d,
            # Stage W5: 1-D core-cooling state & cumulative extracted melt.
            T_cmb=(cc_active ? T_cmb_cur : nothing),
            T_cmb_history=T_cmb_hist,
            melt_extracted=melt_extracted_total)
end

