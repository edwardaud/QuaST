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
                                        ale_stiff_wall::Float64,
                                        qt::Union{Nothing,Quadtree}=nothing,
                                        sq_prev::Union{Nothing,SemQuad}=nothing,
                                        ux_prev::Union{Nothing,Vector{Float64}}=nothing,
                                        uz_prev::Union{Nothing,Vector{Float64}}=nothing)::_NewtonALEHooks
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
    make_next_sq = qt === nothing ? nothing :
        ((ux_v::Vector{Float64}, uz_v::Vector{Float64}) -> begin
            g_n = advance_free_surface(g_old, sq, ux_v, uz_v, dt;
                                       top=top, bot=bot, kappa_surf=kappa_surf,
                                       scheme=scheme, surface_process=surface_process,
                                       ale_smoothing=ale_smoothing,
                                       ale_stiff_wall=ale_stiff_wall)
            return g_n === g_old ? nothing : make_semquad(qt, sq.p; geom=g_n)
        end)
    return _NewtonALEHooks(make_vel, make_vel_lin, make_next_sq, sq_prev, ux_prev, uz_prev)
end

@inline function _driver_ala_rho_fun(pr_step::Params, cur_geom::AbstractGeometry,
                                     mass_form::Symbol)
    (pr_step.refstate === nothing || mass_form !== :anelastic) && return nothing
    rs_t = pr_step.refstate
    is_box_t = cur_geom isa CartesianBox
    rmul_t = pr_step.rho_multiplier
    return (x::Float64, y::Float64) -> begin
        h = is_box_t ? y : height(cur_geom, x, y)
        r = semquad_rho(rs_t, h)
        rmul_t === nothing ? r : r * Float64(rmul_t(x, y))
    end
end

@noinline function _dg_ale_rescale!(dg_vec::Vector{DGField},
                                    sq_old::SemQuad, sq_new::SemQuad;
                                    rho_fun::Union{Nothing,Function}=nothing,
                                    rho_fun_new::Union{Nothing,Function}=rho_fun)
    p = sq_old.p
    fd = make_fedata(p, max(p - 1, 1))
    g_old = sq_old.geom
    g_new = sq_new.geom
    leaves = sq_old.leaves
    nv = (p + 1) * (p + 1)
    tmp = Vector{Float64}(undef, nv)
    @inbounds for (li, lf) in enumerate(leaves)
        Mold = _dg_mapped_mass_matrix(g_old, sq_old, lf, fd; rho_fun=rho_fun)
        Mnew = _dg_mapped_mass_matrix(g_new, sq_new, lf, fd; rho_fun=rho_fun_new)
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
    is_per = g_next.seam === :periodic_x
    @inbounds for k in eachindex(swarm.x)
        xk = is_per ? mod(swarm.x[k], g_next.Lx) : clamp(swarm.x[k], 0.0, g_next.Lx)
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

@noinline function _driver_commit_ale!(cfg::_SimConfig, st::_SimLoopState,
                                       fs_geom_step;
                                       ss_next=nothing,
                                       dg_ale_done::Bool=false)
    g_prev_fs = st.cur_geom
    reused_step = (fs_geom_step !== g_prev_fs)
    g_next_fs = if !reused_step
        advance_free_surface(g_prev_fs, st.sq, st.ux, st.uz, st.dt;
                             top=cfg.fs_top, bot=cfg.fs_bot,
                             kappa_surf=cfg.fs_kappa_surf,
                             scheme=cfg.fs_scheme,
                             surface_process=cfg.fs_hooks.surface_process,
                             ale_smoothing=cfg.fs_ale_sm_eff,
                             ale_stiff_wall=cfg.fs_ale_sw_eff)
    else
        fs_geom_step
    end
    old_stamp = g_prev_fs.stamp
    prev_prev_sq = st.sq_prev_ale
    st.cur_geom = g_next_fs
    st.fs_geom_ref === nothing || (st.fs_geom_ref[] = g_next_fs)
    # Keep `sq_prev_fs` cached for the next step's two-mesh BDF2 `M(t^{n-1})`,
    # evicting the two-steps-old geometry instead (`V2-P2-07`).
    if prev_prev_sq !== nothing
        pp_stamp = prev_prev_sq.geom.stamp
        if pp_stamp != old_stamp && pp_stamp != g_next_fs.stamp
            evict_geometry_cache!(pp_stamp; ctx=cfg.run_ctx)
        end
    end
    sq_prev_fs = st.sq
    st.sq_prev_ale = sq_prev_fs
    st.ux_prev_ale = copy(st.ux)
    st.uz_prev_ale = copy(st.uz)
    st.ss = (reused_step && ss_next !== nothing) ? ss_next :
            make_semstokes(st.qt, st.p; geom=g_next_fs, pressure=cfg.pressure)
    st.sq = st.ss.su
    if st.dg_vec !== nothing && !dg_ale_done
        rho_old_dg = _driver_ala_rho_fun(st.pr_step, g_prev_fs, cfg.mass_form)
        rho_new_dg = rho_old_dg === nothing ? nothing :
                     _driver_ala_rho_fun(st.pr_step, g_next_fs, cfg.mass_form)
        _dg_ale_rescale!(st.dg_vec, sq_prev_fs, st.sq;
                         rho_fun=rho_old_dg, rho_fun_new=rho_new_dg)
        if cfg.dg_limit
            M_lim = rho_new_dg === nothing ? nothing :
                    _dg_leaf_masses(st.sq, st.sq.leaves; rho_fun=rho_new_dg)
            for f in st.dg_vec
                dg_limit_bounds!(f, st.sq; bounds=f.bounds, masses=M_lim, qt=st.qt)
            end
        end
    end
    if st.swarm !== nothing
        _fs_clamp_tracers!(st.swarm, g_next_fs, st.sq; nthreads=cfg.tracer_threads)
    end
    return nothing
end
