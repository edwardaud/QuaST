# Initial mesh setup, restart restoration, and `_SimLoopState` construction
# for `_run_semquad_simulation`.

@noinline function _init_simulation_state(
        cfg::_SimConfig, qt_in::Quadtree, p_in::Int,
        theta0_in::Vector{Float64}, geom::G,
        run_config::Dict{String,Any},
        theta_ic::Union{Nothing,Function},
        tracers::Union{Nothing,TracerSwarm},
        dg_fields::Union{Nothing,DGField,Vector{DGField}},
        comp_ev_fields::Union{Nothing,Vector{Vector{Float64}}},
        grain_d0_field::Union{Nothing,Vector{Float64}}) where {G<:AbstractGeometry}
    pr = cfg.pr
    guard = _restart_guard(qt_in, p_in, theta0_in, run_config, cfg.restart_from;
                           restart_physics=cfg.restart_physics)
    restart = guard.restart
    physics_changed = guard.physics_changed
    qt = guard.qt
    p = guard.p
    theta0 = guard.theta0
    T_cmb_cur = pr.Twall_bot
    q_cmb_prev = nothing
    T_cmb_hist = nothing
    if cfg.cc_active
        cc_m = cfg.cc_model::CoreCoolingModel
        T_cmb_cur = (restart !== nothing && hasproperty(restart, :T_cmb) &&
                     restart.T_cmb !== nothing) ? Float64(restart.T_cmb) : cc_m.T_cmb0
        q_cmb_prev = (restart !== nothing && hasproperty(restart, :q_cmb_prev) &&
                      restart.q_cmb_prev !== nothing) ? Float64(restart.q_cmb_prev) : nothing
        T_cmb_hist = Float64[T_cmb_cur]
    end
    fs_geom_ref = cfg.fs_active ? Ref{G}(geom) : nothing
    if restart !== nothing && fs_geom_ref !== nothing &&
       hasproperty(restart, :free_surface) && restart.free_surface !== nothing
        fs_geom_ref[] = restart.free_surface::G
    end
    cur_geom_init = fs_geom_ref === nothing ? geom : fs_geom_ref[]
    ss = make_semstokes(qt, p; geom=cur_geom_init, pressure=cfg.pressure)
    sq = ss.su
    length(theta0) == sq.N ||
        throw(ArgumentError("theta0 has $(length(theta0)) entries, mesh needs $(sq.N)"))
    if cfg.annulus_ic !== :none
        (geom isa PolarAnnulus || geom isa FreeSurfaceAnnulus) ||
            throw(ArgumentError("annulus_ic=$(cfg.annulus_ic) needs the annulus " *
                                "geometry: pass geom=:annulus with " *
                                "annulus_R0/annulus_R1/annulus_Phi (or a " *
                                "PolarAnnulus / FreeSurfaceAnnulus object).  Got $(geometry_name(geom))."))
        theta_ic === nothing ||
            throw(ArgumentError("annulus_ic=$(cfg.annulus_ic) builds theta0 from " *
                                "the documented total temperature, so it cannot " *
                                "be combined with a theta_ic(x,y) perturbation " *
                                "closure.  Pass exactly one initial condition."))
        restart === nothing ||
            throw(ArgumentError("annulus_ic=$(cfg.annulus_ic) is a startup initial " *
                                "condition and cannot be combined with " *
                                "restart_from: the resumed checkpoint carries " *
                                "theta.  Drop annulus_ic, or restart without it."))
        pr_ic_use = cfg.cc_active ? _copy_params(pr; Twall_bot=T_cmb_cur) : pr
        icfun = (x, y) -> _annulus_ic_theta(cfg.annulus_ic, geom, pr_ic_use, x, y)
        theta0 = [Float64(icfun(x, y)) for (x, y) in sq.coords]
        theta_ic = icfun
    end
    _require_finite!(theta0, "theta0 (the initial temperature perturbation)",
                     "the driver entry, after restart/annulus_ic resolution")
    Tbot_init_chk = cfg.cc_active ? T_cmb_cur : pr.Twall_bot
    for gid in 1:sq.N
        x = sq.coords[gid][1]
        y = sq.coords[gid][2]
        h = cur_geom_init isa CartesianBox ? y : height(cur_geom_init, x, y)
        wall = (h <= 1.0e-14 && pr.bot_thermal === :fixed) ? Tbot_init_chk :
               ((h >= 1.0 - 1.0e-14 && pr.top_thermal === :fixed) ? pr.Twall_top : NaN)
        isnan(wall) && continue
        target = wall - semquad_base_T(pr, cur_geom_init, x, y)
        if target == 0.0 && abs(theta0[gid]) > 1.0e-12
            throw(ArgumentError("theta0 is the perturbation T-Tbar and must " *
                                "vanish on the top/bottom walls; node $gid at " *
                                "y=$y has theta0=$(theta0[gid])"))
        end
    end
    theta = copy(theta0)
    dg_init = nothing
    comp_ev_init = nothing
    grain_d0_init = grain_d0_field
    porosity0_init = cfg.w5_hooks.porosity0
    volatile0_init = cfg.w5_hooks.volatile0
    if restart === nothing && cfg.initial_refine > 0
        if dg_fields !== nothing
            dg_init = dg_fields isa DGField ? DGField[deepcopy(dg_fields)] :
                      DGField[deepcopy(f) for f in dg_fields]
            !isempty(dg_init) || throw(ArgumentError("dg_fields must be non-empty"))
            for (m, f) in enumerate(dg_init)
                length(f.leaves) == length(sq.leaves) ||
                    throw(ArgumentError("dg_fields[$m] has $(length(f.leaves)) leaves, initial mesh has $(length(sq.leaves))"))
            end
        end
        if comp_ev_fields !== nothing
            !isempty(comp_ev_fields) || throw(ArgumentError("comp_ev_fields must be non-empty"))
            for m in eachindex(comp_ev_fields)
                length(comp_ev_fields[m]) == sq.N ||
                    throw(ArgumentError("comp_ev_fields[$m] has $(length(comp_ev_fields[m])) entries, mesh needs $(sq.N)"))
            end
            comp_ev_init = [copy(v) for v in comp_ev_fields]
        end
        if grain_d0_init !== nothing
            length(grain_d0_init) == sq.N ||
                throw(ArgumentError("grain_d0_field has $(length(grain_d0_init)) entries, mesh needs $(sq.N)"))
            grain_d0_init = copy(grain_d0_init)
        end
        if porosity0_init !== nothing
            length(porosity0_init) == sq.N ||
                throw(ArgumentError("porosity0 has $(length(porosity0_init)) entries, mesh needs $(sq.N)"))
            porosity0_init = copy(porosity0_init)
        end
        if volatile0_init !== nothing
            length(volatile0_init) == sq.N ||
                throw(ArgumentError("volatile0 has $(length(volatile0_init)) entries, mesh needs $(sq.N)"))
            volatile0_init = copy(volatile0_init)
        end
        ss, theta, dg_init, comp_ev_init, grain_d0_init, porosity0_init, volatile0_init =
            _run_initial_refine!(
                cfg, qt, p, ss, theta, geom, theta_ic, tracers,
                dg_init, comp_ev_init, grain_d0_init, porosity0_init, volatile0_init,
                Tbot_init_chk)
        sq = ss.su
    end
    hist = Vector{Vector{Float64}}()
    if restart === nothing
        theta_prev = copy(theta)
        dt = cfg.dt0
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
        if physics_changed
            dt = cfg.dt0
            dt_prev = cfg.dt0
            @info "restart physics changed (restart_physics=:allow): the first " *
                  "resumed time step is reset to dt0=$(cfg.dt0) (checkpoint dt was " *
                  "$(restart.dt)); theta_prev and the BDF2 history are kept."
        end
        t = restart.t
        step = restart.step
        ux = copy(restart.ux)
        uz = copy(restart.uz)
        pv = copy(restart.pv)
        if hasproperty(restart, :velocity_stale) && restart.velocity_stale
            fill!(ux, 0.0); fill!(uz, 0.0); fill!(pv, 0.0)
        end
    end
    ev_field = (restart !== nothing && cfg.ev > 0.0) ? restart.ev : nothing
    velocity_stale = true
    cooldown_state =
        (restart !== nothing && restart.cooldown !== nothing) ?
        restart.cooldown : AmrCooldown()
    chi = nothing
    chi_prev = nothing
    chi_iter = nothing
    if cfg.weak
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
            chi = fill(cfg.weak_chi0, sq.N)
            chi_prev = copy(chi)
        end
        chi_iter = copy(chi)
    end
    txx = nothing
    tyy = nothing
    txy = nothing
    txx_prev = nothing
    tyy_prev = nothing
    txy_prev = nothing
    if cfg.stress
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
        if cfg.w5_hooks.maxwell_advection !== :none
            has_sp = restart !== nothing && hasproperty(restart, :txx_prev) &&
                     restart.txx_prev !== nothing && restart.tyy_prev !== nothing &&
                     restart.txy_prev !== nothing
            if has_sp
                (length(restart.txx_prev) == sq.N && length(restart.tyy_prev) == sq.N &&
                 length(restart.txy_prev) == sq.N) ||
                    throw(ArgumentError("checkpoint previous Maxwell stress fields must match mesh N=$(sq.N)"))
                txx_prev = copy(restart.txx_prev)
                tyy_prev = copy(restart.tyy_prev)
                txy_prev = copy(restart.txy_prev)
            else
                txx_prev = copy(txx)
                tyy_prev = copy(tyy)
                txy_prev = copy(txy)
            end
        end
    end
    grain_d = nothing
    grain_d_prev = nothing
    if cfg.grain_on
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
        elseif grain_d0_init !== nothing
            length(grain_d0_init) == sq.N ||
                throw(ArgumentError("grain_d0_field has $(length(grain_d0_init)) entries, " *
                                    "mesh needs $(sq.N)"))
            grain_d = clamp.(copy(grain_d0_init), pr.grain_min, pr.grain_max)
            grain_d_prev = copy(grain_d)
        else
            grain_d = fill(pr.grain_d0, sq.N)
            grain_d_prev = copy(grain_d)
        end
    end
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
        if cfg.comp_B_fields !== nothing
            length(cfg.comp_B_fields) == ncomp ||
                throw(ArgumentError("comp_B_fields has $(length(cfg.comp_B_fields)) entries, " *
                                    "swarm has $ncomp fields"))
            comp_B_vec = Float64.(cfg.comp_B_fields)
        else
            comp_B_vec = zeros(Float64, ncomp)
            comp_B_vec[1] = pr.comp_B
        end
        if cfg.deta_C_fields !== nothing
            length(cfg.deta_C_fields) == ncomp ||
                throw(ArgumentError("deta_C_fields has $(length(cfg.deta_C_fields)) entries, " *
                                    "swarm has $ncomp fields"))
            all(v -> isfinite(v) && v > 0.0, cfg.deta_C_fields) ||
                throw(ArgumentError("all deta_C_fields entries must be finite and > 0"))
            log_deta_C_vec = log.(Float64.(cfg.deta_C_fields))
        else
            log_deta_C_vec = zeros(Float64, ncomp)
            log_deta_C_vec[1] = log(pr.deta_C)
        end
        comp_buoy_active = any(v -> v != 0.0, comp_B_vec)
        comp_eta_active = any(v -> v != 0.0, log_deta_C_vec)
        relocate_tracers!(swarm, sq; nthreads=cfg.tracer_threads)
        comp_fields = [project_tracers_to_semquad(swarm, sq, qt; field=m,
                                                  method=cfg.tracer_projection,
                                                  clamp_bounds=cfg.tracer_clamp,
                                                  nthreads=cfg.tracer_threads)
                       for m in 1:ncomp]
    end
    melt_idx_dep = 0
    melt_idx_phi = 0
    melt_idx_h2o = nothing
    melt_extracted_total = (cfg.melt_active && restart !== nothing &&
                            hasproperty(restart, :melt_extracted) &&
                            restart.melt_extracted !== nothing) ?
                           Float64(restart.melt_extracted) : 0.0
    if cfg.melt_active
        if swarm !== nothing
            id_dep = findfirst(==("depletion"), swarm.names)
            id_phi = findfirst(==("porosity"), swarm.names)
            (id_dep !== nothing && id_phi !== nothing) ||
                throw(ArgumentError("melting_model requires \"depletion\" and \"porosity\" channels in swarm.names (got $(swarm.names))"))
            melt_idx_dep = id_dep::Int
            melt_idx_phi = id_phi::Int
            melt_idx_h2o = findfirst(==("water"), swarm.names)
            mm_m = cfg.melt_model::KatzMeltingModel
            sc_m = cfg.melt_scales::MantleScales
            inv_r_a_dT = 1.0 / (sc_m.rho0 * sc_m.alpha * sc_m.dT)
            comp_B_vec[melt_idx_phi] -= mm_m.drho_melt * inv_r_a_dT
            comp_B_vec[melt_idx_dep] -= mm_m.drho_dep * inv_r_a_dT
            comp_buoy_active = any(v -> v != 0.0, comp_B_vec)
        elseif !cfg.tp_active
            throw(ArgumentError("melting_model requires a TracerSwarm with \"depletion\" and \"porosity\" channels, or two_phase::TwoPhaseModel"))
        end
    end
    dg_vec = if restart !== nothing && hasproperty(restart, :dg_fields) &&
                restart.dg_fields !== nothing
        DGField[deepcopy(f) for f in restart.dg_fields]
    elseif dg_init !== nothing
        dg_init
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
        if cfg.comp_B_fields !== nothing
            length(cfg.comp_B_fields) == ncomp ||
                throw(ArgumentError("comp_B_fields has $(length(cfg.comp_B_fields)) entries, dg_fields has $ncomp"))
            comp_B_vec = Float64.(cfg.comp_B_fields)
        else
            comp_B_vec = zeros(Float64, ncomp)
            comp_B_vec[1] = pr.comp_B
        end
        if cfg.deta_C_fields !== nothing
            length(cfg.deta_C_fields) == ncomp ||
                throw(ArgumentError("deta_C_fields has $(length(cfg.deta_C_fields)) entries, dg_fields has $ncomp"))
            all(v -> isfinite(v) && v > 0.0, cfg.deta_C_fields) ||
                throw(ArgumentError("all deta_C_fields entries must be finite and > 0"))
            log_deta_C_vec = log.(Float64.(cfg.deta_C_fields))
        else
            log_deta_C_vec = zeros(Float64, ncomp)
            log_deta_C_vec[1] = log(pr.deta_C)
        end
        comp_buoy_active = any(v -> v != 0.0, comp_B_vec)
        comp_eta_active = any(v -> v != 0.0, log_deta_C_vec)
        comp_fields = [dg_to_semquad(f, sq, qt; clamp_bounds=f.bounds) for f in dg_vec]
    elseif comp_ev_active
        ev_src = comp_ev_resumed ? restart.comp_ev :
                 (comp_ev_init !== nothing ? comp_ev_init : comp_ev_fields)
        !isempty(ev_src) || throw(ArgumentError("comp_ev_fields must be non-empty"))
        ncomp = length(ev_src)
        for m in 1:ncomp
            length(ev_src[m]) == sq.N ||
                throw(ArgumentError("comp_ev_fields[$m] has $(length(ev_src[m])) entries, mesh needs $(sq.N)"))
        end
        if cfg.comp_B_fields !== nothing
            length(cfg.comp_B_fields) == ncomp ||
                throw(ArgumentError("comp_B_fields has $(length(cfg.comp_B_fields)) entries, comp_ev_fields has $ncomp"))
            comp_B_vec = Float64.(cfg.comp_B_fields)
        else
            comp_B_vec = zeros(Float64, ncomp)
            comp_B_vec[1] = pr.comp_B
        end
        if cfg.deta_C_fields !== nothing
            length(cfg.deta_C_fields) == ncomp ||
                throw(ArgumentError("deta_C_fields has $(length(cfg.deta_C_fields)) entries, comp_ev_fields has $ncomp"))
            all(v -> isfinite(v) && v > 0.0, cfg.deta_C_fields) ||
                throw(ArgumentError("all deta_C_fields entries must be finite and > 0"))
            log_deta_C_vec = log.(Float64.(cfg.deta_C_fields))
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
    if cfg.has_mm
        if comp_fields === nothing
            cfg.mm_nmat == 1 ||
                throw(ArgumentError("material_model with $(cfg.mm_nmat) materials requires a " *
                                    "compositional backend (tracers, dg_fields, or comp_ev_fields) " *
                                    "with $(cfg.mm_nmat - 1) or $(cfg.mm_nmat) fields"))
        else
            nc_s = length(comp_fields)
            (cfg.mm_nmat == nc_s || cfg.mm_nmat == nc_s + 1) ||
                throw(ArgumentError("material_model has $(cfg.mm_nmat) materials, incompatible " *
                                    "with $nc_s compositional fields " *
                                    "(expected $(cfg.mm_nmat) or $(cfg.mm_nmat - 1))"))
        end
        if cfg.has_mm_table && comp_buoy_active
            throw(ArgumentError("MaterialModel with ThermoTable(s) cannot be combined " *
                                "with nonzero comp_B / comp_B_fields: compositional density " *
                                "contrasts are computed directly from the per-lithology ThermoTable(s)."))
        end
    end
    if cfg.tracer_history_weak
        swarm !== nothing ||
            throw(ArgumentError("tracer_history_weak=true requires a TracerSwarm (pass tracers=...)"))
        if swarm.chi === nothing
            swarm.chi = fill(cfg.weak_chi0, length(swarm))
        end
        chi = project_tracer_property_to_semquad(swarm, swarm.chi, sq, qt;
                                                 method=cfg.tracer_projection,
                                                 clamp_bounds=(0.0, 1.0),
                                                 nthreads=cfg.tracer_threads)
        chi_prev = copy(chi)
        chi_iter = copy(chi)
    end
    if cfg.tracer_history_stress
        swarm !== nothing ||
            throw(ArgumentError("tracer_history_stress=true requires a TracerSwarm (pass tracers=...)"))
        if swarm.txx === nothing
            np_s = length(swarm)
            swarm.txx = zeros(Float64, np_s)
            swarm.tyy = zeros(Float64, np_s)
            swarm.txy = zeros(Float64, np_s)
        end
        txx = project_tracer_property_to_semquad(swarm, swarm.txx, sq, qt;
                                                 method=cfg.tracer_projection,
                                                 nthreads=cfg.tracer_threads)
        tyy = project_tracer_property_to_semquad(swarm, swarm.tyy, sq, qt;
                                                 method=cfg.tracer_projection,
                                                 nthreads=cfg.tracer_threads)
        txy = project_tracer_property_to_semquad(swarm, swarm.txy, sq, qt;
                                                 method=cfg.tracer_projection,
                                                 nthreads=cfg.tracer_threads)
    end
    porosity = nothing
    porosity_prev = nothing
    porosity_iter = nothing
    volatile = nothing
    volatile_prev = nothing
    ux_f = nothing
    uz_f = nothing
    p_c = nothing
    p_f = nothing
    if cfg.tp_active
        tp_m = cfg.tp_model::TwoPhaseModel
        if restart !== nothing && hasproperty(restart, :porosity) &&
           restart.porosity !== nothing
            length(restart.porosity) == sq.N ||
                throw(ArgumentError("checkpoint porosity has $(length(restart.porosity)) entries, mesh needs $(sq.N)"))
            porosity = copy(restart.porosity)
            porosity_prev = (hasproperty(restart, :porosity_prev) &&
                             restart.porosity_prev !== nothing) ?
                            copy(restart.porosity_prev) : copy(porosity)
            length(porosity_prev) == sq.N ||
                throw(ArgumentError("checkpoint porosity_prev has $(length(porosity_prev)) entries, mesh needs $(sq.N)"))
        elseif porosity0_init !== nothing
            length(porosity0_init) == sq.N ||
                throw(ArgumentError("porosity0 has $(length(porosity0_init)) entries, mesh needs $(sq.N)"))
            porosity = copy(porosity0_init)
            porosity_prev = copy(porosity)
        else
            porosity = zeros(Float64, sq.N)
            porosity_prev = zeros(Float64, sq.N)
        end
        porosity_iter = copy(porosity)
        if restart !== nothing && hasproperty(restart, :volatile) &&
           restart.volatile !== nothing
            length(restart.volatile) == sq.N ||
                throw(ArgumentError("checkpoint volatile has $(length(restart.volatile)) entries, mesh needs $(sq.N)"))
            volatile = copy(restart.volatile)
            volatile_prev = (hasproperty(restart, :volatile_prev) &&
                             restart.volatile_prev !== nothing) ?
                            copy(restart.volatile_prev) : copy(volatile)
            length(volatile_prev) == sq.N ||
                throw(ArgumentError("checkpoint volatile_prev has $(length(volatile_prev)) entries, mesh needs $(sq.N)"))
        elseif volatile0_init !== nothing
            length(volatile0_init) == sq.N ||
                throw(ArgumentError("volatile0 has $(length(volatile0_init)) entries, mesh needs $(sq.N)"))
            volatile = copy(volatile0_init)
            volatile_prev = copy(volatile)
        end
        ux_f = zeros(Float64, sq.N)
        uz_f = zeros(Float64, sq.N)
        np_tp = tp_m.mode === :coupled ? _ss_pN(ss) : sq.N
        p_c = zeros(Float64, np_tp)
        p_f = zeros(Float64, np_tp)
    end
    melt_depletion = nothing
    melt_depletion_prev = nothing
    if cfg.melt_active && swarm === nothing && cfg.tp_active
        if restart !== nothing && hasproperty(restart, :melt_depletion) &&
           restart.melt_depletion !== nothing
            length(restart.melt_depletion) == sq.N ||
                throw(ArgumentError("checkpoint melt_depletion has $(length(restart.melt_depletion)) entries, mesh needs $(sq.N)"))
            melt_depletion = copy(restart.melt_depletion)
            melt_depletion_prev = (hasproperty(restart, :melt_depletion_prev) &&
                                   restart.melt_depletion_prev !== nothing) ?
                                  copy(restart.melt_depletion_prev) : copy(melt_depletion)
            length(melt_depletion_prev) == sq.N ||
                throw(ArgumentError("checkpoint melt_depletion_prev has $(length(melt_depletion_prev)) entries, mesh needs $(sq.N)"))
        else
            melt_depletion = clamp.(porosity::Vector{Float64}, 0.0, 1.0)
            melt_depletion_prev = copy(melt_depletion)
        end
    end
    cfg.run_ctx.step_profile[] = cfg.profile_steps ? Any[] : nothing
    cfg.run_ctx.pic_diag[] = cfg.pic_diag ? Any[] : nothing
    cfg.linear === :auto &&
        (cfg.run_ctx.last_auto_choice[] = _SEMSTOKES_AUTO_CHOICE_NONE)
    sq_prev_ale_init = if restart !== nothing && cfg.fs_active &&
                          hasproperty(restart, :free_surface_prev) &&
                          restart.free_surface_prev !== nothing
        make_semquad(qt, p; geom=restart.free_surface_prev::G)
    else
        nothing
    end
    ux_prev_ale_init = nothing
    uz_prev_ale_init = nothing
    if sq_prev_ale_init !== nothing &&
       hasproperty(restart, :ux_prev_ale) && restart.ux_prev_ale !== nothing &&
       hasproperty(restart, :uz_prev_ale) && restart.uz_prev_ale !== nothing
        length(restart.ux_prev_ale) == sq.N && length(restart.uz_prev_ale) == sq.N ||
            throw(ArgumentError("checkpoint ux_prev_ale/uz_prev_ale length does not match mesh N=$(sq.N)"))
        ux_prev_ale_init = copy(restart.ux_prev_ale)
        uz_prev_ale_init = copy(restart.uz_prev_ale)
    end
    return _SimLoopState(
        qt, p, ss, sq, sq_prev_ale_init, ux_prev_ale_init, uz_prev_ale_init,
        nothing, nothing, cur_geom_init, fs_geom_ref,
        theta, theta_prev, ux, uz, pv,
        Float64[], Float64[], Float64[],
        t, dt, dt_prev, step, cfg.pic_relax_init,
        hist, ev_field, velocity_stale, cooldown_state,
        0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0, NaN, NaN,
        chi, chi_prev, chi_iter,
        txx, tyy, txy, txx_prev, tyy_prev, txy_prev,
        grain_d, grain_d_prev,
        swarm, dg_vec, comp_ev_active, comp_ev_prev, comp_fields,
        comp_B_vec, log_deta_C_vec, comp_buoy_active, comp_eta_active,
        melt_idx_dep, melt_idx_phi, melt_idx_h2o, melt_extracted_total,
        T_cmb_cur, q_cmb_prev, T_cmb_hist,
        porosity, porosity_prev, porosity_iter,
        volatile, volatile_prev, ux_f, uz_f, p_c, p_f, nothing,
        melt_depletion, melt_depletion_prev,
        nothing, nothing, nothing,
        0.0, 0.0, 0.0,
        0, 0,
        nothing, nothing,
        (two_w_dt=0.0, two_taum_w=0.0, resolved_rotation=0.0),
        0, false,
        nothing, pr.shear_modulus, false,
        false, 0.0, Inf, 0, pr, nothing, RunDiagnostics())
end
