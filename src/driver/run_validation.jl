function _initial_refine_composite_eta(sq::SemQuad, qt::Quadtree, pr::Params,
                                       theta::Vector{Float64},
                                       amr_weights::Union{Nothing,NamedTuple},
                                       tracers, tracer_projection::Symbol,
                                       tracer_clamp, dg_fields,
                                       comp_ev_fields,
                                       phases::Vector{PhaseTransition},
                                       material_model,
                                       fs_top::Bool, fs_bot::Bool)
    ux0 = zeros(Float64, sq.N)
    comp_ir = nothing
    if tracers !== nothing
        sw_tmp = copy(tracers)
        relocate_tracers!(sw_tmp, sq)
        comp_ir = [project_tracers_to_semquad(sw_tmp, sq, qt; field=m,
                                              method=tracer_projection,
                                              clamp_bounds=tracer_clamp)
                   for m in 1:size(sw_tmp.C, 1)]
    elseif dg_fields !== nothing
        dgs_tmp = dg_fields isa DGField ? DGField[dg_fields] : dg_fields
        if all(f -> length(f.leaves) == length(sq.leaves), dgs_tmp)
            comp_ir = [dg_to_semquad(f, sq, qt; clamp_bounds=f.bounds) for f in dgs_tmp]
        end
    elseif comp_ev_fields !== nothing && all(v -> length(v) == sq.N, comp_ev_fields)
        comp_ir = comp_ev_fields
    end
    return semquad_composite_indicator(
        sq, qt;
        weights=(amr_weights === nothing ? (theta=1.0, velocity=1.0) : amr_weights),
        theta=theta, ux=ux0, uz=ux0, comp=comp_ir,
        pr=pr, phases=phases, material_model=material_model,
        fs_top=fs_top, fs_bot=fs_bot)
end

@noinline function _validate_run_inputs(cfg::_SimConfig, qt::Quadtree,
                                        geom::AbstractGeometry)
    pr = cfg.pr
    cfg.assemble_threads >= 1 ||
        throw(ArgumentError("assemble_threads must be >= 1, got $(cfg.assemble_threads)"))
    cfg.tracer_threads >= 1 ||
        throw(ArgumentError("tracer_threads must be >= 1, got $(cfg.tracer_threads)"))
    cfg.dg_threads >= 1 ||
        throw(ArgumentError("dg_threads must be >= 1, got $(cfg.dg_threads)"))
    if cfg.cc_active
        pr.bot_thermal === :fixed ||
            throw(ArgumentError("core_cooling requires pr.bot_thermal === :fixed (got :$(pr.bot_thermal))"))
    end
    if cfg.melt_active
        cfg.melt_scales !== nothing ||
            throw(ArgumentError("melting_model requires melting_scales::MantleScales"))
        (isfinite(cfg.melt_X_H2O) && cfg.melt_X_H2O >= 0.0) ||
            throw(ArgumentError("melting_X_H2O must be finite and >= 0, got $(cfg.melt_X_H2O)"))
    end
    if cfg.has_mm_table
        isempty(cfg.phases) ||
            throw(ArgumentError("MaterialModel with ThermoTable(s) cannot be combined " *
                                "with explicit PhaseTransition entries: phase density " *
                                "jumps are already tabulated in the ThermoTable(s)."))
        !semquad_latent_active(pr, cfg.phases) ||
            throw(ArgumentError("MaterialModel with ThermoTable(s) cannot be combined " *
                                "with explicit phase latent heat (pr.latent_L): use " *
                                "MaterialModel(...; table_latent=true) instead."))
        !_model_has_B(cfg.material_model) ||
            throw(ArgumentError("MaterialModel with ThermoTable(s) cannot be combined " *
                                "with nonzero MaterialSpec.B: compositional density " *
                                "contrasts are computed directly from the per-lithology ThermoTable(s)."))
    end
    if cfg.tp_active
        tp_v = cfg.tp_model::TwoPhaseModel
        _tp_check_wall_lists(geom, tp_v.pc_dirichlet_walls, tp_v.pf_dirichlet_walls;
                             caller="run_semquad_simulation (two_phase)")
        if tp_v.mode === :coupled && cfg.pressure === :discontinuous &&
           !isempty(tp_v.pc_dirichlet_walls)
            throw(ArgumentError(
                "TwoPhaseModel(mode=:coupled) with pressure=:discontinuous (SemDGP) " *
                "does not support pc_dirichlet_walls = $(tp_v.pc_dirichlet_walls) " *
                "(use pf_dirichlet_walls for permeable melt extraction or pressure=:continuous)."))
        end
        if tp_v.mode === :coupled && cfg.linear in (:schur_cg, :lagged)
            throw(ArgumentError("TwoPhaseModel(mode=:coupled) supports linear=:direct, :mg, or :auto " *
                                "(got linear=:$(cfg.linear))."))
        end
        if !(cfg.pic_mode in (:picard, :anderson))
            throw(ArgumentError("two_phase supports pic_mode=:picard or :anderson (got :$(cfg.pic_mode))"))
        end
        if tp_v.mode === :coupled && !isempty(tp_v.pc_dirichlet_walls)
            rwbc_tp = ntuple(i -> pr.wall_bc[i] === :same ? pr.bc : pr.wall_bc[i], 4)
            _has_open_wall(geom, rwbc_tp) || throw(ArgumentError(
                "TwoPhaseModel(mode=:coupled, pc_dirichlet_walls=$(tp_v.pc_dirichlet_walls)) " *
                "requires at least one :open wall in Params.wall_bc to satisfy global compaction compatibility " *
                "(use pf_dirichlet_walls for a permeable melt-extraction boundary on a closed domain)."))
        end
    elseif cfg.w5_hooks.porosity0 !== nothing || cfg.w5_hooks.volatile0 !== nothing
        throw(ArgumentError("porosity0 and volatile0 require two_phase::TwoPhaseModel"))
    end
    if !cfg.has_mm && !cfg.fs_active && !cfg.tp_active
        pr.eta_law in (:expT, :expTz, :arrhenius, :tosi, :composite) ||
            throw(ArgumentError("run_semquad_simulation requires eta_law=:expT, " *
                                ":expTz, :arrhenius, :tosi or :composite"))
    else
        pr.eta_law in (:const, :expT, :expTz, :arrhenius, :tosi, :composite) ||
            throw(ArgumentError("run_semquad_simulation: invalid eta_law=:$((pr.eta_law))"))
    end
    if cfg.fs_active
        (isfinite(cfg.fs_theta) && 0.0 <= cfg.fs_theta <= 1.0) ||
            throw(ArgumentError("fs_theta must be in [0, 1] (got $(cfg.fs_theta))"))
        (isfinite(cfg.fs_gamma_top) && cfg.fs_gamma_top >= 0.0) ||
            throw(ArgumentError("fs_gamma_top must be finite and >= 0 (got $(cfg.fs_gamma_top))"))
        (isfinite(cfg.fs_gamma_bot) && cfg.fs_gamma_bot >= 0.0) ||
            throw(ArgumentError("fs_gamma_bot must be finite and >= 0 (got $(cfg.fs_gamma_bot))"))
        (isfinite(cfg.fs_kappa_surf) && cfg.fs_kappa_surf >= 0.0) ||
            throw(ArgumentError("fs_kappa_surf must be finite and >= 0 (got $(cfg.fs_kappa_surf))"))
        cfg.fs_scheme in (:kinematic, :semi_implicit, :euler) ||
            throw(ArgumentError("fs_scheme must be :kinematic, :semi_implicit or :euler (got :$(cfg.fs_scheme))"))
        cfg.fs_ale_sm_eff in (:linear, :laplace, :weighted_laplace) ||
            throw(ArgumentError("fs_ale_smoothing must be :linear, :laplace, or :weighted_laplace (got :$(cfg.fs_ale_sm_eff))"))
        (isfinite(cfg.fs_ale_sw_eff) && cfg.fs_ale_sw_eff >= 0.0) ||
            throw(ArgumentError("fs_ale_stiff_wall must be finite and >= 0 (got $(cfg.fs_ale_sw_eff))"))
        resolved_wbc = ntuple(i -> pr.wall_bc[i] === :same ? pr.bc : pr.wall_bc[i], 4)
        top_widx = geom isa FreeSurfaceAnnulus ? 2 : 4
        bot_widx = geom isa FreeSurfaceAnnulus ? 1 : 3
        if cfg.fs_top && resolved_wbc[top_widx] !== :open
            throw(ArgumentError("$(geometry_name(geom)) with fs_top=true requires top/outer wall :open " *
                                "(wall_bc[$top_widx] = :open in Params; got :$(resolved_wbc[top_widx]))"))
        end
        if cfg.fs_bot && resolved_wbc[bot_widx] !== :open
            throw(ArgumentError("$(geometry_name(geom)) with fs_bot=true requires bottom/inner wall :open " *
                                "(wall_bc[$bot_widx] = :open in Params; got :$(resolved_wbc[bot_widx]))"))
        end
        if cfg.fs_top && cfg.fs_bot && cfg.fs_gamma_top <= 0.0 && cfg.fs_gamma_bot <= 0.0
            throw(ArgumentError("$(geometry_name(geom)) with dual free surfaces (fs_top=true, fs_bot=true) " *
                                "requires positive FSSA stabilization (fs_gamma_top > 0 or fs_gamma_bot > 0) " *
                                "to remove the rigid-translation nullspace."))
        end
    end
    cfg.tracer_scheme in (:rk2, :rk4) ||
        throw(ArgumentError("tracer_scheme must be :rk2 or :rk4, got :$(cfg.tracer_scheme)"))
    cfg.tracer_projection in (:lumped, :cell_average) ||
        throw(ArgumentError("tracer_projection must be :lumped or :cell_average, got :$(cfg.tracer_projection)"))
    cfg.tracer_substeps >= 1 ||
        throw(ArgumentError("tracer_substeps must be >= 1, got $(cfg.tracer_substeps)"))
    cfg.tracer_min_per_leaf >= 0 && cfg.tracer_max_per_leaf >= 0 ||
        throw(ArgumentError("tracer_min_per_leaf and tracer_max_per_leaf must be >= 0"))
    cfg.steady_window >= 1 ||
        throw(ArgumentError("steady_window must be >= 1"))
    check_seam_compat(qt, geom)
    if cfg.eta_ref_scale !== nothing
        (cfg.eta_ref_scale isa NamedTuple &&
         all(k -> haskey(cfg.eta_ref_scale, k) && isfinite(cfg.eta_ref_scale[k]) &&
                  cfg.eta_ref_scale[k] > 0.0,
             (:rho, :g, :alpha, :dT, :d, :kappa))) ||
            throw(ArgumentError("eta_ref_scale must be `nothing` or a NamedTuple " *
                                "with positive finite entries rho, g, alpha, dT, " *
                                "d, kappa (the dimensional scale set of the " *
                                "card, used to report the reference viscosity in " *
                                "Pa s)"))
    end
    cfg.mass_form in (:anelastic, :boussinesq) ||
        throw(ArgumentError("mass_form must be :anelastic or :boussinesq"))
    cfg.nu_undefined in (:refuse, :nan) ||
        throw(ArgumentError("nu_undefined must be :refuse (default: the " *
                            "undefined mapped Nusselt pair throws) or :nan " *
                            "(opt-in: fill the two Nu history columns with NaN " *
                            "when the mapped base wall reference is " *
                            "non-positive), got :$(cfg.nu_undefined)"))
    cfg.linear in (:direct, :schur_cg, :mg, :lagged, :auto) ||
        throw(ArgumentError("linear must be :direct, :schur_cg, :mg, :lagged " *
                            "or :auto"))
    cfg.stokes_scaling in SEMSTOKES_SCALINGS ||
        throw(ArgumentError("stokes_scaling must be :none or :equilibrated"))
    cfg.mg_smoother in (:auto, :jacobi, :sgs, :vanka) ||
        throw(ArgumentError("mg_smoother must be :auto, :jacobi, :sgs or :vanka (got :$(cfg.mg_smoother))"))
    cfg.mg_smoothing in (:auto, :uniform, :taper) ||
        throw(ArgumentError("mg_smoothing must be :auto, :uniform or :taper"))
    (cfg.mg_omega === nothing || 0.0 < cfg.mg_omega < 1.0) ||
        throw(ArgumentError("mg_omega must be in (0,1) or `nothing`"))
    cfg.tavg_start >= 0.0 ||
        throw(ArgumentError("tavg_start must be >= 0"))
    0.0 < cfg.pic_relax_init <= 1.0 ||
        throw(ArgumentError("pic_relax must be in (0, 1]"))
    0.0 <= cfg.pic_eta_relax <= 1.0 ||
        throw(ArgumentError("pic_eta_relax must be in [0, 1]"))
    0.0 < cfg.pic_u_relax <= 1.0 ||
        throw(ArgumentError("pic_u_relax must be in (0, 1]"))
    if pr.eta_law === :tosi && cfg.maxpic > 1
        throw(ArgumentError("eta_law=:tosi requires maxpic=1 (lagged viscosity); " *
                            "iterating within a step diverges"))
    end
    cfg.pic_div_window >= 0 ||
        throw(ArgumentError("pic_div_window must be >= 0"))
    cfg.pic_div_factor > 1.0 ||
        throw(ArgumentError("pic_div_factor must be > 1"))
    cfg.pic_mode in (:picard, :newton, :anderson) ||
        throw(ArgumentError("pic_mode must be :picard, :newton, or :anderson"))
    cfg.anderson_m >= 0 ||
        throw(ArgumentError("anderson_m must be >= 0 (got $(cfg.anderson_m))"))
    if cfg.pic_mode === :anderson && cfg.pic_eta_relax < 1.0
        throw(ArgumentError("pic_mode=:anderson requires pic_eta_relax == 1.0 " *
                            "(stateful strain-rate blending breaks fixed-point consistency)"))
    end
    cfg.latent_scheme in (:implicit, :lagged) ||
        throw(ArgumentError("latent_scheme must be :implicit or :lagged"))
    0.0 <= cfg.weak_chi0 <= 1.0 ||
        throw(ArgumentError("weak_chi0 must be in [0, 1]"))
    w5 = cfg.w5_hooks
    (isfinite(w5.weak_ev) && w5.weak_ev >= 0.0) ||
        throw(ArgumentError("weak_ev must be finite and >= 0, got $(w5.weak_ev)"))
    (isfinite(w5.weak_ev_cmax) && w5.weak_ev_cmax >= 0.0) ||
        throw(ArgumentError("weak_ev_cmax must be finite and >= 0, got $(w5.weak_ev_cmax)"))
    w5.maxwell_advection in (:none, :cn, :bdf2, :be) ||
        throw(ArgumentError("maxwell_advection must be :none, :cn, :bdf2, or :be, got :$(w5.maxwell_advection)"))
    (isfinite(w5.maxwell_ev) && w5.maxwell_ev >= 0.0) ||
        throw(ArgumentError("maxwell_ev must be finite and >= 0, got $(w5.maxwell_ev)"))
    (isfinite(w5.maxwell_ev_cmax) && w5.maxwell_ev_cmax >= 0.0) ||
        throw(ArgumentError("maxwell_ev_cmax must be finite and >= 0, got $(w5.maxwell_ev_cmax)"))
    (isfinite(w5.maxwell_kappa) && w5.maxwell_kappa >= 0.0) ||
        throw(ArgumentError("maxwell_kappa must be finite and >= 0, got $(w5.maxwell_kappa)"))
    if cfg.tracer_history_stress && w5.maxwell_advection !== :none
        throw(ArgumentError("tracer_history_stress=true cannot be combined with " *
                            "maxwell_advection=:$(w5.maxwell_advection): tracers already " *
                            "advect particle-borne stress"))
    end
    cfg.pic_reject_max >= 0 ||
        throw(ArgumentError("pic_reject_max must be >= 0"))
    0.0 <= cfg.pic_reject_clamp < 1.0 ||
        throw(ArgumentError("pic_reject_clamp must be in [0, 1)"))
    cfg.pic_reject_res > 1.0 ||
        throw(ArgumentError("pic_reject_res must be > 1"))
    cfg.newton_maxit >= 1 || throw(ArgumentError("newton_maxit must be >= 1"))
    cfg.newton_krylov >= 1 || throw(ArgumentError("newton_krylov must be >= 1"))
    cfg.newton_restart >= 1 || throw(ArgumentError("newton_restart must be >= 1"))
    cfg.newton_ls >= 1 || throw(ArgumentError("newton_ls must be >= 1"))
    cfg.newton_geo_safety >= 0.0 ||
        throw(ArgumentError("newton_geo_safety must be >= 0"))
    if cfg.pic_mode === :newton
        (cfg.linear === :direct || cfg.linear === :mg || cfg.linear === :auto) ||
            throw(ArgumentError("pic_mode=:newton supports linear=:direct, " *
                                "linear=:mg or linear=:auto (got linear=:$(cfg.linear))"))
    end
    cfg.max_leaves >= 1 || throw(ArgumentError("max_leaves must be >= 1"))
    cfg.grain_adv_scheme in (:cn, :be, :bdf2) ||
        throw(ArgumentError("grain_adv_scheme must be :cn, :be or :bdf2, got :$(cfg.grain_adv_scheme)"))
    (isfinite(cfg.grain_ev) && cfg.grain_ev >= 0.0) ||
        throw(ArgumentError("grain_ev must be finite and >= 0, got $(cfg.grain_ev)"))
    (isfinite(cfg.grain_kappa) && cfg.grain_kappa >= 0.0) ||
        throw(ArgumentError("grain_kappa must be finite and >= 0, got $(cfg.grain_kappa)"))
    if cfg.tracer_history_stress && !cfg.stress
        throw(ArgumentError("tracer_history_stress=true requires shear_modulus > 0, " *
                            "G_fun, or a MaterialModel with shear_modulus > 0"))
    end
    if !(geom isa CartesianBox)
        gname = geometry_name(geom)
        cfg.symmetry === :none ||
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
    end
    if _geom_periodic(geom) && pr.side_thermal !== :insulating
        throw(ArgumentError("a periodic geometry ($(geometry_name(geom))) does " *
                            "not support side_thermal=:fixed: the periodic seam " *
                            "is an interior identification, not a boundary wall.  " *
                            "Keep side_thermal=:insulating on a periodic domain."))
    end
    if geom isa PolarAnnulus || geom isa FreeSurfaceAnnulus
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
    elseif geom isa AxisymmetricShell
        abs((geom.R1 - geom.R0) - 1.0) <= 1.0e-12 ||
            throw(ArgumentError("the axisymmetric spherical shell physics requires " *
                                "R1 - R0 = 1: the nondimensional height is " *
                                "h = r - R0 in [0, 1].  Got R1 - R0 = $(geom.R1 - geom.R0) " *
                                "for R0 = $(geom.R0), R1 = $(geom.R1)."))
    end
    cfg.pressure in (:continuous, :discontinuous) ||
        throw(ArgumentError("pressure must be :continuous or :discontinuous (got :$(cfg.pressure))"))
    if cfg.nu_undefined === :nan && !_nu_pair_defined(geom, pr)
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
    cfg.initial_refine >= 0 || throw(ArgumentError("initial_refine must be >= 0"))
    cfg.max_level >= 1 || throw(ArgumentError("max_level must be >= 1"))
    cfg.wall_min_level >= 0 || throw(ArgumentError("wall_min_level must be >= 0"))
    0.0 < cfg.wall_strip < 0.5 || throw(ArgumentError("wall_strip must be in (0, 0.5)"))
    cfg.amr_indicator in (:theta, :velocity, :both, :composite) ||
        throw(ArgumentError("amr_indicator must be :theta, :velocity, :both or :composite"))
    cfg.amr_weights !== nothing && _validate_amr_weights(cfg.amr_weights)
    cfg.symmetry in (:none, :x) ||
        throw(ArgumentError("symmetry must be :none or :x"))
    cfg.amr_hysteresis >= 0 ||
        throw(ArgumentError("amr_hysteresis must be >= 0"))
    cfg.amr_cap_aware && !cfg.amr_coarsen_gate &&
        throw(ArgumentError("amr_cap_aware requires amr_coarsen_gate=true: " *
                            "the legacy gate-off coarsening branch has no " *
                            "mark-protection hook for the fallback marks"))
    cfg.transfer_mode in (:nodal, :l2) ||
        throw(ArgumentError("transfer_mode must be :nodal or :l2"))
    cfg.checkpoint_every >= 0 ||
        throw(ArgumentError("checkpoint_every must be >= 0"))
    cfg.restart_physics in (:refuse, :allow) ||
        throw(ArgumentError("restart_physics must be :refuse or :allow (got " *
                            ":$(cfg.restart_physics)): :refuse (the default) stops a " *
                            "restart whose physics differs from the checkpoint, " *
                            ":allow continues it deliberately with one warning " *
                            "and a reset first time step."))
    if isfinite(pr.H_half_life)
        (cfg.mass_form in (:boussinesq, :anelastic)) ||
            throw(ArgumentError("H_half_life requires mass_form=:boussinesq or :anelastic"))
    end
    !isnan(cfg.tstop) && cfg.tstop >= 0.0 ||
        throw(ArgumentError("tstop must be a non-NaN value >= 0 (got " *
            "tstop=$(cfg.tstop)): a negative stop time would integrate the run " *
            "backwards."))
    (cfg.tstop > 0.0 || cfg.tstop == Inf || cfg.maxsteps == 0) ||
        throw(ArgumentError("tstop must be > 0 (or Inf: stop on maxsteps) " *
            "when the run integrates (got tstop=$(cfg.tstop), maxsteps=$(cfg.maxsteps)): " *
            "the time loop would never advance.  Pass tstop > 0 or Inf, or " *
            "maxsteps = 0 for a build-only run."))
    isfinite(cfg.dt0) && cfg.dt0 > 0.0 ||
        throw(ArgumentError("dt0 must be finite and > 0 (got dt0=$(cfg.dt0)): a " *
            "negative or zero first step integrates backwards or stalls the " *
            "time loop."))
    cfg.dtmax >= cfg.dt0 ||
        throw(ArgumentError("dtmax must be >= dt0 (got dt0=$(cfg.dt0), " *
            "dtmax=$(cfg.dtmax)): the first step would exceed the documented maximum " *
            "step and the step-control clamp would silently shrink it."))
    isfinite(cfg.dtmin) && cfg.dtmin > 0.0 ||
        throw(ArgumentError("dtmin must be finite and > 0 (got dtmin=$(cfg.dtmin)): " *
            "a zero/negative floor defeats the CFL step control."))
    cfg.maxsteps >= 0 ||
        throw(ArgumentError("maxsteps must be >= 0 (got maxsteps=$(cfg.maxsteps))"))
    return nothing
end

@noinline function _run_initial_refine!(
        cfg::_SimConfig, qt::Quadtree, p::Int, ss::SemStokes,
        theta::Vector{Float64}, geom::G,
        theta_ic::Union{Nothing,Function},
        tracers::Union{Nothing,TracerSwarm},
        dg_init::Union{Nothing,Vector{DGField}},
        comp_ev_init::Union{Nothing,Vector{Vector{Float64}}},
        grain_d0_init::Union{Nothing,Vector{Float64}},
        porosity0_init::Union{Nothing,Vector{Float64}},
        volatile0_init::Union{Nothing,Vector{Float64}},
        Tbot_init_chk::Float64) where {G<:AbstractGeometry}
    pr = cfg.pr
    sq = ss.su
    cooldown_state = AmrCooldown()
    for _ in 1:cfg.initial_refine
        length(qt.leaves) < cfg.max_leaves || break
        if cfg.amr_indicator === :theta
            eta = semquad_gradient_jump(sq, qt, theta)
        elseif cfg.amr_indicator === :composite
            eta = _initial_refine_composite_eta(
                sq, qt, pr, theta, cfg.amr_weights, tracers,
                cfg.tracer_projection, cfg.tracer_clamp, dg_init, comp_ev_init,
                cfg.phases, cfg.material_model,
                cfg.fs_active && cfg.fs_top, cfg.fs_active && cfg.fs_bot)
        else
            ux0 = zeros(Float64, sq.N)
            eta = cfg.amr_indicator === :velocity ?
                  semquad_velocity_jump(sq, qt, ux0, ux0) :
                  semquad_combined_jump(sq, qt, theta, ux0, ux0)
        end
        protect = Set{NTuple{3,Int}}()
        if geom isa CartesianBox
            for lf in qt.leaves
                if lf[3] == 0 || lf[3] == qt.ny0 * (1 << lf[1]) - 1
                    push!(protect, lf)
                end
            end
            amr_cycle_balanced!(qt, eta; refine_frac=cfg.refine_frac,
                                coarsen_frac=cfg.coarsen_frac,
                                max_level=cfg.max_level,
                                max_leaves=cfg.max_leaves,
                                symmetry=cfg.symmetry, protect=protect,
                                wall_min_level=cfg.wall_min_level,
                                wall_strip=cfg.wall_strip,
                                cooldown=cooldown_state,
                                hysteresis_cycles=cfg.amr_hysteresis,
                                coarsen_gate=cfg.amr_coarsen_gate,
                                cap_aware=cfg.amr_cap_aware, geom=geom)
            refine_wall_to_min!(qt, cfg.wall_min_level; strip=cfg.wall_strip,
                                symmetry=cfg.symmetry, geom=geom)
        else
            for lf in qt.leaves
                if _amr_wall_leaf(geom, qt, lf)
                    push!(protect, lf)
                end
            end
            amr_cycle_balanced!(qt, eta; refine_frac=cfg.refine_frac,
                                coarsen_frac=cfg.coarsen_frac,
                                max_level=cfg.max_level,
                                max_leaves=cfg.max_leaves,
                                symmetry=cfg.symmetry, protect=protect,
                                wall_min_level=cfg.wall_min_level,
                                wall_strip=cfg.wall_strip,
                                cooldown=cooldown_state,
                                hysteresis_cycles=cfg.amr_hysteresis,
                                coarsen_gate=cfg.amr_coarsen_gate,
                                cap_aware=cfg.amr_cap_aware, geom=geom)
            refine_wall_to_min!(qt, cfg.wall_min_level; strip=cfg.wall_strip,
                                symmetry=cfg.symmetry, geom=geom)
        end
        if cfg.symmetry === :x
            mirror_close!(qt; max_level=cfg.max_level)
            balance!(qt; symmetry=:x)
        end
        eta_cap = copy(eta)
        for lf in qt.leaves
            get!(eta_cap, lf, 0.0)
        end
        merged, budget_ok = semquad_enforce_leaf_budget!(
            qt, eta_cap; max_leaves=cfg.max_leaves, protect=Set{NTuple{3,Int}}(),
            symmetry=cfg.symmetry)
        merged > 0 && cfg.verbose &&
            @printf("    AMR budget: merged %d quartets -> %d leaves\n", merged,
                    length(qt.leaves))
        budget_ok || @warn "leaf budget not reachable: $(length(qt.leaves)) leaves > max_leaves=$(cfg.max_leaves) (all remaining quartets are protected or unbalanced)"
        ss2 = make_semstokes(qt, p; geom=geom, pressure=cfg.pressure)
        if theta_ic === nothing
            theta = transfer_semquad(sq, theta, ss2.su; mode=cfg.transfer_mode,
                                     zero_walls=cfg.zero_walls_theta, qt_new=qt)
        else
            theta = [Float64(theta_ic(x, y)) for (x, y) in ss2.su.coords]
            if cfg.zero_walls_theta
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
        if dg_init !== nothing
            rho_init_dg = _driver_ala_rho_fun(pr, geom, cfg.mass_form)
            for m in eachindex(dg_init)
                dg_init[m] = transfer_dg_field(dg_init[m], sq, ss2.su, qt;
                                               limit=cfg.dg_limit,
                                               rho_fun=rho_init_dg)
            end
        end
        cons2 = (comp_ev_init !== nothing && cfg.comp_ev_clamp !== nothing) ||
                grain_d0_init !== nothing ||
                (porosity0_init !== nothing && cfg.tp_active &&
                 (cfg.tp_model::TwoPhaseModel).porosity_clamp !== nothing) ||
                volatile0_init !== nothing ? semquad_constraints(ss2.su, qt) : nothing
        if comp_ev_init !== nothing
            for m in eachindex(comp_ev_init)
                v = transfer_semquad(sq, comp_ev_init[m], ss2.su;
                                     mode=cfg.transfer_mode,
                                     zero_walls=false, qt_new=qt)
                if cfg.comp_ev_clamp !== nothing
                    lo_c, hi_c = cfg.comp_ev_clamp
                    _enforce_hanging_c0_bounded!(v, ss2.su, cons2, lo_c, hi_c)
                end
                comp_ev_init[m] = v
            end
        end
        if grain_d0_init !== nothing
            grain_d0_init = transfer_semquad(sq, grain_d0_init, ss2.su;
                                             mode=cfg.transfer_mode,
                                             zero_walls=false, qt_new=qt)
            _enforce_hanging_c0_bounded!(grain_d0_init, ss2.su, cons2,
                                         pr.grain_min, pr.grain_max)
        end
        if porosity0_init !== nothing
            porosity0_init = transfer_semquad(sq, porosity0_init, ss2.su;
                                              mode=cfg.transfer_mode,
                                              zero_walls=false, qt_new=qt)
            if cfg.tp_active && (cfg.tp_model::TwoPhaseModel).porosity_clamp !== nothing
                lo_p, hi_p = (cfg.tp_model::TwoPhaseModel).porosity_clamp
                _enforce_hanging_c0_bounded!(porosity0_init, ss2.su, cons2,
                                             Float64(lo_p), Float64(hi_p))
            end
        end
        if volatile0_init !== nothing
            volatile0_init = transfer_semquad(sq, volatile0_init, ss2.su;
                                              mode=cfg.transfer_mode,
                                              zero_walls=false, qt_new=qt)
            _enforce_hanging_c0_bounded!(volatile0_init, ss2.su, cons2, 0.0, Inf)
        end
        ss = ss2
        sq = ss.su
        (cfg.linear === :mg || cfg.linear === :auto) && _semquad_mg_drop_tree_entries!()
    end
    return ss, theta, dg_init, comp_ev_init, grain_d0_init, porosity0_init, volatile0_init
end

@noinline function _run_config_from_cfg(cfg::_SimConfig, geom::AbstractGeometry)
    w5 = cfg.w5_hooks
    rc = _run_config(cfg.pr;
                     amr_every=cfg.amr_every, refine_frac=cfg.refine_frac,
                     coarsen_frac=cfg.coarsen_frac, amr_passes=cfg.amr_passes,
                     max_leaves=cfg.max_leaves, max_level=cfg.max_level,
                     wall_min_level=cfg.wall_min_level,
                     wall_strip=cfg.wall_strip, symmetry=cfg.symmetry,
                     transfer_mode=cfg.transfer_mode,
                     amr_hysteresis=cfg.amr_hysteresis,
                     amr_coarsen_gate=cfg.amr_coarsen_gate,
                     amr_cap_aware=cfg.amr_cap_aware,
                     amr_indicator=cfg.amr_indicator,
                     amr_weights=cfg.amr_weights,
                     hotspot_weight=cfg.hotspot_weight,
                     hotspot_frac=cfg.hotspot_frac,
                     hotspot_min_level=cfg.hotspot_min_level,
                     hotspot_mode=cfg.hotspot_mode,
                     hotspot_zmin=cfg.hotspot_zmin,
                     zero_side_eta=cfg.zero_side_eta,
                     side_strip=cfg.side_strip,
                     top_wall_level=cfg.top_wall_level,
                     top_wall_frac=cfg.top_wall_frac,
                     advection=cfg.advection, ev=cfg.ev, ev_cmax=cfg.ev_cmax,
                     ev_alpha=cfg.ev_alpha, maxpic=cfg.maxpic,
                     pic_tol=cfg.pic_tol, pic_relax=cfg.pic_relax_init,
                     pic_mode=cfg.pic_mode, anderson_m=cfg.anderson_m,
                     pic_reject=cfg.pic_reject,
                     cfl=cfg.cfl, dtmax=cfg.dtmax, dtmin=cfg.dtmin,
                     mass_form=cfg.mass_form,
                     stokes_scaling=cfg.stokes_scaling,
                     latent_scheme=cfg.latent_scheme, phases=cfg.phases,
                     weak_chi0=cfg.weak_chi0,
                     weak_ev=w5.weak_ev, weak_ev_cmax=w5.weak_ev_cmax,
                     maxwell_advection=w5.maxwell_advection,
                     maxwell_ev=w5.maxwell_ev,
                     maxwell_ev_cmax=w5.maxwell_ev_cmax,
                     maxwell_kappa=w5.maxwell_kappa,
                     geom=geom, pressure=cfg.pressure,
                     fs_ale_smoothing=cfg.fs_ale_sm_eff,
                     fs_ale_stiff_wall=cfg.fs_ale_sw_eff,
                     core_cooling=cfg.cc_model,
                     melting_model=cfg.melt_model,
                     melting_X_H2O=cfg.melt_X_H2O,
                     melting_scales=cfg.melt_scales,
                     material_model=cfg.material_model,
                     two_phase=(cfg.tp_active ? cfg.tp_model : nothing),
                     dt_growth=cfg.dt_growth,
                     pic_adapt=cfg.pic_adapt,
                     pic_relax_min=cfg.pic_relax_min,
                     pic_eta_relax=cfg.pic_eta_relax,
                     pic_u_relax=cfg.pic_u_relax,
                     pic_reject_clamp=cfg.pic_reject_clamp,
                     pic_reject_res=cfg.pic_reject_res,
                     pic_reject_max=cfg.pic_reject_max,
                     newton_geo_safety=cfg.newton_geo_safety,
                     fs_top=cfg.fs_top,
                     fs_bot=cfg.fs_bot,
                     fs_theta=cfg.fs_theta,
                     fs_gamma_top=cfg.fs_gamma_top,
                     fs_gamma_bot=cfg.fs_gamma_bot,
                     fs_kappa_surf=cfg.fs_kappa_surf,
                     fs_scheme=cfg.fs_scheme,
                     fs_load_top=cfg.fs_hooks.load_top,
                     fs_load_bot=cfg.fs_hooks.load_bot,
                     fs_surface_process=cfg.fs_hooks.surface_process,
                     comp_B_fields=cfg.comp_B_fields,
                     deta_C_fields=cfg.deta_C_fields,
                     tracer_scheme=cfg.tracer_scheme,
                     tracer_projection=cfg.tracer_projection,
                     tracer_clamp=cfg.tracer_clamp,
                     tracer_min_per_leaf=cfg.tracer_min_per_leaf,
                     tracer_max_per_leaf=cfg.tracer_max_per_leaf,
                     tracer_substeps=cfg.tracer_substeps,
                     tracer_history_weak=cfg.tracer_history_weak,
                     tracer_history_stress=cfg.tracer_history_stress,
                     dg_cfl=cfg.dg_cfl,
                     dg_limit=cfg.dg_limit,
                     comp_ev_c=cfg.comp_ev_c,
                     comp_ev_cmax=cfg.comp_ev_cmax,
                     comp_kappa=cfg.comp_kappa,
                     comp_ev_clamp=cfg.comp_ev_clamp,
                     grain_adv_scheme=cfg.grain_adv_scheme,
                     grain_ev=cfg.grain_ev,
                     grain_kappa=cfg.grain_kappa)
    return rc
end
