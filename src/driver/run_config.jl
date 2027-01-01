# The run configuration and the restart guard of the production entry point.
#
# `run_semquad_simulation` records every setting that changes the trajectory in
# a `run_config` dictionary: the checkpoint stores it and a restart compares the
# stored values with the live run's.  `_run_config` builds that dictionary;
# `_restart_guard` then loads the `restart_from` checkpoint, refuses a state
# written under another physics revision, warns for a file that predates
# revision tracking, compares the stored configuration, checks the temperature
# field and returns the resumed `(qt, p, theta0)`.  Both are moved verbatim out
# of the entry point's body, which now only calls them.
#
# The configuration comparison separates the *physics parameter values* (the
# `_RESTART_PHYSICS_KEYS` below: `Ra`, the viscosity law and its parameters, the
# wall temperatures, `bc`, the yield/latent/phase/reference-state settings, ...)
# from the numerics and trajectory settings (AMR, advection, EV, Picard, CFL,
# dt bounds, ...).  A numerics change is always refused; a physics change is
# refused by default (the restart was written by other equations) and can be
# continued only with the explicit `restart_physics=:allow` protocol, which
# warns once and tells the driver to reset the first resumed time step (G291).
# The `physics_revision` check and the geometry check stay hard refusals in
# every mode: they are not parameter values a user can intentionally change.

"""
    _wall_value_marker(t)

Stable comparable marker for one per-wall tuple of function-or-`nothing`
entries (`wall_u`, `wall_un`): one `"none"`/`"custom"` token per wall,
comma-joined in the `(xminus, xplus, yminus, yplus)` order.  A function has no
canonical value to compare, so -- exactly like `eta_multiplier` and
`rho_multiplier` -- the guard records only *whether* a custom value is present,
not which one: a restart that swaps one function for another is not detectable,
and the docs state that limit.
"""
_wall_value_marker(t::NTuple{4,Union{Nothing,Function}}) =
    join((e === nothing ? "none" : "custom" for e in t), ",")

"""
    _RESTART_PHYSICS_KEYS

The `run_config` keys that record **physics parameter values** rather than
numerics or trajectory settings.  The restart guard compares every recorded key
against the live configuration; a differing *numerics* key (AMR cadence and
fractions, advection, EV, Picard controls, CFL, dt bounds, `mass_form`,
`stokes_scaling`, `latent_scheme`) is always refused, and so is a differing
`geometry` or `physics_revision`.  A differing key in this tuple means the
stored state was produced by *other equations*: the default
`restart_physics=:refuse` refuses it with the differing values, and
`restart_physics=:allow` continues deliberately (one warning, first resumed
`dt` reset to `dt0`, everything else kept; G291).

Why a separate tuple: the values are recorded either way (a checkpoint carries
them so the comparison *can* be made), but only the physics keys may be
overridden by the explicit protocol.  Not every entry changes the trajectory in
every card -- e.g. `deta_T` is inert for `eta_law=:expTz`, `supg`,
`div_penalty` and `eta_custom` are currently unwired `Params` fields -- but the
guard is deliberately conservative: a field of `Params` that could reach the
equations is listed, so wiring one up later cannot silently change what a
restart continues.
"""
const _RESTART_PHYSICS_KEYS = (
    # thermal forcing, heating and the base state
    "Ra", "H", "H_half_life", "Di", "heating_adiabatic", "heating_dissipation",
    "rho_heating", "rho_cp", "rho_ref_weight", "compress_p", "compress_gamma",
    # viscosity law and its parameters
    "eta_law", "deta_T", "eta_b", "eta_c", "eta_E", "eta_T0", "eta_const",
    "eta_min", "eta_max", "eta_soft", "eta_ref", "eta_custom",
    "eta_multiplier", "rho_multiplier",
    "k_fun", "H_fun", "G_fun",
    # boundary conditions and wall data
    "bc", "wall_bc", "wall_u", "wall_un", "wall_t", "wall_tn",
    "Twall_top", "Twall_bot", "Twall_left", "Twall_right", "side_thermal",
    "top_thermal", "bot_thermal", "qwall_top", "qwall_bot",
    "robin_alpha_top", "robin_alpha_bot",
    # rheology: Tosi law, composite law, yielding, weakening, viscoelasticity
    "tosi_etaT", "tosi_etaZ", "tosi_eta_star", "tosi_sigma_y", "tosi_eta_init",
    "tosi_eta0", "tosi_eta_min", "tosi_eta_max", "tosi_z_is_depth",
    "comp_Ad", "comp_Ed", "comp_Vd", "comp_As", "comp_Es", "comp_Vs", "comp_n",
    "comp_Tcut", "comp_eps_min", "comp_rule",
    "peierls_A", "peierls_E", "peierls_V", "peierls_sigma",
    "peierls_p", "peierls_q", "peierls_n",
    "yield_c", "yield_phi", "yield_taumax", "yield_eps_min", "yield_damper",
    "yield_c_grad", "yield_mu_grad", "yield_tensile",
    "weak_f", "weak_eps_ref", "weak_heal_time", "weak_mode", "weak_chi0",
    "shear_modulus", "maxwell_corotation", "maxwell_vep", "maxwell_corot_load",
    "deviatoric",
    "grain_m", "grain_p", "grain_k", "grain_E", "grain_V",
    "grain_recryst", "grain_min", "grain_max", "grain_d0",
    "comp_B", "deta_C",
    # phase transitions, latent heat and reference-state physics
    "phases", "latent_L", "latent_mode",
    "refstate", "ref_Tsurf", "ref_alpha", "ref_cp", "ref_g", "ref_rho0",
    "ref_nz", "ref_K0", "ref_K0prime", "ref_rho_fun", "ref_table",
    # free-surface & multi-component physical parameters (`V5-P1-22`)
    "fs_top", "fs_bot", "fs_gamma_top", "fs_gamma_bot", "fs_kappa_surf",
    "fs_load_top", "fs_load_bot", "fs_surface_process",
    "comp_B_fields", "deta_C_fields",
    # Stage W5 + X3: core cooling, partial melting, two-phase Darcy-Stokes & MaterialModel
    "core_cooling", "melting_model", "melting_scales", "two_phase", "material_model",
    # numerical terms that are physical-model coefficients of Params
    "supg", "div_penalty",
)

function _fs_load_marker(ld)
    ld === nothing && return "none"
    if ld isa WaterLoadModel
        return string("water:", ld.gamma_water, ":", ld.y_sea)
    end
    return "custom"
end

function _fs_surface_process_marker(sp)
    sp === nothing && return "none"
    flds = fieldnames(typeof(sp))
    return isempty(flds) ? string(nameof(typeof(sp))) :
           string(nameof(typeof(sp)), ":", join((getfield(sp, f) for f in flds), ","))
end

function _opt_float_vec_marker(v::Union{Nothing,AbstractVector{<:Real}})
    v === nothing && return "none"
    return join((Float64(x) for x in v), ",")
end

function _opt_tuple2_marker(t::Union{Nothing,Tuple{Real,Real}})
    t === nothing && return "none"
    return string(Float64(t[1]), ":", Float64(t[2]))
end

"""Is `k` a physics parameter value recorded in `_RESTART_PHYSICS_KEYS`?"""
_restart_physics_key(k::AbstractString) = k in _RESTART_PHYSICS_KEYS

"""
    _run_config(pr; settings...)

Build the `run_config` dictionary of one run: the canonical value of every
setting that changes the trajectory, taken from `pr` and from the driver
keywords listed in the signature (each is recorded under the key of the same
name in the body).  The checkpoint stores it and [`_restart_guard`](@ref)
compares it, so a resumed run cannot silently continue with a different setup;
a key an older checkpoint does not carry is skipped by the comparison, which is
why adding a key here does not invalidate historical files.
"""
function _run_config(pr::Params;
                     amr_every::Int,
                     refine_frac::Float64,
                     coarsen_frac::Float64,
                     amr_passes::Int,
                     max_leaves::Int,
                     max_level::Int,
                     wall_min_level::Int,
                     wall_strip::Float64,
                     symmetry::Symbol,
                     transfer_mode::Symbol,
                     amr_hysteresis::Int,
                     amr_coarsen_gate::Bool,
                     amr_cap_aware::Bool,
                     amr_indicator::Symbol,
                     amr_weights::Union{Nothing,NamedTuple}=nothing,
                     hotspot_weight::Float64,
                     hotspot_frac::Float64,
                     hotspot_min_level::Int,
                     hotspot_mode::Symbol,
                     hotspot_zmin::Float64,
                     zero_side_eta::Bool,
                     side_strip::Float64,
                     top_wall_level::Int,
                     top_wall_frac::Float64,
                     advection::Symbol,
                     ev::Float64,
                     ev_cmax::Float64,
                     ev_alpha::Int,
                     maxpic::Int,
                     pic_tol::Float64,
                     pic_relax::Float64,
                     pic_mode::Symbol,
                     anderson_m::Int=5,
                     pic_reject::Bool,
                     cfl::Float64,
                     dtmax::Float64,
                     dtmin::Float64,
                     mass_form::Symbol,
                     stokes_scaling::Symbol,
                     latent_scheme::Symbol,
                     phases::Vector{PhaseTransition},
                     weak_chi0::Float64,
                     geom::AbstractGeometry,
                     weak_ev::Float64=0.0,
                     weak_ev_cmax::Float64=0.052,
                     maxwell_advection::Symbol=:none,
                     maxwell_ev::Float64=0.5,
                     maxwell_ev_cmax::Float64=0.052,
                     maxwell_kappa::Float64=0.0,
                     pressure::Symbol=:continuous,
                     fs_ale_smoothing::Symbol=:linear,
                     fs_ale_stiff_wall::Float64=0.0,
                     core_cooling::Union{Nothing,CoreCoolingModel}=nothing,
                     melting_model::Union{Nothing,KatzMeltingModel}=nothing,
                     melting_X_H2O::Float64=0.0,
                     melting_scales::Union{Nothing,MantleScales}=nothing,
                     material_model::Union{Nothing,MaterialModel}=nothing,
                     two_phase::Union{Nothing,TwoPhaseModel}=nothing,
                     dt_growth::Float64=1.5,
                     pic_adapt::Bool=true,
                     pic_relax_min::Float64=0.05,
                     pic_eta_relax::Float64=1.0,
                     pic_u_relax::Float64=1.0,
                     pic_reject_clamp::Float64=0.0,
                     pic_reject_res::Float64=Inf,
                     pic_reject_max::Int=3,
                     newton_geo_safety::Float64=0.9,
                     fs_top::Bool=true,
                     fs_bot::Bool=false,
                     fs_theta::Float64=0.5,
                     fs_gamma_top::Float64=0.0,
                     fs_gamma_bot::Float64=0.0,
                     fs_kappa_surf::Float64=0.0,
                     fs_scheme::Symbol=:rk2,
                     fs_load_top=nothing,
                     fs_load_bot=nothing,
                     fs_surface_process=nothing,
                     comp_B_fields::Union{Nothing,Vector{Float64}}=nothing,
                     deta_C_fields::Union{Nothing,Vector{Float64}}=nothing,
                     tracer_scheme::Symbol=:rk2,
                     tracer_projection::Symbol=:nodal,
                     tracer_clamp::Union{Nothing,Tuple{Float64,Float64}}=nothing,
                     tracer_min_per_leaf::Int=0,
                     tracer_max_per_leaf::Int=0,
                     tracer_substeps::Int=1,
                     tracer_history_weak::Bool=false,
                     tracer_history_stress::Bool=false,
                     dg_cfl::Float64=0.5,
                     dg_limit::Bool=true,
                     comp_ev_c::Float64=0.5,
                     comp_ev_cmax::Float64=0.052,
                     comp_kappa::Float64=0.0,
                     comp_ev_clamp::Union{Nothing,Tuple{Float64,Float64}}=nothing,
                     grain_adv_scheme::Symbol=:bdf2,
                     grain_ev::Float64=0.5,
                     grain_kappa::Float64=0.0)
    run_config = Dict{String,Any}(
        "amr_every" => amr_every,
        "refine_frac" => refine_frac, "coarsen_frac" => coarsen_frac,
        "amr_passes" => amr_passes,
        "max_leaves" => max_leaves, "max_level" => max_level,
        "wall_min_level" => wall_min_level, "wall_strip" => wall_strip,
        "symmetry" => symmetry, "transfer_mode" => transfer_mode,
        # The balanced cycle is the only AMR policy; the key stays so a
        # checkpoint written before the classic policy was removed still
        # matches its recorded `balanced`. A file that
        # predates the key skips the comparison, like every key added later.
        "amr_policy" => "balanced", "amr_hysteresis" => amr_hysteresis,
        # The coarsening_allowed pre-check changes the mesh trajectory too,
        # so a restart must not switch it silently either; old checkpoints do not
        # carry the key and skip the comparison, like every key added later.
        "amr_coarsen_gate" => amr_coarsen_gate,
        # Opt-in cap-aware fallback changes the mesh trajectory when enabled;
        # old checkpoints lack the key and skip the comparison, new ones
        # cannot silently switch the mode on resume.
        "amr_cap_aware" => amr_cap_aware,
        "amr_indicator" => amr_indicator,
        "hotspot_weight" => hotspot_weight, "hotspot_frac" => hotspot_frac,
        "hotspot_min_level" => hotspot_min_level, "hotspot_mode" => hotspot_mode,
        "hotspot_zmin" => hotspot_zmin, "zero_side_eta" => zero_side_eta,
        "side_strip" => side_strip, "top_wall_level" => top_wall_level,
        "top_wall_frac" => top_wall_frac, "advection" => advection,
        "ev" => ev, "ev_cmax" => ev_cmax, "ev_alpha" => ev_alpha,
        "maxpic" => maxpic, "pic_tol" => pic_tol, "pic_relax" => pic_relax,
        "pic_mode" => pic_mode, "pic_reject" => pic_reject,
        "cfl" => cfl, "dtmax" => dtmax, "dtmin" => dtmin,
        "mass_form" => mass_form, "deviatoric" => pr.deviatoric,
        # Solver-side equilibration of the direct saddle (`:none` is the
        # historical path bit for bit).  It can change the answer of a failing
        # solve, so a restart must not switch it silently; old checkpoints do
        # not carry the key and are read as `none` by the guard below.
        "stokes_scaling" => stokes_scaling,
        # A decaying heating rate changes the trajectory as much as any of the
        # above; old checkpoints do not carry the key and skip the comparison.
        "H_half_life" => pr.H_half_life,
        # A weak zone is part of the rheology; a restart must not lose it.  The
        # key stores only whether one is set, because a function has no value to
        # compare; a user who changes it is told to start a fresh run.
        "eta_multiplier" => pr.eta_multiplier === nothing ? "none" : "custom",
        # The density hook changes the buoyancy (and, with a reference state,
        # the anelastic mass constraint), so it is part of the physics a restart
        # must not lose.  Same convention as `eta_multiplier`: a function has no
        # value to compare, only whether one is set.
        "rho_multiplier" => pr.rho_multiplier === nothing ? "none" : "custom",
        # The side walls are part of the physics of the run.
        "side_thermal" => pr.side_thermal,
        "Twall_left" => pr.Twall_left, "Twall_right" => pr.Twall_right)
    if amr_weights !== nothing
        parts_aw = String["$k=$(Float64(getproperty(amr_weights, k)))"
                          for k in sort(collect(keys(amr_weights)); by=String)]
        run_config["amr_weights"] = join(parts_aw, ",")
    else
        run_config["amr_weights"] = "none"
    end
    # Physics parameters that were missing from the guard before G290/G291.
    # The checkpoint recorded the numerics and *some* of the physics (viscosity
    # extras, yield, phases, ...), so a restart could silently change `Ra`, the
    # viscosity law, the wall temperatures or `bc` and continue the stored state
    # under other equations.  These are the `Params` values that were missing;
    # the guard classifies them with `_RESTART_PHYSICS_KEYS`, so a numerics
    # change stays refused in every mode while a physics change needs the
    # explicit `restart_physics=:allow` protocol.  Old checkpoints do not carry
    # the keys and skip the comparison (`haskey(run_config, k) || continue` in
    # `_restart_guard`), which is the historical silent behaviour.
    run_config["Ra"] = pr.Ra
    run_config["eta_law"] = pr.eta_law
    run_config["bc"] = pr.bc
    run_config["deta_T"] = pr.deta_T
    run_config["eta_b"] = pr.eta_b
    run_config["eta_c"] = pr.eta_c
    run_config["eta_E"] = pr.eta_E
    run_config["eta_T0"] = pr.eta_T0
    run_config["eta_const"] = pr.eta_const
    run_config["eta_min"] = pr.eta_min
    run_config["eta_max"] = pr.eta_max
    # Function-valued law override: only its presence is comparable, the
    # `eta_multiplier`/`rho_multiplier` marker convention.
    run_config["eta_custom"] = pr.eta_custom === nothing ? "none" : "custom"
    run_config["k_fun"] = pr.k_fun === nothing ? "none" : "custom"
    run_config["H_fun"] = pr.H_fun === nothing ? "none" : "custom"
    run_config["G_fun"] = pr.G_fun === nothing ? "none" : "custom"
    run_config["eta_soft"] = pr.eta_soft
    run_config["Twall_top"] = pr.Twall_top
    run_config["Twall_bot"] = pr.Twall_bot
    run_config["top_thermal"] = pr.top_thermal
    run_config["bot_thermal"] = pr.bot_thermal
    run_config["qwall_top"] = pr.qwall_top
    run_config["qwall_bot"] = pr.qwall_bot
    run_config["robin_alpha_top"] = pr.robin_alpha_top
    run_config["robin_alpha_bot"] = pr.robin_alpha_bot
    run_config["rho_ref_weight"] = pr.rho_ref_weight
    run_config["compress_p"] = pr.compress_p
    run_config["compress_gamma"] = pr.compress_gamma
    # Inert `Params` fields today (declared and stored, not read by the driver
    # yet): recorded so a future wiring cannot silently change a restart.
    run_config["supg"] = pr.supg
    run_config["div_penalty"] = pr.div_penalty
    # The shape and normalisation of the viscosity law change the trajectory just
    # as much as the AMR settings, so they are validated too (only for :tosi;
    # the other laws are fully described by their Params fields).
    if pr.eta_law === :tosi
        tl = pr.tosi
        run_config["tosi_etaT"] = tl.etaT
        run_config["tosi_etaZ"] = tl.etaZ
        run_config["tosi_eta_star"] = tl.eta_star
        run_config["tosi_sigma_y"] = tl.sigma_y
        run_config["tosi_eta_init"] = tl.eta_init
        run_config["tosi_eta0"] = tl.eta0
        run_config["tosi_eta_min"] = tl.eta_min
        run_config["tosi_eta_max"] = tl.eta_max
        run_config["tosi_z_is_depth"] = tl.z_is_depth
    elseif pr.eta_law === :composite
        # The composite law's parameters are not reconstructible from the
        # Params fields the other laws use, so store them explicitly: a restart
        # must not silently continue with a different rheology.
        run_config["comp_Ad"] = pr.comp_Ad
        run_config["comp_Ed"] = pr.comp_Ed
        run_config["comp_Vd"] = pr.comp_Vd
        run_config["comp_As"] = pr.comp_As
        run_config["comp_Es"] = pr.comp_Es
        run_config["comp_Vs"] = pr.comp_Vs
        run_config["comp_n"] = pr.comp_n
        run_config["comp_Tcut"] = pr.comp_Tcut
        run_config["comp_eps_min"] = pr.comp_eps_min
        # The combination rule changes the rheology (isostress vs isostrain), so
        # a restart must not switch it.  Old
        # checkpoints predate this key and skip the comparison, as with every
        # other key added after them.
        run_config["comp_rule"] = pr.comp_rule
        run_config["peierls_A"] = pr.peierls_A
        run_config["peierls_E"] = pr.peierls_E
        run_config["peierls_V"] = pr.peierls_V
        run_config["peierls_sigma"] = pr.peierls_sigma
        run_config["peierls_p"] = pr.peierls_p
        run_config["peierls_q"] = pr.peierls_q
        run_config["peierls_n"] = pr.peierls_n
        # `eta_T0`, `eta_min` and `eta_max` are recorded unconditionally above
        # (they belong to the law fields the other laws use too), so the
        # composite branch does not repeat them.
    end
    # Heating terms and the reference state also change the trajectory.
    run_config["Di"] = pr.Di
    run_config["heating_adiabatic"] = pr.heating_adiabatic
    run_config["heating_dissipation"] = pr.heating_dissipation
    run_config["rho_heating"] = pr.rho_heating
    run_config["rho_cp"] = pr.rho_cp
    run_config["H"] = pr.H
    # Drucker-Prager yield surface, including the depth-dependent profiles
    # (`yield_c_grad`, `yield_mu_grad`) and the
    # strain-weakening parameters (§9).  They change the trajectory exactly like
    # the viscosity law, so a restart must not silently continue with another
    # yield surface.  They are stored unconditionally; old checkpoints without
    # these keys skip the comparison (`haskey(run_config, k) || continue`).
    run_config["yield_c"] = pr.yield_c
    run_config["yield_phi"] = pr.yield_phi
    run_config["yield_taumax"] = pr.yield_taumax
    run_config["yield_eps_min"] = pr.yield_eps_min
    run_config["yield_damper"] = pr.yield_damper
    run_config["yield_c_grad"] = pr.yield_c_grad
    run_config["yield_mu_grad"] = pr.yield_mu_grad
    run_config["yield_tensile"] = pr.yield_tensile
    # Strain-weakening parameters and the initial value
    # of the field.  A checkpoint also stores the field itself (`weak`), so a
    # restart continues the same weakening state; these keys guard the physics.
    run_config["weak_f"] = pr.weak_f
    run_config["weak_eps_ref"] = pr.weak_eps_ref
    run_config["weak_heal_time"] = pr.weak_heal_time
    run_config["weak_mode"] = pr.weak_mode
    run_config["weak_chi0"] = weak_chi0
    run_config["weak_ev"] = weak_ev
    run_config["weak_ev_cmax"] = weak_ev_cmax
    run_config["maxwell_advection"] = maxwell_advection
    run_config["maxwell_ev"] = maxwell_ev
    run_config["maxwell_ev_cmax"] = maxwell_ev_cmax
    run_config["maxwell_kappa"] = maxwell_kappa
    # Latent heat (apparent heat capacity) and the phase list: both change the
    # trajectory, so a restart must not switch them silently.  The phase list is
    # stored as a canonical string; old checkpoints without these keys simply
    # skip them (`haskey(run_config, k) || continue` below).
    # Viscoelasticity and the per-wall tuple change the trajectory, so a restart
    # must not switch them silently.  The guard below tolerates keys an older
    # checkpoint does not carry (`haskey(run_config, k) || continue`), so adding
    # these does not invalidate existing files.
    # The physics revision is a *behaviour* version, not a parameter value:
    # 958af5e and 8c27a02 changed what the same `shear_modulus` means by
    # changing the Maxwell stress update, which no value comparison can see.
    # `PHYSICS_REVISION` is the single source of truth; its changelog is
    # `src/physics/revision.jl`.  The restart guard below refuses a file from
    # another revision and warns for a file that predates the key (it is
    # compared there with its own message, not by the generic loop).
    run_config["physics_revision"] = PHYSICS_REVISION
    run_config["shear_modulus"] = pr.shear_modulus
    run_config["maxwell_corotation"] = pr.maxwell_corotation
    run_config["maxwell_vep"] = pr.maxwell_vep
    run_config["maxwell_corot_load"] = pr.maxwell_corot_load
    run_config["grain_m"] = pr.grain_m
    run_config["grain_p"] = pr.grain_p
    run_config["grain_k"] = pr.grain_k
    run_config["grain_E"] = pr.grain_E
    run_config["grain_V"] = pr.grain_V
    run_config["grain_recryst"] = pr.grain_recryst
    run_config["grain_min"] = pr.grain_min
    run_config["grain_max"] = pr.grain_max
    run_config["grain_d0"] = pr.grain_d0
    run_config["comp_B"] = pr.comp_B
    run_config["deta_C"] = pr.deta_C
    # The Rayleigh-number reference viscosity divides every law viscosity in the
    # flow solve, so it changes the trajectory like any other physics parameter
    # (G257).  Old checkpoints do not carry the key and are resumed with the
    # default 1.0, which is the historical behaviour; a new checkpoint records it.
    run_config["eta_ref"] = pr.eta_ref
    run_config["wall_bc"] = join(string.(pr.wall_bc), ",")
    # The wall *motion* is part of the trajectory.  `wall_u` was a pre-existing
    # gap here (only `wall_bc` was recorded; BC_DESIGN.md §3.6 item 4) and
    # `wall_un` is new with G258.  Both are per-wall tuples of functions, which
    # cannot be serialised or compared, so each gets the
    # `eta_multiplier`/`rho_multiplier` marker: `none`/`custom` per wall.  The
    # guard tolerates keys an older checkpoint does not carry, so adding these
    # does not invalidate historical files.
    run_config["wall_u"] = _wall_value_marker(pr.wall_u)
    run_config["wall_un"] = _wall_value_marker(pr.wall_un)
    # BC stage 2/3: the per-wall *traction* changes the load vector, so it
    # changes the trajectory exactly like the wall motion.  Same marker (a
    # closure has no comparable value): `wall_t` is the tangential and
    # `wall_tn` the normal component.
    run_config["wall_t"] = _wall_value_marker(pr.wall_t)
    run_config["wall_tn"] = _wall_value_marker(pr.wall_tn)
    run_config["latent_L"] = pr.latent_L
    run_config["latent_mode"] = pr.latent_mode
    run_config["latent_scheme"] = latent_scheme
    run_config["phases"] = isempty(phases) ? "none" :
        join([string(pt.z0, ",", pt.width, ",", pt.slope, ",", pt.Tref, ",",
                    pt.drho, ",", pt.B, ",", pt.latent) for pt in phases], ";")
    if pr.refstate === nothing
        run_config["refstate"] = "none"
    else
        rs = pr.refstate
        run_config["refstate"] = rs.prof === nothing ? "adiabat" :
                                 "eos:" * string(rs.prof.eos)
        run_config["ref_Tsurf"] = rs.Tsurf
        run_config["ref_alpha"] = rs.alpha
        run_config["ref_cp"] = rs.cp
        run_config["ref_g"] = rs.g
        run_config["ref_rho0"] = rs.rho0
        run_config["ref_rho_fun"] = rs.rho_fun === nothing ? "none" : "custom"
        if rs.prof !== nothing
            run_config["ref_nz"] = rs.prof.n
            run_config["ref_K0"] = rs.prof.K0
            run_config["ref_K0prime"] = rs.prof.K0prime
            if rs.prof.table_meta !== nothing
                tm = rs.prof.table_meta
                run_config["ref_table"] = join(
                    (string(k, "=", getproperty(tm, k)) for k in sort(collect(keys(tm)); by=String)), ",")
            else
                run_config["ref_table"] = "none"
            end
        end
    end
    # The geometry/mapping layer is part of the trajectory: the same tree on
    # another geometry is another physical problem (the box path is the
    # identity map; a mapped geometry moves every leaf and every wall measure).
    # The record is the canonical `geometry_identity` string, so it carries the
    # kind *and* every shape parameter; a restart under a different geometry is
    # refused by the same key-by-key comparison below.  Old checkpoints have no
    # key and were necessarily written by the box (stage 0 has no other
    # production geometry); the guard reads them as the box and refuses a
    # mapped run's attempt to continue one.
    run_config["geometry"] = geometry_identity(geom)
    run_config["pressure"] = pressure
    run_config["fs_ale_smoothing"] = fs_ale_smoothing
    run_config["fs_ale_stiff_wall"] = fs_ale_stiff_wall
    run_config["anderson_m"] = anderson_m
    if core_cooling === nothing
        run_config["core_cooling"] = "none"
    else
        cc = core_cooling
        run_config["core_cooling"] = join(
            (getfield(cc, f) for f in fieldnames(CoreCoolingModel)), ",")
    end
    if melting_model === nothing
        run_config["melting_model"] = "none"
    else
        mm = melting_model
        run_config["melting_model"] = join(
            (getfield(mm, f) for f in fieldnames(KatzMeltingModel)), ",") *
            "," * string(melting_X_H2O)
    end
    if melting_scales === nothing
        run_config["melting_scales"] = "none"
    else
        ms = melting_scales
        run_config["melting_scales"] = join(
            (getfield(ms, f) for f in fieldnames(MantleScales)), ",")
    end
    run_config["material_model"] = material_model === nothing ? "none" :
        _material_model_config_str(material_model)
    run_config["two_phase"] = two_phase === nothing ? "none" :
        _two_phase_config_str(two_phase)
    # Additional trajectory-affecting time-stepping, Picard/Newton, free-surface,
    # and thermochemical/tracer/DG/grain controls (`V5-P1-22`).  Old checkpoints
    # lack these keys and skip them cleanly in `_restart_guard`.
    run_config["dt_growth"] = dt_growth
    run_config["pic_adapt"] = pic_adapt
    run_config["pic_relax_min"] = pic_relax_min
    run_config["pic_eta_relax"] = pic_eta_relax
    run_config["pic_u_relax"] = pic_u_relax
    run_config["pic_reject_clamp"] = pic_reject_clamp
    run_config["pic_reject_res"] = pic_reject_res
    run_config["pic_reject_max"] = pic_reject_max
    run_config["newton_geo_safety"] = newton_geo_safety
    run_config["fs_top"] = fs_top
    run_config["fs_bot"] = fs_bot
    run_config["fs_theta"] = fs_theta
    run_config["fs_gamma_top"] = fs_gamma_top
    run_config["fs_gamma_bot"] = fs_gamma_bot
    run_config["fs_kappa_surf"] = fs_kappa_surf
    run_config["fs_scheme"] = fs_scheme
    run_config["fs_load_top"] = _fs_load_marker(fs_load_top)
    run_config["fs_load_bot"] = _fs_load_marker(fs_load_bot)
    run_config["fs_surface_process"] = _fs_surface_process_marker(fs_surface_process)
    fs_h_res = if geom isa FreeSurfaceBox && geom.harmonic !== nothing
        length(geom.harmonic.t_knots)
    elseif geom isa FreeSurfaceAnnulus && geom.harmonic !== nothing
        length(geom.harmonic.s_knots)
    else
        0
    end
    run_config["fs_h_res"] = fs_h_res
    run_config["comp_B_fields"] = _opt_float_vec_marker(comp_B_fields)
    run_config["deta_C_fields"] = _opt_float_vec_marker(deta_C_fields)
    run_config["tracer_scheme"] = tracer_scheme
    run_config["tracer_projection"] = tracer_projection
    run_config["tracer_clamp"] = _opt_tuple2_marker(tracer_clamp)
    run_config["tracer_min_per_leaf"] = tracer_min_per_leaf
    run_config["tracer_max_per_leaf"] = tracer_max_per_leaf
    run_config["tracer_substeps"] = tracer_substeps
    run_config["tracer_history_weak"] = tracer_history_weak
    run_config["tracer_history_stress"] = tracer_history_stress
    run_config["dg_cfl"] = dg_cfl
    run_config["dg_limit"] = dg_limit
    run_config["comp_ev_c"] = comp_ev_c
    run_config["comp_ev_cmax"] = comp_ev_cmax
    run_config["comp_kappa"] = comp_kappa
    run_config["comp_ev_clamp"] = _opt_tuple2_marker(comp_ev_clamp)
    run_config["grain_adv_scheme"] = grain_adv_scheme
    run_config["grain_ev"] = grain_ev
    run_config["grain_kappa"] = grain_kappa
    return run_config
end

function _material_model_config_str(mm::MaterialModel)
    hdr = string(mm.eta_averaging, ",", mm.k_averaging, ",", mm.G_averaging, ",",
                 mm.H_averaging, ",", mm.B_averaging, ",", mm.table_interp, ",",
                 mm.table_Psurf_Pa, ",", mm.table_Tsurf_K, ",", mm.table_latent, ",",
                 mm.scale === nothing ? "none" :
                     join((getfield(mm.scale, f) for f in fieldnames(MantleScales)), ":"))
    specs = String[]
    for s in mm.materials
        vp = s.visc_pr
        tstr = s.table === nothing ? "none" :
               string(s.table.name, ":", s.table.format, ":", length(s.table.T), "x", length(s.table.P))
        push!(specs, string(
            s.name, "|", vp.eta_law, "|", vp.eta_const, "|", vp.deta_T, "|",
            vp.eta_b, "|", vp.eta_c, "|", vp.eta_E, "|", vp.eta_T0, "|",
            vp.comp_Ad, "|", vp.comp_Ed, "|", vp.comp_Vd, "|",
            vp.comp_As, "|", vp.comp_Es, "|", vp.comp_Vs, "|",
            vp.comp_n, "|", vp.comp_Tcut, "|", vp.comp_eps_min, "|", vp.comp_rule, "|",
            vp.peierls_A, "|", vp.peierls_E, "|", vp.peierls_V, "|", vp.peierls_sigma, "|",
            vp.peierls_p, "|", vp.peierls_q, "|", vp.peierls_n, "|", vp.grain_m, "|",
            s.eta_min, "|", s.eta_max, "|", s.eta_soft, "|",
            s.yield_c, "|", s.yield_phi, "|", s.yield_taumax, "|", s.yield_eps_min, "|",
            s.yield_damper, "|", s.yield_c_grad, "|", s.yield_mu_grad, "|", s.yield_tensile, "|",
            s.weak_f, "|", s.weak_eps_ref, "|", s.weak_heal_time, "|", s.weak_mode, "|",
            s.shear_modulus, "|", s.k, "|", s.H, "|", s.B, "|", tstr))
    end
    return string(hdr, ";", join(specs, ";"))
end
