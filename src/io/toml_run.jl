# Stage X4: One-command declarative TOML card simulation runner
# (wires parsed TOML cards, `[initial_condition]` expressions, physics models,
# and `[postprocess]` callbacks directly into `run_semquad_simulation`).

function _eval_ic_nodal(sq::SemQuad, ex::MathExpr2)
    out = Vector{Float64}(undef, sq.N)
    @inbounds for i in 1:sq.N
        x, y = sq.coords[i]
        v = ex(x, y)
        isfinite(v) || throw(ArgumentError(
            "initial_condition expression \"$(ex.source)\" produced non-finite value $v at ($x, $y)"))
        out[i] = v
    end
    return out
end

"""
    run_toml_card(card_or_path; output_dir=nothing, maxsteps=nothing,
                  tstop=nothing, verbose=nothing, overrides...) -> NamedTuple

Load (or accept a parsed) TOML parameter card, construct its mesh, initial
conditions (`[initial_condition]`), optional physics models (`[core_cooling]`,
`[melting]`, `[two_phase]`, `[[materials]]`, `[[phases]]`, `[tracers]`,
`[dg_fields]`, `[comp_ev]`), and declarative `[postprocess]` pipeline, execute
[`run_semquad_simulation`](@ref), and flush all requested outputs.

Returns `(result, card, artifacts)` where `artifacts` is `nothing` if neither
`[postprocess]` nor `output_dir` was supplied.
"""
function run_toml_card(card_or_path::Union{AbstractString,NamedTuple};
                       output_dir::Union{Nothing,AbstractString}=nothing,
                       maxsteps::Union{Nothing,Integer}=nothing,
                       tstop::Union{Nothing,Real}=nothing,
                       verbose::Union{Nothing,Bool}=nothing,
                       overrides...)
    card = card_or_path isa AbstractString ? load_toml_card(card_or_path) : card_or_path
    msh = make_card_mesh(card)
    qt, sq = msh.qt, msh.sq
    pr = card.params
    g = card.geom
    ic = hasproperty(card, :initial_condition) ? card.initial_condition : NamedTuple()

    # Initial temperature perturbation theta0
    theta0 = if hasproperty(ic, :theta_expr)
        _eval_ic_nodal(sq, ic.theta_expr)
    elseif hasproperty(ic, :T_expr)
        T0 = _eval_ic_nodal(sq, ic.T_expr)
        Float64[T0[i] - semquad_base_T(pr, g, sq.coords[i][1], sq.coords[i][2]) for i in 1:sq.N]
    else
        zeros(Float64, sq.N)
    end

    # Assemble driver kwargs
    kw = Dict{Symbol,Any}()
    for (k, v) in pairs(card.driver)
        kw[k] = v
    end
    kw[:p] = card.mesh.p
    haskey(kw, :pressure) || (kw[:pressure] = card.mesh.pressure)
    kw[:geom] = g
    isempty(card.phases) || (kw[:phases] = card.phases)
    if hasproperty(card, :material_model) && card.material_model !== nothing
        kw[:material_model] = card.material_model
    end
    if hasproperty(card, :core_cooling) && card.core_cooling !== nothing
        kw[:core_cooling] = card.core_cooling
    end
    if hasproperty(card, :melting) && card.melting !== nothing
        kw[:melting_model] = card.melting.model
        kw[:melting_X_H2O] = card.melting.X_H2O
        if hasproperty(card, :scales) && card.scales !== nothing
            kw[:melting_scales] = card.scales
        end
    end
    if hasproperty(card, :two_phase) && card.two_phase !== nothing
        kw[:two_phase] = card.two_phase
    end
    if hasproperty(ic, :porosity_expr)
        kw[:porosity0] = _eval_ic_nodal(sq, ic.porosity_expr)
    end
    if hasproperty(ic, :volatile_expr)
        kw[:volatile0] = _eval_ic_nodal(sq, ic.volatile_expr)
    end
    if hasproperty(ic, :grain_d0_expr)
        kw[:grain_d0_field] = _eval_ic_nodal(sq, ic.grain_d0_expr)
    end

    # Optional tracers / DG fields / comp_ev from [initial_condition]
    if hasproperty(ic, :tracer_exprs) && !isempty(ic.tracer_exprs)
        exv = ic.tracer_exprs
        tr_cfg = card.tracers
        nf_t = length(exv)
        f_tr = nf_t == 1 ? exv[1] : ((x, y) -> ntuple(k -> exv[k](x, y), nf_t))
        kw[:tracers] = init_tracers(sq, f_tr;
            per_leaf=hasproperty(tr_cfg, :per_leaf) ? tr_cfg.per_leaf : 16,
            nfields=nf_t,
            names=hasproperty(tr_cfg, :names) ? tr_cfg.names : nothing,
            placement=hasproperty(tr_cfg, :placement) ? tr_cfg.placement : :jittered,
            seed=hasproperty(tr_cfg, :seed) ? tr_cfg.seed : 42,
            track_chi=hasproperty(tr_cfg, :track_chi) ? tr_cfg.track_chi : false,
            track_stress=hasproperty(tr_cfg, :track_stress) ? tr_cfg.track_stress : false,
            chi0=hasproperty(tr_cfg, :chi0) ? tr_cfg.chi0 : 0.0)
    end
    if hasproperty(ic, :dg_exprs) && !isempty(ic.dg_exprs)
        exv = ic.dg_exprs
        dg_cfg = card.dg_fields
        dnames = hasproperty(dg_cfg, :names) ? dg_cfg.names : ["C$k" for k in eachindex(exv)]
        dbounds = hasproperty(dg_cfg, :bounds) ? dg_cfg.bounds : (0.0, 1.0)
        length(dnames) == length(exv) || throw(ArgumentError(
            "run_toml_card: dg_fields.names length ($(length(dnames))) must match initial_condition.dg_exprs ($(length(exv)))"))
        kw[:dg_fields] = DGField[init_dg_field(sq, exv[k]; name=dnames[k], bounds=dbounds)
                                 for k in eachindex(exv)]
    end
    if hasproperty(ic, :comp_ev_exprs) && !isempty(ic.comp_ev_exprs)
        kw[:comp_ev_fields] = Vector{Float64}[_eval_ic_nodal(sq, ex) for ex in ic.comp_ev_exprs]
    end

    # Postprocess pipeline
    pp_cfg = hasproperty(card, :postprocess) ? card.postprocess : nothing
    if output_dir !== nothing
        pp_cfg = pp_cfg === nothing ?
                 PostprocessConfig(; output_dir=output_dir) :
                 PostprocessConfig(; output_dir=output_dir,
                                   vtu_every=pp_cfg.vtu_every,
                                   vtu_mode=pp_cfg.vtu_mode,
                                   vtu_encoding=pp_cfg.vtu_encoding,
                                   xdmf_every=pp_cfg.xdmf_every,
                                   pvd=pp_cfg.pvd,
                                   csv_history=pp_cfg.csv_history,
                                   depth_profile_every=pp_cfg.depth_profile_every,
                                   depth_profile_nz=pp_cfg.depth_profile_nz,
                                   geodynamics_every=pp_cfg.geodynamics_every,
                                   write_final=pp_cfg.write_final)
    end
    pp = pp_cfg === nothing ? nothing : make_postprocess_callback(pp_cfg, pr)
    if pp !== nothing
        kw[:callback] = pp.callback
    end

    # Explicit overrides (compose user `:callback` with declarative postprocess
    # callback rather than silently overwriting it, `V5-P2-09`).
    maxsteps !== nothing && (kw[:maxsteps] = Int(maxsteps))
    tstop !== nothing && (kw[:tstop] = Float64(tstop))
    verbose !== nothing && (kw[:verbose] = verbose)
    for (k, v) in pairs(overrides)
        if k === :callback && pp !== nothing && v !== nothing
            pp_cb = pp.callback
            user_cb = v
            kw[:callback] = st -> (pp_cb(st); user_cb(st))
        elseif !(k === :callback && pp !== nothing && v === nothing)
            kw[k] = v
        end
    end

    res = run_semquad_simulation(qt, pr, theta0; kw...)
    arts = pp === nothing ? nothing : pp.finalize(res)
    return (result=res, card=card, artifacts=arts)
end
