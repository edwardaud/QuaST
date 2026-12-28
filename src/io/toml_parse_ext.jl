# Stage X4: TOML v2 section parsers & lossless expression encoders for
# [initial_condition], [core_cooling], [melting], [two_phase], [postprocess],
# and [physics] mathematical expression fields (kept separate from toml_parse.jl
# so every I/O module remains compact and focused).

function _toml_parse_expr_scalar(v, key::String; vars::Symbol=:auto)
    v isa AbstractString || throw(ArgumentError(
        "TOML key \"$key\" must be an expression string (got $(typeof(v)))"))
    s = strip(String(v))
    (isempty(s) || s == "none") && return nothing
    return parse_math_expr(s; vars=vars)
end

function _toml_parse_wall_expr_tuple(v, key::String)
    (v isa AbstractVector && length(v) == 4) || throw(ArgumentError(
        "TOML key \"$key\" must be a 4-element array of expression strings (\"\" or \"none\" for inactive walls)"))
    return ntuple(4) do i
        el = v[i]
        el isa AbstractString || throw(ArgumentError(
            "TOML key \"$key[$i]\" must be a string (got $(typeof(el)))"))
        s = strip(String(el))
        (isempty(s) || s == "none") ? nothing : parse_math_expr(s; vars=:auto)
    end
end

function _toml_parse_expr_vec(v, key::String)
    v isa AbstractVector || throw(ArgumentError(
        "TOML key \"$key\" must be an array of expression strings (got $(typeof(v)))"))
    out = MathExpr2[]
    for (i, el) in enumerate(v)
        el isa AbstractString || throw(ArgumentError(
            "TOML key \"$key[$i]\" must be an expression string (got $(typeof(el)))"))
        push!(out, parse_math_expr(el; vars=:xy)::MathExpr2)
    end
    return out
end

function _toml_parse_initial_condition(tbl)
    tbl === nothing && return NamedTuple()
    _toml_check_keys(tbl, _TOML_INITIAL_CONDITION_KEYS, "initial_condition")
    if haskey(tbl, "theta_expr") && haskey(tbl, "T_expr")
        throw(ArgumentError(
            "TOML [initial_condition] cannot specify both \"theta_expr\" and \"T_expr\""))
    end
    pairs_ic = Pair{Symbol,Any}[]
    for k in sort(collect(keys(tbl)))
        ks = String(k)
        v = tbl[k]
        if ks in ("theta_expr", "T_expr", "porosity_expr", "volatile_expr", "grain_d0_expr")
            ex = _toml_parse_expr_scalar(v, "initial_condition.$ks"; vars=:xy)
            ex === nothing && throw(ArgumentError(
                "TOML initial_condition.$ks must be a non-empty expression string"))
            push!(pairs_ic, Symbol(ks) => ex::MathExpr2)
        elseif ks in ("tracer_exprs", "dg_exprs", "comp_ev_exprs")
            push!(pairs_ic, Symbol(ks) => _toml_parse_expr_vec(v, "initial_condition.$ks"))
        end
    end
    return NamedTuple(pairs_ic)
end

function _toml_parse_core_cooling(tbl)
    tbl === nothing && return nothing
    _toml_check_keys(tbl, _TOML_CORE_COOLING_KEYS, "core_cooling")
    kw = Dict{Symbol,Any}()
    for (k, v) in tbl
        ks = String(k)
        kw[Symbol(ks)] = _toml_as_float(v, "core_cooling.$ks")
    end
    return CoreCoolingModel(; kw...)
end

function _toml_parse_melting(tbl)
    tbl === nothing && return nothing
    _toml_check_keys(tbl, _TOML_MELTING_KEYS, "melting")
    kw = Dict{Symbol,Any}()
    x_h2o = 0.0
    for (k, v) in tbl
        ks = String(k)
        if ks == "X_H2O"
            x_h2o = _toml_as_float(v, "melting.X_H2O")
            (isfinite(x_h2o) && x_h2o >= 0.0) || throw(ArgumentError(
                "TOML melting.X_H2O must be finite and >= 0 (got $x_h2o)"))
        else
            kw[Symbol(ks)] = _toml_as_float(v, "melting.$ks")
        end
    end
    return (model=KatzMeltingModel(; kw...), X_H2O=x_h2o)
end

function _toml_parse_two_phase(tbl)
    tbl === nothing && return nothing
    _toml_check_keys(tbl, _TOML_TWO_PHASE_KEYS, "two_phase")
    kw = Dict{Symbol,Any}()
    for (k, v) in tbl
        ks = String(k)
        if ks in ("mode", "porosity_scheme", "porosity_advection")
            kw[Symbol(ks)] = _toml_as_symbol(v, "two_phase.$ks")
        elseif ks == "melt_heat_advection"
            kw[:melt_heat_advection] = _toml_as_bool(v, "two_phase.melt_heat_advection")
        elseif ks == "substeps"
            kw[:substeps] = _toml_as_int(v, "two_phase.substeps")
        elseif ks == "porosity_clamp"
            if v isa AbstractString && strip(String(v)) == "none"
                kw[:porosity_clamp] = nothing
            else
                (v isa AbstractVector && length(v) == 2) || throw(ArgumentError(
                    "TOML two_phase.porosity_clamp must be a 2-element numeric array [lo, hi] or \"none\""))
                kw[:porosity_clamp] = (_toml_as_float(v[1], "two_phase.porosity_clamp[1]"),
                                       _toml_as_float(v[2], "two_phase.porosity_clamp[2]"))
            end
        elseif ks == "pc_dirichlet_walls"
            v isa AbstractVector || throw(ArgumentError(
                "TOML two_phase.pc_dirichlet_walls must be an array of wall name strings"))
            kw[:pc_dirichlet_walls] = Symbol[_toml_as_symbol(el, "two_phase.pc_dirichlet_walls") for el in v]
        elseif ks == "pf_dirichlet_walls"
            v isa AbstractVector || throw(ArgumentError(
                "TOML two_phase.pf_dirichlet_walls must be an array of wall name strings"))
            kw[:pf_dirichlet_walls] = Symbol[_toml_as_symbol(el, "two_phase.pf_dirichlet_walls") for el in v]
        elseif ks == "gamma_fun"
            kw[:gamma_fun] = _toml_parse_expr_scalar(v, "two_phase.gamma_fun"; vars=:auto)
        else
            kw[Symbol(ks)] = _toml_as_float(v, "two_phase.$ks")
        end
    end
    return TwoPhaseModel(; kw...)
end

function _toml_parse_postprocess(tbl)
    tbl === nothing && return nothing
    _toml_check_keys(tbl, _TOML_POSTPROCESS_KEYS, "postprocess")
    kw = Dict{Symbol,Any}()
    for (k, v) in tbl
        ks = String(k)
        if ks == "output_dir"
            v isa AbstractString || throw(ArgumentError(
                "TOML postprocess.output_dir must be a string"))
            kw[:output_dir] = String(v)
        elseif ks in ("vtu_mode", "vtu_encoding")
            kw[Symbol(ks)] = _toml_as_symbol(v, "postprocess.$ks")
        elseif ks in ("pvd", "csv_history", "write_final")
            kw[Symbol(ks)] = _toml_as_bool(v, "postprocess.$ks")
        else
            kw[Symbol(ks)] = _toml_as_int(v, "postprocess.$ks")
        end
    end
    return PostprocessConfig(; kw...)
end

# Serialization helpers used by `save_toml_card` for Stage X4 sections & exprs.
@inline _is_opaque_closure(f) = f !== nothing && !(f isa AbstractMathExpr)

function _toml_encode_physics_exprs!(phys_d::Dict{String,Any}, pr::Params)
    for ks in ("eta_multiplier", "rho_multiplier", "k_fun", "H_fun", "G_fun")
        f = getfield(pr, Symbol(ks))
        if f isa AbstractMathExpr
            phys_d[ks] = f.source
        end
    end
    for ks in ("wall_u", "wall_un", "wall_t", "wall_tn")
        wt = getfield(pr, Symbol(ks))
        if any(x -> x isa AbstractMathExpr, wt)
            phys_d[ks] = String[x isa AbstractMathExpr ? x.source : "" for x in wt]
        end
    end
    return phys_d
end

function _toml_encode_x4_sections!(root::Dict{String,Any};
                                   initial_condition=NamedTuple(),
                                   core_cooling::Union{Nothing,CoreCoolingModel}=nothing,
                                   melting=nothing,
                                   two_phase::Union{Nothing,TwoPhaseModel}=nothing,
                                   postprocess::Union{Nothing,PostprocessConfig}=nothing,
                                   ignore_closures::Bool=false)
    if initial_condition isa NamedTuple || initial_condition isa AbstractDict
        icd = Dict{String,Any}()
        for (k, v) in pairs(initial_condition)
            v === nothing && continue
            ks = String(k)
            ks in _TOML_INITIAL_CONDITION_KEYS || throw(ArgumentError(
                "unknown initial_condition key \"$ks\" in save_toml_card"))
            if v isa AbstractMathExpr
                icd[ks] = v.source
            elseif v isa AbstractString
                icd[ks] = String(v)
            elseif v isa AbstractVector
                icd[ks] = String[el isa AbstractMathExpr ? el.source : String(el) for el in v]
            else
                throw(ArgumentError(
                    "unsupported value type $(typeof(v)) for initial_condition.$ks"))
            end
        end
        isempty(icd) || (root["initial_condition"] = icd)
    end
    if core_cooling !== nothing
        cc = core_cooling
        root["core_cooling"] = Dict{String,Any}(
            "C_core" => cc.C_core, "T_cmb0" => cc.T_cmb0,
            "T_cmb_min" => cc.T_cmb_min, "Q_rad0" => cc.Q_rad0,
            "half_life" => cc.half_life, "T_ic_start" => cc.T_ic_start,
            "C_ic_scale" => cc.C_ic_scale, "ic_power" => cc.ic_power,
            "geom_factor" => cc.geom_factor,
        )
    end
    if melting !== nothing
        mm = melting isa KatzMeltingModel ? melting : melting.model
        xh = melting isa KatzMeltingModel ? 0.0 : Float64(melting.X_H2O)
        md = Dict{String,Any}(
            "A1" => mm.A1, "A2" => mm.A2, "A3" => mm.A3,
            "B1" => mm.B1, "B2" => mm.B2, "B3" => mm.B3,
            "C1" => mm.C1, "C2" => mm.C2, "C3" => mm.C3,
            "r1" => mm.r1, "r2" => mm.r2, "M_cpx" => mm.M_cpx,
            "beta1" => mm.beta1, "beta2" => mm.beta2,
            "K_H2O" => mm.K_H2O, "gamma_H2O" => mm.gamma_H2O,
            "D_H2O" => mm.D_H2O, "chi1" => mm.chi1, "chi2" => mm.chi2,
            "lam_H2O" => mm.lam_H2O, "L_melt" => mm.L_melt,
            "alpha_melt" => mm.alpha_melt, "phi_cap" => mm.phi_cap,
            "drho_melt" => mm.drho_melt, "drho_dep" => mm.drho_dep,
            "phi_max" => mm.phi_max, "smooth_eps" => mm.smooth_eps,
            "X_H2O" => xh,
        )
        root["melting"] = md
    end
    if two_phase !== nothing
        tp = two_phase
        if !ignore_closures
            bad_tp = String[]
            tp.xi_fun !== nothing && push!(bad_tp, "two_phase.xi_fun")
            _is_opaque_closure(tp.gamma_fun) && push!(bad_tp, "two_phase.gamma_fun")
            isempty(bad_tp) || throw(ArgumentError(
                "save_toml_card cannot serialize opaque closure(s): " *
                "$(join(bad_tp, ", ")). Pass ignore_closures=true to omit them explicitly."))
        end
        tpd = Dict{String,Any}(
            "mode" => String(tp.mode),
            "k0" => tp.k0, "n_perm" => tp.n_perm,
            "eta_f" => tp.eta_f, "eta_s" => tp.eta_s,
            "phi_min" => tp.phi_min, "phi_max" => tp.phi_max,
            "drho_melt" => tp.drho_melt, "alpha_melt" => tp.alpha_melt,
            "porosity_scheme" => String(tp.porosity_scheme),
            "porosity_ev" => tp.porosity_ev,
            "porosity_ev_cmax" => tp.porosity_ev_cmax,
            "porosity_kappa" => tp.porosity_kappa,
            "porosity_clamp" => (tp.porosity_clamp === nothing ? "none" :
                                 Float64[tp.porosity_clamp[1], tp.porosity_clamp[2]]),
            "porosity_advection" => String(tp.porosity_advection),
            "melt_heat_advection" => tp.melt_heat_advection,
            "volatile_D" => tp.volatile_D,
            "volatile_ev" => tp.volatile_ev,
            "volatile_kappa" => tp.volatile_kappa,
            "pc_dirichlet_walls" => String[String(w) for w in tp.pc_dirichlet_walls],
            "substeps" => tp.substeps,
        )
        if !isempty(tp.pf_dirichlet_walls)
            tpd["pf_dirichlet_walls"] = String[String(w) for w in tp.pf_dirichlet_walls]
        end
        if tp.gamma_fun isa AbstractMathExpr
            tpd["gamma_fun"] = tp.gamma_fun.source
        end
        root["two_phase"] = tpd
    end
    if postprocess !== nothing
        pp = postprocess
        root["postprocess"] = Dict{String,Any}(
            "output_dir" => pp.output_dir,
            "vtu_every" => pp.vtu_every,
            "vtu_mode" => String(pp.vtu_mode),
            "vtu_encoding" => String(pp.vtu_encoding),
            "xdmf_every" => pp.xdmf_every,
            "pvd" => pp.pvd,
            "csv_history" => pp.csv_history,
            "depth_profile_every" => pp.depth_profile_every,
            "depth_profile_nz" => pp.depth_profile_nz,
            "geodynamics_every" => pp.geodynamics_every,
            "write_final" => pp.write_final,
        )
    end
    return root
end
