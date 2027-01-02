# Convert Julia values into TOML-serializable primitives.
function _toml_encode_val(v)
    v isa Symbol && return String(v)
    v isa NamedTuple && return Dict{String,Any}(String(k) => _toml_encode_val(val) for (k, val) in pairs(v))
    v isa Tuple && return [_toml_encode_val(x) for x in v]
    v isa AbstractVector && return [_toml_encode_val(x) for x in v]
    return v
end

"""
    save_toml_card(path, pr::Params; geom=CartesianBox(1.0),
                   phases=PhaseTransition[], mesh=nothing, driver=NamedTuple(),
                   tracers=NamedTuple(), scales=nothing, material_model=nothing,
                   dg_fields=NamedTuple(), meta=NamedTuple(),
                   ignore_closures=false) -> String
    save_toml_card(path, card::NamedTuple; ignore_closures=false) -> String

Serialize a QuaST parameter card to a deterministic TOML v1.0 file that
round-trips cleanly through [`load_toml_card`](@ref).

Because arbitrary Julia function closures (`eta_custom`, `eta_multiplier`,
`rho_multiplier`, `k_fun`, `H_fun`, `G_fun`, `wall_u`, `wall_un`, `wall_t`,
`wall_tn`, or `refstate.rho_fun`) cannot be represented faithfully in static
TOML, `save_toml_card` throws an `ArgumentError` if any of them is active unless
`ignore_closures = true` is passed explicitly.

Returns `String(path)`.
"""
function save_toml_card(path::AbstractString, pr::Params;
                        geom::AbstractGeometry=CartesianBox(1.0),
                        phases::AbstractVector{PhaseTransition}=PhaseTransition[],
                        mesh=nothing, driver=NamedTuple(),
                        tracers=NamedTuple(),
                        scales::Union{Nothing,MantleScales}=nothing,
                        material_model::Union{Nothing,MaterialModel}=nothing,
                        dg_fields=NamedTuple(),
                        initial_condition=NamedTuple(),
                        core_cooling::Union{Nothing,CoreCoolingModel}=nothing,
                        melting=nothing,
                        two_phase::Union{Nothing,TwoPhaseModel}=nothing,
                        postprocess::Union{Nothing,PostprocessConfig}=nothing,
                        meta=NamedTuple(),
                        ignore_closures::Bool=false)
    if !ignore_closures
        bad = String[]
        pr.eta_custom !== nothing && push!(bad, "eta_custom")
        _is_opaque_closure(pr.eta_multiplier) && push!(bad, "eta_multiplier")
        _is_opaque_closure(pr.rho_multiplier) && push!(bad, "rho_multiplier")
        _is_opaque_closure(pr.k_fun) && push!(bad, "k_fun")
        _is_opaque_closure(pr.H_fun) && push!(bad, "H_fun")
        _is_opaque_closure(pr.G_fun) && push!(bad, "G_fun")
        any(_is_opaque_closure, pr.wall_u) && push!(bad, "wall_u")
        any(_is_opaque_closure, pr.wall_un) && push!(bad, "wall_un")
        any(_is_opaque_closure, pr.wall_t) && push!(bad, "wall_t")
        any(_is_opaque_closure, pr.wall_tn) && push!(bad, "wall_tn")
        pr.refstate !== nothing && pr.refstate.rho_fun !== nothing &&
            push!(bad, "refstate.rho_fun")
        if pr.refstate !== nothing && pr.refstate.prof !== nothing &&
           pr.refstate.prof.eos !== :table
            pf = pr.refstate.prof
            a0 = pr.refstate.alpha
            c0 = pr.refstate.cp
            if any(y -> abs(Float64(pf.alpha_fun(y)) - a0) > 1.0e-14 * max(abs(a0), 1.0),
                   (0.0, 0.25, 0.5, 0.75, 1.0))
                push!(bad, "refstate.alpha_fun")
            end
            if any(y -> abs(Float64(pf.cp_fun(y)) - c0) > 1.0e-14 * max(abs(c0), 1.0),
                   (0.0, 0.25, 0.5, 0.75, 1.0))
                push!(bad, "refstate.cp_fun")
            end
        end
        isempty(bad) || throw(ArgumentError(
            "save_toml_card cannot serialize Julia closure field(s): " *
            "$(join(bad, ", ")). Pass ignore_closures=true to omit them explicitly."))
    end

    root = Dict{String,Any}()

    # [meta]
    meta_d = Dict{String,Any}("schema_version" => TOML_CARD_SCHEMA_VERSION)
    if meta isa NamedTuple || meta isa AbstractDict
        for (k, v) in pairs(meta)
            ks = String(k)
            ks in _TOML_META_KEYS || throw(ArgumentError("unknown meta key \"$ks\""))
            ks == "schema_version" && continue
            isempty(String(v)) || (meta_d[ks] = String(v))
        end
    end
    root["meta"] = meta_d

    # [geometry]
    gd = Dict{String,Any}("type" => String(geometry_name(geom)))
    if geom isa CartesianBox
        gd["Lx"] = geom.Lx
        geom.seam === :periodic_x && (gd["seam"] = "periodic_x")
    elseif geom isa AffineBox
        gd["A"] = Float64[geom.A...]
        gd["b"] = Float64[geom.b...]
        gd["Lx"] = geom.Lx
    elseif geom isa CurvedBox
        gd["a"] = geom.a
        gd["Lx"] = geom.Lx
    elseif geom isa PolarAnnulus
        gd["R0"] = geom.R0
        gd["R1"] = geom.R1
        gd["Phi"] = getfield(geom, 3)   # angular span (PolarAnnulus field 3)
        gd["seam"] = String(geom.seam)
    elseif geom isa AxisymmetricShell
        gd["R0"] = geom.R0
        gd["R1"] = geom.R1
        gd["phi_min"] = geom.phi_min
        gd["phi_max"] = geom.phi_max
    elseif geom isa FreeSurfaceBox
        gd["Lx"] = geom.Lx
        geom.seam === :periodic_x && (gd["seam"] = "periodic_x")
        gd["xs"] = copy(geom.xs)
        gd["top_h"] = copy(geom.top_h)
        gd["bot_h"] = copy(geom.bot_h)
        gd["spline_bc"] = String(geom.spline_bc)
        if geom.harmonic !== nothing
            gd["ale_smoothing"] = String(geom.harmonic.mode)
            gd["ale_stiff_wall"] = geom.harmonic.stiff_wall
            gd["ny_h"] = length(geom.harmonic.t_knots)
        end
    elseif geom isa FreeSurfaceAnnulus
        gd["R0"] = geom.R0
        gd["R1"] = geom.R1
        gd["Phi"] = geom.Φ
        gd["seam"] = String(geom.seam)
        gd["phis"] = copy(geom.phis)
        gd["top_h"] = copy(geom.top_h)
        gd["bot_h"] = copy(geom.bot_h)
        gd["spline_bc"] = String(geom.spline_bc)
        if geom.harmonic !== nothing
            gd["ale_smoothing"] = String(geom.harmonic.mode)
            gd["ale_stiff_wall"] = geom.harmonic.stiff_wall
            gd["nr_h"] = length(geom.harmonic.s_knots)
        end
    else
        throw(ArgumentError("save_toml_card: unsupported geometry type $(typeof(geom))"))
    end
    root["geometry"] = gd

    # [scales] (also recover MantleScales from `eos = :table` refstate when
    # `scales` was not passed explicitly; `V6-P1-20c`).
    ref_scale = (pr.refstate !== nothing && pr.refstate.prof !== nothing &&
                 pr.refstate.prof.table_meta !== nothing &&
                 hasproperty(pr.refstate.prof.table_meta, :scale)) ?
                pr.refstate.prof.table_meta.scale : nothing
    eff_scales = scales !== nothing ? scales :
                 (material_model !== nothing && material_model.scale !== nothing ?
                  material_model.scale : ref_scale)
    if eff_scales !== nothing
        sd = Dict{String,Any}(
            "D" => eff_scales.D, "rho0" => eff_scales.rho0,
            "g" => eff_scales.g, "alpha" => eff_scales.alpha,
            "cp" => eff_scales.cp, "k" => eff_scales.k,
            "dT" => eff_scales.dT, "T_surf" => eff_scales.T_surf,
            "eta0" => eff_scales.eta0, "G_grav" => eff_scales.G_grav,
            "R_gas" => eff_scales.R_gas,
        )
        root["scales"] = sd
    end

    # [mesh]
    if mesh !== nothing
        md = Dict{String,Any}()
        for (k, v) in pairs(mesh)
            ks = String(k)
            ks in _TOML_MESH_KEYS || throw(ArgumentError("unknown mesh key \"$ks\""))
            md[ks] = _toml_encode_val(v)
        end
        root["mesh"] = md
    end

    # [physics] & [rheology]
    phys_d = Dict{String,Any}()
    for k in sort(collect(_TOML_PHYSICS_KEYS))
        phys_d[k] = _toml_encode_val(getfield(pr, Symbol(k)))
    end
    _toml_encode_physics_exprs!(phys_d, pr)
    root["physics"] = phys_d

    rheo_d = Dict{String,Any}()
    for k in sort(collect(_TOML_RHEOLOGY_KEYS))
        rheo_d[k] = _toml_encode_val(getfield(pr, Symbol(k)))
    end
    root["rheology"] = rheo_d

    # [tosi]
    if pr.tosi !== nothing
        td = Dict{String,Any}()
        for k in sort(collect(_TOML_TOSI_KEYS))
            td[k] = _toml_encode_val(getfield(pr.tosi, Symbol(k)))
        end
        root["tosi"] = td
    end

    # [refstate]
    if pr.refstate !== nothing
        rs = pr.refstate
        if rs.prof !== nothing && rs.prof.eos === :table
            tm = rs.prof.table_meta
            (tm !== nothing && !isempty(tm.table_path)) || ignore_closures ||
                throw(ArgumentError("save_toml_card cannot serialize an in-memory eos=:table SemRefState without a backing table_path; pass ignore_closures=true to omit it."))
            if tm !== nothing && !isempty(tm.table_path)
                rd = Dict{String,Any}(
                    "eos" => "table",
                    "nz" => length(rs.prof.z),
                    "table_path" => tm.table_path,
                    "table_format" => String(tm.table_format),
                    "Tsurf_K" => tm.Tsurf_K,
                    "Psurf_Pa" => tm.Psurf_Pa,
                    "table_interp" => String(tm.table_interp),
                )
                root["refstate"] = rd
            end
        else
            rd = Dict{String,Any}(
                "Tsurf" => rs.Tsurf, "alpha" => rs.alpha, "cp" => rs.cp,
                "g" => rs.g, "rho0" => rs.rho0,
            )
            if rs.prof === nothing
                rd["eos"] = "analytic"
            else
                rd["eos"] = String(rs.prof.eos)
                rd["nz"] = length(rs.prof.z)
                if rs.prof.eos === :murnaghan
                    rd["K0"] = rs.prof.K0
                    rd["K0prime"] = rs.prof.K0prime
                end
            end
            root["refstate"] = rd
        end
    end

    # [material_model] & [[materials]]
    if material_model !== nothing
        mmd = Dict{String,Any}(
            "eta_averaging" => String(material_model.eta_averaging),
            "k_averaging" => String(material_model.k_averaging),
            "G_averaging" => String(material_model.G_averaging),
            "H_averaging" => String(material_model.H_averaging),
            "B_averaging" => String(material_model.B_averaging),
            "table_interp" => String(material_model.table_interp),
            "table_Psurf_Pa" => material_model.table_Psurf_Pa,
            "table_latent" => material_model.table_latent,
        )
        material_model.table_Tsurf_K !== nothing &&
            (mmd["table_Tsurf_K"] = material_model.table_Tsurf_K)
        root["material_model"] = mmd

        ma = Dict{String,Any}[]
        for spec in material_model.materials
            vp = spec.visc_pr
            sd = Dict{String,Any}(
                "name" => spec.name,
                "eta_law" => String(vp.eta_law),
                "eta_const" => vp.eta_const,
                "deta_T" => vp.deta_T,
                "eta_b" => vp.eta_b, "eta_c" => vp.eta_c,
                "eta_E" => vp.eta_E, "eta_T0" => vp.eta_T0,
                "comp_Ad" => vp.comp_Ad, "comp_Ed" => vp.comp_Ed, "comp_Vd" => vp.comp_Vd,
                "comp_As" => vp.comp_As, "comp_Es" => vp.comp_Es, "comp_Vs" => vp.comp_Vs,
                "comp_n" => vp.comp_n, "comp_Tcut" => vp.comp_Tcut,
                "comp_eps_min" => vp.comp_eps_min, "comp_rule" => String(vp.comp_rule),
                "peierls_A" => vp.peierls_A, "peierls_E" => vp.peierls_E,
                "peierls_V" => vp.peierls_V, "peierls_sigma" => vp.peierls_sigma,
                "peierls_p" => vp.peierls_p, "peierls_q" => vp.peierls_q,
                "peierls_n" => vp.peierls_n, "grain_m" => vp.grain_m,
                "eta_min" => spec.eta_min, "eta_max" => spec.eta_max,
                "eta_soft" => spec.eta_soft,
                "yield_c" => spec.yield_c, "yield_phi" => spec.yield_phi,
                "yield_taumax" => spec.yield_taumax, "yield_eps_min" => spec.yield_eps_min,
                "yield_damper" => spec.yield_damper,
                "yield_c_grad" => spec.yield_c_grad, "yield_mu_grad" => spec.yield_mu_grad,
                "yield_tensile" => spec.yield_tensile,
                "weak_f" => spec.weak_f, "weak_eps_ref" => spec.weak_eps_ref,
                "weak_heal_time" => spec.weak_heal_time, "weak_mode" => String(spec.weak_mode),
                "shear_modulus" => spec.shear_modulus,
                "k" => spec.k, "H" => spec.H, "B" => spec.B,
            )
            if spec.table !== nothing
                !isempty(spec.table.source_path) || ignore_closures ||
                    throw(ArgumentError("save_toml_card cannot serialize an in-memory MaterialSpec.table without source_path; pass ignore_closures=true to omit it."))
                if !isempty(spec.table.source_path)
                    sd["table_path"] = spec.table.source_path
                    sd["table_format"] = String(spec.table.format)
                end
            end
            push!(ma, sd)
        end
        root["materials"] = ma
    end

    # [[phases]]
    if !isempty(phases)
        pa = Dict{String,Any}[]
        for pt in phases
            pd = Dict{String,Any}(
                "z0" => pt.z0, "width" => pt.width, "slope" => pt.slope,
                "Tref" => pt.Tref, "drho" => pt.drho, "B" => pt.B,
            )
            pt.latent !== nothing && (pd["latent"] = pt.latent)
            push!(pa, pd)
        end
        root["phases"] = pa
    end

    # [driver], [amr], [free_surface], [tracers], [dg_fields], [comp_ev]
    drv_d = Dict{String,Any}()
    amr_d = Dict{String,Any}()
    fs_d = Dict{String,Any}()
    tr_d = Dict{String,Any}()
    dg_d = Dict{String,Any}()
    cev_d = Dict{String,Any}()
    for (k, v) in pairs(driver)
        v === nothing && continue
        ks = String(k)
        if ks in _TOML_DRIVER_KEYS
            drv_d[ks] = _toml_encode_val(v)
        elseif ks in _TOML_AMR_KEYS
            amr_d[ks] = _toml_encode_val(v)
        elseif ks in _TOML_FREE_SURFACE_KEYS
            fs_d[ks] = _toml_encode_val(v)
        elseif ks in _TOML_TRACER_KEYS
            tr_d[ks] = _toml_encode_val(v)
        elseif ks in _TOML_DG_KEYS
            dg_d[ks] = _toml_encode_val(v)
        elseif ks in _TOML_COMP_EV_KEYS
            cev_d[ks] = _toml_encode_val(v)
        else
            throw(ArgumentError("unknown driver/amr/free_surface/tracer/dg/comp_ev key \"$ks\" in save_toml_card"))
        end
    end
    for (k, v) in pairs(tracers)
        v === nothing && continue
        ks = String(k)
        ks in _TOML_TRACER_KEYS || throw(ArgumentError("unknown tracer key \"$ks\""))
        tr_d[ks] = _toml_encode_val(v)
    end
    for (k, v) in pairs(dg_fields)
        v === nothing && continue
        ks = String(k)
        ks in _TOML_DG_KEYS || throw(ArgumentError("unknown dg_fields key \"$ks\""))
        dg_d[ks] = _toml_encode_val(v)
    end
    isempty(drv_d) || (root["driver"] = drv_d)
    isempty(amr_d) || (root["amr"] = amr_d)
    isempty(fs_d) || (root["free_surface"] = fs_d)
    isempty(tr_d) || (root["tracers"] = tr_d)
    isempty(dg_d) || (root["dg_fields"] = dg_d)
    isempty(cev_d) || (root["comp_ev"] = cev_d)

    _toml_encode_x4_sections!(root;
                              initial_condition=initial_condition,
                              core_cooling=core_cooling,
                              melting=melting,
                              two_phase=two_phase,
                              postprocess=postprocess,
                              ignore_closures=ignore_closures)

    dir = dirname(abspath(path))
    isdir(dir) || mkpath(dir)
    open(path, "w") do io
        TOML.print(io, root; sorted=true)
    end
    return String(path)
end

function save_toml_card(path::AbstractString, card::NamedTuple;
                        ignore_closures::Bool=false)
    return save_toml_card(path, card.params;
                          geom=card.geom,
                          phases=card.phases,
                          mesh=card.mesh,
                          driver=card.driver,
                          tracers=card.tracers,
                          scales=hasproperty(card, :scales) ? card.scales : nothing,
                          material_model=hasproperty(card, :material_model) ? card.material_model : nothing,
                          dg_fields=hasproperty(card, :dg_fields) ? card.dg_fields : NamedTuple(),
                          initial_condition=hasproperty(card, :initial_condition) ? card.initial_condition : NamedTuple(),
                          core_cooling=hasproperty(card, :core_cooling) ? card.core_cooling : nothing,
                          melting=hasproperty(card, :melting) ? card.melting : nothing,
                          two_phase=hasproperty(card, :two_phase) ? card.two_phase : nothing,
                          postprocess=hasproperty(card, :postprocess) ? card.postprocess : nothing,
                          meta=card.meta,
                          ignore_closures=ignore_closures)
end
