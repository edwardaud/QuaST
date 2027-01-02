"""
    save_semquad_state(path, qt, theta, theta_prev, ux, uz, pv; t, dt, dt_prev,
                       step, p, config=Dict(), meta=Dict(), ev=nothing,
                       weak=nothing, weak_prev=nothing, txx=nothing,
                       tyy=nothing, txy=nothing, cooldown=nothing,
                       velocity_stale=false)

Write a schema-versioned (`format_version = CHECKPOINT_FORMAT_VERSION`) HDF5
checkpoint of the quadtree SEM state.

`config` is the set of run settings that affect the trajectory (AMR cadence and
marking, advection, EV, Picard controls, ...).  It is stored as a compact
`key=value` string and compared against the live settings by
`run_semquad_simulation(restart_from=...)`, so a restart cannot silently
continue with a different configuration.  `meta` is free-form provenance and is
not validated, except that `"format_version"` is refused and reserved state
attributes (`CHECKPOINT_RESERVED_ATTRS`) are always written authoritatively from
the function arguments so `meta` cannot corrupt state metadata.  `ev` is the
elementwise entropy-viscosity field used by the last
energy assembly, aligned with `sort(collect(qt.leaves))`; when omitted, no EV
dataset is written (an EV-free run, or an old checkpoint).  `weak`/`weak_prev`
are the strain-weakening field at the two BDF2 levels of the next step; both
are optional so an old checkpoint still loads.
`txx`/`tyy`/`txy` are the three nodal Maxwell stress-history components; all
three are optional and written only when the
stress history is active, so an old checkpoint (and every `shear_modulus = 0`
run) has none and loads with `nothing`.

`cooldown` is the `AmrCooldown` hysteresis state of the balanced AMR cycle
(`src/amr/cycle.jl`). When supplied it is
written as two integer datasets (`cooldown_no_refine`/`cooldown_no_coarsen`, one
column per key: level, ix, iy, remaining cycles) and the integer attribute
`cooldown_cycle`; they are **state**, not configuration, so they are deliberately
absent from the `config` string and the restart guard.  When omitted (an old
writer, or a caller that does not track the cycle's hysteresis) no cooldown data
is written; `load_semquad_state` then returns an empty cooldown.  The datasets
are optional on read, so old checkpoints load and restart exactly as before.

`velocity_stale` is the optional restart marker for the final checkpoint of a
run: when the last step ran an AMR cycle, the driver re-solves the flow after the
loop so the *returned* velocity belongs to the final mesh, but the uninterrupted
trajectory's next step would start with the zero velocity the AMR pass left.
Storing the re-solved field plus this marker keeps the file useful for
diagnostics while `run_semquad_simulation` restores the trajectory state (zeros)
on restart.  Absent/false is the historical behaviour.
"""
function save_semquad_state(path::AbstractString, qt::Quadtree,
                            theta::AbstractVector{<:Real},
                            theta_prev::AbstractVector{<:Real},
                            ux::AbstractVector{<:Real},
                            uz::AbstractVector{<:Real},
                            pv::AbstractVector{<:Real};
                            t::Real, dt::Real, dt_prev::Real, step::Int, p::Int,
                            config::AbstractDict=Dict{String,Any}(),
                            meta::AbstractDict=Dict{String,Any}(),
                            ev::Union{Nothing,AbstractVector{<:Real}}=nothing,
                            weak::Union{Nothing,AbstractVector{<:Real}}=nothing,
                            weak_prev::Union{Nothing,AbstractVector{<:Real}}=nothing,
                            txx::Union{Nothing,AbstractVector{<:Real}}=nothing,
                            tyy::Union{Nothing,AbstractVector{<:Real}}=nothing,
                            txy::Union{Nothing,AbstractVector{<:Real}}=nothing,
                            txx_prev::Union{Nothing,AbstractVector{<:Real}}=nothing,
                            tyy_prev::Union{Nothing,AbstractVector{<:Real}}=nothing,
                            txy_prev::Union{Nothing,AbstractVector{<:Real}}=nothing,
                            tracers::Union{Nothing,TracerSwarm}=nothing,
                            free_surface::Union{Nothing,FreeSurfaceBox,FreeSurfaceAnnulus}=nothing,
                            free_surface_prev::Union{Nothing,FreeSurfaceBox,FreeSurfaceAnnulus}=nothing,
                            ux_prev_ale::Union{Nothing,AbstractVector{<:Real}}=nothing,
                            uz_prev_ale::Union{Nothing,AbstractVector{<:Real}}=nothing,
                            dg_fields::Union{Nothing,Vector{DGField}}=nothing,
                            comp_ev::Union{Nothing,Vector{Vector{Float64}}}=nothing,
                            comp_ev_prev::Union{Nothing,Vector{Vector{Float64}}}=nothing,
                            grain_size::Union{Nothing,AbstractVector{<:Real}}=nothing,
                            grain_size_prev::Union{Nothing,AbstractVector{<:Real}}=nothing,
                            T_cmb::Union{Nothing,Real}=nothing,
                            q_cmb_prev::Union{Nothing,Real}=nothing,
                            melt_extracted::Union{Nothing,Real}=nothing,
                            porosity::Union{Nothing,AbstractVector{<:Real}}=nothing,
                            porosity_prev::Union{Nothing,AbstractVector{<:Real}}=nothing,
                            volatile::Union{Nothing,AbstractVector{<:Real}}=nothing,
                            volatile_prev::Union{Nothing,AbstractVector{<:Real}}=nothing,
                            melt_depletion::Union{Nothing,AbstractVector{<:Real}}=nothing,
                            melt_depletion_prev::Union{Nothing,AbstractVector{<:Real}}=nothing,
                            cooldown::Union{Nothing,AmrCooldown}=nothing,
                            velocity_stale::Bool=false)
    leaves = sort(collect(qt.leaves))
    nl = length(leaves)
    nl > 0 || throw(ArgumentError("cannot checkpoint an empty tree"))
    ntheta = length(theta)
    ntheta > 0 || throw(ArgumentError("cannot checkpoint an empty theta field"))
    length(theta_prev) == ntheta ||
        throw(ArgumentError("theta_prev field has $(length(theta_prev)) entries, " *
                            "theta has $ntheta"))
    length(ux) == ntheta ||
        throw(ArgumentError("ux field has $(length(ux)) entries, theta has $ntheta"))
    length(uz) == ntheta ||
        throw(ArgumentError("uz field has $(length(uz)) entries, theta has $ntheta"))
    length(pv) > 0 || throw(ArgumentError("cannot checkpoint an empty pressure field"))
    p >= 1 || throw(ArgumentError("checkpoint polynomial order p must be >= 1, got $p"))
    if T_cmb !== nothing
        isfinite(Float64(T_cmb)) ||
            throw(ArgumentError("checkpoint T_cmb must be finite, got $T_cmb"))
    end
    if q_cmb_prev !== nothing
        isfinite(Float64(q_cmb_prev)) ||
            throw(ArgumentError("checkpoint q_cmb_prev must be finite, got $q_cmb_prev"))
    end
    if melt_extracted !== nothing
        isfinite(Float64(melt_extracted)) ||
            throw(ArgumentError("checkpoint melt_extracted must be finite, got $melt_extracted"))
    end
    for (k, _) in meta
        string(k) == "format_version" &&
            throw(ArgumentError("checkpoint meta cannot set reserved attribute \"format_version\""))
    end
    if ev !== nothing
        length(ev) == nl ||
            throw(ArgumentError("EV field has $(length(ev)) entries, tree has $nl leaves"))
    end
    if weak !== nothing
        length(weak) == ntheta ||
            throw(ArgumentError("weakening field has $(length(weak)) entries, " *
                                "the state has $ntheta"))
    end
    if weak_prev !== nothing
        length(weak_prev) == ntheta ||
            throw(ArgumentError("previous weakening field has " *
                                "$(length(weak_prev)) entries, the state has $ntheta"))
    end
    if grain_size !== nothing
        length(grain_size) == ntheta ||
            throw(ArgumentError("grain_size field has $(length(grain_size)) entries, " *
                                "the state has $ntheta"))
    end
    if grain_size_prev !== nothing
        length(grain_size_prev) == ntheta ||
            throw(ArgumentError("grain_size_prev field has $(length(grain_size_prev)) entries, " *
                                "the state has $ntheta"))
    end
    # The three Maxwell stress-history components (2b step 1) are optional and
    # live on the same scalar layout as `theta`; each is validated independently
    # (the driver passes all three or none).
    (ux_prev_ale === nothing) == (uz_prev_ale === nothing) ||
        throw(ArgumentError("checkpoint ux_prev_ale and uz_prev_ale must both be provided or both be nothing"))
    for (name, val) in (("txx", txx), ("tyy", tyy), ("txy", txy),
                        ("txx_prev", txx_prev), ("tyy_prev", tyy_prev),
                        ("txy_prev", txy_prev),
                        ("porosity", porosity), ("porosity_prev", porosity_prev),
                        ("volatile", volatile), ("volatile_prev", volatile_prev),
                        ("melt_depletion", melt_depletion),
                        ("melt_depletion_prev", melt_depletion_prev),
                        ("ux_prev_ale", ux_prev_ale), ("uz_prev_ale", uz_prev_ale))
        val === nothing && continue
        length(val) == ntheta ||
            throw(ArgumentError("$name field has " *
                                "$(length(val)) entries, the state has $ntheta"))
    end
    # Validate and materialize every optional payload BEFORE touching the target
    # path so an invalid argument can never truncate an existing checkpoint (`V6-P2-08`).
    if free_surface_prev !== nothing
        free_surface !== nothing ||
            throw(ArgumentError("checkpoint free_surface_prev requires free_surface !== nothing"))
        typeof(free_surface_prev) === typeof(free_surface) ||
            throw(ArgumentError("checkpoint free_surface_prev type $(typeof(free_surface_prev)) " *
                                "!= free_surface type $(typeof(free_surface))"))
        length(free_surface_prev.top_h) == length(free_surface.top_h) &&
        length(free_surface_prev.bot_h) == length(free_surface.bot_h) ||
            throw(ArgumentError("checkpoint free_surface_prev length mismatch with free_surface"))
    end
    dg_arr = nothing; dg_names = nothing; dg_bounds = nothing
    if dg_fields !== nothing && !isempty(dg_fields)
        ncomp_dg = length(dg_fields)
        nv_dg = (p + 1) * (p + 1)
        dg_arr_l = Array{Float64,3}(undef, nv_dg, nl, ncomp_dg)
        dg_names_l = Vector{String}(undef, ncomp_dg)
        dg_bounds_l = Matrix{Float64}(undef, 2, ncomp_dg)
        for (m, df) in enumerate(dg_fields)
            df.p == p ||
                throw(ArgumentError("DGField[$m] degree ($(df.p)) != checkpoint p ($p)"))
            size(df.vals, 1) == nv_dg && size(df.vals, 2) == nl ||
                throw(ArgumentError("DGField[$m] size $(size(df.vals)) != ($nv_dg, $nl)"))
            for (li, lf) in enumerate(leaves)
                haskey(df.leaf_index, lf) ||
                    throw(ArgumentError("DGField[$m] is missing tree leaf $lf"))
                oi = df.leaf_index[lf]
                @inbounds for k in 1:nv_dg
                    dg_arr_l[k, li, m] = df.vals[k, oi]
                end
            end
            dg_names_l[m] = df.name
            dg_bounds_l[1, m] = df.bounds[1]
            dg_bounds_l[2, m] = df.bounds[2]
        end
        dg_arr = dg_arr_l; dg_names = dg_names_l; dg_bounds = dg_bounds_l
    end
    ev_mat = nothing; evp_mat = nothing
    if comp_ev !== nothing && !isempty(comp_ev)
        ncomp_ev = length(comp_ev)
        ev_mat_l = Matrix{Float64}(undef, ntheta, ncomp_ev)
        for (m, v) in enumerate(comp_ev)
            length(v) == ntheta ||
                throw(ArgumentError("comp_ev[$m] length ($(length(v))) != theta ($ntheta)"))
            ev_mat_l[:, m] = v
        end
        ev_mat = ev_mat_l
        if comp_ev_prev !== nothing
            length(comp_ev_prev) == ncomp_ev ||
                throw(ArgumentError("comp_ev_prev has $(length(comp_ev_prev)) fields, comp_ev has $ncomp_ev"))
            evp_mat_l = Matrix{Float64}(undef, ntheta, ncomp_ev)
            for (m, v) in enumerate(comp_ev_prev)
                length(v) == ntheta ||
                    throw(ArgumentError("comp_ev_prev[$m] length ($(length(v))) != theta ($ntheta)"))
                evp_mat_l[:, m] = v
            end
            evp_mat = evp_mat_l
        end
    elseif comp_ev_prev !== nothing && !isempty(comp_ev_prev)
        throw(ArgumentError("checkpoint comp_ev_prev requires non-empty comp_ev"))
    end
    L = Matrix{Int32}(undef, 3, nl)
    for (k, lf) in enumerate(leaves)
        L[1, k] = Int32(lf[1]); L[2, k] = Int32(lf[2]); L[3, k] = Int32(lf[3])
    end
    # A caller that passes a path under a directory that does not exist yet should
    # get the directory created, not an HDF5 error halfway through a run.
    md = dirname(abspath(path))
    isdir(md) || mkpath(md)
    # Atomic sibling write + rename so any I/O or HDF5 error leaves an existing
    # checkpoint untouched (`V6-P2-08`).
    tmp_path = path * ".tmp." * string(getpid()) * "." * string(time_ns())
    try
    h5open(tmp_path, "w") do f
        f["leaves"] = L
        f["theta"] = collect(Float64, theta)
        f["theta_prev"] = collect(Float64, theta_prev)
        f["ux"] = collect(Float64, ux)
        f["uz"] = collect(Float64, uz)
        f["pv"] = collect(Float64, pv)
        ev !== nothing && (f["ev"] = collect(Float64, ev))
        weak !== nothing && (f["weak"] = collect(Float64, weak))
        weak_prev !== nothing && (f["weak_prev"] = collect(Float64, weak_prev))
        grain_size !== nothing && (f["grain_size"] = collect(Float64, grain_size))
        grain_size_prev !== nothing && (f["grain_size_prev"] = collect(Float64, grain_size_prev))
        # Maxwell stress history (2b step 1); absent when the state is off, so
        # an old checkpoint and a `shear_modulus = 0` run stay byte-identical.
        txx !== nothing && (f["txx"] = collect(Float64, txx))
        tyy !== nothing && (f["tyy"] = collect(Float64, tyy))
        txy !== nothing && (f["txy"] = collect(Float64, txy))
        txx_prev !== nothing && (f["txx_prev"] = collect(Float64, txx_prev))
        tyy_prev !== nothing && (f["tyy_prev"] = collect(Float64, tyy_prev))
        txy_prev !== nothing && (f["txy_prev"] = collect(Float64, txy_prev))
        porosity !== nothing && (f["porosity"] = collect(Float64, porosity))
        porosity_prev !== nothing && (f["porosity_prev"] = collect(Float64, porosity_prev))
        volatile !== nothing && (f["volatile"] = collect(Float64, volatile))
        volatile_prev !== nothing && (f["volatile_prev"] = collect(Float64, volatile_prev))
        melt_depletion !== nothing && (f["melt_depletion"] = collect(Float64, melt_depletion))
        melt_depletion_prev !== nothing && (f["melt_depletion_prev"] = collect(Float64, melt_depletion_prev))
        ux_prev_ale !== nothing && (f["ux_prev_ale"] = collect(Float64, ux_prev_ale))
        uz_prev_ale !== nothing && (f["uz_prev_ale"] = collect(Float64, uz_prev_ale))
        if tracers !== nothing
            f["tracer_x"] = collect(Float64, tracers.x)
            f["tracer_y"] = collect(Float64, tracers.y)
            f["tracer_C"] = collect(Float64, tracers.C)
            f["tracer_names"] = collect(String, tracers.names)
            f["tracer_w"] = collect(Float64, tracers.w)
            tracers.chi !== nothing && (f["tracer_chi"] = collect(Float64, tracers.chi))
            if tracers.txx !== nothing
                f["tracer_txx"] = collect(Float64, tracers.txx)
                f["tracer_tyy"] = collect(Float64, tracers.tyy)
                f["tracer_txy"] = collect(Float64, tracers.txy)
            end
        end
        if free_surface !== nothing
            if free_surface isa FreeSurfaceBox
                f["fs_xs"] = collect(Float64, free_surface.xs)
                f["fs_top_h"] = collect(Float64, free_surface.top_h)
                f["fs_bot_h"] = collect(Float64, free_surface.bot_h)
            else
                f["fs_xs"] = collect(Float64, free_surface.phis)
                f["fs_top_h"] = collect(Float64, free_surface.top_h)
                f["fs_bot_h"] = collect(Float64, free_surface.bot_h)
            end
            if free_surface_prev !== nothing && typeof(free_surface_prev) === typeof(free_surface)
                f["fs_prev_top_h"] = collect(Float64, free_surface_prev.top_h)
                f["fs_prev_bot_h"] = collect(Float64, free_surface_prev.bot_h)
            end
        end
        if dg_arr !== nothing
            f["dg_vals"] = dg_arr
            f["dg_names"] = dg_names
            f["dg_bounds"] = dg_bounds
        end
        if ev_mat !== nothing
            f["comp_ev"] = ev_mat
            evp_mat !== nothing && (f["comp_ev_prev"] = evp_mat)
        end
        if cooldown !== nothing
            # Optional `:balanced` hysteresis state (empty dict -> no dataset).
            isempty(cooldown.no_refine) ||
                (f["cooldown_no_refine"] = _cooldown_matrix(cooldown.no_refine))
            isempty(cooldown.no_coarsen) ||
                (f["cooldown_no_coarsen"] = _cooldown_matrix(cooldown.no_coarsen))
        end
        # Free-form provenance metadata is written first, skipping reserved
        # schema/state keys so authoritative attributes below cannot be spoofed.
        for (k, v) in meta
            ks = string(k)
            ks in CHECKPOINT_RESERVED_ATTRS && continue
            HDF5.attrs(f)[ks] = v
        end
        # Explicit container schema version and informational package version.
        HDF5.attrs(f)["format_version"] = Int64(CHECKPOINT_FORMAT_VERSION)
        HDF5.attrs(f)["quast_version"] = _QUAST_VERSION_STR
        if cooldown !== nothing
            HDF5.attrs(f)["cooldown_cycle"] = Int64(cooldown.cycle)
        end
        # Optional restart marker (final checkpoint after an AMR step): the
        # stored velocity is diagnostic and the trajectory's next step starts
        # from zero.  Absent on old files and on in-loop checkpoints.
        velocity_stale && (HDF5.attrs(f)["velocity_stale"] = Int64(1))
        HDF5.attrs(f)["t"] = Float64(t)
        HDF5.attrs(f)["dt"] = Float64(dt)
        HDF5.attrs(f)["dt_prev"] = Float64(dt_prev)
        HDF5.attrs(f)["step"] = Int64(step)
        HDF5.attrs(f)["p"] = Int64(p)
        # The tree's maxlevel is part of the state: refine! refuses to go below
        # it, so dropping it would silently stop future refinement.
        HDF5.attrs(f)["maxlevel"] = Int64(qt.maxlevel)
        # The base cell counts are part of the geometry: without them a 5x2 tree
        # is rebuilt as a single-root one and the leaves no longer partition the
        # box (see the guard in load_semquad_state).
        HDF5.attrs(f)["nx0"] = Int64(qt.nx0)
        HDF5.attrs(f)["ny0"] = Int64(qt.ny0)
        # A stretched single-root box (cells_x=cells_y=1, Lx != 1) has the same
        # nx0/ny0 as the unit square, so the width must be stored explicitly.
        HDF5.attrs(f)["Lx"] = Float64(qt.Lx)
        # Stage 0.5c1: the tree topology (`:none` or `:periodic`).  A ring
        # checkpoint must rebuild a periodic tree, or the resumed mesh would be
        # the cut ring (T = 0 and T = 1 separate nodes, seam faces as walls).
        # Absent in old files = the bounded topology (`:none`).
        HDF5.attrs(f)["seam"] = String(qt.seam)
        T_cmb !== nothing && (HDF5.attrs(f)["T_cmb"] = Float64(T_cmb))
        q_cmb_prev !== nothing && (HDF5.attrs(f)["q_cmb_prev"] = Float64(q_cmb_prev))
        melt_extracted !== nothing && (HDF5.attrs(f)["melt_extracted"] = Float64(melt_extracted))
        if free_surface !== nothing
            HDF5.attrs(f)["fs_spline_bc"] = String(free_surface.spline_bc)
            if free_surface isa FreeSurfaceAnnulus
                HDF5.attrs(f)["fs_kind"] = "FreeSurfaceAnnulus"
                HDF5.attrs(f)["fs_R0"] = Float64(free_surface.R0)
                HDF5.attrs(f)["fs_R1"] = Float64(free_surface.R1)
                HDF5.attrs(f)["fs_Phi"] = Float64(free_surface.Φ)
                HDF5.attrs(f)["fs_seam"] = String(free_surface.seam)
            elseif free_surface isa FreeSurfaceBox && free_surface.seam === :periodic_x
                HDF5.attrs(f)["fs_seam"] = String(free_surface.seam)
            end
            if free_surface.harmonic !== nothing
                hf = free_surface.harmonic
                HDF5.attrs(f)["fs_ale_smoothing"] = String(hf.mode)
                HDF5.attrs(f)["fs_ale_stiff_wall"] = Float64(hf.stiff_wall)
                HDF5.attrs(f)["fs_h_res"] = Int64(free_surface isa FreeSurfaceBox ?
                                                  length(hf.t_knots) :
                                                  length(hf.s_knots))
            end
            if free_surface_prev !== nothing && typeof(free_surface_prev) === typeof(free_surface)
                if free_surface_prev.harmonic !== nothing
                    hfp = free_surface_prev.harmonic
                    HDF5.attrs(f)["fs_prev_ale_smoothing"] = String(hfp.mode)
                    HDF5.attrs(f)["fs_prev_ale_stiff_wall"] = Float64(hfp.stiff_wall)
                    HDF5.attrs(f)["fs_prev_h_res"] = Int64(free_surface_prev isa FreeSurfaceBox ?
                                                           length(hfp.t_knots) :
                                                           length(hfp.s_knots))
                else
                    HDF5.attrs(f)["fs_prev_ale_smoothing"] = "linear"
                end
            end
        end
        if !isempty(config)
            HDF5.attrs(f)["config"] = join([string(k, "=", config_value_string(v))
                                            for (k, v) in sort(collect(config), by=first)],
                                           "\n")
        end
    end
    mv(tmp_path, path; force=true)
    catch
        isfile(tmp_path) && rm(tmp_path; force=true)
        rethrow()
    end
    return path
end
