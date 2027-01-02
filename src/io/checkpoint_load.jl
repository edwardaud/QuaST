"""
    load_semquad_state(path)

Read a checkpoint written by `save_semquad_state` and rebuild the quadtree from
its leaf list.  Returns a named tuple `(qt, theta, theta_prev, ux, uz, pv, t,
dt, dt_prev, step, p, config, ev, weak, weak_prev, txx, tyy, txy, cooldown,
velocity_stale, format_version)`.

`format_version` is the container schema version: legacy checkpoints without a
`format_version` root attribute load as `1` (backward-compatible lazy migration)
and files written by the current writer carry `CHECKPOINT_FORMAT_VERSION` (`2`).
Files with an unsupported future or invalid `format_version`, missing required
datasets/attributes, or malformed shapes are refused with an `ArgumentError`.

`ev` is the elementwise entropy-viscosity field, or `nothing` for checkpoints
written before it was recorded.  Old checkpoints that predate `nx0`/`ny0` are
recovered by inferring the base cells from the leaves: this is what makes the
multi-root 2b checkpoints (5x2 base) loadable.  A stretched single-root box
whose `Lx` was not stored cannot be recovered and falls back to `Lx = 1`; new
checkpoints always store `Lx`.  `weak`/`weak_prev` are the two BDF2 levels of
the strain-weakening field, or `nothing` when weakening is off or the file
predates it.  `txx`/`tyy`/`txy` are the Maxwell stress-history components, or
`nothing` when the stress state is off or the
file predates it.  `cooldown` is the optional `AmrCooldown`
hysteresis state of the balanced AMR cycle; a checkpoint without the cooldown
datasets (every file written before the cooldown existed) returns an **empty**
cooldown (`cycle == 0`), which is exactly the
historical restart behaviour. `velocity_stale`
is the optional marker described in `save_semquad_state`: true means the stored
`ux/uz/pv` are the end-of-run diagnostic re-solve and a restart must zero them to
continue the trajectory (false/absent = use them verbatim).
"""
function load_semquad_state(path::AbstractString)
    isfile(path) || throw(ArgumentError("checkpoint not found: $path"))
    return h5open(path, "r") do f
        attrs = HDF5.attrs(f)
        fmt_ver = _read_checkpoint_format_version(f, path)
        haskey(f, "leaves") ||
            throw(ArgumentError("checkpoint $path has no `leaves` dataset " *
                                "(not a quadtree state file)"))
        L = _read_dataset_raw(f, "leaves", path)
        (L isa AbstractMatrix{<:Integer} && !(eltype(L) <: Bool) && size(L, 1) == 3) ||
            throw(ArgumentError("checkpoint $path has malformed `leaves` dataset " *
                                "(expected 3 x nleaves integer matrix, got $(typeof(L)))"))
        nl = size(L, 2)
        nl > 0 || throw(ArgumentError("checkpoint $path has an empty leaf list"))
        leaves = [(Int(L[1, k]), Int(L[2, k]), Int(L[3, k])) for k in 1:nl]
        for lf in leaves
            (lf[1] >= 0 && lf[2] >= 0 && lf[3] >= 0) ||
                throw(ArgumentError("checkpoint $path contains negative leaf entry $lf"))
        end
        maxleaf = Int(maximum(L[1, :]))
        # Old checkpoints (before maxlevel was stored) fall back to the deepest
        # leaf, which was the source of a silent "cannot refine any deeper" bug.
        maxlev = haskey(attrs, "maxlevel") ?
                 _as_int_attr(attrs["maxlevel"], "maxlevel", path) : maxleaf
        maxlev >= maxleaf ||
            throw(ArgumentError("checkpoint maxlevel=$maxlev is below its " *
                                "deepest leaf $maxleaf"))
        has_nx0 = haskey(attrs, "nx0")
        has_ny0 = haskey(attrs, "ny0")
        Lx_attr = haskey(attrs, "Lx") ? _as_real_attr(attrs["Lx"], "Lx", path) : nothing
        # Stage 0.5c1: the stored tree topology.  Old files predate the key and
        # were all bounded, so an absent attribute is `:none`.
        seam = haskey(attrs, "seam") ?
               Symbol(_as_string_attr(attrs["seam"], "seam", path)) : :none
        seam in (:none, :periodic, :periodic_x) ||
            throw(ArgumentError("checkpoint $path stores seam = :$seam; only " *
                                ":none, :periodic, and :periodic_x exist"))
        if has_nx0 && has_ny0
            nx0 = _as_int_attr(attrs["nx0"], "nx0", path)
            ny0 = _as_int_attr(attrs["ny0"], "ny0", path)
            Lx = Lx_attr === nothing ?
                 (nx0 == 1 && ny0 == 1 ? 1.0 : nx0 / ny0) : Lx_attr
            qt = _rebuild_tree(leaves, maxlev; nx0=nx0, ny0=ny0, Lx=Lx, seam=seam)
            qt === nothing &&
                throw(ArgumentError("checkpoint leaf list is not a partition " *
                                    "for the stored base $(nx0)x$(ny0) and " *
                                    "seam = :$seam"))
        else
            # Old format: infer the base cells from the wall leaves.  Try every
            # candidate; a valid pair must rebuild the exact leaf set.
            cx, cy = _checkpoint_leaf_candidates(leaves)
            found = Tuple{Quadtree,Int,Int}[]
            for nx0 in cx, ny0 in cy
                Lx = Lx_attr === nothing ? nx0 / ny0 : Lx_attr
                qt = _rebuild_tree(leaves, maxlev; nx0=nx0, ny0=ny0, Lx=Lx,
                                   seam=seam)
                qt === nothing || push!(found, (qt, nx0, ny0))
            end
            isempty(found) &&
                throw(ArgumentError("checkpoint leaf list is not a partition " *
                                    "for any base cells in $(cx)x$(cy); the " *
                                    "file is corrupt or the tree is not 2:1-balanced"))
            # A single valid candidate is the normal case.  If several bases
            # happen to produce the same leaves (only possible when no leaf
            # touches a wall at full depth), prefer the smallest; the geometry
            # is identical either way, and the leaf set is what is restored.
            qt, nx0, ny0 = found[1]
            if length(found) > 1
                sort!(found, by=x -> (x[1].nx0 * x[1].ny0, x[1].nx0))
                qt, nx0, ny0 = found[1]
            end
        end
        length(qt.leaves) == nl ||
            throw(ArgumentError("checkpoint leaf list is not a partition " *
                                "($(length(qt.leaves)) built vs $nl stored)"))
        theta = _require_real_vector(f, "theta", path)
        ntheta = length(theta)
        ntheta > 0 || throw(ArgumentError("checkpoint $path has an empty `theta` dataset"))
        theta_prev = _require_real_vector(f, "theta_prev", path)
        length(theta_prev) == ntheta ||
            throw(ArgumentError("checkpoint `theta_prev` has $(length(theta_prev)) " *
                                "entries, `theta` has $ntheta"))
        ux = _require_real_vector(f, "ux", path)
        length(ux) == ntheta ||
            throw(ArgumentError("checkpoint `ux` has $(length(ux)) entries, " *
                                "`theta` has $ntheta"))
        uz = _require_real_vector(f, "uz", path)
        length(uz) == ntheta ||
            throw(ArgumentError("checkpoint `uz` has $(length(uz)) entries, " *
                                "`theta` has $ntheta"))
        pv = _require_real_vector(f, "pv", path)
        length(pv) > 0 || throw(ArgumentError("checkpoint $path has an empty `pv` dataset"))
        ev = _optional_real_vector(f, "ev", path)
        ev === nothing || length(ev) == nl ||
            throw(ArgumentError("checkpoint EV field has $(length(ev)) entries, " *
                                "tree has $nl leaves"))
        weak = _optional_real_vector(f, "weak", path)
        weak === nothing || length(weak) == ntheta ||
            throw(ArgumentError("checkpoint weakening field has " *
                                "$(length(weak)) entries, the state has $ntheta"))
        weak_prev = _optional_real_vector(f, "weak_prev", path)
        weak_prev === nothing || length(weak_prev) == ntheta ||
            throw(ArgumentError("checkpoint previous weakening field has " *
                                "$(length(weak_prev)) entries, the state has $ntheta"))
        grain_size = _optional_real_vector(f, "grain_size", path)
        grain_size === nothing || length(grain_size) == ntheta ||
            throw(ArgumentError("checkpoint grain_size field has " *
                                "$(length(grain_size)) entries, the state has $ntheta"))
        grain_size_prev = _optional_real_vector(f, "grain_size_prev", path)
        grain_size_prev === nothing || length(grain_size_prev) == ntheta ||
            throw(ArgumentError("checkpoint grain_size_prev field has " *
                                "$(length(grain_size_prev)) entries, the state has $ntheta"))
        # Maxwell stress history (2b step 1): absent from every checkpoint that
        # predates it (and from every `shear_modulus = 0` run), which loads as
        # `nothing`; the driver then starts the history from zero stress.
        txx = _optional_real_vector(f, "txx", path)
        txx === nothing || length(txx) == ntheta ||
            throw(ArgumentError("checkpoint txx Maxwell stress field has " *
                                "$(length(txx)) entries, the state has $ntheta"))
        tyy = _optional_real_vector(f, "tyy", path)
        tyy === nothing || length(tyy) == ntheta ||
            throw(ArgumentError("checkpoint tyy Maxwell stress field has " *
                                "$(length(tyy)) entries, the state has $ntheta"))
        txy = _optional_real_vector(f, "txy", path)
        txy === nothing || length(txy) == ntheta ||
            throw(ArgumentError("checkpoint txy Maxwell stress field has " *
                                "$(length(txy)) entries, the state has $ntheta"))
        txx_prev = _optional_real_vector(f, "txx_prev", path)
        txx_prev === nothing || length(txx_prev) == ntheta ||
            throw(ArgumentError("checkpoint txx_prev Maxwell stress field has " *
                                "$(length(txx_prev)) entries, the state has $ntheta"))
        tyy_prev = _optional_real_vector(f, "tyy_prev", path)
        tyy_prev === nothing || length(tyy_prev) == ntheta ||
            throw(ArgumentError("checkpoint tyy_prev Maxwell stress field has " *
                                "$(length(tyy_prev)) entries, the state has $ntheta"))
        txy_prev = _optional_real_vector(f, "txy_prev", path)
        txy_prev === nothing || length(txy_prev) == ntheta ||
            throw(ArgumentError("checkpoint txy_prev Maxwell stress field has " *
                                "$(length(txy_prev)) entries, the state has $ntheta"))
        porosity = _optional_real_vector(f, "porosity", path)
        porosity === nothing || length(porosity) == ntheta ||
            throw(ArgumentError("checkpoint porosity field has $(length(porosity)) entries, the state has $ntheta"))
        porosity_prev = _optional_real_vector(f, "porosity_prev", path)
        porosity_prev === nothing || length(porosity_prev) == ntheta ||
            throw(ArgumentError("checkpoint porosity_prev field has $(length(porosity_prev)) entries, the state has $ntheta"))
        volatile = _optional_real_vector(f, "volatile", path)
        volatile === nothing || length(volatile) == ntheta ||
            throw(ArgumentError("checkpoint volatile field has $(length(volatile)) entries, the state has $ntheta"))
        volatile_prev = _optional_real_vector(f, "volatile_prev", path)
        volatile_prev === nothing || length(volatile_prev) == ntheta ||
            throw(ArgumentError("checkpoint volatile_prev field has $(length(volatile_prev)) entries, the state has $ntheta"))
        melt_depletion = _optional_real_vector(f, "melt_depletion", path)
        melt_depletion === nothing || length(melt_depletion) == ntheta ||
            throw(ArgumentError("checkpoint melt_depletion field has $(length(melt_depletion)) entries, the state has $ntheta"))
        melt_depletion_prev = _optional_real_vector(f, "melt_depletion_prev", path)
        melt_depletion_prev === nothing || length(melt_depletion_prev) == ntheta ||
            throw(ArgumentError("checkpoint melt_depletion_prev field has $(length(melt_depletion_prev)) entries, the state has $ntheta"))
        ux_prev_ale = _optional_real_vector(f, "ux_prev_ale", path)
        uz_prev_ale = _optional_real_vector(f, "uz_prev_ale", path)
        (ux_prev_ale === nothing) == (uz_prev_ale === nothing) ||
            throw(ArgumentError("checkpoint $path has partial ux_prev_ale/uz_prev_ale datasets"))
        ux_prev_ale === nothing || length(ux_prev_ale) == ntheta ||
            throw(ArgumentError("checkpoint ux_prev_ale field has $(length(ux_prev_ale)) entries, the state has $ntheta"))
        uz_prev_ale === nothing || length(uz_prev_ale) == ntheta ||
            throw(ArgumentError("checkpoint uz_prev_ale field has $(length(uz_prev_ale)) entries, the state has $ntheta"))
        tracers = nothing
        if haskey(f, "tracer_x")
            tx = _require_real_vector(f, "tracer_x", path)
            ty = _require_real_vector(f, "tracer_y", path)
            length(ty) == length(tx) ||
                throw(ArgumentError("checkpoint `tracer_y` has $(length(ty)) entries, " *
                                    "`tracer_x` has $(length(tx))"))
            haskey(f, "tracer_C") ||
                throw(ArgumentError("checkpoint $path has `tracer_x` without `tracer_C`"))
            tC_raw = _read_dataset_raw(f, "tracer_C", path)
            (tC_raw isa AbstractMatrix{<:Real} && !(eltype(tC_raw) <: Bool) &&
             size(tC_raw, 2) == length(tx) && size(tC_raw, 1) >= 1) ||
                throw(ArgumentError("checkpoint $path has malformed `tracer_C` dataset " *
                                    "(expected nfields x $(length(tx)) real matrix)"))
            tC = Matrix{Float64}(tC_raw)
            tnames = if haskey(f, "tracer_names")
                raw_n = _read_dataset_raw(f, "tracer_names", path)
                raw_n isa AbstractVector{<:AbstractString} ||
                    throw(ArgumentError("checkpoint $path has malformed `tracer_names` dataset"))
                String[String(s) for s in raw_n]
            else
                ["C$i" for i in 1:size(tC, 1)]
            end
            length(tnames) == size(tC, 1) ||
                throw(ArgumentError("checkpoint `tracer_names` length ($(length(tnames))) " *
                                    "!= nfields ($(size(tC, 1)))"))
            tchi = _optional_real_vector(f, "tracer_chi", path)
            tchi === nothing || length(tchi) == length(tx) ||
                throw(ArgumentError("checkpoint `tracer_chi` length ($(length(tchi))) != $(length(tx))"))
            ttxx = _optional_real_vector(f, "tracer_txx", path)
            ttyy = _optional_real_vector(f, "tracer_tyy", path)
            ttxy = _optional_real_vector(f, "tracer_txy", path)
            if ttxx !== nothing || ttyy !== nothing || ttxy !== nothing
                (ttxx !== nothing && ttyy !== nothing && ttxy !== nothing) ||
                    throw(ArgumentError("checkpoint $path has partial tracer stress datasets"))
                (length(ttxx) == length(tx) && length(ttyy) == length(tx) &&
                 length(ttxy) == length(tx)) ||
                    throw(ArgumentError("checkpoint tracer stress lengths do not match $(length(tx))"))
                ttxx = collect(Float64, ttxx)
                ttyy = collect(Float64, ttyy)
                ttxy = collect(Float64, ttxy)
            end
            tw = _optional_real_vector(f, "tracer_w", path)
            if tw !== nothing
                length(tw) == length(tx) ||
                    throw(ArgumentError("checkpoint `tracer_w` length ($(length(tw))) != $(length(tx))"))
                tw = collect(Float64, tw)
            end
            tracers = TracerSwarm(collect(Float64, tx), collect(Float64, ty),
                                  tC, fill((0, 0, 0), length(tx)), tnames,
                                  tchi === nothing ? nothing : collect(Float64, tchi),
                                  ttxx, ttyy, ttxy, tw)
        end
        free_surface = nothing
        free_surface_prev = nothing
        if haskey(f, "fs_top_h")
            fs_xs = _require_real_vector(f, "fs_xs", path)
            fs_top = _require_real_vector(f, "fs_top_h", path)
            fs_bot = _optional_real_vector(f, "fs_bot_h", path)
            fs_prev_top = _optional_real_vector(f, "fs_prev_top_h", path)
            fs_prev_bot = _optional_real_vector(f, "fs_prev_bot_h", path)
            fs_kind = haskey(attrs, "fs_kind") ?
                      _as_string_attr(attrs["fs_kind"], "fs_kind", path) :
                      "FreeSurfaceBox"
            fs_ale_sm = haskey(attrs, "fs_ale_smoothing") ?
                        Symbol(_as_string_attr(attrs["fs_ale_smoothing"], "fs_ale_smoothing", path)) :
                        :linear
            fs_ale_sw = haskey(attrs, "fs_ale_stiff_wall") ?
                        _as_real_attr(attrs["fs_ale_stiff_wall"], "fs_ale_stiff_wall", path) :
                        0.0
            fs_h_res = haskey(attrs, "fs_h_res") ?
                       _as_int_attr(attrs["fs_h_res"], "fs_h_res", path) : 17
            has_prev_sm = haskey(attrs, "fs_prev_ale_smoothing")
            fs_prev_ale_sm = has_prev_sm ?
                             Symbol(_as_string_attr(attrs["fs_prev_ale_smoothing"],
                                                    "fs_prev_ale_smoothing", path)) :
                             fs_ale_sm
            fs_prev_ale_sw = has_prev_sm ?
                             (haskey(attrs, "fs_prev_ale_stiff_wall") ?
                              _as_real_attr(attrs["fs_prev_ale_stiff_wall"],
                                            "fs_prev_ale_stiff_wall", path) : 0.0) :
                             fs_ale_sw
            fs_prev_h_res = has_prev_sm ?
                            (haskey(attrs, "fs_prev_h_res") ?
                             _as_int_attr(attrs["fs_prev_h_res"], "fs_prev_h_res", path) : 17) :
                            fs_h_res
            fs_bot_v = fs_bot === nothing ? zeros(Float64, length(fs_xs)) :
                       collect(Float64, fs_bot)
            if fs_prev_top !== nothing && length(fs_prev_top) != length(fs_xs)
                throw(ArgumentError("checkpoint $path has mismatched `fs_prev_top_h` length " *
                                    "($(length(fs_prev_top)) != $(length(fs_xs)))"))
            end
            if fs_prev_bot !== nothing
                fs_prev_top !== nothing ||
                    throw(ArgumentError("checkpoint $path has `fs_prev_bot_h` without `fs_prev_top_h`"))
                length(fs_prev_bot) == length(fs_xs) ||
                    throw(ArgumentError("checkpoint $path has mismatched `fs_prev_bot_h` length " *
                                        "($(length(fs_prev_bot)) != $(length(fs_xs)))"))
            end
            fs_prev_bot_v = fs_prev_bot === nothing ?
                            zeros(Float64, length(fs_xs)) :
                            collect(Float64, fs_prev_bot)
            if fs_kind == "FreeSurfaceAnnulus"
                fs_R0 = _require_real_attr(f, "fs_R0", path)
                fs_R1 = _require_real_attr(f, "fs_R1", path)
                fs_Phi = _require_real_attr(f, "fs_Phi", path)
                fs_seam = haskey(attrs, "fs_seam") ?
                          Symbol(_as_string_attr(attrs["fs_seam"], "fs_seam", path)) :
                          :wall
                fs_bc = haskey(attrs, "fs_spline_bc") ?
                        Symbol(_as_string_attr(attrs["fs_spline_bc"], "fs_spline_bc", path)) :
                        (fs_seam === :periodic ? :periodic : :clamped)
                free_surface = FreeSurfaceAnnulus(fs_R0, fs_R1, fs_Phi,
                                                  collect(Float64, fs_xs),
                                                  collect(Float64, fs_top);
                                                  bot_h=fs_bot_v,
                                                  seam=fs_seam,
                                                  spline_bc=fs_bc,
                                                  ale_smoothing=fs_ale_sm,
                                                  ale_stiff_wall=fs_ale_sw,
                                                  nr_h=fs_h_res)
                if fs_prev_top !== nothing
                    free_surface_prev = FreeSurfaceAnnulus(fs_R0, fs_R1, fs_Phi,
                                                           collect(Float64, fs_xs),
                                                           collect(Float64, fs_prev_top);
                                                           bot_h=fs_prev_bot_v,
                                                           seam=fs_seam,
                                                           spline_bc=fs_bc,
                                                           ale_smoothing=fs_prev_ale_sm,
                                                           ale_stiff_wall=fs_prev_ale_sw,
                                                           nr_h=fs_prev_h_res)
                end
            elseif fs_kind == "FreeSurfaceBox"
                fs_seam = haskey(attrs, "fs_seam") ?
                          Symbol(_as_string_attr(attrs["fs_seam"], "fs_seam", path)) :
                          (qt.seam === :periodic_x ? :periodic_x : :none)
                fs_bc = haskey(attrs, "fs_spline_bc") ?
                        Symbol(_as_string_attr(attrs["fs_spline_bc"], "fs_spline_bc", path)) :
                        (fs_seam === :periodic_x ? :periodic : :clamped)
                free_surface = FreeSurfaceBox(qt.Lx, collect(Float64, fs_xs),
                                              collect(Float64, fs_top);
                                              bot_h=fs_bot_v, seam=fs_seam,
                                              spline_bc=fs_bc,
                                              ale_smoothing=fs_ale_sm,
                                              ale_stiff_wall=fs_ale_sw,
                                              ny_h=fs_h_res)
                if fs_prev_top !== nothing
                    free_surface_prev = FreeSurfaceBox(qt.Lx, collect(Float64, fs_xs),
                                                       collect(Float64, fs_prev_top);
                                                       bot_h=fs_prev_bot_v, seam=fs_seam,
                                                       spline_bc=fs_bc,
                                                       ale_smoothing=fs_prev_ale_sm,
                                                       ale_stiff_wall=fs_prev_ale_sw,
                                                       ny_h=fs_prev_h_res)
                end
            else
                throw(ArgumentError("checkpoint $path has unknown fs_kind = $(repr(fs_kind))"))
            end
        end
        cfg = haskey(attrs, "config") ?
              parse_config_string(_as_string_attr(attrs["config"], "config", path)) :
              Dict{String,String}()
        cool = _load_cooldown(f)
        vstale = haskey(attrs, "velocity_stale") &&
                 _as_int_attr(attrs["velocity_stale"], "velocity_stale", path) != 0
        t_val = _require_real_attr(f, "t", path)
        dt_val = _require_real_attr(f, "dt", path)
        dt_prev_val = _require_real_attr(f, "dt_prev", path)
        step_val = _require_int_attr(f, "step", path)
        p_val = _require_int_attr(f, "p", path)
        T_cmb_val = haskey(attrs, "T_cmb") ?
                    _as_real_attr(attrs["T_cmb"], "T_cmb", path) : nothing
        q_cmb_prev_val = haskey(attrs, "q_cmb_prev") ?
                         _as_real_attr(attrs["q_cmb_prev"], "q_cmb_prev", path) : nothing
        melt_ext_val = haskey(attrs, "melt_extracted") ?
                       _as_real_attr(attrs["melt_extracted"], "melt_extracted", path) : nothing
        p_val >= 1 ||
            throw(ArgumentError("checkpoint $path has invalid polynomial order p=$p_val"))
        dg_fields = nothing
        if haskey(f, "dg_vals")
            dg_raw = _read_dataset_raw(f, "dg_vals", path)
            nv_dg = (p_val + 1) * (p_val + 1)
            (dg_raw isa AbstractArray{<:Real,3} && !(eltype(dg_raw) <: Bool) &&
             size(dg_raw, 1) == nv_dg && size(dg_raw, 2) == nl && size(dg_raw, 3) >= 1) ||
                throw(ArgumentError("checkpoint $path has malformed `dg_vals` dataset " *
                                    "(expected ($nv_dg, $nl, ncomp) real array)"))
            ncomp_dg = size(dg_raw, 3)
            dg_names = if haskey(f, "dg_names")
                raw_dn = _read_dataset_raw(f, "dg_names", path)
                raw_dn isa AbstractVector{<:AbstractString} && length(raw_dn) == ncomp_dg ||
                    throw(ArgumentError("checkpoint $path has malformed `dg_names` dataset"))
                String[String(s) for s in raw_dn]
            else
                ["C$m" for m in 1:ncomp_dg]
            end
            dg_bounds = if haskey(f, "dg_bounds")
                raw_db = _read_dataset_raw(f, "dg_bounds", path)
                (raw_db isa AbstractMatrix{<:Real} && size(raw_db) == (2, ncomp_dg)) ||
                    throw(ArgumentError("checkpoint $path has malformed `dg_bounds` dataset"))
                Matrix{Float64}(raw_db)
            else
                repeat([0.0; 1.0], 1, ncomp_dg)
            end
            lidx_dg = Dict{NTuple{3,Int},Int}()
            sizehint!(lidx_dg, nl)
            for (li, lf) in enumerate(leaves)
                lidx_dg[lf] = li
            end
            dg_fields = DGField[
                DGField(p_val, p_val + 1, copy(leaves), copy(lidx_dg),
                        Matrix{Float64}(@view dg_raw[:, :, m]),
                        dg_names[m], (dg_bounds[1, m], dg_bounds[2, m]))
                for m in 1:ncomp_dg
            ]
        end
        comp_ev = nothing
        comp_ev_prev = nothing
        if haskey(f, "comp_ev")
            ev_raw = _read_dataset_raw(f, "comp_ev", path)
            (ev_raw isa AbstractMatrix{<:Real} && !(eltype(ev_raw) <: Bool) &&
             size(ev_raw, 1) == ntheta && size(ev_raw, 2) >= 1) ||
                throw(ArgumentError("checkpoint $path has malformed `comp_ev` dataset"))
            ncomp_ev = size(ev_raw, 2)
            comp_ev = Vector{Float64}[collect(Float64, @view ev_raw[:, m]) for m in 1:ncomp_ev]
            if haskey(f, "comp_ev_prev")
                evp_raw = _read_dataset_raw(f, "comp_ev_prev", path)
                (evp_raw isa AbstractMatrix{<:Real} && !(eltype(evp_raw) <: Bool) &&
                 size(evp_raw) == (ntheta, ncomp_ev)) ||
                    throw(ArgumentError("checkpoint $path has malformed `comp_ev_prev` dataset"))
                comp_ev_prev = Vector{Float64}[collect(Float64, @view evp_raw[:, m]) for m in 1:ncomp_ev]
            end
        elseif haskey(f, "comp_ev_prev")
            throw(ArgumentError("checkpoint $path has `comp_ev_prev` without `comp_ev`"))
        end
        (qt = qt,
         theta = theta,
         theta_prev = theta_prev,
         ux = ux,
         uz = uz,
         pv = pv,
         t = t_val,
         dt = dt_val,
         dt_prev = dt_prev_val,
         step = step_val,
         p = p_val,
         config = cfg,
         ev = ev,
         weak = weak,
         weak_prev = weak_prev,
         txx = txx,
         tyy = tyy,
         txy = txy,
         txx_prev = txx_prev,
         tyy_prev = tyy_prev,
         txy_prev = txy_prev,
         tracers = begin
             if tracers !== nothing
                 g_tr = _checkpoint_geom_from_config(cfg, qt, free_surface)
                 sq_tr = make_semquad(qt, p_val; geom=g_tr)
                 relocate_tracers!(tracers, sq_tr)
             end
             tracers
         end,
         free_surface = free_surface,
         free_surface_prev = free_surface_prev,
         ux_prev_ale = ux_prev_ale,
         uz_prev_ale = uz_prev_ale,
         dg_fields = dg_fields,
         comp_ev = comp_ev,
         comp_ev_prev = comp_ev_prev,
         grain_size = grain_size,
         grain_size_prev = grain_size_prev,
         T_cmb = T_cmb_val,
         q_cmb_prev = q_cmb_prev_val,
         melt_extracted = melt_ext_val,
         porosity = porosity,
         porosity_prev = porosity_prev,
         volatile = volatile,
         volatile_prev = volatile_prev,
         melt_depletion = melt_depletion,
         melt_depletion_prev = melt_depletion_prev,
         cooldown = cool,
         velocity_stale = vstale,
         format_version = fmt_ver)
    end
end

# Reconstruct geometry from checkpoint `free_surface` or `config["geometry"]`
# so `load_semquad_state` can relocate restored tracers onto the saved AMR tree (`V6-P1-21`).
function _checkpoint_geom_from_config(cfg::Dict{String,String}, qt::Quadtree,
                                      free_surface)
    free_surface !== nothing && return free_surface
    gstr = strip(get(cfg, "geometry", ""))
    isempty(gstr) && return CartesianBox(qt)
    m = match(r"^([A-Za-z0-9_]+)\((.*)\)$", gstr)
    m === nothing && return CartesianBox(qt)
    kind = String(m.captures[1])
    kv = Dict{String,String}()
    for tok in split(m.captures[2], ',')
        t = strip(tok)
        isempty(t) && continue
        idx = findfirst('=', t)
        idx === nothing && continue
        kv[strip(t[1:(idx - 1)])] = strip(t[(idx + 1):end])
    end
    parse_sym = s -> begin
        sv = strip(s)
        startswith(sv, ":") ? Symbol(sv[2:end]) : Symbol(sv)
    end
    try
        if kind == "CartesianBox"
            Lx = haskey(kv, "Lx") ? parse(Float64, kv["Lx"]) : qt.Lx
            seam = haskey(kv, "seam") ? parse_sym(kv["seam"]) : qt.seam
            return CartesianBox(Lx; seam=seam)
        elseif kind == "AffineBox"
            A = (parse(Float64, kv["A11"]), parse(Float64, kv["A12"]),
                 parse(Float64, kv["A21"]), parse(Float64, kv["A22"]))
            b = (parse(Float64, kv["b1"]), parse(Float64, kv["b2"]))
            return AffineBox(A, b, parse(Float64, kv["Lx"]))
        elseif kind == "CurvedBox"
            return CurvedBox(parse(Float64, kv["a"]), parse(Float64, kv["Lx"]))
        elseif kind == "PolarAnnulus"
            R0 = parse(Float64, kv["R0"]); R1 = parse(Float64, kv["R1"])
            Phi = parse(Float64, kv["Phi"])
            seam = haskey(kv, "seam") ? parse_sym(kv["seam"]) : qt.seam
            return PolarAnnulus(R0, R1, Phi; seam=seam)
        elseif kind == "AxisymmetricShell"
            return AxisymmetricShell(parse(Float64, kv["R0"]), parse(Float64, kv["R1"]);
                                     phi_min=parse(Float64, kv["phi_min"]),
                                     phi_max=parse(Float64, kv["phi_max"]))
        end
    catch
    end
    return CartesianBox(qt)
end
