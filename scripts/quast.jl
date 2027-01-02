#!/usr/bin/env julia
# Unified QuaST CLI: run, validate, inspect, and export from TOML cards and
# HDF5 checkpoints (zero third-party dependencies beyond QuaST / HDF5 / stdlib).
#
# Usage:
#   julia --project=. scripts/quast.jl run <card.toml> [--out DIR] [--maxsteps N] [--tstop T] [--verbose|--quiet]
#   julia --project=. scripts/quast.jl validate <card.toml>
#   julia --project=. scripts/quast.jl inspect <file.h5 | card.toml>
#   julia --project=. scripts/quast.jl export <ckpt.h5> <out.vtu | out.xdmf> [--mode auto|biquadratic|subquad] [--ascii]

using QuaST
using HDF5
using Printf

function _print_usage(io::IO=stdout)
    println(io, "QuaST unified command-line interface")
    println(io, "")
    println(io, "Usage:")
    println(io, "  julia --project=. scripts/quast.jl run <card.toml> [--out DIR] [--maxsteps N] [--tstop T] [--verbose|--quiet]")
    println(io, "  julia --project=. scripts/quast.jl validate <card.toml>")
    println(io, "  julia --project=. scripts/quast.jl inspect <checkpoint.h5 | card.toml>")
    println(io, "  julia --project=. scripts/quast.jl export <checkpoint.h5> <out.vtu | out.xdmf> [--card card.toml] [--mode auto|biquadratic|subquad] [--ascii]")
    println(io, "  julia --project=. scripts/quast.jl --help")
end

function _cmd_validate(args::Vector{String})
    length(args) == 1 || error("validate expects exactly 1 argument: <card.toml>")
    path = args[1]
    card = load_toml_card(path)
    msh = make_card_mesh(card)
    println("VALID: ", path)
    println("  name:       ", isempty(card.meta.name) ? "(unnamed)" : card.meta.name)
    println("  geometry:   ", geometry_identity(card.geom))
    println("  mesh:       p=", card.mesh.p, " pressure=", card.mesh.pressure,
            " leaves=", length(msh.qt.leaves), " dofs=", msh.sq.N,
            " seam=", card.mesh.seam)
    println("  physics:    Ra=", card.params.Ra, " H=", card.params.H,
            " eta_law=", card.params.eta_law, " bc=", card.params.bc)
    extras = String[]
    isempty(card.phases) || push!(extras, "phases($(length(card.phases)))")
    card.material_model !== nothing && push!(extras, "materials($(length(card.material_model.materials)))")
    card.core_cooling !== nothing && push!(extras, "core_cooling")
    card.melting !== nothing && push!(extras, "melting")
    card.two_phase !== nothing && push!(extras, "two_phase($(card.two_phase.mode))")
    isempty(card.initial_condition) || push!(extras, "initial_condition($(join(string.(keys(card.initial_condition)), ",")))")
    card.postprocess !== nothing && push!(extras, "postprocess($(card.postprocess.output_dir))")
    isempty(extras) || println("  modules:    ", join(extras, "; "))
    return 0
end

function _cmd_inspect(args::Vector{String})
    length(args) == 1 || error("inspect expects exactly 1 argument: <checkpoint.h5 | card.toml>")
    path = args[1]
    isfile(path) || error("file not found: $path")
    if endswith(lowercase(path), ".toml")
        return _cmd_validate(args)
    elseif endswith(lowercase(path), ".h5") || endswith(lowercase(path), ".hdf5")
        st = load_semquad_state(path)
        g = st.free_surface !== nothing ? st.free_surface : CartesianBox(st.qt)
        g_str = get(st.config, "geometry", geometry_identity(g))
        println("CHECKPOINT: ", path)
        println("  format:     v", st.format_version)
        println("  step:       ", st.step, @sprintf("  t=%.6e  dt=%.6e", st.t, st.dt))
        println("  mesh:       p=", st.p, " leaves=", length(st.qt.leaves),
                " N_theta=", length(st.theta), " N_p=", length(st.pv),
                " seam=", st.qt.seam)
        println("  geometry:   ", g_str)
        opt = String[]
        st.ev !== nothing && push!(opt, "ev")
        st.weak !== nothing && push!(opt, "chi")
        st.txx !== nothing && push!(opt, "maxwell_stress")
        st.tracers !== nothing && push!(opt, "tracers($(length(st.tracers)))")
        st.dg_fields !== nothing && push!(opt, "dg_fields($(length(st.dg_fields)))")
        st.comp_ev !== nothing && push!(opt, "comp_ev($(length(st.comp_ev)))")
        st.grain_size !== nothing && push!(opt, "grain_size")
        st.T_cmb !== nothing && push!(opt, @sprintf("T_cmb=%.5g", st.T_cmb))
        st.porosity !== nothing && push!(opt, "porosity")
        st.volatile !== nothing && push!(opt, "volatile")
        println("  fields:     ", isempty(opt) ? "(base theta, u, p)" : join(opt, ", "))
        return 0
    else
        error("unsupported file extension for inspect: $path (expected .toml or .h5)")
    end
end

function _cmd_run(args::Vector{String})
    isempty(args) && error("run expects <card.toml> [options]")
    path = args[1]
    out_dir = nothing
    maxsteps = nothing
    tstop = nothing
    verbose = nothing
    i = 2
    while i <= length(args)
        flag = args[i]
        if flag == "--out" || flag == "-o"
            i < length(args) || error("$flag requires a directory path")
            out_dir = args[i + 1]; i += 2
        elseif flag == "--maxsteps"
            i < length(args) || error("--maxsteps requires an integer")
            maxsteps = parse(Int, args[i + 1]); i += 2
        elseif flag == "--tstop"
            i < length(args) || error("--tstop requires a number")
            tstop = parse(Float64, args[i + 1]); i += 2
        elseif flag == "--verbose"
            verbose = true; i += 1
        elseif flag == "--quiet"
            verbose = false; i += 1
        else
            error("unknown run flag: $flag")
        end
    end
    out = run_toml_card(path; output_dir=out_dir, maxsteps=maxsteps,
                        tstop=tstop, verbose=verbose)
    res = out.result
    @printf("DONE: %s  steps=%d  t=%.6e  leaves=%d  N=%d\n",
            path, res.steps, res.t, length(res.qt.leaves), res.ss.su.N)
    if out.artifacts !== nothing
        println("  output_dir: ", out.artifacts.output_dir)
        out.artifacts.history_csv !== nothing && println("  history:    ", out.artifacts.history_csv)
        out.artifacts.pvd_file !== nothing && println("  pvd:        ", out.artifacts.pvd_file)
        out.artifacts.xdmf_series !== nothing && println("  xdmf:       ", out.artifacts.xdmf_series)
        isempty(out.artifacts.profile_files) || println("  profiles:   ", length(out.artifacts.profile_files), " files")
    end
    return 0
end

function _parse_geom_kv(inner::AbstractString)
    kv = Dict{String,String}()
    for part in split(inner, ",")
        s = strip(part)
        isempty(s) && continue
        idx = findfirst('=', s)
        idx === nothing && continue
        kv[strip(s[1:prevind(s, idx)])] = strip(s[nextind(s, idx):end])
    end
    return kv
end

function _parse_geom_sym(s::AbstractString)
    t = strip(s)
    startswith(t, ":") && (t = t[2:end])
    return Symbol(t)
end

function _reconstruct_geom_from_config(cfg::AbstractDict, qt::Quadtree)
    haskey(cfg, "geometry") || return CartesianBox(qt)
    gstr = strip(String(cfg["geometry"]))
    m = match(r"^([A-Za-z0-9_]+)\((.*)\)$", gstr)
    m === nothing && error("cannot parse checkpoint geometry identity \"$gstr\"; pass --card <card.toml>")
    kind = String(m.captures[1])
    kv = _parse_geom_kv(m.captures[2])
    if kind == "CartesianBox"
        Lx = haskey(kv, "Lx") ? parse(Float64, kv["Lx"]) : qt.Lx
        seam = haskey(kv, "seam") ? _parse_geom_sym(kv["seam"]) : qt.seam
        return CartesianBox(Lx; seam=seam)
    elseif kind == "AffineBox"
        A = (parse(Float64, kv["A11"]), parse(Float64, kv["A12"]),
             parse(Float64, kv["A21"]), parse(Float64, kv["A22"]))
        b = (parse(Float64, kv["b1"]), parse(Float64, kv["b2"]))
        Lx = parse(Float64, kv["Lx"])
        return AffineBox(A, b, Lx)
    elseif kind == "CurvedBox"
        return CurvedBox(parse(Float64, kv["a"]), parse(Float64, kv["Lx"]))
    elseif kind == "PolarAnnulus"
        R0 = parse(Float64, kv["R0"])
        R1 = parse(Float64, kv["R1"])
        Phi = parse(Float64, kv["Phi"])
        seam = haskey(kv, "seam") ? _parse_geom_sym(kv["seam"]) : qt.seam
        return PolarAnnulus(R0, R1, Phi; seam=seam)
    elseif kind == "AxisymmetricShell"
        return AxisymmetricShell(parse(Float64, kv["R0"]), parse(Float64, kv["R1"]);
                                 phi_min=parse(Float64, kv["phi_min"]),
                                 phi_max=parse(Float64, kv["phi_max"]))
    else
        error("unsupported checkpoint geometry \"$gstr\" without --card; pass --card <card.toml>")
    end
end

function _cmd_export(args::Vector{String})
    length(args) >= 2 || error("export expects <checkpoint.h5> <out.vtu | out.xdmf> [options]")
    h5_in = args[1]
    out_path = args[2]
    mode = :auto
    encoding = :binary
    card_path = nothing
    i = 3
    while i <= length(args)
        flag = args[i]
        if flag == "--card"
            i < length(args) || error("--card requires a TOML card path")
            card_path = args[i + 1]; i += 2
        elseif flag == "--mode"
            i < length(args) || error("--mode requires auto|biquadratic|subquad")
            mode = Symbol(args[i + 1]); i += 2
        elseif flag == "--ascii"
            encoding = :ascii; i += 1
        elseif flag == "--binary"
            encoding = :binary; i += 1
        else
            error("unknown export flag: $flag")
        end
    end
    st = load_semquad_state(h5_in)
    g = if st.free_surface !== nothing
        st.free_surface
    elseif card_path !== nothing
        load_toml_card(card_path).geom
    else
        _reconstruct_geom_from_config(st.config, st.qt)
    end
    # Prefer stored checkpoint `config["pressure"]` metadata over heuristic length matching
    # (avoids `2x1 p=2` DOF collision where continuous and discontinuous spaces both have Np=6).
    p_space = if haskey(st.config, "pressure")
        Symbol(strip(String(st.config["pressure"])))
    else
        ss_probe = make_semstokes(st.qt, st.p; geom=g, pressure=:continuous)
        length(st.pv) == ss_probe.sp.N ? :continuous : :discontinuous
    end
    ss = make_semstokes(st.qt, st.p; geom=g, pressure=p_space)
    sq, sp = ss.su, ss.sp
    fdict = Dict{String,Vector{Float64}}("theta" => st.theta)
    cdict = Dict{String,Vector{Float64}}()
    st.ev !== nothing && (cdict["ev"] = st.ev)
    st.weak !== nothing && (fdict["chi"] = st.weak)
    st.txx !== nothing && (fdict["txx"] = st.txx)
    st.tyy !== nothing && (fdict["tyy"] = st.tyy)
    st.txy !== nothing && (fdict["txy"] = st.txy)
    st.grain_size !== nothing && (fdict["grain_size"] = st.grain_size)
    st.porosity !== nothing && (fdict["porosity"] = st.porosity)
    st.volatile !== nothing && (fdict["volatile"] = st.volatile)
    if hasproperty(st, :melt_depletion) && st.melt_depletion !== nothing
        fdict["melt_depletion"] = st.melt_depletion
    end
    if st.comp_ev !== nothing
        for (k, cv) in enumerate(st.comp_ev)
            fdict["comp_$k"] = cv
        end
    end
    vdict = Dict("u" => (st.ux, st.uz))
    stem = if endswith(lowercase(out_path), ".vtu")
        export_vtu(out_path, sq; fields=fdict, vectors=vdict,
                   cell_fields=cdict, p_field=st.pv, sp=sp,
                   mode=mode, encoding=encoding)
        println("EXPORTED VTU: ", out_path)
        out_path[1:(end - 4)]
    elseif endswith(lowercase(out_path), ".xdmf")
        h5_out = replace(out_path, r"\.xdmf$"i => ".h5")
        if abspath(h5_out) == abspath(h5_in)
            error("refusing to overwrite input checkpoint \"$h5_in\": " *
                  "exporting \"$out_path\" writes companion HDF5 \"$h5_out\"; choose a different output basename")
        end
        export_xdmf(h5_out, out_path, sq; fields=fdict, vectors=vdict,
                    cell_fields=cdict, p_field=st.pv, sp=sp, mode=mode, t=st.t)
        println("EXPORTED XDMF: ", out_path, " (", h5_out, ")")
        out_path[1:(end - 5)]
    else
        error("unsupported export target: $out_path (expected .vtu or .xdmf)")
    end
    # Export discontinuous DG fields & Lagrangian PIC tracers as companion VTK files (`V5-P2-08`)
    if hasproperty(st, :dg_fields) && st.dg_fields !== nothing && !isempty(st.dg_fields)
        dg_out = stem * "_dg.vtu"
        dg_names = Set(f.name for f in st.dg_fields)
        fdict_dg = Dict(k => v for (k, v) in fdict if !(k in dg_names))
        vdict_dg = Dict(k => v for (k, v) in vdict if !(k in dg_names))
        p_dg = ("p" in dg_names) ? nothing : st.pv
        sp_dg = ("p" in dg_names) ? nothing : sp
        export_vtu_dg(dg_out, sq, st.dg_fields;
                      fields=fdict_dg, vectors=vdict_dg,
                      cell_fields=cdict, p_field=p_dg, sp=sp_dg,
                      mode=mode, encoding=encoding)
        println("EXPORTED DG VTU: ", dg_out)
    end
    if hasproperty(st, :tracers) && st.tracers !== nothing
        relocate_tracers!(st.tracers, sq)
        tr_out = stem * "_tracers.vtp"
        export_vtp_tracers(tr_out, st.tracers; encoding=encoding)
        println("EXPORTED TRACERS VTP: ", tr_out)
    end
    return 0
end

function main(argv::Vector{String})
    if isempty(argv) || argv[1] in ("-h", "--help", "help")
        _print_usage()
        return 0
    end
    cmd = argv[1]
    rest = argv[2:end]
    if cmd == "run"
        return _cmd_run(rest)
    elseif cmd == "validate"
        return _cmd_validate(rest)
    elseif cmd == "inspect"
        return _cmd_inspect(rest)
    elseif cmd == "export"
        return _cmd_export(rest)
    else
        println(stderr, "ERROR: unknown subcommand \"$cmd\"")
        _print_usage(stderr)
        return 1
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    try
        rc = main(copy(ARGS))
        rc == 0 || exit(rc)
    catch err
        println(stderr, "ERROR: ", sprint(showerror, err))
        exit(1)
    end
end
