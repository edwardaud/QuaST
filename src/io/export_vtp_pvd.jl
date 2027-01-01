# Validate and pack all tracer point-cloud arrays BEFORE opening output files
# (`V3-P2-07`: atomic rejection of NaN/Inf coordinates or fields).
function _pack_tracer_export(swarm::TracerSwarm, caller::String;
                             include_leaf_level::Bool,
                             include_history::Bool)
    np = length(swarm.x)
    length(swarm.y) == np || throw(ArgumentError(
        "$caller: swarm.y length ($(length(swarm.y))) != length(swarm.x) ($np)"))
    nf = size(swarm.C, 1)
    size(swarm.C, 2) == np || throw(ArgumentError(
        "$caller: size(swarm.C, 2) ($(size(swarm.C, 2))) != length(swarm.x) ($np)"))
    length(swarm.names) == nf || throw(ArgumentError(
        "$caller: length(swarm.names) ($(length(swarm.names))) != size(swarm.C, 1) ($nf)"))
    if include_leaf_level
        length(swarm.leaf) == np || throw(ArgumentError(
            "$caller: length(swarm.leaf) ($(length(swarm.leaf))) != length(swarm.x) ($np)"))
    end
    pts = Matrix{Float64}(undef, 3, np)
    conn = Vector{Int32}(undef, np)
    offsets = Vector{Int32}(undef, np)
    @inbounds for i in 1:np
        xi = Float64(swarm.x[i])
        yi = Float64(swarm.y[i])
        (isfinite(xi) && isfinite(yi)) || throw(ArgumentError(
            "$caller: non-finite particle coordinate at index $i: ($xi, $yi)"))
        pts[1, i] = xi
        pts[2, i] = yi
        pts[3, i] = 0.0
        conn[i] = Int32(i - 1)
        offsets[i] = Int32(i)
    end
    comp_arrs = Tuple{String,Vector{Float64}}[]
    sizehint!(comp_arrs, nf)
    seen_names = Set{String}()
    for k in 1:nf
        nm = String(swarm.names[k])
        isempty(nm) && throw(ArgumentError("$caller: compositional field name at $k is empty"))
        !(nm in seen_names) || throw(ArgumentError(
            "$caller: duplicate compositional field name \"$nm\""))
        push!(seen_names, nm)
        arr = Float64.(vec(swarm.C[k, :]))
        all(isfinite, arr) || throw(ArgumentError(
            "$caller: compositional field \"$nm\" contains non-finite values"))
        push!(comp_arrs, (nm, arr))
    end
    if include_leaf_level
        !("leaf_level" in seen_names) || throw(ArgumentError(
            "$caller: compositional field name \"leaf_level\" collides with exported leaf_level"))
    end
    lvls = include_leaf_level ? Int32[Int32(lf[1]) for lf in swarm.leaf] : nothing
    chi_arr = nothing
    stress_arrs = nothing
    if include_history
        if swarm.chi !== nothing
            !("chi" in seen_names) || throw(ArgumentError(
                "$caller: compositional field name \"chi\" collides with exported particle chi"))
            length(swarm.chi) == np || throw(ArgumentError(
                "$caller: swarm.chi length ($(length(swarm.chi))) != $np"))
            chi_arr = Float64.(swarm.chi)
            all(isfinite, chi_arr) || throw(ArgumentError(
                "$caller: swarm.chi contains non-finite values"))
        end
        has_any_s = swarm.txx !== nothing || swarm.tyy !== nothing || swarm.txy !== nothing
        if has_any_s
            for rnm in ("txx", "tyy", "txy", "tau_II")
                !(rnm in seen_names) || throw(ArgumentError(
                    "$caller: compositional field name \"$rnm\" collides with exported particle stress \"$rnm\""))
            end
            (swarm.txx !== nothing && swarm.tyy !== nothing && swarm.txy !== nothing) ||
                throw(ArgumentError("$caller: swarm stress history must have all of txx, tyy, txy"))
            (length(swarm.txx) == np && length(swarm.tyy) == np && length(swarm.txy) == np) ||
                throw(ArgumentError("$caller: swarm stress history lengths must match $np"))
            txx = Float64.(swarm.txx)
            tyy = Float64.(swarm.tyy)
            txy = Float64.(swarm.txy)
            (all(isfinite, txx) && all(isfinite, tyy) && all(isfinite, txy)) ||
                throw(ArgumentError("$caller: swarm stress history contains non-finite values"))
            tau2 = Vector{Float64}(undef, np)
            @inbounds for i in 1:np
                a = txx[i]; b = tyy[i]; c = txy[i]
                tv = sqrt(max(a * a + b * b + a * b + c * c, 0.0))
                isfinite(tv) || throw(ArgumentError(
                    "$caller: derived tau_II is non-finite at particle $i"))
                tau2[i] = tv
            end
            stress_arrs = (txx=txx, tyy=tyy, txy=txy, tau2=tau2)
        end
    end
    return (np=np, pts=pts, conn=conn, offsets=offsets, comp=comp_arrs,
            lvls=lvls, chi=chi_arr, stress=stress_arrs)
end

"""
    export_vtu_tracers(path, swarm::TracerSwarm; encoding=:binary,
                       include_leaf_level=true, include_history=true) -> String

Write a VTK XML UnstructuredGrid (`.vtu`) point cloud (`VTK_VERTEX`, cell type
`1`) containing all particles of `swarm`, their `(x, y, 0.0)` positions, every
compositional field `swarm.names[k]`, optional owner leaf refinement level
`"leaf_level"`, and (when `include_history = true` and allocated on `swarm`)
particle-borne plastic weakening `"chi"` and Maxwell deviatoric stresses
`"txx"`, `"tyy"`, `"txy"`, and 3-D plane-strain second invariant `"tau_II"`.
Directly loadable alongside mesh `.vtu` files in ParaView.

Returns `String(path)`.
"""
function export_vtu_tracers(path::AbstractString, swarm::TracerSwarm;
                            encoding::Symbol=:binary,
                            include_leaf_level::Bool=true,
                            include_history::Bool=true)
    _vtk_check_encoding(encoding)
    pk = _pack_tracer_export(swarm, "export_vtu_tracers";
                             include_leaf_level=include_leaf_level,
                             include_history=include_history)
    np = pk.np
    types = fill(_VTK_VERTEX_TYPE, np)
    dir = dirname(abspath(path))
    isdir(dir) || mkpath(dir)
    open(path, "w") do io
        println(io, "<?xml version=\"1.0\" encoding=\"UTF-8\"?>")
        println(io, "<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\" header_type=\"UInt32\">")
        println(io, "  <UnstructuredGrid>")
        println(io, "    <Piece NumberOfPoints=\"$np\" NumberOfCells=\"$np\">")
        println(io, "      <PointData>")
        for (nm, arr) in pk.comp
            _vtk_write_data_array(io, nm, arr, encoding; ncomp=1)
        end
        if pk.lvls !== nothing
            _vtk_write_data_array(io, "leaf_level", pk.lvls, encoding; ncomp=1)
        end
        if pk.chi !== nothing
            _vtk_write_data_array(io, "chi", pk.chi, encoding; ncomp=1)
        end
        if pk.stress !== nothing
            _vtk_write_data_array(io, "txx", pk.stress.txx, encoding; ncomp=1)
            _vtk_write_data_array(io, "tyy", pk.stress.tyy, encoding; ncomp=1)
            _vtk_write_data_array(io, "txy", pk.stress.txy, encoding; ncomp=1)
            _vtk_write_data_array(io, "tau_II", pk.stress.tau2, encoding; ncomp=1)
        end
        println(io, "      </PointData>")
        println(io, "      <CellData/>")
        println(io, "      <Points>")
        _vtk_write_data_array(io, "Points", vec(pk.pts), encoding; ncomp=3)
        println(io, "      </Points>")
        println(io, "      <Cells>")
        _vtk_write_data_array(io, "connectivity", pk.conn, encoding; ncomp=1)
        _vtk_write_data_array(io, "offsets", pk.offsets, encoding; ncomp=1)
        _vtk_write_data_array(io, "types", types, encoding; ncomp=1)
        println(io, "      </Cells>")
        println(io, "    </Piece>")
        println(io, "  </UnstructuredGrid>")
        println(io, "</VTKFile>")
    end
    return String(path)
end

"""
    export_vtp_tracers(path, swarm::TracerSwarm; encoding=:binary,
                       include_leaf_level=true, include_history=true) -> String

Write a native VTK XML PolyData (`.vtp`) point cloud (`<Verts>`) for `swarm`,
including all compositional fields `swarm.names`, optional `"leaf_level"`, and
(when `include_history = true` and allocated on `swarm`) particle-borne plastic
weakening `"chi"` and deviatoric Maxwell stresses `"txx"`, `"tyy"`, `"txy"`,
and `"tau_II"`.

Returns `String(path)`.
"""
function export_vtp_tracers(path::AbstractString, swarm::TracerSwarm;
                            encoding::Symbol=:binary,
                            include_leaf_level::Bool=true,
                            include_history::Bool=true)
    _vtk_check_encoding(encoding)
    pk = _pack_tracer_export(swarm, "export_vtp_tracers";
                             include_leaf_level=include_leaf_level,
                             include_history=include_history)
    np = pk.np
    dir = dirname(abspath(path))
    isdir(dir) || mkpath(dir)
    open(path, "w") do io
        println(io, "<?xml version=\"1.0\" encoding=\"UTF-8\"?>")
        println(io, "<VTKFile type=\"PolyData\" version=\"0.1\" byte_order=\"LittleEndian\" header_type=\"UInt32\">")
        println(io, "  <PolyData>")
        println(io, "    <Piece NumberOfPoints=\"$np\" NumberOfVerts=\"$np\" NumberOfLines=\"0\" NumberOfStrips=\"0\" NumberOfPolys=\"0\">")
        println(io, "      <PointData>")
        for (nm, arr) in pk.comp
            _vtk_write_data_array(io, nm, arr, encoding; ncomp=1)
        end
        if pk.lvls !== nothing
            _vtk_write_data_array(io, "leaf_level", pk.lvls, encoding; ncomp=1)
        end
        if pk.chi !== nothing
            _vtk_write_data_array(io, "chi", pk.chi, encoding; ncomp=1)
        end
        if pk.stress !== nothing
            _vtk_write_data_array(io, "txx", pk.stress.txx, encoding; ncomp=1)
            _vtk_write_data_array(io, "tyy", pk.stress.tyy, encoding; ncomp=1)
            _vtk_write_data_array(io, "txy", pk.stress.txy, encoding; ncomp=1)
            _vtk_write_data_array(io, "tau_II", pk.stress.tau2, encoding; ncomp=1)
        end
        println(io, "      </PointData>")
        println(io, "      <CellData/>")
        println(io, "      <Points>")
        _vtk_write_data_array(io, "Points", vec(pk.pts), encoding; ncomp=3)
        println(io, "      </Points>")
        println(io, "      <Verts>")
        _vtk_write_data_array(io, "connectivity", pk.conn, encoding; ncomp=1)
        _vtk_write_data_array(io, "offsets", pk.offsets, encoding; ncomp=1)
        println(io, "      </Verts>")
        println(io, "    </Piece>")
        println(io, "  </PolyData>")
        println(io, "</VTKFile>")
    end
    return String(path)
end

"""
    export_vtp_surface(path, x, y; fields=nothing, closed=false,
                       encoding=:binary) -> String
    export_vtp_surface(path, sq::SemQuad, wall=:top; fields=nothing,
                       encoding=:binary) -> String

Write a 1-D VTK XML PolyData (`.vtp`) `<Lines>` boundary profile for surface
geodynamic diagnostics (CBF dynamic topography, gravity/geoid anomalies,
free-surface elevation, or plate kinematics).

- Explicit `(x, y)` form writes a polyline connecting `(x[1], y[1], 0)` through
  `(x[end], y[end], 0)` (wrapping `(n -> 1)` when `closed = true`) with all
  length-`n` finite scalar fields in `fields`.
- `SemQuad` form extracts all unique nodes along `wall` (`:top` or `:bottom`),
  orders them monotonically along the surface (automatically setting
  `closed = true` on periodic `PolarAnnulus` rings), and maps any `sq.N`-length
  (or wall-length) scalar arrays in `fields` onto the ordered boundary curve.

Returns `String(path)`.
"""
function export_vtp_surface(path::AbstractString,
                            x::AbstractVector{<:Real},
                            y::AbstractVector{<:Real};
                            fields=nothing,
                            closed::Bool=false,
                            encoding::Symbol=:binary)
    _vtk_check_encoding(encoding)
    npts = length(x)
    length(y) == npts || throw(ArgumentError(
        "export_vtp_surface: length(y) ($(length(y))) != length(x) ($npts)"))
    npts >= 2 || throw(ArgumentError(
        "export_vtp_surface: requires at least 2 boundary points (got $npts)"))
    pts = Matrix{Float64}(undef, 3, npts)
    @inbounds for i in 1:npts
        xi = Float64(x[i]); yi = Float64(y[i])
        (isfinite(xi) && isfinite(yi)) || throw(ArgumentError(
            "export_vtp_surface: non-finite coordinate at point $i"))
        pts[1, i] = xi
        pts[2, i] = yi
        pts[3, i] = 0.0
    end
    pt_scalars = Pair{String,Vector{Float64}}[]
    for (name, vec) in _normalize_named_collection(fields, "fields")
        isempty(name) && throw(ArgumentError("export_vtp_surface: field name must be non-empty"))
        vec isa AbstractVector{<:Real} || throw(ArgumentError(
            "export_vtp_surface: field \"$name\" must be an AbstractVector{<:Real}"))
        length(vec) == npts || throw(ArgumentError(
            "export_vtp_surface: field \"$name\" has length $(length(vec)), expected $npts"))
        arr = Float64.(vec)
        all(isfinite, arr) || throw(ArgumentError(
            "export_vtp_surface: field \"$name\" contains non-finite values"))
        push!(pt_scalars, name => arr)
    end
    nlines = closed ? npts : (npts - 1)
    conn = Vector{Int32}(undef, 2 * nlines)
    offsets = Vector{Int32}(undef, nlines)
    @inbounds for e in 1:(npts - 1)
        conn[2 * e - 1] = Int32(e - 1)
        conn[2 * e] = Int32(e)
        offsets[e] = Int32(2 * e)
    end
    if closed
        conn[2 * npts - 1] = Int32(npts - 1)
        conn[2 * npts] = Int32(0)
        offsets[npts] = Int32(2 * npts)
    end
    dir = dirname(abspath(path))
    isdir(dir) || mkpath(dir)
    open(path, "w") do io
        println(io, "<?xml version=\"1.0\" encoding=\"UTF-8\"?>")
        println(io, "<VTKFile type=\"PolyData\" version=\"0.1\" byte_order=\"LittleEndian\" header_type=\"UInt32\">")
        println(io, "  <PolyData>")
        println(io, "    <Piece NumberOfPoints=\"$npts\" NumberOfVerts=\"0\" NumberOfLines=\"$nlines\" NumberOfStrips=\"0\" NumberOfPolys=\"0\">")
        println(io, "      <PointData>")
        for (name, arr) in pt_scalars
            _vtk_write_data_array(io, name, arr, encoding; ncomp=1)
        end
        println(io, "      </PointData>")
        println(io, "      <CellData/>")
        println(io, "      <Points>")
        _vtk_write_data_array(io, "Points", vec(pts), encoding; ncomp=3)
        println(io, "      </Points>")
        println(io, "      <Lines>")
        _vtk_write_data_array(io, "connectivity", conn, encoding; ncomp=1)
        _vtk_write_data_array(io, "offsets", offsets, encoding; ncomp=1)
        println(io, "      </Lines>")
        println(io, "    </Piece>")
        println(io, "  </PolyData>")
        println(io, "</VTKFile>")
    end
    return String(path)
end

function export_vtp_surface(path::AbstractString, sq::SemQuad,
                            wall::Symbol=:top; fields=nothing,
                            encoding::Symbol=:binary)
    wall in (:top, :bottom) || throw(ArgumentError(
        "export_vtp_surface: wall must be :top or :bottom (got :$wall)"))
    g = sq.geom
    n = sq.p + 1
    sideb, sidet = nu_wall_sides(g)
    side = wall === :top ? sidet : sideb
    seen = Set{Int}()
    gids = Int[]
    s_ord = Float64[]
    for lf in sq.leaves
        on_w = if g isa CartesianBox
            wall === :top ? (lf[3] == sq.ny0 * (1 << lf[1]) - 1) : (lf[3] == 0)
        else
            _on_logical_wall(lf, side, sq)
        end
        on_w || continue
        ids = sq.elem[lf]
        for ii in 1:n
            gid = if g isa CartesianBox
                row = wall === :top ? n : 1
                ids[(row - 1) * n + ii]
            else
                _logical_wall_node(ids, n, side, ii)
            end
            gid in seen && continue
            push!(seen, gid)
            push!(gids, gid)
            xw, yw = sq.coords[gid]
            sv = if g isa PolarAnnulus || g isa FreeSurfaceAnnulus
                phi = atan(yw, xw)
                phi < 0.0 && (phi += 2.0 * pi)
                phi
            elseif g isa AxisymmetricShell
                atan(yw, max(xw, 0.0))
            else
                xw
            end
            push!(s_ord, sv)
        end
    end
    perm = sortperm(s_ord)
    gids = gids[perm]
    xw = Float64[sq.coords[gid][1] for gid in gids]
    yw = Float64[sq.coords[gid][2] for gid in gids]
    npts = length(gids)
    mapped_fields = Dict{String,Vector{Float64}}()
    if fields !== nothing
        for (name, vec) in _normalize_named_collection(fields, "fields")
            vec isa AbstractVector{<:Real} || throw(ArgumentError(
                "export_vtp_surface: field \"$name\" must be an AbstractVector{<:Real}"))
            if length(vec) == sq.N
                mapped_fields[name] = Float64[Float64(vec[gid]) for gid in gids]
            elseif length(vec) == npts
                mapped_fields[name] = Float64.(vec)
            else
                throw(ArgumentError(
                    "export_vtp_surface: field \"$name\" length ($(length(vec))) must equal sq.N ($(sq.N)) or wall node count ($npts)"))
            end
        end
    end
    if _geom_periodic_x(g) && !isempty(xw)
        push!(xw, sq.Lx)
        push!(yw, yw[1])
        for arr in values(mapped_fields)
            push!(arr, arr[1])
        end
    end
    return export_vtp_surface(path, xw, yw;
                              fields=(isempty(mapped_fields) ? nothing : mapped_fields),
                              closed=_geom_periodic_y(g),
                              encoding=encoding)
end

"""
    export_pvd(path, entries) -> String

Write a ParaView Collection (`.pvd`) XML file referencing a sequence of
`(timestep, filepath)` tuples (for `.vtu` mesh or tracer time series). File
paths are stored verbatim (use paths relative to `dirname(path)` for portable
archives). Validates that every timestep is finite and every file path is
non-empty.

Returns `String(path)`.
"""
function export_pvd(path::AbstractString, entries::AbstractVector)
    # Validate and serialize all entries in memory before touching disk (`V5-P2-07`),
    # then write atomically via a same-directory temp file so invalid input or I/O
    # failure never leaves a truncated XML file behind.
    buf = IOBuffer()
    println(buf, "<?xml version=\"1.0\" encoding=\"UTF-8\"?>")
    println(buf, "<VTKFile type=\"Collection\" version=\"0.1\" byte_order=\"LittleEndian\">")
    println(buf, "  <Collection>")
    for entry in entries
        (entry isa Tuple && length(entry) == 2) || throw(ArgumentError(
            "export_pvd entries must be (timestep, filepath) 2-tuples"))
        t_val = Float64(entry[1])
        fpath = String(entry[2])
        isfinite(t_val) || throw(ArgumentError("export_pvd timestep must be finite (got $t_val)"))
        isempty(fpath) && throw(ArgumentError("export_pvd filepath must be non-empty"))
        fpath_posix = replace(fpath, '\\' => '/')
        println(buf, "    <DataSet timestep=\"", t_val, "\" group=\"\" part=\"0\" file=\"",
                _xml_escape(fpath_posix), "\"/>")
    end
    println(buf, "  </Collection>")
    println(buf, "</VTKFile>")
    xml_bytes = take!(buf)
    dir = dirname(abspath(path))
    isdir(dir) || mkpath(dir)
    tmp_path, tmp_io = mktemp(dir)
    try
        write(tmp_io, xml_bytes)
        close(tmp_io)
        mv(tmp_path, path; force=true)
    catch
        try; close(tmp_io); catch; end
        isfile(tmp_path) && rm(tmp_path; force=true)
        rethrow()
    end
    return String(path)
end
