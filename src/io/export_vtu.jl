"""
    export_vtu(path, sq::SemQuad; fields=nothing, vectors=nothing,
               cell_fields=nothing, p_field=nothing, sp=nothing,
               mode=:auto, encoding=:binary, include_leaf_level=true) -> String

Write a standard VTK XML UnstructuredGrid (`.vtu`) file for the spectral-element
space `sq` (box or mapped geometry, including curved `PolarAnnulus` rings and
2:1-balanced AMR meshes), directly loadable in ParaView, VisIt, and PyVista.

- `mode = :auto` (default) uses exact 9-node `VTK_BIQUADRATIC_QUAD` (cell type
  `28`) when `sq.p == 2`, and `p x p` bilinear `VTK_QUAD` (cell type `9`)
  sub-cells when `sq.p != 2`. Pass `mode = :subquad` explicitly to force
  bilinear sub-cells at `p == 2`, or `mode = :biquadratic` (requires `p == 2`).
- `fields`: mapping (`Dict`, `NamedTuple`, or vector of pairs) of nodal scalar
  names to vectors of length `sq.N`.
- `vectors`: mapping of nodal vector names to 2-tuples `(vx, vy)` of length
  `sq.N`; written as 3-component VTK vectors `(vx, vy, 0.0)`.
- `p_field` & `sp`: optional Taylor-Hood pressure vector on `sp::SemQuad`,
  interpolated onto the nodes of `sq` by exact leaf-local Lagrange interpolation
  and written as PointData `"p"`.
- `cell_fields`: mapping of per-leaf (length `length(sq.leaves)`) or per-cell
  arrays written as CellData; `"leaf_level"` (`Int32`) is included automatically
  when `include_leaf_level = true`.
- `encoding = :binary` (default, inline base64 with `UInt32` header -- 100% valid
  XML) or `:ascii`.

Returns `String(path)`.
"""
function export_vtu(path::AbstractString, sq::SemQuad;
                    fields=nothing, vectors=nothing, cell_fields=nothing,
                    p_field=nothing, sp::Union{Nothing,SemQuad,SemDGP}=nothing,
                    mode::Symbol=:auto, encoding::Symbol=:binary,
                    include_leaf_level::Bool=true)
    resolved_mode = _vtk_resolve_mode(sq.p, mode)
    _vtk_check_encoding(encoding)
    conn, leaf_of_cell, leaf_level, cell_type_code, _ =
        _vtk_build_connectivity(sq, resolved_mode)
    pt_scalars, pt_vectors, cl_scalars = _collect_export_fields(
        sq, leaf_of_cell, leaf_level;
        fields=fields, vectors=vectors, cell_fields=cell_fields,
        p_field=p_field, sp=sp, include_leaf_level=include_leaf_level)

    pts, conn, pt_scalars, pt_vectors = _vtk_points_and_unwrap(
        sq, resolved_mode, conn, pt_scalars, pt_vectors)
    N = size(pts, 2)
    npc, ncells = size(conn)
    offsets = Vector{Int32}(undef, ncells)
    types = fill(cell_type_code, ncells)
    @inbounds for c in 1:ncells
        offsets[c] = Int32(c * npc)
    end

    dir = dirname(abspath(path))
    isdir(dir) || mkpath(dir)
    open(path, "w") do io
        println(io, "<?xml version=\"1.0\" encoding=\"UTF-8\"?>")
        println(io, "<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\" header_type=\"UInt32\">")
        println(io, "  <UnstructuredGrid>")
        println(io, "    <Piece NumberOfPoints=\"$N\" NumberOfCells=\"$ncells\">")
        println(io, "      <PointData>")
        for (name, arr) in pt_scalars
            _vtk_write_data_array(io, name, arr, encoding; ncomp=1)
        end
        for (name, mat) in pt_vectors
            _vtk_write_data_array(io, name, vec(mat), encoding; ncomp=3)
        end
        println(io, "      </PointData>")
        println(io, "      <CellData>")
        for (name, arr) in cl_scalars
            _vtk_write_data_array(io, name, arr, encoding; ncomp=1)
        end
        println(io, "      </CellData>")
        println(io, "      <Points>")
        _vtk_write_data_array(io, "Points", vec(pts), encoding; ncomp=3)
        println(io, "      </Points>")
        println(io, "      <Cells>")
        _vtk_write_data_array(io, "connectivity", vec(conn), encoding; ncomp=1)
        _vtk_write_data_array(io, "offsets", offsets, encoding; ncomp=1)
        _vtk_write_data_array(io, "types", types, encoding; ncomp=1)
        println(io, "      </Cells>")
        println(io, "    </Piece>")
        println(io, "  </UnstructuredGrid>")
        println(io, "</VTKFile>")
    end
    return String(path)
end

"""
    export_vtu_dg(path, sq::SemQuad, dg; fields=nothing, vectors=nothing,
                  cell_fields=nothing, p_field=nothing, sp=nothing,
                  mode=:auto, encoding=:binary,
                  include_leaf_level=true) -> String

Write a discontinuous per-leaf VTK XML UnstructuredGrid (`.vtu`) preserving
exact inter-element jumps of one or more [`DGField`](@ref)s (`dg` may be a
single `DGField` or a vector of `DGField`s).

Each quadtree leaf receives its own duplicated `(p+1)^2` GLL nodes so sharp
discontinuous interfaces render without nodal averaging in ParaView/VisIt.
Optional continuous `fields`, `vectors`, `p_field`/`sp`, and `cell_fields`
are expanded cleanly onto the same discontinuous leaf grid.

Returns `String(path)`.
"""
function export_vtu_dg(path::AbstractString, sq::SemQuad,
                       dg::Union{DGField,AbstractVector{DGField}};
                       fields=nothing, vectors=nothing, cell_fields=nothing,
                       p_field=nothing, sp::Union{Nothing,SemQuad,SemDGP}=nothing,
                       mode::Symbol=:auto, encoding::Symbol=:binary,
                       include_leaf_level::Bool=true)
    dg_list = dg isa DGField ? DGField[dg] : collect(DGField, dg)
    isempty(dg_list) && throw(ArgumentError("export_vtu_dg: dg must be non-empty"))
    resolved_mode = _vtk_resolve_mode(sq.p, mode)
    _vtk_check_encoding(encoding)

    p = sq.p
    n = p + 1
    nv = n * n
    nleaves = length(sq.leaves)
    N_dg = nleaves * nv

    # Validate DG fields & unique names
    dg_names = Set{String}()
    for f in dg_list
        f.p == p || throw(ArgumentError(
            "export_vtu_dg: DGField \"$(f.name)\" has p=$(f.p), expected sq.p=$p"))
        length(f.leaves) == nleaves || throw(ArgumentError(
            "export_vtu_dg: DGField \"$(f.name)\" has $(length(f.leaves)) leaves, expected $nleaves"))
        isempty(f.name) && throw(ArgumentError("export_vtu_dg: DGField name must be non-empty"))
        !(f.name in dg_names) || throw(ArgumentError(
            "export_vtu_dg: duplicate DGField name \"$(f.name)\""))
        all(isfinite, f.vals) || throw(ArgumentError(
            "export_vtu_dg: DGField \"$(f.name)\" contains non-finite values"))
        push!(dg_names, f.name)
    end

    # Build discontinuous node coordinates and connectivity
    pts = Matrix{Float64}(undef, 3, N_dg)
    is_per_x = _geom_periodic_x(sq.geom)
    Lx_dg = sq.Lx
    if resolved_mode === :biquadratic
        npc = 9
        ncells = nleaves
        conn = Matrix{Int32}(undef, npc, ncells)
        leaf_of_cell = Vector{Int}(undef, ncells)
        leaf_level = Vector{Int32}(undef, ncells)
        cell_type_code = _VTK_BIQUADRATIC_QUAD_TYPE
        @inbounds for (li, lf) in enumerate(sq.leaves)
            ids = sq.elem[lf]
            base = (li - 1) * nv
            on_r = is_per_x && (lf[2] == sq.nx0 * (1 << lf[1]) - 1)
            for j in 1:n, i in 1:n
                k = (j - 1) * n + i
                x, y = sq.coords[ids[k]]
                pts[1, base + k] = (on_r && i == n) ? Lx_dg : x
                pts[2, base + k] = y
                pts[3, base + k] = 0.0
            end
            for k in 1:9
                conn[k, li] = Int32(base + _BIQUAD_PERM[k] - 1)
            end
            leaf_of_cell[li] = li
            leaf_level[li] = Int32(lf[1])
        end
    else
        npc = 4
        ncells = nleaves * p * p
        conn = Matrix{Int32}(undef, npc, ncells)
        leaf_of_cell = Vector{Int}(undef, ncells)
        leaf_level = Vector{Int32}(undef, ncells)
        cell_type_code = _VTK_QUAD_TYPE
        c = 0
        @inbounds for (li, lf) in enumerate(sq.leaves)
            ids = sq.elem[lf]
            base = (li - 1) * nv
            lvl = Int32(lf[1])
            on_r = is_per_x && (lf[2] == sq.nx0 * (1 << lf[1]) - 1)
            for j in 1:n, i in 1:n
                k = (j - 1) * n + i
                x, y = sq.coords[ids[k]]
                pts[1, base + k] = (on_r && i == n) ? Lx_dg : x
                pts[2, base + k] = y
                pts[3, base + k] = 0.0
            end
            for j in 1:p, i in 1:p
                c += 1
                conn[1, c] = Int32(base + (j - 1) * n + i - 1)
                conn[2, c] = Int32(base + (j - 1) * n + (i + 1) - 1)
                conn[3, c] = Int32(base + j * n + (i + 1) - 1)
                conn[4, c] = Int32(base + j * n + i - 1)
                leaf_of_cell[c] = li
                leaf_level[c] = lvl
            end
        end
    end

    # Collect optional continuous fields / vectors / cell_fields and expand onto N_dg
    pt_cont, vec_cont, cl_scalars = _collect_export_fields(
        sq, leaf_of_cell, leaf_level;
        fields=fields, vectors=vectors, cell_fields=cell_fields,
        p_field=p_field, sp=sp, include_leaf_level=include_leaf_level)

    pt_scalars = Pair{String,Vector{Float64}}[]
    for f in dg_list
        arr = Vector{Float64}(undef, N_dg)
        @inbounds for (li, lf) in enumerate(sq.leaves)
            fi = get(f.leaf_index, lf, 0)
            fi > 0 || throw(ArgumentError(
                "export_vtu_dg: leaf $lf missing from DGField \"$(f.name)\""))
            base = (li - 1) * nv
            for k in 1:nv
                arr[base + k] = f.vals[k, fi]
            end
        end
        push!(pt_scalars, f.name => arr)
    end
    for (name, arr_cg) in pt_cont
        !(name in dg_names) || throw(ArgumentError(
            "export_vtu_dg: field name \"$name\" collides with a DGField name"))
        arr_dg = Vector{Float64}(undef, N_dg)
        @inbounds for (li, lf) in enumerate(sq.leaves)
            ids = sq.elem[lf]
            base = (li - 1) * nv
            for k in 1:nv
                arr_dg[base + k] = arr_cg[ids[k]]
            end
        end
        push!(pt_scalars, name => arr_dg)
    end
    sort!(pt_scalars; by=first)

    pt_vectors = Pair{String,Matrix{Float64}}[]
    for (name, mat_cg) in vec_cont
        !(name in dg_names) || throw(ArgumentError(
            "export_vtu_dg: vector field name \"$name\" collides with a DGField name"))
        mat_dg = Matrix{Float64}(undef, 3, N_dg)
        @inbounds for (li, lf) in enumerate(sq.leaves)
            ids = sq.elem[lf]
            base = (li - 1) * nv
            for k in 1:nv
                gid = ids[k]
                mat_dg[1, base + k] = mat_cg[1, gid]
                mat_dg[2, base + k] = mat_cg[2, gid]
                mat_dg[3, base + k] = mat_cg[3, gid]
            end
        end
        push!(pt_vectors, name => mat_dg)
    end

    offsets = Vector{Int32}(undef, ncells)
    types = fill(cell_type_code, ncells)
    @inbounds for c in 1:ncells
        offsets[c] = Int32(c * npc)
    end

    dir = dirname(abspath(path))
    isdir(dir) || mkpath(dir)
    open(path, "w") do io
        println(io, "<?xml version=\"1.0\" encoding=\"UTF-8\"?>")
        println(io, "<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\" header_type=\"UInt32\">")
        println(io, "  <UnstructuredGrid>")
        println(io, "    <Piece NumberOfPoints=\"$N_dg\" NumberOfCells=\"$ncells\">")
        println(io, "      <PointData>")
        for (name, arr) in pt_scalars
            _vtk_write_data_array(io, name, arr, encoding; ncomp=1)
        end
        for (name, mat) in pt_vectors
            _vtk_write_data_array(io, name, vec(mat), encoding; ncomp=3)
        end
        println(io, "      </PointData>")
        println(io, "      <CellData>")
        for (name, arr) in cl_scalars
            _vtk_write_data_array(io, name, arr, encoding; ncomp=1)
        end
        println(io, "      </CellData>")
        println(io, "      <Points>")
        _vtk_write_data_array(io, "Points", vec(pts), encoding; ncomp=3)
        println(io, "      </Points>")
        println(io, "      <Cells>")
        _vtk_write_data_array(io, "connectivity", vec(conn), encoding; ncomp=1)
        _vtk_write_data_array(io, "offsets", offsets, encoding; ncomp=1)
        _vtk_write_data_array(io, "types", types, encoding; ncomp=1)
        println(io, "      </Cells>")
        println(io, "    </Piece>")
        println(io, "  </UnstructuredGrid>")
        println(io, "</VTKFile>")
    end
    return String(path)
end

"""
    geodynamic_export_fields(seis; prefix="") -> Dict{String,Vector{Float64}}

Convert the diagnostic result of [`semquad_seismic_velocities`](@ref) into a
VTK-ready dictionary of finite nodal scalar arrays (`T_K`, `P_Pa`, `rho`,
`alpha`, `cp`, plus `vp`, `vs`, `dvp_pct`, `dvs_pct` whenever present and
finite).  Optional seismic arrays filled with `NaN` (when a `ThermoTable`
omits `vp`/`vs` columns) are skipped cleanly instead of triggering VTU finite
guards.
"""
function geodynamic_export_fields(seis; prefix::AbstractString="")
    out = Dict{String,Vector{Float64}}()
    p = String(prefix)
    for k in (:T_K, :P_Pa, :rho, :alpha, :cp, :vp, :vs, :dvp_pct, :dvs_pct)
        hasproperty(seis, k) || continue
        v = getproperty(seis, k)
        v isa AbstractVector{<:Real} || continue
        arr = Float64.(v)
        all(isfinite, arr) || continue
        out[p * String(k)] = arr
    end
    return out
end

"""
    export_vtu_geodynamics(path, sq::SemQuad; seismic=nothing, fields=nothing,
                           vectors=nothing, cell_fields=nothing, p_field=nothing,
                           sp=nothing, mode=:auto, encoding=:binary,
                           include_leaf_level=true) -> String

Convenience wrapper around [`export_vtu`](@ref) that merges NaN-filtered
thermodynamic and seismic fields from [`geodynamic_export_fields`](@ref)
(e.g. `semquad_seismic_velocities(...)`) with any additional user `fields`,
`vectors`, pressure `p_field`/`sp`, and `cell_fields`.

Returns `String(path)`.
"""
function export_vtu_geodynamics(path::AbstractString, sq::SemQuad;
                                seismic=nothing, fields=nothing,
                                vectors=nothing, cell_fields=nothing,
                                p_field=nothing, sp::Union{Nothing,SemQuad,SemDGP}=nothing,
                                mode::Symbol=:auto, encoding::Symbol=:binary,
                                include_leaf_level::Bool=true)
    merged = Dict{String,Vector{Float64}}()
    if seismic !== nothing
        for (k, v) in geodynamic_export_fields(seismic)
            merged[k] = v
        end
    end
    if fields !== nothing
        for (k, v) in _normalize_named_collection(fields, "fields")
            haskey(merged, k) && throw(ArgumentError(
                "export_vtu_geodynamics: field \"$k\" provided in both `seismic` and `fields`"))
            merged[k] = Float64.(v)
        end
    end
    return export_vtu(path, sq;
                      fields=(isempty(merged) ? nothing : merged),
                      vectors=vectors, cell_fields=cell_fields,
                      p_field=p_field, sp=sp, mode=mode,
                      encoding=encoding,
                      include_leaf_level=include_leaf_level)
end
