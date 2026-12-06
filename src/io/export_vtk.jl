# Standard VTK XML (.vtu / .pvd) and HDF5+XDMF (.h5 / .xdmf) visualisation
# export for QuaST spectral-element meshes and Lagrangian PIC tracer swarms.
#
# Element topology conventions:
#   - mode = :biquadratic (p == 2 only): VTK_BIQUADRATIC_QUAD (cell type 28) /
#     XDMF Quadrilateral_9.  QuaST stores the 9 nodes of a Q_2 leaf in
#     lexicographic (i, j) order k = (j - 1)*3 + i:
#         7 -- 8 -- 9   (eta = +1)
#         4 -- 5 -- 6   (eta =  0)
#         1 -- 2 -- 3   (eta = -1)
#     The VTK / XDMF 9-node order (0-based) is 4 CCW corners, 4 CCW edge
#     midpoints, and the centre:
#         [1, 3, 9, 7, 2, 6, 8, 4, 5] .- 1
#     Every QuaST geometry (CartesianBox, AffineBox with det A > 0, CurvedBox
#     with |a| < 1, and PolarAnnulus with R1 > R0, Phi > 0) has strictly
#     positive det J, so this ordering is strictly counter-clockwise.
#   - mode = :subquad (any p >= 2): splits each leaf into p*p bilinear VTK_QUAD
#     (cell type 9) / XDMF Quadrilateral sub-cells connecting adjacent GLL
#     nodes, preserving every GLL node and exact nodal value at arbitrary p.
#
# HDF5/XDMF storage order:
#   HDF5.jl writes Julia column-major Matrix{T} of size (rows, cols) as a
#   C-order (row-major) HDF5 dataspace of shape (cols, rows).  Multi-component
#   arrays (points (3, N), vectors (3, N), connectivity (npc, ncells)) are
#   therefore written transposed from Julia so XDMF/ParaView/h5py see exact
#   C-order shapes (N, 3) and (ncells, npc).

const _VTK_VERTEX_TYPE = UInt8(1)
const _VTK_QUAD_TYPE = UInt8(9)
const _VTK_BIQUADRATIC_QUAD_TYPE = UInt8(28)
const _BIQUAD_PERM = (1, 3, 9, 7, 2, 6, 8, 4, 5)

# Escape XML special characters for safe attribute / element text output.
function _xml_escape(s::AbstractString)
    out = IOBuffer()
    for c in s
        if c == '&'
            write(out, "&amp;")
        elseif c == '<'
            write(out, "&lt;")
        elseif c == '>'
            write(out, "&gt;")
        elseif c == '"'
            write(out, "&quot;")
        elseif c == '\''
            write(out, "&apos;")
        else
            write(out, c)
        end
    end
    return String(take!(out))
end

# Resolve cell mode (:auto -> :biquadratic for p == 2, :subquad otherwise).
function _vtk_resolve_mode(p::Int, mode::Symbol)
    if mode === :auto
        return p == 2 ? :biquadratic : :subquad
    elseif mode === :biquadratic
        p == 2 || throw(ArgumentError(
            "mode=:biquadratic requires polynomial degree p == 2 (got p=$p); " *
            "use mode=:subquad or mode=:auto for p != 2"))
        return :biquadratic
    elseif mode === :subquad
        p >= 1 || throw(ArgumentError("polynomial degree p must be >= 1 (got $p)"))
        return :subquad
    else
        throw(ArgumentError("mode must be :auto, :biquadratic, or :subquad (got :$mode)"))
    end
end

# Validate encoding choice for VTU writers.
function _vtk_check_encoding(encoding::Symbol)
    encoding in (:binary, :ascii) ||
        throw(ArgumentError("encoding must be :binary or :ascii (got :$encoding)"))
    return encoding
end

# Interpolate a Taylor-Hood pressure field `pv` on `sp` (degree p_p) onto the
# velocity/temperature GLL nodes of `sq` (degree p_u) via exact leaf-local
# tensor-product Lagrange interpolation.
function _interp_pressure_to_su(pv::AbstractVector{<:Real}, sp::SemQuad, sq::SemQuad)
    length(pv) == sp.N || throw(ArgumentError(
        "pressure vector length ($(length(pv))) must equal sp.N ($(sp.N))"))
    length(sp.leaves) == length(sq.leaves) || throw(ArgumentError(
        "pressure space sp and scalar space sq have different leaf counts " *
        "($(length(sp.leaves)) vs $(length(sq.leaves)))"))
    np = sp.p + 1
    nu = sq.p + 1
    rule_p = gll_rule_cached(sp.p)
    L = Matrix{Float64}(undef, nu, np)
    for a in 1:nu
        vals, _ = lagrange_eval(rule_p, sq.xi[a])
        for b in 1:np
            L[a, b] = vals[b]
        end
    end
    acc = zeros(Float64, sq.N)
    cnt = zeros(Int, sq.N)
    ploc = Matrix{Float64}(undef, np, np)
    tmp = Matrix{Float64}(undef, nu, np)
    for lf in sq.leaves
        pids = get(sp.elem, lf, nothing)
        pids === nothing && throw(ArgumentError(
            "leaf $lf present in sq is missing from pressure space sp"))
        uids = sq.elem[lf]
        for j in 1:np, i in 1:np
            ploc[i, j] = Float64(pv[(pids[(j - 1) * np + i])])
        end
        # tmp[a, j] = sum_i L[a, i] * ploc[i, j]
        mul!(tmp, L, ploc)
        for b in 1:nu, a in 1:nu
            s = 0.0
            for j in 1:np
                s += tmp[a, j] * L[b, j]
            end
            gid = uids[(b - 1) * nu + a]
            acc[gid] += s
            cnt[gid] += 1
        end
    end
    out = Vector{Float64}(undef, sq.N)
    for g in 1:sq.N
        out[g] = cnt[g] > 0 ? acc[g] / cnt[g] : 0.0
    end
    return out
end

function _interp_pressure_to_su(pv::AbstractVector{<:Real}, sp::SemDGP, sq::SemQuad)
    length(pv) == sp.N || throw(ArgumentError(
        "pressure vector length ($(length(pv))) must equal sp.N ($(sp.N))"))
    length(sp.leaves) == length(sq.leaves) || throw(ArgumentError(
        "pressure space sp and scalar space sq have different leaf counts " *
        "($(length(sp.leaves)) vs $(length(sq.leaves)))"))
    nu = sq.p + 1
    acc = zeros(Float64, sq.N)
    cnt = zeros(Int, sq.N)
    vals = Vector{Float64}(undef, sp.nloc)
    for lf in sq.leaves
        li = get(sp.leaf_index, lf, 0)
        li == 0 && throw(ArgumentError(
            "leaf $lf present in sq is missing from pressure space sp"))
        uids = sq.elem[lf]
        for k in 1:(nu * nu)
            gid = uids[k]
            xg, yg = sq.coords[gid]
            acc[gid] += _dgp_eval_leaf(sp, pv, li, xg, yg, vals)
            cnt[gid] += 1
        end
    end
    out = Vector{Float64}(undef, sq.N)
    @inbounds for g in 1:sq.N
        out[g] = cnt[g] > 0 ? acc[g] / cnt[g] : 0.0
    end
    return out
end

# Build 0-based cell connectivity matrix (npc x ncells, Int32), per-cell leaf
# index map (length ncells), and per-cell VTK type code.
function _vtk_build_connectivity(sq::SemQuad, resolved_mode::Symbol)
    nleaves = length(sq.leaves)
    p = sq.p
    n = p + 1
    if resolved_mode === :biquadratic
        npc = 9
        ncells = nleaves
        conn = Matrix{Int32}(undef, npc, ncells)
        leaf_of_cell = Vector{Int}(undef, ncells)
        leaf_level = Vector{Int32}(undef, ncells)
        @inbounds for (li, lf) in enumerate(sq.leaves)
            ids = sq.elem[lf]
            for k in 1:9
                conn[k, li] = Int32(ids[_BIQUAD_PERM[k]] - 1)
            end
            leaf_of_cell[li] = li
            leaf_level[li] = Int32(lf[1])
        end
        return conn, leaf_of_cell, leaf_level, _VTK_BIQUADRATIC_QUAD_TYPE, "Quadrilateral_9"
    else
        npc = 4
        ncells = nleaves * p * p
        conn = Matrix{Int32}(undef, npc, ncells)
        leaf_of_cell = Vector{Int}(undef, ncells)
        leaf_level = Vector{Int32}(undef, ncells)
        c = 0
        @inbounds for (li, lf) in enumerate(sq.leaves)
            ids = sq.elem[lf]
            lvl = Int32(lf[1])
            for j in 1:p, i in 1:p
                c += 1
                conn[1, c] = Int32(ids[(j - 1) * n + i] - 1)
                conn[2, c] = Int32(ids[(j - 1) * n + (i + 1)] - 1)
                conn[3, c] = Int32(ids[j * n + (i + 1)] - 1)
                conn[4, c] = Int32(ids[j * n + i] - 1)
                leaf_of_cell[c] = li
                leaf_level[c] = lvl
            end
        end
        return conn, leaf_of_cell, leaf_level, _VTK_QUAD_TYPE, "Quadrilateral"
    end
end

# Normalize a field collection (Dict, NamedTuple, Vector{Pair}, etc.) into a
# deterministically sorted Vector{Pair{String, Any}}.
function _normalize_named_collection(col, label::String)
    col === nothing && return Pair{String,Any}[]
    out = Pair{String,Any}[]
    if col isa NamedTuple
        for k in keys(col)
            push!(out, String(k) => getproperty(col, k))
        end
    else
        for (k, v) in col
            push!(out, String(k) => v)
        end
    end
    sort!(out; by=first)
    # Check duplicate names after String conversion
    for i in 2:length(out)
        out[i][1] == out[i - 1][1] &&
            throw(ArgumentError("$label contains duplicate field name \"$(out[i][1])\""))
    end
    return out
end

# Validate and collect all point scalars, point vectors, and cell scalars.
function _collect_export_fields(sq::SemQuad, leaf_of_cell::Vector{Int},
                                leaf_level::Vector{Int32};
                                fields=nothing, vectors=nothing,
                                cell_fields=nothing, p_field=nothing,
                                sp::Union{Nothing,SemQuad,SemDGP}=nothing,
                                include_leaf_level::Bool=true)
    N = sq.N
    nleaves = length(sq.leaves)
    ncells = length(leaf_of_cell)

    pt_scalars = Pair{String,Vector{Float64}}[]
    raw_fields = _normalize_named_collection(fields, "fields")
    has_p = false
    for (name, vec) in raw_fields
        isempty(name) && throw(ArgumentError("point scalar field name must be non-empty"))
        vec isa AbstractVector{<:Real} ||
            throw(ArgumentError("point scalar field \"$name\" must be an AbstractVector{<:Real}"))
        length(vec) == N || throw(ArgumentError(
            "point scalar field \"$name\" has length $(length(vec)), expected sq.N = $N"))
        arr = Float64.(vec)
        all(isfinite, arr) || throw(ArgumentError(
            "point scalar field \"$name\" contains non-finite values"))
        push!(pt_scalars, name => arr)
        name == "p" && (has_p = true)
    end
    if p_field !== nothing
        sp === nothing && throw(ArgumentError(
            "p_field requires pressure space `sp` (SemQuad or SemDGP) to interpolate onto `sq` nodes"))
        has_p && throw(ArgumentError(
            "pressure field \"p\" was provided in both `fields` and `p_field`"))
        p_su = _interp_pressure_to_su(p_field, sp, sq)
        all(isfinite, p_su) || throw(ArgumentError("p_field contains non-finite values"))
        push!(pt_scalars, "p" => p_su)
        sort!(pt_scalars; by=first)
    elseif sp !== nothing
        throw(ArgumentError("`sp` was supplied without `p_field`"))
    end

    pt_vectors = Pair{String,Matrix{Float64}}[]
    raw_vectors = _normalize_named_collection(vectors, "vectors")
    for (name, pair) in raw_vectors
        isempty(name) && throw(ArgumentError("vector field name must be non-empty"))
        (pair isa Tuple && length(pair) == 2 &&
         pair[1] isa AbstractVector{<:Real} && pair[2] isa AbstractVector{<:Real}) ||
            throw(ArgumentError(
                "vector field \"$name\" must be a 2-tuple (vx, vy) of real vectors"))
        vx, vy = pair
        (length(vx) == N && length(vy) == N) || throw(ArgumentError(
            "vector field \"$name\" components have lengths ($(length(vx)), $(length(vy))), expected sq.N = $N"))
        mat = Matrix{Float64}(undef, 3, N)
        @inbounds for i in 1:N
            a = Float64(vx[i]); b = Float64(vy[i])
            (isfinite(a) && isfinite(b)) || throw(ArgumentError(
                "vector field \"$name\" contains non-finite values at node $i"))
            mat[1, i] = a
            mat[2, i] = b
            mat[3, i] = 0.0
        end
        push!(pt_vectors, name => mat)
    end

    cl_scalars = Pair{String,Union{Vector{Int32},Vector{Float64}}}[]
    raw_cells = _normalize_named_collection(cell_fields, "cell_fields")
    has_lvl = false
    for (name, vec) in raw_cells
        isempty(name) && throw(ArgumentError("cell field name must be non-empty"))
        vec isa AbstractVector{<:Real} ||
            throw(ArgumentError("cell field \"$name\" must be an AbstractVector{<:Real}"))
        len = length(vec)
        if len == nleaves
            if vec isa AbstractVector{<:Integer}
                out = Vector{Int32}(undef, ncells)
                @inbounds for c in 1:ncells
                    out[c] = Int32(vec[leaf_of_cell[c]])
                end
                push!(cl_scalars, name => out)
            else
                out = Vector{Float64}(undef, ncells)
                @inbounds for c in 1:ncells
                    v = Float64(vec[leaf_of_cell[c]])
                    isfinite(v) || throw(ArgumentError(
                        "cell field \"$name\" contains non-finite values"))
                    out[c] = v
                end
                push!(cl_scalars, name => out)
            end
        elseif len == ncells
            if vec isa AbstractVector{<:Integer}
                push!(cl_scalars, name => Int32.(vec))
            else
                out = Float64.(vec)
                all(isfinite, out) || throw(ArgumentError(
                    "cell field \"$name\" contains non-finite values"))
                push!(cl_scalars, name => out)
            end
        else
            throw(ArgumentError(
                "cell field \"$name\" has length $len, expected nleaves=$nleaves or ncells=$ncells"))
        end
        name == "leaf_level" && (has_lvl = true)
    end
    if include_leaf_level && !has_lvl
        push!(cl_scalars, "leaf_level" => leaf_level)
        sort!(cl_scalars; by=first)
    end

    return pt_scalars, pt_vectors, cl_scalars
end

# Encode a contiguous array as VTK inline base64 binary with a UInt32 byte-count
# header (little-endian, uncompressed VTK XML specification).
function _vtk_encode_binary(arr::AbstractArray{T}) where {T<:Union{Float64,Int32,UInt8}}
    nbytes = length(arr) * sizeof(T)
    nbytes <= typemax(UInt32) || throw(ArgumentError(
        "VTK DataArray exceeds 4 GiB UInt32 binary header limit ($nbytes bytes)"))
    buf = IOBuffer(; sizehint = 4 + nbytes)
    write(buf, htol(UInt32(nbytes)))
    @inbounds for x in arr
        write(buf, htol(x))
    end
    return base64encode(take!(buf))
end

# Write one VTK <DataArray ...> element in either :binary or :ascii format.
function _vtk_write_data_array(io::IO, name::String, arr::AbstractArray{T},
                               encoding::Symbol; ncomp::Int=1,
                               indent::String="        ") where {T<:Union{Float64,Int32,UInt8}}
    vtk_type = T === Float64 ? "Float64" : (T === Int32 ? "Int32" : "UInt8")
    fmt = encoding === :binary ? "binary" : "ascii"
    comp_attr = ncomp > 1 ? " NumberOfComponents=\"$ncomp\"" : ""
    print(io, indent, "<DataArray type=\"", vtk_type, "\" Name=\"",
          _xml_escape(name), "\"", comp_attr, " format=\"", fmt, "\">")
    if encoding === :binary
        print(io, _vtk_encode_binary(arr))
    else
        println(io)
        print(io, indent, "  ")
        n = length(arr)
        for idx in 1:n
            idx > 1 && print(io, idx % 12 == 1 ? ("\n" * indent * "  ") : " ")
            if T === Float64
                print(io, arr[idx])
            else
                print(io, Int(arr[idx]))
            end
        end
        println(io)
        print(io, indent)
    end
    println(io, "</DataArray>")
end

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

    N = sq.N
    npc, ncells = size(conn)
    pts = Matrix{Float64}(undef, 3, N)
    @inbounds for i in 1:N
        x, y = sq.coords[i]
        pts[1, i] = x
        pts[2, i] = y
        pts[3, i] = 0.0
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
    np = length(swarm.x)
    nf = size(swarm.C, 1)
    pts = Matrix{Float64}(undef, 3, np)
    conn = Vector{Int32}(undef, np)
    offsets = Vector{Int32}(undef, np)
    types = fill(_VTK_VERTEX_TYPE, np)
    @inbounds for i in 1:np
        pts[1, i] = swarm.x[i]
        pts[2, i] = swarm.y[i]
        pts[3, i] = 0.0
        conn[i] = Int32(i - 1)
        offsets[i] = Int32(i)
    end
    dir = dirname(abspath(path))
    isdir(dir) || mkpath(dir)
    open(path, "w") do io
        println(io, "<?xml version=\"1.0\" encoding=\"UTF-8\"?>")
        println(io, "<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\" header_type=\"UInt32\">")
        println(io, "  <UnstructuredGrid>")
        println(io, "    <Piece NumberOfPoints=\"$np\" NumberOfCells=\"$np\">")
        println(io, "      <PointData>")
        for k in 1:nf
            _vtk_write_data_array(io, String(swarm.names[k]),
                                  Float64.(vec(swarm.C[k, :])), encoding; ncomp=1)
        end
        if include_leaf_level
            lvls = Int32[Int32(lf[1]) for lf in swarm.leaf]
            _vtk_write_data_array(io, "leaf_level", lvls, encoding; ncomp=1)
        end
        if include_history
            if swarm.chi !== nothing
                _vtk_write_data_array(io, "chi", Float64.(swarm.chi), encoding; ncomp=1)
            end
            if swarm.txx !== nothing
                txx = Float64.(swarm.txx)
                tyy = Float64.(swarm.tyy)
                txy = Float64.(swarm.txy)
                tau2 = Vector{Float64}(undef, np)
                @inbounds for i in 1:np
                    a = txx[i]; b = tyy[i]; c = txy[i]
                    tau2[i] = sqrt(max(a * a + b * b + a * b + c * c, 0.0))
                end
                _vtk_write_data_array(io, "txx", txx, encoding; ncomp=1)
                _vtk_write_data_array(io, "tyy", tyy, encoding; ncomp=1)
                _vtk_write_data_array(io, "txy", txy, encoding; ncomp=1)
                _vtk_write_data_array(io, "tau_II", tau2, encoding; ncomp=1)
            end
        end
        println(io, "      </PointData>")
        println(io, "      <CellData/>")
        println(io, "      <Points>")
        _vtk_write_data_array(io, "Points", vec(pts), encoding; ncomp=3)
        println(io, "      </Points>")
        println(io, "      <Cells>")
        _vtk_write_data_array(io, "connectivity", conn, encoding; ncomp=1)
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
    np = length(swarm.x)
    nf = size(swarm.C, 1)
    pts = Matrix{Float64}(undef, 3, np)
    conn = Vector{Int32}(undef, np)
    offsets = Vector{Int32}(undef, np)
    @inbounds for i in 1:np
        pts[1, i] = swarm.x[i]
        pts[2, i] = swarm.y[i]
        pts[3, i] = 0.0
        conn[i] = Int32(i - 1)
        offsets[i] = Int32(i)
    end
    dir = dirname(abspath(path))
    isdir(dir) || mkpath(dir)
    open(path, "w") do io
        println(io, "<?xml version=\"1.0\" encoding=\"UTF-8\"?>")
        println(io, "<VTKFile type=\"PolyData\" version=\"0.1\" byte_order=\"LittleEndian\" header_type=\"UInt32\">")
        println(io, "  <PolyData>")
        println(io, "    <Piece NumberOfPoints=\"$np\" NumberOfVerts=\"$np\" NumberOfLines=\"0\" NumberOfStrips=\"0\" NumberOfPolys=\"0\">")
        println(io, "      <PointData>")
        for k in 1:nf
            _vtk_write_data_array(io, String(swarm.names[k]),
                                  Float64.(vec(swarm.C[k, :])), encoding; ncomp=1)
        end
        if include_leaf_level
            lvls = Int32[Int32(lf[1]) for lf in swarm.leaf]
            _vtk_write_data_array(io, "leaf_level", lvls, encoding; ncomp=1)
        end
        if include_history
            if swarm.chi !== nothing
                _vtk_write_data_array(io, "chi", Float64.(swarm.chi), encoding; ncomp=1)
            end
            if swarm.txx !== nothing
                txx = Float64.(swarm.txx)
                tyy = Float64.(swarm.tyy)
                txy = Float64.(swarm.txy)
                tau2 = Vector{Float64}(undef, np)
                @inbounds for i in 1:np
                    a = txx[i]; b = tyy[i]; c = txy[i]
                    tau2[i] = sqrt(max(a * a + b * b + a * b + c * c, 0.0))
                end
                _vtk_write_data_array(io, "txx", txx, encoding; ncomp=1)
                _vtk_write_data_array(io, "tyy", tyy, encoding; ncomp=1)
                _vtk_write_data_array(io, "txy", txy, encoding; ncomp=1)
                _vtk_write_data_array(io, "tau_II", tau2, encoding; ncomp=1)
            end
        end
        println(io, "      </PointData>")
        println(io, "      <CellData/>")
        println(io, "      <Points>")
        _vtk_write_data_array(io, "Points", vec(pts), encoding; ncomp=3)
        println(io, "      </Points>")
        println(io, "      <Verts>")
        _vtk_write_data_array(io, "connectivity", conn, encoding; ncomp=1)
        _vtk_write_data_array(io, "offsets", offsets, encoding; ncomp=1)
        println(io, "      </Verts>")
        println(io, "    </Piece>")
        println(io, "  </PolyData>")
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
            for k in 1:nv
                x, y = sq.coords[ids[k]]
                pts[1, base + k] = x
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
            for k in 1:nv
                x, y = sq.coords[ids[k]]
                pts[1, base + k] = x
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
    return export_vtp_surface(path, xw, yw;
                              fields=(isempty(mapped_fields) ? nothing : mapped_fields),
                              closed=_geom_periodic(g),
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
    dir = dirname(abspath(path))
    isdir(dir) || mkpath(dir)
    open(path, "w") do io
        println(io, "<?xml version=\"1.0\" encoding=\"UTF-8\"?>")
        println(io, "<VTKFile type=\"Collection\" version=\"0.1\" byte_order=\"LittleEndian\">")
        println(io, "  <Collection>")
        for entry in entries
            (entry isa Tuple && length(entry) == 2) || throw(ArgumentError(
                "export_pvd entries must be (timestep, filepath) 2-tuples"))
            t_val = Float64(entry[1])
            fpath = String(entry[2])
            isfinite(t_val) || throw(ArgumentError("export_pvd timestep must be finite (got $t_val)"))
            isempty(fpath) && throw(ArgumentError("export_pvd filepath must be non-empty"))
            fpath_posix = replace(fpath, '\\' => '/')
            println(io, "    <DataSet timestep=\"", t_val, "\" group=\"\" part=\"0\" file=\"",
                    _xml_escape(fpath_posix), "\"/>")
        end
        println(io, "  </Collection>")
        println(io, "</VTKFile>")
    end
    return String(path)
end

# Compute portable POSIX relative path from `xml_path`'s directory to `h5_path`.
function _xdmf_rel_h5(xdmf_path::AbstractString, h5_path::AbstractString)
    d_xml = dirname(abspath(xdmf_path))
    abs_h5 = abspath(h5_path)
    rel = dirname(abs_h5) == d_xml ? basename(abs_h5) : relpath(abs_h5, d_xml)
    return replace(rel, '\\' => '/')
end

# Emit one XDMF <Grid GridType="Uniform"> block referencing datasets in `h5_rel`.
function _xdmf_write_uniform_grid(io::IO, grid_name::String, h5_rel::String,
                                  t_val::Float64, topo_str::String,
                                  npoints::Int, ncells::Int, npc::Int,
                                  pt_scalar_names::Vector{String},
                                  pt_vector_names::Vector{String},
                                  cl_scalar_meta::Vector{Tuple{String,String}};
                                  indent::String="    ")
    h5_esc = _xml_escape(h5_rel)
    println(io, indent, "<Grid Name=\"", _xml_escape(grid_name), "\" GridType=\"Uniform\">")
    println(io, indent, "  <Time Value=\"", t_val, "\"/>")
    println(io, indent, "  <Topology TopologyType=\"", topo_str,
            "\" NumberOfElements=\"", ncells, "\">")
    println(io, indent, "    <DataItem Dimensions=\"", ncells, " ", npc,
            "\" NumberType=\"Int\" Precision=\"4\" Format=\"HDF\">",
            h5_esc, ":/mesh/connectivity</DataItem>")
    println(io, indent, "  </Topology>")
    println(io, indent, "  <Geometry GeometryType=\"XYZ\">")
    println(io, indent, "    <DataItem Dimensions=\"", npoints, " 3\" NumberType=\"Float\" Precision=\"8\" Format=\"HDF\">",
            h5_esc, ":/mesh/points</DataItem>")
    println(io, indent, "  </Geometry>")
    for name in pt_scalar_names
        ne = _xml_escape(name)
        println(io, indent, "  <Attribute Name=\"", ne, "\" AttributeType=\"Scalar\" Center=\"Node\">")
        println(io, indent, "    <DataItem Dimensions=\"", npoints,
                "\" NumberType=\"Float\" Precision=\"8\" Format=\"HDF\">",
                h5_esc, ":/point_data/", ne, "</DataItem>")
        println(io, indent, "  </Attribute>")
    end
    for name in pt_vector_names
        ne = _xml_escape(name)
        println(io, indent, "  <Attribute Name=\"", ne, "\" AttributeType=\"Vector\" Center=\"Node\">")
        println(io, indent, "    <DataItem Dimensions=\"", npoints,
                " 3\" NumberType=\"Float\" Precision=\"8\" Format=\"HDF\">",
                h5_esc, ":/point_data/", ne, "</DataItem>")
        println(io, indent, "  </Attribute>")
    end
    for (name, kind) in cl_scalar_meta
        ne = _xml_escape(name)
        ntype, prec = kind == "Int32" ? ("Int", "4") : ("Float", "8")
        println(io, indent, "  <Attribute Name=\"", ne, "\" AttributeType=\"Scalar\" Center=\"Cell\">")
        println(io, indent, "    <DataItem Dimensions=\"", ncells,
                "\" NumberType=\"", ntype, "\" Precision=\"", prec, "\" Format=\"HDF\">",
                h5_esc, ":/cell_data/", ne, "</DataItem>")
        println(io, indent, "  </Attribute>")
    end
    println(io, indent, "</Grid>")
end

"""
    export_xdmf(h5_path, xdmf_path, sq::SemQuad; fields=nothing,
                vectors=nothing, cell_fields=nothing, p_field=nothing,
                sp=nothing, mode=:auto, t=0.0, name="QuaST",
                include_leaf_level=true) -> (h5=String, xdmf=String)

Write paired HDF5 heavy data (`h5_path`) and XDMF v2.0 XML light metadata
(`xdmf_path`) for `sq` at simulation time `t`.

- `mode = :auto` writes XDMF `Quadrilateral_9` (`VTK_BIQUADRATIC_QUAD`) for
  `sq.p == 2` and `p x p` `Quadrilateral` sub-cells for `sq.p != 2`.
- Multi-component datasets (`/mesh/points`, `/mesh/connectivity`, and vector
  `/point_data/<name>`) are laid out in C-order `(N, 3)` and `(ncells, npc)` in
  HDF5 so ParaView, VisIt, and `h5py` read them without transposition.
- Snapshot metadata attributes (`t`, `topology`, `npoints`, `ncells`,
  `nodes_per_cell`, `geometry`, `point_scalars`, `point_vectors`,
  `cell_scalars`, `cell_scalar_types`) are stored at the HDF5 root so
  [`export_xdmf_series`](@ref) can assemble a temporal collection directly from
  a list of HDF5 snapshots (even across AMR mesh changes).
"""
function export_xdmf(h5_path::AbstractString, xdmf_path::AbstractString,
                     sq::SemQuad; fields=nothing, vectors=nothing,
                     cell_fields=nothing, p_field=nothing,
                     sp::Union{Nothing,SemQuad,SemDGP}=nothing,
                     mode::Symbol=:auto, t::Real=0.0,
                     name::AbstractString="QuaST",
                     include_leaf_level::Bool=true)
    t_val = Float64(t)
    isfinite(t_val) || throw(ArgumentError("export_xdmf: t must be finite (got $t)"))
    resolved_mode = _vtk_resolve_mode(sq.p, mode)
    conn, leaf_of_cell, leaf_level, _, topo_str =
        _vtk_build_connectivity(sq, resolved_mode)
    pt_scalars, pt_vectors, cl_scalars = _collect_export_fields(
        sq, leaf_of_cell, leaf_level;
        fields=fields, vectors=vectors, cell_fields=cell_fields,
        p_field=p_field, sp=sp, include_leaf_level=include_leaf_level)

    N = sq.N
    npc, ncells = size(conn)
    pts = Matrix{Float64}(undef, 3, N)
    @inbounds for i in 1:N
        x, y = sq.coords[i]
        pts[1, i] = x
        pts[2, i] = y
        pts[3, i] = 0.0
    end

    pt_scalar_names = String[p[1] for p in pt_scalars]
    pt_vector_names = String[p[1] for p in pt_vectors]
    cl_scalar_names = String[p[1] for p in cl_scalars]
    cl_scalar_types = String[p[2] isa Vector{Int32} ? "Int32" : "Float64" for p in cl_scalars]
    cl_scalar_meta = Tuple{String,String}[(cl_scalar_names[i], cl_scalar_types[i])
                                          for i in eachindex(cl_scalar_names)]

    for pth in (h5_path, xdmf_path)
        d = dirname(abspath(pth))
        isdir(d) || mkpath(d)
    end

    h5open(h5_path, "w") do f
        attrs(f)["t"] = t_val
        attrs(f)["mode"] = String(resolved_mode)
        attrs(f)["topology"] = topo_str
        attrs(f)["nodes_per_cell"] = Int64(npc)
        attrs(f)["npoints"] = Int64(N)
        attrs(f)["ncells"] = Int64(ncells)
        attrs(f)["p"] = Int64(sq.p)
        attrs(f)["geometry"] = geometry_identity(sq.geom)
        attrs(f)["point_scalars"] = join(pt_scalar_names, "\n")
        attrs(f)["point_vectors"] = join(pt_vector_names, "\n")
        attrs(f)["cell_scalars"] = join(cl_scalar_names, "\n")
        attrs(f)["cell_scalar_types"] = join(cl_scalar_types, "\n")

        gm = create_group(f, "mesh")
        gm["points"] = pts
        gm["connectivity"] = conn

        if !isempty(pt_scalars) || !isempty(pt_vectors)
            gp = create_group(f, "point_data")
            for (k, arr) in pt_scalars
                gp[k] = arr
            end
            for (k, mat) in pt_vectors
                gp[k] = mat
            end
        end
        if !isempty(cl_scalars)
            gc = create_group(f, "cell_data")
            for (k, arr) in cl_scalars
                gc[k] = arr
            end
        end
    end

    h5_rel = _xdmf_rel_h5(xdmf_path, h5_path)
    open(xdmf_path, "w") do io
        println(io, "<?xml version=\"1.0\" encoding=\"UTF-8\"?>")
        println(io, "<Xdmf Version=\"2.0\">")
        println(io, "  <Domain>")
        _xdmf_write_uniform_grid(io, String(name), h5_rel, t_val, topo_str,
                                 N, ncells, npc,
                                 pt_scalar_names, pt_vector_names,
                                 cl_scalar_meta; indent="    ")
        println(io, "  </Domain>")
        println(io, "</Xdmf>")
    end
    return (h5=String(h5_path), xdmf=String(xdmf_path))
end

function _split_attr_list(s::AbstractString)
    isempty(s) && return String[]
    return String.(split(s, '\n'))
end

"""
    export_xdmf_series(xdmf_path, snapshots; name="TimeSeries") -> String

Write a single XDMF v2.0 temporal-collection file (`CollectionType="Temporal"`)
referencing a sequence of HDF5 snapshots written by [`export_xdmf`](@ref).

`snapshots` may be either:
- a vector of HDF5 file paths (timestamps read from each file's root `"t"`
  attribute), or
- a vector of `(timestep, h5_path)` 2-tuples (explicit timestamp override).

Each snapshot can carry its own AMR mesh size and topology. Returns
`String(xdmf_path)`.
"""
function export_xdmf_series(xdmf_path::AbstractString, snapshots::AbstractVector;
                            name::AbstractString="TimeSeries")
    dir = dirname(abspath(xdmf_path))
    isdir(dir) || mkpath(dir)
    entries = NamedTuple[]
    for (idx, item) in enumerate(snapshots)
        if item isa AbstractString
            t_override = nothing
            h5_path = String(item)
        elseif item isa Tuple && length(item) == 2
            t_override = Float64(item[1])
            isfinite(t_override) || throw(ArgumentError(
                "export_xdmf_series: timestep must be finite (got $t_override)"))
            h5_path = String(item[2])
        else
            throw(ArgumentError(
                "export_xdmf_series: entries must be h5_path strings or (t, h5_path) tuples"))
        end
        isfile(h5_path) || throw(ArgumentError(
            "export_xdmf_series: HDF5 snapshot not found: $h5_path"))
        info = h5open(h5_path, "r") do f
            t_val = t_override === nothing ? Float64(read_attribute(f, "t")) : t_override
            topo_str = String(read_attribute(f, "topology"))
            npoints = Int(read_attribute(f, "npoints"))
            ncells = Int(read_attribute(f, "ncells"))
            npc = Int(read_attribute(f, "nodes_per_cell"))
            pt_sc = _split_attr_list(String(read_attribute(f, "point_scalars")))
            pt_vc = _split_attr_list(String(read_attribute(f, "point_vectors")))
            cl_sc = _split_attr_list(String(read_attribute(f, "cell_scalars")))
            cl_ty = _split_attr_list(String(read_attribute(f, "cell_scalar_types")))
            length(cl_sc) == length(cl_ty) || throw(ArgumentError(
                "export_xdmf_series: corrupted cell_scalars metadata in $h5_path"))
            cl_meta = Tuple{String,String}[(cl_sc[i], cl_ty[i]) for i in eachindex(cl_sc)]
            (grid_name = "step_$idx",
             h5_rel = _xdmf_rel_h5(xdmf_path, h5_path),
             t = t_val, topo = topo_str, npoints = npoints,
             ncells = ncells, npc = npc,
             pt_sc = pt_sc, pt_vc = pt_vc, cl_meta = cl_meta)
        end
        push!(entries, info)
    end
    open(xdmf_path, "w") do io
        println(io, "<?xml version=\"1.0\" encoding=\"UTF-8\"?>")
        println(io, "<Xdmf Version=\"2.0\">")
        println(io, "  <Domain>")
        println(io, "    <Grid Name=\"", _xml_escape(String(name)),
                "\" GridType=\"Collection\" CollectionType=\"Temporal\">")
        for e in entries
            _xdmf_write_uniform_grid(io, e.grid_name, e.h5_rel, e.t, e.topo,
                                     e.npoints, e.ncells, e.npc,
                                     e.pt_sc, e.pt_vc, e.cl_meta;
                                     indent="      ")
        end
        println(io, "    </Grid>")
        println(io, "  </Domain>")
        println(io, "</Xdmf>")
    end
    return String(xdmf_path)
end
