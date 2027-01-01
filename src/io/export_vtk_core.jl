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
        for j in 1:nu, i in 1:nu
            k = (j - 1) * nu + i
            gid = uids[k]
            xg, yg = element_map(sq.geom, sq, lf, sq.xi[i], sq.xi[j])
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

# Build VTK/XDMF 3 x Npts point coordinates, unwrapping periodic-x seam nodes
# on rightmost leaves (`x = 0` -> duplicated at `x = Lx`) so ParaView cells
# never fold backward across the domain with negative Jacobian.
function _vtk_points_and_unwrap(sq::SemQuad, resolved_mode::Symbol,
                                conn::Matrix{Int32},
                                pt_scalars::Vector{Pair{String,Vector{Float64}}},
                                pt_vectors::Vector{Pair{String,Matrix{Float64}}})
    N = sq.N
    if !_geom_periodic_x(sq.geom)
        pts = Matrix{Float64}(undef, 3, N)
        @inbounds for i in 1:N
            x, y = sq.coords[i]
            pts[1, i] = x; pts[2, i] = y; pts[3, i] = 0.0
        end
        return pts, conn, pt_scalars, pt_vectors
    end
    p = sq.p
    n = p + 1
    Lx = sq.Lx
    dup_map = Dict{Int,Int}()
    dup_src = Int[]
    conn_u = copy(conn)
    c = 0
    for (li, lf) in enumerate(sq.leaves)
        on_right = (lf[2] == sq.nx0 * (1 << lf[1]) - 1)
        ids = sq.elem[lf]
        if resolved_mode === :biquadratic
            if on_right
                # Biquadratic perm positions 2, 3, 6 correspond to local i == 3
                # (local indices 3, 9, 6 -> _BIQUAD_PERM[2], [3], [6]).
                for pk in (2, 3, 6)
                    gid = ids[_BIQUAD_PERM[pk]]
                    ngid = get!(dup_map, gid) do
                        push!(dup_src, gid)
                        return N + length(dup_src)
                    end
                    conn_u[pk, li] = Int32(ngid - 1)
                end
            end
        else
            for j in 1:p, i in 1:p
                c += 1
                if on_right && i == p
                    gid_b = ids[(j - 1) * n + n]
                    gid_t = ids[j * n + n]
                    ng_b = get!(dup_map, gid_b) do
                        push!(dup_src, gid_b)
                        return N + length(dup_src)
                    end
                    ng_t = get!(dup_map, gid_t) do
                        push!(dup_src, gid_t)
                        return N + length(dup_src)
                    end
                    conn_u[2, c] = Int32(ng_b - 1)
                    conn_u[3, c] = Int32(ng_t - 1)
                end
            end
        end
    end
    N_tot = N + length(dup_src)
    pts = Matrix{Float64}(undef, 3, N_tot)
    @inbounds for i in 1:N
        x, y = sq.coords[i]
        pts[1, i] = x; pts[2, i] = y; pts[3, i] = 0.0
    end
    @inbounds for (k, gid) in enumerate(dup_src)
        pts[1, N + k] = Lx
        pts[2, N + k] = sq.coords[gid][2]
        pts[3, N + k] = 0.0
    end
    sc_u = Vector{Pair{String,Vector{Float64}}}(undef, length(pt_scalars))
    for (idx, (name, arr)) in enumerate(pt_scalars)
        v = Vector{Float64}(undef, N_tot)
        copyto!(v, 1, arr, 1, N)
        @inbounds for (k, gid) in enumerate(dup_src)
            v[N + k] = arr[gid]
        end
        sc_u[idx] = name => v
    end
    vec_u = Vector{Pair{String,Matrix{Float64}}}(undef, length(pt_vectors))
    for (idx, (name, mat)) in enumerate(pt_vectors)
        m = Matrix{Float64}(undef, 3, N_tot)
        copyto!(m, 1, mat, 1, 3 * N)
        @inbounds for (k, gid) in enumerate(dup_src)
            m[1, N + k] = mat[1, gid]
            m[2, N + k] = mat[2, gid]
            m[3, N + k] = mat[3, gid]
        end
        vec_u[idx] = name => m
    end
    return pts, conn_u, sc_u, vec_u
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

    pt_scalar_names = Set{String}(first(p) for p in pt_scalars)
    pt_vectors = Pair{String,Matrix{Float64}}[]
    raw_vectors = _normalize_named_collection(vectors, "vectors")
    for (name, pair) in raw_vectors
        isempty(name) && throw(ArgumentError("vector field name must be non-empty"))
        !(name in pt_scalar_names) || throw(ArgumentError(
            "point vector field \"$name\" collides with a point scalar field of the same name"))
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
