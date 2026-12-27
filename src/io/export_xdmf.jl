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

function _xdmf_validate_field_name(s::AbstractString, kind::AbstractString,
                                   caller::AbstractString)
    (isempty(s) || s == "." || s == "..") &&
        throw(ArgumentError("$caller: invalid $kind name $(repr(String(s)))"))
    for c in s
        if c == '/' || c == ':' || c == '\n' || c == '\r' || c == '\0' ||
           iscntrl(c) || c == '&' || c == '<' || c == '>' || c == '"' || c == '\''
            throw(ArgumentError(
                "$caller: invalid character $(repr(c)) in $kind name $(repr(String(s)))"))
        end
    end
    return nothing
end

function _xdmf_validate_grid_name(s::AbstractString, caller::AbstractString)
    isempty(s) && throw(ArgumentError("$caller: grid name must be non-empty"))
    for c in s
        iscntrl(c) && throw(ArgumentError(
            "$caller: grid name cannot contain control character $(repr(c))"))
    end
    return nothing
end

function _xdmf_validate_field_lists(pt_sc::Vector{String}, pt_vc::Vector{String},
                                    cl_sc::Vector{String}, caller::AbstractString)
    seen_pt = Set{String}()
    for nm in pt_sc
        _xdmf_validate_field_name(nm, "point scalar", caller)
        nm in seen_pt && throw(ArgumentError(
            "$caller: duplicate point data name $(repr(nm))"))
        push!(seen_pt, nm)
    end
    for nm in pt_vc
        _xdmf_validate_field_name(nm, "point vector", caller)
        nm in seen_pt && throw(ArgumentError(
            "$caller: point vector name $(repr(nm)) collides with an existing point scalar/vector"))
        push!(seen_pt, nm)
    end
    seen_cl = Set{String}()
    for nm in cl_sc
        _xdmf_validate_field_name(nm, "cell scalar", caller)
        nm in seen_cl && throw(ArgumentError(
            "$caller: duplicate cell scalar name $(repr(nm))"))
        push!(seen_cl, nm)
    end
    return nothing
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

    pts, conn, pt_scalars, pt_vectors = _vtk_points_and_unwrap(
        sq, resolved_mode, conn, pt_scalars, pt_vectors)
    N = size(pts, 2)
    npc, ncells = size(conn)

    pt_scalar_names = String[p[1] for p in pt_scalars]
    pt_vector_names = String[p[1] for p in pt_vectors]
    cl_scalar_names = String[p[1] for p in cl_scalars]
    _xdmf_validate_grid_name(name, "export_xdmf")
    _xdmf_validate_field_lists(pt_scalar_names, pt_vector_names, cl_scalar_names, "export_xdmf")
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
    _xdmf_validate_grid_name(name, "export_xdmf_series")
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
            _xdmf_validate_field_lists(pt_sc, pt_vc, cl_sc, "export_xdmf_series")
            cl_meta = Tuple{String,String}[(cl_sc[i], cl_ty[i]) for i in eachindex(cl_sc)]
            (grid_name = "step_$idx",
             h5_rel = _xdmf_rel_h5(xdmf_path, h5_path),
             t = t_val, topo = topo_str, npoints = npoints,
             ncells = ncells, npc = npc,
             pt_sc = pt_sc, pt_vc = pt_vc, cl_meta = cl_meta)
        end
        push!(entries, info)
    end
    dir = dirname(abspath(xdmf_path))
    isdir(dir) || mkpath(dir)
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
