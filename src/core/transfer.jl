# Solution transfer between quadtree SEM meshes (nodal restriction and L2 projection).
"""
    transfer_semquad(old, uold, new; mode=:nodal, zero_walls=false, qt_new=nothing)

Move a continuous quadtree SEM field from mesh `old` onto mesh `new`.

`mode=:nodal` evaluates the old field at the new GLL nodes (exact for
refinement, natural interpolation for coarsening).  `mode=:l2` solves the
global L2 projection `M_new u_new = b`, with `b_i = int phi_i u_old`; it is the
coarsening-consistent transfer and avoids the interface steps produced by
pointwise restriction.  With `zero_walls=true` the top/bottom nodes are held at
zero.  `qt_new` is optional; when supplied, hanging-node constraints are
applied after the projection.  Hanging constraints are otherwise the caller's
responsibility (`C'AC` in the assembly).

Mapped geometries (stage 0 cut 6).  Both meshes must carry the **same**
geometry; the box body above is the historical arithmetic, character for
character, and runs unchanged whenever both spaces are `CartesianBox`.  Under a
map the node identity is logical, so the transfer is formulated on the logical
identity (GEOM_DESIGN §2.1 rule 4 and §6.5):

  * the **new node's coordinate** is `element_map(g, new, lf, xi_i, xi_j)` (the
    map image of its logical position), but the *old field is evaluated at the
    node's logical position*, not at a recovered physical point: the old leaf is
    `locate_leaf_logical(old, S, T)` and the old reference abscissa is
    `leaf_ref(old, lf_old, S, T)`.  This is the right formulation because the
    map is a single global diffeomorphism, so the old polynomial interpolant
    must be evaluated at the same logical point both meshes share; it avoids a
    map inversion (which a general or stated ALE map may not provide in closed
    form) and is exact for every node that the two logical subdivisions share.
    The nodal transfer is then **exact for any field that is a polynomial of
    degree <= p per logical direction** on the old mesh (the map image only
    locates the node, it does not enter the interpolation), which is the
    design's G272 (a) statement;
  * the L2 transfer's mass and load use the mapped measure (`semquad_mass` and
    `quad_measure`) and the same logical evaluation of the old field.
"""
function transfer_semquad(old::SemQuad, uold::Vector{Float64}, new::SemQuad;
                          mode::Symbol=:nodal, zero_walls::Bool=false,
                          qt_new::Union{Nothing,Quadtree}=nothing)
    mode in (:nodal, :l2) ||
        throw(ArgumentError("transfer mode must be :nodal or :l2"))
    length(uold) == old.N ||
        throw(ArgumentError("uold has $(length(uold)) entries, old mesh has $(old.N)"))
    old.Lx == new.Lx ||
        throw(ArgumentError("transfer_semquad needs equal box widths ($(old.Lx) vs $(new.Lx))"))
    if old.geom isa CartesianBox && new.geom isa CartesianBox &&
       old.geom.seam === :none && new.geom.seam === :none
        return _transfer_semquad_box(old, uold, new; mode=mode,
                                     zero_walls=zero_walls, qt_new=qt_new)
    end
    # A mapped transfer is a transfer on one physical domain: two different maps
    # (including box vs mapped, or deformed free-surface snapshots with distinct
    # `geometry_stamp`) would move every node and every measure (`V6-P1-03`).
    geometry_identity(old.geom) == geometry_identity(new.geom) ||
        throw(ArgumentError("transfer_semquad needs the same geometry on both " *
                            "meshes (old=$(geometry_identity(old.geom)), " *
                            "new=$(geometry_identity(new.geom)))"))
    geometry_stamp(old.geom) == geometry_stamp(new.geom) ||
        throw(ArgumentError("transfer_semquad needs identical geometry deformation " *
                            "stamps on both meshes (old stamp=$(geometry_stamp(old.geom)), " *
                            "new stamp=$(geometry_stamp(new.geom)))"))
    return _transfer_semquad_mapped(new.geom, old, uold, new; mode=mode,
                                    zero_walls=zero_walls, qt_new=qt_new)
end

# Helper: check whether `lf` has an ancestor in `oldleaves` (including itself).
@inline function _transfer_has_old_ancestor(lf::NTuple{3,Int},
                                            oldleaves::Set{NTuple{3,Int}})
    l, ix, iy = lf
    l in 0:l || return false
    for la in l:-1:0
        sh = l - la
        if (la, ix >> sh, iy >> sh) in oldleaves
            return true
        end
    end
    return false
end

# Recursive common-refinement load (and optionally mass) integration on a
# coarsened `new` leaf `lf_new` over all fine descendant leaves `lf_o` in
# `oldleaves`.  Uses `old`'s exact `semquad_mass` quadrature rule (`fd_o`) so
# that `1' * b == 1' * M_old * uold` AND (when `Me !== nothing` on curved
# mapped geometries) `M_common * u_poly == b` both hold algebraically to
# machine precision (`< 1e-15`), preserving exact constant/Q_p reproduction
# on non-polynomial Jacobians (`G272 a.1`) alongside exact AMR conservation
# (`V3-P1-09`).
function _transfer_l2_coarsen_leaf!(b::Vector{Float64},
                                    Me::Union{Nothing,Matrix{Float64}},
                                    lf_cur::NTuple{3,Int},
                                    lf_new::NTuple{3,Int},
                                    ids_new::Vector{Int},
                                    old::SemQuad, uold::Vector{Float64},
                                    oldleaves::Set{NTuple{3,Int}},
                                    max_old_l::Int,
                                    fd_o::FEData, rule_new::GLLRule,
                                    is_box::Bool, g::AbstractGeometry)
    if lf_cur in oldleaves
        dl = lf_cur[1] - lf_new[1]
        scale = 1 << dl
        ox = lf_cur[2] - (lf_new[2] << dl)
        oy = lf_cur[3] - (lf_new[3] << dl)
        inv_s = 1.0 / Float64(scale)
        n_new = rule_new.p + 1
        nv_new = n_new * n_new
        n_old = old.p + 1
        nq = fd_o.nq
        phi_nx = Matrix{Float64}(undef, n_new, nq)
        phi_ny = Matrix{Float64}(undef, n_new, nq)
        phi_n = Me === nothing ? Float64[] : Vector{Float64}(undef, nv_new)
        @inbounds for q in 1:nq
            xi_n = (2.0 * ox + fd_o.gl_x[q] + 1.0) * inv_s - 1.0
            eta_n = (2.0 * oy + fd_o.gl_x[q] + 1.0) * inv_s - 1.0
            lx = lagrange_values(rule_new, xi_n)
            ly = lagrange_values(rule_new, eta_n)
            for a in 1:n_new
                phi_nx[a, q] = lx[a]
                phi_ny[a, q] = ly[a]
            end
        end
        ids_o = old.elem[lf_cur]
        if is_box
            hx_o = leaf_hx(old, lf_cur[1]); hy_o = leaf_hy(old, lf_cur[1])
            wfac = 0.25 * hx_o * hy_o
            @inbounds for qy in 1:nq, qx in 1:nq
                w = wfac * fd_o.gl_w[qx] * fd_o.gl_w[qy]
                uq = 0.0
                for jo in 1:n_old
                    pyo = fd_o.phi_v[jo, qy]
                    offo = (jo - 1) * n_old
                    for io in 1:n_old
                        uq += fd_o.phi_v[io, qx] * pyo * uold[ids_o[offo + io]]
                    end
                end
                wu = w * uq
                for j in 1:n_new
                    pyn = phi_ny[j, qy]
                    offn = (j - 1) * n_new
                    for i in 1:n_new
                        b[ids_new[offn + i]] += wu * phi_nx[i, qx] * pyn
                    end
                end
            end
        else
            lm_o = leaf_metric(g, old, lf_cur, fd_o)
            @inbounds for qy in 1:nq, qx in 1:nq
                w = quad_measure(lm_o, fd_o, qx, qy)
                uq = 0.0
                for jo in 1:n_old
                    pyo = fd_o.phi_v[jo, qy]
                    offo = (jo - 1) * n_old
                    for io in 1:n_old
                        uq += fd_o.phi_v[io, qx] * pyo * uold[ids_o[offo + io]]
                    end
                end
                wu = w * uq
                for j in 1:n_new
                    pyn = phi_ny[j, qy]
                    offn = (j - 1) * n_new
                    for i in 1:n_new
                        pn = phi_nx[i, qx] * pyn
                        b[ids_new[offn + i]] += wu * pn
                        Me !== nothing && (phi_n[offn + i] = pn)
                    end
                end
                if Me !== nothing
                    for col in 1:nv_new
                        wc = w * phi_n[col]
                        for row in 1:nv_new
                            Me[row, col] += wc * phi_n[row]
                        end
                    end
                end
            end
        end
        return true
    end
    l, ix, iy = lf_cur
    l >= max_old_l && return false
    for (dx, dy) in ((0, 0), (1, 0), (0, 1), (1, 1))
        ch = (l + 1, 2 * ix + dx, 2 * iy + dy)
        _transfer_l2_coarsen_leaf!(b, Me, ch, lf_new, ids_new, old, uold,
                                   oldleaves, max_old_l, fd_o, rule_new,
                                   is_box, g) || return false
    end
    return true
end

# Solve the constrained L^2 normal equations `C' M C u_free = C' b` when hanging
# node constraints are active (`V3-P1-09`), preserving the exact historical
# unconstrained fast path whenever `cons` is empty or `qt_new === nothing`.
function _solve_l2_transfer(M::SparseMatrixCSC{Float64,Int}, b::Vector{Float64},
                            new::SemQuad, g::AbstractGeometry, is_box::Bool,
                            zero_walls::Bool, qt_new::Union{Nothing,Quadtree})
    cons = qt_new === nothing ? nothing :
           (is_box ? semquad_constraints(new, qt_new) :
                     semquad_constraints(new, qt_new; geom=g))
    if cons === nothing || isempty(cons)
        if zero_walls
            h_span = is_box ? 1.0 : _amr_height_span(g)
            tol_w = is_box ? 0.0 : (1.0e-12 * h_span)
            free = is_box ?
                   [gid for gid in 1:new.N if 0.0 < new.coords[gid][2] < 1.0] :
                   [gid for gid in 1:new.N
                    if tol_w < height(g, new.coords[gid][1], new.coords[gid][2]) < h_span - tol_w]
            unew = zeros(Float64, new.N)
            isempty(free) || (unew[free] = M[free, free] \ b[free])
            return unew
        end
        return M \ b
    end
    fixed = Dict{Int,Float64}()
    if zero_walls
        h_span = is_box ? 1.0 : _amr_height_span(g)
        tol_w = is_box ? 0.0 : (1.0e-12 * h_span)
        @inbounds for gid in 1:new.N
            c = new.coords[gid]
            h = is_box ? c[2] : height(g, c[1], c[2])
            if !(tol_w < h < h_span - tol_w)
                fixed[gid] = 0.0
            end
        end
    end
    _, C, free = _affine_constraint(new.N, cons, fixed)
    isempty(free) && return zeros(Float64, new.N)
    Mc = C' * M * C
    bc = C' * b
    return C * (Mc \ bc)
end

# Historical box body, verbatim: do not rewrite it (GEOM_DESIGN §4,
# `test/t_g266_geometry_identity.jl` pins it bit for bit).
function _transfer_semquad_box(old::SemQuad, uold::Vector{Float64},
                               new::SemQuad; mode::Symbol=:nodal,
                               zero_walls::Bool=false,
                               qt_new::Union{Nothing,Quadtree}=nothing)
    oldleaves = Set(old.leaves)
    if mode === :nodal
        unew = zeros(Float64, new.N)
        n = new.p + 1
        w = SemQuadEvalWork(old.p + 1)
        # Shared nodes (faces, corners, and the hanging nodes of a fine face)
        # are written by several new leaves.  Every duplicate evaluation sees
        # the same (x,y) and the same old leaf -- the coordinates are exact
        # dyadic sums and `_semquad_leaf_at` is deterministic -- so the node's
        # value is the same bit pattern; evaluate it once, at its first
        # occurrence.  This halves the evaluation count (90 000 -> 42 123 on
        # the 10 000-leaf state) and removes the two `lagrange_values`
        # allocations per evaluation.
        seen = falses(new.N)
        for lf in new.leaves
            hx = leaf_hx(new, lf[1]); hy = leaf_hy(new, lf[1])
            x0 = lf[2] * hx; y0 = lf[3] * hy
            ids = new.elem[lf]
            for j in 1:n, i in 1:n
                gid = ids[(j - 1) * n + i]
                seen[gid] && continue
                seen[gid] = true
                x = x0 + 0.5 * (new.xi[i] + 1.0) * hx
                y = y0 + 0.5 * (new.xi[j] + 1.0) * hy
                unew[gid] = _semquad_eval_at!(w, old, uold, x, y, oldleaves)
            end
        end
        if zero_walls
            @inbounds for gid in 1:new.N
                y = new.coords[gid][2]
                if y <= 1.0e-14 || y >= 1.0 - 1.0e-14
                    unew[gid] = 0.0
                end
            end
        end
        if qt_new !== nothing
            cons = semquad_constraints(new, qt_new)
            @inbounds for (c, (ms, ws)) in cons
                s = 0.0
                for k in eachindex(ms)
                    s += ws[k] * unew[ms[k]]
                end
                unew[c] = s
            end
        end
        return unew
    end

    p = new.p
    n = p + 1
    fd = make_fedata(p, p + 2)
    fd_o = old.p == p ? fd : make_fedata(old.p, old.p + 2; nq=max(old.p, p) + 2)
    rule_new = gll_rule_cached(p)
    same_base = (old.nx0 == new.nx0 && old.ny0 == new.ny0)
    max_old_l = isempty(old.leaves) ? 0 : maximum(lf -> lf[1], old.leaves)
    M = semquad_mass(new)
    b = zeros(Float64, new.N)
    for lf in new.leaves
        ids = new.elem[lf]
        if same_base && lf[1] < max_old_l && !_transfer_has_old_ancestor(lf, oldleaves)
            if _transfer_l2_coarsen_leaf!(b, nothing, lf, lf, ids, old, uold,
                                          oldleaves, max_old_l, fd_o, rule_new,
                                          true, new.geom)
                continue
            end
        end
        hx = leaf_hx(new, lf[1]); hy = leaf_hy(new, lf[1])
        x0 = lf[2] * hx; y0 = lf[3] * hy
        for qy in 1:fd.nq, qx in 1:fd.nq
            x = x0 + 0.5 * (fd.gl_x[qx] + 1.0) * hx
            y = y0 + 0.5 * (fd.gl_x[qy] + 1.0) * hy
            w = 0.25 * hx * hy * fd.gl_w[qx] * fd.gl_w[qy]
            uq = _semquad_eval_at(old, uold, x, y, oldleaves)
            for j in 1:n, i in 1:n
                k = (j - 1) * n + i
                phi = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                b[ids[k]] += w * phi * uq
            end
        end
    end
    return _solve_l2_transfer(M, b, new, new.geom, true, zero_walls, qt_new)
end

# ---------------------------------------------------------------------------
# Mapped transfer (cut 6): the same two algorithms on the logical identity.
# ---------------------------------------------------------------------------

"""
    _transfer_semquad_mapped(g, old, uold, new; mode, zero_walls, qt_new)

Mapped transfer: the new node's logical position gives the old-field leaf and
reference abscissa (`locate_leaf_logical` + `leaf_ref`), the old field is
evaluated there with the reference-space Lagrange form, and the L2 arm uses the
mapped mass/measure.  The map is used for *coordinates* only (`element_map`
images): a node's value is the old interpolant at the node's logical position,
which is what both meshes share (GEOM_DESIGN §2.1 rule 4, §6.5).
"""
function _transfer_semquad_mapped(g::AbstractGeometry, old::SemQuad,
                                  uold::Vector{Float64}, new::SemQuad;
                                  mode::Symbol=:nodal,
                                  zero_walls::Bool=false,
                                  qt_new::Union{Nothing,Quadtree}=nothing)
    oldleaves = Set(old.leaves)
    if mode === :nodal
        unew = zeros(Float64, new.N)
        n = new.p + 1
        w = SemQuadEvalWork(old.p + 1)
        # Shared nodes are written by several new leaves; the logical position
        # is canonical (`global_logical`), so the first occurrence is the value.
        seen = falses(new.N)
        for lf in new.leaves
            ids = new.elem[lf]
            for j in 1:n, i in 1:n
                gid = ids[(j - 1) * n + i]
                seen[gid] && continue
                seen[gid] = true
                S, T = global_logical(new, lf, new.xi[i], new.xi[j])
                lfo = locate_leaf_logical(old, S, T, oldleaves)
                xio, etao = leaf_ref(old, lfo, S, T)
                unew[gid] = _semquad_eval_ref!(w, old, uold, xio, etao, lfo)
            end
        end
        if zero_walls
            h_span = _geom_height_span(g)
            tol_w = 1.0e-12 * max(h_span, 1.0)
            @inbounds for gid in 1:new.N
                x, y = new.coords[gid]
                h = height(g, x, y)
                if !(tol_w < h < h_span - tol_w)
                    unew[gid] = 0.0
                end
            end
        end
        if qt_new !== nothing
            cons = semquad_constraints(new, qt_new)
            @inbounds for (c, (ms, ws)) in cons
                s = 0.0
                for k in eachindex(ms)
                    s += ws[k] * unew[ms[k]]
                end
                unew[c] = s
            end
        end
        return unew
    end

    p = new.p
    n = p + 1
    nv = n * n
    fd = make_fedata(p, p + 2)
    fd_o = old.p == p ? fd : make_fedata(old.p, old.p + 2; nq=max(old.p, p) + 2)
    rule_new = gll_rule_cached(p)
    same_base = (old.nx0 == new.nx0 && old.ny0 == new.ny0)
    max_old_l = isempty(old.leaves) ? 0 : maximum(lf -> lf[1], old.leaves)
    has_coarsened = same_base && any(lf -> lf[1] < max_old_l &&
                                           !_transfer_has_old_ancestor(lf, oldleaves),
                                     new.leaves)
    b = zeros(Float64, new.N)
    we = SemQuadEvalWork(old.p + 1)
    if !has_coarsened
        M = semquad_mass(new)
        for lf in new.leaves
            ids = new.elem[lf]
            lm = leaf_metric(g, new, lf, fd)
            for qy in 1:fd.nq, qx in 1:fd.nq
                qx_l = fd.gl_x[qx]; qy_l = fd.gl_x[qy]
                w = quad_measure(lm, fd, qx, qy)
                S, T = global_logical(new, lf, qx_l, qy_l)
                lfo = locate_leaf_logical(old, S, T, oldleaves)
                xio, etao = leaf_ref(old, lfo, S, T)
                uq = _semquad_eval_ref!(we, old, uold, xio, etao, lfo)
                for j in 1:n, i in 1:n
                    k = (j - 1) * n + i
                    phi = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                    b[ids[k]] += w * phi * uq
                end
            end
        end
    else
        # Assemble common-refinement mass matrix `M` alongside `b` so coarsened
        # mapped leaves use the exact same fine-child quadrature for BOTH `M`
        # and `b` (exact Q_p reproduction + exact fine-measure conservation on
        # curved non-polynomial Jacobians).
        MI = Int[]; MJ = Int[]; MV = Float64[]
        sizehint!(MI, nv * nv * length(new.leaves))
        sizehint!(MJ, nv * nv * length(new.leaves))
        sizehint!(MV, nv * nv * length(new.leaves))
        Me = Matrix{Float64}(undef, nv, nv)
        phi_v = Vector{Float64}(undef, nv)
        for lf in new.leaves
            ids = new.elem[lf]
            fill!(Me, 0.0)
            if lf[1] < max_old_l && !_transfer_has_old_ancestor(lf, oldleaves) &&
               _transfer_l2_coarsen_leaf!(b, Me, lf, lf, ids, old, uold,
                                          oldleaves, max_old_l, fd_o, rule_new,
                                          false, g)
                @inbounds for col in 1:nv, row in 1:nv
                    v = Me[row, col]
                    v != 0.0 && (push!(MI, ids[row]); push!(MJ, ids[col]); push!(MV, v))
                end
                continue
            end
            lm = leaf_metric(g, new, lf, fd)
            @inbounds for qy in 1:fd.nq, qx in 1:fd.nq
                qx_l = fd.gl_x[qx]; qy_l = fd.gl_x[qy]
                w = quad_measure(lm, fd, qx, qy)
                S, T = global_logical(new, lf, qx_l, qy_l)
                lfo = locate_leaf_logical(old, S, T, oldleaves)
                xio, etao = leaf_ref(old, lfo, S, T)
                uq = _semquad_eval_ref!(we, old, uold, xio, etao, lfo)
                wu = w * uq
                for j in 1:n
                    py = fd.phi_v[j, qy]
                    off = (j - 1) * n
                    for i in 1:n
                        pn = fd.phi_v[i, qx] * py
                        phi_v[off + i] = pn
                        b[ids[off + i]] += wu * pn
                    end
                end
                for col in 1:nv
                    wc = w * phi_v[col]
                    for row in 1:nv
                        Me[row, col] += wc * phi_v[row]
                    end
                end
            end
            @inbounds for col in 1:nv, row in 1:nv
                v = Me[row, col]
                v != 0.0 && (push!(MI, ids[row]); push!(MJ, ids[col]); push!(MV, v))
            end
        end
        M = sparse(MI, MJ, MV, new.N, new.N)
    end
    # The walls are the level sets of the physical height: a node is free when
    # its height is strictly inside the layer (box: `y`, exactly the historical
    # comparison through the `height` accessor).
    return _solve_l2_transfer(M, b, new, g, false, zero_walls, qt_new)
end
