# Geodynamic observables (Stage V3):
#   1. Consistent Boundary Flux (CBF) surface/CMB normal stress & dynamic
#      topography on CartesianBox and mapped geometries (PolarAnnulus, etc.)
#      following Zhong, Gurnis & Hulbert (1993, PEPI 78:1-8).
#   2. 2-D Cartesian (cosine / Fourier) and 2-D PolarAnnulus (cylindrical
#      harmonic) gravity & geoid anomalies + admittance, including exact
#      compensation by surface and CMB dynamic topography, computed directly
#      by Gauss leaf quadrature on 2:1-balanced AMR meshes (zero FFTW deps).
#   3. Surface plate-kinematic diagnostics: surface RMS/max velocity, mobility,
#      Tackley (2000) plateness P_80, L2 localization, and trench/ridge peak
#      convergence/divergence and boundary counts.

# ---------------------------------------------------------------------------
# Internal wall geometry & 1-D boundary mass helpers
# ---------------------------------------------------------------------------

# Collect all boundary leaves on `wall` (`:top` or `:bottom`), their unique
# wall node ids sorted monotonically by boundary coordinate `s` (x on
# CartesianBox; angle phi in [0, Phi) on PolarAnnulus; arc-length along
# generic mapped walls), outward unit normals at each wall node, and the 1-D
# SPD boundary mass matrix `M_w` plus nodal quadrature weights `w_node`.
function _wall_boundary_info(sq::SemQuad, wall::Symbol)
    wall in (:top, :bottom) ||
        throw(ArgumentError("wall must be :top or :bottom, got :$wall"))
    g = sq.geom
    n = sq.p + 1
    fd = make_fedata(sq.p, sq.p)
    sideb, sidet = nu_wall_sides(g)
    side = wall === :top ? sidet : sideb

    # Gather wall leaves and distinct wall nodes
    wleaves = NTuple{3,Int}[]
    node_set = Set{Int}()
    for lf in sq.leaves
        on_w = if g isa CartesianBox
            wall === :top ? (lf[3] == sq.ny0 * (1 << lf[1]) - 1) : (lf[3] == 0)
        else
            _on_logical_wall(lf, side, sq)
        end
        on_w || continue
        push!(wleaves, lf)
        ids = sq.elem[lf]
        if g isa CartesianBox
            row = wall === :top ? n : 1
            for i in 1:n
                push!(node_set, ids[(row - 1) * n + i])
            end
        else
            for ii in 1:n
                push!(node_set, _logical_wall_node(ids, n, side, ii))
            end
        end
    end
    nodes = collect(node_set)
    # Sort wall nodes monotonically along the boundary coordinate
    if g isa CartesianBox
        sort!(nodes; by=gid -> sq.coords[gid][1])
        s_coord = Float64[sq.coords[gid][1] for gid in nodes]
    elseif g isa PolarAnnulus || g isa FreeSurfaceAnnulus
        s_coord_raw = Vector{Float64}(undef, length(nodes))
        for (k, gid) in enumerate(nodes)
            c = sq.coords[gid]
            phi = atan(c[2], c[1])
            phi < -1.0e-12 && (phi += 2.0 * pi)
            abs(phi) < 1.0e-12 && (phi = 0.0)
            s_coord_raw[k] = phi
        end
        perm = sortperm(s_coord_raw)
        nodes = nodes[perm]
        R_wall = wall === :top ? g.R1 : g.R0
        s_coord = R_wall .* s_coord_raw[perm]
    elseif g isa AxisymmetricShell
        s_coord_raw = Vector{Float64}(undef, length(nodes))
        for (k, gid) in enumerate(nodes)
            c = sq.coords[gid]
            s_coord_raw[k] = atan(c[2], max(c[1], 0.0))
        end
        perm = sortperm(s_coord_raw)
        nodes = nodes[perm]
        R_wall = wall === :top ? g.R1 : g.R0
        s_coord = R_wall .* (s_coord_raw[perm] .- g.phi_min)
    else
        # Generic mapped boundary: sort by logical coordinate along wall
        sort!(nodes; by=gid -> begin
            x, y = sq.coords[gid]
            S, T = element_inverse(g, sq, x, y)
            (side === :yminus || side === :yplus) ? S : T
        end)
        s_coord = zeros(Float64, length(nodes))
        for k in 2:length(nodes)
            x0, y0 = sq.coords[nodes[k - 1]]
            x1, y1 = sq.coords[nodes[k]]
            s_coord[k] = s_coord[k - 1] + hypot(x1 - x0, y1 - y0)
        end
    end

    nw = length(nodes)
    loc = Dict{Int,Int}()
    sizehint!(loc, nw)
    for (k, gid) in enumerate(nodes)
        loc[gid] = k
    end

    # Assemble 1-D boundary mass matrix M_w (nw x nw), exact nodal quadrature
    # weights, and arc-length-weighted outward normals at wall nodes.
    Im = Int[]; Jm = Int[]; Vm = Float64[]
    sizehint!(Im, length(wleaves) * n * n)
    sizehint!(Jm, length(wleaves) * n * n)
    sizehint!(Vm, length(wleaves) * n * n)
    nx_acc = zeros(Float64, nw)
    ny_acc = zeros(Float64, nw)
    w_acc = zeros(Float64, nw)
    wall_len = 0.0

    for lf in wleaves
        ids = sq.elem[lf]
        if g isa CartesianBox
            hx = leaf_hx(sq, lf[1])
            row = wall === :top ? n : 1
            ny_out = wall === :top ? 1.0 : -1.0
            for qq in 1:fd.nq
                wq = 0.5 * hx * fd.gl_w[qq]
                wall_len += wq
                for i in 1:n
                    li = loc[ids[(row - 1) * n + i]]
                    pi = fd.phi_v[i, qq]
                    wpi = wq * pi
                    w_acc[li] += wpi
                    ny_acc[li] += wpi * ny_out
                    for j in 1:n
                        lj = loc[ids[(row - 1) * n + j]]
                        push!(Im, li); push!(Jm, lj); push!(Vm, wpi * fd.phi_v[j, qq])
                    end
                end
            end
        else
            fm = face_metric(g, sq, lf, side, fd)
            for qq in 1:fd.nq
                wq = face_weight(fm, fd, qq)
                nxq, nyq = face_normal(fm, qq)
                wall_len += wq
                for ii in 1:n
                    li = loc[_logical_wall_node(ids, n, side, ii)]
                    pi = fd.phi_v[ii, qq]
                    wpi = wq * pi
                    w_acc[li] += wpi
                    nx_acc[li] += wpi * nxq
                    ny_acc[li] += wpi * nyq
                    for jj in 1:n
                        lj = loc[_logical_wall_node(ids, n, side, jj)]
                        push!(Im, li); push!(Jm, lj); push!(Vm, wpi * fd.phi_v[jj, qq])
                    end
                end
            end
        end
    end

    Mw = sparse(Im, Jm, Vm, nw, nw)
    nx = Vector{Float64}(undef, nw)
    ny = Vector{Float64}(undef, nw)
    if g isa CartesianBox
        fill!(nx, 0.0)
        fill!(ny, wall === :top ? 1.0 : -1.0)
    elseif g isa PolarAnnulus || g isa AxisymmetricShell
        sgn = wall === :top ? 1.0 : -1.0
        for (k, gid) in enumerate(nodes)
            x, y = sq.coords[gid]
            r = hypot(x, y)
            nx[k] = sgn * x / r
            ny[k] = sgn * y / r
        end
    else
        # Includes `FreeSurfaceBox`, `FreeSurfaceAnnulus`, `CurvedBox`, `AffineBox`:
        # preserve the true deformed surface normal slope from face metrics.
        for k in 1:nw
            mag = hypot(nx_acc[k], ny_acc[k])
            if mag > 0.0
                nx[k] = nx_acc[k] / mag
                ny[k] = ny_acc[k] / mag
            else
                nx[k] = 0.0
                ny[k] = wall === :top ? 1.0 : -1.0
            end
        end
    end
    x_w = Float64[sq.coords[gid][1] for gid in nodes]
    y_w = Float64[sq.coords[gid][2] for gid in nodes]
    return (nodes=nodes, loc=loc, wleaves=wleaves, side=side,
            s=s_coord, x=x_w, y=y_w, nx=nx, ny=ny,
            Mw=Mw, w_node=w_acc, wall_length=wall_len)
end

# Apply the transpose hanging-node prolongation operator `C_hang' * r` in-place
# to a scalar weak-form residual vector `r` on a 2:1 AMR mesh (zero-op when
# `cons` is empty, preserving uniform-mesh bitwise behaviour).
function _restrict_hanging_residual!(r::Vector{Float64}, sq::SemQuad, qt::Quadtree)
    cons = semquad_constraints(sq, qt)
    isempty(cons) && return r
    for slave in sort!(collect(keys(cons)))
        rs = r[slave]
        rs == 0.0 && continue
        r[slave] = 0.0
        ms, ws = cons[slave]
        @inbounds for k in eachindex(ms)
            r[ms[k]] += ws[k] * rs
        end
    end
    return r
end

# Apply `C_hang'` component-wise to a 2-component velocity residual `[rx; ry]`.
function _restrict_hanging_residual_vel!(r::Vector{Float64}, su::SemQuad, qt::Quadtree)
    cons = semquad_constraints(su, qt)
    isempty(cons) && return r
    nu = su.N
    for slave in sort!(collect(keys(cons)))
        rx = r[slave]
        ry = r[nu + slave]
        (rx == 0.0 && ry == 0.0) && continue
        r[slave] = 0.0
        r[nu + slave] = 0.0
        ms, ws = cons[slave]
        @inbounds for k in eachindex(ms)
            m = ms[k]; w = ws[k]
            r[m] += w * rx
            r[nu + m] += w * ry
        end
    end
    return r
end

# Assemble the unreduced Stokes volume load vector `fv` (length `2 * su.N`)
# matching `assemble_semquad_stokes_var` for arbitrary body force `(fx, fz)`
# and optional elastic stress `(txx, tyy, txy)`.
function _assemble_stokes_volume_load(ss::SemStokes, fx::Function, fz::Function;
                                      elastic_stress=nothing)
    su = ss.su
    g = su.geom
    p = su.p
    n = p + 1
    nu = su.N
    fd = make_fedata(p, ss.sp.p)
    fv = zeros(Float64, 2 * nu)
    has_el = elastic_stress !== nothing
    esx = has_el ? elastic_stress[1]::Vector{Float64} : Float64[]
    esy = has_el ? elastic_stress[2]::Vector{Float64} : Float64[]
    esz = has_el ? elastic_stress[3]::Vector{Float64} : Float64[]
    if g isa CartesianBox
        for lf in su.leaves
            hx = leaf_hx(su, lf[1]); hy = leaf_hy(su, lf[1])
            x0 = lf[2] * hx; y0 = lf[3] * hy
            ids = su.elem[lf]
            for qy in 1:fd.nq, qx in 1:fd.nq
                w = 0.25 * hx * hy * fd.gl_w[qx] * fd.gl_w[qy]
                x = x0 + 0.5 * (fd.gl_x[qx] + 1.0) * hx
                y = y0 + 0.5 * (fd.gl_x[qy] + 1.0) * hy
                fxq = Float64(fx(x, y))
                fzq = Float64(fz(x, y))
                sxx = 0.0; syy = 0.0; sxy = 0.0
                if has_el
                    @inbounds for j in 1:n, i in 1:n
                        b = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                        gid = ids[(j - 1) * n + i]
                        sxx += esx[gid] * b
                        syy += esy[gid] * b
                        sxy += esz[gid] * b
                    end
                end
                @inbounds for j in 1:n, i in 1:n
                    gid = ids[(j - 1) * n + i]
                    b = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                    fv[gid] += w * fxq * b
                    fv[nu + gid] += w * fzq * b
                    if has_el
                        gx = fd.dphi_v[i, qx] * fd.phi_v[j, qy] * (2.0 / hx)
                        gz = fd.phi_v[i, qx] * fd.dphi_v[j, qy] * (2.0 / hy)
                        fv[gid] -= w * (sxx * gx + sxy * gz)
                        fv[nu + gid] -= w * (sxy * gx + syy * gz)
                    end
                end
            end
        end
    else
        for lf in su.leaves
            lm = leaf_metric(g, su, lf, fd)
            ids = su.elem[lf]
            for qy in 1:fd.nq, qx in 1:fd.nq
                w = quad_measure(lm, fd, qx, qy)
                x, y = quad_point(lm, su, lf, fd, qx, qy)
                fxq = Float64(fx(x, y))
                fzq = Float64(fz(x, y))
                sxx = 0.0; syy = 0.0; sxy = 0.0
                if has_el
                    @inbounds for j in 1:n, i in 1:n
                        b = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                        gid = ids[(j - 1) * n + i]
                        sxx += esx[gid] * b
                        syy += esy[gid] * b
                        sxy += esz[gid] * b
                    end
                end
                is_axisym_el = g isa AxisymmetricShell
                @inbounds for j in 1:n, i in 1:n
                    gid = ids[(j - 1) * n + i]
                    b = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                    fv[gid] += w * fxq * b
                    fv[nu + gid] += w * fzq * b
                    if has_el
                        gx, gz = basis_grad(lm, fd, qx, qy, i, j)
                        if is_axisym_el
                            fv[gid] -= w * (sxx * gx + sxy * gz - (sxx + syy) * (b / x))
                        else
                            fv[gid] -= w * (sxx * gx + sxy * gz)
                        end
                        fv[nu + gid] -= w * (sxy * gx + syy * gz)
                    end
                end
            end
        end
    end
    return fv
end
