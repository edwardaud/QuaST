# Stage V5: High-Resolution Eulerian Compositional Transport
#
# Provides two complementary Eulerian compositional field solvers that plug into
# the same compositional buoyancy/viscosity/MaterialModel interface as Stage U2
# PIC tracers (enabling direct Eulerian-vs-Lagrangian cross-verification on
# benchmarks such as van Keken et al. 1997):
#
#   1. Locally conservative Discontinuous Galerkin SEM (`DGField`):
#      - Nodal Q_p GLL polynomial per quadtree leaf with exact diagonal GLL
#        mass matrix M_{ij} = w_i w_j detJ(xi_i, xi_j).
#      - Weak conservative volume integral + local Lax-Friedrichs / exact upwind
#        mortar face flux reusing `face_pairs(qt, sq.geom)` across conforming,
#        2:1 non-conforming AMR, curved/mapped, and periodic-seam faces.
#      - 3rd-order Shu-Osher SSP-RK3 explicit time integration with automatic
#        CFL substepping.
#      - Zhang & Shu (2010, JCP 229:3091-3120) cell-mean-preserving bound
#        limiter enforcing strict `[C_min, C_max]` bounds without sacrificing
#        high-order accuracy or local/global mass conservation (< 1e-14).
#      - Exact locally conservative 1->4 prolongation & 4->1 L2 coarsening for
#        AMR (`transfer_dg_field`).
#
#   2. Continuous CG-SEM + Scalar Entropy Viscosity (`solve_semquad_composition_ev`):
#      - Implicit BDF2 / backward-Euler transport on `SemQuad` with generalized
#        Kronbichler et al. (2012) scalar entropy viscosity + optional physical
#        diffusivity `kappa >= 0` on both `CartesianBox` and mapped geometries.

# ---------------------------------------------------------------------------
# 1. DGField type & constructors
# ---------------------------------------------------------------------------

"""
    DGField

Locally conservative Discontinuous Galerkin (`Q_p` GLL nodal) compositional
field living on the leaves of a 2:1-balanced quadtree (`CartesianBox`,
`CurvedBox`, `PolarAnnulus` wedge/periodic ring, or `FreeSurfaceBox`).

`vals` is a `(p+1)^2 x nleaf` matrix whose column `li` holds the GLL nodal
values of leaf `leaves[li]` in the standard `(j-1)*(p+1) + i` order.
"""
mutable struct DGField
    p::Int
    n::Int
    leaves::Vector{NTuple{3,Int}}
    leaf_index::Dict{NTuple{3,Int},Int}
    vals::Matrix{Float64}
    name::String
    bounds::Tuple{Float64,Float64}
end

# Precompute exact 1-D reference mass matrix M1d[a, b] = int_{-1}^1 l_a(xi) l_b(xi) dxi
# and its inverse using Gauss-Legendre quadrature (fd.nq = p + 2 >= p + 1 -> exact!).
function _dg_mass_1d(fd::FEData)
    n = size(fd.phi_v, 1)
    nq = fd.nq
    M1d = zeros(Float64, n, n)
    @inbounds for q in 1:nq
        wq = fd.gl_w[q]
        for b in 1:n
            wb = wq * fd.phi_v[b, q]
            for a in 1:n
                M1d[a, b] += wb * fd.phi_v[a, q]
            end
        end
    end
    return M1d, Matrix{Float64}(inv(Symmetric(M1d)))
end

# Exact (p+1)^2 x (p+1)^2 leaf mass matrix for a mapped geometry using `fd`,
# optionally weighted by an ALA reference density `rho_fun(x, y)`.
function _dg_mapped_mass_matrix(g::AbstractGeometry, sq::SemQuad,
                                lf::NTuple{3,Int}, fd::FEData;
                                rho_fun::Union{Nothing,Function}=nothing)
    n = sq.p + 1
    nv = n * n
    nq = fd.nq
    lm = leaf_metric(g, sq, lf, fd)
    Me = zeros(Float64, nv, nv)
    phi = Vector{Float64}(undef, nv)
    @inbounds for qy in 1:nq, qx in 1:nq
        w = quad_measure(lm, fd, qx, qy)
        if rho_fun !== nothing
            xq, yq = quad_point(lm, sq, lf, fd, qx, qy)
            w *= Float64(rho_fun(xq, yq))
        end
        for j in 1:n
            py = fd.phi_v[j, qy]
            off = (j - 1) * n
            for i in 1:n
                phi[off + i] = fd.phi_v[i, qx] * py
            end
        end
        for l in 1:nv
            wl = w * phi[l]
            for k in 1:nv
                Me[k, l] += wl * phi[k]
            end
        end
    end
    return Me
end

# Exact per-leaf nodal integral weights `M[k, li] = int_{K_li} rho(x,y) phi_k dV`
# so that `sum_k M[k, li] * C[k, li] == int_{K_li} rho * C dV == 1^T M_{e,rho} C`
# to machine precision on both `CartesianBox` and every curved/mapped geometry.
function _dg_leaf_masses(sq::SemQuad, leaves::Vector{NTuple{3,Int}};
                         rho_fun::Union{Nothing,Function}=nothing)
    g = sq.geom
    rule = gll_rule_cached(sq.p)
    n = sq.p + 1
    nv = n * n
    nl = length(leaves)
    M = Matrix{Float64}(undef, nv, nl)
    if g isa CartesianBox && rho_fun === nothing
        @inbounds for li in 1:nl
            lf = leaves[li]
            wfac = 0.25 * leaf_hx(sq, lf[1]) * leaf_hy(sq, lf[1])
            for j in 1:n, i in 1:n
                M[(j - 1) * n + i, li] = wfac * rule.weights[i] * rule.weights[j]
            end
        end
    else
        fd = make_fedata(sq.p, max(sq.p - 1, 1))
        nq = fd.nq
        fill!(M, 0.0)
        if g isa CartesianBox
            rf = rho_fun::Function
            @inbounds for li in 1:nl
                lf = leaves[li]
                hx = leaf_hx(sq, lf[1]); hy = leaf_hy(sq, lf[1])
                x0 = lf[2] * hx; y0 = lf[3] * hy
                wfac = 0.25 * hx * hy
                for qy in 1:nq
                    yq = y0 + 0.5 * (fd.gl_x[qy] + 1.0) * hy
                    wy = wfac * fd.gl_w[qy]
                    for qx in 1:nq
                        xq = x0 + 0.5 * (fd.gl_x[qx] + 1.0) * hx
                        w = wy * fd.gl_w[qx] * Float64(rf(xq, yq))
                        for j in 1:n
                            wjy = w * fd.phi_v[j, qy]
                            off = (j - 1) * n
                            for i in 1:n
                                M[off + i, li] += wjy * fd.phi_v[i, qx]
                            end
                        end
                    end
                end
            end
        else
            @inbounds for li in 1:nl
                lf = leaves[li]
                lm = leaf_metric(g, sq, lf, fd)
                for qy in 1:nq, qx in 1:nq
                    w = quad_measure(lm, fd, qx, qy)
                    if rho_fun !== nothing
                        xq, yq = quad_point(lm, sq, lf, fd, qx, qy)
                        w *= Float64(rho_fun(xq, yq))
                    end
                    for j in 1:n
                        wy = w * fd.phi_v[j, qy]
                        off = (j - 1) * n
                        for i in 1:n
                            M[off + i, li] += wy * fd.phi_v[i, qx]
                        end
                    end
                end
            end
        end
    end
    return M
end

# Exact per-leaf density-weighted inverse mass matrices `M_{K,rho}^{-1}` for
# compressible anelastic (`div(rho_bar u) = 0`) DG transport (`V2-P0-08`).
function _dg_weighted_mass_inv(sq::SemQuad, leaves::Vector{NTuple{3,Int}},
                               fd::FEData, rho_fun::Function)
    g = sq.geom
    is_box = g isa CartesianBox
    n = sq.p + 1
    nv = n * n
    nq = fd.nq
    nl = length(leaves)
    out = Vector{Matrix{Float64}}(undef, nl)
    Me = Matrix{Float64}(undef, nv, nv)
    phi = Vector{Float64}(undef, nv)
    @inbounds for li in 1:nl
        lf = leaves[li]
        fill!(Me, 0.0)
        if is_box
            hx = leaf_hx(sq, lf[1]); hy = leaf_hy(sq, lf[1])
            x0 = lf[2] * hx; y0 = lf[3] * hy
            wfac = 0.25 * hx * hy
            for qy in 1:nq
                yq = y0 + 0.5 * (fd.gl_x[qy] + 1.0) * hy
                wy = wfac * fd.gl_w[qy]
                for qx in 1:nq
                    xq = x0 + 0.5 * (fd.gl_x[qx] + 1.0) * hx
                    w = wy * fd.gl_w[qx] * Float64(rho_fun(xq, yq))
                    for j in 1:n
                        py = fd.phi_v[j, qy]
                        off = (j - 1) * n
                        for i in 1:n
                            phi[off + i] = fd.phi_v[i, qx] * py
                        end
                    end
                    for l in 1:nv
                        wl = w * phi[l]
                        for k in 1:nv
                            Me[k, l] += wl * phi[k]
                        end
                    end
                end
            end
        else
            lm = leaf_metric(g, sq, lf, fd)
            for qy in 1:nq, qx in 1:nq
                xq, yq = quad_point(lm, sq, lf, fd, qx, qy)
                w = quad_measure(lm, fd, qx, qy) * Float64(rho_fun(xq, yq))
                for j in 1:n
                    py = fd.phi_v[j, qy]
                    off = (j - 1) * n
                    for i in 1:n
                        phi[off + i] = fd.phi_v[i, qx] * py
                    end
                end
                for l in 1:nv
                    wl = w * phi[l]
                    for k in 1:nv
                        Me[k, l] += wl * phi[k]
                    end
                end
            end
        end
        out[li] = Matrix{Float64}(inv(Symmetric(Me)))
    end
    return out
end

"""
    init_dg_field(sq::SemQuad, init_fun::Function; name="C",
                  bounds=(0.0, 1.0), project=false, nq_project=6) -> DGField

Initialize a discontinuous Galerkin [`DGField`](@ref) on `sq`.  With
`project = false` (default), samples `init_fun(x, y)` at every leaf's
`(p+1)^2` physical GLL nodes.  With `project = true`, computes the exact
sub-cell `nq_project x nq_project` Gauss–Legendre `L^2` projection onto each
leaf's `Q_p` GLL basis (followed by Zhang–Shu bound limiting), accurately
capturing sub-cell discontinuous interfaces and exact initial volume fractions.
Works on `CartesianBox` and all mapped geometries (including periodic annulus
rings and `FreeSurfaceBox`).
"""
function init_dg_field(sq::SemQuad, init_fun::Function;
                       name::AbstractString="C",
                       bounds::Tuple{Real,Real}=(0.0, 1.0),
                       project::Bool=false,
                       nq_project::Int=6)
    blo = Float64(bounds[1]); bhi = Float64(bounds[2])
    blo <= bhi || throw(ArgumentError("init_dg_field: bounds[1] ($blo) > bounds[2] ($bhi)"))
    nq_project >= sq.p + 1 ||
        throw(ArgumentError("init_dg_field: nq_project ($nq_project) must be >= sq.p + 1 ($(sq.p + 1))"))
    p = sq.p
    n = p + 1
    nv = n * n
    leaves = copy(sq.leaves)
    nl = length(leaves)
    lidx = Dict{NTuple{3,Int},Int}()
    sizehint!(lidx, nl)
    vals = Matrix{Float64}(undef, nv, nl)
    g = sq.geom
    rule = gll_rule_cached(p)
    if !project
        @inbounds for li in 1:nl
            lf = leaves[li]
            lidx[lf] = li
            for j in 1:n
                eta = rule.nodes[j]
                for i in 1:n
                    xi = rule.nodes[i]
                    x, y = element_map(g, sq, lf, xi, eta)
                    vals[(j - 1) * n + i, li] = Float64(init_fun(x, y))
                end
            end
        end
        return DGField(p, n, leaves, lidx, vals, String(name), (blo, bhi))
    end
    gx, gw = gauss_legendre(nq_project)
    phi_tab = [lagrange_values(rule, gx[q]) for q in 1:nq_project]
    fd = make_fedata(p, max(p - 1, 1))
    _, Minv1d = _dg_mass_1d(fd)
    M = _dg_leaf_masses(sq, leaves)
    rhs_e = Vector{Float64}(undef, nv)
    tmp_m = Matrix{Float64}(undef, n, n)
    @inbounds for li in 1:nl
        lf = leaves[li]
        lidx[lf] = li
        fill!(rhs_e, 0.0)
        if g isa CartesianBox
            wfac = 0.25 * leaf_hx(sq, lf[1]) * leaf_hy(sq, lf[1])
            for qy in 1:nq_project
                eta = gx[qy]
                py = phi_tab[qy]
                wy = gw[qy] * wfac
                for qx in 1:nq_project
                    xi = gx[qx]
                    x, y = element_map(g, sq, lf, xi, eta)
                    w = wy * gw[qx] * Float64(init_fun(x, y))
                    px = phi_tab[qx]
                    for j in 1:n
                        wj = w * py[j]
                        off = (j - 1) * n
                        for i in 1:n
                            rhs_e[off + i] += wj * px[i]
                        end
                    end
                end
            end
            iwfac = 1.0 / wfac
            for j in 1:n, i in 1:n
                s = 0.0
                for a in 1:n
                    s += Minv1d[i, a] * rhs_e[(j - 1) * n + a]
                end
                tmp_m[i, j] = s
            end
            for j in 1:n, i in 1:n
                s = 0.0
                for b in 1:n
                    s += tmp_m[i, b] * Minv1d[j, b]
                end
                vals[(j - 1) * n + i, li] = iwfac * s
            end
        else
            for qy in 1:nq_project
                eta = gx[qy]
                py = phi_tab[qy]
                wy = gw[qy]
                for qx in 1:nq_project
                    xi = gx[qx]
                    x, y = element_map(g, sq, lf, xi, eta)
                    _, detJ = element_jacobian(g, sq, lf, xi, eta)
                    w = detJ * measure_weight(g, x, y) * wy * gw[qx] * Float64(init_fun(x, y))
                    px = phi_tab[qx]
                    for j in 1:n
                        wj = w * py[j]
                        off = (j - 1) * n
                        for i in 1:n
                            rhs_e[off + i] += wj * px[i]
                        end
                    end
                end
            end
            Me = _dg_mapped_mass_matrix(g, sq, lf, fd)
            sol = Symmetric(Me) \ rhs_e
            for k in 1:nv
                vals[k, li] = sol[k]
            end
        end
    end
    dg = DGField(p, n, leaves, lidx, vals, String(name), (blo, bhi))
    dg_limit_bounds!(dg, sq; bounds=(blo, bhi), masses=M, conserve_mass=true)
    return dg
end

"""
    dg_mass(dg::DGField, sq::SemQuad; rho_fun=nothing) -> Float64

Compute the exact integrated total mass `int_Omega C dV` (or density-weighted
mass `int_Omega rho(x, y) C dV` when `rho_fun !== nothing`) of `dg` on `sq`.
"""
function dg_mass(dg::DGField, sq::SemQuad;
                 rho_fun::Union{Nothing,Function}=nothing)
    M = _dg_leaf_masses(sq, dg.leaves; rho_fun=rho_fun)
    tot = 0.0
    @inbounds for idx in eachindex(M)
        tot += M[idx] * dg.vals[idx]
    end
    return tot
end

"""
    dg_entrainment(dg::DGField, sq::SemQuad; y_above=0.2) -> Float64

Compute the van Keken et al. (1997) entrainment diagnostic directly on a
[`DGField`](@ref): the fraction of total compositional mass residing above
physical height `y_above` (i.e. `int_{h > y_above} C dV / int_Omega C dV`).
"""
function dg_entrainment(dg::DGField, sq::SemQuad; y_above::Float64=0.2)
    g = sq.geom
    n = dg.n
    if !(g isa CartesianBox)
        # On mapped geometries (especially AxisymmetricShell at p=3,4 where
        # polar row-sum lumped weights are strictly negative), integrate over
        # interior Gauss-Legendre points with strictly positive quad_measure.
        fd = make_fedata(dg.p, max(dg.p - 1, 1))
        nq = fd.nq
        num = 0.0
        den = 0.0
        @inbounds for li in eachindex(dg.leaves)
            lf = dg.leaves[li]
            lm = leaf_metric(g, sq, lf, fd)
            for qy in 1:nq, qx in 1:nq
                w = quad_measure(lm, fd, qx, qy)
                cq = 0.0
                for j in 1:n
                    py = fd.phi_v[j, qy]
                    off = (j - 1) * n
                    for i in 1:n
                        cq += dg.vals[off + i, li] * fd.phi_v[i, qx] * py
                    end
                end
                mc = w * cq
                den += mc
                x, y = quad_point(lm, sq, lf, fd, qx, qy)
                height(g, x, y) > y_above && (num += mc)
            end
        end
        return abs(den) > 1.0e-30 ? num / den : 0.0
    end
    # Use interior Gauss-Legendre quadrature on CartesianBox (matching the
    # mapped branch and `semquad_entrainment`) so conforming horizontal faces
    # aligned with `y == y_above` never drop boundary GLL weights (`V6-P1-12b`).
    fd = make_fedata(dg.p, dg.p)
    nq = fd.nq
    num = 0.0
    den = 0.0
    @inbounds for li in eachindex(dg.leaves)
        lf = dg.leaves[li]
        hx = leaf_hx(sq, lf[1])
        hy = leaf_hy(sq, lf[1])
        y0 = lf[3] * hy
        for qy in 1:nq
            y = y0 + 0.5 * (fd.gl_x[qy] + 1.0) * hy
            wy = 0.25 * hx * hy * fd.gl_w[qy]
            above = y > y_above
            for qx in 1:nq
                w = wy * fd.gl_w[qx]
                cq = 0.0
                for j in 1:n
                    py = fd.phi_v[j, qy]
                    off = (j - 1) * n
                    for i in 1:n
                        cq += dg.vals[off + i, li] * fd.phi_v[i, qx] * py
                    end
                end
                mc = w * cq
                den += mc
                above && (num += mc)
            end
        end
    end
    return abs(den) > 1.0e-30 ? num / den : 0.0
end

"""
    dg_to_semquad(dg::DGField, sq::SemQuad, qt::Quadtree;
                  clamp_bounds=nothing) -> Vector{Float64}

Project a discontinuous [`DGField`](@ref) onto continuous `SemQuad` nodal values
via lumped GLL mass averaging (preserving the global integral `sum_i M_i C_i`
on conforming meshes).  On `AxisymmetricShell` (where exact GL row-sum mass
weights at polar nodes become strictly negative for `p >= 3`), uses strictly
non-negative collocated GLL nodal weights with a positive bare-Jacobian
fallback at `R = 0`.  Optional `clamp_bounds = (lo, hi)` clamps the projected
nodal values.
"""
function dg_to_semquad(dg::DGField, sq::SemQuad, qt::Quadtree;
                       clamp_bounds::Union{Nothing,Tuple{Real,Real}}=nothing)
    g = sq.geom
    nv = dg.n * dg.n
    out = Vector{Float64}(undef, sq.N)
    if g isa AxisymmetricShell
        rule = gll_rule_cached(dg.p)
        n = dg.n
        num = zeros(Float64, sq.N)
        den = zeros(Float64, sq.N)
        num_b = zeros(Float64, sq.N)
        den_b = zeros(Float64, sq.N)
        @inbounds for li in eachindex(dg.leaves)
            lf = dg.leaves[li]
            ids = sq.elem[lf]
            for j in 1:n
                eta = rule.nodes[j]
                wj = rule.weights[j]
                off = (j - 1) * n
                for i in 1:n
                    xi = rule.nodes[i]
                    k = off + i
                    gid = ids[k]
                    _, dj = element_jacobian(g, sq, lf, xi, eta)
                    x, y = element_map(g, sq, lf, xi, eta)
                    wb = rule.weights[i] * wj * dj
                    wm = wb * measure_weight(g, x, y)
                    v = dg.vals[k, li]
                    num[gid] += wm * v
                    den[gid] += wm
                    num_b[gid] += wb * v
                    den_b[gid] += wb
                end
            end
        end
        @inbounds for gid in 1:sq.N
            out[gid] = den[gid] > 0.0 ? (num[gid] / den[gid]) :
                       (den_b[gid] > 0.0 ? (num_b[gid] / den_b[gid]) : 0.0)
        end
    else
        M = _dg_leaf_masses(sq, dg.leaves)
        num = zeros(Float64, sq.N)
        den = zeros(Float64, sq.N)
        @inbounds for li in eachindex(dg.leaves)
            lf = dg.leaves[li]
            ids = sq.elem[lf]
            for k in 1:nv
                gid = ids[k]
                mk = M[k, li]
                num[gid] += mk * dg.vals[k, li]
                den[gid] += mk
            end
        end
        @inbounds for gid in 1:sq.N
            out[gid] = den[gid] > 0.0 ? num[gid] / den[gid] : 0.0
        end
    end
    # Enforce hanging-node conformity (and strict bounds simultaneously when
    # `clamp_bounds !== nothing`) so continuous evaluations stay C^0 and bounded.
    cons = semquad_constraints(sq, qt)
    if clamp_bounds !== nothing
        lo = Float64(clamp_bounds[1]); hi = Float64(clamp_bounds[2])
        _enforce_hanging_c0_bounded!(out, sq, cons, lo, hi)
    else
        for (slave, (masters, weights)) in cons
            s = 0.0
            @inbounds for j in eachindex(masters)
                s += weights[j] * out[masters[j]]
            end
            out[slave] = s
        end
    end
    return out
end
