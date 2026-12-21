# Geometry metrics: leaf/face metrics, quadrature-loop accessors, map curvature
# and the geometry metric cache.  Included after the geometry types and map
# files; the cache entry field types are defined in this file.
# ---------------------------------------------------------------------------
# 5. Leaf metric and the quadrature-loop accessors
# ---------------------------------------------------------------------------

"""
    BoxLeafMetric

The box metric: the seven scalars every box kernel reads, built once per leaf
and constant across the leaf.  `ihx = 2.0/hx`, `ihy = 2.0/hy` (the literal
reciprocals the code forms today) and `wfac = 0.25*hx*hy` (the volume factor
`0.25*hx*hy` in its historical association).  See GEOM_DESIGN E4/E5.
"""
struct BoxLeafMetric
    x0::Float64
    y0::Float64
    hx::Float64
    hy::Float64
    ihx::Float64
    ihy::Float64
    wfac::Float64
end

@inline function leaf_metric(::CartesianBox, lay, lf::NTuple{3,Int})
    hx = leaf_hx(lay, lf[1])
    hy = leaf_hy(lay, lf[1])
    x0 = lf[2] * hx
    y0 = lf[3] * hy
    return BoxLeafMetric(x0, y0, hx, hy, 2.0 / hx, 2.0 / hy, 0.25 * hx * hy)
end

# The quadrature-rule form of the box metric is the historical seven scalars
# (the 3-arg method), **not** a mapped metric built from the box map: the cold
# measure helpers (e.g. `leaf_measure`) can be called on a box geometry and must
# keep the box's historical values.  No production box kernel reaches this
# (the box bodies use the 3-arg form directly).
@inline leaf_metric(g::CartesianBox, lay, lf::NTuple{3,Int}, ::FEData) =
    leaf_metric(g, lay, lf)

"""
    MappedLeafMetric

The mapped metric: flat leaf-major arrays over the `nq x nq` quadrature points,
built once per `(geometry, leaf, p, nq)` and only read in the kernel loops.
`jinv[1..4]` are the four `J^{-T}` components of [`jacobian_inverse`](@ref) in
the same order; `xq`/`yq` are the mapped quadrature points and `detJ` the
volume factor.  A mapped kernel indexes them flat (`(qy-1)*nq + qx`).
"""
struct MappedLeafMetric
    xq::Vector{Float64}
    yq::Vector{Float64}
    detJ::Vector{Float64}
    jinv::NTuple{4,Vector{Float64}}
    nq::Int
end

@inline _leaf_metric_index(m::MappedLeafMetric, qx::Int, qy::Int) =
    (qy - 1) * m.nq + qx

"""
    leaf_metric(g, lay, lf, fd) -> MappedLeafMetric

The mapped leaf metric of a non-box geometry at the `fd.nq x fd.nq` quadrature
points (the map, Jacobian and inverse are evaluated once per point; the kernels
only index the arrays).  The box path deliberately does not use this: its
methods are the seven `BoxLeafMetric` scalars.

Cut 5: the metric is **cached** per `(geometry, leaf-set, layout, p, nq)` (see
`_geom_cache` and the cache section below), so a warm mapped assembly
only reads precomputed arrays; the body below is the raw builder that fills a
cache entry.
"""
@inline function leaf_metric(g::AbstractGeometry, lay, lf::NTuple{3,Int},
                             fd::FEData)
    t = _geom_cache(g, lay, fd)
    lm = @atomic :acquire t.lm
    lm === nothing && (lm = _ensure_leaf_metrics!(t))
    return (lm::Vector{MappedLeafMetric})[t.index[lf]]
end

# Raw builder of one mapped leaf metric; only the cache fill calls it, so a
# mapped assembly does not rebuild it per call (GEOM_DESIGN §2.5).
function _build_mapped_leaf_metric(g::AbstractGeometry, lay,
                                   lf::NTuple{3,Int}, fd::FEData)
    nq = fd.nq
    n2 = nq * nq
    xq = Vector{Float64}(undef, n2)
    yq = Vector{Float64}(undef, n2)
    detJ = Vector{Float64}(undef, n2)
    j11 = Vector{Float64}(undef, n2)
    j12 = Vector{Float64}(undef, n2)
    j21 = Vector{Float64}(undef, n2)
    j22 = Vector{Float64}(undef, n2)
    @inbounds for qy in 1:nq, qx in 1:nq
        k = (qy - 1) * nq + qx
        xi = fd.gl_x[qx]
        eta = fd.gl_x[qy]
        S, T = global_logical(lay, lf, xi, eta)
        x, y = logical_map(g, S, T)
        J, dj = element_jacobian(g, lay, lf, xi, eta)
        inv = _jacobian_inverse_from_jac(J, dj)
        xq[k] = x
        yq[k] = y
        detJ[k] = dj * measure_weight(g, x, y)
        j11[k] = inv[1]
        j12[k] = inv[2]
        j21[k] = inv[3]
        j22[k] = inv[4]
    end
    return MappedLeafMetric(xq, yq, detJ, (j11, j12, j21, j22), nq)
end

"""
    quad_weight(m, fd, qx, qy) -> Float64

Volume weight of quadrature point `(qx,qy)`: `det J` for a mapped metric, the
stored `wfac` for a box metric (which the caller multiplies by the rule
weights), i.e. the historical `0.25*hx*hy*gl_w[qx]*gl_w[qy]` (GEOM_DESIGN E4).
"""
@inline quad_weight(m::BoxLeafMetric, fd::FEData, qx::Int, qy::Int) =
    m.wfac * fd.gl_w[qx] * fd.gl_w[qy]
@inline quad_weight(m::MappedLeafMetric, fd::FEData, qx::Int, qy::Int) =
    m.detJ[_leaf_metric_index(m, qx, qy)]

"""
    quad_measure(m, fd, qx, qy) -> Float64

The **fully weighted** quadrature volume measure `|det J| * gl_w[qx] * gl_w[qy]`
— the single quantity a volume quadrature loop sums.  The box method is the
historical expression of GEOM_DESIGN E4, `wfac * gl_w[qx] * gl_w[qy]` with
`wfac = 0.25*hx*hy` (the same operand and association as
`0.25*hx*hy*gl_w[qx]*gl_w[qy]`).

*Cut-2 interface note.*  `quad_weight` above is **not** interchangeable between
the two metric types: its box method keeps the historical E4 form, which already
contains the rule weights, because G266 pins it bit for bit against
`0.25*hx*hy*gl_w`; its mapped method returns the bare `detJ`, as the cut-1
docstring states.  A generic kernel that must run on both metrics therefore
uses this accessor, which includes the rule weights on both sides.  The two
accessors are pinned separately: `quad_weight` by G266 (per-metric historical
form), `quad_measure` by the cut-2 gates (assembled operators).
"""
@inline quad_measure(m::BoxLeafMetric, fd::FEData, qx::Int, qy::Int) =
    m.wfac * fd.gl_w[qx] * fd.gl_w[qy]
@inline quad_measure(m::MappedLeafMetric, fd::FEData, qx::Int, qy::Int) =
    m.detJ[_leaf_metric_index(m, qx, qy)] * fd.gl_w[qx] * fd.gl_w[qy]

"""
    quad_point(m, lay, lf, fd, qx, qy) -> (x, y)

Physical quadrature point.  The box method is the historical point map
(GEOM_DESIGN E3); the mapped method returns the precomputed array entry.
"""
@inline function quad_point(m::BoxLeafMetric, lay, lf::NTuple{3,Int},
                            fd::FEData, qx::Int, qy::Int)
    return (m.x0 + 0.5 * (fd.gl_x[qx] + 1.0) * m.hx,
            m.y0 + 0.5 * (fd.gl_x[qy] + 1.0) * m.hy)
end
@inline function quad_point(m::MappedLeafMetric, lay, lf::NTuple{3,Int},
                            fd::FEData, qx::Int, qy::Int)
    k = _leaf_metric_index(m, qx, qy)
    return (m.xq[k], m.yq[k])
end

"""
    basis_grad(m, fd, qx, qy, i, j) -> (gx, gz)

Physical gradient of the tensor-product basis function `(i,j)` at the
quadrature point `(qx,qy)`.  The box method is `dphi*phi*ihx`,
`phi*dphi*ihy` in that exact association (GEOM_DESIGN E5); the mapped method is
the chain rule, `Jinv11*dphi*phi + Jinv12*phi*dphi` per component.
"""
@inline function basis_grad(m::BoxLeafMetric, fd::FEData, qx::Int, qy::Int,
                            i::Int, j::Int)
    return (fd.dphi_v[i, qx] * fd.phi_v[j, qy] * m.ihx,
            fd.phi_v[i, qx] * fd.dphi_v[j, qy] * m.ihy)
end
@inline function basis_grad(m::MappedLeafMetric, fd::FEData, qx::Int, qy::Int,
                            i::Int, j::Int)
    k = _leaf_metric_index(m, qx, qy)
    dxi = fd.dphi_v[i, qx] * fd.phi_v[j, qy]
    deta = fd.phi_v[i, qx] * fd.dphi_v[j, qy]
    gx = dxi * m.jinv[1][k] + deta * m.jinv[2][k]
    gz = dxi * m.jinv[3][k] + deta * m.jinv[4][k]
    return (gx, gz)
end

"""
    basis_grad_p(m, fd, qx, qy, i, j) -> (gx, gz)

Physical gradient of the **pressure** tensor-product basis function `(i,j)`
(the `fd.phi_p`/`fd.dphi_p` family, degree `fd.q`) at the quadrature point.
Needed because the pressure mass/stiffness of `stokes/assembly.jl` live on the
lower-degree pressure space; `basis_grad` is the velocity (degree `fd.p`)
family.  The box method is `dphi_p*phi_p*ihx` in the historical association; the
mapped method is the same chain rule as `basis_grad`.
"""
@inline function basis_grad_p(m::BoxLeafMetric, fd::FEData, qx::Int, qy::Int,
                              i::Int, j::Int)
    return (fd.dphi_p[i, qx] * fd.phi_p[j, qy] * m.ihx,
            fd.phi_p[i, qx] * fd.dphi_p[j, qy] * m.ihy)
end
@inline function basis_grad_p(m::MappedLeafMetric, fd::FEData, qx::Int,
                              qy::Int, i::Int, j::Int)
    k = _leaf_metric_index(m, qx, qy)
    dxi = fd.dphi_p[i, qx] * fd.phi_p[j, qy]
    deta = fd.phi_p[i, qx] * fd.dphi_p[j, qy]
    gx = dxi * m.jinv[1][k] + deta * m.jinv[2][k]
    gz = dxi * m.jinv[3][k] + deta * m.jinv[4][k]
    return (gx, gz)
end

