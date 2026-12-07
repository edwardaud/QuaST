# ---------------------------------------------------------------------------
# 6. Face metric and the face-loop accessors
# ---------------------------------------------------------------------------

"""
    BoxFaceMetric

The box face metric: `half` is the historical face factor `0.5*hy` on an
x-face / `0.5*hx` on a y-face (GEOM_DESIGN E8), and `(nx,ny)`/`(tx,ty)` are the
outward unit normal and the positive tangent (the direction of increasing
logical face parameter, GEOM_DESIGN §2.7).
"""
struct BoxFaceMetric
    half::Float64
    nx::Float64
    ny::Float64
    tx::Float64
    ty::Float64
end

"""
    face_metric(g, lay, lf, side, fd) -> BoxFaceMetric | MappedFaceMetric

Face metric of `side in (:xminus, :xplus, :yminus, :yplus)` for one leaf.  The
box method returns the historical factors; a mapped geometry precomputes, per
face quadrature point, the face Jacobian `ds/dq`, the outward unit normal and
the positive tangent.
"""
@inline function face_metric(::CartesianBox, lay, lf::NTuple{3,Int},
                             side::Symbol, fd::FEData)
    hx = leaf_hx(lay, lf[1])
    hy = leaf_hy(lay, lf[1])
    if side === :xminus
        return BoxFaceMetric(0.5 * hy, -1.0, 0.0, 0.0, 1.0)
    elseif side === :xplus
        return BoxFaceMetric(0.5 * hy, 1.0, 0.0, 0.0, 1.0)
    elseif side === :yminus
        return BoxFaceMetric(0.5 * hx, 0.0, -1.0, 1.0, 0.0)
    elseif side === :yplus
        return BoxFaceMetric(0.5 * hx, 0.0, 1.0, 1.0, 0.0)
    end
    throw(ArgumentError("unknown face side $side"))
end

"""
    MappedFaceMetric

The mapped face metric: arrays over the `nq` face quadrature points, one entry
per point: the face Jacobian `ds/dq`, the outward unit normal `(nx,ny)`, the
positive tangent `(tx,ty)` and the physical point `(xq,yq)`.
"""
struct MappedFaceMetric
    xq::Vector{Float64}
    yq::Vector{Float64}
    jac::Vector{Float64}
    nx::Vector{Float64}
    ny::Vector{Float64}
    tx::Vector{Float64}
    ty::Vector{Float64}
    nq::Int
end

function face_metric(g::AbstractGeometry, lay, lf::NTuple{3,Int},
                     side::Symbol, fd::FEData)
    return _mapped_face_metric(g, lay, lf, side, fd.gl_x)
end

"""
    _mapped_face_metric(g, lay, lf, side, qs) -> MappedFaceMetric

The mapped face metric evaluated at the **arbitrary** face parameters `qs`
(face parameter in `[-1,1]`; the physical point is the map image).  This is the
core of [`face_metric`](@ref) (`face_metric(g, lay, lf, side, fd)`), which feeds the Gauss
quadrature points of `fd`; the diagnostics call it with the **GLL nodes**
(`sq.xi`) because the box wall bodies integrate with the GLL rule (E8), and a
mapped wall integral must use the same rule to be comparable.

Cut 5: cached per `(geometry, leaf-set, layout, p, side, face-parameter rule)`,
the same cache entry as the leaf metric (the face table is a lazy slot, so a
face-metric rule that no volume kernel uses, like the GLL nodes, does not build
a volume table).
"""
function _mapped_face_metric(g::AbstractGeometry, lay, lf::NTuple{3,Int},
                             side::Symbol, qs::Vector{Float64})
    t = _geom_cache_nq(g, lay, length(qs))
    key = (side, length(qs))
    ctx = current_context()
    slot = lock(ctx.geom_lock) do
        get(t.fm, key, nothing)
    end
    fms = if slot === nothing || slot[1] != qs
        _ensure_face_metrics!(t, side, qs)
    else
        slot[2]
    end
    return fms[t.index[lf]]
end

# Raw builder of one mapped face metric at the arbitrary face parameters `qs`.
function _build_mapped_face_metric(g::AbstractGeometry, lay,
                                   lf::NTuple{3,Int}, side::Symbol,
                                   qs::Vector{Float64})
    nq = length(qs)
    xq = Vector{Float64}(undef, nq)
    yq = Vector{Float64}(undef, nq)
    jac = Vector{Float64}(undef, nq)
    nx = Vector{Float64}(undef, nq)
    ny = Vector{Float64}(undef, nq)
    tx = Vector{Float64}(undef, nq)
    ty = Vector{Float64}(undef, nq)
    is_x = side === :xminus || side === :xplus
    is_x || side === :yminus || side === :yplus ||
        throw(ArgumentError("unknown face side $side"))
    sgn = (side === :xplus || side === :yplus) ? 1.0 : -1.0
    @inbounds for q in 1:nq
        qr = qs[q]
        xi, eta = is_x ? (sgn, qr) : (qr, sgn)
        J, _ = element_jacobian(g, lay, lf, xi, eta)
        xq[q], yq[q] = element_map(g, lay, lf, xi, eta)
        mw = measure_weight(g, xq[q], yq[q])
        if is_x
            # face parameter eta; tangent (x_eta, y_eta), outward +-(y_eta,-x_eta)
            a = J[2]
            b = J[4]
            j = hypot(a, b)
            jac[q] = j * mw
            tx[q] = a / j
            ty[q] = b / j
            nx[q] = sgn * b / j
            ny[q] = -sgn * a / j
        else
            # face parameter xi; tangent (x_xi, y_xi), outward +-(-y_xi,x_xi)
            a = J[1]
            b = J[3]
            j = hypot(a, b)
            jac[q] = j * mw
            tx[q] = a / j
            ty[q] = b / j
            nx[q] = -sgn * b / j
            ny[q] = sgn * a / j
        end
    end
    return MappedFaceMetric(xq, yq, jac, nx, ny, tx, ty, nq)
end

"""
    face_jacobian(fm::BoxFaceMetric) -> Float64
    face_jacobian(fm::MappedFaceMetric, q::Int) -> Float64

Arc-length Jacobian `ds/dq` of a leaf face at face quadrature point `q`
(constant `h/2` on a [`BoxFaceMetric`](@ref)).
"""
@inline face_jacobian(fm::BoxFaceMetric) = fm.half
@inline face_jacobian(fm::MappedFaceMetric, q::Int) = fm.jac[q]

"""
    face_weight(fm, fd, q) -> Float64

Face quadrature weight `ds/dq * gl_w[q]`.  The box method `half*gl_w[q]` is the
historical `0.5*h*gl_w[q]` (GEOM_DESIGN E8) with `half = 0.5*h` stored.
"""
@inline face_weight(fm::BoxFaceMetric, fd::FEData, q::Int) =
    fm.half * fd.gl_w[q]
@inline face_weight(fm::MappedFaceMetric, fd::FEData, q::Int) =
    fm.jac[q] * fd.gl_w[q]

"""
    face_normal(fm::BoxFaceMetric, q::Int=1) -> NTuple{2,Float64}
    face_normal(fm::MappedFaceMetric, q::Int) -> NTuple{2,Float64}

Unit outward normal `(n_x, n_y)` of a leaf face at face quadrature point `q`.
"""
@inline face_normal(fm::BoxFaceMetric, ::Int=1) = (fm.nx, fm.ny)
@inline face_normal(fm::MappedFaceMetric, q::Int) = (fm.nx[q], fm.ny[q])

"""
    face_tangent(fm::BoxFaceMetric, q::Int=1) -> NTuple{2,Float64}
    face_tangent(fm::MappedFaceMetric, q::Int) -> NTuple{2,Float64}

Unit tangent `(t_x, t_y)` of a leaf face at face quadrature point `q`.
"""
@inline face_tangent(fm::BoxFaceMetric, ::Int=1) = (fm.tx, fm.ty)
@inline face_tangent(fm::MappedFaceMetric, q::Int) = (fm.tx[q], fm.ty[q])

@inline face_point(fm::MappedFaceMetric, q::Int) = (fm.xq[q], fm.yq[q])

"""
    face_point(lm, side, fd, q) -> (x, y)
    face_point(g, lay, lf, side, fd, q) -> (x, y)

Physical face quadrature point.  The box method is the historical wall-node
expression (GEOM_DESIGN E10 for the fixed coordinate, E3 for the moving one);
the mapped method returns the precomputed array entry.
"""
@inline function face_point(lm::BoxLeafMetric, side::Symbol, fd::FEData,
                            q::Int)
    if side === :xminus
        return (lm.x0, lm.y0 + 0.5 * (fd.gl_x[q] + 1.0) * lm.hy)
    elseif side === :xplus
        return (lm.x0 + lm.hx, lm.y0 + 0.5 * (fd.gl_x[q] + 1.0) * lm.hy)
    elseif side === :yminus
        return (lm.x0 + 0.5 * (fd.gl_x[q] + 1.0) * lm.hx, lm.y0)
    elseif side === :yplus
        return (lm.x0 + 0.5 * (fd.gl_x[q] + 1.0) * lm.hx, lm.y0 + lm.hy)
    end
    throw(ArgumentError("unknown face side $side"))
end
@inline function face_point(g::CartesianBox, lay, lf::NTuple{3,Int},
                            side::Symbol, fd::FEData, q::Int)
    return face_point(leaf_metric(g, lay, lf), side, fd, q)
end
@inline function face_point(g::AbstractGeometry, lay, lf::NTuple{3,Int},
                            side::Symbol, fd::FEData, q::Int)
    return face_point(face_metric(g, lay, lf, side, fd), q)
end

