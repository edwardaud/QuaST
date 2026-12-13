# Geometry topology: logical boundary registry, perimeters, face-pair
# dispatch and seam compatibility.  Included after the measures file; the
# PolarAnnulus methods are in the next file.
# ---------------------------------------------------------------------------
# 8. Logical boundary registry
# ---------------------------------------------------------------------------

"""
    LogicalBoundary

One logical side of the domain and its physical meaning: `side` is the logical
side (`:xminus`, `:xplus`, `:yminus`, `:yplus`), `kind` its physical type
(`:wall`, `:periodic`, `:symmetry`) and `tag` the name downstream layers use
(`:left`, `:right`, `:bottom`, `:top`; the annulus adds `:inner`, `:outer`,
`:seam_lo`, `:seam_hi`).  A BC or diagnostics layer reads the geometry's
registry instead of assuming Cartesian walls.
"""
struct LogicalBoundary
    side::Symbol
    kind::Symbol
    tag::Symbol
end

"""
    boundaries(g) -> NTuple{4,LogicalBoundary}

The logical boundary registry, in `(:xminus, :xplus, :yminus, :yplus)` order.
All three stage-0 geometries are four-walled boxes (the affine/curved images of
the box); the annulus will register circles and seam sides instead.
"""
function boundaries(g::CartesianBox)
    if g.seam === :periodic_x
        return (LogicalBoundary(:xminus, :periodic, :seam_lo),
                LogicalBoundary(:xplus, :periodic, :seam_hi),
                LogicalBoundary(:yminus, :wall, :bottom),
                LogicalBoundary(:yplus, :wall, :top))
    end
    return (LogicalBoundary(:xminus, :wall, :left),
            LogicalBoundary(:xplus, :wall, :right),
            LogicalBoundary(:yminus, :wall, :bottom),
            LogicalBoundary(:yplus, :wall, :top))
end
function boundaries(::AffineBox)
    return (LogicalBoundary(:xminus, :wall, :left),
            LogicalBoundary(:xplus, :wall, :right),
            LogicalBoundary(:yminus, :wall, :bottom),
            LogicalBoundary(:yplus, :wall, :top))
end
function boundaries(::CurvedBox)
    return (LogicalBoundary(:xminus, :wall, :left),
            LogicalBoundary(:xplus, :wall, :right),
            LogicalBoundary(:yminus, :wall, :bottom),
            LogicalBoundary(:yplus, :wall, :top))
end

"""
    perimeter(g::CartesianBox) -> Float64

Analytic perimeter `2*(Lx + 1)` of the box (GEOM_DESIGN E12).  The box path must
return the historical expression.
"""
@inline perimeter(g::CartesianBox) =
    g.seam === :periodic_x ? 2.0 * g.Lx : 2.0 * (g.Lx + 1.0)

"""
    perimeter(g::AbstractGeometry, lay, bmask) -> Float64

Physical perimeter of a mapped geometry, integrated from the face Jacobian over
every domain-boundary face (`bmask` is the serial boundary mask of
`_semquad_boundary_face_mask`; entry `4*(it-1) + side` non-zero means
that leaf face is on `∂Ω`).  This is the mapped `perimeter` of GEOM_DESIGN
§2.3/E12: the box path keeps its analytic `2*(Lx+1)` (a mapped method for a box
would integrate a different Float64), so the two are separate methods.

It is a cold measure — used by the net-flux compatibility threshold in the
solve, never in an operator kernel — so it may build its own face quadrature;
an 8-point Gauss rule integrates a smooth face Jacobian accurately and the
value only scales a round-off-level threshold.
"""
function perimeter(g::AbstractGeometry, lay, bmask::Vector{UInt8})
    fd = make_fedata(2, 1; nq=8)
    tot = 0.0
    @inbounds for it in eachindex(lay.leaves)
        lf = lay.leaves[it]
        b = 4 * (it - 1)
        for (s, side) in enumerate(LOGICAL_SIDES)
            bmask[b + s] != 0x00 || continue
            fm = face_metric(g, lay, lf, side, fd)
            for q in 1:fd.nq
                tot += face_jacobian(fm, q) * fd.gl_w[q]
            end
        end
    end
    return tot
end


# ---------------------------------------------------------------------------
# 9. Topology dispatch
# ---------------------------------------------------------------------------

"""
    face_pairs(qt, g::AbstractGeometry) -> Vector{FacePair}

The face-pair topology of the tree on the geometry.  The box is served by the
historical `face_pairs(qt)` (unchanged; cut 1 keeps the box body); every mapped
geometry by `face_pairs_logical(qt)`, which is built from the flat neighbour
table with index arithmetic and never tests a physical interval.
"""
face_pairs(qt::Quadtree, g::CartesianBox) =
    g.seam === :periodic_x ? face_pairs_logical(qt) : face_pairs(qt)
face_pairs(qt::Quadtree, ::AbstractGeometry) = face_pairs_logical(qt)

# ---------------------------------------------------------------------------
# 9b. The tree/geometry seam agreement (stage 0.5c1 + stage X1.4)
# ---------------------------------------------------------------------------

@inline _geom_periodic_x(::AbstractGeometry) = false
@inline _geom_periodic_x(g::CartesianBox) = g.seam === :periodic_x
@inline _geom_periodic_y(::AbstractGeometry) = false
@inline _geom_periodic(g::AbstractGeometry) =
    _geom_periodic_x(g) || _geom_periodic_y(g)
@inline _geom_tree_seam(g::AbstractGeometry) =
    _geom_periodic_x(g) ? :periodic_x :
    (_geom_periodic_y(g) ? :periodic : :none)

"""
    check_seam_compat(qt::Quadtree, g::AbstractGeometry)

Refuse a tree/geometry pair whose seam topologies disagree (`:none`,
`:periodic` in logical `T` for closed rings, or `:periodic_x` in logical `S`
for horizontally periodic boxes).  Called by [`make_semquad`](@ref) and by the
driver before setup.
"""
function check_seam_compat(qt::Quadtree, g::AbstractGeometry)
    gseam = _geom_tree_seam(g)
    qt.seam === gseam && return nothing
    if qt.seam === :periodic
        throw(ArgumentError("the tree has seam = :periodic (closed logical T) " *
                            "but the geometry ($(geometry_name(g))) expects " *
                            "seam = :$gseam.  Build the tree with " *
                            "Quadtree(...; seam = :$gseam), or use a closed " *
                            "annulus ring (PolarAnnulus / FreeSurfaceAnnulus " *
                            "with Phi = 2*pi and seam = :periodic)."))
    elseif qt.seam === :periodic_x
        throw(ArgumentError("the tree has seam = :periodic_x (closed logical S) " *
                            "but the geometry ($(geometry_name(g))) expects " *
                            "seam = :$gseam.  Build the tree with " *
                            "Quadtree(...; seam = :$gseam), or build the box " *
                            "with seam = :periodic_x."))
    else
        throw(ArgumentError("the geometry ($(geometry_name(g))) requires " *
                            "seam = :$gseam, but the tree has seam = :none: " *
                            "the seam faces would be treated as walls instead " *
                            "of periodic identifications.  Build the tree with " *
                            "Quadtree(...; seam = :$gseam)."))
    end
end

