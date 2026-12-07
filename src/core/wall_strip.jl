# Physical wall-strip predicates for the AMR wall policy.
#
# Extracted from `amr/leaf_ops.jl` and placed in the geometry layer: these are
# physical-distance helpers (`height`, `element_map`, `nu_wall_sides`) used by
# the balanced cycle, the AMR pass and `refine_wall_to_min!`.  The box methods
# keep the historical Cartesian `y` arithmetic bit for bit.

# ---------------------------------------------------------------------------
# Wall strips on a mapped geometry (stage 0 cut 6, GEOM_DESIGN section 3 cut 6
# and section 6.5)
# ---------------------------------------------------------------------------
#
# The balanced cycle's wall strip, the AMR pass's wall protect set and
# `refine_wall_to_min!` are *physical-distance* criteria ("within `strip` of the
# Dirichlet walls").  On the box they are written in the Cartesian `y`; a mapped
# geometry expresses the same criterion in the physical `height` accessor, whose
# box value is `y` exactly (GEOM_DESIGN E17), and names the Dirichlet wall sides
# through `nu_wall_sides(g)` (the annulus registers its circles there instead of
# the logical `y` rows).  Both methods keep the historical arithmetic on the box
# so the box path is bitwise unchanged.

"""
    _amr_wall_leaf(g, lay, lf) -> Bool

`true` when the leaf touches one of the geometry's physical Dirichlet walls
(`nu_wall_sides(g)`) - the first/last wall rows the balanced cycle protects from
coarsening and `refine_wall_to_min!` enforces.  Box method: the historical
`lf[3] == 0 || lf[3] == ny0*(1<<l)-1`; a mapped geometry: the same logical-side
test on the sides the geometry names as its Nusselt walls.
"""
@inline function _amr_wall_leaf(::CartesianBox, lay, lf::NTuple{3,Int})
    return lf[3] == 0 || lf[3] == lay.ny0 * (1 << lf[1]) - 1
end
@inline function _amr_wall_leaf(g::AbstractGeometry, lay, lf::NTuple{3,Int})
    for side in nu_wall_sides(g)
        _on_logical_wall(lf, side, lay) && return true
    end
    return false
end

"""
    _amr_center_height(g, lay, lf) -> Float64

Physical height of the leaf centre: the historical `zc = (lf[3] + 0.5) *
leaf_hy` on the box; `height(g, element_map(g, lay, lf, 0, 0))` for a mapped
geometry (the map image of the leaf-centre logical point, which is the physical
height the strip criterion is expressed in).
"""
@inline function _amr_center_height(::CartesianBox, lay, lf::NTuple{3,Int})
    return (lf[3] + 0.5) * leaf_hy(lay, lf[1])
end
@inline function _amr_center_height(g::AbstractGeometry, lay, lf::NTuple{3,Int})
    x, y = element_map(g, lay, lf, 0.0, 0.0)
    return height(g, x, y)
end

"""
    _amr_in_wall_strip(g, lay, lf, strip) -> Bool

Whether `lf` is inside one of the two wall strips `[0, strip]` / `[1-strip, 1]`
of the physical height, or is a wall leaf.  Box method: the historical `zc`
test, bit for bit; mapped geometry: the physical height of the leaf centre and
the wall-row test of [`_amr_wall_leaf`](@ref).
"""
@inline function _amr_in_wall_strip(::CartesianBox, lay, lf::NTuple{3,Int},
                                    strip::Float64)
    lf[3] == 0 && return true
    lf[3] == lay.ny0 * (1 << lf[1]) - 1 && return true
    zc = (lf[3] + 0.5) * leaf_hy(lay, lf[1])
    return zc <= strip || zc >= 1.0 - strip
end
@inline function _amr_in_wall_strip(g::AbstractGeometry, lay, lf::NTuple{3,Int},
                                    strip::Float64)
    _amr_wall_leaf(g, lay, lf) && return true
    hc = _amr_center_height(g, lay, lf)
    return hc <= strip || hc >= 1.0 - strip
end

"""
    wall_graded_tree(base, wall_level; strip=0.1, geom=nothing)

Uniform tree at `base`, then geometric wall refinement: a leaf at distance `d`
from the nearest wall is refined while its level is below
`min(wall_level, base + ceil(log2(strip/d)))`.  The strip therefore halves as
the level increases, so the number of wall leaves grows linearly with
`wall_level` rather than quadratically.  This is the quadtree analogue of the
tanh-graded static mesh used by the high-Ra runs.

`geom` (stage 0 cut 6, GEOM_DESIGN §3 cut 6) makes the wall strip a **physical
distance from the walls in the height coordinate**: with `geom=nothing` or a
`CartesianBox` the body is the historical Cartesian-`y` one, bit for bit; with a
mapped geometry the distance is measured in `height(g,x,y)` (the layer
coordinate the physics uses), so the annulus strips are radial strips instead of
logical y rows.  Every stage-0 geometry has `height = logical T` by
construction, so the tree is the same for the box and the validation geometries;
the difference becomes physical for the annulus (`height = r - R0`).
"""
function wall_graded_tree(base::Int, wall_level::Int; strip::Float64=0.1,
                          geom=nothing)
    base >= 0 || throw(ArgumentError("base must be >= 0"))
    wall_level >= base || throw(ArgumentError("wall_level must be >= base"))
    0.0 < strip <= 0.5 || throw(ArgumentError("strip must be in (0, 0.5]"))
    (geom === nothing || geom isa CartesianBox) &&
        return _wall_graded_tree_box(base, wall_level; strip=strip)
    return _wall_graded_tree_height(geom, base, wall_level; strip=strip)
end

# Historical box body, verbatim: do not rewrite it.
function _wall_graded_tree_box(base::Int, wall_level::Int; strip::Float64=0.1)
    qt = Quadtree(wall_level + 2)
    for _ in 1:base
        for lf in collect(qt.leaves)
            refine!(qt, lf)
        end
    end
    # One pass per level, no balance! inside the loop: the target level is
    # 1-Lipschitz in the cell size, so the tree is already 2:1 (or needs only
    # one final balance).  Calling refine_where! here would call the O(N^2)
    # balance! after every level and hangs at level ~12.
    for _ in 1:(wall_level - base)
        changed = false
        for lf in collect(qt.leaves)
            l, ix, iy = lf
            h = leaf_h(qt, l)
            y0 = iy * h
            d = min(y0, 1.0 - (y0 + h))
            target = d <= 0.0 ? wall_level :
                     d < strip ? min(wall_level, base + ceil(Int, log2(strip / d))) : l
            if l < target
                refine!(qt, lf)
                changed = true
            end
        end
        changed || break
    end
    balance!(qt)
    return qt
end

# Mapped body (cut 6): the same geometric grading with the distance measured in
# the physical height (`_height_at` maps the leaf corners through the geometry).
function _wall_graded_tree_height(g, base::Int, wall_level::Int;
                                  strip::Float64=0.1)
    qt = Quadtree(wall_level + 2)
    for _ in 1:base
        for lf in collect(qt.leaves)
            refine!(qt, lf)
        end
    end
    for _ in 1:(wall_level - base)
        changed = false
        for lf in collect(qt.leaves)
            l = lf[1]
            h11 = _height_at(g, qt, lf, -1.0, -1.0)
            h21 = _height_at(g, qt, lf, 1.0, -1.0)
            h22 = _height_at(g, qt, lf, 1.0, 1.0)
            h12 = _height_at(g, qt, lf, -1.0, 1.0)
            lo = min(h11, h21, h22, h12)
            hi = max(h11, h21, h22, h12)
            d = min(lo, 1.0 - hi)
            target = d <= 0.0 ? wall_level :
                     d < strip ? min(wall_level, base + ceil(Int, log2(strip / d))) : l
            if l < target
                refine!(qt, lf)
                changed = true
            end
        end
        changed || break
    end
    balance!(qt)
    return qt
end
