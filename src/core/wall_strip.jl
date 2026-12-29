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
    hc = _amr_center_height(g, lay, lf) / _amr_height_span(g)
    return hc <= strip || hc >= 1.0 - strip
end

@inline _amr_height_span(g::AbstractGeometry) =
    (g isa PolarAnnulus || g isa AxisymmetricShell) ? (g.R1 - g.R0) : 1.0

@inline function _amr_lateral_side_info(g::AbstractGeometry)
    lat_is_x = nu_wall_sides(g) == (:yminus, :yplus)
    bs = boundaries(g)
    lo_idx, hi_idx = lat_is_x ? (1, 2) : (3, 4)
    return (lat_is_x, bs[lo_idx].kind !== :periodic, bs[hi_idx].kind !== :periodic)
end

@inline function _amr_in_side_strip(g::AbstractGeometry, lay, lf::NTuple{3,Int},
                                    side_strip::Float64,
                                    lat_is_x::Bool, has_lo::Bool, has_hi::Bool)::Bool
    S_c, T_c = global_logical(lay, lf, 0.0, 0.0)
    inv = jacobian_inverse(g, lay, lf, 0.0, 0.0)
    if lat_is_x
        u_c = S_c
        L_lat = (2.0 * leaf_nside_x(lay, lf[1])) / hypot(inv[1], inv[3])
    else
        u_c = T_c
        L_lat = (2.0 * leaf_nside_y(lay, lf[1])) / hypot(inv[2], inv[4])
    end
    return (has_lo && u_c * L_lat <= side_strip) ||
           (has_hi && (1.0 - u_c) * L_lat <= side_strip)
end

function _wall_graded_init_tree(wall_level::Int, geom,
                                cells_x::Union{Nothing,Int},
                                cells_y::Union{Nothing,Int})
    if geom === nothing
        if cells_x === nothing && cells_y === nothing
            return Quadtree(wall_level + 2)
        end
        cx = something(cells_x, 1)
        cy = something(cells_y, 1)
        return Quadtree(wall_level + 2; Lx=Float64(cx) / Float64(cy),
                        cells_x=cx, cells_y=cy)
    end
    seam = _geom_tree_seam(geom)
    has_Lx = geom isa Union{CartesianBox,AffineBox,CurvedBox,FreeSurfaceBox}
    if seam === :periodic
        cx = something(cells_x, 1)
        cy = something(cells_y, 2)
        qt = Quadtree(wall_level + 2; Lx=Float64(cx) / Float64(cy),
                      cells_x=cx, cells_y=cy, seam=:periodic)
    elseif seam === :periodic_x
        Lxg = Float64(geom.Lx)
        if cells_x === nothing && cells_y === nothing
            r = rationalize(Int, Lxg; tol=1.0e-12)
            rn = numerator(r); rd = denominator(r)
            if 1 <= rn <= 64 && 1 <= rd <= 16 && abs(rn / rd - Lxg) <= 1.0e-12 * max(Lxg, 1.0)
                k = rn < 2 ? cld(2, rn) : 1
                cx = k * rn; cy = k * rd
                qt = Quadtree(wall_level + 2; Lx=Lxg, cells_x=cx, cells_y=cy,
                              seam=:periodic_x)
            else
                qt = Quadtree(wall_level + 2, Lxg, 2, 1,
                              Set{NTuple{3,Int}}([(0, 0, 0), (0, 1, 0)]),
                              :periodic_x)
            end
        else
            cx = something(cells_x, 2)
            cy = something(cells_y, 1)
            qt = Quadtree(wall_level + 2; Lx=Lxg, cells_x=cx, cells_y=cy,
                          seam=:periodic_x)
        end
    else
        cx = something(cells_x, 1)
        cy = something(cells_y, 1)
        if has_Lx
            Lxg = Float64(geom.Lx)
            if cx == 1 && cy == 1 && Lxg == 1.0
                qt = Quadtree(wall_level + 2)
            elseif cx == 1 && cy == 1
                qt = Quadtree(wall_level + 2; Lx=Lxg)
            else
                qt = Quadtree(wall_level + 2; Lx=Lxg, cells_x=cx, cells_y=cy)
            end
        else
            qt = (cx == 1 && cy == 1) ? Quadtree(wall_level + 2) :
                 Quadtree(wall_level + 2; Lx=Float64(cx) / Float64(cy),
                          cells_x=cx, cells_y=cy)
        end
    end
    check_seam_compat(qt, geom)
    return qt
end

"""
    wall_graded_tree(base, wall_level; strip=0.1, geom=nothing,
                     cells_x=nothing, cells_y=nothing)

Uniform tree at `base`, then geometric wall refinement: a leaf at distance `d`
from the nearest wall is refined while its level is below
`min(wall_level, base + ceil(log2(strip/d)))`.  The strip therefore halves as
the level increases, so the number of wall leaves grows linearly with
`wall_level` rather than quadratically.  This is the quadtree analogue of the
tanh-graded static mesh used by the high-Ra runs.

`geom` (stage 0 cut 6, GEOM_DESIGN §3 cut 6) makes the wall strip a **physical
distance from the walls in the height coordinate** and inherits `geom`'s seam
(`:none`, `:periodic`, `:periodic_x`) and aspect ratio `Lx` (`V3-P2-02`): with
`geom=nothing` or a unit `CartesianBox(1.0)` the body is the historical
Cartesian-`y` one, bit for bit; with a mapped geometry the distance is measured
in `height(g,x,y)` (the layer coordinate the physics uses), so the annulus
strips are radial strips instead of logical y rows.
"""
function wall_graded_tree(base::Int, wall_level::Int; strip::Float64=0.1,
                          geom=nothing,
                          cells_x::Union{Nothing,Int}=nothing,
                          cells_y::Union{Nothing,Int}=nothing)
    base >= 0 || throw(ArgumentError("base must be >= 0"))
    wall_level >= base || throw(ArgumentError("wall_level must be >= base"))
    0.0 < strip <= 0.5 || throw(ArgumentError("strip must be in (0, 0.5]"))
    qt = _wall_graded_init_tree(wall_level, geom, cells_x, cells_y)
    (geom === nothing || geom isa CartesianBox) &&
        return _wall_graded_tree_box!(qt, base, wall_level; strip=strip)
    return _wall_graded_tree_height!(qt, geom, base, wall_level; strip=strip)
end

# Historical box body, verbatim on `Quadtree(wall_level + 2)`.
function _wall_graded_tree_box!(qt::Quadtree, base::Int, wall_level::Int;
                                strip::Float64=0.1)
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
            h = leaf_hy(qt, l)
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
function _wall_graded_tree_height!(qt::Quadtree, g, base::Int, wall_level::Int;
                                   strip::Float64=0.1)
    H_span = _amr_height_span(g)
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
            lo = min(h11, h21, h22, h12) / H_span
            hi = max(h11, h21, h22, h12) / H_span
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
