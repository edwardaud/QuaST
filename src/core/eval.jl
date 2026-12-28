# Point evaluation of a quadtree SEM field: leaf search and the reusable Lagrange workspace.
#
# The construction of the reference coordinates is dispatched on `sq.geom`
# (stage 0 cut 1): the `CartesianBox` methods are the historical bodies,
# character for character, so the box path is bitwise unchanged; a mapped
# geometry inverts its global map and descends the quadtree in logical
# coordinates instead of locating the point by physical coordinates.
"""Evaluate a quadtree SEM field at (x,y)."""
function semquad_eval(sq::SemQuad, u::Vector{Float64}, x::Float64, y::Float64)
    return _semquad_eval(sq.geom, sq, u, x, y)
end

# Historical box body, verbatim (GEOM_DESIGN E2/E3/E11): do not rewrite it.
function _semquad_eval(::CartesianBox, sq::SemQuad, u::Vector{Float64},
                       x::Float64, y::Float64)
    n = sq.p + 1
    rule = gll_rule(sq.p)
    for lf in sq.leaves
        hx = leaf_hx(sq, lf[1]); hy = leaf_hy(sq, lf[1])
        x0 = lf[2] * hx; y0 = lf[3] * hy
        if x >= x0 - 1.0e-14 && x <= x0 + hx + 1.0e-14 &&
           y >= y0 - 1.0e-14 && y <= y0 + hy + 1.0e-14
            xi = 2.0 * (x - x0) / hx - 1.0
            eta = 2.0 * (y - y0) / hy - 1.0
            Lb, _ = lagrange_eval(rule, xi)
            Lc, _ = lagrange_eval(rule, eta)
            ids = sq.elem[lf]
            v = 0.0
            for j in 1:n, i in 1:n
                v += u[ids[(j - 1) * n + i]] * Lb[i] * Lc[j]
            end
            return v
        end
    end
    throw(ArgumentError("point ($x,$y) not in the tree"))
end

# Mapped body: locate the leaf logically, then the same Lagrange evaluation at
# the reference coordinates the inverse map gives for that leaf.
function _semquad_eval(g::AbstractGeometry, sq::SemQuad, u::Vector{Float64},
                       x::Float64, y::Float64)
    n = sq.p + 1
    rule = gll_rule(sq.p)
    lf = locate_leaf(g, sq, x, y, Set(sq.leaves))
    xi, eta = element_inverse(g, sq, lf, x, y)
    Lb, _ = lagrange_eval(rule, xi)
    Lc, _ = lagrange_eval(rule, eta)
    ids = sq.elem[lf]
    v = 0.0
    for j in 1:n, i in 1:n
        v += u[ids[(j - 1) * n + i]] * Lb[i] * Lc[j]
    end
    return v
end

"""
    _semquad_leaf_at(sq, x, y, leaves)

Locate the leaf containing `(x,y)` by descending the quadtree from the root.
`leaves` is the set of `sq.leaves`, passed in to avoid rebuilding it per point.
The box method is the historical physical floor search; a mapped geometry
inverts the global map and descends in logical coordinates, so no physical
coordinate is compared with a tolerance.
"""
function _semquad_leaf_at(sq::SemQuad, x::Float64, y::Float64,
                          leaves::Set{NTuple{3,Int}})
    g = sq.geom
    g isa CartesianBox && return _semquad_leaf_at(g, sq, x, y, leaves)
    return _semquad_leaf_at(g, sq, x, y, leaves)
end

function _semquad_leaf_at(::CartesianBox, sq::SemQuad, x::Float64,
                          y::Float64, leaves::Set{NTuple{3,Int}})
    # Start from the *actual* level-0 base cell, not (0,0): a multi-root tree
    # (cells_x/cells_y > 1) has several base leaves, and checking only (0,0,0)
    # would return the first base cell for every point.  Refined trees hid this
    # because they have no level-0 leaves; once a coarse region survives
    # coarsening (e.g. an MG coarse level, or AMR with coarsening) every point
    # outside base cell 0 was evaluated with the wrong element.
    l = 0
    ix = clamp(floor(Int, x / leaf_hx(sq, 0)), 0, sq.nx0 - 1)
    iy = clamp(floor(Int, y / leaf_hy(sq, 0)), 0, sq.ny0 - 1)
    while true
        lf = (l, ix, iy)
        lf in leaves && return lf
        l += 1
        l <= 62 || throw(ArgumentError("point ($x,$y) not in the tree"))
        ix = clamp(floor(Int, x / leaf_hx(sq, l)), 0, sq.nx0 * (1 << l) - 1)
        iy = clamp(floor(Int, y / leaf_hy(sq, l)), 0, sq.ny0 * (1 << l) - 1)
    end
end

function _semquad_leaf_at(g::AbstractGeometry, sq::SemQuad, x::Float64,
                          y::Float64, leaves::Set{NTuple{3,Int}})
    return locate_leaf(g, sq, x, y, leaves)
end

"""
    SemQuadEvalWork(n)

Two `n`-vector buffers for the out-parameter point evaluation
([`_semquad_eval_at!`](@ref), [`_semquad_eval_at_leaf!`](@ref)).  One per loop:
the transfer reuses it over every new node and the energy assembly over every
quadrature point, instead of allocating two `lagrange_values` results per call
(`--track-allocation=user` charged 109.9 MB to `lagrange_values` per 4 AMR
cycles on the 10 000-leaf state, essentially all of it the nodal transfer).
"""
struct SemQuadEvalWork
    Lb::Vector{Float64}
    Lc::Vector{Float64}
end

SemQuadEvalWork(n::Int) = SemQuadEvalWork(zeros(Float64, n), zeros(Float64, n))

"""
    _semquad_eval_at_leaf!(w, sq, u, x, y, lf)

Evaluate the field `u` at `(x,y)` knowing that the point lies in leaf `lf`
(the energy assembly's quadrature points and the transfer's per-leaf loop do).
Identical arithmetic to [`_semquad_eval_at`](@ref); only the point search is
skipped.  The caller is responsible for the leaf being the one the search
would return (true for every interior point).  The box method is the historical
body; a mapped geometry obtains `(xi,eta)` from the inverse map of the leaf.
"""
function _semquad_eval_at_leaf!(w::SemQuadEvalWork, sq::SemQuad,
                                u::Vector{Float64}, x::Float64, y::Float64,
                                lf::NTuple{3,Int})
    return _semquad_eval_at_leaf!(w, sq.geom, sq, u, x, y, lf)
end

function _semquad_eval_at_leaf!(w::SemQuadEvalWork, ::CartesianBox,
                                sq::SemQuad, u::Vector{Float64},
                                x::Float64, y::Float64,
                                lf::NTuple{3,Int})
    n = sq.p + 1
    hx = leaf_hx(sq, lf[1]); hy = leaf_hy(sq, lf[1])
    x0 = lf[2] * hx; y0 = lf[3] * hy
    xi = 2.0 * (x - x0) / hx - 1.0
    eta = 2.0 * (y - y0) / hy - 1.0
    rule = gll_rule_cached(sq.p)
    lagrange_values!(w.Lb, rule, xi)
    lagrange_values!(w.Lc, rule, eta)
    ids = sq.elem[lf]
    v = 0.0
    for j in 1:n, i in 1:n
        v += u[ids[(j - 1) * n + i]] * w.Lb[i] * w.Lc[j]
    end
    return v
end

function _semquad_eval_at_leaf!(w::SemQuadEvalWork, g::AbstractGeometry,
                                sq::SemQuad, u::Vector{Float64},
                                x::Float64, y::Float64,
                                lf::NTuple{3,Int})
    n = sq.p + 1
    xi, eta = element_inverse(g, sq, lf, x, y)
    rule = gll_rule_cached(sq.p)
    lagrange_values!(w.Lb, rule, xi)
    lagrange_values!(w.Lc, rule, eta)
    ids = sq.elem[lf]
    v = 0.0
    for j in 1:n, i in 1:n
        v += u[ids[(j - 1) * n + i]] * w.Lb[i] * w.Lc[j]
    end
    return v
end

"""
    _semquad_eval_ref!(w, sq, u, xi, eta, lf) -> Float64

Evaluate the field `u` of `sq` at the leaf reference point `(xi,eta)` of leaf
`lf`, without a point search and without a map inversion: the caller already
knows the logical point and the leaf.  This is the evaluation primitive of the
mapped nodal transfer (cut 6): the new node's *coordinate* is the map image, but
the old field is evaluated at the same **logical** point (GEOM_DESIGN §2.1 rule
4, §6.5), which is the canonical identity of the node.  Same arithmetic as
[`_semquad_eval_at_leaf!`](@ref) once the reference coordinates are known.
"""
function _semquad_eval_ref!(w::SemQuadEvalWork, sq::SemQuad,
                            u::Vector{Float64}, xi::Float64, eta::Float64,
                            lf::NTuple{3,Int})
    n = sq.p + 1
    rule = gll_rule_cached(sq.p)
    lagrange_values!(w.Lb, rule, xi)
    lagrange_values!(w.Lc, rule, eta)
    ids = sq.elem[lf]
    v = 0.0
    for j in 1:n, i in 1:n
        v += u[ids[(j - 1) * n + i]] * w.Lb[i] * w.Lc[j]
    end
    return v
end

"""
    _semquad_grad_ref(sq, u, lf, xi, eta) -> (du/dx, du/dy)

Physical gradient of the field `u` at the leaf reference point `(xi,eta)` of the
known leaf `lf` (no point search).  Box method: the historical `2.0/h`
derivative scaling; mapped method: the chain rule with the inverse Jacobian at
the point.  The mapped gradient-jump indicator (cut 6) evaluates the one-sided
physical normal derivative of each side of a face with this primitive.
"""
function _semquad_grad_ref(sq::SemQuad, u::Vector{Float64},
                           lf::NTuple{3,Int}, xi::Float64, eta::Float64)
    return _semquad_grad_ref(sq.geom, sq, u, lf, xi, eta)
end

@inline function _semquad_eval_ref_tuple(::Val{N}, sq::SemQuad, u::Vector{Float64},
                                         ids::Vector{Int}, rule::GLLRule,
                                         xi::Float64, eta::Float64)::Float64 where {N}
    Lb = _lagrange_values_tuple(Val(N), rule, xi)
    Lc = _lagrange_values_tuple(Val(N), rule, eta)
    v = 0.0
    @inbounds for j in 1:N, i in 1:N
        v += u[ids[(j - 1) * N + i]] * Lb[i] * Lc[j]
    end
    return v
end

@inline function _semquad_grad_ref_tuple(::Val{N}, u::Vector{Float64},
                                         ids::Vector{Int}, rule::GLLRule,
                                         xi::Float64, eta::Float64) where {N}
    Lb, dLb = _lagrange_eval_tuple(Val(N), rule, xi)
    Lc, dLc = _lagrange_eval_tuple(Val(N), rule, eta)
    dxi = 0.0; deta = 0.0
    @inbounds for j in 1:N, i in 1:N
        v = u[ids[(j - 1) * N + i]]
        dxi += v * dLb[i] * Lc[j]
        deta += v * Lb[i] * dLc[j]
    end
    return dxi, deta
end

@inline function _semquad_grad2_ref_tuple(::Val{N}, ux::Vector{Float64},
                                          uz::Vector{Float64},
                                          ids::Vector{Int}, rule::GLLRule,
                                          xi::Float64, eta::Float64,
                                          want_ux::Bool) where {N}
    Lb, dLb = _lagrange_eval_tuple(Val(N), rule, xi)
    Lc, dLc = _lagrange_eval_tuple(Val(N), rule, eta)
    ux_xi = 0.0; ux_eta = 0.0
    uz_xi = 0.0; uz_eta = 0.0
    ux_v = 0.0
    @inbounds for j in 1:N, i in 1:N
        gid = ids[(j - 1) * N + i]
        vx = ux[gid]
        vz = uz[gid]
        ux_xi += vx * dLb[i] * Lc[j]
        ux_eta += vx * Lb[i] * dLc[j]
        uz_xi += vz * dLb[i] * Lc[j]
        uz_eta += vz * Lb[i] * dLc[j]
        if want_ux
            ux_v += vx * Lb[i] * Lc[j]
        end
    end
    return ux_xi, ux_eta, uz_xi, uz_eta, ux_v
end

@inline function _semquad_eval_ref_fast(sq::SemQuad, u::Vector{Float64},
                                        ids::Vector{Int}, rule::GLLRule,
                                        xi::Float64, eta::Float64)::Float64
    n = sq.p + 1
    n == 3 && return _semquad_eval_ref_tuple(Val(3), sq, u, ids, rule, xi, eta)
    n == 4 && return _semquad_eval_ref_tuple(Val(4), sq, u, ids, rule, xi, eta)
    n == 5 && return _semquad_eval_ref_tuple(Val(5), sq, u, ids, rule, xi, eta)
    n == 2 && return _semquad_eval_ref_tuple(Val(2), sq, u, ids, rule, xi, eta)
    n == 6 && return _semquad_eval_ref_tuple(Val(6), sq, u, ids, rule, xi, eta)
    Lb = lagrange_values(rule, xi)
    Lc = lagrange_values(rule, eta)
    v = 0.0
    @inbounds for j in 1:n, i in 1:n
        v += u[ids[(j - 1) * n + i]] * Lb[i] * Lc[j]
    end
    return v
end

@inline function _semquad_grad_ref_fast(sq::SemQuad, u::Vector{Float64},
                                        ids::Vector{Int}, rule::GLLRule,
                                        xi::Float64, eta::Float64)
    n = sq.p + 1
    n == 3 && return _semquad_grad_ref_tuple(Val(3), u, ids, rule, xi, eta)
    n == 4 && return _semquad_grad_ref_tuple(Val(4), u, ids, rule, xi, eta)
    n == 5 && return _semquad_grad_ref_tuple(Val(5), u, ids, rule, xi, eta)
    n == 2 && return _semquad_grad_ref_tuple(Val(2), u, ids, rule, xi, eta)
    n == 6 && return _semquad_grad_ref_tuple(Val(6), u, ids, rule, xi, eta)
    Lb, dLb = lagrange_eval(rule, xi)
    Lc, dLc = lagrange_eval(rule, eta)
    dxi = 0.0; deta = 0.0
    @inbounds for j in 1:n, i in 1:n
        v = u[ids[(j - 1) * n + i]]
        dxi += v * dLb[i] * Lc[j]
        deta += v * Lb[i] * dLc[j]
    end
    return dxi, deta
end

@inline function _semquad_grad2_ref_fast(sq::SemQuad, ux::Vector{Float64},
                                         uz::Vector{Float64},
                                         ids::Vector{Int}, rule::GLLRule,
                                         xi::Float64, eta::Float64,
                                         want_ux::Bool)
    n = sq.p + 1
    n == 3 && return _semquad_grad2_ref_tuple(Val(3), ux, uz, ids, rule, xi, eta, want_ux)
    n == 4 && return _semquad_grad2_ref_tuple(Val(4), ux, uz, ids, rule, xi, eta, want_ux)
    n == 5 && return _semquad_grad2_ref_tuple(Val(5), ux, uz, ids, rule, xi, eta, want_ux)
    n == 2 && return _semquad_grad2_ref_tuple(Val(2), ux, uz, ids, rule, xi, eta, want_ux)
    n == 6 && return _semquad_grad2_ref_tuple(Val(6), ux, uz, ids, rule, xi, eta, want_ux)
    Lb, dLb = lagrange_eval(rule, xi)
    Lc, dLc = lagrange_eval(rule, eta)
    ux_xi = 0.0; ux_eta = 0.0
    uz_xi = 0.0; uz_eta = 0.0
    ux_v = 0.0
    @inbounds for j in 1:n, i in 1:n
        gid = ids[(j - 1) * n + i]
        vx = ux[gid]; vz = uz[gid]
        ux_xi += vx * dLb[i] * Lc[j]
        ux_eta += vx * Lb[i] * dLc[j]
        uz_xi += vz * dLb[i] * Lc[j]
        uz_eta += vz * Lb[i] * dLc[j]
        want_ux && (ux_v += vx * Lb[i] * Lc[j])
    end
    return ux_xi, ux_eta, uz_xi, uz_eta, ux_v
end

function _semquad_grad_ref(::CartesianBox, sq::SemQuad, u::Vector{Float64},
                           lf::NTuple{3,Int}, xi::Float64, eta::Float64)
    lm = leaf_metric(sq.geom, sq, lf)
    rule = gll_rule_cached(sq.p)
    ids = sq.elem[lf]
    dxi, deta = _semquad_grad_ref_fast(sq, u, ids, rule, xi, eta)
    return dxi * lm.ihx, deta * lm.ihy
end

function _semquad_grad_ref(g::AbstractGeometry, sq::SemQuad,
                           u::Vector{Float64}, lf::NTuple{3,Int},
                           xi::Float64, eta::Float64)
    rule = gll_rule_cached(sq.p)
    ids = sq.elem[lf]
    dxi, deta = _semquad_grad_ref_fast(sq, u, ids, rule, xi, eta)
    inv = jacobian_inverse(g, sq, lf, xi, eta)
    return (inv[1] * dxi + inv[2] * deta, inv[3] * dxi + inv[4] * deta)
end

"""Evaluate a quadtree SEM field at (x,y) with an O(maxlevel) point search."""
function _semquad_eval_at(sq::SemQuad, u::Vector{Float64},
                          x::Float64, y::Float64,
                          leaves::Set{NTuple{3,Int}})::Float64
    g = sq.geom
    g isa CartesianBox && return _semquad_eval_at(g, sq, u, x, y, leaves)
    return _semquad_eval_at(g, sq, u, x, y, leaves)
end

function _semquad_eval_at(g::CartesianBox, sq::SemQuad, u::Vector{Float64},
                          x::Float64, y::Float64,
                          leaves::Set{NTuple{3,Int}})::Float64
    lf = _semquad_leaf_at(g, sq, x, y, leaves)
    hx = leaf_hx(sq, lf[1]); hy = leaf_hy(sq, lf[1])
    x0 = lf[2] * hx; y0 = lf[3] * hy
    xi = 2.0 * (x - x0) / hx - 1.0
    eta = 2.0 * (y - y0) / hy - 1.0
    return _semquad_eval_ref_fast(sq, u, sq.elem[lf], gll_rule_cached(sq.p), xi, eta)
end

function _semquad_eval_at(g::AbstractGeometry, sq::SemQuad, u::Vector{Float64},
                          x::Float64, y::Float64,
                          leaves::Set{NTuple{3,Int}})::Float64
    lf = _semquad_leaf_at(g, sq, x, y, leaves)
    xi, eta = element_inverse(g, sq, lf, x, y)
    return _semquad_eval_ref_fast(sq, u, sq.elem[lf], gll_rule_cached(sq.p), xi, eta)
end

"""Out-parameter form of [`_semquad_eval_at`](@ref); same value bit for bit."""
function _semquad_eval_at!(w::SemQuadEvalWork, sq::SemQuad,
                           u::Vector{Float64}, x::Float64, y::Float64,
                           leaves::Set{NTuple{3,Int}})
    lf = _semquad_leaf_at(sq, x, y, leaves)
    return _semquad_eval_at_leaf!(w, sq, u, x, y, lf)
end

"""
    _semquad_grad_at(sq, u, x, y, leaves)

Gradient `(du/dx, du/dy)` of a quadtree SEM field at `(x,y)`, using the element
own GLL derivative matrices and the physical scaling `2/h`.  The box method is
the historical body; a mapped geometry multiplies the reference derivatives by
the inverse Jacobian at the point (chain rule).
"""
function _semquad_grad_at(sq::SemQuad, u::Vector{Float64},
                          x::Float64, y::Float64,
                          leaves::Set{NTuple{3,Int}})::Tuple{Float64,Float64}
    g = sq.geom
    g isa CartesianBox && return _semquad_grad_at(g, sq, u, x, y, leaves)
    return _semquad_grad_at(g, sq, u, x, y, leaves)
end

function _semquad_grad_at(g::CartesianBox, sq::SemQuad, u::Vector{Float64},
                          x::Float64, y::Float64,
                          leaves::Set{NTuple{3,Int}})::Tuple{Float64,Float64}
    lf = _semquad_leaf_at(g, sq, x, y, leaves)
    hx = leaf_hx(sq, lf[1]); hy = leaf_hy(sq, lf[1])
    x0 = lf[2] * hx; y0 = lf[3] * hy
    xi = 2.0 * (x - x0) / hx - 1.0
    eta = 2.0 * (y - y0) / hy - 1.0
    dx, dy = _semquad_grad_ref_fast(sq, u, sq.elem[lf], gll_rule_cached(sq.p), xi, eta)
    return dx * 2.0 / hx, dy * 2.0 / hy
end

function _semquad_grad_at(g::AbstractGeometry, sq::SemQuad, u::Vector{Float64},
                          x::Float64, y::Float64,
                          leaves::Set{NTuple{3,Int}})::Tuple{Float64,Float64}
    lf = _semquad_leaf_at(g, sq, x, y, leaves)
    xi, eta = element_inverse(g, sq, lf, x, y)
    dxi, deta = _semquad_grad_ref_fast(sq, u, sq.elem[lf], gll_rule_cached(sq.p), xi, eta)
    inv = jacobian_inverse(g, sq, lf, xi, eta)
    return (inv[1] * dxi + inv[2] * deta, inv[3] * dxi + inv[4] * deta)
end

# Zero-allocation combined velocity-gradient (and optional ux) evaluator at (x, y)
# doing one leaf lookup, one inverse map, and one barycentric Lagrange evaluation.
function _semquad_grad2_at(g::CartesianBox, sq::SemQuad, ux::Vector{Float64},
                           uz::Vector{Float64}, x::Float64, y::Float64,
                           leaves::Set{NTuple{3,Int}}; want_ux::Bool=false)
    lf = _semquad_leaf_at(g, sq, x, y, leaves)
    hx = leaf_hx(sq, lf[1]); hy = leaf_hy(sq, lf[1])
    x0 = lf[2] * hx; y0 = lf[3] * hy
    xi = 2.0 * (x - x0) / hx - 1.0
    eta = 2.0 * (y - y0) / hy - 1.0
    ux_xi, ux_eta, uz_xi, uz_eta, ux_v =
        _semquad_grad2_ref_fast(sq, ux, uz, sq.elem[lf], gll_rule_cached(sq.p), xi, eta, want_ux)
    return (ux_xi * 2.0 / hx, ux_eta * 2.0 / hy,
            uz_xi * 2.0 / hx, uz_eta * 2.0 / hy, ux_v)
end

function _semquad_grad2_at(g::AbstractGeometry, sq::SemQuad, ux::Vector{Float64},
                           uz::Vector{Float64}, x::Float64, y::Float64,
                           leaves::Set{NTuple{3,Int}}; want_ux::Bool=false)
    lf = _semquad_leaf_at(g, sq, x, y, leaves)
    xi, eta = element_inverse(g, sq, lf, x, y)
    ux_xi, ux_eta, uz_xi, uz_eta, ux_v =
        _semquad_grad2_ref_fast(sq, ux, uz, sq.elem[lf], gll_rule_cached(sq.p), xi, eta, want_ux)
    inv = jacobian_inverse(g, sq, lf, xi, eta)
    return (inv[1] * ux_xi + inv[2] * ux_eta, inv[3] * ux_xi + inv[4] * ux_eta,
            inv[1] * uz_xi + inv[2] * uz_eta, inv[3] * uz_xi + inv[4] * uz_eta, ux_v)
end
