# Stage W3: Locally conservative discontinuous pressure space `P_{-(p-1)}`
# (`SemDGP`, Arnold-Boffi-Falk 2002 / ASPECT `FE_DGP`).
#
# Each quadtree leaf K owns `nloc = (q + 1)*(q + 2) ÷ 2` strictly private DOFs
# spanning the physical-space total-degree polynomial space P_q(K) (q = p - 1),
# represented in centered and scaled Legendre polynomials:
#
#     X_K(x, y) = (x - x_c) / s_x,     Y_K(x, y) = (y - y_c) / s_y,
#     phi_{a,b}(x, y) = P_a(X_K) * P_b(Y_K),   a + b <= q,
#
# ordered by ascending total degree d = 0..q so basis index 1 on EVERY leaf is
# identically `1.0` (`P_0(X) * P_0(Y) == 1.0`).
#
# Key mathematical properties (Arnold, Boffi & Falk 2002, SIAM J. Numer. Anal. 40):
#   1. Exact element-local mass conservation: because the indicator function 1_K
#      lies in P_q(K) on every leaf K (mode 1), the discrete velocity satisfies
#      `int_K div(u_h) dV = 0` to machine precision (~1e-15) on every leaf —
#      uniform, 2:1 non-conforming AMR, curved/mapped, axisymmetric, and across
#      sharp density/viscosity jumps where continuous Q_p/Q_{p-1} produces O(h^p)
#      local divergence errors.
#   2. Optimal convergence on curved/non-affine elements: using physical-space
#      polynomials P_q(K) rather than mapped reference polynomials preserves
#      optimal O(h^{p+1}) velocity and O(h^p) pressure convergence on general
#      curved quadrilaterals (`CurvedBox`, `PolarAnnulus`, `AxisymmetricShell`,
#      `FreeSurfaceBox`).
#   3. Zero hanging-node constraints: DOFs are strictly element-local, so the
#      pressure mass matrix M_p is block-diagonal (`nloc x nloc` SPD blocks per
#      leaf; literally diagonal on `CartesianBox` with constant weight), making
#      `M_p^{-1}` O(N) to factor and apply.

"""
    SemDGP

Locally conservative discontinuous pressure space `P_{-(p-1)}` on a
[`Quadtree`](@ref) (Arnold–Boffi–Falk 2002 / ASPECT `FE_DGP`).

Each leaf owns `nloc = (p + 1) * (p + 2) ÷ 2` private DOFs spanning physical-
space polynomials of total degree `<= p` in centered/scaled Legendre basis
functions `P_a((x - x_c)/s_x) * P_b((y - y_c)/s_y)` (`a + b <= p`), with basis
mode `1` identically equal to `1.0` on every leaf.  Construct via
[`make_semdgp`](@ref) or `make_semstokes(qt, p; pressure=:discontinuous)`.
"""
struct SemDGP
    p::Int                                  # polynomial total degree q = p_u - 1
    nloc::Int                               # (q + 1) * (q + 2) ÷ 2 DOFs per leaf
    Lx::Float64
    nx0::Int
    ny0::Int
    leaves::Vector{NTuple{3,Int}}
    leaf_index::Dict{NTuple{3,Int},Int}
    coords::Vector{NTuple{2,Float64}}       # centroid per DOF (length N)
    elem::Dict{NTuple{3,Int},Vector{Int}}   # lf -> [(li-1)*nloc+1 .. li*nloc]
    centers::Vector{NTuple{2,Float64}}      # physical leaf centers (xc, yc)
    scales::Vector{NTuple{2,Float64}}       # physical leaf half-extents (sx, sy)
    N::Int                                  # total DOFs = nleaf * nloc
    geom::AbstractGeometry
end

@inline leaf_hx(sp::SemDGP, l::Int) = sp.Lx / (sp.nx0 * (1 << l))
@inline leaf_hy(sp::SemDGP, l::Int) = 1.0 / (sp.ny0 * (1 << l))
@inline leaf_h(sp::SemDGP, l::Int) = leaf_hy(sp, l)

@inline _pressure_nloc(sp::SemQuad) = (sp.p + 1) * (sp.p + 1)
@inline _pressure_nloc(sp::SemDGP) = sp.nloc

@inline _dgp_nloc(q::Int) = ((q + 1) * (q + 2)) >>> 1

# Evaluate 1-D Legendre polynomials P_0(t)..P_q(t) into `buf[1:(q+1)]`.
@inline function _legendre_poly_vals!(buf::Vector{Float64}, q::Int, t::Float64)
    @inbounds begin
        buf[1] = 1.0
        q == 0 && return buf
        buf[2] = t
        for k in 2:q
            buf[k + 1] = ((2 * k - 1) * t * buf[k] - (k - 1) * buf[k - 1]) / k
        end
    end
    return buf
end

# Evaluate the `nloc` physical-space centered/scaled Legendre basis functions
# `P_a(X) * P_b(Y)` (`a + b <= q`) into `vals`, ordered by ascending total
# degree `d = 0..q` (so `vals[1] == 1.0` unconditionally).
@inline function _dgp_basis!(vals::Vector{Float64}, q::Int,
                             X::Float64, Y::Float64)
    @inbounds begin
        vals[1] = 1.0
        q == 0 && return vals
        vals[2] = X
        vals[3] = Y
        q == 1 && return vals
        if q == 2
            vals[4] = 0.5 * (3.0 * X * X - 1.0)
            vals[5] = X * Y
            vals[6] = 0.5 * (3.0 * Y * Y - 1.0)
            return vals
        end
        if q == 3
            p2x = 0.5 * (3.0 * X * X - 1.0)
            p2y = 0.5 * (3.0 * Y * Y - 1.0)
            p3x = 0.5 * X * (5.0 * X * X - 3.0)
            p3y = 0.5 * Y * (5.0 * Y * Y - 3.0)
            vals[4] = p2x
            vals[5] = X * Y
            vals[6] = p2y
            vals[7] = p3x
            vals[8] = p2x * Y
            vals[9] = X * p2y
            vals[10] = p3y
            return vals
        end
        # General degree q >= 4
        px = Vector{Float64}(undef, q + 1)
        py = Vector{Float64}(undef, q + 1)
        _legendre_poly_vals!(px, q, X)
        _legendre_poly_vals!(py, q, Y)
        idx = 3
        for d in 2:q
            for a in d:-1:0
                b = d - a
                idx += 1
                vals[idx] = px[a + 1] * py[b + 1]
            end
        end
    end
    return vals
end

"""
    make_semdgp(qt::Quadtree, q::Int; geom=CartesianBox(qt)) -> SemDGP

Construct the locally conservative discontinuous pressure space `P_{-q}` on the
leaves of `qt` and geometry `geom` (`q >= 0`; typically `q = p - 1` for the
`Q_p / P_{-(p-1)}` Stokes pair).
"""
function make_semdgp(qt::Quadtree, q::Int;
                     geom::AbstractGeometry=CartesianBox(qt))
    q >= 0 || throw(ArgumentError("make_semdgp requires polynomial degree q >= 0 (got q=$q)"))
    check_seam_compat(qt, geom)
    nloc = _dgp_nloc(q)
    leaves = sort(collect(qt.leaves))
    nl = length(leaves)
    leaf_index = Dict{NTuple{3,Int},Int}()
    sizehint!(leaf_index, nl)
    elem = Dict{NTuple{3,Int},Vector{Int}}()
    sizehint!(elem, nl)
    centers = Vector{NTuple{2,Float64}}(undef, nl)
    scales = Vector{NTuple{2,Float64}}(undef, nl)
    N = nl * nloc
    coords = Vector{NTuple{2,Float64}}(undef, N)
    is_box = geom isa CartesianBox
    @inbounds for li in 1:nl
        lf = leaves[li]
        leaf_index[lf] = li
        if is_box
            hx = leaf_hx(qt, lf[1])
            hy = leaf_hy(qt, lf[1])
            xc = (lf[2] + 0.5) * hx
            yc = (lf[3] + 0.5) * hy
            sx = 0.5 * hx
            sy = 0.5 * hy
        else
            xc, yc = element_map(geom, qt, lf, 0.0, 0.0)
            xmin = xc; xmax = xc
            ymin = yc; ymax = yc
            for eta in (-1.0, 0.0, 1.0), xi in (-1.0, 0.0, 1.0)
                xp, yp = element_map(geom, qt, lf, xi, eta)
                xp < xmin && (xmin = xp)
                xp > xmax && (xmax = xp)
                yp < ymin && (ymin = yp)
                yp > ymax && (ymax = yp)
            end
            sx = max(0.5 * (xmax - xmin), 1.0e-14)
            sy = max(0.5 * (ymax - ymin), 1.0e-14)
        end
        centers[li] = (xc, yc)
        scales[li] = (sx, sy)
        base = (li - 1) * nloc
        ids = Vector{Int}(undef, nloc)
        for m in 1:nloc
            gid = base + m
            ids[m] = gid
            coords[gid] = (xc, yc)
        end
        elem[lf] = ids
    end
    return SemDGP(q, nloc, qt.Lx, qt.nx0, qt.ny0, leaves, leaf_index, coords,
                  elem, centers, scales, N, geom)
end

# Discontinuous space has zero hanging-node constraints across faces.
function semquad_constraints(sp::SemDGP, qt::Quadtree;
                             geom::AbstractGeometry=sp.geom)
    return Dict{Int,Tuple{Vector{Int},Vector{Float64}}}()
end

# Leaf locator for SemDGP (mirrors SemQuad).
function _semquad_leaf_at(sp::SemDGP, x::Float64, y::Float64,
                          leaves::Set{NTuple{3,Int}})
    g = sp.geom
    if g isa CartesianBox
        l = 0
        ix = clamp(floor(Int, x / leaf_hx(sp, 0)), 0, sp.nx0 - 1)
        iy = clamp(floor(Int, y / leaf_hy(sp, 0)), 0, sp.ny0 - 1)
        while true
            lf = (l, ix, iy)
            lf in leaves && return lf
            l += 1
            l <= 62 || throw(ArgumentError("point ($x,$y) not in the tree"))
            ix = clamp(floor(Int, x / leaf_hx(sp, l)), 0, sp.nx0 * (1 << l) - 1)
            iy = clamp(floor(Int, y / leaf_hy(sp, l)), 0, sp.ny0 * (1 << l) - 1)
        end
    end
    return locate_leaf(g, sp, x, y, leaves)
end

# Leaf-local evaluation of a SemDGP field at physical point (x, y) in leaf `lf`.
@inline function _dgp_eval_leaf(sp::SemDGP, pv::AbstractVector{<:Real},
                                li::Int, x::Float64, y::Float64,
                                vals::Vector{Float64})
    @inbounds begin
        xc, yc = sp.centers[li]
        sx, sy = sp.scales[li]
        _dgp_basis!(vals, sp.p, (x - xc) / sx, (y - yc) / sy)
        base = (li - 1) * sp.nloc
        s = 0.0
        for m in 1:sp.nloc
            s += Float64(pv[base + m]) * vals[m]
        end
        return s
    end
end

function _semquad_eval_at(sp::SemDGP, pv::AbstractVector{<:Real},
                          x::Float64, y::Float64,
                          leaves::Set{NTuple{3,Int}})
    lf = _semquad_leaf_at(sp, x, y, leaves)
    li = sp.leaf_index[lf]
    vals = Vector{Float64}(undef, sp.nloc)
    return _dgp_eval_leaf(sp, pv, li, x, y, vals)
end

function semquad_eval(sp::SemDGP, pv::AbstractVector{<:Real},
                      x::Float64, y::Float64)
    return _semquad_eval_at(sp, pv, x, y, Set(sp.leaves))
end


# Leaf-local L2 projection transfer for discontinuous pressure fields across AMR.
function transfer_semquad(old::SemDGP, uold::Vector{Float64}, new::SemDGP;
                          mode::Symbol=:l2, zero_walls::Bool=false,
                          qt_new::Union{Nothing,Quadtree}=nothing)
    length(uold) == old.N ||
        throw(ArgumentError("uold has $(length(uold)) entries, old SemDGP has $(old.N)"))
    geometry_identity(old.geom) == geometry_identity(new.geom) ||
        throw(ArgumentError("transfer_semquad(SemDGP) requires matching geometries"))
    q = new.p
    nloc = new.nloc
    fd = make_fedata(max(q + 1, 2), max(q, 1); nq=max(q + 2, 3))
    g = new.geom
    is_box = g isa CartesianBox
    oldleaves = Set(old.leaves)
    unew = Vector{Float64}(undef, new.N)
    vals = Vector{Float64}(undef, nloc)
    v_old = Vector{Float64}(undef, old.nloc)
    Mloc = Matrix{Float64}(undef, nloc, nloc)
    bloc = Vector{Float64}(undef, nloc)
    @inbounds for li in 1:length(new.leaves)
        lf = new.leaves[li]
        xc, yc = new.centers[li]
        sx, sy = new.scales[li]
        inv_sx = 1.0 / sx; inv_sy = 1.0 / sy
        fill!(Mloc, 0.0)
        fill!(bloc, 0.0)
        lm = is_box ? nothing : leaf_metric(g, new, lf, fd)
        hx = is_box ? leaf_hx(new, lf[1]) : 0.0
        hy = is_box ? leaf_hy(new, lf[1]) : 0.0
        x0 = is_box ? lf[2] * hx : 0.0
        y0 = is_box ? lf[3] * hy : 0.0
        for qy in 1:fd.nq, qx in 1:fd.nq
            if is_box
                x = x0 + 0.5 * (fd.gl_x[qx] + 1.0) * hx
                y = y0 + 0.5 * (fd.gl_x[qy] + 1.0) * hy
                w = 0.25 * hx * hy * fd.gl_w[qx] * fd.gl_w[qy]
            else
                x, y = quad_point(lm::MappedLeafMetric, new, lf, fd, qx, qy)
                w = quad_measure(lm::MappedLeafMetric, fd, qx, qy)
            end
            lf_old = _semquad_leaf_at(old, x, y, oldleaves)
            uq = _dgp_eval_leaf(old, uold, old.leaf_index[lf_old], x, y, v_old)
            _dgp_basis!(vals, q, (x - xc) * inv_sx, (y - yc) * inv_sy)
            for a in 1:nloc
                wa = w * vals[a]
                bloc[a] += wa * uq
                for b in 1:nloc
                    Mloc[a, b] += wa * vals[b]
                end
            end
        end
        coef = cholesky(Symmetric(Mloc)) \ bloc
        base = (li - 1) * nloc
        for m in 1:nloc
            unew[base + m] = coef[m]
        end
    end
    return unew
end
