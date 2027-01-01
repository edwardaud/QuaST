# Energy-step boundary terms: the Dirichlet lifting map and the prescribed
# wall-flux right-hand side, box and mapped methods.  Included after the energy
# step; the step resolves these functions at runtime.
"""
    _semquad_energy_fixed!(fixed, sq, pr, flux_top, flux_bot, side_fixed)

Fill the Dirichlet map of the energy step.  The `CartesianBox` method is the
historical physical-row loop, verbatim (GEOM_DESIGN E16: the box keeps its
`y <= 1e-14`/`x >= Lx-1e-14` tests).  A mapped geometry detects the four walls
from the **logical leaf index** (`lf[2] == 0`/`last`, `lf[3] == 0`/`last`, node
at the face) and evaluates the base temperature at the mapped node's physical
height; the assignment order (bottom, top, left, right) is the box body's, so a
corner keeps the same value as on the box path.  Nodes shared by several leaves
are assigned the same value once per leaf, so the repeated writes are
idempotent.
"""
function _semquad_energy_fixed!(fixed::Dict{Int,Float64}, sq::SemQuad,
                                pr::Params,
                                flux_top::Union{Nothing,Float64},
                                flux_bot::Union{Nothing,Float64},
                                side_fixed::Bool)
    geom = sq.geom
    if geom isa CartesianBox
        return _semquad_energy_fixed_box!(fixed, sq, pr, flux_top, flux_bot,
                                          side_fixed)
    end
    return _semquad_energy_fixed_mapped!(fixed, geom, sq, pr, flux_top,
                                         flux_bot, side_fixed)
end

# Historical box body, verbatim: physical coordinate row tests (E16).
function _semquad_energy_fixed_box!(fixed::Dict{Int,Float64}, sq::SemQuad,
                                    pr::Params,
                                    flux_top::Union{Nothing,Float64},
                                    flux_bot::Union{Nothing,Float64},
                                    side_fixed::Bool)
    if side_fixed && sq.geom.seam === :periodic_x
        throw(ArgumentError("side_thermal=:fixed is not defined on a periodic " *
                            "geometry (CartesianBox): the periodic seam is an " *
                            "interior identification, not a boundary wall.  " *
                            "Keep side_thermal=:insulating on a periodic box."))
    end
    for g in 1:sq.N
        x = sq.coords[g][1]
        y = sq.coords[g][2]
        # theta_wall = Twall - Tad: zero for the Boussinesq base (Tad = Tbar,
        # Twall = 1 at the bottom and 0 at the top), non-zero once a reference
        # state shifts the base off the physical wall temperature.  A wall with a
        # prescribed flux or Robin condition is left free; its boundary term
        # enters the weak form below.
        y <= 1.0e-14 && flux_bot === nothing && pr.bot_thermal === :fixed &&
            (fixed[g] = pr.Twall_bot - semquad_base_T(pr, y))
        y >= 1.0 - 1.0e-14 && flux_top === nothing && pr.top_thermal === :fixed &&
            (fixed[g] = pr.Twall_top - semquad_base_T(pr, y))
        if side_fixed
            x <= 1.0e-14 &&
                (fixed[g] = pr.Twall_left - semquad_base_T(pr, y))
            x >= sq.Lx - 1.0e-14 &&
                (fixed[g] = pr.Twall_right - semquad_base_T(pr, y))
        end
    end
    return fixed
end

function _semquad_energy_fixed_mapped!(fixed::Dict{Int,Float64},
                                       g::AbstractGeometry, sq::SemQuad,
                                       pr::Params,
                                       flux_top::Union{Nothing,Float64},
                                       flux_bot::Union{Nothing,Float64},
                                       side_fixed::Bool)
    n = sq.p + 1
    # Stage 0.5b1: the two thermal Dirichlet walls are the geometry's Nusselt
    # pair, not the logical `y` sides.  On the box-in-height validation
    # geometries that pair is `(:yminus,:yplus)`, so the loop below is the
    # historical bottom/top body verbatim; on the annulus it is
    # `(:xminus,:xplus)` (the inner and outer circles), which is where the
    # physical `T = 1/0` boundary data live.  `side_thermal=:fixed` pins the
    # *other* logical pair (the Cartesian x sides on a validation geometry; the
    # wedge cuts on an annulus `:wall` wedge, refused on `:periodic` rings).
    sideb, sidet = nu_wall_sides(g)
    if side_fixed && _geom_periodic(g)
        throw(ArgumentError("side_thermal=:fixed is not defined on a periodic " *
                            "geometry ($(geometry_name(g))): the periodic seam " *
                            "is an interior identification, not a boundary wall.  " *
                            "Keep side_thermal=:insulating on a periodic ring."))
    end
    sides_left = (sideb === :xminus || sidet === :xminus) ?
                 (:yminus, :yplus) : (:xminus, :xplus)
    for lf in sq.leaves
        nsidex = leaf_nside_x(sq, lf[1])
        nsidey = leaf_nside_y(sq, lf[1])
        ids = sq.elem[lf]
        for j in 1:n, i in 1:n
            on_bot = _energy_node_on_side(sideb, i, j, n, lf, nsidex, nsidey)
            on_top = _energy_node_on_side(sidet, i, j, n, lf, nsidex, nsidey)
            on_left = side_fixed &&
                      _energy_node_on_side(sides_left[1], i, j, n, lf,
                                           nsidex, nsidey)
            on_right = side_fixed &&
                       _energy_node_on_side(sides_left[2], i, j, n, lf,
                                            nsidex, nsidey)
            (on_bot || on_top || on_left || on_right) || continue
            gid = ids[(j - 1) * n + i]
            x, y = sq.coords[gid]
            # Stage 0.5b1: the base state is the geometry's conductive profile
            # (the annulus's radial log/H state); on the box-in-height
            # validation geometries this is exactly `semquad_base_T(pr, h)`.
            base = semquad_base_T(pr, g, x, y)
            on_bot && flux_bot === nothing && pr.bot_thermal === :fixed &&
                (fixed[gid] = pr.Twall_bot - base)
            on_top && flux_top === nothing && pr.top_thermal === :fixed &&
                (fixed[gid] = pr.Twall_top - base)
            if side_fixed
                on_left && (fixed[gid] = pr.Twall_left - base)
                on_right && (fixed[gid] = pr.Twall_right - base)
            end
        end
    end
    return fixed
end

# Is node `(i,j)` of leaf `lf` on logical side `side`?  The same leaf-index test
# the mapped diagnostics use (`_on_logical_wall`), at node granularity.
@inline function _energy_node_on_side(side::Symbol, i::Int, j::Int, n::Int,
                                      lf::NTuple{3,Int}, nsidex::Int,
                                      nsidey::Int)
    side === :xminus && return i == 1 && lf[2] == 0
    side === :xplus && return i == n && lf[2] == nsidex - 1
    side === :yminus && return j == 1 && lf[3] == 0
    return j == n && lf[3] == nsidey - 1
end

"""
    _add_semquad_wall_flux!(F, sq, qt, q, wall)

Add the boundary term `int_wall q phi ds` to the energy right-hand side.  `q` is
the prescribed *outward normal* derivative `dtheta/dn` on that wall (for the
bottom wall, where the outward normal is -z, a positive `q` therefore means
`-dtheta/dz > 0`, i.e. heat entering from below).

The `CartesianBox` method is the historical body, verbatim: the GLL weights
`0.5*hx*sq.w[i]` integrate the wall basis exactly.  The mapped method integrates
the same form with the leaf's mapped face Jacobian and Gauss face weights on the
geometry's own wall sides — `nu_wall_sides(g)`, so on the validation geometries
the logical `y` sides (the box body's walls) and on the annulus the two circles.
A stage-0.5 audit defect (D4) had this method hardcode the logical `y` sides, so
a prescribed flux landed on the annulus's insulating radial cuts while the
circle kept its natural zero-flux condition; the Dirichlet side of the same
branch was already routed (`_semquad_energy_fixed_mapped!`, stage 0.5b1).
On the box map the two methods agree to round-off (they are the same integral,
`t_g269_curved_energy.jl` part (c)); the box body stays untouched.
"""
function _add_semquad_wall_flux!(F::Vector{Float64}, sq::SemQuad, qt::Quadtree,
                                 q::Float64, wall::Symbol)
    if wall === :side
        _add_semquad_wall_flux!(F, sq, qt, q, :left)
        _add_semquad_wall_flux!(F, sq, qt, q, :right)
        return F
    end
    wall in (:top, :bottom, :left, :right) ||
        throw(ArgumentError("wall must be :top, :bottom, :left, :right, or :side"))
    geom = sq.geom
    geom isa CartesianBox &&
        return _add_semquad_wall_flux_box!(F, sq, qt, q, wall)
    return _add_semquad_wall_flux_mapped!(F, geom, sq, q, wall)
end

# Historical box body for :top/:bottom (verbatim) + :left/:right (`V5-P1-09`).
function _add_semquad_wall_flux_box!(F::Vector{Float64}, sq::SemQuad,
                                     qt::Quadtree, q::Float64, wall::Symbol)
    wall in (:top, :bottom, :left, :right) ||
        throw(ArgumentError("wall must be :top, :bottom, :left, or :right"))
    n = sq.p + 1
    if wall === :top || wall === :bottom
        for lf in sq.leaves
            (wall === :top ? lf[3] == sq.ny0 * (1 << lf[1]) - 1 : lf[3] == 0) || continue
            hx = leaf_hx(sq, lf[1])
            ids = sq.elem[lf]
            row = wall === :top ? n : 1
            for i in 1:n
                F[ids[(row - 1) * n + i]] += 0.5 * hx * sq.w[i] * q
            end
        end
    else
        col = wall === :right ? n : 1
        for lf in sq.leaves
            (wall === :right ? lf[2] == sq.nx0 * (1 << lf[1]) - 1 : lf[2] == 0) || continue
            hy = leaf_hy(sq, lf[1])
            ids = sq.elem[lf]
            for j in 1:n
                F[ids[(j - 1) * n + col]] += 0.5 * hy * sq.w[j] * q
            end
        end
    end
    return F
end

function _add_semquad_wall_flux_mapped!(F::Vector{Float64}, g::AbstractGeometry,
                                        sq::SemQuad, q::Float64,
                                        wall::Symbol)
    wall in (:top, :bottom, :left, :right) ||
        throw(ArgumentError("wall must be :top, :bottom, :left, or :right"))
    n = sq.p + 1
    # Stage-0.5 audit defect D4 + V5-P1-09: top/bottom follow `nu_wall_sides(g)`
    # and left/right follow the complementary logical pair (skipping non-`:wall`
    # sides such as `:symmetry` polar axes or `:periodic` seams).
    sideb, sidet = nu_wall_sides(g)
    sidel, sider = (sideb === :xminus || sidet === :xminus) ?
                   (:yminus, :yplus) : (:xminus, :xplus)
    side = wall === :top ? sidet :
           wall === :bottom ? sideb :
           wall === :left ? sidel : sider
    is_wall_side = false
    for b in boundaries(g)
        if b.side === side
            is_wall_side = (b.kind === :wall)
            break
        end
    end
    is_wall_side || return F
    fd = make_fedata(sq.p, sq.p)
    for lf in sq.leaves
        _on_logical_wall(lf, side, sq) || continue
        ids = sq.elem[lf]
        fm = face_metric(g, sq, lf, side, fd)
        for qq in 1:fd.nq
            wq = face_weight(fm, fd, qq) * q
            for ii in 1:n
                gid = _logical_wall_node(ids, n, side, ii)
                F[gid] += wq * fd.phi_v[ii, qq]
            end
        end
    end
    return F
end

# ---------------------------------------------------------------------------
# Stage U5: Params-driven Neumann (`:flux`) and Robin (`:robin`) thermal BCs.
#
# Physical boundary condition on wall Gamma_w with outward unit normal n:
#   -dT/dn = alpha * (T - Twall) + qwall     (alpha = 0 for :flux)
#
# Substituting T = Tbar + theta gives
#   dtheta/dn = -alpha * theta + [alpha * (Twall - Tbar) - qwall - dTbar/dn],
# where dTbar/dn = semquad_base_gradient(pr, g, x, y) * (grad_height(g, x, y) . n).
# Moving -alpha * theta to the LHS adds the symmetric positive semidefinite
# boundary mass matrix (K_rob)_ij = +alpha int_{Gamma_w} phi_i phi_j dS to K,
# and adds F_bc_i = int_{Gamma_w} phi_i [alpha(Twall - Tbar) - qwall - dTbar/dn] dS
# to F.  Both integrals use exact Gauss-Legendre face quadrature `make_fedata(p, p)`.
# ---------------------------------------------------------------------------
function _thermal_wall_params(pr::Params, wall::Symbol)
    if wall === :top
        kind = pr.top_thermal
        qwall = pr.qwall_top
        alpha = kind === :robin ? pr.robin_alpha_top : 0.0
        Twall = pr.Twall_top
    elseif wall === :bottom
        kind = pr.bot_thermal
        qwall = pr.qwall_bot
        alpha = kind === :robin ? pr.robin_alpha_bot : 0.0
        Twall = pr.Twall_bot
    else
        throw(ArgumentError("wall must be :top or :bottom"))
    end
    return kind, qwall, alpha, Twall
end

function _add_semquad_thermal_bc!(K::SparseMatrixCSC{Float64,Int},
                                  F::Vector{Float64},
                                  sq::SemQuad, qt::Quadtree,
                                  pr::Params, wall::Symbol;
                                  var_k::Bool=false)
    kind, qwall, alpha, Twall = _thermal_wall_params(pr, wall)
    kind === :fixed && return K, F
    g = sq.geom
    n = sq.p + 1
    fd = make_fedata(sq.p, sq.p)
    IKr = Int[]; JKr = Int[]; VKr = Float64[]
    if g isa CartesianBox
        row = wall === :top ? n : 1
        ny_out = wall === :top ? 1.0 : -1.0
        y_wall = wall === :top ? 1.0 : 0.0
        Tbar_w = semquad_base_T(pr, y_wall)
        dTbar_dn = var_k ? 0.0 : ny_out * semquad_base_gradient(pr, y_wall)
        rhs_const = alpha * (Twall - Tbar_w) - qwall - dTbar_dn
        for lf in sq.leaves
            (wall === :top ? lf[3] == sq.ny0 * (1 << lf[1]) - 1 : lf[3] == 0) || continue
            hx = leaf_hx(sq, lf[1])
            ids = sq.elem[lf]
            for qq in 1:fd.nq
                wq = 0.5 * hx * fd.gl_w[qq]
                wr = wq * rhs_const
                for i in 1:n
                    gi = ids[(row - 1) * n + i]
                    pi = fd.phi_v[i, qq]
                    F[gi] += wr * pi
                    if alpha > 0.0
                        wa = wq * alpha * pi
                        for j in 1:n
                            gj = ids[(row - 1) * n + j]
                            push!(IKr, gi); push!(JKr, gj)
                            push!(VKr, wa * fd.phi_v[j, qq])
                        end
                    end
                end
            end
        end
    else
        side = wall === :top ? nu_wall_sides(g)[2] : nu_wall_sides(g)[1]
        for lf in sq.leaves
            _on_logical_wall(lf, side, sq) || continue
            ids = sq.elem[lf]
            fm = face_metric(g, sq, lf, side, fd)
            for qq in 1:fd.nq
                x, y = face_point(fm, qq)
                nx, ny = face_normal(fm, qq)
                wq = face_weight(fm, fd, qq)
                Tbar_q = semquad_base_T(pr, g, x, y)
                if var_k
                    dTbar_dn = 0.0
                else
                    ghx, ghy = grad_height(g, x, y)
                    dTbar_dn = semquad_base_gradient(pr, g, x, y) * (ghx * nx + ghy * ny)
                end
                rhs_q = alpha * (Twall - Tbar_q) - qwall - dTbar_dn
                wr = wq * rhs_q
                for ii in 1:n
                    gi = _logical_wall_node(ids, n, side, ii)
                    pi = fd.phi_v[ii, qq]
                    F[gi] += wr * pi
                    if alpha > 0.0
                        wa = wq * alpha * pi
                        for jj in 1:n
                            gj = _logical_wall_node(ids, n, side, jj)
                            push!(IKr, gi); push!(JKr, gj)
                            push!(VKr, wa * fd.phi_v[jj, qq])
                        end
                    end
                end
            end
        end
    end
    if !isempty(IKr)
        K = K + sparse(IKr, JKr, VKr, sq.N, sq.N)
    end
    return K, F
end

# Wall-integrated perturbation derivative `int_wall dtheta/dz dS` (when `var_k=false`)
# or total outward normal heat flux `int_wall k dT/dn dS` (when `var_k=true`),
# evaluated directly from the weak Neumann/Robin boundary law on non-`:fixed` walls.
function _semquad_thermal_wall_flux(sq::SemQuad, pr::Params,
                                    theta::Vector{Float64}, wall::Symbol;
                                    var_k::Bool=false)
    kind, qwall, alpha, Twall = _thermal_wall_params(pr, wall)
    kind === :fixed && throw(ArgumentError("_semquad_thermal_wall_flux called on a :fixed wall"))
    g = sq.geom
    n = sq.p + 1
    fd = make_fedata(sq.p, sq.p)
    s_out = 0.0
    if g isa CartesianBox
        row = wall === :top ? n : 1
        ny_out = wall === :top ? 1.0 : -1.0
        y_wall = wall === :top ? 1.0 : 0.0
        Tbar_w = semquad_base_T(pr, y_wall)
        dTbar_dn = var_k ? 0.0 : ny_out * semquad_base_gradient(pr, y_wall)
        rhs_const = alpha * (Twall - Tbar_w) - qwall - dTbar_dn
        for lf in sq.leaves
            (wall === :top ? lf[3] == sq.ny0 * (1 << lf[1]) - 1 : lf[3] == 0) || continue
            hx = leaf_hx(sq, lf[1])
            ids = sq.elem[lf]
            for qq in 1:fd.nq
                wq = 0.5 * hx * fd.gl_w[qq]
                thq = 0.0
                if alpha > 0.0
                    for i in 1:n
                        thq += theta[ids[(row - 1) * n + i]] * fd.phi_v[i, qq]
                    end
                end
                s_out += wq * (-alpha * thq + rhs_const)
            end
        end
    else
        side = wall === :top ? nu_wall_sides(g)[2] : nu_wall_sides(g)[1]
        for lf in sq.leaves
            _on_logical_wall(lf, side, sq) || continue
            ids = sq.elem[lf]
            fm = face_metric(g, sq, lf, side, fd)
            for qq in 1:fd.nq
                x, y = face_point(fm, qq)
                nx, ny = face_normal(fm, qq)
                wq = face_weight(fm, fd, qq)
                Tbar_q = semquad_base_T(pr, g, x, y)
                if var_k
                    dTbar_dn = 0.0
                else
                    ghx, ghy = grad_height(g, x, y)
                    dTbar_dn = semquad_base_gradient(pr, g, x, y) * (ghx * nx + ghy * ny)
                end
                thq = 0.0
                if alpha > 0.0
                    for ii in 1:n
                        thq += theta[_logical_wall_node(ids, n, side, ii)] * fd.phi_v[ii, qq]
                    end
                end
                s_out += wq * (-alpha * thq + alpha * (Twall - Tbar_q) - qwall - dTbar_dn)
            end
        end
    end
    var_k && return s_out
    return wall === :top ? s_out : -s_out
end
