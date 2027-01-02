# Stage W3: 2-D Axisymmetric Spherical Shell (`AxisymmetricShell <: AbstractGeometry`)
#
# Represents a 3-D spherical shell with azimuthal symmetry (u_phi = 0, d/dphi = 0)
# in right-handed meridian coordinates (R, z) = (x, y):
#
#     r   = R0 + (R1 - R0) * S,                S in [0, 1]
#     phi = phi_min + (phi_max - phi_min) * T, T in [0, 1]
#     (x, y) = (R, z) = (r cos(phi), r sin(phi)),
#
# where phi in [-pi/2, +pi/2] is latitude (south pole -pi/2, equator 0, north
# pole +pi/2), so R = x = r cos(phi) >= 0 and z = y = r sin(phi).
#
# Orientation & Jacobian:
#
#     J_{S,T} = [[d cos(phi), -dphi r sin(phi)],
#                [d sin(phi),  dphi r cos(phi)]],
#     det J_{S,T} = d * dphi * r > 0   EVERYWHERE (right-handed!).
#
# 3-D Revolution Measure:
#
#     measure_weight(g, x, y) = 2 * pi * R = 2 * pi * max(x, 0.0).
#
# Folded into `MappedLeafMetric.detJ` and `MappedFaceMetric.jac`, every volume
# and boundary integral automatically integrates the exact 3-D spherical shell
# volume `V = (4/3) pi (R1^3 - R0^3) * (sin(phi_max) - sin(phi_min))/2` and
# inner/outer shell areas `A_i = 2 pi R_i^2 (sin(phi_max) - sin(phi_min))`
# (`4 pi R0^2`, `4 pi R1^2` for a full meridian `phi in [-pi/2, +pi/2]`).
#
# Axisymmetric 3-D differential operators:
#   * Scalar Laplacian:  div(grad f) = f_RR + f_zz + (1/R) f_R  (so lap(r) = 2/r).
#   * Divergence:        div(u) = du_R/dR + du_z/dz + u_R / R.
#   * Hoop strain rate:  eps_phiphi = u_R / R  (enters Stokes K, Kgeo, Kp,
#                        viscous dissipation, strain-rate invariant, elastic load).
#   * Polar symmetry axes (phi = +-pi/2, R = 0): outward normal is (-1, 0), so
#     free-slip naturally enforces u_R = 0 and tau_Rz = 0 with zero boundary
#     measure (`2*pi*0 = 0`), while interior Gauss-Legendre quadrature points
#     stay strictly at R > 0.

"""
    AxisymmetricShell(R0, R1; phi_min=-pi/2, phi_max=pi/2) <: AbstractGeometry

2-D axisymmetric spherical shell geometry in meridian coordinates
`(x, y) = (R, z) = (r cos phi, r sin phi)` with radius `r in [R0, R1]` and
latitude `phi in [phi_min, phi_max] subseteq [-pi/2, +pi/2]`.

Logical `(S, T) in [0, 1]^2` maps right-handedly with `det J_{S,T} = (R1 - R0)
(phi_max - phi_min) r > 0` everywhere.  The 3-D azimuthal revolution factor
`measure_weight(g, x, y) = 2*pi*R` yields the exact 3-D spherical shell volume
`(4/3)*pi*(R1^3 - R0^3)` and surface areas `4*pi*R0^2`, `4*pi*R1^2` on the
full meridian `[-pi/2, +pi/2]`, with core-to-mantle area ratio `f^2 = (R0/R1)^2`
and exact 3-D spherical `1/r` conductive base state.

Logical boundaries:
- `xminus`: inner sphere `r = R0` (CMB), outward normal `-e_r`, tag `:inner`
- `xplus`:  outer sphere `r = R1` (surface), outward normal `+e_r`, tag `:outer`
- `yminus`: south boundary `phi = phi_min` (`:symmetry`/`:south_axis` when `-pi/2`, else `:wall`/`:seam_lo`)
- `yplus`:  north boundary `phi = phi_max` (`:symmetry`/`:north_axis` when `+pi/2`, else `:wall`/`:seam_hi`)
"""
struct AxisymmetricShell <: AbstractGeometry
    R0::Float64
    R1::Float64
    phi_min::Float64
    phi_max::Float64

    function AxisymmetricShell(R0::Float64, R1::Float64,
                               phi_min::Float64, phi_max::Float64)
        isfinite(R0) && isfinite(R1) && isfinite(phi_min) && isfinite(phi_max) ||
            throw(ArgumentError("AxisymmetricShell: R0, R1, phi_min, phi_max must be finite " *
                                "(got R0=$R0, R1=$R1, phi_min=$phi_min, phi_max=$phi_max)"))
        R0 > 0.0 ||
            throw(ArgumentError("AxisymmetricShell: inner radius R0 must be > 0 (got $R0)"))
        R1 > R0 ||
            throw(ArgumentError("AxisymmetricShell: R1 must be > R0 (got R0=$R0, R1=$R1)"))
        halfpi = 0.5 * pi
        phi_min >= -halfpi - 1.0e-15 && phi_max <= halfpi + 1.0e-15 ||
            throw(ArgumentError("AxisymmetricShell: latitude [phi_min, phi_max] must lie in " *
                                "[-pi/2, +pi/2] (got [$phi_min, $phi_max])"))
        phi_lo = max(phi_min, -halfpi)
        phi_hi = min(phi_max, halfpi)
        phi_hi > phi_lo ||
            throw(ArgumentError("AxisymmetricShell: phi_max must be strictly greater than phi_min " *
                                "(got phi_min=$phi_min, phi_max=$phi_max)"))
        d = R1 - R0
        dphi = phi_hi - phi_lo
        (isfinite(d) && d > 0.0 && isfinite(d * dphi)) ||
            throw(ArgumentError("AxisymmetricShell: map Jacobian must be finite and positive"))
        return new(R0, R1, phi_lo, phi_hi)
    end
end

AxisymmetricShell(R0::Real, R1::Real;
                  phi_min::Real=-0.5 * pi, phi_max::Real=0.5 * pi) =
    AxisymmetricShell(Float64(R0), Float64(R1), Float64(phi_min), Float64(phi_max))

AxisymmetricShell(R0::Real, R1::Real, phi_min::Real, phi_max::Real) =
    AxisymmetricShell(Float64(R0), Float64(R1), Float64(phi_min), Float64(phi_max))

@inline _geom_periodic(::AxisymmetricShell) = false

# Exact trig at exact poles so R = x = 0.0 cleanly on the polar symmetry axis.
@inline function _axisym_sincos(phi::Float64)
    halfpi = 0.5 * pi
    if phi == halfpi
        return (1.0, 0.0)
    elseif phi == -halfpi
        return (-1.0, 0.0)
    end
    return sincos(phi)
end

# --- identity (checkpoint config, restart guard, cache stamp) ---------------

geometry_name(::AxisymmetricShell) = :AxisymmetricShell

function geometry_identity(g::AxisymmetricShell)
    return string("AxisymmetricShell(R0=", _geom_number(g.R0),
                  ",R1=", _geom_number(g.R1),
                  ",phi_min=", _geom_number(g.phi_min),
                  ",phi_max=", _geom_number(g.phi_max), ")")
end

function geometry_stamp(g::AxisymmetricShell)
    return hash((UInt8(6), reinterpret(UInt64, g.R0), reinterpret(UInt64, g.R1),
                 reinterpret(UInt64, g.phi_min), reinterpret(UInt64, g.phi_max)))
end

# --- map, analytic inverse, Jacobian, Hessian -------------------------------

@inline function logical_map(g::AxisymmetricShell, S::Float64, T::Float64)
    r = g.R0 + (g.R1 - g.R0) * S
    phi = g.phi_min + (g.phi_max - g.phi_min) * T
    sphi, cphi = _axisym_sincos(phi)
    return (r * cphi, r * sphi)
end

@inline function element_inverse(g::AxisymmetricShell, lay, x::Float64, y::Float64)
    r = hypot(x, y)
    S = (r - g.R0) / (g.R1 - g.R0)
    phi = atan(y, max(x, 0.0))
    T = (phi - g.phi_min) / (g.phi_max - g.phi_min)
    return (S, T)
end

@inline function element_jacobian(g::AxisymmetricShell, lay, lf::NTuple{3,Int},
                                  xi::Float64, eta::Float64)
    S, T = global_logical(lay, lf, xi, eta)
    d = g.R1 - g.R0
    dphi = g.phi_max - g.phi_min
    r = g.R0 + d * S
    phi = g.phi_min + dphi * T
    l = lf[1]
    hS = 0.5 / leaf_nside_x(lay, l)
    hT = 0.5 / leaf_nside_y(lay, l)
    sphi, cphi = _axisym_sincos(phi)
    a = cphi * d * hS
    b = -dphi * r * sphi * hT
    c = sphi * d * hS
    e = dphi * r * cphi * hT
    return ((a, b, c, e), a * e - b * c)
end

@inline function element_hessian(g::AxisymmetricShell, lay, lf::NTuple{3,Int},
                                 xi::Float64, eta::Float64)
    S, T = global_logical(lay, lf, xi, eta)
    d = g.R1 - g.R0
    dphi = g.phi_max - g.phi_min
    r = g.R0 + d * S
    phi = g.phi_min + dphi * T
    l = lf[1]
    hS = 0.5 / leaf_nside_x(lay, l)
    hT = 0.5 / leaf_nside_y(lay, l)
    f2 = dphi * dphi * r * hT * hT
    sphi, cphi = _axisym_sincos(phi)
    return (0.0, -dphi * d * hS * hT * sphi, -f2 * cphi,
            0.0, dphi * d * hS * hT * cphi, -f2 * sphi)
end

# --- physical height, depth, gravity, 3-D revolution measure ----------------

@inline height(g::AxisymmetricShell, x::Float64, y::Float64) = hypot(x, y) - g.R0
@inline _geom_height_span(g::AxisymmetricShell) = g.R1 - g.R0
@inline depth(g::AxisymmetricShell, x::Float64, y::Float64) = _geom_height_span(g) - height(g, x, y)
@inline function grad_height(g::AxisymmetricShell, x::Float64, y::Float64)
    r = hypot(x, y)
    return (x / r, y / r)
end
# 3-D spherical radial Laplacian: div_{3D}(grad r) = 2 / r.
@inline height_laplacian(g::AxisymmetricShell, x::Float64, y::Float64) =
    2.0 / hypot(x, y)
@inline function gravity(g::AxisymmetricShell, x::Float64, y::Float64)
    r = hypot(x, y)
    return (-x / r, -y / r)
end
@inline gravity_magnitude(::AxisymmetricShell, x::Float64, y::Float64) = 1.0

# 3-D azimuthal revolution factor `2 * pi * R` (`R = x >= 0`).
@inline measure_weight(::AxisymmetricShell, x::Float64, y::Float64) =
    2.0 * pi * max(x, 0.0)

# --- boundary registry & Nusselt walls --------------------------------------

function boundaries(g::AxisymmetricShell)
    halfpi = 0.5 * pi
    lo_pole = abs(g.phi_min + halfpi) <= 1.0e-14
    hi_pole = abs(g.phi_max - halfpi) <= 1.0e-14
    return (LogicalBoundary(:xminus, :wall, :inner),
            LogicalBoundary(:xplus, :wall, :outer),
            LogicalBoundary(:yminus, lo_pole ? :symmetry : :wall,
                            lo_pole ? :south_axis : :seam_lo),
            LogicalBoundary(:yplus, hi_pole ? :symmetry : :wall,
                            hi_pole ? :north_axis : :seam_hi))
end

@inline nu_wall_sides(::AxisymmetricShell) = (:xminus, :xplus)
