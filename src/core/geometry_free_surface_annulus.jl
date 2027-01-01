# Stage W4: Annular ALE Free Surface geometry (`FreeSurfaceAnnulus <: AbstractGeometry`).
#
# Maps the logical square `[0, 1]^2` onto a smoothly deformed 2-D polar annulus
# (wedge `seam = :wall` with `0 < Phi <= 2*pi`, or periodic closed ring
# `seam = :periodic` with `Phi == 2*pi`):
#
#     phi(T)   = Phi * T,
#     r(S, T)  = (R0 + b(phi)) + S * ((R1 - R0) + h(phi) - b(phi))   [:linear]
#              = R0 + S * (R1 - R0) + D_r(S, T)                      [:laplace / :weighted_laplace]
#     (x, y)   = (r cos phi, r sin phi),
#
# where `h(phi)` (outer surface radial perturbation from `R1`) and `b(phi)`
# (inner CMB radial perturbation from `R0`) are C^2 cubic splines (`:periodic`
# on closed rings, `:clamped` or `:natural` on wedges) and `D_r(S, T)` is an
# optional C^2 bicubic harmonic / boundary-stiffened weighted-Laplace internal
# radial displacement field (`_HarmonicALEField`).
#
# Physical gravity is strictly radial `(-x/r, -y/r)` regardless of surface
# slope, so buoyancy forces remain purely radial (`+e_r`) on deformed
# topography.  Logical sides match `PolarAnnulus`: `:xminus` = inner CMB (`S=0`),
# `:xplus` = outer surface (`S=1`), `:yminus`/`:yplus` = angular cuts or
# periodic seam (`T=0, 1`).

function _fsa_compute_stamp(R0::Float64, R1::Float64, Phi::Float64,
                            seam::Symbol, phis::Vector{Float64},
                            top_h::Vector{Float64}, bot_h::Vector{Float64},
                            spline_bc::Symbol)::UInt64
    h = hash((UInt8(7), reinterpret(UInt64, R0), reinterpret(UInt64, R1),
              reinterpret(UInt64, Phi),
              seam === :periodic ? UInt8(1) : UInt8(2),
              spline_bc === :periodic ? UInt8(3) :
              (spline_bc === :clamped ? UInt8(1) : UInt8(2)),
              UInt64(length(phis))))
    @inbounds for i in eachindex(phis)
        h = hash(reinterpret(UInt64, phis[i]), h)
        h = hash(reinterpret(UInt64, top_h[i]), h)
        h = hash(reinterpret(UInt64, bot_h[i]), h)
    end
    return UInt64(h)
end

"""
    FreeSurfaceAnnulus(R0, R1, Phi, phis, top_h; bot_h=..., seam=:wall,
                       spline_bc=..., ale_smoothing=:linear, ale_stiff_wall=0.0)
    FreeSurfaceAnnulus(R0, R1, Phi, top_h; bot_h=..., seam=:wall, ...)
    FreeSurfaceAnnulus(; R0=1.22, R1=2.22, Phi=2*pi, nphi=65, seam=:periodic,
                       top_fun=nothing, bot_fun=nothing, spline_bc=...,
                       ale_smoothing=:linear, ale_stiff_wall=0.0)

Production annular ALE free-surface geometry (`FreeSurfaceAnnulus <: AbstractGeometry`):
a smoothly deformed 2-D polar annulus (bounded wedge `seam = :wall` or closed
periodic ring `seam = :periodic` with `Phi = 2*pi`) with C^2 cubic-spline
radial elevation perturbations `h(phi)` (outer surface, relative to `R1`) and
`b(phi)` (inner CMB, relative to `R0`).

Supports three internal ALE radial mesh mappings via `ale_smoothing`:
- `:linear` (default): linear radial stretching between `R0 + b(phi)` and `R1 + h(phi)`.
- `:laplace`: harmonic polar Laplace internal radial displacement (`div(grad D_r) = 0`).
- `:weighted_laplace`: boundary-stiffened weighted polar Laplace smoothing
  (`ale_stiff_wall > 0`, default `15.0`) that protects thin surface/CMB boundary
  layers from crushing under large-amplitude localized topography.

Physical gravity is strictly radial `(-x/r, -y/r)` so sloped surface relief
produces zero spurious tangential buoyancy.
"""
struct FreeSurfaceAnnulus <: AbstractGeometry
    R0::Float64
    R1::Float64
    Φ::Float64
    seam::Symbol
    phis::Vector{Float64}
    top_h::Vector{Float64}
    top_m::Vector{Float64}
    bot_h::Vector{Float64}
    bot_m::Vector{Float64}
    spline_bc::Symbol
    uniform::Bool
    inv_dphi::Float64
    harmonic::Union{Nothing,_HarmonicALEField}
    stamp::UInt64

    function FreeSurfaceAnnulus(R0::Float64, R1::Float64, Phi::Float64,
                                seam::Symbol, phis_in::Vector{Float64},
                                top_in::Vector{Float64}, bot_in::Vector{Float64},
                                spline_bc::Symbol;
                                ale_smoothing::Symbol=:linear,
                                ale_stiff_wall::Float64=0.0,
                                nr_h::Int=17)
        isfinite(R0) && R0 > 0.0 ||
            throw(ArgumentError("FreeSurfaceAnnulus: R0 must be positive and finite (got $R0)"))
        isfinite(R1) && R1 > R0 ||
            throw(ArgumentError("FreeSurfaceAnnulus: R1 ($R1) must be finite and > R0 ($R0)"))
        isfinite(Phi) && Phi > 0.0 && Phi <= 2.0 * pi + 1.0e-12 ||
            throw(ArgumentError("FreeSurfaceAnnulus: Phi must be in (0, 2*pi] (got $Phi)"))
        seam in (:wall, :periodic) ||
            throw(ArgumentError("FreeSurfaceAnnulus: seam must be :wall or :periodic (got :$seam)"))
        if seam === :periodic
            abs(Phi - 2.0 * pi) <= 1.0e-12 ||
                throw(ArgumentError("FreeSurfaceAnnulus: periodic ring requires Phi == 2*pi (got $Phi)"))
            Phi = 2.0 * pi
            spline_bc === :periodic ||
                throw(ArgumentError("FreeSurfaceAnnulus: periodic ring requires spline_bc = :periodic (got :$spline_bc)"))
        else
            spline_bc in (:clamped, :natural) ||
                throw(ArgumentError("FreeSurfaceAnnulus: wedge spline_bc must be :clamped or :natural (got :$spline_bc)"))
        end
        ale_smoothing in (:linear, :laplace, :weighted_laplace) ||
            throw(ArgumentError("FreeSurfaceAnnulus: ale_smoothing must be :linear, :laplace, or :weighted_laplace (got :$ale_smoothing)"))
        isfinite(ale_stiff_wall) && ale_stiff_wall >= 0.0 ||
            throw(ArgumentError("FreeSurfaceAnnulus: ale_stiff_wall must be finite and >= 0 (got $ale_stiff_wall)"))

        n = length(phis_in)
        min_n = seam === :periodic ? 4 : 2
        n >= min_n ||
            throw(ArgumentError("FreeSurfaceAnnulus: needs at least $min_n angular knots (got $n)"))
        length(top_in) == n ||
            throw(ArgumentError("FreeSurfaceAnnulus: top_h length ($(length(top_in))) != phis length ($n)"))
        length(bot_in) == n ||
            throw(ArgumentError("FreeSurfaceAnnulus: bot_h length ($(length(bot_in))) != phis length ($n)"))

        phis = copy(phis_in)
        top_h = copy(top_in)
        bot_h = copy(bot_in)
        all(isfinite, phis) && all(isfinite, top_h) && all(isfinite, bot_h) ||
            throw(ArgumentError("FreeSurfaceAnnulus: phis, top_h, and bot_h must be finite"))
        abs(phis[1]) <= 1.0e-14 * max(Phi, 1.0) ||
            throw(ArgumentError("FreeSurfaceAnnulus: phis[1] must be 0.0 (got $(phis[1]))"))
        abs(phis[n] - Phi) <= 1.0e-12 * max(Phi, 1.0) ||
            throw(ArgumentError("FreeSurfaceAnnulus: phis[end] must equal Phi=$Phi (got $(phis[n]))"))
        phis[1] = 0.0
        phis[n] = Phi
        @inbounds for i in 1:(n - 1)
            phis[i + 1] > phis[i] ||
                throw(ArgumentError("FreeSurfaceAnnulus: phis must be strictly increasing at index $i"))
        end
        if seam === :periodic
            abs(top_h[n] - top_h[1]) <= 1.0e-10 * max(1.0, abs(top_h[1])) ||
                throw(ArgumentError("FreeSurfaceAnnulus: periodic top_h[end] ($(top_h[n])) must equal top_h[1] ($(top_h[1]))"))
            abs(bot_h[n] - bot_h[1]) <= 1.0e-10 * max(1.0, abs(bot_h[1])) ||
                throw(ArgumentError("FreeSurfaceAnnulus: periodic bot_h[end] ($(bot_h[n])) must equal bot_h[1] ($(bot_h[1]))"))
            top_h[n] = top_h[1]
            bot_h[n] = bot_h[1]
        end

        top_m = _fs_spline_build_any(phis, top_h; bc=spline_bc)
        bot_m = _fs_spline_build_any(phis, bot_h; bc=spline_bc)
        dp0 = phis[2] - phis[1]
        unif = true
        tol_u = 1.0e-12 * max(dp0, Phi / (n - 1))
        @inbounds for i in 2:(n - 1)
            if abs((phis[i + 1] - phis[i]) - dp0) > tol_u
                unif = false
                break
            end
        end
        inv_dphi = unif ? 1.0 / dp0 : 0.0

        # Verify strictly positive inner radius and shell thickness at knots & midpoints
        dR = R1 - R0
        @inbounds for i in 1:n
            rin = R0 + bot_h[i]
            rout = R1 + top_h[i]
            rin > 1.0e-6 ||
                throw(ArgumentError("FreeSurfaceAnnulus: non-positive inner radius $rin at knot $i"))
            rout - rin > 1.0e-6 * dR ||
                throw(ArgumentError("FreeSurfaceAnnulus: non-positive radial thickness $(rout - rin) at knot $i"))
        end
        @inbounds for i in 1:(n - 1)
            pm = 0.5 * (phis[i] + phis[i + 1])
            hm = _fs_spline_eval(phis, top_h, top_m, unif, inv_dphi, pm)[1]
            bm = _fs_spline_eval(phis, bot_h, bot_m, unif, inv_dphi, pm)[1]
            rin = R0 + bm
            rout = R1 + hm
            rin > 1.0e-6 && (rout - rin) > 1.0e-6 * dR ||
                throw(ArgumentError("FreeSurfaceAnnulus: spline overshoot produced invalid radii ($rin, $rout) at phi=$pm"))
        end

        hf = if ale_smoothing === :linear
            nothing
        else
            hfield = _solve_harmonic_annulus_field(R0, R1, Phi, seam, phis,
                                                   top_h, bot_h, spline_bc;
                                                   nr_h=nr_h, mode=ale_smoothing,
                                                   stiff_wall=ale_stiff_wall)
            for T_c in range(0.0, 1.0; length=max(2 * n - 1, 9)),
                S_c in range(0.0, 1.0; length=max(2 * nr_h - 1, 9))
                d, dS, _, _, _, _ = _harmonic_eval(hfield, S_c, T_c)
                rc = R0 + dR * S_c + d
                (rc > 1.0e-6 && dR + dS > 1.0e-6 * dR) ||
                    throw(ArgumentError("FreeSurfaceAnnulus: harmonic ALE smoothing folded mesh " *
                                        "(r=$rc, dr/dS=$(dR + dS) at S=$S_c, T=$T_c); " *
                                        "use ale_smoothing=:weighted_laplace with larger ale_stiff_wall"))
            end
            hfield
        end
        st = _fsa_compute_stamp(R0, R1, Phi, seam, phis, top_h, bot_h, spline_bc)
        if hf !== nothing
            st = UInt64(hash(hf.stamp, st))
        end
        return new(R0, R1, Phi, seam, phis, top_h, top_m, bot_h, bot_m,
                   spline_bc, unif, inv_dphi, hf, st)
    end
end

function FreeSurfaceAnnulus(R0::Real, R1::Real, Phi::Real,
                            phis::AbstractVector{<:Real},
                            top_h::AbstractVector{<:Real};
                            bot_h::AbstractVector{<:Real}=zeros(Float64, length(phis)),
                            seam::Symbol=:wall,
                            spline_bc::Symbol=(seam === :periodic ? :periodic : :clamped),
                            ale_smoothing::Symbol=:linear,
                            ale_stiff_wall::Real=0.0,
                            nr_h::Integer=17)
    return FreeSurfaceAnnulus(Float64(R0), Float64(R1), Float64(Phi), seam,
                              Float64.(collect(phis)), Float64.(collect(top_h)),
                              Float64.(collect(bot_h)), spline_bc;
                              ale_smoothing=ale_smoothing,
                              ale_stiff_wall=Float64(ale_stiff_wall),
                              nr_h=Int(nr_h))
end

function FreeSurfaceAnnulus(R0::Real, R1::Real, Phi::Real,
                            top_h::AbstractVector{<:Real};
                            bot_h::AbstractVector{<:Real}=zeros(Float64, length(top_h)),
                            seam::Symbol=:wall,
                            spline_bc::Symbol=(seam === :periodic ? :periodic : :clamped),
                            ale_smoothing::Symbol=:linear,
                            ale_stiff_wall::Real=0.0,
                            nr_h::Integer=17)
    n = length(top_h)
    Phif = Float64(Phi)
    phis = collect(range(0.0, Phif; length=n))
    return FreeSurfaceAnnulus(Float64(R0), Float64(R1), Phif, seam, phis,
                              Float64.(collect(top_h)), Float64.(collect(bot_h)),
                              spline_bc;
                              ale_smoothing=ale_smoothing,
                              ale_stiff_wall=Float64(ale_stiff_wall),
                              nr_h=Int(nr_h))
end

function FreeSurfaceAnnulus(; R0::Real=1.22, R1::Real=2.22,
                            Phi::Real=2.0 * pi, nphi::Integer=65,
                            seam::Symbol=(abs(Float64(Phi) - 2.0 * pi) <= 1.0e-12 ? :periodic : :wall),
                            top_fun::Union{Nothing,Function}=nothing,
                            bot_fun::Union{Nothing,Function}=nothing,
                            spline_bc::Symbol=(seam === :periodic ? :periodic : :clamped),
                            ale_smoothing::Symbol=:linear,
                            ale_stiff_wall::Real=0.0,
                            nr_h::Integer=17)
    Phif = Float64(Phi)
    phis = collect(range(0.0, Phif; length=Int(nphi)))
    top_h = top_fun === nothing ? zeros(Float64, Int(nphi)) :
            Float64[Float64(top_fun(p)) for p in phis]
    bot_h = bot_fun === nothing ? zeros(Float64, Int(nphi)) :
            Float64[Float64(bot_fun(p)) for p in phis]
    if seam === :periodic
        top_h[end] = top_h[1]
        bot_h[end] = bot_h[1]
    end
    return FreeSurfaceAnnulus(Float64(R0), Float64(R1), Phif, seam, phis,
                              top_h, bot_h, spline_bc;
                              ale_smoothing=ale_smoothing,
                              ale_stiff_wall=Float64(ale_stiff_wall),
                              nr_h=Int(nr_h))
end

Base.:(==)(a::FreeSurfaceAnnulus, b::FreeSurfaceAnnulus) =
    a.stamp == b.stamp && a.R0 == b.R0 && a.R1 == b.R1 && a.Φ == b.Φ &&
    a.seam === b.seam && a.spline_bc === b.spline_bc &&
    a.phis == b.phis && a.top_h == b.top_h && a.bot_h == b.bot_h &&
    ((a.harmonic === nothing && b.harmonic === nothing) ||
     (a.harmonic !== nothing && b.harmonic !== nothing &&
      a.harmonic.stamp == b.harmonic.stamp))

Base.hash(g::FreeSurfaceAnnulus, h::UInt) = hash(g.stamp, h)

# ---------------------------------------------------------------------------
# Elevation accessors (phi in [0, Phi], wrapped on periodic ring)
# ---------------------------------------------------------------------------

@inline function _fsa_wrap_phi(g::FreeSurfaceAnnulus, phi::Float64)
    return g.seam === :periodic ? mod(phi, g.Φ) : clamp(phi, 0.0, g.Φ)
end

@inline function _fsa_phi_from_xy(g::FreeSurfaceAnnulus, x::Float64, y::Float64)
    phi = atan(y, x)
    phi < 0.0 && (phi += 2.0 * pi)
    if g.seam === :periodic
        return mod(phi, g.Φ)
    end
    if phi > g.Φ
        return (2.0 * pi - phi) < (phi - g.Φ) ? 0.0 : g.Φ
    end
    return phi
end

@inline function fs_top_elevation(g::FreeSurfaceAnnulus, phi::Float64)
    pw = _fsa_wrap_phi(g, phi)
    return _fs_spline_eval(g.phis, g.top_h, g.top_m, g.uniform, g.inv_dphi, pw)[1]
end
@inline fs_top_elevation(g::FreeSurfaceAnnulus, phi::Real) =
    fs_top_elevation(g, Float64(phi))

@inline function fs_bot_elevation(g::FreeSurfaceAnnulus, phi::Float64)
    pw = _fsa_wrap_phi(g, phi)
    return _fs_spline_eval(g.phis, g.bot_h, g.bot_m, g.uniform, g.inv_dphi, pw)[1]
end
@inline fs_bot_elevation(g::FreeSurfaceAnnulus, phi::Real) =
    fs_bot_elevation(g, Float64(phi))

function fs_mean_elevation(g::FreeSurfaceAnnulus; side::Symbol=:top)
    if side === :top
        return _fs_spline_integral(g.phis, g.top_h, g.top_m) / g.Φ
    elseif side === :bottom
        return _fs_spline_integral(g.phis, g.bot_h, g.bot_m) / g.Φ
    end
    throw(ArgumentError("fs_mean_elevation: side must be :top or :bottom (got :$side)"))
end

# ---------------------------------------------------------------------------
# AbstractGeometry interface for FreeSurfaceAnnulus
# ---------------------------------------------------------------------------

geometry_name(::FreeSurfaceAnnulus) = :FreeSurfaceAnnulus

function geometry_identity(g::FreeSurfaceAnnulus)
    base = string("FreeSurfaceAnnulus(R0=", _geom_number(g.R0),
                  ",R1=", _geom_number(g.R1),
                  ",Phi=", _geom_number(g.Φ),
                  ",seam=", String(g.seam),
                  ",nphi=", length(g.phis),
                  ",spline_bc=", String(g.spline_bc))
    if !g.uniform
        base = string(base, ",phis_hash=", string(_fs_knot_fingerprint(g.phis); base=16))
    end
    hf = g.harmonic
    if hf !== nothing
        base = string(base, ",ale=", String(hf.mode),
                      ",sw=", _geom_number(hf.stiff_wall),
                      ",nr_h=", length(hf.s_knots))
    end
    return string(base, ")")
end

@inline geometry_stamp(g::FreeSurfaceAnnulus) = g.stamp
@inline _geom_periodic_y(g::FreeSurfaceAnnulus) = g.seam === :periodic

function _fsa_r_and_derivs(g::FreeSurfaceAnnulus, S::Float64, T::Float64)
    dR = g.R1 - g.R0
    hf = g.harmonic
    if hf !== nothing
        d, dS, dT, dSS, dST, dTT = _harmonic_eval(hf, S, T)
        return (g.R0 + dR * S + d, dR + dS, dT, dSS, dST, dTT)
    end
    phi = _fsa_wrap_phi(g, g.Φ * T)
    h, hp, hpp = _fs_spline_eval(g.phis, g.top_h, g.top_m, g.uniform, g.inv_dphi, phi)
    b, bp, bpp = _fs_spline_eval(g.phis, g.bot_h, g.bot_m, g.uniform, g.inv_dphi, phi)
    H = dR + h - b
    Hp = hp - bp
    Hpp = hpp - bpp
    r = g.R0 + b + S * H
    r_S = H
    r_T = (bp + S * Hp) * g.Φ
    r_ST = Hp * g.Φ
    r_TT = (bpp + S * Hpp) * g.Φ * g.Φ
    return (r, r_S, r_T, 0.0, r_ST, r_TT)
end

function logical_map(g::FreeSurfaceAnnulus, S::Float64, T::Float64)
    phi = g.Φ * T
    dR = g.R1 - g.R0
    hf = g.harmonic
    r = if hf !== nothing
        g.R0 + dR * S + _harmonic_eval(hf, S, T)[1]
    else
        pw = _fsa_wrap_phi(g, phi)
        h = _fs_spline_eval(g.phis, g.top_h, g.top_m, g.uniform, g.inv_dphi, pw)[1]
        b = _fs_spline_eval(g.phis, g.bot_h, g.bot_m, g.uniform, g.inv_dphi, pw)[1]
        g.R0 + b + S * (dR + h - b)
    end
    s, c = sincos(phi)
    return (r * c, r * s)
end

function element_inverse(g::FreeSurfaceAnnulus, lay, x::Float64, y::Float64)
    phi = _fsa_phi_from_xy(g, x, y)
    T = phi / g.Φ
    r = hypot(x, y)
    dR = g.R1 - g.R0
    h = _fs_spline_eval(g.phis, g.top_h, g.top_m, g.uniform, g.inv_dphi, phi)[1]
    b = _fs_spline_eval(g.phis, g.bot_h, g.bot_m, g.uniform, g.inv_dphi, phi)[1]
    S0 = (r - (g.R0 + b)) / (dR + h - b)
    hf = g.harmonic
    if hf !== nothing
        return (_harmonic_invert_annulus_S(hf, T, g.R0, dR, r, S0), T)
    end
    return (S0, T)
end

function element_jacobian(g::FreeSurfaceAnnulus, lay, lf::NTuple{3,Int},
                                  xi::Float64, eta::Float64)
    S, T = global_logical(lay, lf, xi, eta)
    l = lf[1]
    dS_dxi = 0.5 / leaf_nside_x(lay, l)
    dT_deta = 0.5 / leaf_nside_y(lay, l)
    r, r_S, r_T, _, _, _ = _fsa_r_and_derivs(g, S, T)
    s, c = sincos(g.Φ * T)
    a = r_S * c * dS_dxi
    bb = (r_T * c - r * g.Φ * s) * dT_deta
    cc = r_S * s * dS_dxi
    dd = (r_T * s + r * g.Φ * c) * dT_deta
    detJ = r * r_S * g.Φ * dS_dxi * dT_deta
    return ((a, bb, cc, dd), detJ)
end

function element_hessian(g::FreeSurfaceAnnulus, lay, lf::NTuple{3,Int},
                                 xi::Float64, eta::Float64)
    S, T = global_logical(lay, lf, xi, eta)
    l = lf[1]
    dS_dxi = 0.5 / leaf_nside_x(lay, l)
    dT_deta = 0.5 / leaf_nside_y(lay, l)
    r, r_S, r_T, r_SS, r_ST, r_TT = _fsa_r_and_derivs(g, S, T)
    Phi = g.Φ
    s, c = sincos(Phi * T)
    x_SS = r_SS * c
    y_SS = r_SS * s
    x_ST = r_ST * c - r_S * Phi * s
    y_ST = r_ST * s + r_S * Phi * c
    r_p2 = r_TT - r * Phi * Phi
    two_rTp = 2.0 * r_T * Phi
    x_TT = r_p2 * c - two_rTp * s
    y_TT = r_p2 * s + two_rTp * c
    dS2 = dS_dxi * dS_dxi
    dST = dS_dxi * dT_deta
    dT2 = dT_deta * dT_deta
    return (x_SS * dS2, x_ST * dST, x_TT * dT2,
            y_SS * dS2, y_ST * dST, y_TT * dT2)
end

function height(g::FreeSurfaceAnnulus, x::Float64, y::Float64)
    phi = _fsa_phi_from_xy(g, x, y)
    r = hypot(x, y)
    dR = g.R1 - g.R0
    h = _fs_spline_eval(g.phis, g.top_h, g.top_m, g.uniform, g.inv_dphi, phi)[1]
    b = _fs_spline_eval(g.phis, g.bot_h, g.bot_m, g.uniform, g.inv_dphi, phi)[1]
    S0 = (r - (g.R0 + b)) / (dR + h - b)
    hf = g.harmonic
    if hf !== nothing
        return _harmonic_invert_annulus_S(hf, phi / g.Φ, g.R0, dR, r, S0)
    end
    return S0
end

@inline depth(g::FreeSurfaceAnnulus, x::Float64, y::Float64) =
    1.0 - height(g, x, y)

function grad_height(g::FreeSurfaceAnnulus, x::Float64, y::Float64)
    phi = _fsa_phi_from_xy(g, x, y)
    T = phi / g.Φ
    S = height(g, x, y)
    r, r_S, r_T, _, _, _ = _fsa_r_and_derivs(g, S, T)
    inv_rS = 1.0 / r_S
    r_phi = r_T / g.Φ
    Sr = inv_rS
    Sphi_r = -(r_phi * inv_rS) / max(r, 1.0e-30)
    s, c = sincos(phi)
    return (Sr * c - Sphi_r * s, Sr * s + Sphi_r * c)
end

function height_laplacian(g::FreeSurfaceAnnulus, x::Float64, y::Float64)
    phi = _fsa_phi_from_xy(g, x, y)
    T = phi / g.Φ
    S = height(g, x, y)
    r, r_S, r_T, r_SS, r_ST, r_TT = _fsa_r_and_derivs(g, S, T)
    inv_Phi = 1.0 / g.Φ
    inv_rS = 1.0 / r_S
    r_phi = r_T * inv_Phi
    r_Sphi = r_ST * inv_Phi
    r_phiphi = r_TT * inv_Phi * inv_Phi
    Sr = inv_rS
    Sphi = -r_phi * inv_rS
    Srr = -(r_SS * Sr * Sr) * inv_rS
    Sphiphi = -(r_phiphi + 2.0 * r_Sphi * Sphi + r_SS * Sphi * Sphi) * inv_rS
    r_safe = max(r, 1.0e-30)
    return Srr + Sr / r_safe + Sphiphi / (r_safe * r_safe)
end

# Strictly radial physical gravity `(-x/r, -y/r)` regardless of surface slope.
@inline function gravity(::FreeSurfaceAnnulus, x::Float64, y::Float64)
    inv_r = 1.0 / max(hypot(x, y), 1.0e-30)
    return (-x * inv_r, -y * inv_r)
end
@inline gravity_magnitude(::FreeSurfaceAnnulus, x::Float64, y::Float64) = 1.0

function boundaries(g::FreeSurfaceAnnulus)
    if g.seam === :periodic
        return (LogicalBoundary(:xminus, :wall, :inner),
                LogicalBoundary(:xplus, :wall, :outer),
                LogicalBoundary(:yminus, :periodic, :seam),
                LogicalBoundary(:yplus, :periodic, :seam))
    end
    return (LogicalBoundary(:xminus, :wall, :inner),
            LogicalBoundary(:xplus, :wall, :outer),
            LogicalBoundary(:yminus, :wall, :cut0),
            LogicalBoundary(:yplus, :wall, :cut1))
end

@inline nu_wall_sides(::FreeSurfaceAnnulus) = (:xminus, :xplus)

# Weak base-state diffusion flag: piecewise C^2 free-surface spline maps always
# integrate `-int k grad(phi) . grad(Tbar)` weakly for exact discrete GCL.
@inline _geom_weak_base(::AbstractGeometry) = false
@inline _geom_weak_base(::FreeSurfaceBox) = true
@inline _geom_weak_base(::FreeSurfaceAnnulus) = true
