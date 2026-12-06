# Stage V4: True ALE Free Surface geometry (`FreeSurfaceBox <: AbstractGeometry`).
#
# Maps the logical rectangle `[0, 1]^2` onto the smoothly deformed domain
#
#     x(S, T) = Lx * S,
#     y(S, T) = b(x) + T * (1 + h(x) - b(x)),
#
# where `h(x)` (top displacement from `y = 1`) and `b(x)` (bottom displacement
# from `y = 0`) are C^2 cubic splines on knot vector `xs in [0, Lx]` with
# clamped zero-slope (`h'(0) = h'(Lx) = 0`, matching reflecting free-slip side
# walls) or natural (`h''(0) = h''(Lx) = 0`) endpoint conditions.
#
# Analytical inverse, Jacobian, and Hessian are exact from the spline
# `(val, d1, d2)`, so mapped Stokes, matrix-free KOp, GMG, mapped energy, EV
# map curvature, CBF diagnostics, tracers, and VTU/XDMF export all work without
# approximation or numerical differentiation.  Physical gravity is strictly
# vertical `(0, -1)` so sloped free-surface topography induces zero spurious
# horizontal buoyancy (`V2-BUG-009`).

# ---------------------------------------------------------------------------
# 1. C^2 cubic spline helpers (zero external dependencies)
# ---------------------------------------------------------------------------

# Solve tridiagonal system `a[i-1]*x[i-1] + b[i]*x[i] + c[i]*x[i+1] = d[i]`
# via Thomas elimination (allocates only the output and one working copy).
function _fs_tridiag_solve(a::Vector{Float64}, b::Vector{Float64},
                           c::Vector{Float64}, d::Vector{Float64})
    n = length(b)
    x = Vector{Float64}(undef, n)
    if n == 1
        x[1] = d[1] / b[1]
        return x
    end
    cp = Vector{Float64}(undef, n - 1)
    dp = Vector{Float64}(undef, n)
    invb = 1.0 / b[1]
    cp[1] = c[1] * invb
    dp[1] = d[1] * invb
    @inbounds for i in 2:(n - 1)
        denom = b[i] - a[i - 1] * cp[i - 1]
        invd = 1.0 / denom
        cp[i] = c[i] * invd
        dp[i] = (d[i] - a[i - 1] * dp[i - 1]) * invd
    end
    @inbounds begin
        denom = b[n] - a[n - 1] * cp[n - 1]
        x[n] = (d[n] - a[n - 1] * dp[n - 1]) / denom
        for i in (n - 1):-1:1
            x[i] = dp[i] - cp[i] * x[i + 1]
        end
    end
    return x
end

# Compute cubic-spline nodal second derivatives `m[i] = s''(xs[i])`.
function _fs_spline_build(xs::Vector{Float64}, ys::Vector{Float64};
                          bc::Symbol=:clamped)
    n = length(xs)
    n >= 2 || throw(ArgumentError("FreeSurfaceBox spline needs at least 2 knots (got $n)"))
    bc in (:clamped, :natural) ||
        throw(ArgumentError("FreeSurfaceBox spline_bc must be :clamped or :natural (got :$bc)"))
    if n == 2 && bc === :natural
        return [0.0, 0.0]
    end
    a = zeros(Float64, n - 1)
    b = zeros(Float64, n)
    c = zeros(Float64, n - 1)
    d = zeros(Float64, n)
    @inbounds for i in 2:(n - 1)
        hm = xs[i] - xs[i - 1]
        hp = xs[i + 1] - xs[i]
        a[i - 1] = hm / 6.0
        b[i] = (hm + hp) / 3.0
        c[i] = hp / 6.0
        d[i] = (ys[i + 1] - ys[i]) / hp - (ys[i] - ys[i - 1]) / hm
    end
    @inbounds if bc === :natural
        b[1] = 1.0
        c[1] = 0.0
        d[1] = 0.0
        a[n - 1] = 0.0
        b[n] = 1.0
        d[n] = 0.0
    else
        # Clamped zero slope: s'(xs[1]) = 0, s'(xs[n]) = 0.
        h1 = xs[2] - xs[1]
        b[1] = h1 / 3.0
        c[1] = h1 / 6.0
        d[1] = (ys[2] - ys[1]) / h1
        hn = xs[n] - xs[n - 1]
        a[n - 1] = hn / 6.0
        b[n] = hn / 3.0
        d[n] = -(ys[n] - ys[n - 1]) / hn
    end
    return _fs_tridiag_solve(a, b, c, d)
end

# Locate interval index `i in 1:(n-1)` such that `xs[i] <= x <= xs[i+1]`.
@inline function _fs_interval(xs::Vector{Float64}, uniform::Bool,
                              inv_dx::Float64, x::Float64)
    n = length(xs)
    nm1 = n - 1
    if x <= xs[1]
        return 1
    elseif x >= xs[n]
        return nm1
    end
    if uniform
        idx = floor(Int, (x - xs[1]) * inv_dx) + 1
        return clamp(idx, 1, nm1)
    end
    lo = 1
    hi = n
    @inbounds while hi - lo > 1
        mid = (lo + hi) >>> 1
        if xs[mid] <= x
            lo = mid
        else
            hi = mid
        end
    end
    return lo
end

# Evaluate cubic spline value and derivatives `(s(x), s'(x), s''(x))`.
@inline function _fs_spline_eval(xs::Vector{Float64}, ys::Vector{Float64},
                                 ms::Vector{Float64}, uniform::Bool,
                                 inv_dx::Float64, x_in::Float64)
    x = clamp(x_in, @inbounds(xs[1]), @inbounds(xs[end]))
    i = _fs_interval(xs, uniform, inv_dx, x)
    @inbounds begin
        x0 = xs[i]
        x1 = xs[i + 1]
        h = x1 - x0
        invh = 1.0 / h
        t = x - x0
        u = x1 - x
        y0 = ys[i]
        y1 = ys[i + 1]
        m0 = ms[i]
        m1 = ms[i + 1]
        h6 = h / 6.0
        val = (m0 * u * u * u + m1 * t * t * t) * (invh / 6.0) +
              (y0 * invh - m0 * h6) * u +
              (y1 * invh - m1 * h6) * t
        d1 = (-m0 * u * u + m1 * t * t) * (0.5 * invh) +
             (y1 - y0) * invh - (m1 - m0) * h6
        d2 = (m0 * u + m1 * t) * invh
        return (val, d1, d2)
    end
end

# Exact analytic integral `int_{xs[1]}^{xs[end]} s(x) dx` of the cubic spline.
function _fs_spline_integral(xs::Vector{Float64}, ys::Vector{Float64},
                             ms::Vector{Float64})
    tot = 0.0
    @inbounds for i in 1:(length(xs) - 1)
        h = xs[i + 1] - xs[i]
        tot += 0.5 * h * (ys[i] + ys[i + 1]) -
               (h * h * h / 24.0) * (ms[i] + ms[i + 1])
    end
    return tot
end

# Deterministic 64-bit stamp hashing raw IEEE bit patterns of every shape parameter.
function _fs_compute_stamp(Lx::Float64, xs::Vector{Float64},
                           top_h::Vector{Float64}, bot_h::Vector{Float64},
                           spline_bc::Symbol)::UInt64
    h = hash((UInt8(5), reinterpret(UInt64, Lx),
              spline_bc === :clamped ? UInt8(1) : UInt8(2),
              UInt64(length(xs))))
    @inbounds for i in eachindex(xs)
        h = hash(reinterpret(UInt64, xs[i]), h)
        h = hash(reinterpret(UInt64, top_h[i]), h)
        h = hash(reinterpret(UInt64, bot_h[i]), h)
    end
    return UInt64(h)
end

# ---------------------------------------------------------------------------
# 2. FreeSurfaceBox type & constructors
# ---------------------------------------------------------------------------

"""
    FreeSurfaceBox(Lx, xs, top_h; bot_h=zeros(length(xs)), spline_bc=:clamped)
    FreeSurfaceBox(Lx, top_h; bot_h=zeros(length(top_h)), spline_bc=:clamped)
    FreeSurfaceBox(; Lx=1.0, nx=33, top_fun=nothing, bot_fun=nothing, spline_bc=:clamped)
    FreeSurfaceBox(qt::Quadtree; nx=..., top_fun=nothing, bot_fun=nothing, spline_bc=:clamped)

Production ALE free-surface geometry: a smoothly deformed box mapping the
logical rectangle `[0, 1]^2` onto

    x(S, T) = Lx * S,
    y(S, T) = b(x) + T * (1 + h(x) - b(x)),

where `h(x)` (top elevation perturbation from `y = 1`) and `b(x)` (bottom
elevation perturbation from `y = 0`) are `C^2` cubic splines on `xs in [0, Lx]`.
The layer thickness `H(x) = 1 + h(x) - b(x)` must stay strictly positive
everywhere (`det J > 0`).

`spline_bc = :clamped` (default) enforces zero slope `h'(0) = h'(Lx) = 0` at the
vertical side walls (exact for reflecting free-slip side walls); `:natural`
enforces zero endpoint curvature `h''(0) = h''(Lx) = 0`.

Physical gravity is strictly vertical `(0, -1)` regardless of surface slope, so
buoyancy forces remain purely vertical on deformed topography.  The geometry is
immutable and carries a precomputed 64-bit `stamp` so cache lookups are `O(1)`
and allocation-free.
"""
struct FreeSurfaceBox <: AbstractGeometry
    Lx::Float64
    xs::Vector{Float64}
    top_h::Vector{Float64}
    top_m::Vector{Float64}
    bot_h::Vector{Float64}
    bot_m::Vector{Float64}
    spline_bc::Symbol
    uniform::Bool
    inv_dx::Float64
    harmonic::Union{Nothing,_HarmonicALEField}
    stamp::UInt64

    function FreeSurfaceBox(Lx::Float64, xs_in::Vector{Float64},
                            top_in::Vector{Float64}, bot_in::Vector{Float64},
                            spline_bc::Symbol;
                            ale_smoothing::Symbol=:linear,
                            ale_stiff_wall::Float64=0.0,
                            ny_h::Int=17)
        isfinite(Lx) && Lx > 0.0 ||
            throw(ArgumentError("FreeSurfaceBox: Lx must be positive and finite (got $Lx)"))
        n = length(xs_in)
        n >= 2 ||
            throw(ArgumentError("FreeSurfaceBox: at least 2 surface knots are required (got $n)"))
        length(top_in) == n ||
            throw(ArgumentError("FreeSurfaceBox: top_h length ($(length(top_in))) != xs length ($n)"))
        length(bot_in) == n ||
            throw(ArgumentError("FreeSurfaceBox: bot_h length ($(length(bot_in))) != xs length ($n)"))
        spline_bc in (:clamped, :natural) ||
            throw(ArgumentError("FreeSurfaceBox: spline_bc must be :clamped or :natural (got :$spline_bc)"))
        ale_smoothing in (:linear, :laplace, :weighted_laplace) ||
            throw(ArgumentError("FreeSurfaceBox: ale_smoothing must be :linear, :laplace, or :weighted_laplace (got :$ale_smoothing)"))
        isfinite(ale_stiff_wall) && ale_stiff_wall >= 0.0 ||
            throw(ArgumentError("FreeSurfaceBox: ale_stiff_wall must be finite and >= 0 (got $ale_stiff_wall)"))
        xs = copy(xs_in)
        top_h = copy(top_in)
        bot_h = copy(bot_in)
        all(isfinite, xs) && all(isfinite, top_h) && all(isfinite, bot_h) ||
            throw(ArgumentError("FreeSurfaceBox: xs, top_h, and bot_h must be finite"))
        abs(xs[1]) <= 1.0e-14 * max(Lx, 1.0) ||
            throw(ArgumentError("FreeSurfaceBox: xs[1] must be 0.0 (got $(xs[1]))"))
        abs(xs[n] - Lx) <= 1.0e-12 * max(Lx, 1.0) ||
            throw(ArgumentError("FreeSurfaceBox: xs[end] must equal Lx=$Lx (got $(xs[n]))"))
        xs[1] = 0.0
        xs[n] = Lx
        @inbounds for i in 1:(n - 1)
            xs[i + 1] > xs[i] ||
                throw(ArgumentError("FreeSurfaceBox: xs must be strictly increasing at index $i"))
        end
        top_m = _fs_spline_build(xs, top_h; bc=spline_bc)
        bot_m = _fs_spline_build(xs, bot_h; bc=spline_bc)
        dx0 = xs[2] - xs[1]
        unif = true
        tol_u = 1.0e-12 * max(dx0, Lx / (n - 1))
        @inbounds for i in 2:(n - 1)
            if abs((xs[i + 1] - xs[i]) - dx0) > tol_u
                unif = false
                break
            end
        end
        inv_dx = unif ? 1.0 / dx0 : 0.0
        # Verify strictly positive thickness at every knot and interval midpoint.
        @inbounds for i in 1:n
            Hi = 1.0 + top_h[i] - bot_h[i]
            Hi > 1.0e-6 ||
                throw(ArgumentError("FreeSurfaceBox: non-positive thickness H=$Hi at knot $i (x=$(xs[i]))"))
        end
        @inbounds for i in 1:(n - 1)
            xm = 0.5 * (xs[i] + xs[i + 1])
            hm = _fs_spline_eval(xs, top_h, top_m, unif, inv_dx, xm)[1]
            bm = _fs_spline_eval(xs, bot_h, bot_m, unif, inv_dx, xm)[1]
            Hm = 1.0 + hm - bm
            Hm > 1.0e-6 ||
                throw(ArgumentError("FreeSurfaceBox: spline overshoot produced non-positive thickness H=$Hm at x=$xm"))
        end
        hf = if ale_smoothing === :linear
            nothing
        else
            hfield = _solve_harmonic_box_field(Lx, xs, top_h, bot_h, spline_bc;
                                               ny_h=ny_h, mode=ale_smoothing,
                                               stiff_wall=ale_stiff_wall)
            # Verify strictly positive dy/dT = 1 + D_T > 1e-6 everywhere on grid
            for T_c in range(0.0, 1.0; length=max(2 * ny_h - 1, 9)),
                S_c in range(0.0, 1.0; length=max(2 * n - 1, 9))
                _, _, dT, _, _, _ = _harmonic_eval(hfield, S_c, T_c)
                1.0 + dT > 1.0e-6 ||
                    throw(ArgumentError("FreeSurfaceBox: harmonic ALE smoothing folded mesh " *
                                        "(1 + dD/dT = $(1.0 + dT) <= 1e-6 at S=$S_c, T=$T_c); " *
                                        "use ale_smoothing=:weighted_laplace with larger ale_stiff_wall"))
            end
            hfield
        end
        st = _fs_compute_stamp(Lx, xs, top_h, bot_h, spline_bc)
        if hf !== nothing
            st = UInt64(hash(hf.stamp, st))
        end
        return new(Lx, xs, top_h, top_m, bot_h, bot_m, spline_bc, unif, inv_dx, hf, st)
    end
end

function FreeSurfaceBox(Lx::Real, xs::AbstractVector{<:Real},
                        top_h::AbstractVector{<:Real};
                        bot_h::AbstractVector{<:Real}=zeros(Float64, length(xs)),
                        spline_bc::Symbol=:clamped,
                        ale_smoothing::Symbol=:linear,
                        ale_stiff_wall::Real=0.0,
                        ny_h::Integer=17)
    return FreeSurfaceBox(Float64(Lx), Float64.(collect(xs)),
                          Float64.(collect(top_h)), Float64.(collect(bot_h)),
                          spline_bc;
                          ale_smoothing=ale_smoothing,
                          ale_stiff_wall=Float64(ale_stiff_wall),
                          ny_h=Int(ny_h))
end

function FreeSurfaceBox(Lx::Real, top_h::AbstractVector{<:Real};
                        bot_h::AbstractVector{<:Real}=zeros(Float64, length(top_h)),
                        spline_bc::Symbol=:clamped,
                        ale_smoothing::Symbol=:linear,
                        ale_stiff_wall::Real=0.0,
                        ny_h::Integer=17)
    n = length(top_h)
    n >= 2 || throw(ArgumentError("FreeSurfaceBox: top_h needs at least 2 entries (got $n)"))
    Lxf = Float64(Lx)
    xs = collect(range(0.0, Lxf; length=n))
    return FreeSurfaceBox(Lxf, xs, Float64.(collect(top_h)),
                          Float64.(collect(bot_h)), spline_bc;
                          ale_smoothing=ale_smoothing,
                          ale_stiff_wall=Float64(ale_stiff_wall),
                          ny_h=Int(ny_h))
end

function FreeSurfaceBox(; Lx::Real=1.0, nx::Integer=33,
                        top_fun::Union{Nothing,Function}=nothing,
                        bot_fun::Union{Nothing,Function}=nothing,
                        spline_bc::Symbol=:clamped,
                        ale_smoothing::Symbol=:linear,
                        ale_stiff_wall::Real=0.0,
                        ny_h::Integer=17)
    nx >= 2 || throw(ArgumentError("FreeSurfaceBox: nx must be >= 2 (got $nx)"))
    Lxf = Float64(Lx)
    xs = collect(range(0.0, Lxf; length=Int(nx)))
    top_h = top_fun === nothing ? zeros(Float64, Int(nx)) :
            Float64[Float64(top_fun(x)) for x in xs]
    bot_h = bot_fun === nothing ? zeros(Float64, Int(nx)) :
            Float64[Float64(bot_fun(x)) for x in xs]
    return FreeSurfaceBox(Lxf, xs, top_h, bot_h, spline_bc;
                          ale_smoothing=ale_smoothing,
                          ale_stiff_wall=Float64(ale_stiff_wall),
                          ny_h=Int(ny_h))
end

function FreeSurfaceBox(qt::Quadtree;
                        nx::Integer=max(33, 4 * qt.nx0 * (1 << qt.maxlevel) + 1),
                        top_fun::Union{Nothing,Function}=nothing,
                        bot_fun::Union{Nothing,Function}=nothing,
                        spline_bc::Symbol=:clamped,
                        ale_smoothing::Symbol=:linear,
                        ale_stiff_wall::Real=0.0,
                        ny_h::Integer=17)
    return FreeSurfaceBox(; Lx=qt.Lx, nx=nx, top_fun=top_fun,
                          bot_fun=bot_fun, spline_bc=spline_bc,
                          ale_smoothing=ale_smoothing,
                          ale_stiff_wall=ale_stiff_wall, ny_h=ny_h)
end

Base.:(==)(a::FreeSurfaceBox, b::FreeSurfaceBox) =
    a.stamp == b.stamp && a.Lx == b.Lx && a.spline_bc === b.spline_bc &&
    a.xs == b.xs && a.top_h == b.top_h && a.bot_h == b.bot_h &&
    ((a.harmonic === nothing && b.harmonic === nothing) ||
     (a.harmonic !== nothing && b.harmonic !== nothing &&
      a.harmonic.stamp == b.harmonic.stamp))

Base.hash(g::FreeSurfaceBox, h::UInt) = hash(g.stamp, h)

# ---------------------------------------------------------------------------
# 3. Free-surface elevation accessors
# ---------------------------------------------------------------------------

"""
    fs_top_elevation(g::FreeSurfaceBox, x::Real) -> Float64

Evaluate the top free-surface elevation perturbation `h(x)` (relative to
`y = 1`) at horizontal coordinate `x in [0, g.Lx]`.
"""
@inline function fs_top_elevation(g::FreeSurfaceBox, x::Float64)
    return _fs_spline_eval(g.xs, g.top_h, g.top_m, g.uniform, g.inv_dx, x)[1]
end
@inline fs_top_elevation(g::FreeSurfaceBox, x::Real) =
    fs_top_elevation(g, Float64(x))

"""
    fs_bot_elevation(g::FreeSurfaceBox, x::Real) -> Float64

Evaluate the bottom free-surface elevation perturbation `b(x)` (relative to
`y = 0`) at horizontal coordinate `x in [0, g.Lx]`.
"""
@inline function fs_bot_elevation(g::FreeSurfaceBox, x::Float64)
    return _fs_spline_eval(g.xs, g.bot_h, g.bot_m, g.uniform, g.inv_dx, x)[1]
end
@inline fs_bot_elevation(g::FreeSurfaceBox, x::Real) =
    fs_bot_elevation(g, Float64(x))

"""
    fs_mean_elevation(g::FreeSurfaceBox; side=:top) -> Float64

Exact mean elevation `(1 / Lx) * int_0^{Lx} h(x) dx` of the top (`side = :top`)
or bottom (`side = :bottom`) free-surface spline.
"""
function fs_mean_elevation(g::FreeSurfaceBox; side::Symbol=:top)
    if side === :top
        return _fs_spline_integral(g.xs, g.top_h, g.top_m) / g.Lx
    elseif side === :bottom
        return _fs_spline_integral(g.xs, g.bot_h, g.bot_m) / g.Lx
    end
    throw(ArgumentError("fs_mean_elevation: side must be :top or :bottom (got :$side)"))
end

# ---------------------------------------------------------------------------
# 4. AbstractGeometry interface for FreeSurfaceBox
# ---------------------------------------------------------------------------

geometry_name(::FreeSurfaceBox) = :FreeSurfaceBox

# Note: `geometry_identity` records the static box topology/discretization
# metadata (used by checkpoint/restart compatibility checks across evolving
# ALE steps), whereas `geometry_stamp` hashes the exact deformed surface profile
# `(xs, top_h, bot_h)` so every metric, KOp, MG, and saddle cache tracks the
# instantaneous free-surface shape with zero staleness.
function geometry_identity(g::FreeSurfaceBox)
    return string("FreeSurfaceBox(Lx=", _geom_number(g.Lx),
                  ",nx=", length(g.xs),
                  ",spline_bc=", String(g.spline_bc), ")")
end

@inline geometry_stamp(g::FreeSurfaceBox) = g.stamp

function logical_map(g::FreeSurfaceBox, S::Float64, T::Float64)
    x = g.Lx * S
    hf = g.harmonic
    if hf !== nothing
        d = _harmonic_eval(hf, S, T)[1]
        return (x, T + d)
    end
    h = _fs_spline_eval(g.xs, g.top_h, g.top_m, g.uniform, g.inv_dx, x)[1]
    b = _fs_spline_eval(g.xs, g.bot_h, g.bot_m, g.uniform, g.inv_dx, x)[1]
    return (x, b + T * (1.0 + h - b))
end

function element_inverse(g::FreeSurfaceBox, lay, x::Float64, y::Float64)
    S = x / g.Lx
    h = _fs_spline_eval(g.xs, g.top_h, g.top_m, g.uniform, g.inv_dx, x)[1]
    b = _fs_spline_eval(g.xs, g.bot_h, g.bot_m, g.uniform, g.inv_dx, x)[1]
    H = 1.0 + h - b
    T0 = (y - b) / H
    hf = g.harmonic
    if hf !== nothing
        return (S, _harmonic_invert_box_T(hf, S, y, T0))
    end
    return (S, T0)
end

function element_jacobian(g::FreeSurfaceBox, lay, lf::NTuple{3,Int},
                                  xi::Float64, eta::Float64)
    S, T = global_logical(lay, lf, xi, eta)
    l = lf[1]
    dS_dxi = 0.5 / leaf_nside_x(lay, l)
    dx_dxi = g.Lx * dS_dxi
    dT_deta = 0.5 / leaf_nside_y(lay, l)
    hf = g.harmonic
    if hf !== nothing
        _, dS, dT, _, _, _ = _harmonic_eval(hf, S, T)
        a = dx_dxi
        c = dS * dS_dxi
        d = (1.0 + dT) * dT_deta
        return ((a, 0.0, c, d), a * d)
    end
    x = g.Lx * S
    h, hp, _ = _fs_spline_eval(g.xs, g.top_h, g.top_m, g.uniform, g.inv_dx, x)
    b, bp, _ = _fs_spline_eval(g.xs, g.bot_h, g.bot_m, g.uniform, g.inv_dx, x)
    H = 1.0 + h - b
    Hp = hp - bp
    a = dx_dxi
    bb = 0.0
    c = (bp + T * Hp) * dx_dxi
    d = H * dT_deta
    return ((a, bb, c, d), a * d)
end

function element_hessian(g::FreeSurfaceBox, lay, lf::NTuple{3,Int},
                                 xi::Float64, eta::Float64)
    S, T = global_logical(lay, lf, xi, eta)
    l = lf[1]
    dS_dxi = 0.5 / leaf_nside_x(lay, l)
    dx_dxi = g.Lx * dS_dxi
    dT_deta = 0.5 / leaf_nside_y(lay, l)
    hf = g.harmonic
    if hf !== nothing
        _, _, _, dSS, dST, dTT = _harmonic_eval(hf, S, T)
        y11 = dSS * dS_dxi * dS_dxi
        y12 = dST * dS_dxi * dT_deta
        y22 = dTT * dT_deta * dT_deta
        return (0.0, 0.0, 0.0, y11, y12, y22)
    end
    x = g.Lx * S
    _, hp, hpp = _fs_spline_eval(g.xs, g.top_h, g.top_m, g.uniform, g.inv_dx, x)
    _, bp, bpp = _fs_spline_eval(g.xs, g.bot_h, g.bot_m, g.uniform, g.inv_dx, x)
    Hp = hp - bp
    Hpp = hpp - bpp
    y11 = (bpp + T * Hpp) * dx_dxi * dx_dxi
    y12 = Hp * dx_dxi * dT_deta
    return (0.0, 0.0, 0.0, y11, y12, 0.0)
end

function height(g::FreeSurfaceBox, x::Float64, y::Float64)
    h = _fs_spline_eval(g.xs, g.top_h, g.top_m, g.uniform, g.inv_dx, x)[1]
    b = _fs_spline_eval(g.xs, g.bot_h, g.bot_m, g.uniform, g.inv_dx, x)[1]
    T0 = (y - b) / (1.0 + h - b)
    hf = g.harmonic
    if hf !== nothing
        return _harmonic_invert_box_T(hf, x / g.Lx, y, T0)
    end
    return T0
end

@inline depth(g::FreeSurfaceBox, x::Float64, y::Float64) =
    1.0 - height(g, x, y)

function grad_height(g::FreeSurfaceBox, x::Float64, y::Float64)
    hf = g.harmonic
    if hf !== nothing
        S = x / g.Lx
        T = height(g, x, y)
        _, dS, dT, _, _, _ = _harmonic_eval(hf, S, T)
        inv_fy = 1.0 / (1.0 + dT)
        return (-dS * inv_fy / g.Lx, inv_fy)
    end
    h, hp, _ = _fs_spline_eval(g.xs, g.top_h, g.top_m, g.uniform, g.inv_dx, x)
    b, bp, _ = _fs_spline_eval(g.xs, g.bot_h, g.bot_m, g.uniform, g.inv_dx, x)
    H = 1.0 + h - b
    Hp = hp - bp
    T = (y - b) / H
    return ((-bp - T * Hp) / H, 1.0 / H)
end

function height_laplacian(g::FreeSurfaceBox, x::Float64, y::Float64)
    hf = g.harmonic
    if hf !== nothing
        S = x / g.Lx
        T = height(g, x, y)
        _, dS, dT, dSS, dST, dTT = _harmonic_eval(hf, S, T)
        inv_Lx = 1.0 / g.Lx
        inv_fy = 1.0 / (1.0 + dT)
        Tx = -dS * inv_Lx * inv_fy
        Ty = inv_fy
        Txx = -(dSS * inv_Lx * inv_Lx + 2.0 * dST * inv_Lx * Tx + dTT * Tx * Tx) * inv_fy
        Tyy = -(dTT * Ty * Ty) * inv_fy
        return Txx + Tyy
    end
    h, hp, hpp = _fs_spline_eval(g.xs, g.top_h, g.top_m, g.uniform, g.inv_dx, x)
    b, bp, bpp = _fs_spline_eval(g.xs, g.bot_h, g.bot_m, g.uniform, g.inv_dx, x)
    H = 1.0 + h - b
    Hp = hp - bp
    Hpp = hpp - bpp
    T = (y - b) / H
    hx = (-bp - T * Hp) / H
    return (-bpp - T * Hpp - 2.0 * hx * Hp) / H
end

# True physical downward vertical gravity (zero spurious horizontal component).
@inline gravity(::FreeSurfaceBox, x::Float64, y::Float64) = (0.0, -1.0)
@inline gravity_magnitude(::FreeSurfaceBox, x::Float64, y::Float64) = 1.0

function boundaries(::FreeSurfaceBox)
    return (LogicalBoundary(:xminus, :wall, :left),
            LogicalBoundary(:xplus, :wall, :right),
            LogicalBoundary(:yminus, :wall, :bottom),
            LogicalBoundary(:yplus, :wall, :top))
end

@inline nu_wall_sides(::FreeSurfaceBox) = (:yminus, :yplus)
