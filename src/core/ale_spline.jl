# 1-D C^2 cubic spline solvers (clamped/natural & periodic cyclic tridiagonal)
# shared by `FreeSurfaceBox`, `FreeSurfaceAnnulus`, and `_HarmonicALEField`.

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

# ---------------------------------------------------------------------------
# 1. Cyclic tridiagonal solver (Sherman-Morrison) & periodic C^2 cubic spline
# ---------------------------------------------------------------------------

# Solve cyclic tridiagonal system of size `m >= 3`:
#   b[1]*x[1] + c[1]*x[2] + a_wrap*x[m] = d[1]
#   a[i-1]*x[i-1] + b[i]*x[i] + c[i]*x[i+1] = d[i]   (2 <= i <= m-1)
#   c_wrap*x[1] + a[m-1]*x[m-1] + b[m]*x[m] = d[m]
# using Sherman-Morrison rank-1 update over `_fs_tridiag_solve` (`O(m)`).
function _fs_cyclic_tridiag_solve(a::Vector{Float64}, b::Vector{Float64},
                                  c::Vector{Float64}, d::Vector{Float64},
                                  a_wrap::Float64, c_wrap::Float64)
    m = length(b)
    m >= 3 || throw(ArgumentError("cyclic tridiagonal solve requires m >= 3 (got $m)"))
    gamma = -b[1]
    abs(gamma) < 1.0e-30 && (gamma = 1.0)
    bp = copy(b)
    bp[1] -= gamma
    bp[m] -= (c_wrap * a_wrap) / gamma
    y = _fs_tridiag_solve(a, bp, c, d)
    u = zeros(Float64, m)
    u[1] = gamma
    u[m] = c_wrap
    z = _fs_tridiag_solve(a, bp, c, u)
    v_dot_y = y[1] + (a_wrap / gamma) * y[m]
    v_dot_z = z[1] + (a_wrap / gamma) * z[m]
    fac = v_dot_y / (1.0 + v_dot_z)
    @inbounds for i in 1:m
        y[i] -= fac * z[i]
    end
    return y
end

# Build periodic C^2 cubic spline nodal second derivatives `m[1:n]` on
# `xs[1:n]` with `ys[n] == ys[1]` and `m[n] == m[1]` (`n >= 4`, i.e. >= 3 intervals).
function _fs_spline_build_periodic(xs::Vector{Float64}, ys::Vector{Float64})
    n = length(xs)
    n >= 4 || throw(ArgumentError("periodic cubic spline requires at least 4 knots (3 intervals), got $n"))
    m = n - 1
    a = zeros(Float64, m - 1)
    b = zeros(Float64, m)
    c = zeros(Float64, m - 1)
    d = zeros(Float64, m)
    # Knot 1 (wraps to interval m = [xs[m], xs[n]])
    hm1 = xs[n] - xs[m]
    hp1 = xs[2] - xs[1]
    b[1] = (hm1 + hp1) / 3.0
    c[1] = hp1 / 6.0
    a_wrap = hm1 / 6.0
    d[1] = (ys[2] - ys[1]) / hp1 - (ys[n] - ys[m]) / hm1
    @inbounds for i in 2:(m - 1)
        hm = xs[i] - xs[i - 1]
        hp = xs[i + 1] - xs[i]
        a[i - 1] = hm / 6.0
        b[i] = (hm + hp) / 3.0
        c[i] = hp / 6.0
        d[i] = (ys[i + 1] - ys[i]) / hp - (ys[i] - ys[i - 1]) / hm
    end
    hmm = xs[m] - xs[m - 1]
    hpm = xs[n] - xs[m]
    a[m - 1] = hmm / 6.0
    b[m] = (hmm + hpm) / 3.0
    c_wrap = hpm / 6.0
    d[m] = (ys[n] - ys[m]) / hpm - (ys[m] - ys[m - 1]) / hmm
    ms_core = _fs_cyclic_tridiag_solve(a, b, c, d, a_wrap, c_wrap)
    ms = Vector{Float64}(undef, n)
    @inbounds for i in 1:m
        ms[i] = ms_core[i]
    end
    ms[n] = ms_core[1]
    return ms
end

# Unified 1-D C^2 cubic spline builder supporting `:clamped`, `:natural`, and `:periodic`.
function _fs_spline_build_any(xs::Vector{Float64}, ys::Vector{Float64};
                              bc::Symbol=:clamped)
    bc === :periodic && return _fs_spline_build_periodic(xs, ys)
    return _fs_spline_build(xs, ys; bc=bc)
end

# Exact nodal first derivatives `s'(xs[i])` of a 1-D C^2 cubic spline `(xs, ys, ms)`.
function _fs_spline_nodal_slopes(xs::Vector{Float64}, ys::Vector{Float64},
                                 ms::Vector{Float64})
    n = length(xs)
    sl = Vector{Float64}(undef, n)
    @inbounds for i in 1:(n - 1)
        h = xs[i + 1] - xs[i]
        sl[i] = (ys[i + 1] - ys[i]) / h - (h / 6.0) * (2.0 * ms[i] + ms[i + 1])
    end
    @inbounds begin
        hn = xs[n] - xs[n - 1]
        sl[n] = (ys[n] - ys[n - 1]) / hn + (hn / 6.0) * (ms[n - 1] + 2.0 * ms[n])
    end
    return sl
end
