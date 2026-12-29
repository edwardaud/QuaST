# Stage V5: Zero-dependency thermodynamic lookup tables (`ThermoTable`) for
# Perple_X `werami` 13-line ASCII `.tab` files and HeFESTo / BurnMan CSV &
# whitespace-delimited `(T, P)` tables.
#
# All internal grids and tabulated properties are stored in SI units:
#   T     : K
#   P     : Pa
#   rho   : kg / m^3
#   alpha : 1 / K
#   cp    : J / (kg * K)
#   vp    : m / s  (NaN when absent from source table)
#   vs    : m / s  (NaN when absent from source table)
#
# Supports O(1) uniform-grid (or O(log n) non-uniform) lookup with exact
# bilinear or C^1 Catmull-Rom bicubic interpolation and thermodynamic partial
# derivatives `(drho_dT, drho_dP)`, and integrates directly into
# `SemRefState(; eos=:table, table=tbl, scale=sc, ...)` via RK4 hydrostatic +
# adiabatic ODE integration.

"""
    ThermoTable

Immutable 2-D `(T, P)` thermodynamic property lookup table in SI units
(`T` in K, `P` in Pa, `rho` in kg/m^3, `alpha` in 1/K, `cp` in J/(kg K),
`vp`/`vs` in m/s), loaded from Perple_X `.tab` ([`load_perplex_table`](@ref)),
HeFESTo / BurnMan CSV/ASCII ([`load_thermo_table`](@ref)), or constructed from
analytical EOS closures ([`thermo_table_from_functions`](@ref)).

Query properties and density derivatives with [`thermo_eval`](@ref) or build a
self-consistent compressible reference state with
`SemRefState(; eos=:table, table=tbl, scale=sc)`.
"""
struct ThermoTable
    name::String
    format::Symbol
    T::Vector{Float64}        # ascending K, length nT >= 2
    P::Vector{Float64}        # ascending Pa, length nP >= 2
    rho::Matrix{Float64}      # (nT, nP) kg/m^3
    alpha::Matrix{Float64}    # (nT, nP) 1/K
    cp::Matrix{Float64}       # (nT, nP) J/(kg K)
    vp::Matrix{Float64}       # (nT, nP) m/s (or NaN)
    vs::Matrix{Float64}       # (nT, nP) m/s (or NaN)
    unif_T::Bool
    inv_dT::Float64
    unif_P::Bool
    inv_dP::Float64
    source_path::String

    function ThermoTable(name::AbstractString, format::Symbol,
                         T_in::AbstractVector{<:Real},
                         P_in::AbstractVector{<:Real},
                         rho_in::AbstractMatrix{<:Real},
                         alpha_in::AbstractMatrix{<:Real},
                         cp_in::AbstractMatrix{<:Real},
                         vp_in::AbstractMatrix{<:Real},
                         vs_in::AbstractMatrix{<:Real},
                         source_path::AbstractString="")
        Tv = Float64.(collect(T_in))
        Pv = Float64.(collect(P_in))
        nT = length(Tv)
        nP = length(Pv)
        nT >= 2 || throw(ArgumentError("ThermoTable: T grid needs >= 2 points (got $nT)"))
        nP >= 2 || throw(ArgumentError("ThermoTable: P grid needs >= 2 points (got $nP)"))
        all(isfinite, Tv) && all(isfinite, Pv) ||
            throw(ArgumentError("ThermoTable: T and P grids must be finite"))
        @inbounds for i in 1:(nT - 1)
            Tv[i + 1] > Tv[i] ||
                throw(ArgumentError("ThermoTable: T grid must be strictly increasing at index $i"))
        end
        @inbounds for j in 1:(nP - 1)
            Pv[j + 1] > Pv[j] ||
                throw(ArgumentError("ThermoTable: P grid must be strictly increasing at index $j"))
        end
        rho = Matrix{Float64}(rho_in)
        alpha = Matrix{Float64}(alpha_in)
        cp = Matrix{Float64}(cp_in)
        vp = Matrix{Float64}(vp_in)
        vs = Matrix{Float64}(vs_in)
        for (nm, M) in (("rho", rho), ("alpha", alpha), ("cp", cp), ("vp", vp), ("vs", vs))
            size(M) == (nT, nP) ||
                throw(ArgumentError("ThermoTable: $nm has size $(size(M)), expected ($nT, $nP)"))
        end
        all(x -> isfinite(x) && x > 0.0, rho) ||
            throw(ArgumentError("ThermoTable: rho must be finite and positive everywhere"))
        all(isfinite, alpha) ||
            throw(ArgumentError("ThermoTable: alpha must be finite everywhere"))
        all(x -> isfinite(x) && x > 0.0, cp) ||
            throw(ArgumentError("ThermoTable: cp must be finite and positive everywhere"))

        unif_T, inv_dT = _tt_check_uniform(Tv)
        unif_P, inv_dP = _tt_check_uniform(Pv)
        return new(String(name), format, Tv, Pv, rho, alpha, cp, vp, vs,
                   unif_T, inv_dT, unif_P, inv_dP, String(source_path))
    end
end

function _tt_check_uniform(v::Vector{Float64})
    n = length(v)
    d0 = v[2] - v[1]
    tol = 1.0e-9 * max(abs(d0), abs(v[end] - v[1]) / (n - 1), 1.0)
    @inbounds for i in 2:(n - 1)
        if abs((v[i + 1] - v[i]) - d0) > tol
            return false, 0.0
        end
    end
    return true, 1.0 / d0
end

"""
    thermo_table_from_functions(T_grid, P_grid; rho_fun, alpha_fun, cp_fun,
                                vp_fun=nothing, vs_fun=nothing,
                                name="analytic") -> ThermoTable

Construct a [`ThermoTable`](@ref) by sampling analytical SI closures
`f(T_K, P_Pa)` on grids `T_grid` (K) and `P_grid` (Pa).  When `vp_fun` or
`vs_fun` is `nothing`, the corresponding velocity matrix is filled with `NaN`.
"""
function thermo_table_from_functions(T_grid::AbstractVector{<:Real},
                                     P_grid::AbstractVector{<:Real};
                                     rho_fun::Function,
                                     alpha_fun::Function,
                                     cp_fun::Function,
                                     vp_fun::Union{Nothing,Function}=nothing,
                                     vs_fun::Union{Nothing,Function}=nothing,
                                     name::AbstractString="analytic")
    Tv = Float64.(collect(T_grid))
    Pv = Float64.(collect(P_grid))
    nT = length(Tv); nP = length(Pv)
    rho = Matrix{Float64}(undef, nT, nP)
    alpha = Matrix{Float64}(undef, nT, nP)
    cp = Matrix{Float64}(undef, nT, nP)
    vp = fill(NaN, nT, nP)
    vs = fill(NaN, nT, nP)
    @inbounds for j in 1:nP
        Pj = Pv[j]
        for i in 1:nT
            Ti = Tv[i]
            rho[i, j] = Float64(rho_fun(Ti, Pj))
            alpha[i, j] = Float64(alpha_fun(Ti, Pj))
            cp[i, j] = Float64(cp_fun(Ti, Pj))
            vp_fun === nothing || (vp[i, j] = Float64(vp_fun(Ti, Pj)))
            vs_fun === nothing || (vs[i, j] = Float64(vs_fun(Ti, Pj)))
        end
    end
    return ThermoTable(name, :analytic, Tv, Pv, rho, alpha, cp, vp, vs)
end

# ---------------------------------------------------------------------------
# 1. Fast (T, P) lookup & bilinear / C^1 Catmull-Rom bicubic interpolation
# ---------------------------------------------------------------------------

@inline function _tt_locate(v::Vector{Float64}, unif::Bool, inv_dv::Float64,
                            x::Float64)
    isfinite(x) || throw(ArgumentError("thermo_eval: lookup coordinate must be finite (got $x)"))
    n = length(v)
    nm1 = n - 1
    if x <= @inbounds v[1]
        return 1, 0.0, @inbounds(v[2] - v[1])
    elseif x >= @inbounds v[n]
        return nm1, 1.0, @inbounds(v[n] - v[nm1])
    end
    i = if unif
        clamp(floor(Int, (x - @inbounds(v[1])) * inv_dv) + 1, 1, nm1)
    else
        lo = 1; hi = n
        @inbounds while hi - lo > 1
            mid = (lo + hi) >>> 1
            if v[mid] <= x
                lo = mid
            else
                hi = mid
            end
        end
        lo
    end
    @inbounds begin
        dv = v[i + 1] - v[i]
        t = (x - v[i]) / dv
        return i, t, dv
    end
end

# 1-D Catmull-Rom / finite-difference cubic Hermite basis weights and
# derivatives on a 4-point stencil `(i0, i1, i2, i3)` around cell `[i1, i2]`.
@inline function _tt_hermite_basis(t::Float64)
    t2 = t * t
    t3 = t2 * t
    h00 = 2.0 * t3 - 3.0 * t2 + 1.0
    h10 = t3 - 2.0 * t2 + t
    h01 = -2.0 * t3 + 3.0 * t2
    h11 = t3 - t2
    dh00 = 6.0 * t2 - 6.0 * t
    dh10 = 3.0 * t2 - 4.0 * t + 1.0
    dh01 = -6.0 * t2 + 6.0 * t
    dh11 = 3.0 * t2 - 2.0 * t
    return (h00, h10, h01, h11), (dh00, dh10, dh01, dh11)
end

# 1-D slope wrt index at grid node `k` on possibly non-uniform grid `g`:
# central difference on interior, 2nd-order 3-point Lagrange one-sided on
# boundaries (falling back to 1st-order only when n == 2).
@inline function _tt_slope_x(M::Matrix{Float64}, g::Vector{Float64},
                             i::Int, j::Int)
    n = size(M, 1)
    @inbounds if i == 1
        if n >= 3
            h1 = g[2] - g[1]
            h2 = g[3] - g[2]
            return ((M[2, j] - M[1, j]) / h1) * ((2.0 * h1 + h2) / (h1 + h2)) -
                   ((M[3, j] - M[2, j]) / h2) * (h1 / (h1 + h2))
        end
        return (M[2, j] - M[1, j]) / (g[2] - g[1])
    elseif i == n
        if n >= 3
            h1 = g[n] - g[n - 1]
            h2 = g[n - 1] - g[n - 2]
            return ((M[n, j] - M[n - 1, j]) / h1) * ((2.0 * h1 + h2) / (h1 + h2)) -
                   ((M[n - 1, j] - M[n - 2, j]) / h2) * (h1 / (h1 + h2))
        end
        return (M[n, j] - M[n - 1, j]) / (g[n] - g[n - 1])
    else
        h1 = g[i] - g[i - 1]
        h2 = g[i + 1] - g[i]
        return ((M[i + 1, j] - M[i, j]) / h2) * (h1 / (h1 + h2)) +
               ((M[i, j] - M[i - 1, j]) / h1) * (h2 / (h1 + h2))
    end
end

@inline function _tt_slope_y(M::Matrix{Float64}, g::Vector{Float64},
                             i::Int, j::Int)
    m = size(M, 2)
    @inbounds if j == 1
        if m >= 3
            h1 = g[2] - g[1]
            h2 = g[3] - g[2]
            return ((M[i, 2] - M[i, 1]) / h1) * ((2.0 * h1 + h2) / (h1 + h2)) -
                   ((M[i, 3] - M[i, 2]) / h2) * (h1 / (h1 + h2))
        end
        return (M[i, 2] - M[i, 1]) / (g[2] - g[1])
    elseif j == m
        if m >= 3
            h1 = g[m] - g[m - 1]
            h2 = g[m - 1] - g[m - 2]
            return ((M[i, m] - M[i, m - 1]) / h1) * ((2.0 * h1 + h2) / (h1 + h2)) -
                   ((M[i, m - 1] - M[i, m - 2]) / h2) * (h1 / (h1 + h2))
        end
        return (M[i, m] - M[i, m - 1]) / (g[m] - g[m - 1])
    else
        h1 = g[j] - g[j - 1]
        h2 = g[j + 1] - g[j]
        return ((M[i, j + 1] - M[i, j]) / h2) * (h1 / (h1 + h2)) +
               ((M[i, j] - M[i, j - 1]) / h1) * (h2 / (h1 + h2))
    end
end

# 1-D Hermite eval along row/col returning `(val, dval_dcoord)` for bicubic.
@inline function _tt_bicubic_eval(M::Matrix{Float64}, T::Vector{Float64},
                                  P::Vector{Float64}, i::Int, t::Float64,
                                  dT::Float64, j::Int, s::Float64, dP::Float64)
    # Four P-indices around cell [j, j+1] -> interpolate along T at each P-slice,
    # then interpolate along P using Hermite weights.
    nP = length(P)
    j0 = max(1, j - 1)
    j3 = min(nP, j + 2)
    hT, dhT = _tt_hermite_basis(t)
    hP, dhP = _tt_hermite_basis(s)

    # Helper: cubic Hermite in T at column col -> (f, df/dT)
    @inline function col_eval(col::Int)
        @inbounds begin
            f0 = M[i, col]
            f1 = M[i + 1, col]
            m0 = _tt_slope_x(M, T, i, col) * dT
            m1 = _tt_slope_x(M, T, i + 1, col) * dT
            v = hT[1] * f0 + hT[2] * m0 + hT[3] * f1 + hT[4] * m1
            dv = (dhT[1] * f0 + dhT[2] * m0 + dhT[3] * f1 + dhT[4] * m1) / dT
            return v, dv
        end
    end

    v1, dv1 = col_eval(j)
    v2, dv2 = col_eval(j + 1)
    # Slopes in P at j and j+1 (2nd-order 3-point Lagrange at boundaries,
    # non-uniform 2nd-order weighted central on interior):
    @inbounds begin
        v3 = 0.0; dv3 = 0.0; has_v3 = false
        if j + 1 < nP
            v3, dv3 = col_eval(j3)
            has_v3 = true
        end
        v0 = 0.0; dv0 = 0.0; has_v0 = false
        if j > 1
            v0, dv0 = col_eval(j0)
            has_v0 = true
        end
        if j == 1
            if has_v3
                h1 = dP
                h2 = P[3] - P[2]
                w1 = (2.0 * h1 + h2) / (h1 + h2)
                w2 = h1 / (h1 + h2)
                my1 = ((v2 - v1) / h1) * w1 - ((v3 - v2) / h2) * w2
                dmy1 = ((dv2 - dv1) / h1) * w1 - ((dv3 - dv2) / h2) * w2
            else
                my1 = (v2 - v1) / dP
                dmy1 = (dv2 - dv1) / dP
            end
        else
            h1 = P[j] - P[j0]
            h2 = dP
            w1 = h2 / (h1 + h2)
            w2 = h1 / (h1 + h2)
            my1 = ((v1 - v0) / h1) * w1 + ((v2 - v1) / h2) * w2
            dmy1 = ((dv1 - dv0) / h1) * w1 + ((dv2 - dv1) / h2) * w2
        end
        if j + 1 == nP
            if has_v0
                h1 = dP
                h2 = P[j] - P[j0]
                w1 = (2.0 * h1 + h2) / (h1 + h2)
                w2 = h1 / (h1 + h2)
                my2 = ((v2 - v1) / h1) * w1 - ((v1 - v0) / h2) * w2
                dmy2 = ((dv2 - dv1) / h1) * w1 - ((dv1 - dv0) / h2) * w2
            else
                my2 = (v2 - v1) / dP
                dmy2 = (dv2 - dv1) / dP
            end
        else
            h1 = dP
            h2 = P[j3] - P[j + 1]
            w1 = h2 / (h1 + h2)
            w2 = h1 / (h1 + h2)
            my2 = ((v2 - v1) / h1) * w1 + ((v3 - v2) / h2) * w2
            dmy2 = ((dv2 - dv1) / h1) * w1 + ((dv3 - dv2) / h2) * w2
        end
        val = hP[1] * v1 + hP[2] * (my1 * dP) + hP[3] * v2 + hP[4] * (my2 * dP)
        dval_dT = hP[1] * dv1 + hP[2] * (dmy1 * dP) + hP[3] * dv2 + hP[4] * (dmy2 * dP)
        dval_dP = (dhP[1] * v1 + dhP[2] * (my1 * dP) + dhP[3] * v2 + dhP[4] * (my2 * dP)) / dP
        return val, dval_dT, dval_dP
    end
end

@inline function _tt_bilinear_val(M::Matrix{Float64}, i::Int, j::Int,
                                  w00::Float64, w10::Float64,
                                  w01::Float64, w11::Float64)
    @inbounds return w00 * M[i, j] + w10 * M[i + 1, j] +
                     w01 * M[i, j + 1] + w11 * M[i + 1, j + 1]
end

"""
    thermo_eval(tbl::ThermoTable, T::Real, P::Real; interp=:bilinear)
        -> (rho, alpha, cp, vp, vs, drho_dT, drho_dP)

Evaluate thermodynamic properties and density partial derivatives at SI
temperature `T` (K) and pressure `P` (Pa) from `tbl`.  Out-of-range `(T, P)`
points are clamped to the table domain.

`interp = :bilinear` (default) performs fast allocation-free bilinear
interpolation; `interp = :bicubic` performs `C^1` cubic-Hermite bicubic
interpolation with continuous `(drho_dT, drho_dP)`.
"""
@inline function thermo_eval(tbl::ThermoTable, T::Real, P::Real;
                             interp::Symbol=:bilinear)
    Tf = Float64(T)
    Pf = Float64(P)
    i, t, dT = _tt_locate(tbl.T, tbl.unif_T, tbl.inv_dT, Tf)
    j, s, dP = _tt_locate(tbl.P, tbl.unif_P, tbl.inv_dP, Pf)
    if interp === :bilinear
        om_t = 1.0 - t
        om_s = 1.0 - s
        w00 = om_t * om_s
        w10 = t * om_s
        w01 = om_t * s
        w11 = t * s
        @inbounds begin
            r00 = tbl.rho[i, j];     r10 = tbl.rho[i + 1, j]
            r01 = tbl.rho[i, j + 1]; r11 = tbl.rho[i + 1, j + 1]
            rho = w00 * r00 + w10 * r10 + w01 * r01 + w11 * r11
            drho_dT = ((r10 - r00) * om_s + (r11 - r01) * s) / dT
            drho_dP = ((r01 - r00) * om_t + (r11 - r10) * t) / dP
        end
        alpha = _tt_bilinear_val(tbl.alpha, i, j, w00, w10, w01, w11)
        cp = _tt_bilinear_val(tbl.cp, i, j, w00, w10, w01, w11)
        vp = _tt_bilinear_val(tbl.vp, i, j, w00, w10, w01, w11)
        vs = _tt_bilinear_val(tbl.vs, i, j, w00, w10, w01, w11)
        return (rho=rho, alpha=alpha, cp=cp, vp=vp, vs=vs,
                drho_dT=drho_dT, drho_dP=drho_dP)
    elseif interp === :bicubic
        rho, drho_dT, drho_dP = _tt_bicubic_eval(tbl.rho, tbl.T, tbl.P,
                                                 i, t, dT, j, s, dP)
        alpha = _tt_bicubic_eval(tbl.alpha, tbl.T, tbl.P, i, t, dT, j, s, dP)[1]
        cp = _tt_bicubic_eval(tbl.cp, tbl.T, tbl.P, i, t, dT, j, s, dP)[1]
        vp = isnan(@inbounds tbl.vp[i, j]) ? NaN :
             _tt_bicubic_eval(tbl.vp, tbl.T, tbl.P, i, t, dT, j, s, dP)[1]
        vs = isnan(@inbounds tbl.vs[i, j]) ? NaN :
             _tt_bicubic_eval(tbl.vs, tbl.T, tbl.P, i, t, dT, j, s, dP)[1]
        return (rho=rho, alpha=alpha, cp=cp, vp=vp, vs=vs,
                drho_dT=drho_dT, drho_dP=drho_dP)
    end
    throw(ArgumentError("thermo_eval: interp must be :bilinear or :bicubic (got :$interp)"))
end
