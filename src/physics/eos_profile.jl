# Reference-state EOS profile: the grid-integrated Adams-Williamson / Murnaghan
# state (`SemRefProfile`) and its Hermite/ODE accessors.  Included before
# refstate.jl, whose `SemRefState.prof` field refers to this type.
# Reference state for this solver (P3.2 foundation).
#
# the earlier structured-grid layer carries a grid-based `RefState` (refstate.jl) with separate rho, alpha,
# cp and beta profiles.  this solver evaluates everything at quadrature points, so a
# closed-form state is cheaper and exactly differentiable; this module provides
# the constant-property adiabat and the interface the energy assembly uses.
#
#   dTad/dz = - alpha * g * Tad / cp        (z = height, gravity downward)
#
# which integrates to Tad(z) = Tsurf * exp(alpha g (1 - z) / cp).
#
# Section 11 adds `eos = :adams_williamson` and
# `eos = :murnaghan`: the same interface, but with the reference state obtained
# by *integrating an equation of state in depth* instead of the closed form, so
# that rho(y), alpha(y), cp(y), Tad(y), dTad/dz(y), lap(Tad)(y) and drho/dz(y)
# all come from one EOS.

# --- EOS-integrated reference state -----------
#
# State variables on a uniform grid in height y (0 bottom, 1 top), integrated
# from the surface down:
#
#   dT/dy   = -Lambda(y) T,            Lambda = alpha(y) g / cp(y)
#   drho/dy = -rho g / phi(y),         phi = K_S/rho  ("seismic parameter")
#   dp/dy   = -rho g                   (hydrostatic)
#
# `eos = :adams_williamson` uses the thermodynamic closure K_S = rho cp/alpha
# (phi = cp/alpha, so dln rho/dy = -Lambda: the density and the adiabat are
# proportional).  `eos = :murnaghan` uses the Murnaghan/BM3 fit
# K_S = K0 + K0'(p - p_surf), which makes the density ODE nonlinear and couples
# it to the hydrostatic pressure.  Both are written in the code's
# nondimensionalisation: rho in units of rho0, y in units of d, p and K_S in
# units of rho0 g d, alpha in units of alpha0, T in units of dT.  The Boussinesq
# buoyancy is Ra rho(y) alpha(y) theta, so rho and alpha are the only state
# variables the momentum equation sees.
#
# The table is interpolated with cubic Hermite whose node derivatives are the
# ODE right-hand sides; the *derivatives* the physics needs (dTad/dz,
# lap(Tad), drho/dz) are evaluated from the same ODEs at the query point, so
# they are exactly the EOS expressions and not finite differences of the table.
"""
    SemRefProfile

Integrated 1-D self-consistent adiabatic equation-of-state (EOS) reference
profile on `z in [0, 1]` (`eos = :adams_williamson` or `:murnaghan`), storing
cubic-Hermite nodal tables for temperature `T`, density `rho`, hydrostatic
pressure `p`, and their ODE right-hand-side derivatives (`dT`, `drho`, `dp`)
together with `alpha_fun`, `cp_fun`, `g`, `K0`, and `K0prime`.  Attached to
[`SemRefState`](@ref) when depth-varying EOS reference profiles are active.
"""
struct SemRefProfile
    n::Int
    z::Vector{Float64}       # ascending grid, 0 ... 1
    T::Vector{Float64}
    dT::Vector{Float64}      # node derivatives (ODE right-hand sides)
    rho::Vector{Float64}
    drho::Vector{Float64}
    p::Vector{Float64}
    dp::Vector{Float64}
    alpha_fun::Function
    cp_fun::Function
    eos::Symbol
    g::Float64
    K0::Float64
    K0prime::Float64
    table_meta::Union{Nothing,NamedTuple}
end

SemRefProfile(n::Int, z::Vector{Float64}, T::Vector{Float64}, dT::Vector{Float64},
              rho::Vector{Float64}, drho::Vector{Float64},
              p::Vector{Float64}, dp::Vector{Float64},
              alpha_fun::Function, cp_fun::Function, eos::Symbol,
              g::Float64, K0::Float64, K0prime::Float64) =
    SemRefProfile(n, z, T, dT, rho, drho, p, dp, alpha_fun, cp_fun, eos, g,
                  K0, K0prime, nothing)

"Adiabatic lapse-rate coefficient `Lambda(y) = alpha(y) g / cp(y)`."
# The `::Float64` on the field calls is load-bearing:
# `alpha_fun`/`cp_fun` are `Function` *fields* of `SemRefProfile`, which are not
# specialised, so the call inferred as `Any`.  That made `_prof_dT` -> `dTad_dz`
# -> `semquad_base_gradient` -> the energy kernel's `src` all `Any`, and
# `F[ids[k]] += ws * phi[k]` boxed inside the quadrature loop even on the
# default path (`refstate === nothing`), where the branch is never taken:
# measured 0.743 -> 0.396 ms and 1.86 -> 1.14 MB per energy assembly, i.e. a
# 1.88x on the 20 energy assemblies of one per-step Newton.  The values are
# unchanged (a typeassert on a Float64).  `_prof_phi`
# below keeps its unasserted `cp_fun`/`alpha_fun` calls: it is only on the
# anelastic-mass path, which this audit did not measure, and it is recorded as
# a cold `Any` rather than changed blind.
@inline _prof_lambda(pf::SemRefProfile, y::Float64) =
    (pf.alpha_fun(y)::Float64) * pf.g / (pf.cp_fun(y)::Float64)

"Seismic parameter `phi = K_S/rho` at height `y`, for a density `rho_y` and pressure `p_y`."
@inline function _prof_phi(pf::SemRefProfile, y::Float64, rho_y::Float64,
                           p_y::Float64)
    if pf.eos === :murnaghan
        K = pf.K0 + pf.K0prime * p_y
        K > 0.0 || throw(ArgumentError("Murnaghan K_S = K0 + K0'*(p - p_surf) " *
                                       "is not positive at y=$y (K_S=$K)"))
        return K / rho_y
    end
    return pf.cp_fun(y) / pf.alpha_fun(y)
end

# Cubic Hermite interpolation of a tabulated value with exact node derivatives.
@inline function _prof_val(v::Vector{Float64}, d::Vector{Float64},
                           n::Int, y::Float64)
    last = n - 1
    t = clamp(y, 0.0, 1.0) * last
    i = min(Int(floor(t)) + 1, last)
    i < 1 && (i = 1)
    tt = t - (i - 1)
    h = 1.0 / last
    tt2 = tt * tt
    tt3 = tt2 * tt
    h00 = 2tt3 - 3tt2 + 1.0
    h10 = tt3 - 2tt2 + tt
    h01 = -2tt3 + 3tt2
    h11 = tt3 - tt2
    h00 * v[i] + h10 * h * d[i] + h01 * v[i + 1] + h11 * h * d[i + 1]
end

# Exact first derivative of the cubic Hermite interpolant `_prof_val`.
@inline function _prof_dval(v::Vector{Float64}, d::Vector{Float64},
                            n::Int, y::Float64)
    last = n - 1
    t = clamp(y, 0.0, 1.0) * last
    i = min(Int(floor(t)) + 1, last)
    i < 1 && (i = 1)
    tt = t - (i - 1)
    h = 1.0 / last
    tt2 = tt * tt
    dh00 = (6.0 * tt2 - 6.0 * tt) / h
    dh10 = 3.0 * tt2 - 4.0 * tt + 1.0
    dh01 = (-6.0 * tt2 + 6.0 * tt) / h
    dh11 = 3.0 * tt2 - 2.0 * tt
    return dh00 * v[i] + dh10 * d[i] + dh01 * v[i + 1] + dh11 * d[i + 1]
end

# Piecewise linear lookup on uniform grid `z in [0, 1]` for tabulated alpha/cp.
@inline function _prof_lin(v::Vector{Float64}, n::Int, y::Float64)::Float64
    last = n - 1
    t = clamp(y, 0.0, 1.0) * last
    i = min(Int(floor(t)) + 1, last)
    i < 1 && (i = 1)
    tt = t - (i - 1)
    @inbounds return (1.0 - tt) * v[i] + tt * v[i + 1]
end

"""
    _eos_profile_table(tbl::ThermoTable, scale; Tsurf_K, Psurf_Pa=0.0,
                       nz=129, interp=:bilinear) -> SemRefProfile

Integrate a self-consistent 1-D hydrostatic + adiabatic reference state from a
SI [`ThermoTable`](@ref) and [`MantleScales`](@ref) (or compatible scale object
with `D, rho0, g, alpha, cp, dT`) downward from `y = 1` (`T = Tsurf_K`,
`P = Psurf_Pa`) to `y = 0` via RK4 (8 substeps per interval).  Returns a
nondimensional [`SemRefProfile`](@ref) (`eos = :table`) whose `rho`, `alpha`,
`cp`, `T`, `p`, and thermodynamic `drho/dy` feed directly into `SemRefState`.
"""
function _eos_profile_table(tbl::ThermoTable, scale;
                            Tsurf_K::Float64,
                            Psurf_Pa::Float64=0.0,
                            nz::Int=129,
                            interp::Symbol=:bilinear)
    nz >= 5 || throw(ArgumentError("nz must be >= 5 (got $nz)"))
    isfinite(Tsurf_K) && Tsurf_K > 0.0 ||
        throw(ArgumentError("Tsurf_K must be finite and > 0 (got $Tsurf_K)"))
    isfinite(Psurf_Pa) && Psurf_Pa >= 0.0 ||
        throw(ArgumentError("Psurf_Pa must be finite and >= 0 (got $Psurf_Pa)"))
    D = Float64(scale.D)
    rho0 = Float64(scale.rho0)
    g_si = Float64(scale.g)
    alpha0 = Float64(scale.alpha)
    cp0 = Float64(scale.cp)
    dT = Float64(scale.dT)
    Di = alpha0 * g_si * D / cp0
    P_scale = rho0 * g_si * D

    n = nz
    h = 1.0 / (n - 1)
    z = [(i - 1) * h for i in 1:n]
    T = zeros(Float64, n)
    rho = zeros(Float64, n)
    p = zeros(Float64, n)
    alpha_tab = zeros(Float64, n)
    cp_tab = zeros(Float64, n)
    dT_vec = zeros(Float64, n)
    drho_vec = zeros(Float64, n)
    dp_vec = zeros(Float64, n)

    T[n] = Tsurf_K / dT
    p[n] = 0.0

    function ode_rhs(Tn::Float64, Pn::Float64)
        ev = thermo_eval(tbl, Tn * dT, Psurf_Pa + Pn * P_scale; interp=interp)
        rnd = ev.rho / rho0
        and = ev.alpha / alpha0
        cnd = ev.cp / cp0
        dTn = -(and * Di / cnd) * Tn
        dPn = -rnd
        return dTn, dPn
    end

    substeps = 8
    dz = -h / substeps
    for i in (n - 1):-1:1
        sT, sP = T[i + 1], p[i + 1]
        for _ in 1:substeps
            k1T, k1P = ode_rhs(sT, sP)
            k2T, k2P = ode_rhs(sT + 0.5 * dz * k1T, sP + 0.5 * dz * k1P)
            k3T, k3P = ode_rhs(sT + 0.5 * dz * k2T, sP + 0.5 * dz * k2P)
            k4T, k4P = ode_rhs(sT + dz * k3T, sP + dz * k3P)
            sT += (dz / 6.0) * (k1T + 2.0 * k2T + 2.0 * k3T + k4T)
            sP += (dz / 6.0) * (k1P + 2.0 * k2P + 2.0 * k3P + k4P)
        end
        T[i] = sT
        p[i] = sP
    end

    for i in 1:n
        ev = thermo_eval(tbl, T[i] * dT, Psurf_Pa + p[i] * P_scale; interp=interp)
        rnd = ev.rho / rho0
        and = ev.alpha / alpha0
        cnd = ev.cp / cp0
        rho[i] = rnd
        alpha_tab[i] = and
        cp_tab[i] = cnd
        dT_vec[i] = -(and * Di / cnd) * T[i]
        dp_vec[i] = -rnd
        # Exact thermodynamic chain rule along the adiabat:
        #   drho_nd/dy = (1/rho0) * (drho/dT * dT_SI/dy + drho/dP * dP_SI/dy)
        drho_vec[i] = (ev.drho_dT * (dT * dT_vec[i]) +
                       ev.drho_dP * (P_scale * dp_vec[i])) / rho0
    end

    af = y -> _prof_lin(alpha_tab, n, Float64(y))
    cf = y -> _prof_lin(cp_tab, n, Float64(y))
    tmeta = (table_path = tbl.source_path,
             table_format = tbl.format,
             Tsurf_K = Tsurf_K,
             Psurf_Pa = Psurf_Pa,
             table_interp = interp,
             scale = scale)
    return SemRefProfile(n, z, T, dT_vec, rho, drho_vec, p, dp_vec,
                         af, cf, :table, Di, 0.0, 0.0, tmeta)
end

"""
    _eos_profile(; eos, Tsurf, rho_surf, g, alpha_fun, cp_fun, nz, K0, K0prime)

Integrate the EOS in depth from the surface (`y = 1`, `T = Tsurf`, `rho =
rho_surf`, `p = 0`) down to `y = 0` with RK4 (8 substeps per grid interval) and
return a [`SemRefProfile`](@ref).  `nz >= 5` grid points.
"""
function _eos_profile(; eos::Symbol, Tsurf::Float64, rho_surf::Float64,
                      g::Float64, alpha_fun::Function, cp_fun::Function,
                      nz::Int, K0::Float64, K0prime::Float64)
    n = nz
    h = 1.0 / (n - 1)
    z = [(i - 1) * h for i in 1:n]
    T = zeros(Float64, n)
    rho = zeros(Float64, n)
    p = zeros(Float64, n)
    T[n] = Tsurf; rho[n] = rho_surf; p[n] = 0.0
    function rhs(y::Float64, s::NTuple{3,Float64})
        Ts, rs, ps = s
        Lam = alpha_fun(y) * g / cp_fun(y)
        dr = if eos === :murnaghan
            K = K0 + K0prime * ps
            K > 0.0 || throw(ArgumentError("Murnaghan K_S = K0 + K0'*(p - " *
                                           "p_surf) is not positive at y=$y " *
                                           "(K_S=$K); raise K0 or K0prime"))
            -rs * rs * g / K
        else
            -Lam * rs
        end
        (-Lam * Ts, dr, -rs * g)
    end
    substeps = 8
    dz = -h / substeps
    for i in (n - 1):-1:1
        s1, s2, s3 = T[i + 1], rho[i + 1], p[i + 1]
        y = z[i + 1]
        for _ in 1:substeps
            k1 = rhs(y, (s1, s2, s3))
            k2 = rhs(y + dz / 2, (s1 + dz / 2 * k1[1], s2 + dz / 2 * k1[2],
                                  s3 + dz / 2 * k1[3]))
            k3 = rhs(y + dz / 2, (s1 + dz / 2 * k2[1], s2 + dz / 2 * k2[2],
                                  s3 + dz / 2 * k2[3]))
            k4 = rhs(y + dz, (s1 + dz * k3[1], s2 + dz * k3[2], s3 + dz * k3[3]))
            s1 += dz / 6 * (k1[1] + 2k2[1] + 2k3[1] + k4[1])
            s2 += dz / 6 * (k1[2] + 2k2[2] + 2k3[2] + k4[2])
            s3 += dz / 6 * (k1[3] + 2k2[3] + 2k3[3] + k4[3])
            y += dz
        end
        T[i], rho[i], p[i] = s1, s2, s3
    end
    dT = zeros(Float64, n); drho = zeros(Float64, n); dp = zeros(Float64, n)
    for i in 1:n
        Lam = alpha_fun(z[i]) * g / cp_fun(z[i])
        dT[i] = -Lam * T[i]
        if eos === :murnaghan
            K = K0 + K0prime * p[i]
            K > 0.0 || throw(ArgumentError("Murnaghan K_S = K0 + K0'*(p - " *
                                           "p_surf) is not positive at y=" *
                                           "$(z[i]) (K_S=$K); raise K0 or " *
                                           "K0prime"))
            drho[i] = -rho[i] * rho[i] * g / K
        else
            drho[i] = -Lam * rho[i]
        end
        dp[i] = -rho[i] * g
    end
    SemRefProfile(n, z, T, dT, rho, drho, p, dp, alpha_fun, cp_fun, eos, g,
                  K0, K0prime)
end

# --- EOS accessors -----------------------------------------------------------
# `::Float64` on the four accessors that go through `_prof_lambda` keeps the
# base-profile chain type stable (see the note at `_prof_lambda`).
@inline _prof_T(pf::SemRefProfile, y::Float64) = _prof_val(pf.T, pf.dT, pf.n, y)
@inline _prof_dT(pf::SemRefProfile, y::Float64) =
    (-_prof_lambda(pf, y) * _prof_T(pf, y))::Float64
# d2T/dy2 = d/dy(-Lambda T) = Lambda^2 T - Lambda' T
function _prof_d2T(pf::SemRefProfile, y::Float64)
    yc = clamp(y, 0.0, 1.0)
    Lam = _prof_lambda(pf, yc)
    eps = 1.0e-6
    yp = min(yc + eps, 1.0); ym = max(yc - eps, 0.0)
    dLam = (_prof_lambda(pf, yp) - _prof_lambda(pf, ym)) / (yp - ym)
    return ((Lam * Lam - dLam) * _prof_T(pf, yc))::Float64
end
@inline _prof_rho(pf::SemRefProfile, y::Float64) =
    _prof_val(pf.rho, pf.drho, pf.n, y)
@inline _prof_p(pf::SemRefProfile, y::Float64) = _prof_val(pf.p, pf.dp, pf.n, y)
@inline _prof_drho(pf::SemRefProfile, y::Float64) =
    pf.eos === :table ? _prof_dval(pf.rho, pf.drho, pf.n, y) :
    -_prof_rho(pf, y) * pf.g /
    _prof_phi(pf, y, _prof_rho(pf, y), _prof_p(pf, y))

