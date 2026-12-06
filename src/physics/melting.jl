# Stage W5.1a: Peridotite partial melting parameterization (Katz, Spiegelman &
# Langmuir 2003, G3 4(9):1073, Table 2) and nondimensional mantle-convection
# bridges (melt-weakened viscosity, depletion/porosity update, latent cooling).
#
# References:
#   - Katz, R. F., Spiegelman, M., & Langmuir, C. H. (2003). A new
#     parameterization of hydrous mantle melting. Geochemistry, Geophysics,
#     Geosystems, 4(9), 1073.
#   - Hirth, G., & Kohlstedt, D. (2003). Rheology of the upper mantle and the
#     mantle wedge: A view from the experimentalists. AGU Geophys. Monogr. 138.

"""
    KatzMeltingModel(; A1=1085.7, A2=132.9, A3=-5.1,
                       B1=1475.0, B2=80.0, B3=-3.2,
                       C1=1780.0, C2=45.0, C3=-2.0,
                       r1=0.5, r2=0.08, M_cpx=0.15,
                       beta1=1.5, beta2=1.5,
                       K_H2O=43.0, gamma_H2O=0.75, D_H2O=0.01,
                       chi1=12.0, chi2=1.0, lam_H2O=0.6,
                       L_melt=6.0e5, alpha_melt=26.0, phi_cap=0.1,
                       drho_melt=500.0, drho_dep=60.0,
                       phi_max=Inf, smooth_eps=0.0)

Hydrous/anhydrous mantle peridotite partial melting parameterization following
Katz, Spiegelman & Langmuir (2003, Table 2).

Temperatures are in `°C` and pressures in `GPa`; bulk water content `X_H2O` is
in weight percent (`wt%`, e.g. `0.1` for 0.1 wt% H2O).  Additional geodynamic
coupling parameters:
- `L_melt`: latent heat of fusion `[J/kg]` (default `6.0e5` J/kg, ~`T * Delta S`
  for peridotite).
- `alpha_melt`: exponential melt-weakening exponent in
  `eta_melt_factor(phi) = exp(-alpha_melt * clamp(phi, 0, phi_cap))`
  (Hirth & Kohlstedt 2003; default `26.0`).
- `phi_cap`: upper porosity cap for viscosity weakening (default `0.1`).
- `drho_melt`: solid–melt density contrast `rho_s - rho_f` `[kg/m^3]` (default
  `500.0`; positive means buoyant melt).
- `drho_dep`: fertile–depleted solid density contrast `rho_fertile - rho_dep`
  `[kg/m^3]` (default `60.0`; positive means buoyant depleted residue).
- `phi_max`: optional extraction porosity threshold (`Inf` = pure batch melting;
  finite value caps retained porosity at `phi_max` and extracts excess melt).
- `smooth_eps`: optional `C^1` smoothing half-width `[°C]` near the solidus
  (`0.0` = exact piecewise Katz 2003 curve).
"""
struct KatzMeltingModel
    A1::Float64; A2::Float64; A3::Float64
    B1::Float64; B2::Float64; B3::Float64
    C1::Float64; C2::Float64; C3::Float64
    r1::Float64; r2::Float64; M_cpx::Float64
    beta1::Float64; beta2::Float64
    K_H2O::Float64; gamma_H2O::Float64; D_H2O::Float64
    chi1::Float64; chi2::Float64; lam_H2O::Float64
    L_melt::Float64
    alpha_melt::Float64
    phi_cap::Float64
    drho_melt::Float64
    drho_dep::Float64
    phi_max::Float64
    smooth_eps::Float64
    function KatzMeltingModel(; A1::Real=1085.7, A2::Real=132.9, A3::Real=-5.1,
                              B1::Real=1475.0, B2::Real=80.0, B3::Real=-3.2,
                              C1::Real=1780.0, C2::Real=45.0, C3::Real=-2.0,
                              r1::Real=0.5, r2::Real=0.08, M_cpx::Real=0.15,
                              beta1::Real=1.5, beta2::Real=1.5,
                              K_H2O::Real=43.0, gamma_H2O::Real=0.75,
                              D_H2O::Real=0.01,
                              chi1::Real=12.0, chi2::Real=1.0, lam_H2O::Real=0.6,
                              L_melt::Real=6.0e5, alpha_melt::Real=26.0,
                              phi_cap::Real=0.1,
                              drho_melt::Real=500.0, drho_dep::Real=60.0,
                              phi_max::Real=Inf, smooth_eps::Real=0.0)
        mcpx = Float64(M_cpx)
        (0.0 <= mcpx <= 1.0) ||
            throw(ArgumentError("KatzMeltingModel: M_cpx must be in [0, 1], got $mcpx"))
        b1 = Float64(beta1); b2 = Float64(beta2)
        (b1 > 0.0 && b2 > 0.0) ||
            throw(ArgumentError("KatzMeltingModel: beta1 and beta2 must be > 0"))
        dh = Float64(D_H2O)
        (0.0 < dh <= 1.0) ||
            throw(ArgumentError("KatzMeltingModel: D_H2O must be in (0, 1], got $dh"))
        Lm = Float64(L_melt); am = Float64(alpha_melt); pc = Float64(phi_cap)
        pm = Float64(phi_max); se = Float64(smooth_eps)
        (isfinite(Lm) && Lm >= 0.0) ||
            throw(ArgumentError("KatzMeltingModel: L_melt must be finite and >= 0"))
        (isfinite(am) && am >= 0.0) ||
            throw(ArgumentError("KatzMeltingModel: alpha_melt must be finite and >= 0"))
        (isfinite(pc) && pc >= 0.0) ||
            throw(ArgumentError("KatzMeltingModel: phi_cap must be finite and >= 0"))
        (pm >= 0.0 && !isnan(pm)) ||
            throw(ArgumentError("KatzMeltingModel: phi_max must be >= 0 or Inf"))
        (isfinite(se) && se >= 0.0) ||
            throw(ArgumentError("KatzMeltingModel: smooth_eps must be finite and >= 0"))
        return new(Float64(A1), Float64(A2), Float64(A3),
                   Float64(B1), Float64(B2), Float64(B3),
                   Float64(C1), Float64(C2), Float64(C3),
                   Float64(r1), Float64(r2), mcpx, b1, b2,
                   Float64(K_H2O), Float64(gamma_H2O), dh,
                   Float64(chi1), Float64(chi2), Float64(lam_H2O),
                   Lm, am, pc, Float64(drho_melt), Float64(drho_dep), pm, se)
    end
end

@inline function _katz_water_sat(m::KatzMeltingModel, P_GPa::Float64)
    P = max(P_GPa, 0.0)
    return m.chi1 * (P > 0.0 ? P^m.lam_H2O : 0.0) + m.chi2 * P
end

@inline function _katz_water_melt(m::KatzMeltingModel, F::Float64,
                                  P_GPa::Float64, X_H2O::Float64)
    X_H2O <= 0.0 && return 0.0
    xsat = _katz_water_sat(m, P_GPa)
    denom = m.D_H2O + F * (1.0 - m.D_H2O)
    return min(X_H2O / max(denom, 1.0e-30), xsat)
end

@inline function _katz_dT_H2O(m::KatzMeltingModel, X_melt::Float64)
    X_melt <= 0.0 && return 0.0
    return m.K_H2O * (X_melt^m.gamma_H2O)
end

@inline function _katz_Fcpx(m::KatzMeltingModel, P_GPa::Float64)
    P = max(P_GPa, 0.0)
    rcpx = max(m.r1 + m.r2 * P, 1.0e-12)
    return clamp(m.M_cpx / rcpx, 0.0, 1.0)
end

"""
    katz_solidus(m::KatzMeltingModel, P_GPa; X_H2O=0.0) -> Float64

Peridotite solidus temperature `[°C]` at pressure `P_GPa` `[GPa]` and bulk
water content `X_H2O` `[wt%]` (Katz et al. 2003, Eqs. 4 & 16–18).
"""
@inline function katz_solidus(m::KatzMeltingModel, P_GPa::Real; X_H2O::Real=0.0)
    P = max(Float64(P_GPa), 0.0)
    Ts = m.A1 + m.A2 * P + m.A3 * P * P
    xh = Float64(X_H2O)
    if xh > 0.0
        xm0 = _katz_water_melt(m, 0.0, P, xh)
        Ts -= _katz_dT_H2O(m, xm0)
    end
    return Ts
end

"""
    katz_liquidus_lherz(m::KatzMeltingModel, P_GPa; X_H2O=0.0) -> Float64

Lherzolite liquidus temperature `[°C]` at pressure `P_GPa` `[GPa]` (Katz et al.
2003, Eq. 5; optional `X_H2O` `[wt%]` applies hydrous depression at `F = 0`).
"""
@inline function katz_liquidus_lherz(m::KatzMeltingModel, P_GPa::Real; X_H2O::Real=0.0)
    P = max(Float64(P_GPa), 0.0)
    Tl = m.B1 + m.B2 * P + m.B3 * P * P
    xh = Float64(X_H2O)
    if xh > 0.0
        xm0 = _katz_water_melt(m, 0.0, P, xh)
        Tl -= _katz_dT_H2O(m, xm0)
    end
    return Tl
end

"""
    katz_liquidus(m::KatzMeltingModel, P_GPa; X_H2O=0.0) -> Float64

Peridotite full liquidus temperature `[°C]` at pressure `P_GPa` `[GPa]` (Katz
et al. 2003, Eq. 10; optional `X_H2O` `[wt%]` evaluates hydrous depression at
`F = 1`).
"""
@inline function katz_liquidus(m::KatzMeltingModel, P_GPa::Real; X_H2O::Real=0.0)
    P = max(Float64(P_GPa), 0.0)
    Tliq = m.C1 + m.C2 * P + m.C3 * P * P
    xh = Float64(X_H2O)
    if xh > 0.0
        xm1 = _katz_water_melt(m, 1.0, P, xh)
        Tliq -= _katz_dT_H2O(m, xm1)
    end
    return Tliq
end

@inline function _katz_F_given_dT(m::KatzMeltingModel, T_C::Float64,
                                  Tsol0::Float64, Tlherz0::Float64,
                                  Tliq0::Float64, Fcpx::Float64,
                                  dT_w::Float64)
    Tsol = Tsol0 - dT_w
    Tlherz = Tlherz0 - dT_w
    Tliq = Tliq0 - dT_w
    d_cpx = max(Tlherz - Tsol, 1.0e-12)
    T_eff = T_C - Tsol
    if m.smooth_eps > 0.0
        # Exact C^1 convex ramp for max(T - Tsol, 0) on [-eps, +eps]:
        #   r(x) = (x + eps)^2 / (4 eps) = eps * u^2, u = (x + eps)/(2 eps)
        # Matches r(-eps)=0, r'(-eps)=0, r(+eps)=eps, r'(+eps)=1 with no slope jump!
        eps = m.smooth_eps
        if T_eff <= -eps
            return 0.0
        elseif T_eff < eps
            u = (T_eff + eps) / (2.0 * eps)
            T_eff = eps * u * u
        end
    else
        T_eff <= 0.0 && return 0.0
    end
    T_p = T_eff / d_cpx
    F_cpx_branch = T_p >= 1.0 ? 1.0 : (T_p^m.beta1)
    if F_cpx_branch <= Fcpx || Fcpx >= 1.0
        return clamp(F_cpx_branch, 0.0, 1.0)
    end
    # Cpx-exhausted (opx melting) branch: Katz 2003 Eqs. 8-9
    Tcpx = Tsol + (Fcpx^(1.0 / m.beta1)) * d_cpx
    T_C >= Tliq && return 1.0
    d_opx = max(Tliq - Tcpx, 1.0e-12)
    T_above_cpx = T_eff - (Tcpx - Tsol)
    u_opx = clamp(T_above_cpx / d_opx, 0.0, 1.0)
    return clamp(Fcpx + (1.0 - Fcpx) * (u_opx^m.beta2), 0.0, 1.0)
end

"""
    katz_melt_fraction(m::KatzMeltingModel, T_C, P_GPa; X_H2O=0.0) -> Float64

Equilibrium peridotite melt fraction `F in [0, 1]` at temperature `T_C` `[°C]`,
pressure `P_GPa` `[GPa]`, and bulk water content `X_H2O` `[wt%]` (Katz et al.
2003).  Closed-form for anhydrous melting (`X_H2O == 0`); safeguarded monotone
bisection/secant solve to `< 1e-13` for hydrous melting (`X_H2O > 0`).
"""
function katz_melt_fraction(m::KatzMeltingModel, T_C::Real, P_GPa::Real;
                            X_H2O::Real=0.0)
    T = Float64(T_C)
    P = max(Float64(P_GPa), 0.0)
    xh = Float64(X_H2O)
    Tsol0 = m.A1 + m.A2 * P + m.A3 * P * P
    Tlherz0 = m.B1 + m.B2 * P + m.B3 * P * P
    Tliq0 = m.C1 + m.C2 * P + m.C3 * P * P
    Fcpx = _katz_Fcpx(m, P)
    if xh <= 0.0
        return _katz_F_given_dT(m, T, Tsol0, Tlherz0, Tliq0, Fcpx, 0.0)
    end
    # Hydrous fixed point g(F) = F - F_rhs(F) = 0 is strictly increasing on [0, 1]
    dT0 = _katz_dT_H2O(m, _katz_water_melt(m, 0.0, P, xh))
    f0 = _katz_F_given_dT(m, T, Tsol0, Tlherz0, Tliq0, Fcpx, dT0)
    f0 <= 0.0 && return 0.0
    dT1 = _katz_dT_H2O(m, _katz_water_melt(m, 1.0, P, xh))
    f1 = _katz_F_given_dT(m, T, Tsol0, Tlherz0, Tliq0, Fcpx, dT1)
    f1 >= 1.0 && return 1.0
    lo = 0.0
    hi = 1.0
    glo = -f0          # < 0
    ghi = 1.0 - f1     # > 0
    F = clamp(f0 / (1.0 + f0 - f1), 0.0, 1.0)
    for _ in 1:64
        dTw = _katz_dT_H2O(m, _katz_water_melt(m, F, P, xh))
        g = F - _katz_F_given_dT(m, T, Tsol0, Tlherz0, Tliq0, Fcpx, dTw)
        abs(g) <= 1.0e-13 && return F
        if g < 0.0
            lo = F; glo = g
        else
            hi = F; ghi = g
        end
        (hi - lo) <= 1.0e-13 && return 0.5 * (lo + hi)
        # Safeguarded Illinois/secant step inside (lo, hi)
        denom = ghi - glo
        F_sec = denom > 0.0 ? (lo * ghi - hi * glo) / denom : 0.5 * (lo + hi)
        if F_sec <= lo + 0.05 * (hi - lo) || F_sec >= hi - 0.05 * (hi - lo)
            F = 0.5 * (lo + hi)
        else
            F = F_sec
        end
    end
    return 0.5 * (lo + hi)
end

"""
    katz_melt_derivatives(m::KatzMeltingModel, T_C, P_GPa; X_H2O=0.0)
        -> (F::Float64, dF_dT::Float64, dF_dP::Float64)

Return equilibrium melt fraction `F` and its partial derivatives `dF/dT`
`[1/°C]` and `dF/dP` `[1/GPa]` at `(T_C, P_GPa, X_H2O)`.
"""
function katz_melt_derivatives(m::KatzMeltingModel, T_C::Real, P_GPa::Real;
                               X_H2O::Real=0.0)
    T = Float64(T_C)
    P = max(Float64(P_GPa), 0.0)
    xh = Float64(X_H2O)
    F = katz_melt_fraction(m, T, P; X_H2O=xh)
    if F <= 0.0 || F >= 1.0
        return (F, 0.0, 0.0)
    end
    dT = 1.0e-4
    dP = 1.0e-5
    FpT = katz_melt_fraction(m, T + dT, P; X_H2O=xh)
    FmT = katz_melt_fraction(m, T - dT, P; X_H2O=xh)
    dF_dT = (FpT - FmT) / (2.0 * dT)
    if P >= dP
        FpP = katz_melt_fraction(m, T, P + dP; X_H2O=xh)
        FmP = katz_melt_fraction(m, T, P - dP; X_H2O=xh)
        dF_dP = (FpP - FmP) / (2.0 * dP)
    else
        FpP = katz_melt_fraction(m, T, P + dP; X_H2O=xh)
        dF_dP = (FpP - F) / dP
    end
    return (F, dF_dT, dF_dP)
end

"""
    nondim_melt_state(m::KatzMeltingModel, sc::MantleScales, pr::Params,
                      T_nd, h; P_GPa=nothing, X_H2O=0.0)
        -> NamedTuple{(:F, :T_C, :P_GPa, :T_solidus_C, :dF_dT_nd, :latent_cp_nd)}

Map nondimensional QuaST temperature `T_nd` and height `h in [0, 1]` to SI
`(T_C, P_GPa)` via `sc` (and `pr.refstate` hydrostatic pressure when present)
and evaluate the Katz (2003) melting state, including the nondimensional
apparent heat-capacity factor `latent_cp_nd = (L_melt / (cp * dT)) * dF/dT_nd`.
"""
function nondim_melt_state(m::KatzMeltingModel, sc::MantleScales, pr::Params,
                           T_nd::Real, h::Real;
                           P_GPa::Union{Nothing,Real}=nothing,
                           X_H2O::Real=0.0)
    T_K = (pr.refstate !== nothing && pr.refstate.Tsurf > 0.0) ?
          (sc.dT * Float64(T_nd)) : (sc.T_surf + sc.dT * Float64(T_nd))
    T_C = T_K - 273.15
    hf = clamp(Float64(h), 0.0, 1.0)
    P = if P_GPa !== nothing
        max(Float64(P_GPa), 0.0)
    elseif pr.refstate !== nothing
        max(semquad_P_hydro(pr.refstate, hf) * sc.rho0 * sc.g * sc.D * 1.0e-9, 0.0)
    else
        max(sc.rho0 * sc.g * sc.D * (1.0 - hf) * 1.0e-9, 0.0)
    end
    F, dF_dT_C, _ = katz_melt_derivatives(m, T_C, P; X_H2O=X_H2O)
    Tsol = katz_solidus(m, P; X_H2O=X_H2O)
    dF_dT_nd = dF_dT_C * sc.dT
    Ste_inv = m.L_melt / (sc.cp * sc.dT)
    return (F=F, T_C=T_C, P_GPa=P, T_solidus_C=Tsol,
            dF_dT_nd=dF_dT_nd, latent_cp_nd=Ste_inv * dF_dT_nd)
end

"""
    eta_melt_factor(phi; alpha_melt=26.0, phi_cap=0.1) -> Float64
    eta_melt_factor(m::KatzMeltingModel, phi) -> Float64

Exponential melt-weakening viscosity prefactor
`exp(-alpha_melt * clamp(phi, 0, phi_cap))` (Hirth & Kohlstedt 2003).
Returns `1.0` identically when `phi <= 0` or `alpha_melt == 0`.
"""
@inline function eta_melt_factor(phi::Real; alpha_melt::Real=26.0,
                                 phi_cap::Real=0.1)
    pf = Float64(phi)
    am = Float64(alpha_melt)
    (pf <= 0.0 || am <= 0.0) && return 1.0
    return exp(-am * clamp(pf, 0.0, Float64(phi_cap)))
end
@inline eta_melt_factor(m::KatzMeltingModel, phi::Real) =
    eta_melt_factor(phi; alpha_melt=m.alpha_melt, phi_cap=m.phi_cap)

"""
    update_melt_depletion!(F_dep::AbstractVector{Float64},
                           phi::AbstractVector{Float64},
                           F_eq::AbstractVector{Float64};
                           phi_max::Real=Inf)
        -> (dF_gen::Vector{Float64}, dF_ext::Vector{Float64})

Irreversible batch/threshold-extraction melting update:
- `dF_gen[i] = max(F_eq[i] - F_dep[i], 0.0)`
- `F_dep[i] += dF_gen[i]`
- `phi_tmp = phi[i] + dF_gen[i]`
- If `isfinite(phi_max)`, excess `dF_ext[i] = max(phi_tmp - phi_max, 0.0)` is
  extracted and `phi[i] = phi_tmp - dF_ext[i]`; otherwise `dF_ext[i] = 0.0`
  and `phi[i] = phi_tmp`.
"""
function update_melt_depletion!(F_dep::AbstractVector{Float64},
                                phi::AbstractVector{Float64},
                                F_eq::AbstractVector{Float64};
                                phi_max::Real=Inf)
    n = length(F_dep)
    length(phi) == n && length(F_eq) == n ||
        throw(ArgumentError("update_melt_depletion!: vector lengths must match"))
    pm = Float64(phi_max)
    pm >= 0.0 || throw(ArgumentError("phi_max must be >= 0 or Inf, got $pm"))
    pm_eff = isfinite(pm) ? min(pm, 1.0) : Inf
    dF_gen = Vector{Float64}(undef, n)
    dF_ext = Vector{Float64}(undef, n)
    @inbounds for i in 1:n
        f_dep = clamp(F_dep[i], 0.0, 1.0)
        f_eq = clamp(F_eq[i], 0.0, 1.0)
        df = max(f_eq - f_dep, 0.0)
        dF_gen[i] = df
        F_dep[i] = f_dep + df
        pt = clamp(phi[i] + df, 0.0, 1.0)
        if isfinite(pm_eff) && pt > pm_eff
            dF_ext[i] = pt - pm_eff
            phi[i] = pm_eff
        else
            dF_ext[i] = 0.0
            phi[i] = pt
        end
    end
    return (dF_gen, dF_ext)
end
