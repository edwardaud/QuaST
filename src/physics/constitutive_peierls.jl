"""
    COMP_ISO_MAXIT

Iteration cap of the `comp_rule = :isostress` scalar solve (Newton with a
bisection safeguard).  The measured worst case over the 495-point constitutive
card (`t_g200`/`t_g201`) is 6 iterations; the cap exists so a pathological
state cannot stall a time step, and `CompositeIsoState.converged` reports when
it is hit (the returned value is then the best bracket point, never a NaN).
"""
const COMP_ISO_MAXIT = 100

"""
    COMP_ISO_TOL

Absolute tolerance of the `comp_rule = :isostress` scalar solve, applied to the
dimensionless residual `g(x) = k x + x^n - 1`.  Near the root
`x dg/dx = 1 + (n-1) x^n >= 1`, so `|g| <= COMP_ISO_TOL` bounds the relative
error of `x` (and therefore of `eta`) by `COMP_ISO_TOL = 1e-15`, i.e. within a
few ulp of the exact root.  The loop also stops when the Newton update falls
below `4 eps(x)` (the residual cannot be evaluated more accurately there).
"""
const COMP_ISO_TOL = 1.0e-15

# ---------------------------------------------------------------------------
# :composite diffusion + dislocation creep (ASPECT `diffusion dislocation`)
# ---------------------------------------------------------------------------

"""
    composite_Tnd(T, pr)

Nondimensional absolute temperature used by the `:composite` Arrhenius
exponents: `T + eta_T0`, optionally floored at `comp_Tcut` (`0` = no floor).
`T` is the code's nondimensional temperature (1 at the bottom wall, 0 at the
top), so `eta_T0` is the surface-temperature offset, exactly as in
`:arrhenius`, and `comp_Tcut` is the regularisation that stops
`exp(E/(n T_nd))` from overflowing as `T_nd -> 0`.
"""
@inline function composite_Tnd(T::Float64, pr::Params)
    Tnd = T + pr.eta_T0
    return pr.comp_Tcut > 0.0 ? max(Tnd, pr.comp_Tcut) : Tnd
end

"""
    peierls_active(pr::Params) -> Bool

Return `true` when Peierls low-temperature exponential creep is enabled on `pr`
(`pr.eta_law === :composite && pr.peierls_A > 0.0`).
"""
@inline peierls_active(pr::Params) = pr.eta_law === :composite && pr.peierls_A > 0.0

"""
    peierls_strain_rate(tau, T, z, pr) -> Float64

Peierls low-temperature exponential creep strain rate (Mei et al. 2010;
Kameyama et al. 1999; ASPECT `peierls_creep` exact formulation):

    edot_P(tau) = A_P * (tau / sigma_P)^n_P
                  * exp(-(E_P + V_P * (1 - z)) / T_nd
                        * (1 - min(tau / sigma_P, 1)^p_P)^q_P)

with `T_nd = composite_Tnd(T, pr)`.  Returns `0.0` when `pr.peierls_A <= 0` or
`tau <= 0`.  Setting `peierls_n = 2.0, peierls_p = 0.5, peierls_q = 1.0`
reproduces Mei et al. (2010); setting `peierls_n = 0.0, peierls_p = 1.0,
peierls_q = 2.0` reproduces Kameyama et al. (1999).
"""
@inline function peierls_strain_rate(tau::Float64, T::Float64, z::Float64,
                                     pr::Params)
    (pr.peierls_A > 0.0 && tau > 0.0) || return 0.0
    Tnd = composite_Tnd(T, pr)
    QP = pr.peierls_E + pr.peierls_V * (1.0 - z)
    q_over_T = QP / Tnd
    r = tau / pr.peierls_sigma
    barrier = r < 1.0 ? (1.0 - r^pr.peierls_p)^pr.peierls_q : 0.0
    if pr.peierls_n == 0.0
        # Net forward-minus-equilibrium glide rate (Frost & Ashby 1982; Kameyama
        # 1999) so `edot_P(tau -> 0+) = 0` continuously with no unphysical creep
        # at zero stress and no `ed_crit` viscosity discontinuity (`V4-P1-07`):
        #   edot_P = A_P * (exp(-q_over_T * barrier) - exp(-q_over_T))
        #          = A_P * exp(-q_over_T * barrier) * (-expm1(-Delta))
        # Compute `1 - barrier = -expm1(q * log1p(-r^p))` to avoid cancellation
        # as `r -> 0+`.
        q_over_T <= 0.0 && return 0.0
        one_m_bar = r < 1.0 ? (-expm1(pr.peierls_q * log1p(-(r^pr.peierls_p)))) : 1.0
        delta = q_over_T * one_m_bar
        return pr.peierls_A * exp(-q_over_T * barrier) * (-expm1(-delta))
    end
    return pr.peierls_A * (r^pr.peierls_n) * exp(-q_over_T * barrier)
end

# Exact log-derivatives `(alpha_P, Q_eff)` of `peierls_strain_rate(tau, T, z, pr)`:
#   alpha_P = d(log edot_P)/d(log tau),   Q_eff = T_nd^2 * d(log edot_P)/dT.
@inline function _peierls_log_derivs(r::Float64, Tnd::Float64, QP::Float64,
                                     pr::Params)
    nP = pr.peierls_n
    pP = pr.peierls_p
    qP = pr.peierls_q
    q_over_T = QP / Tnd
    if nP == 0.0
        q_over_T <= 0.0 && return 0.0, 0.0
        if r < 1.0
            rp = r^pP
            om = max(1.0 - rp, 0.0)
            bar = qP == 1.0 ? om : om^qP
            one_m_bar = -expm1(qP * log1p(-rp))
            delta = q_over_T * one_m_bar
            if delta > 36.0
                alpha = q_over_T * pP * qP * rp * (qP == 1.0 ? 1.0 : om^(qP - 1.0))
                return alpha, QP * bar
            end
            # Overflow- and cancellation-free evaluation for all delta > 0 and r in (0, 1):
            #   alpha_P = C(r) * F(delta),
            #   C(r) = p q r^p (1 - r^p)^(q-1) / (1 - (1 - r^p)^q),
            #   F(delta) = delta / (1 - exp(-delta)) = delta + delta / expm1(delta).
            # Factoring C(r) and F(delta) stays exact even when E_P -> 0 at finite r (`V5-P0-05`).
            ratio = delta > 1.0e-8 ? (delta / expm1(delta)) :
                    (1.0 - 0.5 * delta + (delta * delta) / 12.0)
            F_delta = delta + ratio
            C_r = if qP * rp > 1.0e-8 && one_m_bar > 0.0
                pP * qP * rp * (qP == 1.0 ? 1.0 : om^(qP - 1.0)) / one_m_bar
            else
                pP * (1.0 - 0.5 * (qP - 1.0) * rp +
                      ((qP - 1.0) * (qP - 5.0) / 12.0) * rp * rp)
            end
            alpha = C_r * F_delta
            return alpha, QP * bar - Tnd * ratio
        else
            ratio = q_over_T > 36.0 ? 0.0 :
                    (q_over_T > 1.0e-8 ? (q_over_T / expm1(q_over_T)) :
                     (1.0 - 0.5 * q_over_T + (q_over_T * q_over_T) / 12.0))
            return 0.0, -Tnd * ratio
        end
    end
    if r < 1.0
        rp = r^pP
        om = max(1.0 - rp, 0.0)
        bar = qP == 1.0 ? om : om^qP
        alpha = nP + q_over_T * pP * qP * rp * (qP == 1.0 ? 1.0 : om^(qP - 1.0))
        return alpha, QP * bar
    end
    return nP, 0.0
end

# Internal helper: solve `peierls_strain_rate(tau, T, z, pr) = ed` for
# `(tau, eta_P, alpha_P, Q_eff)` where `alpha_P = d(log edot_P)/d(log tau)`
# and `Q_eff = T_nd^2 * d(log edot_P)/dT`.
@inline function _peierls_solve_tau(T::Float64, ed::Float64, z::Float64,
                                    pr::Params)
    AP = pr.peierls_A
    sigP = pr.peierls_sigma
    pP = pr.peierls_p
    qP = pr.peierls_q
    nP = pr.peierls_n
    Tnd = composite_Tnd(T, pr)
    QP = pr.peierls_E + pr.peierls_V * (1.0 - z)
    q_over_T = QP / Tnd
    if nP == 0.0
        # Exact closed-form continuous inverse of the net Kameyama (1999) glide rate:
        #   ed = A_P * (exp(-q_over_T * bar) - exp(-q_over_T)),  ed in (0, ed_max).
        if q_over_T <= 0.0
            return Inf, Inf, 0.0, 0.0
        end
        ed_max = AP * (-expm1(-q_over_T))
        if ed >= ed_max
            tau = sigP
            return tau, tau / (2.0 * ed), Inf, 0.0
        end
        # Overflow- and cancellation-free inversion of
        #   exp(-q_over_T * bar) = ed / A_P + exp(-q_over_T),  bar = (1 - r^p)^q in (0, 1).
        # Upper half (ed >= 0.5 * ed_max): rem = (ed_max - ed)/AP < 0.5, so
        #   bar = -log1p(-rem) / q_over_T avoids 1-ULP DomainError & cancellation near ed_max (`V5-P0-05`).
        # Lower half (ed < 0.5 * ed_max): compute log_s = log(ed/AP + exp(-q_over_T))
        #   and delta = log(1 + (ed/AP) * exp(q_over_T)) without overflow; use
        #   bar = -log_s / q_over_T when bar < 0.5 and 1 - bar = delta / q_over_T
        #   when bar >= 0.5, keeping full ~52-53 bit precision across all (q_over_T, ed).
        rp = if ed >= 0.5 * ed_max
            rem = (ed_max - ed) / AP
            bar = clamp(-log1p(-rem) / q_over_T, nextfloat(0.0), prevfloat(1.0))
            -expm1(log(bar) / qP)
        else
            a = log(ed / AP)
            b = -q_over_T
            if a >= b
                log_s = a + log1p(exp(b - a))
                bar = -log_s / q_over_T
                if bar < 0.5
                    bar = clamp(bar, nextfloat(0.0), prevfloat(1.0))
                    -expm1(log(bar) / qP)
                else
                    delta = (a - b) + log1p(exp(b - a))
                    df = min(delta / q_over_T, prevfloat(1.0))
                    -expm1(log1p(-df) / qP)
                end
            else
                delta = log1p(exp(a - b))
                df = min(delta / q_over_T, prevfloat(1.0))
                -expm1(log1p(-df) / qP)
            end
        end
        r = rp^(1.0 / pP)
        if r >= 1.0
            tau = sigP
            return tau, tau / (2.0 * ed), Inf, 0.0
        end
        tau = sigP * r
        alpha, qeff = _peierls_log_derivs(r, Tnd, QP, pr)
        return tau, tau / (2.0 * ed), alpha, qeff
    end
    # Mei et al. (2010) / general nP > 0: log-ratio equation g(u) = 0 with u = log(tau/sigma_P).
    log_ed_A = log(ed / AP)
    if log_ed_A >= 0.0 || q_over_T <= 0.0
        u = log_ed_A / nP
        r = exp(u)
        tau = sigP * r
        return tau, tau / (2.0 * ed), nP, 0.0
    end
    # Exact bracket on u < 0: g(u_lo) <= 0 <= g(u_hi), g'(u) >= nP > 0.
    u_lo = log_ed_A / nP
    u_hi = min(0.0, (log_ed_A + q_over_T) / nP)
    u = 0.5 * (u_lo + u_hi)
    for _ in 1:COMP_ISO_MAXIT
        epu = exp(pP * u)
        om = max(1.0 - epu, 0.0)
        bar = qP == 1.0 ? om : om^qP
        g = nP * u - q_over_T * bar - log_ed_A
        if abs(g) <= COMP_ISO_TOL * max(1.0, abs(log_ed_A))
            break
        end
        if g < 0.0
            u_lo = u
        else
            u_hi = u
        end
        dg = nP + q_over_T * pP * qP * epu * (qP == 1.0 ? 1.0 : om^(qP - 1.0))
        unew = isfinite(dg) && dg > 0.0 ? u - g / dg : NaN
        if !isfinite(unew) || unew <= u_lo || unew >= u_hi
            unew = 0.5 * (u_lo + u_hi)
        end
        if abs(unew - u) <= 4.0 * eps(max(abs(u), 1.0))
            u = unew
            break
        end
        u = unew
    end
    r = exp(u)
    tau = sigP * r
    epu = exp(pP * u)
    om = max(1.0 - epu, 0.0)
    alpha = nP + q_over_T * pP * qP * epu * (qP == 1.0 ? 1.0 : om^(qP - 1.0))
    qeff = QP * (qP == 1.0 ? om : om^qP)
    return tau, tau / (2.0 * ed), alpha, qeff
end

"""
    peierls_eta_at(T, edot, z, pr) -> Float64

Unclipped Peierls effective viscosity `eta_P = tau / (2 * ed)` obtained by
inverting [`peierls_strain_rate`](@ref)`(tau, T, z, pr) == max(edot, comp_eps_min)`
in log-stress space with safeguarded Newton–bisection (closed form when
`peierls_n == 0` or `ed >= peierls_A`).  Returns `Inf` when `peierls_A <= 0`.
"""
@inline function peierls_eta_at(T::Float64, edot::Float64, z::Float64,
                                pr::Params)
    pr.peierls_A > 0.0 || return Inf
    ed = max(edot, pr.comp_eps_min)
    _, eta_p, _, _ = _peierls_solve_tau(T, ed, z, pr)
    return eta_p
end
