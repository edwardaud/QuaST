# True Visco-Elasto-Plastic (VEP) trial-stress return mapping (Stage W2).
#
# Reference formulations:
#   - Moresi, Dufour & Mühlhaus (2003), J. Comput. Phys. 184:476-497
#   - Gerya & Yuen (2007), Phys. Earth Planet. Inter. 163:83-105
#   - Duretz et al. (2018), Geophys. J. Int. 212:1250-1267 (Perzyna damper)
#
# Given purely viscous viscosity `eta_v`, shear modulus `G > 0`, step `dt > 0`,
# Drucker-Prager yield stress `tau_y`, plastic damper `eta_d >= 0`, deviatoric
# strain rate `ehat = eps - (1/3) tr(eps) I`, and (optionally co-rotated)
# previous deviatoric stress `tau_old`:
#
#   eta_ve = 1 / (1/eta_v + 1/(G * dt)),     a_ve = eta_v / (eta_v + G * dt),
#   tau_tr = 2 * eta_ve * ehat + a_ve * tau_old,
#   ||tau_tr||_II = sqrt(tau_xx^2 + tau_yy^2 + tau_xx*tau_yy + tau_xy^2)
#                   (exact 3-D plane-strain deviatoric second invariant with
#                    implied out-of-plane tau_zz = -(tau_xx + tau_yy)).
#
# Radial return mapping onto the yield surface `||tau||_II <= tau_y` (with
# optional Perzyna viscoplastic damper `eta_d >= 0`):
#
#   if ||tau_tr||_II <= tau_y:
#       beta = 1,  eta_vep = eta_ve,  tau_el = a_ve * tau_old,  tau_new = tau_tr
#   else:
#       beta = (eta_ve * tau_y + eta_d * ||tau_tr||_II) /
#              ((eta_ve + eta_d) * ||tau_tr||_II)
#       eta_vep = beta * eta_ve,  tau_el = beta * a_ve * tau_old,
#       tau_new = beta * tau_tr = 2 * eta_vep * ehat + tau_el,
#       edot_pl = (||tau_tr||_II - tau_y) / (2 * (eta_ve + eta_d)).
#
# Exact physical limits:
#   - `eta_d = 0` & unclipped: `||tau_new||_II == tau_y` to machine precision.
#   - `G -> Inf`: `a_ve -> 0`, `eta_ve -> eta_v`, `eta_vep -> (eta_d + eta_pl) /
#     (1 + eta_d / eta_v)` (recovers ASPECT's visco-plastic damper identically).
#   - `eta_v -> Inf`: `eta_ve -> G * dt`, `a_ve -> 1` (pure elasto-plastic return).

"""
    vep_stress_invariant(txx, tyy, txy) -> Float64

Exact 3-D plane-strain second invariant of a traceless deviatoric stress tensor
with in-plane components `(txx, tyy, txy)` and implied out-of-plane component
`tzz = -(txx + tyy)`:

    ||tau||_II = sqrt(0.5 * (txx^2 + tyy^2 + tzz^2 + 2 txy^2))
               = sqrt(txx^2 + tyy^2 + txx * tyy + txy^2).
"""
@inline function vep_stress_invariant(txx::Float64, tyy::Float64, txy::Float64)
    (isnan(txx) || isnan(tyy) || isnan(txy)) && return NaN
    s = max(abs(txx), abs(tyy), abs(txy))
    s == 0.0 && return 0.0
    isinf(s) && return Inf
    if s >= 1.0e-100 && s <= 1.0e100
        q = txx * txx + tyy * tyy + txx * tyy + txy * txy
        return q > 0.0 ? sqrt(q) : 0.0
    end
    x = txx / s; y = tyy / s; xy = txy / s
    return s * sqrt(x * x + y * y + x * y + xy * xy)
end

# Overflow-free harmonic Maxwell pair `(eta_ve, a_ve)` for `eta_v >= 0, Gdt >= 0`.
@inline function _maxwell_ve_pair(e::Float64, Gdt::Float64)
    (isnan(e) || isnan(Gdt)) && return (NaN, NaN)
    if e >= 0.0 && Gdt >= 0.0
        if isinf(Gdt)
            return (e, isinf(e) ? NaN : 0.0)
        elseif e <= Gdt
            Gdt == 0.0 && return (0.0, NaN)
            r = e / Gdt
            inv_1pr = 1.0 / (1.0 + r)
            return (e * inv_1pr, r * inv_1pr)
        else
            r = Gdt / e
            inv_1pr = 1.0 / (1.0 + r)
            return (Gdt * inv_1pr, inv_1pr)
        end
    end
    eta_ve = 1.0 / (1.0 / e + 1.0 / Gdt)
    a_ve = isfinite(e) ? e / (e + Gdt) : 1.0
    return (eta_ve, a_ve)
end

# Overflow-free Perzyna damper weights `(w_v, w_d, eta_harm)` =
# `(eta_ve/(eta_ve+eta_d), eta_d/(eta_ve+eta_d), eta_ve*eta_d/(eta_ve+eta_d))`.
@inline function _vep_damper_weights(eta_ve::Float64, eta_d::Float64)
    (isnan(eta_ve) || isnan(eta_d)) && return (NaN, NaN, NaN)
    if eta_d == 0.0
        return (eta_ve > 0.0 ? (1.0, 0.0, 0.0) : (NaN, NaN, NaN))
    end
    if isinf(eta_ve)
        return isinf(eta_d) ? (NaN, NaN, NaN) : (1.0, 0.0, eta_d)
    end
    if isinf(eta_d)
        return (0.0, 1.0, eta_ve)
    end
    if eta_ve >= eta_d
        q = eta_d / eta_ve
        inv_1pq = 1.0 / (1.0 + q)
        return (inv_1pq, q * inv_1pq, eta_d * inv_1pq)
    else
        q = eta_ve / eta_d
        inv_1pq = 1.0 / (1.0 + q)
        return (q * inv_1pq, inv_1pq, eta_ve * inv_1pq)
    end
end

"""
    vep_trial_stress(ehat_xx, ehat_yy, ehat_xy, tau_xx, tau_yy, tau_xy,
                     eta_v, G, dt) -> NamedTuple

Compute the viscoelastic trial deviatoric stress
`tau_tr = 2 * eta_ve * ehat + a_ve * tau` for a single material point with
purely viscous viscosity `eta_v > 0`, shear modulus `G >= 0`, and time step
`dt > 0`.

Returns `(tau_xx, tau_yy, tau_xy, tau_II, eta_ve, a_ve)`.  When `G <= 0`,
returns the purely viscous limit (`eta_ve = eta_v`, `a_ve = 0.0`).
"""
@inline function vep_trial_stress(ehat_xx::Float64, ehat_yy::Float64,
                                  ehat_xy::Float64,
                                  tau_xx::Float64, tau_yy::Float64,
                                  tau_xy::Float64,
                                  eta_v::Float64, G::Float64, dt::Float64)
    if isnan(ehat_xx) || isnan(ehat_yy) || isnan(ehat_xy) ||
       isnan(tau_xx) || isnan(tau_yy) || isnan(tau_xy) ||
       isnan(eta_v) || isnan(G) || isnan(dt)
        return (tau_xx=NaN, tau_yy=NaN, tau_xy=NaN,
                tau_II=NaN, eta_ve=NaN, a_ve=NaN)
    end
    if G > 0.0 && isfinite(G)
        eta_ve, a_ve = _maxwell_ve_pair(eta_v, G * dt)
    else
        eta_ve = eta_v
        a_ve = 0.0
    end
    if isinf(eta_ve)
        eh_II = vep_stress_invariant(ehat_xx, ehat_yy, ehat_xy)
        if isnan(eh_II) || eh_II == 0.0
            return (tau_xx=NaN, tau_yy=NaN, tau_xy=NaN,
                    tau_II=NaN, eta_ve=eta_ve, a_ve=a_ve)
        end
        el_xx = a_ve == 0.0 ? 0.0 : a_ve * tau_xx
        el_yy = a_ve == 0.0 ? 0.0 : a_ve * tau_yy
        el_xy = a_ve == 0.0 ? 0.0 : a_ve * tau_xy
        tr_xx = ehat_xx == 0.0 ? el_xx : (eta_ve * ehat_xx + el_xx)
        tr_yy = ehat_yy == 0.0 ? el_yy : (eta_ve * ehat_yy + el_yy)
        tr_xy = ehat_xy == 0.0 ? el_xy : (eta_ve * ehat_xy + el_xy)
        tII = vep_stress_invariant(tr_xx, tr_yy, tr_xy)
        return (tau_xx=tr_xx, tau_yy=tr_yy, tau_xy=tr_xy,
                tau_II=tII, eta_ve=eta_ve, a_ve=a_ve)
    end
    el_xx = a_ve == 0.0 ? 0.0 : a_ve * tau_xx
    el_yy = a_ve == 0.0 ? 0.0 : a_ve * tau_yy
    el_xy = a_ve == 0.0 ? 0.0 : a_ve * tau_xy
    if abs(eta_ve) > 1.0
        tr_xx = (2.0 * ehat_xx) * eta_ve + el_xx
        tr_yy = (2.0 * ehat_yy) * eta_ve + el_yy
        tr_xy = (2.0 * ehat_xy) * eta_ve + el_xy
    else
        t2 = 2.0 * eta_ve
        tr_xx = t2 * ehat_xx + el_xx
        tr_yy = t2 * ehat_yy + el_yy
        tr_xy = t2 * ehat_xy + el_xy
    end
    tII = vep_stress_invariant(tr_xx, tr_yy, tr_xy)
    return (tau_xx=tr_xx, tau_yy=tr_yy, tau_xy=tr_xy,
            tau_II=tII, eta_ve=eta_ve, a_ve=a_ve)
end

"""
    vep_return_map(ehat_xx, ehat_yy, ehat_xy, tau_xx, tau_yy, tau_xy,
                   eta_v, G, dt, tau_y;
                   eta_damper=0.0, eta_min=-Inf, eta_max=Inf) -> NamedTuple

True Visco-Elasto-Plastic (VEP) radial return mapping (Moresi et al. 2003;
Gerya & Yuen 2007) onto the yield surface `||tau||_II <= tau_y` with optional
Perzyna viscoplastic damper `eta_damper >= 0` and viscosity bounds
`[eta_min, eta_max]`.

Returns `(eta_vep, beta, tau_xx, tau_yy, tau_xy, el_xx, el_yy, el_xy,
edot_pl, yielding, tau_II_tr)` satisfying `tau_new = 2 * (beta * eta_ve) * ehat + el`
identically (matching `2 * eta_vep * ehat + el` whenever `beta * eta_ve` lies
within `[eta_min, eta_max]`).  When `eta_damper == 0`, yielded points ALWAYS
satisfy `vep_stress_invariant(tau_xx, tau_yy, tau_xy) == max(tau_y, 0.0)` to
machine precision regardless of `[eta_min, eta_max]` conditioning bounds on the
Stokes viscosity `eta_vep`.  In particular, at `tau_y <= 0` (e.g. tensile
cutoff `p + f_w * sigma_T <= 0`) with `eta_damper == 0`, the returned stress
state is exactly zero (`tau_xx = tau_yy = tau_xy = 0`), while `eta_vep` is
clamped to `eta_min` so the global Stokes operator stays SPD and well-conditioned.
"""
@inline function vep_return_map(ehat_xx::Float64, ehat_yy::Float64,
                                ehat_xy::Float64,
                                tau_xx::Float64, tau_yy::Float64,
                                tau_xy::Float64,
                                eta_v::Float64, G::Float64, dt::Float64,
                                tau_y::Float64;
                                eta_damper::Float64=0.0,
                                eta_min::Float64=-Inf,
                                eta_max::Float64=Inf)
    tr = vep_trial_stress(ehat_xx, ehat_yy, ehat_xy,
                          tau_xx, tau_yy, tau_xy, eta_v, G, dt)
    eta_ve = tr.eta_ve
    a_ve = tr.a_ve
    tII = tr.tau_II
    if isnan(tau_y) || isnan(tII) || isnan(eta_ve) || isnan(eta_damper)
        return (eta_vep=NaN, beta=NaN,
                tau_xx=NaN, tau_yy=NaN, tau_xy=NaN,
                el_xx=NaN, el_yy=NaN, el_xy=NaN,
                edot_pl=NaN, yielding=false, tau_II_tr=tII)
    end
    ty = max(tau_y, 0.0)
    if (isinf(tau_y) && tau_y > 0.0) || tII <= ty || tII == 0.0
        eta_out = clamp(eta_ve, eta_min, eta_max)
        el_xx = a_ve == 0.0 ? 0.0 : a_ve * tau_xx
        el_yy = a_ve == 0.0 ? 0.0 : a_ve * tau_yy
        el_xy = a_ve == 0.0 ? 0.0 : a_ve * tau_xy
        return (eta_vep=eta_out, beta=1.0,
                tau_xx=tr.tau_xx, tau_yy=tr.tau_yy, tau_xy=tr.tau_xy,
                el_xx=el_xx, el_yy=el_yy, el_xy=el_xy,
                edot_pl=0.0, yielding=false, tau_II_tr=tII)
    end
    w_v, w_d, eta_harm = _vep_damper_weights(eta_ve, eta_damper)
    if isnan(w_v)
        return (eta_vep=NaN, beta=NaN,
                tau_xx=NaN, tau_yy=NaN, tau_xy=NaN,
                el_xx=NaN, el_yy=NaN, el_xy=NaN,
                edot_pl=NaN, yielding=false, tau_II_tr=tII)
    end
    # Exact rigid-plastic limit: `eta_ve == +Inf`, finite `ty`, finite `eta_damper` (`V6-P0-03`).
    if isinf(eta_ve)
        eh_II = vep_stress_invariant(ehat_xx, ehat_yy, ehat_xy)
        el_ok = (a_ve == 0.0) || (isfinite(a_ve * tau_xx) && isfinite(a_ve * tau_yy) && isfinite(a_ve * tau_xy))
        if !isfinite(eh_II) || eh_II == 0.0 || !el_ok
            return (eta_vep=NaN, beta=NaN,
                    tau_xx=NaN, tau_yy=NaN, tau_xy=NaN,
                    el_xx=NaN, el_yy=NaN, el_xy=NaN,
                    edot_pl=NaN, yielding=false, tau_II_tr=tII)
        end
        eta_raw = 0.5 * (ty / eh_II) + eta_damper
        eta_out = clamp(eta_raw, eta_min, eta_max)
        if eta_out <= 0.0
            eta_out = min(1.0e-12, eta_max)
        end
        tau_mag = ty + 2.0 * eta_damper * eh_II
        return (eta_vep=eta_out, beta=0.0,
                tau_xx=tau_mag * (ehat_xx / eh_II),
                tau_yy=tau_mag * (ehat_yy / eh_II),
                tau_xy=tau_mag * (ehat_xy / eh_II),
                el_xx=0.0, el_yy=0.0, el_xy=0.0,
                edot_pl=eh_II, yielding=true, tau_II_tr=Inf)
    end
    # Overflowed trial stress `tII == Inf` with finite `eta_ve`: rescale by exact
    # power of two `2^-K` so `s_tau` has O(1) invariant with zero rounding loss.
    if isinf(tII)
        eh_s = max(abs(ehat_xx), abs(ehat_yy), abs(ehat_xy))
        t0_s = a_ve == 0.0 ? 0.0 : max(abs(tau_xx), abs(tau_yy), abs(tau_xy))
        if !isfinite(eh_s) || !isfinite(t0_s)
            return (eta_vep=NaN, beta=NaN,
                    tau_xx=NaN, tau_yy=NaN, tau_xy=NaN,
                    el_xx=NaN, el_yy=NaN, el_xy=NaN,
                    edot_pl=NaN, yielding=false, tau_II_tr=Inf)
        end
        e1 = (eh_s > 0.0 && eta_ve > 0.0) ? (1 + exponent(eta_ve) + exponent(eh_s)) : typemin(Int)
        e2 = (t0_s > 0.0 && a_ve > 0.0) ? (exponent(a_ve) + exponent(t0_s)) : typemin(Int)
        K = max(e1, e2)
        e_eta = eta_ve > 0.0 ? exponent(eta_ve) : 0
        m_eta = eta_ve > 0.0 ? ldexp(eta_ve, -e_eta) : 0.0
        sh_shift = 1 + e_eta - K
        st_shift = (a_ve > 0.0 ? exponent(a_ve) : 0) - K
        m_a = a_ve > 0.0 ? ldexp(a_ve, -exponent(a_ve)) : 0.0
        s_xx = (ehat_xx == 0.0 ? 0.0 : ldexp(ehat_xx, sh_shift) * m_eta) +
               (tau_xx == 0.0 || a_ve == 0.0 ? 0.0 : ldexp(tau_xx, st_shift) * m_a)
        s_yy = (ehat_yy == 0.0 ? 0.0 : ldexp(ehat_yy, sh_shift) * m_eta) +
               (tau_yy == 0.0 || a_ve == 0.0 ? 0.0 : ldexp(tau_yy, st_shift) * m_a)
        s_xy = (ehat_xy == 0.0 ? 0.0 : ldexp(ehat_xy, sh_shift) * m_eta) +
               (tau_xy == 0.0 || a_ve == 0.0 ? 0.0 : ldexp(tau_xy, st_shift) * m_a)
        tII_s = vep_stress_invariant(s_xx, s_yy, s_xy)
        e_ty = ty > 0.0 ? exponent(ty) : 0
        m_ty = ty > 0.0 ? ldexp(ty, -e_ty) : 0.0
        r_y = ty == 0.0 ? 0.0 : ldexp(m_ty / tII_s, e_ty - K)
        beta = w_v * r_y + w_d
        eta_pl = ty == 0.0 ? 0.0 : ldexp((m_eta / tII_s) * m_ty, e_eta + e_ty - K)
        eta_raw = w_v * eta_pl + eta_harm
        eta_out = clamp(eta_raw, eta_min, eta_max)
        if eta_out <= 0.0 && eta_ve > 0.0
            eta_out = min(1.0e-12 * eta_ve, eta_max)
        end
        edot_pl = if isinf(eta_damper)
            0.0
        elseif eta_ve >= eta_damper
            0.5 * w_v * ldexp(tII_s / m_eta, K - e_eta) - 0.5 * w_v * (ty / eta_ve)
        else
            e_ed = exponent(eta_damper)
            m_ed = ldexp(eta_damper, -e_ed)
            0.5 * w_d * ldexp(tII_s / m_ed, K - e_ed) - 0.5 * w_d * (ty / eta_damper)
        end
        tau_mag = w_v * ty + (w_d == 0.0 ? 0.0 : ldexp(ldexp(w_d, -exponent(w_d)) * tII_s, exponent(w_d) + K))
        n_xx = s_xx / tII_s; n_yy = s_yy / tII_s; n_xy = s_xy / tII_s
        el_scale = a_ve == 0.0 ? 0.0 : (beta * a_ve)
        return (eta_vep=eta_out, beta=beta,
                tau_xx=tau_mag * n_xx, tau_yy=tau_mag * n_yy, tau_xy=tau_mag * n_xy,
                el_xx=el_scale == 0.0 ? 0.0 : el_scale * tau_xx,
                el_yy=el_scale == 0.0 ? 0.0 : el_scale * tau_yy,
                el_xy=el_scale == 0.0 ? 0.0 : el_scale * tau_xy,
                edot_pl=edot_pl, yielding=true, tau_II_tr=Inf)
    end
    # Standard finite `eta_ve` and finite `tII > ty` branch (overflow-free across Float64).
    if eta_ve <= 1.0e150 && eta_damper <= 1.0e150 && tII <= 1.0e150 && ty <= 1.0e150 &&
       (eta_ve + eta_damper) >= 1.0e-150 && tII >= 1.0e-150
        denom = (eta_ve + eta_damper) * tII
        beta = (eta_ve * ty + eta_damper * tII) / denom
        eta_raw = beta * eta_ve
        eta_out = clamp(eta_raw, eta_min, eta_max)
        if eta_out <= 0.0 && eta_ve > 0.0
            eta_out = min(1.0e-12 * eta_ve, eta_max)
        end
        edot_pl = (tII - ty) / (2.0 * (eta_ve + eta_damper))
        el_fac = beta * a_ve
        return (eta_vep=eta_out, beta=beta,
                tau_xx=beta * tr.tau_xx,
                tau_yy=beta * tr.tau_yy,
                tau_xy=beta * tr.tau_xy,
                el_xx=a_ve == 0.0 ? 0.0 : el_fac * tau_xx,
                el_yy=a_ve == 0.0 ? 0.0 : el_fac * tau_yy,
                el_xy=a_ve == 0.0 ? 0.0 : el_fac * tau_xy,
                edot_pl=edot_pl, yielding=true, tau_II_tr=tII)
    end
    r_y = ty / tII
    beta = w_v * r_y + w_d
    eta_pl = (tII >= 1.0 && eta_ve >= ty) ? ((eta_ve / tII) * ty) : (r_y * eta_ve)
    eta_raw = w_v * eta_pl + eta_harm
    # Physical return-mapped stress and elastic load NEVER exceed the yield
    # surface; `[eta_min, eta_max]` bounds only the Stokes operator viscosity
    # `eta_vep` for linear-solver conditioning.
    eta_out = clamp(eta_raw, eta_min, eta_max)
    if eta_out <= 0.0 && eta_ve > 0.0
        eta_out = min(1.0e-12 * eta_ve, eta_max)
    end
    edot_pl = if isinf(eta_damper)
        0.0
    elseif eta_ve >= eta_damper
        0.5 * w_v * ((tII - ty) / eta_ve)
    else
        0.5 * w_d * ((tII - ty) / eta_damper)
    end
    tau_mag = w_v * ty + w_d * tII
    el_xx = a_ve == 0.0 ? 0.0 : ((beta >= 1.0e-290 || tau_mag == 0.0) ? ((beta * a_ve) * tau_xx) : (tau_mag * ((a_ve * tau_xx) / tII)))
    el_yy = a_ve == 0.0 ? 0.0 : ((beta >= 1.0e-290 || tau_mag == 0.0) ? ((beta * a_ve) * tau_yy) : (tau_mag * ((a_ve * tau_yy) / tII)))
    el_xy = a_ve == 0.0 ? 0.0 : ((beta >= 1.0e-290 || tau_mag == 0.0) ? ((beta * a_ve) * tau_xy) : (tau_mag * ((a_ve * tau_xy) / tII)))
    return (eta_vep=eta_out, beta=beta,
            tau_xx=tau_mag * (tr.tau_xx / tII),
            tau_yy=tau_mag * (tr.tau_yy / tII),
            tau_xy=tau_mag * (tr.tau_xy / tII),
            el_xx=el_xx, el_yy=el_yy, el_xy=el_xy,
            edot_pl=edot_pl, yielding=true, tau_II_tr=tII)
end

"""
    vep_dissipation(ehat_xx, ehat_yy, ehat_xy, tau_xx, tau_yy, tau_xy,
                    eta_v, G, dt, tau_y=Inf; eta_damper=0.0) -> NamedTuple

Compute the exact local thermodynamic energy partition of one visco-elasto-plastic
(VEP) return-mapping step (Thielmann & Kaus 2012; Kaus & Podladchikov 2006;
Gerya 2019), separating irreversible viscous + plastic shear heating from
reversible elastic strain-energy storage:

    p_mech = tau_new : ehat = phi_irr + dW_el,
    phi_irr = phi_visc + phi_pl = ||tau_new||_II^2 / eta_v + 2 ||tau_new||_II edot_pl >= 0,
    dW_el   = tau_new : (tau_new - tau_old) / (2 G dt).

Evaluating `phi_irr = phi_visc + phi_pl` directly avoids catastrophic cancellation
at large Deborah number (`eta_v / (G dt) >> 1`), guarantees non-negativity,
recovers `2 eta_v (ehat : ehat)` identically in the viscous limit (`G -> 0` or
`G -> Inf`), gives zero heating in the pure elastic limit (`eta_v -> Inf`), and
captures pure stress-relaxation dissipation (`ehat = 0`, `tau_old != 0`).

For `:split` Maxwell viscoelasticity (where `eta_vp` already includes the
viscoplastic branch), call with `eta_v = eta_vp` and `tau_y = Inf`.

Returns `(phi_irr, phi_visc, phi_pl, dW_el, p_mech, tau_II, yielding)`.
"""
@inline function vep_dissipation(ehat_xx::Float64, ehat_yy::Float64,
                                 ehat_xy::Float64,
                                 tau_xx::Float64, tau_yy::Float64,
                                 tau_xy::Float64,
                                 eta_v::Float64, G::Float64, dt::Float64,
                                 tau_y::Float64=Inf;
                                 eta_damper::Float64=0.0)
    rm = vep_return_map(ehat_xx, ehat_yy, ehat_xy,
                        tau_xx, tau_yy, tau_xy,
                        eta_v, G, dt, tau_y;
                        eta_damper=eta_damper,
                        eta_min=-Inf, eta_max=Inf)
    txx1 = rm.tau_xx
    tyy1 = rm.tau_yy
    txy1 = rm.tau_xy
    tII = vep_stress_invariant(txx1, tyy1, txy1)
    phi_visc = if isnan(tII) || isnan(eta_v)
        NaN
    elseif eta_v > 0.0
        isfinite(eta_v) ? ((tII / eta_v) * tII) : (isfinite(tII) ? 0.0 : Inf)
    else
        0.0
    end
    phi_pl = (isnan(tII) || isnan(rm.edot_pl)) ? NaN : (rm.edot_pl == 0.0 ? 0.0 : (2.0 * tII) * rm.edot_pl)
    phi_irr = phi_visc + phi_pl
    # 3-D plane-strain double contraction A : B with A_zz = -(A_xx + A_yy):
    # A:B = A_xx (2 B_xx + B_yy) + A_yy (2 B_yy + B_xx) + 2 A_xy B_xy.
    p_mech = if isnan(tII)
        NaN
    elseif !rm.yielding && isinf(tII) && isinf(eta_v) && !(G > 0.0 && isfinite(G))
        Inf
    else
        txx1 * (2.0 * ehat_xx + ehat_yy) +
        tyy1 * (2.0 * ehat_yy + ehat_xx) +
        2.0 * txy1 * ehat_xy
    end
    dW_el = if isnan(tII) || isnan(G) || isnan(dt)
        NaN
    elseif G > 0.0 && isfinite(G) && dt > 0.0
        Gdt = G * dt
        dxx = txx1 - tau_xx
        dyy = tyy1 - tau_yy
        dxy = txy1 - tau_xy
        if isinf(Gdt)
            (isfinite(txx1) && isfinite(tyy1) && isfinite(txy1) &&
             isfinite(dxx) && isfinite(dyy) && isfinite(dxy)) ? 0.0 : NaN
        else
            s1 = max(abs(txx1), abs(tyy1), abs(txy1))
            sd = max(abs(dxx), abs(dyy), abs(dxy))
            if s1 == 0.0 || sd == 0.0
                0.0
            elseif s1 >= 1.0e150 || sd >= 1.0e150 || Gdt >= 1.0e300
                ax = txx1 / s1; ay = tyy1 / s1; axy = txy1 / s1
                bx = dxx / sd; by = dyy / sd; bxy = dxy / sd
                c_norm = ax * (2.0 * bx + by) + ay * (2.0 * by + bx) + 2.0 * axy * bxy
                (0.5 * c_norm) * ((s1 / Gdt) * sd)
            else
                (txx1 * (2.0 * dxx + dyy) + tyy1 * (2.0 * dyy + dxx) +
                 2.0 * txy1 * dxy) / (2.0 * Gdt)
            end
        end
    else
        0.0
    end
    return (phi_irr=phi_irr, phi_visc=phi_visc, phi_pl=phi_pl,
            dW_el=dW_el, p_mech=p_mech, tau_II=tII, yielding=rm.yielding)
end

@inline _vep_val_at(x::Float64, ::Int) = x
@inline _vep_val_at(v::AbstractVector{Float64}, i::Int) = @inbounds v[i]

"""
    vep_nodal_state(sq, ux, uz, txx, tyy, txy, eta_v, G, dt, tau_y;
                    eta_damper=0.0, eta_min=-Inf, eta_max=Inf,
                    corotate=false, corotation=:linear) -> NamedTuple

Evaluate [`vep_return_map`](@ref) at every node of `sq` from the velocity
`(ux, uz)`, previous deviatoric stress `(txx, tyy, txy)`, purely viscous nodal
viscosity `eta_v`, shear modulus `G` (scalar or nodal vector), time step `dt`,
and nodal yield stress `tau_y` (scalar or nodal vector).

When `corotate = true`, `tau^n` is co-rotated using the velocity spin `wxy`
before forming the trial stress (`corotation = :linear` or `:exact`).

Returns `(eta_vep, el_xx, el_yy, el_xy, tau_xx, tau_yy, tau_xy, edot_pl,
yielding, beta)`.
"""
function vep_nodal_state(sq::SemQuad, ux::Vector{Float64}, uz::Vector{Float64},
                         txx::Vector{Float64}, tyy::Vector{Float64},
                         txy::Vector{Float64},
                         eta_v::Vector{Float64}, G, dt::Float64, tau_y;
                         eta_damper=0.0,
                         eta_min::Float64=-Inf,
                         eta_max::Float64=Inf,
                         corotate::Bool=false,
                         corotation::Symbol=:linear)
    N = sq.N
    (length(ux) == N && length(uz) == N && length(eta_v) == N &&
     length(txx) == N && length(tyy) == N && length(txy) == N) ||
        throw(ArgumentError("vep_nodal_state: all nodal field lengths must match sq.N ($N)"))
    dt > 0.0 || throw(ArgumentError("vep_nodal_state requires dt > 0, got $dt"))
    corotation in (:linear, :exact) ||
        throw(ArgumentError("corotation must be :linear or :exact, got :$corotation"))
    eps = semquad_strain_rate_components(sq, ux, uz)
    wxy = corotate ? semquad_spin_component(sq, ux, uz) : nothing
    use_exact = corotation === :exact
    is_axisym = sq.geom isa AxisymmetricShell
    eta_vep = Vector{Float64}(undef, N)
    el_xx = Vector{Float64}(undef, N)
    el_yy = Vector{Float64}(undef, N)
    el_xy = Vector{Float64}(undef, N)
    tau_xx = Vector{Float64}(undef, N)
    tau_yy = Vector{Float64}(undef, N)
    tau_xy = Vector{Float64}(undef, N)
    edot_pl = Vector{Float64}(undef, N)
    yielding = BitVector(undef, N)
    beta = Vector{Float64}(undef, N)
    @inbounds for g in 1:N
        tr = if is_axisym
            R = sq.coords[g][1]
            ephi = _axisym_ephi(sq.geom::AxisymmetricShell, R, ux[g], eps.exx[g])
            eps.exx[g] + eps.ezz[g] + ephi
        else
            eps.exx[g] + eps.ezz[g]
        end
        eh_xx = eps.exx[g] - tr / 3.0
        eh_yy = eps.ezz[g] - tr / 3.0
        eh_xy = eps.exz[g]
        rxx, ryy, rxy = if corotate
            wg = (wxy::Vector{Float64})[g]
            use_exact ?
                maxwell_stress_corotate_exact(txx[g], tyy[g], txy[g], wg, dt) :
                maxwell_stress_corotate(txx[g], tyy[g], txy[g], wg, dt)
        else
            (txx[g], tyy[g], txy[g])
        end
        Gg = Float64(_vep_val_at(G, g))
        ty_g = Float64(_vep_val_at(tau_y, g))
        ed_g = Float64(_vep_val_at(eta_damper, g))
        rm = vep_return_map(eh_xx, eh_yy, eh_xy, rxx, ryy, rxy,
                            eta_v[g], Gg, dt, ty_g;
                            eta_damper=ed_g, eta_min=eta_min, eta_max=eta_max)
        eta_vep[g] = rm.eta_vep
        el_xx[g] = rm.el_xx
        el_yy[g] = rm.el_yy
        el_xy[g] = rm.el_xy
        tau_xx[g] = rm.tau_xx
        tau_yy[g] = rm.tau_yy
        tau_xy[g] = rm.tau_xy
        edot_pl[g] = rm.edot_pl
        yielding[g] = rm.yielding
        beta[g] = rm.beta
    end
    return (eta_vep=eta_vep, el_xx=el_xx, el_yy=el_yy, el_xy=el_xy,
            tau_xx=tau_xx, tau_yy=tau_yy, tau_xy=tau_xy,
            edot_pl=edot_pl, yielding=yielding, beta=beta)
end

# Pointwise velocity gradient / deviatoric strain rate + spin at `(x, y)`.
function _semquad_ehat_spin_at(sq::SemQuad, ux::Vector{Float64},
                               uz::Vector{Float64}, x::Float64, y::Float64,
                               leaves::Set{NTuple{3,Int}})
    uxx, uxy = _semquad_grad_at(sq, ux, x, y, leaves)
    uzx, uzz = _semquad_grad_at(sq, uz, x, y, leaves)
    eh_xy = 0.5 * (uxy + uzx)
    wxy = 0.5 * (uxy - uzx)
    if sq.geom isa AxisymmetricShell
        g_ax = sq.geom::AxisymmetricShell
        ephi = x > _axisym_pole_tol(g_ax) ?
               (_semquad_eval_at(sq, ux, x, y, leaves) / x) : uxx
        tr = uxx + uzz + ephi
        eh_xx = uxx - tr / 3.0
        eh_yy = uzz - tr / 3.0
        edot = sqrt(max(0.5 * (uxx * uxx + uzz * uzz + ephi * ephi +
                               2.0 * eh_xy * eh_xy), 0.0))
        return (eh_xx, eh_yy, eh_xy, wxy, edot)
    end
    tr = uxx + uzz
    eh_xx = uxx - tr / 3.0
    eh_yy = uzz - tr / 3.0
    edot = sqrt(max(0.5 * (uxx * uxx + uzz * uzz + 2.0 * eh_xy * eh_xy), 0.0))
    return (eh_xx, eh_yy, eh_xy, wxy, edot)
end

# End-of-step VEP stress advance returning the same co-rotation band tuple as
# `_advance_maxwell_stress!` so driver diagnostics stay uniform.
function _advance_maxwell_stress_vep!(txx::Vector{Float64}, tyy::Vector{Float64},
                                      txy::Vector{Float64}, sq::SemQuad,
                                      ux::Vector{Float64}, uz::Vector{Float64},
                                      dt::Float64, eta_v::Vector{Float64},
                                      G, tau_y;
                                      eta_damper=0.0,
                                      eta_min::Float64=-Inf,
                                      eta_max::Float64=Inf,
                                      corotation::Symbol=:linear)
    N = sq.N
    (length(eta_v) == N && length(txx) == N && length(tyy) == N && length(txy) == N) ||
        throw(ArgumentError("_advance_maxwell_stress_vep!: field lengths must match sq.N ($N)"))
    corotation in (:linear, :exact) ||
        throw(ArgumentError("corotation must be :linear or :exact, got :$corotation"))
    if G isa Real && Float64(G) <= 0.0
        return nothing
    elseif G isa AbstractVector && !any(>(0.0), G)
        return nothing
    end
    eps = semquad_strain_rate_components(sq, ux, uz)
    wxy = semquad_spin_component(sq, ux, uz)
    use_exact = corotation === :exact
    is_axisym = sq.geom isa AxisymmetricShell
    two_w_dt_max = 0.0
    two_taum_w_max = 0.0
    resolved_max = 0.0
    @inbounds for g in 1:N
        Gg = Float64(_vep_val_at(G, g))
        if Gg <= 0.0
            txx[g] = 0.0; tyy[g] = 0.0; txy[g] = 0.0
            continue
        end
        tr = if is_axisym
            R = sq.coords[g][1]
            ephi = _axisym_ephi(sq.geom::AxisymmetricShell, R, ux[g], eps.exx[g])
            eps.exx[g] + eps.ezz[g] + ephi
        else
            eps.exx[g] + eps.ezz[g]
        end
        eh_xx = eps.exx[g] - tr / 3.0
        eh_yy = eps.ezz[g] - tr / 3.0
        eh_xy = eps.exz[g]
        rxx, ryy, rxy = use_exact ?
            maxwell_stress_corotate_exact(txx[g], tyy[g], txy[g], wxy[g], dt) :
            maxwell_stress_corotate(txx[g], tyy[g], txy[g], wxy[g], dt)
        ty_g = Float64(_vep_val_at(tau_y, g))
        ed_g = Float64(_vep_val_at(eta_damper, g))
        rm = vep_return_map(eh_xx, eh_yy, eh_xy, rxx, ryy, rxy,
                            eta_v[g], Gg, dt, ty_g;
                            eta_damper=ed_g, eta_min=eta_min, eta_max=eta_max)
        txx[g] = rm.tau_xx
        tyy[g] = rm.tau_yy
        txy[g] = rm.tau_xy
        band = maxwell_corotation_band(wxy[g], dt, eta_v[g] / Gg)
        two_w_dt_max = max(two_w_dt_max, band.two_w_dt)
        two_taum_w_max = max(two_taum_w_max, band.two_taum_w)
        resolved_max = max(resolved_max, band.resolved_rotation)
    end
    return (two_w_dt=two_w_dt_max, two_taum_w=two_taum_w_max,
            resolved_rotation=resolved_max)
end
