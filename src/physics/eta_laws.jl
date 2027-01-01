# The viscosity closures the quadtree loop evaluates, and their analytic
# derivatives for the Newton paths.
#
# `semquad_eta_at` is the dispatch every caller uses: it adds the base-state
# temperature to `theta` and evaluates the card's law, with the plastic branch
# when the card enables yielding.  The `semquad_deta_*` functions are the
# derivatives of that closure with respect to the temperature, the pressure and
# the weakening field, and `semquad_dp_deta_T` / `spd_factor` are the SPD
# stabilisation the variable-viscosity assembly needs (a port of ASPECT's
# `Utilities::compute_spd_factor`).

"""
    semquad_eta_at(sq, theta, x, y, pr, leaves)

Viscosity at `(x,y)` used by the quadtree convection loop:

    T = Tbar(y, H) + theta(x,y),   eta = eta_at(T, y, pr).

This supports `:expT` (temperature only) and `:expTz` (temperature + depth) with
exactly the same formula and `eta_min/eta_max` bounds as the uniform assembler.
"""
function semquad_eta_at(sq::SemQuad, theta::Vector{Float64}, x::Float64,
                        y::Float64, pr::Params, leaves::Set{NTuple{3,Int}})
    # Stage 0.5b1: on a mapped geometry the temperature is `base + theta` with
    # the *geometry's* conductive base state (the annulus's radial log/H
    # profile) and the depth argument of the law is the physical height
    # `h = height(g,x,y)`.  The box keeps its historical viscosity row
    # *verbatim*: `Tbar(y,H)` and the depth `y`, even when a reference state is
    # set — the box viscosity sees the Boussinesq base while the
    # buoyancy/energy use the adiabat, and the box
    # path must stay bitwise (G197 pins it).  The branch on the concrete
    # geometry keeps the box arithmetic identical; the mapped branch is only
    # reached on a mapped space (where the driver refuses a reference state).
    g = sq.geom
    if g isa CartesianBox
        T = semquad_base_T(pr, y) + _semquad_eval_at(sq, theta, x, y, leaves)
        return eta_at(T, y, pr)[1]
    end
    h = height(g, x, y)
    T = semquad_base_T(pr, g, x, y) + _semquad_eval_at(sq, theta, x, y, leaves)
    return eta_at(T, h, pr)[1]
end

"""
    semquad_eta_at(sq, theta, edot_field, pv, sp, x, y, pr, leaves)

Viscosity at `(x,y)` using a *nodal* strain-rate field (the Picard-averaged one
from `blend_field`).  Used only when `pic_eta_relax < 1`; the pointwise method
below is the default and is bit-identical to the pre-averaging behaviour.
"""
function semquad_eta_at(sq::SemQuad, theta::Vector{Float64},
                        edot_field::Vector{Float64},
                        pv::Vector{Float64}, sp::Union{SemQuad,SemDGP},
                        x::Float64, y::Float64, pr::Params,
                        leaves::Set{NTuple{3,Int}})
    g = sq.geom
    local h, T
    if g isa CartesianBox
        h = y
        T = semquad_base_T(pr, y) + _semquad_eval_at(sq, theta, x, y, leaves)
    else
        h = height(g, x, y)
        T = semquad_base_T(pr, g, x, y) +
            _semquad_eval_at(sq, theta, x, y, leaves)
    end
    edot = _semquad_eval_at(sq, edot_field, x, y, leaves)
    p = _semquad_eval_at(sp, pv, x, y, leaves) * pr.eta_ref
    return semquad_visco_plastic_eta(T, h, edot, p, pr)
end

"""
    semquad_eta_at(sq, theta, ux, uz, pv, sp, x, y, pr, leaves)

Viscosity at `(x,y)` including the plastic branch.  `ux/uz/pv` are the velocity
and pressure of the previous Picard iterate (lagged), `sp` the pressure space.
When yielding is inactive this is identical to the 5-argument method.
"""
function semquad_eta_at(sq::SemQuad, theta::Vector{Float64},
                        ux::Vector{Float64}, uz::Vector{Float64},
                        pv::Vector{Float64}, sp::Union{SemQuad,SemDGP},
                        x::Float64, y::Float64, pr::Params,
                        leaves::Set{NTuple{3,Int}})
    g = sq.geom
    local h, T
    if g isa CartesianBox
        h = y
        T = semquad_base_T(pr, y) + _semquad_eval_at(sq, theta, x, y, leaves)
    else
        h = height(g, x, y)
        T = semquad_base_T(pr, g, x, y) +
            _semquad_eval_at(sq, theta, x, y, leaves)
    end
    if !yield_active(pr)
        return pr.eta_law === :composite ?
               eta_composite_at(T, semquad_strain_rate_at(sq, ux, uz, x, y, leaves), h, pr)[1] :
               eta_at(T, h, pr)[1]
    end
    edot = semquad_strain_rate_at(sq, ux, uz, x, y, leaves)
    p = _semquad_eval_at(sp, pv, x, y, leaves) * pr.eta_ref
    return semquad_visco_plastic_eta(T, h, edot, p, pr)
end

"""
    semquad_eta_at(sq, theta, ux, uz, pv, sp, chi, x, y, pr, leaves)
    semquad_eta_at(sq, theta, edot_field, pv, sp, chi, x, y, pr, leaves)

The two yielding methods above with the strain-weakening field `chi`.
`chi === nothing` is exactly the corresponding
weakening-off method (bit for bit), so the driver can pass `nothing` when
`weak_active(pr)` is false and every old call site keeps its behaviour.
"""
function semquad_eta_at(sq::SemQuad, theta::Vector{Float64},
                        ux::Vector{Float64}, uz::Vector{Float64},
                        pv::Vector{Float64}, sp::Union{SemQuad,SemDGP},
                        chi::Union{Nothing,Vector{Float64}},
                        x::Float64, y::Float64, pr::Params,
                        leaves::Set{NTuple{3,Int}})
    chi === nothing && return semquad_eta_at(sq, theta, ux, uz, pv, sp, x, y,
                                             pr, leaves)
    g = sq.geom
    local h, T
    if g isa CartesianBox
        h = y
        T = semquad_base_T(pr, y) + _semquad_eval_at(sq, theta, x, y, leaves)
    else
        h = height(g, x, y)
        T = semquad_base_T(pr, g, x, y) +
            _semquad_eval_at(sq, theta, x, y, leaves)
    end
    if !yield_active(pr)
        return pr.eta_law === :composite ?
               eta_composite_at(T, semquad_strain_rate_at(sq, ux, uz, x, y, leaves), h, pr)[1] :
               eta_at(T, h, pr)[1]
    end
    edot = semquad_strain_rate_at(sq, ux, uz, x, y, leaves)
    p = _semquad_eval_at(sp, pv, x, y, leaves) * pr.eta_ref
    c = _semquad_eval_at(sq, chi, x, y, leaves)
    return semquad_visco_plastic_eta(T, h, edot, p, c, pr)
end

function semquad_eta_at(sq::SemQuad, theta::Vector{Float64},
                        edot_field::Vector{Float64},
                        pv::Vector{Float64}, sp::Union{SemQuad,SemDGP},
                        chi::Union{Nothing,Vector{Float64}},
                        x::Float64, y::Float64, pr::Params,
                        leaves::Set{NTuple{3,Int}})
    chi === nothing && return semquad_eta_at(sq, theta, edot_field, pv, sp, x,
                                             y, pr, leaves)
    g = sq.geom
    local h, T
    if g isa CartesianBox
        h = y
        T = semquad_base_T(pr, y) + _semquad_eval_at(sq, theta, x, y, leaves)
    else
        h = height(g, x, y)
        T = semquad_base_T(pr, g, x, y) +
            _semquad_eval_at(sq, theta, x, y, leaves)
    end
    edot = _semquad_eval_at(sq, edot_field, x, y, leaves)
    p = _semquad_eval_at(sp, pv, x, y, leaves) * pr.eta_ref
    c = _semquad_eval_at(sq, chi, x, y, leaves)
    return semquad_visco_plastic_eta(T, h, edot, p, c, pr)
end


# Exact single-clip value and analytical derivatives `(eta, dT, de, dp, dchi)`
# for `eta_law === :composite` combined with Drucker-Prager / tensile-cutoff
# yielding and optional Perzyna plastic damper (`Stage V3`).
@inline function _composite_vp_eta_and_derivs(T::Float64, y::Float64,
                                              edot::Float64, p::Float64,
                                              chi::Float64, pr::Params;
                                              d_ratio::Float64=1.0)
    eta_v, dTv, dev = _composite_raw_eta_and_derivs(T, edot, y, pr; d_ratio=d_ratio)
    tau, branch = _semquad_yield_stress_and_branch(p, y, chi, pr)
    ed = max(edot, pr.yield_eps_min)
    eta_pl = tau / (2.0 * ed)
    if eta_pl < eta_v
        eta_d = pr.yield_damper
        local eta_b::Float64, dF_dpl::Float64, coef_vd::Float64, s_vd_use::Float64
        if eta_d > 0.0
            if isfinite(eta_v) && eta_v > 0.0
                s_vd_use = eta_v + eta_d
                inv_D = eta_v / s_vd_use
                eta_b = _damper_blend(eta_v, eta_pl, pr)
                dF_dpl = inv_D
                coef_vd = (eta_d + eta_pl) * (eta_d / s_vd_use)
            elseif !isfinite(eta_v)
                eta_b = eta_d + eta_pl
                dF_dpl = 1.0
                coef_vd = 0.0
                s_vd_use = 1.0
            else
                eta_b = eta_v
                dF_dpl = 0.0
                coef_vd = 0.0
                s_vd_use = 1.0
            end
        else
            eta_b = eta_pl
            dF_dpl = 1.0
            coef_vd = 0.0
            s_vd_use = 1.0
        end
        eta, _, dclip = _clip_eta_with_deriv(eta_b, pr)
        dclip == 0.0 && return eta, 0.0, 0.0, 0.0, 0.0
        dT = (coef_vd != 0.0 && isfinite(dTv)) ? (coef_vd * (dTv / s_vd_use)) : 0.0
        de_pl = edot > pr.yield_eps_min ? (-eta_pl / edot) : 0.0
        de = dF_dpl * de_pl + ((coef_vd != 0.0 && isfinite(dev)) ? (coef_vd * (dev / s_vd_use)) : 0.0)
        dp = 0.0
        if branch === :tensile
            dp = dF_dpl / (2.0 * ed)
        elseif branch === :dp
            mu = semquad_yield_friction(y, pr)
            if mu != 0.0
                f_w = weak_active(pr) ? semquad_weak_factor(chi, pr) : 1.0
                dp = dF_dpl * (f_w * mu / (2.0 * ed))
            end
        end
        dchi = 0.0
        if weak_active(pr) && (0.0 < chi && chi < 1.0) &&
           (branch === :dp || branch === :tensile)
            dtau_dchi = if branch === :tensile
                -(1.0 - pr.weak_f) * pr.yield_tensile
            else
                tau_raw = semquad_yield_cohesion(y, pr) * cos(pr.yield_phi) +
                          p * semquad_yield_friction(y, pr)
                -(1.0 - pr.weak_f) * tau_raw
            end
            dchi = dF_dpl * (dtau_dchi / (2.0 * ed))
        end
        return dclip == 1.0 ? (eta, dT, de, dp, dchi) :
               (eta, dT * dclip, de * dclip, dp * dclip, dchi * dclip)
    end
    eta, _, dclip = _clip_eta_with_deriv(eta_v, pr)
    dclip == 0.0 && return eta, 0.0, 0.0, 0.0, 0.0
    return dclip == 1.0 ? (eta, dTv, dev, 0.0, 0.0) :
           (eta, dTv * dclip, dev * dclip, 0.0, 0.0)
end

"""
    semquad_deta_dp(T, y, edot, p, chi, pr; d_ratio=1.0)   /   (T, y, edot, p, pr; d_ratio=1.0)

Pressure derivative of the visco-plastic viscosity, `deta/dp`.

Drucker-Prager: `tau_y = min(f(chi)(c(d) cos(phi) + mu(d) p), tau_max)` and
`eta_pl = tau_y/(2 edot)`, with `eta = clip(min(eta_visc, eta_pl))`.  The
derivative is `f mu(d)/(2 edot)` only when the plastic branch is active, the
yield stress is below `tau_max`, and the viscosity is not clipped; otherwise it
is zero.  This is the term that couples the velocity rows to the pressure
column in the Newton Jacobian (a non-symmetric saddle block).
"""
function semquad_deta_dp(T::Float64, y::Float64, edot::Float64, p::Float64,
                         chi::Float64, pr::Params; d_ratio::Float64=1.0)
    pr.eta_law === :composite &&
        return _composite_vp_eta_and_derivs(T, y, edot, p, chi, pr; d_ratio=d_ratio)[4]
    mu = semquad_yield_friction(y, pr)
    (mu != 0.0 || isfinite(pr.yield_tensile)) || return 0.0
    tau, branch = _semquad_yield_stress_and_branch(p, y, chi, pr)
    (branch === :dp || branch === :tensile) || return 0.0
    dtau_dp = if branch === :tensile
        1.0
    else
        f = weak_active(pr) ? semquad_weak_factor(chi, pr) : 1.0
        f * mu
    end
    dtau_dp != 0.0 || return 0.0
    eta_v = pr.eta_soft > 0.0 ? _eta_raw_at(T, y, pr) : eta_at(T, y, pr)[1]
    ed = max(edot, pr.yield_eps_min)
    eta_pl = tau / (2.0 * ed)
    eta_pl < eta_v || return 0.0
    eta_b = _damper_blend(eta_v, eta_pl, pr)
    _, _, dclip = _clip_eta_with_deriv(min(eta_v, eta_b), pr)
    dclip == 0.0 && return 0.0
    # the damper divides by D = 1 + eta_d/eta_v (eta_v does not depend on p)
    damp_den = pr.yield_damper > 0.0 ? (1.0 + pr.yield_damper / eta_v) : 1.0
    d_raw = (dtau_dp / (2.0 * ed)) / damp_den
    return dclip == 1.0 ? d_raw : d_raw * dclip
end

semquad_deta_dp(T::Float64, y::Float64, edot::Float64, p::Float64,
                pr::Params; d_ratio::Float64=1.0) =
    semquad_deta_dp(T, y, edot, p, 0.0, pr; d_ratio=d_ratio)

"""
    semquad_deta_chi(T, y, edot, p, chi, pr; d_ratio=1.0)

Derivative of the visco-plastic viscosity with respect to the weakening field,

    d eta / d chi = -(1 - weak_f) * tau_raw / (2 edot) / (1 + eta_d/eta_v)

when the plastic branch is active, the weakened yield stress is below
`tau_max`, the viscosity is not clipped, and `weak_active(pr)`; zero otherwise.
This is the derivative that couples the weakening equation to the momentum
equation in the per-step Newton. Note `tau_raw` may be
negative (a strongly negative dynamic pressure), so the sign is not hard-wired.
"""
function semquad_deta_chi(T::Float64, y::Float64, edot::Float64, p::Float64,
                          chi::Float64, pr::Params; d_ratio::Float64=1.0)
    pr.eta_law === :composite &&
        return _composite_vp_eta_and_derivs(T, y, edot, p, chi, pr; d_ratio=d_ratio)[5]
    weak_active(pr) || return 0.0
    (0.0 < chi && chi < 1.0) || return 0.0
    tau, branch = _semquad_yield_stress_and_branch(p, y, chi, pr)
    (branch === :dp || branch === :tensile) || return 0.0
    dtau_dchi = if branch === :tensile
        -(1.0 - pr.weak_f) * pr.yield_tensile
    else
        tau_raw = semquad_yield_cohesion(y, pr) * cos(pr.yield_phi) +
                  p * semquad_yield_friction(y, pr)
        -(1.0 - pr.weak_f) * tau_raw
    end
    eta_v = pr.eta_soft > 0.0 ? _eta_raw_at(T, y, pr) : eta_at(T, y, pr)[1]
    ed = max(edot, pr.yield_eps_min)
    eta_pl = tau / (2.0 * ed)
    eta_pl < eta_v || return 0.0
    eta_b = _damper_blend(eta_v, eta_pl, pr)
    _, _, dclip = _clip_eta_with_deriv(min(eta_v, eta_b), pr)
    dclip == 0.0 && return 0.0
    damp_den = pr.yield_damper > 0.0 ? (1.0 + pr.yield_damper / eta_v) : 1.0
    d_raw = (dtau_dchi / (2.0 * ed)) / damp_den
    return dclip == 1.0 ? d_raw : d_raw * dclip
end

"""
    semquad_deta_dp_eps(T, y, edot, p, pr; d_ratio=1.0)

Strain-rate derivative of the visco-plastic viscosity, `d eta / d edot`.

In the plastic branch `eta_pl = tau_y(p)/(2 edot)` with `tau_y` independent of
the strain rate, so `d eta_pl / d edot = -eta_pl / edot` (strain-rate
weakening, negative).  For `eta_law = :composite`, includes both the viscous
dislocation/Peierls strain-rate derivative (when viscous or damped-plastic) and
the plastic branch derivative.  The derivative is zero when a strain-rate-
independent viscous branch wins, below `yield_eps_min` (plastic branch), and at
a hard `[eta_min, eta_max]` clip.  Units are the same nondimensional viscosity
units as `semquad_visco_plastic_eta`.

Note for the Newton: in the fully yielded limit (`eta_v >> eta_pl`) this
derivative is `-eta/edot`, which makes the geometric tangent
`Kgeo ~ sum w (deta/dedot)/edot T T'` exactly cancel the viscous stiffness
(`2 eta` vs `2 eta`), i.e. the perfectly plastic tangent is singular.  That is
a property of the yield-stress law, not of the implementation; the DP Newton
therefore offers `dp_tangent=:yielded_zero` (freeze the plastic branch) as
well as the full tangent.
"""
function semquad_deta_dp_eps(T::Float64, y::Float64, edot::Float64, p::Float64,
                              chi::Float64, pr::Params; d_ratio::Float64=1.0)
    pr.eta_law === :composite &&
        return _composite_vp_eta_and_derivs(T, y, edot, p, chi, pr; d_ratio=d_ratio)[3]
    edot <= pr.yield_eps_min && return 0.0
    eta_v = pr.eta_soft > 0.0 ? _eta_raw_at(T, y, pr) : eta_at(T, y, pr)[1]
    tau_y = semquad_yield_stress(p, y, chi, pr)
    eta_pl = tau_y / (2.0 * edot)
    eta_pl < eta_v || return 0.0
    eta_b = _damper_blend(eta_v, eta_pl, pr)
    _, _, dclip = _clip_eta_with_deriv(min(eta_v, eta_b), pr)
    dclip == 0.0 && return 0.0
    damp_den = pr.yield_damper > 0.0 ? (1.0 + pr.yield_damper / eta_v) : 1.0
    d_raw = (-eta_pl / edot) / damp_den
    return dclip == 1.0 ? d_raw : d_raw * dclip
end

semquad_deta_dp_eps(T::Float64, y::Float64, edot::Float64, p::Float64,
                    pr::Params; d_ratio::Float64=1.0) =
    semquad_deta_dp_eps(T, y, edot, p, 0.0, pr; d_ratio=d_ratio)

"""
    semquad_dp_deta_T(T, y, edot, p, chi, pr; d_ratio=1.0)   /   (T, y, edot, p, pr; d_ratio=1.0)

Temperature derivative of the visco-plastic viscosity, `d eta / d T`: the
viscous branch's temperature derivative when the viscous branch wins (or via
the Perzyna damper chain rule when `yield_damper > 0`), zero in the undamped
plastic branch (the yield stress does not depend on T), and zero at a hard clip.
"""
function semquad_dp_deta_T(T::Float64, y::Float64, edot::Float64, p::Float64,
                           chi::Float64, pr::Params; d_ratio::Float64=1.0)
    pr.eta_law === :composite &&
        return _composite_vp_eta_and_derivs(T, y, edot, p, chi, pr; d_ratio=d_ratio)[2]
    eta_v, clipped_v = pr.eta_soft > 0.0 ? (_eta_raw_at(T, y, pr), false) : eta_at(T, y, pr)
    tau_y = semquad_yield_stress(p, y, chi, pr)
    eta_pl = tau_y / (2.0 * max(edot, pr.yield_eps_min))
    # plastic branch wins
    if eta_pl < eta_v
        eta_b = _damper_blend(eta_v, eta_pl, pr)
        _, _, dclip = _clip_eta_with_deriv(min(eta_v, eta_b), pr)
        dclip == 0.0 && return 0.0
        # Overflow-free factored Perzyna damper chain rule (`V5-P1-12`):
        #   eta_b = (eta_d + eta_pl) * (eta_v / (eta_v + eta_d))
        #   d(eta_b)/dT = (eta_d + eta_pl) * (eta_d / s_vd) * (eta_v / s_vd) * d(ln eta_v)/dT
        # Avoids `eta_v^2` overflow and `(-Inf)/Inf = NaN` when `eta_v` is finite huge
        # while `d_v_T` overflows, and stays exact `0.0` at `eta_v = Inf` or hard clips.
        (pr.yield_damper > 0.0 && isfinite(eta_v) && eta_v > 0.0 && !clipped_v) || return 0.0
        eta_d = pr.yield_damper
        d_raw = if eta_v <= 1.0e150
            d_v_T = pr.eta_soft > 0.0 ? _deta_dT_raw_at(T, y, pr) : deta_dT_at(T, y, pr)
            if isfinite(d_v_T)
                D = 1.0 + eta_d / eta_v
                (eta_d + eta_pl) * eta_d * d_v_T / (eta_v^2 * D^2)
            else
                s_vd = eta_v + eta_d
                (eta_d + eta_pl) * (eta_d / s_vd) * (eta_v / s_vd) * _dlog_eta_dT_raw(T, y, pr)
            end
        else
            s_vd = eta_v + eta_d
            (eta_d + eta_pl) * (eta_d / s_vd) * (eta_v / s_vd) * _dlog_eta_dT_raw(T, y, pr)
        end
        return dclip == 1.0 ? d_raw : d_raw * dclip
    end
    _, _, dclip = _clip_eta_with_deriv(min(eta_v, eta_pl), pr)
    dclip == 0.0 && return 0.0
    d_raw = pr.eta_soft > 0.0 ? _deta_dT_raw_at(T, y, pr) : deta_dT_at(T, y, pr)
    return dclip == 1.0 ? d_raw : d_raw * dclip
end

semquad_dp_deta_T(T::Float64, y::Float64, edot::Float64, p::Float64,
                  pr::Params; d_ratio::Float64=1.0) =
    semquad_dp_deta_T(T, y, edot, p, 0.0, pr; d_ratio=d_ratio)

# The SPD stabilisation factor of the visco-plastic Jacobian: ASPECT's
# `Utilities::compute_spd_factor`, used by the variable-viscosity assembly.

"""
    spd_factor(eta, deta, edot, exx, ezz, exz, dxd, dzd, dexz; safety=0.9)

Port of ASPECT `Utilities::compute_spd_factor`: returns alpha in (0,1] that
scales the geometric Jacobian term so the effective viscous modulus stays SPD.
For the symmetric rank-2 tangent `0.5 * (a b' + b a')`, the minimum eigenvalue
is `0.5 * (a' b - ||a|| ||b||) = -0.5 * (1 - cos theta) * ||a|| ||b||`.
`deta` is d eta / d edot; `(exx,ezz,exz)` is the full strain rate,
`(dxd,dzd,dexz)` its deviator.
"""
function spd_factor(eta::Float64, deta::Float64, edot::Float64,
                    exx::Float64, ezz::Float64, exz::Float64,
                    dxd::Float64, dzd::Float64, dexz::Float64;
                    safety::Float64=0.9)
    (edot <= 1e-30 || abs(deta) <= 1e-30) && return 1.0
    ee = exx^2 + ezz^2 + 2.0 * exz^2
    dd = dxd^2 + dzd^2 + 2.0 * dexz^2
    (ee <= 1e-30 || dd <= 1e-30) && return 1.0
    bnorm = abs(deta) / edot * sqrt(dd)
    bdot = deta / edot * (dxd * exx + dzd * ezz + 2.0 * dexz * exz)
    norm_ab = sqrt(ee) * bnorm
    norm_ab <= 1e-30 && return 1.0
    one_minus = 1.0 - bdot / norm_ab
    denom = 0.5 * one_minus * norm_ab
    denom <= safety * 2.0 * eta && return 1.0
    return max(0.0, safety * (2.0 * eta) / denom)
end

# 3-D axisymmetric counterpart of `spd_factor` including the hoop component `ephi`.
function _spd_factor_3d(eta::Float64, deta::Float64, edot::Float64,
                        exx::Float64, ezz::Float64, ephi::Float64, exz::Float64,
                        dxd::Float64, dzd::Float64, dphi_d::Float64, dexz::Float64;
                        safety::Float64=0.9)
    (edot <= 1e-30 || abs(deta) <= 1e-30) && return 1.0
    ee = exx^2 + ezz^2 + ephi^2 + 2.0 * exz^2
    dd = dxd^2 + dzd^2 + dphi_d^2 + 2.0 * dexz^2
    (ee <= 1e-30 || dd <= 1e-30) && return 1.0
    bnorm = abs(deta) / edot * sqrt(dd)
    bdot = deta / edot * (dxd * exx + dzd * ezz + dphi_d * ephi + 2.0 * dexz * exz)
    norm_ab = sqrt(ee) * bnorm
    norm_ab <= 1e-30 && return 1.0
    one_minus = 1.0 - bdot / norm_ab
    denom = 0.5 * one_minus * norm_ab
    denom <= safety * 2.0 * eta && return 1.0
    return max(0.0, safety * (2.0 * eta) / denom)
end
