"""Apply the viscosity bounds (hard or smooth floor, hard ceiling) and return `(eta, clipped, dclip)`."""
@inline function _clip_eta_with_deriv(eta::Float64, pr::Params)
    clipped = false
    dclip = 1.0
    if isfinite(pr.eta_min)
        if pr.eta_soft > 0.0
            # Exact overflow-free softplus smooth floor:
            #   eta_s(raw) = eta_min + s * log(1 + exp((raw - eta_min) / s))
            #   d(eta_s)/d(raw) = sigmoid((raw - eta_min) / s)
            s = pr.eta_soft
            t = (eta - pr.eta_min) / s
            if t >= 0.0
                em = exp(-t)
                eta = eta + s * log1p(em)
                dclip = 1.0 / (1.0 + em)
            else
                ep = exp(t)
                eta = pr.eta_min + s * log1p(ep)
                dclip = ep / (1.0 + ep)
                clipped = true
            end
        elseif eta < pr.eta_min
            eta = pr.eta_min
            clipped = true
            dclip = 0.0
        end
    end
    if isfinite(pr.eta_max) && (eta > pr.eta_max || (pr.eta_soft > 0.0 && pr.eta_min == pr.eta_max))
        eta = pr.eta_max
        clipped = true
        dclip = 0.0
    end
    return eta, clipped, dclip
end

"""Apply the viscosity bounds (hard or smooth floor, hard ceiling)."""
@inline function _clip_eta(eta::Float64, pr::Params)
    e, c, _ = _clip_eta_with_deriv(eta, pr)
    return e, c
end

"""
    eta_of_T(T::Float64, pr::Params) -> (eta::Float64, clipped::Bool)

Return temperature-only viscosity `eta(T)` and whether a clamp bound clipped it.
Deprecated in 0.2.x; prefer [`eta_at`](@ref)`(T, z, pr)` which supports all
depth-dependent viscosity laws (`:expTz`, `:arrhenius`, `:composite`).
"""
@inline function eta_of_T(T::Float64, pr::Params)
    pr.eta_law === :expTz &&
        throw(ArgumentError("eta_law=:expTz depends on z; use eta_at(T, z, pr)"))
    eta = if pr.eta_law === :expT
        exp(-log(pr.deta_T) * T)
    else
        pr.eta_const
    end
    return _clip_eta(eta, pr)
end

"""
    eta_at(T, z, pr)

Viscosity at temperature `T` and height `z` (z = 0 bottom, 1 top).

`:expTz` is the joint temperature/depth exponential law of ASPECT's
`nondimensional` material model (source/material_model/nondimensional.cc:73-75):

    eta = (compressible ? Di : 1)/Ra * exp(-b*(T - T_ad) + c*depth)

For the Boussinesq benchmark runs `T_ad = 0`, `depth = 1 - z`, and the
`1/Ra` prefactor is absorbed by our body-force scaling (Ra multiplies the
buoyancy, viscosity is O(1)); this is the same nondimensionalisation that
reproduces Blankenbach 2a with `:expT`.  `eta_b` and `eta_c` are ASPECT's
"Viscosity temperature prefactor" and "Viscosity depth prefactor" verbatim
(2b: b = ln(16384), c = ln(64), from benchmarks/blankenbach/base_case2b.prm).

Only the Taylor-Hood assembly calls `eta_at`; the experimental psi/RT velocity
spaces and the potential projection still call `eta_of_T`, which rejects
`:expTz` because it has no z.
"""
@inline function eta_at(T::Float64, z::Float64, pr::Params)
    pr.eta_law === :tosi &&
        throw(ArgumentError("eta_law=:tosi depends on the strain rate; use " *
                            "semquad_eta_tosi / the rheology path instead"))
    pr.eta_law === :composite &&
        throw(ArgumentError("eta_law=:composite depends on the strain rate; " *
                            "use eta_composite_at(T, edot, z, pr)"))
    if pr.eta_law === :expTz
        return _clip_eta(exp(-pr.eta_b * T + pr.eta_c * (1.0 - z)), pr)
    end
    if pr.eta_law === :arrhenius
        # Nondimensional Arrhenius law, normalised to eta(T=1)=1:
        #   eta = exp( E/(T + T0) - E/(1 + T0) )
        # T is the absolute temperature in [0,1] (T=1 bottom, T=0 top), T0 > 0
        # is the dimensionless surface offset.  As E -> 0 this tends to 1.
        return _clip_eta(exp(pr.eta_E * (1.0 / (T + pr.eta_T0) -
                                         1.0 / (1.0 + pr.eta_T0))), pr)
    end
    return eta_of_T(T, pr)
end

"""
    deta_dT_at(T, z, pr)

Derivative `d eta / d T` of the temperature-dependent viscosity laws, used by
the analytic tangent-linear Newton map (`driver/step_newton.jl`) and discrete
adjoint.  At a hard clamp (`eta_soft == 0`) or upper ceiling (`eta_max`), the
derivative is returned as zero; when the smooth floor (`eta_soft > 0`) is
active and below `eta_max`, the exact chain-rule factor
`sigmoid((raw - eta_min) / eta_soft)` is applied.  `:tosi` is rejected because
its viscosity also depends on the strain rate.
"""
@inline function deta_dT_at(T::Float64, z::Float64, pr::Params)
    pr.eta_law === :tosi &&
        throw(ArgumentError("deta_dT_at does not support eta_law=:tosi; its " *
                            "viscosity also depends on the strain rate"))
    pr.eta_law === :composite &&
        throw(ArgumentError("deta_dT_at does not support eta_law=:composite; " *
                            "use deta_composite_at(T, edot, z, pr)"))
    if pr.eta_law === :expTz
        raw = exp(-pr.eta_b * T + pr.eta_c * (1.0 - z))
        isfinite(raw) || return 0.0
        _, _, dclip = _clip_eta_with_deriv(raw, pr)
        dclip == 0.0 && return 0.0
        d_raw = -pr.eta_b * raw
        return dclip == 1.0 ? d_raw : d_raw * dclip
    elseif pr.eta_law === :arrhenius
        raw = exp(pr.eta_E * (1.0 / (T + pr.eta_T0) -
                              1.0 / (1.0 + pr.eta_T0)))
        isfinite(raw) || return 0.0
        _, _, dclip = _clip_eta_with_deriv(raw, pr)
        dclip == 0.0 && return 0.0
        d_raw = raw * (-pr.eta_E / (T + pr.eta_T0)^2)
        return dclip == 1.0 ? d_raw : d_raw * dclip
    elseif pr.eta_law === :expT
        raw = exp(-log(pr.deta_T) * T)
        isfinite(raw) || return 0.0
        _, _, dclip = _clip_eta_with_deriv(raw, pr)
        dclip == 0.0 && return 0.0
        d_raw = -log(pr.deta_T) * raw
        return dclip == 1.0 ? d_raw : d_raw * dclip
    end
    return 0.0
end

# Exact overflow-free logarithmic temperature derivative d(ln eta_raw)/dT (`V5-P1-10`, `V5-P1-12`).
@inline function _dlog_eta_dT_raw(T::Float64, z::Float64, pr::Params)::Float64
    if pr.eta_law === :expTz
        return -pr.eta_b
    elseif pr.eta_law === :arrhenius
        return -pr.eta_E / (T + pr.eta_T0)^2
    elseif pr.eta_law === :expT
        return -log(pr.deta_T)
    end
    return 0.0
end

# Internal unclipped viscous law & temperature derivative used by the visco-plastic
# branch when `eta_soft > 0` so the smooth softplus floor is applied ONCE (`V4-P1-05`).
@inline function _eta_raw_at(T::Float64, z::Float64, pr::Params)::Float64
    if pr.eta_law === :expTz
        return exp(-pr.eta_b * T + pr.eta_c * (1.0 - z))
    elseif pr.eta_law === :arrhenius
        return exp(pr.eta_E * (1.0 / (T + pr.eta_T0) - 1.0 / (1.0 + pr.eta_T0)))
    elseif pr.eta_law === :expT
        return exp(-log(pr.deta_T) * T)
    end
    return pr.eta_const
end

@inline function _deta_dT_raw_at(T::Float64, z::Float64, pr::Params)::Float64
    if pr.eta_law === :expTz
        return -pr.eta_b * exp(-pr.eta_b * T + pr.eta_c * (1.0 - z))
    elseif pr.eta_law === :arrhenius
        raw = exp(pr.eta_E * (1.0 / (T + pr.eta_T0) - 1.0 / (1.0 + pr.eta_T0)))
        return isfinite(raw) ? raw * (-pr.eta_E / (T + pr.eta_T0)^2) : 0.0
    elseif pr.eta_law === :expT
        return -log(pr.deta_T) * exp(-log(pr.deta_T) * T)
    end
    return 0.0
end
