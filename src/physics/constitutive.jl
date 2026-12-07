"""Apply the viscosity bounds (hard or smooth floor, hard ceiling)."""
@inline function _clip_eta(eta::Float64, pr::Params)
    clipped = false
    if isfinite(pr.eta_min)
        if pr.eta_soft > 0.0
            # smooth floor: eta_min + w*log(1+exp((eta-eta_min)/w))
            t = (eta - pr.eta_min) / pr.eta_soft
            eta = pr.eta_min + pr.eta_soft * log1p(exp(min(t, 50.0)))
            clipped = t < 0.0
        elseif eta < pr.eta_min
            eta = pr.eta_min
            clipped = true
        end
    end
    if isfinite(pr.eta_max) && eta > pr.eta_max
        eta = pr.eta_max
        clipped = true
    end
    return eta, clipped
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
the analytic tangent-linear Newton map (`driver/step_newton.jl`).  The hard/smooth
viscosity bounds are not differentiated: at a bound the derivative is returned
as zero, which is the correct one-sided value for a hard clamp (and a deliberate
approximation for the smooth floor).  `:tosi` is rejected because its viscosity
also depends on the strain rate.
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
        eta, clipped = _clip_eta(raw, pr)
        clipped && return 0.0
        return -pr.eta_b * eta
    elseif pr.eta_law === :arrhenius
        raw = exp(pr.eta_E * (1.0 / (T + pr.eta_T0) -
                              1.0 / (1.0 + pr.eta_T0)))
        eta, clipped = _clip_eta(raw, pr)
        clipped && return 0.0
        return eta * (-pr.eta_E / (T + pr.eta_T0)^2)
    elseif pr.eta_law === :expT
        raw = exp(-log(pr.deta_T) * T)
        eta, clipped = _clip_eta(raw, pr)
        clipped && return 0.0
        return -log(pr.deta_T) * eta
    end
    return 0.0
end
