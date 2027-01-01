"""
    material_weights!(w, C_vals, nmat) -> w
    material_weights(C_vals, nmat) -> Vector{Float64}

Compute normalised non-negative lithology volume fractions from compositional
values `C_vals` (length `nC`) for `nmat` materials (`nmat == nC + 1` with
background `materials[1]`, or `nmat == nC` direct partition of unity).
"""
function material_weights!(w::AbstractVector{Float64},
                           C_vals::AbstractVector{Float64}, nmat::Int)
    nc = length(C_vals)
    if nmat == nc + 1
        s_c = 0.0
        @inbounds for m in 1:nc
            cm = clamp(C_vals[m], 0.0, 1.0)
            w[m + 1] = cm
            s_c += cm
        end
        w[1] = clamp(1.0 - s_c, 0.0, 1.0)
        tot = w[1] + s_c
        if tot > 0.0
            inv_tot = 1.0 / tot
            @inbounds for i in 1:nmat
                w[i] *= inv_tot
            end
        else
            w[1] = 1.0
        end
        return w
    elseif nmat == nc
        tot = 0.0
        @inbounds for m in 1:nc
            cm = clamp(C_vals[m], 0.0, 1.0)
            w[m] = cm
            tot += cm
        end
        if tot > 0.0
            inv_tot = 1.0 / tot
            @inbounds for m in 1:nc
                w[m] *= inv_tot
            end
        else
            w[1] = 1.0
        end
        return w
    else
        throw(ArgumentError("MaterialModel has $nmat materials, incompatible " *
                            "with $nc compositional fields (expected $nmat or $(nmat - 1))"))
    end
end

"""
    material_weights(C_vals, nmat) -> Vector{Float64}

Allocating variant of [`material_weights!`](@ref) returning a fresh vector of
normalised lithology volume fractions of length `nmat`.
"""
function material_weights(C_vals::AbstractVector{Float64}, nmat::Int)
    w = Vector{Float64}(undef, nmat)
    return material_weights!(w, C_vals, nmat)
end

"""
    material_average(vals, weights, rule::Symbol) -> Float64

Combine positive (or general, for `:arithmetic`) property values `vals` with
non-negative normalised `weights` using `:arithmetic`, `:harmonic`, or
`:geometric` averaging.
"""
function material_average(vals::AbstractVector{Float64},
                          weights::AbstractVector{Float64},
                          rule::Symbol)
    if rule === :arithmetic
        s = 0.0
        @inbounds for i in eachindex(vals)
            s += weights[i] * vals[i]
        end
        return s
    elseif rule === :harmonic
        s = 0.0
        @inbounds for i in eachindex(vals)
            wi = weights[i]
            wi == 0.0 && continue
            s += wi / vals[i]
        end
        return s > 0.0 ? 1.0 / s : 0.0
    elseif rule === :geometric
        s = 0.0
        @inbounds for i in eachindex(vals)
            wi = weights[i]
            wi == 0.0 && continue
            s += wi * log(vals[i])
        end
        return exp(s)
    else
        throw(ArgumentError("averaging rule must be :arithmetic, :harmonic " *
                            "or :geometric, got :$rule"))
    end
end

"""
    material_mix_eta(model::MaterialModel, weights, T, h, edot, p, chi=0.0;
                     d_ratio=1.0) -> Float64

Evaluate the averaged visco-plastic viscosity across all lithologies in
`model` for volume fractions `weights`.
"""
function material_mix_eta(model::MaterialModel,
                          weights::AbstractVector{Float64},
                          T::Float64, h::Float64, edot::Float64,
                          p::Float64, chi::Float64=0.0;
                          d_ratio::Float64=1.0)
    mats = model.materials
    rule = model.eta_averaging
    if rule === :arithmetic
        s = 0.0
        @inbounds for i in eachindex(mats)
            wi = weights[i]
            wi == 0.0 && continue
            s += wi * material_eta(mats[i], T, h, edot, p, chi; d_ratio=d_ratio)
        end
        return s
    elseif rule === :harmonic
        s = 0.0
        @inbounds for i in eachindex(mats)
            wi = weights[i]
            wi == 0.0 && continue
            s += wi / material_eta(mats[i], T, h, edot, p, chi; d_ratio=d_ratio)
        end
        return 1.0 / s
    else
        s = 0.0
        @inbounds for i in eachindex(mats)
            wi = weights[i]
            wi == 0.0 && continue
            s += wi * log(material_eta(mats[i], T, h, edot, p, chi; d_ratio=d_ratio))
        end
        return exp(s)
    end
end

# Exact analytical `(eta, dT, de, dp, dchi)` of `material_mix_eta` across
# `:arithmetic`, `:harmonic`, and `:geometric` averaging rules (`Stage V3`).
function _material_mix_eta_and_derivs(model::MaterialModel,
                                      weights::AbstractVector{Float64},
                                      T::Float64, h::Float64, edot::Float64,
                                      p::Float64, chi::Float64=0.0;
                                      d_ratio::Float64=1.0)
    mats = model.materials
    rule = model.eta_averaging
    if rule === :arithmetic
        s = 0.0; dT = 0.0; de = 0.0; dp = 0.0; dc = 0.0
        @inbounds for i in eachindex(mats)
            wi = weights[i]
            wi == 0.0 && continue
            ei, dTi, dei, dpi, dci = _material_eta_and_derivs(
                mats[i], T, h, edot, p, chi; d_ratio=d_ratio)
            s += wi * ei
            dT += wi * dTi
            de += wi * dei
            dp += wi * dpi
            dc += wi * dci
        end
        return s, dT, de, dp, dc
    elseif rule === :harmonic
        # Overflow- and Inf-safe running-minimum rescaling (`V5-P1-10`):
        #   1/eta = (1/e_ref) * sum w_i (e_ref/e_i),  d(eta) = (1/s_hat^2) * sum w_i (e_ref/e_i)^2 d(e_i)
        # Rigid/overflowed lithologies (`ei == Inf`) contribute zero fluidity
        # and zero derivative without forming `0 * Inf = NaN`.
        e_ref = 0.0
        s_hat = 0.0; dT_hat = 0.0; de_hat = 0.0; dp_hat = 0.0; dc_hat = 0.0
        @inbounds for i in eachindex(mats)
            wi = weights[i]
            wi == 0.0 && continue
            ei, dTi, dei, dpi, dci = _material_eta_and_derivs(
                mats[i], T, h, edot, p, chi; d_ratio=d_ratio)
            isnan(ei) && return NaN, NaN, NaN, NaN, NaN
            isfinite(ei) || continue
            ei <= 0.0 && return 0.0, 0.0, 0.0, 0.0, 0.0
            if e_ref == 0.0
                e_ref = ei
            elseif ei < e_ref
                f = ei / e_ref
                f2 = f * f
                s_hat *= f
                dT_hat = (f2 == 0.0 || dT_hat == 0.0) ? 0.0 : dT_hat * f2
                de_hat = (f2 == 0.0 || de_hat == 0.0) ? 0.0 : de_hat * f2
                dp_hat = (f2 == 0.0 || dp_hat == 0.0) ? 0.0 : dp_hat * f2
                dc_hat = (f2 == 0.0 || dc_hat == 0.0) ? 0.0 : dc_hat * f2
                e_ref = ei
            end
            r = e_ref / ei
            r2 = r * r
            c = wi * r2
            s_hat += wi * r
            if c != 0.0
                if isfinite(dTi)
                    dT_hat += c * dTi
                elseif mats[i].visc_pr.eta_law !== :composite &&
                       mats[i].visc_pr.eta_law !== :tosi
                    # Finite huge `ei` where `dTi = ei * dlog` overflowed:
                    # `c * dTi = wi * r * (e_ref * dlog)` stays finite!
                    dT_hat += wi * r * (e_ref * _dlog_eta_dT_raw(T, h, mats[i].visc_pr))
                end
                isfinite(dei) && (de_hat += c * dei)
                isfinite(dpi) && (dp_hat += c * dpi)
                isfinite(dci) && (dc_hat += c * dci)
            end
        end
        (e_ref == 0.0 || s_hat <= 0.0) && return Inf, 0.0, 0.0, 0.0, 0.0
        inv_s = 1.0 / s_hat
        eta = e_ref * inv_s
        inv_s2 = inv_s * inv_s
        return eta, inv_s2 * dT_hat, inv_s2 * de_hat, inv_s2 * dp_hat, inv_s2 * dc_hat
    else
        s = 0.0; dT = 0.0; de = 0.0; dp = 0.0; dc = 0.0
        @inbounds for i in eachindex(mats)
            wi = weights[i]
            wi == 0.0 && continue
            ei, dTi, dei, dpi, dci = _material_eta_and_derivs(
                mats[i], T, h, edot, p, chi; d_ratio=d_ratio)
            isnan(ei) && return NaN, NaN, NaN, NaN, NaN
            isfinite(ei) || return Inf, 0.0, 0.0, 0.0, 0.0
            ei <= 0.0 && return 0.0, 0.0, 0.0, 0.0, 0.0
            s += wi * log(ei)
            if isfinite(dTi)
                dT += wi * (dTi / ei)
            elseif mats[i].visc_pr.eta_law !== :composite &&
                   mats[i].visc_pr.eta_law !== :tosi
                dT += wi * _dlog_eta_dT_raw(T, h, mats[i].visc_pr)
            end
            isfinite(dei) && (de += wi * (dei / ei))
            isfinite(dpi) && (dp += wi * (dpi / ei))
            isfinite(dci) && (dc += wi * (dci / ei))
        end
        eta = exp(s)
        isfinite(eta) || return Inf, 0.0, 0.0, 0.0, 0.0
        return eta, eta * dT, eta * de, eta * dp, eta * dc
    end
end

# Purely viscous averaged viscosity (without Drucker-Prager plasticity), used by
# true VEP trial-stress return mapping (Stage W2).
function _material_mix_viscous_eta(model::MaterialModel,
                                   weights::AbstractVector{Float64},
                                   T::Float64, h::Float64, edot::Float64;
                                   d_ratio::Float64=1.0)
    mats = model.materials
    rule = model.eta_averaging
    if rule === :arithmetic
        s = 0.0
        @inbounds for i in eachindex(mats)
            wi = weights[i]
            wi == 0.0 && continue
            s += wi * _clip_spec_eta(_spec_viscous_eta(T, h, edot, mats[i]; d_ratio=d_ratio), mats[i])
        end
        return s
    elseif rule === :harmonic
        s = 0.0
        @inbounds for i in eachindex(mats)
            wi = weights[i]
            wi == 0.0 && continue
            s += wi / _clip_spec_eta(_spec_viscous_eta(T, h, edot, mats[i]; d_ratio=d_ratio), mats[i])
        end
        return 1.0 / s
    else
        s = 0.0
        @inbounds for i in eachindex(mats)
            wi = weights[i]
            wi == 0.0 && continue
            s += wi * log(_clip_spec_eta(_spec_viscous_eta(T, h, edot, mats[i]; d_ratio=d_ratio), mats[i]))
        end
        return exp(s)
    end
end

# Averaged yield stress and plastic damper across active yielding lithologies
# (for MaterialModel + VEP return mapping).
function _material_mix_yield_stress(model::MaterialModel,
                                    weights::AbstractVector{Float64},
                                    p::Float64, h::Float64, chi::Float64)
    mats = model.materials
    s_y = 0.0
    s_d = 0.0
    w_y = 0.0
    w_tot = 0.0
    @inbounds for i in eachindex(mats)
        wi = weights[i]
        wi == 0.0 && continue
        w_tot += wi
        if _spec_yield_active(mats[i])
            tyi = _spec_yield_stress(p, h, chi, mats[i])
            w_y += wi
            s_d += wi * mats[i].yield_damper
            s_y += wi * tyi
        end
    end
    w_y <= 0.0 && return (Inf, 0.0)
    damper = w_tot > 0.0 ? (s_d / w_tot) : 0.0
    # When active yielding phases collapse to zero strength (e.g. tensile cutoff)
    # while remaining a strict minority (`w_y < 0.5 * w_tot`), the intact
    # non-yielding matrix still supports the stress (`tau_y = Inf`), preventing
    # trace tensile-cutoff fractions from collapsing viscosity to zero.
    if s_y <= 0.0 && w_y < 0.5 * w_tot
        return (Inf, damper)
    end
    # Yield stress uses monotone arithmetic mixing across active yielding
    # phases scaled by `1 / w_y` (hard-limit `tau_y = Inf` for non-yielding
    # phases): continuous and monotone in both `weights` and `p`, preventing
    # trace tensile-cutoff fractions from collapsing intact rock strength to 0.
    tau_eff = s_y / (w_y * w_y)
    return (tau_eff, damper)
end

"""
    material_mix_k(model::MaterialModel, weights) -> Float64

Evaluate the averaged thermal conductivity `k` across `model` for volume
fractions `weights`.
"""
function material_mix_k(model::MaterialModel, weights::AbstractVector{Float64})
    mats = model.materials
    rule = model.k_averaging
    if rule === :arithmetic
        s = 0.0
        @inbounds for i in eachindex(mats)
            s += weights[i] * mats[i].k
        end
        return s
    elseif rule === :harmonic
        s = 0.0
        @inbounds for i in eachindex(mats)
            wi = weights[i]
            wi == 0.0 && continue
            s += wi / mats[i].k
        end
        return 1.0 / s
    else
        s = 0.0
        @inbounds for i in eachindex(mats)
            wi = weights[i]
            wi == 0.0 && continue
            s += wi * log(mats[i].k)
        end
        return exp(s)
    end
end

"""
    material_mix_H(model::MaterialModel, weights) -> Float64

Evaluate the averaged radiogenic internal heating rate `H` across `model`.
"""
function material_mix_H(model::MaterialModel, weights::AbstractVector{Float64})
    mats = model.materials
    rule = model.H_averaging
    if rule === :arithmetic
        s = 0.0
        @inbounds for i in eachindex(mats)
            s += weights[i] * mats[i].H
        end
        return s
    elseif rule === :harmonic
        s = 0.0
        @inbounds for i in eachindex(mats)
            wi = weights[i]
            wi == 0.0 && continue
            vi = mats[i].H
            vi < 0.0 && throw(ArgumentError("material_mix_H(:harmonic) requires non-negative H"))
            vi == 0.0 && return 0.0
            s += wi / vi
        end
        return s > 0.0 ? 1.0 / s : 0.0
    else
        s = 0.0
        @inbounds for i in eachindex(mats)
            wi = weights[i]
            wi == 0.0 && continue
            vi = mats[i].H
            vi < 0.0 && throw(ArgumentError("material_mix_H(:geometric) requires non-negative H"))
            vi == 0.0 && return 0.0
            s += wi * log(vi)
        end
        return exp(s)
    end
end

"""
    material_mix_B(model::MaterialModel, weights) -> Float64

Evaluate the averaged compositional buoyancy ratio `B` across `model`.
"""
function material_mix_B(model::MaterialModel, weights::AbstractVector{Float64})
    mats = model.materials
    rule = model.B_averaging
    if rule === :arithmetic
        s = 0.0
        @inbounds for i in eachindex(mats)
            s += weights[i] * mats[i].B
        end
        return s
    elseif rule === :harmonic
        s = 0.0
        @inbounds for i in eachindex(mats)
            wi = weights[i]
            wi == 0.0 && continue
            vi = mats[i].B
            vi < 0.0 && throw(ArgumentError("material_mix_B(:harmonic) requires non-negative B"))
            vi == 0.0 && return 0.0
            s += wi / vi
        end
        return s > 0.0 ? 1.0 / s : 0.0
    else
        s = 0.0
        @inbounds for i in eachindex(mats)
            wi = weights[i]
            wi == 0.0 && continue
            vi = mats[i].B
            vi < 0.0 && throw(ArgumentError("material_mix_B(:geometric) requires non-negative B"))
            vi == 0.0 && return 0.0
            s += wi * log(vi)
        end
        return exp(s)
    end
end

"""
    material_mix_G(model::MaterialModel, weights) -> Float64

Evaluate the averaged Maxwell shear modulus `G` across `model`.  Lithologies
with `G == 0` are purely viscous (rigid elastic spring, compliance `1/G = 0`):
when all active lithologies have `G == 0`, returns `0.0`; otherwise blends the
elastic compliances (`G_eff = G_active / w_el`, where `w_el` is the total
elastic volume fraction), so `G_eff -> +Inf` continuously as `w_el -> 0+`
(smooth Maxwell recovery of the purely viscous limit without an artificial soft
lubricating layer).  Subnormal `w_el` overflowing `G_eff` to `Inf` maps cleanly
to the purely viscous sentinel `0.0`.
"""
function material_mix_G(model::MaterialModel, weights::AbstractVector{Float64})
    mats = model.materials
    rule = model.G_averaging
    w_el = 0.0
    @inbounds for i in eachindex(mats)
        if mats[i].shear_modulus > 0.0
            w_el += weights[i]
        end
    end
    w_el <= 0.0 && return 0.0
    G_eff = if rule === :arithmetic
        s = 0.0
        @inbounds for i in eachindex(mats)
            wi = weights[i]
            Gi = mats[i].shear_modulus
            (wi > 0.0 && Gi > 0.0) || continue
            s += wi * Gi
        end
        s / (w_el * w_el)
    elseif rule === :harmonic
        s = 0.0
        @inbounds for i in eachindex(mats)
            wi = weights[i]
            Gi = mats[i].shear_modulus
            (wi > 0.0 && Gi > 0.0) || continue
            s += wi / Gi
        end
        1.0 / s
    else
        s = 0.0
        @inbounds for i in eachindex(mats)
            wi = weights[i]
            Gi = mats[i].shear_modulus
            (wi > 0.0 && Gi > 0.0) || continue
            s += (wi / w_el) * log(Gi)
        end
        exp(s) / w_el
    end
    return isfinite(G_eff) ? G_eff : 0.0
end

# Predicates for MaterialModel driver wiring
_model_has_var_k(m::MaterialModel) = any(s -> s.k != 1.0, m.materials)
_model_has_var_H(m::MaterialModel) = any(s -> s.H != 0.0, m.materials)
_model_has_G(m::MaterialModel) = any(s -> s.shear_modulus > 0.0, m.materials)
_model_has_B(m::MaterialModel) = any(s -> s.B != 0.0, m.materials)
_model_has_yield(m::MaterialModel) = any(_spec_yield_active, m.materials)
_model_has_weak(m::MaterialModel) = any(_spec_weak_active, m.materials)
_model_has_table(m::MaterialModel) = !isempty(m.materials) && m.materials[1].table !== nothing

"""
    material_mix_thermo(model::MaterialModel, weights, T_K, P_Pa;
                        interp=model.table_interp,
                        latent=model.table_latent) -> NamedTuple

Evaluate volume-/mass-averaged SI thermodynamic properties across all lithology
[`ThermoTable`](@ref)s in `model` at temperature `T_K` [K] and pressure `P_Pa`
[Pa] for volume fractions `weights`:

- `rho = sum_i w_i * rho_i` (volume-fraction arithmetic density, kg/m^3),
- `drho_dT = sum_i w_i * (drho_i / dT)_P`, `drho_dP = sum_i w_i * (drho_i / dP)_T`,
- `rho_cp = sum_i w_i * rho_i * cp_i` and `cp = rho_cp / rho` (mass-weighted
  specific heat capacity, J/(kg K)),
- `alpha_tab = sum_i w_i * alpha_i`, `alpha_eff = -drho_dT / rho` (Maxwell
  effective expansivity incorporating equilibrium phase-transition latent heat),
  and `alpha = latent ? alpha_eff : alpha_tab`,
- `vp`, `vs` (volume-fraction averaged seismic wavespeeds, `NaN` if any active
  lithology omits seismic columns).
"""
function material_mix_thermo(model::MaterialModel,
                             weights::AbstractVector{Float64},
                             T_K::Real, P_Pa::Real;
                             interp::Symbol=model.table_interp,
                             latent::Bool=model.table_latent)
    _model_has_table(model) ||
        throw(ArgumentError("material_mix_thermo requires ThermoTable(s) on MaterialModel"))
    mats = model.materials
    length(weights) == length(mats) ||
        throw(ArgumentError("material_mix_thermo: weights length ($(length(weights))) != nmat ($(length(mats)))"))
    Tk = Float64(T_K)
    Pp = Float64(P_Pa)
    rho = 0.0
    rho_cp = 0.0
    alpha_tab = 0.0
    drho_dT = 0.0
    drho_dP = 0.0
    vp = 0.0
    vs = 0.0
    has_vp = true
    has_vs = true
    @inbounds for i in eachindex(mats)
        wi = weights[i]
        wi == 0.0 && continue
        ev = thermo_eval(mats[i].table::ThermoTable, Tk, Pp; interp=interp)
        rho += wi * ev.rho
        rho_cp += wi * ev.rho * ev.cp
        alpha_tab += wi * ev.alpha
        drho_dT += wi * ev.drho_dT
        drho_dP += wi * ev.drho_dP
        if has_vp
            if isnan(ev.vp)
                has_vp = false
                vp = NaN
            else
                vp += wi * ev.vp
            end
        end
        if has_vs
            if isnan(ev.vs)
                has_vs = false
                vs = NaN
            else
                vs += wi * ev.vs
            end
        end
    end
    cp = rho_cp / rho
    alpha_eff = -drho_dT / rho
    alpha = latent ? alpha_eff : alpha_tab
    return (rho=rho, alpha=alpha, alpha_tab=alpha_tab, alpha_eff=alpha_eff,
            cp=cp, rho_cp=rho_cp, vp=vp, vs=vs,
            drho_dT=drho_dT, drho_dP=drho_dP)
end

# Convert dimensionless `(T_nd, h)` into SI `(T_K, P_Pa)` consistent with
# `SemRefState(; eos=:table, ...)` and `semquad_seismic_velocities`.
@inline function _mm_thermo_TP(pr::Params, model::MaterialModel,
                               T_nd::Float64, h::Float64)
    sc = model.scale::MantleScales
    rs = pr.refstate
    h_c = clamp(h, 0.0, 1.0)
    T_K = if model.table_Tsurf_K !== nothing
        Ts_nd_K = (rs !== nothing && rs.Tsurf > 0.0) ? rs.Tsurf * sc.dT : 0.0
        model.table_Tsurf_K + (T_nd * sc.dT - Ts_nd_K)
    elseif rs !== nothing && rs.Tsurf > 0.0
        T_nd * sc.dT
    else
        sc.T_surf + T_nd * sc.dT
    end
    P_scale = sc.rho0 * sc.g * sc.D
    P_hyd = rs === nothing ? (1.0 - h_c) * P_scale :
            semquad_P_hydro(rs, h_c) * P_scale
    P_Pa = max(model.table_Psurf_Pa + P_hyd, 0.0)
    return T_K, P_Pa
end

# Reference 1-D density [kg/m^3] subtracted from `rho_mix(T, P, C)` in the
# buoyancy force so `theta = 0`, background composition is strictly hydrostatic.
@inline function _mm_thermo_ref_rho(pr::Params, g, model::MaterialModel,
                                    x::Float64, y::Float64,
                                    h::Float64, P_Pa::Float64)
    sc = model.scale::MantleScales
    rs = pr.refstate
    if rs !== nothing
        return semquad_rho(rs, clamp(h, 0.0, 1.0)) * sc.rho0
    end
    Tbar_nd = g === nothing ? semquad_base_T(pr, h) : semquad_base_T(pr, g, x, y)
    Tsurf = model.table_Tsurf_K === nothing ? sc.T_surf : model.table_Tsurf_K
    Tbar_K = Tsurf + Tbar_nd * sc.dT
    return thermo_eval(model.materials[1].table::ThermoTable, Tbar_K, P_Pa;
                       interp=model.table_interp).rho
end
