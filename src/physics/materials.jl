# Multi-lithology independent material model (Stage V2).
#
# Reference formulations:
#   - ASPECT `visco plastic` and `multicomponent` material models: per-lithology
#     independent creep laws (diffusion/dislocation composite, Arrhenius,
#     Frank-Kamenetskii), Drucker-Prager plasticity with strain weakening,
#     shear modulus G, thermal conductivity k, radiogenic heating H, and
#     compositional buoyancy B, combined via arithmetic, harmonic, or geometric
#     volume-fraction averaging.

"""
    MaterialSpec(; name="mantle", eta_law=:const, ..., yield_c=Inf, ...,
                   shear_modulus=0.0, k=1.0, H=0.0, B=0.0)

Independent physical and rheological specification for a single rock lithology
or compositional unit (e.g. background mantle, oceanic crust, continental
lithosphere, LLSVP pile).

Each `MaterialSpec` carries its own:
- **Viscous creep law**: `eta_law` (`:const`, `:expT`, `:expTz`, `:arrhenius`,
  `:composite`), with all corresponding law parameters and `[eta_min, eta_max]`
  bounds (`eta_soft` smooth-floor width).
- **Plastic yielding & strain weakening**: `yield_c`, `yield_phi`,
  `yield_taumax`, `yield_eps_min`, `yield_damper`, `yield_c_grad`,
  `yield_mu_grad`, `weak_f`, `weak_eps_ref`, `weak_heal_time`, `weak_mode`.
  Unlike legacy single-`Params` cards, `MaterialSpec` permits combining
  `eta_law = :composite` with Drucker-Prager yielding directly.
- **Elasticity**: `shear_modulus >= 0` (`0.0` = purely viscous lithology).
- **Thermal & compositional properties**: thermal conductivity `k > 0`,
  radiogenic heating rate `H`, compositional buoyancy ratio `B`
  (`B > 0` denser than reference), and optional 2-D `(T, P)` thermodynamic
  lookup table `table::Union{Nothing,ThermoTable}` (Perple_X / HeFESTo /
  BurnMan) for full quadrature-point multi-lithology equation-of-state driving.
"""
struct MaterialSpec
    name::String
    visc_pr::Params
    eta_min::Float64
    eta_max::Float64
    eta_soft::Float64
    yield_c::Float64
    yield_phi::Float64
    yield_taumax::Float64
    yield_eps_min::Float64
    yield_damper::Float64
    yield_c_grad::Float64
    yield_mu_grad::Float64
    weak_f::Float64
    weak_eps_ref::Float64
    weak_heal_time::Float64
    weak_mode::Symbol
    shear_modulus::Float64
    k::Float64
    H::Float64
    B::Float64
    table::Union{Nothing,ThermoTable}
end

# Legacy 20-argument positional constructor (table = nothing)
MaterialSpec(name::String, visc_pr::Params, eta_min::Float64, eta_max::Float64,
             eta_soft::Float64, yield_c::Float64, yield_phi::Float64,
             yield_taumax::Float64, yield_eps_min::Float64, yield_damper::Float64,
             yield_c_grad::Float64, yield_mu_grad::Float64, weak_f::Float64,
             weak_eps_ref::Float64, weak_heal_time::Float64, weak_mode::Symbol,
             shear_modulus::Float64, k::Float64, H::Float64, B::Float64) =
    MaterialSpec(name, visc_pr, eta_min, eta_max, eta_soft, yield_c, yield_phi,
                 yield_taumax, yield_eps_min, yield_damper, yield_c_grad,
                 yield_mu_grad, weak_f, weak_eps_ref, weak_heal_time, weak_mode,
                 shear_modulus, k, H, B, nothing)

function MaterialSpec(; name::AbstractString="mantle",
                      eta_law::Symbol=:const,
                      eta_const::Real=1.0,
                      deta_T::Real=1.0,
                      eta_b::Real=0.0, eta_c::Real=0.0,
                      eta_E::Real=0.0, eta_T0::Real=0.0,
                      comp_Ad::Real=0.0, comp_Ed::Real=0.0, comp_Vd::Real=0.0,
                      comp_As::Real=0.0, comp_Es::Real=0.0, comp_Vs::Real=0.0,
                      comp_n::Real=3.0, comp_Tcut::Real=0.0,
                      comp_eps_min::Real=1.0e-12, comp_rule::Symbol=:isostress,
                      peierls_A::Real=0.0, peierls_E::Real=0.0, peierls_V::Real=0.0,
                      peierls_sigma::Real=1.0, peierls_p::Real=0.5,
                      peierls_q::Real=1.0, peierls_n::Real=2.0,
                      grain_m::Real=0.0,
                      eta_min::Real=-Inf, eta_max::Real=Inf, eta_soft::Real=0.0,
                      yield_c::Real=Inf, yield_phi::Real=0.0,
                      yield_taumax::Real=Inf, yield_eps_min::Real=1.0e-30,
                      yield_damper::Real=0.0,
                      yield_c_grad::Real=0.0, yield_mu_grad::Real=0.0,
                      weak_f::Real=1.0, weak_eps_ref::Real=0.0,
                      weak_heal_time::Real=Inf, weak_mode::Symbol=:rate,
                      shear_modulus::Real=0.0,
                      k::Real=1.0, H::Real=0.0, B::Real=0.0,
                      table::Union{Nothing,ThermoTable}=nothing)
    eta_law in (:const, :expT, :expTz, :arrhenius, :composite) ||
        throw(ArgumentError("MaterialSpec eta_law must be :const, :expT, " *
                            ":expTz, :arrhenius or :composite, got :$eta_law"))
    (isfinite(k) && k > 0.0) ||
        throw(ArgumentError("MaterialSpec k must be finite and > 0, got $k"))
    isfinite(H) ||
        throw(ArgumentError("MaterialSpec H must be finite, got $H"))
    isfinite(B) ||
        throw(ArgumentError("MaterialSpec B must be finite, got $B"))
    (isfinite(shear_modulus) && shear_modulus >= 0.0) ||
        throw(ArgumentError("MaterialSpec shear_modulus must be >= 0, got $shear_modulus"))
    (yield_c > 0.0 || yield_c == Inf) ||
        throw(ArgumentError("MaterialSpec yield_c must be > 0 or Inf, got $yield_c"))
    (0.0 <= yield_phi < 0.5 * pi) ||
        throw(ArgumentError("MaterialSpec yield_phi must be in [0, pi/2), got $yield_phi"))
    (yield_taumax > 0.0 || yield_taumax == Inf) ||
        throw(ArgumentError("MaterialSpec yield_taumax must be > 0 or Inf, got $yield_taumax"))
    yield_eps_min > 0.0 ||
        throw(ArgumentError("MaterialSpec yield_eps_min must be > 0, got $yield_eps_min"))
    (isfinite(yield_damper) && yield_damper >= 0.0) ||
        throw(ArgumentError("MaterialSpec yield_damper must be >= 0, got $yield_damper"))
    (0.0 <= weak_f <= 1.0) ||
        throw(ArgumentError("MaterialSpec weak_f must be in [0, 1], got $weak_f"))
    (isfinite(weak_eps_ref) && weak_eps_ref >= 0.0) ||
        throw(ArgumentError("MaterialSpec weak_eps_ref must be >= 0, got $weak_eps_ref"))
    (weak_heal_time > 0.0) ||
        throw(ArgumentError("MaterialSpec weak_heal_time must be > 0 or Inf, got $weak_heal_time"))
    weak_mode in (:rate, :linear) ||
        throw(ArgumentError("MaterialSpec weak_mode must be :rate or :linear, got :$weak_mode"))
    if isfinite(yield_c) || isfinite(yield_taumax)
        isfinite(eta_min) ||
            throw(ArgumentError("MaterialSpec with yielding requires a finite eta_min"))
    end
    # Store unclipped viscous law parameters in `visc_pr` (without yield so
    # `:composite` + Drucker-Prager yielding works seamlessly).
    vpr = Params(Ra=1.0, H=0.0, eta_law=eta_law,
                 eta_const=eta_const, deta_T=deta_T,
                 eta_b=eta_b, eta_c=eta_c, eta_E=eta_E, eta_T0=eta_T0,
                 comp_Ad=comp_Ad, comp_Ed=comp_Ed, comp_Vd=comp_Vd,
                 comp_As=comp_As, comp_Es=comp_Es, comp_Vs=comp_Vs,
                 comp_n=comp_n, comp_Tcut=comp_Tcut, comp_eps_min=comp_eps_min,
                 comp_rule=comp_rule,
                 peierls_A=peierls_A, peierls_E=peierls_E, peierls_V=peierls_V,
                 peierls_sigma=peierls_sigma, peierls_p=peierls_p,
                 peierls_q=peierls_q, peierls_n=peierls_n,
                 grain_m=grain_m,
                 eta_min=-Inf, eta_max=Inf, eta_soft=0.0)
    return MaterialSpec(String(name), vpr,
                        Float64(eta_min), Float64(eta_max), Float64(eta_soft),
                        Float64(yield_c), Float64(yield_phi),
                        Float64(yield_taumax), Float64(yield_eps_min),
                        Float64(yield_damper), Float64(yield_c_grad),
                        Float64(yield_mu_grad), Float64(weak_f),
                        Float64(weak_eps_ref), Float64(weak_heal_time),
                        weak_mode, Float64(shear_modulus),
                        Float64(k), Float64(H), Float64(B), table)
end

"""
    MaterialModel(materials; eta_averaging=:geometric, k_averaging=:harmonic,
                  G_averaging=:harmonic, H_averaging=:arithmetic,
                  B_averaging=:arithmetic, scale=nothing,
                  table_interp=:bilinear, table_Psurf_Pa=0.0,
                  table_Tsurf_K=nothing, table_latent=false)

Multi-lithology composite material model coupling a vector of
[`MaterialSpec`](@ref) entries to compositional fields (from a
[`TracerSwarm`](@ref) or Eulerian composition fields).

Convention (matching ASPECT's `visco plastic` / `multicomponent` models):
- With `M = nfields + 1` materials, `materials[1]` is the background mantle
  with volume fraction `w_1 = clamp(1 - sum_m C_m, 0, 1)`, and `materials[m+1]`
  corresponds to compositional field `m` (`w_{m+1} = clamp(C_m, 0, 1)`),
  renormalised when `sum(w) > 0`.
- With `M = nfields` materials, `materials[m]` carries weight `clamp(C_m, 0, 1)`
  (for explicit partition-of-unity compositions).

Averaging rules per property: `:arithmetic`, `:harmonic`, or `:geometric`.

**2-D `ThermoTable` driving (Stage W1):** when each `MaterialSpec` carries a
[`ThermoTable`](@ref) (`table !== nothing`), supply `scale::MantleScales` to
evaluate full 2-D `(T, P, C)` density anomalies
`-(Ra / (alpha0 * dT)) * (rho_mix(T, P, C) - rho_ref(h)) / rho0`, mass-weighted
`rho * c_p`, and thermal expansivity `alpha` at every quadrature point. Setting
`table_latent = true` activates thermodynamic Maxwell latent heat
(`alpha_eff = -(1 / rho) * (drho/dT)_P` together with tabulated effective `cp`)
matching ASPECT's `steinberger` formulation.
"""
struct MaterialModel
    materials::Vector{MaterialSpec}
    eta_averaging::Symbol
    k_averaging::Symbol
    G_averaging::Symbol
    H_averaging::Symbol
    B_averaging::Symbol
    scale::Union{Nothing,MantleScales}
    table_interp::Symbol
    table_Psurf_Pa::Float64
    table_Tsurf_K::Union{Nothing,Float64}
    table_latent::Bool
    function MaterialModel(materials::AbstractVector{MaterialSpec};
                           eta_averaging::Symbol=:geometric,
                           k_averaging::Symbol=:harmonic,
                           G_averaging::Symbol=:harmonic,
                           H_averaging::Symbol=:arithmetic,
                           B_averaging::Symbol=:arithmetic,
                           scale::Union{Nothing,MantleScales}=nothing,
                           table_interp::Symbol=:bilinear,
                           table_Psurf_Pa::Real=0.0,
                           table_Tsurf_K::Union{Nothing,Real}=nothing,
                           table_latent::Bool=false)
        isempty(materials) &&
            throw(ArgumentError("MaterialModel requires at least one MaterialSpec"))
        for (lbl, rule) in (("eta_averaging", eta_averaging),
                            ("k_averaging", k_averaging),
                            ("G_averaging", G_averaging),
                            ("H_averaging", H_averaging),
                            ("B_averaging", B_averaging))
            rule in (:arithmetic, :harmonic, :geometric) ||
                throw(ArgumentError("MaterialModel $lbl must be :arithmetic, " *
                                    ":harmonic or :geometric, got :$rule"))
        end
        table_interp in (:bilinear, :bicubic) ||
            throw(ArgumentError("MaterialModel table_interp must be :bilinear or :bicubic, got :$table_interp"))
        Psf = Float64(table_Psurf_Pa)
        (isfinite(Psf) && Psf >= 0.0) ||
            throw(ArgumentError("MaterialModel table_Psurf_Pa must be finite and >= 0, got $table_Psurf_Pa"))
        Tsf = table_Tsurf_K === nothing ? nothing : Float64(table_Tsurf_K)
        if Tsf !== nothing
            (isfinite(Tsf) && Tsf > 0.0) ||
                throw(ArgumentError("MaterialModel table_Tsurf_K must be finite and > 0, got $table_Tsurf_K"))
        end
        n_tab = count(s -> s.table !== nothing, materials)
        if n_tab > 0
            n_tab == length(materials) ||
                throw(ArgumentError("MaterialModel: when ThermoTable driving is used, every MaterialSpec must provide a `table` ($n_tab of $(length(materials)) have one)"))
            scale !== nothing ||
                throw(ArgumentError("MaterialModel with ThermoTable(s) requires `scale::MantleScales` for SI <-> nondimensional conversion"))
        end
        return new(collect(MaterialSpec, materials), eta_averaging,
                   k_averaging, G_averaging, H_averaging, B_averaging,
                   scale, table_interp, Psf, Tsf, table_latent)
    end
end

@inline function _clip_spec_eta(eta::Float64, spec::MaterialSpec)
    lo = spec.eta_min
    hi = spec.eta_max
    if spec.eta_soft > 0.0 && isfinite(lo)
        s = spec.eta_soft
        z = (eta - lo) / s
        e = lo + (z > 40.0 ? (eta - lo) : s * log1p(exp(z)))
        return min(e, hi)
    end
    return clamp(eta, lo, hi)
end

@inline _spec_yield_active(spec::MaterialSpec) =
    isfinite(spec.yield_c) || isfinite(spec.yield_taumax)

@inline _spec_weak_active(spec::MaterialSpec) =
    _spec_yield_active(spec) && spec.weak_f < 1.0 && spec.weak_eps_ref > 0.0

@inline function _spec_yield_stress(p::Float64, h::Float64, chi::Float64,
                                    spec::MaterialSpec)
    d = 1.0 - h
    c_d = spec.yield_c + spec.yield_c_grad * d
    mu_d = sin(spec.yield_phi) + spec.yield_mu_grad * d
    f_w = _spec_weak_active(spec) ?
          (1.0 - (1.0 - spec.weak_f) * clamp(chi, 0.0, 1.0)) : 1.0
    tau = f_w * (c_d * cos(spec.yield_phi) + max(p, 0.0) * mu_d)
    return min(max(tau, 0.0), spec.yield_taumax)
end

@inline function _spec_viscous_eta(T::Float64, h::Float64, edot::Float64,
                                   spec::MaterialSpec; d_ratio::Float64=1.0)
    vpr = spec.visc_pr
    if vpr.eta_law === :composite
        return eta_composite_at(T, edot, h, vpr; d_ratio=d_ratio)[1]
    end
    return eta_at(T, h, vpr)[1]
end

"""
    material_eta(spec::MaterialSpec, T, h, edot, p, chi=0.0; d_ratio=1.0) -> Float64

Evaluate the full visco-plastic effective viscosity of a single
[`MaterialSpec`](@ref) at temperature `T`, nondimensional height `h`
(depth `1 - h`), strain-rate second invariant `edot`, pressure `p`, weakening
variable `chi in [0, 1]`, and optional grain-size ratio `d_ratio = d / d0`.
"""
function material_eta(spec::MaterialSpec, T::Float64, h::Float64,
                      edot::Float64, p::Float64, chi::Float64=0.0;
                      d_ratio::Float64=1.0)
    eta_v = _spec_viscous_eta(T, h, edot, spec; d_ratio=d_ratio)
    if _spec_yield_active(spec)
        tau_y = _spec_yield_stress(p, h, chi, spec)
        eta_pl = tau_y / (2.0 * max(edot, spec.yield_eps_min))
        if spec.yield_damper > 0.0
            eta_pl = (spec.yield_damper + eta_pl) /
                     (1.0 + spec.yield_damper / eta_v)
        end
        eta_v = min(eta_v, eta_pl)
    end
    return _clip_spec_eta(eta_v, spec)
end

"""
    material_plastic_strain_rate(spec::MaterialSpec, T, h, edot, p, chi=0.0;
                                 d_ratio=1.0) -> Float64

Return the plastic strain rate (`edot` when on the yield surface, `0.0`
otherwise) for a single [`MaterialSpec`](@ref).
"""
function material_plastic_strain_rate(spec::MaterialSpec, T::Float64,
                                      h::Float64, edot::Float64,
                                      p::Float64, chi::Float64=0.0;
                                      d_ratio::Float64=1.0)
    _spec_yield_active(spec) || return 0.0
    eta_v = _spec_viscous_eta(T, h, edot, spec; d_ratio=d_ratio)
    tau_y = _spec_yield_stress(p, h, chi, spec)
    eta_pl = tau_y / (2.0 * max(edot, spec.yield_eps_min))
    return eta_pl < eta_v ? edot : 0.0
end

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
    @inbounds for i in eachindex(mats)
        wi = weights[i]
        wi == 0.0 && continue
        if _spec_yield_active(mats[i])
            s_y += wi * _spec_yield_stress(p, h, chi, mats[i])
            s_d += wi * mats[i].yield_damper
            w_y += wi
        end
    end
    w_y <= 0.0 && return (Inf, 0.0)
    # If non-yielding materials are mixed in, scale by weight (or yield only when active)
    return (s_y / w_y, s_d / w_y)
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
    s = 0.0
    @inbounds for i in eachindex(mats)
        s += weights[i] * mats[i].H
    end
    return s
end

"""
    material_mix_B(model::MaterialModel, weights) -> Float64

Evaluate the averaged compositional buoyancy ratio `B` across `model`.
"""
function material_mix_B(model::MaterialModel, weights::AbstractVector{Float64})
    mats = model.materials
    s = 0.0
    @inbounds for i in eachindex(mats)
        s += weights[i] * mats[i].B
    end
    return s
end

"""
    material_mix_G(model::MaterialModel, weights) -> Float64

Evaluate the averaged Maxwell shear modulus `G` across `model`.  Lithologies
with `G == 0` are treated as purely viscous: when all active lithologies have
`G == 0`, returns `0.0`; under `:harmonic` or `:geometric` averaging, if any
active lithology has `G > 0` and another has `G == 0`, returns `0.0` only when
the elastic fraction is zero (otherwise combines positive-`G` weights in Reuss
series / weighted geometric average scaled by active elastic weight so mixed
viscous/viscoelastic domains never divide by zero).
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
    if rule === :arithmetic
        s = 0.0
        @inbounds for i in eachindex(mats)
            s += weights[i] * mats[i].shear_modulus
        end
        return s
    elseif rule === :harmonic
        s = 0.0
        @inbounds for i in eachindex(mats)
            wi = weights[i]
            Gi = mats[i].shear_modulus
            (wi > 0.0 && Gi > 0.0) || continue
            s += (wi / w_el) / Gi
        end
        return w_el * (1.0 / s)
    else
        s = 0.0
        @inbounds for i in eachindex(mats)
            wi = weights[i]
            Gi = mats[i].shear_modulus
            (wi > 0.0 && Gi > 0.0) || continue
            s += (wi / w_el) * log(Gi)
        end
        return w_el * exp(s)
    end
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
        model.table_Tsurf_K + T_nd * sc.dT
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
