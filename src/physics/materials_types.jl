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
  `eta_law = :composite` with Drucker-Prager yielding directly, and clamps
  `max(p, 0)` in the friction term when `yield_tensile = Inf` (so negative
  dynamic pressures never reduce cohesion below `f_w * c(d) * cos(phi)`; set a
  finite `yield_tensile >= 0` for the Rankine/Griffith tensile cutoff).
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
    yield_tensile::Float64
end

# Legacy 20-argument positional constructor (table = nothing, yield_tensile = Inf)
MaterialSpec(name::String, visc_pr::Params, eta_min::Float64, eta_max::Float64,
             eta_soft::Float64, yield_c::Float64, yield_phi::Float64,
             yield_taumax::Float64, yield_eps_min::Float64, yield_damper::Float64,
             yield_c_grad::Float64, yield_mu_grad::Float64, weak_f::Float64,
             weak_eps_ref::Float64, weak_heal_time::Float64, weak_mode::Symbol,
             shear_modulus::Float64, k::Float64, H::Float64, B::Float64) =
    MaterialSpec(name, visc_pr, eta_min, eta_max, eta_soft, yield_c, yield_phi,
                 yield_taumax, yield_eps_min, yield_damper, yield_c_grad,
                 yield_mu_grad, weak_f, weak_eps_ref, weak_heal_time, weak_mode,
                 shear_modulus, k, H, B, nothing, Inf)

# Legacy 21-argument positional constructor (yield_tensile = Inf)
MaterialSpec(name::String, visc_pr::Params, eta_min::Float64, eta_max::Float64,
             eta_soft::Float64, yield_c::Float64, yield_phi::Float64,
             yield_taumax::Float64, yield_eps_min::Float64, yield_damper::Float64,
             yield_c_grad::Float64, yield_mu_grad::Float64, weak_f::Float64,
             weak_eps_ref::Float64, weak_heal_time::Float64, weak_mode::Symbol,
             shear_modulus::Float64, k::Float64, H::Float64, B::Float64,
             table::Union{Nothing,ThermoTable}) =
    MaterialSpec(name, visc_pr, eta_min, eta_max, eta_soft, yield_c, yield_phi,
                 yield_taumax, yield_eps_min, yield_damper, yield_c_grad,
                 yield_mu_grad, weak_f, weak_eps_ref, weak_heal_time, weak_mode,
                 shear_modulus, k, H, B, table, Inf)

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
                      yield_damper::Real=0.0, yield_tensile::Real=Inf,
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
    (isfinite(eta_soft) && eta_soft >= 0.0) ||
        throw(ArgumentError("MaterialSpec eta_soft must be finite and >= 0, got $eta_soft"))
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
    (!isnan(Float64(yield_tensile)) && Float64(yield_tensile) >= 0.0) ||
        throw(ArgumentError("MaterialSpec yield_tensile must be >= 0 or Inf, got $yield_tensile"))
    (0.0 <= weak_f <= 1.0) ||
        throw(ArgumentError("MaterialSpec weak_f must be in [0, 1], got $weak_f"))
    (isfinite(weak_eps_ref) && weak_eps_ref >= 0.0) ||
        throw(ArgumentError("MaterialSpec weak_eps_ref must be >= 0, got $weak_eps_ref"))
    (weak_heal_time > 0.0) ||
        throw(ArgumentError("MaterialSpec weak_heal_time must be > 0 or Inf, got $weak_heal_time"))
    weak_mode in (:rate, :linear) ||
        throw(ArgumentError("MaterialSpec weak_mode must be :rate or :linear, got :$weak_mode"))
    if isfinite(yield_c) || isfinite(yield_taumax) || isfinite(yield_tensile)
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
                        Float64(k), Float64(H), Float64(B), table,
                        Float64(yield_tensile))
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
        e = z >= 0.0 ? (eta + s * log1p(exp(-z))) : (lo + s * log1p(exp(z)))
        return min(e, hi)
    end
    return clamp(eta, lo, hi)
end

@inline _spec_yield_active(spec::MaterialSpec) =
    isfinite(spec.yield_c) || isfinite(spec.yield_taumax) ||
    isfinite(spec.yield_tensile)

@inline _spec_weak_active(spec::MaterialSpec) =
    _spec_yield_active(spec) && spec.weak_f < 1.0 && spec.weak_eps_ref > 0.0

@inline _model_has_grain(m::MaterialModel) =
    any(s -> grain_active(s.visc_pr), m.materials)

@inline function _spec_yield_stress(p::Float64, h::Float64, chi::Float64,
                                    spec::MaterialSpec)
    d = 1.0 - h
    c_d = spec.yield_c + spec.yield_c_grad * d
    mu_d = sin(spec.yield_phi) + spec.yield_mu_grad * d
    f_w = _spec_weak_active(spec) ?
          (1.0 - (1.0 - spec.weak_f) * clamp(chi, 0.0, 1.0)) : 1.0
    if isfinite(spec.yield_tensile)
        tau_dp = f_w * (c_d * cos(spec.yield_phi) + p * mu_d)
        tau_tens = max(p + f_w * spec.yield_tensile, 0.0)
        return min(max(tau_dp, 0.0), tau_tens, spec.yield_taumax)
    end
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
