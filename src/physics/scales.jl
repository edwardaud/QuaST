# Dimensional SI <-> nondimensional scaling converter for mantle convection
# (Stage V3).
#
# Provides `MantleScales` (physical reference constants and derived characteristic
# scales), bidirectional unit converters (Myr, cm/yr, K, MPa, mW/m^2, km, Pa*s,
# mGal), direct `Params` construction from SI laboratory creep/yield/elastic
# parameters (`params_from_si`), and zero-boilerplate scale NamedTuples for
# `run_semquad_simulation(...; eta_ref_scale=...)` and `per_phase_latent(...)`.
#
# Reference conventions:
#   - Schubert, Turcotte & Olson (2001), Mantle Convection in the Earth and Planets.
#   - Turcotte & Schubert (2014), Geodynamics (3rd ed.).
#   - Hirth & Kohlstedt (2003) / ASPECT `diffusion dislocation` rheology.

const _SEC_PER_YEAR = 365.25 * 86400.0
const _SEC_PER_MYR  = 1.0e6 * _SEC_PER_YEAR
const _R_GAS_SI     = 8.31446261815324       # J / (mol K)
const _G_GRAV_SI    = 6.67430e-11            # m^3 / (kg s^2)

"""
    MantleScales(; D=2.89e6, rho0=3300.0, g=9.81, alpha=3.0e-5, cp=1250.0,
                   k=4.125, kappa=nothing, dT=2500.0, T_surf=300.0,
                   eta0=1.0e21, G_grav=6.67430e-11, R_gas=8.31446261815324)

Physical SI reference scale set for converting between QuaST's nondimensional
variables and SI / geodynamic units.

Fields:
- `D`: mantle layer depth `[m]` (default `2.89e6` m).
- `rho0`: reference density `[kg/m^3]` (default `3300.0`).
- `g`: gravitational acceleration `[m/s^2]` (default `9.81`).
- `alpha`: thermal expansivity `[1/K]` (default `3.0e-5`).
- `cp`: specific heat capacity `[J/(kg K)]` (default `1250.0`).
- `k`: thermal conductivity `[W/(m K)]` (default `4.125`, giving `kappa = 1e-6 m^2/s`).
- `kappa`: thermal diffusivity `k / (rho0 * cp)` `[m^2/s]` (or overridden directly,
  in which case `k = rho0 * cp * kappa`).
- `dT`: reference temperature contrast across the layer `[K]` (default `2500.0`).
- `T_surf`: surface temperature `[K]` (default `300.0`).
- `eta0`: reference dynamic viscosity `[Pa s]` (default `1.0e21`).
- `G_grav`: universal gravitational constant `[m^3/(kg s^2)]`.
- `R_gas`: molar gas constant `[J/(mol K)]`.

Derived characteristic scales (accessible via helper functions):
- Rayleigh number `Ra = rho0 * g * alpha * dT * D^3 / (kappa * eta0)`.
- Dissipation number `Di = alpha * g * D / cp`.
- Time scale `t0 = D^2 / kappa` `[s]`.
- Velocity scale `u0 = kappa / D` `[m/s]`.
- Strain-rate scale `edot0 = kappa / D^2` `[1/s]`.
- Stress / pressure scale `sigma0 = eta0 * kappa / D^2` `[Pa]`.
- Heat-flux scale `q0 = k * dT / D` `[W/m^2]`.
"""
struct MantleScales
    D::Float64
    rho0::Float64
    g::Float64
    alpha::Float64
    cp::Float64
    k::Float64
    kappa::Float64
    dT::Float64
    T_surf::Float64
    eta0::Float64
    G_grav::Float64
    R_gas::Float64
    function MantleScales(; D::Real=2.89e6, rho0::Real=3300.0, g::Real=9.81,
                          alpha::Real=3.0e-5, cp::Real=1250.0,
                          k::Union{Nothing,Real}=nothing,
                          kappa::Union{Nothing,Real}=nothing,
                          dT::Real=2500.0, T_surf::Real=300.0,
                          eta0::Real=1.0e21,
                          G_grav::Real=_G_GRAV_SI,
                          R_gas::Real=_R_GAS_SI)
        Df = Float64(D); rhof = Float64(rho0); gf = Float64(g)
        af = Float64(alpha); cpf = Float64(cp)
        dTf = Float64(dT); Tsf = Float64(T_surf); ef = Float64(eta0)
        Ggf = Float64(G_grav); Rgf = Float64(R_gas)
        for (nm, val) in (("D", Df), ("rho0", rhof), ("g", gf), ("alpha", af),
                          ("cp", cpf), ("dT", dTf), ("eta0", ef),
                          ("G_grav", Ggf), ("R_gas", Rgf))
            (isfinite(val) && val > 0.0) ||
                throw(ArgumentError("MantleScales: $nm must be finite and > 0, got $val"))
        end
        (isfinite(Tsf) && Tsf >= 0.0) ||
            throw(ArgumentError("MantleScales: T_surf must be finite and >= 0, got $Tsf"))
        if k === nothing && kappa === nothing
            kapf = 1.0e-6
            kf = rhof * cpf * kapf
        elseif k !== nothing && kappa === nothing
            kf = Float64(k)
            (isfinite(kf) && kf > 0.0) ||
                throw(ArgumentError("MantleScales: k must be finite and > 0, got $kf"))
            kapf = kf / (rhof * cpf)
        elseif k === nothing && kappa !== nothing
            kapf = Float64(kappa)
            (isfinite(kapf) && kapf > 0.0) ||
                throw(ArgumentError("MantleScales: kappa must be finite and > 0, got $kapf"))
            kf = rhof * cpf * kapf
        else
            kf = Float64(k); kapf = Float64(kappa)
            (isfinite(kf) && kf > 0.0 && isfinite(kapf) && kapf > 0.0) ||
                throw(ArgumentError("MantleScales: k and kappa must be finite and > 0"))
            isapprox(kf, rhof * cpf * kapf; rtol=1.0e-6) ||
                throw(ArgumentError("MantleScales: k=$kf and kappa=$kapf are inconsistent " *
                                    "with rho0*cp*kappa = $(rhof * cpf * kapf)"))
        end
        return new(Df, rhof, gf, af, cpf, kf, kapf, dTf, Tsf, ef, Ggf, Rgf)
    end
end

# Fundamental characteristic scale accessors
"""
    rayleigh_number(sc::MantleScales) -> Float64

Thermal Rayleigh number `Ra = rho0 * g * alpha * dT * D^3 / (kappa * eta0)`.
"""
rayleigh_number(sc::MantleScales) =
    (sc.rho0 * sc.g * sc.alpha * sc.dT * sc.D^3) / (sc.kappa * sc.eta0)

"""
    dissipation_number(sc::MantleScales) -> Float64

Dissipation number `Di = alpha * g * D / cp`.
"""
dissipation_number(sc::MantleScales) = (sc.alpha * sc.g * sc.D) / sc.cp

"""
    mantle_scale_summary(sc::MantleScales) -> NamedTuple

Return all derived characteristic scales of `sc`:
`(Ra, Di, t0_s, t0_Myr, u0_m_s, u0_cm_yr, edot0_s, sigma0_Pa, sigma0_MPa,
q0_W_m2, q0_mW_m2, H0_W_kg, T0_nd)`.
"""
function mantle_scale_summary(sc::MantleScales)
    t0 = sc.D^2 / sc.kappa
    u0 = sc.kappa / sc.D
    ed0 = sc.kappa / sc.D^2
    sig0 = sc.eta0 * sc.kappa / sc.D^2
    q0 = sc.k * sc.dT / sc.D
    H0 = sc.k * sc.dT / (sc.rho0 * sc.D^2)
    return (Ra = rayleigh_number(sc),
            Di = dissipation_number(sc),
            t0_s = t0,
            t0_Myr = t0 / _SEC_PER_MYR,
            u0_m_s = u0,
            u0_cm_yr = u0 * 100.0 * _SEC_PER_YEAR,
            edot0_s = ed0,
            sigma0_Pa = sig0,
            sigma0_MPa = sig0 * 1.0e-6,
            q0_W_m2 = q0,
            q0_mW_m2 = q0 * 1.0e3,
            H0_W_kg = H0,
            T0_nd = sc.T_surf / sc.dT)
end

# ---------------------------------------------------------------------------
# Bidirectional SI <-> nondimensional unit converters
# ---------------------------------------------------------------------------

"""Convert nondimensional time `t_nd` to millions of years `[Myr]`."""
nd_to_Myr(t_nd, sc::MantleScales) = t_nd .* (sc.D^2 / (sc.kappa * _SEC_PER_MYR))

"""Convert time in `[Myr]` to nondimensional thermal-diffusion time."""
Myr_to_nd(t_Myr, sc::MantleScales) = t_Myr .* (_SEC_PER_MYR * sc.kappa / sc.D^2)

"""Convert nondimensional velocity `u_nd` to `[cm/yr]`."""
nd_to_cm_yr(u_nd, sc::MantleScales) = u_nd .* ((sc.kappa / sc.D) * 100.0 * _SEC_PER_YEAR)

"""Convert velocity in `[cm/yr]` to nondimensional velocity."""
cm_yr_to_nd(u_cm_yr, sc::MantleScales) = u_cm_yr .* (sc.D / (sc.kappa * 100.0 * _SEC_PER_YEAR))

"""Convert nondimensional temperature `T_nd` to absolute Kelvin `[K]` (`T_surf + dT * T_nd`)."""
nd_to_K(T_nd, sc::MantleScales) = sc.T_surf .+ sc.dT .* T_nd

"""Convert absolute temperature `[K]` to nondimensional temperature `(T_K - T_surf) / dT`."""
K_to_nd(T_K, sc::MantleScales) = (T_K .- sc.T_surf) ./ sc.dT

"""Convert nondimensional stress/pressure/modulus `sig_nd` to megapascals `[MPa]`."""
nd_to_MPa(sig_nd, sc::MantleScales) = sig_nd .* (sc.eta0 * sc.kappa / (sc.D^2 * 1.0e6))

"""Convert stress/pressure/modulus in `[MPa]` to nondimensional stress units."""
MPa_to_nd(sig_MPa, sc::MantleScales) = sig_MPa .* (1.0e6 * sc.D^2 / (sc.eta0 * sc.kappa))

"""Convert nondimensional heat flux `q_nd` (e.g. Nusselt number) to `[mW/m^2]`."""
nd_to_mW_m2(q_nd, sc::MantleScales) = q_nd .* (1.0e3 * sc.k * sc.dT / sc.D)

"""Convert heat flux in `[mW/m^2]` to nondimensional heat-flux units."""
mW_m2_to_nd(q_mW_m2, sc::MantleScales) = q_mW_m2 .* (sc.D / (1.0e3 * sc.k * sc.dT))

"""Convert nondimensional length/depth/topography `z_nd` to kilometres `[km]`."""
nd_to_km(z_nd, sc::MantleScales) = z_nd .* (sc.D * 1.0e-3)

"""Convert length/depth/topography in `[km]` to nondimensional length units."""
km_to_nd(z_km, sc::MantleScales) = z_km .* (1.0e3 / sc.D)

"""Convert nondimensional viscosity `eta_nd` to `[Pa s]`."""
nd_to_Pa_s(eta_nd, sc::MantleScales) = eta_nd .* sc.eta0

"""Convert viscosity in `[Pa s]` to nondimensional viscosity."""
Pa_s_to_nd(eta_Pa_s, sc::MantleScales) = eta_Pa_s ./ sc.eta0

"""Convert SI gravity anomaly `[m/s^2]` to milligals `[mGal]` (`1 mGal = 1e-5 m/s^2`)."""
si_to_mGal(dg_m_s2) = dg_m_s2 .* 1.0e5

"""Convert gravity anomaly in `[mGal]` to SI `[m/s^2]`."""
mGal_to_si(dg_mGal) = dg_mGal .* 1.0e-5

"""
    eta_ref_namedtuple(sc::MantleScales) -> NamedTuple

Return `(rho=sc.rho0, g=sc.g, alpha=sc.alpha, dT=sc.dT, d=sc.D, kappa=sc.kappa)`
for direct use with `run_semquad_simulation(...; eta_ref_scale=...)`.
"""
eta_ref_namedtuple(sc::MantleScales) =
    (rho = sc.rho0, g = sc.g, alpha = sc.alpha, dT = sc.dT, d = sc.D, kappa = sc.kappa)

"""
    latent_scale_namedtuple(sc::MantleScales) -> NamedTuple

Return `(rho_ref=sc.rho0, cp=sc.cp, dT=sc.dT, g=sc.g, d=sc.D,
T_surface=sc.T_surf/sc.dT)` for direct use with [`per_phase_latent`](@ref).
"""
latent_scale_namedtuple(sc::MantleScales) =
    (rho_ref = sc.rho0, cp = sc.cp, dT = sc.dT, g = sc.g, d = sc.D,
     T_surface = sc.T_surf / sc.dT)

"""
    params_from_si(sc::MantleScales; H_SI=0.0, G_SI=0.0,
                   yield_c_SI=Inf, yield_phi_deg=0.0, yield_taumax_SI=Inf,
                   eta_min_SI=-Inf, eta_max_SI=Inf, eta_law=:expT,
                   comp_Ad_SI=0.0, comp_Ed_SI=0.0, comp_Vd_SI=0.0,
                   comp_As_SI=0.0, comp_Es_SI=0.0, comp_Vs_SI=0.0,
                   comp_n=3.0, grain_size_SI=1.0e-3, grain_exp=3.0,
                   include_Di=false, kwargs...) -> Params

Construct a validated nondimensional [`Params`](@ref) from SI physical inputs
using `sc::MantleScales`:

- `Ra = rayleigh_number(sc)` and `Di = include_Di ? dissipation_number(sc) : 0.0`.
- Radiogenic internal heating `H_SI` `[W/kg]` -> `H = rho0 * D^2 * H_SI / (k * dT)`.
- Elastic shear modulus `G_SI` `[Pa]` -> `shear_modulus = G_SI * D^2 / (eta0 * kappa)`.
- Drucker–Prager cohesion `yield_c_SI` `[Pa]`, friction angle `yield_phi_deg` `[deg]`,
  and stress cap `yield_taumax_SI` `[Pa]` -> nondimensional stress units.
- Viscosity bounds `eta_min_SI`, `eta_max_SI` `[Pa s]` -> divided by `sc.eta0`.
- For `eta_law = :composite` (Hirth & Kohlstedt 2003 / ASPECT convention):
  - `comp_Ad = 2 * eta0 * comp_Ad_SI * grain_size_SI^(-grain_exp)`
  - `comp_Ed = comp_Ed_SI / (R_gas * dT)`, `comp_Vd = (rho0 * g * D * comp_Vd_SI) / (R_gas * dT)`
  - `comp_As = 2 * eta0 * (comp_As_SI^(1/n)) * (kappa / D^2)^((n-1)/n)`
  - `comp_Es = comp_Es_SI / (R_gas * dT)`, `comp_Vs = (rho0 * g * D * comp_Vs_SI) / (R_gas * dT)`
  - Optional Peierls low-temperature creep (`peierls_A_SI > 0`, Mei et al. 2010 /
    Kameyama et al. 1999 normalized form `edot_P = A_P_SI * (tau / sigma_P_SI)^n_P * exp(...)`,
    with `peierls_A_SI` in `[1/s]` and `peierls_sigma_SI` in `[Pa]`):
    `peierls_A = peierls_A_SI * D^2 / kappa`, `peierls_sigma = peierls_sigma_SI / sigma0`,
    `peierls_E = peierls_E_SI / (R_gas * dT)`, `peierls_V = (rho0 * g * D * peierls_V_SI) / (R_gas * dT)`.
  - `eta_T0 = T_surf / dT`.

Any remaining keyword arguments are forwarded directly to [`Params`](@ref).
"""
function params_from_si(sc::MantleScales;
                        H_SI::Real=0.0,
                        G_SI::Real=0.0,
                        yield_c_SI::Real=Inf,
                        yield_phi_deg::Real=0.0,
                        yield_taumax_SI::Real=Inf,
                        yield_tensile_SI::Real=Inf,
                        eta_min_SI::Real=-Inf,
                        eta_max_SI::Real=Inf,
                        eta_law::Symbol=:expT,
                        comp_Ad_SI::Real=0.0,
                        comp_Ed_SI::Real=0.0,
                        comp_Vd_SI::Real=0.0,
                        comp_As_SI::Real=0.0,
                        comp_Es_SI::Real=0.0,
                        comp_Vs_SI::Real=0.0,
                        comp_n::Real=3.0,
                        peierls_A_SI::Real=0.0,
                        peierls_E_SI::Real=0.0,
                        peierls_V_SI::Real=0.0,
                        peierls_sigma_SI::Real=5.9e9,
                        peierls_p::Real=0.5,
                        peierls_q::Real=1.0,
                        peierls_n::Real=2.0,
                        grain_size_SI::Real=1.0e-3,
                        grain_exp::Real=3.0,
                        include_Di::Bool=false,
                        kwargs...)
    Ra_v = rayleigh_number(sc)
    Di_v = include_Di ? dissipation_number(sc) : 0.0
    sig0 = sc.eta0 * sc.kappa / sc.D^2
    H_nd = Float64(H_SI) * sc.rho0 * sc.D^2 / (sc.k * sc.dT)
    G_nd = Float64(G_SI) / sig0
    yc_nd = isfinite(yield_c_SI) ? Float64(yield_c_SI) / sig0 : Inf
    yt_nd = isfinite(yield_taumax_SI) ? Float64(yield_taumax_SI) / sig0 : Inf
    ytens_nd = isfinite(yield_tensile_SI) ? Float64(yield_tensile_SI) / sig0 : Inf
    yphi = Float64(yield_phi_deg) * (pi / 180.0)
    emin_nd = isfinite(eta_min_SI) ? Float64(eta_min_SI) / sc.eta0 : -Inf
    emax_nd = isfinite(eta_max_SI) ? Float64(eta_max_SI) / sc.eta0 : Inf
    T0_nd = sc.T_surf / sc.dT
    n_f = Float64(comp_n)
    RT = sc.R_gas * sc.dT
    P_scale = sc.rho0 * sc.g * sc.D
    c_Ad = Float64(comp_Ad_SI) > 0.0 ?
           2.0 * sc.eta0 * Float64(comp_Ad_SI) * (Float64(grain_size_SI)^(-Float64(grain_exp))) : 0.0
    c_Ed = Float64(comp_Ed_SI) / RT
    c_Vd = (P_scale * Float64(comp_Vd_SI)) / RT
    ed0 = sc.kappa / sc.D^2
    c_As = Float64(comp_As_SI) > 0.0 ?
           2.0 * sc.eta0 * (Float64(comp_As_SI)^(1.0 / n_f)) * (ed0^((n_f - 1.0) / n_f)) : 0.0
    c_Es = Float64(comp_Es_SI) / RT
    c_Vs = (P_scale * Float64(comp_Vs_SI)) / RT
    p_A = Float64(peierls_A_SI) > 0.0 ? Float64(peierls_A_SI) / ed0 : 0.0
    p_E = Float64(peierls_E_SI) / RT
    p_V = (P_scale * Float64(peierls_V_SI)) / RT
    p_sig = Float64(peierls_sigma_SI) / sig0
    base_kw = Dict{Symbol,Any}(
        :Ra => Ra_v, :H => H_nd, :Di => Di_v, :eta_law => eta_law,
        :shear_modulus => G_nd,
        :yield_c => yc_nd, :yield_phi => yphi, :yield_taumax => yt_nd,
        :yield_tensile => ytens_nd,
        :eta_min => emin_nd, :eta_max => emax_nd,
        :eta_T0 => T0_nd,
        :comp_Ad => c_Ad, :comp_Ed => c_Ed, :comp_Vd => c_Vd,
        :comp_As => c_As, :comp_Es => c_Es, :comp_Vs => c_Vs,
        :comp_n => n_f,
        :peierls_A => p_A, :peierls_E => p_E, :peierls_V => p_V,
        :peierls_sigma => p_sig, :peierls_p => Float64(peierls_p),
        :peierls_q => Float64(peierls_q), :peierls_n => Float64(peierls_n))
    for (k, v) in kwargs
        base_kw[k] = v
    end
    return Params(; base_kw...)
end
