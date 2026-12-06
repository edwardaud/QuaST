# Stage W5.2: 1-D Parameterized Core-Mantle Boundary (CMB) Thermal Evolution
# (Buffett 2002; Nimmo 2015; StagYY / ASPECT core-cooling boundary condition).
#
# Governing scalar ODE in QuaST nondimensional units (time in D^2/kappa,
# temperature in dT, boundary heat flux density q_CMB = -k dT/dr|_CMB in
# k*dT/D, integrated over the CMB measure A_cmb):
#
#     C_core_eff(T_cmb) * dT_cmb / dt = -Q_cmb(t) + Q_rad(t)
#
# where:
#   - `C_core_eff(T_cmb) = C_core + C_ic(T_cmb)` folds inner-core freezing
#     latent heat and gravitational energy release into an effective core heat
#     capacity (`C_ic(T_cmb) = C_ic_scale * (T_ic_start - T_cmb)^ic_power` for
#     `T_cmb < T_ic_start`, `0` above `T_ic_start`).
#   - `Q_rad(t) = Q_rad0 * exp(-log(2) * t / half_life)` is optional core
#     radiogenic heating (e.g. K-40).
#   - `Q_cmb(t) = geom_factor * q_cmb_mean(t)` is the total nondimensional heat
#     extraction across the CMB (`geom_factor` defaults to the 2-D boundary
#     measure `A_cmb` or can be scaled to 3-D spherical geometry via
#     `CoreCoolingModel(sc::MantleScales; ...)`).

"""
    CoreCoolingModel(; C_core=1.0, T_cmb0=1.0, T_cmb_min=0.0,
                       Q_rad0=0.0, half_life=Inf,
                       T_ic_start=-Inf, C_ic_scale=0.0, ic_power=0.0,
                       geom_factor=1.0)
    CoreCoolingModel(sc::MantleScales; R_c=3.48e6, rho_c=10900.0,
                     c_pc=840.0, T_cmb0_K=nothing, T_cmb_min_K=sc.T_surf,
                     Q_rad_W=0.0, half_life_Gyr=1.25,
                     T_ic_start_K=0.0, L_ic_Jkg=7.5e5, E_grav_Jkg=2.5e5,
                     rho_ic=12800.0, dric_dT_mK=0.0, refstate=nothing)

1-D parameterized planetary core cooling model coupling the bottom CMB
Dirichlet temperature `T_cmb(t)` to the mantle CMB heat flux `q_cmb(t)`:

    C_core_eff(T_cmb) * dT_cmb/dt = -geom_factor * q_cmb(t) + Q_rad(t)

In the nondimensional constructor, `C_core` is the nondimensional core heat
capacity (`(rho_c c_pc V_c) / (rho_0 c_p D^3)` in 3-D or `(rho_c c_pc A_c) /
(rho_0 c_p D^2)` in 2-D, scaled consistently with `geom_factor` = CMB area or
perimeter in units of `D^2` or `D`), so for a 1-D conductive slab of thickness
`1` with `geom_factor = 1` and `q_cmb = T_cmb`, `T_cmb(t) = T_cmb0 * exp(-t / C_core)`.

The dimensional `MantleScales` constructor converts SI spherical core properties
(`R_c`, `rho_c`, `c_pc`, optional `Q_rad_W`, optional inner-core growth
`dric_dT_mK < 0` for `T_cmb < T_ic_start_K`) into exact nondimensional
`C_core`, `geom_factor = 4*pi*(R_c/D)^2`, `Q_rad0`, and `half_life`.
"""
struct CoreCoolingModel
    C_core::Float64
    T_cmb0::Float64
    T_cmb_min::Float64
    Q_rad0::Float64
    half_life::Float64
    T_ic_start::Float64
    C_ic_scale::Float64
    ic_power::Float64
    geom_factor::Float64
    function CoreCoolingModel(; C_core::Real=1.0, T_cmb0::Real=1.0,
                              T_cmb_min::Real=0.0,
                              Q_rad0::Real=0.0, half_life::Real=Inf,
                              T_ic_start::Real=-Inf, C_ic_scale::Real=0.0,
                              ic_power::Real=0.0, geom_factor::Real=1.0)
        Cc = Float64(C_core); T0 = Float64(T_cmb0); Tmin = Float64(T_cmb_min)
        Qr = Float64(Q_rad0); hl = Float64(half_life)
        Tic = Float64(T_ic_start); Cic = Float64(C_ic_scale)
        icp = Float64(ic_power); gf = Float64(geom_factor)
        (isfinite(Cc) && Cc > 0.0) ||
            throw(ArgumentError("CoreCoolingModel: C_core must be finite and > 0, got $Cc"))
        isfinite(T0) ||
            throw(ArgumentError("CoreCoolingModel: T_cmb0 must be finite, got $T0"))
        (isfinite(Tmin) && Tmin <= T0) ||
            throw(ArgumentError("CoreCoolingModel: T_cmb_min ($Tmin) must be <= T_cmb0 ($T0)"))
        (isfinite(Qr) && Qr >= 0.0) ||
            throw(ArgumentError("CoreCoolingModel: Q_rad0 must be finite and >= 0, got $Qr"))
        (hl > 0.0 && !isnan(hl)) ||
            throw(ArgumentError("CoreCoolingModel: half_life must be > 0 or Inf, got $hl"))
        (isfinite(Cic) && Cic >= 0.0) ||
            throw(ArgumentError("CoreCoolingModel: C_ic_scale must be finite and >= 0, got $Cic"))
        (isfinite(icp) && icp >= 0.0) ||
            throw(ArgumentError("CoreCoolingModel: ic_power must be finite and >= 0, got $icp"))
        (isfinite(gf) && gf > 0.0) ||
            throw(ArgumentError("CoreCoolingModel: geom_factor must be finite and > 0, got $gf"))
        return new(Cc, T0, Tmin, Qr, hl, Tic, Cic, icp, gf)
    end
end

function CoreCoolingModel(sc::MantleScales;
                          R_c::Real=3.48e6, rho_c::Real=10900.0,
                          c_pc::Real=840.0,
                          T_cmb0_K::Union{Nothing,Real}=nothing,
                          T_cmb_min_K::Real=sc.T_surf,
                          Q_rad_W::Real=0.0, half_life_Gyr::Real=1.25,
                          T_ic_start_K::Real=0.0,
                          L_ic_Jkg::Real=7.5e5, E_grav_Jkg::Real=2.5e5,
                          rho_ic::Real=12800.0, dric_dT_mK::Real=0.0,
                          refstate::Union{Nothing,SemRefState}=nothing)
    Rc = Float64(R_c); rhoc = Float64(rho_c); cpc = Float64(c_pc)
    (Rc > 0.0 && rhoc > 0.0 && cpc > 0.0) ||
        throw(ArgumentError("CoreCoolingModel(MantleScales): R_c, rho_c, c_pc must be > 0"))
    # Dimensional 3-D spherical core heat capacity [J/K] normalized by mantle scale rho0*cp*D^3:
    #   C_core_nd = (4/3 pi R_c^3 rho_c c_pc) / (rho0 cp D^3)
    #   geom_factor = (4 pi R_c^2) / D^2
    # Check dimensional ODE:
    #   (4/3 pi R_c^3 rho_c c_pc) dT/dt_SI = -(4 pi R_c^2) q_SI + Q_rad_W
    # Divide by (k dT D) = (rho0 cp kappa dT D) and use dt_SI = (D^2/kappa) dt_nd:
    #   C_core_nd * dT_nd/dt_nd = -geom_factor * q_nd + Q_rad_nd
    #   where q_nd = q_SI / (k dT / D) and Q_rad_nd = Q_rad_W / (k dT D)!
    r_nd = Rc / sc.D
    V_c_nd = (4.0 / 3.0) * pi * r_nd^3
    A_c_nd = 4.0 * pi * r_nd^2
    C_core_nd = V_c_nd * (rhoc * cpc) / (sc.rho0 * sc.cp)
    abs_T = (refstate !== nothing && refstate.Tsurf > 0.0)
    T_off = abs_T ? 0.0 : sc.T_surf
    T0_nd = T_cmb0_K === nothing ?
            (abs_T ? (sc.T_surf + sc.dT) / sc.dT : 1.0) :
            (Float64(T_cmb0_K) - T_off) / sc.dT
    Tmin_nd = (Float64(T_cmb_min_K) - T_off) / sc.dT
    Q_scale_W = sc.k * sc.dT * sc.D
    Q_rad0_nd = Float64(Q_rad_W) / Q_scale_W
    t0_s = sc.D^2 / sc.kappa
    hl_s = Float64(half_life_Gyr) * 1.0e9 * _SEC_PER_YEAR
    hl_nd = isfinite(hl_s) ? (hl_s / t0_s) : Inf
    # Inner-core latent + gravitational heat capacity for linear r_ic(T) = |dr_ic/dT| * (T_ic_start - T):
    #   C_ic_SI(T) = 4 pi r_ic(T)^2 * rho_ic * (L_ic + E_grav) * |dr_ic/dT|
    #              = 4 pi rho_ic (L_ic + E_grav) |dr_ic/dT|^3 * (T_ic_start - T)^2
    Tic_K = Float64(T_ic_start_K)
    dric = abs(Float64(dric_dT_mK))
    if Tic_K > 0.0 && dric > 0.0
        Tic_nd = (Tic_K - T_off) / sc.dT
        # Convert (T_ic_start - T)^2 = dT^2 * (T_ic_nd - T_nd)^2 and divide by (rho0 * cp * D^3)
        C_ic_scale_nd = (4.0 * pi * Float64(rho_ic) * (Float64(L_ic_Jkg) + Float64(E_grav_Jkg)) *
                         (dric^3) * (sc.dT^2)) / (sc.rho0 * sc.cp * sc.D^3)
        return CoreCoolingModel(; C_core=C_core_nd, T_cmb0=T0_nd,
                                T_cmb_min=Tmin_nd, Q_rad0=Q_rad0_nd,
                                half_life=hl_nd, T_ic_start=Tic_nd,
                                C_ic_scale=C_ic_scale_nd, ic_power=2.0,
                                geom_factor=A_c_nd)
    end
    return CoreCoolingModel(; C_core=C_core_nd, T_cmb0=T0_nd,
                            T_cmb_min=Tmin_nd, Q_rad0=Q_rad0_nd,
                            half_life=hl_nd, geom_factor=A_c_nd)
end

"""
    core_heat_capacity(cc::CoreCoolingModel, T_cmb::Real) -> Float64

Effective nondimensional core heat capacity `C_core_eff(T_cmb) = C_core + C_ic(T_cmb)`,
including inner-core latent and gravitational heat capacity when `T_cmb < T_ic_start`.
"""
@inline function core_heat_capacity(cc::CoreCoolingModel, T_cmb::Real)
    T = Float64(T_cmb)
    if cc.C_ic_scale > 0.0 && T < cc.T_ic_start
        dT = cc.T_ic_start - T
        return cc.C_core + cc.C_ic_scale * (cc.ic_power == 0.0 ? 1.0 : dT^cc.ic_power)
    end
    return cc.C_core
end

"""
    core_radiogenic_heating(cc::CoreCoolingModel, t::Real) -> Float64

Nondimensional core radiogenic heat production `Q_rad(t) = Q_rad0 * 2^(-t / half_life)`.
"""
@inline function core_radiogenic_heating(cc::CoreCoolingModel, t::Real)
    cc.Q_rad0 == 0.0 && return 0.0
    isfinite(cc.half_life) || return cc.Q_rad0
    return cc.Q_rad0 * exp(-log(2.0) * Float64(t) / cc.half_life)
end

"""
    advance_core_temperature(cc::CoreCoolingModel, T_cmb::Real,
                             q_cmb_mean::Real, t::Real, dt::Real;
                             q_cmb_prev::Union{Nothing,Real}=nothing) -> Float64

Advance the nondimensional CMB temperature `T_cmb` over time step `dt` from
time `t` to `t + dt` using a second-order midpoint / trapezoidal RK2 integrator
on `C_core_eff(T) dT/dt = -geom_factor * q_cmb + Q_rad(t)`.

When `q_cmb_prev` is supplied (flux at `t`, with `q_cmb_mean` the flux at
`t + dt`), the trapezoidal flux `0.5 * (q_cmb_prev + q_cmb_mean)` is used at
the midpoint; otherwise `q_cmb_mean` is held constant across `[t, t + dt]`.
Result is clamped below by `cc.T_cmb_min`.
"""
function advance_core_temperature(cc::CoreCoolingModel, T_cmb::Real,
                                  q_cmb_mean::Real, t::Real, dt::Real;
                                  q_cmb_prev::Union{Nothing,Real}=nothing)
    T0 = Float64(T_cmb)
    q1 = Float64(q_cmb_mean)
    q0 = q_cmb_prev === nothing ? q1 : Float64(q_cmb_prev)
    tf = Float64(t)
    dtf = Float64(dt)
    (isfinite(dtf) && dtf >= 0.0) ||
        throw(ArgumentError("advance_core_temperature: dt must be finite and >= 0, got $dtf"))
    dtf == 0.0 && return max(T0, cc.T_cmb_min)
    q_mid = 0.5 * (q0 + q1)
    # Explicit midpoint (RK2) with exact midpoint radiogenic heating & C_eff(T_mid)
    rhs0 = (-cc.geom_factor * q0 + core_radiogenic_heating(cc, tf)) /
           core_heat_capacity(cc, T0)
    T_mid = max(T0 + 0.5 * dtf * rhs0, cc.T_cmb_min)
    rhs_mid = (-cc.geom_factor * q_mid + core_radiogenic_heating(cc, tf + 0.5 * dtf)) /
              core_heat_capacity(cc, T_mid)
    return max(T0 + dtf * rhs_mid, cc.T_cmb_min)
end
