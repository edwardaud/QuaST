"""
    semquad_heat_budget(sq, qt, pr, theta; phases=PhaseTransition[],
                        ux=nothing, uz=nothing, eta_fun=nothing,
                        dissipation_fun=nothing, t=0.0, heating_scale=nothing)

Volume integrals of the terms of the latent-heat energy budget, on the same
quadrature the energy assembly uses (Gauss for the volumes, the wall GLL rule of
`semquad_nu_walls` for the fluxes).  With the phase function
`Gamma(y,T)` of `phase.jl` and
`h = theta + sum_i latent_i*(Gamma_i(y,T) - Gamma_i(y,Tbar))` (the sensible +
latent anomaly relative to the conductive base state; `latent_i` is
`pr.latent_L` in `:global` mode or `PhaseTransition.latent` in `:per_phase`
mode), the semi-discrete energy equation integrated over
the box is

    d/dt int h = Q + S,        Q = int_wall dtheta/dn ds,

so a finite difference of `enthalpy` between two states must equal the time
integral of `flux + heating` (see `t_g194_latent_heat.jl`).

Returns a named tuple with

| field | meaning |
|---|---|
| `theta_int` | `int theta dV` (sensible heat; `Tbar` is steady so its integral is a constant) |
| `latent_int` | `int sum_i latent_i*(Gamma_i(y,T) - Gamma_i(y,Tbar)) dV` (latent enthalpy anomaly) |
| `enthalpy` | `theta_int + latent_int` |
| `flux_top`, `flux_bot` | `int_wall dtheta/dy dx` on each wall |
| `flux` | `flux_top - flux_bot` = `int_wall dtheta/dn ds`, the net outward normal derivative (the physical heat flux is its negative, `-k dtheta/dn`) |
| `heating` | `int S dV` from `rho_heating`/adiabatic/dissipation (`0` when those are off) |
| `base_adv` | `int u_z dTbar/dz dV` (zero for a divergence-free discrete velocity; the leading budget error term) |
| `latent_src` | `int sum_i latent_i*dGamma_i/dz u_z dV`, the volume integral of the latent source `-latent_i*dGamma_i/dz*u_z` of the assembled equation (sign flipped: this is the term on the flux side) |
| `latent_adv` | `int sum_i latent_i*dGamma_i/dT (u.grad theta) dV`, the apparent-capacity correction to the advective transport |
| `latent_dgdt` | `latent_src + latent_adv` = `int sum_i latent_i DGamma_i/Dt dV` at a steady state (it is the latent contribution to the steady flux balance) |
| `u_grad_theta` | `int u.grad theta dV` (zero for a divergence-free discrete velocity) |

`ux, uz` are needed for `base_adv`, for the adiabatic/dissipation heating and for
the latent terms of the flux balance (`latent_src`/`latent_adv`/`latent_dgdt`/
`u_grad_theta`, which are `nothing` when the velocity is not supplied); they are
zero when the latent term is inactive.  `eta_fun` is only needed for the
dissipation heating, and throws when it is missing while
`heating_dissipation` is on.

The steady energy balance the closure diagnostic uses is, per unit area,

    Nut - Nub = H - (base_adv + latent_src + latent_adv)/A,

so `latent_dgdt/A` is the latent contribution to the flux balance.  It is **not**
`latent_int`: that is an enthalpy, and its time derivative is the transient
term, not a steady source.
"""
function semquad_heat_budget(sq::SemQuad, qt::Quadtree, pr::Params,
                             theta::Vector{Float64};
                             phases::Vector{PhaseTransition}=PhaseTransition[],
                             ux::Union{Nothing,Vector{Float64}}=nothing,
                             uz::Union{Nothing,Vector{Float64}}=nothing,
                             eta_fun::Union{Nothing,Function}=nothing,
                             dissipation_fun::Union{Nothing,Function}=nothing,
                             t::Real=0.0,
                             heating_scale::Union{Nothing,Real}=nothing,
                             rho_cp_fun::Union{Nothing,Function}=nothing,
                             alpha_rho_fun::Union{Nothing,Function}=nothing)
    tf = Float64(t)
    isfinite(tf) || throw(ArgumentError("semquad_heat_budget: t must be finite (got $t)"))
    hs = if heating_scale !== nothing
        hsf = Float64(heating_scale)
        isfinite(hsf) || throw(ArgumentError("semquad_heat_budget: heating_scale must be finite (got $heating_scale)"))
        hsf
    elseif isfinite(pr.H_half_life)
        exp(-log(2.0) * tf / pr.H_half_life)
    else
        1.0
    end
    g = sq.geom
    g isa CartesianBox ||
        return _semquad_heat_budget_mapped(g, sq, qt, pr, theta; phases=phases,
                                           ux=ux, uz=uz, eta_fun=eta_fun,
                                           dissipation_fun=dissipation_fun,
                                           t=tf, heating_scale=hs,
                                           rho_cp_fun=rho_cp_fun,
                                           alpha_rho_fun=alpha_rho_fun)
    p = sq.p
    n = p + 1
    fd = make_fedata(p, p - 1)
    L = pr.latent_L
    use_lat = semquad_latent_active(pr, phases)
    per_phase = pr.latent_mode === :per_phase
    lcoef = use_lat ? semquad_latent_coefficients(pr, phases) : Float64[]
    H_base_box = pr.refstate === nothing ? pr.H : 0.0
    weak_base = pr.k_fun !== nothing
    var_H = pr.H_fun !== nothing
    H_takes_t = var_H && applicable(pr.H_fun, 0.0, 0.0, 0.0)
    theta_int = 0.0
    latent_int = 0.0
    latent_src = 0.0
    latent_adv = 0.0
    u_grad_theta = 0.0
    heating = 0.0
    base_adv = 0.0
    # The latent terms of the steady flux balance need the velocity; the
    # enthalpy integrals do not.  When `ux`/`uz` are not supplied the three
    # velocity-dependent latent fields are returned as `nothing` (a loud
    # absence rather than a silent zero) so every pre-existing caller that only
    # wants `latent_int` keeps working unchanged.
    latent_bal = use_lat && ux !== nothing && uz !== nothing
    need_u = pr.heating_adiabatic || pr.heating_dissipation ||
             ux !== nothing || uz !== nothing
    need_u && (ux === nothing || uz === nothing) &&
        throw(ArgumentError("semquad_heat_budget needs ux and uz for the " *
                            "adiabatic / viscous heating / base advection"))
    # Align `heating_dissipation = true` with `eta_fun === nothing` to match
    # `assemble_semquad_energy` (defaults to unit viscosity `eta_q = 1.0`, `V6-P1-19c`).
    has_ar_fun = alpha_rho_fun !== nothing
    diss_takes_ephi = (g isa AxisymmetricShell) && dissipation_fun !== nothing &&
                      applicable(dissipation_fun, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    for lf in sq.leaves
        hx = leaf_hx(sq, lf[1]); hy = leaf_hy(sq, lf[1])
        x0 = lf[2] * hx; y0 = lf[3] * hy
        ids = sq.elem[lf]
        for qy in 1:fd.nq, qx in 1:fd.nq
            x = x0 + 0.5 * (fd.gl_x[qx] + 1.0) * hx
            y = y0 + 0.5 * (fd.gl_x[qy] + 1.0) * hy
            w = 0.25 * hx * hy * fd.gl_w[qx] * fd.gl_w[qy]
            thq = 0.0; uzq = 0.0; uxq = 0.0
            dth_dx = 0.0; dth_dy = 0.0
            dux_dx = 0.0; dux_dy = 0.0; duz_dx = 0.0; duz_dy = 0.0
            for j in 1:n, i in 1:n
                k = (j - 1) * n + i
                b = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                thq += theta[ids[k]] * b
                if need_u
                    uzq += uz[ids[k]] * b
                end
                if latent_bal
                    uxq += ux[ids[k]] * b
                    dth_dx += theta[ids[k]] * fd.dphi_v[i, qx] * fd.phi_v[j, qy] * (2.0 / hx)
                    dth_dy += theta[ids[k]] * fd.phi_v[i, qx] * fd.dphi_v[j, qy] * (2.0 / hy)
                end
                if pr.heating_dissipation
                    dux_dx += ux[ids[k]] * fd.dphi_v[i, qx] * fd.phi_v[j, qy] * (2.0 / hx)
                    dux_dy += ux[ids[k]] * fd.phi_v[i, qx] * fd.dphi_v[j, qy] * (2.0 / hy)
                    duz_dx += uz[ids[k]] * fd.dphi_v[i, qx] * fd.phi_v[j, qy] * (2.0 / hx)
                    duz_dy += uz[ids[k]] * fd.phi_v[i, qx] * fd.dphi_v[j, qy] * (2.0 / hy)
                end
            end
            theta_int += w * thq
            T = semquad_base_T(pr, y) + thq
            if use_lat
                # `sum_i latent_i (Gamma_i - Gamma_i(Tbar))`: the same per-
                # transition coefficients the energy operator uses (§7.8), so
                # the budget closes for `:per_phase` as it does for `:global`.
                # The same loop accumulates the two terms of the *steady*
                # balance: the latent source `latent_i Gamma_z,i u_z` and the
                # apparent-capacity advective correction
                # `latent_i Gamma_T,i u.grad(theta)` (§7.3).
                g = 0.0
                gz_u = 0.0
                gt_ug = 0.0
                ugrad_th = latent_bal ? (uxq * dth_dx + uzq * dth_dy) : 0.0
                ugrad = latent_bal ? (ugrad_th + uzq * semquad_base_gradient(pr, y)) : 0.0
                if per_phase
                    for i in eachindex(phases)
                        pt = phases[i]
                        lc = lcoef[i]
                        Tb = semquad_base_T(pr, y)
                        g += lc * (phase_gamma(pt, y, T) - phase_gamma(pt, y, Tb))
                        if latent_bal
                            gz_u += lc * phase_dgamma_dz(pt, y, T) * uzq
                            gt_ug += lc * phase_dgamma_dT(pt, y, T) * ugrad
                        end
                    end
                    latent_int += w * g
                else
                    for pt in phases
                        g += phase_gamma(pt, y, T) -
                             phase_gamma(pt, y, semquad_base_T(pr, y))
                        if latent_bal
                            gz_u += L * phase_dgamma_dz(pt, y, T) * uzq
                            gt_ug += L * phase_dgamma_dT(pt, y, T) * ugrad
                        end
                    end
                    latent_int += w * L * g
                end
                if latent_bal
                    latent_src += w * gz_u
                    latent_adv += w * gt_ug
                end
            end
            # Align heating-source branches with `energy_kernel_box.jl` (`V5-P1-16`, `V6-P0-10`):
            # under `weak_base = (pr.k_fun !== nothing)`, `assemble_semquad_energy`
            # integrates `+H_eff` directly (no `-H_base` subtraction).
            if weak_base
                H_eff = var_H ? (H_takes_t ? (pr.H_fun::Function)(x, y, tf) :
                                 (pr.H_fun::Function)(x, y))::Float64 :
                        pr.H * hs
                heating += w * H_eff
            elseif var_H
                Hv = (H_takes_t ? (pr.H_fun::Function)(x, y, tf) :
                      (pr.H_fun::Function)(x, y))::Float64
                heating += w * (Hv - H_base_box)
            elseif pr.refstate !== nothing
                pr.H != 0.0 && (heating += w * (pr.H * hs))
            elseif hs != 1.0 && pr.H != 0.0
                heating += w * (pr.H * (hs - 1.0))
            end
            if pr.rho_heating
                heating += w * (-T * pr.H * hs)
            end
            if pr.Di > 0.0 && (pr.heating_adiabatic || pr.heating_dissipation)
                if pr.heating_adiabatic
                    if has_ar_fun
                        ar_ad = (alpha_rho_fun::Function)(x, y, T)::Float64
                        heating += w * (-pr.Di * ar_ad * T * uzq)
                    else
                        rho_ad = (pr.refstate === nothing ? 1.0 :
                                  semquad_rho(pr.refstate, y) *
                                  semquad_alpha(pr.refstate, y))::Float64
                        heating += w * (-pr.Di * rho_ad * T * uzq)
                    end
                end
                if pr.heating_dissipation
                    if dissipation_fun === nothing
                        exz = 0.5 * (dux_dy + duz_dx)
                        if g isa AxisymmetricShell
                            ephi = uxq / x
                            eed = dux_dx^2 + duz_dy^2 + ephi^2 + 2.0 * exz^2
                            if pr.deviatoric
                                eed -= (1.0 / 3.0) * (dux_dx + duz_dy + ephi)^2
                            end
                        else
                            eed = dux_dx^2 + duz_dy^2 + 2.0 * exz^2
                            if pr.deviatoric
                                eed -= (1.0 / 3.0) * (dux_dx + duz_dy)^2
                            end
                        end
                        eta_q = (eta_fun === nothing ? 1.0 : eta_fun(x, y))::Float64
                        heating += w * (pr.Di / pr.Ra) * 2.0 * eta_q * eed
                    else
                        heating += w * (pr.Di / pr.Ra) *
                                   (dissipation_fun(x, y, dux_dx, dux_dy, duz_dx, duz_dy)::Float64)
                    end
                end
            end
            if need_u
                base_adv += w * uzq * semquad_base_gradient(pr, y)
            end
            use_lat && (u_grad_theta += w * ugrad_th)
        end
    end
    # Wall fluxes: Dirichlet (:fixed) walls use the same one-sided GLL derivative
    # rule as `semquad_nu_walls` (weighted by `k_fun` and including `dTbar/dy`
    # when `weak_base = (pr.k_fun !== nothing)`).  Neumann (:flux) and Robin
    # (:robin) walls use `_semquad_thermal_wall_flux`; fixed side walls
    # (`side_thermal === :fixed`) add their outward conduction flux (`V6-P0-10`).
    kf = pr.k_fun
    k_T = weak_base && applicable(kf, 0.0, 0.0, 0.0)
    top_fixed = pr.top_thermal === :fixed
    bot_fixed = pr.bot_thermal === :fixed
    side_fixed = pr.side_thermal === :fixed && sq.geom.seam !== :periodic_x
    st = 0.0; sb = 0.0; s_sides = 0.0
    if top_fixed || bot_fixed || side_fixed
        for lf in sq.leaves
            h = leaf_hy(sq, lf[1])
            hx = leaf_hx(sq, lf[1])
            x0 = lf[2] * hx
            y0 = lf[3] * h
            ids = sq.elem[lf]
            if top_fixed && y0 + h >= 1.0 - 1.0e-14
                for i in 1:n
                    d = 0.0
                    for j in 1:n
                        d += sq.D[n, j] * theta[ids[(j - 1) * n + i]]
                    end
                    if weak_base
                        xw = x0 + 0.5 * (sq.xi[i] + 1.0) * hx
                        Tw = semquad_base_T(pr, 1.0) + theta[ids[(n - 1) * n + i]]
                        kq = (k_T ? (kf::Function)(xw, 1.0, Tw) : (kf::Function)(xw, 1.0))::Float64
                        st += 0.5 * hx * sq.w[i] * kq * (semquad_base_gradient(pr, 1.0) + d * (2.0 / h))
                    else
                        st += 0.5 * hx * sq.w[i] * d * (2.0 / h)
                    end
                end
            end
            if bot_fixed && y0 <= 1.0e-14
                for i in 1:n
                    d = 0.0
                    for j in 1:n
                        d += sq.D[1, j] * theta[ids[(j - 1) * n + i]]
                    end
                    if weak_base
                        xw = x0 + 0.5 * (sq.xi[i] + 1.0) * hx
                        Tw = semquad_base_T(pr, 0.0) + theta[ids[i]]
                        kq = (k_T ? (kf::Function)(xw, 0.0, Tw) : (kf::Function)(xw, 0.0))::Float64
                        sb += 0.5 * hx * sq.w[i] * kq * (semquad_base_gradient(pr, 0.0) + d * (2.0 / h))
                    else
                        sb += 0.5 * hx * sq.w[i] * d * (2.0 / h)
                    end
                end
            end
            if side_fixed
                if x0 + hx >= sq.Lx - 1.0e-14
                    for j in 1:n
                        d = 0.0
                        for i in 1:n
                            d += sq.D[n, i] * theta[ids[(j - 1) * n + i]]
                        end
                        if weak_base
                            yw = y0 + 0.5 * (sq.xi[j] + 1.0) * h
                            Tw = semquad_base_T(pr, yw) + theta[ids[(j - 1) * n + n]]
                            kq = (k_T ? (kf::Function)(sq.Lx, yw, Tw) : (kf::Function)(sq.Lx, yw))::Float64
                            s_sides += 0.5 * h * sq.w[j] * kq * (d * (2.0 / hx))
                        else
                            s_sides += 0.5 * h * sq.w[j] * d * (2.0 / hx)
                        end
                    end
                end
                if x0 <= 1.0e-14
                    for j in 1:n
                        d = 0.0
                        for i in 1:n
                            d += sq.D[1, i] * theta[ids[(j - 1) * n + i]]
                        end
                        if weak_base
                            yw = y0 + 0.5 * (sq.xi[j] + 1.0) * h
                            Tw = semquad_base_T(pr, yw) + theta[ids[(j - 1) * n + 1]]
                            kq = (k_T ? (kf::Function)(0.0, yw, Tw) : (kf::Function)(0.0, yw))::Float64
                            s_sides -= 0.5 * h * sq.w[j] * kq * (d * (2.0 / hx))
                        else
                            s_sides -= 0.5 * h * sq.w[j] * d * (2.0 / hx)
                        end
                    end
                end
            end
        end
    end
    if !top_fixed
        st = _semquad_thermal_wall_flux(sq, pr, theta, :top; var_k=weak_base)
    end
    if !bot_fixed
        raw_bot = _semquad_thermal_wall_flux(sq, pr, theta, :bottom; var_k=weak_base)
        sb = weak_base ? -raw_bot : raw_bot
    end
    flux_tot = side_fixed ? (st - sb + s_sides) : (st - sb)
    return (theta_int=theta_int, latent_int=latent_int,
            enthalpy=theta_int + latent_int,
            flux_top=st, flux_bot=sb, flux=flux_tot,
            heating=heating, base_adv=base_adv,
            latent_src=(use_lat ? (latent_bal ? latent_src : nothing) : 0.0),
            latent_adv=(use_lat ? (latent_bal ? latent_adv : nothing) : 0.0),
            latent_dgdt=(use_lat ? (latent_bal ? latent_src + latent_adv : nothing) : 0.0),
            u_grad_theta=(use_lat ? (latent_bal ? u_grad_theta : nothing) : 0.0))
end

function _semquad_heat_budget_mapped(g::AbstractGeometry, sq::SemQuad,
                                     qt::Quadtree, pr::Params,
                                     theta::Vector{Float64};
                                     phases::Vector{PhaseTransition}=PhaseTransition[],
                                     ux::Union{Nothing,Vector{Float64}}=nothing,
                                     uz::Union{Nothing,Vector{Float64}}=nothing,
                                     eta_fun::Union{Nothing,Function}=nothing,
                                     dissipation_fun::Union{Nothing,Function}=nothing,
                                     t::Float64=0.0,
                                     heating_scale::Float64=1.0,
                                     rho_cp_fun::Union{Nothing,Function}=nothing,
                                     alpha_rho_fun::Union{Nothing,Function}=nothing)
    p = sq.p
    n = p + 1
    fd = make_fedata(p, p - 1)
    L = pr.latent_L
    use_lat = semquad_latent_active(pr, phases)
    per_phase = pr.latent_mode === :per_phase
    lcoef = use_lat ? semquad_latent_coefficients(pr, phases) : Float64[]
    H_base_m = pr.refstate === nothing ? pr.H : 0.0
    weak_base = (pr.k_fun !== nothing) || _geom_weak_base(g)
    var_H = pr.H_fun !== nothing
    H_takes_t = var_H && applicable(pr.H_fun, 0.0, 0.0, 0.0)
    theta_int = 0.0
    latent_int = 0.0
    latent_src = 0.0
    latent_adv = 0.0
    u_grad_theta = 0.0
    heating = 0.0
    base_adv = 0.0
    latent_bal = use_lat && ux !== nothing && uz !== nothing
    need_u = pr.heating_adiabatic || pr.heating_dissipation ||
             ux !== nothing || uz !== nothing
    need_u && (ux === nothing || uz === nothing) &&
        throw(ArgumentError("semquad_heat_budget needs ux and uz for the " *
                            "adiabatic / viscous heating / base advection"))
    has_ar_fun = alpha_rho_fun !== nothing
    diss_takes_ephi = (g isa AxisymmetricShell) && dissipation_fun !== nothing &&
                      applicable(dissipation_fun, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    for lf in sq.leaves
        m = leaf_metric(g, sq, lf, fd)
        ids = sq.elem[lf]
        for qy in 1:fd.nq, qx in 1:fd.nq
            w = quad_measure(m, fd, qx, qy)
            x, y = quad_point(m, sq, lf, fd, qx, qy)
            h = height(g, x, y)
            thq = 0.0
            uxq = 0.0
            uzq = 0.0
            dth_dx = 0.0
            dth_dy = 0.0
            dux_dx = 0.0
            dux_dy = 0.0
            duz_dx = 0.0
            duz_dy = 0.0
            for j in 1:n, i in 1:n
                k = (j - 1) * n + i
                b = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                thq += theta[ids[k]] * b
                if need_u
                    # both components: `upward_velocity` needs the full `u`.
                    uxq += ux[ids[k]] * b
                    uzq += uz[ids[k]] * b
                end
                if latent_bal
                    gx, gz = basis_grad(m, fd, qx, qy, i, j)
                    dth_dx += theta[ids[k]] * gx
                    dth_dy += theta[ids[k]] * gz
                end
                if pr.heating_dissipation
                    gx, gz = basis_grad(m, fd, qx, qy, i, j)
                    dux_dx += ux[ids[k]] * gx
                    dux_dy += ux[ids[k]] * gz
                    duz_dx += uz[ids[k]] * gx
                    duz_dy += uz[ids[k]] * gz
                end
            end
            # directional velocity of the mapped geometry (GEOM_DESIGN §6.4).
            ugh = need_u ? upward_velocity(g, x, y, uxq, uzq) : 0.0
            theta_int += w * thq
            # Stage 0.5b1: the geometry's conductive base state (radial log/H on
            # the annulus; the historical quadratic-in-`h` on the validation
            # maps), not the Cartesian profile evaluated at `h`.
            T = semquad_base_T(pr, g, x, y) + thq
            Tb = semquad_base_T(pr, g, x, y)
            if use_lat
                gg = 0.0
                gz_u = 0.0
                gt_ug = 0.0
                ugrad_th = latent_bal ? (uxq * dth_dx + uzq * dth_dy) : 0.0
                ugrad = latent_bal ? (ugrad_th + ugh * semquad_base_gradient(pr, g, x, y)) : 0.0
                if per_phase
                    for i in eachindex(phases)
                        pt = phases[i]
                        lc = lcoef[i]
                        gg += lc * (phase_gamma(pt, h, T) - phase_gamma(pt, h, Tb))
                        if latent_bal
                            gz_u += lc * phase_dgamma_dz(pt, h, T) * ugh
                            gt_ug += lc * phase_dgamma_dT(pt, h, T) * ugrad
                        end
                    end
                    latent_int += w * gg
                else
                    for pt in phases
                        gg += phase_gamma(pt, h, T) - phase_gamma(pt, h, Tb)
                        if latent_bal
                            gz_u += L * phase_dgamma_dz(pt, h, T) * ugh
                            gt_ug += L * phase_dgamma_dT(pt, h, T) * ugrad
                        end
                    end
                    latent_int += w * L * gg
                end
                if latent_bal
                    latent_src += w * gz_u
                    latent_adv += w * gt_ug
                end
            end
            # Align heating-source branches with `energy_kernel_mapped.jl` (`V5-P1-16`, `V6-P0-10`).
            if weak_base
                H_eff = var_H ? (H_takes_t ? (pr.H_fun::Function)(x, y, t) :
                                 (pr.H_fun::Function)(x, y))::Float64 :
                        pr.H * heating_scale
                heating += w * H_eff
            elseif var_H
                Hv = (H_takes_t ? (pr.H_fun::Function)(x, y, t) :
                      (pr.H_fun::Function)(x, y))::Float64
                heating += w * (Hv - H_base_m)
            elseif pr.refstate !== nothing
                pr.H != 0.0 && (heating += w * (pr.H * heating_scale))
            elseif heating_scale != 1.0 && pr.H != 0.0
                heating += w * (pr.H * (heating_scale - 1.0))
            end
            if pr.rho_heating
                heating += w * (-T * pr.H * heating_scale)
            end
            if pr.Di > 0.0 && (pr.heating_adiabatic || pr.heating_dissipation)
                if pr.heating_adiabatic
                    if has_ar_fun
                        ar_ad = (alpha_rho_fun::Function)(x, y, T)::Float64
                        heating += w * (-pr.Di * ar_ad * T * ugh)
                    else
                        rho_ad = (pr.refstate === nothing ? 1.0 :
                                  semquad_rho(pr.refstate, h) *
                                  semquad_alpha(pr.refstate, h))::Float64
                        heating += w * (-pr.Di * rho_ad * T * ugh)
                    end
                end
                if pr.heating_dissipation
                    if dissipation_fun === nothing
                        exz = 0.5 * (dux_dy + duz_dx)
                        if g isa AxisymmetricShell
                            ephi = uxq / x
                            eed = dux_dx^2 + duz_dy^2 + ephi^2 + 2.0 * exz^2
                            if pr.deviatoric
                                eed -= (1.0 / 3.0) * (dux_dx + duz_dy + ephi)^2
                            end
                        else
                            eed = dux_dx^2 + duz_dy^2 + 2.0 * exz^2
                            if pr.deviatoric
                                eed -= (1.0 / 3.0) * (dux_dx + duz_dy)^2
                            end
                        end
                        eta_q = (eta_fun === nothing ? 1.0 : eta_fun(x, y))::Float64
                        heating += w * (pr.Di / pr.Ra) * 2.0 * eta_q * eed
                    else
                        phi_q = if diss_takes_ephi
                            ephi = x > 1.0e-12 ? (uxq / x) : dux_dx
                            dissipation_fun(x, y, dux_dx, dux_dy, duz_dx, duz_dy, ephi)::Float64
                        else
                            dissipation_fun(x, y, dux_dx, dux_dy, duz_dx, duz_dy)::Float64
                        end
                        heating += w * (pr.Di / pr.Ra) * phi_q
                    end
                end
            end
            if need_u
                base_adv += w * ugh * semquad_base_gradient(pr, g, x, y)
            end
            use_lat && (u_grad_theta += w * ugrad_th)
        end
    end
    # Wall fluxes with the mapped outward normal, in the box's "positive upward"
    # convention (`flux_top = int_top q_n dS`, `flux_bot = -int_bot q_n dS`,
    # where `q_n = k dT/dn` under `weak_base` and `dtheta/dn` otherwise; `V6-P0-10`).
    sideb, sidet = nu_wall_sides(g)
    kf = pr.k_fun === nothing ? ((x, y) -> 1.0) : pr.k_fun
    st = if pr.top_thermal === :fixed
        weak_base ? _semquad_wall_flux_k(g, sq, theta, sidet, pr, kf)[1] :
                    _semquad_wall_flux(g, sq, theta, sidet)[1]
    else
        _semquad_thermal_wall_flux(sq, pr, theta, :top; var_k=weak_base)
    end
    sb = if pr.bot_thermal === :fixed
        f_bot = weak_base ? _semquad_wall_flux_k(g, sq, theta, sideb, pr, kf)[1] :
                            _semquad_wall_flux(g, sq, theta, sideb)[1]
        -f_bot
    else
        raw_bot = _semquad_thermal_wall_flux(sq, pr, theta, :bottom; var_k=weak_base)
        weak_base ? -raw_bot : raw_bot
    end
    side_fixed = pr.side_thermal === :fixed && !_geom_periodic(g)
    s_sides = 0.0
    if side_fixed
        sidel, sider = (sideb === :xminus || sidet === :xminus) ?
                       (:yminus, :yplus) : (:xminus, :xplus)
        if weak_base
            s_sides = _semquad_wall_flux_k(g, sq, theta, sidel, pr, kf)[1] +
                      _semquad_wall_flux_k(g, sq, theta, sider, pr, kf)[1]
        else
            s_sides = _semquad_wall_flux(g, sq, theta, sidel)[1] +
                      _semquad_wall_flux(g, sq, theta, sider)[1]
        end
    end
    flux_tot = side_fixed ? (st - sb + s_sides) : (st - sb)
    return (theta_int=theta_int, latent_int=latent_int,
            enthalpy=theta_int + latent_int,
            flux_top=st, flux_bot=sb, flux=flux_tot,
            heating=heating, base_adv=base_adv,
            latent_src=(use_lat ? (latent_bal ? latent_src : nothing) : 0.0),
            latent_adv=(use_lat ? (latent_bal ? latent_adv : nothing) : 0.0),
            latent_dgdt=(use_lat ? (latent_bal ? latent_src + latent_adv : nothing) : 0.0),
            u_grad_theta=(use_lat ? (latent_bal ? u_grad_theta : nothing) : 0.0))
end

