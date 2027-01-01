# Exact constrained-residual diagnostic (box and mapped base
# curvature integral).
"""
    _semquad_base_curvature_integral(g, sq, pr) -> Float64

Volume integral of the mapped base-state Laplacian `lap(Tbar(h))` (plus the
absorbed `+H` for the Boussinesq base), `int _mapped_base_curvature dV`, on the
quadrature the mapped diagnostics use.  This is the term the mapped energy
assembly adds as a source and the mapped entropy-viscosity residual subtracts;
the mapped exact residual of [`semquad_exact_residual`](@ref) must subtract it
from its identity.  It is identically zero on the box (`|grad h| = 1`,
`lap y = 0`), which is why the box body does not evaluate it.  Mapped-only.
"""
function _semquad_base_curvature_integral(g::AbstractGeometry, sq::SemQuad,
                                          pr::Params)
    p = sq.p
    fd = make_fedata(p, p - 1)
    s = 0.0
    for lf in sq.leaves
        m = leaf_metric(g, sq, lf, fd)
        for qy in 1:fd.nq, qx in 1:fd.nq
            x, y = quad_point(m, sq, lf, fd, qx, qy)
            s += quad_measure(m, fd, qx, qy) * _mapped_base_curvature(pr, g, x, y)
        end
    end
    return s
end

# Weighted base-state advection integral matching `assemble_semquad_energy`
# (`(1 + lat_cp) * rho * (u_adv . grad Tbar)`) for `semquad_exact_residual` (`V5-P1-17`).
function _semquad_weighted_base_advection_integral(
        sq::SemQuad, pr::Params, ux::Vector{Float64}, uz::Vector{Float64},
        theta_n::Vector{Float64}, theta_lat::Vector{Float64},
        phases::Vector{PhaseTransition}, rho_ref::Union{Nothing,Function},
        ux_mesh::Union{Nothing,Vector{Float64}},
        uz_mesh::Union{Nothing,Vector{Float64}})
    g = sq.geom
    is_box = g isa CartesianBox
    n = sq.p + 1
    fd = make_fedata(sq.p, sq.p - 1)
    use_lat = semquad_latent_active(pr, phases)
    lcoef = use_lat ? semquad_latent_coefficients(pr, phases) : Float64[]
    need_rho_T = pr.rho_heating || pr.rho_cp
    has_xm = ux_mesh !== nothing
    has_zm = uz_mesh !== nothing
    total = 0.0
    for lf in sq.leaves
        ids = sq.elem[lf]
        lm = is_box ? nothing : leaf_metric(g, sq, lf, fd)
        hx = is_box ? leaf_hx(sq, lf[1]) : 0.0
        hy = is_box ? leaf_hy(sq, lf[1]) : 0.0
        x0 = is_box ? lf[2] * hx : 0.0
        y0 = is_box ? lf[3] * hy : 0.0
        for qy in 1:fd.nq, qx in 1:fd.nq
            if is_box
                x = x0 + 0.5 * (fd.gl_x[qx] + 1.0) * hx
                y = y0 + 0.5 * (fd.gl_x[qy] + 1.0) * hy
                w = 0.25 * hx * hy * fd.gl_w[qx] * fd.gl_w[qy]
                h = y
            else
                x, y = quad_point(lm::MappedLeafMetric, sq, lf, fd, qx, qy)
                w = quad_measure(lm::MappedLeafMetric, fd, qx, qy)
                h = height(g, x, y)
            end
            uxq = 0.0; uzq = 0.0; uxmq = 0.0; uzmq = 0.0
            thn_q = 0.0; thl_q = 0.0
            @inbounds for j in 1:n, i in 1:n
                b = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                gid = ids[(j - 1) * n + i]
                uxq += b * ux[gid]
                uzq += b * uz[gid]
                has_xm && (uxmq += b * (ux_mesh::Vector{Float64})[gid])
                has_zm && (uzmq += b * (uz_mesh::Vector{Float64})[gid])
                need_rho_T && (thn_q += b * theta_n[gid])
                use_lat && (thl_q += b * theta_lat[gid])
            end
            ux_adv = has_xm ? (uxq - uxmq) : uxq
            uz_adv = has_zm ? (uzq - uzmq) : uzq
            Tb = is_box ? semquad_base_T(pr, y) : semquad_base_T(pr, g, x, y)
            rho = if need_rho_T
                max(1.0 - (Tb + thn_q), 1.0e-6)
            else
                (rho_ref === nothing ? 1.0 : Float64(rho_ref(h)))
            end
            lat_cp = 0.0
            if use_lat
                Tl = Tb + thl_q
                @inbounds for i in eachindex(phases)
                    lat_cp += lcoef[i] * phase_dgamma_dT(phases[i], h, Tl)
                end
            end
            u_dot_gT = if is_box
                uz_adv * semquad_base_gradient(pr, y)
            else
                ghx, ghy = grad_height(g, x, y)
                (ux_adv * ghx + uz_adv * ghy) * semquad_base_gradient(pr, g, x, y)
            end
            total += w * ((1.0 + lat_cp) * rho) * u_dot_gT
        end
    end
    return total
end

"""
    semquad_exact_residual(sq, qt, pr, theta, theta_n, theta_nm1, ux, uz,
                           dt, dt_prev, firststep, ev_field; advection=:skew,
                           phases=PhaseTransition[], latent_theta=nothing,
                           eta_fun=nothing)

The **exact** residual of the quoted pointwise Nusselt pair against the scheme's
own discrete identity (eq. `(ID1)`):

    R = F_pt - (dH/dt + sum(C theta) + Ibase + latent_src)
    F_pt = flux_top - flux_bot,   dH/dt = 1'(ca M theta - cb M theta_n + cc M theta_nm1)

where `M, K, C` are rebuilt with the *same* operator the step used (the stored
elementwise EV field and the same apparent-capacity temperature) and
`ca/cb/cc` are the BDF2 coefficients of that step.  `R/A` is in Nusselt units.
It vanishes (to the linear solver's floor) for the time-step CBF and is `O(h)`
for the pointwise pair, so a non-zero `R/A` at a transient state is a property
of the pointwise family, **not** an error of the run; the historical `closure`
column is a different
quantity and does not close for any definition (NUSSELT_AUDIT §4).

`theta_n`/`theta_nm1` are the two previous BDF2 levels of the step that produced
`theta`; `ev_field` is the elementwise EV field of that step (`nothing` when
`ev == 0`), so the operator is the one that produced the state and no EV field
is recomputed.  `latent_theta` is the temperature at which the step evaluated
the apparent capacity (`nothing` means `theta_n`, the lagged/default choice);
pass it explicitly when `maxpic > 1`, where it is the last iterate.

Returns a named tuple with `R`, `R_over_A = R / total_area(qt)` and the terms of
the identity (`flux`, `dHdt`, `sumC`, `Ibase`, `latent_src`, `rhs`).  This is a
pure diagnostic: no solver path calls it unless the caller asks for it (the
driver's opt-in `extdiag=true`).
"""
function semquad_exact_residual(sq::SemQuad, qt::Quadtree, pr::Params,
                                theta::Vector{Float64},
                                theta_n::Vector{Float64},
                                theta_nm1::Vector{Float64},
                                ux::Vector{Float64}, uz::Vector{Float64},
                                dt::Float64, dt_prev::Float64,
                                firststep::Bool,
                                ev_field::Union{Nothing,Vector{Float64}};
                                advection::Symbol=:skew,
                                phases::Vector{PhaseTransition}=PhaseTransition[],
                                latent_theta::Union{Nothing,Vector{Float64}}=nothing,
                                eta_fun::Union{Nothing,Function}=nothing,
                                dissipation_fun::Union{Nothing,Function}=nothing,
                                t::Real=0.0,
                                heating_scale::Union{Nothing,Real}=nothing,
                                ux_mesh::Union{Nothing,Vector{Float64}}=nothing,
                                uz_mesh::Union{Nothing,Vector{Float64}}=nothing)
    tf = Float64(t)
    isfinite(tf) || throw(ArgumentError("semquad_exact_residual: t must be finite (got $t)"))
    hs = if heating_scale !== nothing
        hsf = Float64(heating_scale)
        isfinite(hsf) || throw(ArgumentError("semquad_exact_residual: heating_scale must be finite (got $heating_scale)"))
        hsf
    elseif isfinite(pr.H_half_life)
        exp(-log(2.0) * tf / pr.H_half_life)
    else
        1.0
    end
    rho_ref = (pr.rho_ref_weight && pr.refstate !== nothing) ?
              (y -> semquad_rho(pr.refstate, y) * semquad_cp(pr.refstate, y)) : nothing
    M, K, C, F = assemble_semquad_energy(sq, qt, pr, ux, uz;
                                         advection=advection,
                                         theta=theta_n,
                                         theta_lat=latent_theta,
                                         phases=phases,
                                         rho_heating=pr.rho_heating,
                                         rho_cp=pr.rho_cp,
                                         heating_adiabatic=pr.heating_adiabatic,
                                         heating_dissipation=pr.heating_dissipation,
                                         eta_fun=eta_fun,
                                         dissipation_fun=dissipation_fun,
                                         rho_ref=rho_ref,
                                         heating_scale=hs,
                                         ux_mesh=ux_mesh,
                                         uz_mesh=uz_mesh,
                                         ev=0.0, ev_field=ev_field)
    # The BDF2 mass coefficients of the step that produced `theta` (the first
    # step is backward Euler, cc == 0).
    if firststep
        ca = 1.0 / dt; cb = 1.0 / dt; cc = 0.0
    else
        w = dt / dt_prev
        ca = (2.0 * w + 1.0) / (1.0 + w) / dt
        cb = (1.0 + w) / dt
        cc = w * w / (1.0 + w) / dt
    end
    dHdt = sum(M * (ca .* theta .- cb .* theta_n .+ cc .* theta_nm1))
    sumC = sum(C * theta)
    bud = semquad_heat_budget(sq, qt, pr, theta; phases=phases, ux=ux, uz=uz,
                              eta_fun=eta_fun, dissipation_fun=dissipation_fun,
                              t=tf, heating_scale=hs)
    g = sq.geom
    weak_base = (pr.k_fun !== nothing) || _geom_weak_base(g)
    # `assemble_semquad_energy` evaluates `rho_heating`, `heating_adiabatic`,
    # `H_fun`, `refstate + H`, and `H_half_life` decay at `theta_n` (`V5-P1-17`).
    need_heat = pr.rho_heating || pr.H_fun !== nothing ||
                (pr.refstate !== nothing && pr.H != 0.0) ||
                (hs != 1.0 && pr.H != 0.0) ||
                (pr.Di > 0.0 && (pr.heating_adiabatic || pr.heating_dissipation))
    heating_int = if need_heat
        semquad_heat_budget(sq, qt, pr, theta_n; phases=PhaseTransition[],
                            ux=ux, uz=uz, eta_fun=eta_fun,
                            dissipation_fun=dissipation_fun,
                            t=tf, heating_scale=hs).heating
    else
        0.0
    end
    # On `weak_base` geometries (`FreeSurfaceBox`, `FreeSurfaceAnnulus`, or
    # `k_fun !== nothing`), `assemble_semquad_energy` adds `+H_eff` directly
    # (without subtracting `H_base` and without `_mapped_base_curvature`, because
    # `lap(Tbar)` is integrated by parts into `-grad(phi).grad(Tbar)`, whose sum
    # over all basis functions is zero).
    if weak_base && pr.refstate === nothing && pr.H != 0.0
        heating_int += pr.H * total_measure(g, sq)
    end
    use_lat = semquad_latent_active(pr, phases)
    th_lat_use = latent_theta === nothing ? theta_n : latent_theta
    need_w_ibase = pr.rho_heating || pr.rho_cp || rho_ref !== nothing ||
                   use_lat || ux_mesh !== nothing || uz_mesh !== nothing
    Ibase = need_w_ibase ?
            _semquad_weighted_base_advection_integral(
                sq, pr, ux, uz, theta_n, th_lat_use, phases, rho_ref,
                ux_mesh, uz_mesh) :
            semquad_base_advection_integral(sq, qt, pr, ux, uz)
    latent_src = if !use_lat
        0.0
    elseif th_lat_use === theta
        bud.latent_src === nothing ? 0.0 : bud.latent_src
    else
        ls_v = semquad_heat_budget(sq, qt, pr, th_lat_use; phases=phases,
                                   ux=ux, uz=uz, eta_fun=eta_fun,
                                   dissipation_fun=dissipation_fun,
                                   t=tf, heating_scale=hs).latent_src
        ls_v === nothing ? 0.0 : ls_v
    end
    rhs = dHdt + sumC + Ibase + latent_src - heating_int
    # A non-weak-base mapped geometry's assembled source carries the physical
    # Laplacian of the base state `lap(Tbar(h))` (`_mapped_base_curvature`),
    # which is identically zero on the box (|grad h| = 1, lap y = 0) but not on
    # a curved map; the box body keeps the historical `rhs` bit for bit.
    if !weak_base
        if !(g isa CartesianBox)
            rhs -= _semquad_base_curvature_integral(g, sq, pr)
        elseif pr.refstate !== nothing
            # With an adiabatic reference state, the box energy assembly adds
            # `+semquad_base_laplacian(pr, y)` to `F`, so the exact identity
            # subtracts its volume integral just like the mapped path above.
            # `refstate === nothing` skips this branch verbatim (bit-identical).
            fd_c = make_fedata(sq.p, sq.p - 1)
            curv_box = 0.0
            for lf in sq.leaves
                hx = leaf_hx(sq, lf[1]); hy = leaf_hy(sq, lf[1])
                y0 = lf[3] * hy
                for qy in 1:fd_c.nq, qx in 1:fd_c.nq
                    y = y0 + 0.5 * (fd_c.gl_x[qy] + 1.0) * hy
                    w = 0.25 * hx * hy * fd_c.gl_w[qx] * fd_c.gl_w[qy]
                    curv_box += w * semquad_base_laplacian(pr, y)
                end
            end
            rhs -= curv_box
        end
    end
    # The `R/A` normalisation is the Nusselt-unit "area": the box keeps
    # `total_area(qt)` bit for bit (height 1 makes the area equal the wall
    # length); a mapped geometry uses the top wall's physical measure
    # (`_nusselt_area`, GEOM_DESIGN §6.6).
    area = _nusselt_area(sq, qt)
    R = bud.flux - rhs
    return (R=R, R_over_A=R / area, flux=bud.flux, dHdt=dHdt, sumC=sumC,
            Ibase=Ibase, latent_src=latent_src, rhs=rhs, area=area)
end

