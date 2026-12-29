# Energy budget diagnostics: work/dissipation, heat budget with the
# latent/adiabatic terms (box + mapped twins).
"""
    semquad_work_dissipation(sq, qt, pr, theta, ux, uz, eta_fun)

Volume integrals of the buoyancy work and the viscous dissipation,

    W = int rho_bar T u_z dV,    T = Tbar + theta
    U = int 2 eta edot:edot dV,

both in the nondimensional units of this solver (Ra multiplies the buoyancy, so the
mechanical balance of the continuous problem is `Ra * W = U`).  `eta_fun(x,y)`
must return the viscosity used by the Stokes solve at that point.
`rho_multiplier` is the density hook (`Params.rho_multiplier`): when given, the
density of `W` is `rho_bar(x,y) = rho(y) * rho_multiplier(x,y)`, the same
density the buoyancy load uses, so `Ra*W = U` stays the balance of the solve;
`nothing` (default) leaves the integral bit-identical.

These are the `W` and `U` entries of Tosi et al. (2015), Table 2, where the
dissipation is tabulated as `U/Ra` so that the two numbers are comparable.
"""
function semquad_work_dissipation(sq::SemQuad, qt::Quadtree, pr::Params,
                                  theta::Vector{Float64},
                                  ux::Vector{Float64}, uz::Vector{Float64},
                                  eta_fun::Function;
                                  rho_multiplier::Union{Nothing,Function}=pr.rho_multiplier,
                                  dissipation_fun::Union{Nothing,Function}=nothing)
    g = sq.geom
    g isa CartesianBox ||
        return _semquad_work_dissipation_mapped(g, sq, qt, pr, theta, ux, uz,
                                                eta_fun;
                                                rho_multiplier=rho_multiplier,
                                                dissipation_fun=dissipation_fun)
    p = sq.p
    n = p + 1
    fd = make_fedata(p, p - 1)
    W = 0.0
    W_th = 0.0
    all_one = true
    U = 0.0
    for lf in sq.leaves
        hx = leaf_hx(sq, lf[1]); hy = leaf_hy(sq, lf[1])
        x0 = lf[2] * hx; y0 = lf[3] * hy
        ids = sq.elem[lf]
        for qy in 1:fd.nq, qx in 1:fd.nq
            w = 0.25 * hx * hy * fd.gl_w[qx] * fd.gl_w[qy]
            x = x0 + 0.5 * (fd.gl_x[qx] + 1.0) * hx
            y = y0 + 0.5 * (fd.gl_x[qy] + 1.0) * hy
            thq = 0.0; uzq = 0.0
            dux_dx = 0.0; dux_dy = 0.0; duz_dx = 0.0; duz_dy = 0.0
            for j in 1:n, i in 1:n
                k = (j - 1) * n + i
                b = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                thq += theta[ids[k]] * b
                uzq += uz[ids[k]] * b
                dux_dx += ux[ids[k]] * fd.dphi_v[i, qx] * fd.phi_v[j, qy] * (2.0 / hx)
                dux_dy += ux[ids[k]] * fd.phi_v[i, qx] * fd.dphi_v[j, qy] * (2.0 / hy)
                duz_dx += uz[ids[k]] * fd.dphi_v[i, qx] * fd.phi_v[j, qy] * (2.0 / hx)
                duz_dy += uz[ids[k]] * fd.phi_v[i, qx] * fd.dphi_v[j, qy] * (2.0 / hy)
            end
            # Full temperature T = Tbar(y) + theta (Tbar is the reference
            # adiabat when one is set), weighted by the reference density: the
            # ALA buoyancy work is int rho(y) T u_z dV, and with div(rho u)=0 the
            # adiabatic part integrates to zero, so this is also int rho theta
            # u_z.  Without a reference state both reduce to int T u_z.
            T = semquad_base_T(pr, y) + thq
            # `semquad_rho` reads a `Union{Nothing,Function}` field, so the
            # ternary is typed `Any` without the assertion (the else branch is
            # `rs.rho_fun(z)`); `W` then becomes `Any` and every quadrature
            # point boxes `W += ...` (measured: 5.04 MB per 5 blob steps,
            # `--track-allocation=user`, semquaddiagnostics.jl:244).
            rho_w = (pr.refstate === nothing ? 1.0 :
                     semquad_rho(pr.refstate, y) *
                     semquad_alpha(pr.refstate, y))::Float64
            # Density hook: the buoyancy load is `Ra rho(y) alpha(y) rho_multiplier(x,y) theta`,
            # so a spatially varying `rho_multiplier` must weight `theta` (not `Tbar + theta`,
            # since `int rho_multiplier(x,y) Tbar(y) u_z dV != 0`).  When `rho_multiplier` is
            # `nothing` or identically `1.0` everywhere, keep the exact historical `T = Tbar + theta`
            # sequence for G122/G188/G248 bitwise identity.
            if rho_multiplier === nothing
                W += w * rho_w * T * uzq
            else
                rm = Float64((rho_multiplier::Function)(x, y))::Float64
                if all_one
                    if rm == 1.0
                        W += w * rho_w * T * uzq
                    else
                        all_one = false
                    end
                end
                W_th += w * (rho_w * rm) * thq * uzq
            end
            if dissipation_fun === nothing
                exx = dux_dx
                ezz = duz_dy
                exz = 0.5 * (dux_dy + duz_dx)
                eed = exx^2 + ezz^2 + 2.0 * exz^2       # edot:edot
                if pr.deviatoric
                    # ASPECT's 3-D deviatoric projection used on a 2-D flow:
                    # eps_d:eps_d = eps:eps - (1/3) div(u)^2
                    eed -= (1.0 / 3.0) * (exx + ezz)^2
                end
                eta = eta_fun(x, y)
                U += w * 2.0 * eta * eed
            else
                U += w * (dissipation_fun(x, y, dux_dx, dux_dy, duz_dx, duz_dy)::Float64)
            end
        end
    end
    # volume means: identity on the unit square (area == 1 exactly) and keeps
    # the Tosi table comparison and Ra*W = U meaningful for Lx != 1
    A = total_area(qt)
    W_out = (rho_multiplier === nothing || all_one) ? W : W_th
    return W_out / A, U / A
end

function _semquad_work_dissipation_mapped(g::AbstractGeometry, sq::SemQuad,
                                          qt::Quadtree, pr::Params,
                                          theta::Vector{Float64},
                                          ux::Vector{Float64},
                                          uz::Vector{Float64},
                                          eta_fun::Function;
                                          rho_multiplier::Union{Nothing,Function}=pr.rho_multiplier,
                                          dissipation_fun::Union{Nothing,Function}=nothing)
    p = sq.p
    n = p + 1
    fd = make_fedata(p, p - 1)
    W = 0.0
    W_th = 0.0
    all_one = true
    U = 0.0
    diss_takes_ephi = (g isa AxisymmetricShell) && dissipation_fun !== nothing &&
                      applicable(dissipation_fun, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    # On deformed `FreeSurfaceBox` / `FreeSurfaceAnnulus`, gravity acts along
    # `_buoyancy_up_dir` (`(0, 1)` or `e_r`), which is NOT parallel to `grad h`;
    # hence `Tbar(h) * _buoyancy_up_dir` has nonzero curl and adds a spurious
    # non-conservative integral absent from `_semquad_buoyancy_load` (`V4-P1-01`).
    # Use `thq` directly there while preserving `Tbar + thq` bitwise elsewhere.
    use_theta_only = g isa Union{FreeSurfaceBox,FreeSurfaceAnnulus}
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
            dux_dx = 0.0
            dux_dy = 0.0
            duz_dx = 0.0
            duz_dy = 0.0
            for j in 1:n, i in 1:n
                k = (j - 1) * n + i
                b = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                thq += theta[ids[k]] * b
                uxq += ux[ids[k]] * b
                uzq += uz[ids[k]] * b
                gx, gz = basis_grad(m, fd, qx, qy, i, j)
                dux_dx += ux[ids[k]] * gx
                dux_dy += ux[ids[k]] * gz
                duz_dx += uz[ids[k]] * gx
                duz_dy += uz[ids[k]] * gz
            end
            # The buoyancy work is the work of the buoyancy force along the
            # velocity, i.e. `rho T (u . grad h)` with `grad h` the upward
            # direction (GEOM_DESIGN §2.7/§6.4): the mapped `u_z`.
            # Stage 0.5b1: the geometry's conductive base state (radial log/H on
            # the annulus; the historical quadratic on the validation maps).
            T = use_theta_only ? thq : (semquad_base_T(pr, g, x, y) + thq)
            rho_w = (pr.refstate === nothing ? 1.0 :
                     semquad_rho(pr.refstate, h) *
                     semquad_alpha(pr.refstate, h))::Float64
            # Match `_semquad_buoyancy_load` (`src/driver/buoyancy.jl`): on
            # `FreeSurfaceBox` / `FreeSurfaceAnnulus`, gravity acts along
            # `_buoyancy_up_dir` (`(0, 1)` or `e_r`), not the deformed mesh
            # `grad_height` (`V4-P1-01`).
            upx, upz = _buoyancy_up_dir(g, x, y)
            ugh = uxq * upx + uzq * upz
            if rho_multiplier === nothing
                W += w * rho_w * T * ugh
            else
                rm = Float64((rho_multiplier::Function)(x, y))::Float64
                if all_one
                    if rm == 1.0
                        W += w * rho_w * T * ugh
                    else
                        all_one = false
                    end
                end
                W_th += w * (rho_w * rm) * thq * ugh
            end
            if dissipation_fun === nothing
                exx = dux_dx
                ezz = duz_dy
                exz = 0.5 * (dux_dy + duz_dx)
                if g isa AxisymmetricShell
                    ephi = uxq / x
                    eed = exx^2 + ezz^2 + ephi^2 + 2.0 * exz^2
                    if pr.deviatoric
                        eed -= (1.0 / 3.0) * (exx + ezz + ephi)^2
                    end
                else
                    eed = exx^2 + ezz^2 + 2.0 * exz^2
                    if pr.deviatoric
                        eed -= (1.0 / 3.0) * (exx + ezz)^2
                    end
                end
                eta = eta_fun(x, y)
                U += w * 2.0 * eta * eed
            else
                phi_q = if diss_takes_ephi
                    ephi = x > 1.0e-12 ? (uxq / x) : dux_dx
                    dissipation_fun(x, y, dux_dx, dux_dy, duz_dx, duz_dy, ephi)::Float64
                else
                    dissipation_fun(x, y, dux_dx, dux_dy, duz_dx, duz_dy)::Float64
                end
                U += w * phi_q
            end
        end
    end
    A = total_measure(g, sq, fd)
    W_out = (rho_multiplier === nothing || all_one) ? W : W_th
    return W_out / A, U / A
end

"""
    semquad_vep_energy_partition(sq, qt, pr, ux, uz, txx, tyy, txy,
                                 eta_v_fun, G, dt;
                                 tau_y_fun=nothing, eta_damper_fun=nothing,
                                 corotate=pr.maxwell_corot_load,
                                 corotation=pr.maxwell_corotation) -> NamedTuple

Volume-averaged mechanical power partition for a visco-elasto-plastic (VEP)
step on `CartesianBox` or any mapped geometry, integrating
[`vep_dissipation`](@ref) over all Gauss quadrature points:

    P_mech = (1/A) int tau_new : ehat dV = Phi_irr + dW_el,
    Phi_irr = Phi_visc + Phi_pl >= 0,

separating irreversible viscous (`Phi_visc`) and plastic (`Phi_pl`) shear
heating from reversible elastic strain-energy storage (`dW_el`).

`eta_v_fun`, `G`, `tau_y_fun`, and `eta_damper_fun` may each be a constant
`Real` or a spatial closure `(x, y) -> Real` (in solver nondimensional units,
i.e. divided by `pr.eta_ref` when `pr.eta_ref != 1`).  Returns
`(Phi_irr, Phi_visc, Phi_pl, dW_el, P_mech, area, balance)`.
"""
function semquad_vep_energy_partition(sq::SemQuad, qt::Quadtree, pr::Params,
                                      ux::Vector{Float64}, uz::Vector{Float64},
                                      txx::Vector{Float64}, tyy::Vector{Float64},
                                      txy::Vector{Float64},
                                      eta_v_fun, G, dt::Float64;
                                      tau_y_fun=nothing,
                                      eta_damper_fun=nothing,
                                      corotate::Bool=pr.maxwell_corot_load,
                                      corotation::Symbol=pr.maxwell_corotation)
    N = sq.N
    (length(ux) == N && length(uz) == N &&
     length(txx) == N && length(tyy) == N && length(txy) == N) ||
        throw(ArgumentError("semquad_vep_energy_partition: field lengths must match sq.N ($N)"))
    dt > 0.0 || throw(ArgumentError("semquad_vep_energy_partition requires dt > 0, got $dt"))
    corotation in (:linear, :exact) ||
        throw(ArgumentError("corotation must be :linear or :exact, got :$corotation"))
    g = sq.geom
    is_box = g isa CartesianBox
    is_axisym = g isa AxisymmetricShell
    use_exact = corotation === :exact
    p = sq.p
    n = p + 1
    fd = make_fedata(p, p - 1)
    Phi_irr = 0.0
    Phi_visc = 0.0
    Phi_pl = 0.0
    dW_el = 0.0
    P_mech = 0.0
    for lf in sq.leaves
        ids = sq.elem[lf]
        if is_box
            hx = leaf_hx(sq, lf[1]); hy = leaf_hy(sq, lf[1])
            x0 = lf[2] * hx; y0 = lf[3] * hy
            lm = nothing
        else
            hx = 0.0; hy = 0.0; x0 = 0.0; y0 = 0.0
            lm = leaf_metric(g, sq, lf, fd)
        end
        for qy in 1:fd.nq, qx in 1:fd.nq
            if is_box
                w = 0.25 * hx * hy * fd.gl_w[qx] * fd.gl_w[qy]
                x = x0 + 0.5 * (fd.gl_x[qx] + 1.0) * hx
                y = y0 + 0.5 * (fd.gl_x[qy] + 1.0) * hy
            else
                w = quad_measure(lm, fd, qx, qy)
                x, y = quad_point(lm, sq, lf, fd, qx, qy)
            end
            dux_dx = 0.0; dux_dy = 0.0; duz_dx = 0.0; duz_dy = 0.0; uxq = 0.0
            t_xx = 0.0; t_yy = 0.0; t_xy = 0.0
            @inbounds for j in 1:n, i in 1:n
                k = (j - 1) * n + i
                gid = ids[k]
                b = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                t_xx += txx[gid] * b
                t_yy += tyy[gid] * b
                t_xy += txy[gid] * b
                is_axisym && (uxq += ux[gid] * b)
                if is_box
                    gx = fd.dphi_v[i, qx] * fd.phi_v[j, qy] * (2.0 / hx)
                    gz = fd.phi_v[i, qx] * fd.dphi_v[j, qy] * (2.0 / hy)
                else
                    gx, gz = basis_grad(lm, fd, qx, qy, i, j)
                end
                dux_dx += ux[gid] * gx
                dux_dy += ux[gid] * gz
                duz_dx += uz[gid] * gx
                duz_dy += uz[gid] * gz
            end
            tr = if is_axisym
                ephi = x > 1.0e-12 ? (uxq / x) : dux_dx
                dux_dx + duz_dy + ephi
            else
                dux_dx + duz_dy
            end
            eh_xx = dux_dx - tr / 3.0
            eh_yy = duz_dy - tr / 3.0
            eh_xy = 0.5 * (dux_dy + duz_dx)
            if corotate
                wxy = 0.5 * (dux_dy - duz_dx)
                t_xx, t_yy, t_xy = use_exact ?
                    maxwell_stress_corotate_exact(t_xx, t_yy, t_xy, wxy, dt) :
                    maxwell_stress_corotate(t_xx, t_yy, t_xy, wxy, dt)
            end
            ev = eta_v_fun isa Function ? Float64(eta_v_fun(x, y)) : Float64(eta_v_fun)
            Gq = G isa Function ? Float64(G(x, y)) : Float64(G)
            ty = tau_y_fun === nothing ? Inf :
                 (tau_y_fun isa Function ? Float64(tau_y_fun(x, y)) : Float64(tau_y_fun))
            dm = eta_damper_fun === nothing ? 0.0 :
                 (eta_damper_fun isa Function ? Float64(eta_damper_fun(x, y)) : Float64(eta_damper_fun))
            vp = vep_dissipation(eh_xx, eh_yy, eh_xy, t_xx, t_yy, t_xy,
                                 ev, Gq, dt, ty; eta_damper=dm)
            Phi_irr += w * vp.phi_irr
            Phi_visc += w * vp.phi_visc
            Phi_pl += w * vp.phi_pl
            dW_el += w * vp.dW_el
            P_mech += w * vp.p_mech
        end
    end
    A = is_box ? total_area(qt) : total_measure(g, sq, fd)
    bal = (P_mech - (Phi_irr + dW_el)) /
          max(abs(P_mech), abs(Phi_irr) + abs(dW_el), 1.0e-300)
    return (Phi_irr=Phi_irr / A, Phi_visc=Phi_visc / A, Phi_pl=Phi_pl / A,
            dW_el=dW_el / A, P_mech=P_mech / A, area=A, balance=bal)
end
