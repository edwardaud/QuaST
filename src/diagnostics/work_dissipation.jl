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
                                  rho_multiplier::Union{Nothing,Function}=nothing)
    g = sq.geom
    g isa CartesianBox ||
        return _semquad_work_dissipation_mapped(g, sq, qt, pr, theta, ux, uz,
                                                eta_fun;
                                                rho_multiplier=rho_multiplier)
    p = sq.p
    n = p + 1
    fd = make_fedata(p, p - 1)
    W = 0.0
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
                     semquad_rho(pr.refstate, y))::Float64
            # Density hook: the buoyancy work must use the density the load used
            # (a uniform multiplier c then gives W -> c*W, keeping Ra*W = U).
            rho_multiplier === nothing || (rho_w *= rho_multiplier(x, y))
            W += w * rho_w * T * uzq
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
        end
    end
    # volume means: identity on the unit square (area == 1 exactly) and keeps
    # the Tosi table comparison and Ra*W = U meaningful for Lx != 1
    A = total_area(qt)
    return W / A, U / A
end

function _semquad_work_dissipation_mapped(g::AbstractGeometry, sq::SemQuad,
                                          qt::Quadtree, pr::Params,
                                          theta::Vector{Float64},
                                          ux::Vector{Float64},
                                          uz::Vector{Float64},
                                          eta_fun::Function;
                                          rho_multiplier::Union{Nothing,Function}=nothing)
    p = sq.p
    n = p + 1
    fd = make_fedata(p, p - 1)
    W = 0.0
    U = 0.0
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
            T = semquad_base_T(pr, g, x, y) + thq
            rho_w = (pr.refstate === nothing ? 1.0 :
                     semquad_rho(pr.refstate, h))::Float64
            rho_multiplier === nothing || (rho_w *= rho_multiplier(x, y))
            ugh = upward_velocity(g, x, y, uxq, uzq)
            W += w * rho_w * T * ugh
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
        end
    end
    A = total_measure(g, sq, fd)
    return W / A, U / A
end
