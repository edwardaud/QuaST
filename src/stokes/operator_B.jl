"""
    semquad_stokes_B(ss, qt; rho_fun=nothing)

Quadrature-assembled divergence matrix on the quadtree,

    B[pi, uj] = int q_pi * rho(y) * dphi_j/dx  dV,     B[pi, vzj] likewise,

with the velocity/pressure bases of `ss`.  `rho_fun=nothing` gives the constant
density form used by the reference-element assembly, which lets the two be
compared (G129).  Passing `y -> rho(y)` gives the density-weighted divergence
`int q rho div(u)`, which alone enforces `div u = 0`, **not** `div(rho u) = 0`.
The anelastic constraint additionally needs the `int q u_z drho/dy` term, which
`drho_fun` adds (G130):

    int q (rho div u + u_z drho/dy) dV = 0    <=>    div(rho u) = 0.

`rho_mult` is the density hook of `Params.rho_multiplier` (G248): the assembled
density becomes `rho(y) * rho_mult(x, y)`, and its gradient is differentiated
consistently (central differences, `h = 1e-6`) so the matrix is the Galerkin form
of `div(rho_tot u) = 0`:

    int q (rho_tot div u + u_x d rho_tot/dx + u_z d rho_tot/dy) dV = 0,

with `d rho_tot/dx = rho d rho_mult/dx` and
`d rho_tot/dy = rho_mult d rho/dy + rho d rho_mult/dy`.  This is the anelastic
mass form of a *smooth* density anomaly.  A multiplier with a jump (a sharp
sticky-air interface) has no bounded pointwise gradient, so the strong-form
`int q u.grad(rho)` term cannot represent it; such a configuration must use the
default `mass_form=:boussinesq` (`div u = 0`, no density) or a smooth interface
profile.  `rho_mult === nothing` (the default) never evaluates the multiplier
and reproduces the historical assembly bit for bit.
"""
@noinline function semquad_stokes_B(ss, qt::Quadtree; rho_fun::Union{Nothing,Function}=nothing,
                          drho_fun::Union{Nothing,Function}=nothing,
                          rho_mult::Union{Nothing,Function}=nothing)
    return _semquad_stokes_B(ss.su.geom, ss, qt; rho_fun=rho_fun,
                             drho_fun=drho_fun, rho_mult=rho_mult)
end

# Historical box body, verbatim.  `ss.su.geom` is a CartesianBox on every
# production path; the geometry argument is not read here (cut-2 protocol:
# the box path is the current statements, GEOM_DESIGN §4.1).
function _semquad_stokes_B(::CartesianBox, ss, qt::Quadtree;
                           rho_fun::Union{Nothing,Function}=nothing,
                           drho_fun::Union{Nothing,Function}=nothing,
                           rho_mult::Union{Nothing,Function}=nothing)
    su = ss.su
    sp = ss.sp
    if sp isa SemDGP
        return _semquad_stokes_B_box_dgp(su, sp; rho_fun=rho_fun,
                                         drho_fun=drho_fun, rho_mult=rho_mult)
    end
    p = su.p
    n = p + 1
    q = sp.p
    nq1 = q + 1
    fd = make_fedata(p, q)
    nu = su.N
    np = sp.N
    I = Int[]; J = Int[]; V = Float64[]
    sizehint!(I, np * 4 * n * n)
    sizehint!(J, np * 4 * n * n)
    sizehint!(V, np * 4 * n * n)
    hd = 1.0e-6
    # derivative of the y-only density: exactly the supplied `drho_fun` (the
    # caller owns the finite-difference fallback, as before).  It is kept as the
    # literal argument, not rebuilt from `rho_fun`, so a call without
    # `drho_fun` remains the historical `int q rho div u` matrix bit for bit.
    drho0 = drho_fun
    if rho_mult !== nothing && drho0 === nothing && rho_fun !== nothing
        # Only the hook path needs the derivative even if the caller gave none
        # (the driver always supplies one); without this the `rho dM/dy` part
        # would silently lose the `M drho/dy` part of d(rho*M)/dy.
        drho0 = y -> begin
            yp = min(y + hd, 1.0); ym = max(y - hd, 0.0)
            (rho_fun(yp) - rho_fun(ym)) / (yp - ym)
        end
    end
    for lf in su.leaves
        hx = leaf_hx(su, lf[1]); hy = leaf_hy(su, lf[1])
        x0 = lf[2] * hx; y0 = lf[3] * hy
        uids = su.elem[lf]
        pids = sp.elem[lf]
        for qy in 1:fd.nq, qx in 1:fd.nq
            w = 0.25 * hx * hy * fd.gl_w[qx] * fd.gl_w[qy]
            y = y0 + 0.5 * (fd.gl_x[qy] + 1.0) * hy
            rho = rho_fun === nothing ? 1.0 : rho_fun(y)
            drho_dx = 0.0
            drho_dy = drho0 === nothing ? 0.0 : drho0(y)
            if rho_mult !== nothing
                # density hook: rho_tot = rho(y) * rho_mult(x, y), gradient by
                # central differences of the multiplier (the y density keeps its
                # analytic/finite-difference derivative above)
                x = x0 + 0.5 * (fd.gl_x[qx] + 1.0) * hx
                rho0 = rho
                xp = min(x + hd, su.Lx); xm = max(x - hd, 0.0)
                yp = min(y + hd, 1.0); ym = max(y - hd, 0.0)
                dmx = (rho_mult(xp, y) - rho_mult(xm, y)) / (xp - xm)
                dmy = (rho_mult(x, yp) - rho_mult(x, ym)) / (yp - ym)
                rho = rho0 * rho_mult(x, y)
                drho_dx = rho0 * dmx
                drho_dy = drho_dy * rho_mult(x, y) + rho0 * dmy
            end
            for b in 1:nq1, a in 1:nq1
                pq = fd.phi_p[a, qx] * fd.phi_p[b, qy]
                pq == 0.0 && continue
                piq = pids[(b - 1) * nq1 + a]
                for j in 1:n, i in 1:n
                    uj = uids[(j - 1) * n + i]
                    dpx = fd.dphi_v[i, qx] * fd.phi_v[j, qy] * (2.0 / hx)
                    dpy = fd.phi_v[i, qx] * fd.dphi_v[j, qy] * (2.0 / hy)
                    ph = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                    c = w * rho * pq
                    push!(I, piq); push!(J, uj); push!(V, c * dpx)
                    push!(I, piq); push!(J, nu + uj); push!(V, c * dpy)
                    if drho0 !== nothing || rho_mult !== nothing
                        # div(rho u) = rho div u + u.grad rho: the second term
                        # turns the rho-weighted incompressibility into the
                        # anelastic continuity equation.
                        push!(I, piq); push!(J, nu + uj)
                        push!(V, w * pq * drho_dy * ph)
                    end
                    if drho_dx != 0.0
                        push!(I, piq); push!(J, uj)
                        push!(V, w * pq * drho_dx * ph)
                    end
                end
            end
        end
    end
    return sparse(I, J, V, np, 2 * nu)
end

function _semquad_stokes_B_box_dgp(su::SemQuad, sp::SemDGP;
                                   rho_fun::Union{Nothing,Function}=nothing,
                                   drho_fun::Union{Nothing,Function}=nothing,
                                   rho_mult::Union{Nothing,Function}=nothing)
    p = su.p; n = p + 1; q = sp.p; npq = sp.nloc
    fd = make_fedata(p, q)
    nu = su.N; np = sp.N
    I = Int[]; J = Int[]; V = Float64[]
    sizehint!(I, np * 4 * n * n); sizehint!(J, np * 4 * n * n); sizehint!(V, np * 4 * n * n)
    hd = 1.0e-6
    drho0 = drho_fun
    if rho_mult !== nothing && drho0 === nothing && rho_fun !== nothing
        drho0 = y -> begin
            yp = min(y + hd, 1.0); ym = max(y - hd, 0.0)
            (rho_fun(yp) - rho_fun(ym)) / (yp - ym)
        end
    end
    pvals = Vector{Float64}(undef, npq)
    for lf in su.leaves
        hx = leaf_hx(su, lf[1]); hy = leaf_hy(su, lf[1])
        x0 = lf[2] * hx; y0 = lf[3] * hy
        uids = su.elem[lf]; pids = sp.elem[lf]
        li_p = sp.leaf_index[lf]
        xc, yc = sp.centers[li_p]; sx, sy = sp.scales[li_p]
        inv_sx = 1.0 / sx; inv_sy = 1.0 / sy
        for qy in 1:fd.nq, qx in 1:fd.nq
            w = 0.25 * hx * hy * fd.gl_w[qx] * fd.gl_w[qy]
            x = x0 + 0.5 * (fd.gl_x[qx] + 1.0) * hx
            y = y0 + 0.5 * (fd.gl_x[qy] + 1.0) * hy
            rho = rho_fun === nothing ? 1.0 : rho_fun(y)
            drho_dx = 0.0
            drho_dy = drho0 === nothing ? 0.0 : drho0(y)
            if rho_mult !== nothing
                rho0 = rho
                xp = min(x + hd, su.Lx); xm = max(x - hd, 0.0)
                yp = min(y + hd, 1.0); ym = max(y - hd, 0.0)
                dmx = (rho_mult(xp, y) - rho_mult(xm, y)) / (xp - xm)
                dmy = (rho_mult(x, yp) - rho_mult(x, ym)) / (yp - ym)
                rho = rho0 * rho_mult(x, y)
                drho_dx = rho0 * dmx
                drho_dy = drho_dy * rho_mult(x, y) + rho0 * dmy
            end
            _dgp_basis!(pvals, q, (x - xc) * inv_sx, (y - yc) * inv_sy)
            for l in 1:npq
                pq = pvals[l]; pq == 0.0 && continue
                piq = pids[l]
                for j in 1:n, i in 1:n
                    uj = uids[(j - 1) * n + i]
                    dpx = fd.dphi_v[i, qx] * fd.phi_v[j, qy] * (2.0 / hx)
                    dpy = fd.phi_v[i, qx] * fd.dphi_v[j, qy] * (2.0 / hy)
                    ph = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                    c = w * rho * pq
                    push!(I, piq); push!(J, uj); push!(V, c * dpx)
                    push!(I, piq); push!(J, nu + uj); push!(V, c * dpy)
                    if drho0 !== nothing || rho_mult !== nothing
                        push!(I, piq); push!(J, nu + uj); push!(V, w * pq * drho_dy * ph)
                    end
                    if drho_dx != 0.0
                        push!(I, piq); push!(J, uj); push!(V, w * pq * drho_dx * ph)
                    end
                end
            end
        end
    end
    return sparse(I, J, V, np, 2 * nu)
end

# Mapped body: the same `int q (rho div u + u.grad rho)` Galerkin form, with the
# physical gradients of the mapped basis (J^{-T} chain rule) and the density
# evaluated as a function of the physical **height** `h = height(g,x,y)` (the
# annulus generalisation of "a function of y", GEOM_DESIGN §2.7/§6.4):
# `grad rho = rho'(h) * grad h` with the geometry's `grad_height`.
# Mapped divergence operator `B` with optional reference density `rho_fun(h)`
# and spatial multiplier `rho_mult(x, y)`.  When `rho_mult !== nothing`, its
# physical gradient is computed by reference-space central differences mapped
# via `element_map` and transformed by `J^{-T}` (`lm.jinv`), keeping every
# probe strictly inside the physical element on any curved geometry.
function _semquad_stokes_B(g::AbstractGeometry, ss, qt::Quadtree;
                           rho_fun::Union{Nothing,Function}=nothing,
                           drho_fun::Union{Nothing,Function}=nothing,
                           rho_mult::Union{Nothing,Function}=nothing)
    su = ss.su
    sp = ss.sp
    p = su.p
    n = p + 1
    q = sp.p
    nq1 = q + 1
    is_dgp = sp isa SemDGP
    is_axisym = g isa AxisymmetricShell
    npq = _pressure_nloc(sp)
    fd = make_fedata(p, q)
    nu = su.N
    np = sp.N
    I = Int[]; J = Int[]; V = Float64[]
    sizehint!(I, np * 4 * n * n)
    sizehint!(J, np * 4 * n * n)
    sizehint!(V, np * 4 * n * n)
    has_drho = drho_fun !== nothing || rho_mult !== nothing
    hd = 1.0e-6
    pvals = is_dgp ? Vector{Float64}(undef, npq) : Float64[]
    for lf in su.leaves
        lm = leaf_metric(g, su, lf, fd)
        uids = su.elem[lf]
        pids = sp.elem[lf]
        xc = 0.0; yc = 0.0; inv_sx = 1.0; inv_sy = 1.0
        if is_dgp
            li_p = (sp::SemDGP).leaf_index[lf]
            xc, yc = (sp::SemDGP).centers[li_p]
            sx, sy = (sp::SemDGP).scales[li_p]
            inv_sx = 1.0 / sx; inv_sy = 1.0 / sy
        end
        for qy in 1:fd.nq, qx in 1:fd.nq
            w = quad_measure(lm, fd, qx, qy)
            x, y = quad_point(lm, su, lf, fd, qx, qy)
            h = height(g, x, y)
            rho = rho_fun === nothing ? 1.0 : rho_fun(h)
            drho_dx = 0.0
            drho_dy = 0.0
            if drho_fun !== nothing
                dr = drho_fun(h)
                ghx, ghy = grad_height(g, x, y)
                drho_dx = dr * ghx
                drho_dy = dr * ghy
            elseif rho_mult !== nothing && rho_fun !== nothing
                h_max_b = _geom_height_span(g)
                hp = min(h + hd, h_max_b); hm = max(h - hd, 0.0)
                dr = hp > hm ? (rho_fun(hp) - rho_fun(hm)) / (hp - hm) :
                               (rho_fun(h + hd) - rho_fun(h - hd)) / (2.0 * hd)
                ghx, ghy = grad_height(g, x, y)
                drho_dx = dr * ghx
                drho_dy = dr * ghy
            end
            if rho_mult !== nothing
                m = rho_mult(x, y)
                xi = fd.gl_x[qx]; eta = fd.gl_x[qy]
                xp1, yp1 = element_map(g, su, lf, xi + hd, eta)
                xm1, ym1 = element_map(g, su, lf, xi - hd, eta)
                xp2, yp2 = element_map(g, su, lf, xi, eta + hd)
                xm2, ym2 = element_map(g, su, lf, xi, eta - hd)
                dm_dxi = (rho_mult(xp1, yp1) - rho_mult(xm1, ym1)) / (2.0 * hd)
                dm_deta = (rho_mult(xp2, yp2) - rho_mult(xm2, ym2)) / (2.0 * hd)
                idx = _leaf_metric_index(lm, qx, qy)
                dmx = lm.jinv[1][idx] * dm_dxi + lm.jinv[2][idx] * dm_deta
                dmy = lm.jinv[3][idx] * dm_dxi + lm.jinv[4][idx] * dm_deta
                drho_dx = drho_dx * m + rho * dmx
                drho_dy = drho_dy * m + rho * dmy
                rho *= m
            end
            invR = is_axisym ? (1.0 / x) : 0.0
            if is_dgp
                _dgp_basis!(pvals, q, (x - xc) * inv_sx, (y - yc) * inv_sy)
                for l in 1:npq
                    pq = pvals[l]; pq == 0.0 && continue
                    piq = pids[l]
                    for j in 1:n, i in 1:n
                        uj = uids[(j - 1) * n + i]
                        dpx, dpy = basis_grad(lm, fd, qx, qy, i, j)
                        ph = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                        c = w * rho * pq
                        push!(I, piq); push!(J, uj); push!(V, c * (is_axisym ? (dpx + ph * invR) : dpx))
                        push!(I, piq); push!(J, nu + uj); push!(V, c * dpy)
                        if has_drho
                            push!(I, piq); push!(J, uj); push!(V, w * pq * drho_dx * ph)
                            push!(I, piq); push!(J, nu + uj); push!(V, w * pq * drho_dy * ph)
                        end
                    end
                end
            else
                for b in 1:nq1, a in 1:nq1
                    pq = fd.phi_p[a, qx] * fd.phi_p[b, qy]
                    pq == 0.0 && continue
                    piq = pids[(b - 1) * nq1 + a]
                    for j in 1:n, i in 1:n
                        uj = uids[(j - 1) * n + i]
                        dpx, dpy = basis_grad(lm, fd, qx, qy, i, j)
                        ph = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                        c = w * rho * pq
                        push!(I, piq); push!(J, uj); push!(V, c * (is_axisym ? (dpx + ph * invR) : dpx))
                        push!(I, piq); push!(J, nu + uj); push!(V, c * dpy)
                        if has_drho
                            push!(I, piq); push!(J, uj); push!(V, w * pq * drho_dx * ph)
                            push!(I, piq); push!(J, nu + uj); push!(V, w * pq * drho_dy * ph)
                        end
                    end
                end
            end
        end
    end
    return sparse(I, J, V, np, 2 * nu)
end
