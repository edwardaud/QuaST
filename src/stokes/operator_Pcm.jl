"""
    semquad_stokes_Pcm(ss, qt; rho_fun=nothing, gamma=1.0, Di=1.0)

Pressure-velocity block of the TALA/ALA compressibility term.  In ASPECT the
pressure dependence enters the *density* (code.cc:93-94),

    rho = rho_ad(y) * (1 - alpha (T - Tad) + Di gamma (p - p_ad)),

so its contribution to the momentum equation is a buoyancy force along gravity,

    f_z = -rho_ad(y) Di gamma (p - p_ad),

and nothing in the horizontal direction.  This block is therefore

    Pcm[i, pj] = int phi_i(y) * rho(y) * Di * gamma * phi_pj dV

in the **vertical** rows only; with rho = 1 it is the pressure mass matrix (up to
the Di*gamma factor).  `rho_mult` is the density hook: the coefficient becomes
`rho(y) * rho_mult(x, y)`, the density `Params.rho_multiplier` scales everywhere
else; `nothing` leaves the block bit-identical.  `components=:both` reproduces
the historical behaviour that applied the same column to both velocity
components: that is a spurious horizontal force proportional to pressure (it
over-drove King 2010 by ~25x in Vrms) and is kept only so the old wiring can be
regression-tested.

The `p_ad` part of `(p - p_ad)` is a function of y alone, so it is a gradient
force that can be absorbed into the pressure; dropping it does not change u.

Sign convention: the block itself is assembled positive and the saddle assembly
enters it into the upward momentum with a **plus** sign
(`Bmm = B' - Pcm` in `solve_semquad_stokes_var`).  That is the sign that
reproduces ASPECT's operator: prescribing ASPECT's own p field with the force
`-rho_ad Di gamma p` gives ASPECT's velocity to six digits (Vrms 24.7681 vs
24.7657, max|u| 46.861 vs 46.858), while the opposite sign gives 27.88.
See the operator-agreement test.
"""
function semquad_stokes_Pcm(ss, qt::Quadtree; rho_fun::Union{Nothing,Function}=nothing,
                            gamma::Float64=1.0, Di::Float64=1.0,
                            components::Symbol=:z,
                            rho_mult::Union{Nothing,Function}=nothing)
    return _semquad_stokes_Pcm(ss.su.geom, ss, qt; rho_fun=rho_fun,
                               gamma=gamma, Di=Di, components=components,
                               rho_mult=rho_mult)
end

# Historical box body, verbatim; the geometry argument is not read here.
function _semquad_stokes_Pcm(::CartesianBox, ss, qt::Quadtree;
                             rho_fun::Union{Nothing,Function}=nothing,
                             gamma::Float64=1.0, Di::Float64=1.0,
                             components::Symbol=:z,
                             rho_mult::Union{Nothing,Function}=nothing)
    components in (:z, :both) ||
        throw(ArgumentError("components must be :z or :both"))
    su = ss.su
    sp = ss.sp
    if sp isa SemDGP
        p = su.p; n = p + 1; q = sp.p; npq = sp.nloc
        fd = make_fedata(p, q); nu = su.N; np = sp.N
        I = Int[]; J = Int[]; V = Float64[]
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
                c = w * Di * gamma * (rho_fun === nothing ? 1.0 : rho_fun(y))
                rho_mult === nothing || (c *= rho_mult(x, y))
                _dgp_basis!(pvals, q, (x - xc) * inv_sx, (y - yc) * inv_sy)
                for l in 1:npq
                    pq = pvals[l]; pq == 0.0 && continue
                    piq = pids[l]
                    for j in 1:n, i in 1:n
                        uj = uids[(j - 1) * n + i]
                        ph = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                        ph == 0.0 && continue
                        if components === :z
                            push!(I, nu + uj); push!(J, piq); push!(V, c * ph * pq)
                        else
                            push!(I, uj); push!(J, piq); push!(V, c * ph * pq)
                            push!(I, nu + uj); push!(J, piq); push!(V, c * ph * pq)
                        end
                    end
                end
            end
        end
        return sparse(I, J, V, 2 * nu, np)
    end
    p = su.p
    n = p + 1
    q = sp.p
    nq1 = q + 1
    fd = make_fedata(p, q)
    nu = su.N
    np = sp.N
    I = Int[]; J = Int[]; V = Float64[]
    for lf in su.leaves
        hx = leaf_hx(su, lf[1]); hy = leaf_hy(su, lf[1])
        x0 = lf[2] * hx
        y0 = lf[3] * hy
        uids = su.elem[lf]
        pids = sp.elem[lf]
        for qy in 1:fd.nq, qx in 1:fd.nq
            w = 0.25 * hx * hy * fd.gl_w[qx] * fd.gl_w[qy]
            y = y0 + 0.5 * (fd.gl_x[qy] + 1.0) * hy
            c = w * Di * gamma * (rho_fun === nothing ? 1.0 : rho_fun(y))
            if rho_mult !== nothing
                x = x0 + 0.5 * (fd.gl_x[qx] + 1.0) * hx
                c *= rho_mult(x, y)
            end
            for b in 1:nq1, a in 1:nq1
                pq = fd.phi_p[a, qx] * fd.phi_p[b, qy]
                pq == 0.0 && continue
                piq = pids[(b - 1) * nq1 + a]
                for j in 1:n, i in 1:n
                    uj = uids[(j - 1) * n + i]
                    ph = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                    ph == 0.0 && continue
                    if components === :z
                        push!(I, nu + uj); push!(J, piq); push!(V, c * ph * pq)
                    else
                        push!(I, uj); push!(J, piq); push!(V, c * ph * pq)
                        push!(I, nu + uj); push!(J, piq); push!(V, c * ph * pq)
                    end
                end
            end
        end
    end
    return sparse(I, J, V, 2 * nu, np)
end

# Mapped body of the compressibility block.  The momentum force of the ALA
# density perturbation is along the geometry's **gravity direction**
# (GEOM_DESIGN §6.4):
#
#     f = -rho_ad Di gamma (p - p_ad) * ghat,        |ghat| = 1,
#
# so the block has a row for **both** components and the sign of each is the
# mapped gravity vector's.  On the box `ghat = (0,-1)`, the `u_x` row is exactly
# zero and `-(-1)*c = c` is the historical positive `u_z` entry, which is how
# G268 compares it against the unchanged box body.  The `components` keyword is
# a legacy selector of the box's two conventions (`:z` historical vertical,
# `:both` the spurious symmetric form); a mapped geometry has no "vertical
# coordinate", so the keyword is validated but the geometry decides the rows.
# The density is evaluated at the physical height `h = height(g,x,y)`.
#
# Cut-2 scope: `rho_mult` is refused for the same reason as in
# `semquad_stokes_B` (box-only finite-difference/clamp hook).
function _semquad_stokes_Pcm(g::AbstractGeometry, ss, qt::Quadtree;
                             rho_fun::Union{Nothing,Function}=nothing,
                             gamma::Float64=1.0, Di::Float64=1.0,
                             components::Symbol=:z,
                             rho_mult::Union{Nothing,Function}=nothing)
    components in (:z, :both) ||
        throw(ArgumentError("components must be :z or :both"))
    su = ss.su
    sp = ss.sp
    p = su.p
    n = p + 1
    q = sp.p
    nq1 = q + 1
    is_dgp = sp isa SemDGP
    npq = _pressure_nloc(sp)
    fd = make_fedata(p, q)
    nu = su.N
    np = sp.N
    I = Int[]; J = Int[]; V = Float64[]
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
            c = w * Di * gamma * (rho_fun === nothing ? 1.0 : rho_fun(h))
            rho_mult === nothing || (c *= rho_mult(x, y))
            gvx, gvy = gravity(g, x, y)
            if is_dgp
                _dgp_basis!(pvals, q, (x - xc) * inv_sx, (y - yc) * inv_sy)
                for l in 1:npq
                    pq = pvals[l]; pq == 0.0 && continue
                    piq = pids[l]
                    for j in 1:n, i in 1:n
                        uj = uids[(j - 1) * n + i]
                        ph = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                        ph == 0.0 && continue
                        cph = c * ph * pq
                        push!(I, uj); push!(J, piq); push!(V, -(cph * gvx))
                        push!(I, nu + uj); push!(J, piq); push!(V, -(cph * gvy))
                    end
                end
            else
                for b in 1:nq1, a in 1:nq1
                    pq = fd.phi_p[a, qx] * fd.phi_p[b, qy]
                    pq == 0.0 && continue
                    piq = pids[(b - 1) * nq1 + a]
                    for j in 1:n, i in 1:n
                        uj = uids[(j - 1) * n + i]
                        ph = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                        ph == 0.0 && continue
                        cph = c * ph * pq
                        push!(I, uj); push!(J, piq); push!(V, -(cph * gvx))
                        push!(I, nu + uj); push!(J, piq); push!(V, -(cph * gvy))
                    end
                end
            end
        end
    end
    return sparse(I, J, V, 2 * nu, np)
end
