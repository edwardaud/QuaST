# Rotation-gauge post-processing: angular-momentum projection onto the rigid
# rotation mode and the torque-balance load check.  Moved verbatim from
# wall_constraints.jl; the wall-row builder stays in that file and the solve
# core calls these functions after the boundary rows are applied.
"""
    _semquad_rotation_moment(g, sq, u) -> (S, Q)

Discrete angular momentum `S = int (x u_y - y u_x) dA` of the velocity field
`u = [u_x; u_y]` and the rotation-mode norm `Q = int (x^2 + y^2) dA`, both with
the mapped measure and the velocity space's Gauss quadrature (exact for the
polynomial integrands: `u` is degree `p` per leaf, the rotation mode linear).
"""
function _semquad_rotation_moment(g::AbstractGeometry, sq::SemQuad,
                                  u::Vector{Float64})
    p = sq.p
    n = p + 1
    nu = sq.N
    fd = make_fedata(p, p - 1)
    S = 0.0
    Q = 0.0
    for lf in sq.leaves
        m = leaf_metric(g, sq, lf, fd)
        ids = sq.elem[lf]
        for qy in 1:fd.nq, qx in 1:fd.nq
            w = quad_measure(m, fd, qx, qy)
            x, y = quad_point(m, sq, lf, fd, qx, qy)
            uxq = 0.0
            uyq = 0.0
            for j in 1:n, i in 1:n
                k = (j - 1) * n + i
                b = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                uxq += u[ids[k]] * b
                uyq += u[nu + ids[k]] * b
            end
            S += w * (x * uyq - y * uxq)
            Q += w * (x * x + y * y)
        end
    end
    return S, Q
end

"""
    _semquad_project_rotation!(u, g, sq) -> omega

Remove the solid-body rotation from the velocity field in place
(`u_x += omega y`, `u_y -= omega x`), leaving the zero-net-angular-momentum
representative `int r x u dA = 0` in the **discrete** functional: `omega` is
`S(u)/S(Z_h)` where `Z_h` is the represented rotation mode (the nodal `(-y,x)`
interpolated by the velocity space), not `S(u)/int r^2 dA`.  On the mapped
annulus the nodal interpolation of a linear field is not exactly linear, so
`S(Z_h) = int (x Z_y - y Z_x) dA` differs from `int r^2 dA` by `O(h^(p+1))`;
normalising by `S(Z_h)` is what makes the *reported* discrete angular momentum
zero to round-off (the design's condition), and in the continuum limit both
normalisations are the L2 projection onto `(-y,x)` (the gate measures the
`O(h^(p+1))` difference).  Returns `omega` so the caller records the removed
rotation.
"""
function _semquad_project_rotation!(u::Vector{Float64}, g::AbstractGeometry,
                                    sq::SemQuad)
    p = sq.p
    n = p + 1
    nu = sq.N
    fd = make_fedata(p, p - 1)
    S = 0.0
    SZ = 0.0
    for lf in sq.leaves
        m = leaf_metric(g, sq, lf, fd)
        ids = sq.elem[lf]
        for qy in 1:fd.nq, qx in 1:fd.nq
            w = quad_measure(m, fd, qx, qy)
            x, y = quad_point(m, sq, lf, fd, qx, qy)
            uxq = 0.0
            uyq = 0.0
            zxq = 0.0
            zyq = 0.0
            for j in 1:n, i in 1:n
                k = (j - 1) * n + i
                b = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                uxq += u[ids[k]] * b
                uyq += u[nu + ids[k]] * b
                cx, cy = sq.coords[ids[k]]
                zxq += (-cy) * b
                zyq += cx * b
            end
            S += w * (x * uyq - y * uxq)
            SZ += w * (x * zyq - y * zxq)
        end
    end
    omega = S / SZ
    for (gid, pp) in enumerate(sq.coords)
        x = pp[1]
        y = pp[2]
        u[gid] += omega * y
        u[nu + gid] -= omega * x
    end
    return omega
end

"""
    _semquad_check_rotation_load(su, fv, gauge)

Solvability check of a rotation-gauge configuration: the assembled load must
have zero net torque about the origin, `int Z . f dA = 0` for the nodal rotation
mode `Z = (-y, x)`, because the rotation mode is in the kernel of the operator
and no wall in a free-slip/open configuration can exert a torque.  An
inconsistent load has no steady Stokes solution; the pinned solve would return a
field that does not balance it, so the card is refused instead with the measured
torque.
"""
function _semquad_check_rotation_load(su::SemQuad, fv::Vector{Float64},
                                      gauge::Symbol)
    gauge === :rotation || return nothing
    nu = su.N
    ztf = 0.0
    nz = 0.0
    nf = 0.0
    for (gid, p) in enumerate(su.coords)
        zx = -p[2]
        zy = p[1]
        fx = fv[gid]
        fy = fv[nu + gid]
        ztf += fx * zx + fy * zy
        nz += zx * zx + zy * zy
        nf += fx * fx + fy * fy
    end
    tol = 1.0e-6 * sqrt(nz) * sqrt(nf)
    abs(ztf) <= tol && return nothing
    throw(ArgumentError("the boundary configuration admits a solid-body " *
        "rotation (a free-slip curved wall with an `:open` wall; the solver " *
        "removes it with the zero-net-angular-momentum gauge), but the " *
        "assembled load has a net torque about the origin of $ztf (threshold " *
        "$tol = 1e-6 * |Z| * |f|; the mapped rotation mode is only " *
        "approximated by the nodal field, so a smooth torque-free load has an " *
        "O(h^(p+1)) consistency defect).  A rigid rotation has zero strain rate and " *
        "zero divergence, so a torque imbalance cannot be balanced by a " *
        "steady Stokes solution and the projected velocity would not satisfy " *
        "the momentum equation.  Either make the load torque-free (the " *
        "annulus buoyancy `Ra theta e_r` is), or leave a rigid wall that can " *
        "exert a torque.  Test: _semquad_check_rotation_load, G275."))
end

"""
    _semquad_elastic_load_mapped(g, su, fd, elastic) -> Vector{Float64}

Assemble only the mapped Maxwell elastic-force contribution
`-int (a tau^n) : eps(v) dV` onto an unreduced velocity load vector.  Used
solely when `gauge === :rotation && elastic !== nothing` so the solver can
check external torque balance (`fv - fv_el`) untouched and project out only the
spurious `O(h^p)` curved-element discrete torque defect of the internal
symmetric stress divergence (whose continuum torque vanishes identically because
`eps((-y, x)) == 0`).
"""
function _semquad_elastic_load_mapped(g::AbstractGeometry, su::SemQuad,
                                     fd::FEData,
                                     elastic::NTuple{3,Vector{Float64}})
    n = su.p + 1
    nv = n * n
    nu = su.N
    fv_el = zeros(Float64, 2 * nu)
    table = _geom_cache(g, su, fd)
    lmvec = table.lm
    lmvec === nothing && (lmvec = _ensure_leaf_metrics!(table))
    metrics = if table.leaves == su.leaves
        lmvec::Vector{MappedLeafMetric}
    else
        MappedLeafMetric[lmvec[table.index[lf]] for lf in su.leaves]
    end
    phi = Vector{Float64}(undef, nv)
    gx = Vector{Float64}(undef, nv)
    gz = Vector{Float64}(undef, nv)
    floc = Vector{Float64}(undef, 2 * nv)
    txx, tyy, txy = elastic
    for (ileaf, lf) in enumerate(su.leaves)
        uids = su.elem[lf]
        lm = metrics[ileaf]
        fill!(floc, 0.0)
        for qy in 1:fd.nq, qx in 1:fd.nq
            w = quad_measure(lm, fd, qx, qy)
            @inbounds for j in 1:n, i in 1:n
                k = (j - 1) * n + i
                phi[k] = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                gx[k], gz[k] = basis_grad(lm, fd, qx, qy, i, j)
            end
            txx_q = 0.0; tyy_q = 0.0; txy_q = 0.0
            @inbounds for k in 1:nv
                p_k = phi[k]
                gk = uids[k]
                txx_q += txx[gk] * p_k
                tyy_q += tyy[gk] * p_k
                txy_q += txy[gk] * p_k
            end
            @inbounds for k in 1:nv
                floc[k] -= w * (txx_q * gx[k] + txy_q * gz[k])
                floc[nv + k] -= w * (tyy_q * gz[k] + txy_q * gx[k])
            end
        end
        @inbounds for k in 1:nv
            gid = uids[k]
            fv_el[gid] += floc[k]
            fv_el[nu + gid] += floc[nv + k]
        end
    end
    return fv_el
end

# Mapped rotation-gauge compatibility with Maxwell elastic loads and
# periodic free-surface normal tractions (`V3-BUG-007`):
# - The continuum internal stress load `-int (a tau^n):eps(v) dV` has
#   identically zero net torque (`eps((-y, x)) == 0`).
# - On a closed periodic `FreeSurfaceAnnulus`, any normal restoring traction
#   `t_n(r) * n` has identically zero continuum torque because
#   `int_0^{2pi} (x x n) t_n(r) dS = -int_0^{2pi} r t_n(r) r' dphi = 0`.
# Check the remaining external load untouched so genuine torque imbalances
# (G275) are still refused, then project out only the curved-element O(h^p)
# discrete quadrature torque defect before forming `fr`.
@noinline function _semquad_project_rotation_load_defect!(
        fv::Vector{Float64}, geom::AbstractGeometry, su::SemQuad,
        bmask::Vector{UInt8}, fd::FEData, nu::Int, Nu2::Int,
        elastic_stress::Union{Nothing,NTuple{3,Vector{Float64}}},
        wall_tn::NTuple{4,Union{Nothing,Function}},
        resolved_wall_bc::NTuple{4,Symbol}, gauge::Symbol)
    fv_proj = zeros(Float64, Nu2)
    if elastic_stress !== nothing
        fv_proj .+= _semquad_elastic_load_mapped(geom, su, fd, elastic_stress)
    end
    if geom isa FreeSurfaceAnnulus && any(f -> f !== nothing, wall_tn)
        _semquad_boundary_traction!(fv_proj, geom, su, bmask, fd,
                                    (nothing, nothing, nothing, nothing),
                                    wall_tn, resolved_wall_bc)
    end
    _semquad_check_rotation_load(su, fv .- fv_proj, gauge)
    ztf_p = 0.0
    nz_p = 0.0
    nf_p = 0.0
    @inbounds for (gid, pt) in enumerate(su.coords)
        zx = -pt[2]
        zy = pt[1]
        fx_p = fv_proj[gid]
        fy_p = fv_proj[nu + gid]
        ztf_p += fx_p * zx + fy_p * zy
        nz_p += zx * zx + zy * zy
        nf_p += fx_p * fx_p + fy_p * fy_p
    end
    # Guard against a genuinely torque-imbalanced external normal load on a
    # deformed free surface: discrete O(h^p) quadrature defect is small,
    # whereas a gross torque imbalance is O(1).
    if elastic_stress === nothing && nf_p > 0.0 &&
       abs(ztf_p) > 1.0e-2 * sqrt(nz_p) * sqrt(nf_p)
        _semquad_check_rotation_load(su, fv, gauge)
    end
    alpha_p = ztf_p / nz_p
    @inbounds for (gid, pt) in enumerate(su.coords)
        fv[gid] -= alpha_p * (-pt[2])
        fv[nu + gid] -= alpha_p * pt[1]
    end
    return fv
end
