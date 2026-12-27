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
    lmin = minimum(lf -> lf[1], su.leaves)
    ny_min = su.ny0 * (1 << lmin)
    g = su.geom
    dphi = (g isa PolarAnnulus || g isa FreeSurfaceAnnulus) ?
           (g.Φ / ny_min) : (1.0 / ny_min)
    p1 = su.p + 1
    fac = 1.0
    for k in 2:min(p1, 20)
        fac *= k
    end
    tol_rel = clamp((0.5 * dphi)^p1 / fac, 1.0e-6, 1.0e-3)
    tol = tol_rel * sqrt(nz) * sqrt(nf)
    abs(ztf) <= tol && return nothing
    throw(ArgumentError("the boundary configuration admits a solid-body " *
        "rotation (a free-slip curved wall with an `:open` wall; the solver " *
        "removes it with the zero-net-angular-momentum gauge), but the " *
        "assembled load has a net torque about the origin of $ztf (threshold " *
        "$tol = $(tol_rel) * |Z| * |f|; the mapped rotation mode is only " *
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
    lmvec = @atomic :acquire table.lm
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

# ---------------------------------------------------------------------------
# Stage X1.4: Horizontal x-translation gauge for horizontally periodic boxes
# (`CartesianBox` and `FreeSurfaceBox` with `seam = :periodic_x`).
# ---------------------------------------------------------------------------

# Canonical x-translation pin DOF: global `u_x` DOF of the unique leaf corner
# at logical `(S = 0, T = 0)` (`lf[2] == 0 && lf[3] == 0`, local node `(1, 1)`).
# Always non-hanging, always free when neither y-wall is `:rigid`, and
# identical across every multigrid coarse level.
function _semquad_x_translation_pin(su::SemQuad)::Int
    for lf in su.leaves
        if lf[2] == 0 && lf[3] == 0
            return su.elem[lf][1]
        end
    end
    throw(ArgumentError("_semquad_x_translation_pin: no leaf covers logical corner (S=0, T=0)"))
end

# Zero-allocation quadratic form `e_x' * A * e_x` on a `2*nu x 2*nu` sparse matrix.
function _sparse_xx_ones_quad(A::SparseMatrixCSC{Float64,Int}, nu::Int)::Float64
    s = 0.0
    rv = rowvals(A)
    nz = nonzeros(A)
    @inbounds for col in 1:nu
        for ptr in nzrange(A, col)
            rv[ptr] <= nu && (s += nz[ptr])
        end
    end
    return s
end

# Zero-allocation quadratic form `e_y' * A * e_y` on a `2*nu x 2*nu` sparse matrix.
function _sparse_yy_ones_quad(A::SparseMatrixCSC{Float64,Int}, nu::Int)::Float64
    s = 0.0
    rv = rowvals(A)
    nz = nonzeros(A)
    n2 = 2 * nu
    @inbounds for col in (nu + 1):n2
        for ptr in nzrange(A, col)
            rv[ptr] > nu && (s += nz[ptr])
        end
    end
    return s
end

# Zero-allocation quadratic form `z' * A * z` for rigid rotation `z = [-y; x]`.
function _sparse_rot_quad(A::SparseMatrixCSC{Float64,Int},
                          coords::Vector{Tuple{Float64,Float64}},
                          nu::Int)::Float64
    s = 0.0
    rv = rowvals(A)
    nz = nonzeros(A)
    n2 = 2 * nu
    @inbounds for col in 1:n2
        zc = col <= nu ? -coords[col][2] : coords[col - nu][1]
        zc == 0.0 && continue
        acc = 0.0
        for ptr in nzrange(A, col)
            r = rv[ptr]
            zr = r <= nu ? -coords[r][2] : coords[r - nu][1]
            acc += nz[ptr] * zr
        end
        s += zc * acc
    end
    return s
end

# Check whether sparse `A` has any nonzero diagonal entry on logical wall `wi`.
function _sparse_has_wall_diag(A::SparseMatrixCSC{Float64,Int},
                               su::SemQuad, bmask::Vector{UInt8},
                               wi::Int)::Bool
    n = su.p + 1
    nu = su.N
    rv = rowvals(A)
    nz = nonzeros(A)
    @inbounds for it in eachindex(su.leaves)
        bmask[4 * (it - 1) + wi] != 0x00 || continue
        uids = su.elem[su.leaves[it]]
        for k in 1:n
            nid = if wi == 1
                uids[(k - 1) * n + 1]
            elseif wi == 2
                uids[(k - 1) * n + n]
            elseif wi == 3
                uids[k]
            else
                uids[(n - 1) * n + k]
            end
            for col in (nid, nu + nid)
                for ptr in nzrange(A, col)
                    if rv[ptr] == col && nz[ptr] != 0.0
                        return true
                    end
                end
            end
        end
    end
    return false
end

# Zero-allocation sum of absolute diagonal entries of a sparse matrix.
function _sparse_abs_diag_sum(A::SparseMatrixCSC{Float64,Int})::Float64
    s = 0.0
    n = min(size(A, 1), size(A, 2))
    rv = rowvals(A)
    nz = nonzeros(A)
    @inbounds for col in 1:n
        for ptr in nzrange(A, col)
            if rv[ptr] == col
                s += abs(nz[ptr])
                break
            end
        end
    end
    return s
end

"""
    _semquad_project_x_translation!(u, g, sq) -> ux_mean

Remove the rigid horizontal translation mode `(1, 0)` from the velocity field `u`
in place (`u_x -= ux_mean`), leaving the zero-net-horizontal-momentum
representative `int u_x dA = 0` to round-off.  Returns `ux_mean`.
"""
function _semquad_project_x_translation!(u::Vector{Float64},
                                         g::AbstractGeometry, sq::SemQuad)
    p = sq.p
    n = p + 1
    nu = sq.N
    fd = make_fedata(p, max(p - 1, 1))
    Ix = 0.0
    A = 0.0
    if g isa CartesianBox
        @inbounds for lf in sq.leaves
            hx = leaf_hx(sq, lf[1])
            hy = leaf_hy(sq, lf[1])
            ids = sq.elem[lf]
            for qy in 1:fd.nq, qx in 1:fd.nq
                w = 0.25 * hx * hy * fd.gl_w[qx] * fd.gl_w[qy]
                uxq = 0.0
                for j in 1:n, i in 1:n
                    k = (j - 1) * n + i
                    uxq += u[ids[k]] * fd.phi_v[i, qx] * fd.phi_v[j, qy]
                end
                Ix += w * uxq
                A += w
            end
        end
    else
        @inbounds for lf in sq.leaves
            m = leaf_metric(g, sq, lf, fd)
            ids = sq.elem[lf]
            for qy in 1:fd.nq, qx in 1:fd.nq
                w = quad_measure(m, fd, qx, qy)
                uxq = 0.0
                for j in 1:n, i in 1:n
                    k = (j - 1) * n + i
                    uxq += u[ids[k]] * fd.phi_v[i, qx] * fd.phi_v[j, qy]
                end
                Ix += w * uxq
                A += w
            end
        end
    end
    ux_mean = Ix / A
    @inbounds for gid in 1:nu
        u[gid] -= ux_mean
    end
    return ux_mean
end

"""
    _semquad_check_x_translation_load(su, fv, gauge)

Solvability check of an x-translation-gauge configuration: on a horizontally
periodic domain with no rigid horizontal-traction wall, the assembled load must
have zero net horizontal force `int f_x dA + int t_x dS = sum(fv[1:nu]) = 0`.
"""
function _semquad_check_x_translation_load(su::SemQuad, fv::Vector{Float64},
                                           gauge::Symbol)
    gauge === :x_translation || return nothing
    nu = su.N
    fx_sum = 0.0
    nf2 = 0.0
    @inbounds for gid in 1:nu
        fx = fv[gid]
        fy = fv[nu + gid]
        fx_sum += fx
        nf2 += fx * fx + fy * fy
    end
    tol = 1.0e-6 * sqrt(Float64(nu)) * sqrt(nf2)
    abs(fx_sum) <= tol && return nothing
    throw(ArgumentError("the horizontally periodic boundary configuration " *
        "admits a rigid x-translation (1, 0) (neither top nor bottom wall is " *
        ":rigid; the solver removes it with the zero-net-horizontal-momentum " *
        "gauge int u_x dA = 0), but the assembled load has a net horizontal " *
        "force of $fx_sum (threshold $tol = 1e-6 * sqrt(N) * |f|).  A rigid " *
        "translation has zero strain rate and zero divergence, so a net " *
        "horizontal force cannot be balanced by a steady Stokes solution.  " *
        "Either make the horizontal load zero-mean (pure buoyancy is) or set " *
        "at least one horizontal wall to :rigid."))
end

# Project out only the O(h^p) discrete quadrature horizontal-force defect of
# internal Maxwell elastic stress and periodic free-surface restoring normal
# tractions `t_n(h) * n` (whose continuum horizontal integral vanishes
# identically on a periodic FreeSurfaceBox).
@noinline function _semquad_project_x_translation_load_defect!(
        fv::Vector{Float64}, geom::AbstractGeometry, su::SemQuad,
        bmask::Vector{UInt8}, fd::FEData, nu::Int, Nu2::Int,
        elastic_stress::Union{Nothing,NTuple{3,Vector{Float64}}},
        wall_tn::NTuple{4,Union{Nothing,Function}},
        resolved_wall_bc::NTuple{4,Symbol}, gauge::Symbol)
    fv_proj = zeros(Float64, Nu2)
    if elastic_stress !== nothing && !(geom isa CartesianBox)
        fv_proj .+= _semquad_elastic_load_mapped(geom, su, fd, elastic_stress)
    end
    if geom isa FreeSurfaceBox && any(f -> f !== nothing, wall_tn)
        _semquad_boundary_traction!(fv_proj, geom, su, bmask, fd,
                                    (nothing, nothing, nothing, nothing),
                                    wall_tn, resolved_wall_bc)
    end
    _semquad_check_x_translation_load(su, fv .- fv_proj, gauge)
    fx_p = 0.0
    nf_p2 = 0.0
    @inbounds for gid in 1:nu
        fx_i = fv_proj[gid]
        fy_i = fv_proj[nu + gid]
        fx_p += fx_i
        nf_p2 += fx_i * fx_i + fy_i * fy_i
    end
    if elastic_stress === nothing && nf_p2 > 0.0 &&
       abs(fx_p) > 1.0e-2 * sqrt(Float64(nu)) * sqrt(nf_p2)
        _semquad_check_x_translation_load(su, fv, gauge)
    end
    shift = fx_p / Float64(nu)
    @inbounds for gid in 1:nu
        fv[gid] -= shift
    end
    return fv
end

@noinline function _semquad_eff_allow_x_gauge(geom::AbstractGeometry,
                                              K_extra::Union{Nothing,SparseMatrixCSC{Float64,Int}},
                                              nu::Int,
                                              allow_x_gauge::Bool)::Bool
    (allow_x_gauge && K_extra !== nothing && _geom_periodic_x(geom)) || return allow_x_gauge
    ex_k_ex = _sparse_xx_ones_quad(K_extra, nu)
    k_scale = max(1.0, _sparse_abs_diag_sum(K_extra))
    return !(ex_k_ex > 1.0e-8 * k_scale)
end

# Disable the `:rotation` gauge pin & post-projection whenever `K_extra` (e.g.
# FSSA on a deformed `FreeSurfaceAnnulus`) strictly penalizes rigid rotation
# (`Z' K_extra Z > 0`), while guarding against the O(h^{2p+2}) discrete nodal
# normal artifact on exact flat circles (`PolarAnnulus` / undeformed annulus).
@noinline function _semquad_eff_allow_rot_gauge(
        geom::AbstractGeometry, su::SemQuad, bmask::Vector{UInt8},
        K_extra::Union{Nothing,SparseMatrixCSC{Float64,Int}},
        allow_rot_gauge::Bool)::Bool
    (allow_rot_gauge && K_extra !== nothing &&
     !(geom isa CartesianBox) && !(geom isa AxisymmetricShell)) ||
        return allow_rot_gauge
    k_diag = _sparse_abs_diag_sum(K_extra)
    k_diag > 0.0 || return allow_rot_gauge
    nu = su.N
    r2_sum = 0.0
    @inbounds for gid in 1:nu
        c = su.coords[gid]
        r2_sum += c[1] * c[1] + c[2] * c[2]
    end
    r2_mean = max(r2_sum / max(nu, 1), 1.0e-30)
    z_k_z = _sparse_rot_quad(K_extra, su.coords, nu)
    k_scale = max(1.0, k_diag) * r2_mean
    z_k_z > 1.0e-8 * k_scale || return true
    if geom isa PolarAnnulus
        return !(z_k_z > 1.0e-2 * k_scale)
    elseif geom isa FreeSurfaceAnnulus
        top_def = (maximum(geom.top_h) - minimum(geom.top_h)) > 1.0e-10 * geom.R1
        bot_def = (maximum(geom.bot_h) - minimum(geom.bot_h)) > 1.0e-10 * geom.R0
        active_def = (top_def && _sparse_has_wall_diag(K_extra, su, bmask, 2)) ||
                     (bot_def && _sparse_has_wall_diag(K_extra, su, bmask, 1))
        active_def && return false
        return !(z_k_z > 1.0e-2 * k_scale)
    end
    return false
end

# Dual free-surface box with FSSA (`K_extra`): vertical translation `(0, 1)` is
# strictly penalized whenever `e_y' K_extra e_y > 0`, so `wall_bc = (:free, :free,
# :open, :open)` (or periodic-x with open top/bottom) is well-posed.
@noinline function _semquad_eff_allow_y_free(
        K_extra::Union{Nothing,SparseMatrixCSC{Float64,Int}},
        nu::Int, allow_y_free::Bool)::Bool
    allow_y_free && return true
    K_extra === nothing && return false
    ey_k_ey = _sparse_yy_ones_quad(K_extra, nu)
    k_scale = max(1.0, _sparse_abs_diag_sum(K_extra))
    return ey_k_ey > 1.0e-8 * k_scale
end

@noinline function _semquad_eff_allow_x_free(
        K_extra::Union{Nothing,SparseMatrixCSC{Float64,Int}},
        nu::Int, allow_x_free::Bool=false)::Bool
    allow_x_free && return true
    K_extra === nothing && return false
    ex_k_ex = _sparse_xx_ones_quad(K_extra, nu)
    k_scale = max(1.0, _sparse_abs_diag_sum(K_extra))
    return ex_k_ex > 1.0e-8 * k_scale
end

@noinline function _semquad_project_gauge_load_defect!(
        fv::Vector{Float64}, geom::AbstractGeometry, su::SemQuad,
        bmask::Vector{UInt8}, fd::FEData, nu::Int, Nu2::Int,
        elastic_stress::Union{Nothing,NTuple{3,Vector{Float64}}},
        wall_tn::NTuple{4,Union{Nothing,Function}},
        resolved_wall_bc::NTuple{4,Symbol}, gauge::Symbol)
    if gauge === :rotation &&
       (elastic_stress !== nothing ||
        (geom isa FreeSurfaceAnnulus && _semquad_has_wall_tn(wall_tn)))
        _semquad_project_rotation_load_defect!(
            fv, geom, su, bmask, fd, nu, Nu2, elastic_stress, wall_tn,
            resolved_wall_bc, gauge)
    elseif gauge === :x_translation &&
           (elastic_stress !== nothing ||
            (geom isa FreeSurfaceBox && _semquad_has_wall_tn(wall_tn)))
        _semquad_project_x_translation_load_defect!(
            fv, geom, su, bmask, fd, nu, Nu2, elastic_stress, wall_tn,
            resolved_wall_bc, gauge)
    end
    return fv
end

@noinline function _semquad_check_gauge_load(su::SemQuad, fv::Vector{Float64},
                                             gauge::Symbol)
    gauge === :rotation && return _semquad_check_rotation_load(su, fv, gauge)
    gauge === :x_translation && return _semquad_check_x_translation_load(su, fv, gauge)
    return nothing
end

@noinline function _semquad_project_gauge!(u::Vector{Float64},
                                           geom::AbstractGeometry,
                                           su::SemQuad, gauge::Symbol)::Float64
    gauge === :rotation && return _semquad_project_rotation!(u, geom, su)
    gauge === :x_translation && return _semquad_project_x_translation!(u, geom, su)
    return 0.0
end

# ---------------------------------------------------------------------------
# Stage R4 (P0-12): Linear gauge projection operator P_gauge(u) = u - (a'u) z
# and its exact discrete transpose P_gauge'(v) = v - (z'v) a for coupled
# Newton-Krylov and discrete adjoints on :rotation / :x_translation domains.
# ---------------------------------------------------------------------------

function _semquad_gauge_proj_data(g::AbstractGeometry, sq::SemQuad, gauge::Symbol)
    (gauge === :rotation || gauge === :x_translation) || return nothing
    p = sq.p
    n = p + 1
    nu = sq.N
    fd = make_fedata(p, max(p - 1, 1))
    a = zeros(Float64, 2 * nu)
    z = zeros(Float64, 2 * nu)
    if gauge === :x_translation
        @inbounds for gid in 1:nu
            z[gid] = 1.0
        end
        A = 0.0
        if g isa CartesianBox
            @inbounds for lf in sq.leaves
                hx = leaf_hx(sq, lf[1])
                hy = leaf_hy(sq, lf[1])
                ids = sq.elem[lf]
                for qy in 1:fd.nq, qx in 1:fd.nq
                    w = 0.25 * hx * hy * fd.gl_w[qx] * fd.gl_w[qy]
                    A += w
                    for j in 1:n, i in 1:n
                        k = (j - 1) * n + i
                        a[ids[k]] += w * fd.phi_v[i, qx] * fd.phi_v[j, qy]
                    end
                end
            end
        else
            @inbounds for lf in sq.leaves
                m = leaf_metric(g, sq, lf, fd)
                ids = sq.elem[lf]
                for qy in 1:fd.nq, qx in 1:fd.nq
                    w = quad_measure(m, fd, qx, qy)
                    A += w
                    for j in 1:n, i in 1:n
                        k = (j - 1) * n + i
                        a[ids[k]] += w * fd.phi_v[i, qx] * fd.phi_v[j, qy]
                    end
                end
            end
        end
        a ./= A
        return (a=a, z=z)
    end
    # gauge === :rotation: exact linearisation of `_semquad_project_rotation!`
    @inbounds for (gid, pp) in enumerate(sq.coords)
        z[gid] = -pp[2]
        z[nu + gid] = pp[1]
    end
    @inbounds for lf in sq.leaves
        m = leaf_metric(g, sq, lf, fd)
        ids = sq.elem[lf]
        for qy in 1:fd.nq, qx in 1:fd.nq
            w = quad_measure(m, fd, qx, qy)
            x, y = quad_point(m, sq, lf, fd, qx, qy)
            for j in 1:n, i in 1:n
                k = (j - 1) * n + i
                b = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                gid = ids[k]
                a[gid] -= w * y * b
                a[nu + gid] += w * x * b
            end
        end
    end
    SZ = dot(a, z)
    a ./= SZ
    return (a=a, z=z)
end

@inline function _semquad_apply_gauge_proj(gp, u::Vector{Float64})
    gp === nothing && return u
    c = dot(gp.a, u)
    return u .- c .* gp.z
end

@inline function _semquad_apply_gauge_proj_T(gp, v::Vector{Float64})
    gp === nothing && return v
    c = dot(gp.z, v)
    return v .- c .* gp.a
end

# Map a gauge-projected velocity field `u` onto the pinned Stokes gauge
# (`u_pin[gauge_dof] == 0`) by subtracting the rigid nullspace mode along `z`.
# Preserves `P_gauge * u_pin == P_gauge * u` to machine precision.
function _semquad_unproject_gauge(u::Vector{Float64}, sq::SemQuad,
                                  gauge::Symbol, gauge_dof::Int)
    gauge_dof > 0 || return u
    N = sq.N
    if gauge === :rotation
        zgd = gauge_dof <= N ? -sq.coords[gauge_dof][2] : sq.coords[gauge_dof - N][1]
        if abs(zgd) > 0.0 && u[gauge_dof] != 0.0
            c_rot = u[gauge_dof] / zgd
            out = copy(u)
            @inbounds for i in 1:N
                xi, yi = sq.coords[i]
                out[i] += c_rot * yi
                out[N + i] -= c_rot * xi
            end
            return out
        end
    elseif gauge === :x_translation
        if u[gauge_dof] != 0.0
            c_shift = u[gauge_dof]
            out = copy(u)
            @inbounds for i in 1:N
                out[i] -= c_shift
            end
            return out
        end
    end
    return u
end

# Stage R5 (P1-14): Level-invariant `:rotation` gauge pin across MG hierarchies.
# Prefers level-0 base corners `(S=1, T=0)` then `(S=0, T=0)` then remaining
# level-0 wall corners (present identically on every MG level).
function _semquad_rotation_pin_dof(su::SemQuad,
                                   cand::Vector{Tuple{Int,Float64}})::Int
    isempty(cand) && return 0
    nu, n = su.N, su.p + 1
    min_lev = 0.1 * maximum(c -> c[2], cand)
    cmap = Dict{Int,Float64}(c[1] => c[2] for c in cand)
    best_at(g::Int) = begin
        vx, vy = get(cmap, g, -1.0), get(cmap, nu + g, -1.0)
        (vx < min_lev && vy < min_lev) && return (0, -1.0)
        vy > vx ? (nu + g, vy) : (g, vx)
    end
    g_out0 = 0; g_in0 = 0
    best_d = 0; best_v = -1.0; best_j0 = typemax(Int); best_out = false
    for lf in su.leaves
        s_max = su.nx0 * (1 << lf[1]) - 1
        if lf[3] == 0
            lf[2] == s_max && (g_out0 = su.elem[lf][n])
            lf[2] == 0 && (g_in0 = su.elem[lf][1])
        elseif (lf[3] & ((1 << lf[1]) - 1)) == 0 && (lf[2] == s_max || lf[2] == 0)
            is_out = (lf[2] == s_max)
            d, v = best_at(su.elem[lf][is_out ? n : 1])
            j0 = lf[3] >> lf[1]
            if d > 0 && (v > best_v + 1.0e-12 ||
                         (abs(v - best_v) <= 1.0e-12 &&
                          (is_out > best_out || (is_out == best_out && j0 < best_j0))))
                best_d, best_v, best_j0, best_out = d, v, j0, is_out
            end
        end
    end
    g_out0 > 0 && (d = best_at(g_out0)[1]; d > 0 && return d)
    g_in0 > 0 && (d = best_at(g_in0)[1]; d > 0 && return d)
    best_d > 0 && return best_d
    best = cand[1]
    for c in cand
        if c[2] > best[2] + 1.0e-12 || (abs(c[2] - best[2]) <= 1.0e-12 &&
                (su.coords[c[1] <= nu ? c[1] : c[1] - nu]..., c[1] > nu) <
                (su.coords[best[1] <= nu ? best[1] : best[1] - nu]..., best[1] > nu))
            best = c
        end
    end
    return best[1]
end
