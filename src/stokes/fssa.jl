# Stage V4: Implicit Free-Surface Stabilization Algorithm (FSSA; Kaus et al.
# 2010, PEPI 181:12-23; Rose et al. 2017, PEPI 262:90-100) and ALE kinematic
# free-surface update / mesh velocity operators.
#
# Physical free-surface condition on top boundary `y = 1 + h(x, t)` (with
# dynamic stress `sigma_dyn = sigma_tot + p_ref(y) I`, `sigma_tot . n = 0`):
#
#     sigma_dyn . n = -gamma_top * h(x, t) * n,
#
# and on a movable bottom boundary `y = b(x, t)` with restoring density jump
# `gamma_bot`:
#
#     sigma_dyn . n = +gamma_bot * b(x, t) * n.
#
# Substituting the implicit kinematic update `h^{n+1} = h^n + theta*dt*(u.n)/|n_y|`
# (which is exact for arbitrary finite slope `h'(x)`, since `dh/dt = u_z - u_x h'
# = (u.n)/n_y`) moves the symmetric positive semi-definite boundary stiffness
#
#     K_fs(u, v) = +theta * dt * gamma * int_{Gamma_fs} (u.n)(v.n) / |n_y| dS
#
# onto the Stokes LHS, while `-gamma_top * h^n` (resp. `+gamma_bot * b^n`)
# enters as the normal traction RHS load `wall_tn`.  `K_fs` is strictly
# symmetric positive semi-definite (SPD-compatible with GMG, CG, and Cholesky),
# eliminates the "drunken sailor" free-surface instability for arbitrarily large
# `dt / tau_rlx >> 1`, and vanishes identically for steady tangential flow
# (`u . n = 0`) along sloped topography.

"""
    assemble_semquad_fssa(ss, qt; gamma_top=0.0, gamma_bot=0.0, theta_dt=0.0)
        -> SparseMatrixCSC{Float64,Int}

Assemble the symmetric positive semi-definite implicit Free-Surface
Stabilization Algorithm (FSSA; Kaus et al. 2010; Rose et al. 2017) velocity
boundary matrix on the full unconstrained velocity space (`2*Nu x 2*Nu`):

    K_fs(u, v) = theta_dt * gamma * int_{Gamma} (u.n)(v.n) / max(|n_y|, 1e-12) dS,

summed over the top (`:yplus`, with `gamma_top`) and/or bottom (`:yminus`, with
`gamma_bot`) domain boundaries.  Returns an all-zero sparse matrix of size
`(2*Nu, 2*Nu)` when `theta_dt == 0` or both restoring coefficients vanish.
"""
function assemble_semquad_fssa(ss::SemStokes, qt::Quadtree;
                               gamma_top::Float64=0.0,
                               gamma_bot::Float64=0.0,
                               theta_dt::Float64=0.0)
    isfinite(gamma_top) && gamma_top >= 0.0 ||
        throw(ArgumentError("gamma_top must be finite and >= 0 (got $gamma_top)"))
    isfinite(gamma_bot) && gamma_bot >= 0.0 ||
        throw(ArgumentError("gamma_bot must be finite and >= 0 (got $gamma_bot)"))
    isfinite(theta_dt) && theta_dt >= 0.0 ||
        throw(ArgumentError("theta_dt must be finite and >= 0 (got $theta_dt)"))
    su = ss.su
    nu = su.N
    Nu2 = 2 * nu
    if theta_dt == 0.0 || (gamma_top == 0.0 && gamma_bot == 0.0)
        return spzeros(Float64, Nu2, Nu2)
    end
    g = su.geom
    n = su.p + 1
    fd = make_fedata(su.p, ss.q)
    phi = fd.phi_v
    nq = fd.nq
    bmask = _semquad_boundary_face_mask(qt, su)
    leaves = su.leaves

    I_idx = Int[]
    J_idx = Int[]
    V_val = Float64[]
    fnodes = Vector{Int}(undef, n)

    @inbounds for it in eachindex(leaves)
        b = 4 * (it - 1)
        do_bot = gamma_bot > 0.0 && bmask[b + 3] != 0x00
        do_top = gamma_top > 0.0 && bmask[b + 4] != 0x00
        (do_bot || do_top) || continue
        lf = leaves[it]
        uids = su.elem[lf]
        for pass in 1:2
            if pass == 1
                do_bot || continue
                side = :yminus
                gam = gamma_bot
                for i in 1:n
                    fnodes[i] = uids[i]
                end
            else
                do_top || continue
                side = :yplus
                gam = gamma_top
                off = (n - 1) * n
                for i in 1:n
                    fnodes[i] = uids[off + i]
                end
            end
            fm = face_metric(g, su, lf, side, fd)
            for q in 1:nq
                wt = face_weight(fm, fd, q)
                nx_, ny_ = face_normal(fm, q)
                inv_ny = 1.0 / max(abs(ny_), 1.0e-12)
                fac = theta_dt * gam * wt * inv_ny
                cxx = fac * nx_ * nx_
                cxz = fac * nx_ * ny_
                czz = fac * ny_ * ny_
                for b_i in 1:n
                    gb = fnodes[b_i]
                    pb = phi[b_i, q]
                    for a_i in 1:n
                        ga = fnodes[a_i]
                        pab = phi[a_i, q] * pb
                        if cxx != 0.0
                            push!(I_idx, ga); push!(J_idx, gb); push!(V_val, cxx * pab)
                        end
                        if cxz != 0.0
                            push!(I_idx, ga); push!(J_idx, nu + gb); push!(V_val, cxz * pab)
                            push!(I_idx, nu + ga); push!(J_idx, gb); push!(V_val, cxz * pab)
                        end
                        if czz != 0.0
                            push!(I_idx, nu + ga); push!(J_idx, nu + gb); push!(V_val, czz * pab)
                        end
                    end
                end
            end
        end
    end
    Kfs = sparse(I_idx, J_idx, V_val, Nu2, Nu2)
    return SparseMatrixCSC{Float64,Int}(0.5 * (Kfs + sparse(transpose(Kfs))))
end

# Sample `(ux, uz)` on `sq` along logical wall `T_val` (`1.0` for top, `0.0` for
# bottom) at horizontal coordinates `xs in [0, Lx]` using exact logical leaf
# descent and 1-D GLL Lagrange interpolation on the boundary edge.
function _fs_sample_wall_velocity(sq::SemQuad, ux::Vector{Float64},
                                  uz::Vector{Float64}, xs::Vector{Float64},
                                  T_val::Float64)
    n = sq.p + 1
    rule = gll_rule_cached(sq.p)
    leaves = Set(sq.leaves)
    Lx = sq.Lx
    m = length(xs)
    ux_b = Vector{Float64}(undef, m)
    uz_b = Vector{Float64}(undef, m)
    j_edge = T_val > 0.5 ? n : 1
    row_off = (j_edge - 1) * n
    @inbounds for k in 1:m
        S = clamp(xs[k] / Lx, 0.0, 1.0)
        lf = locate_leaf_logical(sq, S, T_val, leaves)
        xi, _ = leaf_ref(sq, lf, S, T_val)
        xi = clamp(xi, -1.0, 1.0)
        lx = lagrange_values(rule, xi)
        ids = sq.elem[lf]
        vx = 0.0
        vz = 0.0
        for i in 1:n
            gid = ids[row_off + i]
            w = lx[i]
            vx += w * ux[gid]
            vz += w * uz[gid]
        end
        ux_b[k] = vx
        uz_b[k] = vz
    end
    return ux_b, uz_b
end

# Advance one 1-D free-surface elevation profile `h(xs)` over `dt` solving
#   (h^{n+1} - h^n)/dt + u_x dh/dx = u_z + kappa_surf * d^2 h^{n+1} / dx^2
# with conservative finite-volume diffusion (exact mean conservation) and either
# implicit first-order upwind advection (`:semi_implicit`) or explicit spline
# slope advection (`:euler`).
function _fs_advance_profile(xs::Vector{Float64}, h::Vector{Float64},
                             hm::Vector{Float64}, uniform::Bool,
                             inv_dx::Float64, spline_bc::Symbol,
                             ux_b::Vector{Float64}, uz_b::Vector{Float64},
                             dt::Float64, kappa_surf::Float64,
                             scheme::Symbol)
    m = length(xs)
    a = zeros(Float64, m - 1)
    b = ones(Float64, m)
    c = zeros(Float64, m - 1)
    rhs = Vector{Float64}(undef, m)

    if scheme === :kinematic || scheme === :euler
        # Exact normal kinematic flux `u_z - u_x * h'(x) = (u.n)/n_y`, matching
        # the FSSA linearization and conserving incompressible volume
        # `int (u_z - u_x h') dx = int div(u) dV = 0` at finite amplitude.
        @inbounds for i in 1:m
            _, hp, _ = _fs_spline_eval(xs, h, hm, uniform, inv_dx, xs[i])
            rhs[i] = h[i] + dt * (uz_b[i] - ux_b[i] * hp)
        end
    else
        # `:semi_implicit`: unconditionally stable upwind advection on LHS.
        @inbounds for i in 1:m
            rhs[i] = h[i] + dt * uz_b[i]
        end
        @inbounds for i in 2:(m - 1)
            u = ux_b[i]
            if u > 0.0
                coeff = dt * u / (xs[i] - xs[i - 1])
                b[i] += coeff
                a[i - 1] -= coeff
            elseif u < 0.0
                coeff = -dt * u / (xs[i + 1] - xs[i])
                b[i] += coeff
                c[i] -= coeff
            end
        end
        # Boundary advection when spline is not zero-slope clamped:
        if spline_bc === :natural
            @inbounds begin
                if ux_b[1] < 0.0
                    coeff = -dt * ux_b[1] / (xs[2] - xs[1])
                    b[1] += coeff
                    c[1] -= coeff
                end
                if ux_b[m] > 0.0
                    coeff = dt * ux_b[m] / (xs[m] - xs[m - 1])
                    b[m] += coeff
                    a[m - 1] -= coeff
                end
            end
        end
    end

    if kappa_surf > 0.0
        # Conservative finite-volume implicit diffusion with homogeneous Neumann
        # boundary fluxes: preserves `sum_i w_i h_i` to machine precision.
        w = Vector{Float64}(undef, m)
        @inbounds begin
            w[1] = 0.5 * (xs[2] - xs[1])
            for i in 2:(m - 1)
                w[i] = 0.5 * (xs[i + 1] - xs[i - 1])
            end
            w[m] = 0.5 * (xs[m] - xs[m - 1])
            for i in 1:(m - 1)
                cf = dt * kappa_surf / (xs[i + 1] - xs[i])
                b[i] += cf / w[i]
                c[i] -= cf / w[i]
                b[i + 1] += cf / w[i + 1]
                a[i] -= cf / w[i + 1]
            end
        end
    end

    if (scheme === :kinematic || scheme === :euler) && kappa_surf == 0.0
        return rhs
    end
    return _fs_tridiag_solve(a, b, c, rhs)
end

"""
    advance_free_surface(g::FreeSurfaceBox, sq::SemQuad, ux, uz, dt;
                         top=true, bot=false, kappa_surf=0.0,
                         scheme=:kinematic) -> FreeSurfaceBox

Advance the free-surface elevation profile(s) of `g` over time step `dt` by
solving the 1-D kinematic free-surface equation

    dh/dt + u_x * dh/dx = u_z + kappa_surf * d^2 h / dx^2

along the top (`top = true`) and/or bottom (`bot = true`) boundary using the
velocity field `(ux, uz)` on `sq`.  Returns a new immutable
[`FreeSurfaceBox`](@ref) with recomputed `C^2` cubic-spline coefficients and a
fresh geometry stamp.

`scheme = :kinematic` (default; `:euler` is an alias) evaluates the exact
normal kinematic velocity `u_z - u_x * h'(x) = (u . n) / n_y` from the `C^2`
cubic-spline slope (matching the FSSA linearization and conserving
incompressible volume `int (u_z - u_x h') dx = int div(u) dV = 0` at finite
amplitude), while treating surface diffusion `kappa_surf` implicitly via
conservative finite volumes.  `scheme = :semi_implicit` treats horizontal
surface advection with unconditionally stable implicit first-order upwinding
for steep high-CFL lateral advection.
"""
function advance_free_surface(g::FreeSurfaceBox, sq::SemQuad,
                              ux::Vector{Float64}, uz::Vector{Float64},
                              dt::Float64;
                              top::Bool=true, bot::Bool=false,
                              kappa_surf::Float64=0.0,
                              scheme::Symbol=:kinematic)
    isfinite(dt) && dt >= 0.0 ||
        throw(ArgumentError("advance_free_surface: dt must be finite and >= 0 (got $dt)"))
    isfinite(kappa_surf) && kappa_surf >= 0.0 ||
        throw(ArgumentError("advance_free_surface: kappa_surf must be finite and >= 0 (got $kappa_surf)"))
    scheme in (:kinematic, :semi_implicit, :euler) ||
        throw(ArgumentError("advance_free_surface: scheme must be :kinematic, :semi_implicit or :euler (got :$scheme)"))
    length(ux) == sq.N && length(uz) == sq.N ||
        throw(ArgumentError("advance_free_surface: velocity lengths ($(length(ux)), $(length(uz))) != sq.N ($(sq.N))"))
    ((!top && !bot) || dt == 0.0) && return g

    top_new = g.top_h
    if top
        ux_t, uz_t = _fs_sample_wall_velocity(sq, ux, uz, g.xs, 1.0)
        top_new = _fs_advance_profile(g.xs, g.top_h, g.top_m, g.uniform,
                                      g.inv_dx, g.spline_bc, ux_t, uz_t, dt,
                                      kappa_surf, scheme)
    end
    bot_new = g.bot_h
    if bot
        ux_b, uz_b = _fs_sample_wall_velocity(sq, ux, uz, g.xs, 0.0)
        bot_new = _fs_advance_profile(g.xs, g.bot_h, g.bot_m, g.uniform,
                                      g.inv_dx, g.spline_bc, ux_b, uz_b, dt,
                                      kappa_surf, scheme)
    end
    return FreeSurfaceBox(g.Lx, g.xs, top_new; bot_h=bot_new,
                          spline_bc=g.spline_bc)
end

"""
    ale_mesh_velocity_z(g_old::FreeSurfaceBox, g_new::FreeSurfaceBox,
                        sq::SemQuad, dt::Float64) -> Vector{Float64}

Compute the vertical ALE mesh velocity `u_mesh_z = (y_new - y_old) / dt` at
every global node of `sq` (built on `g_old`) as the free-surface geometry
deforms from `g_old` to `g_new` over time step `dt`.  Because the horizontal
map `x(S) = Lx * S` is stationary, `u_mesh_x == 0` identically.
"""
function ale_mesh_velocity_z(g_old::FreeSurfaceBox, g_new::FreeSurfaceBox,
                             sq::SemQuad, dt::Float64)
    isfinite(dt) && dt > 0.0 ||
        throw(ArgumentError("ale_mesh_velocity_z: dt must be finite and > 0 (got $dt)"))
    uz_mesh = Vector{Float64}(undef, sq.N)
    inv_dt = 1.0 / dt
    @inbounds for gid in 1:sq.N
        x, y = sq.coords[gid]
        T = height(g_old, x, y)
        h_new = fs_top_elevation(g_new, x)
        b_new = fs_bot_elevation(g_new, x)
        y_new = b_new + T * (1.0 + h_new - b_new)
        uz_mesh[gid] = (y_new - y) * inv_dt
    end
    return uz_mesh
end
