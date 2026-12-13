# ALE free-surface kinematic advection (`advance_free_surface`) and mesh
# velocity reconstruction (`ale_mesh_velocity`, `ale_mesh_velocity_z`).

# ---------------------------------------------------------------------------
# 3. Kinematic free-surface updates (FreeSurfaceBox & FreeSurfaceAnnulus)
# ---------------------------------------------------------------------------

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
    is_per = _geom_periodic_x(sq.geom)
    @inbounds for k in 1:m
        S = clamp(xs[k] / Lx, 0.0, 1.0)
        if is_per && k == m
            S = 0.0
        end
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
    if is_per
        ux_b[m] = ux_b[1]
        uz_b[m] = uz_b[1]
    end
    return ux_b, uz_b
end

# Sample polar velocity `(u_r, u_phi)` on `sq` along logical radial wall `S_val`
# (`1.0` for outer `:xplus`, `0.0` for inner `:xminus`) at angular knots `phis`.
function _fsa_sample_wall_velocity(g::FreeSurfaceAnnulus, sq::SemQuad,
                                   ux::Vector{Float64}, uz::Vector{Float64},
                                   phis::Vector{Float64}, S_val::Float64)
    n = sq.p + 1
    rule = gll_rule_cached(sq.p)
    leaves = Set(sq.leaves)
    m = length(phis)
    ur_b = Vector{Float64}(undef, m)
    uphi_b = Vector{Float64}(undef, m)
    i_edge = S_val > 0.5 ? n : 1
    inv_Phi = 1.0 / g.Φ
    @inbounds for k in 1:m
        phi = phis[k]
        T = clamp(phi * inv_Phi, 0.0, 1.0)
        if g.seam === :periodic && k == m
            T = 0.0
        end
        lf = locate_leaf_logical(sq, S_val, T, leaves)
        _, eta = leaf_ref(sq, lf, S_val, T)
        eta = clamp(eta, -1.0, 1.0)
        ly = lagrange_values(rule, eta)
        ids = sq.elem[lf]
        vx = 0.0
        vz = 0.0
        for j in 1:n
            gid = ids[(j - 1) * n + i_edge]
            w = ly[j]
            vx += w * ux[gid]
            vz += w * uz[gid]
        end
        sp, cp = sincos(phi)
        ur_b[k] = vx * cp + vz * sp
        uphi_b[k] = -vx * sp + vz * cp
    end
    if g.seam === :periodic
        ur_b[m] = ur_b[1]
        uphi_b[m] = uphi_b[1]
    end
    return ur_b, uphi_b
end

# Advance one 1-D free-surface elevation profile `h(xs)` over `dt` solving
#   (h^{n+1} - h^n)/dt + u_x dh/dx = u_z + kappa_surf * d^2 h^{n+1} / dx^2
# with conservative finite-volume diffusion (exact mean conservation) and either
# implicit first-order upwind advection (`:semi_implicit`) or explicit spline
# slope advection (`:kinematic` / `:euler`).
function _fs_advance_profile(xs::Vector{Float64}, h::Vector{Float64},
                             hm::Vector{Float64}, uniform::Bool,
                             inv_dx::Float64, spline_bc::Symbol,
                             ux_b::Vector{Float64}, uz_b::Vector{Float64},
                             dt::Float64, kappa_surf::Float64,
                             scheme::Symbol; periodic::Bool=false)
    m = length(xs)
    if periodic
        mu = m - 1
        a = zeros(Float64, mu - 1)
        b = ones(Float64, mu)
        c = zeros(Float64, mu - 1)
        a_wrap = 0.0
        c_wrap = 0.0
        rhs = Vector{Float64}(undef, mu)
        if scheme === :kinematic || scheme === :euler
            @inbounds for i in 1:mu
                _, hp, _ = _fs_spline_eval(xs, h, hm, uniform, inv_dx, xs[i])
                rhs[i] = h[i] + dt * (uz_b[i] - ux_b[i] * hp)
            end
        else
            @inbounds for i in 1:mu
                rhs[i] = h[i] + dt * uz_b[i]
                u = ux_b[i]
                if u > 0.0
                    dxm = i > 1 ? (xs[i] - xs[i - 1]) : (xs[m] - xs[mu])
                    coeff = dt * u / dxm
                    b[i] += coeff
                    if i > 1
                        a[i - 1] -= coeff
                    else
                        a_wrap -= coeff
                    end
                elseif u < 0.0
                    dxp = i < mu ? (xs[i + 1] - xs[i]) : (xs[m] - xs[mu])
                    coeff = -dt * u / dxp
                    b[i] += coeff
                    if i < mu
                        c[i] -= coeff
                    else
                        c_wrap -= coeff
                    end
                end
            end
        end
        if kappa_surf > 0.0
            w = Vector{Float64}(undef, mu)
            dx_last = xs[m] - xs[mu]
            @inbounds begin
                w[1] = 0.5 * ((xs[2] - xs[1]) + dx_last)
                for i in 2:mu
                    w[i] = 0.5 * ((xs[i + 1] - xs[i]) + (xs[i] - xs[i - 1]))
                end
                for i in 1:(mu - 1)
                    cf = dt * kappa_surf / (xs[i + 1] - xs[i])
                    b[i] += cf / w[i]
                    c[i] -= cf / w[i]
                    b[i + 1] += cf / w[i + 1]
                    a[i] -= cf / w[i + 1]
                end
                cf_w = dt * kappa_surf / dx_last
                b[mu] += cf_w / w[mu]
                c_wrap -= cf_w / w[mu]
                b[1] += cf_w / w[1]
                a_wrap -= cf_w / w[1]
            end
        end
        h_u = ((scheme === :kinematic || scheme === :euler) && kappa_surf == 0.0) ?
              rhs : _fs_cyclic_tridiag_solve(a, b, c, rhs, a_wrap, c_wrap)
        h_out = Vector{Float64}(undef, m)
        @inbounds for i in 1:mu
            h_out[i] = h_u[i]
        end
        h_out[m] = h_u[1]
        return h_out
    end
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

# Advance one 1-D radial elevation profile `h(phis)` on `FreeSurfaceAnnulus`:
#   dh/dt + (u_phi / (R_w + h)) * dh/dphi = u_r + (kappa_surf / R_w^2) * d^2h/dphi^2
# handling both wedge (`periodic = false`) and closed ring (`periodic = true`).
function _fsa_advance_profile(phis::Vector{Float64}, h::Vector{Float64},
                              hm::Vector{Float64}, uniform::Bool,
                              inv_dphi::Float64, spline_bc::Symbol,
                              R_w::Float64, periodic::Bool,
                              ur_b::Vector{Float64}, uphi_b::Vector{Float64},
                              dt::Float64, kappa_surf::Float64,
                              scheme::Symbol)
    m = length(phis)
    if !periodic
        # Angular advection speed `omega = u_phi / (R_w + h)` on wedge [0, Phi]
        omega_b = Vector{Float64}(undef, m)
        @inbounds for i in 1:m
            omega_b[i] = uphi_b[i] / max(R_w + h[i], 1.0e-12)
        end
        kappa_phi = kappa_surf / (R_w * R_w)
        return _fs_advance_profile(phis, h, hm, uniform, inv_dphi, spline_bc,
                                   omega_b, ur_b, dt, kappa_phi, scheme)
    end
    # Periodic ring: unique unknowns `1:(m - 1)` with wrap at `m -> 1`.
    mu = m - 1
    a = zeros(Float64, mu - 1)
    b = ones(Float64, mu)
    c = zeros(Float64, mu - 1)
    a_wrap = 0.0
    c_wrap = 0.0
    rhs = Vector{Float64}(undef, mu)

    if scheme === :kinematic || scheme === :euler
        @inbounds for i in 1:mu
            _, hp, _ = _fs_spline_eval(phis, h, hm, uniform, inv_dphi, phis[i])
            omega = uphi_b[i] / max(R_w + h[i], 1.0e-12)
            rhs[i] = h[i] + dt * (ur_b[i] - omega * hp)
        end
    else
        @inbounds for i in 1:mu
            rhs[i] = h[i] + dt * ur_b[i]
            omega = uphi_b[i] / max(R_w + h[i], 1.0e-12)
            if omega > 0.0
                dpm = i > 1 ? (phis[i] - phis[i - 1]) : (phis[m] - phis[mu])
                coeff = dt * omega / dpm
                b[i] += coeff
                if i > 1
                    a[i - 1] -= coeff
                else
                    a_wrap -= coeff
                end
            elseif omega < 0.0
                dpp = i < mu ? (phis[i + 1] - phis[i]) : (phis[m] - phis[mu])
                coeff = -dt * omega / dpp
                b[i] += coeff
                if i < mu
                    c[i] -= coeff
                else
                    c_wrap -= coeff
                end
            end
        end
    end

    if kappa_surf > 0.0
        kappa_phi = kappa_surf / (R_w * R_w)
        w = Vector{Float64}(undef, mu)
        dp_last = phis[m] - phis[mu]
        @inbounds begin
            w[1] = 0.5 * ((phis[2] - phis[1]) + dp_last)
            for i in 2:mu
                w[i] = 0.5 * ((phis[i + 1] - phis[i]) + (phis[i] - phis[i - 1]))
            end
            for i in 1:(mu - 1)
                cf = dt * kappa_phi / (phis[i + 1] - phis[i])
                b[i] += cf / w[i]
                c[i] -= cf / w[i]
                b[i + 1] += cf / w[i + 1]
                a[i] -= cf / w[i + 1]
            end
            cf_w = dt * kappa_phi / dp_last
            b[mu] += cf_w / w[mu]
            c_wrap -= cf_w / w[mu]
            b[1] += cf_w / w[1]
            a_wrap -= cf_w / w[1]
        end
    end

    h_u = ((scheme === :kinematic || scheme === :euler) && kappa_surf == 0.0) ?
          rhs : _fs_cyclic_tridiag_solve(a, b, c, rhs, a_wrap, c_wrap)
    h_out = Vector{Float64}(undef, m)
    @inbounds for i in 1:mu
        h_out[i] = h_u[i]
    end
    h_out[m] = h_u[1]
    return h_out
end

"""
    advance_free_surface(g::FreeSurfaceBox, sq::SemQuad, ux, uz, dt;
                         top=true, bot=false, kappa_surf=0.0,
                         scheme=:kinematic, surface_process=nothing,
                         ale_smoothing=..., ale_stiff_wall=...) -> FreeSurfaceBox
    advance_free_surface(g::FreeSurfaceAnnulus, sq::SemQuad, ux, uz, dt;
                         top=true, bot=false, kappa_surf=0.0,
                         scheme=:kinematic, surface_process=nothing,
                         ale_smoothing=..., ale_stiff_wall=...) -> FreeSurfaceAnnulus

Advance the free-surface elevation profile(s) of `g` over time step `dt` by
solving the 1-D kinematic free-surface equation along the top/outer
(`top = true`) and/or bottom/inner (`bot = true`) boundary using the velocity
field `(ux, uz)` on `sq`, optionally followed by an operator-split surface
process (`surface_process::AbstractSurfaceProcess`, applied to the top/outer
surface).  Returns a new immutable geometry with recomputed `C^2` cubic-spline
coefficients, optional harmonic/weighted-Laplace internal ALE smoothing, and a
fresh geometry stamp.

`scheme = :kinematic` (default; `:euler` is an alias) evaluates the exact
normal kinematic velocity `(u . n) / n_up` from the `C^2` cubic-spline slope
(matching the FSSA linearization and conserving incompressible volume at finite
amplitude), while treating surface diffusion `kappa_surf` implicitly via
conservative finite volumes.  `scheme = :semi_implicit` treats tangential
surface advection with unconditionally stable implicit first-order upwinding.
"""
function advance_free_surface(g::FreeSurfaceBox, sq::SemQuad,
                              ux::Vector{Float64}, uz::Vector{Float64},
                              dt::Float64;
                              top::Bool=true, bot::Bool=false,
                              kappa_surf::Float64=0.0,
                              scheme::Symbol=:kinematic,
                              surface_process::Union{Nothing,AbstractSurfaceProcess}=nothing,
                              ale_smoothing::Symbol=(g.harmonic === nothing ? :linear : g.harmonic.mode),
                              ale_stiff_wall::Float64=(g.harmonic === nothing ? 0.0 : g.harmonic.stiff_wall),
                              ny_h::Int=(g.harmonic === nothing ? 17 : length(g.harmonic.t_knots)))
    isfinite(dt) && dt >= 0.0 ||
        throw(ArgumentError("advance_free_surface: dt must be finite and >= 0 (got $dt)"))
    isfinite(kappa_surf) && kappa_surf >= 0.0 ||
        throw(ArgumentError("advance_free_surface: kappa_surf must be finite and >= 0 (got $kappa_surf)"))
    scheme in (:kinematic, :semi_implicit, :euler) ||
        throw(ArgumentError("advance_free_surface: scheme must be :kinematic, :semi_implicit or :euler (got :$scheme)"))
    length(ux) == sq.N && length(uz) == sq.N ||
        throw(ArgumentError("advance_free_surface: velocity lengths ($(length(ux)), $(length(uz))) != sq.N ($(sq.N))"))
    ((!top && !bot) || dt == 0.0) && return g

    is_per = g.seam === :periodic_x
    top_new = g.top_h
    if top
        ux_t, uz_t = _fs_sample_wall_velocity(sq, ux, uz, g.xs, 1.0)
        top_new = _fs_advance_profile(g.xs, g.top_h, g.top_m, g.uniform,
                                      g.inv_dx, g.spline_bc, ux_t, uz_t, dt,
                                      kappa_surf, scheme; periodic=is_per)
        if surface_process !== nothing
            top_new = _apply_surface_process(surface_process, g.xs, top_new, dt;
                                             periodic=is_per)
        end
    end
    bot_new = g.bot_h
    if bot
        ux_b, uz_b = _fs_sample_wall_velocity(sq, ux, uz, g.xs, 0.0)
        bot_new = _fs_advance_profile(g.xs, g.bot_h, g.bot_m, g.uniform,
                                      g.inv_dx, g.spline_bc, ux_b, uz_b, dt,
                                      kappa_surf, scheme; periodic=is_per)
    end
    return FreeSurfaceBox(g.Lx, g.xs, top_new; bot_h=bot_new,
                          seam=g.seam, spline_bc=g.spline_bc,
                          ale_smoothing=ale_smoothing,
                          ale_stiff_wall=ale_stiff_wall,
                          ny_h=ny_h)
end

function advance_free_surface(g::FreeSurfaceAnnulus, sq::SemQuad,
                              ux::Vector{Float64}, uz::Vector{Float64},
                              dt::Float64;
                              top::Bool=true, bot::Bool=false,
                              kappa_surf::Float64=0.0,
                              scheme::Symbol=:kinematic,
                              surface_process::Union{Nothing,AbstractSurfaceProcess}=nothing,
                              ale_smoothing::Symbol=(g.harmonic === nothing ? :linear : g.harmonic.mode),
                              ale_stiff_wall::Float64=(g.harmonic === nothing ? 0.0 : g.harmonic.stiff_wall),
                              nr_h::Int=(g.harmonic === nothing ? 17 : length(g.harmonic.s_knots)))
    isfinite(dt) && dt >= 0.0 ||
        throw(ArgumentError("advance_free_surface: dt must be finite and >= 0 (got $dt)"))
    isfinite(kappa_surf) && kappa_surf >= 0.0 ||
        throw(ArgumentError("advance_free_surface: kappa_surf must be finite and >= 0 (got $kappa_surf)"))
    scheme in (:kinematic, :semi_implicit, :euler) ||
        throw(ArgumentError("advance_free_surface: scheme must be :kinematic, :semi_implicit or :euler (got :$scheme)"))
    length(ux) == sq.N && length(uz) == sq.N ||
        throw(ArgumentError("advance_free_surface: velocity lengths ($(length(ux)), $(length(uz))) != sq.N ($(sq.N))"))
    ((!top && !bot) || dt == 0.0) && return g

    is_per = g.seam === :periodic
    top_new = g.top_h
    if top
        ur_t, uphi_t = _fsa_sample_wall_velocity(g, sq, ux, uz, g.phis, 1.0)
        top_new = _fsa_advance_profile(g.phis, g.top_h, g.top_m, g.uniform,
                                       g.inv_dphi, g.spline_bc, g.R1, is_per,
                                       ur_t, uphi_t, dt, kappa_surf, scheme)
        if surface_process !== nothing
            s_arc = g.R1 .* g.phis
            top_new = _apply_surface_process(surface_process, s_arc, top_new, dt;
                                             periodic=is_per)
        end
    end
    bot_new = g.bot_h
    if bot
        ur_b, uphi_b = _fsa_sample_wall_velocity(g, sq, ux, uz, g.phis, 0.0)
        bot_new = _fsa_advance_profile(g.phis, g.bot_h, g.bot_m, g.uniform,
                                       g.inv_dphi, g.spline_bc, g.R0, is_per,
                                       ur_b, uphi_b, dt, kappa_surf, scheme)
    end
    return FreeSurfaceAnnulus(g.R0, g.R1, g.Φ, g.phis, top_new; bot_h=bot_new,
                              seam=g.seam, spline_bc=g.spline_bc,
                              ale_smoothing=ale_smoothing,
                              ale_stiff_wall=ale_stiff_wall,
                              nr_h=nr_h)
end

# ---------------------------------------------------------------------------
# 4. 2-D and 1-D ALE mesh velocity operators
# ---------------------------------------------------------------------------

"""
    ale_mesh_velocity(g_old, g_new, sq::SemQuad, dt::Float64)
        -> (ux_mesh::Vector{Float64}, uz_mesh::Vector{Float64})

Compute the 2-D ALE mesh velocity `(u_mesh_x, u_mesh_z) = (x_new - x_old, y_new - y_old) / dt`
at every global node of `sq` (built on `g_old`) as a free-surface geometry
([`FreeSurfaceBox`](@ref) or [`FreeSurfaceAnnulus`](@ref), with either `:linear`
or harmonic `:laplace`/`:weighted_laplace` internal smoothing) deforms from
`g_old` to `g_new` over time step `dt`.
"""
function ale_mesh_velocity(g_old::FreeSurfaceBox, g_new::FreeSurfaceBox,
                           sq::SemQuad, dt::Float64)
    isfinite(dt) && dt > 0.0 ||
        throw(ArgumentError("ale_mesh_velocity: dt must be finite and > 0 (got $dt)"))
    ux_mesh = zeros(Float64, sq.N)
    uz_mesh = Vector{Float64}(undef, sq.N)
    inv_dt = 1.0 / dt
    @inbounds for gid in 1:sq.N
        x, y = sq.coords[gid]
        S, T = element_inverse(g_old, sq, x, y)
        _, y_new = logical_map(g_new, S, T)
        uz_mesh[gid] = (y_new - y) * inv_dt
    end
    return (ux_mesh, uz_mesh)
end

function ale_mesh_velocity(g_old::FreeSurfaceAnnulus, g_new::FreeSurfaceAnnulus,
                           sq::SemQuad, dt::Float64)
    isfinite(dt) && dt > 0.0 ||
        throw(ArgumentError("ale_mesh_velocity: dt must be finite and > 0 (got $dt)"))
    ux_mesh = Vector{Float64}(undef, sq.N)
    uz_mesh = Vector{Float64}(undef, sq.N)
    inv_dt = 1.0 / dt
    @inbounds for gid in 1:sq.N
        x, y = sq.coords[gid]
        S, T = element_inverse(g_old, sq, x, y)
        x_new, y_new = logical_map(g_new, S, T)
        ux_mesh[gid] = (x_new - x) * inv_dt
        uz_mesh[gid] = (y_new - y) * inv_dt
    end
    return (ux_mesh, uz_mesh)
end

"""
    ale_mesh_velocity_z(g_old::FreeSurfaceBox, g_new::FreeSurfaceBox,
                        sq::SemQuad, dt::Float64) -> Vector{Float64}

Compute the vertical ALE mesh velocity `u_mesh_z = (y_new - y_old) / dt` at
every global node of `sq` (built on `g_old`) as the free-surface geometry
deforms from `g_old` to `g_new` over time step `dt` (valid for both linear and
harmonic ALE internal mappings).
"""
function ale_mesh_velocity_z(g_old::FreeSurfaceBox, g_new::FreeSurfaceBox,
                             sq::SemQuad, dt::Float64)
    return ale_mesh_velocity(g_old, g_new, sq, dt)[2]
end
