# Crank-Nicolson scalar advection-diffusion step with EV viscosity on `sq`
# (used by Strang-split log-space grain-size transport for 2nd-order accuracy).
function _solve_semquad_scalar_cn(sq::SemQuad, qt::Quadtree,
                                  s_n::Vector{Float64},
                                  s_nm1::Vector{Float64},
                                  ux::Vector{Float64}, uz::Vector{Float64},
                                  dt::Float64, dt_prev::Float64,
                                  firststep::Bool;
                                  ev::Float64=0.5, ev_cmax::Float64=0.052,
                                  kappa::Float64=0.0,
                                  advection::Symbol=:galerkin,
                                  clamp_bounds::Union{Nothing,Tuple{Float64,Float64}}=nothing,
                                  ux_mesh::Union{Nothing,Vector{Float64}}=nothing,
                                  uz_mesh::Union{Nothing,Vector{Float64}}=nothing,
                                  rho_fun::Union{Nothing,Function}=nothing,
                                  ev_n::Union{Nothing,Vector{Float64}}=nothing,
                                  sq_next::Union{Nothing,SemQuad}=nothing)
    if sq_next !== nothing && !(sq.geom isa CartesianBox) && !(sq_next.geom isa CartesianBox)
        _ale_cg_check_compat(sq, sq_next, "_solve_semquad_scalar_cn: sq_next")
        N = sq.N
        inv_dt = 1.0 / dt
        ux_m = ux_mesh !== nothing ? ux_mesh :
               Float64[(sq_next.coords[i][1] - sq.coords[i][1]) * inv_dt for i in 1:N]
        uz_m = uz_mesh !== nothing ? uz_mesh :
               Float64[(sq_next.coords[i][2] - sq.coords[i][2]) * inv_dt for i in 1:N]
        nu_ev = _comp_ev_field(sq, ev_n === nothing ? s_n : ev_n, s_nm1,
                               ux .- ux_m, uz .- uz_m, dt_prev, ev, ev_cmax,
                               kappa, firststep)
        fd = make_fedata(sq.p, max(sq.p - 1, 1))
        M_cur = _ale_cg_mass_matrix(sq, fd; rho_fun=rho_fun)
        M_next = _ale_cg_mass_matrix(sq_next, fd; rho_fun=rho_fun)
        K_mid = 0.5 * (_assemble_semquad_ev_stiffness(sq, nu_ev; kappa=kappa) +
                       _assemble_semquad_ev_stiffness(sq_next, nu_ev; kappa=kappa))
        Cmat = _ale_cg_advection(sq, sq_next, qt, ux, uz, dt, advection,
                                 M_next, M_cur; a_bdf=1.0, c_bdf=0.0, rho_fun=rho_fun)
        cons = semquad_constraints(sq_next, qt)
        u0, Cfree, _ = _affine_constraint(N, cons, Dict{Int,Float64}())
        L = K_mid + Cmat
        A = (1.0 / dt) * M_next + 0.5 * L
        rhs = (1.0 / dt) * (M_cur * s_n) - 0.5 * (L * s_n)
        Ar = Cfree' * A * Cfree
        br = Cfree' * (rhs - A * u0)
        s_new = u0 + Cfree * (Ar \ br)
        if clamp_bounds !== nothing
            lo, hi = clamp_bounds
            _enforce_hanging_c0_bounded!(s_new, sq_next, cons, lo, hi)
        end
        return s_new
    end
    has_ale = (ux_mesh !== nothing || uz_mesh !== nothing)
    adv_div_w = (advection === :skew ? 0.5 : (advection === :conservative ? 1.0 : 0.0))
    ale_div_u = has_ale && adv_div_w != 0.0
    ux_eff = ux_mesh === nothing ? ux : (ux .- ux_mesh)
    uz_eff = uz_mesh === nothing ? uz : (uz .- uz_mesh)
    nu_ev = _comp_ev_field(sq, ev_n === nothing ? s_n : ev_n, s_nm1,
                           ux_eff, uz_eff, dt_prev, ev, ev_cmax,
                           kappa, firststep)
    g = sq.geom
    is_axisym = g isa AxisymmetricShell
    N = sq.N
    n = sq.p + 1
    nv = n * n
    fd = make_fedata(sq.p, max(sq.p - 1, 1))
    IM = Int[]; JM = Int[]; VM = Float64[]
    IK = Int[]; JK = Int[]; VK = Float64[]
    IC = Int[]; JC = Int[]; VC = Float64[]
    phi = Vector{Float64}(undef, nv)
    gx = Vector{Float64}(undef, nv)
    gz = Vector{Float64}(undef, nv)
    Me = zeros(Float64, nv, nv)
    Ke = zeros(Float64, nv, nv)
    Ce = zeros(Float64, nv, nv)
    @inbounds for (li, lf) in enumerate(sq.leaves)
        ids = sq.elem[lf]
        lm = leaf_metric(g, sq, lf, fd)
        k_eff = kappa + nu_ev[li]
        for qy in 1:fd.nq, qx in 1:fd.nq
            w = quad_measure(lm, fd, qx, qy)
            uxq = 0.0; uzq = 0.0
            div_u = 0.0; uxp = 0.0; uzp = 0.0
            for j in 1:n, i in 1:n
                k = (j - 1) * n + i
                phi[k] = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                gx[k], gz[k] = basis_grad(lm, fd, qx, qy, i, j)
                gid = ids[k]
                uxq += ux_eff[gid] * phi[k]
                uzq += uz_eff[gid] * phi[k]
                if ale_div_u
                    div_u += ux[gid] * gx[k] + uz[gid] * gz[k]
                    if is_axisym || rho_fun !== nothing
                        uxp += ux[gid] * phi[k]
                        uzp += uz[gid] * phi[k]
                    end
                end
            end
            rq = 1.0
            if rho_fun !== nothing
                xq_r, yq_r = quad_point(lm, sq, lf, fd, qx, qy)
                rq = Float64(rho_fun(xq_r, yq_r))
                if ale_div_u
                    is_axisym && (div_u += uxp / xq_r)
                    drx, dry = _rho_grad_at(rho_fun, g, xq_r, yq_r)
                    div_u = div_u + (uxp * drx + uzp * dry) / rq
                end
            elseif ale_div_u && is_axisym
                xq, _ = quad_point(lm, sq, lf, fd, qx, qy)
                div_u += uxp / xq
            end
            w_m = w * rq
            cK = w * k_eff
            for l in 1:nv
                pl = phi[l]
                xl = gx[l]; zl = gz[l]
                cx = uxq * xl + uzq * zl
                ale_div_u && (cx += adv_div_w * div_u * pl)
                for k in 1:nv
                    pk = phi[k]
                    Me[k, l] += w_m * pk * pl
                    Ke[k, l] += cK * (gx[k] * xl + gz[k] * zl)
                    Ce[k, l] += w_m * pk * cx
                end
            end
        end
        for l in 1:nv, k in 1:nv
            vm = Me[k, l]
            vm != 0.0 && (push!(IM, ids[k]); push!(JM, ids[l]); push!(VM, vm))
            vk = Ke[k, l]
            vk != 0.0 && (push!(IK, ids[k]); push!(JK, ids[l]); push!(VK, vk))
            vc = Ce[k, l]
            vc != 0.0 && (push!(IC, ids[k]); push!(JC, ids[l]); push!(VC, vc))
        end
        fill!(Me, 0.0); fill!(Ke, 0.0); fill!(Ce, 0.0)
    end
    M = sparse(IM, JM, VM, N, N)
    K = sparse(IK, JK, VK, N, N)
    Cmat = sparse(IC, JC, VC, N, N)
    if !has_ale && (advection === :skew || advection === :conservative)
        bdy_w = advection === :conservative ? 1.0 : 0.5
        Cmat = advection === :conservative ?
               SparseMatrixCSC{Float64,Int}(-Cmat') :
               SparseMatrixCSC{Float64,Int}(0.5 * (Cmat - Cmat'))
        B_bdy = _assemble_cg_advection_boundary_flux(
            sq, qt, ux_eff, uz_eff, fd, bdy_w; rho_fun=rho_fun)
        B_bdy === nothing || (Cmat = Cmat + B_bdy)
    end
    cons = semquad_constraints(sq, qt)
    u0, Cfree, _ = _affine_constraint(N, cons, Dict{Int,Float64}())
    L = K + Cmat
    A = (1.0 / dt) * M + 0.5 * L
    rhs = ((1.0 / dt) * M - 0.5 * L) * s_n
    Ar = Cfree' * A * Cfree
    br = Cfree' * (rhs - A * u0)
    s_new = u0 + Cfree * (Ar \ br)
    if clamp_bounds !== nothing
        lo, hi = clamp_bounds
        _enforce_hanging_c0_bounded!(s_new, sq, cons, lo, hi)
    end
    return s_new
end

"""
    solve_semquad_grain_size(sq, qt, pr, d_n, d_nm1, theta, ux, uz,
                             dt, dt_prev, firststep;
                             ev=0.5, ev_cmax=0.052, kappa=0.0,
                             advection=:galerkin, adv_scheme=:cn,
                             react_method=:sdirk2, ux_mesh=nothing,
                             uz_mesh=nothing,
                             work_rate=nothing, eta_fun=nothing) -> Vector{Float64}

Advance the nodal microphysical grain-size field `d` over one time step `dt`
using positivity-preserving Strang splitting:

1. Half-step (`dt / 2`) exact/SDIRK2 paleowattmeter reaction
   [`grain_size_react_step`](@ref) at every node.
2. Advection-diffusion of `s = log(d)` over `dt` (`adv_scheme = :cn` for
   2nd-order Crank–Nicolson Strang splitting, `:be` for Backward Euler, or
   `:bdf2` for BDF2 via [`solve_semquad_composition_ev`](@ref)), with scalar
   entropy viscosity and homogeneous Neumann walls.  Skipped automatically when
   velocity and `kappa` are identically zero.
3. Second half-step (`dt / 2`) paleowattmeter reaction.

Returns the updated strictly positive nodal grain-size vector clamped to
`[pr.grain_min, pr.grain_max]`.
"""
function solve_semquad_grain_size(sq::SemQuad, qt::Quadtree, pr::Params,
                                  d_n::Vector{Float64},
                                  d_nm1::Vector{Float64},
                                  theta::Vector{Float64},
                                  ux::Vector{Float64},
                                  uz::Vector{Float64},
                                  dt::Float64, dt_prev::Float64,
                                  firststep::Bool;
                                  ev::Float64=0.5,
                                  ev_cmax::Float64=0.052,
                                  kappa::Float64=0.0,
                                  advection::Symbol=:galerkin,
                                  adv_scheme::Symbol=:cn,
                                  react_method::Symbol=:sdirk2,
                                  ux_mesh::Union{Nothing,Vector{Float64}}=nothing,
                                  uz_mesh::Union{Nothing,Vector{Float64}}=nothing,
                                  work_rate::Union{Nothing,Vector{Float64}}=nothing,
                                  eta_fun::Union{Nothing,Function}=nothing,
                                  rho_fun::Union{Nothing,Function}=nothing,
                                  sq_next::Union{Nothing,SemQuad}=nothing,
                                  sq_prev::Union{Nothing,SemQuad}=nothing,
                                  theta_n::Union{Nothing,Vector{Float64}}=nothing)
    N = sq.N
    (length(d_n) == N && length(d_nm1) == N && length(theta) == N &&
     length(ux) == N && length(uz) == N &&
     (theta_n === nothing || length(theta_n) == N)) ||
        throw(ArgumentError("solve_semquad_grain_size: field lengths must match sq.N ($N)"))
    adv_scheme in (:cn, :be, :bdf2) ||
        throw(ArgumentError("adv_scheme must be :cn, :be or :bdf2, got :$adv_scheme"))
    (isfinite(dt) && dt >= 0.0) ||
        throw(ArgumentError("dt must be finite and >= 0, got $dt"))
    dt == 0.0 && return clamp.(d_n, pr.grain_min, pr.grain_max)

    use_two_mesh = (sq_next !== nothing && !(sq.geom isa CartesianBox) &&
                    !(sq_next.geom isa CartesianBox))
    use_two_mesh && _ale_cg_check_compat(sq, sq_next::SemQuad, "solve_semquad_grain_size: sq_next")

    # Align Strang reaction half-step 1 on `(sq_r1, th_r1)` (`V3-P2-04`):
    # - Moving ALE with `theta_n`: evaluate half-step 1 on `(sq, theta_n)` (Omega^n)
    #   and half-step 2 on `(sq_next, theta)` (Omega^{n+1}).
    # - Moving ALE without `theta_n` (standalone post-step `theta`): evaluate G_vec
    #   on `(sq_next, theta)` so post-step `theta` is never paired with stale `sq`.
    # - Static mesh without `theta_n`: exact historical `(sq, theta)` path bit-for-bit.
    sq_r1 = (use_two_mesh && theta_n === nothing) ? (sq_next::SemQuad) : sq
    th_r1 = theta_n === nothing ? theta : theta_n
    th_work = (use_two_mesh && theta_n !== nothing) ? theta_n : theta

    psi = work_rate !== nothing ? work_rate :
          grain_dislocation_work(sq, pr, th_work, ux, uz, d_n; eta_fun=eta_fun)
    length(psi) == N ||
        throw(ArgumentError("work_rate length ($(length(psi))) != sq.N ($N)"))

    g1 = sq_r1.geom
    is_box1 = g1 isa CartesianBox
    G_vec = Vector{Float64}(undef, N)
    R_vec = Vector{Float64}(undef, N)
    d_half = Vector{Float64}(undef, N)
    half_dt = 0.5 * dt
    @inbounds for gid in 1:N
        x, y = sq_r1.coords[gid]
        h = is_box1 ? y : height(g1, x, y)
        T = (is_box1 ? semquad_base_T(pr, y) : semquad_base_T(pr, g1, x, y)) + th_r1[gid]
        Gg = grain_growth_rate(T, h, pr)
        Rw = pr.grain_recryst * max(psi[gid], 0.0)
        G_vec[gid] = Gg
        R_vec[gid] = Rw
        d_half[gid] = grain_size_react_step(d_n[gid], half_dt, Gg, Rw, pr;
                                            method=react_method)
    end

    # Check if advection/diffusion or moving-mesh ALE is nonzero
    has_transport = kappa > 0.0 || use_two_mesh
    if !has_transport
        @inbounds for gid in 1:N
            ux_g = ux_mesh === nothing ? ux[gid] : (ux[gid] - ux_mesh[gid])
            uz_g = uz_mesh === nothing ? uz[gid] : (uz[gid] - uz_mesh[gid])
            if ux_g != 0.0 || uz_g != 0.0
                has_transport = true
                break
            end
        end
    end

    if has_transport
        log_lo = log(pr.grain_min)
        log_hi = log(pr.grain_max)
        s_half = Vector{Float64}(undef, N)
        s_n_cur = Vector{Float64}(undef, N)
        s_prev = Vector{Float64}(undef, N)
        @inbounds for gid in 1:N
            s_half[gid] = log(clamp(d_half[gid], pr.grain_min, pr.grain_max))
            s_n_cur[gid] = log(clamp(d_n[gid], pr.grain_min, pr.grain_max))
            s_prev[gid] = log(clamp(d_nm1[gid], pr.grain_min, pr.grain_max))
        end
        s_adv = if adv_scheme === :cn
            _solve_semquad_scalar_cn(sq, qt, s_half, s_prev, ux, uz,
                                     dt, dt_prev, firststep;
                                     ev=ev, ev_cmax=ev_cmax, kappa=kappa,
                                     advection=advection,
                                     clamp_bounds=(log_lo, log_hi),
                                     ux_mesh=ux_mesh, uz_mesh=uz_mesh,
                                     rho_fun=rho_fun, ev_n=s_n_cur,
                                     sq_next=sq_next)
        elseif adv_scheme === :be
            solve_semquad_composition_ev(sq, qt, s_half, s_prev, ux, uz,
                                         dt, dt_prev, true;
                                         ev=ev, ev_cmax=ev_cmax, kappa=kappa,
                                         advection=advection,
                                         clamp_bounds=(log_lo, log_hi),
                                         ux_mesh=ux_mesh, uz_mesh=uz_mesh,
                                         rho_fun=rho_fun, sq_next=sq_next)
        else
            # Self-starting 2nd-order L-stable TR-BDF2 (Bank et al. 1985) inside
            # Strang splitting (`V2-P2-06`): avoids mixing post-half-reaction
            # `s_half` with cross-step `s_prev` (which introduced an O(1) 50%
            # reaction double-counting error in pure-advection BDF2).
            gamma_tr = 2.0 - sqrt(2.0)
            dt1 = gamma_tr * dt
            dt2 = (1.0 - gamma_tr) * dt
            if use_two_mesh
                g_gam = _fs_blend_geom(sq.geom, (sq_next::SemQuad).geom, gamma_tr)
                sq_gam = make_semquad(qt, sq.p; geom=g_gam)
                s_gamma = _solve_semquad_scalar_cn(sq, qt, s_half, s_prev, ux, uz,
                                                   dt1, dt_prev, firststep;
                                                   ev=ev, ev_cmax=ev_cmax, kappa=kappa,
                                                   advection=advection,
                                                   clamp_bounds=(log_lo, log_hi),
                                                   ux_mesh=ux_mesh, uz_mesh=uz_mesh,
                                                   rho_fun=rho_fun, ev_n=s_n_cur,
                                                   sq_next=sq_gam)
                s_out = solve_semquad_composition_ev(sq_gam, qt, s_gamma, s_half, ux, uz,
                                                     dt2, dt1, false;
                                                     ev=ev, ev_cmax=ev_cmax, kappa=kappa,
                                                     advection=advection,
                                                     clamp_bounds=(log_lo, log_hi),
                                                     ux_mesh=ux_mesh, uz_mesh=uz_mesh,
                                                     rho_fun=rho_fun,
                                                     sq_next=sq_next, sq_prev=sq,
                                                     sq_u=sq)
                g_gam !== sq.geom && g_gam !== (sq_next::SemQuad).geom &&
                    evict_geometry_cache!(g_gam.stamp)
                s_out
            else
                s_gamma = _solve_semquad_scalar_cn(sq, qt, s_half, s_prev, ux, uz,
                                                   dt1, dt_prev, firststep;
                                                   ev=ev, ev_cmax=ev_cmax, kappa=kappa,
                                                   advection=advection,
                                                   clamp_bounds=(log_lo, log_hi),
                                                   ux_mesh=ux_mesh, uz_mesh=uz_mesh,
                                                   rho_fun=rho_fun, ev_n=s_n_cur)
                solve_semquad_composition_ev(sq, qt, s_gamma, s_half, ux, uz,
                                             dt2, dt1, false;
                                             ev=ev, ev_cmax=ev_cmax, kappa=kappa,
                                             advection=advection,
                                             clamp_bounds=(log_lo, log_hi),
                                             ux_mesh=ux_mesh, uz_mesh=uz_mesh,
                                             rho_fun=rho_fun)
            end
        end
        d_adv = Vector{Float64}(undef, N)
        @inbounds for gid in 1:N
            d_adv[gid] = clamp(exp(s_adv[gid]), pr.grain_min, pr.grain_max)
        end
    else
        d_adv = d_half
    end

    sq_out = use_two_mesh ? (sq_next::SemQuad) : sq
    recompute_G2 = (sq_r1 !== sq_out || th_r1 !== theta)
    d_new = Vector{Float64}(undef, N)
    if recompute_G2
        g2 = sq_out.geom
        is_box2 = g2 isa CartesianBox
        @inbounds for gid in 1:N
            x, y = sq_out.coords[gid]
            h2 = is_box2 ? y : height(g2, x, y)
            T2 = (is_box2 ? semquad_base_T(pr, y) : semquad_base_T(pr, g2, x, y)) + theta[gid]
            Gg2 = grain_growth_rate(T2, h2, pr)
            d_new[gid] = grain_size_react_step(d_adv[gid], half_dt,
                                               Gg2, R_vec[gid], pr;
                                               method=react_method)
        end
    else
        @inbounds for gid in 1:N
            d_new[gid] = grain_size_react_step(d_adv[gid], half_dt,
                                               G_vec[gid], R_vec[gid], pr;
                                               method=react_method)
        end
    end
    cons_out = semquad_constraints(sq_out, qt)
    isempty(cons_out) || _enforce_hanging_c0_bounded!(d_new, sq_out, cons_out,
                                                      pr.grain_min, pr.grain_max)
    return d_new
end
