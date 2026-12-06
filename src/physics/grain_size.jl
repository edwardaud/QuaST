# Microphysical grain-size evolution & damage (Stage W2).
#
# Reference formulations:
#   - Austin & Evans (2007), Geology 35:343-346 (paleowattmeter)
#   - Rozel, Ricard & Bercovici (2011), Geophys. J. Int. 184:719-728
#   - Dannberg et al. (2017), Geochem. Geophys. Geosyst. 18:3034-3055 (ASPECT)
#
# Governing PDE for mean grain size `d(x, y, t) > 0`:
#
#   Dd/Dt = G_g(T, z) / (p_g * d^(p_g - 1)) - R_g * Psi_disl * d^2,
#
# with Arrhenius normal grain growth
#   G_g(T, z) = grain_k * exp(-(grain_E + grain_V * (1 - z)) / T_nd),
# and dislocation-creep mechanical work rate (paleowattmeter)
#   Psi_disl = tau : edot_disl = 2 * tau_II * edot_disl.
#
# Coupling to diffusion creep (`src/physics/constitutive.jl`):
#   eta_diff(d) = eta_diff(d0) * (d / grain_d0)^grain_m.
#
# Numerical integration:
#   - Positivity-preserving Strang splitting in log-space `u = log(d)`:
#       1) Half-step reaction `dt/2` via 2-stage L-stable SDIRK2 in `u = log(d)`
#          (with exact closed-form solutions for pure growth or pure recryst),
#       2) Log-space advection over `dt` with scalar entropy viscosity (Crank-
#          Nicolson `:cn` for 2nd-order Strang splitting, or `:be`/`:bdf2`),
#       3) Second half-step reaction `dt/2`.
#   - Because `u = log(d)` is transported and clamped to `[log(d_min), log(d_max)]`,
#     `d = exp(u)` is guaranteed strictly positive everywhere and under AMR transfer.

"""
    grain_active(pr::Params) -> Bool

Return `true` when microphysical grain-size evolution or grain-size-dependent
diffusion creep is enabled on `pr` (`grain_m > 0 || grain_k > 0 ||
grain_recryst > 0`).
"""
@inline grain_active(pr::Params) =
    pr.grain_m > 0.0 || pr.grain_k > 0.0 || pr.grain_recryst > 0.0

"""
    grain_growth_rate(T, z, pr) -> Float64

Arrhenius normal grain-growth rate constant
`G_g(T, z) = grain_k * exp(-(grain_E + grain_V * (1 - z)) / T_nd)`
with `T_nd = max(composite_Tnd(T, pr), 1e-12)`.  Returns `0.0` when
`pr.grain_k <= 0`.
"""
@inline function grain_growth_rate(T::Float64, z::Float64, pr::Params)
    pr.grain_k > 0.0 || return 0.0
    Tnd = max(composite_Tnd(T, pr), 1.0e-12)
    Q = pr.grain_E + pr.grain_V * (1.0 - z)
    return pr.grain_k * exp(-Q / Tnd)
end

"""
    grain_equilibrium_size(T, z, work_rate, pr) -> Float64

Steady-state paleowattmeter equilibrium (piezometer) grain size (Austin & Evans
2007; Rozel et al. 2011):

    d_eq = (G_g(T, z) / (grain_p * grain_recryst * work_rate))^(1 / (grain_p + 1)),

clamped to `[pr.grain_min, pr.grain_max]`.
"""
@inline function grain_equilibrium_size(T::Float64, z::Float64,
                                        work_rate::Float64, pr::Params)
    Gg = grain_growth_rate(T, z, pr)
    Rw = pr.grain_recryst * max(work_rate, 0.0)
    if Gg <= 0.0 && Rw <= 0.0
        return clamp(pr.grain_d0, pr.grain_min, pr.grain_max)
    elseif Rw <= 0.0
        return pr.grain_max
    elseif Gg <= 0.0
        return pr.grain_min
    end
    deq = (Gg / (pr.grain_p * Rw))^(1.0 / (pr.grain_p + 1.0))
    return clamp(deq, pr.grain_min, pr.grain_max)
end

# Single unconditionally positive Backward-Euler step in log-space `u = log(d)`
# solving `u - u_start - h * r(u) = 0`, where
#   r(u) = (G_g / p_g) * exp(-p_g * u) - R_w * exp(u),   r'(u) < 0 everywhere.
@inline function _grain_be_log_step(u_start::Float64, h::Float64,
                                    G_g::Float64, R_w::Float64,
                                    p_g::Float64, u_eq::Float64,
                                    u_min_cap::Float64, u_max_cap::Float64)
    # Safe finite bracket containing the unique root (or clamping cleanly when
    # u_eq lies far beyond [log(grain_min), log(grain_max)]).
    u_lo = min(u_start, max(u_eq, u_min_cap))
    u_hi = max(u_start, min(u_eq, u_max_cap))
    if u_hi <= u_lo
        return u_lo
    end
    inv_pg = 1.0 / p_g
    @inline function _eval_fg(u::Float64)
        e_grow = G_g * inv_pg * exp(clamp(-p_g * u, -700.0, 700.0))
        e_rec = R_w * exp(clamp(u, -700.0, 700.0))
        r = e_grow - e_rec
        dr = -p_g * e_grow - e_rec
        return (u - u_start - h * r, 1.0 - h * dr)
    end
    f_lo, _ = _eval_fg(u_lo)
    f_lo >= 0.0 && return u_lo
    f_hi, _ = _eval_fg(u_hi)
    f_hi <= 0.0 && return u_hi
    u = 0.5 * (u_lo + u_hi)
    for _ in 1:64
        f, df = _eval_fg(u)
        abs(f) <= 1.0e-14 * max(1.0, abs(u_start)) && return u
        if f < 0.0
            u_lo = u
        else
            u_hi = u
        end
        unew = isfinite(df) && df > 0.0 ? u - f / df : NaN
        if !isfinite(unew) || unew <= u_lo || unew >= u_hi
            unew = 0.5 * (u_lo + u_hi)
        end
        abs(unew - u) <= 4.0 * eps(max(abs(u), 1.0)) && return unew
        u = unew
    end
    return u
end

const _GRAIN_SDIRK2_GAMMA = 1.0 - 1.0 / sqrt(2.0)

"""
    grain_size_react_step(d0, dt, G_g, recryst_work, pr;
                          method=:sdirk2) -> Float64

Advance the local grain-size reaction ODE

    dd/dt = G_g / (grain_p * d^(grain_p - 1)) - recryst_work * d^2

from `d0 > 0` over time step `dt >= 0` (where `recryst_work = pr.grain_recryst *
Psi_disl >= 0`), clamped to `[pr.grain_min, pr.grain_max]`.

Pure grain growth (`recryst_work == 0`) and pure dynamic recrystallization
(`G_g == 0`) use their exact closed-form analytical solutions.  For coupled
growth + recrystallization, `method = :sdirk2` (default) uses 2-stage L-stable
Alexander SDIRK2 in log-space `u = log(d)` (2nd-order accurate, unconditionally
positive, exact stiff limit `d -> d_eq` as `dt -> Inf`); `method = :backward_euler`
uses a single log-space Backward-Euler step.
"""
function grain_size_react_step(d0::Float64, dt::Float64, G_g::Float64,
                               recryst_work::Float64, pr::Params;
                               method::Symbol=:sdirk2)
    method in (:sdirk2, :backward_euler) ||
        throw(ArgumentError("grain_size_react_step method must be :sdirk2 or :backward_euler, got :$method"))
    d_in = clamp(d0, pr.grain_min, pr.grain_max)
    (dt <= 0.0 || (G_g <= 0.0 && recryst_work <= 0.0)) && return d_in
    p_g = pr.grain_p
    if recryst_work <= 0.0
        # Exact analytical solution of dd/dt = G_g / (p_g * d^(p_g - 1))
        d_new = (d_in^p_g + dt * G_g)^(1.0 / p_g)
        return clamp(d_new, pr.grain_min, pr.grain_max)
    elseif G_g <= 0.0
        # Exact analytical solution of dd/dt = -R_w * d^2
        d_new = d_in / (1.0 + dt * recryst_work * d_in)
        return clamp(d_new, pr.grain_min, pr.grain_max)
    end
    u0 = log(d_in)
    u_eq = log(G_g / (p_g * recryst_work)) / (p_g + 1.0)
    u_min_cap = log(pr.grain_min) - 6.0
    u_max_cap = log(pr.grain_max) + 6.0
    if method === :backward_euler
        u1 = _grain_be_log_step(u0, dt, G_g, recryst_work, p_g, u_eq,
                                u_min_cap, u_max_cap)
        return clamp(exp(u1), pr.grain_min, pr.grain_max)
    end
    gam = _GRAIN_SDIRK2_GAMMA
    h1 = gam * dt
    u1 = _grain_be_log_step(u0, h1, G_g, recryst_work, p_g, u_eq,
                            u_min_cap, u_max_cap)
    k1 = (u1 - u0) / h1
    u_tilde = clamp(u0 + (1.0 - gam) * dt * k1, u_min_cap, u_max_cap)
    u2 = _grain_be_log_step(u_tilde, h1, G_g, recryst_work, p_g, u_eq,
                            u_min_cap, u_max_cap)
    return clamp(exp(u2), pr.grain_min, pr.grain_max)
end

"""
    grain_dislocation_work(sq, pr, theta, ux, uz, grain_d;
                           eta_fun=nothing) -> Vector{Float64}

Compute the nodal dislocation-creep mechanical work rate
`Psi_disl = 2 * tau_II * edot_disl` (paleowattmeter driving term) on `sq`.
For `eta_law = :composite`, partitions total strain rate into diffusion,
dislocation, and Peierls branches using `grain_d / pr.grain_d0` so pure
diffusion creep produces zero dynamic recrystallization.  For non-composite laws,
evaluates `Psi = 4 * eta * edot_II^2` using `eta_fun` (or `eta_at`).
"""
function grain_dislocation_work(sq::SemQuad, pr::Params,
                                theta::Vector{Float64},
                                ux::Vector{Float64}, uz::Vector{Float64},
                                grain_d::Vector{Float64};
                                eta_fun::Union{Nothing,Function}=nothing)
    N = sq.N
    psi = zeros(Float64, N)
    pr.grain_recryst > 0.0 || return psi
    ed_field = semquad_strain_rate_field(sq, ux, uz)
    g = sq.geom
    is_box = g isa CartesianBox
    inv_d0 = 1.0 / pr.grain_d0
    @inbounds for gid in 1:N
        x, y = sq.coords[gid]
        h = is_box ? y : height(g, x, y)
        T = (is_box ? Tbar(y, pr.H) : semquad_base_T(pr, g, x, y)) + theta[gid]
        ed = ed_field[gid]
        ed > 0.0 || continue
        dr = clamp(grain_d[gid], pr.grain_min, pr.grain_max) * inv_d0
        if pr.eta_law === :composite
            if pr.comp_rule === :isostress
                st = composite_isostress_state(T, ed, h, pr; d_ratio=dr)
                eta_c, _ = _clip_eta(st.eta, pr)
                tau_II = 2.0 * eta_c * ed
                # Scale partial dislocation fraction to actual ed
                frac_s = st.ed > 0.0 ? (st.ed_s / st.ed) : 0.0
                psi[gid] = 2.0 * tau_II * (frac_s * ed)
            else
                inv_d, inv_s, _, ed_u = composite_inv_eta(T, ed, h, pr; d_ratio=dr)
                inv_tot = inv_d + inv_s
                if pr.peierls_A > 0.0
                    _, eta_p, _, _ = _peierls_solve_tau(T, ed_u, h, pr)
                    inv_tot += (eta_p > 0.0 ? 1.0 / eta_p : Inf)
                end
                if inv_tot > 0.0 && isfinite(inv_tot) && inv_s > 0.0
                    eta_c, _ = _clip_eta(1.0 / inv_tot, pr)
                    tau_II = 2.0 * eta_c * ed
                    frac_s = inv_s / inv_tot
                    psi[gid] = 2.0 * tau_II * (frac_s * ed)
                end
            end
        else
            eta_v = eta_fun !== nothing ? Float64(eta_fun(x, y)) : eta_at(T, h, pr)[1]
            psi[gid] = 4.0 * eta_v * ed * ed
        end
    end
    return psi
end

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
                                  uz_mesh::Union{Nothing,Vector{Float64}}=nothing)
    ux_eff = ux_mesh === nothing ? ux : (ux .- ux_mesh)
    uz_eff = uz_mesh === nothing ? uz : (uz .- uz_mesh)
    nu_ev = _comp_ev_field(sq, s_n, s_nm1, ux_eff, uz_eff, dt_prev, ev, ev_cmax,
                           kappa, firststep)
    g = sq.geom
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
            for j in 1:n, i in 1:n
                k = (j - 1) * n + i
                phi[k] = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                gx[k], gz[k] = basis_grad(lm, fd, qx, qy, i, j)
                gid = ids[k]
                uxq += ux_eff[gid] * phi[k]
                uzq += uz_eff[gid] * phi[k]
            end
            cK = w * k_eff
            for l in 1:nv
                pl = phi[l]
                xl = gx[l]; zl = gz[l]
                cx = uxq * xl + uzq * zl
                for k in 1:nv
                    pk = phi[k]
                    Me[k, l] += w * pk * pl
                    Ke[k, l] += cK * (gx[k] * xl + gz[k] * zl)
                    Ce[k, l] += w * pk * cx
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
    if advection === :skew
        Cmat = 0.5 * (Cmat - Cmat')
    elseif advection === :conservative
        Cmat = -Cmat'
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
        @inbounds for i in eachindex(s_new)
            s_new[i] = clamp(s_new[i], lo, hi)
        end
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
                                  eta_fun::Union{Nothing,Function}=nothing)
    N = sq.N
    (length(d_n) == N && length(d_nm1) == N && length(theta) == N &&
     length(ux) == N && length(uz) == N) ||
        throw(ArgumentError("solve_semquad_grain_size: field lengths must match sq.N ($N)"))
    adv_scheme in (:cn, :be, :bdf2) ||
        throw(ArgumentError("adv_scheme must be :cn, :be or :bdf2, got :$adv_scheme"))
    (isfinite(dt) && dt >= 0.0) ||
        throw(ArgumentError("dt must be finite and >= 0, got $dt"))
    dt == 0.0 && return clamp.(d_n, pr.grain_min, pr.grain_max)

    psi = work_rate !== nothing ? work_rate :
          grain_dislocation_work(sq, pr, theta, ux, uz, d_n; eta_fun=eta_fun)
    length(psi) == N ||
        throw(ArgumentError("work_rate length ($(length(psi))) != sq.N ($N)"))

    g = sq.geom
    is_box = g isa CartesianBox
    G_vec = Vector{Float64}(undef, N)
    R_vec = Vector{Float64}(undef, N)
    d_half = Vector{Float64}(undef, N)
    half_dt = 0.5 * dt
    @inbounds for gid in 1:N
        x, y = sq.coords[gid]
        h = is_box ? y : height(g, x, y)
        T = (is_box ? Tbar(y, pr.H) : semquad_base_T(pr, g, x, y)) + theta[gid]
        Gg = grain_growth_rate(T, h, pr)
        Rw = pr.grain_recryst * max(psi[gid], 0.0)
        G_vec[gid] = Gg
        R_vec[gid] = Rw
        d_half[gid] = grain_size_react_step(d_n[gid], half_dt, Gg, Rw, pr;
                                            method=react_method)
    end

    # Check if advection/diffusion is nonzero
    has_transport = kappa > 0.0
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
        s_prev = Vector{Float64}(undef, N)
        @inbounds for gid in 1:N
            s_half[gid] = log(clamp(d_half[gid], pr.grain_min, pr.grain_max))
            s_prev[gid] = log(clamp(d_nm1[gid], pr.grain_min, pr.grain_max))
        end
        s_adv = if adv_scheme === :cn
            _solve_semquad_scalar_cn(sq, qt, s_half, s_prev, ux, uz,
                                     dt, dt_prev, firststep;
                                     ev=ev, ev_cmax=ev_cmax, kappa=kappa,
                                     advection=advection,
                                     clamp_bounds=(log_lo, log_hi),
                                     ux_mesh=ux_mesh, uz_mesh=uz_mesh)
        else
            solve_semquad_composition_ev(sq, qt, s_half, s_prev, ux, uz,
                                         dt, dt_prev,
                                         adv_scheme === :be ? true : firststep;
                                         ev=ev, ev_cmax=ev_cmax, kappa=kappa,
                                         advection=advection,
                                         clamp_bounds=(log_lo, log_hi),
                                         ux_mesh=ux_mesh, uz_mesh=uz_mesh)
        end
        d_adv = Vector{Float64}(undef, N)
        @inbounds for gid in 1:N
            d_adv[gid] = clamp(exp(s_adv[gid]), pr.grain_min, pr.grain_max)
        end
    else
        d_adv = d_half
    end

    d_new = Vector{Float64}(undef, N)
    @inbounds for gid in 1:N
        d_new[gid] = grain_size_react_step(d_adv[gid], half_dt,
                                           G_vec[gid], R_vec[gid], pr;
                                           method=react_method)
    end
    return d_new
end
