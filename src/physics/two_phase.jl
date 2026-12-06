# Stage W5.1b: Two-phase Darcy-Stokes compaction flow (McKenzie 1984;
# Dannberg & Heister 2016, GJI 207:1343-1366).
#
# Formulation (exact Dannberg & Heister 2016 total-pressure / compaction-pressure
# splitting with lock-free phi -> 0 limit):
#
#   Total pressure:      p_t = p_f + p_c,     p_c = -xi(phi) * div(u_s)
#   Fluid pressure:      p_f = p_t - p_c
#   Solid momentum:     -div(2 eta eps'(u_s)) + grad(p_t) = f_u  (= rho_bar * g)
#   Compaction balance:  div(u_s) + p_c / xi(phi) = 0
#   Fluid mass balance: -div(K_D(phi) (grad(p_t - p_c) - rho_f * g)) - p_c / xi(phi) = S_gamma
#
#   Permeability mobility:   K_D(phi) = k0 * phi^n_perm / eta_f
#   Segregation velocity:    u_f - u_s = -(k0 * phi^(n_perm - 1) / eta_f) * (grad(p_f) - rho_f * g)
#
# Key invariants:
#   1. V3-BUG-008: analytic cancellation of `phi` in `k_phi / phi = k0 * phi^(n_perm - 1)`
#      prevents `0/0 = NaN` as `phi -> 0` for `n_perm >= 1`.
#   2. Lock-free `phi -> 0` limit: when `phi == 0` on all quadrature points
#      touching a compaction DOF, `p_c` is pinned to `0`, and `(u_s, p_t)`
#      reduces identically to standard incompressible Taylor-Hood Stokes!
#   3. Exact 1-D McKenzie (1984) compaction length `delta_c = sqrt((xi + 4/3 eta) * K_D)`
#      (for `deviatoric=true`) or `sqrt((xi + 2 eta) * K_D)` (for `deviatoric=false`).

@inline function _tp_eval_scalar(v::Real, x::Float64, y::Float64)
    return Float64(v)
end
@inline function _tp_eval_scalar(f::Function, x::Float64, y::Float64)
    return Float64(f(x, y))
end

@inline function _tp_eval_nodal(sq::SemQuad, v::AbstractVector{<:Real},
                                ids::Vector{Int}, phi::Vector{Float64}, nv::Int)
    s = 0.0
    @inbounds for k in 1:nv
        s += Float64(v[ids[k]]) * phi[k]
    end
    return s
end

@inline function _tp_mobility(phi::Float64, k0::Float64, n_perm::Float64,
                              eta_f::Float64)
    (phi <= 0.0 || k0 <= 0.0) && return 0.0
    return (k0 * (phi^n_perm)) / eta_f
end

# V3-BUG-008: exact analytic phi-cancellation in `K_D / phi = k0 * phi^(n_perm - 1) / eta_f`
# so vanishing porosity never evaluates `0/0 = NaN`.
@inline function _tp_segregation_coeff(phi::Float64, k0::Float64,
                                       n_perm::Float64, eta_f::Float64)
    (phi <= 0.0 || k0 <= 0.0) && return 0.0
    if n_perm == 1.0
        return k0 / eta_f
    elseif n_perm > 1.0
        return (k0 * (phi^(n_perm - 1.0))) / eta_f
    else
        return (k0 * (phi^(n_perm - 1.0))) / eta_f
    end
end

@inline function _tp_inv_xi(phi::Float64, eta_s::Float64, xi_fun,
                            x::Float64, y::Float64, phi_min::Float64)
    phi <= 0.0 && return 0.0
    if xi_fun !== nothing
        xi_v = Float64(xi_fun(x, y, phi))
        (isfinite(xi_v) && xi_v > 0.0) ||
            throw(ArgumentError("two-phase xi_fun returned non-positive bulk viscosity $xi_v at ($x, $y)"))
        return 1.0 / xi_v
    end
    # Default McKenzie/Dannberg-Heister compaction viscosity: xi(phi) = eta_s / max(phi, phi_min)
    # -> 1/xi(phi) = phi / eta_s smoothly vanishing to 0 as phi -> 0!
    return max(phi, phi_min) / eta_s
end

# Assemble scalar Darcy stiffness `A_D = int K_D grad(psi_a).grad(psi_b) dV`,
# inverse-compaction mass `M_xi = int (1/xi) psi_a psi_b dV`, and optional
# fluid-buoyancy + melting-volume RHS on a conforming continuous space `sp`.
function _assemble_darcy_compaction_ops(sp::SemQuad, qt::Quadtree,
                                        phi_src;
                                        k0::Float64, n_perm::Float64,
                                        eta_f::Float64, eta_s::Float64,
                                        xi_fun::Union{Nothing,Function},
                                        phi_min::Float64,
                                        rho_f_gx, rho_f_gy,
                                        gamma_src,
                                        p_t_vec::Union{Nothing,Vector{Float64}}=nothing)
    g = sp.geom
    is_box = g isa CartesianBox
    p = sp.p
    n = p + 1
    nv = n * n
    use_p_basis = (p < 2)
    fd = use_p_basis ? make_fedata(2, p) : make_fedata(p, p)
    phi_1d = use_p_basis ? fd.phi_p : fd.phi_v
    dphi_1d = use_p_basis ? fd.dphi_p : fd.dphi_v
    Np = sp.N
    phi_is_vec = phi_src isa AbstractVector{<:Real}
    phi_is_vec && length(phi_src) != Np &&
        throw(ArgumentError("phi vector length ($(length(phi_src))) != space N ($Np)"))
    p_t_vec !== nothing && length(p_t_vec) != Np &&
        throw(ArgumentError("p_t vector length ($(length(p_t_vec))) != space N ($Np)"))

    IA = Int[]; JA = Int[]; VA = Float64[]
    IM = Int[]; JM = Int[]; VM = Float64[]
    rhs = zeros(Float64, Np)
    active = falses(Np)
    psi = zeros(Float64, nv)
    gx = zeros(Float64, nv)
    gz = zeros(Float64, nv)
    Ae = zeros(Float64, nv, nv)
    Me = zeros(Float64, nv, nv)
    re = zeros(Float64, nv)

    for lf in sp.leaves
        ids = sp.elem[lf]
        fill!(Ae, 0.0); fill!(Me, 0.0); fill!(re, 0.0)
        if is_box
            hx = leaf_hx(sp, lf[1]); hy = leaf_hy(sp, lf[1])
            x0 = lf[2] * hx; y0 = lf[3] * hy
            lm = nothing
        else
            hx = 0.0; hy = 0.0; x0 = 0.0; y0 = 0.0
            lm = leaf_metric(g, sp, lf, fd)
        end
        leaf_active = false
        for qy in 1:fd.nq, qx in 1:fd.nq
            if is_box
                x = x0 + 0.5 * (fd.gl_x[qx] + 1.0) * hx
                y = y0 + 0.5 * (fd.gl_x[qy] + 1.0) * hy
                w = 0.25 * hx * hy * fd.gl_w[qx] * fd.gl_w[qy]
            else
                x, y = quad_point(lm, sp, lf, fd, qx, qy)
                w = quad_measure(lm, fd, qx, qy)
            end
            qidx = (qy - 1) * fd.nq + qx
            @inbounds for j in 1:n, i in 1:n
                k = (j - 1) * n + i
                psi[k] = phi_1d[i, qx] * phi_1d[j, qy]
                if is_box
                    gx[k] = dphi_1d[i, qx] * phi_1d[j, qy] * (2.0 / hx)
                    gz[k] = phi_1d[i, qx] * dphi_1d[j, qy] * (2.0 / hy)
                elseif use_p_basis
                    dpxi = dphi_1d[i, qx] * phi_1d[j, qy]
                    dpet = phi_1d[i, qx] * dphi_1d[j, qy]
                    gx[k] = lm.jinv[1][qidx] * dpxi + lm.jinv[2][qidx] * dpet
                    gz[k] = lm.jinv[3][qidx] * dpxi + lm.jinv[4][qidx] * dpet
                else
                    gxk, gzk = basis_grad(lm, fd, qx, qy, i, j)
                    gx[k] = gxk; gz[k] = gzk
                end
            end
            phiq = phi_is_vec ? max(_tp_eval_nodal(sp, phi_src, ids, psi, nv), 0.0) :
                   max(_tp_eval_scalar(phi_src, x, y), 0.0)
            KD = _tp_mobility(phiq, k0, n_perm, eta_f)
            ixi = _tp_inv_xi(phiq, eta_s, xi_fun, x, y, phi_min)
            if KD > 0.0 || ixi > 0.0
                leaf_active = true
            end
            fgx = _tp_eval_scalar(rho_f_gx, x, y)
            fgy = _tp_eval_scalar(rho_f_gy, x, y)
            sg = _tp_eval_scalar(gamma_src, x, y)
            dpt_x = 0.0; dpt_y = 0.0
            if p_t_vec !== nothing
                @inbounds for k in 1:nv
                    pk = p_t_vec[ids[k]]
                    dpt_x += pk * gx[k]
                    dpt_y += pk * gz[k]
                end
            end
            # Operator-split RHS (when p_t_vec !== nothing):
            #   (A_D + M_xi) p_c = int K_D (grad p_t - rho_f g) . grad w dV - int S_gamma w dV
            # Coupled RHS (when p_t_vec === nothing, with Row 3 = -A_D p_t + (A_D + M_xi) p_c):
            #   rhs = -int K_D (rho_f g) . grad w dV - int S_gamma w dV
            qx_f = KD * (dpt_x - fgx)
            qy_f = KD * (dpt_y - fgy)
            @inbounds for k in 1:nv
                re[k] += (qx_f * gx[k] + qy_f * gz[k] - sg * psi[k]) * w
            end
            if KD > 0.0 || ixi > 0.0
                wKD = w * KD
                wixi = w * ixi
                @inbounds for l in 1:nv
                    gxl = gx[l]; gzl = gz[l]; psl = psi[l]
                    for k in 1:nv
                        Ae[k, l] += wKD * (gx[k] * gxl + gz[k] * gzl)
                        Me[k, l] += wixi * (psi[k] * psl)
                    end
                end
            end
        end
        if leaf_active
            @inbounds for k in 1:nv
                active[ids[k]] = true
            end
        end
        @inbounds for k in 1:nv
            rhs[ids[k]] += re[k]
        end
        if leaf_active
            @inbounds for l in 1:nv, k in 1:nv
                va = Ae[k, l]
                vm = Me[k, l]
                va != 0.0 && (push!(IA, ids[k]); push!(JA, ids[l]); push!(VA, va))
                vm != 0.0 && (push!(IM, ids[k]); push!(JM, ids[l]); push!(VM, vm))
            end
        end
    end
    A_D = sparse(IA, JA, VA, Np, Np)
    M_xi = sparse(IM, JM, VM, Np, Np)
    return A_D, M_xi, rhs, active
end

# Project Darcy segregation velocity
#   u_f - u_s = -(k0 * phi^(n_perm - 1) / eta_f) * (grad p_f - rho_f * g)
# onto the velocity space `su` via lumped L^2 projection with exact analytic
# `phi` cancellation (`V3-BUG-008`).
function _project_darcy_fluid_velocity(su::SemQuad, sp::SemQuad,
                                       ux_s::Vector{Float64}, uz_s::Vector{Float64},
                                       p_f::Vector{Float64}, phi_src;
                                       k0::Float64, n_perm::Float64,
                                       eta_f::Float64,
                                       rho_f_gx, rho_f_gy)
    g = su.geom
    is_box = g isa CartesianBox
    Nu = su.N
    p = su.p
    n = p + 1
    nv = n * n
    same_space = (sp === su)
    q = sp.p
    nq_p = q + 1
    npv = nq_p * nq_p
    fd = make_fedata(p, same_space ? p : q)
    phi_is_vec = phi_src isa AbstractVector{<:Real}
    phi_on_su = phi_is_vec && length(phi_src) == Nu
    phi_on_sp = phi_is_vec && !phi_on_su && length(phi_src) == sp.N
    phi_is_vec && !phi_on_su && !phi_on_sp &&
        throw(ArgumentError("phi vector length ($(length(phi_src))) must match su.N ($Nu) or sp.N ($(sp.N))"))

    num_x = zeros(Float64, Nu)
    num_z = zeros(Float64, Nu)
    den = zeros(Float64, Nu)
    phi_u = zeros(Float64, nv)
    phi_p = zeros(Float64, npv)
    gpx = zeros(Float64, npv)
    gpz = zeros(Float64, npv)

    for lf in su.leaves
        uids = su.elem[lf]
        pids = sp.elem[lf]
        if is_box
            hx = leaf_hx(su, lf[1]); hy = leaf_hy(su, lf[1])
            x0 = lf[2] * hx; y0 = lf[3] * hy
            lm = nothing
        else
            hx = 0.0; hy = 0.0; x0 = 0.0; y0 = 0.0
            lm = leaf_metric(g, su, lf, fd)
        end
        for qy in 1:fd.nq, qx in 1:fd.nq
            if is_box
                x = x0 + 0.5 * (fd.gl_x[qx] + 1.0) * hx
                y = y0 + 0.5 * (fd.gl_x[qy] + 1.0) * hy
                w = 0.25 * hx * hy * fd.gl_w[qx] * fd.gl_w[qy]
            else
                x, y = quad_point(lm, su, lf, fd, qx, qy)
                w = quad_measure(lm, fd, qx, qy)
            end
            @inbounds for j in 1:n, i in 1:n
                phi_u[(j - 1) * n + i] = fd.phi_v[i, qx] * fd.phi_v[j, qy]
            end
            dpf_x = 0.0; dpf_y = 0.0
            if same_space
                @inbounds for j in 1:n, i in 1:n
                    k = (j - 1) * n + i
                    if is_box
                        gxk = fd.dphi_v[i, qx] * fd.phi_v[j, qy] * (2.0 / hx)
                        gzk = fd.phi_v[i, qx] * fd.dphi_v[j, qy] * (2.0 / hy)
                    else
                        gxk, gzk = basis_grad(lm, fd, qx, qy, i, j)
                    end
                    pk = p_f[pids[k]]
                    dpf_x += pk * gxk
                    dpf_y += pk * gzk
                end
            else
                @inbounds for b in 1:nq_p, a in 1:nq_p
                    k = (b - 1) * nq_p + a
                    phi_p[k] = fd.phi_p[a, qx] * fd.phi_p[b, qy]
                    if is_box
                        gxk = fd.dphi_p[a, qx] * fd.phi_p[b, qy] * (2.0 / hx)
                        gzk = fd.phi_p[a, qx] * fd.dphi_p[b, qy] * (2.0 / hy)
                    else
                        dpxi = fd.dphi_p[a, qx] * fd.phi_p[b, qy]
                        dpet = fd.phi_p[a, qx] * fd.dphi_p[b, qy]
                        # Chain rule via mapped inverse Jacobian on leaf metric
                        qidx = (qy - 1) * fd.nq + qx
                        gxk = lm.jinv[1][qidx] * dpxi + lm.jinv[2][qidx] * dpet
                        gzk = lm.jinv[3][qidx] * dpxi + lm.jinv[4][qidx] * dpet
                    end
                    gpx[k] = gxk; gpz[k] = gzk
                    pk = p_f[pids[k]]
                    dpf_x += pk * gxk
                    dpf_y += pk * gzk
                end
            end
            phiq = if phi_on_su
                max(_tp_eval_nodal(su, phi_src, uids, phi_u, nv), 0.0)
            elseif phi_on_sp
                max(_tp_eval_nodal(sp, phi_src, pids, same_space ? phi_u : phi_p, npv), 0.0)
            else
                max(_tp_eval_scalar(phi_src, x, y), 0.0)
            end
            seg = _tp_segregation_coeff(phiq, k0, n_perm, eta_f)
            fgx = _tp_eval_scalar(rho_f_gx, x, y)
            fgy = _tp_eval_scalar(rho_f_gy, x, y)
            # u_f - u_s = -seg * (grad p_f - rho_f * g)
            dvx = -seg * (dpf_x - fgx)
            dvz = -seg * (dpf_y - fgy)
            @inbounds for k in 1:nv
                gid = uids[k]
                wk = w * phi_u[k]
                den[gid] += wk
                num_x[gid] += wk * dvx
                num_z[gid] += wk * dvz
            end
        end
    end
    ux_f = copy(ux_s)
    uz_f = copy(uz_s)
    @inbounds for i in 1:Nu
        if den[i] > 0.0
            ux_f[i] += num_x[i] / den[i]
            uz_f[i] += num_z[i] / den[i]
        end
    end
    return ux_f, uz_f
end

function _tp_wall_dofs(sp::SemQuad, wall::Symbol)
    g = sp.geom
    sideb, sidet = nu_wall_sides(g)
    sidel, sider = (sideb === :xminus || sidet === :xminus) ?
                   (:yminus, :yplus) : (:xminus, :xplus)
    side = if wall === :bottom
        sideb
    elseif wall === :top
        sidet
    elseif wall === :left
        sidel
    elseif wall === :right
        sider
    elseif wall in (:xminus, :xplus, :yminus, :yplus)
        wall
    else
        throw(ArgumentError("unknown boundary wall :$wall in pc_dirichlet_walls"))
    end
    n = sp.p + 1
    isx = (side === :xminus || side === :xplus)
    dofs = Int[]
    for lf in sp.leaves
        _on_logical_wall(lf, side, sp) || continue
        ids = sp.elem[lf]
        if isx
            i = side === :xplus ? n : 1
            for j in 1:n
                push!(dofs, ids[(j - 1) * n + i])
            end
        else
            j = side === :yplus ? n : 1
            for i in 1:n
                push!(dofs, ids[(j - 1) * n + i])
            end
        end
    end
    return dofs
end

"""
    solve_semquad_darcy_compaction(sq::SemQuad, qt::Quadtree,
                                   ux_s, uz_s, p_s, phi;
                                   k0=1.0, n_perm=3.0, eta_f=1.0,
                                   eta_s=1.0, xi_fun=nothing, phi_min=0.0,
                                   rho_f_gx=0.0, rho_f_gy=0.0,
                                   gamma_src=0.0,
                                   pc_dirichlet_walls=Symbol[])
        -> (p_c::Vector{Float64}, p_f::Vector{Float64},
            ux_f::Vector{Float64}, uz_f::Vector{Float64})

Operator-split SPD Darcy–compaction elliptic solver on the conforming `Q_p`
quadtree space `sq` (McKenzie 1984; Dannberg & Heister 2016):

    -div(K_D(phi) grad(p_c)) + p_c / xi(phi)
        = -div(K_D(phi) (grad(p_s) - rho_f * g)) - S_gamma

with `K_D(phi) = k0 * phi^n_perm / eta_f`, `p_f = p_s - p_c`, and lock-free
fluid velocity `u_f = u_s - (k0 * phi^(n_perm - 1) / eta_f) (grad p_f - rho_f g)`
(analytic `phi` cancellation prevents `0/0 = NaN` as `phi -> 0`).  `phi` may
be a nodal vector on `sq`, a scalar constant, or a closure `(x, y) -> Float64`.
"""
function solve_semquad_darcy_compaction(sq::SemQuad, qt::Quadtree,
                                        ux_s::Vector{Float64}, uz_s::Vector{Float64},
                                        p_s::Vector{Float64}, phi;
                                        k0::Real=1.0, n_perm::Real=3.0,
                                        eta_f::Real=1.0, eta_s::Real=1.0,
                                        xi_fun::Union{Nothing,Function}=nothing,
                                        phi_min::Real=0.0,
                                        rho_f_gx::Union{Real,Function}=0.0,
                                        rho_f_gy::Union{Real,Function}=0.0,
                                        gamma_src::Union{Real,Function}=0.0,
                                        pc_dirichlet_walls::AbstractVector{Symbol}=Symbol[])
    N = sq.N
    length(ux_s) == N && length(uz_s) == N && length(p_s) == N ||
        throw(ArgumentError("solve_semquad_darcy_compaction: ux_s, uz_s, p_s must have length sq.N ($N)"))
    k0f = Float64(k0); npf = Float64(n_perm)
    eff = Float64(eta_f); esf = Float64(eta_s); pmf = Float64(phi_min)
    (isfinite(k0f) && k0f >= 0.0) || throw(ArgumentError("k0 must be finite and >= 0"))
    (isfinite(npf) && npf >= 1.0) || throw(ArgumentError("n_perm must be finite and >= 1"))
    (isfinite(eff) && eff > 0.0) || throw(ArgumentError("eta_f must be finite and > 0"))
    (isfinite(esf) && esf > 0.0) || throw(ArgumentError("eta_s must be finite and > 0"))
    (isfinite(pmf) && pmf >= 0.0) || throw(ArgumentError("phi_min must be finite and >= 0"))

    A_D, M_xi, rhs, active = _assemble_darcy_compaction_ops(
        sq, qt, phi;
        k0=k0f, n_perm=npf, eta_f=eff, eta_s=esf, xi_fun=xi_fun, phi_min=pmf,
        rho_f_gx=rho_f_gx, rho_f_gy=rho_f_gy, gamma_src=gamma_src,
        p_t_vec=p_s)

    if !any(active)
        p_c = zeros(Float64, N)
        p_f = copy(p_s)
        return (p_c=p_c, p_f=p_f, ux_f=copy(ux_s), uz_f=copy(uz_s))
    end

    cons = semquad_constraints(sq, qt)
    fixed = Dict{Int,Float64}()
    for i in 1:N
        # Preserve C^0 hanging-node conformity across active/inactive AMR faces:
        # only pin free (non-slave) inactive DOFs; slaves whose masters are all
        # inactive are automatically eliminated to 0 by `_affine_constraint`.
        (!active[i] && !haskey(cons, i)) && (fixed[i] = 0.0)
    end
    if !isempty(pc_dirichlet_walls)
        for w in pc_dirichlet_walls
            for gid in _tp_wall_dofs(sq, w)
                fixed[gid] = 0.0
            end
        end
    end
    u0, Cfree, _ = _affine_constraint(N, cons, fixed)
    A_tot = A_D + M_xi
    nf = size(Cfree, 2)
    p_c = if nf == 0
        zeros(Float64, N)
    else
        Ar = Cfree' * A_tot * Cfree
        br = Cfree' * (rhs - A_tot * u0)
        sol_c = try
            lu(Ar) \ br
        catch err
            err isa SingularException || rethrow()
            dmax_c = maximum(abs, diag(Ar)) + 1.0
            lu(Ar + (1.0e-12 * dmax_c) * I) \ br
        end
        u0 + Cfree * sol_c
    end
    p_f = p_s .- p_c
    ux_f, uz_f = _project_darcy_fluid_velocity(
        sq, sq, ux_s, uz_s, p_f, phi;
        k0=k0f, n_perm=npf, eta_f=eff,
        rho_f_gx=rho_f_gx, rho_f_gy=rho_f_gy)
    return (p_c=p_c, p_f=p_f, ux_f=ux_f, uz_f=uz_f)
end

"""
    solve_semquad_two_phase_stokes(ss::SemStokes, qt::Quadtree,
                                   eta_fun::Function, fx::Function, fz::Function,
                                   phi; k0=1.0, n_perm=3.0, eta_f=1.0,
                                   eta_s=1.0, xi_fun=nothing, phi_min=0.0,
                                   rho_f_gx=0.0, rho_f_gy=0.0,
                                   gamma_src=0.0,
                                   bc=:free, wall_bc=(:same,:same,:same,:same),
                                   wall_u=(nothing,nothing,nothing,nothing),
                                   wall_un=(nothing,nothing,nothing,nothing),
                                   wall_t=(nothing,nothing,nothing,nothing),
                                   wall_tn=(nothing,nothing,nothing,nothing),
                                   deviatoric=true,
                                   pc_dirichlet_walls=Symbol[])
        -> (ux_s, uz_s, p_t, p_c, p_f, ux_f, uz_f)

Coupled 2-D three-field `(u_s, p_t, p_c)` Taylor–Hood Darcy–Stokes compaction
solver (McKenzie 1984; Dannberg & Heister 2016) on a continuous-pressure
`SemStokes` space (`ss.sp isa SemQuad`):

    -div(2 eta eps'(u_s)) + grad(p_t) = (fx, fz),
    -div(u_s) - p_c / xi(phi)         = 0,
    -div(K_D(phi) (grad(p_t - p_c) - rho_f g)) - p_c / xi(phi) = gamma_src.

Recovers standard incompressible Taylor–Hood Stokes identically (lock-free,
`p_c == 0`) wherever `phi == 0`, and reproduces the exact McKenzie (1984)
1-D compaction length `delta_c = sqrt((xi + 4/3 eta) * k0 * phi^n / eta_f)`
(for `deviatoric=true`) or `sqrt((xi + 2 eta) * k0 * phi^n / eta_f)` (for
`deviatoric=false`).
"""
function solve_semquad_two_phase_stokes(ss::SemStokes, qt::Quadtree,
                                        eta_fun::Function,
                                        fx::Function, fz::Function,
                                        phi;
                                        k0::Real=1.0, n_perm::Real=3.0,
                                        eta_f::Real=1.0, eta_s::Real=1.0,
                                        xi_fun::Union{Nothing,Function}=nothing,
                                        phi_min::Real=0.0,
                                        rho_f_gx::Union{Real,Function}=0.0,
                                        rho_f_gy::Union{Real,Function}=0.0,
                                        gamma_src::Union{Real,Function}=0.0,
                                        bc::Symbol=:free,
                                        wall_bc::NTuple{4,Symbol}=(:same,:same,:same,:same),
                                        wall_u::NTuple{4,Any}=(nothing,nothing,nothing,nothing),
                                        wall_un::NTuple{4,Any}=(nothing,nothing,nothing,nothing),
                                        wall_t::NTuple{4,Any}=(nothing,nothing,nothing,nothing),
                                        wall_tn::NTuple{4,Any}=(nothing,nothing,nothing,nothing),
                                        deviatoric::Bool=true,
                                        pc_dirichlet_walls::AbstractVector{Symbol}=Symbol[])
    ss.sp isa SemQuad ||
        throw(ArgumentError("solve_semquad_two_phase_stokes requires continuous Taylor-Hood pressure (pressure=:continuous)"))
    su = ss.su
    sp = ss.sp::SemQuad
    Nu = su.N
    Np = sp.N
    k0f = Float64(k0); npf = Float64(n_perm)
    eff = Float64(eta_f); esf = Float64(eta_s); pmf = Float64(phi_min)
    (isfinite(k0f) && k0f >= 0.0) || throw(ArgumentError("k0 must be finite and >= 0"))
    (isfinite(npf) && npf >= 1.0) || throw(ArgumentError("n_perm must be finite and >= 1"))
    (isfinite(eff) && eff > 0.0) || throw(ArgumentError("eta_f must be finite and > 0"))
    (isfinite(esf) && esf > 0.0) || throw(ArgumentError("eta_s must be finite and > 0"))
    (isfinite(pmf) && pmf >= 0.0) || throw(ArgumentError("phi_min must be finite and >= 0"))

    z2 = (x, y) -> 0.0
    sys = solve_semquad_stokes_var(ss, qt, eta_fun, fx, fz, z2, z2;
                                   bc=bc, wall_bc=wall_bc, wall_u=wall_u,
                                   wall_un=wall_un, wall_t=wall_t, wall_tn=wall_tn,
                                   deviatoric=deviatoric, linear=:direct,
                                   assemble_only=true)
    A_D, M_xi, rhs_D, active = _assemble_darcy_compaction_ops(
        sp, qt, phi;
        k0=k0f, n_perm=npf, eta_f=eff, eta_s=esf, xi_fun=xi_fun, phi_min=pmf,
        rho_f_gx=rho_f_gx, rho_f_gy=rho_f_gy, gamma_src=gamma_src,
        p_t_vec=nothing)

    Cu = sys.Cu; Cp = sys.Cp
    nf = size(Cu, 2); nfp = size(Cp, 2)
    Kred = sys.Kred; Bt = sys.Bt; Bs = sys.Bs

    if !any(active)
        # Lock-free exact phi == 0 reduction to standard incompressible Stokes
        S = [Kred Bt; Bs spzeros(Float64, nfp, nfp)]
        dmax = maximum(abs, diag(Kred)) + 1.0
        rhs_s = vcat(sys.fr, sys.gr)
        sol = try
            lu(S) \ rhs_s
        catch err
            err isa SingularException || rethrow()
            lu(S + (1.0e-12 * dmax) * I) \ rhs_s
        end
        ufull = sys.u0 + Cu * sol[1:nf]
        if sys.gauge === :rotation
            _semquad_project_rotation!(ufull, su.geom, su)
        end
        p_t = sys.p0 + Cp * sol[(nf + 1):(nf + nfp)]
        p_c = zeros(Float64, Np)
        ux_s = ufull[1:Nu]; uz_s = ufull[(Nu + 1):(2 * Nu)]
        return (ux_s=ux_s, uz_s=uz_s, p_t=p_t, p_c=p_c, p_f=copy(p_t),
                ux_f=copy(ux_s), uz_f=copy(uz_s))
    end

    # Compaction pressure constraints: hanging nodes + pin non-slave inactive
    # (phi == 0) DOFs and any optional Dirichlet walls (no artificial constant-mode pin).
    cons_p = semquad_constraints(sp, qt)
    fixed_pc = Dict{Int,Float64}()
    for i in 1:Np
        (!active[i] && !haskey(cons_p, i)) && (fixed_pc[i] = 0.0)
    end
    if !isempty(pc_dirichlet_walls)
        for w in pc_dirichlet_walls
            for gid in _tp_wall_dofs(sp, w)
                fixed_pc[gid] = 0.0
            end
        end
    end
    pc0, Cpc, _ = _affine_constraint(Np, cons_p, fixed_pc)
    nfpc = size(Cpc, 2)

    # 3x3 Dannberg & Heister (2016) coupled block matrix in (uhat, pthat, pchat):
    #   [ Kred       Bt          0               ] [ uhat  ]   [ fr                         ]
    #   [ Bs         0          -Cp' * M_xi * Cpc] [ pthat ] = [ gr                         ]
    #   [ 0     -Cpc'*A_D*Cp  Cpc'*(A_D+M_xi)*Cpc] [ pchat ]   [ Cpc'*(rhs_D + A_D * p0)    ]
    Z_uc = spzeros(Float64, nf, nfpc)
    Z_pp = spzeros(Float64, nfp, nfp)
    Z_cu = spzeros(Float64, nfpc, nf)
    M_23 = -SparseMatrixCSC{Float64,Int}(sparse(Cp' * M_xi * Cpc))
    A_32 = -SparseMatrixCSC{Float64,Int}(sparse(Cpc' * A_D * Cp))
    A_33 = SparseMatrixCSC{Float64,Int}(sparse(Cpc' * (A_D + M_xi) * Cpc))
    rhs3 = Cpc' * (rhs_D + A_D * sys.p0 - (A_D + M_xi) * pc0)

    M3 = [Kred Bt   Z_uc;
          Bs   Z_pp M_23;
          Z_cu A_32 A_33]
    b3 = vcat(sys.fr, sys.gr, rhs3)
    dmax = maximum(abs, diag(Kred)) + 1.0
    sol3 = try
        lu(M3) \ b3
    catch err
        err isa SingularException || rethrow()
        lu(M3 + (1.0e-12 * dmax) * I) \ b3
    end
    uhat = sol3[1:nf]
    pthat = sol3[(nf + 1):(nf + nfp)]
    pchat = sol3[(nf + nfp + 1):(nf + nfp + nfpc)]

    ufull = sys.u0 + Cu * uhat
    if sys.gauge === :rotation
        _semquad_project_rotation!(ufull, su.geom, su)
    end
    p_t = sys.p0 + Cp * pthat
    p_c = pc0 + Cpc * pchat
    p_f = p_t .- p_c
    ux_s = ufull[1:Nu]
    uz_s = ufull[(Nu + 1):(2 * Nu)]
    ux_f, uz_f = _project_darcy_fluid_velocity(
        su, sp, ux_s, uz_s, p_f, phi;
        k0=k0f, n_perm=npf, eta_f=eff,
        rho_f_gx=rho_f_gx, rho_f_gy=rho_f_gy)
    return (ux_s=ux_s, uz_s=uz_s, p_t=p_t, p_c=p_c, p_f=p_f,
            ux_f=ux_f, uz_f=uz_f)
end
