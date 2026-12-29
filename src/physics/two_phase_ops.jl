# Stage W5.1b / V3-B: Two-phase Darcy-Stokes compaction flow (McKenzie 1984;
# Dannberg & Heister 2016, GJI 207:1343-1366).
#
# Symmetric (u_s, p_f, p_c) formulation (Dannberg & Heister 2016 §3.1-3.2,
# algebraically equivalent to the (u_s, p_t, p_c) split with p_t = p_f + p_c):
#
#   Total pressure:      p_t = p_f + p_c,     p_c = -xi(phi) * div(u_s)
#   Solid momentum:     -div(2 eta eps'(u_s)) + grad(p_f) + grad(p_c) = f_u
#   Fluid+solid mass:   -div(rho_bar u_s) - div(rho_bar K_D (grad(p_f) - rho_f g)) = rho_bar S_gamma
#   Compaction balance: -div(rho_bar u_s) - (rho_bar / xi(phi)) p_c = 0
#
#   Permeability mobility:   K_D(phi) = k0 * phi^n_perm / eta_f
#   Segregation velocity:    u_f - u_s = -(k0 * phi^(n_perm - 1) / eta_f) * (grad(p_f) - rho_f * g)
#
# Key invariants:
#   1. V3-BUG-008: analytic cancellation of `phi` in `k_phi / phi = k0 * phi^(n_perm - 1)`
#      prevents `0/0 = NaN` as `phi -> 0` for `n_perm >= 1`.
#   2. Lock-free `phi -> 0` limit: when `phi == 0` on all quadrature points
#      touching a compaction DOF, `p_c` is pinned to `0`, and `(u_s, p_f)`
#      reduces identically to standard incompressible Stokes (`p_t = p_f`).
#   3. Zero derivatives of `p_c` enable locally conservative discontinuous
#      `SemDGP` compaction pressure `P_{-(p-1)}` alongside continuous `Q_{p-1}`
#      fluid pressure `p_f`, permeable melt-extraction `pf_dirichlet_walls` on
#      closed solid domains, and symmetric matrix-free GMG + 2x2 Schur FGMRES.
#   4. Exact 1-D McKenzie (1984) compaction length `delta_c = sqrt((xi + 4/3 eta) * K_D)`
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

# Build an ALA reference-density closure `(x, y) -> rho_bar(h) * rho_mult(x, y)`
# when `mass_rho !== nothing && mass_form === :anelastic`; returns `nothing`
# under Boussinesq or TALA (`mass_form === :boussinesq`) for bitwise identity.
function _tp_ala_rho_fun(g::AbstractGeometry,
                         mass_rho::Union{Nothing,Function},
                         mass_form::Symbol,
                         mass_rho_mult::Union{Nothing,Function})
    (mass_rho === nothing || mass_form !== :anelastic) && return nothing
    is_box = g isa CartesianBox
    return (x::Float64, y::Float64) -> begin
        h = is_box ? y : height(g, x, y)
        r = Float64(mass_rho(h))
        mass_rho_mult === nothing ? r : r * Float64(mass_rho_mult(x, y))
    end
end

# Assemble scalar Darcy stiffness `A_D = int [rho_bar] K_D grad(psi_a).grad(psi_b) dV`,
# inverse-compaction mass `M_xi = int [rho_bar] (1/xi) psi_a psi_b dV`, and optional
# fluid-buoyancy + melting-volume RHS on a conforming continuous space `sp`.
function _assemble_darcy_compaction_ops(sp::SemQuad, qt::Quadtree,
                                        phi_src;
                                        k0::Float64, n_perm::Float64,
                                        eta_f::Float64, eta_s::Float64,
                                        xi_fun::Union{Nothing,Function},
                                        phi_min::Float64,
                                        rho_f_gx, rho_f_gy,
                                        gamma_src,
                                        p_t_vec::Union{Nothing,Vector{Float64}}=nothing,
                                        phi_space::Union{Nothing,SemQuad}=nothing,
                                        rho_fun::Union{Nothing,Function}=nothing)
    g = sp.geom
    is_box = g isa CartesianBox
    p = sp.p
    n = p + 1
    nv = n * n
    phi_is_vec = phi_src isa AbstractVector{<:Real}
    use_phi_su = phi_is_vec && phi_space !== nothing && phi_space !== sp
    Np = sp.N
    if use_phi_su
        ps_u = phi_space::SemQuad
        length(phi_src) == ps_u.N ||
            throw(ArgumentError("phi vector length ($(length(phi_src))) != phi_space N ($(ps_u.N))"))
        pu = ps_u.p
        nu_loc = pu + 1
        nvu = nu_loc * nu_loc
        use_p_basis = (p < pu)
        fd = make_fedata(pu, p)
        phi_1d = use_p_basis ? fd.phi_p : fd.phi_v
        dphi_1d = use_p_basis ? fd.dphi_p : fd.dphi_v
    else
        ps_u = nothing
        nu_loc = 0
        nvu = 0
        use_p_basis = (p < 2)
        fd = use_p_basis ? make_fedata(2, p) : make_fedata(p, p)
        phi_1d = use_p_basis ? fd.phi_p : fd.phi_v
        dphi_1d = use_p_basis ? fd.dphi_p : fd.dphi_v
        phi_is_vec && length(phi_src) != Np &&
            throw(ArgumentError("phi vector length ($(length(phi_src))) != space N ($Np)"))
    end
    p_t_vec !== nothing && length(p_t_vec) != Np &&
        throw(ArgumentError("p_t vector length ($(length(p_t_vec))) != space N ($Np)"))

    IA = Int[]; JA = Int[]; VA = Float64[]
    IM = Int[]; JM = Int[]; VM = Float64[]
    rhs = zeros(Float64, Np)
    active = falses(Np)
    psi = zeros(Float64, nv)
    psi_u = use_phi_su ? zeros(Float64, nvu) : Float64[]
    gx = zeros(Float64, nv)
    gz = zeros(Float64, nv)
    Ae = zeros(Float64, nv, nv)
    Me = zeros(Float64, nv, nv)
    re = zeros(Float64, nv)

    for lf in sp.leaves
        ids = sp.elem[lf]
        uids_phi = use_phi_su ? (ps_u::SemQuad).elem[lf] : ids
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
            phiq = if use_phi_su
                @inbounds for j in 1:nu_loc, i in 1:nu_loc
                    psi_u[(j - 1) * nu_loc + i] = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                end
                max(_tp_eval_nodal(ps_u::SemQuad, phi_src, uids_phi, psi_u, nvu), 0.0)
            elseif phi_is_vec
                max(_tp_eval_nodal(sp, phi_src, ids, psi, nv), 0.0)
            else
                max(_tp_eval_scalar(phi_src, x, y), 0.0)
            end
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
            #   (A_D + M_xi) p_c = int [rho_bar] K_D (grad p_t - rho_f g) . grad w dV
            #                      - int [rho_bar] S_gamma w dV
            # Coupled RHS (when p_t_vec === nothing, with Row 3 = -A_D p_t + (A_D + M_xi) p_c):
            #   rhs = -int [rho_bar] K_D (rho_f g) . grad w dV - int [rho_bar] S_gamma w dV
            w_rho = rho_fun === nothing ? w : w * Float64(rho_fun(x, y))
            qx_f = KD * (dpt_x - fgx)
            qy_f = KD * (dpt_y - fgy)
            @inbounds for k in 1:nv
                re[k] += (qx_f * gx[k] + qy_f * gz[k] - sg * psi[k]) * w_rho
            end
            if KD > 0.0 || ixi > 0.0
                wKD = w_rho * KD
                wixi = w_rho * ixi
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
                                       rho_f_gx, rho_f_gy,
                                       qt::Union{Nothing,Quadtree}=nothing)
    g = su.geom
    is_box = g isa CartesianBox
    use_consistent = g isa AxisymmetricShell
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
    IM = Int[]; JM = Int[]; VM = Float64[]
    if use_consistent
        nnz_est = length(su.leaves) * nv * nv
        sizehint!(IM, nnz_est); sizehint!(JM, nnz_est); sizehint!(VM, nnz_est)
    end
    Mloc = use_consistent ? Matrix{Float64}(undef, nv, nv) : Matrix{Float64}(undef, 0, 0)

    for lf in su.leaves
        uids = su.elem[lf]
        pids = sp.elem[lf]
        use_consistent && fill!(Mloc, 0.0)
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
                if use_consistent
                    for l in 1:nv
                        Mloc[k, l] += wk * phi_u[l]
                    end
                end
            end
        end
        if use_consistent
            @inbounds for l in 1:nv
                gl = uids[l]
                for k in 1:nv
                    push!(IM, uids[k]); push!(JM, gl); push!(VM, Mloc[k, l])
                end
            end
        end
    end
    ux_f = copy(ux_s)
    uz_f = copy(uz_s)
    if use_consistent
        # Consistent L^2 projection via strictly SPD sparse mass matrix avoids
        # negative polar row-sum lumped weights on AxisymmetricShell at p=3,4
        # (and eliminates O(1) polar lumped error at p=2).
        M = sparse(IM, JM, VM, Nu, Nu)
        if qt !== nothing
            cons = semquad_constraints(su, qt)
            _, Cfree, _ = _affine_constraint(Nu, cons, Dict{Int,Float64}())
            Mr = Cfree' * M * Cfree
            F = cholesky(Symmetric(Mr))
            ux_f .+= Cfree * (F \ (Cfree' * num_x))
            uz_f .+= Cfree * (F \ (Cfree' * num_z))
        else
            F = cholesky(Symmetric(M))
            ux_f .+= F \ num_x
            uz_f .+= F \ num_z
        end
    else
        @inbounds for i in 1:Nu
            if den[i] > 0.0
                ux_f[i] += num_x[i] / den[i]
                uz_f[i] += num_z[i] / den[i]
            end
        end
        if qt !== nothing
            cons = semquad_constraints(su, qt)
            for (slave, (ms, ws)) in cons
                sx = 0.0; sz = 0.0
                @inbounds for j in eachindex(ms)
                    sx += ws[j] * ux_f[ms[j]]
                    sz += ws[j] * uz_f[ms[j]]
                end
                ux_f[slave] = sx
                uz_f[slave] = sz
            end
        end
    end
    return ux_f, uz_f
end

function _tp_canonical_side(g::AbstractGeometry, wall::Symbol;
                            param_name::AbstractString="pc_dirichlet_walls")::Symbol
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
        throw(ArgumentError("unknown boundary wall :$wall in $param_name"))
    end
    b_idx = side === :xminus ? 1 : (side === :xplus ? 2 : (side === :yminus ? 3 : 4))
    lb = boundaries(g)[b_idx]
    lb.kind === :wall || throw(ArgumentError(
        "$param_name: boundary :$wall (logical :$side) is a :$(lb.kind) boundary " *
        "($(lb.tag)) on $(geometry_name(g)), not a physical wall"))
    return side
end

function _tp_check_wall_lists(g::AbstractGeometry,
                              pc_walls::AbstractVector{Symbol},
                              pf_walls::AbstractVector{Symbol};
                              caller::AbstractString="two_phase")
    pc_sides = Symbol[_tp_canonical_side(g, w; param_name="pc_dirichlet_walls") for w in pc_walls]
    pf_sides = Symbol[_tp_canonical_side(g, w; param_name="pf_dirichlet_walls") for w in pf_walls]
    if !isempty(pc_sides) && !isempty(pf_sides)
        ov = intersect(pc_sides, pf_sides)
        isempty(ov) || throw(ArgumentError(
            "$caller: pc_dirichlet_walls and pf_dirichlet_walls cannot overlap on the " *
            "same physical wall (canonical sides: $ov)."))
    end
    return pc_sides, pf_sides
end

function _tp_wall_dofs(sp::SemQuad, wall::Symbol;
                       param_name::AbstractString="pc_dirichlet_walls")
    side = _tp_canonical_side(sp.geom, wall; param_name=param_name)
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

# Block-diagonal inverse-compaction mass matrix `M_xi[a, b] = int [rho_bar] (1/xi) psi_a psi_b dV`
# on a discontinuous pressure space `SemDGP` (`P_{-(p-1)}`, Stage V3-B).
function _assemble_darcy_compaction_dgp_mass(sp_c::SemDGP, qt::Quadtree,
                                             phi_src;
                                             eta_s::Float64,
                                             xi_fun::Union{Nothing,Function},
                                             phi_min::Float64,
                                             phi_space::Union{Nothing,SemQuad}=nothing,
                                             rho_fun::Union{Nothing,Function}=nothing)
    g = sp_c.geom
    is_box = g isa CartesianBox
    q = sp_c.p
    nloc = sp_c.nloc
    phi_is_vec = phi_src isa AbstractVector{<:Real}
    use_phi_su = phi_is_vec && phi_space !== nothing
    if use_phi_su
        ps_u = phi_space::SemQuad
        length(phi_src) == ps_u.N ||
            throw(ArgumentError("phi vector length ($(length(phi_src))) != phi_space N ($(ps_u.N))"))
        pu = ps_u.p
        nu_loc = pu + 1
        nvu = nu_loc * nu_loc
        fd = make_fedata(pu, max(q, 1))
    else
        ps_u = nothing
        nu_loc = 0
        nvu = 0
        fd = make_fedata(max(q + 1, 2), max(q, 1))
    end
    IM = Int[]; JM = Int[]; VM = Float64[]
    active = falses(sp_c.N)
    vals = Vector{Float64}(undef, nloc)
    psi_u = use_phi_su ? Vector{Float64}(undef, nvu) : Float64[]
    Me = Matrix{Float64}(undef, nloc, nloc)

    @inbounds for (li, lf) in enumerate(sp_c.leaves)
        fill!(Me, 0.0)
        if is_box
            hx = leaf_hx(sp_c, lf[1]); hy = leaf_hy(sp_c, lf[1])
            x0 = lf[2] * hx; y0 = lf[3] * hy
            lm = nothing
        else
            hx = 0.0; hy = 0.0; x0 = 0.0; y0 = 0.0
            lm = leaf_metric(g, sp_c, lf, fd)
        end
        xc, yc = sp_c.centers[li]
        sx, sy = sp_c.scales[li]
        inv_sx = 1.0 / sx; inv_sy = 1.0 / sy
        uids_phi = use_phi_su ? (ps_u::SemQuad).elem[lf] : Int[]
        leaf_active = false
        for qy in 1:fd.nq, qx in 1:fd.nq
            if is_box
                x = x0 + 0.5 * (fd.gl_x[qx] + 1.0) * hx
                y = y0 + 0.5 * (fd.gl_x[qy] + 1.0) * hy
                w = 0.25 * hx * hy * fd.gl_w[qx] * fd.gl_w[qy]
            else
                x, y = quad_point(lm, sp_c, lf, fd, qx, qy)
                w = quad_measure(lm, fd, qx, qy)
            end
            phiq = if use_phi_su
                for j in 1:nu_loc, i in 1:nu_loc
                    psi_u[(j - 1) * nu_loc + i] = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                end
                max(_tp_eval_nodal(ps_u::SemQuad, phi_src, uids_phi, psi_u, nvu), 0.0)
            elseif phi_is_vec
                length(phi_src) == sp_c.N ||
                    throw(ArgumentError("phi vector length ($(length(phi_src))) != sp_c.N ($(sp_c.N))"))
                max(_dgp_eval_leaf(sp_c, phi_src, li, x, y, vals), 0.0)
            else
                max(_tp_eval_scalar(phi_src, x, y), 0.0)
            end
            ixi = _tp_inv_xi(phiq, eta_s, xi_fun, x, y, phi_min)
            ixi > 0.0 || continue
            leaf_active = true
            w_rho = rho_fun === nothing ? w : w * Float64(rho_fun(x, y))
            wixi = w_rho * ixi
            _dgp_basis!(vals, q, (x - xc) * inv_sx, (y - yc) * inv_sy)
            for b in 1:nloc
                wb = wixi * vals[b]
                for a in 1:nloc
                    Me[a, b] += wb * vals[a]
                end
            end
        end
        if leaf_active
            base = (li - 1) * nloc
            for m in 1:nloc
                active[base + m] = true
            end
            for b in 1:nloc, a in 1:nloc
                vm = Me[a, b]
                vm != 0.0 && (push!(IM, base + a); push!(JM, base + b); push!(VM, vm))
            end
        end
    end
    return sparse(IM, JM, VM, sp_c.N, sp_c.N), active
end

# Mixed cross-mass matrix `M_fc[i_f, j_c] = int weight(x, y) psi_{f,i} psi_{c,j} dV`
# between continuous `sp_f::SemQuad` (`Q_{p-1}`) and discontinuous `sp_c::SemDGP` (`P_{-(p-1)}`).
function _assemble_tp_cross_mass(sp_f::SemQuad, sp_c::SemDGP;
                                 weight::Union{Nothing,Function}=nothing,
                                 nq::Int=0)
    g = sp_f.geom
    is_box = g isa CartesianBox
    qf = sp_f.p
    nf_loc = (qf + 1) * (qf + 1)
    qc = sp_c.p
    nloc = sp_c.nloc
    nq_eff = nq > 0 ? nq : max(qf + 2, qc + 2, 3)
    fd = make_fedata(max(qf + 1, 2), max(qf, 1); nq=nq_eff)
    use_p_basis = (qf < max(qf + 1, 2))
    phi_f1d = use_p_basis ? fd.phi_p : fd.phi_v
    n1 = qf + 1
    nl = length(sp_c.leaves)
    I = Vector{Int}(undef, nl * nf_loc * nloc)
    J = Vector{Int}(undef, nl * nf_loc * nloc)
    V = Vector{Float64}(undef, nl * nf_loc * nloc)
    psi_f = Vector{Float64}(undef, nf_loc)
    vals_c = Vector{Float64}(undef, nloc)
    Mloc = Matrix{Float64}(undef, nf_loc, nloc)
    ptr = 0
    @inbounds for li in 1:nl
        lf = sp_c.leaves[li]
        fids = sp_f.elem[lf]
        xc, yc = sp_c.centers[li]
        sx, sy = sp_c.scales[li]
        inv_sx = 1.0 / sx; inv_sy = 1.0 / sy
        fill!(Mloc, 0.0)
        if is_box
            hx = leaf_hx(sp_f, lf[1]); hy = leaf_hy(sp_f, lf[1])
            x0 = lf[2] * hx; y0 = lf[3] * hy
            lm = nothing
        else
            hx = 0.0; hy = 0.0; x0 = 0.0; y0 = 0.0
            lm = leaf_metric(g, sp_f, lf, fd)
        end
        for qy in 1:fd.nq, qx in 1:fd.nq
            if is_box
                x = x0 + 0.5 * (fd.gl_x[qx] + 1.0) * hx
                y = y0 + 0.5 * (fd.gl_x[qy] + 1.0) * hy
                w = 0.25 * hx * hy * fd.gl_w[qx] * fd.gl_w[qy]
            else
                x, y = quad_point(lm, sp_f, lf, fd, qx, qy)
                w = quad_measure(lm, fd, qx, qy)
            end
            weight === nothing || (w *= Float64(weight(x, y)))
            for j in 1:n1, i in 1:n1
                psi_f[(j - 1) * n1 + i] = phi_f1d[i, qx] * phi_f1d[j, qy]
            end
            _dgp_basis!(vals_c, qc, (x - xc) * inv_sx, (y - yc) * inv_sy)
            for b in 1:nloc
                wb = w * vals_c[b]
                for a in 1:nf_loc
                    Mloc[a, b] += wb * psi_f[a]
                end
            end
        end
        base = (li - 1) * nloc
        for b in 1:nloc, a in 1:nf_loc
            ptr += 1
            I[ptr] = fids[a]
            J[ptr] = base + b
            V[ptr] = Mloc[a, b]
        end
    end
    return sparse(I, J, V, sp_f.N, sp_c.N)
end

# Exact leaf-local L^2 projection of a continuous `sp_f::SemQuad` vector onto
# discontinuous `sp_c::SemDGP` (`M_c^{-1} M_fc' v_f`).
function _project_semquad_to_semdgp(sp_f::SemQuad, sp_c::SemDGP,
                                    v_f::Vector{Float64})::Vector{Float64}
    M_c = assemble_semquad_pressure_mass(sp_c)
    M_fc = _assemble_tp_cross_mass(sp_f, sp_c)
    rhs = M_fc' * v_f
    nloc = sp_c.nloc
    out = Vector{Float64}(undef, sp_c.N)
    Ml = Matrix{Float64}(undef, nloc, nloc)
    bl = Vector{Float64}(undef, nloc)
    @inbounds for li in 1:length(sp_c.leaves)
        base = (li - 1) * nloc
        for b in 1:nloc
            bl[b] = rhs[base + b]
            for a in 1:nloc
                Ml[a, b] = M_c[base + a, base + b]
            end
        end
        xl = cholesky(Symmetric(Ml)) \ bl
        for a in 1:nloc
            out[base + a] = xl[a]
        end
    end
    return out
end

# Sparse L^2 projection matrix `P_dgp = M_c^{-1} M_fc'` (`sp_c.N x sp_f.N`).
function _semdgp_proj_matrix(sp_f::SemQuad, sp_c::SemDGP)::SparseMatrixCSC{Float64,Int}
    M_c = assemble_semquad_pressure_mass(sp_c)
    M_fc = _assemble_tp_cross_mass(sp_f, sp_c)
    M_cf = SparseMatrixCSC{Float64,Int}(sparse(transpose(M_fc)))
    nloc = sp_c.nloc
    qf = sp_f.p
    nf_loc = (qf + 1) * (qf + 1)
    nl = length(sp_c.leaves)
    I = Vector{Int}(undef, nl * nloc * nf_loc)
    J = Vector{Int}(undef, nl * nloc * nf_loc)
    V = Vector{Float64}(undef, nl * nloc * nf_loc)
    Ml = Matrix{Float64}(undef, nloc, nloc)
    Bl = Matrix{Float64}(undef, nloc, nf_loc)
    ptr = 0
    @inbounds for li in 1:nl
        lf = sp_c.leaves[li]
        fids = sp_f.elem[lf]
        base = (li - 1) * nloc
        for b in 1:nloc, a in 1:nloc
            Ml[a, b] = M_c[base + a, base + b]
        end
        for j in 1:nf_loc
            fj = fids[j]
            for a in 1:nloc
                Bl[a, j] = M_cf[base + a, fj]
            end
        end
        Pl = cholesky(Symmetric(Ml)) \ Bl
        for j in 1:nf_loc
            fj = fids[j]
            for a in 1:nloc
                ptr += 1
                I[ptr] = base + a
                J[ptr] = fj
                V[ptr] = Pl[a, j]
            end
        end
    end
    return sparse(I, J, V, sp_c.N, sp_f.N)
end
