# Eulerian CG-SEM advection of the deviatoric Maxwell stress tensor
# `(txx, tyy, txy)` with shared scalar entropy viscosity (Stage X1.3).
#
# Solves the three scalar advection-diffusion equations
#
#     d(tau_ab)/dt + (u - u_mesh) . grad(tau_ab) = div((kappa + nu_EV) grad(tau_ab))
#
# with natural (homogeneous Neumann) boundary conditions on walls and conforming
# periodic/hanging-node constraints (`semquad_constraints`), sharing ONE elementwise
# entropy viscosity field
#
#     nu_EV[e] = max(nu_xx[e], nu_yy[e], nu_xy[e])
#
# so that the mass, advection, and EV stiffness matrices are assembled and factored
# ONCE per step and reused across all three tensor components.

# Cylindrical deviatoric tensor-Laplacian curvature matrix on `AxisymmetricShell`:
#   (K_curv)_{kl} = int ((kappa + nu_ev) / R^2) phi_k phi_l dV  (R > pole_tol).
function _assemble_maxwell_axisym_curv(sq_m::SemQuad, nu_ev::Vector{Float64},
                                       fd::FEData; kappa::Float64=0.0)
    g = sq_m.geom::AxisymmetricShell
    N = sq_m.N
    n = sq_m.p + 1
    nv = n * n
    r_pole = _axisym_pole_tol(g)
    IKc = Int[]; JKc = Int[]; VKc = Float64[]
    phi = zeros(Float64, nv)
    Kce = zeros(Float64, nv, nv)
    for (ileaf, lf) in enumerate(sq_m.leaves)
        k_eff = kappa + nu_ev[ileaf]
        k_eff == 0.0 && continue
        ids = sq_m.elem[lf]
        lm = leaf_metric(g, sq_m, lf, fd)
        fill!(Kce, 0.0)
        for qy in 1:fd.nq, qx in 1:fd.nq
            xq, _ = quad_point(lm, sq_m, lf, fd, qx, qy)
            xq <= r_pole && continue
            w = quad_measure(lm, fd, qx, qy)
            @inbounds for j in 1:n, i in 1:n
                phi[(j - 1) * n + i] = fd.phi_v[i, qx] * fd.phi_v[j, qy]
            end
            cKc = w * k_eff / (xq * xq)
            @inbounds for l in 1:nv
                pl = phi[l]
                for k in 1:nv
                    Kce[k, l] += cKc * phi[k] * pl
                end
            end
        end
        for l in 1:nv, k in 1:nv
            vkc = Kce[k, l]
            vkc != 0.0 && (push!(IKc, ids[k]); push!(JKc, ids[l]); push!(VKc, vkc))
        end
    end
    return sparse(IKc, JKc, VKc, N, N)
end

# Polar symmetry-axis homogeneous Dirichlet pin `tau_Rz(0, z) = 0` on `AxisymmetricShell`.
function _maxwell_axisym_rz_fixed(sq_m::SemQuad)
    g = sq_m.geom
    n = sq_m.p + 1
    fixed_rz = Dict{Int,Float64}()
    for b in boundaries(g)
        b.kind === :symmetry || continue
        side = b.side
        isx_s = (side === :xminus || side === :xplus)
        for lf in sq_m.leaves
            _on_logical_wall(lf, side, sq_m) || continue
            ids_w = sq_m.elem[lf]
            if isx_s
                i_w = side === :xplus ? n : 1
                for j_w in 1:n
                    fixed_rz[ids_w[(j_w - 1) * n + i_w]] = 0.0
                end
            else
                j_w = side === :yplus ? n : 1
                for i_w in 1:n
                    fixed_rz[ids_w[(j_w - 1) * n + i_w]] = 0.0
                end
            end
        end
    end
    return fixed_rz
end

"""
    solve_semquad_maxwell_advect(sq, qt, txx_n, tyy_n, txy_n, ux, uz, dt;
                                 txx_nm1=nothing, tyy_nm1=nothing, txy_nm1=nothing,
                                 dt_prev=dt, firststep=true, scheme=:cn,
                                 ev=0.5, ev_cmax=0.052, kappa=0.0,
                                 advection=:galerkin,
                                 ux_mesh=nothing, uz_mesh=nothing)
        -> (txx_new, tyy_new, txy_new)

Advance the three nodal deviatoric Maxwell stress components `(txx, tyy, txy)`
over one Eulerian advection step of size `dt` on `CartesianBox` (bounded or
horizontally periodic) or any mapped geometry, using Crank-Nicolson (`:cn`,
default), variable-step BDF2 (`:bdf2`), or Backward Euler (`:be`) with shared
Kronbichler et al. (2012) scalar entropy viscosity `nu_EV >= 0` and optional
physical diffusivity `kappa >= 0`.

When `ux_mesh`/`uz_mesh` are supplied (moving ALE mesh), the relative advection
velocity `(u - u_mesh)` is used so uniform stress states are preserved identically.
Because all three components share one linear operator `A`, the matrix is assembled
and LU-factored only once per call.  Zero stress states return immediately without
assembly.
"""
function solve_semquad_maxwell_advect(sq::SemQuad, qt::Quadtree,
                                      txx_n::Vector{Float64},
                                      tyy_n::Vector{Float64},
                                      txy_n::Vector{Float64},
                                      ux::Vector{Float64},
                                      uz::Vector{Float64},
                                      dt::Float64;
                                      txx_nm1::Union{Nothing,Vector{Float64}}=nothing,
                                      tyy_nm1::Union{Nothing,Vector{Float64}}=nothing,
                                      txy_nm1::Union{Nothing,Vector{Float64}}=nothing,
                                      dt_prev::Float64=dt,
                                      firststep::Bool=true,
                                      scheme::Symbol=:cn,
                                      ev::Float64=0.5,
                                      ev_cmax::Float64=0.052,
                                      kappa::Float64=0.0,
                                      advection::Symbol=:galerkin,
                                      ux_mesh::Union{Nothing,Vector{Float64}}=nothing,
                                      uz_mesh::Union{Nothing,Vector{Float64}}=nothing,
                                      rho_fun::Union{Nothing,Function}=nothing,
                                      sq_next::Union{Nothing,SemQuad}=nothing,
                                      sq_prev::Union{Nothing,SemQuad}=nothing,
                                      ux_prev::Union{Nothing,Vector{Float64}}=nothing,
                                      uz_prev::Union{Nothing,Vector{Float64}}=nothing)
    N = sq.N
    (length(txx_n) == N && length(tyy_n) == N && length(txy_n) == N &&
     length(ux) == N && length(uz) == N) ||
        throw(ArgumentError("solve_semquad_maxwell_advect: field lengths must match sq.N ($N)"))
    scheme in (:cn, :bdf2, :be) ||
        throw(ArgumentError("scheme must be :cn, :bdf2, or :be (got :$scheme)"))
    advection in (:galerkin, :skew, :conservative) ||
        throw(ArgumentError("advection must be :galerkin, :skew, or :conservative (got :$advection)"))
    isfinite(dt) && dt > 0.0 ||
        throw(ArgumentError("dt must be finite and > 0 (got $dt)"))
    isfinite(ev) && ev >= 0.0 ||
        throw(ArgumentError("ev must be finite and >= 0 (got $ev)"))
    isfinite(ev_cmax) && ev_cmax >= 0.0 ||
        throw(ArgumentError("ev_cmax must be finite and >= 0 (got $ev_cmax)"))
    isfinite(kappa) && kappa >= 0.0 ||
        throw(ArgumentError("kappa must be finite and >= 0 (got $kappa)"))
    has_nm1 = (txx_nm1 !== nothing && tyy_nm1 !== nothing && txy_nm1 !== nothing)
    if (txx_nm1 !== nothing || tyy_nm1 !== nothing || txy_nm1 !== nothing) && !has_nm1
        throw(ArgumentError("solve_semquad_maxwell_advect: txx_nm1, tyy_nm1, txy_nm1 must all be supplied or all nothing"))
    end
    if has_nm1
        (length(txx_nm1) == N && length(tyy_nm1) == N && length(txy_nm1) == N) ||
            throw(ArgumentError("solve_semquad_maxwell_advect: previous stress field lengths must match sq.N ($N)"))
    end
    if ux_mesh !== nothing && length(ux_mesh) != N
        throw(ArgumentError("ux_mesh length ($(length(ux_mesh))) != sq.N ($N)"))
    end
    if uz_mesh !== nothing && length(uz_mesh) != N
        throw(ArgumentError("uz_mesh length ($(length(uz_mesh))) != sq.N ($N)"))
    end

    # Fast exit when all stress components are identically zero.
    use_bdf2 = (scheme === :bdf2) && !firststep && has_nm1
    if use_bdf2 && !(isfinite(dt_prev) && dt_prev > 0.0)
        throw(ArgumentError("solve_semquad_maxwell_advect: BDF2 with firststep=false requires finite dt_prev > 0 (got $dt_prev)"))
    end
    if all(iszero, txx_n) && all(iszero, tyy_n) && all(iszero, txy_n) &&
       (!use_bdf2 || (all(iszero, txx_nm1) && all(iszero, tyy_nm1) && all(iszero, txy_nm1)))
        return copy(txx_n), copy(tyy_n), copy(txy_n)
    end

    # Stage T3 (V2-P2-07): conservative two-mesh CG ALE path
    if sq_next !== nothing && !(sq.geom isa CartesianBox) && !(sq_next.geom isa CartesianBox)
        _ale_cg_check_compat(sq, sq_next, "solve_semquad_maxwell_advect: sq_next")
        use_bdf2_2m = use_bdf2 && sq_prev !== nothing
        sq_prev_use = use_bdf2_2m ? sq_prev : nothing
        sq_prev_use !== nothing &&
            _ale_cg_check_compat(sq, sq_prev_use, "solve_semquad_maxwell_advect: sq_prev")
        inv_dt = 1.0 / dt
        ux_m = ux_mesh !== nothing ? ux_mesh :
               Float64[(sq_next.coords[i][1] - sq.coords[i][1]) * inv_dt for i in 1:N]
        uz_m = uz_mesh !== nothing ? uz_mesh :
               Float64[(sq_next.coords[i][2] - sq.coords[i][2]) * inv_dt for i in 1:N]
        ux_ev = ux .- ux_m
        uz_ev = uz .- uz_m
        nl = length(sq.leaves)
        if ev > 0.0 && ev_cmax > 0.0
            ev_first = firststep || !has_nm1 || dt_prev <= 0.0
            nu_xx = _comp_ev_field(sq, txx_n, has_nm1 ? txx_nm1 : txx_n,
                                   ux_ev, uz_ev, dt_prev, ev, ev_cmax, kappa, ev_first)
            nu_yy = _comp_ev_field(sq, tyy_n, has_nm1 ? tyy_nm1 : tyy_n,
                                   ux_ev, uz_ev, dt_prev, ev, ev_cmax, kappa, ev_first)
            nu_xy = _comp_ev_field(sq, txy_n, has_nm1 ? txy_nm1 : txy_n,
                                   ux_ev, uz_ev, dt_prev, ev, ev_cmax, kappa, ev_first)
            nu_ev = Float64[max(nu_xx[li], nu_yy[li], nu_xy[li]) for li in 1:nl]
        else
            nu_ev = zeros(Float64, nl)
        end
        fd = make_fedata(sq.p, max(sq.p - 1, 1))
        M_cur = _ale_cg_mass_matrix(sq, fd; rho_fun=rho_fun)
        M_next = _ale_cg_mass_matrix(sq_next, fd; rho_fun=rho_fun)
        M_prev = sq_prev_use === nothing ? M_cur :
                 _ale_cg_mass_matrix(sq_prev_use, fd; rho_fun=rho_fun)
        K_cur = _assemble_semquad_ev_stiffness(sq, nu_ev; kappa=kappa)
        K_next = _assemble_semquad_ev_stiffness(sq_next, nu_ev; kappa=kappa)
        K_eff = scheme === :cn ? (0.5 * (K_cur + K_next)) : K_next
        if use_bdf2_2m
            w_b = dt / dt_prev
            a_bdf = (2.0 * w_b + 1.0) / (1.0 + w_b)
            b_bdf = 1.0 + w_b
            c_bdf = w_b * w_b / (1.0 + w_b)
        else
            a_bdf = 1.0; b_bdf = 1.0; c_bdf = 0.0
        end
        Cmat = _ale_cg_advection(sq, sq_next, qt, ux, uz, dt, advection,
                                 M_next, M_cur;
                                 sq_prev=sq_prev_use, M_prev=M_prev,
                                 a_bdf=a_bdf, c_bdf=c_bdf,
                                 dt_prev=dt_prev, ux_prev=ux_prev, uz_prev=uz_prev,
                                 rho_fun=rho_fun)
        cons = semquad_constraints(sq_next, qt)
        u0, Cfree, _ = _affine_constraint(N, cons, Dict{Int,Float64}())
        KC = K_eff + Cmat
        if sq_next.geom isa AxisymmetricShell
            # Cylindrical deviatoric tensor-Laplacian curvature coupling and
            # polar symmetry-axis BC `tau_Rz(0, z) = 0` on two-mesh ALE (`V5-P1-07`).
            K_curv_next = _assemble_maxwell_axisym_curv(sq_next, nu_ev, fd; kappa=kappa)
            fixed_rz = _maxwell_axisym_rz_fixed(sq_next)
            u0_rz, Cfree_rz, _ = isempty(fixed_rz) ? (u0, Cfree, nothing) :
                                 _affine_constraint(N, cons, fixed_rz)
            if scheme === :cn
                K_curv_cur = (sq.geom isa AxisymmetricShell) ?
                             _assemble_maxwell_axisym_curv(sq, nu_ev, fd; kappa=kappa) :
                             K_curv_next
                A_zz = (1.0 / dt) * M_next + 0.5 * KC
                B_zz = (1.0 / dt) * M_cur - 0.5 * KC
                r_yy = B_zz * tyy_n
                tyy_new = u0 + Cfree * (lu(Cfree' * A_zz * Cfree) \ (Cfree' * (r_yy - A_zz * u0)))

                A_rr = A_zz + 2.0 * K_curv_next
                r_xx = (B_zz - 2.0 * K_curv_cur) * txx_n -
                       K_curv_next * tyy_new - K_curv_cur * tyy_n
                txx_new = u0 + Cfree * (lu(Cfree' * A_rr * Cfree) \ (Cfree' * (r_xx - A_rr * u0)))

                A_rz = A_zz + 0.5 * K_curv_next
                r_xy = (B_zz - 0.5 * K_curv_cur) * txy_n
                txy_new = size(Cfree_rz, 2) == 0 ? copy(u0_rz) :
                          u0_rz + Cfree_rz * (lu(Cfree_rz' * A_rz * Cfree_rz) \
                                              (Cfree_rz' * (r_xy - A_rz * u0_rz)))
                return txx_new, tyy_new, txy_new
            end
            A_zz = (a_bdf / dt) * M_next + KC
            if use_bdf2_2m
                r_yy = (b_bdf / dt) * (M_cur * tyy_n) - (c_bdf / dt) * (M_prev * tyy_nm1)
                r_xx_b = (b_bdf / dt) * (M_cur * txx_n) - (c_bdf / dt) * (M_prev * txx_nm1)
                r_xy = (b_bdf / dt) * (M_cur * txy_n) - (c_bdf / dt) * (M_prev * txy_nm1)
            else
                r_yy = (1.0 / dt) * (M_cur * tyy_n)
                r_xx_b = (1.0 / dt) * (M_cur * txx_n)
                r_xy = (1.0 / dt) * (M_cur * txy_n)
            end
            tyy_new = u0 + Cfree * (lu(Cfree' * A_zz * Cfree) \ (Cfree' * (r_yy - A_zz * u0)))
            A_rr = A_zz + 4.0 * K_curv_next
            r_xx = r_xx_b - 2.0 * (K_curv_next * tyy_new)
            txx_new = u0 + Cfree * (lu(Cfree' * A_rr * Cfree) \ (Cfree' * (r_xx - A_rr * u0)))
            A_rz = A_zz + K_curv_next
            txy_new = size(Cfree_rz, 2) == 0 ? copy(u0_rz) :
                      u0_rz + Cfree_rz * (lu(Cfree_rz' * A_rz * Cfree_rz) \
                                          (Cfree_rz' * (r_xy - A_rz * u0_rz)))
            return txx_new, tyy_new, txy_new
        end
        if scheme === :cn
            A = (1.0 / dt) * M_next + 0.5 * KC
            B = (1.0 / dt) * M_cur - 0.5 * KC
            r_xx = B * txx_n; r_yy = B * tyy_n; r_xy = B * txy_n
        elseif use_bdf2_2m
            A = (a_bdf / dt) * M_next + KC
            r_xx = (b_bdf / dt) * (M_cur * txx_n) - (c_bdf / dt) * (M_prev * txx_nm1)
            r_yy = (b_bdf / dt) * (M_cur * tyy_n) - (c_bdf / dt) * (M_prev * tyy_nm1)
            r_xy = (b_bdf / dt) * (M_cur * txy_n) - (c_bdf / dt) * (M_prev * txy_nm1)
        else
            A = (1.0 / dt) * M_next + KC
            r_xx = (1.0 / dt) * (M_cur * txx_n)
            r_yy = (1.0 / dt) * (M_cur * tyy_n)
            r_xy = (1.0 / dt) * (M_cur * txy_n)
        end
        Ar = Cfree' * A * Cfree
        F = lu(Ar)
        Au0 = A * u0
        return (u0 + Cfree * (F \ (Cfree' * (r_xx - Au0))),
                u0 + Cfree * (F \ (Cfree' * (r_yy - Au0))),
                u0 + Cfree * (F \ (Cfree' * (r_xy - Au0))))
    end

    has_ale = (ux_mesh !== nothing || uz_mesh !== nothing)
    adv_div_w = (advection === :skew ? 0.5 : (advection === :conservative ? 1.0 : 0.0))
    ale_div_u = has_ale && adv_div_w != 0.0
    ux_eff = ux_mesh === nothing ? ux : (ux .- ux_mesh)
    uz_eff = uz_mesh === nothing ? uz : (uz .- uz_mesh)

    nl = length(sq.leaves)
    if ev > 0.0 && ev_cmax > 0.0
        ev_first = firststep || !has_nm1 || dt_prev <= 0.0
        nu_xx = _comp_ev_field(sq, txx_n, has_nm1 ? txx_nm1 : txx_n,
                               ux_eff, uz_eff, dt_prev, ev, ev_cmax, kappa, ev_first)
        nu_yy = _comp_ev_field(sq, tyy_n, has_nm1 ? tyy_nm1 : tyy_n,
                               ux_eff, uz_eff, dt_prev, ev, ev_cmax, kappa, ev_first)
        nu_xy = _comp_ev_field(sq, txy_n, has_nm1 ? txy_nm1 : txy_n,
                               ux_eff, uz_eff, dt_prev, ev, ev_cmax, kappa, ev_first)
        nu_ev = Vector{Float64}(undef, nl)
        @inbounds for li in 1:nl
            nu_ev[li] = max(nu_xx[li], nu_yy[li], nu_xy[li])
        end
    else
        nu_ev = zeros(Float64, nl)
    end

    g = sq.geom
    is_axisym = g isa AxisymmetricShell
    n = sq.p + 1
    nv = n * n
    fd = make_fedata(sq.p, max(sq.p - 1, 1))
    IM = Int[]; JM = Int[]; VM = Float64[]
    IK = Int[]; JK = Int[]; VK = Float64[]
    IC = Int[]; JC = Int[]; VC = Float64[]
    IKc = Int[]; JKc = Int[]; VKc = Float64[]
    phi = Vector{Float64}(undef, nv)
    gx = Vector{Float64}(undef, nv)
    gz = Vector{Float64}(undef, nv)
    Me = zeros(Float64, nv, nv)
    Ke = zeros(Float64, nv, nv)
    Ce = zeros(Float64, nv, nv)
    Kce = is_axisym ? zeros(Float64, nv, nv) : zeros(Float64, 0, 0)
    pole_tol_ax = is_axisym ? _axisym_pole_tol(g::AxisymmetricShell) : 0.0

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
            xq_ax = 0.0
            have_pt = false
            if rho_fun !== nothing
                xq_r, yq_r = quad_point(lm, sq, lf, fd, qx, qy)
                xq_ax = xq_r
                have_pt = true
                rq = Float64(rho_fun(xq_r, yq_r))
                if ale_div_u
                    if is_axisym && xq_r > pole_tol_ax
                        div_u += uxp / xq_r
                    end
                    drx, dry = _rho_grad_at(rho_fun, g, xq_r, yq_r)
                    div_u += (uxp * drx + uzp * dry) / rq
                end
            elseif is_axisym && (ale_div_u || k_eff != 0.0)
                xq_ax, _ = quad_point(lm, sq, lf, fd, qx, qy)
                have_pt = true
                if ale_div_u && xq_ax > pole_tol_ax
                    div_u += uxp / xq_ax
                end
            end
            w_m = w * rq
            cK = w * k_eff
            cKc = (is_axisym && k_eff != 0.0 && have_pt && xq_ax > pole_tol_ax) ?
                  (cK / (xq_ax * xq_ax)) : 0.0
            for l in 1:nv
                pl = phi[l]
                xl = gx[l]; zl = gz[l]
                cx = uxq * xl + uzq * zl
                ale_div_u && (cx += adv_div_w * div_u * pl)
                for k in 1:nv
                    pk = phi[k]
                    Me[k, l] += w_m * pk * pl
                    if cK != 0.0
                        Ke[k, l] += cK * (gx[k] * xl + gz[k] * zl)
                        if cKc != 0.0
                            Kce[k, l] += cKc * pk * pl
                        end
                    end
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
            if is_axisym
                vkc = Kce[k, l]
                vkc != 0.0 && (push!(IKc, ids[k]); push!(JKc, ids[l]); push!(VKc, vkc))
            end
        end
        fill!(Me, 0.0); fill!(Ke, 0.0); fill!(Ce, 0.0)
        is_axisym && fill!(Kce, 0.0)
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

    if !is_axisym
        if scheme === :cn
            KC = K + Cmat
            A = (1.0 / dt) * M + 0.5 * KC
            B = (1.0 / dt) * M - 0.5 * KC
            r_xx = B * txx_n
            r_yy = B * tyy_n
            r_xy = B * txy_n
        elseif use_bdf2
            w = dt / dt_prev
            a = (2.0 * w + 1.0) / (1.0 + w)
            b = 1.0 + w
            c = w * w / (1.0 + w)
            A = (a / dt) * M + K + Cmat
            r_xx = (b / dt) * (M * txx_n) - (c / dt) * (M * txx_nm1)
            r_yy = (b / dt) * (M * tyy_n) - (c / dt) * (M * tyy_nm1)
            r_xy = (b / dt) * (M * txy_n) - (c / dt) * (M * txy_nm1)
        else
            A = (1.0 / dt) * M + K + Cmat
            r_xx = (1.0 / dt) * (M * txx_n)
            r_yy = (1.0 / dt) * (M * tyy_n)
            r_xy = (1.0 / dt) * (M * txy_n)
        end
        Ar = Cfree' * A * Cfree
        F = lu(Ar)
        Au0 = A * u0
        txx_new = u0 + Cfree * (F \ (Cfree' * (r_xx - Au0)))
        tyy_new = u0 + Cfree * (F \ (Cfree' * (r_yy - Au0)))
        txy_new = u0 + Cfree * (F \ (Cfree' * (r_xy - Au0)))
        return txx_new, tyy_new, txy_new
    end

    # AxisymmetricShell cylindrical deviatoric tensor diffusion (`V2-P1-18`):
    # With tau_phiphi = -(tau_RR + tau_zz), the physical components of
    # div(k grad tau) are:
    #   [div(k grad tau)]_zz = Delta_s tau_zz
    #   [div(k grad tau)]_RR = Delta_s tau_RR - (2 k / R^2) (2 tau_RR + tau_zz)
    #   [div(k grad tau)]_Rz = Delta_s tau_Rz - (k / R^2) tau_Rz, tau_Rz(0,z)=0.
    # The (tau_zz, tau_RR) pair is upper-triangular: solve tau_zz first and
    # substitute directly into tau_RR's RHS (exact monolithic solution!).
    K_curv = sparse(IKc, JKc, VKc, N, N)
    fixed_rz = _maxwell_axisym_rz_fixed(sq)
    u0_rz, Cfree_rz, _ = isempty(fixed_rz) ? (u0, Cfree, nothing) :
                         _affine_constraint(N, cons, fixed_rz)

    if scheme === :cn
        KC = K + Cmat
        A_zz = (1.0 / dt) * M + 0.5 * KC
        B_zz = (1.0 / dt) * M - 0.5 * KC
        r_yy = B_zz * tyy_n
        tyy_new = u0 + Cfree * (lu(Cfree' * A_zz * Cfree) \ (Cfree' * (r_yy - A_zz * u0)))

        A_rr = A_zz + 2.0 * K_curv
        r_xx = (B_zz - 2.0 * K_curv) * txx_n - K_curv * (tyy_new .+ tyy_n)
        txx_new = u0 + Cfree * (lu(Cfree' * A_rr * Cfree) \ (Cfree' * (r_xx - A_rr * u0)))

        A_rz = A_zz + 0.5 * K_curv
        r_xy = (B_zz - 0.5 * K_curv) * txy_n
        txy_new = size(Cfree_rz, 2) == 0 ? copy(u0_rz) :
                  u0_rz + Cfree_rz * (lu(Cfree_rz' * A_rz * Cfree_rz) \
                                      (Cfree_rz' * (r_xy - A_rz * u0_rz)))
        return txx_new, tyy_new, txy_new
    elseif use_bdf2
        w = dt / dt_prev
        a = (2.0 * w + 1.0) / (1.0 + w)
        b = 1.0 + w
        c = w * w / (1.0 + w)
        A_zz = (a / dt) * M + K + Cmat
        r_yy = (b / dt) * (M * tyy_n) - (c / dt) * (M * tyy_nm1)
        tyy_new = u0 + Cfree * (lu(Cfree' * A_zz * Cfree) \ (Cfree' * (r_yy - A_zz * u0)))

        A_rr = A_zz + 4.0 * K_curv
        r_xx = (b / dt) * (M * txx_n) - (c / dt) * (M * txx_nm1) - 2.0 * (K_curv * tyy_new)
        txx_new = u0 + Cfree * (lu(Cfree' * A_rr * Cfree) \ (Cfree' * (r_xx - A_rr * u0)))

        A_rz = A_zz + K_curv
        r_xy = (b / dt) * (M * txy_n) - (c / dt) * (M * txy_nm1)
        txy_new = size(Cfree_rz, 2) == 0 ? copy(u0_rz) :
                  u0_rz + Cfree_rz * (lu(Cfree_rz' * A_rz * Cfree_rz) \
                                      (Cfree_rz' * (r_xy - A_rz * u0_rz)))
        return txx_new, tyy_new, txy_new
    else
        A_zz = (1.0 / dt) * M + K + Cmat
        r_yy = (1.0 / dt) * (M * tyy_n)
        tyy_new = u0 + Cfree * (lu(Cfree' * A_zz * Cfree) \ (Cfree' * (r_yy - A_zz * u0)))

        A_rr = A_zz + 4.0 * K_curv
        r_xx = (1.0 / dt) * (M * txx_n) - 2.0 * (K_curv * tyy_new)
        txx_new = u0 + Cfree * (lu(Cfree' * A_rr * Cfree) \ (Cfree' * (r_xx - A_rr * u0)))

        A_rz = A_zz + K_curv
        r_xy = (1.0 / dt) * (M * txy_n)
        txy_new = size(Cfree_rz, 2) == 0 ? copy(u0_rz) :
                  u0_rz + Cfree_rz * (lu(Cfree_rz' * A_rz * Cfree_rz) \
                                      (Cfree_rz' * (r_xy - A_rz * u0_rz)))
        return txx_new, tyy_new, txy_new
    end
end
