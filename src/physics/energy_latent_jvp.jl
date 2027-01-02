# Energy assembly: latent-heat directional derivative (Newton JVP) for the
# box and mapped paths.  Kept separate from the value assembly because it is
# the tangent of a different operator.

"""
    assemble_semquad_energy_latent_jvp(sq, qt, pr, phases, dtheta, theta, ux, uz;
                                       advection=:galerkin, rho_ref=nothing,
                                       rho_heating=false, rho_cp=false)

Directional derivative of the **latent-heat** part of
[`assemble_semquad_energy`](@ref) in the temperature direction `dtheta`, at the
temperature `theta` (the apparent heat capacity is
`1 + sum_i latent_i * Gamma_T,i` and the source is
`-sum_i latent_i * Gamma_z,i u_z`; `latent_i` is `pr.latent_L` in `:global`
mode or `PhaseTransition.latent` in `:per_phase` mode):

    Md_ij = int  L_i Gamma_TT,i(y,T) dtheta phi_i phi_j
    Cd_ij = int  L_i Gamma_TT,i(y,T) dtheta phi_i (u.grad phi_j)
    Fd_i  = int -L_i Gamma_zT,i(y,T) dtheta u_z phi_i

so the per-step Newton's energy tangent is
`Cfree' (A_E dtheta + ca*Md*theta - cb*Md*theta_n + cc*Md*theta_prev + Cd*theta - Fd)`
(the `ca/cb/cc` are the BDF2 coefficients of `solve_semquad_energy`).  The phase
derivatives are the shared `phase_d2gamma_dT2` / `phase_d2gamma_dzdT`; an empty
`phases` list or all-zero coefficients returns zero operators.  `Cd` is
transformed by the same `advection` rule as the assembled `C`
(`:skew` / `:conservative`).

As in the rest of the per-step Newton, the temperature derivative of the
`rho_heating`/`rho_cp` density factor is not differentiated (it is a separate,
pre-existing approximation).
"""
function assemble_semquad_energy_latent_jvp(sq::SemQuad, qt::Quadtree,
                                            pr::Params,
                                            phases::Vector{PhaseTransition},
                                            dtheta::Vector{Float64},
                                            theta::Vector{Float64},
                                            ux::Vector{Float64},
                                            uz::Vector{Float64};
                                            advection::Symbol=:galerkin,
                                            rho_ref::Union{Nothing,Function}=nothing,
                                            rho_heating::Bool=false,
                                            rho_cp::Bool=false,
                                            theta_n::Union{Nothing,Vector{Float64}}=nothing,
                                            rho_cp_fun::Union{Nothing,Function}=nothing,
                                            ux_mesh::Union{Nothing,Vector{Float64}}=nothing,
                                            uz_mesh::Union{Nothing,Vector{Float64}}=nothing,
                                            mass_form::Symbol=:anelastic)
    N = sq.N
    n = sq.p + 1
    nv = n * n
    if !semquad_latent_active(pr, phases)
        return (spzeros(Float64, N, N), spzeros(Float64, N, N),
                zeros(Float64, N))
    end
    # Cut 3: the box body below is the historical arithmetic; a mapped geometry
    # evaluates the phase coefficients at the physical height and the advective
    # latent source with `u . grad h` (its own method below).
    sq.geom isa CartesianBox ||
        return assemble_semquad_energy_latent_jvp(sq.geom, sq, qt, pr, phases,
                                                  dtheta, theta, ux, uz;
                                                  advection=advection,
                                                  rho_ref=rho_ref,
                                                  rho_heating=rho_heating,
                                                  rho_cp=rho_cp,
                                                  theta_n=theta_n,
                                                  rho_cp_fun=rho_cp_fun,
                                                  ux_mesh=ux_mesh,
                                                  uz_mesh=uz_mesh,
                                                  mass_form=mass_form)
    th_rho = theta_n === nothing ? theta : theta_n
    has_rcp_fun = rho_cp_fun !== nothing
    has_ale_x = ux_mesh !== nothing
    has_ale_z = uz_mesh !== nothing
    has_ale = has_ale_x || has_ale_z
    adv_div_w = has_ale ? (advection === :skew ? 0.5 :
                           (advection === :conservative ? 1.0 : 0.0)) : 0.0
    ale_div_u = has_ale && adv_div_w != 0.0
    lcoef = semquad_latent_coefficients(pr, phases)
    per_phase = pr.latent_mode === :per_phase
    fd = make_fedata(sq.p, sq.p - 1)
    IM = Int[]; JM = Int[]; VM = Float64[]
    sizehint!(IM, nv * nv * length(sq.leaves))
    sizehint!(JM, nv * nv * length(sq.leaves))
    sizehint!(VM, nv * nv * length(sq.leaves))
    IC = Int[]; JC = Int[]; VC = Float64[]
    sizehint!(IC, nv * nv * length(sq.leaves))
    sizehint!(JC, nv * nv * length(sq.leaves))
    sizehint!(VC, nv * nv * length(sq.leaves))
    F = zeros(Float64, N)
    phi = zeros(Float64, nv)
    gx = zeros(Float64, nv)
    gz = zeros(Float64, nv)
    Me = zeros(Float64, nv, nv)
    Ce = zeros(Float64, nv, nv)
    for lf in sq.leaves
        hx = leaf_hx(sq, lf[1]); hy = leaf_hy(sq, lf[1])
        x0 = lf[2] * hx; y0 = lf[3] * hy
        ids = sq.elem[lf]
        for qy in 1:fd.nq, qx in 1:fd.nq
            x = x0 + 0.5 * (fd.gl_x[qx] + 1.0) * hx
            y = y0 + 0.5 * (fd.gl_x[qy] + 1.0) * hy
            w = 0.25 * hx * hy * fd.gl_w[qx] * fd.gl_w[qy]
            uxq = 0.0; uzq = 0.0; uxmq = 0.0; uzmq = 0.0
            Tq = 0.0; Trq = 0.0; dthq = 0.0
            for j in 1:n, i in 1:n
                k = (j - 1) * n + i
                phi[k] = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                gx[k] = fd.dphi_v[i, qx] * fd.phi_v[j, qy] * (2.0 / hx)
                gz[k] = fd.phi_v[i, qx] * fd.dphi_v[j, qy] * (2.0 / hy)
                gid = ids[k]
                uxq += ux[gid] * phi[k]
                uzq += uz[gid] * phi[k]
                has_ale_x && (uxmq += (ux_mesh::Vector{Float64})[gid] * phi[k])
                has_ale_z && (uzmq += (uz_mesh::Vector{Float64})[gid] * phi[k])
                Tq += theta[gid] * phi[k]
                Trq += th_rho[gid] * phi[k]
                dthq += dtheta[gid] * phi[k]
            end
            ux_adv = has_ale_x ? (uxq - uxmq) : uxq
            uz_adv = has_ale_z ? (uzq - uzmq) : uzq
            div_eff = 0.0
            if ale_div_u
                duxdx_a = 0.0; duzdz_a = 0.0
                for k in 1:nv
                    gid = ids[k]
                    duxdx_a += ux[gid] * gx[k]
                    duzdz_a += uz[gid] * gz[k]
                end
                div_eff = duxdx_a + duzdz_a
                if pr.refstate !== nothing && mass_form === :anelastic
                    rs_a = pr.refstate::SemRefState
                    div_eff += uzq * (semquad_drho_dz(rs_a, y) / semquad_rho(rs_a, y))
                end
                if pr.rho_multiplier !== nothing && mass_form === :anelastic
                    rm_f = pr.rho_multiplier::Function
                    rmv = Float64(rm_f(x, y))
                    if rmv > 0.0
                        drx_m, dry_m = _rho_grad_at(rm_f, sq.geom, x, y)
                        div_eff += (uxq * drx_m + uzq * dry_m) / rmv
                    end
                end
            end
            Tb = semquad_base_T(pr, y)
            Tq += Tb
            Trq += Tb
            rho = if has_rcp_fun
                (rho_cp_fun::Function)(x, y, Trq)::Float64
            elseif rho_heating || rho_cp
                max(1.0 - Trq, 1.0e-6)
            else
                (rho_ref === nothing ? 1.0 : rho_ref(y))::Float64
            end
            gTT = 0.0; gzT = 0.0
            # `:global` keeps the historical arithmetic exactly (one `latent_L`
            # applied *after* the sum of the second derivatives); `:per_phase`
            # weights each transition inside the sum, which is a different
            # rounding even when the coefficients happen to be equal.
            if per_phase
                for i in eachindex(phases)
                    Li = lcoef[i]
                    gTT += Li * phase_d2gamma_dT2(phases[i], y, Tq)
                    gzT += Li * phase_d2gamma_dzdT(phases[i], y, Tq)
                end
                cdir = dthq
            else
                for pt in phases
                    gTT += phase_d2gamma_dT2(pt, y, Tq)
                    gzT += phase_d2gamma_dzdT(pt, y, Tq)
                end
                cdir = pr.latent_L * dthq
            end
            ws = w * (cdir * gTT)
            cM = ws * rho
            dTb_dz = semquad_base_gradient(pr, y)
            base_term = uz_adv * dTb_dz + (ale_div_u ? adv_div_w * div_eff * Tb : 0.0)
            for k in 1:nv
                F[ids[k]] += (-(cdir * gzT) * rho * uzq - (cdir * gTT) * rho * base_term) * w * phi[k]
            end
            for l in 1:nv
                pl = phi[l]
                cx = ux_adv * gx[l] + uz_adv * gz[l]
                ale_div_u && (cx += adv_div_w * div_eff * pl)
                @simd for k in 1:nv
                    pk = phi[k]
                    ck = cM * pk
                    Me[k, l] += ck * pl
                    Ce[k, l] += ck * cx
                end
            end
        end
        for l in 1:nv, k in 1:nv
            vm = Me[k, l]
            vm != 0.0 && (push!(IM, ids[k]); push!(JM, ids[l]); push!(VM, vm))
            vc = Ce[k, l]
            vc != 0.0 && (push!(IC, ids[k]); push!(JC, ids[l]); push!(VC, vc))
        end
        fill!(Me, 0.0)
        fill!(Ce, 0.0)
    end
    Md = sparse(IM, JM, VM, N, N)
    Cd = sparse(IC, JC, VC, N, N)
    if !has_ale && (advection === :skew || advection === :conservative)
        bdy_w = advection === :conservative ? 1.0 : 0.5
        Cd = advection === :conservative ?
             SparseMatrixCSC{Float64,Int}(-Cd') :
             SparseMatrixCSC{Float64,Int}(0.5 * (Cd - Cd'))
        cap_fn_dj = (li, lf, edge_ids, q, s_i, xf, yf, phi_1d) -> begin
            thq = 0.0; thrq = 0.0; dthq_b = 0.0
            @inbounds for k in eachindex(edge_ids)
                gid = edge_ids[k]; pk = phi_1d[k]
                thq += theta[gid] * pk
                thrq += th_rho[gid] * pk
                dthq_b += dtheta[gid] * pk
            end
            Tb = semquad_base_T(pr, yf)
            Tq_b = Tb + thq; Trq_b = Tb + thrq
            rho_b = if has_rcp_fun
                (rho_cp_fun::Function)(xf, yf, Trq_b)::Float64
            elseif rho_heating || rho_cp
                max(1.0 - Trq_b, 1.0e-6)
            else
                (rho_ref === nothing ? 1.0 : rho_ref(yf))::Float64
            end
            gTT_b = 0.0
            if per_phase
                @inbounds for i in eachindex(phases)
                    gTT_b += lcoef[i] * phase_d2gamma_dT2(phases[i], yf, Tq_b)
                end
                cdir_b = dthq_b
            else
                @inbounds for pt in phases
                    gTT_b += phase_d2gamma_dT2(pt, yf, Tq_b)
                end
                cdir_b = pr.latent_L * dthq_b
            end
            return (cdir_b * gTT_b) * rho_b
        end
        dB_bdy = _assemble_cg_advection_boundary_flux(
            sq, qt, ux, uz, fd, bdy_w; cap_fn=cap_fn_dj)
        dB_bdy === nothing || (Cd = Cd + dB_bdy)
    end
    return (Md, Cd, F)
end

"""
    assemble_semquad_energy_latent_jvp(g, sq, qt, pr, phases, dtheta, theta,
                                       ux, uz; ...)

Mapped method of [`assemble_semquad_energy_latent_jvp`](@ref) (cut 3): the same
directional derivative with the phase coefficients evaluated at the physical
height `h = height(g,x,y)`, the mapped quadrature/basis gradients, and the
source `-sum_i latent_i Gamma_zT,i u . grad h` (the mapped generalisation of
`u_z`, GEOM_DESIGN §6.4).  `Md`/`Cd` are assembled with the mapped measure; the
box body above is unchanged.
"""
function assemble_semquad_energy_latent_jvp(g::AbstractGeometry, sq::SemQuad,
                                            qt::Quadtree, pr::Params,
                                            phases::Vector{PhaseTransition},
                                            dtheta::Vector{Float64},
                                            theta::Vector{Float64},
                                            ux::Vector{Float64},
                                            uz::Vector{Float64};
                                            advection::Symbol=:galerkin,
                                            rho_ref::Union{Nothing,Function}=nothing,
                                            rho_heating::Bool=false,
                                            rho_cp::Bool=false,
                                            theta_n::Union{Nothing,Vector{Float64}}=nothing,
                                            rho_cp_fun::Union{Nothing,Function}=nothing,
                                            ux_mesh::Union{Nothing,Vector{Float64}}=nothing,
                                            uz_mesh::Union{Nothing,Vector{Float64}}=nothing,
                                            mass_form::Symbol=:anelastic)
    N = sq.N
    n = sq.p + 1
    nv = n * n
    lcoef = semquad_latent_coefficients(pr, phases)
    per_phase = pr.latent_mode === :per_phase
    th_rho = theta_n === nothing ? theta : theta_n
    has_rcp_fun = rho_cp_fun !== nothing
    has_ale_x = ux_mesh !== nothing
    has_ale_z = uz_mesh !== nothing
    has_ale = has_ale_x || has_ale_z
    adv_div_w = advection === :skew ? 0.5 : (advection === :conservative ? 1.0 : 0.0)
    ale_div_u = has_ale && adv_div_w != 0.0
    weak_base = (pr.k_fun !== nothing) || _geom_weak_base(g)
    nodal_weak_base = weak_base && (g isa FreeSurfaceAnnulus ||
                                    (g isa FreeSurfaceBox && g.harmonic !== nothing))
    fd = make_fedata(sq.p, sq.p - 1)
    IM = Int[]; JM = Int[]; VM = Float64[]
    sizehint!(IM, nv * nv * length(sq.leaves))
    sizehint!(JM, nv * nv * length(sq.leaves))
    sizehint!(VM, nv * nv * length(sq.leaves))
    IC = Int[]; JC = Int[]; VC = Float64[]
    sizehint!(IC, nv * nv * length(sq.leaves))
    sizehint!(JC, nv * nv * length(sq.leaves))
    sizehint!(VC, nv * nv * length(sq.leaves))
    F = zeros(Float64, N)
    phi = zeros(Float64, nv)
    gx = zeros(Float64, nv)
    gz = zeros(Float64, nv)
    tb_loc = nodal_weak_base ? Vector{Float64}(undef, nv) : Float64[]
    Me = zeros(Float64, nv, nv)
    Ce = zeros(Float64, nv, nv)
    for lf in sq.leaves
        ids = sq.elem[lf]
        lm = leaf_metric(g, sq, lf, fd)
        if nodal_weak_base
            @inbounds for k in 1:nv
                xn, yn = sq.coords[ids[k]]
                tb_loc[k] = semquad_base_T(pr, g, xn, yn)
            end
        end
        for qy in 1:fd.nq, qx in 1:fd.nq
            x, y = quad_point(lm, sq, lf, fd, qx, qy)
            w = quad_measure(lm, fd, qx, qy)
            h = height(g, x, y)
            uxq = 0.0; uzq = 0.0; uxmq = 0.0; uzmq = 0.0
            Tq = 0.0; Trq = 0.0; dthq = 0.0
            for j in 1:n, i in 1:n
                k = (j - 1) * n + i
                phi[k] = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                gx[k], gz[k] = basis_grad(lm, fd, qx, qy, i, j)
                gid = ids[k]
                uxq += ux[gid] * phi[k]
                uzq += uz[gid] * phi[k]
                has_ale_x && (uxmq += (ux_mesh::Vector{Float64})[gid] * phi[k])
                has_ale_z && (uzmq += (uz_mesh::Vector{Float64})[gid] * phi[k])
                Tq += theta[gid] * phi[k]
                Trq += th_rho[gid] * phi[k]
                dthq += dtheta[gid] * phi[k]
            end
            ux_adv = has_ale_x ? (uxq - uxmq) : uxq
            uz_adv = has_ale_z ? (uzq - uzmq) : uzq
            ugh = upward_velocity(g, x, y, uxq, uzq)
            Tb = semquad_base_T(pr, g, x, y)
            Tq += Tb
            Trq += Tb
            rho = if has_rcp_fun
                (rho_cp_fun::Function)(x, y, Trq)::Float64
            elseif rho_heating || rho_cp
                max(1.0 - Trq, 1.0e-6)
            else
                (rho_ref === nothing ? 1.0 : rho_ref(h))::Float64
            end
            div_eff = 0.0
            if ale_div_u
                duxdx_a = 0.0; duzdz_a = 0.0
                for k in 1:nv
                    duxdx_a += ux[ids[k]] * gx[k]
                    duzdz_a += uz[ids[k]] * gz[k]
                end
                div_eff = duxdx_a + duzdz_a + (g isa AxisymmetricShell ? (uxq / x) : 0.0)
                if pr.refstate !== nothing && mass_form === :anelastic
                    rs_a = pr.refstate
                    div_eff += ugh * (semquad_drho_dz(rs_a, h) / semquad_rho(rs_a, h))
                end
                if pr.rho_multiplier !== nothing && mass_form === :anelastic
                    rmf = pr.rho_multiplier::Function
                    rmv = Float64(rmf(x, y))
                    if rmv > 0.0
                        drx_m, dry_m = _rho_grad_at(rmf, g, x, y)
                        div_eff += (uxq * drx_m + uzq * dry_m) / rmv
                    end
                end
            end
            gTT = 0.0; gzT = 0.0
            if per_phase
                for i in eachindex(phases)
                    Li = lcoef[i]
                    gTT += Li * phase_d2gamma_dT2(phases[i], h, Tq)
                    gzT += Li * phase_d2gamma_dzdT(phases[i], h, Tq)
                end
                cdir = dthq
            else
                for pt in phases
                    gTT += phase_d2gamma_dT2(pt, h, Tq)
                    gzT += phase_d2gamma_dzdT(pt, h, Tq)
                end
                cdir = pr.latent_L * dthq
            end
            ws = w * (cdir * gTT)
            cM = ws * rho
            base_adv_q = if nodal_weak_base
                dTbx = 0.0; dTby = 0.0; Tb_q = 0.0
                @inbounds for k in 1:nv
                    tbk = tb_loc[k]
                    dTbx += tbk * gx[k]
                    dTby += tbk * gz[k]
                    ale_div_u && (Tb_q += tbk * phi[k])
                end
                ux_adv * dTbx + uz_adv * dTby + (ale_div_u ? adv_div_w * div_eff * Tb_q : 0.0)
            else
                ugh_adv = upward_velocity(g, x, y, ux_adv, uz_adv)
                ugh_adv * Float64(semquad_base_gradient(pr, g, x, y)) +
                (ale_div_u ? adv_div_w * div_eff * Tb : 0.0)
            end
            for k in 1:nv
                F[ids[k]] += (-(cdir * gzT) * rho * ugh - (cdir * gTT) * rho * base_adv_q) * w * phi[k]
            end
            for l in 1:nv
                pl = phi[l]
                cx = ux_adv * gx[l] + uz_adv * gz[l]
                ale_div_u && (cx += adv_div_w * div_eff * pl)
                @simd for k in 1:nv
                    pk = phi[k]
                    ck = cM * pk
                    Me[k, l] += ck * pl
                    Ce[k, l] += ck * cx
                end
            end
        end
        for l in 1:nv, k in 1:nv
            vm = Me[k, l]
            vm != 0.0 && (push!(IM, ids[k]); push!(JM, ids[l]); push!(VM, vm))
            vc = Ce[k, l]
            vc != 0.0 && (push!(IC, ids[k]); push!(JC, ids[l]); push!(VC, vc))
        end
        fill!(Me, 0.0)
        fill!(Ce, 0.0)
    end
    Md = sparse(IM, JM, VM, N, N)
    Cd = sparse(IC, JC, VC, N, N)
    if !has_ale && (advection === :skew || advection === :conservative)
        bdy_w = advection === :conservative ? 1.0 : 0.5
        Cd = advection === :conservative ?
             SparseMatrixCSC{Float64,Int}(-Cd') :
             SparseMatrixCSC{Float64,Int}(0.5 * (Cd - Cd'))
        cap_fn_djm = (li, lf, edge_ids, q, s_i, xf, yf, phi_1d) -> begin
            h_b = height(g, xf, yf)
            thq = 0.0; thrq = 0.0; dthq_b = 0.0
            @inbounds for k in eachindex(edge_ids)
                gid = edge_ids[k]; pk = phi_1d[k]
                thq += theta[gid] * pk
                thrq += th_rho[gid] * pk
                dthq_b += dtheta[gid] * pk
            end
            Tb_b = semquad_base_T(pr, g, xf, yf)
            Tq_b = Tb_b + thq; Trq_b = Tb_b + thrq
            rho_b = if has_rcp_fun
                (rho_cp_fun::Function)(xf, yf, Trq_b)::Float64
            elseif rho_heating || rho_cp
                max(1.0 - Trq_b, 1.0e-6)
            else
                (rho_ref === nothing ? 1.0 : rho_ref(h_b))::Float64
            end
            gTT_b = 0.0
            if per_phase
                @inbounds for i in eachindex(phases)
                    gTT_b += lcoef[i] * phase_d2gamma_dT2(phases[i], h_b, Tq_b)
                end
                cdir_b = dthq_b
            else
                @inbounds for pt in phases
                    gTT_b += phase_d2gamma_dT2(pt, h_b, Tq_b)
                end
                cdir_b = pr.latent_L * dthq_b
            end
            return (cdir_b * gTT_b) * rho_b
        end
        dB_bdy = _assemble_cg_advection_boundary_flux(
            sq, qt, ux, uz, fd, bdy_w; cap_fn=cap_fn_djm)
        dB_bdy === nothing || (Cd = Cd + dB_bdy)
    end
    return (Md, Cd, F)
end
