# BDF2 energy step on the quadtree SEM mesh (time-dependent AMR building block).
#
# theta is the perturbation T - Tbar; the top/bottom walls are homogeneous
# Dirichlet, the side walls are natural (insulating).  The hanging-node
# constraints and the fixed wall dofs are lifted with the same affine map used
# by the Stokes solver, so the reduced system stays symmetric.

"""
    solve_semquad_energy(sq, qt, pr, theta_n, theta_nm1, ux, uz, dt, dt_prev,
                         firststep; advection=:galerkin)

One implicit BDF2 (or backward-Euler) step of

    d(theta)/dt + u.grad(theta) = lap(theta) - u_z dTbar/dz

on the quadtree, with `M, K, C, F` from `assemble_semquad_energy`.  `Tbar` is
the steady conductive profile, so its `+H` is already absorbed and no explicit
source is added here.  Returns the full theta vector (wall values zero).

`return_parts=true` instead returns the assembled operator as a named tuple
(`M, K, C, F, A, rhs, u0, Cfree, Ar, ca, cb, cc, firststep, ev_field`), where
`A = ca*M + K + C` is the time-step operator and `rhs` its right-hand side
(`ca`/`cb`/`cc` are the BDF2 mass coefficients in units of `1/dt`); this is what
the per-step Newton (`semquad_step_newton`) uses for its residual and its
`d r_E / d theta` block.  The default path is unchanged.

`phases` switches on the latent heat of the phase transitions as an apparent
heat capacity: `M` and `C` carry the factor
`(1 + latent_L*Gamma_T)` and `F` the advective source `-latent_L*Gamma_z*u_z`.
`latent_theta` selects the temperature at which those two coefficients are
evaluated; the driver passes the current nonlinear iterate so the capacity is
implicit, while the BDF2 levels themselves stay at the start-of-step `theta_n`.
`nothing` (default) means `theta_n`, i.e. the same matrices the pre-existing
assembly-level latent code produces, and with `phases` empty nothing changes.
"""
function solve_semquad_energy(sq::SemQuad, qt::Quadtree, pr::Params,
                              theta_n::Vector{Float64}, theta_nm1::Vector{Float64},
                              ux::Vector{Float64}, uz::Vector{Float64},
                              dt::Float64, dt_prev::Float64, firststep::Bool;
                              advection::Symbol=:galerkin,
                              heating_scale::Float64=1.0,
                              ev::Float64=0.0, ev_cmax::Float64=0.052,
                              ev_alpha::Int=2, ev_timestep::Int=0,
                              ev_field::Union{Nothing,Vector{Float64}}=nothing,
                              ev_out::Union{Nothing,Vector{Float64}}=nothing,
                              eta_fun::Union{Nothing,Function}=nothing,
                              flux_top::Union{Nothing,Float64}=nothing,
                              flux_side::Union{Nothing,Float64}=nothing,
                              flux_bot::Union{Nothing,Float64}=nothing,
                              phases::Vector{PhaseTransition}=PhaseTransition[],
                              latent_theta::Union{Nothing,Vector{Float64}}=nothing,
                              k_fun::Union{Nothing,Function}=pr.k_fun,
                              H_fun::Union{Nothing,Function}=pr.H_fun,
                              ux_mesh::Union{Nothing,Vector{Float64}}=nothing,
                              uz_mesh::Union{Nothing,Vector{Float64}}=nothing,
                              rho_cp_fun::Union{Nothing,Function}=nothing,
                              alpha_rho_fun::Union{Nothing,Function}=nothing,
                              dissipation_fun::Union{Nothing,Function}=nothing,
                              mass_form::Symbol=:anelastic,
                              assemble_threads::Int=1,
                              return_parts::Bool=false,
                              sq_next::Union{Nothing,SemQuad}=nothing,
                              sq_prev::Union{Nothing,SemQuad}=nothing,
                              ux_prev::Union{Nothing,Vector{Float64}}=nothing,
                              uz_prev::Union{Nothing,Vector{Float64}}=nothing)
    rho_ref = (pr.rho_ref_weight && pr.refstate !== nothing) ?
              (y -> semquad_rho(pr.refstate, y) * semquad_cp(pr.refstate, y)) : nothing
    # Stage T3 (V2-P2-07): conservative two-mesh CG ALE path when `sq_next` is provided
    # on a moving mapped geometry (`FreeSurfaceBox` / `FreeSurfaceAnnulus`).
    if sq_next !== nothing && !(sq.geom isa CartesianBox) && !(sq_next.geom isa CartesianBox)
        return _solve_semquad_energy_ale_two_mesh(
            sq, sq_next, sq_prev, qt, pr, theta_n, theta_nm1, ux, uz,
            dt, dt_prev, firststep;
            advection=advection, heating_scale=heating_scale,
            ev=ev, ev_cmax=ev_cmax, ev_alpha=ev_alpha,
            ev_timestep=ev_timestep, ev_field=ev_field, ev_out=ev_out,
            eta_fun=eta_fun, flux_top=flux_top, flux_side=flux_side,
            flux_bot=flux_bot, phases=phases, latent_theta=latent_theta,
            k_fun=k_fun, H_fun=H_fun, ux_mesh=ux_mesh, uz_mesh=uz_mesh,
            rho_cp_fun=rho_cp_fun, alpha_rho_fun=alpha_rho_fun,
            dissipation_fun=dissipation_fun, mass_form=mass_form,
            assemble_threads=assemble_threads, return_parts=return_parts,
            rho_ref=rho_ref, ux_prev=ux_prev, uz_prev=uz_prev)
    end
    # Cut 3: the entropy-viscosity globals are evaluated on the physical
    # geometry; the box call is the historical one (static), the mapped method
    # of `semquad_ev_globals` reads the mapped coordinates/height.
    geom = sq.geom
    evg = if ev > 0.0
        ux_ev = ux_mesh === nothing ? ux : (ux .- ux_mesh)
        uz_ev = uz_mesh === nothing ? uz : (uz .- uz_mesh)
        geom isa CartesianBox ?
            semquad_ev_globals(sq, qt, pr, theta_n, theta_nm1, ux_ev, uz_ev,
                               dt / dt_prev) :
            semquad_ev_globals(geom, sq, qt, pr, theta_n, theta_nm1, ux_ev, uz_ev,
                               dt / dt_prev)
    else
        nothing
    end
    # `return_parts` hands the assembled operator back to the caller instead of
    # solving it (the per-step Newton needs `A_E`, `rhs` and the constraint map
    # for its residual and its `d r_E / d theta` block).  The EV field is
    # recomputed from `ev`/`evg` and recorded into `ev_out` (or into an internal
    # buffer when the caller does not supply one).
    ev_out_used = ev_out
    if return_parts && ev > 0.0 && ev_out_used === nothing
        ev_out_used = zeros(Float64, length(sq.leaves))
    end
    M, K, C, F = assemble_semquad_energy(sq, qt, pr, ux, uz;
                                         advection=advection,
                                         theta=theta_n,
                                         theta_lat=latent_theta,
                                         phases=phases,
                                         rho_heating=pr.rho_heating,
                                         rho_cp=pr.rho_cp,
                                         heating_adiabatic=pr.heating_adiabatic,
                                         heating_dissipation=pr.heating_dissipation,
                                         eta_fun=eta_fun, rho_ref=rho_ref,
                                         ev=ev, ev_cmax=ev_cmax,
                                         ev_alpha=ev_alpha,
                                         ev_timestep=ev_timestep,
                                         evg=evg, theta_prev=theta_nm1,
                                         dt=dt_prev, ev_field=ev_field, ev_out=ev_out_used,
                                         heating_scale=heating_scale,
                                         k_fun=k_fun, H_fun=H_fun,
                                         ux_mesh=ux_mesh, uz_mesh=uz_mesh,
                                         rho_cp_fun=rho_cp_fun,
                                         alpha_rho_fun=alpha_rho_fun,
                                         dissipation_fun=dissipation_fun,
                                         mass_form=mass_form,
                                         assemble_threads=assemble_threads)
    fixed = Dict{Int,Float64}()
    side_fixed = pr.side_thermal === :fixed
    side_fixed && flux_side !== nothing &&
        throw(ArgumentError("side_thermal=:fixed and flux_side are exclusive"))
    flux_top !== nothing && pr.top_thermal !== :fixed &&
        throw(ArgumentError("flux_top keyword cannot be combined with " *
                            "Params.top_thermal = :$(pr.top_thermal)"))
    flux_bot !== nothing && pr.bot_thermal !== :fixed &&
        throw(ArgumentError("flux_bot keyword cannot be combined with " *
                            "Params.bot_thermal = :$(pr.bot_thermal)"))
    if flux_side !== nothing
        isfinite(flux_side) ||
            throw(ArgumentError("flux_side must be finite (got $flux_side)"))
        _geom_periodic(geom) &&
            throw(ArgumentError("flux_side is not valid on periodic geometries " *
                                "(there are no side walls)"))
    end
    _semquad_energy_fixed!(fixed, sq, pr, flux_top, flux_bot, side_fixed)
    f_copied = false
    if flux_top !== nothing || flux_bot !== nothing || flux_side !== nothing
        flux_top !== nothing && flux_bot !== nothing &&
            throw(ArgumentError("at least one wall must keep a Dirichlet condition; " *
                                "two flux walls leave theta undetermined"))
        F = copy(F)
        f_copied = true
        flux_top === nothing || _add_semquad_wall_flux!(F, sq, qt, flux_top, :top)
        flux_bot === nothing || _add_semquad_wall_flux!(F, sq, qt, flux_bot, :bottom)
        flux_side === nothing || _add_semquad_wall_flux!(F, sq, qt, flux_side, :side)
    end
    if pr.top_thermal !== :fixed || pr.bot_thermal !== :fixed
        top_pinned = pr.top_thermal === :fixed ||
                     (pr.top_thermal === :robin && pr.robin_alpha_top > 0.0)
        bot_pinned = pr.bot_thermal === :fixed ||
                     (pr.bot_thermal === :robin && pr.robin_alpha_bot > 0.0)
        if !top_pinned && !bot_pinned && !side_fixed &&
           (!isfinite(dt) || dt <= 0.0 || dt >= 1.0e20)
            throw(ArgumentError("steady all-Neumann energy problem (both top_thermal " *
                                "and bot_thermal are :flux with zero Robin transfer " *
                                "and no Dirichlet walls) is singular; use a finite " *
                                "transient dt or pin at least one wall with :fixed " *
                                "or :robin (robin_alpha > 0)"))
        end
        f_copied || (F = copy(F))
        var_k = k_fun !== nothing || _geom_weak_base(sq.geom)
        if pr.top_thermal !== :fixed
            K, F = _add_semquad_thermal_bc!(K, F, sq, qt, pr, :top; var_k=var_k)
        end
        if pr.bot_thermal !== :fixed
            K, F = _add_semquad_thermal_bc!(K, F, sq, qt, pr, :bottom; var_k=var_k)
        end
    end
    cons = semquad_constraints(sq, qt)
    u0, Cfree, free = _affine_constraint(sq.N, cons, fixed)

    if firststep
        A = (1.0 / dt) * M + K + C
        rhs = (1.0 / dt) * (M * theta_n) + F
        ca = 1.0 / dt
        cb = 1.0 / dt
        cc = 0.0
    else
        (isfinite(dt_prev) && dt_prev > 0.0) ||
            throw(ArgumentError("solve_semquad_energy: BDF2 with firststep=false requires finite dt_prev > 0 (got $dt_prev)"))
        w = dt / dt_prev
        a = (2.0 * w + 1.0) / (1.0 + w)
        b = 1.0 + w
        c = w * w / (1.0 + w)
        A = (a / dt) * M + K + C
        rhs = (b / dt) * (M * theta_n) - (c / dt) * (M * theta_nm1) + F
        ca = a / dt
        cb = b / dt
        cc = c / dt
    end
    Ar = Cfree' * A * Cfree
    if return_parts
        # `ca`/`cb`/`cc` are the mass coefficients of `A` and of `rhs` in units
        # of 1/dt: A = ca*M + K + C and rhs carries cb*M*theta (+ -cc*M*theta_prev).
        return (M=M, K=K, C=C, F=F, A=A, rhs=rhs, u0=u0, Cfree=Cfree, free=free,
                Ar=Ar, ca=ca, cb=cb, cc=cc, firststep=firststep,
                ev_field=ev_out_used)
    end
    br = Cfree' * (rhs - A * u0)
    ur = Ar \ br
    return u0 + Cfree * ur
end

# Conservative two-mesh CG ALE energy step (Donea et al. 2004; Formaggia & Nobile 2004;
# `V2-P2-07`): solves
#   (a M(t^{n+1}) T^{n+1} - b M(t^n) T^n + c M(t^{n-1}) T^{n-1}) / dt
#       + (K(t^{n+1}) + C_ale) T^{n+1} = F_phys
# in perturbation coordinates `theta = T - Tbar`, preserving BOTH exact discrete
# GCL (`T == const` to < 1e-13) and exact global enthalpy conservation under
# `advection = :conservative` on kinematic moving boundaries.
# Concrete-typed helpers for parallel EV precomputation and base-T evaluation
# in two-mesh CG ALE energy solves (avoids abstract-geometry boxing).
function _ale_energy_ev_precompute(g0::G0, sq::SemQuad, qt::Quadtree, pr::Params,
                                   theta_n::Vector{Float64}, theta_nm1::Vector{Float64},
                                   ux_ev::Vector{Float64}, uz_ev::Vector{Float64},
                                   dt::Float64, dt_prev::Float64,
                                   ev::Float64, ev_cmax::Float64,
                                   ev_alpha::Int, ev_timestep::Int,
                                   nthreads::Int) where {G0<:AbstractGeometry}
    evg = semquad_ev_globals(g0, sq, qt, pr, theta_n, theta_nm1, ux_ev, uz_ev, dt / dt_prev)
    fd_ev = make_fedata(sq.p, sq.p)
    d2tab = [lagrange_d2(gll_rule_cached(sq.p), fd_ev.gl_x[k])[3] for k in 1:fd_ev.nq]
    nl = length(sq.leaves)
    nt = _par_thread_count(nthreads, nl)
    if nl > 0
        tab_ev = _geom_cache(g0, sq, fd_ev)
        _ensure_leaf_metrics!(tab_ev; nthreads=nt)
        _ensure_map_curvatures!(tab_ev; nthreads=nt)
    end
    ev_field_pre = Vector{Float64}(undef, nl)
    _par_for_chunks!(nl, nt) do _, rng
        @inbounds for li in rng
            ev_field_pre[li] = semquad_ev_nu(
                g0, sq, pr, theta_n, theta_nm1, ux_ev, uz_ev, dt_prev,
                sq.leaves[li], evg;
                ev=ev, ev_cmax=ev_cmax, ev_alpha=ev_alpha,
                ev_timestep=ev_timestep, fd=fd_ev, d2tab=d2tab)
        end
    end
    return ev_field_pre
end

function _ale_eval_base_T(g::G, pr::Params, sq::SemQuad) where {G<:AbstractGeometry}
    N = sq.N
    out = Vector{Float64}(undef, N)
    @inbounds for i in 1:N
        x, y = sq.coords[i]
        out[i] = semquad_base_T(pr, g, x, y)
    end
    return out
end

function _solve_semquad_energy_ale_two_mesh(
        sq::SemQuad, sq_next::SemQuad, sq_prev::Union{Nothing,SemQuad},
        qt::Quadtree, pr::Params,
        theta_n::Vector{Float64}, theta_nm1::Vector{Float64},
        ux::Vector{Float64}, uz::Vector{Float64},
        dt::Float64, dt_prev::Float64, firststep::Bool;
        advection::Symbol, heating_scale::Float64,
        ev::Float64, ev_cmax::Float64, ev_alpha::Int, ev_timestep::Int,
        ev_field::Union{Nothing,Vector{Float64}}=nothing,
        ev_out::Union{Nothing,Vector{Float64}}=nothing,
        eta_fun::Union{Nothing,Function},
        flux_top::Union{Nothing,Float64},
        flux_side::Union{Nothing,Float64},
        flux_bot::Union{Nothing,Float64},
        phases::Vector{PhaseTransition},
        latent_theta::Union{Nothing,Vector{Float64}},
        k_fun::Union{Nothing,Function},
        H_fun::Union{Nothing,Function},
        ux_mesh::Union{Nothing,Vector{Float64}},
        uz_mesh::Union{Nothing,Vector{Float64}},
        rho_cp_fun::Union{Nothing,Function},
        alpha_rho_fun::Union{Nothing,Function},
        dissipation_fun::Union{Nothing,Function},
        mass_form::Symbol,
        assemble_threads::Int,
        return_parts::Bool,
        rho_ref::Union{Nothing,Function},
        ux_prev::Union{Nothing,Vector{Float64}}=nothing,
        uz_prev::Union{Nothing,Vector{Float64}}=nothing)
    _ale_cg_check_compat(sq, sq_next, "solve_semquad_energy: sq_next")
    # 3-mesh BDF2 requires `sq_prev !== nothing`; otherwise fall back cleanly to
    # 1-step Backward Euler so post-AMR / cold-restart steps stay strictly conservative (`V3-P1-04`).
    use_be = firststep || sq_prev === nothing
    sq_prev_use = use_be ? nothing : sq_prev
    sq_prev_use !== nothing &&
        _ale_cg_check_compat(sq, sq_prev_use, "solve_semquad_energy: sq_prev")
    N = sq.N
    g0 = sq.geom
    g1 = sq_next.geom
    fd = make_fedata(sq.p, max(sq.p - 1, 1))

    if use_be
        a_bdf = 1.0; b_bdf = 1.0; c_bdf = 0.0
    else
        (isfinite(dt_prev) && dt_prev > 0.0) ||
            throw(ArgumentError("solve_semquad_energy: BDF2 with firststep=false requires finite dt_prev > 0 (got $dt_prev)"))
        w = dt / dt_prev
        a_bdf = (2.0 * w + 1.0) / (1.0 + w)
        b_bdf = 1.0 + w
        c_bdf = w * w / (1.0 + w)
    end
    ca = a_bdf / dt; cb = b_bdf / dt; cc = c_bdf / dt

    # Compute ALE-relative EV on `sq` using true `(u - w)` before assembling on `sq_next`.
    ev_out_used = ev_out
    if return_parts && ev > 0.0 && ev_out_used === nothing
        ev_out_used = zeros(Float64, length(sq.leaves))
    end
    ev_field_pre = ev_field
    if ev_field_pre === nothing && ev > 0.0
        inv_dt = 1.0 / dt
        ux_m = ux_mesh !== nothing ? ux_mesh :
               Float64[(sq_next.coords[i][1] - sq.coords[i][1]) * inv_dt for i in 1:N]
        uz_m = uz_mesh !== nothing ? uz_mesh :
               Float64[(sq_next.coords[i][2] - sq.coords[i][2]) * inv_dt for i in 1:N]
        ux_ev = ux .- ux_m
        uz_ev = uz .- uz_m
        ev_field_pre = _ale_energy_ev_precompute(
            g0, sq, qt, pr, theta_n, theta_nm1, ux_ev, uz_ev,
            dt, dt_prev, ev, ev_cmax, ev_alpha, ev_timestep, assemble_threads)
        ev_out_used !== nothing && copyto!(ev_out_used, ev_field_pre)
    end

    # Assemble `M_next`, `K_next`, and `F_zero_adv = F_phys - K_next * Tbar_next`
    # on `sq_next` by passing `ux_mesh = ux, uz_mesh = uz` (zeroing base-state
    # advection while keeping true physical velocity `u` in adiabatic, viscous
    # dissipation, and latent-source terms!).
    M_next, K_next, _, F_zero_adv = assemble_semquad_energy(
        sq_next, qt, pr, ux, uz;
        advection=:galerkin,
        theta=theta_n,
        theta_lat=latent_theta,
        phases=phases,
        rho_heating=pr.rho_heating,
        rho_cp=pr.rho_cp,
        heating_adiabatic=pr.heating_adiabatic,
        heating_dissipation=pr.heating_dissipation,
        eta_fun=eta_fun, rho_ref=rho_ref,
        ev=ev, ev_cmax=ev_cmax, ev_alpha=ev_alpha, ev_timestep=ev_timestep,
        ev_field=ev_field_pre, ev_out=ev_out_used,
        heating_scale=heating_scale,
        k_fun=k_fun, H_fun=H_fun,
        ux_mesh=ux, uz_mesh=uz,
        rho_cp_fun=rho_cp_fun,
        alpha_rho_fun=alpha_rho_fun,
        dissipation_fun=dissipation_fun,
        mass_form=mass_form,
        assemble_threads=assemble_threads,
        skip_C=true)

    # Matching capacity weight `(1 + lat_cp) * rho` for `M_cur`, `M_prev`, and `C_ale`
    lat_active = semquad_latent_active(pr, phases)
    lcoef = lat_active ? semquad_latent_coefficients(pr, phases) : Float64[]
    th_lat_use = latent_theta === nothing ? theta_n : latent_theta
    has_cap = (rho_ref !== nothing || pr.rho_cp || pr.rho_heating ||
               rho_cp_fun !== nothing || lat_active)
    make_cap_fn = (g_cap::AbstractGeometry) -> begin
        !has_cap && return nothing
        return (li, lf, ids, qx, qy, xq, yq, phi_b) -> begin
            h = height(g_cap, xq, yq)
            rho_v = rho_ref === nothing ? 1.0 : Float64(rho_ref(h))
            if pr.rho_cp || pr.rho_heating || rho_cp_fun !== nothing || lat_active
                thq = 0.0
                @inbounds for k in eachindex(ids)
                    thq += theta_n[ids[k]] * phi_b[k]
                end
                Tq = semquad_base_T(pr, g_cap, xq, yq) + thq
                if rho_cp_fun !== nothing
                    rho_v = Float64(rho_cp_fun(xq, yq, Tq))
                elseif pr.rho_cp || pr.rho_heating
                    rho_v = max(1.0 - Tq, 1.0e-6)
                end
                if lat_active
                    thl = th_lat_use === theta_n ? thq : begin
                        s = 0.0
                        @inbounds for k in eachindex(ids)
                            s += th_lat_use[ids[k]] * phi_b[k]
                        end
                        s
                    end
                    Tl = semquad_base_T(pr, g_cap, xq, yq) + thl
                    lcp = 0.0
                    @inbounds for i in eachindex(phases)
                        lcp += lcoef[i] * phase_dgamma_dT(phases[i], h, Tl)
                    end
                    rho_v *= (1.0 + lcp)
                end
            end
            return rho_v
        end
    end
    cap_cur = make_cap_fn(g0)
    cap_prev = sq_prev_use === nothing ? cap_cur : make_cap_fn(sq_prev_use.geom)
    use_mf_mass = (advection === :conservative)
    if use_mf_mass
        dummy_M = spzeros(Float64, N, N)
        M_cur = dummy_M
        M_prev = dummy_M
        C_ale = _ale_cg_advection(sq, sq_next, qt, ux, uz, dt, :conservative,
                                  M_next, dummy_M;
                                  sq_prev=sq_prev_use, M_prev=nothing,
                                  a_bdf=a_bdf, c_bdf=c_bdf,
                                  dt_prev=dt_prev, ux_prev=ux_prev, uz_prev=uz_prev,
                                  cap_fn=cap_cur, nthreads=assemble_threads)
    else
        M_cur = _ale_cg_mass_matrix(sq, fd; cap_fn=cap_cur, nthreads=assemble_threads)
        M_prev = sq_prev_use === nothing ? M_cur :
                 _ale_cg_mass_matrix(sq_prev_use, fd; cap_fn=cap_prev, nthreads=assemble_threads)
        C_ale = _ale_cg_advection(sq, sq_next, qt, ux, uz, dt, advection,
                                  M_next, M_cur;
                                  sq_prev=sq_prev_use, M_prev=M_prev,
                                  a_bdf=a_bdf, c_bdf=c_bdf,
                                  dt_prev=dt_prev, ux_prev=ux_prev, uz_prev=uz_prev,
                                  cap_fn=cap_cur, nthreads=assemble_threads)
    end

    # Boundary conditions on the t^{n+1} geometry (`sq_next`)
    fixed = Dict{Int,Float64}()
    side_fixed = pr.side_thermal === :fixed
    side_fixed && flux_side !== nothing &&
        throw(ArgumentError("side_thermal=:fixed and flux_side are exclusive"))
    flux_top !== nothing && pr.top_thermal !== :fixed &&
        throw(ArgumentError("flux_top keyword cannot be combined with " *
                            "Params.top_thermal = :$(pr.top_thermal)"))
    flux_bot !== nothing && pr.bot_thermal !== :fixed &&
        throw(ArgumentError("flux_bot keyword cannot be combined with " *
                            "Params.bot_thermal = :$(pr.bot_thermal)"))
    if flux_side !== nothing
        isfinite(flux_side) ||
            throw(ArgumentError("flux_side must be finite (got $flux_side)"))
        _geom_periodic(sq_next.geom) &&
            throw(ArgumentError("flux_side is not valid on periodic geometries " *
                                "(there are no side walls)"))
    end
    _semquad_energy_fixed!(fixed, sq_next, pr, flux_top, flux_bot, side_fixed)
    F = copy(F_zero_adv)
    if flux_top !== nothing || flux_bot !== nothing || flux_side !== nothing
        flux_top !== nothing && flux_bot !== nothing &&
            throw(ArgumentError("at least one wall must keep a Dirichlet condition; " *
                                "two flux walls leave theta undetermined"))
        flux_top === nothing || _add_semquad_wall_flux!(F, sq_next, qt, flux_top, :top)
        flux_bot === nothing || _add_semquad_wall_flux!(F, sq_next, qt, flux_bot, :bottom)
        flux_side === nothing || _add_semquad_wall_flux!(F, sq_next, qt, flux_side, :side)
    end
    if pr.top_thermal !== :fixed || pr.bot_thermal !== :fixed
        top_pinned = pr.top_thermal === :fixed ||
                     (pr.top_thermal === :robin && pr.robin_alpha_top > 0.0)
        bot_pinned = pr.bot_thermal === :fixed ||
                     (pr.bot_thermal === :robin && pr.robin_alpha_bot > 0.0)
        if !top_pinned && !bot_pinned && !side_fixed &&
           (!isfinite(dt) || dt <= 0.0 || dt >= 1.0e20)
            throw(ArgumentError("steady all-Neumann energy problem (both top_thermal " *
                                "and bot_thermal are :flux with zero Robin transfer " *
                                "and no Dirichlet walls) is singular; use a finite " *
                                "transient dt or pin at least one wall with :fixed " *
                                "or :robin (robin_alpha > 0)"))
        end
        var_k = k_fun !== nothing || _geom_weak_base(g1)
        if pr.top_thermal !== :fixed
            K_next, F = _add_semquad_thermal_bc!(K_next, F, sq_next, qt, pr, :top; var_k=var_k)
        end
        if pr.bot_thermal !== :fixed
            K_next, F = _add_semquad_thermal_bc!(K_next, F, sq_next, qt, pr, :bottom; var_k=var_k)
        end
    end

    # Shift total-temperature conservation into perturbation coordinates `theta = T - Tbar`
    Tbar_next = _ale_eval_base_T(g1, pr, sq_next)
    Tbar_cur  = _ale_eval_base_T(g0, pr, sq)
    Tbar_prev = sq_prev_use === nothing ? Tbar_cur :
                _ale_eval_base_T(sq_prev_use.geom, pr, sq_prev_use)
    T_n = theta_n .+ Tbar_cur
    T_nm1 = theta_nm1 .+ Tbar_prev

    A = ca * M_next + K_next + C_ale
    m_cur_Tn = use_mf_mass ?
        _ale_cg_mass_apply(sq, fd, T_n; cap_fn=cap_cur, nthreads=assemble_threads) :
        (M_cur * T_n)
    rhs = cb * m_cur_Tn + F - ca * (M_next * Tbar_next) - (C_ale * Tbar_next)
    if cc != 0.0
        m_prev_Tnm1 = use_mf_mass ?
            _ale_cg_mass_apply(sq_prev_use === nothing ? sq : sq_prev_use,
                               fd, T_nm1; cap_fn=cap_prev, nthreads=assemble_threads) :
            (M_prev * T_nm1)
        axpy!(-cc, m_prev_Tnm1, rhs)
    end

    cons = semquad_constraints(sq_next, qt)
    u0, Cfree, free = _affine_constraint(N, cons, fixed)
    Ar = Cfree' * A * Cfree
    if return_parts
        return (M=M_next, K=K_next, C=C_ale, F=F, A=A, rhs=rhs, u0=u0,
                Cfree=Cfree, free=free, Ar=Ar, ca=ca, cb=cb, cc=cc,
                firststep=use_be, ev_field=ev_out_used)
    end
    br = Cfree' * (rhs - A * u0)
    ur = Ar \ br
    return u0 + Cfree * ur
end

