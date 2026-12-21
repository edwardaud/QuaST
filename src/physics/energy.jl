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
                              return_parts::Bool=false)
    rho_ref = (pr.rho_ref_weight && pr.refstate !== nothing) ?
              (y -> semquad_rho(pr.refstate, y) * semquad_cp(pr.refstate, y)) : nothing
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
                                         dt=dt_prev, ev_out=ev_out_used,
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
    _semquad_energy_fixed!(fixed, sq, pr, flux_top, flux_bot, side_fixed)
    f_copied = false
    if flux_top !== nothing || flux_bot !== nothing
        flux_top !== nothing && flux_bot !== nothing &&
            throw(ArgumentError("at least one wall must keep a Dirichlet condition; " *
                                "two flux walls leave theta undetermined"))
        F = copy(F)
        f_copied = true
        flux_top === nothing || _add_semquad_wall_flux!(F, sq, qt, flux_top, :top)
        flux_bot === nothing || _add_semquad_wall_flux!(F, sq, qt, flux_bot, :bottom)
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

