"""
    _semquad_step_saddle(Kred, Bt, Bs; b=nothing, Kp=nothing, rtol=1e-8,
                         verbose=false, it=0)

Direct LU of the reduced saddle `[Kred Bt; Bs 0]` (or `[Kred Bt+Kp; Bs 0]` when
the Drucker-Prager pressure-derivative block `Kp` is given) with an **adaptive**
relative diagonal shift: the shift is grown through `1e-12 ... 1e-1` until the
factorisation solves `b` (the momentum/continuity residual of the current
iterate) to `rtol` in the relative residual.  Without the check a near-singular
`Kred + Kgeo` gives a factorisation with huge entries that is accepted silently
and destroys the Newton direction (measured: the Krylov iteration then stalls at
a relative residual of 0.1-0.9).  Returns a `solve(b)` closure.
"""
function _semquad_step_saddle(Kred, Bt, Bs; b::Union{Nothing,Vector{Float64}}=nothing,
                              Kp=nothing, rtol::Float64=1.0e-8,
                              verbose::Bool=false,
                              it::Int=0)
    nf = size(Kred, 1)
    nfp = size(Bs, 1)
    Bt_eff = Kp === nothing ? Bt : Bt + Kp
    S = [Kred Bt_eff; Bs spzeros(Float64, nfp, nfp)]
    dmax = maximum(abs, diag(S)) + 1.0
    nb = b === nothing ? 0.0 : norm(b)
    best = nothing
    for rel in (1.0e-12, 1.0e-10, 1.0e-8, 1.0e-6, 1.0e-4, 1.0e-2, 1.0e-1)
        Ss = S + (rel * dmax) * I
        Slu = try
            lu(Ss)
        catch err
            err isa SingularException || rethrow()
            nothing
        end
        Slu === nothing && continue
        best = (Slu, rel)
        if b === nothing || nb == 0.0
            return (solve = x -> Slu \ x, shift=rel)
        end
        xx = Slu \ b
        # residual of the *shifted* system: `S` alone would report the shift
        # itself as an error and send the loop to the largest shift
        rr = norm(Ss * xx - b) / nb
        if rr <= rtol
            verbose && rel > 1.0e-12 &&
                @printf("  step-newton %2d: saddle shift %.0e (relres %.1e)\n", it, rel, rr)
            return (solve = x -> Slu \ x, shift=rel)
        end
    end
    best === nothing &&
        error("per-step Newton: direct LU failed for every relative shift")
    verbose && @printf("  step-newton %2d: saddle shift %.0e is inaccurate\n", it, best[2])
    return (solve = x -> best[1] \ x, shift=best[2])
end


"""
    semquad_step_newton(ss, qt, pr, theta_nm1, theta_n, ux, uz, pv, make_eta; ...)

Damped Newton-Krylov solve of the nonlinear system of **one time step** of the
quadtree driver (not a steady-state solve): the root of `(r_S, r_C, r_E)` above,
i.e. exactly the fixed point that the `maxpic` Picard loop converges to.
`theta_nm1` is `theta^(n-1)` (frozen) and `theta_n` is the **start-of-step**
temperature `theta^n`, which is also the initial iterate (the driver calls this
right after the first Picard sweep).

`make_eta(theta, ufull, pfull[, chi])` must return
`(eta_fun, deta_T_fun, deta_eps_fun)`; `eta_fun(x,y)` is the viscosity,
`deta_T_fun(x,y)` its temperature derivative and `deta_eps_fun(x,y,edot)` its
strain-rate derivative (`nothing` when the law has none) at the state it was
built from.  With a Drucker-Prager yield the tuple may carry the pressure and
weakening derivatives as 4th/5th entries.

With `chi !== nothing` the strain-weakening field is a fourth unknown block
(`chi_n`/`chi_nm1` are its two start-of-step BDF2 levels) and the residual is
`(r_S, r_C, r_E, r_W)`; the returned named tuple then also carries `chi`.

Supports both direct sparse saddle solves (`linear=:direct`) and **matrix-free
Newton-Krylov + geometric multigrid** (`linear=:mg`, or `linear=:auto` which
selects `:mg` above `SEMSTOKES_AUTO_DIRECT_MAX_DOFS` saddle DOFs):
- On `linear=:direct`, uses restarted GMRES with the sparse `[Kred+s*Kgeo Bt; Bs 0]`
  factorisation (historical path, bit-identical on unconstrained box runs).
- On `linear=:mg`, applies `K + s*Kgeo` and `Kp` completely matrix-free
  ([`semquad_apply_Ktan_red!`](@ref)), builds the SPD Picard multigrid hierarchy
  and pressure Schur preconditioner once per Newton iteration (Fraters et al.
  2019), and drives right-preconditioned flexible GMRES (`fgmres_restarted`)
  with Eisenstat-Walker Choice 2 adaptive forcing tolerances.

Both `CartesianBox` and mapped geometries (including `PolarAnnulus`) are
supported, together with per-wall velocity/traction BCs (including `:open` and
time-dependent `(x, y, t)` closures bound at `t`), TALA/ALA `refstate` and
`compress_p`, `deviatoric = true`, `H_half_life` (`heating_scale`), and
`nu_cbf`.  Returns `(theta, ux, uz, pv, chi, converged, iters, history,
change, res, alpha, ev_field, eta_fun)`; the driver falls back to Picard when
`converged == false`.
"""
function semquad_step_newton(ss::SemStokes, qt::Quadtree, pr::Params,
                             theta_nm1::Vector{Float64},
                             theta_n::Vector{Float64},
                             ux::Vector{Float64}, uz::Vector{Float64},
                             pv::Vector{Float64},
                             make_eta::Function;
                             dt::Float64, dt_prev::Float64,
                             firststep::Bool=false,
                             t::Float64=0.0,
                             advection::Symbol=:galerkin,
                             ev::Float64=0.0, ev_cmax::Float64=0.052,
                             ev_alpha::Int=2, ev_timestep::Int=0,
                             tol::Float64=1.0e-6, maxit::Int=15,
                             krylov::Int=80, restart::Int=30,
                             krylov_stagnation::Float64=1.2,
                             ls_halvings::Int=8,
                             geo_spd_safety::Float64=0.0,
                             phases::Vector{PhaseTransition}=PhaseTransition[],
                             latent_scheme::Symbol=:implicit,
                             chi::Union{Nothing,Vector{Float64}}=nothing,
                             chi_n::Union{Nothing,Vector{Float64}}=nothing,
                             chi_nm1::Union{Nothing,Vector{Float64}}=nothing,
                             weak_ev::Float64=0.0,
                             weak_ev_cmax::Float64=0.052,
                             material_model::Union{Nothing,MaterialModel}=nothing,
                             comp_fields::Union{Nothing,Vector{Vector{Float64}}}=nothing,
                             grain_d::Union{Nothing,Vector{Float64}}=nothing,
                             elastic_stress::Union{Nothing,NTuple{3,Vector{Float64}}}=nothing,
                             make_elastic::Union{Nothing,Function}=nothing,
                             make_dissipation::Union{Nothing,Function}=nothing,
                             comp_buoy::Union{Nothing,Function}=nothing,
                             make_buoy::Union{Nothing,Function}=nothing,
                             rho_cp_fun::Union{Nothing,Function}=nothing,
                             alpha_rho_fun::Union{Nothing,Function}=nothing,
                             mass_form::Symbol=:anelastic,
                             K_extra::Union{Nothing,SparseMatrixCSC{Float64,Int}}=nothing,
                             ale_hooks::Union{Nothing,_NewtonALEHooks}=nothing,
                             heating_scale::Float64=1.0,
                             linear::Symbol=:direct,
                             mg_threads::Union{Nothing,Int}=nothing,
                             assemble_threads::Int=1,
                             mg_vel_solver::Symbol=:vcycle,
                             mg_smoother::Symbol=:auto,
                             mg_smoothing::Symbol=:auto,
                             mg_omega::Union{Nothing,Float64}=nothing,
                             mg_pressure_eta_tol::Float64=SEMQUAD_PRESSURE_DEFAULT_ETA_TOL,
                             mg_tol::Float64=1.0e-8,
                             verbose::Bool=false)
    linear in (:direct, :mg, :auto) ||
        throw(ArgumentError("semquad_step_newton supports linear=:direct, :mg " *
                            "or :auto (got linear=:$linear)"))
    mg_smoother in (:auto, :jacobi, :sgs, :vanka) ||
        throw(ArgumentError("mg_smoother must be :auto, :jacobi, :sgs or :vanka (got :$mg_smoother)"))
    mg_vel_solver in (:vcycle, :cg, :gmres) ||
        throw(ArgumentError("mg_vel_solver must be :vcycle, :cg, or :gmres (got :$mg_vel_solver)"))
    (isfinite(mg_tol) && mg_tol > 0.0) ||
        throw(ArgumentError("mg_tol must be finite and > 0 (got $mg_tol)"))
    isfinite(t) || throw(ArgumentError("t must be finite, got $t"))
    mass_form in (:boussinesq, :anelastic) ||
        throw(ArgumentError("mass_form must be :boussinesq or :anelastic"))
    if _has_time_dep_closures(pr)
        pr = _bind_params_time(pr, t)
    end
    sq = ss.su
    N = sq.N
    g = sq.geom
    leaves = Set(qt.leaves)
    saddle_dofs = 2 * N + ss.sp.N
    Pcm = compress_block_fun(ss, qt, pr)
    use_mg = if linear === :mg
        true
    elseif linear === :auto
        # Always evaluate `semquad_choose_linear` on the current step's
        # viscosity field rather than reusing `last_auto_choice[]` keyed only
        # on `saddle_dofs` (~20 us fixed cost; prevents stale contrast poisoning).
        uf0 = vcat(ux, uz)
        mk0 = applicable(make_eta, theta_n, uf0, pv, chi) ?
              make_eta(theta_n, uf0, pv, chi) :
              make_eta(theta_n, uf0, pv)
        semquad_choose_linear(saddle_dofs,
                              semquad_eta_contrast(sq, mk0[1])) === :mg
    else
        false
    end
    if use_mg && mg_smoother === :sgs
        throw(ArgumentError("semquad_step_newton with matrix-free MG supports mg_smoother in (:auto, :jacobi, :vanka); got :sgs"))
    end
    mg_nt = mg_threads === nothing ?
            ((use_mg && linear === :auto) ? semquad_auto_mg_threads() : 1) :
            mg_threads
    mg_nt >= 1 || throw(ArgumentError("mg_threads must be >= 1 (got $mg_nt)"))
    if g isa CartesianBox
        Mv_x = nothing
        Mv = buoyancy_mass_matrix(sq, pr)
    else
        Mv_x, Mv = _semquad_mapped_buoyancy_masses(sq, pr)
    end
    theta = copy(theta_n)
    ufull = vcat(copy(ux), copy(uz))
    pfull = copy(pv)
    # Strain weakening: `chi` is the initial iterate, `chi_n`/`chi_nm1` the two
    # frozen BDF2 levels.  When `chi === nothing` the solve is the historical
    # (theta, u, p) system bit for bit.  The iterate is not clamped here (the
    # driver projects the stored field); `semquad_weak_factor` clamps its
    # argument, so the momentum never sees an out-of-range factor.
    chi_v = chi === nothing ? nothing : copy(chi)
    chi_n === nothing && (chi_n = chi_v)
    chi_nm1 === nothing && (chi_nm1 = chi_v)
    ctx(th, uf, pf, cv) = _semquad_step_residual_ctx_impl(
        ss, qt, pr, theta_nm1, theta_n, th, uf, pf,
        Base.inferencebarrier(make_eta), leaves,
        _StepCtxOpts(dt, dt_prev, firststep, advection,
                     ev, ev_cmax, ev_alpha, ev_timestep,
                     geo_spd_safety, phases, latent_scheme,
                     cv, chi_n, chi_nm1, weak_ev, weak_ev_cmax,
                     material_model, comp_fields, grain_d,
                     elastic_stress, make_elastic, nothing,
                     make_dissipation, nothing,
                     comp_buoy, make_buoy, rho_cp_fun, alpha_rho_fun,
                     mass_form, Pcm, K_extra, ale_hooks,
                     heating_scale, use_mg, mg_nt, assemble_threads))
    c = ctx(theta, ufull, pfull, chi_v)
    # Project the initial iterate(s) onto the conforming affine subspaces
    # (`u0 + range(Cfree)` for theta/chi, `u0 + range(Cu)` for velocity,
    # `p0 + range(Cp)` for pressure; UPG-020 / V2-BUG-004).  Conforming initial
    # states incur zero change and stay bitwise identical; non-conforming AMR
    # ICs or time-varying/nonzero `wall_u`/`wall_un` BCs are snapped onto the
    # exact target affine coset before Newton updates begin.
    proj_changed = false
    th_proj = c.parts.u0 + c.parts.Cfree * theta[c.parts.free]
    if th_proj != theta
        theta = th_proj
        proj_changed = true
    end
    if c.weak
        ch_proj = c.partsW.u0 + c.partsW.Cfree * chi_v[c.partsW.free]
        if ch_proj != chi_v
            chi_v = ch_proj
            proj_changed = true
        end
    end
    u_for_proj = _semquad_unproject_gauge(ufull, sq, c.sys.gauge, c.sys.gauge_dof)
    uf_proj = c.sys.u0 + c.sys.Cu * u_for_proj[c.sys.free]
    u_scale = max(maximum(abs, u_for_proj), maximum(abs, c.sys.u0), 1.0)
    if (_is_unit_constraint(c.sys.Cu) ? (uf_proj != u_for_proj) :
        (maximum(abs, uf_proj .- u_for_proj) > 1.0e-12 * u_scale))
        ufull = uf_proj
        proj_changed = true
    elseif u_for_proj !== ufull
        ufull = u_for_proj
        proj_changed = true
    end
    pf_proj = c.sys.p0 + c.sys.Cp * pfull[c.sys.pfree]
    p_scale = max(maximum(abs, pfull), maximum(abs, c.sys.p0), 1.0)
    if (_is_unit_constraint(c.sys.Cp) ? (pf_proj != pfull) :
        (maximum(abs, pf_proj .- pfull) > 1.0e-12 * p_scale))
        pfull = pf_proj
        proj_changed = true
    end
    proj_changed && (c = ctx(theta, ufull, pfull, chi_v))
    wS = max(norm(c.sys.fr), 1.0e-30)
    u0_zero = all(iszero, c.sys.u0)
    u_red_norm = norm(c.sys.Cu' * ufull)
    wC_zero_init = u0_zero && u_red_norm == 0.0
    wC = u0_zero ?
         max(norm(c.sys.Bs) * u_red_norm, 1.0e-30) :
         max(norm(c.sys.Bs) * max(u_red_norm, norm(c.sys.u0)),
             norm(c.sys.gr), 1.0e-30)
    wE = all(iszero, c.parts.u0) ?
         max(norm(c.parts.Cfree' * c.parts.rhs), 1.0e-30) :
         max(norm(c.parts.Cfree' * (c.parts.rhs - c.parts.A * c.parts.u0)),
             norm(c.parts.Cfree' * c.parts.rhs), 1.0e-30)
    chg, res = _semquad_step_change(c, theta, wS, wC, wE)
    hist = Float64[chg]
    converged = (chg <= tol) && (res <= tol)
    verbose && @printf("  step-newton  0: change=%.3e res=%.3e (rS=%.2e rC=%.2e rE=%.2e)\n", chg, res, norm(c.rS) / wS, norm(c.rC) / wC, norm(c.rE) / wE)
    it = 0
    alpha_last = 1.0
    # Eisenstat-Walker Choice 2 forcing term for inexact matrix-free Newton-MG
    ew_eta = 1.0e-2
    eta_min = min(1.0e-8, 0.1 * tol)
    rho_ref = (pr.rho_ref_weight && pr.refstate !== nothing) ?
              (y -> semquad_rho(pr.refstate, y) * semquad_cp(pr.refstate, y)) : nothing
    rho_cp_eff = pr.rho_cp || pr.rho_heating
    while !converged && it < maxit
        it += 1
        nf, nfp, nt = c.nf, c.nfp, c.nt
        nw = c.nw
        Cu, Cp, Cfree = c.sys.Cu, c.sys.Cp, c.parts.Cfree
        Bt = c.sys.Bt
        Bs = c.sys.Bs
        bS0 = vcat(c.rS, c.rC)
        # weakening row of a velocity direction: the advection of chi by `du`
        weak_coupling(du) = if !c.weak
            zeros(Float64, nw)
        else
            du_e = c.gauge_proj === nothing ? du : _semquad_apply_gauge_proj(c.gauge_proj, du)
            if ale_hooks === nothing
                semquad_weakening_jvp(c.partsW, sq, qt, pr, du_e[1:N],
                                      du_e[(N + 1):(2N)], c.chi;
                                      advection=advection)
            else
                dux_mw, duz_mw = _eval_ale_vel_lin(ale_hooks, c.u_energy[1:N],
                                                   c.u_energy[(N + 1):(2N)],
                                                   du_e[1:N], du_e[(N + 1):(2N)])
                semquad_weakening_jvp(c.partsW, sq, qt, pr, du_e[1:N],
                                      du_e[(N + 1):(2N)], c.chi;
                                      advection=advection,
                                      dux_mesh=dux_mw, duz_mesh=duz_mw)
            end
        end
        # UPG-022 / V2-BUG-005: precompute the du=0 base-curvature offset once
        # per Newton iteration when refstate is active (box or mapped) or
        # H != 0 on curved/affine maps so `F(du) - F(0)` is strictly linear.
        F0_du = if pr.refstate !== nothing || (!(g isa CartesianBox) && pr.H != 0.0) ||
                   _geom_weak_base(g) ||
                   pr.k_fun !== nothing || pr.H_fun !== nothing ||
                   rho_cp_fun !== nothing || alpha_rho_fun !== nothing
            z0 = zeros(Float64, N)
            assemble_semquad_energy(
                sq, qt, pr, z0, z0;
                advection=advection, theta=theta_n,
                theta_lat=c.latent_implicit ? theta : nothing,
                rho_cp=rho_cp_eff,
                heating_adiabatic=pr.heating_adiabatic,
                rho_ref=rho_ref,
                rho_cp_fun=rho_cp_fun, alpha_rho_fun=alpha_rho_fun,
                mass_form=mass_form,
                ev=ev, ev_cmax=ev_cmax,
                ev_alpha=ev_alpha, ev_timestep=ev_timestep,
                ev_field=c.parts.ev_field, phases=phases,
                assemble_threads=assemble_threads)[4]
        else
            nothing
        end
        # energy row of a velocity direction: one energy assembly, no Stokes solve
        energy_coupling(du) = begin
            du_e = c.gauge_proj === nothing ? du : _semquad_apply_gauge_proj(c.gauge_proj, du)
            if advection === :conservative && ale_hooks !== nothing && ale_hooks.next_sq !== nothing
                yE_c = _semquad_ale_two_mesh_dE_du(
                    c, sq, pr, theta, c.u_energy, du_e, ale_hooks;
                    advection=advection, ev=ev, ev_cmax=ev_cmax,
                    ev_alpha=ev_alpha, ev_timestep=ev_timestep,
                    rho_cp_fun=rho_cp_fun, alpha_rho_fun=alpha_rho_fun,
                    assemble_threads=assemble_threads)
                if pr.Di > 0.0 && pr.heating_dissipation &&
                   c.dissipation_fun === nothing && c.deta_eps_fun !== nothing
                    sq_dc = _eval_ale_next_sq(ale_hooks, c.u_energy[1:N], c.u_energy[(N + 1):(2N)])
                    sq_dc_use = sq_dc === nothing ? sq : sq_dc
                    dF_dc = _semquad_energy_dissipation_jvp(
                        sq_dc_use, pr, c.u_energy, du_e, c.eta_fun;
                        deta_eps_fun=c.deta_eps_fun,
                        u_eta=ufull, du_eta=du, theta=theta,
                        include_direct_u=false)
                    yE_c = yE_c .- (c.parts.Cfree' * dF_dc)
                    if sq_dc !== nothing && sq_dc.geom.stamp != sq.geom.stamp
                        evict_geometry_cache!(sq_dc.geom.stamp)
                    end
                end
                return yE_c
            end
            _, _, Cd, Fdu = if ale_hooks === nothing
                assemble_semquad_energy(
                    sq, qt, pr, du_e[1:N], du_e[(N + 1):(2N)];
                    advection=advection, theta=theta_n,
                    theta_lat=c.latent_implicit ? theta : nothing,
                    rho_cp=rho_cp_eff,
                    heating_adiabatic=pr.heating_adiabatic,
                    rho_ref=rho_ref,
                    rho_cp_fun=rho_cp_fun, alpha_rho_fun=alpha_rho_fun,
                    mass_form=mass_form,
                    ev=ev, ev_cmax=ev_cmax,
                    ev_alpha=ev_alpha, ev_timestep=ev_timestep,
                    ev_field=c.parts.ev_field, phases=phases,
                    assemble_threads=assemble_threads)
            else
                dux_mc, duz_mc = _eval_ale_vel_lin(ale_hooks, c.u_energy[1:N],
                                                   c.u_energy[(N + 1):(2N)],
                                                   du_e[1:N], du_e[(N + 1):(2N)])
                assemble_semquad_energy(
                    sq, qt, pr, du_e[1:N], du_e[(N + 1):(2N)];
                    advection=advection, theta=theta_n,
                    theta_lat=c.latent_implicit ? theta : nothing,
                    rho_cp=rho_cp_eff,
                    heating_adiabatic=pr.heating_adiabatic,
                    rho_ref=rho_ref,
                    rho_cp_fun=rho_cp_fun, alpha_rho_fun=alpha_rho_fun,
                    ux_mesh=dux_mc, uz_mesh=duz_mc,
                    mass_form=mass_form,
                    ev=ev, ev_cmax=ev_cmax,
                    ev_alpha=ev_alpha, ev_timestep=ev_timestep,
                    ev_field=c.parts.ev_field, phases=phases,
                    assemble_threads=assemble_threads)
            end
            F0_du === nothing || (Fdu = Fdu .- F0_du)
            if pr.Di > 0.0 && pr.heating_dissipation
                Fdu = Fdu .+ _semquad_energy_dissipation_jvp(
                    sq, pr, c.u_energy, du_e, c.eta_fun;
                    deta_eps_fun=c.deta_eps_fun,
                    u_eta=ufull, du_eta=du,
                    dissipation_fun=c.dissipation_fun)
            end
            Cfree' * (Cd * theta - Fdu)
        end
        # The phase-buoyancy / 2-D ThermoTable buoyancy tangents are independent
        # of the Kgeo continuation, so build them once per Newton iteration.
        Mv_phase = _semquad_step_phase_tangent_mass(sq, qt, pr, phases, theta)
        Mv_buoy = c.dbuoy_dth_fn === nothing ? nothing :
                  _semquad_step_buoy_tangent_mass(sq, c.dbuoy_dth_fn)
        rhsN = c.weak ? -vcat(c.rS, c.rC, c.rE, c.rW) : -vcat(c.rS, c.rC, c.rE)
        # On the matrix-free MG path, build the SPD Picard multigrid hierarchy
        # and pressure Schur preconditioner ONCE per Newton iteration, outside
        # the Kgeo damping loop (Fraters et al. 2019).
        mg_hier = nothing
        Fp_mg = nothing
        pscale_mg = 1.0
        inner_sad_work = nothing
        outer_fgmres_work = nothing
        sad_ws_n = nothing
        applyKp_fn = nothing
        if use_mg
            mg_hier = make_semquad_mg(ss, qt, ss.p, pr.bc, pr.deviatoric,
                                      c.eta_fun, nothing;
                                      wall_bc=pr.wall_bc,
                                      smoother=_semquad_resolve_mg_smoother(
                                          mg_smoother, g, ss.p, c.sys.mfetav,
                                          c.eta_fun, sq),
                                      coarse_operator=:rediscretize,
                                      operator=:matrixfree,
                                      coarsen_factor=1.5,
                                      smoothing=mg_smoothing,
                                      omega=mg_omega,
                                      mg_threads=mg_nt,
                                      fine_Cu=Cu,
                                      fine_free=c.sys.free,
                                      fine_mfop=c.sys.mfop,
                                      fine_mfeta=c.sys.mfetav,
                                      K_extra_red=c.sys.K_extra_red,
                                      allow_x_gauge=c.sys.allow_x_gauge,
                                      allow_rot_gauge=c.sys.allow_rot_gauge,
                                      allow_y_free=c.sys.allow_y_free,
                                      allow_all_open=c.sys.allow_all_open)
            nonsym_tag = _pressure_nonsym_tag(c.sys.Bc, c.sys.Bm, Pcm, ss.sp)
            Fp_mg, pscale_mg = semquad_mg_pressure_precond(
                ss, Cu, Cp, Bs, Bt, nothing, c.eta_fun;
                key=_saddle_key(qt, g, ss.p, pr.bc, nf, nfp;
                                wall_bc=pr.wall_bc, nonsym_tag=nonsym_tag,
                                deviatoric=pr.deviatoric),
                eta_tol=mg_pressure_eta_tol,
                bfbt_d=:exact,
                nthreads=_semquad_mg_thread_count(mg_nt),
                applyK=c.sys.mfapplyK,
                etav=c.sys.mfetav,
                deviatoric=pr.deviatoric)
            inner_sad_work = _semquad_fgmres_work(nf + nfp, min(40, 80))
            outer_fgmres_work = _semquad_fgmres_outer_work(nf + nfp + nt + nw, min(restart, krylov))
            sad_ws_n = _semquad_saddle_work(nf, nfp, mg_vel_solver, 10,
                                            c.kp_data !== nothing && c.kp_data.has_kp, false)
            if c.kp_data !== nothing && c.kp_data.has_kp
                kpd = c.kp_data
                op_kp = c.sys.mfop
                kp_work_p = Vector{Float64}(undef, size(Cp, 1))
                applyKp_fn = (out_u, vp) -> _semquad_apply_Kp_red!(
                    out_u, op_kp, Cu, Cp, kpd, vp; zero_out=true, nthreads=mg_nt,
                    work_u=c.sys.mfwork.op_out, work_p=kp_work_p, par=c.sys.mfpar)
            end
        end
        # ---- Kgeo continuation + backtracking line search -------------------
        # The exact strain-rate tangent `Kgeo` can make the velocity block
        # `Kred + Kgeo` indefinite/near singular for a strongly weakening law
        # (the geometric term partially cancels `2 eta`), and the Newton
        # direction then stops being a descent direction.  The scaling `s` of
        # `Kgeo` is therefore a *damping parameter*: try the exact tangent
        # first, and if its linear solve fails or its line search rejects every
        # step, halve it (s -> 0 is the Picard-type tangent of the coupled
        # system, which always gives a descent direction here).
        accepted = false
        th_t = theta; uf_t = ufull; pf_t = pfull; cw_t = chi_v
        c_t = c; chg_t = chg; res_t = res
        alpha_best = 1.0
        rel_best = NaN
        nit_best = 0
        s_last = 0.0
        s_list = (use_mg ? (c.geo_data !== nothing && c.geo_data.has_geo) :
                  (c.sys.Kgeo !== nothing)) || c.deta_u_corr_fun !== nothing ?
                 (1.0, 0.5, 0.25, 0.1, 0.0) : (0.0,)
        for s in s_list
            if use_mg
                op_mf = c.sys.mfop
                etav_mf = c.sys.mfetav
                work_mf = c.sys.mfwork
                par_mf = c.sys.mfpar
                geo_mf = c.geo_data
                s_val = s
                ke_red_mf = c.sys.K_extra_red
                applyK_tan = if ke_red_mf === nothing
                    (out_u, vu) -> semquad_apply_Ktan_red!(
                        out_u, op_mf, Cu, etav_mf, geo_mf, vu, work_mf;
                        scale=s_val, par=par_mf)
                else
                    (out_u, vu) -> begin
                        semquad_apply_Ktan_red!(
                            out_u, op_mf, Cu, etav_mf, geo_mf, vu, work_mf;
                            scale=s_val, par=par_mf)
                        mul!(out_u, ke_red_mf, vu, 1.0, 1.0)
                        return out_u
                    end
                end
                jac = x -> semquad_step_jvp(c, theta, ufull, x, Mv; N=N, sq=sq,
                                            q=ss.q, pr=pr, advection=advection,
                                            ev=ev, ev_cmax=ev_cmax,
                                            ev_alpha=ev_alpha,
                                            ev_timestep=ev_timestep,
                                            applyKtan=applyK_tan,
                                            applyKp=applyKp_fn,
                                            Mv_x=Mv_x,
                                            Mv_phase=Mv_phase,
                                            Mv_buoy=Mv_buoy,
                                            rho_cp_fun=rho_cp_fun,
                                            alpha_rho_fun=alpha_rho_fun,
                                            ale_hooks=ale_hooks,
                                            assemble_threads=assemble_threads,
                                            geo_scale=s)
                ew_tol = clamp(ew_eta, eta_min, 0.1)
                inner_tol = clamp(0.25 * ew_tol, clamp(mg_tol, 1.0e-12, 5.0e-2), 5.0e-2)
                precond = b -> begin
                    z = zeros(Float64, nf + nfp + nt + nw)
                    rhs_sad = vcat(-b[1:nf], -b[(nf + 1):(nf + nfp)])
                    sol, _, _, _ = semquad_mg_saddle_solve(
                        nothing, Bs, Bt, Fp_mg, pscale_mg, rhs_sad, mg_hier;
                        tol=inner_tol, maxit=80, restart=40,
                        vel_solver=mg_vel_solver, vel_tol=1.0e-2, vel_maxit=10,
                        applyK=applyK_tan,
                        precond_applyK=(mg_vel_solver === :gmres ? applyK_tan : c.sys.mfapplyK),
                        applyKp=applyKp_fn,
                        work=inner_sad_work,
                        saddle_work=sad_ws_n,
                        stagnation=krylov_stagnation)
                    z[1:nf] = sol[1:nf]
                    z[(nf + 1):(nf + nfp)] = sol[(nf + 1):end]
                    rhsE = b[(nf + nfp + 1):(nf + nfp + nt)] .-
                           energy_coupling(Cu * z[1:nf])
                    z[(nf + nfp + 1):(nf + nfp + nt)] = c.FAr \ rhsE
                    if c.weak
                        rhsW = b[(nf + nfp + nt + 1):end] .-
                               weak_coupling(Cu * z[1:nf])
                        z[(nf + nfp + nt + 1):end] = c.FArW \ rhsW
                    end
                    return z
                end
                dx, rel, nit = fgmres_restarted(jac, rhsN; precond=precond,
                                                tol=ew_tol, maxit=krylov,
                                                restart=restart,
                                                work=outer_fgmres_work,
                                                stagnation=krylov_stagnation)
                rel > max(1.0e-4, 2.0 * ew_tol) &&
                    (verbose && @printf("  step-newton %2d: kgeo=%.2g mg-fgmres rel=%.1e (%d krylov vectors) -> damp\n", it, s, rel, nit); continue)
            else
                Kred_s = if s == 1.0 || c.sys.Kgeo === nothing
                    c.sys.Kred
                elseif c.sys.K_extra_red === nothing
                    c.sys.Cu' * (c.sys.K + s * c.sys.Kgeo) * c.sys.Cu
                else
                    c.sys.Cu' * (c.sys.K + s * c.sys.Kgeo) * c.sys.Cu + c.sys.K_extra_red
                end
                solver = _semquad_step_saddle(Kred_s, Bt, Bs; b=bS0,
                                              Kp=c.sys.Kp_red,
                                              verbose=verbose, it=it)
                jac = x -> semquad_step_jvp(c, theta, ufull, x, Mv; N=N, sq=sq,
                                            q=ss.q, pr=pr, advection=advection,
                                            ev=ev, ev_cmax=ev_cmax,
                                            ev_alpha=ev_alpha,
                                            ev_timestep=ev_timestep, Kred=Kred_s,
                                            Mv_x=Mv_x,
                                            Mv_phase=Mv_phase,
                                            Mv_buoy=Mv_buoy,
                                            rho_cp_fun=rho_cp_fun,
                                            alpha_rho_fun=alpha_rho_fun,
                                            ale_hooks=ale_hooks,
                                            assemble_threads=assemble_threads,
                                            geo_scale=s)
                precond = b -> begin
                    z = zeros(Float64, nf + nfp + nt + nw)
                    sol = solver.solve(vcat(-b[1:nf], -b[(nf + 1):(nf + nfp)]))
                    z[1:nf] = sol[1:nf]
                    z[(nf + 1):(nf + nfp)] = sol[(nf + 1):end]
                    rhsE = b[(nf + nfp + 1):(nf + nfp + nt)] .-
                           energy_coupling(Cu * z[1:nf])
                    z[(nf + nfp + 1):(nf + nfp + nt)] = c.FAr \ rhsE
                    if c.weak
                        rhsW = b[(nf + nfp + nt + 1):end] .-
                               weak_coupling(Cu * z[1:nf])
                        z[(nf + nfp + nt + 1):end] = c.FArW \ rhsW
                    end
                    return z
                end
                dx, rel, nit = QuaST.gmres_restarted(jac, rhsN; precond=precond,
                                                         tol=1.0e-8, maxit=krylov,
                                                         restart=restart,
                                                         stagnation=krylov_stagnation)
                rel > 1.0e-4 && (verbose && @printf("  step-newton %2d: kgeo=%.2g linear rel=%.1e (%d krylov vectors) -> damp\n", it, s, rel, nit); continue)
            end
            alpha = 1.0
            s_acc = false
            for _ in 1:ls_halvings
                th1 = theta .+ alpha .* (Cfree * dx[(nf + nfp + 1):(nf + nfp + nt)])
                uf1 = ufull .+ alpha .* (Cu * dx[1:nf])
                pf1 = pfull .+ alpha .* (Cp * dx[(nf + 1):(nf + nfp)])
                cw1 = c.weak ?
                      chi_v .+ alpha .* (c.partsW.Cfree *
                                         dx[(nf + nfp + nt + 1):end]) :
                      nothing
                c1 = try
                    ctx(th1, uf1, pf1, cw1)
                catch err
                    # Reject out-of-domain trial steps (e.g. an oversized Newton
                    # velocity step that temporarily folds a free-surface mesh or
                    # drives apparent heat capacity negative) and halve alpha.
                    err isa ArgumentError || rethrow()
                    alpha *= 0.5
                    continue
                end
                wC_use = wC_zero_init ?
                         max(norm(c1.sys.Bs) * norm(c1.sys.Cu' * uf1), 1.0e-30) :
                         wC
                chg1, res1 = _semquad_step_change(c1, th1, wS, wC_use, wE)
                if res1 < (1.0 - 1.0e-4 * alpha) * res
                    s_acc = true
                    if !accepted || res1 < res_t
                        th_t, uf_t, pf_t = th1, uf1, pf1
                        cw_t = cw1
                        c_t, chg_t, res_t = c1, chg1, res1
                        if wC_zero_init && wC_use > 1.0e-30
                            wC = wC_use
                            wC_zero_init = false
                        end
                        alpha_best = alpha
                        rel_best = rel
                        nit_best = nit
                        s_last = s
                        accepted = true
                    end
                    break
                end
                alpha *= 0.5
            end
            # Accept immediately unless `s > 0` stalled in a severe micro-step
            # (`alpha <= 1/64` and `< 10%` residual drop), in which case let
            # damped `Kgeo` / Picard tangent (`s -> 0`) try to escape the kink.
            s_acc && (s == 0.0 || alpha > 0.02 || res_t <= 0.90 * res) && break
        end
        if !accepted
            verbose && @printf("  step-newton %2d: line search failed (res=%.3e, gmres rel=%.1e)\n", it, res, rel_best)
            break
        end
        res_prev = res
        theta, ufull, pfull, chi_v = th_t, uf_t, pf_t, cw_t
        c, chg, res = c_t, chg_t, res_t
        alpha_last = alpha_best
        rel = rel_best
        nit = nit_best
        if use_mg
            # Eisenstat-Walker Choice 2 forcing update with safeguard
            eta_a = 0.9 * (res / max(res_prev, 1.0e-30))^2
            eta_s = 0.9 * ew_eta^2
            ew_eta = eta_s > 0.1 ? max(eta_a, eta_s) : eta_a
            ew_eta = clamp(ew_eta, eta_min, 0.1)
            if res > 0.0 && 0.1 * tol / res > ew_eta
                ew_eta = min(0.1, 0.1 * tol / res)
            end
        end
        push!(hist, chg)
        converged = (chg <= tol) && (res <= tol)
        verbose && @printf("  step-newton %2d: change=%.3e res=%.3e (rS=%.2e rC=%.2e rE=%.2e) alpha=%.2g kgeo=%.2g gmres=%d rel=%.1e\n", it, chg, res, norm(c.rS) / wS, norm(c.rC) / wC, norm(c.rE) / wE, alpha_last, s_last, nit, rel)
    end
    u_out = c.u_energy
    return (theta=theta, ux=u_out[1:N], uz=u_out[(N + 1):(2N)], pv=pfull,
            chi=chi_v,
            converged=converged, iters=it, history=hist, change=chg, res=res,
            alpha=alpha_last, ev_field=c.parts.ev_field, eta_fun=c.eta_fun)
end
