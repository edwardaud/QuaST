# The per-step diagnostics row of the run history.
#
# `_step_diagnostics` computes every column of one `history.csv` row from the
# state the step just produced: the wall Nusselt pair, the RMS and maximum
# velocity, the mean temperature, the grid spacings, the divergence, the historical
# `closure` columns, the opt-in exact residual and the optional column families
# (latent-free closure, consistent boundary flux).  It also returns the scalar
# values the caller needs afterwards (`Nut`, `Nub`, `Vr`, `Ta`, `closure`), so the
# loop keeps no duplicate computation.  The function is pure with respect to the
# state: it reads the arrays and returns the row.
#
# The column layout is a public format: the first eighteen columns are fixed and
# every optional column is appended in a stated order, so an existing
# `history.csv` stays byte-identical when a card does not ask for the extras.

"""
    _nu_pair_defined(geom, pr) -> Bool

Whether the per-wall Nusselt pair `semquad_nu_walls` is defined on this
geometry.  The box always is (its reference gradients are `±(1 + H/2)` and
`H` is non-negative).  A mapped geometry needs the H-inclusive base conductive
flux `-dTbar/dh` to point outward at **both** walls, i.e. both entries of
`semquad_base_wall_refs(pr, geom)` must be positive; the annulus fails that when
the internal heating reverses the base flux at the inner circle, above

    H_crit = 4 / ((R1^2 - R0^2) - 2 R0^2 ln(R1/R0))   (~2.4127 for 1.22..2.22)

At `H = H_crit` the inner reference is exactly zero.  `semquad_nu_walls` refuses
such a state by design (`src/diagnostics/nusselt.jl`); this predicate lets the
driver decide *before* the refusal whether the run's history can carry the pair
at all.  Diagnostic only: no arithmetic result of the solve reads it.
"""
@inline function _nu_pair_defined(::AbstractGeometry, ::Params)
    return true
end
@inline function _nu_pair_defined(geom::Union{PolarAnnulus,AxisymmetricShell,FreeSurfaceAnnulus},
                                  pr::Params)
    bot_ref, top_ref = semquad_base_wall_refs(pr, geom)
    return bot_ref > 0.0 && top_ref > 0.0
end

"""
    _nu_pair_or_nan(sq, qt, theta, pr, nu_undefined) -> (Nut, Nub)

The two Nusselt columns of the history row.  `nu_undefined = :refuse` (the
default) always calls `semquad_nu_walls`, so an undefined mapped pair throws its
own `ArgumentError` verbatim.  `:nan` (opt-in, `run_semquad_simulation`) returns
`(NaN, NaN)` instead when `_nu_pair_defined` is false, keeping the rest of the
run (trajectory, every other column) alive; see `run.jl`'s `nu_undefined`
docstring.  On a defined card both settings are bit-identical.
"""
@inline function _nu_pair_or_nan(sq::SemQuad, qt::Quadtree,
                                 theta::Vector{Float64}, pr::Params,
                                 nu_undefined::Symbol)
    if nu_undefined === :nan && !_nu_pair_defined(sq.geom, pr)
        return NaN, NaN
    end
    return semquad_nu_walls(sq, qt, theta, pr)
end

function _step_diagnostics(sq::SemQuad, qt::Quadtree, pr::Params,
                           theta::Vector{Float64},
                           theta_prev::Vector{Float64},
                           theta_nm1_used::Vector{Float64},
                           ux::Vector{Float64}, uz::Vector{Float64},
                           dt::Float64, dt_prev::Float64, step::Int,
                           t::Float64, ev_field, phases, advection::Symbol,
                           eta_for_energy, W_last::Float64, U_last::Float64,
                           bal_last::Float64; extdiag::Bool, nu_cbf::Bool,
                           lat_theta_used, nu_undefined::Symbol=:refuse,
                           diss_for_energy=nothing,
                           sq_flow::Union{Nothing,SemQuad}=nothing,
                           pr_flow::Union{Nothing,Params}=nothing,
                           ux_mesh::Union{Nothing,Vector{Float64}}=nothing,
                           uz_mesh::Union{Nothing,Vector{Float64}}=nothing,
                           heating_scale::Union{Nothing,Float64}=nothing,
                           rho_cp_fun::Union{Nothing,Function}=nothing,
                           alpha_rho_fun::Union{Nothing,Function}=nothing,
                           mass_form::Symbol=:anelastic,
                           sq_next_ale::Union{Nothing,SemQuad}=nothing,
                           sq_prev_ale::Union{Nothing,SemQuad}=nothing,
                           ux_prev_ale::Union{Nothing,Vector{Float64}}=nothing,
                           uz_prev_ale::Union{Nothing,Vector{Float64}}=nothing)
    # On moving ALE steps (`V5-P1-15`), `Nut`/`Nub`/`Ta` belong on the post-ALE
    # mesh `(sq, pr)` (matching `res.ss.su` and `t_g339`), whereas velocity
    # (`ux, uz`), `eta_for_energy`, `diss_for_energy`, and the step's energy
    # balance closures belong on the pre-ALE mesh `(sq_u, pr_u)` so closures
    # are never evaluated outside their own domain.
    sq_u = sq_flow === nothing ? sq : sq_flow
    pr_u = pr_flow === nothing ? pr : pr_flow
    g_u = sq_u.geom
    hs = heating_scale !== nothing ? heating_scale :
         (isfinite(pr_u.H_half_life) ? exp(-log(2.0) * t / pr_u.H_half_life) : 1.0)
    Nut, Nub = _nu_pair_or_nan(sq, qt, theta, pr, nu_undefined)
    Vr = semquad_vrms(sq_u, qt, ux, uz)
    Ta = semquad_mean_T(sq, qt, theta, pr)
    # CFL/hmin history (GEOM_DESIGN E15): the box keeps the historical
    # `minimum(leaf_hy)` bit for bit; a mapped geometry uses the physical extent
    # of each leaf along the height direction.
    hmin_hist = if g_u isa CartesianBox
        minimum(leaf_hy(sq_u, lf[1]) for lf in qt.leaves)
    else
        minimum_leaf_height(g_u, qt)
    end
    umax_hist = maximum(hypot.(ux, uz))
    div_max = semquad_max_divergence(sq_u, qt, ux, uz)
    Ibase = semquad_base_advection_integral(sq_u, qt, pr_u, ux, uz)
    # `closure` / `closure_nolatent` are the **historical** columns and their
    # layout must stay byte-identical: on the box they are
    # `Nut - Nub - (H - Ibase)` (plus `latent_dgdt/A` when latent heat is on),
    # i.e. the *steady* flux balance evaluated at a transient state.  They are
    # **not** a flux error and do not close for any Nu definition: the `(DEC)`
    # number equals `-dH/dt` plus three
    # bookkeeping terms (the skew-vs-PDE latent/advection difference, the
    # CBF's `O(h)` wall functional and the solver's constraint residual),
    # divided by `A`.  Read it as the enthalpy-rate residual of the
    # historical formula, never as "the budget misses X".  The exact
    # residual of the quoted pointwise Nu pair is the opt-in `resid_A`
    # column below (`extdiag=true`), which is
    # zero for the time-step CBF and `O(h)` for the pointwise family.
    #
    # **Mapped normalisation (stage-0.5 audit defect B5).**  The box formula is
    # an area-1 bookkeeping identity: for the box base state
    # `top_ref - bot_ref = H`, so substituting the box Nusselt definition
    # `Nut - Nub = H - flux/A_box` gives
    #
    #     closure_box = (Ibase + latent_dgdt - flux) / A_box,
    #
    # with `flux` the net outward wall integral and `A_box = total_area(qt)`
    # (the box area, which equals the wall length only because the box height
    # is 1).  On a mapped domain `H` and `Ibase` are volume-integrated rates
    # while `Nut`/`Nub` are per-wall ratios, so the raw `Nut - Nub - H` form
    # stops being a budget residual (the audit measured `-1.0043` on the
    # annulus at `H = 1`, dominated by `-H`).  The mapped column is the same
    # physical statement evaluated with the physical measure:
    #
    #     closure_mapped = (Ibase + latent_dgdt - flux) / A_phys,
    #
    # `A_phys = total_measure(g, sq)`; it reduces to the box formula on the box
    # map because there `A_phys = A_box = total_area(qt)` and the box Nusselt
    # identities hold, so the box branch below is kept bit for bit and the
    # mapped branch is the general statement.  The box's own doc record of the
    # column is unchanged — this is a mapped-only
    # branch.
    #
    # The latent bookkeeping of the historical formula: the assembled
    # energy equation carries the apparent capacity `1 + sum_i L_i
    # Gamma_T,i` and the source `-sum_i L_i Gamma_z,i u_z`, so the
    # volume-integrated *steady* balance has two extra terms:
    #   int L_i Gamma_z,i u_z dV        (latent source)
    #   int L_i Gamma_T,i u.grad theta  (capacity's advective correction)
    # `latent_int` (the latent enthalpy) is NOT one of them: its time
    # derivative is the transient, not a steady source.
    if g_u isa CartesianBox
        A_box = _nusselt_area(sq_u, qt)
        Ibase_norm = A_box == 1.0 ? Ibase : (Ibase / A_box)
        closure_nolatent = Nut - Nub - (pr_u.H - Ibase_norm)
        closure = closure_nolatent
        if semquad_latent_active(pr_u, phases)
            lb = semquad_heat_budget(sq_u, qt, pr_u, theta; phases=phases,
                                     ux=ux, uz=uz, eta_fun=eta_for_energy,
                                     dissipation_fun=diss_for_energy,
                                     t=t, heating_scale=hs,
                                     rho_cp_fun=rho_cp_fun,
                                     alpha_rho_fun=alpha_rho_fun)
            # `latent_dgdt` is a Float64 here: the velocity is always supplied.
            # The Nusselt-unit normalisation is the box's `total_area(qt)` (bit
            # for bit); a mapped geometry uses the physical measure below.
            closure += (lb.latent_dgdt::Float64) / A_box
        end
    else
        # Mapped: the same physical steady-balance residual with the physical
        # measure.  The heat budget already supplies the mapped net wall flux
        # and the mapped base-advection / latent terms (its own quadrature), so
        # the column cannot drift from the budget it claims to report.
        lbm = semquad_heat_budget(sq_u, qt, pr_u, theta; phases=phases,
                                  ux=ux, uz=uz, eta_fun=eta_for_energy,
                                  dissipation_fun=diss_for_energy,
                                  t=t, heating_scale=hs,
                                  rho_cp_fun=rho_cp_fun,
                                  alpha_rho_fun=alpha_rho_fun)
        Aphys = total_measure(g_u, sq_u)
        weak_base_m = (pr_u.k_fun !== nothing) || _geom_weak_base(g_u)
        if weak_base_m
            closure_nolatent = (lbm.base_adv - lbm.flux - lbm.heating) / Aphys
        else
            base_curv = (pr_u.refstate === nothing &&
                         (g_u isa PolarAnnulus || g_u isa AxisymmetricShell)) ? 0.0 :
                        _semquad_base_curvature_integral(g_u, sq_u, pr_u)
            closure_nolatent = (lbm.base_adv - lbm.flux - base_curv) / Aphys
        end
        closure = closure_nolatent
        lgd = lbm.latent_dgdt
        lgd === nothing || (closure += (lgd::Float64) / Aphys)
    end
    # Opt-in exact residual of the quoted pointwise pair, per unit area:
    #   R/A = (F_pt - (dH/dt + sum(C theta) + Ibase + latent_src)) / A
    # with the operator rebuilt from this step's stored EV field and its
    # apparent-capacity temperature (`semquad_exact_residual`).  Default off: no
    # column, no extra
    # assembly, and every existing history row stays byte-identical.
    resid_A = NaN
    if extdiag
        ex = semquad_exact_residual(sq_u, qt, pr_u, theta, theta_prev,
                                    theta_nm1_used, ux, uz, dt, dt_prev,
                                    step == 1, ev_field;
                                    advection=advection, phases=phases,
                                    latent_theta=lat_theta_used,
                                    eta_fun=eta_for_energy,
                                    dissipation_fun=diss_for_energy,
                                    t=t, heating_scale=hs,
                                    ux_mesh=ux_mesh, uz_mesh=uz_mesh,
                                    rho_cp_fun=rho_cp_fun,
                                    alpha_rho_fun=alpha_rho_fun,
                                    mass_form=mass_form,
                                    sq_next=sq_next_ale,
                                    sq_prev=sq_prev_ale,
                                    ux_prev=ux_prev_ale,
                                    uz_prev=uz_prev_ale)
        resid_A = ex.R_over_A
    end
    usrms_surf, umax_surf = semquad_surface_velocity(sq_u, qt, ux, uz; wall=:top)
    # W_last / U_last come from solve_flow!, where they are evaluated with the
    # same (theta, eta) pair as the Stokes solve; see the comment there.
    row = [t, dt, Nut, Nub, Vr, Ta, Float64(sq.N),
           Float64(length(qt.leaves)), div_max, hmin_hist, umax_hist,
           umax_hist * dt / hmin_hist, closure,
           usrms_surf, umax_surf, W_last, U_last, bal_last]
    if semquad_latent_active(pr_u, phases)
        # The latent-free definition, appended as column 19 only when the
        # latent term is active, so the default history stays 18 wide (the
        # same rule as the nu_cbf columns below) and every non-latent run
        # keeps its historical history byte for byte.
        push!(row, closure_nolatent)
    end
    if nu_cbf
        # consistent boundary flux (see semquad_flux.jl): appended only when
        # requested, so the default history stays 18 wide
        if nu_undefined === :nan && !_nu_pair_defined(g_u, pr_u)
            ntc, nbc = NaN, NaN
        else
            rho_ref_cbf = (pr_u.rho_ref_weight && pr_u.refstate !== nothing) ?
                          (y -> semquad_rho(pr_u.refstate, y) * semquad_cp(pr_u.refstate, y)) : nothing
            ntc, nbc = semquad_nu_cbf(sq_u, qt, pr_u, theta, ux, uz;
                                      advection=advection,
                                      ev_field=ev_field,
                                      rho_heating=pr_u.rho_heating,
                                      rho_cp=pr_u.rho_cp,
                                      heating_adiabatic=pr_u.heating_adiabatic,
                                      heating_dissipation=pr_u.heating_dissipation,
                                      eta_fun=eta_for_energy,
                                      dissipation_fun=diss_for_energy,
                                      rho_ref=rho_ref_cbf,
                                      heating_scale=hs,
                                      ux_mesh=ux_mesh,
                                      uz_mesh=uz_mesh,
                                      theta_lat=lat_theta_used,
                                      phases=phases)
        end
        push!(row, ntc)
        push!(row, nbc)
    end
    if extdiag
        # exact residual of the pointwise pair (appended only when
        # requested; see the block above).
        push!(row, resid_A)
    end
    return (row=row, Nut=Nut, Nub=Nub, Vr=Vr, Ta=Ta, closure=closure)
end
