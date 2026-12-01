# Globalization of the *per-time-step* nonlinear solve of the quadtree driver.
#
# The driver's step is the fixed point of one Picard sweep
#
#   u(theta)  = Stokes(eta(T(theta), eps(u_lagged))),      (momentum + mass)
#   theta_new = A_E(u)^{-1} rhs(theta, u),                (BDF2 / backward Euler)
#
# with `A_E = (a/dt) M + K + C(u)` and `rhs = (b/dt) M theta + ... + F(u)` (see
# `solve_semquad_energy`).  `pic_mode = :picard` iterates that map; it diverges
# for a strongly strain-rate dependent viscosity because the map's spectral
# radius exceeds one (measured on the composite law: Vrms 19.8 -> 23.2 -> 43.7
# over three iterations).
#
# This file adds the alternative `pic_mode = :newton`: a damped Newton-Krylov
# solve of the *coupled* per-step residual
#
#     r_S = Cu' (fv - K u - Bm' p)              momentum  (eta = eta(T, eps(u)))
#     r_C = gr - Bs uhat                        mass
#     r_E = Cfree' (A_E(u) theta - rhs(theta,u)) energy
#
# with the analytic Jacobian
#
#     d r_S / du = -(Kred + Kgeo)               Kgeo from deta/deps (G156 wiring)
#     d r_S / dth = Cu' (Ra Mv dth - K(deta_T) u)
#     d r_E / du  = Cfree' (C(du) theta - F(du))
#     d r_E / dth = Cfree' (A_E - (b/dt) M) Cfree
#
# i.e. the same blocks as the steady coupled Newton (`semquad_coupled.jl`) but
# with the time-step energy operator and with the strain-rate tangent Kgeo that
# a temperature-only law does not need.  The globalization is a backtracking
# line search on the block-scaled residual that halves on every increase, and a
# Status: supports `linear = :direct`, `linear = :mg` (matrix-free `Kgeo`/`Kp`
# tangent with an SPD Picard multigrid + Schur preconditioner built once per
# Newton iteration and Eisenstat–Walker Choice 2 FGMRES, Fraters et al. 2019;
# G304), and `linear = :auto`, on both `CartesianBox` and mapped geometries
# (including `PolarAnnulus`), with `eta_ref`, `eta_multiplier`, `rho_multiplier`,
# compositional buoyancy, and `:flux`/`:robin` thermal BCs.  Still refuses a
# reference state (TALA/ALA), the compressible momentum term, `nu_cbf`, and
# non-default per-wall velocity/traction data.  A failed Newton falls back to
# Picard in the driver and `pic_diag` records it.
#
# The strain-rate dependence is supplied by the caller through `make_eta`, so
# this file contains no rheology: `make_eta(theta, ufull)` returns
# `(eta_fun, deta_T_fun, deta_eps_fun)` evaluated at the given state
# (`deta_eps_fun = nothing` for a law that does not depend on the strain rate).

"""
    _semquad_step_residual_ctx(ss, qt, pr, theta_nm1, theta_n, theta, ufull,
                               pfull,
                               make_eta, leaves; dt, dt_prev, firststep,
                               advection, ev, ev_cmax, ev_alpha, ev_timestep,
                               geo_spd_safety, phases, latent_scheme)

Assemble the Stokes system and the energy operator of one time step at the state
`(theta, ufull, pfull)` and return the residual `(r_S, r_C, r_E)` together with
everything the Jacobian-vector product and the preconditioner need.  Internal
helper of [`semquad_step_newton`](@ref).

`phases` adds the phase-transition buoyancy to the momentum residual and the
latent heat (apparent heat capacity) to the energy operator.  With
`latent_scheme = :implicit` (default) the capacity/source are evaluated at the
current iterate `theta` (an extra nonlinearity the Jacobian linearises);
`:lagged` freezes them at the start-of-step `theta_n`, so they are linear in the
iterate.  `:lagged` is first order in the latent coupling and is meant as a
diagnostic: the measured orders and the benchmark recommendation are recorded.
"""
@inline _is_unit_constraint(C::SparseMatrixCSC{Float64,Int}) =
    nnz(C) == size(C, 2)

function _semquad_step_residual_ctx(ss::SemStokes, qt::Quadtree, pr::Params,
                                    theta_nm1::Vector{Float64},
                                    theta_n::Vector{Float64},
                                    theta::Vector{Float64},
                                    ufull::Vector{Float64},
                                    pfull::Vector{Float64},
                                    make_eta::Function,
                                    leaves::Set{NTuple{3,Int}};
                                    dt::Float64, dt_prev::Float64,
                                    firststep::Bool,
                                    advection::Symbol=:galerkin,
                                    ev::Float64=0.0, ev_cmax::Float64=0.052,
                                    ev_alpha::Int=2, ev_timestep::Int=0,
                                    geo_spd_safety::Float64=0.0,
                                    phases::Vector{PhaseTransition}=PhaseTransition[],
                                    latent_scheme::Symbol=:implicit,
                                    chi::Union{Nothing,Vector{Float64}}=nothing,
                                    chi_n::Union{Nothing,Vector{Float64}}=nothing,
                                    chi_nm1::Union{Nothing,Vector{Float64}}=nothing,
                                    elastic_stress::Union{Nothing,NTuple{3,Vector{Float64}}}=nothing,
                                    comp_buoy::Union{Nothing,Function}=nothing,
                                    use_mg::Bool=false,
                                    mg_threads::Int=1)
    latent_scheme in (:implicit, :lagged) ||
        throw(ArgumentError("latent_scheme must be :implicit or :lagged"))
    sq = ss.su
    N = sq.N
    g = sq.geom
    z2 = (x, y) -> 0.0
    # `make_eta(theta, ufull, pfull[, chi])` returns `(eta_fun, deta_T_fun,
    # deta_eps_fun)` and optionally the Drucker-Prager pressure derivative as a
    # fourth entry `deta_dp_fun(x, y, edot, p)` and the
    # weakening derivative as a fifth `deta_dchi_fun(x, y, edot)` (§9.4).  A
    # `make_eta` that does not accept the strain-weakening field is called with
    # three arguments, so the historical contract still works.
    mk = applicable(make_eta, theta, ufull, pfull, chi) ?
         make_eta(theta, ufull, pfull, chi) : make_eta(theta, ufull, pfull)
    length(mk) >= 3 ||
        throw(ArgumentError("make_eta must return at least " *
                            "(eta_fun, deta_T_fun, deta_eps_fun)"))
    eta_fun = mk[1]; deta_T_fun = mk[2]; deta_eps_fun = mk[3]
    dp_fun = length(mk) >= 4 ? mk[4] : nothing
    dchi_fun = length(mk) >= 5 ? mk[5] : nothing
    # Buoyancy load with the density hook (G248) and optional mapped geometry /
    # compositional buoyancy: `CartesianBox` without `comp_buoy` keeps the
    # historical vertical closure verbatim (bitwise identical).
    th_at = (x, y) -> QuaST._semquad_eval_at(sq, theta, x, y, leaves)
    if g isa CartesianBox && comp_buoy === nothing
        fx_load = z2
        fz_load = if isempty(phases)
            theta_buoyancy_load(pr, th_at)
        else
            m = pr.rho_multiplier
            m === nothing ?
                ((x, y) -> begin
                     th = th_at(x, y)
                     pr.Ra * th + semquad_phase_buoyancy(pr, phases, y, th)
                 end) :
                ((x, y) -> begin
                     th = th_at(x, y)
                     pr.Ra * m(x, y) * th +
                         semquad_phase_buoyancy(pr, phases, y, th)
                 end)
        end
    else
        fx_load, fz_load = _semquad_buoyancy_load(pr, g, th_at, phases;
                                                  comp_buoy=comp_buoy)
    end
    geo_data = nothing
    kp_data = nothing
    if use_mg
        sys = solve_semquad_stokes_var(ss, qt, eta_fun, fx_load, fz_load,
                                       z2, z2;
                                       bc=pr.bc, linear=:mg,
                                       mg_operator=:matrixfree,
                                       mg_threads=mg_threads,
                                       deviatoric=pr.deviatoric,
                                       elastic_stress=elastic_stress,
                                       assemble_only=:mg)
        if deta_eps_fun !== nothing
            geo_data = semquad_kgeo_data(sys.mfop, ufull, deta_eps_fun;
                                         etav=sys.mfetav,
                                         geo_spd_safety=geo_spd_safety)
        end
        if dp_fun !== nothing
            kp_data = _semquad_kp_data(sys.mfop, ss.sp, ufull, pfull, dp_fun)
        end
    else
        sys = dp_fun === nothing ?
              solve_semquad_stokes_var(ss, qt, eta_fun, fx_load, fz_load,
                                       z2, z2;
                                       bc=pr.bc, linear=:direct,
                                       deviatoric=pr.deviatoric,
                                       elastic_stress=elastic_stress,
                                       assemble_only=true,
                                       geo_u=deta_eps_fun === nothing ? nothing : ufull,
                                       geo_coef=deta_eps_fun,
                                       geo_spd_safety=geo_spd_safety) :
              solve_semquad_stokes_var(ss, qt, eta_fun, fx_load, fz_load,
                                       z2, z2;
                                       bc=pr.bc, linear=:direct,
                                       deviatoric=pr.deviatoric,
                                       elastic_stress=elastic_stress,
                                       assemble_only=true,
                                       geo_u=deta_eps_fun === nothing ? nothing : ufull,
                                       geo_coef=deta_eps_fun,
                                       geo_spd_safety=geo_spd_safety,
                                       dp_u=ufull, dp_pfield=pfull, dp_coef=dp_fun)
    end
    latent_implicit = semquad_latent_active(pr, phases) &&
                      latent_scheme === :implicit
    parts = solve_semquad_energy(sq, qt, pr, theta_n, theta_nm1,
                                 ufull[1:N], ufull[(N + 1):(2N)], dt, dt_prev,
                                 firststep; advection=advection, ev=ev,
                                 ev_cmax=ev_cmax, ev_alpha=ev_alpha,
                                 ev_timestep=ev_timestep, eta_fun=eta_fun,
                                 phases=phases,
                                 latent_theta=latent_implicit ? theta : nothing,
                                 return_parts=true)
    nf = size(sys.Cu, 2)
    nfp = size(sys.Cp, 2)
    nt = size(parts.Cfree, 2)
    if use_mg
        # Matrix-free exact full-space residual (UPG-016): valid on arbitrary
        # hanging-node AMR and curved free-slip walls where Cu'*Cu != I.
        Ku_full = zeros(Float64, 2 * N)
        if sys.mfpar !== nothing
            _semquad_apply_K_raw_threaded!(Ku_full, sys.mfop, sys.mfetav,
                                           ufull, sys.mfpar)
        else
            _semquad_apply_K_raw!(Ku_full, sys.mfop, sys.mfetav,
                                  ufull, sys.mfwork)
        end
        Kred_true = nothing
        rS = sys.Cu' * (sys.fv .- Ku_full .+ sys.Bm' * pfull)
        rC = sys.Cp' * (sys.Bc * ufull)
    elseif g isa CartesianBox && _is_unit_constraint(sys.Cu) &&
           _is_unit_constraint(sys.Cp)
        # Historical unconstrained box direct path verbatim (bitwise pin).
        uhat = sys.Cu' * (ufull - sys.u0)
        phat = sys.Cp' * (pfull - sys.p0)
        Kred_true = sys.Kgeo === nothing ? sys.Kred : sys.Cu' * sys.K * sys.Cu
        rS = sys.fr - Kred_true * uhat - sys.Bt * phat
        rC = sys.gr - sys.Bs * uhat
    else
        # UPG-016 fix on direct constrained/mapped paths (AMR or curved walls).
        Kred_true = sys.Kgeo === nothing ? sys.Kred : sys.Cu' * sys.K * sys.Cu
        rS = sys.Cu' * (sys.fv .- sys.K * ufull .+ sys.Bm' * pfull)
        rC = sys.Cp' * (sys.Bc * ufull)
    end
    rE = parts.Cfree' * (parts.A * theta - parts.rhs)
    # `parts.Ar = Cfree' A_E Cfree` is exactly the `d r_E / d theta` block (the
    # mass term of `rhs` belongs to the start-of-step level, so it does not
    # depend on the iterate), and it also defines the Picard-equivalent change.
    FAr = lu(parts.Ar)
    # ---- strain weakening ---------------------------
    # `chi` is the current iterate of the weakening field, `chi_n`/`chi_nm1`
    # the two BDF2 levels (frozen during the step).  With `chi === nothing`
    # every line below is skipped and the system is exactly the 3-block one.
    weak = chi !== nothing
    partsW = nothing
    rW = nothing
    FArW = nothing
    Kchi_red = nothing
    wW = 0.0
    if weak
        (chi_n === nothing || chi_nm1 === nothing) &&
            throw(ArgumentError("the weakening residual needs the two " *
                                "start-of-step levels chi_n and chi_nm1"))
        partsW = solve_semquad_weakening(sq, ss.sp, qt, pr, chi_n, chi_nm1,
                                         theta, ufull[1:N],
                                         ufull[(N + 1):(2N)], pfull, dt,
                                         dt_prev, firststep;
                                         advection=advection, chi_src=chi,
                                         return_parts=true)
        rW = partsW.Cfree' * (partsW.A * chi - partsW.rhs)
        FArW = lu(partsW.Ar)
        wW = max(norm(partsW.Cfree' * partsW.rhs), 1.0e-30)
        if dchi_fun !== nothing
            Kchi = assemble_semquad_deta_chi(sq, qt, dchi_fun, ufull)
            Kchi_red = sys.Cu' * Kchi * partsW.Cfree
        end
    end
    return (sys=sys, parts=parts, eta_fun=eta_fun, deta_T_fun=deta_T_fun,
            deta_eps_fun=deta_eps_fun, dp_fun=dp_fun, dchi_fun=dchi_fun,
            geo_data=geo_data, kp_data=kp_data, use_mg=use_mg,
            nf=nf, nfp=nfp, nt=nt, FAr=FAr,
            Kred_true=Kred_true, rS=rS, rC=rC, rE=rE, qt=qt,
            phases=phases, theta_n=theta_n, theta_nm1=theta_nm1,
            latent_implicit=latent_implicit,
            weak=weak, chi=chi, partsW=partsW, rW=rW, FArW=FArW,
            Kchi_red=Kchi_red, wW=wW,
            nw=weak ? size(partsW.Cfree, 2) : 0)
end

"""
    _semquad_step_change(ctx, theta)

The driver's own convergence measure for one step,
`||theta_new - theta|| / max(||theta_new||, 1e-30)` with
`theta_new = A_E^{-1}(rhs)` — identical to the quantity the Picard loop tests
against `pic_tol`, and evaluated from the stored residual so that the Newton and
Picard iteration counts are compared on the same scale.  With a weakening field
the change is the maximum of the temperature and `chi` updates and the residual
gains the `r_W` block.  Returns `(change, scaled_residual)`.
"""
function _semquad_step_change(ctx, theta::Vector{Float64}, wS::Float64,
                              wC::Float64, wE::Float64)
    rEfull = ctx.parts.A * theta - ctx.parts.rhs
    dth = -ctx.parts.Cfree * (ctx.FAr \ (ctx.parts.Cfree' * rEfull))
    change = norm(dth) / max(norm(theta + dth), 1.0e-30)
    res = sqrt((norm(ctx.rS) / max(wS, 1.0e-30))^2 +
               (norm(ctx.rC) / max(wC, 1.0e-30))^2 +
               (norm(ctx.rE) / max(wE, 1.0e-30))^2)
    if ctx.weak
        rWfull = ctx.partsW.A * ctx.chi - ctx.partsW.rhs
        dchi = -ctx.partsW.Cfree *
               (ctx.FArW \ (ctx.partsW.Cfree' * rWfull))
        change = max(change,
                     norm(dchi) / max(norm(ctx.chi + dchi), 1.0e-30))
        res = sqrt(res^2 + (norm(ctx.rW) / max(ctx.wW, 1.0e-30))^2)
    end
    return change, res
end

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
    _semquad_step_phase_tangent_mass(sq, qt, pr, phases, theta)

Weighted mass matrix `int Ra (1 - sum_phase B dGamma/dT) phi_i phi_j` of the
phase-buoyancy derivative in `theta` (`semquad_phase_buoyancy`'s anomaly term
moves the transition with the temperature).  `nothing` for an empty phase list.
"""
function _semquad_step_phase_tangent_mass(sq::SemQuad, qt::Quadtree, pr::Params,
                                          phases::Vector{PhaseTransition},
                                          theta::Vector{Float64})
    isempty(phases) && return nothing
    leaves = Set(qt.leaves)
    g = sq.geom
    m = pr.rho_multiplier
    if g isa CartesianBox
        wfun = (x, y) -> begin
            T = semquad_base_T(pr, y) +
                QuaST._semquad_eval_at(sq, theta, x, y, leaves)
            s = m === nothing ? 1.0 : m(x, y)
            for pt in phases
                s -= pt.B * phase_dgamma_dT(pt, y, T)
            end
            pr.Ra * s
        end
        return assemble_semquad_pressure_mass(sq; weight=wfun)
    end
    wfun_x = (x, y) -> begin
        h = height(g, x, y)
        T = semquad_base_T(pr, g, x, y) +
            QuaST._semquad_eval_at(sq, theta, x, y, leaves)
        s = m === nothing ? 1.0 : m(x, y)
        for pt in phases
            s -= pt.B * phase_dgamma_dT(pt, h, T)
        end
        pr.Ra * s * grad_height(g, x, y)[1]
    end
    wfun_z = (x, y) -> begin
        h = height(g, x, y)
        T = semquad_base_T(pr, g, x, y) +
            QuaST._semquad_eval_at(sq, theta, x, y, leaves)
        s = m === nothing ? 1.0 : m(x, y)
        for pt in phases
            s -= pt.B * phase_dgamma_dT(pt, h, T)
        end
        pr.Ra * s * grad_height(g, x, y)[2]
    end
    return (assemble_semquad_pressure_mass(sq; weight=wfun_x),
            assemble_semquad_pressure_mass(sq; weight=wfun_z))
end

function _semquad_mapped_buoyancy_masses(sq::SemQuad, pr::Params)
    g = sq.geom
    m = pr.rho_multiplier
    wx = m === nothing ?
         ((x, y) -> grad_height(g, x, y)[1]) :
         ((x, y) -> m(x, y) * grad_height(g, x, y)[1])
    wz = m === nothing ?
         ((x, y) -> grad_height(g, x, y)[2]) :
         ((x, y) -> m(x, y) * grad_height(g, x, y)[2])
    return (assemble_semquad_pressure_mass(sq; weight=wx),
            assemble_semquad_pressure_mass(sq; weight=wz))
end

"""
    semquad_step_jvp(ctx, theta, ufull, x, Mv; advection, ev, ...)

Analytic Jacobian-vector product of the per-step residual at the state that
produced `ctx` (`x = [xu; xp; xth]` in the reduced unknowns).  Exposed so that
the finite-difference check of the gate (`t_g193`) exercises exactly the matrix
the Newton uses.

The blocks are
`d r_S/d(u,p,theta) = (-Kred-Kgeo)*xu - Bt*xp + Cu'(Ra(1 - sum B Gamma_T) Mv dtheta - K(deta_T)u)`
(the weighted `Mv` includes the phase-buoyancy derivative when `phases` is
non-empty), `d r_C = -Bs*xu`,
`d r_E = Cfree'(C(du)theta - F(du)) + Cfree' A_E dtheta + Cfree'(latent tangent)`.

The latent tangent (`latent_implicit`) is the directional derivative of the
apparent-heat-capacity operator and the `-L Gamma_z u_z` source in the
temperature direction: see `assemble_semquad_energy_latent_jvp`.  `Mv_phase` may
be supplied by the caller (the Newton builds it once per iteration); otherwise
it is assembled here from `theta` and `ctx.phases`.
"""
function semquad_step_jvp(ctx, theta::Vector{Float64}, ufull::Vector{Float64},
                          x::Vector{Float64}, Mv; N::Int,
                          sq::SemQuad, q::Int, pr::Params,
                          advection::Symbol=:galerkin, ev::Float64=0.0,
                          ev_cmax::Float64=0.052, ev_alpha::Int=2,
                          ev_timestep::Int=0,
                          Kred::Union{Nothing,Any}=nothing,
                          applyKtan::Union{Nothing,Function}=nothing,
                          applyKp::Union{Nothing,Function}=nothing,
                          Mv_x::Union{Nothing,Any}=nothing,
                          Mv_phase::Union{Nothing,Any}=nothing,
                          latent_tangent::Bool=true)
    nf, nfp = ctx.nf, ctx.nfp
    Cu, Cp, Cfree = ctx.sys.Cu, ctx.sys.Cp, ctx.parts.Cfree
    Kred_jac = Kred === nothing ? ctx.sys.Kred : Kred
    # Drucker-Prager: the momentum residual depends on p through the yield
    # stress, so `d r_S/dp = -(Bt + Kp_red)`.  Without a plastic branch
    # `Kp_red === nothing` and the expression is the historical `Bt`.
    Bt_jac = (applyKp !== nothing || ctx.sys.Kp_red === nothing) ? ctx.sys.Bt :
             ctx.sys.Bt + ctx.sys.Kp_red
    xu = x[1:nf]
    xp = x[(nf + 1):(nf + nfp)]
    xth = x[(nf + nfp + 1):(nf + nfp + ctx.nt)]
    dth = Cfree * xth
    du = Cu * xu
    g = sq.geom
    if isempty(ctx.phases)
        if g isa CartesianBox
            dfull = vcat(zeros(Float64, N), pr.Ra * (Mv * dth))
        else
            mx, mz = Mv_x === nothing ? _semquad_mapped_buoyancy_masses(sq, pr) :
                     (Mv_x, Mv)
            dfull = vcat(pr.Ra * (mx * dth), pr.Ra * (mz * dth))
        end
    else
        # d(f_z)/d(theta) = Ra (1 - sum B Gamma_T): the phase anomaly moves the
        # transition with T.  This is the *weighted* mass matrix of the same
        # `Mv` the constant-buoyancy tangent uses.
        wph = Mv_phase === nothing ?
              _semquad_step_phase_tangent_mass(sq, ctx.qt, pr, ctx.phases,
                                               theta) : Mv_phase
        if g isa CartesianBox
            dfull = vcat(zeros(Float64, N), wph * dth)
        else
            dfull = vcat(wph[1] * dth, wph[2] * dth)
        end
    end
    dKu = _semquad_jvp_ku(sq, q, pr, theta, dth, ufull;
                          deta_T_fun=ctx.deta_T_fun)
    Kxu = if applyKtan !== nothing
        tmp = Vector{Float64}(undef, nf)
        applyKtan(tmp, xu)
        tmp
    else
        Kred_jac * xu
    end
    Btxp = Bt_jac * xp
    if applyKp !== nothing
        kpx = Vector{Float64}(undef, nf)
        applyKp(kpx, xp)
        Btxp .+= kpx
    end
    yS = Cu' * (dfull - dKu) - Kxu - Btxp
    yC = -ctx.sys.Bs * xu
    _, _, Cd, Fdu = assemble_semquad_energy(
        sq, ctx.qt, pr, du[1:N], du[(N + 1):(2N)];
        advection=advection, theta=theta, ev=ev, ev_cmax=ev_cmax,
        ev_alpha=ev_alpha, ev_timestep=ev_timestep,
        ev_field=ctx.parts.ev_field, phases=ctx.phases)
    # UPG-022: on curved/affine mapped geometries with H != 0 (or refstate),
    # `_mapped_base_curvature` adds a `du`-independent constant offset into `Fdu`
    # that breaks Krylov linearity (`F(0) != 0`); subtract `F(0)` to isolate the
    # exact linear directional derivative `dF/du * du`.
    if !(sq.geom isa CartesianBox) && (pr.H != 0.0 || pr.refstate !== nothing)
        z0 = zeros(Float64, N)
        _, _, _, F0 = assemble_semquad_energy(
            sq, ctx.qt, pr, z0, z0;
            advection=advection, theta=theta, ev=ev, ev_cmax=ev_cmax,
            ev_alpha=ev_alpha, ev_timestep=ev_timestep,
            ev_field=ctx.parts.ev_field, phases=ctx.phases)
        Fdu = Fdu .- F0
    end
    yE = Cfree' * (Cd * theta - Fdu) + Cfree' * (ctx.parts.A * dth)
    if ctx.latent_implicit && latent_tangent
        Md, Cdl, Fdl = assemble_semquad_energy_latent_jvp(
            sq, ctx.qt, pr, ctx.phases, dth, theta, ufull[1:N],
            ufull[(N + 1):(2N)]; advection=advection)
        ca, cb, cc = ctx.parts.ca, ctx.parts.cb, ctx.parts.cc
        yE = yE .+ Cfree' * (ca * (Md * theta) -
                             cb * (Md * ctx.theta_n) +
                             cc * (Md * ctx.theta_nm1) +
                             Cdl * theta - Fdl)
    end
    if ctx.weak
        # Strain weakening: the chi block is appended
        # after [u; p; theta].  `d r_S/d chi = -Cu' Kchi Cfree_W` is exact;
        # `d r_W/d chi = Cfree_W' A chi` is exact; `d r_W/du` is the advection
        # of chi by the velocity perturbation (the yielding indicator of the
        # source is lagged, which is the only inexact term).
        nw = ctx.nw
        xw = x[(nf + nfp + ctx.nt + 1):end]
        dchi = ctx.partsW.Cfree * xw
        ctx.Kchi_red === nothing || (yS = yS .- ctx.Kchi_red * xw)
        yW = ctx.partsW.Cfree' * (ctx.partsW.A * dchi) +
             semquad_weakening_jvp(ctx.partsW, sq, ctx.qt, pr, du[1:N],
                                   du[(N + 1):(2N)], ctx.chi;
                                   advection=advection)
        return vcat(yS, yC, yE, yW)
    end
    return vcat(yS, yC, yE)
end

"""
    semquad_step_residual(ctx, theta)

The full per-step residual `[rS; rC; rE]` of the state that produced `ctx`
(pure function of the state, exposed for the finite-difference check).
"""
semquad_step_residual(ctx, theta::Vector{Float64}) = vcat(ctx.rS, ctx.rC, ctx.rE)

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
supported.  Returns `(theta, ux, uz, pv, chi, converged, iters, history,
change, res, alpha, ev_field)`; the driver falls back to Picard when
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
                             elastic_stress::Union{Nothing,NTuple{3,Vector{Float64}}}=nothing,
                             comp_buoy::Union{Nothing,Function}=nothing,
                             linear::Symbol=:direct,
                             mg_threads::Int=1,
                             mg_vel_solver::Symbol=:vcycle,
                             mg_smoothing::Symbol=:auto,
                             mg_omega::Union{Nothing,Float64}=nothing,
                             mg_pressure_eta_tol::Float64=SEMQUAD_PRESSURE_DEFAULT_ETA_TOL,
                             mg_tol::Float64=1.0e-8,
                             verbose::Bool=false)
    linear in (:direct, :mg, :auto) ||
        throw(ArgumentError("semquad_step_newton supports linear=:direct, :mg " *
                            "or :auto (got linear=:$linear)"))
    if any(w -> w !== :same, pr.wall_bc) || any(!isnothing, pr.wall_u) ||
       any(!isnothing, pr.wall_un) || any(!isnothing, pr.wall_t) ||
       any(!isnothing, pr.wall_tn)
        throw(ArgumentError("semquad_step_newton does not support non-default " *
                            "per-wall velocity/traction fields (wall_bc, " *
                            "wall_u, wall_un, wall_t, wall_tn)"))
    end
    sq = ss.su
    N = sq.N
    g = sq.geom
    leaves = Set(qt.leaves)
    saddle_dofs = 2 * N + ss.sp.N
    use_mg = if linear === :mg
        true
    elseif linear === :auto
        ch = current_context().last_auto_choice[]
        if (ch.choice === :mg || ch.choice === :direct) &&
           ch.saddle_dofs == saddle_dofs
            ch.choice === :mg
        else
            uf0 = vcat(ux, uz)
            mk0 = applicable(make_eta, theta_n, uf0, pv, chi) ?
                  make_eta(theta_n, uf0, pv, chi) :
                  make_eta(theta_n, uf0, pv)
            semquad_choose_linear(saddle_dofs,
                                  semquad_eta_contrast(sq, mk0[1])) === :mg
        end
    else
        false
    end
    mg_nt = linear === :auto && mg_threads == 1 ? semquad_auto_mg_threads() : mg_threads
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
    ctx(th, uf, pf, cv) = _semquad_step_residual_ctx(
        ss, qt, pr, theta_nm1, theta_n, th, uf, pf, make_eta, leaves; dt=dt,
        dt_prev=dt_prev, firststep=firststep, advection=advection, ev=ev,
        ev_cmax=ev_cmax, ev_alpha=ev_alpha, ev_timestep=ev_timestep,
        geo_spd_safety=geo_spd_safety, phases=phases,
        latent_scheme=latent_scheme, chi=cv, chi_n=chi_n, chi_nm1=chi_nm1,
        elastic_stress=elastic_stress, comp_buoy=comp_buoy,
        use_mg=use_mg, mg_threads=mg_nt)
    c = ctx(theta, ufull, pfull, chi_v)
    # Project the initial iterate(s) onto the conforming affine subspace
    # `u0 + range(Cfree)` (UPG-020).  On uniform meshes with conforming ICs
    # (and on all steps after step 0) `theta_proj == theta` identically (0 extra
    # work); on pre-refined AMR meshes where an analytical IC was sampled
    # pointwise at hanging nodes, Newton updates `theta + alpha * Cfree * dth`
    # preserve the affine coset and would otherwise trap the non-conforming
    # hanging-node jump permanently, shifting the fixed point away from
    # `solve_semquad_energy`.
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
    proj_changed && (c = ctx(theta, ufull, pfull, chi_v))
    wS = max(norm(c.sys.fr), 1.0e-30)
    wC = max(norm(c.sys.Bs) * norm(c.sys.Cu' * ufull), 1.0e-30)
    wE = max(norm(c.parts.Cfree' * c.parts.rhs), 1.0e-30)
    chg, res = _semquad_step_change(c, theta, wS, wC, wE)
    hist = Float64[chg]
    converged = (chg <= tol) && (res <= tol)
    verbose && @printf("  step-newton  0: change=%.3e res=%.3e (rS=%.2e rC=%.2e rE=%.2e)\n", chg, res, norm(c.rS) / wS, norm(c.rC) / wC, norm(c.rE) / wE)
    it = 0
    alpha_last = 1.0
    # Eisenstat-Walker Choice 2 forcing term for inexact matrix-free Newton-MG
    ew_eta = 1.0e-2
    eta_min = min(1.0e-8, 0.1 * tol)
    while !converged && it < maxit
        it += 1
        nf, nfp, nt = c.nf, c.nfp, c.nt
        nw = c.nw
        Cu, Cp, Cfree = c.sys.Cu, c.sys.Cp, c.parts.Cfree
        Bt = c.sys.Bt
        Bs = c.sys.Bs
        bS0 = vcat(c.rS, c.rC)
        # weakening row of a velocity direction: the advection of chi by `du`
        weak_coupling(du) = c.weak ?
            semquad_weakening_jvp(c.partsW, sq, qt, pr, du[1:N],
                                  du[(N + 1):(2N)], c.chi;
                                  advection=advection) :
            zeros(Float64, nw)
        # UPG-022: precompute the du=0 mapped base-curvature offset once per
        # Newton iteration when H != 0 on curved/affine maps so `F(du) - F(0)`
        # is strictly linear in `du`.
        F0_du = if !(g isa CartesianBox) && (pr.H != 0.0 || pr.refstate !== nothing)
            z0 = zeros(Float64, N)
            assemble_semquad_energy(
                sq, qt, pr, z0, z0;
                advection=advection, theta=theta, ev=ev, ev_cmax=ev_cmax,
                ev_alpha=ev_alpha, ev_timestep=ev_timestep,
                ev_field=c.parts.ev_field, phases=phases)[4]
        else
            nothing
        end
        # energy row of a velocity direction: one energy assembly, no Stokes solve
        energy_coupling(du) = begin
            _, _, Cd, Fdu = assemble_semquad_energy(
                sq, qt, pr, du[1:N], du[(N + 1):(2N)];
                advection=advection, theta=theta, ev=ev, ev_cmax=ev_cmax,
                ev_alpha=ev_alpha, ev_timestep=ev_timestep,
                ev_field=c.parts.ev_field, phases=phases)
            F0_du === nothing || (Fdu = Fdu .- F0_du)
            Cfree' * (Cd * theta - Fdu)
        end
        # The phase-buoyancy tangent is independent of the Kgeo continuation, so
        # build it once per Newton iteration instead of once per Krylov vector.
        Mv_phase = _semquad_step_phase_tangent_mass(sq, qt, pr, phases, theta)
        rhsN = c.weak ? -vcat(c.rS, c.rC, c.rE, c.rW) : -vcat(c.rS, c.rC, c.rE)
        # On the matrix-free MG path, build the SPD Picard multigrid hierarchy
        # and pressure Schur preconditioner ONCE per Newton iteration, outside
        # the Kgeo damping loop (Fraters et al. 2019).
        mg_hier = nothing
        Fp_mg = nothing
        pscale_mg = 1.0
        inner_sad_work = nothing
        outer_fgmres_work = nothing
        applyKp_fn = nothing
        if use_mg
            mg_hier = make_semquad_mg(ss, qt, ss.p, pr.bc, pr.deviatoric,
                                      c.eta_fun, nothing;
                                      wall_bc=pr.wall_bc,
                                      smoother=:jacobi,
                                      coarse_operator=:rediscretize,
                                      operator=:matrixfree,
                                      smoothing=mg_smoothing,
                                      omega=mg_omega,
                                      mg_threads=mg_nt,
                                      fine_Cu=Cu,
                                      fine_free=c.sys.free,
                                      fine_mfop=c.sys.mfop,
                                      fine_mfeta=c.sys.mfetav)
            Fp_mg, pscale_mg = semquad_mg_pressure_precond(
                ss, Cu, Cp, Bs, Bt, nothing, c.eta_fun;
                key=_saddle_key(qt, g, ss.p, pr.bc, nf, nfp),
                eta_tol=mg_pressure_eta_tol,
                bfbt_d=:exact,
                nthreads=_semquad_mg_thread_count(mg_nt),
                applyK=c.sys.mfapplyK)
            inner_sad_work = FGMRESWork(nf + nfp, min(40, 80))
            outer_fgmres_work = FGMRESWork(nf + nfp + nt + nw, min(restart, krylov))
            if c.kp_data !== nothing && c.kp_data.has_kp
                kpd = c.kp_data
                op_kp = c.sys.mfop
                applyKp_fn = (out_u, vp) -> _semquad_apply_Kp_red!(
                    out_u, op_kp, Cu, Cp, kpd, vp; zero_out=true)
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
        alpha = 1.0
        rel = NaN
        nit = 0
        s_last = 0.0
        s_list = (use_mg ? (c.geo_data !== nothing && c.geo_data.has_geo) :
                  (c.sys.Kgeo !== nothing)) ? (1.0, 0.5, 0.25, 0.1, 0.0) : (0.0,)
        for s in s_list
            if use_mg
                op_mf = c.sys.mfop
                etav_mf = c.sys.mfetav
                work_mf = c.sys.mfwork
                par_mf = c.sys.mfpar
                geo_mf = c.geo_data
                s_val = s
                applyK_tan = (out_u, vu) -> semquad_apply_Ktan_red!(
                    out_u, op_mf, Cu, etav_mf, geo_mf, vu, work_mf;
                    scale=s_val, par=par_mf)
                jac = x -> semquad_step_jvp(c, theta, ufull, x, Mv; N=N, sq=sq,
                                            q=ss.q, pr=pr, advection=advection,
                                            ev=ev, ev_cmax=ev_cmax,
                                            ev_alpha=ev_alpha,
                                            ev_timestep=ev_timestep,
                                            applyKtan=applyK_tan,
                                            applyKp=applyKp_fn,
                                            Mv_x=Mv_x,
                                            Mv_phase=Mv_phase)
                ew_tol = clamp(ew_eta, eta_min, 0.1)
                inner_tol = clamp(0.25 * ew_tol, 1.0e-6, 5.0e-2)
                precond = b -> begin
                    z = zeros(Float64, nf + nfp + nt + nw)
                    rhs_sad = vcat(-b[1:nf], -b[(nf + 1):(nf + nfp)])
                    sol, _, _, _ = semquad_mg_saddle_solve(
                        nothing, Bs, Bt, Fp_mg, pscale_mg, rhs_sad, mg_hier;
                        tol=inner_tol, maxit=80, restart=40,
                        vel_solver=mg_vel_solver, vel_tol=1.0e-2, vel_maxit=10,
                        applyK=applyK_tan,
                        precond_applyK=c.sys.mfapplyK,
                        applyKp=applyKp_fn,
                        work=inner_sad_work,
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
                Kred_s = (s == 1.0 || c.sys.Kgeo === nothing) ? c.sys.Kred :
                         c.sys.Cu' * (c.sys.K + s * c.sys.Kgeo) * c.sys.Cu
                solver = _semquad_step_saddle(Kred_s, Bt, Bs; b=bS0,
                                              Kp=c.sys.Kp_red,
                                              verbose=verbose, it=it)
                jac = x -> semquad_step_jvp(c, theta, ufull, x, Mv; N=N, sq=sq,
                                            q=ss.q, pr=pr, advection=advection,
                                            ev=ev, ev_cmax=ev_cmax,
                                            ev_alpha=ev_alpha,
                                            ev_timestep=ev_timestep, Kred=Kred_s,
                                            Mv_x=Mv_x,
                                            Mv_phase=Mv_phase)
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
            for _ in 1:ls_halvings
                th1 = theta .+ alpha .* (Cfree * dx[(nf + nfp + 1):(nf + nfp + nt)])
                uf1 = ufull .+ alpha .* (Cu * dx[1:nf])
                pf1 = pfull .+ alpha .* (Cp * dx[(nf + 1):(nf + nfp)])
                cw1 = c.weak ?
                      chi_v .+ alpha .* (c.partsW.Cfree *
                                         dx[(nf + nfp + nt + 1):end]) :
                      nothing
                c1 = ctx(th1, uf1, pf1, cw1)
                chg1, res1 = _semquad_step_change(c1, th1, wS, wC, wE)
                if res1 < (1.0 - 1.0e-4 * alpha) * res
                    th_t, uf_t, pf_t = th1, uf1, pf1
                    cw_t = cw1
                    c_t, chg_t, res_t = c1, chg1, res1
                    accepted = true
                    s_last = s
                    break
                end
                alpha *= 0.5
            end
            accepted && break
        end
        if !accepted
            verbose && @printf("  step-newton %2d: line search failed (res=%.3e, gmres rel=%.1e)\n", it, res, rel)
            break
        end
        res_prev = res
        theta, ufull, pfull, chi_v = th_t, uf_t, pf_t, cw_t
        c, chg, res = c_t, chg_t, res_t
        alpha_last = alpha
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
        verbose && @printf("  step-newton %2d: change=%.3e res=%.3e (rS=%.2e rC=%.2e rE=%.2e) alpha=%.2g kgeo=%.2g gmres=%d rel=%.1e\n", it, chg, res, norm(c.rS) / wS, norm(c.rC) / wC, norm(c.rE) / wE, alpha, s_last, nit, rel)
    end
    if c.sys.gauge === :rotation
        _semquad_project_rotation!(ufull, g, sq)
    end
    return (theta=theta, ux=ufull[1:N], uz=ufull[(N + 1):(2N)], pv=pfull,
            chi=chi_v,
            converged=converged, iters=it, history=hist, change=chg, res=res,
            alpha=alpha_last, ev_field=c.parts.ev_field)
end
