"""
    solve_semquad_adjoint_steady(ss, qt, pr, theta, ux, uz, pv, make_eta,
                                 dPhi_du, dPhi_dp, dPhi_dtheta;
                                 theta_n=theta, theta_nm1=theta,
                                 dt=1.0e30, dt_prev=dt, firststep=true,
                                 tol=1.0e-10, krylov=80, restart=30,
                                 phases=PhaseTransition[],
                                 comp_buoy=nothing, make_buoy=nothing,
                                 rho_cp_fun=nothing, alpha_rho_fun=nothing,
                                 K_extra=nothing, heating_scale=1.0)
        -> NamedTuple{(:lambda, :lu, :lp, :lth, :lambda_u, :lambda_p,
                       :lambda_theta, :rel, :iters, :ctx)}

Solve the discrete coupled adjoint linear system `J' * lambda = dPhi_dx` at
state `(theta, ux, uz, pv)` using upper block-triangular preconditioned GMRES
(mirroring [`semquad_step_newton`](@ref)'s lower block-triangular preconditioner).

`dPhi_du` (length `2 * sq.N`), `dPhi_dp` (length `ss.sp.N`), and `dPhi_dtheta`
(length `sq.N`) are the partial derivatives of the scalar objective `Phi` w.r.t.
the full nodal fields `(u, p, theta)`; they are automatically restricted to the
conforming reduced space via `(Cu', Cp', Cfree')`.  Pass a large `dt` (default
`1e30`) for steady-state solves or the exact time-step `(dt, dt_prev, firststep,
theta_n, theta_nm1)` for single-step adjoints.
"""
function solve_semquad_adjoint_steady(ss::SemStokes, qt::Quadtree, pr::Params,
                                      theta::Vector{Float64},
                                      ux::Vector{Float64}, uz::Vector{Float64},
                                      pv::Vector{Float64},
                                      make_eta::Function,
                                      dPhi_du::Vector{Float64},
                                      dPhi_dp::Vector{Float64},
                                      dPhi_dtheta::Vector{Float64};
                                      theta_n::Vector{Float64}=theta,
                                      theta_nm1::Vector{Float64}=theta,
                                      dt::Float64=1.0e30,
                                      dt_prev::Float64=dt,
                                      firststep::Bool=true,
                                      tol::Float64=1.0e-10,
                                      krylov::Int=80, restart::Int=30,
                                      phases::Vector{PhaseTransition}=PhaseTransition[],
                                      comp_buoy::Union{Nothing,Function}=nothing,
                                      make_buoy::Union{Nothing,Function}=nothing,
                                      rho_cp_fun::Union{Nothing,Function}=nothing,
                                      alpha_rho_fun::Union{Nothing,Function}=nothing,
                                      K_extra::Union{Nothing,SparseMatrixCSC{Float64,Int}}=nothing,
                                      heating_scale::Float64=1.0)
    sq = ss.su
    N = sq.N
    g = sq.geom
    length(dPhi_du) == 2 * N || throw(ArgumentError("dPhi_du must have length 2*N = $(2*N)"))
    length(dPhi_dp) == ss.sp.N || throw(ArgumentError("dPhi_dp must have length sp.N = $(ss.sp.N)"))
    length(dPhi_dtheta) == N || throw(ArgumentError("dPhi_dtheta must have length N = $N"))

    leaves = Set(qt.leaves)
    ufull = vcat(ux, uz)
    ctx = _semquad_step_residual_ctx(
        ss, qt, pr, theta_nm1, theta_n, theta, ufull, pv, make_eta, leaves;
        dt=dt, dt_prev=dt_prev, firststep=firststep,
        phases=phases, latent_scheme=:lagged,
        comp_buoy=comp_buoy, make_buoy=make_buoy,
        rho_cp_fun=rho_cp_fun, alpha_rho_fun=alpha_rho_fun,
        K_extra=K_extra, heating_scale=heating_scale, use_mg=false)
    return _solve_adjoint_from_ctx(ctx, ss, qt, pr, theta, ufull,
                                   dPhi_du, dPhi_dp, dPhi_dtheta;
                                   tol=tol, krylov=krylov, restart=restart,
                                   rho_cp_fun=rho_cp_fun,
                                   alpha_rho_fun=alpha_rho_fun)
end

function _solve_adjoint_from_ctx(ctx, ss::SemStokes, qt::Quadtree, pr::Params,
                                 theta::Vector{Float64}, ufull::Vector{Float64},
                                 dPhi_du::Vector{Float64},
                                 dPhi_dp::Vector{Float64},
                                 dPhi_dtheta::Vector{Float64};
                                 tol::Float64=1.0e-10,
                                 krylov::Int=80, restart::Int=30,
                                 rho_cp_fun::Union{Nothing,Function}=nothing,
                                 alpha_rho_fun::Union{Nothing,Function}=nothing)
    sq = ss.su
    N = sq.N
    g = sq.geom
    nf, nfp, nt = ctx.nf, ctx.nfp, ctx.nt
    Cu, Cp, Cfree = ctx.sys.Cu, ctx.sys.Cp, ctx.parts.Cfree

    rhs_u = Cu' * dPhi_du
    rhs_p = Cp' * dPhi_dp
    rhs_th = Cfree' * dPhi_dtheta
    rhs = vcat(rhs_u, rhs_p, rhs_th)

    if norm(rhs) == 0.0
        lam = zeros(Float64, nf + nfp + nt)
        return (lambda=lam, lu=zeros(Float64, nf), lp=zeros(Float64, nfp),
                lth=zeros(Float64, nt),
                lambda_u=zeros(Float64, 2 * N),
                lambda_p=zeros(Float64, ss.sp.N),
                lambda_theta=zeros(Float64, N),
                rel=0.0, iters=0, ctx=ctx)
    end

    if g isa CartesianBox
        Mv_x = nothing
        Mv = buoyancy_mass_matrix(sq, pr)
    else
        Mv_x, Mv = _semquad_mapped_buoyancy_masses(sq, pr)
    end
    Mv_phase = _semquad_step_phase_tangent_mass(sq, qt, pr, ctx.phases, theta)
    Mv_buoy = ctx.dbuoy_dth_fn === nothing ? nothing :
              _semquad_step_buoy_tangent_mass(sq, ctx.dbuoy_dth_fn)

    # Transpose saddle LU `[Kred' Bs'; (Bt+Kp)' 0]` and transpose energy LU `Ar'`
    Bt_jac = ctx.sys.Kp_red === nothing ? ctx.sys.Bt : (ctx.sys.Bt + ctx.sys.Kp_red)
    ST = [transpose(ctx.sys.Kred) transpose(ctx.sys.Bs);
          transpose(Bt_jac) spzeros(Float64, nfp, nfp)]
    dmax = maximum(abs, diag(ST)) + 1.0
    ST_lu = lu(ST + (1.0e-12 * dmax) * I)
    FArT = lu(SparseMatrixCSC{Float64,Int}(transpose(ctx.parts.Ar)))

    jtvp = x -> semquad_adjoint_jtvp(ctx, theta, ufull, x, Mv;
                                     N=N, sq=sq, q=ss.q, pr=pr,
                                     Mv_x=Mv_x, Mv_phase=Mv_phase, Mv_buoy=Mv_buoy,
                                     rho_cp_fun=rho_cp_fun,
                                     alpha_rho_fun=alpha_rho_fun)
    # Upper block-triangular preconditioner:
    #   1) solve Ar' * z_th = b_th
    #   2) solve -S' * [z_u; z_p] = [b_u - (d r_E / du)' z_th; b_p]
    precond = b -> begin
        z = zeros(Float64, nf + nfp + nt)
        zth = FArT \ b[(nf + nfp + 1):end]
        z[(nf + nfp + 1):end] = zth
        gu_E, _, gp_diss = _semquad_adj_energy_u_T(
            sq, pr, theta, ctx.theta_n, ufull, Cfree * zth;
            eta_fun=ctx.eta_fun, deta_T_fun=ctx.deta_T_fun,
            deta_eps_fun=ctx.deta_eps_fun,
            dp_fun=ctx.dp_fun,
            pfull=hasproperty(ctx, :pfull) ? ctx.pfull : nothing,
            sp=hasproperty(ctx, :sp) ? ctx.sp : nothing,
            phases=ctx.phases, latent_implicit=ctx.latent_implicit,
            rho_cp_fun=rho_cp_fun, alpha_rho_fun=alpha_rho_fun)
        rhs_p_adj = gp_diss === nothing ? -b[(nf + 1):(nf + nfp)] :
                    -(b[(nf + 1):(nf + nfp)] .- Cp' * gp_diss)
        rhs_sad = vcat(-(b[1:nf] .- Cu' * gu_E), rhs_p_adj)
        sol_s = ST_lu \ rhs_sad
        z[1:nf] = sol_s[1:nf]
        z[(nf + 1):(nf + nfp)] = sol_s[(nf + 1):end]
        return z
    end

    lam, rel, nit = gmres_restarted(jtvp, rhs; precond=precond,
                                    tol=tol, maxit=krylov, restart=restart)
    lu_v = lam[1:nf]
    lp_v = lam[(nf + 1):(nf + nfp)]
    lth_v = lam[(nf + nfp + 1):end]
    return (lambda=lam, lu=lu_v, lp=lp_v, lth=lth_v,
            lambda_u=Cu * lu_v, lambda_p=Cp * lp_v, lambda_theta=Cfree * lth_v,
            rel=rel, iters=nit, ctx=ctx)
end

"""
    solve_semquad_adjoint_transient(ss, qt, pr, theta0, trajectory, make_eta,
                                    dPhi_du_list, dPhi_dp_list, dPhi_dtheta_list;
                                    tol=1.0e-10, krylov=80, restart=30,
                                    phases=PhaseTransition[],
                                    comp_buoy=nothing, make_buoy=nothing,
                                    rho_cp_fun=nothing, alpha_rho_fun=nothing,
                                    K_extra=nothing)
        -> NamedTuple{(:adjoints, :grad_theta0, :max_rel)}

Reverse-mode checkpointed discrete adjoint solver over a forward transient
trajectory `trajectory = [(theta=..., ux=..., uz=..., pv=..., dt=...), ...]`
of length `Nsteps` (step 1 uses Backward Euler from `theta0`; steps `n >= 2`
use BDF2 with `(dt_n, dt_{n-1})`, matching `semquad_step_newton`).

Returns:
- `adjoints`: `Vector` of length `Nsteps` containing each step's adjoint solve
  result (`lambda_u`, `lambda_p`, `lambda_theta`, `ctx`, `rel`, `iters`).
- `grad_theta0`: exact discrete gradient `dPhi / d(theta0)` (length `sq.N`)
  accounting for both the Backward Euler term at step 1 and the BDF2 `theta_nm1`
  term at step 2.
- `max_rel`: maximum relative GMRES residual across all reverse steps.

Note: lagged-`theta_n` energy-operator coefficients (`heating_adiabatic`,
`rho_cp`, `rho_heating`, `T`-dependent `k_fun`, or lagged phase latent heat)
are treated as frozen per step in the reverse sweep (exact for constant-property
Boussinesq convection and temperature-/strain-rate-dependent viscosity).
"""
function solve_semquad_adjoint_transient(ss::SemStokes, qt::Quadtree, pr::Params,
                                         theta0::Vector{Float64},
                                         trajectory::AbstractVector,
                                         make_eta::Function,
                                         dPhi_du_list::AbstractVector,
                                         dPhi_dp_list::AbstractVector,
                                         dPhi_dtheta_list::AbstractVector;
                                         tol::Float64=1.0e-10,
                                         krylov::Int=80, restart::Int=30,
                                         phases::Vector{PhaseTransition}=PhaseTransition[],
                                         comp_buoy::Union{Nothing,Function}=nothing,
                                         make_buoy::Union{Nothing,Function}=nothing,
                                         rho_cp_fun::Union{Nothing,Function}=nothing,
                                         alpha_rho_fun::Union{Nothing,Function}=nothing,
                                         K_extra::Union{Nothing,SparseMatrixCSC{Float64,Int}}=nothing)
    Nsteps = length(trajectory)
    Nsteps >= 1 || throw(ArgumentError("trajectory must be non-empty"))
    length(dPhi_du_list) == Nsteps && length(dPhi_dp_list) == Nsteps &&
        length(dPhi_dtheta_list) == Nsteps ||
        throw(ArgumentError("dPhi_*_list lengths must match length(trajectory) ($Nsteps)"))
    sq = ss.su
    N = sq.N
    leaves = Set(qt.leaves)
    adjoints = Vector{Any}(undef, Nsteps)
    max_rel = 0.0

    # Reverse sweep n = Nsteps, ..., 1
    next1_M_lth = zeros(Float64, N)   # c_b^{n+1} * (M^{n+1})' * lambda_theta^{n+1}
    next2_M_lth = zeros(Float64, N)   # c_c^{n+2} * (M^{n+2})' * lambda_theta^{n+2}
    cb_1 = 0.0; M_1 = nothing; lth_1 = zeros(Float64, N)
    cc_2 = 0.0; M_2 = nothing; lth_2 = zeros(Float64, N)

    for n in Nsteps:-1:1
        st = trajectory[n]
        th_n = n == 1 ? theta0 : trajectory[n - 1].theta
        th_nm1 = n <= 2 ? theta0 : trajectory[n - 2].theta
        dt_n = Float64(st.dt)
        dt_prev = n == 1 ? dt_n : Float64(trajectory[n - 1].dt)
        firststep = (n == 1)
        ufull = vcat(st.ux, st.uz)
        ctx = _semquad_step_residual_ctx(
            ss, qt, pr, th_nm1, th_n, st.theta, ufull, st.pv, make_eta, leaves;
            dt=dt_n, dt_prev=dt_prev, firststep=firststep,
            phases=phases, latent_scheme=:lagged,
            comp_buoy=comp_buoy, make_buoy=make_buoy,
            rho_cp_fun=rho_cp_fun, alpha_rho_fun=alpha_rho_fun,
            K_extra=K_extra, use_mg=false)
        # Augmented energy RHS from future BDF2 levels (n+1 and n+2):
        #   dPhi/dtheta^n + c_b^{n+1} M_{n+1}' lth_{n+1} - c_c^{n+2} M_{n+2}' lth_{n+2}
        dth_rhs = copy(dPhi_dtheta_list[n])
        if n <= Nsteps - 1
            dth_rhs .+= next1_M_lth
        end
        if n <= Nsteps - 2
            dth_rhs .-= next2_M_lth
        end
        adj = _solve_adjoint_from_ctx(ctx, ss, qt, pr, st.theta, ufull,
                                      dPhi_du_list[n], dPhi_dp_list[n], dth_rhs;
                                      tol=tol, krylov=krylov, restart=restart,
                                      rho_cp_fun=rho_cp_fun,
                                      alpha_rho_fun=alpha_rho_fun)
        adjoints[n] = adj
        max_rel = max(max_rel, adj.rel)

        # Shift reverse BDF2 mass-coupling terms for step n - 1
        # At step n - 1: future step 1 is n (coeff cb_n), future step 2 is n + 1 (coeff cc_{n+1})
        if n == 2
            cc_2 = ctx.parts.cc
            M_2 = ctx.parts.M
            lth_2 = adj.lambda_theta
        elseif n == 1
            cb_1 = ctx.parts.cb
            M_1 = ctx.parts.M
            lth_1 = adj.lambda_theta
        end
        if n >= 2
            if n <= Nsteps - 1
                adj_np1 = adjoints[n + 1]
                next2_M_lth = adj_np1.ctx.parts.cc * (transpose(adj_np1.ctx.parts.M) * adj_np1.lambda_theta)
            else
                fill!(next2_M_lth, 0.0)
            end
            next1_M_lth = ctx.parts.cb * (transpose(ctx.parts.M) * adj.lambda_theta)
        end
    end

    # Gradient w.r.t. initial condition theta0 (enters step 1 via -cb_1 M_1 theta0
    # and step 2 via +cc_2 M_2 theta0)
    grad_theta0 = cb_1 * (transpose(M_1) * lth_1)
    if M_2 !== nothing && cc_2 != 0.0
        grad_theta0 .-= cc_2 * (transpose(M_2) * lth_2)
    end
    return (adjoints=adjoints, grad_theta0=grad_theta0, max_rel=max_rel)
end
