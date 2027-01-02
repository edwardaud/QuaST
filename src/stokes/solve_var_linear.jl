# Reduced-saddle linear solver branches for `_solve_semquad_stokes_var_core`
# (`:schur_cg`, `:mg`, `:lagged`, and `:direct`).
# Strictly positional typed arguments avoid box-path allocation overhead.

function _solve_stokes_var_schur_cg(
        Kred::SparseMatrixCSC{Float64,Int},
        Bs::SparseMatrixCSC{Float64,Int},
        Bt::SparseMatrixCSC{Float64,Int},
        fr::Vector{Float64}, gr::Vector{Float64},
        Fp, nfp::Int, schur_maxiter::Int)
    dmax = maximum(abs, diag(Kred))
    Kreg = Kred + (1.0e-12 * max(dmax, 1.0)) * I
    d = sqrt.(max.(diag(Kreg), 1.0e-14 * dmax))
    Dinv = spdiagm(0 => 1.0 ./ d)
    Kscaled = Dinv * Kreg * Dinv
    Fv = lu(Kscaled)
    ufree = Dinv * (Fv \ (Dinv * fr))
    r = Bs * ufree - gr
    pfree = zeros(Float64, nfp)
    z = Fp === nothing ? copy(r) : Fp \ r
    pp = copy(z)
    rho = dot(r, z)
    bnorm = max(dot(r, r), 1.0e-300)
    nit = 0
    for it in 1:schur_maxiter
        nit = it
        Ap = Bs * (Dinv * (Fv \ (Dinv * (Bt * pp))))
        den = dot(pp, Ap)
        den == 0.0 && break
        alpha = rho / den
        pfree .+= alpha .* pp
        r .-= alpha .* Ap
        rs = dot(r, r)
        rs <= 1.0e-18 * bnorm && break
        z = Fp === nothing ? copy(r) : Fp \ r
        rho_new = dot(r, z)
        pp .= z .+ (rho_new / rho) .* pp
        rho = rho_new
    end
    ufree = Dinv * (Fv \ (Dinv * (fr - Bt * pfree)))
    return ufree, pfree, nit, Kreg
end

# Resolve `mg_smoother = :auto` across geometries, polynomial orders, and
# viscosity contrasts.  `CartesianBox` keeps `:jacobi` (preserving all box
# bitwise/benchmark paths); mapped curved geometries route to `:vanka` at high
# order (`p >= 4`) or high viscosity contrast (`>= 1e3`), where damped Jacobi
# degrades or stalls (`V2-P1-02`).
function _semquad_resolve_mg_smoother(mg_smoother::Symbol,
                                      geom::AbstractGeometry, p::Int,
                                      etav, eta_fun::Function,
                                      su::SemQuad)::Symbol
    mg_smoother === :auto || return mg_smoother
    geom isa CartesianBox && return :jacobi
    p >= 4 && return :vanka
    contrast = if etav !== nothing && !isempty(etav)
        vals = etav isa SemQuadEtaLane ? etav.scalar : etav
        emin = Inf; emax = 0.0
        @inbounds for v in vals
            v < emin && (emin = v)
            v > emax && (emax = v)
        end
        (emin > 0.0 && isfinite(emax)) ? (emax / emin) : 1.0
    else
        semquad_eta_contrast(su, eta_fun)
    end
    return contrast >= 1.0e3 ? :vanka : :jacobi
end

function _solve_stokes_var_mg(
        ss::SemStokes, qt::Quadtree, p::Int, bc::Symbol, deviatoric::Bool,
        eta_fun::Function, Kred, Bs::SparseMatrixCSC{Float64,Int},
        Bt::SparseMatrixCSC{Float64,Int}, Fp, pscale::Float64,
        fr::Vector{Float64}, gr::Vector{Float64},
        nf::Int, nfp::Int, Cu::SparseMatrixCSC{Float64,Int}, free::Vector{Int},
        wall_bc::NTuple{4,Symbol}, mg_cycles::Int, mg_smoother::Symbol,
        mg_coarse::Symbol, mg_operator::Symbol, mg_coarsen_layers::Int,
        coarsen_factor::Float64, mg_coarse_direct_max::Int,
        mg_smoothing::Symbol, mg_pre, mg_post,
        mg_omega::Union{Nothing,Float64}, mg_threads::Int, mg_diag::Symbol,
        mf_path::Bool, mfop, mfetav, mfapplyK,
        K_extra_red::Union{Nothing,SparseMatrixCSC{Float64,Int}},
        mg_tol::Float64, mg_maxit::Int, mg_restart::Int,
        mg_vel_solver::Symbol, mg_vel_tol::Float64, mg_vel_maxit::Int,
        allow_x_gauge::Bool, allow_rot_gauge::Bool, allow_y_free::Bool, ctx;
        K_mg_fine=Kred, allow_all_open::Bool=false)
    uniform = length(unique(lf[1] for lf in qt.leaves)) == 1
    smoother = _semquad_resolve_mg_smoother(
        mg_smoother, ss.su.geom, p, mf_path ? mfetav : nothing, eta_fun, ss.su)
    coarse = mg_coarse === :auto ? (uniform ? :rediscretize : :galerkin) :
             mg_coarse
    mg_operator === :matrixfree && (coarse = :rediscretize)
    mg = make_semquad_mg(ss, qt, p, bc, deviatoric, eta_fun, K_mg_fine;
                         wall_bc=wall_bc,
                         cycles=mg_cycles, smoother=smoother,
                         coarse_operator=coarse, operator=mg_operator,
                         coarsen_layers=mg_coarsen_layers,
                         coarsen_factor=coarsen_factor,
                         coarse_direct_max=mg_coarse_direct_max,
                         smoothing=mg_smoothing, pre=mg_pre,
                         post=mg_post, omega=mg_omega,
                         mg_threads=mg_threads, mg_diag=mg_diag,
                         fine_Cu=Cu, fine_free=free,
                         fine_mfop=mf_path ? mfop : nothing,
                         fine_mfeta=mf_path ? mfetav : nothing,
                         K_extra_red=K_extra_red,
                         allow_x_gauge=allow_x_gauge,
                         allow_rot_gauge=allow_rot_gauge,
                         allow_y_free=allow_y_free,
                         allow_all_open=allow_all_open)
    Fp === nothing &&
        throw(ArgumentError("linear=:mg requires the pressure mass " *
                            "preconditioner (schur_precond=:mass)"))
    nftot = nf + nfp
    sol, nit, relres, cgiters =
        semquad_mg_saddle_solve(Kred, Bs, Bt, Fp, pscale, vcat(fr, gr), mg;
                                tol=mg_tol, maxit=mg_maxit,
                                restart=mg_restart,
                                vel_solver=mg_vel_solver,
                                vel_tol=mg_vel_tol,
                                vel_maxit=mg_vel_maxit,
                                applyK=mfapplyK)
    ctx.last_vel_cg_iters[] = cgiters
    ufree = sol[1:nf]
    pfree = sol[(nf + 1):nftot]
    relres > 1.0e-5 &&
        @warn "MG-FGMRES true relres=$relres exceeds 1e-5 at level $(mg.geo.L)"
    return ufree, pfree, nit
end

function _solve_stokes_var_lagged(
        Kred::SparseMatrixCSC{Float64,Int},
        Bs::SparseMatrixCSC{Float64,Int},
        Bt::SparseMatrixCSC{Float64,Int},
        fr::Vector{Float64}, gr::Vector{Float64},
        qt::Quadtree, geom::AbstractGeometry, p::Int, bc::Symbol,
        is_dgp::Bool, nf::Int, nfp::Int, ctx;
        wall_bc::NTuple{4,Symbol}=(:same, :same, :same, :same),
        deviatoric::Bool=false,
        nonsym_tag::UInt64=(is_dgp ? UInt64(0x9e3779b97f4a7c15) : UInt64(0)))
    S = [Kred Bt; Bs spzeros(nfp, nfp)]
    rhs = vcat(fr, gr)
    key = _saddle_key(qt, geom, p, bc, nf, nfp;
                      wall_bc=wall_bc, deviatoric=deviatoric,
                      nonsym_tag=nonsym_tag)
    sol, rn = _lagged_solve!(S, rhs, key; tol=1.0e-8, maxit=25)
    ctx.last_regularized[] = false
    if rn > 1.0e-8
        dmax = maximum(abs, diag(S)) + 1.0
        Ssh = S + (1.0e-12 * dmax) * I
        sol, rn = _lagged_solve!(Ssh, rhs, key; tol=1.0e-8, maxit=6,
                                 force_refactor=true)
        ctx.last_regularized[] = true
    end
    return sol[1:nf], sol[(nf + 1):end], 0
end

function _solve_stokes_var_direct(
        Kred::SparseMatrixCSC{Float64,Int},
        Bs::SparseMatrixCSC{Float64,Int},
        Bt::SparseMatrixCSC{Float64,Int},
        fr::Vector{Float64}, gr::Vector{Float64},
        nf::Int, nfp::Int, stokes_scaling::Symbol,
        stokes_accept_tol::Float64, stokes_lost_tol::Float64, ctx)
    S = [Kred Bt; Bs spzeros(nfp, nfp)]
    rhs = vcat(fr, gr)
    rden0 = max(norm(fr), norm(gr), 1.0)
    rel = function (x)
        rv = norm(Kred * x[1:nf] + Bt * x[(nf + 1):(nf + nfp)] - fr) / rden0
        rd = norm(Bs * x[1:nf] - gr) / rden0
        return max(rv, rd)
    end
    if stokes_scaling === :equilibrated
        x_un = S \ rhs
        r_un = rel(x_un)
        r_un = isfinite(r_un) ? r_un : Inf
        if !(r_un > 1.0e-8) && !(r_un > stokes_accept_tol)
            sol, sh, nref, rungs = x_un, 0.0, 0, nothing
            ctx.last_ladder_phase[] = :healthy
        else
            sol_scaled, _ = _semquad_stokes_equil_solve(S, Kred, Bt, Bs, rhs)
            r_sc = rel(sol_scaled)
            r_sc = isfinite(r_sc) ? r_sc : Inf
            if r_sc <= 1.0e-6 && r_sc <= stokes_accept_tol
                sol, sh, nref = sol_scaled, 0.0, 0
                rungs = Any[(0.0, r_un), (:equilibrated, r_sc)]
                ctx.last_ladder_phase[] = :equilibrated
                ctx.last_scaled[] += 1
            else
                sol, _, sh, nref, rungs =
                    _shift_ladder_solve(S, rhs; accept_tol=stokes_accept_tol,
                                        lost_tol=stokes_lost_tol,
                                        bad_tol=1.0e-8, resid=rel)
            end
        end
    else
        sol, _, sh, nref, rungs =
            _shift_ladder_solve(S, rhs; accept_tol=stokes_accept_tol,
                                lost_tol=stokes_lost_tol,
                                bad_tol=1.0e-8, resid=rel)
    end
    ctx.last_regularized[] = sh > 0.0
    ctx.last_shift[] = sh
    ctx.last_refine_iters[] = nref
    ctx.last_ladder[] = rungs
    return sol[1:nf], sol[(nf + 1):end], 0
end
