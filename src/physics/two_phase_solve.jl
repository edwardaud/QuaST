"""
    solve_semquad_darcy_compaction(sq::SemQuad, qt::Quadtree,
                                   ux_s, uz_s, p_s, phi;
                                   k0=1.0, n_perm=3.0, eta_f=1.0,
                                   eta_s=1.0, xi_fun=nothing, phi_min=0.0,
                                   rho_f_gx=0.0, rho_f_gy=0.0,
                                   gamma_src=0.0,
                                   pc_dirichlet_walls=Symbol[],
                                   darcy_solver=:direct,
                                   darcy_tol=1.0e-11,
                                   darcy_maxit=2000)
        -> (p_c::Vector{Float64}, p_f::Vector{Float64},
            ux_f::Vector{Float64}, uz_f::Vector{Float64})

Operator-split SPD Darcy–compaction elliptic solver on the conforming `Q_p`
quadtree space `sq` (McKenzie 1984; Dannberg & Heister 2016):

    -div(K_D(phi) grad(p_c)) + p_c / xi(phi)
        = -div(K_D(phi) (grad(p_s) - rho_f * g)) - S_gamma

with `K_D(phi) = k0 * phi^n_perm / eta_f`, `p_f = p_s - p_c`, and lock-free
fluid velocity `u_f = u_s - (k0 * phi^(n_perm - 1) / eta_f) (grad p_f - rho_f g)`
(analytic `phi` cancellation prevents `0/0 = NaN` as `phi -> 0`).  `phi` may
be a nodal vector on `sq`, a scalar constant, or a closure `(x, y) -> Float64`.
`darcy_solver` selects `:direct` (SPD Cholesky with sparse LU fallback) or
`:cg` (Jacobi-preconditioned conjugate gradients to relative tolerance
`darcy_tol`).
"""
function solve_semquad_darcy_compaction(sq::SemQuad, qt::Quadtree,
                                        ux_s::Vector{Float64}, uz_s::Vector{Float64},
                                        p_s::Vector{Float64}, phi;
                                        k0::Real=1.0, n_perm::Real=3.0,
                                        eta_f::Real=1.0, eta_s::Real=1.0,
                                        xi_fun::Union{Nothing,Function}=nothing,
                                        phi_min::Real=0.0,
                                        rho_f_gx::Union{Real,Function}=0.0,
                                        rho_f_gy::Union{Real,Function}=0.0,
                                        gamma_src::Union{Real,Function}=0.0,
                                        pc_dirichlet_walls::AbstractVector{Symbol}=Symbol[],
                                        mass_rho::Union{Nothing,Function}=nothing,
                                        mass_form::Symbol=:anelastic,
                                        mass_rho_mult::Union{Nothing,Function}=nothing,
                                        darcy_solver::Symbol=:direct,
                                        darcy_tol::Real=1.0e-11,
                                        darcy_maxit::Int=2000)
    darcy_solver in (:direct, :cg) ||
        throw(ArgumentError("darcy_solver must be :direct or :cg, got :$darcy_solver"))
    mass_form in (:anelastic, :boussinesq) ||
        throw(ArgumentError("mass_form must be :anelastic or :boussinesq, got :$mass_form"))
    dtol = Float64(darcy_tol)
    (isfinite(dtol) && dtol > 0.0) ||
        throw(ArgumentError("darcy_tol must be finite and > 0, got $darcy_tol"))
    darcy_maxit >= 1 ||
        throw(ArgumentError("darcy_maxit must be >= 1, got $darcy_maxit"))
    N = sq.N
    length(ux_s) == N && length(uz_s) == N && length(p_s) == N ||
        throw(ArgumentError("solve_semquad_darcy_compaction: ux_s, uz_s, p_s must have length sq.N ($N)"))
    k0f = Float64(k0); npf = Float64(n_perm)
    eff = Float64(eta_f); esf = Float64(eta_s); pmf = Float64(phi_min)
    (isfinite(k0f) && k0f >= 0.0) || throw(ArgumentError("k0 must be finite and >= 0"))
    (isfinite(npf) && npf >= 1.0) || throw(ArgumentError("n_perm must be finite and >= 1"))
    (isfinite(eff) && eff > 0.0) || throw(ArgumentError("eta_f must be finite and > 0"))
    (isfinite(esf) && esf > 0.0) || throw(ArgumentError("eta_s must be finite and > 0"))
    (isfinite(pmf) && pmf >= 0.0) || throw(ArgumentError("phi_min must be finite and >= 0"))

    rho_ala = _tp_ala_rho_fun(sq.geom, mass_rho, mass_form, mass_rho_mult)
    A_D, M_xi, rhs, active = _assemble_darcy_compaction_ops(
        sq, qt, phi;
        k0=k0f, n_perm=npf, eta_f=eff, eta_s=esf, xi_fun=xi_fun, phi_min=pmf,
        rho_f_gx=rho_f_gx, rho_f_gy=rho_f_gy, gamma_src=gamma_src,
        p_t_vec=p_s, rho_fun=rho_ala)

    if !any(active)
        p_c = zeros(Float64, N)
        p_f = copy(p_s)
        return (p_c=p_c, p_f=p_f, ux_f=copy(ux_s), uz_f=copy(uz_s))
    end

    cons = semquad_constraints(sq, qt)
    fixed = Dict{Int,Float64}()
    for i in 1:N
        # Preserve C^0 hanging-node conformity across active/inactive AMR faces:
        # only pin free (non-slave) inactive DOFs; slaves whose masters are all
        # inactive are automatically eliminated to 0 by `_affine_constraint`.
        (!active[i] && !haskey(cons, i)) && (fixed[i] = 0.0)
    end
    if !isempty(pc_dirichlet_walls)
        for w in pc_dirichlet_walls
            for gid in _tp_wall_dofs(sq, w)
                fixed[gid] = 0.0
            end
        end
    end
    u0, Cfree, _ = _affine_constraint(N, cons, fixed)
    A_tot = A_D + M_xi
    nf = size(Cfree, 2)
    p_c = if nf == 0
        zeros(Float64, N)
    else
        Ar = Cfree' * A_tot * Cfree
        br = Cfree' * (rhs - A_tot * u0)
        sol_c = if darcy_solver === :cg
            bn = norm(br)
            if bn == 0.0
                zeros(Float64, nf)
            else
                d = diag(Ar)
                dinv = Vector{Float64}(undef, nf)
                @inbounds for i in 1:nf
                    di = d[i]
                    dinv[i] = di > 1.0e-30 ? (1.0 / di) : 1.0
                end
                x = zeros(Float64, nf)
                r = copy(br)
                z = dinv .* r
                pdir = copy(z)
                Ap = Vector{Float64}(undef, nf)
                rho = dot(r, z)
                for _ in 1:darcy_maxit
                    mul!(Ap, Ar, pdir)
                    den = dot(pdir, Ap)
                    (den <= 0.0 || !isfinite(den)) && break
                    alpha = rho / den
                    @. x += alpha * pdir
                    @. r -= alpha * Ap
                    norm(r) <= dtol * bn && break
                    @. z = dinv * r
                    rho_new = dot(r, z)
                    (rho_new <= 0.0 || !isfinite(rho_new)) && break
                    beta = rho_new / rho
                    @. pdir = z + beta * pdir
                    rho = rho_new
                end
                x
            end
        else
            Fc = cholesky(Symmetric(Ar); check=false)
            if issuccess(Fc)
                Fc \ br
            else
                try
                    lu(Ar) \ br
                catch err
                    err isa SingularException || rethrow()
                    dmax_c = maximum(abs, diag(Ar)) + 1.0
                    lu(Ar + (1.0e-12 * dmax_c) * I) \ br
                end
            end
        end
        u0 + Cfree * sol_c
    end
    p_f = p_s .- p_c
    ux_f, uz_f = _project_darcy_fluid_velocity(
        sq, sq, ux_s, uz_s, p_f, phi;
        k0=k0f, n_perm=npf, eta_f=eff,
        rho_f_gx=rho_f_gx, rho_f_gy=rho_f_gy, qt=qt)
    return (p_c=p_c, p_f=p_f, ux_f=ux_f, uz_f=uz_f)
end

"""
    solve_semquad_two_phase_stokes(ss::SemStokes, qt::Quadtree,
                                   eta_fun::Function, fx::Function, fz::Function,
                                   phi; k0=1.0, n_perm=3.0, eta_f=1.0,
                                   eta_s=1.0, xi_fun=nothing, phi_min=0.0,
                                   rho_f_gx=0.0, rho_f_gy=0.0,
                                   gamma_src=0.0,
                                   bc=:free, wall_bc=(:same,:same,:same,:same),
                                   wall_u=(nothing,nothing,nothing,nothing),
                                   wall_un=(nothing,nothing,nothing,nothing),
                                   wall_t=(nothing,nothing,nothing,nothing),
                                   wall_tn=(nothing,nothing,nothing,nothing),
                                   deviatoric=true,
                                   pc_dirichlet_walls=Symbol[])
        -> (ux_s, uz_s, p_t, p_c, p_f, ux_f, uz_f)

Coupled 2-D three-field `(u_s, p_t, p_c)` Taylor–Hood Darcy–Stokes compaction
solver (McKenzie 1984; Dannberg & Heister 2016) on a continuous-pressure
`SemStokes` space (`ss.sp isa SemQuad`):

    -div(2 eta eps'(u_s)) + grad(p_t) = (fx, fz),
    -div(u_s) - p_c / xi(phi)         = 0,
    -div(K_D(phi) (grad(p_t - p_c) - rho_f g)) - p_c / xi(phi) = gamma_src.

Recovers standard incompressible Taylor–Hood Stokes identically (lock-free,
`p_c == 0`) wherever `phi == 0`, and reproduces the exact McKenzie (1984)
1-D compaction length `delta_c = sqrt((xi + 4/3 eta) * k0 * phi^n / eta_f)`
(for `deviatoric=true`) or `sqrt((xi + 2 eta) * k0 * phi^n / eta_f)` (for
`deviatoric=false`).
"""
function solve_semquad_two_phase_stokes(ss::SemStokes, qt::Quadtree,
                                        eta_fun::Function,
                                        fx::Function, fz::Function,
                                        phi;
                                        k0::Real=1.0, n_perm::Real=3.0,
                                        eta_f::Real=1.0, eta_s::Real=1.0,
                                        xi_fun::Union{Nothing,Function}=nothing,
                                        phi_min::Real=0.0,
                                        rho_f_gx::Union{Real,Function}=0.0,
                                        rho_f_gy::Union{Real,Function}=0.0,
                                        gamma_src::Union{Real,Function}=0.0,
                                        t::Float64=0.0,
                                        elastic_stress::Union{Nothing,NTuple{3,Vector{Float64}}}=nothing,
                                        K_extra::Union{Nothing,SparseMatrixCSC{Float64,Int}}=nothing,
                                        bc::Symbol=:free,
                                        wall_bc::NTuple{4,Symbol}=(:same,:same,:same,:same),
                                        wall_u::NTuple{4,Any}=(nothing,nothing,nothing,nothing),
                                        wall_un::NTuple{4,Any}=(nothing,nothing,nothing,nothing),
                                        wall_t::NTuple{4,Any}=(nothing,nothing,nothing,nothing),
                                        wall_tn::NTuple{4,Any}=(nothing,nothing,nothing,nothing),
                                        deviatoric::Bool=true,
                                        mass_rho::Union{Nothing,Function}=nothing,
                                        mass_form::Symbol=:anelastic,
                                        mass_drho::Union{Nothing,Function}=nothing,
                                        mass_rho_mult::Union{Nothing,Function}=nothing,
                                        compress_block::Union{Nothing,SparseMatrixCSC{Float64,Int}}=nothing,
                                        pc_dirichlet_walls::AbstractVector{Symbol}=Symbol[])
    ss.sp isa SemQuad ||
        throw(ArgumentError("solve_semquad_two_phase_stokes requires continuous Taylor-Hood pressure (pressure=:continuous)"))
    su = ss.su
    sp = ss.sp::SemQuad
    Nu = su.N
    Np = sp.N
    k0f = Float64(k0); npf = Float64(n_perm)
    eff = Float64(eta_f); esf = Float64(eta_s); pmf = Float64(phi_min)
    (isfinite(k0f) && k0f >= 0.0) || throw(ArgumentError("k0 must be finite and >= 0"))
    (isfinite(npf) && npf >= 1.0) || throw(ArgumentError("n_perm must be finite and >= 1"))
    (isfinite(eff) && eff > 0.0) || throw(ArgumentError("eta_f must be finite and > 0"))
    (isfinite(esf) && esf > 0.0) || throw(ArgumentError("eta_s must be finite and > 0"))
    (isfinite(pmf) && pmf >= 0.0) || throw(ArgumentError("phi_min must be finite and >= 0"))
    resolved_wbc = ntuple(i -> wall_bc[i] === :same ? bc : wall_bc[i], 4)
    if !isempty(pc_dirichlet_walls) && !_has_open_wall(su.geom, resolved_wbc)
        throw(ArgumentError(
            "solve_semquad_two_phase_stokes: pc_dirichlet_walls = $(collect(pc_dirichlet_walls)) " *
            "requires at least one :open boundary wall; on a closed domain (integral(u_s . n) = 0), " *
            "Dirichlet p_c conflicts with global compaction compatibility (integral(p_c / xi) = 0)."))
    end

    phi_sp = (phi isa AbstractVector{<:Real} && length(phi) == Nu) ? su : nothing
    z2 = (x, y) -> 0.0
    sys = solve_semquad_stokes_var(ss, qt, eta_fun, fx, fz, z2, z2;
                                   t=t, elastic_stress=elastic_stress, K_extra=K_extra,
                                   bc=bc, wall_bc=wall_bc, wall_u=wall_u,
                                   wall_un=wall_un, wall_t=wall_t, wall_tn=wall_tn,
                                   deviatoric=deviatoric,
                                   mass_rho=mass_rho, mass_form=mass_form,
                                   mass_drho=mass_drho, mass_rho_mult=mass_rho_mult,
                                   compress_block=compress_block,
                                   linear=:direct, assemble_only=true)
    rho_ala = _tp_ala_rho_fun(sp.geom, mass_rho, mass_form, mass_rho_mult)
    A_D, M_xi, rhs_D, active = _assemble_darcy_compaction_ops(
        sp, qt, phi;
        k0=k0f, n_perm=npf, eta_f=eff, eta_s=esf, xi_fun=xi_fun, phi_min=pmf,
        rho_f_gx=rho_f_gx, rho_f_gy=rho_f_gy, gamma_src=gamma_src,
        p_t_vec=nothing, phi_space=phi_sp, rho_fun=rho_ala)

    Cu = sys.Cu; Cp = sys.Cp
    nf = size(Cu, 2); nfp = size(Cp, 2)
    Kred = sys.Kred; Bt = sys.Bt; Bs = sys.Bs

    if !any(active)
        # Lock-free exact phi == 0 reduction to standard incompressible Stokes
        S = [Kred Bt; Bs spzeros(Float64, nfp, nfp)]
        dmax = maximum(abs, diag(Kred)) + 1.0
        rhs_s = vcat(sys.fr, sys.gr)
        shifted = false
        sol = try
            lu(S) \ rhs_s
        catch err
            err isa SingularException || rethrow()
            shifted = true
            lu(S + (1.0e-12 * dmax) * I) \ rhs_s
        end
        rvec = S * sol - rhs_s
        rden = max(norm(sys.fr), norm(sys.gr), 1.0)
        rvel = norm(view(rvec, 1:nf)) / rden
        rdiv = norm(view(rvec, (nf + 1):(nf + nfp))) / rden
        relres = max(rvel, rdiv)
        ctx = current_context()
        ctx.last_residual[] = relres
        ctx.last_resid_split[] = (vel=rvel, div=rdiv)
        ctx.last_schur_iters[] = 0
        ctx.last_shift[] = shifted ? 1.0e-12 : 0.0
        ctx.last_regularized[] = shifted
        ufull = sys.u0 + Cu * sol[1:nf]
        if sys.gauge !== :none
            ctx.last_rotation_shift[] =
                _semquad_project_gauge!(ufull, su.geom, su, sys.gauge)
        end
        p_t = sys.p0 + Cp * sol[(nf + 1):(nf + nfp)]
        p_c = zeros(Float64, Np)
        ux_s = ufull[1:Nu]; uz_s = ufull[(Nu + 1):(2 * Nu)]
        return (ux_s=ux_s, uz_s=uz_s, p_t=p_t, p_c=p_c, p_f=copy(p_t),
                ux_f=copy(ux_s), uz_f=copy(uz_s), residual=relres)
    end

    # Compaction pressure constraints: hanging nodes + pin non-slave inactive
    # (phi == 0) DOFs and any optional Dirichlet walls (no artificial constant-mode pin).
    cons_p = semquad_constraints(sp, qt)
    fixed_pc = Dict{Int,Float64}()
    for i in 1:Np
        (!active[i] && !haskey(cons_p, i)) && (fixed_pc[i] = 0.0)
    end
    if !isempty(pc_dirichlet_walls)
        for w in pc_dirichlet_walls
            for gid in _tp_wall_dofs(sp, w)
                fixed_pc[gid] = 0.0
            end
        end
    end
    pc0, Cpc, _ = _affine_constraint(Np, cons_p, fixed_pc)
    nfpc = size(Cpc, 2)

    # 3x3 Dannberg & Heister (2016) coupled block matrix in (uhat, pthat, pchat):
    #   [ Kred       Bt          0               ] [ uhat  ]   [ fr                         ]
    #   [ Bs         0          -Cp' * M_xi * Cpc] [ pthat ] = [ gr                         ]
    #   [ 0     -Cpc'*A_D*Cp  Cpc'*(A_D+M_xi)*Cpc] [ pchat ]   [ Cpc'*(rhs_D + A_D * p0)    ]
    Z_uc = spzeros(Float64, nf, nfpc)
    Z_pp = spzeros(Float64, nfp, nfp)
    Z_cu = spzeros(Float64, nfpc, nf)
    M_23 = -SparseMatrixCSC{Float64,Int}(sparse(Cp' * M_xi * Cpc))
    A_32 = -SparseMatrixCSC{Float64,Int}(sparse(Cpc' * A_D * Cp))
    A_33 = SparseMatrixCSC{Float64,Int}(sparse(Cpc' * (A_D + M_xi) * Cpc))
    rhs3 = Cpc' * (rhs_D + A_D * sys.p0 - (A_D + M_xi) * pc0)

    M3 = [Kred Bt   Z_uc;
          Bs   Z_pp M_23;
          Z_cu A_32 A_33]
    b3 = vcat(sys.fr, sys.gr, rhs3)
    dmax = maximum(abs, diag(Kred)) + 1.0
    shifted = false
    sol3 = try
        lu(M3) \ b3
    catch err
        err isa SingularException || rethrow()
        shifted = true
        lu(M3 + (1.0e-12 * dmax) * I) \ b3
    end
    r3 = M3 * sol3 - b3
    rden = max(norm(sys.fr), norm(sys.gr), norm(rhs3), 1.0)
    rvel = norm(view(r3, 1:nf)) / rden
    rdiv = norm(view(r3, (nf + 1):(nf + nfp + nfpc))) / rden
    relres = max(rvel, rdiv)
    ctx = current_context()
    ctx.last_residual[] = relres
    ctx.last_resid_split[] = (vel=rvel, div=rdiv)
    ctx.last_schur_iters[] = 0
    ctx.last_shift[] = shifted ? 1.0e-12 : 0.0
    ctx.last_regularized[] = shifted
    uhat = sol3[1:nf]
    pthat = sol3[(nf + 1):(nf + nfp)]
    pchat = sol3[(nf + nfp + 1):(nf + nfp + nfpc)]

    ufull = sys.u0 + Cu * uhat
    if sys.gauge !== :none
        ctx.last_rotation_shift[] =
            _semquad_project_gauge!(ufull, su.geom, su, sys.gauge)
    end
    p_t = sys.p0 + Cp * pthat
    p_c = pc0 + Cpc * pchat
    p_f = p_t .- p_c
    ux_s = ufull[1:Nu]
    uz_s = ufull[(Nu + 1):(2 * Nu)]
    ux_f, uz_f = _project_darcy_fluid_velocity(
        su, sp, ux_s, uz_s, p_f, phi;
        k0=k0f, n_perm=npf, eta_f=eff,
        rho_f_gx=rho_f_gx, rho_f_gy=rho_f_gy, qt=qt)
    return (ux_s=ux_s, uz_s=uz_s, p_t=p_t, p_c=p_c, p_f=p_f,
            ux_f=ux_f, uz_f=uz_f, residual=relres)
end
