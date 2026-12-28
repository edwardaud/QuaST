"""
    solve_semquad_darcy_compaction(sq::SemQuad, qt::Quadtree,
                                   ux_s, uz_s, p_s, phi;
                                   k0=1.0, n_perm=3.0, eta_f=1.0,
                                   eta_s=1.0, xi_fun=nothing, phi_min=0.0,
                                   rho_f_gx=0.0, rho_f_gy=0.0,
                                   gamma_src=0.0,
                                   pc_dirichlet_walls=Symbol[],
                                   pf_dirichlet_walls=Symbol[],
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
                                        pf_dirichlet_walls::AbstractVector{Symbol}=Symbol[],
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
    if !isempty(pc_dirichlet_walls) && !isempty(pf_dirichlet_walls) &&
       !isempty(intersect(pc_dirichlet_walls, pf_dirichlet_walls))
        throw(ArgumentError(
            "solve_semquad_darcy_compaction: pc_dirichlet_walls and pf_dirichlet_walls " *
            "cannot overlap on the same wall ($(intersect(pc_dirichlet_walls, pf_dirichlet_walls)))."))
    end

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
            for gid in _tp_wall_dofs(sq, w; param_name="pc_dirichlet_walls")
                haskey(cons, gid) || (fixed[gid] = 0.0)
            end
        end
    end
    if !isempty(pf_dirichlet_walls)
        # Permeable melt-extraction boundary `p_f = 0` => `p_c = p_s` on Darcy-active wall DOFs.
        for w in pf_dirichlet_walls
            for gid in _tp_wall_dofs(sq, w; param_name="pf_dirichlet_walls")
                (A_D[gid, gid] > 0.0 && !haskey(cons, gid)) && (fixed[gid] = p_s[gid])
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

struct _TwoPhaseMGOpts
    cycles::Int
    tol::Float64
    smoother::Symbol
    coarse::Symbol
    coarsen_layers::Int
    coarsen_factor::Any
    coarse_direct_max::Int
    smoothing::Symbol
    pre::Any
    post::Any
    omega::Any
    operator::Symbol
    vel_solver::Symbol
    vel_tol::Float64
    vel_maxit::Int
    restart::Int
    maxit::Int
    threads::Int
    diag::Symbol
end

struct _TwoPhaseStokesOpts
    t::Float64
    elastic_stress::Any
    K_extra::Any
    bc::Symbol
    wall_bc::NTuple{4,Symbol}
    wall_u::NTuple{4,Any}
    wall_un::NTuple{4,Any}
    wall_t::NTuple{4,Any}
    wall_tn::NTuple{4,Any}
    deviatoric::Bool
    mass_rho::Any
    mass_form::Symbol
    mass_drho::Any
    mass_rho_mult::Any
    compress_block::Any
    compress_block_f::Any
    stokes_scaling::Symbol
    auto_fallback_tol::Float64
    stokes_accept_tol::Float64
    assemble_threads::Int
end

@noinline function _tp_solve_dry_stokes(
        ss::SemStokes, qt::Quadtree, eta_fun::Function, fx::Function, fz::Function,
        linear::Symbol, so::_TwoPhaseStokesOpts, mo::_TwoPhaseMGOpts)
    z2 = (x, y) -> 0.0
    return solve_semquad_stokes_var(
        ss, qt, eta_fun, fx, fz, z2, z2;
        t=so.t, elastic_stress=so.elastic_stress, K_extra=so.K_extra,
        bc=so.bc, wall_bc=so.wall_bc, wall_u=so.wall_u,
        wall_un=so.wall_un, wall_t=so.wall_t, wall_tn=so.wall_tn,
        deviatoric=so.deviatoric,
        mass_rho=so.mass_rho, mass_form=so.mass_form,
        mass_drho=so.mass_drho, mass_rho_mult=so.mass_rho_mult,
        compress_block=so.compress_block,
        linear=linear,
        stokes_scaling=so.stokes_scaling,
        auto_fallback_tol=so.auto_fallback_tol,
        stokes_accept_tol=so.stokes_accept_tol,
        mg_cycles=mo.cycles, mg_tol=mo.tol,
        mg_smoother=mo.smoother, mg_coarse=mo.coarse,
        mg_coarsen_layers=mo.coarsen_layers,
        mg_coarsen_factor=mo.coarsen_factor,
        mg_coarse_direct_max=mo.coarse_direct_max,
        mg_smoothing=mo.smoothing, mg_pre=mo.pre, mg_post=mo.post,
        mg_omega=mo.omega, mg_operator=mo.operator,
        mg_vel_solver=mo.vel_solver, mg_vel_tol=mo.vel_tol,
        mg_vel_maxit=mo.vel_maxit, mg_restart=mo.restart,
        mg_maxit=mo.maxit, mg_threads=mo.threads,
        mg_diag=mo.diag, assemble_threads=so.assemble_threads)
end

@noinline function _tp_assemble_base_sys(
        ss::SemStokes, qt::Quadtree, eta_fun::Function, fx::Function, fz::Function,
        use_mf::Bool, so::_TwoPhaseStokesOpts, mo::_TwoPhaseMGOpts)
    z2 = (x, y) -> 0.0
    if use_mf
        return solve_semquad_stokes_var(
            ss, qt, eta_fun, fx, fz, z2, z2;
            t=so.t, elastic_stress=so.elastic_stress, K_extra=so.K_extra,
            bc=so.bc, wall_bc=so.wall_bc, wall_u=so.wall_u,
            wall_un=so.wall_un, wall_t=so.wall_t, wall_tn=so.wall_tn,
            deviatoric=so.deviatoric,
            mass_rho=so.mass_rho, mass_form=so.mass_form,
            mass_drho=so.mass_drho, mass_rho_mult=so.mass_rho_mult,
            compress_block=so.compress_block,
            linear=:mg, mg_operator=:matrixfree,
            mg_threads=mo.threads, assemble_threads=so.assemble_threads,
            assemble_only=:mg)
    else
        return solve_semquad_stokes_var(
            ss, qt, eta_fun, fx, fz, z2, z2;
            t=so.t, elastic_stress=so.elastic_stress, K_extra=so.K_extra,
            bc=so.bc, wall_bc=so.wall_bc, wall_u=so.wall_u,
            wall_un=so.wall_un, wall_t=so.wall_t, wall_tn=so.wall_tn,
            deviatoric=so.deviatoric,
            mass_rho=so.mass_rho, mass_form=so.mass_form,
            mass_drho=so.mass_drho, mass_rho_mult=so.mass_rho_mult,
            compress_block=so.compress_block,
            linear=:direct, mg_operator=mo.operator,
            mg_threads=mo.threads, assemble_threads=so.assemble_threads,
            assemble_only=true)
    end
end

@noinline function _tp_coupled_solve_impl(
        ss::SemStokes, qt::Quadtree,
        sp_f::SemQuad, sp_c::Union{SemQuad,SemDGP}, is_dgp::Bool,
        eta_fun::Function, eta_t::Function, fx::Function, fz::Function,
        rho_ala::Union{Nothing,Function},
        Cpf::SparseMatrixCSC{Float64,Int}, Cpc::SparseMatrixCSC{Float64,Int},
        pf0::Vector{Float64}, pc0::Vector{Float64},
        A_D::SparseMatrixCSC{Float64,Int}, M_xi::SparseMatrixCSC{Float64,Int},
        A_D_ff::SparseMatrixCSC{Float64,Int}, M_xi_cc::SparseMatrixCSC{Float64,Int},
        rhs_D::Vector{Float64},
        lin_mode::Symbol, so::_TwoPhaseStokesOpts, mo::_TwoPhaseMGOpts)
    use_mf = (lin_mode === :mg && mo.operator === :matrixfree)
    sys = _tp_assemble_base_sys(ss, qt, eta_fun, fx, fz, use_mf, so, mo)
    Cu = sys.Cu
    nf = size(Cu, 2)
    nff = size(Cpf, 2)
    nfc = size(Cpc, 2)
    Bc_c = sys.Bc; Bm_c = sys.Bm; Bmm_c = sys.Bmm
    local Bc_f, Bm_f, Bmm_f
    if is_dgp
        ss_f = SemStokes(ss.p, ss.q, ss.su, sp_f)
        Bm_f = semquad_stokes_B(ss_f, qt)
        if so.mass_rho !== nothing && so.mass_form === :anelastic
            mrho = so.mass_rho::Function
            drho = so.mass_drho === nothing ? (y -> begin
                hd = 1.0e-6
                yp = min(y + hd, 1.0); ym = max(y - hd, 0.0)
                (mrho(yp) - mrho(ym)) / (yp - ym)
            end) : so.mass_drho
            Bc_f = semquad_stokes_B(ss_f, qt; rho_fun=mrho, drho_fun=drho,
                                    rho_mult=so.mass_rho_mult)
        else
            Bc_f = Bm_f
        end
        if so.compress_block !== nothing
            cb_f = so.compress_block_f !== nothing ? so.compress_block_f :
                   SparseMatrixCSC{Float64,Int}(sparse(
                       so.compress_block * _semdgp_proj_matrix(sp_f, sp_c::SemDGP)))
            Bmm_f = sparse(transpose(Bm_f)) - cb_f
        else
            Bmm_f = nothing
        end
    else
        Bc_f = Bc_c; Bm_f = Bm_c; Bmm_f = Bmm_c
    end

    Bs_f = -SparseMatrixCSC{Float64,Int}(sparse(Cpf' * Bc_f * Cu))
    Bt_f = Bmm_f === nothing ?
        (Bm_f === Bc_f ? SparseMatrixCSC{Float64,Int}(sparse(transpose(Bs_f))) :
                         -SparseMatrixCSC{Float64,Int}(sparse(Cu' * Bm_f' * Cpf))) :
        -SparseMatrixCSC{Float64,Int}(sparse(Cu' * Bmm_f * Cpf))
    Bs_c = -SparseMatrixCSC{Float64,Int}(sparse(Cpc' * Bc_c * Cu))
    Bt_c = Bmm_c === nothing ?
        (Bm_c === Bc_c ? SparseMatrixCSC{Float64,Int}(sparse(transpose(Bs_c))) :
                         -SparseMatrixCSC{Float64,Int}(sparse(Cu' * Bm_c' * Cpc))) :
        -SparseMatrixCSC{Float64,Int}(sparse(Cu' * Bmm_c * Cpc))

    fr_tp = sys.fr
    rhs_f = Cpf' * (Bc_f * sys.u0 + rhs_D + A_D * pf0)
    rhs_c = Cpc' * (Bc_c * sys.u0 + M_xi * pc0)

    if lin_mode === :mg
        uhat, pfhat, pchat, relres, rvel, rdiv, nit, cgiters =
            _solve_two_phase_stokes_mg(
                ss, qt, sp_f, sp_c, eta_t, rho_ala, sys,
                Cpf, Cpc, Bs_f, Bt_f, Bs_c, Bt_c,
                A_D, M_xi, A_D_ff, M_xi_cc, fr_tp, rhs_f, rhs_c,
                so.bc, so.wall_bc, so.deviatoric, mo)
        return sys, uhat, pfhat, pchat, relres, rvel, rdiv, nit, cgiters, false
    end

    # Direct sparse LU on the symmetric 3-block system:
    #   [ Kred   Bt_f     Bt_c    ] [ uhat  ]   [ fr_tp ]
    #   [ Bs_f  -A_D_ff   0       ] [ pfhat ] = [ rhs_f ]
    #   [ Bs_c   0       -M_xi_cc ] [ pchat ]   [ rhs_c ]
    Z_fc = spzeros(Float64, nff, nfc)
    Z_cf = spzeros(Float64, nfc, nff)
    M3 = [sys.Kred Bt_f     Bt_c;
          Bs_f     -A_D_ff  Z_fc;
          Bs_c     Z_cf     -M_xi_cc]
    b3 = vcat(fr_tp, rhs_f, rhs_c)
    dmax = maximum(abs, diag(sys.Kred)) + 1.0
    shifted = false
    sol3 = try
        lu(M3) \ b3
    catch err
        err isa SingularException || rethrow()
        shifted = true
        lu(M3 + (1.0e-12 * dmax) * I) \ b3
    end
    r3 = M3 * sol3 - b3
    rden = max(norm(fr_tp), norm(rhs_f), norm(rhs_c), 1.0)
    rvel = norm(view(r3, 1:nf)) / rden
    rdiv = norm(view(r3, (nf + 1):(nf + nff + nfc))) / rden
    relres = max(rvel, rdiv)
    uhat = sol3[1:nf]
    pfhat = sol3[(nf + 1):(nf + nff)]
    pchat = sol3[(nf + nff + 1):(nf + nff + nfc)]
    return sys, uhat, pfhat, pchat, relres, rvel, rdiv, 0, 0, shifted
end

@noinline function _solve_semquad_two_phase_stokes_core(
        ss::SemStokes, qt::Quadtree,
        eta_fun::Function, fx::Function, fz::Function, phi,
        k0::Real, n_perm::Real, eta_f::Real, eta_s::Real,
        xi_fun::Union{Nothing,Function}, phi_min::Real,
        rho_f_gx::Union{Real,Function}, rho_f_gy::Union{Real,Function},
        gamma_src::Union{Real,Function},
        pc_dirichlet_walls::AbstractVector{Symbol},
        pf_dirichlet_walls::AbstractVector{Symbol},
        linear::Symbol, mg_threads_opt::Union{Nothing,Int},
        so::_TwoPhaseStokesOpts, mo_in::_TwoPhaseMGOpts)
    linear in (:direct, :mg, :auto) ||
        throw(ArgumentError("solve_semquad_two_phase_stokes supports linear=:direct, :mg, or :auto (got :$linear)"))
    is_dgp = ss.sp isa SemDGP
    su = ss.su
    sp_c = ss.sp
    Nu = su.N
    Npc = sp_c.N
    k0f = Float64(k0); npf = Float64(n_perm)
    eff = Float64(eta_f); esf = Float64(eta_s); pmf = Float64(phi_min)
    (isfinite(k0f) && k0f >= 0.0) || throw(ArgumentError("k0 must be finite and >= 0"))
    (isfinite(npf) && npf >= 1.0) || throw(ArgumentError("n_perm must be finite and >= 1"))
    (isfinite(eff) && eff > 0.0) || throw(ArgumentError("eta_f must be finite and > 0"))
    (isfinite(esf) && esf > 0.0) || throw(ArgumentError("eta_s must be finite and > 0"))
    (isfinite(pmf) && pmf >= 0.0) || throw(ArgumentError("phi_min must be finite and >= 0"))
    if !isempty(pc_dirichlet_walls) && !isempty(pf_dirichlet_walls) &&
       !isempty(intersect(pc_dirichlet_walls, pf_dirichlet_walls))
        throw(ArgumentError(
            "solve_semquad_two_phase_stokes: pc_dirichlet_walls and pf_dirichlet_walls " *
            "cannot overlap on the same wall ($(intersect(pc_dirichlet_walls, pf_dirichlet_walls)))."))
    end
    if is_dgp && !isempty(pc_dirichlet_walls)
        throw(ArgumentError(
            "solve_semquad_two_phase_stokes: discontinuous pressure (SemDGP) has no boundary " *
            "trace for pc_dirichlet_walls = $(collect(pc_dirichlet_walls)). Use " *
            "pf_dirichlet_walls for permeable melt-extraction boundaries (on continuous Q_{p-1} p_f), " *
            "or pressure=:continuous if Dirichlet p_c is required."))
    end
    resolved_wbc = ntuple(i -> so.wall_bc[i] === :same ? so.bc : so.wall_bc[i], 4)
    any_open = _has_open_wall(su.geom, resolved_wbc)
    if !isempty(pc_dirichlet_walls) && !any_open
        throw(ArgumentError(
            "solve_semquad_two_phase_stokes: pc_dirichlet_walls = $(collect(pc_dirichlet_walls)) " *
            "requires at least one :open boundary wall; on a closed domain (integral(u_s . n) = 0), " *
            "Dirichlet p_c conflicts with global compaction compatibility (integral(p_c / xi) = 0). " *
            "For a permeable melt-extraction boundary on a closed solid domain, use pf_dirichlet_walls instead."))
    end

    ctx = current_context()
    mg_op_eff = mo_in.operator
    mg_thr_eff = mo_in.threads
    was_auto = (linear === :auto)
    linear_eff = linear
    if was_auto
        auto_choice, auto_threads = _semquad_resolve_auto(ss, _bind_time_fn(eta_fun, so.t))
        linear_eff = auto_choice
        if linear_eff === :mg
            mg_op_eff = :matrixfree
            if mg_threads_opt !== nothing
                ch = ctx.last_auto_choice[]
                ctx.last_auto_choice[] = merge(ch, (mg_threads=mg_thr_eff,))
            else
                mg_thr_eff = auto_threads
            end
        end
    else
        ctx.last_auto_choice[] =
            (choice=:none, effective=linear,
             reason=get(_SEMSTOKES_AUTO_OFF_REASONS, linear,
                        "linear not :auto (auto not requested)"),
             saddle_dofs=0, contrast=1.0, samples=0, sample_ms=0.0,
             mg_threads=0)
    end
    auto_ch_saved = was_auto ? ctx.last_auto_choice[] : nothing
    mo = _TwoPhaseMGOpts(
        mo_in.cycles, mo_in.tol, mo_in.smoother, mo_in.coarse, mo_in.coarsen_layers,
        mo_in.coarsen_factor, mo_in.coarse_direct_max, mo_in.smoothing, mo_in.pre,
        mo_in.post, mo_in.omega, mg_op_eff, mo_in.vel_solver, mo_in.vel_tol,
        mo_in.vel_maxit, mo_in.restart, mo_in.maxit, mg_thr_eff, mo_in.diag)

    sp_f = is_dgp ? _make_semquad_space(qt, ss.q; geom=su.geom) : (sp_c::SemQuad)
    Npf = sp_f.N
    phi_sp = (phi isa AbstractVector{<:Real} && length(phi) == Nu) ? su : nothing
    eta_t = _bind_time_fn(eta_fun, so.t)
    rho_ala = _tp_ala_rho_fun(sp_f.geom, so.mass_rho, so.mass_form, so.mass_rho_mult)
    A_D, M_xi_f, rhs_D, active_f = _assemble_darcy_compaction_ops(
        sp_f, qt, phi;
        k0=k0f, n_perm=npf, eta_f=eff, eta_s=esf, xi_fun=xi_fun, phi_min=pmf,
        rho_f_gx=rho_f_gx, rho_f_gy=rho_f_gy, gamma_src=gamma_src,
        p_t_vec=nothing, phi_space=phi_sp, rho_fun=rho_ala)
    if is_dgp
        M_xi, active_c = _assemble_darcy_compaction_dgp_mass(
            sp_c::SemDGP, qt, phi;
            eta_s=esf, xi_fun=xi_fun, phi_min=pmf,
            phi_space=phi_sp, rho_fun=rho_ala)
        any_wet = any(active_f) || any(active_c)
    else
        M_xi = M_xi_f
        active_c = active_f
        any_wet = any(active_f)
    end

    if !any_wet
        u_dry, p_t, _, _, _ = _tp_solve_dry_stokes(
            ss, qt, eta_fun, fx, fz, linear, so, mo)
        p_c = zeros(Float64, Npc)
        ux_s = u_dry[1:Nu]; uz_s = u_dry[(Nu + 1):(2 * Nu)]
        return (ux_s=ux_s, uz_s=uz_s, p_t=p_t, p_c=p_c, p_f=copy(p_t),
                ux_f=copy(ux_s), uz_f=copy(uz_s), residual=ctx.last_residual[])
    end

    cons_pf = semquad_constraints(sp_f, qt)
    fixed_pf = Dict{Int,Float64}()
    if !isempty(pf_dirichlet_walls)
        for w in pf_dirichlet_walls
            for gid in _tp_wall_dofs(sp_f, w; param_name="pf_dirichlet_walls")
                (A_D[gid, gid] > 0.0 && !haskey(cons_pf, gid)) && (fixed_pf[gid] = 0.0)
            end
        end
    end
    if !any_open && isempty(fixed_pf)
        pfree_f0 = setdiff(1:Npf, collect(keys(cons_pf)))
        isempty(pfree_f0) || (fixed_pf[first(pfree_f0)] = 0.0)
        pf_gauge = :pin
    else
        pf_gauge = :none
    end
    pf0, Cpf, _ = _affine_constraint(Npf, cons_pf, fixed_pf)

    cons_pc = semquad_constraints(sp_c, qt)
    fixed_pc = Dict{Int,Float64}()
    for i in 1:Npc
        (!active_c[i] && !haskey(cons_pc, i)) && (fixed_pc[i] = 0.0)
    end
    if !isempty(pc_dirichlet_walls)
        for w in pc_dirichlet_walls
            for gid in _tp_wall_dofs(sp_c::SemQuad, w; param_name="pc_dirichlet_walls")
                haskey(cons_pc, gid) || (fixed_pc[gid] = 0.0)
            end
        end
    end
    pc0, Cpc, _ = _affine_constraint(Npc, cons_pc, fixed_pc)

    A_D_ff = SparseMatrixCSC{Float64,Int}(sparse(Cpf' * A_D * Cpf))
    M_xi_cc = SparseMatrixCSC{Float64,Int}(sparse(Cpc' * M_xi * Cpc))

    local sys, uhat, pfhat, pchat, relres, rvel, rdiv, nit, cgiters, shifted
    if was_auto && linear_eff === :mg
        why = ""
        ok = false
        try
            sys, uhat, pfhat, pchat, relres, rvel, rdiv, nit, cgiters, shifted =
                _tp_coupled_solve_impl(ss, qt, sp_f, sp_c, is_dgp, eta_fun, eta_t, fx, fz,
                                       rho_ala, Cpf, Cpc, pf0, pc0, A_D, M_xi,
                                       A_D_ff, M_xi_cc, rhs_D, :mg, so, mo)
            if isfinite(relres) && relres <= so.auto_fallback_tol
                ok = true
            else
                why = "two-phase MG relres=$relres > auto_fallback_tol=$(so.auto_fallback_tol)"
            end
        catch err
            why = "two-phase MG threw $(typeof(err)): $(sprint(showerror, err))"
        end
        if !ok
            prev_fb = ctx.last_auto_fallback[]
            ctx.last_auto_fallback[] = (count=prev_fb.count + 1, last_reason=why)
            @warn "linear=:auto resolved to :mg on two-phase coupled solve but was not acceptable; " *
                  "redoing with linear=:direct ($why)." maxlog=1
            sys, uhat, pfhat, pchat, relres, rvel, rdiv, nit, cgiters, shifted =
                _tp_coupled_solve_impl(ss, qt, sp_f, sp_c, is_dgp, eta_fun, eta_t, fx, fz,
                                       rho_ala, Cpf, Cpc, pf0, pc0, A_D, M_xi,
                                       A_D_ff, M_xi_cc, rhs_D, :direct, so, mo)
            ctx.last_auto_choice[] = merge(auto_ch_saved,
                (effective=:direct, reason=auto_ch_saved.reason * "; fell back to :direct ($why)"))
        end
    else
        sys, uhat, pfhat, pchat, relres, rvel, rdiv, nit, cgiters, shifted =
            _tp_coupled_solve_impl(ss, qt, sp_f, sp_c, is_dgp, eta_fun, eta_t, fx, fz,
                                   rho_ala, Cpf, Cpc, pf0, pc0, A_D, M_xi,
                                   A_D_ff, M_xi_cc, rhs_D, linear_eff, so, mo)
    end

    ctx.last_pressure_gauge[] = pf_gauge
    ctx.last_residual[] = relres
    ctx.last_resid_split[] = (vel=rvel, div=rdiv)
    ctx.last_schur_iters[] = nit
    ctx.last_vel_cg_iters[] = cgiters
    ctx.last_shift[] = shifted ? 1.0e-12 : 0.0
    ctx.last_regularized[] = shifted

    ufull = sys.u0 + sys.Cu * uhat
    if sys.gauge !== :none
        ctx.last_rotation_shift[] =
            _semquad_project_gauge!(ufull, su.geom, su, sys.gauge)
    end
    p_f_cont = pf0 + Cpf * pfhat
    p_c = pc0 + Cpc * pchat
    p_f = is_dgp ? _project_semquad_to_semdgp(sp_f, sp_c::SemDGP, p_f_cont) : p_f_cont
    p_t = p_f .+ p_c
    ux_s = ufull[1:Nu]
    uz_s = ufull[(Nu + 1):(2 * Nu)]
    ux_f, uz_f = _project_darcy_fluid_velocity(
        su, sp_f, ux_s, uz_s, p_f_cont, phi;
        k0=k0f, n_perm=npf, eta_f=eff,
        rho_f_gx=rho_f_gx, rho_f_gy=rho_f_gy, qt=qt)
    return (ux_s=ux_s, uz_s=uz_s, p_t=p_t, p_c=p_c, p_f=p_f,
            ux_f=ux_f, uz_f=uz_f, residual=relres)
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
                                   pc_dirichlet_walls=Symbol[],
                                   pf_dirichlet_walls=Symbol[],
                                   linear=:direct, ...)
        -> (ux_s, uz_s, p_t, p_c, p_f, ux_f, uz_f, residual)

Coupled 2-D symmetric three-field `(u_s, p_f, p_c)` Darcy–Stokes compaction
solver (McKenzie 1984; Dannberg & Heister 2016 §3.1–3.3) with `p_t = p_f + p_c`,
supporting both continuous Taylor–Hood (`Q_p / Q_{p-1} / Q_{p-1}`) and mixed
locally conservative discontinuous compaction pressure (`Q_p / Q_{p-1}(p_f) /
P_{-(p-1)}(p_c)` when `ss.sp isa SemDGP`):

    -div(2 eta eps'(u_s)) + grad(p_f) + grad(p_c) = (fx, fz),
    -div(rho_bar u_s) - div(rho_bar K_D(phi) (grad(p_f) - rho_f g)) = rho_bar gamma_src,
    -div(rho_bar u_s) - (rho_bar / xi(phi)) p_c = 0.

Supports `linear = :direct` (sparse LU), `linear = :mg` (zero-sparse-`K`
matrix-free GMG + coupled 2x2 SPD Schur FGMRES), and `linear = :auto` (with
automatic safety-net fallback to `:direct`), as well as permeable
melt-extraction boundaries `pf_dirichlet_walls` (`p_f = 0`) on closed solid
domains.  Recovers standard incompressible Stokes identically (lock-free,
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
                                        compress_block_f::Union{Nothing,SparseMatrixCSC{Float64,Int}}=nothing,
                                        pc_dirichlet_walls::AbstractVector{Symbol}=Symbol[],
                                        pf_dirichlet_walls::AbstractVector{Symbol}=Symbol[],
                                        linear::Symbol=:direct,
                                        stokes_scaling::Symbol=:none,
                                        auto_fallback_tol::Float64=1.0e-5,
                                        stokes_accept_tol::Float64=Inf,
                                        mg_cycles::Int=1,
                                        mg_tol::Float64=1.0e-10,
                                        mg_smoother::Symbol=:auto,
                                        mg_coarse::Symbol=:auto,
                                        mg_coarsen_layers::Int=1,
                                        mg_coarsen_factor::Union{Nothing,Float64}=nothing,
                                        mg_coarse_direct_max::Int=0,
                                        mg_smoothing::Symbol=:auto,
                                        mg_pre::Union{Integer,AbstractVector{<:Integer}}=2,
                                        mg_post::Union{Integer,AbstractVector{<:Integer}}=2,
                                        mg_omega::Union{Nothing,Float64}=nothing,
                                        mg_operator::Union{Nothing,Symbol}=:matrixfree,
                                        mg_vel_solver::Symbol=:vcycle,
                                        mg_vel_tol::Float64=1.0e-1,
                                        mg_vel_maxit::Int=10,
                                        mg_restart::Int=100,
                                        mg_maxit::Int=500,
                                        mg_threads::Union{Nothing,Int}=nothing,
                                        mg_diag::Symbol=:constrained,
                                        assemble_threads::Int=1)
    so = _TwoPhaseStokesOpts(
        t, elastic_stress, K_extra, bc, wall_bc, wall_u, wall_un, wall_t, wall_tn,
        deviatoric, mass_rho, mass_form, mass_drho, mass_rho_mult,
        compress_block, compress_block_f, stokes_scaling,
        auto_fallback_tol, stokes_accept_tol, assemble_threads)
    mo = _TwoPhaseMGOpts(
        mg_cycles, mg_tol, mg_smoother, mg_coarse, mg_coarsen_layers,
        mg_coarsen_factor, mg_coarse_direct_max, mg_smoothing, mg_pre, mg_post,
        mg_omega, mg_operator === nothing ? :matrixfree : mg_operator,
        mg_vel_solver, mg_vel_tol, mg_vel_maxit, mg_restart, mg_maxit,
        mg_threads === nothing ? 1 : mg_threads, mg_diag)
    return _solve_semquad_two_phase_stokes_core(
        ss, qt, eta_fun, fx, fz, phi,
        k0, n_perm, eta_f, eta_s, xi_fun, phi_min,
        rho_f_gx, rho_f_gy, gamma_src,
        pc_dirichlet_walls, pf_dirichlet_walls,
        linear, mg_threads, so, mo)
end
