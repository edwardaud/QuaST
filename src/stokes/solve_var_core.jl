function _solve_semquad_stokes_var_core(ss::SemStokes, qt::Quadtree,
                                  eta_fun::Function,
                                  fx::Function, fz::Function,
                                  uDx::Function, uDz::Function,
                                  auto_keep::UInt8=0x00;
                                  t::Float64=0.0,
                                  mass_rho::Union{Nothing,Function}=nothing,
                                  mass_form::Symbol=:anelastic,
                                  mass_drho::Union{Nothing,Function}=nothing,
                                  # Density hook (`Params.rho_multiplier`, G248)
                                  # on the anelastic mass constraint: the
                                  # assembled density becomes
                                  # `mass_rho(y)*mass_rho_mult(x,y)` and its
                                  # gradient is differentiated consistently, so
                                  # `Bc` is the Galerkin form of
                                  # `div(mass_rho*mass_rho_mult*u) = 0`.
                                  # `nothing` (default) leaves `Bc` bit-identical.
                                  mass_rho_mult::Union{Nothing,Function}=nothing,
                                  compress_block::Union{Nothing,AbstractMatrix}=nothing,
                                  deviatoric::Bool=false,
                                  geo_u::Union{Nothing,Vector{Float64}}=nothing,
                                  geo_coef::Union{Nothing,Function}=nothing,
                                  geo_spd_safety::Float64=0.0,
                                  dp_u::Union{Nothing,Vector{Float64}}=nothing,
                                  dp_pfield::Union{Nothing,Vector{Float64}}=nothing,
                                  dp_coef::Union{Nothing,Function}=nothing,
                                  elastic_stress::Union{Nothing,NTuple{3,Vector{Float64}}}=nothing,
                                  K_extra::Union{Nothing,SparseMatrixCSC{Float64,Int}}=nothing,
                                  bc::Symbol=:rigid, linear::Symbol=:direct,
                                  wall_bc::NTuple{4,Symbol}=(:same, :same, :same, :same),
                                  wall_u::NTuple{4,Union{Nothing,Function}}=(nothing, nothing, nothing, nothing),
                                  wall_un::NTuple{4,Union{Nothing,Function}}=(nothing, nothing, nothing, nothing),
                                  # BC stage 2: per-wall tangential *traction*,
                                  # in the same `(xminus, xplus, yminus, yplus)`
                                  # order; `nothing` = zero (no load).  The
                                  # value is the global traction component in
                                  # the positive coordinate direction (`t_z` on
                                  # an x-wall, `t_x` on a y-wall) and it is a
                                  # data term on the free side, so it needs a
                                  # wall with a free tangential component
                                  # (`:free`; `:open` in stage 3).
                                  wall_t::NTuple{4,Union{Nothing,Function}}=(nothing, nothing, nothing, nothing),
                                  # BC stage 3: per-wall *normal* traction, same
                                  # order; `nothing` = zero (the natural
                                  # condition of an `:open` wall).  The value is
                                  # the global traction component in the positive
                                  # coordinate direction (`t_x` on an x-wall,
                                  # `t_z` on a y-wall), i.e. the **outward**
                                  # normal is already in `tbar = sigma.n`: a
                                  # pressure p0 on an open boundary is
                                  # `-p0` on the top wall and `+p0` on the
                                  # bottom.  It carries the pressure, so it
                                  # needs an `:open` wall (free normal velocity)
                                  # and it forces the derived pressure gauge.
                                  wall_tn::NTuple{4,Union{Nothing,Function}}=(nothing, nothing, nothing, nothing),
                                  stokes_accept_tol::Float64=Inf,
                                  stokes_lost_tol::Float64=SEMSTOKES_LOST_TOL,
                                  stokes_scaling::Symbol=:none,
                                  schur_maxiter::Int=200, schur_precond::Symbol=:mass,
                                  mg_cycles::Int=1, mg_tol::Float64=1.0e-10,
                                  mg_pressure_scale::Float64=0.0,
                                  mg_pressure_weight::Symbol=:inv_eta,
                                  mg_pressure_mode::Symbol=:auto,
                                  mg_pressure_precond::Symbol=:auto,
                                  mg_pressure_cache::Bool=true,
                                  mg_pressure_eta_tol::Float64=SEMQUAD_PRESSURE_DEFAULT_ETA_TOL,
                                  mg_pressure_bfbt_d::Symbol=:auto,
                                  mg_pressure_bfbt_s2::Symbol=:free,
                                  mg_pressure_bfbt_s1::Symbol=:chol,
                                  mg_pressure_bfbt_s1_solve::Symbol=:chol,
                                  mg_pressure_bfbt_s1_tol::Float64=1.0e-2,
                                  mg_pressure_bfbt_s1_maxit::Int=50,
                                  mg_pressure_bfbt_s1_minwork::Int=0,
                                  mg_pressure_bfbt_s1_chunk::Int=0,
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
                                  mg_restart::Int=100, mg_maxit::Int=500,
                                  mg_threads::Union{Nothing,Int}=1,
                                  mg_diag::Symbol=:constrained,
                                  assemble_threads::Int=1,
                                  allow_x_gauge::Bool=true,
                                  allow_rot_gauge::Bool=true,
                                  allow_y_free::Bool=false,
                                  return_system::Bool=false,
                                  assemble_only::Union{Bool,Symbol}=false)
    isfinite(t) || throw(ArgumentError("t must be finite, got $t"))
    eta_fun = _bind_time_fn(eta_fun, t)
    fx = _bind_time_fn(fx, t)
    fz = _bind_time_fn(fz, t)
    uDx = _bind_time_fn(uDx, t)
    uDz = _bind_time_fn(uDz, t)
    mass_rho_mult = _bind_time_fn(mass_rho_mult, t)
    wall_u = _bind_time_tuple(wall_u, t)
    wall_un = _bind_time_tuple(wall_un, t)
    wall_t = _bind_time_tuple(wall_t, t)
    wall_tn = _bind_time_tuple(wall_tn, t)
    mg_operator_s = mg_operator === nothing ? :matrixfree : mg_operator
    mg_threads_i = mg_threads === nothing ? 1 : mg_threads
    mg_operator = mg_operator_s
    mg_threads = mg_threads_i
    eff_allow_y_free = _semquad_eff_allow_y_free(K_extra, ss.su.N, allow_y_free)
    eff_allow_x_free = _semquad_eff_allow_x_free(K_extra, ss.su.N, false)
    resolved_wall_bc, coarsen_factor = _validate_stokes_var_args(
        ss, bc, wall_bc, wall_u, wall_un, wall_t, wall_tn,
        stokes_scaling, geo_u, geo_coef, dp_u, dp_pfield, dp_coef,
        elastic_stress, linear, assemble_only,
        mg_cycles, mg_tol, mg_pressure_scale, mg_pressure_weight,
        mg_pressure_mode, mg_pressure_precond, mg_pressure_eta_tol,
        mg_pressure_bfbt_d, mg_pressure_bfbt_s2, mg_pressure_bfbt_s1,
        mg_pressure_bfbt_s1_solve, mg_pressure_bfbt_s1_tol,
        mg_pressure_bfbt_s1_maxit, mg_smoother, mg_coarse,
        mg_coarsen_layers, mg_coarsen_factor, mg_coarse_direct_max,
        mg_smoothing, mg_pre, mg_post, mg_omega, mg_operator,
        mg_vel_solver, mg_vel_tol, mg_vel_maxit, mg_restart, mg_maxit,
        mg_threads, mg_diag, mass_form, schur_precond, assemble_threads;
        allow_all_open=((eff_allow_y_free && _geom_periodic_x(ss.su.geom)) ||
                        (eff_allow_y_free && eff_allow_x_free && _geom_periodic_y(ss.su.geom))))
    # S6: resolve `linear=:auto` **before** the assembly, so an MG decision
    # never pays for or stores the sparse velocity operator.  The decision uses
    # only O(1) node counts and the fixed 33x33-grid eta sample (measured cost);
    # an explicit `:direct`/`:mg` call skips this
    # block entirely and runs exactly as before (bitwise for `:direct`).
    ctx = current_context()
    if linear === :auto
        auto_choice, auto_threads = _semquad_resolve_auto(ss, eta_fun;
                                                          schur_precond=schur_precond)
        linear = auto_choice
        if linear === :mg
            # The selector is calibrated on the matrix-free operator, and
            # `mg_threads=min(8, Threads.nthreads())` (S5-2 measured the gain);
            # explicit user overrides of `mg_operator` or `mg_threads` are preserved.
            (auto_keep & 0x01) == 0 && (mg_operator = :matrixfree)
            if (auto_keep & 0x02) != 0
                ch = ctx.last_auto_choice[]
                ctx.last_auto_choice[] = merge(ch, (mg_threads=mg_threads,))
            else
                mg_threads = auto_threads
            end
        end
    else
        # An `assemble_only` call never solves, so it must not overwrite the
        # `:auto` decision of the last real solve: the MG hierarchy builder and
        # the caller/Newton probes assemble with `linear=:direct, assemble_only=true`
        # *inside* an auto MG solve, and recording `:none` there would hide the
        # selector's decision (it broke the auto diagnostics until S7).
        assemble_only !== false ||
            (ctx.last_auto_choice[] =
                 (choice=:none, effective=linear,
                  reason=get(_SEMSTOKES_AUTO_OFF_REASONS, linear,
                             "linear not :auto (auto not requested)"),
                  saddle_dofs=0, contrast=1.0, samples=0, sample_ms=0.0,
                  mg_threads=0))
    end
    # ------------------------------------------------------------------
    # Stage 0 cut 5: the mapped-geometry linear-path restriction of the solve.
    #
    # Cut 1 created the layer, cut 2 routed the assembled Stokes operator, cuts 3
    # and 4 the energy/step/diagnostics; cut 5 routes the matrix-free operator
    # and the multigrid hierarchy.  A mapped geometry is therefore accepted for
    # the **linear** paths `:direct`, `:auto` and `:mg` (`:auto` is resolved above
    # and becomes one of the two; on a mapped space it decides from the mapped
    # eta contrast).  `:schur_cg` and `:lagged` are refused here because they have
    # no mapped gate in the suite — *not* because a box formula was found on
    # their mapped path: the stage-0.5 fix campaign measured both on the annulus
    # ring in a scratch worktree with this guard lifted (state vs `:direct`
    # agreeing to 1e-12 relative for `:lagged`, and to the Schur-CG iteration
    # tolerance for `:schur_cg`) and the `:lagged` saddle is the *mapped*
    # assembled matrix whose `_saddle_key` already carries the geometry
    # The refusal is kept as a gate-coverage
    # restriction; it can be lifted when a mapped gate lands.
    #
    # The remaining mapped restrictions below are *feature* restrictions owned by
    # later cuts (strain-rate Jacobian, wall BC kinds), not by the linear solver;
    # they are kept because their elements still run the box-only leaf kernel.
    # ------------------------------------------------------------------
    geom = ss.su.geom
    if !(geom isa CartesianBox)
        gname = geometry_name(geom)
        if !(linear === :direct || linear === :mg)
            throw(ArgumentError("a mapped geometry ($gname) supports " *
                "linear=:direct, :auto and :mg (resolved linear = :$linear): " *
                ":schur_cg and :lagged have no mapped gate in the suite and " *
                "stay out of the supported mapped set.  This is a " *
                "gate-coverage restriction, not a known correctness defect: the " *
                "stage-0.5 fix campaign measured both paths on the annulus ring " *
                "with the guard lifted, agreeing with :direct to 1e-12 relative " *
                "(:lagged) and to its iteration tolerance (:schur_cg)" *
                ".  Pass linear=:direct, " *
                "linear=:mg or linear=:auto."))
        end
        if linear === :mg && schur_precond !== :mass
            throw(ArgumentError("a mapped geometry ($gname) with linear=:mg " *
                "needs schur_precond=:mass: the pressure-block preconditioner " *
                "is built from the mapped pressure mass / w-BFBT factors, and " *
                "the :none Schur path has no mapped equivalent.  Pass " *
                "schur_precond=:mass (the default)."))
        end
    end
    # BFBT weight: the exact restricted diagonal
    # `diag(Cu' M_u(sqrt(eta)) Cu)` is the shipped default on the matrix-free
    # path. It is a zero-per-apply-cost change
    # that removes 10 outer iterations on `F` (81 -> 71) and leaves `P1` at 65;
    # its leaf-local construction is cheaper than the historical lumped `:leaf`
    # diagonal at 8 threads and the same at 1 (both are dominated by the
    # leaf/quadrature-point eta evaluations).  `:leaf` is kept as the A/B and
    # `:matrix` as the sparse reference for G226; the sparse-operator MG path
    # keeps `:leaf` because it is not the measured production path.  Resolved
    # after the `linear=:auto` block, which may switch `mg_operator`.
    bfbt_d = mg_pressure_bfbt_d === :auto ?
             (mg_operator === :matrixfree ? :exact : :leaf) :
             mg_pressure_bfbt_d
    # `assemble_only=:mg` is the *reduced* assembly of the matrix-free MG
    # geometry: the caller (the hierarchy builder) only reads `Cu`, so the
    # velocity stiffness `K`, the COO triplets behind it and `Kred` are not
    # formed at all.  It is defined only for the matrix-free MG path (the sparse
    # operator path and the direct path need `K`/`Kred`); it is opt-in and
    # returns the same `Cu`/`Cp`/`B`/`fv` bit for bit.
    kfree = assemble_only === :mg
    kfree && return_system &&
        throw(ArgumentError("assemble_only=:mg does not form K/Kred, so it is " *
                            "incompatible with return_system=true"))
    kfree && !(linear === :mg && mg_operator === :matrixfree) &&
        throw(ArgumentError("assemble_only=:mg is the reduced matrix-free MG " *
                            "assembly; it requires linear=:mg with " *
                            "mg_operator=:matrixfree (got linear=$linear, " *
                            "mg_operator=$mg_operator)"))
    ctx.last_vel_cg_iters[] = 0
    p = ss.p; q = ss.q
    su = ss.su; sp = ss.sp
    nu = su.N; np = sp.N
    Nu2 = 2 * nu
    fd = make_fedata(p, q)
    n = p + 1
    nv = n * n
    npq = _pressure_nloc(sp)
    # S3 stage C: `linear=:mg, mg_operator=:matrixfree` never needs the sparse
    # velocity operator.  The right-hand side and the outer FGMRES operator are
    # built from the leaf-local apply (`semquad_apply_K!` / `_apply_Kred!`), so
    # the `2n^2 x 2n^2` dense leaf blocks and their `4 nv^2` triplets are never
    # formed.  Everything that still needs `K` (return_system, the Newton
    # geometric/pressure-derivative blocks) keeps it, and so does a plain
    # `assemble_only=true`; only the reduced `assemble_only=:mg` geometry call
    # joins the solve path in the `K`-free branch.  On that branch the leaf
    # assembly also skips the viscosity closure (its `etaq` only enters `K` and
    # the two Jacobian blocks), which is 0.15 s of the F setup at one thread --
    # see `SemQuadAsmCfg.mf_path`.
    kfree && (geo_u !== nothing || dp_u !== nothing) &&
        throw(ArgumentError("assemble_only=:mg does not assemble Kgeo/Kp; " *
                            "incompatible with geo_u/dp_u"))
    (linear === :mg && assemble_only === false && dp_u !== nothing) &&
        throw(ArgumentError("linear=:mg solve path does not apply nonsymmetric " *
                            "Drucker-Prager Kp_red; use linear=:direct or semquad_step_newton"))
    (linear === :mg && assemble_only === false && geo_u !== nothing &&
     deviatoric && mg_vel_solver === :cg) &&
        throw(ArgumentError("linear=:mg with deviatoric=true and strain-rate tangent geo_u " *
                            "forms a nonsymmetric velocity block K + Kgeo incompatible with " *
                            "mg_vel_solver=:cg; pass mg_vel_solver=:gmres or :vcycle, " *
                            "linear=:direct, or use semquad_step_newton"))
    mf_path = linear === :mg && mg_operator === :matrixfree &&
              (assemble_only === false || kfree) &&
              !return_system && geo_u === nothing && dp_u === nothing
    if linear === :mg && mg_operator === :matrixfree && assemble_only === false && !mf_path
        @warn "linear=:mg with mg_operator=:matrixfree requires sparse K assembly when return_system=true or geo_u!=nothing; falling back to sparse K" maxlog=1
    end
    pleaves = Set(sp.leaves)
    # BC stage 2: the domain-boundary flag of every leaf face, precomputed
    # **serially** (the quadtree neighbour table is not thread-safe and must not
    # be queried from the threaded leaf assembly).  The fixed-dof loop, the
    # net-flux check and the traction load pass all read this mask instead of
    # asking `has_no_face_neighbor`, which is exactly the same per-face boolean
    # they asked for before, so no quantity changes (G259/G260).
    bmask = _semquad_boundary_face_mask(qt, su)
    # Deviatoric stress 2 eta (eps - (1/3) div(u) I): the volumetric part of
    # 2 eta eps:eps(v) loses 2/3 eta div(u) div(v).  ASPECT's ALA always uses
    # this form (manual eq. 20); without it a compressible (div u = Di u_z)
    # flow is too stiff.  `deviatoric=false` keeps the historical operator.
    a2 = deviatoric ? 4.0 / 3.0 : 2.0
    # S4 stage 1: leaf assembly.  `assemble_threads=1` (default) is the
    # historical serial path, bit for bit; >1 cuts the leaves into fixed
    # contiguous blocks, assembles them in parallel and merges the block COO
    # buffers in block order.  The threaded result is deterministic run to run
    # but is *not* bitwise equal to the serial one (different summation order),
    # which is why the default stays 1.
    asm_cfg = SemQuadAsmCfg(a2, deviatoric, mf_path, geo_u, geo_coef,
                            geo_spd_safety, dp_u, dp_pfield, dp_coef,
                            elastic_stress)
    # Cut 2: dispatch on the concrete geometry here (the guard block above has
    # already read it into `geom`).  No forwarding method is in this hot path:
    # the 9-argument `_semquad_assemble_blocks` shim exists for the G181/G188
    # call sites, and going through it costs one constant 560 B dispatch frame
    # per assembly (measured; 0 B per leaf) — avoided on the production path.
    asm = _semquad_assemble_blocks(
        geom, _semquad_asm_thread_count(assemble_threads), asm_cfg, su, sp,
        eta_fun, fx, fz, fd, pleaves, linear === :mg && !mf_path && !kfree)
    IK = asm.IK; JK = asm.JK; VK = asm.VK
    IB = asm.IB; JB = asm.JB; VB = asm.VB
    IG = asm.IG; JG = asm.JG; VG = asm.VG
    IP = asm.IP; JP = asm.JP; VP = asm.VP
    fv = asm.fv
    # BC stage 2/3: prescribed traction (tangential `wall_t` and, on `:open`
    # walls, normal `wall_tn`).  RHS only: the load is added
    # to the **unreduced** `fv` (never to `fr`, and never to `u0`, which is
    # Dirichlet data) so that `fr = Cu' (fv - K u0 + Bm' p0)` below is the exact
    # virtual work on the admissible test space; `Cu'` redistributes a loaded
    # hanging-master node and drops a loaded Dirichlet dof, which is the
    # weak-form restriction. With every
    # `wall_t`/`wall_tn` entry `nothing` this call returns before touching `fv`,
    # which is what keeps the default path bit-identical (G260).  The pass runs
    # after the threaded leaf assembly and touches no operator (`K`, `Kred`,
    # `B`, the matrix-free path and the multigrid hierarchy never see it).
    _semquad_boundary_traction!(fv, geom, su, bmask, fd, wall_t, wall_tn,
                                resolved_wall_bc)
    # F5 guard: the assembled (unreduced) RHS must be finite.  The leaf guards
    # catch a non-finite fx/fz/eta at the point where they are sampled; this
    # scan also covers the traction load (wall_t/wall_tn closures) and is
    # allocation-free (0 B measured on the box hot path A/B).
    _require_finite!(fv, "the assembled Stokes load vector fv",
                     "the body-force / traction load closures of this solve")

    if mf_path
        K = nothing
    else
        ctx.k_assemblies[] += 1
        K = sparse(IK, JK, VK, Nu2, Nu2)
    end
    Kgeo = geo_u === nothing ? nothing : sparse(IG, JG, VG, Nu2, Nu2)
    Kp = dp_u === nothing ? nothing : sparse(IP, JP, VP, Nu2, np)
    Bref = sparse(IB, JB, VB, np, Nu2)
    # Mass constraint with a stratified reference density.  ASPECT's ALA mass
    # equation is div(rho u) = 0, whose Galerkin form is
    #     int q (rho div u + u_z drho/dy) dV = 0,
    # **not** `int q rho div u = 0`: the latter only enforces div u = 0 and, with
    # upwellings, breaks the exact cancellation between the advection of the
    # reference state and the adiabatic heating term (King 2010 then cools and
    # its energy budget does not close).  The momentum pressure term stays the
    # unweighted -int p div v, so Bm = Bref while Bc carries the density.
    # `mass_form=:boussinesq` is the **TALA** continuity equation `div u = 0`:
    # the reference density enters the buoyancy only, not the mass conservation
    # (ASPECT's `truncated anelastic liquid approximation`).  It is the
    # apples-to-apples TALA counterpart of the ALA form for the same reference
    # state, which is what the TALA form measures; it is off unless
    # requested, so the default path is unchanged.
    Bm = Bref
    Bc = Bref
    if mass_rho !== nothing && mass_form === :anelastic
        # derivative of the density profile at the quadrature points
        drho = mass_drho === nothing ? (y -> begin
            hd = 1.0e-6
            yp = min(y + hd, 1.0); ym = max(y - hd, 0.0)
            (mass_rho(yp) - mass_rho(ym)) / (yp - ym)
        end) : mass_drho
        Bc = semquad_stokes_B(ss, qt; rho_fun=mass_rho, drho_fun=drho,
                              rho_mult=mass_rho_mult)
        linear === :schur_cg &&
            throw(ArgumentError("mass_form=:anelastic makes the saddle system " *
                                "nonsymmetric (Bm != Bc'); use linear=:direct"))
    end

    # Stage 0.5b2: the velocity gauge of the previous solve is stale; every
    # solve resolves it again (`:none` on the box and on every configuration
    # whose wall rows exclude the rigid-body modes).  Two Ref writes, no
    # allocation and no arithmetic on the box path.
    ctx.last_rotation_gauge[] = :none
    ctx.last_rotation_shift[] = 0.0
    # The boundary preparation is a **function barrier dispatched on the
    # concrete geometry** (see `_semquad_velocity_boundary`): the box method is
    # the cut-2 boundary block verbatim and the mapped method builds the general
    # curved-wall rows (`stokes/wall_constraints.jl`: the free-slip `n.u = g`
    # lines, the wall-frame Dirichlet data, the corner order, the rigid-mode
    # analysis and the rotation gauge).  Keeping the geometry branches behind a
    # typed method boundary keeps the box path's codegen and allocation at the
    # cut-2 values (the A/B measured +208 B per assembly when the branches were
    # in the core body).
    eff_allow_x_gauge = _semquad_eff_allow_x_gauge(geom, K_extra, nu, allow_x_gauge)
    eff_allow_rot_gauge = _semquad_eff_allow_rot_gauge(geom, su, bmask, K_extra,
                                                       allow_rot_gauge)
    fixed, cons2, u0, Cu, free, wd = _semquad_velocity_boundary(
        ss, geom, su, qt, bmask, resolved_wall_bc, wall_u, wall_un, uDx, uDz,
        fd, n, nu, Nu2, eff_allow_x_gauge, eff_allow_rot_gauge, eff_allow_y_free)
    if wd.gauge !== :none
        _semquad_project_gauge_load_defect!(
            fv, geom, su, bmask, fd, nu, Nu2, elastic_stress, wall_tn,
            resolved_wall_bc, wd.gauge)
    end
    # BC stage 3: is there an `:open` physical wall?  It decides the pressure
    # gauge (pin only when *no* physical wall is open; the net-flux/
    # well-posedness checks ran in the boundary preparation above).
    any_open = _has_open_wall(geom, resolved_wall_bc)
    cons_p = semquad_constraints(sp, qt)
    # BC stage 3: the pressure gauge is **derived**, not unconditional.  The nodal
    # pin (one pressure dof fixed to zero, its continuity equation dropped) is
    # exact only when the constant pressure is in the null space of the reduced
    # gradient, i.e. when ∫_Ω div v = ∫_∂Ω v·n = 0 for every admissible test
    # function -- true **iff** the normal velocity is Dirichlet on the whole
    # boundary.  With any `:open` wall a boundary test function with non-zero
    # normal trace exists, the constant is NOT in the null space, and pinning one
    # dof plus dropping its continuity row would solve a different problem
    # (p_a = 0 in place of one continuity equation).  The rule is therefore
    # mechanical: pin iff no wall is `:open`; with every wall closed this is
    # bit-identical to the historical code.  `LAST_SEMSTOKES_PRESSURE_GAUGE`
    # records the resolved decision (`:pin` / `:none`) for G262, and the returned
    # `C_p` carries `np - 1` columns when pinned and `np` when not (its column
    # count is the second, structural observation of the same decision).
    pf = Dict{Int,Float64}()
    if any_open
        ctx.last_pressure_gauge[] = :none
    else
        pfree0 = setdiff(1:np, collect(keys(cons_p)))
        isempty(pfree0) || (pf[first(pfree0)] = 0.0)
        ctx.last_pressure_gauge[] = :pin
    end
    p0, Cp, pfree = _affine_constraint(np, cons_p, pf)

    CpB = Cp' * Bc * Cu
    # S3 stage C: on the fully matrix-free MG path there is no sparse `K` and no
    # `Kred = Cu' K Cu`.  `fr = Cu' (fv - K u0 + Bm' p0)` needs `K u0` on the
    # *full* velocity vector, which the leaf-local apply gives directly, and the
    # outer operator becomes `Cu' K (Cu v)` (`_semquad_apply_Kred!`).
    mfop = nothing
    mfetav = nothing
    mfwork = nothing
    mfapplyK = nothing
    mfpar = nothing
    K_extra_red = nothing
    if K_extra !== nothing
        size(K_extra) == (Nu2, Nu2) ||
            throw(ArgumentError("K_extra has size $(size(K_extra)), expected ($Nu2, $Nu2)"))
        K_extra_red = SparseMatrixCSC{Float64,Int}(sparse(Cu' * K_extra * Cu))
    end
    if mf_path
        mfop = semquad_kop(ss, qt; deviatoric=deviatoric)
        nt_outer = _semquad_mg_thread_count(mg_threads)
        # sampled once (threaded when nt_outer > 1), then laid out for the lane kernel
        mfetav = semquad_eta_lanes(mfop,
                                   semquad_eta_field(mfop, eta_fun;
                                                     nthreads=nt_outer))
        mfwork = SemQuadKWork(mfop)
        Ku0 = zeros(Float64, Nu2)
        _semquad_apply_K_raw!(Ku0, mfop, mfetav, u0, mfwork)
        K_extra === nothing || mul!(Ku0, K_extra, u0, 1.0, 1.0)
        fr = Cu' * (fv - Ku0 + Bm' * p0)
        # S5-2: the outer operator (FGMRES residual and the matrix-free BFBT
        # `S2`) uses the same threaded leaf blocks as the V-cycle.
        if nt_outer > 1
            par_outer = SemQuadKPar(mfop, nt_outer)
            mfpar = par_outer
            if K_extra_red === nothing
                mfapplyK = (out, v) -> _semquad_apply_Kred_threaded!(out, mfop, Cu,
                                                                     mfetav, v,
                                                                     mfwork,
                                                                     par_outer)
            else
                ke_r = K_extra_red
                mfapplyK = (out, v) -> begin
                    _semquad_apply_Kred_threaded!(out, mfop, Cu, mfetav, v,
                                                  mfwork, par_outer)
                    mul!(out, ke_r, v, 1.0, 1.0)
                    return out
                end
            end
        else
            if K_extra_red === nothing
                mfapplyK = (out, v) -> _semquad_apply_Kred!(out, mfop, Cu, mfetav,
                                                            v, mfwork)
            else
                ke_r = K_extra_red
                mfapplyK = (out, v) -> begin
                    _semquad_apply_Kred!(out, mfop, Cu, mfetav, v, mfwork)
                    mul!(out, ke_r, v, 1.0, 1.0)
                    return out
                end
            end
        end
    else
        fr = K_extra === nothing ?
             Cu' * (fv - K * u0 + Bm' * p0) :
             Cu' * (fv - K * u0 - K_extra * u0 + Bm' * p0)
    end
    # F5 guard: the reduced RHS is what the linear solve sees; `u0`/`p0` carry
    # the Dirichlet/wall data, so a non-finite boundary closure shows up here.
    _require_finite!(fr, "the reduced Stokes right-hand side fr",
                     "the boundary data (uDx/uDz/wall_u/wall_un) of this solve")
    # Stage 0.5b2: a rotation-gauge configuration pins one free velocity dof to
    # remove the solid-body rotation from the linear system, but the pinned
    # saddle is still unsolvable for a load with a net torque: no wall of a
    # free-slip curved wall with an `:open` wall can exert one, and the
    # projected velocity would not satisfy the momentum equation.  Refuse the
    # card with the measured torque instead of returning a wrong field.
    if wd.gauge !== :none
        _semquad_check_gauge_load(su, fv, wd.gauge)
    end
    Kred = if mf_path
        nothing
    elseif Kgeo === nothing && K_extra === nothing
        Cu' * K * Cu
    elseif Kgeo === nothing
        Cu' * K * Cu + K_extra_red
    elseif K_extra === nothing
        Cu' * (K + Kgeo) * Cu
    else
        Cu' * (K + Kgeo) * Cu + K_extra_red
    end
    Kp_red = Kp === nothing ? nothing : Cu' * Kp * Cp
    gr = Cp' * (Bc * u0)
    nf = size(Cu, 2); nfp = size(Cp, 2)
    Bs = -CpB
    Bt = Bm === Bc ? sparse(transpose(Bs)) : -(Cu' * Bm' * Cp)
    # Compressibility: in the multigrid path's (dynamic) pressure gauge the ALA density
    # perturbation -rho_ad Di gamma (p - p_ad) contributes +rho_ad Di gamma p
    # to the *upward* momentum.  The sign is not free: with ASPECT's own
    # temperature field this sign reproduces ASPECT's velocity to six digits
    # (Vrms 24.7657 vs 24.7657, max|u| 46.858 vs 46.858), while the opposite
    # sign gives Vrms 26.94 (the historical 8% King error).
    Bmm = nothing
    if compress_block !== nothing
        Bmm = sparse(transpose(Bm)) - compress_block
        Bt = -(Cu' * Bmm * Cp)
    end
    # Pressure-block preconditioner for the saddle solve.  It is built after
    # Kred/Bs/Bt (and after the compressibility update of Bt) because the LSC
    # variant needs diag(Kred) and the final Bt.
    Fp = nothing
    if linear === :schur_cg && schur_precond === :mass
        Mfull = assemble_semquad_pressure_mass(sp)
        Mred = Cp' * Mfull * Cp
        Fp = cholesky(Symmetric(Mred))
        issuccess(Fp) ||
            throw(ArgumentError("pressure mass preconditioner is not SPD"))
    elseif linear === :mg && !kfree
        # Pressure-block approximate inverse (mass / LSC / PCD / three-factor
        # w-BFBT); shared with the MG-accelerated Newton solver, see
        # mg/pressure.jl.  `mg_pressure_precond` is the public selector
        # (:bfbt | :mass | :scaled_mass | :pcd | :lsc); its default `:auto`
        # keeps the historical `mg_pressure_mode` resolution, which picks the
        # three-factor w-BFBT above 100x viscosity contrast -- the measured
        # winner on the blob tree. Not built for the
        # reduced `assemble_only=:mg` geometry call, which never uses it.
        pmode_arg = mg_pressure_mode
        pweight_arg = mg_pressure_weight
        if mg_pressure_precond !== :auto
            pmode_arg, pweight_arg =
                _semquad_pressure_precond_mode(mg_pressure_precond,
                                               mg_pressure_weight)
        end
        # S3 stage A: cached by (tree fingerprint, nf, nfp) and reused while the
        # sampled viscosity moves by at most `mg_pressure_eta_tol` (the outer
        # FGMRES is flexible, so a stale Shat^{-1} is a valid preconditioner).
        nonsym_tag = _pressure_nonsym_tag(Bc, Bm, compress_block, sp)
        kred_tag = _pressure_kred_tag(K_extra, Kgeo)
        eta_for_p = mf_path ? mfetav : (isempty(asm.etaq) ? nothing : asm.etaq)
        Fp, pscale = semquad_mg_pressure_precond(ss, Cu, Cp, Bs, Bt, Kred,
                                                 eta_fun;
                                                 mode=pmode_arg,
                                                 scale=mg_pressure_scale,
                                                 weight=pweight_arg,
                                                 key=_saddle_key(qt, geom, p, bc, nf, nfp;
                                                                 wall_bc=wall_bc,
                                                                 nonsym_tag=nonsym_tag,
                                                                 deviatoric=deviatoric),
                                                 eta_tol=mg_pressure_eta_tol,
                                                 cache=mg_pressure_cache,
                                                 bfbt_d=bfbt_d,
                                                 bfbt_s2=mg_pressure_bfbt_s2,
                                                 bfbt_s1=mg_pressure_bfbt_s1,
                                                 bfbt_s1_solve=mg_pressure_bfbt_s1_solve,
                                                 bfbt_s1_tol=mg_pressure_bfbt_s1_tol,
                                                 bfbt_s1_maxit=mg_pressure_bfbt_s1_maxit,
                                                 bfbt_s1_minwork=mg_pressure_bfbt_s1_minwork,
                                                 bfbt_s1_chunk=mg_pressure_bfbt_s1_chunk,
                                                 nthreads=_semquad_mg_thread_count(mg_threads),
                                                 applyK=mfapplyK,
                                                 etav=eta_for_p,
                                                 deviatoric=deviatoric,
                                                 kred_tag=kred_tag)
    end
    if assemble_only !== false
        return (K=K, B=Bref, Bc=Bc, Bm=Bm, Bmm=Bmm, Cu=Cu, Cp=Cp, u0=u0, p0=p0,
                fv=fv, fr=fr, gr=gr, Kred=Kred, Bs=Bs, Bt=Bt, Kgeo=Kgeo, Kp=Kp,
                Kp_red=Kp_red, K_extra=K_extra, K_extra_red=K_extra_red,
                free=free, pfree=pfree,
                mfop=mfop, mfetav=mfetav, mfwork=mfwork, mfapplyK=mfapplyK,
                mfpar=mfpar, gauge=wd.gauge, gauge_dof=wd.gauge_dof,
                allow_x_gauge=eff_allow_x_gauge,
                allow_rot_gauge=eff_allow_rot_gauge,
                allow_y_free=eff_allow_y_free)
    end
    nit = 0
    # Every solve resets the direct-path shift record, so it describes this
    # solve only (a `:mg`/`:schur_cg`/`:lagged` solve reports "no shift").
    ctx.last_shift[] = 0.0
    ctx.last_refine_iters[] = 0
    ctx.last_ladder[] = nothing
    ctx.last_ladder_phase[] = nothing
    if linear === :schur_cg
        ufree, pfree, nit, Kred = _solve_stokes_var_schur_cg(
            Kred, Bs, Bt, fr, gr, Fp, nfp, schur_maxiter)
    elseif linear === :mg
        # For a nonsymmetric strain-rate tangent `K + Kgeo` with `mg_operator=:sparse`,
        # build the SPD multigrid preconditioner on Picard `Cu'*K*Cu [+ K_extra_red]`
        # (Fraters et al. 2019) while outer/inner Krylov still applies full `Kred`.
        K_mg_fine = (Kgeo !== nothing && mg_operator === :sparse) ?
                    (K_extra === nothing ? (Cu' * K * Cu) : (Cu' * K * Cu + K_extra_red)) :
                    Kred
        ufree, pfree, nit = _solve_stokes_var_mg(
            ss, qt, p, bc, deviatoric, eta_fun, Kred, Bs, Bt, Fp, pscale,
            fr, gr, nf, nfp, Cu, free, wall_bc, mg_cycles, mg_smoother,
            mg_coarse, mg_operator, mg_coarsen_layers, coarsen_factor,
            mg_coarse_direct_max, mg_smoothing, mg_pre, mg_post, mg_omega,
            mg_threads, mg_diag, mf_path, mfop, mfetav, mfapplyK,
            K_extra_red, mg_tol, mg_maxit, mg_restart, mg_vel_solver,
            mg_vel_tol, mg_vel_maxit, eff_allow_x_gauge,
            eff_allow_rot_gauge, eff_allow_y_free, ctx;
            K_mg_fine=K_mg_fine)
    elseif linear === :lagged
        ufree, pfree, nit = _solve_stokes_var_lagged(
            Kred, Bs, Bt, fr, gr, qt, geom, ss.su.p, bc, sp isa SemDGP,
            nf, nfp, ctx; wall_bc=wall_bc, deviatoric=deviatoric)
    else
        ufree, pfree, nit = _solve_stokes_var_direct(
            Kred, Bs, Bt, fr, gr, nf, nfp, stokes_scaling,
            stokes_accept_tol, stokes_lost_tol, ctx)
    end
    # True reduced-saddle residual of the system that was actually solved
    # (Schur uses the regularized Kred).  This is what distinguishes a
    # converged solve from a singular/ill-conditioned direct solve.
    r1 = if mf_path
        Ku = zeros(Float64, nf)
        mfapplyK(Ku, ufree)
        Ku .+ Bt * pfree .- fr
    else
        Kred * ufree + Bt * pfree - fr
    end
    r2 = Bs * ufree - gr
    rden = max(norm(fr), norm(gr), 1.0)
    ctx.last_residual[] = max(norm(r1), norm(r2)) / rden
    ctx.last_resid_split[] = (vel=norm(r1) / rden, div=norm(r2) / rden)
    ctx.last_schur_iters[] = nit
    u = u0 + Cu * ufree
    pv = p0 + Cp * pfree
    if return_system
        return u, pv, fixed, cons2, cons_p, K, Bref, Cu, Cp, u0, p0, fv
    end
    # Stage 0.5b2 rotation gauge: the solve used a pinned free dof to remove the
    # solid-body-rotation nullspace; the returned field is the canonical
    # zero-net-angular-momentum representative (`int r x u dA = 0`), i.e. the L2
    # projection onto the rotation mode has been removed.  The pressure is
    # unchanged (a rigid rotation has zero strain rate and zero divergence) and
    # the momentum residual is unchanged provided the load had no net torque,
    # which `_semquad_check_rotation_load` verified above.
    if wd.gauge !== :none
        ctx.last_rotation_shift[] =
            _semquad_project_gauge!(u, geom, su, wd.gauge)
    end
    return u, pv, fixed, cons2, cons_p
end
