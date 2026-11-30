# Gate G302 (Stage U4-A): Reentrant SolverContext & concurrent multi-threaded
# simulations (isolating all 59 mutable globals + UPG-014/UPG-015 fixes).
#
# Verifies:
#   (a) Default-context backward compatibility (`DEFAULT_CONTEXT` exact `===`
#       aliasing of Tier-4 Refs/caches), nested `with_solver_context` &
#       exception-safe restoration, and `reset_solver_context!`.
#   (b) Four genuinely distinct simulations (box composite AMR + profile/pic_diag,
#       box matrix-free MG + BFBT + AMR, periodic PolarAnnulus + Maxwell + PIC
#       tracers, and CurvedBox Murnaghan-EOS ALA) executed concurrently across
#       `Threads.@spawn` tasks: zero exceptions, zero cross-contamination of
#       DEFAULT_CONTEXT or sibling contexts, and BITWISE IEEE identity against
#       serial single-threaded reference runs.
#   (c) Cold-cache intra-solve threaded mapped energy assembly (with EV) and
#       mapped BFBT/MG solves under concurrent custom contexts (UPG-014/015).

using Test
using QuaST

function _g302_job1_box_amr_composite(; profile::Bool=true, pdiag::Bool=true)
    qt = Quadtree(3; Lx=1.0)
    for lf in collect(qt.leaves)
        refine!(qt, lf)
    end
    for lf in collect(qt.leaves)
        refine!(qt, lf)
    end
    sq = make_semquad(qt, 2)
    pr = Params(Ra=1.0e4, eta_law=:composite,
                comp_Ad=1.0e2, comp_Ed=2.0, comp_As=1.0e-1, comp_Es=3.0,
                comp_n=3.0, eta_T0=0.5, eta_min=1.0e-2, eta_max=1.0e2,
                bc=:free)
    th0 = [0.05 * sin(pi * y) * cos(pi * x) for (x, y) in sq.coords]
    return run_semquad_simulation(qt, pr, th0; p=2, dt0=2.0e-4, maxsteps=4,
                                  linear=:direct, amr_every=2, refine_frac=0.2,
                                  coarsen_frac=0.1, max_leaves=48,
                                  maxpic=2, pic_tol=1.0e-6,
                                  profile_steps=profile, pic_diag=pdiag,
                                  verbose=false)
end

function _g302_job2_box_mg_bfbt()
    qt = Quadtree(3; Lx=1.5)
    for lf in collect(qt.leaves)
        refine!(qt, lf)
    end
    for lf in collect(qt.leaves)
        refine!(qt, lf)
    end
    sq = make_semquad(qt, 2)
    pr = Params(Ra=1.0e4, eta_law=:expT, deta_T=1.0e3, bc=:free)
    th0 = [0.05 * sin(pi * y) * cos(pi * x / 1.5) for (x, y) in sq.coords]
    return run_semquad_simulation(qt, pr, th0; p=2, dt0=2.0e-4, maxsteps=4,
                                  linear=:mg, mg_operator=:matrixfree,
                                  mg_threads=1, mg_tol=1.0e-8,
                                  amr_every=2, refine_frac=0.2,
                                  max_leaves=48, profile_steps=false,
                                  pic_diag=false, verbose=false)
end

function _g302_job3_annulus_maxwell_tracers()
    g = PolarAnnulus(1.22, 2.22, 2.0 * pi; seam=:periodic)
    qt = Quadtree(2; cells_x=1, cells_y=4, seam=:periodic)
    for lf in collect(qt.leaves)
        refine!(qt, lf)
    end
    sq = make_semquad(qt, 2; geom=g)
    pr = Params(Ra=1.0e3, eta_law=:expT, deta_T=10.0, bc=:free,
                shear_modulus=10.0, maxwell_corotation=:exact,
                comp_B=0.2, deta_C=2.0)
    th0 = [0.05 * sin(pi * (hypot(x, y) - 1.22)) * cos(4.0 * atan(y, x))
           for (x, y) in sq.coords]
    sw = init_tracers(sq, (x, y) -> hypot(x, y) < 1.72 ? 1.0 : 0.0;
                      per_leaf=4, placement=:regular)
    return run_semquad_simulation(qt, pr, th0; p=2, geom=g, dt0=2.0e-4,
                                  maxsteps=4, linear=:direct,
                                  tracers=sw, tracer_scheme=:rk2,
                                  profile_steps=true, verbose=false)
end

function _g302_job4_curved_ala()
    g = CurvedBox(0.08, 1.0)
    qt = Quadtree(2)
    for lf in collect(qt.leaves)
        refine!(qt, lf)
    end
    for lf in collect(qt.leaves)
        refine!(qt, lf)
    end
    sq = make_semquad(qt, 2; geom=g)
    rs = SemRefState(Tsurf=0.091, alpha=0.25, cp=1.0, g=1.0, rho0=1.0,
                     eos=:murnaghan, nz=65, K0=2.0, K0prime=4.0)
    pr = Params(Ra=1.0e4, eta_law=:expT, deta_T=1.0, bc=:free,
                refstate=rs, Di=0.25, heating_adiabatic=true,
                heating_dissipation=true, rho_ref_weight=true,
                compress_p=true, compress_gamma=1.0,
                Twall_top=0.091, Twall_bot=1.091)
    th0 = [begin
        h = height(g, x, y)
        (1.091 - h) - semquad_base_T(pr, g, x, y) +
        0.03 * sin(pi * h) * cos(pi * x)
    end for (x, y) in sq.coords]
    return run_semquad_simulation(qt, pr, th0; p=2, geom=g, dt0=2.0e-4,
                                  maxsteps=4, linear=:direct,
                                  mass_form=:anelastic,
                                  profile_steps=true, verbose=false)
end

function _g302_assert_bitwise(a, b)
    @test reinterpret(UInt64, a.theta) == reinterpret(UInt64, b.theta)
    @test reinterpret(UInt64, a.ux) == reinterpret(UInt64, b.ux)
    @test reinterpret(UInt64, a.uz) == reinterpret(UInt64, b.uz)
    @test reinterpret(UInt64, a.pv) == reinterpret(UInt64, b.pv)
    @test length(a.history) == length(b.history)
    @test all(k -> reinterpret(UInt64, a.history[k]) == reinterpret(UInt64, b.history[k]),
              eachindex(a.history))
    @test a.qt.leaves == b.qt.leaves
    if a.tracers !== nothing
        @test reinterpret(UInt64, a.tracers.x) == reinterpret(UInt64, b.tracers.x)
        @test reinterpret(UInt64, a.tracers.y) == reinterpret(UInt64, b.tracers.y)
        @test reinterpret(UInt64, vec(a.tracers.C)) == reinterpret(UInt64, vec(b.tracers.C))
    end
end

@testset "G302: Reentrant SolverContext & concurrent multi-threaded runs (Stage U4)" begin
    @testset "(a) Default aliasing, nesting, exception safety & reset" begin
        @test current_context() === QuaST.DEFAULT_CONTEXT
        @test QuaST.DEFAULT_CONTEXT.last_residual === LAST_SEMSTOKES_RESIDUAL
        @test QuaST.DEFAULT_CONTEXT.geom_cache === QuaST.SEMQUAD_GEOM_CACHE
        @test QuaST.DEFAULT_CONTEXT.local_balance === LOCAL_BALANCE
        @test QuaST.DEFAULT_CONTEXT.mg_level_stats === SEMQUAD_MG_LEVEL_STATS
        @test QuaST.DEFAULT_CONTEXT.step_profile === SEMQUAD_STEP_PROFILE
        @test QuaST.DEFAULT_CONTEXT.pic_diag === SEMQUAD_PIC_DIAG

        c1 = SolverContext()
        c2 = SolverContext()
        @test c1 !== QuaST.DEFAULT_CONTEXT
        @test c1.last_residual !== LAST_SEMSTOKES_RESIDUAL
        @test c1.geom_cache !== QuaST.SEMQUAD_GEOM_CACHE
        @test c1.local_balance !== LOCAL_BALANCE

        # Nesting + exception restoration
        with_solver_context(c1) do
            @test current_context() === c1
            c1.last_residual[] = 0.123
            @test_throws ErrorException with_solver_context(c2) do
                @test current_context() === c2
                c2.last_residual[] = 0.456
                error("expected inner boom")
            end
            @test current_context() === c1
            @test c1.last_residual[] == 0.123
        end
        @test current_context() === QuaST.DEFAULT_CONTEXT
        @test c2.last_residual[] == 0.456
        reset_solver_context!(c2)
        @test c2.last_residual[] == 0.0
        @test isempty(c2.geom_cache) && isempty(c2.mg_cache)
    end

    @testset "(b) Concurrent multi-threaded runs match serial refs bitwise" begin
        # Serial references in fresh isolated contexts
        ref_ctxs = [SolverContext() for _ in 1:4]
        ref1 = with_solver_context(() -> _g302_job1_box_amr_composite(profile=true, pdiag=true), ref_ctxs[1])
        ref2 = with_solver_context(_g302_job2_box_mg_bfbt, ref_ctxs[2])
        ref3 = with_solver_context(_g302_job3_annulus_maxwell_tracers, ref_ctxs[3])
        ref4 = with_solver_context(_g302_job4_curved_ala, ref_ctxs[4])

        @test length(ref_ctxs[1].step_profile[]) == 4
        @test length(ref_ctxs[1].pic_diag[]) == 4
        @test ref_ctxs[2].step_profile[] === nothing
        @test length(ref_ctxs[3].step_profile[]) == 4
        @test length(ref_ctxs[4].step_profile[]) == 4

        # Record sentinel values on DEFAULT_CONTEXT to prove zero leakage
        sentinel_res = -42.25
        LAST_SEMSTOKES_RESIDUAL[] = sentinel_res
        SEMQUAD_STEP_PROFILE[] = :untouched_sentinel
        SEMQUAD_PIC_DIAG[] = :untouched_pic_sentinel
        k_before = SEMSTOKES_K_ASSEMBLIES[]
        p_builds_before = SEMSTOKES_PRESSURE_BUILDS[]

        # Launch 8 concurrent tasks (two waves of all 4 jobs simultaneously,
        # mixing profile_steps=true/false and pic_diag=true/false!)
        ctxs = [SolverContext() for _ in 1:8]
        tasks = Task[
            Threads.@spawn(with_solver_context(() -> _g302_job1_box_amr_composite(profile=true, pdiag=true), ctxs[1])),
            Threads.@spawn(with_solver_context(_g302_job2_box_mg_bfbt, ctxs[2])),
            Threads.@spawn(with_solver_context(_g302_job3_annulus_maxwell_tracers, ctxs[3])),
            Threads.@spawn(with_solver_context(_g302_job4_curved_ala, ctxs[4])),
            Threads.@spawn(with_solver_context(() -> _g302_job1_box_amr_composite(profile=false, pdiag=false), ctxs[5])),
            Threads.@spawn(with_solver_context(_g302_job2_box_mg_bfbt, ctxs[6])),
            Threads.@spawn(with_solver_context(_g302_job3_annulus_maxwell_tracers, ctxs[7])),
            Threads.@spawn(with_solver_context(_g302_job4_curved_ala, ctxs[8])),
        ]
        results = fetch.(tasks)

        _g302_assert_bitwise(results[1], ref1)
        _g302_assert_bitwise(results[2], ref2)
        _g302_assert_bitwise(results[3], ref3)
        _g302_assert_bitwise(results[4], ref4)
        _g302_assert_bitwise(results[5], ref1)
        _g302_assert_bitwise(results[6], ref2)
        _g302_assert_bitwise(results[7], ref3)
        _g302_assert_bitwise(results[8], ref4)

        # Verify each context owns its own diagnostics without cross-talk
        @test length(ctxs[1].step_profile[]) == 4
        @test length(ctxs[1].pic_diag[]) == 4
        @test ctxs[5].step_profile[] === nothing
        @test ctxs[5].pic_diag[] === nothing
        @test ctxs[2].pressure_builds[] == ref_ctxs[2].pressure_builds[]
        @test ctxs[6].pressure_builds[] == ref_ctxs[2].pressure_builds[]
        @test !isempty(ctxs[3].geom_cache) && !isempty(ctxs[4].geom_cache)
        @test isempty(ctxs[1].geom_cache) && isempty(ctxs[2].geom_cache)

        # Verify DEFAULT_CONTEXT was completely untouched!
        @test LAST_SEMSTOKES_RESIDUAL[] == sentinel_res
        @test SEMQUAD_STEP_PROFILE[] === :untouched_sentinel
        @test SEMQUAD_PIC_DIAG[] === :untouched_pic_sentinel
        @test SEMSTOKES_K_ASSEMBLIES[] == k_before
        @test SEMSTOKES_PRESSURE_BUILDS[] == p_builds_before

        # Restore clean DEFAULT_CONTEXT sentinels
        LAST_SEMSTOKES_RESIDUAL[] = 0.0
        SEMQUAD_STEP_PROFILE[] = nothing
        SEMQUAD_PIC_DIAG[] = nothing

        # Also test `run_semquad_simulation(...; context=ctx)` keyword shortcut
        ctx_kw = SolverContext()
        qt_kw = Quadtree(2)
        for lf in collect(qt_kw.leaves); refine!(qt_kw, lf); end
        sq_kw = make_semquad(qt_kw, 2)
        pr_kw = Params(Ra=1.0e3, eta_law=:expT, deta_T=1.0, bc=:free)
        th_kw = [0.05 * sin(pi * y) * cos(pi * x) for (x, y) in sq_kw.coords]
        r_kw = run_semquad_simulation(qt_kw, pr_kw, th_kw; dt0=1.0e-3, tstop=1.0,
                                      maxsteps=2, linear=:direct, profile_steps=true,
                                      context=ctx_kw, verbose=false)
        @test length(r_kw.history) == 2
        @test length(ctx_kw.step_profile[]) == 2
        @test SEMQUAD_STEP_PROFILE[] === nothing
    end

    @testset "(c) Cold-cache intra-solve threaded mapped assembly & BFBT (UPG-014/015)" begin
        g = PolarAnnulus(1.22, 2.22, 2.0 * pi; seam=:periodic)
        qt = Quadtree(2; cells_x=1, cells_y=4, seam=:periodic)
        for lf in collect(qt.leaves); refine!(qt, lf); end
        ss = make_semstokes(qt, 2; geom=g)
        sq = ss.su
        pr = Params(Ra=1.0e3, eta_law=:expT, deta_T=1.0e3, bc=:free)
        th = [0.05 * sin(pi * (hypot(x, y) - 1.22)) * cos(4.0 * atan(y, x))
              for (x, y) in sq.coords]
        ux = [-0.1 * y for (_, y) in sq.coords]
        uz = [0.1 * x for (x, _) in sq.coords]
        eta_f = (x, y) -> exp(-log(1.0e3) * (0.5 + 0.2 * (2.22 - hypot(x, y))))

        # Serial reference
        evg = QuaST.SEMEVGlobals(0.0, 1.0, 0.5, 0.25, 1.0, 0.5)
        c_ser = SolverContext()
        _, _, _, F_s = with_solver_context(c_ser) do
            assemble_semquad_energy(sq, qt, pr, ux, uz; theta=th, theta_prev=th,
                                    dt=1.0e-3, ev=0.5, evg=evg, assemble_threads=1)
        end
        u_s, pv_s = with_solver_context(c_ser) do
            solve_semquad_stokes_var(ss, qt, eta_f, (x, y) -> 0.0, (x, y) -> 0.0,
                                     (x, y) -> 0.0, (x, y) -> 0.0;
                                     bc=:free, linear=:mg, mg_operator=:matrixfree,
                                     mg_threads=1, mg_tol=1.0e-9, assemble_threads=1)
        end

        # Two concurrent cold-cache tasks each running threaded mapped assembly (ev>0) + BFBT
        n_def_geom = length(QuaST.SEMQUAD_GEOM_CACHE)
        nt_req = max(2, min(4, Threads.nthreads()))
        c_t1 = SolverContext()
        c_t2 = SolverContext()
        t1 = Threads.@spawn with_solver_context(c_t1) do
            e_res = assemble_semquad_energy(sq, qt, pr, ux, uz; theta=th, theta_prev=th,
                                            dt=1.0e-3, ev=0.5, evg=evg,
                                            assemble_threads=nt_req)
            s_res = solve_semquad_stokes_var(ss, qt, eta_f, (x, y) -> 0.0, (x, y) -> 0.0,
                                             (x, y) -> 0.0, (x, y) -> 0.0;
                                             bc=:free, linear=:mg, mg_operator=:matrixfree,
                                             mg_threads=1, mg_tol=1.0e-9, assemble_threads=nt_req)
            (e_res, s_res)
        end
        t2 = Threads.@spawn with_solver_context(c_t2) do
            e_res = assemble_semquad_energy(sq, qt, pr, ux, uz; theta=th, theta_prev=th,
                                            dt=1.0e-3, ev=0.5, evg=evg,
                                            assemble_threads=nt_req)
            s_res = solve_semquad_stokes_var(ss, qt, eta_f, (x, y) -> 0.0, (x, y) -> 0.0,
                                             (x, y) -> 0.0, (x, y) -> 0.0;
                                             bc=:free, linear=:mg, mg_operator=:matrixfree,
                                             mg_threads=1, mg_tol=1.0e-9, assemble_threads=nt_req)
            (e_res, s_res)
        end
        (e1, s1) = fetch(t1)
        (e2, s2) = fetch(t2)

        @test maximum(abs.(e1[4] .- F_s)) < 1.0e-12
        @test maximum(abs.(e2[4] .- F_s)) < 1.0e-12
        @test maximum(abs.(s1[1] .- u_s)) < 1.0e-7
        @test maximum(abs.(s2[1] .- u_s)) < 1.0e-7
        @test length(QuaST.SEMQUAD_GEOM_CACHE) == n_def_geom
        @test !isempty(c_t1.geom_cache) && !isempty(c_t2.geom_cache)
    end
end
