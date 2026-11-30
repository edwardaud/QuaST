# G305 (Stage U5 Part 2): time-dependent boundary/field closures (x, y, t) and
# Params-driven Neumann (:flux) / Robin (:robin) thermal boundary conditions.

using Test, QuaST, LinearAlgebra

@testset "G305 time-dependent BCs (x,y,t) and Neumann/Robin thermal BCs" begin

    # -----------------------------------------------------------------------
    # (a) Time-dependent Stokes BCs (x, y, t) — direct solver, driver, parity,
    #     and bitwise invariance of 2-arg closures
    # -----------------------------------------------------------------------
    @testset "G305 (a) Time-dependent BCs (x, y, t)" begin
        qt = Quadtree(2; cells_x=2, cells_y=2)
        for lf in collect(qt.leaves)
            refine!(qt, lf)
        end
        balance!(qt)
        ss = make_semstokes(qt, 2)
        sq = ss.su
        z2 = (x, y) -> 0.0
        o2 = (x, y) -> 1.0

        # 1. Direct solve_semquad_stokes_var with 3-arg wall_u(x, y, t) &
        #    wall_un(x, y, t) (exact Couette flow u = ((2+3t)y, 0) on rigid box)
        wbc_c = (:rigid, :rigid, :rigid, :rigid)
        wu_t = ((x, y, t) -> 0.0, (x, y, t) -> 0.0,
                (x, y, t) -> 0.0, (x, y, t) -> 2.0 + 3.0 * t)
        wun_c = ((x, y, t) -> (2.0 + 3.0 * t) * y,
                 (x, y, t) -> (2.0 + 3.0 * t) * y, nothing, nothing)
        for tv in (0.0, 0.5, 1.25)
            u, _, _, _, _ = solve_semquad_stokes_var(
                ss, qt, o2, z2, z2, z2, z2;
                bc=:free, wall_bc=wbc_c, wall_u=wu_t, wall_un=wun_c,
                t=tv, linear=:direct)
            Utop = 2.0 + 3.0 * tv
            ux_ex = [Utop * y for (_, y) in sq.coords]
            @test maximum(abs, u[1:sq.N] .- ux_ex) < 1.0e-12
            @test maximum(abs, u[(sq.N + 1):(2 * sq.N)]) < 1.0e-12
        end

        # 2. Direct solve_semquad_stokes_var with 3-arg wall_t(x, y, t) (exact
        #    shear-traction Couette u = ((1+2t)y, 0): sigma_xy = 1+2t gives
        #    t_z = -(1+2t) on xminus, +(1+2t) on xplus, t_x = +(1+2t) on yplus)
        wbc_tr = (:free, :open, :rigid, :free)
        wt_t = ((x, y, t) -> -(1.0 + 2.0 * t), (x, y, t) -> 1.0 + 2.0 * t,
                nothing, (x, y, t) -> 1.0 + 2.0 * t)
        wun_tr = ((x, y, t) -> (1.0 + 2.0 * t) * y, nothing, nothing, nothing)
        for tv in (0.0, 0.75)
            u, _, _, _, _ = solve_semquad_stokes_var(
                ss, qt, o2, z2, z2, z2, z2;
                bc=:free, wall_bc=wbc_tr, wall_un=wun_tr, wall_t=wt_t,
                t=tv, linear=:direct)
            ux_ex = [(1.0 + 2.0 * tv) * y for (_, y) in sq.coords]
            @test maximum(abs, u[1:sq.N] .- ux_ex) < 1.0e-12
        end

        # 3. Direct solve_semquad_stokes_var with 3-arg wall_un(x, y, t) &
        #    wall_tn(x, y, t) on an open-wall plug channel
        wbc_open = (:free, :open, :free, :free)
        wun_t = ((x, y, t) -> 1.0 + t, nothing, nothing, nothing)
        wtn_t = (nothing, (x, y, t) -> -(0.5 + 2.0 * t), nothing, nothing)
        u_o, p_o, _, _, _ = solve_semquad_stokes_var(
            ss, qt, o2, z2, z2, z2, z2;
            bc=:free, wall_bc=wbc_open, wall_un=wun_t, wall_tn=wtn_t,
            t=0.4, linear=:direct)
        @test maximum(abs, u_o[1:sq.N] .- 1.4) < 1.0e-11
        @test maximum(abs, p_o .- 1.3) < 1.0e-11

        # 4. Guard against non-finite t
        @test_throws ArgumentError solve_semquad_stokes_var(
            ss, qt, o2, z2, z2, z2, z2; bc=:free, t=NaN)
        @test_throws ArgumentError solve_semquad_stokes_var(
            ss, qt, o2, z2, z2, z2, z2; bc=:free, t=Inf)

        # 5. Driver run_semquad_simulation with time-dependent wall_u/wall_un(x, y, t)
        pr_drv = Params(Ra=0.0, H=0.0, eta_law=:expT, deta_T=1.0,
                        bc=:free, wall_bc=wbc_c,
                        wall_u=((x, y, t) -> 0.0, (x, y, t) -> 0.0,
                                (x, y, t) -> 0.0, (x, y, t) -> 1.0 + 4.0 * t),
                        wall_un=((x, y, t) -> (1.0 + 4.0 * t) * y,
                                 (x, y, t) -> (1.0 + 4.0 * t) * y,
                                 nothing, nothing))
        step_errs = Float64[]
        cb = st -> begin
            Utop = 1.0 + 4.0 * st.t
            ex = [Utop * y for (_, y) in st.sq.coords]
            push!(step_errs, maximum(abs, st.ux .- ex))
        end
        r_drv = run_semquad_simulation(qt, pr_drv, zeros(sq.N); p=2,
                                       maxsteps=3, tstop=0.35, dt0=0.1,
                                       dtmax=0.1, cfl=0.0, amr_every=0,
                                       linear=:direct, maxpic=1,
                                       callback=cb, verbose=false)
        @test length(step_errs) == 3
        @test all(e -> e < 1.0e-11, step_errs)
        @test r_drv.t ≈ 0.3 atol = 1.0e-14
        @test maximum(abs, r_drv.ux .- [(1.0 + 4.0 * r_drv.t) * y for (_, y) in sq.coords]) < 1.0e-11

        # 6. Driver with time-dependent eta_multiplier(x, y, t) & rho_multiplier(x, y, t)
        #    on both :picard and :newton (linear=:mg)
        th0 = [0.05 * sinpi(y) * cospi(x) for (x, y) in sq.coords]
        pr_tmul = Params(Ra=1.0e4, H=0.0, eta_law=:expT, deta_T=5.0, bc=:free,
                         eta_multiplier=(x, y, t) -> 1.0 + 500.0 * t,
                         rho_multiplier=(x, y, t) -> 1.0 + 200.0 * t)
        pr_t0 = Params(Ra=1.0e4, H=0.0, eta_law=:expT, deta_T=5.0, bc=:free,
                       eta_multiplier=(x, y) -> 1.0,
                       rho_multiplier=(x, y) -> 1.0)
        rt_pic = run_semquad_simulation(qt, pr_tmul, copy(th0); p=2,
                                        maxsteps=2, tstop=2.0e-3, dt0=1.0e-3,
                                        dtmax=1.0e-3, cfl=0.0, amr_every=0,
                                        linear=:direct, maxpic=30, pic_tol=1.0e-9,
                                        pic_mode=:picard, verbose=false)
        rt_new = run_semquad_simulation(qt, pr_tmul, copy(th0); p=2,
                                        maxsteps=2, tstop=2.0e-3, dt0=1.0e-3,
                                        dtmax=1.0e-3, cfl=0.0, amr_every=0,
                                        linear=:mg, maxpic=20, pic_tol=1.0e-9,
                                        pic_mode=:newton, pic_diag=true,
                                        verbose=false)
        diag_tnew = copy(SEMQUAD_PIC_DIAG[])
        rt_frz = run_semquad_simulation(qt, pr_t0, copy(th0); p=2,
                                        maxsteps=2, tstop=2.0e-3, dt0=1.0e-3,
                                        dtmax=1.0e-3, cfl=0.0, amr_every=0,
                                        linear=:direct, maxpic=30, pic_tol=1.0e-9,
                                        pic_mode=:picard, verbose=false)
        @test all(d -> !d.fallback, diag_tnew)
        @test maximum(abs, rt_new.theta .- rt_pic.theta) < 1.0e-7
        @test maximum(abs, rt_new.ux .- rt_pic.ux) < 1.0e-5 * max(1.0, maximum(abs, rt_pic.ux))
        # Time-dependent multipliers genuinely change the flow relative to frozen t=0
        @test maximum(abs, rt_pic.ux .- rt_frz.ux) > 0.05 * maximum(abs, rt_frz.ux)

        # 7. Bitwise invariance for 2-arg closures
        wbc_2 = (:free, :free, :rigid, :rigid)
        u2_a, p2_a, _, _, _ = solve_semquad_stokes_var(
            ss, qt, o2, z2, (x, y) -> 100.0 * sinpi(y), z2, z2;
            bc=:free, wall_bc=wbc_2,
            wall_u=(nothing, nothing, z2, (x, y) -> 1.5), linear=:direct)
        u2_b, p2_b, _, _, _ = solve_semquad_stokes_var(
            ss, qt, o2, z2, (x, y) -> 100.0 * sinpi(y), z2, z2;
            bc=:free, wall_bc=wbc_2,
            wall_u=(nothing, nothing, z2, (x, y) -> 1.5), t=99.0, linear=:direct)
        @test u2_a == u2_b
        @test p2_a == p2_b
    end

    # -----------------------------------------------------------------------
    # (b) CartesianBox steady Neumann (:flux) and Robin (:robin) conduction +
    #     semquad_nu_cbf accuracy
    # -----------------------------------------------------------------------
    @testset "G305 (b) CartesianBox Neumann (:flux) & Robin (:robin) exact conduction" begin
        qt = Quadtree(2; cells_x=3, cells_y=2, Lx=1.5)
        for lf in collect(qt.leaves)
            refine!(qt, lf)
        end
        balance!(qt)
        sq = make_semquad(qt, 2)
        z = zeros(sq.N)

        # 1. Bottom :fixed (T=1), Top :flux (qwall_top = 2.5) -> T(y) = 1 - 2.5 y
        pr1 = Params(Ra=0.0, H=0.0, bot_thermal=:fixed, Twall_bot=1.0,
                     top_thermal=:flux, qwall_top=2.5)
        th1 = solve_semquad_energy(sq, qt, pr1, z, z, z, z, 1.0e12, 1.0e12, true)
        T1 = [semquad_base_T(pr1, y) + th1[i] for (i, (_, y)) in enumerate(sq.coords)]
        T1_ex = [1.0 - 2.5 * y for (_, y) in sq.coords]
        @test maximum(abs, T1 .- T1_ex) < 1.0e-10
        nut1, nub1 = semquad_nu_cbf(sq, qt, pr1, th1, z, z)
        @test nut1 ≈ 2.5 atol = 1.0e-10
        @test nub1 ≈ 2.5 atol = 1.0e-10

        # 2. Top :fixed (T=0), Bottom :flux (inward flux 1.75 => qwall_bot = -1.75),
        #    internal heating H = 2.0 -> T(y) = -y^2 - 1.75 y + 2.75
        pr2 = Params(Ra=0.0, H=2.0, top_thermal=:fixed, Twall_top=0.0,
                     bot_thermal=:flux, qwall_bot=-1.75)
        th2 = solve_semquad_energy(sq, qt, pr2, z, z, z, z, 1.0e12, 1.0e12, true)
        T2 = [semquad_base_T(pr2, y) + th2[i] for (i, (_, y)) in enumerate(sq.coords)]
        T2_ex = [-y^2 - 1.75 * y + 2.75 for (_, y) in sq.coords]
        @test maximum(abs, T2 .- T2_ex) < 1.0e-10
        nut2, nub2 = semquad_nu_cbf(sq, qt, pr2, th2, z, z)
        @test nut2 ≈ 3.75 atol = 1.0e-10
        @test nub2 ≈ 1.75 atol = 1.0e-10

        # 3. Bottom :fixed (T=1), Top :robin (alpha=3, Twall_top=0, qwall_top=0.5)
        #    -> T(y) = 1 - 0.875 y
        pr3 = Params(Ra=0.0, H=0.0, bot_thermal=:fixed, Twall_bot=1.0,
                     top_thermal=:robin, robin_alpha_top=3.0, Twall_top=0.0,
                     qwall_top=0.5)
        th3 = solve_semquad_energy(sq, qt, pr3, z, z, z, z, 1.0e12, 1.0e12, true)
        T3 = [semquad_base_T(pr3, y) + th3[i] for (i, (_, y)) in enumerate(sq.coords)]
        T3_ex = [1.0 - 0.875 * y for (_, y) in sq.coords]
        @test maximum(abs, T3 .- T3_ex) < 1.0e-10
        nut3, nub3 = semquad_nu_cbf(sq, qt, pr3, th3, z, z)
        @test nut3 ≈ 0.875 atol = 1.0e-10
        @test nub3 ≈ 0.875 atol = 1.0e-10

        # 4. Both walls :robin (alpha_bot=4, Twall_bot=1; alpha_top=2, Twall_top=0)
        #    -> T(y) = 6/7 - (4/7) y
        pr4 = Params(Ra=0.0, H=0.0,
                     bot_thermal=:robin, robin_alpha_bot=4.0, Twall_bot=1.0,
                     top_thermal=:robin, robin_alpha_top=2.0, Twall_top=0.0)
        th4 = solve_semquad_energy(sq, qt, pr4, z, z, z, z, 1.0e12, 1.0e12, true)
        T4 = [semquad_base_T(pr4, y) + th4[i] for (i, (_, y)) in enumerate(sq.coords)]
        T4_ex = [6.0 / 7.0 - (4.0 / 7.0) * y for (_, y) in sq.coords]
        @test maximum(abs, T4 .- T4_ex) < 1.0e-10
        nut4, nub4 = semquad_nu_cbf(sq, qt, pr4, th4, z, z)
        @test nut4 ≈ 4.0 / 7.0 atol = 1.0e-10
        @test nub4 ≈ 4.0 / 7.0 atol = 1.0e-10
    end

    # -----------------------------------------------------------------------
    # (c) Mapped PolarAnnulus radial conduction with :flux and :robin BCs
    # -----------------------------------------------------------------------
    @testset "G305 (c) PolarAnnulus Neumann (:flux) & Robin (:robin) radial conduction" begin
        R0, R1 = 1.22, 2.22
        g = PolarAnnulus(R0, R1, 2.0 * pi; seam=:periodic)
        qt = Quadtree(2; cells_x=1, cells_y=8, seam=:periodic)
        for _ in 1:2, lf in collect(qt.leaves)
            refine!(qt, lf)
        end
        balance!(qt)
        sq = make_semquad(qt, 2; geom=g)
        z = zeros(sq.N)

        # 1. Inner :fixed (T=1), outer :robin (alpha=2, Twall_top=0)
        alpha = 2.0
        pr_r = Params(Ra=0.0, H=0.0, bot_thermal=:fixed, Twall_bot=1.0,
                      top_thermal=:robin, robin_alpha_top=alpha, Twall_top=0.0)
        th_r = solve_semquad_energy(sq, qt, pr_r, z, z, z, z, 1.0e12, 1.0e12, true)
        A_ex = alpha / (1.0 / R1 + alpha * log(R1 / R0))
        T_r = [semquad_base_T(pr_r, g, x, y) + th_r[i] for (i, (x, y)) in enumerate(sq.coords)]
        T_r_ex = [1.0 - A_ex * log(hypot(x, y) / R0) for (x, y) in sq.coords]
        @test maximum(abs, T_r .- T_r_ex) < 1.0e-4
        nut_r, nub_r = semquad_nu_cbf(sq, qt, pr_r, th_r, z, z)
        nu_ex = A_ex * log(R1 / R0)
        @test nut_r ≈ nu_ex rtol = 1.0e-3
        @test nub_r ≈ nu_ex rtol = 1.0e-3

        # 2. Inner :fixed (T=1), outer :flux (qwall_top = 1.5)
        qtop = 1.5
        pr_f = Params(Ra=0.0, H=0.0, bot_thermal=:fixed, Twall_bot=1.0,
                      top_thermal=:flux, qwall_top=qtop)
        th_f = solve_semquad_energy(sq, qt, pr_f, z, z, z, z, 1.0e12, 1.0e12, true)
        Af = qtop * R1
        T_f = [semquad_base_T(pr_f, g, x, y) + th_f[i] for (i, (x, y)) in enumerate(sq.coords)]
        T_f_ex = [1.0 - Af * log(hypot(x, y) / R0) for (x, y) in sq.coords]
        @test maximum(abs, T_f .- T_f_ex) < 1.0e-4
        nut_f, nub_f = semquad_nu_cbf(sq, qt, pr_f, th_f, z, z)
        nu_f_ex = Af * log(R1 / R0)
        @test nut_f ≈ nu_f_ex rtol = 1.0e-3
        @test nub_f ≈ nu_f_ex rtol = 1.0e-3
    end

    # -----------------------------------------------------------------------
    # (d) Transient all-Neumann energy conservation, AMR wall preservation, and
    #     Newton-MG parity on Robin convection
    # -----------------------------------------------------------------------
    @testset "G305 (d) Transient all-Neumann conservation, AMR, and Newton-MG Robin" begin
        qt = Quadtree(2; cells_x=3, cells_y=2, Lx=1.5)
        for lf in collect(qt.leaves)
            refine!(qt, lf)
        end
        balance!(qt)
        sq = make_semquad(qt, 2)

        # 1. Transient all-Neumann global energy conservation:
        #    d<T>/dt = -qwall_top - qwall_bot + H = -1.5 - (-0.5) + 2.0 = +1.0
        pr_neu = Params(Ra=0.0, H=2.0, eta_law=:expT, deta_T=1.0,
                        top_thermal=:flux, qwall_top=1.5,
                        bot_thermal=:flux, qwall_bot=-0.5)
        T0_mean = semquad_mean_T(sq, qt, zeros(sq.N), pr_neu)
        r_neu = run_semquad_simulation(qt, pr_neu, zeros(sq.N); p=2,
                                       maxsteps=5, tstop=0.11, dt0=0.02,
                                       dtmax=0.02, cfl=0.0, amr_every=0,
                                       linear=:direct, maxpic=1, verbose=false)
        T_end_mean = semquad_mean_T(r_neu.ss.su, r_neu.qt, r_neu.theta, pr_neu)
        @test (T_end_mean - T0_mean) ≈ 1.0 * r_neu.t atol = 1.0e-10
        # Both walls evolved freely (nonzero perturbation on both walls)
        top_ids = [g for g in 1:r_neu.ss.su.N if r_neu.ss.su.coords[g][2] >= 1.0 - 1.0e-14]
        bot_ids = [g for g in 1:r_neu.ss.su.N if r_neu.ss.su.coords[g][2] <= 1.0e-14]
        @test maximum(abs, r_neu.theta[top_ids]) > 1.0e-3
        @test maximum(abs, r_neu.theta[bot_ids]) > 1.0e-3

        # 2. AMR preserves nonzero free :flux wall DOFs across initial_refine & amr_every=1
        pr_amr = Params(Ra=1.0e3, H=0.0, eta_law=:expT, deta_T=1.0,
                        bot_thermal=:fixed, Twall_bot=1.0,
                        top_thermal=:flux, qwall_top=2.5, bc=:free)
        for tmode in (:nodal, :l2)
            qt_a = Quadtree(3; cells_x=2, cells_y=2)
            for lf in collect(qt_a.leaves)
                refine!(qt_a, lf)
            end
            balance!(qt_a)
            sq_a = make_semquad(qt_a, 2)
            th_a0 = [-1.5 * y + 0.05 * sinpi(y) * cospi(x) for (x, y) in sq_a.coords]
            r_a = run_semquad_simulation(qt_a, pr_amr, th_a0; p=2,
                                         initial_refine=1, amr_every=1,
                                         max_level=3, maxsteps=3, tstop=3.0e-3,
                                         dt0=1.0e-3, dtmax=1.0e-3, cfl=0.0,
                                         transfer_mode=tmode, linear=:direct,
                                         maxpic=5, pic_tol=1.0e-7, verbose=false)
            top_a = [g for g in 1:r_a.ss.su.N if r_a.ss.su.coords[g][2] >= 1.0 - 1.0e-14]
            bot_a = [g for g in 1:r_a.ss.su.N if r_a.ss.su.coords[g][2] <= 1.0e-14]
            @test all(isfinite, r_a.theta)
            @test maximum(abs, r_a.theta[bot_a]) < 1.0e-12
            @test maximum(abs, r_a.theta[top_a]) > 0.5
        end

        # 3. Coupled convection with Robin top BC: Newton-MG matches Picard
        qt_r = Quadtree(2; cells_x=2, cells_y=2)
        for lf in collect(qt_r.leaves)
            refine!(qt_r, lf)
        end
        balance!(qt_r)
        sq_r = make_semquad(qt_r, 2)
        th_r0 = [0.05 * sinpi(y) * cospi(x) for (x, y) in sq_r.coords]
        pr_rob = Params(Ra=1.0e4, H=0.0, eta_law=:expT, deta_T=10.0, bc=:free,
                        bot_thermal=:fixed, Twall_bot=1.0,
                        top_thermal=:robin, robin_alpha_top=5.0, Twall_top=0.0)
        rr_pic = run_semquad_simulation(qt_r, pr_rob, copy(th_r0); p=2,
                                        maxsteps=2, tstop=2.0e-3, dt0=1.0e-3,
                                        dtmax=1.0e-3, cfl=0.0, amr_every=0,
                                        linear=:direct, maxpic=30, pic_tol=1.0e-9,
                                        pic_mode=:picard, verbose=false)
        rr_nmg = run_semquad_simulation(qt_r, pr_rob, copy(th_r0); p=2,
                                        maxsteps=2, tstop=2.0e-3, dt0=1.0e-3,
                                        dtmax=1.0e-3, cfl=0.0, amr_every=0,
                                        linear=:mg, maxpic=20, pic_tol=1.0e-9,
                                        pic_mode=:newton, pic_diag=true,
                                        verbose=false)
        @test all(d -> !d.fallback, SEMQUAD_PIC_DIAG[])
        @test maximum(abs, rr_nmg.theta .- rr_pic.theta) < 1.0e-7
        @test maximum(abs, rr_nmg.ux .- rr_pic.ux) < 1.0e-5 * max(1.0, maximum(abs, rr_pic.ux))
    end

    # -----------------------------------------------------------------------
    # (e) Validation guards and TOML card round-trip
    # -----------------------------------------------------------------------
    @testset "G305 (e) Validation guards and TOML card round-trip" begin
        @test_throws ArgumentError Params(top_thermal=:bogus)
        @test_throws ArgumentError Params(bot_thermal=:bogus)
        @test_throws ArgumentError Params(top_thermal=:flux, qwall_top=NaN)
        @test_throws ArgumentError Params(bot_thermal=:flux, qwall_bot=Inf)
        @test_throws ArgumentError Params(top_thermal=:robin, robin_alpha_top=-1.0)
        @test_throws ArgumentError Params(bot_thermal=:robin, robin_alpha_bot=-0.1)
        @test_throws ArgumentError Params(top_thermal=:fixed, qwall_top=1.0)
        @test_throws ArgumentError Params(bot_thermal=:fixed, robin_alpha_bot=1.0)
        @test_throws ArgumentError Params(top_thermal=:flux, robin_alpha_top=2.0)
        @test_throws ArgumentError Params(bot_thermal=:flux, robin_alpha_bot=2.0)

        # Steady all-Neumann refused; mixing flux_top kwarg with Params.top_thermal refused
        qt = Quadtree(2)
        sq = make_semquad(qt, 2)
        z = zeros(sq.N)
        pr_allflux = Params(top_thermal=:flux, qwall_top=1.0,
                            bot_thermal=:flux, qwall_bot=-1.0)
        @test_throws ArgumentError solve_semquad_energy(
            sq, qt, pr_allflux, z, z, z, z, Inf, Inf, true)
        @test_throws ArgumentError solve_semquad_energy(
            sq, qt, pr_allflux, z, z, z, z, 1.0e25, 1.0e25, true)
        pr_tf = Params(top_thermal=:flux, qwall_top=1.0)
        @test_throws ArgumentError solve_semquad_energy(
            sq, qt, pr_tf, z, z, z, z, 1.0, 1.0, true; flux_top=1.0)

        # TOML round-trip of all 6 thermal BC fields
        pr_rt = Params(Ra=1.0e4, H=1.5,
                       top_thermal=:robin, qwall_top=0.25, robin_alpha_top=3.5,
                       bot_thermal=:flux, qwall_bot=-1.2)
        tmp = tempname() * ".toml"
        try
            save_toml_card(tmp, pr_rt; geom=CartesianBox(1.5))
            card = load_toml_card(tmp)
            @test card.params.top_thermal === :robin
            @test card.params.bot_thermal === :flux
            @test card.params.qwall_top == 0.25
            @test card.params.qwall_bot == -1.2
            @test card.params.robin_alpha_top == 3.5
            @test card.params.robin_alpha_bot == 0.0
        finally
            isfile(tmp) && rm(tmp; force=true)
        end
    end
end
