# G304: Matrix-free Newton-Krylov + GMG (Fraters et al. 2019 SPD tangent,
# Eisenstat-Walker FGMRES), mapped Newton (PolarAnnulus), eta_ref/eta_multiplier
# parity, UPG-016 constrained residual exactness, and UPG-017 mapped latent JVP.

using Test, QuaST, LinearAlgebra, SparseArrays

@testset "G304 matrix-free Newton-MG, mapped Newton, and UPG-016/017" begin
    z2 = (x, y) -> 0.0

    # -----------------------------------------------------------------------
    # (a) Matrix-free Kgeo, Ktan, and Kp match sparse assembly to ~1e-12 on
    #     both AMR CartesianBox and periodic PolarAnnulus
    # -----------------------------------------------------------------------
    @testset "G304 (a) matrix-free Kgeo/Ktan/Kp exactness (box AMR + annulus)" begin
        # 1. 2:1-balanced AMR CartesianBox (hanging nodes present -> Cu'*Cu != I)
        qt = Quadtree(3; cells_x=2, cells_y=2)
        for lf in collect(qt.leaves)
            refine!(qt, lf)
        end
        refine!(qt, (1, 0, 0))
        refine!(qt, (1, 3, 3))
        balance!(qt)
        ss = make_semstokes(qt, 2)
        su, sp = ss.su, ss.sp
        nu = su.N

        u_base = vcat([sinpi(x) * cospi(y) + 0.2 * y for (x, y) in su.coords],
                      [-cospi(x) * sinpi(y) + 0.1 * x for (x, y) in su.coords])
        p_base = [0.5 * x - 0.3 * y + 1.0 for (x, y) in sp.coords]
        eta_fun = (x, y) -> 1.0 + 0.4 * sinpi(x) * cospi(y)
        geo_coef = (x, y, ed) -> -0.35 * eta_fun(x, y) / (ed + 0.2)
        dp_coef = (x, y, ed, pq) -> 0.15 / (ed + 0.5)

        for safety in (0.0, 0.05)
            sys = solve_semquad_stokes_var(ss, qt, eta_fun, z2, z2, z2, z2;
                                           bc=:free, linear=:direct,
                                           assemble_only=true,
                                           geo_u=u_base, geo_coef=geo_coef,
                                           geo_spd_safety=safety,
                                           dp_u=u_base, dp_pfield=p_base,
                                           dp_coef=dp_coef)
            op = semquad_kop(ss, qt)
            etav = QuaST.semquad_eta_lanes(op, semquad_eta_field(op, eta_fun))
            work = SemQuadKWork(op)
            geo = semquad_kgeo_data(op, u_base, geo_coef; etav=etav,
                                    geo_spd_safety=safety)
            kp = QuaST._semquad_kp_data(op, sp, u_base, p_base, dp_coef)
            @test geo.has_geo
            @test kp.has_kp

            v_full = [cos(1.3 * i) for i in 1:(2 * nu)]
            out_g = zeros(2 * nu)
            semquad_apply_Kgeo!(out_g, op, geo, v_full; scale=1.0)
            ref_g = sys.Kgeo * v_full
            @test norm(out_g - ref_g) / max(norm(ref_g), 1.0e-30) < 1.0e-12

            nf = size(sys.Cu, 2)
            v_red = [sin(0.7 * i) for i in 1:nf]
            out_t = zeros(nf)
            for s in (1.0, 0.5, 0.0)
                semquad_apply_Ktan_red!(out_t, op, sys.Cu, etav, geo, v_red, work;
                                        scale=s)
                ref_t = sys.Cu' * ((sys.K + s * sys.Kgeo) * (sys.Cu * v_red))
                @test norm(out_t - ref_t) / max(norm(ref_t), 1.0e-30) < 1.0e-12
            end

            nfp = size(sys.Cp, 2)
            xp = [sin(1.1 * i) for i in 1:nfp]
            out_kp = zeros(nf)
            QuaST._semquad_apply_Kp_red!(out_kp, op, sys.Cu, sys.Cp, kp, xp)
            ref_kp = sys.Kp_red * xp
            @test norm(out_kp - ref_kp) / max(norm(ref_kp), 1.0e-30) < 1.0e-12
        end

        # 2. Periodic curved PolarAnnulus (mapped sparse & matrix-free Kgeo/Kp)
        g_ann = PolarAnnulus(1.22, 2.22, 2.0 * pi; seam=:periodic)
        qt_a = Quadtree(2; cells_x=1, cells_y=8, seam=:periodic)
        for _ in 1:2, lf in collect(qt_a.leaves)
            refine!(qt_a, lf)
        end
        balance!(qt_a)
        ss_a = make_semstokes(qt_a, 2; geom=g_ann)
        su_a, sp_a = ss_a.su, ss_a.sp
        nua = su_a.N
        ua = vcat([0.1 * y * (x * x + y * y - 1.5) for (x, y) in su_a.coords],
                  [-0.1 * x * (x * x + y * y - 1.5) for (x, y) in su_a.coords])
        pa = [0.2 * x - 0.1 * y + 1.0 for (x, y) in sp_a.coords]
        sys_a = solve_semquad_stokes_var(ss_a, qt_a, eta_fun, z2, z2, z2, z2;
                                         bc=:free, linear=:direct,
                                         assemble_only=true,
                                         geo_u=ua, geo_coef=geo_coef,
                                         geo_spd_safety=0.05,
                                         dp_u=ua, dp_pfield=pa, dp_coef=dp_coef)
        op_a = semquad_kop(ss_a, qt_a)
        etav_a = QuaST.semquad_eta_lanes(op_a, semquad_eta_field(op_a, eta_fun))
        work_a = SemQuadKWork(op_a)
        geo_a = semquad_kgeo_data(op_a, ua, geo_coef; etav=etav_a,
                                  geo_spd_safety=0.05)
        kp_a = QuaST._semquad_kp_data(op_a, sp_a, ua, pa, dp_coef)
        @test geo_a.has_geo && kp_a.has_kp

        nfa = size(sys_a.Cu, 2)
        va_red = [cos(0.9 * i) for i in 1:nfa]
        out_ta = zeros(nfa)
        semquad_apply_Ktan_red!(out_ta, op_a, sys_a.Cu, etav_a, geo_a, va_red,
                                work_a; scale=1.0)
        ref_ta = sys_a.Cu' * ((sys_a.K + sys_a.Kgeo) * (sys_a.Cu * va_red))
        @test norm(out_ta - ref_ta) / max(norm(ref_ta), 1.0e-30) < 1.0e-12

        nfpa = size(sys_a.Cp, 2)
        xpa = [cos(0.7 * i) for i in 1:nfpa]
        out_kpa = zeros(nfa)
        QuaST._semquad_apply_Kp_red!(out_kpa, op_a, sys_a.Cu, sys_a.Cp, kp_a, xpa)
        ref_kpa = sys_a.Kp_red * xpa
        @test norm(out_kpa - ref_kpa) / max(norm(ref_kpa), 1.0e-30) < 1.0e-12
    end

    # -----------------------------------------------------------------------
    # (b) Matrix-free Newton-MG on composite-rheology & Drucker-Prager box
    #     (including AMR hanging nodes, verifying UPG-016)
    # -----------------------------------------------------------------------
    @testset "G304 (b) box matrix-free Newton-MG parity (composite + AMR + DP)" begin
        # 2:1-balanced AMR mesh with hanging nodes
        qt = Quadtree(3; cells_x=2, cells_y=2)
        for lf in collect(qt.leaves)
            refine!(qt, lf)
        end
        refine!(qt, (1, 0, 0))
        refine!(qt, (1, 1, 0))
        balance!(qt)
        ss = make_semstokes(qt, 2)
        th0 = [0.05 * sinpi(y) * cospi(x) for (x, y) in ss.su.coords]

        # 1. Calibrated composite rheology (G193 law) on 2:1-balanced AMR box
        ed193 = 9.210340371976184
        es193 = 12.0
        n193 = 3.0
        t0193 = 0.5
        pr_comp = Params(Ra=1.0e6, H=0.0, eta_law=:composite,
                         comp_Ad=exp(ed193 / (1.0 + t0193)), comp_Ed=ed193,
                         comp_Vd=0.0,
                         comp_As=1.0e-2 * exp(es193 / (n193 * (1.0 + t0193))),
                         comp_Es=es193, comp_Vs=0.0, comp_n=n193, eta_T0=t0193,
                         eta_min=1.0e-6, eta_max=1.0e4, bc=:free)
        r_dir = run_semquad_simulation(qt, pr_comp, copy(th0); p=2, maxsteps=2,
                                       tstop=2.0e-5, dt0=1.0e-5, dtmax=1.0e-5,
                                       amr_every=0, ev=0.0, advection=:skew,
                                       linear=:direct, maxpic=20, pic_tol=1.0e-6,
                                       pic_mode=:newton, newton_geo_safety=0.0,
                                       pic_diag=true, verbose=false)
        diag_dir = copy(SEMQUAD_PIC_DIAG[])
        r_mg = run_semquad_simulation(qt, pr_comp, copy(th0); p=2, maxsteps=2,
                                      tstop=2.0e-5, dt0=1.0e-5, dtmax=1.0e-5,
                                      amr_every=0, ev=0.0, advection=:skew,
                                      linear=:mg, mg_threads=1, maxpic=20,
                                      pic_tol=1.0e-6, pic_mode=:newton,
                                      newton_geo_safety=0.0,
                                      pic_diag=true, verbose=false)
        diag_mg = copy(SEMQUAD_PIC_DIAG[])
        r_pic = run_semquad_simulation(qt, pr_comp, copy(th0); p=2, maxsteps=2,
                                       tstop=2.0e-5, dt0=1.0e-5, dtmax=1.0e-5,
                                       amr_every=0, ev=0.0, advection=:skew,
                                       linear=:direct, maxpic=80, pic_tol=1.0e-8,
                                       pic_relax=0.5, pic_mode=:picard,
                                       verbose=false)
        @test all(isfinite, r_mg.theta) && all(isfinite, r_mg.ux)
        @test all(d -> !d.fallback, diag_dir)
        @test all(d -> !d.fallback, diag_mg)
        @test maximum(abs, r_mg.theta .- r_dir.theta) < 1.0e-6
        @test maximum(abs, r_mg.ux .- r_dir.ux) < 1.0e-5 * max(1.0, maximum(abs, r_dir.ux))
        @test maximum(abs, r_mg.theta .- r_pic.theta) < 1.0e-5

        # 2. Calibrated depth-dependent Drucker-Prager viscoplastic yield (G195
        #    law, exercises matrix-free Kgeo + Kp + SPD safety)
        pr_dp = Params(Ra=1.0e4, H=0.0, eta_law=:expT, deta_T=1.0e3,
                       yield_c=1.0, yield_phi=0.3, yield_taumax=1.0e6,
                       yield_eps_min=1.0e-8, yield_damper=1.0e-2,
                       eta_min=1.0e-4, eta_max=10.0, bc=:free,
                       yield_c_grad=0.5, yield_mu_grad=-0.15)
        rdp_dir = run_semquad_simulation(qt, pr_dp, copy(th0); p=2, maxsteps=2,
                                         tstop=1.0, dt0=1.0e-6, dtmax=1.0e-4,
                                         cfl=2.0, amr_every=0, ev=0.0,
                                         advection=:skew, linear=:direct,
                                         maxpic=20, pic_tol=1.0e-6,
                                         pic_mode=:newton, newton_maxit=12,
                                         newton_geo_safety=0.05,
                                         pic_diag=true, verbose=false)
        diag_dp_dir = copy(SEMQUAD_PIC_DIAG[])
        rdp_mg = run_semquad_simulation(qt, pr_dp, copy(th0); p=2, maxsteps=2,
                                        tstop=1.0, dt0=1.0e-6, dtmax=1.0e-4,
                                        cfl=2.0, amr_every=0, ev=0.0,
                                        advection=:skew, linear=:mg,
                                        mg_threads=1, maxpic=20, pic_tol=1.0e-6,
                                        pic_mode=:newton, newton_maxit=12,
                                        newton_geo_safety=0.05,
                                        pic_diag=true, verbose=false)
        diag_dp_mg = copy(SEMQUAD_PIC_DIAG[])
        @test all(isfinite, rdp_mg.theta) && all(isfinite, rdp_mg.ux)
        @test all(d -> !d.fallback, diag_dp_dir)
        @test all(d -> !d.fallback, diag_dp_mg)
        @test maximum(abs, rdp_mg.theta .- rdp_dir.theta) < 1.0e-6
        @test maximum(abs, rdp_mg.ux .- rdp_dir.ux) < 1.0e-5 * max(1.0, maximum(abs, rdp_dir.ux))
    end

    # -----------------------------------------------------------------------
    # (c) Mapped PolarAnnulus (periodic free-slip ring) Newton-direct & Newton-MG
    # -----------------------------------------------------------------------
    @testset "G304 (c) PolarAnnulus periodic ring Newton-direct & Newton-MG" begin
        g = PolarAnnulus(1.22, 2.22, 2.0 * pi; seam=:periodic)
        qt = Quadtree(2; cells_x=1, cells_y=8, seam=:periodic)
        for _ in 1:2, lf in collect(qt.leaves)
            refine!(qt, lf)
        end
        balance!(qt)
        ss = make_semstokes(qt, 2; geom=g)
        th0 = zeros(ss.su.N)
        pr = Params(Ra=1.0e3, H=0.0, eta_law=:expT, deta_T=100.0, bc=:free)

        ra_pic = run_semquad_simulation(qt, pr, copy(th0); p=2, geom=g,
                                        annulus_ic=:firedrake,
                                        maxsteps=2, tstop=2.0e-3,
                                        dt0=1.0e-3, dtmax=1.0e-3,
                                        linear=:direct, maxpic=30,
                                        pic_tol=1.0e-8, pic_mode=:picard,
                                        verbose=false)
        ra_dir = run_semquad_simulation(qt, pr, copy(th0); p=2, geom=g,
                                        annulus_ic=:firedrake,
                                        maxsteps=2, tstop=2.0e-3,
                                        dt0=1.0e-3, dtmax=1.0e-3,
                                        linear=:direct, maxpic=20,
                                        pic_tol=1.0e-7, pic_mode=:newton,
                                        pic_diag=true, verbose=false)
        ra_mg = run_semquad_simulation(qt, pr, copy(th0); p=2, geom=g,
                                       annulus_ic=:firedrake,
                                       maxsteps=2, tstop=2.0e-3,
                                       dt0=1.0e-3, dtmax=1.0e-3,
                                       linear=:mg, mg_threads=2, maxpic=20,
                                       pic_tol=1.0e-7, pic_mode=:newton,
                                       pic_diag=true, verbose=false)
        diag_ann_mg = copy(SEMQUAD_PIC_DIAG[])
        @test all(isfinite, ra_dir.theta) && all(isfinite, ra_mg.theta)
        @test all(d -> !d.fallback, diag_ann_mg)
        @test maximum(abs, ra_dir.theta .- ra_pic.theta) < 1.0e-6
        @test maximum(abs, ra_mg.theta .- ra_pic.theta) < 1.0e-6
        @test maximum(abs, ra_mg.ux .- ra_dir.ux) < 1.0e-5 * max(1.0, maximum(abs, ra_dir.ux))
        # Zero net solid-body rotation preserved on returned velocity
        S_mg, Q_mg = QuaST._semquad_rotation_moment(g, ss.su, vcat(ra_mg.ux, ra_mg.uz))
        @test abs(S_mg) / max(Q_mg, 1.0) < 1.0e-11
    end

    # -----------------------------------------------------------------------
    # (d) eta_ref scaling invariance & eta_multiplier parity on Newton-MG +
    #     UPG-017 mapped PolarAnnulus latent-heat JVP exactness
    # -----------------------------------------------------------------------
    @testset "G304 (d) eta_ref invariance, eta_multiplier parity & UPG-017" begin
        qt = Quadtree(2; cells_x=2, cells_y=2)
        for lf in collect(qt.leaves)
            refine!(qt, lf)
        end
        balance!(qt)
        ss = make_semstokes(qt, 2)
        th0 = [0.05 * sinpi(y) * cospi(x) for (x, y) in ss.su.coords]
        mul_fn = (x, y) -> 1.0 + 0.5 * exp(-20.0 * ((x - 0.5)^2 + (y - 0.5)^2))
        mul_fn5 = (x, y) -> 5.0 * mul_fn(x, y)

        pr1 = Params(Ra=1.0e4, H=0.0, eta_law=:expT, deta_T=10.0,
                     eta_ref=1.0, eta_multiplier=mul_fn, bc=:free)
        pr5 = Params(Ra=1.0e4, H=0.0, eta_law=:expT, deta_T=10.0,
                     eta_ref=5.0, eta_multiplier=mul_fn5, bc=:free)
        r1 = run_semquad_simulation(qt, pr1, copy(th0); p=2, maxsteps=2,
                                    tstop=2.0e-3, dt0=1.0e-3, dtmax=1.0e-3,
                                    linear=:mg, maxpic=15, pic_tol=1.0e-8,
                                    pic_mode=:newton, verbose=false)
        r5 = run_semquad_simulation(qt, pr5, copy(th0); p=2, maxsteps=2,
                                    tstop=2.0e-3, dt0=1.0e-3, dtmax=1.0e-3,
                                    linear=:mg, maxpic=15, pic_tol=1.0e-8,
                                    pic_mode=:newton, verbose=false)
        @test maximum(abs, r5.theta .- r1.theta) < 1.0e-7
        @test maximum(abs, r5.ux .- r1.ux) < 1.0e-6 * max(1.0, maximum(abs, r1.ux))

        # UPG-017: mapped PolarAnnulus latent-heat JVP vs finite difference
        g = PolarAnnulus(1.22, 2.22, 0.5 * pi; seam=:wall)
        qta = Quadtree(1; cells_x=1, cells_y=2, seam=:none)
        for lf in collect(qta.leaves)
            refine!(qta, lf)
        end
        balance!(qta)
        sqa = make_semquad(qta, 2; geom=g)
        pts = [PhaseTransition(0.5, 0.15, 0.05, 0.5, 180.0, 1.5, 0.08)]
        pra = Params(Ra=1.0e4, H=0.0, latent_mode=:per_phase, bc=:free)
        tha = [0.1 * sinpi(height(g, x, y)) * (1.0 + 0.3 * cos(atan(y, x)))
               for (x, y) in sqa.coords]
        dtha = [0.05 * sinpi(height(g, x, y)) * cos(atan(y, x))
                for (x, y) in sqa.coords]
        uxa = [0.2 * y + 0.15 * x for (x, y) in sqa.coords]
        uza = [-0.2 * x + 0.15 * y for (x, y) in sqa.coords]
        Md, Cd, Fd = assemble_semquad_energy_latent_jvp(sqa, qta, pra, pts,
                                                        dtha, tha, uxa, uza;
                                                        advection=:galerkin)
        eps_fd = 1.0e-5
        Mp, _, Cp, Fp = assemble_semquad_energy(sqa, qta, pra, uxa, uza;
                                                theta=tha,
                                                theta_lat=tha .+ eps_fd .* dtha,
                                                phases=pts, advection=:galerkin)
        Mm, _, Cm, Fm = assemble_semquad_energy(sqa, qta, pra, uxa, uza;
                                                theta=tha,
                                                theta_lat=tha .- eps_fd .* dtha,
                                                phases=pts, advection=:galerkin)
        dM_fd = (Mp - Mm) / (2 * eps_fd)
        dC_fd = (Cp - Cm) / (2 * eps_fd)
        dF_fd = (Fp - Fm) / (2 * eps_fd)
        @test norm(Md * tha - dM_fd * tha) / max(norm(dM_fd * tha), 1.0e-30) < 1.0e-6
        @test norm(Cd * tha - dC_fd * tha) / max(norm(dC_fd * tha), 1.0e-30) < 1.0e-6
        @test norm(Fd - dF_fd) / max(norm(dF_fd), 1.0e-30) < 1.0e-6

        # Stage V1: matrix-free Kgeo/Kp now support deviatoric=true (3-D tr/3)
        op_dev = semquad_kop(ss, qt; deviatoric=true)
        u_dev = zeros(2 * ss.su.N)
        kg_dev = semquad_kgeo_data(op_dev, u_dev, (x, y, ed) -> 0.0)
        @test !kg_dev.has_geo
        kp_dev = QuaST._semquad_kp_data(
            op_dev, ss.sp, u_dev, zeros(ss.sp.N), (x, y, ed, p) -> 0.0)
        @test !kp_dev.has_kp

        # UPG-022: CurvedBox with H != 0 keeps energy JVP strictly linear (J(0) == 0)
        gc = CurvedBox(0.1, 1.0)
        qtc = Quadtree(2; cells_x=2, cells_y=2)
        for lf in collect(qtc.leaves)
            refine!(qtc, lf)
        end
        balance!(qtc)
        ssc = make_semstokes(qtc, 2; geom=gc)
        thc0 = [0.05 * sinpi(height(gc, x, y)) * cospi(x) for (x, y) in ssc.su.coords]
        prc_h = Params(Ra=1.0e3, H=2.0, eta_law=:expT, deta_T=5.0, bc=:free)
        rc_pic = run_semquad_simulation(qtc, prc_h, copy(thc0); p=2, geom=gc,
                                        maxsteps=2, tstop=2.0e-3, dt0=1.0e-3,
                                        dtmax=1.0e-3, cfl=0.0, linear=:direct,
                                        maxpic=30, pic_tol=1.0e-9,
                                        pic_mode=:picard, verbose=false)
        rc_nmg = run_semquad_simulation(qtc, prc_h, copy(thc0); p=2, geom=gc,
                                        maxsteps=2, tstop=2.0e-3, dt0=1.0e-3,
                                        dtmax=1.0e-3, cfl=0.0, linear=:mg,
                                        maxpic=20, pic_tol=1.0e-9,
                                        pic_mode=:newton, pic_diag=true,
                                        verbose=false)
        @test all(d -> !d.fallback, SEMQUAD_PIC_DIAG[])
        @test maximum(abs, rc_nmg.theta .- rc_pic.theta) < 1.0e-7

        # Stage V1: semquad_step_newton now supports per-wall :open directly
        # (box mesh with an open side wall and rigid bottom wall)
        qto = Quadtree(2; cells_x=2, cells_y=2)
        for lf in collect(qto.leaves)
            refine!(qto, lf)
        end
        balance!(qto)
        sso = make_semstokes(qto, 2)
        tho0 = [0.05 * sinpi(y) * cospi(x) for (x, y) in sso.su.coords]
        pr_pw = Params(Ra=1.0e3, H=0.0, eta_law=:expT, deta_T=1.0,
                       wall_bc=(:free, :open, :rigid, :free))
        mk_triv = (th, uf, pf=nothing) -> ((x, y) -> 1.0, (x, y) -> 0.0, nothing)
        nrs_pw = semquad_step_newton(
            sso, qto, pr_pw, copy(tho0), copy(tho0), zeros(sso.su.N),
            zeros(sso.su.N), zeros(sso.sp.N), mk_triv; dt=1.0e-3,
            dt_prev=1.0e-3, firststep=true, linear=:mg)
        @test nrs_pw.converged
        @test all(isfinite, nrs_pw.theta)
    end
end
