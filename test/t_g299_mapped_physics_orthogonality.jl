# Gate G299: Stage U1 mapped-geometry x existing-physics orthogonality.
#
# Verifies every capability unlocked across mapped geometries (`AffineBox`,
# `CurvedBox`, `PolarAnnulus` wedge & periodic ring):
#   (a) Reference state (`SemRefState`, analytic + EOS) on mapped geometries
#       and `PolarAnnulus`: identity equivalence on `AffineBox`, pure radial
#       conduction `Nu = 1` with both `Tsurf = 0` and `Tsurf > 0`, nonzero wall
#       perturbation preservation across `initial_refine` and in-loop AMR, and
#       convective TALA/ALA solves.
#   (b) Mapped Maxwell viscoelasticity (`shear_modulus > 0`) & opt-in exact
#       2x2 matrix-exponential co-rotation (`maxwell_stress_corotate_exact`,
#       `Params.maxwell_corotation = :exact`): unit invariants, uniform-stress
#       zero-load identity, manufactured divergence equivalence, coarse/fine
#       free-slip periodic ring (direct & MG + genuine external torque still
#       refused), mapped AMR, checkpoint/restart round-trip & restart guard.
#   (c) Mapped `rho_multiplier` (`semquad_stokes_B`, `semquad_stokes_Pcm`,
#       constant scaling identity, `AffineBox` identity equivalence, anelastic
#       divergence residual and full mapped driver execution).
#   (d) `PolarAnnulus` `nu_cbf = true` and `extdiag = true`, including
#       consistency with `nu_undefined = :refuse` vs `:nan` above `H_crit`.
#   (e) `PolarAnnulus` wedge `side_thermal = :fixed` Dirichlet enforcement vs
#       periodic-ring refusal (driver and direct `solve_semquad_energy`).

using Test
using LinearAlgebra
using QuaST

@testset "G299: mapped-geometry x physics orthogonality (Stage U1)" begin

    # -----------------------------------------------------------------------
    # (a) Mapped & PolarAnnulus SemRefState (TALA / ALA / EOS / wall AMR)
    # -----------------------------------------------------------------------
    @testset "G299 (a) mapped and annulus refstate" begin
        # (a.1) AffineBox identity equivalence with CartesianBox under ALA+EOS
        # (isoviscous deta_T=1.0 because CartesianBox keeps frozen Tbar+theta
        # in semquad_eta_at for G197 while mapped geometries evaluate eta at
        # the true total temperature Tad+theta)
        rs_eos = SemRefState(Tsurf=0.091, alpha=0.5, cp=1.0, g=1.0,
                             eos=:murnaghan, K0=2.0, K0prime=4.0)
        pr_ala = Params(Ra=2.0e3, eta_law=:expT, deta_T=1.0, Di=0.5,
                        refstate=rs_eos, rho_ref_weight=true,
                        heating_adiabatic=true, heating_dissipation=true,
                        compress_p=true, compress_gamma=1.0, deviatoric=true,
                        Twall_bot=1.091, Twall_top=0.091)
        qt_b = Quadtree(0; Lx=1.0, cells_x=4, cells_y=4)
        qt_a = Quadtree(0; Lx=1.0, cells_x=4, cells_y=4)
        g_id = AffineBox(; Lx=1.0)
        sq_b = make_semquad(qt_b, 2)
        sq_a = make_semquad(qt_a, 2; geom=g_id)
        th0_b = [0.05 * cospi(x) * sinpi(y) for (x, y) in sq_b.coords]
        th0_a = [0.05 * cospi(x) * sinpi(y) for (x, y) in sq_a.coords]
        rb = run_semquad_simulation(qt_b, pr_ala, th0_b; p=2, dt0=2.0e-3,
                                    maxsteps=3, tstop=1.0, mass_form=:anelastic,
                                    linear=:direct, nu_cbf=true, extdiag=true,
                                    verbose=false)
        ra = run_semquad_simulation(qt_a, pr_ala, th0_a; geom=g_id, p=2,
                                    dt0=2.0e-3, maxsteps=3, tstop=1.0,
                                    mass_form=:anelastic, linear=:direct,
                                    nu_cbf=true, extdiag=true, verbose=false)
        @test maximum(abs.(rb.theta .- ra.theta)) < 1.0e-11
        @test maximum(abs.(rb.ux .- ra.ux)) < 1.0e-10
        @test maximum(abs.(rb.uz .- ra.uz)) < 1.0e-10
        @test maximum(abs.(rb.history[end] .- ra.history[end])) < 1.0e-10

        # Non-tautology: with variable viscosity, mapped semquad_eta_at uses
        # the true total temperature Tad(h) + theta
        pr_var_rs = Params(Ra=1.0e3, eta_law=:expT, deta_T=10.0,
                           refstate=rs_eos)
        eta_mapped_mid = semquad_eta_at(sq_a, zeros(sq_a.N), 0.5, 0.5,
                                        pr_var_rs, Set(sq_a.leaves))
        @test abs(eta_mapped_mid - eta_at(semquad_Tad(rs_eos, 0.5), 0.5,
                                          pr_var_rs)[1]) < 1.0e-14

        # (a.2) PolarAnnulus pure radial conduction with refstate (Tsurf=0 and >0)
        R0, R1 = 1.22, 2.22
        g_ring = PolarAnnulus(R0, R1, 2.0 * pi; seam=:periodic)
        for (Tsurf, eos) in ((0.0, :analytic), (0.091, :analytic),
                             (0.091, :adams_williamson))
            rs = SemRefState(Tsurf=Tsurf, alpha=0.5, cp=1.0, g=1.0, eos=eos)
            pr_c = Params(Ra=0.0, eta_law=:expT, deta_T=1.0, Di=0.5,
                          refstate=rs, Twall_bot=1.0 + Tsurf, Twall_top=Tsurf)
            qt = Quadtree(0; cells_x=4, cells_y=16, seam=:periodic)
            sq = make_semquad(qt, 2; geom=g_ring)
            # Start from exact steady radial conduction T(r) = Tsurf + ln(R1/r)/ln(R1/R0)
            lnr = log(R1 / R0)
            th0 = [Tsurf + log(R1 / hypot(x, y)) / lnr -
                   semquad_base_T(pr_c, g_ring, x, y)
                   for (x, y) in sq.coords]
            r = run_semquad_simulation(qt, pr_c, th0; geom=g_ring, p=2,
                                       dt0=1.0, maxsteps=3, tstop=10.0,
                                       nu_cbf=true, extdiag=true, verbose=false)
            # Total temperature must stay on the exact radial log profile
            T_err = maximum(abs(r.theta[k] + semquad_base_T(pr_c, g_ring, x, y) -
                                (Tsurf + log(R1 / hypot(x, y)) / lnr))
                            for (k, (x, y)) in enumerate(r.ss.su.coords))
            @test T_err < 2.0e-4
            nt_w, nb_w = semquad_nu_walls(r.ss.su, r.qt, r.theta, pr_c)
            nt_c, nb_c = semquad_nu_cbf(r.ss.su, r.qt, pr_c, r.theta, r.ux, r.uz)
            @test abs(nt_w - 1.0) < 5.0e-3
            @test abs(nb_w - 1.0) < 1.0e-2
            @test abs(nt_c - 1.0) < 2.0e-4
            @test abs(nb_c - 1.0) < 2.0e-4
        end

        # (a.3) Nonzero wall-target preservation across initial_refine & AMR
        g_cur = CurvedBox(; a=0.04, Lx=1.0)
        rs_amr = SemRefState(Tsurf=0.091, alpha=0.5, cp=1.0, g=1.0)
        pr_amr = Params(Ra=5.0e2, eta_law=:expT, deta_T=2.0, Di=0.5,
                        refstate=rs_amr, Twall_bot=1.091, Twall_top=0.091)
        qt_c = Quadtree(0; Lx=1.0, cells_x=2, cells_y=2)
        sq_c = make_semquad(qt_c, 2; geom=g_cur)
        # Nonzero wall perturbation T = 1.091 - h => theta = (1.091 - h) - Tad(h)
        ic_ref = (x, y) -> begin
            h = height(g_cur, x, y)
            (1.091 - h) + 0.05 * cospi(x) * sinpi(h) - semquad_base_T(pr_amr, g_cur, x, y)
        end
        th0_c = [ic_ref(x, y) for (x, y) in sq_c.coords]
        r_amr = run_semquad_simulation(qt_c, pr_amr, th0_c; geom=g_cur, p=2,
                                       theta_ic=ic_ref, initial_refine=1,
                                       amr_every=1, max_level=2, max_leaves=16,
                                       dt0=1.0e-3, maxsteps=2, tstop=1.0,
                                       linear=:direct, verbose=false)
        # Verify wall nodes hold exact Twall - Tad(h) (nonzero at bottom!)
        bot_expected = pr_amr.Twall_bot - semquad_Tad(rs_amr, 0.0)
        @test abs(bot_expected) > 0.5  # non-tautology: target is strongly nonzero
        bot_err = 0.0
        top_err = 0.0
        for (gid, (x, y)) in enumerate(r_amr.ss.su.coords)
            h = height(g_cur, x, y)
            if h <= 1.0e-12
                bot_err = max(bot_err, abs(r_amr.theta[gid] - bot_expected))
            elseif h >= 1.0 - 1.0e-12
                top_err = max(top_err, abs(r_amr.theta[gid] -
                                           (pr_amr.Twall_top - semquad_Tad(rs_amr, 1.0))))
            end
        end
        @test bot_err < 1.0e-12
        @test top_err < 1.0e-12

        # (a.4) Annulus convective TALA (direct & MG) and ALA (direct)
        qt_t1 = Quadtree(0; cells_x=3, cells_y=12, seam=:periodic)
        qt_t2 = Quadtree(0; cells_x=3, cells_y=12, seam=:periodic)
        sq_t = make_semquad(qt_t1, 2; geom=g_ring)
        pr_tala = Params(Ra=1.0e3, eta_law=:expT, deta_T=2.0, Di=0.5,
                         refstate=rs_amr, heating_adiabatic=true,
                         heating_dissipation=true, Twall_bot=1.091,
                         Twall_top=0.091)
        r_td = run_semquad_simulation(qt_t1, pr_tala, zeros(sq_t.N);
                                      geom=g_ring, p=2, annulus_ic=:firedrake,
                                      dt0=1.0e-3, maxsteps=2, tstop=1.0,
                                      mass_form=:boussinesq, linear=:direct,
                                      verbose=false)
        r_tm = run_semquad_simulation(qt_t2, pr_tala, zeros(sq_t.N);
                                      geom=g_ring, p=2, annulus_ic=:firedrake,
                                      dt0=1.0e-3, maxsteps=2, tstop=1.0,
                                      mass_form=:boussinesq, linear=:mg,
                                      verbose=false)
        @test maximum(abs.(r_td.theta .- r_tm.theta)) < 1.0e-5
        @test maximum(abs.(r_td.ux .- r_tm.ux)) < 1.0e-4

        qt_al = Quadtree(0; cells_x=3, cells_y=12, seam=:periodic)
        pr_ala_r = Params(Ra=1.0e3, eta_law=:expT, deta_T=2.0, Di=0.5,
                          refstate=rs_eos, rho_ref_weight=true,
                          heating_adiabatic=true, heating_dissipation=true,
                          compress_p=true, deviatoric=true,
                          Twall_bot=1.091, Twall_top=0.091)
        r_al = run_semquad_simulation(qt_al, pr_ala_r, zeros(sq_t.N);
                                      geom=g_ring, p=2, annulus_ic=:firedrake,
                                      dt0=1.0e-3, maxsteps=2, tstop=1.0,
                                      mass_form=:anelastic, linear=:direct,
                                      verbose=false)
        @test all(isfinite, r_al.theta) && all(isfinite, r_al.ux)
        @test semquad_vrms(r_al.ss.su, r_al.qt, r_al.ux, r_al.uz) > 0.0
    end

    # -----------------------------------------------------------------------
    # (b) Mapped Maxwell viscoelasticity & exact 2x2 exponential co-rotation
    # -----------------------------------------------------------------------
    @testset "G299 (b) mapped Maxwell and exact co-rotation" begin
        # (b.1) Exact 2x2 matrix-exponential co-rotation invariants
        txx0, tyy0, txy0 = 1.7, -0.9, 0.65
        tr0 = txx0 + tyy0
        frob0 = sqrt(txx0^2 + tyy0^2 + 2.0 * txy0^2)
        for (wxy, dt) in ((0.0, 1.0), (0.3, 0.1), (-2.5, 2.0), (5.0, 1.0))
            exx, eyy, exy = maxwell_stress_corotate_exact(txx0, tyy0, txy0,
                                                          wxy, dt)
            # Exact orthogonal conjugation R T R^T with R = exp(dt W)
            th = wxy * dt
            R = [cos(th) sin(th); -sin(th) cos(th)]
            T0 = [txx0 txy0; txy0 tyy0]
            T1 = R * T0 * transpose(R)
            @test abs(exx - T1[1, 1]) < 1.0e-14
            @test abs(eyy - T1[2, 2]) < 1.0e-14
            @test abs(exy - T1[1, 2]) < 1.0e-14
            @test abs((exx + eyy) - tr0) < 1.0e-14
            @test abs(sqrt(exx^2 + eyy^2 + 2.0 * exy^2) - frob0) < 1.0e-14
        end
        # Non-tautology: at 2|W|dt = 10, linearised grows by > 5x while exact stays 1x
        lxx, lyy, lxy = maxwell_stress_corotate(txx0, tyy0, txy0, 5.0, 1.0)
        @test sqrt(lxx^2 + lyy^2 + 2.0 * lxy^2) > 5.0 * frob0
        # Small-angle O((w dt)^2) agreement between :linear and :exact
        dt_s = 1.0e-4
        exx, eyy, exy = maxwell_stress_corotate_exact(txx0, tyy0, txy0, 1.0, dt_s)
        lxx, lyy, lxy = maxwell_stress_corotate(txx0, tyy0, txy0, 1.0, dt_s)
        @test max(abs(exx - lxx), abs(eyy - lyy), abs(exy - lxy)) < 1.0e-7

        # Invalid maxwell_corotation symbol is refused
        @test_throws ArgumentError Params(maxwell_corotation=:bogus)

        # (b.2) Uniform-stress zero-load identity on AffineBox, CurvedBox and
        #       PolarAnnulus (polynomial AffineBox to round-off; transcendental
        #       CurvedBox/PolarAnnulus converge at Gauss quadrature O(h^8))
        zero2(x, y) = 0.0
        one2(x, y) = 1.0
        for (g, qt, tol) in ((AffineBox(; A=(1.2, 0.15, 0.05, 1.0), Lx=1.0),
                              Quadtree(0; Lx=1.0, cells_x=2, cells_y=2),
                              1.0e-12),
                             (CurvedBox(; a=0.05, Lx=1.0),
                              Quadtree(0; Lx=1.0, cells_x=2, cells_y=2),
                              1.0e-7),
                             (CurvedBox(; a=0.05, Lx=1.0),
                              Quadtree(0; Lx=1.0, cells_x=4, cells_y=4),
                              1.0e-9),
                             (PolarAnnulus(1.22, 2.22, pi / 2; seam=:wall),
                              Quadtree(0; cells_x=3, cells_y=6), 1.0e-11),
                             (PolarAnnulus(1.22, 2.22, 2.0 * pi; seam=:periodic),
                              Quadtree(0; cells_x=2, cells_y=8, seam=:periodic),
                              1.0e-7),
                             (PolarAnnulus(1.22, 2.22, 2.0 * pi; seam=:periodic),
                              Quadtree(0; cells_x=4, cells_y=16, seam=:periodic),
                              1.0e-10))
            ss = make_semstokes(qt, 2; geom=g)
            sq = ss.su
            txx = fill(1.3, sq.N)
            tyy = fill(-1.3, sq.N)
            txy = fill(0.7, sq.N)
            sys = solve_semquad_stokes_var(ss, qt, one2, zero2, zero2,
                                           zero2, zero2; bc=:rigid,
                                           elastic_stress=(txx, tyy, txy),
                                           assemble_only=true)
            @test norm(sys.fr, Inf) < tol
        end

        # (b.3) Manufactured div(tau) equivalence on CurvedBox (high-order convergence)
        g_cur = CurvedBox(; a=0.04, Lx=1.0)
        errs = Float64[]
        for ncell in (2, 4)
            qt = Quadtree(0; Lx=1.0, cells_x=ncell, cells_y=ncell)
            ss = make_semstokes(qt, 2; geom=g_cur)
            sq = ss.su
            # Smooth compact-feeling stress (zero normal-component flux not required
            # because bc=:rigid kills all boundary test functions!)
            s_txx(x, y) = sinpi(x) * cospi(y)
            s_tyy(x, y) = -sinpi(x) * cospi(y)
            s_txy(x, y) = 0.5 * cospi(x) * sinpi(y)
            # Strong form div(tau) = (dtxx/dx + dtxy/dy, dtxy/dx + dtyy/dy)
            fx_div(x, y) = pi * cospi(x) * cospi(y) + 0.5 * pi * cospi(x) * cospi(y)
            fz_div(x, y) = -0.5 * pi * sinpi(x) * sinpi(y) + pi * sinpi(x) * sinpi(y)
            txx = [s_txx(x, y) for (x, y) in sq.coords]
            tyy = [s_tyy(x, y) for (x, y) in sq.coords]
            txy = [s_txy(x, y) for (x, y) in sq.coords]
            u_el, _ = solve_semquad_stokes_var(ss, qt, one2, zero2, zero2,
                                               zero2, zero2; bc=:rigid,
                                               elastic_stress=(txx, tyy, txy),
                                               linear=:direct)
            u_bf, _ = solve_semquad_stokes_var(ss, qt, one2, fx_div, fz_div,
                                               zero2, zero2; bc=:rigid,
                                               linear=:direct)
            push!(errs, norm(u_el .- u_bf) / norm(u_bf))
        end
        @test errs[2] < 2.0e-2
        @test errs[2] < errs[1] / 3.0  # converges cleanly under h-refinement

        # (b.4) Coarse free-slip periodic ring with Maxwell VE: direct vs MG
        #       AND external nonzero torque STILL refused!
        g_ring = PolarAnnulus(1.22, 2.22, 2.0 * pi; seam=:periodic)
        pr_ve = Params(Ra=1.0e4, eta_law=:expT, deta_T=1.0, bc=:free,
                       shear_modulus=100.0, maxwell_corotation=:exact)
        qt_rd = Quadtree(0; cells_x=2, cells_y=8, seam=:periodic)
        qt_rm = Quadtree(0; cells_x=2, cells_y=8, seam=:periodic)
        sq_r = make_semquad(qt_rd, 2; geom=g_ring)
        r_vd = run_semquad_simulation(qt_rd, pr_ve, zeros(sq_r.N); geom=g_ring,
                                      p=2, annulus_ic=:firedrake, dt0=1.0e-3,
                                      maxsteps=3, tstop=1.0, linear=:direct,
                                      verbose=false, regime_report=false,
                                      corotation_guard=false)
        r_vm = run_semquad_simulation(qt_rm, pr_ve, zeros(sq_r.N); geom=g_ring,
                                      p=2, annulus_ic=:firedrake, dt0=1.0e-3,
                                      maxsteps=3, tstop=1.0, linear=:mg,
                                      verbose=false, regime_report=false,
                                      corotation_guard=false)
        @test r_vd.txx !== nothing && maximum(abs, r_vd.txx) > 0.0
        @test maximum(abs.(r_vd.theta .- r_vm.theta)) < 1.0e-6
        @test maximum(abs.(r_vd.txx .- r_vm.txx)) / maximum(abs, r_vd.txx) < 1.0e-5
        @test QuaST.LAST_SEMSTOKES_ROTATION_GAUGE[] === :rotation

        # Genuine external torque body force must STILL be refused with elastic_stress
        ss_r = make_semstokes(qt_rd, 2; geom=g_ring)
        err_trq = try
            solve_semquad_stokes_var(ss_r, qt_rd, one2, (x, y) -> -y, (x, y) -> x,
                                     zero2, zero2; bc=:free,
                                     elastic_stress=(r_vd.txx, r_vd.tyy, r_vd.txy),
                                     linear=:direct)
            nothing
        catch e
            e
        end
        @test err_trq isa ArgumentError && occursin("net torque", err_trq.msg)

        # (b.5) Mapped AMR + checkpoint/restart round-trip & restart guard on
        #       maxwell_corotation
        mktempdir() do tmp
            ck = joinpath(tmp, "ring_ve.h5")
            qt_a1 = Quadtree(0; cells_x=2, cells_y=8, seam=:periodic)
            qt_a2 = Quadtree(0; cells_x=2, cells_y=8, seam=:periodic)
            sq_a = make_semquad(qt_a1, 2; geom=g_ring)
            r_full = run_semquad_simulation(qt_a1, pr_ve, zeros(sq_a.N);
                                            geom=g_ring, p=2,
                                            annulus_ic=:firedrake, dt0=1.0e-3,
                                            maxsteps=4, tstop=1.0, amr_every=2,
                                            max_level=1, max_leaves=40,
                                            linear=:direct, verbose=false,
                                            regime_report=false,
                                            corotation_guard=false)
            run_semquad_simulation(qt_a2, pr_ve, zeros(sq_a.N); geom=g_ring,
                                   p=2, annulus_ic=:firedrake, dt0=1.0e-3,
                                   maxsteps=2, tstop=1.0, amr_every=2,
                                   max_level=1, max_leaves=40,
                                   checkpoint_path=ck, checkpoint_every=2,
                                   linear=:direct, verbose=false,
                                   regime_report=false, corotation_guard=false)
            r_res = run_semquad_simulation(Quadtree(0; cells_x=2, cells_y=8,
                                                    seam=:periodic),
                                           pr_ve, Float64[]; geom=g_ring, p=2,
                                           dt0=1.0e-3, maxsteps=4, tstop=1.0,
                                           amr_every=2, max_level=1,
                                           max_leaves=40, restart_from=ck,
                                           linear=:direct, verbose=false,
                                           regime_report=false,
                                           corotation_guard=false)
            @test r_full.theta == r_res.theta
            @test r_full.txx == r_res.txx
            @test r_full.tyy == r_res.tyy
            @test r_full.txy == r_res.txy

            # Restart guard refuses switching maxwell_corotation :exact -> :linear
            pr_lin = Params(Ra=1.0e4, eta_law=:expT, deta_T=1.0, bc=:free,
                            shear_modulus=100.0, maxwell_corotation=:linear)
            err_rg = try
                run_semquad_simulation(Quadtree(0; cells_x=2, cells_y=8,
                                                seam=:periodic),
                                       pr_lin, Float64[]; geom=g_ring, p=2,
                                       dt0=1.0e-3, maxsteps=4, tstop=1.0,
                                       amr_every=2, max_level=1,
                                       max_leaves=40, restart_from=ck,
                                       linear=:direct, verbose=false,
                                       regime_report=false,
                                       corotation_guard=false)
                nothing
            catch e
                e
            end
            @test err_rg isa ArgumentError &&
                  occursin("maxwell_corotation", err_rg.msg)
        end

        # (b.6) Exact co-rotation suppresses linearisation-drift warning
        pr_big_ex = Params(Ra=1.0e5, eta_law=:expT, deta_T=1.0, bc=:free,
                           shear_modulus=10.0, maxwell_corotation=:exact)
        qt_w = Quadtree(0; cells_x=2, cells_y=8, seam=:periodic)
        sq_w = make_semquad(qt_w, 2; geom=g_ring)
        @test_logs min_level=Base.CoreLogging.Warn run_semquad_simulation(
            qt_w, pr_big_ex, zeros(sq_w.N); geom=g_ring, p=2,
            annulus_ic=:firedrake, dt0=2.0e-3, maxsteps=2, tstop=1.0,
            linear=:direct, verbose=false, regime_report=false,
            corotation_guard=true)
    end

    # -----------------------------------------------------------------------
    # (c) Mapped rho_multiplier (B, Pcm, buoyancy, anelastic driver)
    # -----------------------------------------------------------------------
    @testset "G299 (c) mapped rho_multiplier" begin
        # (c.1) AffineBox identity equivalence with CartesianBox for B and Pcm
        qt = Quadtree(0; Lx=1.0, cells_x=2, cells_y=2)
        ss_b = make_semstokes(qt, 2)
        ss_a = make_semstokes(qt, 2; geom=AffineBox(; Lx=1.0))
        rfun(y) = exp(0.4 * (1.0 - y))
        drfun(y) = -0.4 * exp(0.4 * (1.0 - y))
        rmult(x, y) = 1.0 + 0.15 * sinpi(x) * cospi(y) + 0.1 * y
        Bb = semquad_stokes_B(ss_b, qt; rho_fun=rfun, drho_fun=drfun,
                              rho_mult=rmult)
        Ba = semquad_stokes_B(ss_a, qt; rho_fun=rfun, drho_fun=drfun,
                              rho_mult=rmult)
        @test norm(Matrix(Bb - Ba), Inf) < 1.0e-7  # FD derivative tolerance

        Pb = semquad_stokes_Pcm(ss_b, qt; rho_fun=rfun, Di=0.5, gamma=1.0,
                                rho_mult=rmult)
        Pa = semquad_stokes_Pcm(ss_a, qt; rho_fun=rfun, Di=0.5, gamma=1.0,
                                rho_mult=rmult)
        @test norm(Matrix(Pb - Pa), Inf) < 1.0e-13

        # (c.2) Constant scaling identity on PolarAnnulus: rho_multiplier = c
        g_w = PolarAnnulus(1.22, 2.22, pi / 2; seam=:wall)
        qt_w = Quadtree(0; cells_x=2, cells_y=4)
        ss_w = make_semstokes(qt_w, 2; geom=g_w)
        cscale = 1.75
        B1 = semquad_stokes_B(ss_w, qt_w; rho_fun=rfun, drho_fun=drfun)
        Bc = semquad_stokes_B(ss_w, qt_w; rho_fun=rfun, drho_fun=drfun,
                              rho_mult=(x, y) -> cscale)
        @test norm(Matrix(Bc - cscale * B1), Inf) < 1.0e-11
        P1 = semquad_stokes_Pcm(ss_w, qt_w; rho_fun=rfun, Di=0.5, gamma=1.0)
        Pc = semquad_stokes_Pcm(ss_w, qt_w; rho_fun=rfun, Di=0.5, gamma=1.0,
                                rho_mult=(x, y) -> cscale)
        @test norm(Matrix(Pc - cscale * P1), Inf) < 1.0e-13

        # Driver constant-scaling check on PolarAnnulus wedge (Boussinesq)
        qt_s1 = Quadtree(0; cells_x=2, cells_y=4)
        qt_s2 = Quadtree(0; cells_x=2, cells_y=4)
        sq_w = make_semquad(qt_s1, 2; geom=g_w)
        th0_w = [0.1 * sinpi(height(g_w, x, y)) * cos(2 * atan(y, x))
                 for (x, y) in sq_w.coords]
        pr_s1 = Params(Ra=500.0 * cscale, eta_law=:expT, deta_T=1.0, bc=:rigid)
        pr_s2 = Params(Ra=500.0, eta_law=:expT, deta_T=1.0, bc=:rigid,
                       rho_multiplier=(x, y) -> cscale)
        r_s1 = run_semquad_simulation(qt_s1, pr_s1, th0_w; geom=g_w, p=2,
                                      dt0=1.0e-3, maxsteps=2, tstop=1.0,
                                      linear=:direct, verbose=false)
        r_s2 = run_semquad_simulation(qt_s2, pr_s2, th0_w; geom=g_w, p=2,
                                      dt0=1.0e-3, maxsteps=2, tstop=1.0,
                                      linear=:direct, verbose=false)
        @test maximum(abs.(r_s1.ux .- r_s2.ux)) < 1.0e-11
        @test maximum(abs.(r_s1.theta .- r_s2.theta)) < 1.0e-11

        # (c.3) Spatially varying rho_multiplier with anelastic mass on annulus
        rs = SemRefState(Tsurf=0.091, alpha=0.5, cp=1.0, g=1.0)
        pr_an = Params(Ra=500.0, eta_law=:expT, deta_T=2.0, Di=0.5, bc=:rigid,
                       refstate=rs, Twall_bot=1.091, Twall_top=0.091,
                       rho_multiplier=(x, y) -> 1.0 + 0.1 * (hypot(x, y) - 1.22) +
                                                0.05 * cos(2 * atan(y, x)))
        qt_an = Quadtree(0; cells_x=2, cells_y=4)
        r_an = run_semquad_simulation(qt_an, pr_an, zeros(sq_w.N); geom=g_w,
                                      p=2, dt0=1.0e-3, maxsteps=2, tstop=1.0,
                                      mass_form=:anelastic, linear=:direct,
                                      verbose=false)
        @test all(isfinite, r_an.ux) && all(isfinite, r_an.theta)
    end

    # -----------------------------------------------------------------------
    # (d) PolarAnnulus nu_cbf=true, extdiag=true, and nu_undefined=:nan/:refuse
    # -----------------------------------------------------------------------
    @testset "G299 (d) annulus nu_cbf, extdiag, and nu_undefined" begin
        g_ring = PolarAnnulus(1.22, 2.22, 2.0 * pi; seam=:periodic)
        qt = Quadtree(0; cells_x=3, cells_y=12, seam=:periodic)
        sq = make_semquad(qt, 2; geom=g_ring)
        pr = Params(Ra=500.0, eta_law=:expT, deta_T=1.0, bc=:free)
        r = run_semquad_simulation(qt, pr, zeros(sq.N); geom=g_ring, p=2,
                                   annulus_ic=:firedrake, dt0=1.0e-3,
                                   maxsteps=2, tstop=1.0, nu_cbf=true,
                                   extdiag=true, linear=:direct, verbose=false)
        @test r.history_extra == ["Nu_cbf_top", "Nu_cbf_bot", "resid_A"]
        row = r.history[end]
        @test all(isfinite, row[end-2:end])

        # High internal heating H = 4.0 > H_crit (~2.41) makes inner-wall base flux <= 0
        pr_hiH = Params(Ra=500.0, H=4.0, eta_law=:expT, deta_T=1.0, bc=:free)
        qt_h1 = Quadtree(0; cells_x=2, cells_y=8, seam=:periodic)
        sq_h = make_semquad(qt_h1, 2; geom=g_ring)
        @test_throws ArgumentError run_semquad_simulation(
            qt_h1, pr_hiH, zeros(sq_h.N); geom=g_ring, p=2, dt0=1.0e-3,
            maxsteps=1, tstop=1.0, nu_cbf=true, extdiag=true,
            nu_undefined=:refuse, linear=:direct, verbose=false)
        qt_h2 = Quadtree(0; cells_x=2, cells_y=8, seam=:periodic)
        r_nan = run_semquad_simulation(
            qt_h2, pr_hiH, zeros(sq_h.N); geom=g_ring, p=2, dt0=1.0e-3,
            maxsteps=2, tstop=1.0, nu_cbf=true, extdiag=true,
            nu_undefined=:nan, linear=:direct, verbose=false)
        row_n = r_nan.history[end]
        @test isnan(row_n[3]) && isnan(row_n[4])          # Nu_top, Nu_bot
        @test isnan(row_n[end-2]) && isnan(row_n[end-1])  # Nu_cbf_top, Nu_cbf_bot
        @test isfinite(row_n[end])                        # resid_A stays finite!
    end

    # -----------------------------------------------------------------------
    # (e) Wedge side_thermal=:fixed vs periodic-ring refusal
    # -----------------------------------------------------------------------
    @testset "G299 (e) wedge side_thermal=:fixed and ring refusal" begin
        R0, R1 = 1.22, 2.22
        Phi = pi / 2
        g_w = PolarAnnulus(R0, R1, Phi; seam=:wall)
        qt_w = Quadtree(0; cells_x=3, cells_y=6)
        sq_w = make_semquad(qt_w, 2; geom=g_w)
        pr_w = Params(Ra=200.0, eta_law=:expT, deta_T=1.0, bc=:rigid,
                      side_thermal=:fixed, Twall_left=0.25, Twall_right=0.75)
        r_w = run_semquad_simulation(qt_w, pr_w, zeros(sq_w.N); geom=g_w, p=2,
                                     dt0=1.0e-2, maxsteps=3, tstop=1.0,
                                     linear=:direct, verbose=false)
        # Verify exact Dirichlet enforcement on all 4 physical wedge sides
        n_l = 0; n_r = 0; n_b = 0; n_t = 0
        for (gid, (x, y)) in enumerate(r_w.ss.su.coords)
            rad = hypot(x, y)
            ang = atan(y, x)
            Ttot = r_w.theta[gid] + semquad_base_T(pr_w, g_w, x, y)
            if abs(rad - R0) < 1.0e-11
                n_b += 1
                if abs(ang) > 1.0e-11 && abs(ang - Phi) > 1.0e-11
                    @test abs(Ttot - 1.0) < 1.0e-12
                end
            elseif abs(rad - R1) < 1.0e-11
                n_t += 1
                if abs(ang) > 1.0e-11 && abs(ang - Phi) > 1.0e-11
                    @test abs(Ttot - 0.0) < 1.0e-12
                end
            elseif abs(ang) < 1.0e-11
                n_l += 1
                @test abs(Ttot - 0.25) < 1.0e-12
            elseif abs(ang - Phi) < 1.0e-11
                n_r += 1
                @test abs(Ttot - 0.75) < 1.0e-12
            end
        end
        @test n_b > 0 && n_t > 0 && n_l > 0 && n_r > 0

        # Periodic ring must STILL refuse side_thermal=:fixed in BOTH driver
        # and direct solve_semquad_energy!
        g_ring = PolarAnnulus(R0, R1, 2.0 * pi; seam=:periodic)
        qt_r = Quadtree(0; cells_x=2, cells_y=8, seam=:periodic)
        sq_r = make_semquad(qt_r, 2; geom=g_ring)
        pr_bad = Params(Ra=200.0, eta_law=:expT, deta_T=1.0, bc=:rigid,
                        side_thermal=:fixed)
        z = zeros(sq_r.N)
        @test_throws ArgumentError solve_semquad_energy(
            sq_r, qt_r, pr_bad, z, z, z, z, 1.0e-2, 1.0e-2, true)
        @test_throws ArgumentError run_semquad_simulation(
            qt_r, pr_bad, z; geom=g_ring, p=2, dt0=1.0e-2, maxsteps=1,
            tstop=1.0, linear=:direct, verbose=false)
    end

end
