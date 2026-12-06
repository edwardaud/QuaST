# Gate G315 (Stage W5): Partial Melting & Two-Phase Compaction (Katz 2003 /
# McKenzie 1984 / Dannberg & Heister 2016), 1-D Core-Mantle Boundary Cooling
# (CoreCoolingModel), Deterministic Single-Node Multi-Threaded Speedup, and
# Discrete Steady & Transient Stokes-Energy Adjoint Solver.

using Test
using LinearAlgebra
using SparseArrays
using HDF5
using QuaST

@testset "G315: Stage W5 melting, two-phase, core cooling, threading, adjoint" begin

    # -----------------------------------------------------------------------
    # (a) Katz (2003) peridotite partial melting & coupled driver integration
    # -----------------------------------------------------------------------
    @testset "(a) Katz (2003) partial melting & driver coupling" begin
        m = KatzMeltingModel()
        # Exact Katz et al. (2003) Table 2 anhydrous solidus/liquidus benchmarks
        @test katz_solidus(m, 0.0) ≈ 1085.7 atol=1e-12
        @test katz_solidus(m, 1.0) ≈ 1213.5 atol=1e-12
        @test katz_solidus(m, 2.0) ≈ 1331.1 atol=1e-12
        @test katz_solidus(m, 3.0) ≈ 1438.5 atol=1e-12
        @test katz_liquidus_lherz(m, 0.0) ≈ 1475.0 atol=1e-12
        @test katz_liquidus(m, 0.0) ≈ 1780.0 atol=1e-12

        # Anhydrous F_cpx = 0.15 / 0.50 = 0.30 at P = 0 GPa
        Tsol0 = katz_solidus(m, 0.0)
        Tlhz0 = katz_liquidus_lherz(m, 0.0)
        Tliq0 = katz_liquidus(m, 0.0)
        @test katz_melt_fraction(m, Tsol0 - 10.0, 0.0) == 0.0
        @test katz_melt_fraction(m, Tsol0, 0.0) == 0.0
        @test katz_melt_fraction(m, Tliq0, 0.0) == 1.0
        @test katz_melt_fraction(m, Tliq0 + 50.0, 0.0) == 1.0
        Fcpx0 = 0.15 / 0.5
        Tcpx0 = Tsol0 + (Fcpx0^(1.0 / 1.5)) * (Tlhz0 - Tsol0)
        @test katz_melt_fraction(m, Tcpx0, 0.0) ≈ Fcpx0 atol=1e-12
        # Monotonicity across cpx & opx branches
        Fs = [katz_melt_fraction(m, T, 1.5) for T in 1250.0:25.0:1900.0]
        @test all(diff(Fs) .>= 0.0)
        @test Fs[1] == 0.0 && Fs[end] == 1.0

        # Hydrous solidus depression & monotone fixed-point accuracy (P = 1 GPa)
        Ts_dry = katz_solidus(m, 1.0; X_H2O=0.0)
        Ts_005 = katz_solidus(m, 1.0; X_H2O=0.05)
        Ts_010 = katz_solidus(m, 1.0; X_H2O=0.10)
        Ts_030 = katz_solidus(m, 1.0; X_H2O=0.30)
        @test Ts_dry > Ts_005 > Ts_010 > Ts_030
        @test Ts_dry - Ts_010 ≈ 43.0 * (10.0^0.75) atol=1e-10
        F_dry_1250 = katz_melt_fraction(m, 1250.0, 1.0; X_H2O=0.0)
        F_wet_1250 = katz_melt_fraction(m, 1250.0, 1.0; X_H2O=0.10)
        @test F_wet_1250 > F_dry_1250 > 0.0
        # Verify hydrous fixed-point equation residual < 1e-12
        for Xw in (0.05, 0.10, 0.30), Ttest in (1220.0, 1380.0, 1580.0)
            Fh = katz_melt_fraction(m, Ttest, 1.0; X_H2O=Xw)
            if 0.0 < Fh < 1.0
                xsat = m.chi1 * 1.0^m.lam_H2O + m.chi2 * 1.0
                xm = min(Xw / (m.D_H2O + Fh * (1.0 - m.D_H2O)), xsat)
                dTw = m.K_H2O * xm^m.gamma_H2O
                Frhs = katz_melt_fraction(m, Ttest + dTw, 1.0; X_H2O=0.0)
                @test abs(Fh - Frhs) < 1e-12
            end
        end

        # Derivatives dF/dT and dF/dP vs centered FD (anhydrous & hydrous, cpx & opx)
        for (Ttest, Ptest, Xw) in ((1350.0, 1.0, 0.0), (1560.0, 1.0, 0.0),
                                   (1320.0, 1.5, 0.10), (1600.0, 2.0, 0.20))
            F0, dFdT, dFdP = katz_melt_derivatives(m, Ttest, Ptest; X_H2O=Xw)
            @test 0.0 < F0 < 1.0
            hT = 1e-3; hP = 1e-4
            fd_T = (katz_melt_fraction(m, Ttest + hT, Ptest; X_H2O=Xw) -
                    katz_melt_fraction(m, Ttest - hT, Ptest; X_H2O=Xw)) / (2 * hT)
            fd_P = (katz_melt_fraction(m, Ttest, Ptest + hP; X_H2O=Xw) -
                    katz_melt_fraction(m, Ttest, Ptest - hP; X_H2O=Xw)) / (2 * hP)
            @test abs(dFdT - fd_T) / max(abs(fd_T), 1e-12) < 1e-5
            @test abs(dFdP - fd_P) / max(abs(fd_P), 1e-12) < 1e-5
            @test dFdT > 0.0
            @test dFdP < 0.0   # decompression melting!
        end

        # C^1 smooth solidus option (exact C^1 slope continuity & M_cpx == 0 opx smoothing, V3-BUG-030)
        ms = KatzMeltingModel(smooth_eps=10.0)
        @test katz_melt_fraction(ms, Tsol0 - 10.0, 0.0) == 0.0
        @test katz_melt_fraction(ms, Tsol0, 0.0) > 0.0
        @test katz_melt_fraction(ms, Tsol0 + 15.0, 0.0) ≈
              katz_melt_fraction(m, Tsol0 + 15.0, 0.0) atol=1e-12
        _, dF_lo, _ = katz_melt_derivatives(ms, Tsol0 + 10.0 - 1e-3, 0.0)
        _, dF_hi, _ = katz_melt_derivatives(ms, Tsol0 + 10.0 + 1e-3, 0.0)
        @test abs(dF_lo - dF_hi) / max(abs(dF_hi), 1e-12) < 5e-3
        ms_opx = KatzMeltingModel(M_cpx=0.0, smooth_eps=10.0)
        @test katz_melt_fraction(ms_opx, Tsol0 - 10.0, 0.0) == 0.0
        @test katz_melt_fraction(ms_opx, Tsol0, 0.0) > 0.0
        @test katz_melt_fraction(ms_opx, Tsol0 + 10.0, 0.0) ≈
              katz_melt_fraction(KatzMeltingModel(M_cpx=0.0), Tsol0 + 10.0, 0.0) atol=1e-12

        # Nondimensional bridge (linear hydrostatic and SemRefState EOS)
        sc = MantleScales(D=300.0e3, dT=1500.0, T_surf=300.0, rho0=3300.0, g=9.81)
        pr_lin = Params(Ra=1e4)
        st_lin = nondim_melt_state(m, sc, pr_lin, 0.95, 0.90)
        @test st_lin.T_C ≈ (300.0 + 0.95 * 1500.0) - 273.15 atol=1e-12
        @test st_lin.P_GPa ≈ 3300.0 * 9.81 * 300.0e3 * 0.10 * 1e-9 atol=1e-12
        @test st_lin.F > 0.0
        @test st_lin.latent_cp_nd ≈ (m.L_melt / (sc.cp * sc.dT)) * st_lin.dF_dT_nd atol=1e-14

        rs_aw = SemRefState(Tsurf=0.2, alpha=1.0, cp=1.0, g=1.0, rho0=1.0,
                            eos=:adams_williamson, nz=65)
        pr_aw = Params(Ra=1e4, refstate=rs_aw)
        st_aw = nondim_melt_state(m, sc, pr_aw, 0.95, 0.50)
        P_aw_exp = semquad_P_hydro(rs_aw, 0.50) * sc.rho0 * sc.g * sc.D * 1e-9
        @test st_aw.P_GPa ≈ P_aw_exp atol=1e-12
        # V3-BUG-031: when refstate.Tsurf > 0, T_nd already includes Tsurf (no sc.T_surf double-count)
        @test st_aw.T_C ≈ (0.95 * sc.dT) - 273.15 atol=1e-12

        # Melt-weakening factor & irreversible depletion/extraction update
        @test eta_melt_factor(m, 0.0) == 1.0
        @test eta_melt_factor(m, -0.01) == 1.0
        @test eta_melt_factor(m, 0.05) ≈ exp(-26.0 * 0.05) atol=1e-14
        @test eta_melt_factor(m, 0.50) ≈ exp(-26.0 * 0.10) atol=1e-14

        dep = [0.0, 0.10, 0.05]
        phi = [0.0, 0.01, 0.015]
        Feq = [0.08, 0.05, 0.09]
        dFg, dFe = update_melt_depletion!(dep, phi, Feq; phi_max=0.02)
        @test dFg ≈ [0.08, 0.0, 0.04] atol=1e-14
        @test dep ≈ [0.08, 0.10, 0.09] atol=1e-14
        @test phi ≈ [0.02, 0.01, 0.02] atol=1e-14
        @test dFe ≈ [0.06, 0.0, 0.035] atol=1e-14

        # Coupled driver run: hot shallow plume melts, weakens, boosts Vrms, cools via latent heat
        sc_run = MantleScales(D=200.0e3, dT=1800.0, T_surf=300.0, rho0=3300.0, g=9.81)
        qt_m = Quadtree(3; Lx=1.0, cells_x=2, cells_y=2)
        refine!(qt_m, (0, 0, 0)); refine!(qt_m, (0, 1, 0))
        refine!(qt_m, (0, 0, 1)); refine!(qt_m, (0, 1, 1))
        balance!(qt_m)
        sq_m = make_semquad(qt_m, 2)
        pr_m = Params(Ra=5e3, eta_law=:expT, deta_T=5.0, bc=:free)
        th0_m = [0.75 * sin(pi * y) * exp(-6.0 * (x - 0.5)^2 - 8.0 * (y - 0.75)^2)
                 for (x, y) in sq_m.coords]
        sw_m = init_tracers(sq_m, (x, y) -> (0.0, 0.0); per_leaf=9, nfields=2,
                            names=["depletion", "porosity"], seed=7)
        mm_run = KatzMeltingModel(phi_max=0.02, L_melt=6.0e5, alpha_melt=20.0)
        mm_nolat = KatzMeltingModel(phi_max=0.02, L_melt=0.0, alpha_melt=20.0)

        res_nomelt = run_semquad_simulation(deepcopy(qt_m), pr_m, copy(th0_m);
                                            p=2, tstop=2e-3, dt0=5e-4, maxsteps=4,
                                            linear=:direct, tracers=copy(sw_m))
        res_melt = run_semquad_simulation(deepcopy(qt_m), pr_m, copy(th0_m);
                                          p=2, tstop=2e-3, dt0=5e-4, maxsteps=4,
                                          linear=:direct, tracers=copy(sw_m),
                                          melting_model=mm_run, melting_scales=sc_run)
        res_nolat = run_semquad_simulation(deepcopy(qt_m), pr_m, copy(th0_m);
                                           p=2, tstop=2e-3, dt0=5e-4, maxsteps=4,
                                           linear=:direct, tracers=copy(sw_m),
                                           melting_model=mm_nolat, melting_scales=sc_run)
        @test maximum(res_melt.tracers.C[1, :]) > 0.05   # depletion generated
        @test maximum(res_melt.tracers.C[2, :]) <= 0.02 + 1e-14
        @test maximum(res_melt.tracers.C[2, :]) > 0.005
        @test res_melt.melt_extracted > 0.0
        # Latent heat absorption cools the melting region relative to L_melt = 0
        @test sum(res_melt.theta) < sum(res_nolat.theta)
        # Melt weakening + buoyancy increases convective vigor relative to no-melt control
        @test res_melt.history[end][5] > res_nomelt.history[end][5]
        # Validation guards
        @test_throws ArgumentError run_semquad_simulation(deepcopy(qt_m), pr_m, copy(th0_m);
                                                          p=2, tstop=1e-3, dt0=5e-4, maxsteps=1,
                                                          melting_model=mm_run)
        sw_bad = init_tracers(sq_m, (x, y) -> 0.0; per_leaf=4, names=["C1"], seed=3)
        @test_throws ArgumentError run_semquad_simulation(deepcopy(qt_m), pr_m, copy(th0_m);
                                                          p=2, tstop=1e-3, dt0=5e-4, maxsteps=1,
                                                          tracers=sw_bad,
                                                          melting_model=mm_run, melting_scales=sc)
        # V3-BUG-039: melt_extracted HDF5 checkpoint round-trip & restart_guard refusal
        ck_melt = tempname() * ".h5"
        try
            rm1 = run_semquad_simulation(deepcopy(qt_m), pr_m, copy(th0_m);
                                         p=2, tstop=2e-3, dt0=5e-4, maxsteps=2,
                                         linear=:direct, tracers=copy(sw_m),
                                         melting_model=mm_run, melting_scales=sc_run,
                                         checkpoint_path=ck_melt)
            st_mck = load_semquad_state(ck_melt)
            @test st_mck.melt_extracted == rm1.melt_extracted
            @test st_mck.melt_extracted > 0.0
            rm2 = run_semquad_simulation(deepcopy(qt_m), pr_m, copy(th0_m);
                                         p=2, tstop=2e-3, dt0=5e-4, maxsteps=4,
                                         linear=:direct, tracers=copy(sw_m),
                                         melting_model=mm_run, melting_scales=sc_run,
                                         restart_from=ck_melt)
            @test rm2.melt_extracted ≈ res_melt.melt_extracted rtol=1e-12
            # Changing melting_model on restart must be refused by _restart_guard
            @test_throws ArgumentError run_semquad_simulation(
                deepcopy(qt_m), pr_m, copy(th0_m);
                p=2, tstop=2e-3, dt0=5e-4, maxsteps=4,
                linear=:direct, tracers=copy(sw_m),
                melting_model=mm_nolat, melting_scales=sc_run,
                restart_from=ck_melt)
        finally
            isfile(ck_melt) && rm(ck_melt)
        end
    end

    # -----------------------------------------------------------------------
    # (b) Two-phase Darcy-Stokes compaction (McKenzie 1984 / Dannberg & Heister 2016)
    # -----------------------------------------------------------------------
    @testset "(b) Two-phase Darcy-Stokes compaction & McKenzie 1-D benchmark" begin
        qt2 = Quadtree(3; Lx=1.0, cells_x=2, cells_y=2)
        for lf in collect(qt2.leaves)
            refine!(qt2, lf)
        end
        balance!(qt2)
        ss2 = make_semstokes(qt2, 2)
        sq2 = ss2.su
        eta1 = (x, y) -> 1.0 + 0.3 * y
        fx0 = (x, y) -> 0.0
        fz1 = (x, y) -> 10.0 * sin(pi * x) * sin(pi * y)

        # 1. Lock-free phi == 0 exact reduction & V3-BUG-008 zero-NaN check
        for nperm in (1.0, 2.0, 3.0)
            dc0 = solve_semquad_darcy_compaction(sq2, qt2, zeros(sq2.N), zeros(sq2.N),
                                                 zeros(sq2.N), 0.0;
                                                 k0=1.0, n_perm=nperm, rho_f_gy=-1.0)
            @test all(==(0.0), dc0.p_c)
            @test all(isfinite, dc0.ux_f) && all(isfinite, dc0.uz_f)
        end
        u_ref, p_ref, _, _, _ = solve_semquad_stokes_var(ss2, qt2, eta1, fx0, fz1,
                                                         (x, y) -> 0.0, (x, y) -> 0.0;
                                                         bc=:free, deviatoric=true, linear=:direct)
        tp0 = solve_semquad_two_phase_stokes(ss2, qt2, eta1, fx0, fz1, 0.0;
                                             bc=:free, deviatoric=true, n_perm=3.0)
        @test maximum(abs, tp0.ux_s .- u_ref[1:sq2.N]) < 1e-12
        @test maximum(abs, tp0.uz_s .- u_ref[(sq2.N + 1):end]) < 1e-12
        @test maximum(abs, tp0.p_t .- p_ref) < 1e-11
        @test all(==(0.0), tp0.p_c)
        @test tp0.p_f == tp0.p_t
        @test tp0.ux_f == tp0.ux_s && tp0.uz_f == tp0.uz_s

        # 2. Exact 1-D analytical compaction-length decay for standalone Darcy-compaction
        #    Check both accuracy and h-convergence (4x4 -> 8x8 Q2 mesh)
        phi0 = 0.05
        k0_d = 100.0
        n_perm_d = 3.0
        eta_f_d = 1.0
        KD = k0_d * phi0^n_perm_d / eta_f_d   # 0.0125
        xi0 = 5.0
        delta0 = sqrt(KD * xi0)               # 0.25
        Gf = 3.0
        dc_sol = solve_semquad_darcy_compaction(sq2, qt2, zeros(sq2.N), zeros(sq2.N),
                                                zeros(sq2.N), phi0;
                                                k0=k0_d, n_perm=n_perm_d, eta_f=eta_f_d,
                                                xi_fun=(x, y, ph) -> xi0,
                                                rho_f_gy=-Gf)
        pc_ex_dc = [Gf * delta0 * sinh((y - 0.5) / delta0) / cosh(0.5 / delta0)
                    for (_, y) in sq2.coords]
        err_dc = norm(dc_sol.p_c .- pc_ex_dc) / norm(pc_ex_dc)
        @test err_dc < 1e-3

        # 3. Exact 1-D McKenzie (1984) coupled 3-field benchmark (deviatoric=true AND false)
        #    Use Q_3 / Q_2 Taylor-Hood (p=3) on a 4x4 mesh so p_c is quadratic Q_2
        #    and achieves < 1e-4 accuracy, cleanly distinguishing 4/3*eta vs 2*eta!
        qt_mc = Quadtree(4; Lx=1.0, cells_x=4, cells_y=4)
        for lf in collect(qt_mc.leaves)
            refine!(qt_mc, lf)
        end
        balance!(qt_mc)
        ss_mc = make_semstokes(qt_mc, 2)
        su_mc = ss_mc.su
        dc_fine = solve_semquad_darcy_compaction(su_mc, qt_mc, zeros(su_mc.N), zeros(su_mc.N),
                                                 zeros(su_mc.N), phi0;
                                                 k0=k0_d, n_perm=n_perm_d, eta_f=eta_f_d,
                                                 xi_fun=(x, y, ph) -> xi0,
                                                 rho_f_gy=-Gf)
        pc_ex_fine = [Gf * delta0 * sinh((y - 0.5) / delta0) / cosh(0.5 / delta0)
                      for (_, y) in su_mc.coords]
        err_dc_fine = norm(dc_fine.p_c .- pc_ex_fine) / norm(pc_ex_fine)
        @test err_dc_fine < 1e-4
        @test err_dc_fine < err_dc / 6.0   # >= O(h^3) spectral/Q2 convergence!

        # 3. Exact 1-D McKenzie (1984) coupled 3-field benchmark (deviatoric=true AND false)
        #    Verify spectral p-convergence (`p=3` vs `p=4`) on a 4x4 mesh and
        #    `< 1e-4` accuracy at `p=4`, cleanly distinguishing `4/3*eta` vs `2*eta`!
        qt_mc3 = Quadtree(3; Lx=1.0, cells_x=2, cells_y=2)
        for lf in collect(qt_mc3.leaves)
            refine!(qt_mc3, lf)
        end
        balance!(qt_mc3)
        ss_mc3 = make_semstokes(qt_mc3, 3)
        ss_mc4 = make_semstokes(qt_mc3, 4)
        sp_mc4 = ss_mc4.sp
        su_mc4 = ss_mc4.su
        eta_s0 = 1.5
        xi_c0 = 2.0
        rho_s_g = 5.0
        rho_f_g = 2.0
        drho_g = rho_s_g - rho_f_g
        for dev in (true, false)
            eta_eff = dev ? (4.0 / 3.0) * eta_s0 : 2.0 * eta_s0
            delta_c = sqrt((xi_c0 + eta_eff) * KD)
            sol_p3 = solve_semquad_two_phase_stokes(
                ss_mc3, qt_mc3, (x, y) -> eta_s0, (x, y) -> 0.0, (x, y) -> -rho_s_g,
                phi0;
                k0=k0_d, n_perm=n_perm_d, eta_f=eta_f_d,
                xi_fun=(x, y, ph) -> xi_c0,
                rho_f_gy=-rho_f_g, bc=:free, deviatoric=dev)
            pc_ex3 = [-(xi_c0 / (xi_c0 + eta_eff)) * drho_g * delta_c *
                      sinh((y - 0.5) / delta_c) / cosh(0.5 / delta_c)
                      for (_, y) in ss_mc3.sp.coords]
            err_pc3 = norm(sol_p3.p_c .- pc_ex3) / norm(pc_ex3)

            sol_mc = solve_semquad_two_phase_stokes(
                ss_mc4, qt_mc3, (x, y) -> eta_s0, (x, y) -> 0.0, (x, y) -> -rho_s_g,
                phi0;
                k0=k0_d, n_perm=n_perm_d, eta_f=eta_f_d,
                xi_fun=(x, y, ph) -> xi_c0,
                rho_f_gy=-rho_f_g, bc=:free, deviatoric=dev)
            pc_ex = [-(xi_c0 / (xi_c0 + eta_eff)) * drho_g * delta_c *
                     sinh((y - 0.5) / delta_c) / cosh(0.5 / delta_c)
                     for (_, y) in sp_mc4.coords]
            uz_ex = [KD * drho_g * (cosh((y - 0.5) / delta_c) / cosh(0.5 / delta_c) - 1.0)
                     for (_, y) in su_mc4.coords]
            err_pc = norm(sol_mc.p_c .- pc_ex) / norm(pc_ex)
            err_uz = norm(sol_mc.uz_s .- uz_ex) / norm(uz_ex)
            @test err_pc < 1e-4
            @test err_uz < 1e-4
            @test err_pc < err_pc3 / 20.0   # exponential spectral p-convergence!
            @test maximum(abs, sol_mc.ux_s) < 1e-11
            # Total volume conservation: phi*u_f + (1 - phi)*u_s ≈ 0 in interior
            tot_flux = [phi0 * sol_mc.uz_f[i] + (1.0 - phi0) * sol_mc.uz_s[i]
                        for i in 1:su_mc4.N if 0.15 < su_mc4.coords[i][2] < 0.85]
            @test maximum(abs, tot_flux) / maximum(abs, sol_mc.uz_s) < 5e-3
        end

        # 4. Mixed partially-melted patch + solid phi == 0 domain (lock-free & NaN-free)
        phi_patch = (x, y) -> (0.25 < x < 0.75 && 0.25 < y < 0.75) ? 0.04 : 0.0
        sol_mix = solve_semquad_two_phase_stokes(
            ss2, qt2, (x, y) -> 1.0, (x, y) -> 0.0, (x, y) -> -4.0,
            phi_patch; k0=10.0, n_perm=2.0, eta_f=1.0, eta_s=1.0,
            rho_f_gy=-1.0, bc=:free, deviatoric=true)
        @test all(isfinite, sol_mix.ux_s) && all(isfinite, sol_mix.uz_s)
        @test all(isfinite, sol_mix.p_c) && all(isfinite, sol_mix.uz_f)
        @test maximum(abs, sol_mix.p_c) > 1e-4
        # Corner DOFs strictly outside the melt patch must have p_c == 0
        for (i, (x, y)) in enumerate(ss2.sp.coords)
            if x <= 1e-12 && y <= 1e-12
                @test sol_mix.p_c[i] == 0.0
            end
        end

        # 5. AMR hanging-node C^0 conformity of p_c (V3-BUG-035) & AbstractVector view (V3-BUG-038)
        qt_hn = Quadtree(4; Lx=1.0, cells_x=2, cells_y=2)
        refine!(qt_hn, (0, 0, 0))
        refine!(qt_hn, (1, 1, 1))
        balance!(qt_hn)
        ss_hn = make_semstokes(qt_hn, 3)
        phi_vec = [((0.15 < x < 0.85 && 0.15 < y < 0.85) ? 0.04 : 0.0) for (x, y) in ss_hn.sp.coords]
        sol_hn = solve_semquad_two_phase_stokes(
            ss_hn, qt_hn, (x, y) -> 1.0, (x, y) -> 0.0, (x, y) -> -4.0,
            view(phi_vec, :); k0=10.0, n_perm=2.0, eta_f=1.0, eta_s=1.0,
            rho_f_gy=-1.0, bc=:free, deviatoric=true)
        @test all(isfinite, sol_hn.p_c) && maximum(abs, sol_hn.p_c) > 1e-4
        cons_hn = semquad_constraints(ss_hn.sp, qt_hn)
        @test !isempty(cons_hn)
        max_hang_err = maximum(abs(sol_hn.p_c[s] - sum(ws[k] * sol_hn.p_c[mids[k]] for k in eachindex(mids)))
                               for (s, (mids, ws)) in cons_hn)
        @test max_hang_err < 1e-13
    end

    # -----------------------------------------------------------------------
    # (c) 1-D Parameterized Core Cooling (`CoreCoolingModel`) + AMR + Checkpoint
    # -----------------------------------------------------------------------
    @testset "(c) 1-D Core cooling, analytical cooling curve, AMR & restart" begin
        # 1. Dimensional MantleScales constructor & inner-core/radiogenic physics
        sc_e = MantleScales(D=2.89e6, rho0=3300.0, g=9.81, alpha=3e-5, cp=1250.0,
                            k=4.125, dT=3700.0, T_surf=300.0)
        cc_e = CoreCoolingModel(sc_e; R_c=3.48e6, rho_c=10900.0, c_pc=840.0,
                                T_cmb0_K=4000.0, Q_rad_W=2.0e12, half_life_Gyr=1.25,
                                T_ic_start_K=3800.0, dric_dT_mK=-4000.0)
        @test cc_e.T_cmb0 ≈ 1.0 atol=1e-12
        @test cc_e.geom_factor ≈ 4 * pi * (3.48e6 / 2.89e6)^2 atol=1e-12
        @test core_heat_capacity(cc_e, 1.0) ≈ cc_e.C_core atol=1e-14
        @test core_heat_capacity(cc_e, 0.90) > cc_e.C_core   # inner core freezing below T_ic_start
        @test core_radiogenic_heating(cc_e, 0.0) ≈ 2.0e12 / (sc_e.k * sc_e.dT * sc_e.D) atol=1e-12
        @test core_radiogenic_heating(cc_e, cc_e.half_life) ≈
              0.5 * core_radiogenic_heating(cc_e, 0.0) atol=1e-12

        # 2. Analytical 1-D conductive slab + lumped core capacitance cooling curve
        #    When Ra = 0 (pure conduction), C_core = 10, geom_factor = 1, T(y,0) = 1 - y:
        #    q_cmb ≈ T_cmb(t) (quasi-steady for C_core >> 1), exact eigenmode decay
        #    gives T_cmb(t) = sum_n A_n exp(-lam_n^2 t) where tan(lam_n) = -C_core * lam_n!
        qt_cc = Quadtree(3; Lx=1.0, cells_x=2, cells_y=2)
        for lf in collect(qt_cc.leaves)
            refine!(qt_cc, lf)
        end
        balance!(qt_cc)
        sq_cc = make_semquad(qt_cc, 2)
        pr_cc = Params(Ra=0.0, eta_law=:expT, deta_T=1.0, bc=:free)
        th0_cc = zeros(Float64, sq_cc.N)
        C_c = 10.0
        cc_mod = CoreCoolingModel(C_core=C_c, T_cmb0=1.0, geom_factor=1.0)
        t_end = 0.5
        res_cc = run_semquad_simulation(deepcopy(qt_cc), pr_cc, copy(th0_cc);
                                        p=2, tstop=t_end, dt0=0.02, maxsteps=25,
                                        linear=:direct, core_cooling=cc_mod)
        # Solve exact lowest eigenvalue lam_1 * tan(lam_1) = 1/C_core (Wait:
        # for T(1)=0, T_y(0) = -C_c * T_t(0) = +C_c * lam^2 * T(0) ->
        # T(y) = sin(lam*(1-y)), T_y(0) = -lam*cos(lam) = C_c*lam^2*sin(lam) ->
        # cot(lam) = -C_c*lam? Wait: T_t = T_yy = -lam^2 T, C_c T_t(0) = +T_y(0) = -lam cos(lam),
        # so -C_c lam^2 sin(lam) = -lam cos(lam) => C_c * lam * tan(lam) = 1!)
        # Find exact fundamental eigenvalue lam_1 in (0, pi/2) solving C_c * lam * tan(lam) = 1
        lo = 1e-6; hi = 0.49 * pi
        for _ in 1:60
            mid = 0.5 * (lo + hi)
            if C_c * mid * tan(mid) < 1.0
                lo = mid
            else
                hi = mid
            end
        end
        lam1 = 0.5 * (lo + hi)
        # Check T_cmb decreases monotonically and matches quasi-steady/eigenmode decay
        @test res_cc.T_cmb < 1.0
        @test all(diff(res_cc.T_cmb_history) .< 0.0)
        T_exact_approx = exp(-lam1^2 * t_end)
        @test abs(res_cc.T_cmb - T_exact_approx) / T_exact_approx < 2e-2
        # Check bottom wall temperature of final solution equals penultimate/current T_cmb
        bot_nodes = [i for (i, (_, y)) in enumerate(res_cc.ss.su.coords) if y <= 1e-14]
        T_bot_final = [1.0 + res_cc.theta[i] for i in bot_nodes]
        @test maximum(abs, T_bot_final .- res_cc.T_cmb_history[end - 1]) < 1e-12

        # 3. Core cooling + AMR (V3-BUG-005: zero_walls_theta MUST be false) + HDF5 checkpoint bitwise restart
        qt_amr = Quadtree(4; Lx=1.0, cells_x=2, cells_y=2)
        for lf in collect(qt_amr.leaves)
            refine!(qt_amr, lf)
        end
        balance!(qt_amr)
        sq_amr = make_semquad(qt_amr, 2)
        pr_amr = Params(Ra=5e3, eta_law=:expT, deta_T=2.0, bc=:free)
        th0_amr = [0.05 * sin(pi * y) * cos(pi * x) for (x, y) in sq_amr.coords]
        cc_amr = CoreCoolingModel(C_core=0.5, T_cmb0=1.0, geom_factor=1.0)
        ckpath = tempname() * ".h5"
        try
            res_full = run_semquad_simulation(
                deepcopy(qt_amr), pr_amr, copy(th0_amr);
                p=2, tstop=1.0, dt0=0.01, maxsteps=6,
                amr_every=2, refine_frac=0.25, max_level=3,
                linear=:direct, core_cooling=cc_amr)
            res_p1 = run_semquad_simulation(
                deepcopy(qt_amr), pr_amr, copy(th0_amr);
                p=2, tstop=1.0, dt0=0.01, maxsteps=3,
                amr_every=2, refine_frac=0.25, max_level=3,
                linear=:direct, core_cooling=cc_amr,
                checkpoint_path=ckpath)
            st_ck = load_semquad_state(ckpath)
            @test st_ck.T_cmb == res_p1.T_cmb
            @test st_ck.q_cmb_prev !== nothing
            # Check G297 invariant: all HDF5 root attrs in CHECKPOINT_RESERVED_ATTRS
            h5open(ckpath, "r") do f
                for k in keys(HDF5.attrs(f))
                    @test k in QuaST.CHECKPOINT_RESERVED_ATTRS
                end
            end
            res_p2 = run_semquad_simulation(
                deepcopy(qt_amr), pr_amr, copy(th0_amr);
                p=2, tstop=1.0, dt0=0.01, maxsteps=6,
                amr_every=2, refine_frac=0.25, max_level=3,
                linear=:direct, core_cooling=cc_amr,
                restart_from=ckpath)
            # Bitwise exact restart across AMR + dynamic T_cmb!
            @test res_p2.T_cmb === res_full.T_cmb
            @test res_p2.theta == res_full.theta
            @test res_p2.ux == res_full.ux && res_p2.uz == res_full.uz
            # Verify AMR did NOT wipe bottom wall theta back to 0 (V3-BUG-005!)
            bot_amr = [i for (i, (_, y)) in enumerate(res_full.ss.su.coords) if y <= 1e-14]
            @test maximum(abs, res_full.theta[bot_amr]) > 1e-3
            # V3-BUG-039: changing core_cooling on restart must be refused by _restart_guard
            cc_other = CoreCoolingModel(C_core=2.0, T_cmb0=1.0, geom_factor=1.0)
            @test_throws ArgumentError run_semquad_simulation(
                deepcopy(qt_amr), pr_amr, copy(th0_amr);
                p=2, tstop=1.0, dt0=0.01, maxsteps=6,
                amr_every=2, refine_frac=0.25, max_level=3,
                linear=:direct, core_cooling=cc_other,
                restart_from=ckpath)
        finally
            isfile(ckpath) && rm(ckpath)
        end
    end

    # -----------------------------------------------------------------------
    # (d) Deterministic Multi-Threaded Speedup (bitwise nt=1 vs nt=4 + G300)
    # -----------------------------------------------------------------------
    @testset "(d) Deterministic multi-threaded parity & SolverContext isolation" begin
        nt_req = max(2, min(4, Threads.nthreads()))
        # Box mesh
        qt_t = Quadtree(3; Lx=1.0, cells_x=2, cells_y=2)
        for lf in collect(qt_t.leaves)
            refine!(qt_t, lf)
        end
        balance!(qt_t)
        ss_t = make_semstokes(qt_t, 2)
        sq_t = ss_t.su
        pr_t = Params(Ra=1e4, eta_law=:composite, eta_T0=0.5, comp_Ad=1.0, comp_Ed=2.0,
                      comp_As=1.0, comp_Es=2.0, comp_n=3.0, deviatoric=true, bc=:free)
        th_t = [0.1 * sin(pi * y) * cos(pi * x) for (x, y) in sq_t.coords]
        ux_t = [sin(pi * x) * cos(pi * y) for (x, y) in sq_t.coords]
        uz_t = [-cos(pi * x) * sin(pi * y) for (x, y) in sq_t.coords]
        uf_t = vcat(ux_t, uz_t)
        eta_fn = (x, y) -> 1.0 + 0.5 * sin(pi * x) * cos(pi * y)
        deta_eps = (x, y, ed) -> -0.2 / (1.0 + ed)

        # 1. semquad_eta_field bitwise parity
        kop_b = semquad_kop(ss_t, qt_t; deviatoric=true)
        ev1 = semquad_eta_field(kop_b, eta_fn; nthreads=1)
        evN = semquad_eta_field(kop_b, eta_fn; nthreads=nt_req)
        @test ev1 == evN

        # 2. semquad_kgeo_data, semquad_apply_Kgeo!, semquad_apply_Kgeo_transpose! bitwise parity
        gd1 = semquad_kgeo_data(kop_b, uf_t, deta_eps; etav=ev1, nthreads=1)
        gdN = semquad_kgeo_data(kop_b, uf_t, deta_eps; etav=ev1, nthreads=nt_req)
        @test gd1.gc == gdN.gc && gd1.exx == gdN.exx && gd1.exz == gdN.exz
        vtest = [0.3 * sin(2 * pi * x) + 0.2 * y for (x, y) in sq_t.coords]
        vtest2 = vcat(vtest, -0.5 .* vtest)
        o1 = zeros(2 * sq_t.N); oN = zeros(2 * sq_t.N)
        semquad_apply_Kgeo!(o1, kop_b, gd1, vtest2; nthreads=1)
        # Repeat 20 times to catch any thread-local closure-boxing race (V3-BUG-026)
        kgeo_all_eq = true
        for _ in 1:20
            semquad_apply_Kgeo!(oN, kop_b, gdN, vtest2; nthreads=nt_req)
            o1 == oN || (kgeo_all_eq = false)
        end
        @test kgeo_all_eq
        ot1 = zeros(2 * sq_t.N); otN = zeros(2 * sq_t.N)
        semquad_apply_Kgeo_transpose!(ot1, kop_b, gd1, vtest2; nthreads=1)
        semquad_apply_Kgeo_transpose!(otN, kop_b, gdN, vtest2; nthreads=nt_req)
        @test ot1 == otN
        # Check exact transpose identity <Kgeo v, w> == <v, Kgeo' w>
        wtest = vcat(cos.(vtest), sin.(vtest))
        ow = zeros(2 * sq_t.N)
        semquad_apply_Kgeo_transpose!(ow, kop_b, gd1, wtest; nthreads=1)
        @test abs(dot(o1, wtest) - dot(vtest2, ow)) / max(abs(dot(o1, wtest)), 1e-30) < 1e-14

        # 3. Tracers: advect (RK2 & RK4), relocate, stress, plastic strain, project
        sw1 = init_tracers(sq_t, (x, y) -> y < 0.5 ? 1.0 : 0.0; per_leaf=16,
                           names=["C1"], seed=11)
        sw1.chi = fill(0.1, length(sw1))
        sw1.txx = fill(0.2, length(sw1)); sw1.tyy = fill(-0.2, length(sw1)); sw1.txy = fill(0.05, length(sw1))
        swN = copy(sw1)
        advect_tracers!(sw1, sq_t, ux_t, uz_t, 1e-3; scheme=:rk4, nthreads=1)
        advect_tracers!(swN, sq_t, ux_t, uz_t, 1e-3; scheme=:rk4, nthreads=nt_req)
        @test sw1.x == swN.x && sw1.y == swN.y && sw1.leaf == swN.leaf
        relocate_tracers!(sw1, sq_t; nthreads=1)
        relocate_tracers!(swN, sq_t; nthreads=nt_req)
        @test sw1.leaf == swN.leaf
        advance_tracer_stress!(sw1, sq_t, ux_t, uz_t, 1e-3, eta_fn, 10.0; nthreads=1)
        advance_tracer_stress!(swN, sq_t, ux_t, uz_t, 1e-3, eta_fn, 10.0; nthreads=nt_req)
        @test sw1.txx == swN.txx && sw1.tyy == swN.tyy && sw1.txy == swN.txy
        pr_pl = Params(Ra=1e4, eta_law=:expT, deta_T=2.0, yield_c=0.5,
                       eta_min=1e-4, weak_f=0.5, weak_eps_ref=1.0)
        pv0 = zeros(ss_t.sp.N)
        advance_tracer_plastic_strain!(sw1, sq_t, ss_t.sp, ux_t, uz_t, pv0, th_t, pr_pl, 1e-3; nthreads=1)
        advance_tracer_plastic_strain!(swN, sq_t, ss_t.sp, ux_t, uz_t, pv0, th_t, pr_pl, 1e-3; nthreads=nt_req)
        @test sw1.chi == swN.chi
        p1 = project_tracers_to_semquad(sw1, sq_t, qt_t; field=1, nthreads=1)
        pN = project_tracers_to_semquad(swN, sq_t, qt_t; field=1, nthreads=nt_req)
        pN2 = project_tracers_to_semquad(swN, sq_t, qt_t; field=1, nthreads=nt_req)
        @test maximum(abs, p1 .- pN) < 1e-14
        @test pN == pN2   # deterministic run-to-run

        # 4. DG-SEM advection bitwise parity on both box AND curved annulus
        dg1 = init_dg_field(sq_t, (x, y) -> exp(-20 * ((x - 0.5)^2 + (y - 0.5)^2)); name="C")
        dgN = deepcopy(dg1)
        advance_dg_field!(dg1, sq_t, qt_t, ux_t, uz_t, 5e-3; nthreads=1)
        advance_dg_field!(dgN, sq_t, qt_t, ux_t, uz_t, 5e-3; nthreads=nt_req)
        @test dg1.vals == dgN.vals

        qt_a = Quadtree(3; Lx=1.0, cells_x=2, cells_y=2)
        for lf in collect(qt_a.leaves)
            refine!(qt_a, lf)
        end
        balance!(qt_a)
        g_ann = PolarAnnulus(1.22, 2.22, 0.5 * pi; seam=:wall)
        sq_a = make_semquad(qt_a, 2; geom=g_ann)
        ux_a = [-y for (x, y) in sq_a.coords]
        uz_a = [x for (x, y) in sq_a.coords]
        dga1 = init_dg_field(sq_a, (x, y) -> sin(x) * cos(y); name="Ca")
        dgaN = deepcopy(dga1)
        advance_dg_field!(dga1, sq_a, qt_a, ux_a, uz_a, 2e-3; nthreads=1)
        advance_dg_field!(dgaN, sq_a, qt_a, ux_a, uz_a, 2e-3; nthreads=nt_req)
        @test dga1.vals == dgaN.vals

        # 5. Driver-level V3-BUG-006 parity (assemble_threads + tracer_threads + dg_threads) & G300 context
        pr_dr = Params(Ra=5e3, eta_law=:expT, deta_T=3.0, bc=:free)
        th_dr = [0.1 * sin(pi * y) * cos(pi * x) for (x, y) in sq_t.coords]
        sw_dr = init_tracers(sq_t, (x, y) -> y < 0.5 ? 1.0 : 0.0; per_leaf=9,
                             names=["C1"], seed=21)
        ctx_iso = SolverContext()
        r_ser = run_semquad_simulation(deepcopy(qt_t), pr_dr, copy(th_dr);
                                       p=2, tstop=2e-3, dt0=1e-3, maxsteps=2,
                                       linear=:direct, tracers=copy(sw_dr),
                                       assemble_threads=1, tracer_threads=1,
                                       context=ctx_iso)
        r_par = run_semquad_simulation(deepcopy(qt_t), pr_dr, copy(th_dr);
                                       p=2, tstop=2e-3, dt0=1e-3, maxsteps=2,
                                       linear=:direct, tracers=copy(sw_dr),
                                       assemble_threads=nt_req, tracer_threads=nt_req,
                                       context=SolverContext())
        @test maximum(abs, r_ser.theta .- r_par.theta) < 1e-13
        @test maximum(abs, r_ser.ux .- r_par.ux) < 1e-13
        @test r_ser.tracers.x ≈ r_par.tracers.x atol=1e-13
        # DG driver threading parity
        dg_dr = init_dg_field(sq_t, (x, y) -> y < 0.5 ? 1.0 : 0.0; name="C1")
        rdg1 = run_semquad_simulation(deepcopy(qt_t), pr_dr, copy(th_dr);
                                      p=2, tstop=2e-3, dt0=1e-3, maxsteps=2,
                                      linear=:direct, dg_fields=deepcopy(dg_dr),
                                      assemble_threads=1, dg_threads=1)
        rdgN = run_semquad_simulation(deepcopy(qt_t), pr_dr, copy(th_dr);
                                      p=2, tstop=2e-3, dt0=1e-3, maxsteps=2,
                                      linear=:direct, dg_fields=deepcopy(dg_dr),
                                      assemble_threads=nt_req, dg_threads=nt_req)
        @test maximum(abs, rdg1.dg_fields[1].vals .- rdgN.dg_fields[1].vals) < 1e-13

        # 6. TOML parameter card round-trip of W5 threading driver keys (V3-BUG-040)
        toml_thr = """
        [meta]
        schema_version = 1
        [geometry]
        type = "CartesianBox"
        Lx = 1.0
        [mesh]
        p = 2
        maxlevel = 3
        [physics]
        Ra = 1000.0
        [driver]
        assemble_threads = 2
        tracer_threads = 3
        dg_threads = 4
        """
        card_thr = parse_toml_card(toml_thr)
        @test card_thr.driver.assemble_threads == 2
        @test card_thr.driver.tracer_threads == 3
        @test card_thr.driver.dg_threads == 4
    end

    # -----------------------------------------------------------------------
    # (e) Discrete Steady & Transient Stokes-Energy Adjoint
    # -----------------------------------------------------------------------
    @testset "(e) Discrete adjoint J' dot-product, steady & transient sensitivities" begin
        qt_ad = Quadtree(3; Lx=1.0, cells_x=2, cells_y=2)
        for lf in collect(qt_ad.leaves)
            refine!(qt_ad, lf)
        end
        balance!(qt_ad)

        # Helper to build rheology factory `make_eta` for a given Params & space
        function make_eta_for(sq::SemQuad, pr::Params, lvs::Set{NTuple{3,Int}})
            g = sq.geom
            N = sq.N
            return (th, uf, pf) -> begin
                uxv = uf[1:N]; uzv = uf[(N + 1):(2 * N)]
                T_at = g isa CartesianBox ?
                       ((x, y) -> Tbar(y, pr.H) + QuaST._semquad_eval_at(sq, th, x, y, lvs)) :
                       ((x, y) -> semquad_base_T(pr, g, x, y) + QuaST._semquad_eval_at(sq, th, x, y, lvs))
                h_at = g isa CartesianBox ? ((x, y) -> y) : ((x, y) -> height(g, x, y))
                if pr.eta_law === :composite
                    ed_at = (x, y) -> semquad_strain_rate_at(sq, uxv, uzv, x, y, lvs)
                    ef = (x, y) -> eta_composite_at(T_at(x, y), ed_at(x, y), h_at(x, y), pr)[1]
                    dTf = (x, y) -> deta_composite_at(T_at(x, y), ed_at(x, y), h_at(x, y), pr)[1]
                    def = (x, y, ed) -> deta_composite_at(T_at(x, y), ed, h_at(x, y), pr)[2]
                    return (ef, dTf, def)
                else
                    ef = (x, y) -> eta_at(T_at(x, y), h_at(x, y), pr)[1]
                    dTf = (x, y) -> deta_dT_at(T_at(x, y), h_at(x, y), pr)
                    return (ef, dTf, nothing)
                end
            end
        end

        # 1. Exact dot-product test `<J v, w> == <v, J' w>` across 3 distinct regimes:
        #    (i) CartesianBox + :expT + deviatoric=false
        #    (ii) CartesianBox + :composite (Kgeo!) + deviatoric=true + Di > 0 (dissipation + adiabatic)
        #    (iii) PolarAnnulus mapped geometry + :expT + deviatoric=true
        cases_dp = [
            ("Box expT", CartesianBox(qt_ad),
             Params(Ra=2e3, eta_law=:expT, deta_T=4.0, deviatoric=false, bc=:free)),
            ("Box composite+Di", CartesianBox(qt_ad),
             Params(Ra=2e3, eta_law=:composite, eta_T0=0.5, comp_Ad=1.0, comp_Ed=2.0,
                    comp_As=0.5, comp_Es=1.5, comp_n=3.0, deviatoric=true,
                    Di=0.15, heating_adiabatic=true, heating_dissipation=true, bc=:free)),
            ("PolarAnnulus", PolarAnnulus(1.22, 2.22, 0.5 * pi; seam=:wall),
             Params(Ra=2e3, eta_law=:expT, deta_T=3.0, deviatoric=true, bc=:free)),
        ]
        for (cname, g_c, pr_c) in cases_dp
            ss_c = make_semstokes(qt_ad, 2; geom=g_c)
            sq_c = ss_c.su
            N_c = sq_c.N
            lvs_c = Set(qt_ad.leaves)
            mk_c = make_eta_for(sq_c, pr_c, lvs_c)
            th_c = [0.15 * sin(pi * height(g_c, x, y)) * cos(pi * x) for (x, y) in sq_c.coords]
            uf_c = vcat([0.3 * sin(pi * x) * cos(pi * y) for (x, y) in sq_c.coords],
                        [-0.3 * cos(pi * x) * sin(pi * y) for (x, y) in sq_c.coords])
            pf_c = zeros(Float64, ss_c.sp.N)
            ctx_c = QuaST._semquad_step_residual_ctx(
                ss_c, qt_ad, pr_c, th_c, th_c, th_c, uf_c, pf_c, mk_c, lvs_c;
                dt=0.05, dt_prev=0.05, firststep=true, use_mg=false)
            Mv_x_c, Mv_c = g_c isa CartesianBox ?
                           (nothing, buoyancy_mass_matrix(sq_c, pr_c)) :
                           QuaST._semquad_mapped_buoyancy_masses(sq_c, pr_c)
            ndof = ctx_c.nf + ctx_c.nfp + ctx_c.nt
            v_r = [sin(1.7 * i) for i in 1:ndof]
            w_r = [cos(2.3 * i + 0.4) for i in 1:ndof]
            Jv = QuaST.semquad_step_jvp(ctx_c, th_c, uf_c, v_r, Mv_c;
                                        N=N_c, sq=sq_c, q=ss_c.q, pr=pr_c,
                                        Mv_x=Mv_x_c)
            JTw = semquad_adjoint_jtvp(ctx_c, th_c, uf_c, w_r, Mv_c;
                                       N=N_c, sq=sq_c, q=ss_c.q, pr=pr_c,
                                       Mv_x=Mv_x_c)
            dp1 = dot(Jv, w_r)
            dp2 = dot(v_r, JTw)
            rel_dp = abs(dp1 - dp2) / max(abs(dp1), abs(dp2), 1e-30)
            @test rel_dp < 1e-13
        end

        # 1b. V3-BUG-037: Exact dot-product identity with Di > 0 & Drucker-Prager dp_fun != nothing
        let ss_dp = make_semstokes(qt_ad, 2),
            sq_dp = ss_dp.su, N_dp = sq_dp.N, lvs_dp = Set(qt_ad.leaves),
            pr_dp = Params(Ra=2e3, eta_law=:expT, deta_T=2.0, yield_c=0.4, yield_phi=0.2,
                           eta_min=1e-3, deviatoric=true, Di=0.2,
                           heating_dissipation=true, bc=:free),
            th_dp = [0.15 * sin(pi * y) * cos(pi * x) for (x, y) in sq_dp.coords],
            uf_dp = vcat([0.8 * sin(pi * x) * cos(pi * y) for (x, y) in sq_dp.coords],
                         [-0.8 * cos(pi * x) * sin(pi * y) for (x, y) in sq_dp.coords]),
            pf_dp = [0.5 * (1.0 - y) + 0.1 * sin(pi * x) for (x, y) in ss_dp.sp.coords],
            mk_dp = (th, uf, pf) -> begin
                uxv = uf[1:N_dp]; uzv = uf[(N_dp + 1):(2 * N_dp)]
                T_at = (x, y) -> Tbar(y, pr_dp.H) + QuaST._semquad_eval_at(sq_dp, th, x, y, lvs_dp)
                ed_at = (x, y) -> semquad_strain_rate_at(sq_dp, uxv, uzv, x, y, lvs_dp)
                p_at = (x, y) -> QuaST._semquad_eval_at(ss_dp.sp, pf, x, y, lvs_dp)
                ef = (x, y) -> semquad_visco_plastic_eta(T_at(x, y), y, ed_at(x, y), p_at(x, y), 0.0, pr_dp)
                dTf = (x, y) -> semquad_dp_deta_T(T_at(x, y), y, ed_at(x, y), p_at(x, y), 0.0, pr_dp)
                def = (x, y, ed) -> semquad_deta_dp_eps(T_at(x, y), y, ed, p_at(x, y), 0.0, pr_dp)
                dpf = (x, y, ed, pq) -> semquad_deta_dp(T_at(x, y), y, ed, pq, 0.0, pr_dp)
                return (ef, dTf, def, dpf)
            end,
            ctx_dp = QuaST._semquad_step_residual_ctx(
                ss_dp, qt_ad, pr_dp, th_dp, th_dp, th_dp, uf_dp, pf_dp, mk_dp, lvs_dp;
                dt=0.05, dt_prev=0.05, firststep=true, use_mg=false),
            Mv_dp = buoyancy_mass_matrix(sq_dp, pr_dp),
            ndof_dp = ctx_dp.nf + ctx_dp.nfp + ctx_dp.nt,
            vr_dp = [sin(1.3 * i) for i in 1:ndof_dp],
            wr_dp = [cos(2.1 * i + 0.3) for i in 1:ndof_dp]
            Jv_dp = QuaST.semquad_step_jvp(ctx_dp, th_dp, uf_dp, vr_dp, Mv_dp;
                                           N=N_dp, sq=sq_dp, q=ss_dp.q, pr=pr_dp)
            JTw_dp = semquad_adjoint_jtvp(ctx_dp, th_dp, uf_dp, wr_dp, Mv_dp;
                                          N=N_dp, sq=sq_dp, q=ss_dp.q, pr=pr_dp)
            dp1_dp = dot(Jv_dp, wr_dp); dp2_dp = dot(vr_dp, JTw_dp)
            @test abs(dp1_dp - dp2_dp) / max(abs(dp1_dp), abs(dp2_dp), 1e-30) < 1e-13
        end

        # 2. Steady sensitivity gradients vs centered FD for :Ra, :H, :Twall_bot, and :eta_field
        #    Spin up a genuinely convecting nonlinear steady state (Ra = 1e4, Vrms > 15)
        #    and polish with Newton to 1e-12.
        ss_st = make_semstokes(qt_ad, 2)
        sq_st = ss_st.su
        N_st = sq_st.N
        lvs_st = Set(qt_ad.leaves)
        pr_st = Params(Ra=1.0e4, H=0.5, eta_law=:expT, deta_T=3.0, bc=:free)
        th_init = [0.2 * sin(pi * y) * cos(pi * x) for (x, y) in sq_st.coords]
        M_st = semquad_mass(sq_st)
        spin = run_semquad_simulation(deepcopy(qt_ad), pr_st, copy(th_init);
                                      p=2, tstop=0.3, dt0=0.02, maxsteps=15,
                                      linear=:direct)
        th_seed = spin.theta; ux_seed = spin.ux; uz_seed = spin.uz; p_seed = spin.pv

        function solve_steady_coupled(pr_in::Params;
                                      eta_bump::Union{Nothing,Vector{Float64}}=nothing,
                                      th_guess::Vector{Float64}=th_seed,
                                      ux_guess::Vector{Float64}=ux_seed,
                                      uz_guess::Vector{Float64}=uz_seed,
                                      pv_guess::Vector{Float64}=p_seed)
            mk_in = (th, uf, pf) -> begin
                ef = if eta_bump === nothing
                    (x, y) -> eta_at(Tbar(y, pr_in.H) + QuaST._semquad_eval_at(sq_st, th, x, y, lvs_st), y, pr_in)[1]
                else
                    (x, y) -> eta_at(Tbar(y, pr_in.H) + QuaST._semquad_eval_at(sq_st, th, x, y, lvs_st), y, pr_in)[1] +
                              QuaST._semquad_eval_at(sq_st, eta_bump, x, y, lvs_st)
                end
                dTf = (x, y) -> deta_dT_at(Tbar(y, pr_in.H) + QuaST._semquad_eval_at(sq_st, th, x, y, lvs_st), y, pr_in)
                return (ef, dTf, nothing)
            end
            nrs = semquad_step_newton(ss_st, qt_ad, pr_in, th_guess, th_guess,
                                      ux_guess, uz_guess, pv_guess,
                                      mk_in; dt=1e30, dt_prev=1e30, firststep=true,
                                      tol=1e-12, maxit=25, linear=:direct)
            @assert nrs.converged
            return nrs, mk_in
        end

        st_base, mk_base = solve_steady_coupled(pr_st)
        @test norm(st_base.ux) > 10.0 && norm(st_base.theta) > 0.5
        # Smooth objective: Phi(u, theta) = 0.5 * theta' * M * theta + 0.5 * (ux' M ux + uz' M uz)
        # (Use interior-weighted w_th so boundary u0 perturbations have zero partial derivative!)
        w_int = [((y > 1e-12 && y < 1.0 - 1e-12) ? 1.0 : 0.0) for (_, y) in sq_st.coords]
        phi_obj(st) = 0.5 * dot(w_int .* st.theta, M_st * (w_int .* st.theta)) +
                      0.5 * (dot(st.ux, M_st * st.ux) + dot(st.uz, M_st * st.uz))
        dPhi_du = vcat(M_st * st_base.ux, M_st * st_base.uz)
        dPhi_dp = zeros(ss_st.sp.N)
        dPhi_dth = w_int .* (M_st * (w_int .* st_base.theta))

        adj_st = solve_semquad_adjoint_steady(
            ss_st, qt_ad, pr_st, st_base.theta, st_base.ux, st_base.uz, st_base.pv,
            mk_base, dPhi_du, dPhi_dp, dPhi_dth; tol=1e-12)
        @test adj_st.rel < 1e-11

        # :Ra gradient vs FD
        g_Ra = semquad_sensitivity_gradient(ss_st, qt_ad, pr_st, st_base, adj_st, mk_base, :Ra)
        dRa = 1e-2
        st_Rap, _ = solve_steady_coupled(Params(Ra=pr_st.Ra + dRa, H=pr_st.H, eta_law=:expT, deta_T=3.0, bc=:free);
                                         th_guess=st_base.theta, ux_guess=st_base.ux, uz_guess=st_base.uz, pv_guess=st_base.pv)
        st_Ram, _ = solve_steady_coupled(Params(Ra=pr_st.Ra - dRa, H=pr_st.H, eta_law=:expT, deta_T=3.0, bc=:free);
                                         th_guess=st_base.theta, ux_guess=st_base.ux, uz_guess=st_base.uz, pv_guess=st_base.pv)
        fd_Ra = (phi_obj(st_Rap) - phi_obj(st_Ram)) / (2 * dRa)
        @test abs(g_Ra - fd_Ra) / max(abs(fd_Ra), 1e-12) < 1e-7

        # :Twall_bot gradient vs FD
        g_Tb = semquad_sensitivity_gradient(ss_st, qt_ad, pr_st, st_base, adj_st, mk_base, :Twall_bot)
        dTb = 1e-5
        st_Tbp, _ = solve_steady_coupled(Params(Ra=pr_st.Ra, H=pr_st.H, Twall_bot=1.0 + dTb, eta_law=:expT, deta_T=3.0, bc=:free);
                                         th_guess=st_base.theta, ux_guess=st_base.ux, uz_guess=st_base.uz, pv_guess=st_base.pv)
        st_Tbm, _ = solve_steady_coupled(Params(Ra=pr_st.Ra, H=pr_st.H, Twall_bot=1.0 - dTb, eta_law=:expT, deta_T=3.0, bc=:free);
                                         th_guess=st_base.theta, ux_guess=st_base.ux, uz_guess=st_base.uz, pv_guess=st_base.pv)
        fd_Tb = (phi_obj(st_Tbp) - phi_obj(st_Tbm)) / (2 * dTb)
        @test abs(g_Tb - fd_Tb) / max(abs(fd_Tb), 1e-12) < 1e-7

        # :eta_field spatial sensitivity kernel vs directional FD
        g_eta = semquad_sensitivity_gradient(ss_st, qt_ad, pr_st, st_base, adj_st, mk_base, :eta_field)
        @test length(g_eta) == N_st
        dir_eta = [sin(pi * x) * sin(pi * y) for (x, y) in sq_st.coords]
        deps_e = 1e-5
        st_ep, _ = solve_steady_coupled(pr_st; eta_bump=deps_e .* dir_eta,
                                        th_guess=st_base.theta, ux_guess=st_base.ux, uz_guess=st_base.uz, pv_guess=st_base.pv)
        st_em, _ = solve_steady_coupled(pr_st; eta_bump=-deps_e .* dir_eta,
                                        th_guess=st_base.theta, ux_guess=st_base.ux, uz_guess=st_base.uz, pv_guess=st_base.pv)
        fd_eta = (phi_obj(st_ep) - phi_obj(st_em)) / (2 * deps_e)
        adj_eta_dir = dot(g_eta, dir_eta)
        @test abs(adj_eta_dir - fd_eta) / max(abs(fd_eta), 1e-12) < 1e-7

        # :H gradient (use constant viscosity so make_eta doesn't depend on H implicitly)
        pr_H = Params(Ra=1.0e4, H=0.5, eta_law=:const, eta_const=1.0, bc=:free)
        mk_H = (th, uf, pf) -> ((x, y) -> 1.0, (x, y) -> 0.0, nothing)
        nrs_H = semquad_step_newton(ss_st, qt_ad, pr_H, st_base.theta, st_base.theta,
                                    st_base.ux, st_base.uz, st_base.pv,
                                    mk_H; dt=1e30, dt_prev=1e30, firststep=true,
                                    tol=1e-12, maxit=20, linear=:direct)
        @assert nrs_H.converged
        adj_H = solve_semquad_adjoint_steady(
            ss_st, qt_ad, pr_H, nrs_H.theta, nrs_H.ux, nrs_H.uz, nrs_H.pv,
            mk_H, vcat(M_st * nrs_H.ux, M_st * nrs_H.uz), zeros(ss_st.sp.N),
            w_int .* (M_st * (w_int .* nrs_H.theta)); tol=1e-12)
        g_H = semquad_sensitivity_gradient(ss_st, qt_ad, pr_H, nrs_H, adj_H, mk_H, :H)
        dH = 1e-5
        nrs_Hp = semquad_step_newton(ss_st, qt_ad, Params(Ra=1.0e4, H=0.5 + dH, eta_law=:const, eta_const=1.0, bc=:free),
                                     nrs_H.theta, nrs_H.theta, nrs_H.ux, nrs_H.uz, nrs_H.pv,
                                     mk_H; dt=1e30, dt_prev=1e30, firststep=true, tol=1e-12, maxit=15, linear=:direct)
        nrs_Hm = semquad_step_newton(ss_st, qt_ad, Params(Ra=1.0e4, H=0.5 - dH, eta_law=:const, eta_const=1.0, bc=:free),
                                     nrs_H.theta, nrs_H.theta, nrs_H.ux, nrs_H.uz, nrs_H.pv,
                                     mk_H; dt=1e30, dt_prev=1e30, firststep=true, tol=1e-12, maxit=15, linear=:direct)
        fd_H = (phi_obj(nrs_Hp) - phi_obj(nrs_Hm)) / (2 * dH)
        @test abs(g_H - fd_H) / max(abs(fd_H), 1e-12) < 1e-7

        # 3. 5-step transient Backward Euler + BDF2 reverse-mode adjoint gradient vs FD
        #    (checks BOTH initial condition `grad_theta0` AND `:Ra` sensitivity!)
        dts_tr = [0.004, 0.005, 0.006, 0.005, 0.004]   # variable dt tests BDF2 ratio!
        pr_tr = Params(Ra=2.5e3, eta_law=:expT, deta_T=3.0, bc=:free)
        mk_tr = make_eta_for(sq_st, pr_tr, lvs_st)

        function forward_transient(pr_in::Params, th0_in::Vector{Float64})
            mk_in = make_eta_for(sq_st, pr_in, lvs_st)
            traj = NamedTuple[]
            th_cur = copy(th0_in)
            th_prev = copy(th0_in)
            ux_c = zeros(N_st); uz_c = zeros(N_st); pv_c = zeros(ss_st.sp.N)
            for (n, dtn) in enumerate(dts_tr)
                dtp = n == 1 ? dtn : dts_tr[n - 1]
                nrs = semquad_step_newton(ss_st, qt_ad, pr_in, th_prev, th_cur,
                                          ux_c, uz_c, pv_c, mk_in;
                                          dt=dtn, dt_prev=dtp, firststep=(n == 1),
                                          tol=1e-12, maxit=15, linear=:direct)
                @assert nrs.converged
                push!(traj, (theta=copy(nrs.theta), ux=copy(nrs.ux),
                             uz=copy(nrs.uz), pv=copy(nrs.pv), dt=dtn))
                th_prev = th_cur
                th_cur = copy(nrs.theta)
                ux_c = copy(nrs.ux); uz_c = copy(nrs.uz); pv_c = copy(nrs.pv)
            end
            return traj
        end

        traj0 = forward_transient(pr_tr, th_init)
        # Terminal + intermediate objective: 0.5*theta_5' M theta_5 + 0.25*u_3' M u_3
        obj_tr(tr) = 0.5 * dot(tr[end].theta, M_st * tr[end].theta) +
                     0.25 * (dot(tr[3].ux, M_st * tr[3].ux) + dot(tr[3].uz, M_st * tr[3].uz))
        dPhi_du_l = [n == 3 ? vcat(0.5 * (M_st * traj0[3].ux), 0.5 * (M_st * traj0[3].uz)) :
                     zeros(2 * N_st) for n in 1:length(dts_tr)]
        dPhi_dp_l = [zeros(ss_st.sp.N) for _ in 1:length(dts_tr)]
        dPhi_dth_l = [n == length(dts_tr) ? (M_st * traj0[end].theta) : zeros(N_st)
                      for n in 1:length(dts_tr)]

        adj_tr = solve_semquad_adjoint_transient(
            ss_st, qt_ad, pr_tr, th_init, traj0, mk_tr,
            dPhi_du_l, dPhi_dp_l, dPhi_dth_l; tol=1e-12)
        @test adj_tr.max_rel < 1e-11

        # Directional FD check on `grad_theta0`
        dir_th0 = [sin(pi * y) * (0.4 * cos(pi * x) + 0.3 * sin(2 * pi * x))
                   for (x, y) in sq_st.coords]
        eps_t0 = 1e-6
        fd_t0 = (obj_tr(forward_transient(pr_tr, th_init .+ eps_t0 .* dir_th0)) -
                 obj_tr(forward_transient(pr_tr, th_init .- eps_t0 .* dir_th0))) / (2 * eps_t0)
        adj_t0 = dot(adj_tr.grad_theta0, dir_th0)
        @test abs(adj_t0 - fd_t0) / max(abs(fd_t0), 1e-12) < 1e-7

        # Transient `:Ra` gradient vs FD across all 5 BDF2 steps
        g_Ra_tr = semquad_sensitivity_gradient(
            ss_st, qt_ad, pr_tr, traj0, adj_tr.adjoints, mk_tr, :Ra;
            theta0=th_init)
        dRa_tr = 1e-3
        fd_Ra_tr = (obj_tr(forward_transient(Params(Ra=pr_tr.Ra + dRa_tr, eta_law=:expT, deta_T=3.0, bc=:free), th_init)) -
                    obj_tr(forward_transient(Params(Ra=pr_tr.Ra - dRa_tr, eta_law=:expT, deta_T=3.0, bc=:free), th_init))) / (2 * dRa_tr)
        @test abs(g_Ra_tr - fd_Ra_tr) / max(abs(fd_Ra_tr), 1e-12) < 1e-7

        # Transient `:Twall_bot` gradient vs FD across all 5 variable-dt BDF2 steps (V3-BUG-032)
        obj_tr_int(tr) = 0.5 * dot(w_int .* tr[end].theta, M_st * (w_int .* tr[end].theta)) +
                         0.25 * (dot(tr[3].ux, M_st * tr[3].ux) + dot(tr[3].uz, M_st * tr[3].uz))
        dPhi_dth_int = [n == length(dts_tr) ? (w_int .* (M_st * (w_int .* traj0[end].theta))) : zeros(N_st)
                        for n in 1:length(dts_tr)]
        adj_tr_int = solve_semquad_adjoint_transient(
            ss_st, qt_ad, pr_tr, th_init, traj0, mk_tr,
            dPhi_du_l, dPhi_dp_l, dPhi_dth_int; tol=1e-12)
        @test adj_tr_int.max_rel < 1e-11
        g_Tb_tr = semquad_sensitivity_gradient(
            ss_st, qt_ad, pr_tr, traj0, adj_tr_int.adjoints, mk_tr, :Twall_bot;
            theta0=th_init)
        dTb_tr = 1e-5
        fd_Tb_tr = (obj_tr_int(forward_transient(Params(Ra=pr_tr.Ra, Twall_bot=1.0 + dTb_tr, eta_law=:expT, deta_T=3.0, bc=:free), th_init)) -
                    obj_tr_int(forward_transient(Params(Ra=pr_tr.Ra, Twall_bot=1.0 - dTb_tr, eta_law=:expT, deta_T=3.0, bc=:free), th_init))) / (2 * dTb_tr)
        @test abs(g_Tb_tr - fd_Tb_tr) / max(abs(fd_Tb_tr), 1e-12) < 1e-7
    end
end
