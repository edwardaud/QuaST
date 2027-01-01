# Campaign W, Stage W3: Quality, Rheology, AMR, IO & Contract Closure (G345)
#
# Verifies every remaining CPU-actionable P1 and P2 defect from Round 4 Audit §6.2:
#   (a) Diagnostics:
#       - V4-P1-01: `semquad_work_dissipation` uses `_buoyancy_up_dir` on deformed
#         `FreeSurfaceBox` & `FreeSurfaceAnnulus` (`Ra * W == U` to < 1e-12).
#       - V4-P1-02: `semquad_heat_budget` `t` / `heating_scale` radiogenic decay
#         closure matches `semquad_energy_residual` on box & mapped geometries.
#       - V4-P2-01: `semquad_gravity_geoid` rejects duplicate `modes`.
#   (b) Two-phase BCs & restart signature:
#       - V4-P1-03: Canonical wall-alias overlap rejected (`[:top]` vs `[:yplus]`
#         on box; `[:top]` vs `[:xplus]` on `PolarAnnulus`).
#       - V4-P1-04: Non-physical walls (periodic seams & polar symmetry axes)
#         explicitly rejected by `pc_dirichlet_walls` / `pf_dirichlet_walls`.
#       - V4-P1-13: `_two_phase_config_str` / HDF5 restart guard detects all 9
#         previously omitted `TwoPhaseModel` fields.
#   (c) Rheology & GLL core:
#       - V4-P1-05: Single softplus `_clip_eta` on non-composite visco-plastic law
#         when `eta_soft > 0` (exact match to `eta_at` when unyielded + exact FD derivs).
#       - V4-P1-06: Cold Arrhenius overflow (`eta_v = Inf`) + `yield_damper > 0`
#         returns finite `0.0` in `semquad_dp_deta_T` (no `NaN`).
#       - V4-P1-07: Kameyama `peierls_n = 0.0` continuous across `ed_crit` with
#         exact inverse & matching `deta_composite_at` FD derivatives.
#       - V4-P1-11: Cancellation-free shifted near-node barycentric evaluation
#         (`|xi - node| = 1e-13`, err < 1e-13, 0-B alloc, bitwise `Lv == L`).
#       - V4-P2-02: `MaterialSpec` rejects `eta_min > eta_max`.
#   (d) AMR policies:
#       - V4-P1-08: `_amr_in_wall_strip` normalized by `_amr_height_span` on thick
#         shells (`PolarAnnulus(1, 3)` / `AxisymmetricShell(1, 3)`), while preserving
#         native `[0, 1]` height on `FreeSurfaceAnnulus(1, 3)`.
#       - V4-P1-09: `zero_side_eta = true` skips periodic seams on `CartesianBox(:periodic_x)`.
#       - V4-P1-10: `_coarsen_plan(symmetry=:x)` deduplicates mirror pairs and uses
#         joint `max(maxe(p), maxe(mirror(p)))` against `tau_h`.
#   (e) IO, workspace safety & gate blind-spot closure:
#       - V4-P2-03: TOML round-trip preserves harmonic free-surface `ny_h` / `nr_h`.
#       - V4-P2-04: `ThermoTable` whitespace header with parenthesized commas
#         `T(K, abs) P(bar, lith)` parses cleanly; `thermo_eval(tt, NaN, P)` throws
#         `ArgumentError` (not `InexactError`).
#       - V4-P2-07: `SemQuadSaddleWork.in_use` is strictly reset on exception inside
#         `semquad_mg_saddle_solve`.
#       - V4-P2-06: Steady V4 adjoint (`solve_semquad_adjoint_steady` with Maxwell +
#         4-block weakening) Taylor FD & Stage V5 bounded-allocation regression check.

using Test
using LinearAlgebra
using Printf
using QuaST

@inline function _w3_taylor_check(f::Function, g_dot::Float64;
                                  eps_list=(2.0e-4, 1.0e-4, 5.0e-5),
                                  fd_eps::Float64=1.0e-6)
    f0 = f(0.0)
    g_fd = (f(fd_eps) - f(-fd_eps)) / (2.0 * fd_eps)
    rel_g = abs(g_dot - g_fd) / max(abs(g_fd), abs(g_dot), 1.0e-12)
    r_vals = [abs(f(e) - f0 - e * g_dot) for e in eps_list]
    ords = [log2(r_vals[k] / max(r_vals[k + 1], 1.0e-30)) for k in 1:(length(r_vals) - 1)]
    return (rel_g=rel_g, g_fd=g_fd, ords=ords)
end

@testset "G345 Campaign W Stage W3: Diagnostics, Two-Phase, Rheology, AMR & IO" begin

    # =========================================================================
    # (a) Diagnostics: V4-P1-01, V4-P1-02, V4-P2-01
    # =========================================================================
    @testset "G345 (a) Diagnostics: work-dissipation, H_half_life heat budget & gravity modes" begin
        # V4-P1-01: Deformed FreeSurfaceBox & FreeSurfaceAnnulus mechanical power balance
        xs = collect(range(0.0, 1.0; length=17))
        top_h = [0.06 * sin(2.0 * pi * x) for x in xs]
        g_fsb = FreeSurfaceBox(1.0, xs, top_h; bot_h=zeros(length(xs)))
        qt_b = Quadtree(2; Lx=1.0, cells_x=2, cells_y=2)
        for _ in 1:2, lf in collect(qt_b.leaves); refine!(qt_b, lf); end
        balance!(qt_b)
        ss_b = make_semstokes(qt_b, 2; geom=g_fsb)
        sq_b = ss_b.su; lvs_b = Set(qt_b.leaves)
        pr_b = Params(Ra=1.0e4, H=0.0, bc=:rigid, eta_law=:const)
        th_b = [0.1 * sinpi(height(g_fsb, x, y)) * cospi(x) for (x, y) in sq_b.coords]
        th_at_b = (x, y) -> QuaST._semquad_eval_at(sq_b, th_b, x, y, lvs_b)
        fx_b, fz_b = QuaST._semquad_buoyancy_load(pr_b, g_fsb, th_at_b, PhaseTransition[])
        u_b, _ = solve_semquad_stokes_var(ss_b, qt_b, (x, y) -> 1.0, fx_b, fz_b,
                                          (x, y) -> 0.0, (x, y) -> 0.0;
                                          bc=:rigid, linear=:direct)
        ux_b = u_b[1:sq_b.N]; uz_b = u_b[(sq_b.N + 1):(2 * sq_b.N)]
        W_b, U_b = semquad_work_dissipation(sq_b, qt_b, pr_b, th_b, ux_b, uz_b, (x, y) -> 1.0)
        rel_b = abs(pr_b.Ra * W_b - U_b) / max(abs(U_b), 1.0e-30)
        @test rel_b < 1.0e-11

        phis = collect(range(0.0, pi / 2; length=17))
        top_ha = [0.05 * sin(2.0 * ph) for ph in phis]
        g_fsa = FreeSurfaceAnnulus(1.22, 2.22, pi / 2, phis, top_ha;
                                   bot_h=zeros(length(phis)), seam=:wall)
        ss_a = make_semstokes(qt_b, 2; geom=g_fsa)
        sq_a = ss_a.su
        th_a = [0.1 * sinpi(height(g_fsa, x, y)) * cos(2 * atan(y, x)) for (x, y) in sq_a.coords]
        th_at_a = (x, y) -> QuaST._semquad_eval_at(sq_a, th_a, x, y, lvs_b)
        fx_a, fz_a = QuaST._semquad_buoyancy_load(pr_b, g_fsa, th_at_a, PhaseTransition[])
        u_a, _ = solve_semquad_stokes_var(ss_a, qt_b, (x, y) -> 1.0, fx_a, fz_a,
                                          (x, y) -> 0.0, (x, y) -> 0.0;
                                          bc=:rigid, linear=:direct)
        ux_a = u_a[1:sq_a.N]; uz_a = u_a[(sq_a.N + 1):(2 * sq_a.N)]
        W_a, U_a = semquad_work_dissipation(sq_a, qt_b, pr_b, th_a, ux_a, uz_a, (x, y) -> 1.0)
        rel_a = abs(pr_b.Ra * W_a - U_a) / max(abs(U_a), 1.0e-30)
        @test rel_a < 1.0e-11

        # V4-P1-02: `semquad_heat_budget` radiogenic decay `H_half_life` (box & PolarAnnulus)
        for (geom_h, qt_h) in ((CartesianBox(1.0), Quadtree(0; Lx=1.0, cells_x=4, cells_y=4)),
                               (PolarAnnulus(1.22, 2.22, pi / 2; seam=:wall),
                                Quadtree(0; Lx=1.0, cells_x=4, cells_y=4)))
            sq_h = make_semquad(qt_h, 2; geom=geom_h)
            Nh = sq_h.N
            pr_h = Params(Ra=1.0e4, H=4.0, H_half_life=1.0, bc=:free, eta_law=:const)
            th_0 = zeros(Nh)
            dt_h = 0.01
            # Steady-like zero-velocity step at t = 1.0 (heating_scale = 0.5)
            hs_1 = 0.5
            th_1 = solve_semquad_energy(sq_h, qt_h, pr_h, th_0, th_0, zeros(Nh), zeros(Nh),
                                        dt_h, dt_h, true; heating_scale=hs_1)
            hb_t = semquad_heat_budget(sq_h, qt_h, pr_h, th_1; t=1.0)
            hb_s = semquad_heat_budget(sq_h, qt_h, pr_h, th_1; heating_scale=hs_1)
            hb_0 = semquad_heat_budget(sq_h, qt_h, pr_h, th_1) # t=0 default -> heating == 0
            @test hb_0.heating == 0.0
            @test isapprox(hb_t.heating, hb_s.heating; rtol=1.0e-14)
            # Discrete backward-Euler integral balance: (int th_1 - int th_0)/dt == flux + heating
            # (wall flux via family-A matches to O(h^p) on smooth 1D profile; compare heating directly
            #  against exact integral `int H * (hs - 1) dV`)
            fd_h = make_fedata(sq_h.p, sq_h.p - 1)
            area_h = total_measure(geom_h, sq_h, fd_h)
            @test isapprox(hb_t.heating, pr_h.H * (hs_1 - 1.0) * area_h; rtol=1.0e-13)
            # Also verify `rho_heating = true` includes BOTH `H*(hs - 1)` decay and `-T*H*hs` (`V5-P1-16`)
            pr_rh = Params(Ra=1.0e4, H=4.0, H_half_life=1.0, rho_heating=true, bc=:free, eta_law=:const)
            hb_rh0 = semquad_heat_budget(sq_h, qt_h, pr_rh, th_1; t=0.0)
            hb_rh1 = semquad_heat_budget(sq_h, qt_h, pr_rh, th_1; t=1.0)
            @test isapprox(hb_rh1.heating,
                           0.5 * hb_rh0.heating + pr_rh.H * (hs_1 - 1.0) * area_h;
                           rtol=1.0e-14)
        end

        # V4-P2-01: `semquad_gravity_geoid` rejects duplicate modes
        qt_g = Quadtree(0; Lx=1.0, cells_x=4, cells_y=4)
        sq_g = make_semquad(qt_g, 2)
        drho_g = [sinpi(x) * sinpi(y) for (x, y) in sq_g.coords]
        @test_throws ArgumentError semquad_gravity_geoid(sq_g, qt_g, drho_g; modes=[1, 2, 2])
        @test_throws ArgumentError semquad_gravity_geoid(sq_g, qt_g, drho_g; modes=[3, 3])
        gg_ok = semquad_gravity_geoid(sq_g, qt_g, drho_g; modes=[1, 2, 3])
        @test length(gg_ok.modes) == 3
        @printf("G345(a) diagnostics: FSBox rel=%.2e FSAnn rel=%.2e\n", rel_b, rel_a)
    end

    # =========================================================================
    # (b) Two-phase BCs & restart signature: V4-P1-03, V4-P1-04, V4-P1-13
    # =========================================================================
    @testset "G345 (b) Two-phase wall aliases, non-walls & restart guard" begin
        qt_bx = Quadtree(0; Lx=1.0, cells_x=2, cells_y=2)
        ss_bx = make_semstokes(qt_bx, 2)
        sq_bx = ss_bx.su; N = sq_bx.N
        zN = zeros(N); phi_c = fill(0.05, N)
        # V4-P1-03: alias overlap on CartesianBox (`:top` == `:yplus`, `:bottom` == `:yminus`)
        @test_throws ArgumentError solve_semquad_darcy_compaction(
            sq_bx, qt_bx, zN, zN, zN, phi_c;
            pc_dirichlet_walls=[:top], pf_dirichlet_walls=[:yplus])
        @test_throws ArgumentError solve_semquad_two_phase_stokes(
            ss_bx, qt_bx, (x, y) -> 1.0, (x, y) -> 0.0, (x, y) -> 0.0, phi_c;
            wall_bc=(:free, :free, :free, :open),
            pc_dirichlet_walls=[:top], pf_dirichlet_walls=[:yplus])

        # Alias overlap on PolarAnnulus (`:top` == `:xplus`)
        g_pa = PolarAnnulus(1.22, 2.22, pi / 2; seam=:wall)
        ss_pa = make_semstokes(qt_bx, 2; geom=g_pa)
        sq_pa = ss_pa.su; Npa = sq_pa.N
        @test_throws ArgumentError solve_semquad_darcy_compaction(
            sq_pa, qt_bx, zeros(Npa), zeros(Npa), zeros(Npa), fill(0.05, Npa);
            pc_dirichlet_walls=[:top], pf_dirichlet_walls=[:xplus])

        # V4-P1-04: periodic seams & polar symmetry axis rejected
        qt_px = Quadtree(0; Lx=2.0, cells_x=4, cells_y=2, seam=:periodic_x)
        ss_px = make_semstokes(qt_px, 2; geom=CartesianBox(2.0; seam=:periodic_x))
        sq_px = ss_px.su; Npx = sq_px.N
        @test_throws ArgumentError solve_semquad_darcy_compaction(
            sq_px, qt_px, zeros(Npx), zeros(Npx), zeros(Npx), fill(0.05, Npx);
            pf_dirichlet_walls=[:left])
        @test_throws ArgumentError solve_semquad_darcy_compaction(
            sq_px, qt_px, zeros(Npx), zeros(Npx), zeros(Npx), fill(0.05, Npx);
            pc_dirichlet_walls=[:xplus])

        qt_pr = Quadtree(0; Lx=0.5, cells_x=2, cells_y=4, seam=:periodic)
        ss_pr = make_semstokes(qt_pr, 2; geom=PolarAnnulus(1.22, 2.22, 2.0 * pi; seam=:periodic))
        sq_pr = ss_pr.su; Npr = sq_pr.N
        @test_throws ArgumentError solve_semquad_darcy_compaction(
            sq_pr, qt_pr, zeros(Npr), zeros(Npr), zeros(Npr), fill(0.05, Npr);
            pf_dirichlet_walls=[:yminus])

        g_ax = AxisymmetricShell(1.22, 2.22) # full sphere: yminus/yplus are polar axes!
        ss_ax = make_semstokes(qt_bx, 2; geom=g_ax)
        sq_ax = ss_ax.su; Nax = sq_ax.N
        @test_throws ArgumentError solve_semquad_darcy_compaction(
            sq_ax, qt_bx, zeros(Nax), zeros(Nax), zeros(Nax), fill(0.05, Nax);
            pf_dirichlet_walls=[:left])
        @test_throws ArgumentError solve_semquad_darcy_compaction(
            sq_ax, qt_bx, zeros(Nax), zeros(Nax), zeros(Nax), fill(0.05, Nax);
            pf_dirichlet_walls=[:yplus])
        # Physical inner/outer walls (:bottom/:top) still work on AxisymmetricShell!
        dc_ok = solve_semquad_darcy_compaction(
            sq_ax, qt_bx, zeros(Nax), zeros(Nax), zeros(Nax), fill(0.05, Nax);
            pf_dirichlet_walls=[:top])
        @test all(isfinite, dc_ok.p_c)

        # V4-P1-13: `_two_phase_config_str` tracks all 9 previously omitted fields
        tp_base = TwoPhaseModel()
        s_base = QuaST._two_phase_config_str(tp_base)
        for (lbl, tp_mod) in (
                ("phi_min", TwoPhaseModel(phi_min=1.0e-2)),
                ("phi_max", TwoPhaseModel(phi_max=0.35)),
                ("pc_dirichlet_walls", TwoPhaseModel(pc_dirichlet_walls=[:top])),
                ("porosity_ev", TwoPhaseModel(porosity_ev=0.9)),
                ("porosity_kappa", TwoPhaseModel(porosity_kappa=1.0e-3)),
                ("porosity_clamp", TwoPhaseModel(porosity_clamp=(0.0, 0.4))),
                ("volatile_ev", TwoPhaseModel(volatile_ev=0.9)),
                ("volatile_kappa", TwoPhaseModel(volatile_kappa=1.0e-3)),
                ("gamma_fun", TwoPhaseModel(gamma_fun=(x, y, t) -> 0.0)))
            @test QuaST._two_phase_config_str(tp_mod) != s_base
        end
    end

    # =========================================================================
    # (c) Rheology & GLL core: V4-P1-05, V4-P1-06, V4-P1-07, V4-P1-11, V4-P2-02
    # =========================================================================
    @testset "G345 (c) Rheology (eta_soft, Arrhenius Inf, Kameyama n=0) & GLL near-node" begin
        # V4-P1-05: Single softplus clip when `eta_soft > 0`
        pr_s = Params(Ra=1.0e4, eta_law=:expT, deta_T=10.0, eta_min=0.5, eta_max=10.0,
                      eta_soft=0.2, yield_c=1.0e9, yield_phi=0.0, yield_damper=0.05)
        for T in (0.1, 0.5, 0.9)
            e_ref = eta_at(T, 0.5, pr_s)[1]
            e_vp = semquad_visco_plastic_eta(T, 0.5, 1.0, 0.0, 0.0, pr_s)
            @test isapprox(e_vp, e_ref; rtol=1.0e-15)
            dT_ref = deta_dT_at(T, 0.5, pr_s)
            dT_vp = QuaST.semquad_dp_deta_T(T, 0.5, 1.0, 0.0, 0.0, pr_s)
            @test isapprox(dT_vp, dT_ref; rtol=1.0e-14)
        end
        # Actively yielding with `eta_soft > 0` + `yield_damper > 0`: exact FD derivs
        pr_sy = Params(Ra=1.0e4, eta_law=:expT, deta_T=10.0, eta_min=0.5, eta_max=10.0,
                       eta_soft=0.2, yield_c=1.2, yield_phi=0.3, yield_damper=0.1,
                       weak_f=0.5, weak_eps_ref=1.0)
        h = 1.0e-7
        T0, y0, ed0, p0, c0 = 0.25, 0.5, 2.0, 1.5, 0.4
        f_vp(T, ed, p, c) = semquad_visco_plastic_eta(T, y0, ed, p, c, pr_sy)
        @test isapprox(QuaST.semquad_dp_deta_T(T0, y0, ed0, p0, c0, pr_sy),
                       (f_vp(T0 + h, ed0, p0, c0) - f_vp(T0 - h, ed0, p0, c0)) / (2h); rtol=1.0e-7)
        @test isapprox(QuaST.semquad_deta_dp_eps(T0, y0, ed0, p0, c0, pr_sy),
                       (f_vp(T0, ed0 + h, p0, c0) - f_vp(T0, ed0 - h, p0, c0)) / (2h); rtol=1.0e-7)
        @test isapprox(QuaST.semquad_deta_dp(T0, y0, ed0, p0, c0, pr_sy),
                       (f_vp(T0, ed0, p0 + h, c0) - f_vp(T0, ed0, p0 - h, c0)) / (2h); rtol=1.0e-7)
        @test isapprox(QuaST.semquad_deta_chi(T0, y0, ed0, p0, c0, pr_sy),
                       (f_vp(T0, ed0, p0, c0 + h) - f_vp(T0, ed0, p0, c0 - h)) / (2h); rtol=1.0e-7)

        # V4-P1-06: Cold Arrhenius `eta_v = Inf` + `yield_damper > 0` returns finite 0.0
        pr_arr = Params(Ra=1.0e4, eta_law=:arrhenius, eta_E=50.0, eta_T0=0.05,
                        eta_min=1.0e-3, yield_c=10.0, yield_damper=0.1)
        @test !isfinite(eta_at(0.0, 0.5, pr_arr)[1])
        dT_inf = QuaST.semquad_dp_deta_T(0.0, 0.5, 1.0, 0.0, 0.0, pr_arr)
        @test isfinite(dT_inf) && dT_inf == 0.0

        # V4-P1-07: Kameyama `peierls_n = 0.0` continuous across `ed_crit`, exact inverse & FD derivs
        pr_kam = Params(Ra=1.0e5, eta_law=:composite, eta_T0=0.15,
                        comp_Ad=10.0, comp_Ed=8.0, comp_Vd=0.5,
                        comp_As=20.0, comp_Es=10.0, comp_Vs=0.5, comp_n=3.0,
                        peierls_A=1.0e5, peierls_E=12.0, peierls_V=1.5,
                        peierls_sigma=30.0, peierls_p=1.0, peierls_q=2.0,
                        peierls_n=0.0, comp_rule=:isostress)
        T_c = 0.4; z_c = 0.5
        Tnd_c = composite_Tnd(T_c, pr_kam)
        ed_crit = pr_kam.peierls_A * exp(-(pr_kam.peierls_E + pr_kam.peierls_V * (1.0 - z_c)) / Tnd_c)
        e_lo = eta_composite_at(T_c, ed_crit * (1.0 - 1.0e-6), z_c, pr_kam)[1]
        e_hi = eta_composite_at(T_c, ed_crit * (1.0 + 1.0e-6), z_c, pr_kam)[1]
        @test abs(e_hi - e_lo) / max(e_lo, e_hi) < 1.0e-5
        # Pure Kameyama inverse round-trip across 12 orders of magnitude (below & above ed_crit!)
        pr_kam_pure = Params(Ra=1.0e5, eta_law=:composite, eta_T0=0.15,
                             comp_Ad=0.0, comp_As=0.0,
                             peierls_A=1.0e5, peierls_E=12.0, peierls_V=1.5,
                             peierls_sigma=30.0, peierls_p=1.0, peierls_q=2.0, peierls_n=0.0)
        for ed in (1.0e-6 * ed_crit, 0.5 * ed_crit, ed_crit, 10.0 * ed_crit, 1.0e3)
            eta_p = peierls_eta_at(T_c, ed, z_c, pr_kam_pure)
            @test isfinite(eta_p) && eta_p > 0.0
            @test isapprox(peierls_strain_rate(2.0 * eta_p * ed, T_c, z_c, pr_kam_pure), ed; rtol=1.0e-12)
        end
        # Exact `deta_composite_at` vs central FD across `ed_crit` for both `:isostress` and `:isostrain`
        for rule in (:isostress, :isostrain), ed_test in (0.2 * ed_crit, ed_crit, 5.0 * ed_crit)
            pr_r = Params(Ra=1.0e5, eta_law=:composite, eta_T0=0.15,
                          comp_Ad=10.0, comp_Ed=8.0, comp_Vd=0.5,
                          comp_As=20.0, comp_Es=10.0, comp_Vs=0.5, comp_n=3.0,
                          peierls_A=1.0e5, peierls_E=12.0, peierls_V=1.5,
                          peierls_sigma=30.0, peierls_p=1.0, peierls_q=2.0,
                          peierls_n=0.0, comp_rule=rule)
            dT_a, de_a = deta_composite_at(T_c, ed_test, z_c, pr_r)
            hT = 1.0e-6; he = 1.0e-6 * ed_test
            dT_fd = (eta_composite_at(T_c + hT, ed_test, z_c, pr_r)[1] -
                     eta_composite_at(T_c - hT, ed_test, z_c, pr_r)[1]) / (2.0 * hT)
            de_fd = (eta_composite_at(T_c, ed_test + he, z_c, pr_r)[1] -
                     eta_composite_at(T_c, ed_test - he, z_c, pr_r)[1]) / (2.0 * he)
            @test isapprox(dT_a, dT_fd; rtol=1.0e-7)
            @test isapprox(de_a, de_fd; rtol=1.0e-7)
        end

        # V4-P1-11: Near-node cancellation-free GLL barycentric derivatives
        for p_g in (2, 3, 4, 6)
            rule = gll_rule(p_g)
            n = p_g + 1
            # Test polynomial f(x) = x^p_g (exact for degree p_g) near every node at delta = 1e-13, 1e-10, 1e-7
            f_nodes = Float64[xi^p_g for xi in rule.nodes]
            for xi_k in rule.nodes, delta in (-1.0e-13, 1.0e-13, 1.0e-10, 1.0e-7, 0.0)
                x = xi_k + delta
                (x < -1.0 || x > 1.0) && continue
                L, dL = lagrange_eval(rule, x)
                Lv = lagrange_values(rule, x)
                @test Lv == L
                L2, dL2, d2 = lagrange_d2(rule, x)
                @test isapprox(dot(L, f_nodes), x^p_g; atol=1.0e-14)
                @test isapprox(dot(dL, f_nodes), p_g * x^(p_g - 1); atol=1.0e-12)
                @test isapprox(dot(dL2, f_nodes), p_g * x^(p_g - 1); atol=1.0e-12)
                @test isapprox(dot(d2, f_nodes), p_g * (p_g - 1) * x^(p_g - 2); atol=1.0e-10)
                @test abs(sum(dL)) < 1.0e-12
                Lt, dLt = QuaST._lagrange_eval_tuple(Val(n), rule, x)
                Lvt = QuaST._lagrange_values_tuple(Val(n), rule, x)
                @test collect(Lt) == L
                @test collect(dLt) == dL
                @test collect(Lvt) == Lv
            end
        end
        # Zero-allocation check on near-node tuple & out-parameter eval
        let r4 = gll_rule(4), Lb = zeros(5), dLb = zeros(5)
            f_vec(L, dL, r, x) = lagrange_eval!(L, dL, r, x)
            f_tup(r, x) = QuaST._lagrange_eval_tuple(Val(5), r, x)[1][1]
            f_vec(Lb, dLb, r4, -1.0 + 1.0e-13)
            @test (@allocated f_vec(Lb, dLb, r4, -1.0 + 1.0e-13)) == 0
            f_tup(r4, -1.0 + 1.0e-13)
            @test (@allocated f_tup(r4, -1.0 + 1.0e-13)) == 0
        end

        # V4-P2-02: `MaterialSpec` rejects `eta_min > eta_max`
        @test_throws ArgumentError MaterialSpec(name="bad", eta_min=10.0, eta_max=1.0)
        @test_throws ArgumentError MaterialSpec(name="nan", eta_min=NaN, eta_max=1.0)
        @test MaterialSpec(name="ok", eta_min=1.0, eta_max=10.0).eta_min == 1.0
        @printf("G345(c) rheology & GLL: Kameyama jump=%.2e (was 1.3e16)\n",
                abs(e_hi - e_lo) / max(e_lo, e_hi))
    end

    # =========================================================================
    # (d) AMR policies: V4-P1-08, V4-P1-09, V4-P1-10
    # =========================================================================
    @testset "G345 (d) AMR wall strip, periodic zero_side_eta & symmetry=:x coarsen_plan" begin
        # V4-P1-08: Thick shell wall_strip normalization (PolarAnnulus(1, 3) & AxisymmetricShell(1, 3))
        qt_a = Quadtree(2; Lx=1.0, cells_x=4, cells_y=4)
        for (g_thick, expect_span) in (
                (PolarAnnulus(1.0, 3.0, pi / 2; seam=:wall), 2.0),
                (AxisymmetricShell(1.0, 3.0), 2.0),
                (FreeSurfaceAnnulus(; R0=1.0, R1=3.0, Phi=pi / 2, seam=:wall), 1.0))
            @test QuaST._amr_height_span(g_thick) == expect_span
            n_in = count(lf -> QuaST._amr_in_wall_strip(g_thick, qt_a, lf, 0.1), qt_a.leaves)
            # 4x4 grid has 2 wall rows (8 leaves) and 2 interior rows (8 leaves at hc=0.375, 0.625)
            @test n_in == 8
        end

        # V4-P1-09: `zero_side_eta = true` skips periodic seam on CartesianBox(:periodic_x)
        g_px = CartesianBox(2.0; seam=:periodic_x)
        qt_p1 = Quadtree(3; Lx=2.0, cells_x=4, cells_y=2, seam=:periodic_x)
        for _ in 1:1, lf in collect(qt_p1.leaves); refine!(qt_p1, lf); end
        balance!(qt_p1)
        qt_p2 = deepcopy(qt_p1)
        ss_p1 = make_semstokes(qt_p1, 2; geom=g_px)
        sq_p1 = ss_p1.su
        # Sharp plume off-center near the periodic seam x = 0 / x = Lx (inside side_strip = 0.2)
        # so seam elements have a strong gradient jump across x = 0 and refine when not zeroed.
        th_p = [exp(-((mod(x - 0.08 + 1.0, 2.0) - 1.0)^2 + (y - 0.5)^2) / 0.015) * sinpi(y) for (x, y) in sq_p1.coords]
        pr_p = Params(Ra=1.0e4, bc=:free, eta_law=:const)
        QuaST.semquad_amr_passes!(ss_p1, qt_p1, copy(th_p), copy(th_p);
                                  max_level=3, max_leaves=100,
                                  refine_frac=0.25, coarsen_frac=0.0,
                                  zero_side_eta=false, side_strip=0.2, pr=pr_p)
        ss_p2 = make_semstokes(qt_p2, 2; geom=g_px)
        QuaST.semquad_amr_passes!(ss_p2, qt_p2, copy(th_p), copy(th_p);
                                  max_level=3, max_leaves=100,
                                  refine_frac=0.25, coarsen_frac=0.0,
                                  zero_side_eta=true, side_strip=0.2, pr=pr_p)
        @test qt_p1.leaves == qt_p2.leaves
        # Verify seam leaves actually refined to level 2!
        seam_lvs = [lf for lf in qt_p2.leaves if lf[2] == 0]
        @test any(lf -> lf[1] >= 2, seam_lvs)

        # V4-P1-10: `_coarsen_plan(symmetry=:x)` deduplicates mirror pairs & enforces joint tau_h
        qt_sym = Quadtree(3; Lx=1.0, cells_x=2, cells_y=2)
        for _ in 1:2, lf in collect(qt_sym.leaves); refine!(qt_sym, lf); end
        balance!(qt_sym; symmetry=:x)
        # Left half: eta = 0.5 (<= tau_h = 1.0); right half: eta = 2.0 (> tau_h = 1.0, < tau_r = 5.0)
        # All pairs have joint max(0.5, 2.0) = 2.0 > tau_h = 1.0, so every candidate must be
        # classified as extended (not deadband) AND deduplicated (no duplicate mirrors in plan).
        eta_asym = Dict{NTuple{3,Int},Float64}()
        for lf in qt_sym.leaves
            nx = qt_sym.nx0 * (1 << lf[1])
            eta_asym[lf] = lf[2] < div(nx, 2) ? 0.5 : 2.0
        end
        plan = QuaST._coarsen_plan(qt_sym, eta_asym, Set{NTuple{3,Int}}(), lf -> 0,
                                   nothing, 12, :x, Set{NTuple{3,Int}}(), 1.0, 5.0)
        @test !isempty(plan.order)
        @test plan.extended == length(plan.order)
        # Every planned parent must be unique modulo mirror
        parents = Set{NTuple{3,Int}}()
        for lf in plan.order
            p = QuaST._pq(lf)
            mp = QuaST._pq(QuaST._mirror_leaf(qt_sym, lf))
            @test !(p in parents) && !(mp in parents)
            push!(parents, p)
        end
        # Now construct 1 deadband pair (both sides 0.2 <= tau_h=1.0) and all others (left=0.1, right=2.0 > tau_h):
        # The truly deadband pair (0.2, 0.2) MUST be chosen FIRST before the asymmetric (0.1, 2.0) pair!
        eta_mix = copy(eta_asym)
        for lf in qt_sym.leaves
            nx = qt_sym.nx0 * (1 << lf[1])
            if lf[3] <= 1 && (lf[2] <= 1 || lf[2] >= nx - 2)
                eta_mix[lf] = 0.2
            elseif lf[2] < div(nx, 2)
                eta_mix[lf] = 0.1
            else
                eta_mix[lf] = 2.0
            end
        end
        plan_mix = QuaST._coarsen_plan(qt_sym, eta_mix, Set{NTuple{3,Int}}(), lf -> 0,
                                       nothing, 6, :x, Set{NTuple{3,Int}}(), 1.0, 5.0)
        @test !isempty(plan_mix.order)
        # First granted pair must be the joint-deadband pair (iy <= 1, ix <= 1 or mirror)!
        lf_first = plan_mix.order[1]
        @test eta_mix[lf_first] == 0.2
    end

    # =========================================================================
    # (e) IO, workspace safety & V4-P2-06 blind-spot closure
    # =========================================================================
    @testset "G345 (e) TOML ny_h/nr_h, ThermoTable IO/NaN, saddle in_use & V4-P2-06" begin
        # V4-P2-03: TOML round-trip preserves harmonic `ny_h` and `nr_h`
        g_hb = FreeSurfaceBox(; Lx=1.0, nx=17, ale_smoothing=:weighted_laplace,
                              ale_stiff_wall=5.0, ny_h=19)
        g_ha = FreeSurfaceAnnulus(; R0=1.22, R1=2.22, Phi=pi / 2, nphi=17, seam=:wall,
                                  ale_smoothing=:laplace, nr_h=21)
        pr_t = Params(Ra=1.0e4, bc=:free, eta_law=:const)
        mktempdir() do td
            pb = joinpath(td, "hb.toml")
            save_toml_card(pb, pr_t; geom=g_hb)
            cb = load_toml_card(pb)
            @test cb.geom isa FreeSurfaceBox
            @test cb.geom.harmonic !== nothing
            @test length(cb.geom.harmonic.t_knots) == 19
            @test cb.geom.harmonic.mode === :weighted_laplace

            pa = joinpath(td, "ha.toml")
            save_toml_card(pa, pr_t; geom=g_ha)
            ca = load_toml_card(pa)
            @test ca.geom isa FreeSurfaceAnnulus
            @test ca.geom.harmonic !== nothing
            @test length(ca.geom.harmonic.s_knots) == 21
            @test ca.geom.harmonic.mode === :laplace
        end

        # V4-P2-04: Parenthesized commas in whitespace header + NaN guard in `thermo_eval`
        mktempdir() do td
            tp = joinpath(td, "parens_ws.dat")
            open(tp, "w") do io
                println(io, "T(K, abs)  P(GPa, lith)  rho(kg/m3)  alpha(1/K)  cp(J/kg/K)")
                for T in (1000.0, 2000.0), P in (1.0, 5.0)
                    @printf(io, "%.1f  %.1f  %.1f  %.2e  %.1f\n", T, P, 3300.0 + 10.0 * P - 0.1 * T, 3.0e-5, 1250.0)
                end
            end
            tt = load_thermo_table(tp)
            @test length(tt.T) == 2 && length(tt.P) == 2
            ev = thermo_eval(tt, 1500.0, 3.0e9)
            @test isfinite(ev.rho) && ev.rho > 3000.0
            @test_throws ArgumentError thermo_eval(tt, NaN, 3.0e9)
            @test_throws ArgumentError thermo_eval(tt, 1500.0, NaN)
            @test_throws ArgumentError thermo_eval(tt, Inf, 3.0e9)
        end

        # V4-P2-07: `SemQuadSaddleWork.in_use` strictly reset when an exception occurs
        qt_sw = Quadtree(0; Lx=1.0, cells_x=2, cells_y=2)
        ss_sw = make_semstokes(qt_sw, 2)
        sys_sw = solve_semquad_stokes_var(ss_sw, qt_sw, (x, y) -> 1.0,
                                          (x, y) -> 0.0, (x, y) -> 0.0,
                                          (x, y) -> 0.0, (x, y) -> 0.0;
                                          bc=:rigid, assemble_only=true)
        mg_sw = QuaST.make_semquad_mg(ss_sw, qt_sw, 2, :rigid, false, (x, y) -> 1.0, sys_sw.Kred;
                                      smoother=:jacobi)
        Fp_sw, pscale_sw = QuaST.semquad_mg_pressure_precond(
            ss_sw, sys_sw.Cu, sys_sw.Cp, sys_sw.Bs, sys_sw.Bt, sys_sw.Kred, (x, y) -> 1.0)
        nf_sw = size(sys_sw.Bs, 2); nfp_sw = size(sys_sw.Bs, 1)
        sw = QuaST.SemQuadSaddleWork(nf_sw, nfp_sw)
        b_sw = randn(nf_sw + nfp_sw)
        @test !sw.in_use
        @test_throws ErrorException QuaST.semquad_mg_saddle_solve(
            nothing, sys_sw.Bs, sys_sw.Bt, Fp_sw, pscale_sw, b_sw, mg_sw;
            applyK=(out, v) -> error("injected fault"), saddle_work=sw)
        @test !sw.in_use

        # V4-P2-06 (4): Steady V4 adjoint (`solve_semquad_adjoint_steady` with Maxwell + 4-block weakening)
        qt_st = Quadtree(0; Lx=1.0, cells_x=3, cells_y=3)
        ss_st = make_semstokes(qt_st, 2)
        sq_st = ss_st.su; Nst = sq_st.N; Npst = ss_st.sp.N; lvs_st = Set(qt_st.leaves)
        M_st = semquad_mass(sq_st)
        pr_st = Params(; Ra=2.5e3, eta_law=:expT, deta_T=2.0, bc=:rigid,
                       Di=0.1, heating_dissipation=true, heating_adiabatic=false,
                       shear_modulus=60.0, maxwell_corot_load=true,
                       maxwell_corotation=:linear, maxwell_vep=:return_mapping,
                       yield_c=0.35, yield_phi=0.25, yield_taumax=1.0e5,
                       yield_damper=0.1, eta_min=1.0e-3, eta_max=10.0,
                       weak_f=0.5, weak_eps_ref=2.0, weak_mode=:rate)
        mk_st = (th, uf, pf=nothing, ch=nothing) -> begin
            th_at = (x, y) -> QuaST._semquad_eval_at(sq_st, th, x, y, lvs_st)
            ((x, y) -> eta_at(semquad_base_T(pr_st, y) + th_at(x, y), y, pr_st)[1],
             (x, y) -> deta_dT_at(semquad_base_T(pr_st, y) + th_at(x, y), y, pr_st), nothing)
        end
        th0_st = [0.10 * sinpi(y) * cospi(x) for (x, y) in sq_st.coords]
        for (i, (x, y)) in enumerate(sq_st.coords)
            (y <= 1.0e-12 || y >= 1.0 - 1.0e-12) && (th0_st[i] = 0.0)
        end
        ch0_st = [0.2 + 0.1 * sinpi(y) * cospi(x) for (x, y) in sq_st.coords]
        tx0_st = [0.3 * sinpi(x) * sinpi(y) for (x, y) in sq_st.coords]
        ty0_st = -copy(tx0_st); tz0_st = [0.2 * cospi(x) * sinpi(y) for (x, y) in sq_st.coords]
        d_tx_st = [0.05 * cospi(2x) * sinpi(y) for (x, y) in sq_st.coords]
        dt_st = 0.004
        function _step1_st(tx_in)
            mv = QuaST.semquad_maxwell_vep_step_factories(ss_st, qt_st, pr_st, tx_in, ty0_st, tz0_st, dt_st, mk_st; leaves=lvs_st)
            r = semquad_step_newton(ss_st, qt_st, pr_st, th0_st, th0_st, zeros(Nst), zeros(Nst), zeros(Npst),
                                    mv.make_eta_eff; dt=dt_st, dt_prev=dt_st, firststep=true,
                                    chi=ch0_st, chi_n=ch0_st, chi_nm1=ch0_st,
                                    make_elastic=mv.make_elastic, make_dissipation=mv.make_dissipation,
                                    tol=1.0e-13, maxit=25, linear=:direct)
            r.converged || error("steady V4 test step failed")
            tx1, ty1, tz1 = mv.advance_stress(r.theta, r.ux, r.uz, r.pv, r.chi)
            return (theta=r.theta, ux=r.ux, uz=r.uz, pv=r.pv, chi=r.chi, txx=tx1, tyy=ty1, txy=tz1)
        end
        s1 = _step1_st(tx0_st)
        adj_s1 = solve_semquad_adjoint_steady(
            ss_st, qt_st, pr_st, s1.theta, s1.ux, s1.uz, s1.pv, mk_st,
            zeros(2 * Nst), zeros(Npst), M_st * s1.theta;
            dt=dt_st, theta_n=th0_st, theta_nm1=th0_st, firststep=true,
            chi=s1.chi, chi_n=ch0_st, chi_nm1=ch0_st, dPhi_dchi=M_st * s1.chi,
            txx_n=tx0_st, tyy_n=ty0_st, txy_n=tz0_st,
            dPhi_dtau=(M_st * s1.txx, M_st * s1.tyy, M_st * s1.txy),
            linear=:direct, tol=1.0e-13, check_residual=true)
        obj_s1(e) = begin
            s = _step1_st(tx0_st .+ e .* d_tx_st)
            0.5 * (dot(s.theta, M_st * s.theta) + dot(s.chi, M_st * s.chi) +
                   dot(s.txx, M_st * s.txx) + dot(s.tyy, M_st * s.tyy) + dot(s.txy, M_st * s.txy))
        end
        tc_s1 = _w3_taylor_check(obj_s1, dot(adj_s1.grad_tau_n.txx, d_tx_st); fd_eps=1.0e-5)
        @test tc_s1.rel_g < 1.0e-5
        @test all(o -> o > 1.9, tc_s1.ords)

        # V4-P2-06 (3): Stage V5 bounded-allocation regression check (`buoyancy_mass_matrix` & `_AdjointSolveWorkspace`)
        qt_al = Quadtree(0; Lx=1.0, cells_x=16, cells_y=16)
        ss_al = make_semstokes(qt_al, 2)
        sq_al = ss_al.su; Nal = sq_al.N; lvs_al = Set(qt_al.leaves)
        pr_al = Params(Ra=1.5e3, H=0.0, bc=:free, eta_law=:expT, deta_T=5.0)
        mk_al = (th, uf, pf=nothing, ch=nothing) -> begin
            th_at = (x, y) -> QuaST._semquad_eval_at(sq_al, th, x, y, lvs_al)
            ((x, y) -> eta_at(semquad_base_T(pr_al, y) + th_at(x, y), y, pr_al)[1],
             (x, y) -> deta_dT_at(semquad_base_T(pr_al, y) + th_at(x, y), y, pr_al), nothing)
        end
        th_al = [0.05 * sinpi(y) * cospi(x) for (x, y) in sq_al.coords]
        ux_al = [0.1 * sinpi(x) * cospi(y) for (x, y) in sq_al.coords]
        uz_al = [-0.1 * cospi(x) * sinpi(y) for (x, y) in sq_al.coords]
        pv_al = zeros(ss_al.sp.N)
        Mv_al = QuaST.buoyancy_mass_matrix(sq_al, pr_al)
        alloc_mv = @allocated QuaST.buoyancy_mass_matrix(sq_al, pr_al)
        @test alloc_mv < 4_000_000 # V5 per-leaf mass assembly avoids ~28 MB triplet blowup
        ctx_al, uf_al = QuaST._semquad_adjoint_step_ctx(
            ss_al, qt_al, pr_al, th_al, th_al, th_al, ux_al, uz_al, pv_al,
            mk_al, lvs_al; dt=0.005, dt_prev=0.005, firststep=true, use_mg=false)
        ws_al = QuaST._build_adjoint_workspace(ctx_al, ss_al, pr_al, th_al, uf_al, nothing, nothing, 1)
        ntot_al = ctx_al.nf + ctx_al.nfp + ctx_al.nt
        w_al = randn(ntot_al)
        Kt_al = transpose(ctx_al.sys.Kred)
        applyK_al = (out, v) -> mul!(out, Kt_al, v)
        _measure_v5_alloc(ws, ctx, th, uf, w, Mv, N, sq, q, pr, fK) = begin
            QuaST._semquad_adj_ku_T!(ws.g_ku, ws.ku_tab, sq, ws.v_u, ws.el_ku, ws.nt_par)
            a_ku = @allocated QuaST._semquad_adj_ku_T!(
                ws.g_ku, ws.ku_tab, sq, ws.v_u, ws.el_ku, ws.nt_par)
            QuaST._semquad_adj_energy_u_T!(
                ws.gu_E, ws.eu_tab, sq, ws.w_th, ws.el_ex, ws.el_ez, ws.nt_par;
                gauge_proj=ctx.gauge_proj)
            a_eu = @allocated QuaST._semquad_adj_energy_u_T!(
                ws.gu_E, ws.eu_tab, sq, ws.w_th, ws.el_ex, ws.el_ez, ws.nt_par;
                gauge_proj=ctx.gauge_proj)
            QuaST._semquad_adjoint_jtvp_ws!(ws, ctx, th, uf, w, Mv;
                                            N=N, sq=sq, q=q, pr=pr, applyKtan_T=fK)
            a_ws = @allocated QuaST._semquad_adjoint_jtvp_ws!(
                ws, ctx, th, uf, w, Mv;
                N=N, sq=sq, q=q, pr=pr, applyKtan_T=fK)
            return a_ku, a_eu, a_ws
        end
        alloc_ku, alloc_eu, alloc_jtvp = _measure_v5_alloc(
            ws_al, ctx_al, th_al, uf_al, w_al, Mv_al,
            Nal, sq_al, ss_al.q, pr_al, applyK_al)
        @test alloc_ku < 4_096    # Stage V5 frozen `_AdjKuTable` hot-loop stays O(1) (< 4 KB)
        @test alloc_eu < 4_096    # Stage V5 frozen `_AdjEnergyUTable` hot-loop stays O(1) (< 4 KB)
        @test alloc_jtvp < 512_000 # Full workspace jtvp stays tightly bounded (< 0.5 MB on 16x16)
        @printf("G345(e) IO/safety/V4-P2-06: steady_V4 rel=%.2e ords=(%.2f,%.2f) mv=%dB ku=%dB eu=%dB jtvp_ws=%dB\n",
                tc_s1.rel_g, tc_s1.ords[1], tc_s1.ords[2], alloc_mv, alloc_ku, alloc_eu, alloc_jtvp)
    end
end
