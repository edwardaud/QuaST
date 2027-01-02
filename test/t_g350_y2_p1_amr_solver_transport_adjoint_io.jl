# Campaign Y, Stage Y2: All 21 Round-6 P1 Fixes — AMR Wall-Strip & Cap Protection,
# Transfer Stamp & Nodal Conformity, Axisymmetric Indicator Scaling, Periodic
# Newton Gauge Sync, Thick-Shell Anelastic drho, Dual-Open Periodic FSSA,
# TwoPhase Auto Fallback & nf==0, Axisymmetric Tracer Clamping & Fallback Weight
# Conservation, Entrainment Diagnostics, ThermoTable Multi-Word & degC Headers,
# Anisotropic Box EV + Adjoint Parity, DG-ALE Eulerian Density Folding, Volatile
# ALE BDF2 Effective Velocity, Wolfe Zoom / L-BFGS / Parameter Inversion,
# Weakening Adjoint eta_soft, Exact Residual / Heat Budget 4-Way Closure,
# TOML Strict Types / Round-Trip / Table Scales, and Checkpoint Tracer Relocation (G350)

using Test
using LinearAlgebra
using SparseArrays
using QuaST

@testset "G350 Campaign Y Stage Y2: All 21 Round-6 P1 Fixes" begin

    # =========================================================================
    # (a) V6-P1-01 & V6-P1-02: AMR wall_min_level budget protection & qt.maxlevel cap
    # =========================================================================
    @testset "G350 (a) V6-P1-01 & V6-P1-02 AMR wall_min_level & qt.maxlevel" begin
        # V6-P1-01: wall_min_level=4 with tight max_leaves=80 never coarsens wall strip < 4
        qt = Quadtree(4; Lx=1.0, cells_x=1, cells_y=1)
        for _ in 1:3
            for lf in collect(qt.leaves)
                refine!(qt, lf)
            end
        end
        balance!(qt)
        ss = make_semstokes(qt, 2)
        N = ss.su.N
        th = [sinpi(2.0 * x) * sinpi(3.0 * y) for (x, y) in ss.su.coords]
        semquad_amr_passes!(ss, qt, th, th;
                            refine_frac=0.3, coarsen_frac=0.1,
                            max_level=4, max_leaves=100,
                            wall_min_level=4, wall_strip=0.06,
                            passes=1)
        g_box = CartesianBox(qt)
        @test length(qt.leaves) <= 100
        wall_strip_lvs = [lf[1] for lf in qt.leaves if QuaST._amr_in_wall_strip(g_box, qt, lf, 0.06)]
        @test !isempty(wall_strip_lvs)
        @test minimum(wall_strip_lvs) >= 4

        # V6-P1-02: max_level=typemax(Int) on qt.maxlevel=2 does zero phantom coarsening
        qt2 = Quadtree(2; Lx=1.0, cells_x=1, cells_y=1)
        for _ in 1:2, lf in collect(qt2.leaves)
            refine!(qt2, lf)
        end
        balance!(qt2)
        old_leaves = copy(qt2.leaves)
        eta2 = Dict(lf => (lf == first(qt2.leaves) ? 100.0 : 1.0) for lf in qt2.leaves)
        nr, nc, nex = amr_cycle_balanced!(qt2, eta2;
                                          refine_frac=0.2, coarsen_frac=0.2,
                                          max_level=typemax(Int), max_leaves=16,
                                          coarsen_gate=true, geom=CartesianBox(qt2))
        @test nr == 0 && nc == 0 && nex == 0
        @test qt2.leaves == old_leaves
    end

    # =========================================================================
    # (b) V6-P1-03, V6-P1-04, V6-P1-05: transfer_semquad & axisymmetric indicator
    # =========================================================================
    @testset "G350 (b) V6-P1-03..05 transfer stamps, nodal conformity & axisym indicator" begin
        qt = Quadtree(2; Lx=1.0, cells_x=2, cells_y=2)
        g0 = FreeSurfaceBox(; Lx=1.0, nx=9, top_fun = x -> 0.0)
        g1 = FreeSurfaceBox(; Lx=1.0, nx=9, top_fun = x -> 0.08 * cospi(x))
        sq0 = make_semquad(qt, 2; geom=g0)
        sq1 = make_semquad(qt, 2; geom=g1)
        @test_throws ArgumentError transfer_semquad(sq0, ones(sq0.N), sq1; mode=:nodal)
        @test_throws ArgumentError transfer_semquad(sq0, ones(sq0.N), sq1; mode=:l2)
        ss0 = make_semstokes(qt, 2; geom=g0, pressure=:discontinuous)
        ss1 = make_semstokes(qt, 2; geom=g1, pressure=:discontinuous)
        @test_throws ArgumentError transfer_semquad(ss0.sp, ones(ss0.sp.N), ss1.sp; mode=:l2)
        # Same geometry stamp succeeds cleanly
        qt_r = deepcopy(qt); refine!(qt_r, (0, 0, 0)); balance!(qt_r)
        sq0_r = make_semquad(qt_r, 2; geom=g0)
        u_same = transfer_semquad(sq0, ones(sq0.N), sq0_r; mode=:nodal, qt_new=qt_r)
        @test maximum(abs, u_same .- 1.0) < 1.0e-14

        # V6-P1-04: AxisymmetricShell field & DG indicators scale as R, not R^2
        g_ax = AxisymmetricShell(1.22, 2.22; phi_min=-0.45 * pi, phi_max=0.45 * pi)
        qt_ax = Quadtree(0; Lx=0.5, cells_x=2, cells_y=4)
        sq_ax = make_semquad(qt_ax, 2; geom=g_ax)
        # Linear radial field u = r - R0 has |grad u| == 1 everywhere, zero face jumps
        u_rad = [hypot(x, y) - g_ax.R0 for (x, y) in sq_ax.coords]
        eta_c = semquad_composition_indicator(sq_ax, qt_ax, u_rad)
        dg_rad = init_dg_field(sq_ax, (x, y) -> hypot(x, y) - g_ax.R0; bounds=(0.0, 1.0))
        eta_d = semquad_composition_indicator(sq_ax, qt_ax; dg_fields=[dg_rad])
        # Compare equatorial leaf (iy=1) vs polar leaf (iy=0) at same radius (ix=0)
        lf_eq = (0, 0, 1); lf_po = (0, 0, 0)
        req_c = element_map(g_ax, sq_ax, lf_eq, 0.0, 0.0)[1]
        rpo_c = element_map(g_ax, sq_ax, lf_po, 0.0, 0.0)[1]
        ratio_R = req_c / rpo_c
        @test abs((eta_c[lf_eq] / eta_c[lf_po]) - ratio_R) / ratio_R < 0.08
        @test abs((eta_d[lf_eq] / eta_d[lf_po]) - ratio_R) / ratio_R < 0.08

        # V6-P1-05: transfer_semquad(:nodal) obeys qt_new hanging constraints & zero_walls
        qt_f = Quadtree(2; Lx=1.0, cells_x=2, cells_y=2)
        refine!(qt_f, (0, 0, 0)); refine!(qt_f, (0, 1, 0)); balance!(qt_f)
        qt_h = Quadtree(2; Lx=1.0, cells_x=2, cells_y=2)
        refine!(qt_h, (0, 0, 0)); balance!(qt_h)
        sq_f = make_semquad(qt_f, 2)
        sq_h = make_semquad(qt_h, 2)
        u_nonpoly = [cospi(3.0 * x) + 0.5 * cospi(2.0 * y) for (x, y) in sq_f.coords]
        un = transfer_semquad(sq_f, u_nonpoly, sq_h; mode=:nodal, zero_walls=true, qt_new=qt_h)
        cons_h = semquad_constraints(sq_h, qt_h)
        @test !isempty(cons_h)
        hang_err = maximum(abs(un[c] - sum(ws[k] * un[ms[k]] for k in eachindex(ms)))
                           for (c, (ms, ws)) in cons_h)
        @test hang_err < 1.0e-14
        wall_max = maximum(abs(un[i]) for i in 1:sq_h.N
                           if sq_h.coords[i][2] <= 1.0e-14 || sq_h.coords[i][2] >= 1.0 - 1.0e-14)
        @test wall_max == 0.0
        # Mapped PolarAnnulus nodal zero_walls & hanging conformity
        g_pa = PolarAnnulus(1.22, 2.22, 0.5 * pi; seam=:wall)
        sq_fm = make_semquad(qt_f, 2; geom=g_pa)
        sq_hm = make_semquad(qt_h, 2; geom=g_pa)
        u_m = [cos(3.0 * x) + sin(2.0 * y) for (x, y) in sq_fm.coords]
        un_m = transfer_semquad(sq_fm, u_m, sq_hm; mode=:nodal, zero_walls=true, qt_new=qt_h)
        cons_hm = semquad_constraints(sq_hm, qt_h)
        @test maximum(abs(un_m[c] - sum(ws[k] * un_m[ms[k]] for k in eachindex(ms)))
                      for (c, (ms, ws)) in cons_hm) < 1.0e-14
        wall_m = maximum(abs(un_m[i]) for i in 1:sq_hm.N
                         if !(1.0e-12 < height(g_pa, sq_hm.coords[i][1], sq_hm.coords[i][2]) < 1.0 - 1.0e-12))
        @test wall_m == 0.0
    end

    # =========================================================================
    # (c) V6-P1-06..10: Periodic Newton gauge, thick-shell drho, dual-open FSSA, two-phase
    # =========================================================================
    @testset "G350 (c) V6-P1-06..10 Newton gauge, thick drho, dual-open FSSA, two-phase" begin
        z2 = (x, y) -> 0.0
        # V6-P1-06: periodic_x step_newton unprojects nonzero translation gauge before ctx
        g_px = CartesianBox(2.0; seam=:periodic_x)
        qt_px = Quadtree(0; Lx=2.0, cells_x=4, cells_y=2, seam=:periodic_x)
        ss_px = make_semstokes(qt_px, 2; geom=g_px)
        pr_px = Params(Ra=1.0e3, H=0.0, bc=:free, eta_law=:const)
        Npx = ss_px.su.N
        # Exact steady state (theta == 0, u == 0, p == 0) shifted by pure translation gauge ux += 10
        nw = semquad_step_newton(ss_px, qt_px, pr_px, zeros(Npx), zeros(Npx),
                                 fill(10.0, Npx), zeros(Npx), zeros(ss_px.sp.N),
                                 (th, u, p) -> ((x, y) -> 1.0, nothing, nothing);
                                 dt=0.01, dt_prev=0.01, firststep=true,
                                 linear=:direct, maxit=5, tol=1.0e-10)
        @test nw.converged && nw.iters == 0 && nw.res < 1.0e-10
        # Also test non-zero exact Stokes solution with shifted ux (converges at iter 0!)
        th0_px = [0.1 * cospi(x) * sinpi(y) for (x, y) in ss_px.su.coords]
        nw_ref = semquad_step_newton(ss_px, qt_px, pr_px, th0_px, th0_px,
                                     zeros(Npx), zeros(Npx), zeros(ss_px.sp.N),
                                     (th, u, p) -> ((x, y) -> 1.0, nothing, nothing);
                                     dt=0.01, dt_prev=0.01, firststep=true,
                                     linear=:direct, maxit=5, tol=1.0e-11)
        @test nw_ref.converged
        # Compare iter-0 residual with unshifted vs gauge-shifted ux (ux += 10)
        nw_u0 = semquad_step_newton(ss_px, qt_px, pr_px, th0_px, th0_px,
                                    nw_ref.ux, nw_ref.uz, nw_ref.pv,
                                    (th, u, p) -> ((x, y) -> 1.0, nothing, nothing);
                                    dt=0.01, dt_prev=0.01, firststep=true,
                                    linear=:direct, maxit=5, tol=1.0e-11)
        nw_u10 = semquad_step_newton(ss_px, qt_px, pr_px, th0_px, th0_px,
                                     nw_ref.ux .+ 10.0, nw_ref.uz, nw_ref.pv,
                                     (th, u, p) -> ((x, y) -> 1.0, nothing, nothing);
                                     dt=0.01, dt_prev=0.01, firststep=true,
                                     linear=:direct, maxit=5, tol=1.0e-11)
        @test nw_u10.converged && abs(nw_u10.history[1] - nw_u0.history[1]) < 1.0e-12

        # V6-P1-07: thick shell (R1 - R0 = 2.0) anelastic drho has no 1.0 clamp error
        g_thk = PolarAnnulus(1.0, 3.0, 0.5 * pi; seam=:wall)
        qt_thk = Quadtree(0; Lx=1.0, cells_x=2, cells_y=2)
        ss_thk = make_semstokes(qt_thk, 2; geom=g_thk)
        rho_f = h -> exp(0.4 * (2.0 - h))
        drho_ex = h -> -0.4 * exp(0.4 * (2.0 - h))
        asm_fd = solve_semquad_stokes_var(ss_thk, qt_thk, (x, y) -> 1.0, z2, z2, z2, z2;
                                          bc=:free, mass_rho=rho_f, mass_form=:anelastic,
                                          assemble_only=true)
        asm_ex = solve_semquad_stokes_var(ss_thk, qt_thk, (x, y) -> 1.0, z2, z2, z2, z2;
                                          bc=:free, mass_rho=rho_f, mass_drho=drho_ex,
                                          mass_form=:anelastic, assemble_only=true)
        @test norm(asm_fd.Bc - asm_ex.Bc, Inf) / norm(asm_ex.Bc, Inf) < 1.0e-9
        # Also verify operator_B with rho_mult + no drho_fun on thick shell
        B_fd = semquad_stokes_B(ss_thk, qt_thk; rho_fun=rho_f, rho_mult=(x, y) -> 1.0 + 0.1 * x)
        B_ex = semquad_stokes_B(ss_thk, qt_thk; rho_fun=rho_f, drho_fun=drho_ex,
                                rho_mult=(x, y) -> 1.0 + 0.1 * x)
        @test norm(B_fd - B_ex, Inf) / norm(B_ex, Inf) < 1.0e-9

        # V6-P1-08: dual-open periodic_x CartesianBox + FSSA works on direct AND MG
        g_po = CartesianBox(2.0; seam=:periodic_x)
        qt_po = Quadtree(1; Lx=2.0, cells_x=4, cells_y=2, seam=:periodic_x)
        refine!(qt_po, (0, 0, 0)); balance!(qt_po)
        ss_po = make_semstokes(qt_po, 2; geom=g_po)
        # Assemble positive FSSA stabilization matrix (e_y' K_extra e_y > 0)
        Npo = ss_po.su.N
        K_fssa_box = spdiagm(0 => vcat(zeros(Npo), fill(50.0, Npo)))
        wbc_do = (:free, :free, :open, :open)
        fy_po = (x, y) -> cospi(x) * sinpi(y)
        ud_po, pd_v, _, _ = solve_semquad_stokes_var(
            ss_po, qt_po, (x, y) -> 1.0, z2, fy_po, z2, z2;
            wall_bc=wbc_do, K_extra=K_fssa_box, allow_all_open=true, linear=:direct)
        um_po, pm_v, _, _ = solve_semquad_stokes_var(
            ss_po, qt_po, (x, y) -> 1.0, z2, fy_po, z2, z2;
            wall_bc=wbc_do, K_extra=K_fssa_box, allow_all_open=true,
            linear=:mg, mg_operator=:sparse, mg_tol=1.0e-10)
        @test maximum(abs, um_po .- ud_po) < 1.0e-8
        # Dual-open periodic_x WITHOUT FSSA must still be rejected
        @test_throws ArgumentError solve_semquad_stokes_var(
            ss_po, qt_po, (x, y) -> 1.0, z2, fy_po, z2, z2;
            wall_bc=wbc_do, allow_all_open=true, linear=:direct)

        # V6-P1-09: two-phase linear=:auto resolving to :mg rethrows ArgumentError (never falls back)
        qt_tp = Quadtree(4)
        for _ in 1:4
            for lf in collect(qt_tp.leaves)
                refine!(qt_tp, lf)
            end
        end # 256 leaves -> 2467 saddle dofs >= 2000 -> auto selects :mg
        ss_tp = make_semstokes(qt_tp, 2)
        ctx_tp = SolverContext()
        with_solver_context(ctx_tp) do
            @test_throws ArgumentError solve_semquad_two_phase_stokes(
                ss_tp, qt_tp, (x, y) -> 1.0, z2, (x, y) -> sinpi(x) * sinpi(y),
                (x, y) -> 0.1;
                linear=:auto, mg_smoother=:totally_bogus, mg_tol=-5.0)
            @test ctx_tp.last_auto_choice[].choice === :mg
            @test ctx_tp.last_auto_fallback[].count == 0
        end

        # V6-P1-10: solve_semquad_darcy_compaction with nf == 0 returns copy(u0) (p_c == p_s)
        qt_1 = Quadtree(0; Lx=1.0, cells_x=1, cells_y=1)
        sq_1 = QuaST._make_semquad_space(qt_1, 1) # 4 corner nodes, all on top/bottom walls -> nf == 0
        p_s_1 = fill(5.0, sq_1.N)
        dc = solve_semquad_darcy_compaction(
            sq_1, qt_1, zeros(sq_1.N), zeros(sq_1.N), p_s_1, (x, y) -> 0.1;
            pf_dirichlet_walls=[:top, :bottom])
        @test maximum(abs, dc.p_c .- 5.0) < 1.0e-14
        @test maximum(abs, dc.p_f) < 1.0e-14
    end

    # =========================================================================
    # (d) V6-P1-11..15: Tracers, entrainment, ThermoTable, EV, DG-ALE
    # =========================================================================
    @testset "G350 (d) V6-P1-11..15 tracers, entrainment, ThermoTable, EV & DG-ALE" begin
        # V6-P1-11a: AxisymmetricShell polar axis clamp (x >= 0)
        g_ax = AxisymmetricShell(1.22, 2.22; phi_min=-0.5 * pi, phi_max=0.5 * pi)
        qt_ax = Quadtree(0; Lx=1.0, cells_x=2, cells_y=2)
        sq_ax = make_semquad(qt_ax, 2; geom=g_ax)
        xc, yc = QuaST._wrap_clamp_particle(g_ax, sq_ax, -0.5, 1.5)
        @test xc >= 0.0 && g_ax.R0 - 1.0e-12 <= hypot(xc, yc) <= g_ax.R1 + 1.0e-12

        # V6-P1-11b: control_tracer_population! with fallback_fields conserves sum(w)
        qt_t = Quadtree(0; Lx=1.0, cells_x=2, cells_y=2)
        sq_t = make_semquad(qt_t, 2)
        sw = init_tracers(sq_t, (x, y) -> x; per_leaf=4, seed=42)
        # Delete all particles in one leaf to trigger empty-leaf fallback_fields refill
        l_empty = first(qt_t.leaves)
        keep_idx = findall(lf -> lf != l_empty, sw.leaf)
        sw_sub = TracerSwarm(sw.x[keep_idx], sw.y[keep_idx], sw.C[:, keep_idx],
                             sw.leaf[keep_idx], sw.names, nothing, nothing, nothing, nothing,
                             sw.w[keep_idx])
        w_before = sum(sw_sub.w)
        fb = [x for (x, y) in sq_t.coords]
        control_tracer_population!(sw_sub, sq_t; min_per_leaf=2, max_per_leaf=8,
                                   fallback_fields=[fb], seed=7)
        @test abs(sum(sw_sub.w) - w_before) / w_before < 1.0e-14
        @test all(w -> w > 0.0, sw_sub.w)

        # V6-P1-12a: FreeSurfaceAnnulus thick-shell entrainment
        g_fsa = FreeSurfaceAnnulus(; R0=1.0, R1=3.0, Phi=0.5 * pi, nphi=17, seam=:wall)
        qt_fsa = Quadtree(0; Lx=2.5, cells_x=5, cells_y=2)
        sq_fsa = make_semquad(qt_fsa, 2; geom=g_fsa)
        ent_fsa = semquad_entrainment(sq_fsa, qt_fsa, ones(sq_fsa.N);
                                      y_above=0.2, layer_height=0.2)
        ent_exact = (3.0^2 - 1.4^2) / (1.4^2 - 1.0^2) # 7.04 / 0.96 = 7.333333...
        @test abs(ent_fsa - ent_exact) / ent_exact < 1.0e-12

        # V6-P1-12b: dg_entrainment on conforming CartesianBox interface (y_above=0.2, ny0=5)
        qt_dg5 = Quadtree(0; Lx=1.0, cells_x=5, cells_y=5)
        for p_dg in (1, 2, 3)
            sq_dg5 = p_dg == 1 ? QuaST._make_semquad_space(qt_dg5, 1) : make_semquad(qt_dg5, p_dg)
            dg_one = init_dg_field(sq_dg5, (x, y) -> 1.0)
            @test abs(dg_entrainment(dg_one, sq_dg5; y_above=0.2) - 0.8) < 1.0e-14
        end

        # V6-P1-13: ThermoTable multi-word whitespace header, % comments, comma-units, Unicode °C
        mktempdir() do td
            # Multi-word header + % comments + Unicode °C
            p1 = joinpath(td, "multiword.txt")
            write(p1, """
            % BurnMan / MATLAB export
            T(°C)  P(GPa)  density (kg/m3)  thermal expansivity (1/K)  heat capacity (J/kg/K)
            % data rows
            1000.0  0.0   3300.0  3.0e-5  1200.0
            1000.0  10.0  3400.0  2.8e-5  1220.0
            2000.0  0.0   3200.0  3.2e-5  1250.0
            2000.0  10.0  3310.0  2.9e-5  1260.0
            """)
            t1 = load_thermo_table(p1)
            @test isapprox(t1.T[1], 1273.15; atol=1.0e-12)
            @test isapprox(t1.P[2], 1.0e10; rtol=1.0e-12)
            @test isapprox(t1.rho[1, 1], 3300.0; rtol=1.0e-12)

            # Whitespace table with comma-unit header tokens
            p2 = joinpath(td, "comma_units_ws.txt")
            write(p2, """
            T,K   P,GPa   rho,kg/m3   alpha,1/K   cp,J/kg/K
            1000.0  0.0   3300.0  3.0e-5  1200.0
            1000.0  10.0  3400.0  2.8e-5  1220.0
            2000.0  0.0   3200.0  3.2e-5  1250.0
            2000.0  10.0  3310.0  2.9e-5  1260.0
            """)
            t2 = load_thermo_table(p2)
            @test t2.T == [1000.0, 2000.0]
            @test t2.P == [0.0, 1.0e10]
        end

        # V6-P1-14: stretched rectangular CartesianBox (hx != hy) EV residual & adjoint parity
        qt_rect = Quadtree(1; Lx=2.0); refine!(qt_rect, (0, 0, 0)) # 4 leaves: hx=1.0, hy=0.5
        sq_rect = make_semquad(qt_rect, 2)
        pr_ev = Params(Ra=1.0e3, H=0.0, eta_law=:const)
        th_harm = [x^2 - y^2 for (x, y) in sq_rect.coords]
        z_rect = zeros(sq_rect.N)
        evg_r = QuaST.semquad_ev_globals(sq_rect, qt_rect, pr_ev, th_harm, th_harm, z_rect, z_rect, 0.0)
        Rmax_r, _ = QuaST.semquad_ev_cell_stats(sq_rect, pr_ev, th_harm, th_harm, z_rect, z_rect,
                                                0.01, first(sq_rect.leaves), evg_r)
        @test Rmax_r < 1.0e-12
        # Verify adjoint EV gradient matches finite difference on stretched 2x1 box
        ss_rect = make_semstokes(qt_rect, 2)
        pr_ev2 = Params(Ra=1.0e3, H=0.0, eta_law=:expT, deta_T=2.0)
        th_r0 = [0.2 * sinpi(x / 2.0) * sinpi(y) for (x, y) in sq_rect.coords]
        mk_r = (th, u, p) -> ((x, y) -> exp(-log(2.0) * (1.0 - y + QuaST._semquad_eval_at(sq_rect, th, x, y, Set(sq_rect.leaves)))),
                              (x, y) -> -log(2.0) * exp(-log(2.0) * (1.0 - y + QuaST._semquad_eval_at(sq_rect, th, x, y, Set(sq_rect.leaves)))),
                              nothing)
        dts_r = [0.01, 0.01]
        dphi_r = (n, st) -> n == 2 ? (zeros(2 * sq_rect.N), zeros(ss_rect.sp.N), copy(st.theta)) :
                                     (zeros(2 * sq_rect.N), zeros(ss_rect.sp.N), zeros(sq_rect.N))
        rev_r = solve_semquad_adjoint_revolve(ss_rect, qt_rect, pr_ev2, th_r0, dts_r, mk_r, dphi_r;
                                              snaps=2, ev=0.25, ev_alpha=2, linear=:direct)
        v_dir = [sinpi(x / 2.0) * sinpi(y) for (x, y) in sq_rect.coords]
        eps_r = 1.0e-6
        phi_eval = th_in -> begin
            r = solve_semquad_adjoint_revolve(ss_rect, qt_rect, pr_ev2, th_in, dts_r, mk_r, dphi_r;
                                              snaps=2, ev=0.25, ev_alpha=2, linear=:direct)
            0.5 * dot(r.final_state.theta, r.final_state.theta)
        end
        fd_r = (phi_eval(th_r0 .+ eps_r .* v_dir) - phi_eval(th_r0 .- eps_r .* v_dir)) / (2.0 * eps_r)
        adj_r = dot(rev_r.grad_theta0, v_dir)
        @test abs(adj_r - fd_r) / max(abs(fd_r), 1.0e-12) < 1.0e-6

        # V6-P1-15: DG-ALE Eulerian closure folding, rho_fun=nothing guard, & mass-consistent GCL
        qt_d = Quadtree(0; Lx=1.0, cells_x=2, cells_y=2)
        xs_d = collect(range(0.0, 1.0; length=9))
        gd0 = FreeSurfaceBox(1.0, xs_d, zeros(9))
        gd1 = FreeSurfaceBox(1.0, xs_d, [0.05 * cospi(2.0 * x) for x in xs_d])
        sqd0 = make_semquad(qt_d, 2; geom=gd0)
        sqd1 = make_semquad(qt_d, 2; geom=gd1)
        # Distinct closures for identical nonlinear Eulerian density -> bit-identical to rho_fun_new=nothing
        # (eliminates the 1.97e-7 linear-in-tau mismatch down to 1.79e-10 quadrature residual)
        rn0 = (x, y) -> exp(0.5 * (1.0 - y))
        rn1 = (x, y) -> exp(0.5 * (1.0 - y))
        dg_e_ref = init_dg_field(sqd0, (x, y) -> 1.0; bounds=(0.0, 2.0))
        advance_dg_field!(dg_e_ref, sqd0, qt_d, zeros(sqd0.N), zeros(sqd0.N), 0.05;
                          sq_new=sqd1, closed_walls=false, limit=false,
                          rho_fun=rn0, rho_fun_new=nothing)
        dg_e = init_dg_field(sqd0, (x, y) -> 1.0; bounds=(0.0, 2.0))
        advance_dg_field!(dg_e, sqd0, qt_d, zeros(sqd0.N), zeros(sqd0.N), 0.05;
                          sq_new=sqd1, closed_walls=false, limit=false,
                          rho_fun=rn0, rho_fun_new=rn1)
        @test maximum(abs, dg_e.vals .- dg_e_ref.vals) == 0.0
        @test maximum(abs, dg_e.vals .- 1.0) < 1.0e-9
        # rho_fun_new without rho_fun throws ArgumentError
        @test_throws ArgumentError advance_dg_field!(
            dg_e, sqd0, qt_d, zeros(sqd0.N), zeros(sqd0.N), 0.05;
            sq_new=sqd1, rho_fun=nothing, rho_fun_new=rn1)
        # Exact polynomial uniform stretch with mass-consistent flow preserves BOTH C==1 & mass
        gd_s = FreeSurfaceBox(1.0, xs_d, fill(0.05, 9))
        sqd_s = make_semquad(qt_d, 2; geom=gd_s)
        dt_s = 0.05; a_s = 0.05 / dt_s
        ux_s = [-a_s * x for (x, y) in sqd0.coords]
        uz_s = [a_s * y for (x, y) in sqd0.coords]
        r_s0 = (x, y) -> 1.0 + 0.5 * (1.0 - height(gd0, x, y))
        r_s1 = (x, y) -> 1.0 + 0.5 * (1.0 - height(gd_s, x, y))
        dg_s = init_dg_field(sqd0, (x, y) -> 1.0; bounds=(0.0, 2.0))
        advance_dg_field!(dg_s, sqd0, qt_d, ux_s, uz_s, dt_s;
                          sq_new=sqd_s, closed_walls=false, inflow_fun=(x, y) -> 1.0,
                          limit=false, rho_fun=r_s0, rho_fun_new=r_s1)
        @test maximum(abs, dg_s.vals .- 1.0) < 1.0e-13
    end

    # =========================================================================
    # (e) V6-P1-16..18: Volatile ALE BDF2 u_eff_prev, Wolfe/L-BFGS/Inversion, eta_soft adj
    # =========================================================================
    @testset "G350 (e) V6-P1-16..18 volatile u_eff_prev, Wolfe/inversion & weak eta_soft" begin
        # V6-P1-16: Volatile ALE BDF2 passes u_eff_prev (not solid u_s) on step >= 2
        qt_v = Quadtree(0; Lx=1.0, cells_x=2, cells_y=2)
        g_v = FreeSurfaceBox(1.0, collect(range(0.0, 1.0; length=9)), zeros(9))
        pr_v = Params(Ra=1.0e2, H=0.0, bc=:free, wall_bc=(:free, :free, :free, :open),
                      eta_law=:const)
        tp_v = TwoPhaseModel(mode=:split, k0=1.0, n_perm=2.0, drho_melt=50.0,
                             porosity_scheme=:bdf2, volatile_D=0.05,
                             pf_dirichlet_walls=[:top])
        sq_v = make_semquad(qt_v, 2; geom=g_v)
        # Run 1, 2, 3 steps to inspect step-by-step exact two-phase velocities & volatile update
        th_v0 = [0.05 * sinpi(y) * cospi(x) for (x, y) in sq_v.coords]
        phi_v0 = [0.1 + 0.05 * sinpi(y) for (x, y) in sq_v.coords]
        vol_v0 = [0.01 + 0.005 * y for (x, y) in sq_v.coords]
        run_v = nst -> run_semquad_simulation(
            deepcopy(qt_v), pr_v, copy(th_v0);
            geom=deepcopy(g_v), p=2, maxsteps=nst, dt0=0.005, dtmax=0.005, tstop=1.0,
            linear=:direct, advection=:conservative,
            fs_top=true, fs_bot=false, fs_gamma_top=500.0,
            two_phase=tp_v, porosity0=copy(phi_v0), volatile0=copy(vol_v0),
            amr_every=0, verbose=false)
        r1 = run_v(1); r2 = run_v(2); r3 = run_v(3)
        @test r3.steps == 3 && all(isfinite, r3.volatile)
        # Compute exact u_eff from step 2 (pre-ALE velocity & porosity used on step 2 -> step 3)
        Df = tp_v.volatile_D
        ueff2_x = [(clamp(r2.porosity[i], 0, 1) * r2.ux_f[i] + (1 - clamp(r2.porosity[i], 0, 1)) * Df * r2.ux[i]) /
                   (clamp(r2.porosity[i], 0, 1) + (1 - clamp(r2.porosity[i], 0, 1)) * Df) for i in eachindex(r2.porosity)]
        ueff2_z = [(clamp(r2.porosity[i], 0, 1) * r2.uz_f[i] + (1 - clamp(r2.porosity[i], 0, 1)) * Df * r2.uz[i]) /
                   (clamp(r2.porosity[i], 0, 1) + (1 - clamp(r2.porosity[i], 0, 1)) * Df) for i in eachindex(r2.porosity)]
        @test maximum(abs, ueff2_z .- r2.uz) > 1.0e-3 # solid != effective velocity
        # Confirm step 3 uses u_eff_prev (not solid u_s_prev)
        X_ref_eff = solve_semquad_volatile_step(
            r2.ss.su, qt_v, r2.volatile, r1.volatile, r3.porosity, r3.ux, r3.uz, r3.ux_f, r3.uz_f,
            0.005, 0.005, false;
            D_part=Df, scheme=:bdf2, ev=tp_v.volatile_ev, ev_cmax=tp_v.porosity_ev_cmax,
            kappa=tp_v.volatile_kappa, advection=tp_v.porosity_advection,
            sq_next=r3.ss.su, sq_prev=r1.ss.su, ux_prev=ueff2_x, uz_prev=ueff2_z, sq_u=r2.ss.su)
        X_ref_sol = solve_semquad_volatile_step(
            r2.ss.su, qt_v, r2.volatile, r1.volatile, r3.porosity, r3.ux, r3.uz, r3.ux_f, r3.uz_f,
            0.005, 0.005, false;
            D_part=Df, scheme=:bdf2, ev=tp_v.volatile_ev, ev_cmax=tp_v.porosity_ev_cmax,
            kappa=tp_v.volatile_kappa, advection=tp_v.porosity_advection,
            sq_next=r3.ss.su, sq_prev=r1.ss.su, ux_prev=r2.ux, uz_prev=r2.uz, sq_u=r2.ss.su)
        @test maximum(abs, r3.volatile .- X_ref_eff) < 1.0e-3 * maximum(abs, X_ref_eff .- X_ref_sol) ||
              maximum(abs, r3.volatile .- X_ref_eff) < 1.0e-12

        # V6-P1-17: stiff quadratic L-BFGS convergence + invert_semquad_parameters guards & chi tuple
        opt_stiff = lbfgs_minimize(x -> (5.0e5 * x[1]^2, [1.0e6 * x[1]]), [1.0];
                                   maxiter=10, gtol=1.0e-8)
        @test opt_stiff.converged && opt_stiff.f < 1.0e-12 && abs(opt_stiff.x[1]) < 1.0e-9

        qt_i = Quadtree(0; Lx=1.0, cells_x=2, cells_y=2)
        ss_i = make_semstokes(qt_i, 2)
        pr_i = Params(Ra=1.0e2, H=0.0, eta_law=:const)
        th_i0 = [0.1 * sinpi(x) * sinpi(y) for (x, y) in ss_i.su.coords]
        mk_i = (th, u, p) -> ((x, y) -> 1.0, nothing, nothing)
        tgt_i = (n, st) -> (0.5 * dot(st.theta, st.theta),
                            zeros(2 * ss_i.su.N), zeros(ss_i.sp.N), copy(st.theta))
        # Invalid mg_smoother=:sgs must rethrow ArgumentError, never return f=Inf
        @test_throws ArgumentError invert_semquad_parameters(
            ss_i, qt_i, pr_i, th_i0, [0.01], mk_i, tgt_i, [:Ra];
            linear=:mg, mg_smoother=:sgs, maxiter=2)
        # 5-tuple target_fn carrying dPhi_dchi must forward cleanly (no BoundsError / drop)
        pr_iw = Params(Ra=1.0e2, H=0.0, eta_law=:const, eta_min=1.0e-3, yield_c=0.1,
                       weak_f=0.5, weak_eps_ref=1.0, weak_mode=:rate)
        tgt_iw = (n, st) -> (0.5 * dot(st.chi, st.chi),
                             zeros(2 * ss_i.su.N), zeros(ss_i.sp.N),
                             zeros(ss_i.su.N), copy(st.chi))
        inv_w = invert_semquad_parameters(
            ss_i, qt_i, pr_iw, th_i0, [0.01], mk_i, tgt_iw, [:Ra];
            chi0=fill(0.1, ss_i.su.N), linear=:direct, maxiter=2, gtol=1.0e-12)
        @test isfinite(inv_w.objective) && inv_w.iters >= 0

        # V6-P1-18: Weakening adjoint Part B matches forward _eta_raw_at under eta_soft > 0
        qt_w = Quadtree(0; Lx=1.0, cells_x=2, cells_y=2)
        ss_w = make_semstokes(qt_w, 2)
        pr_ws = Params(Ra=1.0e3, H=0.0, eta_law=:expT, deta_T=100.0,
                       eta_min=0.5, eta_soft=0.3,
                       yield_c=0.25, weak_f=0.5, weak_eps_ref=1.0, weak_mode=:rate)
        th_w0 = [0.15 * sinpi(x) * sinpi(y) for (x, y) in ss_w.su.coords]
        chi_w0 = fill(0.1, ss_w.su.N)
        mk_ws = (th, u, p) -> begin
            lset = Set(ss_w.su.leaves)
            etaf = (x, y) -> begin
                T = (1.0 - y) + QuaST._semquad_eval_at(ss_w.su, th, x, y, lset)
                eta_at(T, y, pr_ws)[1]
            end
            detaf = (x, y) -> begin
                T = (1.0 - y) + QuaST._semquad_eval_at(ss_w.su, th, x, y, lset)
                deta_dT_at(T, y, pr_ws)
            end
            (etaf, detaf, nothing)
        end
        dphi_ws = (n, st) -> (zeros(2 * ss_w.su.N), zeros(ss_w.sp.N),
                              zeros(ss_w.su.N), copy(st.chi))
        rev_ws = solve_semquad_adjoint_revolve(
            ss_w, qt_w, pr_ws, th_w0, [0.005], mk_ws, dphi_ws;
            chi0=chi_w0, snaps=1, linear=:direct)
        vw = [sinpi(x) * sinpi(y) for (x, y) in ss_w.su.coords]
        ew = 1.0e-6
        phi_ws = th_in -> begin
            r = solve_semquad_adjoint_revolve(
                ss_w, qt_w, pr_ws, th_in, [0.005], mk_ws, dphi_ws;
                chi0=chi_w0, snaps=1, linear=:direct)
            0.5 * dot(r.final_state.chi, r.final_state.chi)
        end
        fd_ws = (phi_ws(th_w0 .+ ew .* vw) - phi_ws(th_w0 .- ew .* vw)) / (2.0 * ew)
        adj_ws = dot(rev_ws.grad_theta0, vw)
        @test abs(adj_ws - fd_ws) / max(abs(fd_ws), 1.0e-12) < 1.0e-6
    end

    # =========================================================================
    # (f) V6-P1-19..21: Exact residual 4-way closure, TOML strict types & checkpoint tracers
    # =========================================================================
    @testset "G350 (f) V6-P1-19..21 diagnostics closure, TOML strictness & checkpoint tracers" begin
        # V6-P1-19a: 3-arg MathExpr3 H_fun(x, y, t) in semquad_exact_residual
        qt = Quadtree(0; Lx=1.0, cells_x=3, cells_y=3)
        sq = make_semquad(qt, 2)
        N = sq.N
        H3 = parse_math_expr("1.0 + 2.0 * t + 0.5 * x"; vars=:xyt)
        pr_h3 = Params(Ra=1.0e3, H=0.0, H_fun=H3, bc=:free)
        ux = [0.1 * sinpi(x) * cospi(y) for (x, y) in sq.coords]
        uz = [-0.1 * cospi(x) * sinpi(y) for (x, y) in sq.coords]
        th0 = [0.05 * sinpi(x) * sinpi(y) for (x, y) in sq.coords]
        dt = 0.01; t_eval = 0.5
        H2_at = (x, y) -> H3(x, y, t_eval)
        th1 = solve_semquad_energy(sq, qt, pr_h3, th0, th0, ux, uz, dt, dt, true;
                                   advection=:skew, H_fun=H2_at)
        ex_h3 = semquad_exact_residual(sq, qt, pr_h3, th1, th0, th0, ux, uz,
                                       dt, dt, true, nothing; advection=:skew, t=t_eval)
        M3, _, C3, F3 = assemble_semquad_energy(sq, qt, pr_h3, ux, uz;
                                                advection=:skew, theta=th0, H_fun=H2_at)
        rhs3 = sum((1.0 / dt) .* (M3 * (th1 .- th0)) .+ (C3 * th1) .- F3)
        @test isapprox(ex_h3.rhs, rhs3; rtol=1.0e-12, atol=1.0e-13)

        # V6-P1-19b: single-mesh ALE div_eff*Tbar + two-mesh conservative ALE exact_residual
        ux_div = [0.2 * x for (x, y) in sq.coords] # nonzero div(u) = 0.2
        uz_div = zeros(N)
        uz_msh = [0.05 * y for (x, y) in sq.coords]
        pr_al = Params(Ra=1.0e3, H=0.0, bc=:free)
        th_al = solve_semquad_energy(sq, qt, pr_al, th0, th0, ux_div, uz_div, dt, dt, true;
                                     advection=:conservative, ux_mesh=zeros(N), uz_mesh=uz_msh)
        ex_al = semquad_exact_residual(sq, qt, pr_al, th_al, th0, th0, ux_div, uz_div,
                                       dt, dt, true, nothing; advection=:conservative,
                                       ux_mesh=zeros(N), uz_mesh=uz_msh)
        Ma, _, Ca, Fa = assemble_semquad_energy(sq, qt, pr_al, ux_div, uz_div;
                                                advection=:conservative, theta=th0,
                                                ux_mesh=zeros(N), uz_mesh=uz_msh)
        rhsa = sum((1.0 / dt) .* (Ma * (th_al .- th0)) .+ (Ca * th_al) .- Fa)
        @test isapprox(ex_al.rhs, rhsa; rtol=1.0e-12, atol=1.0e-13)

        # Two-mesh conservative ALE exact_residual on moving FreeSurfaceBox
        g_a0 = FreeSurfaceBox(1.0, collect(range(0.0, 1.0; length=9)), zeros(9))
        g_a1 = FreeSurfaceBox(1.0, collect(range(0.0, 1.0; length=9)),
                              [0.03 * cospi(x) for x in range(0.0, 1.0; length=9)])
        sq_a0 = make_semquad(qt, 2; geom=g_a0)
        sq_a1 = make_semquad(qt, 2; geom=g_a1)
        th_a2 = solve_semquad_energy(sq_a0, qt, pr_al, th0, th0, ux, uz, dt, dt, true;
                                     advection=:conservative, sq_next=sq_a1)
        ex_a2 = semquad_exact_residual(sq_a0, qt, pr_al, th_a2, th0, th0, ux, uz,
                                       dt, dt, true, nothing; advection=:conservative,
                                       sq_next=sq_a1)
        @test isfinite(ex_a2.R_over_A) && abs(ex_a2.R_over_A) < 0.05

        # V6-P1-19c: heating_dissipation=true with eta_fun=nothing succeeds & matches eta=1
        pr_hd = Params(Ra=1.0e2, H=0.0, Di=0.5, heating_dissipation=true, bc=:free)
        hb_nil = semquad_heat_budget(sq, qt, pr_hd, th0; ux=ux, uz=uz)
        hb_one = semquad_heat_budget(sq, qt, pr_hd, th0; ux=ux, uz=uz, eta_fun=(x, y) -> 1.0)
        @test isapprox(hb_nil.heating, hb_one.heating; rtol=1.0e-14)
        th_hd = solve_semquad_energy(sq, qt, pr_hd, th0, th0, ux, uz, dt, dt, true; advection=:skew)
        ex_hd = semquad_exact_residual(sq, qt, pr_hd, th_hd, th0, th0, ux, uz,
                                       dt, dt, true, nothing; advection=:skew)
        @test isfinite(ex_hd.R_over_A)

        # V6-P1-19d: ThermoTable alpha_rho_fun / rho_cp_fun forwarded in heat_budget & exact_residual
        pr_ad = Params(Ra=1.0e3, H=0.0, Di=0.4, heating_adiabatic=true, bc=:free)
        ar_f = (x, y, T) -> 2.5
        rcp_f = (x, y, T) -> 1.8
        th_tt = solve_semquad_energy(sq_a0, qt, pr_ad, th0, th0, ux, uz, dt, dt, true;
                                     advection=:skew, rho_cp_fun=rcp_f, alpha_rho_fun=ar_f)
        ex_tt = semquad_exact_residual(sq_a0, qt, pr_ad, th_tt, th0, th0, ux, uz,
                                       dt, dt, true, nothing; advection=:skew,
                                       rho_cp_fun=rcp_f, alpha_rho_fun=ar_f)
        Mtt, _, Ctt, Ftt = assemble_semquad_energy(sq_a0, qt, pr_ad, ux, uz;
                                                   advection=:skew, theta=th0,
                                                   heating_adiabatic=true,
                                                   rho_cp_fun=rcp_f, alpha_rho_fun=ar_f)
        rhstt = sum((1.0 / dt) .* (Mtt * (th_tt .- th0)) .+ (Ctt * th_tt) .- Ftt)
        @test isapprox(ex_tt.rhs, rhstt; rtol=1.0e-12, atol=1.0e-13)

        # V6-P1-20: TOML pressure round-trip, strict types/enums, eos="table" scales
        mktempdir() do td
            # (a) [driver] pressure = "discontinuous" without [mesh] pressure round-trips
            c_p = parse_toml_card("""
            [physics]
            Ra = 1.0e4
            [driver]
            pressure = "discontinuous"
            """)
            @test c_p.mesh.pressure === :discontinuous
            p_rt = joinpath(td, "dgp_rt.toml")
            save_toml_card(p_rt, c_p)
            c_p2 = load_toml_card(p_rt)
            @test c_p2.mesh.pressure === :discontinuous && c_p2.driver.pressure === :discontinuous

            # (b) Strict type & enum rejections at parse_toml_card
            for bad_toml in (
                "[physics]\nRa = true\n",
                "[driver]\nmaxsteps = 10.5\n",
                "[driver]\nverbose = 1\n",
                "[driver]\ndt0 = true\n",
                "[driver]\nadvection = \"bogus\"\n",
                "[amr]\nmax_leaves = true\n",
                "[dg_fields]\ndg_limit = 1\n",
            )
                @test_throws ArgumentError parse_toml_card(bad_toml)
            end

            # (c) save_toml_card with eos=:table refstate and scales=nothing writes [scales]
            tpath = joinpath(td, "tbl.csv")
            write(tpath, """
            T(K),P(GPa),rho(kg/m3),alpha(1/K),cp(J/kg/K)
            300.0,0.0,3300.0,3.0e-5,1200.0
            300.0,150.0,5500.0,1.5e-5,1250.0
            4000.0,0.0,3000.0,3.5e-5,1300.0
            4000.0,150.0,5200.0,1.8e-5,1320.0
            """)
            sc_t = MantleScales(D=2.89e6, rho0=3300.0, g=9.8, alpha=3.0e-5,
                                cp=1200.0, dT=2500.0, T_surf=300.0)
            tbl = load_thermo_table(tpath)
            rs_t = SemRefState(eos=:table, table=tbl, scale=sc_t, nz=17)
            pr_t = Params(Ra=1.0e4, Di=0.5, refstate=rs_t)
            ct_path = joinpath(td, "ref_tbl.toml")
            save_toml_card(ct_path, pr_t) # scales intentionally omitted!
            c_t2 = load_toml_card(ct_path)
            @test c_t2.scales !== nothing && c_t2.params.refstate.prof.eos === :table
        end

        # V6-P1-21: load_semquad_state relocates tracers.leaf onto restored AMR tree
        mktempdir() do td
            qt_c = Quadtree(2; Lx=1.0, cells_x=2, cells_y=2)
            refine!(qt_c, (0, 0, 0)); balance!(qt_c)
            ss_c = make_semstokes(qt_c, 2)
            sq_c = ss_c.su
            sw_c = init_tracers(sq_c, (x, y) -> y; per_leaf=3, seed=11)
            @test any(lf -> lf[1] == 1, sw_c.leaf)
            ck_path = joinpath(td, "tr_amr.h5")
            Nc = sq_c.N
            save_semquad_state(ck_path, qt_c, zeros(Nc), zeros(Nc), zeros(Nc), zeros(Nc),
                               zeros(ss_c.sp.N); t=0.1, dt=0.01, dt_prev=0.01, step=1, p=2,
                               tracers=sw_c)
            ld_c = load_semquad_state(ck_path)
            @test ld_c.tracers !== nothing
            @test ld_c.tracers.leaf == sw_c.leaf
            @test any(lf -> lf[1] == 1, ld_c.tracers.leaf)
        end
    end
end
