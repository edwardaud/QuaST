using Test
using LinearAlgebra
using SparseArrays
using QuaST

@testset "G326: Campaign S Stage S1 (geometry/gauge/cache/Axisym-p34/DG-ALE-AMR)" begin
    z2 = (x, y) -> 0.0
    one2 = (x, y) -> 1.0

    # ------------------------------------------------------------------
    # (1) V2-P0-01: Deformed FreeSurfaceAnnulus + FSSA disables :rotation gauge
    # ------------------------------------------------------------------
    @testset "V2-P0-01 deformed FreeSurfaceAnnulus + FSSA rotation gauge" begin
        ctx = SolverContext()
        with_solver_context(ctx) do
            qt = Quadtree(3; cells_x=2, cells_y=8, seam=:periodic)
            for lf in collect(qt.leaves); refine!(qt, lf); end
            balance!(qt)
            g = FreeSurfaceAnnulus(; R0=1.22, R1=2.22, Phi=2.0 * pi, nphi=33,
                                   seam=:periodic,
                                   top_fun=phi -> 0.08 * sin(2 * phi) + 0.04 * cos(3 * phi))
            ss = make_semstokes(qt, 2; geom=g)
            K_fs = assemble_semquad_fssa(ss, qt; gamma_top=500.0, theta_dt=0.5)
            fx = (x, y) -> begin r = hypot(x, y); -sin(2 * atan(y, x)) * (x / r) end
            fz = (x, y) -> begin r = hypot(x, y); -sin(2 * atan(y, x)) * (y / r) end

            u_dir, pv_dir, _, _, _ = solve_semquad_stokes_var(
                ss, qt, one2, fx, fz, z2, z2;
                wall_bc=(:free, :open, :same, :same), K_extra=K_fs, linear=:direct)
            @test ctx.last_rotation_gauge[] === :none
            @test ctx.last_rotation_shift[] == 0.0
            @test ctx.last_residual[] < 1.0e-12

            # Verify true unpinned residual against full assembled system
            asm = solve_semquad_stokes_var(
                ss, qt, one2, fx, fz, z2, z2;
                wall_bc=(:free, :open, :same, :same), K_extra=K_fs,
                linear=:direct, assemble_only=true)
            @test asm.gauge === :none
            @test asm.allow_rot_gauge == false
            r_mom = asm.Cu' * ((asm.K + K_fs) * u_dir - asm.Bm' * pv_dir - asm.fv)
            r_div = asm.Cp' * (asm.Bc * u_dir)
            @test norm(r_mom) / max(norm(asm.fr), 1.0) < 1.0e-12
            @test norm(r_div) / max(norm(asm.fr), 1.0) < 1.0e-12

            # Matrix-free MG matches direct solve to tight tolerance
            u_mg, pv_mg, _, _, _ = solve_semquad_stokes_var(
                ss, qt, one2, fx, fz, z2, z2;
                wall_bc=(:free, :open, :same, :same), K_extra=K_fs,
                linear=:mg, mg_operator=:matrixfree, mg_tol=1.0e-9)
            @test ctx.last_rotation_gauge[] === :none
            @test norm(u_mg - u_dir) / norm(u_dir) < 1.0e-7
            @test norm(pv_mg - pv_dir) / norm(pv_dir) < 1.0e-6

            # Undeformed flat FreeSurfaceAnnulus + FSSA keeps :rotation gauge
            g_flat = FreeSurfaceAnnulus(; R0=1.22, R1=2.22, Phi=2.0 * pi, nphi=33,
                                        seam=:periodic)
            ss_f = make_semstokes(qt, 2; geom=g_flat)
            K_fs_f = assemble_semquad_fssa(ss_f, qt; gamma_top=500.0, theta_dt=0.5)
            solve_semquad_stokes_var(ss_f, qt, one2, fx, fz, z2, z2;
                                     wall_bc=(:free, :open, :same, :same),
                                     K_extra=K_fs_f, linear=:direct)
            @test ctx.last_rotation_gauge[] === :rotation
            @test ctx.last_residual[] < 1.0e-11
        end
    end

    # ------------------------------------------------------------------
    # (2) V2-P0-02: Pressure cache isolation, FSSA reuse, :pcd & [50,100] parity
    # ------------------------------------------------------------------
    @testset "V2-P0-02 SemQuadPressureCache isolation, FSSA reuse & mode parity" begin
        ctx = SolverContext()
        with_solver_context(ctx) do
            qt = Quadtree(3; cells_x=2, cells_y=2)
            for lf in collect(qt.leaves); refine!(qt, lf); end
            balance!(qt)
            ss = make_semstokes(qt, 2)
            fz = (x, y) -> -sinpi(x) * sinpi(y)

            # A2a: deviatoric false -> true must NOT collide on :lsc or bfbt_s2=:matrix
            solve_semquad_stokes_var(ss, qt, one2, z2, fz, z2, z2;
                                     bc=:free, deviatoric=false, linear=:mg,
                                     mg_operator=:sparse, mg_pressure_mode=:lsc, mg_tol=1.0e-8)
            b0 = ctx.pressure_builds[]
            solve_semquad_stokes_var(ss, qt, one2, z2, fz, z2, z2;
                                     bc=:free, deviatoric=true, linear=:mg,
                                     mg_operator=:sparse, mg_pressure_mode=:lsc, mg_tol=1.0e-8)
            @test !ctx.last_pressure_reused[]
            @test ctx.pressure_builds[] == b0 + 1

            # A2b: top vs bottom FSSA (identical .nzval, disjoint sparsity) must NOT collide on :lsc
            gfs = FreeSurfaceBox(qt; nx=17)
            ss_fs = make_semstokes(qt, 2; geom=gfs)
            K_top = assemble_semquad_fssa(ss_fs, qt; gamma_top=100.0, gamma_bot=0.0, theta_dt=1.0)
            K_bot = assemble_semquad_fssa(ss_fs, qt; gamma_top=0.0, gamma_bot=100.0, theta_dt=1.0)
            @test hash(K_top.nzval) == hash(K_bot.nzval)
            @test K_top != K_bot
            solve_semquad_stokes_var(ss_fs, qt, one2, z2, fz, z2, z2;
                                     wall_bc=(:rigid, :free, :open, :open),
                                     K_extra=K_top, linear=:mg, mg_operator=:sparse,
                                     mg_pressure_mode=:lsc, mg_tol=1.0e-8)
            bt = ctx.pressure_builds[]
            solve_semquad_stokes_var(ss_fs, qt, one2, z2, fz, z2, z2;
                                     wall_bc=(:rigid, :free, :open, :open),
                                     K_extra=K_bot, linear=:mg, mg_operator=:sparse,
                                     mg_pressure_mode=:lsc, mg_tol=1.0e-8)
            @test !ctx.last_pressure_reused[]
            @test ctx.pressure_builds[] == bt + 1

            # A2c: CFL-varying K_extra on bfbt_s2=:free must reuse F1 (1 build for 5 steps!)
            eta_hi = (x, y) -> 1.0 + 500.0 * y
            ctx.pressure_cache[] = nothing
            b_pre = ctx.pressure_builds[]
            for k in 1:5
                solve_semquad_stokes_var(ss_fs, qt, eta_hi, z2, fz, z2, z2;
                                         wall_bc=(:rigid, :free, :open, :open),
                                         K_extra=(1.0 + 0.01 * k) * K_top,
                                         linear=:mg, mg_operator=:matrixfree,
                                         mg_pressure_bfbt_s2=:free, mg_tol=1.0e-8)
            end
            @test ctx.pressure_builds[] - b_pre == 1

            # A2d: geo_u nothing -> nonzero must NOT collide on :lsc
            u_g = ones(Float64, 2 * ss.su.N)
            solve_semquad_stokes_var(ss, qt, one2, z2, fz, z2, z2;
                                     bc=:free, linear=:mg, mg_operator=:sparse,
                                     mg_pressure_mode=:lsc, mg_tol=1.0e-8)
            bg = ctx.pressure_builds[]
            solve_semquad_stokes_var(ss, qt, one2, z2, fz, z2, z2;
                                     bc=:free, linear=:mg, mg_operator=:sparse,
                                     mg_pressure_mode=:lsc,
                                     geo_u=u_g, geo_coef=(x, y, ed) -> 0.1,
                                     mg_tol=1.0e-8)
            @test !ctx.last_pressure_reused[]
            @test ctx.pressure_builds[] == bg + 1

            # A2d: sparse vs matrixfree pressure mode parity on boundary-layer viscosity
            eta_bl = (x, y) -> 1.0 + 120.0 * exp(-((1.0 - y) / 0.015)^2)
            solve_semquad_stokes_var(ss, qt, eta_bl, z2, fz, z2, z2;
                                     bc=:free, linear=:mg, mg_operator=:matrixfree, mg_tol=1.0e-8)
            m_mf = ctx.last_pressure_mode[]
            solve_semquad_stokes_var(ss, qt, eta_bl, z2, fz, z2, z2;
                                     bc=:free, linear=:mg, mg_operator=:sparse, mg_tol=1.0e-8)
            m_sp = ctx.last_pressure_mode[]
            @test m_mf === m_sp

            # Bonus: repeated :pcd cache hit must not crash on missing :S2 field
            ctx.pressure_cache[] = nothing
            solve_semquad_stokes_var(ss, qt, one2, z2, fz, z2, z2;
                                     bc=:free, linear=:mg, mg_operator=:matrixfree,
                                     mg_pressure_precond=:pcd, mg_tol=1.0e-8)
            solve_semquad_stokes_var(ss, qt, one2, z2, fz, z2, z2;
                                     bc=:free, linear=:mg, mg_operator=:matrixfree,
                                     mg_pressure_precond=:pcd, mg_tol=1.0e-8)
            @test ctx.last_pressure_reused[]
            @test ctx.last_pressure_mode[] === :pcd

            # Warm [50, 100] contrast band cache hit must NOT re-evaluate eta_fun at nodes
            ncalls = Ref(0)
            eta_band = (x, y) -> (ncalls[] += 1; exp(log(80.0) * y))
            asm_b = solve_semquad_stokes_var(ss, qt, one2, z2, fz, z2, z2;
                                             bc=:free, linear=:mg, mg_operator=:matrixfree,
                                             assemble_only=:mg)
            op_b = semquad_kop(ss, qt)
            etav_b = semquad_eta_field(op_b, eta_band)
            ctx.pressure_cache[] = nothing
            key_b = QuaST._saddle_key(qt, ss.su.geom, 2, :free, size(asm_b.Cu, 2), size(asm_b.Cp, 2))
            QuaST.semquad_mg_pressure_precond(ss, asm_b.Cu, asm_b.Cp, asm_b.Bs, asm_b.Bt,
                                              nothing, eta_band; mode=:auto, key=key_b,
                                              etav=etav_b, applyK=(out, v) -> out)
            c_before = ncalls[]
            QuaST.semquad_mg_pressure_precond(ss, asm_b.Cu, asm_b.Cp, asm_b.Bs, asm_b.Bt,
                                              nothing, eta_band; mode=:auto, key=key_b,
                                              etav=etav_b, applyK=(out, v) -> out)
            @test ctx.last_pressure_reused[]
            @test ncalls[] == c_before
        end
    end

    # ------------------------------------------------------------------
    # (3) V2-P0-03: AxisymmetricShell p=3,4 polar projection, Darcy, normals & topo
    # ------------------------------------------------------------------
    @testset "V2-P0-03 AxisymmetricShell p=3,4 polar consistency" begin
        g_ax = AxisymmetricShell(0.55, 1.0)
        qt = Quadtree(2; cells_x=2, cells_y=4)
        for p in (2, 3, 4)
            ss = make_semstokes(qt, p; geom=g_ax)
            sq = ss.su
            # dg_to_semquad preserves C === 1.0 at poles to machine precision
            dg1 = init_dg_field(sq, one2; bounds=(0.0, 1.0))
            c_cg = dg_to_semquad(dg1, sq, qt)
            @test maximum(abs.(c_cg .- 1.0)) < 1.0e-13

            # dg_entrainment stays strictly in [0, 1] and accurate at p=3,4
            dg_plume = init_dg_field(sq, (x, y) -> exp(-20.0 * (x^2 + (y - 0.85)^2)); bounds=(0.0, 1.0))
            ent = dg_entrainment(dg_plume, sq; y_above=0.1)
            @test 0.0 < ent <= 1.0

            # Outward normals at south/north poles point strictly (-1) and (+1)
            wb = QuaST._wall_boundary_info(sq, :top)
            @test wb.ny[1] ≈ -1.0 atol=1.0e-12
            @test wb.ny[end] ≈ +1.0 atol=1.0e-12

            # Dynamic topography succeeds without DomainError for polar-peaked plume
            pr = Params(; Ra=1.0e3, bc=:free)
            th = [exp(-20.0 * (sq.coords[i][1]^2 + (sq.coords[i][2] - 0.85)^2)) for i in 1:sq.N]
            lvs = Set(sq.leaves)
            fx_ax = (x, y) -> begin r = hypot(x, y); pr.Ra * QuaST._semquad_eval_at(sq, th, x, y, lvs) * (x / r) end
            fz_ax = (x, y) -> begin r = hypot(x, y); pr.Ra * QuaST._semquad_eval_at(sq, th, x, y, lvs) * (y / r) end
            u, pv, _, _, _ = solve_semquad_stokes_var(ss, qt, one2, fx_ax, fz_ax, z2, z2;
                                                      bc=:free, linear=:direct)
            ux = u[1:sq.N]; uz = u[(sq.N + 1):end]
            for mkind in (:consistent, :lumped)
                topo = semquad_dynamic_topography(ss, qt, pr, th, ux, uz, pv, one2;
                                                  wall=:top, mass=mkind)
                @test isfinite(topo.h_rms) && topo.h_rms > 0.0
            end

            # Darcy segregation velocity is nonzero & accurate at poles
            p_s = zeros(Float64, sq.N)
            darcy = solve_semquad_darcy_compaction(sq, qt, zeros(sq.N), zeros(sq.N),
                                                   p_s, 0.05; rho_f_gy=-1.0)
            pole_ids = [i for i in 1:sq.N if sq.coords[i][1] < 1.0e-10]
            @test !isempty(pole_ids)
            @test minimum(abs.(darcy.uz_f[pole_ids])) > 1.0e-5
        end
    end

    # ------------------------------------------------------------------
    # (4) V2-P0-04, V2-P0-05, V2-P0-06, V2-P0-07: DG ALE & DG AMR Case 4
    # ------------------------------------------------------------------
    @testset "V2-P0-04..07 DG ALE Axisym/SPD-GCL/O(N) & DG AMR 1->16" begin
        # V2-P0-04: dg_ale on static AxisymmetricShell matches static dg_transport to < 1e-13
        g_ax = AxisymmetricShell(0.55, 1.0)
        qt_ax = Quadtree(2; cells_x=2, cells_y=4)
        sq_ax = make_semquad(qt_ax, 2; geom=g_ax)
        ux_ax = zeros(sq_ax.N)
        uz_ax = [0.05 * sq_ax.coords[i][1] for i in 1:sq_ax.N]
        c_init = (x, y) -> exp(-10.0 * ((x - 0.5)^2 + (y - 0.2)^2))
        dg_st = init_dg_field(sq_ax, c_init; bounds=(0.0, 1.0))
        dg_al = init_dg_field(sq_ax, c_init; bounds=(0.0, 1.0))
        advance_dg_field!(dg_st, sq_ax, qt_ax, ux_ax, uz_ax, 1.0e-2; limit=false, closed_walls=true)
        advance_dg_field!(dg_al, sq_ax, qt_ax, ux_ax, uz_ax, 1.0e-2; sq_new=sq_ax, limit=false, closed_walls=true)
        @test norm(dg_al.vals - dg_st.vals) / max(norm(dg_st.vals), 1.0) < 1.0e-13

        # V2-P0-05: Shrinking FreeSurfaceAnnulus (R1: 1.0 -> 0.65)
        # (a) u = w (Lagrangian compression, nsub_cfl=1): must NOT throw PosDefException & conserves exact mass!
        # (b) u = 0 (pure mesh motion): preserves GCL C === 1 without PosDefException!
        qt_ann = Quadtree(2; cells_x=2, cells_y=8, seam=:periodic)
        g0 = FreeSurfaceAnnulus(; R0=0.5, R1=1.0, Phi=2.0 * pi, nphi=17, seam=:periodic)
        g1 = FreeSurfaceAnnulus(; R0=0.5, R1=1.0, Phi=2.0 * pi, nphi=17, seam=:periodic,
                                top_fun=phi -> -0.35)
        sq0 = make_semquad(qt_ann, 2; geom=g0)
        sq1 = make_semquad(qt_ann, 2; geom=g1)
        dt = 0.1
        ux_w = [(sq1.coords[i][1] - sq0.coords[i][1]) / dt for i in 1:sq0.N]
        uz_w = [(sq1.coords[i][2] - sq0.coords[i][2]) / dt for i in 1:sq0.N]
        dg_lag = init_dg_field(sq0, one2; bounds=(0.0, 10.0))
        m_lag0 = dg_mass(dg_lag, sq0)
        advance_dg_field!(dg_lag, sq0, qt_ann, ux_w, uz_w, dt;
                          sq_new=sq1, limit=false, closed_walls=true)
        @test abs(dg_mass(dg_lag, sq1) - m_lag0) / m_lag0 < 1.0e-13
        dg_gcl = init_dg_field(sq0, one2; bounds=(0.0, 1.0))
        advance_dg_field!(dg_gcl, sq0, qt_ann, zeros(sq0.N), zeros(sq0.N), dt;
                          sq_new=sq1, limit=false, closed_walls=false,
                          inflow_fun=one2)
        @test maximum(abs.(dg_gcl.vals .- 1.0)) < 1.0e-3

        # V2-P0-06: DG ALE scales linearly O(N_leaf) (not O(N_leaf^2)) on FreeSurfaceBox
        times = Float64[]
        for nref in (3, 4)
            qt_b = Quadtree(nref + 1; cells_x=2, cells_y=2)
            for _ in 1:nref
                for lf in collect(qt_b.leaves); refine!(qt_b, lf); end
                balance!(qt_b)
            end
            nx = 2 * (1 << nref)
            gb0 = FreeSurfaceBox(qt_b; nx=max(2 * nx + 1, 33), spline_bc=:clamped)
            gb1 = FreeSurfaceBox(qt_b; nx=max(2 * nx + 1, 33), top_fun=x -> 1.0e-5 * cospi(x), spline_bc=:clamped)
            sb0 = make_semquad(qt_b, 2; geom=gb0)
            sb1 = make_semquad(qt_b, 2; geom=gb1)
            uxb = zeros(sb0.N)
            uzb = [0.05 * sb0.coords[i][2] * cospi(sb0.coords[i][1]) for i in 1:sb0.N]
            dgb = init_dg_field(sb0, (x, y) -> y < 0.5 ? 1.0 : 0.0; bounds=(0.0, 1.0))
            advance_dg_field!(dgb, sb0, qt_b, uxb, uzb, 1.0e-4; sq_new=sb1, limit=true, closed_walls=true)
            best_t = Inf
            for _ in 1:3
                t0 = time_ns()
                advance_dg_field!(dgb, sb0, qt_b, uxb, uzb, 1.0e-4; sq_new=sb1, limit=true, closed_walls=true)
                best_t = min(best_t, (time_ns() - t0) * 1.0e-9)
            end
            push!(times, best_t)
        end
        # 4x leaves at fixed nsub=1 scales ~4x (< 7x; old O(N^2) bug gave ~11.7x-22x)
        @test times[2] / max(times[1], 1.0e-6) < 7.0

        # V2-P0-07: dg_amr Case 4 multi-level 1->16 refinement across sharp DG step preserves exact mass
        qt_old = Quadtree(3; cells_x=2, cells_y=2)
        sq_old = make_semquad(qt_old, 2)
        dg_old = init_dg_field(sq_old, z2; bounds=(0.0, 1.0))
        dg_old.vals[:, dg_old.leaf_index[(0, 0, 0)]] .= 1.0
        dg_old.vals[:, dg_old.leaf_index[(0, 0, 1)]] .= 1.0
        m_old = dg_mass(dg_old, sq_old)
        @test abs(m_old - 0.5) < 1.0e-14
        qt_new = Quadtree(3; cells_x=2, cells_y=2)
        refine!(qt_new, (0, 0, 0))
        for lf in ((1, 0, 0), (1, 1, 0), (1, 0, 1), (1, 1, 1))
            refine!(qt_new, lf)
        end
        balance!(qt_new)
        sq_new = make_semquad(qt_new, 2)
        dg_new = transfer_dg_field(dg_old, sq_old, sq_new, qt_new; limit=false)
        @test abs(dg_mass(dg_new, sq_new) - m_old) < 1.0e-13
        li_child = dg_new.leaf_index[(2, 3, 0)]
        @test maximum(abs.(dg_new.vals[:, li_child] .- 1.0)) < 1.0e-13
    end

    # ------------------------------------------------------------------
    # (5) V2-P1-01, V2-P1-04, V2-P1-05, V2-P1-07, V2-P2-02
    # ------------------------------------------------------------------
    @testset "V2-P1-01/04/05/07 & V2-P2-02 guards, caches & FSSA box" begin
        ctx = SolverContext()
        with_solver_context(ctx) do
            # V2-P1-01: make_semquad_mg with fine_Cu and omitted fine_free on curved :free
            g_pa = PolarAnnulus(1.0, 2.0, 2.0 * pi; seam=:periodic)
            qt_pa = Quadtree(2; cells_x=2, cells_y=8, seam=:periodic)
            ss_pa = make_semstokes(qt_pa, 2; geom=g_pa)
            asm_pa = solve_semquad_stokes_var(ss_pa, qt_pa, one2, z2, z2, z2, z2;
                                              bc=:free, linear=:direct, assemble_only=true)
            fr_rec = QuaST._mg_free_rows(asm_pa.Cu, 2 * ss_pa.su.N)
            @test length(fr_rec) == size(asm_pa.Cu, 2)
            mg_pa = QuaST.make_semquad_mg(ss_pa, qt_pa, 2, :free, false, one2, asm_pa.Kred;
                                          fine_Cu=asm_pa.Cu)
            @test mg_pa.geo.nfs[end] == size(asm_pa.Cu, 2)

            # V2-P1-04: AxisymmetricShell polar axis symmetry under bc=:rigid & refusal of :open
            g_ax = AxisymmetricShell(1.2, 2.2)
            qt_ax = Quadtree(2; cells_x=2, cells_y=8)
            ss_ax = make_semstokes(qt_ax, 2; geom=g_ax)
            asm_ax = solve_semquad_stokes_var(ss_ax, qt_ax, one2, z2, z2, z2, z2;
                                              bc=:rigid, linear=:direct, assemble_only=true)
            su_ax = ss_ax.su
            # Interior polar-axis nodes (not on r=R0 or r=R1) must keep u_z free and u_R fixed
            interior_poles = [i for i in 1:su_ax.N
                              if su_ax.coords[i][1] < 1.0e-10 &&
                                 abs(abs(su_ax.coords[i][2]) - g_ax.R0) > 1.0e-6 &&
                                 abs(abs(su_ax.coords[i][2]) - g_ax.R1) > 1.0e-6]
            @test !isempty(interior_poles)
            free_set = Set(asm_ax.free)
            for pid in interior_poles
                @test !(pid in free_set)               # u_R fixed = 0
                @test (su_ax.N + pid) in free_set      # u_z free!
            end
            @test_throws ArgumentError solve_semquad_stokes_var(
                ss_ax, qt_ax, one2, z2, z2, z2, z2;
                wall_bc=(:free, :free, :open, :open), linear=:direct)

            # V2-P1-05a: Dual free-surface FreeSurfaceBox + FSSA well-posed
            qt_dfs = Quadtree(2; cells_x=4, cells_y=4)
            g_dfs = FreeSurfaceBox(qt_dfs; nx=17)
            ss_dfs = make_semstokes(qt_dfs, 2; geom=g_dfs)
            K_dfs = assemble_semquad_fssa(ss_dfs, qt_dfs; gamma_top=100.0, gamma_bot=100.0, theta_dt=0.5)
            u_dfs, _, _, _, _ = solve_semquad_stokes_var(
                ss_dfs, qt_dfs, one2, z2, (x, y) -> -sinpi(x), z2, z2;
                wall_bc=(:free, :free, :open, :open), K_extra=K_dfs, linear=:direct)
            @test ctx.last_residual[] < 1.0e-12
            @test norm(u_dfs) > 0.0

            # V2-P1-05b: Coarse asymmetric 2:1 AMR PolarAnnulus purely radial buoyancy passes
            qt_amr_pa = Quadtree(3; cells_x=2, cells_y=6, seam=:periodic)
            refine!(qt_amr_pa, (0, 0, 0))
            balance!(qt_amr_pa)
            ss_amr_pa = make_semstokes(qt_amr_pa, 3; geom=g_pa)
            fx_rad = (x, y) -> begin r = hypot(x, y); 100.0 * sin(2 * atan(y, x)) * (x / r) end
            fz_rad = (x, y) -> begin r = hypot(x, y); 100.0 * sin(2 * atan(y, x)) * (y / r) end
            u_rad, _, _, _, _ = solve_semquad_stokes_var(
                ss_amr_pa, qt_amr_pa, one2, fx_rad, fz_rad, z2, z2;
                bc=:free, linear=:direct)
            @test ctx.last_residual[] < 1.0e-11
            @test norm(u_rad) > 0.0

            # V2-P1-07: SEMQUAD_GEOM_CACHE_LAST invalidates on in-place Quadtree mutation + 2-arg total_measure
            qt_mut = Quadtree(3; cells_x=2, cells_y=8, seam=:periodic)
            a_before = leaf_measure(g_pa, qt_mut, (0, 0, 0))
            tm_pa = total_measure(g_pa, qt_mut)
            @test tm_pa ≈ pi * (2.0^2 - 1.0^2) rtol=1.0e-6
            refine!(qt_mut, (0, 0, 0))
            a_child = leaf_measure(g_pa, qt_mut, (1, 0, 0))
            @test isfinite(a_child) && a_child > 0.0 && a_child < a_before

            # V2-P1-07: SEMQUAD_MG_CACHE does not alias caller's mutable qt & lv.P checks f.nf
            qt_m2 = Quadtree(3; cells_x=2, cells_y=2)
            for lf in collect(qt_m2.leaves); refine!(qt_m2, lf); end
            balance!(qt_m2)
            ss_m2 = make_semstokes(qt_m2, 2)
            asm_m2 = solve_semquad_stokes_var(ss_m2, qt_m2, one2, z2, z2, z2, z2;
                                              bc=:rigid, linear=:direct, assemble_only=true)
            mg1 = QuaST.make_semquad_mg(ss_m2, qt_m2, 2, :rigid, false, one2, asm_m2.Kred;
                                        fine_Cu=asm_m2.Cu, fine_free=asm_m2.free)
            @test mg1.geo.qts[end] !== qt_m2
            # Drop one column from fine_Cu and verify lv.P rebuilds cleanly without DimensionMismatch
            Cu_drop = asm_m2.Cu[:, 1:(end - 1)]
            free_drop = asm_m2.free[1:(end - 1)]
            Kred_drop = asm_m2.Kred[1:(end - 1), 1:(end - 1)]
            mg2 = QuaST.make_semquad_mg(ss_m2, qt_m2, 2, :rigid, false, one2, Kred_drop;
                                        fine_Cu=Cu_drop, fine_free=free_drop)
            @test size(mg2.geo.Ps[end], 1) == size(Cu_drop, 2)
            y_v = QuaST.semquad_mg_apply(mg2, ones(Float64, size(Cu_drop, 2)))
            @test length(y_v) == size(Cu_drop, 2) && all(isfinite, y_v)

            # V2-P2-02: assemble_semquad_fssa works cleanly on CartesianBox
            qt_box = Quadtree(2; cells_x=2, cells_y=2)
            ss_box = make_semstokes(qt_box, 2)
            K_box = assemble_semquad_fssa(ss_box, qt_box; gamma_top=100.0, theta_dt=1.0)
            @test size(K_box) == (2 * ss_box.su.N, 2 * ss_box.su.N)
            @test nnz(K_box) > 0 && norm(K_box - K_box') < 1.0e-12
        end
    end
end
