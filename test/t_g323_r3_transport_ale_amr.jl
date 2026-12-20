# Campaign R, Stage R3 (G323): ALE & dynamic AMR high-order transport
# conservation, PIC empty-leaf / rising-FS / history preservation, p=3..4
# hanging-node C^0+bounds conformity, multi-level DG coarsening & GL limiter,
# initial_refine field transfer, two-phase :skew/:conservative & substep BDF2,
# exact curved entrainment & AMR area-weighted melting, and thermal EV ALE.

using Test
using LinearAlgebra
using QuaST

@testset "G323 Campaign R Stage R3: ALE & AMR transport conservation" begin
    # -----------------------------------------------------------------------
    # (a) P0-08: CG & DG ALE exact discrete GCL + mass conservation
    # -----------------------------------------------------------------------
    @testset "G323 (a) P0-08 CG & DG ALE GCL and mass conservation" begin
        # 1. CG solvers on FreeSurfaceBox with vertical mesh velocity uz_mesh != 0
        #    under :skew and :conservative advection: constant field stays constant
        #    to machine precision (< 1e-13).
        qt_fs = Quadtree(2; Lx=1.0, cells_x=4, cells_y=4)
        refine!(qt_fs, (0, 1, 2))
        balance!(qt_fs)
        g_fs = FreeSurfaceBox(; Lx=1.0, nx=17,
                              top_fun=x -> 0.04 * cos(2 * pi * x))
        sq_fs = make_semquad(qt_fs, 2; geom=g_fs)
        N_fs = sq_fs.N
        ux_zero = zeros(Float64, N_fs)
        uz_zero = zeros(Float64, N_fs)
        # Non-divergence-free mesh velocity w_z = 0.5 * y, w_x = 0.0
        uz_mesh = [0.5 * y for (_, y) in sq_fs.coords]
        ux_mesh = zeros(Float64, N_fs)
        dt_gcl = 5.0e-3

        for adv in (:galerkin, :skew, :conservative)
            # Energy with insulating/flux-0 walls and constant total T = Tbar + theta = 0.7
            pr_gcl = Params(; Ra=0.0, H=0.0, eta_law=:const,
                            top_thermal=:flux, bot_thermal=:flux,
                            qwall_top=0.0, qwall_bot=0.0,
                            Twall_top=0.0, Twall_bot=1.0)
            th0 = [0.7 - semquad_base_T(pr_gcl, g_fs, x, y) for (x, y) in sq_fs.coords]
            th1 = solve_semquad_energy(sq_fs, qt_fs, pr_gcl, th0, th0,
                                       ux_zero, uz_zero, dt_gcl, dt_gcl, true;
                                       advection=adv, ux_mesh=ux_mesh, uz_mesh=uz_mesh)
            @test maximum(abs.(th1 .- th0)) < 1.0e-13

            # Composition EV
            c0 = fill(0.65, N_fs)
            c1 = solve_semquad_composition_ev(sq_fs, qt_fs, c0, c0,
                                              ux_zero, uz_zero, dt_gcl, dt_gcl, true;
                                              ev=0.0, kappa=0.0, advection=adv,
                                              clamp_bounds=nothing,
                                              ux_mesh=ux_mesh, uz_mesh=uz_mesh)
            @test maximum(abs.(c1 .- 0.65)) < 1.0e-13

            # Eulerian Maxwell stress advection (CN, BE, BDF2)
            t0 = fill(0.4, N_fs)
            tx1, ty1, txy1 = solve_semquad_maxwell_advect(
                sq_fs, qt_fs, t0, t0, t0, ux_zero, uz_zero, dt_gcl;
                scheme=:cn, ev=0.0, kappa=0.0, advection=adv,
                ux_mesh=ux_mesh, uz_mesh=uz_mesh)
            @test maximum(abs.(tx1 .- 0.4)) < 1.0e-13
            @test maximum(abs.(ty1 .- 0.4)) < 1.0e-13
            @test maximum(abs.(txy1 .- 0.4)) < 1.0e-13

            # Grain-size transport (pure advection, grain_k=0, grain_recryst=0)
            pr_gr = Params(; Ra=0.0, eta_law=:const, grain_m=0.0,
                           grain_k=0.0, grain_recryst=0.0)
            d0 = fill(1.5, N_fs)
            d1 = solve_semquad_grain_size(sq_fs, qt_fs, pr_gr, d0, d0,
                                          zeros(N_fs), ux_zero, uz_zero,
                                          dt_gcl, dt_gcl, true;
                                          ev=0.0, kappa=0.0, advection=adv,
                                          adv_scheme=:cn,
                                          ux_mesh=ux_mesh, uz_mesh=uz_mesh)
            @test maximum(abs.(d1 .- 1.5)) < 1.0e-13

            # Two-phase porosity & volatile transport (p_c=0, gamma=0)
            phi0 = fill(0.12, N_fs)
            phi1 = solve_semquad_porosity_step(
                sq_fs, qt_fs, phi0, phi0, ux_zero, uz_zero, zeros(N_fs),
                dt_gcl, dt_gcl, true;
                scheme=:cn, ev=0.0, kappa=0.0, advection=adv,
                clamp_bounds=nothing, ux_mesh=ux_mesh, uz_mesh=uz_mesh)
            @test maximum(abs.(phi1 .- 0.12)) < 1.0e-13

            X0 = fill(0.05, N_fs)
            X1 = solve_semquad_volatile_step(
                sq_fs, qt_fs, X0, X0, phi0, ux_zero, uz_zero, ux_zero, uz_zero,
                dt_gcl, dt_gcl, true;
                D_part=0.01, scheme=:cn, ev=0.0, kappa=0.0, advection=adv,
                ux_mesh=ux_mesh, uz_mesh=uz_mesh)
            @test maximum(abs.(X1 .- 0.05)) < 1.0e-13
        end

        # 2. DG ALE exact-GCL & global mass conservation on FreeSurfaceBox (with AMR)
        #    and FreeSurfaceAnnulus (curved moving mesh).
        dt_dg = 0.05
        # 2a. Exact machine-precision GCL (< 1e-13) on moving AMR FreeSurfaceBox
        #     with polynomial top surface (nx=5 -> exact GL integration across mortar)
        #     and stationary incompressible fluid u = 0 (div u = 0).
        g_poly0 = FreeSurfaceBox(; Lx=1.0, nx=5, top_fun=x -> 0.04 * (x - 0.5)^2)
        g_poly1 = FreeSurfaceBox(; Lx=1.0, nx=5, top_fun=x -> 0.09 * (x - 0.5)^2 + 0.02)
        sq_poly0 = make_semquad(qt_fs, 2; geom=g_poly0)
        sq_poly1 = make_semquad(qt_fs, 2; geom=g_poly1)
        for lim in (false, true)
            dg_p = init_dg_field(sq_poly0, (x, y) -> 0.73; bounds=(0.0, 1.0))
            advance_dg_field!(dg_p, sq_poly0, qt_fs, zeros(N_fs), zeros(N_fs), dt_dg;
                              limit=lim, closed_walls=false,
                              inflow_fun=(x, y) -> 0.73, sq_new=sq_poly1)
            @test maximum(abs.(dg_p.vals .- 0.73)) < 1.0e-13
        end

        # 2b. Spline FreeSurfaceBox (nx=17) with 2:1 AMR: exact global mass
        #     conservation (< 1e-13) under combined mesh deformation + interior vortex,
        #     and high-order GCL accuracy (< 1e-4) across spline-knot mortar faces.
        g_fs_new = FreeSurfaceBox(; Lx=1.0, nx=17,
                                  top_fun=x -> 0.09 * cos(2 * pi * x) + 0.03 * sin(pi * x))
        sq_fs_new = make_semquad(qt_fs, 2; geom=g_fs_new)
        ux_mv = [(sq_fs_new.coords[i][1] - sq_fs.coords[i][1]) / dt_dg for i in 1:N_fs]
        uz_mv = [(sq_fs_new.coords[i][2] - sq_fs.coords[i][2]) / dt_dg for i in 1:N_fs]
        ux_vort = copy(ux_mv)
        uz_vort = copy(uz_mv)
        for i in 1:N_fs
            x, y = sq_fs.coords[i]
            h = height(g_fs, x, y)
            ux_vort[i] += 0.2 * sinpi(x)^2 * sin(2 * pi * h)
            uz_vort[i] -= 0.2 * sin(2 * pi * x) * sinpi(h)^2
        end

        for lim in (false, true)
            dg_c = init_dg_field(sq_fs, (x, y) -> 0.73; bounds=(0.0, 1.0))
            advance_dg_field!(dg_c, sq_fs, qt_fs, zeros(N_fs), zeros(N_fs), dt_dg;
                              limit=lim, closed_walls=false,
                              inflow_fun=(x, y) -> 0.73, sq_new=sq_fs_new)
            @test maximum(abs.(dg_c.vals .- 0.73)) < 1.0e-4

            dg_v = init_dg_field(sq_fs, (x, y) -> 0.5 + 0.3 * sinpi(x) * cospi(y);
                                 bounds=(0.0, 1.0))
            m0 = dg_mass(dg_v, sq_fs)
            advance_dg_field!(dg_v, sq_fs, qt_fs, ux_vort, uz_vort, dt_dg;
                              limit=lim, closed_walls=true, sq_new=sq_fs_new)
            m1 = dg_mass(dg_v, sq_fs_new)
            @test abs(m1 - m0) / m0 < 1.0e-13
        end

        # 2c. FreeSurfaceAnnulus wedge ALE DG GCL + exact global mass conservation
        qt_fa = Quadtree(1; cells_x=2, cells_y=3)
        refine!(qt_fa, (0, 0, 1))
        balance!(qt_fa)
        g_fa0 = FreeSurfaceAnnulus(; R0=1.22, R1=2.22, Phi=pi / 2, nphi=17,
                                   seam=:wall,
                                   top_fun=phi -> 0.02 * cos(2 * phi))
        g_fa1 = FreeSurfaceAnnulus(; R0=1.22, R1=2.22, Phi=pi / 2, nphi=17,
                                   seam=:wall,
                                   top_fun=phi -> 0.06 * cos(2 * phi) + 0.02)
        sq_fa0 = make_semquad(qt_fa, 2; geom=g_fa0)
        sq_fa1 = make_semquad(qt_fa, 2; geom=g_fa1)
        ux_fa = [(sq_fa1.coords[i][1] - sq_fa0.coords[i][1]) / dt_dg for i in 1:sq_fa0.N]
        uz_fa = [(sq_fa1.coords[i][2] - sq_fa0.coords[i][2]) / dt_dg for i in 1:sq_fa0.N]
        dg_fa = init_dg_field(sq_fa0, (x, y) -> 0.61; bounds=(0.0, 1.0))
        advance_dg_field!(dg_fa, sq_fa0, qt_fa, zeros(sq_fa0.N), zeros(sq_fa0.N), dt_dg;
                          limit=true, closed_walls=false,
                          inflow_fun=(x, y) -> 0.61, sq_new=sq_fa1)
        @test maximum(abs.(dg_fa.vals .- 0.61)) < 1.0e-6

        dg_fa_nc = init_dg_field(sq_fa0, (x, y) -> 0.4 + 0.25 * (hypot(x, y) - 1.22);
                                 bounds=(0.0, 1.0))
        m0_fa = dg_mass(dg_fa_nc, sq_fa0)
        advance_dg_field!(dg_fa_nc, sq_fa0, qt_fa, ux_fa, uz_fa, dt_dg;
                          limit=true, closed_walls=true, sq_new=sq_fa1)
        m1_fa = dg_mass(dg_fa_nc, sq_fa1)
        @test abs(m1_fa - m0_fa) / m0_fa < 1.0e-13

        # 2d. End-to-end driver run on FreeSurfaceBox with DGField (exact global mass
        #     conservation + constant preservation under active ALE surface motion)
        qt_dr = Quadtree(0; Lx=1.0, cells_x=4, cells_y=4)
        g_dr = FreeSurfaceBox(; Lx=1.0, nx=17, top_fun=x -> 0.02 * cos(2 * pi * x))
        sq_dr = make_semquad(qt_dr, 2; geom=g_dr)
        pr_dr = Params(; Ra=1.0e3, eta_law=:const,
                       wall_bc=(:free, :free, :free, :open))
        th_dr = [0.05 * sinpi(height(g_dr, x, y)) * cospi(x) for (x, y) in sq_dr.coords]
        dg_dr_c = init_dg_field(sq_dr, (x, y) -> 0.5; bounds=(0.0, 1.0))
        dg_dr_v = init_dg_field(sq_dr, (x, y) -> 0.5 + 0.25 * cospi(x) * sinpi(height(g_dr, x, y));
                                bounds=(0.0, 1.0))
        m_dr_v0 = dg_mass(dg_dr_v, sq_dr)
        res_dr = run_semquad_simulation(
            qt_dr, pr_dr, th_dr; geom=g_dr, pressure=:discontinuous,
            dt0=1.0e-4, maxsteps=3, tstop=1.0,
            fs_top=true, fs_gamma_top=1.0e3, fs_theta=1.0,
            dg_fields=[dg_dr_c, dg_dr_v], linear=:direct)
        @test maximum(abs.(res_dr.dg_fields[1].vals .- 0.5)) < 1.0e-3
        m_dr_v1 = dg_mass(res_dr.dg_fields[2], res_dr.ss.su)
        @test abs(m_dr_v1 - m_dr_v0) / m_dr_v0 < 1.0e-12
    end

    # -----------------------------------------------------------------------
    # (b) P1-08: PIC empty-leaf BFS fill, nearest-clone history, rising ALE
    # -----------------------------------------------------------------------
    @testset "G323 (b) P1-08 PIC empty leaves, history clone, rising ALE" begin
        qt = Quadtree(2; Lx=1.0, cells_x=4, cells_y=4)
        refine!(qt, (0, 0, 1))
        balance!(qt)
        sq = make_semquad(qt, 2)
        # Left half C = 1.0, right half C = 0.0
        sw = init_tracers(sq, (x, y) -> x < 0.5 ? 1.0 : 0.0; per_leaf=12)
        # Attach binary-consistent history fields on the left half
        np0 = length(sw)
        sw.chi = [sw.x[k] < 0.5 ? 0.8 : 0.0 for k in 1:np0]
        sw.txx = [sw.x[k] < 0.5 ? 3.5 : -2.0 for k in 1:np0]
        sw.tyy = [sw.x[k] < 0.5 ? -3.5 : 2.0 for k in 1:np0]
        sw.txy = [sw.x[k] < 0.5 ? 1.2 : 0.0 for k in 1:np0]

        # Delete ALL particles from a fine leaf strictly inside the C = 1.0 region
        target_lf = (1, 0, 2)
        @test target_lf in Set(sq.leaves)
        keep = [k for k in 1:np0 if sw.leaf[k] != target_lf]
        sw_gap = TracerSwarm(sw.x[keep], sw.y[keep], sw.C[:, keep],
                             sw.leaf[keep], copy(sw.names),
                             sw.chi[keep], sw.txx[keep], sw.tyy[keep], sw.txy[keep])

        # Local BFS fill recovers 1.0 (NOT global mean ~0.5) on target_lf nodes
        for meth in (:lumped, :cell_average), nt in (1, 2)
            cf = project_tracers_to_semquad(sw_gap, sq, qt; method=meth, nthreads=nt)
            tids = sq.elem[target_lf]
            @test minimum(cf[tids]) > 1.0 - 1.0e-12
            @test maximum(cf[tids]) <= 1.0 + 1.0e-14
        end

        # control_tracer_population! clones nearest surviving particle in the
        # empty leaf -> preserves exact binary C=1.0 and history fields (chi, txx...)
        sw_pop = copy(sw_gap)
        control_tracer_population!(sw_pop, sq; min_per_leaf=4, max_per_leaf=0, seed=7)
        in_tgt = [k for k in eachindex(sw_pop.x) if sw_pop.leaf[k] == target_lf]
        @test length(in_tgt) >= 4
        @test all(k -> sw_pop.C[1, k] == 1.0, in_tgt)
        @test all(k -> sw_pop.chi[k] == 0.8, in_tgt)
        @test all(k -> sw_pop.txx[k] == 3.5 && sw_pop.tyy[k] == -3.5 && sw_pop.txy[k] == 1.2, in_tgt)

        # Rising ALE free surface: clamp_geom lets tracer follow rising surface > 1.0
        qt_r = Quadtree(0; Lx=1.0, cells_x=4, cells_y=4)
        g_r0 = FreeSurfaceBox(; Lx=1.0, nx=17)
        g_r1 = FreeSurfaceBox(; Lx=1.0, nx=17, top_fun=x -> 0.05)
        sq_r0 = make_semquad(qt_r, 2; geom=g_r0)
        sw_r = TracerSwarm([0.5], [0.995], fill(1.0, 1, 1), [(0, 2, 3)], ["C1"])
        relocate_tracers!(sw_r, sq_r0)
        advect_tracers!(sw_r, sq_r0, zeros(sq_r0.N), fill(1.0, sq_r0.N), 0.04;
                        scheme=:rk2, clamp_geom=g_r1)
        @test sw_r.y[1] > 1.03  # rose cleanly past old top y = 1.0!
    end

    # -----------------------------------------------------------------------
    # (c) P1-09: High-order p=3,4 hanging-node C^0 + bounds & deta_C clamping
    # -----------------------------------------------------------------------
    @testset "G323 (c) P1-09 p=3,4 hanging-node C^0 + bounds and deta_C clamp" begin
        qt = Quadtree(2; Lx=1.0, cells_x=2, cells_y=2)
        refine!(qt, (0, 0, 0))
        balance!(qt)
        for p in (3, 4)
            sq = make_semquad(qt, p)
            cons = semquad_constraints(sq, qt)
            @test !isempty(cons)

            # PIC binary step across the coarse-fine interface
            sw = init_tracers(sq, (x, y) -> y < 0.35 ? 1.0 : 0.0; per_leaf=36)
            for meth in (:lumped, :cell_average)
                cf = project_tracers_to_semquad(sw, sq, qt; method=meth,
                                                clamp_bounds=(0.0, 1.0))
                @test minimum(cf) >= -1.0e-14
                @test maximum(cf) <= 1.0 + 1.0e-14
                max_c0 = maximum(
                    abs(cf[sl] - sum(ws[j] * cf[ms[j]] for j in eachindex(ms)))
                    for (sl, (ms, ws)) in cons)
                @test max_c0 < 1.0e-13
            end

            # DG binary step projection via dg_to_semquad
            dg = init_dg_field(sq, (x, y) -> y < 0.35 ? 1.0 : 0.0;
                               bounds=(0.0, 1.0), project=true)
            cdg = dg_to_semquad(dg, sq, qt; clamp_bounds=(0.0, 1.0))
            @test minimum(cdg) >= -1.0e-14
            @test maximum(cdg) <= 1.0 + 1.0e-14
            max_c0_dg = maximum(
                abs(cdg[sl] - sum(ws[j] * cdg[ms[j]] for j in eachindex(ms)))
                for (sl, (ms, ws)) in cons)
            @test max_c0_dg < 1.0e-13
        end

        # Driver eta_min/eta_max clamping under deta_C with p=3 AMR (Picard & Newton)
        qt_e = Quadtree(2; Lx=1.0, cells_x=2, cells_y=2)
        refine!(qt_e, (0, 0, 0))
        balance!(qt_e)
        sq_e = make_semquad(qt_e, 3)
        pr_e = Params(; Ra=1.0e3, eta_law=:expT, deta_T=10.0, deta_C=1.0e4,
                      eta_min=0.5, eta_max=50.0)
        th_e = [0.1 * sinpi(y) * cospi(x) for (x, y) in sq_e.coords]
        dg_e = init_dg_field(sq_e, (x, y) -> y < 0.4 ? 1.0 : 0.0; bounds=(0.0, 1.0))
        res_p = run_semquad_simulation(
            qt_e, pr_e, th_e; p=3, dt0=1.0e-4, maxsteps=1, tstop=1.0,
            dg_fields=dg_e, pic_mode=:picard, maxpic=10, pic_tol=1.0e-8,
            linear=:direct)
        res_n = run_semquad_simulation(
            qt_e, pr_e, th_e; p=3, dt0=1.0e-4, maxsteps=1, tstop=1.0,
            dg_fields=dg_e, pic_mode=:newton, maxpic=10, pic_tol=1.0e-8,
            linear=:direct)
        @test norm(res_p.theta .- res_n.theta) / max(norm(res_p.theta), 1.0e-30) < 1.0e-6
        @test norm(res_p.ux .- res_n.ux) / max(norm(res_p.ux), 1.0e-30) < 1.0e-6
    end

    # -----------------------------------------------------------------------
    # (d) P1-10: Multi-level DG coarsening (16 -> 1) & GL Zhang-Shu limiter
    # -----------------------------------------------------------------------
    @testset "G323 (d) P1-10 multi-level DG coarsening and GL limiter" begin
        # 1. Multi-level coarsening 16 -> 1 on CartesianBox (level 2 -> level 0)
        qt_f = Quadtree(2; Lx=1.0, cells_x=2, cells_y=2)
        refine!(qt_f, (0, 0, 0))
        for di in 0:1, dj in 0:1
            refine!(qt_f, (1, di, dj))
        end
        balance!(qt_f)
        qt_c = Quadtree(2; Lx=1.0, cells_x=2, cells_y=2) # all level 0 -> 16->1 on (0,0,0)!
        sq_f = make_semquad(qt_f, 2)
        sq_c = make_semquad(qt_c, 2)

        # Constant & linear polynomial exactness + global mass conservation
        dg_lin = init_dg_field(sq_f, (x, y) -> 0.2 + 0.3 * x + 0.4 * y; bounds=(0.0, 1.0))
        m_lin0 = dg_mass(dg_lin, sq_f)
        dg_lin_c = transfer_dg_field(dg_lin, sq_f, sq_c, qt_c; limit=false)
        @test abs(dg_mass(dg_lin_c, sq_c) - m_lin0) / m_lin0 < 1.0e-14
        dg_lin_exact = init_dg_field(sq_c, (x, y) -> 0.2 + 0.3 * x + 0.4 * y; bounds=(0.0, 1.0))
        @test maximum(abs.(dg_lin_c.vals .- dg_lin_exact.vals)) < 1.0e-13

        # Mapped PolarAnnulus 16 -> 1 coarsening
        g_ann = PolarAnnulus(1.22, 2.22, pi / 2; seam=:wall)
        sq_af = make_semquad(qt_f, 2; geom=g_ann)
        sq_ac = make_semquad(qt_c, 2; geom=g_ann)
        dg_ac0 = init_dg_field(sq_af, (x, y) -> 0.67; bounds=(0.0, 1.0))
        dg_ac1 = transfer_dg_field(dg_ac0, sq_af, sq_ac, qt_c; limit=false)
        @test maximum(abs.(dg_ac1.vals .- 0.67)) < 1.0e-14

        dg_av0 = init_dg_field(sq_af, (x, y) -> 0.5 + 0.3 * sin(x) * cos(y); bounds=(0.0, 1.0))
        m_av0 = dg_mass(dg_av0, sq_af)
        dg_av1 = transfer_dg_field(dg_av0, sq_af, sq_ac, qt_c; limit=true)
        @test abs(dg_mass(dg_av1, sq_ac) - m_av0) / m_av0 < 1.0e-14

        # 2. GL quadrature Zhang-Shu limiter catches interior/edge GL overshoot
        #    on p = 3 even when ALL GLL nodal values lie strictly in [0, 1].
        qt_gl = Quadtree(0; Lx=1.0, cells_x=2, cells_y=2)
        sq_gl = make_semquad(qt_gl, 3)
        dg_gl = init_dg_field(sq_gl, (x, y) -> 0.5; bounds=(0.0, 1.0))
        # Set symmetric peak GLL nodal values [0, 1, 1, 0] x [0, 1, 1, 0]: all 16
        # GLL nodes lie strictly in {0, 1}, yet the Q_3 polynomial peaks at 1.5625
        # at the element center and > 1.2 at interior GL points!
        n_gl = 4
        pat = (0.0, 1.0, 1.0, 0.0)
        for li in 1:size(dg_gl.vals, 2), j in 1:n_gl, i in 1:n_gl
            dg_gl.vals[(j - 1) * n_gl + i, li] = pat[i] * pat[j]
        end
        @test minimum(dg_gl.vals) >= 0.0 && maximum(dg_gl.vals) <= 1.0
        fd_gl = make_fedata(3, 2)
        tmp_gl = Matrix{Float64}(undef, fd_gl.nq, n_gl)
        # Verify overshoot actually exists before limiting (non-tautology!)
        mn_before, mx_before = QuaST._dg_leaf_extrema(dg_gl.vals, 1, n_gl, fd_gl.phi_v, tmp_gl)
        @test mn_before < -0.05 || mx_before > 1.05

        m_gl0 = dg_mass(dg_gl, sq_gl)
        dg_limit_bounds!(dg_gl, sq_gl; bounds=(0.0, 1.0), conserve_mass=true)
        m_gl1 = dg_mass(dg_gl, sq_gl)
        @test abs(m_gl1 - m_gl0) < 1.0e-14
        for li in 1:size(dg_gl.vals, 2)
            mn_a, mx_a = QuaST._dg_leaf_extrema(dg_gl.vals, li, n_gl, fd_gl.phi_v, tmp_gl)
            @test mn_a >= -1.0e-13
            @test mx_a <= 1.0 + 1.0e-13
        end
    end

    # -----------------------------------------------------------------------
    # (e) P1-11: initial_refine=2 with DG, EV, grain_size, porosity0/volatile0
    # -----------------------------------------------------------------------
    @testset "G323 (e) P1-11 initial_refine=2 field transfer" begin
        pr_ir = Params(; Ra=1.0e3, eta_law=:expT, deta_T=10.0)
        th_fun = (x, y) -> 0.1 * sinpi(y) * cospi(x)

        # 1. dg_fields + composite indicator
        qt1 = Quadtree(3; Lx=1.0, cells_x=2, cells_y=2)
        sq1 = make_semquad(qt1, 2)
        th1 = [th_fun(x, y) for (x, y) in sq1.coords]
        dg1 = init_dg_field(sq1, (x, y) -> y < 0.4 ? 1.0 : 0.0; bounds=(0.0, 1.0))
        m1_0 = dg_mass(dg1, sq1)
        res1 = run_semquad_simulation(
            qt1, pr_ir, th1; initial_refine=2, theta_ic=th_fun,
            amr_indicator=:composite, amr_weights=(theta=1.0, composition=1.0),
            dg_fields=dg1, dt0=1.0e-4, maxsteps=2, tstop=1.0, linear=:direct)
        @test length(res1.qt.leaves) > 4
        @test length(res1.dg_fields[1].leaves) == length(res1.qt.leaves)
        @test abs(dg_mass(res1.dg_fields[1], res1.ss.su) - m1_0) / m1_0 < 1.0e-12

        # 2. comp_ev_fields + grain_d0_field
        qt2 = Quadtree(3; Lx=1.0, cells_x=2, cells_y=2)
        sq2 = make_semquad(qt2, 2)
        th2 = [th_fun(x, y) for (x, y) in sq2.coords]
        cev2 = [[y < 0.5 ? 1.0 : 0.0 for (_, y) in sq2.coords]]
        gd2 = [1.0 + 0.2 * y for (_, y) in sq2.coords]
        pr_g = Params(; Ra=1.0e3, eta_law=:expT, deta_T=10.0,
                      grain_m=1.0, grain_k=1.0e-2, grain_recryst=1.0e-2)
        res2 = run_semquad_simulation(
            qt2, pr_g, th2; initial_refine=2, theta_ic=th_fun,
            amr_indicator=:composite, amr_weights=(theta=1.0, composition=1.0),
            comp_ev_fields=cev2, grain_d0_field=gd2,
            dt0=1.0e-4, maxsteps=2, tstop=1.0, linear=:direct)
        @test length(res2.comp[1]) == res2.ss.su.N
        @test length(res2.grain_size) == res2.ss.su.N
        @test all(isfinite, res2.comp[1]) && all(isfinite, res2.grain_size)

        # 3. TwoPhaseModel with porosity0 & volatile0
        qt3 = Quadtree(3; Lx=1.0, cells_x=2, cells_y=2)
        sq3 = make_semquad(qt3, 2)
        th3 = [th_fun(x, y) for (x, y) in sq3.coords]
        phi3 = fill(0.05, sq3.N)
        vol3 = fill(0.01, sq3.N)
        tp3 = TwoPhaseModel(; mode=:split, k0=1.0e-4, eta_f=1.0e-2, eta_s=1.0)
        res3 = run_semquad_simulation(
            qt3, pr_ir, th3; initial_refine=2, theta_ic=th_fun,
            two_phase=tp3, porosity0=phi3, volatile0=vol3,
            dt0=1.0e-4, maxsteps=2, tstop=1.0, linear=:direct)
        @test length(res3.porosity) == res3.ss.su.N
        @test length(res3.volatile) == res3.ss.su.N
        @test all(isfinite, res3.porosity) && all(isfinite, res3.volatile)
    end

    # -----------------------------------------------------------------------
    # (f) P1-12: Two-phase :skew/:conservative compaction & substep BDF2
    # -----------------------------------------------------------------------
    @testset "G323 (f) P1-12 two-phase compaction forms & substep BDF2" begin
        qt = Quadtree(0; Lx=1.0, cells_x=4, cells_y=4)
        sq = make_semquad(qt, 2)
        N = sq.N
        # Test exact PDE: dphi/dt + div(phi * u_s) = (1 - phi) * div(u_s) = -(1 - phi) * p_c / xi
        # With linear divergent velocity u_s = (alpha * x, 0) (div u_s = alpha = 0.2),
        # p_c = -xi * alpha = -0.2 (xi = 1), and spatially uniform phi = phi0 = 0.25:
        #   div(phi * u_s) = phi0 * alpha  AND  (1 - phi0) * div(u_s) = (1 - phi0) * alpha
        #   => dphi/dt = (1 - 2 * phi0) * alpha  Wait: check the continuity equation!
        # Mass balance: dphi/dt + div(phi u_s) = -(1 - phi) p_c / xi = +(1 - phi) div(u_s)
        #   => dphi/dt + u_s . grad(phi) = (1 - 2*phi) div(u_s)? NO!
        #   dphi/dt + div(phi u_s) = dphi/dt + u_s . grad(phi) + phi div(u_s) = (1 - phi) div(u_s)
        #   => dphi/dt + u_s . grad(phi) = (1 - 2*phi) div(u_s)? Wait: for constant phi,
        #   dphi/dt = (1 - 2*phi) div(u_s) is only when rhs is -(1-phi) p_c/xi = +(1-phi) div(u_s)!
        # Let's check: with u_s = 0, p_c = -0.2, xi = 1.0, phi0 = 0.25 ->
        #   dphi/dt = -(1 - phi) * p_c / xi = +0.2 * (1 - phi).
        # With u_s = (0.2*x, 0) (non-zero div u_s = 0.2), p_c = -0.2 (so -p_c/xi = 0.2),
        #   conservative form integrates by parts: -int (grad v . u_s) phi + boundary flux,
        #   so ALL three forms (:galerkin, :skew, :conservative) MUST agree on a smooth
        #   interior/zero-boundary flow u_s = (0.2*sin(pi*x)*sin(pi*y), 0)!
        ux_s = [0.2 * sinpi(x) * sinpi(y) for (x, y) in sq.coords]
        uz_s = zeros(Float64, N)
        # Exact div(u_s) = 0.2 * pi * cos(pi*x) * sin(pi*y), set p_c = -xi * div(u_s)
        pc_s = [-0.2 * pi * cospi(x) * sinpi(y) for (x, y) in sq.coords]
        phi0 = fill(0.25, N)
        dt = 1.0e-3
        xi_one = (phi, x, y) -> 1.0
        phi_gal = solve_semquad_porosity_step(
            sq, qt, phi0, phi0, ux_s, uz_s, pc_s, dt, dt, true;
            eta_s=1.0, xi_fun=xi_one, phi_min=1.0e-6, scheme=:be,
            ev=0.0, kappa=0.0, advection=:galerkin, clamp_bounds=nothing)
        phi_skw = solve_semquad_porosity_step(
            sq, qt, phi0, phi0, ux_s, uz_s, pc_s, dt, dt, true;
            eta_s=1.0, xi_fun=xi_one, phi_min=1.0e-6, scheme=:be,
            ev=0.0, kappa=0.0, advection=:skew, clamp_bounds=nothing)
        phi_con = solve_semquad_porosity_step(
            sq, qt, phi0, phi0, ux_s, uz_s, pc_s, dt, dt, true;
            eta_s=1.0, xi_fun=xi_one, phi_min=1.0e-6, scheme=:be,
            ev=0.0, kappa=0.0, advection=:conservative, clamp_bounds=nothing)
        # All three advection forms represent the EXACT SAME continuous PDE
        # dphi/dt + div(phi u_s) = -p_c / xi  <=>  dphi/dt + u_s.grad(phi) = -(1-phi)*p_c/xi
        # whenever div(u_s) = -p_c / xi and u_s = 0 on boundary!
        d_gal = norm(phi_gal .- phi0)
        @test d_gal > 1.0e-4  # non-trivial update
        @test norm(phi_skw .- phi_gal) / d_gal < 2.0e-2
        @test norm(phi_con .- phi_gal) / d_gal < 2.0e-2

        # Substep BDF2 exactness with variable dt != dt_prev (linear-in-t solution)
        qt_b = Quadtree(0; Lx=1.0, cells_x=2, cells_y=2)
        sq_b = make_semquad(qt_b, 2)
        rate = 2.0
        pr_b = Params(; Ra=0.0, eta_law=:const)
        tp_b = TwoPhaseModel(; mode=:split, k0=1.0e-4, eta_f=1.0e-2, eta_s=1.0,
                             gamma_fun=(x, y) -> rate,
                             porosity_scheme=:bdf2, porosity_ev=0.0,
                             porosity_clamp=nothing, substeps=4)
        res_b = run_semquad_simulation(
            qt_b, pr_b, zeros(sq_b.N); two_phase=tp_b,
            porosity0=fill(0.1, sq_b.N), dt0=0.01, maxsteps=4, tstop=1.0,
            linear=:direct)
        @test maximum(abs.(res_b.porosity .- (0.1 + rate * res_b.t))) < 1.0e-12
    end

    # -----------------------------------------------------------------------
    # (g) P1-13: Curved entrainment (PolarAnnulus & AxisymmetricShell) & AMR melt
    # -----------------------------------------------------------------------
    @testset "G323 (g) P1-13 curved entrainment and AMR area-weighted melting" begin
        # 1. PolarAnnulus exact layer area
        g_ann = PolarAnnulus(1.22, 2.22, pi / 2; seam=:wall)
        qt_a = Quadtree(0; cells_x=5, cells_y=4)
        sq_a = make_semquad(qt_a, 2; geom=g_ann)
        h_cut = 0.2
        c_above_a = [height(g_ann, x, y) >= h_cut - 1.0e-12 ? 1.0 : 0.0 for (x, y) in sq_a.coords]
        ent_a = semquad_entrainment(sq_a, qt_a, c_above_a; y_above=h_cut, layer_height=h_cut)
        v_above_a = 0.5 * g_ann.Φ * (g_ann.R1^2 - (g_ann.R0 + h_cut)^2)
        v_layer_a = 0.5 * g_ann.Φ * ((g_ann.R0 + h_cut)^2 - g_ann.R0^2)
        @test abs(ent_a - v_above_a / v_layer_a) < 1.0e-10

        # 2. AxisymmetricShell exact 3-D spherical shell volume
        g_sh = AxisymmetricShell(1.22, 2.22; phi_min=-pi / 2, phi_max=pi / 2)
        qt_s = Quadtree(0; cells_x=5, cells_y=6)
        sq_s = make_semquad(qt_s, 2; geom=g_sh)
        c_above_s = [height(g_sh, x, y) >= h_cut - 1.0e-12 ? 1.0 : 0.0 for (x, y) in sq_s.coords]
        ent_s = semquad_entrainment(sq_s, qt_s, c_above_s; y_above=h_cut, layer_height=h_cut)
        v_above_s = (4.0 * pi / 3.0) * (g_sh.R1^3 - (g_sh.R0 + h_cut)^3)
        v_layer_s = (4.0 * pi / 3.0) * ((g_sh.R0 + h_cut)^3 - g_sh.R0^3)
        @test abs(ent_s - v_above_s / v_layer_s) < 1.0e-9

        # 3. AMR area-weighted melting extraction (_w5_commit_melting!)
        qt_m = Quadtree(1; Lx=1.0, cells_x=2, cells_y=2)
        refine!(qt_m, (0, 0, 0))  # 4 fine leaves (total area 1/4) + 3 coarse leaves (area 3/4)
        balance!(qt_m)
        sq_m = make_semquad(qt_m, 2)
        sw_m = init_tracers(sq_m, (x, y) -> (0.0, 0.0);
                            per_leaf=16, nfields=2, names=["depletion", "porosity"])
        # Only particles inside the 4 fine leaves (x < 0.5, y < 0.5, area 0.25) melt to F_eq = 0.2
        F_eq = [sw_m.leaf[k][1] == 1 ? 0.2 : 0.0 for k in eachindex(sw_m.x)]
        mm_m = KatzMeltingModel(; phi_max=0.0)
        dF_gen_w, dF_ext_w = QuaST._w5_commit_melting!(sw_m, sq_m, F_eq, mm_m, 1, 2)
        # Unweighted particle average would be 0.2 * (4*16)/(7*16) = 0.1143;
        # true area-weighted extraction MUST be 0.2 * 0.25 = 0.05!
        @test abs(dF_gen_w - 0.05) < 1.0e-14
        @test abs(dF_ext_w - 0.05) < 1.0e-14
    end

    # -----------------------------------------------------------------------
    # (h) P2-08: Thermal EV ALE relative velocity & weak_base effective k
    # -----------------------------------------------------------------------
    @testset "G323 (h) P2-08 thermal EV ALE velocity and weak_base k_eff" begin
        # 1. EV uses ALE-relative velocity (u - w): when u == w and T is linear
        #    in x/y with zero time residual, nu_ev MUST vanish (< 1e-14).
        qt = Quadtree(0; Lx=1.0, cells_x=4, cells_y=4)
        g_fs = FreeSurfaceBox(; Lx=1.0, nx=17)
        sq = make_semquad(qt, 2; geom=g_fs)
        pr_ev = Params(; Ra=0.0, H=0.0, eta_law=:const,
                       top_thermal=:flux, bot_thermal=:flux,
                       qwall_top=0.0, qwall_bot=0.0,
                       Twall_top=0.0, Twall_bot=0.0)
        th_lin = [0.2 + 0.5 * y for (_, y) in sq.coords]
        ux_s = zeros(Float64, sq.N)
        uz_s = fill(10.0, sq.N)
        ev_out = zeros(Float64, length(qt.leaves))
        solve_semquad_energy(sq, qt, pr_ev, th_lin, th_lin,
                             ux_s, uz_s, 1.0e-3, 1.0e-3, true;
                             ev=0.5, ev_out=ev_out,
                             ux_mesh=ux_s, uz_mesh=uz_s)
        @test maximum(ev_out) < 1.0e-14

        # 2. weak_base RHS includes nu_ev in k_eff = k_q + nu_ev:
        #    on CartesianBox (var_k) and PolarAnnulus, a spatially uniform total
        #    temperature T = T_bar + theta == 1.0 with insulating/flux-0 walls
        #    and H = 0 must remain strictly constant even with strong ev > 0!
        qt_b = Quadtree(0; Lx=1.0, cells_x=4, cells_y=4)
        sq_b = make_semquad(qt_b, 2)
        pr_vk = Params(; Ra=0.0, H=0.0, eta_law=:const,
                       k_fun=(x, y) -> 1.0 + 0.5 * y,
                       top_thermal=:flux, bot_thermal=:flux,
                       qwall_top=0.0, qwall_bot=0.0,
                       Twall_top=0.0, Twall_bot=1.0)
        # T_bar(y) = 1 - y -> theta = y gives T_total = 1.0 everywhere!
        th_const_T = [y for (_, y) in sq_b.coords]
        # Give non-zero velocity & distinct th_prev so nu_ev > 0 is actually active!
        th_prev_pert = [y + 0.1 * sinpi(x) * sinpi(y) for (x, y) in sq_b.coords]
        ux_b = [sinpi(x) * cospi(y) for (x, y) in sq_b.coords]
        uz_b = [-cospi(x) * sinpi(y) for (x, y) in sq_b.coords]
        ev_b = zeros(Float64, length(qt_b.leaves))
        th_new_b = solve_semquad_energy(sq_b, qt_b, pr_vk, th_const_T, th_prev_pert,
                                        ux_b, uz_b, 1.0e-2, 1.0e-2, true;
                                        ev=1.0, ev_out=ev_b)
        @test maximum(ev_b) > 1.0e-4  # non-tautology: EV is genuinely active!
        # Since T = T_bar + theta = 1.0 everywhere, grad(T) = 0 => (k + nu_ev) grad(T) = 0!
        @test maximum(abs.(th_new_b .- th_const_T)) < 1.0e-12

        # Same check on FreeSurfaceBox (mapped weak_base branch, exact Q_2 Tbar)
        g_mfs = FreeSurfaceBox(; Lx=1.0, nx=17, top_fun=x -> 0.03 * cos(2 * pi * x))
        qt_p = Quadtree(0; Lx=1.0, cells_x=4, cells_y=4)
        sq_p = make_semquad(qt_p, 2; geom=g_mfs)
        pr_p = Params(; Ra=0.0, H=0.0, eta_law=:const,
                      k_fun=(x, y) -> 1.0 + 0.5 * height(g_mfs, x, y),
                      top_thermal=:flux, bot_thermal=:flux,
                      qwall_top=0.0, qwall_bot=0.0,
                      Twall_top=0.0, Twall_bot=1.0)
        th_const_p = [1.0 - semquad_base_T(pr_p, g_mfs, x, y) for (x, y) in sq_p.coords]
        th_prev_p = [th_const_p[i] + 0.1 * sinpi(sq_p.coords[i][1]) * sinpi(height(g_mfs, sq_p.coords[i]...)) for i in 1:sq_p.N]
        ux_p = [sinpi(x) * cospi(height(g_mfs, x, y)) for (x, y) in sq_p.coords]
        uz_p = [-cospi(x) * sinpi(height(g_mfs, x, y)) for (x, y) in sq_p.coords]
        ev_p = zeros(Float64, length(qt_p.leaves))
        th_new_p = solve_semquad_energy(sq_p, qt_p, pr_p, th_const_p, th_prev_p,
                                        ux_p, uz_p, 1.0e-2, 1.0e-2, true;
                                        ev=1.0, ev_out=ev_p)
        @test maximum(ev_p) > 1.0e-4
        @test maximum(abs.(th_new_p .- th_const_p)) < 1.0e-12
    end
end
