# G314 — Stage W4: Generalized ALE Free Surface
#   (a) `FreeSurfaceAnnulus` (bounded wedge & periodic closed ring): exact
#       C^2 spline map, Jacobian/Hessian/Laplacian vs FD, radial gravity,
#       discrete GCL, Crameri-style annular relaxation, V3-BUG-007 periodic
#       torque projection, PIC/DG/EV 2-D ALE velocity, HDF5 checkpoint/restart.
#   (b) Embedded harmonic `:laplace` & boundary-stiffened `:weighted_laplace`
#       internal ALE mesh smoothing on `FreeSurfaceBox` & `FreeSurfaceAnnulus`:
#       analytic calculus vs FD, boundary-layer Jacobian protection, exact GCL,
#       GMG coarse-level consistency (`:mg` == `:direct`).
#   (c) Surface processes (`NonlinearHillslopeProcess` Roering 1999 &
#       `FluvialPelagicProcess` Braun-Willett 2013 + pelagic fill) and surface
#       loads (`WaterLoadModel` exact `(gamma_top - gamma_w)/gamma_top` rate
#       reduction & time-dependent GIA ice-sheet loading/rebound).
#   (d) Full Newton–FSSA (`V3-BUG-003` `_buoyancy_up_dir` & `V3-BUG-004`
#       `K_extra` / `ux_mesh` / `uz_mesh`) in both `:direct` and `:mg` on
#       `FreeSurfaceBox` and `FreeSurfaceAnnulus` (JVP FD check + Picard parity).
#   (e) `@inferred` geometry hygiene (`@max_methods 7`), TOML card round-trip,
#       VTK/VTP surface export, and free-surface AMR indicator.

using Test, QuaST, LinearAlgebra, HDF5

@testset "G314 Stage W4 generalized ALE free surface" begin
    function make_uniform_tree(level::Int; cells_x::Int=1, cells_y::Int=1,
                               Lx::Float64=cells_x / cells_y,
                               seam::Symbol=:none)
        qt = Quadtree(max(level + 1, 2); cells_x=cells_x, cells_y=cells_y,
                      Lx=Lx, seam=seam)
        for _ in 1:level
            for lf in collect(qt.leaves)
                refine!(qt, lf)
            end
        end
        balance!(qt)
        return qt
    end

    # ------------------------------------------------------------------
    # (a) FreeSurfaceAnnulus geometry, calculus, GCL, relaxation & restart
    # ------------------------------------------------------------------
    @testset "FreeSurfaceAnnulus wedge & periodic ring calculus" begin
        # Validation guards
        @test_throws ArgumentError FreeSurfaceAnnulus(0.0, 1.0, pi, zeros(9))
        @test_throws ArgumentError FreeSurfaceAnnulus(2.0, 1.5, pi, zeros(9))
        @test_throws ArgumentError FreeSurfaceAnnulus(1.22, 2.22, pi, zeros(9); seam=:periodic)
        @test_throws ArgumentError FreeSurfaceAnnulus(1.22, 2.22, 2pi, [0.0, 0.01, 0.02, 0.05]; seam=:periodic)
        @test_throws ArgumentError FreeSurfaceAnnulus(1.22, 2.22, pi, fill(-1.5, 9))

        for (label, g) in (
            ("wedge-linear",
             FreeSurfaceAnnulus(; R0=1.22, R1=2.22, Phi=0.5 * pi, nphi=33, seam=:wall,
                                top_fun=phi -> 0.08 * cos(4.0 * phi),
                                bot_fun=phi -> -0.04 * cos(2.0 * phi),
                                ale_smoothing=:linear)),
            ("ring-linear",
             FreeSurfaceAnnulus(; R0=1.22, R1=2.22, Phi=2.0 * pi, nphi=65, seam=:periodic,
                                top_fun=phi -> 0.06 * cos(3.0 * phi) + 0.03 * sin(2.0 * phi),
                                bot_fun=phi -> 0.02 * sin(4.0 * phi),
                                ale_smoothing=:linear)),
            ("ring-weighted-laplace",
             FreeSurfaceAnnulus(; R0=1.22, R1=2.22, Phi=2.0 * pi, nphi=65, seam=:periodic,
                                top_fun=phi -> 0.07 * cos(3.0 * phi),
                                bot_fun=phi -> -0.03 * sin(2.0 * phi),
                                ale_smoothing=:weighted_laplace, ale_stiff_wall=15.0)),
        )
            is_per = g.seam === :periodic
            qt = make_uniform_tree(1; cells_x=1, cells_y=(is_per ? 4 : 2),
                                   seam=(is_per ? :periodic : :none))
            sq = make_semquad(qt, 2; geom=g)
            @test geometry_name(g) === :FreeSurfaceAnnulus
            @test QuaST._geom_periodic(g) == is_per
            @test nu_wall_sides(g) == (:xminus, :xplus)
            @test QuaST._geom_weak_base(g) == true

            # Map / inverse round-trip and strictly radial gravity
            for (S, T) in ((0.0, 0.25), (0.37, 0.61), (1.0, 0.83), (0.5, 0.12))
                x, y = logical_map(g, S, T)
                S2, T2 = element_inverse(g, sq, x, y)
                @test isapprox(S2, S; atol=1.0e-12)
                @test isapprox(T2, T; atol=1.0e-12)
                @test isapprox(height(g, x, y), S; atol=1.0e-12)
                gx, gy = gravity(g, x, y)
                r = hypot(x, y)
                @test isapprox(gx, -x / r; atol=1.0e-14)
                @test isapprox(gy, -y / r; atol=1.0e-14)
                @test gravity_magnitude(g, x, y) == 1.0
            end

            # Element Jacobian & Hessian vs 4th-order central FD
            lf = sq.leaves[2]
            xi0, eta0 = 0.23, -0.31
            J, detJ = element_jacobian(g, sq, lf, xi0, eta0)
            H = QuaST.element_hessian(g, sq, lf, xi0, eta0)
            eps_r = 1.0e-5
            fxy(xi, et) = begin
                S, T = global_logical(sq, lf, xi, et)
                logical_map(g, S, T)
            end
            xp1 = fxy(xi0 + eps_r, eta0); xm1 = fxy(xi0 - eps_r, eta0)
            xp2 = fxy(xi0 + 2eps_r, eta0); xm2 = fxy(xi0 - 2eps_r, eta0)
            yp1 = fxy(xi0, eta0 + eps_r); ym1 = fxy(xi0, eta0 - eps_r)
            yp2 = fxy(xi0, eta0 + 2eps_r); ym2 = fxy(xi0, eta0 - 2eps_r)
            dx_dxi = (-xp2[1] + 8xp1[1] - 8xm1[1] + xm2[1]) / (12eps_r)
            dy_dxi = (-xp2[2] + 8xp1[2] - 8xm1[2] + xm2[2]) / (12eps_r)
            dx_det = (-yp2[1] + 8yp1[1] - 8ym1[1] + ym2[1]) / (12eps_r)
            dy_det = (-yp2[2] + 8yp1[2] - 8ym1[2] + ym2[2]) / (12eps_r)
            @test isapprox(J[1], dx_dxi; atol=1.0e-8)
            @test isapprox(J[2], dx_det; atol=1.0e-8)
            @test isapprox(J[3], dy_dxi; atol=1.0e-8)
            @test isapprox(J[4], dy_det; atol=1.0e-8)
            @test isapprox(detJ, J[1] * J[4] - J[2] * J[3]; atol=1.0e-13)
            @test detJ > 0.0

            # Hessian vs FD of Jacobian
            Jp_x = element_jacobian(g, sq, lf, xi0 + eps_r, eta0)[1]
            Jm_x = element_jacobian(g, sq, lf, xi0 - eps_r, eta0)[1]
            Jp_e = element_jacobian(g, sq, lf, xi0, eta0 + eps_r)[1]
            Jm_e = element_jacobian(g, sq, lf, xi0, eta0 - eps_r)[1]
            @test isapprox(H[1], (Jp_x[1] - Jm_x[1]) / (2eps_r); atol=1.0e-6)
            @test isapprox(H[2], (Jp_e[1] - Jm_e[1]) / (2eps_r); atol=1.0e-6)
            @test isapprox(H[3], (Jp_e[2] - Jm_e[2]) / (2eps_r); atol=1.0e-6)
            @test isapprox(H[4], (Jp_x[3] - Jm_x[3]) / (2eps_r); atol=1.0e-6)
            @test isapprox(H[5], (Jp_e[3] - Jm_e[3]) / (2eps_r); atol=1.0e-6)
            @test isapprox(H[6], (Jp_e[4] - Jm_e[4]) / (2eps_r); atol=1.0e-6)

            # grad_height & height_laplacian vs FD
            S0, T0 = global_logical(sq, lf, xi0, eta0)
            x0, y0 = logical_map(g, S0, T0)
            ghx, ghy = grad_height(g, x0, y0)
            hlap = height_laplacian(g, x0, y0)
            dh = 1.0e-5
            @test isapprox(ghx, (height(g, x0 + dh, y0) - height(g, x0 - dh, y0)) / (2dh); atol=1.0e-7)
            @test isapprox(ghy, (height(g, x0, y0 + dh) - height(g, x0, y0 - dh)) / (2dh); atol=1.0e-7)
            lap_fd = (height(g, x0 + dh, y0) + height(g, x0 - dh, y0) +
                      height(g, x0, y0 + dh) + height(g, x0, y0 - dh) -
                      4.0 * height(g, x0, y0)) / (dh * dh)
            @test isapprox(hlap, lap_fd; rtol=1.0e-4, atol=1.0e-5)

            # Type stability (@inferred) with @max_methods 7
            @test @inferred(logical_map(g, 0.4, 0.5)) isa NTuple{2,Float64}
            @test @inferred(height(g, x0, y0)) isa Float64
            @test @inferred(grad_height(g, x0, y0)) isa NTuple{2,Float64}
            @test @inferred(gravity(g, x0, y0)) isa NTuple{2,Float64}
        end

        # Flat conductive FreeSurfaceAnnulus gives exact Nu_top == 1, Nu_bot == 1
        g_flat = FreeSurfaceAnnulus(; R0=1.22, R1=2.22, Phi=2.0 * pi, nphi=33, seam=:periodic)
        qt_f = make_uniform_tree(1; cells_x=1, cells_y=4, seam=:periodic)
        sq_f = make_semquad(qt_f, 2; geom=g_flat)
        pr_f = Params(Ra=1.0e4, H=0.0, eta_law=:const, eta_const=1.0,
                      bc=:free, wall_bc=(:free, :open, :same, :same))
        th_zero = zeros(Float64, sq_f.N)
        zvec = zeros(Float64, sq_f.N)
        nut_w, nub_w = semquad_nu_walls(sq_f, qt_f, th_zero, pr_f)
        nut_c, nub_c = semquad_nu_cbf(sq_f, qt_f, pr_f, th_zero, zvec, zvec)
        @test isapprox(nut_w, 1.0; atol=1.0e-12)
        @test isapprox(nub_w, 1.0; atol=1.0e-12)
        @test isapprox(nut_c, 1.0; atol=2.0e-3)
        @test isapprox(nub_c, 1.0; atol=2.0e-3)
    end

    @testset "FreeSurfaceAnnulus discrete GCL, relaxation, V3-BUG-007 & restart" begin
        # 1. Exact discrete GCL (T = const preserved to < 1e-13 under radial deformation)
        g_gcl = FreeSurfaceAnnulus(; R0=1.22, R1=2.22, Phi=2.0 * pi, nphi=49, seam=:periodic,
                                   top_fun=phi -> 0.05 * cos(3.0 * phi),
                                   ale_smoothing=:weighted_laplace, ale_stiff_wall=10.0)
        qt_g = make_uniform_tree(1; cells_x=1, cells_y=4, seam=:periodic)
        sq_g = make_semquad(qt_g, 2; geom=g_gcl)
        pr_g = Params(Ra=0.0, H=0.0, eta_law=:const, eta_const=1.0,
                      Twall_top=0.5, Twall_bot=0.5,
                      bc=:free, wall_bc=(:free, :open, :same, :same))
        th_const = Float64[0.5 - semquad_base_T(pr_g, g_gcl, x, y) for (x, y) in sq_g.coords]
        res_gcl = run_semquad_simulation(qt_g, pr_g, th_const;
                                         p=2, geom=g_gcl, tstop=0.03, dt0=0.01,
                                         linear=:direct, maxpic=1,
                                         fs_theta=1.0, fs_gamma_top=20.0,
                                         fs_top=true, fs_bot=false)
        sq_end = make_semquad(res_gcl.qt, 2; geom=res_gcl.geom)
        T_end = Float64[semquad_base_T(pr_g, res_gcl.geom, x, y) + res_gcl.theta[i]
                        for (i, (x, y)) in enumerate(sq_end.coords)]
        @test maximum(abs, T_end .- 0.5) < 1.0e-13
        # Amplitude decayed monotonically and mean elevation stayed near 0
        @test maximum(abs, res_gcl.geom.top_h) < 0.05
        @test abs(fs_mean_elevation(res_gcl.geom; side=:top)) < 5.0e-4

        # 2. Periodic ring torque projection (V3-BUG-007) + MG == direct parity
        #    on mode-2 topography relaxation with free-slip inner wall (:rotation gauge).
        g_ring = FreeSurfaceAnnulus(; R0=1.22, R1=2.22, Phi=2.0 * pi, nphi=65, seam=:periodic,
                                    top_fun=phi -> 0.03 * cos(2.0 * phi) + 0.015 * sin(3.0 * phi))
        qt_r = make_uniform_tree(1; cells_x=1, cells_y=6, seam=:periodic)
        sq_r = make_semquad(qt_r, 2; geom=g_ring)
        pr_r = Params(Ra=0.0, H=0.0, eta_law=:const, eta_const=1.0,
                      Twall_top=0.0, Twall_bot=0.0,
                      bc=:free, wall_bc=(:free, :open, :same, :same))
        th_r0 = Float64[-semquad_base_T(pr_r, g_ring, x, y) for (x, y) in sq_r.coords]

        res_dir = run_semquad_simulation(qt_r, pr_r, th_r0;
                                         p=2, geom=g_ring, tstop=0.04, dt0=0.01,
                                         linear=:direct, maxpic=1,
                                         fs_theta=1.0, fs_gamma_top=15.0)
        res_mg = run_semquad_simulation(qt_r, pr_r, th_r0;
                                        p=2, geom=g_ring, tstop=0.04, dt0=0.01,
                                        linear=:mg, mg_tol=1.0e-11, maxpic=1,
                                        fs_theta=1.0, fs_gamma_top=15.0)
        @test maximum(abs, res_dir.geom.top_h .- res_mg.geom.top_h) < 1.0e-8
        @test norm(res_dir.ux .- res_mg.ux) / max(norm(res_dir.ux), 1.0e-30) < 1.0e-7
        @test maximum(abs, res_dir.geom.top_h) < 0.9 * maximum(abs, g_ring.top_h)
        # Zero net angular momentum preserved on periodic ring (exact to < 1e-13 on
        # the solve geometry, and < 1e-8 after the final step's surface advance)
        sq_r_end = make_semquad(res_dir.qt, 2; geom=res_dir.geom)
        S_ang, Q_ang = QuaST._semquad_rotation_moment(res_dir.geom, sq_r_end,
                                                      vcat(res_dir.ux, res_dir.uz))
        @test abs(S_ang) / Q_ang < 1.0e-8
        ss_r = make_semstokes(qt_r, 2; geom=g_ring)
        z2 = (x, y) -> 0.0
        eff_wtn_r, K_fs_r = QuaST._build_fs_stokes_terms(
            ss_r, qt_r, g_ring, pr_r.wall_tn, 0.01, 0.01;
            fs_top=true, fs_bot=false, fs_theta=1.0,
            fs_gamma_top=15.0, fs_gamma_bot=0.0)
        u_r1, _, _, _, _ = solve_semquad_stokes_var(
            ss_r, qt_r, (x, y) -> 1.0, z2, z2, z2, z2;
            bc=:free, wall_bc=(:free, :open, :same, :same),
            wall_tn=eff_wtn_r, K_extra=K_fs_r, linear=:direct)
        # Deformed FreeSurfaceAnnulus + FSSA strictly constrains rigid rotation
        # (Z' K_fs_r Z > 0), so the unpinned SPD solve is exact without artificial
        # gauge subtraction (V2-P0-01) while naturally keeping S/Q ~ O(1e-12) on
        # this mirror-symmetric topography; explicit no-FSSA keeps exact :rotation
        # gauge projection to < 1e-13.
        @test QuaST.LAST_SEMSTOKES_ROTATION_GAUGE[] === :none
        @test QuaST.LAST_SEMSTOKES_RESIDUAL[] < 1.0e-13
        S_exact, Q_exact = QuaST._semquad_rotation_moment(g_ring, ss_r.su, u_r1)
        @test abs(S_exact) / Q_exact < 1.0e-10
        u_r1_nofs, _, _, _, _ = solve_semquad_stokes_var(
            ss_r, qt_r, (x, y) -> 1.0, z2, z2, z2, z2;
            bc=:free, wall_bc=(:free, :open, :same, :same),
            wall_tn=eff_wtn_r, linear=:direct)
        @test QuaST.LAST_SEMSTOKES_ROTATION_GAUGE[] === :rotation
        S_ng, Q_ng = QuaST._semquad_rotation_moment(g_ring, ss_r.su, u_r1_nofs)
        @test abs(S_ng) / Q_ng < 1.0e-13

        # Genuine torque-imbalanced tangential load on periodic FreeSurfaceAnnulus is still refused!
        @test_throws ArgumentError solve_semquad_stokes_var(
            ss_r, qt_r, (x, y) -> 1.0, z2, z2, z2, z2;
            bc=:free, wall_bc=(:free, :open, :same, :same),
            wall_t=(nothing, (x, y) -> 1.0, nothing, nothing),
            linear=:direct)

        # 3. Bounded wedge relaxation + PIC tracers + DG-SEM 2-D ALE + HDF5 checkpoint/restart
        g_w = FreeSurfaceAnnulus(; R0=1.22, R1=2.22, Phi=0.5 * pi, nphi=33, seam=:wall,
                                 top_fun=phi -> 0.04 * cos(4.0 * phi),
                                 ale_smoothing=:laplace)
        qt_w = make_uniform_tree(1; cells_x=1, cells_y=2, seam=:none)
        sq_w = make_semquad(qt_w, 2; geom=g_w)
        pr_w = Params(Ra=0.0, H=0.0, eta_law=:const, eta_const=1.0,
                      Twall_top=0.0, Twall_bot=0.0,
                      bc=:free, wall_bc=(:free, :open, :free, :free))
        th_w0 = Float64[-semquad_base_T(pr_w, g_w, x, y) for (x, y) in sq_w.coords]
        sw0 = init_tracers(sq_w, (x, y) -> height(g_w, x, y) > 0.5 ? 1.0 : 0.0; per_leaf=9)
        dg0 = init_dg_field(sq_w, (x, y) -> 0.5; name="C_const")

        mktempdir() do dir
            ckpt = joinpath(dir, "fsa_step2.h5")
            r_full = run_semquad_simulation(qt_w, pr_w, th_w0;
                                            p=2, geom=g_w, tstop=0.04, dt0=0.01,
                                            linear=:direct, maxpic=1,
                                            fs_theta=1.0, fs_gamma_top=12.0,
                                            tracers=deepcopy(sw0))
            r_p1 = run_semquad_simulation(qt_w, pr_w, th_w0;
                                          p=2, geom=g_w, tstop=0.02, dt0=0.01,
                                          linear=:direct, maxpic=1,
                                          fs_theta=1.0, fs_gamma_top=12.0,
                                          tracers=deepcopy(sw0),
                                          checkpoint_path=ckpt, checkpoint_every=2)
            # G297 invariant: every HDF5 root attribute is in CHECKPOINT_RESERVED_ATTRS
            h5open(ckpt, "r") do f
                for k in keys(HDF5.attrs(f))
                    @test k in QuaST.CHECKPOINT_RESERVED_ATTRS
                end
            end
            ld = load_semquad_state(ckpt)
            @test ld.free_surface isa FreeSurfaceAnnulus
            @test ld.free_surface == r_p1.geom
            @test ld.free_surface.harmonic !== nothing
            @test ld.free_surface.harmonic.mode === :laplace
            r_p2 = run_semquad_simulation(qt_w, pr_w, th_w0;
                                          p=2, geom=g_w, tstop=0.04, dt0=0.01,
                                          linear=:direct, maxpic=1,
                                          fs_theta=1.0, fs_gamma_top=12.0,
                                          tracers=deepcopy(sw0),
                                          restart_from=ckpt)
            @test r_p2.geom == r_full.geom
            @test r_p2.ux == r_full.ux && r_p2.uz == r_full.uz
            @test isapprox(r_p2.tracers.x, r_full.tracers.x; atol=1.0e-14)
            @test isapprox(r_p2.tracers.y, r_full.tracers.y; atol=1.0e-14)

            # DG-SEM constant field preserved & exact mass conserved under 2-D ALE on FreeSurfaceAnnulus
            m_dg0 = dg_mass(dg0, sq_w)
            r_dg = run_semquad_simulation(qt_w, pr_w, th_w0;
                                          p=2, geom=g_w, tstop=0.02, dt0=0.01,
                                          linear=:direct, maxpic=1,
                                          fs_theta=1.0, fs_gamma_top=12.0,
                                          dg_fields=dg0)
            sq_dg_end = make_semquad(r_dg.qt, 2; geom=r_dg.geom)
            m_dg1 = dg_mass(r_dg.dg_fields[1], sq_dg_end)
            @test isapprox(m_dg1, m_dg0; rtol=1.0e-13)
            @test maximum(abs, r_dg.dg_fields[1].vals .- 0.5) < 1.0e-3
        end
    end

    # ------------------------------------------------------------------
    # (b) Harmonic & weighted-Laplace internal ALE smoothing (Box)
    # ------------------------------------------------------------------
    @testset "Harmonic & weighted-Laplace internal ALE smoothing" begin
        # Localized deep trench: extreme relief (-0.35, width 0.14) folds unweighted
        # harmonic Laplace (caught cleanly by the fold-guard) while boundary-stiffened
        # `:weighted_laplace` stays strictly unfolded and protects the boundary layer!
        trench_extreme(x) = -0.35 * exp(-((x - 1.0) / 0.14)^2)
        @test_throws ArgumentError FreeSurfaceBox(; Lx=2.0, nx=49, top_fun=trench_extreme,
                                                  ale_smoothing=:laplace)
        g_ext_wlp = FreeSurfaceBox(; Lx=2.0, nx=49, top_fun=trench_extreme,
                                   ale_smoothing=:weighted_laplace, ale_stiff_wall=20.0)
        @test g_ext_wlp.harmonic !== nothing

        # Moderate localized trench where all three modes are unfolded for direct comparison
        trench(x) = -0.18 * exp(-((x - 1.0) / 0.22)^2)
        g_lin = FreeSurfaceBox(; Lx=2.0, nx=49, top_fun=trench, ale_smoothing=:linear)
        g_lap = FreeSurfaceBox(; Lx=2.0, nx=49, top_fun=trench, ale_smoothing=:laplace)
        g_wlp = FreeSurfaceBox(; Lx=2.0, nx=49, top_fun=trench,
                               ale_smoothing=:weighted_laplace, ale_stiff_wall=20.0)

        qt = make_uniform_tree(2; cells_x=2, cells_y=1, Lx=2.0)
        sq_w = make_semquad(qt, 2; geom=g_wlp)

        # Boundary curves match identically across smoothing modes
        for x in (0.0, 0.5, 1.0, 1.5, 2.0)
            S = x / 2.0
            @test isapprox(logical_map(g_lap, S, 1.0)[2], logical_map(g_lin, S, 1.0)[2]; atol=1.0e-13)
            @test isapprox(logical_map(g_wlp, S, 1.0)[2], logical_map(g_lin, S, 1.0)[2]; atol=1.0e-13)
            @test isapprox(logical_map(g_wlp, S, 0.0)[2], 0.0; atol=1.0e-14)
        end

        # Boundary-layer protection: under the trench (S = 0.5), weighted-Laplace
        # keeps top boundary-layer dy/dT MUCH closer to 1.0 than linear stretching (0.82)!
        _, y_lin_95 = logical_map(g_lin, 0.5, 0.95)
        _, y_lin_10 = logical_map(g_lin, 0.5, 1.00)
        _, y_wlp_95 = logical_map(g_wlp, 0.5, 0.95)
        _, y_wlp_10 = logical_map(g_wlp, 0.5, 1.00)
        dy_lin = (y_lin_10 - y_lin_95) / 0.05
        dy_wlp = (y_wlp_10 - y_wlp_95) / 0.05
        @test isapprox(dy_lin, 0.82; atol=1.0e-3)
        @test dy_wlp > dy_lin + 0.03   # boundary layer less compressed than linear stretching!
        # Even on the extreme -0.35 trench (where unweighted :laplace folded
        # with negative Jacobian), :weighted_laplace preserves positive,
        # well-conditioned boundary cells (dy/dT ~ 0.56).
        _, y_ext_95 = logical_map(g_ext_wlp, 0.5, 0.95)
        _, y_ext_10 = logical_map(g_ext_wlp, 0.5, 1.00)
        @test (y_ext_10 - y_ext_95) / 0.05 > 0.50

        # Analytic Jacobian, Hessian, grad_height, height_laplacian vs FD on weighted-Laplace
        lf = sq_w.leaves[1]
        xi0, eta0 = 0.2, 0.35
        J, detJ = element_jacobian(g_wlp, sq_w, lf, xi0, eta0)
        H = QuaST.element_hessian(g_wlp, sq_w, lf, xi0, eta0)
        eps_r = 1.0e-5
        fxy(xi, et) = logical_map(g_wlp, global_logical(sq_w, lf, xi, et)...)
        @test isapprox(J[1], (fxy(xi0 + eps_r, eta0)[1] - fxy(xi0 - eps_r, eta0)[1]) / (2eps_r); atol=1.0e-9)
        @test isapprox(J[3], (fxy(xi0 + eps_r, eta0)[2] - fxy(xi0 - eps_r, eta0)[2]) / (2eps_r); atol=1.0e-8)
        @test isapprox(J[4], (fxy(xi0, eta0 + eps_r)[2] - fxy(xi0, eta0 - eps_r)[2]) / (2eps_r); atol=1.0e-8)
        Jp_x = element_jacobian(g_wlp, sq_w, lf, xi0 + eps_r, eta0)[1]
        Jm_x = element_jacobian(g_wlp, sq_w, lf, xi0 - eps_r, eta0)[1]
        Jp_e = element_jacobian(g_wlp, sq_w, lf, xi0, eta0 + eps_r)[1]
        Jm_e = element_jacobian(g_wlp, sq_w, lf, xi0, eta0 - eps_r)[1]
        @test isapprox(H[4], (Jp_x[3] - Jm_x[3]) / (2eps_r); atol=1.0e-6)
        @test isapprox(H[5], (Jp_e[3] - Jm_e[3]) / (2eps_r); atol=1.0e-6)
        @test isapprox(H[6], (Jp_e[4] - Jm_e[4]) / (2eps_r); atol=1.0e-6)

        S0, T0 = global_logical(sq_w, lf, xi0, eta0)
        x0, y0 = logical_map(g_wlp, S0, T0)
        @test isapprox(height(g_wlp, x0, y0), T0; atol=1.0e-13)
        ghx, ghy = grad_height(g_wlp, x0, y0)
        dh = 1.0e-5
        @test isapprox(ghx, (height(g_wlp, x0 + dh, y0) - height(g_wlp, x0 - dh, y0)) / (2dh); atol=1.0e-7)
        @test isapprox(ghy, (height(g_wlp, x0, y0 + dh) - height(g_wlp, x0, y0 - dh)) / (2dh); atol=1.0e-7)
        lap_fd = (height(g_wlp, x0 + dh, y0) + height(g_wlp, x0 - dh, y0) +
                  height(g_wlp, x0, y0 + dh) + height(g_wlp, x0, y0 - dh) -
                  4.0 * height(g_wlp, x0, y0)) / (dh * dh)
        @test isapprox(height_laplacian(g_wlp, x0, y0), lap_fd; rtol=1.0e-4, atol=1.0e-5)

        # Exact GCL + GMG coarse-level consistency (`:mg` == `:direct`) on weighted-Laplace box
        pr_b = Params(Ra=0.0, H=0.0, eta_law=:const, eta_const=1.0,
                      Twall_top=0.3, Twall_bot=0.3,
                      bc=:free, wall_bc=(:free, :free, :rigid, :open))
        th_c = Float64[0.3 - semquad_base_T(pr_b, g_wlp, x, y) for (x, y) in sq_w.coords]
        rb_dir = run_semquad_simulation(qt, pr_b, th_c;
                                        p=2, geom=g_wlp, tstop=0.03, dt0=0.01,
                                        linear=:direct, maxpic=1,
                                        fs_theta=1.0, fs_gamma_top=10.0)
        rb_mg = run_semquad_simulation(qt, pr_b, th_c;
                                       p=2, geom=g_wlp, tstop=0.03, dt0=0.01,
                                       linear=:mg, mg_tol=1.0e-11, maxpic=1,
                                       fs_theta=1.0, fs_gamma_top=10.0)
        @test rb_dir.geom.harmonic !== nothing && rb_dir.geom.harmonic.mode === :weighted_laplace
        @test maximum(abs, rb_dir.geom.top_h .- rb_mg.geom.top_h) < 1.0e-8
        sq_be = make_semquad(rb_dir.qt, 2; geom=rb_dir.geom)
        T_be = Float64[semquad_base_T(pr_b, rb_dir.geom, x, y) + rb_dir.theta[i]
                       for (i, (x, y)) in enumerate(sq_be.coords)]
        @test maximum(abs, T_be .- 0.3) < 1.0e-13
    end

    # ------------------------------------------------------------------
    # (c) Surface processes (Roering 1999, Fluvial-Pelagic) & Water/GIA loads
    # ------------------------------------------------------------------
    @testset "Surface processes & water/ice surface loads" begin
        # 1. Roering (1999) NonlinearHillslopeProcess: mass conservation, linear limit,
        #    and steep-slope accelerated erosion (both box & periodic ring).
        xs = collect(range(0.0, 2.0; length=65))
        h0 = [0.08 * exp(-((x - 1.0) / 0.16)^2) for x in xs]
        max_slope = maximum(abs.(diff(h0) ./ diff(xs)))
        # Linear limit (Sc = 1e6) matches linear diffusion kappa0
        sp_lin_lim = NonlinearHillslopeProcess(0.05, 1.0e6)
        h_nl_lim = QuaST._apply_surface_process(sp_lin_lim, xs, h0, 0.02; periodic=false)
        h_ref_lin = QuaST._fs_fv_diffuse_1d(xs, h0, fill(0.05, length(xs) - 1), 0.02; periodic=false)
        @test maximum(abs, h_nl_lim .- h_ref_lin) < 1.0e-11

        # Near-critical slope (Sc = 1.15 * max_slope): strictly faster peak flattening + exact conservation
        sp_nl = NonlinearHillslopeProcess(0.05, 1.15 * max_slope)
        h_nl = QuaST._apply_surface_process(sp_nl, xs, h0, 0.02; periodic=false)
        @test maximum(h_nl) < maximum(h_ref_lin) - 1.0e-3
        w_box = [i == 1 ? 0.5 * (xs[2] - xs[1]) :
                 i == length(xs) ? 0.5 * (xs[end] - xs[end-1]) :
                 0.5 * (xs[i+1] - xs[i-1]) for i in eachindex(xs)]
        @test isapprox(dot(w_box, h_nl), dot(w_box, h0); atol=1.0e-14)

        # Periodic ring conservation
        phis = collect(range(0.0, 2.0 * pi; length=65))
        hp0 = [0.05 * cos(3.0 * phi) + 0.02 * sin(2.0 * phi) for phi in phis]
        hp0[end] = hp0[1]
        hp1 = QuaST._apply_surface_process(NonlinearHillslopeProcess(0.02, 0.5),
                                           2.22 .* phis, hp0, 0.05; periodic=true)
        @test hp1[end] == hp1[1]
        @test isapprox(sum(hp1[1:end-1]), sum(hp0[1:end-1]); atol=1.0e-14)

        # 2. FluvialPelagicProcess: subaerial incision + marine pelagic fill without overshooting y_sea
        h_fp0 = [0.10 * sinpi(x) for x in xs]   # positive on (0,1), negative on (1,2)
        sp_fp = FluvialPelagicProcess(K_sp=1.5, m_sp=0.5, n_sp=1.0,
                                      y_sea=0.0, S_pelagic=0.5,
                                      kappa_subaerial=0.002, kappa_marine=0.002)
        h_fp1 = QuaST._apply_surface_process(sp_fp, xs, h_fp0, 0.15; periodic=false)
        @test maximum(h_fp1) < maximum(h_fp0) - 1.0e-3   # subaerial peak incised
        @test sum(h for h in h_fp1 if h > 0.0) < 0.85 * sum(h for h in h_fp0 if h > 0.0)
        @test minimum(h_fp1) > minimum(h_fp0) + 1.0e-2   # marine basin filled
        # Pure pelagic fill with no diffusion never overshoots y_sea
        sp_pel = FluvialPelagicProcess(S_pelagic=5.0, y_sea=0.0)
        h_pel = QuaST._apply_surface_process(sp_pel, xs, h_fp0, 0.1; periodic=false)
        @test all(h_pel[i] == h_fp0[i] for i in eachindex(xs) if h_fp0[i] >= 0.0)
        @test all(h_pel[i] <= 0.0 && h_pel[i] >= h_fp0[i] for i in eachindex(xs) if h_fp0[i] < 0.0)

        # 3. WaterLoadModel: exact (gamma_top - gamma_water) / gamma_top relaxation-rate scaling
        Lx = 2.0
        g_sub = FreeSurfaceBox(; Lx=Lx, nx=49, top_fun=x -> 0.01 * cospi(x / Lx))
        qt_w = make_uniform_tree(2; cells_x=2, cells_y=1, Lx=Lx)
        sq_w = make_semquad(qt_w, 2; geom=g_sub)
        pr_w = Params(Ra=0.0, H=0.0, eta_law=:const, eta_const=1.0,
                      Twall_top=0.0, Twall_bot=0.0,
                      bc=:free, wall_bc=(:free, :free, :rigid, :open))
        th_w0 = Float64[-semquad_base_T(pr_w, g_sub, x, y) for (x, y) in sq_w.coords]
        gam_top = 33.0
        gam_wat = 10.0
        # Submarine (y_sea = 0.2 > max(h) = 0.01): effective restoring contrast is (gam_top - gam_wat) = 23.0
        r_air = run_semquad_simulation(qt_w, pr_w, th_w0;
                                       p=2, geom=g_sub, tstop=0.02, dt0=0.005,
                                       linear=:direct, maxpic=1,
                                       fs_theta=1.0, fs_gamma_top=gam_top)
        r_wat = run_semquad_simulation(qt_w, pr_w, th_w0;
                                       p=2, geom=g_sub, tstop=0.02, dt0=0.005,
                                       linear=:direct, maxpic=1,
                                       fs_theta=1.0, fs_gamma_top=gam_top,
                                       fs_load_top=WaterLoadModel(gam_wat; y_sea=0.2))
        r_ref = run_semquad_simulation(qt_w, pr_w, th_w0;
                                       p=2, geom=g_sub, tstop=0.02, dt0=0.005,
                                       linear=:direct, maxpic=1,
                                       fs_theta=1.0, fs_gamma_top=(gam_top - gam_wat))
        # Exact match to effective reduced contrast (gamma_top - gamma_water)
        @test maximum(abs, r_wat.geom.top_h .- r_ref.geom.top_h) < 1.0e-9
        # Decay rate ratio = -log(A_wat/A0) / -log(A_air/A0) == (gam_top - gam_wat) / gam_top
        A0 = 0.01
        rate_air = -log(r_air.geom.top_h[1] / A0)
        rate_wat = -log(r_wat.geom.top_h[1] / A0)
        @test isapprox(rate_wat / rate_air, (gam_top - gam_wat) / gam_top; rtol=5.0e-2)

        # 4. Time-dependent GIA ice-sheet loading & post-glacial rebound
        g_gia = FreeSurfaceBox(; Lx=2.0, nx=49)
        sq_gia = make_semquad(qt_w, 2; geom=g_gia)
        th_g0 = Float64[-semquad_base_T(pr_w, g_gia, x, y) for (x, y) in sq_gia.coords]
        # Ice load active for t <= 0.15, removed for t > 0.15
        p_ice = 1.0
        gam_gia = 20.0
        ice_load = (x, y, t) -> t <= 0.15 + 1.0e-12 ? (p_ice * cospi(x / 2.0)) : 0.0
        r_load = run_semquad_simulation(qt_w, pr_w, th_g0;
                                        p=2, geom=g_gia, tstop=0.15, dt0=0.015,
                                        linear=:direct, maxpic=1,
                                        fs_theta=1.0, fs_gamma_top=gam_gia,
                                        fs_load_top=ice_load)
        # Under positive ice load at x = 0, surface depresses toward isostatic h_eq = -p_ice/gam_gia = -0.05
        h_dep = r_load.geom.top_h[1]
        @test h_dep < -0.015
        @test h_dep >= -p_ice / gam_gia - 1.0e-3
        # Continue unloading (p_ice = 0): surface rebounds exponentially toward 0
        # with the same relaxation factor as the loading curve: h_reb / h_dep == 1 + h_dep / h_eq
        sq_reb = make_semquad(r_load.qt, 2; geom=r_load.geom)
        th_reb0 = Float64[-semquad_base_T(pr_w, r_load.geom, x, y) for (x, y) in sq_reb.coords]
        r_reb = run_semquad_simulation(r_load.qt, pr_w, th_reb0;
                                       p=2, geom=r_load.geom, tstop=0.15, dt0=0.015,
                                       linear=:direct, maxpic=1,
                                       fs_theta=1.0, fs_gamma_top=gam_gia)
        @test r_reb.geom.top_h[1] > 0.75 * h_dep   # significant rebound back toward 0
        @test r_reb.geom.top_h[1] < 0.0
        h_eq = -p_ice / gam_gia
        @test isapprox(r_reb.geom.top_h[1] / h_dep, 1.0 - h_dep / h_eq; rtol=5.0e-2)

        # Coupled driver with fs_surface_process (same tstop = 0.02 as r_air!)
        r_sp = run_semquad_simulation(qt_w, pr_w, th_w0;
                                      p=2, geom=g_sub, tstop=0.02, dt0=0.005,
                                      linear=:direct, maxpic=1,
                                      fs_theta=1.0, fs_gamma_top=gam_top,
                                      fs_surface_process=NonlinearHillslopeProcess(0.05, 0.5))
        @test maximum(abs, r_sp.geom.top_h) < maximum(abs, r_air.geom.top_h)
    end

    # ------------------------------------------------------------------
    # (d) Full Newton–FSSA (`V3-BUG-003` & `V3-BUG-004`) in :direct & :mg
    # ------------------------------------------------------------------
    @testset "Newton-FSSA JVP accuracy and Picard parity (Box & Annulus, :direct & :mg)" begin
        # 1. Exact JVP vs central finite differences on sloped FreeSurfaceBox
        #    with FSSA `K_extra` + thermal buoyancy (tests V3-BUG-003 & V3-BUG-004!)
        g_nb = FreeSurfaceBox(; Lx=1.0, nx=25, top_fun=x -> 0.08 * cospi(x))
        qt_nb = make_uniform_tree(1; cells_x=1, cells_y=1, Lx=1.0)
        ss_nb = make_semstokes(qt_nb, 2; geom=g_nb)
        sq_nb = ss_nb.su
        pr_nb = Params(Ra=5.0e3, H=0.0, eta_law=:expT, deta_T=10.0,
                       bc=:free, wall_bc=(:free, :free, :rigid, :open))
        eff_wtn_nb, K_fs_nb = QuaST._build_fs_stokes_terms(
            ss_nb, qt_nb, g_nb, pr_nb.wall_tn, 0.002, 0.002;
            fs_top=true, fs_bot=false, fs_theta=1.0,
            fs_gamma_top=25.0, fs_gamma_bot=0.0)
        pr_nb_fs = QuaST._copy_params(pr_nb; wall_tn=eff_wtn_nb)
        th0_nb = Float64[0.05 * sinpi(height(g_nb, x, y)) * cospi(x) for (x, y) in sq_nb.coords]
        lvs_nb = Set(qt_nb.leaves)
        mk_eta = (th, uf, pf) -> begin
            ef = (x, y) -> begin
                T = semquad_base_T(pr_nb_fs, g_nb, x, y) +
                    QuaST._semquad_eval_at(sq_nb, th, x, y, lvs_nb)
                eta_at(T, height(g_nb, x, y), pr_nb_fs)[1]
            end
            dtf = (x, y) -> begin
                T = semquad_base_T(pr_nb_fs, g_nb, x, y) +
                    QuaST._semquad_eval_at(sq_nb, th, x, y, lvs_nb)
                deta_dT_at(T, height(g_nb, x, y), pr_nb_fs)
            end
            (ef, dtf, nothing)
        end
        u0_nb = zeros(Float64, 2 * sq_nb.N)
        p0_nb = zeros(Float64, ss_nb.sp.N)
        c0 = QuaST._semquad_step_residual_ctx(
            ss_nb, qt_nb, pr_nb_fs, th0_nb, th0_nb, th0_nb, u0_nb, p0_nb,
            mk_eta, lvs_nb; dt=0.002, dt_prev=0.002, firststep=true,
            K_extra=K_fs_nb)
        # Solve one step to get non-trivial conforming `(u, p, theta)`
        nr_dir = semquad_step_newton(ss_nb, qt_nb, pr_nb_fs, th0_nb, th0_nb,
                                     zeros(Float64, sq_nb.N), zeros(Float64, sq_nb.N), p0_nb,
                                     mk_eta; dt=0.002, dt_prev=0.002, firststep=true,
                                     K_extra=K_fs_nb, tol=1.0e-10, linear=:direct)
        @test nr_dir.converged
        @test nr_dir.iters <= 6
        @test nr_dir.res < 1.0e-10

        # Analytic JVP vs FD at converged sloped FreeSurfaceBox + FSSA + dynamic ALE mesh velocity state
        ale_h = QuaST._make_fs_ale_vel_cbs(
            g_nb, sq_nb, 0.002; top=true, bot=false, kappa_surf=0.0,
            scheme=:kinematic, surface_process=nothing,
            ale_smoothing=:linear, ale_stiff_wall=0.0)
        uf_s = vcat(nr_dir.ux, nr_dir.uz)
        cs = QuaST._semquad_step_residual_ctx(
            ss_nb, qt_nb, pr_nb_fs, th0_nb, th0_nb, nr_dir.theta, uf_s, nr_dir.pv,
            mk_eta, lvs_nb; dt=0.002, dt_prev=0.002, firststep=true, K_extra=K_fs_nb,
            ale_hooks=ale_h)
        Mv_x, Mv_z = QuaST._semquad_mapped_buoyancy_masses(sq_nb, pr_nb_fs)
        ntot = cs.nf + cs.nfp + cs.nt
        dx = Float64[sin(0.7 * i) for i in 1:ntot]
        dx ./= norm(dx)
        jvp_ana = QuaST.semquad_step_jvp(cs, nr_dir.theta, uf_s, dx, Mv_z;
                                         N=sq_nb.N, sq=sq_nb, q=ss_nb.q,
                                         pr=pr_nb_fs, Mv_x=Mv_x,
                                         ale_hooks=ale_h)
        eps_fd = 1.0e-7
        du_fd = cs.sys.Cu * dx[1:cs.nf]
        dp_fd = cs.sys.Cp * dx[(cs.nf + 1):(cs.nf + cs.nfp)]
        dth_fd = cs.parts.Cfree * dx[(cs.nf + cs.nfp + 1):end]
        cp = QuaST._semquad_step_residual_ctx(
            ss_nb, qt_nb, pr_nb_fs, th0_nb, th0_nb,
            nr_dir.theta .+ eps_fd .* dth_fd, uf_s .+ eps_fd .* du_fd,
            nr_dir.pv .+ eps_fd .* dp_fd, mk_eta, lvs_nb;
            dt=0.002, dt_prev=0.002, firststep=true, K_extra=K_fs_nb,
            ale_hooks=ale_h)
        cm = QuaST._semquad_step_residual_ctx(
            ss_nb, qt_nb, pr_nb_fs, th0_nb, th0_nb,
            nr_dir.theta .- eps_fd .* dth_fd, uf_s .- eps_fd .* du_fd,
            nr_dir.pv .- eps_fd .* dp_fd, mk_eta, lvs_nb;
            dt=0.002, dt_prev=0.002, firststep=true, K_extra=K_fs_nb,
            ale_hooks=ale_h)
        jvp_fd = (QuaST.semquad_step_residual(cp, nr_dir.theta .+ eps_fd .* dth_fd) .-
                  QuaST.semquad_step_residual(cm, nr_dir.theta .- eps_fd .* dth_fd)) ./ (2eps_fd)
        @test norm(jvp_ana .- jvp_fd) / norm(jvp_fd) < 1.0e-6

        # 2. Driver-level Newton–FSSA vs Picard parity on FreeSurfaceBox (:direct & :mg)
        r_pic_b = run_semquad_simulation(qt_nb, pr_nb, th0_nb;
                                         p=2, geom=g_nb, tstop=0.004, dt0=0.002,
                                         linear=:direct, maxpic=40, pic_tol=1.0e-9,
                                         pic_mode=:picard,
                                         fs_theta=1.0, fs_gamma_top=25.0)
        r_new_bd = run_semquad_simulation(qt_nb, pr_nb, th0_nb;
                                          p=2, geom=g_nb, tstop=0.004, dt0=0.002,
                                          linear=:direct, maxpic=15, pic_tol=1.0e-9,
                                          pic_mode=:newton,
                                          fs_theta=1.0, fs_gamma_top=25.0)
        r_new_bm = run_semquad_simulation(qt_nb, pr_nb, th0_nb;
                                          p=2, geom=g_nb, tstop=0.004, dt0=0.002,
                                          linear=:mg, mg_tol=1.0e-10, maxpic=15,
                                          pic_tol=1.0e-8, pic_mode=:newton,
                                          fs_theta=1.0, fs_gamma_top=25.0)
        @test maximum(abs, r_new_bd.geom.top_h .- r_pic_b.geom.top_h) < 1.0e-7
        @test norm(r_new_bd.theta .- r_pic_b.theta) / norm(r_pic_b.theta) < 1.0e-6
        @test norm(r_new_bd.ux .- r_pic_b.ux) / max(norm(r_pic_b.ux), 1.0e-30) < 1.0e-6
        @test maximum(abs, r_new_bm.geom.top_h .- r_pic_b.geom.top_h) < 1.0e-6
        @test norm(r_new_bm.theta .- r_pic_b.theta) / norm(r_pic_b.theta) < 1.0e-5

        # 3. Driver-level Newton–FSSA vs Picard parity on FreeSurfaceAnnulus wedge (:direct & :mg)
        g_na = FreeSurfaceAnnulus(; R0=1.22, R1=2.22, Phi=0.5 * pi, nphi=25, seam=:wall,
                                  top_fun=phi -> 0.04 * cos(4.0 * phi))
        qt_na = make_uniform_tree(1; cells_x=1, cells_y=2, seam=:none)
        sq_na = make_semquad(qt_na, 2; geom=g_na)
        pr_na = Params(Ra=5.0e3, H=0.0, eta_law=:expT, deta_T=10.0,
                       bc=:free, wall_bc=(:free, :open, :free, :free))
        th0_na = Float64[0.05 * sinpi(height(g_na, x, y)) * cos(4.0 * atan(y, x))
                         for (x, y) in sq_na.coords]
        r_pic_a = run_semquad_simulation(qt_na, pr_na, th0_na;
                                         p=2, geom=g_na, tstop=0.004, dt0=0.002,
                                         linear=:direct, maxpic=40, pic_tol=1.0e-9,
                                         pic_mode=:picard,
                                         fs_theta=1.0, fs_gamma_top=20.0)
        r_new_ad = run_semquad_simulation(qt_na, pr_na, th0_na;
                                          p=2, geom=g_na, tstop=0.004, dt0=0.002,
                                          linear=:direct, maxpic=15, pic_tol=1.0e-9,
                                          pic_mode=:newton,
                                          fs_theta=1.0, fs_gamma_top=20.0)
        r_new_am = run_semquad_simulation(qt_na, pr_na, th0_na;
                                          p=2, geom=g_na, tstop=0.004, dt0=0.002,
                                          linear=:mg, mg_tol=1.0e-10, maxpic=15,
                                          pic_tol=1.0e-8, pic_mode=:newton,
                                          fs_theta=1.0, fs_gamma_top=20.0)
        @test maximum(abs, r_new_ad.geom.top_h .- r_pic_a.geom.top_h) < 1.0e-7
        @test norm(r_new_ad.theta .- r_pic_a.theta) / norm(r_pic_a.theta) < 1.0e-6
        @test maximum(abs, r_new_am.geom.top_h .- r_pic_a.geom.top_h) < 1.0e-6
        @test norm(r_new_am.theta .- r_pic_a.theta) / norm(r_pic_a.theta) < 1.0e-5
    end

    # ------------------------------------------------------------------
    # (e) TOML card round-trip, VTK/VTP export & AMR indicator
    # ------------------------------------------------------------------
    @testset "TOML round-trip, VTK/VTP export & free-surface AMR indicator" begin
        g_ann = FreeSurfaceAnnulus(; R0=1.22, R1=2.22, Phi=2.0 * pi, nphi=33, seam=:periodic,
                                   top_fun=phi -> 0.03 * cos(2.0 * phi),
                                   ale_smoothing=:weighted_laplace, ale_stiff_wall=12.0)
        pr = Params(Ra=1.0e4, H=0.0, eta_law=:expT, deta_T=5.0,
                    bc=:free, wall_bc=(:free, :open, :same, :same))
        mktempdir() do dir
            tpath = joinpath(dir, "fs_annulus.toml")
            save_toml_card(tpath, pr; geom=g_ann,
                           mesh=(p=2, maxlevel=3, cells_x=1, cells_y=4,
                                 uniform_level=1, seam=:periodic),
                           driver=(tstop=0.02, dt0=0.005, fs_theta=1.0,
                                   fs_gamma_top=20.0, fs_ale_smoothing=:weighted_laplace,
                                   fs_ale_stiff_wall=12.0))
            card = load_toml_card(tpath)
            @test card.geom isa FreeSurfaceAnnulus
            @test card.geom == g_ann
            @test card.driver.fs_ale_smoothing === :weighted_laplace
            @test card.driver.fs_ale_stiff_wall == 12.0
            msh = make_card_mesh(card)
            @test msh.sq.geom == g_ann

            # VTU + VTP surface export on periodic FreeSurfaceAnnulus
            vtu_path = joinpath(dir, "fsa.vtu")
            vtp_path = joinpath(dir, "fsa_top.vtp")
            export_vtu(vtu_path, msh.sq; fields=Dict("T" => zeros(msh.sq.N)))
            export_vtp_surface(vtp_path, msh.sq, :top; fields=Dict("T" => zeros(msh.sq.N)))
            @test isfile(vtu_path) && filesize(vtu_path) > 200
            @test isfile(vtp_path) && filesize(vtp_path) > 200

            # Free-surface AMR indicator prioritizes outer surface leaves on FreeSurfaceAnnulus
            ind = semquad_free_surface_indicator(msh.sq, msh.qt; top=true, bot=false, strip=0.15)
            outer_vals = [ind[lf] for lf in msh.sq.leaves if QuaST._on_logical_wall(lf, :xplus, msh.sq)]
            inner_vals = [ind[lf] for lf in msh.sq.leaves if QuaST._on_logical_wall(lf, :xminus, msh.sq)]
            @test minimum(outer_vals) > maximum(inner_vals)
        end

        # Harmonic FreeSurfaceBox TOML round-trip
        g_hb = FreeSurfaceBox(; Lx=2.0, nx=17, top_fun=x -> 0.04 * cospi(x / 2.0),
                              ale_smoothing=:weighted_laplace, ale_stiff_wall=18.0)
        mktempdir() do dir
            tpath = joinpath(dir, "fs_box_harm.toml")
            save_toml_card(tpath, Params(Ra=1.0e4, bc=:free, wall_bc=(:free, :free, :rigid, :open));
                           geom=g_hb)
            card = load_toml_card(tpath)
            @test card.geom isa FreeSurfaceBox
            @test card.geom == g_hb
            @test card.geom.harmonic !== nothing
            @test card.geom.harmonic.mode === :weighted_laplace
            @test card.geom.harmonic.stiff_wall == 18.0
        end
    end
end
