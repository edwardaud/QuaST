using Test
using LinearAlgebra
using SparseArrays
using QuaST

@testset "G309: Stage V4 True ALE Free Surface & Implicit FSSA Stabilization" begin
    # ------------------------------------------------------------------
    # (a) FreeSurfaceBox geometry contract, exact Jacobian/Hessian/inverse,
    #     measures, strictly vertical gravity, and cache stamp eviction
    # ------------------------------------------------------------------
    @testset "(a) FreeSurfaceBox geometry, vertical buoyancy & cache eviction" begin
        Lx = 2.0
        h_fun(x) = 0.08 * cos(pi * x / Lx)
        b_fun(x) = -0.04 * cos(2.0 * pi * x / Lx)
        g = FreeSurfaceBox(; Lx=Lx, nx=65, top_fun=h_fun, bot_fun=b_fun,
                           spline_bc=:clamped)
        @test geometry_name(g) === :FreeSurfaceBox
        @test occursin("FreeSurfaceBox", geometry_identity(g))
        @test nu_wall_sides(g) == (:yminus, :yplus)
        @test length(boundaries(g)) == 4

        # Elevation accuracy and zero-mean analytic spline integral.
        for x in (0.0, 0.37, 1.0, 1.63, Lx)
            @test isapprox(fs_top_elevation(g, x), h_fun(x); atol=1.0e-6)
            @test isapprox(fs_bot_elevation(g, x), b_fun(x); atol=1.0e-5)
        end
        @test abs(fs_mean_elevation(g; side=:top)) < 1.0e-12
        @test abs(fs_mean_elevation(g; side=:bottom)) < 1.0e-12

        # Exact map <-> inverse round-trip, Jacobian, Hessian, height derivatives.
        qt = Quadtree(2; cells_x=4, cells_y=2, Lx=Lx)
        sq = make_semquad(qt, 2; geom=g)
        for S in (0.05, 0.27, 0.5, 0.83), T in (0.1, 0.5, 0.9)
            x, y = logical_map(g, S, T)
            Si, Ti = element_inverse(g, qt, x, y)
            @test isapprox(Si, S; atol=1.0e-14)
            @test isapprox(Ti, T; atol=1.0e-14)
            @test isapprox(height(g, x, y), T; atol=1.0e-14)
            @test isapprox(depth(g, x, y), 1.0 - T; atol=1.0e-14)
            @test gravity(g, x, y) == (0.0, -1.0)
            @test gravity_magnitude(g, x, y) == 1.0
        end

        lf = first(sq.leaves)
        eps_fd = 1.0e-6
        xi0, eta0 = 0.25, -0.35
        J, detJ = element_jacobian(g, sq, lf, xi0, eta0)
        @test detJ > 0.0
        @test isapprox(detJ, J[1] * J[4] - J[2] * J[3]; rtol=1.0e-14)
        xp, yp = element_map(g, sq, lf, xi0 + eps_fd, eta0)
        xm, ym = element_map(g, sq, lf, xi0 - eps_fd, eta0)
        xep, yep = element_map(g, sq, lf, xi0, eta0 + eps_fd)
        xem, yem = element_map(g, sq, lf, xi0, eta0 - eps_fd)
        @test isapprox(J[1], (xp - xm) / (2 * eps_fd); rtol=1.0e-7)
        @test isapprox(J[2], (xep - xem) / (2 * eps_fd); atol=1.0e-12)
        @test isapprox(J[3], (yp - ym) / (2 * eps_fd); rtol=1.0e-7)
        @test isapprox(J[4], (yep - yem) / (2 * eps_fd); rtol=1.0e-7)

        H_map = QuaST.element_hessian(g, sq, lf, xi0, eta0)
        Jp, _ = element_jacobian(g, sq, lf, xi0 + eps_fd, eta0)
        Jm, _ = element_jacobian(g, sq, lf, xi0 - eps_fd, eta0)
        Jep, _ = element_jacobian(g, sq, lf, xi0, eta0 + eps_fd)
        Jem, _ = element_jacobian(g, sq, lf, xi0, eta0 - eps_fd)
        @test H_map[1] == 0.0 && H_map[2] == 0.0 && H_map[3] == 0.0 && H_map[6] == 0.0
        @test isapprox(H_map[4], (Jp[3] - Jm[3]) / (2 * eps_fd); rtol=1.0e-5)
        @test isapprox(H_map[5], (Jep[3] - Jem[3]) / (2 * eps_fd); rtol=1.0e-5)

        # grad_height & height_laplacian vs finite differences.
        x0, y0 = logical_map(g, 0.31, 0.62)
        gh = grad_height(g, x0, y0)
        @test isapprox(gh[1], (height(g, x0 + eps_fd, y0) - height(g, x0 - eps_fd, y0)) / (2 * eps_fd); rtol=1.0e-6)
        @test isapprox(gh[2], (height(g, x0, y0 + eps_fd) - height(g, x0, y0 - eps_fd)) / (2 * eps_fd); rtol=1.0e-6)
        hlap = height_laplacian(g, x0, y0)
        gh_p = grad_height(g, x0 + eps_fd, y0)
        gh_m = grad_height(g, x0 - eps_fd, y0)
        @test isapprox(hlap, (gh_p[1] - gh_m[1]) / (2 * eps_fd); rtol=1.0e-4)

        # Exact domain area via quadrature vs exact spline integral.
        g_shift = FreeSurfaceBox(; Lx=Lx, nx=65,
                                 top_fun=x -> 0.05 + 0.06 * cos(pi * x / Lx),
                                 bot_fun=x -> -0.02 + 0.03 * cos(2 * pi * x / Lx))
        sq_s = make_semquad(qt, 2; geom=g_shift)
        area_exact = Lx * (1.0 + fs_mean_elevation(g_shift; side=:top) -
                           fs_mean_elevation(g_shift; side=:bottom))
        @test isapprox(total_measure(g_shift, sq_s), area_exact; rtol=1.0e-6)

        # V2-BUG-009: strictly vertical buoyancy on sloped FreeSurfaceBox.
        pr_b = Params(; Ra=1.0e4, eta_law=:expT, deta_T=1.0)
        fx_b, fz_b = QuaST._semquad_buoyancy_load(pr_b, g, (x, y) -> 0.5, PhaseTransition[])
        @test fx_b(0.5, 0.7) == 0.0
        @test isapprox(fz_b(0.5, 0.7), 0.5e4; rtol=1.0e-14)

        # Validation guards.
        @test_throws ArgumentError FreeSurfaceBox(; Lx=-1.0)
        @test_throws ArgumentError FreeSurfaceBox(; Lx=1.0, nx=1)
        @test_throws ArgumentError FreeSurfaceBox(1.0, [0.0, 0.5, 1.0], [0.0, -1.2, 0.0])
        @test_throws ArgumentError FreeSurfaceBox(1.0, [0.0, 0.6, 0.5, 1.0], zeros(4))
        @test_throws ArgumentError FreeSurfaceBox(; Lx=1.0, spline_bc=:periodic)

        # V2-BUG-009: cache stamp eviction keeps O(1) entries across geometry updates.
        ctx = SolverContext()
        with_solver_context(ctx) do
            ss1 = make_semstokes(qt, 2; geom=g)
            ss2 = make_semstokes(qt, 2; geom=g_shift)
            _ = semquad_kop(ss1, qt)
            _ = semquad_kop(ss2, qt)
            @test semquad_geometry_cache_stats().entries >= 2
            @test length(ctx.kop_cache) == 2
            n_ev = evict_geometry_cache!(geometry_stamp(g); ctx=ctx)
            @test n_ev >= 2
            @test length(ctx.kop_cache) == 1
            # Surviving g_shift entry still works cleanly.
            op2 = semquad_kop(ss2, qt)
            @test op2 isa SemQuadKOpMapped
        end
    end

    # ------------------------------------------------------------------
    # (b) Implicit FSSA matrix properties & :direct == :mg (:sparse/:mf)
    # ------------------------------------------------------------------
    @testset "(b) FSSA SPD properties and Stokes :direct vs :mg parity" begin
        Lx = 2.0
        h0(x) = 0.05 * cos(pi * x / Lx)
        hp(x) = -0.05 * (pi / Lx) * sin(pi * x / Lx)
        g = FreeSurfaceBox(; Lx=Lx, nx=65, top_fun=h0)
        qt = Quadtree(2; cells_x=4, cells_y=2, Lx=Lx)
        for lf in collect(qt.leaves)
            refine!(qt, lf)
        end
        ss = make_semstokes(qt, 2; geom=g)
        su = ss.su

        Kfs = assemble_semquad_fssa(ss, qt; gamma_top=100.0, theta_dt=0.25)
        @test size(Kfs) == (2 * su.N, 2 * su.N)
        @test nnz(Kfs) > 0
        @test norm(Kfs - sparse(transpose(Kfs))) == 0.0

        # PSD quadratic form for arbitrary velocity vectors.
        for seed_s in (1.0, -2.0, 3.5)
            v = [sin(seed_s * i) for i in 1:(2 * su.N)]
            @test dot(v, Kfs * v) >= -1.0e-14
        end

        # Zero steady-state bias: purely tangential velocity along sloped surface
        # (u_y = u_x * h'(x) => u . n == 0) lies in the null space of K_fs!
        u_tan = zeros(Float64, 2 * su.N)
        for gid in 1:su.N
            x, _ = su.coords[gid]
            ux_v = sin(pi * x / Lx)
            u_tan[gid] = ux_v
            u_tan[su.N + gid] = ux_v * hp(x)
        end
        # Note: spline slope approximates analytic h'(x) to O(dx^3) ~ 1e-6.
        @test sqrt(max(dot(u_tan, Kfs * u_tan), 0.0)) < 1.0e-4 * norm(u_tan)

        # Zero FSSA when theta_dt == 0 or gamma == 0.
        @test nnz(assemble_semquad_fssa(ss, qt; gamma_top=100.0, theta_dt=0.0)) == 0
        @test nnz(assemble_semquad_fssa(ss, qt; gamma_top=0.0, theta_dt=1.0)) == 0

        # Full Stokes solve with hydrostatic load + FSSA:
        # :direct vs :mg (:sparse) vs :mg (:matrixfree).
        wbc = (:free, :free, :rigid, :open)
        wtn = (nothing, nothing, nothing, (x, y) -> -100.0 * fs_top_elevation(g, x))
        eta_fn = (x, y) -> 1.0 + 0.5 * x
        u_d, p_d, _, _, _ = solve_semquad_stokes_var(
            ss, qt, eta_fn, (x, y) -> 0.0, (x, y) -> 0.0,
            (x, y) -> 0.0, (x, y) -> 0.0;
            bc=:free, wall_bc=wbc, wall_tn=wtn, K_extra=Kfs, linear=:direct)
        u_mgs, p_mgs, _, _, _ = solve_semquad_stokes_var(
            ss, qt, eta_fn, (x, y) -> 0.0, (x, y) -> 0.0,
            (x, y) -> 0.0, (x, y) -> 0.0;
            bc=:free, wall_bc=wbc, wall_tn=wtn, K_extra=Kfs,
            linear=:mg, mg_operator=:sparse, mg_tol=1.0e-11)
        u_mgf, p_mgf, _, _, _ = solve_semquad_stokes_var(
            ss, qt, eta_fn, (x, y) -> 0.0, (x, y) -> 0.0,
            (x, y) -> 0.0, (x, y) -> 0.0;
            bc=:free, wall_bc=wbc, wall_tn=wtn, K_extra=Kfs,
            linear=:mg, mg_operator=:matrixfree, mg_tol=1.0e-11)

        @test norm(u_d) > 0.0
        @test norm(u_mgs - u_d) / norm(u_d) < 1.0e-9
        @test norm(p_mgs - p_d) / norm(p_d) < 1.0e-8
        @test norm(u_mgf - u_d) / norm(u_d) < 1.0e-9
        @test norm(p_mgf - p_d) / norm(p_d) < 1.0e-8
    end

    # ------------------------------------------------------------------
    # (c) Crameri et al. (2012, GJI 189:38-54) Case 1:
    #     Analytic viscous free-surface relaxation & Drunken-Sailor FSSA
    # ------------------------------------------------------------------
    @testset "(c) Crameri 2012 Case 1 relaxation & FSSA stabilization" begin
        Lx = 2.0
        k = pi / Lx
        eta0 = 1.0
        gamma_top = 100.0
        amp0 = 1.0e-3
        h_init(x) = amp0 * cos(k * x)

        # Exact linear Stokes relaxation rates on [0, Lx] x [0, 1]:
        # Rigid bottom: tau^{-1} = (gamma / (2 eta k)) * (sinh k cosh k - k) / (cosh^2 k + k^2)
        # Free  bottom: tau^{-1} = (gamma / (2 eta k)) * sinh^2 k / (sinh k cosh k + k)
        rate_rigid = (gamma_top / (2.0 * eta0 * k)) *
                     (sinh(k) * cosh(k) - k) / (cosh(k)^2 + k^2)
        tau_rigid = 1.0 / rate_rigid
        rate_free = (gamma_top / (2.0 * eta0 * k)) *
                    (sinh(k)^2) / (sinh(k) * cosh(k) + k)
        tau_free = 1.0 / rate_free

        # (c1) Small-dt relaxation accuracy: rigid bottom (:direct and :mg) & free bottom.
        dt_small = 0.04 * tau_rigid
        nsteps_c1 = 10
        t_end = nsteps_c1 * dt_small
        exact_ratio_rigid = exp(-t_end / tau_rigid)

        qt = Quadtree(2; cells_x=8, cells_y=4, Lx=Lx)
        g0 = FreeSurfaceBox(; Lx=Lx, nx=65, top_fun=h_init)
        sq0 = make_semquad(qt, 2; geom=g0)
        th0 = zeros(Float64, sq0.N)
        pr_rigid = Params(; Ra=0.0, eta_law=:const, eta_const=eta0,
                          bc=:free, wall_bc=(:free, :free, :rigid, :open))

        ctx1 = SolverContext()
        res_dir = run_semquad_simulation(
            deepcopy(qt), pr_rigid, copy(th0); p=2, geom=g0,
            dt0=dt_small, tstop=t_end + 1.0e-12, maxsteps=nsteps_c1,
            linear=:direct, fs_theta=0.5, fs_gamma_top=gamma_top,
            fs_top=true, fs_bot=false, context=ctx1)
        ratio_dir = fs_top_elevation(res_dir.geom, 0.0) / amp0
        @test abs(ratio_dir - exact_ratio_rigid) / exact_ratio_rigid < 0.01
        # Volume conservation on incompressible free surface.
        @test abs(fs_mean_elevation(res_dir.geom; side=:top)) < 1.0e-11
        # Cache memory stays O(1) after 10 ALE geometry updates (`V2-BUG-009`).
        @test length(ctx1.geom_cache) <= 4
        @test length(ctx1.kop_cache) <= 4

        # Matrix-free :mg matches :direct to high precision.
        ctx2 = SolverContext()
        res_mg = run_semquad_simulation(
            deepcopy(qt), pr_rigid, copy(th0); p=2, geom=g0,
            dt0=dt_small, tstop=t_end + 1.0e-12, maxsteps=nsteps_c1,
            linear=:mg, mg_operator=:matrixfree, mg_tol=1.0e-10,
            fs_theta=0.5, fs_gamma_top=gamma_top,
            fs_top=true, fs_bot=false, context=ctx2)
        @test norm(res_mg.geom.top_h - res_dir.geom.top_h) / amp0 < 1.0e-7

        # Free-slip bottom analytic rate cross-check.
        dt_free = 0.04 * tau_free
        t_end_f = 10 * dt_free
        exact_ratio_free = exp(-t_end_f / tau_free)
        pr_free = Params(; Ra=0.0, eta_law=:const, eta_const=eta0,
                         bc=:free, wall_bc=(:free, :free, :free, :open))
        res_free = run_semquad_simulation(
            deepcopy(qt), pr_free, copy(th0); p=2, geom=g0,
            dt0=dt_free, tstop=t_end_f + 1.0e-12, maxsteps=10,
            linear=:direct, fs_theta=0.5, fs_gamma_top=gamma_top,
            fs_top=true, fs_bot=false, context=SolverContext())
        ratio_free = fs_top_elevation(res_free.geom, 0.0) / amp0
        @test abs(ratio_free - exact_ratio_free) / exact_ratio_free < 0.01

        # (c2) Drunken-Sailor instability at dt = 4 * tau_rigid >> 2 * tau_rigid:
        # Explicit (fs_theta = 0.0) blows up with alternating sign, whereas
        # implicit FSSA (fs_theta = 1.0) decays monotonically without overshoot!
        dt_big = 4.0 * tau_rigid
        res_exp = run_semquad_simulation(
            deepcopy(qt), pr_rigid, copy(th0); p=2, geom=g0,
            dt0=dt_big, tstop=100.0 * dt_big, maxsteps=4,
            linear=:direct, fs_theta=0.0, fs_gamma_top=gamma_top,
            fs_top=true, fs_bot=false, context=SolverContext())
        @test abs(fs_top_elevation(res_exp.geom, 0.0)) > 10.0 * amp0

        h_hist_imp = Float64[amp0]
        res_imp = run_semquad_simulation(
            deepcopy(qt), pr_rigid, copy(th0); p=2, geom=g0,
            dt0=dt_big, tstop=100.0 * dt_big, maxsteps=4,
            linear=:direct, fs_theta=1.0, fs_gamma_top=gamma_top,
            fs_top=true, fs_bot=false, context=SolverContext(),
            callback = st -> push!(h_hist_imp, fs_top_elevation(st.sq.geom, 0.0)))
        # Strictly positive and strictly decreasing at every large step:
        for kstep in 2:length(h_hist_imp)
            @test 0.0 < h_hist_imp[kstep] < h_hist_imp[kstep - 1]
        end
        # Matches backward-Euler amplification factor (1 / (1 + dt/tau))^4
        # across 625x decay (~1% per step on finite-amplitude Q2 mesh):
        expected_be4 = amp0 / (1.0 + dt_big / tau_rigid)^4
        @test abs(h_hist_imp[end] - expected_be4) / expected_be4 < 0.06

        # Crank-Nicolson FSSA (fs_theta = 0.5) at moderate dt = 0.5 * tau_rigid:
        dt_cn = 0.5 * tau_rigid
        res_cn = run_semquad_simulation(
            deepcopy(qt), pr_rigid, copy(th0); p=2, geom=g0,
            dt0=dt_cn, tstop=10.0 * dt_cn, maxsteps=4,
            linear=:direct, fs_theta=0.5, fs_gamma_top=gamma_top,
            fs_top=true, fs_bot=false, context=SolverContext())
        ratio_cn = fs_top_elevation(res_cn.geom, 0.0) / amp0
        exact_cn4 = ((1.0 - 0.5 * dt_cn / tau_rigid) / (1.0 + 0.5 * dt_cn / tau_rigid))^4
        @test abs(ratio_cn - exact_cn4) / exact_cn4 < 0.01
        @test abs(ratio_cn - exp(-4.0 * dt_cn / tau_rigid)) / exp(-4.0 * dt_cn / tau_rigid) < 0.05

        # (c3) Conservative surface diffusion damps topography at the exact
        # implicit rate 1 / (1 + dt * kappa * k^2) while preserving mean.
        dt_diff = 0.1
        kappa_diff = 0.2
        g_diff = advance_free_surface(
            g0, sq0, zeros(Float64, sq0.N), zeros(Float64, sq0.N), dt_diff;
            top=true, bot=false, kappa_surf=kappa_diff)
        expected_diff = 1.0 / (1.0 + dt_diff * kappa_diff * k * k)
        @test abs(fs_top_elevation(g_diff, 0.0) / amp0 - expected_diff) < 1.0e-3
        @test abs(fs_mean_elevation(g_diff; side=:top) -
                  fs_mean_elevation(g0; side=:top)) < 1.0e-12
    end

    # ------------------------------------------------------------------
    # (d) ALE GCL, Rising Buoyant Plume vs Stage V3 CBF Dynamic Topo,
    #     Movable Bottom Surface, Tracers, VTU & HDF5 Checkpoint/Restart
    # ------------------------------------------------------------------
    @testset "(d) ALE GCL, buoyant plume topography, tracers & restart" begin
        Lx = 2.0
        qt = Quadtree(2; cells_x=6, cells_y=3, Lx=Lx)

        # (d1) Geometric Conservation Law (GCL): uniform total temperature
        # T == 0.5 with insulating walls stays identically 0.5 across large
        # ALE free-surface motion.
        g_gcl = FreeSurfaceBox(; Lx=Lx, nx=49,
                               top_fun=x -> 0.04 * cos(pi * x / Lx))
        sq_gcl = make_semquad(qt, 2; geom=g_gcl)
        pr_gcl = Params(; Ra=0.0, eta_law=:const, eta_const=1.0,
                        bc=:free, wall_bc=(:free, :free, :rigid, :open),
                        top_thermal=:flux, bot_thermal=:flux,
                        qwall_top=0.0, qwall_bot=0.0)
        T_const = 0.5
        th_gcl = Float64[T_const - semquad_base_T(pr_gcl, g_gcl, x, y)
                         for (x, y) in sq_gcl.coords]
        res_gcl = run_semquad_simulation(
            deepcopy(qt), pr_gcl, th_gcl; p=2, geom=g_gcl,
            dt0=0.05, tstop=1.0, maxsteps=5,
            advection=:galerkin, linear=:direct,
            fs_theta=1.0, fs_gamma_top=100.0, fs_top=true,
            context=SolverContext())
        # Surface moved noticeably, yet T = T_base + theta remains exact 0.5.
        @test abs(fs_top_elevation(res_gcl.geom, 0.0) - 0.04) > 0.01
        T_end = Float64[semquad_base_T(pr_gcl, res_gcl.geom, x, y) + res_gcl.theta[i]
                        for (i, (x, y)) in enumerate(res_gcl.ss.su.coords)]
        @test maximum(abs.(T_end .- T_const)) < 1.0e-11

        # (d2) Buoyant plume beneath flat free surface -> uplift matches
        # Stage V3 Zhong (1993) CBF dynamic topography!
        g_flat = FreeSurfaceBox(; Lx=Lx, nx=65)
        sq_f = make_semquad(qt, 2; geom=g_flat)
        pr_plume = Params(; Ra=100.0, eta_law=:expT, deta_T=1.0,
                          bc=:free, wall_bc=(:free, :free, :free, :open))
        # Hot left half / cold right half thermal anomaly (cos(pi x/Lx) sin(pi y)).
        th_plume = Float64[0.2 * cos(pi * x / Lx) * sin(pi * y)
                           for (x, y) in sq_f.coords]
        gamma_plume = 5000.0
        # Small Ra*dt keeps temperature nearly steady while topography equilibrates
        # fast (tau_rlx ~ 2*1*k/gamma_plume ~ 6e-4 << dt_p).
        res_plume = run_semquad_simulation(
            deepcopy(qt), pr_plume, copy(th_plume); p=2, geom=g_flat,
            dt0=5.0e-3, tstop=1.0, maxsteps=8,
            linear=:direct, fs_theta=1.0, fs_gamma_top=gamma_plume,
            fs_top=true, context=SolverContext())
        h_left = fs_top_elevation(res_plume.geom, 0.0)
        h_right = fs_top_elevation(res_plume.geom, Lx)
        @test h_left > 1.0e-4
        @test h_right < -1.0e-4
        @test isapprox(h_left, -h_right; rtol=0.05)
        @test abs(fs_mean_elevation(res_plume.geom; side=:top)) < 1.0e-7

        # Cross-check against Stage V3 CBF dynamic topography on fixed CartesianBox
        # at the same final temperature state:
        box = CartesianBox(qt)
        ss_box = make_semstokes(qt, 2; geom=box)
        pr_box = Params(; Ra=pr_plume.Ra, eta_law=:expT, deta_T=1.0, bc=:free)
        lvs_plume = Set(res_plume.ss.su.leaves)
        T_final_fn = (x, y) -> QuaST._semquad_eval_at(res_plume.ss.su, res_plume.theta,
                                                      x, clamp(y, 0.0, 1.0 + fs_top_elevation(res_plume.geom, x)),
                                                      lvs_plume)
        th_box = Float64[T_final_fn(x, y) for (x, y) in ss_box.su.coords]
        u_box, p_box, _, _, _ = solve_semquad_stokes_var(
            ss_box, qt, (x, y) -> 1.0,
            (x, y) -> 0.0, (x, y) -> pr_plume.Ra * T_final_fn(x, y),
            (x, y) -> 0.0, (x, y) -> 0.0; bc=:free, linear=:direct)
        Nu_box = ss_box.su.N
        dt_cbf = semquad_dynamic_topography(
            ss_box, qt, pr_box, th_box, u_box[1:Nu_box], u_box[(Nu_box + 1):(2 * Nu_box)],
            p_box, (x, y) -> 1.0;
            wall=:top, drho_g=gamma_plume, remove_mean=true, mass=:lumped)
        # Compare peak-to-peak amplitude (h_left vs CBF top elevation at x=0):
        idx_x0 = argmin(dt_cbf.s)
        @test isapprox(h_left, dt_cbf.h[idx_x0]; rtol=0.10)

        # (d3) Movable bottom free surface (`fs_bot = true`, `fs_top = false`):
        g_bot = FreeSurfaceBox(; Lx=Lx, nx=49,
                               bot_fun=x -> 0.01 * cos(pi * x / Lx))
        sq_b = make_semquad(qt, 2; geom=g_bot)
        pr_bot = Params(; Ra=0.0, eta_law=:const, eta_const=1.0,
                        bc=:free, wall_bc=(:free, :free, :open, :rigid))
        res_bot = run_semquad_simulation(
            deepcopy(qt), pr_bot, zeros(Float64, sq_b.N); p=2, geom=g_bot,
            dt0=0.05, tstop=1.0, maxsteps=4,
            linear=:direct, fs_theta=1.0, fs_gamma_bot=100.0,
            fs_top=false, fs_bot=true, context=SolverContext())
        @test 0.0 < fs_bot_elevation(res_bot.geom, 0.0) < 0.01
        @test abs(fs_mean_elevation(res_bot.geom; side=:bottom)) < 1.0e-8

        # (d4) Coupled ALE + PIC tracers + VTU export + HDF5 checkpoint/restart:
        mktempdir() do tmp
            ckpt = joinpath(tmp, "ale_ckpt.h5")
            vtu = joinpath(tmp, "ale_out.vtu")
            sw0 = init_tracers(sq_f, (x, y) -> y < 0.5 ? 1.0 : 0.0;
                               per_leaf=4, seed=7)
            sw_unint = deepcopy(sw0)
            res_full = run_semquad_simulation(
                deepcopy(qt), pr_plume, copy(th_plume); p=2, geom=g_flat,
                dt0=5.0e-3, tstop=1.0, maxsteps=4,
                linear=:direct, fs_theta=1.0, fs_gamma_top=gamma_plume,
                fs_top=true, tracers=sw_unint,
                checkpoint_path=ckpt, checkpoint_every=2,
                context=SolverContext())
            # Save at step 2 separately and resume to step 4:
            ckpt2 = joinpath(tmp, "ale_step2.h5")
            res_2 = run_semquad_simulation(
                deepcopy(qt), pr_plume, copy(th_plume); p=2, geom=g_flat,
                dt0=5.0e-3, tstop=1.0, maxsteps=2,
                linear=:direct, fs_theta=1.0, fs_gamma_top=gamma_plume,
                fs_top=true, tracers=deepcopy(sw0),
                checkpoint_path=ckpt2, checkpoint_every=2,
                context=SolverContext())
            st2 = load_semquad_state(ckpt2)
            @test st2.free_surface isa FreeSurfaceBox
            @test st2.free_surface == res_2.geom
            @test st2.tracers !== nothing

            res_resumed = run_semquad_simulation(
                deepcopy(qt), pr_plume, copy(th_plume); p=2, geom=g_flat,
                dt0=5.0e-3, tstop=1.0, maxsteps=4,
                linear=:direct, fs_theta=1.0, fs_gamma_top=gamma_plume,
                fs_top=true, restart_from=ckpt2,
                context=SolverContext())
            @test res_resumed.steps == 4
            @test norm(res_resumed.geom.top_h - res_full.geom.top_h) < 1.0e-12
            @test norm(res_resumed.theta - res_full.theta) < 1.0e-12
            @test norm(res_resumed.ux - res_full.ux) < 1.0e-12
            @test norm(res_resumed.uz - res_full.uz) < 1.0e-12
            @test norm(res_resumed.tracers.x - res_full.tracers.x) < 1.0e-12
            @test norm(res_resumed.tracers.y - res_full.tracers.y) < 1.0e-12

            # VTU export on deformed FreeSurfaceBox succeeds cleanly.
            export_vtu(vtu, res_full.ss.su;
                       fields=Dict("theta" => res_full.theta),
                       vectors=Dict("u" => (res_full.ux, res_full.uz)),
                       p_field=res_full.pv, sp=res_full.ss.sp)
            @test isfile(vtu) && filesize(vtu) > 500
        end

        # Driver validation guard: non-open moving wall throws ArgumentError.
        pr_bad = Params(; Ra=0.0, eta_law=:const, eta_const=1.0, bc=:free)
        @test_throws ArgumentError run_semquad_simulation(
            deepcopy(qt), pr_bad, zeros(Float64, sq_f.N); p=2, geom=g_flat,
            dt0=0.01, tstop=0.02, maxsteps=1, fs_top=true)
    end
end
