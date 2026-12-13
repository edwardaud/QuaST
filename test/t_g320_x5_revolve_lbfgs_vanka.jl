using Test
using LinearAlgebra
using QuaST

@testset "G320 Stage X5 Revolve adjoint, L-BFGS inversion & Vanka patch smoother" begin
    # ------------------------------------------------------------------
    # (a) Griewank & Walther (2000) Revolve binomial schedule invariants
    # ------------------------------------------------------------------
    @testset "(a) Revolve binomial capacity & schedule invariants" begin
        @test revolve_beta(0, 5) == 1 && revolve_beta(5, 0) == 1
        @test revolve_beta(3, 3) == 20
        @test revolve_beta(4, 3) == 35
        # Pascal triangle identity: beta(s, t) == beta(s, t-1) + beta(s-1, t)
        for s in 1:6, t in 1:6
            @test revolve_beta(s, t) == revolve_beta(s, t - 1) + revolve_beta(s - 1, t)
        end

        for (nsteps, snaps) in ((1, 1), (4, 2), (10, 3), (20, 3), (20, 5), (20, 20), (35, 4))
            sc = revolve_actions(nsteps, snaps)
            @test sc.max_slots_used <= min(snaps, nsteps)
            rev_order = [a.to_step for a in sc.actions if a.op === :reverse]
            @test rev_order == collect(nsteps:-1:1)
            # Simulate exact step cursor to confirm every reverse lands on exact step
            slots = Dict{Int,Int}()
            cur = 0
            for a in sc.actions
                if a.op === :store
                    @test cur == a.from_step
                    slots[a.slot] = cur
                elseif a.op === :restore
                    @test slots[a.slot] == a.from_step
                    cur = a.from_step
                elseif a.op === :advance
                    @test cur == a.from_step && a.to_step > a.from_step
                    cur = a.to_step
                elseif a.op === :reverse
                    @test cur == a.to_step
                end
            end
            if snaps >= nsteps
                @test sc.recomputations == 0
            else
                @test sc.recomputations > 0
            end
        end
        @test_throws ArgumentError revolve_actions(0, 2)
        @test_throws ArgumentError revolve_actions(5, 0)
    end

    # ------------------------------------------------------------------
    # (b) Transient BDF2 Revolve adjoint parity vs full storage & FD
    # ------------------------------------------------------------------
    @testset "(b) Revolve BDF2 adjoint vs full-storage adjoint & sensitivities" begin
        qt = Quadtree(3; cells_x=3, cells_y=3)
        ss = make_semstokes(qt, 2)
        sq = ss.su
        N = sq.N
        Np = ss.sp.N
        pr = Params(Ra=1.5e3, H=0.2, eta_law=:expT, deta_T=8.0, bc=:free)
        th0 = Float64[0.08 * sin(pi * y) * cos(pi * x) for (x, y) in sq.coords]
        make_eta = (th, uf, pf) -> (
            (x, y) -> first(eta_at(semquad_eval(sq, th, x, y) + semquad_base_T(pr, y), y, pr)),
            (x, y) -> deta_dT_at(semquad_eval(sq, th, x, y) + semquad_base_T(pr, y), y, pr),
            nothing
        )
        dts = fill(2.5e-3, 8)
        M = semquad_mass(sq)
        w_T = Float64[sin(pi * y) * (1.0 + 0.5 * cos(pi * x)) for (x, y) in sq.coords]
        z_u = zeros(Float64, 2 * N)
        z_p = zeros(Float64, Np)
        z_th = zeros(Float64, N)

        # Build full-storage trajectory via coupled semquad_step_newton
        traj = NamedTuple[]
        th_nm1 = copy(th0); th_n = copy(th0)
        ux_g = zeros(Float64, N); uz_g = zeros(Float64, N); pv_g = zeros(Float64, Np)
        for n in 1:length(dts)
            r = semquad_step_newton(ss, qt, pr, th_nm1, th_n, ux_g, uz_g, pv_g, make_eta;
                                    dt=dts[n], dt_prev=(n == 1 ? dts[1] : dts[n - 1]),
                                    firststep=(n == 1), tol=1.0e-12, maxit=15,
                                    latent_scheme=:lagged, linear=:direct)
            @test r.converged
            push!(traj, (theta=r.theta, ux=r.ux, uz=r.uz, pv=r.pv, dt=dts[n]))
            th_nm1 = th_n; th_n = r.theta
            ux_g = r.ux; uz_g = r.uz; pv_g = r.pv
        end

        dPhi_du_list = [z_u for _ in 1:length(dts)]
        dPhi_dp_list = [z_p for _ in 1:length(dts)]
        dPhi_dth_list = [n == length(dts) ? (M * (traj[n].theta .- 0.05 .* w_T)) : z_th
                         for n in 1:length(dts)]
        full_adj = solve_semquad_adjoint_transient(
            ss, qt, pr, th0, traj, make_eta,
            dPhi_du_list, dPhi_dp_list, dPhi_dth_list; tol=1.0e-12)
        gRa_full = semquad_sensitivity_gradient(ss, qt, pr, traj, full_adj.adjoints,
                                                make_eta, :Ra; theta0=th0)
        gH_full = semquad_sensitivity_gradient(ss, qt, pr, traj, full_adj.adjoints,
                                               make_eta, :H; theta0=th0)
        gTb_full = semquad_sensitivity_gradient(ss, qt, pr, traj, full_adj.adjoints,
                                                make_eta, :Twall_bot; theta0=th0)
        geta_full = semquad_sensitivity_gradient(ss, qt, pr, traj, full_adj.adjoints,
                                                 make_eta, :eta_field; theta0=th0)

        dPhi_step = (n, st) -> begin
            n == length(dts) ? (z_u, z_p, M * (st.theta .- 0.05 .* w_T)) : (z_u, z_p, z_th)
        end
        for sn in (2, 3)
            rev = solve_semquad_adjoint_revolve(
                ss, qt, pr, th0, dts, make_eta, dPhi_step;
                snaps=sn, sens_params=[:Ra, :H, :Twall_bot, :eta_field],
                tol=1.0e-12, newton_tol=1.0e-12)
            @test rev.schedule_stats.max_slots_used <= sn
            @test rev.max_rel < 1.0e-10
            @test norm(rev.grad_theta0 .- full_adj.grad_theta0) / max(norm(full_adj.grad_theta0), 1.0e-15) < 1.0e-10
            @test abs(rev.sens[:Ra] - gRa_full) / max(abs(gRa_full), 1.0e-15) < 1.0e-10
            @test abs(rev.sens[:H] - gH_full) / max(abs(gH_full), 1.0e-15) < 1.0e-10
            @test abs(rev.sens[:Twall_bot] - gTb_full) / max(abs(gTb_full), 1.0e-15) < 1.0e-10
            @test norm(rev.sens[:eta_field] .- geta_full) / max(norm(geta_full), 1.0e-15) < 1.0e-10
        end
    end

    # ------------------------------------------------------------------
    # (c) L-BFGS optimizer & PDE-constrained discrete adjoint inversion
    # ------------------------------------------------------------------
    @testset "(c) L-BFGS strong Wolfe & PDE initial-condition / parameter inversion" begin
        # 1. Exact 2-D Rosenbrock benchmark
        rosen = x -> begin
            f = (1.0 - x[1])^2 + 100.0 * (x[2] - x[1]^2)^2
            g = [-2.0 * (1.0 - x[1]) - 400.0 * x[1] * (x[2] - x[1]^2),
                 200.0 * (x[2] - x[1]^2)]
            return (f, g)
        end
        opt_r = lbfgs_minimize(rosen, [-1.2, 1.0]; m=7, maxiter=50, gtol=1.0e-10)
        @test opt_r.converged
        @test opt_r.f < 1.0e-16
        @test norm(opt_r.x .- [1.0, 1.0]) < 1.0e-8

        # 2. PDE twin-experiment: recover unknown initial temperature anomaly theta0
        qt = Quadtree(2; cells_x=3, cells_y=3)
        ss = make_semstokes(qt, 2)
        sq = ss.su
        N = sq.N
        Np = ss.sp.N
        pr = Params(Ra=1.0e3, eta_law=:expT, deta_T=5.0, bc=:free)
        make_eta = (th, uf, pf) -> (
            (x, y) -> first(eta_at(semquad_eval(sq, th, x, y) + semquad_base_T(pr, y), y, pr)),
            (x, y) -> deta_dT_at(semquad_eval(sq, th, x, y) + semquad_base_T(pr, y), y, pr),
            nothing
        )
        dts = fill(2.0e-3, 4)
        th0_true = Float64[0.1 * sin(pi * y) * cos(pi * x) for (x, y) in sq.coords]
        # Generate synthetic observation at t = T
        th_nm1 = copy(th0_true); th_n = copy(th0_true)
        ux_g = zeros(Float64, N); uz_g = zeros(Float64, N); pv_g = zeros(Float64, Np)
        for n in 1:length(dts)
            r = semquad_step_newton(ss, qt, pr, th_nm1, th_n, ux_g, uz_g, pv_g, make_eta;
                                    dt=dts[n], dt_prev=(n == 1 ? dts[1] : dts[n - 1]),
                                    firststep=(n == 1), tol=1.0e-12, maxit=15,
                                    latent_scheme=:lagged, linear=:direct)
            th_nm1 = th_n; th_n = r.theta
            ux_g = r.ux; uz_g = r.uz; pv_g = r.pv
        end
        th_obs = copy(th_n)

        inv_ic = invert_semquad_initial_condition(
            ss, qt, pr, th_obs, dts, make_eta;
            theta_init=zeros(Float64, N),
            reg_l2=1.0e-7, reg_h1=1.0e-7,
            snaps=2, maxiter=18, gtol=1.0e-8)
        mis0 = inv_ic.history[1].f
        @test inv_ic.misfit < 1.0e-4 * mis0
        @test norm(inv_ic.theta0 .- th0_true) / norm(th0_true) < 5.0e-2
        # Boundary Dirichlet values strictly respected (y == 0 and y == 1 -> theta == 0)
        wall_err = maximum(abs(inv_ic.theta0[i]) for i in 1:N
                           if sq.coords[i][2] <= 1.0e-12 || sq.coords[i][2] >= 1.0 - 1.0e-12)
        @test wall_err < 1.0e-14

        # 3. PDE twin-experiment: recover unknown Rayleigh number Ra_true = 2000
        pr_true = Params(Ra=2.0e3, eta_law=:expT, deta_T=4.0, bc=:free)
        th_nm1 = copy(th0_true); th_n = copy(th0_true)
        ux_g = zeros(Float64, N); uz_g = zeros(Float64, N); pv_g = zeros(Float64, Np)
        for n in 1:length(dts)
            r = semquad_step_newton(ss, qt, pr_true, th_nm1, th_n, ux_g, uz_g, pv_g, make_eta;
                                    dt=dts[n], dt_prev=(n == 1 ? dts[1] : dts[n - 1]),
                                    firststep=(n == 1), tol=1.0e-12, maxit=15,
                                    latent_scheme=:lagged, linear=:direct)
            th_nm1 = th_n; th_n = r.theta
            ux_g = r.ux; uz_g = r.uz; pv_g = r.pv
        end
        th_obs_ra = copy(th_n)
        M = semquad_mass(sq)
        z_u = zeros(Float64, 2 * N); z_p = zeros(Float64, Np); z_th = zeros(Float64, N)
        target_ra = (n, st) -> begin
            if n == length(dts)
                diff = st.theta .- th_obs_ra
                return (0.5 * dot(diff, M * diff), z_u, z_p, M * diff)
            end
            return (0.0, z_u, z_p, z_th)
        end
        pr_guess = Params(Ra=1.2e3, eta_law=:expT, deta_T=4.0, bc=:free)
        inv_ra = invert_semquad_parameters(
            ss, qt, pr_guess, th0_true, dts, make_eta, target_ra, [:Ra];
            snaps=2, maxiter=12, gtol=1.0e-9)
        @test abs(inv_ra.values[:Ra] - 2.0e3) / 2.0e3 < 1.0e-3
    end

    # ------------------------------------------------------------------
    # (d) Overlapping Element-Patch Vanka Smoother (`mg_smoother = :vanka`)
    # ------------------------------------------------------------------
    @testset "(d) MG Vanka patch smoother: sparse/MF parity, SPD, 1e6 contrast & ALE" begin
        # 1. Sparse vs matrix-free V-cycle exact parity & SPD symmetry on 2:1 AMR
        qt_amr = Quadtree(3; cells_x=2, cells_y=2)
        for lf in collect(qt_amr.leaves)
            refine!(qt_amr, lf)
        end
        refine!(qt_amr, (1, 1, 1))
        balance!(qt_amr)
        ss_amr = make_semstokes(qt_amr, 2)
        eta_hi = (x, y) -> 1.0 + 1.0e4 * exp(-((x - 0.5)^2 + (y - 0.5)^2) / 0.02)
        asm = solve_semquad_stokes_var(ss_amr, qt_amr, eta_hi,
                                       (x, y) -> 0.0, (x, y) -> sin(pi * x) * sin(pi * y),
                                       (x, y) -> 0.0, (x, y) -> 0.0;
                                       bc=:free, assemble_only=true)
        mg_sp = QuaST.make_semquad_mg(ss_amr, qt_amr, 2, :free, false, eta_hi, asm.Kred;
                                      smoother=:vanka, operator=:sparse,
                                      coarse_operator=:rediscretize, smoothing=:uniform)
        mg_mf = QuaST.make_semquad_mg(ss_amr, qt_amr, 2, :free, false, eta_hi, nothing;
                                      smoother=:vanka, operator=:matrixfree,
                                      smoothing=:uniform)
        nf = size(asm.Kred, 1)
        x1 = [sin(0.7 * i) for i in 1:nf]
        x2 = [cos(1.3 * i) for i in 1:nf]
        z_sp = QuaST.semquad_mg_apply(mg_sp, x1)
        z_mf = QuaST.semquad_mg_apply(mg_mf, x1)
        @test norm(z_mf .- z_sp) / norm(z_sp) < 1.0e-12
        # SPD symmetry check: x2' M^-1 x1 == x1' M^-1 x2 and x1' M^-1 x1 > 0
        z_mf2 = QuaST.semquad_mg_apply(mg_mf, x2)
        @test abs(dot(x2, z_mf) - dot(x1, z_mf2)) / max(abs(dot(x2, z_mf)), 1.0e-15) < 1.0e-12
        @test dot(x1, z_mf) > 0.0

        # 2. High viscosity contrast (1e6 sharp sinker): Vanka beats Jacobi
        qt_hc = Quadtree(3; cells_x=2, cells_y=2)
        for _ in 1:2, lf in collect(qt_hc.leaves)
            refine!(qt_hc, lf)
        end
        ss_hc = make_semstokes(qt_hc, 2)
        eta_1e6 = (x, y) -> ((x - 0.5)^2 + (y - 0.5)^2 < 0.04 ? 1.0e6 : 1.0)
        fz_s = (x, y) -> ((x - 0.5)^2 + (y - 0.5)^2 < 0.04 ? -1.0 : 0.0)
        u_dir, p_dir = solve_semquad_stokes_var(ss_hc, qt_hc, eta_1e6,
                                                (x, y) -> 0.0, fz_s,
                                                (x, y) -> 0.0, (x, y) -> 0.0;
                                                bc=:free, linear=:direct)
        u_jac, p_jac = solve_semquad_stokes_var(ss_hc, qt_hc, eta_1e6,
                                                (x, y) -> 0.0, fz_s,
                                                (x, y) -> 0.0, (x, y) -> 0.0;
                                                bc=:free, linear=:mg,
                                                mg_operator=:matrixfree,
                                                mg_smoother=:jacobi,
                                                mg_vel_solver=:cg,
                                                mg_tol=1.0e-9, mg_maxit=300)
        it_jac = LAST_SEMSTOKES_SCHUR_ITERS[]
        u_vk, p_vk = solve_semquad_stokes_var(ss_hc, qt_hc, eta_1e6,
                                              (x, y) -> 0.0, fz_s,
                                              (x, y) -> 0.0, (x, y) -> 0.0;
                                              bc=:free, linear=:mg,
                                              mg_operator=:matrixfree,
                                              mg_smoother=:vanka,
                                              mg_vel_solver=:cg,
                                              mg_tol=1.0e-9, mg_maxit=300)
        it_vk = LAST_SEMSTOKES_SCHUR_ITERS[]
        @test norm(u_vk .- u_dir) / norm(u_dir) < 1.0e-7
        @test norm(p_vk .- p_dir) / norm(p_dir) < 1.0e-6
        @test it_vk <= it_jac

        # Threaded mg_threads = 2 bitwise parity with mg_threads = 1 for Vanka
        u_vk2, p_vk2 = solve_semquad_stokes_var(ss_hc, qt_hc, eta_1e6,
                                                (x, y) -> 0.0, fz_s,
                                                (x, y) -> 0.0, (x, y) -> 0.0;
                                                bc=:free, linear=:mg,
                                                mg_operator=:matrixfree,
                                                mg_smoother=:vanka,
                                                mg_vel_solver=:cg,
                                                mg_threads=2,
                                                mg_tol=1.0e-9, mg_maxit=300)
        @test u_vk2 == u_vk && p_vk2 == p_vk

        # 3. Deformed ALE FreeSurfaceBox (Lx = 4, large-amplitude bump, 1e4 contrast)
        xs = collect(range(0.0, 4.0; length=33))
        top_h = Float64[0.12 * cos(0.5 * pi * x) for x in xs]
        g_ale = FreeSurfaceBox(4.0, xs, top_h; spline_bc=:clamped)
        qt_ale = Quadtree(3; Lx=4.0, cells_x=4, cells_y=1)
        for _ in 1:2, lf in collect(qt_ale.leaves)
            refine!(qt_ale, lf)
        end
        ss_ale = make_semstokes(qt_ale, 2; geom=g_ale)
        eta_ale = (x, y) -> 1.0 + 1.0e4 * exp(-((x - 2.0)^2 + (y - 0.5)^2) / 0.15)
        u_ad, p_ad = solve_semquad_stokes_var(ss_ale, qt_ale, eta_ale,
                                              (x, y) -> 0.0, (x, y) -> -sin(0.25 * pi * x),
                                              (x, y) -> 0.0, (x, y) -> 0.0;
                                              bc=:free, linear=:direct)
        u_av, p_av = solve_semquad_stokes_var(ss_ale, qt_ale, eta_ale,
                                              (x, y) -> 0.0, (x, y) -> -sin(0.25 * pi * x),
                                              (x, y) -> 0.0, (x, y) -> 0.0;
                                              bc=:free, linear=:mg,
                                              mg_operator=:matrixfree,
                                              mg_smoother=:vanka,
                                              mg_vel_solver=:cg,
                                              mg_tol=1.0e-9, mg_maxit=300)
        @test norm(u_av .- u_ad) / norm(u_ad) < 1.0e-7
        @test norm(p_av .- p_ad) / norm(p_ad) < 1.0e-6
    end

    # ------------------------------------------------------------------
    # (e) Coupled (u, p) Element Vanka Smoother (Taylor-Hood & SemDGP)
    # ------------------------------------------------------------------
    @testset "(e) Coupled (u, p) Vanka smoother on Q2/Q1 & SemDGP (including AMR)" begin
        for pkind in (:continuous, :discontinuous)
            qt = Quadtree(3; cells_x=2, cells_y=2)
            for lf in collect(qt.leaves)
                refine!(qt, lf)
            end
            refine!(qt, (1, 0, 0))
            balance!(qt)
            ss = make_semstokes(qt, 2; pressure=pkind)
            eta_f = (x, y) -> 1.0 + 1.0e3 * exp(-((x - 0.5)^2 + (y - 0.5)^2) / 0.05)
            asm = solve_semquad_stokes_var(ss, qt, eta_f,
                                           (x, y) -> 0.0, (x, y) -> sin(pi * x) * sin(pi * y),
                                           (x, y) -> 0.0, (x, y) -> 0.0;
                                           bc=:free, assemble_only=true)
            vk = make_semquad_vanka(ss, qt, asm.Cu, asm.Cp, asm.Kred, asm.Bs, asm.Bt)
            @test vk isa SemQuadCoupledVanka
            @test vk.npatches == length(qt.leaves)

            nf = size(asm.Kred, 1); nfp = size(asm.Bs, 1)
            u = zeros(Float64, nf); p = zeros(Float64, nfp)
            r0 = hypot(norm(asm.fr), norm(asm.gr))
            semquad_vanka_smooth!(u, p, asm.fr, asm.gr, vk; sweeps=15, omega=0.7)
            r1 = hypot(norm(asm.fr - asm.Kred * u - asm.Bt * p),
                       norm(asm.gr - asm.Bs * u))
            @test isfinite(r1) && r1 < 0.75 * r0
            @test norm(asm.gr - asm.Bs * u) < 1.0e-3 * r0

            # Symmetric sweep continues reducing residual monotonically
            semquad_vanka_smooth!(u, p, asm.fr, asm.gr, vk; sweeps=15, omega=0.7, symmetric=true)
            r2 = hypot(norm(asm.fr - asm.Kred * u - asm.Bt * p),
                       norm(asm.gr - asm.Bs * u))
            @test isfinite(r2) && r2 < 0.6 * r1
            @test norm(asm.gr - asm.Bs * u) < 5.0e-5 * r0
        end
    end
end
