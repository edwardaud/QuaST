# Campaign Y, Stage Y1: All 10 Round-6 P0 Fixes — DG-ALE Bounds Safety,
# Matrix-Free MG Coarsest Sparse Assembly, Extreme VEP/Maxwell/Tosi Limits,
# Latent Advective Source Density Weighting, Solitary Wave Profile, ALE
# Weakening JVP, Core Cooling Cross-Geometry Flux, Eulerian Melting + TwoPhase,
# and Weak-Base / Variable-k / Fixed-Side Energy Budget & Exact Residual (G349)

using Test
using LinearAlgebra
using SparseArrays
using QuaST

@testset "G349 Campaign Y Stage Y1: All 10 Round-6 P0 Fixes" begin

    # =========================================================================
    # (a) V6-P0-01: DG / DG-ALE topology, degree & length guards before @inbounds
    # =========================================================================
    @testset "G349 (a) V6-P0-01 DG & DG-ALE entry validation" begin
        qt = Quadtree(1; cells_x=2, cells_y=2)
        g0 = FreeSurfaceBox(; Lx=1.0, nx=9, top_fun = x -> 0.0)
        g1 = FreeSurfaceBox(; Lx=1.0, nx=9, top_fun = x -> 0.02 * cospi(x))
        sq_p3 = make_semquad(qt, 3; geom=g0)
        sq_p2 = make_semquad(qt, 2; geom=g1)
        dg_p3 = init_dg_field(sq_p3, (x, y) -> 0.5)
        @test_throws ArgumentError advance_dg_field!(
            dg_p3, sq_p3, qt, zeros(sq_p3.N), zeros(sq_p3.N), 0.01; sq_new=sq_p2)
        @test_throws ArgumentError QuaST._advance_dg_field_ale!(
            dg_p3, sq_p3, sq_p2, qt, zeros(sq_p3.N), zeros(sq_p3.N), 0.01)
        # Static Eulerian degree & leaf mismatch guards
        sq_box2 = make_semquad(qt, 2)
        @test_throws ArgumentError advance_dg_field!(
            dg_p3, sq_box2, qt, zeros(sq_box2.N), zeros(sq_box2.N), 0.01)
        qt_ref = deepcopy(qt); refine!(qt_ref, (0, 0, 0)); balance!(qt_ref)
        @test_throws ArgumentError advance_dg_field!(
            dg_p3, sq_p3, qt_ref, zeros(sq_p3.N), zeros(sq_p3.N), 0.01)
        # Axisymmetry mismatch on ALE
        g_ax = AxisymmetricShell(1.22, 2.22; phi_min=-pi/4, phi_max=pi/4)
        sq_ax = make_semquad(qt, 3; geom=g_ax)
        @test_throws ArgumentError QuaST._advance_dg_field_ale!(
            dg_p3, sq_p3, sq_ax, qt, zeros(sq_p3.N), zeros(sq_p3.N), 0.01)
    end

    # =========================================================================
    # (b) V6-P0-02: Matrix-free MG coarsest sparse assembly (zero OOM, 0 k_asm)
    # =========================================================================
    @testset "G349 (b) V6-P0-02 MG coarsest sparse assembly & large level-0" begin
        # 1. Level-0 32x32 box (n1 = 8,450 > 512): previously 18.1 GB dense / 112 s!
        qt32 = Quadtree(0; Lx=1.0, cells_x=32, cells_y=32)
        ss32 = make_semstokes(qt32, 2)
        z2 = (x, y) -> 0.0
        eta_v = (x, y) -> 1.0 + 9.0 * y
        ctx = SolverContext()
        with_solver_context(ctx) do
            k0 = ctx.k_assemblies[]
            # Warmup once (compiles kernel), then measure warm wall time & allocation
            u32, p32, _, _, _ = solve_semquad_stokes_var(
                ss32, qt32, eta_v, z2, (x, y) -> sinpi(x) * sinpi(y), z2, z2;
                bc=:free, linear=:mg, mg_operator=:matrixfree, mg_tol=1.0e-9)
            t0 = time()
            alloc32 = @allocated solve_semquad_stokes_var(
                ss32, qt32, eta_v, z2, (x, y) -> sinpi(x) * sinpi(y), z2, z2;
                bc=:free, linear=:mg, mg_operator=:matrixfree, mg_tol=1.0e-9)
            wall32 = time() - t0
            @test ctx.k_assemblies[] == k0
            @test ctx.last_residual[] < 1.0e-8
            @test all(isfinite, u32) && all(isfinite, p32)
            @test wall32 < 10.0 && alloc32 < 500_000_000  # was 112.8s & 18.1 GB!
        end

        # 2. Realistic fine-base PolarAnnulus 4x32 + 1 AMR level (non-unit Cu path)
        g_pa = PolarAnnulus(1.22, 2.22, 2.0 * pi; seam=:periodic)
        qt_pa = Quadtree(1; Lx=0.125, cells_x=4, cells_y=32, seam=:periodic)
        refine!(qt_pa, (0, 0, 0)); refine!(qt_pa, (0, 0, 1)); balance!(qt_pa)
        ss_pa = make_semstokes(qt_pa, 2; geom=g_pa)
        u_pa, p_pa, _, _, _ = solve_semquad_stokes_var(
            ss_pa, qt_pa, (x, y) -> 1.0 + 5.0 * (hypot(x, y) - 1.22),
            (x, y) -> sin(atan(y, x)) * cos(atan(y, x)),
            (x, y) -> cos(atan(y, x))^2 - 0.5, z2, z2;
            bc=:free, linear=:mg, mg_operator=:matrixfree, mg_tol=1.0e-8)
        @test current_context().last_residual[] < 1.0e-7
        @test all(isfinite, u_pa) && all(isfinite, p_pa)
        # Verify sparse operator matches dense on moderate AMR mapped mesh
        qt_chk = Quadtree(1; Lx=2.0 / 6.0, cells_x=2, cells_y=6, seam=:periodic)
        refine!(qt_chk, (0, 0, 0)); balance!(qt_chk)
        ss_chk = make_semstokes(qt_chk, 2; geom=g_pa)
        asm_c = solve_semquad_stokes_var(ss_chk, qt_chk, (x, y) -> 1.0 + y^2, z2, z2, z2, z2;
                                         bc=:free, assemble_only=true)
        op_c = QuaST.semquad_kop(ss_chk, qt_chk)
        ev_c = QuaST.semquad_eta_field(op_c, (x, y) -> 1.0 + y^2)
        As_c = QuaST._semquad_sparse_operator(op_c, asm_c.Cu, ev_c)
        @test norm(As_c - asm_c.Kred, Inf) <= 1.0e-12 * norm(asm_c.Kred, Inf)
    end

    # =========================================================================
    # (c) V6-P0-03: VEP / Maxwell force / VE softening / VEP VJP extreme limits
    # =========================================================================
    @testset "G349 (c) V6-P0-03 VEP, Maxwell force, softening & VJP overflow-free" begin
        # 1. Cold/stiff finite viscosity: eta_v = 1e160, G = 0, tau_y = 1.0 and 1e150
        rm1 = vep_return_map(0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0e160, 0.0, 1.0, 1.0)
        @test rm1.yielding && isfinite(rm1.beta) && isfinite(rm1.tau_xy) && isfinite(rm1.eta_vep)
        @test abs(rm1.beta - 5.0e-161) / 5.0e-161 < 1.0e-14
        @test abs(rm1.tau_xy - 1.0) < 1.0e-14
        @test abs(rm1.eta_vep - 0.5) < 1.0e-14
        @test abs(rm1.edot_pl - 1.0) < 1.0e-14

        rm2 = vep_return_map(0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0e160, 0.0, 1.0, 1.0e150)
        @test rm2.yielding && abs(rm2.tau_xy - 1.0e150) / 1.0e150 < 1.0e-14
        @test abs(rm2.eta_vep - 5.0e149) / 5.0e149 < 1.0e-14

        # 2. Extreme overflowed trial stress (eta_v = 1e308, eh_xy = 1.0)
        rm3 = vep_return_map(0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0e308, 0.0, 1.0, 1.0)
        @test rm3.yielding && abs(rm3.tau_xy - 1.0) < 1.0e-14 &&
              abs(rm3.eta_vep - 0.5) < 1.0e-14 && abs(rm3.edot_pl - 1.0) < 1.0e-14

        # 3. Rigid-plastic cold limit (eta_v = Inf, G = 0, tau_y = 1.0)
        rm_inf = vep_return_map(0.0, 0.0, 1.0, 0.0, 0.0, 0.0, Inf, 0.0, 1.0, 1.0)
        @test rm_inf.yielding && rm_inf.beta == 0.0 && abs(rm_inf.tau_xy - 1.0) < 1.0e-14 &&
              abs(rm_inf.eta_vep - 0.5) < 1.0e-14 && abs(rm_inf.edot_pl - 1.0) < 1.0e-14

        # 4. vep_stress_invariant scaling across Float64 range
        @test abs(vep_stress_invariant(0.0, 0.0, 1.0e200) - 1.0e200) / 1.0e200 < 1.0e-15
        @test abs(vep_stress_invariant(0.0, 0.0, 1.0e-200) - 1.0e-200) / 1.0e-200 < 1.0e-15
        @test isinf(vep_stress_invariant(Inf, -Inf, 0.0))

        # 5. vep_dissipation extreme limits & energy partition
        d160 = vep_dissipation(0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0e160, 0.0, 1.0, 1.0)
        @test abs(d160.tau_II - 1.0) < 1.0e-14 && abs(d160.phi_irr - 2.0) < 1.0e-14 &&
              abs(d160.p_mech - 2.0) < 1.0e-14

        # 6. maxwell_force_stress eta = Inf (scalar & vector G) + maxwell_stress_step
        sx, sy, sz = maxwell_force_stress([2.0, -1.0], [0.5, 0.25], [1.5, -0.5],
                                          [Inf, 1.0e308], 1.0, 1.0)
        @test !any(isnan, sx) && sx[1] == 2.0 && abs(sx[2] + 1.0) < 1.0e-14
        sxv, _, _ = maxwell_force_stress([2.0, -1.0], [0.0, 0.0], [0.0, 0.0],
                                         [Inf, 1.0e308], 1.0, [1.0, 1.0e308])
        @test sxv[1] == 2.0 && abs(sxv[2] - (-0.5)) < 1.0e-14
        @test abs(maxwell_stress_step(1.0, 0.5, 1.0, 1.0e308, 1.0e308) - (0.5 + 0.5e308)) / 0.5e308 < 1.0e-14
        @test isnan(maxwell_stress_step(1.0, 0.5, 1.0, 1.0, NaN))

        # 7. _ve_soften_eta_factory at e = 0 and e = Inf (scalar G & G_fun)
        mk0 = ((x, y) -> 0.0, (x, y) -> -1.0, nothing)
        s0 = QuaST._ve_soften_eta_factory(mk0, 1.0, 1.0)
        @test s0[1](0.5, 0.5) == 0.0 && s0[2](0.5, 0.5) == -1.0
        s0f = QuaST._ve_soften_eta_factory(mk0, (x, y) -> 1.0, 1.0)
        @test s0f[1](0.5, 0.5) == 0.0 && s0f[2](0.5, 0.5) == -1.0
        mk_inf = ((x, y) -> Inf, (x, y) -> -1.0, nothing)
        si = QuaST._ve_soften_eta_factory(mk_inf, 2.0, 0.5)
        @test si[1](0.5, 0.5) == 1.0 && si[2](0.5, 0.5) == 0.0

        # 8. Overflow-free VEP VJP at eta_v = 1e160 matches exact sensitivities
        vjp = QuaST._vep_return_map_vjp(0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
                                        1.0e160, 0.0, 1.0, 1.0,
                                        1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
        @test isfinite(vjp.g_tau_y) && isfinite(vjp.g_eh_xy) && isfinite(vjp.g_eta_v)
        @test abs(vjp.g_tau_y - 1.5) < 1.0e-14 && abs(vjp.g_eh_xy - (-0.5)) < 1.0e-14
    end

    # =========================================================================
    # (d) V6-P0-04: semquad_deta_tosi overflow/underflow-free across [1e-300, 1e300]
    # =========================================================================
    @testset "G349 (d) V6-P0-04 Tosi analytic derivative across full Float64 range" begin
        tl = TosiLaw()
        eta_nd, _ = semquad_eta_tosi(1.0, 1.0e-160, 0.5, tl)
        de, dT = semquad_deta_tosi(1.0, 1.0e-160, 0.5, tl)
        @test isfinite(eta_nd) && isfinite(de) && isfinite(dT)
        # Exact limit as eps_II -> 0+: eta_lin = exp(-log(1e5)) = 1e-5, sigma_y = 1.0 (or default)
        eta_lin_0 = exp(-log(tl.etaT) * 1.0 + log(tl.etaZ) * 0.5)
        de_lim = (-2.0 * sqrt(2.0) * eta_lin_0^2 / tl.sigma_y) / tl.eta0
        @test abs(de - de_lim) / max(abs(de_lim), 1.0e-30) < 1.0e-12

        # Zero yield stress at tiny eps_II
        tl0 = TosiLaw(; sigma_y=0.0, eta_star=1.0)
        de0, dT0 = semquad_deta_tosi(0.5, 1.0e-170, 0.5, tl0)
        @test de0 == 0.0 && isfinite(dT0)

        # Sweep full dynamic range against finite differences in well-resolved bands
        for e in (1.0e-300, 1.0e-160, 1.0e-40, 1.0e-5, 1.0, 1.0e5, 1.0e40, 1.0e200, 1.0e300)
            de_e, dT_e = semquad_deta_tosi(0.4, e, 0.3, tl)
            @test isfinite(de_e) && isfinite(dT_e) && de_e <= 0.0
        end
        for e in (1.0e-3, 0.1, 1.0, 100.0)
            de_e, dT_e = semquad_deta_tosi(0.4, e, 0.3, tl)
            h_e = e < 1.0e-2 ? (1.0e-3 * e) : (1.0e-5 * e)
            fd_e = (semquad_eta_tosi(0.4, e + h_e, 0.3, tl)[1] -
                    semquad_eta_tosi(0.4, e - h_e, 0.3, tl)[1]) / (2.0 * h_e)
            fd_T = (semquad_eta_tosi(0.4 + 1.0e-6, e, 0.3, tl)[1] -
                    semquad_eta_tosi(0.4 - 1.0e-6, e, 0.3, tl)[1]) / 2.0e-6
            @test abs(de_e - fd_e) / max(abs(fd_e), 1.0e-12) < 1.0e-7
            @test abs(dT_e - fd_T) / max(abs(fd_T), 1.0e-12) < 1.0e-7
        end
    end

    # =========================================================================
    # (e) V6-P0-05: Latent advective source `lat_src` * rho parity across
    #     box, mapped, JVP, discrete adjoint, and exact_residual
    # =========================================================================
    @testset "G349 (e) V6-P0-05 Latent source density weighting (Box/Mapped/JVP/Adjoint)" begin
        pt = PhaseTransition(0.5, 0.08, 0.0, 0.5, 0.4, 0.0)  # slope = 0 -> pure lat_src
        pr = Params(; Ra=1.0e3, H=0.0, latent_L=0.4, latent_mode=:global, bc=:free)
        qt = Quadtree(1; cells_x=2, cells_y=2)
        for g in (CartesianBox(qt), FreeSurfaceBox(; Lx=1.0, nx=9, top_fun = x -> 0.02 * cospi(x)))
            sq = make_semquad(qt, 2; geom=g)
            N = sq.N
            th = [0.1 * sinpi(x) * sinpi(y) for (x, y) in sq.coords]
            ux = zeros(N); uz = fill(0.5, N)
            M1, _, _, F1 = assemble_semquad_energy(sq, qt, pr, ux, uz;
                theta=th, phases=[pt], rho_ref = y -> 1.0)
            M2, _, _, F2 = assemble_semquad_energy(sq, qt, pr, ux, uz;
                theta=th, phases=[pt], rho_ref = y -> 2.0)
            @test norm(M2 - 2.0 * M1, Inf) < 1.0e-14
            if g isa CartesianBox
                @test norm(F2 - 2.0 * F1, Inf) < 1.0e-14
            else
                # Under weak_base, F = F_base_diff (independent of rho) + F_adv_lat (linear in rho)
                _, _, _, F0 = assemble_semquad_energy(sq, qt, pr, zeros(N), zeros(N);
                    theta=th, phases=[pt], rho_ref = y -> 1.0)
                @test norm((F2 - F0) - 2.0 * (F1 - F0), Inf) < 1.0e-13
            end
        end

        # Verify JVP & discrete adjoint with slope != 0 + rho_heating=true + phases
        pt_s = PhaseTransition(0.5, 0.1, 0.5, 0.5, 0.25, 0.0)
        ss = make_semstokes(qt, 2); sq = ss.su; N = sq.N
        pr_a = Params(; Ra=200.0, H=0.5, rho_heating=true, rho_cp=true,
                      latent_L=0.25, latent_mode=:global, eta_law=:const, bc=:free)
        mk = (th, u, p) -> ((x, y) -> 1.0, nothing, nothing)
        th0 = [0.08 * sinpi(x) * sinpi(y) for (x, y) in sq.coords]
        d = [0.05 * sinpi(x) * sinpi(y) for (x, y) in sq.coords]
        dts = [0.01, 0.01]
        dPhi = (n, st) -> n == 2 ? (zeros(2N), zeros(ss.sp.N), st.theta) : (zeros(2N), zeros(ss.sp.N), zeros(N))
        for lsch in (:lagged, :implicit)
            rev = solve_semquad_adjoint_revolve(ss, qt, pr_a, th0, dts, mk, dPhi;
                snaps=2, phases=[pt_s], latent_scheme=lsch, tol=1.0e-12, newton_tol=1.0e-12)
            fwd(t_in) = begin
                r = solve_semquad_adjoint_revolve(ss, qt, pr_a, t_in, dts, mk, dPhi;
                    snaps=2, phases=[pt_s], latent_scheme=lsch, tol=1.0e-12, newton_tol=1.0e-12)
                0.5 * dot(r.final_state.theta, r.final_state.theta)
            end
            eps = 1.0e-6
            fd = (fwd(th0 .+ eps .* d) - fwd(th0 .- eps .* d)) / (2.0 * eps)
            adj = dot(rev.grad_theta0, d)
            @test abs(adj - fd) / max(abs(fd), 1.0e-30) < 1.0e-7
        end
    end

    # =========================================================================
    # (f) V6-P0-06: solitary_wave_profile smooth across A in [1.1, 500]
    # =========================================================================
    @testset "G349 (f) V6-P0-06 Solitary wave profile smooth & ODE exact for A >= 20" begin
        phi0 = 0.01
        for A in (1.1, 2.0, 10.0, 20.0, 50.0, 100.0, 500.0)
            @test abs(solitary_wave_profile(0.5, 0.0; phi0=phi0, A=A, delta_c=1.0, w0=1.0, y0=0.5) - A * phi0) < 1.0e-14
            # Previously clipped at z = 38.29 for A = 100 (99% cliff!)
            if A == 100.0
                p38 = solitary_wave_profile(38.5, 0.0; phi0=phi0, A=100.0, delta_c=1.0, w0=1.0, y0=0.5)
                p39 = solitary_wave_profile(39.0, 0.0; phi0=phi0, A=100.0, delta_c=1.0, w0=1.0, y0=0.5)
                @test p38 > 0.90 && p39 > 0.90 && abs(p38 - p39) < 0.02
            end
            # Check exact ODE (df/dz)^2 == (2/(2A+1)) * (A - f) * (f - 1)^2 / f^2 at mid-flank
            pref = sqrt(0.5 * (2.0 * A + 1.0))
            z_mid = pref * sqrt(A - 1.0)
            h = 1.0e-5 * max(1.0, z_mid)
            fm = solitary_wave_profile(0.5 + z_mid, 0.0; phi0=phi0, A=A, delta_c=1.0, w0=1.0, y0=0.5) / phi0
            fp = solitary_wave_profile(0.5 + z_mid + h, 0.0; phi0=phi0, A=A, delta_c=1.0, w0=1.0, y0=0.5) / phi0
            fn = solitary_wave_profile(0.5 + z_mid - h, 0.0; phi0=phi0, A=A, delta_c=1.0, w0=1.0, y0=0.5) / phi0
            dfdz = (fp - fn) / (2.0 * h)
            rhs_ode = (2.0 / (2.0 * A + 1.0)) * (A - fm) * (fm - 1.0)^2 / (fm * fm)
            @test abs(dfdz * dfdz - rhs_ode) / max(rhs_ode, 1.0e-12) < 1.0e-7
            # Monotonic decay across full half-width into seamless tail
            z_tail = 2.0 * pref * (sqrt(A - 1.0) + (21.0 + 0.5 * max(0.0, log(A - 1.0))) / sqrt(A - 1.0))
            zs = range(0.0, z_tail; length=40)
            vals = [solitary_wave_profile(0.5 + z, 0.0; phi0=phi0, A=A, delta_c=1.0, w0=1.0, y0=0.5) for z in zs]
            @test all(i -> vals[i] >= vals[i + 1] - 1.0e-15, 1:(length(vals) - 1))
            @test vals[end] == phi0
        end
    end

    # =========================================================================
    # (g) V6-P0-07: ALE weakening JVP d(rW)/du exact vs FD (+ eta_soft parity)
    # =========================================================================
    @testset "G349 (g) V6-P0-07 ALE weakening JVP exact vs centered FD" begin
        qt = Quadtree(1; cells_x=2, cells_y=2)
        g0 = FreeSurfaceBox(; Lx=1.0, nx=9, top_fun = x -> 0.01 * cospi(x))
        ss0 = make_semstokes(qt, 2; geom=g0); sq0 = ss0.su
        N = sq0.N; Np = ss0.sp.N; lvs = Set(qt.leaves)
        pr = Params(; Ra=1.0e4, eta_law=:const, eta_min=1.0e-4, yield_c=0.1, yield_phi=0.0,
                    weak_f=0.5, weak_eps_ref=1.0, weak_mode=:rate, bc=:free)
        th = [0.2 * sinpi(x) * sinpi(y) for (x, y) in sq0.coords]
        ux = [sinpi(x) * cospi(y) for (x, y) in sq0.coords]
        uz = [-cospi(x) * sinpi(y) for (x, y) in sq0.coords]
        uf = vcat(ux, uz); pv = zeros(Np); chi = fill(0.1, N)
        uxm = zeros(N); uzm = [0.05 * y for (_, y) in sq0.coords]
        mk = (th_, u_, p_, c_) -> begin
            ef = (x, y) -> begin
                ed = semquad_strain_rate_at(sq0, u_[1:N], u_[(N + 1):(2N)], x, y, lvs)
                pq = QuaST._semquad_eval_at(ss0.sp, p_, x, y, lvs)
                cv = QuaST._semquad_eval_at(sq0, c_, x, y, lvs)
                semquad_visco_plastic_eta(0.5, y, ed, pq, cv, pr)
            end
            (ef, (x, y) -> 0.0, nothing, nothing, nothing)
        end
        hooks = QuaST._NewtonALEHooks((ux_, uz_) -> (uxm, uzm),
                                      (ux_, uz_, dux_, duz_) -> (zeros(N), zeros(N)))
        ctx = QuaST._semquad_step_residual_ctx(ss0, qt, pr, th, th, th, uf, pv, mk, lvs;
            dt=0.01, dt_prev=0.01, firststep=true, advection=:skew,
            chi=chi, chi_n=chi, chi_nm1=chi, ale_hooks=hooks)
        Mv = semquad_mass(sq0)
        nf = size(ctx.sys.Cu, 2); nfp = size(ctx.sys.Cp, 2)
        nt = length(ctx.parts.free); nw = length(ctx.partsW.free)
        v = zeros(nf + nfp + nt + nw); v[1:nf] .= 0.1
        jv = QuaST.semquad_step_jvp(ctx, th, uf, v, Mv; N=N, sq=sq0, q=ss0.q, pr=pr,
            advection=:skew, Kred=ctx.sys.Kred, ale_hooks=hooks)
        eps = 1.0e-6
        du_full = ctx.sys.Cu * v[1:nf]
        cp = QuaST._semquad_step_residual_ctx(ss0, qt, pr, th, th, th, uf .+ eps .* du_full, pv, mk, lvs;
            dt=0.01, dt_prev=0.01, firststep=true, advection=:skew,
            chi=chi, chi_n=chi, chi_nm1=chi, ale_hooks=hooks)
        cm = QuaST._semquad_step_residual_ctx(ss0, qt, pr, th, th, th, uf .- eps .* du_full, pv, mk, lvs;
            dt=0.01, dt_prev=0.01, firststep=true, advection=:skew,
            chi=chi, chi_n=chi, chi_nm1=chi, ale_hooks=hooks)
        fd_r = (QuaST.semquad_step_residual(cp, th) .- QuaST.semquad_step_residual(cm, th)) ./ (2.0 * eps)
        jw_sl = (nf + nfp + nt + 1):(nf + nfp + nt + nw)
        @test norm(jv[jw_sl] .- fd_r[jw_sl]) / norm(fd_r[jw_sl]) < 1.0e-8
    end

    # =========================================================================
    # (h) V6-P0-08: _w5_cmb_mean_flux & _nu_pair_defined across geometries
    # =========================================================================
    @testset "G349 (h) V6-P0-08 CMB mean flux & _nu_pair_defined" begin
        qt_b = Quadtree(0; Lx=1.0, cells_x=2, cells_y=2)
        g_fsb = FreeSurfaceBox(; Lx=1.0, nx=9, top_fun = x -> 0.0)
        sq_fsb = make_semquad(qt_b, 2; geom=g_fsb)
        for H_v in (0.0, 1.0, 3.0)
            pr = Params(; Ra=1.0e3, H=H_v, bc=:free)
            th = zeros(sq_fsb.N)
            @test QuaST._nu_pair_defined(g_fsb, pr)
            _, Nub = semquad_nu_walls(sq_fsb, qt_b, th, pr)
            q_cmb = QuaST._w5_cmb_mean_flux(g_fsb, pr, sq_fsb, th, Nub)
            @test abs(q_cmb - (1.0 - 0.5 * H_v)) < 1.0e-12
            # With variable k = 2.0
            prk = Params(; Ra=1.0e3, H=H_v, k_fun=(x, y) -> 2.0, bc=:free)
            _, Nubk = semquad_nu_walls(sq_fsb, qt_b, th, prk)
            @test abs(QuaST._w5_cmb_mean_flux(g_fsb, prk, sq_fsb, th, Nubk) - 2.0 * (1.0 - 0.5 * H_v)) < 1.0e-12
        end

        # Annulus H < H_crit and H > H_crit (Nub = NaN fallback -> exact negative heating flux)
        g_fsa = FreeSurfaceAnnulus(; R0=1.22, R1=2.22, Phi=2.0 * pi, nphi=17, seam=:periodic)
        qt_a = Quadtree(0; Lx=0.25, cells_x=2, cells_y=8, seam=:periodic)
        sq_a = make_semquad(qt_a, 2; geom=g_fsa)
        pr_lo = Params(; Ra=1.0e3, H=1.0, bc=:free)
        @test QuaST._nu_pair_defined(g_fsa, pr_lo)
        _, Nub_lo = semquad_nu_walls(sq_a, qt_a, zeros(sq_a.N), pr_lo)
        @test abs(QuaST._w5_cmb_mean_flux(g_fsa, pr_lo, sq_a, zeros(sq_a.N), Nub_lo) -
                  QuaST.semquad_base_wall_refs(pr_lo, g_fsa)[1]) < 1.0e-12
        pr_hi = Params(; Ra=1.0e3, H=3.0, bc=:free)
        @test !QuaST._nu_pair_defined(g_fsa, pr_hi)
        q_hi = QuaST._w5_cmb_mean_flux(g_fsa, pr_hi, sq_a, zeros(sq_a.N), NaN)
        @test q_hi < 0.0 && abs(q_hi - QuaST.semquad_base_wall_refs(pr_hi, g_fsa)[1]) < 1.0e-3
    end

    # =========================================================================
    # (i) V6-P0-09: Eulerian melting_model + TwoPhaseModel + comp_ev / dg_fields
    # =========================================================================
    @testset "G349 (i) V6-P0-09 Eulerian melting + TwoPhase + comp_ev/dg_fields" begin
        qt = Quadtree(1; cells_x=2, cells_y=2); sq = make_semquad(qt, 2)
        sc = MantleScales()
        mm20 = KatzMeltingModel(; alpha_melt=20.0)
        mm0 = KatzMeltingModel(; alpha_melt=0.0)
        tp0 = TwoPhaseModel(; mode=:split, k0=1.0e-2, eta_f=1.0, eta_s=1.0, alpha_melt=0.0)
        tp10 = TwoPhaseModel(; mode=:split, k0=1.0e-2, eta_f=1.0, eta_s=1.0, alpha_melt=10.0)
        pr = Params(; Ra=1.0e3, bc=:free, eta_law=:const)
        th0 = [0.05 * sinpi(x) * sinpi(y) for (x, y) in sq.coords]
        phi0 = fill(0.05, sq.N)
        # 1. Previously crashed with BoundsError at index [0] on comp_ev_fields & dg_fields!
        r_ev = run_semquad_simulation(qt, pr, th0; p=2, maxsteps=1, dt0=1.0e-3, tstop=1.0e-3,
            melting_model=mm20, melting_scales=sc, two_phase=tp0, porosity0=phi0,
            comp_ev_fields=[fill(0.5, sq.N)], linear=:direct)
        r_dg = run_semquad_simulation(qt, pr, th0; p=2, maxsteps=1, dt0=1.0e-3, tstop=1.0e-3,
            melting_model=mm20, melting_scales=sc, two_phase=tp0, porosity0=phi0,
            dg_fields=[init_dg_field(sq, (x, y) -> 0.5)], linear=:direct)
        r_ref = run_semquad_simulation(qt, pr, th0; p=2, maxsteps=1, dt0=1.0e-3, tstop=1.0e-3,
            melting_model=mm20, melting_scales=sc, two_phase=tp0, porosity0=phi0, linear=:direct)
        r_no_alpha = run_semquad_simulation(qt, pr, th0; p=2, maxsteps=1, dt0=1.0e-3, tstop=1.0e-3,
            melting_model=mm0, melting_scales=sc, two_phase=tp0, porosity0=phi0, linear=:direct)
        @test r_ev.steps == 1 && r_dg.steps == 1
        @test maximum(abs.(r_ev.ux .- r_ref.ux)) < 1.0e-13
        @test maximum(abs.(r_dg.ux .- r_ref.ux)) < 1.0e-13
        # Melt weakening genuinely reduces viscosity -> higher velocity than alpha_melt=0
        @test norm(r_ev.ux) > 1.5 * norm(r_no_alpha.ux)
        # 2. Zero double-application when TwoPhaseModel.alpha_melt > 0 as well
        r_both = run_semquad_simulation(qt, pr, th0; p=2, maxsteps=1, dt0=1.0e-3, tstop=1.0e-3,
            melting_model=mm20, melting_scales=sc, two_phase=tp10, porosity0=phi0,
            comp_ev_fields=[fill(0.5, sq.N)], linear=:direct)
        r_tp_only = run_semquad_simulation(qt, pr, th0; p=2, maxsteps=1, dt0=1.0e-3, tstop=1.0e-3,
            melting_model=mm0, melting_scales=sc, two_phase=tp10, porosity0=phi0,
            comp_ev_fields=[fill(0.5, sq.N)], linear=:direct)
        @test maximum(abs.(r_both.ux .- r_tp_only.ux)) < 1.0e-14
        @test maximum(abs.(r_both.uz .- r_tp_only.uz)) < 1.0e-14
    end

    # =========================================================================
    # (j) V6-P0-10: Exact energy budget & residual on weak_base, k_fun,
    #     side_thermal=:fixed, and Neumann/Robin walls
    # =========================================================================
    @testset "G349 (j) V6-P0-10 heat_budget & exact_residual Green's identity" begin
        qt = Quadtree(0; Lx=1.0, cells_x=4, cells_y=4)
        # 1. FreeSurfaceBox H = 4.0 exact steady theta == 0 -> flux = -4, heating = +4, R = 0
        g_fsb = FreeSurfaceBox(; Lx=1.0, nx=9, top_fun = x -> 0.0)
        sq_fsb = make_semquad(qt, 2; geom=g_fsb); zb = zeros(sq_fsb.N)
        pr4 = Params(; Ra=1.0e3, H=4.0, bc=:free)
        bud4 = semquad_heat_budget(sq_fsb, qt, pr4, zb; ux=zb, uz=zb)
        ex4 = semquad_exact_residual(sq_fsb, qt, pr4, zb, zb, zb, zb, zb, 0.05, 0.05, true, nothing)
        @test abs(bud4.flux - (-4.0)) < 1.0e-12
        @test abs(bud4.heating - 4.0) < 1.0e-12
        @test abs(ex4.R) < 1.0e-12 && abs(ex4.R_over_A) < 1.0e-12

        # 2. CartesianBox with k_fun = 2.0 (constant) -> pointwise residual converges at O(h^2)
        sq_b = make_semquad(qt, 2); z_b = zeros(sq_b.N)
        pr_k2 = Params(; Ra=1.0e3, H=2.0, k_fun=(x, y) -> 2.0, bc=:free)
        th_k2 = solve_semquad_energy(sq_b, qt, pr_k2, z_b, z_b, z_b, z_b, 0.05, 0.05, true; advection=:skew)
        ex_k2 = semquad_exact_residual(sq_b, qt, pr_k2, th_k2, z_b, z_b, z_b, z_b, 0.05, 0.05, true, nothing; advection=:skew)
        @test abs(ex_k2.R_over_A) < 0.06  # was O(1) = 0.5394!
        # Refine once to verify clean O(h^2) convergence of pointwise Dirichlet residual -> 0
        qt8 = Quadtree(0; Lx=1.0, cells_x=8, cells_y=8); sq8 = make_semquad(qt8, 2); z8 = zeros(sq8.N)
        th8 = solve_semquad_energy(sq8, qt8, pr_k2, z8, z8, z8, z8, 0.05, 0.05, true; advection=:skew)
        ex8 = semquad_exact_residual(sq8, qt8, pr_k2, th8, z8, z8, z8, z8, 0.05, 0.05, true, nothing; advection=:skew)
        @test abs(ex8.R_over_A) < 0.35 * abs(ex_k2.R_over_A)

        # 3. side_thermal = :fixed with corner-continuous BCs (all 4 walls T=0, H=2 ->
        #    large side-wall heat loss!) converges cleanly to 0 under refinement
        pr_sf = Params(; Ra=1.0e3, H=2.0, Twall_top=0.0, Twall_bot=0.0,
                       side_thermal=:fixed, Twall_left=0.0, Twall_right=0.0, bc=:free)
        th_sf4 = solve_semquad_energy(sq_b, qt, pr_sf, z_b, z_b, z_b, z_b, 0.5, 0.5, true; advection=:skew)
        ex_sf4 = semquad_exact_residual(sq_b, qt, pr_sf, th_sf4, z_b, z_b, z_b, z_b, 0.5, 0.5, true, nothing; advection=:skew)
        th_sf8 = solve_semquad_energy(sq8, qt8, pr_sf, z8, z8, z8, z8, 0.5, 0.5, true; advection=:skew)
        ex_sf8 = semquad_exact_residual(sq8, qt8, pr_sf, th_sf8, z8, z8, z8, z8, 0.5, 0.5, true, nothing; advection=:skew)
        @test abs(ex_sf8.R_over_A) < 0.4 * abs(ex_sf4.R_over_A) && abs(ex_sf8.R_over_A) < 0.08
        # Also verify mapped FreeSurfaceBox with side_thermal = :fixed includes side-wall flux
        th_fssf = solve_semquad_energy(sq_fsb, qt, pr_sf, zb, zb, zb, zb, 0.5, 0.5, true; advection=:skew)
        ex_fssf = semquad_exact_residual(sq_fsb, qt, pr_sf, th_fssf, zb, zb, zb, zb, 0.5, 0.5, true, nothing; advection=:skew)
        @test abs(ex_fssf.R_over_A - ex_sf4.R_over_A) < 1.0e-11

        # 4. All-Neumann (both weak_base=false and weak_base=true) closes to machine precision!
        for pr_n in (
            Params(; Ra=1.0e3, H=2.0, top_thermal=:flux, bot_thermal=:flux, qwall_top=1.5, qwall_bot=-0.5, bc=:free),
            Params(; Ra=1.0e3, H=2.0, k_fun=(x, y) -> 1.5, top_thermal=:flux, bot_thermal=:flux, qwall_top=1.5, qwall_bot=-0.5, bc=:free),
        )
            th_n = solve_semquad_energy(sq_b, qt, pr_n, z_b, z_b, z_b, z_b, 0.05, 0.05, true; advection=:skew)
            ex_n = semquad_exact_residual(sq_b, qt, pr_n, th_n, z_b, z_b, z_b, z_b, 0.05, 0.05, true, nothing; advection=:skew)
            @test abs(ex_n.R) < 1.0e-12
        end
        # Mapped FreeSurfaceBox all-Neumann
        pr_fsn = Params(; Ra=1.0e3, H=2.0, top_thermal=:flux, bot_thermal=:flux, qwall_top=1.5, qwall_bot=-0.5, bc=:free)
        th_fsn = solve_semquad_energy(sq_fsb, qt, pr_fsn, zb, zb, zb, zb, 0.05, 0.05, true; advection=:skew)
        ex_fsn = semquad_exact_residual(sq_fsb, qt, pr_fsn, th_fsn, zb, zb, zb, zb, 0.05, 0.05, true, nothing; advection=:skew)
        @test abs(ex_fsn.R) < 1.0e-11
    end
end
