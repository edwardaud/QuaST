# G335: Campaign U Stage U1 — historical gate recovery, --check-bounds=yes
# safety, Campaign S/T regression closure (ALE CG/DG, O(N) BFS limiter,
# Saad GMRES breakdown, adjoint t_eval & K_extra transpose, Newton-FSSA
# dissipation JVP).

using Test
using LinearAlgebra
using SparseArrays
using QuaST

@testset "G335 Campaign U Stage U1: regressions, bounds safety & ALE/MG/adjoint fixes" begin
    # -------------------------------------------------------------------------
    # (a) V3-P0-01: CartesianBox assemble_semquad_energy_latent_jvp (static + ALE)
    # -------------------------------------------------------------------------
    @testset "(a) CartesianBox energy_latent_jvp static & ALE (V3-P0-01)" begin
        qt = Quadtree(2; cells_x=2, cells_y=2)
        for _ in 1:1, lf in collect(qt.leaves); refine!(qt, lf); end
        sq = make_semquad(qt, 2)
        N = sq.N
        pr = Params(Ra=1.0e4, eta_law=:const, latent_L=0.05, latent_mode=:global)
        pt = PhaseTransition(0.5, 0.15, 0.5, 0.1, 0.0, 0.05, nothing)
        phases = [pt]
        th = [0.1 * sinpi(x) * sinpi(y) for (x, y) in sq.coords]
        dth = [0.05 * cospi(x) * sinpi(y) for (x, y) in sq.coords]
        ux = [sinpi(x) * cospi(y) for (x, y) in sq.coords]
        uz = [-cospi(x) * sinpi(y) for (x, y) in sq.coords]
        uxm = [0.2 * sinpi(x) for (x, y) in sq.coords]
        uzm = [0.1 * y * (1.0 - y) for (x, y) in sq.coords]

        xs_fs = collect(range(0.0, 1.0; length=9))
        g_fs = FreeSurfaceBox(1.0, xs_fs, [0.02 * cospi(2.0 * x) for x in xs_fs])
        sq_fs = make_semquad(qt, 2; geom=g_fs)
        for adv in (:galerkin, :skew, :conservative)
            Md0, Cd0, F0 = QuaST.assemble_semquad_energy_latent_jvp(
                sq, qt, pr, phases, dth, th, ux, uz; advection=adv)
            @test all(isfinite, Md0) && all(isfinite, Cd0) && all(isfinite, F0)
            @test norm(Md0) > 0.0 && norm(Cd0) > 0.0
            # Verify derivative matches finite difference of assemble_semquad_energy
            eps_fd = 1.0e-7
            Mp, _, Cp, Fp = assemble_semquad_energy(
                sq, qt, pr, ux, uz; advection=adv, theta=th,
                theta_lat=th .+ eps_fd .* dth, phases=phases)
            Mm, _, Cm, Fm = assemble_semquad_energy(
                sq, qt, pr, ux, uz; advection=adv, theta=th,
                theta_lat=th .- eps_fd .* dth, phases=phases)
            dM_fd = (Mp - Mm) / (2.0 * eps_fd)
            dC_fd = (Cp - Cm) / (2.0 * eps_fd)
            dF_fd = (Fp - Fm) / (2.0 * eps_fd)
            @test norm(Md0 - dM_fd) / max(norm(dM_fd), 1.0e-12) < 1.0e-6
            @test norm(Cd0 - dC_fd) / max(norm(dC_fd), 1.0e-12) < 1.0e-6
            @test norm(F0 - dF_fd) / max(norm(dF_fd), 1.0e-12) < 1.0e-6

            # Mapped ALE path with nonzero mesh velocity on FreeSurfaceBox
            MdA, CdA, FA = QuaST.assemble_semquad_energy_latent_jvp(
                sq_fs, qt, pr, phases, dth, th, ux, uz;
                advection=adv, ux_mesh=uxm, uz_mesh=uzm)
            MpA, _, CpA, FpA = assemble_semquad_energy(
                sq_fs, qt, pr, ux, uz; advection=adv, theta=th,
                theta_lat=th .+ eps_fd .* dth, phases=phases,
                ux_mesh=uxm, uz_mesh=uzm)
            MmA, _, CmA, FmA = assemble_semquad_energy(
                sq_fs, qt, pr, ux, uz; advection=adv, theta=th,
                theta_lat=th .- eps_fd .* dth, phases=phases,
                ux_mesh=uxm, uz_mesh=uzm)
            dCA_fd = (CpA - CmA) / (2.0 * eps_fd)
            @test norm(CdA - dCA_fd) / max(norm(dCA_fd), 1.0e-12) < 1.0e-6
            @test all(isfinite, MdA) && all(isfinite, FA)
        end
    end

    # -------------------------------------------------------------------------
    # (b) V3-P1-01: bounds safety guards (Vanka, tracer stress, kop 2-D box/boz)
    # -------------------------------------------------------------------------
    @testset "(b) Memory-safety length guards & 2-D kop scratch (V3-P1-01)" begin
        qt = Quadtree(2; cells_x=2, cells_y=2)
        ss = make_semstokes(qt, 2)
        z2 = (x, y) -> 0.0
        asm = solve_semquad_stokes_var(ss, qt, (x, y) -> 1.0, z2, z2, z2, z2;
                                       bc=:free, assemble_only=true)
        vk = make_semquad_vanka(ss, qt, asm.Cu, asm.Cp, asm.Kred, asm.Bs, asm.Bt)
        u_ok = zeros(vk.nf); p_ok = zeros(vk.nfp)
        fu_ok = zeros(vk.nf); fp_ok = zeros(vk.nfp)
        @test_throws ArgumentError semquad_vanka_smooth!(u_ok, p_ok, zeros(1), fp_ok, vk)
        @test_throws ArgumentError semquad_vanka_smooth!(u_ok, p_ok, fu_ok, zeros(1), vk)
        semquad_vanka_smooth!(u_ok, p_ok, fu_ok, fp_ok, vk; sweeps=1)
        @test all(isfinite, u_ok) && all(isfinite, p_ok)

        sw = init_tracers(ss.su, (x, y) -> 0.0; per_leaf=4, seed=1, track_stress=true)
        np = length(sw)
        ux0 = zeros(ss.su.N); uz0 = zeros(ss.su.N)
        @test_throws ArgumentError advance_tracer_stress!(sw, ss.su, ux0, uz0, 1.0e-3, ones(1), 10.0)
        @test_throws ArgumentError advance_tracer_stress!(sw, ss.su, ux0, uz0, 1.0e-3, 1.0, ones(1))
        @test_throws ArgumentError advance_tracer_stress!(sw, ss.su, ux0, uz0, 1.0e-3, 1.0, 10.0; tau_y_eval=ones(1))
        @test_throws ArgumentError advance_tracer_stress!(sw, ss.su, ux0, uz0, 1.0e-3, 1.0, 10.0; eta_damper=ones(1))
        advance_tracer_stress!(sw, ss.su, ux0, uz0, 1.0e-3, ones(np), fill(10.0, np))
        @test all(isfinite, sw.txx)

        # Verify SemQuadKScratch box/boz are 2-D matrices (safe under --check-bounds=yes)
        scr = QuaST.SemQuadKScratch(3, 4; mapped=true)
        @test scr.box isa Matrix{Float64} && size(scr.box) == (QuaST.SEMQUAD_KBLK, 9)
        @test scr.boz isa Matrix{Float64} && size(scr.boz) == (QuaST.SEMQUAD_KBLK, 9)
        # Matrix-free Stokes on Box & PolarAnnulus
        u_b, _, _, _, _ = solve_semquad_stokes_var(
            ss, qt, (x, y) -> 1.0, z2, (x, y) -> sinpi(x) * sinpi(y), z2, z2;
            bc=:free, linear=:mg, mg_operator=:matrixfree, mg_tol=1.0e-8)
        @test all(isfinite, u_b)
        qt_a = Quadtree(2; cells_x=2, cells_y=6, seam=:periodic)
        g_a = PolarAnnulus(1.22, 2.22, 2.0 * pi; seam=:periodic)
        ss_a = make_semstokes(qt_a, 2; geom=g_a)
        u_a, _, _, _, _ = solve_semquad_stokes_var(
            ss_a, qt_a, (x, y) -> 1.0, (x, y) -> cos(atan(y, x)), (x, y) -> sin(atan(y, x)),
            z2, z2; bc=:free, linear=:mg, mg_operator=:matrixfree, mg_tol=1.0e-8)
        @test all(isfinite, u_a)
    end

    # -------------------------------------------------------------------------
    # (c) V3-P0-02/03 & V3-P1-04/05/06/08: Two-mesh CG ALE, harmonic, BDF2, 2-phase
    # -------------------------------------------------------------------------
    @testset "(c) Two-mesh CG ALE (rho_fun/harmonic/post-AMR/accel-BDF2/2-phase)" begin
        qt = Quadtree(2; cells_x=4, cells_y=4)
        xs = collect(range(0.0, 1.0; length=17))
        # Natural cubic spline is exact for linear slope top_h(x) = a * (2x - 1),
        # so Q2 nodal velocity uz = (y_next - y_cur)/dt matches boundary motion w_mesh
        # identically at every quadrature point!
        g0 = FreeSurfaceBox(1.0, xs, zeros(17); spline_bc=:natural)
        g1 = FreeSurfaceBox(1.0, xs, [0.04 * (2.0 * x - 1.0) for x in xs]; spline_bc=:natural)
        g2 = FreeSurfaceBox(1.0, xs, [0.10 * (2.0 * x - 1.0) for x in xs]; spline_bc=:natural)  # accelerating!
        sq0 = make_semquad(qt, 2; geom=g0)
        sq1 = make_semquad(qt, 2; geom=g1)
        sq2 = make_semquad(qt, 2; geom=g2)
        N = sq0.N
        fd = make_fedata(2, 1)

        # V3-P0-02: _ale_cg_mass_matrix with rho_fun and energy with refstate rho_ref_weight
        rho_f = (x, y) -> 1.0 + 0.4 * sinpi(x)^2
        C0 = [0.2 + 0.6 * sinpi(x)^2 * sinpi(y)^2 for (x, y) in sq0.coords]
        dt = 0.05
        ux0 = zeros(N); uz0 = [(sq1.coords[i][2] - sq0.coords[i][2]) / dt for i in 1:N]
        C1 = solve_semquad_composition_ev(sq0, qt, C0, C0, ux0, uz0, dt, dt, true;
                                          ev=0.0, advection=:conservative,
                                          clamp_bounds=nothing, rho_fun=rho_f, sq_next=sq1)
        M0 = QuaST._ale_cg_mass_matrix(sq0, fd; rho_fun=rho_f)
        M1 = QuaST._ale_cg_mass_matrix(sq1, fd; rho_fun=rho_f)
        @test abs(sum(M1 * C1) - sum(M0 * C0)) / sum(M0 * C0) < 1.0e-12

        rs = SemRefState(Tsurf=0.1, alpha=1.0, cp=1.0, g=1.0, rho0=1.0,
                         rho_fun=h -> 1.0 + 0.3 * (1.0 - h))
        pr_ala = Params(Ra=1.0e4, eta_law=:const, refstate=rs, rho_ref_weight=true)
        th0 = [0.05 * sinpi(x) * sinpi(y) for (x, y) in sq0.coords]
        th1 = solve_semquad_energy(sq0, qt, pr_ala, th0, th0, ux0, uz0, dt, dt, true;
                                   advection=:conservative, sq_next=sq1)
        @test all(isfinite, th1)

        # V3-P0-03 & V3-P1-06: harmonic FreeSurfaceBox/Annulus _fs_blend_geom + GCL + grain TR-BDF2
        gh0 = FreeSurfaceBox(1.0, xs, zeros(17); ale_smoothing=:laplace, ny_h=11)
        gh1 = FreeSurfaceBox(1.0, xs, [0.05 * cospi(2.0 * x) for x in xs]; ale_smoothing=:laplace, ny_h=11)
        ghm = QuaST._fs_blend_geom(gh0, gh1, 0.5)
        @test ghm.harmonic !== nothing && length(ghm.harmonic.t_knots) == 11

        phis = collect(range(0.0, 2.0 * pi; length=17))
        ga0 = FreeSurfaceAnnulus(1.22, 2.22, 2.0 * pi, phis, zeros(17);
                                 seam=:periodic, ale_smoothing=:weighted_laplace, nr_h=9)
        ga1 = FreeSurfaceAnnulus(1.22, 2.22, 2.0 * pi, phis, [0.02 * cos(2.0 * ph) for ph in phis];
                                 seam=:periodic, ale_smoothing=:weighted_laplace, nr_h=9)
        gam = QuaST._fs_blend_geom(ga0, ga1, 0.5)
        @test gam.harmonic !== nothing && length(gam.harmonic.s_knots) == 9

        sqh0 = make_semquad(qt, 2; geom=gh0)
        sqh1 = make_semquad(qt, 2; geom=gh1)
        pr_g = Params(Ra=1.0e4, eta_law=:const)
        gd0 = fill(1.0, sqh0.N)
        gd1 = solve_semquad_grain_size(sqh0, qt, pr_g, gd0, gd0, zeros(sqh0.N),
                                       zeros(sqh0.N), zeros(sqh0.N), dt, dt, true;
                                       adv_scheme=:bdf2, ev=0.0, sq_next=sqh1)
        @test maximum(abs, gd1 .- 1.0) < 1.0e-12

        # V3-P1-06: harmonic FreeSurfaceBox constant-T discrete GCL with nonzero grad(Tbar)
        # (insulated flux walls: < 1e-13 vs old 1.02e-4!)
        pr_iso = Params(Ra=1.0e4, eta_law=:const, Twall_top=0.0, Twall_bot=1.0, H=0.0,
                        top_thermal=:flux, bot_thermal=:flux)
        Tbar_h0 = [semquad_base_T(pr_iso, gh0, x, y) for (x, y) in sqh0.coords]
        Tbar_h1 = [semquad_base_T(pr_iso, gh1, x, y) for (x, y) in sqh1.coords]
        th_iso0 = 0.5 .- Tbar_h0
        th_iso1 = solve_semquad_energy(sqh0, qt, pr_iso, th_iso0, th_iso0,
                                       zeros(sqh0.N), zeros(sqh0.N), dt, dt, true;
                                       advection=:galerkin, sq_next=sqh1)
        @test maximum(abs, (th_iso1 .+ Tbar_h1) .- 0.5) < 1.0e-12

        # V3-P1-04: post-AMR BDF2 with firststep=false, sq_prev=nothing falls back to BE & conserves mass
        C_postamr = solve_semquad_composition_ev(sq0, qt, ones(N), ones(N), ux0, uz0, dt, dt, false;
                                                 ev=0.0, advection=:conservative,
                                                 clamp_bounds=nothing, sq_next=sq1, sq_prev=nothing)
        M0u = QuaST._ale_cg_mass_matrix(sq0, fd)
        M1u = QuaST._ale_cg_mass_matrix(sq1, fd)
        @test abs(sum(M1u * C_postamr) - sum(M0u * ones(N))) / sum(M0u * ones(N)) < 1.0e-13

        # V3-P1-05: accelerating moving boundary 3-mesh BDF2 with paired (ux_prev, uz_prev)
        ux_s0 = zeros(N)
        uz_s0 = [(sq1.coords[i][2] - sq0.coords[i][2]) / dt for i in 1:N]
        ux_s1 = zeros(N)
        uz_s1 = [(sq2.coords[i][2] - sq1.coords[i][2]) / dt for i in 1:N]
        C_step1 = solve_semquad_composition_ev(sq0, qt, C0, C0, ux_s0, uz_s0, dt, dt, true;
                                               ev=0.0, advection=:conservative,
                                               clamp_bounds=nothing, sq_next=sq1)
        C_step2 = solve_semquad_composition_ev(sq1, qt, C_step1, C0, ux_s1, uz_s1, dt, dt, false;
                                               ev=0.0, advection=:conservative,
                                               clamp_bounds=nothing, sq_next=sq2, sq_prev=sq0,
                                               ux_prev=ux_s0, uz_prev=uz_s0)
        C_step2_unpaired = solve_semquad_composition_ev(sq1, qt, C_step1, C0, ux_s1, uz_s1, dt, dt, false;
                                                        ev=0.0, advection=:conservative,
                                                        clamp_bounds=nothing, sq_next=sq2, sq_prev=sq0)
        M2u = QuaST._ale_cg_mass_matrix(sq2, fd)
        m_init = sum(M0u * C0)
        err_paired = abs(sum(M2u * C_step2) - m_init) / m_init
        err_unpaired = abs(sum(M2u * C_step2_unpaired) - m_init) / m_init
        @test err_paired < 1.0e-12
        @test err_paired < 1.0e-6 * err_unpaired
        # Also verify exact GCL C == 1 under accelerating BDF2 (:galerkin)
        C_one2 = solve_semquad_composition_ev(sq1, qt, ones(N), ones(N), ux_s1, uz_s1, dt, dt, false;
                                              ev=0.0, advection=:galerkin,
                                              clamp_bounds=nothing, sq_next=sq2, sq_prev=sq0,
                                              ux_prev=ux_s0, uz_prev=uz_s0)
        @test maximum(abs, C_one2 .- 1.0) < 1.0e-12

        # V3-P1-08a: two-phase moving-mesh substeps=2 with sq_u preserves mass conservation
        phi0 = fill(0.05, N)
        pc0 = zeros(N)
        phi_s1 = solve_semquad_porosity_step(sq0, qt, phi0, phi0, ux_s0, uz_s0, pc0, dt, dt, true;
                                             scheme=:be, ev=0.0, advection=:conservative,
                                             clamp_bounds=nothing, sq_next=sq1, sq_u=sq0)
        gm_mid = QuaST._fs_blend_geom(g0, g1, 0.5)
        sqm = make_semquad(qt, 2; geom=gm_mid)
        phi_m = solve_semquad_porosity_step(sq0, qt, phi0, phi0, ux_s0, uz_s0, pc0, 0.5 * dt, dt, true;
                                            scheme=:be, ev=0.0, advection=:conservative,
                                            clamp_bounds=nothing, sq_next=sqm, sq_u=sq0)
        phi_s2 = solve_semquad_porosity_step(sqm, qt, phi_m, phi0, ux_s0, uz_s0, pc0, 0.5 * dt, 0.5 * dt, true;
                                             scheme=:be, ev=0.0, advection=:conservative,
                                             clamp_bounds=nothing, sq_next=sq1, sq_u=sq0)
        @test abs(sum(M1u * phi_s1) - sum(M0u * phi0)) / sum(M0u * phi0) < 1.0e-12
        @test abs(sum(M1u * phi_s2) - sum(M0u * phi0)) / sum(M0u * phi0) < 1.0e-12
        evict_geometry_cache!(gm_mid.stamp)
    end

    # -------------------------------------------------------------------------
    # (d) V3-P1-02 / V3-P2-01 / V3-P1-07 / V3-P1-08b: DG O(N) limiter, half-bounded, GCL, ALA
    # -------------------------------------------------------------------------
    @testset "(d) DG O(N) limiter, half-bounded conservation, ALE GCL & ALA rho_fun_new" begin
        # V3-P1-02: O(N_leaf) allocation on large plateau (32x32 = 1024 leaves)
        qt32 = Quadtree(5; cells_x=1, cells_y=1)
        for _ in 1:5, lf in collect(qt32.leaves); refine!(qt32, lf); end
        sq32 = make_semquad(qt32, 2)
        dg32 = init_dg_field(sq32, (x, y) -> y < 0.5 ? 1.0 : 0.0; bounds=(0.0, 1.0))
        adj32 = QuaST._dg_leaf_adjacency(dg32, sq32; qt=qt32)
        # Perturb many cells simultaneously across the plateau
        for li in eachindex(dg32.leaves)
            y0 = (dg32.leaves[li][3] + 0.5) / 32.0
            if y0 < 0.5
                dg32.vals[:, li] .+= 0.02
            else
                dg32.vals[:, li] .-= 0.02
            end
        end
        dg32_warm = deepcopy(dg32)
        dg_limit_bounds!(dg32_warm, sq32; adj=adj32)
        dg32_run = deepcopy(dg32)
        m_before = dg_mass(dg32_run, sq32)
        alloc_lim = @allocated dg_limit_bounds!(dg32_run, sq32; adj=adj32)
        m_after = dg_mass(dg32_run, sq32)
        @test alloc_lim < 2_500_000   # < 2.5 MB (was O(N^2) multi-tens of MB)
        @test abs(m_after - m_before) / max(abs(m_before), 1.0) < 1.0e-12
        @test minimum(dg32_run.vals) >= -1.0e-14 && maximum(dg32_run.vals) <= 1.0 + 1.0e-14

        # V3-P2-01: half-bounded DGField(bounds=(0.0, Inf)) strictly conserves mass
        qt4 = Quadtree(2; cells_x=4, cells_y=4)
        sq4 = make_semquad(qt4, 2)
        dg_hb = init_dg_field(sq4, (x, y) -> y < 0.25 ? -0.1 : 0.5; bounds=(0.0, Inf))
        m_hb0 = dg_mass(dg_hb, sq4)
        dg_limit_bounds!(dg_hb, sq4; qt=qt4)
        m_hb1 = dg_mass(dg_hb, sq4)
        @test minimum(dg_hb.vals) >= -1.0e-14
        @test abs(m_hb1 - m_hb0) / abs(m_hb0) < 1.0e-12

        # V3-P1-07: default closed_walls on ALE preserves C==1 GCL under pure mesh motion
        xs = collect(range(0.0, 1.0; length=17))
        g0 = FreeSurfaceBox(1.0, xs, zeros(17))
        g1 = FreeSurfaceBox(1.0, xs, [0.05 * cospi(2.0 * x) for x in xs])
        sq0 = make_semquad(qt4, 2; geom=g0)
        sq1 = make_semquad(qt4, 2; geom=g1)
        dg_gcl = init_dg_field(sq0, (x, y) -> 1.0; bounds=(0.0, 2.0))
        advance_dg_field!(dg_gcl, sq0, qt4, zeros(sq0.N), zeros(sq0.N), 0.1;
                          sq_new=sq1, limit=false)
        @test maximum(abs, dg_gcl.vals .- 1.0) < 1.0e-12

        # V3-P1-08b: ALA DG ALE with rho_fun_new eliminates inter-step g0->g1 mass jump
        rs = SemRefState(Tsurf=0.1, alpha=1.0, cp=1.0, g=1.0, rho0=1.0,
                         rho_fun=h -> 1.0 + 0.5 * (1.0 - h))
        rho0 = (x, y) -> semquad_rho(rs, height(g0, x, y))
        rho1 = (x, y) -> semquad_rho(rs, height(g1, x, y))
        dt = 0.05
        a0 = 0.05 / dt
        ux_k = [-(a0 / (2.0 * pi)) * sinpi(2.0 * x) for (x, y) in sq0.coords]
        uz_k = [(sq1.coords[i][2] - sq0.coords[i][2]) / dt for i in 1:sq0.N]
        dg_ala = init_dg_field(sq0, (x, y) -> 0.3 + 0.4 * sinpi(x)^2 * sinpi(y)^2; bounds=(0.0, 1.0))
        m_ala0 = dg_mass(dg_ala, sq0; rho_fun=rho0)
        advance_dg_field!(dg_ala, sq0, qt4, ux_k, uz_k, dt;
                          sq_new=sq1, closed_walls=true, limit=false,
                          rho_fun=rho0, rho_fun_new=rho1)
        m_ala1 = dg_mass(dg_ala, sq1; rho_fun=rho1)
        @test abs(m_ala1 - m_ala0) / m_ala0 < 1.0e-11
    end

    # -------------------------------------------------------------------------
    # (e) V3-P0-14 / V3-P0-15 / V3-P1-03 / V3-P1-10: GMRES, adjoints & Newton-FSSA JVP
    # -------------------------------------------------------------------------
    @testset "(e) GMRES scale invariance, adjoint t_eval & K_extra, Newton-FSSA diss JVP" begin
        # V3-P0-14: semquad_mg_gmres scale invariance at ||b|| in {1e-16, 1, 1e16}
        qt = Quadtree(2; cells_x=4, cells_y=4)
        ss = make_semstokes(qt, 2)
        z2 = (x, y) -> 0.0
        eta_f = (x, y) -> 1.0 + 2.0 * y
        asm = solve_semquad_stokes_var(ss, qt, eta_f, z2, z2, z2, z2;
                                       bc=:free, assemble_only=true)
        mg = QuaST.make_semquad_mg(ss, qt, 2, :free, false, eta_f, asm.Kred;
                                   operator=:matrixfree, fine_Cu=asm.Cu,
                                   fine_free=asm.free)
        nf = size(asm.Kred, 1)
        applyK! = (out, v) -> mul!(out, asm.Kred, v)
        b_unit = [sin(0.37 * i) for i in 1:nf]
        b_unit ./= norm(b_unit)
        work = QuaST.SemQuadGMRESWork(nf, 20)
        # Warmup
        QuaST.semquad_mg_gmres(applyK!, b_unit, mg; tol=1.0e-8, maxit=20, work=work)
        alloc_gm = @allocated QuaST.semquad_mg_gmres(applyK!, b_unit, mg; tol=1.0e-8, maxit=20, work=work)
        @test alloc_gm == 0
        iters_ref = 0
        for sc in (1.0, 1.0e16, 1.0e-16)
            b_sc = sc .* b_unit
            z_sc, it_sc, rel_sc = QuaST.semquad_mg_gmres(applyK!, b_sc, mg; tol=1.0e-8, maxit=20, work=work)
            true_rel = norm(asm.Kred * z_sc - b_sc) / norm(b_sc)
            sc == 1.0 && (iters_ref = it_sc)
            @test it_sc == iters_ref
            @test rel_sc <= 1.0e-8
            @test true_rel <= 1.0e-7
        end

        # V3-P0-15: semquad_sensitivity_gradient single-step transient honors t_eval
        pr_td = Params(Ra=1.0e3, eta_law=:const,
                       rho_multiplier=(x, y, t) -> 1.0 + 0.5 * t)
        th_n = [0.1 * sinpi(x) * sinpi(y) for (x, y) in ss.su.coords]
        mk0 = (th, uf, pf=nothing) -> ((x, y) -> 1.0, (x, y) -> 0.0, nothing, nothing)
        dt_s = 0.05; t_ev = 1.0
        pr_ev = QuaST._bind_params_time(pr_td, t_ev)
        rs_s = semquad_step_newton(ss, qt, pr_ev, th_n, th_n,
                                   zeros(ss.su.N), zeros(ss.su.N), zeros(ss.sp.N), mk0;
                                   dt=dt_s, dt_prev=dt_s, firststep=true,
                                   tol=1.0e-12, maxit=15, linear=:direct)
        w_th = copy(rs_s.theta)
        adj_s = solve_semquad_adjoint_steady(
            ss, qt, pr_td, rs_s.theta, rs_s.ux, rs_s.uz, rs_s.pv, mk0,
            zeros(2 * ss.su.N), zeros(ss.sp.N), w_th;
            dt=dt_s, dt_prev=dt_s, firststep=true, theta_n=th_n, theta_nm1=th_n,
            t_eval=t_ev, tol=1.0e-12, linear=:direct)
        @test adj_s.t_eval == t_ev
        st_s = (theta=rs_s.theta, ux=rs_s.ux, uz=rs_s.uz, pv=rs_s.pv, dt=dt_s)
        g_adj = semquad_sensitivity_gradient(ss, qt, pr_td, st_s, adj_s, mk0, :Ra;
                                             theta0=th_n, t_eval=t_ev)
        # Centered FD of J(Ra) = dot(w_th, theta(Ra)) at t_eval = 1.0
        dRa = 1.0e-3 * pr_td.Ra
        pr_p = QuaST._bind_params_time(Params(Ra=pr_td.Ra + dRa, eta_law=:const,
                                              rho_multiplier=pr_td.rho_multiplier), t_ev)
        pr_m = QuaST._bind_params_time(Params(Ra=pr_td.Ra - dRa, eta_law=:const,
                                              rho_multiplier=pr_td.rho_multiplier), t_ev)
        rp = semquad_step_newton(ss, qt, pr_p, th_n, th_n, zeros(ss.su.N), zeros(ss.su.N),
                                 zeros(ss.sp.N), mk0; dt=dt_s, dt_prev=dt_s, firststep=true,
                                 tol=1.0e-12, maxit=15, linear=:direct)
        rm = semquad_step_newton(ss, qt, pr_m, th_n, th_n, zeros(ss.su.N), zeros(ss.su.N),
                                 zeros(ss.sp.N), mk0; dt=dt_s, dt_prev=dt_s, firststep=true,
                                 tol=1.0e-12, maxit=15, linear=:direct)
        g_fd = (dot(w_th, rp.theta) - dot(w_th, rm.theta)) / (2.0 * dRa)
        @test abs(g_adj - g_fd) / max(abs(g_fd), 1.0e-15) < 1.0e-6

        # V3-P1-03: MG adjoint with symmetric & nonsymmetric K_extra (no double-count, coarse LU)
        pr_ke = Params(Ra=1.0e3, eta_law=:const)
        Nu = ss.su.N
        # Build a nonsymmetric positive-definite-diagonal K_extra
        Ke_ns = spdiagm(0 => fill(2.0, 2 * Nu), 1 => fill(0.3, 2 * Nu - 1))
        rs_ke = semquad_step_newton(ss, qt, pr_ke, th_n, th_n,
                                    zeros(Nu), zeros(Nu), zeros(ss.sp.N), mk0;
                                    dt=dt_s, dt_prev=dt_s, firststep=true,
                                    K_extra=Ke_ns, tol=1.0e-12, maxit=15, linear=:direct)
        adj_dir = solve_semquad_adjoint_steady(
            ss, qt, pr_ke, rs_ke.theta, rs_ke.ux, rs_ke.uz, rs_ke.pv, mk0,
            zeros(2 * Nu), zeros(ss.sp.N), rs_ke.theta;
            dt=dt_s, dt_prev=dt_s, firststep=true, theta_n=th_n, theta_nm1=th_n,
            K_extra=Ke_ns, tol=1.0e-11, linear=:direct)
        adj_mg = solve_semquad_adjoint_steady(
            ss, qt, pr_ke, rs_ke.theta, rs_ke.ux, rs_ke.uz, rs_ke.pv, mk0,
            zeros(2 * Nu), zeros(ss.sp.N), rs_ke.theta;
            dt=dt_s, dt_prev=dt_s, firststep=true, theta_n=th_n, theta_nm1=th_n,
            K_extra=Ke_ns, tol=1.0e-11, linear=:mg, mg_tol=1.0e-6)
        @test norm(adj_mg.lambda - adj_dir.lambda) / norm(adj_dir.lambda) < 1.0e-9

        # V3-P1-10: Newton-FSSA two-mesh conservative ALE JVP includes constitutive dissipation d(eta)/dT
        xs = collect(range(0.0, 1.0; length=17))
        gfs = FreeSurfaceBox(1.0, xs, zeros(17))
        ss_fs = make_semstokes(qt, 2; geom=gfs)
        sq_fs = ss_fs.su
        Nfs = sq_fs.N
        pr_fs = Params(Ra=5.0e3, eta_law=:expT, deta_T=5.0, Di=0.4,
                       heating_dissipation=true, heating_adiabatic=false,
                       wall_bc=(:free, :free, :free, :open))
        dt_fs = 2.0e-3
        eff_wtn, K_fs = QuaST._build_fs_stokes_terms(
            ss_fs, qt, gfs, pr_fs.wall_tn, dt_fs, dt_fs;
            fs_top=true, fs_bot=false, fs_theta=1.0,
            fs_gamma_top=1.0, fs_gamma_bot=1.0)
        pr_fs_n = QuaST._copy_params(pr_fs; wall_tn=eff_wtn)
        hooks_fs = QuaST._make_fs_ale_vel_cbs(
            gfs, sq_fs, dt_fs; top=true, bot=false, kappa_surf=0.0,
            scheme=:kinematic, surface_process=nothing,
            ale_smoothing=:linear, ale_stiff_wall=0.0, qt=qt, sq_prev=nothing)
        lvs_fs = Set(qt.leaves)
        mk_fs = (th, uf, pf=nothing) -> begin
            ef = (x, y) -> exp(-log(pr_fs.deta_T) * (semquad_base_T(pr_fs, gfs, x, y) +
                               QuaST._semquad_eval_at(sq_fs, th, x, y, lvs_fs)))
            dTf = (x, y) -> -log(pr_fs.deta_T) * ef(x, y)
            (ef, dTf, nothing, nothing)
        end
        th_fs0 = [0.08 * sinpi(x) * sinpi(y) for (x, y) in sq_fs.coords]
        uf_fs0 = vcat([0.2 * sinpi(x) * cospi(y) for (x, y) in sq_fs.coords],
                      [-0.2 * cospi(x) * sinpi(y) for (x, y) in sq_fs.coords])
        pf_fs0 = zeros(ss_fs.sp.N)
        ctx_fs = QuaST._semquad_step_residual_ctx(
            ss_fs, qt, pr_fs_n, th_fs0, th_fs0, th_fs0, uf_fs0, pf_fs0, mk_fs, lvs_fs;
            dt=dt_fs, dt_prev=dt_fs, firststep=true, advection=:conservative,
            K_extra=K_fs, ale_hooks=hooks_fs)
        _, Mv_fs = QuaST._semquad_mapped_buoyancy_masses(sq_fs, pr_fs_n)
        # Pure temperature perturbation isolates constitutive d(eta)/dT * eed in energy JVP!
        x_dir = zeros(ctx_fs.nf + ctx_fs.nfp + ctx_fs.nt)
        for i in 1:ctx_fs.nt
            x_dir[ctx_fs.nf + ctx_fs.nfp + i] = sin(0.5 * i)
        end
        x_dir ./= norm(x_dir)
        y_jvp = QuaST.semquad_step_jvp(
            ctx_fs, th_fs0, uf_fs0, x_dir, Mv_fs;
            N=Nfs, sq=sq_fs, q=ss_fs.q, pr=pr_fs_n,
            advection=:conservative, Kred=ctx_fs.sys.Kred)
        eps_j = 1.0e-7
        dth_f = ctx_fs.parts.Cfree * x_dir[(ctx_fs.nf + ctx_fs.nfp + 1):end]
        ctx_p = QuaST._semquad_step_residual_ctx(
            ss_fs, qt, pr_fs_n, th_fs0, th_fs0, th_fs0 .+ eps_j .* dth_f, uf_fs0, pf_fs0,
            mk_fs, lvs_fs; dt=dt_fs, dt_prev=dt_fs, firststep=true,
            advection=:conservative, K_extra=K_fs, ale_hooks=hooks_fs)
        ctx_m = QuaST._semquad_step_residual_ctx(
            ss_fs, qt, pr_fs_n, th_fs0, th_fs0, th_fs0 .- eps_j .* dth_f, uf_fs0, pf_fs0,
            mk_fs, lvs_fs; dt=dt_fs, dt_prev=dt_fs, firststep=true,
            advection=:conservative, K_extra=K_fs, ale_hooks=hooks_fs)
        yE_jvp = y_jvp[(ctx_fs.nf + ctx_fs.nfp + 1):end]
        yE_fd = (ctx_p.rE .- ctx_m.rE) .* (0.5 / eps_j)
        @test norm(yE_jvp - yE_fd) / norm(yE_fd) < 1.0e-5
    end
end
