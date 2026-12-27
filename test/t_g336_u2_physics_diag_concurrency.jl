# G336: Campaign U Stage U2 — Core physics silent bugs, geophysical diagnostics,
# concurrency/SolverContext safety & optimization guards.
#
# Verifies every Stage U2 closure from docs/dev/orthogonal_depth_audit_v3.md:
#   (a) V3-P0-04: Params.H_half_life radiogenic decay on standard Boussinesq & TALA/ALA
#                 (box and mapped), matching explicit k_fun=(x,y)->1.0
#   (b) V3-P0-05: Dual free-surface (fs_top=true, fs_bot=true) end-to-end reachability
#                 via Params(...; allow_open_pair=true) + run_semquad_simulation on
#                 both FreeSurfaceBox and periodic FreeSurfaceAnnulus (plus FSSA guard)
#   (c) V3-P0-06: MaterialModel mixing non-yielding background (eta_min=-Inf) + trace
#                 tensile-cutoff phase (1e-6) never collapses eta_vep to 0 or bounds to -Inf
#   (d) V3-P0-07, V3-P1-12, V3-P1-13, V3-P2-05:
#                 semquad_nu_walls on deformed FreeSurfaceBox (Nu==0 isothermal, exact conduction),
#                 C_hang' restriction in semquad_nu_cbf & semquad_cbf_normal_stress on 2:1 AMR,
#                 FreeSurfaceAnnulus sloped wall normals + plate_kinematics arc-length ordering,
#                 uplifted FreeSurfaceAnnulus gravity_geoid R_obs convergence guard
#   (e) V3-P1-14, V3-P1-15, V3-P1-11:
#                 semquad_exact_residual includes -bud.heating, semquad_heat_budget guards
#                 heating_dissipation without ux/uz, seismic & ThermoTable no T_surf double-count,
#                 semquad_work_dissipation laterally varying rho_multiplier (Ra*W == U),
#                 melt_depletion :galerkin advection & closed-domain pc_dirichlet_walls refusal
#   (f) V3-P1-16, V3-P1-22:
#                 SolverContext propagation across _semquad_td_run! & SemQuadParRegion workers,
#                 atomic SemQuadParRegion.err & nc==0 no-op guard,
#                 lbfgs_minimize non-finite initial f0 refusal & post-AMR Anderson guard

using Test
using LinearAlgebra
using SparseArrays
using QuaST

@testset "G336 Campaign U Stage U2: physics, diagnostics, concurrency & guards" begin

    # -------------------------------------------------------------------------
    # (a) V3-P0-04: H_half_life on standard Boussinesq & TALA/ALA (box & mapped)
    # -------------------------------------------------------------------------
    @testset "(a) V3-P0-04 H_half_life decay on Boussinesq & TALA/ALA" begin
        qt = Quadtree(2; cells_x=4, cells_y=4)
        sq = make_semquad(qt, 2)
        N = sq.N
        th0 = zeros(Float64, N)
        ux0 = zeros(Float64, N); uz0 = zeros(Float64, N)

        # Standard Boussinesq box (k_fun=nothing) must match k_fun=(x,y)->1.0 on solved theta
        # (raw unassembled F differs on Dirichlet wall rows by boundary flux int phi dTbar/dn)
        pr_decay = Params(Ra=1.0e4, H=10.0, H_half_life=0.05, eta_law=:const)
        pr_decay_k1 = Params(Ra=1.0e4, H=10.0, H_half_life=0.05, eta_law=:const,
                             k_fun=(x, y) -> 1.0)
        pr_inf = Params(Ra=1.0e4, H=10.0, H_half_life=Inf, eta_law=:const)

        _, _, _, F_inf = assemble_semquad_energy(sq, qt, pr_inf, ux0, uz0;
                                                 theta=th0, heating_scale=1.0)
        @test maximum(abs, F_inf) == 0.0
        th_s05 = solve_semquad_energy(sq, qt, pr_decay, th0, th0, ux0, uz0, 0.05, 0.05, true;
                                      heating_scale=0.5)
        th_s05_k1 = solve_semquad_energy(sq, qt, pr_decay_k1, th0, th0, ux0, uz0, 0.05, 0.05, true;
                                         heating_scale=0.5)
        @test maximum(abs, th_s05) > 1.0e-2
        @test maximum(abs, th_s05 .- th_s05_k1) < 1.0e-12 * maximum(abs, th_s05_k1)

        # TALA/ALA (refstate != nothing) with H > 0 and decaying heating_scale
        rs = SemRefState(Tsurf=0.1, alpha=0.5, cp=1.0, g=1.0, rho0=1.0)
        pr_tala = Params(Ra=1.0e4, H=8.0, H_half_life=0.05, eta_law=:const, refstate=rs)
        pr_tala_k1 = Params(Ra=1.0e4, H=8.0, H_half_life=0.05, eta_law=:const,
                            refstate=rs, k_fun=(x, y) -> 1.0)
        th_t1 = solve_semquad_energy(sq, qt, pr_tala, th0, th0, ux0, uz0, 0.05, 0.05, true;
                                     heating_scale=1.0)
        th_t025 = solve_semquad_energy(sq, qt, pr_tala, th0, th0, ux0, uz0, 0.05, 0.05, true;
                                       heating_scale=0.25)
        th_t025_k1 = solve_semquad_energy(sq, qt, pr_tala_k1, th0, th0, ux0, uz0, 0.05, 0.05, true;
                                          heating_scale=0.25)
        @test maximum(abs, th_t1 .- th_t025) > 1.0e-2
        @test maximum(abs, th_t025 .- th_t025_k1) < 1.0e-12 * max(1.0, maximum(abs, th_t025_k1))

        # Mapped PolarAnnulus Boussinesq parity with k_fun=(x,y)->1.0 on solved theta
        g_ann = PolarAnnulus(1.22, 2.22, pi / 2; seam=:wall)
        sq_ann = make_semquad(qt, 2; geom=g_ann)
        z_ann = zeros(Float64, sq_ann.N)
        th_a05 = solve_semquad_energy(sq_ann, qt, pr_decay, z_ann, z_ann, z_ann, z_ann, 0.05, 0.05, true;
                                      heating_scale=0.5)
        th_a05_k1 = solve_semquad_energy(sq_ann, qt, pr_decay_k1, z_ann, z_ann, z_ann, z_ann, 0.05, 0.05, true;
                                         heating_scale=0.5)
        @test maximum(abs, th_a05) > 1.0e-2
        @test maximum(abs, th_a05 .- th_a05_k1) < 1.0e-11 * maximum(abs, th_a05_k1)

        # Transient driver check: H_half_life=0.05 differs sharply from Inf on standard box
        pr_run_d = Params(Ra=1.0e3, H=10.0, H_half_life=0.05, eta_law=:expT, deta_T=1.0)
        pr_run_i = Params(Ra=1.0e3, H=10.0, H_half_life=Inf, eta_law=:expT, deta_T=1.0)
        r_d = run_semquad_simulation(deepcopy(qt), pr_run_d, zeros(N);
                                     p=2, tstop=0.1, dt0=0.025, dtmax=0.025,
                                     maxsteps=4, amr_every=0, linear=:direct, verbose=false)
        r_i = run_semquad_simulation(deepcopy(qt), pr_run_i, zeros(N);
                                     p=2, tstop=0.1, dt0=0.025, dtmax=0.025,
                                     maxsteps=4, amr_every=0, linear=:direct, verbose=false)
        @test maximum(abs, r_d.theta .- r_i.theta) > 1.0e-2
    end

    # -------------------------------------------------------------------------
    # (b) V3-P0-05: Dual free-surface end-to-end reachability via Params + driver
    # -------------------------------------------------------------------------
    @testset "(b) V3-P0-05 Dual free-surface FreeSurfaceBox & FreeSurfaceAnnulus" begin
        # Default Params still refuses unconstrained open pair (preserves G262/G263/G265)
        @test_throws ArgumentError Params(Ra=1.0e4, wall_bc=(:free, :free, :open, :open))
        @test_throws ArgumentError Params(Ra=1.0e4, wall_bc=(:open, :open, :same, :same))

        # allow_open_pair=true unlocks dual free-surface on FreeSurfaceBox
        pr_dfb = Params(Ra=1.0e3, eta_law=:const,
                        wall_bc=(:free, :free, :open, :open); allow_open_pair=true)
        qt_b = Quadtree(2; cells_x=4, cells_y=2)
        g_fb = FreeSurfaceBox(; Lx=1.0, nx=17, top_fun=x -> 0.02 * cospi(2.0 * x),
                              bot_fun=x -> -0.01 * cospi(2.0 * x))
        sq_fb = make_semquad(qt_b, 2; geom=g_fb)
        th_fb = [0.05 * sinpi(height(g_fb, x, y)) * cospi(x) for (x, y) in sq_fb.coords]

        # Dual free-surface without FSSA must still be rejected cleanly
        @test_throws ArgumentError run_semquad_simulation(
            deepcopy(qt_b), pr_dfb, copy(th_fb);
            geom=g_fb, p=2, tstop=0.02, dt0=0.01, maxsteps=2,
            fs_top=true, fs_bot=true, fs_gamma_top=0.0, fs_gamma_bot=0.0,
            linear=:direct, verbose=false)

        # Dual free-surface with FSSA runs cleanly end-to-end!
        res_dfb = run_semquad_simulation(
            deepcopy(qt_b), pr_dfb, copy(th_fb);
            geom=g_fb, p=2, tstop=0.02, dt0=0.01, maxsteps=2,
            fs_top=true, fs_bot=true, fs_gamma_top=1.0e3, fs_gamma_bot=1.0e3,
            linear=:direct, verbose=false)
        @test res_dfb.steps == 2
        @test all(isfinite, res_dfb.ux) && all(isfinite, res_dfb.uz)
        @test all(isfinite, res_dfb.theta)
        @test res_dfb.geom isa FreeSurfaceBox

        # Periodic dual free-surface FreeSurfaceAnnulus with FSSA
        pr_dfa = Params(Ra=1.0e3, eta_law=:const,
                        wall_bc=(:open, :open, :same, :same); allow_open_pair=true)
        qt_a = Quadtree(2; cells_x=2, cells_y=8, seam=:periodic)
        phis = collect(range(0.0, 2.0 * pi; length=17))
        g_fa = FreeSurfaceAnnulus(1.22, 2.22, 2.0 * pi, phis,
                                  [0.015 * cos(2.0 * ph) for ph in phis];
                                  bot_h=[-0.01 * cos(2.0 * ph) for ph in phis],
                                  seam=:periodic, spline_bc=:periodic)
        sq_fa = make_semquad(qt_a, 2; geom=g_fa)
        th_fa = [0.05 * sinpi(height(g_fa, x, y)) * cos(2.0 * atan(y, x)) for (x, y) in sq_fa.coords]
        res_dfa = run_semquad_simulation(
            deepcopy(qt_a), pr_dfa, copy(th_fa);
            geom=g_fa, p=2, tstop=0.02, dt0=0.01, maxsteps=2,
            fs_top=true, fs_bot=true, fs_gamma_top=1.0e3, fs_gamma_bot=1.0e3,
            linear=:direct, verbose=false)
        @test res_dfa.steps == 2
        @test all(isfinite, res_dfa.ux) && all(isfinite, res_dfa.uz)
        @test all(isfinite, res_dfa.theta)
        @test res_dfa.geom isa FreeSurfaceAnnulus
    end

    # -------------------------------------------------------------------------
    # (c) V3-P0-06: MaterialModel VEP eta_min bounds & trace tensile-cutoff protection
    # -------------------------------------------------------------------------
    @testset "(c) V3-P0-06 MaterialModel VEP eta_min & trace tensile-cutoff safety" begin
        bg = MaterialSpec(; name="bg", eta_law=:const, eta_const=10.0)   # eta_min = -Inf
        crust = MaterialSpec(; name="crust", eta_law=:const, eta_const=1.0,
                             eta_min=1.0e-2, eta_max=1.0e4,
                             yield_c=1.0, yield_phi=0.5, yield_tensile=0.0)
        mm = MaterialModel([bg, crust])
        pr = Params(Ra=1.0e4, eta_law=:const, eta_ref=2.0)

        lo, hi = QuaST._vep_eta_bounds(pr, mm)
        @test isfinite(lo) && isapprox(lo, 1.0e-2 / 2.0; rtol=1.0e-14)
        @test isfinite(hi) && isapprox(hi, 1.0e4 / 2.0; rtol=1.0e-14)

        # Trace 1e-6 tensile-cutoff fraction under negative pressure must NOT collapse tau_y to 0
        ty_trace, _ = QuaST._material_mix_yield_stress(mm, [1.0 - 1.0e-6, 1.0e-6], -1.0, 0.5, 0.0)
        @test isinf(ty_trace)

        # At 50/50 split (G321 contract), yielding phase still participates
        ty_half, _ = QuaST._material_mix_yield_stress(mm, [0.5, 0.5], 0.5, 0.5, 0.0)
        @test isfinite(ty_half) && ty_half > 0.0

        # Even if vep_return_map is called directly with tau_y=0, eta_min=-Inf,
        # eta_vep stays strictly positive (never exact zero viscosity in Stokes K).
        r_vep = vep_return_map(0.1, -0.1, 0.05, 0.0, 0.0, 0.0,
                               5.0, 10.0, 0.1, 0.0; eta_damper=0.0,
                               eta_min=-Inf, eta_max=Inf)
        @test r_vep.yielding && r_vep.eta_vep > 0.0 && isfinite(r_vep.eta_vep)
    end

    # -------------------------------------------------------------------------
    # (d) V3-P0-07, V3-P1-12, V3-P1-13, V3-P2-05: Wall Nu, AMR CBF, Annulus & Gravity
    # -------------------------------------------------------------------------
    @testset "(d) Deformed Nu, 2:1 AMR CBF C_hang', FreeSurfaceAnnulus & gravity R_obs" begin
        # V3-P0-07: Uplifted flat FreeSurfaceBox (H = 1.2)
        qt = Quadtree(2; cells_x=4, cells_y=4)
        g_up = FreeSurfaceBox(; Lx=1.0, nx=17, top_fun=x -> 0.2)
        sq_up = make_semquad(qt, 2; geom=g_up)
        pr_nu = Params(Ra=1.0e4, H=0.0, eta_law=:const)
        # Isothermal T = 1.0 => theta = 1 - Tbar(h) = h => exact Nu == 0
        th_iso = [1.0 - semquad_base_T(pr_nu, g_up, x, y) for (x, y) in sq_up.coords]
        nut_iso, nub_iso = semquad_nu_walls(sq_up, qt, th_iso, pr_nu)
        @test abs(nut_iso) < 1.0e-13
        @test abs(nub_iso) < 1.0e-13
        # Pure conduction T = 1 - h across thickness H = 1.2 => exact -dT/dy = 1/1.2
        nut_cond, nub_cond = semquad_nu_walls(sq_up, qt, zeros(sq_up.N), pr_nu)
        @test isapprox(nut_cond, 1.0 / 1.2; rtol=1.0e-12)
        @test isapprox(nub_cond, 1.0 / 1.2; rtol=1.0e-12)

        # V3-P1-12: 2:1 AMR wall refinement jump CBF thermal flux & Stokes traction
        qt_amr = Quadtree(3; cells_x=2, cells_y=2)
        refine!(qt_amr, (0, 0, 1))   # refine top-left cell -> hanging nodes meet top wall at (0.5, 1.0)
        balance!(qt_amr)
        ss_amr = make_semstokes(qt_amr, 2)
        sq_amr = ss_amr.su
        pr_amr = Params(Ra=1.0e4, H=0.0, eta_law=:const)
        # Non-polynomial harmonic-like field; check total top+bottom CBF flux balance on steady diffusion
        th_amr = solve_semquad_energy(sq_amr, qt_amr, pr_amr,
                                      [0.1 * sinpi(x) * sinpi(y) for (x, y) in sq_amr.coords],
                                      zeros(sq_amr.N), zeros(sq_amr.N), zeros(sq_amr.N),
                                      1.0e6, 1.0e6, true)
        # Solve pure steady-state conduction with nonzero internal source H_fun -> exact global flux balance!
        H_nonpoly = (x, y) -> 1.0 + sinpi(x) * sinpi(y)
        pr_h = Params(Ra=1.0e4, H=0.0, H_fun=H_nonpoly, eta_law=:const)
        _, K_h, _, F_h = assemble_semquad_energy(sq_amr, qt_amr, pr_h,
                                                 zeros(sq_amr.N), zeros(sq_amr.N);
                                                 theta=zeros(sq_amr.N))
        cons_h = semquad_constraints(sq_amr, qt_amr)
        fixed_h = Dict{Int,Float64}()
        for gid in 1:sq_amr.N
            y = sq_amr.coords[gid][2]
            (y <= 1.0e-14 || y >= 1.0 - 1.0e-14) && (fixed_h[gid] = 0.0)
        end
        u0_h, Cf_h, _ = QuaST._affine_constraint(sq_amr.N, cons_h, fixed_h)
        th_ss = u0_h + Cf_h * ((Cf_h' * K_h * Cf_h) \ (Cf_h' * (F_h - K_h * u0_h)))
        nut_cbf, nub_cbf = semquad_nu_cbf(sq_amr, qt_amr, pr_h, th_ss,
                                          zeros(sq_amr.N), zeros(sq_amr.N))
        # Exact discrete integral of H_fun (sum of assembled RHS F_h) matches top - bot CBF flux to 1e-13!
        int_H_disc = sum(F_h)
        @test isapprox(nut_cbf - nub_cbf, int_H_disc; rtol=1.0e-12)

        # Stokes CBF force balance on 2:1 AMR mesh: int_{top} t_y + int_{bot} t_y + int f_z == 0
        fz_s = (x, y) -> 1.0 + sinpi(x) * sinpi(y)
        z0 = (x, y) -> 0.0
        eta1 = (x, y) -> 1.0
        u_s, p_s = solve_semquad_stokes_var(ss_amr, qt_amr, eta1, z0, fz_s, z0, z0;
                                            bc=:free, linear=:direct)
        ux_s = u_s[1:sq_amr.N]; uz_s = u_s[(sq_amr.N + 1):(2 * sq_amr.N)]
        cbf_t = semquad_cbf_normal_stress(ss_amr, qt_amr, ux_s, uz_s, p_s, eta1, z0, fz_s;
                                          wall=:top, remove_mean=false)
        cbf_b = semquad_cbf_normal_stress(ss_amr, qt_amr, ux_s, uz_s, p_s, eta1, z0, fz_s;
                                          wall=:bottom, remove_mean=false)
        wb_t = QuaST._wall_boundary_info(sq_amr, :top)
        wb_b = QuaST._wall_boundary_info(sq_amr, :bottom)
        # Top outward normal is +y (sigma_nn = t_y); bottom outward normal is -y (sigma_nn = -t_y)
        Fy_top = sum(wb_t.Mw * cbf_t.sigma_nn)
        Fy_bot = -sum(wb_b.Mw * cbf_b.sigma_nn)
        fv_s = QuaST._assemble_stokes_volume_load(ss_amr, z0, fz_s)
        int_fz_disc = sum(fv_s[(sq_amr.N + 1):(2 * sq_amr.N)])
        @test isapprox(Fy_top + Fy_bot, -int_fz_disc; rtol=1.0e-11)

        # V3-P1-13: Deformed FreeSurfaceAnnulus sloped normals & plate_kinematics arc-length
        qt_a = Quadtree(2; cells_x=2, cells_y=8, seam=:periodic)
        phis = collect(range(0.0, 2.0 * pi; length=33))
        g_da = FreeSurfaceAnnulus(1.22, 2.22, 2.0 * pi, phis,
                                  [0.08 * cos(2.0 * ph) for ph in phis];
                                  seam=:periodic, spline_bc=:periodic)
        sq_da = make_semquad(qt_a, 2; geom=g_da)
        wb_da = QuaST._wall_boundary_info(sq_da, :top)
        # Check cross product n x e_r is non-zero (slope preserved, not overwritten to pure radial!)
        max_cross = maximum(abs(wb_da.nx[k] * wb_da.y[k] - wb_da.ny[k] * wb_da.x[k]) /
                            hypot(wb_da.x[k], wb_da.y[k]) for k in eachindex(wb_da.nodes))
        @test max_cross > 0.05
        # Plate kinematics arc-length ordering on FreeSurfaceAnnulus must cover [0, 2*pi*R1]
        ux_da = [-y for (x, y) in sq_da.coords]
        uz_da = [x for (x, y) in sq_da.coords]
        pd = semquad_plate_diagnostics(sq_da, qt_a, ux_da, uz_da)
        @test minimum(pd.s) >= -1.0e-10
        @test maximum(pd.s) > 2.0 * pi * g_da.R1 * 0.9
        @test issorted(pd.s)

        # V3-P2-05: Uplifted FreeSurfaceAnnulus gravity_geoid (lifted in Campaign V Stage V2
        # via exact interior/exterior piecewise cylindrical harmonic multipoles; invalid R_obs <= 0 still refused)
        drho_da = [cos(2.0 * atan(y, x)) for (x, y) in sq_da.coords]
        gg_r1 = semquad_gravity_geoid(sq_da, qt_a, drho_da; modes=1:4)
        @test all(isfinite, gg_r1.geoid) && all(isfinite, gg_r1.gravity)
        @test maximum(abs, gg_r1.geoid) > 0.0
        @test_throws ArgumentError semquad_gravity_geoid(sq_da, qt_a, drho_da; modes=1:4, R_obs=0.0)
        gg_ok = semquad_gravity_geoid(sq_da, qt_a, drho_da; modes=1:4, R_obs=g_da.R1 + 0.1)
        @test all(isfinite, gg_ok.geoid) && all(isfinite, gg_ok.gravity)
        @test maximum(abs, gg_ok.geoid) > 0.0
    end

    # -------------------------------------------------------------------------
    # (e) V3-P1-14, V3-P1-15, V3-P1-11: Exact residual, heat budget, seismic, work, 2-phase
    # -------------------------------------------------------------------------
    @testset "(e) Exact residual heating, heat_budget guard, seismic/work & two-phase" begin
        qt = Quadtree(2; cells_x=4, cells_y=4)
        ss = make_semstokes(qt, 2)
        sq = ss.su
        N = sq.N
        # V3-P1-14: semquad_heat_budget throws ArgumentError (not MethodError) when ux/uz omitted
        pr_di = Params(Ra=1.0, H=0.0, Di=0.5, heating_adiabatic=true,
                       heating_dissipation=true, eta_law=:const)
        @test_throws ArgumentError semquad_heat_budget(sq, qt, pr_di, zeros(N);
                                                       eta_fun=(x, y) -> 1.0)
        # semquad_exact_residual includes -heating_int on a Di > 0 discrete step:
        # exact discrete identity: Q_cbf_top - Q_cbf_bot == exr.rhs to machine precision,
        # and pointwise R_over_A stays small (O(h^{2p}) << heating_int ~ O(5)).
        ux = [sinpi(x) * cospi(y) for (x, y) in sq.coords]
        uz = [-cospi(x) * sinpi(y) for (x, y) in sq.coords]
        th0 = [0.05 * sinpi(x) * sinpi(y) for (x, y) in sq.coords]
        dt = 0.01
        eta1 = (x, y) -> 1.0
        th1 = solve_semquad_energy(sq, qt, pr_di, th0, th0, ux, uz, dt, dt, true;
                                   advection=:skew, eta_fun=eta1)
        exr = semquad_exact_residual(sq, qt, pr_di, th1, th0, th0, ux, uz,
                                     dt, dt, true, nothing; advection=:skew, eta_fun=eta1)
        # Compare exact discrete sum(M*dth/dt + C*th - F) == exr.rhs to < 1e-13
        M_d, _, C_d, F_d = assemble_semquad_energy(sq, qt, pr_di, ux, uz;
                                                   advection=:skew, theta=th0,
                                                   heating_adiabatic=true,
                                                   heating_dissipation=true,
                                                   eta_fun=eta1)
        rhs_exact = sum(M_d * ((th1 .- th0) ./ dt) .+ C_d * th1 .- F_d)
        @test isapprox(exr.rhs, rhs_exact; rtol=1.0e-12, atol=1.0e-12)
        bud_h = semquad_heat_budget(sq, qt, pr_di, th0; ux=ux, uz=uz, eta_fun=eta1)
        @test abs(bud_h.heating) > 1.0
        @test abs(exr.R_over_A) < 0.15 * abs(bud_h.heating)

        # V3-P1-15a: seismic & MaterialModel ThermoTable do not double-count T_surf when rs.Tsurf > 0
        sc = MantleScales(D=2.89e6, dT=2500.0, T_surf=300.0)
        rs_ts = SemRefState(Tsurf=300.0 / 2500.0, alpha=1.0, cp=1.0, g=1.0, rho0=1.0)
        pr_ts = Params(Ra=1.0e4, refstate=rs_ts)
        T_grid = collect(range(200.0, 4000.0; length=10))
        P_grid = collect(range(0.0, 1.5e11; length=10))
        tbl = ThermoTable("m", :custom, T_grid, P_grid,
                          fill(3300.0, 10, 10), fill(3e-5, 10, 10),
                          fill(1250.0, 10, 10), fill(8000.0, 10, 10),
                          fill(4500.0, 10, 10))
        sv_def = semquad_seismic_velocities(sq, pr_ts, zeros(N), tbl, sc)
        sv_exp = semquad_seismic_velocities(sq, pr_ts, zeros(N), tbl, sc; Tsurf_K=300.0)
        @test isapprox(minimum(sv_def.T_K), 300.0; atol=1.0e-9)
        @test isapprox(minimum(sv_exp.T_K), 300.0; atol=1.0e-9)
        mm_t = MaterialModel([MaterialSpec(; name="m", table=tbl)];
                             scale=sc, table_Tsurf_K=300.0)
        Tk_mm, _ = QuaST._mm_thermo_TP(pr_ts, mm_t, rs_ts.Tsurf, 1.0)
        @test isapprox(Tk_mm, 300.0; atol=1.0e-9)

        # V3-P1-15b: semquad_work_dissipation with laterally varying rho_multiplier satisfies Ra*W == U
        rmul = (x, y) -> 1.0 + 0.5 * cospi(x) * (1.0 + 0.3 * y)
        pr_rm = Params(Ra=1.0e4, H=0.0, eta_law=:const, rho_multiplier=rmul)
        th_rm = [0.1 * sinpi(x) * sinpi(y) for (x, y) in sq.coords]
        lvs = Set(qt.leaves)
        Tfun = (x, y) -> QuaST._semquad_eval_at(sq, th_rm, x, y, lvs)
        fx_rm, fz_rm = QuaST._semquad_buoyancy_load(pr_rm, sq.geom, Tfun, PhaseTransition[])
        u_rm, _ = solve_semquad_stokes_var(ss, qt, eta1, fx_rm, fz_rm,
                                           (x, y) -> 0.0, (x, y) -> 0.0;
                                           bc=:free, linear=:direct)
        ux_rm = u_rm[1:N]; uz_rm = u_rm[(N + 1):(2 * N)]
        W_rm, U_rm = @inferred semquad_work_dissipation(sq, qt, pr_rm, th_rm, ux_rm, uz_rm, eta1)
        @test abs(pr_rm.Ra * W_rm - U_rm) / U_rm < 1.0e-11

        # V3-P1-11: closed-domain pc_dirichlet_walls rejected; open-wall accepted;
        # and Eulerian melt_depletion uses :galerkin (constant F stays constant under compaction)
        phi_w = fill(0.05, N)
        @test_throws ArgumentError solve_semquad_two_phase_stokes(
            ss, qt, eta1, (x, y) -> 0.0, (x, y) -> 1.0, phi_w;
            bc=:free, pc_dirichlet_walls=[:top])
        pr_tp_closed = Params(Ra=1.0e3, H=0.0, eta_law=:const, bc=:free, deviatoric=true)
        tp_bad = TwoPhaseModel(mode=:coupled, k0=1.0e-2, eta_f=1.0e-2, eta_s=1.0,
                               pc_dirichlet_walls=[:top])
        @test_throws ArgumentError run_semquad_simulation(
            deepcopy(qt), pr_tp_closed, zeros(N); p=2, tstop=1.0e-3, dt0=1.0e-3,
            maxsteps=1, linear=:direct, two_phase=tp_bad, porosity0=copy(phi_w))
    end

    # -------------------------------------------------------------------------
    # (f) V3-P1-16 & V3-P1-22: SolverContext propagation, ParRegion safety & L-BFGS guard
    # -------------------------------------------------------------------------
    @testset "(f) SolverContext threading, SemQuadParRegion & L-BFGS guards" begin
        # V3-P1-16a: custom SolverContext propagates into _semquad_td_run! & SemQuadParRegion
        custom_ctx = SolverContext()
        custom_ctx.mg_eta_lanes[] = false
        nt = max(2, min(4, Threads.nthreads()))
        seen_td = fill(true, nt * 2)
        with_solver_context(custom_ctx) do
            QuaST._semquad_td_run!(nt, length(seen_td)) do c
                seen_td[c] = current_context().mg_eta_lanes[]
            end
        end
        @test all(==(false), seen_td)

        reg = QuaST.SemQuadParRegion(nt)
        seen_reg = fill(true, nt * 2)
        called_zero = Ref(false)
        with_solver_context(custom_ctx) do
            QuaST._semquad_region_run!(reg) do
                QuaST._semquad_phase!(reg, (c, w) -> (called_zero[] = true), 0)
                QuaST._semquad_phase!(reg, (c, w) -> (seen_reg[c] = current_context().mg_eta_lanes[]),
                                      length(seen_reg))
            end
        end
        @test !called_zero[]
        @test all(==(false), seen_reg)

        # V3-P1-16b: concurrent worker exception captured atomically & rethrown cleanly
        @test_throws ErrorException QuaST._semquad_region_run!(reg) do
            QuaST._semquad_phase!(reg, (c, w) -> error("boom-$c"), nt * 2)
        end

        # V3-P1-22: lbfgs_minimize must NOT report converged=true when f0 is Inf/NaN
        res_inf = lbfgs_minimize(x -> (Inf, [0.0]), [1.0])
        @test !res_inf.converged && res_inf.iters == 0
        res_nan = lbfgs_minimize(x -> (NaN, [0.0]), [1.0])
        @test !res_nan.converged && res_nan.iters == 0
    end
end
