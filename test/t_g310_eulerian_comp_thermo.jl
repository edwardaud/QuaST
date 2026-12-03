using Test
using LinearAlgebra
using QuaST

@testset "G310: Stage V5 Eulerian DG-SEM / CG-EV Composition & ThermoTable EOS" begin
    # ------------------------------------------------------------------
    # (a) Locally conservative DG-SEM: mass conservation, Zhang-Shu bounds,
    #     high-order convergence, 2:1 AMR transfer, and periodic ring seam
    # ------------------------------------------------------------------
    @testset "(a) DG-SEM conservation, bounds, order, 2:1 AMR & periodic seam" begin
        # (a1) 2:1 non-conforming AMR mesh: free-stream preservation, exact
        # mass conservation (< 1e-13), and strict [0, 1] bounds.
        qt = Quadtree(3; cells_x=4, cells_y=4, Lx=1.0)
        for lf in collect(qt.leaves)
            if lf[2] >= 2 && lf[3] < 2
                refine!(qt, lf)
            end
        end
        balance!(qt)
        @test max_face_level_jump(qt) == 1
        sq = make_semquad(qt, 2)

        # Free-stream preservation: C == 0.7 stays constant across 2:1 hanging faces
        # under an exact polynomial divergence-free velocity (solid-body rotation).
        ux_rot = Float64[-(y - 0.5) for (x, y) in sq.coords]
        uz_rot = Float64[(x - 0.5) for (x, y) in sq.coords]
        dg_const = init_dg_field(sq, (x, y) -> 0.7; bounds=(0.0, 1.0))
        advance_dg_field!(dg_const, sq, qt, ux_rot, uz_rot, 0.15;
                          cfl=0.4, limit=false, inflow_fun=(x, y) -> 0.7)
        @test maximum(abs.(dg_const.vals .- 0.7)) < 1.0e-12

        # Closed-box sinusoidal vortex (non-locally-div-free on Q_2) + sharp step
        # disk advected across 2:1 hanging faces with conservative Zhang-Shu limiter.
        ux = Float64[-sin(pi * x) * cos(pi * y) for (x, y) in sq.coords]
        uz = Float64[cos(pi * x) * sin(pi * y) for (x, y) in sq.coords]
        dg_step = init_dg_field(sq, (x, y) -> hypot(x - 0.5, y - 0.35) < 0.22 ? 1.0 : 0.0;
                                bounds=(0.0, 1.0), project=true)
        m0 = dg_mass(dg_step, sq)
        advance_dg_field!(dg_step, sq, qt, ux, uz, 0.35; cfl=0.4, limit=true)
        m1 = dg_mass(dg_step, sq)
        @test abs(m1 - m0) / m0 < 1.0e-13
        @test minimum(dg_step.vals) >= 0.0
        @test maximum(dg_step.vals) <= 1.0

        # Projection to SemQuad preserves bounds & integrates closely to DG mass.
        c_cg = dg_to_semquad(dg_step, sq, qt; clamp_bounds=(0.0, 1.0))
        @test length(c_cg) == sq.N
        @test minimum(c_cg) >= 0.0 && maximum(c_cg) <= 1.0

        # (a2) High-order convergence (Q_2 -> O(h^3)) for smooth solid-body
        # rotation of an interior Gaussian blob by pi/2 around (0.5, 0.5).
        omega_rot = 2.0 * pi
        t_rot = 0.25  # quarter turn: (0.65, 0.5) -> (0.5, 0.65)
        sig = 0.06
        c_init(x, y) = exp(-((x - 0.65)^2 + (y - 0.5)^2) / (2.0 * sig^2))
        c_exact(x, y) = exp(-((x - 0.5)^2 + (y - 0.65)^2) / (2.0 * sig^2))
        errs = Float64[]
        for nc in (8, 16, 32)
            qt_c = Quadtree(2; cells_x=nc, cells_y=nc, Lx=1.0)
            sq_c = make_semquad(qt_c, 2)
            ux_r = Float64[-omega_rot * (y - 0.5) for (x, y) in sq_c.coords]
            uz_r = Float64[omega_rot * (x - 0.5) for (x, y) in sq_c.coords]
            dg_r = init_dg_field(sq_c, c_init; bounds=(0.0, 1.0))
            mr0 = dg_mass(dg_r, sq_c)
            advance_dg_field!(dg_r, sq_c, qt_c, ux_r, uz_r, t_rot;
                              cfl=0.35, limit=true, inflow_fun=(x, y) -> 0.0)
            mr1 = dg_mass(dg_r, sq_c)
            @test abs(mr1 - mr0) / mr0 < (nc == 32 ? 1.0e-6 : 5.0e-3)
            @test minimum(dg_r.vals) >= 0.0 && maximum(dg_r.vals) <= 1.0
            dg_ex = init_dg_field(sq_c, c_exact; bounds=(0.0, 1.0))
            M_c = QuaST._dg_leaf_masses(sq_c, dg_r.leaves)
            l2 = sqrt(sum(M_c[k] * (dg_r.vals[k] - dg_ex.vals[k])^2 for k in eachindex(M_c)))
            push!(errs, l2)
        end
        ord12 = log2(errs[1] / errs[2])
        ord23 = log2(errs[2] / errs[3])
        @test ord23 > 2.75
        @test errs[3] < 5.0e-4

        # (a3) Exact locally conservative 1->4 refinement & 4->1 coarsening transfer.
        qt_a = Quadtree(3; cells_x=4, cells_y=4, Lx=1.0)
        sq_a = make_semquad(qt_a, 2)
        dg_a = init_dg_field(sq_a, (x, y) -> 0.5 + 0.4 * sin(2 * pi * x) * cos(pi * y);
                             bounds=(0.0, 1.0))
        ma0 = dg_mass(dg_a, sq_a)
        qt_b = deepcopy(qt_a)
        for lf in collect(qt_b.leaves)
            if lf[2] < 2 && lf[3] < 2
                refine!(qt_b, lf)
            end
        end
        balance!(qt_b)
        sq_b = make_semquad(qt_b, 2)
        dg_b = transfer_dg_field(dg_a, sq_a, sq_b, qt_b; limit=true)
        @test abs(dg_mass(dg_b, sq_b) - ma0) < 1.0e-13
        @test minimum(dg_b.vals) >= 0.0 && maximum(dg_b.vals) <= 1.0
        # Now coarsen back to qt_a (4->1 exact L2 mass-preserving coarsening):
        dg_back = transfer_dg_field(dg_b, sq_b, sq_a, qt_a; limit=true)
        @test abs(dg_mass(dg_back, sq_a) - ma0) < 1.0e-13
        @test maximum(abs.(dg_back.vals - dg_a.vals)) < 1.0e-12

        # (a4) Mapped periodic PolarAnnulus ring: advection right across the
        # periodic seam phi = 0 == 2*pi preserves mass & bounds cleanly!
        ring = PolarAnnulus(1.22, 2.22, 2.0 * pi; seam=:periodic)
        qt_ring = Quadtree(2; cells_x=4, cells_y=16, Lx=0.25, seam=:periodic)
        sq_ring = make_semquad(qt_ring, 2; geom=ring)
        # Solid-body counter-clockwise rotation u = (-y, x) -> angular speed omega = 1.
        ux_ring = Float64[-y for (x, y) in sq_ring.coords]
        uz_ring = Float64[x for (x, y) in sq_ring.coords]
        # Place blob near phi = -0.35 (2pi - 0.35) and rotate by +0.70 rad across phi = 0.
        r_mid = 1.72
        phi0 = -0.35
        x0_b = r_mid * cos(phi0); y0_b = r_mid * sin(phi0)
        dg_ring = init_dg_field(sq_ring, (x, y) -> exp(-((x - x0_b)^2 + (y - y0_b)^2) / (2 * 0.18^2));
                                bounds=(0.0, 1.0))
        mr_0 = dg_mass(dg_ring, sq_ring)
        advance_dg_field!(dg_ring, sq_ring, qt_ring, ux_ring, uz_ring, 0.70;
                          cfl=0.35, limit=true)
        mr_1 = dg_mass(dg_ring, sq_ring)
        @test abs(mr_1 - mr_0) / mr_0 < 1.0e-12
        @test minimum(dg_ring.vals) >= 0.0 && maximum(dg_ring.vals) <= 1.0
        # Peak should now sit near phi = +0.35:
        c_ring_cg = dg_to_semquad(dg_ring, sq_ring, qt_ring; clamp_bounds=(0.0, 1.0))
        imax = argmax(c_ring_cg)
        xm_r, ym_r = sq_ring.coords[imax]
        @test abs(atan(ym_r, xm_r) - 0.35) < 0.12
    end

    # ------------------------------------------------------------------
    # (b) CG-SEM + Scalar EV & van Keken (1997) Case 1a Three-Way Parity
    #     (DG-SEM vs CG-EV vs Stage U2 PIC Tracers) + Coupled DG + AMR
    # ------------------------------------------------------------------
    @testset "(b) CG-EV diffusion/transport & van Keken 1997 DG vs EV vs PIC" begin
        # (b1) CG-EV exact diffusive decay rate with u = 0, kappa > 0.
        qt_d = Quadtree(2; cells_x=8, cells_y=4, Lx=2.0)
        sq_d = make_semquad(qt_d, 2)
        u0 = zeros(Float64, sq_d.N)
        k_mode = pi / 2.0
        kappa = 0.25
        C_n = Float64[0.5 + 0.4 * cos(k_mode * x) for (x, y) in sq_d.coords]
        C_p = copy(C_n)
        dt_d = 0.02
        for st in 1:10
            C_new = solve_semquad_composition_ev(
                sq_d, qt_d, C_n, C_p, u0, u0, dt_d, dt_d, st == 1;
                ev=0.0, ev_cmax=0.0, kappa=kappa, clamp_bounds=nothing)
            C_p = C_n; C_n = C_new
        end
        amp_num = 0.5 * (maximum(C_n) - minimum(C_n))
        amp_ex = 0.4 * exp(-kappa * k_mode^2 * (10 * dt_d))
        @test abs(amp_num - amp_ex) / amp_ex < 0.01

        # (b2) van Keken et al. (1997) Case 1a RTI three-way cross-verification:
        #   DG-SEM vs CG-EV vs PIC Tracers on identical 16x16 Q_2 mesh.
        Lx_vk = 0.9142
        qt_vk = Quadtree(4; Lx=Lx_vk)
        for _ in 1:4
            for lf in collect(qt_vk.leaves)
                refine!(qt_vk, lf)
            end
        end
        balance!(qt_vk)
        sq_vk = make_semquad(qt_vk, 2)
        pr_vk = Params(Ra=1.0, H=0.0, eta_law=:expT, deta_T=1.0,
                       Twall_bot=0.0, Twall_top=0.0,
                       bc=:free, wall_bc=(:free, :free, :rigid, :rigid),
                       comp_B=-1.0, deta_C=1.0)
        th0_vk = [-semquad_base_T(pr_vk, y) for (x, y) in sq_vk.coords]
        y_iface(x) = 0.2 + 0.02 * cos(pi * x / Lx_vk)

        # 1. Locally conservative DG-SEM initialized via exact sub-cell L^2
        #    projection of the sharp compositional interface (no artificial smoothing).
        dg0_vk = init_dg_field(sq_vk, (x, y) -> y < y_iface(x) ? 1.0 : 0.0;
                               name="light", bounds=(0.0, 1.0), project=true)
        m_vk0 = dg_mass(dg0_vk, sq_vk)
        res_dg = run_semquad_simulation(
            deepcopy(qt_vk), pr_vk, copy(th0_vk); p=2,
            dt0=2.5, dtmax=5.0, cfl=0.5, tstop=245.0, maxsteps=120,
            linear=:direct, dg_fields=dg0_vk, dg_cfl=0.45, dg_limit=true,
            context=SolverContext())

        # 2. CG-SEM + Scalar Entropy Viscosity (Kronbichler et al. 2012 cmax=0.052)
        c0_ev = dg_to_semquad(dg0_vk, sq_vk, qt_vk; clamp_bounds=(0.0, 1.0))
        res_ev = run_semquad_simulation(
            deepcopy(qt_vk), pr_vk, copy(th0_vk); p=2,
            dt0=2.5, dtmax=5.0, cfl=0.5, tstop=245.0, maxsteps=120,
            linear=:direct, comp_ev_fields=[c0_ev],
            comp_ev_c=0.5, comp_ev_cmax=0.052, comp_kappa=0.0,
            context=SolverContext())

        # 3. Stage U2 Lagrangian PIC tracers reference
        sw_vk = init_tracers(sq_vk, (x, y) -> y < y_iface(x) ? 1.0 : 0.0;
                             per_leaf=16, placement=:regular, names=["light"])
        res_pic = run_semquad_simulation(
            deepcopy(qt_vk), pr_vk, copy(th0_vk); p=2,
            dt0=2.5, dtmax=5.0, cfl=0.5, tstop=245.0, maxsteps=120,
            linear=:direct, tracers=sw_vk,
            tracer_projection=:cell_average, tracer_clamp=(0.0, 1.0),
            context=SolverContext())

        function _first_peak(hist)
            ts = [r[1] for r in hist]
            vs = [r[5] for r in hist]
            ipk = argmax(vs)
            for k in 2:(length(vs) - 1)
                if vs[k] > vs[k - 1] && vs[k] >= vs[k + 1] && vs[k] > 0.5 * maximum(vs)
                    ipk = k
                    break
                end
            end
            return ts[ipk], vs[ipk]
        end

        t_dg, v_dg = _first_peak(res_dg.history)
        t_ev, v_ev = _first_peak(res_ev.history)
        t_pic, v_pic = _first_peak(res_pic.history)

        # Published van Keken (1997) Case 1a: Vrms_peak ~ 0.00309, t_peak ~ 208-220.
        @test 0.00275 <= v_dg <= 0.00340
        @test 190.0 <= t_dg <= 238.0
        @test 0.00270 <= v_ev <= 0.00340
        @test 190.0 <= t_ev <= 240.0
        # Cross-verification parity: DG-SEM and CG-EV agree closely with PIC!
        @test abs(v_dg - v_pic) / v_pic < 0.08
        @test abs(t_dg - t_pic) / t_pic < 0.10
        @test abs(v_ev - v_pic) / v_pic < 0.12
        # DG-SEM mass conservation over the ENTIRE nonlinear diapir evolution!
        m_vk1 = dg_mass(res_dg.dg_fields[1], res_dg.ss.su)
        @test abs(m_vk1 - m_vk0) / m_vk0 < 1.0e-12
        @test minimum(res_dg.dg_fields[1].vals) >= 0.0
        @test maximum(res_dg.dg_fields[1].vals) <= 1.0
        @test dg_entrainment(res_dg.dg_fields[1], res_dg.ss.su; y_above=0.2) > 0.25

        # (b3) Coupled DG-SEM + dynamic AMR driver run preserves mass & bounds!
        qt_amr = Quadtree(3; cells_x=4, cells_y=4, Lx=1.0)
        sq_amr = make_semquad(qt_amr, 2)
        pr_amr = Params(Ra=1.0e3, H=0.0, eta_law=:expT, deta_T=1.0,
                        bc=:free, comp_B=0.2)
        th_amr = Float64[0.1 * sin(pi * y) * cos(pi * x) for (x, y) in sq_amr.coords]
        dg_amr0 = init_dg_field(sq_amr, (x, y) -> y < 0.3 ? 1.0 : 0.0; bounds=(0.0, 1.0))
        m_amr0 = dg_mass(dg_amr0, sq_amr)
        res_amr = run_semquad_simulation(
            deepcopy(qt_amr), pr_amr, th_amr; p=2,
            dt0=2.0e-3, tstop=1.0, maxsteps=4,
            amr_every=2, refine_frac=0.3, coarsen_frac=0.05, max_level=3,
            linear=:direct, dg_fields=dg_amr0, dg_limit=true,
            context=SolverContext())
        m_amr1 = dg_mass(res_amr.dg_fields[1], res_amr.ss.su)
        @test abs(m_amr1 - m_amr0) / m_amr0 < 1.0e-12
        @test minimum(res_amr.dg_fields[1].vals) >= 0.0
        @test maximum(res_amr.dg_fields[1].vals) <= 1.0

        # Mutually exclusive backend guard:
        @test_throws ArgumentError run_semquad_simulation(
            deepcopy(qt_amr), pr_amr, th_amr; p=2, dt0=1.0e-3, tstop=2.0e-3,
            maxsteps=1, tracers=init_tracers(sq_amr, (x, y) -> 0.5; per_leaf=4),
            dg_fields=dg_amr0)

        # (b4) Additive HDF5 checkpoint/restart round-trip parity for DG-SEM & CG-EV!
        mktempdir() do td
            ck_dg = joinpath(td, "dg_ckpt.h5")
            res_dg_full = run_semquad_simulation(
                deepcopy(qt_amr), pr_amr, copy(th_amr); p=2,
                dt0=2.0e-3, dtmax=2.0e-3, tstop=1.0, maxsteps=4,
                linear=:direct, dg_fields=dg_amr0, dg_limit=true,
                context=SolverContext())
            run_semquad_simulation(
                deepcopy(qt_amr), pr_amr, copy(th_amr); p=2,
                dt0=2.0e-3, dtmax=2.0e-3, tstop=1.0, maxsteps=2,
                linear=:direct, dg_fields=dg_amr0, dg_limit=true,
                checkpoint_path=ck_dg, checkpoint_every=2,
                context=SolverContext())
            res_dg_res = run_semquad_simulation(
                deepcopy(qt_amr), pr_amr, copy(th_amr); p=2,
                dt0=2.0e-3, dtmax=2.0e-3, tstop=1.0, maxsteps=4,
                linear=:direct, restart_from=ck_dg, dg_limit=true,
                context=SolverContext())
            @test maximum(abs.(res_dg_res.dg_fields[1].vals .- res_dg_full.dg_fields[1].vals)) < 1.0e-12
            @test maximum(abs.(res_dg_res.theta .- res_dg_full.theta)) < 1.0e-12

            ck_ev = joinpath(td, "ev_ckpt.h5")
            c_ev0 = Float64[y < 0.3 ? 1.0 : 0.0 for (x, y) in sq_amr.coords]
            res_ev_full = run_semquad_simulation(
                deepcopy(qt_amr), pr_amr, copy(th_amr); p=2,
                dt0=2.0e-3, dtmax=2.0e-3, tstop=1.0, maxsteps=4,
                linear=:direct, comp_ev_fields=[copy(c_ev0)],
                context=SolverContext())
            run_semquad_simulation(
                deepcopy(qt_amr), pr_amr, copy(th_amr); p=2,
                dt0=2.0e-3, dtmax=2.0e-3, tstop=1.0, maxsteps=2,
                linear=:direct, comp_ev_fields=[copy(c_ev0)],
                checkpoint_path=ck_ev, checkpoint_every=2,
                context=SolverContext())
            res_ev_res = run_semquad_simulation(
                deepcopy(qt_amr), pr_amr, copy(th_amr); p=2,
                dt0=2.0e-3, dtmax=2.0e-3, tstop=1.0, maxsteps=4,
                linear=:direct, restart_from=ck_ev,
                context=SolverContext())
            @test maximum(abs.(res_ev_res.comp[1] .- res_ev_full.comp[1])) < 1.0e-12
            @test maximum(abs.(res_ev_res.theta .- res_ev_full.theta)) < 1.0e-12
        end
    end

    # ------------------------------------------------------------------
    # (c) Zero-Dependency ThermoTable Parsers (Perple_X, HeFESTo, BurnMan)
    #     and Bilinear / C^1 Bicubic Interpolation
    # ------------------------------------------------------------------
    @testset "(c) Perple_X / HeFESTo / BurnMan ThermoTable parsers & interpolation" begin
        # Synthetic nonlinear analytical mantle EOS (SI units):
        rho_ex(T, P) = 3300.0 * (1.0 - 3.0e-5 * (T - 300.0)) * (1.0 + 4.0 * P / 1.3e11)^(0.25)
        drho_dT_ex(T, P) = -3300.0 * 3.0e-5 * (1.0 + 4.0 * P / 1.3e11)^(0.25)
        drho_dP_ex(T, P) = 3300.0 * (1.0 - 3.0e-5 * (T - 300.0)) *
                           (1.0 / 1.3e11) * (1.0 + 4.0 * P / 1.3e11)^(-0.75)
        alpha_ex(T, P) = 3.0e-5 / (1.0 + 1.5e-11 * P)
        cp_ex(T, P) = 1200.0 + 0.05 * (T - 300.0)
        vp_ex(T, P) = 8000.0 + 3.5e-8 * P - 0.45 * (T - 300.0)   # m/s
        vs_ex(T, P) = 4450.0 + 2.0e-8 * P - 0.30 * (T - 300.0)   # m/s

        T_grid = collect(range(300.0, 4300.0; length=21))         # dT = 200 K
        P_bar = collect(range(0.0, 1.4e6; length=29))             # 0..140 GPa in bar
        P_pa = P_bar .* 1.0e5

        mktempdir() do tmp
            # (c1) Perple_X 13-line `.tab` with T(K) inner, P(bar) outer, km/s velocities
            px_tp = joinpath(tmp, "pyrolite_TP.tab")
            open(px_tp, "w") do io
                println(io, "6.9.1")
                println(io, "pyrolite_TP")
                println(io, "2")
                println(io, "T(K)")
                println(io, T_grid[1])
                println(io, T_grid[2] - T_grid[1])
                println(io, length(T_grid))
                println(io, "P(bar)")
                println(io, P_bar[1])
                println(io, P_bar[2] - P_bar[1])
                println(io, length(P_bar))
                println(io, "7")
                println(io, "T(K) P(bar) rho,kg/m3 alpha,1/K cp,J/K/kg vp,km/s vs,km/s")
                for pb in P_bar, tk in T_grid
                    pp = pb * 1.0e5
                    println(io, tk, " ", pb, " ", rho_ex(tk, pp), " ",
                            alpha_ex(tk, pp), " ", cp_ex(tk, pp), " ",
                            vp_ex(tk, pp) / 1.0e3, " ", vs_ex(tk, pp) / 1.0e3)
                end
            end

            # (c2) Perple_X 13-line `.tab` with reversed P(bar) inner, T(K) outer
            px_pt = joinpath(tmp, "pyrolite_PT.tab")
            open(px_pt, "w") do io
                println(io, "7.1.5")
                println(io, "pyrolite_PT")
                println(io, "2")
                println(io, "P(bar)")
                println(io, P_bar[1])
                println(io, P_bar[2] - P_bar[1])
                println(io, length(P_bar))
                println(io, "T(K)")
                println(io, T_grid[1])
                println(io, T_grid[2] - T_grid[1])
                println(io, length(T_grid))
                println(io, "5")
                println(io, "rho,kg/m3 alpha,1/K cp,J/K/kg vp,km/s vs,km/s")
                for tk in T_grid, pb in P_bar
                    pp = pb * 1.0e5
                    println(io, rho_ex(tk, pp), " ", alpha_ex(tk, pp), " ",
                            cp_ex(tk, pp), " ", vp_ex(tk, pp) / 1.0e3, " ",
                            vs_ex(tk, pp) / 1.0e3)
                end
            end

            # (c3) BurnMan CSV with comments, GPa pressure, km/s velocities
            bm_csv = joinpath(tmp, "burnman_pyrolite.csv")
            open(bm_csv, "w") do io
                println(io, "# BurnMan exported pyrolite lookup table")
                println(io, "T(K),P(GPa),rho(kg/m3),alpha(1/K),cp(J/kg/K),vp(km/s),vs(km/s)")
                for pp in P_pa, tk in T_grid
                    println(io, tk, ",", pp / 1.0e9, ",", rho_ex(tk, pp), ",",
                            alpha_ex(tk, pp), ",", cp_ex(tk, pp), ",",
                            vp_ex(tk, pp) / 1.0e3, ",", vs_ex(tk, pp) / 1.0e3)
                end
            end

            # (c4) HeFESTo whitespace ASCII table with commented header, GPa & m/s
            hf_dat = joinpath(tmp, "hefesto_pyrolite.dat")
            open(hf_dat, "w") do io
                println(io, "# HeFESTo mineral physics table")
                println(io, "# P(GPa) T(K) rho alpha cp vp vs")
                for tk in T_grid, pp in P_pa
                    println(io, pp / 1.0e9, " ", tk, " ", rho_ex(tk, pp), " ",
                            alpha_ex(tk, pp), " ", cp_ex(tk, pp), " ",
                            vp_ex(tk, pp), " ", vs_ex(tk, pp))
                end
            end

            tbl_tp = load_thermo_table(px_tp)
            tbl_pt = load_perplex_table(px_pt)
            tbl_bm = load_thermo_table(bm_csv)
            tbl_hf = load_thermo_table(hf_dat)

            @test tbl_tp.format === :perplex
            @test tbl_pt.format === :perplex
            @test tbl_bm.format === :csv
            @test tbl_hf.format === :hefesto
            @test tbl_tp.unif_T && tbl_tp.unif_P

            # All four parsers recover identical SI matrices to machine precision!
            for tbl in (tbl_pt, tbl_bm, tbl_hf)
                @test maximum(abs.(tbl.T - tbl_tp.T)) < 1.0e-10
                @test maximum(abs.(tbl.P - tbl_tp.P)) < 1.0e-4
                @test maximum(abs.(tbl.rho - tbl_tp.rho)) < 1.0e-9
                @test maximum(abs.(tbl.alpha - tbl_tp.alpha)) < 1.0e-14
                @test maximum(abs.(tbl.cp - tbl_tp.cp)) < 1.0e-9
                @test maximum(abs.(tbl.vp - tbl_tp.vp)) < 1.0e-8
                @test maximum(abs.(tbl.vs - tbl_tp.vs)) < 1.0e-8
            end

            # Off-grid interpolation accuracy: bicubic strictly beats bilinear
            # on curved density EOS and recovers exact (drho_dT, drho_dP).
            Tq = 2175.0; Pq = 67.3e9
            ev_lin = thermo_eval(tbl_tp, Tq, Pq; interp=:bilinear)
            ev_cub = thermo_eval(tbl_tp, Tq, Pq; interp=:bicubic)
            err_lin = abs(ev_lin.rho - rho_ex(Tq, Pq)) / rho_ex(Tq, Pq)
            err_cub = abs(ev_cub.rho - rho_ex(Tq, Pq)) / rho_ex(Tq, Pq)
            @test err_lin < 1.0e-4
            @test err_cub < 1.0e-6
            @test err_cub < err_lin
            @test isapprox(ev_cub.drho_dT, drho_dT_ex(Tq, Pq); rtol=1.0e-4)
            @test isapprox(ev_cub.drho_dP, drho_dP_ex(Tq, Pq); rtol=1.0e-3)
            @test isapprox(ev_cub.vp, vp_ex(Tq, Pq); rtol=1.0e-6)
            @test isapprox(ev_cub.vs, vs_ex(Tq, Pq); rtol=1.0e-6)

            # Out-of-bounds clamping stays finite and equals boundary values.
            ev_lo = thermo_eval(tbl_tp, 100.0, -5.0; interp=:bilinear)
            @test isapprox(ev_lo.rho, rho_ex(T_grid[1], P_pa[1]); rtol=1.0e-12)
            ev_hi = thermo_eval(tbl_tp, 9999.0, 5.0e11; interp=:bicubic)
            @test isapprox(ev_hi.rho, rho_ex(T_grid[end], P_pa[end]); rtol=1.0e-12)
        end

        # Validation guards.
        @test_throws ArgumentError load_thermo_table("/nonexistent/file.tab")
        @test_throws ArgumentError thermo_eval(
            thermo_table_from_functions([300.0, 1000.0], [0.0, 1.0e10];
                                        rho_fun=(T, P) -> 3300.0,
                                        alpha_fun=(T, P) -> 3.0e-5,
                                        cp_fun=(T, P) -> 1200.0),
            500.0, 1.0e9; interp=:nearest)
    end

    # ------------------------------------------------------------------
    # (d) SemRefState(eos=:table) vs Analytic Adams-Williamson & Murnaghan,
    #     ALA Compressible Convection & Seismic Velocity Tomography Diagnostics
    # ------------------------------------------------------------------
    @testset "(d) SemRefState(eos=:table), ALA convection & seismic diagnostics" begin
        sc = MantleScales(; D=2.89e6, rho0=3300.0, g=9.8, alpha=3.0e-5,
                          cp=1250.0, dT=2500.0, T_surf=300.0,
                          kappa=1.0e-6, eta0=1.0e22)
        Di = dissipation_number(sc)
        P_scale = sc.rho0 * sc.g * sc.D
        T_grid = collect(range(200.0, 4500.0; length=45))
        P_grid = collect(range(0.0, 2.0 * P_scale; length=129))

        # (d1) Adams-Williamson exact parity: rho(P) = rho0 + (alpha / cp) * P
        tbl_aw = thermo_table_from_functions(
            T_grid, P_grid;
            rho_fun=(T, P) -> sc.rho0 + (sc.alpha / sc.cp) * P,
            alpha_fun=(T, P) -> sc.alpha,
            cp_fun=(T, P) -> sc.cp)
        rs_aw_exact = SemRefState(; Tsurf=sc.T_surf / sc.dT, alpha=1.0, cp=1.0,
                                  g=Di, rho0=1.0, eos=:adams_williamson, nz=129)
        rs_aw_tbl = SemRefState(; eos=:table, table=tbl_aw, scale=sc,
                                Tsurf_K=sc.T_surf, nz=129, table_interp=:bilinear)
        for z in (0.0, 0.25, 0.5, 0.75, 1.0)
            @test isapprox(semquad_Tad(rs_aw_tbl, z), semquad_Tad(rs_aw_exact, z); rtol=1.0e-6)
            @test isapprox(semquad_dTad_dz(rs_aw_tbl, z), semquad_dTad_dz(rs_aw_exact, z); rtol=1.0e-6)
            @test isapprox(semquad_rho(rs_aw_tbl, z), semquad_rho(rs_aw_exact, z); rtol=1.0e-6)
            @test isapprox(semquad_drho_dz(rs_aw_tbl, z), semquad_drho_dz(rs_aw_exact, z); rtol=1.0e-5)
        end

        # (d2) Murnaghan EOS exact parity: K_S(P) = K0_si + K0prime * P
        K0_si = 1.3e11
        K0prime = 4.0
        tbl_murn = thermo_table_from_functions(
            T_grid, P_grid;
            rho_fun=(T, P) -> sc.rho0 * (1.0 + K0prime * P / K0_si)^(1.0 / K0prime),
            alpha_fun=(T, P) -> sc.alpha,
            cp_fun=(T, P) -> sc.cp)
        # Note: in QuaST `eos=:murnaghan`, `dp/dy = -rho*g` and `drho/dy = -rho^2*g/(K0+K0'*p)`
        # so with `g = Di`, nondimensional `p` is scaled by `Di`, hence `K0_nd = (K0_si / P_scale) * Di`.
        rs_murn_exact = SemRefState(; Tsurf=sc.T_surf / sc.dT, alpha=1.0, cp=1.0,
                                    g=Di, rho0=1.0, eos=:murnaghan, nz=129,
                                    K0=(K0_si / P_scale) * Di, K0prime=K0prime)
        rs_murn_tbl = SemRefState(; eos=:table, table=tbl_murn, scale=sc,
                                  Tsurf_K=sc.T_surf, nz=129, table_interp=:bicubic)
        for z in (0.0, 0.25, 0.5, 0.75, 1.0)
            @test isapprox(semquad_rho(rs_murn_tbl, z), semquad_rho(rs_murn_exact, z); rtol=1.0e-4)
            @test isapprox(semquad_drho_dz(rs_murn_tbl, z), semquad_drho_dz(rs_murn_exact, z); rtol=1.0e-3)
            @test isapprox(semquad_Tad(rs_murn_tbl, z), semquad_Tad(rs_murn_exact, z); rtol=1.0e-5)
        end

        # (d3) Full pyrolite-like table with 410/660 km density steps + seismic
        # velocities: run compressible ALA simulation + compute tomography maps!
        rho_pyro(T, P) = begin
            base = sc.rho0 * (1.0 - sc.alpha * (T - sc.T_surf)) *
                   (1.0 + 4.0 * P / 1.3e11)^0.25
            # Smooth 410 km (~13.5 GPa) and 660 km (~23.5 GPa) jumps
            j410 = 180.0 * 0.5 * (1.0 + tanh((P - 13.5e9) / 1.5e9))
            j660 = 350.0 * 0.5 * (1.0 + tanh((P - 23.5e9) / 1.5e9))
            base + j410 + j660
        end
        vp_pyro(T, P) = 8000.0 + 4.0e-8 * P - 0.5 * (T - sc.T_surf)
        vs_pyro(T, P) = 4450.0 + 2.2e-8 * P - 0.35 * (T - sc.T_surf)
        tbl_pyro = thermo_table_from_functions(
            T_grid, P_grid;
            rho_fun=rho_pyro,
            alpha_fun=(T, P) -> sc.alpha / (1.0 + 0.5 * P / P_scale),
            cp_fun=(T, P) -> sc.cp,
            vp_fun=vp_pyro, vs_fun=vs_pyro, name="pyrolite_synth")

        rs_pyro = SemRefState(; eos=:table, table=tbl_pyro, scale=sc,
                              Tsurf_K=sc.T_surf, nz=129, table_interp=:bicubic)
        @test semquad_rho(rs_pyro, 0.0) > semquad_rho(rs_pyro, 1.0)
        @test semquad_P_hydro(rs_pyro, 0.0) > 1.0
        @test semquad_P_hydro(rs_pyro, 1.0) == 0.0

        # Run transient ALA convection driven by `rs_pyro`!
        qt_p = Quadtree(2; cells_x=4, cells_y=4, Lx=1.0)
        sq_p = make_semquad(qt_p, 2)
        Tsurf_nd = sc.T_surf / sc.dT
        pr_p = Params(; Ra=1.0e4, H=0.0, eta_law=:expT, deta_T=1.0, bc=:free,
                      refstate=rs_pyro, Di=Di,
                      heating_adiabatic=true, heating_dissipation=true,
                      rho_ref_weight=true, compress_p=true, compress_gamma=1.0,
                      deviatoric=true,
                      Twall_top=Tsurf_nd, Twall_bot=1.0 + Tsurf_nd)
        th0_p = Float64[(Tsurf_nd + (1.0 - y) + 0.15 * sin(pi * y) * cos(pi * x)) -
                        semquad_base_T(pr_p, y)
                        for (x, y) in sq_p.coords]
        res_p = run_semquad_simulation(
            deepcopy(qt_p), pr_p, th0_p; p=2,
            dt0=1.0e-3, tstop=5.0e-3, maxsteps=4,
            mass_form=:anelastic, linear=:direct,
            context=SolverContext())
        @test res_p.steps == 4
        @test all(isfinite, res_p.theta) && all(isfinite, res_p.ux)

        # Seismic velocity & tomography anomaly diagnostic on CartesianBox:
        seis = semquad_seismic_velocities(res_p.ss.su, pr_p, res_p.theta,
                                          tbl_pyro, sc;
                                          pv=res_p.pv, sp=res_p.ss.sp,
                                          interp=:bicubic, nbins=17)
        @test all(isfinite, seis.vp) && all(isfinite, seis.vs)
        @test all(isfinite, seis.dvp_pct) && all(isfinite, seis.dvs_pct)
        # Wavespeed increases from surface (bin end) to CMB (bin 1):
        @test seis.vp_mean[1] > seis.vp_mean[end]
        @test seis.vs_mean[1] > seis.vs_mean[end]
        # Hot rising plume at left (x = 0, y = 0.5) is slow (dvs < 0);
        # cold downwelling at right (x = 1, y = 0.5) is fast (dvs > 0)!
        i_hot = argmin([hypot(x - 0.0, y - 0.5) for (x, y) in res_p.ss.su.coords])
        i_cold = argmin([hypot(x - 1.0, y - 0.5) for (x, y) in res_p.ss.su.coords])
        @test seis.dvs_pct[i_hot] < -0.5
        @test seis.dvs_pct[i_cold] > 0.5
        @test seis.dvp_pct[i_hot] < -0.3
        @test seis.dvp_pct[i_cold] > 0.3

        # Also works seamlessly on mapped PolarAnnulus!
        ann = PolarAnnulus(1.22, 2.22, 0.5 * pi; seam=:wall)
        qt_ann = Quadtree(2; cells_x=4, cells_y=4, Lx=1.0)
        sq_ann = make_semquad(qt_ann, 2; geom=ann)
        th_ann = Float64[0.1 * sinpi(height(ann, x, y)) * cos(2 * atan(y, x))
                         for (x, y) in sq_ann.coords]
        seis_ann = semquad_seismic_velocities(sq_ann, pr_p, th_ann, tbl_pyro, sc)
        @test all(isfinite, seis_ann.vp) && all(isfinite, seis_ann.dvs_pct)
        @test seis_ann.vs_mean[1] > seis_ann.vs_mean[end]
    end
end
