using Test, LinearAlgebra, SparseArrays, QuaST

@testset "G340 Campaign V Stage V3: composite yielding, analytical MaterialModel derivs & symmetric two-phase MG/SemDGP/Anderson" begin

    # -------------------------------------------------------------------------
    # (a) :composite + Drucker-Prager / tensile cutoff & exact analytical derivs
    # -------------------------------------------------------------------------
    @testset "(a) :composite + yielding & analytical MaterialModel derivatives" begin
        # 1. Pointwise central-FD check of all 4 derivatives (dT, de, dp, dchi)
        #    across :isostress, :isostrain, viscous, undamped/damped plastic,
        #    tensile cutoff, Peierls, grain-size scaling, weakening, and soft floor.
        configs = [
            ("isostress_dp_damped",
             Params(Ra=1.0e4, eta_law=:composite, comp_rule=:isostress,
                    comp_Ad=0.5, comp_Ed=4.0, comp_Vd=0.8,
                    comp_As=0.8, comp_Es=6.0, comp_Vs=1.2, comp_n=3.0,
                    eta_T0=0.5, eta_min=1.0e-4, eta_max=1.0e4,
                    yield_c=0.8, yield_phi=0.35, yield_taumax=5.0,
                    yield_damper=0.25, weak_f=0.4, weak_eps_ref=1.0, grain_m=2.0)),
            ("isostrain_dp_soft",
             Params(Ra=1.0e4, eta_law=:composite, comp_rule=:isostrain,
                    comp_Ad=0.4, comp_Ed=3.5, comp_As=0.6, comp_Es=5.5, comp_n=3.5,
                    eta_T0=0.5, eta_min=1.0e-3, eta_max=1.0e4, eta_soft=2.0e-2,
                    yield_c=0.6, yield_phi=0.3, yield_taumax=4.0,
                    yield_damper=0.15, weak_f=0.5, weak_eps_ref=1.0)),
            ("isostress_tensile_peierls",
             Params(Ra=1.0e4, eta_law=:composite, comp_rule=:isostress,
                    comp_Ad=0.3, comp_Ed=4.0, comp_As=0.5, comp_Es=6.0, comp_n=3.0,
                    peierls_A=2.0, peierls_E=5.0, peierls_sigma=3.0,
                    peierls_p=0.5, peierls_q=1.0, peierls_n=2.0,
                    eta_T0=0.5, eta_min=1.0e-4, eta_max=1.0e4,
                    yield_c=2.5, yield_phi=0.4, yield_tensile=0.8,
                    yield_taumax=6.0, yield_damper=0.1,
                    weak_f=0.3, weak_eps_ref=1.0)),
        ]
        # Probe points spanning viscous, DP plastic, tensile plastic, and damped regimes
        pts = [
            (0.85, 0.4, 0.05,  2.0, 0.3, 1.0),   # hot/slow -> viscous composite
            (0.25, 0.7, 2.50,  1.2, 0.4, 1.3),   # cold/fast -> DP yielded + damped
            (0.20, 0.8, 3.00, -0.3, 0.35, 0.7),  # negative p -> tensile cutoff (when finite)
            (0.50, 0.5, 1.20,  0.6, 0.6, 0.85),  # intermediate
        ]
        for (lbl, pr) in configs
            for (T, y, ed, p, chi, dr) in pts
                eta0, dT, de, dp, dchi = QuaST._composite_vp_eta_and_derivs(
                    T, y, ed, p, chi, pr; d_ratio=dr)
                @test eta0 == semquad_visco_plastic_eta(T, y, ed, p, chi, pr; d_ratio=dr)
                @test dT == semquad_dp_deta_T(T, y, ed, p, chi, pr; d_ratio=dr)
                @test de == semquad_deta_dp_eps(T, y, ed, p, chi, pr; d_ratio=dr)
                @test dp == semquad_deta_dp(T, y, ed, p, chi, pr; d_ratio=dr)
                @test dchi == semquad_deta_chi(T, y, ed, p, chi, pr; d_ratio=dr)

                hT = 1.0e-6
                fd_T = (semquad_visco_plastic_eta(T + hT, y, ed, p, chi, pr; d_ratio=dr) -
                        semquad_visco_plastic_eta(T - hT, y, ed, p, chi, pr; d_ratio=dr)) / (2hT)
                he = 1.0e-6 * ed
                fd_e = (semquad_visco_plastic_eta(T, y, ed + he, p, chi, pr; d_ratio=dr) -
                        semquad_visco_plastic_eta(T, y, ed - he, p, chi, pr; d_ratio=dr)) / (2he)
                hp = 1.0e-6
                fd_p = (semquad_visco_plastic_eta(T, y, ed, p + hp, chi, pr; d_ratio=dr) -
                        semquad_visco_plastic_eta(T, y, ed, p - hp, chi, pr; d_ratio=dr)) / (2hp)
                hc = 1.0e-6
                fd_c = (semquad_visco_plastic_eta(T, y, ed, p, chi + hc, pr; d_ratio=dr) -
                        semquad_visco_plastic_eta(T, y, ed, p, chi - hc, pr; d_ratio=dr)) / (2hc)

                @test isapprox(dT, fd_T; rtol=1.0e-6, atol=1.0e-8)
                @test isapprox(de, fd_e; rtol=1.0e-6, atol=1.0e-8)
                @test isapprox(dp, fd_p; rtol=1.0e-6, atol=1.0e-8)
                @test isapprox(dchi, fd_c; rtol=1.0e-6, atol=1.0e-8)
            end
        end

        # Cold-underflow NaN safety (inv_diff == inv_disl == 0 -> eta_v == Inf)
        pr_cold = Params(Ra=1.0e4, eta_law=:composite, comp_rule=:isostress,
                         comp_Ad=1.0, comp_Ed=1.0e4, comp_As=1.0, comp_Es=1.0e4,
                         comp_n=3.0, eta_T0=0.05, eta_min=1.0e-4, eta_max=1.0e4,
                         yield_c=1.0, yield_phi=0.3, yield_damper=0.2)
        ec, dTc, dec, dpc, dcc = QuaST._composite_vp_eta_and_derivs(0.0, 0.5, 1.0, 0.5, 0.0, pr_cold)
        @test isfinite(ec) && isfinite(dTc) && isfinite(dec) && isfinite(dpc) && isfinite(dcc)
        @test dTc == 0.0

        # 2. Analytical MaterialModel mixing derivatives vs central FD across all 3 rules
        m1 = MaterialSpec(; name="mantle", eta_law=:composite,
                          comp_Ad=0.5, comp_Ed=4.0, comp_As=0.7, comp_Es=6.0, comp_n=3.0,
                          eta_T0=0.5, eta_min=1.0e-4, eta_max=1.0e4, eta_soft=1.0e-2,
                          yield_c=0.9, yield_phi=0.35, yield_tensile=0.6,
                          yield_damper=0.2, weak_f=0.4, weak_eps_ref=1.0)
        m2 = MaterialSpec(; name="crust", eta_law=:expT, deta_T=50.0,
                          eta_min=1.0e-4, eta_max=1.0e4,
                          yield_c=0.4, yield_phi=0.25, yield_damper=0.1,
                          weak_f=0.5, weak_eps_ref=1.0)
        w_mix = [0.65, 0.35]
        for rule in (:arithmetic, :harmonic, :geometric)
            mm = MaterialModel([m1, m2]; eta_averaging=rule)
            for (T, h, ed, p, chi) in [(0.3, 0.6, 2.0, 1.0, 0.35),
                                       (0.8, 0.4, 0.1, 0.5, 0.25),
                                       (0.25, 0.8, 2.5, -0.2, 0.4)]
                em, dTm, dem, dpm, dcm = QuaST._material_mix_eta_and_derivs(
                    mm, w_mix, T, h, ed, p, chi)
                @test isapprox(em, material_mix_eta(mm, w_mix, T, h, ed, p, chi); rtol=1.0e-14)
                hT = 1.0e-6; he = 1.0e-6 * ed; hp = 1.0e-6; hc = 1.0e-6
                @test isapprox(dTm, (material_mix_eta(mm, w_mix, T + hT, h, ed, p, chi) -
                                     material_mix_eta(mm, w_mix, T - hT, h, ed, p, chi)) / (2hT);
                               rtol=1.0e-6, atol=1.0e-8)
                @test isapprox(dem, (material_mix_eta(mm, w_mix, T, h, ed + he, p, chi) -
                                     material_mix_eta(mm, w_mix, T, h, ed - he, p, chi)) / (2he);
                               rtol=1.0e-6, atol=1.0e-8)
                @test isapprox(dpm, (material_mix_eta(mm, w_mix, T, h, ed, p + hp, chi) -
                                     material_mix_eta(mm, w_mix, T, h, ed, p - hp, chi)) / (2hp);
                               rtol=1.0e-6, atol=1.0e-8)
                @test isapprox(dcm, (material_mix_eta(mm, w_mix, T, h, ed, p, chi + hc) -
                                     material_mix_eta(mm, w_mix, T, h, ed, p, chi - hc)) / (2hc);
                               rtol=1.0e-6, atol=1.0e-8)
            end
        end

        # 3. End-to-end driver parity: :composite + DP yielding + weakening + grain size
        #    Newton vs Picard vs Anderson must converge to the exact same fixed point.
        qt = Quadtree(2; Lx=1.0, cells_x=4, cells_y=4)
        sq = make_semquad(qt, 2)
        pr_cy = Params(Ra=2.0e3, H=0.0, eta_law=:composite, comp_rule=:isostress,
                       comp_Ad=0.5, comp_Ed=4.0, comp_As=0.8, comp_Es=5.0, comp_n=3.0,
                       eta_T0=0.5, eta_min=1.0e-3, eta_max=1.0e3,
                       yield_c=1.2, yield_phi=0.25, yield_taumax=4.0,
                       yield_damper=0.25, weak_f=0.6, weak_eps_ref=5.0,
                       grain_m=1.5, grain_p=2.0, grain_k=0.5, grain_E=3.0,
                       grain_recryst=1.0e-2, grain_d0=1.0, grain_min=0.2, grain_max=5.0,
                       bc=:free)
        th0 = [0.1 * sinpi(y) * cospi(x) for (x, y) in sq.coords]
        dt = 5.0e-4
        r_pic = run_semquad_simulation(deepcopy(qt), pr_cy, copy(th0);
                                       p=2, tstop=2dt, dt0=dt, dtmax=dt, maxsteps=2,
                                       linear=:direct, pic_mode=:picard,
                                       maxpic=120, pic_tol=1.0e-11, pic_relax=0.6)
        r_new = run_semquad_simulation(deepcopy(qt), pr_cy, copy(th0);
                                       p=2, tstop=2dt, dt0=dt, dtmax=dt, maxsteps=2,
                                       linear=:direct, pic_mode=:newton,
                                       maxpic=20, pic_tol=1.0e-11)
        r_and = run_semquad_simulation(deepcopy(qt), pr_cy, copy(th0);
                                       p=2, tstop=2dt, dt0=dt, dtmax=dt, maxsteps=2,
                                       linear=:direct, pic_mode=:anderson,
                                       maxpic=40, pic_tol=1.0e-11, pic_relax=0.7)
        @test maximum(abs, r_new.theta .- r_pic.theta) < 1.0e-8
        @test maximum(abs, r_new.ux .- r_pic.ux) / max(maximum(abs, r_pic.ux), 1.0) < 1.0e-8
        @test maximum(abs, r_new.chi .- r_pic.chi) < 1.0e-8
        @test maximum(abs, r_new.grain_size .- r_pic.grain_size) < 1.0e-8
        @test maximum(abs, r_and.theta .- r_pic.theta) < 1.0e-8
        @test maximum(abs, r_and.chi .- r_pic.chi) < 1.0e-8
        @test maximum(abs, r_new.theta .- r_and.theta) < 1.0e-8
        # Confirm yielding actually activated and accumulated weakening
        @test maximum(r_new.chi) > 0.0

        # MaterialModel analytical Newton vs Picard parity
        mm_drv = MaterialModel([m1, m2]; eta_averaging=:geometric)
        c0_mm = [0.5 * (1.0 + tanh((y - 0.5) / 0.15)) for (_, y) in sq.coords]
        pr_mm = Params(Ra=2.0e3, H=0.0, eta_law=:const, bc=:free)
        r_mm_p = run_semquad_simulation(deepcopy(qt), pr_mm, copy(th0);
                                        p=2, tstop=dt, dt0=dt, dtmax=dt, maxsteps=1,
                                        linear=:direct, material_model=mm_drv,
                                        comp_ev_fields=[copy(c0_mm)],
                                        pic_mode=:picard, maxpic=120, pic_tol=1.0e-11,
                                        pic_relax=0.6)
        r_mm_n = run_semquad_simulation(deepcopy(qt), pr_mm, copy(th0);
                                        p=2, tstop=dt, dt0=dt, dtmax=dt, maxsteps=1,
                                        linear=:direct, material_model=mm_drv,
                                        comp_ev_fields=[copy(c0_mm)],
                                        pic_mode=:newton, maxpic=20, pic_tol=1.0e-11)
        @test maximum(abs, r_mm_n.theta .- r_mm_p.theta) < 1.0e-8
        @test maximum(abs, r_mm_n.ux .- r_mm_p.ux) / max(maximum(abs, r_mm_p.ux), 1.0) < 1.0e-8
    end

    # -------------------------------------------------------------------------
    # (b) Permeable melt-extraction pf_dirichlet_walls on closed solid domain
    # -------------------------------------------------------------------------
    @testset "(b) Permeable pf_dirichlet_walls & TOML round-trip" begin
        qt = Quadtree(2; Lx=1.0, cells_x=4, cells_y=4)
        ss = make_semstokes(qt, 2)
        sq = ss.su
        sp = ss.sp::SemQuad
        phi_w = (x, y) -> 0.05
        eta1 = (x, y) -> 1.0
        z2 = (x, y) -> 0.0

        # Closed solid box (`bc=:free`, no :open walls) + permeable top `p_f = 0`
        tp_pf = solve_semquad_two_phase_stokes(
            ss, qt, eta1, z2, (x, y) -> -4.0, phi_w;
            k0=10.0, n_perm=2.0, eta_f=1.0, eta_s=1.0,
            rho_f_gy=-1.0, bc=:free, deviatoric=true,
            pf_dirichlet_walls=[:top])
        @test tp_pf.residual < 1.0e-11
        top_dofs = QuaST._tp_wall_dofs(sp, :top; param_name="pf_dirichlet_walls")
        @test maximum(abs, tp_pf.p_f[top_dofs]) < 1.0e-13
        # Solid top is impermeable (u_s,z == 0), while melt extracts upward (u_f,z > 0)
        top_u = [i for (i, (_, y)) in enumerate(sq.coords) if abs(y - 1.0) < 1.0e-12]
        @test maximum(abs, tp_pf.uz_s[top_u]) < 1.0e-13
        @test minimum(tp_pf.uz_f[top_u]) > 1.0e-3
        # Exact global compaction balance on closed solid domain: int (p_c / xi) = 0
        _, M_xi, _, _ = QuaST._assemble_darcy_compaction_ops(
            sp, qt, phi_w; k0=10.0, n_perm=2.0, eta_f=1.0, eta_s=1.0,
            xi_fun=nothing, phi_min=0.0, rho_f_gx=0.0, rho_f_gy=-1.0,
            gamma_src=0.0)
        @test abs(sum(M_xi * tp_pf.p_c)) < 1.0e-12

        # Operator-split Darcy compaction with pf_dirichlet_walls (:direct vs :cg)
        ps = [0.4 * (1.0 - y) + 0.1 * cospi(x) for (x, y) in sq.coords]
        dc_dir = solve_semquad_darcy_compaction(
            sq, qt, zeros(sq.N), zeros(sq.N), ps, phi_w;
            k0=10.0, n_perm=2.0, eta_f=1.0, eta_s=1.0,
            rho_f_gy=-1.0, pf_dirichlet_walls=[:top], darcy_solver=:direct)
        dc_cg = solve_semquad_darcy_compaction(
            sq, qt, zeros(sq.N), zeros(sq.N), ps, phi_w;
            k0=10.0, n_perm=2.0, eta_f=1.0, eta_s=1.0,
            rho_f_gy=-1.0, pf_dirichlet_walls=[:top],
            darcy_solver=:cg, darcy_tol=1.0e-12)
        @test maximum(abs, dc_dir.p_f[top_u]) < 1.0e-13
        @test norm(dc_cg.p_c .- dc_dir.p_c) / max(norm(dc_dir.p_c), 1.0) < 1.0e-9

        # Guards: overlap rejected; closed-domain pc_dirichlet_walls still rejected
        @test_throws ArgumentError TwoPhaseModel(pc_dirichlet_walls=[:top],
                                                 pf_dirichlet_walls=[:top])
        @test_throws ArgumentError solve_semquad_two_phase_stokes(
            ss, qt, eta1, z2, (x, y) -> -4.0, phi_w;
            bc=:free, pc_dirichlet_walls=[:top], pf_dirichlet_walls=[:top])
        @test_throws ArgumentError solve_semquad_two_phase_stokes(
            ss, qt, eta1, z2, (x, y) -> -4.0, phi_w;
            bc=:free, pc_dirichlet_walls=[:top])

        # TOML card round-trip with pf_dirichlet_walls
        mktempdir() do tmpd
            card_path = joinpath(tmpd, "tp_pfw.toml")
            tp_m = TwoPhaseModel(mode=:coupled, k0=5.0, n_perm=2.0,
                                 drho_melt=3.0, pf_dirichlet_walls=[:top])
            pr_t = Params(Ra=1.0e3, H=0.0, eta_law=:const, bc=:free, deviatoric=true)
            save_toml_card(card_path, pr_t; two_phase=tp_m)
            loaded = load_toml_card(card_path)
            @test loaded.two_phase.pf_dirichlet_walls == [:top]
        end
    end

    # -------------------------------------------------------------------------
    # (c) TwoPhaseModel(mode=:coupled) + linear=:mg (0 sparse K) & linear=:auto
    # -------------------------------------------------------------------------
    @testset "(c) Coupled two-phase linear=:mg (0 sparse K) & linear=:auto" begin
        ctx = current_context()
        eta_var = (x, y) -> exp(-2.3 * (1.0 - y) + 0.5 * cospi(x))
        phi_fn = (x, y) -> 0.02 + 0.04 * exp(-((x - 0.5)^2 + (y - 0.5)^2) / 0.05)
        fx0 = (x, y) -> 0.0
        fz1 = (x, y) -> sinpi(x) * sinpi(y)

        # 1. Uniform box + variable eta + permeable top: :mg vs :direct, 0 sparse K
        qt2 = Quadtree(3; Lx=1.0, cells_x=4, cells_y=4)
        ss2 = make_semstokes(qt2, 2)
        tp_d = solve_semquad_two_phase_stokes(
            ss2, qt2, eta_var, fx0, fz1, phi_fn;
            k0=2.0, n_perm=3.0, eta_f=0.05, eta_s=1.0,
            rho_f_gy=-2.0, bc=:free, deviatoric=true,
            pf_dirichlet_walls=[:top], linear=:direct)
        k_before = ctx.k_assemblies[]
        tp_m = solve_semquad_two_phase_stokes(
            ss2, qt2, eta_var, fx0, fz1, phi_fn;
            k0=2.0, n_perm=3.0, eta_f=0.05, eta_s=1.0,
            rho_f_gy=-2.0, bc=:free, deviatoric=true,
            pf_dirichlet_walls=[:top], linear=:mg, mg_tol=1.0e-11)
        nit_l2 = ctx.last_schur_iters[]
        @test ctx.k_assemblies[] == k_before   # ZERO sparse K assemblies!
        @test tp_m.residual < 1.0e-10
        @test norm(tp_m.ux_s .- tp_d.ux_s) / max(norm(tp_d.ux_s), 1.0) < 1.0e-9
        @test norm(tp_m.uz_s .- tp_d.uz_s) / max(norm(tp_d.uz_s), 1.0) < 1.0e-9
        @test norm(tp_m.p_c .- tp_d.p_c) / max(norm(tp_d.p_c), 1.0) < 1.0e-9
        @test norm(tp_m.p_f .- tp_d.p_f) / max(norm(tp_d.p_f), 1.0) < 1.0e-9
        @test norm(tp_m.uz_f .- tp_d.uz_f) / max(norm(tp_d.uz_f), 1.0) < 1.0e-9

        # Mesh-independence check (refine 4x4 -> 8x8)
        qt3 = deepcopy(qt2)
        for lf in collect(qt3.leaves); refine!(qt3, lf); end
        ss3 = make_semstokes(qt3, 2)
        k_before3 = ctx.k_assemblies[]
        tp_m3 = solve_semquad_two_phase_stokes(
            ss3, qt3, eta_var, fx0, fz1, phi_fn;
            k0=2.0, n_perm=3.0, eta_f=0.05, eta_s=1.0,
            rho_f_gy=-2.0, bc=:free, deviatoric=true,
            pf_dirichlet_walls=[:top], linear=:mg, mg_tol=1.0e-10)
        nit_l3 = ctx.last_schur_iters[]
        @test ctx.k_assemblies[] == k_before3
        @test tp_m3.residual < 1.0e-9
        @test nit_l3 <= nit_l2 + 12

        # 2. 2:1 AMR hanging nodes + ALA compressible + dry limit on :mg
        qt_amr = Quadtree(4; Lx=1.0, cells_x=2, cells_y=2)
        refine!(qt_amr, (0, 0, 0)); refine!(qt_amr, (1, 1, 1)); balance!(qt_amr)
        ss_amr = make_semstokes(qt_amr, 2)
        rs_ala = SemRefState(; Tsurf=0.2, alpha=1.0, cp=1.0, g=1.0, rho0=1.0,
                             rho_fun=y -> exp(0.6 * (1.0 - y)))
        pr_ala = Params(; Ra=1.0e3, eta_law=:expT, deta_T=2.0, Di=0.4,
                        refstate=rs_ala, compress_p=true, compress_gamma=1.0,
                        bc=:free, deviatoric=true)
        Pcm = QuaST.compress_block_fun(ss_amr, qt_amr, pr_ala)
        mrho = QuaST.mass_rho_fun(pr_ala); mdrho = QuaST.mass_drho_fun(pr_ala)
        tp_ad = solve_semquad_two_phase_stokes(
            ss_amr, qt_amr, eta_var, fx0, fz1, phi_fn;
            k0=1.0, n_perm=3.0, eta_f=0.1, eta_s=1.0, rho_f_gy=-1.5,
            bc=:free, deviatoric=true, mass_rho=mrho, mass_form=:anelastic,
            mass_drho=mdrho, compress_block=Pcm, linear=:direct)
        k_ba = ctx.k_assemblies[]
        tp_am = solve_semquad_two_phase_stokes(
            ss_amr, qt_amr, eta_var, fx0, fz1, phi_fn;
            k0=1.0, n_perm=3.0, eta_f=0.1, eta_s=1.0, rho_f_gy=-1.5,
            bc=:free, deviatoric=true, mass_rho=mrho, mass_form=:anelastic,
            mass_drho=mdrho, compress_block=Pcm, linear=:mg, mg_tol=1.0e-10)
        @test ctx.k_assemblies[] == k_ba
        @test tp_am.residual < 1.0e-9
        @test norm(tp_am.ux_s .- tp_ad.ux_s) / max(norm(tp_ad.ux_s), 1.0) < 1.0e-8
        @test norm(tp_am.p_c .- tp_ad.p_c) / max(norm(tp_ad.p_c), 1.0) < 1.0e-8

        # Dry limit phi == 0 under :mg -> 0 sparse K
        k_bd = ctx.k_assemblies[]
        tp_dry = solve_semquad_two_phase_stokes(
            ss2, qt2, eta_var, fx0, fz1, 0.0;
            bc=:free, deviatoric=true, linear=:mg, mg_tol=1.0e-10)
        @test ctx.k_assemblies[] == k_bd
        @test tp_dry.residual < 1.0e-9 && maximum(abs, tp_dry.p_c) == 0.0

        # 3. Curved PolarAnnulus + linear=:mg (0 sparse K)
        g_ann = PolarAnnulus(1.22, 2.22, pi / 2)
        qt_ann = Quadtree(2; Lx=1.0, cells_x=4, cells_y=4)
        ss_ann = make_semstokes(qt_ann, 2; geom=g_ann)
        fx_a = (x, y) -> 0.5 * (x / hypot(x, y)) * sinpi(hypot(x, y) - 1.22)
        fz_a = (x, y) -> 0.5 * (y / hypot(x, y)) * sinpi(hypot(x, y) - 1.22)
        phi_a = (x, y) -> 0.03 + 0.02 * sinpi(hypot(x, y) - 1.22)
        tp_annd = solve_semquad_two_phase_stokes(
            ss_ann, qt_ann, (x, y) -> 1.0, fx_a, fz_a, phi_a;
            k0=1.0, n_perm=3.0, eta_f=0.1, eta_s=1.0, bc=:free, deviatoric=true,
            linear=:direct)
        k_bann = ctx.k_assemblies[]
        tp_annm = solve_semquad_two_phase_stokes(
            ss_ann, qt_ann, (x, y) -> 1.0, fx_a, fz_a, phi_a;
            k0=1.0, n_perm=3.0, eta_f=0.1, eta_s=1.0, bc=:free, deviatoric=true,
            linear=:mg, mg_tol=1.0e-10)
        @test ctx.k_assemblies[] == k_bann
        @test tp_annm.residual < 1.0e-9
        @test norm(tp_annm.ux_s .- tp_annd.ux_s) / max(norm(tp_annd.ux_s), 1.0) < 1.0e-8
        @test norm(tp_annm.p_c .- tp_annd.p_c) / max(norm(tp_annd.p_c), 1.0) < 1.0e-8

        # 4. linear=:auto selects :mg above 2000 saddle DOFs (low contrast) with 0 sparse K
        qt_big = Quadtree(4; Lx=1.0, cells_x=16, cells_y=16)
        ss_big = make_semstokes(qt_big, 2)   # 2*1089 + 289 = 2467 >= 2000
        k_bbig = ctx.k_assemblies[]
        tp_auto = solve_semquad_two_phase_stokes(
            ss_big, qt_big, (x, y) -> 1.0, fx0, fz1, phi_fn;
            k0=1.0, n_perm=3.0, eta_f=0.1, eta_s=1.0, rho_f_gy=-1.0,
            bc=:free, deviatoric=true, linear=:auto, mg_tol=1.0e-9)
        @test ctx.last_auto_choice[].choice === :mg
        @test ctx.last_auto_choice[].effective === :mg
        @test ctx.k_assemblies[] == k_bbig
        @test tp_auto.residual < 1.0e-8

        # 5. Transient driver with TwoPhaseModel(mode=:coupled) + linear=:mg vs :direct
        pr_drv = Params(Ra=1.0e3, H=0.0, eta_law=:expT, deta_T=5.0, bc=:free, deviatoric=true)
        th_d = [0.05 * cospi(x) * sinpi(y) for (x, y) in ss2.su.coords]
        phi_d = [phi_fn(x, y) for (x, y) in ss2.su.coords]
        tpm_d = TwoPhaseModel(mode=:coupled, k0=1.0, n_perm=3.0, eta_f=0.1, eta_s=1.0,
                              drho_melt=5.0, alpha_melt=5.0, pf_dirichlet_walls=[:top])
        r_d = run_semquad_simulation(deepcopy(qt2), pr_drv, copy(th_d);
                                     p=2, tstop=2.0e-3, dt0=1.0e-3, dtmax=1.0e-3, maxsteps=2,
                                     linear=:direct, two_phase=tpm_d, porosity0=copy(phi_d))
        k_bdrv = ctx.k_assemblies[]
        r_m = run_semquad_simulation(deepcopy(qt2), pr_drv, copy(th_d);
                                     p=2, tstop=2.0e-3, dt0=1.0e-3, dtmax=1.0e-3, maxsteps=2,
                                     linear=:mg, mg_tol=1.0e-10,
                                     two_phase=tpm_d, porosity0=copy(phi_d))
        @test ctx.k_assemblies[] == k_bdrv
        @test maximum(abs, r_m.theta .- r_d.theta) < 1.0e-8
        @test maximum(abs, r_m.porosity .- r_d.porosity) < 1.0e-8
        @test maximum(abs, r_m.p_c .- r_d.p_c) < 1.0e-8
    end

    # -------------------------------------------------------------------------
    # (d) Mixed locally conservative SemDGP Q_p / Q_{p-1}(p_f) / P_{-(p-1)}(p_c)
    # -------------------------------------------------------------------------
    @testset "(d) Locally conservative SemDGP two-phase (:direct & :mg)" begin
        ctx = current_context()
        # 1. Exact 1-D McKenzie compaction length on SemDGP + element-local conservation
        qt_mc = Quadtree(2; Lx=0.125, cells_x=1, cells_y=8)
        ss_mc = make_semstokes(qt_mc, 3; pressure=:discontinuous)
        phi0 = 0.05; k0_d = 1.0; n_perm_d = 3.0; eta_f_d = 1.0e-3
        KD = k0_d * phi0^n_perm_d / eta_f_d
        eta_s0 = 1.0; xi_c0 = 2.0; rho_s_g = 5.0; rho_f_g = 2.0
        drho_g = rho_s_g - rho_f_g
        eta_eff = (4.0 / 3.0) * eta_s0
        delta_c = sqrt((xi_c0 + eta_eff) * KD)

        tp_dg_d = solve_semquad_two_phase_stokes(
            ss_mc, qt_mc, (x, y) -> eta_s0, (x, y) -> 0.0, (x, y) -> -rho_s_g, phi0;
            k0=k0_d, n_perm=n_perm_d, eta_f=eta_f_d,
            xi_fun=(x, y, ph) -> xi_c0, rho_f_gy=-rho_f_g,
            bc=:free, deviatoric=true, linear=:direct)
        k_bdg = ctx.k_assemblies[]
        tp_dg_m = solve_semquad_two_phase_stokes(
            ss_mc, qt_mc, (x, y) -> eta_s0, (x, y) -> 0.0, (x, y) -> -rho_s_g, phi0;
            k0=k0_d, n_perm=n_perm_d, eta_f=eta_f_d,
            xi_fun=(x, y, ph) -> xi_c0, rho_f_gy=-rho_f_g,
            bc=:free, deviatoric=true, linear=:mg, mg_tol=1.0e-11)
        @test ctx.k_assemblies[] == k_bdg
        @test tp_dg_d.residual < 1.0e-11 && tp_dg_m.residual < 1.0e-10
        @test norm(tp_dg_m.uz_s .- tp_dg_d.uz_s) / norm(tp_dg_d.uz_s) < 1.0e-9
        @test norm(tp_dg_m.p_c .- tp_dg_d.p_c) / norm(tp_dg_d.p_c) < 1.0e-9
        @test tp_dg_d.p_t ≈ tp_dg_d.p_f .+ tp_dg_d.p_c

        uz_ex = [KD * drho_g * (cosh((y - 0.5) / delta_c) / cosh(0.5 / delta_c) - 1.0)
                 for (_, y) in ss_mc.su.coords]
        @test norm(tp_dg_d.uz_s .- uz_ex) / norm(uz_ex) < 1.0e-4
        pc_mid_err = maximum(abs(semquad_eval(ss_mc.sp, tp_dg_d.p_c, 0.0625, y) -
                                 (-(xi_c0 / (xi_c0 + eta_eff)) * drho_g * delta_c *
                                  sinh((y - 0.5) / delta_c) / cosh(0.5 / delta_c)))
                             for y in range(0.05, 0.95; length=19))
        @test pc_mid_err < 1.0e-4

        # 2. Element-local compaction conservation on 2:1 AMR SemDGP mesh:
        #    on EVERY wet leaf K, |int_K (div(u_s) + p_c / xi) dV| < 1e-12!
        qt_a = Quadtree(4; Lx=1.0, cells_x=2, cells_y=2)
        refine!(qt_a, (0, 0, 0)); refine!(qt_a, (1, 1, 1)); balance!(qt_a)
        ss_a = make_semstokes(qt_a, 2; pressure=:discontinuous)
        sp_dg = ss_a.sp::SemDGP
        phi_amr = (x, y) -> 0.03 + 0.02 * cospi(x) * sinpi(y)
        tp_a = solve_semquad_two_phase_stokes(
            ss_a, qt_a, (x, y) -> 1.0 + 5.0 * y, (x, y) -> 0.0,
            (x, y) -> sinpi(x) * sinpi(y), phi_amr;
            k0=1.0, n_perm=3.0, eta_f=0.1, eta_s=1.0, rho_f_gy=-2.0,
            bc=:free, deviatoric=true, pf_dirichlet_walls=[:top], linear=:mg, mg_tol=1.0e-11)
        @test tp_a.residual < 1.0e-10
        B_dgp = semquad_stokes_B(ss_a, qt_a)
        M_xi_dgp, _ = QuaST._assemble_darcy_compaction_dgp_mass(
            sp_dg, qt_a, phi_amr; eta_s=1.0, xi_fun=nothing, phi_min=0.0)
        res_loc = B_dgp * vcat(tp_a.ux_s, tp_a.uz_s) .+ M_xi_dgp * tp_a.p_c
        # Mode 1 on every SemDGP leaf is identically 1_K => exact leaf integral!
        max_leaf_bal = maximum(abs(res_loc[(li - 1) * sp_dg.nloc + 1])
                               for li in 1:length(sp_dg.leaves))
        @test max_leaf_bal < 1.0e-12

        # Discontinuous SemDGP refuses pc_dirichlet_walls
        @test_throws ArgumentError solve_semquad_two_phase_stokes(
            ss_a, qt_a, (x, y) -> 1.0, (x, y) -> 0.0, (x, y) -> 1.0, phi_amr;
            wall_bc=(:free, :free, :free, :open), pc_dirichlet_walls=[:top])

        # 3. Transient driver with SemDGP + TwoPhaseModel(mode=:coupled) + linear=:mg
        qt_t = Quadtree(2; Lx=1.0, cells_x=4, cells_y=4)
        sq_t = make_semquad(qt_t, 2)
        pr_t = Params(Ra=1.0e3, H=0.0, eta_law=:expT, deta_T=2.0, bc=:free, deviatoric=true)
        th_t = [0.02 * cospi(x) * sinpi(y) for (x, y) in sq_t.coords]
        phi_t = [0.02 + 0.03 * exp(-((x - 0.5)^2 + (y - 0.4)^2) / 0.04) for (x, y) in sq_t.coords]
        tpm_t = TwoPhaseModel(mode=:coupled, k0=1.0, n_perm=3.0, eta_f=0.5, eta_s=1.0,
                              drho_melt=5.0, porosity_ev=0.0, porosity_clamp=nothing)
        k_bt = ctx.k_assemblies[]
        r_dgp = run_semquad_simulation(deepcopy(qt_t), pr_t, copy(th_t);
                                       p=2, pressure=:discontinuous,
                                       tstop=2.0e-3, dt0=1.0e-3, dtmax=1.0e-3, maxsteps=2,
                                       linear=:mg, mg_tol=1.0e-10,
                                       two_phase=tpm_t, porosity0=copy(phi_t))
        @test ctx.k_assemblies[] == k_bt
        @test r_dgp.ss.sp isa SemDGP
        M_t = semquad_mass(r_dgp.ss.su)
        m0 = sum(M_t * phi_t); m1 = sum(M_t * r_dgp.porosity)
        @test abs(m1 - m0) / m0 < 1.0e-11
    end

    # -------------------------------------------------------------------------
    # (e) two_phase + pic_mode=:anderson (both :coupled and :split)
    # -------------------------------------------------------------------------
    @testset "(e) two_phase + pic_mode=:anderson parity & conservation" begin
        qt = Quadtree(2; Lx=1.0, cells_x=4, cells_y=4)
        sq = make_semquad(qt, 2)
        pr = Params(Ra=2.0e3, H=0.0, eta_law=:expT, deta_T=10.0, bc=:free, deviatoric=true)
        th0 = [0.06 * cospi(x) * sinpi(y) for (x, y) in sq.coords]
        phi0 = [0.02 + 0.04 * exp(-((x - 0.5)^2 + (y - 0.45)^2) / 0.05) for (x, y) in sq.coords]
        M = semquad_mass(sq)
        m0 = sum(M * phi0)

        for mode in (:coupled, :split)
            tpm = TwoPhaseModel(mode=mode, k0=2.0, n_perm=3.0, eta_f=0.2, eta_s=1.0,
                                drho_melt=8.0, alpha_melt=12.0,
                                porosity_ev=0.0, porosity_clamp=nothing)
            r_pic = run_semquad_simulation(deepcopy(qt), pr, copy(th0);
                                           p=2, tstop=2.0e-3, dt0=1.0e-3, dtmax=1.0e-3,
                                           maxsteps=2, linear=:direct,
                                           pic_mode=:picard, maxpic=30,
                                           pic_tol=1.0e-10, pic_relax=0.6,
                                           two_phase=tpm, porosity0=copy(phi0))
            r_aa = run_semquad_simulation(deepcopy(qt), pr, copy(th0);
                                          p=2, tstop=2.0e-3, dt0=1.0e-3, dtmax=1.0e-3,
                                          maxsteps=2, linear=:direct,
                                          pic_mode=:anderson, anderson_m=4, maxpic=25,
                                          pic_tol=1.0e-10, pic_relax=0.8,
                                          two_phase=tpm, porosity0=copy(phi0))
            @test maximum(abs, r_aa.theta .- r_pic.theta) < 1.0e-8
            @test maximum(abs, r_aa.porosity .- r_pic.porosity) < 1.0e-8
            @test maximum(abs, r_aa.ux .- r_pic.ux) / max(maximum(abs, r_pic.ux), 1.0) < 1.0e-8
            @test maximum(abs, r_aa.p_c .- r_pic.p_c) / max(maximum(abs, r_pic.p_c), 1.0) < 1.0e-8
            if mode === :coupled
                m1 = sum(M * r_aa.porosity)
                @test abs(m1 - m0) / m0 < 1.0e-11
            end
        end
    end
end
