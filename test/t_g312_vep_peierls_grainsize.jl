using Test
using LinearAlgebra
using QuaST

@testset "G312: Stage W2 — VEP return mapping, Peierls creep & grain-size evolution" begin

    # =========================================================================
    # 1. Peierls low-temperature exponential creep (Mei 2010 / Kameyama 1999)
    # =========================================================================
    @testset "W2.1 Peierls creep: Mei 2010, Kameyama 1999, derivatives & SI scaling" begin
        # (a) Mei et al. (2010) form: n=2, p=0.5, q=1.0
        pr_mei = Params(Ra=1.0e5, eta_law=:composite, eta_T0=0.12,
                        comp_Ad=0.0, comp_As=0.0,
                        peierls_A=1.0e6, peierls_E=15.0, peierls_V=2.0,
                        peierls_sigma=50.0, peierls_p=0.5, peierls_q=1.0,
                        peierls_n=2.0)
        @test peierls_active(pr_mei)
        for T in (0.05, 0.3, 0.8), z in (0.1, 0.9), ed in (1.0e-6, 1.0e-2, 1.0, 1.0e3, 1.0e7)
            eta_p = peierls_eta_at(T, ed, z, pr_mei)
            @test isfinite(eta_p) && eta_p > 0.0
            tau = 2.0 * eta_p * ed
            ed_back = peierls_strain_rate(tau, T, z, pr_mei)
            @test isapprox(ed_back, ed; rtol=1.0e-12)
        end
        # High strain-rate power-law continuation (ed >= A_P -> barrier = 0 -> tau = sigma_P * (ed/A_P)^(1/n))
        ed_hi = 4.0 * pr_mei.peierls_A
        tau_hi = 2.0 * peierls_eta_at(0.1, ed_hi, 0.5, pr_mei) * ed_hi
        @test isapprox(tau_hi, pr_mei.peierls_sigma * (ed_hi / pr_mei.peierls_A)^(1.0 / pr_mei.peierls_n); rtol=1.0e-13)

        # (b) Kameyama et al. (1999) closed-form: n=0, p=1.0, q=2.0
        pr_kam = Params(Ra=1.0e5, eta_law=:composite, eta_T0=0.15,
                        comp_Ad=0.0, comp_As=0.0,
                        peierls_A=1.0e5, peierls_E=12.0, peierls_V=1.5,
                        peierls_sigma=30.0, peierls_p=1.0, peierls_q=2.0,
                        peierls_n=0.0)
        for T in (0.05, 0.4), z in (0.2, 0.8), ed in (1.0e-3, 1.0, 1.0e3)
            eta_p = peierls_eta_at(T, ed, z, pr_kam)
            @test isfinite(eta_p) && eta_p > 0.0
            tau = 2.0 * eta_p * ed
            @test tau < pr_kam.peierls_sigma
            @test isapprox(peierls_strain_rate(tau, T, z, pr_kam), ed; rtol=1.0e-13)
        end
        # Kameyama cap: ed >= A_P -> tau == sigma_P exactly
        ed_cap = 2.0 * pr_kam.peierls_A
        @test isapprox(2.0 * peierls_eta_at(0.1, ed_cap, 0.5, pr_kam) * ed_cap,
                       pr_kam.peierls_sigma; rtol=1.0e-14)

        # (c) 3-mechanism composite isostress (diffusion + dislocation + Peierls)
        pr_3m = Params(Ra=1.0e5, eta_law=:composite, eta_T0=0.15,
                       comp_Ad=1.0e3, comp_Ed=12.0, comp_Vd=1.0,
                       comp_As=5.0e4, comp_Es=18.0, comp_Vs=1.5, comp_n=3.5,
                       peierls_A=2.0e6, peierls_E=16.0, peierls_V=1.0,
                       peierls_sigma=25.0, peierls_p=0.5, peierls_q=1.0,
                       peierls_n=2.0, comp_rule=:isostress)
        for (T, z, ed) in ((0.02, 0.9, 10.0), (0.3, 0.5, 1.0), (0.85, 0.2, 0.05), (0.05, 0.8, 1.0e4))
            st = composite_isostress_state(T, ed, z, pr_3m)
            @test st.converged
            @test st.iters <= 25
            @test isapprox(st.ed_d + st.ed_s + st.ed_p, st.ed; rtol=1.0e-13)
            @test st.eta > 0.0 && isfinite(st.eta)
        end
        # At cold, high-strain-rate lithosphere conditions, Peierls dramatically
        # lowers viscosity compared to diffusion+dislocation alone:
        pr_2m = Params(Ra=1.0e5, eta_law=:composite, eta_T0=0.15,
                       comp_Ad=1.0e3, comp_Ed=12.0, comp_Vd=1.0,
                       comp_As=5.0e4, comp_Es=18.0, comp_Vs=1.5, comp_n=3.5,
                       comp_rule=:isostress)
        eta_2m = eta_composite_at(0.02, 50.0, 0.95, pr_2m)[1]
        eta_3m = eta_composite_at(0.02, 50.0, 0.95, pr_3m)[1]
        @test eta_3m < 0.05 * eta_2m
        st_cold = composite_isostress_state(0.02, 50.0, 0.95, pr_3m)
        @test st_cold.ed_p > 0.9 * st_cold.ed

        # (d) Exact analytic derivatives deta_composite_at vs central FD
        for rule in (:isostress, :isostrain), nP in (2.0, 0.0)
            pr_d = Params(Ra=1.0e5, eta_law=:composite, eta_T0=0.2,
                          comp_Ad=20.0, comp_Ed=6.0, comp_Vd=0.5,
                          comp_As=50.0, comp_Es=9.0, comp_Vs=0.8, comp_n=3.0,
                          peierls_A=5.0e3, peierls_E=8.0, peierls_V=0.6,
                          peierls_sigma=15.0, peierls_p=0.5, peierls_q=1.5,
                          peierls_n=nP, comp_rule=rule)
            for (T, z, ed) in ((0.15, 0.8, 5.0), (0.4, 0.5, 1.5), (0.7, 0.2, 0.2))
                dT_a, de_a = deta_composite_at(T, ed, z, pr_d)
                hT = 1.0e-7
                dT_fd = (eta_composite_at(T + hT, ed, z, pr_d)[1] -
                         eta_composite_at(T - hT, ed, z, pr_d)[1]) / (2.0 * hT)
                he = 1.0e-7 * ed
                de_fd = (eta_composite_at(T, ed + he, z, pr_d)[1] -
                         eta_composite_at(T, ed - he, z, pr_d)[1]) / (2.0 * he)
                @test isapprox(dT_a, dT_fd; rtol=1.0e-6, atol=1.0e-10)
                @test isapprox(de_a, de_fd; rtol=1.0e-6, atol=1.0e-10)
            end
        end

        # (e) SI dimensional consistency via params_from_si (Mei 2010 olivine)
        sc = MantleScales(D=6.6e5, rho0=3300.0, g=9.81, alpha=3.0e-5, cp=1250.0,
                          kappa=1.0e-6, dT=1300.0, T_surf=300.0, eta0=1.0e21)
        A_mei_SI = 1.4e-7 * (5900.0)^2  # s^-1 (Mei 2010 normalized to sigma_P = 5.9 GPa)
        pr_si = params_from_si(sc; eta_law=:composite,
                               peierls_A_SI=A_mei_SI, peierls_E_SI=320.0e3,
                               peierls_V_SI=0.0, peierls_sigma_SI=5.9e9,
                               peierls_p=0.5, peierls_q=1.0, peierls_n=2.0)
        T_K = 900.0
        ed_SI = 1.0e-14
        T_nd = K_to_nd(T_K, sc)
        ed_nd = ed_SI / (sc.kappa / sc.D^2)
        eta_nd = peierls_eta_at(T_nd, ed_nd, 0.9, pr_si)
        tau_SI = 2.0 * nd_to_Pa_s(eta_nd, sc) * ed_SI
        # Check forward SI Mei 2010 formula directly:
        ed_check_SI = A_mei_SI * (tau_SI / 5.9e9)^2 *
                      exp(-320.0e3 / (sc.R_gas * T_K) * (1.0 - sqrt(tau_SI / 5.9e9)))
        @test isapprox(ed_check_SI, ed_SI; rtol=1.0e-11)

        # (f) MaterialSpec with Peierls + Drucker-Prager yielding
        sp_p = MaterialSpec(name="slab", eta_law=:composite, eta_T0=0.2,
                            comp_Ad=10.0, comp_Ed=8.0, comp_As=20.0, comp_Es=10.0,
                            peierls_A=1.0e4, peierls_E=10.0, peierls_sigma=10.0,
                            yield_c=50.0, eta_min=1.0e-4, eta_max=1.0e4)
        @test material_eta(sp_p, 0.1, 0.9, 5.0, 0.0) <
              material_eta(MaterialSpec(name="nop", eta_law=:composite, eta_T0=0.2,
                                        comp_Ad=10.0, comp_Ed=8.0, comp_As=20.0,
                                        comp_Es=10.0, yield_c=50.0,
                                        eta_min=1.0e-4, eta_max=1.0e4),
                           0.1, 0.9, 5.0, 0.0)

        # (g) Driver Picard vs Newton (direct & MG) parity with Peierls creep
        qt = Quadtree(2)
        refine!(qt, (0, 0, 0)); refine!(qt, (1, 0, 0)); refine!(qt, (1, 1, 0))
        refine!(qt, (1, 0, 1)); refine!(qt, (1, 1, 1)); balance!(qt)
        ss = make_semstokes(qt, 2)
        th0 = [0.05 * sin(pi * y) * cos(pi * x) for (x, y) in ss.su.coords]
        pr_drv = Params(Ra=1.0e3, eta_law=:composite, eta_T0=0.25,
                        comp_Ad=1.0, comp_Ed=2.0, comp_As=0.5, comp_Es=3.0, comp_n=3.0,
                        peierls_A=20.0, peierls_E=4.0, peierls_sigma=30.0,
                        peierls_p=0.5, peierls_q=1.0, peierls_n=2.0,
                        eta_min=1.0e-3, eta_max=1.0e3)
        r_pic = run_semquad_simulation(deepcopy(qt), pr_drv, copy(th0);
                                       p=2, dt0=2.0e-4, tstop=4.0e-4, maxsteps=2,
                                       maxpic=25, pic_tol=1.0e-9, pic_mode=:picard,
                                       pic_diag=true, linear=:direct)
        r_new = run_semquad_simulation(deepcopy(qt), pr_drv, copy(th0);
                                       p=2, dt0=2.0e-4, tstop=4.0e-4, maxsteps=2,
                                       maxpic=25, pic_tol=1.0e-9, pic_mode=:newton,
                                       pic_diag=true, linear=:direct)
        pd_dir = SEMQUAD_PIC_DIAG[]
        @test all(d -> d.mode === :newton && !d.fallback, pd_dir)
        r_mg  = run_semquad_simulation(deepcopy(qt), pr_drv, copy(th0);
                                       p=2, dt0=2.0e-4, tstop=4.0e-4, maxsteps=2,
                                       maxpic=25, pic_tol=1.0e-9, pic_mode=:newton,
                                       pic_diag=true, linear=:mg)
        pd_mg = SEMQUAD_PIC_DIAG[]
        @test all(d -> d.mode === :newton && !d.fallback, pd_mg)
        @test 1.0e-3 < r_pic.history[end][5] < 1.0e4
        @test norm(r_new.theta - r_pic.theta) / norm(r_pic.theta) < 1.0e-7
        @test norm(r_mg.theta - r_pic.theta) / norm(r_pic.theta) < 1.0e-6
    end

    # =========================================================================
    # 2. True Visco-Elasto-Plastic (VEP) trial-stress return mapping
    # =========================================================================
    @testset "W2.2 True VEP return mapping & co-rotational elastic load" begin
        # (a) Exact yield-surface enforcement & momentum-stress split
        rm = vep_return_map(0.4, -0.3, 0.8, 1.5, -1.0, 2.0, 5.0, 20.0, 0.1, 1.2)
        @test rm.yielding
        @test 0.0 < rm.beta < 1.0
        @test isapprox(vep_stress_invariant(rm.tau_xx, rm.tau_yy, rm.tau_xy), 1.2; rtol=1.0e-14)
        @test isapprox(2.0 * rm.eta_vep * 0.4 + rm.el_xx, rm.tau_xx; rtol=1.0e-14)
        @test isapprox(2.0 * rm.eta_vep * (-0.3) + rm.el_yy, rm.tau_yy; rtol=1.0e-14)
        @test isapprox(2.0 * rm.eta_vep * 0.8 + rm.el_xy, rm.tau_xy; rtol=1.0e-14)
        @test rm.edot_pl > 0.0

        # Non-yielding elastic-viscous branch
        rm_el = vep_return_map(0.01, -0.01, 0.02, 0.1, -0.1, 0.1, 5.0, 20.0, 0.1, 10.0)
        @test !rm_el.yielding
        @test rm_el.beta == 1.0
        @test rm_el.edot_pl == 0.0
        @test isapprox(rm_el.eta_vep, 1.0 / (1.0 / 5.0 + 1.0 / 2.0); rtol=1.0e-15)

        # (b) Exact G -> Inf limit recovers ASPECT visco-plastic + damper identically
        eta_v = 10.0; tau_y = 2.0; eh_xy = 0.5; edot = 0.5
        for eta_d in (0.0, 1.5)
            rm_vp = vep_return_map(0.0, 0.0, eh_xy, 5.0, -5.0, 3.0, eta_v, 1.0e13, 1.0, tau_y;
                                   eta_damper=eta_d)
            eta_pl = tau_y / (2.0 * edot)
            eta_aspect = (eta_d + eta_pl) / (1.0 + eta_d / eta_v)
            @test isapprox(rm_vp.eta_vep, eta_aspect; rtol=1.0e-10)
            @test abs(rm_vp.el_xy) < 1.0e-10
        end

        # (c) Exact eta_v -> Inf limit recovers pure elasto-plastic radial return
        rm_ep = vep_return_map(0.0, 0.0, 0.2, 0.0, 0.0, 0.8, 1.0e14, 10.0, 0.1, 1.0)
        # tau_tr_xy = 2*(10*0.1)*0.2 + 0.8 = 1.2 > 1.0 -> beta = 1.0/1.2
        @test rm_ep.yielding
        @test isapprox(rm_ep.tau_II_tr, 1.2; rtol=1.0e-11)
        @test isapprox(rm_ep.beta, 1.0 / 1.2; rtol=1.0e-11)
        @test isapprox(rm_ep.tau_xy, 1.0; rtol=1.0e-12)

        # (d) Pre-stressed yielding at tiny strain rate (where :split misses yield)
        rm_pre = vep_return_map(0.0, 0.0, 1.0e-9, 0.0, 0.0, 2.5, 100.0, 10.0, 0.1, 1.0)
        # a_ve = 100/101 -> tau_tr ~ 2.475 > 1.0 -> VEP yields and returns stress to 1.0!
        @test rm_pre.yielding
        @test isapprox(vep_stress_invariant(rm_pre.tau_xx, rm_pre.tau_yy, rm_pre.tau_xy), 1.0; rtol=1.0e-13)
        # Even when eta_min floors eta_vep for Stokes conditioning, returned stress stays on yield surface:
        rm_cl = vep_return_map(0.0, 0.0, 1.0e3, 0.0, 0.0, 5.0, 10.0, 10.0, 0.1, 1.0; eta_min=0.05)
        @test rm_cl.eta_vep == 0.05
        @test isapprox(vep_stress_invariant(rm_cl.tau_xx, rm_cl.tau_yy, rm_cl.tau_xy), 1.0; rtol=1.0e-13)

        # (e) Co-rotational elastic load in maxwell_force_stress
        txx0 = [2.0, -1.0]; tyy0 = [-2.0, 1.0]; txy0 = [0.5, -0.3]
        eta0 = [5.0, 5.0]; wxy0 = [0.8, -0.4]; G0 = 10.0; dt0 = 0.2
        a0 = 5.0 / (5.0 + 10.0 * 0.2)
        s_lin = maxwell_force_stress(txx0, tyy0, txy0, eta0, dt0, G0; wxy=wxy0, corotation=:linear)
        s_ex  = maxwell_force_stress(txx0, tyy0, txy0, eta0, dt0, G0; wxy=wxy0, corotation=:exact)
        for i in 1:2
            r_l = maxwell_stress_corotate(txx0[i], tyy0[i], txy0[i], wxy0[i], dt0)
            r_e = maxwell_stress_corotate_exact(txx0[i], tyy0[i], txy0[i], wxy0[i], dt0)
            @test isapprox(s_lin[1][i], a0 * r_l[1]; rtol=1.0e-15)
            @test isapprox(s_lin[3][i], a0 * r_l[3]; rtol=1.0e-15)
            @test isapprox(s_ex[1][i], a0 * r_e[1]; rtol=1.0e-15)
            # Exact co-rotation preserves stress norm identically:
            @test isapprox(vep_stress_invariant(s_ex[1][i], s_ex[2][i], s_ex[3][i]),
                           a0 * vep_stress_invariant(txx0[i], tyy0[i], txy0[i]); rtol=1.0e-14)
        end

        # (f) Tracer VEP stress return mapping
        qt = Quadtree(2)
        refine!(qt, (0, 0, 0)); balance!(qt)
        sq = make_semquad(qt, 2)
        ux_sh = Float64[2.0 * y for (_, y) in sq.coords]
        uz_sh = zeros(Float64, sq.N)
        sw = init_tracers(sq, (x, y) -> 0.0; per_leaf=9, track_stress=true)
        fill!(sw.txy, 3.0)
        advance_tracer_stress!(sw, sq, ux_sh, uz_sh, 0.2, 10.0, 20.0;
                               corotation=:exact, tau_y_eval=1.5)
        for k in eachindex(sw.x)
            @test vep_stress_invariant(sw.txx[k], sw.tyy[k], sw.txy[k]) <= 1.5 + 1.0e-13
        end

        # (g) Driver VEP return mapping (Picard + Newton) vs strict yield bound & G252 preservation
        @test PHYSICS_REVISION == 2
        qt2 = Quadtree(2)
        refine!(qt2, (0, 0, 0)); refine!(qt2, (1, 0, 0)); refine!(qt2, (1, 1, 0))
        refine!(qt2, (1, 0, 1)); refine!(qt2, (1, 1, 1)); balance!(qt2)
        ss2 = make_semstokes(qt2, 2)
        th0 = [0.1 * sin(pi * y) * cos(pi * x) for (x, y) in ss2.su.coords]
        tau_cap = 150.0
        pr_vep = Params(Ra=5.0e3, eta_law=:expT, deta_T=10.0,
                        yield_c=tau_cap, yield_taumax=tau_cap,
                        eta_min=1.0e-2, eta_max=10.0,
                        shear_modulus=200.0,
                        maxwell_corotation=:exact,
                        maxwell_vep=:return_mapping,
                        maxwell_corot_load=true)
        r_vep_pic = run_semquad_simulation(deepcopy(qt2), pr_vep, copy(th0);
                                           p=2, dt0=1.0e-3, tstop=3.0e-3, maxsteps=3,
                                           maxpic=200, pic_tol=1.0e-9, pic_mode=:picard,
                                           linear=:direct, regime_report=false,
                                           corotation_guard=false)
        r_vep_aa = run_semquad_simulation(deepcopy(qt2), pr_vep, copy(th0);
                                          p=2, dt0=1.0e-3, tstop=3.0e-3, maxsteps=3,
                                          maxpic=60, pic_tol=1.0e-9, pic_mode=:anderson,
                                          anderson_m=5, linear=:direct, regime_report=false,
                                          corotation_guard=false)
        @test r_vep_pic.txx !== nothing
        # Every node obeys exact undamped yield bound ||tau||_II <= tau_cap:
        max_tau = maximum(vep_stress_invariant(r_vep_pic.txx[i], r_vep_pic.tyy[i],
                                               r_vep_pic.txy[i]) for i in eachindex(r_vep_pic.txx))
        @test max_tau <= tau_cap + 1.0e-11
        @test max_tau > 0.5 * tau_cap   # genuinely yielded, not trivially zero
        # Picard & core Walker-Ni Anderson converge to the same undamped VEP fixed point:
        @test norm(r_vep_aa.theta - r_vep_pic.theta) / norm(r_vep_pic.theta) < 1.0e-4
        @test norm(r_vep_aa.txy - r_vep_pic.txy) / max(norm(r_vep_pic.txy), 1.0e-12) < 2.0e-4
        # Perzyna-regularized VEP return-mapping Newton (Stage S2 V2-P0-10):
        # converges with zero Picard fallback across all 3 steps (step 0 + nonzero-tau
        # steps 1-2) and matches converged Picard to < 1e-6 / < 1e-5!
        pr_vep_reg = Params(Ra=5.0e3, eta_law=:expT, deta_T=10.0,
                            yield_c=tau_cap, yield_taumax=tau_cap,
                            yield_damper=5.0e-2,
                            eta_min=1.0e-2, eta_max=10.0,
                            shear_modulus=200.0,
                            maxwell_corotation=:exact,
                            maxwell_vep=:return_mapping,
                            maxwell_corot_load=true)
        r_reg_pic = run_semquad_simulation(deepcopy(qt2), pr_vep_reg, copy(th0);
                                           p=2, dt0=1.0e-3, tstop=3.0e-3, maxsteps=3,
                                           maxpic=200, pic_tol=1.0e-9, pic_mode=:picard,
                                           linear=:direct, regime_report=false,
                                           corotation_guard=false)
        r_vep_new = run_semquad_simulation(deepcopy(qt2), pr_vep_reg, copy(th0);
                                           p=2, dt0=1.0e-3, tstop=3.0e-3, maxsteps=3,
                                           maxpic=20, pic_tol=1.0e-8, pic_mode=:newton,
                                           newton_maxit=25, pic_diag=true,
                                           linear=:direct, regime_report=false,
                                           corotation_guard=false)
        @test all(d -> !d.fallback, SEMQUAD_PIC_DIAG[])
        @test norm(r_vep_new.theta - r_reg_pic.theta) / norm(r_reg_pic.theta) < 1.0e-6
        @test norm(r_vep_new.txy - r_reg_pic.txy) / max(norm(r_reg_pic.txy), 1.0e-12) < 1.0e-5
    end

    # =========================================================================
    # 3. Microphysical grain-size evolution & paleowattmeter damage
    # =========================================================================
    @testset "W2.3 Grain-size evolution: piezometer, SDIRK2/Strang order, AMR & HDF5" begin
        # (a) Exact analytical pure grain growth & pure recrystallization
        pr_grow = Params(Ra=1.0e4, eta_law=:const, grain_p=3.0, grain_k=2.0,
                         grain_recryst=0.0, grain_min=1.0e-4, grain_max=1.0e3,
                         grain_d0=1.0)
        @test grain_active(pr_grow)
        d_g = grain_size_react_step(0.5, 1.2, 2.0, 0.0, pr_grow)
        @test isapprox(d_g, (0.5^3 + 1.2 * 2.0)^(1.0 / 3.0); rtol=1.0e-14)

        pr_rec = Params(Ra=1.0e4, eta_law=:const, grain_p=3.0, grain_k=0.0,
                        grain_recryst=1.5, grain_min=1.0e-4, grain_max=1.0e3,
                        grain_d0=1.0)
        d_r = grain_size_react_step(2.0, 0.8, 0.0, 3.0, pr_rec)
        @test isapprox(d_r, 2.0 / (1.0 + 0.8 * 3.0 * 2.0); rtol=1.0e-14)

        # (b) Coupled paleowattmeter equilibrium piezometer & stiff L-stability
        pr_pw = Params(Ra=1.0e4, eta_law=:composite, eta_T0=0.2,
                       comp_Ad=5.0, comp_Ed=4.0, comp_As=10.0, comp_Es=5.0,
                       grain_m=2.5, grain_p=3.0, grain_k=4.0, grain_E=1.0,
                       grain_V=0.0, grain_recryst=2.0,
                       grain_min=1.0e-4, grain_max=1.0e2, grain_d0=1.0)
        T_t = 0.6; z_t = 0.5; psi_t = 3.0
        Gg = grain_growth_rate(T_t, z_t, pr_pw)
        Rw = pr_pw.grain_recryst * psi_t
        d_eq = grain_equilibrium_size(T_t, z_t, psi_t, pr_pw)
        @test isapprox(d_eq, (Gg / (pr_pw.grain_p * Rw))^(1.0 / (pr_pw.grain_p + 1.0)); rtol=1.0e-14)
        # Starting above or below d_eq converges strictly to d_eq; huge dt hits d_eq (L-stable O(1/dt))
        for d_init in (0.05, 5.0)
            d_stiff8 = grain_size_react_step(d_init, 1.0e8, Gg, Rw, pr_pw)
            d_stiff10 = grain_size_react_step(d_init, 1.0e10, Gg, Rw, pr_pw)
            @test isapprox(d_stiff8, d_eq; rtol=1.0e-7)
            @test isapprox(d_stiff10, d_eq; rtol=1.0e-9)
            @test pr_pw.grain_min <= d_stiff8 <= pr_pw.grain_max
        end

        # (c) SDIRK2 2nd-order ODE temporal convergence
        function _integrate_grain_ode(d0, T_end, nsteps)
            h = T_end / nsteps
            d = d0
            for _ in 1:nsteps
                d = grain_size_react_step(d, h, Gg, Rw, pr_pw; method=:sdirk2)
            end
            return d
        end
        d_ref = _integrate_grain_ode(2.5, 0.5, 4096)
        e1 = abs(_integrate_grain_ode(2.5, 0.5, 16) - d_ref)
        e2 = abs(_integrate_grain_ode(2.5, 0.5, 32) - d_ref)
        e3 = abs(_integrate_grain_ode(2.5, 0.5, 64) - d_ref)
        @test log2(e1 / e2) > 1.95
        @test log2(e2 / e3) > 1.95

        # (d) 2nd-order Strang splitting (advection + reaction) & extreme positivity
        qt = Quadtree(2)
        refine!(qt, (0, 0, 0)); refine!(qt, (1, 0, 0)); refine!(qt, (1, 1, 0))
        refine!(qt, (1, 0, 1)); refine!(qt, (1, 1, 1)); balance!(qt)
        sq = make_semquad(qt, 2)
        # Smooth divergence-free swirl velocity vanishing on boundary
        ux_s = Float64[-sin(pi * x)^2 * sin(2 * pi * y) for (x, y) in sq.coords]
        uz_s = Float64[sin(2 * pi * x) * sin(pi * y)^2 for (x, y) in sq.coords]
        th_z = zeros(Float64, sq.N)
        d0_smooth = Float64[0.5 + 0.3 * cos(pi * x) * cos(pi * y) for (x, y) in sq.coords]
        psi_const = fill(1.5, sq.N)
        function _run_strang(nsteps)
            h = 0.08 / nsteps
            dn = copy(d0_smooth)
            dp = copy(d0_smooth)
            for k in 1:nsteps
                dnew = solve_semquad_grain_size(sq, qt, pr_pw, dn, dp, th_z,
                                                ux_s, uz_s, h, h, k == 1;
                                                ev=0.0, kappa=0.02, adv_scheme=:cn,
                                                work_rate=psi_const)
                dp = dn; dn = dnew
            end
            return dn
        end
        d_str_ref = _run_strang(64)
        es1 = norm(_run_strang(4) - d_str_ref) / norm(d_str_ref)
        es2 = norm(_run_strang(8) - d_str_ref) / norm(d_str_ref)
        es3 = norm(_run_strang(16) - d_str_ref) / norm(d_str_ref)
        @test log2(es1 / es2) > 1.85
        @test log2(es2 / es3) > 1.85

        # Strict positivity under extreme work rate & sharp step IC
        d_sharp = Float64[x < 0.5 ? 1.0e-3 : 50.0 for (x, _) in sq.coords]
        psi_extreme = fill(1.0e8, sq.N)
        for sch in (:cn, :be, :bdf2)
            d_ex = solve_semquad_grain_size(sq, qt, pr_pw, d_sharp, d_sharp, th_z,
                                            ux_s, uz_s, 0.05, 0.05, false;
                                            ev=0.5, adv_scheme=sch,
                                            work_rate=psi_extreme)
            @test all(isfinite, d_ex)
            @test all(v -> pr_pw.grain_min <= v <= pr_pw.grain_max, d_ex)
        end

        # (e) Diffusion-creep coupling d^m & zero work in pure diffusion creep
        pr_diff = Params(Ra=1.0e4, eta_law=:composite, eta_T0=0.2,
                         comp_Ad=10.0, comp_Ed=3.0, comp_As=0.0,
                         grain_m=3.0, grain_recryst=1.0, grain_d0=1.0)
        e_d1 = eta_composite_at(0.5, 1.0, 0.5, pr_diff; d_ratio=1.0)[1]
        e_d2 = eta_composite_at(0.5, 1.0, 0.5, pr_diff; d_ratio=0.5)[1]
        @test isapprox(e_d2 / e_d1, 0.5^3; rtol=1.0e-14)
        psi_diff = grain_dislocation_work(sq, pr_diff, th_z, ux_s, uz_s, ones(Float64, sq.N))
        @test all(==(0.0), psi_diff)

        # (f) Full driver integration with AMR + HDF5 checkpoint/restart round-trip
        ss = make_semstokes(qt, 2)
        th_ic = [0.08 * sin(pi * y) * cos(pi * x) for (x, y) in ss.su.coords]
        d_init_f = [0.6 + 0.3 * y for (_, y) in ss.su.coords]
        pr_g = Params(Ra=5.0e3, eta_law=:composite, eta_T0=0.2,
                      comp_Ad=5.0, comp_Ed=3.0, comp_As=8.0, comp_Es=4.0, comp_n=3.0,
                      grain_m=2.0, grain_p=3.0, grain_k=0.5, grain_E=1.0,
                      grain_recryst=0.2, grain_min=1.0e-3, grain_max=10.0,
                      grain_d0=1.0, eta_min=1.0e-3, eta_max=1.0e3)
        r_full = run_semquad_simulation(deepcopy(qt), pr_g, copy(th_ic);
                                        p=2, dt0=1.0e-3, tstop=4.0e-3, maxsteps=4,
                                        amr_every=2, refine_frac=0.25, max_level=3,
                                        maxpic=2, pic_tol=1.0e-6, linear=:direct,
                                        grain_d0_field=copy(d_init_f))
        @test r_full.grain_size !== nothing
        @test length(r_full.grain_size) == r_full.ss.su.N
        @test all(v -> pr_g.grain_min <= v <= pr_g.grain_max, r_full.grain_size)

        # Split-run HDF5 checkpoint / exact restart bit-for-bit parity
        mktempdir() do td
            ck = joinpath(td, "grain_w2.h5")
            r_half = run_semquad_simulation(deepcopy(qt), pr_g, copy(th_ic);
                                            p=2, dt0=1.0e-3, tstop=2.0e-3, maxsteps=2,
                                            amr_every=2, refine_frac=0.25, max_level=3,
                                            maxpic=2, pic_tol=1.0e-6, linear=:direct,
                                            grain_d0_field=copy(d_init_f),
                                            checkpoint_path=ck, checkpoint_every=2)
            st_ck = load_semquad_state(ck)
            @test st_ck.grain_size !== nothing
            @test st_ck.grain_size == r_half.grain_size
            r_res = run_semquad_simulation(deepcopy(qt), pr_g, copy(th_ic);
                                           p=2, dt0=1.0e-3, tstop=4.0e-3, maxsteps=4,
                                           amr_every=2, refine_frac=0.25, max_level=3,
                                           maxpic=2, pic_tol=1.0e-6, linear=:direct,
                                           restart_from=ck)
            @test r_res.grain_size == r_full.grain_size
            @test r_res.theta == r_full.theta
        end
    end

    # =========================================================================
    # 4. Params clone exhaustiveness (V3-BUG-012), restart guard, TOML & guards
    # =========================================================================
    @testset "W2.4 Params clone, restart guard, TOML round-trip & validation" begin
        # Non-default W2 Params card (Peierls + VEP + grain size)
        pr_w2 = Params(Ra=2.5e4, eta_law=:composite, eta_T0=0.2,
                       comp_Ad=3.0, comp_Ed=4.0, comp_As=6.0, comp_Es=5.0, comp_n=3.2,
                       peierls_A=120.0, peierls_E=6.0, peierls_V=0.5,
                       peierls_sigma=12.0, peierls_p=0.6, peierls_q=1.5, peierls_n=1.5,
                       shear_modulus=40.0, maxwell_corotation=:exact,
                       maxwell_vep=:return_mapping, maxwell_corot_load=true,
                       grain_m=2.5, grain_p=3.5, grain_k=0.8, grain_E=2.0,
                       grain_V=0.3, grain_recryst=0.4, grain_min=5.0e-3,
                       grain_max=20.0, grain_d0=1.2)
        pr_t = QuaST._bind_params_time(pr_w2, 0.5)
        pr_k = QuaST._with_kH_params(pr_w2, (x, y) -> 1.0, (x, y) -> 0.0)
        for fn in fieldnames(Params)
            fn in (:k_fun, :H_fun) && continue
            @test getfield(pr_t, fn) == getfield(pr_w2, fn)
            @test getfield(pr_k, fn) == getfield(pr_w2, fn)
        end

        # TOML round-trip of all W2 parameters (including MaterialSpec Peierls + grain_m)
        spec1 = MaterialSpec(name="mantle", eta_law=:composite, eta_T0=0.2,
                             comp_Ad=3.0, comp_Ed=4.0, comp_As=6.0, comp_Es=5.0,
                             peierls_A=80.0, peierls_E=5.0, peierls_V=0.4,
                             peierls_sigma=9.0, peierls_p=0.5, peierls_q=1.2,
                             peierls_n=2.0, grain_m=2.5,
                             yield_c=10.0, eta_min=1.0e-3, eta_max=1.0e3,
                             shear_modulus=25.0)
        mm = MaterialModel([spec1])
        mktempdir() do td
            tpath = joinpath(td, "w2_card.toml")
            save_toml_card(tpath, pr_w2; material_model=mm,
                           driver=(dt0=1.0e-3, grain_adv_scheme=:be,
                                   grain_ev=0.4, grain_kappa=1.0e-4))
            card = load_toml_card(tpath)
            for fn in (:peierls_A, :peierls_E, :peierls_V, :peierls_sigma,
                       :peierls_p, :peierls_q, :peierls_n,
                       :maxwell_vep, :maxwell_corot_load,
                       :grain_m, :grain_p, :grain_k, :grain_E, :grain_V,
                       :grain_recryst, :grain_min, :grain_max, :grain_d0)
                @test getfield(card.params, fn) == getfield(pr_w2, fn)
            end
            @test card.driver.grain_adv_scheme === :be
            @test card.driver.grain_ev == 0.4
            @test card.driver.grain_kappa == 1.0e-4
            sp_rt = card.material_model.materials[1]
            @test sp_rt.visc_pr.peierls_A == 80.0
            @test sp_rt.visc_pr.peierls_q == 1.2
            @test sp_rt.visc_pr.grain_m == 2.5
        end

        # Validation guards
        @test_throws ArgumentError Params(eta_law=:expT, peierls_A=1.0)
        @test_throws ArgumentError Params(eta_law=:composite, eta_T0=0.2, comp_Ad=1.0, peierls_sigma=0.0)
        @test_throws ArgumentError Params(eta_law=:composite, eta_T0=0.2, comp_Ad=1.0, peierls_p=0.0)
        @test_throws ArgumentError Params(eta_law=:composite, eta_T0=0.2, comp_Ad=1.0, peierls_q=0.5)
        @test_throws ArgumentError Params(maxwell_vep=:bogus)
        @test_throws ArgumentError Params(grain_p=0.5)
        @test_throws ArgumentError Params(grain_min=2.0, grain_max=1.0)
        @test_throws ArgumentError Params(grain_min=0.1, grain_max=1.0, grain_d0=2.0)
    end
end
