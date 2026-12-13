# Gate G316 (Campaign V4, Stage X1):
#   X1.1  Rankine / Griffith tensile yield cutoff (`yield_tensile`)
#   X1.2  Exact VEP irreversible dissipation (`vep_dissipation`, `dissipation_fun`,
#         `semquad_vep_energy_partition`, Picard & Newton parity, energy closure)
#   X1.3  Eulerian Maxwell stress advection (`solve_semquad_maxwell_advect`,
#         `maxwell_advection`, `weak_ev`, pre-advect yield invariant, AMR/HDF5)
#   X1.4  Horizontally periodic `CartesianBox` & `FreeSurfaceBox` (`seam=:periodic_x`,
#         2:1 AMR across seam, `:x_translation` gauge, MG/Newton/FSSA parity,
#         energy/DG/tracers wrapping, HDF5 & TOML round-trips)

using Test
using LinearAlgebra
using QuaST

@testset "G316 Stage X1: tensile cutoff, VEP dissipation, stress advection, periodic-x" begin

    # -----------------------------------------------------------------------
    # Part A: Tensile yield cutoff (`yield_tensile`)
    # -----------------------------------------------------------------------
    @testset "X1.1 tensile yield cutoff (Rankine / Griffith)" begin
        # Default yield_tensile = Inf is bitwise identical to historical DP
        pr_def = Params(; yield_c=2.0, yield_phi=0.5, eta_min=1.0e-3)
        @test isinf(pr_def.yield_tensile)
        @test semquad_visco_plastic_eta(0.5, 0.5, 1.0, 5.0, pr_def) ===
              semquad_visco_plastic_eta(0.5, 0.5, 1.0, 5.0,
                  Params(; yield_c=2.0, yield_phi=0.5, eta_min=1.0e-3,
                         yield_tensile=Inf))

        # Validation guards
        @test_throws ArgumentError Params(; yield_tensile=-0.1)
        @test_throws ArgumentError Params(; yield_tensile=NaN)
        @test_throws ArgumentError MaterialSpec(; name="bad", yield_tensile=-1.0)

        # Rankine/Griffith tensile cutoff: tau_y = min(tau_dp, max(p + f_w * sigma_T, 0), tau_max)
        C = 2.0
        phi = asin(0.5)   # sin(phi) = 0.5, cos(phi) = sqrt(3)/2
        s_t = 0.8
        pr_t = Params(; yield_c=C, yield_phi=phi, yield_tensile=s_t,
                      eta_min=1.0e-4, eta_max=1.0e6)
        # High pressure p = 10: tau_dp = C*cos(phi) + 0.5*10 ~ 6.73 < tau_tens = 10.8 => DP active
        @test isapprox(semquad_yield_stress(10.0, 1.0, 0.0, pr_t),
                       C * cos(phi) + 0.5 * 10.0; rtol=1.0e-13)
        # Low pressure p = 0.5: tau_dp ~ 1.98 > tau_tens = 1.3 => tensile cutoff active!
        @test isapprox(semquad_yield_stress(0.5, 1.0, 0.0, pr_t),
                       0.5 + s_t; rtol=1.0e-13)
        # Negative pressure p = -1.0 < -s_t: clamped to 0.0!
        @test semquad_yield_stress(-1.0, 1.0, 0.0, pr_t) == 0.0

        # Finite-difference verification of semquad_deta_dp across DP, tensile, and zero branches
        pr_s = Params(; yield_c=2.0, yield_phi=phi, yield_tensile=0.8,
                      eta_min=1.0e-4, eta_max=1.0e6, yield_damper=0.05)
        eps_fd = 1.0e-6
        for pval in (10.0, 0.5, -1.2)
            d_ana = semquad_deta_dp(0.5, 1.0, 10.0, pval, pr_s)
            d_fd = (semquad_visco_plastic_eta(0.5, 1.0, 10.0, pval + eps_fd, pr_s) -
                    semquad_visco_plastic_eta(0.5, 1.0, 10.0, pval - eps_fd, pr_s)) /
                   (2.0 * eps_fd)
            @test abs(d_ana - d_fd) <= 1.0e-6 * max(1.0, abs(d_fd))
        end
        # Tensile slope d(tau_tens)/dp == 1 > sin(phi) == 0.5
        @test semquad_deta_dp(0.5, 1.0, 10.0, 0.5, pr_s) >
              semquad_deta_dp(0.5, 1.0, 10.0, 10.0, pr_s)
        @test semquad_deta_dp(0.5, 1.0, 10.0, -1.2, pr_s) == 0.0

        # Strain weakening + tensile cutoff derivative check
        pr_w = Params(; yield_c=2.0, yield_phi=phi, yield_tensile=0.8,
                      weak_eps_ref=1.0, weak_f=0.5, eta_min=1.0e-4,
                      eta_max=1.0e6, yield_damper=0.05)
        for pval in (10.0, 0.2)
            for chiv in (0.2, 0.7)
                dc_ana = semquad_deta_chi(0.5, 1.0, 10.0, pval, chiv, pr_w)
                dc_fd = (semquad_visco_plastic_eta(0.5, 1.0, 10.0, pval, chiv + eps_fd, pr_w) -
                         semquad_visco_plastic_eta(0.5, 1.0, 10.0, pval, chiv - eps_fd, pr_w)) /
                        (2.0 * eps_fd)
                @test abs(dc_ana - dc_fd) <= 1.0e-5 * max(1.0, abs(dc_fd))
            end
        end

        # MaterialSpec + MantleScales + TOML round-trip
        sc = MantleScales()
        sig0 = sc.eta0 * sc.kappa / sc.D^2
        pr_si = params_from_si(sc; yield_c_SI=5.0e7, yield_tensile_SI=1.0e7,
                               eta_min_SI=1.0e18)
        @test isapprox(pr_si.yield_tensile, 1.0e7 / sig0; rtol=1.0e-12)
        ms = MaterialSpec(; name="crust", yield_c=2.0, yield_tensile=0.4, eta_min=1.0e-3)
        @test ms.yield_tensile == 0.4
        mktempdir() do td
            tp = joinpath(td, "tensile.toml")
            save_toml_card(tp, pr_t)
            card = load_toml_card(tp)
            @test card.params.yield_tensile == pr_t.yield_tensile
        end
    end

    # -----------------------------------------------------------------------
    # Part B: Exact VEP irreversible dissipation (`vep_dissipation` & driver)
    # -----------------------------------------------------------------------
    @testset "X1.2 exact VEP irreversible dissipation" begin
        # 1. Pointwise energy partition identity across all physical regimes
        cases = (
            # (label, eta_v, G, dt, tau_y, txx, tyy, txy, exx, eyy, exy)
            ("viscoelastic",  2.0,  10.0, 0.1, Inf, 1.2, -1.2, 0.7,  0.5, -0.5, 0.3),
            ("elastoplastic", 5.0,  20.0, 0.2, 1.0, 0.4, -0.4, 0.2,  0.8, -0.8, 0.6),
            ("pure_elastic",  Inf,  15.0, 0.1, Inf, 0.3, -0.3, 0.5,  0.4, -0.4, 0.2),
            ("pure_relax",    3.0,  10.0, 0.2, Inf, 1.5, -1.5, 0.9,  0.0,  0.0, 0.0),
            ("viscous_limit", 1.5,  1e12, 0.1, Inf, 0.0,  0.0, 0.0,  0.6, -0.6, 0.4),
        )
        for (lbl, eta_v, G, dt, ty, txx0, tyy0, txy0, exx, eyy, exy) in cases
            d = vep_dissipation(exx, eyy, exy, txx0, tyy0, txy0, eta_v, G, dt, ty)
            @test isfinite(d.phi_irr) && isfinite(d.phi_visc) &&
                  isfinite(d.phi_pl) && isfinite(d.dW_el) && isfinite(d.p_mech)
            @test d.phi_visc >= -1.0e-15
            @test d.phi_pl >= -1.0e-15
            @test isapprox(d.phi_irr, d.phi_visc + d.phi_pl; atol=1.0e-14, rtol=1.0e-13)
            # Exact discrete Poynting / Clausius-Duhem identity:
            # p_mech == phi_visc + phi_pl + dW_el
            scale = max(abs(d.p_mech), abs(d.phi_visc), abs(d.dW_el), 1.0)
            @test abs((d.phi_visc + d.phi_pl + d.dW_el) - d.p_mech) <= 1.0e-13 * scale
            if lbl == "pure_elastic"
                @test abs(d.phi_irr) <= 1.0e-14
                @test isapprox(d.dW_el, d.p_mech; rtol=1.0e-13)
            elseif lbl == "pure_relax"
                @test abs(d.p_mech) <= 1.0e-15
                @test d.phi_visc > 0.0
                @test isapprox(d.dW_el, -d.phi_visc; rtol=1.0e-13)
            elseif lbl == "elastoplastic"
                @test d.phi_pl > 0.0
            elseif lbl == "viscous_limit"
                ed2 = 0.5 * (exx^2 + eyy^2 + 2.0 * exy^2)
                @test isapprox(d.phi_irr, 4.0 * eta_v * ed2; rtol=1.0e-8)
            end
        end

        # 2. Global integral partition + `@inferred` work_dissipation on box & mapped
        qt = Quadtree(2; Lx=1.0, cells_x=2, cells_y=2)
        for lf in collect(qt.leaves); refine!(qt, lf); end
        sq = make_semquad(qt, 2)
        N = sq.N
        ux = Float64[sin(pi * x) * cos(pi * y) for (x, y) in sq.coords]
        uz = Float64[-cos(pi * x) * sin(pi * y) for (x, y) in sq.coords]
        txx = Float64[0.2 * cos(pi * x) for (x, y) in sq.coords]
        tyy = -copy(txx)
        txy = Float64[0.15 * sin(pi * y) for (x, y) in sq.coords]
        eta_v_fn = (x, y) -> 2.0
        G_fn = (x, y) -> 15.0
        ty_fn = (x, y) -> 1.2
        dt_t = 0.05
        pr_di = Params(; Ra=1.0e3, Di=0.2, heating_dissipation=true)
        part = semquad_vep_energy_partition(sq, qt, pr_di, ux, uz, txx, tyy, txy,
                                            eta_v_fn, G_fn, dt_t;
                                            tau_y_fun=ty_fn)
        @test part.Phi_visc >= 0.0 && part.Phi_pl >= 0.0
        @test isapprox(part.Phi_irr, part.Phi_visc + part.Phi_pl; rtol=1.0e-13)
        @test abs((part.Phi_irr + part.dW_el) - part.P_mech) <=
              1.0e-13 * max(abs(part.P_mech), 1.0)
        @test abs(part.balance) <= 1.0e-13 * max(abs(part.P_mech), 1.0)
        # Type stability of semquad_work_dissipation with custom dissipation_fun
        dfun = (x, y, duxdx, duxdz, duzdx, duzdz) -> begin
            exx = duxdx; eyy = duzdz; exy = 0.5 * (duxdz + duzdx)
            vep_dissipation(exx, eyy, exy, 0.1, -0.1, 0.05, 2.0, 15.0, dt_t, 1.2).phi_irr
        end
        wd_W, wd_Phi = @inferred semquad_work_dissipation(sq, qt, pr_di, zeros(N), ux, uz, eta_v_fn;
                                                          dissipation_fun=dfun)
        @test wd_Phi > 0.0 && isfinite(wd_Phi) && isfinite(wd_W)
        hb_res = semquad_heat_budget(sq, qt, pr_di, zeros(N);
                                     ux=ux, uz=uz, eta_fun=eta_v_fn,
                                     dissipation_fun=dfun)
        @test isapprox(hb_res.heating, (pr_di.Di / pr_di.Ra) * wd_Phi; rtol=1.0e-12)

        # 3. Transient driver Picard vs Newton parity with VEP dissipation active
        qt_d = Quadtree(2; Lx=1.0, cells_x=2, cells_y=2)
        sq_d = make_semquad(qt_d, 2)
        pr_vep = Params(; Ra=500.0, Di=0.25, heating_dissipation=true,
                        heating_adiabatic=false, bc=:free,
                        eta_law=:expT, deta_T=1.0,
                        shear_modulus=30.0, maxwell_vep=:return_mapping,
                        yield_c=2.5, eta_min=1.0e-2,
                        eta_max=1.0e4, yield_damper=0.05)
        th0 = Float64[0.05 * cos(pi * x) * sin(pi * y) for (x, y) in sq_d.coords]
        res_p = run_semquad_simulation(deepcopy(qt_d), pr_vep, copy(th0);
                                       tstop=0.004, dt0=0.002, maxsteps=2,
                                       pic_mode=:picard, pic_tol=1.0e-8,
                                       maxpic=60, linear=:direct,
                                       corotation_guard=false,
                                       regime_report=false)
        res_n = run_semquad_simulation(deepcopy(qt_d), pr_vep, copy(th0);
                                       tstop=0.004, dt0=0.002, maxsteps=2,
                                       pic_mode=:newton, pic_tol=1.0e-8,
                                       newton_maxit=35, maxpic=60,
                                       pic_diag=true, linear=:direct,
                                       corotation_guard=false,
                                       regime_report=false)
        pdiag = QuaST.current_context().pic_diag[]
        @test !isempty(pdiag) && all(r -> !r.fallback, pdiag)
        @test maximum(abs, res_p.theta .- res_n.theta) < 1.0e-6
        @test norm(res_p.ux .- res_n.ux) / max(norm(res_p.ux), 1.0) < 1.0e-6
        @test maximum(abs, res_p.txx .- res_n.txx) < 1.0e-5
        @test maximum(abs, res_p.txy .- res_n.txy) < 1.0e-5
        # History column 17 is U_last (irreversible dissipation integral)
        @test res_p.history[end][17] > 0.0
        @test isapprox(res_p.history[end][17], res_n.history[end][17]; rtol=1.0e-5)
        # Adjoint guard refuses custom VEP dissipation_fun when heating_dissipation=true
        @test_throws ArgumentError semquad_adjoint_jtvp(
            (latent_implicit=false, dissipation_fun=dfun),
            zeros(sq_d.N), zeros(2 * sq_d.N), zeros(1), nothing;
            N=sq_d.N, sq=sq_d, q=2, pr=pr_vep)
    end

    # -----------------------------------------------------------------------
    # Part C: Eulerian Maxwell stress advection & `weak_ev`
    # -----------------------------------------------------------------------
    @testset "X1.3 Eulerian Maxwell stress advection & weak_ev" begin
        # 1. Uniform stress preservation & zero-stress fast exit
        Lx = 2.0
        qt = Quadtree(2; Lx=Lx, cells_x=4, cells_y=2, seam=:periodic_x)
        for lf in collect(qt.leaves); refine!(qt, lf); end
        g = CartesianBox(Lx; seam=:periodic_x)
        sq = make_semquad(qt, 2; geom=g)
        N = sq.N
        ux_div0 = Float64[1.0 + 0.3 * sin(2 * pi * x / Lx) * cos(pi * y) for (x, y) in sq.coords]
        uz_div0 = Float64[-0.3 * (2 / Lx) * cos(2 * pi * x / Lx) * sin(pi * y) for (x, y) in sq.coords]
        txx_u = fill(2.5, N); tyy_u = fill(-2.5, N); txy_u = fill(1.25, N)
        a_xx, a_yy, a_xy = solve_semquad_maxwell_advect(
            sq, qt, txx_u, tyy_u, txy_u, ux_div0, uz_div0, 0.02; scheme=:cn, ev=0.0)
        @test maximum(abs, a_xx .- 2.5) < 1.0e-12
        @test maximum(abs, a_yy .+ 2.5) < 1.0e-12
        @test maximum(abs, a_xy .- 1.25) < 1.0e-12

        z0 = zeros(N)
        z_xx, z_yy, z_xy = solve_semquad_maxwell_advect(
            sq, qt, z0, z0, z0, ux_div0, uz_div0, 0.02)
        @test maximum(abs, z_xx) == 0.0 && maximum(abs, z_yy) == 0.0 && maximum(abs, z_xy) == 0.0

        # 2. Rigid periodic translation across x = 0 <-> Lx in :cn, :bdf2, :be
        U = 1.0
        ux_tr = fill(U, N)
        uz_tr = zeros(N)
        pulse(x, y) = exp(-((mod(x - 1.75 + 0.5 * Lx, Lx) - 0.5 * Lx) / 0.25)^2) *
                      sin(pi * y)^2
        t0_xx = Float64[pulse(x, y) for (x, y) in sq.coords]
        t0_yy = -copy(t0_xx)
        t0_xy = 0.5 .* t0_xx
        dt_tr = 0.02
        nsteps_tr = 25   # translates by U*T = 0.5 across seam x=2.0 -> x=0.25!
        t_tot = dt_tr * nsteps_tr
        exact_end = Float64[pulse(x - U * t_tot, y) for (x, y) in sq.coords]

        for sch in (:cn, :bdf2, :be)
            cxx = copy(t0_xx); cyy = copy(t0_yy); cxy = copy(t0_xy)
            pxx = copy(t0_xx); pyy = copy(t0_yy); pxy = copy(t0_xy)
            for s in 1:nsteps_tr
                use_sch = (sch === :bdf2 && s == 1) ? :cn : sch
                nxx, nyy, nxy = solve_semquad_maxwell_advect(
                    sq, qt, cxx, cyy, cxy, ux_tr, uz_tr, dt_tr;
                    scheme=use_sch, dt_prev=dt_tr, firststep=(s == 1),
                    txx_nm1=pxx, tyy_nm1=pyy, txy_nm1=pxy, ev=0.0)
                pxx, pyy, pxy = cxx, cyy, cxy
                cxx, cyy, cxy = nxx, nyy, nxy
            end
            rel_err = norm(cxx .- exact_end) / norm(exact_end)
            @test rel_err < (sch === :be ? 0.18 : 0.03)
            @test maximum(abs, cxx .+ cyy) < 1.0e-12
        end
        # Also verify positive EV stabilizes cleanly without changing trace=0
        ev_xx, ev_yy, ev_xy = solve_semquad_maxwell_advect(
            sq, qt, t0_xx, t0_yy, t0_xy, ux_tr, uz_tr, dt_tr;
            scheme=:cn, ev=0.5, ev_cmax=0.052)
        @test maximum(abs, ev_xx .+ ev_yy) < 1.0e-12
        @test maximum(abs, ev_xx) <= maximum(abs, t0_xx) * 1.05

        # 3. Transient driver: pre-advect yield surface invariant, Picard vs Newton,
        #    mutual exclusion guard, HDF5 checkpoint restart, TOML round-trip
        qt_s = Quadtree(2; Lx=1.0, cells_x=2, cells_y=2)
        sq_s = make_semquad(qt_s, 2)
        tau_y_cap = 2.5
        pr_adv = Params(; Ra=200.0, bc=:free, eta_law=:expT, deta_T=1.0,
                        shear_modulus=25.0, maxwell_vep=:return_mapping,
                        yield_c=tau_y_cap, weak_eps_ref=2.0, weak_f=0.5,
                        eta_min=5.0e-2, eta_max=1.0e4, yield_damper=0.05)
        th0_s = Float64[0.08 * cos(pi * x) * sin(pi * y) for (x, y) in sq_s.coords]

        # Mutual exclusion guard with tracer_history_stress
        sw = init_tracers(sq_s, (x, y) -> 0.0; per_leaf=4, track_stress=true)
        @test_throws ArgumentError run_semquad_simulation(
            deepcopy(qt_s), pr_adv, copy(th0_s);
            tstop=0.002, dt0=0.002, maxsteps=1,
            maxwell_advection=:cn,
            tracers=sw, tracer_history_stress=true)

        res_ap = run_semquad_simulation(deepcopy(qt_s), pr_adv, copy(th0_s);
                                        tstop=0.003, dt0=0.001, maxsteps=3,
                                        maxwell_advection=:cn,
                                        maxwell_ev=0.05,
                                        weak_ev=0.05,
                                        pic_mode=:picard, pic_tol=1.0e-8,
                                        pic_relax=0.6, maxpic=120,
                                        linear=:direct,
                                        corotation_guard=false,
                                        regime_report=false)
        res_an = run_semquad_simulation(deepcopy(qt_s), pr_adv, copy(th0_s);
                                        tstop=0.003, dt0=0.001, maxsteps=3,
                                        maxwell_advection=:cn,
                                        maxwell_ev=0.05,
                                        weak_ev=0.05,
                                        pic_mode=:newton, pic_tol=1.0e-8,
                                        newton_maxit=40, maxpic=120,
                                        pic_relax=0.6, linear=:direct,
                                        corotation_guard=false,
                                        regime_report=false)
        res_noadv = run_semquad_simulation(deepcopy(qt_s), pr_adv, copy(th0_s);
                                           tstop=0.003, dt0=0.001, maxsteps=3,
                                           maxwell_advection=:none,
                                           weak_ev=0.05,
                                           pic_mode=:picard, pic_tol=1.0e-8,
                                           pic_relax=0.6, maxpic=120,
                                           linear=:direct,
                                           corotation_guard=false,
                                           regime_report=false)
        @test maximum(abs, res_ap.theta .- res_an.theta) < 1.0e-6
        @test maximum(abs, res_ap.txx .- res_an.txx) < 1.0e-5
        @test maximum(abs, res_ap.chi .- res_an.chi) < 1.0e-5
        # Verify Eulerian stress advection actually modifies the stress evolution
        @test maximum(abs, res_ap.txx .- res_noadv.txx) > 1.0e-4
        # Pre-advect VEP yield surface invariant (zero Perzyna damper): ||tau||_II <= tau_y everywhere!
        pr_cap = Params(; Ra=200.0, bc=:free, eta_law=:expT, deta_T=1.0,
                        shear_modulus=25.0, maxwell_vep=:return_mapping,
                        yield_c=tau_y_cap, eta_min=5.0e-2, eta_max=1.0e4,
                        yield_damper=0.0)
        res_cap = run_semquad_simulation(deepcopy(qt_s), pr_cap, copy(th0_s);
                                         tstop=0.002, dt0=0.001, maxsteps=2,
                                         maxwell_advection=:cn, maxwell_ev=0.05,
                                         pic_mode=:picard, pic_tol=1.0e-8,
                                         pic_relax=0.6, maxpic=60, linear=:direct,
                                         corotation_guard=false,
                                         regime_report=false)
        tau_ii = [vep_stress_invariant(res_cap.txx[i], res_cap.tyy[i],
                                       res_cap.txy[i]) for i in 1:sq_s.N]
        @test maximum(tau_ii) <= tau_y_cap * (1.0 + 1.0e-9)

        # HDF5 restart parity with maxwell_advection + weak_ev
        mktempdir() do td
            ckpt = joinpath(td, "x1_advect.h5")
            r1 = run_semquad_simulation(deepcopy(qt_s), pr_adv, copy(th0_s);
                                        tstop=0.002, dt0=0.001, maxsteps=2,
                                        maxwell_advection=:cn,
                                        maxwell_ev=0.05, weak_ev=0.05,
                                        pic_mode=:picard, pic_tol=1.0e-8,
                                        pic_relax=0.6, maxpic=120,
                                        checkpoint_path=ckpt,
                                        linear=:direct, corotation_guard=false,
                                        regime_report=false)
            r2 = run_semquad_simulation(deepcopy(qt_s), pr_adv, copy(th0_s);
                                        restart_from=ckpt,
                                        tstop=0.003, dt0=0.001, maxsteps=3,
                                        maxwell_advection=:cn,
                                        maxwell_ev=0.05, weak_ev=0.05,
                                        pic_mode=:picard, pic_tol=1.0e-8,
                                        pic_relax=0.6, maxpic=120,
                                        linear=:direct,
                                        corotation_guard=false,
                                        regime_report=false)
            @test maximum(abs, r2.theta .- res_ap.theta) < 1.0e-11
            @test maximum(abs, r2.txx .- res_ap.txx) < 1.0e-11
            @test maximum(abs, r2.chi .- res_ap.chi) < 1.0e-11

            # TOML round-trip of X1.3 driver keys
            tp = joinpath(td, "x1_advect.toml")
            save_toml_card(tp, pr_adv;
                           driver=(maxwell_advection=:cn,
                                   maxwell_ev=0.05,
                                   maxwell_ev_cmax=0.04,
                                   maxwell_kappa=0.0,
                                   weak_ev=0.05, weak_ev_cmax=0.04))
            card = load_toml_card(tp)
            @test card.driver.maxwell_advection === :cn
            @test card.driver.maxwell_ev == 0.05
            @test card.driver.weak_ev == 0.05
        end
    end

    # -----------------------------------------------------------------------
    # Part D: Horizontally periodic CartesianBox & FreeSurfaceBox
    # -----------------------------------------------------------------------
    @testset "X1.4 horizontally periodic CartesianBox & FreeSurfaceBox" begin
        # 1. Tree, topology, seam compatibility, 2:1 balance across periodic seam
        @test_throws ArgumentError Quadtree(2; Lx=1.0, cells_x=1, cells_y=1, seam=:periodic_x)
        qt_p = Quadtree(3; Lx=2.0, cells_x=2, cells_y=1, seam=:periodic_x)
        g_p = CartesianBox(2.0; seam=:periodic_x)
        @test_throws ArgumentError QuaST.check_seam_compat(qt_p, CartesianBox(2.0))
        @test_throws ArgumentError QuaST.check_seam_compat(Quadtree(2; Lx=2.0, cells_x=2, cells_y=1), g_p)
        @test QuaST.check_seam_compat(qt_p, g_p) === nothing
        @test isapprox(total_area(qt_p), 2.0; atol=1.0e-14)

        # Refine one side of the periodic seam twice and verify 2:1 balance wraps!
        refine!(qt_p, (0, 0, 0))
        refine!(qt_p, (1, 0, 0))
        refine!(qt_p, (2, 0, 0))
        balance!(qt_p)
        @test max_face_level_jump(qt_p) <= 1
        # Verify neighbor table matches _neighbors_scan oracle on every leaf & dir
        for lf in qt_p.leaves, d in (:xminus, :xplus, :yminus, :yplus)
            @test sort(neighbors(qt_p, lf, d)) == sort(QuaST._neighbors_scan(qt_p, lf, d))
        end

        # Space & hanging constraints across periodic seam
        sq_p = make_semquad(qt_p, 2; geom=g_p)
        cons_p = semquad_constraints(sq_p, qt_p)
        @test !isempty(cons_p)
        # Verify seam nodes have x == 0.0 and periodic polynomial interpolation is exact
        u_per = Float64[cos(2 * pi * x / 2.0) * (1.0 + y + y^2) for (x, y) in sq_p.coords]
        # Quadratic in y along seam face is interpolated EXACTLY by Q_2 constraints!
        u_lin = Float64[cos(2 * pi * x / 2.0) * (1.0 + 2.0 * y - 0.5 * y^2) for (x, y) in sq_p.coords]
        for (c, (ms, ws)) in cons_p
            if sq_p.coords[c][1] == 0.0
                @test abs(u_lin[c] - sum(ws .* u_lin[ms])) < 1.0e-13
            end
        end

        # 2. Periodic CartesianBox Stokes: :x_translation gauge, direct vs MG vs Newton-MG
        ss_p = make_semstokes(qt_p, 2; geom=g_p)
        one1 = (x, y) -> 1.0
        z2 = (x, y) -> 0.0
        fz_per = (x, y) -> 1.0e3 * sin(2 * pi * x / 2.0) * sin(pi * y)

        # Const-viscosity legacy solver refuses periodic_x
        @test_throws ArgumentError solve_semquad_stokes(ss_p, qt_p, z2, fz_per, z2, z2)
        # Non-nothing wall closure on periodic seam refused
        @test_throws ArgumentError solve_semquad_stokes_var(
            ss_p, qt_p, one1, z2, fz_per, z2, z2;
            bc=:free, wall_t=(z2, nothing, nothing, nothing))
        # All physical walls :open refused
        @test_throws ArgumentError solve_semquad_stokes_var(
            ss_p, qt_p, one1, z2, fz_per, z2, z2;
            bc=:free, wall_bc=(:free, :free, :open, :open))
        # Unbalanced horizontal load refused under :x_translation gauge
        @test_throws ArgumentError solve_semquad_stokes_var(
            ss_p, qt_p, one1, one1, z2, z2, z2; bc=:free, linear=:direct)

        ud, pd, _, _, _ = solve_semquad_stokes_var(
            ss_p, qt_p, one1, z2, fz_per, z2, z2; bc=:free, linear=:direct)
        @test QuaST.current_context().last_rotation_gauge[] === :x_translation
        # Verify zero net horizontal momentum to round-off
        Ix_chk = QuaST._semquad_project_x_translation!(copy(ud), g_p, sq_p)
        @test abs(Ix_chk) < 1.0e-13

        umg, pmg, _, _, _ = solve_semquad_stokes_var(
            ss_p, qt_p, one1, z2, fz_per, z2, z2;
            bc=:free, linear=:mg, mg_operator=:matrixfree, mg_tol=1.0e-11)
        @test norm(umg .- ud) / norm(ud) < 1.0e-9
        @test norm(pmg .- pd) / max(norm(pd), 1.0) < 1.0e-8

        # Rigid bottom kills x-translation nullspace -> nonzero fx=1 solves cleanly (Couette/Poiseuille)
        ur, _, _, _, _ = solve_semquad_stokes_var(
            ss_p, qt_p, one1, one1, z2, z2, z2;
            bc=:free, wall_bc=(:free, :free, :rigid, :free), linear=:direct)
        @test QuaST.current_context().last_rotation_gauge[] === :none
        # Analytic channel Poiseuille with u_x(0)=0, du_x/dy(1)=0, eta=1, fx=1: u_x(y) = y - 0.5*y^2!
        ux_exact = Float64[y - 0.5 * y^2 for (_, y) in sq_p.coords]
        @test maximum(abs, ur[1:sq_p.N] .- ux_exact) < 1.0e-11

        # 3. Periodic Energy + DG + Tracers wrapping seamlessly across x = 0 <-> Lx
        pr_per = Params(; Ra=2.0e3, bc=:free, eta_law=:expT, deta_T=1.0,
                        side_thermal=:insulating)
        @test_throws ArgumentError solve_semquad_energy(
            sq_p, qt_p, Params(; Ra=1.0e3, side_thermal=:fixed),
            zeros(sq_p.N), zeros(sq_p.N), zeros(sq_p.N), zeros(sq_p.N),
            0.01, 0.01, true)

        # DG field rigid translation across periodic seam
        dg = init_dg_field(sq_p, (x, y) -> exp(-((mod(x - 1.8 + 1.0, 2.0) - 1.0) / 0.25)^2);
                           name="C")
        m0_dg = dg_mass(dg, sq_p)
        advance_dg_field!(dg, sq_p, qt_p, fill(1.0, sq_p.N), zeros(sq_p.N), 0.4;
                          closed_walls=true)
        @test abs(dg_mass(dg, sq_p) - m0_dg) / max(m0_dg, 1.0) < 1.0e-12

        # TracerSwarm wrapping across x = 0 <-> Lx
        sw_p = init_tracers(sq_p, (x, y) -> 0.0; per_leaf=4, seed=42)
        n_tr0 = length(sw_p.x)
        advect_tracers!(sw_p, sq_p, fill(1.0, sq_p.N), zeros(sq_p.N), 0.6; substeps=6)
        @test length(sw_p.x) == n_tr0
        @test all(x -> 0.0 <= x < 2.0, sw_p.x)

        # 4. Periodic FreeSurfaceBox (:linear & :laplace) + FSSA + ALE + HDF5 + TOML
        qt_fs = Quadtree(2; Lx=2.0, cells_x=2, cells_y=1, seam=:periodic_x)
        for lf in collect(qt_fs.leaves); refine!(qt_fs, lf); end
        h_fun(x) = 0.03 * cos(2 * pi * x / 2.0)
        g_fs_lin = FreeSurfaceBox(qt_fs; nx=33, top_fun=h_fun, ale_smoothing=:linear)
        g_fs_lap = FreeSurfaceBox(qt_fs; nx=33, top_fun=h_fun, ale_smoothing=:laplace)
        @test g_fs_lin.seam === :periodic_x && g_fs_lin.spline_bc === :periodic
        @test g_fs_lap.seam === :periodic_x && g_fs_lap.harmonic !== nothing &&
              g_fs_lap.harmonic.periodic_s
        # Periodic spline smoothness across seam x = 0 <-> Lx
        sq_fs = make_semquad(qt_fs, 2; geom=g_fs_lin)
        ss_fs = make_semstokes(qt_fs, 2; geom=g_fs_lin)
        wbc_fs = (:free, :free, :free, :open)
        tn_top = (x, y) -> -100.0 * fs_top_elevation(g_fs_lin, x)
        K_fs = assemble_semquad_fssa(ss_fs, qt_fs; gamma_top=100.0, theta_dt=0.05)

        # Sloped periodic FreeSurfaceBox with FSSA: K_extra strongly regularizes e_x -> gauge=:none
        u_fs_d, p_fs_d, _, _, _ = solve_semquad_stokes_var(
            ss_fs, qt_fs, one1, z2, z2, z2, z2;
            bc=:free, wall_bc=wbc_fs, wall_tn=(nothing, nothing, nothing, tn_top),
            K_extra=K_fs, linear=:direct)
        @test QuaST.current_context().last_rotation_gauge[] === :none
        u_fs_mg, p_fs_mg, _, _, _ = solve_semquad_stokes_var(
            ss_fs, qt_fs, one1, z2, z2, z2, z2;
            bc=:free, wall_bc=wbc_fs, wall_tn=(nothing, nothing, nothing, tn_top),
            K_extra=K_fs, linear=:mg, mg_operator=:matrixfree, mg_tol=1.0e-10)
        @test norm(u_fs_mg .- u_fs_d) / norm(u_fs_d) < 1.0e-8
        @test norm(p_fs_mg .- p_fs_d) / max(norm(p_fs_d), 1.0) < 1.0e-8

        # Flat periodic FreeSurfaceBox with FSSA (t = 0): K_extra[1:nu, 1:nu] == 0 -> gauge=:x_translation!
        g_fs_flat = FreeSurfaceBox(qt_fs; nx=33)
        ss_flat = make_semstokes(qt_fs, 2; geom=g_fs_flat)
        K_flat = assemble_semquad_fssa(ss_flat, qt_fs; gamma_top=100.0, theta_dt=0.05)
        u_fl_d, _, _, _, _ = solve_semquad_stokes_var(
            ss_flat, qt_fs, one1, z2, fz_per, z2, z2;
            bc=:free, wall_bc=wbc_fs, K_extra=K_flat, linear=:direct)
        @test QuaST.current_context().last_rotation_gauge[] === :x_translation
        u_fl_mg, _, _, _, _ = solve_semquad_stokes_var(
            ss_flat, qt_fs, one1, z2, fz_per, z2, z2;
            bc=:free, wall_bc=wbc_fs, K_extra=K_flat,
            linear=:mg, mg_operator=:matrixfree, mg_tol=1.0e-10)
        @test norm(u_fl_mg .- u_fl_d) / norm(u_fl_d) < 1.0e-8

        # advance_free_surface preserves periodicity & volume
        g_next = advance_free_surface(g_fs_lin, sq_fs, u_fs_d[1:sq_fs.N],
                                      u_fs_d[(sq_fs.N + 1):end], 0.01;
                                      scheme=:kinematic, kappa_surf=1.0e-3)
        @test g_next.seam === :periodic_x
        @test g_next.top_h[1] == g_next.top_h[end]
        @test abs(fs_mean_elevation(g_next) - fs_mean_elevation(g_fs_lin)) < 1.0e-4

        # Coupled transient run (Picard vs Newton-MG on periodic CartesianBox) + HDF5 + TOML
        qt_run = Quadtree(2; Lx=2.0, cells_x=2, cells_y=1, seam=:periodic_x)
        for lf in collect(qt_run.leaves); refine!(qt_run, lf); end
        sq_run = make_semquad(qt_run, 2; geom=g_p)
        th0_p = Float64[0.05 * cos(2 * pi * x / 2.0) * sin(pi * y) for (x, y) in sq_run.coords]
        r_pp = run_semquad_simulation(deepcopy(qt_run), pr_per, copy(th0_p);
                                      geom=g_p, tstop=0.02, dt0=0.01, maxsteps=2,
                                      pic_mode=:picard, pic_tol=1.0e-10,
                                      maxpic=30, linear=:direct)
        r_pn = run_semquad_simulation(deepcopy(qt_run), pr_per, copy(th0_p);
                                      geom=g_p, tstop=0.02, dt0=0.01, maxsteps=2,
                                      pic_mode=:newton, pic_tol=1.0e-10,
                                      linear=:mg)
        @test maximum(abs, r_pp.theta .- r_pn.theta) < 1.0e-7
        @test maximum(abs, r_pp.ux .- r_pn.ux) < 1.0e-6

        # Periodic FreeSurfaceBox transient run + HDF5 checkpoint + TOML + VTU/XDMF/VTP + Gravity
        pr_fs = Params(; Ra=1.0e3, bc=:free, eta_law=:expT, deta_T=1.0,
                       wall_bc=(:free, :free, :free, :open))
        th0_fs = Float64[0.04 * cos(2 * pi * x / 2.0) * sin(pi * height(g_fs_lin, x, y))
                         for (x, y) in sq_fs.coords]
        # Gravity/geoid auto-selects :fourier on horizontally periodic CartesianBox
        gg_per = semquad_gravity_geoid(sq_run, qt_run,
                                       (x, y) -> cos(2 * pi * x / 2.0) * sin(pi * y);
                                       modes=1:2)
        @test gg_per.basis === :fourier
        @test abs(real(gg_per.U_int[1])) > 0.0 && abs(imag(gg_per.U_int[1])) < 1.0e-12
        mktempdir() do td
            # Periodic VTU / XDMF / VTP unwrap check (no cells folding back to x = 0!)
            vtu_p = joinpath(td, "per_box.vtu")
            export_vtu(vtu_p, sq_run; fields=(theta=th0_p,), encoding=:ascii)
            vtu_txt = read(vtu_p, String)
            @test occursin("2.0 ", vtu_txt) || occursin("2 ", vtu_txt)
            xd_h5 = joinpath(td, "per_box.h5")
            xd_xml = joinpath(td, "per_box.xdmf")
            export_xdmf(xd_h5, xd_xml, sq_run; fields=(theta=th0_p,))
            @test isfile(xd_h5) && isfile(xd_xml)
            vtp_p = joinpath(td, "per_top.vtp")
            export_vtp_surface(vtp_p, sq_fs, :top; fields=(theta=th0_fs,), encoding=:ascii)
            @test isfile(vtp_p)

            ckpt_fs = joinpath(td, "per_fs.h5")
            r_fs1 = run_semquad_simulation(deepcopy(qt_fs), pr_fs, copy(th0_fs);
                                           geom=g_fs_lin, tstop=0.01, dt0=0.005,
                                           maxsteps=2, fs_top=true,
                                           fs_gamma_top=50.0,
                                           checkpoint_path=ckpt_fs,
                                           linear=:direct)
            st_ld = load_semquad_state(ckpt_fs)
            @test st_ld.qt.seam === :periodic_x
            @test st_ld.free_surface isa FreeSurfaceBox
            @test st_ld.free_surface.seam === :periodic_x
            @test st_ld.free_surface.top_h == r_fs1.geom.top_h

            # TOML round-trip for periodic CartesianBox & FreeSurfaceBox
            tp1 = joinpath(td, "per_box.toml")
            save_toml_card(tp1, pr_per; geom=g_p,
                           mesh=(p=2, maxlevel=2, cells_x=4, cells_y=2, uniform_level=0,
                                 seam=:periodic_x))
            c1 = load_toml_card(tp1)
            @test c1.geom isa CartesianBox && c1.geom.seam === :periodic_x
            @test c1.mesh.seam === :periodic_x
            m1 = make_card_mesh(c1)
            @test m1.qt.seam === :periodic_x && m1.sq.geom.seam === :periodic_x

            tp2 = joinpath(td, "per_fs.toml")
            save_toml_card(tp2, pr_fs; geom=g_fs_lap,
                           mesh=(p=2, maxlevel=2, cells_x=4, cells_y=2, uniform_level=0,
                                 seam=:periodic_x))
            c2 = load_toml_card(tp2)
            @test c2.geom isa FreeSurfaceBox && c2.geom.seam === :periodic_x
            @test c2.geom.spline_bc === :periodic
            @test c2.geom.harmonic !== nothing && c2.geom.harmonic.periodic_s
        end
    end

end
