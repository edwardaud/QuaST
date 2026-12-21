# G307 (Stage V2): Multi-lithology independent material model (`MaterialSpec` /
# `MaterialModel`), spatially/temperature-varying conductivity `k_fun`,
# radiogenic heating `H_fun(x, y, t)`, shear modulus `G_fun(x, y)`, and
# particle-borne history variables (`chi_p`, Maxwell stress `(txx_p, tyy_p, txy_p)`)
# with additive HDF5 checkpoint/restart.

using Test, LinearAlgebra, QuaST

@testset "G307 multi-lithology materials, variable k/H/G, and particle history" begin
    # ------------------------------------------------------------------
    # (a) MaterialSpec & MaterialModel constitutive & averaging contracts
    # ------------------------------------------------------------------
    @testset "(a) MaterialSpec & MaterialModel averaging and composite+yield" begin
        @test_throws ArgumentError MaterialSpec(eta_law=:bogus)
        @test_throws ArgumentError MaterialSpec(k=0.0)
        @test_throws ArgumentError MaterialSpec(shear_modulus=-1.0)
        @test_throws ArgumentError MaterialSpec(yield_c=1.0) # needs finite eta_min
        @test_throws ArgumentError MaterialModel(MaterialSpec[])

        m_mantle = MaterialSpec(name="mantle", eta_law=:const, eta_const=10.0,
                                k=2.0, H=0.5, B=0.0, shear_modulus=0.0)
        m_crust = MaterialSpec(name="crust", eta_law=:const, eta_const=40.0,
                               k=4.0, H=3.5, B=-0.4, shear_modulus=100.0)
        @test_throws ArgumentError MaterialModel([m_mantle, m_crust]; eta_averaging=:median)

        # Background + 1 compositional field (`nmat == nC + 1`)
        w = material_weights([0.25], 2)
        @test w ≈ [0.75, 0.25]
        # Partition-of-unity (`nmat == nC`)
        w2 = material_weights([0.6, 0.4], 2)
        @test w2 ≈ [0.6, 0.4]
        @test_throws ArgumentError material_weights([0.5], 3)

        mm_arith = MaterialModel([m_mantle, m_crust];
                                 eta_averaging=:arithmetic, k_averaging=:arithmetic,
                                 G_averaging=:arithmetic)
        mm_harm = MaterialModel([m_mantle, m_crust];
                                eta_averaging=:harmonic, k_averaging=:harmonic,
                                G_averaging=:harmonic)
        mm_geom = MaterialModel([m_mantle, m_crust];
                                eta_averaging=:geometric, k_averaging=:geometric,
                                G_averaging=:geometric)

        @test material_mix_eta(mm_arith, w, 0.5, 0.5, 1.0, 0.0) ≈ 0.75 * 10.0 + 0.25 * 40.0
        @test material_mix_eta(mm_harm, w, 0.5, 0.5, 1.0, 0.0) ≈ 1.0 / (0.75 / 10.0 + 0.25 / 40.0)
        @test material_mix_eta(mm_geom, w, 0.5, 0.5, 1.0, 0.0) ≈ exp(0.75 * log(10.0) + 0.25 * log(40.0))

        @test material_mix_k(mm_arith, w) ≈ 0.75 * 2.0 + 0.25 * 4.0
        @test material_mix_k(mm_harm, w) ≈ 1.0 / (0.75 / 2.0 + 0.25 / 4.0)
        @test material_mix_k(mm_geom, w) ≈ exp(0.75 * log(2.0) + 0.25 * log(4.0))
        @test material_mix_H(mm_arith, w) ≈ 0.75 * 0.5 + 0.25 * 3.5
        @test material_mix_B(mm_arith, w) ≈ -0.1

        # Mixed viscous (G=0, rigid compliance 1/G=0) + viscoelastic (G=100)
        # Maxwell compliance mixing: G_eff = G_active / w_el = 100 / 0.25 = 400
        # so G_eff -> +Inf smoothly as w_el -> 0+ without a soft lubricating layer.
        @test material_mix_G(mm_harm, [1.0, 0.0]) == 0.0
        @test material_mix_G(mm_harm, [0.0, 1.0]) ≈ 100.0
        @test material_mix_G(mm_harm, w) ≈ 400.0
        @test material_mix_G(mm_geom, w) ≈ 400.0
        @test material_mix_G(mm_arith, w) ≈ 400.0
        @test material_mix_G(mm_harm, [1.0 - 1.0e-6, 1.0e-6]) ≈ 1.0e8 rtol=1e-10

        # Composite creep + Drucker-Prager yielding + strain weakening on one MaterialSpec
        m_vp = MaterialSpec(name="lith", eta_law=:composite,
                            comp_Ad=1.0, comp_Ed=2.0, comp_As=0.5, comp_Es=2.0,
                            comp_n=3.0, eta_T0=0.5,
                            eta_min=1.0e-3, eta_max=1.0e4,
                            yield_c=2.0, yield_phi=0.0,
                            weak_f=0.25, weak_eps_ref=0.5, weak_mode=:linear)
        e_low = material_eta(m_vp, 0.5, 0.5, 1.0e-4, 0.0, 0.0)
        e_high = material_eta(m_vp, 0.5, 0.5, 100.0, 0.0, 0.0)
        e_weak = material_eta(m_vp, 0.5, 0.5, 100.0, 0.0, 1.0)
        @test e_high ≈ 2.0 / (2.0 * 100.0) rtol=1e-12
        @test e_weak ≈ (0.25 * 2.0) / (2.0 * 100.0) rtol=1e-12
        @test e_low > e_high
        @test material_plastic_strain_rate(m_vp, 0.5, 0.5, 1.0e-4, 0.0, 0.0) == 0.0
        @test material_plastic_strain_rate(m_vp, 0.5, 0.5, 100.0, 0.0, 0.0) == 100.0
    end

    # ------------------------------------------------------------------
    # (b) Discontinuous layered k(y), variable H(x,y), T-dep k(T), Neumann/Robin
    # ------------------------------------------------------------------
    @testset "(b) Layered k(y), variable H(x,y,t), T-dep k(T) & exact CBF balance" begin
        qt = Quadtree(2; cells_x=4, cells_y=4) # 4x4 leaves -> interface aligns exactly at y = 0.5
        sq = make_semquad(qt, 2)
        ux0 = zeros(Float64, sq.N)
        uz0 = zeros(Float64, sq.N)

        # (b.1) Exact 1-D two-layer conduction: k1=1 (y<0.5), k2=3 (y>0.5), H=0
        # Exact solution: q = 2*k1*k2/(k1+k2) = 1.5, T(0.5) = k1/(k1+k2) = 0.25
        k1, k2 = 1.0, 3.0
        q_exact = 2.0 * k1 * k2 / (k1 + k2)
        T_mid_exact = k1 / (k1 + k2)
        k_layer = (x, y) -> y < 0.5 ? k1 : k2
        pr_lay = Params(Ra=0.0, H=0.0, k_fun=k_layer)
        # Steady solve via huge dt (1/dt ~ 0)
        th_lay = solve_semquad_energy(sq, qt, pr_lay, zeros(sq.N), zeros(sq.N),
                                      ux0, uz0, 1.0e12, 1.0e12, true)
        max_T_err = 0.0
        for g in 1:sq.N
            y = sq.coords[g][2]
            T_num = Tbar(y, 0.0) + th_lay[g]
            T_ex = y <= 0.5 ? (1.0 - q_exact * y / k1) : (q_exact * (1.0 - y) / k2)
            max_T_err = max(max_T_err, abs(T_num - T_ex))
        end
        @test max_T_err < 1.0e-11
        @test abs((Tbar(0.5, 0.0) + semquad_eval(sq, th_lay, 0.5, 0.5)) - T_mid_exact) < 1.0e-11

        nt_cbf, nb_cbf = semquad_nu_cbf(sq, qt, pr_lay, th_lay, ux0, uz0)
        nt_w, nb_w = semquad_nu_walls(sq, qt, th_lay, pr_lay)
        @test abs(nt_cbf - q_exact) < 1.0e-10
        @test abs(nb_cbf - q_exact) < 1.0e-10
        @test abs(nt_w - q_exact) < 1.0e-10
        @test abs(nb_w - q_exact) < 1.0e-10

        # (b.2) Spatially varying k(x,y) AND H(x,y) -> exact steady global balance
        # (-s_top) - (+s_bot) == int_Omega H(x,y) dV on CartesianBox AND PolarAnnulus
        k_xy = (x, y) -> 1.0 + 0.5 * y + 0.2 * cos(pi * x)
        H_xy = (x, y) -> 2.0 * (1.0 - y) + 0.5 * sin(pi * x)
        pr_vkh = Params(Ra=0.0, H=0.0, k_fun=k_xy, H_fun=H_xy)
        th_vkh = solve_semquad_energy(sq, qt, pr_vkh, zeros(sq.N), zeros(sq.N),
                                      ux0, uz0, 1.0e12, 1.0e12, true)
        s_top = semquad_cbf_theta_flux(sq, qt, pr_vkh, th_vkh, ux0, uz0; wall=:top)
        s_bot = semquad_cbf_theta_flux(sq, qt, pr_vkh, th_vkh, ux0, uz0; wall=:bottom)
        # int_0^1 int_0^1 (2(1-y) + 0.5 sin(pi x)) dx dy = 1.0 + 1.0/pi
        H_int_box = 1.0 + 1.0 / pi
        @test abs((-s_top - s_bot) - H_int_box) < 1.0e-10

        # PolarAnnulus periodic ring with variable k(x,y) and H(x,y)
        R0, R1 = 1.22, 2.22
        geom_a = PolarAnnulus(R0, R1, 2.0 * pi; seam=:periodic)
        qt_a = Quadtree(1; cells_x=2, cells_y=8, seam=:periodic)
        sq_a = make_semquad(qt_a, 2; geom=geom_a)
        ux_a = zeros(Float64, sq_a.N); uz_a = zeros(Float64, sq_a.N)
        k_ann = (x, y) -> 1.0 + 0.4 * (hypot(x, y) - R0)
        H_ann = (x, y) -> 1.5 + 0.3 * (hypot(x, y) - R0)
        pr_ann = Params(Ra=0.0, H=0.0, k_fun=k_ann, H_fun=H_ann)
        th_ann = solve_semquad_energy(sq_a, qt_a, pr_ann, zeros(sq_a.N), zeros(sq_a.N),
                                      ux_a, uz_a, 1.0e12, 1.0e12, true)
        st_a = semquad_cbf_theta_flux(sq_a, qt_a, pr_ann, th_ann, ux_a, uz_a; wall=:top)
        sb_a = semquad_cbf_theta_flux(sq_a, qt_a, pr_ann, th_ann, ux_a, uz_a; wall=:bottom)
        # int_{R0}^{R1} 2*pi*r*(1.5 + 0.3*(r-R0)) dr
        H_int_ann = 2.0 * pi * (1.5 * 0.5 * (R1^2 - R0^2) +
                                0.3 * ((R1^3 - R0^3) / 3.0 - 0.5 * R0 * (R1^2 - R0^2)))
        @test abs((-st_a - sb_a) - H_int_ann) < 1.0e-8

        # (b.3) Variable k with Neumann (:flux) bottom wall: k(y) = 1 + y,
        # outward flux -k dT/dn = qwall_bot = -1.0 (heat entering from below), T_top = 0.
        # Exact: -(1+y) dT/dy = +1 => T(y) = log(2 / (1 + y)), T(0) = log(2)
        pr_flx = Params(Ra=0.0, H=0.0, k_fun=(x, y) -> 1.0 + y,
                        bot_thermal=:flux, qwall_bot=-1.0,
                        top_thermal=:fixed, Twall_top=0.0)
        th_flx = solve_semquad_energy(sq, qt, pr_flx, zeros(sq.N), zeros(sq.N),
                                      ux0, uz0, 1.0e12, 1.0e12, true)
        T_bot_flx = Tbar(0.0, 0.0) + semquad_eval(sq, th_flx, 0.5, 0.0)
        @test abs(T_bot_flx - log(2.0)) < 1.0e-4

        # (b.4) Temperature-dependent conductivity k(x, y, T) = 1 + 0.5*T
        # Exact 1-D steady solution: T(y) = -2 + sqrt(4 + 5*(1 - y))
        pr_kT = Params(Ra=0.0, H=0.0, k_fun=(x, y, T) -> 1.0 + 0.5 * T)
        th_kT = zeros(Float64, sq.N)
        for _ in 1:15
            th_kT = solve_semquad_energy(sq, qt, pr_kT, th_kT, th_kT,
                                         ux0, uz0, 1.0e12, 1.0e12, true)
        end
        T_mid_kT = Tbar(0.5, 0.0) + semquad_eval(sq, th_kT, 0.5, 0.5)
        @test abs(T_mid_kT - (-2.0 + sqrt(6.5))) < 1.0e-5

        # (b.5) Time-dependent H_fun(x, y, t) + variable k_fun on Picard vs Newton-MG
        qt_n = Quadtree(2; cells_x=4, cells_y=4)
        sq_n = make_semquad(qt_n, 2)
        th0_n = [0.05 * cos(pi * x) * sin(pi * y) for (x, y) in sq_n.coords]
        pr_tH = Params(Ra=1.0e3, H=0.0, eta_law=:expT, deta_T=5.0,
                       k_fun=(x, y) -> 1.0 + 0.4 * y,
                       H_fun=(x, y, t) -> 3.0 * exp(-50.0 * t) * (1.0 - 0.5 * y))
        r_pic = run_semquad_simulation(deepcopy(qt_n), pr_tH, copy(th0_n);
                                       p=2, dt0=2.0e-4, tstop=6.0e-4, maxsteps=3,
                                       maxpic=20, pic_tol=1.0e-10, linear=:direct)
        r_nmg = run_semquad_simulation(deepcopy(qt_n), pr_tH, copy(th0_n);
                                       p=2, dt0=2.0e-4, tstop=6.0e-4, maxsteps=3,
                                       maxpic=10, pic_tol=1.0e-10,
                                       pic_mode=:newton, linear=:mg)
        @test norm(r_nmg.theta - r_pic.theta) / norm(r_pic.theta) < 1.0e-6
        @test norm(r_nmg.ux - r_pic.ux) / max(norm(r_pic.ux), 1e-12) < 1.0e-6
        pr_noH = Params(Ra=1.0e3, H=0.0, eta_law=:expT, deta_T=5.0,
                        k_fun=(x, y) -> 1.0 + 0.4 * y)
        r_noH = run_semquad_simulation(deepcopy(qt_n), pr_noH, copy(th0_n);
                                       p=2, dt0=2.0e-4, tstop=6.0e-4, maxsteps=3,
                                       maxpic=20, pic_tol=1.0e-10, linear=:direct)
        @test r_pic.history[end][6] > r_noH.history[end][6]
    end

    # ------------------------------------------------------------------
    # (c) Spatially varying shear modulus G_fun(x, y): elastic lid / viscous mantle
    # ------------------------------------------------------------------
    @testset "(c) Spatially varying shear modulus G_fun(x, y)" begin
        # Direct vector-G kernel checks
        txx0 = [1.0, 2.0, 3.0]; tyy0 = [-1.0, -2.0, -3.0]; txy0 = [0.5, 0.5, 0.5]
        eta_v = [1.0, 1.0, 1.0]
        G_v = [0.0, 10.0, 100.0]
        sx, sy, sz = maxwell_force_stress(txx0, tyy0, txy0, eta_v, 0.05, G_v)
        @test sx[1] == 0.0 && sy[1] == 0.0 && sz[1] == 0.0
        @test sx[2] ≈ (1.0 / (1.0 + 0.5)) * 2.0
        @test sx[3] ≈ (1.0 / (1.0 + 5.0)) * 3.0

        reg = QuaST.maxwell_regime(eta_v, 0.05, G_v)
        @test reg.effective_max ≈ 1.0 # node 1 is purely viscous
        @test reg.effective_min ≈ 1.0 / (1.0 + 1.0 / 0.5) # node 2 (G*dt = 0.5)

        # Coupled elastic lid (y > 0.5, G = 200) over purely viscous mantle (y <= 0.5, G = 0)
        qt = Quadtree(2; cells_x=4, cells_y=4)
        sq = make_semquad(qt, 2)
        th0 = [0.05 * cos(pi * x) * sin(pi * y) for (x, y) in sq.coords]
        G_lid = (x, y) -> y > 0.5 ? 200.0 : 0.0
        pr_ve = Params(Ra=1.0e3, H=0.0, eta_law=:expT, deta_T=10.0,
                       G_fun=G_lid, maxwell_corotation=:exact)
        r_pic = run_semquad_simulation(deepcopy(qt), pr_ve, copy(th0);
                                       p=2, dt0=5.0e-4, tstop=1.5e-3, maxsteps=3,
                                       maxpic=15, pic_tol=1.0e-9, linear=:direct,
                                       regime_report=false, corotation_guard=false)
        r_ndir = run_semquad_simulation(deepcopy(qt), pr_ve, copy(th0);
                                        p=2, dt0=5.0e-4, tstop=1.5e-3, maxsteps=3,
                                        maxpic=10, pic_tol=1.0e-9,
                                        pic_mode=:newton, linear=:direct,
                                        regime_report=false, corotation_guard=false)
        r_nmg = run_semquad_simulation(deepcopy(qt), pr_ve, copy(th0);
                                       p=2, dt0=5.0e-4, tstop=1.5e-3, maxsteps=3,
                                       maxpic=10, pic_tol=1.0e-9,
                                       pic_mode=:newton, linear=:mg,
                                       regime_report=false, corotation_guard=false)
        @test r_pic.txx !== nothing
        visc_ids = [g for g in 1:sq.N if sq.coords[g][2] <= 0.5]
        el_ids = [g for g in 1:sq.N if sq.coords[g][2] > 0.5]
        @test all(g -> r_pic.txx[g] == 0.0 && r_pic.tyy[g] == 0.0 && r_pic.txy[g] == 0.0, visc_ids)
        @test maximum(abs, r_pic.txx[el_ids]) > 0.0
        # Exact Newton-MG vs Newton-direct parity
        @test norm(r_nmg.theta - r_ndir.theta) / norm(r_ndir.theta) < 1.0e-8
        @test norm(r_nmg.txx - r_ndir.txx) / maximum(abs, r_ndir.txx) < 1.0e-8
        # Newton vs Picard close agreement (Newton freezes elastic factor a at start-of-step eta)
        @test norm(r_nmg.theta - r_pic.theta) / norm(r_pic.theta) < 1.0e-4
        @test norm(r_nmg.txx - r_pic.txx) / maximum(abs, r_pic.txx) < 5.0e-3
    end

    # ------------------------------------------------------------------
    # (d) Particle-borne history (chi_p, tau_p): co-rotation, zero diffusion,
    #     coupled MaterialModel + AMR + additive HDF5 checkpoint/restart
    # ------------------------------------------------------------------
    @testset "(d) Particle-borne history: exact co-rotation, zero diffusion, AMR & restart" begin
        # (d.1) Exact co-rotation under rigid-body rotation preserves Frobenius norm & trace
        qt = Quadtree(2; cells_x=2, cells_y=2)
        sq = make_semquad(qt, 2)
        Omega = 2.0 * pi
        ux_rot = [-Omega * (y - 0.5) for (_, y) in sq.coords]
        uz_rot = [ Omega * (x - 0.5) for (x, _) in sq.coords]
        sw_rot = init_tracers(sq, (x, y) -> 1.0; per_leaf=4, placement=:regular,
                              track_stress=true)
        # Seed pure uniaxial deviatoric stress along x: txx = +1, tyy = -1, txy = 0
        fill!(sw_rot.txx, 1.0)
        fill!(sw_rot.tyy, -1.0)
        fill!(sw_rot.txy, 0.0)
        # 4 steps of dt = 0.0625 => total angle = Omega * 0.25 = pi/2 (90 deg CCW)
        # After 90 deg CCW rotation, x-axis maps to y-axis => txx -> -1, tyy -> +1, txy -> 0!
        dt_r = 0.0625
        for _ in 1:4
            advance_tracer_stress!(sw_rot, sq, ux_rot, uz_rot, dt_r, 1.0e14, 1.0;
                                   corotation=:exact)
        end
        frob = sqrt.(sw_rot.txx .^ 2 .+ sw_rot.tyy .^ 2 .+ 2.0 .* sw_rot.txy .^ 2)
        @test maximum(abs.(frob .- sqrt(2.0))) < 1.0e-11
        @test maximum(abs.(sw_rot.txx .+ sw_rot.tyy)) < 1.0e-13
        @test maximum(abs.(sw_rot.txx .- (-1.0))) < 1.0e-11
        @test maximum(abs.(sw_rot.tyy .- ( 1.0))) < 1.0e-11
        @test maximum(abs.(sw_rot.txy)) < 1.0e-11

        # (d.2) Zero numerical diffusion of particle-borne chi under pure advection + AMR
        sw_adv = init_tracers(sq, (x, y) -> (0.25 <= x <= 0.55 ? 1.0 : 0.0);
                              per_leaf=9, placement=:regular,
                              track_chi=true, track_stress=true)
        for k in eachindex(sw_adv.x)
            sw_adv.chi[k] = (0.25 <= sw_adv.x[k] <= 0.55) ? 1.0 : 0.0
            sw_adv.txx[k] = sw_adv.chi[k] * 5.0
        end
        ux_tr = fill(0.5, sq.N)
        uz_tr = zeros(Float64, sq.N)
        advect_tracers!(sw_adv, sq, ux_tr, uz_tr, 0.2; scheme=:rk2)
        # Exact binary values preserved with zero diffusion
        @test all(v -> v == 0.0 || v == 1.0, sw_adv.chi)
        @test all(v -> v == 0.0 || v == 5.0, sw_adv.txx)
        # Refine mesh & run population control -> bounds still exact
        qt_ref = deepcopy(qt)
        refine!(qt_ref, (0, 1, 1))
        balance!(qt_ref)
        @test length(qt_ref.leaves) == 7
        sq_ref = make_semquad(qt_ref, 2)
        relocate_tracers!(sw_adv, sq_ref)
        control_tracer_population!(sw_adv, sq_ref; min_per_leaf=4, max_per_leaf=16)
        @test all(v -> v == 0.0 || v == 1.0, sw_adv.chi)
        chi_proj = project_tracer_property_to_semquad(sw_adv, sw_adv.chi, sq_ref, qt_ref;
                                                      clamp_bounds=(0.0, 1.0))
        @test minimum(chi_proj) >= 0.0 && maximum(chi_proj) <= 1.0

        # (d.3) Coupled MaterialModel + particle-borne chi & Maxwell stress + AMR + HDF5 restart
        m_mantle = MaterialSpec(name="mantle", eta_law=:expT, deta_T=5.0,
                                eta_min=1.0e-3, eta_max=1.0e4,
                                k=1.0, H=0.0, B=0.0, shear_modulus=0.0)
        m_crust = MaterialSpec(name="crust", eta_law=:composite,
                               comp_Ad=1.0, comp_Ed=2.0, comp_As=1.0, comp_Es=2.0,
                               comp_n=2.0, eta_T0=0.5,
                               eta_min=1.0e-3, eta_max=1.0e4,
                               yield_c=1.0, yield_phi=0.0,
                               weak_f=0.5, weak_eps_ref=1.0e-2, weak_mode=:rate,
                               k=1.5, H=2.0, B=-0.1, shear_modulus=50.0)
        mm = MaterialModel([m_mantle, m_crust];
                           eta_averaging=:geometric, k_averaging=:harmonic,
                           G_averaging=:arithmetic)

        qt_c = Quadtree(2; cells_x=4, cells_y=4)
        sq_c = make_semquad(qt_c, 2)
        th0_c = [0.08 * cos(pi * x) * sin(pi * y) for (x, y) in sq_c.coords]
        sw_c = init_tracers(sq_c, (x, y) -> y > 0.7 ? 1.0 : 0.0;
                            per_leaf=9, placement=:regular,
                            names=["crust"], track_chi=true, track_stress=true)
        pr_c = Params(Ra=5.0e3, H=0.0, eta_law=:expT, deta_T=5.0,
                      maxwell_corotation=:exact)

        mktempdir() do dir
            ck = joinpath(dir, "v2_coupled.h5")
            # Run 4 uninterrupted steps (AMR on step 2), checkpointing at step 2
            res_full = run_semquad_simulation(deepcopy(qt_c), pr_c, copy(th0_c);
                                              p=2, dt0=2.0e-4, tstop=8.0e-4, maxsteps=4,
                                              amr_every=2, refine_frac=0.25,
                                              tracers=copy(sw_c),
                                              material_model=mm,
                                              tracer_history_weak=true,
                                              tracer_history_stress=true,
                                              tracer_min_per_leaf=4,
                                              tracer_max_per_leaf=25,
                                              linear=:direct,
                                              regime_report=false, corotation_guard=false)
            res_p1 = run_semquad_simulation(deepcopy(qt_c), pr_c, copy(th0_c);
                                            p=2, dt0=2.0e-4, tstop=4.0e-4, maxsteps=2,
                                            amr_every=2, refine_frac=0.25,
                                            tracers=copy(sw_c),
                                            material_model=mm,
                                            tracer_history_weak=true,
                                            tracer_history_stress=true,
                                            tracer_min_per_leaf=4,
                                            tracer_max_per_leaf=25,
                                            checkpoint_path=ck,
                                            linear=:direct,
                                            regime_report=false, corotation_guard=false)
            st = load_semquad_state(ck)
            @test st.format_version == CHECKPOINT_FORMAT_VERSION
            @test st.tracers !== nothing
            @test st.tracers.chi !== nothing && length(st.tracers.chi) == length(st.tracers)
            @test st.tracers.txx !== nothing && length(st.tracers.txx) == length(st.tracers)

            res_p2 = run_semquad_simulation(deepcopy(qt_c), pr_c, copy(th0_c);
                                            p=2, dt0=2.0e-4, tstop=8.0e-4, maxsteps=4,
                                            amr_every=2, refine_frac=0.25,
                                            material_model=mm,
                                            tracer_history_weak=true,
                                            tracer_history_stress=true,
                                            tracer_min_per_leaf=4,
                                            tracer_max_per_leaf=25,
                                            restart_from=ck,
                                            linear=:direct,
                                            regime_report=false, corotation_guard=false)

            @test res_full.weak == true
            @test res_full.chi !== nothing && all(v -> 0.0 <= v <= 1.0, res_full.chi)
            @test maximum(res_full.tracers.chi) > 0.0
            @test maximum(abs, res_full.tracers.txx) > 0.0
            # Exact restart parity for temperature, composition, and particle history
            @test norm(res_p2.theta - res_full.theta) < 1.0e-12
            @test norm(res_p2.tracers.chi - res_full.tracers.chi) < 1.0e-12
            @test norm(res_p2.tracers.txx - res_full.tracers.txx) < 1.0e-12
            @test norm(res_p2.tracers.tyy - res_full.tracers.tyy) < 1.0e-12
            @test norm(res_p2.tracers.txy - res_full.tracers.txy) < 1.0e-12
        end
    end
end
