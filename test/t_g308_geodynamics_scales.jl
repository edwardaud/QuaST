# G308 (Stage V3): Geodynamic observables & SI scaling —
#   (a) MantleScales SI <-> nondimensional conversions, params_from_si
#       composite Hirth-Kohlstedt creep parity, eta_ref/latent scale tuples.
#   (b) Zhong et al. (1993) CBF normal stress & dynamic topography on
#       CartesianBox (analytic Stokes & plume convection) and PolarAnnulus.
#   (c) 2-D Cartesian (cosine/Fourier) & PolarAnnulus (cylindrical harmonic)
#       gravity/geoid anomalies on AMR meshes, Airy isostasy cancellation,
#       and flat-Earth curvature limit.
#   (d) Tackley (2000) surface plate-kinematic diagnostics (mobility, P_80
#       exact analytic benchmarks, plateness_l2, ridge/trench detection on
#       box and periodic PolarAnnulus ring).

using Test, LinearAlgebra, QuaST

@testset "G308 geodynamic observables (CBF topo, gravity/geoid, plateness) & MantleScales" begin
    # ------------------------------------------------------------------
    # (a) MantleScales & SI <-> nondimensional conversions
    # ------------------------------------------------------------------
    @testset "(a) MantleScales, bidirectional unit converters & params_from_si" begin
        @test_throws ArgumentError MantleScales(D=-1.0)
        @test_throws ArgumentError MantleScales(k=10.0, kappa=1.0e-6) # inconsistent

        sc = MantleScales(D=2.89e6, rho0=3300.0, g=9.81, alpha=3.0e-5,
                          cp=1250.0, kappa=1.0e-6, dT=2500.0, T_surf=300.0,
                          eta0=1.0e21)
        @test sc.k ≈ 3300.0 * 1250.0 * 1.0e-6
        @test rayleigh_number(sc) ≈ (3300.0 * 9.81 * 3.0e-5 * 2500.0 * 2.89e6^3) / (1.0e-6 * 1.0e21)
        @test dissipation_number(sc) ≈ (3.0e-5 * 9.81 * 2.89e6) / 1250.0
        sm = mantle_scale_summary(sc)
        @test sm.Ra ≈ rayleigh_number(sc)
        @test sm.Di ≈ dissipation_number(sc)
        @test sm.T0_nd ≈ 300.0 / 2500.0

        # Exact bidirectional round-trips (scalar & vector)
        for val in (0.0, 1.0, 42.5)
            @test Myr_to_nd(nd_to_Myr(val, sc), sc) ≈ val atol=1e-14
            @test cm_yr_to_nd(nd_to_cm_yr(val, sc), sc) ≈ val atol=1e-14
            @test K_to_nd(nd_to_K(val, sc), sc) ≈ val atol=1e-14
            @test MPa_to_nd(nd_to_MPa(val, sc), sc) ≈ val atol=1e-14
            @test mW_m2_to_nd(nd_to_mW_m2(val, sc), sc) ≈ val atol=1e-14
            @test km_to_nd(nd_to_km(val, sc), sc) ≈ val atol=1e-14
            @test Pa_s_to_nd(nd_to_Pa_s(val, sc), sc) ≈ val atol=1e-14
            @test mGal_to_si(si_to_mGal(val)) ≈ val atol=1e-14
        end
        @test K_to_nd([300.0, 2800.0], sc) ≈ [0.0, 1.0]
        @test nd_to_km([0.0, 0.5, 1.0], sc) ≈ [0.0, 1445.0, 2890.0]

        # Direct SI laboratory diffusion + dislocation creep parity (`:isostrain`)
        Ad_SI = 1.5e-15; Ed_SI = 3.0e5; Vd_SI = 4.0e-6; d_gr = 1.0e-3; m_gr = 3.0
        As_SI = 1.1e-16; Es_SI = 5.3e5; Vs_SI = 1.4e-5; n_cr = 3.5
        pr_si = params_from_si(sc; eta_law=:composite, comp_rule=:isostrain,
                               comp_Ad_SI=Ad_SI, comp_Ed_SI=Ed_SI, comp_Vd_SI=Vd_SI,
                               comp_As_SI=As_SI, comp_Es_SI=Es_SI, comp_Vs_SI=Vs_SI,
                               comp_n=n_cr, grain_size_SI=d_gr, grain_exp=m_gr,
                               H_SI=7.0e-12, G_SI=70.0e9,
                               eta_min_SI=1.0e16, eta_max_SI=1.0e25,
                               include_Di=true)
        pr_vp = params_from_si(sc; eta_law=:expT, deta_T=100.0,
                               yield_c_SI=20.0e6, yield_phi_deg=30.0,
                               eta_min_SI=1.0e18, eta_max_SI=1.0e25)
        @test pr_si.Ra ≈ rayleigh_number(sc)
        @test pr_si.Di ≈ dissipation_number(sc)
        @test pr_vp.yield_phi ≈ pi / 6.0
        @test nd_to_MPa(pr_vp.yield_c, sc) ≈ 20.0
        @test nd_to_MPa(pr_si.shear_modulus, sc) ≈ 7.0e4

        # Verify composite viscosity at T_K = 1600 K, depth = 500 km, edot = 1e-15 s^-1
        T_K = 1600.0; z_depth = 5.0e5; ed_SI = 1.0e-15
        T_nd = K_to_nd(T_K, sc)
        h_nd = 1.0 - z_depth / sc.D
        ed_nd = ed_SI / (sc.kappa / sc.D^2)
        eta_nd = eta_composite_at(T_nd, ed_nd, h_nd, pr_si)[1]
        P_SI = sc.rho0 * sc.g * z_depth
        inv_diff_SI = 2.0 * Ad_SI * (d_gr^(-m_gr)) * exp(-(Ed_SI + P_SI * Vd_SI) / (sc.R_gas * T_K))
        inv_disl_SI = 2.0 * (As_SI^(1.0 / n_cr)) * (ed_SI^((n_cr - 1.0) / n_cr)) *
                      exp(-(Es_SI + P_SI * Vs_SI) / (n_cr * sc.R_gas * T_K))
        eta_SI_exact = 1.0 / (inv_diff_SI + inv_disl_SI)
        @test nd_to_Pa_s(eta_nd, sc) ≈ eta_SI_exact rtol=1e-12

        # Seamless wiring into `eta_ref_scale` and `per_phase_latent`
        es = eta_ref_namedtuple(sc)
        @test es.rho == sc.rho0 && es.d == sc.D && es.kappa == sc.kappa
        ls = latent_scale_namedtuple(sc)
        pt410 = PhaseTransition(1.0 - 410e3 / sc.D, 0.02, 0.05, 0.5, 280.0, 0.5)
        pts_lat = per_phase_latent(Params(Ra=1.0, H=0.0), [pt410]; ls...)
        @test pts_lat[1].latent < 0.0 # exothermic 410 km transition
    end

    # ------------------------------------------------------------------
    # (b) Zhong et al. (1993) CBF Normal Stress & Dynamic Topography
    # ------------------------------------------------------------------
    @testset "(b) CBF normal stress & dynamic topography (box + PolarAnnulus)" begin
        # (b.1) Manufactured analytic Stokes flow on CartesianBox:
        #   ux = sin(pi x) cos(pi y), uz = -cos(pi x) sin(pi y), p = cos(pi x) cos(pi y), eta = 1
        #   div u = 0, -div(2 eps(u) - p I) = ( (2 pi^2 - pi) sin(pi x) cos(pi y),
        #                                       (-2 pi^2 - pi) cos(pi x) sin(pi y) )
        #   On top wall (y = 1, n = (0, +1)):
        #     sigma_nn = 2 duz/dy - p = (2*pi + 1) * cos(pi x)
        #     sigma_nt = dux/dy + duz/dx = 0
        fx_m = (x, y) -> (2.0 * pi^2 - pi) * sin(pi * x) * cos(pi * y)
        fz_m = (x, y) -> (-2.0 * pi^2 - pi) * cos(pi * x) * sin(pi * y)
        ux_ex = (x, y) -> sin(pi * x) * cos(pi * y)
        uz_ex = (x, y) -> -cos(pi * x) * sin(pi * y)
        snn_top_ex = x -> (2.0 * pi + 1.0) * cos(pi * x)

        errs = Float64[]
        for ncell in (4, 8)
            qt = Quadtree(2; cells_x=ncell, cells_y=ncell)
            ss = make_semstokes(qt, 2)
            u, pv, _, _, _ = solve_semquad_stokes_var(ss, qt, (x, y) -> 1.0,
                                                      fx_m, fz_m, ux_ex, uz_ex;
                                                      bc=:free, linear=:direct)
            ux = u[1:ss.su.N]; uz = u[(ss.su.N + 1):end]
            cbf = semquad_cbf_normal_stress(ss, qt, ux, uz, pv, (x, y) -> 1.0,
                                            fx_m, fz_m; wall=:top, remove_mean=true)
            ex_vals = [snn_top_ex(x) for x in cbf.x]
            err = norm(cbf.sigma_nn - ex_vals, Inf) / norm(ex_vals, Inf)
            push!(errs, err)
            # Lumped wall mass matrix isolates interior wall nodes from corner
            # side-wall reactions, giving machine-zero free-slip sigma_nt inside.
            cbf_l = semquad_cbf_normal_stress(ss, qt, ux, uz, pv, (x, y) -> 1.0,
                                              fx_m, fz_m; wall=:top, mass=:lumped,
                                              remove_mean=true)
            @test maximum(abs, cbf_l.sigma_nt[2:(end - 1)]) < 1.0e-10
        end
        @test errs[2] < 2.5e-3
        @test errs[2] < errs[1] / 3.8 # O(h^2) Q2/Q1 convergence

        # (b.2) Rising hot plume in CartesianBox: positive uplift over plume center x=0.5
        qt_p = Quadtree(2; cells_x=6, cells_y=6)
        ss_p = make_semstokes(qt_p, 2)
        pr_p = Params(Ra=1.0e4, H=0.0, eta_law=:const, eta_const=1.0)
        th_p = [0.2 * exp(-30.0 * ((x - 0.5)^2 + (y - 0.5)^2)) * sin(pi * y)
                for (x, y) in ss_p.su.coords]
        lvs_p = Set(ss_p.su.leaves)
        fx_p, fz_p = QuaST._semquad_buoyancy_load(pr_p, ss_p.su.geom,
                                                  (x, y) -> QuaST._semquad_eval_at(ss_p.su, th_p, x, y, lvs_p),
                                                  PhaseTransition[])
        u_p, pv_p, _, _, _ = solve_semquad_stokes_var(ss_p, qt_p, (x, y) -> 1.0,
                                                      fx_p, fz_p,
                                                      (x, y) -> 0.0, (x, y) -> 0.0;
                                                      bc=:free, linear=:direct)
        ux_p = u_p[1:ss_p.su.N]; uz_p = u_p[(ss_p.su.N + 1):end]
        topo_top = semquad_dynamic_topography(ss_p, qt_p, pr_p, th_p, ux_p, uz_p,
                                              pv_p, (x, y) -> 1.0; wall=:top)
        topo_bot = semquad_dynamic_topography(ss_p, qt_p, pr_p, th_p, ux_p, uz_p,
                                              pv_p, (x, y) -> 1.0; wall=:bottom)
        @test abs(dot(topo_top.w_node, topo_top.h)) < 1.0e-12
        # Peak uplift directly above hot plume (x = 0.5), subsidence at corners
        idx_mid = argmin(abs.(topo_top.x .- 0.5))
        @test topo_top.h[idx_mid] > 0.0
        @test topo_top.h[1] < 0.0 && topo_top.h[end] < 0.0
        # Hot rising plume also pulls CMB upward at x = 0.5 (positive h_bot)
        idx_mid_b = argmin(abs.(topo_bot.x .- 0.5))
        @test topo_bot.h[idx_mid_b] > 0.0
        # Dimensional scaling with MantleScales
        sc_p = MantleScales(D=2.89e6, rho0=3300.0, g=9.81, alpha=3.0e-5,
                            cp=1250.0, kappa=1.0e-6, dT=2500.0, eta0=1.0e21)
        topo_si = semquad_dynamic_topography(ss_p, qt_p, pr_p, th_p, ux_p, uz_p,
                                             pv_p, (x, y) -> 1.0; wall=:top,
                                             scale=sc_p)
        @test topo_si.units === :m
        expected_factor = (sc_p.eta0 * sc_p.kappa / sc_p.D^2) * pr_p.Ra / (sc_p.rho0 * sc_p.g)
        @test topo_si.h ≈ expected_factor .* topo_top.h rtol=1e-12

        # (b.3) PolarAnnulus periodic ring: hydrostatic exact mean & mode-4 plume uplift
        R0, R1 = 1.22, 2.22
        geom_a = PolarAnnulus(R0, R1, 2.0 * pi; seam=:periodic)
        qt_a = Quadtree(0; cells_x=2, cells_y=24, seam=:periodic)
        ss_a = make_semstokes(qt_a, 2; geom=geom_a)
        # Pure hydrostatic pressure p = +5.0, u = 0, f = 0 => sigma_nn = -5.0
        p_hyd = fill(5.0, ss_a.sp.N)
        cbf_hyd = semquad_cbf_normal_stress(ss_a, qt_a,
                                            zeros(ss_a.su.N), zeros(ss_a.su.N),
                                            p_hyd, (x, y) -> 1.0,
                                            (x, y) -> 0.0, (x, y) -> 0.0;
                                            wall=:top, remove_mean=false)
        @test abs(cbf_hyd.mean_sigma_nn - (-5.0)) < 1.0e-3
        @test maximum(abs.(cbf_hyd.sigma_nn .- (-5.0))) < 5.0e-3

        # Mode-4 thermal plumes on PolarAnnulus -> positive uplift at phi = 0, pi/2, pi, 3pi/2
        pr_a = Params(Ra=1.0e4, H=0.0, eta_law=:const, eta_const=1.0)
        th_a = [0.1 * cos(4.0 * atan(y, x)) * sin(pi * (hypot(x, y) - R0))
                for (x, y) in ss_a.su.coords]
        lvs_a = Set(ss_a.su.leaves)
        fx_a, fz_a = QuaST._semquad_buoyancy_load(pr_a, geom_a,
                                                  (x, y) -> QuaST._semquad_eval_at(ss_a.su, th_a, x, y, lvs_a),
                                                  PhaseTransition[])
        u_a, pv_a, _, _, _ = solve_semquad_stokes_var(ss_a, qt_a, (x, y) -> 1.0,
                                                      fx_a, fz_a,
                                                      (x, y) -> 0.0, (x, y) -> 0.0;
                                                      bc=:free, linear=:direct)
        ux_a = u_a[1:ss_a.su.N]; uz_a = u_a[(ss_a.su.N + 1):end]
        topo_a = semquad_dynamic_topography(ss_a, qt_a, pr_a, th_a, ux_a, uz_a,
                                            pv_a, (x, y) -> 1.0; wall=:top)
        @test abs(dot(topo_a.w_node, topo_a.h)) < 1.0e-11
        # Check positive correlation with cos(4 phi)
        c4 = [cos(4.0 * atan(topo_a.y[k], topo_a.x[k])) for k in eachindex(topo_a.x)]
        corr4 = dot(topo_a.w_node, topo_a.h .* c4) /
                sqrt(dot(topo_a.w_node, topo_a.h .^ 2) * dot(topo_a.w_node, c4 .^ 2))
        @test corr4 > 0.999
    end

    # ------------------------------------------------------------------
    # (c) 2-D Gravity & Geoid Anomalies (Cartesian AMR + PolarAnnulus)
    # ------------------------------------------------------------------
    @testset "(c) Gravity/geoid spectral accuracy on AMR, Airy isostasy & flat-Earth limit" begin
        # (c.1) Analytic single-mode density slab on a 2:1-balanced NON-UNIFORM AMR box
        qt_amr = Quadtree(2; cells_x=4, cells_y=4)
        refine!(qt_amr, (0, 1, 2))
        refine!(qt_amr, (0, 2, 1))
        balance!(qt_amr)
        sq_amr = make_semquad(qt_amr, 2)
        D_si = 2.89e6; Gg = 6.67430e-11; g0 = 9.81; drho0 = 50.0
        m_test = 2
        k_nd = m_test * pi / sq_amr.Lx
        k_si = k_nd / D_si
        drho_fn = (x, y) -> drho0 * cos(k_nd * x)
        gg = semquad_gravity_geoid(sq_amr, qt_amr, drho_fn;
                                   modes=1:4, basis=:cosine,
                                   G_grav=Gg, g=g0, D=D_si)
        U_exact = (2.0 * pi * Gg * drho0 / (k_si^2)) * (1.0 - exp(-k_nd))
        dg_exact = k_si * U_exact
        @test real(gg.U_int[m_test]) ≈ U_exact rtol=1e-10
        @test real(gg.gravity_m[m_test]) ≈ dg_exact rtol=1e-10
        @test real(gg.geoid_m[m_test]) ≈ U_exact / g0 rtol=1e-10
        @test abs(gg.U_int[1]) < 1.0e-12 * U_exact
        @test abs(gg.U_int[3]) < 1.0e-12 * U_exact

        # (c.2) Exact Airy Isostasy Cancellation (internal surface sheet + compensating h_top)
        # Thin load in top layer y in [0.999, 1.0] (thickness dz_phys = 1e-3 * D_si)
        # Mass per unit area Sigma = drho0 * dz_phys * cos(k_nd * x)
        # Compensating topography h_top = -(Sigma / drho_top) * cos(k_nd * x)
        drho_top = 3300.0
        dz_nd = 1.0e-3
        # Evaluate exact thin-sheet internal mass integral (mode m=1)
        k1_nd = pi / sq_amr.Lx
        # Use smooth Gaussian near top or exact exponential slab whose exact vertical
        # integral is I1 = drho0 * D_si * (1 - exp(-k1_nd)) / k1_nd -> exact compensation
        # by h_top = -(I1 / drho_top) * cos(k1_nd * x) gives EXACT zero geoid!
        I1_exact = drho0 * D_si * (1.0 - exp(-k1_nd)) / k1_nd
        h_comp = (x, y) -> -(I1_exact / drho_top) * cos(k1_nd * x)
        gg_iso = semquad_gravity_geoid(sq_amr, qt_amr, (x, y) -> drho0 * cos(k1_nd * x);
                                       modes=1:2, basis=:cosine,
                                       h_top=h_comp, drho_top=drho_top,
                                       G_grav=Gg, g=g0, D=D_si)
        @test abs(gg_iso.U_total[1]) / abs(gg_iso.U_int[1]) < 1.0e-10
        @test maximum(abs, gg_iso.geoid) / maximum(abs, gg_iso.geoid_int) < 1.0e-10

        # Check bottom CMB topography exact exp(-k_nd) attenuation
        h_bot_fn = (x, y) -> 1000.0 * cos(k1_nd * x)
        gg_cmb = semquad_gravity_geoid(sq_amr, qt_amr, (x, y) -> 0.0;
                                       modes=1:2, basis=:cosine,
                                       h_bot=h_bot_fn, drho_bot=4400.0,
                                       G_grav=Gg, g=g0, D=D_si)
        U_cmb_exact = (2.0 * pi * Gg / (k1_nd / D_si)) * 4400.0 * 1000.0 * exp(-k1_nd)
        @test real(gg_cmb.U_bot[1]) ≈ U_cmb_exact rtol=1e-10

        # (c.3) PolarAnnulus exact cylindrical harmonic formula
        R0, R1 = 1.22, 2.22
        geom_a = PolarAnnulus(R0, R1, 2.0 * pi; seam=:periodic)
        qt_a = Quadtree(1; cells_x=2, cells_y=12, seam=:periodic)
        sq_a = make_semquad(qt_a, 2; geom=geom_a)
        m_a = 3
        drho_ann = (x, y) -> drho0 * cos(m_a * atan(y, x))
        ht_ann = (x, y) -> 500.0 * cos(m_a * atan(y, x))
        gg_a = semquad_gravity_geoid(sq_a, qt_a, drho_ann;
                                     modes=1:4, basis=:cylindrical,
                                     h_top=ht_ann, drho_top=drho_top,
                                     G_grav=Gg, g=g0, D=D_si)
        # Exact radial integral: int_{R0}^{R1} (r/R1)^m * r dr = R1^2/(m+2)*(1 - (R0/R1)^(m+2))
        rad_int = (R1^2 / (m_a + 2)) * (1.0 - (R0 / R1)^(m_a + 2))
        U_int_a_ex = (2.0 * pi * Gg / m_a) * (D_si^2) * drho0 * rad_int
        U_top_a_ex = (2.0 * pi * Gg / m_a) * (D_si * R1) * drho_top * 500.0
        @test real(gg_a.U_int[m_a]) ≈ U_int_a_ex rtol=1e-6
        @test real(gg_a.U_top[m_a]) ≈ U_top_a_ex rtol=1e-6
        @test abs(imag(gg_a.U_int[m_a])) < 1.0e-10 * U_int_a_ex

        # (c.4) Flat-Earth curvature limit of PolarAnnulus -> CartesianBox as R0, R1 -> Inf
        R_big0 = 200.0; R_big1 = 201.0; m_big = 200
        geom_fe = PolarAnnulus(R_big0, R_big1, 2.0 * pi; seam=:periodic)
        qt_fe = Quadtree(0; cells_x=2, cells_y=24, seam=:periodic)
        # Use m = 4 on R = 200..201 -> k_eff = 4 / 201 (well resolved on 24 angular cells!)
        m_fe = 4
        sq_fe = make_semquad(qt_fe, 2; geom=geom_fe)
        k_fe = m_fe / R_big1
        gg_fe = semquad_gravity_geoid(sq_fe, qt_fe, (x, y) -> drho0 * cos(m_fe * atan(y, x));
                                      modes=[m_fe], basis=:cylindrical,
                                      h_top=(x, y) -> 100.0 * cos(m_fe * atan(y, x)),
                                      drho_top=drho_top,
                                      G_grav=Gg, g=g0, D=1.0)
        U_int_flat = (2.0 * pi * Gg * drho0 / (k_fe^2)) * (1.0 - exp(-k_fe))
        U_top_flat = (2.0 * pi * Gg / k_fe) * drho_top * 100.0
        @test real(gg_fe.U_int[1]) ≈ U_int_flat rtol=1.0e-2
        @test real(gg_fe.U_top[1]) ≈ U_top_flat rtol=1.0e-6
    end

    # ------------------------------------------------------------------
    # (d) Surface Plate-Kinematic Diagnostics (Tackley 2000)
    # ------------------------------------------------------------------
    @testset "(d) Plate kinematics: mobility, analytic P_80 & trench/ridge detection" begin
        qt = Quadtree(0; cells_x=12, cells_y=12)
        sq = make_semquad(qt, 2)
        uz0 = zeros(Float64, sq.N)

        # (d.1) Uniform shear u_x(x) = x => |du_x/dx| = 1 => P_80 = 0, P_l2 = 0
        ux_unif = [x for (x, _) in sq.coords]
        pd_u = semquad_plate_diagnostics(sq, qt, ux_unif, uz0; wall=:top)
        @test abs(pd_u.plateness_80) < 1.0e-12
        @test abs(pd_u.plateness_l2) < 1.0e-12
        @test pd_u.mobility ≈ 1.0 rtol=1e-12

        # (d.2) Sinusoidal velocity u_x(x) = sin(pi x) on [0, 1]
        # Exact Tackley (2000) P_80 = 1 - (2/pi)*asin(0.8)/0.8 ≈ 0.26208191
        ux_sin = [sin(pi * x) for (x, _) in sq.coords]
        pd_s = semquad_plate_diagnostics(sq, qt, ux_sin, uz0; wall=:top)
        p80_exact = 1.0 - (2.0 / pi) * asin(0.8) / 0.8
        @test abs(pd_s.plateness_80 - p80_exact) < 5.0e-3
        @test pd_s.peak_divergence ≈ pi rtol=1e-2
        @test pd_s.peak_convergence ≈ pi rtol=1e-2
        @test pd_s.ridge_location.x < 0.05
        @test pd_s.trench_location.x > 0.95

        # (d.3) Idealized two rigid plates diverging at narrow ridge x = 0.5
        ux_pl = [tanh((x - 0.5) / 0.025) for (x, _) in sq.coords]
        pd_pl = semquad_plate_diagnostics(sq, qt, ux_pl, uz0; wall=:top)
        @test pd_pl.plateness_80 > 0.85
        @test pd_pl.plateness_l2 > 0.80
        @test pd_pl.ridge_count == 1
        @test pd_pl.trench_count == 0
        @test abs(pd_pl.ridge_location.x - 0.5) < 0.03

        # (d.4) Periodic PolarAnnulus ring with 2 rigid hemispherical plates:
        # u_phi(phi) = tanh(sin(phi) / 0.06) -> ridge at phi = 0 (seam wrap!), trench at phi = pi
        R0, R1 = 1.22, 2.22
        geom_a = PolarAnnulus(R0, R1, 2.0 * pi; seam=:periodic)
        qt_a = Quadtree(0; cells_x=2, cells_y=32, seam=:periodic)
        sq_a = make_semquad(qt_a, 2; geom=geom_a)
        ux_a = Vector{Float64}(undef, sq_a.N)
        uz_a = Vector{Float64}(undef, sq_a.N)
        for g in 1:sq_a.N
            x, y = sq_a.coords[g]
            phi = atan(y, x)
            uphi = tanh(sin(phi) / 0.08)
            # e_phi = (-sin(phi), cos(phi))
            ux_a[g] = -uphi * sin(phi)
            uz_a[g] =  uphi * cos(phi)
        end
        pd_a = semquad_plate_diagnostics(sq_a, qt_a, ux_a, uz_a; wall=:top)
        @test pd_a.plateness_80 > 0.70
        @test pd_a.mobility > 0.9
        # Periodic wrap-around merges the ridge straddling phi = 0 / 2*pi into 1 ridge!
        @test pd_a.ridge_count == 1
        @test pd_a.trench_count == 1
        @test pd_a.peak_divergence > 5.0
        @test pd_a.peak_convergence > 5.0
    end
end
