# G317: Five modern community geodynamics benchmarks (Stage X2, Campaign V4):
#   1. Hager & O'Connell (1981) / Richards & Hager (1984):
#      2-D Cartesian dynamic topography & geoid response kernels (isoviscous
#      and 30x layered viscosity jump) on horizontally periodic CartesianBox
#      vs exact 4x4 Stokes propagator-matrix oracle.
#   2. Crameri et al. (2012, GJI 189:38-54) Case 2:
#      Rising buoyant plume beneath a 100 km viscous lithosphere using true ALE
#      FreeSurfaceBox + implicit FSSA (resolution & dt ladder).
#   3. Schmeling et al. (2008, PEPI 171:198-223) Case 1:
#      Spontaneous free subduction of a 100 km dense viscous slab with true ALE
#      FreeSurfaceBox (slab tip trajectory, trench depression, harmonic >
#      geometric > arithmetic viscosity-averaging hierarchy).
#   4. Spiegelman, May & Wilson (2016, G3 17:2291-2310) / Kaus (2010):
#      Viscoplastic brick shear-band benchmark (conjugate dip angle vs
#      Coulomb/Arthur envelope, friction-angle shift, phi=0 compression/
#      extension symmetry, and Rankine/Griffith tensile cutoff in extension).
#   5. van Keken et al. (2008, PEPI 171:187-197) Cases 1a & 2a:
#      Subduction zone thermal structure (T_{11,11}, ||T_slab||, ||T_wedge||)
#      for Batchelor corner flow (Case 1a), body-fitted wedge IsoStokes, and
#      coupled nonlinear olivine diffusion creep (Case 2a).

using Test, QuaST

module _G317BenchMod
    include(joinpath(@__DIR__, "..", "examples", "benchmark_modern.jl"))
end

@testset "G317 five modern community geodynamics benchmarks (Stage X2)" begin
    # -----------------------------------------------------------------------
    # (a) Harness input-validation guards
    # -----------------------------------------------------------------------
    @testset "G317 (a) harness guards" begin
        @test_throws ArgumentError _G317BenchMod.run_hager_oconnell1981(cells_x=2, cells_y=2)
        @test_throws ArgumentError _G317BenchMod.run_hager_oconnell1981(y0=0.01)
        @test_throws ArgumentError _G317BenchMod.run_hager_oconnell1981(eta_ratio=-1.0)
        @test_throws ArgumentError _G317BenchMod.run_crameri2012_case2(cells_x=2, cells_y=1)
        @test_throws ArgumentError _G317BenchMod.run_crameri2012_case2(dt_Myr=-0.5)
        @test_throws ArgumentError _G317BenchMod.run_schmeling2008(eta_averaging=:bogus)
        @test_throws ArgumentError _G317BenchMod.run_spiegelman2016_brick(mode=:shear)
        @test_throws ArgumentError _G317BenchMod.run_vankeken2008(case=:case9z)
    end

    # -----------------------------------------------------------------------
    # (b) Hager & O'Connell (1981) / Richards & Hager (1984) Response Kernels
    #     Exact 4x4 propagator-matrix oracle on horizontally periodic box.
    # -----------------------------------------------------------------------
    @testset "G317 (b) Hager & O'Connell (1981) / Richards & Hager (1984) kernels" begin
        r_iso = _G317BenchMod.run_hager_oconnell1981(eta_ratio=1.0)
        r_lay = _G317BenchMod.run_hager_oconnell1981(eta_ratio=30.0)

        # Isoviscous kernels match exact propagator matrix to < 1% (G to < 2e-4)
        @test r_iso.max_rel_Kt < 1.0e-2
        @test r_iso.max_rel_Kb < 1.0e-2
        @test r_iso.max_err_G < 2.0e-4
        # Exact top/bottom symmetry for centered isoviscous sheet y0 = 0.5
        @test abs(r_iso.rows[1].K_top - r_iso.rows[1].K_bot) < 1.0e-5
        # Fundamental mode m = 1 exact to < 1e-4
        @test r_iso.rows[1].rel_Kt < 1.0e-4
        # Isoviscous dense anomaly produces strictly negative geoid (surface subsidence wins)
        @test all(row.G_geoid < 0.0 for row in r_iso.rows)

        # 30x stiffer lower mantle matches exact propagator matrix to < 2.5% (G to < 3e-4)
        @test r_lay.max_rel_Kt < 2.5e-2
        @test r_lay.max_rel_Kb < 2.5e-2
        @test r_lay.max_err_G < 3.0e-4
        # Classic Richards & Hager (1984) sign reversal: long-wavelength geoid flips positive!
        @test r_lay.rows[1].G_geoid > +0.10
        @test r_lay.rows[2].G_geoid > 0.0
        # Short-wavelength mode m = 4 reverts to negative geoid
        @test r_lay.rows[3].G_geoid < 0.0
        # Stiff lower mantle suppresses surface dynamic topography and amplifies CMB depression
        @test abs(r_lay.rows[1].K_top) < 0.2 * abs(r_iso.rows[1].K_top)
        @test abs(r_lay.rows[1].K_bot) > 1.5 * abs(r_iso.rows[1].K_bot)
    end

    # -----------------------------------------------------------------------
    # (c) Crameri et al. (2012) Case 2: Rising Plume Free-Surface Ladder
    #     Published peak surface uplift: ~580-620 m (around 12-18 Myr),
    #     followed by post-peak spreading decay.
    # -----------------------------------------------------------------------
    @testset "G317 (c) Crameri et al. (2012) Case 2 rising plume ALE ladder" begin
        r_ref = _G317BenchMod.run_crameri2012_case2(cells_x=28, cells_y=7, refine_top=1,
                                                    dt_Myr=0.5, tstop_Myr=20.0)
        r_dt1 = _G317BenchMod.run_crameri2012_case2(cells_x=28, cells_y=7, refine_top=1,
                                                    dt_Myr=1.0, tstop_Myr=20.0)

        @test isfinite(r_ref.h_cbf0_m) && isfinite(r_ref.h_peak_m)
        # Instantaneous CBF uplift ~300-360 m; ALE peak uplift ~580-640 m (Crameri 2012 ~600 m)
        @test 280.0 <= r_ref.h_cbf0_m <= 380.0
        @test 570.0 <= r_ref.h_peak_m <= 660.0
        @test 10.0 <= r_ref.t_peak_Myr <= 19.5
        # Post-peak spreading decay visible by 20 Myr
        @test r_ref.h_end_m < r_ref.h_peak_m
        # Implicit FSSA stability: doubling dt from 0.5 to 1.0 Myr stays within 5% of peak
        @test isfinite(r_dt1.h_peak_m)
        @test abs(r_dt1.h_peak_m - r_ref.h_peak_m) / r_ref.h_peak_m < 0.05
    end

    # -----------------------------------------------------------------------
    # (d) Schmeling et al. (2008) Case 1: Spontaneous Free Subduction
    #     Dense 100 km slab sinking spontaneously with true ALE FreeSurfaceBox.
    # -----------------------------------------------------------------------
    @testset "G317 (d) Schmeling et al. (2008) Case 1 free subduction" begin
        r_har = _G317BenchMod.run_schmeling2008(eta_averaging=:harmonic, dt_Myr=1.0, tstop_Myr=15.0)
        r_geo = _G317BenchMod.run_schmeling2008(eta_averaging=:geometric, dt_Myr=1.0, tstop_Myr=15.0)
        r_ari = _G317BenchMod.run_schmeling2008(eta_averaging=:arithmetic, dt_Myr=1.0, tstop_Myr=15.0)

        for r in (r_har, r_geo, r_ari)
            @test isfinite(r.z_tip_end_km) && isfinite(r.h_trench_m)
            # Slab sinks monotonically below initial 185-200 km tip
            @test r.z_tip_end_km > r.z_tip0_km + 15.0
            @test r.v_sink_cm_yr > 0.0
            # Spontaneous trench depression above subducting hinge (km-scale subsidence)
            @test r.h_trench_m < -2000.0
        end
        # Published Schmeling (2008) averaging hierarchy: harmonic > geometric > arithmetic
        @test r_har.z_tip_end_km > r_geo.z_tip_end_km > r_ari.z_tip_end_km
        @test r_har.v_sink_cm_yr > 1.5
        @test r_har.h_trench_m < r_geo.h_trench_m < r_ari.h_trench_m
    end

    # -----------------------------------------------------------------------
    # (e) Spiegelman et al. (2016) / Kaus (2010): Viscoplastic Brick Shear Bands
    #     Conjugate shear-band dip angle vs Coulomb/Arthur envelope, phi=0
    #     symmetry, and Rankine/Griffith tensile cutoff in extension.
    # -----------------------------------------------------------------------
    @testset "G317 (e) Spiegelman et al. (2016) / Kaus (2010) viscoplastic brick" begin
        r_c0  = _G317BenchMod.run_spiegelman2016_brick(mode=:compression, phi_deg=0.0,  tensile_MPa=Inf)
        r_c30 = _G317BenchMod.run_spiegelman2016_brick(mode=:compression, phi_deg=30.0, tensile_MPa=Inf)
        r_e0  = _G317BenchMod.run_spiegelman2016_brick(mode=:extension,   phi_deg=0.0,  tensile_MPa=Inf)
        r_e30 = _G317BenchMod.run_spiegelman2016_brick(mode=:extension,   phi_deg=30.0, tensile_MPa=Inf)
        r_et  = _G317BenchMod.run_spiegelman2016_brick(mode=:extension,   phi_deg=30.0, tensile_MPa=10.0)

        # Strong strain localization in every run
        for r in (r_c0, r_c30, r_e0, r_e30, r_et)
            @test isfinite(r.theta_deg)
            @test r.loc_ratio > 20.0
        end
        # phi = 0 (von Mises): exact 45-deg Roscoe/Coulomb angle and compression/extension symmetry
        @test abs(r_c0.theta_deg - 45.0) < 2.0
        @test abs(r_e0.theta_deg - r_c0.theta_deg) < 0.2
        @test abs(r_e0.max_tau_top_MPa - r_c0.max_tau_top_MPa) < 0.5

        # phi = 30 deg compression: dips squarely within Coulomb (30 deg) .. Arthur (37.5 deg)
        @test 28.0 <= r_c30.theta_deg <= 38.5
        @test r_c30.theta_deg < r_c0.theta_deg - 5.0

        # phi = 30 deg extension: steeper than compression
        @test r_e30.theta_deg > r_c30.theta_deg + 8.0
        @test r_e30.p_min_MPa < -25.0

        # Rankine/Griffith tensile cutoff (10 MPa) caps near-surface tension and stress!
        @test r_et.p_min_MPa > r_e30.p_min_MPa + 20.0
        @test r_et.p_min_MPa >= -12.0
        @test r_et.max_tau_top_MPa < 0.8 * r_e30.max_tau_top_MPa
    end

    # -----------------------------------------------------------------------
    # (f) van Keken et al. (2008) Cases 1a & 2a: Subduction Thermal Structure
    #     Published Table 2 (Case 1a): T_{11,11}=388.2, T_slab=503.7, T_wedge=854.3 C
    #     Published Table 3 (Case 2a): T_{11,11}=580.7, T_slab=607.1, T_wedge=1003.2 C
    # -----------------------------------------------------------------------
    @testset "G317 (f) van Keken et al. (2008) Cases 1a & 2a subduction thermal" begin
        r1a    = _G317BenchMod.run_vankeken2008(case=:case1a)
        r1a_st = _G317BenchMod.run_vankeken2008(case=:case1a_stokes)
        r2a    = _G317BenchMod.run_vankeken2008(case=:case2a)

        # Case 1a (Batchelor corner flow) within ~3% of Table 2 consensus
        @test abs(r1a.T11_11 - 388.2) / 388.2 < 0.04
        @test abs(r1a.T_slab - 503.7) / 503.7 < 0.025
        @test abs(r1a.T_wedge - 854.3) / 854.3 < 0.015

        # Case 1a body-fitted wedge IsoStokes cross-check vs Table 2 consensus
        @test abs(r1a_st.T11_11 - 388.2) / 388.2 < 0.06
        @test abs(r1a_st.T_slab - 503.7) / 503.7 < 0.025
        @test abs(r1a_st.T_wedge - 854.3) / 854.3 < 0.015

        # Case 2a (coupled olivine diffusion creep) converges cleanly and reproduces
        # Table 3 thermal structure (strong wedge heating + slab warming)
        @test r2a.iters < 20
        @test r2a.T11_11 > r1a_st.T11_11 + 140.0
        @test r2a.T_slab > r1a_st.T_slab + 80.0
        @test r2a.T_wedge > r1a_st.T_wedge + 120.0
        @test abs(r2a.T11_11 - 580.7) / 580.7 < 0.08
        @test abs(r2a.T_slab - 607.1) / 607.1 < 0.025
        @test abs(r2a.T_wedge - 1003.2) / 1003.2 < 0.01
    end
end
