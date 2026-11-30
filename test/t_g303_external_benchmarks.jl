# G303: External published literature benchmarks (Stage U4-B):
#   1. King et al. (2010, GJI 180:73-87): 2-D Cartesian compressible convection
#      (TALA & ALA, Ra = 1e4, Di = 0.25 & 0.50, Adams-Williamson EOS).
#   2. Davies et al. (2022, GMD 15:5127-5166) Case 2.3 (BA_Ra103_vv_FS):
#      2-D cylindrical annulus variable-viscosity free-slip convection
#      (R0 = 1.22, R1 = 2.22, Phi = 2pi, Ra = 1e3, eta = 1000^(-T)).
#   3. van Keken et al. (1997, JGR 102:22477-22495) Cases 1a & 1b:
#      Isothermal thermochemical Rayleigh-Taylor instability with PIC tracers
#      (Lx = 0.9142, rigid top/bot, free-slip sides, viscosity ratio 1 & 10).

using Test, QuaST

module _G303BenchExt
    include(joinpath(@__DIR__, "..", "examples", "benchmark_external.jl"))
end

@testset "G303 external published benchmarks (King 2010, Davies 2.3, van Keken 1997)" begin
    # -----------------------------------------------------------------------
    # (a) Harness input-validation guards
    # -----------------------------------------------------------------------
    @testset "G303 (a) harness guards" begin
        @test_throws ArgumentError _G303BenchExt.run_king2010(mode=:bogus)
        @test_throws ArgumentError _G303BenchExt.run_davies_case23(nx=6, ny=72)
        @test_throws ArgumentError _G303BenchExt.run_davies_case23(nx=8, ny=100)
        @test_throws ArgumentError _G303BenchExt.run_vankeken1997(case=:case9z)
    end

    # -----------------------------------------------------------------------
    # (b) King et al. (2010) 2-D Cartesian compressible convection (Ra = 1e4)
    #     Published community consensus:
    #       ALA  Di=0.25: Nu ~ 4.41, Vrms ~ 39.95-40.10, <T>-Ts ~ 0.515
    #       TALA Di=0.25: Nu ~ 4.42, Vrms ~ 40.05,       <T>-Ts ~ 0.513
    #       ALA  Di=0.50: Nu ~ 3.82, Vrms ~ 35.94
    # -----------------------------------------------------------------------
    @testset "G303 (b) King et al. (2010) TALA & ALA (Ra=1e4)" begin
        r_tala25 = _G303BenchExt.run_king2010(mode=:tala, Ra=1.0e4, Di=0.25, level=4)
        r_ala25  = _G303BenchExt.run_king2010(mode=:ala,  Ra=1.0e4, Di=0.25, level=4)
        r_ala50  = _G303BenchExt.run_king2010(mode=:ala,  Ra=1.0e4, Di=0.50, level=4)

        # ALA Di = 0.25 against King et al. (2010)
        @test isfinite(r_ala25.Nu_top_cbf) && isfinite(r_ala25.Nu_bot_cbf)
        @test 4.37 <= r_ala25.Nu_top_cbf <= 4.46
        @test 4.37 <= r_ala25.Nu_bot_cbf <= 4.46
        @test r_ala25.nu_diff < 2.0e-3
        @test 39.5 <= r_ala25.Vrms <= 40.5
        @test 0.510 <= r_ala25.Tmean_shifted <= 0.520
        @test r_ala25.work_bal < 5.0e-3

        # TALA Di = 0.25 against King et al. (2010)
        @test 4.38 <= r_tala25.Nu_top_cbf <= 4.47
        @test 4.38 <= r_tala25.Nu_bot_cbf <= 4.47
        @test r_tala25.nu_diff < 5.0e-3
        @test 39.6 <= r_tala25.Vrms <= 40.6
        @test 0.508 <= r_tala25.Tmean_shifted <= 0.518

        # Physical ALA vs TALA signatures (dynamic-pressure buoyancy weakens
        # flow slightly, warms interior slightly, and closes work balance tighter)
        @test r_ala25.Vrms < r_tala25.Vrms
        @test r_ala25.Nu_top_cbf < r_tala25.Nu_top_cbf
        @test r_ala25.Tmean > r_tala25.Tmean
        @test r_ala25.work_bal < r_tala25.work_bal

        # ALA Di = 0.50 against King et al. (2010)
        @test 3.77 <= r_ala50.Nu_top_cbf <= 3.87
        @test 3.77 <= r_ala50.Nu_bot_cbf <= 3.87
        @test r_ala50.nu_diff < 5.0e-3
        @test 35.4 <= r_ala50.Vrms <= 36.5
        @test r_ala50.work_bal < 5.0e-3
        # Higher Di suppresses convective vigor
        @test r_ala50.Nu_top_cbf < r_ala25.Nu_top_cbf
        @test r_ala50.Vrms < r_ala25.Vrms
    end

    # -----------------------------------------------------------------------
    # (c) Davies et al. (2022) Case 2.3 (BA_Ra103_vv_FS, eta = 1000^(-T))
    #     Published ASPECT ref-7 (1536 x 128) steady reference:
    #       Nu_T = 5.102, Nu_B = 5.121, V_rms = 79.632, <T> = 0.582
    # -----------------------------------------------------------------------
    @testset "G303 (c) Davies et al. (2022) Case 2.3 variable-viscosity annulus" begin
        r8  = _G303BenchExt.run_davies_case23(nx=8,  ny=96,  linear=:direct)
        r16 = _G303BenchExt.run_davies_case23(nx=16, ny=192, linear=:direct)

        # Both rungs reach the damped steady fixed point
        @test r8.steps < 20
        @test r16.steps < 20
        @test isfinite(r8.Nu_top_cbf) && isfinite(r16.Nu_top_cbf)

        # Coarse 8 x 96 rung sanity
        @test 5.05 <= r8.Nu_top_cbf <= 5.35
        @test r8.nu_diff < 1.5e-2
        @test 78.0 <= r8.Vrms <= 81.0
        @test 0.560 <= r8.Tmean <= 0.590

        # 16 x 192 rung lands within ~1% of published ASPECT 1536 x 128 reference
        @test 5.05 <= r16.Nu_top_cbf <= 5.18
        @test 5.05 <= r16.Nu_bot_cbf <= 5.18
        @test r16.nu_diff < 5.0e-3
        @test 78.5 <= r16.Vrms <= 80.5
        @test 0.574 <= r16.Tmean <= 0.588

        # Monotone resolution improvement from 8x96 -> 16x192 toward ASPECT ref-7
        @test abs(r16.Nu_top_cbf - 5.102) < abs(r8.Nu_top_cbf - 5.102)
        @test abs(r16.Tmean - 0.582) < abs(r8.Tmean - 0.582)
        @test r16.nu_diff < r8.nu_diff
    end

    # -----------------------------------------------------------------------
    # (d) van Keken et al. (1997) Rayleigh-Taylor Cases 1a & 1b
    #     Published community consensus for Case 1a (isoviscous):
    #       Vrms_peak ~ 0.00309 (PIC/tracer multi-code range ~0.00308-0.00320)
    #       t_peak    ~ 208-220
    #     Case 1b (deta_C = 0.1, buoyant layer 10x weaker):
    #       much earlier & stronger diapir peak (t_peak ~ 70-80, Vrms ~ 0.009-0.011)
    # -----------------------------------------------------------------------
    @testset "G303 (d) van Keken et al. (1997) Rayleigh-Taylor Cases 1a & 1b" begin
        r1a = _G303BenchExt.run_vankeken1997(case=:case1a, level=5, per_leaf=25,
                                             tstop=260.0, dt0=2.0, dtmax=4.0,
                                             tracer_projection=:cell_average)
        r1b = _G303BenchExt.run_vankeken1997(case=:case1b, level=4, per_leaf=25,
                                             tstop=140.0, dt0=1.5, dtmax=3.0,
                                             tracer_projection=:cell_average)

        # Case 1a against published van Keken et al. (1997)
        @test 0.00295 <= r1a.vrms_peak <= 0.00325
        @test 195.0 <= r1a.t_peak <= 228.0
        @test r1a.entr_end > 0.30
        # Pure isothermal: total temperature T = Tbar + theta stays identically 0
        T1a = [r1a.res.theta[k] + (1.0 - y) for (k, (x, y)) in enumerate(r1a.res.ss.su.coords)]
        @test maximum(abs, T1a) < 1.0e-12

        # Case 1b accelerates strongly relative to Case 1a
        @test r1b.t_peak < 0.5 * r1a.t_peak
        @test 55.0 <= r1b.t_peak <= 95.0
        @test r1b.vrms_peak > 2.5 * r1a.vrms_peak
        @test r1b.entr_end > 0.50
        T1b = [r1b.res.theta[k] + (1.0 - y) for (k, (x, y)) in enumerate(r1b.res.ss.su.coords)]
        @test maximum(abs, T1b) < 1.0e-12

        # Bounded tracer composition values
        @test minimum(r1a.res.tracers.C) >= 0.0 && maximum(r1a.res.tracers.C) <= 1.0
        @test minimum(r1b.res.tracers.C) >= 0.0 && maximum(r1b.res.tracers.C) <= 1.0
    end
end
