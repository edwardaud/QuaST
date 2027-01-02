using Test
using LinearAlgebra
using Printf
using QuaST

@testset "G347 Campaign X Stage X2: All 22 P1 Conservation, Solver, ALE & Restart Fixes" begin

    # =========================================================================
    # (a) V5-P1-01..06: Core SemDGP, Q_2/Q_1 p=1, AMR symmetry/wall/coarsen, PolarAnnulus
    # =========================================================================
    @testset "G347 (a) V5-P1-01..06 SemDGP, p=1 mass/transfer, AMR & PolarAnnulus" begin
        # --- V5-P1-01: SemDGP L2 coarsening exact mass conservation & P_q reproduction ---
        qt_f = Quadtree(2; Lx=1.0, cells_x=1, cells_y=1)
        refine!(qt_f, (0, 0, 0))
        qt_c = Quadtree(2; Lx=1.0, cells_x=1, cells_y=1)
        for q in (0, 1, 2)
            sp_f = make_semdgp(qt_f, q)
            sp_c = make_semdgp(qt_c, q)
            # Discontinuous half-domain indicator (1 on left half x < 0.5, 0 on right)
            # Previously lost 44.44% (4/9) mass on q in (0, 1) due to GL midpoint seam!
            u_half = zeros(Float64, sp_f.N)
            for (li, lf) in enumerate(sp_f.leaves)
                if sp_f.centers[li][1] < 0.5
                    u_half[(li - 1) * sp_f.nloc + 1] = 1.0
                end
            end
            u_c = transfer_semquad(sp_f, u_half, sp_c; mode=:l2)
            Mf = assemble_semquad_pressure_mass(sp_f)
            Mc = assemble_semquad_pressure_mass(sp_c)
            # In SemDGP monomial basis {1, x_hat, y_hat, ...}, the constant
            # function 1 is mode 1 on every leaf (`c1`), NOT `ones(N)`!
            c1_f = [mod1(i, sp_f.nloc) == 1 ? 1.0 : 0.0 for i in 1:sp_f.N]
            c1_c = [mod1(i, sp_c.nloc) == 1 ? 1.0 : 0.0 for i in 1:sp_c.N]
            m_old = dot(c1_f, Mf * u_half)
            m_new = dot(c1_c, Mc * u_c)
            @test isapprox(m_old, 0.5; atol=1.0e-14)
            @test isapprox(m_new, m_old; rtol=1.0e-14)

            # Multi-level coarsening (level 2 -> level 0)
            qt_f2 = Quadtree(2; Lx=1.0, cells_x=1, cells_y=1)
            refine!(qt_f2, (0, 0, 0))
            refine!(qt_f2, (1, 0, 0))
            sp_f2 = make_semdgp(qt_f2, q)
            u_f2 = [sin(1.3 * i) + 0.7 for i in 1:sp_f2.N]
            u_c2 = transfer_semquad(sp_f2, u_f2, sp_c; mode=:l2)
            c1_f2 = [mod1(i, sp_f2.nloc) == 1 ? 1.0 : 0.0 for i in 1:sp_f2.N]
            @test isapprox(dot(c1_c, Mc * u_c2),
                           dot(c1_f2, assemble_semquad_pressure_mass(sp_f2) * u_f2);
                           rtol=1.0e-13)
        end
        # Curved PolarAnnulus exact P_1 reproduction & fine-measure conservation
        g_pa = PolarAnnulus(1.0, 2.0, pi / 3)
        sp_pa_f = make_semdgp(qt_f, 1; geom=g_pa)
        sp_pa_c = make_semdgp(qt_c, 1; geom=g_pa)
        u_pa_f = zeros(Float64, sp_pa_f.N)
        for (li, _) in enumerate(sp_pa_f.leaves)
            xc, yc = sp_pa_f.centers[li]; sx, sy = sp_pa_f.scales[li]
            b = (li - 1) * sp_pa_f.nloc
            # Exact linear field f(x, y) = 2.0 + 0.7*x - 0.4*y
            u_pa_f[b + 1] = 2.0 + 0.7 * xc - 0.4 * yc
            u_pa_f[b + 2] = 0.7 * sx
            u_pa_f[b + 3] = -0.4 * sy
        end
        u_pa_c = transfer_semquad(sp_pa_f, u_pa_f, sp_pa_c; mode=:l2)
        xc0, yc0 = sp_pa_c.centers[1]; sx0, sy0 = sp_pa_c.scales[1]
        @test isapprox(u_pa_c[1], 2.0 + 0.7 * xc0 - 0.4 * yc0; atol=1.0e-13)
        @test isapprox(u_pa_c[2], 0.7 * sx0; atol=1.0e-13)
        @test isapprox(u_pa_c[3], -0.4 * sy0; atol=1.0e-13)

        # --- V5-P1-02: Q_2/Q_1 (p=1 pressure SemQuad) mass and L2 transfer ---
        ss_f = make_semstokes(qt_f, 2)
        ss_c = make_semstokes(qt_c, 2)
        Mp1 = semquad_mass(ss_f.sp)
        @test size(Mp1) == (ss_f.sp.N, ss_f.sp.N)
        @test isapprox(sum(Mp1), 1.0; atol=1.0e-14)
        p_lin = [1.5 - 0.6 * x + 0.8 * y for (x, y) in ss_f.sp.coords]
        p_c = transfer_semquad(ss_f.sp, p_lin, ss_c.sp; mode=:l2, qt_new=qt_c)
        p_ref = [1.5 - 0.6 * x + 0.8 * y for (x, y) in ss_c.sp.coords]
        @test norm(p_c - p_ref, Inf) < 1.0e-13
        @test isapprox(sum(semquad_mass(ss_c.sp) * p_c), sum(Mp1 * p_lin); rtol=1.0e-13)
        @test_throws ArgumentError make_semquad(qt_c, 1)

        # --- V5-P1-03: symmetry=:x will_refine deduplication honors max_leaves ---
        qt_s = Quadtree(3; Lx=1.0, cells_x=2, cells_y=2)
        for lf in collect(qt_s.leaves)
            refine!(qt_s, lf)
        end
        balance!(qt_s; symmetry=:x)
        eta_s = Dict{NTuple{3,Int},Float64}()
        for lf in qt_s.leaves
            # Symmetric error highest near center to force mirror pairs in cand
            xmid = (lf[2] + 0.5) * QuaST.leaf_hx(qt_s, lf[1])
            eta_s[lf] = 1.0 / (0.05 + abs(xmid - 0.5))
        end
        amr_cycle_balanced!(qt_s, eta_s; refine_frac=0.5, coarsen_frac=0.5,
                            max_level=3, max_leaves=22,
                            symmetry=:x, coarsen_gate=true,
                            geom=CartesianBox(qt_s))
        @test length(qt_s.leaves) <= 22
        @test QuaST.LAST_AMR_BALANCED[].recirc == 0

        # --- V5-P1-04: CartesianBox vs identity AffineBox top_wall_level parity ---
        qt_b = Quadtree(3; Lx=1.0, cells_x=4, cells_y=4)
        qt_a = Quadtree(3; Lx=1.0, cells_x=4, cells_y=4)
        g_aff = AffineBox((1.0, 0.0, 0.0, 1.0), (0.0, 0.0), 1.0)
        sq_b = make_semquad(qt_b, 2)
        sq_a = make_semquad(qt_a, 2; geom=g_aff)
        # Strictly independent of y -> d(theta)/dy == 0 identically!
        th_b = [2.0 + 0.5 * cospi(x) for (x, y) in sq_b.coords]
        th_a = [2.0 + 0.5 * cospi(x) for (x, y) in sq_a.coords]
        pr_w = Params(Ra=1.0e3, H=0.0, bc=:free)
        semquad_amr_passes!(make_semstokes(qt_b, 2), qt_b, th_b, th_b;
                            refine_frac=0.2, coarsen_frac=0.0,
                            max_level=3, max_leaves=100,
                            top_wall_level=3, top_wall_frac=0.5,
                            pr=pr_w)
        semquad_amr_passes!(make_semstokes(qt_a, 2; geom=g_aff), qt_a, th_a, th_a;
                            refine_frac=0.2, coarsen_frac=0.0,
                            max_level=3, max_leaves=100,
                            top_wall_level=3, top_wall_frac=0.5,
                            pr=pr_w)
        @test length(qt_b.leaves) == length(qt_a.leaves)

        # --- V5-P1-05: coarsen! O(1) at maxlevel=22 (no O(2^(ml-l)) blowup) ---
        qt_ml = Quadtree(22; Lx=1.0, cells_x=1, cells_y=1)
        refine!(qt_ml, (0, 0, 0))
        # Warm flat face table
        for lf in qt_ml.leaves
            QuaST.neighbors(qt_ml, lf, :xplus)
        end
        t0 = time_ns()
        ok_c = coarsen!(qt_ml, (1, 0, 0))
        dt_ms = (time_ns() - t0) / 1.0e6
        @test ok_c
        @test dt_ms < 20.0
        @test length(qt_ml.leaves) == 1
        # Verify incremental table matches oracle after refine+coarsen cycle
        refine!(qt_ml, (0, 0, 0))
        refine!(qt_ml, (1, 0, 0))
        balance!(qt_ml)
        for lf in qt_ml.leaves, s in (:xminus, :xplus, :yminus, :yplus)
            @test sort(QuaST.neighbors(qt_ml, lf, s)) ==
                  sort(QuaST._neighbors_scan(qt_ml, lf, s))
        end

        # --- V5-P1-06: PolarAnnulus phi=0 1-ULP clamp & periodic 5-arg element_inverse ---
        g_w = PolarAnnulus(1.0, 2.0, pi / 2)
        qt_w = Quadtree(1; Lx=1.0, cells_x=2, cells_y=2)
        Sw, Tw = element_inverse(g_w, qt_w, 1.5, -1.0e-16)
        @test abs(Sw - 0.5) < 1.0e-14
        @test abs(Tw) < 1.0e-14  # was 4.0 before fix!

        g_ring = PolarAnnulus(1.0, 2.0, 2.0 * pi; seam=:periodic)
        qt_r = Quadtree(1; Lx=0.5, cells_x=1, cells_y=2, seam=:periodic)
        Sr, Tr = element_inverse(g_ring, qt_r, 1.5, -1.0e-16)
        @test abs(Sr - 0.5) < 1.0e-14
        @test Tr == 0.0
        # 5-arg element_inverse on periodic seam for last leaf (0, 0, 1) -> eta == +1.0 (was -3.0!)
        xi_r, eta_r = element_inverse(g_ring, qt_r, (0, 0, 1), 1.5, 0.0)
        @test abs(xi_r) < 1.0e-14
        @test isapprox(eta_r, 1.0; atol=1.0e-14)
        # Same for horizontally periodic CartesianBox
        g_px = CartesianBox(1.0; seam=:periodic_x)
        qt_px = Quadtree(1; Lx=1.0, cells_x=2, cells_y=2, seam=:periodic_x)
        xi_px, eta_px = element_inverse(g_px, qt_px, (0, 1, 0), 0.0, 0.25)
        @test isapprox(xi_px, 1.0; atol=1.0e-14)
        @test abs(eta_px) < 1.0e-14
    end

    # =========================================================================
    # (b) V5-P1-07..13, V5-P1-19, V5-P1-23: Transport, ALE, Rheology, EOS & MG
    # =========================================================================
    @testset "G347 (b) V5-P1-07..13, 19, 23 ALE/Maxwell/Weakening/Rheology/EOS/MG" begin
        # --- V5-P1-07: AxisymmetricShell two-mesh ALE Maxwell curvature & pole BC ---
        g_ax = AxisymmetricShell(1.0, 2.0)
        qt_ax = Quadtree(0; Lx=0.5, cells_x=2, cells_y=4)
        sq_ax = make_semquad(qt_ax, 2; geom=g_ax)
        Na = sq_ax.N
        # Uniaxial stress: tau_zz = 2.0, tau_RR = -1.0 -> 2*tau_RR + tau_zz == 0
        # Nonzero tau_Rz = 1.0 everywhere (must be pinned to 0 on symmetry pole R=0!)
        txx0 = fill(-1.0, Na); tyy0 = fill(2.0, Na); txy0 = fill(1.0, Na)
        z_ax = zeros(Na)
        for sch in (:be, :cn, :bdf2)
            tx1, ty1, txy1 = solve_semquad_maxwell_advect(
                sq_ax, qt_ax, txx0, tyy0, txy0, z_ax, z_ax, 0.05;
                txx_nm1=txx0, tyy_nm1=tyy0, txy_nm1=txy0,
                dt_prev=0.05, firststep=(sch != :bdf2),
                scheme=sch, kappa=0.2, ev=0.0, sq_next=sq_ax,
                sq_prev=(sch === :bdf2 ? sq_ax : nothing))
            @test maximum(abs, 2.0 .* tx1 .+ ty1) < 1.0e-12
            # Polar symmetry nodes (R <= 1e-12) must satisfy tau_Rz == 0
            pole_max = maximum(abs(txy1[i]) for (i, (r, _)) in enumerate(sq_ax.coords) if r <= 1.0e-12)
            @test pole_max < 1.0e-14
        end

        # --- V5-P1-08: weakening_jvp ALE linearity & energy_kernel_box ux_mesh ---
        qt_w = Quadtree(0; Lx=1.0, cells_x=2, cells_y=2)
        xs_w = collect(range(0.0, 1.0; length=9))
        g_fs = FreeSurfaceBox(1.0, xs_w, [0.04 * cospi(x) for x in xs_w])
        ss_fs = make_semstokes(qt_w, 2; geom=g_fs)
        sq_fs = ss_fs.su
        pr_wk = Params(Ra=1.0e3, H=0.0, eta_min=1.0e-3, yield_c=1.0, weak_f=0.2, weak_eps_ref=1.0,
                       weak_heal_time=Inf)
        Nfs = sq_fs.N
        ux_fs = [0.2 * sinpi(x) for (x, _) in sq_fs.coords]
        uz_fs = [0.1 * sinpi(y) for (_, y) in sq_fs.coords]
        uxm_fs = [0.15 * cospi(x) for (x, _) in sq_fs.coords]
        uzm_fs = [0.25 * y for (_, y) in sq_fs.coords]
        chi_fs = [0.3 + 0.2 * sinpi(x) * sinpi(y) for (x, y) in sq_fs.coords]
        partsW = semquad_weakening_parts(sq_fs, ss_fs.sp, qt_w, pr_wk, chi_fs, chi_fs,
                                         zeros(Nfs), ux_fs, uz_fs, zeros(ss_fs.sp.N),
                                         0.05, 0.05, true;
                                         advection=:skew, ux_mesh=uxm_fs, uz_mesh=uzm_fs)
        jvp0 = semquad_weakening_jvp(partsW, sq_fs, qt_w, pr_wk, zeros(Nfs), zeros(Nfs),
                                     chi_fs; advection=:skew, ux_mesh=uxm_fs, uz_mesh=uzm_fs)
        @test norm(jvp0, Inf) == 0.0
        jvp1 = semquad_weakening_jvp(partsW, sq_fs, qt_w, pr_wk, ux_fs, uz_fs,
                                     chi_fs; advection=:skew, ux_mesh=uxm_fs, uz_mesh=uzm_fs)
        jvp2 = semquad_weakening_jvp(partsW, sq_fs, qt_w, pr_wk, 2.0 .* ux_fs, 2.0 .* uz_fs,
                                     chi_fs; advection=:skew, ux_mesh=uxm_fs, uz_mesh=uzm_fs)
        @test norm(jvp2 - 2.0 .* jvp1, Inf) < 1.0e-13

        # CartesianBox energy_kernel_box honors ux_mesh/uz_mesh
        sq_bx = make_semquad(qt_w, 2)
        Nbx = sq_bx.N
        u1 = ones(Nbx); z1 = zeros(Nbx)
        _, _, C_nom, _ = assemble_semquad_energy(sq_bx, qt_w, pr_wk, u1, z1; advection=:galerkin)
        _, _, C_eqm, _ = assemble_semquad_energy(sq_bx, qt_w, pr_wk, u1, z1;
                                                 advection=:galerkin, ux_mesh=u1, uz_mesh=z1)
        @test norm(C_nom) > 0.1
        @test norm(C_eqm) < 1.0e-14

        # --- V5-P1-09: flux_side honored in solve_semquad_energy (box, mapped, 2-mesh) ---
        pr_fl = Params(Ra=1.0e3, H=0.0, bc=:free)
        th0_bx = zeros(Nbx)
        th_no = solve_semquad_energy(sq_bx, qt_w, pr_fl, th0_bx, th0_bx, z1, z1, 0.1, 0.1, true)
        th_fs10 = solve_semquad_energy(sq_bx, qt_w, pr_fl, th0_bx, th0_bx, z1, z1, 0.1, 0.1, true;
                                       flux_side=10.0)
        @test maximum(abs, th_fs10 .- th_no) > 0.1
        th_m0 = solve_semquad_energy(sq_fs, qt_w, pr_fl, zeros(Nfs), zeros(Nfs), zeros(Nfs), zeros(Nfs),
                                     0.1, 0.1, true; sq_next=sq_fs)
        th_m10 = solve_semquad_energy(sq_fs, qt_w, pr_fl, zeros(Nfs), zeros(Nfs), zeros(Nfs), zeros(Nfs),
                                      0.1, 0.1, true; flux_side=10.0, sq_next=sq_fs)
        @test maximum(abs, th_m10 .- th_m0) > 0.1
        # Periodic geometry rejects flux_side
        qt_per = Quadtree(0; Lx=1.0, cells_x=2, cells_y=2, seam=:periodic_x)
        sq_per = make_semquad(qt_per, 2; geom=CartesianBox(1.0; seam=:periodic_x))
        zp = zeros(sq_per.N)
        @test_throws ArgumentError solve_semquad_energy(sq_per, qt_per, pr_fl, zp, zp, zp, zp,
                                                        0.1, 0.1, true; flux_side=1.0)

        # --- V5-P1-10: MaterialModel H/B averaging + cold Arrhenius harmonic/geometric dT ---
        ms1 = MaterialSpec(; name="m1", eta_law=:arrhenius, eta_E=100.0, eta_T0=0.05,
                           eta_min=1.0e-4, eta_max=Inf, H=1.0, B=1.0)
        ms2 = MaterialSpec(; name="m2", eta_law=:const, eta_const=1.0,
                           eta_min=1.0e-4, eta_max=Inf, H=9.0, B=9.0)
        mm_h = MaterialModel([ms1, ms2]; eta_averaging=:harmonic,
                             H_averaging=:harmonic, B_averaging=:harmonic)
        mm_g = MaterialModel([ms1, ms2]; eta_averaging=:geometric,
                             H_averaging=:geometric, B_averaging=:geometric)
        w50 = [0.5, 0.5]
        @test isapprox(material_mix_H(mm_h, w50), 1.8; rtol=1.0e-14)
        @test isapprox(material_mix_B(mm_h, w50), 1.8; rtol=1.0e-14)
        @test isapprox(material_mix_H(mm_g, w50), 3.0; rtol=1.0e-14)
        @test isapprox(material_mix_B(mm_g, w50), 3.0; rtol=1.0e-14)
        # Negative H/B rejected for non-arithmetic averaging
        ms_neg = MaterialSpec(; name="neg", H=-1.0, B=-0.5)
        @test_throws ArgumentError MaterialModel([ms1, ms_neg]; H_averaging=:harmonic)
        @test_throws ArgumentError MaterialModel([ms1, ms_neg]; B_averaging=:geometric)
        # Cold Arrhenius overflow (eta_1 = Inf) in harmonic mix: eta = 2.0, dT = 0.0 (NOT NaN!)
        e_h, dT_h, de_h, dp_h, dc_h = QuaST._material_mix_eta_and_derivs(
            mm_h, w50, 0.0, 0.5, 1.0, 0.0, 0.0)
        @test isapprox(e_h, 2.0; rtol=1.0e-14)
        @test dT_h == 0.0 && de_h == 0.0 && dp_h == 0.0 && dc_h == 0.0
        # Finite huge Arrhenius (eta_1 ~ 1e200): finite derivative, zero NaN
        e_h2, dT_h2, _, _, _ = QuaST._material_mix_eta_and_derivs(
            mm_h, w50, 0.025, 0.5, 1.0, 0.0, 0.0)
        @test isfinite(e_h2) && isfinite(dT_h2)
        # Geometric with finite huge eta_1 ~ 1e200 & eta_2 = 1.0 -> finite eta ~ 1e100 & finite dT
        ms_geo1 = MaterialSpec(; name="g1", eta_law=:arrhenius, eta_E=50.0, eta_T0=0.05,
                               eta_min=1.0e-4, eta_max=Inf)
        mm_g2 = MaterialModel([ms_geo1, ms2]; eta_averaging=:geometric)
        e_g2, dT_g2, _, _, _ = QuaST._material_mix_eta_and_derivs(
            mm_g2, w50, 0.02, 0.5, 1.0, 0.0, 0.0)
        @test isfinite(e_g2) && isfinite(dT_g2) && dT_g2 < 0.0

        # --- V5-P1-11: eos_profile/_fd_drho out-of-range & semquad_P_hydro Di consistency ---
        rs_m = SemRefState(Tsurf=0.1, alpha=1.0, cp=1.0, g=0.6804, rho0=1.0,
                           eos=:murnaghan, K0=10.0, K0prime=4.0, nz=65)
        rs_aw1 = SemRefState(Tsurf=0.1, alpha=0.6804, cp=1.0, g=1.0, rho0=1.0,
                             eos=:adams_williamson, nz=65)
        rs_aw2 = SemRefState(Tsurf=0.1, alpha=1.0, cp=1.0, g=0.6804, rho0=1.0,
                             eos=:adams_williamson, nz=65)
        @test isfinite(QuaST._prof_d2T(rs_m.prof, -1.0e-6))
        @test isfinite(QuaST._prof_d2T(rs_m.prof, 1.0 + 1.0e-6))
        rs_rf = SemRefState(Tsurf=0.1, alpha=0.5, cp=1.0, g=1.0, rho0=1.0,
                            rho_fun=y -> 1.0 + 0.5 * (1.0 - y))
        @test isapprox(semquad_drho_dz(rs_rf, 1.0 + 1.0e-6), -0.5; rtol=1.0e-9)
        @test isapprox(semquad_drho_dz(rs_rf, -1.0e-6), -0.5; rtol=1.0e-9)
        # Physically identical AW states (alpha*g = Di = 0.6804) must have identical P_hydro!
        @test isapprox(semquad_P_hydro(rs_aw1, 0.0), semquad_P_hydro(rs_aw2, 0.0); rtol=1.0e-12)
        @test isapprox(semquad_P_hydro(rs_aw2, 0.5), semquad_P_hydro(rs_aw1, 0.5); rtol=1.0e-12)
        @test semquad_P_hydro(rs_m, 0.0) > 1.0  # int_0^1 rho_nd dy > 1 (not Di = 0.68!)

        # --- V5-P1-12: semquad_dp_deta_T & composite huge-eta overflow safety ---
        pr_ov = Params(Ra=1.0e4, eta_law=:arrhenius, eta_E=53.4, eta_T0=0.05,
                       eta_min=1.0e-4, eta_max=Inf, yield_c=1.0, yield_phi=0.0,
                       yield_damper=0.1)
        dT_ov = semquad_dp_deta_T(0.025, 0.5, 1.0, 0.0, 0.0, pr_ov)
        @test isfinite(dT_ov) && dT_ov <= 0.0
        pr_iso = Params(Ra=1.0e4, eta_law=:composite, comp_rule=:isostrain,
                        comp_Ad=1.0, comp_Ed=45.0, comp_As=0.0, eta_T0=0.05,
                        eta_min=1.0e-4, eta_max=Inf)
        r_i, dT_i, de_i = QuaST._composite_raw_eta_and_derivs(0.02, 1.0, 0.5, pr_iso)
        @test !isnan(dT_i) && !isnan(de_i) && de_i == 0.0

        # --- V5-P1-13: open-wall :pcd/:stiffness & curved PolarAnnulus BFBT :leaf ---
        qt_op = Quadtree(1; Lx=1.0, cells_x=2, cells_y=2)
        ss_op = make_semstokes(qt_op, 2)
        eta_op = (x, y) -> 1.0 + 0.5 * y
        fx_op = (x, y) -> 0.0
        fz_op = (x, y) -> 10.0 * sinpi(x) * sinpi(y)
        z_bc = (x, y) -> 0.0
        wb_op = (:free, :open, :free, :rigid)
        u_dir, p_dir = solve_semquad_stokes_var(ss_op, qt_op, eta_op, fx_op, fz_op, z_bc, z_bc;
                                                wall_bc=wb_op, linear=:direct)
        for (lbl, kw_p) in ((:pcd, (mg_pressure_precond=:pcd,)),
                            (:stiffness, (mg_pressure_mode=:stiffness,)))
            u_mg, p_mg = solve_semquad_stokes_var(
                ss_op, qt_op, eta_op, fx_op, fz_op, z_bc, z_bc;
                wall_bc=wb_op, linear=:mg, mg_tol=1.0e-11, mg_maxit=120, kw_p...)
            @test QuaST.LAST_SEMSTOKES_RESIDUAL[] < 1.0e-9
            @test norm(u_mg - u_dir) / max(norm(u_dir), 1.0e-12) < 1.0e-8
            @test norm(p_mg - p_dir) / max(norm(p_dir), 1.0e-12) < 1.0e-7
        end
        # Curved free-slip PolarAnnulus BFBT how=:leaf vs how=:exact (no 10^12 collapse!)
        g_pa45 = PolarAnnulus(1.0, 2.0, pi / 2)
        qt_pa45 = Quadtree(0; Lx=1.0, cells_x=2, cells_y=2)
        ss_pa45 = make_semstokes(qt_pa45, 2; geom=g_pa45)
        asm_pa = solve_semquad_stokes_var(ss_pa45, qt_pa45, eta_op, fx_op, fz_op, z_bc, z_bc;
                                          bc=:free, assemble_only=true)
        wfun_pa = (x, y) -> sqrt(eta_op(x, y))
        d_lf = QuaST._semquad_bfbt_diag(ss_pa45.su, asm_pa.Cu, eta_op, wfun_pa; how=:leaf)
        d_ex = QuaST._semquad_bfbt_diag(ss_pa45.su, asm_pa.Cu, eta_op, wfun_pa; how=:exact)
        @test maximum(d_lf) / minimum(d_lf) < 100.0  # was 1.0e12!
        @test norm(d_lf - d_ex) / norm(d_ex) < 1.0e-13

        # --- V5-P1-19: FreeSurfaceAnnulus _mapped_base_curvature vs Twall_bot - Twall_top ---
        phis_a = collect(range(0.0, pi / 2; length=17))
        g_fsa = FreeSurfaceAnnulus(1.0, 2.0, pi / 2, phis_a,
                                   [0.05 * cos(2 * ph) for ph in phis_a];
                                   bot_h=zeros(length(phis_a)))
        pr_t1 = Params(Ra=1.0e3, H=2.0, Twall_bot=1.0, Twall_top=0.0)
        pr_t2 = Params(Ra=1.0e3, H=2.0, Twall_bot=2.5, Twall_top=0.5)
        # semquad_base_T is identical for pr_t1 and pr_t2, so _mapped_base_curvature MUST match!
        pt_x, pt_y = logical_map(g_fsa, 0.4, 0.35)
        @test isapprox(semquad_base_T(pr_t1, g_fsa, pt_x, pt_y),
                       semquad_base_T(pr_t2, g_fsa, pt_x, pt_y); atol=1.0e-15)
        c1 = QuaST._mapped_base_curvature(pr_t1, g_fsa, pt_x, pt_y)
        c2 = QuaST._mapped_base_curvature(pr_t2, g_fsa, pt_x, pt_y)
        @test isapprox(c1, c2; rtol=1.0e-14)
        # Also verify against 2nd-order finite-difference Laplacian of semquad_base_T + H
        # (`h_fd = 1e-4` balances O(h^2) truncation vs eps/h^2 roundoff for 2nd derivs).
        h_fd = 1.0e-4
        fT(x, y) = semquad_base_T(pr_t2, g_fsa, x, y)
        lap_fd = (fT(pt_x + h_fd, pt_y) + fT(pt_x - h_fd, pt_y) +
                  fT(pt_x, pt_y + h_fd) + fT(pt_x, pt_y - h_fd) - 4.0 * fT(pt_x, pt_y)) / (h_fd^2)
        @test isapprox(c2, lap_fd + pr_t2.H; rtol=1.0e-6)

        # --- V5-P1-23: DG ALE + ALA Eulerian GCL ---
        qt_dg = Quadtree(0; Lx=1.0, cells_x=4, cells_y=4)
        xs_dg = collect(range(0.0, 1.0; length=17))
        g_dg0 = FreeSurfaceBox(1.0, xs_dg, zeros(17))
        g_dg1 = FreeSurfaceBox(1.0, xs_dg, [0.05 * cospi(x) for x in xs_dg])
        sq_dg0 = make_semquad(qt_dg, 2; geom=g_dg0)
        sq_dg1 = make_semquad(qt_dg, 2; geom=g_dg1)
        rs_dg = SemRefState(Tsurf=0.1, alpha=1.0, cp=1.0, g=1.0, rho0=1.0,
                            rho_fun=h -> 1.0 + 0.5 * (1.0 - h))
        pr_ala = Params(Ra=1.0e3, H=0.0, bc=:free, refstate=rs_dg,
                        wall_bc=(:free, :free, :free, :open))
        rho_eul = QuaST._driver_ala_rho_fun(pr_ala, g_dg0, :anelastic)
        dg_1 = init_dg_field(sq_dg0, (x, y) -> 1.0; bounds=(0.0, 2.0))
        advance_dg_field!(dg_1, sq_dg0, qt_dg, zeros(sq_dg0.N), zeros(sq_dg0.N), 0.05;
                          sq_new=sq_dg1, closed_walls=false, limit=false,
                          inflow_fun=(x, y) -> 1.0,
                          rho_fun=rho_eul, rho_fun_new=rho_eul)
        @test maximum(abs, dg_1.vals .- 1.0) < 1.0e-9
        # Full driver FreeSurfaceBox + ALA + SemDGP + DG uniform C=1 stays near 1
        ss_dg0 = make_semstokes(qt_dg, 2; geom=g_dg0, pressure=:discontinuous)
        th_dg0 = [0.05 * sinpi(y) * cospi(x) for (x, y) in ss_dg0.su.coords]
        dg_drv = init_dg_field(ss_dg0.su, (x, y) -> 1.0; bounds=(0.0, 2.0))
        res_dg = run_semquad_simulation(qt_dg, pr_ala, th_dg0;
                                        geom=g_dg0, p=2, pressure=:discontinuous,
                                        maxsteps=2, dt0=0.001, dtmax=0.001,
                                        tstop=1.0, linear=:direct, mass_form=:anelastic,
                                        advection=:conservative,
                                        fs_top=true, fs_bot=false, fs_gamma_top=1.0e3,
                                        dg_fields=[dg_drv], dg_limit=false,
                                        amr_every=0, verbose=false)
        @test maximum(abs, res_dg.dg_fields[1].vals .- 1.0) < 3.0e-3
    end

    # =========================================================================
    # (c) V5-P1-15..18, V5-P1-20..22: Driver ALE diag, Heat/Residual, Restart, TOML, Perple_X
    # =========================================================================
    @testset "G347 (c) V5-P1-15..18, 20..22 ALE diag, Budget/Residual, Restart & TOML" begin
        # --- V5-P1-15: FreeSurfaceBox ALE diagnostics with MaterialModel & extdiag ---
        qt_ale = Quadtree(0; Lx=1.0, cells_x=4, cells_y=4)
        xs_ale = collect(range(0.0, 1.0; length=17))
        g_ale = FreeSurfaceBox(1.0, xs_ale, zeros(17))
        pr_ale = Params(Ra=1.0e3, H=0.0, eta_law=:expT, deta_T=10.0, bc=:free,
                        wall_bc=(:free, :free, :free, :open))
        ss_ale0 = make_semstokes(qt_ale, 2; geom=g_ale)
        th_ale0 = [0.1 * sinpi(y) * cospi(x) for (x, y) in ss_ale0.su.coords]
        res_ale = run_semquad_simulation(qt_ale, pr_ale, th_ale0;
                                         geom=g_ale, p=2, maxsteps=3, dt0=0.005, dtmax=0.005,
                                         tstop=1.0, linear=:direct, advection=:conservative,
                                         fs_top=true, fs_bot=false, fs_gamma_top=500.0,
                                         extdiag=true, nu_cbf=true, amr_every=0, verbose=false)
        last_h = res_ale.history[end]
        @test all(isfinite, last_h)
        # Nut, Nub, Ta match post-ALE res_ale.ss.su to 1e-12 (t_g339 parity preserved)
        Nut_p, Nub_p = semquad_nu_walls(res_ale.ss.su, res_ale.qt, res_ale.theta, pr_ale)
        Ta_p = semquad_mean_T(res_ale.ss.su, res_ale.qt, res_ale.theta, pr_ale)
        @test isapprox(last_h[3], Nut_p; rtol=1.0e-12)
        @test isapprox(last_h[4], Nub_p; rtol=1.0e-12)
        @test isapprox(last_h[6], Ta_p; rtol=1.0e-12)
        # Verify 2-mesh ALE energy closure & exact residual (`V6-P1-19` / `V6-P2-12`)
        @test isfinite(last_h[9]) && last_h[9] >= 0.0
        @test abs(last_h[13]) < 0.2     # closure ~ -0.050 (was 4.00 before V5/V6 fixes)
        @test isfinite(last_h[end]) && abs(last_h[end]) < 1.0e-2 # resid_A ~ -1.90e-4 (was 14.50!)

        # --- V5-P1-16 & V5-P1-17: heat_budget & exact_residual closure ---
        qt_hb = Quadtree(0; Lx=1.0, cells_x=3, cells_y=3)
        sq_hb = make_semquad(qt_hb, 2)
        g_hb_m = FreeSurfaceBox(1.0, collect(range(0.0, 1.0; length=13)),
                                [0.03 * cospi(x) for x in range(0.0, 1.0; length=13)])
        sq_hbm = make_semquad(qt_hb, 2; geom=g_hb_m)
        Nhb = sq_hb.N
        rs_hb = SemRefState(Tsurf=0.2, alpha=0.3, cp=1.0, g=1.0, rho0=1.0)
        ux_hb = [0.2 * sinpi(x) * cospi(y) for (x, y) in sq_hb.coords]
        uz_hb = [-0.2 * cospi(x) * sinpi(y) for (x, y) in sq_hb.coords]
        th_hb = [0.15 * sinpi(y) * cospi(x) for (x, y) in sq_hb.coords]
        cases_hb = [
            Params(Ra=1.0e3, H=4.0, H_half_life=1.0, rho_heating=true, bc=:free),
            Params(Ra=1.0e3, H=3.0, refstate=rs_hb, bc=:free),
            Params(Ra=1.0e3, H=1.0, H_fun=(x, y) -> 2.0 + x + y, bc=:free),
        ]
        for (sq_c, pr_c) in [(sq_hb, pr) for pr in cases_hb] ∪ [(sq_hbm, pr) for pr in cases_hb]
            dt_hb = 0.02
            hs_c = isfinite(pr_c.H_half_life) ? exp(-log(2.0) * 1.0 / pr_c.H_half_life) : 1.0
            th1 = solve_semquad_energy(sq_c, qt_hb, pr_c, th_hb, th_hb, ux_hb, uz_hb,
                                       dt_hb, dt_hb, true; advection=:skew, heating_scale=hs_c)
            exr = semquad_exact_residual(sq_c, qt_hb, pr_c, th1, th_hb, th_hb,
                                         ux_hb, uz_hb, dt_hb, dt_hb, true, nothing;
                                         advection=:skew, t=1.0)
            # Exact discrete identity: sum(M*(th1-th0)/dt + C*th1 - F) == exr.rhs!
            rho_ref = (pr_c.rho_ref_weight && pr_c.refstate !== nothing) ?
                      (y -> semquad_rho(pr_c.refstate, y) * semquad_cp(pr_c.refstate, y)) : nothing
            M, K, C, F = assemble_semquad_energy(sq_c, qt_hb, pr_c, ux_hb, uz_hb;
                                                 advection=:skew, theta=th_hb,
                                                 rho_heating=pr_c.rho_heating,
                                                 rho_cp=pr_c.rho_cp,
                                                 rho_ref=rho_ref,
                                                 heating_scale=hs_c)
            rhs_exact = sum((1.0 / dt_hb) .* (M * (th1 .- th_hb)) .+ (C * th1) .- F)
            @test isapprox(exr.rhs, rhs_exact; rtol=1.0e-12, atol=1.0e-13)
            # Global pointwise residual R_over_A stays O(h^2) bounded (catches missing
            # weak-base wall flux `V6-P0-10` where R_over_A blew up to +4.0 on FreeSurfaceBox).
            @test abs(exr.R_over_A) < 1.0
        end
        # Exact steady zero-perturbation FreeSurfaceBox H=4.0 closure (`V6-P0-10` / `V6-P2-12`)
        g_hb_flat = FreeSurfaceBox(1.0, collect(range(0.0, 1.0; length=13)), zeros(13))
        sq_hbf = make_semquad(qt_hb, 2; geom=g_hb_flat)
        pr_hbf = Params(Ra=1.0e3, H=4.0, bc=:free)
        z_hbf = zeros(sq_hbf.N)
        exr_hbf = semquad_exact_residual(sq_hbf, qt_hb, pr_hbf, z_hbf, z_hbf, z_hbf,
                                         z_hbf, z_hbf, 0.02, 0.02, true, nothing;
                                         advection=:skew)
        @test abs(exr_hbf.R_over_A) < 1.0e-12

        # --- V5-P1-18: FreeSurfaceBox 5-step continuous vs step-3 checkpoint restart ---
        mktempdir() do tmpdir
            ckpt = joinpath(tmpdir, "fs_bdf2.h5")
            qt_f1 = Quadtree(0; Lx=1.0, cells_x=4, cells_y=4)
            qt_f2 = Quadtree(0; Lx=1.0, cells_x=4, cells_y=4)
            g_f0 = FreeSurfaceBox(1.0, collect(range(0.0, 1.0; length=17)), zeros(17))
            pr_f = Params(Ra=1.0e3, H=0.0, bc=:free, wall_bc=(:free, :free, :free, :open))
            ss_f0 = make_semstokes(qt_f1, 2; geom=g_f0)
            th_f0 = [0.15 * sinpi(y) * cospi(x) for (x, y) in ss_f0.su.coords]
            r_full = run_semquad_simulation(qt_f1, pr_f, th_f0;
                                            geom=g_f0, p=2, maxsteps=5, dt0=0.005, dtmax=0.005,
                                            tstop=1.0, linear=:direct, advection=:conservative,
                                            fs_top=true, fs_bot=false, fs_gamma_top=500.0,
                                            amr_every=0, verbose=false)
            r_p1 = run_semquad_simulation(qt_f2, pr_f, th_f0;
                                          geom=g_f0, p=2, maxsteps=3, dt0=0.005, dtmax=0.005,
                                          tstop=1.0, linear=:direct, advection=:conservative,
                                          fs_top=true, fs_bot=false, fs_gamma_top=500.0,
                                          checkpoint_path=ckpt, checkpoint_every=3,
                                          amr_every=0, verbose=false)
            ld = load_semquad_state(ckpt)
            @test ld.ux_prev_ale !== nothing && ld.uz_prev_ale !== nothing
            @test length(ld.ux_prev_ale) == ss_f0.su.N
            qt_f3 = Quadtree(0; Lx=1.0, cells_x=4, cells_y=4)
            r_res = run_semquad_simulation(qt_f3, pr_f, th_f0;
                                           geom=g_f0, p=2, maxsteps=5, dt0=0.005, dtmax=0.005,
                                           tstop=1.0, linear=:direct, advection=:conservative,
                                           fs_top=true, fs_bot=false, fs_gamma_top=500.0,
                                           restart_from=ckpt, amr_every=0, verbose=false)
            @test maximum(abs, r_full.theta .- r_res.theta) < 1.0e-12
            @test maximum(abs, r_full.ux .- r_res.ux) < 1.0e-12
            @test maximum(abs, r_full.uz .- r_res.uz) < 1.0e-12
            @test maximum(abs, r_full.ss.su.geom.top_h .- r_res.ss.su.geom.top_h) < 1.0e-12

            # --- V5-P1-20: Periodic TOML card default cells_x / cells_y ---
            for (nm, txt, ex_cx, ex_cy) in [
                ("per_box_1", "[geometry]\ntype = \"CartesianBox\"\nLx = 1.0\nseam = \"periodic_x\"\n[physics]\nRa = 1e3\n", 2, 2),
                ("per_box_15", "[geometry]\ntype = \"CartesianBox\"\nLx = 1.5\nseam = \"periodic_x\"\n[physics]\nRa = 1e3\n", 3, 2),
                ("per_fs", "[geometry]\ntype = \"FreeSurfaceBox\"\nLx = 2.0\nseam = \"periodic_x\"\n[physics]\nRa = 1e3\n", 2, 1),
                ("per_ann", "[geometry]\ntype = \"PolarAnnulus\"\nR0 = 1.0\nR1 = 2.0\nseam = \"periodic\"\n[physics]\nRa = 1e3\n", 1, 2),
            ]
                tp = joinpath(tmpdir, nm * ".toml")
                write(tp, txt)
                card = load_toml_card(tp)
                @test card.mesh.cells_x == ex_cx
                @test card.mesh.cells_y == ex_cy
                qt_c2, sq_c2 = make_card_mesh(card)
                @test !isempty(qt_c2.leaves) && sq_c2.N > 0
            end
            bad_tp = joinpath(tmpdir, "bad_per.toml")
            write(bad_tp, "[geometry]\ntype = \"CartesianBox\"\nLx = 1.0\nseam = \"periodic_x\"\n[mesh]\ncells_x = 1\ncells_y = 1\n[physics]\nRa = 1e3\n")
            @test_throws ArgumentError load_toml_card(bad_tp)

            # --- V5-P1-21: Perple_X line-13 spaced-unit headers ---
            px_sp = joinpath(tmpdir, "spaced.tab")
            write(px_sp, """6.6.6
            spaced_test
            2
            T(K)
            1000.0
            500.0
            2
            P(bar)
            10000.0
            10000.0
            2
            7
            T (K)  P (bar)  rho (kg/m3)  alpha (1/K)  cp (J/K/kg)  vp (km/s)  vs (km/s)
            1000.0 10000.0 3300.0 3.0e-5 1200.0 8.1 4.5
            1500.0 10000.0 3250.0 3.2e-5 1250.0 7.9 4.3
            1000.0 20000.0 3360.0 2.9e-5 1190.0 8.3 4.6
            1500.0 20000.0 3310.0 3.1e-5 1240.0 8.1 4.4
            """)
            tt_sp = load_perplex_table(px_sp)
            @test isapprox(tt_sp.rho[1, 1], 3300.0; rtol=1.0e-14)
            @test isapprox(tt_sp.vp[1, 1], 8100.0; rtol=1.0e-14)  # km/s -> m/s preserved!
            @test isapprox(tt_sp.vs[2, 2], 4400.0; rtol=1.0e-14)

            # --- V5-P1-22: Restart guard coverage for TwoPhaseModel, FS ny_h, dt_growth, etc. ---
            tp1 = TwoPhaseModel(mode=:coupled, porosity_ev_cmax=0.052)
            tp2 = TwoPhaseModel(mode=:coupled, porosity_ev_cmax=0.10)
            @test QuaST._two_phase_config_str(tp1) != QuaST._two_phase_config_str(tp2)
            @test QuaST._fs_load_marker(WaterLoadModel(500.0; y_sea=0.1)) !=
                  QuaST._fs_load_marker(WaterLoadModel(600.0; y_sea=0.1))
            @test QuaST._fs_surface_process_marker(NonlinearHillslopeProcess(1.0e-3, 0.5)) !=
                  QuaST._fs_surface_process_marker(NonlinearHillslopeProcess(2.0e-3, 0.5))

            g_h1 = FreeSurfaceBox(1.0, collect(range(0.0, 1.0; length=9)), zeros(9);
                                  ale_smoothing=:laplace, ny_h=9)
            g_h2 = FreeSurfaceBox(1.0, collect(range(0.0, 1.0; length=9)), zeros(9);
                                  ale_smoothing=:laplace, ny_h=17)
            @test geometry_identity(g_h1) != geometry_identity(g_h2)

            # Numerics mismatch (dt_growth) refused even under restart_physics=:allow
            @test_throws ArgumentError run_semquad_simulation(
                Quadtree(0; Lx=1.0, cells_x=4, cells_y=4), pr_f, th_f0;
                geom=g_f0, p=2, maxsteps=4, dt0=0.005, dtmax=0.005,
                dt_growth=1.2, tstop=1.0, linear=:direct, advection=:conservative,
                fs_top=true, fs_bot=false, fs_gamma_top=500.0,
                restart_from=ckpt, restart_physics=:allow,
                amr_every=0, verbose=false)
            # Physics mismatch (fs_gamma_top) refused by default, allowed with :allow
            @test_throws ArgumentError run_semquad_simulation(
                Quadtree(0; Lx=1.0, cells_x=4, cells_y=4), pr_f, th_f0;
                geom=g_f0, p=2, maxsteps=4, dt0=0.005, dtmax=0.005,
                tstop=1.0, linear=:direct, advection=:conservative,
                fs_top=true, fs_bot=false, fs_gamma_top=700.0,
                restart_from=ckpt, restart_physics=:refuse,
                amr_every=0, verbose=false)
            r_allow = run_semquad_simulation(
                Quadtree(0; Lx=1.0, cells_x=4, cells_y=4), pr_f, th_f0;
                geom=g_f0, p=2, maxsteps=4, dt0=0.005, dtmax=0.005,
                tstop=1.0, linear=:direct, advection=:conservative,
                fs_top=true, fs_bot=false, fs_gamma_top=700.0,
                restart_from=ckpt, restart_physics=:allow,
                amr_every=0, verbose=false)
            @test r_allow.steps == 4
        end
    end
end
