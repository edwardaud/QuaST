# G339: Campaign V Stage V2 — Exact interior/exterior cylindrical harmonic
# multipole gravity/geoid on uplifted FreeSurfaceAnnulus (V3-P2-05a), 3-D
# spherical surface divergence with polar L'Hopital limit on AxisymmetricShell
# (V3-P2-05b), moving-ALE post-step geometry alignment for grain_size &
# _step_diagnostics + diagnostics_row Lx/CurvedBox/FreeSurfaceAnnulus closure
# (V3-P2-04), and XDMF/VTP I/O hygiene + independent free_surface_prev
# smoothing persistence (V3-P2-07).

using Test
using LinearAlgebra
using HDF5
using QuaST

@testset "G339 Campaign V Stage V2: gravity multipoles, axisym plate div, ALE diag & IO hygiene" begin
    # -------------------------------------------------------------------------
    # (a) V3-P2-05a: Exact interior/exterior cylindrical harmonic gravity/geoid
    # -------------------------------------------------------------------------
    @testset "(a) Uplifted FreeSurfaceAnnulus interior/exterior cylindrical multipoles (V3-P2-05a)" begin
        R0 = 1.22; R1 = 2.22; h_up = 0.15; R_top = R1 + h_up
        qt = Quadtree(2; cells_x=2, cells_y=8, seam=:periodic)
        for lf in collect(qt.leaves); refine!(qt, lf); end
        phis = collect(range(0.0, 2.0 * pi; length=33))
        g_up = FreeSurfaceAnnulus(R0, R1, 2.0 * pi, phis, fill(h_up, 33); seam=:periodic)
        sq_up = make_semquad(qt, 2; geom=g_up)
        G_c = 1.0; g_acc = 1.0; D_c = 1.0

        # 1. Exact closed-form analytical radial integration for drho = cos(m * phi)
        #    at default R_eval = R1 (straddling both r < R1 interior and R1 < r <= R_top exterior!)
        for m in 1:4
            drho_fn = (x, y) -> cos(m * atan(y, x))
            gg = semquad_gravity_geoid(sq_up, qt, drho_fn; modes=[m],
                                       G_grav=G_c, g=g_acc, D=D_c)
            # int_0^{2pi} cos^2(m phi) dphi / pi = 1
            I_in_exact = (R1^(m + 2) - R0^(m + 2)) / ((m + 2) * R1^m)
            I_out_exact = if m == 2
                (R1^2) * log(R_top / R1)
            else
                (R1^m) * (R_top^(2 - m) - R1^(2 - m)) / (2 - m)
            end
            pref = 2.0 * pi * G_c / m
            U_exact = pref * (I_in_exact + I_out_exact)
            dg_exact = (m / R1) * pref * (I_in_exact - I_out_exact)
            @test abs(real(gg.U_int[1]) - U_exact) / abs(U_exact) < 1.0e-11
            @test abs(imag(gg.U_int[1])) < 1.0e-12
            @test abs(real(gg.gravity_m[1]) - dg_exact) / abs(dg_exact) < 1.0e-11
        end

        # 2. Pure exterior mass (r > R1): positive potential U > 0, NEGATIVE inward gravity dg = -k_p U
        drho_ext = (x, y) -> hypot(x, y) > R1 ? cos(2.0 * atan(y, x)) : 0.0
        gg_ext = semquad_gravity_geoid(sq_up, qt, drho_ext; modes=[2],
                                       G_grav=G_c, g=g_acc, D=D_c)
        @test real(gg_ext.U_int[1]) > 0.0
        @test real(gg_ext.gravity_m[1]) < 0.0
        @test isapprox(real(gg_ext.gravity_m[1]), -(2.0 / R1) * real(gg_ext.U_int[1]); rtol=1.0e-12)

        # 3. Non-axisymmetric uplifted FreeSurfaceAnnulus (:linear and :weighted_laplace)
        #    verified against direct 2-D Green's function pointwise quadrature
        top_wav = [0.08 * cos(2.0 * phi) + 0.04 for phi in phis]
        top_wav[end] = top_wav[1]
        for sm in (:linear, :weighted_laplace)
            g_w = FreeSurfaceAnnulus(R0, R1, 2.0 * pi, phis, top_wav; seam=:periodic,
                                     ale_smoothing=sm, ale_stiff_wall=(sm === :linear ? 0.0 : 5.0), nr_h=17)
            sq_w = make_semquad(qt, 2; geom=g_w)
            drho_w = [sin(atan(y, x)) + 0.6 * cos(3.0 * atan(y, x)) for (x, y) in sq_w.coords]
            gg_w = semquad_gravity_geoid(sq_w, qt, drho_w; modes=1:16, G_grav=1.0, g=1.0, D=1.0)
            @test all(isfinite, gg_w.geoid) && all(isfinite, gg_w.gravity)
            # Compare against direct 2-D kernel at Brillouin R_obs = 2*R1 (`(r_max/R_br)^48 < 1e-13`)
            R_br = 2.0 * R1
            gg_br = semquad_gravity_geoid(sq_w, qt, drho_w; modes=1:48,
                                          G_grav=1.0, g=1.0, D=1.0, R_obs=R_br)
            # Direct 2-D log potential & radial gravity (same quadrature rule as gravity_geoid.jl:149)
            fd = make_fedata(sq_w.p, sq_w.p - 1; nq=max(sq_w.p + 5, 7))
            n = sq_w.p + 1
            phi_test = 0.73
            xo = R_br * cos(phi_test); yo = R_br * sin(phi_test)
            U_dir = 0.0; dg_dir = 0.0
            for lf in sq_w.leaves
                lm = QuaST.leaf_metric(g_w, sq_w, lf, fd)
                ids = sq_w.elem[lf]
                for qy in 1:fd.nq, qx in 1:fd.nq
                    w = QuaST.quad_measure(lm, fd, qx, qy)
                    xq, yq = QuaST.quad_point(lm, sq_w, lf, fd, qx, qy)
                    drq = 0.0
                    for j in 1:n, i in 1:n
                        drq += drho_w[ids[(j - 1) * n + i]] * fd.phi_v[i, qx] * fd.phi_v[j, qy]
                    end
                    dx = xo - xq; dy = yo - yq
                    dist2 = dx * dx + dy * dy
                    # Subtract m=0 mean `-2 ln(R_br)` and `+2/R_br`
                    U_dir += -2.0 * w * drq * (0.5 * log(dist2) - log(R_br))
                    # Inward gravity: -dU/dr_obs = 2 * ((r_obs - r_q) . e_r) / |r_obs - r_q|^2 - 2/R_br
                    er_dot = (dx * cos(phi_test) + dy * sin(phi_test))
                    dg_dir += 2.0 * w * drq * (er_dot / dist2 - 1.0 / R_br)
                end
            end
            U_ser = sum(real(gg_br.U_int[im]) * cos(im * phi_test) +
                        imag(gg_br.U_int[im]) * sin(im * phi_test) for im in 1:48)
            dg_ser = sum(real(gg_br.gravity_m[im]) * cos(im * phi_test) +
                         imag(gg_br.gravity_m[im]) * sin(im * phi_test) for im in 1:48)
            @test abs(U_ser - U_dir) / max(abs(U_dir), 1.0e-12) < 1.0e-11
            @test abs(dg_ser - dg_dir) / max(abs(dg_dir), 1.0e-12) < 1.0e-11
        end

        # 4. Exact 2-D Gauss pillbox jump across top sheet R1^+ vs R1^-
        h_top_fn = (x, y) -> 0.05 * cos(2.0 * atan(y, x))
        gg_plus = semquad_gravity_geoid(sq_up, qt, (x, y) -> 0.0;
                                        h_top=h_top_fn, drho_top=1.0,
                                        modes=[2], G_grav=1.0, g=1.0, D=1.0, R_obs=R1 + 1.0e-7)
        gg_minus = semquad_gravity_geoid(sq_up, qt, (x, y) -> 0.0;
                                         h_top=h_top_fn, drho_top=1.0,
                                         modes=[2], G_grav=1.0, g=1.0, D=1.0, R_obs=R1 - 1.0e-7)
        # Jump in dg_m[2] = 4*pi*G*drt*ht_m = 4*pi*1*1*0.05
        @test isapprox(real(gg_plus.gravity_m[1] - gg_minus.gravity_m[1]),
                       4.0 * pi * 0.05; rtol=1.0e-5)
    end

    # -------------------------------------------------------------------------
    # (b) V3-P2-05b: AxisymmetricShell 3-D spherical surface divergence
    # -------------------------------------------------------------------------
    @testset "(b) AxisymmetricShell spherical surface divergence & polar L'Hopital (V3-P2-05b)" begin
        R0 = 1.22; R1 = 2.22
        qt_ax = Quadtree(2; cells_x=2, cells_y=12)
        for lf in collect(qt_ax.leaves); refine!(qt_ax, lf); end
        g_full = AxisymmetricShell(R0, R1)
        sq_full = make_semquad(qt_ax, 3; geom=g_full)
        N = sq_full.N

        # 1. Dipole tangential velocity u_t = cos(phi) -> exact div_s = -(2/r) * sin(phi)
        ux1 = Vector{Float64}(undef, N); uz1 = Vector{Float64}(undef, N)
        for i in 1:N
            R, z = sq_full.coords[i]
            phi = atan(z, max(R, 0.0))
            ut = cos(phi)
            ux1[i] = -ut * sin(phi)
            uz1[i] = ut * cos(phi)
        end
        pd1 = semquad_plate_diagnostics(sq_full, qt_ax, ux1, uz1; wall=:top)
        max_err1 = maximum(abs(pd1.div_t[k] - (-2.0 / R1) * sin(g_full.phi_min + pd1.s[k] / R1))
                           for k in eachindex(pd1.div_t))
        @test max_err1 < 1.0e-5

        # 2. Quadrupole u_t = sin(2*phi) -> div_s = (2 - 6 sin^2(phi))/r, zero global area integral!
        ux2 = Vector{Float64}(undef, N); uz2 = Vector{Float64}(undef, N)
        for i in 1:N
            R, z = sq_full.coords[i]
            phi = atan(z, max(R, 0.0))
            ut = sin(2.0 * phi)
            ux2[i] = -ut * sin(phi)
            uz2[i] = ut * cos(phi)
        end
        for wsym in (:top, :bottom)
            rw = wsym === :top ? R1 : R0
            pd2 = semquad_plate_diagnostics(sq_full, qt_ax, ux2, uz2; wall=wsym)
            max_err2 = maximum(abs(pd2.div_t[k] - (2.0 - 6.0 * sin(g_full.phi_min + pd2.s[k] / rw)^2) / rw)
                               for k in eachindex(pd2.div_t))
            @test max_err2 < 2.0e-4
            # Surface divergence theorem (trapezoidal check over sorted s): int cos(phi) div_s ds == 0
            n2 = length(pd2.s)
            area_int = sum(0.5 * (pd2.s[k + 1] - pd2.s[k]) *
                           (cos(g_full.phi_min + pd2.s[k] / rw) * pd2.div_t[k] +
                            cos(g_full.phi_min + pd2.s[k + 1] / rw) * pd2.div_t[k + 1])
                           for k in 1:(n2 - 1))
            @test abs(area_int) < 1.0e-3
        end

        # 3. Pure radial velocity u = e_r -> tangential divergence identically zero
        uxr = [sq_full.coords[i][1] / max(hypot(sq_full.coords[i][1], sq_full.coords[i][2]), 1.0e-30) for i in 1:N]
        uzr = [sq_full.coords[i][2] / max(hypot(sq_full.coords[i][1], sq_full.coords[i][2]), 1.0e-30) for i in 1:N]
        pdr = semquad_plate_diagnostics(sq_full, qt_ax, uxr, uzr; wall=:top)
        @test maximum(abs, pdr.div_t) < 1.0e-12

        # 4. Uniform-divergence spherical band u_t = c * r * tan(phi) -> constant div_s == c
        g_band = AxisymmetricShell(R0, R1; phi_min=-pi / 4, phi_max=pi / 4)
        sq_band = make_semquad(qt_ax, 3; geom=g_band)
        c_div = 1.75
        uxu = Vector{Float64}(undef, sq_band.N); uzu = Vector{Float64}(undef, sq_band.N)
        for i in 1:sq_band.N
            R, z = sq_band.coords[i]
            r = hypot(R, z); phi = atan(z, max(R, 0.0))
            ut = c_div * r * tan(phi)
            uxu[i] = -ut * sin(phi)
            uzu[i] = ut * cos(phi)
        end
        pdu = semquad_plate_diagnostics(sq_band, qt_ax, uxu, uzu; wall=:top)
        @test maximum(abs, pdu.div_t .- c_div) < 2.0e-4
        @test pdu.plateness_80 < 1.0e-4 && pdu.plateness_l2 < 1.0e-4
    end

    # -------------------------------------------------------------------------
    # (c) V3-P2-04: ALE post-step alignment & diagnostics_row Lx/CurvedBox
    # -------------------------------------------------------------------------
    @testset "(c) ALE post-step alignment, grain_size theta_n & diagnostics_row (V3-P2-04)" begin
        # 1. Moving FreeSurfaceBox: history[end] Nut/Nub/Ta match direct diagnostics on res.ss.su
        qt_fs = Quadtree(2; cells_x=4, cells_y=4)
        xs = collect(range(0.0, 1.0; length=17))
        g_fs0 = FreeSurfaceBox(1.0, xs, [0.02 * cospi(x) for x in xs])
        sq_fs0 = make_semquad(qt_fs, 2; geom=g_fs0)
        th0_fs = [0.1 * sinpi(clamp(height(g_fs0, x, y), 0.0, 1.0)) * cospi(x)
                  for (x, y) in sq_fs0.coords]
        pr_fs = Params(; Ra=1.0e3, H=0.0, eta_law=:const,
                       wall_bc=(:free, :free, :free, :open))
        res_fs = run_semquad_simulation(
            qt_fs, pr_fs, th0_fs; p=2, geom=g_fs0, maxsteps=2, dtmax=2.0e-3,
            linear=:direct, fs_top=true, fs_gamma_top=100.0)
        Nut_post, Nub_post = semquad_nu_walls(res_fs.ss.su, res_fs.qt, res_fs.theta, pr_fs)
        Ta_post = semquad_mean_T(res_fs.ss.su, res_fs.qt, res_fs.theta, pr_fs)
        @test isapprox(res_fs.history[end][3], Nut_post; rtol=1.0e-12, atol=1.0e-12)
        @test isapprox(res_fs.history[end][4], Nub_post; rtol=1.0e-12, atol=1.0e-12)
        @test isapprox(res_fs.history[end][6], Ta_post; rtol=1.0e-12, atol=1.0e-12)

        # 2. solve_semquad_grain_size with moving sq_next & explicit theta_n aligns half-step 1 & 2
        g_fs1 = FreeSurfaceBox(1.0, xs, [0.06 * cospi(x) for x in xs])
        sq_fs1 = make_semquad(qt_fs, 2; geom=g_fs1)
        pr_g = Params(; Ra=1.0e3, H=0.0, eta_law=:composite, eta_T0=0.5,
                      comp_Ad=1.0, comp_Ed=1.0, comp_As=0.5, comp_Es=1.0, comp_n=3.0,
                      grain_m=2.0, grain_p=3.0, grain_k=0.5, grain_E=1.0,
                      grain_recryst=0.0, grain_min=1.0e-3, grain_max=10.0)
        Ng = sq_fs0.N
        d0 = fill(1.0, Ng)
        th_n = zeros(Ng)
        th_np1 = fill(0.15, Ng)
        d1 = solve_semquad_grain_size(sq_fs0, qt_fs, pr_g, d0, d0, th_np1,
                                       zeros(Ng), zeros(Ng), 1.0e-2, 1.0e-2, true;
                                       sq_next=sq_fs1, theta_n=th_n)
        @test all(isfinite, d1) && all(x -> pr_g.grain_min <= x <= pr_g.grain_max, d1)
        # Verify half-step 1 used theta_n (differs from passing theta_n=th_np1)
        d1_same = solve_semquad_grain_size(sq_fs0, qt_fs, pr_g, d0, d0, th_np1,
                                            zeros(Ng), zeros(Ng), 1.0e-2, 1.0e-2, true;
                                            sq_next=sq_fs1, theta_n=th_np1)
        @test maximum(abs, d1 .- d1_same) > 1.0e-6

        # 3. diagnostics_row: Lx != 1 box closure matches AffineBox(I, 0, Lx) to < 1e-12
        qt_w = Quadtree(2; Lx=2.5, cells_x=5, cells_y=2)
        g_aff = AffineBox((1.0, 0.0, 0.0, 1.0), (0.0, 0.0), 2.5)
        sq_wb = make_semquad(qt_w, 2)
        sq_wa = make_semquad(qt_w, 2; geom=g_aff)
        pr_w = Params(; Ra=1.0e3, H=0.5, eta_law=:expT, deta_T=1.0, bc=:free)
        th_w = [0.05 * sinpi(y) * cospi(x / 2.5) for (x, y) in sq_wb.coords]
        ux_w = [0.3 * sinpi(x / 2.5) * cospi(y) for (x, y) in sq_wb.coords]
        uz_w = [-0.3 * (1.0 / 2.5) * cospi(x / 2.5) * sinpi(y) for (x, y) in sq_wb.coords]
        ev0_w = zeros(length(qt_w.leaves))
        sd_wb = QuaST._step_diagnostics(sq_wb, qt_w, pr_w, th_w, th_w, th_w,
                                        ux_w, uz_w, 1.0e-3, 1.0e-3, 1, 1.0e-3, ev0_w,
                                        PhaseTransition[], :galerkin, (x, y) -> 1.0,
                                        0.0, 0.0, 0.0;
                                        extdiag=false, nu_cbf=false, lat_theta_used=nothing)
        sd_wa = QuaST._step_diagnostics(sq_wa, qt_w, pr_w, th_w, th_w, th_w,
                                        ux_w, uz_w, 1.0e-3, 1.0e-3, 1, 1.0e-3, ev0_w,
                                        PhaseTransition[], :galerkin, (x, y) -> 1.0,
                                        0.0, 0.0, 0.0;
                                        extdiag=false, nu_cbf=false, lat_theta_used=nothing)
        @test abs(sd_wb.closure - sd_wa.closure) < 1.0e-12

        # 4. CurvedBox with refstate === nothing closes steady conduction closure (col 13)
        #    (pre-V3-P2-04 omitted `base_curv` when refstate===nothing, leaving ~0.53 error!)
        qt_c = Quadtree(2; cells_x=4, cells_y=4)
        g_c = CurvedBox(0.15, 1.0)
        sq_c = make_semquad(qt_c, 2; geom=g_c)
        Nc = sq_c.N
        zc = zeros(Nc)
        ev0_c = zeros(length(qt_c.leaves))
        for Hval in (0.0, 1.0)
            pr_c = Params(; Ra=0.0, H=Hval, eta_law=:expT, deta_T=1.0, bc=:free)
            th_c = zeros(Nc); thp_c = zeros(Nc)
            for s in 1:16
                th_n = solve_semquad_energy(sq_c, qt_c, pr_c, th_c, thp_c, zc, zc, 0.5, 0.5, s == 1)
                thp_c = th_c; th_c = th_n
            end
            sd_c = QuaST._step_diagnostics(sq_c, qt_c, pr_c, th_c, thp_c, thp_c,
                                           zc, zc, 0.5, 0.5, 16, 8.0, ev0_c,
                                           PhaseTransition[], :galerkin,
                                           (x, y) -> 1.0, 0.0, 0.0, 0.0;
                                           extdiag=false, nu_cbf=false, lat_theta_used=nothing)
            @test abs(sd_c.closure) < 0.01
            bc_int = QuaST._semquad_base_curvature_integral(g_c, sq_c, pr_c)
            @test abs(bc_int) > 0.1      # nonzero on CurvedBox even when refstate === nothing!
            lbm_c = semquad_heat_budget(sq_c, qt_c, pr_c, th_c; ux=zc, uz=zc)
            @test abs(lbm_c.flux + bc_int) < 0.01
        end

        # 5. Flat FreeSurfaceAnnulus with refstate === nothing has base_curv == 0 (< 1e-13)
        qt_fa = Quadtree(2; cells_x=2, cells_y=6, seam=:periodic)
        phis_fa = collect(range(0.0, 2.0 * pi; length=17))
        g_fa = FreeSurfaceAnnulus(1.22, 2.22, 2.0 * pi, phis_fa, zeros(17); seam=:periodic)
        sq_fa = make_semquad(qt_fa, 2; geom=g_fa)
        pr_fa = Params(; Ra=1.0e3, H=0.5, eta_law=:const, bc=:free)
        @test abs(QuaST._semquad_base_curvature_integral(g_fa, sq_fa, pr_fa)) < 1.0e-13
    end

    # -------------------------------------------------------------------------
    # (d) V3-P2-07: XDMF/VTP hygiene & independent free_surface_prev smoothing
    # -------------------------------------------------------------------------
    @testset "(d) XDMF/VTP I/O hygiene & free_surface_prev smoothing persistence (V3-P2-07)" begin
        td = mktempdir()
        qt = Quadtree(1; cells_x=2, cells_y=2)
        sq = make_semquad(qt, 2)
        N = sq.N
        u0 = zeros(N)

        # 1. XDMF rejects duplicate scalar/vector names & invalid characters atomically
        h5_bad = joinpath(td, "bad_dup.h5"); xdmf_bad = joinpath(td, "bad_dup.xdmf")
        @test_throws ArgumentError export_xdmf(h5_bad, xdmf_bad, sq;
                                               fields=["vel" => u0],
                                               vectors=["vel" => (u0, u0)])
        @test !isfile(h5_bad) && !isfile(xdmf_bad)
        for bad_nm in ("a/b", "a:b", "a\nb", "a\rb", "a&b", "a<b", "a\"b", ".", "..", "")
            @test_throws ArgumentError export_xdmf(h5_bad, xdmf_bad, sq;
                                                   fields=[bad_nm => u0])
            @test !isfile(h5_bad)
        end
        @test_throws ArgumentError export_xdmf(h5_bad, xdmf_bad, sq;
                                               fields=["T" => u0], name="bad\nname")
        # Valid XDMF write + series check
        h5_ok = joinpath(td, "ok.h5"); xdmf_ok = joinpath(td, "ok.xdmf")
        export_xdmf(h5_ok, xdmf_ok, sq; fields=["T" => u0], vectors=["u" => (u0, u0)], t=0.1)
        @test isfile(h5_ok) && isfile(xdmf_ok)
        ser_ok = joinpath(td, "series.xdmf")
        export_xdmf_series(ser_ok, [h5_ok])
        @test isfile(ser_ok)

        # 2. VTU/VTP tracer export refuses NaN/Inf in coordinates & fields atomically
        sw_ok = init_tracers(sq, (x, y) -> 0.5; per_leaf=2, seed=1,
                             track_chi=true, track_stress=true)
        vtu_bad = joinpath(td, "tr_bad.vtu"); vtp_bad = joinpath(td, "tr_bad.vtp")
        sw_nan_x = copy(sw_ok); sw_nan_x.x[1] = NaN
        @test_throws ArgumentError export_vtu_tracers(vtu_bad, sw_nan_x)
        @test_throws ArgumentError export_vtp_tracers(vtp_bad, sw_nan_x)
        @test !isfile(vtu_bad) && !isfile(vtp_bad)

        sw_inf_c = copy(sw_ok); sw_inf_c.C[1, 1] = Inf
        @test_throws ArgumentError export_vtu_tracers(vtu_bad, sw_inf_c)
        @test_throws ArgumentError export_vtp_tracers(vtp_bad, sw_inf_c)

        sw_nan_chi = copy(sw_ok); sw_nan_chi.chi[1] = NaN
        @test_throws ArgumentError export_vtu_tracers(vtu_bad, sw_nan_chi)

        sw_nan_txx = copy(sw_ok); sw_nan_txx.txx[1] = NaN
        @test_throws ArgumentError export_vtp_tracers(vtp_bad, sw_nan_txx)
        @test !isfile(vtu_bad) && !isfile(vtp_bad)

        # Valid tracer VTU/VTP succeeds
        vtu_ok = joinpath(td, "tr_ok.vtu"); vtp_ok = joinpath(td, "tr_ok.vtp")
        export_vtu_tracers(vtu_ok, sw_ok); export_vtp_tracers(vtp_ok, sw_ok)
        @test isfile(vtu_ok) && isfile(vtp_ok)

        # 3. Independent free_surface_prev smoothing persistence (FreeSurfaceBox & FreeSurfaceAnnulus)
        xs9 = collect(range(0.0, 1.0; length=9))
        g_cur_b = FreeSurfaceBox(1.0, xs9, [0.03 * sinpi(x) for x in xs9];
                                 ale_smoothing=:weighted_laplace, ale_stiff_wall=12.0, ny_h=11)
        g_prv_b = FreeSurfaceBox(1.0, xs9, zeros(9); ale_smoothing=:linear)
        ck_b = joinpath(td, "ck_fs_box.h5")
        ss_b = make_semstokes(qt, 2; geom=g_cur_b)
        save_semquad_state(ck_b, qt, zeros(ss_b.su.N), zeros(ss_b.su.N),
                           zeros(ss_b.su.N), zeros(ss_b.su.N), zeros(ss_b.sp.N);
                           t=0.01, dt=0.01, dt_prev=0.01, step=1, p=2,
                           free_surface=g_cur_b, free_surface_prev=g_prv_b)
        ld_b = load_semquad_state(ck_b)
        @test ld_b.free_surface.harmonic !== nothing &&
              ld_b.free_surface.harmonic.mode === :weighted_laplace &&
              ld_b.free_surface.harmonic.stiff_wall == 12.0 &&
              length(ld_b.free_surface.harmonic.t_knots) == 11
        @test ld_b.free_surface_prev.harmonic === nothing   # preserved as :linear!
        # Verify all root attributes are in CHECKPOINT_RESERVED_ATTRS
        h5open(ck_b, "r") do f
            for k in keys(HDF5.attrs(f))
                @test k in QuaST.CHECKPOINT_RESERVED_ATTRS
            end
        end

        # Reverse direction on FreeSurfaceAnnulus: cur=:linear, prev=:laplace (nr_h=9)
        qt_a = Quadtree(1; cells_x=2, cells_y=6, seam=:periodic)
        phis17 = collect(range(0.0, 2.0 * pi; length=17))
        g_cur_a = FreeSurfaceAnnulus(1.22, 2.22, 2.0 * pi, phis17, zeros(17);
                                     seam=:periodic, ale_smoothing=:linear)
        g_prv_a = FreeSurfaceAnnulus(1.22, 2.22, 2.0 * pi, phis17,
                                     [0.02 * cos(2.0 * p) for p in phis17];
                                     seam=:periodic, ale_smoothing=:laplace, nr_h=9)
        ck_a = joinpath(td, "ck_fs_ann.h5")
        ss_a = make_semstokes(qt_a, 2; geom=g_cur_a)
        save_semquad_state(ck_a, qt_a, zeros(ss_a.su.N), zeros(ss_a.su.N),
                           zeros(ss_a.su.N), zeros(ss_a.su.N), zeros(ss_a.sp.N);
                           t=0.01, dt=0.01, dt_prev=0.01, step=1, p=2,
                           free_surface=g_cur_a, free_surface_prev=g_prv_a)
        ld_a = load_semquad_state(ck_a)
        @test ld_a.free_surface.harmonic === nothing
        @test ld_a.free_surface_prev.harmonic !== nothing &&
              ld_a.free_surface_prev.harmonic.mode === :laplace &&
              length(ld_a.free_surface_prev.harmonic.s_knots) == 9
    end
end
