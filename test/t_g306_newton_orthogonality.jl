# G306: Stage V1 — full orthogonality of matrix-free Newton-Krylov + GMG:
#   (a) Per-wall BCs (`wall_bc`, `wall_u`, `wall_un`, `wall_t`, `wall_tn`,
#       `:open` walls, time-dependent `(x, y, t)` closures), initial velocity
#       projection (`V2-BUG-004`), MG coarse/sparse `wall_bc` forwarding
#       (`V2-BUG-001`), and `_saddle_key` non-collision (`V2-BUG-002`).
#   (b) TALA/ALA `refstate` + `compress_p` + `heating_adiabatic` +
#       `heating_dissipation` + `rho_ref_weight` exact JVP (central FD check on
#       both `CartesianBox` and `PolarAnnulus`), high-contrast BFBT safety
#       (`V2-BUG-003`), and multi-step Newton `:direct`/`:mg` == Picard parity.
#   (c) `deviatoric = true` (3-D `tr/3` trace) exact tangents: sparse &
#       matrix-free `Kgeo`/`Kp` parity, central FD check of `Kgeo`, `Kp`,
#       `_semquad_jvp_ku`, and `assemble_semquad_deta_chi`, plus coupled
#       deviatoric composite + DP yielding + strain weakening ALA Newton-MG run.
#   (d) `H_half_life < Inf` + `nu_cbf = true` parity on Newton `:mg`.
using Test, QuaST, LinearAlgebra, SparseArrays

@testset "G306 Stage V1: Newton-MG full orthogonality" begin
    function _g306_box(level::Int; Lx::Float64=1.0, cells_x::Int=1, cells_y::Int=1)
        qt = Quadtree(level; Lx=Lx, cells_x=cells_x, cells_y=cells_y)
        for _ in 1:level, lf in collect(qt.leaves)
            refine!(qt, lf)
        end
        balance!(qt)
        return qt
    end

    function _g306_annulus(nr::Int, nt::Int; seam::Symbol=:periodic)
        g = PolarAnnulus(1.22, 2.22, 2.0 * pi; seam=seam)
        qt = Quadtree(0; cells_x=nr, cells_y=nt,
                      seam=(seam === :periodic ? :periodic : :none))
        return g, qt
    end

    # =========================================================================
    # (a) Per-wall BCs (:open, wall_u, wall_un, wall_t, wall_tn, (x,y,t))
    # =========================================================================
    @testset "(a) Per-wall & :open time-dependent BCs on Newton-MG" begin
        qt = _g306_box(1; Lx=1.5, cells_x=3, cells_y=2)
        ss = make_semstokes(qt, 2)
        sq = ss.su
        th0 = [0.08 * sinpi(y) * cospi(x / 1.5) for (x, y) in sq.coords]

        # Open right wall, time-varying inflow on left, time-varying traction on
        # top and open right wall, nonlinear temperature-dependent viscosity
        u_in(x, y, t) = 0.25 * (1.0 + 2.0 * t) * sinpi(y)
        t_top(x, y, t) = -0.1 * (1.0 + t) * sinpi(x / 1.5)
        tn_right(x, y, t) = -0.5 * (1.0 + 0.5 * t) * (1.0 - y)
        pr_open = Params(Ra=2.0e3, H=0.0, eta_law=:expT, deta_T=10.0,
                         bc=:free,
                         wall_bc=(:rigid, :open, :rigid, :free),
                         wall_un=(u_in, nothing, nothing, nothing),
                         wall_t=(nothing, nothing, nothing, t_top),
                         wall_tn=(nothing, tn_right, nothing, nothing))

        r_pic = run_semquad_simulation(qt, pr_open, copy(th0); p=2,
                                       maxsteps=3, tstop=3.0e-3, dt0=1.0e-3,
                                       dtmax=1.0e-3, cfl=0.0, linear=:direct,
                                       maxpic=30, pic_tol=1.0e-9,
                                       pic_mode=:picard, verbose=false)
        r_nd = run_semquad_simulation(qt, pr_open, copy(th0); p=2,
                                      maxsteps=3, tstop=3.0e-3, dt0=1.0e-3,
                                      dtmax=1.0e-3, cfl=0.0, linear=:direct,
                                      maxpic=20, pic_tol=1.0e-9,
                                      pic_mode=:newton, pic_diag=true,
                                      verbose=false)
        @test all(d -> !d.fallback, SEMQUAD_PIC_DIAG[])
        r_nmg = run_semquad_simulation(qt, pr_open, copy(th0); p=2,
                                       maxsteps=3, tstop=3.0e-3, dt0=1.0e-3,
                                       dtmax=1.0e-3, cfl=0.0, linear=:mg,
                                       maxpic=20, pic_tol=1.0e-9,
                                       pic_mode=:newton, pic_diag=true,
                                       verbose=false)
        @test all(d -> !d.fallback, SEMQUAD_PIC_DIAG[])
        @test maximum(abs, r_nd.theta .- r_pic.theta) < 1.0e-7
        @test maximum(abs, r_nd.ux .- r_pic.ux) < 1.0e-7
        @test maximum(abs, r_nd.uz .- r_pic.uz) < 1.0e-7
        @test maximum(abs, r_nd.pv .- r_pic.pv) < 1.0e-6
        @test maximum(abs, r_nmg.theta .- r_pic.theta) < 1.0e-7
        @test maximum(abs, r_nmg.ux .- r_pic.ux) < 1.0e-7
        @test maximum(abs, r_nmg.uz .- r_pic.uz) < 1.0e-7
        @test maximum(abs, r_nmg.pv .- r_pic.pv) < 1.0e-6
        # Verify exact time-varying inflow BC at final t = 3e-3 on left wall
        left_ids = [i for i in 1:sq.N if sq.coords[i][1] < 1.0e-12]
        @test !isempty(left_ids)
        @test maximum(abs, [r_nmg.ux[i] - u_in(sq.coords[i]..., r_nmg.t)
                            for i in left_ids]) < 1.0e-12

        # V2-BUG-004: direct semquad_step_newton call starting from zero ux/uz
        # with nonzero time-dependent wall_u (lid-driven cavity) snaps wall DOFs
        # onto u0 + range(Cu) and converges cleanly on both :direct and :mg.
        u_lid(x, y, t) = 0.5 * (1.0 + 4.0 * t) * sinpi(x / 1.5)^2
        pr_lid = Params(Ra=5.0e2, H=0.0, eta_law=:expT, deta_T=5.0,
                        bc=:rigid,
                        wall_u=(nothing, nothing, nothing, u_lid))
        lvs_lid = Set(qt.leaves)
        mk_lid = (th, uf, pf=nothing) -> begin
            ef = (x, y) -> semquad_eta_at(sq, th, x, y, pr_lid, lvs_lid)
            (ef, nothing, nothing)
        end
        n_lid_mg = semquad_step_newton(ss, qt, pr_lid, copy(th0), copy(th0),
                                       zeros(sq.N), zeros(sq.N), zeros(ss.sp.N),
                                       mk_lid; dt=1.0e-3, dt_prev=1.0e-3,
                                       firststep=true, t=0.05, tol=1.0e-9,
                                       linear=:mg)
        n_lid_d = semquad_step_newton(ss, qt, pr_lid, copy(th0), copy(th0),
                                      zeros(sq.N), zeros(sq.N), zeros(ss.sp.N),
                                      mk_lid; dt=1.0e-3, dt_prev=1.0e-3,
                                      firststep=true, t=0.05, tol=1.0e-9,
                                      linear=:direct)
        @test n_lid_mg.converged && n_lid_d.converged
        @test maximum(abs, n_lid_mg.ux .- n_lid_d.ux) < 1.0e-7
        @test maximum(abs, n_lid_mg.theta .- n_lid_d.theta) < 1.0e-7
        top_ids = [i for i in 1:sq.N if abs(sq.coords[i][2] - 1.0) < 1.0e-12]
        @test maximum(abs, [n_lid_mg.ux[i] - u_lid(sq.coords[i]..., 0.05)
                            for i in top_ids]) < 1.0e-12

        # V2-BUG-001: sparse MG rediscretization with :open wall_bc builds and
        # matches direct solve; V2-BUG-002: _saddle_key distinguishes wall_bc.
        qt_mg = _g306_box(2)
        ss_mg = make_semstokes(qt_mg, 2)
        z2 = (x, y) -> 0.0
        etaf = (x, y) -> 1.0 + 2.0 * y
        wbc1 = (:rigid, :open, :rigid, :free)
        wbc2 = (:open, :rigid, :rigid, :free)
        u_d, p_d, _ = solve_semquad_stokes_var(
            ss_mg, qt_mg, etaf, z2, (x, y) -> sinpi(x) * sinpi(y), z2, z2;
            bc=:free, wall_bc=wbc1, linear=:direct)
        u_m, p_m, _ = solve_semquad_stokes_var(
            ss_mg, qt_mg, etaf, z2, (x, y) -> sinpi(x) * sinpi(y), z2, z2;
            bc=:free, wall_bc=wbc1, linear=:mg, mg_operator=:sparse,
            mg_coarse=:rediscretize, mg_tol=1.0e-10)
        @test norm(u_m - u_d) / max(norm(u_d), 1.0e-30) < 1.0e-7
        @test norm(p_m - p_d) / max(norm(p_d), 1.0e-30) < 1.0e-7
        k1 = QuaST._saddle_key(qt_mg, CartesianBox(qt_mg), 2, :free, 100, 40;
                               wall_bc=wbc1)
        k2 = QuaST._saddle_key(qt_mg, CartesianBox(qt_mg), 2, :free, 100, 40;
                               wall_bc=wbc2)
        k_def = QuaST._saddle_key(qt_mg, CartesianBox(qt_mg), 2, :free, 100, 40)
        k_ns = QuaST._saddle_key(qt_mg, CartesianBox(qt_mg), 2, :free, 100, 40;
                                 nonsym_tag=UInt64(12345))
        @test k1 != k2
        @test k_def != k_ns
    end

    # =========================================================================
    # (b) TALA/ALA refstate + compress_p + adiabatic + dissipation JVP & MG
    # =========================================================================
    @testset "(b) TALA/ALA refstate + compress_p + heating JVP & Newton-MG" begin
        rs = SemRefState(Tsurf=0.091, alpha=0.5, cp=1.0, g=1.0, rho0=1.0,
                         rho_fun=y -> exp(0.5 * (1.0 - y)))
        # deta_T = 200.0 gives >100x contrast so MG selects :bfbt (exercising
        # V2-BUG-003 non-symmetric ALA BFBT safety); Ra = 1e3 with dt = 2e-4
        # keeps CFL < 1 so viscous dissipation stays well-posed.
        pr_ala = Params(Ra=1.0e3, H=0.0, eta_law=:expT, deta_T=200.0,
                        eta_min=1.0e-3,
                        bc=:free, Di=0.5, refstate=rs,
                        rho_ref_weight=true, compress_p=true,
                        compress_gamma=1.0,
                        heating_adiabatic=true, heating_dissipation=true,
                        deviatoric=true,
                        Twall_top=0.091, Twall_bot=1.091)

        # (b.1) Exact FD check of semquad_step_jvp on compressible ALA
        # (box AND PolarAnnulus) including Pcm, rho*alpha, deviatoric,
        # adiabatic heating, viscous dissipation (d/du and d/dtheta), and
        # nonlinear visco-plastic DP yielding + eta_ref.
        for (label, g, qt_fd) in (
            ("CartesianBox", CartesianBox(1.0), _g306_box(1)),
            ("PolarAnnulus", _g306_annulus(2, 8)...)
        )
            ss_fd = make_semstokes(qt_fd, 2; geom=g)
            sq_fd = ss_fd.su
            N = sq_fd.N
            lvs = Set(qt_fd.leaves)
            pr_fd = Params(Ra=2.0e3, H=0.0, eta_law=:expT, deta_T=15.0,
                           bc=:free, Di=0.5, refstate=rs,
                           rho_ref_weight=true, compress_p=true,
                           compress_gamma=1.0,
                           heating_adiabatic=true, heating_dissipation=true,
                           deviatoric=true,
                           yield_c=1.0e2, yield_phi=0.2, yield_taumax=1.0e4,
                           eta_min=1.0e-3, eta_ref=2.0,
                           Twall_top=0.091, Twall_bot=1.091)
            th_n = [0.05 * sinpi(height(g, x, y)) * cos(2.0 * x + y)
                    for (x, y) in sq_fd.coords]
            th_cur = [0.06 * sinpi(height(g, x, y)) * (0.7 * cos(2.0 * x) + 0.3 * sin(y))
                      for (x, y) in sq_fd.coords]
            u_base = vcat([0.2 * sin(2.0 * x + 0.5 * y) for (x, y) in sq_fd.coords],
                          [0.15 * cos(x - 1.5 * y) for (x, y) in sq_fd.coords])
            p_base = [5.0 + 1.5 * sin(x + y) for (x, y) in ss_fd.sp.coords]

            mk_fd = (th, uf, pf=nothing) -> begin
                ux_b = uf[1:N]; uz_b = uf[(N + 1):(2N)]
                inv_ref = 1.0 / pr_fd.eta_ref
                T_at(x, y) = (g isa CartesianBox ? semquad_base_T(pr_fd, y) :
                              semquad_base_T(pr_fd, g, x, y)) +
                             QuaST._semquad_eval_at(sq_fd, th, x, y, lvs)
                h_at(x, y) = g isa CartesianBox ? y : height(g, x, y)
                ed_at(x, y) = semquad_strain_rate_at(sq_fd, ux_b, uz_b, x, y, lvs)
                p_at(x, y) = QuaST._semquad_eval_at(ss_fd.sp, pf, x, y, lvs) * pr_fd.eta_ref
                ef = (x, y) -> semquad_visco_plastic_eta(
                    T_at(x, y), h_at(x, y), ed_at(x, y), p_at(x, y), pr_fd) * inv_ref
                dTf = (x, y) -> semquad_dp_deta_T(
                    T_at(x, y), h_at(x, y), ed_at(x, y), p_at(x, y), pr_fd) * inv_ref
                def = (x, y, ed) -> semquad_deta_dp_eps(
                    T_at(x, y), h_at(x, y), ed, p_at(x, y), pr_fd) * inv_ref
                dpf = (x, y, ed, p) -> semquad_deta_dp(
                    T_at(x, y), h_at(x, y), ed, p * pr_fd.eta_ref, pr_fd)
                (ef, dTf, def, dpf)
            end

            Pcm = QuaST.compress_block_fun(ss_fd, qt_fd, pr_fd)
            c0 = QuaST._semquad_step_residual_ctx(
                ss_fd, qt_fd, pr_fd, th_n, th_n, th_cur, u_base, p_base,
                mk_fd, lvs; dt=1.0e-3, dt_prev=1.0e-3, firststep=true,
                mass_form=:anelastic, compress_block=Pcm, use_mg=true)
            # Project base state onto the constrained affine subspace
            u_base = c0.sys.u0 + c0.sys.Cu * u_base[c0.sys.free]
            p_base = c0.sys.p0 + c0.sys.Cp * p_base[c0.sys.pfree]
            th_cur = c0.parts.u0 + c0.parts.Cfree * th_cur[c0.parts.free]
            c0 = QuaST._semquad_step_residual_ctx(
                ss_fd, qt_fd, pr_fd, th_n, th_n, th_cur, u_base, p_base,
                mk_fd, lvs; dt=1.0e-3, dt_prev=1.0e-3, firststep=true,
                mass_form=:anelastic, compress_block=Pcm, use_mg=true)

            nf, nfp, nt = c0.nf, c0.nfp, c0.nt
            dx = [sin(1.3 * k) for k in 1:(nf + nfp + nt)]
            dx ./= norm(dx)
            if g isa CartesianBox
                Mv_x = nothing
                Mv = QuaST.buoyancy_mass_matrix(sq_fd, pr_fd)
            else
                Mv_x, Mv = QuaST._semquad_mapped_buoyancy_masses(sq_fd, pr_fd)
            end
            applyKtan = (out, v) -> semquad_apply_Ktan_red!(
                out, c0.sys.mfop, c0.sys.Cu, c0.sys.mfetav, c0.geo_data, v,
                c0.sys.mfwork; scale=1.0)
            applyKp = (c0.kp_data !== nothing && c0.kp_data.has_kp) ?
                      ((out, vp) -> QuaST._semquad_apply_Kp_red!(
                          out, c0.sys.mfop, c0.sys.Cu, c0.sys.Cp, c0.kp_data,
                          vp; zero_out=true)) : nothing

            y_ana = QuaST.semquad_step_jvp(
                c0, th_cur, u_base, dx, Mv; N=N, sq=sq_fd, q=ss_fd.q,
                pr=pr_fd, applyKtan=applyKtan, applyKp=applyKp, Mv_x=Mv_x)
            eps_fd = 1.0e-6
            du = c0.sys.Cu * dx[1:nf]
            dp = c0.sys.Cp * dx[(nf + 1):(nf + nfp)]
            dth = c0.parts.Cfree * dx[(nf + nfp + 1):end]
            cp = QuaST._semquad_step_residual_ctx(
                ss_fd, qt_fd, pr_fd, th_n, th_n, th_cur .+ eps_fd .* dth,
                u_base .+ eps_fd .* du, p_base .+ eps_fd .* dp, mk_fd, lvs;
                dt=1.0e-3, dt_prev=1.0e-3, firststep=true,
                mass_form=:anelastic, compress_block=Pcm, use_mg=true)
            cm = QuaST._semquad_step_residual_ctx(
                ss_fd, qt_fd, pr_fd, th_n, th_n, th_cur .- eps_fd .* dth,
                u_base .- eps_fd .* du, p_base .- eps_fd .* dp, mk_fd, lvs;
                dt=1.0e-3, dt_prev=1.0e-3, firststep=true,
                mass_form=:anelastic, compress_block=Pcm, use_mg=true)
            y_fd = (vcat(cp.rS, cp.rC, cp.rE) .- vcat(cm.rS, cm.rC, cm.rE)) ./
                   (2.0 * eps_fd)
            rel_err_S = norm(y_ana[1:nf] - y_fd[1:nf]) /
                        max(norm(y_fd[1:nf]), 1.0e-30)
            rel_err_C = norm(y_ana[(nf + 1):(nf + nfp)] - y_fd[(nf + 1):(nf + nfp)]) /
                        max(norm(y_fd[(nf + 1):(nf + nfp)]), 1.0e-30)
            rel_err_E = norm(y_ana[(nf + nfp + 1):end] - y_fd[(nf + nfp + 1):end]) /
                        max(norm(y_fd[(nf + nfp + 1):end]), 1.0e-30)
            @test rel_err_S < 1.0e-5
            @test rel_err_C < 1.0e-8
            @test rel_err_E < 1.0e-5
        end

        # (b.2) Multi-step King-2010-style compressible ALA on CartesianBox
        # (deta_T = 200 triggers :bfbt in MG -> exercises V2-BUG-003 + nu_cbf)
        qt_ala = _g306_box(2)
        sq_ala = make_semquad(qt_ala, 2)
        th_ala0 = [0.05 * sinpi(y) * cospi(x) +
                   (1.091 - y - semquad_Tad(rs, y))
                   for (x, y) in sq_ala.coords]
        r_ala_pic = run_semquad_simulation(
            qt_ala, pr_ala, copy(th_ala0); p=2, maxsteps=3, tstop=6.0e-4,
            dt0=2.0e-4, dtmax=2.0e-4, cfl=0.0, linear=:direct,
            mass_form=:anelastic, nu_cbf=true, maxpic=35, pic_tol=1.0e-9,
            pic_mode=:picard, verbose=false)
        r_ala_nd = run_semquad_simulation(
            qt_ala, pr_ala, copy(th_ala0); p=2, maxsteps=3, tstop=6.0e-4,
            dt0=2.0e-4, dtmax=2.0e-4, cfl=0.0, linear=:direct,
            mass_form=:anelastic, nu_cbf=true, maxpic=20, pic_tol=1.0e-9,
            pic_mode=:newton, pic_diag=true, verbose=false)
        @test all(d -> !d.fallback, SEMQUAD_PIC_DIAG[])
        r_ala_nmg = run_semquad_simulation(
            qt_ala, pr_ala, copy(th_ala0); p=2, maxsteps=3, tstop=6.0e-4,
            dt0=2.0e-4, dtmax=2.0e-4, cfl=0.0, linear=:mg,
            mass_form=:anelastic, nu_cbf=true, maxpic=20, pic_tol=1.0e-9,
            pic_mode=:newton, pic_diag=true, verbose=false)
        @test all(d -> !d.fallback, SEMQUAD_PIC_DIAG[])
        @test maximum(abs, r_ala_nd.theta .- r_ala_pic.theta) < 1.0e-7
        @test norm(r_ala_nd.ux .- r_ala_pic.ux) / max(norm(r_ala_pic.ux), 1.0) < 1.0e-7
        @test norm(r_ala_nd.pv .- r_ala_pic.pv) / max(norm(r_ala_pic.pv), 1.0) < 1.0e-6
        @test maximum(abs, r_ala_nmg.theta .- r_ala_pic.theta) < 1.0e-7
        @test norm(r_ala_nmg.ux .- r_ala_pic.ux) / max(norm(r_ala_pic.ux), 1.0) < 1.0e-7
        @test norm(r_ala_nmg.pv .- r_ala_pic.pv) / max(norm(r_ala_pic.pv), 1.0) < 1.0e-6
        @test norm(r_ala_nmg.history[end] .- r_ala_pic.history[end]) /
              max(norm(r_ala_pic.history[end]), 1.0) < 1.0e-6

        # (b.3) Mapped PolarAnnulus compressible ALA Newton-MG == Picard
        g_ann, qt_ann = _g306_annulus(3, 12)
        sq_ann = make_semquad(qt_ann, 2; geom=g_ann)
        th_ann0 = [0.05 * sinpi(height(g_ann, x, y)) * cos(3.0 * atan(y, x)) +
                   (1.091 - height(g_ann, x, y) - semquad_Tad(rs, height(g_ann, x, y)))
                   for (x, y) in sq_ann.coords]
        pr_ann = Params(Ra=2.0e3, H=0.0, eta_law=:expT, deta_T=10.0,
                        bc=:free, Di=0.5, refstate=rs,
                        rho_ref_weight=true, compress_p=true,
                        compress_gamma=1.0,
                        heating_adiabatic=true, heating_dissipation=true,
                        deviatoric=true,
                        Twall_top=0.091, Twall_bot=1.091)
        r_ap = run_semquad_simulation(
            qt_ann, pr_ann, copy(th_ann0); p=2, geom=g_ann, maxsteps=2,
            tstop=2.0e-3, dt0=1.0e-3, dtmax=1.0e-3, cfl=0.0, linear=:direct,
            mass_form=:anelastic, maxpic=35, pic_tol=1.0e-10,
            pic_mode=:picard, verbose=false)
        r_an = run_semquad_simulation(
            qt_ann, pr_ann, copy(th_ann0); p=2, geom=g_ann, maxsteps=2,
            tstop=2.0e-3, dt0=1.0e-3, dtmax=1.0e-3, cfl=0.0, linear=:mg,
            mass_form=:anelastic, maxpic=20, pic_tol=1.0e-10,
            pic_mode=:newton, pic_diag=true, verbose=false)
        @test all(d -> !d.fallback, SEMQUAD_PIC_DIAG[])
        @test maximum(abs, r_an.theta .- r_ap.theta) < 1.0e-7
        @test maximum(abs, r_an.ux .- r_ap.ux) < 1.0e-7
    end

    # =========================================================================
    # (c) deviatoric = true (3-D tr/3) sparse vs matrix-free Kgeo/Kp & FD check
    # =========================================================================
    @testset "(c) deviatoric=true exact tangents (Kgeo, Kp, JVP, Kchi)" begin
        z2 = (x, y) -> 0.0
        for (label, g, qt_d) in (
            ("CartesianBox", CartesianBox(1.0), _g306_box(2)),
            ("PolarAnnulus", _g306_annulus(2, 8)...)
        )
            ss_d = make_semstokes(qt_d, 2; geom=g)
            sq_d = ss_d.su
            N = sq_d.N
            # Deliberately non-divergence-free velocity (div u != 0) so 3-D tr/3
            # differs sharply from deviatoric=false!
            u_div = vcat([0.3 * x^2 + 0.1 * sin(2.0 * y) for (x, y) in sq_d.coords],
                         [0.25 * y^2 - 0.15 * cos(2.0 * x) for (x, y) in sq_d.coords])
            p_f = [2.0 + 0.5 * x + 0.4 * y for (x, y) in ss_d.sp.coords]
            v_test = [sin(1.7 * k) for k in 1:(2 * N)]
            etaf = (x, y) -> 1.0 + 0.5 * sin(x + y)^2
            gcoef = (x, y, ed) -> -0.35 / (1.0 + ed)
            pcoef = (x, y, ed, p) -> 0.25 / (1.0 + 0.2 * abs(p) + ed)

            for sfty in (0.0, 0.1)
                asm = solve_semquad_stokes_var(
                    ss_d, qt_d, etaf, z2, z2, z2, z2;
                    bc=:free, deviatoric=true, assemble_only=true,
                    geo_u=u_div, geo_coef=gcoef, geo_spd_safety=sfty,
                    dp_u=u_div, dp_pfield=p_f, dp_coef=pcoef)
                op = semquad_kop(ss_d, qt_d; deviatoric=true)
                etav = QuaST.semquad_eta_lanes(op, semquad_eta_field(op, etaf))
                kg = semquad_kgeo_data(op, u_div, gcoef; etav=etav,
                                       geo_spd_safety=sfty)
                y_mf = zeros(2 * N)
                semquad_apply_Kgeo!(y_mf, op, kg, v_test)
                y_sp = asm.Kgeo * v_test
                @test norm(y_mf - y_sp) / max(norm(y_sp), 1.0e-30) < 1.0e-12

                # Check reduced Ktan_red! matches Cu'*(K + Kgeo)*Cu
                vr = [cos(0.9 * k) for k in 1:size(asm.Cu, 2)]
                wk = SemQuadKWork(op)
                yt_mf = zeros(size(asm.Cu, 2))
                semquad_apply_Ktan_red!(yt_mf, op, asm.Cu, etav, kg, vr, wk)
                yt_sp = asm.Kred * vr
                @test norm(yt_mf - yt_sp) / max(norm(yt_sp), 1.0e-30) < 1.0e-12

                # Check matrix-free Kp_red matches sparse Kp_red
                if sfty == 0.0
                    kpd = QuaST._semquad_kp_data(op, ss_d.sp, u_div, p_f, pcoef)
                    vp = [sin(2.1 * k) for k in 1:size(asm.Cp, 2)]
                    yp_mf = zeros(size(asm.Cu, 2))
                    QuaST._semquad_apply_Kp_red!(yp_mf, op, asm.Cu, asm.Cp,
                                                 kpd, vp; zero_out=true)
                    yp_sp = asm.Kp_red * vp
                    @test norm(yp_mf - yp_sp) / max(norm(yp_sp), 1.0e-30) < 1.0e-12
                end
            end

            # Verify deviatoric Kgeo is genuinely different from non-deviatoric
            # when div(u) != 0, and matches central FD of K_dev(eta(edot(u)))*u
            c_raw = (x, y, ed) -> 1.0 + 0.5 / (0.2 + ed)
            dc_raw = (x, y, ed) -> -0.5 / (0.2 + ed)^2
            op_dev = semquad_kop(ss_d, qt_d; deviatoric=true)
            op_ful = semquad_kop(ss_d, qt_d; deviatoric=false)
            kg_dev = semquad_kgeo_data(op_dev, u_div, dc_raw)
            kg_ful = semquad_kgeo_data(op_ful, u_div, dc_raw)
            yd = zeros(2 * N); yf = zeros(2 * N)
            semquad_apply_Kgeo!(yd, op_dev, kg_dev, v_test)
            semquad_apply_Kgeo!(yf, op_ful, kg_ful, v_test)
            @test norm(yd - yf) / max(norm(yd), 1.0e-30) > 1.0e-2

            # Central FD check of d/du [K_dev(eta(edot(u))) * u] along v_test
            lvs_d = Set(qt_d.leaves)
            ed_eval(u) = begin
                ux_e = u[1:N]; uz_e = u[(N + 1):(2N)]
                (x, y) -> c_raw(x, y, semquad_strain_rate_at(sq_d, ux_e, uz_e, x, y, lvs_d))
            end
            Ku_dev(u) = begin
                ev = QuaST.semquad_eta_lanes(op_dev, semquad_eta_field(op_dev, ed_eval(u)))
                o = zeros(2 * N)
                QuaST._semquad_apply_K_raw!(o, op_dev, ev, u, SemQuadKWork(op_dev))
                o
            end
            eps_u = 1.0e-6
            vn = v_test ./ norm(v_test)
            dKu_fd = (Ku_dev(u_div .+ eps_u .* vn) .- Ku_dev(u_div .- eps_u .* vn)) ./
                     (2.0 * eps_u)
            ev0 = QuaST.semquad_eta_lanes(op_dev, semquad_eta_field(op_dev, ed_eval(u_div)))
            dKu_an = zeros(2 * N)
            QuaST._semquad_apply_K_raw!(dKu_an, op_dev, ev0, vn, SemQuadKWork(op_dev))
            semquad_apply_Kgeo!(dKu_an, op_dev, kg_dev, vn; zero_out=false)
            @test norm(dKu_an - dKu_fd) / max(norm(dKu_fd), 1.0e-30) < 1.0e-6

            # Central FD check of _semquad_jvp_ku with deviatoric=true
            pr_dt = Params(Ra=1.0e3, H=0.0, eta_law=:expT, deta_T=5.0,
                           deviatoric=true)
            th_d = [0.2 * sin(x + y) for (x, y) in sq_d.coords]
            dth_d = [0.3 * cos(x - y) for (x, y) in sq_d.coords]
            Ku_th(th) = begin
                ef = (x, y) -> semquad_eta_at(sq_d, th, x, y, pr_dt, lvs_d)
                ev = QuaST.semquad_eta_lanes(op_dev, semquad_eta_field(op_dev, ef))
                o = zeros(2 * N)
                QuaST._semquad_apply_K_raw!(o, op_dev, ev, u_div, SemQuadKWork(op_dev))
                o
            end
            eps_t = 1.0e-6
            jvp_fd = (Ku_th(th_d .+ eps_t .* dth_d) .- Ku_th(th_d .- eps_t .* dth_d)) ./
                     (2.0 * eps_t)
            jvp_an = QuaST._semquad_jvp_ku(sq_d, ss_d.q, pr_dt, th_d, dth_d, u_div)
            @test norm(jvp_an - jvp_fd) / max(norm(jvp_fd), 1.0e-30) < 1.0e-6

            # Central FD check of assemble_semquad_deta_chi(...; deviatoric=true)
            chi_d = [0.4 + 0.1 * sin(x + y) for (x, y) in sq_d.coords]
            dchi_d = [0.2 * cos(2.0 * x - y) for (x, y) in sq_d.coords]
            Ku_chi(ch) = begin
                ef = (x, y) -> 1.0 + 0.8 * QuaST._semquad_eval_at(sq_d, ch, x, y, lvs_d)
                ev = QuaST.semquad_eta_lanes(op_dev, semquad_eta_field(op_dev, ef))
                o = zeros(2 * N)
                QuaST._semquad_apply_K_raw!(o, op_dev, ev, u_div, SemQuadKWork(op_dev))
                o
            end
            kchi_fd = (Ku_chi(chi_d .+ eps_t .* dchi_d) .-
                       Ku_chi(chi_d .- eps_t .* dchi_d)) ./ (2.0 * eps_t)
            Kchi_dev = QuaST.assemble_semquad_deta_chi(
                sq_d, qt_d, (x, y, ed) -> 0.8, u_div; deviatoric=true)
            @test norm(Kchi_dev * dchi_d - kchi_fd) / max(norm(kchi_fd), 1.0e-30) < 1.0e-6
        end

        # (c.2) Coupled deviatoric=true + DP yielding + strain weakening + ALA
        # Newton-MG == Picard parity
        rs_w = SemRefState(Tsurf=0.091, alpha=0.25, cp=1.0, g=1.0, rho0=1.0,
                           rho_fun=y -> exp(0.25 * (1.0 - y)))
        qt_w = _g306_box(2)
        sq_w = make_semquad(qt_w, 2)
        th_w0 = [0.05 * sinpi(y) * cospi(x) +
                 (1.091 - y - semquad_Tad(rs_w, y))
                 for (x, y) in sq_w.coords]
        pr_w = Params(Ra=5.0e3, H=0.0, eta_law=:expT, deta_T=20.0, bc=:free,
                      Di=0.25, refstate=rs_w, rho_ref_weight=true,
                      compress_p=true, heating_adiabatic=true,
                      heating_dissipation=true, deviatoric=true,
                      yield_c=2.0e2, yield_phi=0.1, yield_taumax=5.0e3,
                      eta_min=1.0e-3, weak_f=0.5, weak_eps_ref=1.0,
                      Twall_top=0.091, Twall_bot=1.091)
        rw_p = run_semquad_simulation(qt_w, pr_w, copy(th_w0); p=2,
                                      maxsteps=2, tstop=2.0e-3, dt0=1.0e-3,
                                      dtmax=1.0e-3, cfl=0.0, linear=:direct,
                                      mass_form=:anelastic, maxpic=35,
                                      pic_tol=1.0e-8, pic_mode=:picard,
                                      verbose=false)
        rw_n = run_semquad_simulation(qt_w, pr_w, copy(th_w0); p=2,
                                      maxsteps=2, tstop=2.0e-3, dt0=1.0e-3,
                                      dtmax=1.0e-3, cfl=0.0, linear=:mg,
                                      mass_form=:anelastic, maxpic=20,
                                      pic_tol=1.0e-8, pic_mode=:newton,
                                      newton_geo_safety=0.1, pic_diag=true,
                                      verbose=false)
        @test all(d -> !d.fallback, SEMQUAD_PIC_DIAG[])
        @test maximum(abs, rw_n.theta .- rw_p.theta) < 1.0e-6
        @test norm(rw_n.ux .- rw_p.ux) / max(norm(rw_p.ux), 1.0) < 1.0e-6
    end

    # =========================================================================
    # (d) H_half_life < Inf + nu_cbf = true on Newton-MG
    # =========================================================================
    @testset "(d) H_half_life + nu_cbf on Newton-MG" begin
        qt = _g306_box(2)
        sq = make_semquad(qt, 2)
        th0 = [0.05 * sinpi(y) * cospi(x) for (x, y) in sq.coords]
        pr_hl = Params(Ra=5.0e3, H=4.0, H_half_life=5.0e-3, rho_heating=true,
                       eta_law=:expT, deta_T=10.0, bc=:free)
        rh_p = run_semquad_simulation(qt, pr_hl, copy(th0); p=2, maxsteps=3,
                                      tstop=3.0e-3, dt0=1.0e-3, dtmax=1.0e-3,
                                      cfl=0.0, linear=:direct, nu_cbf=true,
                                      maxpic=30, pic_tol=1.0e-9,
                                      pic_mode=:picard, verbose=false)
        rh_n = run_semquad_simulation(qt, pr_hl, copy(th0); p=2, maxsteps=3,
                                      tstop=3.0e-3, dt0=1.0e-3, dtmax=1.0e-3,
                                      cfl=0.0, linear=:mg, nu_cbf=true,
                                      maxpic=20, pic_tol=1.0e-9,
                                      pic_mode=:newton, pic_diag=true,
                                      verbose=false)
        @test all(d -> !d.fallback, SEMQUAD_PIC_DIAG[])
        @test maximum(abs, rh_n.theta .- rh_p.theta) < 1.0e-7
        @test norm(rh_n.ux .- rh_p.ux) / max(norm(rh_p.ux), 1.0) < 1.0e-7
        @test maximum(abs, rh_n.history[end] .- rh_p.history[end]) < 1.0e-5
    end
end
