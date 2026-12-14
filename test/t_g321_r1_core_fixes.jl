# Gate G321 (Campaign R, Stage R1): Core discretization & physics hemostasis.
# Verifies P0-01 (p=3,4 pressure/buoyancy quadrature), P0-02 (periodic_x FSSA MG),
# P0-04 (AxisymmetricShell DG L2 projection), P0-05 (AxisymmetricShell scalar EV),
# P0-06 (AxisymmetricShell hoop strain in Maxwell/VEP/tracers/weakening/dissipation),
# P0-07 (FreeSurfaceBox volatile ALE uz_mesh), and P0-11 (MaterialModel yield mixing).

@testset "G321: Stage R1 core discretization and physics fixes" begin
    z2 = (x, y) -> 0.0

    # -----------------------------------------------------------------------
    # P0-01: High-order p=2,3,4 pressure/buoyancy mass SPD + Newton JVP-FD
    #        + PolarAnnulus p=4 discrete adjoint Taylor 2nd-order convergence
    # -----------------------------------------------------------------------
    @testset "P0-01: High-order p=2,3,4 quadrature SPD, JVP, and adjoint" begin
        qt = Quadtree(2; Lx=1.0, cells_x=2, cells_y=2)
        for p in (2, 3, 4)
            ss = make_semstokes(qt, p)
            sq = ss.su
            Mp = Matrix(assemble_semquad_pressure_mass(sq))
            emin = minimum(eigvals(Symmetric(Mp)))
            @test emin > 1.0e-5
            # Mapped pressure mass at p=4 must also be strictly SPD
            g_pa = PolarAnnulus(1.22, 2.22, 0.5 * pi; seam=:wall)
            ss_m = make_semstokes(qt, p; geom=g_pa)
            Mp_m = Matrix(assemble_semquad_pressure_mass(ss_m.su))
            @test minimum(eigvals(Symmetric(Mp_m))) > 1.0e-5
            # BFBT diagonal consistency :exact vs :matrix at p=2,3,4
            ef = (x, y) -> exp(-log(100.0) * y)
            wfun = (x, y) -> sqrt(ef(x, y))
            asm = solve_semquad_stokes_var(ss, qt, ef, z2, z2, z2, z2;
                                           bc=:free, assemble_only=true)
            d_mat = QuaST._semquad_bfbt_diag(sq, asm.Cu, ef, wfun; how=:matrix)
            d_ex = QuaST._semquad_bfbt_diag(sq, asm.Cu, ef, wfun; how=:exact)
            @test norm(d_ex .- d_mat) / norm(d_mat) < 1.0e-12
        end

        # High-order p=3,4 Newton JVP vs central FD on phase transition buoyancy
        qt2 = Quadtree(2; Lx=1.0, cells_x=2, cells_y=2)
        pt = PhaseTransition(0.5, 0.5, 0.08, 0.05, 0.15, 0.0)
        for p in (3, 4)
            ss = make_semstokes(qt2, p); sq = ss.su; lvs = Set(sq.leaves)
            pr = Params(Ra=500.0, eta_law=:expT, deta_T=5.0, bc=:free)
            th = [0.05 * cospi(x) * sinpi(y) for (x, y) in sq.coords]
            uf = [0.1 * sinpi(x) * cospi(y) for (x, y) in sq.coords]
            uf = vcat(uf, [-0.1 * cospi(x) * sinpi(y) for (x, y) in sq.coords])
            pf = zeros(ss.sp.N)
            me = (t_, u_, p_=nothing) -> begin
                T_at = (x, y) -> Tbar(y, pr.H) + QuaST._semquad_eval_at(sq, t_, x, y, lvs)
                ((x, y) -> eta_at(T_at(x, y), y, pr)[1],
                 (x, y) -> deta_dT_at(T_at(x, y), y, pr), nothing)
            end
            ctx = QuaST._semquad_step_residual_ctx(ss, qt2, pr, th, th, th, uf, pf, me, lvs;
                                                   dt=3e-3, dt_prev=3e-3, firststep=true,
                                                   phases=[pt], use_mg=false)
            Mv = buoyancy_mass_matrix(sq, pr)
            ntot = ctx.nf + ctx.nfp + ctx.nt
            v = zeros(ntot)
            v[(ctx.nf + ctx.nfp + 1):end] = [sin(1.7 * i) for i in 1:ctx.nt]
            jv = QuaST.semquad_step_jvp(ctx, th, uf, v, Mv; N=sq.N, sq=sq, q=ss.q, pr=pr)
            eps_fd = 1.0e-7
            dth_full = ctx.parts.Cfree * v[(ctx.nf + ctx.nfp + 1):end]
            ctx_p = QuaST._semquad_step_residual_ctx(ss, qt2, pr, th, th, th .+ eps_fd .* dth_full, uf, pf, me, lvs;
                                                     dt=3e-3, dt_prev=3e-3, firststep=true,
                                                     phases=[pt], use_mg=false)
            ctx_m = QuaST._semquad_step_residual_ctx(ss, qt2, pr, th, th, th .- eps_fd .* dth_full, uf, pf, me, lvs;
                                                     dt=3e-3, dt_prev=3e-3, firststep=true,
                                                     phases=[pt], use_mg=false)
            fd_rS = (ctx_p.rS .- ctx_m.rS) ./ (2.0 * eps_fd)
            @test norm(jv[1:ctx.nf] .- fd_rS) / max(norm(fd_rS), 1e-30) < 1.0e-7
        end

        # PolarAnnulus p=4 discrete adjoint matches central FD to < 1e-7
        qt_p4 = Quadtree(1; Lx=1.0 / 3.0, cells_x=1, cells_y=3)
        g_pa = PolarAnnulus(1.22, 2.22, 0.5 * pi; seam=:wall)
        ss_p4 = make_semstokes(qt_p4, 4; geom=g_pa); sq_p4 = ss_p4.su
        lvs_p4 = Set(sq_p4.leaves); M4 = semquad_mass(sq_p4)
        pr_p4 = Params(Ra=500.0, eta_law=:expT, deta_T=4.0, bc=:free)
        me_p4 = (t_, u_, p_=nothing) -> begin
            T_at = (x, y) -> semquad_base_T(pr_p4, g_pa, x, y) + QuaST._semquad_eval_at(sq_p4, t_, x, y, lvs_p4)
            ((x, y) -> eta_at(T_at(x, y), height(g_pa, x, y), pr_p4)[1],
             (x, y) -> deta_dT_at(T_at(x, y), height(g_pa, x, y), pr_p4), nothing)
        end
        th_p4 = [0.04 * sinpi(height(g_pa, x, y)) * cos(2 * atan(y, x)) for (x, y) in sq_p4.coords]
        dth_p4 = [0.02 * sin(4 * pi * height(g_pa, x, y)) * cos(3 * atan(y, x)) for (x, y) in sq_p4.coords]
        nr0 = QuaST.semquad_step_newton(ss_p4, qt_p4, pr_p4, th_p4, th_p4, zeros(sq_p4.N),
                                        zeros(sq_p4.N), zeros(ss_p4.sp.N), me_p4;
                                        dt=3e-3, dt_prev=3e-3, firststep=true, tol=1e-12, linear=:direct)
        @test nr0.converged
        traj = [(theta=nr0.theta, ux=nr0.ux, uz=nr0.uz, pv=nr0.pv,
                 dt=3e-3, dt_prev=3e-3, firststep=true, theta_n=th_p4, theta_nm1=th_p4)]
        adj = solve_semquad_adjoint_transient(ss_p4, qt_p4, pr_p4, th_p4, traj, me_p4,
                                              [zeros(2 * sq_p4.N)], [zeros(ss_p4.sp.N)], [M4 * nr0.theta])
        g_adj = dot(adj.grad_theta0, dth_p4)
        eval_p4(e) = begin
            ti = th_p4 .+ e .* dth_p4
            r = QuaST.semquad_step_newton(ss_p4, qt_p4, pr_p4, ti, ti, zeros(sq_p4.N),
                                          zeros(sq_p4.N), zeros(ss_p4.sp.N), me_p4;
                                          dt=3e-3, dt_prev=3e-3, firststep=true, tol=1e-12, linear=:direct)
            0.5 * dot(r.theta, M4 * r.theta)
        end
        g_fd = (eval_p4(1e-6) - eval_p4(-1e-6)) / 2e-6
        @test abs(g_adj - g_fd) / max(abs(g_fd), 1e-30) < 1.0e-7
    end

    # -----------------------------------------------------------------------
    # P0-02: Periodic-x FreeSurfaceBox + FSSA K_extra under MG coarse_direct & :rediscretize
    # -----------------------------------------------------------------------
    @testset "P0-02: Periodic-x FreeSurfaceBox + FSSA MG" begin
        qt = Quadtree(3; Lx=2.0, cells_x=4, cells_y=2, seam=:periodic_x)
        for _ in 1:2, lf in collect(qt.leaves); refine!(qt, lf); end
        balance!(qt)
        g = FreeSurfaceBox(; Lx=2.0, nx=33, seam=:periodic_x, top_fun=x -> 0.04 * cos(pi * x))
        ss = make_semstokes(qt, 2; geom=g)
        Kfs = assemble_semquad_fssa(ss, qt; gamma_top=10.0, theta_dt=1.0)
        ef = (x, y) -> exp(-log(100.0) * height(g, x, y))
        fz = (x, y) -> sin(pi * x) * sinpi(height(g, x, y))
        wbc = (:free, :free, :rigid, :open)
        u_d, p_d, _, _, _ = solve_semquad_stokes_var(ss, qt, ef, z2, fz, z2, z2;
                                                     bc=:free, wall_bc=wbc, K_extra=Kfs, linear=:direct)
        u_mf, p_mf, _, _, _ = solve_semquad_stokes_var(ss, qt, ef, z2, fz, z2, z2;
                                                       bc=:free, wall_bc=wbc, K_extra=Kfs,
                                                       linear=:mg, mg_operator=:matrixfree,
                                                       mg_coarse_direct_max=500, mg_tol=1e-9)
        @test norm(u_mf .- u_d) / norm(u_d) < 1.0e-7
        @test norm(p_mf .- p_d) / norm(p_d) < 1.0e-6
        u_sp, p_sp, _, _, _ = solve_semquad_stokes_var(ss, qt, ef, z2, fz, z2, z2;
                                                       bc=:free, wall_bc=wbc, K_extra=Kfs,
                                                       linear=:mg, mg_operator=:sparse,
                                                       mg_coarse=:rediscretize, mg_tol=1e-9)
        @test norm(u_sp .- u_d) / norm(u_d) < 1.0e-7
        @test norm(p_sp .- p_d) / norm(p_d) < 1.0e-6
    end

    # -----------------------------------------------------------------------
    # P0-04, P0-05, P0-06: AxisymmetricShell DG projection, EV area, hoop strain
    # -----------------------------------------------------------------------
    @testset "P0-04/05/06: AxisymmetricShell DG, EV, and hoop strain" begin
        qt = Quadtree(2; Lx=4.0 / 8.0, cells_x=4, cells_y=8)
        g_ax = AxisymmetricShell(1.22, 2.22; phi_min=-0.4 * pi, phi_max=0.4 * pi)
        sq_ax = make_semquad(qt, 2; geom=g_ax)

        # P0-04: init_dg_field(1.0; project=true) must reproduce 1.0 to machine precision
        dg_c = init_dg_field(sq_ax, (x, y) -> 1.0; name="c1", project=true)
        @test maximum(abs.(dg_c.vals .- 1.0)) < 1.0e-13
        # Smooth linear function x + 0.5*y: L2 projection preserves exact quadrature integral to machine precision
        lin_fun = (x, y) -> 0.2 + 0.1 * x + 0.05 * y
        dg_lin = init_dg_field(sq_ax, lin_fun; name="clin", bounds=(0.0, 2.0), project=true)
        fd_ax = QuaST.make_fedata(sq_ax.p, sq_ax.p)
        m_exact = 0.0
        for lf in sq_ax.leaves
            lm = QuaST.leaf_metric(g_ax, sq_ax, lf, fd_ax)
            for qy in 1:fd_ax.nq, qx in 1:fd_ax.nq
                xq, yq = QuaST.quad_point(lm, sq_ax, lf, fd_ax, qx, qy)
                m_exact += QuaST.quad_measure(lm, fd_ax, qx, qy) * lin_fun(xq, yq)
            end
        end
        @test abs(dg_mass(dg_lin, sq_ax) - m_exact) / m_exact < 1.0e-11

        # P0-05: _comp_ev_field on AxisymmetricShell matches 2-D meridian scale of PolarAnnulus
        g_an = PolarAnnulus(1.22, 2.22, 0.8 * pi; seam=:wall)
        sq_an = make_semquad(qt, 2; geom=g_an)
        c_ax = [sinpi(height(g_ax, x, y)) for (x, y) in sq_ax.coords]
        c_an = [sinpi(height(g_an, x, y)) for (x, y) in sq_an.coords]
        u1 = ones(sq_ax.N); v0 = zeros(sq_ax.N)
        nu_ax = QuaST._comp_ev_field(sq_ax, c_ax, c_ax .- 1e-3, u1, v0, 1e-3, 1.0, 0.5, 0.0, false)
        nu_an = QuaST._comp_ev_field(sq_an, c_an, c_an .- 1e-3, u1, v0, 1e-3, 1.0, 0.5, 0.0, false)
        @test 0.8 < maximum(nu_ax) / maximum(nu_an) < 1.25

        # P0-06: Exact axisymmetric incompressible flow u_R = R, u_z = -2*z on p=3 curved shell
        # eRR = 1, ephi = 1, ezz = -2 => tr_3D = 0 => exact tau_RR = tau_pp = 2*eta_ve*1, tau_zz = -4*eta_ve
        sq_ax3 = make_semquad(qt, 3; geom=g_ax)
        ux_ax = [x for (x, y) in sq_ax3.coords]
        uz_ax = [-2.0 * y for (x, y) in sq_ax3.coords]
        eta_v = fill(100.0, sq_ax3.N); G = 10.0; dt = 0.1
        t_exact = 2.0 * G * dt * 1.0 / (1.0 + dt * G / 100.0)

        # (a) _advance_maxwell_stress! scalar & vector G
        txx = zeros(sq_ax3.N); tyy = zeros(sq_ax3.N); txy = zeros(sq_ax3.N)
        QuaST._advance_maxwell_stress!(txx, tyy, txy, sq_ax3, ux_ax, uz_ax, dt, eta_v, G; corotation=:exact)
        @test maximum(abs.(txx .- t_exact)) < 5.0e-4
        @test maximum(abs.(tyy .+ 2.0 * t_exact)) < 5.0e-4
        @test maximum(abs.(-(txx .+ tyy) .- t_exact)) < 5.0e-4
        # Exact discrete identity against nodal strain-rate components + hoop term
        eps3 = QuaST.semquad_strain_rate_components(sq_ax3, ux_ax, uz_ax)
        tr_disc = [eps3.exx[i] + eps3.ezz[i] + ux_ax[i] / sq_ax3.coords[i][1] for i in 1:sq_ax3.N]
        txx_ref = [maxwell_stress_step(0.0, eps3.exx[i] - tr_disc[i] / 3.0, dt, 100.0, G) for i in 1:sq_ax3.N]
        @test maximum(abs.(txx .- txx_ref)) < 1.0e-14

        txx2 = zeros(sq_ax3.N); tyy2 = zeros(sq_ax3.N); txy2 = zeros(sq_ax3.N)
        QuaST._advance_maxwell_stress!(txx2, tyy2, txy2, sq_ax3, ux_ax, uz_ax, dt, eta_v, fill(G, sq_ax3.N); corotation=:exact)
        @test maximum(abs.(txx2 .- txx_ref)) < 1.0e-14

        # (b) vep_nodal_state & _advance_maxwell_stress_vep! & _semquad_ehat_spin_at
        vst = vep_nodal_state(sq_ax3, ux_ax, uz_ax, zeros(sq_ax3.N), zeros(sq_ax3.N), zeros(sq_ax3.N),
                              eta_v, G, dt, Inf; corotate=true, corotation=:exact)
        @test maximum(abs.(vst.tau_xx .- txx_ref)) < 1.0e-14
        @test maximum(abs.(vst.tau_yy .+ 2.0 * t_exact)) < 5.0e-4
        txv = zeros(sq_ax3.N); tyv = zeros(sq_ax3.N); txyv = zeros(sq_ax3.N)
        QuaST._advance_maxwell_stress_vep!(txv, tyv, txyv, sq_ax3, ux_ax, uz_ax, dt, eta_v, G, Inf; corotation=:exact)
        @test maximum(abs.(txv .- txx_ref)) < 1.0e-14
        lvs3 = Set(sq_ax3.leaves)
        xm, ym = sq_ax3.coords[div(sq_ax3.N, 2)]
        ehxx, ehyy, ehxy, _, edot_pt = QuaST._semquad_ehat_spin_at(sq_ax3, ux_ax, uz_ax, xm, ym, lvs3)
        @test abs(ehxx - 1.0) < 5.0e-4
        @test abs(ehyy + 2.0) < 5.0e-4
        @test abs(edot_pt - sqrt(3.0)) < 5.0e-4

        # (c) Tracer stress evolution on AxisymmetricShell
        sw = init_tracers(sq_ax3, (x, y) -> 1.0; per_leaf=4, seed=1, track_stress=true)
        advance_tracer_stress!(sw, sq_ax3, ux_ax, uz_ax, dt, 100.0, G; corotation=:exact, leaves=lvs3)
        @test maximum(abs.(sw.txx .- t_exact)) < 5.0e-4
        @test maximum(abs.(sw.tyy .+ 2.0 * t_exact)) < 5.0e-4

        # (d) VEP energy partition & 7-arg VEP dissipation on AxisymmetricShell
        # Exact mechanical power per unit volume: tau_new : ehat = t_exact * (1 + 1 + 4) = 6 * t_exact
        pr_ax = Params(Ra=100.0, eta_law=:const, eta_const=100.0, shear_modulus=G,
                       deviatoric=true, Di=0.1, heating_dissipation=true)
        part = semquad_vep_energy_partition(sq_ax3, qt, pr_ax, ux_ax, uz_ax,
                                            zeros(sq_ax3.N), zeros(sq_ax3.N), zeros(sq_ax3.N),
                                            100.0, G, dt; corotate=true, corotation=:exact)
        @test abs(part.P_mech - 6.0 * t_exact) / (6.0 * t_exact) < 1.0e-6
        @test abs(part.balance) < 1.0e-13
        # Verify _ss_make_vep_dissipation_fn matches semquad_vep_energy_partition via semquad_work_dissipation
        ss_ax3 = make_semstokes(qt, 3; geom=g_ax)
        diss_fn = QuaST._ss_make_vep_dissipation_fn(
            sq_ax3, ss_ax3, pr_ax, g_ax, zeros(ss_ax3.sp.N), nothing,
            zeros(sq_ax3.N), zeros(sq_ax3.N), zeros(sq_ax3.N), dt,
            (x, y) -> 100.0, G, false, nothing, nothing, 0, lvs3)
        _, U_diss = semquad_work_dissipation(sq_ax3, qt, pr_ax, zeros(sq_ax3.N), ux_ax, uz_ax,
                                             (x, y) -> 100.0; dissipation_fun=diss_fn)
        @test abs(U_diss - part.Phi_irr) / max(abs(part.Phi_irr), 1e-30) < 1.0e-11

        # (e) Weakening Kchi block on AxisymmetricShell includes hoop strain rate
        # Verify Kchi * dchi == d(K(eta(chi)) u)/dchi * dchi
        u_full = vcat(ux_ax, uz_ax)
        dchi = [0.2 * sinpi(height(g_ax, x, y)) for (x, y) in sq_ax3.coords]
        Kchi = QuaST._assemble_semquad_deta_chi_mapped(g_ax, sq_ax3, qt, (x, y, ed) -> 1.0, u_full; deviatoric=true)
        op_ax = QuaST.semquad_kop(ss_ax3, qt; deviatoric=true)
        y1 = zeros(2 * sq_ax3.N)
        etav_d = QuaST.semquad_eta_field(op_ax, (x, y) -> QuaST._semquad_eval_at(sq_ax3, dchi, x, y, lvs3))
        QuaST._semquad_apply_K_raw!(y1, op_ax, etav_d, u_full, QuaST.SemQuadKWork(op_ax))
        @test norm(Kchi * dchi .- y1) / max(norm(y1), 1e-30) < 1.0e-11
    end

    # -----------------------------------------------------------------------
    # P0-07: solve_semquad_volatile_step honors uz_mesh independently of ux_mesh
    # -----------------------------------------------------------------------
    @testset "P0-07: Volatile ALE uz_mesh independence" begin
        qt = Quadtree(2; Lx=1.0, cells_x=4, cells_y=4)
        g0 = FreeSurfaceBox(; Lx=1.0, nx=17, top_fun=x -> 0.05 * cospi(x))
        sq0 = make_semquad(qt, 2; geom=g0)
        ux0 = zeros(sq0.N); uz0 = zeros(sq0.N)
        uz_m = [0.5 * y * cospi(x) for (x, y) in sq0.coords]
        X0 = [0.1 + 0.05 * y for (x, y) in sq0.coords]
        phi_u = fill(0.05, sq0.N)
        X_nomesh = QuaST.solve_semquad_volatile_step(sq0, qt, X0, X0, ux0, uz0, ux0, uz0, phi_u,
                                                     0.05, 0.05, true; D_part=0.05, ux_mesh=nothing, uz_mesh=nothing)
        X_zonly = QuaST.solve_semquad_volatile_step(sq0, qt, X0, X0, ux0, uz0, ux0, uz0, phi_u,
                                                    0.05, 0.05, true; D_part=0.05, ux_mesh=nothing, uz_mesh=uz_m)
        X_both = QuaST.solve_semquad_volatile_step(sq0, qt, X0, X0, ux0, uz0, ux0, uz0, phi_u,
                                                   0.05, 0.05, true; D_part=0.05, ux_mesh=zeros(sq0.N), uz_mesh=uz_m)
        @test maximum(abs.(X_zonly .- X_nomesh)) > 1.0e-4
        @test maximum(abs.(X_zonly .- X_both)) == 0.0
        @test_throws ArgumentError QuaST.solve_semquad_volatile_step(
            sq0, qt, X0, X0, ux0, uz0, ux0, uz0, phi_u, 0.05, 0.05, true;
            D_part=0.05, uz_mesh=zeros(sq0.N - 1))
    end

    # -----------------------------------------------------------------------
    # P0-11: _material_mix_yield_stress smooth hard-limit scaling with w_y
    # -----------------------------------------------------------------------
    @testset "P0-11: MaterialModel yield stress mixing with non-yielding phase" begin
        m_non = MaterialSpec(name="viscous", eta_law=:const, eta_const=1.0)
        m_yld = MaterialSpec(name="plastic", eta_law=:const, eta_const=1.0,
                             eta_min=1e-3, yield_c=1.0, yield_phi=0.0)
        for avg in (:harmonic, :geometric, :arithmetic)
            mm = MaterialModel([m_non, m_yld]; eta_averaging=avg)
            ty_00, _ = QuaST._material_mix_yield_stress(mm, [1.0, 0.0], 0.0, 0.5, 0.0)
            ty_01, _ = QuaST._material_mix_yield_stress(mm, [0.99, 0.01], 0.0, 0.5, 0.0)
            ty_50, _ = QuaST._material_mix_yield_stress(mm, [0.50, 0.50], 0.0, 0.5, 0.0)
            ty_99, _ = QuaST._material_mix_yield_stress(mm, [0.01, 0.99], 0.0, 0.5, 0.0)
            ty_100, _ = QuaST._material_mix_yield_stress(mm, [0.0, 1.0], 0.0, 0.5, 0.0)
            @test isinf(ty_00)
            @test isapprox(ty_01, 100.0; rtol=1e-12)
            @test isapprox(ty_50, 2.0; rtol=1e-12)
            @test isapprox(ty_99, 1.0 / 0.99; rtol=1e-12)
            @test isapprox(ty_100, 1.0; rtol=1e-12)
            @test ty_01 > ty_50 > ty_99 > ty_100
        end
        # Tensile cutoff tyi == 0 must never produce NaN
        m_t = MaterialSpec(name="tens", eta_law=:const, eta_const=1.0,
                           eta_min=1e-3, yield_c=1.0, yield_phi=0.0, yield_tensile=0.1)
        for avg in (:harmonic, :geometric, :arithmetic)
            mm_t = MaterialModel([m_non, m_t]; eta_averaging=avg)
            ty_z, _ = QuaST._material_mix_yield_stress(mm_t, [0.5, 0.5], -1.0, 0.5, 0.0)
            @test isfinite(ty_z) && ty_z >= 0.0
        end
    end
end
