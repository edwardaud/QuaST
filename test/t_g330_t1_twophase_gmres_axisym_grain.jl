# G330: Campaign T Stage T1 — Compressible anelastic two-phase Darcy-Stokes
# (V2-P1-13 lift refusal), nonsymmetric K + Kgeo inner GMRES+MG (V2-P1-06),
# AxisymmetricShell near-pole regularization & cylindrical tensor Laplacian
# (V2-P1-18), grain-size TR-BDF2 reaction consistency & Spiegelman quadrature-
# point stress reporting (V2-P2-06).
using Test, QuaST, LinearAlgebra, SparseArrays

function _g330_uniform(L::Int; cx::Int=1, cy::Int=1,
                       Lx::Float64=Float64(cx) / Float64(cy),
                       seam::Symbol=:none)
    qt = Quadtree(L; Lx=Lx, cells_x=cx, cells_y=cy, seam=seam)
    for _ in 1:L, lf in collect(qt.leaves)
        refine!(qt, lf)
    end
    balance!(qt)
    return qt
end

@testset "G330 Campaign T Stage T1: ALA two-phase, GMRES-MG, axisym tensor & grain" begin
    z2 = (x, y) -> 0.0
    one2 = (x, y) -> 1.0

    # ========================================================================
    # (a) V2-P1-13: Compressible anelastic (ALA) two-phase Darcy-Stokes
    # ========================================================================
    @testset "(a) Compressible ALA two-phase coupled/split & VEP+melt/DG+ALA" begin
        qt = _g330_uniform(2)
        ss = make_semstokes(qt, 2)
        sq = ss.su
        N = sq.N
        phi_patch = (x, y) -> 0.02 + 0.03 * exp(-((x - 0.5)^2 + (y - 0.5)^2) / 0.06)
        fz = (x, y) -> sinpi(x) * sinpi(y)

        # 1. Constant-density scaling invariance under ALA: rho(y) = 3.7 matches rho = 1
        tp_bous = solve_semquad_two_phase_stokes(
            ss, qt, one2, z2, fz, phi_patch;
            k0=1.0, n_perm=3.0, eta_f=0.05, eta_s=1.0,
            rho_f_gy=-2.0, bc=:free, deviatoric=true)
        tp_const_ala = solve_semquad_two_phase_stokes(
            ss, qt, one2, z2, fz, phi_patch;
            k0=1.0, n_perm=3.0, eta_f=0.05, eta_s=1.0,
            rho_f_gy=-2.0, bc=:free, deviatoric=true,
            mass_rho=y -> 3.7, mass_form=:anelastic)
        @test tp_const_ala.residual < 1.0e-11
        @test norm(tp_const_ala.ux_s .- tp_bous.ux_s) / max(norm(tp_bous.ux_s), 1.0) < 1.0e-11
        @test norm(tp_const_ala.uz_s .- tp_bous.uz_s) / max(norm(tp_bous.uz_s), 1.0) < 1.0e-11
        @test norm(tp_const_ala.p_t .- tp_bous.p_t) / max(norm(tp_bous.p_t), 1.0) < 1.0e-11
        @test norm(tp_const_ala.p_c .- tp_bous.p_c) / max(norm(tp_bous.p_c), 1.0) < 1.0e-11
        @test norm(tp_const_ala.uz_f .- tp_bous.uz_f) / max(norm(tp_bous.uz_f), 1.0) < 1.0e-11

        # 2. Variable ALA reference density rho(y) = exp(0.8 * (1 - y)) with compress_block
        rs = SemRefState(; Tsurf=0.2, alpha=1.0, cp=1.0, g=1.0, rho0=1.0,
                         rho_fun=y -> exp(0.8 * (1.0 - y)))
        pr_ala = Params(; Ra=1.0e3, eta_law=:expT, deta_T=2.0, Di=0.5,
                        refstate=rs, compress_p=true, compress_gamma=1.0,
                        Twall_top=semquad_Tad(rs, 1.0),
                        Twall_bot=semquad_Tad(rs, 0.0), bc=:free, deviatoric=true)
        Pcm = QuaST.compress_block_fun(ss, qt, pr_ala)
        mrho = QuaST.mass_rho_fun(pr_ala)
        mdrho = QuaST.mass_drho_fun(pr_ala)
        tp_ala = solve_semquad_two_phase_stokes(
            ss, qt, one2, z2, fz, phi_patch;
            k0=1.0, n_perm=3.0, eta_f=0.05, eta_s=1.0,
            rho_f_gy=-2.0, bc=:free, deviatoric=true,
            mass_rho=mrho, mass_form=:anelastic, mass_drho=mdrho,
            compress_block=Pcm)
        @test tp_ala.residual < 1.0e-11
        @test all(isfinite, tp_ala.ux_s) && all(isfinite, tp_ala.p_c)
        # Global compatibility: int (rho_bar / xi) * p_c dV == 0 on closed walls
        rho_xy = (x, y) -> mrho(y)
        _, M_xi_ala, _, _ = QuaST._assemble_darcy_compaction_ops(
            ss.sp, qt, phi_patch;
            k0=1.0, n_perm=3.0, eta_f=0.05, eta_s=1.0, xi_fun=nothing,
            phi_min=0.0, rho_f_gx=0.0, rho_f_gy=-2.0, gamma_src=0.0,
            p_t_vec=nothing, phi_space=nothing, rho_fun=rho_xy)
        @test abs(sum(M_xi_ala * tp_ala.p_c)) < 1.0e-11

        # 3. Conservative ALA porosity transport conserves int(rho_bar * phi dV) to < 1e-11
        #    when Stokes and transport evaluate the same discrete nodal phi field
        phi_nod = [phi_patch(x, y) for (x, y) in sq.coords]
        tp_ala_nod = solve_semquad_two_phase_stokes(
            ss, qt, one2, z2, fz, phi_nod;
            k0=1.0, n_perm=3.0, eta_f=0.05, eta_s=1.0,
            rho_f_gy=-2.0, bc=:free, deviatoric=true,
            mass_rho=mrho, mass_form=:anelastic, mass_drho=mdrho,
            compress_block=Pcm)
        M_rho, _, _, _ = QuaST._tp_assemble_transport(
            sq, qt, tp_ala_nod.ux_s, tp_ala_nod.uz_s, zeros(length(sq.leaves)), 0.0,
            :conservative, nothing; rho_fun=rho_xy)
        mass0 = sum(M_rho * phi_nod)
        phi_next = solve_semquad_porosity_step(
            sq, qt, phi_nod, phi_nod, tp_ala_nod.ux_s, tp_ala_nod.uz_s, tp_ala_nod.p_c,
            1.0e-3, 1.0e-3, true;
            sp_pc=ss.sp, eta_s=1.0, scheme=:cn, ev=0.0, kappa=0.0,
            advection=:conservative, clamp_bounds=nothing, rho_fun=rho_xy)
        mass1 = sum(M_rho * phi_next)
        @test abs(mass1 - mass0) / max(abs(mass0), 1.0) < 1.0e-12

        # 4. Operator-split ALA Darcy compaction (:direct vs :cg parity)
        p_su = QuaST._tp_interp_p_to_su(ss, tp_ala.p_t; qt=qt)
        dc_dir = solve_semquad_darcy_compaction(
            sq, qt, tp_ala.ux_s, tp_ala.uz_s, p_su, phi_nod;
            k0=1.0, n_perm=3.0, eta_f=0.05, eta_s=1.0, rho_f_gy=-2.0,
            mass_rho=mrho, mass_form=:anelastic, darcy_solver=:direct)
        dc_cg = solve_semquad_darcy_compaction(
            sq, qt, tp_ala.ux_s, tp_ala.uz_s, p_su, phi_nod;
            k0=1.0, n_perm=3.0, eta_f=0.05, eta_s=1.0, rho_f_gy=-2.0,
            mass_rho=mrho, mass_form=:anelastic, darcy_solver=:cg, darcy_tol=1.0e-12)
        @test norm(dc_cg.p_c .- dc_dir.p_c) / max(norm(dc_dir.p_c), 1.0) < 1.0e-9

        # 5. Full transient driver: coupled ALA + porosity + volatiles + DG field
        th0 = [0.05 * cospi(x) * sinpi(y) for (x, y) in sq.coords]
        tp_mod = TwoPhaseModel(; mode=:coupled, k0=1.0e-2, n_perm=3.0,
                               eta_f=0.1, eta_s=1.0, drho_melt=50.0,
                               porosity_ev=0.0, porosity_clamp=nothing)
        dg0 = init_dg_field(sq, (x, y) -> 0.5; name="c_ala")
        res_ala = run_semquad_simulation(
            deepcopy(qt), pr_ala, copy(th0);
            p=2, maxsteps=2, tstop=1.0e-2, dt0=1.0e-3, dtmax=1.0e-3, cfl=0.0,
            linear=:direct, mass_form=:anelastic,
            two_phase=tp_mod, porosity0=copy(phi_nod),
            volatile0=fill(1.0e-3, N), dg_fields=[dg0], verbose=false)
        @test res_ala.steps == 2
        @test all(isfinite, res_ala.ux) && all(isfinite, res_ala.porosity)
        @test all(isfinite, res_ala.volatile)
        @test abs(sum(M_rho * res_ala.porosity) - mass0) / mass0 < 1.0e-10
        # Under wet compacting ALA (div(rho*u_s) = -rho*p_c/xi != 0), conservative DG
        # conserves weighted mass int(rho*C dV) to machine precision!
        dg_m0 = dg_mass(dg0, sq; rho_fun=rho_xy)
        dg_m1 = dg_mass(res_ala.dg_fields[1], res_ala.ss.su; rho_fun=rho_xy)
        @test abs(dg_m1 - dg_m0) / max(abs(dg_m0), 1.0) < 1.0e-11
        # In the dry ALA limit on Q_2/Q_1 (globally div(rho*u_s)=0 weakly),
        # weighted DG mass is conserved to machine precision and constant field stays close to 0.5
        res_dry_ala = run_semquad_simulation(
            deepcopy(qt), pr_ala, copy(th0);
            p=2, maxsteps=1, tstop=1.0e-2, dt0=1.0e-3, dtmax=1.0e-3, cfl=0.0,
            linear=:direct, mass_form=:anelastic,
            two_phase=tp_mod, porosity0=zeros(N),
            dg_fields=[init_dg_field(sq, (x, y) -> 0.5; name="c_dry")],
            verbose=false)
        dg_dry1 = dg_mass(res_dry_ala.dg_fields[1], res_dry_ala.ss.su; rho_fun=rho_xy)
        @test abs(dg_dry1 - dg_m0) / max(abs(dg_m0), 1.0) < 1.0e-12
        c_dg_dry = dg_to_semquad(res_dry_ala.dg_fields[1], res_dry_ala.ss.su, res_dry_ala.qt)
        @test maximum(abs, c_dg_dry .- 0.5) < 1.0e-3
    end

    # ========================================================================
    # (b) V2-P1-06: Nonsymmetric K + Kgeo inner GMRES + MG
    # ========================================================================
    @testset "(b) Nonsymmetric K + Kgeo inner GMRES+MG (Stokes & Newton)" begin
        qt = _g330_uniform(3)
        ss = make_semstokes(qt, 2)
        N = ss.su.N
        # Choose geo_u with nonzero divergence so K + Kgeo is genuinely nonsymmetric
        u_geo = vcat([x^2 + 0.3 * x * y for (x, y) in ss.su.coords],
                     [0.4 * y^2 - 0.2 * x * y for (x, y) in ss.su.coords])
        eta_v = (x, y) -> 1.0 + 3.0 * y
        gcoef = (x, y, ed) -> -0.15 / max(ed, 0.2)
        fz = (x, y) -> sinpi(x) * sinpi(y)

        asm = solve_semquad_stokes_var(
            ss, qt, eta_v, z2, fz, z2, z2;
            bc=:free, deviatoric=true, geo_u=u_geo, geo_coef=gcoef,
            assemble_only=true)
        # Confirm Kred is genuinely nonsymmetric!
        @test norm(asm.Kred - transpose(asm.Kred)) / norm(asm.Kred) > 1.0e-3

        # 1. Direct unit test of semquad_mg_gmres + zero-alloc warm call
        K_pic = asm.Cu' * asm.K * asm.Cu
        mg_p = QuaST.make_semquad_mg(ss, qt, 2, :free, true, eta_v, K_pic;
                                     operator=:matrixfree, mg_threads=1)
        nf = size(asm.Kred, 1)
        rhs_u = [sin(0.3 * i) for i in 1:nf]
        wk_g = QuaST.SemQuadGMRESWork(nf, 20)
        applyK_ns = (out, v) -> mul!(out, asm.Kred, v)
        zg, ng, relg = QuaST.semquad_mg_gmres(applyK_ns, rhs_u, mg_p;
                                              tol=1.0e-10, maxit=20, work=wk_g)
        @test ng > 0 && relg < 1.0e-9
        @test norm(asm.Kred * zg - rhs_u) / norm(rhs_u) < 1.0e-9
        alloc_gm = @allocated QuaST.semquad_mg_gmres(applyK_ns, rhs_u, mg_p;
                                                     tol=1.0e-10, maxit=20, work=wk_g)
        @test alloc_gm == 0

        # 2. solve_semquad_stokes_var with nonsymmetric K + Kgeo:
        #    :cg still throws (G329 pin), :gmres converges on both :matrixfree & :sparse!
        @test_throws ArgumentError solve_semquad_stokes_var(
            ss, qt, eta_v, z2, fz, z2, z2;
            bc=:free, deviatoric=true, linear=:mg, mg_vel_solver=:cg,
            geo_u=u_geo, geo_coef=gcoef)
        u_dir, p_dir = solve_semquad_stokes_var(
            ss, qt, eta_v, z2, fz, z2, z2;
            bc=:free, deviatoric=true, linear=:direct,
            geo_u=u_geo, geo_coef=gcoef)
        for op_m in (:matrixfree, :sparse)
            u_gm, p_gm = solve_semquad_stokes_var(
                ss, qt, eta_v, z2, fz, z2, z2;
                bc=:free, deviatoric=true, linear=:mg,
                mg_operator=op_m, mg_vel_solver=:gmres,
                mg_vel_tol=1.0e-2, mg_vel_maxit=12, mg_tol=1.0e-10,
                geo_u=u_geo, geo_coef=gcoef)
            @test LAST_SEMSTOKES_RESIDUAL[] < 1.0e-9
            @test LAST_SEMSTOKES_VEL_CG_ITERS[] > 0
            @test norm(u_gm .- u_dir) / norm(u_dir) < 1.0e-8
            @test norm(p_gm .- p_dir) / max(norm(p_dir), 1.0) < 1.0e-7
        end

        # 3. semquad_step_newton with deviatoric=true, linear=:mg, mg_vel_solver=:gmres
        pr_n = Params(; Ra=1.0e3, eta_law=:composite, eta_T0=0.5,
                      comp_Ad=1.0, comp_Ed=2.0, comp_As=0.5, comp_Es=2.0,
                      comp_n=3.0, bc=:free, deviatoric=true)
        sq = ss.su
        th0 = [0.05 * cospi(x) * sinpi(y) for (x, y) in sq.coords]
        lvs = Set(sq.leaves)
        mk_eta(th, uf, pf=nothing) = begin
            uxv = uf[1:sq.N]; uzv = uf[(sq.N + 1):end]
            ef = (x, y) -> eta_composite_at(
                Tbar(y, pr_n.H) + QuaST._semquad_eval_at(sq, th, x, y, lvs),
                semquad_strain_rate_at(sq, uxv, uzv, x, y, lvs), y, pr_n)[1]
            dT = (x, y) -> QuaST.deta_composite_at(
                Tbar(y, pr_n.H) + QuaST._semquad_eval_at(sq, th, x, y, lvs),
                semquad_strain_rate_at(sq, uxv, uzv, x, y, lvs), y, pr_n)[1]
            de = (x, y, ed) -> QuaST.deta_composite_at(
                Tbar(y, pr_n.H) + QuaST._semquad_eval_at(sq, th, x, y, lvs),
                ed, y, pr_n)[2]
            (ef, dT, de)
        end
        st_d = semquad_step_newton(ss, qt, pr_n, th0, th0,
                                   zeros(sq.N), zeros(sq.N), zeros(ss.sp.N),
                                   mk_eta; dt=1.0e-3, dt_prev=1.0e-3,
                                   firststep=true, linear=:direct, tol=1.0e-10)
        st_g = semquad_step_newton(ss, qt, pr_n, th0, th0,
                                   zeros(sq.N), zeros(sq.N), zeros(ss.sp.N),
                                   mk_eta; dt=1.0e-3, dt_prev=1.0e-3,
                                   firststep=true, linear=:mg,
                                   mg_vel_solver=:gmres, mg_tol=1.0e-9, tol=1.0e-10)
        @test st_d.converged && st_g.converged
        @test norm(st_g.ux .- st_d.ux) / max(norm(st_d.ux), 1.0e-30) < 1.0e-8
        @test norm(st_g.theta .- st_d.theta) / max(norm(st_d.theta), 1.0e-30) < 1.0e-8
    end

    # ========================================================================
    # (c) V2-P1-18: AxisymmetricShell near-pole & cylindrical tensor Laplacian
    # ========================================================================
    @testset "(c) AxisymmetricShell near-pole & cylindrical tensor Laplacian" begin
        g_full = AxisymmetricShell(1.22, 2.22)
        qt_ax = _g330_uniform(2; cx=1, cy=2)
        sq_ax = make_semquad(qt_ax, 2; geom=g_full)
        lvs_ax = Set(sq_ax.leaves)
        N_ax = sq_ax.N

        # 1. Near-pole noise immunity at R = 1e-11 (no 10-order blowup!)
        ux_noise = fill(1.0e-10, N_ax)
        uz_zero = zeros(N_ax)
        ed_pole = semquad_strain_rate_at(sq_ax, ux_noise, uz_zero, 1.0e-11, 1.72, lvs_ax)
        @test isfinite(ed_pole) && ed_pole < 1.0e-8
        _, _, _, _, ed_vep = QuaST._semquad_ehat_spin_at(
            sq_ax, ux_noise, uz_zero, 1.0e-11, 1.72, lvs_ax)
        @test isfinite(ed_vep) && ed_vep < 1.0e-8

        # Smooth axisymmetric uniaxial stretching u_R = R, u_z = -2z -> edot = sqrt(3)
        # (use p=4 so curved coordinate projection r*cos(phi) is resolved to < 1e-6)
        sq_ax4 = make_semquad(qt_ax, 4; geom=g_full)
        lvs_ax4 = Set(sq_ax4.leaves)
        ux_sm = [x for (x, y) in sq_ax4.coords]
        uz_sm = [-2.0 * y for (x, y) in sq_ax4.coords]
        @test isapprox(semquad_strain_rate_at(sq_ax4, ux_sm, uz_sm, 1.0e-11, 1.72, lvs_ax4),
                       sqrt(3.0); rtol=1.0e-5)
        @test isapprox(semquad_strain_rate_at(sq_ax4, ux_sm, uz_sm, 1.0, 0.5, lvs_ax4),
                       sqrt(3.0); rtol=1.0e-5)

        # 2. Cylindrical tensor Laplacian: uniform uniaxial deviatoric stress
        #    tau_RR = -1, tau_zz = +2, tau_phiphi = -1, tau_Rz = 0 is EXACT steady state!
        txx_uni = fill(-1.0, N_ax)
        tyy_uni = fill(2.0, N_ax)
        txy_uni = zeros(N_ax)
        for sch in (:cn, :be, :bdf2)
            xx_n, yy_n, xy_n = solve_semquad_maxwell_advect(
                sq_ax, qt_ax, txx_uni, tyy_uni, txy_uni, uz_zero, uz_zero, 0.05;
                txx_nm1=txx_uni, tyy_nm1=tyy_uni, txy_nm1=txy_uni,
                dt_prev=0.05, firststep=false, scheme=sch, ev=0.0, kappa=0.2)
            @test maximum(abs, xx_n .- txx_uni) < 1.0e-12
            @test maximum(abs, yy_n .- tyy_uni) < 1.0e-12
            @test maximum(abs, xy_n) < 1.0e-13
        end

        # 3. Radial-hoop imbalance tau_RR = 1, tau_zz = 0 (2*tau_RR + tau_zz = 2 != 0):
        #    must decay via -4*kappa/R^2 * tau_RR (scalar Laplacian would keep 1.0!)
        txx_imb = ones(N_ax)
        tyy_zero = zeros(N_ax)
        txy_nz = [0.5 * (x / 2.22) + 0.1 for (x, y) in sq_ax.coords]
        xx_d, yy_d, xy_d = solve_semquad_maxwell_advect(
            sq_ax, qt_ax, txx_imb, tyy_zero, txy_nz, uz_zero, uz_zero, 0.05;
            scheme=:cn, ev=0.0, kappa=0.2)
        @test maximum(abs, yy_d) < 1.0e-13
        @test minimum(xx_d) < 0.7   # strong polar curvature decay
        # Polar symmetry axis nodes (R == 0) must enforce tau_Rz(0, z) == 0 exactly
        pole_ids = [i for (i, (x, y)) in enumerate(sq_ax.coords) if x <= 1.0e-12]
        @test !isempty(pole_ids)
        @test maximum(abs, xy_d[pole_ids]) < 1.0e-14

        # 4. Partial-latitude wedge (NO polar axis): tau_Rz is NOT pinned to 0 on seam walls
        g_wed = AxisymmetricShell(1.22, 2.22; phi_min=-0.3 * pi, phi_max=0.3 * pi)
        sq_wed = make_semquad(qt_ax, 2; geom=g_wed)
        xy_w0 = fill(1.0, sq_wed.N)
        _, _, xy_w1 = solve_semquad_maxwell_advect(
            sq_wed, qt_ax, zeros(sq_wed.N), zeros(sq_wed.N), xy_w0,
            zeros(sq_wed.N), zeros(sq_wed.N), 0.01;
            scheme=:cn, ev=0.0, kappa=0.05)
        @test minimum(xy_w1) > 0.5
    end

    # ========================================================================
    # (d) V2-P2-06: Grain-size TR-BDF2 consistency & Spiegelman QP stress
    # ========================================================================
    @testset "(d) Grain-size TR-BDF2 consistency & Spiegelman QP stress" begin
        qt = _g330_uniform(2)
        sq = make_semquad(qt, 2)
        N = sq.N
        pr_g = Params(; Ra=1.0, eta_law=:expT, deta_T=1.0, bc=:free,
                      grain_m=2.0, grain_p=2.0, grain_k=1.0, grain_E=0.0,
                      grain_recryst=0.0, grain_min=1.0e-4, grain_max=100.0)
        th0 = zeros(N)
        d0 = fill(1.0, N)
        # 1. Uniform reaction + tiny velocity u=1e-10 (triggers transport branch):
        #    old BDF2 had 50% O(1) over-reaction; TR-BDF2 matches exact d(t)=sqrt(1+2*k*t)
        ux_tiny = fill(1.0e-10, N)
        uz_zero = zeros(N)
        dt = 0.05
        d_prev = copy(d0); d_cur = copy(d0)
        for s in 1:6
            d_next = solve_semquad_grain_size(
                sq, qt, pr_g, d_cur, d_prev, th0, ux_tiny, uz_zero,
                dt, dt, s == 1;
                ev=0.0, kappa=0.0, adv_scheme=:bdf2, work_rate=zeros(N))
            d_prev = d_cur; d_cur = d_next
        end
        # Exact paleowattmeter pure growth: d(d^p)/dt = k => d(t) = (d0^p + k*t)^(1/p)
        d_exact = (1.0 + pr_g.grain_k * (6 * dt))^(1.0 / pr_g.grain_p)
        @test maximum(abs, d_cur .- d_exact) / d_exact < 1.0e-12

        # 2. Advection-diffusion + reaction 2nd-order convergence of adv_scheme=:bdf2
        ux_v = [sinpi(x) * cospi(y) for (x, y) in sq.coords]
        uz_v = [-cospi(x) * sinpi(y) for (x, y) in sq.coords]
        d_init = [1.0 + 0.3 * sinpi(x) * sinpi(y) for (x, y) in sq.coords]
        function _run_grain_trbdf2(nsteps::Int)
            dt_l = 0.08 / nsteps
            dp = copy(d_init); dc = copy(d_init)
            for s in 1:nsteps
                dn = solve_semquad_grain_size(
                    sq, qt, pr_g, dc, dp, th0, ux_v, uz_v,
                    dt_l, dt_l, s == 1;
                    ev=0.0, kappa=0.02, adv_scheme=:bdf2, work_rate=zeros(N))
                dp = dc; dc = dn
            end
            return dc
        end
        d_ref = _run_grain_trbdf2(16)
        e2 = norm(_run_grain_trbdf2(2) .- d_ref) / norm(d_ref)
        e4 = norm(_run_grain_trbdf2(4) .- d_ref) / norm(d_ref)
        e8 = norm(_run_grain_trbdf2(8) .- d_ref) / norm(d_ref)
        @test e8 < e4 < e2
        @test log2(e2 / e4) > 1.8 && log2(e4 / e8) > 1.8

        # 3. Spiegelman 2016 quadrature-point stress & overstress fields
        bench_mod = Module(:G330SpiegelmanBench)
        Base.include(bench_mod, joinpath(@__DIR__, "..", "examples", "benchmark_modern.jl"))
        r_sp = Base.invokelatest(bench_mod.run_spiegelman2016_brick;
                                 mode=:compression, phi_deg=30.0,
                                 cells_x=16, cells_y=4,
                                 solver=:anderson, maxiter=40, tol=1.0e-4,
                                 linear=:direct)
        @test r_sp.converged
        @test isfinite(r_sp.max_tau_qp_top_MPa) && r_sp.max_tau_qp_top_MPa > 10.0
        @test isfinite(r_sp.max_tau_qp_all_MPa) && r_sp.max_tau_qp_all_MPa >= r_sp.max_tau_qp_top_MPa
        @test isfinite(r_sp.max_overstress_qp_MPa) && r_sp.max_overstress_qp_MPa >= 0.0
        @test isfinite(r_sp.max_overstress_qp_top_MPa) && r_sp.max_overstress_qp_top_MPa >= 0.0
    end
end
