# G322: Stage R2 solver, cache, Vanka, two-phase & Newton VEP closure
#
# Permanently locks the 9 Stage R2 findings from docs/dev/orthogonal_depth_audit.md:
#   - P0-03: Two-phase coupled Darcy-Stokes true reduced residual & linear guard
#   - P0-09: Dynamic Maxwell split elastic_stress & VEP return-mapping dT_f
#            (MaterialModel + composite + spatial viscosity multipliers)
#   - P0-10: tracer_history_weak=true + MaterialModel + pic_mode=:newton
#   - P1-01: Symmetric weighted Additive Schwarz Vanka smoother (SPD, bitwise
#            threaded, wired into driver/Newton/TOML via mg_smoother)
#   - P1-02: SemQuadMGLevelKey includes pressure discretization (pkind)
#   - P1-03: Pressure cache nonsym_tag (K_extra/Bc/Pcm/SemDGP), bfbt_s1/s2,
#            mf_path, Kred rebind, quadrature etav sampling, nonsym S1 LU fallback
#   - P1-04: Explicit guards for dp_u/geo_u on MG/matrix-free + auto effective field
#   - P1-05: mg_tol wired in semquad_step_newton + unconditional Newton fallback warn
#   - P1-06: Maxwell viscoelastic + adaptive CFL elastic-Courant collapse guard

using Test, QuaST, LinearAlgebra, SparseArrays

function _r2_uniform_tree(nref::Int=2; Lx::Float64=1.0, seam::Symbol=:none)
    qt = Quadtree(max(4, nref + 1); Lx=Lx, seam=seam)
    for _ in 1:nref, lf in collect(qt.leaves)
        refine!(qt, lf)
    end
    balance!(qt)
    return qt
end

function _r2_amr_tree()
    qt = _r2_uniform_tree(2)
    for lf in collect(qt.leaves)
        x0, x1, y0, y1 = leaf_box(qt, lf)
        xc, yc = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        if hypot(xc - 0.5, yc - 0.5) < 0.35
            refine!(qt, lf)
        end
    end
    balance!(qt)
    return qt
end

@testset "G322 Stage R2 solver, Vanka, cache & VEP Newton fixes" begin
    # ------------------------------------------------------------------
    # (1) P0-03: Two-phase coupled Darcy-Stokes residual & linear guard
    # ------------------------------------------------------------------
    @testset "P0-03 two-phase residual & linear guard" begin
        ctx = SolverContext()
        with_solver_context(ctx) do
            qt = _r2_uniform_tree(2)
            ss = make_semstokes(qt, 2; pressure=:continuous)
            sq = ss.su
            eta_fn = (x, y) -> 1.0
            fx = (x, y) -> 0.0
            fz = (x, y) -> sinpi(x) * sinpi(y)

            # Dry branch (phi == 0 everywhere)
            phi_dry = zeros(Float64, sq.N)
            tps_dry = solve_semquad_two_phase_stokes(ss, qt, eta_fn, fx, fz, phi_dry;
                                                     bc=:free, deviatoric=true)
            @test hasproperty(tps_dry, :residual)
            @test isfinite(tps_dry.residual) && tps_dry.residual < 1.0e-12
            @test ctx.last_residual[] == tps_dry.residual
            @test isfinite(ctx.last_resid_split[].vel) && ctx.last_resid_split[].vel < 1.0e-11
            @test isfinite(ctx.last_resid_split[].div) && ctx.last_resid_split[].div < 1.0e-11
            @test ctx.last_schur_iters[] == 0

            # Active 3-block branch (phi > 0)
            phi_wet = [0.05 * (1.0 + 0.5 * sinpi(x) * sinpi(y)) for (x, y) in sq.coords]
            tps_wet = solve_semquad_two_phase_stokes(ss, qt, eta_fn, fx, fz, phi_wet;
                                                     k0=1.0e-2, eta_f=1.0e-2, eta_s=1.0,
                                                     bc=:free, wall_bc=(:free, :free, :free, :open),
                                                     deviatoric=true,
                                                     pc_dirichlet_walls=[:top])
            @test hasproperty(tps_wet, :residual)
            @test isfinite(tps_wet.residual) && tps_wet.residual < 1.0e-11
            @test ctx.last_residual[] == tps_wet.residual
            @test isfinite(ctx.last_resid_split[].vel) && ctx.last_resid_split[].vel < 1.0e-10
            @test isfinite(ctx.last_resid_split[].div) && ctx.last_resid_split[].div < 1.0e-10

            # Driver guards & linear=:auto honesty
            pr_tp = Params(Ra=1.0e3, H=0.0, eta_law=:const, bc=:free,
                           wall_bc=(:free, :free, :free, :open), deviatoric=true)
            tp_m = TwoPhaseModel(mode=:coupled, k0=1.0e-2, eta_f=1.0e-2, eta_s=1.0,
                                 pc_dirichlet_walls=[:top])
            th0 = [0.05 * sinpi(x) * sinpi(y) for (x, y) in sq.coords]
            for bad_lin in (:mg, :schur_cg, :lagged)
                @test_throws ArgumentError run_semquad_simulation(
                    deepcopy(qt), pr_tp, copy(th0); p=2, tstop=1.0e-3, dt0=1.0e-3,
                    maxsteps=1, linear=bad_lin, two_phase=tp_m, porosity0=copy(phi_wet))
            end
            r_tp = run_semquad_simulation(
                deepcopy(qt), pr_tp, copy(th0); p=2, tstop=1.0e-3, dt0=1.0e-3,
                maxsteps=1, linear=:auto, two_phase=tp_m, porosity0=copy(phi_wet))
            @test ctx.last_auto_choice[].choice === :direct
            @test ctx.last_auto_choice[].effective === :direct
            @test isfinite(ctx.last_residual[]) && ctx.last_residual[] < 1.0e-11
            @test all(isfinite, r_tp.theta)
        end
    end

    # ------------------------------------------------------------------
    # (2) P0-09: Dynamic Maxwell split elastic_stress & VEP RM dT_f
    # ------------------------------------------------------------------
    @testset "P0-09 Maxwell split & VEP return-mapping Newton" begin
        qt = _r2_uniform_tree(2)
        ss = make_semstokes(qt, 2)
        sq = ss.su
        th0 = [0.08 * sinpi(x) * sinpi(y) for (x, y) in sq.coords]

        # (a) Maxwell split with corotation load & strong temperature-dependent eta:
        # Newton and Picard must converge to the exact same fixed point.
        pr_sp = Params(Ra=1.0e4, H=0.0, eta_law=:expT, deta_T=50.0,
                       shear_modulus=2.0e3, maxwell_vep=:split,
                       maxwell_corot_load=true, maxwell_corotation=:exact,
                       bc=:free)
        r_sp_pic = run_semquad_simulation(
            deepcopy(qt), pr_sp, copy(th0); p=2, tstop=2.0e-4, dt0=1.0e-4,
            maxsteps=2, linear=:direct, pic_mode=:picard, maxpic=30,
            pic_tol=1.0e-9, corotation_guard=false, regime_report=false)
        r_sp_new = run_semquad_simulation(
            deepcopy(qt), pr_sp, copy(th0); p=2, tstop=2.0e-4, dt0=1.0e-4,
            maxsteps=2, linear=:direct, pic_mode=:newton, maxpic=30,
            pic_tol=1.0e-9, newton_maxit=15, corotation_guard=false,
            regime_report=false)
        @test norm(r_sp_new.theta .- r_sp_pic.theta) / max(norm(r_sp_pic.theta), 1.0e-30) < 1.0e-6
        @test norm(r_sp_new.ux .- r_sp_pic.ux) / max(norm(r_sp_pic.ux), 1.0e-30) < 1.0e-6

        # (b) VEP return-mapping with MaterialModel: dT_f must be nonzero and
        # match finite differences, and Newton must match Picard.
        m1 = MaterialSpec(; name="mantle", eta_law=:expT, deta_T=30.0,
                          yield_c=2.0e3, yield_phi=0.0, yield_damper=1.0e-2,
                          shear_modulus=5.0e3, eta_min=1.0e-3, eta_max=1.0e3)
        mm = MaterialModel([m1])
        pr_rm = Params(Ra=1.0e4, H=0.0, eta_law=:const,
                       shear_modulus=5.0e3, maxwell_vep=:return_mapping,
                       bc=:free, eta_multiplier=(x, y) -> 1.0 + 0.3 * x)
        lvs = Set(sq.leaves)
        ux_t = [0.2 * sinpi(x) * cospi(y) for (x, y) in sq.coords]
        uz_t = [-0.2 * cospi(x) * sinpi(y) for (x, y) in sq.coords]
        uf_t = vcat(ux_t, uz_t)
        pv_t = zeros(Float64, ss.sp.N)
        txx0 = fill(10.0, sq.N); tyy0 = fill(-10.0, sq.N); txy0 = fill(5.0, sq.N)
        mk_eta_rm, _ = QuaST._vep_newton_factories(
            sq, ss.sp, pr_rm, sq.geom, txx0, tyy0, txy0, 1.0e-4, 5.0e3,
            mm, nothing, 1, nothing, false, Float64[], lvs)
        eta_c, dT_c, _ = mk_eta_rm(th0, uf_t, pv_t, nothing)
        hT = 1.0e-6
        eta_p = mk_eta_rm(th0 .+ hT, uf_t, pv_t, nothing)[1]
        eta_m = mk_eta_rm(th0 .- hT, uf_t, pv_t, nothing)[1]
        dT_an = dT_c(0.37, 0.41)
        dT_fd = (eta_p(0.37, 0.41) - eta_m(0.37, 0.41)) / (2.0 * hT)
        @test abs(dT_an) > 1.0e-3
        @test abs(dT_an - dT_fd) / max(abs(dT_fd), 1.0e-12) < 1.0e-5

        r_rm_pic = run_semquad_simulation(
            deepcopy(qt), pr_rm, copy(th0); p=2, tstop=2.0e-4, dt0=1.0e-4,
            maxsteps=2, linear=:direct, material_model=mm,
            pic_mode=:picard, maxpic=30, pic_tol=1.0e-8,
            corotation_guard=false, regime_report=false)
        r_rm_new = run_semquad_simulation(
            deepcopy(qt), pr_rm, copy(th0); p=2, tstop=2.0e-4, dt0=1.0e-4,
            maxsteps=2, linear=:direct, material_model=mm,
            pic_mode=:newton, maxpic=30, pic_tol=1.0e-8, newton_maxit=15,
            corotation_guard=false, regime_report=false)
        @test norm(r_rm_new.theta .- r_rm_pic.theta) / max(norm(r_rm_pic.theta), 1.0e-30) < 1.0e-5
        @test norm(r_rm_new.ux .- r_rm_pic.ux) / max(norm(r_rm_pic.ux), 1.0e-30) < 1.0e-5
    end

    # ------------------------------------------------------------------
    # (3) P0-10: tracer_history_weak=true + MaterialModel + Newton
    # ------------------------------------------------------------------
    @testset "P0-10 tracer_history_weak + MaterialModel + Newton" begin
        qt = _r2_uniform_tree(2)
        ss = make_semstokes(qt, 2)
        sq = ss.su
        th0 = [0.1 * sinpi(x) * sinpi(y) for (x, y) in sq.coords]
        m_wk = MaterialSpec(; name="litho", eta_law=:expT, deta_T=20.0,
                            yield_c=20.0, yield_phi=0.0, yield_damper=0.05,
                            weak_f=0.7, weak_eps_ref=0.2,
                            shear_modulus=3.0e3, eta_min=1.0e-3, eta_max=1.0e3)
        mm_wk = MaterialModel([m_wk])
        sw_w = init_tracers(sq, (x, y) -> 1.0; per_leaf=8, seed=17,
                            track_chi=true, chi0=0.8)
        sw_0 = init_tracers(sq, (x, y) -> 1.0; per_leaf=8, seed=17,
                            track_chi=true, chi0=0.0)
        for vep_mode in (:split, :return_mapping)
            pr_w = Params(Ra=1.0e4, H=0.0, eta_law=:const,
                          shear_modulus=3.0e3, maxwell_vep=vep_mode,
                          Di=0.1, heating_dissipation=true, bc=:free)
            r_pic = run_semquad_simulation(
                deepcopy(qt), pr_w, copy(th0); p=2, tstop=1.0e-4, dt0=1.0e-4,
                maxsteps=1, linear=:direct, material_model=mm_wk,
                tracers=copy(sw_w), tracer_history_weak=true,
                pic_mode=:picard, maxpic=60, pic_relax=0.5, pic_tol=1.0e-6,
                corotation_guard=false, regime_report=false)
            r_new = run_semquad_simulation(
                deepcopy(qt), pr_w, copy(th0); p=2, tstop=1.0e-4, dt0=1.0e-4,
                maxsteps=1, linear=:direct, material_model=mm_wk,
                tracers=copy(sw_w), tracer_history_weak=true,
                pic_mode=:newton, maxpic=60, pic_relax=0.5, pic_tol=1.0e-6,
                newton_maxit=25, pic_diag=true,
                corotation_guard=false, regime_report=false)
            dn_w = copy(SEMQUAD_PIC_DIAG[])
            r_n0 = run_semquad_simulation(
                deepcopy(qt), pr_w, copy(th0); p=2, tstop=1.0e-4, dt0=1.0e-4,
                maxsteps=1, linear=:direct, material_model=mm_wk,
                tracers=copy(sw_0), tracer_history_weak=true,
                pic_mode=:newton, maxpic=60, pic_relax=0.5, pic_tol=1.0e-6,
                newton_maxit=25,
                corotation_guard=false, regime_report=false)
            @test all(isfinite, r_new.theta) && all(isfinite, r_new.ux)
            @test !dn_w[1].fallback && dn_w[1].mode === :newton
            @test norm(r_new.theta .- r_pic.theta) / max(norm(r_pic.theta), 1.0e-30) < 1.0e-4
            @test norm(r_new.ux .- r_pic.ux) / max(norm(r_pic.ux), 1.0e-30) < 1.0e-4
            # Weakened chi0=0.8 must produce a measurably different flow from chi0=0.0
            @test norm(r_new.ux .- r_n0.ux) / max(norm(r_n0.ux), 1.0e-30) > 0.05
        end
    end

    # ------------------------------------------------------------------
    # (4) P1-01: Symmetric weighted Additive Schwarz Vanka + mg_smoother
    # ------------------------------------------------------------------
    @testset "P1-01 symmetric weighted Vanka & mg_smoother wiring" begin
        qt = _r2_amr_tree()
        eta_jump = (x, y) -> (hypot(x - 0.5, y - 0.5) < 0.25 ? 1.0e6 : 1.0)
        z2 = (x, y) -> 0.0
        fz = (x, y) -> sinpi(x) * sinpi(y)

        for pmode in (:continuous, :discontinuous)
            ss = make_semstokes(qt, 2; pressure=pmode)
            u_d, p_d, _, _, _ = solve_semquad_stokes_var(
                ss, qt, eta_jump, z2, fz, z2, z2; bc=:rigid, linear=:direct)
            u_v1, p_v1, _, _, _ = solve_semquad_stokes_var(
                ss, qt, eta_jump, z2, fz, z2, z2; bc=:rigid, linear=:mg,
                mg_operator=:matrixfree, mg_smoother=:vanka, mg_tol=1.0e-9,
                mg_threads=1)
            @test norm(u_v1 .- u_d) / max(norm(u_d), 1.0e-30) < 1.0e-7
            @test norm(p_v1 .- p_d) / max(norm(p_d), 1.0e-30) < 1.0e-6

            # Bitwise thread determinism of colored weighted Vanka
            nt_test = min(4, Threads.nthreads())
            u_vt, p_vt, _, _, _ = solve_semquad_stokes_var(
                ss, qt, eta_jump, z2, fz, z2, z2; bc=:rigid, linear=:mg,
                mg_operator=:matrixfree, mg_smoother=:vanka, mg_tol=1.0e-9,
                mg_threads=nt_test)
            @test u_vt == u_v1
            @test p_vt == p_v1
        end

        # Verify symmetry & SPD of the weighted Vanka smoother operator
        ss2 = make_semstokes(qt, 2; pressure=:continuous)
        asm = solve_semquad_stokes_var(ss2, qt, eta_jump, z2, fz, z2, z2;
                                       bc=:rigid, linear=:direct, assemble_only=true)
        mg = QuaST.make_semquad_mg(ss2, qt, 2, :rigid, false, eta_jump, asm.Kred;
                             smoother=:vanka, operator=:sparse,
                             fine_Cu=asm.Cu, fine_free=asm.free)
        vl = mg.vanka[end]::QuaST.SemQuadVankaLevel
        @test isfinite(vl.lam_max) && vl.lam_max > 0.0
        nf = vl.nf
        a_v = [sin(1.3 * i) for i in 1:nf]
        b_v = [cos(0.7 * i) for i in 1:nf]
        Ma = zeros(Float64, nf); Mb = zeros(Float64, nf)
        QuaST._semquad_vanka_raw_apply!(Ma, a_v, vl, 1, nothing)
        QuaST._semquad_vanka_raw_apply!(Mb, b_v, vl, 1, nothing)
        @test abs(dot(a_v, Mb) - dot(b_v, Ma)) / max(abs(dot(a_v, Mb)), 1.0e-30) < 1.0e-12
        @test dot(a_v, Ma) > 0.0
        # Spectral contraction of damped Vanka step: ||(I - scale*M*A) a||_A < ||a||_A
        r_a = -(asm.Kred * a_v)
        u_step = copy(a_v)
        QuaST._semquad_vanka_level_apply!(u_step, r_a, vl, 0.5, 1, nothing)
        @test dot(u_step, asm.Kred * u_step) < dot(a_v, asm.Kred * a_v)

        # End-to-end driver + Newton-MG + TOML schema wiring for mg_smoother
        pr_v = Params(Ra=1.0e3, H=0.0, eta_law=:expT, deta_T=10.0, bc=:free)
        th_v = [0.05 * sinpi(x) * sinpi(y) for (x, y) in ss2.su.coords]
        r_drv_d = run_semquad_simulation(
            deepcopy(qt), pr_v, copy(th_v); p=2, tstop=1.0e-4, dt0=1.0e-4,
            maxsteps=1, linear=:direct, pic_mode=:newton, pic_tol=1.0e-8)
        r_drv_v = run_semquad_simulation(
            deepcopy(qt), pr_v, copy(th_v); p=2, tstop=1.0e-4, dt0=1.0e-4,
            maxsteps=1, linear=:mg, mg_smoother=:vanka, pic_mode=:newton,
            pic_tol=1.0e-8, mg_tol=1.0e-8)
        @test norm(r_drv_v.theta .- r_drv_d.theta) / max(norm(r_drv_d.theta), 1.0e-30) < 1.0e-6
        @test_throws ArgumentError run_semquad_simulation(
            deepcopy(qt), pr_v, copy(th_v); p=2, tstop=1.0e-4, dt0=1.0e-4,
            maxsteps=1, linear=:mg, mg_smoother=:sgs, pic_mode=:newton)
        @test "mg_smoother" in QuaST._TOML_DRIVER_KEYS
        @test "mg_smoother" in QuaST._TOML_SYMBOL_KEYS
    end

    # ------------------------------------------------------------------
    # (5) P1-02: SemQuadMGLevelKey includes pkind (:continuous vs :discontinuous)
    # ------------------------------------------------------------------
    @testset "P1-02 MG level cache key distinguishes pkind" begin
        ctx = SolverContext(; mg_level_cache=true)
        with_solver_context(ctx) do
            qt = _r2_amr_tree()
            eta_fn = (x, y) -> 1.0 + 10.0 * y
            z2 = (x, y) -> 0.0
            fz = (x, y) -> sinpi(x) * sinpi(y)

            ss_c = make_semstokes(qt, 2; pressure=:continuous)
            ss_d = make_semstokes(qt, 2; pressure=:discontinuous)
            uc_dir, pc_dir, _, _, _ = solve_semquad_stokes_var(
                ss_c, qt, eta_fn, z2, fz, z2, z2; bc=:rigid, linear=:direct)
            ud_dir, pd_dir, _, _, _ = solve_semquad_stokes_var(
                ss_d, qt, eta_fn, z2, fz, z2, z2; bc=:rigid, linear=:direct)

            uc_mg, pc_mg, _, _, _ = solve_semquad_stokes_var(
                ss_c, qt, eta_fn, z2, fz, z2, z2; bc=:rigid, linear=:mg, mg_tol=1.0e-9)
            ud_mg, pd_mg, _, _, _ = solve_semquad_stokes_var(
                ss_d, qt, eta_fn, z2, fz, z2, z2; bc=:rigid, linear=:mg, mg_tol=1.0e-9)

            @test norm(uc_mg .- uc_dir) / max(norm(uc_dir), 1.0e-30) < 1.0e-7
            @test norm(ud_mg .- ud_dir) / max(norm(ud_dir), 1.0e-30) < 1.0e-7
            @test norm(pd_mg .- pd_dir) / max(norm(pd_dir), 1.0e-30) < 1.0e-6
        end
    end

    # ------------------------------------------------------------------
    # (6) P1-03: Pressure cache tag, bfbt_s1/s2, etav sampling & nonsym S1
    # ------------------------------------------------------------------
    @testset "P1-03 pressure cache key, etav & nonsymmetric S1" begin
        ctx = SolverContext()
        with_solver_context(ctx) do
            qt = _r2_uniform_tree(2)
            ss = make_semstokes(qt, 2; pressure=:continuous)
            eta_hi = (x, y) -> (x > 0.5 ? 500.0 : 1.0)
            z2 = (x, y) -> 0.0
            fz = (x, y) -> sinpi(x) * sinpi(y)

            # On matrix-free bfbt_s2=:free, F1 depends only on M_u(sqrt(eta)),
            # so changing K_extra (e.g. CFL-adaptive FSSA) must REUSE F1 while
            # rebinding applyK cleanly to match :direct; on :lsc / bfbt_s2=:matrix,
            # changing K_extra MUST rebuild the cached factor.
            Nu = ss.su.N
            K1 = spdiagm(0 => fill(0.1, 2 * Nu))
            K2 = spdiagm(0 => fill(5.0, 2 * Nu))
            solve_semquad_stokes_var(ss, qt, eta_hi, z2, fz, z2, z2;
                                     bc=:free, linear=:mg, mg_operator=:matrixfree,
                                     K_extra=K1, mg_tol=1.0e-8)
            b1 = ctx.pressure_builds[]
            u_k2_mg, _, _, _, _ = solve_semquad_stokes_var(
                ss, qt, eta_hi, z2, fz, z2, z2;
                bc=:free, linear=:mg, mg_operator=:matrixfree,
                K_extra=K2, mg_tol=1.0e-8)
            b2 = ctx.pressure_builds[]
            @test b2 == b1
            @test ctx.last_pressure_reused[]
            u_k2_dir, _, _, _, _ = solve_semquad_stokes_var(
                ss, qt, eta_hi, z2, fz, z2, z2;
                bc=:free, linear=:direct, K_extra=K2)
            @test norm(u_k2_mg - u_k2_dir) / norm(u_k2_dir) < 1.0e-6

            solve_semquad_stokes_var(ss, qt, eta_hi, z2, fz, z2, z2;
                                     bc=:free, linear=:mg, mg_operator=:sparse,
                                     mg_pressure_mode=:lsc, K_extra=K1, mg_tol=1.0e-8)
            bl1 = ctx.pressure_builds[]
            solve_semquad_stokes_var(ss, qt, eta_hi, z2, fz, z2, z2;
                                     bc=:free, linear=:mg, mg_operator=:sparse,
                                     mg_pressure_mode=:lsc, K_extra=K2, mg_tol=1.0e-8)
            @test ctx.pressure_builds[] > bl1
            b2 = ctx.pressure_builds[]

            # bfbt_s1=:cg_diag must not crash and must not reuse :chol cache entry
            solve_semquad_stokes_var(ss, qt, eta_hi, z2, fz, z2, z2;
                                     bc=:free, linear=:mg, mg_operator=:matrixfree,
                                     mg_pressure_bfbt_s1_solve=:cg_diag,
                                     mg_tol=1.0e-8)
            @test ctx.pressure_builds[] > b2

            # Quadrature etav sampling detects localized viscosity contrast inside semquad_mg_pressure_precond
            op = semquad_kop(ss, qt)
            etav_spike = ones(Float64, length(op.xq))
            etav_spike[1] = 1.0e4
            asm_p = solve_semquad_stokes_var(ss, qt, (x, y) -> 1.0, z2, fz, z2, z2;
                                             bc=:rigid, linear=:direct, assemble_only=true)
            QuaST.semquad_mg_pressure_precond(ss, asm_p.Cu, asm_p.Cp, asm_p.Bs, asm_p.Bt,
                                              asm_p.Kred, (x, y) -> 1.0; mode=:auto, cache=false)
            @test ctx.last_pressure_mode[] === :mass
            QuaST.semquad_mg_pressure_precond(ss, asm_p.Cu, asm_p.Cp, asm_p.Bs, asm_p.Bt,
                                              asm_p.Kred, (x, y) -> 1.0; mode=:auto, cache=false,
                                              etav=etav_spike)
            @test ctx.last_pressure_mode[] === :bfbt

            # Nonsymmetric S1 (Bc != Bm via anelastic rho(y)) succeeds cleanly
            u_an_d, p_an_d, _, _, _ = solve_semquad_stokes_var(
                ss, qt, eta_hi, z2, fz, z2, z2;
                mass_rho=(y -> exp(1.5 * (1.0 - y))), mass_form=:anelastic,
                bc=:rigid, linear=:direct)
            u_an_m, p_an_m, _, _, _ = solve_semquad_stokes_var(
                ss, qt, eta_hi, z2, fz, z2, z2;
                mass_rho=(y -> exp(1.5 * (1.0 - y))), mass_form=:anelastic,
                bc=:rigid, linear=:mg, mg_operator=:matrixfree, mg_tol=1.0e-8)
            @test norm(u_an_m .- u_an_d) / max(norm(u_an_d), 1.0e-30) < 1.0e-6
            @test norm(p_an_m .- p_an_d) / max(norm(p_an_d), 1.0e-30) < 1.0e-5
        end
    end

    # ------------------------------------------------------------------
    # (7) P1-04: Explicit guards & transparent auto effective field
    # ------------------------------------------------------------------
    @testset "P1-04 explicit guards & auto effective tracking" begin
        ctx = SolverContext()
        with_solver_context(ctx) do
            qt = _r2_uniform_tree(2)
            ss = make_semstokes(qt, 2)
            sq = ss.su
            u0 = zeros(Float64, 2 * sq.N)
            p0 = zeros(Float64, ss.sp.N)
            eta1 = (x, y) -> 1.0
            z2 = (x, y) -> 0.0
            fz = (x, y) -> sinpi(x) * sinpi(y)

            # dp_u on MG must throw ArgumentError instead of silent drop
            @test_throws ArgumentError solve_semquad_stokes_var(
                ss, qt, eta1, z2, fz, z2, z2; bc=:rigid, linear=:mg,
                dp_u=u0, dp_pfield=p0, dp_coef=(x, y, ed, p) -> 0.0)
            # geo_u on assemble_only=:mg must throw ArgumentError
            @test_throws ArgumentError solve_semquad_stokes_var(
                ss, qt, eta1, z2, fz, z2, z2; bc=:rigid, linear=:direct,
                assemble_only=:mg, geo_u=u0, geo_coef=(x, y, ed) -> 0.0)

            # linear=:auto on MG-sized tree with schur_precond=:none warns and falls back to :direct
            qt_big = _r2_uniform_tree(4)
            ss_big = make_semstokes(qt_big, 2)
            @test_logs (:warn, r"schur_precond") solve_semquad_stokes_var(
                ss_big, qt_big, eta1, z2, fz, z2, z2; bc=:rigid, linear=:auto,
                schur_precond=:none)
            @test ctx.last_auto_choice[].choice === :direct
            @test ctx.last_auto_choice[].effective === :direct

            # When linear=:auto selects :mg and falls back to :direct, choice stays :mg
            # (G205 pin) while effective reflects :direct.
            solve_semquad_stokes_var(
                ss_big, qt_big, eta1, z2, fz, z2, z2; bc=:rigid, linear=:auto,
                mg_maxit=1, mg_tol=1.0e-14, auto_fallback_tol=1.0e-12)
            @test ctx.last_auto_choice[].choice === :mg
            @test ctx.last_auto_choice[].effective === :direct
        end
    end

    # ------------------------------------------------------------------
    # (8) P1-05: mg_tol guard & unconditional Newton fallback warning
    # ------------------------------------------------------------------
    @testset "P1-05 mg_tol validation & Newton fallback warning" begin
        qt = _r2_uniform_tree(2)
        ss = make_semstokes(qt, 2)
        sq = ss.su
        pr = Params(Ra=1.0e4, H=0.0, eta_law=:expT, deta_T=20.0, bc=:free)
        th0 = [0.05 * sinpi(x) * sinpi(y) for (x, y) in sq.coords]
        mk_eta = (th, uf, pf=nothing, cv=nothing) -> (
            (x, y) -> eta_at(Tbar(y, 0.0) + QuaST._semquad_eval_at(sq, th, x, y, Set(qt.leaves)), y, pr)[1],
            (x, y) -> deta_dT_at(Tbar(y, 0.0) + QuaST._semquad_eval_at(sq, th, x, y, Set(qt.leaves)), y, pr),
            nothing)
        @test_throws ArgumentError semquad_step_newton(
            ss, qt, pr, th0, th0, zeros(sq.N), zeros(sq.N), zeros(ss.sp.N),
            mk_eta; dt=1.0e-4, dt_prev=1.0e-4, mg_tol=-1.0)

        # Forced Newton failure (newton_maxit=1, impossible tol) with verbose=false MUST warn
        @test_logs (:warn, r"pic_mode=:newton failed") (:warn, r"Picard fallback") begin
            run_semquad_simulation(
                deepcopy(qt), pr, copy(th0); p=2, tstop=1.0e-4, dt0=1.0e-4,
                maxsteps=1, linear=:direct, pic_mode=:newton, maxpic=1,
                newton_maxit=1, pic_tol=1.0e-15, verbose=false)
        end
    end

    # ------------------------------------------------------------------
    # (9) P1-06: Maxwell + adaptive CFL elastic-Courant collapse guard
    # ------------------------------------------------------------------
    @testset "P1-06 Maxwell elastic-Courant CFL collapse guard" begin
        qt = _r2_uniform_tree(2)
        ss = make_semstokes(qt, 2)
        sq = ss.su
        th0 = [0.1 * sinpi(x) * sinpi(y) for (x, y) in sq.coords]
        # Very soft shear modulus G + adaptive CFL + tiny dtmin triggers
        # elastic-Courant collapse (eta_eff ~ G*dt softens -> umax rises -> dt_cfl collapses).
        pr_col = Params(Ra=1.0e5, H=0.0, eta_law=:expT, deta_T=1.0,
                        shear_modulus=1.0e2, bc=:free)
        @test_throws ErrorException run_semquad_simulation(
            deepcopy(qt), pr_col, copy(th0); p=2, tstop=1.0, dt0=1.0e-3,
            dtmax=1.0e-3, dtmin=1.0e-9, cfl=0.2, maxsteps=50,
            linear=:direct, corotation_guard=false, regime_report=false)
    end
end
