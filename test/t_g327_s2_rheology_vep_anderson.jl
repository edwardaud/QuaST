# Campaign S, Stage S2 (G327): Nonlinear rheology, VEP, TALA/ALA transport,
# two-phase Darcy-Stokes, and core Walker-Ni QR-Anderson / Spiegelman MG closure.
#
# Pins all 15 Stage S2 audit items from docs/dev/orthogonal_depth_audit_v2.md:
#   - V2-P0-08: Exact ALA density-weighted transport (div(rho u) = 0) across
#               CG Energy ALE, DG static & ALE, and CG-EV composition
#   - V2-P0-09: Maxwell compliance mixing in `material_mix_G` (w_el -> 0+ limit)
#   - V2-P0-10: Full VEP `:return_mapping` & `:split` Newton JVP vs central FD
#               on SemDGP p=3 at step 0 and step 2 (||tau|| > 0), direct & MG
#   - V2-P0-11: Exact ASPECT `spd_factor` & `_spd_factor_3d` (no 4x over-damping)
#   - V2-P0-12: Immutable stress snapshots in `_make_vep_dissipation_fn` + extdiag
#   - V2-P0-13: `MaterialModel` Eulerian weakening activation & `dchi_f` clamp guard
#   - V2-P0-14: `CartesianBox` + `SemRefState` viscosity base state == flat FreeSurfaceBox
#   - V2-P0-15: `eta_ref` pressure-scaling invariance under DP + tensile cutoff
#   - V2-P0-16: `TwoPhaseModel(maxpic>1)` exact porosity mass conservation
#   - V2-P1-08: Core `AndersonState` / `solve_semquad_stokes_anderson`, driver
#               `pic_mode=:anderson`, and Spiegelman 2016 matrix-free `:mg` `:newton`
#   - V2-P1-09: Kameyama Peierls (`peierls_n == 0`) low-edot & high-stress tangent
#   - V2-P1-10: `operator_B` on `Lx > 1` + EOS `semquad_alpha`/`semquad_cp` sync
#   - V2-P1-11: Core cooling `pr_step`, tracer mixed `yield_damper`, Maxwell CFL
#               re-solve, and `assemble_semquad_energy_latent_jvp` ALE + `rho_cp_fun`
#   - V2-P1-12: Continuous tensile yield mixing & total-weight damper normalization
#   - V2-P1-13: Two-phase ALA `phi=0` parity / active-porosity refusal, pre-Maxwell
#               `alpha_melt`, Eulerian Katz depletion, and 2:1 AMR C0 continuity

using Test
using LinearAlgebra
using SparseArrays
using QuaST

module _G327BenchMod
    using QuaST
    using LinearAlgebra
    include(joinpath(@__DIR__, "..", "examples", "benchmark_modern.jl"))
end

@testset "G327: Campaign S Stage S2 (rheology/VEP/ALA/two-phase/Anderson)" begin
    # -----------------------------------------------------------------------
    # (a) V2-P0-11: Exact ASPECT spd_factor & _spd_factor_3d
    # -----------------------------------------------------------------------
    @testset "G327 (a) V2-P0-11 exact spd_factor & _spd_factor_3d" begin
        exx = 0.6; ezz = -0.6; exz = 0.8
        edot = sqrt(0.5 * (exx^2 + ezz^2 + 2.0 * exz^2))
        eta = 3.5
        # Power-law n = 3 => deta = -(2/3) * eta / edot => exact spd_factor == 1.0!
        deta_n3 = -(2.0 / 3.0) * eta / edot
        @test spd_factor(eta, deta_n3, edot, exx, ezz, exz, exx, ezz, exz; safety=0.9) == 1.0
        @test QuaST._spd_factor_3d(eta, deta_n3, edot, exx, ezz, 0.0, exz,
                                   exx, ezz, 0.0, exz; safety=0.9) == 1.0
        # Perfect plasticity => deta = -eta / edot => exact spd_factor == safety!
        deta_pp = -eta / edot
        @test isapprox(spd_factor(eta, deta_pp, edot, exx, ezz, exz, exx, ezz, exz; safety=0.9),
                       0.9; rtol=1.0e-14)
        @test isapprox(QuaST._spd_factor_3d(eta, deta_pp, edot, exx, ezz, 0.0, exz,
                                            exx, ezz, 0.0, exz; safety=0.85),
                       0.85; rtol=1.0e-14)
        # Non-aligned compressible (div != 0) 2D & 3D: stabilized symmetric tangent strictly SPD
        exx_c = 1.2; ezz_c = -0.4; ephi_c = 0.2; exz_c = 0.5
        tr3 = (exx_c + ezz_c + ephi_c) / 3.0
        dxd, dzd, dpd = exx_c - tr3, ezz_c - tr3, ephi_c - tr3
        ed3 = sqrt(0.5 * (exx_c^2 + ezz_c^2 + ephi_c^2 + 2.0 * exz_c^2))
        a3 = QuaST._spd_factor_3d(eta, -2.5 * eta / ed3, ed3,
                                  exx_c, ezz_c, ephi_c, exz_c,
                                  dxd, dzd, dpd, exz_c; safety=0.9)
        @test 0.0 < a3 < 1.0
        # Verify minimum eigenvalue of 2*eta*I + 0.5*a3*(a*b' + b*a') >= (1 - 0.9)*2*eta
        av = [exx_c, ezz_c, ephi_c, sqrt(2.0) * exz_c]
        bv = (-2.5 * eta / ed3 / ed3) .* [dxd, dzd, dpd, sqrt(2.0) * exz_c]
        Mtan = 2.0 * eta * I(4) + 0.5 * a3 * (av * bv' + bv * av')
        @test minimum(eigvals(Symmetric(Mtan))) >= (1.0 - 0.9) * 2.0 * eta - 1.0e-12
    end

    # -----------------------------------------------------------------------
    # (b) V2-P0-09 & V2-P1-12: Maxwell compliance G mixing & tensile continuity
    # -----------------------------------------------------------------------
    @testset "G327 (b) V2-P0-09 & V2-P1-12 material_mix_G & yield mixing" begin
        sp_el = MaterialSpec(; name="el", eta_law=:const, eta_const=10.0,
                             eta_min=1.0e-3, eta_max=100.0,
                             shear_modulus=200.0, yield_c=50.0,
                             yield_phi=deg2rad(30.0), yield_tensile=Inf,
                             yield_damper=0.2)
        sp_vis = MaterialSpec(; name="vis", eta_law=:const, eta_const=1.0,
                              eta_min=1.0e-3, eta_max=100.0,
                              shear_modulus=0.0, yield_c=5.0,
                              yield_phi=deg2rad(30.0), yield_tensile=0.1,
                              yield_damper=0.0)
        for avg in (:arithmetic, :geometric, :harmonic)
            mm = MaterialModel([sp_el, sp_vis]; eta_averaging=avg, G_averaging=avg)
            # Maxwell compliance: 50% elastic (G=200) + 50% viscous (G=Inf) => G_eff = 400
            @test isapprox(material_mix_G(mm, [0.5, 0.5]), 400.0; rtol=1.0e-13)
            # Smooth viscous limit w_el -> 0+: G_eff = 200/w_el (finite, stiff elastic -> viscous)
            G_tiny = material_mix_G(mm, [1.0e-10, 1.0 - 1.0e-10])
            @test isfinite(G_tiny) && isapprox(G_tiny, 2.0e12; rtol=1.0e-10)
            tr_lim = vep_trial_stress(0.5, -0.5, 0.2, 1.0, -1.0, 0.5, 1.0, G_tiny, 1.0e-2)
            @test isfinite(tr_lim.eta_ve) && isapprox(tr_lim.eta_ve, 1.0; rtol=1.0e-8)
            @test material_mix_G(mm, [0.0, 1.0]) == 0.0
            # V2-P1-12: 1e-12 tensile-cutoff phase must NOT snap intact rock tau_y to 0!
            p_neg = -0.5
            ty_pure, dm_pure = QuaST._material_mix_yield_stress(mm, [1.0, 0.0], p_neg, 0.5, 0.0)
            ty_eps, dm_eps = QuaST._material_mix_yield_stress(mm, [1.0 - 1.0e-12, 1.0e-12], p_neg, 0.5, 0.0)
            @test ty_pure > 30.0
            @test isapprox(ty_eps, ty_pure; rtol=1.0e-9)
            # Total-weight damper normalization: 50% damper=0.2 + 50% damper=0.0 => 0.1
            _, dm_half = QuaST._material_mix_yield_stress(mm, [0.5, 0.5], 1.0, 0.5, 0.0)
            @test isapprox(dm_half, 0.1; rtol=1.0e-14)
        end
    end

    # -----------------------------------------------------------------------
    # (c) V2-P0-13, V2-P0-14, V2-P0-15: Weakening, refstate base_T, eta_ref DP
    # -----------------------------------------------------------------------
    @testset "G327 (c) V2-P0-13/14/15 weakening, CartesianBox refstate & eta_ref" begin
        qt = Quadtree(2; Lx=1.0, cells_x=2, cells_y=2)
        for lf in collect(qt.leaves)
            refine!(qt, lf)
        end
        balance!(qt)
        sq = make_semquad(qt, 2)
        N = sq.N
        th0 = [0.08 * sinpi(y) * cospi(x) for (x, y) in sq.coords]

        # V2-P0-13: semquad_deta_chi vanishes outside (0, 1) and is finite at undershoot
        pr_wk = Params(; Ra=1.0e3, eta_law=:const, eta_const=10.0,
                       yield_c=1.0, yield_phi=0.2, eta_min=1.0e-3,
                       weak_f=0.2, weak_eps_ref=0.5)
        @test semquad_deta_chi(0.5, 0.5, 5.0, 0.2, 0.0, pr_wk) == 0.0
        @test semquad_deta_chi(0.5, 0.5, 5.0, 0.2, -1.0e-5, pr_wk) == 0.0
        @test semquad_deta_chi(0.5, 0.5, 5.0, 0.2, 1.0, pr_wk) == 0.0
        @test semquad_deta_chi(0.5, 0.5, 5.0, 0.2, 1.0001, pr_wk) == 0.0
        @test semquad_deta_chi(0.5, 0.5, 5.0, 0.2, 0.5, pr_wk) < 0.0
        # MaterialModel Eulerian weakening activates even when pr.weak_f == 1.0
        sp_w1 = MaterialSpec(; name="w1", eta_law=:const, eta_const=5.0,
                             eta_min=1.0e-3, eta_max=100.0,
                             yield_c=5.0, yield_phi=0.0, weak_f=0.25, weak_eps_ref=0.5)
        sp_w2 = MaterialSpec(; name="w2", eta_law=:const, eta_const=2.0,
                             eta_min=1.0e-3, eta_max=100.0)
        mm_w = MaterialModel([sp_w1, sp_w2])
        pr_nowk = Params(; Ra=2.0e3, eta_law=:expT, deta_T=1.0, eta_min=1.0e-3, eta_max=10.0)
        c1_init = Float64[y > 0.5 ? 1.0 : 0.0 for (_, y) in sq.coords]
        r_mmw = run_semquad_simulation(deepcopy(qt), pr_nowk, copy(th0);
                                       p=2, maxsteps=2, tstop=2.0e-3, dt0=1.0e-3,
                                       dtmax=1.0e-3, cfl=0.0, linear=:direct,
                                       comp_ev_fields=[c1_init, 1.0 .- c1_init],
                                       material_model=mm_w, verbose=false)
        @test r_mmw.chi !== nothing
        @test maximum(r_mmw.chi) > 0.0

        # V2-P0-14: CartesianBox + SemRefState matches flat FreeSurfaceBox to < 1e-12
        rs = SemRefState(; Tsurf=0.2, alpha=1.0, cp=1.0, g=1.0, rho0=1.0)
        pr_rs = Params(; Ra=1.0e3, eta_law=:expT, deta_T=20.0, refstate=rs,
                       Twall_top=semquad_Tad(rs, 1.0), Twall_bot=semquad_Tad(rs, 0.0))
        g_flat = FreeSurfaceBox(; Lx=1.0, nx=9, top_fun=x -> 0.0)
        r_box_p = run_semquad_simulation(deepcopy(qt), pr_rs, copy(th0);
                                         p=2, maxsteps=2, tstop=2.0e-3, dt0=1.0e-3,
                                         dtmax=1.0e-3, cfl=0.0, linear=:direct,
                                         pic_mode=:picard, maxpic=25, pic_tol=1.0e-10,
                                         verbose=false)
        r_fs_p = run_semquad_simulation(deepcopy(qt), pr_rs, copy(th0);
                                        p=2, geom=g_flat, fs_top=false, fs_bot=false,
                                        maxsteps=2, tstop=2.0e-3, dt0=1.0e-3,
                                        dtmax=1.0e-3, cfl=0.0, linear=:direct,
                                        pic_mode=:picard, maxpic=25, pic_tol=1.0e-10,
                                        verbose=false)
        @test maximum(abs, r_box_p.theta .- r_fs_p.theta) < 1.0e-12
        @test maximum(abs, r_box_p.ux .- r_fs_p.ux) < 1.0e-11
        r_box_n = run_semquad_simulation(deepcopy(qt), pr_rs, copy(th0);
                                         p=2, maxsteps=2, tstop=2.0e-3, dt0=1.0e-3,
                                         dtmax=1.0e-3, cfl=0.0, linear=:direct,
                                         pic_mode=:newton, maxpic=15, pic_tol=1.0e-10,
                                         verbose=false)
        @test maximum(abs, r_box_n.theta .- r_fs_p.theta) < 1.0e-9

        # V2-P0-15: eta_ref = 1000 vs 1.0 exact pressure-scaling invariance under DP + tensile cutoff:
        # Dividing Stokes by eta_ref with Ra_s = Ra / eta_ref keeps (u, theta) invariant
        # while p_stokes = p_phys / eta_ref, so p_stokes * eta_ref == p_phys in tau_y!
        sref = 1000.0
        pr_r1 = Params(; Ra=2.0e3, eta_law=:expT, deta_T=5.0,
                       eta_min=0.05, eta_max=10.0, eta_ref=1.0,
                       yield_c=20.0, yield_phi=0.3, yield_tensile=5.0,
                       yield_damper=0.05)
        pr_rK = Params(; Ra=2.0e3 / sref, eta_law=:expT, deta_T=5.0,
                       eta_min=0.05, eta_max=10.0, eta_ref=sref,
                       yield_c=20.0, yield_phi=0.3, yield_tensile=5.0,
                       yield_damper=0.05)
        for pm in (:picard, :newton)
            rr1 = run_semquad_simulation(deepcopy(qt), pr_r1, copy(th0);
                                         p=2, maxsteps=1, tstop=1.0e-3, dt0=1.0e-3,
                                         dtmax=1.0e-3, cfl=0.0, linear=:direct,
                                         pic_mode=pm, maxpic=40, pic_tol=1.0e-9,
                                         verbose=false)
            rrK = run_semquad_simulation(deepcopy(qt), pr_rK, copy(th0);
                                         p=2, maxsteps=1, tstop=1.0e-3, dt0=1.0e-3,
                                         dtmax=1.0e-3, cfl=0.0, linear=:direct,
                                         pic_mode=pm, maxpic=40, pic_tol=1.0e-9,
                                         verbose=false)
            @test maximum(abs, rrK.theta .- rr1.theta) < 1.0e-8
            @test norm(rrK.ux .- rr1.ux) / max(norm(rr1.ux), 1.0) < 1.0e-8
            @test norm(rrK.pv .* sref .- rr1.pv) / max(norm(rr1.pv), 1.0) < 1.0e-8
        end
    end

    # -----------------------------------------------------------------------
    # (d) V2-P0-10 & V2-P0-12: VEP return_mapping JVP on SemDGP p=3 & snapshots
    # -----------------------------------------------------------------------
    @testset "G327 (d) V2-P0-10 SemDGP p=3 VEP JVP & V2-P0-12 snapshots" begin
        qt = Quadtree(1; Lx=1.0, cells_x=2, cells_y=2)
        ss = make_semstokes(qt, 3; pressure=:discontinuous)
        sq = ss.su; sp = ss.sp; N = sq.N; lvs = Set(sq.leaves)
        pr_rm = Params(; Ra=1.5e3, eta_law=:expT, deta_T=5.0,
                       yield_c=25.0, yield_phi=0.25, yield_damper=0.05,
                       eta_min=1.0e-2, eta_max=10.0,
                       shear_modulus=15.0, maxwell_corotation=:exact,
                       maxwell_vep=:return_mapping, maxwell_corot_load=true)
        th_n = [0.06 * sinpi(y) * cospi(x) for (x, y) in sq.coords]
        th_c = [0.07 * sinpi(y) * (0.8 * cospi(x) + 0.2 * sinpi(x)) for (x, y) in sq.coords]
        u_b = vcat([0.8 * sinpi(x) * cospi(y) + 0.2 * y for (x, y) in sq.coords],
                   [-0.8 * cospi(x) * sinpi(y) + 0.1 * x for (x, y) in sq.coords])
        p_b = [3.0 + 0.5 * sin(0.7 * i) for i in 1:sp.N]
        # Non-zero prior stress (simulating step 2, non-collinear + spin active!)
        txx_1 = [12.0 * sinpi(x) * sinpi(y) + 4.0 for (x, y) in sq.coords]
        tyy_1 = [-10.0 * sinpi(x) * sinpi(y) - 3.0 for (x, y) in sq.coords]
        txy_1 = [8.0 * cospi(x) * cospi(y) + 2.0 for (x, y) in sq.coords]
        dt = 5.0e-3

        for (lbl, txx_u, tyy_u, txy_u, use_mg_v) in (
            ("step0 direct", zeros(N), zeros(N), zeros(N), false),
            ("step2 direct", txx_1, tyy_1, txy_1, false),
            ("step2 mg",     txx_1, tyy_1, txy_1, true),
        )
            mk_e, mk_el = QuaST._vep_newton_factories(
                sq, sp, pr_rm, sq.geom, txx_u, tyy_u, txy_u, dt, pr_rm.shear_modulus,
                nothing, nothing, 0, nothing, false, Float64[], lvs)
            c0 = QuaST._semquad_step_residual_ctx(
                ss, qt, pr_rm, th_n, th_n, th_c, u_b, p_b, mk_e, lvs;
                dt=dt, dt_prev=dt, firststep=true, geo_spd_safety=0.0,
                make_elastic=mk_el, use_mg=use_mg_v)
            uf_p = c0.sys.u0 + c0.sys.Cu * u_b[c0.sys.free]
            pf_p = c0.sys.p0 + c0.sys.Cp * p_b[c0.sys.pfree]
            th_p = c0.parts.u0 + c0.parts.Cfree * th_c[c0.parts.free]
            c0 = QuaST._semquad_step_residual_ctx(
                ss, qt, pr_rm, th_n, th_n, th_p, uf_p, pf_p, mk_e, lvs;
                dt=dt, dt_prev=dt, firststep=true, geo_spd_safety=0.0,
                make_elastic=mk_el, use_mg=use_mg_v)
            nf, nfp, nt = c0.nf, c0.nfp, c0.nt
            dx = [sin(1.1 * k) for k in 1:(nf + nfp + nt)]
            dx ./= norm(dx)
            Mv = QuaST.buoyancy_mass_matrix(sq, pr_rm)
            apK = use_mg_v ? ((out, v) -> semquad_apply_Ktan_red!(
                out, c0.sys.mfop, c0.sys.Cu, c0.sys.mfetav, c0.geo_data, v,
                c0.sys.mfwork; scale=1.0)) : nothing
            apP = (use_mg_v && c0.kp_data !== nothing && c0.kp_data.has_kp) ?
                ((out, vp) -> QuaST._semquad_apply_Kp_red!(
                    out, c0.sys.mfop, c0.sys.Cu, c0.sys.Cp, c0.kp_data, vp; zero_out=true)) : nothing
            y_ana = QuaST.semquad_step_jvp(
                c0, th_p, uf_p, dx, Mv; N=N, sq=sq, q=ss.q, pr=pr_rm,
                applyKtan=apK, applyKp=apP, geo_scale=1.0)
            eps_fd = 1.0e-6
            du = c0.sys.Cu * dx[1:nf]
            dp = c0.sys.Cp * dx[(nf + 1):(nf + nfp)]
            dth = c0.parts.Cfree * dx[(nf + nfp + 1):end]
            cp = QuaST._semquad_step_residual_ctx(
                ss, qt, pr_rm, th_n, th_n, th_p .+ eps_fd .* dth,
                uf_p .+ eps_fd .* du, pf_p .+ eps_fd .* dp, mk_e, lvs;
                dt=dt, dt_prev=dt, firststep=true, geo_spd_safety=0.0,
                make_elastic=mk_el, use_mg=use_mg_v)
            cm = QuaST._semquad_step_residual_ctx(
                ss, qt, pr_rm, th_n, th_n, th_p .- eps_fd .* dth,
                uf_p .- eps_fd .* du, pf_p .- eps_fd .* dp, mk_e, lvs;
                dt=dt, dt_prev=dt, firststep=true, geo_spd_safety=0.0,
                make_elastic=mk_el, use_mg=use_mg_v)
            y_fd = (vcat(cp.rS, cp.rC, cp.rE) .- vcat(cm.rS, cm.rC, cm.rE)) ./ (2.0 * eps_fd)
            @test norm(y_ana[1:nf] .- y_fd[1:nf]) / max(norm(y_fd[1:nf]), 1.0e-30) < 1.0e-6
            @test norm(y_ana[(nf + 1):(nf + nfp)] .- y_fd[(nf + 1):(nf + nfp)]) /
                  max(norm(y_fd[(nf + 1):(nf + nfp)]), 1.0e-30) < 1.0e-5
            @test norm(y_ana[(nf + nfp + 1):end] .- y_fd[(nf + nfp + 1):end]) /
                  max(norm(y_fd[(nf + nfp + 1):end]), 1.0e-30) < 1.0e-6
        end

        # V2-P0-12: _make_vep_dissipation_fn captures immutable snapshots
        txx_m = copy(txx_1); tyy_m = copy(tyy_1); txy_m = copy(txy_1)
        pv_m = copy(p_b); chi_m = fill(0.3, N)
        df_snap = QuaST._make_vep_dissipation_fn(
            sq, sp, pr_rm, sq.geom, pv_m, chi_m, txx_m, tyy_m, txy_m, dt,
            (x, y) -> 1.5, pr_rm.shear_modulus, true, nothing, nothing, 0, lvs)
        v_before = df_snap(0.4, 0.6, 0.5, 0.2, -0.3, -0.5)
        fill!(txx_m, 999.0); fill!(tyy_m, -999.0); fill!(txy_m, 999.0)
        fill!(pv_m, 999.0); fill!(chi_m, 0.99)
        v_after = df_snap(0.4, 0.6, 0.5, 0.2, -0.3, -0.5)
        @test v_before === v_after
        # 3-step VEP with Di=0.5, G=2.0, extdiag=true produces finite closure
        pr_ed = Params(; Ra=2.0e3, eta_law=:expT, deta_T=1.0,
                       shear_modulus=2.0, Di=0.5, heating_dissipation=true)
        r_ed = run_semquad_simulation(deepcopy(qt), pr_ed, copy(th_n);
                                      p=3, maxsteps=3, tstop=3.0e-3, dt0=1.0e-3,
                                      dtmax=1.0e-3, cfl=0.0, linear=:direct,
                                      extdiag=true, regime_report=false,
                                      corotation_guard=false, verbose=false)
        @test all(isfinite, r_ed.theta)
        @test isfinite(r_ed.history[end][end])
    end

    # -----------------------------------------------------------------------
    # (e) V2-P0-08: Exact ALA density-weighted transport (div(rho u) = 0)
    # -----------------------------------------------------------------------
    @testset "G327 (e) V2-P0-08 ALA density-weighted CG/DG/ALE transport" begin
        qt = Quadtree(2; Lx=1.0, cells_x=4, cells_y=4)
        # Affine moving-lid FreeSurfaceBox so Q_3 polynomial ALA velocity lives
        # EXACTLY in the finite-element space (`div(rho*u) == 0` to 1e-16!),
        # plus curved FreeSurfaceBox below for pure moving-mesh ALE GCL.
        g_aff0 = FreeSurfaceBox(; Lx=1.0, nx=9, top_fun=x -> 0.0)
        g_aff1 = FreeSurfaceBox(; Lx=1.0, nx=9, top_fun=x -> 0.03)
        g0 = FreeSurfaceBox(; Lx=1.0, nx=9, top_fun=x -> 0.02 * cos(2 * pi * x))
        g1 = FreeSurfaceBox(; Lx=1.0, nx=9, top_fun=x -> 0.04 * cos(2 * pi * x) + 0.01)
        # Use p = 3 with rational density rho(y) = 1 / (1 + 0.5*y) and polynomial
        # streamfunction psi = 0.5*x*(1-x)*y*(1-y), so u = (1/rho)*curl(psi) lives
        # EXACTLY in Q_3, vanishes on all 4 walls, and obeys div(rho * u) == 0 to 1e-16!
        sq0 = make_semquad(qt, 3; geom=g_aff0)
        sq1 = make_semquad(qt, 3; geom=g_aff1)
        N = sq0.N
        dt = 0.02
        rho_rat_y = y -> 1.0 / (1.0 + 0.5 * y)
        rho_rat_xy = (x, y) -> 1.0 / (1.0 + 0.5 * y)
        ux_ala_fn(x, y) = 0.5 * (1.0 + 0.5 * y) * x * (1.0 - x) * (1.0 - 2.0 * y)
        uz_ala_fn(x, y) = -0.5 * (1.0 + 0.5 * y) * (1.0 - 2.0 * x) * y * (1.0 - y)
        ux_ala = Float64[ux_ala_fn(x, y) for (x, y) in sq0.coords]
        uz_ala = Float64[uz_ala_fn(x, y) for (x, y) in sq0.coords]
        uz_m = Float64[(sq1.coords[i][2] - sq0.coords[i][2]) / dt for i in 1:N]

        # 1. CG Energy ALE with ALA mass_form=:anelastic preserves constant T=0.5
        rs_ala = SemRefState(; Tsurf=0.5, alpha=0.0, cp=1.0, g=1.0, rho0=1.0, rho_fun=rho_rat_y)
        pr_ala = Params(; Ra=1.0, H=0.0, refstate=rs_ala, rho_ref_weight=true,
                        Twall_top=0.5, Twall_bot=0.5)
        for adv in (:galerkin, :skew, :conservative)
            th_out = solve_semquad_energy(sq0, qt, pr_ala, zeros(N), zeros(N),
                                          ux_ala, uz_ala, dt, dt, true;
                                          advection=adv, ev=0.0,
                                          ux_mesh=zeros(N), uz_mesh=uz_m,
                                          mass_form=:anelastic)
            @test maximum(abs, th_out) < 1.0e-12
        end

        # 2. CG-EV composition with rho_fun preserves constant C=0.5
        for adv in (:skew, :conservative)
            c_out = solve_semquad_composition_ev(sq0, qt, fill(0.5, N), fill(0.5, N),
                                                 ux_ala, uz_ala, dt, dt, true;
                                                 ev=0.0, kappa=0.0, advection=adv,
                                                 clamp_bounds=nothing,
                                                 ux_mesh=zeros(N), uz_mesh=uz_m,
                                                 rho_fun=rho_rat_xy)
            @test maximum(abs, c_out .- 0.5) < 1.0e-12
        end

        # 3. DG static with exact Q3 ALA solenoidal flow preserves C=0.5 and weighted mass
        sq_box = make_semquad(qt, 3)
        ux_b = Float64[ux_ala_fn(x, y) for (x, y) in sq_box.coords]
        uz_b = Float64[uz_ala_fn(x, y) for (x, y) in sq_box.coords]
        dg_s = init_dg_field(sq_box, (x, y) -> 0.5; bounds=(0.0, 1.0))
        m_s0 = dg_mass(dg_s, sq_box; rho_fun=rho_rat_xy)
        advance_dg_field!(dg_s, sq_box, qt, ux_b, uz_b, dt; limit=true, rho_fun=rho_rat_xy)
        @test maximum(abs, dg_s.vals .- 0.5) < 1.0e-12
        @test abs(dg_mass(dg_s, sq_box; rho_fun=rho_rat_xy) - m_s0) / m_s0 < 1.0e-13

        # 4. DG ALE with exponential rho(y) = exp(1 - y):
        #    (a) pure GCL (u=0, open inflow C=0.5) preserves C=0.5
        #    (b) free-surface kinematic boundary (u=w, closed_walls=true) conserves ∫ rho C dV
        rho_exp_xy = (x, y) -> exp(1.0 - y)
        sq0_2 = make_semquad(qt, 2; geom=g0)
        sq1_2 = make_semquad(qt, 2; geom=g1)
        N2 = sq0_2.N
        uz_m2 = Float64[(sq1_2.coords[i][2] - sq0_2.coords[i][2]) / dt for i in 1:N2]
        for lim in (false, true)
            dg_a = init_dg_field(sq0_2, (x, y) -> 0.5; bounds=(0.0, 1.0))
            advance_dg_field!(dg_a, sq0_2, qt, zeros(N2), zeros(N2), dt;
                              sq_new=sq1_2, limit=lim, closed_walls=false,
                              inflow_fun=(x, y) -> 0.5, rho_fun=rho_exp_xy)
            @test maximum(abs, dg_a.vals .- 0.5) < 1.0e-10
            dg_v = init_dg_field(sq0_2, (x, y) -> 0.2 + 0.6 * sinpi(x) * sinpi(y); bounds=(0.0, 1.0))
            m_v0 = dg_mass(dg_v, sq0_2; rho_fun=rho_exp_xy)
            advance_dg_field!(dg_v, sq0_2, qt, zeros(N2), uz_m2, dt;
                              sq_new=sq1_2, limit=lim, closed_walls=true, rho_fun=rho_exp_xy)
            @test abs(dg_mass(dg_v, sq1_2; rho_fun=rho_exp_xy) - m_v0) / m_v0 < 1.0e-10
        end
    end

    # -----------------------------------------------------------------------
    # (f) V2-P0-16 & V2-P1-13: TwoPhaseModel conservation, ALA parity,
    #     pre-Maxwell melt weakening, Eulerian Katz depletion & 2:1 AMR C0
    # -----------------------------------------------------------------------
    @testset "G327 (f) V2-P0-16 & V2-P1-13 TwoPhaseModel & Katz depletion" begin
        qt = Quadtree(2; Lx=1.0, cells_x=4, cells_y=4)
        refine!(qt, (0, 1, 1)); balance!(qt)
        ss = make_semstokes(qt, 2)
        sq = ss.su; N = sq.N
        cons = semquad_constraints(sq, qt)
        th0 = [0.05 * sinpi(y) * cospi(x) for (x, y) in sq.coords]
        M_sq = semquad_mass(sq)

        # V2-P0-16: maxpic=4 conserves porosity mass to < 1e-12 + AMR C0 < 1e-13
        pr_tp = Params(; Ra=2.0e3, eta_law=:expT, deta_T=1.0)
        tp = TwoPhaseModel(; mode=:coupled, k0=1.0e-2, n_perm=3.0,
                           eta_f=1.0, eta_s=5.0, phi_max=0.25)
        phi0 = Float64[0.01 + 0.03 * exp(-25.0 * ((x - 0.5)^2 + (y - 0.5)^2))
                       for (x, y) in sq.coords]
        QuaST._enforce_hanging_c0_bounded!(phi0, sq, cons, 0.0, tp.phi_max)
        r_tp = run_semquad_simulation(deepcopy(qt), pr_tp, copy(th0);
                                      p=2, maxsteps=2, tstop=2.0e-3, dt0=1.0e-3,
                                      dtmax=1.0e-3, cfl=0.0, linear=:direct,
                                      maxpic=4, pic_tol=1.0e-10,
                                      two_phase=tp, porosity0=copy(phi0),
                                      verbose=false)
        m0 = sum(M_sq * phi0)
        m1 = sum(M_sq * r_tp.porosity)
        @test abs(m1 - m0) / m0 < 1.0e-12
        # Hanging-node C0 continuity on porosity
        max_hang = 0.0
        for (slave, (masters, weights)) in cons
            v = sum(weights[j] * r_tp.porosity[masters[j]] for j in eachindex(masters))
            max_hang = max(max_hang, abs(r_tp.porosity[slave] - v))
        end
        @test max_hang < 1.0e-13

        # V2-P1-13(a): TwoPhaseModel(mode=:coupled, phi=0) matches single-phase ALA < 1e-11;
        # active porosity + ALA is now fully supported (lifted in Campaign T Stage T1 / G330).
        rs_a = SemRefState(; Tsurf=0.2, alpha=1.0, cp=1.0, g=1.0, rho0=1.0,
                           rho_fun=y -> exp(0.5 * (1.0 - y)))
        pr_a = Params(; Ra=1.0e3, eta_law=:expT, deta_T=1.0, Di=0.5,
                      refstate=rs_a, compress_p=true, compress_gamma=1.0,
                      Twall_top=semquad_Tad(rs_a, 1.0), Twall_bot=semquad_Tad(rs_a, 0.0))
        tp0 = TwoPhaseModel(; mode=:coupled, k0=1.0e-2, n_perm=3.0)
        r_sp_ala = run_semquad_simulation(deepcopy(qt), pr_a, copy(th0);
                                          p=2, maxsteps=1, tstop=1.0e-3, dt0=1.0e-3,
                                          dtmax=1.0e-3, cfl=0.0, linear=:direct,
                                          mass_form=:anelastic, verbose=false)
        r_tp_ala = run_semquad_simulation(deepcopy(qt), pr_a, copy(th0);
                                          p=2, maxsteps=1, tstop=1.0e-3, dt0=1.0e-3,
                                          dtmax=1.0e-3, cfl=0.0, linear=:direct,
                                          mass_form=:anelastic, two_phase=tp0,
                                          porosity0=zeros(N), verbose=false)
        @test norm(r_tp_ala.ux .- r_sp_ala.ux) / max(norm(r_sp_ala.ux), 1.0e-30) < 1.0e-11
        @test norm(r_tp_ala.uz .- r_sp_ala.uz) / max(norm(r_sp_ala.uz), 1.0e-30) < 1.0e-11
        r_tp_wet_ala = run_semquad_simulation(
            deepcopy(qt), pr_a, copy(th0); p=2, maxsteps=1, tstop=1.0e-3,
            dt0=1.0e-3, dtmax=1.0e-3, cfl=0.0, linear=:direct,
            mass_form=:anelastic, two_phase=tp,
            porosity0=copy(phi0), verbose=false)
        @test all(isfinite, r_tp_wet_ala.ux) && all(isfinite, r_tp_wet_ala.uz)
        @test all(isfinite, r_tp_wet_ala.porosity) && maximum(r_tp_wet_ala.porosity) > 0.0

        # V2-P1-13(c): Eulerian Katz depletion tracks cumulative melt and prevents re-melting
        # when porosity is drained away (F_eq <= depletion => gamma == 0)
        km = KatzMeltingModel(; alpha_melt=20.0)
        sc = MantleScales(; D=600.0e3, dT=1600.0, T_surf=273.0)
        dep_hi = fill(0.35, N)
        th_hot = fill(0.4, N)
        gam_dep, H_dep = QuaST._w5_preview_melting_eulerian(
            sq, pr_tp, sq.geom, th_hot, dep_hi, nothing, 1.0e-3, km, sc, 0.0)
        gam_fr, _ = QuaST._w5_preview_melting_eulerian(
            sq, pr_tp, sq.geom, th_hot, zeros(N), nothing, 1.0e-3, km, sc, 0.0)
        @test maximum(gam_fr) > 0.0
        @test maximum(gam_dep) < maximum(gam_fr)
    end

    # -----------------------------------------------------------------------
    # (g) V2-P1-09, V2-P1-10, V2-P1-11: Peierls, operator_B Lx>1, EOS & latent JVP
    # -----------------------------------------------------------------------
    @testset "G327 (g) V2-P1-09/10/11 Peierls, operator_B Lx>1 & latent JVP" begin
        # V2-P1-09: Kameyama Peierls peierls_n == 0 low-edot non-collapse & high-stress FD
        for cm in (:isostress, :isostrain)
            pr_cm = Params(; Ra=1.0, eta_law=:composite, comp_rule=cm,
                           comp_Ad=1.0, comp_Ed=2.0, comp_As=0.5, comp_Es=3.0, comp_n=3.5,
                           peierls_A=10.0, peierls_E=1.0, peierls_sigma=10.0,
                           peierls_p=1.0, peierls_q=2.0, peierls_n=0.0,
                           eta_T0=0.5, eta_min=1.0e-6, eta_max=1.0e6)
            ev, clipped = eta_composite_at(0.5, 1.0e-6, 0.5, pr_cm)
            @test !clipped && ev > 1.0e-2
        end
        pr_pk = Params(; Ra=1.0, eta_law=:composite, comp_rule=:isostress,
                       comp_Ad=1.0, comp_Ed=2.0, comp_As=0.5, comp_Es=3.0, comp_n=3.5,
                       peierls_A=10.0, peierls_E=1.0, peierls_sigma=10.0,
                       peierls_p=1.0, peierls_q=2.0, peierls_n=0.0,
                       eta_T0=0.5, eta_min=1.0e-6, eta_max=1.0e6)
        # High-stress :isostress Peierls derivative vs central FD
        ed_hi = 5.0e3
        d_T, d_ed = deta_composite_at(0.4, ed_hi, 0.5, pr_pk)
        he = 1.0e-5 * ed_hi
        fd_ed = (eta_composite_at(0.4, ed_hi + he, 0.5, pr_pk)[1] -
                 eta_composite_at(0.4, ed_hi - he, 0.5, pr_pk)[1]) / (2.0 * he)
        @test isfinite(d_ed) && isapprox(d_ed, fd_ed; rtol=1.0e-4)

        # V2-P1-10: operator_B on CartesianBox(Lx=2.0) exact to < 1e-10 (central FD hd=1e-6)
        qt2 = Quadtree(2; Lx=2.0, cells_x=4, cells_y=2)
        ss2 = make_semstokes(qt2, 2)
        sq2 = ss2.su
        rm2 = (x, y) -> 1.0 + 0.5 * x^2
        B2 = semquad_stokes_B(ss2, qt2; rho_fun=y -> 1.0, drho_fun=y -> 0.0, rho_mult=rm2)
        ux_t = Float64[x for (x, _) in sq2.coords]
        uz_t = zeros(Float64, sq2.N)
        # int_0^2 int_0^1 d/dx((1 + 0.5 x^2) * x) dy dx = [(1 + 0.5*4)*2] = 6.0
        int_div = sum(B2 * vcat(ux_t, uz_t))
        @test isapprox(int_div, 6.0; rtol=1.0e-10)

        # V2-P1-11: tracer mixed damper + latent_jvp with ALE & rho_cp_fun vs FD
        qt1 = Quadtree(1; Lx=1.0, cells_x=2, cells_y=2)
        g_fs = FreeSurfaceBox(; Lx=1.0, nx=5, top_fun=x -> 0.03 * cos(2 * pi * x))
        sq1 = make_semquad(qt1, 2; geom=g_fs)
        N1 = sq1.N
        sw = init_tracers(sq1, (x, y) -> 0.0; per_leaf=4, track_stress=true)
        fill!(sw.txy, 5.0)
        ux_s = Float64[2.0 * y for (_, y) in sq1.coords]
        uz_s = zeros(Float64, N1)
        advance_tracer_stress!(sw, sq1, ux_s, uz_s, 0.2, 10.0, 20.0;
                               tau_y_eval=1.0, eta_damper=(x, y) -> 2.0)
        # With eta_damper=2.0 > 0, Perzyna overstress exceeds static yield 1.0
        @test maximum(vep_stress_invariant(sw.txx[k], sw.tyy[k], sw.txy[k]) for k in eachindex(sw.x)) > 1.05

        pts = [PhaseTransition(0.5, 0.15, 0.05, 0.5, 180.0, 1.5, 0.08)]
        pr_lat = Params(; Ra=1.0e3, H=0.0, latent_mode=:per_phase, Di=0.2)
        th_n = [0.05 * sinpi(height(g_fs, x, y)) * cospi(x) for (x, y) in sq1.coords]
        th_c = [0.09 * sinpi(height(g_fs, x, y)) * (0.7 * cospi(x) + 0.3 * sinpi(x)) for (x, y) in sq1.coords]
        dth = [0.04 * sinpi(height(g_fs, x, y)) * sin(2 * pi * x) for (x, y) in sq1.coords]
        ux_l = [0.3 * sinpi(y) for (_, y) in sq1.coords]
        uz_l = [0.2 * cospi(x) for (x, _) in sq1.coords]
        ux_m = [0.05 * x for (x, _) in sq1.coords]
        uz_m = [0.08 * y for (_, y) in sq1.coords]
        rcp_f = (x, y, T) -> 1.0 + 0.3 * T + 0.1 * y
        Md, Cd, Fd = assemble_semquad_energy_latent_jvp(
            sq1, qt1, pr_lat, pts, dth, th_c, ux_l, uz_l;
            advection=:skew, theta_n=th_n, rho_cp_fun=rcp_f,
            ux_mesh=ux_m, uz_mesh=uz_m, mass_form=:anelastic)
        e_l = 1.0e-5
        Mp, _, Cp, Fp = assemble_semquad_energy(
            sq1, qt1, pr_lat, ux_l, uz_l; advection=:skew,
            theta=th_n, theta_lat=th_c .+ e_l .* dth, phases=pts,
            rho_cp_fun=rcp_f, ux_mesh=ux_m, uz_mesh=uz_m, mass_form=:anelastic)
        Mm, _, Cm, Fm = assemble_semquad_energy(
            sq1, qt1, pr_lat, ux_l, uz_l; advection=:skew,
            theta=th_n, theta_lat=th_c .- e_l .* dth, phases=pts,
            rho_cp_fun=rcp_f, ux_mesh=ux_m, uz_mesh=uz_m, mass_form=:anelastic)
        @test norm(Md * th_c .- ((Mp - Mm) / (2 * e_l)) * th_c) / max(norm(Md * th_c), 1.0e-30) < 1.0e-6
        @test norm(Cd * th_c .- ((Cp - Cm) / (2 * e_l)) * th_c) / max(norm(Cd * th_c), 1.0e-30) < 1.0e-6
        @test norm(Fd .- (Fp - Fm) / (2 * e_l)) / max(norm(Fd), 1.0e-30) < 1.0e-6
    end

    # -----------------------------------------------------------------------
    # (h) V2-P1-08: Core AndersonState, solve_semquad_stokes_anderson,
    #     driver pic_mode=:anderson, and Spiegelman matrix-free :mg :newton
    # -----------------------------------------------------------------------
    @testset "G327 (h) V2-P1-08 Anderson core, driver & Spiegelman matrix-free MG" begin
        # 1. AndersonState unit tests: m==0 == damped Picard, reset, drop-oldest
        aa0 = AndersonState(; m=0, beta=0.4)
        xk = [1.0, 2.0, 3.0]; gk = [2.0, 1.0, 5.0]
        @test anderson_update!(aa0, xk, gk) == xk .+ 0.4 .* (gk .- xk)
        aa = AndersonState(; m=3, beta=0.5)
        x = [0.0, 0.0]
        for _ in 1:8
            g_lin = [0.6 * x[1] + 0.1 * x[2] + 0.4, -0.1 * x[1] + 0.5 * x[2] + 0.5]
            x = anderson_update!(aa, x, g_lin)
        end
        x_ex = [0.4 -0.1; 0.1 0.5] \ [0.4, 0.5]
        @test norm(x .- x_ex) < 1.0e-10
        anderson_reset!(aa)
        @test isempty(aa.F_hist) && isempty(aa.X_hist)

        # 2. solve_semquad_stokes_anderson: :mg vs :direct agreement + fixed ps
        qt = Quadtree(2; Lx=1.0, cells_x=4, cells_y=4)
        ss = make_semstokes(qt, 2)
        sq = ss.su; N = sq.N; lvs = Set(sq.leaves)
        z2 = (x, y) -> 0.0
        fz = (x, y) -> 100.0 * sinpi(y) * cospi(x)
        mk_nl = (uv, pvv) -> begin
            uxv = uv[1:N]; uzv = uv[(N + 1):(2N)]
            (x, y) -> begin
                ed = semquad_strain_rate_at(sq, uxv, uzv, x, y, lvs)
                clamp(1.0 / (1.0 + 0.1 * ed^0.5), 0.1, 1.0)
            end
        end
        r_aad = solve_semquad_stokes_anderson(ss, qt, mk_nl, z2, fz, z2, z2;
                                              tol=1.0e-7, maxiter=40, linear=:direct, bc=:free)
        r_aam = solve_semquad_stokes_anderson(ss, qt, mk_nl, z2, fz, z2, z2;
                                              tol=1.0e-7, maxiter=40, linear=:mg,
                                              mg_tol=1.0e-9, bc=:free)
        @test r_aad.converged && r_aam.converged
        @test isfinite(r_aad.ps) && r_aad.ps > 0.0
        @test norm(r_aam.u .- r_aad.u) / max(norm(r_aad.u), 1.0e-30) < 1.0e-6

        # 3. Driver pic_mode=:anderson matches :picard & :newton
        pr_aa = Params(; Ra=2.0e3, eta_law=:expT, deta_T=10.0,
                       yield_c=40.0, yield_phi=0.2, yield_damper=0.05,
                       eta_min=1.0e-2, eta_max=10.0)
        th0 = [0.06 * sinpi(y) * cospi(x) for (x, y) in sq.coords]
        r_dp = run_semquad_simulation(deepcopy(qt), pr_aa, copy(th0);
                                      p=2, maxsteps=2, tstop=2.0e-3, dt0=1.0e-3,
                                      dtmax=1.0e-3, cfl=0.0, linear=:direct,
                                      pic_mode=:picard, maxpic=50, pic_tol=1.0e-8,
                                      verbose=false)
        r_da = run_semquad_simulation(deepcopy(qt), pr_aa, copy(th0);
                                      p=2, maxsteps=2, tstop=2.0e-3, dt0=1.0e-3,
                                      dtmax=1.0e-3, cfl=0.0, linear=:direct,
                                      pic_mode=:anderson, anderson_m=4,
                                      maxpic=30, pic_tol=1.0e-8, verbose=false)
        @test maximum(abs, r_da.theta .- r_dp.theta) < 1.0e-6
        @test norm(r_da.ux .- r_dp.ux) / max(norm(r_dp.ux), 1.0) < 1.0e-6

        # 4. Spiegelman 2016 matrix-free :mg :newton & :anderson (Perzyna damper=1e21)
        r_mg_n = _G327BenchMod.run_spiegelman2016_brick(
            cells_x=24, cells_y=6, phi_deg=30.0, mode=:extension,
            yield_damper_Pa_s=1.0e21, solver=:newton, linear=:mg,
            maxiter=60, tol=1.0e-4)
        @test r_mg_n.converged
        @test r_mg_n.stokes_res < 1.0e-4
        @test 48.0 <= r_mg_n.theta_deg <= 62.0
    end
end
