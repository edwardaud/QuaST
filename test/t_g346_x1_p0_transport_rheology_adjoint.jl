# Campaign X, Stage X1: P0 Transport Boundary Flux, Latent Base Advection,
# Adjoint VEP eta_ref & Rheology Guards, Peierls/FGMRES Regressions, Indicator UB,
# VEP NaN/Inf Cutoff, and Energy EV=0 Guard (G346)

using Test
using LinearAlgebra
using Printf
using QuaST

@testset "G346 Campaign X Stage X1: P0 Hemostasis & Campaign W Regression Closure" begin

    # =========================================================================
    # (a) V5-P0-01: Open-boundary surface flux across all 5 non-ALE CG solvers
    #     + open-wall discrete adjoint dot-product parity (<Jv, w> == <v, J'w>)
    # =========================================================================
    @testset "G346 (a) V5-P0-01 Open-boundary CG transport & adjoint parity" begin
        qt = Quadtree(0; Lx=1.0, cells_x=2, cells_y=2)
        sq = make_semquad(qt, 2)
        N = sq.N
        ux = ones(Float64, N)
        uz = zeros(Float64, N)
        dt = 0.05

        pr_zero_base = Params(; Ra=1.0, H=0.0, Twall_top=0.0, Twall_bot=0.0,
                              top_thermal=:flux, bot_thermal=:flux, side_thermal=:insulating)
        # Constant total temperature T = 0.5 => theta = 0.5 - Tbar(y) satisfies dT/dn = 0
        # on all four walls AND u.grad(theta) = 0 for horizontal flow u = (1, 0)!
        th_const = [0.5 - semquad_base_T(pr_zero_base, y) for (x, y) in sq.coords]
        for adv in (:galerkin, :skew, :conservative)
            # 1. Energy
            th1 = solve_semquad_energy(sq, qt, pr_zero_base, th_const, th_const,
                                       ux, uz, dt, dt, true; advection=adv)
            @test maximum(abs.(th1 .- th_const)) < 1.0e-13

            # 2. Composition EV
            c0 = ones(Float64, N)
            c1 = solve_semquad_composition_ev(sq, qt, c0, c0, ux, uz, dt, dt, true;
                                              advection=adv, ev=0.0, kappa=0.0)
            @test maximum(abs.(c1 .- 1.0)) < 1.0e-13

            # 3. Maxwell stress advection
            tx0 = ones(Float64, N); ty0 = fill(-1.0, N); txy0 = fill(0.25, N)
            tx1, ty1, txy1 = solve_semquad_maxwell_advect(
                sq, qt, tx0, ty0, txy0, ux, uz, dt;
                txx_nm1=tx0, tyy_nm1=ty0, txy_nm1=txy0, dt_prev=dt, firststep=true,
                advection=adv, kappa=0.0, scheme=:cn)
            @test maximum(abs.(tx1 .- 1.0)) < 1.0e-13
            @test maximum(abs.(ty1 .+ 1.0)) < 1.0e-13
            @test maximum(abs.(txy1 .- 0.25)) < 1.0e-13

            # 4. Grain-size transport (:cn, :be, :bdf2)
            pr_g = Params(; Ra=1.0, grain_k=0.0, grain_recryst=0.0,
                          grain_min=1.0e-4, grain_max=10.0)
            d0 = fill(2.0, N)
            for gsch in (:cn, :be, :bdf2)
                d1 = solve_semquad_grain_size(sq, qt, pr_g, d0, d0, zeros(N),
                                              ux, uz, dt, dt, true;
                                              advection=adv, kappa=0.0,
                                              adv_scheme=gsch, ev=0.0)
                @test maximum(abs.(d1 .- 2.0)) < 1.0e-13
            end

            # 5. Weakening transport
            pr_w = Params(; Ra=1.0, yield_c=1.0e6, eta_min=1.0e-3,
                          weak_f=0.5, weak_eps_ref=1.0, weak_heal_time=Inf)
            ss_w = make_semstokes(qt, 2)
            chi0 = fill(0.5, N)
            chi1 = solve_semquad_weakening(sq, ss_w.sp, qt, pr_w, chi0, chi0,
                                           zeros(N), ux, uz, zeros(ss_w.sp.N),
                                           dt, dt, true; advection=adv)
            @test maximum(abs.(chi1 .- 0.5)) < 1.0e-13
        end

        # Mapped PolarAnnulus wedge with divergence-free open flow u = (1, 0):
        # verify both small error on coarse 2x2 curved arc (trig GL quadrature O(h^6))
        # and rapid spectral drop under 1 refinement!
        g_pa = PolarAnnulus(1.0, 2.0, pi / 3; seam=:wall)
        qt_pa_f = Quadtree(0; Lx=1.0, cells_x=4, cells_y=4)
        sq_pa = make_semquad(qt, 2; geom=g_pa)
        sq_pa_f = make_semquad(qt_pa_f, 2; geom=g_pa)
        ux_pa = ones(Float64, sq_pa.N); uz_pa = zeros(Float64, sq_pa.N)
        ux_pa_f = ones(Float64, sq_pa_f.N); uz_pa_f = zeros(Float64, sq_pa_f.N)
        for adv in (:skew, :conservative)
            c1_pa = solve_semquad_composition_ev(sq_pa, qt, ones(sq_pa.N), ones(sq_pa.N),
                                                 ux_pa, uz_pa, 0.02, 0.02, true;
                                                 advection=adv, ev=0.0, kappa=0.0)
            c1_pa_f = solve_semquad_composition_ev(sq_pa_f, qt_pa_f, ones(sq_pa_f.N), ones(sq_pa_f.N),
                                                   ux_pa_f, uz_pa_f, 0.02, 0.02, true;
                                                   advection=adv, ev=0.0, kappa=0.0)
            e_c = maximum(abs.(c1_pa .- 1.0))
            e_f = maximum(abs.(c1_pa_f .- 1.0))
            @test e_c < 1.0e-8
            @test e_f < 1.0e-11 && e_f < 0.05 * e_c
        end

        # AxisymmetricShell with divergence-free vertical open flow u = (0, 1) (div(R u) = 0)
        g_ax = AxisymmetricShell(1.0, 2.0; phi_min=-pi / 3, phi_max=pi / 3)
        sq_ax = make_semquad(qt, 2; geom=g_ax)
        ux_ax = zeros(Float64, sq_ax.N); uz_ax = ones(Float64, sq_ax.N)
        for adv in (:skew, :conservative)
            c1_ax = solve_semquad_composition_ev(sq_ax, qt, ones(sq_ax.N), ones(sq_ax.N),
                                                 ux_ax, uz_ax, 0.02, 0.02, true;
                                                 advection=adv, ev=0.0, kappa=0.0)
            @test maximum(abs.(c1_ax .- 1.0)) < 1.0e-5
        end

        # Open-wall discrete adjoint dot-product identity <J v, w> == <v, J' w>
        # under :skew and :conservative with implicit latent heat + 4-block weakening!
        qt_a = Quadtree(0; Lx=1.0, cells_x=2, cells_y=2)
        ss_a = make_semstokes(qt_a, 2)
        sq_a = ss_a.su; Na = sq_a.N; Npa = ss_a.sp.N; lvs_a = Set(qt_a.leaves)
        pt_a = PhaseTransition(0.5, 0.1, -0.5, 0.5, 0.08, 0.1)
        pr_a = Params(; Ra=1.0e3, eta_law=:expT, deta_T=2.0,
                      wall_bc=(:free, :open, :free, :rigid),
                      latent_L=0.25, yield_c=0.5, yield_phi=0.1, eta_min=1.0e-3,
                      weak_f=0.5, weak_eps_ref=1.0, weak_mode=:rate)
        mk_a = (th, uf, pf=nothing, ch=nothing) -> begin
            th_at = (x, y) -> QuaST._semquad_eval_at(sq_a, th, x, y, lvs_a)
            ef = (x, y) -> eta_at(semquad_base_T(pr_a, y) + th_at(x, y), y, pr_a)[1]
            dT = (x, y) -> deta_dT_at(semquad_base_T(pr_a, y) + th_at(x, y), y, pr_a)
            (ef, dT, nothing)
        end
        th_a = [0.08 * sinpi(y) * cospi(x) + 0.02 * sinpi(2y) for (x, y) in sq_a.coords]
        for (i, (x, y)) in enumerate(sq_a.coords)
            (y <= 1.0e-12 || y >= 1.0 - 1.0e-12) && (th_a[i] = 0.0)
        end
        uf_a = vcat([0.4 + 0.1 * sinpi(y) for (x, y) in sq_a.coords],
                    [0.2 * sinpi(y) * cospi(x) for (x, y) in sq_a.coords])
        pf_a = [0.1 * cospi(x) for (x, y) in ss_a.sp.coords]
        ch_a = [0.3 + 0.1 * cospi(x) * sinpi(y) for (x, y) in sq_a.coords]
        Mv_a = semquad_mass(sq_a)
        for adv in (:skew, :conservative)
            ctx = QuaST._semquad_step_residual_ctx(
                ss_a, qt_a, pr_a, th_a, th_a, th_a, uf_a, pf_a, mk_a, lvs_a;
                dt=0.01, dt_prev=0.01, firststep=true, advection=adv,
                phases=[pt_a], latent_scheme=:implicit,
                chi=ch_a, chi_n=ch_a, chi_nm1=ch_a)
            ntot = ctx.nf + ctx.nfp + ctx.nt + ctx.nw
            v = [sin(1.7 * i + 0.3) for i in 1:ntot]
            w = [cos(2.3 * i - 0.5) for i in 1:ntot]
            Jv = QuaST.semquad_step_jvp(ctx, th_a, uf_a, v, Mv_a;
                                        N=Na, sq=sq_a, q=ss_a.q, pr=pr_a, advection=adv)
            Jtw = QuaST.semquad_adjoint_jtvp(ctx, th_a, uf_a, w, Mv_a;
                                             N=Na, sq=sq_a, q=ss_a.q, pr=pr_a)
            dot_err = abs(dot(Jv, w) - dot(v, Jtw)) / max(abs(dot(Jv, w)), 1.0e-12)
            @test dot_err < 1.0e-12

            # Workspace JTVP must agree to machine precision AND stay low-allocation
            ws = QuaST._build_adjoint_workspace(ctx, ss_a, pr_a, th_a, uf_a, nothing, nothing, 1)
            applyKt = (dst, xv) -> mul!(dst, transpose(ctx.sys.Kred), xv)
            Mv_ph_a = QuaST._semquad_step_phase_tangent_mass(sq_a, qt_a, pr_a, ctx.phases, th_a)
            Jtw_ws = copy(QuaST._semquad_adjoint_jtvp_ws!(ws, ctx, th_a, uf_a, w, Mv_a;
                                                          N=Na, sq=sq_a, q=ss_a.q, pr=pr_a,
                                                          applyKtan_T=applyKt,
                                                          Mv_phase=Mv_ph_a))
            @test norm(Jtw_ws - Jtw) / max(norm(Jtw), 1.0e-12) < 1.0e-13
        end
    end

    # =========================================================================
    # (b) V5-P0-02: Static energy latent heat (1 + lat_cp) on base-state advection
    # =========================================================================
    @testset "G346 (b) V5-P0-02 Latent heat (1 + lat_cp) base advection & adjoints" begin
        qt = Quadtree(1; Lx=1.0, cells_x=2, cells_y=2)
        pt = PhaseTransition(0.5, 0.1, -0.5, 0.5, 0.05, 0.1)
        pr = Params(; Ra=1.0, H=0.0, latent_L=0.2, bc=:free)
        xs = collect(range(0.0, 1.0; length=9))
        g_fs = FreeSurfaceBox(1.0, xs, zeros(length(xs)))
        sq_b = make_semquad(qt, 2)
        sq_m = make_semquad(qt, 2; geom=g_fs)

        # Constant total T = 0.5 -> theta_0 = 0.5 - Tbar(y)
        th_b = [0.5 - semquad_base_T(pr, y) for (x, y) in sq_b.coords]
        th_m = [0.5 - semquad_base_T(pr, g_fs, x, y) for (x, y) in sq_m.coords]
        ux = zeros(Float64, sq_b.N)
        uz = fill(0.5, sq_b.N)
        dt = 0.01

        T_box_1m = solve_semquad_energy(sq_b, qt, pr, th_b, th_b, ux, uz, dt, dt, true;
                                        phases=[pt])
        T_map_1m = solve_semquad_energy(sq_m, qt, pr, th_m, th_m, ux, uz, dt, dt, true;
                                        phases=[pt])
        T_map_2m = solve_semquad_energy(sq_m, qt, pr, th_m, th_m, ux, uz, dt, dt, true;
                                        phases=[pt], sq_next=sq_m)
        # Single-mesh box, single-mesh mapped, and identical-mesh two-mesh ALE must match!
        @test maximum(abs.(T_map_1m .- T_map_2m)) < 1.0e-12
        @test maximum(abs.(T_box_1m .- T_map_1m)) < 1.0e-12

        # Latent JVP FD parity on box and mapped (with open-wall :conservative)
        dth = [0.05 * sinpi(y) * cospi(x) for (x, y) in sq_b.coords]
        eps_fd = 1.0e-6
        for (sq_u, th_u) in ((sq_b, th_b), (sq_m, th_m))
            ux_o = fill(0.3, sq_u.N); uz_o = fill(0.5, sq_u.N)
            Md, Cd, Fd = QuaST.assemble_semquad_energy_latent_jvp(
                sq_u, qt, pr, [pt], dth, th_u, ux_o, uz_o; advection=:conservative)
            Mp, _, Cp, Fp = assemble_semquad_energy(sq_u, qt, pr, ux_o, uz_o;
                advection=:conservative, theta=th_u, theta_lat=th_u .+ eps_fd .* dth, phases=[pt])
            Mm, _, Cm, Fm = assemble_semquad_energy(sq_u, qt, pr, ux_o, uz_o;
                advection=:conservative, theta=th_u, theta_lat=th_u .- eps_fd .* dth, phases=[pt])
            @test norm(Md * th_u - ((Mp - Mm) * th_u) / (2 * eps_fd)) < 1.0e-8
            @test norm(Cd * th_u - ((Cp - Cm) * th_u) / (2 * eps_fd)) < 1.0e-8
            @test norm(Fd - (Fp - Fm) / (2 * eps_fd)) < 1.0e-8
        end

        # Transient adjoint Taylor 2nd-order check for both :implicit and :lagged latent modes
        qt_l = Quadtree(0; Lx=1.0, cells_x=3, cells_y=3)
        ss_l = make_semstokes(qt_l, 2)
        sq_l = ss_l.su; Nl = sq_l.N; Npl = ss_l.sp.N; lvs_l = Set(qt_l.leaves)
        Ml = semquad_mass(sq_l)
        pr_l = Params(; Ra=1.5e3, eta_law=:expT, deta_T=2.0, bc=:free, latent_L=0.25)
        mk_l = (th, uf, pf=nothing, ch=nothing) -> begin
            th_at = (x, y) -> QuaST._semquad_eval_at(sq_l, th, x, y, lvs_l)
            ((x, y) -> eta_at(semquad_base_T(pr_l, y) + th_at(x, y), y, pr_l)[1],
             (x, y) -> deta_dT_at(semquad_base_T(pr_l, y) + th_at(x, y), y, pr_l),
             nothing)
        end
        th0_l = [0.08 * sinpi(y) * cospi(x) for (x, y) in sq_l.coords]
        dir_l = [0.04 * sinpi(y) * cospi(2x) for (x, y) in sq_l.coords]
        for (i, (x, y)) in enumerate(sq_l.coords)
            (y <= 1.0e-12 || y >= 1.0 - 1.0e-12) && (th0_l[i] = 0.0; dir_l[i] = 0.0)
        end
        dts_l = [0.005, 0.005]
        for lsch in (:implicit, :lagged)
            function fwd_l(t0v)
                tnm1 = copy(t0v); tn = copy(t0v)
                uxv = zeros(Nl); uzv = zeros(Nl); pvv = zeros(Npl)
                tr = Any[]
                for (k, dtk) in enumerate(dts_l)
                    r = semquad_step_newton(ss_l, qt_l, pr_l, tnm1, tn, uxv, uzv, pvv, mk_l;
                                            dt=dtk, dt_prev=dtk, firststep=(k == 1),
                                            phases=[pt], latent_scheme=lsch,
                                            tol=1.0e-12, maxit=25, linear=:direct)
                    @assert r.converged
                    push!(tr, (theta=r.theta, ux=r.ux, uz=r.uz, pv=r.pv, dt=dtk))
                    tnm1 = tn; tn = r.theta; uxv = r.ux; uzv = r.uz; pvv = r.pv
                end
                return tr
            end
            tr0 = fwd_l(th0_l); sf = tr0[end]
            adj = solve_semquad_adjoint_transient(
                ss_l, qt_l, pr_l, th0_l, tr0, mk_l,
                [zeros(2Nl), zeros(2Nl)], [zeros(Npl), zeros(Npl)],
                [zeros(Nl), Ml * sf.theta];
                phases=[pt], latent_scheme=lsch, linear=:direct, tol=1.0e-12)
            g_dot = dot(adj.grad_theta0, dir_l)
            fobj(e) = (s = fwd_l(th0_l .+ e .* dir_l)[end]; 0.5 * dot(s.theta, Ml * s.theta))
            g_fd = (fobj(1.0e-5) - fobj(-1.0e-5)) / 2.0e-5
            @test abs(g_dot - g_fd) / max(abs(g_fd), 1.0e-12) < 1.0e-7
        end
    end

    # =========================================================================
    # (c) V5-P0-03: semquad_maxwell_vep_step_factories eta_ref != 1 parity & AD
    # =========================================================================
    @testset "G346 (c) V5-P0-03 Maxwell/VEP adjoint factories with eta_ref != 1" begin
        qt = Quadtree(0; Lx=1.0, cells_x=3, cells_y=3)
        ss = make_semstokes(qt, 2; pressure=:discontinuous)
        sq = ss.su; sp = ss.sp; N = sq.N; Np = sp.N; lvs = Set(qt.leaves)
        M = semquad_mass(sq)
        pr_ref10 = Params(; Ra=2.0e3, eta_law=:expT, deta_T=2.0, eta_ref=10.0,
                          eta_min=0.05, eta_max=50.0, shear_modulus=60.0,
                          maxwell_vep=:return_mapping, maxwell_corot_load=true,
                          maxwell_corotation=:linear,
                          yield_c=2.5, yield_phi=0.2, yield_damper=0.5,
                          weak_f=0.5, weak_eps_ref=2.0, weak_mode=:rate,
                          Di=0.1, heating_dissipation=true, heating_adiabatic=false)
        th = [0.08 * sinpi(y) * cospi(x) for (x, y) in sq.coords]
        ux = [0.3 * sinpi(x) * cospi(y) for (x, y) in sq.coords]
        uz = [-0.3 * cospi(x) * sinpi(y) for (x, y) in sq.coords]
        uf = vcat(ux, uz)
        pv = [0.4 * (1.0 - y) for (x, y) in sp.coords]
        ch = [0.35 + 0.1 * sinpi(y) for (x, y) in sq.coords]
        tx0 = [0.2 * sinpi(x) * sinpi(y) for (x, y) in sq.coords]
        ty0 = -copy(tx0)
        tz0 = [0.15 * cospi(x) * sinpi(y) for (x, y) in sq.coords]
        mk_mat = (thv, ufv, pfv=nothing, chv=nothing) -> begin
            th_at = (x, y) -> QuaST._semquad_eval_at(sq, thv, x, y, lvs)
            inv_r = 1.0 / pr_ref10.eta_ref
            ef = (x, y) -> eta_at(semquad_base_T(pr_ref10, y) + th_at(x, y), y, pr_ref10)[1] * inv_r
            dT = (x, y) -> deta_dT_at(semquad_base_T(pr_ref10, y) + th_at(x, y), y, pr_ref10) * inv_r
            (ef, dT, nothing)
        end
        mv10 = QuaST.semquad_maxwell_vep_step_factories(ss, qt, pr_ref10, tx0, ty0, tz0, 0.004, mk_mat; leaves=lvs)
        ef_adj = mv10.make_eta_eff(th, uf, pv, ch)[1]
        # Compare directly against driver `_vep_yield_at` + `_vep_eta_bounds`
        elo, ehi = QuaST._vep_eta_bounds(pr_ref10, nothing)
        ef_m = mk_mat(th, uf, pv, ch)[1]
        for (xp, yp) in ((0.25, 0.25), (0.5, 0.5), (0.75, 0.75))
            eh_xx, eh_yy, eh_xy, wxy, _ = QuaST._semquad_ehat_spin_at(sq, ux, uz, xp, yp, lvs)
            rxx, ryy, rxy = maxwell_stress_corotate(
                QuaST._semquad_eval_at(sq, tx0, xp, yp, lvs),
                QuaST._semquad_eval_at(sq, ty0, xp, yp, lvs),
                QuaST._semquad_eval_at(sq, tz0, xp, yp, lvs), wxy, 0.004)
            pq = QuaST._semquad_eval_at(sp, pv, xp, yp, Set(sp.leaves))
            cv = QuaST._semquad_eval_at(sq, ch, xp, yp, lvs)
            ty_d, dm_d = QuaST._vep_yield_at(pr_ref10, nothing, sq, nothing, 0, lvs, xp, yp, yp, pq, cv)
            rm_d = vep_return_map(eh_xx, eh_yy, eh_xy, rxx, ryy, rxy,
                                  ef_m(xp, yp), pr_ref10.shear_modulus, 0.004, ty_d;
                                  eta_damper=dm_d, eta_min=elo, eta_max=ehi)
            @test abs(ef_adj(xp, yp) - rm_d.eta_vep) <= 1.0e-14 * max(abs(rm_d.eta_vep), 1.0)
        end

        # Full transient adjoint Taylor FD check for VEP return_mapping with eta_ref = 5.0
        pr5 = Params(; Ra=2.0e3, H=1.5, eta_law=:expT, deta_T=2.0, eta_ref=5.0,
                     eta_min=0.05, eta_max=50.0, shear_modulus=60.0,
                     maxwell_vep=:return_mapping, maxwell_corot_load=true,
                     maxwell_corotation=:linear,
                     yield_c=1.5, yield_phi=0.25, yield_damper=0.5,
                     weak_f=0.5, weak_eps_ref=2.0, weak_mode=:rate,
                     Di=0.1, heating_dissipation=true, heating_adiabatic=false)
        mk5 = p_in -> begin
            inv_r = 1.0 / p_in.eta_ref
            (thv, ufv, pfv=nothing, chv=nothing) -> begin
                th_at = (x, y) -> QuaST._semquad_eval_at(sq, thv, x, y, lvs)
                ((x, y) -> eta_at(semquad_base_T(p_in, y) + th_at(x, y), y, p_in)[1] * inv_r,
                 (x, y) -> deta_dT_at(semquad_base_T(p_in, y) + th_at(x, y), y, p_in) * inv_r,
                 nothing)
            end
        end
        th0 = [0.08 * sinpi(y) * cospi(x) for (x, y) in sq.coords]
        dir_th = [0.04 * sinpi(y) * cospi(2x) for (x, y) in sq.coords]
        for (i, (x, y)) in enumerate(sq.coords)
            (y <= 1.0e-12 || y >= 1.0 - 1.0e-12) && (th0[i] = 0.0; dir_th[i] = 0.0)
        end
        dts5 = [0.004, 0.004]
        function fwd5(p_in, t0v)
            tnm1 = copy(t0v); tn = copy(t0v)
            cnm1 = copy(ch); cn = copy(ch)
            txn = copy(tx0); tyn = copy(ty0); tzn = copy(tz0)
            uxv = zeros(N); uzv = zeros(N); pvv = zeros(Np)
            mk_c = mk5(p_in)
            tr = Any[]
            for (k, dtk) in enumerate(dts5)
                mv = QuaST.semquad_maxwell_vep_step_factories(ss, qt, p_in, txn, tyn, tzn, dtk, mk_c; leaves=lvs)
                r = semquad_step_newton(ss, qt, p_in, tnm1, tn, uxv, uzv, pvv, mv.make_eta_eff;
                                        dt=dtk, dt_prev=dtk, firststep=(k == 1),
                                        chi=cn, chi_n=cn, chi_nm1=cnm1,
                                        make_elastic=mv.make_elastic,
                                        make_dissipation=mv.make_dissipation,
                                        tol=1.0e-12, maxit=25, linear=:direct)
                @assert r.converged
                tx1, ty1, tz1 = mv.advance_stress(r.theta, r.ux, r.uz, r.pv, r.chi)
                push!(tr, (theta=r.theta, ux=r.ux, uz=r.uz, pv=r.pv, dt=dtk,
                           chi=r.chi, txx=tx1, tyy=ty1, txy=tz1))
                tnm1 = tn; tn = r.theta; cnm1 = cn; cn = r.chi
                txn = tx1; tyn = ty1; tzn = tz1; uxv = r.ux; uzv = r.uz; pvv = r.pv
            end
            return tr
        end
        tr5 = fwd5(pr5, th0); sf5 = tr5[end]
        z2N = zeros(2N); zP = zeros(Np); zN = zeros(N)
        adj5 = solve_semquad_adjoint_transient(
            ss, qt, pr5, th0, tr5, mk5(pr5),
            [z2N, z2N], [zP, zP], [zN, M * sf5.theta];
            chi0=ch, dPhi_dchi_list=[zN, M * sf5.chi],
            txx0=tx0, tyy0=ty0, txy0=tz0,
            dPhi_dtau_list=[nothing, (M * sf5.txx, M * sf5.tyy, M * sf5.txy)],
            linear=:direct, tol=1.0e-12)
        obj5(p_in, t0v) = begin
            s = fwd5(p_in, t0v)[end]
            0.5 * (dot(s.theta, M * s.theta) + dot(s.chi, M * s.chi) +
                   dot(s.txx, M * s.txx) + dot(s.tyy, M * s.tyy) + dot(s.txy, M * s.txy))
        end
        g_th_fd = (obj5(pr5, th0 .+ 1.0e-5 .* dir_th) - obj5(pr5, th0 .- 1.0e-5 .* dir_th)) / 2.0e-5
        @test abs(dot(adj5.grad_theta0, dir_th) - g_th_fd) / max(abs(g_th_fd), 1.0e-12) < 1.0e-7
        gH5 = semquad_sensitivity_gradient(ss, qt, pr5, tr5, adj5.adjoints, mk5(pr5), :H;
                                           theta0=th0, chi0=ch, txx0=tx0, tyy0=ty0, txy0=tz0)
        gH5_fd = (obj5(QuaST._copy_params(pr5; H=pr5.H + 1.0e-4), th0) -
                  obj5(QuaST._copy_params(pr5; H=pr5.H - 1.0e-4), th0)) / 2.0e-4
        @test abs(gH5 - gH5_fd) / max(abs(gH5_fd), 1.0e-12) < 1.0e-6
    end

    # =========================================================================
    # (d) V5-P0-04: Reject silent zero deta/dT for :composite / :tosi
    # =========================================================================
    @testset "G346 (d) V5-P0-04 Reject silent zero deta/dT on :composite / :tosi" begin
        qt = Quadtree(0; Lx=1.0, cells_x=2, cells_y=2)
        ss = make_semstokes(qt, 2); sq = ss.su
        pr_c = Params(; Ra=500.0, H=2.0, eta_law=:composite, eta_T0=0.5,
                      comp_Ad=1.0, comp_Ed=2.0, comp_As=0.5, comp_Es=2.0, comp_n=1.0)
        pr_t = Params(; Ra=500.0, H=2.0, eta_law=:tosi,
                      tosi=TosiLaw(; etaT=1e2, etaZ=2.0, sigma_y=1e6))
        for pr_x in (pr_c, pr_t)
            @test_throws ArgumentError QuaST._semquad_default_deta_T(sq.geom, pr_x, 0.5, 0.5, 0.5, 0.1)
            @test_throws ArgumentError QuaST._validate_adjoint_deta_T(pr_x, nothing)
            mk_no_dT = (th, uf, pf=nothing, ch=nothing) -> ((x, y) -> 1.0, nothing, nothing)
            @test_throws ArgumentError QuaST._semquad_step_residual_ctx(
                ss, qt, pr_x, zeros(sq.N), zeros(sq.N), zeros(sq.N),
                zeros(2 * sq.N), zeros(ss.sp.N), mk_no_dT, Set(qt.leaves);
                dt=0.01, dt_prev=0.01, firststep=true)
            @test_throws ArgumentError QuaST._semquad_adj_eta_dH(
                sq, ss.q, pr_x, QuaST._copy_params(pr_x; H=pr_x.H + 1e-4),
                QuaST._copy_params(pr_x; H=pr_x.H - 1e-4), 1e-4,
                zeros(2 * sq.N), zeros(2 * sq.N), zeros(2 * sq.N), zeros(sq.N),
                nothing; theta=zeros(sq.N))
        end
    end

    # =========================================================================
    # (e) V5-P0-05: Peierls n=0 near ed_max DomainError & small-delta derivative
    # =========================================================================
    @testset "G346 (e) V5-P0-05 Peierls near-ed_max inverse & small-delta alpha" begin
        # 1. Exact failing case from Round 5 + sweep over AP & q_over_T
        for AP in (1.0, 3.7, 13.3, 1.0e5), qT in (1.0e-12, 1.0e-6, 0.3, 2.5, 40.0)
            pr_p = Params(; Ra=1.0, eta_law=:composite, eta_T0=1.0,
                          peierls_A=AP, peierls_E=qT, peierls_V=0.0,
                          peierls_sigma=10.0, peierls_p=1.0, peierls_q=2.0, peierls_n=0.0)
            ed_max = AP * (-expm1(-qT))
            for k in (1, 2, 3, 10)
                ed = prevfloat(ed_max, k)
                ed > 0.0 || continue
                tau, eta, alp, qeff = QuaST._peierls_solve_tau(0.0, ed, 1.0, pr_p)
                @test isfinite(tau) && tau > 0.0 && tau <= pr_p.peierls_sigma
                @test isfinite(eta) && eta > 0.0
                @test !isnan(alp) && !isnan(qeff)
            end
        end

        # 2. Small-delta (tiny peierls_E = 1e-13) analytical derivative vs centered FD
        pr_sd = Params(; Ra=1.0, eta_law=:composite, eta_T0=1.0,
                       peierls_A=1.0, peierls_E=1.0e-13, peierls_V=0.0,
                       peierls_sigma=10.0, peierls_p=1.0, peierls_q=2.0, peierls_n=0.0)
        for r in (0.05, 0.5, 0.9)
            tau = pr_sd.peierls_sigma * r
            ed = peierls_strain_rate(tau, 0.0, 1.0, pr_sd)
            _, _, alp_code, qeff_code = QuaST._peierls_solve_tau(0.0, ed, 1.0, pr_sd)
            eps_r = 1.0e-6 * r
            ed_p = peierls_strain_rate(pr_sd.peierls_sigma * (r + eps_r), 0.0, 1.0, pr_sd)
            ed_m = peierls_strain_rate(pr_sd.peierls_sigma * (r - eps_r), 0.0, 1.0, pr_sd)
            alp_fd = (log(ed_p) - log(ed_m)) / (log(r + eps_r) - log(r - eps_r))
            @test abs(alp_code - alp_fd) / max(abs(alp_fd), 1.0e-12) < 1.0e-6
            # Also check exact analytical value C(r) = 2(1-r)/(2-r) for p=1, q=2
            @test abs(alp_code - 2.0 * (1.0 - r) / (2.0 - r)) < 1.0e-9
            # Temperature derivative check
            hT = 1.0e-6
            ed_Tp = peierls_strain_rate(tau, hT, 1.0, pr_sd)
            ed_Tm = peierls_strain_rate(tau, -hT, 1.0, pr_sd)
            qeff_fd = (log(ed_Tp) - log(ed_Tm)) / (2.0 * hT)
            @test abs(qeff_code - qeff_fd) / max(abs(qeff_fd), 1.0e-12) < 1.0e-6
        end
    end

    # =========================================================================
    # (f) V5-P0-06: Scale-invariant fgmres_restarted & gmres_restarted
    # =========================================================================
    @testset "G346 (f) V5-P0-06 Scale-invariant FGMRES & GMRES breakdown" begin
        A0 = [4.0 1.0 0.0 0.0;
              1.0 3.0 0.5 0.0;
              0.0 0.5 2.0 0.2;
              0.0 0.0 0.2 5.0]
        x_true = [1.0, -2.0, 0.5, 3.0]
        for s in (1.0e-20, 1.0e-15, 1.0e-14, 1.0, 1.0e15, 1.0e20)
            As = s .* A0
            bs = As * x_true
            xf, relf, nitf = QuaST.fgmres_restarted(v -> As * v, bs; tol=1.0e-12, maxit=20, restart=10)
            @test relf < 1.0e-12
            @test norm(xf - x_true) / norm(x_true) < 1.0e-11
            @test nitf >= 1
            xg, relg, nitg = QuaST.gmres_restarted(v -> As * v, bs; tol=1.0e-12, maxit=20, restart=10)
            @test relg < 1.0e-12
            @test norm(xg - x_true) / norm(x_true) < 1.0e-11
            @test nitg >= 1
        end
        # Rank-deficient breakdown still exact at tiny scale too!
        for s in (1.0, 1.0e-18)
            Adeg = s .* Diagonal([2.0, 0.0, 0.0, 0.0])
            bdeg = s .* [1.0, 0.5, 0.0, 0.0]
            xf, _, _ = QuaST.fgmres_restarted(v -> Adeg * v, bdeg; tol=1.0e-12, maxit=10, restart=5)
            @test isfinite(xf[1]) && abs(xf[1] - 0.5) < 1.0e-12
            xg, _, _ = QuaST.gmres_restarted(v -> Adeg * v, bdeg; tol=1.0e-12, maxit=10, restart=5)
            @test isfinite(xg[1]) && abs(xg[1] - 0.5) < 1.0e-12
        end
    end

    # =========================================================================
    # (g) V5-P0-07: indicator_composite.jl UB, single comp & pr=nothing safety
    # =========================================================================
    @testset "G346 (g) V5-P0-07 Composite indicator UB & API robustness" begin
        qt = Quadtree(0; Lx=1.0, cells_x=2, cells_y=2)
        ss = make_semstokes(qt, 2)
        sq = ss.su; sp = ss.sp; N = sq.N
        pr = Params(; Ra=1.0e3, yield_c=0.5, yield_phi=0.1, eta_min=1.0e-3)
        m1 = MaterialSpec(; name="mantle", yield_c=0.5, yield_phi=0.1, eta_min=1.0e-3)
        m2 = MaterialSpec(; name="crust", yield_c=0.2, yield_phi=0.2, eta_min=1.0e-3)
        m3 = MaterialSpec(; name="slab", yield_c=1.0, yield_phi=0.05, eta_min=1.0e-3)
        mm = MaterialModel([m1, m2, m3])
        th = [0.1 * sinpi(y) * cospi(x) for (x, y) in sq.coords]
        ux = [sinpi(x) * cospi(y) for (x, y) in sq.coords]
        uz = [-cospi(x) * sinpi(y) for (x, y) in sq.coords]
        pv = ones(Float64, sp.N)

        # 1. Multi-lithology with comp_fields === nothing: deterministic, finite, equals pure m1!
        mm1 = MaterialModel([m1])
        e_multi1 = semquad_plastic_indicator(sq, qt; ux=ux, uz=uz, pr=pr, theta=th,
                                             pv=pv, sp=sp, material_model=mm)
        e_multi2 = semquad_plastic_indicator(sq, qt; ux=ux, uz=uz, pr=pr, theta=th,
                                             pv=pv, sp=sp, material_model=mm)
        e_m1 = semquad_plastic_indicator(sq, qt; ux=ux, uz=uz, pr=pr, theta=th,
                                         pv=pv, sp=sp, material_model=mm1)
        for lf in sq.leaves
            @test isfinite(e_multi1[lf])
            @test e_multi1[lf] == e_multi2[lf]
            @test abs(e_multi1[lf] - e_m1[lf]) <= 1.0e-14
        end

        # 2. Single comp::Vector{Float64} passed to semquad_composite_indicator works!
        c_vec = [y > 0.5 ? 1.0 : 0.0 for (x, y) in sq.coords]
        ec = semquad_composite_indicator(sq, qt;
                                         weights=(composition=0.5, plastic=0.5),
                                         comp=c_vec, ux=ux, uz=uz, pr=pr,
                                         theta=th, pv=pv, sp=sp,
                                         material_model=MaterialModel([m1, m2]))
        @test all(isfinite, values(ec))
        @test sum(values(ec)) > 0.0

        # 3. pr === nothing with yielding material_model falls back cleanly (no FieldError)
        e_nopr = semquad_plastic_indicator(sq, qt; ux=ux, uz=uz, pr=nothing,
                                           theta=th, pv=pv, sp=sp, material_model=mm)
        @test all(isfinite, values(e_nopr))

        # 4. Bad vector lengths throw ArgumentError before @inbounds
        @test_throws ArgumentError semquad_plastic_indicator(
            sq, qt; ux=ux, uz=uz, pr=pr, theta=zeros(2), pv=pv, sp=sp)
    end

    # =========================================================================
    # (h) V5-P0-08: VEP NaN propagation & Inf*0 tensile cutoff bypass
    # =========================================================================
    @testset "G346 (h) V5-P0-08 VEP NaN propagation & Inf*0 tensile cutoff" begin
        @test isnan(vep_stress_invariant(NaN, 0.0, 0.0))
        tr_inf = vep_trial_stress(0.5, -0.5, 0.1, 0.0, 0.0, 0.0, Inf, 0.0, 1.0)
        @test isinf(tr_inf.tau_xx) && isinf(tr_inf.tau_II)
        tr_nan0 = vep_trial_stress(0.0, 0.0, 0.0, 0.5, -0.5, 0.1, Inf, 0.0, 1.0)
        @test isnan(tr_nan0.tau_xx) && isnan(tr_nan0.tau_II)
        rm_nan = vep_return_map(0.0, 0.0, 0.0, 0.5, -0.5, 0.1, Inf, 0.0, 1.0, 1.0)
        @test isnan(rm_nan.eta_vep) && isnan(rm_nan.tau_II_tr) && isnan(rm_nan.tau_xx)
        rm_ty_nan = vep_return_map(0.5, -0.5, 0.1, 0.0, 0.0, 0.0, 1.0, 10.0, 0.1, NaN)
        @test isnan(rm_ty_nan.eta_vep) && isnan(rm_ty_nan.tau_xx)
        d_nan0 = vep_dissipation(0.0, 0.0, 0.0, 0.5, -0.5, 0.1, Inf, 0.0, 1.0, 1.0)
        @test isnan(d_nan0.phi_irr) && isnan(d_nan0.tau_II)
        d_ty_nan = vep_dissipation(0.5, -0.5, 0.1, 0.0, 0.0, 0.0, 1.0, 10.0, 0.1, NaN)
        @test isnan(d_ty_nan.phi_irr) && isnan(d_ty_nan.tau_II)
        # Finite rigid-plastic limit (`V6-P0-03`): eta_v = Inf, G = 0, tau_y = 1.0
        d_rp = vep_dissipation(0.5, -0.5, 0.1, 0.0, 0.0, 0.0, Inf, 0.0, 1.0, 1.0)
        @test d_rp.yielding && abs(d_rp.tau_II - 1.0) < 1.0e-14 &&
              d_rp.phi_visc == 0.0 && abs(d_rp.phi_irr - 2.0 * sqrt(0.26)) < 1.0e-14

        # yield_c = Inf, yield_tensile = 1.0, weak_f = 0.0, chi = 1.0, p = 0.5 -> (0.5, :tensile)
        pr_t = Params(; Ra=1.0, yield_c=Inf, yield_phi=0.0, yield_tensile=1.0,
                      weak_f=0.0, weak_eps_ref=1.0, eta_min=1.0e-3)
        ty_p, br_p = QuaST._semquad_yield_stress_and_branch(0.5, 0.5, 1.0, pr_t)
        @test br_p === :tensile && abs(ty_p - 0.5) < 1.0e-15

        sp_t = MaterialSpec(; name="tensile_only", yield_c=Inf, yield_phi=0.0,
                            yield_tensile=1.0, weak_f=0.0, weak_eps_ref=1.0, eta_min=1.0e-3)
        @test abs(QuaST._spec_yield_stress(0.5, 0.5, 1.0, sp_t) - 0.5) < 1.0e-15
        ty_s, dp_s, dc_s = QuaST._spec_yield_stress_and_derivs(0.5, 0.5, 1.0, sp_t)
        @test abs(ty_s - 0.5) < 1.0e-15 && dp_s == 1.0 && dc_s == 0.0
    end

    # =========================================================================
    # (i) V5-P1-14: entropy_viscosity.jl / _mapped.jl ev <= 0 returns exact 0.0
    # =========================================================================
    @testset "G346 (i) V5-P1-14 Energy EV returns exact 0.0 when ev <= 0 or ev_cmax <= 0" begin
        qt = Quadtree(1; Lx=1.0, cells_x=2, cells_y=2)
        pr = Params(; Ra=1.0e4)
        for g in (CartesianBox(1.0), PolarAnnulus(1.0, 2.0, pi / 2; seam=:wall))
            sq = make_semquad(qt, 2; geom=g)
            th = ones(Float64, sq.N)
            ux = ones(Float64, sq.N); uz = ones(Float64, sq.N)
            for (ev_v, cm_v, ts_v) in ((0.0, 0.052, 0), (0.0, 0.052, 1),
                                       (-0.1, 0.052, 10), (0.5, 0.0, 1))
                f_ev = semquad_ev_field(sq, qt, pr, th, ux, uz;
                                        ev=ev_v, ev_cmax=cm_v, ev_timestep=ts_v)
                @test all(==(0.0), f_ev)
            end
        end
    end
end
