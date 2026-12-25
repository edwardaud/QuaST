# Gate G333: Campaign T Stage T4 — Lifting Discrete Adjoint Physics Refusals (V2-P1-19)
#
# Verifies exact machine-precision `<Jv, w> == <v, J'w>` (< 1e-13) and
# second-order Taylor convergence O(eps^2) (all orders > 1.9, rel_g < 1e-6)
# across all four discrete adjoint physics modes lifted in Stage T4:
#   (a) `advection = :skew` and `:conservative` (steady, multi-step transient,
#       Revolve, `CartesianBox` 2:1 AMR + `rho_cp`/`Di`, and `PolarAnnulus`
#       `SemDGP` + `TALA` + `deviatoric=true`),
#   (b) Time-dependent `(x, y, t)` closures (`wall_u`, `rho_multiplier`, `H_fun`,
#       `eta_custom(x, y, t)`) & `H_half_life` radiogenic decay (steady `t_eval`
#       and multi-step `t0` transient/Revolve/sensitivities),
#   (c) Frozen-field compositional (`comp_B != 0`, `deta_C != 1`) and grain-size
#       (`grain_m > 0`, `:composite`) coupling + explicit `deta_T_fun === nothing`
#       safety guard,
#   (d) `make_buoy_for_pr` `:Ra`/`:H` sensitivities and L-BFGS inversion
#       (`invert_semquad_parameters` & `invert_semquad_initial_condition`),
#       while preserving strict refusal when `make_buoy_for_pr === nothing`.

using Test
using LinearAlgebra
using SparseArrays
using QuaST

function _t4_taylor_check(f_eps::Function, g_adj::Float64;
                          eps_list=(1.0e-3, 5.0e-4, 2.5e-4))
    f0 = f_eps(0.0)
    fp = f_eps(1.0e-6)
    fm = f_eps(-1.0e-6)
    g_fd = (fp - fm) / 2.0e-6
    rel_g = abs(g_adj - g_fd) / max(abs(g_fd), 1.0e-12)
    errs = Float64[abs(f_eps(e) - f0 - e * g_adj) for e in eps_list]
    ords = Float64[log(errs[k] / errs[k + 1]) / log(eps_list[k] / eps_list[k + 1])
                   for k in 1:(length(eps_list) - 1)]
    return (g_fd=g_fd, rel_g=rel_g, errs=errs, ords=ords)
end

function _t4_make_eta_for(sq::SemQuad, pr::Params, lvs::Set{NTuple{3,Int}})
    g = sq.geom
    is_box = g isa CartesianBox
    return (th, uf, pf=nothing) -> begin
        T_at = (x, y) -> (is_box ? semquad_base_T(pr, y) : semquad_base_T(pr, g, x, y)) +
                         QuaST._semquad_eval_at(sq, th, x, y, lvs)
        ef = (x, y) -> begin
            h = is_box ? y : height(g, x, y)
            e = eta_at(T_at(x, y), h, pr)[1]
            pr.eta_multiplier === nothing || (e *= Float64(pr.eta_multiplier(x, y)))
            pr.eta_ref == 1.0 || (e /= pr.eta_ref)
            e
        end
        dTf = (x, y) -> begin
            h = is_box ? y : height(g, x, y)
            d = deta_dT_at(T_at(x, y), h, pr)
            pr.eta_multiplier === nothing || (d *= Float64(pr.eta_multiplier(x, y)))
            pr.eta_ref == 1.0 || (d /= pr.eta_ref)
            d
        end
        return (ef, dTf, nothing)
    end
end

function _t4_forward_traj(ss::SemStokes, qt::Quadtree, pr::Params,
                          th0::Vector{Float64}, dts::Vector{Float64},
                          make_eta::Function;
                          t0::Float64=0.0,
                          advection::Symbol=:galerkin,
                          make_eta_for_pr::Union{Nothing,Function}=nothing,
                          comp_buoy::Union{Nothing,Function}=nothing,
                          make_buoy::Union{Nothing,Function}=nothing,
                          make_buoy_for_pr::Union{Nothing,Function}=nothing,
                          mass_form::Symbol=:anelastic)
    N = ss.su.N
    Np = ss.sp.N
    th_nm1 = copy(th0)
    th_n = copy(th0)
    ux = zeros(Float64, N); uz = zeros(Float64, N); pv = zeros(Float64, Np)
    traj = Vector{NamedTuple}(undef, length(dts))
    t_acc = t0
    for k in eachindex(dts)
        dt_k = dts[k]
        dt_p = k == 1 ? dt_k : dts[k - 1]
        t_acc += dt_k
        pr_k, hs_k = QuaST._adjoint_step_params(pr, t_acc)
        mk_k = make_eta_for_pr === nothing ? make_eta : make_eta_for_pr(pr_k)
        mb_k = make_buoy_for_pr === nothing ? make_buoy : make_buoy_for_pr(pr_k)
        r = semquad_step_newton(ss, qt, pr_k, th_nm1, th_n, ux, uz, pv, mk_k;
                                dt=dt_k, dt_prev=dt_p, firststep=(k == 1),
                                t=t_acc, heating_scale=hs_k,
                                advection=advection,
                                tol=1.0e-12, maxit=20,
                                mass_form=mass_form,
                                latent_scheme=:lagged,
                                comp_buoy=comp_buoy, make_buoy=mb_k,
                                linear=:direct)
        @assert r.converged "Forward step $k failed to converge (res=$(r.res))"
        traj[k] = (theta=r.theta, ux=r.ux, uz=r.uz, pv=r.pv, dt=dt_k)
        th_nm1 = th_n
        th_n = r.theta
        ux = r.ux; uz = r.uz; pv = r.pv
    end
    return traj
end

@testset "G333 Campaign T Stage T4: lifted discrete adjoint physics (V2-P1-19)" begin

    # -----------------------------------------------------------------------
    # (a) advection = :skew & :conservative exact JTVP & Taylor O(eps^2)
    # -----------------------------------------------------------------------
    @testset "G333 (a) advection=:skew and :conservative exact JTVP & Taylor O(eps^2)" begin
        # 1. CartesianBox 2:1 AMR + rho_cp=true + Di=0.4 (adiabatic + dissipation)
        qt = Quadtree(1; Lx=1.0, cells_x=2, cells_y=2)
        refine!(qt, (0, 0, 0))
        balance!(qt)
        ss = make_semstokes(qt, 2)
        sq = ss.su
        N = sq.N
        lvs = Set(qt.leaves)
        M = semquad_mass(sq)
        pr = Params(; Ra=1.5e3, H=0.4, eta_law=:expT, deta_T=3.0, bc=:free,
                    rho_cp=true, Di=0.4, heating_adiabatic=true,
                    heating_dissipation=true, deviatoric=true)
        mk = _t4_make_eta_for(sq, pr, lvs)
        th0 = [0.08 * sinpi(y) * cospi(x) for (x, y) in sq.coords]
        dir = [0.05 * sinpi(y) * cos(2.0 * pi * x) for (x, y) in sq.coords]
        Mv = buoyancy_mass_matrix(sq, pr)
        dts = [0.004, 0.005, 0.003]
        z_u = zeros(2 * N); z_p = zeros(ss.sp.N); z_t = zeros(N)

        for adv in (:skew, :conservative)
            # Dot-product identity <J v, w> == <v, J' w> (transient & steady_thn)
            tr = _t4_forward_traj(ss, qt, pr, th0, dts, mk; advection=adv)
            st3 = tr[3]
            uf3 = vcat(st3.ux, st3.uz)
            ctx3 = QuaST._semquad_step_residual_ctx(
                ss, qt, pr, tr[1].theta, tr[2].theta, st3.theta, uf3, st3.pv, mk, lvs;
                dt=dts[3], dt_prev=dts[2], firststep=false, advection=adv,
                latent_scheme=:lagged, use_mg=false)
            ntot = ctx3.nf + ctx3.nfp + ctx3.nt
            v = Float64[sin(1.3 * i + 0.2) for i in 1:ntot]
            w = Float64[cos(0.9 * i - 0.5) for i in 1:ntot]
            Jv = QuaST.semquad_step_jvp(ctx3, st3.theta, uf3, v, Mv;
                                        N=N, sq=sq, q=ss.q, pr=pr, advection=adv)
            Jtw = semquad_adjoint_jtvp(ctx3, st3.theta, uf3, w, Mv;
                                       N=N, sq=sq, q=ss.q, pr=pr)
            dot_err = abs(dot(Jv, w) - dot(v, Jtw)) / max(abs(dot(Jv, w)), 1.0)
            @test dot_err < 1.0e-13

            # Multi-step transient + Revolve parity + Taylor O(eps^2) for theta0 & :Ra
            adj_tr = solve_semquad_adjoint_transient(
                ss, qt, pr, th0, tr, mk,
                [z_u, z_u, z_u], [z_p, z_p, z_p], [z_t, z_t, M * st3.theta];
                advection=adv, tol=1.0e-12)
            @test adj_tr.max_rel < 1.0e-10
            rev = solve_semquad_adjoint_revolve(
                ss, qt, pr, th0, dts, mk,
                (n, st) -> (z_u, z_p, n == 3 ? (M * st.theta) : z_t);
                snaps=2, sens_params=[:Ra, :H, :Twall_bot, :eta_field],
                advection=adv, tol=1.0e-12)
            @test norm(rev.grad_theta0 .- adj_tr.grad_theta0) / norm(adj_tr.grad_theta0) < 1.0e-10
            g_Ra = semquad_sensitivity_gradient(ss, qt, pr, tr, adj_tr.adjoints, mk, :Ra;
                                                theta0=th0, advection=adv)
            @test abs(rev.sens[:Ra] - g_Ra) / max(abs(g_Ra), 1.0e-12) < 1.0e-10

            tc_th0 = _t4_taylor_check(e -> begin
                tr_e = _t4_forward_traj(ss, qt, pr, th0 .+ e .* dir, dts, mk; advection=adv)
                0.5 * dot(tr_e[3].theta, M * tr_e[3].theta)
            end, dot(adj_tr.grad_theta0, dir))
            @test tc_th0.rel_g < 1.0e-6
            @test all(o -> o > 1.9, tc_th0.ords)

            tc_Ra = _t4_taylor_check(e -> begin
                pr_e = QuaST._copy_params(pr; Ra=pr.Ra + e)
                tr_e = _t4_forward_traj(ss, qt, pr_e, th0, dts, _t4_make_eta_for(sq, pr_e, lvs);
                                        advection=adv)
                0.5 * dot(tr_e[3].theta, M * tr_e[3].theta)
            end, g_Ra)
            @test tc_Ra.rel_g < 1.0e-6
            @test all(o -> o > 1.9, tc_Ra.ords)
        end

        # 2. Steady-state adjoint (`steady_thn=true` with rho_cp + rho_heating + adiabatic) + advection=:skew
        pr_st = Params(; Ra=1.5e3, H=0.6, rho_heating=true, eta_law=:expT, deta_T=2.0,
                       bc=:free, wall_bc=(:free, :free, :rigid, :rigid),
                       wall_u=(nothing, nothing, nothing, (x, y) -> 2.5 * sinpi(x)),
                       rho_cp=true, Di=0.3, heating_adiabatic=true)
        mk_st = _t4_make_eta_for(sq, pr_st, lvs)
        function _solve_steady_skew(pr_loc::Params)
            mk_loc = _t4_make_eta_for(sq, pr_loc, lvs)
            th_s = copy(th0); ux_s = zeros(N); uz_s = zeros(N); pv_s = zeros(ss.sp.N)
            for _ in 1:35
                r = semquad_step_newton(ss, qt, pr_loc, th_s, th_s, ux_s, uz_s, pv_s, mk_loc;
                                        dt=1.0e30, dt_prev=1.0e30, firststep=true,
                                        advection=:skew, latent_scheme=:lagged,
                                        tol=1.0e-13, maxit=15, linear=:direct)
                @assert r.converged "Steady skew Newton failed to converge (res=$(r.res))"
                chg = norm(r.theta .- th_s) / max(norm(r.theta), 1.0e-30)
                th_s, ux_s, uz_s, pv_s = r.theta, r.ux, r.uz, r.pv
                chg < 1.0e-13 && break
            end
            return (theta=th_s, ux=ux_s, uz=uz_s, pv=pv_s)
        end
        st_s = _solve_steady_skew(pr_st)
        adj_s = solve_semquad_adjoint_steady(
            ss, qt, pr_st, st_s.theta, st_s.ux, st_s.uz, st_s.pv, mk_st,
            z_u, z_p, M * st_s.theta; advection=:skew, tol=1.0e-12)
        @test adj_s.rel < 1.0e-10
        g_Ra_s = semquad_sensitivity_gradient(ss, qt, pr_st, st_s, adj_s, mk_st, :Ra;
                                              advection=:skew)
        tc_s = _t4_taylor_check(e -> begin
            st_e = _solve_steady_skew(QuaST._copy_params(pr_st; Ra=pr_st.Ra + e))
            0.5 * dot(st_e.theta, M * st_e.theta)
        end, g_Ra_s)
        @test tc_s.rel_g < 1.0e-6
        @test all(o -> o > 1.9, tc_s.ords)

        # 3. PolarAnnulus(periodic) + SemDGP + TALA + advection=:skew exact dot identity
        g_pa = PolarAnnulus(1.22, 2.22, 2.0 * pi; seam=:periodic)
        qt_pa = Quadtree(0; cells_x=2, cells_y=4, seam=:periodic)
        ss_pa = make_semstokes(qt_pa, 2; geom=g_pa, pressure=:discontinuous)
        sq_pa = ss_pa.su
        lvs_pa = Set(qt_pa.leaves)
        rs_pa = SemRefState(; Tsurf=0.1, alpha=0.3, cp=1.0, g=1.0, rho0=1.0,
                            rho_fun=y -> exp(0.3 * (1.0 - y)))
        pr_pa = Params(; Ra=1.0e3, eta_law=:expT, deta_T=2.0, bc=:free,
                       refstate=rs_pa, rho_ref_weight=true, Di=0.3,
                       heating_adiabatic=true, deviatoric=true)
        mk_pa = _t4_make_eta_for(sq_pa, pr_pa, lvs_pa)
        th_pa = [0.06 * sinpi(height(g_pa, x, y)) * cos(2.0 * atan(y, x)) for (x, y) in sq_pa.coords]
        r_pa = semquad_step_newton(ss_pa, qt_pa, pr_pa, th_pa, th_pa,
                                   zeros(sq_pa.N), zeros(sq_pa.N), zeros(ss_pa.sp.N), mk_pa;
                                   dt=0.005, dt_prev=0.005, firststep=true,
                                   advection=:skew, latent_scheme=:lagged,
                                   tol=1.0e-12, maxit=15, linear=:direct)
        @test r_pa.converged
        ctx_pa, uf_pa = QuaST._semquad_adjoint_step_ctx(
            ss_pa, qt_pa, pr_pa, th_pa, th_pa, r_pa.theta, r_pa.ux, r_pa.uz, r_pa.pv,
            mk_pa, lvs_pa; dt=0.005, dt_prev=0.005, firststep=true, advection=:skew)
        mx_pa, mz_pa = QuaST._semquad_mapped_buoyancy_masses(sq_pa, pr_pa)
        npa = ctx_pa.nf + ctx_pa.nfp + ctx_pa.nt
        v_pa = Float64[sin(1.1 * i) for i in 1:npa]
        w_pa = Float64[cos(0.7 * i + 0.3) for i in 1:npa]
        Jv_pa = QuaST.semquad_step_jvp(ctx_pa, r_pa.theta, uf_pa, v_pa, mz_pa;
                                       N=sq_pa.N, sq=sq_pa, q=ss_pa.q, pr=pr_pa,
                                       advection=:skew, Mv_x=mx_pa)
        Jtw_pa = semquad_adjoint_jtvp(ctx_pa, r_pa.theta, uf_pa, w_pa, mz_pa;
                                      N=sq_pa.N, sq=sq_pa, q=ss_pa.q, pr=pr_pa, Mv_x=mx_pa)
        @test abs(dot(Jv_pa, w_pa) - dot(v_pa, Jtw_pa)) / max(abs(dot(Jv_pa, w_pa)), 1.0) < 1.0e-13
    end

    # -----------------------------------------------------------------------
    # (b) Time-dependent (x, y, t) closures & H_half_life radiogenic decay
    # -----------------------------------------------------------------------
    @testset "G333 (b) time-dependent (x,y,t) closures & H_half_life" begin
        qt = Quadtree(0; Lx=1.0, cells_x=3, cells_y=3)
        ss = make_semstokes(qt, 2)
        sq = ss.su
        N = sq.N
        lvs = Set(qt.leaves)
        M = semquad_mass(sq)
        pr_td = Params(; Ra=1.5e3, H=1.2, H_half_life=0.02, rho_heating=true,
                       eta_law=:expT, deta_T=2.5, bc=:free,
                       wall_bc=(:free, :free, :rigid, :rigid),
                       wall_u=(nothing, nothing, nothing, (x, y, t) -> 4.0 * sin(20.0 * t) * sinpi(x)),
                       rho_multiplier=(x, y, t) -> 1.0 + 0.25 * cos(30.0 * t) * y,
                       H_fun=(x, y, t) -> 0.5 + 0.3 * exp(-10.0 * t) * cospi(x),
                       eta_custom=(x, y, t) -> 1.0 + 0.4 * sin(25.0 * t + y))
        mk_for_pr(pr_loc::Params) = (th, uf, pf=nothing) -> begin
            T_at = (x, y) -> semquad_base_T(pr_loc, y) + QuaST._semquad_eval_at(sq, th, x, y, lvs)
            ec = pr_loc.eta_custom
            ef = (x, y) -> eta_at(T_at(x, y), y, pr_loc)[1] * Float64(ec(x, y))
            dTf = (x, y) -> deta_dT_at(T_at(x, y), y, pr_loc) * Float64(ec(x, y))
            return (ef, dTf, nothing)
        end
        mk0 = mk_for_pr(QuaST._bind_params_time(pr_td, 0.0))
        th0 = [0.08 * sinpi(y) * cospi(x) for (x, y) in sq.coords]
        dir = [0.04 * sinpi(y) * cos(2.0 * pi * x) for (x, y) in sq.coords]
        dts = [0.004, 0.005, 0.003]
        t0_val = 0.005
        z_u = zeros(2 * N); z_p = zeros(ss.sp.N); z_t = zeros(N)

        tr = _t4_forward_traj(ss, qt, pr_td, th0, dts, mk0;
                              t0=t0_val, advection=:skew, make_eta_for_pr=mk_for_pr)
        adj_tr = solve_semquad_adjoint_transient(
            ss, qt, pr_td, th0, tr, mk0,
            [z_u, z_u, z_u], [z_p, z_p, z_p], [z_t, z_t, M * tr[3].theta];
            t0=t0_val, advection=:skew, make_eta_for_pr=mk_for_pr, tol=1.0e-12)
        @test adj_tr.max_rel < 1.0e-10
        rev = solve_semquad_adjoint_revolve(
            ss, qt, pr_td, th0, dts, mk0,
            (n, st) -> (z_u, z_p, n == 3 ? (M * st.theta) : z_t);
            snaps=2, sens_params=[:Ra, :H, :Twall_bot, :eta_field],
            t0=t0_val, advection=:skew, make_eta_for_pr=mk_for_pr, tol=1.0e-12)
        @test norm(rev.grad_theta0 .- adj_tr.grad_theta0) / norm(adj_tr.grad_theta0) < 1.0e-10

        for p_sym in (:Ra, :H, :Twall_bot)
            g_tr = semquad_sensitivity_gradient(
                ss, qt, pr_td, tr, adj_tr.adjoints, mk0, p_sym;
                theta0=th0, t0=t0_val, advection=:skew, make_eta_for_pr=mk_for_pr)
            @test abs(rev.sens[p_sym] - g_tr) / max(abs(g_tr), 1.0e-12) < 1.0e-10
        end

        # Taylor O(eps^2) for grad_theta0 and :H (verifying H_half_life decay!)
        tc_th0 = _t4_taylor_check(e -> begin
            tr_e = _t4_forward_traj(ss, qt, pr_td, th0 .+ e .* dir, dts, mk0;
                                    t0=t0_val, advection=:skew, make_eta_for_pr=mk_for_pr)
            0.5 * dot(tr_e[3].theta, M * tr_e[3].theta)
        end, dot(adj_tr.grad_theta0, dir))
        @test tc_th0.rel_g < 1.0e-6
        @test all(o -> o > 1.9, tc_th0.ords)

        g_H = rev.sens[:H]
        tc_H = _t4_taylor_check(e -> begin
            pr_e = QuaST._copy_params(pr_td; H=pr_td.H + e)
            tr_e = _t4_forward_traj(ss, qt, pr_e, th0, dts, mk0;
                                    t0=t0_val, advection=:skew, make_eta_for_pr=mk_for_pr)
            0.5 * dot(tr_e[3].theta, M * tr_e[3].theta)
        end, g_H)
        @test tc_H.rel_g < 1.0e-6
        @test all(o -> o > 1.9, tc_H.ords)

        # Steady-state adjoint at nonzero t_eval with H_half_life + time-dep closures
        pr_hl = Params(; Ra=1.2e3, H=1.0, H_half_life=0.02, rho_heating=true,
                       eta_law=:expT, deta_T=2.0,
                       bc=:free, wall_bc=(:free, :free, :rigid, :rigid),
                       wall_u=(nothing, nothing, nothing, (x, y, t) -> 3.0 * cos(10.0 * t) * sinpi(x)))
        t_ev = 0.015
        function _solve_steady_t(pr_loc::Params)
            pr_b, hs_b = QuaST._adjoint_step_params(pr_loc, t_ev)
            mk_b = _t4_make_eta_for(sq, pr_b, lvs)
            th_s = copy(th0); ux_s = zeros(N); uz_s = zeros(N); pv_s = zeros(ss.sp.N)
            for _ in 1:25
                r = semquad_step_newton(ss, qt, pr_b, th_s, th_s, ux_s, uz_s, pv_s, mk_b;
                                        dt=1.0e30, dt_prev=1.0e30, firststep=true,
                                        t=t_ev, heating_scale=hs_b, latent_scheme=:lagged,
                                        tol=1.0e-12, maxit=15, linear=:direct)
                @assert r.converged "Steady H_half_life Newton failed (res=$(r.res))"
                chg = norm(r.theta .- th_s) / max(norm(r.theta), 1.0e-30)
                th_s, ux_s, uz_s, pv_s = r.theta, r.ux, r.uz, r.pv
                chg < 1.0e-11 && break
            end
            return (theta=th_s, ux=ux_s, uz=uz_s, pv=pv_s)
        end
        st_hl = _solve_steady_t(pr_hl)
        mk_hl_for(pr_loc) = _t4_make_eta_for(sq, pr_loc, lvs)
        adj_hl = solve_semquad_adjoint_steady(
            ss, qt, pr_hl, st_hl.theta, st_hl.ux, st_hl.uz, st_hl.pv, mk_hl_for(pr_hl),
            z_u, z_p, M * st_hl.theta; t_eval=t_ev, make_eta_for_pr=mk_hl_for, tol=1.0e-12)
        g_H_st = semquad_sensitivity_gradient(
            ss, qt, pr_hl, st_hl, adj_hl, mk_hl_for(pr_hl), :H;
            t_eval=t_ev, make_eta_for_pr=mk_hl_for)
        tc_hl = _t4_taylor_check(e -> begin
            st_e = _solve_steady_t(QuaST._copy_params(pr_hl; H=pr_hl.H + e))
            0.5 * dot(st_e.theta, M * st_e.theta)
        end, g_H_st)
        @test tc_hl.rel_g < 1.0e-6
        @test all(o -> o > 1.9, tc_hl.ords)
    end

    # -----------------------------------------------------------------------
    # (c) Frozen-field comp_B / deta_C & grain_m > 0 coupling + deta_T guard
    # -----------------------------------------------------------------------
    @testset "G333 (c) frozen comp_B/deta_C & grain_m>0 coupling + safety guard" begin
        qt = Quadtree(0; Lx=1.0, cells_x=3, cells_y=3)
        ss = make_semstokes(qt, 2)
        sq = ss.su
        N = sq.N
        lvs = Set(qt.leaves)
        M = semquad_mass(sq)
        th0 = [0.08 * sinpi(y) * cospi(x) for (x, y) in sq.coords]
        dir = [0.04 * sinpi(y) * cos(2.0 * pi * x) for (x, y) in sq.coords]
        dts = [0.004, 0.005]
        z_u = zeros(2 * N); z_p = zeros(ss.sp.N); z_t = zeros(N)

        # 1. Frozen composition field C(x, y) with comp_B != 0 and deta_C != 1
        pr_c = Params(; Ra=1.5e3, comp_B=0.6, deta_C=5.0,
                      eta_law=:expT, deta_T=3.0, bc=:free)
        C_fn(x, y) = 0.5 * (1.0 + tanh(4.0 * (y - 0.5 + 0.1 * cospi(x))))
        cbuoy_fn = (x, y) -> pr_c.comp_B * C_fn(x, y)
        mk_c = (th, uf, pf=nothing) -> begin
            T_at = (x, y) -> semquad_base_T(pr_c, y) + QuaST._semquad_eval_at(sq, th, x, y, lvs)
            ef = (x, y) -> eta_at(T_at(x, y), y, pr_c)[1] * (pr_c.deta_C^C_fn(x, y))
            dTf = (x, y) -> deta_dT_at(T_at(x, y), y, pr_c) * (pr_c.deta_C^C_fn(x, y))
            return (ef, dTf, nothing)
        end
        tr_c = _t4_forward_traj(ss, qt, pr_c, th0, dts, mk_c; comp_buoy=cbuoy_fn)
        adj_c = solve_semquad_adjoint_transient(
            ss, qt, pr_c, th0, tr_c, mk_c,
            [z_u, z_u], [z_p, z_p], [z_t, M * tr_c[2].theta];
            comp_buoy=cbuoy_fn, tol=1.0e-12)
        @test adj_c.max_rel < 1.0e-10
        tc_c = _t4_taylor_check(e -> begin
            tr_e = _t4_forward_traj(ss, qt, pr_c, th0 .+ e .* dir, dts, mk_c; comp_buoy=cbuoy_fn)
            0.5 * dot(tr_e[2].theta, M * tr_e[2].theta)
        end, dot(adj_c.grad_theta0, dir))
        @test tc_c.rel_g < 1.0e-6
        @test all(o -> o > 1.9, tc_c.ords)

        # 2. Frozen grain-size field d(x, y) with grain_m > 0 (:composite + deviatoric=true)
        pr_g = Params(; Ra=1.5e3, eta_law=:composite, eta_T0=0.5,
                      comp_Ad=1.0, comp_Ed=2.0, comp_As=0.4, comp_Es=1.5, comp_n=3.0,
                      grain_m=2.5, deviatoric=true, bc=:free)
        d_fn(x, y) = 0.6 + 0.5 * y + 0.2 * cospi(x)
        mk_g = (th, uf, pf=nothing) -> begin
            T_at = (x, y) -> semquad_base_T(pr_g, y) + QuaST._semquad_eval_at(sq, th, x, y, lvs)
            ux_l = uf[1:N]; uz_l = uf[(N + 1):(2N)]
            ef = (x, y) -> begin
                ed = semquad_strain_rate_at(sq, ux_l, uz_l, x, y, lvs)
                eta_composite_at(T_at(x, y), ed, y, pr_g;
                                 d_ratio=d_fn(x, y) / pr_g.grain_d0)[1]
            end
            dTf = (x, y) -> begin
                ed = semquad_strain_rate_at(sq, ux_l, uz_l, x, y, lvs)
                deta_composite_at(T_at(x, y), ed, y, pr_g;
                                  d_ratio=d_fn(x, y) / pr_g.grain_d0)[1]
            end
            dedf = (x, y, ed) -> deta_composite_at(T_at(x, y), ed, y, pr_g;
                                                   d_ratio=d_fn(x, y) / pr_g.grain_d0)[2]
            return (ef, dTf, dedf)
        end
        tr_g = _t4_forward_traj(ss, qt, pr_g, th0, dts, mk_g)
        ctx_g2, uf_g2 = QuaST._semquad_adjoint_step_ctx(
            ss, qt, pr_g, th0, tr_g[1].theta, tr_g[2].theta,
            tr_g[2].ux, tr_g[2].uz, tr_g[2].pv, mk_g, lvs;
            dt=dts[2], dt_prev=dts[1], firststep=false)
        Mv_g = buoyancy_mass_matrix(sq, pr_g)
        ng = ctx_g2.nf + ctx_g2.nfp + ctx_g2.nt
        vg = Float64[sin(1.4 * i) for i in 1:ng]
        wg = Float64[cos(0.8 * i) for i in 1:ng]
        Jvg = QuaST.semquad_step_jvp(ctx_g2, tr_g[2].theta, uf_g2, vg, Mv_g;
                                     N=N, sq=sq, q=ss.q, pr=pr_g)
        Jtwg = semquad_adjoint_jtvp(ctx_g2, tr_g[2].theta, uf_g2, wg, Mv_g;
                                    N=N, sq=sq, q=ss.q, pr=pr_g)
        @test abs(dot(Jvg, wg) - dot(vg, Jtwg)) / max(abs(dot(Jvg, wg)), 1.0) < 1.0e-13

        adj_g = solve_semquad_adjoint_transient(
            ss, qt, pr_g, th0, tr_g, mk_g,
            [z_u, z_u], [z_p, z_p], [z_t, M * tr_g[2].theta]; tol=1.0e-12)
        @test adj_g.max_rel < 1.0e-10
        tc_g = _t4_taylor_check(e -> begin
            tr_e = _t4_forward_traj(ss, qt, pr_g, th0 .+ e .* dir, dts, mk_g)
            0.5 * dot(tr_e[2].theta, M * tr_e[2].theta)
        end, dot(adj_g.grad_theta0, dir))
        @test tc_g.rel_g < 1.0e-6
        @test all(o -> o > 1.9, tc_g.ords)

        # 3. Safety guard: deta_C != 1 or grain_m > 0 with deta_T_fun === nothing MUST throw
        mk_bad_dT = (th, uf, pf=nothing) -> ((x, y) -> 1.0, nothing, nothing)
        @test_throws ArgumentError solve_semquad_adjoint_steady(
            ss, qt, pr_c, th0, zeros(N), zeros(N), zeros(ss.sp.N), mk_bad_dT,
            z_u, z_p, z_t; theta_n=th0, theta_nm1=th0, dt=0.01)
        @test_throws ArgumentError solve_semquad_adjoint_steady(
            ss, qt, pr_g, th0, zeros(N), zeros(N), zeros(ss.sp.N), mk_bad_dT,
            z_u, z_p, z_t; theta_n=th0, theta_nm1=th0, dt=0.01)
    end

    # -----------------------------------------------------------------------
    # (d) make_buoy_for_pr :Ra / :H sensitivities & L-BFGS inversion
    # -----------------------------------------------------------------------
    @testset "G333 (d) make_buoy_for_pr :Ra/:H sensitivities & L-BFGS inversion" begin
        qt = Quadtree(0; Lx=1.0, cells_x=3, cells_y=3)
        ss = make_semstokes(qt, 2)
        sq = ss.su
        N = sq.N
        lvs = Set(qt.leaves)
        M = semquad_mass(sq)
        pr_b = Params(; Ra=1.2e3, H=0.6, eta_law=:expT, deta_T=2.0, bc=:free)
        mk_for(pr_loc::Params) = _t4_make_eta_for(sq, pr_loc, lvs)
        # Nonlinear thermal buoyancy coupling both pr_loc.Ra and Tbar(y, pr_loc.H)
        mb_for(pr_loc::Params) = th_ -> begin
            th_at = (x, y) -> QuaST._semquad_eval_at(sq, th_, x, y, lvs)
            b_fn = (x, y) -> begin
                T = semquad_base_T(pr_loc, y) + th_at(x, y)
                pr_loc.Ra * (T + 0.15 * T * T)
            end
            db_fn = (x, y) -> begin
                T = semquad_base_T(pr_loc, y) + th_at(x, y)
                pr_loc.Ra * (1.0 + 0.30 * T)
            end
            return (b_fn, db_fn)
        end
        mk0 = mk_for(pr_b)
        mb0 = mb_for(pr_b)
        th0 = [0.08 * sinpi(y) * cospi(x) for (x, y) in sq.coords]
        dts = [0.004, 0.005]
        z_u = zeros(2 * N); z_p = zeros(ss.sp.N); z_t = zeros(N)

        tr_b = _t4_forward_traj(ss, qt, pr_b, th0, dts, mk0;
                                advection=:skew, make_buoy=mb0)
        adj_b = solve_semquad_adjoint_transient(
            ss, qt, pr_b, th0, tr_b, mk0,
            [z_u, z_u], [z_p, z_p], [z_t, M * tr_b[2].theta];
            advection=:skew, make_buoy=mb0, tol=1.0e-12)
        rev_b = solve_semquad_adjoint_revolve(
            ss, qt, pr_b, th0, dts, mk0,
            (n, st) -> (z_u, z_p, n == 2 ? (M * st.theta) : z_t);
            snaps=2, sens_params=[:Ra, :H], advection=:skew,
            make_eta_for_pr=mk_for, make_buoy=mb0, make_buoy_for_pr=mb_for, tol=1.0e-12)

        for p_sym in (:Ra, :H)
            g_tr = semquad_sensitivity_gradient(
                ss, qt, pr_b, tr_b, adj_b.adjoints, mk0, p_sym;
                theta0=th0, advection=:skew, make_eta_for_pr=mk_for,
                make_buoy=mb0, make_buoy_for_pr=mb_for)
            @test abs(rev_b.sens[p_sym] - g_tr) / max(abs(g_tr), 1.0e-12) < 1.0e-10
            tc_p = _t4_taylor_check(e -> begin
                pr_e = p_sym === :Ra ? QuaST._copy_params(pr_b; Ra=pr_b.Ra + e) :
                                       QuaST._copy_params(pr_b; H=pr_b.H + e)
                tr_e = _t4_forward_traj(ss, qt, pr_e, th0, dts, mk_for(pr_e);
                                        advection=:skew, make_buoy=mb_for(pr_e))
                0.5 * dot(tr_e[2].theta, M * tr_e[2].theta)
            end, g_tr)
            @test tc_p.rel_g < 1.0e-6
            @test all(o -> o > 1.9, tc_p.ords)
        end

        # End-to-end L-BFGS parameter inversion recovering true Ra with make_buoy_for_pr & advection=:skew
        Ra_true = 1.6e3
        pr_true = QuaST._copy_params(pr_b; Ra=Ra_true)
        tr_obs = _t4_forward_traj(ss, qt, pr_true, th0, dts, mk_for(pr_true);
                                  advection=:skew, make_buoy=mb_for(pr_true))
        th_obs = tr_obs[2].theta
        target_fn = (n, st) -> begin
            if n == 2
                d = st.theta .- th_obs
                return (0.5 * dot(d, M * d), z_u, z_p, M * d)
            end
            return (0.0, z_u, z_p, z_t)
        end
        inv_p = invert_semquad_parameters(
            ss, qt, pr_b, th0, dts, mk0, target_fn, [:Ra];
            advection=:skew, make_eta_for_pr=mk_for,
            make_buoy=mb0, make_buoy_for_pr=mb_for,
            maxiter=12, gtol=1.0e-12, ftol=1.0e-18, adj_tol=1.0e-12, newton_tol=1.0e-12)
        @test abs(inv_p.values[:Ra] - Ra_true) / Ra_true < 1.0e-4

        # Still throws ArgumentError when make_buoy !== nothing && make_buoy_for_pr === nothing
        @test_throws ArgumentError invert_semquad_parameters(
            ss, qt, pr_b, th0, dts, mk0, target_fn, [:Ra];
            advection=:skew, make_eta_for_pr=mk_for, make_buoy=mb0)

        # End-to-end L-BFGS initial-condition inversion with advection=:skew + H_half_life
        pr_ic = Params(; Ra=1.2e3, H=0.8, H_half_life=0.02, rho_heating=true,
                       eta_law=:expT, deta_T=2.0, bc=:free)
        mk_ic = _t4_make_eta_for(sq, pr_ic, lvs)
        th_true = [0.09 * sinpi(y) * cospi(x) for (x, y) in sq.coords]
        th_guess = 0.3 .* th_true
        tr_ic_obs = _t4_forward_traj(ss, qt, pr_ic, th_true, dts, mk_ic; advection=:skew)
        th_ic_obs = tr_ic_obs[2].theta
        tr_ic_0 = _t4_forward_traj(ss, qt, pr_ic, th_guess, dts, mk_ic; advection=:skew)
        mis0 = 0.5 * dot(tr_ic_0[2].theta .- th_ic_obs, M * (tr_ic_0[2].theta .- th_ic_obs))
        inv_ic = invert_semquad_initial_condition(
            ss, qt, pr_ic, th_ic_obs, dts, mk_ic;
            theta_init=th_guess, advection=:skew, snaps=2, maxiter=10,
            gtol=1.0e-10, adj_tol=1.0e-12, newton_tol=1.0e-12)
        @test inv_ic.misfit < 1.0e-2 * mis0
    end
end
