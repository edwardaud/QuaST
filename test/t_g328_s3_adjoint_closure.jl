# Gate G328 (Campaign S, Stage S3): Discrete Adjoint & Inversion Closure
#
# Verifies all 6 Stage S3 findings from `docs/dev/orthogonal_depth_audit_v2.md`:
#   (a) V2-P0-17: Steady-state adjoint `solve_semquad_adjoint_steady` includes
#                 `(d r_E / d theta_n)'` & mass-term cancellation for adiabatic
#                 heating, `k_fun(x,y,T)`, and `rho_cp`, while preserving
#                 single-step transient mode (`theta_n !== nothing`).
#   (b) V2-P0-18: Overflow-free softplus smooth floor (`eta_soft > 0`) and exact
#                 `sigmoid(t)` chain-rule derivatives across `deta_dT_at`,
#                 `deta_composite_at` (with Peierls), Drucker-Prager derivatives
#                 (plastic + double-clipped viscous branches), and full transient
#                 & steady discrete adjoint Taylor checks (with `eta_soft == 0`
#                 bitwise identity).
#   (c) V2-P0-19: Curved `:rotation` gauge (`PolarAnnulus` periodic) + viscous
#                 dissipation strictly separates `u_stokes` and `u_energy` across
#                 forward JVP, adjoint JTVP, and `_semquad_adj_eta_kernel`
#                 (both `:composite` and `:eta_field` via sensitivity & Revolve).
#   (d) V2-P1-19: Explicit `ArgumentError` guards in `semquad_adjoint_jtvp`
#                 (`advection`, `ev`, `ale_hooks`, `ux_mesh`, `make_elastic`,
#                 `deta_u_corr_fun`), `_validate_adjoint_physics` (`grain_active`,
#                 `comp_B`, `deta_C != 1`, time-dependent `eta_custom`), and
#                 `make_buoy` on `:Ra`/`:H` sensitivity & Revolve.
#   (e) V2-P1-20: Default `theta0`/`dt`/`dt_prev`/`heating_scale` inference from
#                 `adj.ctx` in `semquad_sensitivity_gradient` and unified
#                 `deta_T_fun === nothing` fallback across JVP, JTVP, and `:H`.
#   (f) V2-P2-04: `_adjoint_saddle_lu` extended shift ladder + solve residual
#                 verification and `_strong_wolfe_ls` domain-wall `Inf`/`NaN`
#                 safe bisection.

using Test
using LinearAlgebra
using SparseArrays
using QuaST

function _s3_taylor_check(f_eps::Function, g_adj::Float64;
                          eps_list::NTuple{3,Float64}=(1.0e-3, 5.0e-4, 2.5e-4),
                          e_c::Float64=1.0e-5)
    f0 = f_eps(0.0)
    errs = Float64[]
    for e in eps_list
        push!(errs, abs(f_eps(e) - f0 - e * g_adj))
    end
    ords = [log(errs[i] / max(errs[i + 1], 1.0e-30)) / log(eps_list[i] / eps_list[i + 1])
            for i in 1:(length(errs) - 1)]
    g_fd = (f_eps(e_c) - f_eps(-e_c)) / (2.0 * e_c)
    rel_g = abs(g_adj - g_fd) / max(abs(g_fd), 1.0e-12)
    return (g_fd=g_fd, rel_g=rel_g, errs=errs, ords=ords)
end

function _s3_make_eta_for(sq::SemQuad, pr::Params, lvs::Set{NTuple{3,Int}};
                          return_dT::Bool=true)
    g = sq.geom
    N = sq.N
    return (th, uf, pf) -> begin
        uxv = uf[1:N]; uzv = uf[(N + 1):(2 * N)]
        T_at = g isa CartesianBox ?
               ((x, y) -> semquad_base_T(pr, y) + QuaST._semquad_eval_at(sq, th, x, y, lvs)) :
               ((x, y) -> semquad_base_T(pr, g, x, y) + QuaST._semquad_eval_at(sq, th, x, y, lvs))
        h_at = g isa CartesianBox ? ((x, y) -> y) : ((x, y) -> height(g, x, y))
        mult_at = (x, y) -> (pr.eta_multiplier === nothing ? 1.0 : Float64(pr.eta_multiplier(x, y))) / pr.eta_ref
        if pr.eta_law === :composite
            ed_at = (x, y) -> semquad_strain_rate_at(sq, uxv, uzv, x, y, lvs)
            ef = (x, y) -> eta_composite_at(T_at(x, y), ed_at(x, y), h_at(x, y), pr)[1] * mult_at(x, y)
            dTf = return_dT ? ((x, y) -> deta_composite_at(T_at(x, y), ed_at(x, y), h_at(x, y), pr)[1] * mult_at(x, y)) : nothing
            def = (x, y, ed) -> deta_composite_at(T_at(x, y), ed, h_at(x, y), pr)[2] * mult_at(x, y)
            return (ef, dTf, def)
        else
            ef = (x, y) -> eta_at(T_at(x, y), h_at(x, y), pr)[1] * mult_at(x, y)
            dTf = return_dT ? ((x, y) -> deta_dT_at(T_at(x, y), h_at(x, y), pr) * mult_at(x, y)) : nothing
            return (ef, dTf, nothing)
        end
    end
end

# Fixed-point steady solve of `R_step(theta; theta_n=theta, dt=1e30) = 0` to tight tolerance.
function _s3_solve_steady(ss::SemStokes, qt::Quadtree, pr::Params,
                          make_eta::Function, th_init::Vector{Float64};
                          maxouter::Int=40, tol::Float64=1.0e-10)
    sq = ss.su
    N = sq.N
    th = copy(th_init)
    ux = zeros(Float64, N); uz = zeros(Float64, N); pv = zeros(Float64, ss.sp.N)
    conv_last = false
    dth_last = Inf
    for _ in 1:maxouter
        res = semquad_step_newton(ss, qt, pr, th, th, ux, uz, pv, make_eta;
                                  dt=1.0e30, dt_prev=1.0e30, firststep=true,
                                  latent_scheme=:lagged, linear=:direct,
                                  tol=1.0e-12, maxit=20)
        conv_last = res.converged
        dth_last = norm(res.theta .- th) / max(norm(res.theta), 1.0)
        th = res.theta; ux = res.ux; uz = res.uz; pv = res.pv
        conv_last && dth_last < tol && break
    end
    return (theta=th, ux=ux, uz=uz, pv=pv, converged=(conv_last && dth_last < tol))
end

function _s3_forward_traj(ss::SemStokes, qt::Quadtree, pr::Params,
                          th0::Vector{Float64}, dts::Vector{Float64},
                          make_eta::Function)
    N = ss.su.N
    ux = zeros(Float64, N); uz = zeros(Float64, N); pv = zeros(Float64, ss.sp.N)
    th_nm1 = copy(th0); th_n = copy(th0)
    traj = NamedTuple[]
    for (k, dt_k) in enumerate(dts)
        dt_p = k == 1 ? dt_k : dts[k - 1]
        res = semquad_step_newton(ss, qt, pr, th_nm1, th_n, ux, uz, pv, make_eta;
                                  dt=dt_k, dt_prev=dt_p, firststep=(k == 1),
                                  latent_scheme=:lagged, linear=:direct,
                                  tol=1.0e-13, maxit=20)
        push!(traj, (theta=copy(res.theta), ux=copy(res.ux), uz=copy(res.uz),
                     pv=copy(res.pv), dt=dt_k))
        th_nm1 = th_n
        th_n = res.theta
        ux = res.ux; uz = res.uz; pv = res.pv
    end
    return traj
end

@testset "Gate G328 (Stage S3): Discrete Adjoint & Inversion Closure" begin
    # -----------------------------------------------------------------------
    # (a) V2-P0-17: Steady-state adjoint lagged theta_n terms
    # -----------------------------------------------------------------------
    @testset "G328 (a) V2-P0-17 steady adjoint lagged theta_n (adiabatic, k_fun(T), rho_cp)" begin
        qt = Quadtree(0; Lx=1.0, cells_x=3, cells_y=3)
        ss = make_semstokes(qt, 2)
        sq = ss.su
        N = sq.N
        lvs = Set(qt.leaves)
        M = semquad_mass(sq)
        th_init = [0.08 * sinpi(y) * cospi(x) for (x, y) in sq.coords]
        z_u = zeros(Float64, 2 * N)
        z_p = zeros(Float64, ss.sp.N)

        H_lat = (x, y) -> 0.5 * cospi(x)
        steady_cases = [
            ("adiabatic Di=0.5",
             ra -> Params(; Ra=ra, H_fun=H_lat, eta_law=:expT, deta_T=3.0, Di=0.5,
                          heating_adiabatic=true, bc=:free)),
            ("k_fun(x,y,T)=1+0.5T",
             ra -> Params(; Ra=ra, H_fun=H_lat, eta_law=:expT, deta_T=2.0,
                          k_fun=(x, y, T) -> 1.0 + 0.5 * T, bc=:free)),
            ("rho_cp=true",
             ra -> Params(; Ra=ra, H_fun=H_lat, Twall_bot=0.7, eta_law=:expT, deta_T=2.0,
                          rho_cp=true, bc=:free)),
        ]
        Ra0 = 500.0
        for (label, pr_of_ra) in steady_cases
            pr0 = pr_of_ra(Ra0)
            mk0 = _s3_make_eta_for(sq, pr0, lvs)
            st0 = _s3_solve_steady(ss, qt, pr0, mk0, th_init)
            @test st0.converged
            @test norm(st0.ux) > 0.1
            adj = solve_semquad_adjoint_steady(
                ss, qt, pr0, st0.theta, st0.ux, st0.uz, st0.pv, mk0,
                z_u, z_p, M * st0.theta; tol=1.0e-12)
            @test adj.rel < 1.0e-10
            g_Ra = semquad_sensitivity_gradient(ss, qt, pr0, st0, adj, mk0, :Ra)
            tc = _s3_taylor_check(e -> begin
                pr_e = pr_of_ra(Ra0 + e)
                st_e = _s3_solve_steady(ss, qt, pr_e, _s3_make_eta_for(sq, pr_e, lvs), st0.theta)
                0.5 * dot(st_e.theta, M * st_e.theta)
            end, g_Ra; eps_list=(2.0, 1.0, 0.5), e_c=1.0e-2)
            @test tc.rel_g < 1.0e-6
            @test all(o -> o > 1.9, tc.ords)
        end

        # Single-step transient mode (`theta_n !== nothing, dt < 1e20`) stays exact
        # without wrongly activating `steady_thn`.
        pr_ad = Params(; Ra=Ra0, eta_law=:expT, deta_T=3.0, Di=0.5,
                       heating_adiabatic=true, bc=:free)
        mk_ad = _s3_make_eta_for(sq, pr_ad, lvs)
        dt1 = 0.01
        st1 = semquad_step_newton(ss, qt, pr_ad, th_init, th_init,
                                  zeros(N), zeros(N), zeros(ss.sp.N), mk_ad;
                                  dt=dt1, dt_prev=dt1, firststep=true,
                                  latent_scheme=:lagged, linear=:direct, tol=1.0e-13, maxit=15)
        adj1 = solve_semquad_adjoint_steady(
            ss, qt, pr_ad, st1.theta, st1.ux, st1.uz, st1.pv, mk_ad,
            z_u, z_p, M * st1.theta;
            theta_n=th_init, theta_nm1=th_init, dt=dt1, dt_prev=dt1, firststep=true,
            tol=1.0e-12)
        g1 = semquad_sensitivity_gradient(ss, qt, pr_ad, st1, adj1, mk_ad, :Ra; theta0=th_init)
        tc1 = _s3_taylor_check(e -> begin
            pr_e = Params(; Ra=Ra0 + e, eta_law=:expT, deta_T=3.0, Di=0.5,
                          heating_adiabatic=true, bc=:free)
            r_e = semquad_step_newton(ss, qt, pr_e, th_init, th_init,
                                      zeros(N), zeros(N), zeros(ss.sp.N),
                                      _s3_make_eta_for(sq, pr_e, lvs);
                                      dt=dt1, dt_prev=dt1, firststep=true,
                                      latent_scheme=:lagged, linear=:direct,
                                      tol=1.0e-13, maxit=15)
            0.5 * dot(r_e.theta, M * r_e.theta)
        end, g1; eps_list=(10.0, 5.0, 2.5))
        @test tc1.rel_g < 1.0e-6
        @test all(o -> o > 1.9, tc1.ords)
    end

    # -----------------------------------------------------------------------
    # (b) V2-P0-18: Smooth viscosity floor `eta_soft > 0` derivatives & adjoints
    # -----------------------------------------------------------------------
    @testset "G328 (b) V2-P0-18 smooth viscosity floor eta_soft > 0 exact derivatives & adjoints" begin
        hfd = 1.0e-7

        # 1. Input validation guards & overflow-free softplus beyond t = 50
        @test_throws ArgumentError Params(; Ra=1.0e3, eta_soft=-0.01)
        @test_throws ArgumentError Params(; Ra=1.0e3, eta_soft=Inf)
        @test_throws ArgumentError Params(; Ra=1.0e3, eta_soft=NaN)
        @test_throws ArgumentError MaterialSpec(; name="bad", eta_soft=-0.1)
        @test_throws ArgumentError MaterialSpec(; name="bad", eta_soft=Inf)

        pr_big = Params(; Ra=1.0e3, eta_law=:expT, deta_T=20.0,
                        eta_min=0.1, eta_max=100.0, eta_soft=0.05)
        # At T = -1.0, raw = 20.0 => t = (20.0 - 0.1)/0.05 = 398 >> 50!
        e_big, _ = eta_at(-1.0, 0.5, pr_big)
        @test e_big > 19.99 && abs(e_big - 20.0) < 1.0e-12
        # MaterialSpec _clip_spec_eta consistency
        sp_soft = MaterialSpec(; name="soft", eta_min=0.1, eta_max=100.0, eta_soft=0.05)
        for rv in (-0.2, 0.1, 0.35, 20.0, 150.0)
            @test QuaST._clip_spec_eta(rv, sp_soft) ≈ QuaST._clip_eta(rv, pr_big)[1] rtol=1.0e-14 atol=1.0e-14
        end

        # 2. Bitwise identity when eta_soft == 0.0
        pr_hard = Params(; Ra=1.0e3, eta_law=:expT, deta_T=20.0,
                         eta_min=0.1, eta_max=5.0, eta_soft=0.0)
        @test eta_at(0.95, 0.5, pr_hard) === (0.1, true)
        @test deta_dT_at(0.95, 0.5, pr_hard) === 0.0
        @test eta_at(-0.8, 0.5, pr_hard) === (5.0, true)
        @test deta_dT_at(-0.8, 0.5, pr_hard) === 0.0
        @test deta_dT_at(0.3, 0.5, pr_hard) === (-log(20.0) * exp(-log(20.0) * 0.3))

        # 3. Pointwise FD across all 4 regimes for :expT, :expTz, :arrhenius
        for pr_t in (
            Params(; Ra=1.0e3, eta_law=:expT, deta_T=20.0, eta_min=0.1, eta_max=10.0, eta_soft=0.05),
            Params(; Ra=1.0e3, eta_law=:expTz, eta_b=4.0, eta_c=2.0, eta_min=0.1, eta_max=10.0, eta_soft=0.05),
            Params(; Ra=1.0e3, eta_law=:arrhenius, eta_E=5.0, eta_T0=0.4, eta_min=0.2, eta_max=10.0, eta_soft=0.08),
        )
            for T_test in (0.98, 0.78, 0.35, -0.35, -1.2)
                d_an = deta_dT_at(T_test, 0.4, pr_t)
                e_p = eta_at(T_test + hfd, 0.4, pr_t)[1]
                e_m = eta_at(T_test - hfd, 0.4, pr_t)[1]
                d_fd = (e_p - e_m) / (2.0 * hfd)
                @test abs(d_an - d_fd) <= 1.0e-8 * max(abs(d_fd), 1.0)
            end
        end

        # 4. Pointwise FD for :composite (:isostress & :isostrain, with & without Peierls n_P=2 and n_P=0)
        comp_prs = (
            Params(; Ra=1.0e3, eta_law=:composite, comp_rule=:isostress, eta_T0=0.5,
                   comp_Ad=1.0, comp_Ed=3.0, comp_As=0.6, comp_Es=2.5, comp_n=3.0,
                   eta_min=0.15, eta_max=8.0, eta_soft=0.06),
            Params(; Ra=1.0e3, eta_law=:composite, comp_rule=:isostrain, eta_T0=0.5,
                   comp_Ad=1.0, comp_Ed=3.0, comp_As=0.6, comp_Es=2.5, comp_n=3.0,
                   eta_min=0.15, eta_max=8.0, eta_soft=0.06),
            Params(; Ra=1.0e3, eta_law=:composite, comp_rule=:isostress, eta_T0=0.5,
                   comp_Ad=0.5, comp_Ed=2.5, comp_As=0.4, comp_Es=2.0, comp_n=3.0,
                   peierls_A=2.0, peierls_E=3.0, peierls_sigma=4.0, peierls_n=2.0,
                   eta_min=0.12, eta_max=8.0, eta_soft=0.05),
            Params(; Ra=1.0e3, eta_law=:composite, comp_rule=:isostress, eta_T0=0.5,
                   comp_Ad=0.5, comp_Ed=2.5, comp_As=0.4, comp_Es=2.0, comp_n=3.0,
                   peierls_A=2.0, peierls_E=3.0, peierls_sigma=1.5, peierls_n=0.0,
                   eta_min=0.12, eta_max=8.0, eta_soft=0.05),
        )
        for pr_c in comp_prs
            for (T_test, ed_test) in ((0.95, 5.0), (0.65, 1.5), (0.25, 0.2), (-0.1, 0.05))
                dT_an, de_an = deta_composite_at(T_test, ed_test, 0.4, pr_c)
                dT_fd = (eta_composite_at(T_test + hfd, ed_test, 0.4, pr_c)[1] -
                         eta_composite_at(T_test - hfd, ed_test, 0.4, pr_c)[1]) / (2.0 * hfd)
                de_fd = (eta_composite_at(T_test, ed_test + hfd, 0.4, pr_c)[1] -
                         eta_composite_at(T_test, ed_test - hfd, 0.4, pr_c)[1]) / (2.0 * hfd)
                @test abs(dT_an - dT_fd) <= 1.0e-7 * max(abs(dT_fd), 1.0)
                @test abs(de_an - de_fd) <= 1.0e-7 * max(abs(de_fd), 1.0)
            end
        end

        # 5. Pointwise FD for Drucker-Prager derivatives with eta_soft > 0
        #    (both plastic yielded branch AND double-clipped viscous branch!)
        for yd in (0.0, 0.05)
            pr_dp = Params(; Ra=1.0e3, eta_law=:expT, deta_T=12.0,
                           yield_c=0.4, yield_phi=0.3, yield_damper=yd,
                           weak_f=0.5, weak_eps_ref=1.0,
                           eta_min=0.15, eta_max=8.0, eta_soft=0.05)
            # Plastic branch (high edot -> eta_pl < eta_v) AND viscous branch (low edot -> eta_pl > eta_v)
            for (T_t, ed_t, p_t, ch_t) in (
                (0.2, 4.0, 0.5, 0.4),   # plastic, raw < eta_min
                (0.2, 1.0, 0.8, 0.4),   # plastic, raw near eta_min
                (0.8, 0.05, 1.0, 0.4),  # viscous, double-clipped near eta_min!
                (0.3, 0.05, 1.0, 0.4),  # viscous, above eta_min
            )
                dT_an = semquad_dp_deta_T(T_t, 0.5, ed_t, p_t, ch_t, pr_dp)
                de_an = semquad_deta_dp_eps(T_t, 0.5, ed_t, p_t, ch_t, pr_dp)
                dp_an = semquad_deta_dp(T_t, 0.5, ed_t, p_t, ch_t, pr_dp)
                dc_an = semquad_deta_chi(T_t, 0.5, ed_t, p_t, ch_t, pr_dp)
                dT_fd = (semquad_visco_plastic_eta(T_t + hfd, 0.5, ed_t, p_t, ch_t, pr_dp) -
                         semquad_visco_plastic_eta(T_t - hfd, 0.5, ed_t, p_t, ch_t, pr_dp)) / (2.0 * hfd)
                de_fd = (semquad_visco_plastic_eta(T_t, 0.5, ed_t + hfd, p_t, ch_t, pr_dp) -
                         semquad_visco_plastic_eta(T_t, 0.5, ed_t - hfd, p_t, ch_t, pr_dp)) / (2.0 * hfd)
                dp_fd = (semquad_visco_plastic_eta(T_t, 0.5, ed_t, p_t + hfd, ch_t, pr_dp) -
                         semquad_visco_plastic_eta(T_t, 0.5, ed_t, p_t - hfd, ch_t, pr_dp)) / (2.0 * hfd)
                dc_fd = (semquad_visco_plastic_eta(T_t, 0.5, ed_t, p_t, ch_t + hfd, pr_dp) -
                         semquad_visco_plastic_eta(T_t, 0.5, ed_t, p_t, ch_t - hfd, pr_dp)) / (2.0 * hfd)
                @test abs(dT_an - dT_fd) <= 1.0e-7 * max(abs(dT_fd), 1.0)
                @test abs(de_an - de_fd) <= 1.0e-7 * max(abs(de_fd), 1.0)
                @test abs(dp_an - dp_fd) <= 1.0e-7 * max(abs(dp_fd), 1.0)
                @test abs(dc_an - dc_fd) <= 1.0e-7 * max(abs(dc_fd), 1.0)
            end
        end

        # 6. Exact probe D2 reproduction: 3-step transient & steady adjoint with
        #    eta_soft=0.05, eta_min=0.1, deta_T=20.0 (previously 77.31% error!)
        qt = Quadtree(0; Lx=1.0, cells_x=3, cells_y=3)
        ss = make_semstokes(qt, 2)
        sq = ss.su
        N = sq.N
        lvs = Set(qt.leaves)
        M = semquad_mass(sq)
        th0 = [0.12 * sinpi(y) * cospi(x) for (x, y) in sq.coords]
        dts = [0.005, 0.005, 0.005]
        z_u = zeros(Float64, 2 * N); z_p = zeros(Float64, ss.sp.N); z_t = zeros(Float64, N)

        pr_s = Params(; Ra=1.5e3, H=0.4, eta_law=:expT, deta_T=20.0,
                      eta_min=0.1, eta_soft=0.05, bc=:free)
        mk_s = _s3_make_eta_for(sq, pr_s, lvs)
        tr_s = _s3_forward_traj(ss, qt, pr_s, th0, dts, mk_s)
        adj_s = solve_semquad_adjoint_transient(
            ss, qt, pr_s, th0, tr_s, mk_s,
            [z_u, z_u, z_u], [z_p, z_p, z_p], [z_t, z_t, M * tr_s[3].theta];
            tol=1.0e-12)
        g_th0_dir = [sinpi(y) * sinpi(x) for (x, y) in sq.coords]
        tc_th0 = _s3_taylor_check(e -> begin
            tr_e = _s3_forward_traj(ss, qt, pr_s, th0 .+ e .* g_th0_dir, dts, mk_s)
            0.5 * dot(tr_e[3].theta, M * tr_e[3].theta)
        end, dot(adj_s.grad_theta0, g_th0_dir))
        @test tc_th0.rel_g < 1.0e-6
        @test all(o -> o > 1.9, tc_th0.ords)

        g_H_s = semquad_sensitivity_gradient(ss, qt, pr_s, tr_s, adj_s.adjoints, mk_s, :H; theta0=th0)
        tc_H_s = _s3_taylor_check(e -> begin
            pr_e = Params(; Ra=1.5e3, H=0.4 + e, eta_law=:expT, deta_T=20.0,
                          eta_min=0.1, eta_soft=0.05, bc=:free)
            tr_e = _s3_forward_traj(ss, qt, pr_e, th0, dts, _s3_make_eta_for(sq, pr_e, lvs))
            0.5 * dot(tr_e[3].theta, M * tr_e[3].theta)
        end, g_H_s)
        @test tc_H_s.rel_g < 1.0e-6
        @test all(o -> o > 1.9, tc_H_s.ords)

        # Also test `:composite` with `eta_soft > 0`
        pr_cs = Params(; Ra=1.5e3, eta_law=:composite, comp_rule=:isostress, eta_T0=0.5,
                       comp_Ad=1.0, comp_Ed=3.0, comp_As=0.6, comp_Es=2.5, comp_n=3.0,
                       eta_min=0.2, eta_soft=0.05, bc=:free)
        mk_cs = _s3_make_eta_for(sq, pr_cs, lvs)
        tr_cs = _s3_forward_traj(ss, qt, pr_cs, th0, [0.005, 0.005], mk_cs)
        adj_cs = solve_semquad_adjoint_transient(
            ss, qt, pr_cs, th0, tr_cs, mk_cs,
            [z_u, z_u], [z_p, z_p], [z_t, M * tr_cs[2].theta]; tol=1.0e-12)
        g_Ra_cs = semquad_sensitivity_gradient(ss, qt, pr_cs, tr_cs, adj_cs.adjoints, mk_cs, :Ra; theta0=th0)
        tc_cs = _s3_taylor_check(e -> begin
            pr_e = Params(; Ra=1.5e3 + e, eta_law=:composite, comp_rule=:isostress, eta_T0=0.5,
                          comp_Ad=1.0, comp_Ed=3.0, comp_As=0.6, comp_Es=2.5, comp_n=3.0,
                          eta_min=0.2, eta_soft=0.05, bc=:free)
            tr_e = _s3_forward_traj(ss, qt, pr_e, th0, [0.005, 0.005], _s3_make_eta_for(sq, pr_e, lvs))
            0.5 * dot(tr_e[2].theta, M * tr_e[2].theta)
        end, g_Ra_cs; eps_list=(10.0, 5.0, 2.5))
        @test tc_cs.rel_g < 1.0e-6
        @test all(o -> o > 1.9, tc_cs.ords)
    end

    # -----------------------------------------------------------------------
    # (c) V2-P0-19: Curved `:rotation` gauge + viscous dissipation (`u_stokes` vs `u_energy`)
    # -----------------------------------------------------------------------
    @testset "G328 (c) V2-P0-19 PolarAnnulus :rotation gauge + dissipation (:composite & :eta_field)" begin
        qt_a = Quadtree(0; cells_x=2, cells_y=8, seam=:periodic)
        g_pa = PolarAnnulus(1.22, 2.22, 2.0 * pi; seam=:periodic)
        ss_a = make_semstokes(qt_a, 2; geom=g_pa)
        sq_a = ss_a.su
        N_a = sq_a.N
        lvs_a = Set(qt_a.leaves)
        M_a = semquad_mass(sq_a)
        th0_a = [0.12 * sinpi(height(g_pa, x, y)) * (0.6 * cos(2.0 * atan(y, x)) + 0.4 * sin(3.0 * atan(y, x)))
                 for (x, y) in sq_a.coords]
        z_ua = zeros(Float64, 2 * N_a); z_pa = zeros(Float64, ss_a.sp.N); z_ta = zeros(Float64, N_a)

        # 1. `:composite` + `Di=0.5, heating_dissipation=true` (previously 34.42% error!)
        pr_ac = Params(; Ra=1.5e3, eta_law=:composite, comp_rule=:isostress, eta_T0=0.5,
                       comp_Ad=1.0, comp_Ed=2.0, comp_As=0.5, comp_Es=1.5, comp_n=3.0,
                       deviatoric=true, Di=0.5, heating_dissipation=true, bc=:free)
        mk_ac = _s3_make_eta_for(sq_a, pr_ac, lvs_a)
        dts_a = [0.005, 0.005]
        tr_ac = _s3_forward_traj(ss_a, qt_a, pr_ac, th0_a, dts_a, mk_ac)
        adj_ac = solve_semquad_adjoint_transient(
            ss_a, qt_a, pr_ac, th0_a, tr_ac, mk_ac,
            [z_ua, z_ua], [z_pa, z_pa], [z_ta, M_a * tr_ac[2].theta]; tol=1.0e-12)
        @test adj_ac.adjoints[2].ctx.sys.gauge === :rotation

        # Verify exact `<Jv, w> == <v, J'w>` on the `:rotation` gauge state
        ctx_r = adj_ac.adjoints[2].ctx
        u_s_r = QuaST._semquad_unproject_gauge(vcat(tr_ac[2].ux, tr_ac[2].uz), sq_a,
                                               ctx_r.sys.gauge, ctx_r.sys.gauge_dof)
        Mx_a, Mz_a = QuaST._semquad_mapped_buoyancy_masses(sq_a, pr_ac)
        nd_a = ctx_r.nf + ctx_r.nfp + ctx_r.nt
        vr = [sin(1.3 * i) for i in 1:nd_a]
        wr = [cos(2.1 * i + 0.5) for i in 1:nd_a]
        Jv_a = QuaST.semquad_step_jvp(ctx_r, tr_ac[2].theta, u_s_r, vr, Mz_a;
                                      N=N_a, sq=sq_a, q=ss_a.q, pr=pr_ac, Mv_x=Mx_a)
        JTw_a = semquad_adjoint_jtvp(ctx_r, tr_ac[2].theta, u_s_r, wr, Mz_a;
                                     N=N_a, sq=sq_a, q=ss_a.q, pr=pr_ac, Mv_x=Mx_a)
        @test abs(dot(Jv_a, wr) - dot(vr, JTw_a)) / max(abs(dot(Jv_a, wr)), 1.0e-30) < 1.0e-13

        g_Ra_ac = semquad_sensitivity_gradient(ss_a, qt_a, pr_ac, tr_ac, adj_ac.adjoints,
                                               mk_ac, :Ra; theta0=th0_a)
        tc_ac = _s3_taylor_check(e -> begin
            pr_e = Params(; Ra=1.5e3 + e, eta_law=:composite, comp_rule=:isostress, eta_T0=0.5,
                          comp_Ad=1.0, comp_Ed=2.0, comp_As=0.5, comp_Es=1.5, comp_n=3.0,
                          deviatoric=true, Di=0.5, heating_dissipation=true, bc=:free)
            tr_e = _s3_forward_traj(ss_a, qt_a, pr_e, th0_a, dts_a, _s3_make_eta_for(sq_a, pr_e, lvs_a))
            0.5 * dot(tr_e[2].theta, M_a * tr_e[2].theta)
        end, g_Ra_ac; eps_list=(10.0, 5.0, 2.5))
        @test tc_ac.rel_g < 1.0e-6
        @test all(o -> o > 1.9, tc_ac.ords)

        # 2. `:eta_field` on `PolarAnnulus(periodic)` + `Di=0.5, heating_dissipation=true`
        #    (previously -159.8% WRONG SIGN!) via both `semquad_sensitivity_gradient` & Revolve
        pr_ae = Params(; Ra=1.5e3, eta_law=:expT, deta_T=3.0, deviatoric=true,
                       Di=0.5, heating_dissipation=true, bc=:free)
        d_eta = [0.4 + 0.3 * sin(2.0 * atan(y, x)) * sinpi(height(g_pa, x, y))
                 for (x, y) in sq_a.coords]
        mk_ae_eps(e) = (th, uf, pf) -> begin
            T_at = (x, y) -> semquad_base_T(pr_ae, g_pa, x, y) + QuaST._semquad_eval_at(sq_a, th, x, y, lvs_a)
            ef = (x, y) -> eta_at(T_at(x, y), height(g_pa, x, y), pr_ae)[1] +
                           e * QuaST._semquad_eval_at(sq_a, d_eta, x, y, lvs_a)
            dTf = (x, y) -> deta_dT_at(T_at(x, y), height(g_pa, x, y), pr_ae)
            return (ef, dTf, nothing)
        end
        mk_ae0 = mk_ae_eps(0.0)
        tr_ae = _s3_forward_traj(ss_a, qt_a, pr_ae, th0_a, dts_a, mk_ae0)
        adj_ae = solve_semquad_adjoint_transient(
            ss_a, qt_a, pr_ae, th0_a, tr_ae, mk_ae0,
            [z_ua, z_ua], [z_pa, z_pa], [z_ta, M_a * tr_ae[2].theta]; tol=1.0e-12)
        g_ef = semquad_sensitivity_gradient(ss_a, qt_a, pr_ae, tr_ae, adj_ae.adjoints,
                                            mk_ae0, :eta_field; theta0=th0_a)
        rev_ae = solve_semquad_adjoint_revolve(
            ss_a, qt_a, pr_ae, th0_a, dts_a, mk_ae0,
            (n, st) -> (z_ua, z_pa, n == 2 ? (M_a * st.theta) : z_ta);
            snaps=2, sens_params=[:eta_field], tol=1.0e-12)
        @test norm(rev_ae.sens[:eta_field] .- g_ef) / max(norm(g_ef), 1.0e-12) < 1.0e-10
        tc_ef = _s3_taylor_check(e -> begin
            tr_e = _s3_forward_traj(ss_a, qt_a, pr_ae, th0_a, dts_a, mk_ae_eps(e))
            0.5 * dot(tr_e[2].theta, M_a * tr_e[2].theta)
        end, dot(g_ef, d_eta))
        @test tc_ef.rel_g < 1.0e-6
        @test all(o -> o > 1.9, tc_ef.ords)
    end

    # -----------------------------------------------------------------------
    # (d) V2-P1-19: Explicit adjoint physics & ctx guards
    # -----------------------------------------------------------------------
    @testset "G328 (d) V2-P1-19 explicit adjoint physics & ctx guards" begin
        qt = Quadtree(0; Lx=1.0, cells_x=2, cells_y=2)
        ss = make_semstokes(qt, 2)
        sq = ss.su
        N = sq.N
        lvs = Set(qt.leaves)
        M = semquad_mass(sq)
        pr_ok = Params(; Ra=1.0e3, eta_law=:expT, deta_T=2.0, bc=:free)
        mk_ok = _s3_make_eta_for(sq, pr_ok, lvs)
        th = [0.1 * sinpi(y) * cospi(x) for (x, y) in sq.coords]
        uf = zeros(Float64, 2 * N); pf = zeros(Float64, ss.sp.N)
        Mv = buoyancy_mass_matrix(sq, pr_ok)

        # 1. `semquad_adjoint_jtvp` refuses ctx built with moving-mesh ALE or a
        #    bare `make_elastic` lacking `make_elastic_adj` (EV, implicit latent
        #    heat, 4-block weakening, and Maxwell/VEP factories were lifted and
        #    verified in Stage V4, G341).
        for (lbl, kw) in (
            ("ale_hooks", (ale_hooks=QuaST._NewtonALEHooks((ux, uz) -> (zeros(N), zeros(N)),
                                                           (ux, uz, dux, duz) -> (zeros(N), zeros(N))),)),
            ("make_elastic", (make_elastic=(t, u, p, c) -> (zeros(N), zeros(N), zeros(N)),)),
        )
            ctx_bad = QuaST._semquad_step_residual_ctx(
                ss, qt, pr_ok, th, th, th, uf, pf, mk_ok, lvs;
                dt=0.01, dt_prev=0.01, firststep=true, latent_scheme=:lagged,
                use_mg=false, kw...)
            lam_bad = ones(Float64, ctx_bad.nf + ctx_bad.nfp + ctx_bad.nt)
            @test_throws ArgumentError semquad_adjoint_jtvp(
                ctx_bad, th, uf, lam_bad, Mv; N=N, sq=sq, q=ss.q, pr=pr_ok)
        end

        # 2. Stage T4 (G333) lifted frozen grain_m>0, comp_B!=0, deta_C!=1, and
        #    time-dep eta_custom(x,y,t); missing deta_T_fun with grain_m>0 or
        #    deta_C!=1 on T-dependent eta_law is STILL explicitly refused!
        pr_grain = Params(; Ra=1.0e3, eta_law=:composite, eta_T0=0.5,
                          comp_Ad=1.0, comp_Ed=2.0, comp_As=0.5, comp_Es=1.5, comp_n=3.0,
                          grain_m=3.0)
        @test QuaST._validate_adjoint_physics(pr_grain) === nothing
        @test_throws ArgumentError QuaST._validate_adjoint_deta_T(pr_grain, nothing)

        pr_dC = Params(; Ra=1.0e3, eta_law=:expT, deta_T=2.0, deta_C=5.0)
        @test QuaST._validate_adjoint_physics(pr_dC) === nothing
        @test_throws ArgumentError QuaST._validate_adjoint_deta_T(pr_dC, nothing)

        pr_ec_xy = Params(; Ra=1.0e3, eta_custom=(x, y) -> 1.0 + 0.1 * y)
        @test QuaST._validate_adjoint_physics(pr_ec_xy) === nothing

        # 3. `make_buoy !== nothing` refused on `:Ra` / `:H` (allowed on `:eta_field`)
        mk_b = th_ -> ((x, y) -> 100.0 * QuaST._semquad_eval_at(sq, th_, x, y, lvs),
                       (x, y) -> 100.0)
        st_b = semquad_step_newton(ss, qt, pr_ok, th, th,
                                   zeros(N), zeros(N), zeros(ss.sp.N), mk_ok;
                                   dt=0.01, dt_prev=0.01, firststep=true,
                                   make_buoy=mk_b, latent_scheme=:lagged,
                                   linear=:direct, tol=1.0e-12, maxit=15)
        adj_b = solve_semquad_adjoint_steady(
            ss, qt, pr_ok, st_b.theta, st_b.ux, st_b.uz, st_b.pv, mk_ok,
            zeros(2 * N), zeros(ss.sp.N), M * st_b.theta;
            theta_n=th, theta_nm1=th, dt=0.01, make_buoy=mk_b, tol=1.0e-12)
        @test_throws ArgumentError semquad_sensitivity_gradient(
            ss, qt, pr_ok, st_b, adj_b, mk_ok, :Ra; make_buoy=mk_b)
        @test_throws ArgumentError semquad_sensitivity_gradient(
            ss, qt, pr_ok, st_b, adj_b, mk_ok, :H; make_buoy=mk_b)
        g_ef_b = semquad_sensitivity_gradient(
            ss, qt, pr_ok, st_b, adj_b, mk_ok, :eta_field; make_buoy=mk_b)
        @test length(g_ef_b) == N && all(isfinite, g_ef_b)
        @test_throws ArgumentError solve_semquad_adjoint_revolve(
            ss, qt, pr_ok, th, [0.01], mk_ok,
            (n, st) -> (zeros(2 * N), zeros(ss.sp.N), M * st.theta);
            make_buoy=mk_b, sens_params=[:Ra])
        @test_throws ArgumentError solve_semquad_adjoint_revolve(
            ss, qt, pr_ok, th, [0.01], mk_ok,
            (n, st) -> (zeros(2 * N), zeros(ss.sp.N), M * st.theta);
            make_buoy=mk_b, sens_params=[:H])
    end

    # -----------------------------------------------------------------------
    # (e) V2-P1-20: Default `theta0`/`dt` inference & unified `deta_T_fun === nothing`
    # -----------------------------------------------------------------------
    @testset "G328 (e) V2-P1-20 default theta0/dt inference & deta_T_fun === nothing parity" begin
        qt = Quadtree(0; Lx=1.0, cells_x=3, cells_y=3)
        ss = make_semstokes(qt, 2)
        sq = ss.su
        N = sq.N
        lvs = Set(qt.leaves)
        M = semquad_mass(sq)
        th0 = [0.10 * sinpi(y) * cospi(x) for (x, y) in sq.coords]
        z_u = zeros(Float64, 2 * N); z_p = zeros(Float64, ss.sp.N); z_t = zeros(Float64, N)

        # 1. Omitting `theta0` in multi-step `semquad_sensitivity_gradient` matches explicit `theta0`
        pr_m = Params(; Ra=1.5e3, H=0.5, eta_law=:expT, deta_T=3.0, bc=:free)
        mk_m = _s3_make_eta_for(sq, pr_m, lvs)
        dts = [0.004, 0.006, 0.005]
        tr_m = _s3_forward_traj(ss, qt, pr_m, th0, dts, mk_m)
        adj_m = solve_semquad_adjoint_transient(
            ss, qt, pr_m, th0, tr_m, mk_m,
            [z_u, z_u, z_u], [z_p, z_p, z_p], [z_t, z_t, M * tr_m[3].theta]; tol=1.0e-12)
        for p_sym in (:Ra, :H, :Twall_bot)
            g_expl = semquad_sensitivity_gradient(ss, qt, pr_m, tr_m, adj_m.adjoints,
                                                  mk_m, p_sym; theta0=th0)
            g_auto = semquad_sensitivity_gradient(ss, qt, pr_m, tr_m, adj_m.adjoints,
                                                  mk_m, p_sym)
            @test abs(g_auto - g_expl) <= 1.0e-13 * max(abs(g_expl), 1.0)
        end

        # 2. Single-step state WITHOUT `:dt` field recovers `dt` & `theta0` from `adj.ctx`
        st_nodt = (theta=tr_m[1].theta, ux=tr_m[1].ux, uz=tr_m[1].uz, pv=tr_m[1].pv)
        adj_1 = solve_semquad_adjoint_steady(
            ss, qt, pr_m, st_nodt.theta, st_nodt.ux, st_nodt.uz, st_nodt.pv, mk_m,
            z_u, z_p, M * st_nodt.theta;
            theta_n=th0, theta_nm1=th0, dt=dts[1], dt_prev=dts[1], firststep=true,
            tol=1.0e-12)
        g_nodt = semquad_sensitivity_gradient(ss, qt, pr_m, st_nodt, adj_1, mk_m, :Ra)
        g_withdt = semquad_sensitivity_gradient(ss, qt, pr_m, tr_m[1], adj_1, mk_m, :Ra; theta0=th0)
        @test abs(g_nodt - g_withdt) <= 1.0e-13 * max(abs(g_withdt), 1.0)

        # 3. `deta_T_fun === nothing` matches explicit `deta_T_fun` across JVP, JTVP,
        #    dissipation, `eta_multiplier`, `eta_ref`, and `:H` sensitivity + Revolve!
        pr_u = Params(; Ra=1.5e3, H=0.6, eta_law=:expT, deta_T=4.0,
                      eta_multiplier=(x, y) -> 1.0 + 0.25 * x, eta_ref=2.0,
                      Di=0.3, heating_dissipation=true, deviatoric=true, bc=:free)
        mk_expl = _s3_make_eta_for(sq, pr_u, lvs; return_dT=true)
        mk_none = _s3_make_eta_for(sq, pr_u, lvs; return_dT=false)
        tr_u = _s3_forward_traj(ss, qt, pr_u, th0, [0.005, 0.005], mk_expl)
        uf_u = vcat(tr_u[2].ux, tr_u[2].uz)
        ctx_e = QuaST._semquad_step_residual_ctx(
            ss, qt, pr_u, th0, tr_u[1].theta, tr_u[2].theta, uf_u, tr_u[2].pv,
            mk_expl, lvs; dt=0.005, dt_prev=0.005, firststep=false,
            latent_scheme=:lagged, use_mg=false)
        ctx_n = QuaST._semquad_step_residual_ctx(
            ss, qt, pr_u, th0, tr_u[1].theta, tr_u[2].theta, uf_u, tr_u[2].pv,
            mk_none, lvs; dt=0.005, dt_prev=0.005, firststep=false,
            latent_scheme=:lagged, use_mg=false)
        @test ctx_n.deta_T_fun === nothing
        Mv_u = buoyancy_mass_matrix(sq, pr_u)
        nd_u = ctx_e.nf + ctx_e.nfp + ctx_e.nt
        v_u = [sin(1.1 * i) for i in 1:nd_u]
        w_u = [cos(1.9 * i) for i in 1:nd_u]
        Jv_e = QuaST.semquad_step_jvp(ctx_e, tr_u[2].theta, uf_u, v_u, Mv_u;
                                      N=N, sq=sq, q=ss.q, pr=pr_u)
        Jv_n = QuaST.semquad_step_jvp(ctx_n, tr_u[2].theta, uf_u, v_u, Mv_u;
                                      N=N, sq=sq, q=ss.q, pr=pr_u)
        JTw_e = semquad_adjoint_jtvp(ctx_e, tr_u[2].theta, uf_u, w_u, Mv_u;
                                     N=N, sq=sq, q=ss.q, pr=pr_u)
        JTw_n = semquad_adjoint_jtvp(ctx_n, tr_u[2].theta, uf_u, w_u, Mv_u;
                                     N=N, sq=sq, q=ss.q, pr=pr_u)
        @test norm(Jv_n .- Jv_e) / max(norm(Jv_e), 1.0e-30) < 1.0e-13
        @test norm(JTw_n .- JTw_e) / max(norm(JTw_e), 1.0e-30) < 1.0e-13
        @test abs(dot(Jv_n, w_u) - dot(v_u, JTw_n)) / max(abs(dot(Jv_n, w_u)), 1.0e-30) < 1.0e-13

        adj_e = solve_semquad_adjoint_transient(
            ss, qt, pr_u, th0, tr_u, mk_expl,
            [z_u, z_u], [z_p, z_p], [z_t, M * tr_u[2].theta]; tol=1.0e-12)
        adj_n = solve_semquad_adjoint_transient(
            ss, qt, pr_u, th0, tr_u, mk_none,
            [z_u, z_u], [z_p, z_p], [z_t, M * tr_u[2].theta]; tol=1.0e-12)
        gH_e = semquad_sensitivity_gradient(ss, qt, pr_u, tr_u, adj_e.adjoints, mk_expl, :H)
        gH_n = semquad_sensitivity_gradient(ss, qt, pr_u, tr_u, adj_n.adjoints, mk_none, :H)
        rev_n = solve_semquad_adjoint_revolve(
            ss, qt, pr_u, th0, [0.005, 0.005], mk_none,
            (n, st) -> (z_u, z_p, n == 2 ? (M * st.theta) : z_t);
            snaps=2, sens_params=[:H], tol=1.0e-12, newton_tol=1.0e-13)
        @test abs(gH_n - gH_e) / max(abs(gH_e), 1.0e-12) < 1.0e-10
        @test abs(rev_n.sens[:H] - gH_e) / max(abs(gH_e), 1.0e-12) < 1.0e-9
        tc_uH = _s3_taylor_check(e -> begin
            pr_e = Params(; Ra=1.5e3, H=0.6 + e, eta_law=:expT, deta_T=4.0,
                          eta_multiplier=(x, y) -> 1.0 + 0.25 * x, eta_ref=2.0,
                          Di=0.3, heating_dissipation=true, deviatoric=true, bc=:free)
            tr_e = _s3_forward_traj(ss, qt, pr_e, th0, [0.005, 0.005], _s3_make_eta_for(sq, pr_e, lvs))
            0.5 * dot(tr_e[2].theta, M * tr_e[2].theta)
        end, gH_n)
        @test tc_uH.rel_g < 1.0e-6
        @test all(o -> o > 1.9, tc_uH.ords)
    end

    # -----------------------------------------------------------------------
    # (f) V2-P2-04: `_adjoint_saddle_lu` shift ladder & `_strong_wolfe_ls` bisection
    # -----------------------------------------------------------------------
    @testset "G328 (f) V2-P2-04 _adjoint_saddle_lu shift ladder & _strong_wolfe_ls domain-wall bisection" begin
        # 1. Nonsingular saddle uses unshifted `sh = 0.0` (exact to machine precision)
        S_ok = sparse([4.0 1.0 0.5; 1.0 3.0 -0.2; 0.5 -0.2 0.0])
        b_ok = [1.0, -2.0, 0.7]
        F_ok = QuaST._adjoint_saddle_lu(S_ok; b=b_ok)
        x_ok = F_ok \ b_ok
        @test norm(S_ok * x_ok - b_ok) / norm(b_ok) < 1.0e-14

        # 2. Singular saddle succeeds both with 1-arg and with `b=` kwarg
        S_sing = sparse([2.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.0])
        F_s1 = QuaST._adjoint_saddle_lu(S_sing)
        F_s2 = QuaST._adjoint_saddle_lu(S_sing; b=[2.0, 1.0, 0.0])
        @test all(isfinite, F_s1 \ [2.0, 1.0, 0.0])
        @test norm((F_s2 \ [2.0, 1.0, 0.0]) .- [1.0, 1.0, 0.0]) < 1.0e-10

        # 3. Domain-walled objective where `alpha_cur = 2 * alpha_prev` hits `Inf`
        #    (previously collapsed `_wolfe_zoom` to zero-width `[a_prev, a_prev]`)
        fg_wall(xv) = xv[1] > 1.5 ? (Inf, [NaN]) : ((xv[1] - 1.4)^2, [2.0 * (xv[1] - 1.4)])
        x0 = [0.0]; f0, g0 = fg_wall(x0); d0 = [1.0]
        ls1 = QuaST._strong_wolfe_ls(fg_wall, x0, f0, g0, d0;
                                     c1=1.0e-4, c2=0.1, alpha0=1.0, max_evals=12)
        @test ls1.ok
        @test 1.0 < ls1.alpha <= 1.5
        @test ls1.f < 0.02
        @test all(isfinite, ls1.g)

        # Linear ramp hitting a hard wall at 1.5 (never reaches curvature == 0,
        # must return best Armijo point > 1.0 inside valid domain!)
        fg_ramp(xv) = xv[1] > 1.5 ? (Inf, [Inf]) : (-xv[1], [-1.0])
        ls2 = QuaST._strong_wolfe_ls(fg_ramp, [0.0], 0.0, [-1.0], [1.0];
                                     c1=1.0e-4, c2=0.1, alpha0=1.0, max_evals=8)
        @test ls2.ok
        @test 1.0 < ls2.alpha <= 1.5
        @test ls2.f < -1.25
    end
end
