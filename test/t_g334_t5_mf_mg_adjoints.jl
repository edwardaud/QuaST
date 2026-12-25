# Gate G334: Campaign T Stage T5 — Public Matrix-Free MG Discrete Adjoints (V2-P2-03)
#
# Verifies end-to-end zero-sparse-K matrix-free MG discrete adjoint linear
# solves (`linear = :mg` and `:auto`), matching `linear = :direct` to < 1e-9
# and achieving O(eps^2) Taylor convergence across:
#   (a) CartesianBox 2:1 AMR + nonlinear `:composite` + `deviatoric=true`
#       (nonsymmetric `K + Kgeo'` via inner `:gmres`, `:vanka` smoother,
#       explicit refusal on `mg_vel_solver=:cg` / `mg_smoother=:sgs`),
#   (b) PolarAnnulus(periodic) + `SemDGP` + `TALA` (`refstate`, `compress_p=true`,
#       `Di > 0`, `:rotation` gauge) + `advection=:skew` + forward/adjoint
#       pressure-cache isolation,
#   (c) AxisymmetricShell + Drucker-Prager yielding exercising Row-2 matrix-free
#       `Kp'` transpose (`applyKp_T`) inside `semquad_mg_saddle_solve`,
#   (d) Multi-step transient + Revolve + `semquad_sensitivity_gradient` +
#       `invert_semquad_initial_condition` + `invert_semquad_parameters` with
#       `linear=:mg` (zero sparse `K` assembly) and `linear=:auto` routing.

using Test
using LinearAlgebra
using SparseArrays
using QuaST

function _t5_taylor_check(f_eps::Function, g_adj::Float64;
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

function _t5_make_eta_expT(sq::SemQuad, pr::Params, lvs::Set{NTuple{3,Int}})
    g = sq.geom
    is_box = g isa CartesianBox
    return (th, uf, pf=nothing) -> begin
        T_at = (x, y) -> (is_box ? semquad_base_T(pr, y) : semquad_base_T(pr, g, x, y)) +
                         QuaST._semquad_eval_at(sq, th, x, y, lvs)
        ef = (x, y) -> begin
            h = is_box ? y : height(g, x, y)
            eta_at(T_at(x, y), h, pr)[1]
        end
        dTf = (x, y) -> begin
            h = is_box ? y : height(g, x, y)
            deta_dT_at(T_at(x, y), h, pr)
        end
        return (ef, dTf, nothing)
    end
end

function _t5_make_eta_comp(sq::SemQuad, pr::Params, lvs::Set{NTuple{3,Int}})
    N = sq.N
    return (th, uf, pf=nothing) -> begin
        T_at = (x, y) -> semquad_base_T(pr, y) + QuaST._semquad_eval_at(sq, th, x, y, lvs)
        ux_l = uf[1:N]; uz_l = uf[(N + 1):(2N)]
        ef = (x, y) -> begin
            ed = semquad_strain_rate_at(sq, ux_l, uz_l, x, y, lvs)
            eta_composite_at(T_at(x, y), ed, y, pr)[1]
        end
        dTf = (x, y) -> begin
            ed = semquad_strain_rate_at(sq, ux_l, uz_l, x, y, lvs)
            deta_composite_at(T_at(x, y), ed, y, pr)[1]
        end
        dedf = (x, y, ed) -> deta_composite_at(T_at(x, y), ed, y, pr)[2]
        return (ef, dTf, dedf)
    end
end

@testset "G334 Campaign T Stage T5: public matrix-free MG discrete adjoints (V2-P2-03)" begin

    # -----------------------------------------------------------------------
    # (a) CartesianBox 2:1 AMR + :composite + deviatoric=true (nonsymmetric K+Kgeo')
    # -----------------------------------------------------------------------
    @testset "G334 (a) AMR Box + :composite + deviatoric nonsymmetric K+Kgeo' MG adjoint" begin
        qt = Quadtree(1; Lx=1.0, cells_x=2, cells_y=2)
        refine!(qt, (0, 0, 0))
        balance!(qt)
        ss = make_semstokes(qt, 2)
        sq = ss.su
        N = sq.N
        lvs = Set(qt.leaves)
        M = semquad_mass(sq)
        pr = Params(; Ra=1.5e3, H=0.4, eta_law=:composite, eta_T0=0.5,
                    comp_Ad=1.0, comp_Ed=2.0, comp_As=0.5, comp_Es=1.5, comp_n=3.0,
                    deviatoric=true, bc=:free)
        mk = _t5_make_eta_comp(sq, pr, lvs)
        th0 = [0.08 * sinpi(y) * cospi(x) for (x, y) in sq.coords]
        dt = 0.005
        r = semquad_step_newton(ss, qt, pr, th0, th0, zeros(N), zeros(N), zeros(ss.sp.N), mk;
                                dt=dt, dt_prev=dt, firststep=true,
                                latent_scheme=:lagged, tol=1.0e-12, maxit=20,
                                linear=:mg, mg_vel_solver=:gmres, mg_threads=2)
        @test r.converged
        z_u = zeros(2 * N); z_p = zeros(ss.sp.N)
        dPhi_dth = M * r.theta

        adj_dir = solve_semquad_adjoint_steady(
            ss, qt, pr, r.theta, r.ux, r.uz, r.pv, mk, z_u, z_p, dPhi_dth;
            theta_n=th0, theta_nm1=th0, dt=dt, dt_prev=dt, firststep=true,
            tol=1.0e-12, linear=:direct)
        adj_mg = solve_semquad_adjoint_steady(
            ss, qt, pr, r.theta, r.ux, r.uz, r.pv, mk, z_u, z_p, dPhi_dth;
            theta_n=th0, theta_nm1=th0, dt=dt, dt_prev=dt, firststep=true,
            tol=1.0e-12, linear=:mg, mg_threads=2, check_residual=true)
        adj_vanka = solve_semquad_adjoint_steady(
            ss, qt, pr, r.theta, r.ux, r.uz, r.pv, mk, z_u, z_p, dPhi_dth;
            theta_n=th0, theta_nm1=th0, dt=dt, dt_prev=dt, firststep=true,
            tol=1.0e-12, linear=:mg, mg_smoother=:vanka, mg_threads=2)

        # Strict zero sparse K assembly on matrix-free MG path
        @test adj_mg.ctx.use_mg
        @test adj_mg.ctx.sys.K === nothing
        @test adj_mg.ctx.sys.Kred === nothing
        @test adj_mg.ctx.sys.Kgeo === nothing
        @test adj_mg.ctx.geo_data !== nothing && adj_mg.ctx.geo_data.has_geo
        @test adj_mg.rel < 1.0e-10
        @test adj_vanka.rel < 1.0e-10

        # Parity vs direct sparse LU adjoint
        @test norm(adj_mg.lambda .- adj_dir.lambda) / norm(adj_dir.lambda) < 1.0e-9
        @test norm(adj_vanka.lambda .- adj_dir.lambda) / norm(adj_dir.lambda) < 1.0e-9

        # Sensitivities via matrix-free MG context match direct & pass Taylor O(eps^2)
        st = (theta=r.theta, ux=r.ux, uz=r.uz, pv=r.pv, dt=dt)
        mk_for(pr_loc) = _t5_make_eta_comp(sq, pr_loc, lvs)
        for p_sym in (:Ra, :H, :Twall_bot)
            g_dir = semquad_sensitivity_gradient(ss, qt, pr, st, adj_dir, mk, p_sym;
                                                 theta0=th0, make_eta_for_pr=mk_for)
            g_mg = semquad_sensitivity_gradient(ss, qt, pr, st, adj_mg, mk, p_sym;
                                                theta0=th0, make_eta_for_pr=mk_for,
                                                mg_threads=2)
            @test abs(g_mg - g_dir) / max(abs(g_dir), 1.0e-12) < 1.0e-7
        end
        g_ef_dir = semquad_sensitivity_gradient(ss, qt, pr, st, adj_dir, mk, :eta_field; theta0=th0)
        g_ef_mg = semquad_sensitivity_gradient(ss, qt, pr, st, adj_mg, mk, :eta_field; theta0=th0)
        @test norm(g_ef_mg .- g_ef_dir) / norm(g_ef_dir) < 1.0e-9

        g_Ra_mg = semquad_sensitivity_gradient(ss, qt, pr, st, adj_mg, mk, :Ra;
                                               theta0=th0, make_eta_for_pr=mk_for)
        tc_Ra = _t5_taylor_check(e -> begin
            pr_e = QuaST._copy_params(pr; Ra=pr.Ra + e)
            re = semquad_step_newton(ss, qt, pr_e, th0, th0, zeros(N), zeros(N), zeros(ss.sp.N),
                                     mk_for(pr_e); dt=dt, dt_prev=dt, firststep=true,
                                     latent_scheme=:lagged, tol=1.0e-12, maxit=20,
                                     linear=:mg, mg_vel_solver=:gmres)
            @assert re.converged
            0.5 * dot(re.theta, M * re.theta)
        end, g_Ra_mg)
        @test tc_Ra.rel_g < 1.0e-6
        @test all(o -> o > 1.9, tc_Ra.ords)

        # Explicit safety refusals: :cg on nonsymmetric K+Kgeo' & :sgs with linear=:mg
        @test_throws ArgumentError solve_semquad_adjoint_steady(
            ss, qt, pr, r.theta, r.ux, r.uz, r.pv, mk, z_u, z_p, dPhi_dth;
            theta_n=th0, theta_nm1=th0, dt=dt, dt_prev=dt, firststep=true,
            linear=:mg, mg_vel_solver=:cg)
        @test_throws ArgumentError solve_semquad_adjoint_steady(
            ss, qt, pr, r.theta, r.ux, r.uz, r.pv, mk, z_u, z_p, dPhi_dth;
            theta_n=th0, theta_nm1=th0, dt=dt, dt_prev=dt, firststep=true,
            linear=:mg, mg_smoother=:sgs)
    end

    # -----------------------------------------------------------------------
    # (b) PolarAnnulus(periodic) + SemDGP + TALA (compress_p) + :skew + cache isolation
    # -----------------------------------------------------------------------
    @testset "G334 (b) PolarAnnulus + SemDGP + TALA compress_p + :skew MG adjoint" begin
        g_pa = PolarAnnulus(1.22, 2.22, 2.0 * pi; seam=:periodic)
        qt_pa = Quadtree(0; cells_x=2, cells_y=6, seam=:periodic)
        ss_pa = make_semstokes(qt_pa, 2; geom=g_pa, pressure=:discontinuous)
        sq_pa = ss_pa.su
        N_pa = sq_pa.N
        lvs_pa = Set(qt_pa.leaves)
        M_pa = semquad_mass(sq_pa)
        rs_pa = SemRefState(; Tsurf=0.1, alpha=0.3, cp=1.0, g=1.0, rho0=1.0,
                            rho_fun=y -> exp(0.3 * (1.0 - y)))
        pr_pa = Params(; Ra=1.0e3, eta_law=:expT, deta_T=200.0, bc=:free,
                       refstate=rs_pa, rho_ref_weight=true, Di=0.3,
                       compress_p=true, heating_adiabatic=true, deviatoric=true)
        mk_pa = _t5_make_eta_expT(sq_pa, pr_pa, lvs_pa)
        th0_pa = [0.06 * sinpi(height(g_pa, x, y)) * cos(2.0 * atan(y, x))
                  for (x, y) in sq_pa.coords]
        dt_pa = 0.005

        r_pa = semquad_step_newton(ss_pa, qt_pa, pr_pa, th0_pa, th0_pa,
                                   zeros(N_pa), zeros(N_pa), zeros(ss_pa.sp.N), mk_pa;
                                   dt=dt_pa, dt_prev=dt_pa, firststep=true,
                                   advection=:skew, latent_scheme=:lagged,
                                   tol=1.0e-12, maxit=20, linear=:mg)
        @test r_pa.converged
        z_u = zeros(2 * N_pa); z_p = zeros(ss_pa.sp.N)
        dPhi_dth = M_pa * r_pa.theta

        adj_dir = solve_semquad_adjoint_steady(
            ss_pa, qt_pa, pr_pa, r_pa.theta, r_pa.ux, r_pa.uz, r_pa.pv, mk_pa,
            z_u, z_p, dPhi_dth;
            theta_n=th0_pa, theta_nm1=th0_pa, dt=dt_pa, dt_prev=dt_pa,
            firststep=true, advection=:skew, tol=1.0e-12, linear=:direct)
        adj_mg = solve_semquad_adjoint_steady(
            ss_pa, qt_pa, pr_pa, r_pa.theta, r_pa.ux, r_pa.uz, r_pa.pv, mk_pa,
            z_u, z_p, dPhi_dth;
            theta_n=th0_pa, theta_nm1=th0_pa, dt=dt_pa, dt_prev=dt_pa,
            firststep=true, advection=:skew, tol=1.0e-12, linear=:mg)
        @test adj_mg.ctx.use_mg
        @test adj_mg.ctx.sys.K === nothing
        @test adj_mg.rel < 1.0e-10
        @test norm(adj_mg.lambda .- adj_dir.lambda) / norm(adj_dir.lambda) < 1.0e-9

        # Cache isolation: a subsequent forward MG step on the same context must still
        # match the pre-adjoint forward solve (no Bs/Bt transpose cache collision!).
        r_pa2 = semquad_step_newton(ss_pa, qt_pa, pr_pa, th0_pa, th0_pa,
                                    zeros(N_pa), zeros(N_pa), zeros(ss_pa.sp.N), mk_pa;
                                    dt=dt_pa, dt_prev=dt_pa, firststep=true,
                                    advection=:skew, latent_scheme=:lagged,
                                    tol=1.0e-12, maxit=20, linear=:mg)
        @test r_pa2.converged
        @test norm(r_pa2.theta .- r_pa.theta) / norm(r_pa.theta) < 1.0e-11
        @test norm(r_pa2.ux .- r_pa.ux) / max(norm(r_pa.ux), 1.0e-12) < 1.0e-11

        st_pa = (theta=r_pa.theta, ux=r_pa.ux, uz=r_pa.uz, pv=r_pa.pv, dt=dt_pa)
        g_Ra_pa = semquad_sensitivity_gradient(ss_pa, qt_pa, pr_pa, st_pa, adj_mg, mk_pa, :Ra;
                                               theta0=th0_pa, advection=:skew)
        tc_pa = _t5_taylor_check(e -> begin
            pr_e = QuaST._copy_params(pr_pa; Ra=pr_pa.Ra * (1.0 + e))
            re = semquad_step_newton(ss_pa, qt_pa, pr_e, th0_pa, th0_pa,
                                     zeros(N_pa), zeros(N_pa), zeros(ss_pa.sp.N),
                                     _t5_make_eta_expT(sq_pa, pr_e, lvs_pa);
                                     dt=dt_pa, dt_prev=dt_pa, firststep=true,
                                     advection=:skew, latent_scheme=:lagged,
                                     tol=1.0e-12, maxit=20, linear=:mg)
            @assert re.converged
            0.5 * dot(re.theta, M_pa * re.theta)
        end, g_Ra_pa * pr_pa.Ra; eps_list=(1.0e-2, 5.0e-3, 2.5e-3))
        @test tc_pa.rel_g < 1.0e-6
        @test all(o -> o > 1.9, tc_pa.ords)
    end

    # -----------------------------------------------------------------------
    # (c) AxisymmetricShell + Drucker-Prager yielding (Row-2 matrix-free Kp')
    # -----------------------------------------------------------------------
    @testset "G334 (c) AxisymmetricShell + Drucker-Prager Row-2 Kp' MG adjoint" begin
        g_ax = AxisymmetricShell(1.22, 2.22; phi_min=-0.35 * pi, phi_max=0.35 * pi)
        qt_ax = Quadtree(0; cells_x=2, cells_y=4)
        ss_ax = make_semstokes(qt_ax, 2; geom=g_ax)
        sq_ax = ss_ax.su
        N_ax = sq_ax.N
        lvs_ax = Set(qt_ax.leaves)
        M_ax = semquad_mass(sq_ax)
        pr_ax = Params(; Ra=1.0e3, eta_law=:expT, deta_T=3.0, bc=:free,
                       yield_c=12.0, yield_phi=0.25, yield_eps_min=1.0e-2,
                       yield_damper=0.2, eta_min=1.0e-2, eta_max=10.0)
        p_lith = 80.0
        # Smooth pressure-dependent Drucker-Prager viscosity closure returning 4-tuple (ef, dTf, dedf, dpf)
        function _mk_dp(pr_loc::Params)
            return (th, uf, pf) -> begin
                ux_l = uf[1:N_ax]; uz_l = uf[(N_ax + 1):(2 * N_ax)]
                T_at = (x, y) -> semquad_base_T(pr_loc, g_ax, x, y) +
                                 QuaST._semquad_eval_at(sq_ax, th, x, y, lvs_ax)
                p_at = (x, y) -> QuaST._semquad_eval_at(ss_ax.sp, pf, x, y, lvs_ax)
                eta_dp(x, y, ed, pq) = begin
                    ev = eta_at(T_at(x, y), height(g_ax, x, y), pr_loc)[1]
                    tau_y = max(pr_loc.yield_c + sin(pr_loc.yield_phi) * (p_lith + pq), 1.0)
                    epl = tau_y / (2.0 * hypot(ed, pr_loc.yield_eps_min)) + pr_loc.yield_damper
                    return (ev * epl) / (ev + epl)
                end
                ef = (x, y) -> begin
                    ed = semquad_strain_rate_at(sq_ax, ux_l, uz_l, x, y, lvs_ax)
                    eta_dp(x, y, ed, p_at(x, y))
                end
                dTf = (x, y) -> begin
                    ed = semquad_strain_rate_at(sq_ax, ux_l, uz_l, x, y, lvs_ax)
                    pq = p_at(x, y)
                    ev = eta_at(T_at(x, y), height(g_ax, x, y), pr_loc)[1]
                    dev = deta_dT_at(T_at(x, y), height(g_ax, x, y), pr_loc)
                    tau_y = max(pr_loc.yield_c + sin(pr_loc.yield_phi) * (p_lith + pq), 1.0)
                    epl = tau_y / (2.0 * hypot(ed, pr_loc.yield_eps_min)) + pr_loc.yield_damper
                    dev * (epl / (ev + epl))^2
                end
                dedf = (x, y, ed) -> begin
                    pq = p_at(x, y)
                    ev = eta_at(T_at(x, y), height(g_ax, x, y), pr_loc)[1]
                    tau_y = max(pr_loc.yield_c + sin(pr_loc.yield_phi) * (p_lith + pq), 1.0)
                    r_ed = hypot(ed, pr_loc.yield_eps_min)
                    epl = tau_y / (2.0 * r_ed) + pr_loc.yield_damper
                    depl_ded = -tau_y * ed / (2.0 * r_ed^3)
                    depl_ded * (ev / (ev + epl))^2
                end
                dpf = (x, y, ed, pq) -> begin
                    raw_tau = pr_loc.yield_c + sin(pr_loc.yield_phi) * (p_lith + pq)
                    raw_tau <= 1.0 && return 0.0
                    ev = eta_at(T_at(x, y), height(g_ax, x, y), pr_loc)[1]
                    r_ed = hypot(ed, pr_loc.yield_eps_min)
                    epl = raw_tau / (2.0 * r_ed) + pr_loc.yield_damper
                    depl_dp = sin(pr_loc.yield_phi) / (2.0 * r_ed)
                    depl_dp * (ev / (ev + epl))^2
                end
                return (ef, dTf, dedf, dpf)
            end
        end
        mk_ax = _mk_dp(pr_ax)
        th0_ax = [0.06 * sinpi(height(g_ax, x, y)) * cos(2.0 * atan(y, x))
                  for (x, y) in sq_ax.coords]
        dt_ax = 0.005
        r_ax = semquad_step_newton(ss_ax, qt_ax, pr_ax, th0_ax, th0_ax,
                                   zeros(N_ax), zeros(N_ax), zeros(ss_ax.sp.N), mk_ax;
                                   dt=dt_ax, dt_prev=dt_ax, firststep=true,
                                   latent_scheme=:lagged, tol=1.0e-12, maxit=20,
                                   linear=:mg)
        @test r_ax.converged
        z_u = zeros(2 * N_ax); z_p = zeros(ss_ax.sp.N)
        dPhi_dth = M_ax * r_ax.theta

        adj_dir = solve_semquad_adjoint_steady(
            ss_ax, qt_ax, pr_ax, r_ax.theta, r_ax.ux, r_ax.uz, r_ax.pv, mk_ax,
            z_u, z_p, dPhi_dth;
            theta_n=th0_ax, theta_nm1=th0_ax, dt=dt_ax, dt_prev=dt_ax,
            firststep=true, tol=1.0e-12, linear=:direct)
        adj_mg = solve_semquad_adjoint_steady(
            ss_ax, qt_ax, pr_ax, r_ax.theta, r_ax.ux, r_ax.uz, r_ax.pv, mk_ax,
            z_u, z_p, dPhi_dth;
            theta_n=th0_ax, theta_nm1=th0_ax, dt=dt_ax, dt_prev=dt_ax,
            firststep=true, tol=1.0e-12, linear=:mg)
        @test adj_mg.ctx.use_mg
        @test adj_mg.ctx.sys.K === nothing
        @test adj_mg.ctx.sys.Kp_red === nothing
        @test adj_mg.ctx.kp_data !== nothing && adj_mg.ctx.kp_data.has_kp
        @test adj_mg.rel < 1.0e-10
        @test norm(adj_mg.lambda .- adj_dir.lambda) / norm(adj_dir.lambda) < 1.0e-9

        st_ax = (theta=r_ax.theta, ux=r_ax.ux, uz=r_ax.uz, pv=r_ax.pv, dt=dt_ax)
        g_Ra_ax = semquad_sensitivity_gradient(ss_ax, qt_ax, pr_ax, st_ax, adj_mg, mk_ax, :Ra;
                                               theta0=th0_ax, make_eta_for_pr=_mk_dp)
        tc_ax = _t5_taylor_check(e -> begin
            pr_e = QuaST._copy_params(pr_ax; Ra=pr_ax.Ra * (1.0 + e))
            re = semquad_step_newton(ss_ax, qt_ax, pr_e, th0_ax, th0_ax,
                                     zeros(N_ax), zeros(N_ax), zeros(ss_ax.sp.N),
                                     _mk_dp(pr_e); dt=dt_ax, dt_prev=dt_ax, firststep=true,
                                     latent_scheme=:lagged, tol=1.0e-12, maxit=20, linear=:mg)
            @assert re.converged
            0.5 * dot(re.theta, M_ax * re.theta)
        end, g_Ra_ax * pr_ax.Ra; eps_list=(1.0e-2, 5.0e-3, 2.5e-3))
        @test tc_ax.rel_g < 1.0e-6
        @test all(o -> o > 1.9, tc_ax.ords)
    end

    # -----------------------------------------------------------------------
    # (d) Multi-step transient + Revolve + L-BFGS inversion with linear=:mg & :auto
    # -----------------------------------------------------------------------
    @testset "G334 (d) Multi-step transient, Revolve & L-BFGS inversion with linear=:mg/:auto" begin
        qt = Quadtree(0; Lx=1.0, cells_x=3, cells_y=3)
        ss = make_semstokes(qt, 2)
        sq = ss.su
        N = sq.N
        lvs = Set(qt.leaves)
        M = semquad_mass(sq)
        pr = Params(; Ra=1.4e3, H=0.5, eta_law=:expT, deta_T=4.0, bc=:free)
        mk = _t5_make_eta_expT(sq, pr, lvs)
        mk_for(pr_loc) = _t5_make_eta_expT(sq, pr_loc, lvs)
        th0 = [0.08 * sinpi(y) * cospi(x) for (x, y) in sq.coords]
        dir = [0.04 * sinpi(y) * cos(2.0 * pi * x) for (x, y) in sq.coords]
        dts = [0.004, 0.005, 0.003]
        z_u = zeros(2 * N); z_p = zeros(ss.sp.N); z_t = zeros(N)

        # Build forward trajectory using matrix-free Newton-MG
        th_nm1 = copy(th0); th_n = copy(th0)
        ux = zeros(N); uz = zeros(N); pv = zeros(ss.sp.N)
        traj = Vector{NamedTuple}(undef, length(dts))
        for k in eachindex(dts)
            dt_k = dts[k]; dt_p = k == 1 ? dt_k : dts[k - 1]
            rk = semquad_step_newton(ss, qt, pr, th_nm1, th_n, ux, uz, pv, mk;
                                     dt=dt_k, dt_prev=dt_p, firststep=(k == 1),
                                     advection=:skew, latent_scheme=:lagged,
                                     tol=1.0e-12, maxit=20, linear=:mg, mg_threads=2)
            @test rk.converged
            traj[k] = (theta=rk.theta, ux=rk.ux, uz=rk.uz, pv=rk.pv, dt=dt_k)
            th_nm1 = th_n; th_n = rk.theta; ux = rk.ux; uz = rk.uz; pv = rk.pv
        end

        dPhi_step = (n, st) -> (z_u, z_p, n == 3 ? (M * st.theta) : z_t)
        adj_dir = solve_semquad_adjoint_transient(
            ss, qt, pr, th0, traj, mk,
            [z_u, z_u, z_u], [z_p, z_p, z_p], [z_t, z_t, M * traj[3].theta];
            advection=:skew, tol=1.0e-12, linear=:direct)
        adj_mg = solve_semquad_adjoint_transient(
            ss, qt, pr, th0, traj, mk,
            [z_u, z_u, z_u], [z_p, z_p, z_p], [z_t, z_t, M * traj[3].theta];
            advection=:skew, tol=1.0e-12, linear=:mg, mg_threads=2)
        @test adj_mg.max_rel < 1.0e-10
        @test all(a -> a.ctx.use_mg && a.ctx.sys.K === nothing, adj_mg.adjoints)
        @test norm(adj_mg.grad_theta0 .- adj_dir.grad_theta0) / norm(adj_dir.grad_theta0) < 1.0e-9

        # Revolve with linear=:mg matches full-storage direct AND transient MG
        rev_dir = solve_semquad_adjoint_revolve(
            ss, qt, pr, th0, dts, mk, dPhi_step;
            snaps=2, sens_params=[:Ra, :H, :Twall_bot, :eta_field],
            advection=:skew, make_eta_for_pr=mk_for, tol=1.0e-12, linear=:direct)
        rev_mg = solve_semquad_adjoint_revolve(
            ss, qt, pr, th0, dts, mk, dPhi_step;
            snaps=2, sens_params=[:Ra, :H, :Twall_bot, :eta_field],
            advection=:skew, make_eta_for_pr=mk_for, tol=1.0e-12,
            linear=:mg, mg_threads=2)
        @test rev_mg.max_rel < 1.0e-10
        @test norm(rev_mg.grad_theta0 .- rev_dir.grad_theta0) / norm(rev_dir.grad_theta0) < 1.0e-9
        for p_sym in (:Ra, :H, :Twall_bot)
            @test abs(rev_mg.sens[p_sym] - rev_dir.sens[p_sym]) /
                  max(abs(rev_dir.sens[p_sym]), 1.0e-12) < 1.0e-7
        end
        @test norm(rev_mg.sens[:eta_field] .- rev_dir.sens[:eta_field]) /
              norm(rev_dir.sens[:eta_field]) < 1.0e-9

        # Taylor O(eps^2) for grad_theta0 via matrix-free Revolve
        tc_th0 = _t5_taylor_check(e -> begin
            rv = solve_semquad_adjoint_revolve(
                ss, qt, pr, th0 .+ e .* dir, dts, mk,
                (n, st) -> (z_u, z_p, z_t);
                snaps=2, advection=:skew, tol=1.0e-12, linear=:mg)
            0.5 * dot(rv.final_state.theta, M * rv.final_state.theta)
        end, dot(rev_mg.grad_theta0, dir))
        @test tc_th0.rel_g < 1.0e-6
        @test all(o -> o > 1.9, tc_th0.ords)

        # End-to-end L-BFGS initial-condition & parameter inversion with linear=:mg
        dts2 = [0.004, 0.005]
        th_obs_ic = traj[2].theta
        th_guess = 0.35 .* th0
        rev_g0 = solve_semquad_adjoint_revolve(
            ss, qt, pr, th_guess, dts2, mk, (n, st) -> (z_u, z_p, z_t);
            snaps=2, advection=:skew, linear=:mg)
        mis0 = 0.5 * dot(rev_g0.final_state.theta .- th_obs_ic,
                         M * (rev_g0.final_state.theta .- th_obs_ic))
        inv_ic = invert_semquad_initial_condition(
            ss, qt, pr, th_obs_ic, dts2, mk;
            theta_init=th_guess, advection=:skew, snaps=2, maxiter=8,
            gtol=1.0e-10, adj_tol=1.0e-12, newton_tol=1.0e-12,
            linear=:mg, mg_threads=2)
        @test inv_ic.misfit < 1.0e-2 * mis0

        Ra_true = 1.8e3
        pr_true = QuaST._copy_params(pr; Ra=Ra_true)
        rev_obs_p = solve_semquad_adjoint_revolve(
            ss, qt, pr_true, th0, dts2, mk_for(pr_true), (n, st) -> (z_u, z_p, z_t);
            snaps=2, advection=:skew, linear=:mg)
        th_obs_p = rev_obs_p.final_state.theta
        target_p = (n, st) -> begin
            if n == 2
                d = st.theta .- th_obs_p
                return (0.5 * dot(d, M * d), z_u, z_p, M * d)
            end
            return (0.0, z_u, z_p, z_t)
        end
        inv_p = invert_semquad_parameters(
            ss, qt, pr, th0, dts2, mk, target_p, [:Ra];
            advection=:skew, make_eta_for_pr=mk_for, snaps=2, maxiter=10,
            gtol=1.0e-12, ftol=1.0e-18, adj_tol=1.0e-12, newton_tol=1.0e-12,
            linear=:mg, mg_threads=2)
        @test abs(inv_p.values[:Ra] - Ra_true) / Ra_true < 1.0e-4

        # linear=:auto routes small mesh (< 2000 saddle DOFs) to :direct consistently
        adj_auto = solve_semquad_adjoint_steady(
            ss, qt, pr, traj[1].theta, traj[1].ux, traj[1].uz, traj[1].pv, mk,
            z_u, z_p, M * traj[1].theta;
            theta_n=th0, theta_nm1=th0, dt=dts[1], dt_prev=dts[1],
            firststep=true, advection=:skew, tol=1.0e-12, linear=:auto)
        @test adj_auto.ctx.use_mg == false
        @test adj_auto.rel < 1.0e-10
    end
end
