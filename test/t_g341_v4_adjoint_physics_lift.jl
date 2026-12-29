# Stage V4: Discrete Adjoint Physics Lift (G341)
#
# Verifies exact analytical machine-precision transposes (`<Jv, w> == <v, J'w>`)
# and multi-step transient / Revolve FD Taylor O(eps^2) consistency for the four
# physics modes lifted in Stage V4:
#   (a) Implicit phase latent heat (`latent_scheme = :implicit`), box & mapped,
#       `:galerkin`/`:skew`/`:conservative`, `:global`/`:per_phase`, `:direct` & `:mg`;
#   (b) Entropy viscosity (`ev > 0`), `nu_max` & `nu_e` (`ev_alpha = 1, 2`),
#       box & mapped, `k_fun` weak base, `:direct` & `:mg`;
#   (c) 4-block strain weakening (`weak_active(pr)`), `:rate` & `:linear`,
#       `Di > 0` dissipation, 2:1 AMR & mapped, `grad_theta0` & `grad_chi0`,
#       `:direct` & `:mg`;
#   (d) Maxwell viscoelasticity (`:split`, scalar `G` & `G_fun`, `:linear`/`:exact`
#       co-rotation, `vep_dissipation`) and VEP return mapping (`:return_mapping`,
#       yielding + damper, `Q_p/Q_{p-1}` & `SemDGP`, plus combined VEP+weakening),
#       exact VJP unit tests, `grad_theta0` & `grad_tau0`, `:direct` & `:mg`;
#   (e) End-to-end L-BFGS inversion (`invert_semquad_initial_condition` and
#       `invert_semquad_parameters`) + moving-ALE explicit guard intact.

using Test
using LinearAlgebra
using Printf
using QuaST

@inline function _v4_taylor_check(f::Function, g_dot::Float64;
                                  eps_list=(1.0e-3, 5.0e-4, 2.5e-4, 1.25e-4),
                                  fd_eps::Float64=1.0e-5)
    f0 = f(0.0)
    g_fd = (f(fd_eps) - f(-fd_eps)) / (2.0 * fd_eps)
    rel_g = abs(g_dot - g_fd) / max(abs(g_fd), abs(g_dot), 1.0e-12)
    r_vals = [abs(f(e) - f0 - e * g_dot) for e in eps_list]
    ords = [log2(r_vals[k] / max(r_vals[k + 1], 1.0e-30)) for k in 1:(length(r_vals) - 1)]
    return (rel_g=rel_g, g_fd=g_fd, ords=ords, r_vals=r_vals)
end

function _v4_make_eta_expT(sq::SemQuad, pr::Params, lvs::Set{NTuple{3,Int}})
    g = sq.geom
    is_box = g isa CartesianBox
    return (th, uf, pf=nothing, ch=nothing) -> begin
        th_at = (x, y) -> QuaST._semquad_eval_at(sq, th, x, y, lvs)
        ef = (x, y) -> begin
            h = is_box ? y : height(g, x, y)
            Tb = is_box ? semquad_base_T(pr, y) : semquad_base_T(pr, g, x, y)
            eta_at(Tb + th_at(x, y), h, pr)[1]
        end
        dT = (x, y) -> begin
            h = is_box ? y : height(g, x, y)
            Tb = is_box ? semquad_base_T(pr, y) : semquad_base_T(pr, g, x, y)
            deta_dT_at(Tb + th_at(x, y), h, pr)
        end
        return (ef, dT, nothing)
    end
end

function _v4_make_eta_dp(sq::SemQuad, sp::Union{SemQuad,SemDGP}, pr::Params,
                         lvs::Set{NTuple{3,Int}}, plvs::Set{NTuple{3,Int}})
    g = sq.geom
    is_box = g isa CartesianBox
    N = sq.N
    return (th, uf, pf=nothing, ch=nothing) -> begin
        pf_u = pf === nothing ? zeros(Float64, sp.N) : pf
        uxv = uf[1:N]; uzv = uf[(N + 1):(2 * N)]
        T_at = (x, y) -> (is_box ? semquad_base_T(pr, y) : semquad_base_T(pr, g, x, y)) +
                         QuaST._semquad_eval_at(sq, th, x, y, lvs)
        ed_at = (x, y) -> semquad_strain_rate_at(sq, uxv, uzv, x, y, lvs)
        p_at = (x, y) -> QuaST._semquad_eval_at(sp, pf_u, x, y, plvs)
        c_at = (x, y) -> ch === nothing ? 0.0 : QuaST._semquad_eval_at(sq, ch, x, y, lvs)
        ef = (x, y) -> begin
            h = is_box ? y : height(g, x, y)
            QuaST.semquad_visco_plastic_eta(T_at(x, y), h, ed_at(x, y), p_at(x, y), c_at(x, y), pr)
        end
        dT = (x, y) -> begin
            h = is_box ? y : height(g, x, y)
            QuaST.semquad_dp_deta_T(T_at(x, y), h, ed_at(x, y), p_at(x, y), c_at(x, y), pr)
        end
        de = (x, y, ed) -> begin
            h = is_box ? y : height(g, x, y)
            QuaST.semquad_deta_dp_eps(T_at(x, y), h, ed, p_at(x, y), c_at(x, y), pr)
        end
        dp = (x, y, ed, pq) -> begin
            h = is_box ? y : height(g, x, y)
            QuaST.semquad_deta_dp(T_at(x, y), h, ed, pq, c_at(x, y), pr)
        end
        dc = weak_active(pr) ? ((x, y, ed) -> begin
            h = is_box ? y : height(g, x, y)
            QuaST.semquad_deta_chi(T_at(x, y), h, ed, p_at(x, y), c_at(x, y), pr)
        end) : nothing
        return (ef, dT, de, dp, dc)
    end
end

function _v4_fwd_traj(ss::SemStokes, qt::Quadtree, pr::Params,
                      th0::Vector{Float64}, dts::Vector{Float64},
                      make_eta::Function;
                      advection::Symbol=:galerkin,
                      ev::Float64=0.0, ev_cmax::Float64=0.052,
                      ev_alpha::Int=2,
                      ev_timestep::Union{Int,Vector{Int}}=0,
                      phases::Vector{PhaseTransition}=PhaseTransition[],
                      latent_scheme::Symbol=:lagged,
                      chi0::Union{Nothing,Vector{Float64}}=nothing,
                      txx0::Union{Nothing,Vector{Float64}}=nothing,
                      tyy0::Union{Nothing,Vector{Float64}}=nothing,
                      txy0::Union{Nothing,Vector{Float64}}=nothing,
                      tol::Float64=1.0e-12, maxit::Int=25)
    N = ss.su.N; Np = ss.sp.N
    is_wk = weak_active(pr)
    is_ve = (pr.shear_modulus > 0.0 || pr.G_fun !== nothing)
    th_nm1 = copy(th0); th_n = copy(th0)
    ch_nm1 = is_wk ? copy(chi0 === nothing ? zeros(N) : chi0) : nothing
    ch_n = ch_nm1 === nothing ? nothing : copy(ch_nm1)
    tx_n = is_ve ? copy(txx0 === nothing ? zeros(N) : txx0) : nothing
    ty_n = is_ve ? copy(tyy0 === nothing ? zeros(N) : tyy0) : nothing
    tz_n = is_ve ? copy(txy0 === nothing ? zeros(N) : txy0) : nothing
    ux = zeros(N); uz = zeros(N); pv = zeros(Np)
    lvs = Set(qt.leaves)
    traj = Any[]
    for k in eachindex(dts)
        dt_k = dts[k]
        dt_p = k == 1 ? dt_k : dts[k - 1]
        ev_ts = ev_timestep isa Int ? ev_timestep : ev_timestep[k]
        mv = is_ve ? QuaST.semquad_maxwell_vep_step_factories(
            ss, qt, pr, tx_n, ty_n, tz_n, dt_k, make_eta; leaves=lvs) : nothing
        mk_eff = mv === nothing ? make_eta : mv.make_eta_eff
        r = semquad_step_newton(ss, qt, pr, th_nm1, th_n, ux, uz, pv, mk_eff;
                                dt=dt_k, dt_prev=dt_p, firststep=(k == 1),
                                advection=advection,
                                ev=ev, ev_cmax=ev_cmax, ev_alpha=ev_alpha,
                                ev_timestep=ev_ts,
                                phases=phases, latent_scheme=latent_scheme,
                                chi=ch_n, chi_n=ch_n, chi_nm1=ch_nm1,
                                make_elastic=(mv === nothing ? nothing : mv.make_elastic),
                                make_dissipation=(mv === nothing ? nothing : mv.make_dissipation),
                                tol=tol, maxit=maxit, linear=:direct)
        r.converged || error("V4 forward step $k failed (res=$(r.res))")
        ch_out = is_wk ? r.chi : nothing
        tx1 = nothing; ty1 = nothing; tz1 = nothing
        if mv !== nothing
            tx1, ty1, tz1 = mv.advance_stress(r.theta, r.ux, r.uz, r.pv, ch_out)
        end
        push!(traj, (theta=r.theta, ux=r.ux, uz=r.uz, pv=r.pv, dt=dt_k,
                     chi=ch_out, txx=tx1, tyy=ty1, txy=tz1))
        th_nm1 = th_n; th_n = r.theta
        ux = r.ux; uz = r.uz; pv = r.pv
        ch_nm1 = ch_n; ch_n = ch_out
        tx_n = tx1; ty_n = ty1; tz_n = tz1
    end
    return traj
end

@testset "G341 Stage V4: Discrete Adjoint Physics Lift" begin

    # =========================================================================
    # (a) Implicit phase latent heat (`latent_scheme = :implicit`)
    # =========================================================================
    @testset "G341 (a) latent_scheme=:implicit box & PolarAnnulus" begin
        qt = Quadtree(0; Lx=1.0, cells_x=3, cells_y=3)
        ss = make_semstokes(qt, 2)
        sq = ss.su; N = sq.N; Np = ss.sp.N
        lvs = Set(qt.leaves)
        M = semquad_mass(sq)
        # Physically positive apparent heat capacity: slope < 0 with latent > 0 => 1 + L * Gamma_T > 1
        pts = [PhaseTransition(0.55, 0.10, -0.05, 0.5, 0.04, 0.5, 0.35)]
        th0 = [0.10 * sinpi(y) * cospi(x) + 0.03 * sinpi(2y) for (x, y) in sq.coords]
        dir = [0.06 * sinpi(y) * cospi(2x) + 0.04 * sinpi(2y) for (x, y) in sq.coords]
        for (i, (x, y)) in enumerate(sq.coords)
            (y <= 1.0e-12 || y >= 1.0 - 1.0e-12) && (th0[i] = 0.0; dir[i] = 0.0)
        end

        # 1. Exact `<J v, w> == <v, J' w>` across all 3 advection forms & both latent modes
        for adv in (:galerkin, :skew, :conservative), lmode in (:global, :per_phase)
            pr = Params(; Ra=2.0e3, eta_law=:expT, deta_T=3.0, bc=:free,
                        latent_L=0.35, latent_mode=lmode)
            mk = _v4_make_eta_expT(sq, pr, lvs)
            tr = _v4_fwd_traj(ss, qt, pr, th0, [0.008], mk;
                              advection=adv, phases=pts, latent_scheme=:implicit)
            st = tr[1]
            uf = vcat(st.ux, st.uz)
            ctx = QuaST._semquad_step_residual_ctx(
                ss, qt, pr, th0, th0, st.theta, uf, st.pv, mk, lvs;
                dt=0.008, dt_prev=0.008, firststep=true, advection=adv,
                phases=pts, latent_scheme=:implicit, use_mg=false)
            Mv = QuaST.buoyancy_mass_matrix(sq, pr)
            ntot = ctx.nf + ctx.nfp + ctx.nt
            v = [sin(1.3 * k) for k in 1:ntot]
            w = [cos(0.9 * k) for k in 1:ntot]
            Jv = QuaST.semquad_step_jvp(ctx, st.theta, uf, v, Mv;
                                        N=N, sq=sq, q=ss.q, pr=pr, advection=adv)
            Jtw = semquad_adjoint_jtvp(ctx, st.theta, uf, w, Mv;
                                       N=N, sq=sq, q=ss.q, pr=pr)
            rel_dp = abs(dot(Jv, w) - dot(v, Jtw)) / max(abs(dot(Jv, w)), 1.0e-30)
            @test rel_dp < 1.0e-13
        end

        # 2. Multi-step transient + Revolve + `:mg` (0 sparse K) + FD Taylor O(eps^2)
        pr_li = Params(; Ra=2.0e3, eta_law=:expT, deta_T=3.0, bc=:free,
                       latent_L=0.40, latent_mode=:per_phase)
        mk_li = _v4_make_eta_expT(sq, pr_li, lvs)
        dts = [0.006, 0.007, 0.006]
        tr_li = _v4_fwd_traj(ss, qt, pr_li, th0, dts, mk_li;
                             advection=:skew, phases=pts, latent_scheme=:implicit)
        z2N = zeros(2 * N); zP = zeros(Np); zN = zeros(N)
        d_u = [z2N, z2N, z2N]; d_p = [zP, zP, zP]
        d_th = [zN, zN, M * tr_li[end].theta]
        adj_d = solve_semquad_adjoint_transient(
            ss, qt, pr_li, th0, tr_li, mk_li, d_u, d_p, d_th;
            advection=:skew, phases=pts, latent_scheme=:implicit,
            linear=:direct, tol=1.0e-11)
        adj_m = solve_semquad_adjoint_transient(
            ss, qt, pr_li, th0, tr_li, mk_li, d_u, d_p, d_th;
            advection=:skew, phases=pts, latent_scheme=:implicit,
            linear=:mg, tol=1.0e-10, mg_tol=1.0e-6)
        @test adj_m.adjoints[end].ctx.sys.K === nothing
        @test adj_m.adjoints[end].ctx.sys.Kred === nothing
        @test norm(adj_d.grad_theta0 - adj_m.grad_theta0) / norm(adj_d.grad_theta0) < 1.0e-8

        rev_li = solve_semquad_adjoint_revolve(
            ss, qt, pr_li, th0, dts, mk_li,
            (n, st) -> (z2N, zP, n == 3 ? (M * st.theta) : zN);
            snaps=2, sens_params=[:Ra], advection=:skew, phases=pts,
            latent_scheme=:implicit, tol=1.0e-11, newton_tol=1.0e-12)
        @test norm(rev_li.grad_theta0 - adj_d.grad_theta0) / norm(adj_d.grad_theta0) < 1.0e-11

        obj_li(th_in) = begin
            t = _v4_fwd_traj(ss, qt, pr_li, th_in, dts, mk_li;
                             advection=:skew, phases=pts, latent_scheme=:implicit)
            0.5 * dot(t[end].theta, M * t[end].theta)
        end
        tc_li = _v4_taylor_check(e -> obj_li(th0 .+ e .* dir), dot(adj_d.grad_theta0, dir))
        @test tc_li.rel_g < 1.0e-6
        @test all(o -> o > 1.9, tc_li.ords)

        # Ra sensitivity check with latent_scheme=:implicit
        g_Ra = semquad_sensitivity_gradient(
            ss, qt, pr_li, tr_li, adj_d.adjoints, mk_li, :Ra;
            theta0=th0, advection=:skew, phases=pts, latent_scheme=:implicit)
        @test abs(g_Ra - rev_li.sens[:Ra]) / max(abs(g_Ra), 1.0e-12) < 1.0e-10
        eps_Ra = 1.0e-4 * pr_li.Ra
        obj_Ra(dRa) = begin
            p2 = QuaST._copy_params(pr_li; Ra=pr_li.Ra + dRa)
            t = _v4_fwd_traj(ss, qt, p2, th0, dts, _v4_make_eta_expT(sq, p2, lvs);
                             advection=:skew, phases=pts, latent_scheme=:implicit)
            0.5 * dot(t[end].theta, M * t[end].theta)
        end
        g_Ra_fd = (obj_Ra(eps_Ra) - obj_Ra(-eps_Ra)) / (2.0 * eps_Ra)
        @test abs(g_Ra - g_Ra_fd) / max(abs(g_Ra_fd), 1.0e-12) < 1.0e-6

        # 3. Mapped PolarAnnulus with latent_scheme=:implicit
        g_pa = PolarAnnulus(1.22, 2.22, pi / 2)
        qt_pa = Quadtree(0; Lx=1.0, cells_x=2, cells_y=2)
        ss_pa = make_semstokes(qt_pa, 2; geom=g_pa)
        sq_pa = ss_pa.su; Npa = sq_pa.N; lvs_pa = Set(qt_pa.leaves)
        M_pa = semquad_mass(sq_pa)
        pr_pa = Params(; Ra=1.5e3, eta_law=:expT, deta_T=2.0, bc=:free,
                       latent_L=0.35, latent_mode=:per_phase)
        mk_pa = _v4_make_eta_expT(sq_pa, pr_pa, lvs_pa)
        th0_pa = [0.08 * sinpi(height(g_pa, x, y)) * cos(2 * atan(y, x)) for (x, y) in sq_pa.coords]
        dir_pa = [0.05 * sinpi(height(g_pa, x, y)) * sin(2 * atan(y, x)) for (x, y) in sq_pa.coords]
        for (i, (x, y)) in enumerate(sq_pa.coords)
            h = height(g_pa, x, y)
            (h <= 1.0e-12 || h >= 1.0 - 1.0e-12) && (th0_pa[i] = 0.0; dir_pa[i] = 0.0)
        end
        dts_pa = [0.005, 0.006]
        tr_pa = _v4_fwd_traj(ss_pa, qt_pa, pr_pa, th0_pa, dts_pa, mk_pa;
                             advection=:skew, phases=pts, latent_scheme=:implicit)
        adj_pa = solve_semquad_adjoint_transient(
            ss_pa, qt_pa, pr_pa, th0_pa, tr_pa, mk_pa,
            [zeros(2 * Npa), zeros(2 * Npa)], [zeros(ss_pa.sp.N), zeros(ss_pa.sp.N)],
            [zeros(Npa), M_pa * tr_pa[end].theta];
            advection=:skew, phases=pts, latent_scheme=:implicit,
            linear=:mg, tol=1.0e-10, mg_tol=1.0e-6)
        @test adj_pa.adjoints[end].ctx.sys.K === nothing
        obj_pa(th_in) = begin
            t = _v4_fwd_traj(ss_pa, qt_pa, pr_pa, th_in, dts_pa, mk_pa;
                             advection=:skew, phases=pts, latent_scheme=:implicit)
            0.5 * dot(t[end].theta, M_pa * t[end].theta)
        end
        tc_pa = _v4_taylor_check(e -> obj_pa(th0_pa .+ e .* dir_pa),
                                 dot(adj_pa.grad_theta0, dir_pa))
        @test tc_pa.rel_g < 1.0e-6
        @test all(o -> o > 1.9, tc_pa.ords)
        @printf("G341(a) latent_implicit: box_rel=%.2e pa_mg_rel=%.2e\n", tc_li.rel_g, tc_pa.rel_g)
    end

    # =========================================================================
    # (b) Entropy viscosity (`ev > 0`)
    # =========================================================================
    @testset "G341 (b) entropy viscosity (ev > 0) box & PolarAnnulus" begin
        qt = Quadtree(0; Lx=1.0, cells_x=4, cells_y=4)
        ss = make_semstokes(qt, 2)
        sq = ss.su; N = sq.N; Np = ss.sp.N; lvs = Set(qt.leaves)
        M = semquad_mass(sq)
        th0 = [0.12 * sinpi(y) * cospi(x) + 0.04 * sinpi(2y) * cospi(2x) for (x, y) in sq.coords]
        dir = [0.05 * sinpi(y) * cospi(2x) + 0.03 * sinpi(2y) * cospi(x) for (x, y) in sq.coords]
        for (i, (x, y)) in enumerate(sq.coords)
            (y <= 1.0e-12 || y >= 1.0 - 1.0e-12) && (th0[i] = 0.0; dir[i] = 0.0)
        end

        # 1. Exact `<Jv, w> == <v, J'w>` for nu_max (ts=0) AND nu_e (ts=5, alpha=1,2), plus k_fun weak base
        for (ev_ts, ev_al, kf) in ((0, 2, nothing), (5, 2, nothing), (5, 1, nothing),
                                   (5, 2, (x, y) -> 1.0 + 0.3 * y))
            pr = Params(; Ra=2.0e3, eta_law=:expT, deta_T=2.0, bc=:free, k_fun=kf)
            mk = _v4_make_eta_expT(sq, pr, lvs)
            tr = _v4_fwd_traj(ss, qt, pr, th0, [0.005, 0.006], mk;
                              ev=0.5, ev_cmax=0.052, ev_alpha=ev_al, ev_timestep=ev_ts)
            st = tr[2]
            uf = vcat(st.ux, st.uz)
            ctx = QuaST._semquad_step_residual_ctx(
                ss, qt, pr, th0, tr[1].theta, st.theta, uf, st.pv, mk, lvs;
                dt=0.006, dt_prev=0.005, firststep=false,
                ev=0.5, ev_cmax=0.052, ev_alpha=ev_al, ev_timestep=ev_ts, use_mg=false)
            Mv = QuaST.buoyancy_mass_matrix(sq, pr)
            ntot = ctx.nf + ctx.nfp + ctx.nt
            v = [sin(1.1 * k) for k in 1:ntot]
            w = [cos(0.7 * k) for k in 1:ntot]
            Jv = QuaST.semquad_step_jvp(ctx, st.theta, uf, v, Mv;
                                        N=N, sq=sq, q=ss.q, pr=pr,
                                        ev=0.5, ev_cmax=0.052, ev_alpha=ev_al, ev_timestep=ev_ts)
            Jtw = semquad_adjoint_jtvp(ctx, st.theta, uf, w, Mv;
                                       N=N, sq=sq, q=ss.q, pr=pr)
            rel_dp = abs(dot(Jv, w) - dot(v, Jtw)) / max(abs(dot(Jv, w)), 1.0e-30)
            @test rel_dp < 1.0e-13
        end

        # 2. Multi-step transient + Revolve + `:mg` (0 sparse K) + FD Taylor O(eps^2)
        pr_ev = Params(; Ra=2.0e3, eta_law=:expT, deta_T=2.0, bc=:free)
        mk_ev = _v4_make_eta_expT(sq, pr_ev, lvs)
        dts = [0.004, 0.005, 0.004]
        ev_ts_vec = [0, 5, 5] # exercises BOTH nu_max (step 1) AND nu_e (steps 2-3)!
        tr_ev = _v4_fwd_traj(ss, qt, pr_ev, th0, dts, mk_ev;
                             ev=0.5, ev_cmax=0.052, ev_alpha=2, ev_timestep=ev_ts_vec)
        z2N = zeros(2 * N); zP = zeros(Np); zN = zeros(N)
        d_u = [z2N, z2N, z2N]; d_p = [zP, zP, zP]
        d_th = [zN, zN, M * tr_ev[end].theta]
        adj_d = solve_semquad_adjoint_transient(
            ss, qt, pr_ev, th0, tr_ev, mk_ev, d_u, d_p, d_th;
            ev=0.5, ev_cmax=0.052, ev_alpha=2, ev_timestep=ev_ts_vec,
            linear=:direct, tol=1.0e-11)
        adj_m = solve_semquad_adjoint_transient(
            ss, qt, pr_ev, th0, tr_ev, mk_ev, d_u, d_p, d_th;
            ev=0.5, ev_cmax=0.052, ev_alpha=2, ev_timestep=ev_ts_vec,
            linear=:mg, tol=1.0e-10, mg_tol=1.0e-6)
        @test adj_m.adjoints[end].ctx.sys.K === nothing
        @test norm(adj_d.grad_theta0 - adj_m.grad_theta0) / norm(adj_d.grad_theta0) < 1.0e-8

        rev_ev = solve_semquad_adjoint_revolve(
            ss, qt, pr_ev, th0, dts, mk_ev,
            (n, st) -> (z2N, zP, n == 3 ? (M * st.theta) : zN);
            snaps=2, ev=0.5, ev_cmax=0.052, ev_alpha=2, ev_timestep=ev_ts_vec,
            tol=1.0e-11, newton_tol=1.0e-12)
        @test norm(rev_ev.grad_theta0 - adj_d.grad_theta0) / norm(adj_d.grad_theta0) < 1.0e-11

        obj_ev(th_in) = begin
            t = _v4_fwd_traj(ss, qt, pr_ev, th_in, dts, mk_ev;
                             ev=0.5, ev_cmax=0.052, ev_alpha=2, ev_timestep=ev_ts_vec)
            0.5 * dot(t[end].theta, M * t[end].theta)
        end
        tc_ev = _v4_taylor_check(e -> obj_ev(th0 .+ e .* dir), dot(adj_d.grad_theta0, dir);
                                 eps_list=(5.0e-4, 2.5e-4, 1.25e-4, 6.25e-5), fd_eps=1.0e-6)
        @test tc_ev.rel_g < 1.0e-5
        @test all(o -> o > 1.9, tc_ev.ords)

        # 3. Mapped PolarAnnulus with ev=0.5, ev_timestep=5
        g_pa = PolarAnnulus(1.22, 2.22, pi / 2)
        qt_pa = Quadtree(0; Lx=1.0, cells_x=3, cells_y=3)
        ss_pa = make_semstokes(qt_pa, 2; geom=g_pa)
        sq_pa = ss_pa.su; Npa = sq_pa.N; lvs_pa = Set(qt_pa.leaves)
        M_pa = semquad_mass(sq_pa)
        pr_pa = Params(; Ra=1.5e3, eta_law=:expT, deta_T=2.0, bc=:free)
        mk_pa = _v4_make_eta_expT(sq_pa, pr_pa, lvs_pa)
        th0_pa = [0.10 * sinpi(height(g_pa, x, y)) * cos(2 * atan(y, x)) for (x, y) in sq_pa.coords]
        dir_pa = [0.05 * sinpi(height(g_pa, x, y)) * sin(2 * atan(y, x)) for (x, y) in sq_pa.coords]
        for (i, (x, y)) in enumerate(sq_pa.coords)
            h = height(g_pa, x, y)
            (h <= 1.0e-12 || h >= 1.0 - 1.0e-12) && (th0_pa[i] = 0.0; dir_pa[i] = 0.0)
        end
        dts_pa = [0.004, 0.005]
        tr_pa = _v4_fwd_traj(ss_pa, qt_pa, pr_pa, th0_pa, dts_pa, mk_pa;
                             ev=0.5, ev_cmax=0.052, ev_alpha=2, ev_timestep=5)
        adj_pa = solve_semquad_adjoint_transient(
            ss_pa, qt_pa, pr_pa, th0_pa, tr_pa, mk_pa,
            [zeros(2 * Npa), zeros(2 * Npa)], [zeros(ss_pa.sp.N), zeros(ss_pa.sp.N)],
            [zeros(Npa), M_pa * tr_pa[end].theta];
            ev=0.5, ev_cmax=0.052, ev_alpha=2, ev_timestep=5, linear=:direct, tol=1.0e-11)
        obj_pa(th_in) = begin
            t = _v4_fwd_traj(ss_pa, qt_pa, pr_pa, th_in, dts_pa, mk_pa;
                             ev=0.5, ev_cmax=0.052, ev_alpha=2, ev_timestep=5)
            0.5 * dot(t[end].theta, M_pa * t[end].theta)
        end
        tc_pa = _v4_taylor_check(e -> obj_pa(th0_pa .+ e .* dir_pa),
                                 dot(adj_pa.grad_theta0, dir_pa);
                                 eps_list=(5.0e-4, 2.5e-4, 1.25e-4), fd_eps=1.0e-6)
        @test tc_pa.rel_g < 1.0e-5
        @test all(o -> o > 1.9, tc_pa.ords)
        @printf("G341(b) ev>0: box_rel=%.2e pa_rel=%.2e\n", tc_ev.rel_g, tc_pa.rel_g)
    end

    # =========================================================================
    # (c) 4-block strain weakening (`weak_active(pr)`)
    # =========================================================================
    @testset "G341 (c) 4-block strain weakening (box, 2:1 AMR, PolarAnnulus)" begin
        # 2:1 non-conforming AMR box
        qt = Quadtree(2; Lx=1.0, cells_x=2, cells_y=2)
        refine!(qt, (0, 0, 0)); balance!(qt)
        ss = make_semstokes(qt, 2)
        sq = ss.su; sp = ss.sp; N = sq.N; Np = sp.N
        lvs = Set(qt.leaves); plvs = Set(sp.leaves)
        M = semquad_mass(sq)
        th0 = [0.12 * sinpi(y) * cospi(x) for (x, y) in sq.coords]
        chi0 = [0.25 + 0.15 * sinpi(y) * cospi(x) for (x, y) in sq.coords]
        dir_th = [0.04 * sinpi(y) * cospi(2x) for (x, y) in sq.coords]
        dir_ch = [0.05 * cospi(x) * sinpi(y) + 0.02 for (x, y) in sq.coords]
        for (i, (x, y)) in enumerate(sq.coords)
            (y <= 1.0e-12 || y >= 1.0 - 1.0e-12) && (th0[i] = 0.0; dir_th[i] = 0.0)
        end
        # Project chi0 & dir_ch onto hanging-node conforming space
        e_ch = QuaST.semquad_weakening_parts(
            sq, sp, qt, Params(; Ra=1.0e4, yield_c=0.5, eta_min=1.0e-3, weak_f=0.4, weak_eps_ref=1.0),
            chi0, chi0, th0, zeros(N), zeros(N), zeros(Np), 0.01, 0.01, true)
        chi0 = e_ch.Cfree * chi0[e_ch.free]
        dir_ch = e_ch.Cfree * dir_ch[e_ch.free]

        # 1. Exact 4-block `<Jv, w> == <v, J'w>` for :rate (with Di>0 dissipation!) & :linear
        for (wmode, di_v) in ((:rate, 0.2), (:linear, 0.0))
            pr = Params(; Ra=2.5e3, eta_law=:expT, deta_T=2.0, bc=:free,
                        Di=di_v, heating_dissipation=(di_v > 0.0), heating_adiabatic=false,
                        yield_c=15.0, yield_phi=0.2, yield_taumax=1.0e6,
                        yield_damper=0.2, eta_min=0.05, eta_max=10.0,
                        weak_f=0.4, weak_eps_ref=2.0, weak_mode=wmode)
            mk = _v4_make_eta_dp(sq, sp, pr, lvs, plvs)
            tr = _v4_fwd_traj(ss, qt, pr, th0, [0.002], mk; chi0=chi0)
            st = tr[1]
            uf = vcat(st.ux, st.uz)
            ctx = QuaST._semquad_step_residual_ctx(
                ss, qt, pr, th0, th0, st.theta, uf, st.pv, mk, lvs;
                dt=0.002, dt_prev=0.002, firststep=true,
                chi=st.chi, chi_n=chi0, chi_nm1=chi0, use_mg=false)
            Mv = QuaST.buoyancy_mass_matrix(sq, pr)
            ntot = ctx.nf + ctx.nfp + ctx.nt + ctx.nw
            v = [sin(1.2 * k) for k in 1:ntot]
            w = [cos(0.8 * k) for k in 1:ntot]
            Jv = QuaST.semquad_step_jvp(ctx, st.theta, uf, v, Mv; N=N, sq=sq, q=ss.q, pr=pr)
            Jtw = semquad_adjoint_jtvp(ctx, st.theta, uf, w, Mv; N=N, sq=sq, q=ss.q, pr=pr)
            rel_dp = abs(dot(Jv, w) - dot(v, Jtw)) / max(abs(dot(Jv, w)), 1.0e-30)
            @test rel_dp < 1.0e-13
        end

        # 2. Multi-step transient + Revolve + `:mg` (0 sparse K) + FD Taylor for BOTH theta0 & chi0
        pr_wk = Params(; Ra=2.5e3, eta_law=:expT, deta_T=2.0, bc=:free,
                       Di=0.2, heating_dissipation=true, heating_adiabatic=false,
                       yield_c=15.0, yield_phi=0.2, yield_taumax=1.0e6,
                       yield_damper=0.2, eta_min=0.05, eta_max=10.0,
                       weak_f=0.4, weak_eps_ref=2.0, weak_mode=:rate)
        mk_wk = _v4_make_eta_dp(sq, sp, pr_wk, lvs, plvs)
        dts = [0.002, 0.0025, 0.002]
        tr_wk = _v4_fwd_traj(ss, qt, pr_wk, th0, dts, mk_wk; chi0=chi0)
        @test norm(tr_wk[end].chi - chi0) / max(norm(chi0), 1.0e-12) > 1.0e-3
        z2N = zeros(2 * N); zP = zeros(Np); zN = zeros(N)
        d_u = [z2N, z2N, z2N]; d_p = [zP, zP, zP]
        d_th = [zN, zN, M * tr_wk[end].theta]
        d_ch = [zN, zN, M * tr_wk[end].chi]
        adj_d = solve_semquad_adjoint_transient(
            ss, qt, pr_wk, th0, tr_wk, mk_wk, d_u, d_p, d_th;
            chi0=chi0, dPhi_dchi_list=d_ch, linear=:direct, tol=1.0e-11)
        adj_m = solve_semquad_adjoint_transient(
            ss, qt, pr_wk, th0, tr_wk, mk_wk, d_u, d_p, d_th;
            chi0=chi0, dPhi_dchi_list=d_ch, linear=:mg, tol=1.0e-10, mg_tol=1.0e-6)
        @test adj_m.adjoints[end].ctx.sys.K === nothing
        @test norm(adj_d.grad_theta0 - adj_m.grad_theta0) / norm(adj_d.grad_theta0) < 1.0e-8
        @test norm(adj_d.grad_chi0 - adj_m.grad_chi0) / norm(adj_d.grad_chi0) < 1.0e-8

        rev_wk = solve_semquad_adjoint_revolve(
            ss, qt, pr_wk, th0, dts, mk_wk,
            (n, st) -> (z2N, zP, n == 3 ? (M * st.theta) : zN, n == 3 ? (M * st.chi) : zN);
            snaps=2, sens_params=[:Ra], chi0=chi0, tol=1.0e-11, newton_tol=1.0e-12)
        @test norm(rev_wk.grad_theta0 - adj_d.grad_theta0) / norm(adj_d.grad_theta0) < 1.0e-11
        @test norm(rev_wk.grad_chi0 - adj_d.grad_chi0) / norm(adj_d.grad_chi0) < 1.0e-11

        obj_wk(th_in, ch_in) = begin
            t = _v4_fwd_traj(ss, qt, pr_wk, th_in, dts, mk_wk; chi0=ch_in)
            0.5 * dot(t[end].theta, M * t[end].theta) + 0.5 * dot(t[end].chi, M * t[end].chi)
        end
        tc_th = _v4_taylor_check(e -> obj_wk(th0 .+ e .* dir_th, chi0),
                                 dot(adj_d.grad_theta0, dir_th);
                                 eps_list=(2.0e-4, 1.0e-4, 5.0e-5), fd_eps=1.0e-6)
        tc_ch = _v4_taylor_check(e -> obj_wk(th0, chi0 .+ e .* dir_ch),
                                 dot(adj_d.grad_chi0, dir_ch);
                                 eps_list=(2.0e-4, 1.0e-4, 5.0e-5), fd_eps=1.0e-6)
        @test tc_th.rel_g < 1.0e-5
        @test all(o -> o > 1.9, tc_th.ords)
        @test tc_ch.rel_g < 1.0e-5
        @test all(o -> o > 1.9, tc_ch.ords)

        # Ra sensitivity
        g_Ra = semquad_sensitivity_gradient(
            ss, qt, pr_wk, tr_wk, adj_d.adjoints, mk_wk, :Ra; theta0=th0, chi0=chi0)
        @test abs(g_Ra - rev_wk.sens[:Ra]) / max(abs(g_Ra), 1.0e-12) < 1.0e-10
        eps_Ra = 1.0e-4 * pr_wk.Ra
        obj_wk_Ra(dRa) = begin
            p2 = QuaST._copy_params(pr_wk; Ra=pr_wk.Ra + dRa)
            t = _v4_fwd_traj(ss, qt, p2, th0, dts, _v4_make_eta_dp(sq, sp, p2, lvs, plvs); chi0=chi0)
            0.5 * dot(t[end].theta, M * t[end].theta) + 0.5 * dot(t[end].chi, M * t[end].chi)
        end
        g_Ra_fd = (obj_wk_Ra(eps_Ra) - obj_wk_Ra(-eps_Ra)) / (2.0 * eps_Ra)
        @test abs(g_Ra - g_Ra_fd) / max(abs(g_Ra_fd), 1.0e-12) < 1.0e-5

        # Mapped PolarAnnulus 4-block weakening Taylor FD (`V4-P2-06`)
        g_pa = PolarAnnulus(1.22, 2.22, pi / 2)
        qt_pa = Quadtree(0; Lx=1.0, cells_x=2, cells_y=2)
        ss_pa = make_semstokes(qt_pa, 2; geom=g_pa)
        sq_pa = ss_pa.su; sp_pa = ss_pa.sp; Npa = sq_pa.N; Nppa = sp_pa.N
        lvs_pa = Set(qt_pa.leaves); plvs_pa = Set(sp_pa.leaves)
        M_pa = semquad_mass(sq_pa)
        pr_wpa = Params(; Ra=2.0e3, eta_law=:expT, deta_T=2.0, bc=:free,
                        Di=0.1, heating_dissipation=true, heating_adiabatic=false,
                        yield_c=0.35, yield_phi=0.25, yield_taumax=1.0e5,
                        yield_damper=0.1, eta_min=1.0e-3, eta_max=10.0,
                        weak_f=0.5, weak_eps_ref=1.5, weak_mode=:rate)
        mk_wpa = _v4_make_eta_dp(sq_pa, sp_pa, pr_wpa, lvs_pa, plvs_pa)
        th0_pa = [0.08 * sinpi(height(g_pa, x, y)) * cos(2 * atan(y, x)) for (x, y) in sq_pa.coords]
        dir_th_pa = [0.04 * sinpi(height(g_pa, x, y)) * sin(2 * atan(y, x)) for (x, y) in sq_pa.coords]
        for (i, (x, y)) in enumerate(sq_pa.coords)
            h = height(g_pa, x, y)
            (h <= 1.0e-12 || h >= 1.0 - 1.0e-12) && (th0_pa[i] = 0.0; dir_th_pa[i] = 0.0)
        end
        chi0_pa = [0.20 + 0.06 * sinpi(height(g_pa, x, y)) * cos(2 * atan(y, x)) for (x, y) in sq_pa.coords]
        dir_ch_pa = [0.03 * cos(2 * atan(y, x)) * sinpi(height(g_pa, x, y)) + 0.01 for (x, y) in sq_pa.coords]
        dts_wpa = [0.004, 0.004]
        tr_wpa = _v4_fwd_traj(ss_pa, qt_pa, pr_wpa, th0_pa, dts_wpa, mk_wpa; chi0=chi0_pa)
        z2pa = zeros(2 * Npa); zPpa = zeros(Nppa); zNpa = zeros(Npa)
        adj_wpa = solve_semquad_adjoint_transient(
            ss_pa, qt_pa, pr_wpa, th0_pa, tr_wpa, mk_wpa,
            [z2pa, z2pa], [zPpa, zPpa], [zNpa, M_pa * tr_wpa[end].theta];
            chi0=chi0_pa, dPhi_dchi_list=[zNpa, M_pa * tr_wpa[end].chi],
            linear=:direct, tol=1.0e-11)
        obj_wpa(th_in, ch_in) = begin
            t = _v4_fwd_traj(ss_pa, qt_pa, pr_wpa, th_in, dts_wpa, mk_wpa; chi0=ch_in)
            0.5 * dot(t[end].theta, M_pa * t[end].theta) + 0.5 * dot(t[end].chi, M_pa * t[end].chi)
        end
        tc_pa_th = _v4_taylor_check(e -> obj_wpa(th0_pa .+ e .* dir_th_pa, chi0_pa),
                                    dot(adj_wpa.grad_theta0, dir_th_pa);
                                    eps_list=(2.0e-4, 1.0e-4, 5.0e-5), fd_eps=1.0e-6)
        tc_pa_ch = _v4_taylor_check(e -> obj_wpa(th0_pa, chi0_pa .+ e .* dir_ch_pa),
                                    dot(adj_wpa.grad_chi0, dir_ch_pa);
                                    eps_list=(2.0e-4, 1.0e-4, 5.0e-5), fd_eps=1.0e-6)
        @test tc_pa_th.rel_g < 1.0e-5
        @test all(o -> o > 1.9, tc_pa_th.ords)
        @test tc_pa_ch.rel_g < 1.0e-5
        @test all(o -> o > 1.9, tc_pa_ch.ords)
        @printf("G341(c) 4-block weak AMR & PolarAnnulus: th_rel=%.2e chi_rel=%.2e Ra_rel=%.2e pa_th=%.2e pa_chi=%.2e\n",
                tc_th.rel_g, tc_ch.rel_g, abs(g_Ra - g_Ra_fd) / abs(g_Ra_fd),
                tc_pa_th.rel_g, tc_pa_ch.rel_g)
    end

    # =========================================================================
    # (d) Maxwell viscoelasticity (`:split`) & VEP (`:return_mapping`)
    # =========================================================================
    @testset "G341 (d) Maxwell :split & VEP :return_mapping (exact VJP + transient + MG + SemDGP)" begin
        # 1. Unit exact dot-product checks (< 1e-13)
        for (geom, gauge) in ((CartesianBox(1.0), :none),
                              (CartesianBox(1.0), :x_translation),
                              (PolarAnnulus(1.22, 2.22, pi / 2), :rotation),
                              (AxisymmetricShell(1.22, 2.22), :none))
            qt_u = Quadtree(2; Lx=1.0, cells_x=2, cells_y=2)
            refine!(qt_u, (0, 0, 0)); balance!(qt_u)
            sq_u = make_semquad(qt_u, 2; geom=geom)
            Nu = sq_u.N
            exx = [sin(1.1 * i) for i in 1:Nu]
            eyy = [cos(0.7 * i) for i in 1:Nu]
            exy = [sin(0.5 * i + 0.3) for i in 1:Nu]
            vu = [cos(0.9 * i) for i in 1:(2 * Nu)]
            fv_el = QuaST._semquad_elastic_load(geom, sq_u, (exx, eyy, exy))
            if gauge === :rotation
                ztf = 0.0; nz = 0.0
                for (gid, pt) in enumerate(sq_u.coords)
                    zx = -pt[2]; zy = pt[1]
                    ztf += fv_el[gid] * zx + fv_el[Nu + gid] * zy
                    nz += zx * zx + zy * zy
                end
                ap = ztf / nz
                for (gid, pt) in enumerate(sq_u.coords)
                    fv_el[gid] -= ap * (-pt[2]); fv_el[Nu + gid] -= ap * pt[1]
                end
            elseif gauge === :x_translation
                mx = sum(@view fv_el[1:Nu]) / Nu
                for gid in 1:Nu; fv_el[gid] -= mx; end
            end
            gxx, gyy, gxy = QuaST._semquad_adj_elastic_load_T(geom, sq_u, vu; gauge=gauge)
            lhs = dot(fv_el, vu)
            rhs = dot(exx, gxx) + dot(eyy, gyy) + dot(exy, gxy)
            @test abs(lhs - rhs) / max(abs(lhs), 1.0e-30) < 1.0e-13

            # Exact nodal strain-rate & spin transpose (< 1e-13)
            ux_t = [sin(0.6 * i) for i in 1:Nu]; uz_t = [cos(0.8 * i) for i in 1:Nu]
            eps_f = QuaST.semquad_strain_rate_components(sq_u, ux_t, uz_t)
            w_f = QuaST.semquad_spin_component(sq_u, ux_t, uz_t)
            a_xx = [sin(1.4 * i) for i in 1:Nu]; a_zz = [cos(1.2 * i) for i in 1:Nu]
            a_xz = [sin(0.9 * i) for i in 1:Nu]; a_w = [cos(0.4 * i) for i in 1:Nu]
            gu_n = zeros(2 * Nu)
            QuaST._semquad_nodal_strain_spin_T!(gu_n, sq_u, a_xx, a_zz, a_xz, a_w)
            lhs_n = dot(eps_f.exx, a_xx) + dot(eps_f.ezz, a_zz) + dot(eps_f.exz, a_xz) + dot(w_f, a_w)
            rhs_n = dot(vcat(ux_t, uz_t), gu_n)
            @test abs(lhs_n - rhs_n) / max(abs(lhs_n), 1.0e-30) < 1.0e-13
        end

        # Pointwise VJP checks for corotate, vep_return_map, vep_dissipation
        for ex_flag in (false, true)
            txx, tyy, txy, wxy, dt = 1.2, -0.7, 0.5, 0.35, 0.2
            gx, gy, gxy = 0.8, -0.4, 1.1
            vjp = QuaST._maxwell_corotate_vjp(txx, tyy, txy, wxy, dt, gx, gy, gxy; exact=ex_flag)
            fcor(a, b, c, w) = begin
                r = ex_flag ? maxwell_stress_corotate_exact(a, b, c, w, dt) :
                              maxwell_stress_corotate(a, b, c, w, dt)
                gx * r[1] + gy * r[2] + gxy * r[3]
            end
            h = 1.0e-6
            @test abs(vjp[1] - (fcor(txx + h, tyy, txy, wxy) - fcor(txx - h, tyy, txy, wxy)) / (2h)) < 1.0e-9
            @test abs(vjp[2] - (fcor(txx, tyy + h, txy, wxy) - fcor(txx, tyy - h, txy, wxy)) / (2h)) < 1.0e-9
            @test abs(vjp[3] - (fcor(txx, tyy, txy + h, wxy) - fcor(txx, tyy, txy - h, wxy)) / (2h)) < 1.0e-9
            @test abs(vjp[4] - (fcor(txx, tyy, txy, wxy + h) - fcor(txx, tyy, txy, wxy - h)) / (2h)) < 1.0e-9
        end
        for ty_v in (50.0, 0.6) # viscoelastic & actively yielding
            args0 = [0.4, -0.3, 0.5, 0.7, -0.5, 0.3, 1.8, ty_v]
            G_v = 12.0; dt_v = 0.1; damp = 0.05
            w_rm = (0.7, 0.5, -0.3, 0.9, -0.4, 0.6, 0.2)
            v_rm = QuaST._vep_return_map_vjp(args0[1], args0[2], args0[3], args0[4], args0[5], args0[6],
                                             args0[7], G_v, dt_v, args0[8], w_rm...; eta_damper=damp)
            frm(a) = begin
                r = vep_return_map(a[1], a[2], a[3], a[4], a[5], a[6], a[7], G_v, dt_v, a[8]; eta_damper=damp)
                w_rm[1] * r.eta_vep + w_rm[2] * r.tau_xx + w_rm[3] * r.tau_yy + w_rm[4] * r.tau_xy +
                w_rm[5] * r.el_xx + w_rm[6] * r.el_yy + w_rm[7] * r.el_xy
            end
            v_ds = QuaST._vep_dissipation_vjp(args0[1], args0[2], args0[3], args0[4], args0[5], args0[6],
                                              args0[7], G_v, dt_v, args0[8], 1.3; eta_damper=damp)
            fds(a) = 1.3 * vep_dissipation(a[1], a[2], a[3], a[4], a[5], a[6], a[7], G_v, dt_v, a[8];
                                           eta_damper=damp).phi_irr
            h = 1.0e-7
            rm_vec = [v_rm.g_eh_xx, v_rm.g_eh_yy, v_rm.g_eh_xy, v_rm.g_rxx, v_rm.g_ryy, v_rm.g_rxy, v_rm.g_eta_v, v_rm.g_tau_y]
            ds_vec = [v_ds.g_eh_xx, v_ds.g_eh_yy, v_ds.g_eh_xy, v_ds.g_rxx, v_ds.g_ryy, v_ds.g_rxy, v_ds.g_eta_v, v_ds.g_tau_y]
            for j in 1:8
                ap = copy(args0); ap[j] += h
                am = copy(args0); am[j] -= h
                @test abs(rm_vec[j] - (frm(ap) - frm(am)) / (2h)) < 1.0e-8 * max(abs(rm_vec[j]), 1.0)
                @test abs(ds_vec[j] - (fds(ap) - fds(am)) / (2h)) < 1.0e-8 * max(abs(ds_vec[j]), 1.0)
            end
        end

        # 2. Full Maxwell `:split` with spatially varying G_fun, exact corot load, Di>0 vep_dissipation
        qt = Quadtree(0; Lx=1.0, cells_x=3, cells_y=3)
        ss = make_semstokes(qt, 2)
        sq = ss.su; sp = ss.sp; N = sq.N; Np = sp.N
        lvs = Set(qt.leaves); plvs = Set(sp.leaves)
        M = semquad_mass(sq)
        pr_mx = Params(; Ra=1.5e3, eta_law=:expT, deta_T=2.0, bc=:free,
                       Di=0.15, heating_dissipation=true, heating_adiabatic=false,
                       G_fun=(x, y) -> 80.0 + 40.0 * y,
                       maxwell_corot_load=true, maxwell_corotation=:exact,
                       maxwell_vep=:split)
        mk_mx = _v4_make_eta_expT(sq, pr_mx, lvs)
        th0 = [0.10 * sinpi(y) * cospi(x) for (x, y) in sq.coords]
        dir_th = [0.05 * sinpi(y) * cospi(2x) for (x, y) in sq.coords]
        for (i, (x, y)) in enumerate(sq.coords)
            (y <= 1.0e-12 || y >= 1.0 - 1.0e-12) && (th0[i] = 0.0; dir_th[i] = 0.0)
        end
        txx0 = [3.0 * sinpi(x) * sinpi(y) for (x, y) in sq.coords]
        tyy0 = [-3.0 * sinpi(x) * sinpi(y) for (x, y) in sq.coords]
        txy0 = [2.0 * cospi(x) * sinpi(y) for (x, y) in sq.coords]
        d_txx = [1.0 * cospi(2x) * sinpi(y) for (x, y) in sq.coords]
        d_tyy = [-1.0 * sinpi(x) * sinpi(2y) for (x, y) in sq.coords]
        d_txy = [0.8 * sinpi(2x) * sinpi(y) for (x, y) in sq.coords]
        dts = [0.005, 0.006, 0.005]
        tr_mx = _v4_fwd_traj(ss, qt, pr_mx, th0, dts, mk_mx; txx0=txx0, tyy0=tyy0, txy0=txy0)
        z2N = zeros(2 * N); zP = zeros(Np); zN = zeros(N)
        d_u = [z2N, z2N, z2N]; d_p = [zP, zP, zP]
        d_th = [zN, zN, M * tr_mx[end].theta]
        d_tau = [nothing, nothing, (M * tr_mx[end].txx, M * tr_mx[end].tyy, M * tr_mx[end].txy)]
        adj_d = solve_semquad_adjoint_transient(
            ss, qt, pr_mx, th0, tr_mx, mk_mx, d_u, d_p, d_th;
            txx0=txx0, tyy0=tyy0, txy0=txy0, dPhi_dtau_list=d_tau,
            linear=:direct, tol=1.0e-11)
        adj_m = solve_semquad_adjoint_transient(
            ss, qt, pr_mx, th0, tr_mx, mk_mx, d_u, d_p, d_th;
            txx0=txx0, tyy0=tyy0, txy0=txy0, dPhi_dtau_list=d_tau,
            linear=:mg, tol=1.0e-10, mg_tol=1.0e-6)
        @test adj_m.adjoints[end].ctx.sys.K === nothing
        @test norm(adj_d.grad_theta0 - adj_m.grad_theta0) / norm(adj_d.grad_theta0) < 1.0e-8
        @test norm(adj_d.grad_tau0.txx - adj_m.grad_tau0.txx) / norm(adj_d.grad_tau0.txx) < 1.0e-8

        rev_mx = solve_semquad_adjoint_revolve(
            ss, qt, pr_mx, th0, dts, mk_mx,
            (n, st) -> (z2N, zP, n == 3 ? (M * st.theta) : zN,
                        n == 3 ? (M * st.txx, M * st.tyy, M * st.txy) : nothing);
            snaps=2, sens_params=[:Ra], txx0=txx0, tyy0=tyy0, txy0=txy0,
            tol=1.0e-11, newton_tol=1.0e-12)
        @test norm(rev_mx.grad_theta0 - adj_d.grad_theta0) / norm(adj_d.grad_theta0) < 1.0e-11
        @test norm(rev_mx.grad_tau0.txx - adj_d.grad_tau0.txx) / norm(adj_d.grad_tau0.txx) < 1.0e-11

        obj_mx(th_in, tx_in, ty_in, tz_in) = begin
            t = _v4_fwd_traj(ss, qt, pr_mx, th_in, dts, mk_mx;
                             txx0=tx_in, tyy0=ty_in, txy0=tz_in)
            stf = t[end]
            0.5 * (dot(stf.theta, M * stf.theta) +
                   dot(stf.txx, M * stf.txx) + dot(stf.tyy, M * stf.tyy) + dot(stf.txy, M * stf.txy))
        end
        tc_mx_th = _v4_taylor_check(e -> obj_mx(th0 .+ e .* dir_th, txx0, tyy0, txy0),
                                    dot(adj_d.grad_theta0, dir_th))
        g_tau_dot = dot(adj_d.grad_tau0.txx, d_txx) + dot(adj_d.grad_tau0.tyy, d_tyy) +
                    dot(adj_d.grad_tau0.txy, d_txy)
        tc_mx_tau = _v4_taylor_check(
            e -> obj_mx(th0, txx0 .+ e .* d_txx, tyy0 .+ e .* d_tyy, txy0 .+ e .* d_txy),
            g_tau_dot;
            eps_list=(1.0e-2, 5.0e-3, 2.5e-3, 1.25e-3), fd_eps=1.0e-4)
        @test tc_mx_th.rel_g < 1.0e-6
        @test all(o -> o > 1.9, tc_mx_th.ords)
        @test tc_mx_tau.rel_g < 1.0e-6
        @test all(o -> o > 1.9, tc_mx_tau.ords)

        # Ra sensitivity on Maxwell `:split`
        g_Ra_mx = semquad_sensitivity_gradient(
            ss, qt, pr_mx, tr_mx, adj_d.adjoints, mk_mx, :Ra;
            theta0=th0, txx0=txx0, tyy0=tyy0, txy0=txy0)
        @test abs(g_Ra_mx - rev_mx.sens[:Ra]) / max(abs(g_Ra_mx), 1.0e-12) < 1.0e-10
        eps_Ra = 1.0e-4 * pr_mx.Ra
        obj_mx_Ra(dRa) = begin
            p2 = QuaST._copy_params(pr_mx; Ra=pr_mx.Ra + dRa)
            t = _v4_fwd_traj(ss, qt, p2, th0, dts, _v4_make_eta_expT(sq, p2, lvs);
                             txx0=txx0, tyy0=tyy0, txy0=txy0)
            stf = t[end]
            0.5 * (dot(stf.theta, M * stf.theta) +
                   dot(stf.txx, M * stf.txx) + dot(stf.tyy, M * stf.tyy) + dot(stf.txy, M * stf.txy))
        end
        g_Ra_mx_fd = (obj_mx_Ra(eps_Ra) - obj_mx_Ra(-eps_Ra)) / (2.0 * eps_Ra)
        @test abs(g_Ra_mx - g_Ra_mx_fd) / max(abs(g_Ra_mx_fd), 1.0e-12) < 1.0e-5

        # 3. True VEP `:return_mapping` (actively yielding + damper + Di>0 + SemDGP + 4-block weakening!)
        ss_dgp = make_semstokes(qt, 2; pressure=:discontinuous)
        sq_d = ss_dgp.su; sp_d = ss_dgp.sp; Nd = sq_d.N; Npd = sp_d.N
        lvs_d = Set(qt.leaves); plvs_d = Set(sp_d.leaves)
        pr_vep = Params(; Ra=2.5e3, eta_law=:expT, deta_T=2.0, bc=:free,
                        Di=0.1, heating_dissipation=true, heating_adiabatic=false,
                        shear_modulus=60.0, maxwell_corot_load=true,
                        maxwell_corotation=:linear, maxwell_vep=:return_mapping,
                        yield_c=0.35, yield_phi=0.25, yield_taumax=1.0e5,
                        yield_damper=0.1, eta_min=1.0e-3, eta_max=10.0,
                        weak_f=0.5, weak_eps_ref=2.0, weak_mode=:rate)
        mk_vep = _v4_make_eta_expT(sq_d, pr_vep, lvs_d) # pure viscous base; VEP return map handles yielding!
        chi0_v = [0.2 + 0.1 * sinpi(y) * cospi(x) for (x, y) in sq_d.coords]
        d_chi_v = [0.04 * cospi(x) * sinpi(y) + 0.02 for (x, y) in sq_d.coords]
        txx0_v = 0.1 .* txx0; tyy0_v = 0.1 .* tyy0; txy0_v = 0.1 .* txy0
        d_txx_v = 0.1 .* d_txx; d_tyy_v = 0.1 .* d_tyy; d_txy_v = 0.1 .* d_txy
        dts_v = [0.004, 0.004]
        tr_vep = _v4_fwd_traj(ss_dgp, qt, pr_vep, th0, dts_v, mk_vep;
                              chi0=chi0_v, txx0=txx0_v, tyy0=tyy0_v, txy0=txy0_v)
        z2Nd = zeros(2 * Nd); zPd = zeros(Npd); zNd = zeros(Nd)
        d_th_v = [zNd, M * tr_vep[end].theta]
        d_ch_v = [zNd, M * tr_vep[end].chi]
        d_tau_v = [nothing, (M * tr_vep[end].txx, M * tr_vep[end].tyy, M * tr_vep[end].txy)]
        adj_vd = solve_semquad_adjoint_transient(
            ss_dgp, qt, pr_vep, th0, tr_vep, mk_vep, [z2Nd, z2Nd], [zPd, zPd], d_th_v;
            chi0=chi0_v, dPhi_dchi_list=d_ch_v,
            txx0=txx0_v, tyy0=tyy0_v, txy0=txy0_v, dPhi_dtau_list=d_tau_v,
            linear=:direct, tol=1.0e-11)
        adj_vm = solve_semquad_adjoint_transient(
            ss_dgp, qt, pr_vep, th0, tr_vep, mk_vep, [z2Nd, z2Nd], [zPd, zPd], d_th_v;
            chi0=chi0_v, dPhi_dchi_list=d_ch_v,
            txx0=txx0_v, tyy0=tyy0_v, txy0=txy0_v, dPhi_dtau_list=d_tau_v,
            linear=:mg, tol=1.0e-10, mg_tol=1.0e-6)
        @test adj_vm.adjoints[end].ctx.sys.K === nothing
        @test norm(adj_vd.grad_theta0 - adj_vm.grad_theta0) / norm(adj_vd.grad_theta0) < 1.0e-7
        @test norm(adj_vd.grad_tau0.txx - adj_vm.grad_tau0.txx) / norm(adj_vd.grad_tau0.txx) < 1.0e-7
        @test norm(adj_vd.grad_chi0 - adj_vm.grad_chi0) / norm(adj_vd.grad_chi0) < 1.0e-7

        rev_vep = solve_semquad_adjoint_revolve(
            ss_dgp, qt, pr_vep, th0, dts_v, mk_vep,
            (n, st) -> (z2Nd, zPd,
                        n == 2 ? (M * st.theta) : zNd,
                        n == 2 ? (M * st.chi) : zNd,
                        n == 2 ? (M * st.txx, M * st.tyy, M * st.txy) : nothing);
            snaps=2, chi0=chi0_v, txx0=txx0_v, tyy0=tyy0_v, txy0=txy0_v,
            tol=1.0e-11, newton_tol=1.0e-12)
        @test norm(rev_vep.grad_theta0 - adj_vd.grad_theta0) / norm(adj_vd.grad_theta0) < 1.0e-11
        @test norm(rev_vep.grad_chi0 - adj_vd.grad_chi0) / norm(adj_vd.grad_chi0) < 1.0e-11
        @test norm(rev_vep.grad_tau0.txx - adj_vd.grad_tau0.txx) / norm(adj_vd.grad_tau0.txx) < 1.0e-11

        obj_vep(th_in, ch_in, tx_in, ty_in, tz_in) = begin
            t = _v4_fwd_traj(ss_dgp, qt, pr_vep, th_in, dts_v, mk_vep;
                             chi0=ch_in, txx0=tx_in, tyy0=ty_in, txy0=tz_in)
            stf = t[end]
            0.5 * (dot(stf.theta, M * stf.theta) + dot(stf.chi, M * stf.chi) +
                   dot(stf.txx, M * stf.txx) + dot(stf.tyy, M * stf.tyy) + dot(stf.txy, M * stf.txy))
        end
        tc_v_th = _v4_taylor_check(
            e -> obj_vep(th0 .+ e .* dir_th, chi0_v, txx0_v, tyy0_v, txy0_v),
            dot(adj_vd.grad_theta0, dir_th);
            eps_list=(2.0e-4, 1.0e-4, 5.0e-5), fd_eps=1.0e-6)
        tc_v_ch = _v4_taylor_check(
            e -> obj_vep(th0, chi0_v .+ e .* d_chi_v, txx0_v, tyy0_v, txy0_v),
            dot(adj_vd.grad_chi0, d_chi_v);
            eps_list=(2.0e-4, 1.0e-4, 5.0e-5), fd_eps=1.0e-6)
        gv_tau = dot(adj_vd.grad_tau0.txx, d_txx_v) + dot(adj_vd.grad_tau0.tyy, d_tyy_v) +
                 dot(adj_vd.grad_tau0.txy, d_txy_v)
        tc_v_tau = _v4_taylor_check(
            e -> obj_vep(th0, chi0_v, txx0_v .+ e .* d_txx_v, tyy0_v .+ e .* d_tyy_v, txy0_v .+ e .* d_txy_v),
            gv_tau;
            eps_list=(2.0e-4, 1.0e-4, 5.0e-5), fd_eps=1.0e-6)
        @test tc_v_th.rel_g < 1.0e-5
        @test all(o -> o > 1.9, tc_v_th.ords)
        @test tc_v_ch.rel_g < 1.0e-5
        @test all(o -> o > 1.9, tc_v_ch.ords)
        @test tc_v_tau.rel_g < 1.0e-5
        @test all(o -> o > 1.9, tc_v_tau.ords)
        @printf("G341(d) Maxwell+VEP+SemDGP+weak: mx_th=%.2e mx_tau=%.2e vep_th=%.2e vep_ch=%.2e vep_tau=%.2e\n",
                tc_mx_th.rel_g, tc_mx_tau.rel_g, tc_v_th.rel_g, tc_v_ch.rel_g, tc_v_tau.rel_g)
    end

    # =========================================================================
    # (e) End-to-end L-BFGS inversions + moving-ALE refusal intact
    # =========================================================================
    @testset "G341 (e) L-BFGS inversion with implicit latent + EV & moving-ALE guard" begin
        qt = Quadtree(0; Lx=1.0, cells_x=3, cells_y=3)
        ss = make_semstokes(qt, 2)
        sq = ss.su; N = sq.N; Np = ss.sp.N; lvs = Set(qt.leaves)
        M = semquad_mass(sq)
        pts = [PhaseTransition(0.55, 0.10, -0.05, 0.5, 0.04, 0.5, 0.35)]
        pr_inv = Params(; Ra=1.5e3, eta_law=:expT, deta_T=2.0, bc=:free,
                        latent_L=0.35, latent_mode=:per_phase)
        mk_inv = _v4_make_eta_expT(sq, pr_inv, lvs)
        th_true = [0.08 * sinpi(y) * cospi(x) for (x, y) in sq.coords]
        for (i, (x, y)) in enumerate(sq.coords)
            (y <= 1.0e-12 || y >= 1.0 - 1.0e-12) && (th_true[i] = 0.0)
        end
        dts = [0.005, 0.005]
        tr_obs = _v4_fwd_traj(ss, qt, pr_inv, th_true, dts, mk_inv;
                              phases=pts, latent_scheme=:implicit, ev=0.3, ev_timestep=5)
        th_obs = tr_obs[end].theta
        th_init = 0.3 .* th_true
        th_init_end = _v4_fwd_traj(ss, qt, pr_inv, th_init, dts, mk_inv;
                                   phases=pts, latent_scheme=:implicit, ev=0.3, ev_timestep=5)[end].theta
        mis0 = 0.5 * dot(th_obs .- th_init_end, M * (th_obs .- th_init_end))
        inv_ic = invert_semquad_initial_condition(
            ss, qt, pr_inv, th_obs, dts, mk_inv;
            theta_init=th_init, reg_h1=1.0e-8, phases=pts, latent_scheme=:implicit,
            ev=0.3, ev_timestep=5, maxiter=25, gtol=1.0e-9, adj_tol=1.0e-10)
        @test inv_ic.misfit < 1.0e-5 * mis0
        @test norm(inv_ic.theta0 - th_true) / norm(th_true) < 0.06

        # Parameter inversion for Ra under Maxwell viscoelasticity (scaled misfit so |g| >> gtol)
        pr_ra_true = Params(; Ra=1800.0, eta_law=:const, bc=:free, shear_modulus=80.0,
                            maxwell_corot_load=true, maxwell_corotation=:exact)
        pr_ra_init = QuaST._copy_params(pr_ra_true; Ra=1200.0)
        mk_c = (th, uf, pf=nothing, ch=nothing) -> ((x, y) -> 1.0, (x, y) -> 0.0, nothing)
        obs_ra = _v4_fwd_traj(ss, qt, pr_ra_true, th_true, dts, mk_c)[end].theta
        z2N = zeros(2 * N); zP = zeros(Np); zN = zeros(N)
        sc_p = 1.0e5
        inv_p = invert_semquad_parameters(
            ss, qt, pr_ra_init, th_true, dts, mk_c,
            (n, st) -> begin
                if n == 2
                    diff = st.theta .- obs_ra
                    return (0.5 * sc_p * dot(diff, M * diff), z2N, zP, (sc_p .* (M * diff)))
                end
                return (0.0, z2N, zP, zN)
            end,
            [:Ra]; maxiter=15, gtol=1.0e-8, adj_tol=1.0e-10)
        @test abs(inv_p.values[:Ra] - 1800.0) / 1800.0 < 1.0e-3

        # Moving-mesh ALE remains explicitly refused
        @test_throws ArgumentError QuaST._validate_adjoint_physics(pr_inv; moving_ale=true)
        @printf("G341(e) inversions: ic_misfit_ratio=%.2e Ra_recovered=%.2f (true 1800)\n",
                inv_ic.misfit / mis0, inv_p.values[:Ra])
    end
end
