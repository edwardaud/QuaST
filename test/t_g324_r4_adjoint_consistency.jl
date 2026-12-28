# Campaign R, Stage R4 (G324): Discrete adjoint & inversion 2nd-order
# Taylor consistency across periodic/rotation gauges (P0-12), FreeSurfaceAnnulus
# + SemDGP + DP + dissipation (P0-13), compressible TALA/ALA/adiabatic/rho_cp/
# k(T) adjoints (P0-14), explicit physics guards (P0-15), :H and unmasked
# :Twall_bot parameter sensitivities (P0-16), L-BFGS final-state cache
# consistency (P2-02), and adjoint shift ladder / residual guards (P2-03).

using Test
using LinearAlgebra
using SparseArrays
using QuaST

function _r4_make_eta_for(sq::SemQuad, pr::Params, lvs::Set{NTuple{3,Int}})
    g = sq.geom
    is_box = g isa CartesianBox
    return (th, uf, pf=nothing) -> begin
        ef = (x, y) -> begin
            h = is_box ? y : height(g, x, y)
            Tb = is_box ? Tbar(y, pr.H) : semquad_base_T(pr, g, x, y)
            T = Tb + QuaST._semquad_eval_at(sq, th, x, y, lvs)
            eta_at(T, h, pr)[1]
        end
        dTf = (x, y) -> begin
            h = is_box ? y : height(g, x, y)
            Tb = is_box ? Tbar(y, pr.H) : semquad_base_T(pr, g, x, y)
            T = Tb + QuaST._semquad_eval_at(sq, th, x, y, lvs)
            deta_dT_at(T, h, pr)
        end
        return (ef, dTf, nothing)
    end
end

function _r4_forward_traj(ss::SemStokes, qt::Quadtree, pr::Params,
                          th0::Vector{Float64}, dts::Vector{Float64},
                          make_eta::Function;
                          mass_form::Symbol=:anelastic)
    sq = ss.su
    N = sq.N
    Np = ss.sp.N
    traj = NamedTuple[]
    th_prev = copy(th0)
    th_cur = copy(th0)
    ux = zeros(Float64, N); uz = zeros(Float64, N); pv = zeros(Float64, Np)
    for (n, dtn) in enumerate(dts)
        dtp = n == 1 ? dtn : dts[n - 1]
        r = semquad_step_newton(ss, qt, pr, th_prev, th_cur, ux, uz, pv, make_eta;
                                dt=dtn, dt_prev=dtp, firststep=(n == 1),
                                mass_form=mass_form, latent_scheme=:lagged,
                                tol=1.0e-12, maxit=20, linear=:direct)
        @assert r.converged "Forward Newton failed at step $n (res=$(r.res))"
        push!(traj, (theta=copy(r.theta), ux=copy(r.ux), uz=copy(r.uz),
                     pv=copy(r.pv), dt=dtn))
        th_prev = th_cur
        th_cur = copy(r.theta)
        ux = copy(r.ux); uz = copy(r.uz); pv = copy(r.pv)
    end
    return traj
end

function _r4_taylor_check(f::Function, g_dot_d::Float64,
                          eps_list=(1.0e-4, 5.0e-5, 2.5e-5))
    f0 = f(0.0)
    errs = Float64[]
    for e in eps_list
        push!(errs, abs(f(e) - f0 - e * g_dot_d))
    end
    ords = [log2(errs[i] / errs[i + 1]) for i in 1:(length(errs) - 1)]
    e_fd = eps_list[end]
    fd = (f(e_fd) - f(-e_fd)) / (2.0 * e_fd)
    rel_g = abs(g_dot_d - fd) / max(abs(fd), 1.0e-12)
    return (rel_g=rel_g, ords=ords, errs=errs)
end

@testset "G324 Campaign R Stage R4: discrete adjoint 2nd-order consistency" begin
    # -----------------------------------------------------------------------
    # (a) P0-12: :x_translation & :rotation gauge projection & exact transpose
    # -----------------------------------------------------------------------
    @testset "G324 (a) P0-12 periodic_x and periodic annulus gauge adjoints" begin
        # 1. Horizontally periodic CartesianBox (:x_translation gauge)
        qt_px = Quadtree(0; Lx=1.0, cells_x=4, cells_y=4, seam=:periodic_x)
        g_px = CartesianBox(1.0; seam=:periodic_x)
        ss_px = make_semstokes(qt_px, 2; geom=g_px)
        sq_px = ss_px.su
        N_px = sq_px.N
        lvs_px = Set(qt_px.leaves)
        M_px = semquad_mass(sq_px)
        pr_px = Params(; Ra=2.0e3, eta_law=:expT, deta_T=3.0, bc=:free)
        mk_px = _r4_make_eta_for(sq_px, pr_px, lvs_px)
        th0_px = [0.12 * sinpi(y) * (cos(2 * pi * x) + 0.4 * sin(2 * pi * x))
                  for (x, y) in sq_px.coords]
        dts_px = [0.005, 0.006, 0.005]
        tr_px = _r4_forward_traj(ss_px, qt_px, pr_px, th0_px, dts_px, mk_px)

        # Dot-product test <J v, w> == <v, J' w> with :x_translation gauge
        ctx_px, u_s_px = QuaST._semquad_adjoint_step_ctx(
            ss_px, qt_px, pr_px, tr_px[1].theta, tr_px[2].theta, tr_px[3].theta,
            tr_px[3].ux, tr_px[3].uz, tr_px[3].pv, mk_px, lvs_px;
            dt=dts_px[3], dt_prev=dts_px[2], firststep=false)
        @test ctx_px.sys.gauge === :x_translation
        @test ctx_px.gauge_proj !== nothing
        ntot_px = ctx_px.nf + ctx_px.nfp + ctx_px.nt
        vr = [sin(0.7 * i) for i in 1:ntot_px]
        wr = [cos(1.1 * i) for i in 1:ntot_px]
        Mv_px = QuaST.buoyancy_mass_matrix(sq_px, pr_px)
        Jv = QuaST.semquad_step_jvp(ctx_px, tr_px[3].theta, u_s_px, vr, Mv_px;
                                    N=N_px, sq=sq_px, q=ss_px.q, pr=pr_px)
        JTw = semquad_adjoint_jtvp(ctx_px, tr_px[3].theta, u_s_px, wr, Mv_px;
                                   N=N_px, sq=sq_px, q=ss_px.q, pr=pr_px)
        dp1 = dot(Jv, wr); dp2 = dot(vr, JTw)
        @test abs(dp1 - dp2) / max(abs(dp1), abs(dp2), 1.0e-30) < 1.0e-13

        # Objective including velocity (tests P_gauge' on dPhi_du AND on energy coupling!)
        obj_px(tr) = 0.5 * dot(tr[end].theta, M_px * tr[end].theta) +
                     0.3 * (dot(tr[end].ux, M_px * tr[end].ux) + dot(tr[end].uz, M_px * tr[end].uz))
        z_u = zeros(2 * N_px); z_p = zeros(ss_px.sp.N); z_t = zeros(N_px)
        du_l = [n == 3 ? vcat(0.6 * (M_px * tr_px[3].ux), 0.6 * (M_px * tr_px[3].uz)) : z_u for n in 1:3]
        dp_l = [z_p for _ in 1:3]
        dt_l = [n == 3 ? (M_px * tr_px[3].theta) : z_t for n in 1:3]
        adj_px = solve_semquad_adjoint_transient(
            ss_px, qt_px, pr_px, th0_px, tr_px, mk_px, du_l, dp_l, dt_l; tol=1.0e-12)
        @test adj_px.max_rel < 1.0e-11
        dir_px = [sinpi(y) * (0.5 * sin(2 * pi * x) - 0.3 * cos(4 * pi * x))
                  for (x, y) in sq_px.coords]
        tc_px = _r4_taylor_check(
            e -> obj_px(_r4_forward_traj(ss_px, qt_px, pr_px, th0_px .+ e .* dir_px, dts_px, mk_px)),
            dot(adj_px.grad_theta0, dir_px))
        @test tc_px.rel_g < 1.0e-6
        @test all(o -> o > 1.9, tc_px.ords)

        # 2. Periodic PolarAnnulus (:rotation gauge)
        g_an = PolarAnnulus(1.22, 2.22, 2 * pi; seam=:periodic)
        qt_an = Quadtree(0; cells_x=2, cells_y=6, seam=:periodic)
        ss_an = make_semstokes(qt_an, 2; geom=g_an)
        sq_an = ss_an.su
        N_an = sq_an.N
        lvs_an = Set(qt_an.leaves)
        M_an = semquad_mass(sq_an)
        pr_an = Params(; Ra=1.5e3, eta_law=:expT, deta_T=2.5, bc=:free)
        mk_an = _r4_make_eta_for(sq_an, pr_an, lvs_an)
        th0_an = [0.1 * sinpi(height(g_an, x, y)) * (cos(2 * atan(y, x)) + 0.3 * sin(3 * atan(y, x)))
                  for (x, y) in sq_an.coords]
        dts_an = [0.004, 0.005]
        tr_an = _r4_forward_traj(ss_an, qt_an, pr_an, th0_an, dts_an, mk_an)

        ctx_an, u_s_an = QuaST._semquad_adjoint_step_ctx(
            ss_an, qt_an, pr_an, th0_an, tr_an[1].theta, tr_an[2].theta,
            tr_an[2].ux, tr_an[2].uz, tr_an[2].pv, mk_an, lvs_an;
            dt=dts_an[2], dt_prev=dts_an[1], firststep=false)
        @test ctx_an.sys.gauge === :rotation
        ntot_an = ctx_an.nf + ctx_an.nfp + ctx_an.nt
        vr_a = [sin(0.5 * i) for i in 1:ntot_an]
        wr_a = [cos(0.9 * i) for i in 1:ntot_an]
        Mx_an, Mz_an = QuaST._semquad_mapped_buoyancy_masses(sq_an, pr_an)
        Jv_a = QuaST.semquad_step_jvp(ctx_an, tr_an[2].theta, u_s_an, vr_a, Mz_an;
                                      N=N_an, sq=sq_an, q=ss_an.q, pr=pr_an, Mv_x=Mx_an)
        JTw_a = semquad_adjoint_jtvp(ctx_an, tr_an[2].theta, u_s_an, wr_a, Mz_an;
                                     N=N_an, sq=sq_an, q=ss_an.q, pr=pr_an, Mv_x=Mx_an)
        dpa1 = dot(Jv_a, wr_a); dpa2 = dot(vr_a, JTw_a)
        @test abs(dpa1 - dpa2) / max(abs(dpa1), abs(dpa2), 1.0e-30) < 1.0e-13

        obj_an(tr) = 0.5 * dot(tr[end].theta, M_an * tr[end].theta) +
                     0.2 * (dot(tr[end].ux, M_an * tr[end].ux) + dot(tr[end].uz, M_an * tr[end].uz))
        du_an = [n == 2 ? vcat(0.4 * (M_an * tr_an[2].ux), 0.4 * (M_an * tr_an[2].uz)) : zeros(2 * N_an) for n in 1:2]
        dp_an = [zeros(ss_an.sp.N) for _ in 1:2]
        dt_an = [n == 2 ? (M_an * tr_an[2].theta) : zeros(N_an) for n in 1:2]
        adj_an = solve_semquad_adjoint_transient(
            ss_an, qt_an, pr_an, th0_an, tr_an, mk_an, du_an, dp_an, dt_an; tol=1.0e-12)
        dir_an = [sinpi(height(g_an, x, y)) * sin(2 * atan(y, x)) for (x, y) in sq_an.coords]
        tc_an = _r4_taylor_check(
            e -> obj_an(_r4_forward_traj(ss_an, qt_an, pr_an, th0_an .+ e .* dir_an, dts_an, mk_an)),
            dot(adj_an.grad_theta0, dir_an))
        @test tc_an.rel_g < 1.0e-6
        @test all(o -> o > 1.9, tc_an.ords)
    end

    # -----------------------------------------------------------------------
    # (b) P0-13: FreeSurfaceAnnulus + SemDGP + Drucker-Prager + dissipation
    # -----------------------------------------------------------------------
    @testset "G324 (b) P0-13 FreeSurfaceAnnulus + SemDGP + DP + dissipation" begin
        g_fa = FreeSurfaceAnnulus(; R0=1.22, R1=2.22, Phi=pi / 2, nphi=17,
                                  seam=:wall, top_fun=phi -> 0.03 * cos(2 * phi))
        qt_fa = Quadtree(0; cells_x=2, cells_y=3)
        ss_fa = make_semstokes(qt_fa, 2; geom=g_fa, pressure=:discontinuous)
        sq_fa = ss_fa.su
        N_fa = sq_fa.N
        lvs_fa = Set(qt_fa.leaves)
        pr_fa = Params(; Ra=1.0e3, eta_law=:expT, deta_T=3.0, bc=:free,
                       yield_c=1.0, yield_phi=0.35, yield_damper=0.05,
                       eta_min=1.0e-3, Di=0.4, heating_dissipation=true)
        mk_fa = (th, uf, pf=nothing) -> begin
            uxv = uf[1:N_fa]; uzv = uf[(N_fa + 1):(2 * N_fa)]
            p_at(x, y) = pf === nothing ? 0.0 : QuaST._semquad_eval_at(ss_fa.sp, pf, x, y, lvs_fa)
            T_at(x, y) = semquad_base_T(pr_fa, g_fa, x, y) + QuaST._semquad_eval_at(sq_fa, th, x, y, lvs_fa)
            ed_at(x, y) = semquad_strain_rate_at(sq_fa, uxv, uzv, x, y, lvs_fa)
            ef(x, y) = semquad_visco_plastic_eta(T_at(x, y), height(g_fa, x, y), ed_at(x, y), p_at(x, y), 0.0, pr_fa)
            dTf(x, y) = semquad_dp_deta_T(T_at(x, y), height(g_fa, x, y), ed_at(x, y), p_at(x, y), 0.0, pr_fa)
            def(x, y, ed) = semquad_deta_dp_eps(T_at(x, y), height(g_fa, x, y), ed, p_at(x, y), 0.0, pr_fa)
            dpf(x, y, ed, pq) = semquad_deta_dp(T_at(x, y), height(g_fa, x, y), ed, pq, 0.0, pr_fa)
            return (ef, dTf, def, dpf)
        end
        th_fa = [0.15 * sinpi(height(g_fa, x, y)) * cos(2 * atan(y, x)) for (x, y) in sq_fa.coords]
        uf_fa = [0.4 * sin(x) * cos(y) for i in 1:2 for (x, y) in sq_fa.coords]
        pf_fa = [0.5 + 0.1 * sin(i) for i in 1:ss_fa.sp.N]
        ctx_fa = QuaST._semquad_step_residual_ctx(
            ss_fa, qt_fa, pr_fa, th_fa, th_fa, th_fa, uf_fa, pf_fa, mk_fa, lvs_fa;
            dt=0.01, dt_prev=0.01, firststep=true, latent_scheme=:lagged, use_mg=false)
        ntot_fa = ctx_fa.nf + ctx_fa.nfp + ctx_fa.nt
        vr = [sin(0.6 * i) for i in 1:ntot_fa]
        wr = [cos(1.3 * i) for i in 1:ntot_fa]
        Mx_fa, Mz_fa = QuaST._semquad_mapped_buoyancy_masses(sq_fa, pr_fa)
        Jv = QuaST.semquad_step_jvp(ctx_fa, th_fa, uf_fa, vr, Mz_fa;
                                    N=N_fa, sq=sq_fa, q=ss_fa.q, pr=pr_fa, Mv_x=Mx_fa)
        JTw = semquad_adjoint_jtvp(ctx_fa, th_fa, uf_fa, wr, Mz_fa;
                                   N=N_fa, sq=sq_fa, q=ss_fa.q, pr=pr_fa, Mv_x=Mx_fa)
        dp1 = dot(Jv, wr); dp2 = dot(vr, JTw)
        @test abs(dp1 - dp2) / max(abs(dp1), abs(dp2), 1.0e-30) < 1.0e-13
    end

    # -----------------------------------------------------------------------
    # (c) P0-14: TALA, ALA+adiabatic, rho_ref+rho_cp+rho_heating, k_fun(T)
    # -----------------------------------------------------------------------
    @testset "G324 (c) P0-14 compressible & lagged-theta_n adjoints" begin
        qt = Quadtree(0; Lx=1.0, cells_x=3, cells_y=3)
        ss = make_semstokes(qt, 2)
        sq = ss.su
        N = sq.N
        lvs = Set(qt.leaves)
        M = semquad_mass(sq)
        th0 = [0.12 * sinpi(y) * cospi(x) for (x, y) in sq.coords]
        dir = [sinpi(y) * (0.4 * cospi(x) + 0.3 * sin(2 * pi * x)) for (x, y) in sq.coords]
        dts = [0.005, 0.006, 0.005]
        z_u = zeros(2 * N); z_p = zeros(ss.sp.N); z_t = zeros(N)
        rs = SemRefState(; Tsurf=0.1, alpha=1.0, cp=1.0, g=1.0, rho0=1.0,
                         eos=:murnaghan, K0=2.5, K0prime=4.0,
                         alpha_fun=y -> 1.0 - 0.25 * (1.0 - y),
                         cp_fun=y -> 1.0 + 0.2 * (1.0 - y))

        # 1. TALA (mass_form = :boussinesq) + heating_adiabatic = true
        pr_tala = Params(; Ra=1.5e3, eta_law=:expT, deta_T=2.5, bc=:free,
                         Di=0.5, heating_adiabatic=true, heating_dissipation=true,
                         refstate=rs, rho_ref_weight=true)
        mk_tala = _r4_make_eta_for(sq, pr_tala, lvs)
        tr_tala = _r4_forward_traj(ss, qt, pr_tala, th0, dts, mk_tala; mass_form=:boussinesq)
        du_l = [z_u for _ in 1:3]; dp_l = [z_p for _ in 1:3]
        dt_l = [n == 3 ? (M * tr_tala[3].theta) : z_t for n in 1:3]
        adj_tala = solve_semquad_adjoint_transient(
            ss, qt, pr_tala, th0, tr_tala, mk_tala, du_l, dp_l, dt_l;
            mass_form=:boussinesq, tol=1.0e-12)
        rev_tala = solve_semquad_adjoint_revolve(
            ss, qt, pr_tala, th0, dts, mk_tala,
            (n, st) -> (z_u, z_p, n == 3 ? (M * st.theta) : z_t);
            snaps=2, mass_form=:boussinesq, tol=1.0e-12)
        @test norm(rev_tala.grad_theta0 .- adj_tala.grad_theta0) / norm(adj_tala.grad_theta0) < 1.0e-10
        obj_th(tr) = 0.5 * dot(tr[end].theta, M * tr[end].theta)
        tc_tala = _r4_taylor_check(
            e -> obj_th(_r4_forward_traj(ss, qt, pr_tala, th0 .+ e .* dir, dts, mk_tala; mass_form=:boussinesq)),
            dot(adj_tala.grad_theta0, dir))
        @test tc_tala.rel_g < 1.0e-6
        @test all(o -> o > 1.9, tc_tala.ords)

        # 2. ALA (mass_form = :anelastic) + heating_adiabatic + rho_cp + rho_heating + rho_ref_weight
        pr_ala = Params(; Ra=1.2e3, H=0.6, eta_law=:expT, deta_T=2.0, bc=:free,
                        Di=0.4, heating_adiabatic=true, heating_dissipation=true,
                        refstate=rs, rho_ref_weight=true, rho_cp=true, rho_heating=true)
        mk_ala = _r4_make_eta_for(sq, pr_ala, lvs)
        tr_ala = _r4_forward_traj(ss, qt, pr_ala, th0, dts, mk_ala; mass_form=:anelastic)
        # Dot product check verifies rho_cp_eff precedence over rho_ref!
        ctx_ala, u_ala = QuaST._semquad_adjoint_step_ctx(
            ss, qt, pr_ala, tr_ala[1].theta, tr_ala[2].theta, tr_ala[3].theta,
            tr_ala[3].ux, tr_ala[3].uz, tr_ala[3].pv, mk_ala, lvs;
            dt=dts[3], dt_prev=dts[2], firststep=false, mass_form=:anelastic)
        ntot = ctx_ala.nf + ctx_ala.nfp + ctx_ala.nt
        vr = [sin(0.8 * i) for i in 1:ntot]; wr = [cos(1.2 * i) for i in 1:ntot]
        Mv_ala = QuaST.buoyancy_mass_matrix(sq, pr_ala)
        Jv = QuaST.semquad_step_jvp(ctx_ala, tr_ala[3].theta, u_ala, vr, Mv_ala;
                                    N=N, sq=sq, q=ss.q, pr=pr_ala)
        JTw = semquad_adjoint_jtvp(ctx_ala, tr_ala[3].theta, u_ala, wr, Mv_ala;
                                   N=N, sq=sq, q=ss.q, pr=pr_ala)
        @test abs(dot(Jv, wr) - dot(vr, JTw)) / max(abs(dot(Jv, wr)), 1.0e-30) < 1.0e-13

        dt_ala = [n == 3 ? (M * tr_ala[3].theta) : z_t for n in 1:3]
        adj_ala = solve_semquad_adjoint_transient(
            ss, qt, pr_ala, th0, tr_ala, mk_ala, du_l, dp_l, dt_ala;
            mass_form=:anelastic, tol=1.0e-12)
        tc_ala = _r4_taylor_check(
            e -> obj_th(_r4_forward_traj(ss, qt, pr_ala, th0 .+ e .* dir, dts, mk_ala; mass_form=:anelastic)),
            dot(adj_ala.grad_theta0, dir))
        @test tc_ala.rel_g < 1.0e-6
        @test all(o -> o > 1.9, tc_ala.ords)

        # 3. Temperature-dependent k_fun(x, y, T)
        pr_kT = Params(; Ra=1.0e3, eta_law=:expT, deta_T=2.0, bc=:free,
                       k_fun=(x, y, T) -> 1.0 + 0.35 * T)
        mk_kT = _r4_make_eta_for(sq, pr_kT, lvs)
        tr_kT = _r4_forward_traj(ss, qt, pr_kT, th0, dts, mk_kT)
        dt_kT = [n == 3 ? (M * tr_kT[3].theta) : z_t for n in 1:3]
        adj_kT = solve_semquad_adjoint_transient(
            ss, qt, pr_kT, th0, tr_kT, mk_kT, du_l, dp_l, dt_kT; tol=1.0e-12)
        tc_kT = _r4_taylor_check(
            e -> obj_th(_r4_forward_traj(ss, qt, pr_kT, th0 .+ e .* dir, dts, mk_kT)),
            dot(adj_kT.grad_theta0, dir))
        @test tc_kT.rel_g < 1.0e-6
        @test all(o -> o > 1.9, tc_kT.ords)
    end

    # -----------------------------------------------------------------------
    # (d) P0-15: Explicit ArgumentError guards for unsupported physics
    # -----------------------------------------------------------------------
    @testset "G324 (d) P0-15 explicit ArgumentError guards" begin
        qt = Quadtree(0; Lx=1.0, cells_x=2, cells_y=2)
        ss = make_semstokes(qt, 2)
        sq = ss.su
        N = sq.N
        mk0 = (th, uf, pf=nothing) -> ((x, y) -> 1.0, (x, y) -> 0.0, nothing)
        zN = zeros(N); z2N = zeros(2 * N); zP = zeros(ss.sp.N)
        st0 = (theta=zN, ux=zN, uz=zN, pv=zP, dt=0.01)

        pr_ve = Params(; Ra=1.0e3, eta_law=:const, shear_modulus=10.0)
        pr_gf = Params(; Ra=1.0e3, eta_law=:const, G_fun=(x, y) -> 10.0)
        pr_wk = Params(; Ra=1.0e3, eta_law=:const, yield_c=1.0, eta_min=1.0e-3,
                       weak_f=0.5, weak_eps_ref=1.0)
        # Note: Stage T4 (G333) lifted H_half_life and (x,y,t) closures; Stage V4
        # (G341) lifted Maxwell/VEP, 4-block weakening, EV, and implicit latent heat.
        # Validate that moving-mesh ALE, invalid mass_form/latent_scheme/ev, weak_ev>0,
        # and bare make_elastic without make_elastic_adj remain explicitly refused.
        pr_ok = Params(; Ra=1.0e3, eta_law=:const)
        @test QuaST._validate_adjoint_physics(pr_ve) === nothing
        @test QuaST._validate_adjoint_physics(pr_gf) === nothing
        @test QuaST._validate_adjoint_physics(pr_wk) === nothing
        @test_throws ArgumentError QuaST._validate_adjoint_physics(pr_ok; moving_ale=true)
        @test_throws ArgumentError solve_semquad_adjoint_steady(
            ss, qt, pr_ok, zN, zN, zN, zP, mk0, z2N, zP, zN; mass_form=:invalid)
        @test_throws ArgumentError solve_semquad_adjoint_steady(
            ss, qt, pr_ok, zN, zN, zN, zP, mk0, z2N, zP, zN; latent_scheme=:invalid)
        @test_throws ArgumentError solve_semquad_adjoint_steady(
            ss, qt, pr_ok, zN, zN, zN, zP, mk0, z2N, zP, zN; ev=-0.1)
        lvs = Set(qt.leaves)
        # Missing trajectory.chi / trajectory.(txx,tyy,txy) must still throw ArgumentError
        @test_throws ArgumentError solve_semquad_adjoint_transient(
            ss, qt, pr_wk, zN, [st0], mk0, [z2N], [zP], [zN])
        @test_throws ArgumentError solve_semquad_adjoint_transient(
            ss, qt, pr_ve, zN, [st0], mk0, [z2N], [zP], [zN])
        # Wrong lambda length (missing 4th weakening block) and weak_ev > 0 must throw
        ctx_wk = QuaST._semquad_step_residual_ctx(
            ss, qt, pr_wk, zN, zN, zN, z2N, zP, mk0, lvs;
            dt=0.01, dt_prev=0.01, firststep=true, chi=zN, chi_n=zN, chi_nm1=zN, use_mg=false)
        @test_throws ArgumentError semquad_adjoint_jtvp(
            ctx_wk, zN, z2N, zeros(ctx_wk.nf + ctx_wk.nfp + ctx_wk.nt),
            QuaST.buoyancy_mass_matrix(sq, pr_wk); N=N, sq=sq, q=ss.q, pr=pr_wk)
        ctx_wev = QuaST._semquad_step_residual_ctx(
            ss, qt, pr_wk, zN, zN, zN, z2N, zP, mk0, lvs;
            dt=0.01, dt_prev=0.01, firststep=true, chi=zN, chi_n=zN, chi_nm1=zN,
            weak_ev=0.5, use_mg=false)
        @test_throws ArgumentError semquad_adjoint_jtvp(
            ctx_wev, zN, z2N, zeros(ctx_wev.nf + ctx_wev.nfp + ctx_wev.nt + ctx_wev.nw),
            QuaST.buoyancy_mass_matrix(sq, pr_wk); N=N, sq=sq, q=ss.q, pr=pr_wk)
    end

    # -----------------------------------------------------------------------
    # (e) P0-16: Bugs D-3 (:H with T-dependent eta) & D-4 (unmasked :Twall_bot)
    # -----------------------------------------------------------------------
    @testset "G324 (e) P0-16 :H (expT) and unmasked :Twall_bot sensitivities" begin
        qt = Quadtree(0; Lx=1.0, cells_x=3, cells_y=3)
        ss = make_semstokes(qt, 2)
        sq = ss.su
        N = sq.N
        lvs = Set(qt.leaves)
        M = semquad_mass(sq)
        pr0 = Params(; Ra=2.0e3, H=0.5, Twall_bot=1.0, eta_law=:expT, deta_T=5.0, bc=:free)
        mk_for(p_loc) = _r4_make_eta_for(sq, p_loc, lvs)
        mk0 = mk_for(pr0)
        th0 = [0.12 * sinpi(y) * cospi(x) for (x, y) in sq.coords]
        dts = [0.005, 0.006, 0.005]
        tr0 = _r4_forward_traj(ss, qt, pr0, th0, dts, mk0)

        # UNMASKED L^2 objective (non-zero dPhi/dtheta on bottom wall nodes!)
        th_tgt = [0.05 * (1.0 - y) + 0.08 * sinpi(y) * cospi(x) for (x, y) in sq.coords]
        obj_unmasked(tr) = 0.5 * dot(tr[end].theta .- th_tgt, M * (tr[end].theta .- th_tgt))
        z_u = zeros(2 * N); z_p = zeros(ss.sp.N); z_t = zeros(N)
        du_l = [z_u for _ in 1:3]; dp_l = [z_p for _ in 1:3]
        dt_l = [n == 3 ? (M * (tr0[3].theta .- th_tgt)) : z_t for n in 1:3]

        adj_tr = solve_semquad_adjoint_transient(
            ss, qt, pr0, th0, tr0, mk0, du_l, dp_l, dt_l; tol=1.0e-12)

        # 1. :H sensitivity (automatic _semquad_adj_eta_dH AND explicit make_eta_for_pr)
        g_H_auto = semquad_sensitivity_gradient(
            ss, qt, pr0, tr0, adj_tr.adjoints, mk0, :H; theta0=th0)
        g_H_expl = semquad_sensitivity_gradient(
            ss, qt, pr0, tr0, adj_tr.adjoints, mk0, :H; theta0=th0, make_eta_for_pr=mk_for)
        rev_H = solve_semquad_adjoint_revolve(
            ss, qt, pr0, th0, dts, mk0,
            (n, st) -> (z_u, z_p, n == 3 ? (M * (st.theta .- th_tgt)) : z_t);
            snaps=2, sens_params=[:H, :Twall_bot], tol=1.0e-12)
        tc_H = _r4_taylor_check(
            e -> begin
                pr_e = Params(; Ra=2.0e3, H=0.5 + e, Twall_bot=1.0, eta_law=:expT, deta_T=5.0, bc=:free)
                obj_unmasked(_r4_forward_traj(ss, qt, pr_e, th0, dts, mk_for(pr_e)))
            end, g_H_auto)
        @test tc_H.rel_g < 1.0e-6
        @test all(o -> o > 1.9, tc_H.ords)
        @test abs(g_H_expl - g_H_auto) / max(abs(g_H_auto), 1.0e-12) < 1.0e-8
        @test abs(rev_H.sens[:H] - g_H_auto) / max(abs(g_H_auto), 1.0e-12) < 1.0e-8

        # 2. Unmasked :Twall_bot sensitivity (Bug D-4 wall lifting)
        g_Tb = semquad_sensitivity_gradient(
            ss, qt, pr0, tr0, adj_tr.adjoints, mk0, :Twall_bot; theta0=th0)
        tc_Tb = _r4_taylor_check(
            e -> begin
                pr_e = Params(; Ra=2.0e3, H=0.5, Twall_bot=1.0 + e, eta_law=:expT, deta_T=5.0, bc=:free)
                obj_unmasked(_r4_forward_traj(ss, qt, pr_e, th0, dts, mk_for(pr_e)))
            end, g_Tb)
        @test tc_Tb.rel_g < 1.0e-6
        @test all(o -> o > 1.9, tc_Tb.ords)
        @test abs(rev_H.sens[:Twall_bot] - g_Tb) / max(abs(g_Tb), 1.0e-12) < 1.0e-8

        # 3. invert_semquad_parameters: refuse :H+:expT without make_eta_for_pr;
        #    recover both H_true and Twall_bot_true with make_eta_for_pr!
        target_inv = (n, st) -> n == 3 ?
            (0.5 * dot(st.theta .- tr0[3].theta, M * (st.theta .- tr0[3].theta)),
             z_u, z_p, M * (st.theta .- tr0[3].theta)) : (0.0, z_u, z_p, z_t)
        pr_g = Params(; Ra=2.0e3, H=0.25, Twall_bot=1.15, eta_law=:expT, deta_T=5.0, bc=:free)
        @test_throws ArgumentError invert_semquad_parameters(
            ss, qt, pr_g, th0, dts, mk_for(pr_g), target_inv, [:H])
        inv_res = invert_semquad_parameters(
            ss, qt, pr_g, th0, dts, mk_for(pr_g), target_inv, [:H, :Twall_bot];
            make_eta_for_pr=mk_for, snaps=2, maxiter=15, gtol=1.0e-8)
        @test abs(inv_res.values[:H] - 0.5) < 5.0e-3
        @test abs(inv_res.values[:Twall_bot] - 1.0) < 5.0e-3
    end

    # -----------------------------------------------------------------------
    # (f) P2-02 & P2-03: L-BFGS best_final cache, shift ladder & residual guards
    # -----------------------------------------------------------------------
    @testset "G324 (f) P2-02 best_final cache & P2-03 shift ladder / warnings" begin
        qt = Quadtree(0; Lx=1.0, cells_x=3, cells_y=3)
        ss = make_semstokes(qt, 2)
        sq = ss.su
        N = sq.N
        lvs = Set(qt.leaves)
        M = semquad_mass(sq)
        pr = Params(; Ra=1.5e3, eta_law=:expT, deta_T=2.5, bc=:free)
        mk = _r4_make_eta_for(sq, pr, lvs)
        th0_true = [0.1 * sinpi(y) * cospi(x) for (x, y) in sq.coords]
        dts = [0.005, 0.005]
        tr_obs = _r4_forward_traj(ss, qt, pr, th0_true, dts, mk)

        # P2-02: misfit + reg_cost == objective and final_state matches opt.x exactly
        inv_ic = invert_semquad_initial_condition(
            ss, qt, pr, tr_obs[end].theta, dts, mk;
            theta_init=zeros(N), reg_l2=1.0e-4, reg_h1=1.0e-4,
            snaps=2, maxiter=3, gtol=1.0e-12)
        @test inv_ic.reg_cost >= 0.0
        @test abs((inv_ic.misfit + inv_ic.reg_cost) - inv_ic.objective) <= 1.0e-12 * max(inv_ic.objective, 1.0)
        d_chk = inv_ic.final_state.theta .- tr_obs[end].theta
        @test abs(0.5 * dot(d_chk, M * d_chk) - inv_ic.misfit) <= 1.0e-14

        # P2-03: shift ladder succeeds on singular 0-diagonal saddle matrix
        ST_sing = sparse([1.0 0.0; 0.0 0.0])
        F_sh = QuaST._adjoint_saddle_lu(ST_sing)
        @test all(isfinite, F_sh \ [1.0, 0.0])

        # P2-03: non-converged GMRES (krylov=1, tol=1e-15) emits @warn
        st_f = tr_obs[end]
        @test_logs (:warn, r"Adjoint GMRES") solve_semquad_adjoint_steady(
            ss, qt, pr, st_f.theta, st_f.ux, st_f.uz, st_f.pv, mk,
            zeros(2 * N), zeros(ss.sp.N), M * st_f.theta;
            dt=dts[2], dt_prev=dts[1], firststep=false,
            theta_n=tr_obs[1].theta, theta_nm1=th0_true,
            tol=1.0e-15, krylov=1, restart=1)

        # P2-03: check_residual=true warns on unconverged forward state
        @test_logs (:warn, r"forward residual is large") solve_semquad_adjoint_steady(
            ss, qt, pr, st_f.theta .+ 0.25, st_f.ux, st_f.uz, st_f.pv, mk,
            zeros(2 * N), zeros(ss.sp.N), M * st_f.theta;
            dt=dts[2], dt_prev=dts[1], firststep=false,
            theta_n=tr_obs[1].theta, theta_nm1=th0_true,
            tol=1.0e-10, check_residual=true)
    end
end
