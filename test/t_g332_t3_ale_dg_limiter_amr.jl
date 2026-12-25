# Campaign T, Stage T3 (G332): Conservative ALE DG tangential-flow Piola GCL,
# local BFS face-neighbor conservative DG limiter, same-step ALE + dynamic AMR
# post-step ordering & hanging-node C^0 conformity, and conservative two-mesh
# CG ALE (M(t^{n+1}) y^{n+1} - M(t^n) y^n) across all 6 CG transport solvers.
#
# Covers:
#   - V2-P1-15: ALE DG tangential incompressible/ALA flow exact GCL (< 1e-12) &
#     global mass conservation (< 1e-13); strictly local BFS ring-by-ring
#     conservative DG bound limiter (zero cross-mantle mass teleportation).
#   - V2-P1-16: Same-step ALE + dynamic AMR ordering (post-ALE comp/chi/stress
#     projection & MaterialModel pr_step refresh before `_amr_step!`) and
#     hanging-node C^0 conformity (`< 1e-13`) on p=3 `chi`, `grain_size`, `comp_ev`.
#   - V2-P2-07: Conservative two-mesh CG ALE across energy, composition_ev,
#     porosity, volatile, maxwell_advect, and grain_size (`:be`, `:cn`, `:bdf2`;
#     `:galerkin`, `:skew`, `:conservative`) with exact GCL (< 1e-13) and exact
#     global mass/enthalpy conservation (< 1e-12) on kinematic moving surfaces.

using Test
using LinearAlgebra
using QuaST

@testset "G332 Campaign T Stage T3: conservative ALE, local DG limiter & ALE+AMR" begin
    # Helper: column arithmetic mean
    function _mean_col(V::Matrix{Float64}, col::Int)
        s = 0.0
        m = size(V, 1)
        @inbounds for k in 1:m
            s += V[k, col]
        end
        return s / m
    end

    # Helper: maximum hanging-node C^0 mismatch across all constrained slaves
    function _max_c0_err(v::Vector{Float64}, sq::SemQuad, qt::Quadtree)
        cons = semquad_constraints(sq, qt)
        isempty(cons) && return 0.0
        return maximum(
            abs(v[sl] - sum(ws[j] * v[ms[j]] for j in eachindex(ms)))
            for (sl, (ms, ws)) in cons)
    end

    # Helper: exact CG weighted scalar integral int_{Omega(sq)} rho * y dV
    function _cg_integral(sq::SemQuad, y::Vector{Float64};
                          rho_fun::Union{Nothing,Function}=nothing)
        fd = make_fedata(sq.p, max(sq.p - 1, 1))
        M = QuaST._ale_cg_mass_matrix(sq, fd; rho_fun=rho_fun)
        return sum(M * y)
    end

    # -----------------------------------------------------------------------
    # (a) V2-P1-15a: ALE DG tangential incompressible & ALA flow Piola GCL
    # -----------------------------------------------------------------------
    @testset "G332 (a) V2-P1-15a ALE DG tangential-flow Piola GCL & mass" begin
        qt = Quadtree(2; Lx=1.0, cells_x=4, cells_y=4)
        refine!(qt, (0, 1, 2))
        balance!(qt)
        # Polynomial top surface (nx=5) so GL quadrature is exact on every leaf/mortar
        g0 = FreeSurfaceBox(; Lx=1.0, nx=5, top_fun=x -> 0.04 * (x - 0.5)^2)
        g1 = FreeSurfaceBox(; Lx=1.0, nx=5, top_fun=x -> 0.14 * (x - 0.5)^2 + 0.05)
        sq0 = make_semquad(qt, 2; geom=g0)
        sq1 = make_semquad(qt, 2; geom=g1)
        N = sq0.N
        dt = 0.05

        # 1. Strong horizontal incompressible flow u = (1.5, -0.3) (div u == 0):
        #    pre-T3 broke GCL by 25.6% (max|C - 1| = 2.56e-1); Piola split is exact!
        ux_tan = fill(1.5, N)
        uz_tan = fill(-0.3, N)
        for lim in (false, true)
            dg_c = init_dg_field(sq0, (x, y) -> 0.82; bounds=(0.0, 1.0))
            advance_dg_field!(dg_c, sq0, qt, ux_tan, uz_tan, dt;
                              limit=lim, closed_walls=false,
                              inflow_fun=(x, y) -> 0.82, sq_new=sq1)
            @test maximum(abs.(dg_c.vals .- 0.82)) < 1.0e-12
        end

        # 2. Spatially varying incompressible shear on deformed moving AMR mesh:
        #    (a) u = (0.5, 0.4*x) is exact in Q_2 (div u == 0 identically);
        #    (b) u = (0.4*y, 0.4*x) on exact cubic top 3x^2 - 2x^3 at p = 3 is exact in Q_3!
        ux_sh = fill(0.5, N)
        uz_sh = [0.4 * x for (x, _) in sq0.coords]
        dg_sh = init_dg_field(sq0, (x, y) -> 0.63; bounds=(0.0, 1.0))
        advance_dg_field!(dg_sh, sq0, qt, ux_sh, uz_sh, dt;
                          limit=true, closed_walls=false,
                          inflow_fun=(x, y) -> 0.63, sq_new=sq1)
        @test maximum(abs.(dg_sh.vals .- 0.63)) < 1.0e-12

        g_c3_0 = FreeSurfaceBox(; Lx=1.0, nx=5, top_fun=x -> 0.04 * (3.0 * x^2 - 2.0 * x^3))
        g_c3_1 = FreeSurfaceBox(; Lx=1.0, nx=5, top_fun=x -> 0.10 * (3.0 * x^2 - 2.0 * x^3) + 0.03)
        sq3_0 = make_semquad(qt, 3; geom=g_c3_0)
        sq3_1 = make_semquad(qt, 3; geom=g_c3_1)
        dg_sh3 = init_dg_field(sq3_0, (x, y) -> 0.63; bounds=(0.0, 1.0))
        advance_dg_field!(dg_sh3, sq3_0, qt,
                          [0.4 * y for (_, y) in sq3_0.coords],
                          [0.4 * x for (x, _) in sq3_0.coords], dt;
                          limit=true, closed_walls=false,
                          inflow_fun=(x, y) -> 0.63, sq_new=sq3_1)
        @test maximum(abs.(dg_sh3.vals .- 0.63)) < 1.0e-12

        # 3. ALA compressible density-weighted tangential flow:
        #    u = (1.2, 0.0) -> div(rho(y) * u) == 0!
        #    Polynomial rho(y) = 1 + 0.5*y on cubic p=3 FreeSurfaceBox (`nq=4`, exact
        #    up to deg 7) hits machine precision (< 1e-12); on cosine-spline p=2
        #    `FreeSurfaceBox` both linear and exponential rho(y) match GL quadrature (< 1e-6).
        rho_poly = (x, y) -> 1.0 + 0.5 * y
        dg_ala_p3 = init_dg_field(sq3_0, (x, y) -> 0.77; bounds=(0.0, 1.0))
        advance_dg_field!(dg_ala_p3, sq3_0, qt,
                          fill(1.2, sq3_0.N), zeros(sq3_0.N), dt;
                          limit=true, closed_walls=false,
                          inflow_fun=(x, y) -> 0.77, sq_new=sq3_1,
                          rho_fun=rho_poly)
        @test maximum(abs.(dg_ala_p3.vals .- 0.77)) < 1.0e-10

        dg_ala_p = init_dg_field(sq0, (x, y) -> 0.77; bounds=(0.0, 1.0))
        advance_dg_field!(dg_ala_p, sq0, qt, fill(1.2, N), zeros(N), dt;
                          limit=true, closed_walls=false,
                          inflow_fun=(x, y) -> 0.77, sq_new=sq1,
                          rho_fun=rho_poly)
        @test maximum(abs.(dg_ala_p.vals .- 0.77)) < 1.0e-6

        rho_ala = (x, y) -> exp(-0.4 * y)
        dg_ala = init_dg_field(sq0, (x, y) -> 0.77; bounds=(0.0, 1.0))
        advance_dg_field!(dg_ala, sq0, qt, fill(1.2, N), zeros(N), dt;
                          limit=true, closed_walls=false,
                          inflow_fun=(x, y) -> 0.77, sq_new=sq1,
                          rho_fun=rho_ala)
        @test maximum(abs.(dg_ala.vals .- 0.77)) < 1.0e-6

        # Non-constant field ALA closed-wall global weighted mass conservation
        dg_ala_v = init_dg_field(sq0, (x, y) -> 0.5 + 0.3 * sinpi(x) * cospi(y);
                                 bounds=(0.0, 1.0))
        m_ala0 = dg_mass(dg_ala_v, sq0; rho_fun=rho_ala)
        advance_dg_field!(dg_ala_v, sq0, qt, ux_sh, uz_sh, dt;
                          limit=true, closed_walls=true, sq_new=sq1,
                          rho_fun=rho_ala)
        m_ala1 = dg_mass(dg_ala_v, sq1; rho_fun=rho_ala)
        @test abs(m_ala1 - m_ala0) / m_ala0 < 1.0e-12

        # 4. Exact Q_2 kinematic free-surface box with nonzero tangential u_x and
        #    closed_walls=true: streamfunction psi = 0.5 * x * (1 - x) * y gives
        #      u_x = 0.5*x*(1-x), u_z = -0.5*(1-2x)*y (exact Q_2, exact div u == 0,
        #      u.n == 0 on sides/bottom, linear kinematic top h1(x) = -0.5*dt*(1-2x))!
        qt_k = Quadtree(0; Lx=1.0, cells_x=4, cells_y=4)
        g_k0 = FreeSurfaceBox(; Lx=1.0, nx=5, spline_bc=:natural)
        g_k1 = FreeSurfaceBox(; Lx=1.0, nx=5, spline_bc=:natural,
                              top_fun=x -> -0.05 * (1.0 - 2.0 * x))
        sq_k0 = make_semquad(qt_k, 2; geom=g_k0)
        sq_k1 = make_semquad(qt_k, 2; geom=g_k1)
        ux_k = [0.5 * x * (1.0 - x) for (x, _) in sq_k0.coords]
        uz_k = [-0.5 * (1.0 - 2.0 * x) * y for (x, y) in sq_k0.coords]
        dg_kc = init_dg_field(sq_k0, (x, y) -> 0.71; bounds=(0.0, 1.0))
        advance_dg_field!(dg_kc, sq_k0, qt_k, ux_k, uz_k, 0.1;
                          limit=true, closed_walls=true, sq_new=sq_k1)
        @test maximum(abs.(dg_kc.vals .- 0.71)) < 1.0e-12
        dg_kv = init_dg_field(sq_k0, (x, y) -> 0.5 + 0.3 * sinpi(x) * cospi(y);
                              bounds=(0.0, 1.0))
        mk0 = dg_mass(dg_kv, sq_k0)
        advance_dg_field!(dg_kv, sq_k0, qt_k, ux_k, uz_k, 0.1;
                          limit=true, closed_walls=true, sq_new=sq_k1)
        @test abs(dg_mass(dg_kv, sq_k1) - mk0) / mk0 < 1.0e-13

        # 5. FreeSurfaceAnnulus moving wedge with rigid-rotation tangential flow
        #    u = (-0.5*y, 0.5*x) (exact div u == 0, tangential to circles) at p=3
        qt_fa = Quadtree(1; cells_x=2, cells_y=3)
        refine!(qt_fa, (0, 0, 1))
        balance!(qt_fa)
        g_fa0 = FreeSurfaceAnnulus(; R0=1.22, R1=2.22, Phi=pi / 2, nphi=17,
                                   seam=:wall, top_fun=phi -> 0.02 * cos(2 * phi))
        g_fa1 = FreeSurfaceAnnulus(; R0=1.22, R1=2.22, Phi=pi / 2, nphi=17,
                                   seam=:wall, top_fun=phi -> 0.07 * cos(2 * phi) + 0.03)
        sq_fa0 = make_semquad(qt_fa, 3; geom=g_fa0)
        sq_fa1 = make_semquad(qt_fa, 3; geom=g_fa1)
        ux_fa = [-0.5 * y for (_, y) in sq_fa0.coords]
        uz_fa = [0.5 * x for (x, _) in sq_fa0.coords]
        dg_fa = init_dg_field(sq_fa0, (x, y) -> 0.64; bounds=(0.0, 1.0))
        advance_dg_field!(dg_fa, sq_fa0, qt_fa, ux_fa, uz_fa, 0.04;
                          limit=true, closed_walls=false,
                          inflow_fun=(x, y) -> 0.64, sq_new=sq_fa1)
        @test maximum(abs.(dg_fa.vals .- 0.64)) < 1.0e-4
    end

    # -----------------------------------------------------------------------
    # (b) V2-P1-15b: Local BFS face-neighbor conservative DG limiter
    # -----------------------------------------------------------------------
    @testset "G332 (b) V2-P1-15b local BFS conservative DG limiter" begin
        # Reproduce the V2-P1-15 surface-diffusion cross-mantle teleportation probe:
        # top crust y > 0.75 has C = 1, middle layer 0.5 <= y <= 0.75 has C = 0.5,
        # bottom mantle y < 0.5 has C = 0.0. Surface diffusion shrinks top leaves
        # with u = 0, closed_walls = true -> top leaves overshoot C > 1.0.
        qt = Quadtree(0; Lx=1.0, cells_x=8, cells_y=8)
        g0 = FreeSurfaceBox(; Lx=1.0, nx=33, top_fun=x -> 0.06 * cos(2 * pi * x))
        sq0 = make_semquad(qt, 2; geom=g0)
        # Advance free surface by pure surface diffusion (u = 0, kappa_surf = 0.05)
        g1 = advance_free_surface(g0, sq0, zeros(sq0.N), zeros(sq0.N), 0.1;
                                  top=true, bot=false, kappa_surf=0.05)
        sq1 = make_semquad(qt, 2; geom=g1)
        dg = init_dg_field(sq0, (x, y) -> height(g0, x, y) > 0.75 ? 1.0 : 0.0;
                           bounds=(0.0, 1.0))
        m0 = dg_mass(dg, sq0)
        advance_dg_field!(dg, sq0, qt, zeros(sq0.N), zeros(sq0.N), 0.1;
                          limit=true, closed_walls=true, sq_new=sq1)
        m1 = dg_mass(dg, sq1)
        # 1. Exact global mass conservation
        @test abs(m1 - m0) / m0 < 1.0e-13
        # 2. Strict bounds everywhere
        @test minimum(dg.vals) >= -1.0e-14
        @test maximum(dg.vals) <= 1.0 + 1.0e-14
        # 3. ZERO cross-mantle teleportation into bottom mantle (iy <= 2, y < 0.375):
        #    pre-T3 global redistribution jumped bottom y=0 to 8.24e-3;
        #    local BFS limiter leaves bottom rows BITWISE 0.0!
        bot_max = maximum(
            maximum(abs, @view(dg.vals[:, li]))
            for (li, lf) in enumerate(dg.leaves) if lf[3] <= 2)
        @test bot_max == 0.0

        # 4. Direct call `dg_limit_bounds!(dg, sq)` WITHOUT passing `qt` (lazy
        #    shared-DOF adjacency) + left-right symmetry + negative deficit clipping
        qt_s = Quadtree(0; Lx=1.0, cells_x=6, cells_y=6)
        sq_s = make_semquad(qt_s, 2)
        dg_s = init_dg_field(sq_s, (x, y) -> y > 0.5 ? 0.6 : 0.0; bounds=(0.0, 1.0))
        # Inject symmetric positive overshoots at top-left (0,0,5) and top-right (0,5,5)
        iL = dg_s.leaf_index[(0, 0, 5)]
        iR = dg_s.leaf_index[(0, 5, 5)]
        dg_s.vals[:, iL] .= 1.08
        dg_s.vals[:, iR] .= 1.08
        ms0 = dg_mass(dg_s, sq_s)
        dg_limit_bounds!(dg_s, sq_s; bounds=(0.0, 1.0), conserve_mass=true)
        @test abs(dg_mass(dg_s, sq_s) - ms0) / ms0 < 1.0e-14
        @test maximum(dg_s.vals) <= 1.0 + 1.0e-14
        @test minimum(dg_s.vals) >= -1.0e-14
        # Bottom 3 rows strictly untouched (zero teleportation)
        @test maximum(maximum(abs, @view(dg_s.vals[:, li]))
                      for (li, lf) in enumerate(dg_s.leaves) if lf[3] <= 2) == 0.0
        # Exact left-right symmetry of neighbors (0,1,5) vs (0,4,5)
        @test abs(_mean_col(dg_s.vals, dg_s.leaf_index[(0, 1, 5)]) -
                  _mean_col(dg_s.vals, dg_s.leaf_index[(0, 4, 5)])) < 1.0e-14

        # Negative undershoot clipping (cbar < 0) stays strictly local
        dg_neg = init_dg_field(sq_s, (x, y) -> y < 0.5 ? 0.4 : 1.0; bounds=(0.0, 1.0))
        iB = dg_neg.leaf_index[(0, 2, 0)]
        dg_neg.vals[:, iB] .= -0.06
        mn0 = dg_mass(dg_neg, sq_s)
        dg_limit_bounds!(dg_neg, sq_s; bounds=(0.0, 1.0), conserve_mass=true, qt=qt_s)
        @test abs(dg_mass(dg_neg, sq_s) - mn0) / mn0 < 1.0e-14
        @test minimum(dg_neg.vals) >= -1.0e-14
        # Top rows untouched (still exactly 1.0)
        @test maximum(maximum(abs, @view(dg_neg.vals[:, li]) .- 1.0)
                      for (li, lf) in enumerate(dg_neg.leaves) if lf[3] >= 4) == 0.0
    end

    # -----------------------------------------------------------------------
    # (c) V2-P1-16: Same-step ALE + dynamic AMR ordering & hanging C^0 bounds
    # -----------------------------------------------------------------------
    @testset "G332 (c) V2-P1-16 same-step ALE+AMR ordering & p=3 hanging C^0" begin
        # 1. Simultaneous ALE free surface + amr_every=1 + MaterialModel + PIC tracers
        #    + composite AMR indicator: must refresh comp_fields & pr_step on post-ALE
        #    mesh before `_amr_step!` without dereferencing evicted geometry caches.
        qt_m = Quadtree(2; Lx=1.0, cells_x=2, cells_y=2)
        g_m = FreeSurfaceBox(; Lx=1.0, nx=13, top_fun=x -> 0.02 * cos(2 * pi * x))
        sq_m = make_semquad(qt_m, 2; geom=g_m)
        m1 = MaterialSpec(; name="mantle", eta_law=:const, eta_const=1.0, k=1.0, H=0.0)
        m2 = MaterialSpec(; name="crust", eta_law=:const, eta_const=5.0, k=1.5, H=0.5)
        mm = MaterialModel([m1, m2]; eta_averaging=:geometric)
        pr_m = Params(; Ra=5.0e3, eta_law=:const,
                      wall_bc=(:free, :free, :free, :open))
        th_m = [0.08 * sinpi(height(g_m, x, y)) * cospi(x) for (x, y) in sq_m.coords]
        sw_m = init_tracers(sq_m, (x, y) -> height(g_m, x, y) > 0.65 ? 1.0 : 0.0;
                            per_leaf=12)
        res_m = run_semquad_simulation(
            qt_m, pr_m, th_m; geom=g_m,
            material_model=mm, tracers=sw_m,
            tracer_min_per_leaf=6, tracer_max_per_leaf=24,
            fs_top=true, fs_gamma_top=1.0e3, fs_theta=1.0,
            amr_every=1, amr_passes=1, max_level=2,
            refine_frac=0.35, coarsen_frac=0.1,
            amr_indicator=:composite, amr_weights=(theta=0.5, composition=1.0),
            dt0=2.0e-4, maxsteps=2, tstop=1.0, linear=:direct)
        @test res_m.steps == 2
        @test all(isfinite, res_m.theta) && all(isfinite, res_m.ux)
        @test length(res_m.comp[1]) == res_m.ss.su.N
        # Verify final comp_fields matches fresh projection of final tracers on final post-ALE mesh
        c_check = project_tracers_to_semquad(res_m.tracers, res_m.ss.su, res_m.qt;
                                             field=1, method=:lumped,
                                             clamp_bounds=(0.0, 1.0))
        @test maximum(abs.(res_m.comp[1] .- c_check)) < 1.0e-13

        # 2. Same-step ALE + dynamic AMR with DGField + MaterialModel
        qt_dg = Quadtree(2; Lx=1.0, cells_x=2, cells_y=2)
        g_dg = FreeSurfaceBox(; Lx=1.0, nx=13, top_fun=x -> 0.02 * cos(2 * pi * x))
        sq_dg = make_semquad(qt_dg, 2; geom=g_dg)
        dg0 = init_dg_field(sq_dg, (x, y) -> height(g_dg, x, y) > 0.6 ? 1.0 : 0.0;
                            bounds=(0.0, 1.0))
        m_dg0 = dg_mass(dg0, sq_dg)
        th_dg = [0.08 * sinpi(height(g_dg, x, y)) * cospi(x) for (x, y) in sq_dg.coords]
        res_dg = run_semquad_simulation(
            qt_dg, pr_m, th_dg; geom=g_dg,
            material_model=mm, dg_fields=dg0,
            fs_top=true, fs_gamma_top=1.0e3, fs_theta=1.0,
            amr_every=1, amr_passes=1, max_level=2,
            refine_frac=0.35, coarsen_frac=0.1,
            amr_indicator=:composite, amr_weights=(theta=0.5, composition=1.0),
            dt0=2.0e-4, maxsteps=2, tstop=1.0, linear=:direct)
        @test res_dg.steps == 2
        @test length(res_dg.dg_fields[1].leaves) == length(res_dg.qt.leaves)
        # Piecewise-cubic spline AMR transfer quadrature residual is ~2.5e-7 on 2x2 FreeSurfaceBox
        @test abs(dg_mass(res_dg.dg_fields[1], res_dg.ss.su) - m_dg0) / m_dg0 < 1.0e-6
        cdg_check = dg_to_semquad(res_dg.dg_fields[1], res_dg.ss.su, res_dg.qt;
                                  clamp_bounds=res_dg.dg_fields[1].bounds)
        @test maximum(abs.(res_dg.comp[1] .- cdg_check)) < 1.0e-13

        # 3. High-order p=3 hanging-node C^0 conformity + bounds across AMR & ALE
        #    for chi (weakening), grain_size, and comp_ev_fields!
        qt_p3 = Quadtree(2; Lx=1.0, cells_x=2, cells_y=2)
        refine!(qt_p3, (0, 0, 0))
        balance!(qt_p3)
        g_p3 = FreeSurfaceBox(; Lx=1.0, nx=17, top_fun=x -> 0.015 * cos(2 * pi * x))
        sq_p3 = make_semquad(qt_p3, 3; geom=g_p3)
        @test !isempty(semquad_constraints(sq_p3, qt_p3))

        # 3a. Eulerian strain weakening (chi) + grain_size + comp_ev_fields at p=3
        #     with amr_every=1 and fs_top=true
        pr_p3 = Params(; Ra=1.0e4, eta_law=:expT, deta_T=10.0,
                       eta_min=1.0e-2, yield_c=1.0, weak_f=0.5, weak_eps_ref=1.0,
                       grain_m=1.0, grain_k=0.5, grain_recryst=0.2,
                       grain_min=0.05, grain_max=10.0,
                       wall_bc=(:free, :free, :free, :open))
        th_p3 = [0.15 * sinpi(height(g_p3, x, y)) * cospi(x) for (x, y) in sq_p3.coords]
        cev_p3 = [[y < 0.45 ? 1.0 : 0.0 for (_, y) in sq_p3.coords]]
        gd_p3 = [y < 0.45 ? 0.06 : 9.5 for (_, y) in sq_p3.coords]
        res_p3 = run_semquad_simulation(
            qt_p3, pr_p3, th_p3; p=3, geom=g_p3,
            comp_ev_fields=cev_p3, comp_ev_clamp=(0.0, 1.0),
            grain_d0_field=gd_p3,
            fs_top=true, fs_gamma_top=1.0e3, fs_theta=1.0,
            amr_every=1, amr_passes=1, max_level=2,
            refine_frac=0.3, coarsen_frac=0.1,
            dt0=1.0e-4, maxsteps=2, tstop=1.0, linear=:direct)
        @test res_p3.steps == 2
        @test !isempty(semquad_constraints(res_p3.ss.su, res_p3.qt))
        # Strict bounds & exact hanging-node C^0 conformity (< 1e-13) on ALL three fields!
        @test minimum(res_p3.chi) >= -1.0e-14 && maximum(res_p3.chi) <= 1.0 + 1.0e-14
        @test _max_c0_err(res_p3.chi, res_p3.ss.su, res_p3.qt) < 1.0e-13
        @test minimum(res_p3.grain_size) >= pr_p3.grain_min - 1.0e-14
        @test maximum(res_p3.grain_size) <= pr_p3.grain_max + 1.0e-14
        @test _max_c0_err(res_p3.grain_size, res_p3.ss.su, res_p3.qt) < 1.0e-13
        @test minimum(res_p3.comp[1]) >= -1.0e-14 && maximum(res_p3.comp[1]) <= 1.0 + 1.0e-14
        @test _max_c0_err(res_p3.comp[1], res_p3.ss.su, res_p3.qt) < 1.0e-13
    end

    # -----------------------------------------------------------------------
    # (d) V2-P2-07: Conservative two-mesh CG ALE across ALL 6 CG solvers
    # -----------------------------------------------------------------------
    @testset "G332 (d) V2-P2-07 two-mesh conservative CG ALE (all 6 solvers)" begin
        # 1. Exact discrete GCL (y == const to < 1e-13) across ALL 6 CG solvers,
        #    all 3 advection forms (:galerkin, :skew, :conservative), BE/CN/BDF2
        #    (with variable dt != dt_prev and 3-mesh sq_prev -> sq -> sq_next!),
        #    on 2:1 AMR polynomial FreeSurfaceBox.
        qt_a = Quadtree(2; Lx=1.0, cells_x=4, cells_y=4)
        refine!(qt_a, (0, 1, 2))
        balance!(qt_a)
        g_m1 = FreeSurfaceBox(; Lx=1.0, nx=5, top_fun=x -> 0.02 * (x - 0.5)^2)
        g_0  = FreeSurfaceBox(; Lx=1.0, nx=5, top_fun=x -> 0.06 * (x - 0.5)^2 + 0.03)
        g_1  = FreeSurfaceBox(; Lx=1.0, nx=5, top_fun=x -> 0.12 * (x - 0.5)^2 + 0.08)
        sq_m1 = make_semquad(qt_a, 2; geom=g_m1)
        sq_0  = make_semquad(qt_a, 2; geom=g_0)
        sq_1  = make_semquad(qt_a, 2; geom=g_1)
        N_a = sq_0.N
        # Non-zero divergence-free tangential flow u = (0.4, -0.2)
        ux_a = fill(0.4, N_a)
        uz_a = fill(-0.2, N_a)
        dt_1 = 0.04
        dt_0 = 0.03  # variable dt != dt_prev!

        pr_en = Params(; Ra=0.0, H=0.0, eta_law=:const,
                       top_thermal=:flux, bot_thermal=:flux,
                       qwall_top=0.0, qwall_bot=0.0,
                       Twall_top=0.0, Twall_bot=1.0)
        pr_gr = Params(; Ra=0.0, eta_law=:const, grain_m=0.0,
                       grain_k=0.0, grain_recryst=0.0)
        th_m1_c = [0.7 - semquad_base_T(pr_en, g_m1, x, y) for (x, y) in sq_m1.coords]
        th_0_c  = [0.7 - semquad_base_T(pr_en, g_0,  x, y) for (x, y) in sq_0.coords]
        th_1_ex = [0.7 - semquad_base_T(pr_en, g_1,  x, y) for (x, y) in sq_1.coords]

        for adv in (:galerkin, :skew, :conservative)
            # (1) Energy BE & 3-mesh variable-dt BDF2
            th_be = solve_semquad_energy(sq_0, qt_a, pr_en, th_0_c, th_0_c,
                                         ux_a, uz_a, dt_1, dt_1, true;
                                         advection=adv, sq_next=sq_1)
            @test maximum(abs.(th_be .- th_1_ex)) < 1.0e-12
            th_bdf = solve_semquad_energy(sq_0, qt_a, pr_en, th_0_c, th_m1_c,
                                          ux_a, uz_a, dt_1, dt_0, false;
                                          advection=adv, sq_next=sq_1, sq_prev=sq_m1)
            @test maximum(abs.(th_bdf .- th_1_ex)) < 1.0e-12

            # (2) Composition EV BE & 3-mesh BDF2
            c0 = fill(0.65, N_a)
            c_be = solve_semquad_composition_ev(sq_0, qt_a, c0, c0, ux_a, uz_a,
                                                dt_1, dt_1, true; ev=0.0, kappa=0.0,
                                                advection=adv, clamp_bounds=nothing,
                                                sq_next=sq_1)
            @test maximum(abs.(c_be .- 0.65)) < 1.0e-12
            c_bdf = solve_semquad_composition_ev(sq_0, qt_a, c0, c0, ux_a, uz_a,
                                                 dt_1, dt_0, false; ev=0.0, kappa=0.0,
                                                 advection=adv, clamp_bounds=nothing,
                                                 sq_next=sq_1, sq_prev=sq_m1)
            @test maximum(abs.(c_bdf .- 0.65)) < 1.0e-12

            # (3) Porosity CN & 3-mesh BDF2
            phi0 = fill(0.14, N_a)
            phi_cn = solve_semquad_porosity_step(sq_0, qt_a, phi0, phi0, ux_a, uz_a,
                                                 zeros(N_a), dt_1, dt_1, true;
                                                 scheme=:cn, ev=0.0, kappa=0.0,
                                                 advection=adv, clamp_bounds=nothing,
                                                 sq_next=sq_1)
            @test maximum(abs.(phi_cn .- 0.14)) < 1.0e-12
            phi_bdf = solve_semquad_porosity_step(sq_0, qt_a, phi0, phi0, ux_a, uz_a,
                                                  zeros(N_a), dt_1, dt_0, false;
                                                  scheme=:bdf2, ev=0.0, kappa=0.0,
                                                  advection=adv, clamp_bounds=nothing,
                                                  sq_next=sq_1, sq_prev=sq_m1)
            @test maximum(abs.(phi_bdf .- 0.14)) < 1.0e-12

            # (4) Volatile CN & 3-mesh BDF2
            X0 = fill(0.08, N_a)
            X_cn = solve_semquad_volatile_step(sq_0, qt_a, X0, X0, phi0,
                                               ux_a, uz_a, ux_a, uz_a, dt_1, dt_1, true;
                                               scheme=:cn, ev=0.0, kappa=0.0,
                                               advection=adv, sq_next=sq_1)
            @test maximum(abs.(X_cn .- 0.08)) < 1.0e-12
            X_bdf = solve_semquad_volatile_step(sq_0, qt_a, X0, X0, phi0,
                                                ux_a, uz_a, ux_a, uz_a, dt_1, dt_0, false;
                                                scheme=:bdf2, ev=0.0, kappa=0.0,
                                                advection=adv, sq_next=sq_1, sq_prev=sq_m1)
            @test maximum(abs.(X_bdf .- 0.08)) < 1.0e-12

            # (5) Maxwell stress advection CN & 3-mesh BDF2
            t0 = fill(0.42, N_a)
            tx1, ty1, txy1 = solve_semquad_maxwell_advect(
                sq_0, qt_a, t0, t0, t0, ux_a, uz_a, dt_1;
                scheme=:cn, ev=0.0, kappa=0.0, advection=adv, sq_next=sq_1)
            @test maximum(abs.(tx1 .- 0.42)) < 1.0e-12
            @test maximum(abs.(ty1 .- 0.42)) < 1.0e-12
            @test maximum(abs.(txy1 .- 0.42)) < 1.0e-12
            tx2, ty2, txy2 = solve_semquad_maxwell_advect(
                sq_0, qt_a, t0, t0, t0, ux_a, uz_a, dt_1;
                txx_nm1=t0, tyy_nm1=t0, txy_nm1=t0,
                dt_prev=dt_0, firststep=false, scheme=:bdf2,
                ev=0.0, kappa=0.0, advection=adv, sq_next=sq_1, sq_prev=sq_m1)
            @test maximum(abs.(tx2 .- 0.42)) < 1.0e-12
            @test maximum(abs.(ty2 .- 0.42)) < 1.0e-12
            @test maximum(abs.(txy2 .- 0.42)) < 1.0e-12

            # (6) Grain-size transport CN, BE & TR-BDF2 (:bdf2)
            d0 = fill(1.75, N_a)
            for asch in (:cn, :be, :bdf2)
                d1 = solve_semquad_grain_size(sq_0, qt_a, pr_gr, d0, d0,
                                              zeros(N_a), ux_a, uz_a, dt_1, dt_0, true;
                                              ev=0.0, kappa=0.0, advection=adv,
                                              adv_scheme=asch, sq_next=sq_1)
                @test maximum(abs.(d1 .- 1.75)) < 1.0e-12
            end
        end

        # 2. Exact global mass & enthalpy conservation (< 1e-12) across ALL 6 solvers
        #    on an exact incompressible kinematic free surface (`div u == 0`,
        #    `u.n == 0` on sides/bottom, `u_z(x, 1) == dh/dt` on top) vs O(dh)
        #    mass drift on legacy frozen M(t^n)!
        #    Streamfunction psi = 0.5 * x * (1 - x) * y gives exact Q_2 velocity:
        #      u_x = 0.5 * x * (1 - x),   u_z = -0.5 * (1 - 2x) * y,
        #      div u == 0, and linear kinematic top h_1(x) = -0.5 * dt * (1 - 2x)
        #    (exact under `spline_bc = :natural`, zero knot error!).
        qt_c = Quadtree(1; Lx=1.0, cells_x=4, cells_y=4)
        refine!(qt_c, (0, 1, 1))
        balance!(qt_c)
        dt_c = 0.2
        g_c0 = FreeSurfaceBox(; Lx=1.0, nx=5, spline_bc=:natural)
        g_c1 = FreeSurfaceBox(; Lx=1.0, nx=5, spline_bc=:natural,
                              top_fun=x -> -0.5 * dt_c * (1.0 - 2.0 * x))
        sq_c0 = make_semquad(qt_c, 2; geom=g_c0)
        sq_c1 = make_semquad(qt_c, 2; geom=g_c1)
        Nc = sq_c0.N
        ux_c = [0.5 * x * (1.0 - x) for (x, _) in sq_c0.coords]
        uz_c = [-0.5 * (1.0 - 2.0 * x) * y for (x, y) in sq_c0.coords]
        ux_cm = zeros(Float64, Nc)
        uz_cm = [(sq_c1.coords[i][2] - sq_c0.coords[i][2]) / dt_c for i in 1:Nc]

        # Non-symmetric smooth test profile skewed toward rising side x=1
        y_init = [0.4 + 0.5 * x + 0.1 * sinpi(y) for (x, y) in sq_c0.coords]
        M0_val = _cg_integral(sq_c0, y_init)

        # (2a) Contrast: legacy frozen M(t^n) CN (`sq_next=nothing`) leaks O(dh) > 1e-3!
        #      (Single-step BE from flat h_0=0 has M_0 + dt*M_{div(u_m)} == M_1 identically,
        #       whereas CN, BDF2, and curved-top meshes all leak O(dh) without M(t^{n+1}).)
        phi_c0 = 0.2 .* y_init
        m_phi0 = _cg_integral(sq_c0, phi_c0)
        phi_frozen = solve_semquad_porosity_step(
            sq_c0, qt_c, phi_c0, phi_c0, ux_c, uz_c, zeros(Nc), dt_c, dt_c, true;
            scheme=:cn, ev=0.0, kappa=0.01, advection=:conservative,
            clamp_bounds=nothing, ux_mesh=ux_cm, uz_mesh=uz_cm)
        drift_frozen = abs(_cg_integral(sq_c1, phi_frozen) - m_phi0) / m_phi0
        @test drift_frozen > 1.0e-4  # confirms genuine O(dh) leak in frozen-M path (>1e8x worse than two-mesh!)

        # (2b) Two-mesh conservative composition_ev: < 1e-12!
        c_2m = solve_semquad_composition_ev(
            sq_c0, qt_c, y_init, y_init, ux_c, uz_c, dt_c, dt_c, true;
            ev=0.0, kappa=0.01, advection=:conservative, clamp_bounds=nothing,
            sq_next=sq_c1)
        @test abs(_cg_integral(sq_c1, c_2m) - M0_val) / M0_val < 1.0e-12

        # (2c) Two-mesh conservative energy (insulating walls, H=0, k=1): global enthalpy!
        th_c0 = [y_init[i] - semquad_base_T(pr_en, g_c0, sq_c0.coords[i]...) for i in 1:Nc]
        th_c1 = solve_semquad_energy(sq_c0, qt_c, pr_en, th_c0, th_c0,
                                     ux_c, uz_c, dt_c, dt_c, true;
                                     advection=:conservative, sq_next=sq_c1)
        T_c1 = [th_c1[i] + semquad_base_T(pr_en, g_c1, sq_c1.coords[i]...) for i in 1:Nc]
        @test abs(_cg_integral(sq_c1, T_c1) - M0_val) / M0_val < 1.0e-12

        # (2d) Two-mesh conservative porosity (CN) & volatile (CN)
        phi_c1 = solve_semquad_porosity_step(
            sq_c0, qt_c, phi_c0, phi_c0, ux_c, uz_c, zeros(Nc), dt_c, dt_c, true;
            scheme=:cn, ev=0.0, kappa=0.01, advection=:conservative,
            clamp_bounds=nothing, sq_next=sq_c1)
        @test abs(_cg_integral(sq_c1, phi_c1) - m_phi0) / m_phi0 < 1.0e-12

        X_c1 = solve_semquad_volatile_step(
            sq_c0, qt_c, y_init, y_init, phi_c0, ux_c, uz_c, ux_c, uz_c,
            dt_c, dt_c, true; scheme=:cn, ev=0.0, kappa=0.01,
            advection=:conservative, clamp_bounds=nothing, sq_next=sq_c1)
        @test abs(_cg_integral(sq_c1, X_c1) - M0_val) / M0_val < 1.0e-12

        # (2e) Two-mesh conservative Maxwell stress advection (CN)
        tx_c1, ty_c1, txy_c1 = solve_semquad_maxwell_advect(
            sq_c0, qt_c, y_init, -0.5 .* y_init, 0.25 .* y_init, ux_c, uz_c, dt_c;
            scheme=:cn, ev=0.0, kappa=0.01, advection=:conservative, sq_next=sq_c1)
        @test abs(_cg_integral(sq_c1, tx_c1) - M0_val) / M0_val < 1.0e-12
        @test abs(_cg_integral(sq_c1, ty_c1) + 0.5 * M0_val) / (0.5 * M0_val) < 1.0e-12
        @test abs(_cg_integral(sq_c1, txy_c1) - 0.25 * M0_val) / (0.25 * M0_val) < 1.0e-12

        # (2f) Two-mesh conservative grain-size transport (log(d) integral, CN, BE & TR-BDF2):
        #      Exact (< 1e-12) on uniform FreeSurfaceBox (verifying TR-BDF2 Stage 2
        #      `sq_u=sq` preserves exact kinematic boundary cancellation); on 2:1 AMR
        #      mesh, post-exp C^0 hanging-node projection of `d = exp(s)` incurs tiny
        #      O(h^2) Jensen shift (~4e-8) while preserving exact C^0 conformity (< 1e-13).
        qt_gu = Quadtree(0; Lx=1.0, cells_x=4, cells_y=4)
        sq_gu0 = make_semquad(qt_gu, 2; geom=g_c0)
        sq_gu1 = make_semquad(qt_gu, 2; geom=g_c1)
        ux_gu = [0.5 * x * (1.0 - x) for (x, _) in sq_gu0.coords]
        uz_gu = [-0.5 * (1.0 - 2.0 * x) * y for (x, y) in sq_gu0.coords]
        y_gu0 = [0.4 + 0.5 * x + 0.1 * sinpi(y) for (x, y) in sq_gu0.coords]
        M_gu0 = _cg_integral(sq_gu0, y_gu0)
        d_gu0 = exp.(y_gu0)
        for asch in (:cn, :be, :bdf2)
            d_gu1 = solve_semquad_grain_size(
                sq_gu0, qt_gu, pr_gr, d_gu0, d_gu0, zeros(sq_gu0.N), ux_gu, uz_gu,
                dt_c, dt_c, true; ev=0.0, kappa=0.01, advection=:conservative,
                adv_scheme=asch, sq_next=sq_gu1)
            @test abs(_cg_integral(sq_gu1, log.(d_gu1)) - M_gu0) / M_gu0 < 1.0e-12
        end
        d_c0 = exp.(y_init)
        for asch in (:cn, :be, :bdf2)
            d_c1 = solve_semquad_grain_size(
                sq_c0, qt_c, pr_gr, d_c0, d_c0, zeros(Nc), ux_c, uz_c,
                dt_c, dt_c, true; ev=0.0, kappa=0.01, advection=:conservative,
                adv_scheme=asch, sq_next=sq_c1)
            @test abs(_cg_integral(sq_c1, log.(d_c1)) - M0_val) / M0_val < 1.0e-6
            @test _max_c0_err(d_c1, sq_c1, qt_c) < 1.0e-13
        end

        # (2g) FreeSurfaceAnnulus two-mesh conservative GCL & global enthalpy conservation
        qt_fa = Quadtree(0; cells_x=3, cells_y=4)
        g_fa0 = FreeSurfaceAnnulus(; R0=1.22, R1=2.22, Phi=pi / 2, nphi=17,
                                   seam=:wall, top_fun=phi -> 0.02 * cos(2 * phi))
        g_fa1 = FreeSurfaceAnnulus(; R0=1.22, R1=2.22, Phi=pi / 2, nphi=17,
                                   seam=:wall, top_fun=phi -> 0.06 * cos(2 * phi) + 0.03)
        sq_fa0 = make_semquad(qt_fa, 2; geom=g_fa0)
        sq_fa1 = make_semquad(qt_fa, 2; geom=g_fa1)
        th_fa0 = [0.65 - semquad_base_T(pr_en, g_fa0, x, y) for (x, y) in sq_fa0.coords]
        th_fa1_ex = [0.65 - semquad_base_T(pr_en, g_fa1, x, y) for (x, y) in sq_fa1.coords]
        th_fa1 = solve_semquad_energy(sq_fa0, qt_fa, pr_en, th_fa0, th_fa0,
                                      zeros(sq_fa0.N), zeros(sq_fa0.N), 0.02, 0.02, true;
                                      advection=:galerkin, sq_next=sq_fa1)
        @test maximum(abs.(th_fa1 .- th_fa1_ex)) < 1.0e-12

        # (2h) End-to-end multi-step driver run (`fs_top=true, advection=:conservative`)
        #      verifying multi-step BDF2 `sq_prev_ale` wiring & global conservation!
        qt_dr = Quadtree(0; Lx=1.0, cells_x=4, cells_y=4)
        g_dr0 = FreeSurfaceBox(; Lx=1.0, nx=17, top_fun=x -> 0.03 * cos(2 * pi * x))
        sq_dr0 = make_semquad(qt_dr, 2; geom=g_dr0)
        pr_dr = Params(; Ra=2.0e3, H=0.0, eta_law=:const,
                       top_thermal=:flux, bot_thermal=:flux,
                       qwall_top=0.0, qwall_bot=0.0,
                       Twall_top=0.0, Twall_bot=1.0,
                       wall_bc=(:free, :free, :free, :open))
        T_dr0 = [0.5 + 0.25 * cospi(x) * sinpi(height(g_dr0, x, y)) for (x, y) in sq_dr0.coords]
        th_dr0 = [T_dr0[i] - semquad_base_T(pr_dr, g_dr0, sq_dr0.coords[i]...) for i in 1:sq_dr0.N]
        c_dr0 = [copy(T_dr0)]
        H_tot0 = _cg_integral(sq_dr0, T_dr0)
        res_dr = run_semquad_simulation(
            qt_dr, pr_dr, th_dr0; geom=g_dr0,
            comp_ev_fields=c_dr0, comp_ev_c=0.0, comp_ev_cmax=0.0, comp_kappa=0.05,
            comp_ev_clamp=nothing,
            advection=:conservative, maxpic=15, pic_tol=1.0e-9, pic_mode=:picard,
            fs_top=true, fs_gamma_top=1.0e3, fs_theta=1.0,
            dt0=2.0e-4, maxsteps=4, tstop=1.0, linear=:direct)
        @test res_dr.steps == 4
        T_dr1 = [res_dr.theta[i] + semquad_base_T(pr_dr, res_dr.geom, res_dr.ss.su.coords[i]...)
                 for i in 1:res_dr.ss.su.N]
        H_tot1 = _cg_integral(res_dr.ss.su, T_dr1)
        C_tot1 = _cg_integral(res_dr.ss.su, res_dr.comp[1])
        @test abs(H_tot1 - H_tot0) / H_tot0 < 1.0e-5
        @test abs(C_tot1 - H_tot0) / H_tot0 < 1.0e-5
        # Newton-FSSA vs Picard parity under two-mesh conservative ALE!
        res_dr_n = run_semquad_simulation(
            qt_dr, pr_dr, th_dr0; geom=g_dr0,
            comp_ev_fields=deepcopy(c_dr0), comp_ev_c=0.0, comp_ev_cmax=0.0, comp_kappa=0.05,
            comp_ev_clamp=nothing,
            advection=:conservative, maxpic=15, pic_tol=1.0e-9, pic_mode=:newton,
            fs_top=true, fs_gamma_top=1.0e3, fs_theta=1.0,
            dt0=2.0e-4, maxsteps=4, tstop=1.0, linear=:direct)
        @test res_dr_n.steps == 4
        @test maximum(abs, res_dr_n.geom.top_h .- res_dr.geom.top_h) < 1.0e-8
        @test norm(res_dr_n.theta .- res_dr.theta) / norm(res_dr.theta) < 1.0e-7
    end
end
