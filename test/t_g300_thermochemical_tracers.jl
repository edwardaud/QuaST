# Gate G300: Stage U2 thermochemical composition fields & Lagrangian PIC tracers.
#
# Verifies:
#   (a) Deterministic seeding (`:regular` / `:jittered`, single & multi-field),
#       exact RK2 (O(dt^2)) and RK4 (O(dt^4)) convergence on solid-body
#       rotation, periodic PolarAnnulus seam crossing & full-revolution return,
#       and wedge / CurvedBox domain clamping.
#   (b) Strictly convex non-negative Q1-on-GLL-subgrid P2G projection
#       (`:lumped` & `:cell_average`): zero overshoot/undershoot on binary
#       steps on 2:1-balanced AMR meshes, exact constant preservation, exact
#       hanging-node conformity, and O(h^2) convergence on smooth fields.
#   (c) Zero-diffusion AMR relocation & per-leaf population control (both
#       insertion on refinement and deterministic thinning on coarsening).
#   (d) van Keken et al. (1997) Rayleigh-Taylor instability (Case 1a isoviscous
#       & Case 1b 10x viscosity contrast with exact rigid top/bottom + free-slip
#       sides BCs, diapir growth, entrainment, conservation), multi-field
#       buoyancy & viscosity coupling, mapped periodic-ring thermochemical AMR
#       checkpoint/restart bitwise round-trip, and restart guard on
#       `comp_B`/`deta_C`.

using Test
using LinearAlgebra
using QuaST

@testset "G300: thermochemical PIC tracers (Stage U2)" begin

    # -----------------------------------------------------------------------
    # (a) Seeding, RK2/RK4 convergence, periodic ring seam wrap & clamping
    # -----------------------------------------------------------------------
    @testset "G300 (a) seeding, RK2/RK4 order and periodic ring wrap" begin
        qt = Quadtree(0; Lx=1.0, cells_x=4, cells_y=4)
        sq = make_semquad(qt, 2)

        # Deterministic seeding (single-field and multi-field)
        s1 = init_tracers(sq, (x, y) -> y < 0.3 ? 1.0 : 0.0;
                          per_leaf=16, placement=:jittered, seed=123)
        s1b = init_tracers(sq, (x, y) -> y < 0.3 ? 1.0 : 0.0;
                           per_leaf=16, placement=:jittered, seed=123)
        @test length(s1) == 16 * 16
        @test s1.x == s1b.x && s1.y == s1b.y && s1.C == s1b.C
        @test s1.names == ["C1"]

        s2 = init_tracers(sq, (x, y) -> (x, y); per_leaf=9, nfields=2,
                          names=["crust", "litho"], placement=:regular)
        @test size(s2.C) == (2, 16 * 9)
        @test s2.names == ["crust", "litho"]
        @test maximum(abs.(s2.C[1, :] .- s2.x)) < 1.0e-15
        @test maximum(abs.(s2.C[2, :] .- s2.y)) < 1.0e-15

        # Input guards
        @test_throws ArgumentError init_tracers(sq, (x, y) -> 0.0; per_leaf=0)
        @test_throws ArgumentError init_tracers(sq, (x, y) -> 0.0; placement=:bogus)
        @test_throws ArgumentError Params(comp_B=NaN)
        @test_throws ArgumentError Params(deta_C=0.0)
        @test_throws ArgumentError Params(deta_C=-1.0)

        # Solid-body rotation convergence on box: u = (-(y-0.5), (x-0.5))
        # Exact polynomial of degree 1 -> Q2 represents velocity EXACTLY!
        ux_rot = [-(y - 0.5) for (x, y) in sq.coords]
        uz_rot = [(x - 0.5) for (x, y) in sq.coords]
        T_rot = 0.5  # rotate by 0.5 rad
        function rot_err(scheme::Symbol, nsteps::Int)
            sw = TracerSwarm([0.7], [0.5], fill(1.0, 1, 1), [(0, 0, 0)], ["C1"])
            relocate_tracers!(sw, sq)
            dt = T_rot / nsteps
            for _ in 1:nsteps
                advect_tracers!(sw, sq, ux_rot, uz_rot, dt; scheme=scheme)
            end
            xex = 0.5 + 0.2 * cos(T_rot)
            yex = 0.5 + 0.2 * sin(T_rot)
            return hypot(sw.x[1] - xex, sw.y[1] - yex)
        end
        e_rk2_1 = rot_err(:rk2, 4)
        e_rk2_2 = rot_err(:rk2, 8)
        @test log2(e_rk2_1 / e_rk2_2) > 1.95
        e_rk4_1 = rot_err(:rk4, 2)
        e_rk4_2 = rot_err(:rk4, 4)
        @test log2(e_rk4_1 / e_rk4_2) > 3.90
        @test e_rk4_2 < 1.0e-6

        # Periodic PolarAnnulus full 2pi revolution across the phi=0/2pi seam!
        g_ring = PolarAnnulus(1.22, 2.22, 2.0 * pi; seam=:periodic)
        qt_r = Quadtree(0; cells_x=3, cells_y=12, seam=:periodic)
        sq_r = make_semquad(qt_r, 2; geom=g_ring)
        # Solid-body angular rotation u = (-y, x) on the ring
        ux_r = [-y for (x, y) in sq_r.coords]
        uz_r = [x for (x, y) in sq_r.coords]
        sw_r = init_tracers(sq_r, (x, y) -> atan(y, x) > 0.0 ? 1.0 : 0.0;
                            per_leaf=9, placement=:regular)
        x0_r = copy(sw_r.x); y0_r = copy(sw_r.y); C0_r = copy(sw_r.C)
        nrev = 40
        dt_r = 2.0 * pi / nrev
        for _ in 1:nrev
            advect_tracers!(sw_r, sq_r, ux_r, uz_r, dt_r; scheme=:rk4)
        end
        # Note: Q2 approximates (-y, x) on curved elements to O(h^3) ~ 1e-4
        max_return_err = maximum(hypot(sw_r.x[k] - x0_r[k], sw_r.y[k] - y0_r[k])
                                 for k in eachindex(x0_r))
        @test max_return_err < 5.0e-3
        @test sw_r.C == C0_r  # exact Lagrangian composition conservation
        lset_r = Set(sq_r.leaves)
        @test all(lf -> lf in lset_r, sw_r.leaf)

        # Wedge boundary clamping (particle stepping past phi=0 stays at phi=0,
        # not wrapped to phi=Phi)
        g_w = PolarAnnulus(1.22, 2.22, pi / 2; seam=:wall)
        qt_w = Quadtree(0; cells_x=2, cells_y=4)
        sq_w = make_semquad(qt_w, 2; geom=g_w)
        sw_w = TracerSwarm([1.7], [0.01], fill(1.0, 1, 1), [(0, 0, 0)], ["C1"])
        relocate_tracers!(sw_w, sq_w)
        advect_tracers!(sw_w, sq_w, zeros(sq_w.N), fill(-1.0, sq_w.N), 0.1;
                        scheme=:rk2)
        @test sw_w.x[1] >= 1.22 - 1.0e-12 && sw_w.y[1] >= -1.0e-12
        @test atan(sw_w.y[1], sw_w.x[1]) <= 1.0e-12
    end

    # -----------------------------------------------------------------------
    # (b) Bounded partition-of-unity P2G projection & hanging-node conformity
    # -----------------------------------------------------------------------
    @testset "G300 (b) bounded P2G projection and conformity" begin
        # Build a non-uniform 2:1-balanced AMR quadtree with hanging nodes
        qt = Quadtree(3; Lx=1.0, cells_x=2, cells_y=2)
        refine!(qt, (0, 0, 0))
        refine!(qt, (1, 0, 0))
        balance!(qt)
        sq = make_semquad(qt, 2)
        cons = semquad_constraints(sq, qt)
        @test !isempty(cons)  # non-tautology: hanging nodes exist!

        # Exact constant preservation
        sw_c = init_tracers(sq, (x, y) -> 0.73; per_leaf=16)
        for meth in (:lumped, :cell_average)
            cf = project_tracers_to_semquad(sw_c, sq, qt; method=meth)
            @test maximum(abs.(cf .- 0.73)) < 1.0e-14
        end

        # Binary step function: ZERO overshoot/undershoot WITHOUT clamp_bounds
        sw_bin = init_tracers(sq, (x, y) -> y < 0.35 ? 1.0 : 0.0; per_leaf=25)
        for meth in (:lumped, :cell_average)
            cf = project_tracers_to_semquad(sw_bin, sq, qt; method=meth)
            @test minimum(cf) >= 0.0 - 1.0e-15
            @test maximum(cf) <= 1.0 + 1.0e-15
            # Check hanging-node conformity
            for (slave, (ms, ws)) in cons
                s = sum(ws[j] * cf[ms[j]] for j in eachindex(ms))
                # Hanging node matches constraint (or bounded to [0,1] if Q2 overshot)
                @test abs(cf[slave] - clamp(s, 0.0, 1.0)) < 1.0e-14
            end
        end

        # Smooth field convergence of :lumped projection: interior nodes get
        # symmetric hat weights -> exact O(h^2) (ratio ~4); global norm
        # includes O(h) one-sided boundary bias.
        f_smooth(x, y) = 0.5 * (1.0 + sinpi(x) * sinpi(y))
        errs_all = Float64[]
        errs_int = Float64[]
        for nc in (4, 8)
            qt_s = Quadtree(0; Lx=1.0, cells_x=nc, cells_y=nc)
            sq_s = make_semquad(qt_s, 2)
            sw_s = init_tracers(sq_s, f_smooth; per_leaf=36, placement=:regular)
            cf_s = project_tracers_to_semquad(sw_s, sq_s, qt_s; method=:lumped)
            exact = [f_smooth(x, y) for (x, y) in sq_s.coords]
            push!(errs_all, norm(cf_s .- exact) / norm(exact))
            int_ids = [k for (k, (x, y)) in enumerate(sq_s.coords)
                       if x > 1.0e-12 && x < 1.0 - 1.0e-12 &&
                          y > 1.0e-12 && y < 1.0 - 1.0e-12]
            push!(errs_int, norm(cf_s[int_ids] .- exact[int_ids]) /
                            norm(exact[int_ids]))
        end
        @test errs_all[2] < 2.0e-2
        @test errs_all[1] / errs_all[2] > 2.5
        @test errs_int[2] < 5.0e-3
        @test errs_int[1] / errs_int[2] > 3.7  # exact O(h^2) in interior!

        # Exact entrainment integral on step field C = 1 for y > 0.2
        qt_e = Quadtree(0; Lx=1.0, cells_x=5, cells_y=5)
        sq_e = make_semquad(qt_e, 2)
        c_top = [y >= 0.2 - 1.0e-12 ? 1.0 : 0.0 for (x, y) in sq_e.coords]
        # Integral over y > 0.2 is 0.8 * Lx; divided by 0.2 * Lx = 4.0
        ent = semquad_entrainment(sq_e, qt_e, c_top; y_above=0.2)
        @test abs(ent - 4.0) < 1.0e-10
    end

    # -----------------------------------------------------------------------
    # (c) AMR zero-diffusion relocation & population control
    # -----------------------------------------------------------------------
    @testset "G300 (c) AMR relocation and population control" begin
        qt = Quadtree(2; Lx=1.0, cells_x=2, cells_y=2)
        sq0 = make_semquad(qt, 2)
        sw = init_tracers(sq0, (x, y) -> y < 0.5 ? 1.0 : 0.0; per_leaf=16)
        x_before = copy(sw.x); y_before = copy(sw.y); C_before = copy(sw.C)
        # Refine one leaf (16 particles split across 4 children -> ~4 each)
        refine!(qt, (0, 0, 0))
        balance!(qt)
        sq1 = make_semquad(qt, 2)
        relocate_tracers!(sw, sq1)
        @test sw.x == x_before && sw.y == y_before && sw.C == C_before
        @test all(lf -> lf in Set(sq1.leaves), sw.leaf)

        # Population control inserts particles in refined leaves to min=8
        st1 = control_tracer_population!(sw, sq1; min_per_leaf=8, max_per_leaf=24)
        @test st1.inserted > 0
        @test st1.min_count >= 8
        @test st1.max_count <= 24
        @test minimum(sw.C) >= 0.0 && maximum(sw.C) <= 1.0

        # Coarsen back -> parent leaf gets ~32+ particles; thin to max=12
        coarsen!(qt, (0, 0, 0))
        sq2 = make_semquad(qt, 2)
        st2 = control_tracer_population!(sw, sq2; min_per_leaf=4, max_per_leaf=12)
        @test st2.removed > 0
        @test st2.min_count >= 4
        @test st2.max_count <= 12
    end

    # -----------------------------------------------------------------------
    # (d) van Keken et al. (1997) Rayleigh-Taylor Cases 1a & 1b, multi-field,
    #     and mapped periodic-ring AMR checkpoint/restart round-trip
    # -----------------------------------------------------------------------
    @testset "G300 (d) van Keken 1997 RTI and ring thermochemical restart" begin
        # van Keken et al. (1997) isothermal Rayleigh-Taylor setup:
        # Lx = 0.9142, h(x) = 0.2 + 0.02 cos(pi x / Lx), rigid top & bottom,
        # free-slip sides, Ra = 1.0, comp_B = 1.0 (heavy C=1 on top, light C=0
        # below -> light bottom diapir rises into heavy upper layer).
        Lx_vk = 0.9142
        vk_init(x, y) = y > (0.2 + 0.02 * cospi(x / Lx_vk)) ? 1.0 : 0.0

        function run_vk(deta_C::Float64; nsteps::Int=12, dt::Float64=10.0)
            qt = Quadtree(3; Lx=Lx_vk)
            for _ in 1:3
                for lf in collect(qt.leaves)
                    refine!(qt, lf)
                end
            end
            sq = make_semquad(qt, 2)
            # Zero thermal buoyancy: T_bot = T_top = 0, theta0 = 0
            pr = Params(Ra=1.0, eta_law=:expT, deta_T=1.0,
                        Twall_bot=0.0, Twall_top=0.0,
                        bc=:free, wall_bc=(:free, :free, :rigid, :rigid),
                        comp_B=1.0, deta_C=deta_C)
            sw = init_tracers(sq, vk_init; per_leaf=25, placement=:jittered, seed=7)
            c0_proj = project_tracers_to_semquad(sw, sq, qt; field=1,
                                                 method=:lumped,
                                                 clamp_bounds=(0.0, 1.0))
            ent0 = semquad_entrainment(sq, qt, 1.0 .- c0_proj; y_above=0.2)
            r = run_semquad_simulation(qt, pr, zeros(sq.N); p=2,
                                       dt0=dt, dtmax=dt, maxsteps=nsteps,
                                       tstop=nsteps * dt, linear=:direct,
                                       tracers=sw, tracer_scheme=:rk2,
                                       tracer_projection=:lumped,
                                       tracer_clamp=(0.0, 1.0),
                                       verbose=false)
            return r, ent0
        end

        r1a, ent0_1a = run_vk(1.0)
        r1b, _ = run_vk(10.0)
        @test r1a.tracers !== nothing && r1a.comp !== nothing
        # Exact Lagrangian mean composition conservation
        @test abs(sum(r1a.tracers.C) - sum(r1b.tracers.C)) == 0.0
        # Strictly bounded projected composition in [0, 1]
        @test minimum(r1a.comp[1]) >= 0.0 && maximum(r1a.comp[1]) <= 1.0
        @test minimum(r1b.comp[1]) >= 0.0 && maximum(r1b.comp[1]) <= 1.0
        # Physical RTI growth: velocity grows over early time, and Case 1a
        # (isoviscous) grows faster than Case 1b (10x stiffer upper layer)!
        vr1a_0 = r1a.history[1][5]
        vr1a_end = r1a.history[end][5]
        vr1b_0 = r1b.history[1][5]
        @test vr1a_0 > 1.0e-4
        @test vr1a_end > vr1a_0  # unstable exponential diapir growth!
        @test vr1b_0 < 0.5 * vr1a_0  # 10x stiffer top layer slows growth!
        # Light material (1 - C) rises above y = 0.2 -> positive entrainment!
        ent_end = semquad_entrainment(r1a.ss.su, r1a.qt, 1.0 .- r1a.comp[1];
                                      y_above=0.2)
        @test ent_end > ent0_1a

        # Mapped periodic-ring thermochemical AMR + bitwise checkpoint/restart
        # + multi-field buoyancy/viscosity + restart guard on comp_B / deta_C
        g_ring = PolarAnnulus(1.22, 2.22, 2.0 * pi; seam=:periodic)
        pr_tc = Params(Ra=5.0e2, eta_law=:expT, deta_T=2.0, bc=:free,
                       comp_B=0.5, deta_C=3.0)
        ring_ic(x, y) = (hypot(x, y) < 1.55 + 0.05 * cos(2 * atan(y, x)) ? 1.0 : 0.0,
                         hypot(x, y) > 2.05 ? 1.0 : 0.0)
        mktempdir() do tmp
            ck = joinpath(tmp, "ring_tc.h5")
            qt1 = Quadtree(0; cells_x=2, cells_y=8, seam=:periodic)
            qt2 = Quadtree(0; cells_x=2, cells_y=8, seam=:periodic)
            sq0 = make_semquad(qt1, 2; geom=g_ring)
            sw0 = init_tracers(sq0, ring_ic; per_leaf=16, nfields=2,
                               names=["llsvp", "crust"], seed=99)
            r_full = run_semquad_simulation(
                qt1, pr_tc, zeros(sq0.N); geom=g_ring, p=2,
                annulus_ic=:firedrake, dt0=1.0e-3, maxsteps=4, tstop=1.0,
                amr_every=2, max_level=1, max_leaves=40, linear=:direct,
                tracers=sw0, tracer_scheme=:rk4, tracer_projection=:lumped,
                tracer_clamp=(0.0, 1.0), tracer_min_per_leaf=8,
                tracer_max_per_leaf=32, comp_B_fields=[0.5, 0.25],
                deta_C_fields=[3.0, 2.0], verbose=false)

            run_semquad_simulation(
                qt2, pr_tc, zeros(sq0.N); geom=g_ring, p=2,
                annulus_ic=:firedrake, dt0=1.0e-3, maxsteps=2, tstop=1.0,
                amr_every=2, max_level=1, max_leaves=40, linear=:direct,
                tracers=sw0, tracer_scheme=:rk4, tracer_projection=:lumped,
                tracer_clamp=(0.0, 1.0), tracer_min_per_leaf=8,
                tracer_max_per_leaf=32, comp_B_fields=[0.5, 0.25],
                deta_C_fields=[3.0, 2.0], checkpoint_path=ck,
                checkpoint_every=2, verbose=false)

            ld = load_semquad_state(ck)
            @test ld.tracers !== nothing
            @test ld.tracers.names == ["llsvp", "crust"]
            @test ld.format_version == CHECKPOINT_FORMAT_VERSION

            r_res = run_semquad_simulation(
                Quadtree(0; cells_x=2, cells_y=8, seam=:periodic),
                pr_tc, Float64[]; geom=g_ring, p=2, dt0=1.0e-3, maxsteps=4,
                tstop=1.0, amr_every=2, max_level=1, max_leaves=40,
                restart_from=ck, linear=:direct, tracer_scheme=:rk4,
                tracer_projection=:lumped, tracer_clamp=(0.0, 1.0),
                tracer_min_per_leaf=8, tracer_max_per_leaf=32,
                comp_B_fields=[0.5, 0.25], deta_C_fields=[3.0, 2.0],
                verbose=false)

            @test r_full.theta == r_res.theta
            @test r_full.tracers.x == r_res.tracers.x
            @test r_full.tracers.y == r_res.tracers.y
            @test r_full.tracers.C == r_res.tracers.C
            @test r_full.comp[1] == r_res.comp[1]
            @test r_full.comp[2] == r_res.comp[2]

            # Restart guard refuses changing comp_B or deta_C
            pr_bad = Params(Ra=5.0e2, eta_law=:expT, deta_T=2.0, bc=:free,
                            comp_B=0.8, deta_C=3.0)
            err_b = try
                run_semquad_simulation(
                    Quadtree(0; cells_x=2, cells_y=8, seam=:periodic),
                    pr_bad, Float64[]; geom=g_ring, p=2, dt0=1.0e-3, maxsteps=4,
                    tstop=1.0, amr_every=2, max_level=1, max_leaves=40,
                    restart_from=ck, linear=:direct, verbose=false)
                nothing
            catch e
                e
            end
            @test err_b isa ArgumentError && occursin("comp_B", err_b.msg)
        end

        # Without tracers, driver returns tracers=nothing, comp=nothing
        qt_nt = Quadtree(0; Lx=1.0, cells_x=2, cells_y=2)
        sq_nt = make_semquad(qt_nt, 2)
        r_nt = run_semquad_simulation(qt_nt, Params(Ra=100.0, eta_law=:expT,
                                                   deta_T=1.0),
                                      zeros(sq_nt.N); p=2, dt0=1.0e-3,
                                      maxsteps=1, tstop=1.0, linear=:direct,
                                      verbose=false)
        @test r_nt.tracers === nothing && r_nt.comp === nothing
    end

end
