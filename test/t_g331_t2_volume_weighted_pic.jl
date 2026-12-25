# G331: Campaign T Stage T2 — Volume-weighted conservative PIC (`TracerSwarm.w`,
# AxisymmetricShell 2*pi*R seeding, strictly conservative pairwise merging &
# stratified donor-splitting under 15 dynamic AMR+advection cycles, unbiased
# 2:1 AMR `:cell_average` & `:lumped` P2G, HDF5 v2 compatibility — V2-P1-14)
# and interior GL compositional buoyancy clamping for Q_2..Q_4 (V2-P1-17).
using Test, QuaST, LinearAlgebra, HDF5

function _g331_uniform(L::Int; cx::Int=1, cy::Int=1,
                       Lx::Float64=Float64(cx) / Float64(cy),
                       seam::Symbol=:none)
    qt = Quadtree(L; Lx=Lx, cells_x=cx, cells_y=cy, seam=seam)
    for _ in 1:L, lf in collect(qt.leaves)
        refine!(qt, lf)
    end
    balance!(qt)
    return qt
end

@testset "G331 Campaign T Stage T2: volume-weighted PIC & GL buoyancy clamp" begin
    # ========================================================================
    # (a) V2-P1-14: TracerSwarm.w validation, AMR & AxisymmetricShell seeding
    # ========================================================================
    @testset "(a) TracerSwarm.w validation & geometric measure seeding" begin
        # 5-arg legacy constructor defaults w to ones(np)
        sw_leg = TracerSwarm([0.2, 0.8], [0.5, 0.5], reshape([0.0, 1.0], 1, 2),
                             [(0, 0, 0), (0, 0, 0)], ["c"])
        @test sw_leg.w == [1.0, 1.0]
        @test copy(sw_leg).w == [1.0, 1.0]
        # Non-positive / NaN / wrong-length weights throw ArgumentError
        @test_throws ArgumentError TracerSwarm([0.2], [0.5], reshape([1.0], 1, 1),
                                               [(0, 0, 0)], ["c"],
                                               nothing, nothing, nothing, nothing, [0.0])
        @test_throws ArgumentError TracerSwarm([0.2], [0.5], reshape([1.0], 1, 1),
                                               [(0, 0, 0)], ["c"],
                                               nothing, nothing, nothing, nothing, [NaN])
        @test_throws ArgumentError TracerSwarm([0.2], [0.5], reshape([1.0], 1, 1),
                                               [(0, 0, 0)], ["c"],
                                               nothing, nothing, nothing, nothing, [1.0, 2.0])

        # 2:1 AMR CartesianBox: per-leaf sum(w) == leaf_measure, total == 1.0
        qt_amr = _g331_uniform(2)
        refine!(qt_amr, (2, 1, 1))
        refine!(qt_amr, (2, 2, 1))
        balance!(qt_amr)
        sq_amr = make_semquad(qt_amr, 2)
        sw_amr = init_tracers(sq_amr, (x, y) -> x < 0.5 ? 0.0 : 1.0; per_leaf=16)
        @test isapprox(sum(sw_amr.w), 1.0; atol=1.0e-14)
        for lf in sq_amr.leaves
            w_lf = sum(sw_amr.w[k] for k in eachindex(sw_amr.x) if sw_amr.leaf[k] == lf)
            @test isapprox(w_lf, leaf_measure(sq_amr.geom, sq_amr, lf); rtol=1.0e-13)
        end

        # AxisymmetricShell (full hemisphere with poles): true 2*pi*R sub-cell weights
        g_ax = AxisymmetricShell(1.22, 2.22)
        qt_ax = _g331_uniform(2; cx=1, cy=2)
        sq_ax = make_semquad(qt_ax, 2; geom=g_ax)
        # Smooth function f(phi) = sin(phi)^2: exact 3-D volume mean = 1/3
        # (whereas unweighted 2-D latitude mean is 1/2!)
        sw_ax = init_tracers(sq_ax, (x, y) -> (y / hypot(x, y))^2;
                             per_leaf=16, placement=:regular)
        @test all(v -> isfinite(v) && v > 0.0, sw_ax.w)
        V_exact = (4.0 * pi / 3.0) * (2.22^3 - 1.22^3)
        @test isapprox(sum(sw_ax.w), V_exact; rtol=1.0e-10)
        frac_w = sum(sw_ax.w[k] * sw_ax.C[1, k] for k in eachindex(sw_ax.x)) / sum(sw_ax.w)
        frac_unw = sum(sw_ax.C[1, :]) / length(sw_ax.x)
        @test abs(frac_w - 1.0 / 3.0) < 5.0e-3
        @test abs(frac_unw - 0.5) < 5.0e-3
    end

    # ========================================================================
    # (b) V2-P1-14: Strictly conservative split/merge over 15 dynamic AMR cycles
    # ========================================================================
    @testset "(b) 15-cycle dynamic AMR + vortex advection mass & MG stability" begin
        qt = _g331_uniform(3)
        sq = make_semquad(qt, 2)
        blob_fn(x, y) = hypot(x - 0.5, y - 0.5) < 0.18 ? 1.0 : 0.0
        sw = init_tracers(sq, blob_fn; per_leaf=12, track_chi=true,
                          track_stress=true, chi0=0.0)
        # Assign binary chi and nonzero stress inside the blob
        for k in eachindex(sw.x)
            if sw.C[1, k] > 0.5
                sw.chi[k] = 1.0
                sw.txx[k] = 2.0; sw.tyy[k] = -2.0; sw.txy[k] = 0.5
            end
        end
        w0 = sum(sw.w)
        mC0 = sum(sw.w[k] * sw.C[1, k] for k in eachindex(sw.x))
        mchi0 = sum(sw.w[k] * sw.chi[k] for k in eachindex(sw.x))
        mtxx0 = sum(sw.w[k] * sw.txx[k] for k in eachindex(sw.x))

        # Initial Stokes MG solve (1e4 contrast) before AMR cycling
        ss0 = make_semstokes(qt, 2)
        c0 = project_tracers_to_semquad(sw, ss0.su, qt; field=1, method=:lumped)
        lvs0 = Set(ss0.su.leaves)
        eta_c0 = (x, y) -> 10.0^(4.0 * clamp(QuaST._semquad_eval_at(ss0.su, c0, x, y, lvs0), 0.0, 1.0))
        z2 = (x, y) -> 0.0
        fz = (x, y) -> sinpi(x) * sinpi(y)
        solve_semquad_stokes_var(ss0, qt, eta_c0, z2, fz, z2, z2;
                                 bc=:free, linear=:mg, mg_operator=:matrixfree,
                                 mg_tol=1.0e-8, mg_maxit=150)
        iters0 = LAST_SEMSTOKES_SCHUR_ITERS[]

        # 15 static refine + coarsen cycles (Track C torture test!)
        qt_s = deepcopy(qt)
        sw_s = copy(sw)
        max_m_drift_s = 0.0
        for cyc in 1:15
            # Refine center band
            for lf in collect(qt_s.leaves)
                l, ix, iy = lf
                hx = 1.0 / (1 << l)
                xc = (ix + 0.5) * hx; yc = (iy + 0.5) * hx
                if l < 4 && hypot(xc - 0.5, yc - 0.5) < 0.25
                    refine!(qt_s, lf)
                end
            end
            balance!(qt_s)
            sq_r = make_semquad(qt_s, 2)
            rep_r = control_tracer_population!(sw_s, sq_r; min_per_leaf=8,
                                               max_per_leaf=16, seed=100 + cyc)
            @test rep_r.min_count >= 8 && rep_r.max_count <= 16
            # Coarsen back to uniform L=3
            cands = Set{NTuple{3,Int}}()
            for lf in qt_s.leaves
                lf[1] == 4 && push!(cands, (lf[1] - 1, lf[2] >> 1, lf[3] >> 1))
            end
            for p_lf in cands
                coarsen!(qt_s, p_lf)
            end
            balance!(qt_s)
            sq_c = make_semquad(qt_s, 2)
            rep_c = control_tracer_population!(sw_s, sq_c; min_per_leaf=8,
                                               max_per_leaf=16, seed=200 + cyc)
            @test rep_c.min_count >= 8 && rep_c.max_count <= 16
            mC_cur = sum(sw_s.w[k] * sw_s.C[1, k] for k in eachindex(sw_s.x))
            max_m_drift_s = max(max_m_drift_s, abs(mC_cur - mC0) / mC0)
        end
        @test abs(sum(sw_s.w) - w0) / w0 < 1.0e-12
        @test max_m_drift_s < 1.0e-12
        @test abs(sum(sw_s.w[k] * sw_s.chi[k] for k in eachindex(sw_s.x)) - mchi0) / mchi0 < 1.0e-12
        @test abs(sum(sw_s.w[k] * sw_s.txx[k] for k in eachindex(sw_s.x)) - mtxx0) / mtxx0 < 1.0e-12
        @test all(v -> 0.0 <= v <= 1.0, sw_s.C)

        # Post-15-cycle Stokes MG iteration count must NOT blow up 4x!
        ss_end = make_semstokes(qt_s, 2)
        c_end = project_tracers_to_semquad(sw_s, ss_end.su, qt_s; field=1, method=:lumped)
        lvs_end = Set(ss_end.su.leaves)
        eta_cend = (x, y) -> 10.0^(4.0 * clamp(QuaST._semquad_eval_at(ss_end.su, c_end, x, y, lvs_end), 0.0, 1.0))
        solve_semquad_stokes_var(ss_end, qt_s, eta_cend, z2, fz, z2, z2;
                                 bc=:free, linear=:mg, mg_operator=:matrixfree,
                                 mg_tol=1.0e-8, mg_maxit=150)
        @test LAST_SEMSTOKES_RESIDUAL[] < 1.0e-7
        @test LAST_SEMSTOKES_SCHUR_ITERS[] <= max(iters0 + 15, round(Int, 1.6 * iters0))

        # 15 advecting vortex + dynamic AMR cycles: mass drift < 1e-12 (was 4.25%!)
        qt_a = deepcopy(qt)
        sw_a = copy(sw)
        max_m_drift_a = 0.0
        for cyc in 1:15
            sq_cur = make_semquad(qt_a, 2)
            ux_v = [sinpi(x) * cospi(y) for (x, y) in sq_cur.coords]
            uz_v = [-cospi(x) * sinpi(y) for (x, y) in sq_cur.coords]
            advect_tracers!(sw_a, sq_cur, ux_v, uz_v, 0.02; scheme=:rk2, substeps=2)
            # Toggle refine/coarsen around moving interface
            if isodd(cyc)
                for lf in collect(qt_a.leaves)
                    l, ix, iy = lf
                    hx = 1.0 / (1 << l)
                    xc = (ix + 0.5) * hx; yc = (iy + 0.5) * hx
                    if l < 4 && 0.25 < xc < 0.75 && 0.25 < yc < 0.75
                        refine!(qt_a, lf)
                    end
                end
            else
                cands = Set{NTuple{3,Int}}()
                for lf in qt_a.leaves
                    lf[1] == 4 && push!(cands, (lf[1] - 1, lf[2] >> 1, lf[3] >> 1))
                end
                for p_lf in cands
                    coarsen!(qt_a, p_lf)
                end
            end
            balance!(qt_a)
            sq_nxt = make_semquad(qt_a, 2)
            rep = control_tracer_population!(sw_a, sq_nxt; min_per_leaf=8,
                                             max_per_leaf=16, seed=300 + cyc)
            @test rep.min_count >= 8 && rep.max_count <= 16
            mC_cur = sum(sw_a.w[k] * sw_a.C[1, k] for k in eachindex(sw_a.x))
            max_m_drift_a = max(max_m_drift_a, abs(mC_cur - mC0) / mC0)
        end
        @test abs(sum(sw_a.w) - w0) / w0 < 1.0e-12
        @test max_m_drift_a < 1.0e-12
    end

    # ========================================================================
    # (c) V2-P1-14: Unbiased 2:1 AMR :cell_average / :lumped P2G & weight ratios
    # ========================================================================
    @testset "(c) Unbiased 2:1 AMR P2G & within-leaf weight ratios" begin
        # Coarse x < 0.5 (C = 0), refined 2:1 x > 0.5 (C = 1)
        qt_if = _g331_uniform(2)
        for lf in collect(qt_if.leaves)
            lf[2] >= 2 && refine!(qt_if, lf)
        end
        balance!(qt_if)
        for p_ord in (2, 3, 4)
            sq_if = make_semquad(qt_if, p_ord)
            sw_if = init_tracers(sq_if, (x, y) -> x < 0.5 ? 0.0 : 1.0;
                                 per_leaf=16, placement=:regular)
            cons_if = semquad_constraints(sq_if, qt_if)
            c_ca = project_tracers_to_semquad(sw_if, sq_if, qt_if; field=1,
                                              method=:cell_average)
            c_lu = project_tracers_to_semquad(sw_if, sq_if, qt_if; field=1,
                                              method=:lumped)
            # Master interface nodes at x == 0.5: :cell_average MUST be exact 0.5 (was 0.2593!)
            m_ids = [i for (i, (x, y)) in enumerate(sq_if.coords)
                     if abs(x - 0.5) < 1.0e-12 && !haskey(cons_if, i)]
            @test !isempty(m_ids)
            for gid in m_ids
                @test isapprox(c_ca[gid], 0.5; atol=1.0e-13)
            end
            # :lumped stays near 0.5 and strictly in [0, 1]
            lu_mean = sum(c_lu[m_ids]) / length(m_ids)
            @test abs(lu_mean - 0.5) < 0.05
            @test minimum(c_lu) >= -1.0e-14 && maximum(c_lu) <= 1.0 + 1.0e-14
            # Threaded == serial parity for both methods
            c_ca4 = project_tracers_to_semquad(sw_if, sq_if, qt_if; field=1,
                                               method=:cell_average, nthreads=4)
            c_lu4 = project_tracers_to_semquad(sw_if, sq_if, qt_if; field=1,
                                               method=:lumped, nthreads=4)
            @test maximum(abs, c_ca4 .- c_ca) < 1.0e-14
            @test maximum(abs, c_lu4 .- c_lu) < 1.0e-14
        end

        # Non-uniform within-leaf weight ratio 3:1 -> exact weighted average 0.75
        qt1 = Quadtree(0)
        sq1 = make_semquad(qt1, 2)
        sw_w = TracerSwarm([0.5, 0.5], [0.5, 0.5], reshape([1.0, 0.0], 1, 2),
                           [(0, 0, 0), (0, 0, 0)], ["c"],
                           nothing, nothing, nothing, nothing, [3.0, 1.0])
        lmap = project_tracers_to_leaves(sw_w, sq1; field=1)
        @test isapprox(lmap[(0, 0, 0)], 0.75; atol=1.0e-14)
        @test maximum(abs, project_tracers_to_semquad(sw_w, sq1, qt1; method=:cell_average) .- 0.75) < 1.0e-14
        @test maximum(abs, project_tracers_to_semquad(sw_w, sq1, qt1; method=:lumped) .- 0.75) < 1.0e-14
    end

    # ========================================================================
    # (d) V2-P1-14: HDF5 v2 checkpoint round-trip & legacy compatibility
    # ========================================================================
    @testset "(d) HDF5 v2 tracer_w round-trip & legacy load compatibility" begin
        qt = _g331_uniform(2)
        ss = make_semstokes(qt, 2)
        sq = ss.su
        sw = init_tracers(sq, (x, y) -> x < 0.5 ? 0.0 : 1.0; per_leaf=16)
        # Perturb weights non-uniformly
        for k in eachindex(sw.w)
            sw.w[k] *= (0.5 + k / length(sw.w))
        end
        pr = Params(; Ra=100.0, eta_law=:expT, deta_T=1.0, bc=:free)
        mktempdir() do dir
            p_new = joinpath(dir, "state_w.h5")
            save_semquad_state(p_new, qt, zeros(sq.N), zeros(sq.N),
                               zeros(sq.N), zeros(sq.N), zeros(ss.sp.N);
                               t=0.0, dt=1.0e-3, dt_prev=1.0e-3, step=0,
                               p=sq.p, tracers=sw)
            ld = load_semquad_state(p_new)
            @test ld.format_version == CHECKPOINT_FORMAT_VERSION
            @test ld.tracers.w == sw.w

            # Legacy checkpoint without `tracer_w` dataset loads cleanly with w == ones
            p_leg = joinpath(dir, "state_legacy.h5")
            cp(p_new, p_leg)
            h5open(p_leg, "r+") do f
                delete_object(f, "tracer_w")
            end
            ld_leg = load_semquad_state(p_leg)
            @test ld_leg.tracers.w == ones(length(sw.x))
        end
    end

    # ========================================================================
    # (e) V2-P1-17: High-order Q_3 / Q_4 interior GL compositional buoyancy clamp
    # ========================================================================
    @testset "(e) High-order Q_3/Q_4 interior GL compositional buoyancy clamp" begin
        for p_ord in (3, 4)
            qt = _g331_uniform(2)
            sq = make_semquad(qt, p_ord)
            # Sharp binary step in [0, 1] on GLL nodes -> interior GL Lagrange
            # interpolant overshoots/undershoots [0, 1] by > 10% without clamping!
            c_step = Float64[y < 0.5 ? 1.0 : 0.0 for (x, y) in sq.coords]
            lvs = Set(sq.leaves)
            fd = QuaST.make_fedata(p_ord, p_ord - 1)
            raw_min = Inf; raw_max = -Inf
            for lf in sq.leaves
                hx = QuaST.leaf_hx(sq, lf[1]); hy = QuaST.leaf_hy(sq, lf[1])
                x0 = lf[2] * hx; y0 = lf[3] * hy
                for qy in 1:fd.nq, qx in 1:fd.nq
                    xq = x0 + 0.5 * (fd.gl_x[qx] + 1.0) * hx
                    yq = y0 + 0.5 * (fd.gl_x[qy] + 1.0) * hy
                    cv = QuaST._semquad_eval_at(sq, c_step, xq, yq, lvs)
                    raw_min = min(raw_min, cv); raw_max = max(raw_max, cv)
                end
            end
            # Confirm the test genuinely exhibits high-order GL overshoot/undershoot!
            @test raw_min < -0.02 || raw_max > 1.02

            # Run 1-step driver with pure compositional buoyancy (Ra=100, comp_B=1, th=0)
            # on both Picard and Newton and verify exact parity & bounded GL buoyancy
            sw_s = init_tracers(sq, (x, y) -> y < 0.5 ? 1.0 : 0.0; per_leaf=16,
                                placement=:regular)
            pr_cb = Params(; Ra=100.0, eta_law=:expT, deta_T=1.0, bc=:free,
                           comp_B=1.0)
            r_pic1 = run_semquad_simulation(deepcopy(qt), pr_cb, zeros(sq.N);
                                            p=p_ord, maxsteps=1, tstop=1.0e-3,
                                            dt0=1.0e-3, dtmax=1.0e-3, cfl=0.0,
                                            linear=:direct, tracers=copy(sw_s),
                                            tracer_projection=:lumped,
                                            pic_mode=:picard, maxpic=1, verbose=false)
            r_pic = run_semquad_simulation(deepcopy(qt), pr_cb, zeros(sq.N);
                                           p=p_ord, maxsteps=1, tstop=1.0e-3,
                                           dt0=1.0e-3, dtmax=1.0e-3, cfl=0.0,
                                           linear=:direct, tracers=copy(sw_s),
                                           tracer_projection=:lumped,
                                           pic_mode=:picard, maxpic=20,
                                           pic_tol=1.0e-12, verbose=false)
            r_new = run_semquad_simulation(deepcopy(qt), pr_cb, zeros(sq.N);
                                           p=p_ord, maxsteps=1, tstop=1.0e-3,
                                           dt0=1.0e-3, dtmax=1.0e-3, cfl=0.0,
                                           linear=:direct, tracers=copy(sw_s),
                                           tracer_projection=:lumped,
                                           pic_mode=:newton, pic_tol=1.0e-12,
                                           verbose=false)
            @test all(isfinite, r_pic.uz) && all(isfinite, r_new.uz)
            @test norm(r_new.uz .- r_pic.uz) / max(norm(r_pic.uz), 1.0e-30) < 1.0e-10
            # Verify clamped buoyancy equals exact clamped load (not raw overshooting load!)
            c_proj = project_tracers_to_semquad(sw_s, sq, qt; field=1, method=:lumped)
            ss_c = make_semstokes(qt, p_ord)
            z2 = (x, y) -> 0.0
            fz_clamped = (x, y) -> -pr_cb.Ra * clamp(QuaST._semquad_eval_at(sq, c_proj, x, y, lvs), 0.0, 1.0)
            u_cl, _ = solve_semquad_stokes_var(ss_c, qt, (x, y) -> 1.0, z2, fz_clamped, z2, z2;
                                               bc=:free, linear=:direct)
            @test norm(r_pic1.uz .- u_cl[(sq.N + 1):end]) / max(norm(u_cl), 1.0e-30) < 1.0e-12
        end
    end
end
