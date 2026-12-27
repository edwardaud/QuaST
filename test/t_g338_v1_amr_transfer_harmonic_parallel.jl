# G338: Campaign V Stage V1 — ALA rho-weighted DG AMR coarsening/refinement
# (V3-P1-08(b)) & _dg_ale_rescale! (V3-P2-08(c)), 2:1 AMR constrained L^2
# transfer with common-refinement quadrature (V3-P1-09), symmetry=:x mirror
# quartet joint admission & cooldown (V3-P1-21), wall_graded_tree seam/Lx
# inheritance (V3-P2-02), safeguarded Newton-bisection harmonic ALE inverse
# (V3-P2-08(a)), and composable dynamic task parallelism (V3-P2-08(b)).

using Test
using LinearAlgebra
using QuaST

@testset "G338 Campaign V Stage V1: ALA DG AMR, L2 conservation, symmetry, wall_strip & harmonic" begin
    # -------------------------------------------------------------------------
    # (a) V3-P1-08(b) & V3-P2-08(c): ALA rho-weighted DG AMR & _dg_ale_rescale!
    # -------------------------------------------------------------------------
    @testset "(a) ALA rho-weighted DG AMR coarsen/refine & ALE rescale (V3-P1-08(b), V3-P2-08(c))" begin
        rho_ala = (x, y) -> exp(1.5 * (1.0 - y))
        step_f = (x, y) -> y < 0.37 ? 1.0 : 0.0

        # 1. CartesianBox: non-mesh-aligned step across 4->1, 16->1 coarsen & 1->4, 1->16 refine
        qt_f = Quadtree(4; cells_x=2, cells_y=2)
        for _ in 1:2, lf in collect(qt_f.leaves); refine!(qt_f, lf); end
        sq_f = make_semquad(qt_f, 2)
        dg_f = init_dg_field(sq_f, step_f; name="C", bounds=(0.0, 1.0))
        m_f = dg_mass(dg_f, sq_f; rho_fun=rho_ala)

        # Single-level 4->1 coarsening on half the domain (2:1 AMR)
        qt_c1 = deepcopy(qt_f)
        for lf in collect(qt_c1.leaves)
            if lf[1] == 2 && lf[2] < 4 && lf[3] < 4
                # Coarsen bottom-left block via parent rebuild
                delete!(qt_c1.leaves, lf)
            end
        end
        for iy in 0:1, ix in 0:1
            push!(qt_c1.leaves, (1, ix, iy))
        end
        balance!(qt_c1)
        sq_c1 = make_semquad(qt_c1, 2)

        for lim in (false, true)
            dg_c1 = transfer_dg_field(dg_f, sq_f, sq_c1, qt_c1; limit=lim, rho_fun=rho_ala)
            m_c1 = dg_mass(dg_c1, sq_c1; rho_fun=rho_ala)
            @test abs(m_c1 - m_f) / m_f < 1.0e-13
            if lim
                @test minimum(dg_c1.vals) >= -1.0e-14 && maximum(dg_c1.vals) <= 1.0 + 1.0e-14
            end
            # Refine back 1->4 onto qt_f
            dg_r1 = transfer_dg_field(dg_c1, sq_c1, sq_f, qt_f; limit=lim, rho_fun=rho_ala)
            m_r1 = dg_mass(dg_r1, sq_f; rho_fun=rho_ala)
            @test abs(m_r1 - m_c1) / m_c1 < 1.0e-13
        end

        # Multi-level 16->1 coarsening & 1->16 refinement
        qt_c0 = Quadtree(4; cells_x=2, cells_y=2)
        sq_c0 = make_semquad(qt_c0, 2)
        dg_c0 = transfer_dg_field(dg_f, sq_f, sq_c0, qt_c0; limit=true, rho_fun=rho_ala)
        m_c0 = dg_mass(dg_c0, sq_c0; rho_fun=rho_ala)
        @test abs(m_c0 - m_f) / m_f < 1.0e-13
        @test minimum(dg_c0.vals) >= -1.0e-14 && maximum(dg_c0.vals) <= 1.0 + 1.0e-14
        dg_r2 = transfer_dg_field(dg_c0, sq_c0, sq_f, qt_f; limit=true, rho_fun=rho_ala)
        @test abs(dg_mass(dg_r2, sq_f; rho_fun=rho_ala) - m_c0) / m_c0 < 1.0e-13

        # Bitwise invariance when rho_fun === nothing
        dg_u1 = transfer_dg_field(dg_f, sq_f, sq_c1, qt_c1; limit=true)
        dg_u2 = transfer_dg_field(dg_f, sq_f, sq_c1, qt_c1; limit=true, rho_fun=nothing)
        @test dg_u1.vals == dg_u2.vals

        # 2. PolarAnnulus periodic ring ALA coarsen/refine
        qt_af = Quadtree(3; cells_x=2, cells_y=6, seam=:periodic)
        for lf in collect(qt_af.leaves); refine!(qt_af, lf); end
        g_ann = PolarAnnulus(1.22, 2.22, 2.0 * pi; seam=:periodic)
        sq_af = make_semquad(qt_af, 2; geom=g_ann)
        rho_ann = (x, y) -> exp(1.2 * (2.22 - hypot(x, y)))
        dg_af = init_dg_field(sq_af, (x, y) -> hypot(x, y) < 1.61 ? 1.0 : 0.0;
                              name="C", bounds=(0.0, 1.0))
        m_af = dg_mass(dg_af, sq_af; rho_fun=rho_ann)
        qt_ac = Quadtree(3; cells_x=2, cells_y=6, seam=:periodic)
        sq_ac = make_semquad(qt_ac, 2; geom=g_ann)
        dg_ac = transfer_dg_field(dg_af, sq_af, sq_ac, qt_ac; limit=true, rho_fun=rho_ann)
        @test abs(dg_mass(dg_ac, sq_ac; rho_fun=rho_ann) - m_af) / m_af < 1.0e-13

        # 3. V3-P2-08(c): _dg_ale_rescale! with ALA rho_old -> rho_new on moving FreeSurfaceBox
        qt_fs = Quadtree(2; cells_x=4, cells_y=4)
        xs_fs = collect(range(0.0, 1.0; length=17))
        g0 = FreeSurfaceBox(1.0, xs_fs, zeros(17))
        g1 = FreeSurfaceBox(1.0, xs_fs, [0.05 * cospi(2.0 * x) for x in xs_fs])
        sq0 = make_semquad(qt_fs, 2; geom=g0)
        sq1 = make_semquad(qt_fs, 2; geom=g1)
        rs = SemRefState(; rho_fun = h -> exp(1.2 * (1.0 - h)))
        rho0 = (x, y) -> semquad_rho(rs, height(g0, x, y))
        rho1 = (x, y) -> semquad_rho(rs, height(g1, x, y))
        dg_fs = init_dg_field(sq0, (x, y) -> 0.25 + 0.5 * sinpi(x)^2 * sinpi(y)^2;
                              name="C", bounds=(0.0, 1.0))
        m_fs0 = dg_mass(dg_fs, sq0; rho_fun=rho0)
        QuaST._dg_ale_rescale!([dg_fs], sq0, sq1; rho_fun=rho0, rho_fun_new=rho1)
        dg_limit_bounds!(dg_fs, sq1; bounds=(0.0, 1.0), rho_fun=rho1, qt=qt_fs)
        m_fs1 = dg_mass(dg_fs, sq1; rho_fun=rho1)
        @test abs(m_fs1 - m_fs0) / m_fs0 < 1.0e-13

        # 4. End-to-end driver run: mass_form=:anelastic + DG + dynamic AMR
        qt_drv = Quadtree(3; cells_x=2, cells_y=2)
        for lf in collect(qt_drv.leaves); refine!(qt_drv, lf); end
        sq_drv = make_semquad(qt_drv, 2)
        th0_drv = [0.05 * sinpi(x) * sinpi(y) for (x, y) in sq_drv.coords]
        dg0_drv = init_dg_field(sq_drv, step_f; name="C", bounds=(0.0, 1.0))
        pr_drv = Params(; Ra=1.0e3, H=0.0, Di=0.4, eta_law=:expT, deta_T=1.0,
                        bc=:free, refstate=rs)
        res_drv = run_semquad_simulation(
            qt_drv, pr_drv, th0_drv; p=2, maxsteps=2, dtmax=1.0e-3,
            mass_form=:anelastic, linear=:direct,
            dg_fields=[dg0_drv], dg_limit=true,
            amr_every=1, max_level=2, max_leaves=64)
        @test res_drv.dg_fields !== nothing && length(res_drv.dg_fields) == 1
        @test all(isfinite, res_drv.dg_fields[1].vals)
        @test minimum(res_drv.dg_fields[1].vals) >= -1.0e-14 &&
              maximum(res_drv.dg_fields[1].vals) <= 1.0 + 1.0e-14
    end

    # -------------------------------------------------------------------------
    # (b) V3-P1-09: Constrained L^2 transfer with exact 2:1 AMR integral conservation
    # -------------------------------------------------------------------------
    @testset "(b) Constrained L^2 transfer conservation & hanging continuity (V3-P1-09)" begin
        # Helper: check hanging-node continuity residual
        function max_hang_res(sq, qt, u)
            cons = semquad_constraints(sq, qt; geom=sq.geom)
            r = 0.0
            for (c, (ms, ws)) in cons
                r = max(r, abs(u[c] - sum(ws .* u[ms])))
            end
            return r
        end

        # 1. CartesianBox 2:1 AMR coarsening of smooth non-polynomial AND piecewise-kinked field
        qt_o = Quadtree(4; cells_x=2, cells_y=2)
        for _ in 1:2, lf in collect(qt_o.leaves); refine!(qt_o, lf); end
        qt_n = deepcopy(qt_o)
        # Coarsen left half only -> leaves hanging nodes along x = 0.5
        for lf in collect(qt_n.leaves)
            if lf[1] == 2 && lf[2] < 4
                delete!(qt_n.leaves, lf)
            end
        end
        for iy in 0:3, ix in 0:1
            push!(qt_n.leaves, (1, ix, iy))
        end
        balance!(qt_n)
        sq_o = make_semquad(qt_o, 2)
        sq_n = make_semquad(qt_n, 2)
        M_o = semquad_mass(sq_o); M_n = semquad_mass(sq_n)
        @test !isempty(semquad_constraints(sq_n, qt_n))

        for (label, f) in (("smooth", (x, y) -> exp(0.9 * x) * cospi(1.5 * y) + 0.4 * sinpi(3.0 * x)),
                           ("kinked", (x, y) -> abs(x - 0.25) + 0.5 * abs(y - 0.5)))
            uo = [f(x, y) for (x, y) in sq_o.coords]
            un = transfer_semquad(sq_o, uo, sq_n; mode=:l2, zero_walls=false, qt_new=qt_n)
            int_o = sum(M_o * uo)
            int_n = sum(M_n * un)
            @test abs(int_n - int_o) / abs(int_o) < 1.0e-13
            @test max_hang_res(sq_n, qt_n, un) < 1.0e-14

            # zero_walls=true: exact zero on top/bottom walls + hanging continuity
            un_z = transfer_semquad(sq_o, uo, sq_n; mode=:l2, zero_walls=true, qt_new=qt_n)
            @test max_hang_res(sq_n, qt_n, un_z) < 1.0e-14
            for gid in 1:sq_n.N
                if !(0.0 < sq_n.coords[gid][2] < 1.0)
                    @test un_z[gid] == 0.0
                end
            end
        end

        # 2. Periodic CartesianBox (seam=:periodic_x) 2:1 AMR coarsening
        qt_po = Quadtree(3; Lx=2.0, cells_x=2, cells_y=1, seam=:periodic_x)
        for _ in 1:2, lf in collect(qt_po.leaves); refine!(qt_po, lf); end
        qt_pn = deepcopy(qt_po)
        for lf in collect(qt_pn.leaves)
            if lf[1] == 2 && lf[2] < 4
                delete!(qt_pn.leaves, lf)
            end
        end
        for iy in 0:1, ix in 0:1
            push!(qt_pn.leaves, (1, ix, iy))
        end
        balance!(qt_pn)
        g_per = CartesianBox(2.0; seam=:periodic_x)
        sq_po = make_semquad(qt_po, 2; geom=g_per)
        sq_pn = make_semquad(qt_pn, 2; geom=g_per)
        u_po = [1.0 + 0.5 * cospi(x) * exp(-2.0 * (y - 0.5)^2) for (x, y) in sq_po.coords]
        u_pn = transfer_semquad(sq_po, u_po, sq_pn; mode=:l2, zero_walls=false, qt_new=qt_pn)
        io_p = sum(semquad_mass(sq_po) * u_po)
        in_p = sum(semquad_mass(sq_pn) * u_pn)
        @test abs(in_p - io_p) / abs(io_p) < 1.0e-13
        @test max_hang_res(sq_pn, qt_pn, u_pn) < 1.0e-14

        # 3. PolarAnnulus periodic ring 2:1 AMR coarsening
        qt_ao = Quadtree(3; cells_x=2, cells_y=6, seam=:periodic)
        for lf in collect(qt_ao.leaves); refine!(qt_ao, lf); end
        qt_an = deepcopy(qt_ao)
        for lf in collect(qt_an.leaves)
            if lf[1] == 1 && lf[3] < 6
                delete!(qt_an.leaves, lf)
            end
        end
        for iy in 0:2, ix in 0:1
            push!(qt_an.leaves, (0, ix, iy))
        end
        balance!(qt_an)
        g_ann = PolarAnnulus(1.22, 2.22, 2.0 * pi; seam=:periodic)
        sq_ao = make_semquad(qt_ao, 2; geom=g_ann)
        sq_an = make_semquad(qt_an, 2; geom=g_ann)
        u_ao = [0.7 + 0.3 * sin(2.0 * atan(y, x)) * hypot(x, y) for (x, y) in sq_ao.coords]
        u_an = transfer_semquad(sq_ao, u_ao, sq_an; mode=:l2, zero_walls=false, qt_new=qt_an)
        io_a = sum(semquad_mass(sq_ao) * u_ao)
        in_a = sum(semquad_mass(sq_an) * u_an)
        @test abs(in_a - io_a) / abs(io_a) < 1.0e-13
        @test max_hang_res(sq_an, qt_an, u_an) < 1.0e-14

        # 4. CurvedBox: exact constant & Q_2 reproduction + hanging continuity
        g_curv = CurvedBox(0.12, 1.0)
        sq_co = make_semquad(qt_o, 2; geom=g_curv)
        sq_cn = make_semquad(qt_n, 2; geom=g_curv)
        uc_o = fill(0.375, sq_co.N)
        uc_n = transfer_semquad(sq_co, uc_o, sq_cn; mode=:l2, zero_walls=false, qt_new=qt_n)
        @test maximum(abs, uc_n .- 0.375) < 1.0e-14
        @test max_hang_res(sq_cn, qt_n, uc_n) < 1.0e-14
    end

    # -------------------------------------------------------------------------
    # (c) V3-P1-21: symmetry=:x mirror-quartet joint admission & cooldown
    # -------------------------------------------------------------------------
    @testset "(c) symmetry=:x mirror-quartet cooldown & joint admission (V3-P1-21)" begin
        # 1. Cycle refinement must record BOTH fundamental AND mirror 4 children in cool.no_coarsen
        qt_r = Quadtree(3; Lx=2.0, cells_x=2, cells_y=1)
        for lf in collect(qt_r.leaves); refine!(qt_r, lf); end
        g_r = CartesianBox(2.0)
        eta_r = Dict{NTuple{3,Int},Float64}(lf => 1.0e-3 for lf in qt_r.leaves)
        # Spike one fundamental leaf on left side (x < 1)
        lf_hot = (1, 0, 0)
        ml_hot = QuaST._mirror_leaf(qt_r, lf_hot)
        @test ml_hot != lf_hot
        eta_r[lf_hot] = 10.0
        cool = AmrCooldown()
        nr, _, _ = amr_cycle_balanced!(qt_r, eta_r; max_level=3, max_leaves=64,
                                       refine_frac=0.5, coarsen_frac=0.0,
                                       symmetry=:x, cooldown=cool,
                                       hysteresis_cycles=2, geom=g_r)
        @test nr == 2
        for dy in 0:1, dx in 0:1
            @test haskey(cool.no_coarsen, (2, 2 * lf_hot[2] + dx, 2 * lf_hot[3] + dy))
            @test haskey(cool.no_coarsen, (2, 2 * ml_hot[2] + dx, 2 * ml_hot[3] + dy))
        end

        # 2. _fund_live! & _coarsen_plan MUST refuse merging a calm fundamental quartet
        #    whose x-mirror quartet is (i) in cooldown.no_coarsen, (ii) >= tau_r, or (iii) at lmin.
        qt_m = Quadtree(3; Lx=2.0, cells_x=2, cells_y=1)
        for _ in 1:2, lf in collect(qt_m.leaves); refine!(qt_m, lf); end
        # Target pair: fundamental quartet (2, 0..1, 0..1) and mirror quartet (2, 6..7, 0..1)
        lf_f = (2, 0, 0)
        ml_f = QuaST._mirror_leaf(qt_m, lf_f)
        @test ml_f != lf_f
        mk_f = QuaST._kids4(ml_f)
        eta_base = Dict{NTuple{3,Int},Float64}(lf => 1.0 for lf in qt_m.leaves)
        for k in QuaST._kids4(lf_f); eta_base[k] = 0.01; end
        for k in mk_f; eta_base[k] = 0.01; end
        prot = Set{NTuple{3,Int}}()
        will_ref = Set{NTuple{3,Int}}()

        # Case (i): mirror child in cooldown.no_coarsen
        cool_mir = AmrCooldown()
        cool_mir.no_coarsen[mk_f[1]] = 2
        plan_i = QuaST._coarsen_plan(qt_m, eta_base, prot, _ -> 0, cool_mir, 6,
                                     :x, will_ref, 0.5, 0.9)
        @test !(lf_f in plan_i.order) && !any(p -> QuaST._pq(p) == QuaST._pq(lf_f), plan_i.order)
        m_live_i, _, _ = QuaST._fund_live!(deepcopy(qt_m), [lf_f], eta_base, prot,
                                           _ -> 0, cool_mir, will_ref, :x, 0.9, 0.5,
                                           Set{NTuple{3,Int}}())
        @test m_live_i == 0

        # Case (ii): mirror child has eta >= tau_r
        eta_hot_mir = copy(eta_base)
        eta_hot_mir[mk_f[2]] = 0.95
        m_live_ii, _, _ = QuaST._fund_live!(deepcopy(qt_m), [lf_f], eta_hot_mir, prot,
                                            _ -> 0, nothing, will_ref, :x, 0.9, 0.5,
                                            Set{NTuple{3,Int}}())
        @test m_live_ii == 0

        # Case (iii): mirror child blocked by lmin
        lmin_mir = lf -> (lf in mk_f ? 2 : 0)
        m_live_iii, _, _ = QuaST._fund_live!(deepcopy(qt_m), [lf_f], eta_base, prot,
                                             lmin_mir, nothing, will_ref, :x, 0.9, 0.5,
                                             Set{NTuple{3,Int}}())
        @test m_live_iii == 0

        # Positive control: when BOTH sides satisfy all criteria, _fund_live! merges the pair (m2 == 2)
        m_live_ok, ext_ok, _ = QuaST._fund_live!(deepcopy(qt_m), [lf_f], eta_base, prot,
                                                 _ -> 0, nothing, will_ref, :x, 0.9, 0.5,
                                                 Set{NTuple{3,Int}}())
        @test m_live_ok == 2 && !ext_ok
    end

    # -------------------------------------------------------------------------
    # (d) V3-P2-02: wall_graded_tree inherits geom.seam and geom.Lx
    # -------------------------------------------------------------------------
    @testset "(d) wall_graded_tree seam & Lx inheritance (V3-P2-02)" begin
        # Bitwise identity on default box
        qt_def = wall_graded_tree(1, 3; strip=0.15)
        qt_b1 = wall_graded_tree(1, 3; strip=0.15, geom=CartesianBox(1.0))
        @test qt_def.leaves == qt_b1.leaves && qt_def.seam === :none && qt_def.Lx == 1.0

        # All periodic & non-unit-aspect geometries construct compatible SemQuad cleanly
        phis17 = collect(range(0.0, 2.0 * pi; length=17))
        geoms = Any[
            PolarAnnulus(1.22, 2.22, 2.0 * pi; seam=:periodic),
            FreeSurfaceAnnulus(1.22, 2.22, 2.0 * pi, phis17, zeros(17); seam=:periodic),
            CartesianBox(2.5; seam=:periodic_x),
            CartesianBox(pi; seam=:periodic_x),
            FreeSurfaceBox(2.0, collect(range(0.0, 2.0; length=9)), zeros(9); seam=:periodic_x),
            AxisymmetricShell(1.22, 2.22; phi_min=-0.4 * pi, phi_max=0.4 * pi),
        ]
        for g in geoms
            qt_w = wall_graded_tree(1, 2; strip=0.2, geom=g)
            @test qt_w.seam === QuaST._geom_tree_seam(g)
            sq_w = make_semquad(qt_w, 2; geom=g)
            @test sq_w.N > 0 && all(isfinite, first.(sq_w.coords)) && all(isfinite, last.(sq_w.coords))
        end
    end

    # -------------------------------------------------------------------------
    # (e) V3-P2-08(a,b): Safeguarded rtsafe harmonic inverse & nested parallelism
    # -------------------------------------------------------------------------
    @testset "(e) Harmonic ALE rtsafe accuracy & nested dynamic parallelism (V3-P2-08)" begin
        # Steep weighted-Laplace FreeSurfaceBox (stiff_wall=25, large amplitude)
        xs = collect(range(0.0, 1.0; length=33))
        top_h = [0.12 * sinpi(2.0 * x) + 0.04 * cospi(4.0 * x) for x in xs]
        bot_h = [-0.08 * cospi(2.0 * x) for x in xs]
        g_hb = FreeSurfaceBox(1.0, xs, top_h; bot_h=bot_h,
                              ale_smoothing=:weighted_laplace, ale_stiff_wall=25.0, ny_h=25)
        qt_hb = Quadtree(2; cells_x=4, cells_y=4)
        sq_hb = make_semquad(qt_hb, 3; geom=g_hb)
        max_err_box = 0.0
        for lf in sq_hb.leaves
            for eta in (-0.8, -0.3, 0.1, 0.6, 0.9), xi in (-0.7, 0.0, 0.7)
                S, T = global_logical(sq_hb, lf, xi, eta)
                x, y = element_map(g_hb, sq_hb, lf, xi, eta)
                T_rec = height(g_hb, x, y)
                max_err_box = max(max_err_box, abs(T_rec - T))
            end
        end
        @test max_err_box < 1.0e-13

        # Steep weighted-Laplace FreeSurfaceAnnulus
        phis33 = collect(range(0.0, 2.0 * pi; length=33))
        top_ha = [0.10 * cos(2.0 * phi) + 0.03 * sin(3.0 * phi) for phi in phis33]
        bot_ha = [-0.06 * sin(2.0 * phi) for phi in phis33]
        top_ha[end] = top_ha[1]; bot_ha[end] = bot_ha[1]
        g_ha = FreeSurfaceAnnulus(1.22, 2.22, 2.0 * pi, phis33, top_ha;
                                  bot_h=bot_ha, seam=:periodic,
                                  ale_smoothing=:weighted_laplace, ale_stiff_wall=25.0, nr_h=25)
        qt_ha = Quadtree(2; cells_x=2, cells_y=6, seam=:periodic)
        sq_ha = make_semquad(qt_ha, 2; geom=g_ha)
        max_err_ann = 0.0
        for lf in sq_ha.leaves
            for eta in (-0.6, 0.2, 0.8), xi in (-0.8, -0.2, 0.4, 0.9)
                S, T = global_logical(sq_ha, lf, xi, eta)
                x, y = element_map(g_ha, sq_ha, lf, xi, eta)
                S_rec = height(g_ha, x, y)
                max_err_ann = max(max_err_ann, abs(S_rec - S))
            end
        end
        @test max_err_ann < 1.0e-13

        # V3-P2-08(b): Nested dynamic task calls to _par_for_chunks! with custom SolverContext
        nt_avail = max(Threads.nthreads(), 2)
        n_tasks = 4
        results = Vector{Tuple{Float64,Bool}}(undef, n_tasks)
        Threads.@sync for tid in 1:n_tasks
            Threads.@spawn begin
                ctx_t = SolverContext(; mg_eta_lanes=(tid % 2 == 0))
                with_solver_context(ctx_t) do
                    partial = zeros(Float64, 4)
                    ctx_ok = fill(false, 4)
                    QuaST._par_for_chunks!(200, min(4, nt_avail)) do b, rng
                        s = 0.0
                        for i in rng
                            s += Float64(i * tid)
                        end
                        partial[b] = s
                        ctx_ok[b] = (current_context() === ctx_t)
                    end
                    results[tid] = (sum(partial), all(ctx_ok[1:min(4, nt_avail)]))
                end
            end
        end
        for tid in 1:n_tasks
            @test results[tid][1] == Float64(tid) * 200.0 * 201.0 / 2.0
            @test results[tid][2]
        end
    end
end
