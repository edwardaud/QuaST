# G337: Campaign U Stage U3 — Checkpoints, restart guard, TOML cards, safe
# math expressions, postprocess final VTU, unified CLI export & eta_ref report.
#
# Verifies every Stage U3 closure from docs/dev/orthogonal_depth_audit_v3.md:
#   (a) V3-P0-09: Deformed FreeSurfaceBox restart (top_h = +1/3 so interior node
#                 lies at physical y = 1.0) checks theta0 on height(cur_geom_init)
#   (b) V3-P0-13: Eulerian melt_depletion / melt_depletion_prev HDF5 persistence
#                 and exact round-trip restoration on restart
#   (c) V3-P1-17: _restart_guard catches two_phase ON->OFF, PhaseTransition.latent,
#                 MaterialModel viscosity, melting_scales, and legacy missing "pressure"
#                 with live pressure=:discontinuous
#   (d) V3-P0-10, V3-P0-11, V3-P1-18:
#                 run_toml_card works with grain_d0_expr & comp_ev_exprs, rejects
#                 removed [amr] amr_policy, respects [driver] pressure="discontinuous",
#                 promotes integer literals to Float64 on float driver keys, parses
#                 FreeSurfaceBox/Annulus bot_h without top_h, unlocks dual-FS TOML,
#                 and PostprocessConfig(vtu_every=0, write_final=true) writes final.vtu
#   (e) V3-P1-19 & V3-P2-06:
#                 parse_math_expr chained comparisons ("0.2 < x < 0.8"), NaN falsy
#                 semantics, sqrt(-1e-16) == 0.0, unary chain depth limit guard
#   (f) V3-P0-12, V3-P1-20, V3-P2-03:
#                 scripts/quast.jl export handles ev > 0 (cell_fields), reconstructs
#                 closed PolarAnnulus & 2x1 p=2 SemDGP from checkpoint config without
#                 --card, refuses .xdmf overwriting source .h5; _eta_ref_message prints
#                 st.interior * eta0 (no double division by eta_ref)

using Test
using LinearAlgebra
using Printf
using HDF5
using QuaST

@testset "G337 Campaign U Stage U3: restart, checkpoints, TOML, expr, CLI & eta_ref" begin

    # -------------------------------------------------------------------------
    # (a) V3-P0-09: Deformed FreeSurfaceBox restart (positive topography y=1 inside)
    # -------------------------------------------------------------------------
    @testset "(a) V3-P0-09 Deformed FreeSurfaceBox restart wall check" begin
        qt = Quadtree(2; cells_x=2, cells_y=2)
        xs = collect(range(0.0, 1.0; length=9))
        # top_h = +1/3 => H = 4/3, so interior node at h = 0.75 sits at physical y = 1.0!
        g_def = FreeSurfaceBox(1.0, xs, fill(1.0 / 3.0, 9))
        g_flat = FreeSurfaceBox(1.0, xs, zeros(9))
        pr = Params(Ra=1.0e3, H=0.0, eta_law=:const,
                    wall_bc=(:free, :free, :free, :open))
        sq_def = make_semquad(qt, 2; geom=g_def)
        th0_def = [0.1 * sinpi(height(g_def, x, y)) * cospi(x) for (x, y) in sq_def.coords]
        # Verify at least one interior node sits right at physical y = 1.0 with |theta0| > 1e-2
        @test any(i -> abs(sq_def.coords[i][2] - 1.0) < 1.0e-12 && abs(th0_def[i]) > 1.0e-2,
                  1:sq_def.N)

        mktempdir() do dir
            ck = joinpath(dir, "fs_def.h5")
            r1 = run_semquad_simulation(deepcopy(qt), pr, copy(th0_def);
                                        geom=g_def, p=2, tstop=0.02, dt0=0.01, maxsteps=1,
                                        fs_top=true, fs_gamma_top=1.0e3,
                                        linear=:direct, checkpoint_path=ck,
                                        checkpoint_every=1, verbose=false)
            @test isfile(ck) && r1.steps == 1
            # Resume passing flat FreeSurfaceBox as `geom` entry (must load deformed geom
            # from checkpoint and check wall theta0 on height(cur_geom_init), NOT y == 1.0!)
            r2 = run_semquad_simulation(deepcopy(qt), pr, zeros(sq_def.N);
                                        geom=g_flat, p=2, tstop=0.04, dt0=0.01, maxsteps=2,
                                        fs_top=true, fs_gamma_top=1.0e3,
                                        linear=:direct, restart_from=ck, verbose=false)
            @test r2.steps == 2 && all(isfinite, r2.theta)
        end
    end

    # -------------------------------------------------------------------------
    # (b) V3-P0-13: Eulerian melt_depletion HDF5 persistence & restart round-trip
    # -------------------------------------------------------------------------
    @testset "(b) V3-P0-13 melt_depletion HDF5 checkpoint persistence" begin
        qt = Quadtree(2; cells_x=2, cells_y=2)
        ss = make_semstokes(qt, 2)
        sq = ss.su
        N = sq.N
        dep = [0.05 + 0.15 * x * y for (x, y) in sq.coords]
        dep_prev = 0.8 .* dep
        phi = fill(0.01, N)   # intentionally different from dep!
        mktempdir() do dir
            ck = joinpath(dir, "melt_dep.h5")
            save_semquad_state(ck, qt, zeros(N), zeros(N), zeros(N), zeros(N),
                               zeros(ss.sp.N); t=0.01, dt=1.0e-3, dt_prev=1.0e-3,
                               step=1, p=2, porosity=phi, porosity_prev=phi,
                               melt_depletion=dep, melt_depletion_prev=dep_prev)
            st = load_semquad_state(ck)
            @test st.melt_depletion !== nothing && st.melt_depletion == dep
            @test st.melt_depletion_prev !== nothing && st.melt_depletion_prev == dep_prev
            # Also verify driver saves melt_depletion when KatzMeltingModel + TwoPhaseModel active
            sc = MantleScales(D=2.89e6, dT=2500.0, T_surf=300.0)
            pr_m = Params(Ra=1.0e3, H=0.0, eta_law=:const, bc=:free, deviatoric=true)
            tp = TwoPhaseModel(mode=:split, k0=1.0e-2, eta_f=1.0e-2, eta_s=1.0)
            km = KatzMeltingModel()
            ck2 = joinpath(dir, "melt_driver.h5")
            r_m = run_semquad_simulation(deepcopy(qt), pr_m,
                                         [0.1 * sinpi(y) for (x, y) in sq.coords];
                                         p=2, tstop=2.0e-3, dt0=1.0e-3, maxsteps=2,
                                         linear=:direct, two_phase=tp,
                                         porosity0=fill(0.02, N),
                                         melting_model=km, melting_scales=sc,
                                         checkpoint_path=ck2, checkpoint_every=1,
                                         verbose=false)
            @test isfile(ck2)
            h5open(ck2, "r") do f
                @test haskey(f, "melt_depletion")
                @test haskey(f, "melt_depletion_prev")
            end
            st2 = load_semquad_state(ck2)
            @test st2.melt_depletion !== nothing && length(st2.melt_depletion) == N
        end
    end

    # -------------------------------------------------------------------------
    # (c) V3-P1-17: _restart_guard catches two_phase, PhaseTransition.latent,
    #               MaterialModel, melting_scales & legacy pressure=:discontinuous
    # -------------------------------------------------------------------------
    @testset "(c) V3-P1-17 _restart_guard symmetry & physics coverage" begin
        qt = Quadtree(2; cells_x=2, cells_y=2)
        ss = make_semstokes(qt, 2)
        sq = ss.su
        N = sq.N
        th0 = [0.05 * sinpi(x) * sinpi(y) for (x, y) in sq.coords]

        mktempdir() do dir
            # 1) two_phase ON -> OFF refused under restart_physics=:refuse
            pr_tp = Params(Ra=1.0e3, H=0.0, eta_law=:const, bc=:free, deviatoric=true)
            tp = TwoPhaseModel(mode=:split, k0=1.0e-2, eta_f=1.0e-2, eta_s=1.0)
            ck_tp = joinpath(dir, "tp_on.h5")
            run_semquad_simulation(deepcopy(qt), pr_tp, copy(th0);
                                   p=2, tstop=1.0e-3, dt0=1.0e-3, maxsteps=1,
                                   linear=:direct, two_phase=tp, porosity0=fill(0.02, N),
                                   checkpoint_path=ck_tp, checkpoint_every=1, verbose=false)
            @test_throws ArgumentError run_semquad_simulation(
                deepcopy(qt), pr_tp, zeros(N);
                p=2, tstop=2.0e-3, dt0=1.0e-3, maxsteps=2,
                linear=:direct, restart_from=ck_tp, verbose=false)

            # 2) PhaseTransition.latent change (-0.5 -> +0.5) refused under :refuse
            pr_ph = Params(Ra=1.0e3, H=0.0, eta_law=:expT, deta_T=1.0,
                           latent_L=1.0, latent_mode=:per_phase)
            pt1 = [PhaseTransition(0.5, 0.05, 0.05, 0.5, 0.0, 0.0, -0.5)]
            pt2 = [PhaseTransition(0.5, 0.05, 0.05, 0.5, 0.0, 0.0, +0.5)]
            ck_ph = joinpath(dir, "ph_lat.h5")
            run_semquad_simulation(deepcopy(qt), pr_ph, copy(th0);
                                   p=2, tstop=1.0e-3, dt0=1.0e-3, maxsteps=1,
                                   linear=:direct, phases=pt1,
                                   checkpoint_path=ck_ph, checkpoint_every=1, verbose=false)
            @test_throws ArgumentError run_semquad_simulation(
                deepcopy(qt), pr_ph, zeros(N);
                p=2, tstop=2.0e-3, dt0=1.0e-3, maxsteps=2,
                linear=:direct, phases=pt2, restart_from=ck_ph, verbose=false)

            # 3) MaterialModel viscosity change (10 -> 1000) refused under :refuse
            pr_mm = Params(Ra=1.0e3, H=0.0, eta_law=:const)
            mm1 = MaterialModel([MaterialSpec(; name="bg", eta_law=:const, eta_const=10.0)])
            mm2 = MaterialModel([MaterialSpec(; name="bg", eta_law=:const, eta_const=1000.0)])
            ck_mm = joinpath(dir, "mm.h5")
            run_semquad_simulation(deepcopy(qt), pr_mm, copy(th0);
                                   p=2, tstop=1.0e-3, dt0=1.0e-3, maxsteps=1,
                                   linear=:direct, material_model=mm1,
                                   checkpoint_path=ck_mm, checkpoint_every=1, verbose=false)
            @test_throws ArgumentError run_semquad_simulation(
                deepcopy(qt), pr_mm, zeros(N);
                p=2, tstop=2.0e-3, dt0=1.0e-3, maxsteps=2,
                linear=:direct, material_model=mm2, restart_from=ck_mm, verbose=false)

            # 4) Legacy checkpoint without "pressure" key refused when resuming with pressure=:discontinuous
            ck_legp = joinpath(dir, "leg_nopressure.h5")
            st_mm = load_semquad_state(ck_mm)
            cfg_np = copy(st_mm.config)
            delete!(cfg_np, "pressure")
            save_semquad_state(ck_legp, qt, zeros(N), zeros(N), zeros(N), zeros(N),
                               zeros(ss.sp.N); t=0.01, dt=1.0e-3, dt_prev=1.0e-3,
                               step=1, p=2, config=cfg_np)
            @test_throws ArgumentError run_semquad_simulation(
                deepcopy(qt), pr_mm, zeros(N);
                p=2, pressure=:discontinuous, tstop=2.0e-3, dt0=1.0e-3, maxsteps=2,
                linear=:direct, material_model=mm1, restart_from=ck_legp, verbose=false)
        end
    end

    # -------------------------------------------------------------------------
    # (d) V3-P0-10, V3-P0-11, V3-P1-18: TOML cards, pressure, float promotion,
    #                                   bot_h-only FS, dual-FS TOML, final.vtu
    # -------------------------------------------------------------------------
    @testset "(d) TOML cards, pressure preservation, bot_h, int->float & final.vtu" begin
        # 1) Removed [amr] amr_policy is rejected at parse time (no MethodError at run time)
        bad_amr_toml = """
        [meta]
        schema_version = 1
        [amr]
        amr_policy = "balanced"
        """
        @test_throws ArgumentError parse_toml_card(bad_amr_toml)

        # 2) FreeSurfaceBox with bot_h only (omitting top_h) preserves bot_h!
        bot_only_toml = """
        [meta]
        schema_version = 1
        [geometry]
        type = "FreeSurfaceBox"
        Lx = 1.0
        bot_h = [0.0, 0.05, 0.0]
        """
        c_bot = parse_toml_card(bot_only_toml)
        @test c_bot.geom isa FreeSurfaceBox
        @test maximum(abs, c_bot.geom.bot_h) ≈ 0.05
        @test maximum(abs, c_bot.geom.top_h) == 0.0

        # 3) Dual free-surface TOML card succeeds cleanly through parse_toml_card
        dual_fs_toml = """
        [meta]
        schema_version = 1
        [geometry]
        type = "FreeSurfaceBox"
        Lx = 1.0
        nx = 9
        [physics]
        Ra = 1000
        wall_bc = ["free", "free", "open", "open"]
        [rheology]
        eta_law = "const"
        [free_surface]
        fs_top = true
        fs_bot = true
        fs_gamma_top = 1000
        fs_gamma_bot = 1000
        """
        c_dfs = parse_toml_card(dual_fs_toml)
        @test c_dfs.params.wall_bc == (:free, :free, :open, :open)

        # 4) Integer literals in float driver keys + [driver] pressure="discontinuous"
        #    + grain_d0_expr + comp_ev_exprs + PostprocessConfig(vtu_every=0, write_final=true)
        mktempdir() do dir
            card_str = """
            [meta]
            name = "u3_toml_full"
            schema_version = 1

            [geometry]
            type = "CartesianBox"
            Lx = 1.0

            [mesh]
            p = 2
            maxlevel = 2
            cells_x = 2
            cells_y = 2

            [physics]
            Ra = 100
            bc = "free"

            [rheology]
            eta_law = "expT"
            deta_T = 1.0
            grain_k = 0.01

            [initial_condition]
            theta_expr = "0.02 * sin(pi * y) * cos(pi * x)"
            grain_d0_expr = "1.0 + 0.1 * x"
            comp_ev_exprs = ["0.2 < x < 0.8 ? 1.0 : 0.0"]

            [driver]
            dt0 = 0.001
            tstop = 1
            cfl = 0
            maxsteps = 1
            linear = "direct"
            pressure = "discontinuous"
            verbose = false

            [postprocess]
            output_dir = "$(replace(dir, "\\" => "/"))"
            vtu_every = 0
            write_final = true
            csv_history = true
            """
            out = run_toml_card(parse_toml_card(card_str))
            @test out.result.ss.sp isa SemDGP
            @test out.result.steps == 1
            @test out.result.grain_size !== nothing && all(isfinite, out.result.grain_size)
            @test out.result.comp !== nothing && length(out.result.comp) == 1
            @test isfile(joinpath(dir, "vtu", "final.vtu"))
            @test isfile(joinpath(dir, "history.csv"))
        end

        # 5) Conflicting [mesh] pressure vs [driver] pressure throws ArgumentError
        conflict_p_toml = """
        [meta]
        schema_version = 1
        [mesh]
        pressure = "continuous"
        [driver]
        pressure = "discontinuous"
        """
        @test_throws ArgumentError parse_toml_card(conflict_p_toml)
    end

    # -------------------------------------------------------------------------
    # (e) V3-P1-19 & V3-P2-06: Safe math expressions
    # -------------------------------------------------------------------------
    @testset "(e) V3-P1-19 & V3-P2-06 safe math expressions" begin
        e_chain = parse_math_expr("0.2 < x < 0.8")
        @test e_chain(0.5, 0.0) == 1.0
        @test e_chain(0.1, 0.0) == 0.0
        @test e_chain(0.9, 0.0) == 0.0

        e_chain3 = parse_math_expr("0.0 <= x <= 0.5 < y <= 1.0")
        @test e_chain3(0.25, 0.75) == 1.0
        @test e_chain3(0.75, 0.75) == 0.0
        @test e_chain3(0.25, 0.25) == 0.0

        # NaN is strictly falsy in ternary, &&, ||, and !
        e_nan_t = parse_math_expr("(0 * inf) ? 1 : 0")
        @test e_nan_t(0.0, 0.0) == 0.0
        e_nan_not = parse_math_expr("!(0 * inf)")
        @test e_nan_not(0.0, 0.0) == 1.0
        e_nan_and = parse_math_expr("(0 * inf) && 1")
        @test e_nan_and(0.0, 0.0) == 0.0

        # Tiny negative roundoff in sqrt returns 0.0; strongly negative returns NaN (no DomainError)
        e_sq0 = parse_math_expr("sqrt(-1e-16)")
        @test e_sq0(0.0, 0.0) == 0.0
        e_sqn = parse_math_expr("sqrt(-1.0)")
        @test isnan(e_sqn(0.0, 0.0))

        # Deep unary chain hits depth limit cleanly
        @test_throws ArgumentError parse_math_expr("+"^200 * "1")
    end

    # -------------------------------------------------------------------------
    # (f) V3-P0-12, V3-P1-20, V3-P2-03: CLI export & _eta_ref_message
    # -------------------------------------------------------------------------
    @testset "(f) scripts/quast.jl export (ev/annulus/SemDGP/overwrite) & eta_ref" begin
        cli_mod = Module(:QuaSTCLIG337Mod)
        cli_path = normpath(joinpath(@__DIR__, "..", "scripts", "quast.jl"))
        Base.include(cli_mod, cli_path)

        mktempdir() do dir
            # 1) ev > 0 checkpoint exports ev as cell_field without crashing
            qt_ev = Quadtree(2; cells_x=2, cells_y=2)
            sq_ev = make_semquad(qt_ev, 2)
            pr_ev = Params(Ra=1.0e3, H=0.0, eta_law=:expT, deta_T=1.0)
            ck_ev = joinpath(dir, "ev_ckpt.h5")
            run_semquad_simulation(deepcopy(qt_ev), pr_ev,
                                   [0.05 * sinpi(x) * sinpi(y) for (x, y) in sq_ev.coords];
                                   p=2, tstop=2.0e-3, dt0=1.0e-3, maxsteps=2,
                                   ev=0.5, linear=:direct,
                                   checkpoint_path=ck_ev, checkpoint_every=1, verbose=false)
            vtu_ev = joinpath(dir, "ev_out.vtu")
            @test redirect_stdout(devnull) do
                cli_mod.main(["export", ck_ev, vtu_ev, "--ascii"])
            end == 0
            vtu_txt = read(vtu_ev, String)
            @test occursin("<CellData>", vtu_txt) && occursin("Name=\"ev\"", vtu_txt)

            # 2) Same-basename .xdmf refusing to overwrite/truncate input .h5!
            same_xdmf = replace(ck_ev, ".h5" => ".xdmf")
            h5_bytes_before = read(ck_ev)
            @test_throws ErrorException cli_mod.main(["export", ck_ev, same_xdmf])
            @test read(ck_ev) == h5_bytes_before

            # 3) Closed periodic PolarAnnulus checkpoint exports WITHOUT --card!
            qt_ann = Quadtree(2; cells_x=2, cells_y=8, seam=:periodic)
            g_ann = PolarAnnulus(1.22, 2.22, 2.0 * pi; seam=:periodic)
            sq_ann = make_semquad(qt_ann, 2; geom=g_ann)
            ck_ann = joinpath(dir, "ann_ckpt.h5")
            run_semquad_simulation(deepcopy(qt_ann), pr_ev,
                                   [0.05 * sinpi(height(g_ann, x, y)) * cos(2.0 * atan(y, x))
                                    for (x, y) in sq_ann.coords];
                                   geom=g_ann, p=2, tstop=1.0e-3, dt0=1.0e-3, maxsteps=1,
                                   linear=:direct, checkpoint_path=ck_ann,
                                   checkpoint_every=1, verbose=false)
            vtu_ann = joinpath(dir, "ann_out.vtu")
            @test redirect_stdout(devnull) do
                cli_mod.main(["export", ck_ann, vtu_ann, "--ascii"])
            end == 0
            @test isfile(vtu_ann) && occursin("UnstructuredGrid", read(vtu_ann, String))

            # 4) 2x1 p=2 SemDGP checkpoint (where continuous & discontinuous Np both == 6!)
            qt_21 = Quadtree(1; cells_x=2, cells_y=1)
            sq_21 = make_semquad(qt_21, 2)
            ck_dgp = joinpath(dir, "dgp_2x1.h5")
            run_semquad_simulation(deepcopy(qt_21), pr_ev,
                                   [0.05 * sinpi(x) * sinpi(y) for (x, y) in sq_21.coords];
                                   p=2, pressure=:discontinuous, tstop=1.0e-3, dt0=1.0e-3,
                                   maxsteps=1, linear=:direct,
                                   checkpoint_path=ck_dgp, checkpoint_every=1, verbose=false)
            vtu_dgp = joinpath(dir, "dgp_out.vtu")
            @test redirect_stdout(devnull) do
                cli_mod.main(["export", ck_dgp, vtu_dgp, "--ascii"])
            end == 0
            @test isfile(vtu_dgp) && occursin("UnstructuredGrid", read(vtu_dgp, String))
        end

        # V3-P2-03: _eta_ref_message prints interior viscosity = st.interior * eta0 (no double / eta_ref)
        sc = (rho=3300.0, g=9.81, alpha=3.0e-5, dT=2500.0, d=2.89e6, kappa=1.0e-6)
        pr_er = Params(Ra=1.0e5, eta_law=:const, eta_ref=1000.0)
        eta0 = sc.rho * sc.g * sc.alpha * sc.dT * sc.d^3 / (pr_er.Ra * sc.kappa)
        st_fake = (min=0.5, max=2.0, contrast=4.0, interior=1.2, zlo=0.25, zhi=0.75)
        msg = QuaST._eta_ref_message(pr_er, st_fake, 1, 0.0, false, sc)
        @test occursin(@sprintf("%.6e", st_fake.interior * eta0), msg)
        @test !occursin(@sprintf("%.6e", st_fake.interior * (eta0 / pr_er.eta_ref)), msg)
    end
end
