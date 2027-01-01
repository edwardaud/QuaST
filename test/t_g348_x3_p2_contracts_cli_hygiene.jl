# G348: Campaign X Stage X3 — All 14 Round-5 P2 Fixes (V5-P2-01..14)
#
# Verifies every Stage X3 contract, edge-case guard, CLI export, and hygiene fix:
#   (a) V5-P2-01..06: Thick-shell height normalization (`free_surface_indicator`,
#       `level_stats`, `seismic`), AMR hysteresis/self-mirror (`cycle.jl`,
#       `coarsen_plan.jl`), anisotropic `CartesianBox` strain rate, `p >= 86`
#       nearest-node GLL evaluation, Nitsche Poisson `kappa`, `MaterialSpec`
#       strictly positive `eta_min`/`eta_max`/`eta_const` validation.
#   (b) V5-P2-07..14: VTK/VTP/PVD name-collision & atomic write guards,
#       `scripts/quast.jl export` companion DG `.vtu` & tracer `.vtp`, TOML
#       bool/`SemRefState` closure/`run_toml_card` callback chaining, HeFESTo
#       `:auto` comma-in-comment/unit detection, `MathExpr2` time-bound `==` &
#       uniform `NaN` domain handling, `seismic.jl` `pv` length guard &
#       decoupled `vp`/`vs` NaN filter, `reset_solver_context!` full reset &
#       empty-config `:discontinuous` refusal, and 7-field checkpoint phases.

using Test
using LinearAlgebra
using QuaST

@testset "G348 Campaign X Stage X3: All 14 P2 Contracts, Guards & CLI Hygiene" begin

    # =========================================================================
    # (a) V5-P2-01..06: Geometry diagnostics, AMR details, strain, GLL, Poisson, MaterialSpec
    # =========================================================================
    @testset "G348 (a) V5-P2-01..06 Diagnostics, AMR, Strain, GLL, Poisson & MaterialSpec" begin
        # --- V5-P2-01: Thick/thin shell (R1 - R0 != 1) standalone diagnostics ---
        g_thin = PolarAnnulus(1.0, 1.4, pi / 2)
        qt_th = Quadtree(1; Lx=1.0, cells_x=4, cells_y=4)
        sq_th = make_semquad(qt_th, 2; geom=g_thin)
        ind_fs = semquad_free_surface_indicator(sq_th, qt_th; top=true, bot=false, strip=0.1)
        @test maximum(values(ind_fs)) > 0.0  # was 0.0!
        # Top-outer leaves have strictly larger indicator than inner-bottom leaves
        outer_max = maximum(ind_fs[lf] for lf in qt_th.leaves if lf[2] == 3)
        inner_max = maximum(ind_fs[lf] for lf in qt_th.leaves if lf[2] == 0)
        @test outer_max > 10.0 * inner_max

        g_thick = PolarAnnulus(1.0, 3.0, pi / 2)
        qt_tk = Quadtree(2; Lx=1.0, cells_x=4, cells_y=4)
        # Refine only interior radial band (ix == 1,2 -> r in [1.5, 2.5], norm h in [0.25, 0.75])
        for lf in copy(qt_tk.leaves)
            if lf[2] == 1 || lf[2] == 2
                refine!(qt_tk, lf)
            end
        end
        balance!(qt_tk)
        ls_tk = semquad_level_stats(g_thick, qt_tk; strip=0.1)
        @test ls_tk.interior_max == 1
        @test ls_tk.wall_max == 0  # previously interior leaves r > 1.9 had wall_max == 1!

        # Seismic velocities on thick PolarAnnulus(1, 3): P_Pa at r = 2.5 > 0 (not clamped to 0!)
        sq_tk = make_semquad(qt_tk, 2; geom=g_thick)
        pr_tk = Params(Ra=1.0e3, H=0.0, eta_law=:expT, deta_T=1.0)
        sc_tk = MantleScales(D=2.89e6, rho0=3300.0, g=9.81, dT=2500.0, T_surf=300.0)
        T_grid = [300.0, 3500.0]
        P_grid = [0.0, 1.5e11]
        tbl_tk = ThermoTable("lin", :hefesto, T_grid, P_grid,
                             [3300.0 3800.0; 3100.0 3600.0],
                             fill(3.0e-5, 2, 2), fill(1200.0, 2, 2),
                             [8000.0 13000.0; 7800.0 12800.0],
                             [4500.0 7000.0; 4300.0 6800.0], "")
        seis_tk = semquad_seismic_velocities(sq_tk, pr_tk, zeros(sq_tk.N), tbl_tk, sc_tk)
        mid_nodes = [i for i in 1:sq_tk.N if 2.4 <= hypot(sq_tk.coords[i]...) <= 2.6]
        @test !isempty(mid_nodes)
        @test all(i -> seis_tk.P_Pa[i] > 1.0e10, mid_nodes)
        @test all(i -> seis_tk.vp[i] > 8500.0, mid_nodes)  # was clamped to 8000.0!

        # --- V5-P2-02: AMR cooldown=nothing merged count, odd-cells_x self-mirror, coarsen_gate=false ---
        # (a) cooldown=nothing with symmetry=:x must report BOTH halves in merged
        qt_m = Quadtree(2; Lx=1.0, cells_x=4, cells_y=4)
        for lf in copy(qt_m.leaves); refine!(qt_m, lf); end
        balance!(qt_m)
        # Top row refines (level 1 -> 2), middle rows stay level 1 (2:1 buffer),
        # bottom row coarsens (level 1 -> 0) in mirror pairs!
        eta_m = Dict(lf => 1.0 for lf in qt_m.leaves)
        for lf in qt_m.leaves
            if lf[3] >= 6
                eta_m[lf] = 10.0
            elseif lf[3] <= 1
                eta_m[lf] = 0.01
            end
        end
        amr_cycle_balanced!(qt_m, eta_m; geom=CartesianBox(qt_m),
                            refine_frac=0.3, coarsen_frac=0.3,
                            symmetry=:x, cooldown=nothing,
                            coarsen_gate=true, max_leaves=64)
        st_m = QuaST.LAST_AMR_BALANCED[]
        @test st_m.merged >= 2 && iseven(st_m.merged) && st_m.merged == st_m.coarsened

        # (b) Odd cells_x = 3 centerline self-mirrored quartet frees 3 leaves (not 6)
        qt_odd = Quadtree(2; Lx=1.5, cells_x=3, cells_y=2)
        # Refine centerline cell (0, 1, 0) + mirror pair (0, 0, 0)/(0, 2, 0)
        refine!(qt_odd, (0, 1, 0))
        refine!(qt_odd, (0, 0, 0))
        refine!(qt_odd, (0, 2, 0))
        balance!(qt_odd)
        # Centerline quartet (1, 2..3, 0..1) is self-mirrored!
        eta_odd = Dict(lf => 1.0 for lf in qt_odd.leaves)
        for lf in qt_odd.leaves
            if lf[1] == 1 && (lf[2] == 2 || lf[2] == 3)
                eta_odd[lf] = 0.01  # cheapest: self-mirrored centerline quartet (frees 3)
            elseif lf[1] == 1
                eta_odd[lf] = 0.05  # mirror pair (frees 6)
            end
        end
        plan_odd = QuaST._coarsen_plan(qt_odd, eta_odd, Set{NTuple{3,Int}}(),
                                       lf -> 0, nothing, 6, :x,
                                       Set{NTuple{3,Int}}(), 0.5, 0.9)
        # Need 6 leaves: self-mirrored quartet alone only frees 3, so plan MUST include
        # both the centerline quartet AND the mirror pair (length >= 2)!
        @test length(plan_odd.order) >= 2

        # (c) coarsen_gate=false must respect cool.no_coarsen
        qt_nc = Quadtree(2; Lx=1.0, cells_x=2, cells_y=2)
        for lf in copy(qt_nc.leaves); refine!(qt_nc, lf); end
        balance!(qt_nc)
        cool_nc = AmrCooldown()
        for lf in qt_nc.leaves
            cool_nc.no_coarsen[lf] = 2
        end
        eta_nc = Dict(lf => 0.0 for lf in qt_nc.leaves)
        n_before = length(qt_nc.leaves)
        amr_cycle_balanced!(qt_nc, eta_nc; geom=CartesianBox(qt_nc),
                            refine_frac=0.0, coarsen_frac=1.0,
                            cooldown=cool_nc, coarsen_gate=false,
                            max_leaves=n_before)
        @test length(qt_nc.leaves) == n_before  # zero cooled leaves coarsened!

        # --- V5-P2-03: Anisotropic CartesianBox strain rate ---
        qt_an = Quadtree(1; Lx=2.0)  # cells_x=1, cells_y=1 -> hx = 2.0, hy = 1.0 (anisotropic 2:1!)
        refine!(qt_an, (0, 0, 0))
        sq_an = make_semquad(qt_an, 2)
        ux_an = [x for (x, y) in sq_an.coords]
        uz_an = [-y for (x, y) in sq_an.coords]
        ed_an = semquad_strain_rate_field(sq_an, ux_an, uz_an)
        cmp_an = QuaST.semquad_strain_rate_components(sq_an, ux_an, uz_an)
        ed_cmp = sqrt.(0.5 .* (cmp_an.exx .^ 2 .+ cmp_an.ezz .^ 2 .+ 2.0 .* cmp_an.exz .^ 2))
        @test maximum(abs, ed_an .- 1.0) < 1.0e-13   # was 1.5811 (+58.1% error)!
        @test maximum(abs, ed_an .- ed_cmp) < 1.0e-14

        # --- V5-P2-04: High-order GLL (p = 90 >= 86) nearest-node shifted barycentric ---
        rule90 = gll_rule(90)
        @test rule90.nodes[2] - rule90.nodes[1] < 1.0e-3  # triggers multi-node < 1e-3 window!
        n90 = 91
        L90 = zeros(n90); dL90 = zeros(n90); d2_90 = zeros(n90)
        for xtest in (rule90.nodes[2], rule90.nodes[2] + 1.0e-12,
                      0.5 * (rule90.nodes[1] + rule90.nodes[2]),
                      rule90.nodes[n90 - 1] - 1.0e-12)
            lagrange_values!(L90, rule90, xtest)
            @test all(isfinite, L90)
            @test isapprox(sum(L90), 1.0; atol=1.0e-11)
            lagrange_eval!(L90, dL90, rule90, xtest)
            @test all(isfinite, L90) && all(isfinite, dL90)
            @test isapprox(sum(L90), 1.0; atol=1.0e-11)
            @test abs(sum(dL90)) < 1.0e-7
            lagrange_d2!(L90, dL90, d2_90, rule90, xtest)
            @test all(isfinite, d2_90)
        end
        lagrange_values!(L90, rule90, rule90.nodes[2])
        @test isapprox(L90[2], 1.0; atol=1.0e-14)
        @test maximum(abs, L90[vcat(1, 3:n90)]) < 1.0e-14

        # --- V5-P2-05: Nitsche Poisson kappa scaling ---
        qt_po = Quadtree(0; Lx=1.0, cells_x=4, cells_y=4)
        sq_po = make_semquad(qt_po, 2)
        u_ex_lin(x, y) = 2.0 * x + 3.0 * y + 1.0
        u_lin, _ = solve_semquad_poisson(sq_po, qt_po, (x, y) -> 0.0, u_ex_lin; kappa=10.0)
        err_lin = maximum(abs(u_lin[i] - u_ex_lin(sq_po.coords[i]...)) for i in 1:sq_po.N)
        @test err_lin < 1.0e-12  # was 9.846e-3!
        u_ex_q(x, y) = x^2 + y^2
        u_q, _ = solve_semquad_poisson(sq_po, qt_po, (x, y) -> -40.0, u_ex_q; kappa=10.0)
        err_q = maximum(abs(u_q[i] - u_ex_q(sq_po.coords[i]...)) for i in 1:sq_po.N)
        @test err_q < 1.0e-12

        # --- V5-P2-06: MaterialSpec strictly positive viscosity bounds ---
        @test_throws ArgumentError MaterialSpec(eta_min=-1.0)
        @test_throws ArgumentError MaterialSpec(eta_min=0.0)
        @test_throws ArgumentError MaterialSpec(eta_max=0.0)
        @test_throws ArgumentError MaterialSpec(eta_max=-2.0)
        @test_throws ArgumentError MaterialSpec(eta_const=0.0)
        @test_throws ArgumentError MaterialSpec(eta_const=-1.0)
        @test_throws ArgumentError MaterialSpec(eta_min=Inf, eta_max=Inf)
        @test_throws ArgumentError MaterialSpec(eta_min=10.0, eta_max=1.0)
        ms_ok = MaterialSpec(eta_min=1.0e-3, eta_max=1.0e3)
        @test material_eta(ms_ok, 0.5, 0.5, 1.0, 0.0, 0.0) == 1.0
        ms_def = MaterialSpec()
        @test ms_def.eta_min == -Inf && ms_def.eta_max == Inf
    end

    # =========================================================================
    # (b) V5-P2-07..14: VTK/PVD/CLI, TOML, ThermoTable, Expr, Seismic, Context, Restart, Examples
    # =========================================================================
    @testset "G348 (b) V5-P2-07..14 VTK/CLI, TOML, ThermoTable, Expr, Seismic & Context" begin
        cli_mod = Module(:QuaSTCLIG348Mod)
        Base.include(cli_mod, normpath(joinpath(@__DIR__, "..", "scripts", "quast.jl")))
        ex_mod = Module(:QuaSTExG348Mod)
        Base.eval(ex_mod, :(using QuaST, Printf, LinearAlgebra, HDF5))
        Base.include(ex_mod, normpath(joinpath(@__DIR__, "..", "examples", "nu_cbf_compare.jl")))
        mktempdir() do dir
            qt = Quadtree(1; Lx=1.0, cells_x=2, cells_y=2)
            ss = make_semstokes(qt, 2)
            sq, sp = ss.su, ss.sp
            N = sq.N
            zN = zeros(Float64, N)

            # --- V5-P2-07: VTK/VTP collision guards & atomic export_pvd ---
            @test_throws ArgumentError export_vtu(joinpath(dir, "col1.vtu"), sq;
                                                  fields=Dict("u" => zN),
                                                  vectors=Dict("u" => (zN, zN)))
            dg_u = init_dg_field(sq, (x, y) -> 1.0; name="u")
            @test_throws ArgumentError export_vtu_dg(joinpath(dir, "col2.vtu"), sq, dg_u;
                                                     vectors=Dict("u" => (zN, zN)))
            sw_dup = init_tracers(sq, (x, y) -> (0.5, 0.5); per_leaf=4, nfields=2, names=["a", "a"], seed=1)
            @test_throws ArgumentError export_vtu_tracers(joinpath(dir, "tr_dup.vtu"), sw_dup)
            @test_throws ArgumentError export_vtp_tracers(joinpath(dir, "tr_dup.vtp"), sw_dup)
            sw_res = init_tracers(sq, (x, y) -> 0.5; per_leaf=4, nfields=1, names=["leaf_level"], seed=1)
            @test_throws ArgumentError export_vtp_tracers(joinpath(dir, "tr_res.vtp"), sw_res;
                                                          include_leaf_level=true)
            sw_chi = init_tracers(sq, (x, y) -> 0.5; per_leaf=4, nfields=1, names=["chi"], track_chi=true, seed=1)
            @test_throws ArgumentError export_vtp_tracers(joinpath(dir, "tr_chi.vtp"), sw_chi;
                                                          include_history=true)
            sw_tau = init_tracers(sq, (x, y) -> 0.5; per_leaf=4, nfields=1, names=["txx"], track_stress=true, seed=1)
            @test_throws ArgumentError export_vtp_tracers(joinpath(dir, "tr_tau.vtp"), sw_tau;
                                                          include_history=true)

            # Atomic export_pvd: failing call neither creates nor truncates target file
            pvd_new = joinpath(dir, "never_created.pvd")
            @test_throws ArgumentError export_pvd(pvd_new, [(0.0, "a.vtu"), (NaN, "b.vtu")])
            @test !isfile(pvd_new)
            pvd_ex = joinpath(dir, "existing.pvd")
            export_pvd(pvd_ex, [(0.0, "step0.vtu")])
            orig_pvd = read(pvd_ex, String)
            @test_throws ArgumentError export_pvd(pvd_ex, [(0.0, "step0.vtu"), (1.0, "")])
            @test read(pvd_ex, String) == orig_pvd

            # --- V5-P2-08: scripts/quast.jl export preserves dg_fields & tracers ---
            dg_b = init_dg_field(sq, (x, y) -> y < 0.5 ? 1.0 : 0.0; name="basalt")
            sw_p = init_tracers(sq, (x, y) -> (y < 0.5 ? 1.0 : 0.0); per_leaf=4, nfields=1, names=["crust"], seed=7)
            ck_dgt = joinpath(dir, "dgt.h5")
            save_semquad_state(ck_dgt, qt, zN, zN, zN, zN, zeros(sp.N);
                               t=0.01, dt=1.0e-3, dt_prev=1.0e-3, step=1, p=2,
                               dg_fields=[dg_b], tracers=sw_p)
            out_vtu = joinpath(dir, "dgt_out.vtu")
            @test redirect_stdout(devnull) do
                Base.invokelatest(cli_mod.main, ["export", ck_dgt, out_vtu, "--ascii"])
            end == 0
            dg_vtu = joinpath(dir, "dgt_out_dg.vtu")
            tr_vtp = joinpath(dir, "dgt_out_tracers.vtp")
            @test isfile(out_vtu) && isfile(dg_vtu) && isfile(tr_vtp)
            @test occursin("Name=\"basalt\"", read(dg_vtu, String))
            @test occursin("PolyData", read(tr_vtp, String)) &&
                  occursin("Name=\"crust\"", read(tr_vtp, String))

            # --- V5-P2-09: TOML bool guard, SemRefState closure guard, run_toml_card callback ---
            bad_fs_toml = """
            [geometry]
            type = "FreeSurfaceBox"
            Lx = 1.0
            [free_surface]
            fs_top = "yes"
            [physics]
            Ra = 1e3
            """
            @test_throws ArgumentError parse_toml_card(bad_fs_toml)

            rs_afun = SemRefState(Tsurf=0.1, alpha=1.0, cp=1.0, g=1.0, rho0=1.0,
                                  eos=:adams_williamson, alpha_fun=y -> 1.0 + 0.5 * y)
            pr_afun = Params(Ra=1.0e3, H=0.0, eta_law=:expT, deta_T=1.0, refstate=rs_afun)
            @test_throws ArgumentError save_toml_card(joinpath(dir, "rs_bad.toml"), pr_afun)
            save_toml_card(joinpath(dir, "rs_ign.toml"), pr_afun; ignore_closures=true)
            @test isfile(joinpath(dir, "rs_ign.toml"))
            # Constant-property EOS still saves without ignore_closures
            rs_const = SemRefState(Tsurf=0.1, alpha=1.0, cp=1.0, g=1.0, rho0=1.0,
                                   eos=:adams_williamson)
            pr_const = Params(Ra=1.0e3, H=0.0, eta_law=:expT, deta_T=1.0, refstate=rs_const)
            save_toml_card(joinpath(dir, "rs_ok.toml"), pr_const)
            @test isfile(joinpath(dir, "rs_ok.toml"))

            # run_toml_card chains postprocess callback with user callback
            pp_dir = joinpath(dir, "pp_chain")
            cb_card = parse_toml_card("""
            [geometry]
            type = "CartesianBox"
            Lx = 1.0
            [mesh]
            p = 2
            cells_x = 2
            cells_y = 2
            [physics]
            Ra = 100.0
            bc = "free"
            [rheology]
            eta_law = "expT"
            deta_T = 1.0
            [initial_condition]
            theta_expr = "0.02 * sin(pi * y) * cos(pi * x)"
            [driver]
            dt0 = 0.001
            tstop = 1.0
            maxsteps = 2
            linear = "direct"
            [postprocess]
            output_dir = "$(replace(pp_dir, "\\" => "/"))"
            vtu_every = 1
            csv_history = true
            write_final = true
            """)
            user_steps = Ref(0)
            run_toml_card(cb_card; callback = st -> (user_steps[] += 1))
            @test user_steps[] == 2
            @test isfile(joinpath(pp_dir, "history.csv"))
            @test isfile(joinpath(pp_dir, "vtu", "step_000001.vtu"))

            # --- V5-P2-10: HeFESTo :auto format ignores commas in comments & unit parens ---
            hef_path = joinpath(dir, "hefesto_commas.txt")
            write(hef_path, """
            # HeFESTo table, generated for mantle, test
            T(K, abs)  P(GPa)  rho(kg/m3)  alpha(1/K)  cp(J/kg/K)  vp(km/s)  vs(km/s)
            1000.0 0.0 3300.0 3.0e-5 1200.0 8.1 4.5
            2000.0 0.0 3200.0 3.2e-5 1250.0 7.8 4.2
            1000.0 10.0 3500.0 2.8e-5 1180.0 8.9 5.0
            2000.0 10.0 3400.0 3.0e-5 1220.0 8.6 4.7
            """)
            tt_auto = load_thermo_table(hef_path; format=:auto)
            @test tt_auto.format === :hefesto
            @test isapprox(tt_auto.rho[1, 1], 3300.0; rtol=1.0e-14)
            @test isapprox(tt_auto.vp[1, 1], 8100.0; rtol=1.0e-14)

            # --- V5-P2-11: MathExpr2 time-bound == and uniform NaN domain errors ---
            e3 = parse_math_expr("x + 2.0 * t")
            eb1 = QuaST._bind_time_fn(e3, 1.0)
            eb2 = QuaST._bind_time_fn(e3, 2.0)
            eb1b = QuaST._bind_time_fn(e3, 1.0)
            @test eb1 != eb2
            @test eb1 == eb1b && hash(eb1) == hash(eb1b)
            for s_nan in ("log(-1.0)", "log10(-1.0)", "asin(2.0)", "acos(-2.0)",
                          "(-2.0)^0.5", "sqrt(-1.0)")
                ex_n = parse_math_expr(s_nan)
                @test isnan(ex_n(0.5, 0.5))
            end
            @test isapprox(parse_math_expr("asin(1.0 + 1e-15)")(0.0, 0.0), 0.5 * pi; atol=1.0e-14)
            @test isapprox(parse_math_expr("acos(-1.0 - 1e-15)")(0.0, 0.0), pi; atol=1.0e-14)

            # --- V5-P2-12: seismic.jl pv length guard & decoupled vp/vs NaN filter ---
            T_g = [300.0, 3500.0]; P_g = [0.0, 1.5e11]
            # Liquid/melt table: finite vp, NaN vs everywhere
            tbl_liq = ThermoTable("melt", :hefesto, T_g, P_g,
                                  fill(3000.0, 2, 2), fill(3.0e-5, 2, 2),
                                  fill(1200.0, 2, 2),
                                  [8000.0 9000.0; 7800.0 8800.0],
                                  fill(NaN, 2, 2), "")
            sc_s = MantleScales(D=2.89e6, rho0=3300.0, g=9.81, dT=2500.0, T_surf=300.0)
            pr_s = Params(Ra=1.0e3, H=0.0, eta_law=:expT, deta_T=1.0)
            @test_throws ArgumentError semquad_seismic_velocities(
                sq, pr_s, zN, tbl_liq, sc_s; pv=zeros(1), sp=sp)
            @test_throws ArgumentError semquad_seismic_velocities(
                sq, pr_s, zN, tbl_liq, sc_s; pv=zeros(sp.N), sp=nothing)
            s_liq = semquad_seismic_velocities(sq, pr_s, zN, tbl_liq, sc_s)
            @test all(isfinite, s_liq.vp_mean)
            @test all(isfinite, s_liq.dvp_pct)
            @test all(isnan, s_liq.vs_mean) && all(isnan, s_liq.dvs_pct)
            # MaterialModel overload: same pv guard & decoupled vp/vs filter
            mm_liq = MaterialModel([MaterialSpec(; name="melt", eta_law=:const, table=tbl_liq)];
                                   scale=sc_s)
            @test_throws ArgumentError semquad_seismic_velocities(
                sq, pr_s, zN, mm_liq; pv=zeros(1), sp=sp)
            s_mm = semquad_seismic_velocities(sq, pr_s, zN, mm_liq)
            @test all(isfinite, s_mm.vp_mean) && all(isfinite, s_mm.dvp_pct)
            @test all(isnan, s_mm.vs_mean)

            # --- V5-P2-13: reset_solver_context! & empty-config :discontinuous guard ---
            ctx = SolverContext()
            ctx.asm_no_threads_warned[] = true
            ctx.asm_clamp_warned[] = true
            ctx.mg_no_threads_warned[] = true
            ctx.mg_clamp_warned[] = true
            ctx.auto_serial_warned[] = true
            ctx.last_amr_stats[] = (refined=5, coarsened=2, merged=1, leaves=10)
            ctx.last_budget_pass[] = (merged=3, scans=2, guard=1, reached=false,
                                      capped=true, splits=4, tests=5,
                                      local_capped=true, entry_21=false,
                                      unsplittable=1)
            ctx.last_mirror_close[] = (refined=2, ok=false, rounds=3, capped=true)
            ctx.local_balance.ntests = 42
            push!(ctx.local_balance.queue, Int32(7))
            reset_solver_context!(ctx)
            @test !ctx.asm_no_threads_warned[] && !ctx.asm_clamp_warned[]
            @test !ctx.mg_no_threads_warned[] && !ctx.mg_clamp_warned[]
            @test !ctx.auto_serial_warned[]
            @test ctx.last_amr_stats[] == QuaST._RUN_DIAGNOSTICS_INITIAL.amr_stats
            @test ctx.last_budget_pass[].merged == 0 && ctx.last_budget_pass[].reached
            @test ctx.last_mirror_close[].refined == 0 && ctx.last_mirror_close[].ok
            @test ctx.local_balance.ntests == 0 && isempty(ctx.local_balance.queue)

            # Empty-config checkpoint must refuse pressure=:discontinuous resume
            ck_empty = joinpath(dir, "empty_cfg.h5")
            save_semquad_state(ck_empty, qt, zN, zN, zN, zN, zeros(sp.N);
                               t=0.01, dt=1.0e-3, dt_prev=1.0e-3, step=1, p=2)
            cfg_dgp = Dict("geometry" => geometry_identity(sq.geom),
                           "pressure" => "discontinuous")
            @test_throws ArgumentError QuaST._restart_guard(qt, 2, zN, cfg_dgp, ck_empty)
            cfg_cg = Dict("geometry" => geometry_identity(sq.geom),
                          "pressure" => "continuous")
            rg_ok = QuaST._restart_guard(qt, 2, zN, cfg_cg, ck_empty)
            @test rg_ok.restart !== nothing

            # --- V5-P2-14: examples/nu_cbf_compare.jl 6-field & 7-field phase parser ---
            ph6 = Base.invokelatest(ex_mod.phases_from_checkpoint,
                Dict("phases" => "0.5,0.05,0.05,0.5,0.0,0.0", "latent_mode" => "global"),
                Dict{String,Any}())
            @test length(ph6) == 1 && ph6[1].latent === nothing
            ph7 = Base.invokelatest(ex_mod.phases_from_checkpoint,
                Dict("phases" => "0.5,0.05,0.05,0.5,0.0,0.0,-0.25;0.2,0.04,-0.06,0.7,0.0,0.0,nothing",
                     "latent_mode" => "per_phase"),
                Dict{String,Any}())
            @test length(ph7) == 2 && ph7[1].latent == -0.25 && ph7[2].latent === nothing
        end
    end
end
