using Test
using LinearAlgebra
using QuaST

@testset "G319 Stage X4 safe math expressions, TOML v2, postprocessors & CLI" begin
    # ------------------------------------------------------------------
    # (a) Safe zero-dependency math expression compiler & evaluator
    # ------------------------------------------------------------------
    @testset "(a) MathExpr2 / MathExpr3 compiler, precision, zero-alloc & guards" begin
        # Operator precedence, unary ops, right-associative power, z == y alias
        e1 = parse_math_expr("-x^2 + 2^-3 + 2^3^2 - (x + z) * 0.5")
        @test e1 isa MathExpr2 && e1 isa AbstractMathExpr && e1 isa Function
        @test e1(3.0, 1.0) == -(3.0^2) + 0.125 + 512.0 - (3.0 + 1.0) * 0.5
        @test QuaST._is_time_fn(e1) == false

        # Comparisons, logical short-circuit, ternary, ifelse, smoothstep, step, clamp
        e_tern = parse_math_expr("(x > 0.5 && y <= 0.4) ? smoothstep(0.0, 1.0, x) : ifelse(y > 0.8 || !(x < 0.2), clamp(y, 0.1, 0.7), step(0.3, x))")
        @test isapprox(e_tern(0.6, 0.2), 0.6^2 * (3.0 - 2.0 * 0.6); atol=1e-15)
        @test isapprox(e_tern(0.1, 0.9), 0.7; atol=1e-15)
        @test e_tern(0.1, 0.5) == 0.0
        @test isapprox(e_tern(0.4, 0.5), 0.5; atol=1e-15)
        e_step = parse_math_expr("step(0.3, x)")
        @test e_step(0.29, 0.0) == 0.0 && e_step(0.31, 0.0) == 1.0

        # Transcendentals + machine-precision pure-Julia erf / erfc
        e_erf = parse_math_expr("erf(x)")
        e_erfc = parse_math_expr("erfc(x)")
        @test e_erf(0.0, 0.0) == 0.0
        @test abs(e_erf(0.5, 0.0) - 0.5204998778130465) < 2e-15
        @test abs(e_erf(1.0, 0.0) - 0.8427007929497149) < 2e-15
        @test abs(e_erf(2.0, 0.0) - 0.9953222650189527) < 2e-15
        @test abs(e_erf(-1.5, 0.0) + e_erf(1.5, 0.0)) < 1e-15
        @test abs(e_erf(3.5, 0.0) + e_erfc(3.5, 0.0) - 1.0) < 2e-15
        @test abs(e_erfc(4.0, 0.0) - 1.5417257900280018e-8) < 1e-21
        @test e_erf(7.0, 0.0) == 1.0 && e_erf(-7.0, 0.0) == -1.0

        # Builtins: atan2, atan(y,x), hypot, mod, heaviside, constants pi, e
        e_fn = parse_math_expr("sin(pi * x) + log(e) + atan2(y, x) - atan(y, x) + hypot(3, 4) + heaviside(y - 0.5) + mod(5.5, 2.0)")
        @test isapprox(e_fn(0.5, 0.8), 1.0 + 1.0 + 0.0 + 5.0 + 1.0 + 1.5; atol=1e-14)

        # Time-dependent MathExpr3 auto-detection & static time binding
        e3 = parse_math_expr("cos(pi * x) * exp(-2.0 * t) + 0.1 * y")
        @test e3 isa MathExpr3
        @test QuaST._is_time_fn(e3) == true
        @test isapprox(e3(0.25, 0.5, 0.3), cos(0.25 * pi) * exp(-0.6) + 0.05; atol=1e-15)
        e3_bound = QuaST._bind_time_fn(e3, 0.3)
        @test e3_bound isa MathExpr2
        @test isapprox(e3_bound(0.25, 0.5), e3(0.25, 0.5, 0.3); atol=1e-15)

        # Explicit vars modes
        @test parse_math_expr("x + y"; vars=:xyt) isa MathExpr3
        @test_throws ArgumentError parse_math_expr("x + t"; vars=:xy)

        # Allocation-free warm evaluation & thread-safety
        e_hot = parse_math_expr("1.0 + 0.5 * exp(-((x - 0.5)^2 + (y - 0.5)^2) / 0.04) * erf(2.0 * y)")
        _ = e_hot(0.3, 0.4)
        @test (@allocated e_hot(0.3, 0.4)) == 0
        vals_thr = Vector{Float64}(undef, 256)
        Threads.@threads for i in 1:256
            xi = i / 256.0
            vals_thr[i] = e_hot(xi, 1.0 - xi)
        end
        for i in 1:256
            xi = i / 256.0
            @test vals_thr[i] == e_hot(xi, 1.0 - xi)
        end

        # Security & syntax guards (no code injection, unknown idents, arity, etc.)
        @test_throws ArgumentError parse_math_expr("")
        @test_throws ArgumentError parse_math_expr("   ")
        @test_throws ArgumentError parse_math_expr("run(`ls`)")
        @test_throws ArgumentError parse_math_expr("eval(x)")
        @test_throws ArgumentError parse_math_expr("Base.exit(0)")
        @test_throws ArgumentError parse_math_expr("x; y")
        @test_throws ArgumentError parse_math_expr("sin(x, y)")
        @test_throws ArgumentError parse_math_expr("clamp(x, 0.0)")
        @test_throws ArgumentError parse_math_expr("foo + 1")
        @test_throws ArgumentError parse_math_expr("(x + y")
        @test_throws ArgumentError parse_math_expr("x + y)")
        @test_throws ArgumentError parse_math_expr("1e")
    end

    # ------------------------------------------------------------------
    # (b) TOML v2 sections & lossless MathExpr round-trip
    # ------------------------------------------------------------------
    @testset "(b) TOML v2 sections, expression fields & round-trip" begin
        card_str = """
        [meta]
        name = "x4_full_v2_card"
        description = "Tests math expressions and all Stage X4 TOML sections"
        schema_version = 1

        [geometry]
        type = "CartesianBox"
        Lx = 1.0

        [mesh]
        p = 2
        pressure = "continuous"
        maxlevel = 2
        cells_x = 4
        cells_y = 4
        uniform_level = 0

        [scales]
        D = 2.89e6
        rho0 = 3300.0
        g = 9.81
        alpha = 3.0e-5
        cp = 1250.0
        k = 4.0
        dT = 2500.0
        T_surf = 300.0
        eta0 = 1.0e21

        [physics]
        Ra = 1.0e3
        H = 0.0
        bc = "free"
        wall_bc = ["free", "free", "free", "rigid"]
        eta_multiplier = "1.0 + 0.5 * exp(-((x - 0.5)^2 + (y - 0.5)^2) / 0.05)"
        H_fun = "0.2 * exp(-t) * (1.0 + 0.1 * sin(pi * x))"
        k_fun = "1.0 + 0.2 * y"
        wall_u = ["", "", "", "0.1 * sin(pi * x) * (1.0 + 0.5 * t)"]

        [rheology]
        eta_law = "const"
        eta_const = 1.0

        [initial_condition]
        theta_expr = "0.05 * sin(pi * y) * cos(pi * x)"
        porosity_expr = "0.005 + 0.005 * exp(-((x - 0.5)^2 + (y - 0.3)^2) / 0.04)"
        volatile_expr = "0.1 * (1.0 - 0.5 * y)"
        dg_exprs = ["y < 0.4 ? 1.0 : 0.0"]

        [dg_fields]
        names = ["basalt"]
        bounds = [0.0, 1.0]
        dg_cfl = 0.4
        dg_limit = true

        [core_cooling]
        C_core = 2.5
        T_cmb0 = 1.0
        T_cmb_min = 0.2
        Q_rad0 = 0.05
        half_life = 1.0
        geom_factor = 1.0

        [melting]
        L_melt = 6.0e5
        alpha_melt = 20.0
        X_H2O = 0.05

        [two_phase]
        mode = "split"
        k0 = 1.0
        n_perm = 3.0
        eta_f = 1.0
        eta_s = 1.0
        phi_min = 1.0e-4
        phi_max = 0.25
        drho_melt = 10.0
        alpha_melt = 5.0
        porosity_scheme = "cn"
        porosity_ev = 0.25
        porosity_clamp = [0.0, 0.25]
        melt_heat_advection = true
        volatile_D = 0.02
        gamma_fun = "1.0e-3 * exp(-t) * step(0.2, y)"
        substeps = 1

        [postprocess]
        output_dir = "x4_out"
        vtu_every = 1
        vtu_mode = "auto"
        vtu_encoding = "binary"
        xdmf_every = 2
        pvd = true
        csv_history = true
        depth_profile_every = 1
        depth_profile_nz = 8
        geodynamics_every = 1
        write_final = true

        [driver]
        dt0 = 1.0e-3
        maxsteps = 2
        linear = "direct"
        verbose = false
        """

        c1 = parse_toml_card(card_str)
        @test c1.params.eta_multiplier isa MathExpr2
        @test c1.params.H_fun isa MathExpr3
        @test c1.params.k_fun isa MathExpr2
        @test c1.params.wall_u[4] isa MathExpr3
        @test c1.params.wall_u[1] === nothing
        @test c1.initial_condition.theta_expr isa MathExpr2
        @test c1.initial_condition.porosity_expr isa MathExpr2
        @test c1.initial_condition.volatile_expr isa MathExpr2
        @test length(c1.initial_condition.dg_exprs) == 1
        @test c1.core_cooling isa CoreCoolingModel && c1.core_cooling.C_core == 2.5
        @test c1.melting !== nothing && c1.melting.model isa KatzMeltingModel && c1.melting.X_H2O == 0.05
        @test c1.two_phase isa TwoPhaseModel && c1.two_phase.mode === :split && c1.two_phase.gamma_fun isa MathExpr3
        @test c1.postprocess isa PostprocessConfig && c1.postprocess.depth_profile_nz == 8

        # Lossless save -> load round-trip
        mktempdir() do dir
            p_out = joinpath(dir, "x4_roundtrip.toml")
            save_toml_card(p_out, c1)
            c2 = load_toml_card(p_out)
            @test c2.params.eta_multiplier == c1.params.eta_multiplier
            @test c2.params.H_fun == c1.params.H_fun
            @test c2.params.k_fun == c1.params.k_fun
            @test c2.params.wall_u == c1.params.wall_u
            @test c2.initial_condition == c1.initial_condition
            @test c2.core_cooling == c1.core_cooling
            @test c2.melting.X_H2O == c1.melting.X_H2O
            @test c2.melting.model.alpha_melt == c1.melting.model.alpha_melt
            @test c2.two_phase.mode == c1.two_phase.mode
            @test c2.two_phase.gamma_fun == c1.two_phase.gamma_fun
            @test c2.postprocess == c1.postprocess

            # Opaque closures still refused unless ignore_closures=true
            tp_opaque = TwoPhaseModel(xi_fun=(x, y, phi) -> 1.0)
            @test_throws ArgumentError save_toml_card(joinpath(dir, "bad_tp.toml"),
                                                      Params(); two_phase=tp_opaque)
            save_toml_card(joinpath(dir, "ok_tp.toml"), Params();
                           two_phase=tp_opaque, ignore_closures=true)
            @test isfile(joinpath(dir, "ok_tp.toml"))
        end

        # Strict refusal guards on new sections
        @test_throws ArgumentError parse_toml_card("[initial_condition]\ntheta_expr = \"x\"\nT_expr = \"y\"\n")
        @test_throws ArgumentError parse_toml_card("[initial_condition]\nbogus = \"1\"\n")
        @test_throws ArgumentError parse_toml_card("[core_cooling]\nbogus = 1.0\n")
        @test_throws ArgumentError parse_toml_card("[melting]\nbogus = 1.0\n")
        @test_throws ArgumentError parse_toml_card("[two_phase]\nbogus = 1.0\n")
        @test_throws ArgumentError parse_toml_card("[postprocess]\nbogus = 1\n")
        @test_throws ArgumentError parse_toml_card("[physics]\nk_fun = \"1.0 + t\"\n")
    end

    # ------------------------------------------------------------------
    # (c) Quadrature-weighted depth profiles & CSV writers (AMR + mapped)
    # ------------------------------------------------------------------
    @testset "(c) Quadrature-weighted semquad_depth_profile & CSV writers" begin
        # Non-uniform 2:1 AMR CartesianBox
        qt = Quadtree(3; cells_x=2, cells_y=2)
        refine!(qt, (0, 0, 0))
        balance!(qt)
        sq = make_semquad(qt, 2)
        f_const = fill(3.25, sq.N)
        f_lin = Float64[2.0 + 4.0 * y for (_, y) in sq.coords]
        ux = Float64[0.5 * y for (_, y) in sq.coords]
        uz = zeros(Float64, sq.N)
        prof = semquad_depth_profile(sq, qt, (c=f_const, lin=f_lin, speed=(ux, uz)); nz=8)
        @test length(prof.h_mid) == 8
        @test abs(sum(prof.measure) - total_measure(sq.geom, sq)) < 1e-13
        @test all(b -> abs(prof.stats["c"].mean[b] - 3.25) < 1e-13, 1:8)
        @test all(b -> abs(prof.stats["c"].rms[b] - 3.25) < 1e-13, 1:8)
        @test all(b -> abs(prof.stats["lin"].mean[b] - (2.0 + 4.0 * prof.h_mid[b])) < 1e-12, 1:8)
        @test all(b -> abs(prof.stats["speed"].mean[b] - 0.5 * prof.h_mid[b]) < 1e-12, 1:8)

        # Mapped PolarAnnulus & AxisymmetricShell
        g_ann = PolarAnnulus(1.22, 2.22, 0.5 * pi; seam=:wall)
        qt_a = Quadtree(2; cells_x=2, cells_y=2)
        sq_a = make_semquad(qt_a, 2; geom=g_ann)
        prof_a = semquad_depth_profile(sq_a, qt_a, (c=fill(2.5, sq_a.N),); nz=6)
        @test abs(sum(prof_a.measure) - total_measure(g_ann, sq_a)) / total_measure(g_ann, sq_a) < 1e-12
        @test all(b -> abs(prof_a.stats["c"].mean[b] - 2.5) < 1e-13, 1:6)

        g_ax = AxisymmetricShell(1.22, 2.22; phi_min=-0.25 * pi, phi_max=0.25 * pi)
        sq_ax = make_semquad(qt_a, 2; geom=g_ax)
        prof_ax = semquad_depth_profile(sq_ax, qt_a, (c=fill(1.75, sq_ax.N),); nz=6)
        @test abs(sum(prof_ax.measure) - total_measure(g_ax, sq_ax)) / total_measure(g_ax, sq_ax) < 1e-11
        @test all(b -> abs(prof_ax.stats["c"].mean[b] - 1.75) < 1e-13, 1:6)

        mktempdir() do dir
            pcsv = write_depth_profile_csv(joinpath(dir, "prof.csv"), prof)
            lines = readlines(pcsv)
            @test length(lines) == 9
            @test startswith(lines[1], "h,depth,measure,c_mean,c_rms,c_min,c_max")
        end
    end

    # ------------------------------------------------------------------
    # (d) End-to-end declarative run_toml_card & postprocess artifacts
    # ------------------------------------------------------------------
    @testset "(d) End-to-end run_toml_card with expressions, physics & postprocess" begin
        mktempdir() do dir
            card_path = joinpath(dir, "x4_demo.toml")
            out_dir = joinpath(dir, "run_out")
            open(card_path, "w") do io
                write(io, """
                [meta]
                name = "x4_e2e_declarative"
                schema_version = 1

                [geometry]
                type = "CartesianBox"
                Lx = 1.0

                [mesh]
                p = 2
                maxlevel = 2
                cells_x = 4
                cells_y = 4
                uniform_level = 0

                [physics]
                Ra = 5.0e2
                bc = "free"
                eta_multiplier = "1.0 + 0.25 * cos(pi * x)"
                H_fun = "0.1 * exp(-t)"
                k_fun = "1.0 + 0.1 * y"

                [rheology]
                eta_law = "const"
                eta_const = 1.0

                [initial_condition]
                theta_expr = "0.05 * sin(pi * y) * cos(pi * x)"
                porosity_expr = "0.01 * (1.0 + 0.2 * sin(pi * y))"
                dg_exprs = ["y < 0.5 ? 1.0 : 0.0"]

                [dg_fields]
                names = ["crust"]
                bounds = [0.0, 1.0]

                [core_cooling]
                C_core = 2.0
                T_cmb0 = 1.0
                T_cmb_min = 0.2

                [two_phase]
                mode = "split"
                k0 = 1.0
                n_perm = 3.0
                eta_f = 1.0
                eta_s = 1.0
                phi_min = 1.0e-4
                phi_max = 0.25
                drho_melt = 5.0
                porosity_scheme = "cn"
                porosity_ev = 0.2

                [postprocess]
                output_dir = "default_out"
                vtu_every = 1
                xdmf_every = 2
                pvd = true
                csv_history = true
                depth_profile_every = 1
                depth_profile_nz = 6
                geodynamics_every = 1
                write_final = true

                [driver]
                dt0 = 1.0e-3
                tstop = 1.0
                maxsteps = 2
                linear = "direct"
                verbose = false
                """)
            end

            out = run_toml_card(card_path; output_dir=out_dir)
            res = out.result
            arts = out.artifacts
            @test res.steps == 2
            @test all(isfinite, res.theta) && all(isfinite, res.ux) && all(isfinite, res.uz)
            @test res.T_cmb !== nothing && res.T_cmb < 1.0
            @test res.porosity !== nothing && all(isfinite, res.porosity)
            @test res.dg_fields !== nothing && length(res.dg_fields) == 1

            @test isfile(arts.history_csv)
            @test length(readlines(arts.history_csv)) == 3 # header + 2 steps
            @test isfile(arts.pvd_file)
            @test occursin("vtu/step_000001.vtu", read(arts.pvd_file, String))
            @test occursin("vtu/step_000002.vtu", read(arts.pvd_file, String))
            @test length(arts.vtu_files) == 2 && all(isfile, arts.vtu_files)
            @test isfile(arts.xdmf_series) && length(arts.xdmf_files) == 1
            @test length(arts.profile_files) == 2 && all(isfile, arts.profile_files)
            @test isfile(arts.geodynamics_csv) && length(readlines(arts.geodynamics_csv)) == 3
        end
    end

    # ------------------------------------------------------------------
    # (e) Unified CLI scripts/quast.jl (validate, run, inspect, export)
    # ------------------------------------------------------------------
    @testset "(e) Unified scripts/quast.jl CLI subcommands" begin
        cli_mod = Module(:QuaSTCLITestMod)
        cli_path = normpath(joinpath(@__DIR__, "..", "scripts", "quast.jl"))
        Base.include(cli_mod, cli_path)

        mktempdir() do dir
            card_path = joinpath(dir, "cli_card.toml")
            ckpt_path = joinpath(dir, "cli_ckpt.h5")
            out_dir = joinpath(dir, "cli_out")
            vtu_out = joinpath(dir, "exported.vtu")
            xdmf_out = joinpath(dir, "exported.xdmf")

            open(card_path, "w") do io
                write(io, """
                [meta]
                name = "cli_smoke"
                schema_version = 1

                [geometry]
                type = "CartesianBox"
                Lx = 1.0

                [mesh]
                p = 2
                maxlevel = 2
                cells_x = 3
                cells_y = 3

                [physics]
                Ra = 1.0e2
                bc = "free"

                [rheology]
                eta_law = "expT"
                deta_T = 1.0

                [initial_condition]
                theta_expr = "0.02 * sin(pi * y) * cos(pi * x)"

                [driver]
                dt0 = 1.0e-3
                tstop = 1.0
                maxsteps = 2
                linear = "direct"
                verbose = false
                """)
            end

            @test redirect_stdout(devnull) do
                cli_mod.main(["--help"])
            end == 0
            @test redirect_stdout(devnull) do
                cli_mod.main(["validate", card_path])
            end == 0
            @test redirect_stdout(devnull) do
                cli_mod.main(["inspect", card_path])
            end == 0
            @test redirect_stdout(devnull) do
                cli_mod.main(["run", card_path, "--out", out_dir, "--maxsteps", "1", "--quiet"])
            end == 0
            @test isfile(joinpath(out_dir, "history.csv"))

            # Save a checkpoint and exercise `inspect` + `export` (.vtu and .xdmf)
            out_sim = run_toml_card(card_path; maxsteps=1, checkpoint_path=ckpt_path,
                                    checkpoint_every=1)
            @test isfile(ckpt_path)
            @test redirect_stdout(devnull) do
                cli_mod.main(["inspect", ckpt_path])
            end == 0
            @test redirect_stdout(devnull) do
                cli_mod.main(["export", ckpt_path, vtu_out, "--ascii"])
            end == 0
            @test isfile(vtu_out) && occursin("UnstructuredGrid", read(vtu_out, String))
            @test redirect_stdout(devnull) do
                cli_mod.main(["export", ckpt_path, xdmf_out])
            end == 0
            @test isfile(xdmf_out) && occursin("Xdmf", read(xdmf_out, String))

            # Unknown subcommand returns non-zero
            @test redirect_stderr(devnull) do
                cli_mod.main(["bogus_cmd"])
            end == 1
        end
    end
end
