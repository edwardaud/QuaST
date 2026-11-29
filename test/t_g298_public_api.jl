# G298: public API boundary, stability tiers, Julia 1.11+ `public` (1.10-safe),
# 100% public docstring coverage, @ref/encoding hygiene, and docs/api.md sync.
using Test, QuaST

@testset "G298 public API boundary, docstrings and reference" begin
    # Include scripts/check_api.jl in an isolated module so its helpers and
    # renderer are exercised directly without polluting Main or running main().
    api_mod = Module(:G298ApiChecker)
    Base.include(api_mod, normpath(joinpath(@__DIR__, "..", "scripts", "check_api.jl")))

    # 1. Exact bijection between exported symbols and QuaST.API_TIERS.
    exps = api_mod.exported_symbols()
    pubs = api_mod.qualified_public_symbols()
    @test length(exps) >= 257
    @test length(pubs) >= 7
    @test isempty(intersect(Set(exps), Set(pubs)))

    expected_tiers = (:core, :geometry_physics, :advanced,
                      :diagnostics_state, :legacy_deprecated)
    @test keys(QuaST.API_TIERS) == expected_tiers

    tier_all = Symbol[]
    for k in expected_tiers
        syms = getproperty(QuaST.API_TIERS, k)
        @test !isempty(syms)
        append!(tier_all, syms)
    end
    @test length(tier_all) == length(unique(tier_all))
    @test Set(tier_all) == Set(exps)

    # Deprecated 0.2.x symbols remain exported in :legacy_deprecated.
    legacy = Set(QuaST.API_TIERS.legacy_deprecated)
    for dep in (:eta_of_T, :semstokes_eval, :semquad_plastic_strain_rate_field,
                :LAST_SEMSTOKES_LAGGED_REFACTOR)
        @test dep in legacy
        @test dep in Set(exps)
    end

    # 2. Julia 1.11+ native `public` visibility (while keeping 1.10 AST safety).
    if VERSION >= v"1.11"
        for s in exps
            @test Base.ispublic(QuaST, s)
            @test Base.isexported(QuaST, s)
        end
        for s in pubs
            @test Base.ispublic(QuaST, s)
            @test !Base.isexported(QuaST, s)
        end
        for priv in (:_run_semquad_simulation, :_restart_guard,
                     :_shift_ladder_solve, :SemQuadPressureCache)
            @test isdefined(QuaST, priv)
            @test !Base.ispublic(QuaST, priv)
            @test !Base.isexported(QuaST, priv)
        end
        # Mutation check on the Julia 1.10 AST compat guard: literal `public`
        # statements (valid on Julia 1.11+, ParseError on 1.10) must be caught,
        # while dynamic `Expr(:public, ...)` inside `@static if` must pass.
        @test api_mod._has_literal_public_expr(
            Meta.parseall("module M\n    public foo, bar\nend"))
        @test api_mod._has_literal_public_expr(
            Meta.parseall("public foo"))
        @test !api_mod._has_literal_public_expr(
            Meta.parseall("@static if VERSION >= v\"1.11.0-DEV.469\"\n" *
                          "    eval(Expr(:public, :foo))\nend"))
    end

    # 3. 100% docstring coverage + specific regression checks (IMP-004, IMP-030).
    meta = Base.Docs.meta(QuaST)
    for s in union(Set(exps), Set(pubs))
        @test haskey(meta, Base.Docs.Binding(QuaST, s))
    end
    mod_doc = api_mod._raw_doc_text(:QuaST)
    @test !occursin("JULIA_DESIGN.md", mod_doc)
    @test occursin("HDF5", mod_doc)

    # Regression check: semquad_amr_passes! and LAST_AMR_STATS each own their
    # own docstring (the former was previously misattached to LAST_AMR_STATS).
    amr_pass_doc = api_mod._raw_doc_text(:semquad_amr_passes!)
    amr_stats_doc = api_mod._raw_doc_text(:LAST_AMR_STATS)
    @test occursin("semquad_amr_passes!", amr_pass_doc)
    @test occursin("LAST_AMR_STATS", amr_stats_doc)
    @test !occursin("amr_cooldown", amr_stats_doc)

    # Regression check: face_pairs docstring has no form-feed corruption.
    fp_doc = api_mod._raw_doc_text(:face_pairs)
    @test !occursin('\f', fp_doc)
    @test occursin("face_pairs_logical", fp_doc)

    # 4. Runtime regression check (IMP-022): unbalanced normal wall velocity
    #    ArgumentError carries clean UTF-8 `∫∂Ω u·n dS = 0` (no GBK mojibake).
    qt = Quadtree(1)
    ss = make_semstokes(qt, 2)
    err = try
        solve_semquad_stokes_var(ss, qt, (x, y) -> 1.0,
                                 (x, y) -> 0.0, (x, y) -> 0.0,
                                 (x, y) -> 0.0, (x, y) -> 0.0;
                                 bc=:free, linear=:direct,
                                 wall_un=((x, y) -> 1.0, nothing, nothing, nothing))
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    msg = sprint(showerror, err)
    @test occursin("∫∂Ω u·n dS = 0", msg)
    @test !occursin(r"[\u4e00-\u9fff]", msg)

    # 5. Full check_api.jl verification (tiers, public, docs, @ref, encoding,
    #    Julia 1.10 AST compat, and docs/api.md byte-for-byte freshness).
    problems = api_mod.check_api_surface(; check_doc_file=true)
    @test isempty(problems)
end
