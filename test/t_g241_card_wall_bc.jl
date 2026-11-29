# G241: the realistic card parses, validates, forwards and prints the four
# per-wall environment knobs (CASE_WALL_BC, CASE_WALL_UN, CASE_WALL_T,
# CASE_WALL_TN).
#
# The card is included in an isolated module (its `main` is guarded by
# `abspath(PROGRAM_FILE) == @__FILE__`), so this gate exercises the real
# runtime parsing (`card_config`), `Params` construction (`make_params`), and
# header formatting (`format_card_header`) rather than matching source text.

using Test, QuaST

module _G241Card
    include(normpath(joinpath(@__DIR__, "..", "examples", "case_realistic_2d.jl")))
end

@testset "G241 the card wires per-wall knobs" begin
    # 1. Default (empty environment): historical all-:same / all-nothing card
    cfg0 = _G241Card.card_config(Dict{String,String}())
    pr0 = _G241Card.make_params(cfg0)
    hdr0 = _G241Card.format_card_header(cfg0, "smoke", cfg0.amr_every, 10,
                                        _G241Card.phases(cfg0))
    @test cfg0.wall_bc == (:same, :same, :same, :same)
    @test pr0.wall_bc == (:same, :same, :same, :same)
    @test pr0.wall_un == (nothing, nothing, nothing, nothing)
    @test pr0.wall_t == (nothing, nothing, nothing, nothing)
    @test pr0.wall_tn == (nothing, nothing, nothing, nothing)
    @test occursin("wall_bc=same,same,same,same", hdr0)
    @test occursin("wall_un=-,-,-,-", hdr0)
    @test occursin("wall_t=-,-,-,-", hdr0)
    @test occursin("wall_tn=-,-,-,-", hdr0)

    # 2. CASE_WALL_BC: valid mixed & :open tuples reach Params and the header;
    #    wrong arity and unknown tokens are rejected.
    cfg_bc = _G241Card.card_config(Dict("CASE_WALL_BC" => "rigid, free, free, rigid"))
    pr_bc = _G241Card.make_params(cfg_bc)
    @test pr_bc.wall_bc == (:rigid, :free, :free, :rigid)
    hdr_bc = _G241Card.format_card_header(cfg_bc, "smoke", cfg_bc.amr_every, 10,
                                          _G241Card.phases(cfg_bc))
    @test occursin("wall_bc=rigid,free,free,rigid", hdr_bc)

    @test_throws ArgumentError _G241Card.card_config(Dict("CASE_WALL_BC" => "free,free,free"))
    @test_throws ArgumentError _G241Card.card_config(Dict("CASE_WALL_BC" => "free,free,free,free,free"))
    @test_throws ArgumentError _G241Card.card_config(Dict("CASE_WALL_BC" => "free,free,free,nope"))
    @test_throws ArgumentError Params(wall_bc=(:free, :free, :free, :nope))

    # 3. CASE_WALL_UN (G258): valid entries become constant closures in Params
    #    and appear in the header; wrong arity and non-finite entries fail.
    cfg_un = _G241Card.card_config(Dict("CASE_WALL_UN" => "1.5, 1.5, , "))
    pr_un = _G241Card.make_params(cfg_un)
    @test pr_un.wall_un[1](0.2, 0.7) == 1.5
    @test pr_un.wall_un[2](0.2, 0.7) == 1.5
    @test pr_un.wall_un[3] === nothing && pr_un.wall_un[4] === nothing
    hdr_un = _G241Card.format_card_header(cfg_un, "smoke", cfg_un.amr_every, 10,
                                          _G241Card.phases(cfg_un))
    @test occursin("wall_un=1.5,1.5,-,-", hdr_un)

    @test_throws ArgumentError _G241Card.card_config(Dict("CASE_WALL_UN" => "1.0,2.0"))
    @test_throws ArgumentError _G241Card.card_config(Dict("CASE_WALL_UN" => "NaN,,,"))
    @test_throws ArgumentError _G241Card.card_config(Dict("CASE_WALL_UN" => ",Inf,,"))
    @test Params(wall_un=(nothing, nothing, nothing, (x, y) -> 2.0)).wall_un[4](0.0, 0.0) == 2.0
    @test Params().wall_un == (nothing, nothing, nothing, nothing)

    # 4. CASE_WALL_T (G259): tangential traction forwarded and printed; invalid
    #    arity/non-finite rejected, and :rigid + wall_t refused by make_params.
    cfg_t = _G241Card.card_config(Dict("CASE_WALL_T" => ",,,2.0"))
    pr_t = _G241Card.make_params(cfg_t)
    @test pr_t.wall_t[4](0.3, 1.0) == 2.0
    @test pr_t.wall_t[1] === nothing && pr_t.wall_t[2] === nothing && pr_t.wall_t[3] === nothing
    hdr_t = _G241Card.format_card_header(cfg_t, "smoke", cfg_t.amr_every, 10,
                                         _G241Card.phases(cfg_t))
    @test occursin("wall_t=-,-,-,2.0", hdr_t)

    @test_throws ArgumentError _G241Card.card_config(Dict("CASE_WALL_T" => "1.0"))
    @test_throws ArgumentError _G241Card.card_config(Dict("CASE_WALL_T" => ",,,NaN"))
    @test_throws ArgumentError _G241Card.make_params(
        _G241Card.card_config(Dict("CASE_WALL_BC" => "rigid,rigid,rigid,rigid",
                                   "CASE_WALL_T" => ",,,1.0")))
    @test Params(wall_t=(nothing, nothing, nothing, (x, y) -> 2.0)).wall_t[4](0.0, 0.0) == 2.0
    @test Params().wall_t == (nothing, nothing, nothing, nothing)

    # 5. CASE_WALL_TN (G261/G262): normal traction on an :open wall forwarded
    #    and printed; non-finite rejected; wall_tn on :free refused by make_params.
    cfg_tn = _G241Card.card_config(Dict("CASE_WALL_BC" => "free,free,free,open",
                                        "CASE_WALL_TN" => ",,,-0.75"))
    pr_tn = _G241Card.make_params(cfg_tn)
    @test pr_tn.wall_bc == (:free, :free, :free, :open)
    @test pr_tn.wall_tn[4](0.5, 1.0) == -0.75
    @test pr_tn.wall_tn[1] === nothing && pr_tn.wall_tn[2] === nothing && pr_tn.wall_tn[3] === nothing
    hdr_tn = _G241Card.format_card_header(cfg_tn, "smoke", cfg_tn.amr_every, 10,
                                          _G241Card.phases(cfg_tn))
    @test occursin("wall_bc=free,free,free,open", hdr_tn)
    @test occursin("wall_tn=-,-,-,-0.75", hdr_tn)

    @test_throws ArgumentError _G241Card.card_config(Dict("CASE_WALL_TN" => "1.0,2.0"))
    @test_throws ArgumentError _G241Card.card_config(Dict("CASE_WALL_TN" => ",,,-Inf"))
    @test_throws ArgumentError _G241Card.make_params(
        _G241Card.card_config(Dict("CASE_WALL_TN" => ",,,1.0")))
    @test Params(bc=:free, wall_bc=(:free, :free, :free, :open),
                 wall_tn=(nothing, nothing, nothing, (x, y) -> 2.0)).wall_tn[4](0.0, 0.0) == 2.0
    @test Params().wall_tn == (nothing, nothing, nothing, nothing)
end
