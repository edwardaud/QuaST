#!/usr/bin/env julia
# Deterministic stdlib-only public API reference generator and checker.
#
# Run from the repository root:
#
#     julia --project=. scripts/check_api.jl           # verify API & docs/api.md
#     julia --project=. scripts/check_api.jl --write   # regenerate docs/api.md
#
# What it checks:
#   1. Every exported symbol of `QuaST` is defined, unique, and mapped to
#      exactly one stability tier in `QuaST.API_TIERS`.
#   2. `QuaST.PUBLIC_QUALIFIED_SYMBOLS` are defined, unique, disjoint from
#      exports, and (on Julia 1.11+) declared `public` without being exported.
#   3. 100% docstring coverage across all exported and qualified-public symbols,
#      plus a non-stale `QuaST` module docstring.
#   4. Every `[`target`](@ref)` in exported/public docstrings resolves to an
#      exported or qualified-public symbol, and no docstring in `QuaST` carries
#      a syntax-broken `@ref` containing call parentheses or whitespace.
#   5. Encoding hygiene across `src/` and `test/`: no UTF-8 BOM (`U+FEFF`),
#      replacement char (`U+FFFD`), stray ASCII control chars, or CJK mojibake.
#   6. Julia 1.10 parse compatibility across `src/`: no literal `public` keyword
#      AST nodes (`Expr(:public, ...)` must be constructed dynamically inside
#      `@static if VERSION >= v"1.11.0-DEV.469"`).
#   7. `docs/api.md` matches the deterministically rendered reference.

using QuaST

const ROOT = normpath(joinpath(@__DIR__, ".."))
const API_DOC_PATH = joinpath(ROOT, "docs", "api.md")

const TIER_META = (
    (key=:core,
     heading="Tier 1: Core",
     stability="Stable in 0.2.x; breaking changes require a minor release and `CHANGELOG.md` entry."),
    (key=:geometry_physics,
     heading="Tier 2: Geometry and physics",
     stability="Stable in 0.2.x; geometry dispatch interface and physical constitutive closures."),
    (key=:advanced,
     heading="Tier 3: Advanced",
     stability="Supported for library extensions and verification; lower-level assembly, KOp, AMR and cache helpers."),
    (key=:diagnostics_state,
     heading="Tier 4: Diagnostics and state",
     stability="Constants, caches and process-global diagnostic `Ref`s (read-only after calls; not thread-safe across concurrent solves)."),
    (key=:legacy_deprecated,
     heading="Tier 5: Legacy and deprecated",
     stability="Kept exported across 0.2.x for backward compatibility; deprecated names follow a 1-minor-release removal window."),
)

const DEPRECATED_02X = (
    (sym=:eta_of_T, replacement="`eta_at(T, z, pr)`",
     note="Temperature-only legacy helper; `eta_at` handles all depth-dependent laws."),
    (sym=:semstokes_eval, replacement="`semquad_eval` on `ss.su` and `ss.sp`",
     note="Box-only legacy evaluator; `semquad_eval` supports both boxes and mapped geometries."),
    (sym=:semquad_plastic_strain_rate_field, replacement="`semquad_plastic_strain_rate`",
     note="Unused nodal wrapper; evaluate the pointwise rate directly at quadrature/query points."),
    (sym=:LAST_SEMSTOKES_LAGGED_REFACTOR, replacement="`SEMSTOKES_LAGGED_REFACTORS`",
     note="Unused boolean `Ref`; track the cumulative refactor counter across calls instead."),
)

function exported_symbols()
    all_pub = sort(filter(s -> s !== :QuaST, names(QuaST)))
    return VERSION >= v"1.11" ?
        filter(s -> Base.isexported(QuaST, s), all_pub) : all_pub
end

function qualified_public_symbols()
    return sort(collect(QuaST.PUBLIC_QUALIFIED_SYMBOLS))
end

function all_public_symbols()
    return sort(union(exported_symbols(), qualified_public_symbols()))
end

function _symbol_kind(sym::Symbol)
    val = getfield(QuaST, sym)
    if val isa DataType || val isa UnionAll
        return "type"
    elseif val isa Function
        return "function"
    elseif val isa Base.RefValue || sym in (:LOCAL_BALANCE, :SEMQUAD_MG_LEVEL_STATS)
        return "state / Ref"
    else
        return "constant"
    end
end

function _raw_doc_text(sym::Symbol)
    meta = Base.Docs.meta(QuaST)
    b = Base.Docs.Binding(QuaST, sym)
    haskey(meta, b) || return ""
    md = meta[b]
    parts = String[]
    for sig in md.order
        ds = md.docs[sig]
        push!(parts, join(ds.text, "\n"))
    end
    return join(parts, "\n\n")
end

function _balance_backticks(s::AbstractString)
    str = String(s)
    return iseven(count(==('`'), str)) ? str : str * "`"
end

function _escape_table_text(s::AbstractString)
    str = String(s)
    # Replace Documenter `@ref` links with inline code spans, merging adjacent
    # inline code like ``[`f`](@ref)`(x)` `` cleanly into `` `f(x)` ``.
    str = replace(str, r"\[`([^`]+)`\]\(@ref\)`([^`]+)`" => s"`\1\2`")
    str = replace(str, r"\[`([^`]+)`\]\(@ref\)" => s"`\1`")
    # Strip bold emphasis so table truncation never leaves dangling `**`.
    str = replace(str, "**" => "")
    # Collapse whitespace into single spaces.
    str = strip(replace(str, r"\s+" => " "))
    # Avoid literal pipe breaking Markdown tables.
    str = replace(str, "|" => "\\|")
    # Avoid bare `$` triggering math checks in check_docs.jl.
    str = replace(str, "\$" => "\\\$")
    return String(str)
end

function _first_sentence(text::String, maxchars::Int)
    in_bt = false
    n = lastindex(text)
    i = firstindex(text)
    while i <= n
        c = text[i]
        if c == '`'
            in_bt = !in_bt
        elseif !in_bt && (c == '.' || c == '!' || c == '?')
            prefix = text[1:i]
            # Skip common abbreviations like `e.g.` and `i.e.`.
            if !endswith(prefix, "e.g.") && !endswith(prefix, "i.e.")
                ni = nextind(text, i)
                at_end = ni > n
                followed_by_cap = !at_end && text[ni] == ' ' &&
                    (nextind(text, ni) <= n && isuppercase(text[nextind(text, ni)]))
                if (at_end || followed_by_cap) && length(prefix) >= 25 && length(prefix) <= maxchars
                    return prefix
                end
            end
        end
        i = nextind(text, i)
    end
    return nothing
end

function first_doc_summary(sym::Symbol; maxchars::Int=180)
    raw = _raw_doc_text(sym)
    isempty(strip(raw)) && return "(undocumented)"
    lines = split(replace(raw, "\r\n" => "\n"), '\n')
    para = String[]
    in_fence = false
    started = false
    for line in lines
        s = strip(line)
        if startswith(s, "```")
            in_fence = !in_fence
            started && break
            continue
        end
        in_fence && continue
        if !started
            # Skip blank lines and indented signature blocks before the prose.
            isempty(s) && continue
            (startswith(line, "    ") || startswith(line, "\t")) && continue
            started = true
            push!(para, s)
        else
            # End at blank line, heading, indented block, table, or list item.
            if isempty(s) || startswith(line, "    ") || startswith(line, "\t") ||
               startswith(s, "#") || startswith(s, "|") ||
               startswith(s, "- ") || startswith(s, "* ")
                break
            end
            push!(para, s)
        end
    end
    text = _escape_table_text(join(para, " "))
    isempty(text) && return "(see docstring)"
    # Prefer the first complete sentence when it fits; otherwise truncate cleanly.
    if length(text) > maxchars
        sent = _first_sentence(text, maxchars)
        if sent !== nothing
            text = _balance_backticks(sent)
        else
            cut = first(text, maxchars - 1)
            sp = findlast(' ', cut)
            if sp !== nothing && sp > div(maxchars, 2)
                cut = cut[1:prevind(cut, sp)]
            end
            text = _balance_backticks(rstrip(cut)) * "…"
        end
    end
    return text
end

function render_api_markdown()
    exps = exported_symbols()
    pubs = qualified_public_symbols()
    io = IOBuffer()
    println(io, "# Public API Reference")
    println(io)
    println(io, "This page is generated deterministically from the live `QuaST` module and")
    println(io, "docstrings by `julia --project=. scripts/check_api.jl --write` and verified by")
    println(io, "`scripts/check_api.jl` and gate `G298`. Do not hand-edit this file.")
    println(io)
    println(io, "## Stability tiers and compatibility")
    println(io)
    println(io, "All ", length(exps), " historical exports remain exported across the `0.2.x` line")
    println(io, "so no existing caller breaks. Exports are partitioned into five explicit")
    println(io, "stability tiers in `QuaST.API_TIERS`, and ", length(pubs), " non-exported")
    println(io, "qualified-access bindings are listed in `QuaST.PUBLIC_QUALIFIED_SYMBOLS` and")
    println(io, "marked `public` on Julia 1.11+ (constructed dynamically via `Expr(:public, ...)`")
    println(io, "so `Project.toml` stays parse-compatible with Julia 1.10 with zero extra")
    println(io, "dependencies). Any binding outside `QuaST.API_TIERS` and")
    println(io, "`QuaST.PUBLIC_QUALIFIED_SYMBOLS` is internal and may change without notice.")
    println(io)
    println(io, "See [CONTRIBUTING.md](../CONTRIBUTING.md#versioning-and-deprecation) for the")
    println(io, "semantic-versioning and 1-minor-release deprecation rules, and")
    println(io, "[CHANGELOG.md](../CHANGELOG.md) for recorded deprecations and replacements.")
    println(io)
    println(io, "| Surface | Access | Count | Stability contract |")
    println(io, "|---|---|---:|---|")
    for t in TIER_META
        syms = getproperty(QuaST.API_TIERS, t.key)
        println(io, "| `:", t.key, "` (", t.heading, ") | `export` | ", length(syms), " | ", t.stability, " |")
    end
    println(io, "| Qualified `public` | `QuaST.<name>` | ", length(pubs),
            " | Documented qualified API (`Base.ispublic` on Julia 1.11+); not brought into scope by `using QuaST`. |")
    println(io)
    println(io, "## Deprecated in 0.2.x")
    println(io)
    println(io, "These symbols remain exported across `0.2.x` and are scheduled for removal")
    println(io, "after at least one minor release:")
    println(io)
    println(io, "| Deprecated symbol | Replacement | Reason |")
    println(io, "|---|---|---|")
    for d in DEPRECATED_02X
        println(io, "| `", d.sym, "` | ", d.replacement, " | ", d.note, " |")
    end
    println(io)
    println(io, "## Qualified public API (`QuaST.<name>`)")
    println(io)
    println(io, "| Symbol | Kind | Summary |")
    println(io, "|---|---|---|")
    for sym in pubs
        println(io, "| `QuaST.", sym, "` | ", _symbol_kind(sym), " | ", first_doc_summary(sym), " |")
    end
    for t in TIER_META
        syms = sort(collect(getproperty(QuaST.API_TIERS, t.key)))
        println(io)
        println(io, "## ", t.heading, " (`:", t.key, "`, ", length(syms), " exports)")
        println(io)
        println(io, t.stability)
        println(io)
        println(io, "| Symbol | Kind | Summary |")
        println(io, "|---|---|---|")
        for sym in syms
            println(io, "| `", sym, "` | ", _symbol_kind(sym), " | ", first_doc_summary(sym), " |")
        end
    end
    return String(take!(io))
end

function _has_literal_public_expr(ex)
    ex isa Expr || return false
    ex.head === :public && return true
    for arg in ex.args
        _has_literal_public_expr(arg) && return true
    end
    return false
end

function _jl_files_under(dir::AbstractString)
    out = String[]
    for (root, _, files) in walkdir(dir)
        for f in sort(files)
            endswith(f, ".jl") && push!(out, joinpath(root, f))
        end
    end
    sort!(out)
    return out
end

function check_encoding_hygiene(root::AbstractString=ROOT)
    problems = String[]
    ctrl_re = r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]"
    cjk_re = r"[\u4e00-\u9fff]"
    for sub in ("src", "test")
        for path in _jl_files_under(joinpath(root, sub))
            rel = relpath(path, root)
            raw = read(path, String)
            for (lineno, line) in enumerate(split(raw, '\n'))
                occursin('\ufeff', line) &&
                    push!(problems, "$rel:$lineno contains UTF-8 BOM (U+FEFF)")
                occursin('\ufffd', line) &&
                    push!(problems, "$rel:$lineno contains replacement char (U+FFFD)")
                occursin(ctrl_re, line) &&
                    push!(problems, "$rel:$lineno contains unexpected ASCII control character")
                occursin(cjk_re, line) &&
                    push!(problems, "$rel:$lineno contains unexpected CJK/mojibake character")
            end
        end
    end
    return problems
end

function check_julia110_public_compat(root::AbstractString=ROOT)
    problems = String[]
    for path in _jl_files_under(joinpath(root, "src"))
        rel = relpath(path, root)
        src = read(path, String)
        ast = Meta.parseall(src; filename=rel)
        if ast isa Expr && any(a -> a isa Expr && a.head === :error, ast.args)
            push!(problems, "$rel failed Meta.parseall")
        elseif _has_literal_public_expr(ast)
            push!(problems, "$rel contains literal `public` syntax (breaks Julia 1.10 parser; use `Expr(:public, ...)` inside `@static if VERSION >= v\"1.11.0-DEV.469\"`)")
        end
    end
    return problems
end

function check_api_surface(; check_doc_file::Bool=true, root::AbstractString=ROOT)
    problems = String[]
    exps = exported_symbols()
    pubs = qualified_public_symbols()
    exp_set = Set(exps)
    pub_set = Set(pubs)
    allowed = union(exp_set, pub_set)

    # 1. Every exported and qualified-public symbol must be defined.
    for s in sort(collect(allowed))
        isdefined(QuaST, s) || push!(problems, "public/exported symbol `$s` is not defined in QuaST")
    end

    # 2. Exact bijection between exports and QuaST.API_TIERS.
    tier_list = Symbol[]
    seen = Set{Symbol}()
    for t in TIER_META
        if !hasproperty(QuaST.API_TIERS, t.key)
            push!(problems, "QuaST.API_TIERS missing tier :$(t.key)")
            continue
        end
        for s in getproperty(QuaST.API_TIERS, t.key)
            if s in seen
                push!(problems, "symbol `$s` appears more than once in QuaST.API_TIERS")
            end
            push!(seen, s)
            push!(tier_list, s)
        end
    end
    for s in sort(collect(setdiff(exp_set, seen)))
        push!(problems, "exported symbol `$s` is missing from QuaST.API_TIERS")
    end
    for s in sort(collect(setdiff(seen, exp_set)))
        push!(problems, "QuaST.API_TIERS symbol `$s` is not exported")
    end

    # 3. Disjointness of exports vs qualified public, and Julia 1.11+ Base.ispublic.
    for s in sort(collect(intersect(exp_set, pub_set)))
        push!(problems, "symbol `$s` is both exported and in PUBLIC_QUALIFIED_SYMBOLS")
    end
    if VERSION >= v"1.11"
        names_pub = Set(filter(s -> s !== :QuaST, names(QuaST)))
        for s in sort(collect(setdiff(names_pub, allowed)))
            push!(problems, "names(QuaST) includes unlisted public symbol `$s`")
        end
        for s in sort(collect(setdiff(allowed, names_pub)))
            push!(problems, "public/exported symbol `$s` missing from names(QuaST)")
        end
        for s in exps
            (Base.ispublic(QuaST, s) && Base.isexported(QuaST, s)) ||
                push!(problems, "exported symbol `$s` failed ispublic/isexported check")
        end
        for s in pubs
            (Base.ispublic(QuaST, s) && !Base.isexported(QuaST, s)) ||
                push!(problems, "qualified public symbol `$s` must be public and not exported")
        end
        for priv in (:_run_semquad_simulation, :_restart_guard,
                     :_shift_ladder_solve, :SemQuadPressureCache)
            if isdefined(QuaST, priv) && (Base.ispublic(QuaST, priv) || Base.isexported(QuaST, priv))
                push!(problems, "internal symbol `$priv` leaked into public API")
            end
        end
    end

    # 4. Module docstring sanity & 100% public/exported docstring coverage.
    meta = Base.Docs.meta(QuaST)
    mod_doc = _raw_doc_text(:QuaST)
    if isempty(strip(mod_doc))
        push!(problems, "module QuaST has no docstring")
    else
        occursin("JULIA_DESIGN.md", mod_doc) &&
            push!(problems, "module QuaST docstring still references deleted JULIA_DESIGN.md")
        occursin("HDF5", mod_doc) ||
            push!(problems, "module QuaST docstring does not mention HDF5 dependency")
    end
    for s in sort(collect(allowed))
        b = Base.Docs.Binding(QuaST, s)
        if !haskey(meta, b) || isempty(strip(_raw_doc_text(s)))
            push!(problems, "public/exported symbol `$s` has no docstring")
        end
    end

    # 5. @ref integrity (public docstrings point only to public/exported targets;
    #    no docstring anywhere in QuaST has syntax-broken @ref).
    ref_re = r"\[`([^`]+)`\]\(@ref\)"
    for s in sort(collect(allowed))
        raw = _raw_doc_text(s)
        for m in eachmatch(ref_re, raw)
            tgt = m.captures[1]
            if !(Symbol(tgt) in allowed)
                push!(problems, "public docstring `$s` has non-public @ref target `$tgt`")
            end
        end
    end
    for (b, md) in meta
        b isa Base.Docs.Binding || continue
        for (sig, ds) in md.docs
            raw = join(ds.text, "\n")
            for m in eachmatch(ref_re, raw)
                tgt = m.captures[1]
                if occursin("(", tgt) || occursin(" ", tgt)
                    push!(problems, "docstring $(b.var) ($sig) has syntax-broken @ref target `$tgt`")
                end
            end
        end
    end

    # 6. Encoding hygiene & Julia 1.10 parse compatibility.
    append!(problems, check_encoding_hygiene(root))
    append!(problems, check_julia110_public_compat(root))

    # 7. docs/api.md freshness.
    if check_doc_file
        api_path = joinpath(root, "docs", "api.md")
        if !isfile(api_path)
            push!(problems, "docs/api.md does not exist (run `julia --project=. scripts/check_api.jl --write`)")
        else
            actual = replace(read(api_path, String), "\r\n" => "\n")
            expected = render_api_markdown()
            if actual != expected
                push!(problems, "docs/api.md is out of date (run `julia --project=. scripts/check_api.jl --write`)")
            end
        end
    end

    return problems
end

function main(args::Vector{String}=ARGS)
    if "--write" in args
        content = render_api_markdown()
        write(API_DOC_PATH, content)
        problems = check_api_surface(; check_doc_file=true)
        if isempty(problems)
            println("api: wrote docs/api.md (", length(exported_symbols()),
                    " exported, ", length(qualified_public_symbols()),
                    " qualified public; 100% documented)")
            return 0
        else
            foreach(println, problems)
            println("\n", length(problems), " problem(s)")
            return 1
        end
    elseif isempty(args) || args == ["--check"]
        problems = check_api_surface(; check_doc_file=true)
        if isempty(problems)
            println("api: ok (", length(exported_symbols()),
                    " exported, ", length(qualified_public_symbols()),
                    " qualified public; 100% documented)")
            return 0
        else
            foreach(println, problems)
            println("\n", length(problems), " problem(s)")
            return 1
        end
    else
        println(stderr, "Usage: julia --project=. scripts/check_api.jl [--write|--check]")
        return 2
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(main(ARGS))
end
