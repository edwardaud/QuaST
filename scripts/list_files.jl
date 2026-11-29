#!/usr/bin/env julia
# Regenerate the local, untracked file index: every file in the repository
# with the one line that says what it is. Run from the repository root:
#
#     julia --project=. scripts/list_files.jl

const ROOT = normpath(joinpath(@__DIR__, ".."))
const OUT = joinpath(ROOT, "docs", "dev", "FILES.md")

const DIRS = ["src", "test", "examples", "benchmarks", "docs", "scripts",
              "aspect_runs", "data", ".github"]
# Every regular file at the repository root, so a new one cannot be forgotten.
const ROOTFILES = sort([f for f in readdir(ROOT)
                        if isfile(joinpath(ROOT, f)) && !startswith(f, "out_julia")])

first_line(path) = try
    # A Markdown page is described by its title even when the title is one word;
    # source files are described by the first comment that says something.
    md = endswith(path, ".md")
    for l in Iterators.take(eachline(path), 14)
        t = strip(l)
        if startswith(t, "#") && !startswith(t, "#!")
            d = strip(t, '#')
            (md ? length(d) >= 3 : length(d) > 6) && return first(strip(d), 150)
        elseif md && !isempty(t) && !startswith(t, "```") && !startswith(t, "|")
            return first(strip(t), 150)
        end
    end
    m = match(r"\"\"\"\s*\n(.+)", read(path, String))
    m === nothing ? "source file" : first(strip(m.captures[1]), 150)
catch
    "unreadable"
end

files = String[]
for d in DIRS
    p = joinpath(ROOT, d)
    isdir(p) || continue
    for (root, _, fs) in walkdir(p)
        for f in fs
            rel = relpath(joinpath(root, f), ROOT)
            rel_posix = replace(rel, '\\' => '/')
            (occursin("out_julia", rel_posix) ||
             occursin("__pycache__", rel_posix) ||
             endswith(rel_posix, ".cov") ||
             endswith(rel_posix, ".pyc") ||
             basename(rel_posix) == ".DS_Store") && continue
            push!(files, rel_posix)
        end
    end
end
for f in ROOTFILES
    isfile(joinpath(ROOT, f)) && push!(files, f)
end
sort!(files)

isdatapath(rel) = any(e -> endswith(rel, e), (".h5", ".txt", ".prm"))

mkpath(dirname(OUT))
open(OUT, "w") do io
    println(io, "# Files in this repository\n")
    println(io, length(files), " files at this revision, each with the one line that says what it is.")
    println(io, "Regenerate with `julia --project=. scripts/list_files.jl`.\n")
    println(io, "| File | What it is |")
    println(io, "|---|---|")
    for rel in files
        p = joinpath(ROOT, rel)
        desc = isdatapath(rel) ? string(filesize(p), " bytes of data") :
               replace(first_line(p), '|' => '/')
        println(io, "| `", rel, "` | ", desc, " |")
    end
end
println("wrote ", OUT, " with ", length(files), " files")
