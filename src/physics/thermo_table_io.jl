# ---------------------------------------------------------------------------
# 2. Unit & column-name classification helpers for Perple_X / HeFESTo / BurnMan
# ---------------------------------------------------------------------------

function _tt_pressure_scale(header::AbstractString)
    h = lowercase(header)
    if occursin("gpa", h)
        return 1.0e9
    elseif occursin("mpa", h)
        return 1.0e6
    elseif occursin("kbar", h)
        return 1.0e8
    elseif occursin("bar", h)
        return 1.0e5
    end
    return 1.0  # Pa
end

function _tt_velocity_scale(header::AbstractString)
    h = replace(lowercase(header), r"\s+" => "")
    if occursin("km/s", h) || occursin("km_s", h) || occursin("kms", h)
        return 1.0e3
    end
    return 1.0  # m/s
end

function _tt_temp_offset(header::AbstractString)
    h = replace(lowercase(header), r"\s+" => "")
    if occursin("(c)", h) || occursin("[c]", h) || occursin("degc", h) ||
       occursin(",c", h) || occursin("°c", h) || occursin("celsius", h)
        return 273.15
    end
    return 0.0  # K
end

# Classify a column header token into (:T, :P, :rho, :alpha, :cp, :vp, :vs, :other).
function _tt_classify_col(tok::AbstractString)
    h = lowercase(strip(tok))
    base = split(h, r"[\(\[\,\s]")[1]
    base_j = replace(strip(split(h, r"[\(\[\,]")[1]), r"\s+" => "_")
    if base in ("t", "temp", "temperature") || startswith(h, "t(") || startswith(h, "t,")
        return :T
    elseif base in ("p", "pres", "pressure") || startswith(h, "p(") || startswith(h, "p,")
        return :P
    elseif base in ("rho", "density") || startswith(h, "rho,") || startswith(h, "rho(")
        return :rho
    elseif base in ("alpha", "expansivity", "thermal_expansivity") ||
           base_j in ("thermal_expansivity",) ||
           startswith(h, "alpha,") || startswith(h, "alpha(")
        return :alpha
    elseif base in ("cp", "c_p", "heat_capacity", "specific_heat") ||
           base_j in ("heat_capacity", "specific_heat") ||
           startswith(h, "cp,") || startswith(h, "cp(")
        return :cp
    elseif base in ("vp", "v_p", "p_wave_velocity") ||
           base_j in ("p_wave_velocity",) ||
           startswith(h, "vp,") || startswith(h, "vp(")
        return :vp
    elseif base in ("vs", "v_s", "s_wave_velocity") ||
           base_j in ("s_wave_velocity",) ||
           startswith(h, "vs,") || startswith(h, "vs(")
        return :vs
    end
    return :other
end

# Return `true` iff `line` contains a comma outside parentheses/brackets
# (`V4-P2-04`: avoids misclassifying whitespace headers like `T(K, abs)` as CSV).
function _tt_has_top_level_comma(line::AbstractString)::Bool
    depth = 0
    for c in line
        if c == '(' || c == '['
            depth += 1
        elseif c == ')' || c == ']'
            depth = max(depth - 1, 0)
        elseif c == ',' && depth == 0
            return true
        end
    end
    return false
end

# Split a header/data line by top-level comma (CSV) or top-level whitespace,
# keeping parenthesized unit annotations like `T(K, abs)` intact (`V4-P2-04`).
function _tt_split_tokens(line::AbstractString, is_csv::Bool)
    toks = String[]
    buf = IOBuffer()
    depth = 0
    if is_csv
        for c in line
            if c == '(' || c == '['
                depth += 1
                write(buf, c)
            elseif c == ')' || c == ']'
                depth = max(depth - 1, 0)
                write(buf, c)
            elseif c == ',' && depth == 0
                push!(toks, strip(String(take!(buf))))
            else
                write(buf, c)
            end
        end
        push!(toks, strip(String(take!(buf))))
        return toks
    end
    in_tok = false
    for c in line
        if c == '(' || c == '['
            depth += 1
            in_tok = true
            write(buf, c)
        elseif c == ')' || c == ']'
            depth = max(depth - 1, 0)
            in_tok = true
            write(buf, c)
        elseif isspace(c) && depth == 0
            if in_tok
                push!(toks, String(take!(buf)))
                in_tok = false
            end
        else
            in_tok = true
            write(buf, c)
        end
    end
    in_tok && push!(toks, String(take!(buf)))
    return toks
end

# Merge standalone parenthesized/bracketed unit tokens (e.g. `rho (kg/m3)`) or
# trailing-comma unit pairs (e.g. `rho, kg/m3`) into the preceding header token (`V5-P1-21`).
function _tt_merge_unit_tokens(toks::Vector{String})
    out = String[]
    for tok in toks
        if !isempty(out) && ((startswith(tok, '(') && endswith(tok, ')')) ||
                             (startswith(tok, '[') && endswith(tok, ']')))
            out[end] = out[end] * " " * tok
        elseif !isempty(out) && endswith(out[end], ',')
            out[end] = out[end] * tok
        else
            push!(out, tok)
        end
    end
    return out
end

# Merge well-known multi-word whitespace header tokens (e.g. `thermal expansivity (1/K)`,
# `heat capacity (J/kg/K)`, `specific heat (J/kg/K)`, `p wave velocity (m/s)`) (`V6-P1-13`).
function _tt_merge_multiword_tokens(toks::Vector{String})
    out = String[]
    i = 1
    nt = length(toks)
    while i <= nt
        t1 = lowercase(toks[i])
        if i + 1 <= nt
            t2 = lowercase(toks[i + 1])
            b2 = split(t2, r"[\(\[\,\s]")[1]
            if (t1 == "thermal" && b2 == "expansivity") ||
               (t1 == "heat" && b2 == "capacity") ||
               (t1 == "specific" && b2 == "heat")
                push!(out, toks[i] * " " * toks[i + 1])
                i += 2
                continue
            end
        end
        if i + 2 <= nt
            t2 = lowercase(toks[i + 1])
            b3 = split(lowercase(toks[i + 2]), r"[\(\[\,\s]")[1]
            if (t1 in ("p", "s") && t2 == "wave" && b3 == "velocity")
                push!(out, toks[i] * " " * toks[i + 1] * " " * toks[i + 2])
                i += 3
                continue
            end
        end
        push!(out, toks[i])
        i += 1
    end
    return out
end

@inline _tt_is_comment(s::AbstractString) = startswith(s, '#') || startswith(s, '%')

# Split fixed-width Perple_X `werami` header lines on `>= 2` consecutive spaces
# or tabs outside parentheses/brackets, preserving single internal spaces.
function _tt_split_wide_tokens(line::AbstractString)
    toks = String[]
    buf = IOBuffer()
    depth = 0
    spaces = 0
    in_tok = false
    for c in line
        if c == '(' || c == '['
            if spaces > 0 && in_tok
                write(buf, ' ')
                spaces = 0
            end
            depth += 1
            in_tok = true
            write(buf, c)
        elseif c == ')' || c == ']'
            if spaces > 0 && in_tok
                write(buf, ' ')
                spaces = 0
            end
            depth = max(depth - 1, 0)
            in_tok = true
            write(buf, c)
        elseif c == '\t' && depth == 0
            if in_tok
                push!(toks, strip(String(take!(buf))))
                in_tok = false
            end
            spaces = 0
        elseif c == ' ' && depth == 0
            if in_tok
                spaces += 1
                if spaces >= 2
                    push!(toks, strip(String(take!(buf))))
                    in_tok = false
                    spaces = 0
                end
            end
        else
            if spaces == 1 && in_tok
                write(buf, ' ')
            end
            spaces = 0
            in_tok = true
            write(buf, c)
        end
    end
    in_tok && push!(toks, strip(String(take!(buf))))
    return toks
end

function _tt_parse_perplex_headers(line::AbstractString, ncol::Int,
                                   path::AbstractString)
    s = strip(line)
    if occursin('\t', s)
        # Tab-separated header line (split on one or more tabs outside parens)
        toks = String[]
        buf = IOBuffer()
        depth = 0
        for c in s
            if c == '(' || c == '['
                depth += 1; write(buf, c)
            elseif c == ')' || c == ']'
                depth = max(depth - 1, 0); write(buf, c)
            elseif c == '\t' && depth == 0
                t = strip(String(take!(buf)))
                isempty(t) || push!(toks, t)
            else
                write(buf, c)
            end
        end
        t = strip(String(take!(buf)))
        isempty(t) || push!(toks, t)
        length(toks) == ncol && return toks
    end
    merged = _tt_merge_unit_tokens(_tt_split_tokens(s, false))
    length(merged) == ncol && return merged
    wide = _tt_split_wide_tokens(s)
    length(wide) == ncol && return wide
    throw(ArgumentError(
        "Perple_X .tab file $path declares $ncol columns on line 12, " *
        "but line 13 parsed into $(length(merged)) headers: $(join(merged, ", "))"))
end

# ---------------------------------------------------------------------------
# 3. Perple_X 13-line `.tab` parser
# ---------------------------------------------------------------------------

"""
    load_perplex_table(path::AbstractString) -> ThermoTable

Parse a Perple_X `werami` 13-line ASCII `.tab` lookup table into a SI
[`ThermoTable`](@ref).  Supports both `(T, P)` and `(P, T)` independent-variable
orderings and automatically converts pressure (`bar`, `kbar`, `MPa`, `GPa` -> Pa)
and seismic velocities (`km/s` -> m/s) to SI units.
"""
function load_perplex_table(path::AbstractString)
    isfile(path) || throw(ArgumentError("Perple_X table file not found: $path"))
    lines = readlines(path)
    length(lines) >= 14 ||
        throw(ArgumentError("Perple_X .tab file $path has fewer than 14 lines"))
    title = strip(lines[2])
    n_indep = tryparse(Int, strip(lines[3]))
    n_indep == 2 ||
        throw(ArgumentError("Perple_X .tab file $path must declare 2 independent variables on line 3 (got $(repr(lines[3])))"))

    v1_name = strip(lines[4])
    v1_min = parse(Float64, strip(lines[5]))
    v1_step = parse(Float64, strip(lines[6]))
    n1 = parse(Int, strip(lines[7]))

    v2_name = strip(lines[8])
    v2_min = parse(Float64, strip(lines[9]))
    v2_step = parse(Float64, strip(lines[10]))
    n2 = parse(Int, strip(lines[11]))

    ncol = parse(Int, strip(lines[12]))
    col_names = _tt_parse_perplex_headers(lines[13], ncol, path)

    k1 = _tt_classify_col(v1_name)
    k2 = _tt_classify_col(v2_name)
    ((k1 === :T && k2 === :P) || (k1 === :P && k2 === :T)) ||
        throw(ArgumentError("Perple_X .tab file $path independent variables must be (T, P) or (P, T) (got $v1_name, $v2_name)"))

    T_first = (k1 === :T)
    T_off = _tt_temp_offset(T_first ? v1_name : v2_name)
    P_scale = _tt_pressure_scale(T_first ? v2_name : v1_name)

    g1 = Float64[v1_min + (i - 1) * v1_step for i in 1:n1]
    g2 = Float64[v2_min + (j - 1) * v2_step for j in 1:n2]
    T_grid = T_first ? (g1 .+ T_off) : (g2 .+ T_off)
    P_grid = T_first ? (g2 .* P_scale) : (g1 .* P_scale)
    nT = length(T_grid); nP = length(P_grid)

    idx_rho = 0; idx_alpha = 0; idx_cp = 0; idx_vp = 0; idx_vs = 0
    vp_scale = 1.0; vs_scale = 1.0
    for (ci, cn) in enumerate(col_names)
        kind = _tt_classify_col(cn)
        if kind === :rho && idx_rho == 0
            idx_rho = ci
        elseif kind === :alpha && idx_alpha == 0
            idx_alpha = ci
        elseif kind === :cp && idx_cp == 0
            idx_cp = ci
        elseif kind === :vp && idx_vp == 0
            idx_vp = ci
            vp_scale = _tt_velocity_scale(cn)
        elseif kind === :vs && idx_vs == 0
            idx_vs = ci
            vs_scale = _tt_velocity_scale(cn)
        end
    end
    idx_rho > 0 && idx_alpha > 0 && idx_cp > 0 ||
        throw(ArgumentError("Perple_X .tab file $path must provide rho, alpha, and cp columns (headers: $(join(col_names, ", ")))"))

    rho = Matrix{Float64}(undef, nT, nP)
    alpha = Matrix{Float64}(undef, nT, nP)
    cp = Matrix{Float64}(undef, nT, nP)
    vp = fill(NaN, nT, nP)
    vs = fill(NaN, nT, nP)

    row_count = 0
    expected = n1 * n2
    for ln in @view(lines[14:end])
        s = strip(ln)
        isempty(s) && continue
        startswith(s, '#') && continue
        toks = split(s)
        length(toks) >= ncol ||
            throw(ArgumentError("Perple_X .tab file $path row $(row_count + 1) has $(length(toks)) values, expected >= $ncol"))
        row_count += 1
        row_count <= expected || break
        # Perple_X varies variable 1 fastest (inner index), variable 2 slowest.
        i1 = mod1(row_count, n1)
        i2 = fld(row_count - 1, n1) + 1
        iT = T_first ? i1 : i2
        iP = T_first ? i2 : i1
        rho[iT, iP] = parse(Float64, toks[idx_rho])
        alpha[iT, iP] = parse(Float64, toks[idx_alpha])
        cp[iT, iP] = parse(Float64, toks[idx_cp])
        idx_vp > 0 && (vp[iT, iP] = parse(Float64, toks[idx_vp]) * vp_scale)
        idx_vs > 0 && (vs[iT, iP] = parse(Float64, toks[idx_vs]) * vs_scale)
    end
    row_count == expected ||
        throw(ArgumentError("Perple_X .tab file $path has $row_count data rows, expected $n1 * $n2 = $expected"))

    return ThermoTable(isempty(title) ? basename(path) : title, :perplex,
                       T_grid, P_grid, rho, alpha, cp, vp, vs, String(path))
end

# ---------------------------------------------------------------------------
# 4. Generic HeFESTo / BurnMan CSV & ASCII parser + auto-detector
# ---------------------------------------------------------------------------

function _load_tabular_thermo(path::AbstractString, fmt::Symbol)
    lines = readlines(path)
    header_idx = 0
    header_line = ""
    for (idx, raw) in enumerate(lines)
        s = strip(raw)
        isempty(s) && continue
        if _tt_is_comment(s)
            # Commented header line (common in BurnMan/HeFESTo/MATLAB ASCII exports):
            cand = strip(lstrip(c -> c == '#' || c == '%', s))
            clow = lowercase(cand)
            if (occursin("rho", clow) || occursin("density", clow)) &&
               (occursin("cp", clow) || occursin("heat", clow) ||
                occursin("alpha", clow) || occursin("expansivity", clow))
                header_line = cand
                header_idx = idx
            end
            continue
        end
        # First non-comment line: either header or first numeric row (if header was commented).
        is_csv_cand = _tt_has_top_level_comma(s)
        toks = _tt_split_tokens(s, is_csv_cand)
        if !isempty(toks) && tryparse(Float64, toks[1]) === nothing
            header_line = s
            header_idx = idx
        end
        break
    end
    !isempty(header_line) ||
        throw(ArgumentError("Thermodynamic table $path has no recognizable column header (need T, P, rho, alpha, cp)"))

    # Detect delimiter from the first numeric data row when present (so
    # whitespace tables whose header uses comma-units like `T,K  P,GPa` are not
    # misclassified as CSV; `V6-P1-13`).
    first_data = ""
    for raw in @view(lines[(header_idx + 1):end])
        s = strip(raw)
        (isempty(s) || _tt_is_comment(s)) && continue
        first_data = s
        break
    end
    is_csv = isempty(first_data) ? _tt_has_top_level_comma(header_line) :
             _tt_has_top_level_comma(first_data)
    col_names = if is_csv
        _tt_split_tokens(header_line, true)
    else
        ncol_data = isempty(first_data) ? 0 : length(_tt_split_tokens(first_data, false))
        wide = _tt_split_wide_tokens(header_line)
        if ncol_data > 0 && length(wide) == ncol_data
            wide
        else
            _tt_merge_multiword_tokens(_tt_merge_unit_tokens(_tt_split_tokens(header_line, false)))
        end
    end
    idx_T = 0; idx_P = 0; idx_rho = 0; idx_alpha = 0; idx_cp = 0; idx_vp = 0; idx_vs = 0
    T_off = 0.0; P_scale = 1.0; vp_scale = 1.0; vs_scale = 1.0
    for (ci, cn) in enumerate(col_names)
        kind = _tt_classify_col(cn)
        if kind === :T && idx_T == 0
            idx_T = ci; T_off = _tt_temp_offset(cn)
        elseif kind === :P && idx_P == 0
            idx_P = ci; P_scale = _tt_pressure_scale(cn)
        elseif kind === :rho && idx_rho == 0
            idx_rho = ci
        elseif kind === :alpha && idx_alpha == 0
            idx_alpha = ci
        elseif kind === :cp && idx_cp == 0
            idx_cp = ci
        elseif kind === :vp && idx_vp == 0
            idx_vp = ci; vp_scale = _tt_velocity_scale(cn)
        elseif kind === :vs && idx_vs == 0
            idx_vs = ci; vs_scale = _tt_velocity_scale(cn)
        end
    end
    idx_T > 0 && idx_P > 0 && idx_rho > 0 && idx_alpha > 0 && idx_cp > 0 ||
        throw(ArgumentError("Thermodynamic table $path must provide T, P, rho, alpha, and cp columns (got $(join(col_names, ", ")))"))

    T_raw = Float64[]; P_raw = Float64[]
    rho_raw = Float64[]; alpha_raw = Float64[]; cp_raw = Float64[]
    vp_raw = Float64[]; vs_raw = Float64[]
    for raw in @view(lines[(header_idx + 1):end])
        s = strip(raw)
        isempty(s) && continue
        _tt_is_comment(s) && continue
        toks = _tt_split_tokens(s, is_csv)
        length(toks) >= max(idx_T, idx_P, idx_rho, idx_alpha, idx_cp, idx_vp, idx_vs) ||
            throw(ArgumentError("Thermodynamic table $path has a truncated row: $s"))
        push!(T_raw, parse(Float64, toks[idx_T]) + T_off)
        push!(P_raw, parse(Float64, toks[idx_P]) * P_scale)
        push!(rho_raw, parse(Float64, toks[idx_rho]))
        push!(alpha_raw, parse(Float64, toks[idx_alpha]))
        push!(cp_raw, parse(Float64, toks[idx_cp]))
        push!(vp_raw, idx_vp > 0 ? parse(Float64, toks[idx_vp]) * vp_scale : NaN)
        push!(vs_raw, idx_vs > 0 ? parse(Float64, toks[idx_vs]) * vs_scale : NaN)
    end

    T_grid = sort(unique(T_raw))
    P_grid = sort(unique(P_raw))
    nT = length(T_grid); nP = length(P_grid)
    length(T_raw) == nT * nP ||
        throw(ArgumentError("Thermodynamic table $path has $(length(T_raw)) rows, which does not form a complete $nT x $nP rectilinear (T, P) grid"))
    T_map = Dict{Float64,Int}(T_grid[i] => i for i in 1:nT)
    P_map = Dict{Float64,Int}(P_grid[j] => j for j in 1:nP)

    rho = fill(NaN, nT, nP)
    alpha = fill(NaN, nT, nP)
    cp = fill(NaN, nT, nP)
    vp = fill(NaN, nT, nP)
    vs = fill(NaN, nT, nP)
    @inbounds for k in eachindex(T_raw)
        i = T_map[T_raw[k]]
        j = P_map[P_raw[k]]
        rho[i, j] = rho_raw[k]
        alpha[i, j] = alpha_raw[k]
        cp[i, j] = cp_raw[k]
        vp[i, j] = vp_raw[k]
        vs[i, j] = vs_raw[k]
    end
    return ThermoTable(basename(path), fmt, T_grid, P_grid, rho, alpha, cp, vp, vs,
                       String(path))
end

"""
    load_thermo_table(path::AbstractString; format=:auto) -> ThermoTable

Load a 2-D `(T, P)` mineral-physics thermodynamic lookup table from disk into a
SI [`ThermoTable`](@ref).

`format` may be:
- `:auto` (default): auto-detects Perple_X 13-line `.tab` files vs HeFESTo /
  BurnMan CSV or whitespace-delimited ASCII tables;
- `:perplex`: force [`load_perplex_table`](@ref);
- `:hefesto` or `:csv`: parse a rectilinear CSV or whitespace-delimited ASCII
  table with column headers (`T`, `P`, `rho`, `alpha`, `cp`, optional `vp`/`vs`)
  and automatic unit conversion (`bar`/`kbar`/`MPa`/`GPa` -> Pa, `km/s` -> m/s).
"""
function load_thermo_table(path::AbstractString; format::Symbol=:auto)
    isfile(path) || throw(ArgumentError("Thermodynamic table file not found: $path"))
    format in (:auto, :perplex, :hefesto, :csv) ||
        throw(ArgumentError("load_thermo_table: format must be :auto, :perplex, :hefesto, or :csv (got :$format)"))
    if format === :perplex
        return load_perplex_table(path)
    elseif format === :hefesto || format === :csv
        return _load_tabular_thermo(path, format)
    end
    # Auto-detect: Perple_X `.tab` has `2` on line 3 and >= 14 lines with numeric
    # grid bounds on lines 5-7 & 9-11.
    lines = readlines(path)
    if length(lines) >= 14 &&
       tryparse(Int, strip(lines[3])) == 2 &&
       tryparse(Float64, strip(lines[5])) !== nothing &&
       tryparse(Int, strip(lines[7])) !== nothing &&
       tryparse(Int, strip(lines[11])) !== nothing &&
       tryparse(Int, strip(lines[12])) !== nothing
        return load_perplex_table(path)
    end
    # Skip leading comment/blank lines and ignore commas inside parenthesized/
    # bracketed units (`V5-P2-10`) when distinguishing CSV vs whitespace HeFESTo.
    is_csv = false
    for ln in lines
        s = strip(ln)
        (isempty(s) || startswith(s, '#') || startswith(s, '%')) && continue
        is_csv = _tt_has_top_level_comma(s)
        break
    end
    return _load_tabular_thermo(path, is_csv ? :csv : :hefesto)
end
