# Stage X4: Declarative postprocessors (quadrature-weighted horizontal/radial
# depth profiles, CSV history/geodynamics writers, automated VTU/PVD/XDMF
# cadence callback, and one-command `run_toml_card` driver).

function _pp_normalize_fields(sq::SemQuad, fields)
    out = Tuple{String,Any}[]
    pairs_in = if fields isa NamedTuple
        [(String(k), getproperty(fields, k)) for k in keys(fields)]
    elseif fields isa AbstractDict
        [(String(k), fields[k]) for k in sort(collect(keys(fields)); by=String)]
    elseif fields isa AbstractVector
        [(String(first(p)), last(p)) for p in fields]
    else
        throw(ArgumentError(
            "semquad_depth_profile: fields must be a NamedTuple, Dict, or vector of pairs"))
    end
    isempty(pairs_in) && throw(ArgumentError(
        "semquad_depth_profile: fields must be non-empty"))
    for (nm, val) in pairs_in
        isempty(nm) && throw(ArgumentError("semquad_depth_profile: field name must be non-empty"))
        if val isa AbstractVector{<:Real}
            length(val) == sq.N || throw(ArgumentError(
                "semquad_depth_profile: field \"$nm\" length ($(length(val))) must equal sq.N ($(sq.N))"))
            push!(out, (nm, Float64.(val)))
        elseif val isa Tuple && length(val) == 2 &&
               val[1] isa AbstractVector{<:Real} && val[2] isa AbstractVector{<:Real}
            length(val[1]) == sq.N && length(val[2]) == sq.N || throw(ArgumentError(
                "semquad_depth_profile: vector field \"$nm\" components must have length sq.N ($(sq.N))"))
            push!(out, (nm, (Float64.(val[1]), Float64.(val[2]))))
        else
            throw(ArgumentError(
                "semquad_depth_profile: field \"$nm\" must be a length-$(sq.N) vector or 2-tuple of vectors"))
        end
    end
    return out
end

"""
    semquad_depth_profile(sq::SemQuad, qt::Quadtree, fields; nz=32) -> NamedTuple

Compute quadrature-weighted horizontal/radial depth profiles of one or more
nodal fields binned into `nz` uniform layers spanning the physical height
coordinate `h = height(sq.geom, x, y)` (works identically on `CartesianBox`,
`FreeSurfaceBox`, `PolarAnnulus`, `FreeSurfaceAnnulus`, and
`AxisymmetricShell`, including 2:1 AMR meshes).

`fields` is a `NamedTuple`, `Dict`, or vector of `name => data` pairs where
each `data` is either a nodal scalar vector of length `sq.N` or a 2-tuple
`(vx, vy)` of nodal velocity components (whose speed `hypot(vx, vy)` is
profiled).

Returns a `NamedTuple` with:
- `h_mid::Vector{Float64}`: bin midpoint heights (`length == nz`),
- `depth_mid::Vector{Float64}`: bin midpoint depths `h_max - h_mid`,
- `bin_edges::Vector{Float64}`: `nz + 1` bin boundary heights,
- `measure::Vector{Float64}`: physical area/volume measure accumulated in each bin,
- `names::Vector{String}`: ordered field names,
- `stats::Dict{String,NamedTuple{(:mean,:rms,:min,:max),NTuple{4,Vector{Float64}}}}`:
  per-field quadrature-weighted `mean`, `rms`, `min`, and `max` per bin (`NaN`
  for any bin containing zero quadrature points).
"""
function semquad_depth_profile(sq::SemQuad, qt::Quadtree, fields; nz::Int=32)
    nz >= 1 || throw(ArgumentError("semquad_depth_profile: nz must be >= 1 (got $nz)"))
    flist = _pp_normalize_fields(sq, fields)
    nf = length(flist)
    g = sq.geom
    h_min = Inf
    h_max = -Inf
    @inbounds for i in 1:sq.N
        x, y = sq.coords[i]
        hv = height(g, x, y)
        hv < h_min && (h_min = hv)
        hv > h_max && (h_max = hv)
    end
    span = h_max - h_min
    span > 0.0 || throw(ArgumentError("semquad_depth_profile: degenerate vertical extent"))
    inv_dh = nz / span
    bin_edges = Float64[h_min + (k - 1) * span / nz for k in 1:(nz + 1)]
    h_mid = Float64[0.5 * (bin_edges[k] + bin_edges[k + 1]) for k in 1:nz]
    depth_mid = Float64[h_max - h_mid[k] for k in 1:nz]

    meas = zeros(Float64, nz)
    s1 = [zeros(Float64, nz) for _ in 1:nf]
    s2 = [zeros(Float64, nz) for _ in 1:nf]
    vmin = [fill(Inf, nz) for _ in 1:nf]
    vmax = [fill(-Inf, nz) for _ in 1:nf]

    p = sq.p
    n = p + 1
    rule = gll_rule_cached(p)
    nq_x = max(p + 2, 4)
    nq_y = max(p + 1, 3)
    fd = make_fedata(p, max(p - 1, 1); nq=nq_x)
    gl_y_x, gl_y_w = gauss_legendre(nq_y)
    is_box = g isa CartesianBox
    phi_buf = Vector{Float64}(undef, n * n)
    py_buf = Vector{Float64}(undef, n)

    @inline function _pp_accum!(b::Int, wq::Float64, ids::Vector{Int})
        @inbounds begin
            meas[b] += wq
            for m in 1:nf
                dat = flist[m][2]
                val = if dat isa Vector{Float64}
                    sv = 0.0
                    for k in 1:(n * n)
                        sv += phi_buf[k] * dat[ids[k]]
                    end
                    sv
                else
                    vx, vy = dat::Tuple{Vector{Float64},Vector{Float64}}
                    svx = 0.0; svy = 0.0
                    for k in 1:(n * n)
                        bk = phi_buf[k]
                        gid = ids[k]
                        svx += bk * vx[gid]
                        svy += bk * vy[gid]
                    end
                    hypot(svx, svy)
                end
                s1[m][b] += wq * val
                s2[m][b] += wq * val * val
                val < vmin[m][b] && (vmin[m][b] = val)
                val > vmax[m][b] && (vmax[m][b] = val)
            end
        end
        return nothing
    end

    @inbounds for lf in sq.leaves
        ids = sq.elem[lf]
        if is_box
            hx = leaf_hx(sq, lf[1])
            hy = leaf_hy(sq, lf[1])
            y0 = lf[3] * hy
            y1 = y0 + hy
            b_lo = clamp(floor(Int, (y0 - h_min) * inv_dh) + 1, 1, nz)
            b_hi = clamp(ceil(Int, (y1 - h_min) * inv_dh), b_lo, nz)
            wx_scale = 0.5 * hx
            for b in b_lo:b_hi
                ya = max(y0, bin_edges[b])
                yb = min(y1, bin_edges[b + 1])
                yb > ya || continue
                half_y = 0.5 * (yb - ya)
                mid_y = 0.5 * (ya + yb)
                for qy in 1:nq_y
                    yq = mid_y + half_y * gl_y_x[qy]
                    eta = 2.0 * (yq - y0) / hy - 1.0
                    lagrange_values!(py_buf, rule, eta)
                    wy = wx_scale * half_y * gl_y_w[qy]
                    for qx in 1:nq_x
                        wq = wy * fd.gl_w[qx]
                        for j in 1:n
                            py = py_buf[j]
                            off = (j - 1) * n
                            for i in 1:n
                                phi_buf[off + i] = fd.phi_v[i, qx] * py
                            end
                        end
                        _pp_accum!(b, wq, ids)
                    end
                end
            end
        else
            x00, y00 = element_map(g, sq, lf, -1.0, -1.0)
            x10, y10 = element_map(g, sq, lf,  1.0, -1.0)
            x01, y01 = element_map(g, sq, lf, -1.0,  1.0)
            x11, y11 = element_map(g, sq, lf,  1.0,  1.0)
            h00 = height(g, x00, y00); h10 = height(g, x10, y10)
            h01 = height(g, x01, y01); h11 = height(g, x11, y11)
            hl_min = min(h00, h10, h01, h11)
            hl_max = max(h00, h10, h01, h11)
            dh_xi = max(abs(h10 - h00), abs(h11 - h01))
            dh_eta = max(abs(h01 - h00), abs(h11 - h10))
            nsub = clamp(ceil(Int, (hl_max - hl_min) * inv_dh) + 1, 1, 32)
            if nsub == 1
                lm = leaf_metric(g, sq, lf, fd)
                for qy in 1:nq_x, qx in 1:nq_x
                    xq, yq = quad_point(lm, sq, lf, fd, qx, qy)
                    hv = height(g, xq, yq)
                    b = clamp(floor(Int, (hv - h_min) * inv_dh) + 1, 1, nz)
                    wq = quad_measure(lm, fd, qx, qy)
                    for j in 1:n
                        py = fd.phi_v[j, qy]
                        off = (j - 1) * n
                        for i in 1:n
                            phi_buf[off + i] = fd.phi_v[i, qx] * py
                        end
                    end
                    _pp_accum!(b, wq, ids)
                end
            elseif dh_xi >= dh_eta
                # Radial/height coordinate aligned with logical xi (PolarAnnulus, AxisymmetricShell, FreeSurfaceAnnulus)
                d_sub = 2.0 / nsub
                half_sub = 0.5 * d_sub
                for sub in 1:nsub
                    xi_mid = -1.0 + (sub - 0.5) * d_sub
                    for qx in 1:nq_y
                        xi = xi_mid + half_sub * gl_y_x[qx]
                        lagrange_values!(py_buf, rule, xi)
                        wx_sub = half_sub * gl_y_w[qx]
                        for qy in 1:nq_x
                            eta = fd.gl_x[qy]
                            xq, yq = element_map(g, sq, lf, xi, eta)
                            _, detJ_raw = element_jacobian(g, sq, lf, xi, eta)
                            detJ = abs(detJ_raw) * measure_weight(g, xq, yq)
                            wq = detJ * wx_sub * fd.gl_w[qy]
                            hv = height(g, xq, yq)
                            b = clamp(floor(Int, (hv - h_min) * inv_dh) + 1, 1, nz)
                            for j in 1:n
                                py = fd.phi_v[j, qy]
                                off = (j - 1) * n
                                for i in 1:n
                                    phi_buf[off + i] = py_buf[i] * py
                                end
                            end
                            _pp_accum!(b, wq, ids)
                        end
                    end
                end
            else
                # Vertical/height coordinate aligned with logical eta (FreeSurfaceBox, CurvedBox, AffineBox)
                d_sub = 2.0 / nsub
                half_sub = 0.5 * d_sub
                for sub in 1:nsub
                    eta_mid = -1.0 + (sub - 0.5) * d_sub
                    for qy in 1:nq_y
                        eta = eta_mid + half_sub * gl_y_x[qy]
                        lagrange_values!(py_buf, rule, eta)
                        wy_sub = half_sub * gl_y_w[qy]
                        for qx in 1:nq_x
                            xi = fd.gl_x[qx]
                            xq, yq = element_map(g, sq, lf, xi, eta)
                            _, detJ_raw = element_jacobian(g, sq, lf, xi, eta)
                            detJ = abs(detJ_raw) * measure_weight(g, xq, yq)
                            wq = detJ * wy_sub * fd.gl_w[qx]
                            hv = height(g, xq, yq)
                            b = clamp(floor(Int, (hv - h_min) * inv_dh) + 1, 1, nz)
                            for j in 1:n
                                py = py_buf[j]
                                off = (j - 1) * n
                                for i in 1:n
                                    phi_buf[off + i] = fd.phi_v[i, qx] * py
                                end
                            end
                            _pp_accum!(b, wq, ids)
                        end
                    end
                end
            end
        end
    end

    names = String[flist[m][1] for m in 1:nf]
    stats = Dict{String,NamedTuple{(:mean,:rms,:min,:max),NTuple{4,Vector{Float64}}}}()
    for m in 1:nf
        mn = Vector{Float64}(undef, nz)
        rm = Vector{Float64}(undef, nz)
        lo = Vector{Float64}(undef, nz)
        hi = Vector{Float64}(undef, nz)
        @inbounds for b in 1:nz
            if meas[b] > 0.0
                mn[b] = s1[m][b] / meas[b]
                rm[b] = sqrt(max(s2[m][b] / meas[b], 0.0))
                lo[b] = vmin[m][b]
                hi[b] = vmax[m][b]
            else
                mn[b] = NaN; rm[b] = NaN; lo[b] = NaN; hi[b] = NaN
            end
        end
        stats[names[m]] = (mean=mn, rms=rm, min=lo, max=hi)
    end
    return (h_mid=h_mid, depth_mid=depth_mid, bin_edges=bin_edges,
            measure=meas, names=names, stats=stats)
end

"""
    write_depth_profile_csv(path::AbstractString, prof::NamedTuple) -> String

Write a horizontal/radial depth profile produced by
[`semquad_depth_profile`](@ref) to a deterministic comma-separated table at
`path`.  Returns `String(path)`.
"""
function write_depth_profile_csv(path::AbstractString, prof::NamedTuple)
    dir = dirname(abspath(path))
    isdir(dir) || mkpath(dir)
    nz = length(prof.h_mid)
    open(path, "w") do io
        print(io, "h,depth,measure")
        for nm in prof.names
            print(io, ",", nm, "_mean,", nm, "_rms,", nm, "_min,", nm, "_max")
        end
        println(io)
        for b in 1:nz
            @printf(io, "%.12g,%.12g,%.12g",
                    prof.h_mid[b], prof.depth_mid[b], prof.measure[b])
            for nm in prof.names
                st = prof.stats[nm]
                @printf(io, ",%.12g,%.12g,%.12g,%.12g",
                        st.mean[b], st.rms[b], st.min[b], st.max[b])
            end
            println(io)
        end
    end
    return String(path)
end

const _HISTORY_BASE_COLS = String[
    "t", "dt", "Nu_top", "Nu_bot", "Vrms", "mean_T", "N", "leaves",
    "div_max", "hmin", "umax", "cfl", "closure",
    "u_surf_rms", "u_surf_max", "W", "U", "energy_bal",
]

"""
    write_history_csv(path::AbstractString, hist; extra_cols=String[]) -> String

Write the step-by-step time-series history returned by
[`run_semquad_simulation`](@ref) (`res.history`, either `Vector{Vector{Float64}}`
or a `nsteps x ncols` matrix) with column headers to `path`.  Returns
`String(path)`.
"""
function write_history_csv(path::AbstractString, hist;
                           extra_cols::AbstractVector{<:AbstractString}=String[])
    dir = dirname(abspath(path))
    isdir(dir) || mkpath(dir)
    rows = if hist isa AbstractMatrix
        [Float64.(vec(hist[i, :])) for i in 1:size(hist, 1)]
    elseif hist isa AbstractVector
        [Float64.(r) for r in hist]
    else
        throw(ArgumentError("write_history_csv: unsupported history type $(typeof(hist))"))
    end
    ncols = isempty(rows) ? length(_HISTORY_BASE_COLS) + length(extra_cols) : length(rows[1])
    hdr = copy(_HISTORY_BASE_COLS)
    for c in extra_cols
        push!(hdr, String(c))
    end
    while length(hdr) < ncols
        push!(hdr, "extra_$(length(hdr) - length(_HISTORY_BASE_COLS) + 1)")
    end
    open(path, "w") do io
        println(io, join(hdr[1:ncols], ","))
        for r in rows
            for j in 1:length(r)
                j > 1 && print(io, ",")
                @printf(io, "%.12g", r[j])
            end
            println(io)
        end
    end
    return String(path)
end

function _pp_total_T(sq::SemQuad, pr::Params, theta::Vector{Float64})
    g = sq.geom
    out = Vector{Float64}(undef, sq.N)
    @inbounds for i in 1:sq.N
        x, y = sq.coords[i]
        out[i] = theta[i] + semquad_base_T(pr, g, x, y)
    end
    return out
end

function _pp_append_geodynamics!(path::String, header_written::Base.RefValue{Bool},
                                 step::Int, t::Float64, sq::SemQuad, qt::Quadtree,
                                 ux::Vector{Float64}, uz::Vector{Float64})
    dir = dirname(abspath(path))
    isdir(dir) || mkpath(dir)
    pd = semquad_plate_diagnostics(sq, qt, ux, uz; wall=:top)
    g = sq.geom
    ht_min = NaN; ht_max = NaN
    if g isa FreeSurfaceBox || g isa FreeSurfaceAnnulus
        ht_min = minimum(g.top_h)
        ht_max = maximum(g.top_h)
    end
    mode = header_written[] ? "a" : "w"
    open(path, mode) do io
        if !header_written[]
            println(io, "step,t,vrms,u_surf_rms,u_surf_max,mobility,plateness_80,plateness_l2,peak_convergence,peak_divergence,h_top_min,h_top_max")
            header_written[] = true
        end
        @printf(io, "%d,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g\n",
                step, t, pd.vrms, pd.u_surf_rms, pd.u_surf_max,
                pd.mobility, pd.plateness_80, pd.plateness_l2,
                pd.peak_convergence, pd.peak_divergence, ht_min, ht_max)
    end
    return path
end

"""
    make_postprocess_callback(cfg::PostprocessConfig, pr::Params) -> NamedTuple

Create a stateful declarative postprocessor `(callback, finalize)` driven by
`cfg::PostprocessConfig`.  Pass `callback` as `callback=...` to
[`run_semquad_simulation`](@ref) and call `finalize(res)` afterwards to flush
`history.csv`, final snapshots, and PVD/XDMF temporal index files.
"""
function make_postprocess_callback(cfg::PostprocessConfig, pr::Params)
    outdir = abspath(cfg.output_dir)
    isdir(outdir) || mkpath(outdir)
    vtu_entries = Tuple{Float64,String}[]
    vtu_files = String[]
    xdmf_h5_entries = Tuple{Float64,String}[]
    xdmf_files = String[]
    profile_files = String[]
    geo_path = joinpath(outdir, "geodynamics.csv")
    geo_written = Ref(false)
    last_vtu_step = Ref(-1)
    last_xdmf_step = Ref(-1)
    last_prof_step = Ref(-1)
    last_geo_step = Ref(-1)

    function _cb(snap)
        st = snap.step::Int
        t = Float64(snap.t)
        sq = snap.sq::SemQuad
        qt = snap.qt::Quadtree
        th = snap.theta::Vector{Float64}
        ux = snap.ux::Vector{Float64}
        uz = snap.uz::Vector{Float64}
        Ttot = _pp_total_T(sq, pr, th)
        tag = @sprintf("%06d", st)

        if cfg.vtu_every > 0 && st % cfg.vtu_every == 0
            vdir = joinpath(outdir, "vtu")
            isdir(vdir) || mkpath(vdir)
            vfile = joinpath(vdir, "step_$(tag).vtu")
            export_vtu(vfile, sq;
                       fields=(theta=th, T=Ttot),
                       vectors=(u=(ux, uz),),
                       mode=cfg.vtu_mode, encoding=cfg.vtu_encoding)
            push!(vtu_files, vfile)
            push!(vtu_entries, (t, "vtu/step_$(tag).vtu"))
            last_vtu_step[] = st
            if cfg.pvd
                export_pvd(joinpath(outdir, "solution.pvd"), vtu_entries)
            end
        end

        if cfg.xdmf_every > 0 && st % cfg.xdmf_every == 0
            xdir = joinpath(outdir, "xdmf")
            isdir(xdir) || mkpath(xdir)
            h5f = joinpath(xdir, "step_$(tag).h5")
            xmf = joinpath(xdir, "step_$(tag).xdmf")
            export_xdmf(h5f, xmf, sq;
                        fields=(theta=th, T=Ttot),
                        vectors=(u=(ux, uz),),
                        mode=cfg.vtu_mode, t=t)
            push!(xdmf_files, xmf)
            push!(xdmf_h5_entries, (t, h5f))
            last_xdmf_step[] = st
            export_xdmf_series(joinpath(outdir, "series.xdmf"), xdmf_h5_entries)
        end

        if cfg.depth_profile_every > 0 && st % cfg.depth_profile_every == 0
            pdir = joinpath(outdir, "profiles")
            isdir(pdir) || mkpath(pdir)
            pfile = joinpath(pdir, "profile_$(tag).csv")
            prof = semquad_depth_profile(sq, qt, (T=Ttot, theta=th, speed=(ux, uz));
                                         nz=cfg.depth_profile_nz)
            write_depth_profile_csv(pfile, prof)
            push!(profile_files, pfile)
            last_prof_step[] = st
        end

        if cfg.geodynamics_every > 0 && st % cfg.geodynamics_every == 0
            _pp_append_geodynamics!(geo_path, geo_written, st, t, sq, qt, ux, uz)
            last_geo_step[] = st
        end
        return nothing
    end

    function _finalize(res)
        sq = res.ss.su
        sp = res.ss.sp
        qt = res.qt
        Ttot = _pp_total_T(sq, pr, res.theta)
        fdict = Dict{String,Vector{Float64}}("theta" => res.theta, "T" => Ttot)
        res.chi !== nothing && (fdict["chi"] = res.chi)
        res.grain_size !== nothing && (fdict["grain_size"] = res.grain_size)
        res.porosity !== nothing && (fdict["porosity"] = res.porosity)
        res.volatile !== nothing && (fdict["volatile"] = res.volatile)
        if res.comp !== nothing
            for (k, cv) in enumerate(res.comp)
                fdict["comp_$k"] = cv
            end
        end
        vdict = Dict{String,Tuple{Vector{Float64},Vector{Float64}}}("u" => (res.ux, res.uz))
        if res.ux_f !== nothing && res.uz_f !== nothing
            vdict["u_f"] = (res.ux_f, res.uz_f)
        end

        hist_csv = nothing
        if cfg.csv_history
            hist_csv = write_history_csv(joinpath(outdir, "history.csv"), res.history;
                                         extra_cols=res.history_extra)
        end

        if cfg.write_final && (cfg.vtu_every > 0 || isempty(vtu_files))
            if cfg.vtu_every > 0 && last_vtu_step[] != res.steps
                vdir = joinpath(outdir, "vtu")
                isdir(vdir) || mkpath(vdir)
                vfile = joinpath(vdir, "final.vtu")
                export_vtu(vfile, sq; fields=fdict, vectors=vdict,
                           p_field=res.pv, sp=sp,
                           mode=cfg.vtu_mode, encoding=cfg.vtu_encoding)
                push!(vtu_files, vfile)
                push!(vtu_entries, (Float64(res.t), "vtu/final.vtu"))
            end
        end
        pvd_file = nothing
        if cfg.pvd && !isempty(vtu_entries)
            pvd_file = export_pvd(joinpath(outdir, "solution.pvd"), vtu_entries)
        end

        xdmf_series = nothing
        if cfg.write_final && cfg.xdmf_every > 0 && last_xdmf_step[] != res.steps
            xdir = joinpath(outdir, "xdmf")
            isdir(xdir) || mkpath(xdir)
            h5f = joinpath(xdir, "final.h5")
            xmf = joinpath(xdir, "final.xdmf")
            export_xdmf(h5f, xmf, sq; fields=fdict, vectors=vdict,
                        p_field=res.pv, sp=sp, mode=cfg.vtu_mode, t=Float64(res.t))
            push!(xdmf_files, xmf)
            push!(xdmf_h5_entries, (Float64(res.t), h5f))
        end
        if !isempty(xdmf_h5_entries)
            xdmf_series = export_xdmf_series(joinpath(outdir, "series.xdmf"), xdmf_h5_entries)
        end

        if cfg.write_final && cfg.depth_profile_every > 0 && last_prof_step[] != res.steps
            pdir = joinpath(outdir, "profiles")
            isdir(pdir) || mkpath(pdir)
            pfile = joinpath(pdir, "profile_final.csv")
            pfields = Dict{String,Any}("T" => Ttot, "theta" => res.theta,
                                       "speed" => (res.ux, res.uz))
            res.porosity !== nothing && (pfields["porosity"] = res.porosity)
            res.volatile !== nothing && (pfields["volatile"] = res.volatile)
            prof = semquad_depth_profile(sq, qt, pfields; nz=cfg.depth_profile_nz)
            write_depth_profile_csv(pfile, prof)
            push!(profile_files, pfile)
        end

        if cfg.write_final && cfg.geodynamics_every > 0 && last_geo_step[] != res.steps
            _pp_append_geodynamics!(geo_path, geo_written, res.steps, Float64(res.t),
                                    sq, qt, res.ux, res.uz)
        end

        return (output_dir=outdir,
                history_csv=hist_csv,
                vtu_files=vtu_files,
                pvd_file=pvd_file,
                xdmf_files=xdmf_files,
                xdmf_series=xdmf_series,
                profile_files=profile_files,
                geodynamics_csv=(geo_written[] ? geo_path : nothing))
    end

    return (callback=_cb, finalize=_finalize)
end
