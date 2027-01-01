# ---------------------------------------------------------------------------
# 5. Stage V5: Seismic Velocity & Thermodynamic Table Field Diagnostics
# ---------------------------------------------------------------------------

"""
    semquad_seismic_velocities(sq::SemQuad, pr::Params, theta::Vector{Float64},
                               tbl::ThermoTable, sc::MantleScales;
                               pv=nothing, sp=nothing,
                               Tsurf_K=nothing, Psurf_Pa=0.0,
                               interp=:bilinear, nbins=32)

Evaluate SI temperature `T_K`, hydrostatic (+ optional dynamic) pressure
`P_Pa`, density `rho`, thermal expansivity `alpha`, heat capacity `cp`, and
seismic wavespeeds `(vp, vs)` at every node of `sq` from `tbl` and `sc`.

Also computes 1-D height-binned horizontal/radial mean profiles
`(z_bins, vp_mean, vs_mean)` and percentage seismic velocity anomalies
`dvp_pct = 100 * (vp - vp_ref) / vp_ref`, `dvs_pct = 100 * (vs - vs_ref) / vs_ref`
relative to the 1-D background profile for direct tomography comparison and VTU
export.
"""
function semquad_seismic_velocities(sq::SemQuad, pr::Params,
                                    theta::Vector{Float64},
                                    tbl::ThermoTable, sc::MantleScales;
                                    pv::Union{Nothing,Vector{Float64}}=nothing,
                                    sp::Union{Nothing,SemQuad,SemDGP}=nothing,
                                    Tsurf_K::Union{Nothing,Real}=nothing,
                                    Psurf_Pa::Real=0.0,
                                    interp::Symbol=:bilinear,
                                    nbins::Int=32)
    length(theta) == sq.N ||
        throw(ArgumentError("theta length ($(length(theta))) != sq.N ($(sq.N))"))
    nbins >= 2 || throw(ArgumentError("nbins must be >= 2 (got $nbins)"))
    N = sq.N
    g = sq.geom
    P_scale = sc.rho0 * sc.g * sc.D
    p_dyn_scale = sc.eta0 * sc.kappa / (sc.D * sc.D)
    rs = pr.refstate
    Ts_off = if Tsurf_K !== nothing
        Float64(Tsurf_K) - ((rs !== nothing && rs.Tsurf > 0.0) ? rs.Tsurf * sc.dT : 0.0)
    elseif rs !== nothing && rs.Tsurf > 0.0
        0.0
    else
        sc.T_surf
    end
    use_dyn_p = pv !== nothing && sp !== nothing
    if (pv !== nothing) != (sp !== nothing)
        throw(ArgumentError(
            "semquad_seismic_velocities: pv and sp must both be provided or both nothing"))
    end
    if use_dyn_p
        length(pv) == sp.N || throw(ArgumentError(
            "semquad_seismic_velocities: pv length ($(length(pv))) != sp.N ($(sp.N))"))
    end
    lvs = use_dyn_p ? Set(sp.leaves) : Set{NTuple{3,Int}}()
    h_span = _geom_height_span(g)
    inv_h_span = 1.0 / h_span

    h_vec = Vector{Float64}(undef, N)
    T_K = Vector{Float64}(undef, N)
    P_Pa = Vector{Float64}(undef, N)
    rho = Vector{Float64}(undef, N)
    alpha = Vector{Float64}(undef, N)
    cp = Vector{Float64}(undef, N)
    vp = Vector{Float64}(undef, N)
    vs = Vector{Float64}(undef, N)

    @inbounds for gid in 1:N
        x, y = sq.coords[gid]
        h = g isa CartesianBox ? y :
            (h_span == 1.0 ? height(g, x, y) : height(g, x, y) * inv_h_span)
        h_c = clamp(h, 0.0, 1.0)
        h_vec[gid] = h_c
        T_base = rs !== nothing ? semquad_Tad(rs, h_c) :
                 (g isa CartesianBox ? semquad_base_T(pr, h_c) :
                  semquad_base_T(pr, g, x, y))
        T_nd = T_base + theta[gid]
        Tk = if rs !== nothing && rs.Tsurf > 0.0 && Tsurf_K === nothing
            T_nd * sc.dT
        else
            Ts_off + T_nd * sc.dT
        end
        P_hyd = rs === nothing ? (1.0 - h_c) * P_scale :
                semquad_P_hydro(rs, h_c) * P_scale
        P_dyn = use_dyn_p ? _semquad_eval_at(sp, pv, x, y, lvs) * p_dyn_scale : 0.0
        Pp = max(Float64(Psurf_Pa) + P_hyd + P_dyn, 0.0)
        T_K[gid] = Tk
        P_Pa[gid] = Pp
        ev = thermo_eval(tbl, Tk, Pp; interp=interp)
        rho[gid] = ev.rho
        alpha[gid] = ev.alpha
        cp[gid] = ev.cp
        vp[gid] = ev.vp
        vs[gid] = ev.vs
    end

    # Compute 1-D depth-binned horizontal/radial averages on `z in [0, 1]`
    # with decoupled `vp`/`vs` finite filters (`V5-P2-12`: melt/liquid regions
    # where `vs` is NaN still retain valid `vp_mean` and `dvp_pct`).
    z_bins = collect(range(0.0, 1.0; length=nbins))
    vp_sum = zeros(Float64, nbins)
    vs_sum = zeros(Float64, nbins)
    cnt_vp = zeros(Int, nbins)
    cnt_vs = zeros(Int, nbins)
    @inbounds for gid in 1:N
        bi = clamp(round(Int, h_vec[gid] * (nbins - 1)) + 1, 1, nbins)
        if isfinite(vp[gid])
            vp_sum[bi] += vp[gid]
            cnt_vp[bi] += 1
        end
        if isfinite(vs[gid])
            vs_sum[bi] += vs[gid]
            cnt_vs[bi] += 1
        end
    end
    vp_mean = fill(NaN, nbins)
    vs_mean = fill(NaN, nbins)
    @inbounds for b in 1:nbins
        cnt_vp[b] > 0 && (vp_mean[b] = vp_sum[b] / cnt_vp[b])
        cnt_vs[b] > 0 && (vs_mean[b] = vs_sum[b] / cnt_vs[b])
    end
    # Fill any empty bins independently by nearest non-empty neighbor.
    for b in 1:nbins
        if !isfinite(vp_mean[b])
            best = 0; bestd = nbins + 1
            for k in 1:nbins
                if isfinite(vp_mean[k]) && abs(k - b) < bestd
                    best = k; bestd = abs(k - b)
                end
            end
            best > 0 && (vp_mean[b] = vp_mean[best])
        end
        if !isfinite(vs_mean[b])
            best = 0; bestd = nbins + 1
            for k in 1:nbins
                if isfinite(vs_mean[k]) && abs(k - b) < bestd
                    best = k; bestd = abs(k - b)
                end
            end
            best > 0 && (vs_mean[b] = vs_mean[best])
        end
    end

    dvp_pct = fill(NaN, N)
    dvs_pct = fill(NaN, N)
    @inbounds for gid in 1:N
        t = h_vec[gid] * (nbins - 1)
        b0 = clamp(floor(Int, t) + 1, 1, nbins - 1)
        frac = clamp(t - (b0 - 1), 0.0, 1.0)
        vp0 = (1.0 - frac) * vp_mean[b0] + frac * vp_mean[b0 + 1]
        vs0 = (1.0 - frac) * vs_mean[b0] + frac * vs_mean[b0 + 1]
        if isfinite(vp[gid]) && isfinite(vp0) && vp0 > 0.0
            dvp_pct[gid] = 100.0 * (vp[gid] - vp0) / vp0
        end
        if isfinite(vs[gid]) && isfinite(vs0) && vs0 > 0.0
            dvs_pct[gid] = 100.0 * (vs[gid] - vs0) / vs0
        end
    end

    return (T_K=T_K, P_Pa=P_Pa, rho=rho, alpha=alpha, cp=cp,
            vp=vp, vs=vs, dvp_pct=dvp_pct, dvs_pct=dvs_pct,
            z_bins=z_bins, vp_mean=vp_mean, vs_mean=vs_mean)
end

"""
    semquad_seismic_velocities(sq::SemQuad, pr::Params, theta::Vector{Float64},
                               model::MaterialModel, comp_fields=nothing;
                               pv=nothing, sp=nothing, nbins=32)

Multi-lithology [`MaterialModel`](@ref) overload of
[`semquad_seismic_velocities`](@ref) evaluating volume-/mass-averaged SI
thermodynamic properties (`T_K`, `P_Pa`, `rho`, `alpha`, `cp`) and seismic
wavespeeds (`vp`, `vs`, `dvp_pct`, `dvs_pct`) across all per-lithology
[`ThermoTable`](@ref)s in `model` using nodal compositional fields
`comp_fields` (vector of `sq.N`-length vectors, or `nothing` for single-material
models).
"""
function semquad_seismic_velocities(sq::SemQuad, pr::Params,
                                    theta::Vector{Float64},
                                    model::MaterialModel,
                                    comp_fields::Union{Nothing,AbstractVector{<:AbstractVector{Float64}}}=nothing;
                                    pv::Union{Nothing,Vector{Float64}}=nothing,
                                    sp::Union{Nothing,SemQuad,SemDGP}=nothing,
                                    nbins::Int=32)
    _model_has_table(model) ||
        throw(ArgumentError("semquad_seismic_velocities(::MaterialModel) requires ThermoTable(s) on MaterialModel"))
    length(theta) == sq.N ||
        throw(ArgumentError("theta length ($(length(theta))) != sq.N ($(sq.N))"))
    nbins >= 2 || throw(ArgumentError("nbins must be >= 2 (got $nbins)"))
    nmat = length(model.materials)
    if comp_fields === nothing
        nmat == 1 || throw(ArgumentError(
            "semquad_seismic_velocities: MaterialModel has $nmat materials, requiring comp_fields"))
    else
        nc = length(comp_fields)
        (nmat == nc || nmat == nc + 1) || throw(ArgumentError(
            "semquad_seismic_velocities: MaterialModel has $nmat materials, incompatible with $nc comp_fields"))
        for m in 1:nc
            length(comp_fields[m]) == sq.N || throw(ArgumentError(
                "semquad_seismic_velocities: comp_fields[$m] length ($(length(comp_fields[m]))) != sq.N ($(sq.N))"))
        end
    end
    sc = model.scale::MantleScales
    N = sq.N
    g = sq.geom
    p_dyn_scale = sc.eta0 * sc.kappa / (sc.D * sc.D)
    use_dyn_p = pv !== nothing && sp !== nothing
    if (pv !== nothing) != (sp !== nothing)
        throw(ArgumentError(
            "semquad_seismic_velocities: pv and sp must both be provided or both nothing"))
    end
    if use_dyn_p
        length(pv) == sp.N || throw(ArgumentError(
            "semquad_seismic_velocities: pv length ($(length(pv))) != sp.N ($(sp.N))"))
    end
    lvs = use_dyn_p ? Set(sp.leaves) : Set{NTuple{3,Int}}()
    h_span = _geom_height_span(g)
    inv_h_span = 1.0 / h_span
    rs_mm = pr.refstate

    h_vec = Vector{Float64}(undef, N)
    T_K = Vector{Float64}(undef, N)
    P_Pa = Vector{Float64}(undef, N)
    rho = Vector{Float64}(undef, N)
    alpha = Vector{Float64}(undef, N)
    cp = Vector{Float64}(undef, N)
    vp = Vector{Float64}(undef, N)
    vs = Vector{Float64}(undef, N)
    wbuf = Vector{Float64}(undef, nmat)
    cbuf = comp_fields === nothing ? Float64[] : Vector{Float64}(undef, length(comp_fields))

    @inbounds for gid in 1:N
        x, y = sq.coords[gid]
        h = g isa CartesianBox ? y :
            (h_span == 1.0 ? height(g, x, y) : height(g, x, y) * inv_h_span)
        h_c = clamp(h, 0.0, 1.0)
        h_vec[gid] = h_c
        T_base = rs_mm !== nothing ? semquad_Tad(rs_mm, h_c) :
                 (g isa CartesianBox ? semquad_base_T(pr, h_c) :
                  semquad_base_T(pr, g, x, y))
        T_nd = T_base + theta[gid]
        Tk, Pp_hyd = _mm_thermo_TP(pr, model, T_nd, h_c)
        P_dyn = use_dyn_p ? _semquad_eval_at(sp, pv, x, y, lvs) * p_dyn_scale : 0.0
        Pp = max(Pp_hyd + P_dyn, 0.0)
        T_K[gid] = Tk
        P_Pa[gid] = Pp
        if comp_fields === nothing
            wbuf[1] = 1.0
        else
            for m in eachindex(cbuf)
                cbuf[m] = comp_fields[m][gid]
            end
            material_weights!(wbuf, cbuf, nmat)
        end
        mix = material_mix_thermo(model, wbuf, Tk, Pp)
        rho[gid] = mix.rho
        alpha[gid] = mix.alpha
        cp[gid] = mix.cp
        vp[gid] = mix.vp
        vs[gid] = mix.vs
    end

    z_bins = collect(range(0.0, 1.0; length=nbins))
    vp_sum = zeros(Float64, nbins)
    vs_sum = zeros(Float64, nbins)
    cnt_vp = zeros(Int, nbins)
    cnt_vs = zeros(Int, nbins)
    @inbounds for gid in 1:N
        bi = clamp(round(Int, h_vec[gid] * (nbins - 1)) + 1, 1, nbins)
        if isfinite(vp[gid])
            vp_sum[bi] += vp[gid]
            cnt_vp[bi] += 1
        end
        if isfinite(vs[gid])
            vs_sum[bi] += vs[gid]
            cnt_vs[bi] += 1
        end
    end
    vp_mean = fill(NaN, nbins)
    vs_mean = fill(NaN, nbins)
    @inbounds for b in 1:nbins
        cnt_vp[b] > 0 && (vp_mean[b] = vp_sum[b] / cnt_vp[b])
        cnt_vs[b] > 0 && (vs_mean[b] = vs_sum[b] / cnt_vs[b])
    end
    for b in 1:nbins
        if !isfinite(vp_mean[b])
            best = 0; bestd = nbins + 1
            for k in 1:nbins
                if isfinite(vp_mean[k]) && abs(k - b) < bestd
                    best = k; bestd = abs(k - b)
                end
            end
            best > 0 && (vp_mean[b] = vp_mean[best])
        end
        if !isfinite(vs_mean[b])
            best = 0; bestd = nbins + 1
            for k in 1:nbins
                if isfinite(vs_mean[k]) && abs(k - b) < bestd
                    best = k; bestd = abs(k - b)
                end
            end
            best > 0 && (vs_mean[b] = vs_mean[best])
        end
    end
    dvp_pct = fill(NaN, N)
    dvs_pct = fill(NaN, N)
    @inbounds for gid in 1:N
        t = h_vec[gid] * (nbins - 1)
        b0 = clamp(floor(Int, t) + 1, 1, nbins - 1)
        frac = clamp(t - (b0 - 1), 0.0, 1.0)
        vp0 = (1.0 - frac) * vp_mean[b0] + frac * vp_mean[b0 + 1]
        vs0 = (1.0 - frac) * vs_mean[b0] + frac * vs_mean[b0 + 1]
        if isfinite(vp[gid]) && isfinite(vp0) && vp0 > 0.0
            dvp_pct[gid] = 100.0 * (vp[gid] - vp0) / vp0
        end
        if isfinite(vs[gid]) && isfinite(vs0) && vs0 > 0.0
            dvs_pct[gid] = 100.0 * (vs[gid] - vs0) / vs0
        end
    end
    return (T_K=T_K, P_Pa=P_Pa, rho=rho, alpha=alpha, cp=cp,
            vp=vp, vs=vs, dvp_pct=dvp_pct, dvs_pct=dvs_pct,
            z_bins=z_bins, vp_mean=vp_mean, vs_mean=vs_mean)
end
