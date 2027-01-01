# Plastic, phase-boundary, and weighted multi-field `:composite` AMR indicator.

# ---------------------------------------------------------------------------
# Stage W1: Physics-aware & composite weighted AMR error indicators
# ---------------------------------------------------------------------------

const _AMR_COMPOSITE_KEYS = (:theta, :velocity, :composition, :plastic,
                             :phase, :free_surface)

function _validate_amr_weights(weights::NamedTuple)
    isempty(weights) &&
        throw(ArgumentError("amr_weights must contain at least one positive component weight"))
    has_pos = false
    for (k, v) in pairs(weights)
        k in _AMR_COMPOSITE_KEYS ||
            throw(ArgumentError("unknown amr_weights key :$k (allowed: $(join(_AMR_COMPOSITE_KEYS, ", ")))"))
        (v isa Real && !(v isa Bool) && isfinite(v) && v >= 0.0) ||
            throw(ArgumentError("amr_weights.$k must be a finite real number >= 0 (got $v)"))
        v > 0.0 && (has_pos = true)
    end
    has_pos ||
        throw(ArgumentError("amr_weights must have at least one strictly positive weight"))
    return nothing
end


"""
    semquad_plastic_indicator(sq, qt; chi=nothing, edot=nothing,
                              ux=nothing, uz=nothing, pr=nothing,
                              theta=nothing, pv=nothing, sp=nothing,
                              material_model=nothing, comp_fields=nothing)
        -> Dict{NTuple{3,Int},Float64}

Per-leaf AMR error indicator tracking plastic shear-band localization and active
yielding.  Combines:
- interior gradient energy and jumps of accumulated plastic weakening `chi`
  (when provided),
- cell-integrated active plastic strain-rate energy `int_K edot_pl^2 dV` (when
  velocity/pressure/temperature and an active yielding law or `MaterialModel`
  are supplied), or interior gradient energy of the strain-rate invariant `edot`
  otherwise.
"""
function semquad_plastic_indicator(sq::SemQuad, qt::Quadtree;
                                   chi::Union{Nothing,Vector{Float64}}=nothing,
                                   edot::Union{Nothing,Vector{Float64}}=nothing,
                                   ux::Union{Nothing,Vector{Float64}}=nothing,
                                   uz::Union{Nothing,Vector{Float64}}=nothing,
                                   pr=nothing,
                                   theta::Union{Nothing,Vector{Float64}}=nothing,
                                   pv::Union{Nothing,Vector{Float64}}=nothing,
                                   sp::Union{Nothing,SemQuad,SemDGP}=nothing,
                                   material_model=nothing,
                                   comp_fields=nothing)
    eta = Dict{NTuple{3,Int},Float64}()
    sizehint!(eta, length(sq.leaves))
    for lf in sq.leaves
        eta[lf] = 0.0
    end
    if chi !== nothing
        ec = _semquad_interior_field_indicator(sq, qt, chi)
        for (lf, v) in ec
            eta[lf] += v
        end
    end
    has_vel = ux !== nothing && uz !== nothing
    has_mm_y = material_model !== nothing && _model_has_yield(material_model)
    has_pr_y = pr !== nothing && yield_active(pr)
    if (has_mm_y || has_pr_y) && pr !== nothing && has_vel && theta !== nothing &&
       pv !== nothing && sp !== nothing
        length(theta) == sq.N ||
            throw(ArgumentError("semquad_plastic_indicator: theta length ($(length(theta))) != sq.N ($(sq.N))"))
        length(ux) == sq.N && length(uz) == sq.N ||
            throw(ArgumentError("semquad_plastic_indicator: ux/uz length must equal sq.N ($(sq.N))"))
        length(pv) == sp.N ||
            throw(ArgumentError("semquad_plastic_indicator: pv length ($(length(pv))) != sp.N ($(sp.N))"))
        chi === nothing || length(chi) == sq.N ||
            throw(ArgumentError("semquad_plastic_indicator: chi length ($(length(chi))) != sq.N ($(sq.N))"))
        edot === nothing || length(edot) == sq.N ||
            throw(ArgumentError("semquad_plastic_indicator: edot length ($(length(edot))) != sq.N ($(sq.N))"))
        cf_list = if comp_fields === nothing
            nothing
        elseif comp_fields isa AbstractVector{<:Real}
            (Vector{Float64}(comp_fields),)
        else
            comp_fields
        end
        if cf_list !== nothing
            for cf in cf_list
                length(cf) == sq.N ||
                    throw(ArgumentError("semquad_plastic_indicator: comp_fields entry length ($(length(cf))) != sq.N ($(sq.N))"))
            end
        end
        g = sq.geom
        n = sq.p + 1
        fd = make_fedata(sq.p, max(sq.p - 1, 1))
        ed_fld = edot === nothing ? semquad_strain_rate_field(sq, ux, uz) : edot
        lvs = Set(sq.leaves)
        nmat = has_mm_y ? length(material_model.materials) : 0
        wbuf = has_mm_y ? zeros(Float64, nmat) : Float64[]
        if has_mm_y && cf_list === nothing && nmat >= 1
            wbuf[1] = 1.0
        end
        cbuf = (has_mm_y && cf_list !== nothing) ?
               Vector{Float64}(undef, length(cf_list)) : Float64[]
        for lf in sq.leaves
            ids = sq.elem[lf]
            lm = g isa CartesianBox ? nothing : leaf_metric(g, sq, lf, fd)
            hx = g isa CartesianBox ? leaf_hx(sq, lf[1]) : 0.0
            hy = g isa CartesianBox ? leaf_hy(sq, lf[1]) : 0.0
            x0 = g isa CartesianBox ? lf[2] * hx : 0.0
            y0 = g isa CartesianBox ? lf[3] * hy : 0.0
            acc = 0.0
            for qy in 1:fd.nq, qx in 1:fd.nq
                if g isa CartesianBox
                    x = x0 + 0.5 * (fd.gl_x[qx] + 1.0) * hx
                    y = y0 + 0.5 * (fd.gl_x[qy] + 1.0) * hy
                    w = 0.25 * hx * hy * fd.gl_w[qx] * fd.gl_w[qy]
                    h = y
                else
                    x, y = quad_point(lm, sq, lf, fd, qx, qy)
                    w = quad_measure(lm, fd, qx, qy)
                    h = height(g, x, y)
                end
                thq = 0.0; edq = 0.0; chq = 0.0
                @inbounds for j in 1:n, i in 1:n
                    k = (j - 1) * n + i
                    ph = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                    gid = ids[k]
                    thq += theta[gid] * ph
                    edq += ed_fld[gid] * ph
                    chi === nothing || (chq += chi[gid] * ph)
                end
                edq = max(edq, 0.0)
                Tq = (g isa CartesianBox ? semquad_base_T(pr, h) :
                      semquad_base_T(pr, g, x, y)) + thq
                pq = _semquad_eval_at(sp, pv, x, y, lvs) * pr.eta_ref
                epl = if has_mm_y
                    if cf_list !== nothing
                        @inbounds for m in eachindex(cbuf)
                            cbuf[m] = _semquad_eval_at(sq, cf_list[m], x, y, lvs)
                        end
                        material_weights!(wbuf, cbuf, nmat)
                    end
                    s_pl = 0.0
                    @inbounds for im in 1:nmat
                        wm = wbuf[im]
                        wm == 0.0 && continue
                        s_pl += wm * material_plastic_strain_rate(
                            material_model.materials[im], Tq, h, edq, pq, chq)
                    end
                    s_pl
                else
                    semquad_plastic_strain_rate(Tq, h, edq, pq, chq, pr)
                end
                acc += w * epl * epl
            end
            eta[lf] += acc
        end
    elseif edot !== nothing || has_vel
        ed_fld = edot === nothing ? semquad_strain_rate_field(sq, ux, uz) : edot
        ee = _semquad_interior_field_indicator(sq, qt, ed_fld)
        for (lf, v) in ee
            eta[lf] += v
        end
    end
    return eta
end

"""
    semquad_phase_indicator(sq, qt, pr, theta, phases) -> Dict{NTuple{3,Int},Float64}

Per-leaf AMR error indicator tracking phase-transition fronts by integrating
the dimensionless phase-gradient density
`sum_i (width_i * dGamma_i/dz)^2 = sum_i 0.25 * sech^4(dev_i / width_i)` over
each leaf.  Peaks strictly along Clapeyron-warped phase boundaries (box or
mapped geometries) and vanishes identically when `phases` is empty.
"""
function semquad_phase_indicator(sq::SemQuad, qt::Quadtree, pr::Params,
                                 theta::Vector{Float64},
                                 phases::AbstractVector{PhaseTransition})
    length(theta) == sq.N ||
        throw(ArgumentError("theta length ($(length(theta))) != sq.N ($(sq.N))"))
    eta = Dict{NTuple{3,Int},Float64}()
    sizehint!(eta, length(sq.leaves))
    for lf in sq.leaves
        eta[lf] = 0.0
    end
    isempty(phases) && return eta
    g = sq.geom
    n = sq.p + 1
    fd = make_fedata(sq.p, max(sq.p - 1, 1))
    for lf in sq.leaves
        ids = sq.elem[lf]
        lm = g isa CartesianBox ? nothing : leaf_metric(g, sq, lf, fd)
        hx = g isa CartesianBox ? leaf_hx(sq, lf[1]) : 0.0
        hy = g isa CartesianBox ? leaf_hy(sq, lf[1]) : 0.0
        x0 = g isa CartesianBox ? lf[2] * hx : 0.0
        y0 = g isa CartesianBox ? lf[3] * hy : 0.0
        acc = 0.0
        for qy in 1:fd.nq, qx in 1:fd.nq
            if g isa CartesianBox
                x = x0 + 0.5 * (fd.gl_x[qx] + 1.0) * hx
                y = y0 + 0.5 * (fd.gl_x[qy] + 1.0) * hy
                w = 0.25 * hx * hy * fd.gl_w[qx] * fd.gl_w[qy]
                h = y
            else
                x, y = quad_point(lm, sq, lf, fd, qx, qy)
                w = quad_measure(lm, fd, qx, qy)
                h = height(g, x, y)
            end
            thq = 0.0
            @inbounds for j in 1:n, i in 1:n
                thq += theta[ids[(j - 1) * n + i]] * fd.phi_v[i, qx] * fd.phi_v[j, qy]
            end
            Tq = (g isa CartesianBox ? semquad_base_T(pr, h) :
                  semquad_base_T(pr, g, x, y)) + thq
            pden = 0.0
            @inbounds for pt in phases
                dg = pt.width * phase_dgamma_dz(pt, h, Tq)
                pden += dg * dg
            end
            acc += w * pden
        end
        eta[lf] = acc
    end
    return eta
end

"""
    semquad_composite_indicator(sq, qt; weights=(theta=1.0,),
                                theta=nothing, ux=nothing, uz=nothing,
                                comp=nothing, dg_fields=nothing, chi=nothing,
                                edot=nothing, pr=nothing, pv=nothing,
                                sp=nothing, phases=PhaseTransition[],
                                material_model=nothing,
                                fs_top=false, fs_bot=false)
        -> Dict{NTuple{3,Int},Float64}

Scale-invariant mass-normalised composite AMR error indicator combining any
weighted subset of:
- `theta` ([`semquad_gradient_jump`](@ref)),
- `velocity` ([`semquad_velocity_jump`](@ref)),
- `composition` ([`semquad_composition_indicator`](@ref)),
- `plastic` ([`semquad_plastic_indicator`](@ref)),
- `phase` ([`semquad_phase_indicator`](@ref)),
- `free_surface` ([`semquad_free_surface_indicator`](@ref)).

Each active component `k` with weight `w_k > 0` is divided by its positive leaf
mass sum `S_k = sum_K max(eta_k[K], 0)` before accumulation (`eta[K] += w_k *
eta_k[K] / S_k`), skipping zero-total components cleanly without division by
zero so no physical field can swamp another by raw unit magnitude.
"""
function semquad_composite_indicator(sq::SemQuad, qt::Quadtree;
                                     weights::NamedTuple=(theta=1.0,),
                                     theta::Union{Nothing,Vector{Float64}}=nothing,
                                     ux::Union{Nothing,Vector{Float64}}=nothing,
                                     uz::Union{Nothing,Vector{Float64}}=nothing,
                                     comp=nothing,
                                     dg_fields=nothing,
                                     chi::Union{Nothing,Vector{Float64}}=nothing,
                                     edot::Union{Nothing,Vector{Float64}}=nothing,
                                     pr=nothing,
                                     pv::Union{Nothing,Vector{Float64}}=nothing,
                                     sp::Union{Nothing,SemQuad,SemDGP}=nothing,
                                     phases::AbstractVector{PhaseTransition}=PhaseTransition[],
                                     material_model=nothing,
                                     fs_top::Bool=false,
                                     fs_bot::Bool=false,
                                     fs_strip::Float64=0.1)
    _validate_amr_weights(weights)
    eta = Dict{NTuple{3,Int},Float64}()
    sizehint!(eta, length(sq.leaves))
    for lf in sq.leaves
        eta[lf] = 0.0
    end
    function _add_norm!(sub::Dict{NTuple{3,Int},Float64}, wk::Float64)
        tot = 0.0
        for v in values(sub)
            isfinite(v) && v > 0.0 && (tot += v)
        end
        (isfinite(tot) && tot > 0.0) || return
        scale = wk / tot
        for (lf, v) in sub
            (isfinite(v) && v > 0.0) && (eta[lf] = get(eta, lf, 0.0) + scale * v)
        end
    end
    for (k, v) in pairs(weights)
        wk = Float64(v)
        wk > 0.0 || continue
        if k === :theta
            theta === nothing &&
                throw(ArgumentError("semquad_composite_indicator: theta weight > 0 requires theta"))
            _add_norm!(semquad_gradient_jump(sq, qt, theta), wk)
        elseif k === :velocity
            (ux !== nothing && uz !== nothing) ||
                throw(ArgumentError("semquad_composite_indicator: velocity weight > 0 requires ux and uz"))
            _add_norm!(semquad_velocity_jump(sq, qt, ux, uz), wk)
        elseif k === :composition
            (comp !== nothing || dg_fields !== nothing) || continue
            _add_norm!(semquad_composition_indicator(sq, qt, comp; dg_fields=dg_fields), wk)
        elseif k === :plastic
            _add_norm!(semquad_plastic_indicator(sq, qt; chi=chi, edot=edot,
                                                 ux=ux, uz=uz, pr=pr,
                                                 theta=theta, pv=pv, sp=sp,
                                                 material_model=material_model,
                                                 comp_fields=comp), wk)
        elseif k === :phase
            isempty(phases) && continue
            (pr !== nothing && theta !== nothing) ||
                throw(ArgumentError("semquad_composite_indicator: phase weight > 0 with non-empty phases requires pr and theta"))
            _add_norm!(semquad_phase_indicator(sq, qt, pr, theta, phases), wk)
        elseif k === :free_surface
            use_top = fs_top || (!fs_top && !fs_bot)
            _add_norm!(semquad_free_surface_indicator(sq, qt; geom=sq.geom,
                                                      top=use_top, bot=fs_bot,
                                                      strip=fs_strip), wk)
        end
    end
    return eta
end
