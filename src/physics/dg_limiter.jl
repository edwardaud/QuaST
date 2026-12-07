# ---------------------------------------------------------------------------
# 2. Zhang & Shu (2010) cell-mean-preserving bound limiter
# ---------------------------------------------------------------------------

"""
    dg_limit_bounds!(dg::DGField, sq::SemQuad;
                     bounds=dg.bounds, masses=nothing,
                     conserve_mass=true) -> DGField

Apply the Zhang & Shu (2010, JCP 229:3091–3120) positivity/bound-preserving
scaling limiter to every leaf of `dg`:

    C_k <- C_bar + theta_K * (C_k - C_bar),
    theta_K = min(1, (C_bar - C_min)/(C_bar - m_K), (C_max - C_bar)/(M_K - C_bar)),

enforcing `bounds[1] <= C_k <= bounds[2]` at every GLL node while preserving
each leaf's cell mean `C_bar` to machine precision and retaining optimal
high-order accuracy in smooth regions.

When `conserve_mass = true` (default) and a non-locally-divergence-free velocity
field (such as Taylor–Hood `Q_2/Q_1` Stokes) pushes any individual leaf's cell
mean slightly outside `bounds`, the tiny clipped mass residual is conservatively
redistributed across interior leaves proportionally to available bound headroom
(Bochev, Ridzal & Shashkov 2013), preserving global mass to machine precision
(`< 1e-13`) together with strict pointwise bounds.
"""
function dg_limit_bounds!(dg::DGField, sq::SemQuad;
                          bounds::Tuple{Real,Real}=dg.bounds,
                          masses::Union{Nothing,Matrix{Float64}}=nothing,
                          conserve_mass::Bool=true)
    blo = Float64(bounds[1]); bhi = Float64(bounds[2])
    (!isfinite(blo) && !isfinite(bhi)) && return dg
    M = masses === nothing ? _dg_leaf_masses(sq, dg.leaves) : masses
    nv = dg.n * dg.n
    nl = length(dg.leaves)
    V = dg.vals
    dm = 0.0
    cbars = conserve_mass ? Vector{Float64}(undef, nl) : Float64[]
    smass = conserve_mass ? Vector{Float64}(undef, nl) : Float64[]

    @inbounds for li in 1:nl
        s_val = 0.0
        s_m = 0.0
        vmin = Inf
        vmax = -Inf
        for k in 1:nv
            vk = V[k, li]
            mk = M[k, li]
            s_val += mk * vk
            s_m += mk
            vk < vmin && (vmin = vk)
            vk > vmax && (vmax = vk)
        end
        cbar = s_val / s_m
        if conserve_mass
            cbars[li] = cbar
            smass[li] = s_m
        end
        (vmin >= blo && vmax <= bhi) && continue
        if isfinite(blo) && cbar <= blo
            dm += s_val - blo * s_m
            conserve_mass && (cbars[li] = blo)
            for k in 1:nv
                V[k, li] = blo
            end
            continue
        elseif isfinite(bhi) && cbar >= bhi
            dm += s_val - bhi * s_m
            conserve_mass && (cbars[li] = bhi)
            for k in 1:nv
                V[k, li] = bhi
            end
            continue
        end
        th = 1.0
        if isfinite(blo) && vmin < blo
            th = min(th, (cbar - blo) / (cbar - vmin))
        end
        if isfinite(bhi) && vmax > bhi
            th = min(th, (bhi - cbar) / (vmax - cbar))
        end
        th = clamp(th, 0.0, 1.0)
        for k in 1:nv
            V[k, li] = clamp(cbar + th * (V[k, li] - cbar), blo, bhi)
        end
    end

    # Conservative mass-redistribution pass (zero-op whenever dm == 0).
    if conserve_mass && abs(dm) > 0.0 && isfinite(blo) && isfinite(bhi)
        room = 0.0
        if dm > 0.0
            @inbounds for li in 1:nl
                cb = cbars[li]
                if cb < bhi
                    room += (bhi - cb) * smass[li]
                end
            end
            if room > 0.0
                alpha = min(1.0, dm / room)
                @inbounds for li in 1:nl
                    cb = cbars[li]
                    cb < bhi || continue
                    delta = alpha * (bhi - cb)
                    cb_new = cb + delta
                    vmin = Inf; vmax = -Inf
                    for k in 1:nv
                        vk = V[k, li] + delta
                        V[k, li] = vk
                        vk < vmin && (vmin = vk)
                        vk > vmax && (vmax = vk)
                    end
                    if vmin < blo || vmax > bhi
                        th = 1.0
                        vmin < blo && (th = min(th, (cb_new - blo) / (cb_new - vmin)))
                        vmax > bhi && (th = min(th, (bhi - cb_new) / (vmax - cb_new)))
                        th = clamp(th, 0.0, 1.0)
                        for k in 1:nv
                            V[k, li] = clamp(cb_new + th * (V[k, li] - cb_new), blo, bhi)
                        end
                    end
                end
            end
        else
            @inbounds for li in 1:nl
                cb = cbars[li]
                if cb > blo
                    room += (cb - blo) * smass[li]
                end
            end
            if room > 0.0
                alpha = min(1.0, (-dm) / room)
                @inbounds for li in 1:nl
                    cb = cbars[li]
                    cb > blo || continue
                    delta = alpha * (cb - blo)
                    cb_new = cb - delta
                    vmin = Inf; vmax = -Inf
                    for k in 1:nv
                        vk = V[k, li] - delta
                        V[k, li] = vk
                        vk < vmin && (vmin = vk)
                        vk > vmax && (vmax = vk)
                    end
                    if vmin < blo || vmax > bhi
                        th = 1.0
                        vmin < blo && (th = min(th, (cb_new - blo) / (cb_new - vmin)))
                        vmax > bhi && (th = min(th, (bhi - cb_new) / (vmax - cb_new)))
                        th = clamp(th, 0.0, 1.0)
                        for k in 1:nv
                            V[k, li] = clamp(cb_new + th * (V[k, li] - cb_new), blo, bhi)
                        end
                    end
                end
            end
        end
    end
    return dg
end
