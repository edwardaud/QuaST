# ---------------------------------------------------------------------------
# 2. Zhang & Shu (2010) cell-mean-preserving bound limiter
# ---------------------------------------------------------------------------

# Evaluate the min and max of a leaf's Q_p GLL polynomial across:
#   (1) all `(p+1)^2` GLL nodes,
#   (2) all `nq x nq` interior Gauss-Legendre volume quadrature points, and
#   (3) all `4 * nq` boundary edge Gauss-Legendre quadrature points
# (Zhang & Shu 2010, JCP 229:3091-3120).  For `p == 1`, a bilinear function
# attains its exact extrema at the 4 corners, so the GLL scan alone is exact.
@inline function _dg_leaf_extrema(V::Matrix{Float64}, li::Int, n::Int,
                                  phi_gl::Union{Nothing,Matrix{Float64}},
                                  tmp_x::Matrix{Float64})
    nv = n * n
    vmin = Inf
    vmax = -Inf
    @inbounds for k in 1:nv
        vk = V[k, li]
        vk < vmin && (vmin = vk)
        vk > vmax && (vmax = vk)
    end
    phi_gl === nothing && return vmin, vmax
    nq = size(phi_gl, 2)
    @inbounds begin
        # 1-D sum-factorized transform along xi: tmp_x[qx, j] = sum_i phi_gl[i, qx] * V[(j-1)*n + i, li]
        for j in 1:n
            off = (j - 1) * n
            for qx in 1:nq
                s = 0.0
                for i in 1:n
                    s += phi_gl[i, qx] * V[off + i, li]
                end
                tmp_x[qx, j] = s
                # Bottom (j == 1) and top (j == n) edge GL points
                if j == 1 || j == n
                    s < vmin && (vmin = s)
                    s > vmax && (vmax = s)
                end
            end
        end
        # Left (i == 1) and right (i == n) edge GL points
        for qy in 1:nq
            sl = 0.0; sr = 0.0
            for j in 1:n
                py = phi_gl[j, qy]
                off = (j - 1) * n
                sl += py * V[off + 1, li]
                sr += py * V[off + n, li]
            end
            sl < vmin && (vmin = sl); sl > vmax && (vmax = sl)
            sr < vmin && (vmin = sr); sr > vmax && (vmax = sr)
        end
        # Interior nq x nq GL volume quadrature points
        for qy in 1:nq, qx in 1:nq
            s = 0.0
            for j in 1:n
                s += phi_gl[j, qy] * tmp_x[qx, j]
            end
            s < vmin && (vmin = s)
            s > vmax && (vmax = s)
        end
    end
    return vmin, vmax
end

# Build leaf-neighbor adjacency list (1..nl) for strictly local conservative
# bound-limiter redistribution (`V2-P1-15`).  Uses exact face-pair adjacency
# when `fps` or `qt` is available, and falls back to shared-DOF adjacency on
# `sq.elem` (which automatically captures 2:1 AMR & periodic seams) when neither
# is supplied.
function _dg_leaf_adjacency(dg::DGField, sq::SemQuad;
                            qt::Union{Nothing,Quadtree}=nothing,
                            fps::Union{Nothing,Vector{FacePair}}=nothing)::Vector{Vector{Int}}
    nl = length(dg.leaves)
    adj = [Int[] for _ in 1:nl]
    lidx = dg.leaf_index
    if fps !== nothing || qt !== nothing
        pairs = fps !== nothing ? fps : face_pairs(qt::Quadtree, sq.geom)
        @inbounds for fp in pairs
            iL = get(lidx, fp.leafL, 0)
            iR = get(lidx, fp.leafR, 0)
            if iL > 0 && iR > 0 && iL != iR
                (iR in adj[iL]) || push!(adj[iL], iR)
                (iL in adj[iR]) || push!(adj[iR], iL)
            end
        end
        for nbrs in adj
            sort!(nbrs)
        end
        return adj
    end
    node_leaves = [Int[] for _ in 1:sq.N]
    @inbounds for li in 1:nl
        ids = sq.elem[dg.leaves[li]]
        for gid in ids
            lst = node_leaves[gid]
            (isempty(lst) || lst[end] != li) && push!(lst, li)
        end
    end
    @inbounds for lst in node_leaves
        m = length(lst)
        m <= 1 && continue
        for a in 1:(m - 1)
            la = lst[a]
            for b in (a + 1):m
                lb = lst[b]
                (lb in adj[la]) || push!(adj[la], lb)
                (la in adj[lb]) || push!(adj[lb], la)
            end
        end
    end
    for nbrs in adj
        sort!(nbrs)
    end
    return adj
end

# Apply a strictly local, permutation-invariant, ring-by-ring BFS conservative
# redistribution of per-leaf clipped mass residuals `src_dm` (`sign_pos == true`
# distributes positive excess `> 0` into headroom `bhi - cbar`; `false` removes
# negative deficit `< 0` from headroom `cbar - blo`).
function _dg_redistribute_local!(V::Matrix{Float64},
                                 cbars::Vector{Float64},
                                 smass::Vector{Float64},
                                 src_leaves::Vector{Int},
                                 src_rem::Vector{Float64},
                                 adj::Vector{Vector{Int}},
                                 sign_pos::Bool,
                                 blo::Float64, bhi::Float64,
                                 n::Int,
                                 phi_gl::Union{Nothing,Matrix{Float64}},
                                 tmp_x::Matrix{Float64})
    ns = length(src_leaves)
    ns == 0 && return nothing
    nv = n * n
    nl = length(cbars)
    ref_tot = sum(src_rem)
    tol_rem = 1.0e-15 * max(ref_tot, 1.0e-30)

    # Exact 2-ring timestamped per-source BFS (`seen_stamp` is O(nl) instead of
    # O(ns * nl) BitVectors): by the triangle inequality on shortest-path distance
    # on any undirected graph, every neighbor of Ring k has distance in {k-1,k,k+1},
    # so stamping Ring k-1 and Ring k (plus newly discovered Ring k+1 nodes) is
    # mathematically identical to per-source visited bitmasks (`V3-P1-02`).
    seen_stamp = zeros(Int, nl)
    stamp_id = 0
    prev_frontiers = [Int[] for _ in 1:ns]
    frontiers = Vector{Vector{Int}}(undef, ns)
    active = Vector{Int}(undef, ns)
    @inbounds for s in 1:ns
        frontiers[s] = Int[src_leaves[s]]
        active[s] = s
    end
    want = zeros(Float64, nl)
    touched = Int[]
    ring_rooms = zeros(Float64, ns)
    next_active = Int[]
    sizehint!(next_active, ns)
    fallback_multisource = false

    while !isempty(active)
        # Compact active sources and check total frontier work for plateau guard
        empty!(next_active)
        work_est = 0
        @inbounds for s in active
            if src_rem[s] > tol_rem && !isempty(frontiers[s])
                push!(next_active, s)
                work_est += length(frontiers[s])
            else
                ring_rooms[s] = 0.0
            end
        end
        isempty(next_active) && break
        # If many sources traverse the same huge zero-headroom plateau, switch
        # remaining deficit to a single O(nl) synchronous multi-source BFS so
        # worst-case runtime & memory stay strictly O(nl) while preserving
        # symmetry, ring-by-ring locality, and exact mass conservation.
        if work_est > 2 * nl
            fallback_multisource = true
            break
        end
        resize!(active, length(next_active))
        copyto!(active, next_active)

        # Advance every active source's frontier by one BFS ring
        any_ring_room = false
        @inbounds for s in active
            stamp_id += 1
            for u in prev_frontiers[s]
                seen_stamp[u] = stamp_id
            end
            for u in frontiers[s]
                seen_stamp[u] = stamp_id
            end
            nxt = Int[]
            rroom = 0.0
            for u in frontiers[s]
                for nb in adj[u]
                    if seen_stamp[nb] != stamp_id
                        seen_stamp[nb] = stamp_id
                        push!(nxt, nb)
                        rm = sign_pos ? max(bhi - cbars[nb], 0.0) * smass[nb] :
                                        max(cbars[nb] - blo, 0.0) * smass[nb]
                        rroom += rm
                    end
                end
            end
            prev_frontiers[s] = frontiers[s]
            frontiers[s] = nxt
            ring_rooms[s] = rroom
            rroom > 0.0 && (any_ring_room = true)
        end
        any_ring_room || continue

        # Accumulate symmetric demands across all leaves in the current ring
        empty!(touched)
        @inbounds for s in active
            rem_s = src_rem[s]
            rroom = ring_rooms[s]
            (rem_s > tol_rem && rroom > 0.0) || continue
            inv_rr = rem_s / rroom
            for nb in frontiers[s]
                rm = sign_pos ? max(bhi - cbars[nb], 0.0) * smass[nb] :
                                max(cbars[nb] - blo, 0.0) * smass[nb]
                rm > 0.0 || continue
                want[nb] == 0.0 && push!(touched, nb)
                want[nb] += inv_rr * rm
            end
        end
        isempty(touched) && continue

        # Compute exact capped acceptance ratio per touched neighbor leaf
        @inbounds for s in active
            rem_s = src_rem[s]
            rroom = ring_rooms[s]
            (rem_s > tol_rem && rroom > 0.0) || continue
            inv_rr = rem_s / rroom
            absorbed = 0.0
            for nb in frontiers[s]
                wnb = want[nb]
                wnb > 0.0 || continue
                rm = sign_pos ? max(bhi - cbars[nb], 0.0) * smass[nb] :
                                max(cbars[nb] - blo, 0.0) * smass[nb]
                rm > 0.0 || continue
                req = inv_rr * rm
                give = min(wnb, rm)
                absorbed += req * (give / wnb)
            end
            src_rem[s] = max(0.0, rem_s - absorbed)
        end

        # Apply the capped conservative updates once per touched neighbor leaf
        @inbounds for nb in touched
            wnb = want[nb]
            want[nb] = 0.0
            wnb > 0.0 || continue
            cb = cbars[nb]
            sm = smass[nb]
            rm = sign_pos ? max(bhi - cb, 0.0) * sm : max(cb - blo, 0.0) * sm
            rm > 0.0 || continue
            give = min(wnb, rm)
            delta = give / sm
            if sign_pos
                cb_new = min(bhi, cb + delta)
                if cb_new >= bhi
                    for k in 1:nv
                        V[k, nb] = bhi
                    end
                    cbars[nb] = bhi
                else
                    for k in 1:nv
                        V[k, nb] += delta
                    end
                    cbars[nb] = cb_new
                    vmin, vmax = _dg_leaf_extrema(V, nb, n, phi_gl, tmp_x)
                    if (isfinite(blo) && vmin < blo) || (isfinite(bhi) && vmax > bhi)
                        th = 1.0
                        isfinite(blo) && vmin < blo && (th = min(th, (cb_new - blo) / (cb_new - vmin)))
                        isfinite(bhi) && vmax > bhi && (th = min(th, (bhi - cb_new) / (vmax - cb_new)))
                        th = clamp(th, 0.0, 1.0)
                        for k in 1:nv
                            V[k, nb] = clamp(cb_new + th * (V[k, nb] - cb_new), blo, bhi)
                        end
                    end
                end
            else
                cb_new = max(blo, cb - delta)
                if cb_new <= blo
                    for k in 1:nv
                        V[k, nb] = blo
                    end
                    cbars[nb] = blo
                else
                    for k in 1:nv
                        V[k, nb] -= delta
                    end
                    cbars[nb] = cb_new
                    vmin, vmax = _dg_leaf_extrema(V, nb, n, phi_gl, tmp_x)
                    if (isfinite(blo) && vmin < blo) || (isfinite(bhi) && vmax > bhi)
                        th = 1.0
                        isfinite(blo) && vmin < blo && (th = min(th, (cb_new - blo) / (cb_new - vmin)))
                        isfinite(bhi) && vmax > bhi && (th = min(th, (bhi - cb_new) / (vmax - cb_new)))
                        th = clamp(th, 0.0, 1.0)
                        for k in 1:nv
                            V[k, nb] = clamp(cb_new + th * (V[k, nb] - cb_new), blo, bhi)
                        end
                    end
                end
            end
        end
    end

    if fallback_multisource
        rem_tot = 0.0
        vis_ms = falses(nl)
        cur_f = Int[]
        nxt_f = Int[]
        @inbounds for s in next_active
            rem_tot += src_rem[s]
            li = src_leaves[s]
            if !vis_ms[li]
                vis_ms[li] = true
                push!(cur_f, li)
            end
        end
        while rem_tot > tol_rem && !isempty(cur_f)
            empty!(nxt_f)
            rroom = 0.0
            @inbounds for u in cur_f
                for nb in adj[u]
                    if !vis_ms[nb]
                        vis_ms[nb] = true
                        push!(nxt_f, nb)
                        rm = sign_pos ? max(bhi - cbars[nb], 0.0) * smass[nb] :
                                        max(cbars[nb] - blo, 0.0) * smass[nb]
                        rroom += rm
                    end
                end
            end
            if rroom > 0.0
                scale = min(1.0, rem_tot / rroom)
                absorbed = 0.0
                @inbounds for nb in nxt_f
                    cb = cbars[nb]
                    sm = smass[nb]
                    rm = sign_pos ? max(bhi - cb, 0.0) * sm : max(cb - blo, 0.0) * sm
                    rm > 0.0 || continue
                    give = scale * rm
                    absorbed += give
                    delta = give / sm
                    if sign_pos
                        cb_new = min(bhi, cb + delta)
                        if cb_new >= bhi
                            for k in 1:nv
                                V[k, nb] = bhi
                            end
                            cbars[nb] = bhi
                        else
                            for k in 1:nv
                                V[k, nb] += delta
                            end
                            cbars[nb] = cb_new
                            vmin, vmax = _dg_leaf_extrema(V, nb, n, phi_gl, tmp_x)
                            if (isfinite(blo) && vmin < blo) || (isfinite(bhi) && vmax > bhi)
                                th = 1.0
                                isfinite(blo) && vmin < blo && (th = min(th, (cb_new - blo) / (cb_new - vmin)))
                                isfinite(bhi) && vmax > bhi && (th = min(th, (bhi - cb_new) / (vmax - cb_new)))
                                th = clamp(th, 0.0, 1.0)
                                for k in 1:nv
                                    V[k, nb] = clamp(cb_new + th * (V[k, nb] - cb_new), blo, bhi)
                                end
                            end
                        end
                    else
                        cb_new = max(blo, cb - delta)
                        if cb_new <= blo
                            for k in 1:nv
                                V[k, nb] = blo
                            end
                            cbars[nb] = blo
                        else
                            for k in 1:nv
                                V[k, nb] -= delta
                            end
                            cbars[nb] = cb_new
                            vmin, vmax = _dg_leaf_extrema(V, nb, n, phi_gl, tmp_x)
                            if (isfinite(blo) && vmin < blo) || (isfinite(bhi) && vmax > bhi)
                                th = 1.0
                                isfinite(blo) && vmin < blo && (th = min(th, (cb_new - blo) / (cb_new - vmin)))
                                isfinite(bhi) && vmax > bhi && (th = min(th, (bhi - cb_new) / (vmax - cb_new)))
                                th = clamp(th, 0.0, 1.0)
                                for k in 1:nv
                                    V[k, nb] = clamp(cb_new + th * (V[k, nb] - cb_new), blo, bhi)
                                end
                            end
                        end
                    end
                end
                rem_tot = max(0.0, rem_tot - absorbed)
            end
            cur_f, nxt_f = nxt_f, cur_f
        end
    end
    return nothing
end

"""
    dg_limit_bounds!(dg::DGField, sq::SemQuad;
                     bounds=dg.bounds, masses=nothing,
                     conserve_mass=true, qt=nothing, adj=nothing) -> DGField

Apply the Zhang & Shu (2010, JCP 229:3091–3120) positivity/bound-preserving
scaling limiter to every leaf of `dg`:

    C_k <- C_bar + theta_K * (C_k - C_bar),
    theta_K = min(1, (C_bar - C_min)/(C_bar - m_K), (C_max - C_bar)/(M_K - C_bar)),

enforcing `bounds[1] <= C_k <= bounds[2]` at every GLL node and Gauss–Legendre
volume/edge quadrature point while preserving each leaf's cell mean `C_bar` to
machine precision and retaining optimal high-order accuracy in smooth regions.

When `conserve_mass = true` (default) and a non-locally-divergence-free velocity
field (such as Taylor–Hood `Q_2/Q_1` Stokes) or closed-wall surface diffusion
pushes any individual leaf's cell mean slightly outside `bounds`, the clipped
mass residual is conservatively redistributed through **strictly local,
ring-by-ring BFS face-neighbor neighborhoods** around each clipped leaf
(Bochev, Ridzal & Shashkov 2013; `V2-P1-15`), preserving global mass to machine
precision (`< 1e-13`) and strict pointwise/GL bounds without cross-domain mass
teleportation.  Pass `qt` or precomputed `adj` to reuse face-pair adjacency;
otherwise shared-DOF leaf adjacency is built lazily only when clipping occurs.
"""
function dg_limit_bounds!(dg::DGField, sq::SemQuad;
                          bounds::Tuple{Real,Real}=dg.bounds,
                          masses::Union{Nothing,Matrix{Float64}}=nothing,
                          conserve_mass::Bool=true,
                          qt::Union{Nothing,Quadtree}=nothing,
                          adj::Union{Nothing,Vector{Vector{Int}}}=nothing,
                          rho_fun::Union{Nothing,Function}=nothing)
    blo = Float64(bounds[1]); bhi = Float64(bounds[2])
    (!isfinite(blo) && !isfinite(bhi)) && return dg
    M = masses === nothing ? _dg_leaf_masses(sq, dg.leaves; rho_fun=rho_fun) : masses
    n = dg.n
    nv = n * n
    nl = length(dg.leaves)
    V = dg.vals
    phi_gl = dg.p >= 2 ? make_fedata(dg.p, max(dg.p - 1, 1)).phi_v : nothing
    tmp_x = phi_gl === nothing ? Matrix{Float64}(undef, 0, 0) :
            Matrix{Float64}(undef, size(phi_gl, 2), n)
    cbars = conserve_mass ? Vector{Float64}(undef, nl) : Float64[]
    smass = conserve_mass ? Vector{Float64}(undef, nl) : Float64[]
    pos_leaves = Int[]
    pos_rem = Float64[]
    neg_leaves = Int[]
    neg_rem = Float64[]

    @inbounds for li in 1:nl
        s_val = 0.0
        s_m = 0.0
        for k in 1:nv
            mk = M[k, li]
            s_val += mk * V[k, li]
            s_m += mk
        end
        cbar = s_val / s_m
        if conserve_mass
            cbars[li] = cbar
            smass[li] = s_m
        end
        vmin, vmax = _dg_leaf_extrema(V, li, n, phi_gl, tmp_x)
        (vmin >= blo && vmax <= bhi) && continue
        if isfinite(blo) && cbar <= blo
            if conserve_mass
                dmi = blo * s_m - s_val
                if dmi > 0.0
                    push!(neg_leaves, li)
                    push!(neg_rem, dmi)
                end
                cbars[li] = blo
            end
            for k in 1:nv
                V[k, li] = blo
            end
            continue
        elseif isfinite(bhi) && cbar >= bhi
            if conserve_mass
                dmi = s_val - bhi * s_m
                if dmi > 0.0
                    push!(pos_leaves, li)
                    push!(pos_rem, dmi)
                end
                cbars[li] = bhi
            end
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

    # Strictly local BFS ring-by-ring conservative mass redistribution (zero-op if no clip).
    # Supports both two-sided and half-bounded intervals (e.g. `(0.0, Inf)`, `V3-P2-01`).
    if conserve_mass && (!isempty(pos_leaves) || !isempty(neg_leaves))
        adj_use = adj !== nothing ? adj : _dg_leaf_adjacency(dg, sq; qt=qt)
        if !isempty(pos_leaves)
            _dg_redistribute_local!(V, cbars, smass, pos_leaves, pos_rem,
                                    adj_use, true, blo, bhi, n, phi_gl, tmp_x)
        end
        if !isempty(neg_leaves)
            _dg_redistribute_local!(V, cbars, smass, neg_leaves, neg_rem,
                                    adj_use, false, blo, bhi, n, phi_gl, tmp_x)
        end
    end
    return dg
end
