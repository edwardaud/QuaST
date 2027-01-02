# ---------------------------------------------------------------------------
# Bounded Particle-to-Grid (P2G) projection
# ---------------------------------------------------------------------------

"""
    project_tracers_to_leaves(swarm, sq; field=1, fallback=0.0) -> Dict{NTuple{3,Int},Float64}

Compute the arithmetic cell average (Tackley & King 2003 tracer-ratio average)
of compositional field `field` on every leaf of `sq`.  Leaves with zero
particles receive `fallback`.
"""
function project_tracers_to_leaves(swarm::TracerSwarm, sq::SemQuad;
                                   field::Int=1, fallback::Float64=0.0)
    1 <= field <= size(swarm.C, 1) ||
        throw(ArgumentError("field index $field out of range 1:$(size(swarm.C, 1))"))
    lset = Set(sq.leaves)
    sums = Dict{NTuple{3,Int},Float64}(lf => 0.0 for lf in sq.leaves)
    wsums = Dict{NTuple{3,Int},Float64}(lf => 0.0 for lf in sq.leaves)
    g = sq.geom
    sw_w = swarm.w
    @inbounds for k in eachindex(swarm.x)
        lf, _, _ = _locate_particle_ref(g, sq, lset, swarm.leaf[k],
                                        swarm.x[k], swarm.y[k])
        swarm.leaf[k] = lf
        wk = sw_w[k]
        sums[lf] += wk * swarm.C[field, k]
        wsums[lf] += wk
    end
    out = Dict{NTuple{3,Int},Float64}()
    sizehint!(out, length(sq.leaves))
    for lf in sq.leaves
        ws = wsums[lf]
        out[lf] = ws > 0.0 ? sums[lf] / ws : fallback
    end
    return out
end

# Locate 1-D sub-interval i in 1:p such that xi in [nodes[i], nodes[i+1]] and
# return (i, s) with s in [0, 1].  Strictly non-negative partition of unity.
@inline function _gll_subcell(nodes::Vector{Float64}, p::Int, xi::Float64)
    @inbounds begin
        if xi <= nodes[1]
            return (1, 0.0)
        elseif xi >= nodes[p + 1]
            return (p, 1.0)
        end
        i = 1
        while i < p && xi > nodes[i + 1]
            i += 1
        end
        s = (xi - nodes[i]) / (nodes[i + 1] - nodes[i])
        return (i, clamp(s, 0.0, 1.0))
    end
end

# Fill empty leaves (cnt == 0) via deterministic synchronous BFS averaging
# across face neighbors (`face_pairs(qt, g)`).  Zero-allocation fast exit when
# every leaf is populated.  Any still-empty leaf (e.g. empty swarm) gets `fb`.
function _bfs_fill_empty_leaves!(leaf_val::Vector{Float64},
                                 leaf_cnt::Vector{Int},
                                 sq::SemQuad, qt::Quadtree,
                                 fb::Float64)
    nl = length(sq.leaves)
    has_empty = false
    @inbounds for li in 1:nl
        if leaf_cnt[li] == 0
            has_empty = true
            break
        end
    end
    has_empty || return leaf_val
    lidx = Dict{NTuple{3,Int},Int}()
    sizehint!(lidx, nl)
    @inbounds for li in 1:nl
        lidx[sq.leaves[li]] = li
    end
    nbrs = [Int[] for _ in 1:nl]
    for fp in face_pairs(qt, sq.geom)
        iL = get(lidx, fp.leafL, 0)
        iR = get(lidx, fp.leafR, 0)
        if iL > 0 && iR > 0 && iL != iR
            push!(nbrs[iL], iR)
            push!(nbrs[iR], iL)
        end
    end
    filled = BitVector(undef, nl)
    @inbounds for li in 1:nl
        filled[li] = leaf_cnt[li] > 0
    end
    next_val = copy(leaf_val)
    newly = Int[]
    while true
        empty!(newly)
        @inbounds for li in 1:nl
            filled[li] && continue
            s = 0.0
            c = 0
            for nb in nbrs[li]
                if filled[nb]
                    s += leaf_val[nb]
                    c += 1
                end
            end
            if c > 0
                next_val[li] = s / c
                push!(newly, li)
            end
        end
        isempty(newly) && break
        @inbounds for li in newly
            leaf_val[li] = next_val[li]
            filled[li] = true
        end
    end
    @inbounds for li in 1:nl
        filled[li] || (leaf_val[li] = fb)
    end
    return leaf_val
end

# Enforce BOTH exact hanging-node C^0 conformity (`out[slave] == sum w_j out[m_j]`)
# AND strict nodal bounds `lo <= out[gid] <= hi` simultaneously.  First clamps
# free nodes to `[lo, hi]` and evaluates slaves; if every slave is already in
# `[lo, hi]`, returns immediately.  Otherwise applies Zhang-Shu edge scaling to
# the interior coarse-edge masters `ms[2:end-1]` toward the linear chord between
# the unchanged corner endpoints `(ms[1], ms[end])`, guaranteeing zero conflict
# with neighboring edges and machine-precision C^0 conformity.
function _enforce_hanging_c0_bounded!(out::Vector{Float64}, sq::SemQuad,
                                      cons::Dict{Int,Tuple{Vector{Int},Vector{Float64}}},
                                      lo::Float64, hi::Float64)
    if isempty(cons)
        @inbounds for gid in eachindex(out)
            out[gid] = clamp(out[gid], lo, hi)
        end
        return out
    end
    @inbounds for gid in eachindex(out)
        haskey(cons, gid) || (out[gid] = clamp(out[gid], lo, hi))
    end
    any_viol = false
    for (slave, (ms, ws)) in cons
        s = 0.0
        @inbounds for j in eachindex(ms)
            s += ws[j] * out[ms[j]]
        end
        out[slave] = s
        if s < lo || s > hi
            any_viol = true
        end
    end
    any_viol || return out
    n = sq.p + 1
    nodes = sq.xi
    # Group standard 2:1 coarse edges by their ordered master tuple.
    edge_slaves = Dict{Vector{Int},Vector{Int}}()
    general_slaves = Int[]
    for (slave, (ms, _)) in cons
        if length(ms) == n && n >= 3
            vec = get!(edge_slaves, ms) do
                Int[]
            end
            push!(vec, slave)
        else
            push!(general_slaves, slave)
        end
    end
    for (ms, slaves) in edge_slaves
        u1 = out[ms[1]]
        un = out[ms[n]]
        # Linear chord values at the coarse edge GLL nodes (always in [lo, hi]).
        ulin_m = Vector{Float64}(undef, n)
        @inbounds for j in 1:n
            t = 0.5 * (nodes[j] + 1.0)
            ulin_m[j] = clamp((1.0 - t) * u1 + t * un, lo, hi)
        end
        theta = 1.0
        for slave in slaves
            _, ws = cons[slave]
            u_s = out[slave]
            u_s >= lo && u_s <= hi && continue
            u_lin_s = 0.0
            @inbounds for j in 1:n
                u_lin_s += ws[j] * ulin_m[j]
            end
            u_lin_s = clamp(u_lin_s, lo, hi)
            if u_s > hi
                denom = u_s - u_lin_s
                th = denom > 0.0 ? (hi - u_lin_s) / denom : 0.0
            else
                denom = u_lin_s - u_s
                th = denom > 0.0 ? (u_lin_s - lo) / denom : 0.0
            end
            th < theta && (theta = th)
        end
        if theta < 1.0
            theta = max(0.0, theta * (1.0 - 1.0e-13))
            @inbounds for j in 2:(n - 1)
                out[ms[j]] = clamp(ulin_m[j] + theta * (out[ms[j]] - ulin_m[j]), lo, hi)
            end
        end
    end
    # Fallback for non-standard multi-level resolved constraints, if any exist.
    if !isempty(general_slaves)
        for _ in 1:8
            changed = false
            for slave in general_slaves
                ms, ws = cons[slave]
                u_s = 0.0
                @inbounds for j in eachindex(ms)
                    u_s += ws[j] * out[ms[j]]
                end
                if u_s < lo || u_s > hi
                    ubar = clamp(sum(out[m] for m in ms) / length(ms), lo, hi)
                    denom = u_s > hi ? (u_s - ubar) : (ubar - u_s)
                    th = if denom > 0.0
                        clamp((u_s > hi ? (hi - ubar) : (ubar - lo)) / denom, 0.0, 1.0) *
                        (1.0 - 1.0e-13)
                    else
                        0.0
                    end
                    @inbounds for m in ms
                        out[m] = clamp(ubar + th * (out[m] - ubar), lo, hi)
                    end
                    changed = true
                end
            end
            changed || break
        end
    end
    for (slave, (ms, ws)) in cons
        s = 0.0
        @inbounds for j in eachindex(ms)
            s += ws[j] * out[ms[j]]
        end
        out[slave] = s
    end
    return out
end

"""
    project_tracer_property_to_semquad(swarm, values, sq, qt; method=:lumped,
                                       clamp_bounds=nothing, fallback=nothing)
        -> Vector{Float64}

Project an arbitrary per-particle scalar vector `values` (length `length(swarm)`)
onto the `SemQuad` nodal space `sq` with hanging-node conformity enforced on
`qt`.  Used both by [`project_tracers_to_semquad`](@ref) and for projecting
particle-borne history fields (`swarm.chi`, `swarm.txx`, `swarm.tyy`,
`swarm.txy`) onto the SEM mesh.

- `method = :lumped` (default): strictly non-negative piecewise-bilinear (`Q_1`)
  partition-of-unity hat weights on each leaf's `p x p` GLL sub-grid (exact
  constant preservation, zero overshoot/undershoot).
- `method = :cell_average`: arithmetic average per leaf, distributed to shared
  leaf nodes weighted by physical leaf measure.
"""
function project_tracer_property_to_semquad(swarm::TracerSwarm,
                                            values::AbstractVector{Float64},
                                            sq::SemQuad, qt::Quadtree;
                                            method::Symbol=:lumped,
                                            clamp_bounds::Union{Nothing,Tuple{Float64,Float64}}=nothing,
                                            fallback::Union{Nothing,Float64}=nothing,
                                            nthreads::Int=1)
    np = length(swarm.x)
    length(values) == np ||
        throw(ArgumentError("values length ($(length(values))) != length(swarm) ($np)"))
    method in (:lumped, :cell_average) ||
        throw(ArgumentError("project_tracer_property_to_semquad: method must be :lumped or :cell_average, got :$method"))
    lset = Set(sq.leaves)
    sw_w = swarm.w
    fb = if fallback !== nothing
        fallback
    elseif np > 0
        ws_tot = 0.0; vs_tot = 0.0
        @inbounds for k in 1:np
            wk = sw_w[k]
            ws_tot += wk
            vs_tot += wk * values[k]
        end
        ws_tot > 0.0 ? vs_tot / ws_tot : sum(values) / np
    else
        0.0
    end
    use_bfs = (fallback === nothing && np > 0)
    N = sq.N
    n = sq.p + 1
    nl = length(sq.leaves)
    lidx_all = Dict{NTuple{3,Int},Int}()
    sizehint!(lidx_all, nl)
    @inbounds for li in 1:nl
        lidx_all[sq.leaves[li]] = li
    end
    leaf_val = Vector{Float64}(undef, nl)
    leaf_cnt = zeros(Int, nl)
    leaf_wsum = zeros(Float64, nl)
    num = zeros(Float64, N)
    den = zeros(Float64, N)
    g = sq.geom
    nt = _par_thread_count(nthreads, np)

    if method === :cell_average
        if nt <= 1
            leaf_sum = zeros(Float64, nl)
            @inbounds for k in 1:np
                lf, _, _ = _locate_particle_ref(g, sq, lset, swarm.leaf[k],
                                                swarm.x[k], swarm.y[k])
                swarm.leaf[k] = lf
                li = lidx_all[lf]
                wk = sw_w[k]
                leaf_sum[li] += wk * values[k]
                leaf_wsum[li] += wk
                leaf_cnt[li] += 1
            end
            @inbounds for li in 1:nl
                ws = leaf_wsum[li]
                leaf_val[li] = ws > 0.0 ? leaf_sum[li] / ws : fb
            end
        else
            sums_b = [zeros(Float64, nl) for _ in 1:nt]
            wsums_b = [zeros(Float64, nl) for _ in 1:nt]
            cnts_b = [zeros(Int, nl) for _ in 1:nt]
            _par_for_chunks!(np, nt) do b, rng
                local sb = sums_b[b]; local wb = wsums_b[b]; local cb = cnts_b[b]
                @inbounds for k in rng
                    lf, _, _ = _locate_particle_ref(g, sq, lset, swarm.leaf[k],
                                                    swarm.x[k], swarm.y[k])
                    swarm.leaf[k] = lf
                    li = lidx_all[lf]
                    wk = sw_w[k]
                    sb[li] += wk * values[k]
                    wb[li] += wk
                    cb[li] += 1
                end
            end
            @inbounds for li in 1:nl
                s = 0.0; ws = 0.0; c = 0
                for b in 1:nt
                    s += sums_b[b][li]
                    ws += wsums_b[b][li]
                    c += cnts_b[b][li]
                end
                leaf_wsum[li] = ws
                leaf_cnt[li] = c
                leaf_val[li] = ws > 0.0 ? s / ws : fb
            end
        end
        use_bfs && _bfs_fill_empty_leaves!(leaf_val, leaf_cnt, sq, qt, fb)
        # Scale-invariant geometric vertex-angle weights (`1` corner, `2` edge-
        # interior, `4` leaf-interior) eliminate the 4:1 coarse-leaf bias on 2:1
        # AMR interfaces while preserving exact symmetric averaging (`V2-P1-14`).
        @inbounds for li in 1:nl
            lf = sq.leaves[li]
            ids = sq.elem[lf]
            val = leaf_val[li]
            for j in 1:n
                wy = (j == 1 || j == n) ? 1.0 : 2.0
                row = (j - 1) * n
                for i in 1:n
                    wx = (i == 1 || i == n) ? 1.0 : 2.0
                    wa = wx * wy
                    gid = ids[row + i]
                    num[gid] += wa * val
                    den[gid] += wa
                end
            end
        end
    else
        # Volume-weight-aware, 2:1-AMR-unbiased Q_1-on-GLL-subgrid nodal
        # accumulation (`V2-P1-14`): each particle carries its leaf-normalized
        # volume fraction `w_k / sum_{p in leaf} w_p`, so within-leaf mass ratios
        # (and 2*pi*R on AxisymmetricShell) are exact while every populated leaf
        # contributes unit total weight across 2:1 AMR interfaces.
        nodes = sq.xi
        p = sq.p
        plis = Vector{Int}(undef, np)
        pxis = Vector{Float64}(undef, np)
        petas = Vector{Float64}(undef, np)
        if nt <= 1
            leaf_sum = zeros(Float64, nl)
            @inbounds for k in 1:np
                lf, xi, eta = _locate_particle_ref(g, sq, lset, swarm.leaf[k],
                                                   swarm.x[k], swarm.y[k])
                swarm.leaf[k] = lf
                li = lidx_all[lf]
                plis[k] = li
                pxis[k] = xi
                petas[k] = eta
                wk = sw_w[k]
                leaf_sum[li] += wk * values[k]
                leaf_wsum[li] += wk
                leaf_cnt[li] += 1
            end
            @inbounds for li in 1:nl
                ws = leaf_wsum[li]
                leaf_val[li] = ws > 0.0 ? leaf_sum[li] / ws : fb
            end
            @inbounds for k in 1:np
                li = plis[k]
                ws = leaf_wsum[li]
                wf = ws > 0.0 ? (sw_w[k] / ws) : 1.0
                ck = values[k]
                ix, sx = _gll_subcell(nodes, p, pxis[k])
                iy, sy = _gll_subcell(nodes, p, petas[k])
                ids = sq.elem[sq.leaves[li]]
                w00 = wf * (1.0 - sx) * (1.0 - sy)
                w10 = wf * sx * (1.0 - sy)
                w01 = wf * (1.0 - sx) * sy
                w11 = wf * sx * sy
                g00 = ids[(iy - 1) * n + ix]
                g10 = ids[(iy - 1) * n + ix + 1]
                g01 = ids[iy * n + ix]
                g11 = ids[iy * n + ix + 1]
                num[g00] += w00 * ck; den[g00] += w00
                num[g10] += w10 * ck; den[g10] += w10
                num[g01] += w01 * ck; den[g01] += w01
                num[g11] += w11 * ck; den[g11] += w11
            end
        else
            lsum_b = [zeros(Float64, nl) for _ in 1:nt]
            lwsum_b = [zeros(Float64, nl) for _ in 1:nt]
            lcnt_b = [zeros(Int, nl) for _ in 1:nt]
            _par_for_chunks!(np, nt) do b, rng
                local sb = lsum_b[b]; local wb = lwsum_b[b]; local cb = lcnt_b[b]
                @inbounds for k in rng
                    lf, xi, eta = _locate_particle_ref(g, sq, lset, swarm.leaf[k],
                                                       swarm.x[k], swarm.y[k])
                    swarm.leaf[k] = lf
                    li = lidx_all[lf]
                    plis[k] = li
                    pxis[k] = xi
                    petas[k] = eta
                    wk = sw_w[k]
                    sb[li] += wk * values[k]
                    wb[li] += wk
                    cb[li] += 1
                end
            end
            @inbounds for li in 1:nl
                s = 0.0; ws = 0.0; c = 0
                for b in 1:nt
                    s += lsum_b[b][li]
                    ws += lwsum_b[b][li]
                    c += lcnt_b[b][li]
                end
                leaf_wsum[li] = ws
                leaf_cnt[li] = c
                leaf_val[li] = ws > 0.0 ? s / ws : fb
            end
            num_b = [zeros(Float64, N) for _ in 1:nt]
            den_b = [zeros(Float64, N) for _ in 1:nt]
            _par_for_chunks!(np, nt) do b, rng
                local nb = num_b[b]; local db = den_b[b]
                @inbounds for k in rng
                    li = plis[k]
                    ws = leaf_wsum[li]
                    wf = ws > 0.0 ? (sw_w[k] / ws) : 1.0
                    ck = values[k]
                    ix, sx = _gll_subcell(nodes, p, pxis[k])
                    iy, sy = _gll_subcell(nodes, p, petas[k])
                    ids = sq.elem[sq.leaves[li]]
                    w00 = wf * (1.0 - sx) * (1.0 - sy)
                    w10 = wf * sx * (1.0 - sy)
                    w01 = wf * (1.0 - sx) * sy
                    w11 = wf * sx * sy
                    g00 = ids[(iy - 1) * n + ix]
                    g10 = ids[(iy - 1) * n + ix + 1]
                    g01 = ids[iy * n + ix]
                    g11 = ids[iy * n + ix + 1]
                    nb[g00] += w00 * ck; db[g00] += w00
                    nb[g10] += w10 * ck; db[g10] += w10
                    nb[g01] += w01 * ck; db[g01] += w01
                    nb[g11] += w11 * ck; db[g11] += w11
                end
            end
            # Deterministic block-order reduction
            @inbounds for b in 1:nt
                num .+= num_b[b]
                den .+= den_b[b]
            end
        end
        use_bfs && _bfs_fill_empty_leaves!(leaf_val, leaf_cnt, sq, qt, fb)
        # Fill any node that received zero particle weight symmetrically across
        # every touching leaf using scale-invariant geometric vertex-angle weights.
        has_zero = false
        @inbounds for gid in 1:N
            if den[gid] == 0.0
                has_zero = true
                break
            end
        end
        if has_zero
            zmask = Vector{Bool}(undef, N)
            @inbounds for gid in 1:N
                zmask[gid] = (den[gid] == 0.0)
            end
            @inbounds for li in 1:nl
                ids = sq.elem[sq.leaves[li]]
                lval = leaf_val[li]
                for j in 1:n
                    wy = (j == 1 || j == n) ? 1.0 : 2.0
                    row = (j - 1) * n
                    for i in 1:n
                        gid = ids[row + i]
                        if zmask[gid]
                            wa = ((i == 1 || i == n) ? 1.0 : 2.0) * wy
                            num[gid] += wa * lval
                            den[gid] += wa
                        end
                    end
                end
            end
        end
    end

    out = Vector{Float64}(undef, N)
    @inbounds for gid in 1:N
        out[gid] = den[gid] > 0.0 ? num[gid] / den[gid] : fb
    end
    # Enforce hanging-node conformity and bounds simultaneously so the projected
    # field is both C^0 across 2:1 refinement interfaces and overshoot-free.
    cons = semquad_constraints(sq, qt)
    if clamp_bounds !== nothing
        lo, hi = clamp_bounds
        _enforce_hanging_c0_bounded!(out, sq, cons, lo, hi)
    elseif np > 0 && !isempty(cons)
        cmin = minimum(values)
        cmax = maximum(values)
        _enforce_hanging_c0_bounded!(out, sq, cons, cmin, cmax)
    else
        for (slave, (ms, ws)) in cons
            s = 0.0
            @inbounds for j in eachindex(ms)
                s += ws[j] * out[ms[j]]
            end
            out[slave] = s
        end
    end
    return out
end

"""
    project_tracers_to_semquad(swarm, sq, qt; field=1, method=:lumped,
                               clamp_bounds=nothing, fallback=nothing)
        -> Vector{Float64}

Project compositional field `field` of `swarm` onto the `SemQuad` nodal space
`sq` with hanging-node conformity enforced on `qt`.  Delegates to
[`project_tracer_property_to_semquad`](@ref).
"""
function project_tracers_to_semquad(swarm::TracerSwarm, sq::SemQuad,
                                    qt::Quadtree; field::Int=1,
                                    method::Symbol=:lumped,
                                    clamp_bounds::Union{Nothing,Tuple{Float64,Float64}}=nothing,
                                    fallback::Union{Nothing,Float64}=nothing,
                                    nthreads::Int=1)
    1 <= field <= size(swarm.C, 1) ||
        throw(ArgumentError("field index $field out of range 1:$(size(swarm.C, 1))"))
    return project_tracer_property_to_semquad(swarm, @view(swarm.C[field, :]),
                                              sq, qt; method=method,
                                              clamp_bounds=clamp_bounds,
                                              fallback=fallback,
                                              nthreads=nthreads)
end

# ---------------------------------------------------------------------------
# Thermochemical entrainment diagnostic (van Keken et al. 1997)
# ---------------------------------------------------------------------------

"""
    semquad_entrainment(sq, qt, C_field; y_above=0.2, layer_height=y_above) -> Float64

Entrainment diagnostic of a compositional field `C_field` (van Keken et al.
1997; Tackley & King 2003):

    e = (1 / (A_layer)) * int_{h(x, y) > y_above} C(x, y) dV,

where `h` is the physical height (`y` on `CartesianBox`, `height(g, x, y)` on
mapped geometries) and `A_layer = (layer_height / 1.0) * total_measure(g, sq)`
(so on a box of width `Lx` and height 1, `A_layer = Lx * layer_height`).
"""
function semquad_entrainment(sq::SemQuad, qt::Quadtree, C_field::Vector{Float64};
                             y_above::Float64=0.2,
                             layer_height::Float64=y_above)
    length(C_field) == sq.N ||
        throw(ArgumentError("C_field length ($(length(C_field))) must match sq.N ($(sq.N))"))
    layer_height > 0.0 ||
        throw(ArgumentError("layer_height must be > 0, got $layer_height"))
    g = sq.geom
    p = sq.p
    n = p + 1
    fd = make_fedata(p, p - 1)
    ent = 0.0
    if g isa CartesianBox
        for lf in sq.leaves
            hx = leaf_hx(sq, lf[1])
            hy = leaf_hy(sq, lf[1])
            y0 = lf[3] * hy
            ids = sq.elem[lf]
            for qy in 1:fd.nq, qx in 1:fd.nq
                y = y0 + 0.5 * (fd.gl_x[qy] + 1.0) * hy
                y > y_above || continue
                w = 0.25 * hx * hy * fd.gl_w[qx] * fd.gl_w[qy]
                cq = 0.0
                @inbounds for j in 1:n, i in 1:n
                    cq += C_field[ids[(j - 1) * n + i]] *
                          fd.phi_v[i, qx] * fd.phi_v[j, qy]
                end
                ent += w * cq
            end
        end
        return ent / (total_area(qt) * layer_height)
    end
    for lf in sq.leaves
        m = leaf_metric(g, sq, lf, fd)
        ids = sq.elem[lf]
        for qy in 1:fd.nq, qx in 1:fd.nq
            x, y = quad_point(m, sq, lf, fd, qx, qy)
            height(g, x, y) > y_above || continue
            w = quad_measure(m, fd, qx, qy)
            cq = 0.0
            @inbounds for j in 1:n, i in 1:n
                cq += C_field[ids[(j - 1) * n + i]] *
                      fd.phi_v[i, qx] * fd.phi_v[j, qy]
            end
            ent += w * cq
        end
    end
    layer_vol = if g isa PolarAnnulus
        0.5 * g.Φ * ((g.R0 + layer_height)^2 - g.R0^2)
    elseif g isa FreeSurfaceAnnulus
        # `height(g::FreeSurfaceAnnulus, x, y)` is normalized in `[0, 1]`
        # (`(r - R0)/(R1 - R0)`), so scale `layer_height` by `dR = R1 - R0` (`V6-P1-12a`).
        dR = g.R1 - g.R0
        0.5 * g.Φ * ((g.R0 + layer_height * dR)^2 - g.R0^2)
    elseif g isa AxisymmetricShell
        (2.0 * pi / 3.0) * (sin(g.phi_max) - sin(g.phi_min)) *
            ((g.R0 + layer_height)^3 - g.R0^3)
    else
        total_measure(g, sq, fd) * layer_height
    end
    return ent / layer_vol
end
