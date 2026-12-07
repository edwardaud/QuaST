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
    cnts = Dict{NTuple{3,Int},Int}(lf => 0 for lf in sq.leaves)
    g = sq.geom
    @inbounds for k in eachindex(swarm.x)
        lf, _, _ = _locate_particle_ref(g, sq, lset, swarm.leaf[k],
                                        swarm.x[k], swarm.y[k])
        swarm.leaf[k] = lf
        sums[lf] += swarm.C[field, k]
        cnts[lf] += 1
    end
    out = Dict{NTuple{3,Int},Float64}()
    sizehint!(out, length(sq.leaves))
    for lf in sq.leaves
        c = cnts[lf]
        out[lf] = c > 0 ? sums[lf] / c : fallback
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
    fb = fallback !== nothing ? fallback :
         (np > 0 ? sum(values) / np : 0.0)
    N = sq.N
    n = sq.p + 1
    num = zeros(Float64, N)
    den = zeros(Float64, N)
    g = sq.geom
    nt = _par_thread_count(nthreads, np)

    if method === :cell_average
        if nt <= 1
            sums = Dict{NTuple{3,Int},Float64}(lf => 0.0 for lf in sq.leaves)
            cnts = Dict{NTuple{3,Int},Int}(lf => 0 for lf in sq.leaves)
            @inbounds for k in 1:np
                lf, _, _ = _locate_particle_ref(g, sq, lset, swarm.leaf[k],
                                                swarm.x[k], swarm.y[k])
                swarm.leaf[k] = lf
                sums[lf] += values[k]
                cnts[lf] += 1
            end
            for lf in sq.leaves
                area = leaf_measure(g, sq, lf)
                c = cnts[lf]
                val = c > 0 ? sums[lf] / c : fb
                ids = sq.elem[lf]
                @inbounds for gid in ids
                    num[gid] += area * val
                    den[gid] += area
                end
            end
        else
            nl_c = length(sq.leaves)
            lidx_c = Dict{NTuple{3,Int},Int}(lf => i for (i, lf) in enumerate(sq.leaves))
            sums_b = [zeros(Float64, nl_c) for _ in 1:nt]
            cnts_b = [zeros(Int, nl_c) for _ in 1:nt]
            _par_for_chunks!(np, nt) do b, rng
                local sb = sums_b[b]; local cb = cnts_b[b]
                @inbounds for k in rng
                    lf, _, _ = _locate_particle_ref(g, sq, lset, swarm.leaf[k],
                                                    swarm.x[k], swarm.y[k])
                    swarm.leaf[k] = lf
                    li = lidx_c[lf]
                    sb[li] += values[k]
                    cb[li] += 1
                end
            end
            @inbounds for li in 1:nl_c
                s = 0.0; c = 0
                for b in 1:nt
                    s += sums_b[b][li]
                    c += cnts_b[b][li]
                end
                lf = sq.leaves[li]
                area = leaf_measure(g, sq, lf)
                val = c > 0 ? s / c : fb
                for gid in sq.elem[lf]
                    num[gid] += area * val
                    den[gid] += area
                end
            end
        end
    else
        # Non-negative Q_1-on-GLL-subgrid partition-of-unity nodal accumulation
        nodes = sq.xi
        p = sq.p
        if nt <= 1
            leaf_sum = Dict{NTuple{3,Int},Float64}()
            leaf_cnt = Dict{NTuple{3,Int},Int}()
            sizehint!(leaf_sum, length(sq.leaves))
            sizehint!(leaf_cnt, length(sq.leaves))
            @inbounds for k in 1:np
                xk = swarm.x[k]
                yk = swarm.y[k]
                ck = values[k]
                lf, xi, eta = _locate_particle_ref(g, sq, lset, swarm.leaf[k], xk, yk)
                swarm.leaf[k] = lf
                leaf_sum[lf] = get(leaf_sum, lf, 0.0) + ck
                leaf_cnt[lf] = get(leaf_cnt, lf, 0) + 1
                ix, sx = _gll_subcell(nodes, p, xi)
                iy, sy = _gll_subcell(nodes, p, eta)
                ids = sq.elem[lf]
                w00 = (1.0 - sx) * (1.0 - sy)
                w10 = sx * (1.0 - sy)
                w01 = (1.0 - sx) * sy
                w11 = sx * sy
                g00 = ids[(iy - 1) * n + ix]
                g10 = ids[(iy - 1) * n + ix + 1]
                g01 = ids[iy * n + ix]
                g11 = ids[iy * n + ix + 1]
                num[g00] += w00 * ck; den[g00] += w00
                num[g10] += w10 * ck; den[g10] += w10
                num[g01] += w01 * ck; den[g01] += w01
                num[g11] += w11 * ck; den[g11] += w11
            end
            # Fill any node that received zero particle weight from its leaf average
            for lf in sq.leaves
                ids = sq.elem[lf]
                cnt = get(leaf_cnt, lf, 0)
                lval = cnt > 0 ? leaf_sum[lf] / cnt : fb
                @inbounds for gid in ids
                    if den[gid] == 0.0
                        num[gid] += lval
                        den[gid] += 1.0
                    end
                end
            end
        else
            nl_l = length(sq.leaves)
            lidx_l = Dict{NTuple{3,Int},Int}(lf => i for (i, lf) in enumerate(sq.leaves))
            num_b = [zeros(Float64, N) for _ in 1:nt]
            den_b = [zeros(Float64, N) for _ in 1:nt]
            lsum_b = [zeros(Float64, nl_l) for _ in 1:nt]
            lcnt_b = [zeros(Int, nl_l) for _ in 1:nt]
            _par_for_chunks!(np, nt) do b, rng
                local nb = num_b[b]; local db = den_b[b]
                local sb = lsum_b[b]; local cb = lcnt_b[b]
                @inbounds for k in rng
                    xk = swarm.x[k]
                    yk = swarm.y[k]
                    ck = values[k]
                    lf, xi, eta = _locate_particle_ref(g, sq, lset, swarm.leaf[k], xk, yk)
                    swarm.leaf[k] = lf
                    li = lidx_l[lf]
                    sb[li] += ck
                    cb[li] += 1
                    ix, sx = _gll_subcell(nodes, p, xi)
                    iy, sy = _gll_subcell(nodes, p, eta)
                    ids = sq.elem[lf]
                    w00 = (1.0 - sx) * (1.0 - sy)
                    w10 = sx * (1.0 - sy)
                    w01 = (1.0 - sx) * sy
                    w11 = sx * sy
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
            @inbounds for li in 1:nl_l
                lf = sq.leaves[li]
                ids = sq.elem[lf]
                s = 0.0; c = 0
                for b in 1:nt
                    s += lsum_b[b][li]
                    c += lcnt_b[b][li]
                end
                lval = c > 0 ? s / c : fb
                for gid in ids
                    if den[gid] == 0.0
                        num[gid] += lval
                        den[gid] += 1.0
                    end
                end
            end
        end
    end

    out = Vector{Float64}(undef, N)
    @inbounds for gid in 1:N
        out[gid] = den[gid] > 0.0 ? num[gid] / den[gid] : fb
    end
    # Enforce hanging-node conformity so the projected field is C^0 across 2:1
    # refinement interfaces.
    cons = semquad_constraints(sq, qt)
    for (slave, (ms, ws)) in cons
        s = 0.0
        @inbounds for j in eachindex(ms)
            s += ws[j] * out[ms[j]]
        end
        out[slave] = s
    end
    if clamp_bounds !== nothing
        lo, hi = clamp_bounds
        @inbounds for gid in 1:N
            out[gid] = clamp(out[gid], lo, hi)
        end
    elseif np > 0 && !isempty(cons)
        # Quadratic hanging-node interpolation can overshoot slightly; clamp
        # hanging values to the particle data range so projection stays bounded.
        cmin = minimum(values)
        cmax = maximum(values)
        for slave in keys(cons)
            out[slave] = clamp(out[slave], cmin, cmax)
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
    return ent / (total_measure(g, sq, fd) * layer_height)
end
