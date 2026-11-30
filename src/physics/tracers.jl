# Thermochemical composition fields via Lagrangian Particle-in-Cell (PIC)
# tracer particles on 2:1-balanced adaptive quadtrees (CartesianBox, AffineBox,
# CurvedBox, PolarAnnulus wedges and periodic rings).
#
# Reference formulations:
#   - van Keken et al. (1997, JGR 102:22477-22495): thermochemical Rayleigh-
#     Taylor benchmark and entrainment diagnostics.
#   - Tackley & King (2003, G3 4(4):1031): tracer-ratio and PIC methods for
#     thermochemical mantle convection.
#   - ASPECT (`source/particle/`): RK2/RK4 advection in physical coordinates
#     with per-particle cell hints, periodic seam wrapping, bounded
#     particle-to-grid projection, and AMR relocation / population control.

"""
    TracerSwarm

Lagrangian Particle-in-Cell (PIC) tracer swarm carrying `nfields >= 1`
compositional fields on a QuaST quadtree mesh (`CartesianBox` or any mapped
`AbstractGeometry`, including periodic `PolarAnnulus` rings).

Fields:
- `x::Vector{Float64}`, `y::Vector{Float64}`: physical particle coordinates.
- `C::Matrix{Float64}`: `nfields x nparticles` compositional values (column `k`
  holds all fields of particle `k`).
- `leaf::Vector{NTuple{3,Int}}`: cached owner leaf hint `(level, ix, iy)` for
  `O(1)` lookup during velocity evaluation and projection.
- `names::Vector{String}`: field names (length `nfields`).
"""
mutable struct TracerSwarm
    x::Vector{Float64}
    y::Vector{Float64}
    C::Matrix{Float64}
    leaf::Vector{NTuple{3,Int}}
    names::Vector{String}
    function TracerSwarm(x::Vector{Float64}, y::Vector{Float64},
                         C::Matrix{Float64}, leaf::Vector{NTuple{3,Int}},
                         names::Vector{String})
        np = length(x)
        length(y) == np ||
            throw(ArgumentError("TracerSwarm: length(y) ($(length(y))) != length(x) ($np)"))
        size(C, 2) == np ||
            throw(ArgumentError("TracerSwarm: size(C, 2) ($(size(C, 2))) != length(x) ($np)"))
        size(C, 1) >= 1 ||
            throw(ArgumentError("TracerSwarm: must carry at least 1 compositional field"))
        length(leaf) == np ||
            throw(ArgumentError("TracerSwarm: length(leaf) ($(length(leaf))) != length(x) ($np)"))
        length(names) == size(C, 1) ||
            throw(ArgumentError("TracerSwarm: length(names) ($(length(names))) != nfields ($(size(C, 1)))"))
        return new(x, y, C, leaf, names)
    end
end

Base.length(s::TracerSwarm) = length(s.x)
Base.copy(s::TracerSwarm) = TracerSwarm(copy(s.x), copy(s.y), copy(s.C),
                                        copy(s.leaf), copy(s.names))

# Compute a clean (nx, ny) sub-grid factorization of `per_leaf` for stratified
# particle seeding inside each reference square [-1, 1]^2.
function _tracer_subgrid_dims(per_leaf::Int)
    per_leaf >= 1 || throw(ArgumentError("per_leaf must be >= 1, got $per_leaf"))
    nx = isqrt(per_leaf)
    while nx > 1 && per_leaf % nx != 0
        nx -= 1
    end
    ny = div(per_leaf, nx)
    return (nx, ny)
end

# Write one scalar or tuple/vector return value of `init_fun(x, y)` into column
# `k` of `C` with explicit bounds/finiteness validation.
@inline function _store_particle_comp!(C::Matrix{Float64}, k::Int, val,
                                       nfields::Int)
    if nfields == 1 && val isa Real
        v = Float64(val)
        isfinite(v) || throw(ArgumentError("init_fun returned non-finite value $v"))
        @inbounds C[1, k] = v
        return
    end
    length(val) == nfields ||
        throw(ArgumentError("init_fun returned $(length(val)) values, expected nfields=$nfields"))
    @inbounds for m in 1:nfields
        v = Float64(val[m])
        isfinite(v) || throw(ArgumentError("init_fun returned non-finite value $v for field $m"))
        C[m, k] = v
    end
    return
end

"""
    init_tracers(sq, init_fun; per_leaf=16, nfields=1, names=nothing,
                 placement=:jittered, seed=42) -> TracerSwarm

Seed a [`TracerSwarm`](@ref) over all leaves of `sq` (box or mapped geometry).

Each leaf receives `per_leaf` particles placed on a stratified sub-grid in
reference coordinates `[-1, 1]^2` (`placement = :regular` for sub-cell centres,
or `:jittered` for deterministic seeded jitter using `Random.Xoshiro(seed)`).
`init_fun(x, y)` returns a scalar `Real` when `nfields == 1`, or an indexable
collection of length `nfields` when `nfields > 1`.
"""
function init_tracers(sq::SemQuad, init_fun::Function;
                      per_leaf::Int=16, nfields::Int=1,
                      names::Union{Nothing,Vector{String}}=nothing,
                      placement::Symbol=:jittered, seed::Int=42)
    nfields >= 1 || throw(ArgumentError("nfields must be >= 1, got $nfields"))
    placement in (:jittered, :regular) ||
        throw(ArgumentError("placement must be :jittered or :regular, got :$placement"))
    fnames = names === nothing ? ["C$i" for i in 1:nfields] : copy(names)
    length(fnames) == nfields ||
        throw(ArgumentError("length(names) ($(length(fnames))) must match nfields ($nfields)"))
    nx, ny = _tracer_subgrid_dims(per_leaf)
    nleaf = length(sq.leaves)
    np = nleaf * per_leaf
    px = Vector{Float64}(undef, np)
    py = Vector{Float64}(undef, np)
    pC = Matrix{Float64}(undef, nfields, np)
    pleaf = Vector{NTuple{3,Int}}(undef, np)
    rng = Random.Xoshiro(seed)
    g = sq.geom
    dxi = 2.0 / nx
    deta = 2.0 / ny
    idx = 0
    for lf in sq.leaves
        for j in 1:ny, i in 1:nx
            idx += 1
            xi = -1.0 + (i - 0.5) * dxi
            eta = -1.0 + (j - 0.5) * deta
            if placement === :jittered
                xi += (rand(rng) - 0.5) * 0.8 * dxi
                eta += (rand(rng) - 0.5) * 0.8 * deta
            end
            x, y = element_map(g, sq, lf, xi, eta)
            @inbounds begin
                px[idx] = x
                py[idx] = y
                pleaf[idx] = lf
            end
            _store_particle_comp!(pC, idx, init_fun(x, y), nfields)
        end
    end
    return TracerSwarm(px, py, pC, pleaf, fnames)
end

# ---------------------------------------------------------------------------
# Domain boundary clamping & periodic seam wrapping
# ---------------------------------------------------------------------------

@inline function _wrap_clamp_particle(g::CartesianBox, sq::SemQuad,
                                      x::Float64, y::Float64)
    return (clamp(x, 0.0, g.Lx), clamp(y, 0.0, 1.0))
end

@inline function _wrap_clamp_particle(g::PolarAnnulus, sq::SemQuad,
                                      x::Float64, y::Float64)
    r = hypot(x, y)
    r_c = clamp(r, g.R0, g.R1)
    if g.seam === :periodic
        if r_c == r
            return (x, y)
        end
        if r == 0.0
            return (g.R0, 0.0)
        end
        sc = r_c / r
        return (x * sc, y * sc)
    end
    # Bounded wedge (`seam === :wall`): angle lies in [0, g.Phi].
    phi = atan(y, x)
    phi < 0.0 && (phi += 2.0 * pi)
    phi_c = phi
    if phi > g.Φ
        # Snap a particle that stepped slightly below phi = 0 (wrapped near 2pi)
        # back to phi = 0 rather than jumping across to phi = g.Phi.
        phi_c = (2.0 * pi - phi) < (phi - g.Φ) ? 0.0 : g.Φ
    end
    if r_c == r && phi_c == phi
        return (x, y)
    end
    return (r_c * cos(phi_c), r_c * sin(phi_c))
end

@inline function _wrap_clamp_particle(g::AbstractGeometry, sq::SemQuad,
                                      x::Float64, y::Float64)
    S, T = element_inverse(g, sq, x, y)
    Sc = clamp(S, 0.0, 1.0)
    Tc = _geom_periodic(g) ? mod(T, 1.0) : clamp(T, 0.0, 1.0)
    if Sc == S && Tc == T
        return (x, y)
    end
    return logical_map(g, Sc, Tc)
end

# Fast leaf + reference-coordinate lookup using the per-particle cached hint.
@inline function _locate_particle_ref(g::AbstractGeometry, sq::SemQuad,
                                      leaves::Set{NTuple{3,Int}},
                                      hint::NTuple{3,Int},
                                      x::Float64, y::Float64)
    S, T = element_inverse(g, sq, x, y)
    S = clamp(S, 0.0, 1.0)
    T = _geom_periodic(g) ? mod(T, 1.0) : clamp(T, 0.0, 1.0)
    if hint in leaves
        xi, eta = leaf_ref(sq, hint, S, T)
        if -1.0 - 1.0e-12 <= xi <= 1.0 + 1.0e-12 &&
           -1.0 - 1.0e-12 <= eta <= 1.0 + 1.0e-12
            return (hint, clamp(xi, -1.0, 1.0), clamp(eta, -1.0, 1.0))
        end
    end
    lf = locate_leaf_logical(sq, S, T, leaves)
    xi, eta = leaf_ref(sq, lf, S, T)
    return (lf, clamp(xi, -1.0, 1.0), clamp(eta, -1.0, 1.0))
end

# Evaluate BOTH velocity components (ux, uz) at reference point (xi, eta) of
# leaf `lf` using a single Lagrange basis evaluation (zero allocations).
@inline function _eval_vel_at_ref!(w::SemQuadEvalWork, rule::GLLRule,
                                   sq::SemQuad, ux::Vector{Float64},
                                   uz::Vector{Float64}, lf::NTuple{3,Int},
                                   xi::Float64, eta::Float64)
    n = sq.p + 1
    lagrange_values!(w.Lb, rule, xi)
    lagrange_values!(w.Lc, rule, eta)
    ids = sq.elem[lf]
    vx = 0.0
    vz = 0.0
    @inbounds for j in 1:n
        lcj = w.Lc[j]
        row = (j - 1) * n
        for i in 1:n
            b = w.Lb[i] * lcj
            gid = ids[row + i]
            vx += ux[gid] * b
            vz += uz[gid] * b
        end
    end
    return (vx, vz)
end

"""
    advect_tracers!(swarm, sq, ux, uz, dt; scheme=:rk2, leaves=nothing,
                    substeps=1) -> TracerSwarm

Advect all particles of `swarm` in physical coordinates `(x, y)` through the
velocity field `(ux, uz)` on `sq` over time step `dt` using midpoint RK2
(`scheme = :rk2`, default) or classical 4th-order Runge-Kutta
(`scheme = :rk4`), with optional `substeps >= 1`.

Domain boundaries are clamped and periodic ring seams (`PolarAnnulus` with
`seam = :periodic`) wrap seamlessly.  Cached leaf hints `swarm.leaf` are
updated in place.
"""
function advect_tracers!(swarm::TracerSwarm, sq::SemQuad,
                         ux::Vector{Float64}, uz::Vector{Float64},
                         dt::Float64; scheme::Symbol=:rk2,
                         leaves::Union{Nothing,Set{NTuple{3,Int}}}=nothing,
                         substeps::Int=1)
    scheme in (:rk2, :rk4) ||
        throw(ArgumentError("advect_tracers!: scheme must be :rk2 or :rk4, got :$scheme"))
    substeps >= 1 ||
        throw(ArgumentError("advect_tracers!: substeps must be >= 1, got $substeps"))
    isfinite(dt) ||
        throw(ArgumentError("advect_tracers!: dt must be finite, got $dt"))
    length(ux) == sq.N && length(uz) == sq.N ||
        throw(ArgumentError("advect_tracers!: velocity length must match sq.N ($(sq.N))"))
    dt == 0.0 && return swarm
    lset = leaves === nothing ? Set(sq.leaves) : leaves
    return _advect_tracers_typed!(swarm, sq.geom, sq, ux, uz, dt / substeps,
                                  scheme, lset, substeps)
end

function _advect_tracers_typed!(swarm::TracerSwarm, g::G, sq::SemQuad,
                                ux::Vector{Float64}, uz::Vector{Float64},
                                hdt::Float64, scheme::Symbol,
                                leaves::Set{NTuple{3,Int}},
                                substeps::Int) where {G<:AbstractGeometry}
    np = length(swarm.x)
    rule = gll_rule_cached(sq.p)
    work = SemQuadEvalWork(sq.p + 1)
    px = swarm.x
    py = swarm.y
    pleaf = swarm.leaf
    if scheme === :rk2
        @inbounds for k in 1:np
            xk = px[k]
            yk = py[k]
            lf = pleaf[k]
            for _ in 1:substeps
                lf, xi1, eta1 = _locate_particle_ref(g, sq, leaves, lf, xk, yk)
                vx1, vz1 = _eval_vel_at_ref!(work, rule, sq, ux, uz, lf, xi1, eta1)
                xm, ym = _wrap_clamp_particle(g, sq, xk + 0.5 * hdt * vx1,
                                              yk + 0.5 * hdt * vz1)
                lf2, xi2, eta2 = _locate_particle_ref(g, sq, leaves, lf, xm, ym)
                vx2, vz2 = _eval_vel_at_ref!(work, rule, sq, ux, uz, lf2, xi2, eta2)
                xk, yk = _wrap_clamp_particle(g, sq, xk + hdt * vx2, yk + hdt * vz2)
                lf = lf2
            end
            lf, _, _ = _locate_particle_ref(g, sq, leaves, lf, xk, yk)
            px[k] = xk
            py[k] = yk
            pleaf[k] = lf
        end
    else
        # Classical RK4
        @inbounds for k in 1:np
            xk = px[k]
            yk = py[k]
            lf = pleaf[k]
            for _ in 1:substeps
                lf1, xi1, eta1 = _locate_particle_ref(g, sq, leaves, lf, xk, yk)
                vx1, vz1 = _eval_vel_at_ref!(work, rule, sq, ux, uz, lf1, xi1, eta1)

                x2, y2 = _wrap_clamp_particle(g, sq, xk + 0.5 * hdt * vx1,
                                              yk + 0.5 * hdt * vz1)
                lf2, xi2, eta2 = _locate_particle_ref(g, sq, leaves, lf1, x2, y2)
                vx2, vz2 = _eval_vel_at_ref!(work, rule, sq, ux, uz, lf2, xi2, eta2)

                x3, y3 = _wrap_clamp_particle(g, sq, xk + 0.5 * hdt * vx2,
                                              yk + 0.5 * hdt * vz2)
                lf3, xi3, eta3 = _locate_particle_ref(g, sq, leaves, lf2, x3, y3)
                vx3, vz3 = _eval_vel_at_ref!(work, rule, sq, ux, uz, lf3, xi3, eta3)

                x4, y4 = _wrap_clamp_particle(g, sq, xk + hdt * vx3, yk + hdt * vz3)
                lf4, xi4, eta4 = _locate_particle_ref(g, sq, leaves, lf3, x4, y4)
                vx4, vz4 = _eval_vel_at_ref!(work, rule, sq, ux, uz, lf4, xi4, eta4)

                xk, yk = _wrap_clamp_particle(
                    g, sq,
                    xk + (hdt / 6.0) * (vx1 + 2.0 * vx2 + 2.0 * vx3 + vx4),
                    yk + (hdt / 6.0) * (vz1 + 2.0 * vz2 + 2.0 * vz3 + vz4))
                lf = lf4
            end
            lf, _, _ = _locate_particle_ref(g, sq, leaves, lf, xk, yk)
            px[k] = xk
            py[k] = yk
            pleaf[k] = lf
        end
    end
    return swarm
end

"""
    relocate_tracers!(swarm, sq; leaves=nothing) -> TracerSwarm

Re-assign every particle's cached owner leaf `swarm.leaf` on `sq` (required
after AMR refinement/coarsening or after loading a checkpoint).  Particle
positions and compositions are untouched, so AMR introduces zero numerical
diffusion into the compositional field.
"""
function relocate_tracers!(swarm::TracerSwarm, sq::SemQuad;
                           leaves::Union{Nothing,Set{NTuple{3,Int}}}=nothing)
    lset = leaves === nothing ? Set(sq.leaves) : leaves
    return _relocate_tracers_typed!(swarm, sq.geom, sq, lset)
end

function _relocate_tracers_typed!(swarm::TracerSwarm, g::G, sq::SemQuad,
                                  leaves::Set{NTuple{3,Int}}) where {G<:AbstractGeometry}
    px = swarm.x
    py = swarm.y
    pleaf = swarm.leaf
    @inbounds for k in eachindex(px)
        xk, yk = _wrap_clamp_particle(g, sq, px[k], py[k])
        px[k] = xk
        py[k] = yk
        lf, _, _ = _locate_particle_ref(g, sq, leaves, pleaf[k], xk, yk)
        pleaf[k] = lf
    end
    return swarm
end

"""
    control_tracer_population!(swarm, sq; min_per_leaf=4, max_per_leaf=64,
                               fallback_fields=nothing, seed=42) -> NamedTuple

Enforce per-leaf particle count bounds `[min_per_leaf, max_per_leaf]` on `sq`
(typically called after AMR refinement or coarsening).

- Underpopulated leaves (`count < min_per_leaf`) receive jittered particles
  inheriting compositions from the nearest existing particle in that leaf (or
  from `fallback_fields` / the global swarm mean if the leaf became empty).
- Overpopulated leaves (`count > max_per_leaf`) are deterministically thinned
  to `max_per_leaf` particles using evenly strided selection sorted by
  reference coordinates so spatial coverage stays uniform.

Returns `(inserted, removed, min_count, max_count)`.
"""
function control_tracer_population!(swarm::TracerSwarm, sq::SemQuad;
                                    min_per_leaf::Int=4, max_per_leaf::Int=64,
                                    fallback_fields::Union{Nothing,Vector{Vector{Float64}}}=nothing,
                                    seed::Int=42)
    min_per_leaf >= 0 || throw(ArgumentError("min_per_leaf must be >= 0"))
    max_per_leaf >= 0 || throw(ArgumentError("max_per_leaf must be >= 0"))
    if min_per_leaf > 0 && max_per_leaf > 0 && min_per_leaf > max_per_leaf
        throw(ArgumentError("min_per_leaf ($min_per_leaf) must be <= max_per_leaf ($max_per_leaf)"))
    end
    lset = Set(sq.leaves)
    relocate_tracers!(swarm, sq; leaves=lset)
    nfields = size(swarm.C, 1)
    buckets = Dict{NTuple{3,Int},Vector{Int}}()
    sizehint!(buckets, length(sq.leaves))
    for lf in sq.leaves
        buckets[lf] = Int[]
    end
    for k in eachindex(swarm.x)
        push!(buckets[swarm.leaf[k]], k)
    end
    keep = trues(length(swarm.x))
    n_removed = 0
    g = sq.geom
    if max_per_leaf > 0
        for lf in sq.leaves
            ids = buckets[lf]
            cnt = length(ids)
            cnt <= max_per_leaf && continue
            # Sort deterministically by Hilbert-like (xi, eta) order, keep
            # `max_per_leaf` evenly strided indices.
            sort!(ids; by=k -> begin
                S, T = element_inverse(g, sq, swarm.x[k], swarm.y[k])
                (round(Int, 1024.0 * S), T)
            end)
            chosen = falses(cnt)
            for j in 1:max_per_leaf
                pos = clamp(round(Int, (j - 0.5) * cnt / max_per_leaf + 0.5), 1, cnt)
                while chosen[pos] && pos < cnt
                    pos += 1
                end
                while chosen[pos] && pos > 1
                    pos -= 1
                end
                chosen[pos] = true
            end
            for (j, k) in enumerate(ids)
                if !chosen[j]
                    keep[k] = false
                    n_removed += 1
                end
            end
        end
    end
    # Prepare new particles for underpopulated leaves
    add_x = Float64[]
    add_y = Float64[]
    add_C = Vector{Float64}[]
    add_lf = NTuple{3,Int}[]
    n_inserted = 0
    if min_per_leaf > 0
        rng = Random.Xoshiro(seed)
        global_mean = [isempty(swarm.x) ? 0.0 : sum(@view swarm.C[m, :]) / length(swarm.x)
                       for m in 1:nfields]
        eval_w = SemQuadEvalWork(sq.p + 1)
        for lf in sq.leaves
            ids = buckets[lf]
            # Count surviving particles in this leaf
            alive = [k for k in ids if keep[k]]
            need = min_per_leaf - length(alive)
            need <= 0 && continue
            for _ in 1:need
                xi = 2.0 * rand(rng) - 1.0
                eta = 2.0 * rand(rng) - 1.0
                xn, yn = element_map(g, sq, lf, xi, eta)
                cvec = Vector{Float64}(undef, nfields)
                if !isempty(alive)
                    # Nearest existing particle in this leaf (ASPECT nearest_neighbor)
                    best_k = alive[1]
                    best_d2 = Inf
                    for k in alive
                        dx = swarm.x[k] - xn
                        dy = swarm.y[k] - yn
                        d2 = dx * dx + dy * dy
                        if d2 < best_d2
                            best_d2 = d2
                            best_k = k
                        end
                    end
                    for m in 1:nfields
                        cvec[m] = swarm.C[m, best_k]
                    end
                elseif fallback_fields !== nothing && length(fallback_fields) == nfields
                    for m in 1:nfields
                        cvec[m] = _semquad_eval_at_leaf!(eval_w, sq,
                                                         fallback_fields[m],
                                                         xn, yn, lf)
                    end
                else
                    for m in 1:nfields
                        cvec[m] = global_mean[m]
                    end
                end
                push!(add_x, xn)
                push!(add_y, yn)
                push!(add_C, cvec)
                push!(add_lf, lf)
                n_inserted += 1
            end
        end
    end
    if n_removed > 0 || n_inserted > 0
        n_keep = count(keep)
        n_new = n_keep + n_inserted
        new_x = Vector{Float64}(undef, n_new)
        new_y = Vector{Float64}(undef, n_new)
        new_C = Matrix{Float64}(undef, nfields, n_new)
        new_lf = Vector{NTuple{3,Int}}(undef, n_new)
        widx = 0
        @inbounds for k in eachindex(keep)
            keep[k] || continue
            widx += 1
            new_x[widx] = swarm.x[k]
            new_y[widx] = swarm.y[k]
            new_lf[widx] = swarm.leaf[k]
            for m in 1:nfields
                new_C[m, widx] = swarm.C[m, k]
            end
        end
        @inbounds for j in 1:n_inserted
            widx += 1
            new_x[widx] = add_x[j]
            new_y[widx] = add_y[j]
            new_lf[widx] = add_lf[j]
            cj = add_C[j]
            for m in 1:nfields
                new_C[m, widx] = cj[m]
            end
        end
        swarm.x = new_x
        swarm.y = new_y
        swarm.C = new_C
        swarm.leaf = new_lf
    end
    counts = Dict{NTuple{3,Int},Int}(lf => 0 for lf in sq.leaves)
    for lf in swarm.leaf
        counts[lf] = get(counts, lf, 0) + 1
    end
    cmin = isempty(counts) ? 0 : minimum(values(counts))
    cmax = isempty(counts) ? 0 : maximum(values(counts))
    return (inserted=n_inserted, removed=n_removed, min_count=cmin, max_count=cmax)
end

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
    project_tracers_to_semquad(swarm, sq, qt; field=1, method=:lumped,
                               clamp_bounds=nothing, fallback=nothing)
        -> Vector{Float64}

Project compositional field `field` of `swarm` onto the `SemQuad` nodal space
`sq` with hanging-node conformity enforced on `qt`.

- `method = :lumped` (default): strictly non-negative piecewise-bilinear (`Q_1`)
  partition-of-unity hat weights on each leaf's `p x p` GLL sub-grid.  Every
  nodal value is a convex combination of nearby particle values, guaranteeing
  exact constant preservation and **zero overshoot/undershoot** without
  negative `Q_2` Lagrange weights.
- `method = :cell_average`: arithmetic average per leaf, distributed equally to
  shared leaf nodes weighted by physical leaf measure.

Empty nodes fall back to their leaf average, and empty leaves fall back to
`fallback` (or the global swarm mean when `fallback === nothing`).  If
`clamp_bounds = (lo, hi)` is provided, the final vector is clamped to `[lo, hi]`
after enforcing hanging-node constraints.
"""
function project_tracers_to_semquad(swarm::TracerSwarm, sq::SemQuad,
                                    qt::Quadtree; field::Int=1,
                                    method::Symbol=:lumped,
                                    clamp_bounds::Union{Nothing,Tuple{Float64,Float64}}=nothing,
                                    fallback::Union{Nothing,Float64}=nothing)
    1 <= field <= size(swarm.C, 1) ||
        throw(ArgumentError("field index $field out of range 1:$(size(swarm.C, 1))"))
    method in (:lumped, :cell_average) ||
        throw(ArgumentError("project_tracers_to_semquad: method must be :lumped or :cell_average, got :$method"))
    lset = Set(sq.leaves)
    np = length(swarm.x)
    fb = fallback !== nothing ? fallback :
         (np > 0 ? sum(@view swarm.C[field, :]) / np : 0.0)
    N = sq.N
    n = sq.p + 1
    num = zeros(Float64, N)
    den = zeros(Float64, N)
    g = sq.geom

    if method === :cell_average
        leaf_avg = project_tracers_to_leaves(swarm, sq; field=field, fallback=fb)
        for lf in sq.leaves
            area = leaf_measure(g, sq, lf)
            val = leaf_avg[lf]
            ids = sq.elem[lf]
            @inbounds for gid in ids
                num[gid] += area * val
                den[gid] += area
            end
        end
    else
        # Non-negative Q_1-on-GLL-subgrid partition-of-unity nodal accumulation
        nodes = sq.xi
        p = sq.p
        leaf_sum = Dict{NTuple{3,Int},Float64}()
        leaf_cnt = Dict{NTuple{3,Int},Int}()
        sizehint!(leaf_sum, length(sq.leaves))
        sizehint!(leaf_cnt, length(sq.leaves))
        @inbounds for k in 1:np
            xk = swarm.x[k]
            yk = swarm.y[k]
            ck = swarm.C[field, k]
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
        cmin = minimum(@view swarm.C[field, :])
        cmax = maximum(@view swarm.C[field, :])
        for slave in keys(cons)
            out[slave] = clamp(out[slave], cmin, cmax)
        end
    end
    return out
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
