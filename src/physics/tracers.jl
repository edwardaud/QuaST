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
compositional fields and optional particle-borne history variables on a QuaST
quadtree mesh (`CartesianBox` or any mapped `AbstractGeometry`, including
periodic `PolarAnnulus` rings).

Fields:
- `x::Vector{Float64}`, `y::Vector{Float64}`: physical particle coordinates.
- `C::Matrix{Float64}`: `nfields x nparticles` compositional values (column `k`
  holds all fields of particle `k`).
- `leaf::Vector{NTuple{3,Int}}`: cached owner leaf hint `(level, ix, iy)` for
  `O(1)` lookup during velocity evaluation and projection.
- `names::Vector{String}`: field names (length `nfields`).
- `chi::Union{Nothing,Vector{Float64}}`: optional particle-borne accumulated
  plastic strain weakening in `[0, 1]` (`nothing` unless enabled).
- `txx, tyy, txy::Union{Nothing,Vector{Float64}}`: optional particle-borne
  deviatoric Maxwell elastic stress components (`nothing` unless enabled).
"""
mutable struct TracerSwarm
    x::Vector{Float64}
    y::Vector{Float64}
    C::Matrix{Float64}
    leaf::Vector{NTuple{3,Int}}
    names::Vector{String}
    chi::Union{Nothing,Vector{Float64}}
    txx::Union{Nothing,Vector{Float64}}
    tyy::Union{Nothing,Vector{Float64}}
    txy::Union{Nothing,Vector{Float64}}
    function TracerSwarm(x::Vector{Float64}, y::Vector{Float64},
                         C::Matrix{Float64}, leaf::Vector{NTuple{3,Int}},
                         names::Vector{String},
                         chi::Union{Nothing,Vector{Float64}}=nothing,
                         txx::Union{Nothing,Vector{Float64}}=nothing,
                         tyy::Union{Nothing,Vector{Float64}}=nothing,
                         txy::Union{Nothing,Vector{Float64}}=nothing)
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
        if chi !== nothing && length(chi) != np
            throw(ArgumentError("TracerSwarm: length(chi) ($(length(chi))) != length(x) ($np)"))
        end
        has_any_tau = txx !== nothing || tyy !== nothing || txy !== nothing
        if has_any_tau
            (txx !== nothing && tyy !== nothing && txy !== nothing) ||
                throw(ArgumentError("TracerSwarm: txx, tyy, txy must all be provided or all be nothing"))
            (length(txx) == np && length(tyy) == np && length(txy) == np) ||
                throw(ArgumentError("TracerSwarm: stress history lengths must match length(x) ($np)"))
        end
        return new(x, y, C, leaf, names, chi, txx, tyy, txy)
    end
end

Base.length(s::TracerSwarm) = length(s.x)
Base.copy(s::TracerSwarm) = TracerSwarm(
    copy(s.x), copy(s.y), copy(s.C), copy(s.leaf), copy(s.names),
    s.chi === nothing ? nothing : copy(s.chi),
    s.txx === nothing ? nothing : copy(s.txx),
    s.tyy === nothing ? nothing : copy(s.tyy),
    s.txy === nothing ? nothing : copy(s.txy))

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
                 placement=:jittered, seed=42, track_chi=false,
                 track_stress=false, chi0=0.0) -> TracerSwarm

Seed a [`TracerSwarm`](@ref) over all leaves of `sq` (box or mapped geometry).

Each leaf receives `per_leaf` particles placed on a stratified sub-grid in
reference coordinates `[-1, 1]^2` (`placement = :regular` for sub-cell centres,
or `:jittered` for deterministic seeded jitter using `Random.Xoshiro(seed)`).
`init_fun(x, y)` returns a scalar `Real` when `nfields == 1`, or an indexable
collection of length `nfields` when `nfields > 1`.

Setting `track_chi = true` allocates particle-borne plastic strain weakening
initialised to `chi0 in [0, 1]`; `track_stress = true` allocates particle-borne
deviatoric Maxwell stress arrays `(txx, tyy, txy)` initialised to zero.
"""
function init_tracers(sq::SemQuad, init_fun::Function;
                      per_leaf::Int=16, nfields::Int=1,
                      names::Union{Nothing,Vector{String}}=nothing,
                      placement::Symbol=:jittered, seed::Int=42,
                      track_chi::Bool=false, track_stress::Bool=false,
                      chi0::Real=0.0)
    nfields >= 1 || throw(ArgumentError("nfields must be >= 1, got $nfields"))
    placement in (:jittered, :regular) ||
        throw(ArgumentError("placement must be :jittered or :regular, got :$placement"))
    (isfinite(chi0) && 0.0 <= chi0 <= 1.0) ||
        throw(ArgumentError("chi0 must be in [0, 1], got $chi0"))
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
    pchi = track_chi ? fill(Float64(chi0), np) : nothing
    ptxx = track_stress ? zeros(Float64, np) : nothing
    ptyy = track_stress ? zeros(Float64, np) : nothing
    ptxy = track_stress ? zeros(Float64, np) : nothing
    return TracerSwarm(px, py, pC, pleaf, fnames, pchi, ptxx, ptyy, ptxy)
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

@inline function _wrap_clamp_particle(g::FreeSurfaceAnnulus, sq::SemQuad,
                                      x::Float64, y::Float64)
    phi = _fsa_phi_from_xy(g, x, y)
    r = hypot(x, y)
    rin = g.R0 + fs_bot_elevation(g, phi)
    rout = g.R1 + fs_top_elevation(g, phi)
    r_c = clamp(r, rin, rout)
    if g.seam === :periodic
        if r_c == r
            return (x, y)
        end
        if r == 0.0
            return (rin, 0.0)
        end
        sc = r_c / r
        return (x * sc, y * sc)
    end
    sp, cp = sincos(phi)
    return (r_c * cp, r_c * sp)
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
                         substeps::Int=1,
                         nthreads::Int=1)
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
                                  scheme, lset, substeps, nthreads)
end

function _advect_tracers_typed!(swarm::TracerSwarm, g::G, sq::SemQuad,
                                ux::Vector{Float64}, uz::Vector{Float64},
                                hdt::Float64, scheme::Symbol,
                                leaves::Set{NTuple{3,Int}},
                                substeps::Int,
                                nthreads::Int=1) where {G<:AbstractGeometry}
    np = length(swarm.x)
    rule = gll_rule_cached(sq.p)
    px = swarm.x
    py = swarm.y
    pleaf = swarm.leaf
    _par_for_chunks!(np, nthreads) do _, rng
        work = SemQuadEvalWork(sq.p + 1)
        if scheme === :rk2
            @inbounds for k in rng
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
            @inbounds for k in rng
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
    end
    return swarm
end

"""
    relocate_tracers!(swarm, sq; leaves=nothing, nthreads=1) -> TracerSwarm

Re-assign every particle's cached owner leaf `swarm.leaf` on `sq` (required
after AMR refinement/coarsening or after loading a checkpoint).  Particle
positions and compositions are untouched, so AMR introduces zero numerical
diffusion into the compositional field.
"""
function relocate_tracers!(swarm::TracerSwarm, sq::SemQuad;
                           leaves::Union{Nothing,Set{NTuple{3,Int}}}=nothing,
                           nthreads::Int=1)
    lset = leaves === nothing ? Set(sq.leaves) : leaves
    return _relocate_tracers_typed!(swarm, sq.geom, sq, lset, nthreads)
end

function _relocate_tracers_typed!(swarm::TracerSwarm, g::G, sq::SemQuad,
                                  leaves::Set{NTuple{3,Int}},
                                  nthreads::Int=1) where {G<:AbstractGeometry}
    px = swarm.x
    py = swarm.y
    pleaf = swarm.leaf
    _par_for_chunks!(length(px), nthreads) do _, rng
        @inbounds for k in rng
            xk, yk = _wrap_clamp_particle(g, sq, px[k], py[k])
            px[k] = xk
            py[k] = yk
            lf, _, _ = _locate_particle_ref(g, sq, leaves, pleaf[k], xk, yk)
            pleaf[k] = lf
        end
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
    has_chi = swarm.chi !== nothing
    has_tau = swarm.txx !== nothing
    add_x = Float64[]
    add_y = Float64[]
    add_C = Vector{Float64}[]
    add_lf = NTuple{3,Int}[]
    add_chi = Float64[]
    add_txx = Float64[]
    add_tyy = Float64[]
    add_txy = Float64[]
    n_inserted = 0
    if min_per_leaf > 0
        rng = Random.Xoshiro(seed)
        global_mean = [isempty(swarm.x) ? 0.0 : sum(@view swarm.C[m, :]) / length(swarm.x)
                       for m in 1:nfields]
        global_chi_mean = (has_chi && !isempty(swarm.x)) ?
                          sum(swarm.chi) / length(swarm.x) : 0.0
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
                chi_val = global_chi_mean
                txx_val = 0.0; tyy_val = 0.0; txy_val = 0.0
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
                    has_chi && (chi_val = swarm.chi[best_k])
                    if has_tau
                        txx_val = swarm.txx[best_k]
                        tyy_val = swarm.tyy[best_k]
                        txy_val = swarm.txy[best_k]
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
                has_chi && push!(add_chi, chi_val)
                if has_tau
                    push!(add_txx, txx_val)
                    push!(add_tyy, tyy_val)
                    push!(add_txy, txy_val)
                end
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
        new_chi = has_chi ? Vector{Float64}(undef, n_new) : nothing
        new_txx = has_tau ? Vector{Float64}(undef, n_new) : nothing
        new_tyy = has_tau ? Vector{Float64}(undef, n_new) : nothing
        new_txy = has_tau ? Vector{Float64}(undef, n_new) : nothing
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
            has_chi && (new_chi[widx] = swarm.chi[k])
            if has_tau
                new_txx[widx] = swarm.txx[k]
                new_tyy[widx] = swarm.tyy[k]
                new_txy[widx] = swarm.txy[k]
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
            has_chi && (new_chi[widx] = add_chi[j])
            if has_tau
                new_txx[widx] = add_txx[j]
                new_tyy[widx] = add_tyy[j]
                new_txy[widx] = add_txy[j]
            end
        end
        swarm.x = new_x
        swarm.y = new_y
        swarm.C = new_C
        swarm.leaf = new_lf
        has_chi && (swarm.chi = new_chi)
        if has_tau
            swarm.txx = new_txx
            swarm.tyy = new_tyy
            swarm.txy = new_txy
        end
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
# Particle-borne history evolution (Stage V2): plastic strain & Maxwell stress
# ---------------------------------------------------------------------------

# Zero-allocation physical velocity gradient `(dux_dx, dux_dy, duz_dx, duz_dy)`
# at reference point `(xi, eta)` of leaf `lf`.
@inline function _eval_vel_grad_at_ref!(Lb::Vector{Float64}, dLb::Vector{Float64},
                                        Lc::Vector{Float64}, dLc::Vector{Float64},
                                        rule::GLLRule, g::CartesianBox,
                                        sq::SemQuad, ux::Vector{Float64},
                                        uz::Vector{Float64}, lf::NTuple{3,Int},
                                        xi::Float64, eta::Float64)
    n = sq.p + 1
    lagrange_eval!(Lb, dLb, rule, xi)
    lagrange_eval!(Lc, dLc, rule, eta)
    ids = sq.elem[lf]
    dux_dxi = 0.0; dux_deta = 0.0; duz_dxi = 0.0; duz_deta = 0.0
    @inbounds for j in 1:n
        lcj = Lc[j]; dlcj = dLc[j]
        row = (j - 1) * n
        for i in 1:n
            lbi = Lb[i]; dlbi = dLb[i]
            gid = ids[row + i]
            vx = ux[gid]; vz = uz[gid]
            b_xi = dlbi * lcj
            b_eta = lbi * dlcj
            dux_dxi += vx * b_xi
            dux_deta += vx * b_eta
            duz_dxi += vz * b_xi
            duz_deta += vz * b_eta
        end
    end
    fx = 2.0 / leaf_hx(sq, lf[1])
    fy = 2.0 / leaf_hy(sq, lf[1])
    return (dux_dxi * fx, dux_deta * fy, duz_dxi * fx, duz_deta * fy)
end

@inline function _eval_vel_grad_at_ref!(Lb::Vector{Float64}, dLb::Vector{Float64},
                                        Lc::Vector{Float64}, dLc::Vector{Float64},
                                        rule::GLLRule, g::AbstractGeometry,
                                        sq::SemQuad, ux::Vector{Float64},
                                        uz::Vector{Float64}, lf::NTuple{3,Int},
                                        xi::Float64, eta::Float64)
    n = sq.p + 1
    lagrange_eval!(Lb, dLb, rule, xi)
    lagrange_eval!(Lc, dLc, rule, eta)
    ids = sq.elem[lf]
    dux_dxi = 0.0; dux_deta = 0.0; duz_dxi = 0.0; duz_deta = 0.0
    @inbounds for j in 1:n
        lcj = Lc[j]; dlcj = dLc[j]
        row = (j - 1) * n
        for i in 1:n
            lbi = Lb[i]; dlbi = dLb[i]
            gid = ids[row + i]
            vx = ux[gid]; vz = uz[gid]
            b_xi = dlbi * lcj
            b_eta = lbi * dlcj
            dux_dxi += vx * b_xi
            dux_deta += vx * b_eta
            duz_dxi += vz * b_xi
            duz_deta += vz * b_eta
        end
    end
    invJ = jacobian_inverse(g, sq, lf, xi, eta)
    return (invJ[1] * dux_dxi + invJ[2] * dux_deta,
            invJ[3] * dux_dxi + invJ[4] * dux_deta,
            invJ[1] * duz_dxi + invJ[2] * duz_deta,
            invJ[3] * duz_dxi + invJ[4] * duz_deta)
end

@inline _eval_particle_scalar(f::Real, ::Float64, ::Float64, ::Int) = Float64(f)
@inline _eval_particle_scalar(v::AbstractVector{Float64}, ::Float64, ::Float64, k::Int) = @inbounds v[k]
@inline _eval_particle_scalar(f::Function, x::Float64, y::Float64, ::Int) = Float64(f(x, y))

"""
    advance_tracer_stress!(swarm, sq, ux, uz, dt, eta_eval, G_eval;
                           corotation=:exact, leaves=nothing) -> TracerSwarm

Advance particle-borne deviatoric Maxwell stress `(swarm.txx, swarm.tyy,
swarm.txy)` over one step `dt` by sampling the local physical strain rate and
spin at each particle's location, applying objective Jaumann co-rotation
(`:exact` matrix exponential by default, or `:linear`), and relaxing via
[`maxwell_stress_step`](@ref) with material viscosity `eta_eval` and shear
modulus `G_eval` (each may be a scalar `Real`, a per-particle vector of length
`length(swarm)`, or a closure `(x, y) -> Float64`).

Particles where `G <= 0` are purely viscous and have their elastic stress
reset to zero.  Advecting particles with [`advect_tracers!`](@ref) transports
this stress history with zero Eulerian numerical diffusion.
"""
function advance_tracer_stress!(swarm::TracerSwarm, sq::SemQuad,
                                ux::Vector{Float64}, uz::Vector{Float64},
                                dt::Float64, eta_eval, G_eval;
                                corotation::Symbol=:exact,
                                tau_y_eval=nothing,
                                eta_damper::Float64=0.0,
                                leaves::Union{Nothing,Set{NTuple{3,Int}}}=nothing,
                                nthreads::Int=1)
    swarm.txx !== nothing ||
        throw(ArgumentError("advance_tracer_stress!: swarm has no stress history " *
                            "(initialise with init_tracers(...; track_stress=true))"))
    corotation in (:linear, :exact) ||
        throw(ArgumentError("corotation must be :linear or :exact, got :$corotation"))
    (isfinite(dt) && dt >= 0.0) ||
        throw(ArgumentError("dt must be finite and >= 0, got $dt"))
    length(ux) == sq.N && length(uz) == sq.N ||
        throw(ArgumentError("velocity length must match sq.N ($(sq.N))"))
    dt == 0.0 && return swarm
    lset = leaves === nothing ? Set(sq.leaves) : leaves
    return _advance_tracer_stress_typed!(swarm, sq.geom, sq, ux, uz, dt,
                                         eta_eval, G_eval, corotation === :exact,
                                         tau_y_eval, eta_damper, lset, nthreads)
end

function _advance_tracer_stress_typed!(swarm::TracerSwarm, g::G, sq::SemQuad,
                                       ux::Vector{Float64}, uz::Vector{Float64},
                                       dt::Float64, eta_eval, G_eval,
                                       use_exact::Bool,
                                       tau_y_eval, eta_damper::Float64,
                                       leaves::Set{NTuple{3,Int}},
                                       nthreads::Int=1) where {G<:AbstractGeometry}
    np = length(swarm.x)
    n = sq.p + 1
    rule = gll_rule_cached(sq.p)
    px = swarm.x; py = swarm.y; pleaf = swarm.leaf
    txx = swarm.txx::Vector{Float64}
    tyy = swarm.tyy::Vector{Float64}
    txy = swarm.txy::Vector{Float64}
    _par_for_chunks!(np, nthreads) do _, rng
        Lb = Vector{Float64}(undef, n)
        dLb = Vector{Float64}(undef, n)
        Lc = Vector{Float64}(undef, n)
        dLc = Vector{Float64}(undef, n)
        @inbounds for k in rng
            xk = px[k]; yk = py[k]
            Gk = _eval_particle_scalar(G_eval, xk, yk, k)
            if Gk <= 0.0
                txx[k] = 0.0; tyy[k] = 0.0; txy[k] = 0.0
                continue
            end
            lf, xi, eta = _locate_particle_ref(g, sq, leaves, pleaf[k], xk, yk)
            pleaf[k] = lf
            dux_dx, dux_dy, duz_dx, duz_dy = _eval_vel_grad_at_ref!(
                Lb, dLb, Lc, dLc, rule, g, sq, ux, uz, lf, xi, eta)
            exx = dux_dx
            ezz = duz_dy
            exz = 0.5 * (dux_dy + duz_dx)
            tr = exx + ezz
            wxy = 0.5 * (dux_dy - duz_dx)
            etak = _eval_particle_scalar(eta_eval, xk, yk, k)
            rxx, ryy, rxy = use_exact ?
                maxwell_stress_corotate_exact(txx[k], tyy[k], txy[k], wxy, dt) :
                maxwell_stress_corotate(txx[k], tyy[k], txy[k], wxy, dt)
            if tau_y_eval === nothing
                txx[k] = maxwell_stress_step(rxx, exx - tr / 3.0, dt, etak, Gk)
                tyy[k] = maxwell_stress_step(ryy, ezz - tr / 3.0, dt, etak, Gk)
                txy[k] = maxwell_stress_step(rxy, exz, dt, etak, Gk)
            else
                tyk = _eval_particle_scalar(tau_y_eval, xk, yk, k)
                rm = vep_return_map(exx - tr / 3.0, ezz - tr / 3.0, exz,
                                    rxx, ryy, rxy, etak, Gk, dt, tyk;
                                    eta_damper=eta_damper)
                txx[k] = rm.tau_xx
                tyy[k] = rm.tau_yy
                txy[k] = rm.tau_xy
            end
        end
    end
    return swarm
end

"""
    advance_tracer_plastic_strain!(swarm, sq, sp, ux, uz, pv, theta, pr, dt;
                                   material_model=nothing, leaves=nothing)
        -> TracerSwarm

Advance particle-borne accumulated plastic strain weakening `swarm.chi in [0, 1]`
over one time step `dt` using an unconditionally stable backward-Euler ODE step
at each particle's position:

- When `material_model === nothing`, evaluates [`semquad_plastic_strain_rate`](@ref)
  with `pr` (leaving `swarm.chi` unchanged if `weak_active(pr)` is false).
- When `material_model::MaterialModel` is supplied, evaluates each lithology's
  independent [`material_plastic_strain_rate`](@ref) using the particle's own
  un-diffused compositional vector `swarm.C[:, k]` and volume-fraction-averages
  the weakening production and healing rates.
"""
function advance_tracer_plastic_strain!(swarm::TracerSwarm, sq::SemQuad,
                                        sp::Union{SemQuad,SemDGP}, ux::Vector{Float64},
                                        uz::Vector{Float64}, pv::Vector{Float64},
                                        theta::Vector{Float64}, pr::Params,
                                        dt::Float64;
                                        material_model::Union{Nothing,MaterialModel}=nothing,
                                        leaves::Union{Nothing,Set{NTuple{3,Int}}}=nothing,
                                        nthreads::Int=1)
    swarm.chi !== nothing ||
        throw(ArgumentError("advance_tracer_plastic_strain!: swarm has no chi history " *
                            "(initialise with init_tracers(...; track_chi=true))"))
    (isfinite(dt) && dt >= 0.0) ||
        throw(ArgumentError("dt must be finite and >= 0, got $dt"))
    length(ux) == sq.N && length(uz) == sq.N && length(theta) == sq.N ||
        throw(ArgumentError("velocity and theta lengths must match sq.N ($(sq.N))"))
    length(pv) == sp.N ||
        throw(ArgumentError("pressure length ($(length(pv))) must match sp.N ($(sp.N))"))
    dt == 0.0 && return swarm
    if material_model === nothing && !weak_active(pr)
        return swarm
    end
    if material_model !== nothing && !_model_has_weak(material_model)
        return swarm
    end
    lset = leaves === nothing ? Set(sq.leaves) : leaves
    return _advance_tracer_chi_typed!(swarm, sq.geom, sq, sp, ux, uz, pv, theta,
                                      pr, dt, material_model, lset, nthreads)
end

function _advance_tracer_chi_typed!(swarm::TracerSwarm, g::G, sq::SemQuad,
                                    sp::SP, ux::Vector{Float64},
                                    uz::Vector{Float64}, pv::Vector{Float64},
                                    theta::Vector{Float64}, pr::Params,
                                    dt::Float64,
                                    material_model::Union{Nothing,MaterialModel},
                                    leaves::Set{NTuple{3,Int}},
                                    nthreads::Int=1) where {G<:AbstractGeometry,SP<:Union{SemQuad,SemDGP}}
    np = length(swarm.x)
    n = sq.p + 1
    rule = gll_rule_cached(sq.p)
    is_dgp = sp isa SemDGP
    px = swarm.x; py = swarm.y; pleaf = swarm.leaf
    pchi = swarm.chi::Vector{Float64}
    _par_for_chunks!(np, nthreads) do _, rng
        Lb = Vector{Float64}(undef, n)
        dLb = Vector{Float64}(undef, n)
        Lc = Vector{Float64}(undef, n)
        dLc = Vector{Float64}(undef, n)
        w_u = SemQuadEvalWork(n)
        w_p = is_dgp ? nothing : SemQuadEvalWork(sp.p + 1)
        dgp_vals = is_dgp ? Vector{Float64}(undef, (sp::SemDGP).nloc) : Float64[]
        w_mat = material_model === nothing ? Float64[] :
                Vector{Float64}(undef, length(material_model.materials))
        @inbounds for k in rng
            xk = px[k]; yk = py[k]
            lf, xi, eta = _locate_particle_ref(g, sq, leaves, pleaf[k], xk, yk)
            pleaf[k] = lf
            dux_dx, dux_dy, duz_dx, duz_dy = _eval_vel_grad_at_ref!(
                Lb, dLb, Lc, dLc, rule, g, sq, ux, uz, lf, xi, eta)
            exx = dux_dx
            ezz = duz_dy
            exz = 0.5 * (dux_dy + duz_dx)
            if g isa AxisymmetricShell
                uxk = _semquad_eval_ref!(w_u, sq, ux, xi, eta, lf)
                ephi = xk > 1.0e-12 ? (uxk / xk) : dux_dx
                edot = sqrt(0.5 * (exx * exx + ezz * ezz + ephi * ephi + 2.0 * exz * exz))
            else
                edot = sqrt(0.5 * (exx * exx + ezz * ezz + 2.0 * exz * exz))
            end
            thk = _semquad_eval_ref!(w_u, sq, theta, xi, eta, lf)
            pk = is_dgp ?
                 _dgp_eval_leaf(sp::SemDGP, pv, (sp::SemDGP).leaf_index[lf], xk, yk, dgp_vals) :
                 _semquad_eval_ref!(w_p::SemQuadEvalWork, sp::SemQuad, pv, xi, eta, lf)
            Tk = (g isa CartesianBox ? Tbar(yk, pr.H) : semquad_base_T(pr, g, xk, yk)) + thk
            hk = g isa CartesianBox ? yk : height(g, xk, yk)
            chik = pchi[k]
            P_lin = 0.0
            P_rate = 0.0
            H_rate = 0.0
            if material_model === nothing
                eps_pl = semquad_plastic_strain_rate(Tk, hk, edot, pk, chik, pr)
                src = eps_pl / pr.weak_eps_ref
                if pr.weak_mode === :linear
                    P_lin = src
                else
                    P_rate = src
                    isfinite(pr.weak_heal_time) && (H_rate = 1.0 / pr.weak_heal_time)
                end
            else
                mats = material_model.materials
                material_weights!(w_mat, @view(swarm.C[:, k]), length(mats))
                for i in eachindex(mats)
                    wi = w_mat[i]
                    wi == 0.0 && continue
                    mi = mats[i]
                    _spec_weak_active(mi) || continue
                    eps_pl = material_plastic_strain_rate(mi, Tk, hk, edot, pk, chik)
                    src = eps_pl / mi.weak_eps_ref
                    if mi.weak_mode === :linear
                        P_lin += wi * src
                    else
                        P_rate += wi * src
                        isfinite(mi.weak_heal_time) && (H_rate += wi / mi.weak_heal_time)
                    end
                end
            end
            chi_new = (chik + dt * (P_lin + P_rate)) / (1.0 + dt * (P_rate + H_rate))
            pchi[k] = clamp(chi_new, 0.0, 1.0)
        end
    end
    return swarm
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
