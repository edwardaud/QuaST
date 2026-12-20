# ---------------------------------------------------------------------------
# Domain boundary clamping & periodic seam wrapping
# ---------------------------------------------------------------------------

@inline function _wrap_clamp_particle(g::CartesianBox, sq::SemQuad,
                                      x::Float64, y::Float64)
    xc = g.seam === :periodic_x ? mod(x, g.Lx) : clamp(x, 0.0, g.Lx)
    return (xc, clamp(y, 0.0, 1.0))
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

@inline function _wrap_clamp_particle(g::FreeSurfaceBox, sq::SemQuad,
                                      x::Float64, y::Float64)
    xc = g.seam === :periodic_x ? mod(x, g.Lx) : clamp(x, 0.0, g.Lx)
    ylo = fs_bot_elevation(g, xc)
    yhi = 1.0 + fs_top_elevation(g, xc)
    return (xc, clamp(y, ylo, yhi))
end

@inline function _wrap_clamp_particle(g::AbstractGeometry, sq::SemQuad,
                                      x::Float64, y::Float64)
    S, T = element_inverse(g, sq, x, y)
    Sc = _geom_periodic_x(g) ? mod(S, 1.0) : clamp(S, 0.0, 1.0)
    Tc = _geom_periodic_y(g) ? mod(T, 1.0) : clamp(T, 0.0, 1.0)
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
    S = _geom_periodic_x(g) ? mod(S, 1.0) : clamp(S, 0.0, 1.0)
    T = _geom_periodic_y(g) ? mod(T, 1.0) : clamp(T, 0.0, 1.0)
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
                         clamp_geom::Union{Nothing,AbstractGeometry}=nothing,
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
    gc = clamp_geom === nothing ? sq.geom : clamp_geom
    return _advect_tracers_typed!(swarm, sq.geom, gc, sq, ux, uz, dt / substeps,
                                  scheme, lset, substeps, nthreads)
end

function _advect_tracers_typed!(swarm::TracerSwarm, g::G, gc::GC, sq::SemQuad,
                                ux::Vector{Float64}, uz::Vector{Float64},
                                hdt::Float64, scheme::Symbol,
                                leaves::Set{NTuple{3,Int}},
                                substeps::Int,
                                nthreads::Int=1) where {G<:AbstractGeometry,GC<:AbstractGeometry}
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
                    xm, ym = _wrap_clamp_particle(gc, sq, xk + 0.5 * hdt * vx1,
                                                  yk + 0.5 * hdt * vz1)
                    lf2, xi2, eta2 = _locate_particle_ref(g, sq, leaves, lf, xm, ym)
                    vx2, vz2 = _eval_vel_at_ref!(work, rule, sq, ux, uz, lf2, xi2, eta2)
                    xk, yk = _wrap_clamp_particle(gc, sq, xk + hdt * vx2, yk + hdt * vz2)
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

                    x2, y2 = _wrap_clamp_particle(gc, sq, xk + 0.5 * hdt * vx1,
                                                  yk + 0.5 * hdt * vz1)
                    lf2, xi2, eta2 = _locate_particle_ref(g, sq, leaves, lf1, x2, y2)
                    vx2, vz2 = _eval_vel_at_ref!(work, rule, sq, ux, uz, lf2, xi2, eta2)

                    x3, y3 = _wrap_clamp_particle(gc, sq, xk + 0.5 * hdt * vx2,
                                                  yk + 0.5 * hdt * vz2)
                    lf3, xi3, eta3 = _locate_particle_ref(g, sq, leaves, lf2, x3, y3)
                    vx3, vz3 = _eval_vel_at_ref!(work, rule, sq, ux, uz, lf3, xi3, eta3)

                    x4, y4 = _wrap_clamp_particle(gc, sq, xk + hdt * vx3, yk + hdt * vz3)
                    lf4, xi4, eta4 = _locate_particle_ref(g, sq, leaves, lf3, x4, y4)
                    vx4, vz4 = _eval_vel_at_ref!(work, rule, sq, ux, uz, lf4, xi4, eta4)

                    xk, yk = _wrap_clamp_particle(
                        gc, sq,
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
        surv_all = nothing
        is_per_x = _geom_periodic_x(g) && (g isa CartesianBox || g isa FreeSurfaceBox)
        Lx_per = is_per_x ? sq.Lx : 0.0
        for lf in sq.leaves
            ids = buckets[lf]
            # Count surviving particles in this leaf
            alive = [k for k in ids if keep[k]]
            need = min_per_leaf - length(alive)
            need <= 0 && continue
            if isempty(alive) && surv_all === nothing
                surv_all = Int[k for k in eachindex(swarm.x) if keep[k]]
            end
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
                else
                    # Empty leaf: locate nearest surviving particle across swarm so
                    # binary compositions, plastic weakening chi, and Maxwell stress
                    # tensor history are never smeared or zeroed under dynamic AMR.
                    best_k = 0
                    if surv_all !== nothing && !isempty(surv_all)
                        best_d2 = Inf
                        @inbounds for k in (surv_all::Vector{Int})
                            dx = abs(swarm.x[k] - xn)
                            is_per_x && dx > 0.5 * Lx_per && (dx = Lx_per - dx)
                            dy = swarm.y[k] - yn
                            d2 = dx * dx + dy * dy
                            if d2 < best_d2
                                best_d2 = d2
                                best_k = k
                            end
                        end
                    end
                    if fallback_fields !== nothing && length(fallback_fields) == nfields
                        for m in 1:nfields
                            cvec[m] = _semquad_eval_at_leaf!(eval_w, sq,
                                                             fallback_fields[m],
                                                             xn, yn, lf)
                        end
                    elseif best_k > 0
                        for m in 1:nfields
                            cvec[m] = swarm.C[m, best_k]
                        end
                    else
                        for m in 1:nfields
                            cvec[m] = global_mean[m]
                        end
                    end
                    if best_k > 0
                        has_chi && (chi_val = swarm.chi[best_k])
                        if has_tau
                            txx_val = swarm.txx[best_k]
                            tyy_val = swarm.tyy[best_k]
                            txy_val = swarm.txy[best_k]
                        end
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
