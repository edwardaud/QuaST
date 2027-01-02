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

@inline function _wrap_clamp_particle(g::AxisymmetricShell, sq::SemQuad,
                                      x::Float64, y::Float64)
    # Cylindrical radius R = x >= 0 across the impermeable polar axis (`V6-P1-11a`).
    R = x < 0.0 ? 0.0 : x
    r = hypot(R, y)
    r_c = clamp(r, g.R0, g.R1)
    phi = r > 0.0 ? atan(y, R) : 0.0
    phi_c = clamp(phi, g.phi_min, g.phi_max)
    if x >= 0.0 && r_c == r && phi_c == phi
        return (x, y)
    end
    sp, cp = sincos(phi_c)
    return (max(r_c * cp, 0.0), r_c * sp)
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
    has_chi = swarm.chi !== nothing
    has_tau = swarm.txx !== nothing
    # Volume- and mass-conserving pairwise merging for overpopulated leaves
    # (Gassmöller et al. 2018 / `V2-P1-14`): preserves total volume `sum(w)`,
    # compositional mass `sum(w * C)`, history integrals, and exact binary values.
    if max_per_leaf > 0
        for lf in sq.leaves
            ids = buckets[lf]
            cnt = length(ids)
            cnt <= max_per_leaf && continue
            # Compute local reference coordinates (xi, eta) in [-1, 1]^2
            xis = Vector{Float64}(undef, cnt)
            etas = Vector{Float64}(undef, cnt)
            @inbounds for j in 1:cnt
                k = ids[j]
                S, T = element_inverse(g, sq, swarm.x[k], swarm.y[k])
                xij, etaj = leaf_ref(sq, lf, S, T)
                xis[j] = clamp(xij, -1.0, 1.0)
                etas[j] = clamp(etaj, -1.0, 1.0)
            end
            # Sort deterministically by Hilbert-like (xi, eta) order
            perm = sortperm(1:cnt; by=j -> (round(Int, 1024.0 * xis[j]), etas[j], ids[j]))
            act = Int[ids[p] for p in perm]
            axi = Float64[xis[p] for p in perm]
            aet = Float64[etas[p] for p in perm]
            n_merges = cnt - max_per_leaf
            for _ in 1:n_merges
                m_act = length(act)
                win = m_act > 128 ? 32 : m_act
                best_ia = 1; best_ib = 2
                best_tier1 = Inf
                best_tier2 = Inf
                found_t1 = false
                @inbounds for ia in 1:(m_act - 1)
                    ka = act[ia]
                    wa = swarm.w[ka]
                    xia = axi[ia]; eta = aet[ia]
                    jb_max = min(m_act, ia + win)
                    for ib in (ia + 1):jb_max
                        kb = act[ib]
                        wb = swarm.w[kb]
                        wsum = wa + wb
                        dxi = xia - axi[ib]
                        det = eta - aet[ib]
                        d2 = dxi * dxi + det * det
                        dc2 = 0.0
                        same = true
                        for m in 1:nfields
                            dm = swarm.C[m, ka] - swarm.C[m, kb]
                            dc2 += dm * dm
                            abs(dm) > 1.0e-12 && (same = false)
                        end
                        if same && has_chi
                            abs((swarm.chi::Vector{Float64})[ka] - (swarm.chi::Vector{Float64})[kb]) > 1.0e-12 &&
                                (same = false)
                        end
                        if same
                            cost = wsum * d2
                            if !found_t1 || cost < best_tier1
                                found_t1 = true
                                best_tier1 = cost
                                best_ia = ia; best_ib = ib
                            end
                        elseif !found_t1
                            cost = wsum * (d2 + dc2)
                            if cost < best_tier2
                                best_tier2 = cost
                                best_ia = ia; best_ib = ib
                            end
                        end
                    end
                end
                ka = act[best_ia]; kb = act[best_ib]
                wa = swarm.w[ka]; wb = swarm.w[kb]
                w_new = wa + wb
                fa = wa / w_new; fb = wb / w_new
                xi_new = clamp(fa * axi[best_ia] + fb * axi[best_ib], -1.0, 1.0)
                et_new = clamp(fa * aet[best_ia] + fb * aet[best_ib], -1.0, 1.0)
                xn, yn = element_map(g, sq, lf, xi_new, et_new)
                @inbounds begin
                    swarm.x[ka] = xn
                    swarm.y[ka] = yn
                    swarm.w[ka] = w_new
                    for m in 1:nfields
                        va = swarm.C[m, ka]; vb = swarm.C[m, kb]
                        swarm.C[m, ka] = va == vb ? va : (fa * va + fb * vb)
                    end
                    if has_chi
                        chv = swarm.chi::Vector{Float64}
                        va = chv[ka]; vb = chv[kb]
                        chv[ka] = va == vb ? va : (fa * va + fb * vb)
                    end
                    if has_tau
                        for tv in (swarm.txx::Vector{Float64},
                                   swarm.tyy::Vector{Float64},
                                   swarm.txy::Vector{Float64})
                            va = tv[ka]; vb = tv[kb]
                            tv[ka] = va == vb ? va : (fa * va + fb * vb)
                        end
                    end
                end
                axi[best_ia] = xi_new
                aet[best_ia] = et_new
                keep[kb] = false
                n_removed += 1
                deleteat!(act, best_ib)
                deleteat!(axi, best_ib)
                deleteat!(aet, best_ib)
            end
        end
    end
    # Stratified void-filling + donor-weight splitting for underpopulated leaves
    # (`V2-P1-14`): maintains uniform spatial coverage across repeated AMR cycles
    # while conserving total volume, compositional mass, and history integrals.
    add_x = Float64[]
    add_y = Float64[]
    add_C = Vector{Float64}[]
    add_lf = NTuple{3,Int}[]
    add_w = Float64[]
    add_donor = Int[]
    add_chi = Float64[]
    add_txx = Float64[]
    add_tyy = Float64[]
    add_txy = Float64[]
    n_inserted = 0
    if min_per_leaf > 0
        rng = Random.Xoshiro(seed)
        w_tot_all = isempty(swarm.x) ? 0.0 : sum(swarm.w)
        global_mean = [if isempty(swarm.x)
                           0.0
                       elseif w_tot_all > 0.0
                           s = 0.0
                           @inbounds for k in eachindex(swarm.x)
                               s += swarm.w[k] * swarm.C[m, k]
                           end
                           s / w_tot_all
                       else
                           sum(@view swarm.C[m, :]) / length(swarm.x)
                       end
                       for m in 1:nfields]
        global_chi_mean = if has_chi && !isempty(swarm.x)
            if w_tot_all > 0.0
                s = 0.0
                chv = swarm.chi::Vector{Float64}
                @inbounds for k in eachindex(swarm.x)
                    s += swarm.w[k] * chv[k]
                end
                s / w_tot_all
            else
                sum(swarm.chi::Vector{Float64}) / length(swarm.x)
            end
        else
            0.0
        end
        eval_w = SemQuadEvalWork(sq.p + 1)
        surv_all = nothing
        is_per_x = _geom_periodic_x(g) && (g isa CartesianBox || g isa FreeSurfaceBox)
        Lx_per = is_per_x ? sq.Lx : 0.0
        nx_s, ny_s = _tracer_subgrid_dims(min_per_leaf)
        dxi_s = 2.0 / nx_s
        det_s = 2.0 / ny_s
        sub_cnt = zeros(Int, nx_s * ny_s)
        donor_kids = zeros(Int, length(swarm.x))
        for lf in sq.leaves
            ids = buckets[lf]
            # Count surviving particles in this leaf
            alive = Int[k for k in ids if keep[k]]
            need = min_per_leaf - length(alive)
            need <= 0 && continue
            if isempty(alive) && surv_all === nothing
                surv_all = Int[k for k in eachindex(swarm.x) if keep[k]]
            end
            # Count existing occupancy per sub-cell for stratified void-filling
            fill!(sub_cnt, 0)
            @inbounds for k in alive
                S, T = element_inverse(g, sq, swarm.x[k], swarm.y[k])
                xik, etk = leaf_ref(sq, lf, S, T)
                ic = clamp(floor(Int, (xik + 1.0) / dxi_s) + 1, 1, nx_s)
                jc = clamp(floor(Int, (etk + 1.0) / det_s) + 1, 1, ny_s)
                sub_cnt[(jc - 1) * nx_s + ic] += 1
            end
            lmeas = leaf_measure(g, sq, lf)
            for _ in 1:need
                # Pick least-occupied sub-cell deterministically
                best_sc = 1
                best_occ = sub_cnt[1]
                @inbounds for sc in 2:(nx_s * ny_s)
                    if sub_cnt[sc] < best_occ
                        best_occ = sub_cnt[sc]
                        best_sc = sc
                    end
                end
                sub_cnt[best_sc] += 1
                jc = div(best_sc - 1, nx_s) + 1
                ic = mod(best_sc - 1, nx_s) + 1
                xi = -1.0 + (ic - 0.5) * dxi_s + (rand(rng) - 0.5) * 0.8 * dxi_s
                eta = -1.0 + (jc - 0.5) * det_s + (rand(rng) - 0.5) * 0.8 * det_s
                xn, yn = element_map(g, sq, lf, xi, eta)
                cvec = Vector{Float64}(undef, nfields)
                chi_val = global_chi_mean
                txx_val = 0.0; tyy_val = 0.0; txy_val = 0.0
                donor_k = 0
                w_init = lmeas > 0.0 ? (lmeas / need) : 1.0
                if !isempty(alive)
                    # Nearest surviving donor in this leaf (tie-break by largest current share)
                    best_k = alive[1]
                    best_d2 = Inf
                    best_ws = -1.0
                    @inbounds for k in alive
                        dx = swarm.x[k] - xn
                        dy = swarm.y[k] - yn
                        d2 = dx * dx + dy * dy
                        ws = swarm.w[k] / (1 + donor_kids[k])
                        if d2 < best_d2 - 1.0e-14 || (abs(d2 - best_d2) <= 1.0e-14 && ws > best_ws)
                            best_d2 = d2
                            best_ws = ws
                            best_k = k
                        end
                    end
                    donor_k = best_k
                    donor_kids[best_k] += 1
                    @inbounds for m in 1:nfields
                        cvec[m] = swarm.C[m, best_k]
                    end
                    has_chi && (chi_val = (swarm.chi::Vector{Float64})[best_k])
                    if has_tau
                        txx_val = (swarm.txx::Vector{Float64})[best_k]
                        tyy_val = (swarm.tyy::Vector{Float64})[best_k]
                        txy_val = (swarm.txy::Vector{Float64})[best_k]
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
                        # Preserve global particle volume sum(w) by splitting
                        # nearest surviving donor's weight (`V6-P1-11b`).
                        if best_k > 0
                            donor_k = best_k
                            donor_kids[best_k] += 1
                        end
                    elseif best_k > 0
                        donor_k = best_k
                        donor_kids[best_k] += 1
                        @inbounds for m in 1:nfields
                            cvec[m] = swarm.C[m, best_k]
                        end
                    else
                        @inbounds for m in 1:nfields
                            cvec[m] = global_mean[m]
                        end
                    end
                    if best_k > 0
                        has_chi && (chi_val = (swarm.chi::Vector{Float64})[best_k])
                        if has_tau
                            txx_val = (swarm.txx::Vector{Float64})[best_k]
                            tyy_val = (swarm.tyy::Vector{Float64})[best_k]
                            txy_val = (swarm.txy::Vector{Float64})[best_k]
                        end
                    end
                end
                push!(add_x, xn)
                push!(add_y, yn)
                push!(add_C, cvec)
                push!(add_lf, lf)
                push!(add_w, w_init)
                push!(add_donor, donor_k)
                has_chi && push!(add_chi, chi_val)
                if has_tau
                    push!(add_txx, txx_val)
                    push!(add_tyy, tyy_val)
                    push!(add_txy, txy_val)
                end
                n_inserted += 1
            end
        end
        # Split each donor's weight equally among itself and its spawned children
        @inbounds for k in eachindex(donor_kids)
            nk = donor_kids[k]
            nk > 0 && (swarm.w[k] /= (1 + nk))
        end
        @inbounds for j in 1:n_inserted
            dk = add_donor[j]
            dk > 0 && (add_w[j] = swarm.w[dk])
        end
    end
    if n_removed > 0 || n_inserted > 0
        n_keep = count(keep)
        n_new = n_keep + n_inserted
        new_x = Vector{Float64}(undef, n_new)
        new_y = Vector{Float64}(undef, n_new)
        new_C = Matrix{Float64}(undef, nfields, n_new)
        new_lf = Vector{NTuple{3,Int}}(undef, n_new)
        new_w = Vector{Float64}(undef, n_new)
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
            new_w[widx] = swarm.w[k]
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
            new_w[widx] = add_w[j]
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
        swarm.w = new_w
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
