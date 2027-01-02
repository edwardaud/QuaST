# One adaptive pass of the coupled quadtree SEM convection loop.
#
# `semquad_amr_passes!` runs `passes` consecutive AMR cycles on the same time
# level: gradient-jump indicator, Dörfler marking, coarsening, the wall rule and
# the 2:1 balance, each cycle transferring `theta`, `theta_prev` and whatever the
# caller hands it.  It is the function the driver calls every `amr_every` steps;
# the policy it implements is described in the user guide.

"""
    LAST_AMR_STATS

Diagnostic `Ref` recording leaf counts from the most recent
[`semquad_amr_passes!`](@ref) call as
`(refined, coarsened, merged, leaves)`.  Read-only diagnostic out-parameter
(not thread-safe across concurrent runs).
"""
const LAST_AMR_STATS = Ref((refined=0, coarsened=0, merged=0, leaves=0))

# Maximum physical normal gradient `|grad(theta) . n|` over the GLL nodes of
# mapped wall face `side` of leaf `lf` (zero-allocation stack face normal).
function _amr_mapped_wall_normal_grad_max(g::AbstractGeometry, sq::SemQuad,
                                          lf::NTuple{3,Int}, side::Symbol,
                                          theta::Vector{Float64})::Float64
    n = sq.p + 1
    isx = side === :xminus || side === :xplus
    sgn = (side === :xplus || side === :yplus) ? 1.0 : -1.0
    ids = sq.elem[lf]
    d = 0.0
    @inbounds for q in 1:n
        xi, eta = _wall_ref_point(side, sq.xi[q])
        J, _ = element_jacobian(g, sq, lf, xi, eta)
        inv = jacobian_inverse(g, sq, lf, xi, eta)
        if isx
            a = J[2]; b = J[4]
            jmag = hypot(a, b)
            nx = sgn * b / jmag
            ny = -sgn * a / jmag
            i = side === :xplus ? n : 1
            j = q
        else
            a = J[1]; b = J[3]
            jmag = hypot(a, b)
            nx = -sgn * b / jmag
            ny = sgn * a / jmag
            i = q
            j = side === :yplus ? n : 1
        end
        dxi = 0.0
        deta = 0.0
        for c in 1:n
            dxi += sq.D[i, c] * theta[ids[(j - 1) * n + c]]
            deta += sq.D[j, c] * theta[ids[(c - 1) * n + i]]
        end
        gx = dxi * inv[1] + deta * inv[2]
        gy = dxi * inv[3] + deta * inv[4]
        gn = abs(gx * nx + gy * ny)
        gn > d && (d = gn)
    end
    return d
end

"""
    semquad_amr_passes!(ss, qt, theta, theta_prev; passes=1, refine_frac=0.2,
                        coarsen_frac=0.0)

Run `passes` consecutive AMR cycles on the same time level.  Each pass recomputes
the gradient-jump indicator on the current mesh, refines/balances, rebuilds the
Taylor–Hood spaces, and transfers `theta`/`theta_prev`.  `passes=1` is the
original one-level-per-step behaviour; larger values are a numerical budget to
let interior plumes catch up with a heavily refined wall.  Every pass may trade
coarsening for refinement (the budget exchange), so `coarsen_frac` is not zeroed
after the first pass.  Returns `(ss, theta, theta_prev, nrefined)`.

The cycle is [`amr_cycle_balanced!`](@ref): relative
Dörfler thresholds from above and below, budget exchange instead of a refine
stop at the budget, a wall-row-only protect set and an `AmrCooldown` hysteresis.
It is the only adaptive policy: the `:classic` fraction + hard-budget path was
removed at `8c622df`. `refine_wall_to_min!` and the hard leaf
budget pass below are part of the cycle, not of a policy.

`indicator` selects the field the jump estimator is applied to: `:theta` (the
default and the production path), `:velocity`, or `:both` (the theta and
velocity indicators, each divided by its own total, added --
[`semquad_combined_jump`](@ref)).  The two non-theta modes require the velocity
that is currently on the mesh: pass it as `ux`/`uz` (scalar node layout, length
`ss.su.N`).  They are validated only when the selected indicator reads them, so
existing `:theta` callers are unaffected, and a multi-pass non-theta cycle
transfers the two components along with `theta` between passes.

`amr_cap_aware` (default `false`) forwards the opt-in max-level Dörfler
fallback of [`amr_cycle_balanced!`](@ref): when the standard marked prefix is
entirely at `max_level`, that cycle substitutes the capped prefix one-for-one
with the highest-eta refinable, non-cooled leaves (effective `tau_r` = lowest
marked eta, target = sum of the marked eta).  It requires
`amr_coarsen_gate=true` and leaves every historical default trajectory
bit-for-bit unchanged.

`amr_cooldown` is the `AmrCooldown` hysteresis state of the balanced cycle: pass
the same object to every call of a run so the no-refine/no-coarsen cooldowns and
the cycle counter survive across calls.  A direct caller that omits it gets a
fresh `AmrCooldown()` for that call only -- there is no shared hysteresis state
between separate calls without the keyword.  The production driver owns one state
for the whole run (`run_semquad_simulation` creates it, restores it on a resume,
returns it as `cooldown` and passes it here) exactly as it does for the
`initial_refine`/in-loop cycle calls.
"""
function semquad_amr_passes!(ss::SemStokes, qt::Quadtree,
                             theta::Vector{Float64}, theta_prev::Vector{Float64};
                             refine_frac::Float64=0.2,
                             coarsen_frac::Float64=0.0,
                             passes::Int=1,
                             max_level::Int=typemax(Int),
                             max_leaves::Int=typemax(Int),
                             wall_min_level::Int=0,
                             wall_strip::Float64=0.1,
                             symmetry::Symbol=:none,
                             transfer_mode::Symbol=:nodal,
                             hotspot_weight::Float64=0.0, hotspot_frac::Float64=0.5,
                             hotspot_min_level::Int=0, hotspot_mode::Symbol=:theta, hotspot_zmin::Float64=0.0, zero_side_eta::Bool=false, side_strip::Float64=0.05,
                             top_wall_level::Int=0, top_wall_frac::Float64=0.5,
                             amr_cooldown::Union{Nothing,AmrCooldown}=nothing,
                             amr_hysteresis::Int=1,
                             amr_coarsen_gate::Bool=true,
                             amr_cap_aware::Bool=false,
                             indicator::Symbol=:theta,
                             # Velocity components on the scalar (Q2) node
                             # layout of `ss`.  Only `:velocity` and `:both`
                             # read them; `:theta` ignores them, so every
                             # existing caller keeps its bitwise result.
                             # They are required (and length-checked) exactly
                             # when the selected indicator needs them; the old
                             # code read `ux`/`uz` here without ever receiving
                             # them, which threw `UndefVarError` on the first
                             # AMR cycle of every `:velocity`/`:both` run (G234
                             # now pins that they are passed and used).
                             ux::Union{Nothing,Vector{Float64}}=nothing,
                             uz::Union{Nothing,Vector{Float64}}=nothing,
                             amr_weights::Union{Nothing,NamedTuple}=nothing,
                             comp_fields=nothing,
                             dg_fields=nothing,
                             chi::Union{Nothing,Vector{Float64}}=nothing,
                             pr=nothing,
                             pv::Union{Nothing,Vector{Float64}}=nothing,
                             phases::AbstractVector{PhaseTransition}=PhaseTransition[],
                             material_model=nothing,
                             fs_top::Bool=false,
                             fs_bot::Bool=false,
                             zero_walls::Bool=true)
    passes >= 1 || throw(ArgumentError("passes must be >= 1"))
    amr_hysteresis >= 0 ||
        throw(ArgumentError("amr_hysteresis must be >= 0"))
    amr_cap_aware && !amr_coarsen_gate &&
        throw(ArgumentError("amr_cap_aware requires amr_coarsen_gate=true: " *
                            "the legacy gate-off coarsening branch has no " *
                            "mark-protection hook for the fallback marks"))
    indicator in (:theta, :velocity, :both, :composite) ||
        throw(ArgumentError("indicator must be :theta, :velocity, :both or :composite"))
    amr_weights !== nothing && _validate_amr_weights(amr_weights)
    cool = amr_cooldown === nothing ? AmrCooldown() : amr_cooldown
    sq = ss.su
    g = sq.geom
    if indicator === :velocity || indicator === :both
        ux === nothing &&
            throw(ArgumentError("indicator=$(indicator) needs the velocity " *
                                "x-component: pass ux (and uz) on the scalar " *
                                "node layout of ss"))
        uz === nothing &&
            throw(ArgumentError("indicator=$(indicator) needs the velocity " *
                                "z-component: pass uz (and ux) on the scalar " *
                                "node layout of ss"))
        length(ux) == sq.N ||
            throw(ArgumentError("ux node field has $(length(ux)) entries, " *
                                "mesh needs $(sq.N)"))
        length(uz) == sq.N ||
            throw(ArgumentError("uz node field has $(length(uz)) entries, " *
                                "mesh needs $(sq.N)"))
    elseif indicator === :composite
        if ux !== nothing
            length(ux) == sq.N ||
                throw(ArgumentError("ux node field has $(length(ux)) entries, mesh needs $(sq.N)"))
        end
        if uz !== nothing
            length(uz) == sq.N ||
                throw(ArgumentError("uz node field has $(length(uz)) entries, mesh needs $(sq.N)"))
        end
    end
    comp_loc = comp_fields
    dg_loc = dg_fields
    chi_loc = chi
    pv_loc = pv
    nr = 0
    nc = 0
    merged_total = 0
    for pass in 1:passes
        # `indicator` selects what the jump estimator is applied to.  `:theta` is
        # the historical field and the default; `:velocity` sees a grid-scale
        # velocity error that a smooth temperature cannot (PHASE1.md 1.1).
        # `:both` normalises each field by its own total before adding
        # (`semquad_combined_jump`), so the velocity's raw 1e13-1e14 scale
        # advantage at Ra=1e8 cannot turn the sum back into `:velocity`.
        # `:composite` evaluates `semquad_composite_indicator` with user weights.
        eta = indicator === :velocity ?
              semquad_velocity_jump(sq, qt, ux, uz) :
              indicator === :both ?
              semquad_combined_jump(sq, qt, theta, ux, uz) :
              indicator === :composite ?
              semquad_composite_indicator(
                  sq, qt;
                  weights=(amr_weights === nothing ? (theta=1.0, velocity=1.0) : amr_weights),
                  theta=theta, ux=ux, uz=uz,
                  comp=comp_loc, dg_fields=dg_loc, chi=chi_loc,
                  pr=pr, pv=pv_loc, sp=ss.sp, phases=phases,
                  material_model=material_model,
                  fs_top=fs_top, fs_bot=fs_bot) :
              semquad_gradient_jump(sq, qt, theta)

        protect = Set{NTuple{3,Int}}()
        # (c') Only the first/last wall rows are protected: the strip's minimum
        # level is guaranteed by `refine_wall_to_min!` below, and the absolute
        # theta-range guard of the removed `:classic` policy has no replacement
        # -- the relative Dörfler cut inside `amr_cycle_balanced!` decides which
        # quartets may be coarsened.  On a mapped geometry these are the rows on
        # the geometry's physical Dirichlet walls (`nu_wall_sides`, the annulus's
        # circles), not the logical top/bottom rows.  The box branch is the
        # historical body, so the box path pays no new abstract-typed dispatch.
        if g isa CartesianBox
            for lf in qt.leaves
                if lf[3] == 0 || lf[3] == qt.ny0 * (1 << lf[1]) - 1
                    push!(protect, lf)
                end
            end
        else
            for lf in qt.leaves
                if _amr_wall_leaf(g, qt, lf)
                    push!(protect, lf)
                end
            end
        end
        if zero_side_eta
            if g isa CartesianBox
                if !_geom_periodic_x(g)
                    for lf in qt.leaves
                        hx = leaf_hx(qt, lf[1])
                        xc = (lf[2] + 0.5) * hx
                        if xc <= side_strip || xc >= sq.Lx - side_strip
                            eta[lf] = 0.0
                        end
                    end
                end
            else
                lat_is_x, has_lo, has_hi = _amr_lateral_side_info(g)
                if has_lo || has_hi
                    for lf in qt.leaves
                        if _amr_in_side_strip(g, qt, lf, side_strip,
                                              lat_is_x, has_lo, has_hi)
                            eta[lf] = 0.0
                        end
                    end
                end
            end
        end
        if top_wall_level > 0
            if g isa CartesianBox
                n = sq.p + 1
                ds_bot = Dict{NTuple{3,Int},Float64}()
                ds_top = Dict{NTuple{3,Int},Float64}()
                dmax_top = 0.0; dmax_bot = 0.0
                for lf in qt.leaves
                    on_bot = (lf[3] == 0)
                    on_top = (lf[3] == qt.ny0 * (1 << lf[1]) - 1)
                    (on_bot || on_top) || continue
                    ids = sq.elem[lf]
                    inv_h = 2.0 / leaf_hy(qt, lf[1])
                    if on_bot
                        d = 0.0
                        @inbounds for i in 1:n
                            s = 0.0
                            for j in 1:n
                                s += sq.D[1, j] * theta[ids[(j - 1) * n + i]]
                            end
                            gn = abs(inv_h * s)
                            gn > d && (d = gn)
                        end
                        ds_bot[lf] = d
                        dmax_bot = max(dmax_bot, d)
                    end
                    if on_top
                        d = 0.0
                        @inbounds for i in 1:n
                            s = 0.0
                            for j in 1:n
                                s += sq.D[n, j] * theta[ids[(j - 1) * n + i]]
                            end
                            gn = abs(inv_h * s)
                            gn > d && (d = gn)
                        end
                        ds_top[lf] = d
                        dmax_top = max(dmax_top, d)
                    end
                end
                if dmax_top + dmax_bot > 0.0
                    target = max(10.0 * maximum(values(eta)), 1.0)
                    for (ds_side, dm) in ((ds_bot, dmax_bot), (ds_top, dmax_top))
                        dm > 0.0 || continue
                        for (lf, d) in ds_side
                            lf[1] < top_wall_level || continue
                            d > top_wall_frac * dm && (eta[lf] = max(eta[lf], target))
                        end
                    end
                end
            else
                side_bot, side_top = nu_wall_sides(g)
                ds_bot = Dict{NTuple{3,Int},Float64}()
                ds_top = Dict{NTuple{3,Int},Float64}()
                dmax_top = 0.0; dmax_bot = 0.0
                for lf in qt.leaves
                    if _on_logical_wall(lf, side_bot, sq)
                        d = _amr_mapped_wall_normal_grad_max(g, sq, lf, side_bot, theta)
                        ds_bot[lf] = d
                        dmax_bot = max(dmax_bot, d)
                    end
                    if _on_logical_wall(lf, side_top, sq)
                        d = _amr_mapped_wall_normal_grad_max(g, sq, lf, side_top, theta)
                        ds_top[lf] = d
                        dmax_top = max(dmax_top, d)
                    end
                end
                if dmax_top + dmax_bot > 0.0
                    target = max(10.0 * maximum(values(eta)), 1.0)
                    for (ds_side, dm) in ((ds_bot, dmax_bot), (ds_top, dmax_top))
                        dm > 0.0 || continue
                        for (lf, d) in ds_side
                            lf[1] < top_wall_level || continue
                            d > top_wall_frac * dm && (eta[lf] = max(eta[lf], target))
                        end
                    end
                end
            end
        end
        if hotspot_weight > 0.0 || hotspot_min_level > 0
            if g isa CartesianBox
                if hotspot_mode === :anomaly
                    nb = 256
                    sums = zeros(Float64, nb); cnts = zeros(Int, nb)
                    for g in 1:sq.N
                        b = clamp(floor(Int, sq.coords[g][2] * nb) + 1, 1, nb)
                        sums[b] += theta[g]; cnts[b] += 1
                    end
                    means = [cnts[b] > 0 ? sums[b] / cnts[b] : 0.0
                             for b in 1:nb]
                end
                hotval = function (lf)
                    ids = sq.elem[lf]
                    m = -Inf
                    for g in ids
                        v = theta[g]
                        if hotspot_mode === :anomaly
                            b = clamp(floor(Int, sq.coords[g][2] * nb) + 1, 1, nb)
                            v -= means[b]
                        end
                        m = max(m, v)
                    end
                    m
                end
                vals = Dict(lf => hotval(lf) for lf in qt.leaves)
                thmax = maximum(values(vals))
                if thmax > 0.0
                    th0 = hotspot_frac * thmax
                    if hotspot_weight > 0.0
                        for lf in qt.leaves
                            hot = (vals[lf] - th0) / (thmax - th0)
                            hot > 0.0 && (eta[lf] *= 1.0 + hotspot_weight * hot)
                        end
                    end
                    if hotspot_min_level > 0
                        target = max(10.0 * maximum(values(eta)), 1.0)
                        for lf in qt.leaves
                            lf[1] < hotspot_min_level || continue
                            lf in protect && continue
                            zc = (lf[3] + 0.5) * leaf_hy(qt, lf[1])
                            zc >= hotspot_zmin || continue
                            vals[lf] > th0 &&
                                (eta[lf] = max(eta[lf], target))
                        end
                    end
                end
            else
                inv_H = 1.0 / _amr_height_span(g)
                nb = 256
                bins = hotspot_mode === :anomaly ? Vector{Int}(undef, sq.N) : Int[]
                means = Float64[]
                if hotspot_mode === :anomaly
                    sums = zeros(Float64, nb); cnts = zeros(Int, nb)
                    @inbounds for nid in 1:sq.N
                        pt = sq.coords[nid]
                        b = clamp(floor(Int, height(g, pt[1], pt[2]) * inv_H * nb) + 1, 1, nb)
                        bins[nid] = b
                        sums[b] += theta[nid]; cnts[b] += 1
                    end
                    means = [cnts[b] > 0 ? sums[b] / cnts[b] : 0.0 for b in 1:nb]
                end
                vals = Dict{NTuple{3,Int},Float64}()
                for lf in qt.leaves
                    ids = sq.elem[lf]
                    m = -Inf
                    @inbounds for nid in ids
                        v = theta[nid]
                        if hotspot_mode === :anomaly
                            v -= means[bins[nid]]
                        end
                        v > m && (m = v)
                    end
                    vals[lf] = m
                end
                thmax = maximum(values(vals))
                if thmax > 0.0
                    th0 = hotspot_frac * thmax
                    if hotspot_weight > 0.0
                        for lf in qt.leaves
                            hot = (vals[lf] - th0) / (thmax - th0)
                            hot > 0.0 && (eta[lf] *= 1.0 + hotspot_weight * hot)
                        end
                    end
                    if hotspot_min_level > 0
                        target = max(10.0 * maximum(values(eta)), 1.0)
                        for lf in qt.leaves
                            lf[1] < hotspot_min_level || continue
                            lf in protect && continue
                            hc = _amr_center_height(g, qt, lf) * inv_H
                            hc >= hotspot_zmin || continue
                            vals[lf] > th0 &&
                                (eta[lf] = max(eta[lf], target))
                        end
                    end
                end
            end
        end
        # (a')+(b')+(d'): relative coarsening, budget exchange, hysteresis.
        # The exchange has to be able to trade on every pass, so the coarsen
        # fraction is not zeroed after pass 1.  The box branch is the historical
        # call body (no mapped `protect`/strip bodies), so the box path's
        # arithmetic is unchanged; stage-0.5 audit D5 makes `geom` a required
        # keyword and the box branch passes its already-concrete geometry, so no
        # default `CartesianBox` object is constructed.
        if g isa CartesianBox
            n, nc0, _nex = amr_cycle_balanced!(qt, eta;
                        refine_frac=refine_frac, coarsen_frac=coarsen_frac,
                        max_level=max_level, max_leaves=max_leaves,
                        symmetry=symmetry, protect=protect,
                        wall_min_level=wall_min_level, wall_strip=wall_strip,
                        cooldown=cool, hysteresis_cycles=amr_hysteresis,
                        coarsen_gate=amr_coarsen_gate,
                        cap_aware=amr_cap_aware, geom=g)
            refine_wall_to_min!(qt, wall_min_level; strip=wall_strip,
                                symmetry=symmetry, geom=g)
        else
            n, nc0, _nex = amr_cycle_balanced!(qt, eta;
                        refine_frac=refine_frac, coarsen_frac=coarsen_frac,
                        max_level=max_level, max_leaves=max_leaves,
                        symmetry=symmetry, protect=protect,
                        wall_min_level=wall_min_level, wall_strip=wall_strip,
                        cooldown=cool, hysteresis_cycles=amr_hysteresis,
                        coarsen_gate=amr_coarsen_gate,
                        cap_aware=amr_cap_aware, geom=g)
            refine_wall_to_min!(qt, wall_min_level; strip=wall_strip,
                                symmetry=symmetry, geom=g)
        end
        # The wall refinement runs after the cycle's budget exchange and can push
        # the tree over max_leaves.  Re-run the budget pass (no refine / no
        # coarsen fractions) so leaves <= max_leaves is a hard invariant.
        # Hard leaf budget.  The cycle itself does not coarsen a quartet that
        # the Dörfler cut did not select, and 2:1 balancing can still add
        # leaves, so merge the lowest-error complete quartets here (the removed
        # classic budget pass called the fraction cycle with zero fractions,
        # whose guard gave up as soon as the first leaf in indicator order could
        # not be merged).
        #
        # `symmetry=:x`: the repair pass closes a tree that the wall refinement
        # (or a legacy checkpoint) left asymmetric, and the paired merges of the
        # budget pass preserve closure, so the pass ends mirror-symmetric.
        if symmetry === :x
            mirror_close!(qt; max_level=max_level)
            balance!(qt; symmetry=:x)
        end
        # Rebuild `protect_cap` on the post-refinement leaf set so wall rows and
        # any wall-strip leaves up to `wall_min_level` cannot be coarsened below
        # `wall_min_level` by the hard leaf budget (`V6-P1-01`).
        protect_cap = Set{NTuple{3,Int}}()
        if g isa CartesianBox
            for lf in qt.leaves
                if lf[3] == 0 || lf[3] == qt.ny0 * (1 << lf[1]) - 1 ||
                   (wall_min_level > 0 && lf[1] <= wall_min_level &&
                    _amr_in_wall_strip(g, qt, lf, wall_strip))
                    push!(protect_cap, lf)
                end
            end
        else
            for lf in qt.leaves
                if _amr_wall_leaf(g, qt, lf) ||
                   (wall_min_level > 0 && lf[1] <= wall_min_level &&
                    _amr_in_wall_strip(g, qt, lf, wall_strip))
                    push!(protect_cap, lf)
                end
            end
        end
        symmetry === :x && (protect_cap = _mirror_protect(qt, protect_cap))
        eta_cap = copy(eta)
        for lf in qt.leaves
            if !haskey(eta_cap, lf)
                # Inherit deepest ancestor indicator (scaled by 1/4 per level)
                # rather than 0.0 so newly refined leaves are not immediately
                # targeted first by `semquad_enforce_leaf_budget!` (`V6-P1-01`).
                l_cur, ix_cur, iy_cur = lf
                val_inh = 0.0
                scale_inh = 1.0
                while l_cur > 0
                    l_cur -= 1
                    ix_cur >>= 1
                    iy_cur >>= 1
                    scale_inh *= 0.25
                    anc = (l_cur, ix_cur, iy_cur)
                    if haskey(eta, anc)
                        val_inh = eta[anc] * scale_inh
                        break
                    end
                end
                eta_cap[lf] = val_inh
            end
        end
        merged, budget_ok = semquad_enforce_leaf_budget!(
            qt, eta_cap; max_leaves=max_leaves, protect=protect_cap, symmetry=symmetry)
        merged_total += merged
        merged > 0 && @debug "AMR budget: merged $merged quartets -> $(length(qt.leaves)) leaves"
        budget_ok || @warn "leaf budget not reachable: $(length(qt.leaves)) leaves > max_leaves=$max_leaves (all remaining quartets are protected or unbalanced)"
        nr += n
        nc += nc0
        ss2 = make_semstokes(qt, ss.p; geom=ss.su.geom, pressure=_pressure_kind(ss))
        theta = transfer_semquad(sq, theta, ss2.su; mode=transfer_mode,
                                 zero_walls=zero_walls, qt_new=qt)
        theta_prev = transfer_semquad(sq, theta_prev, ss2.su;
                                      mode=transfer_mode, zero_walls=zero_walls,
                                      qt_new=qt)
        if indicator === :velocity || indicator === :both
            # A multi-pass velocity / combined cycle must see the velocity on
            # the tree the previous pass built.  Both components live on the
            # scalar node layout, so they follow the same transfer as theta;
            # `zero_walls=false` because a free-slip wall keeps its tangential
            # velocity (theta's wall value is the Dirichlet data, the
            # velocity's is not).
            ux = transfer_semquad(sq, ux, ss2.su; mode=transfer_mode,
                                  zero_walls=false, qt_new=qt)
            uz = transfer_semquad(sq, uz, ss2.su; mode=transfer_mode,
                                  zero_walls=false, qt_new=qt)
        elseif indicator === :composite && pass < passes
            ux === nothing || (ux = transfer_semquad(sq, ux, ss2.su; mode=transfer_mode,
                                                     zero_walls=false, qt_new=qt))
            uz === nothing || (uz = transfer_semquad(sq, uz, ss2.su; mode=transfer_mode,
                                                     zero_walls=false, qt_new=qt))
            chi_loc === nothing || (chi_loc = transfer_semquad(sq, chi_loc, ss2.su;
                                                               mode=transfer_mode,
                                                               zero_walls=false, qt_new=qt))
            pv_loc === nothing || (pv_loc = transfer_semquad(ss.sp, pv_loc, ss2.sp;
                                                             mode=transfer_mode,
                                                             zero_walls=false, qt_new=qt))
            if comp_loc !== nothing
                comp_loc = comp_loc isa AbstractVector{<:Real} ?
                    transfer_semquad(sq, Vector{Float64}(comp_loc), ss2.su;
                                     mode=transfer_mode, zero_walls=false, qt_new=qt) :
                    [transfer_semquad(sq, Vector{Float64}(c), ss2.su;
                                      mode=transfer_mode, zero_walls=false, qt_new=qt)
                     for c in comp_loc]
            end
            if dg_loc !== nothing
                dg_loc = dg_loc isa AbstractVector ?
                    [transfer_dg_field(f, sq, ss2.su, qt) for f in dg_loc] :
                    transfer_dg_field(dg_loc, sq, ss2.su, qt)
            end
        end
        ss = ss2
        sq = ss2.su
    end
    current_context().last_amr_stats[] = (refined=nr, coarsened=nc, merged=merged_total,
                                          leaves=length(qt.leaves))
    return ss, theta, theta_prev, nr
end
