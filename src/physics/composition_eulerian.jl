# Stage V5: High-Resolution Eulerian Compositional Transport
#
# Provides two complementary Eulerian compositional field solvers that plug into
# the same compositional buoyancy/viscosity/MaterialModel interface as Stage U2
# PIC tracers (enabling direct Eulerian-vs-Lagrangian cross-verification on
# benchmarks such as van Keken et al. 1997):
#
#   1. Locally conservative Discontinuous Galerkin SEM (`DGField`):
#      - Nodal Q_p GLL polynomial per quadtree leaf with exact diagonal GLL
#        mass matrix M_{ij} = w_i w_j detJ(xi_i, xi_j).
#      - Weak conservative volume integral + local Lax-Friedrichs / exact upwind
#        mortar face flux reusing `face_pairs(qt, sq.geom)` across conforming,
#        2:1 non-conforming AMR, curved/mapped, and periodic-seam faces.
#      - 3rd-order Shu-Osher SSP-RK3 explicit time integration with automatic
#        CFL substepping.
#      - Zhang & Shu (2010, JCP 229:3091-3120) cell-mean-preserving bound
#        limiter enforcing strict `[C_min, C_max]` bounds without sacrificing
#        high-order accuracy or local/global mass conservation (< 1e-14).
#      - Exact locally conservative 1->4 prolongation & 4->1 L2 coarsening for
#        AMR (`transfer_dg_field`).
#
#   2. Continuous CG-SEM + Scalar Entropy Viscosity (`solve_semquad_composition_ev`):
#      - Implicit BDF2 / backward-Euler transport on `SemQuad` with generalized
#        Kronbichler et al. (2012) scalar entropy viscosity + optional physical
#        diffusivity `kappa >= 0` on both `CartesianBox` and mapped geometries.

# ---------------------------------------------------------------------------
# 1. DGField type & constructors
# ---------------------------------------------------------------------------

"""
    DGField

Locally conservative Discontinuous Galerkin (`Q_p` GLL nodal) compositional
field living on the leaves of a 2:1-balanced quadtree (`CartesianBox`,
`CurvedBox`, `PolarAnnulus` wedge/periodic ring, or `FreeSurfaceBox`).

`vals` is a `(p+1)^2 x nleaf` matrix whose column `li` holds the GLL nodal
values of leaf `leaves[li]` in the standard `(j-1)*(p+1) + i` order.
"""
mutable struct DGField
    p::Int
    n::Int
    leaves::Vector{NTuple{3,Int}}
    leaf_index::Dict{NTuple{3,Int},Int}
    vals::Matrix{Float64}
    name::String
    bounds::Tuple{Float64,Float64}
end

# Precompute exact 1-D reference mass matrix M1d[a, b] = int_{-1}^1 l_a(xi) l_b(xi) dxi
# and its inverse using Gauss-Legendre quadrature (fd.nq = p + 2 >= p + 1 -> exact!).
function _dg_mass_1d(fd::FEData)
    n = size(fd.phi_v, 1)
    nq = fd.nq
    M1d = zeros(Float64, n, n)
    @inbounds for q in 1:nq
        wq = fd.gl_w[q]
        for b in 1:n
            wb = wq * fd.phi_v[b, q]
            for a in 1:n
                M1d[a, b] += wb * fd.phi_v[a, q]
            end
        end
    end
    return M1d, Matrix{Float64}(inv(Symmetric(M1d)))
end

# Exact (p+1)^2 x (p+1)^2 leaf mass matrix for a mapped geometry using `fd`.
function _dg_mapped_mass_matrix(g::AbstractGeometry, sq::SemQuad,
                                lf::NTuple{3,Int}, fd::FEData)
    n = sq.p + 1
    nv = n * n
    nq = fd.nq
    lm = leaf_metric(g, sq, lf, fd)
    Me = zeros(Float64, nv, nv)
    phi = Vector{Float64}(undef, nv)
    @inbounds for qy in 1:nq, qx in 1:nq
        w = quad_measure(lm, fd, qx, qy)
        for j in 1:n
            py = fd.phi_v[j, qy]
            off = (j - 1) * n
            for i in 1:n
                phi[off + i] = fd.phi_v[i, qx] * py
            end
        end
        for l in 1:nv
            wl = w * phi[l]
            for k in 1:nv
                Me[k, l] += wl * phi[k]
            end
        end
    end
    return Me
end

# Exact per-leaf nodal integral weights `M[k, li] = int_{K_li} phi_k dV` so that
# `sum_k M[k, li] * C[k, li] == int_{K_li} C dV == 1^T M_e C` to machine precision
# on both `CartesianBox` and every curved/mapped geometry.
function _dg_leaf_masses(sq::SemQuad, leaves::Vector{NTuple{3,Int}})
    g = sq.geom
    rule = gll_rule_cached(sq.p)
    n = sq.p + 1
    nv = n * n
    nl = length(leaves)
    M = Matrix{Float64}(undef, nv, nl)
    if g isa CartesianBox
        @inbounds for li in 1:nl
            lf = leaves[li]
            wfac = 0.25 * leaf_hx(sq, lf[1]) * leaf_hy(sq, lf[1])
            for j in 1:n, i in 1:n
                M[(j - 1) * n + i, li] = wfac * rule.weights[i] * rule.weights[j]
            end
        end
    else
        fd = make_fedata(sq.p, max(sq.p - 1, 1))
        nq = fd.nq
        fill!(M, 0.0)
        @inbounds for li in 1:nl
            lf = leaves[li]
            lm = leaf_metric(g, sq, lf, fd)
            for qy in 1:nq, qx in 1:nq
                w = quad_measure(lm, fd, qx, qy)
                for j in 1:n
                    wy = w * fd.phi_v[j, qy]
                    off = (j - 1) * n
                    for i in 1:n
                        M[off + i, li] += wy * fd.phi_v[i, qx]
                    end
                end
            end
        end
    end
    return M
end

"""
    init_dg_field(sq::SemQuad, init_fun::Function; name="C",
                  bounds=(0.0, 1.0), project=false, nq_project=6) -> DGField

Initialize a discontinuous Galerkin [`DGField`](@ref) on `sq`.  With
`project = false` (default), samples `init_fun(x, y)` at every leaf's
`(p+1)^2` physical GLL nodes.  With `project = true`, computes the exact
sub-cell `nq_project x nq_project` Gauss–Legendre `L^2` projection onto each
leaf's `Q_p` GLL basis (followed by Zhang–Shu bound limiting), accurately
capturing sub-cell discontinuous interfaces and exact initial volume fractions.
Works on `CartesianBox` and all mapped geometries (including periodic annulus
rings and `FreeSurfaceBox`).
"""
function init_dg_field(sq::SemQuad, init_fun::Function;
                       name::AbstractString="C",
                       bounds::Tuple{Real,Real}=(0.0, 1.0),
                       project::Bool=false,
                       nq_project::Int=6)
    blo = Float64(bounds[1]); bhi = Float64(bounds[2])
    blo <= bhi || throw(ArgumentError("init_dg_field: bounds[1] ($blo) > bounds[2] ($bhi)"))
    nq_project >= sq.p + 1 ||
        throw(ArgumentError("init_dg_field: nq_project ($nq_project) must be >= sq.p + 1 ($(sq.p + 1))"))
    p = sq.p
    n = p + 1
    nv = n * n
    leaves = copy(sq.leaves)
    nl = length(leaves)
    lidx = Dict{NTuple{3,Int},Int}()
    sizehint!(lidx, nl)
    vals = Matrix{Float64}(undef, nv, nl)
    g = sq.geom
    rule = gll_rule_cached(p)
    if !project
        @inbounds for li in 1:nl
            lf = leaves[li]
            lidx[lf] = li
            for j in 1:n
                eta = rule.nodes[j]
                for i in 1:n
                    xi = rule.nodes[i]
                    x, y = element_map(g, sq, lf, xi, eta)
                    vals[(j - 1) * n + i, li] = Float64(init_fun(x, y))
                end
            end
        end
        return DGField(p, n, leaves, lidx, vals, String(name), (blo, bhi))
    end
    gx, gw = gauss_legendre(nq_project)
    phi_tab = [lagrange_values(rule, gx[q]) for q in 1:nq_project]
    fd = make_fedata(p, max(p - 1, 1))
    _, Minv1d = _dg_mass_1d(fd)
    M = _dg_leaf_masses(sq, leaves)
    rhs_e = Vector{Float64}(undef, nv)
    tmp_m = Matrix{Float64}(undef, n, n)
    @inbounds for li in 1:nl
        lf = leaves[li]
        lidx[lf] = li
        fill!(rhs_e, 0.0)
        if g isa CartesianBox
            wfac = 0.25 * leaf_hx(sq, lf[1]) * leaf_hy(sq, lf[1])
            for qy in 1:nq_project
                eta = gx[qy]
                py = phi_tab[qy]
                wy = gw[qy] * wfac
                for qx in 1:nq_project
                    xi = gx[qx]
                    x, y = element_map(g, sq, lf, xi, eta)
                    w = wy * gw[qx] * Float64(init_fun(x, y))
                    px = phi_tab[qx]
                    for j in 1:n
                        wj = w * py[j]
                        off = (j - 1) * n
                        for i in 1:n
                            rhs_e[off + i] += wj * px[i]
                        end
                    end
                end
            end
            iwfac = 1.0 / wfac
            for j in 1:n, i in 1:n
                s = 0.0
                for a in 1:n
                    s += Minv1d[i, a] * rhs_e[(j - 1) * n + a]
                end
                tmp_m[i, j] = s
            end
            for j in 1:n, i in 1:n
                s = 0.0
                for b in 1:n
                    s += tmp_m[i, b] * Minv1d[j, b]
                end
                vals[(j - 1) * n + i, li] = iwfac * s
            end
        else
            for qy in 1:nq_project
                eta = gx[qy]
                py = phi_tab[qy]
                wy = gw[qy]
                for qx in 1:nq_project
                    xi = gx[qx]
                    x, y = element_map(g, sq, lf, xi, eta)
                    _, detJ = element_jacobian(g, sq, lf, xi, eta)
                    w = detJ * wy * gw[qx] * Float64(init_fun(x, y))
                    px = phi_tab[qx]
                    for j in 1:n
                        wj = w * py[j]
                        off = (j - 1) * n
                        for i in 1:n
                            rhs_e[off + i] += wj * px[i]
                        end
                    end
                end
            end
            Me = _dg_mapped_mass_matrix(g, sq, lf, fd)
            sol = Symmetric(Me) \ rhs_e
            for k in 1:nv
                vals[k, li] = sol[k]
            end
        end
    end
    dg = DGField(p, n, leaves, lidx, vals, String(name), (blo, bhi))
    dg_limit_bounds!(dg, sq; bounds=(blo, bhi), masses=M, conserve_mass=true)
    return dg
end

"""
    dg_mass(dg::DGField, sq::SemQuad) -> Float64

Compute the exact GLL-integrated total mass `int_Omega C dV` of `dg` on `sq`.
"""
function dg_mass(dg::DGField, sq::SemQuad)
    M = _dg_leaf_masses(sq, dg.leaves)
    tot = 0.0
    @inbounds for idx in eachindex(M)
        tot += M[idx] * dg.vals[idx]
    end
    return tot
end

"""
    dg_entrainment(dg::DGField, sq::SemQuad; y_above=0.2) -> Float64

Compute the van Keken et al. (1997) entrainment diagnostic directly on a
[`DGField`](@ref): the fraction of total compositional mass residing above
physical height `y_above` (i.e. `int_{h > y_above} C dV / int_Omega C dV`).
"""
function dg_entrainment(dg::DGField, sq::SemQuad; y_above::Float64=0.2)
    M = _dg_leaf_masses(sq, dg.leaves)
    g = sq.geom
    rule = gll_rule_cached(dg.p)
    n = dg.n
    num = 0.0
    den = 0.0
    @inbounds for li in eachindex(dg.leaves)
        lf = dg.leaves[li]
        for j in 1:n
            eta = rule.nodes[j]
            for i in 1:n
                k = (j - 1) * n + i
                m_val = M[k, li] * dg.vals[k, li]
                den += m_val
                x, y = element_map(g, sq, lf, rule.nodes[i], eta)
                h = g isa CartesianBox ? y : height(g, x, y)
                h > y_above && (num += m_val)
            end
        end
    end
    return abs(den) > 1.0e-30 ? num / den : 0.0
end

"""
    dg_to_semquad(dg::DGField, sq::SemQuad, qt::Quadtree;
                  clamp_bounds=nothing) -> Vector{Float64}

Project a discontinuous [`DGField`](@ref) onto continuous `SemQuad` nodal values
via lumped GLL mass averaging (preserving the global integral `sum_i M_i C_i`
on conforming meshes).  Optional `clamp_bounds = (lo, hi)` clamps the projected
nodal values.
"""
function dg_to_semquad(dg::DGField, sq::SemQuad, qt::Quadtree;
                       clamp_bounds::Union{Nothing,Tuple{Real,Real}}=nothing)
    M = _dg_leaf_masses(sq, dg.leaves)
    num = zeros(Float64, sq.N)
    den = zeros(Float64, sq.N)
    nv = dg.n * dg.n
    @inbounds for li in eachindex(dg.leaves)
        lf = dg.leaves[li]
        ids = sq.elem[lf]
        for k in 1:nv
            gid = ids[k]
            mk = M[k, li]
            num[gid] += mk * dg.vals[k, li]
            den[gid] += mk
        end
    end
    out = Vector{Float64}(undef, sq.N)
    @inbounds for gid in 1:sq.N
        out[gid] = den[gid] > 0.0 ? num[gid] / den[gid] : 0.0
    end
    # Enforce hanging-node conformity so continuous evaluations are smooth.
    cons = semquad_constraints(sq, qt)
    for (slave, (masters, weights)) in cons
        s = 0.0
        @inbounds for j in eachindex(masters)
            s += weights[j] * out[masters[j]]
        end
        out[slave] = s
    end
    if clamp_bounds !== nothing
        lo = Float64(clamp_bounds[1]); hi = Float64(clamp_bounds[2])
        @inbounds for gid in eachindex(out)
            out[gid] = clamp(out[gid], lo, hi)
        end
    end
    return out
end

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

# ---------------------------------------------------------------------------
# 3. Locally conservative DG-SEM RHS + SSP-RK3 time stepper
# ---------------------------------------------------------------------------

# Gather the `n` local GLL node indices (in 1..n^2) on logical face `side`.
@inline function _dg_face_local_idx(n::Int, side::Symbol, q::Int)
    if side === :xminus
        return (q - 1) * n + 1
    elseif side === :xplus
        return (q - 1) * n + n
    elseif side === :yminus
        return q
    else
        return (n - 1) * n + q
    end
end

# Evaluate DG RHS `dC/dt = M_e^{-1} (Vol(C) - Surf(C))` in place into `rhs`
# using exact Gauss-Legendre volume quadrature (fd.nq = p + 2), exact mortar
# upwind face fluxes, and exact per-leaf mass-matrix inversion (`O(h^{p+1})`).
function _dg_rhs!(rhs::Matrix{Float64}, C::Matrix{Float64},
                  dg::DGField, sq::SemQuad, qt::Quadtree,
                  ux::Vector{Float64}, uz::Vector{Float64},
                  Minv1d::Matrix{Float64},
                  Minv_mapped::Union{Nothing,Vector{Matrix{Float64}}},
                  fd::FEData, fps::Vector{FacePair},
                  phi_full::Matrix{Float64},
                  phi_lo::Matrix{Float64},
                  phi_hi::Matrix{Float64},
                  bmask::Vector{UInt8},
                  inflow_fun::Union{Nothing,Function},
                  closed_walls::Bool;
                  nthreads::Int=1)
    fill!(rhs, 0.0)
    g = sq.geom
    n = dg.n
    nv = n * n
    nl = length(dg.leaves)
    nq = fd.nq
    phiv = fd.phi_v
    dphiv = fd.dphi_v
    glw = fd.gl_w
    nt_l = _par_thread_count(nthreads, nl)

    # Pre-warm mapped geometry metric caches before launching parallel regions
    if !(g isa CartesianBox) && nt_l > 1
        table = _geom_cache(g, sq, fd)
        _ensure_leaf_metrics!(table; nthreads=nt_l)
        for side in LOGICAL_SIDES
            _ensure_face_metrics!(table, side, fd.gl_x)
        end
    end

    # --- 1. Volume integral (exact Gauss-Legendre, sum-factorized O(nq^3)) ---
    if g isa CartesianBox
        _par_for_chunks!(nl, nt_l) do _, rng
            Tc = Matrix{Float64}(undef, nq, n)
            Tux = Matrix{Float64}(undef, nq, n)
            Tuz = Matrix{Float64}(undef, nq, n)
            Fxi = Matrix{Float64}(undef, nq, nq)
            Feta = Matrix{Float64}(undef, nq, nq)
            Gxi = Matrix{Float64}(undef, nq, n)
            Geta = Matrix{Float64}(undef, nq, n)
            @inbounds for li in rng
                lf = dg.leaves[li]
                ids = sq.elem[lf]
                hhx = 0.5 * leaf_hx(sq, lf[1])
                hhy = 0.5 * leaf_hy(sq, lf[1])
                for j in 1:n
                    off = (j - 1) * n
                    for qx in 1:nq
                        sc = 0.0; sx = 0.0; sz = 0.0
                        for i in 1:n
                            p_iq = phiv[i, qx]
                            k = off + i
                            gid = ids[k]
                            sc += p_iq * C[k, li]
                            sx += p_iq * ux[gid]
                            sz += p_iq * uz[gid]
                        end
                        Tc[qx, j] = sc
                        Tux[qx, j] = sx
                        Tuz[qx, j] = sz
                    end
                end
                for qy in 1:nq
                    wy = glw[qy]
                    for qx in 1:nq
                        cq = 0.0; uxq = 0.0; uzq = 0.0
                        for j in 1:n
                            p_jq = phiv[j, qy]
                            cq += p_jq * Tc[qx, j]
                            uxq += p_jq * Tux[qx, j]
                            uzq += p_jq * Tuz[qx, j]
                        end
                        wq = glw[qx] * wy * cq
                        Fxi[qx, qy] = hhy * wq * uxq
                        Feta[qx, qy] = hhx * wq * uzq
                    end
                end
                for b in 1:n, qx in 1:nq
                    s1 = 0.0; s2 = 0.0
                    for qy in 1:nq
                        s1 += phiv[b, qy] * Fxi[qx, qy]
                        s2 += dphiv[b, qy] * Feta[qx, qy]
                    end
                    Gxi[qx, b] = s1
                    Geta[qx, b] = s2
                end
                for b in 1:n
                    off = (b - 1) * n
                    for a in 1:n
                        s = 0.0
                        for qx in 1:nq
                            s += dphiv[a, qx] * Gxi[qx, b] + phiv[a, qx] * Geta[qx, b]
                        end
                        rhs[off + a, li] = s
                    end
                end
            end
        end
    else
        _par_for_chunks!(nl, nt_l) do _, rng
            Tc = Matrix{Float64}(undef, nq, n)
            Tux = Matrix{Float64}(undef, nq, n)
            Tuz = Matrix{Float64}(undef, nq, n)
            Fxi = Matrix{Float64}(undef, nq, nq)
            Feta = Matrix{Float64}(undef, nq, nq)
            Gxi = Matrix{Float64}(undef, nq, n)
            Geta = Matrix{Float64}(undef, nq, n)
            @inbounds for li in rng
                lf = dg.leaves[li]
                ids = sq.elem[lf]
                lm = leaf_metric(g, sq, lf, fd)
                for j in 1:n
                    off = (j - 1) * n
                    for qx in 1:nq
                        sc = 0.0; sx = 0.0; sz = 0.0
                        for i in 1:n
                            p_iq = phiv[i, qx]
                            k = off + i
                            gid = ids[k]
                            sc += p_iq * C[k, li]
                            sx += p_iq * ux[gid]
                            sz += p_iq * uz[gid]
                        end
                        Tc[qx, j] = sc
                        Tux[qx, j] = sx
                        Tuz[qx, j] = sz
                    end
                end
                for qy in 1:nq, qx in 1:nq
                    cq = 0.0; uxq = 0.0; uzq = 0.0
                    for j in 1:n
                        p_jq = phiv[j, qy]
                        cq += p_jq * Tc[qx, j]
                        uxq += p_jq * Tux[qx, j]
                        uzq += p_jq * Tuz[qx, j]
                    end
                    w = quad_measure(lm, fd, qx, qy)
                    kq = (qy - 1) * nq + qx
                    fx = uxq * cq
                    fz = uzq * cq
                    Fxi[qx, qy] = w * (lm.jinv[1][kq] * fx + lm.jinv[3][kq] * fz)
                    Feta[qx, qy] = w * (lm.jinv[2][kq] * fx + lm.jinv[4][kq] * fz)
                end
                for b in 1:n, qx in 1:nq
                    s1 = 0.0; s2 = 0.0
                    for qy in 1:nq
                        s1 += phiv[b, qy] * Fxi[qx, qy]
                        s2 += dphiv[b, qy] * Feta[qx, qy]
                    end
                    Gxi[qx, b] = s1
                    Geta[qx, b] = s2
                end
                for b in 1:n
                    off = (b - 1) * n
                    for a in 1:n
                        s = 0.0
                        for qx in 1:nq
                            s += dphiv[a, qx] * Gxi[qx, b] + phiv[a, qx] * Geta[qx, b]
                        end
                        rhs[off + a, li] = s
                    end
                end
            end
        end
    end

    # --- 2. Interior mortar face fluxes (reusing `face_pairs(qt, g)`) -------
    lidx = dg.leaf_index
    nfp = length(fps)
    nt_f = _par_thread_count(nthreads, nfp)
    if nt_f <= 1
        edgeL = Vector{Int}(undef, n)
        edgeR = Vector{Int}(undef, n)
        @inbounds for fp in fps
            lfL = fp.leafL
            lfR = fp.leafR
            sideL = fp.dir
            sideR = _flip_dir(sideL)
            iL = lidx[lfL]
            iR = lidx[lfR]
            sh = lfR[1] - lfL[1]
            phiL = if sh == 0
                phi_full
            else
                half = (sideL === :xplus || sideL === :xminus) ? (lfR[3] & 1) : (lfR[2] & 1)
                half == 0 ? phi_lo : phi_hi
            end
            for k in 1:n
                edgeL[k] = _dg_face_local_idx(n, sideL, k)
                edgeR[k] = _dg_face_local_idx(n, sideR, k)
            end
            idsR = sq.elem[lfR]
            fmR = face_metric(g, sq, lfR, sideR, fd)
            for q in 1:nq
                wt = face_weight(fmR, fd, q)
                nxR, nyR = face_normal(fmR, q)
                nxL = -nxR
                nyL = -nyR
                cL = 0.0
                cR = 0.0
                vx = 0.0
                vz = 0.0
                for k in 1:n
                    pr = phi_full[k, q]
                    pl = phiL[k, q]
                    cL += pl * C[edgeL[k], iL]
                    cR += pr * C[edgeR[k], iR]
                    gidR = idsR[edgeR[k]]
                    vx += pr * ux[gidR]
                    vz += pr * uz[gidR]
                end
                un = vx * nxL + vz * nyL
                fn = un >= 0.0 ? (un * cL) : (un * cR)
                wfn = wt * fn
                for k in 1:n
                    rhs[edgeL[k], iL] -= wfn * phiL[k, q]
                    rhs[edgeR[k], iR] += wfn * phi_full[k, q]
                end
            end
        end
    else
        # Parallel per-face flux evaluation + serial face-order scatter (bitwise == nt=1!)
        wfn_all = Matrix{Float64}(undef, nq, nfp)
        _par_for_chunks!(nfp, nt_f) do _, rng
            edgeL_b = Vector{Int}(undef, n)
            edgeR_b = Vector{Int}(undef, n)
            @inbounds for f in rng
                fp = fps[f]
                lfL = fp.leafL; lfR = fp.leafR
                sideL = fp.dir; sideR = _flip_dir(sideL)
                iL = lidx[lfL]; iR = lidx[lfR]
                sh = lfR[1] - lfL[1]
                phiL = sh == 0 ? phi_full :
                       (((sideL === :xplus || sideL === :xminus) ? (lfR[3] & 1) : (lfR[2] & 1)) == 0 ?
                        phi_lo : phi_hi)
                for k in 1:n
                    edgeL_b[k] = _dg_face_local_idx(n, sideL, k)
                    edgeR_b[k] = _dg_face_local_idx(n, sideR, k)
                end
                idsR = sq.elem[lfR]
                fmR = face_metric(g, sq, lfR, sideR, fd)
                for q in 1:nq
                    wt = face_weight(fmR, fd, q)
                    nxR, nyR = face_normal(fmR, q)
                    nxL = -nxR; nyL = -nyR
                    cL = 0.0; cR = 0.0; vx = 0.0; vz = 0.0
                    for k in 1:n
                        pr = phi_full[k, q]; pl = phiL[k, q]
                        cL += pl * C[edgeL_b[k], iL]
                        cR += pr * C[edgeR_b[k], iR]
                        gidR = idsR[edgeR_b[k]]
                        vx += pr * ux[gidR]
                        vz += pr * uz[gidR]
                    end
                    un = vx * nxL + vz * nyL
                    fn = un >= 0.0 ? (un * cL) : (un * cR)
                    wfn_all[q, f] = wt * fn
                end
            end
        end
        edgeL = Vector{Int}(undef, n)
        edgeR = Vector{Int}(undef, n)
        @inbounds for f in 1:nfp
            fp = fps[f]
            lfL = fp.leafL; lfR = fp.leafR
            sideL = fp.dir; sideR = _flip_dir(sideL)
            iL = lidx[lfL]; iR = lidx[lfR]
            sh = lfR[1] - lfL[1]
            phiL = sh == 0 ? phi_full :
                   (((sideL === :xplus || sideL === :xminus) ? (lfR[3] & 1) : (lfR[2] & 1)) == 0 ?
                    phi_lo : phi_hi)
            for k in 1:n
                edgeL[k] = _dg_face_local_idx(n, sideL, k)
                edgeR[k] = _dg_face_local_idx(n, sideR, k)
            end
            for q in 1:nq
                wfn = wfn_all[q, f]
                for k in 1:n
                    rhs[edgeL[k], iL] -= wfn * phiL[k, q]
                    rhs[edgeR[k], iR] += wfn * phi_full[k, q]
                end
            end
        end
    end

    # --- 3. Domain boundary faces (open outflow/inflow; zero on closed walls)
    if !closed_walls
        edgeL = Vector{Int}(undef, n)
        @inbounds for li in 1:nl
            b = 4 * (li - 1)
            (bmask[b + 1] | bmask[b + 2] | bmask[b + 3] | bmask[b + 4]) != 0x00 ||
                continue
            lf = dg.leaves[li]
            ids = sq.elem[lf]
            for (s_i, side) in enumerate(LOGICAL_SIDES)
                bmask[b + s_i] != 0x00 || continue
                for k in 1:n
                    edgeL[k] = _dg_face_local_idx(n, side, k)
                end
                fm = face_metric(g, sq, lf, side, fd)
                for q in 1:nq
                    wt = face_weight(fm, fd, q)
                    nx, ny = face_normal(fm, q)
                    cL = 0.0; vx = 0.0; vz = 0.0
                    for k in 1:n
                        pk = phi_full[k, q]
                        ek = edgeL[k]
                        cL += pk * C[ek, li]
                        gid = ids[ek]
                        vx += pk * ux[gid]
                        vz += pk * uz[gid]
                    end
                    un = vx * nx + vz * ny
                    abs(un) <= 1.0e-15 && continue
                    c_ext = (un < 0.0 && inflow_fun !== nothing) ?
                            Float64(inflow_fun(face_point(g, sq, lf, side, fd, q)...)) : cL
                    fn = un >= 0.0 ? (un * cL) : (un * c_ext)
                    wfn = wt * fn
                    for k in 1:n
                        rhs[edgeL[k], li] -= wfn * phi_full[k, q]
                    end
                end
            end
        end
    end

    # --- 4. Apply exact per-leaf mass-matrix inverse M_e^{-1} ---------------
    if g isa CartesianBox
        _par_for_chunks!(nl, nt_l) do _, rng
            tmp_m = Matrix{Float64}(undef, n, n)
            @inbounds for li in rng
                lf = dg.leaves[li]
                iwfac = 4.0 / (leaf_hx(sq, lf[1]) * leaf_hy(sq, lf[1]))
                for j in 1:n, i in 1:n
                    s = 0.0
                    for a in 1:n
                        s += Minv1d[i, a] * rhs[(j - 1) * n + a, li]
                    end
                    tmp_m[i, j] = s
                end
                for j in 1:n, i in 1:n
                    s = 0.0
                    for b in 1:n
                        s += tmp_m[i, b] * Minv1d[j, b]
                    end
                    rhs[(j - 1) * n + i, li] = iwfac * s
                end
            end
        end
    else
        Minv_list = Minv_mapped::Vector{Matrix{Float64}}
        _par_for_chunks!(nl, nt_l) do _, rng
            tmp_v = Vector{Float64}(undef, nv)
            @inbounds for li in rng
                Minv_e = Minv_list[li]
                for k in 1:nv
                    s = 0.0
                    for l in 1:nv
                        s += Minv_e[k, l] * rhs[l, li]
                    end
                    tmp_v[k] = s
                end
                for k in 1:nv
                    rhs[k, li] = tmp_v[k]
                end
            end
        end
    end
    return rhs
end

"""
    advance_dg_field!(dg::DGField, sq::SemQuad, qt::Quadtree,
                      ux::Vector{Float64}, uz::Vector{Float64}, dt::Float64;
                      cfl=0.5, limit=true, bounds=dg.bounds,
                      inflow_fun=nothing,
                      closed_walls=(inflow_fun === nothing)) -> DGField

Advance the discontinuous Galerkin compositional field `dg` in place over time
step `dt` using 3rd-order Shu–Osher SSP-RK3 with automatic CFL substepping
(`dt_sub <= cfl * h_min / ((2p + 1) * u_max)`), locally conservative Lax–Friedrichs
upwind mortar fluxes across conforming, 2:1 non-conforming AMR, curved, and
periodic-seam faces, and optional Zhang–Shu (2010) cell-mean-preserving bound
limiting (`limit = true`).

`closed_walls = true` (default when `inflow_fun === nothing`) enforces exact
zero normal compositional flux across impenetrable domain boundaries (avoiding
spurious `O(h^{p+1})` leakage on curved boundaries such as `PolarAnnulus` CMB/
surface walls); set `closed_walls = false` (or pass `inflow_fun`) for open-
boundary inflow/outflow domains.
"""
function advance_dg_field!(dg::DGField, sq::SemQuad, qt::Quadtree,
                           ux::Vector{Float64}, uz::Vector{Float64},
                           dt::Float64;
                           cfl::Float64=0.5,
                           limit::Bool=true,
                           bounds::Tuple{Real,Real}=dg.bounds,
                           inflow_fun::Union{Nothing,Function}=nothing,
                           closed_walls::Bool=(inflow_fun === nothing),
                           nthreads::Int=1)
    isfinite(dt) && dt >= 0.0 ||
        throw(ArgumentError("advance_dg_field!: dt must be finite and >= 0 (got $dt)"))
    isfinite(cfl) && cfl > 0.0 ||
        throw(ArgumentError("advance_dg_field!: cfl must be positive (got $cfl)"))
    length(ux) == sq.N && length(uz) == sq.N ||
        throw(ArgumentError("advance_dg_field!: velocity lengths ($(length(ux)), $(length(uz))) != sq.N ($(sq.N))"))
    dt == 0.0 && return dg

    # Determine safe explicit DG substep count from local h_min and max |u|.
    umax = 0.0
    @inbounds for i in eachindex(ux)
        u = hypot(ux[i], uz[i])
        u > umax && (umax = u)
    end
    umax == 0.0 && return dg
    hmin = sq.geom isa CartesianBox ?
           minimum(min(leaf_hx(qt, lf[1]), leaf_hy(qt, lf[1])) for lf in qt.leaves) :
           minimum_leaf_size(sq.geom, qt)
    dt_crit = cfl * hmin / ((2 * dg.p + 1) * umax)
    nsub = max(1, ceil(Int, dt / dt_crit))
    dts = dt / nsub

    # Precompute static per-step DG operators & mortar basis tables.
    p = dg.p
    n = dg.n
    rule = gll_rule_cached(p)
    fd = make_fedata(p, max(p - 1, 1))
    _, Minv1d = _dg_mass_1d(fd)
    Minv_mapped = sq.geom isa CartesianBox ? nothing :
                  Matrix{Float64}[Matrix{Float64}(inv(Symmetric(_dg_mapped_mass_matrix(sq.geom, sq, lf, fd))))
                                  for lf in dg.leaves]
    M = _dg_leaf_masses(sq, dg.leaves)
    nq = fd.nq
    phi_full = copy(fd.phi_v)
    phi_lo = Matrix{Float64}(undef, n, nq)
    phi_hi = Matrix{Float64}(undef, n, nq)
    @inbounds for q in 1:nq
        s_lo = 0.5 * fd.gl_x[q] - 0.5
        s_hi = 0.5 * fd.gl_x[q] + 0.5
        llo = lagrange_values(rule, s_lo)
        lhi = lagrange_values(rule, s_hi)
        for k in 1:n
            phi_lo[k, q] = llo[k]
            phi_hi[k, q] = lhi[k]
        end
    end
    fps = face_pairs(qt, sq.geom)
    bmask = _semquad_boundary_face_mask(qt, sq)

    U0 = dg.vals
    U1 = similar(U0)
    U2 = similar(U0)
    rhs = similar(U0)

    for _ in 1:nsub
        # Stage 1: U1 = U0 + dts * R(U0)
        _dg_rhs!(rhs, U0, dg, sq, qt, ux, uz, Minv1d, Minv_mapped, fd, fps,
                 phi_full, phi_lo, phi_hi, bmask, inflow_fun, closed_walls;
                 nthreads=nthreads)
        @. U1 = U0 + dts * rhs
        if limit
            dg.vals = U1
            dg_limit_bounds!(dg, sq; bounds=bounds, masses=M)
        end

        # Stage 2: U2 = 3/4 U0 + 1/4 (U1 + dts * R(U1))
        _dg_rhs!(rhs, U1, dg, sq, qt, ux, uz, Minv1d, Minv_mapped, fd, fps,
                 phi_full, phi_lo, phi_hi, bmask, inflow_fun, closed_walls;
                 nthreads=nthreads)
        @. U2 = 0.75 * U0 + 0.25 * (U1 + dts * rhs)
        if limit
            dg.vals = U2
            dg_limit_bounds!(dg, sq; bounds=bounds, masses=M)
        end

        # Stage 3: U0 = 1/3 U0 + 2/3 (U2 + dts * R(U2))
        _dg_rhs!(rhs, U2, dg, sq, qt, ux, uz, Minv1d, Minv_mapped, fd, fps,
                 phi_full, phi_lo, phi_hi, bmask, inflow_fun, closed_walls;
                 nthreads=nthreads)
        @. U0 = (1.0 / 3.0) * U0 + (2.0 / 3.0) * (U2 + dts * rhs)
        dg.vals = U0
        if limit
            dg_limit_bounds!(dg, sq; bounds=bounds, masses=M)
        end
    end
    return dg
end

# ---------------------------------------------------------------------------
# 4. Exact Locally Conservative AMR Transfer for DGField (1->4 & 4->1)
# ---------------------------------------------------------------------------

# Evaluate a leaf's Q_p GLL polynomial at reference point `(xi, eta) in [-1, 1]^2`.
@inline function _dg_eval_leaf(vals::Matrix{Float64}, li::Int,
                               rule::GLLRule, n::Int,
                               xi::Float64, eta::Float64)
    lx = lagrange_values(rule, clamp(xi, -1.0, 1.0))
    ly = lagrange_values(rule, clamp(eta, -1.0, 1.0))
    s = 0.0
    @inbounds for j in 1:n
        wj = ly[j]
        off = (j - 1) * n
        for i in 1:n
            s += lx[i] * wj * vals[off + i, li]
        end
    end
    return s
end

"""
    transfer_dg_field(dg_old::DGField, sq_old::SemQuad, sq_new::SemQuad,
                      qt_new::Quadtree; limit=true) -> DGField

Transfer a [`DGField`](@ref) from `(sq_old)` to an adapted mesh `(sq_new, qt_new)`
with **exact local and global mass conservation** and exact `Q_p` polynomial
reproduction:
- unchanged leaves are copied bit-for-bit;
- 1->4 refined children receive exact polynomial restriction of their parent;
- 4->1 coarsened parents receive exact `L^2` mass-conserving projection from
  their four children (`M_coarse^{-1} sum_c P_c^T M_c C_c`), satisfying both
  exact mass conservation (`< 1e-14`) and exact polynomial round-trip (`R P = I`);
- multi-level differences fall back to quadrature evaluation from `dg_old`.
Optional Zhang–Shu bound limiting (`limit = true`) preserves cell means while
enforcing `dg_old.bounds`.
"""
function transfer_dg_field(dg_old::DGField, sq_old::SemQuad,
                           sq_new::SemQuad, qt_new::Quadtree;
                           limit::Bool=true)
    p = dg_old.p
    sq_new.p == p ||
        throw(ArgumentError("transfer_dg_field: degree mismatch ($(dg_old.p) vs $(sq_new.p))"))
    n = p + 1
    nv = n * n
    rule = gll_rule_cached(p)
    fd = make_fedata(p, max(p - 1, 1))
    M1d, Minv1d = _dg_mass_1d(fd)
    leaves_new = copy(sq_new.leaves)
    nl_new = length(leaves_new)
    lidx_new = Dict{NTuple{3,Int},Int}()
    sizehint!(lidx_new, nl_new)
    vals_new = Matrix{Float64}(undef, nv, nl_new)
    old_map = dg_old.leaf_index
    old_set = Set(dg_old.leaves)
    M_new = _dg_leaf_masses(sq_new, leaves_new)
    is_box = sq_new.geom isa CartesianBox && sq_old.geom isa CartesianBox

    # Precompute 1-D child-to-parent GLL interpolation tables P_lo, P_hi:
    # P_lo[i_parent, i_child] = l_{i_parent}(0.5*xi_{i_child} - 0.5).
    # Exact 1-D L^2 restriction matrices R_lo, R_hi satisfy BOTH
    #   R_lo * P_lo' + R_hi * P_hi' == I  (exact polynomial round-trip)
    #   w_P' * (R_lo u_lo + R_hi u_hi) == 0.5*w_P'*u_lo + 0.5*w_P'*u_hi (exact mass).
    P_lo = Matrix{Float64}(undef, n, n)
    P_hi = Matrix{Float64}(undef, n, n)
    @inbounds for ic in 1:n
        llo = lagrange_values(rule, 0.5 * rule.nodes[ic] - 0.5)
        lhi = lagrange_values(rule, 0.5 * rule.nodes[ic] + 0.5)
        for ip in 1:n
            P_lo[ip, ic] = llo[ip]
            P_hi[ip, ic] = lhi[ip]
        end
    end
    R_lo = Minv1d * (P_lo * (0.5 * M1d))
    R_hi = Minv1d * (P_hi * (0.5 * M1d))

    @inbounds for li in 1:nl_new
        lf = leaves_new[li]
        lidx_new[lf] = li
        if haskey(old_map, lf)
            # Case 1: unchanged leaf -> bit-identical copy.
            oi = old_map[lf]
            for k in 1:nv
                vals_new[k, li] = dg_old.vals[k, oi]
            end
            continue
        end
        l, ix, iy = lf
        # Case 2: 1->4 refined child whose parent exists in dg_old.
        if l > 0
            par = (l - 1, ix >> 1, iy >> 1)
            if haskey(old_map, par)
                oi = old_map[par]
                Px = (ix & 1) == 0 ? P_lo : P_hi
                Py = (iy & 1) == 0 ? P_lo : P_hi
                for jc in 1:n, ic in 1:n
                    s = 0.0
                    for jp in 1:n
                        wy = Py[jp, jc]
                        off = (jp - 1) * n
                        for ip in 1:n
                            s += Px[ip, ic] * wy * dg_old.vals[off + ip, oi]
                        end
                    end
                    vals_new[(jc - 1) * n + ic, li] = s
                end
                continue
            end
        end
        # Case 3: 4->1 coarsened parent whose 4 children exist in dg_old.
        c00 = (l + 1, 2 * ix,     2 * iy)
        c10 = (l + 1, 2 * ix + 1, 2 * iy)
        c01 = (l + 1, 2 * ix,     2 * iy + 1)
        c11 = (l + 1, 2 * ix + 1, 2 * iy + 1)
        if haskey(old_map, c00) && haskey(old_map, c10) &&
           haskey(old_map, c01) && haskey(old_map, c11)
            if is_box
                for k in 1:nv
                    vals_new[k, li] = 0.0
                end
                for (ch, hx_bit, hy_bit) in ((c00, 0, 0), (c10, 1, 0),
                                             (c01, 0, 1), (c11, 1, 1))
                    oi = old_map[ch]
                    Rx = hx_bit == 0 ? R_lo : R_hi
                    Ry = hy_bit == 0 ? R_lo : R_hi
                    for jp in 1:n
                        offp = (jp - 1) * n
                        for ip in 1:n
                            s = 0.0
                            for jc in 1:n
                                wy = Ry[jp, jc]
                                offc = (jc - 1) * n
                                for ic in 1:n
                                    s += Rx[ip, ic] * wy * dg_old.vals[offc + ic, oi]
                                end
                            end
                            vals_new[offp + ip, li] += s
                        end
                    end
                end
            else
                # Mapped geometry: exact child-sum Gram system G = sum_c P_c M_c P_c^T,
                # preserving BOTH exact mass and exact polynomial reproduction!
                G = zeros(Float64, nv, nv)
                b_vec = zeros(Float64, nv)
                P2 = Matrix{Float64}(undef, nv, nv)
                for (ch, hx_bit, hy_bit) in ((c00, 0, 0), (c10, 1, 0),
                                             (c01, 0, 1), (c11, 1, 1))
                    oi = old_map[ch]
                    Px = hx_bit == 0 ? P_lo : P_hi
                    Py = hy_bit == 0 ? P_lo : P_hi
                    for jc in 1:n, ic in 1:n
                        kc = (jc - 1) * n + ic
                        for jp in 1:n, ip in 1:n
                            kp = (jp - 1) * n + ip
                            P2[kp, kc] = Px[ip, ic] * Py[jp, jc]
                        end
                    end
                    Mc = _dg_mapped_mass_matrix(sq_old.geom, sq_old, ch, fd)
                    PM = P2 * Mc
                    G .+= PM * P2'
                    b_vec .+= PM * view(dg_old.vals, :, oi)
                end
                sol = Symmetric(G) \ b_vec
                for k in 1:nv
                    vals_new[k, li] = sol[k]
                end
            end
            continue
        end
        # Case 4: multi-level fallback -> evaluate old polynomial at each new GLL node.
        for j in 1:n
            eta = rule.nodes[j]
            for i in 1:n
                xi = rule.nodes[i]
                S, T = global_logical(sq_new, lf, xi, eta)
                lf_o = locate_leaf_logical(sq_old, S, T, old_set)
                xi_o, eta_o = leaf_ref(sq_old, lf_o, S, T)
                vals_new[(j - 1) * n + i, li] = _dg_eval_leaf(
                    dg_old.vals, old_map[lf_o], rule, n, xi_o, eta_o)
            end
        end
    end

    dg_new = DGField(p, n, leaves_new, lidx_new, vals_new,
                     dg_old.name, dg_old.bounds)
    if limit
        dg_limit_bounds!(dg_new, sq_new; bounds=dg_old.bounds, masses=M_new)
    end
    return dg_new
end

# ---------------------------------------------------------------------------
# 5. Continuous CG-SEM + Generalized Scalar Entropy Viscosity (CG-EV)
# ---------------------------------------------------------------------------

# Compute elementwise Kronbichler et al. (2012) scalar Entropy Viscosity for a
# passive/compositional scalar field C (entropy E(C) = (C - C_avg)^2).
function _comp_ev_field(sq::SemQuad, C_n::Vector{Float64},
                        C_nm1::Vector{Float64},
                        ux::Vector{Float64}, uz::Vector{Float64},
                        dt_prev::Float64, ev::Float64, ev_cmax::Float64,
                        kappa::Float64, firststep::Bool)
    nl = length(sq.leaves)
    nu_ev = zeros(Float64, nl)
    (ev <= 0.0 && ev_cmax <= 0.0) && return nu_ev
    cmin = minimum(C_n); cmax = maximum(C_n)
    cavg = 0.5 * (cmin + cmax)
    cvar = max((cmax - cavg)^2, 1.0e-30)
    g = sq.geom
    n = sq.p + 1
    fd = make_fedata(sq.p, sq.p)
    rule = gll_rule_cached(sq.p)
    d2tab = [lagrange_d2(rule, fd.gl_x[k])[3] for k in 1:fd.nq]

    @inbounds for li in 1:nl
        lf = sq.leaves[li]
        ids = sq.elem[lf]
        lm = leaf_metric(g, sq, lf, fd)
        mc = map_curvature(g, sq, lf, fd)
        umax = 0.0
        rmax = 0.0
        area = 0.0
        for qy in 1:fd.nq, qx in 1:fd.nq
            w = quad_measure(lm, fd, qx, qy)
            area += w
            uxq = 0.0; uzq = 0.0
            cn = 0.0; cp = 0.0
            gx_n = 0.0; gz_n = 0.0
            lap_n = 0.0
            for j in 1:n, i in 1:n
                k = (j - 1) * n + i
                gid = ids[k]
                b = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                gx, gz = basis_grad(lm, fd, qx, qy, i, j)
                uxq += ux[gid] * b
                uzq += uz[gid] * b
                cn += C_n[gid] * b
                cp += C_nm1[gid] * b
                gx_n += C_n[gid] * gx
                gz_n += C_n[gid] * gz
                if kappa > 0.0
                    lp = lap_phi(mc, fd, d2tab, qx, qy, i, j)
                    lap_n += C_n[gid] * lp
                end
            end
            umax = max(umax, hypot(uxq, uzq))
            if !firststep && dt_prev > 0.0
                dCdt = (cn - cp) / dt_prev
                res = abs(dCdt + uxq * gx_n + uzq * gz_n - kappa * lap_n)
                ent_res = 2.0 * abs(cn - cavg) * res
                rmax = max(rmax, ent_res)
            end
        end
        he = sqrt(2.0 * area)
        nu_max = ev_cmax * umax * he
        if firststep || ev <= 0.0
            nu_ev[li] = nu_max
        else
            nu_e = ev * (he * he) * rmax / cvar
            nu_ev[li] = min(nu_max, nu_e)
        end
    end
    return nu_ev
end

"""
    solve_semquad_composition_ev(sq, qt, C_n, C_nm1, ux, uz, dt, dt_prev,
                                 firststep; ev=0.5, ev_cmax=0.052, kappa=0.0,
                                 advection=:galerkin, clamp_bounds=(0.0, 1.0),
                                 ux_mesh=nothing, uz_mesh=nothing) -> Vector{Float64}

Advance a continuous `SemQuad` compositional field `C` over one implicit BDF2
(or backward-Euler when `firststep = true`) step solving

    dC/dt + (u - u_mesh) . grad(C) = div((kappa + nu_EV(C)) grad(C))

with homogeneous Neumann (insulating) boundary conditions, generalized
Kronbichler et al. (2012) scalar entropy viscosity `nu_EV(C)`, and optional
physical diffusivity `kappa >= 0` on both `CartesianBox` and mapped geometries.
"""
function solve_semquad_composition_ev(sq::SemQuad, qt::Quadtree,
                                      C_n::Vector{Float64},
                                      C_nm1::Vector{Float64},
                                      ux::Vector{Float64},
                                      uz::Vector{Float64},
                                      dt::Float64, dt_prev::Float64,
                                      firststep::Bool;
                                      ev::Float64=0.5,
                                      ev_cmax::Float64=0.052,
                                      kappa::Float64=0.0,
                                      advection::Symbol=:galerkin,
                                      clamp_bounds::Union{Nothing,Tuple{Real,Real}}=(0.0, 1.0),
                                      ux_mesh::Union{Nothing,Vector{Float64}}=nothing,
                                      uz_mesh::Union{Nothing,Vector{Float64}}=nothing)
    advection in (:galerkin, :skew, :conservative) ||
        throw(ArgumentError("advection must be :galerkin, :skew, or :conservative (got :$advection)"))
    isfinite(dt) && dt > 0.0 ||
        throw(ArgumentError("dt must be finite and > 0 (got $dt)"))
    isfinite(kappa) && kappa >= 0.0 ||
        throw(ArgumentError("kappa must be finite and >= 0 (got $kappa)"))
    ux_eff = ux_mesh === nothing ? ux : (ux .- ux_mesh)
    uz_eff = uz_mesh === nothing ? uz : (uz .- uz_mesh)
    nu_ev = _comp_ev_field(sq, C_n, C_nm1, ux_eff, uz_eff, dt_prev, ev, ev_cmax,
                           kappa, firststep)

    g = sq.geom
    N = sq.N
    n = sq.p + 1
    nv = n * n
    fd = make_fedata(sq.p, max(sq.p - 1, 1))
    IM = Int[]; JM = Int[]; VM = Float64[]
    IK = Int[]; JK = Int[]; VK = Float64[]
    IC = Int[]; JC = Int[]; VC = Float64[]
    phi = Vector{Float64}(undef, nv)
    gx = Vector{Float64}(undef, nv)
    gz = Vector{Float64}(undef, nv)
    Me = zeros(Float64, nv, nv)
    Ke = zeros(Float64, nv, nv)
    Ce = zeros(Float64, nv, nv)

    @inbounds for (li, lf) in enumerate(sq.leaves)
        ids = sq.elem[lf]
        lm = leaf_metric(g, sq, lf, fd)
        k_eff = kappa + nu_ev[li]
        for qy in 1:fd.nq, qx in 1:fd.nq
            w = quad_measure(lm, fd, qx, qy)
            uxq = 0.0; uzq = 0.0
            for j in 1:n, i in 1:n
                k = (j - 1) * n + i
                phi[k] = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                gx[k], gz[k] = basis_grad(lm, fd, qx, qy, i, j)
                gid = ids[k]
                uxq += ux_eff[gid] * phi[k]
                uzq += uz_eff[gid] * phi[k]
            end
            cK = w * k_eff
            for l in 1:nv
                pl = phi[l]
                xl = gx[l]; zl = gz[l]
                cx = uxq * xl + uzq * zl
                for k in 1:nv
                    pk = phi[k]
                    Me[k, l] += w * pk * pl
                    Ke[k, l] += cK * (gx[k] * xl + gz[k] * zl)
                    Ce[k, l] += w * pk * cx
                end
            end
        end
        for l in 1:nv, k in 1:nv
            vm = Me[k, l]
            vm != 0.0 && (push!(IM, ids[k]); push!(JM, ids[l]); push!(VM, vm))
            vk = Ke[k, l]
            vk != 0.0 && (push!(IK, ids[k]); push!(JK, ids[l]); push!(VK, vk))
            vc = Ce[k, l]
            vc != 0.0 && (push!(IC, ids[k]); push!(JC, ids[l]); push!(VC, vc))
        end
        fill!(Me, 0.0); fill!(Ke, 0.0); fill!(Ce, 0.0)
    end

    M = sparse(IM, JM, VM, N, N)
    K = sparse(IK, JK, VK, N, N)
    Cmat = sparse(IC, JC, VC, N, N)
    if advection === :skew
        Cmat = 0.5 * (Cmat - Cmat')
    elseif advection === :conservative
        Cmat = -Cmat'
    end

    cons = semquad_constraints(sq, qt)
    u0, Cfree, _ = _affine_constraint(N, cons, Dict{Int,Float64}())
    if firststep
        A = (1.0 / dt) * M + K + Cmat
        rhs = (1.0 / dt) * (M * C_n)
    else
        w = dt / dt_prev
        a = (2.0 * w + 1.0) / (1.0 + w)
        b = 1.0 + w
        c = w * w / (1.0 + w)
        A = (a / dt) * M + K + Cmat
        rhs = (b / dt) * (M * C_n) - (c / dt) * (M * C_nm1)
    end
    Ar = Cfree' * A * Cfree
    br = Cfree' * (rhs - A * u0)
    C_new = u0 + Cfree * (Ar \ br)
    if clamp_bounds !== nothing
        lo = Float64(clamp_bounds[1]); hi = Float64(clamp_bounds[2])
        @inbounds for i in eachindex(C_new)
            C_new[i] = clamp(C_new[i], lo, hi)
        end
    end
    return C_new
end
