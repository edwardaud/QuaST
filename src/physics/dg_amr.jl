# ---------------------------------------------------------------------------
# 4. Exact Locally Conservative AMR Transfer for DGField (1->4 & 4->1)
# ---------------------------------------------------------------------------

# Recursive exact L^2 coarsening on CartesianBox across arbitrary level jumps
# (`16 -> 1`, `64 -> 1`, or mixed-depth subtrees).  Returns `(found::Bool, vals::Vector{Float64})`.
function _dg_coarsen_subtree_box(lf::NTuple{3,Int}, dg_old::DGField,
                                 old_map::Dict{NTuple{3,Int},Int},
                                 max_old_l::Int, R_lo::Matrix{Float64},
                                 R_hi::Matrix{Float64}, n::Int)
    oi = get(old_map, lf, 0)
    if oi != 0
        return true, vec(dg_old.vals[:, oi])
    end
    l, ix, iy = lf
    l >= max_old_l && return false, Float64[]
    out = zeros(Float64, n * n)
    for (hx_bit, hy_bit) in ((0, 0), (1, 0), (0, 1), (1, 1))
        ch = (l + 1, 2 * ix + hx_bit, 2 * iy + hy_bit)
        ok, cvals = _dg_coarsen_subtree_box(ch, dg_old, old_map, max_old_l,
                                            R_lo, R_hi, n)
        ok || return false, Float64[]
        Rx = hx_bit == 0 ? R_lo : R_hi
        Ry = hy_bit == 0 ? R_lo : R_hi
        @inbounds for jp in 1:n
            offp = (jp - 1) * n
            for ip in 1:n
                s = 0.0
                for jc in 1:n
                    wy = Ry[jp, jc]
                    offc = (jc - 1) * n
                    for ic in 1:n
                        s += Rx[ip, ic] * wy * cvals[offc + ic]
                    end
                end
                out[offp + ip] += s
            end
        end
    end
    return true, out
end

# Recursive exact child-sum Gram accumulation on mapped or ALA-weighted leaves
# across arbitrary coarsening depth (`P_path` maps coarse ancestor GLL nodes to leaf `lf`).
function _dg_coarsen_subtree_mapped!(G::Matrix{Float64}, b_vec::Vector{Float64},
                                     lf::NTuple{3,Int}, Px_acc::Matrix{Float64},
                                     Py_acc::Matrix{Float64},
                                     dg_old::DGField, sq_old::SemQuad,
                                     old_map::Dict{NTuple{3,Int},Int},
                                     max_old_l::Int, P_lo::Matrix{Float64},
                                     P_hi::Matrix{Float64}, fd::FEData, n::Int;
                                     rho_fun::Union{Nothing,Function}=nothing)::Bool
    oi = get(old_map, lf, 0)
    if oi != 0
        nv = n * n
        P2 = Matrix{Float64}(undef, nv, nv)
        @inbounds for jc in 1:n, ic in 1:n
            kc = (jc - 1) * n + ic
            for jp in 1:n, ip in 1:n
                P2[(jp - 1) * n + ip, kc] = Px_acc[ip, ic] * Py_acc[jp, jc]
            end
        end
        Mc = _dg_mapped_mass_matrix(sq_old.geom, sq_old, lf, fd; rho_fun=rho_fun)
        PM = P2 * Mc
        G .+= PM * P2'
        b_vec .+= PM * view(dg_old.vals, :, oi)
        return true
    end
    l, ix, iy = lf
    l >= max_old_l && return false
    for (hx_bit, hy_bit) in ((0, 0), (1, 0), (0, 1), (1, 1))
        ch = (l + 1, 2 * ix + hx_bit, 2 * iy + hy_bit)
        Px_next = Px_acc * (hx_bit == 0 ? P_lo : P_hi)
        Py_next = Py_acc * (hy_bit == 0 ? P_lo : P_hi)
        _dg_coarsen_subtree_mapped!(G, b_vec, ch, Px_next, Py_next,
                                    dg_old, sq_old, old_map, max_old_l,
                                    P_lo, P_hi, fd, n; rho_fun=rho_fun) || return false
    end
    return true
end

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
                      qt_new::Quadtree; limit=true, rho_fun=nothing) -> DGField

Transfer a [`DGField`](@ref) from `(sq_old)` to an adapted mesh `(sq_new, qt_new)`
with **exact local and global mass conservation** and exact `Q_p` polynomial
reproduction:
- unchanged leaves are copied bit-for-bit;
- 1->4 refined children receive exact polynomial restriction of their parent;
- 4->1 coarsened parents receive exact `L^2` mass-conserving projection from
  their four children (`M_coarse^{-1} sum_c P_c^T M_c C_c`), satisfying both
  exact mass conservation (`< 1e-14`) and exact polynomial round-trip (`R P = I`);
- when an anelastic reference density `rho_fun(x, y)` is supplied (`V3-P1-08(b)`),
  coarsening uses the `rho_fun`-weighted child-sum Gram system with per-parent
  constant-mode mass closure and `rho_fun`-weighted Zhang–Shu limiting, so
  `dg_mass(dg_new, sq_new; rho_fun=rho_fun)` matches `dg_old` to `< 1e-13`;
- multi-level differences fall back to quadrature evaluation from `dg_old`.
Optional Zhang–Shu bound limiting (`limit = true`) preserves cell means while
enforcing `dg_old.bounds`.
"""
function transfer_dg_field(dg_old::DGField, sq_old::SemQuad,
                           sq_new::SemQuad, qt_new::Quadtree;
                           limit::Bool=true,
                           rho_fun::Union{Nothing,Function}=nothing)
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
    M_new = _dg_leaf_masses(sq_new, leaves_new; rho_fun=rho_fun)
    is_box = sq_new.geom isa CartesianBox && sq_old.geom isa CartesianBox
    use_box_fast = is_box && rho_fun === nothing
    refined_groups = rho_fun === nothing ? nothing : Dict{Int,Vector{Int}}()
    max_old_l = isempty(dg_old.leaves) ? 0 : maximum(lf -> lf[1], dg_old.leaves)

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
                if refined_groups !== nothing
                    push!(get!(refined_groups, oi, Int[]), li)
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
            if use_box_fast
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
                # Mapped or ALA-weighted geometry: exact child-sum Gram system
                # G = sum_c P_c M_{c,rho} P_c^T, preserving BOTH exact mass and
                # exact polynomial reproduction!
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
                    Mc = _dg_mapped_mass_matrix(sq_old.geom, sq_old, ch, fd; rho_fun=rho_fun)
                    PM = P2 * Mc
                    G .+= PM * P2'
                    b_vec .+= PM * view(dg_old.vals, :, oi)
                end
                sol = Symmetric(G) \ b_vec
                if rho_fun !== nothing
                    # Close O((beta*h)^6) single-vs-composite GL quadrature aliasing
                    # on non-polynomial ALA `rho_fun` via a constant-mode shift so
                    # `dg_mass(new; rho_fun)` matches `sum(b_vec)` to `< 1e-15`.
                    m_target = sum(b_vec)
                    m_cur = 0.0
                    m_tot = 0.0
                    for k in 1:nv
                        mk = M_new[k, li]
                        m_cur += mk * sol[k]
                        m_tot += mk
                    end
                    if m_tot > 0.0
                        dshift = (m_target - m_cur) / m_tot
                        for k in 1:nv
                            sol[k] += dshift
                        end
                    end
                end
                for k in 1:nv
                    vals_new[k, li] = sol[k]
                end
            end
            continue
        end
        # Case 3b: multi-level coarsening (`16 -> 1`, `64 -> 1`, or mixed subtree)
        # via recursive exact L^2 restriction (CartesianBox) or subtree Gram solve (mapped/ALA).
        if l < max_old_l
            if use_box_fast
                ok_sub, cvals_sub = _dg_coarsen_subtree_box(
                    lf, dg_old, old_map, max_old_l, R_lo, R_hi, n)
                if ok_sub
                    for k in 1:nv
                        vals_new[k, li] = cvals_sub[k]
                    end
                    continue
                end
            else
                G = zeros(Float64, nv, nv)
                b_vec = zeros(Float64, nv)
                I1 = Matrix{Float64}(I, n, n)
                if _dg_coarsen_subtree_mapped!(G, b_vec, lf, I1, I1, dg_old,
                                               sq_old, old_map, max_old_l,
                                               P_lo, P_hi, fd, n; rho_fun=rho_fun)
                    sol = Symmetric(G) \ b_vec
                    if rho_fun !== nothing
                        m_target = sum(b_vec)
                        m_cur = 0.0
                        m_tot = 0.0
                        for k in 1:nv
                            mk = M_new[k, li]
                            m_cur += mk * sol[k]
                            m_tot += mk
                        end
                        if m_tot > 0.0
                            dshift = (m_target - m_cur) / m_tot
                            for k in 1:nv
                                sol[k] += dshift
                            end
                        end
                    end
                    for k in 1:nv
                        vals_new[k, li] = sol[k]
                    end
                    continue
                end
            end
        end
        # Case 4: multi-level refinement fallback -> locate the unique
        # containing old ancestor once per child leaf (exact bit-shift walk
        # when base grids match, or interior center `(0, 0)` fallback) so
        # boundary GLL nodes at `xi=+1`/`eta=+1` never cross into a neighboring
        # old leaf across DG discontinuities.
        lf_o = (0, 0, 0)
        found_anc = false
        if sq_old.nx0 == sq_new.nx0 && sq_old.ny0 == sq_new.ny0
            for la in (l - 1):-1:0
                sh = l - la
                cand = (la, ix >> sh, iy >> sh)
                if haskey(old_map, cand)
                    lf_o = cand
                    found_anc = true
                    break
                end
            end
        end
        if !found_anc
            Sc, Tc = global_logical(sq_new, lf, 0.0, 0.0)
            lf_o = locate_leaf_logical(sq_old, Sc, Tc, old_set)
        end
        oi = old_map[lf_o]
        for j in 1:n
            eta = rule.nodes[j]
            for i in 1:n
                xi = rule.nodes[i]
                S, T = global_logical(sq_new, lf, xi, eta)
                xi_o, eta_o = leaf_ref(sq_old, lf_o, S, T)
                vals_new[(j - 1) * n + i, li] = _dg_eval_leaf(
                    dg_old.vals, oi, rule, n, xi_o, eta_o)
            end
        end
        if refined_groups !== nothing
            push!(get!(refined_groups, oi, Int[]), li)
        end
    end

    if refined_groups !== nothing && !isempty(refined_groups)
        # Close O((beta*h)^6) coarse-vs-composite GL quadrature discrepancy on
        # non-polynomial ALA `rho_fun` across refined parent groups.
        old_lvs = NTuple{3,Int}[dg_old.leaves[oi] for oi in keys(refined_groups)]
        M_old_ref = _dg_leaf_masses(sq_old, old_lvs; rho_fun=rho_fun)
        @inbounds for (idx, (oi, kids)) in enumerate(refined_groups)
            m_old_par = 0.0
            for k in 1:nv
                m_old_par += M_old_ref[k, idx] * dg_old.vals[k, oi]
            end
            m_kids = 0.0
            w_kids = 0.0
            for li in kids
                for k in 1:nv
                    mk = M_new[k, li]
                    m_kids += mk * vals_new[k, li]
                    w_kids += mk
                end
            end
            if w_kids > 0.0
                dshift = (m_old_par - m_kids) / w_kids
                if dshift != 0.0
                    for li in kids
                        for k in 1:nv
                            vals_new[k, li] += dshift
                        end
                    end
                end
            end
        end
    end

    dg_new = DGField(p, n, leaves_new, lidx_new, vals_new,
                     dg_old.name, dg_old.bounds)
    if limit
        dg_limit_bounds!(dg_new, sq_new; bounds=dg_old.bounds, masses=M_new, qt=qt_new)
    end
    return dg_new
end
