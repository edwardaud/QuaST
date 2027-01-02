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
                  rho_fun::Union{Nothing,Function}=nothing,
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
                hx = leaf_hx(sq, lf[1])
                hy = leaf_hy(sq, lf[1])
                x0 = lf[2] * hx
                y0 = lf[3] * hy
                hhx = 0.5 * hx
                hhy = 0.5 * hy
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
                    yq_b = rho_fun === nothing ? 0.0 : (y0 + 0.5 * (fd.gl_x[qy] + 1.0) * hy)
                    for qx in 1:nq
                        cq = 0.0; uxq = 0.0; uzq = 0.0
                        for j in 1:n
                            p_jq = phiv[j, qy]
                            cq += p_jq * Tc[qx, j]
                            uxq += p_jq * Tux[qx, j]
                            uzq += p_jq * Tuz[qx, j]
                        end
                        wq = glw[qx] * wy * cq
                        if rho_fun !== nothing
                            xq_b = x0 + 0.5 * (fd.gl_x[qx] + 1.0) * hx
                            wq *= Float64(rho_fun(xq_b, yq_b))
                        end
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
                    if rho_fun !== nothing
                        xq_m, yq_m = quad_point(lm, sq, lf, fd, qx, qy)
                        w *= Float64(rho_fun(xq_m, yq_m))
                    end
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
                if rho_fun !== nothing
                    xq_f, yq_f = face_point(g, sq, lfR, sideR, fd, q)
                    un *= Float64(rho_fun(xq_f, yq_f))
                end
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
                    if rho_fun !== nothing
                        xq_f, yq_f = face_point(g, sq, lfR, sideR, fd, q)
                        un *= Float64(rho_fun(xq_f, yq_f))
                    end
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
                    if rho_fun !== nothing || (un < 0.0 && inflow_fun !== nothing)
                        xq_f, yq_f = face_point(g, sq, lf, side, fd, q)
                        rho_fun !== nothing && (un *= Float64(rho_fun(xq_f, yq_f)))
                        c_ext = (un < 0.0 && inflow_fun !== nothing) ?
                                Float64(inflow_fun(xq_f, yq_f)) : cL
                    else
                        c_ext = cL
                    end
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
    if g isa CartesianBox && rho_fun === nothing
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

On moving ALE meshes (`sq_new !== nothing`), fixed-profile anelastic (ALA) runs
solving `div(rho u) = 0` (`partial_t rho = 0`) should omit `rho_fun_new` (or
pass an identical Eulerian `rho_fun_new`) so exact discrete GCL (`C == 1`) and
mass conservation both hold to machine precision. Passing a genuinely
time-varying `rho_fun_new(x, y) != rho_fun(x, y)` solves the strictly
conservative law `partial_t(rho C) + div(rho u C) = 0` (exact global mass
`int rho_1 C_1 dV == int rho_0 C_0 dV` and exact `C == 1` whenever
`partial_t rho + div(rho u) == 0`).
"""
function advance_dg_field!(dg::DGField, sq::SemQuad, qt::Quadtree,
                           ux::Vector{Float64}, uz::Vector{Float64},
                           dt::Float64;
                           cfl::Float64=0.5,
                           limit::Bool=true,
                           bounds::Tuple{Real,Real}=dg.bounds,
                           inflow_fun::Union{Nothing,Function}=nothing,
                           closed_walls::Union{Nothing,Bool}=nothing,
                           sq_new::Union{Nothing,SemQuad}=nothing,
                           rho_fun::Union{Nothing,Function}=nothing,
                           rho_fun_new::Union{Nothing,Function}=nothing,
                           nthreads::Int=1)
    isfinite(dt) && dt >= 0.0 ||
        throw(ArgumentError("advance_dg_field!: dt must be finite and >= 0 (got $dt)"))
    isfinite(cfl) && cfl > 0.0 ||
        throw(ArgumentError("advance_dg_field!: cfl must be positive (got $cfl)"))
    dg.p == sq.p && dg.n == sq.p + 1 ||
        throw(ArgumentError("advance_dg_field!: dg degree (p=$(dg.p), n=$(dg.n)) != sq degree (p=$(sq.p))"))
    dg.leaves == sq.leaves ||
        throw(ArgumentError("advance_dg_field!: dg leaves do not match sq leaves"))
    size(dg.vals) == (dg.n * dg.n, length(sq.leaves)) ||
        throw(ArgumentError("advance_dg_field!: dg.vals size $(size(dg.vals)) != ($(dg.n * dg.n), $(length(sq.leaves)))"))
    (length(qt.leaves) == length(sq.leaves) && all(lf -> haskey(dg.leaf_index, lf), qt.leaves)) ||
        throw(ArgumentError("advance_dg_field!: qt leaves do not match sq leaves"))
    length(ux) == sq.N && length(uz) == sq.N ||
        throw(ArgumentError("advance_dg_field!: velocity lengths ($(length(ux)), $(length(uz))) != sq.N ($(sq.N))"))
    dt == 0.0 && return dg
    cw = closed_walls === nothing ? (inflow_fun === nothing && sq_new === nothing) : closed_walls
    if sq_new !== nothing && !(sq.geom isa CartesianBox) && !(sq_new.geom isa CartesianBox)
        return _advance_dg_field_ale!(dg, sq, sq_new, qt, ux, uz, dt;
                                      cfl=cfl, limit=limit, bounds=bounds,
                                      inflow_fun=inflow_fun,
                                      closed_walls=cw,
                                      rho_fun=rho_fun,
                                      rho_fun_new=rho_fun_new,
                                      nthreads=nthreads)
    end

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
    Minv_mapped = if rho_fun !== nothing
        _dg_weighted_mass_inv(sq, dg.leaves, fd, rho_fun)
    elseif sq.geom isa CartesianBox
        nothing
    else
        Matrix{Float64}[Matrix{Float64}(inv(Symmetric(_dg_mapped_mass_matrix(sq.geom, sq, lf, fd))))
                        for lf in dg.leaves]
    end
    M = _dg_leaf_masses(sq, dg.leaves; rho_fun=rho_fun)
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
    adj_lim = limit ? _dg_leaf_adjacency(dg, sq; fps=fps) : nothing
    bmask = _semquad_boundary_face_mask(qt, sq)

    U0 = dg.vals
    U1 = similar(U0)
    U2 = similar(U0)
    rhs = similar(U0)

    for _ in 1:nsub
        # Stage 1: U1 = U0 + dts * R(U0)
        _dg_rhs!(rhs, U0, dg, sq, qt, ux, uz, Minv1d, Minv_mapped, fd, fps,
                 phi_full, phi_lo, phi_hi, bmask, inflow_fun, cw;
                 rho_fun=rho_fun, nthreads=nthreads)
        @. U1 = U0 + dts * rhs
        if limit
            dg.vals = U1
            dg_limit_bounds!(dg, sq; bounds=bounds, masses=M, adj=adj_lim)
        end

        # Stage 2: U2 = 3/4 U0 + 1/4 (U1 + dts * R(U1))
        _dg_rhs!(rhs, U1, dg, sq, qt, ux, uz, Minv1d, Minv_mapped, fd, fps,
                 phi_full, phi_lo, phi_hi, bmask, inflow_fun, cw;
                 rho_fun=rho_fun, nthreads=nthreads)
        @. U2 = 0.75 * U0 + 0.25 * (U1 + dts * rhs)
        if limit
            dg.vals = U2
            dg_limit_bounds!(dg, sq; bounds=bounds, masses=M, adj=adj_lim)
        end

        # Stage 3: U0 = 1/3 U0 + 2/3 (U2 + dts * R(U2))
        _dg_rhs!(rhs, U2, dg, sq, qt, ux, uz, Minv1d, Minv_mapped, fd, fps,
                 phi_full, phi_lo, phi_hi, bmask, inflow_fun, cw;
                 rho_fun=rho_fun, nthreads=nthreads)
        @. U0 = (1.0 / 3.0) * U0 + (2.0 / 3.0) * (U2 + dts * rhs)
        dg.vals = U0
        if limit
            dg_limit_bounds!(dg, sq; bounds=bounds, masses=M, adj=adj_lim)
        end
    end
    return dg
end
