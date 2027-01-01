# ---------------------------------------------------------------------------
# Stage T3 (V2-P2-07) & Stage V5 (V3-P2-10): Conservative Two-Mesh CG ALE Operators
# ---------------------------------------------------------------------------
#
# Shared Donea et al. (2004) / Formaggia & Nobile (2004, CMAME 193:4097-4116)
# Reynolds-transport two-mesh CG ALE assembly used across all six CG transport
# solvers (`energy`, `composition_ev`, `porosity`, `volatile`, `maxwell_advect`,
# and `grain_size`):
#
#   (a M(t^{n+1}) y^{n+1} - b M(t^n) y^n + c M(t^{n-1}) y^{n-1}) / dt
#       + (K + C_ale) y = F,
#
# with exact 2-point Gauss-Legendre integration in tau in [0, 1] of the moving
# mesh velocity flux (`tau = 0.5 +/- 1/(2*sqrt(3))`, exact for quadratic/cubic
# det J(tau) and 2*pi*R(tau)*det J(tau)) paired with the Piola-consistent fluid
# flux on Omega(t^n).  Guarantees:
#   1. Exact discrete GCL (y == 1 preserved to < 1e-13 on smooth/polynomial
#      moving domains and to < 1e-15 for :galerkin on arbitrary splines);
#   2. Exact global weighted mass conservation int_{Omega(t)} rho * y dV to
#      < 1e-13 under :conservative on closed/kinematic moving boundaries;
#   3. Exact L^2 energy stability under :skew (Formaggia & Nobile 2004);
#   4. 0-ULP deterministic leaf-partitioned multi-threaded assembly across
#      thread counts (1 / 4 / 8 threads).

# 2-point Gauss-Legendre rule on [0, 1] (exact up to cubic polynomials in tau).
const _ALE_CG_TAU_PTS = (0.5 - 0.5 / sqrt(3.0), 0.5 + 0.5 / sqrt(3.0))
const _ALE_CG_TAU_WTS = (0.5, 0.5)

# Linearly blend two compatible moving ALE geometries at `tau in (0, 1)` for
# intermediate TR-BDF2 / substepping stages.
function _fs_blend_geom(g0::FreeSurfaceBox, g1::FreeSurfaceBox, tau::Float64)
    omt = 1.0 - tau
    top_b = omt .* g0.top_h .+ tau .* g1.top_h
    bot_b = omt .* g0.bot_h .+ tau .* g1.bot_h
    sm = g0.harmonic === nothing ? :linear : g0.harmonic.mode
    sw = g0.harmonic === nothing ? 0.0 : g0.harmonic.stiff_wall
    ny_h = g0.harmonic === nothing ? 17 : length(g0.harmonic.t_knots)
    return FreeSurfaceBox(g0.Lx, g0.xs, top_b, bot_b, g0.spline_bc;
                          seam=g0.seam, ale_smoothing=sm,
                          ale_stiff_wall=sw, ny_h=ny_h)
end

function _fs_blend_geom(g0::FreeSurfaceAnnulus, g1::FreeSurfaceAnnulus, tau::Float64)
    omt = 1.0 - tau
    top_b = omt .* g0.top_h .+ tau .* g1.top_h
    bot_b = omt .* g0.bot_h .+ tau .* g1.bot_h
    sm = g0.harmonic === nothing ? :linear : g0.harmonic.mode
    sw = g0.harmonic === nothing ? 0.0 : g0.harmonic.stiff_wall
    nr_h = g0.harmonic === nothing ? 17 : length(g0.harmonic.s_knots)
    return FreeSurfaceAnnulus(g0.R0, g0.R1, g0.Φ, g0.seam, g0.phis,
                              top_b, bot_b, g0.spline_bc;
                              ale_smoothing=sm, ale_stiff_wall=sw, nr_h=nr_h)
end

function _fs_blend_geom(g0::AbstractGeometry, g1::AbstractGeometry, tau::Float64)
    return tau < 0.5 ? g0 : g1
end

# Validate that `sq_other` shares the exact same topological leaf layout & DOFs as `sq`.
function _ale_cg_check_compat(sq::SemQuad, sq_other::SemQuad, label::AbstractString)
    (sq_other.N == sq.N && sq_other.p == sq.p &&
     length(sq_other.leaves) == length(sq.leaves)) ||
        throw(ArgumentError("$label must match sq topology (N=$(sq.N), p=$(sq.p), leaves=$(length(sq.leaves)); " *
                            "got N=$(sq_other.N), p=$(sq_other.p), leaves=$(length(sq_other.leaves)))"))
    return nothing
end

# Precompute 2-D tensor-product basis values and reference derivatives on all
# `nq * nq` quadrature points once per assembly call.
function _ale_cg_basis_tables(p::Int, fd::FEData)
    n = p + 1
    nv = n * n
    nq = fd.nq
    nq2 = nq * nq
    phi_tab = Matrix{Float64}(undef, nv, nq2)
    dxi_tab = Matrix{Float64}(undef, nv, nq2)
    deta_tab = Matrix{Float64}(undef, nv, nq2)
    @inbounds for qy in 1:nq, qx in 1:nq
        kq = (qy - 1) * nq + qx
        for j in 1:n
            py = fd.phi_v[j, qy]
            dpy = fd.dphi_v[j, qy]
            off = (j - 1) * n
            for i in 1:n
                k = off + i
                phi_tab[k, kq] = fd.phi_v[i, qx] * py
                dxi_tab[k, kq] = fd.dphi_v[i, qx] * py
                deta_tab[k, kq] = fd.phi_v[i, qx] * dpy
            end
        end
    end
    return phi_tab, dxi_tab, deta_tab
end

# Local node index in `1:(n*n)` corresponding to `_logical_wall_node(ids, n, side, k)`.
@inline function _logical_wall_local_idx(n::Int, side::Symbol, k::Int)::Int
    if side === :xminus
        return (k - 1) * n + 1
    elseif side === :xplus
        return (k - 1) * n + n
    elseif side === :yminus
        return k
    else
        return (n - 1) * n + k
    end
end

# Zero-allocation stack-only mapped face point/Jacobian/normal evaluator matching
# `_build_mapped_face_metric` bit for bit, evaluated ONLY on actual boundary faces.
@inline function _ale_cg_face_point(g::G, lay, lf::NTuple{3,Int},
                                    side::Symbol, qr::Float64) where {G<:AbstractGeometry}
    is_x = side === :xminus || side === :xplus
    sgn = (side === :xplus || side === :yplus) ? 1.0 : -1.0
    xi, eta = is_x ? (sgn, qr) : (qr, sgn)
    J, _ = element_jacobian(g, lay, lf, xi, eta)
    xf, yf = element_map(g, lay, lf, xi, eta)
    if is_x
        a = J[2]; b = J[4]
        jraw = hypot(a, b)
        nx = sgn * b / jraw
        ny = -sgn * a / jraw
    else
        a = J[1]; b = J[3]
        jraw = hypot(a, b)
        nx = -sgn * b / jraw
        ny = sgn * a / jraw
    end
    return xf, yf, jraw, nx, ny
end

# Shared exact open-boundary advection flux integral for non-ALE CG transport
# solvers under `:conservative` (`bdy_w = 1.0`) and `:skew` (`bdy_w = 0.5`):
#
#   B_bdy[k, l] = bdy_w * int_{bdy} w_cap * phi_k * phi_l * (u . n) dS
#
# Completes integration by parts `int phi div(w u f) = -int w (u.grad phi) f +
# int_{bdy} w phi (u.n) f` on open/outflow/extraction walls (`V4-P0-09`,
# `V5-P0-01`).  Periodic seams have `bmask == 0` and closed walls satisfy
# `|u.n| <= 1e-15 * |u|`, returning `nothing` so closed-wall solves stay
# 0-ULP bitwise identical and strictly scale-invariant across arbitrary `|u|`.
function _assemble_cg_advection_boundary_flux(
        sq::SemQuad, qt::Quadtree,
        ux::Vector{Float64}, uz::Vector{Float64},
        fd::FEData, bdy_w::Float64;
        rho_fun::Union{Nothing,Function}=nothing,
        cap_fn::Union{Nothing,Function}=nothing)
    g = sq.geom
    is_axisym = g isa AxisymmetricShell
    n = sq.p + 1
    bmask = _semquad_boundary_face_mask(qt, sq)
    IB = Int[]; JB = Int[]; VB = Float64[]
    edge_ids = Vector{Int}(undef, n)
    phi_1d = Vector{Float64}(undef, n)
    @inbounds for (li, lf) in enumerate(sq.leaves)
        b = 4 * (li - 1)
        (bmask[b + 1] | bmask[b + 2] | bmask[b + 3] | bmask[b + 4]) != 0x00 || continue
        ids = sq.elem[lf]
        for s_i in 1:4
            bmask[b + s_i] != 0x00 || continue
            side = LOGICAL_SIDES[s_i]
            for k in 1:n
                edge_ids[k] = ids[_logical_wall_local_idx(n, side, k)]
            end
            for q in 1:fd.nq
                xf, yf, jraw, nx, ny = _ale_cg_face_point(g, sq, lf, side, fd.gl_x[q])
                vx = 0.0; vz = 0.0
                for k in 1:n
                    pk = fd.phi_v[k, q]
                    phi_1d[k] = pk
                    gid = edge_ids[k]
                    vx += ux[gid] * pk
                    vz += uz[gid] * pk
                end
                un = vx * nx + vz * ny
                abs(un) <= 1.0e-15 * hypot(vx, vz) && continue
                mw = is_axisym ? (2.0 * pi * max(xf, 0.0)) : 1.0
                wq = bdy_w * fd.gl_w[q] * jraw * mw * un
                rho_fun === nothing || (wq *= Float64(rho_fun(xf, yf)))
                cap_fn === nothing || (wq *= Float64(cap_fn(li, lf, edge_ids, q, s_i, xf, yf, phi_1d)))
                wq == 0.0 && continue
                for l in 1:n
                    gl = edge_ids[l]
                    wpl = wq * phi_1d[l]
                    for k in 1:n
                        push!(IB, edge_ids[k])
                        push!(JB, gl)
                        push!(VB, wpl * phi_1d[k])
                    end
                end
            end
        end
    end
    return isempty(IB) ? nothing : sparse(IB, JB, VB, sq.N, sq.N)
end

# Assemble flat CSC triplets from per-chunk `(I_b, J_b, V_b)` vectors in exact
# chunk order (0-ULP identical across thread counts).
function _ale_cg_merge_sparse(Is::Vector{Vector{Int}},
                              Js::Vector{Vector{Int}},
                              Vs::Vector{Vector{Float64}},
                              N::Int)
    nb = length(Is)
    nb == 1 && return sparse(Is[1], Js[1], Vs[1], N, N)
    tot = 0
    @inbounds for b in 1:nb
        tot += length(Is[b])
    end
    I = Vector{Int}(undef, tot)
    J = Vector{Int}(undef, tot)
    V = Vector{Float64}(undef, tot)
    off = 1
    @inbounds for b in 1:nb
        len = length(Is[b])
        if len > 0
            copyto!(I, off, Is[b], 1, len)
            copyto!(J, off, Js[b], 1, len)
            copyto!(V, off, Vs[b], 1, len)
            off += len
        end
    end
    return sparse(I, J, V, N, N)
end

# ---------------------------------------------------------------------------
# Matrix-free parallel mass-vector product `y = M(sq; rho_fun, cap_fn) * v`
# (0-ULP deterministic across 1 / 4 / 8 threads; eliminates sparse M_cur / M_prev
# builds on `:conservative` two-mesh CG ALE steps).
# ---------------------------------------------------------------------------
function _ale_cg_mass_apply_kernel!(el_y::Matrix{Float64}, g::G,
                                    sq::SemQuad, fd::FEData,
                                    lm_tab::Vector{MappedLeafMetric},
                                    idx::Vector{Int},
                                    phi_tab::Matrix{Float64},
                                    v::Vector{Float64},
                                    rho_fun::R, cap_fn::C,
                                    nt::Int) where {G<:AbstractGeometry,R,C}
    nl = length(sq.leaves)
    nv = size(phi_tab, 1)
    nq = fd.nq
    has_rho = rho_fun !== nothing
    has_cap = cap_fn !== nothing
    _par_for_chunks!(nl, nt) do _, rng
        phi_buf = has_cap ? Vector{Float64}(undef, nv) : Float64[]
        @inbounds for li in rng
            lf = sq.leaves[li]
            ids = sq.elem[lf]
            lm = lm_tab[idx[li]]
            for k in 1:nv
                el_y[k, li] = 0.0
            end
            for qy in 1:nq
                wy = fd.gl_w[qy]
                for qx in 1:nq
                    kq = (qy - 1) * nq + qx
                    w = lm.detJ[kq] * fd.gl_w[qx] * wy
                    if has_rho || has_cap
                        xq = lm.xq[kq]; yq = lm.yq[kq]
                        has_rho && (w *= Float64(rho_fun(xq, yq)))
                        if has_cap
                            for k in 1:nv
                                phi_buf[k] = phi_tab[k, kq]
                            end
                            w *= Float64(cap_fn(li, lf, ids, qx, qy, xq, yq, phi_buf))
                        end
                    end
                    vq = 0.0
                    for l in 1:nv
                        vq += phi_tab[l, kq] * v[ids[l]]
                    end
                    wvq = w * vq
                    for k in 1:nv
                        el_y[k, li] += wvq * phi_tab[k, kq]
                    end
                end
            end
        end
    end
    return el_y
end

function _ale_cg_mass_apply(sq::SemQuad, fd::FEData, v::Vector{Float64};
                            rho_fun::Union{Nothing,Function}=nothing,
                            cap_fn::Union{Nothing,Function}=nothing,
                            nthreads::Int=1)
    g = sq.geom
    N = sq.N
    nl = length(sq.leaves)
    n = sq.p + 1
    nv = n * n
    nt = _par_thread_count(nthreads, nl)
    tab = _geom_cache(g, sq, fd)
    lm_tab = _ensure_leaf_metrics!(tab; nthreads=nt)::Vector{MappedLeafMetric}
    idx = Int[tab.index[lf] for lf in sq.leaves]
    phi_tab, _, _ = _ale_cg_basis_tables(sq.p, fd)
    el_y = Matrix{Float64}(undef, nv, nl)
    _ale_cg_mass_apply_kernel!(el_y, g, sq, fd, lm_tab, idx, phi_tab, v,
                               rho_fun, cap_fn, nt)
    y = zeros(Float64, N)
    @inbounds for li in 1:nl
        ids = sq.elem[sq.leaves[li]]
        for k in 1:nv
            y[ids[k]] += el_y[k, li]
        end
    end
    return y
end

# ---------------------------------------------------------------------------
# Parallel concrete-typed scalar weighted mass matrix
# `M_{ij} = int_{Omega(sq)} w_q * phi_i * phi_j dV`
# ---------------------------------------------------------------------------
function _ale_cg_mass_matrix_kernel(g::G, sq::SemQuad, fd::FEData,
                                    lm_tab::Vector{MappedLeafMetric},
                                    idx::Vector{Int},
                                    phi_tab::Matrix{Float64},
                                    rho_fun::R, cap_fn::C,
                                    nt::Int) where {G<:AbstractGeometry,R,C}
    nl = length(sq.leaves)
    nv = size(phi_tab, 1)
    nq = fd.nq
    has_rho = rho_fun !== nothing
    has_cap = cap_fn !== nothing
    nchunks = max(1, nt)
    Is = Vector{Vector{Int}}(undef, nchunks)
    Js = Vector{Vector{Int}}(undef, nchunks)
    Vs = Vector{Vector{Float64}}(undef, nchunks)
    _par_for_chunks!(nl, nt) do tid, rng
        cnt = length(rng)
        cap = cnt * nv * nv
        Ib = Int[]; sizehint!(Ib, cap)
        Jb = Int[]; sizehint!(Jb, cap)
        Vb = Float64[]; sizehint!(Vb, cap)
        Me = zeros(Float64, nv, nv)
        phi_buf = has_cap ? Vector{Float64}(undef, nv) : Float64[]
        @inbounds for li in rng
            lf = sq.leaves[li]
            ids = sq.elem[lf]
            lm = lm_tab[idx[li]]
            for qy in 1:nq
                wy = fd.gl_w[qy]
                for qx in 1:nq
                    kq = (qy - 1) * nq + qx
                    w = lm.detJ[kq] * fd.gl_w[qx] * wy
                    if has_rho || has_cap
                        xq = lm.xq[kq]; yq = lm.yq[kq]
                        has_rho && (w *= Float64(rho_fun(xq, yq)))
                        if has_cap
                            for k in 1:nv
                                phi_buf[k] = phi_tab[k, kq]
                            end
                            w *= Float64(cap_fn(li, lf, ids, qx, qy, xq, yq, phi_buf))
                        end
                    end
                    for l in 1:nv
                        wpl = w * phi_tab[l, kq]
                        for k in 1:nv
                            Me[k, l] += wpl * phi_tab[k, kq]
                        end
                    end
                end
            end
            for l in 1:nv, k in 1:nv
                vm = Me[k, l]
                vm != 0.0 && (push!(Ib, ids[k]); push!(Jb, ids[l]); push!(Vb, vm))
            end
            fill!(Me, 0.0)
        end
        Is[tid] = Ib; Js[tid] = Jb; Vs[tid] = Vb
    end
    return _ale_cg_merge_sparse(Is, Js, Vs, sq.N)
end

function _ale_cg_mass_matrix(sq::SemQuad, fd::FEData;
                             rho_fun::Union{Nothing,Function}=nothing,
                             cap_fn::Union{Nothing,Function}=nothing,
                             nthreads::Int=1)
    g = sq.geom
    nl = length(sq.leaves)
    nt = _par_thread_count(nthreads, nl)
    tab = _geom_cache(g, sq, fd)
    lm_tab = _ensure_leaf_metrics!(tab; nthreads=nt)::Vector{MappedLeafMetric}
    idx = Int[tab.index[lf] for lf in sq.leaves]
    phi_tab, _, _ = _ale_cg_basis_tables(sq.p, fd)
    return _ale_cg_mass_matrix_kernel(g, sq, fd, lm_tab, idx, phi_tab,
                                      rho_fun, cap_fn, nt)
end

# ---------------------------------------------------------------------------
# Per-leaf fluid & mesh-velocity ALE advection accumulators (zero heap allocs)
# ---------------------------------------------------------------------------
@inline function _ale_cg_leaf_fluid!(
        Cge::Matrix{Float64}, Cce::Matrix{Float64},
        gx::Vector{Float64}, gz::Vector{Float64},
        phi_buf::Vector{Float64}, edge_ids::Vector{Int}, phi_1d::Vector{Float64},
        g_f::Gf, sq_f::SemQuad, lm::MappedLeafMetric,
        lf::NTuple{3,Int}, ids::Vector{Int}, li::Int,
        ux_f::Vector{Float64}, uz_f::Vector{Float64},
        fd::FEData, phi_tab::Matrix{Float64},
        dxi_tab::Matrix{Float64}, deta_tab::Matrix{Float64},
        bmask::Vector{UInt8}, coeff::Float64,
        need_gal::Bool, need_con::Bool,
        rho_fun::R, cap_fn::C) where {Gf<:AbstractGeometry,R,C}
    coeff == 0.0 && return nothing
    n = sq_f.p + 1
    nv = n * n
    nq = fd.nq
    has_rho = rho_fun !== nothing
    has_cap = cap_fn !== nothing
    is_axisym = g_f isa AxisymmetricShell

    # 1. Fluid volume flux on leaf `lf` of `sq_f`
    @inbounds for qy in 1:nq
        wy = fd.gl_w[qy]
        for qx in 1:nq
            kq = (qy - 1) * nq + qx
            w = coeff * lm.detJ[kq] * fd.gl_w[qx] * wy
            j1 = lm.jinv[1][kq]; j2 = lm.jinv[2][kq]
            j3 = lm.jinv[3][kq]; j4 = lm.jinv[4][kq]
            uxq = 0.0; uzq = 0.0
            for k in 1:nv
                pk = phi_tab[k, kq]
                dxi = dxi_tab[k, kq]
                deta = deta_tab[k, kq]
                gx[k] = j1 * dxi + j2 * deta
                gz[k] = j3 * dxi + j4 * deta
                gid = ids[k]
                uxq += ux_f[gid] * pk
                uzq += uz_f[gid] * pk
            end
            (uxq == 0.0 && uzq == 0.0) && continue
            if has_rho || has_cap
                xq = lm.xq[kq]; yq = lm.yq[kq]
                has_rho && (w *= Float64(rho_fun(xq, yq)))
                if has_cap
                    for k in 1:nv
                        phi_buf[k] = phi_tab[k, kq]
                    end
                    w *= Float64(cap_fn(li, lf, ids, qx, qy, xq, yq, phi_buf))
                end
            end
            if need_gal && need_con
                for l in 1:nv
                    pl = phi_tab[l, kq]
                    ugl = w * (uxq * gx[l] + uzq * gz[l])
                    for k in 1:nv
                        Cge[k, l] += phi_tab[k, kq] * ugl
                        Cce[k, l] -= w * (uxq * gx[k] + uzq * gz[k]) * pl
                    end
                end
            elseif need_gal
                for l in 1:nv
                    ugl = w * (uxq * gx[l] + uzq * gz[l])
                    for k in 1:nv
                        Cge[k, l] += phi_tab[k, kq] * ugl
                    end
                end
            else
                for l in 1:nv
                    pl = phi_tab[l, kq]
                    for k in 1:nv
                        Cce[k, l] -= w * (uxq * gx[k] + uzq * gz[k]) * pl
                    end
                end
            end
        end
    end

    # 2. Fluid boundary flux `+coeff * int_{bdy} phi_i phi_j rho (u . n) dS`
    if need_con
        b = 4 * (li - 1)
        @inbounds if (bmask[b + 1] | bmask[b + 2] | bmask[b + 3] | bmask[b + 4]) != 0x00
            for s_i in 1:4
                bmask[b + s_i] != 0x00 || continue
                side = LOGICAL_SIDES[s_i]
                for k in 1:n
                    edge_ids[k] = ids[_logical_wall_local_idx(n, side, k)]
                end
                for q in 1:nq
                    xf, yf, jraw, nx, ny = _ale_cg_face_point(g_f, sq_f, lf, side, fd.gl_x[q])
                    vx = 0.0; vz = 0.0
                    for k in 1:n
                        pk = fd.phi_v[k, q]
                        phi_1d[k] = pk
                        gid = edge_ids[k]
                        vx += ux_f[gid] * pk
                        vz += uz_f[gid] * pk
                    end
                    un = vx * nx + vz * ny
                    abs(un) <= 1.0e-16 && continue
                    mw = is_axisym ? (2.0 * pi * xf) : 1.0
                    wq = coeff * fd.gl_w[q] * jraw * mw * un
                    if has_rho || has_cap
                        has_rho && (wq *= Float64(rho_fun(xf, yf)))
                        has_cap && (wq *= Float64(cap_fn(li, lf, edge_ids, q, s_i, xf, yf, phi_1d)))
                    end
                    for l in 1:n
                        loc_l = _logical_wall_local_idx(n, side, l)
                        wpl = wq * phi_1d[l]
                        for k in 1:n
                            loc_k = _logical_wall_local_idx(n, side, k)
                            Cce[loc_k, loc_l] += wpl * phi_1d[k]
                        end
                    end
                end
            end
        end
    end
    return nothing
end

@inline function _ale_cg_leaf_mesh_interval!(
        Cge::Matrix{Float64}, Cce::Matrix{Float64},
        phi_buf::Vector{Float64}, edge_ids::Vector{Int}, phi_1d::Vector{Float64},
        g_a::Ga, g_b::Gb, sq_a::SemQuad, sq_b::SemQuad,
        lm0::MappedLeafMetric, lm1::MappedLeafMetric,
        lf::NTuple{3,Int}, ids::Vector{Int}, li::Int,
        fd::FEData, phi_tab::Matrix{Float64},
        dxi_tab::Matrix{Float64}, deta_tab::Matrix{Float64},
        bmask::Vector{UInt8}, inv_dt::Float64, coeff::Float64,
        need_gal::Bool, need_con::Bool,
        rho_fun::R, cap_fn::C) where {Ga<:AbstractGeometry,Gb<:AbstractGeometry,R,C}
    n = sq_a.p + 1
    nv = n * n
    nq = fd.nq
    has_rho = rho_fun !== nothing
    has_cap = cap_fn !== nothing
    is_axisym = g_a isa AxisymmetricShell

    # 1. Volume integral over 2-point Gauss-Legendre in tau in [0, 1]
    @inbounds for qy in 1:nq
        wy = fd.gl_w[qy]
        for qx in 1:nq
            w_gl = fd.gl_w[qx] * wy
            kq = (qy - 1) * nq + qx
            x0 = lm0.xq[kq]; x1 = lm1.xq[kq]
            y0 = lm0.yq[kq]; y1 = lm1.yq[kq]
            wx_m = (x1 - x0) * inv_dt
            wy_m = (y1 - y0) * inv_dt
            mw0 = is_axisym ? (2.0 * pi * x0) : 1.0
            mw1 = is_axisym ? (2.0 * pi * x1) : 1.0
            d0 = is_axisym ? (lm0.detJ[kq] / mw0) : lm0.detJ[kq]
            d1 = is_axisym ? (lm1.detJ[kq] / mw1) : lm1.detJ[kq]
            yet0 = d0 * lm0.jinv[1][kq]; xet0 = -d0 * lm0.jinv[3][kq]
            yxi0 = -d0 * lm0.jinv[2][kq]; xxi0 = d0 * lm0.jinv[4][kq]
            yet1 = d1 * lm1.jinv[1][kq]; xet1 = -d1 * lm1.jinv[3][kq]
            yxi1 = -d1 * lm1.jinv[2][kq]; xxi1 = d1 * lm1.jinv[4][kq]
            if has_cap
                for k in 1:nv
                    phi_buf[k] = phi_tab[k, kq]
                end
            end
            for r in 1:2
                tau = _ALE_CG_TAU_PTS[r]
                omt = 1.0 - tau
                wt_r = coeff * _ALE_CG_TAU_WTS[r] * w_gl
                xt = omt * x0 + tau * x1
                yt = omt * y0 + tau * y1
                mw_t = is_axisym ? (2.0 * pi * xt) : 1.0
                wq = wt_r * mw_t
                has_rho && (wq *= Float64(rho_fun(xt, yt)))
                has_cap && (wq *= Float64(cap_fn(li, lf, ids, qx, qy, xt, yt, phi_buf)))
                yet = omt * yet0 + tau * yet1
                xet = omt * xet0 + tau * xet1
                yxi = omt * yxi0 + tau * yxi1
                xxi = omt * xxi0 + tau * xxi1
                w_xi = wq * (yet * wx_m - xet * wy_m)
                w_eta = wq * (-yxi * wx_m + xxi * wy_m)
                if need_gal && need_con
                    for l in 1:nv
                        pl = phi_tab[l, kq]
                        dwl = w_xi * dxi_tab[l, kq] + w_eta * deta_tab[l, kq]
                        for k in 1:nv
                            Cge[k, l] -= phi_tab[k, kq] * dwl
                            Cce[k, l] += (w_xi * dxi_tab[k, kq] + w_eta * deta_tab[k, kq]) * pl
                        end
                    end
                elseif need_gal
                    for l in 1:nv
                        dwl = w_xi * dxi_tab[l, kq] + w_eta * deta_tab[l, kq]
                        for k in 1:nv
                            Cge[k, l] -= phi_tab[k, kq] * dwl
                        end
                    end
                elseif need_con
                    for l in 1:nv
                        pl = phi_tab[l, kq]
                        for k in 1:nv
                            Cce[k, l] += (w_xi * dxi_tab[k, kq] + w_eta * deta_tab[k, kq]) * pl
                        end
                    end
                end
            end
        end
    end

    # 2. Boundary flux integral `-coeff * sum_r w_r int_{bdy} phi_i phi_j rho (w . n_r) dS_r`
    if need_con
        b = 4 * (li - 1)
        @inbounds if (bmask[b + 1] | bmask[b + 2] | bmask[b + 3] | bmask[b + 4]) != 0x00
            for s_i in 1:4
                bmask[b + s_i] != 0x00 || continue
                side = LOGICAL_SIDES[s_i]
                for k in 1:n
                    edge_ids[k] = ids[_logical_wall_local_idx(n, side, k)]
                end
                for q in 1:nq
                    qr = fd.gl_x[q]
                    xf0, yf0, j0, nx0, ny0 = _ale_cg_face_point(g_a, sq_a, lf, side, qr)
                    xf1, yf1, j1, nx1, ny1 = _ale_cg_face_point(g_b, sq_b, lf, side, qr)
                    wx_f = (xf1 - xf0) * inv_dt
                    wy_f = (yf1 - yf0) * inv_dt
                    for k in 1:n
                        phi_1d[k] = fd.phi_v[k, q]
                    end
                    for r in 1:2
                        tau = _ALE_CG_TAU_PTS[r]
                        omt = 1.0 - tau
                        xt = omt * xf0 + tau * xf1
                        yt = omt * yf0 + tau * yf1
                        nsx = omt * j0 * nx0 + tau * j1 * nx1
                        nsy = omt * j0 * ny0 + tau * j1 * ny1
                        wn = wx_f * nsx + wy_f * nsy
                        abs(wn) <= 1.0e-16 && continue
                        mw_t = is_axisym ? (2.0 * pi * xt) : 1.0
                        wq = -coeff * _ALE_CG_TAU_WTS[r] * fd.gl_w[q] * mw_t * wn
                        has_rho && (wq *= Float64(rho_fun(xt, yt)))
                        has_cap && (wq *= Float64(cap_fn(li, lf, edge_ids, q, s_i, xt, yt, phi_1d)))
                        for l in 1:n
                            loc_l = _logical_wall_local_idx(n, side, l)
                            wpl = wq * phi_1d[l]
                            for k in 1:n
                                loc_k = _logical_wall_local_idx(n, side, k)
                                Cce[loc_k, loc_l] += wpl * phi_1d[k]
                            end
                        end
                    end
                end
            end
        end
    end
    return nothing
end

# Optional fused `(ca * M_next + K_next)` contribution added into `Cce` on leaf `li`
# (used by conservative `solve_semquad_composition_ev` to assemble the entire
# LHS operator in ONE parallel leaf pass and ONE `sparse(...)` call).
@inline function _ale_cg_leaf_fuse_mk!(
        Cce::Matrix{Float64}, gx::Vector{Float64}, gz::Vector{Float64},
        lm_next::MappedLeafMetric, fd::FEData,
        phi_tab::Matrix{Float64}, dxi_tab::Matrix{Float64}, deta_tab::Matrix{Float64},
        ca::Float64, k_eff::Float64, rho_fun::R) where {R}
    nv = size(phi_tab, 1)
    nq = fd.nq
    has_rho = rho_fun !== nothing
    has_k = k_eff != 0.0
    @inbounds for qy in 1:nq
        wy = fd.gl_w[qy]
        for qx in 1:nq
            kq = (qy - 1) * nq + qx
            w = lm_next.detJ[kq] * fd.gl_w[qx] * wy
            wm = ca * w
            if has_rho
                wm *= Float64(rho_fun(lm_next.xq[kq], lm_next.yq[kq]))
            end
            if has_k
                ck = w * k_eff
                j1 = lm_next.jinv[1][kq]; j2 = lm_next.jinv[2][kq]
                j3 = lm_next.jinv[3][kq]; j4 = lm_next.jinv[4][kq]
                for k in 1:nv
                    dxi = dxi_tab[k, kq]; deta = deta_tab[k, kq]
                    gx[k] = j1 * dxi + j2 * deta
                    gz[k] = j3 * dxi + j4 * deta
                end
                for l in 1:nv
                    wpl = wm * phi_tab[l, kq]
                    xl = gx[l]; zl = gz[l]
                    for k in 1:nv
                        Cce[k, l] += wpl * phi_tab[k, kq] + ck * (gx[k] * xl + gz[k] * zl)
                    end
                end
            else
                for l in 1:nv
                    wpl = wm * phi_tab[l, kq]
                    for k in 1:nv
                        Cce[k, l] += wpl * phi_tab[k, kq]
                    end
                end
            end
        end
    end
    return nothing
end

# Concrete-typed single-pass parallel kernel for `_ale_cg_advection`.
function _ale_cg_advection_kernel(
        g_cur::G0, g_next::G1, g_u::Gu, g_prev::Gp,
        sq::SemQuad, sq_next::SemQuad, sq_u::SemQuad, sq_prev::Any,
        lm_cur::Vector{MappedLeafMetric}, idx_cur::Vector{Int},
        lm_next::Vector{MappedLeafMetric}, idx_next::Vector{Int},
        lm_u::Vector{MappedLeafMetric}, idx_u::Vector{Int},
        lm_prev::Vector{MappedLeafMetric}, idx_prev::Vector{Int},
        ux::Vector{Float64}, uz::Vector{Float64},
        ux_prev::Any, uz_prev::Any,
        fd::FEData, phi_tab::Matrix{Float64},
        dxi_tab::Matrix{Float64}, deta_tab::Matrix{Float64},
        bmask::Vector{UInt8}, inv_dt::Float64,
        a_bdf::Float64, c_bdf::Float64, w_prev_f::Float64,
        use_paired_bdf2::Bool, has_prev_mesh::Bool,
        need_gal::Bool, need_con::Bool,
        rho_fun::R, cap_fn::C,
        fuse_ca::Float64, fuse_nu_ev::Any, fuse_kappa::Float64,
        nt::Int) where {G0<:AbstractGeometry,G1<:AbstractGeometry,
                        Gu<:AbstractGeometry,Gp,R,C}
    nl = length(sq.leaves)
    n = sq.p + 1
    nv = n * n
    nchunks = max(1, nt)
    IGs = need_gal ? Vector{Vector{Int}}(undef, nchunks) : Vector{Vector{Int}}()
    JGs = need_gal ? Vector{Vector{Int}}(undef, nchunks) : Vector{Vector{Int}}()
    VGs = need_gal ? Vector{Vector{Float64}}(undef, nchunks) : Vector{Vector{Float64}}()
    ICs = need_con ? Vector{Vector{Int}}(undef, nchunks) : Vector{Vector{Int}}()
    JCs = need_con ? Vector{Vector{Int}}(undef, nchunks) : Vector{Vector{Int}}()
    VCs = need_con ? Vector{Vector{Float64}}(undef, nchunks) : Vector{Vector{Float64}}()
    do_fuse = need_con && !need_gal && (fuse_ca != 0.0 || fuse_nu_ev !== nothing || fuse_kappa != 0.0)
    w_cur_f = use_paired_bdf2 ? a_bdf : 1.0
    has_cap = cap_fn !== nothing

    _par_for_chunks!(nl, nt) do tid, rng
        cnt = length(rng)
        cap = cnt * nv * nv
        IGb = need_gal ? (v = Int[]; sizehint!(v, cap); v) : Int[]
        JGb = need_gal ? (v = Int[]; sizehint!(v, cap); v) : Int[]
        VGb = need_gal ? (v = Float64[]; sizehint!(v, cap); v) : Float64[]
        ICb = need_con ? (v = Int[]; sizehint!(v, cap); v) : Int[]
        JCb = need_con ? (v = Int[]; sizehint!(v, cap); v) : Int[]
        VCb = need_con ? (v = Float64[]; sizehint!(v, cap); v) : Float64[]

        Cge = need_gal ? zeros(Float64, nv, nv) : Matrix{Float64}(undef, 0, 0)
        Cce = need_con ? zeros(Float64, nv, nv) : Matrix{Float64}(undef, 0, 0)
        gx = Vector{Float64}(undef, nv)
        gz = Vector{Float64}(undef, nv)
        phi_buf = has_cap ? Vector{Float64}(undef, nv) : Float64[]
        edge_ids = need_con ? Vector{Int}(undef, n) : Int[]
        phi_1d = need_con ? Vector{Float64}(undef, n) : Float64[]

        @inbounds for li in rng
            lf = sq.leaves[li]
            ids = sq.elem[lf]
            # 1. Fluid volume & boundary flux
            _ale_cg_leaf_fluid!(Cge, Cce, gx, gz, phi_buf, edge_ids, phi_1d,
                                g_u, sq_u, lm_u[idx_u[li]], lf, ids, li,
                                ux, uz, fd, phi_tab, dxi_tab, deta_tab,
                                bmask, w_cur_f, need_gal, need_con, rho_fun, cap_fn)
            if use_paired_bdf2
                sq_p = sq_prev::SemQuad
                _ale_cg_leaf_fluid!(Cge, Cce, gx, gz, phi_buf, edge_ids, phi_1d,
                                    g_prev, sq_p, lm_prev[idx_prev[li]], lf, ids, li,
                                    ux_prev::Vector{Float64}, uz_prev::Vector{Float64},
                                    fd, phi_tab, dxi_tab, deta_tab,
                                    bmask, w_prev_f, need_gal, need_con, rho_fun, cap_fn)
            end
            # 2. Moving-mesh interval(s)
            _ale_cg_leaf_mesh_interval!(Cge, Cce, phi_buf, edge_ids, phi_1d,
                                        g_cur, g_next, sq, sq_next,
                                        lm_cur[idx_cur[li]], lm_next[idx_next[li]],
                                        lf, ids, li, fd, phi_tab, dxi_tab, deta_tab,
                                        bmask, inv_dt, a_bdf, need_gal, need_con,
                                        rho_fun, cap_fn)
            if has_prev_mesh
                sq_p = sq_prev::SemQuad
                _ale_cg_leaf_mesh_interval!(Cge, Cce, phi_buf, edge_ids, phi_1d,
                                            g_prev, g_cur, sq_p, sq,
                                            lm_prev[idx_prev[li]], lm_cur[idx_cur[li]],
                                            lf, ids, li, fd, phi_tab, dxi_tab, deta_tab,
                                            bmask, inv_dt, -c_bdf, need_gal, need_con,
                                            rho_fun, cap_fn)
            end
            # 3. Optional fused `(ca * M_next + K_next)` for single-sparse conservative LHS
            if do_fuse
                ke = fuse_kappa + (fuse_nu_ev === nothing ? 0.0 : (fuse_nu_ev::Vector{Float64})[li])
                _ale_cg_leaf_fuse_mk!(Cce, gx, gz, lm_next[idx_next[li]], fd,
                                      phi_tab, dxi_tab, deta_tab,
                                      fuse_ca, ke, rho_fun)
            end
            if need_gal
                for l in 1:nv, k in 1:nv
                    v = Cge[k, l]
                    v != 0.0 && (push!(IGb, ids[k]); push!(JGb, ids[l]); push!(VGb, v))
                end
                fill!(Cge, 0.0)
            end
            if need_con
                for l in 1:nv, k in 1:nv
                    v = Cce[k, l]
                    v != 0.0 && (push!(ICb, ids[k]); push!(JCb, ids[l]); push!(VCb, v))
                end
                fill!(Cce, 0.0)
            end
        end
        if need_gal
            IGs[tid] = IGb; JGs[tid] = JGb; VGs[tid] = VGb
        end
        if need_con
            ICs[tid] = ICb; JCs[tid] = JCb; VCs[tid] = VCb
        end
    end

    N = sq.N
    C_gal = need_gal ? _ale_cg_merge_sparse(IGs, JGs, VGs, N) : spzeros(Float64, N, N)
    C_con = need_con ? _ale_cg_merge_sparse(ICs, JCs, VCs, N) : spzeros(Float64, N, N)
    return C_gal, C_con
end

# Assemble conservative/Galerkin/skew two-mesh ALE advection matrix `C_ale`
# pairing Piola-consistent fluid flux on `sq_u` (Omega^n) with exact 2-point
# tau-GL moving-mesh flux on `sq -> sq_next` (and `sq_prev -> sq` for BDF2).
# When `ux_prev, uz_prev` are provided on a 3-mesh BDF2 step, fluid fluxes are
# weighted by `a_bdf` on `(sq_u, u^n)` and `-c_bdf * (dt_prev/dt)` on
# `(sq_prev, u^{n-1})` (note `a_bdf - c_bdf * dt_prev / dt == 1`), achieving
# exact pairwise kinematic boundary-flux cancellation even on arbitrarily
# accelerating free surfaces (`V3-P1-05`).
function _ale_cg_advection(sq::SemQuad, sq_next::SemQuad, qt::Quadtree,
                           ux::Vector{Float64}, uz::Vector{Float64},
                           dt::Float64, advection::Symbol,
                           M_next::SparseMatrixCSC{Float64,Int},
                           M_cur::SparseMatrixCSC{Float64,Int};
                           sq_prev::Union{Nothing,SemQuad}=nothing,
                           M_prev::Union{Nothing,SparseMatrixCSC{Float64,Int}}=nothing,
                           sq_u::SemQuad=sq,
                           a_bdf::Float64=1.0,
                           c_bdf::Float64=0.0,
                           dt_prev::Float64=dt,
                           ux_prev::Union{Nothing,Vector{Float64}}=nothing,
                           uz_prev::Union{Nothing,Vector{Float64}}=nothing,
                           rho_fun::Union{Nothing,Function}=nothing,
                           cap_fn::Union{Nothing,Function}=nothing,
                           nthreads::Int=1,
                           fuse_mass_scale::Float64=0.0,
                           fuse_diff_leaf::Union{Nothing,Vector{Float64}}=nothing,
                           fuse_kappa::Float64=0.0)
    N = sq.N
    fd = make_fedata(sq.p, max(sq.p - 1, 1))
    nl = length(sq.leaves)
    nt = _par_thread_count(nthreads, nl)
    need_gal = (advection === :galerkin || advection === :skew)
    need_con = (advection === :conservative || advection === :skew)

    bmask = _semquad_boundary_face_mask(qt, sq)
    use_paired_bdf2 = (c_bdf != 0.0 && sq_prev !== nothing &&
                       ux_prev !== nothing && uz_prev !== nothing &&
                       length(ux_prev) == N && length(uz_prev) == N &&
                       dt_prev > 0.0)
    has_prev_mesh = (c_bdf != 0.0 && sq_prev !== nothing)
    w_prev_f = use_paired_bdf2 ? (-c_bdf * (dt_prev / dt)) : 0.0

    tab_cur = _geom_cache(sq.geom, sq, fd)
    tab_next = _geom_cache(sq_next.geom, sq_next, fd)
    lm_cur = _ensure_leaf_metrics!(tab_cur; nthreads=nt)::Vector{MappedLeafMetric}
    lm_next = _ensure_leaf_metrics!(tab_next; nthreads=nt)::Vector{MappedLeafMetric}
    idx_cur = Int[tab_cur.index[lf] for lf in sq.leaves]
    idx_next = Int[tab_next.index[lf] for lf in sq.leaves]

    if sq_u === sq
        lm_u = lm_cur; idx_u = idx_cur
    else
        tab_u = _geom_cache(sq_u.geom, sq_u, fd)
        lm_u = _ensure_leaf_metrics!(tab_u; nthreads=nt)::Vector{MappedLeafMetric}
        idx_u = Int[tab_u.index[lf] for lf in sq.leaves]
    end

    if has_prev_mesh || use_paired_bdf2
        sq_p = sq_prev::SemQuad
        tab_prev = _geom_cache(sq_p.geom, sq_p, fd)
        lm_prev = _ensure_leaf_metrics!(tab_prev; nthreads=nt)::Vector{MappedLeafMetric}
        idx_prev = Int[tab_prev.index[lf] for lf in sq.leaves]
        g_prev = sq_p.geom
    else
        lm_prev = lm_cur; idx_prev = idx_cur; g_prev = nothing
    end

    phi_tab, dxi_tab, deta_tab = _ale_cg_basis_tables(sq.p, fd)
    C_gal, C_con = _ale_cg_advection_kernel(
        sq.geom, sq_next.geom, sq_u.geom, g_prev,
        sq, sq_next, sq_u, sq_prev,
        lm_cur, idx_cur, lm_next, idx_next, lm_u, idx_u, lm_prev, idx_prev,
        ux, uz, ux_prev, uz_prev,
        fd, phi_tab, dxi_tab, deta_tab,
        bmask, 1.0 / dt, a_bdf, c_bdf, w_prev_f,
        use_paired_bdf2, has_prev_mesh, need_gal, need_con,
        rho_fun, cap_fn,
        fuse_mass_scale, fuse_diff_leaf, fuse_kappa, nt)

    if need_gal
        # Subtract exact discrete mass-rate `D_eff` so `(D_eff + C_gal) * 1 == 0` identically
        # on any smooth, spline, curved, or 2:1 AMR mesh!
        D_eff = (a_bdf / dt) * (M_next - M_cur)
        if c_bdf != 0.0 && M_prev !== nothing && sq_prev !== nothing
            D_eff = D_eff - (c_bdf / dt) * (M_cur - M_prev)
        end
        C_gal = C_gal - D_eff
    end
    if advection === :galerkin
        return C_gal
    elseif advection === :conservative
        return C_con
    else
        return 0.5 * (C_gal + C_con)
    end
end
