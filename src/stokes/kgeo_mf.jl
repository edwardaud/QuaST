# ============================================================================
# Stage U5: Matrix-free strain-rate tangent (Kgeo) and Drucker-Prager pressure
# tangent (Kp) operators for Newton-Krylov + GMG (Fraters et al. 2019).
# ============================================================================
#
# For a strain-rate- and/or pressure-dependent viscosity eta(T, edot, p), the
# velocity block of the Newton Jacobian is
#
#     K_tan(s) = K(eta) + s * K_geo(u, deta/dedot),
#
# where K_geo = sum_q w * gc_q * T_q * T_q', with
#     gc_q = d_a * (deta/dedot)_q / edot_q,
#     d_a  = spd_factor(eta_q, deta_q, edot_q, e_xx, e_zz, e_xz; safety)
#            (Fraters et al. 2019, GJI 218:873-894),
# and T_q v = e_xx dv_x/dx + e_zz dv_z/dz + e_xz (dv_x/dy + dv_z/dx).
#
# Rather than assembling sparse K_geo and K_p (and direct-factorising the
# saddle), this module stores the compact per-quadrature-point tangent data
# (4 floats per Gauss point) and applies K_geo * v, (K + s*K_geo) * v, and
# K_p * p matrix-free on both CartesianBox (`SemQuadKOp`) and mapped geometries
# (`SemQuadKOpMapped`, including PolarAnnulus), matching the sparse assembler to
# machine round-off (~1e-14).

"""
    SemQuadKGeoData

Precomputed per-quadrature-point data for the matrix-free strain-rate Jacobian
`K_geo` on either [`SemQuadKOp`](@ref) or [`SemQuadKOpMapped`](@ref):

- `gc`: tangent scalar `d_a * (deta/dedot) / edot` (including Fraters et al.
  2019 [`spd_factor`](@ref) when `geo_spd_safety > 0`), flattened in
  leaf-major order `(li - 1)*nq^2 + (qy - 1)*nq + qx`;
- `exx`, `ezz`, `exz`: base strain-rate components `(du_x/dx, du_z/dy,
  0.5*(du_x/dy + du_z/dx))` at each quadrature point;
- `has_geo`: `true` if any quadrature point has a nonzero `gc`.
"""
struct SemQuadKGeoData
    gc::Vector{Float64}
    exx::Vector{Float64}
    ezz::Vector{Float64}
    exz::Vector{Float64}
    ephi::Vector{Float64}
    has_geo::Bool
end

SemQuadKGeoData(gc::Vector{Float64}, exx::Vector{Float64},
                ezz::Vector{Float64}, exz::Vector{Float64},
                has_geo::Bool) =
    SemQuadKGeoData(gc, exx, ezz, exz, Float64[], has_geo)

"""
    semquad_kgeo_data(op::AnySemQuadKOp, u::AbstractVector{Float64},
                      geo_coef::Function;
                      etav=nothing, eta_fun=nothing,
                      geo_spd_safety::Float64=0.0) -> SemQuadKGeoData

Precompute the matrix-free strain-rate tangent data [`SemQuadKGeoData`](@ref)
from the base velocity `u` (length `2 * op.N`) and strain-rate derivative
closure `geo_coef(x, y, edot)`.  When `geo_spd_safety > 0`, applies the
Fraters et al. (2019) SPD stabilisation factor [`spd_factor`](@ref) using
`etav` (pre-sampled quadrature viscosity from `semquad_eta_field` /
`semquad_eta_lanes`) or `eta_fun(x, y)`.
"""
function semquad_kgeo_data(op::AnySemQuadKOp, u::AbstractVector{Float64},
                           geo_coef::Function;
                           etav=nothing,
                           eta_fun::Union{Nothing,Function}=nothing,
                           geo_spd_safety::Float64=0.0,
                           nthreads::Int=1)
    N = op.N
    length(u) == 2 * N || throw(ArgumentError(
        "u has $(length(u)) entries, expected 2*N = $(2 * N)"))
    n = op.n
    nq = op.nq
    nq2 = nq * nq
    nleaf = op.nleaf
    tot = nleaf * nq2
    gc = zeros(Float64, tot)
    exx = zeros(Float64, tot)
    ezz = zeros(Float64, tot)
    exz = zeros(Float64, tot)
    phi = op.phi
    dphi = op.dphi
    ids = op.ids
    eta_flat = etav isa SemQuadEtaLane ? etav.scalar : etav
    is_box = op isa SemQuadKOp
    is_axisym = !is_box && (op::SemQuadKOpMapped).axisym
    is_dev = op.deviatoric
    ephi_v = is_axisym ? zeros(Float64, tot) : Float64[]
    nt = _par_thread_count(nthreads, nleaf)
    chunk_nz = fill(false, nt)
    _par_for_chunks!(nleaf, nt) do b, rng
        ux_loc = zeros(Float64, n * n)
        uz_loc = zeros(Float64, n * n)
        local_nz = false
        @inbounds for li in rng
            for k in 1:(n * n)
                gid = ids[k, li]
                ux_loc[k] = u[gid]
                uz_loc[k] = u[N + gid]
            end
            ihx = is_box ? op.ihx[li] : 0.0
            ihy = is_box ? op.ihy[li] : 0.0
            base = (li - 1) * nq2
            for qy in 1:nq, qx in 1:nq
                idx = base + (qy - 1) * nq + qx
                ux_xi = 0.0; ux_et = 0.0
                uz_xi = 0.0; uz_et = 0.0
                ux_q = 0.0
                for j in 1:n
                    py = phi[j, qy]
                    dy = dphi[j, qy]
                    row = (j - 1) * n
                    for i in 1:n
                        k = row + i
                        px = phi[i, qx]
                        dx = dphi[i, qx]
                        uxk = ux_loc[k]
                        uzk = uz_loc[k]
                        ux_xi += uxk * dx * py
                        ux_et += uxk * px * dy
                        uz_xi += uzk * dx * py
                        uz_et += uzk * px * dy
                        is_axisym && (ux_q += uxk * px * py)
                    end
                end
                if is_box
                    duxdx = ux_xi * ihx
                    duxdy = ux_et * ihy
                    duzdx = uz_xi * ihx
                    duzdy = uz_et * ihy
                else
                    j11 = op.j11[idx]; j12 = op.j12[idx]
                    j21 = op.j21[idx]; j22 = op.j22[idx]
                    duxdx = j11 * ux_xi + j12 * ux_et
                    duxdy = j21 * ux_xi + j22 * ux_et
                    duzdx = j11 * uz_xi + j12 * uz_et
                    duzdy = j21 * uz_xi + j22 * uz_et
                end
                exd = duxdx
                ezd = duzdy
                exz_q = 0.5 * (duxdy + duzdx)
                ephi_q = is_axisym ? (ux_q / op.xq[idx]) : 0.0
                edot = sqrt(max(0.5 * (exd * exd + ezd * ezd + ephi_q * ephi_q +
                                       2.0 * exz_q * exz_q), 0.0))
                exx[idx] = exd
                ezz[idx] = ezd
                exz[idx] = exz_q
                is_axisym && (ephi_v[idx] = ephi_q)
                if edot > 0.0
                    xq = op.xq[idx]
                    yq = op.yq[idx]
                    deta_q = geo_coef(xq, yq, edot)
                    if deta_q != 0.0
                        d_a = 1.0
                        if geo_spd_safety > 0.0
                            etaq = eta_flat !== nothing ? eta_flat[idx] :
                                   (eta_fun !== nothing ? eta_fun(xq, yq) :
                                    throw(ArgumentError("geo_spd_safety > 0 requires etav or eta_fun")))
                            if is_dev
                                tr3 = (exd + ezd + ephi_q) * (1.0 / 3.0)
                                dxd = exd - tr3; dzd = ezd - tr3
                                dphi_d = is_axisym ? (ephi_q - tr3) : 0.0
                            else
                                dxd = exd; dzd = ezd; dphi_d = ephi_q
                            end
                            d_a = is_axisym ?
                                  _spd_factor_3d(etaq, deta_q, edot, exd, ezd, ephi_q, exz_q,
                                                 dxd, dzd, dphi_d, exz_q; safety=geo_spd_safety) :
                                  spd_factor(etaq, deta_q, edot, exd, ezd, exz_q,
                                             dxd, dzd, exz_q; safety=geo_spd_safety)
                        end
                        g_val = d_a * deta_q / edot
                        if g_val != 0.0
                            gc[idx] = g_val
                            local_nz = true
                        end
                    end
                end
            end
        end
        chunk_nz[b] = local_nz
    end
    return SemQuadKGeoData(gc, exx, ezz, exz, ephi_v, any(chunk_nz))
end

@inline function _semquad_apply_Kgeo_leaf!(ox_loc::AbstractVector{Float64},
                                           oz_loc::AbstractVector{Float64},
                                           vx_loc::Vector{Float64},
                                           vz_loc::Vector{Float64},
                                           li::Int, op::AnySemQuadKOp,
                                           geo::SemQuadKGeoData,
                                           v::AbstractVector{Float64},
                                           scale::Float64,
                                           transpose_mode::Bool)
    N = op.N
    n = op.n
    nq = op.nq
    nq2 = nq * nq
    nv = n * n
    phi = op.phi
    dphi = op.dphi
    gl_w = op.gl_w
    ids = op.ids
    gc = geo.gc
    exx = geo.exx
    ezz = geo.ezz
    exz = geo.exz
    ephi_v = geo.ephi
    is_box = op isa SemQuadKOp
    is_axisym = !is_box && (op::SemQuadKOpMapped).axisym && !isempty(ephi_v)
    @inbounds begin
        for k in 1:nv
            gid = ids[k, li]
            vx_loc[k] = v[gid]
            vz_loc[k] = v[N + gid]
        end
        fill!(ox_loc, 0.0)
        fill!(oz_loc, 0.0)
        ihx = is_box ? op.ihx[li] : 0.0
        ihy = is_box ? op.ihy[li] : 0.0
        wfac = is_box ? op.wfac[li] : 0.0
        base = (li - 1) * nq2
        for qy in 1:nq, qx in 1:nq
            idx = base + (qy - 1) * nq + qx
            g_q = gc[idx]
            g_q == 0.0 && continue
            vx_xi = 0.0; vx_et = 0.0
            vz_xi = 0.0; vz_et = 0.0
            vx_q = 0.0
            for j in 1:n
                py = phi[j, qy]
                dy = dphi[j, qy]
                row = (j - 1) * n
                for i in 1:n
                    k = row + i
                    px = phi[i, qx]
                    dx = dphi[i, qx]
                    vxk = vx_loc[k]
                    vzk = vz_loc[k]
                    vx_xi += vxk * dx * py
                    vx_et += vxk * px * dy
                    vz_xi += vzk * dx * py
                    vz_et += vzk * px * dy
                    is_axisym && (vx_q += vxk * px * py)
                end
            end
            if is_box
                vxx = vx_xi * ihx
                vxy = vx_et * ihy
                vzx = vz_xi * ihx
                vzy = vz_et * ihy
                w = wfac * gl_w[qx] * gl_w[qy]
            else
                j11 = op.j11[idx]; j12 = op.j12[idx]
                j21 = op.j21[idx]; j22 = op.j22[idx]
                vxx = j11 * vx_xi + j12 * vx_et
                vxy = j21 * vx_xi + j22 * vx_et
                vzx = j11 * vz_xi + j12 * vz_et
                vzy = j21 * vz_xi + j22 * vz_et
                w = op.detJ[idx] * gl_w[qx] * gl_w[qy]
            end
            ex = exx[idx]; ez = ezz[idx]; exz_q = exz[idx]
            invR = is_axisym ? (1.0 / op.xq[idx]) : 0.0
            ephi_q = is_axisym ? ephi_v[idx] : 0.0
            if transpose_mode && op.deviatoric
                tr3 = (ex + ez + ephi_q) * (1.0 / 3.0)
                t = (ex - tr3) * vxx + (ez - tr3) * vzy + exz_q * (vxy + vzx) +
                    (is_axisym ? (ephi_q - tr3) * (vx_q * invR) : 0.0)
                gam = (scale * g_q * w) * t
                fxx = gam * ex
                fzy = gam * ez
                fphi = is_axisym ? (gam * ephi_q * invR) : 0.0
            else
                t = ex * vxx + ez * vzy + exz_q * (vxy + vzx) +
                    (is_axisym ? ephi_q * (vx_q * invR) : 0.0)
                gam = (scale * g_q * w) * t
                if op.deviatoric
                    tr3 = (ex + ez + ephi_q) * (1.0 / 3.0)
                    fxx = gam * (ex - tr3)
                    fzy = gam * (ez - tr3)
                    fphi = is_axisym ? (gam * (ephi_q - tr3) * invR) : 0.0
                else
                    fxx = gam * ex
                    fzy = gam * ez
                    fphi = is_axisym ? (gam * ephi_q * invR) : 0.0
                end
            end
            fxy = gam * exz_q
            fzx = gam * exz_q
            if is_box
                s_x_xi = fxx * ihx
                s_x_et = fxy * ihy
                s_z_xi = fzx * ihx
                s_z_et = fzy * ihy
            else
                j11 = op.j11[idx]; j12 = op.j12[idx]
                j21 = op.j21[idx]; j22 = op.j22[idx]
                s_x_xi = fxx * j11 + fxy * j21
                s_x_et = fxx * j12 + fxy * j22
                s_z_xi = fzx * j11 + fzy * j21
                s_z_et = fzx * j12 + fzy * j22
            end
            for j in 1:n
                py = phi[j, qy]
                dy = dphi[j, qy]
                row = (j - 1) * n
                for i in 1:n
                    k = row + i
                    px = phi[i, qx]
                    dx = dphi[i, qx]
                    gxi = dx * py
                    geta = px * dy
                    ox_loc[k] += s_x_xi * gxi + s_x_et * geta +
                                 (is_axisym ? fphi * px * py : 0.0)
                    oz_loc[k] += s_z_xi * gxi + s_z_et * geta
                end
            end
        end
    end
    return nothing
end

function _semquad_apply_Kgeo_driver!(out::AbstractVector{Float64},
                                     op::AnySemQuadKOp,
                                     geo::SemQuadKGeoData,
                                     v::AbstractVector{Float64},
                                     scale::Float64,
                                     zero_out::Bool,
                                     nthreads::Int,
                                     transpose_mode::Bool)
    N = op.N
    length(v) == 2 * N || throw(ArgumentError(
        "v has $(length(v)) entries, expected 2*N = $(2 * N)"))
    length(out) == 2 * N || throw(ArgumentError(
        "out has $(length(out)) entries, expected 2*N = $(2 * N)"))
    zero_out && fill!(out, 0.0)
    (!geo.has_geo || scale == 0.0) && return out
    nleaf = op.nleaf
    nv = op.n * op.n
    ids = op.ids
    nt = _par_thread_count(nthreads, nleaf)
    if nt <= 1
        vx_s = zeros(Float64, nv)
        vz_s = zeros(Float64, nv)
        ox_s = zeros(Float64, nv)
        oz_s = zeros(Float64, nv)
        @inbounds for li in 1:nleaf
            _semquad_apply_Kgeo_leaf!(ox_s, oz_s, vx_s, vz_s, li,
                                      op, geo, v, scale, transpose_mode)
            for k in 1:nv
                gid = ids[k, li]
                out[gid] += ox_s[k]
                out[N + gid] += oz_s[k]
            end
        end
        return out
    end
    ox_all = Matrix{Float64}(undef, nv, nleaf)
    oz_all = Matrix{Float64}(undef, nv, nleaf)
    _par_for_chunks!(nleaf, nt) do _, rng
        local vx_t = zeros(Float64, nv)
        local vz_t = zeros(Float64, nv)
        @inbounds for li in rng
            _semquad_apply_Kgeo_leaf!(@view(ox_all[:, li]), @view(oz_all[:, li]),
                                      vx_t, vz_t, li, op, geo, v, scale,
                                      transpose_mode)
        end
    end
    @inbounds for li in 1:nleaf
        for k in 1:nv
            gid = ids[k, li]
            out[gid] += ox_all[k, li]
            out[N + gid] += oz_all[k, li]
        end
    end
    return out
end

"""
    semquad_apply_Kgeo!(out, op::AnySemQuadKOp, geo::SemQuadKGeoData, v;
                        scale=1.0, zero_out=true, nthreads=1)

Apply the unconstrained matrix-free strain-rate Jacobian `scale * K_geo * v`
on either [`SemQuadKOp`](@ref) (box) or [`SemQuadKOpMapped`](@ref) (mapped
geometry).  When `zero_out=false`, adds `scale * K_geo * v` in-place into
`out`.  With `nthreads > 1`, leaf evaluations run in parallel with a
deterministic serial leaf-order scatter (bitwise identical to `nthreads = 1`).
"""
function semquad_apply_Kgeo!(out::AbstractVector{Float64},
                             op::AnySemQuadKOp,
                             geo::SemQuadKGeoData,
                             v::AbstractVector{Float64};
                             scale::Float64=1.0,
                             zero_out::Bool=true,
                             nthreads::Int=1)
    return _semquad_apply_Kgeo_driver!(out, op, geo, v, scale, zero_out,
                                       nthreads, false)
end

"""
    semquad_apply_Kgeo_transpose!(out, op::AnySemQuadKOp, geo::SemQuadKGeoData, v;
                                  scale=1.0, zero_out=true, nthreads=1)

Apply the exact matrix-free transpose `scale * K_geo' * v` (identical to
`K_geo * v` when `op.deviatoric == false`, and swapping the deviatoric
projection between trial and test contractions when `op.deviatoric == true`).
"""
function semquad_apply_Kgeo_transpose!(out::AbstractVector{Float64},
                                       op::AnySemQuadKOp,
                                       geo::SemQuadKGeoData,
                                       v::AbstractVector{Float64};
                                       scale::Float64=1.0,
                                       zero_out::Bool=true,
                                       nthreads::Int=1)
    return _semquad_apply_Kgeo_driver!(out, op, geo, v, scale, zero_out,
                                       nthreads, true)
end

"""
    semquad_apply_Ktan_red!(out, op::AnySemQuadKOp, Cu, etav, geo, v, work;
                            scale=1.0, par=nothing)

Apply the constrained reduced Newton velocity tangent operator
`out .= Cu' * (K(etav) + scale * K_geo) * (Cu * v)` completely matrix-free.
When `geo === nothing || !geo.has_geo || scale == 0.0`, reduces directly to
the Picard velocity stiffness `Cu' * K * (Cu * v)`.
"""
function semquad_apply_Ktan_red!(out::Vector{Float64},
                                 op::AnySemQuadKOp,
                                 Cu::SparseMatrixCSC{Float64,Int},
                                 etav,
                                 geo::Union{Nothing,SemQuadKGeoData},
                                 v::AbstractVector{Float64},
                                 work::SemQuadKWork;
                                 scale::Float64=1.0,
                                 par::Union{Nothing,SemQuadKPar}=nothing)
    mul!(work.full, Cu, v)
    if par !== nothing
        _semquad_apply_K_raw_threaded!(work.op_out, op, etav, work.full, par)
    else
        _semquad_apply_K_raw!(work.op_out, op, etav, work.full, work)
    end
    if geo !== nothing && geo.has_geo && scale != 0.0
        semquad_apply_Kgeo!(work.op_out, op, geo, work.full;
                            scale=scale, zero_out=false)
    end
    mul!(out, transpose(Cu), work.op_out)
    return out
end

# ---------------------------------------------------------------------------
# Matrix-free Drucker-Prager pressure tangent `Kp` (internal Newton-MG helper)
# ---------------------------------------------------------------------------
struct SemQuadKpData
    dp_c::Vector{Float64}     # 2 * dp_coef(x, y, edot, p) at each Gauss point
    exx::Vector{Float64}
    ezz::Vector{Float64}
    exz::Vector{Float64}
    ephi::Vector{Float64}
    pids::Matrix{Int}         # npq x nleaf
    phi_p::Matrix{Float64}    # (q+1) x nq for SemQuad; empty for SemDGP
    sp_dgp::Union{Nothing,SemDGP}
    has_kp::Bool
end

function _semquad_kp_data(op::AnySemQuadKOp, sp::Union{SemQuad,SemDGP},
                          u::AbstractVector{Float64},
                          pfield::AbstractVector{Float64},
                          dp_coef::Function)
    N = op.N
    n = op.n
    nq = op.nq
    nq2 = nq * nq
    nleaf = op.nleaf
    is_dgp = sp isa SemDGP
    q1 = sp.p + 1
    npq = _pressure_nloc(sp)
    fd = make_fedata(op.p, sp.p)
    tot = nleaf * nq2
    dp_c = zeros(Float64, tot)
    exx = zeros(Float64, tot)
    ezz = zeros(Float64, tot)
    exz = zeros(Float64, tot)
    is_box = op isa SemQuadKOp
    is_axisym = !is_box && (op::SemQuadKOpMapped).axisym
    ephi_v = is_axisym ? zeros(Float64, tot) : Float64[]
    pids = Matrix{Int}(undef, npq, nleaf)
    for (li, lf) in enumerate(sp.leaves)
        p_ids = sp.elem[lf]
        for l in 1:npq
            pids[l, li] = p_ids[l]
        end
    end
    any_nz = false
    phi = op.phi
    dphi = op.dphi
    phi_p = is_dgp ? zeros(Float64, 0, 0) : fd.phi_p
    pvals = is_dgp ? Vector{Float64}(undef, npq) : Float64[]
    ids = op.ids
    ux_loc = zeros(Float64, n * n)
    uz_loc = zeros(Float64, n * n)
    p_loc = zeros(Float64, npq)
    @inbounds for li in 1:nleaf
        for k in 1:(n * n)
            gid = ids[k, li]
            ux_loc[k] = u[gid]
            uz_loc[k] = u[N + gid]
        end
        for l in 1:npq
            p_loc[l] = pfield[pids[l, li]]
        end
        ihx = is_box ? op.ihx[li] : 0.0
        ihy = is_box ? op.ihy[li] : 0.0
        xc = 0.0; yc = 0.0; inv_sx = 1.0; inv_sy = 1.0
        if is_dgp
            xc, yc = (sp::SemDGP).centers[li]
            sx, sy = (sp::SemDGP).scales[li]
            inv_sx = 1.0 / sx; inv_sy = 1.0 / sy
        end
        base = (li - 1) * nq2
        for qy in 1:nq, qx in 1:nq
            idx = base + (qy - 1) * nq + qx
            ux_xi = 0.0; ux_et = 0.0
            uz_xi = 0.0; uz_et = 0.0
            ux_q = 0.0
            for j in 1:n
                py = phi[j, qy]
                dy = dphi[j, qy]
                row = (j - 1) * n
                for i in 1:n
                    k = row + i
                    px = phi[i, qx]
                    dx = dphi[i, qx]
                    uxk = ux_loc[k]; uzk = uz_loc[k]
                    ux_xi += uxk * dx * py
                    ux_et += uxk * px * dy
                    uz_xi += uzk * dx * py
                    uz_et += uzk * px * dy
                    is_axisym && (ux_q += uxk * px * py)
                end
            end
            if is_box
                duxdx = ux_xi * ihx; duxdy = ux_et * ihy
                duzdx = uz_xi * ihx; duzdy = uz_et * ihy
            else
                j11 = op.j11[idx]; j12 = op.j12[idx]
                j21 = op.j21[idx]; j22 = op.j22[idx]
                duxdx = j11 * ux_xi + j12 * ux_et
                duxdy = j21 * ux_xi + j22 * ux_et
                duzdx = j11 * uz_xi + j12 * uz_et
                duzdy = j21 * uz_xi + j22 * uz_et
            end
            exd = duxdx; ezd = duzdy; exz_q = 0.5 * (duxdy + duzdx)
            ephi_q = is_axisym ? (ux_q / op.xq[idx]) : 0.0
            edot = sqrt(max(0.5 * (exd * exd + ezd * ezd + ephi_q * ephi_q +
                                   2.0 * exz_q * exz_q), 0.0))
            pq = 0.0
            if is_dgp
                _dgp_basis!(pvals, sp.p, (op.xq[idx] - xc) * inv_sx,
                            (op.yq[idx] - yc) * inv_sy)
                for l in 1:npq
                    pq += p_loc[l] * pvals[l]
                end
            else
                for b in 1:q1
                    pb = phi_p[b, qy]
                    rowp = (b - 1) * q1
                    for a in 1:q1
                        pq += p_loc[rowp + a] * phi_p[a, qx] * pb
                    end
                end
            end
            cval = dp_coef(op.xq[idx], op.yq[idx], edot, pq)
            exx[idx] = exd
            ezz[idx] = ezd
            exz[idx] = exz_q
            is_axisym && (ephi_v[idx] = ephi_q)
            if cval != 0.0
                dp_c[idx] = 2.0 * cval
                any_nz = true
            end
        end
    end
    return SemQuadKpData(dp_c, exx, ezz, exz, ephi_v, pids, phi_p,
                         is_dgp ? sp : nothing, any_nz)
end

function _semquad_apply_Kp_red!(out_u::AbstractVector{Float64},
                                op::AnySemQuadKOp,
                                Cu::SparseMatrixCSC{Float64,Int},
                                Cp::SparseMatrixCSC{Float64,Int},
                                kp::SemQuadKpData,
                                xp::AbstractVector{Float64};
                                zero_out::Bool=true)
    zero_out && fill!(out_u, 0.0)
    kp.has_kp || return out_u
    pfull = Cp * xp
    N = op.N
    n = op.n
    nq = op.nq
    nq2 = nq * nq
    nleaf = op.nleaf
    sp_dgp = kp.sp_dgp
    is_dgp = sp_dgp !== nothing
    q1 = is_dgp ? 0 : size(kp.phi_p, 1)
    npq = size(kp.pids, 1)
    phi = op.phi
    dphi = op.dphi
    phi_p = kp.phi_p
    gl_w = op.gl_w
    ids = op.ids
    pids = kp.pids
    dp_c = kp.dp_c
    exx = kp.exx
    ezz = kp.ezz
    exz = kp.exz
    ephi_v = kp.ephi
    is_box = op isa SemQuadKOp
    is_axisym = !is_box && (op::SemQuadKOpMapped).axisym && !isempty(ephi_v)
    nv = n * n
    full_u = zeros(Float64, 2 * N)
    p_loc = zeros(Float64, npq)
    pvals = is_dgp ? Vector{Float64}(undef, npq) : Float64[]
    ox_loc = zeros(Float64, nv)
    oz_loc = zeros(Float64, nv)
    @inbounds for li in 1:nleaf
        for l in 1:npq
            p_loc[l] = pfull[pids[l, li]]
        end
        fill!(ox_loc, 0.0)
        fill!(oz_loc, 0.0)
        ihx = is_box ? op.ihx[li] : 0.0
        ihy = is_box ? op.ihy[li] : 0.0
        wfac = is_box ? op.wfac[li] : 0.0
        xc = 0.0; yc = 0.0; inv_sx = 1.0; inv_sy = 1.0
        if is_dgp
            dgp = sp_dgp::SemDGP
            xc, yc = dgp.centers[li]
            sx, sy = dgp.scales[li]
            inv_sx = 1.0 / sx; inv_sy = 1.0 / sy
        end
        base = (li - 1) * nq2
        for qy in 1:nq, qx in 1:nq
            idx = base + (qy - 1) * nq + qx
            c2 = dp_c[idx]
            c2 == 0.0 && continue
            pq = 0.0
            if is_dgp
                _dgp_basis!(pvals, (sp_dgp::SemDGP).p,
                            (op.xq[idx] - xc) * inv_sx,
                            (op.yq[idx] - yc) * inv_sy)
                for l in 1:npq
                    pq += p_loc[l] * pvals[l]
                end
            else
                for b in 1:q1
                    pb = phi_p[b, qy]
                    rowp = (b - 1) * q1
                    for a in 1:q1
                        pq += p_loc[rowp + a] * phi_p[a, qx] * pb
                    end
                end
            end
            w = (is_box ? wfac : op.detJ[idx]) * gl_w[qx] * gl_w[qy]
            fac = c2 * pq * w
            ex = exx[idx]; ez = ezz[idx]; exz_q = exz[idx]
            invR = is_axisym ? (1.0 / op.xq[idx]) : 0.0
            ephi_q = is_axisym ? ephi_v[idx] : 0.0
            if op.deviatoric
                tr3 = (ex + ez + ephi_q) * (1.0 / 3.0)
                fxx = fac * (ex - tr3)
                fzy = fac * (ez - tr3)
                fphi = is_axisym ? (fac * (ephi_q - tr3) * invR) : 0.0
            else
                fxx = fac * ex
                fzy = fac * ez
                fphi = is_axisym ? (fac * ephi_q * invR) : 0.0
            end
            fxy = fac * exz_q
            fzx = fac * exz_q
            if is_box
                s_x_xi = fxx * ihx; s_x_et = fxy * ihy
                s_z_xi = fzx * ihx; s_z_et = fzy * ihy
            else
                j11 = op.j11[idx]; j12 = op.j12[idx]
                j21 = op.j21[idx]; j22 = op.j22[idx]
                s_x_xi = fxx * j11 + fxy * j21
                s_x_et = fxx * j12 + fxy * j22
                s_z_xi = fzx * j11 + fzy * j21
                s_z_et = fzx * j12 + fzy * j22
            end
            for j in 1:n
                py = phi[j, qy]
                dy = dphi[j, qy]
                row = (j - 1) * n
                for i in 1:n
                    k = row + i
                    px = phi[i, qx]
                    dx = dphi[i, qx]
                    gxi = dx * py
                    geta = px * dy
                    ox_loc[k] += s_x_xi * gxi + s_x_et * geta +
                                 (is_axisym ? fphi * px * py : 0.0)
                    oz_loc[k] += s_z_xi * gxi + s_z_et * geta
                end
            end
        end
        for k in 1:nv
            gid = ids[k, li]
            full_u[gid] += ox_loc[k]
            full_u[N + gid] += oz_loc[k]
        end
    end
    if zero_out
        mul!(out_u, transpose(Cu), full_u)
    else
        out_u .+= transpose(Cu) * full_u
    end
    return out_u
end
