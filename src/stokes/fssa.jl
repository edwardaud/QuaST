# Stage V4 / W4: Implicit Free-Surface Stabilization Algorithm (FSSA; Kaus et al.
# 2010, PEPI 181:12-23; Rose et al. 2017, PEPI 262:90-100), ALE kinematic
# free-surface update / 2-D mesh velocity operators, surface erosion/deposition
# processes (Roering et al. 1999; Braun & Willett 2013), and water/ice surface
# load models for both `FreeSurfaceBox` and `FreeSurfaceAnnulus`.
#
# Physical free-surface condition on top/outer boundary (outward normal `n`
# pointing upward/outward):
#
#     sigma_dyn . n = -gamma_top * h * n - p_load * n,
#
# and on a movable bottom/inner boundary (outward normal `n` pointing
# downward/inward):
#
#     sigma_dyn . n = +gamma_bot * b * n - p_load_bot * n.
#
# Substituting the implicit kinematic update `h^{n+1} = h^n + theta*dt*(u.n)/|n_r|`
# (exact for arbitrary finite slope on both Cartesian boxes and polar annuli)
# moves the symmetric positive semi-definite boundary stiffness
#
#     K_fs(u, v) = +theta * dt * int_{Gamma_fs} gamma_eff(x, y) * (u.n)(v.n) / |n_r| dS
#
# onto the Stokes LHS, while the explicit surface restoring traction enters the
# normal traction RHS load `wall_tn`.  `K_fs` is strictly symmetric positive
# semi-definite (SPD-compatible with GMG, CG, Cholesky, and Newton-MG),
# eliminates the "drunken sailor" instability for arbitrarily large
# `dt / tau_rlx >> 1`, and vanishes identically for steady tangential flow
# (`u . n = 0`) along sloped topography.

# ---------------------------------------------------------------------------
# 1. Surface load models & surface processes (Stage W4)
# ---------------------------------------------------------------------------

"""
    WaterLoadModel(gamma_water; y_sea=0.0)

Hydrostatic ocean/water-column loading model on a free surface (Crameri et al.
2012; Rose et al. 2017): wherever surface elevation `h < y_sea`, the water
column of depth `y_sea - h` exerts compressive normal stress
`p_water = gamma_water * (y_sea - h)` (in the same stress/length units as
`fs_gamma_top`), reducing the effective restoring contrast below sea level from
`gamma_top` to `max(gamma_top - gamma_water, 0)` in both the explicit traction
and the implicit FSSA tangent matrix.
"""
struct WaterLoadModel
    gamma_water::Float64
    y_sea::Float64

    function WaterLoadModel(gamma_water::Real; y_sea::Real=0.0)
        gw = Float64(gamma_water)
        ys = Float64(y_sea)
        isfinite(gw) && gw >= 0.0 ||
            throw(ArgumentError("WaterLoadModel: gamma_water must be finite and >= 0 (got $gamma_water)"))
        isfinite(ys) ||
            throw(ArgumentError("WaterLoadModel: y_sea must be finite (got $y_sea)"))
        return new(gw, ys)
    end
end

"""
    AbstractSurfaceProcess

Abstract supertype for 1-D surface erosion/deposition models coupled into
[`advance_free_surface`](@ref) and [`run_semquad_simulation`](@ref) via
`surface_process` / `fs_surface_process`.  Built-in subtypes:
- [`NonlinearHillslopeProcess`](@ref) (Roering et al. 1999 critical-slope hillslope diffusion),
- [`FluvialPelagicProcess`](@ref) (Braun & Willett 2013 implicit stream-power incision + marine pelagic sedimentation).
"""
abstract type AbstractSurfaceProcess end

"""
    NonlinearHillslopeProcess(kappa0, Sc; max_picard=12, tol=1e-10, eps_min=1e-3)

Critical-slope nonlinear hillslope diffusion model (Roering, Kirchner &
Dietrich 1999, *Water Resour. Res.* 35:853–870):

    dh/dt = d/ds [ kappa0 / max(1 - (dh/ds / Sc)^2, eps_min) * dh/ds ],

discretised by an unconditionally stable, strictly volume-conserving implicit
finite-volume Picard solver (homogeneous zero-flux walls on bounded profiles;
periodic wrap-around on closed rings).  Reduces identically to linear surface
diffusion `kappa0 * d^2h/ds^2` as `|dh/ds| << Sc`.
"""
struct NonlinearHillslopeProcess <: AbstractSurfaceProcess
    kappa0::Float64
    Sc::Float64
    max_picard::Int
    tol::Float64
    eps_min::Float64

    function NonlinearHillslopeProcess(kappa0::Real, Sc::Real;
                                       max_picard::Integer=12,
                                       tol::Real=1.0e-10,
                                       eps_min::Real=1.0e-3)
        k0 = Float64(kappa0)
        sc = Float64(Sc)
        mp = Int(max_picard)
        tl = Float64(tol)
        em = Float64(eps_min)
        isfinite(k0) && k0 >= 0.0 ||
            throw(ArgumentError("NonlinearHillslopeProcess: kappa0 must be finite and >= 0 (got $kappa0)"))
        isfinite(sc) && sc > 0.0 ||
            throw(ArgumentError("NonlinearHillslopeProcess: Sc must be finite and > 0 (got $Sc)"))
        mp >= 1 ||
            throw(ArgumentError("NonlinearHillslopeProcess: max_picard must be >= 1 (got $max_picard)"))
        isfinite(tl) && tl > 0.0 ||
            throw(ArgumentError("NonlinearHillslopeProcess: tol must be finite and > 0 (got $tol)"))
        isfinite(em) && 0.0 < em <= 1.0 ||
            throw(ArgumentError("NonlinearHillslopeProcess: eps_min must be in (0, 1] (got $eps_min)"))
        return new(k0, sc, mp, tl, em)
    end
end

"""
    FluvialPelagicProcess(; K_sp=0.0, m_sp=0.5, n_sp=1.0, y_sea=0.0,
                          S_pelagic=0.0, kappa_subaerial=0.0,
                          kappa_marine=0.0)

Coupled subaerial fluvial incision + marine pelagic sedimentation and
diffusion surface process model (Whipple & Tucker 1999; Braun & Willett 2013):
- Above `y_sea`: steepest-descent upstream drainage area `A(s)` with
  unconditionally stable implicit stream-power incision
  `dh/dt = -K_sp * A^m_sp * |dh/ds|^n_sp` (clamped at receiver / sea level)
  and subaerial hillslope diffusion `kappa_subaerial`.
- Below `y_sea`: marine pelagic sedimentation `S_pelagic` filling accommodation
  space up to `y_sea` plus marine diffusion `kappa_marine`.
"""
struct FluvialPelagicProcess <: AbstractSurfaceProcess
    K_sp::Float64
    m_sp::Float64
    n_sp::Float64
    y_sea::Float64
    S_pelagic::Float64
    kappa_subaerial::Float64
    kappa_marine::Float64

    function FluvialPelagicProcess(; K_sp::Real=0.0, m_sp::Real=0.5,
                                   n_sp::Real=1.0, y_sea::Real=0.0,
                                   S_pelagic::Real=0.0,
                                   kappa_subaerial::Real=0.0,
                                   kappa_marine::Real=0.0)
        k = Float64(K_sp); m = Float64(m_sp); n = Float64(n_sp)
        ys = Float64(y_sea); sp = Float64(S_pelagic)
        ks = Float64(kappa_subaerial); km = Float64(kappa_marine)
        isfinite(k) && k >= 0.0 ||
            throw(ArgumentError("FluvialPelagicProcess: K_sp must be finite and >= 0 (got $K_sp)"))
        isfinite(m) && m >= 0.0 ||
            throw(ArgumentError("FluvialPelagicProcess: m_sp must be finite and >= 0 (got $m_sp)"))
        isfinite(n) && n > 0.0 ||
            throw(ArgumentError("FluvialPelagicProcess: n_sp must be finite and > 0 (got $n_sp)"))
        isfinite(ys) ||
            throw(ArgumentError("FluvialPelagicProcess: y_sea must be finite (got $y_sea)"))
        isfinite(sp) && sp >= 0.0 ||
            throw(ArgumentError("FluvialPelagicProcess: S_pelagic must be finite and >= 0 (got $S_pelagic)"))
        isfinite(ks) && ks >= 0.0 ||
            throw(ArgumentError("FluvialPelagicProcess: kappa_subaerial must be finite and >= 0 (got $kappa_subaerial)"))
        isfinite(km) && km >= 0.0 ||
            throw(ArgumentError("FluvialPelagicProcess: kappa_marine must be finite and >= 0 (got $kappa_marine)"))
        return new(k, m, n, ys, sp, ks, km)
    end
end

# Helper: conservative implicit FV diffusion with face diffusivities `D_face`
# on bounded (`periodic=false`) or closed-ring (`periodic=true`) 1-D grid `s`.
function _fs_fv_diffuse_1d(s::Vector{Float64}, h0::Vector{Float64},
                           D_face::Vector{Float64}, dt::Float64;
                           periodic::Bool=false)
    m = length(s)
    if !periodic
        a = zeros(Float64, m - 1)
        b = ones(Float64, m)
        c = zeros(Float64, m - 1)
        w = Vector{Float64}(undef, m)
        @inbounds begin
            w[1] = 0.5 * (s[2] - s[1])
            for i in 2:(m - 1)
                w[i] = 0.5 * (s[i + 1] - s[i - 1])
            end
            w[m] = 0.5 * (s[m] - s[m - 1])
            for i in 1:(m - 1)
                cf = dt * D_face[i] / (s[i + 1] - s[i])
                b[i] += cf / w[i]
                c[i] -= cf / w[i]
                b[i + 1] += cf / w[i + 1]
                a[i] -= cf / w[i + 1]
            end
        end
        return _fs_tridiag_solve(a, b, c, h0)
    else
        mu = m - 1
        a = zeros(Float64, mu - 1)
        b = ones(Float64, mu)
        c = zeros(Float64, mu - 1)
        w = Vector{Float64}(undef, mu)
        @inbounds begin
            ds_last = s[m] - s[mu]
            w[1] = 0.5 * ((s[2] - s[1]) + ds_last)
            for i in 2:mu
                w[i] = 0.5 * ((s[i + 1] - s[i]) + (s[i] - s[i - 1]))
            end
            for i in 1:(mu - 1)
                cf = dt * D_face[i] / (s[i + 1] - s[i])
                b[i] += cf / w[i]
                c[i] -= cf / w[i]
                b[i + 1] += cf / w[i + 1]
                a[i] -= cf / w[i + 1]
            end
            # Wrap face between node `mu` and node `1` (length `s[m] - s[mu]`)
            cf_w = dt * D_face[mu] / ds_last
            b[mu] += cf_w / w[mu]
            c_wrap = -cf_w / w[mu]
            b[1] += cf_w / w[1]
            a_wrap = -cf_w / w[1]
        end
        rhs_u = h0[1:mu]
        h_u = _fs_cyclic_tridiag_solve(a, b, c, rhs_u, a_wrap, c_wrap)
        h_out = Vector{Float64}(undef, m)
        @inbounds for i in 1:mu
            h_out[i] = h_u[i]
        end
        h_out[m] = h_u[1]
        return h_out
    end
end

function _apply_surface_process(sp::NonlinearHillslopeProcess,
                                s::Vector{Float64}, h::Vector{Float64},
                                dt::Float64; periodic::Bool=false)
    (dt <= 0.0 || sp.kappa0 == 0.0) && return copy(h)
    m = length(s)
    nfaces = m - 1
    D_face = Vector{Float64}(undef, nfaces)
    inv_Sc2 = 1.0 / (sp.Sc * sp.Sc)
    h_cur = copy(h)
    for _ in 1:sp.max_picard
        @inbounds for i in 1:nfaces
            slope = (h_cur[i + 1] - h_cur[i]) / (s[i + 1] - s[i])
            denom = max(1.0 - slope * slope * inv_Sc2, sp.eps_min)
            D_face[i] = sp.kappa0 / denom
        end
        h_next = _fs_fv_diffuse_1d(s, h, D_face, dt; periodic=periodic)
        diff = 0.0
        scale = 1.0
        @inbounds for i in 1:m
            d = abs(h_next[i] - h_cur[i])
            d > diff && (diff = d)
            a = abs(h_next[i])
            a > scale && (scale = a)
        end
        h_cur = h_next
        diff <= sp.tol * scale && break
    end
    return h_cur
end

function _apply_surface_process(sp::FluvialPelagicProcess,
                                s::Vector{Float64}, h::Vector{Float64},
                                dt::Float64; periodic::Bool=false)
    dt <= 0.0 && return copy(h)
    m = length(s)
    mu = periodic ? (m - 1) : m
    h_cur = copy(h)

    # 1. Marine pelagic sedimentation below `y_sea` (never overshoots `y_sea`)
    if sp.S_pelagic > 0.0
        fill_dz = sp.S_pelagic * dt
        @inbounds for i in 1:mu
            if h_cur[i] < sp.y_sea
                h_cur[i] = min(sp.y_sea, h_cur[i] + fill_dz)
            end
        end
        periodic && (h_cur[m] = h_cur[1])
    end

    # 2. Implicit Braun & Willett (2013) stream-power incision above `y_sea`
    if sp.K_sp > 0.0
        w = Vector{Float64}(undef, mu)
        @inbounds if periodic
            w[1] = 0.5 * ((s[2] - s[1]) + (s[m] - s[mu]))
            for i in 2:mu
                w[i] = 0.5 * ((s[i + 1] - s[i]) + (s[i] - s[i - 1]))
            end
        else
            w[1] = 0.5 * (s[2] - s[1])
            for i in 2:(mu - 1)
                w[i] = 0.5 * (s[i + 1] - s[i - 1])
            end
            w[mu] = 0.5 * (s[mu] - s[mu - 1])
        end
        rec = zeros(Int, mu)
        ds_rec = zeros(Float64, mu)
        @inbounds for i in 1:mu
            hi = h_cur[i]
            hi > sp.y_sea || continue
            il = i > 1 ? (i - 1) : (periodic ? mu : 0)
            ir = i < mu ? (i + 1) : (periodic ? 1 : 0)
            dsl = i > 1 ? (s[i] - s[i - 1]) : (periodic ? (s[m] - s[mu]) : 0.0)
            dsr = i < mu ? (s[i + 1] - s[i]) : (periodic ? (s[m] - s[mu]) : 0.0)
            best_slope = 0.0
            best_nb = 0
            best_ds = 0.0
            if il > 0
                sl = (hi - h_cur[il]) / dsl
                if sl > best_slope
                    best_slope = sl; best_nb = il; best_ds = dsl
                end
            end
            if ir > 0
                sr = (hi - h_cur[ir]) / dsr
                if sr > best_slope
                    best_slope = sr; best_nb = ir; best_ds = dsr
                end
            end
            rec[i] = best_nb
            ds_rec[i] = best_ds
        end
        # Upstream drainage area accumulated in descending elevation order
        order_desc = sortperm(@view h_cur[1:mu]; rev=true)
        A = copy(w)
        @inbounds for i in order_desc
            r = rec[i]
            r > 0 && (A[r] += A[i])
        end
        # Implicit stream-power solve in ascending elevation order (base -> ridge)
        h_inc = copy(h_cur)
        @inbounds for idx in mu:-1:1
            i = order_desc[idx]
            r = rec[i]
            r == 0 && continue
            hi = h_cur[i]
            hi > sp.y_sea || continue
            h_base = max(h_inc[r], sp.y_sea)
            hi <= h_base && continue
            C = dt * sp.K_sp * (A[i]^sp.m_sp) / (ds_rec[i]^sp.n_sp)
            if abs(sp.n_sp - 1.0) <= 1.0e-14
                h_inc[i] = (hi + C * h_base) / (1.0 + C)
            else
                # Safeguarded Newton on strictly monotone g(d) = d + C*d^n - d0 = 0
                d0 = hi - h_base
                lo = 0.0
                hi_b = d0
                d = d0 / (1.0 + C * d0^(sp.n_sp - 1.0))
                d = clamp(d, 0.0, d0)
                for _ in 1:16
                    dn = d^sp.n_sp
                    fval = d + C * dn - d0
                    abs(fval) <= 1.0e-13 * max(1.0, d0) && break
                    if fval < 0.0
                        lo = d
                    else
                        hi_b = d
                    end
                    df = 1.0 + C * sp.n_sp * (d > 0.0 ? d^(sp.n_sp - 1.0) : 0.0)
                    d_new = df > 0.0 ? (d - fval / df) : 0.5 * (lo + hi_b)
                    if d_new <= lo || d_new >= hi_b
                        d_new = 0.5 * (lo + hi_b)
                    end
                    d = d_new
                end
                h_inc[i] = h_base + d
            end
        end
        periodic && (h_inc[m] = h_inc[1])
        h_cur = h_inc
    end

    # 3. Subaerial / marine conservative implicit diffusion
    if sp.kappa_subaerial > 0.0 || sp.kappa_marine > 0.0
        nfaces = m - 1
        D_face = Vector{Float64}(undef, nfaces)
        @inbounds for i in 1:nfaces
            hmid = 0.5 * (h_cur[i] + h_cur[i + 1])
            D_face[i] = hmid >= sp.y_sea ? sp.kappa_subaerial : sp.kappa_marine
        end
        h_cur = _fs_fv_diffuse_1d(s, h_cur, D_face, dt; periodic=periodic)
    end
    return h_cur
end

# ---------------------------------------------------------------------------
# 2. Implicit FSSA velocity boundary stiffness (Box & Annulus, scalar/func gamma)
# ---------------------------------------------------------------------------

@inline function _fssa_eval_gamma(gval::Float64, x::Float64, y::Float64)
    return gval
end
@inline function _fssa_eval_gamma(gfun::Function, x::Float64, y::Float64)
    v = Float64(gfun(x, y))
    isfinite(v) && v >= 0.0 ||
        throw(ArgumentError("assemble_semquad_fssa: gamma(x, y) must be finite and >= 0 (got $v at ($x, $y))"))
    return v
end

"""
    assemble_semquad_fssa(ss, qt; gamma_top=0.0, gamma_bot=0.0, theta_dt=0.0)
        -> SparseMatrixCSC{Float64,Int}

Assemble the symmetric positive semi-definite implicit Free-Surface
Stabilization Algorithm (FSSA; Kaus et al. 2010; Rose et al. 2017) velocity
boundary matrix on the full unconstrained velocity space (`2*Nu x 2*Nu`):

    K_fs(u, v) = theta_dt * int_{Gamma} gamma(x, y) * (u.n)(v.n) / max(|n_up|, 1e-12) dS,

summed over the top/outer (`:yplus` on boxes, `:xplus` on [`FreeSurfaceAnnulus`](@ref),
with `gamma_top`) and/or bottom/inner (`:yminus` on boxes, `:xminus` on
[`FreeSurfaceAnnulus`](@ref), with `gamma_bot`) domain boundaries.  `gamma_top`
and `gamma_bot` may be non-negative real scalars or closures `(x, y) -> Float64`
(e.g. spatially varying effective buoyancy contrast under [`WaterLoadModel`](@ref)).
Returns an all-zero sparse matrix of size `(2*Nu, 2*Nu)` when `theta_dt == 0`
or both restoring coefficients vanish.
"""
function assemble_semquad_fssa(ss::SemStokes, qt::Quadtree;
                               gamma_top::Union{Real,Function}=0.0,
                               gamma_bot::Union{Real,Function}=0.0,
                               theta_dt::Real=0.0)
    gt = gamma_top isa Function ? gamma_top : Float64(gamma_top)
    gb = gamma_bot isa Function ? gamma_bot : Float64(gamma_bot)
    tdt = Float64(theta_dt)
    if !(gt isa Function)
        isfinite(gt) && gt >= 0.0 ||
            throw(ArgumentError("gamma_top must be finite and >= 0 (got $gt)"))
    end
    if !(gb isa Function)
        isfinite(gb) && gb >= 0.0 ||
            throw(ArgumentError("gamma_bot must be finite and >= 0 (got $gb)"))
    end
    isfinite(tdt) && tdt >= 0.0 ||
        throw(ArgumentError("theta_dt must be finite and >= 0 (got $tdt)"))
    su = ss.su
    nu = su.N
    Nu2 = 2 * nu
    has_top = (gt isa Function) || (gt > 0.0)
    has_bot = (gb isa Function) || (gb > 0.0)
    if tdt == 0.0 || (!has_top && !has_bot)
        return spzeros(Float64, Nu2, Nu2)
    end
    g = su.geom
    is_ann = g isa FreeSurfaceAnnulus || g isa PolarAnnulus
    n = su.p + 1
    fd = make_fedata(su.p, ss.q)
    phi = fd.phi_v
    nq = fd.nq
    bmask = _semquad_boundary_face_mask(qt, su)
    leaves = su.leaves

    I_idx = Int[]
    J_idx = Int[]
    V_val = Float64[]
    fnodes = Vector{Int}(undef, n)

    bot_slot = is_ann ? 1 : 3
    top_slot = is_ann ? 2 : 4
    bot_side = is_ann ? :xminus : :yminus
    top_side = is_ann ? :xplus : :yplus

    @inbounds for it in eachindex(leaves)
        b = 4 * (it - 1)
        do_bot = has_bot && bmask[b + bot_slot] != 0x00
        do_top = has_top && bmask[b + top_slot] != 0x00
        (do_bot || do_top) || continue
        lf = leaves[it]
        uids = su.elem[lf]
        for pass in 1:2
            if pass == 1
                do_bot || continue
                side = bot_side
                gam_src = gb
                if is_ann
                    for j in 1:n
                        fnodes[j] = uids[(j - 1) * n + 1]
                    end
                else
                    for i in 1:n
                        fnodes[i] = uids[i]
                    end
                end
            else
                do_top || continue
                side = top_side
                gam_src = gt
                if is_ann
                    for j in 1:n
                        fnodes[j] = uids[(j - 1) * n + n]
                    end
                else
                    off = (n - 1) * n
                    for i in 1:n
                        fnodes[i] = uids[off + i]
                    end
                end
            end
            fm = face_metric(g, su, lf, side, fd)
            for q in 1:nq
                xq, yq = face_point(fm, q)
                gam = _fssa_eval_gamma(gam_src, xq, yq)
                gam == 0.0 && continue
                wt = face_weight(fm, fd, q)
                nx_, ny_ = face_normal(fm, q)
                n_up = if is_ann
                    r_q = max(hypot(xq, yq), 1.0e-30)
                    (xq * nx_ + yq * ny_) / r_q
                else
                    ny_
                end
                inv_nup = 1.0 / max(abs(n_up), 1.0e-12)
                fac = tdt * gam * wt * inv_nup
                cxx = fac * nx_ * nx_
                cxz = fac * nx_ * ny_
                czz = fac * ny_ * ny_
                for b_i in 1:n
                    gb_id = fnodes[b_i]
                    pb = phi[b_i, q]
                    for a_i in 1:n
                        ga_id = fnodes[a_i]
                        pab = phi[a_i, q] * pb
                        if cxx != 0.0
                            push!(I_idx, ga_id); push!(J_idx, gb_id); push!(V_val, cxx * pab)
                        end
                        if cxz != 0.0
                            push!(I_idx, ga_id); push!(J_idx, nu + gb_id); push!(V_val, cxz * pab)
                            push!(I_idx, nu + ga_id); push!(J_idx, gb_id); push!(V_val, cxz * pab)
                        end
                        if czz != 0.0
                            push!(I_idx, nu + ga_id); push!(J_idx, nu + gb_id); push!(V_val, czz * pab)
                        end
                    end
                end
            end
        end
    end
    Kfs = sparse(I_idx, J_idx, V_val, Nu2, Nu2)
    return SparseMatrixCSC{Float64,Int}(0.5 * (Kfs + sparse(transpose(Kfs))))
end

# ---------------------------------------------------------------------------
# 3. Kinematic free-surface updates (FreeSurfaceBox & FreeSurfaceAnnulus)
# ---------------------------------------------------------------------------

# Sample `(ux, uz)` on `sq` along logical wall `T_val` (`1.0` for top, `0.0` for
# bottom) at horizontal coordinates `xs in [0, Lx]` using exact logical leaf
# descent and 1-D GLL Lagrange interpolation on the boundary edge.
function _fs_sample_wall_velocity(sq::SemQuad, ux::Vector{Float64},
                                  uz::Vector{Float64}, xs::Vector{Float64},
                                  T_val::Float64)
    n = sq.p + 1
    rule = gll_rule_cached(sq.p)
    leaves = Set(sq.leaves)
    Lx = sq.Lx
    m = length(xs)
    ux_b = Vector{Float64}(undef, m)
    uz_b = Vector{Float64}(undef, m)
    j_edge = T_val > 0.5 ? n : 1
    row_off = (j_edge - 1) * n
    @inbounds for k in 1:m
        S = clamp(xs[k] / Lx, 0.0, 1.0)
        lf = locate_leaf_logical(sq, S, T_val, leaves)
        xi, _ = leaf_ref(sq, lf, S, T_val)
        xi = clamp(xi, -1.0, 1.0)
        lx = lagrange_values(rule, xi)
        ids = sq.elem[lf]
        vx = 0.0
        vz = 0.0
        for i in 1:n
            gid = ids[row_off + i]
            w = lx[i]
            vx += w * ux[gid]
            vz += w * uz[gid]
        end
        ux_b[k] = vx
        uz_b[k] = vz
    end
    return ux_b, uz_b
end

# Sample polar velocity `(u_r, u_phi)` on `sq` along logical radial wall `S_val`
# (`1.0` for outer `:xplus`, `0.0` for inner `:xminus`) at angular knots `phis`.
function _fsa_sample_wall_velocity(g::FreeSurfaceAnnulus, sq::SemQuad,
                                   ux::Vector{Float64}, uz::Vector{Float64},
                                   phis::Vector{Float64}, S_val::Float64)
    n = sq.p + 1
    rule = gll_rule_cached(sq.p)
    leaves = Set(sq.leaves)
    m = length(phis)
    ur_b = Vector{Float64}(undef, m)
    uphi_b = Vector{Float64}(undef, m)
    i_edge = S_val > 0.5 ? n : 1
    inv_Phi = 1.0 / g.Φ
    @inbounds for k in 1:m
        phi = phis[k]
        T = clamp(phi * inv_Phi, 0.0, 1.0)
        if g.seam === :periodic && k == m
            T = 0.0
        end
        lf = locate_leaf_logical(sq, S_val, T, leaves)
        _, eta = leaf_ref(sq, lf, S_val, T)
        eta = clamp(eta, -1.0, 1.0)
        ly = lagrange_values(rule, eta)
        ids = sq.elem[lf]
        vx = 0.0
        vz = 0.0
        for j in 1:n
            gid = ids[(j - 1) * n + i_edge]
            w = ly[j]
            vx += w * ux[gid]
            vz += w * uz[gid]
        end
        sp, cp = sincos(phi)
        ur_b[k] = vx * cp + vz * sp
        uphi_b[k] = -vx * sp + vz * cp
    end
    if g.seam === :periodic
        ur_b[m] = ur_b[1]
        uphi_b[m] = uphi_b[1]
    end
    return ur_b, uphi_b
end

# Advance one 1-D free-surface elevation profile `h(xs)` over `dt` solving
#   (h^{n+1} - h^n)/dt + u_x dh/dx = u_z + kappa_surf * d^2 h^{n+1} / dx^2
# with conservative finite-volume diffusion (exact mean conservation) and either
# implicit first-order upwind advection (`:semi_implicit`) or explicit spline
# slope advection (`:kinematic` / `:euler`).
function _fs_advance_profile(xs::Vector{Float64}, h::Vector{Float64},
                             hm::Vector{Float64}, uniform::Bool,
                             inv_dx::Float64, spline_bc::Symbol,
                             ux_b::Vector{Float64}, uz_b::Vector{Float64},
                             dt::Float64, kappa_surf::Float64,
                             scheme::Symbol)
    m = length(xs)
    a = zeros(Float64, m - 1)
    b = ones(Float64, m)
    c = zeros(Float64, m - 1)
    rhs = Vector{Float64}(undef, m)

    if scheme === :kinematic || scheme === :euler
        # Exact normal kinematic flux `u_z - u_x * h'(x) = (u.n)/n_y`, matching
        # the FSSA linearization and conserving incompressible volume
        # `int (u_z - u_x h') dx = int div(u) dV = 0` at finite amplitude.
        @inbounds for i in 1:m
            _, hp, _ = _fs_spline_eval(xs, h, hm, uniform, inv_dx, xs[i])
            rhs[i] = h[i] + dt * (uz_b[i] - ux_b[i] * hp)
        end
    else
        # `:semi_implicit`: unconditionally stable upwind advection on LHS.
        @inbounds for i in 1:m
            rhs[i] = h[i] + dt * uz_b[i]
        end
        @inbounds for i in 2:(m - 1)
            u = ux_b[i]
            if u > 0.0
                coeff = dt * u / (xs[i] - xs[i - 1])
                b[i] += coeff
                a[i - 1] -= coeff
            elseif u < 0.0
                coeff = -dt * u / (xs[i + 1] - xs[i])
                b[i] += coeff
                c[i] -= coeff
            end
        end
        # Boundary advection when spline is not zero-slope clamped:
        if spline_bc === :natural
            @inbounds begin
                if ux_b[1] < 0.0
                    coeff = -dt * ux_b[1] / (xs[2] - xs[1])
                    b[1] += coeff
                    c[1] -= coeff
                end
                if ux_b[m] > 0.0
                    coeff = dt * ux_b[m] / (xs[m] - xs[m - 1])
                    b[m] += coeff
                    a[m - 1] -= coeff
                end
            end
        end
    end

    if kappa_surf > 0.0
        # Conservative finite-volume implicit diffusion with homogeneous Neumann
        # boundary fluxes: preserves `sum_i w_i h_i` to machine precision.
        w = Vector{Float64}(undef, m)
        @inbounds begin
            w[1] = 0.5 * (xs[2] - xs[1])
            for i in 2:(m - 1)
                w[i] = 0.5 * (xs[i + 1] - xs[i - 1])
            end
            w[m] = 0.5 * (xs[m] - xs[m - 1])
            for i in 1:(m - 1)
                cf = dt * kappa_surf / (xs[i + 1] - xs[i])
                b[i] += cf / w[i]
                c[i] -= cf / w[i]
                b[i + 1] += cf / w[i + 1]
                a[i] -= cf / w[i + 1]
            end
        end
    end

    if (scheme === :kinematic || scheme === :euler) && kappa_surf == 0.0
        return rhs
    end
    return _fs_tridiag_solve(a, b, c, rhs)
end

# Advance one 1-D radial elevation profile `h(phis)` on `FreeSurfaceAnnulus`:
#   dh/dt + (u_phi / (R_w + h)) * dh/dphi = u_r + (kappa_surf / R_w^2) * d^2h/dphi^2
# handling both wedge (`periodic = false`) and closed ring (`periodic = true`).
function _fsa_advance_profile(phis::Vector{Float64}, h::Vector{Float64},
                              hm::Vector{Float64}, uniform::Bool,
                              inv_dphi::Float64, spline_bc::Symbol,
                              R_w::Float64, periodic::Bool,
                              ur_b::Vector{Float64}, uphi_b::Vector{Float64},
                              dt::Float64, kappa_surf::Float64,
                              scheme::Symbol)
    m = length(phis)
    if !periodic
        # Angular advection speed `omega = u_phi / (R_w + h)` on wedge [0, Phi]
        omega_b = Vector{Float64}(undef, m)
        @inbounds for i in 1:m
            omega_b[i] = uphi_b[i] / max(R_w + h[i], 1.0e-12)
        end
        kappa_phi = kappa_surf / (R_w * R_w)
        return _fs_advance_profile(phis, h, hm, uniform, inv_dphi, spline_bc,
                                   omega_b, ur_b, dt, kappa_phi, scheme)
    end
    # Periodic ring: unique unknowns `1:(m - 1)` with wrap at `m -> 1`.
    mu = m - 1
    a = zeros(Float64, mu - 1)
    b = ones(Float64, mu)
    c = zeros(Float64, mu - 1)
    a_wrap = 0.0
    c_wrap = 0.0
    rhs = Vector{Float64}(undef, mu)

    if scheme === :kinematic || scheme === :euler
        @inbounds for i in 1:mu
            _, hp, _ = _fs_spline_eval(phis, h, hm, uniform, inv_dphi, phis[i])
            omega = uphi_b[i] / max(R_w + h[i], 1.0e-12)
            rhs[i] = h[i] + dt * (ur_b[i] - omega * hp)
        end
    else
        @inbounds for i in 1:mu
            rhs[i] = h[i] + dt * ur_b[i]
            omega = uphi_b[i] / max(R_w + h[i], 1.0e-12)
            if omega > 0.0
                dpm = i > 1 ? (phis[i] - phis[i - 1]) : (phis[m] - phis[mu])
                coeff = dt * omega / dpm
                b[i] += coeff
                if i > 1
                    a[i - 1] -= coeff
                else
                    a_wrap -= coeff
                end
            elseif omega < 0.0
                dpp = i < mu ? (phis[i + 1] - phis[i]) : (phis[m] - phis[mu])
                coeff = -dt * omega / dpp
                b[i] += coeff
                if i < mu
                    c[i] -= coeff
                else
                    c_wrap -= coeff
                end
            end
        end
    end

    if kappa_surf > 0.0
        kappa_phi = kappa_surf / (R_w * R_w)
        w = Vector{Float64}(undef, mu)
        dp_last = phis[m] - phis[mu]
        @inbounds begin
            w[1] = 0.5 * ((phis[2] - phis[1]) + dp_last)
            for i in 2:mu
                w[i] = 0.5 * ((phis[i + 1] - phis[i]) + (phis[i] - phis[i - 1]))
            end
            for i in 1:(mu - 1)
                cf = dt * kappa_phi / (phis[i + 1] - phis[i])
                b[i] += cf / w[i]
                c[i] -= cf / w[i]
                b[i + 1] += cf / w[i + 1]
                a[i] -= cf / w[i + 1]
            end
            cf_w = dt * kappa_phi / dp_last
            b[mu] += cf_w / w[mu]
            c_wrap -= cf_w / w[mu]
            b[1] += cf_w / w[1]
            a_wrap -= cf_w / w[1]
        end
    end

    h_u = ((scheme === :kinematic || scheme === :euler) && kappa_surf == 0.0) ?
          rhs : _fs_cyclic_tridiag_solve(a, b, c, rhs, a_wrap, c_wrap)
    h_out = Vector{Float64}(undef, m)
    @inbounds for i in 1:mu
        h_out[i] = h_u[i]
    end
    h_out[m] = h_u[1]
    return h_out
end

"""
    advance_free_surface(g::FreeSurfaceBox, sq::SemQuad, ux, uz, dt;
                         top=true, bot=false, kappa_surf=0.0,
                         scheme=:kinematic, surface_process=nothing,
                         ale_smoothing=..., ale_stiff_wall=...) -> FreeSurfaceBox
    advance_free_surface(g::FreeSurfaceAnnulus, sq::SemQuad, ux, uz, dt;
                         top=true, bot=false, kappa_surf=0.0,
                         scheme=:kinematic, surface_process=nothing,
                         ale_smoothing=..., ale_stiff_wall=...) -> FreeSurfaceAnnulus

Advance the free-surface elevation profile(s) of `g` over time step `dt` by
solving the 1-D kinematic free-surface equation along the top/outer
(`top = true`) and/or bottom/inner (`bot = true`) boundary using the velocity
field `(ux, uz)` on `sq`, optionally followed by an operator-split surface
process (`surface_process::AbstractSurfaceProcess`, applied to the top/outer
surface).  Returns a new immutable geometry with recomputed `C^2` cubic-spline
coefficients, optional harmonic/weighted-Laplace internal ALE smoothing, and a
fresh geometry stamp.

`scheme = :kinematic` (default; `:euler` is an alias) evaluates the exact
normal kinematic velocity `(u . n) / n_up` from the `C^2` cubic-spline slope
(matching the FSSA linearization and conserving incompressible volume at finite
amplitude), while treating surface diffusion `kappa_surf` implicitly via
conservative finite volumes.  `scheme = :semi_implicit` treats tangential
surface advection with unconditionally stable implicit first-order upwinding.
"""
function advance_free_surface(g::FreeSurfaceBox, sq::SemQuad,
                              ux::Vector{Float64}, uz::Vector{Float64},
                              dt::Float64;
                              top::Bool=true, bot::Bool=false,
                              kappa_surf::Float64=0.0,
                              scheme::Symbol=:kinematic,
                              surface_process::Union{Nothing,AbstractSurfaceProcess}=nothing,
                              ale_smoothing::Symbol=(g.harmonic === nothing ? :linear : g.harmonic.mode),
                              ale_stiff_wall::Float64=(g.harmonic === nothing ? 0.0 : g.harmonic.stiff_wall),
                              ny_h::Int=(g.harmonic === nothing ? 17 : length(g.harmonic.t_knots)))
    isfinite(dt) && dt >= 0.0 ||
        throw(ArgumentError("advance_free_surface: dt must be finite and >= 0 (got $dt)"))
    isfinite(kappa_surf) && kappa_surf >= 0.0 ||
        throw(ArgumentError("advance_free_surface: kappa_surf must be finite and >= 0 (got $kappa_surf)"))
    scheme in (:kinematic, :semi_implicit, :euler) ||
        throw(ArgumentError("advance_free_surface: scheme must be :kinematic, :semi_implicit or :euler (got :$scheme)"))
    length(ux) == sq.N && length(uz) == sq.N ||
        throw(ArgumentError("advance_free_surface: velocity lengths ($(length(ux)), $(length(uz))) != sq.N ($(sq.N))"))
    ((!top && !bot) || dt == 0.0) && return g

    top_new = g.top_h
    if top
        ux_t, uz_t = _fs_sample_wall_velocity(sq, ux, uz, g.xs, 1.0)
        top_new = _fs_advance_profile(g.xs, g.top_h, g.top_m, g.uniform,
                                      g.inv_dx, g.spline_bc, ux_t, uz_t, dt,
                                      kappa_surf, scheme)
        if surface_process !== nothing
            top_new = _apply_surface_process(surface_process, g.xs, top_new, dt;
                                             periodic=false)
        end
    end
    bot_new = g.bot_h
    if bot
        ux_b, uz_b = _fs_sample_wall_velocity(sq, ux, uz, g.xs, 0.0)
        bot_new = _fs_advance_profile(g.xs, g.bot_h, g.bot_m, g.uniform,
                                      g.inv_dx, g.spline_bc, ux_b, uz_b, dt,
                                      kappa_surf, scheme)
    end
    return FreeSurfaceBox(g.Lx, g.xs, top_new; bot_h=bot_new,
                          spline_bc=g.spline_bc,
                          ale_smoothing=ale_smoothing,
                          ale_stiff_wall=ale_stiff_wall,
                          ny_h=ny_h)
end

function advance_free_surface(g::FreeSurfaceAnnulus, sq::SemQuad,
                              ux::Vector{Float64}, uz::Vector{Float64},
                              dt::Float64;
                              top::Bool=true, bot::Bool=false,
                              kappa_surf::Float64=0.0,
                              scheme::Symbol=:kinematic,
                              surface_process::Union{Nothing,AbstractSurfaceProcess}=nothing,
                              ale_smoothing::Symbol=(g.harmonic === nothing ? :linear : g.harmonic.mode),
                              ale_stiff_wall::Float64=(g.harmonic === nothing ? 0.0 : g.harmonic.stiff_wall),
                              nr_h::Int=(g.harmonic === nothing ? 17 : length(g.harmonic.s_knots)))
    isfinite(dt) && dt >= 0.0 ||
        throw(ArgumentError("advance_free_surface: dt must be finite and >= 0 (got $dt)"))
    isfinite(kappa_surf) && kappa_surf >= 0.0 ||
        throw(ArgumentError("advance_free_surface: kappa_surf must be finite and >= 0 (got $kappa_surf)"))
    scheme in (:kinematic, :semi_implicit, :euler) ||
        throw(ArgumentError("advance_free_surface: scheme must be :kinematic, :semi_implicit or :euler (got :$scheme)"))
    length(ux) == sq.N && length(uz) == sq.N ||
        throw(ArgumentError("advance_free_surface: velocity lengths ($(length(ux)), $(length(uz))) != sq.N ($(sq.N))"))
    ((!top && !bot) || dt == 0.0) && return g

    is_per = g.seam === :periodic
    top_new = g.top_h
    if top
        ur_t, uphi_t = _fsa_sample_wall_velocity(g, sq, ux, uz, g.phis, 1.0)
        top_new = _fsa_advance_profile(g.phis, g.top_h, g.top_m, g.uniform,
                                       g.inv_dphi, g.spline_bc, g.R1, is_per,
                                       ur_t, uphi_t, dt, kappa_surf, scheme)
        if surface_process !== nothing
            s_arc = g.R1 .* g.phis
            top_new = _apply_surface_process(surface_process, s_arc, top_new, dt;
                                             periodic=is_per)
        end
    end
    bot_new = g.bot_h
    if bot
        ur_b, uphi_b = _fsa_sample_wall_velocity(g, sq, ux, uz, g.phis, 0.0)
        bot_new = _fsa_advance_profile(g.phis, g.bot_h, g.bot_m, g.uniform,
                                       g.inv_dphi, g.spline_bc, g.R0, is_per,
                                       ur_b, uphi_b, dt, kappa_surf, scheme)
    end
    return FreeSurfaceAnnulus(g.R0, g.R1, g.Φ, g.phis, top_new; bot_h=bot_new,
                              seam=g.seam, spline_bc=g.spline_bc,
                              ale_smoothing=ale_smoothing,
                              ale_stiff_wall=ale_stiff_wall,
                              nr_h=nr_h)
end

# ---------------------------------------------------------------------------
# 4. 2-D and 1-D ALE mesh velocity operators
# ---------------------------------------------------------------------------

"""
    ale_mesh_velocity(g_old, g_new, sq::SemQuad, dt::Float64)
        -> (ux_mesh::Vector{Float64}, uz_mesh::Vector{Float64})

Compute the 2-D ALE mesh velocity `(u_mesh_x, u_mesh_z) = (x_new - x_old, y_new - y_old) / dt`
at every global node of `sq` (built on `g_old`) as a free-surface geometry
([`FreeSurfaceBox`](@ref) or [`FreeSurfaceAnnulus`](@ref), with either `:linear`
or harmonic `:laplace`/`:weighted_laplace` internal smoothing) deforms from
`g_old` to `g_new` over time step `dt`.
"""
function ale_mesh_velocity(g_old::FreeSurfaceBox, g_new::FreeSurfaceBox,
                           sq::SemQuad, dt::Float64)
    isfinite(dt) && dt > 0.0 ||
        throw(ArgumentError("ale_mesh_velocity: dt must be finite and > 0 (got $dt)"))
    ux_mesh = zeros(Float64, sq.N)
    uz_mesh = Vector{Float64}(undef, sq.N)
    inv_dt = 1.0 / dt
    @inbounds for gid in 1:sq.N
        x, y = sq.coords[gid]
        S, T = element_inverse(g_old, sq, x, y)
        _, y_new = logical_map(g_new, S, T)
        uz_mesh[gid] = (y_new - y) * inv_dt
    end
    return (ux_mesh, uz_mesh)
end

function ale_mesh_velocity(g_old::FreeSurfaceAnnulus, g_new::FreeSurfaceAnnulus,
                           sq::SemQuad, dt::Float64)
    isfinite(dt) && dt > 0.0 ||
        throw(ArgumentError("ale_mesh_velocity: dt must be finite and > 0 (got $dt)"))
    ux_mesh = Vector{Float64}(undef, sq.N)
    uz_mesh = Vector{Float64}(undef, sq.N)
    inv_dt = 1.0 / dt
    @inbounds for gid in 1:sq.N
        x, y = sq.coords[gid]
        S, T = element_inverse(g_old, sq, x, y)
        x_new, y_new = logical_map(g_new, S, T)
        ux_mesh[gid] = (x_new - x) * inv_dt
        uz_mesh[gid] = (y_new - y) * inv_dt
    end
    return (ux_mesh, uz_mesh)
end

"""
    ale_mesh_velocity_z(g_old::FreeSurfaceBox, g_new::FreeSurfaceBox,
                        sq::SemQuad, dt::Float64) -> Vector{Float64}

Compute the vertical ALE mesh velocity `u_mesh_z = (y_new - y_old) / dt` at
every global node of `sq` (built on `g_old`) as the free-surface geometry
deforms from `g_old` to `g_new` over time step `dt` (valid for both linear and
harmonic ALE internal mappings).
"""
function ale_mesh_velocity_z(g_old::FreeSurfaceBox, g_new::FreeSurfaceBox,
                             sq::SemQuad, dt::Float64)
    return ale_mesh_velocity(g_old, g_new, sq, dt)[2]
end
