# Surface load models (`WaterLoadModel`) and surface erosion/sedimentation
# processes (`NonlinearHillslopeProcess`, `FluvialPelagicProcess`).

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
                # Safeguarded Newton-bisection on strictly monotone
                # g(d) = d + C * d^n - d0 = 0 on d in [0, d0] (`V6-P2-03`).
                d0 = hi - h_base
                lo = 0.0
                hi_b = d0
                n_sp = sp.n_sp
                # Asymptotically sharp initial guess for both weak (C*d0^(n-1) << 1)
                # and stiff nonlinear (C*d0^(n-1) >> 1, including n_sp < 1) regimes.
                C_d0 = C * d0^(n_sp - 1.0)
                d = C_d0 > 1.0 ? min(d0, (d0 / C)^(1.0 / n_sp)) : (d0 / (1.0 + C_d0))
                d = clamp(d, 0.0, d0)
                tol_f = 1.0e-13 * max(1.0, d0)
                tol_d = 1.0e-14 * max(1.0, d0)
                prev_width = hi_b - lo
                for iter in 1:64
                    dn = d^n_sp
                    fval = d + C * dn - d0
                    (abs(fval) <= tol_f || (hi_b - lo) <= tol_d) && break
                    if fval < 0.0
                        lo = d
                    else
                        hi_b = d
                    end
                    width = hi_b - lo
                    if iter > 2 && width > 0.75 * prev_width
                        d_new = 0.5 * (lo + hi_b)
                    else
                        df = d > 0.0 ? (1.0 + C * n_sp * d^(n_sp - 1.0)) : Inf
                        d_new = (isfinite(df) && df > 0.0) ? (d - fval / df) : 0.5 * (lo + hi_b)
                        if !(lo < d_new < hi_b)
                            d_new = 0.5 * (lo + hi_b)
                        end
                    end
                    prev_width = width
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
