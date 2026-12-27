# Stage W4: Periodic C^2 cubic splines and embedded harmonic / weighted-Laplace
# internal ALE mesh smoothing (`_HarmonicALEField`) for `FreeSurfaceBox` and
# `FreeSurfaceAnnulus`.
#
# By embedding the optional `_HarmonicALEField` inside `FreeSurfaceBox` and
# `FreeSurfaceAnnulus` (rather than adding extra `AbstractGeometry` subtypes),
# the concrete geometry subtype count stays minimal (preserving `G188`
# `@inferred` and `G271` 0 B warm mapped apply) while giving exact, O(1),
# 0 B-allocation C^2 bicubic map evaluation, Jacobian, and Hessian that are
# consistent across all GMG coarse levels, AMR refinement, and ALE time steps.

# ---------------------------------------------------------------------------
# 2. C^2 bicubic tensor-product spline (`_HarmonicALEField`)
# ---------------------------------------------------------------------------

struct _HarmonicALEField
    s_knots::Vector{Float64}    # length ns in [0, 1]
    t_knots::Vector{Float64}    # length nt in [0, 1]
    F::Matrix{Float64}          # (ns, nt) nodal displacement
    FS::Matrix{Float64}         # (ns, nt) dF/dS
    FT::Matrix{Float64}         # (ns, nt) dF/dT
    FST::Matrix{Float64}        # (ns, nt) d^2F/(dS dT)
    unif_s::Bool
    inv_ds::Float64
    unif_t::Bool
    inv_dt::Float64
    periodic_s::Bool
    periodic_t::Bool
    mode::Symbol                # :laplace or :weighted_laplace
    stiff_wall::Float64
    stamp::UInt64
end

function _harmonic_check_uniform(ks::Vector{Float64})
    n = length(ks)
    dx0 = ks[2] - ks[1]
    tol = 1.0e-12 * max(dx0, (ks[end] - ks[1]) / (n - 1))
    @inbounds for i in 2:(n - 1)
        abs((ks[i + 1] - ks[i]) - dx0) > tol && return (false, 0.0)
    end
    return (true, 1.0 / dx0)
end

# Construct exact de Boor C^2 bicubic spline tables `(F, FS, FT, FST)` on
# `(s_knots, t_knots)` from nodal values `F[1:ns, 1:nt]`.
function _build_bicubic_field(s_knots::Vector{Float64}, t_knots::Vector{Float64},
                              F::Matrix{Float64};
                              bc_s::Symbol=:natural, bc_t::Symbol=:natural,
                              mode::Symbol=:laplace, stiff_wall::Float64=0.0)
    ns = length(s_knots)
    nt = length(t_knots)
    size(F) == (ns, nt) ||
        throw(ArgumentError("bicubic F size $(size(F)) != ($ns, $nt)"))
    FS = Matrix{Float64}(undef, ns, nt)
    FT = Matrix{Float64}(undef, ns, nt)
    FST = Matrix{Float64}(undef, ns, nt)
    col = Vector{Float64}(undef, ns)
    for j in 1:nt
        @inbounds for i in 1:ns
            col[i] = F[i, j]
        end
        ms = _fs_spline_build_any(s_knots, col; bc=bc_s)
        sl = _fs_spline_nodal_slopes(s_knots, col, ms)
        @inbounds for i in 1:ns
            FS[i, j] = sl[i]
        end
    end
    row = Vector{Float64}(undef, nt)
    for i in 1:ns
        @inbounds for j in 1:nt
            row[j] = F[i, j]
        end
        ms = _fs_spline_build_any(t_knots, row; bc=bc_t)
        sl = _fs_spline_nodal_slopes(t_knots, row, ms)
        @inbounds for j in 1:nt
            FT[i, j] = sl[j]
        end
    end
    # Cross-derivative FST = d(FT)/dS along each T-line (equals d(FS)/dT on C^2 grid)
    for j in 1:nt
        @inbounds for i in 1:ns
            col[i] = FT[i, j]
        end
        ms = _fs_spline_build_any(s_knots, col; bc=bc_s)
        sl = _fs_spline_nodal_slopes(s_knots, col, ms)
        @inbounds for i in 1:ns
            FST[i, j] = sl[i]
        end
    end
    unif_s, inv_ds = _harmonic_check_uniform(s_knots)
    unif_t, inv_dt = _harmonic_check_uniform(t_knots)
    h = hash((UInt8(0x48), mode === :laplace ? UInt8(1) : UInt8(2),
              reinterpret(UInt64, stiff_wall), UInt64(ns), UInt64(nt)))
    @inbounds for v in F
        h = hash(reinterpret(UInt64, v), h)
    end
    return _HarmonicALEField(copy(s_knots), copy(t_knots), copy(F), FS, FT, FST,
                             unif_s, inv_ds, unif_t, inv_dt,
                             bc_s === :periodic, bc_t === :periodic,
                             mode, stiff_wall, UInt64(h))
end

# Allocation-free C^2 bicubic spline evaluator returning `(val, dS, dT, dSS, dST, dTT)`.
@noinline function _harmonic_eval(hf::_HarmonicALEField, S_in::Float64, T_in::Float64)
    S = hf.periodic_s ? mod(S_in, 1.0) : clamp(S_in, 0.0, 1.0)
    T = hf.periodic_t ? mod(T_in, 1.0) : clamp(T_in, 0.0, 1.0)
    i = _fs_interval(hf.s_knots, hf.unif_s, hf.inv_ds, S)
    j = _fs_interval(hf.t_knots, hf.unif_t, hf.inv_dt, T)
    @inbounds begin
        s0 = hf.s_knots[i]; hs = hf.s_knots[i + 1] - s0; inv_hs = 1.0 / hs
        t0 = hf.t_knots[j]; ht = hf.t_knots[j + 1] - t0; inv_ht = 1.0 / ht
        u = (S - s0) * inv_hs
        v = (T - t0) * inv_ht
        u2 = u * u; u3 = u2 * u
        v2 = v * v; v3 = v2 * v

        # Cubic Hermite basis in S (scaled by hs for slope entries)
        a0 = 2.0 * u3 - 3.0 * u2 + 1.0
        a1 = -2.0 * u3 + 3.0 * u2
        a2 = hs * (u3 - 2.0 * u2 + u)
        a3 = hs * (u3 - u2)

        da0 = (6.0 * u2 - 6.0 * u) * inv_hs
        da1 = (-6.0 * u2 + 6.0 * u) * inv_hs
        da2 = 3.0 * u2 - 4.0 * u + 1.0
        da3 = 3.0 * u2 - 2.0 * u

        d2a0 = (12.0 * u - 6.0) * inv_hs * inv_hs
        d2a1 = (-12.0 * u + 6.0) * inv_hs * inv_hs
        d2a2 = (6.0 * u - 4.0) * inv_hs
        d2a3 = (6.0 * u - 2.0) * inv_hs

        # Cubic Hermite basis in T (scaled by ht for slope entries)
        b0 = 2.0 * v3 - 3.0 * v2 + 1.0
        b1 = -2.0 * v3 + 3.0 * v2
        b2 = ht * (v3 - 2.0 * v2 + v)
        b3 = ht * (v3 - v2)

        db0 = (6.0 * v2 - 6.0 * v) * inv_ht
        db1 = (-6.0 * v2 + 6.0 * v) * inv_ht
        db2 = 3.0 * v2 - 4.0 * v + 1.0
        db3 = 3.0 * v2 - 2.0 * v

        d2b0 = (12.0 * v - 6.0) * inv_ht * inv_ht
        d2b1 = (-12.0 * v + 6.0) * inv_ht * inv_ht
        d2b2 = (6.0 * v - 4.0) * inv_ht
        d2b3 = (6.0 * v - 2.0) * inv_ht

        F = hf.F; FS = hf.FS; FT = hf.FT; FST = hf.FST
        # 4 rows of the 4x4 Hermite coefficient block M
        f00 = F[i, j];   f01 = F[i, j + 1];   ft00 = FT[i, j];   ft01 = FT[i, j + 1]
        f10 = F[i+1, j]; f11 = F[i+1, j + 1]; ft10 = FT[i+1, j]; ft11 = FT[i+1, j + 1]
        fs00 = FS[i, j];   fs01 = FS[i, j + 1];   fst00 = FST[i, j];   fst01 = FST[i, j + 1]
        fs10 = FS[i+1, j]; fs11 = FS[i+1, j + 1]; fst10 = FST[i+1, j]; fst11 = FST[i+1, j + 1]

        # Contract M * b, M * db, M * d2b
        mb0 = f00 * b0 + f01 * b1 + ft00 * b2 + ft01 * b3
        mb1 = f10 * b0 + f11 * b1 + ft10 * b2 + ft11 * b3
        mb2 = fs00 * b0 + fs01 * b1 + fst00 * b2 + fst01 * b3
        mb3 = fs10 * b0 + fs11 * b1 + fst10 * b2 + fst11 * b3

        mdb0 = f00 * db0 + f01 * db1 + ft00 * db2 + ft01 * db3
        mdb1 = f10 * db0 + f11 * db1 + ft10 * db2 + ft11 * db3
        mdb2 = fs00 * db0 + fs01 * db1 + fst00 * db2 + fst01 * db3
        mdb3 = fs10 * db0 + fs11 * db1 + fst10 * db2 + fst11 * db3

        md2b0 = f00 * d2b0 + f01 * d2b1 + ft00 * d2b2 + ft01 * d2b3
        md2b1 = f10 * d2b0 + f11 * d2b1 + ft10 * d2b2 + ft11 * d2b3
        md2b2 = fs00 * d2b0 + fs01 * d2b1 + fst00 * d2b2 + fst01 * d2b3
        md2b3 = fs10 * d2b0 + fs11 * d2b1 + fst10 * d2b2 + fst11 * d2b3

        val = a0 * mb0 + a1 * mb1 + a2 * mb2 + a3 * mb3
        dS  = da0 * mb0 + da1 * mb1 + da2 * mb2 + da3 * mb3
        dT  = a0 * mdb0 + a1 * mdb1 + a2 * mdb2 + a3 * mdb3
        dSS = d2a0 * mb0 + d2a1 * mb1 + d2a2 * mb2 + d2a3 * mb3
        dST = da0 * mdb0 + da1 * mdb1 + da2 * mdb2 + da3 * mdb3
        dTT = a0 * md2b0 + a1 * md2b1 + a2 * md2b2 + a3 * md2b3
        return (val, dS, dT, dSS, dST, dTT)
    end
end

# Boundary-layer stiffening weight `w(z) >= 1` for `:weighted_laplace` smoothing:
# stiffening thin cells near `z = 0` and `z = 1` pushes vertical/radial ALE
# compression smoothly into the soft interior (`z ~ 0.5`) so boundary layers
# translate without crushing under large localized topography.
@inline function _ale_stiff_weight(z::Float64, mode::Symbol, stiff_wall::Float64)
    mode === :weighted_laplace || return 1.0
    beta = stiff_wall > 0.0 ? stiff_wall : 15.0
    delta = 0.15
    return 1.0 + beta * (exp(-z / delta) + exp(-(1.0 - z) / delta))
end

# ---------------------------------------------------------------------------
# 3. Discrete 2-D harmonic / weighted-Laplace solvers (Box & Annulus)
# ---------------------------------------------------------------------------

# Solve `(1/Lx^2) d_S(w(T) d_S D) + d_T(w(T) d_T D) = 0` on `(S, T) in [0, 1]^2`
# with `D(S, 0) = bot_h`, `D(S, 1) = top_h`, and either homogeneous Neumann
# `d_S D = 0` on `S = 0, 1` (`seam = :none`) or horizontal periodicity in `S`
# (`seam = :periodic_x`).  Returns `_HarmonicALEField` with exact boundary
# reproduction.
function _solve_harmonic_box_field(Lx::Float64, xs::Vector{Float64},
                                   top_h::Vector{Float64},
                                   bot_h::Vector{Float64},
                                   spline_bc::Symbol;
                                   ny_h::Int=17, mode::Symbol=:laplace,
                                   stiff_wall::Float64=0.0,
                                   seam::Symbol=:none)
    mode in (:laplace, :weighted_laplace) ||
        throw(ArgumentError("ale_smoothing must be :linear, :laplace, or :weighted_laplace (got :$mode)"))
    ny_h >= 5 || throw(ArgumentError("harmonic ALE ny_h must be >= 5 (got $ny_h)"))
    ns = length(xs)
    nt = ny_h
    is_per = seam === :periodic_x
    ns_unk = is_per ? (ns - 1) : ns
    s_knots = xs ./ Lx
    t_knots = collect(range(0.0, 1.0; length=nt))
    inv_Lx2 = 1.0 / (Lx * Lx)
    Ntot = ns_unk * nt
    I_i = Int[]; J_i = Int[]; V_i = Float64[]
    sizehint!(I_i, 5 * Ntot); sizehint!(J_i, 5 * Ntot); sizehint!(V_i, 5 * Ntot)
    rhs = zeros(Float64, Ntot)
    idx(i, j) = (j - 1) * ns_unk + i
    @inbounds for j in 1:nt
        Tj = t_knots[j]
        for i in 1:ns_unk
            row = idx(i, j)
            if j == 1
                push!(I_i, row); push!(J_i, row); push!(V_i, 1.0)
                rhs[row] = bot_h[i]
            elseif j == nt
                push!(I_i, row); push!(J_i, row); push!(V_i, 1.0)
                rhs[row] = top_h[i]
            else
                # Conservative finite-volume 5-point stencil in (S, T)
                dt_m = t_knots[j] - t_knots[j - 1]
                dt_p = t_knots[j + 1] - t_knots[j]
                ht_c = 0.5 * (dt_m + dt_p)
                wt_m = _ale_stiff_weight(0.5 * (t_knots[j - 1] + Tj), mode, stiff_wall)
                wt_p = _ale_stiff_weight(0.5 * (Tj + t_knots[j + 1]), mode, stiff_wall)
                ct_m = wt_m / (dt_m * ht_c)
                ct_p = wt_p / (dt_p * ht_c)

                # Anisotropic boundary-layer stiffening: only the vertical
                # stiffness carries `w(T)` so vertical penetration depth grows
                # as `sqrt(w(T)) / k`, pushing compression into the soft interior
                # and preventing boundary-layer folding under steep relief.
                ws_c = inv_Lx2
                im = i > 1 ? (i - 1) : (is_per ? ns_unk : 0)
                ip = i < ns_unk ? (i + 1) : (is_per ? 1 : 0)
                ds_m = i > 1 ? (s_knots[i] - s_knots[i - 1]) :
                       (is_per ? (s_knots[ns] - s_knots[ns_unk]) : 0.0)
                ds_p = i < ns_unk ? (s_knots[i + 1] - s_knots[i]) :
                       (is_per ? (s_knots[ns] - s_knots[ns_unk]) : 0.0)
                hs_c = (im > 0 && ip > 0) ? 0.5 * (ds_m + ds_p) :
                       (im == 0 ? 0.5 * ds_p : 0.5 * ds_m)
                cs_m = im > 0 ? (ws_c / (ds_m * hs_c)) : 0.0
                cs_p = ip > 0 ? (ws_c / (ds_p * hs_c)) : 0.0

                diag = ct_m + ct_p + cs_m + cs_p
                push!(I_i, row); push!(J_i, row); push!(V_i, diag)
                push!(I_i, row); push!(J_i, idx(i, j - 1)); push!(V_i, -ct_m)
                push!(I_i, row); push!(J_i, idx(i, j + 1)); push!(V_i, -ct_p)
                if im > 0
                    push!(I_i, row); push!(J_i, idx(im, j)); push!(V_i, -cs_m)
                end
                if ip > 0
                    push!(I_i, row); push!(J_i, idx(ip, j)); push!(V_i, -cs_p)
                end
            end
        end
    end
    A = sparse(I_i, J_i, V_i, Ntot, Ntot)
    sol = A \ rhs
    F = Matrix{Float64}(undef, ns, nt)
    @inbounds for j in 1:nt, i in 1:ns_unk
        F[i, j] = sol[idx(i, j)]
    end
    if is_per
        @inbounds for j in 1:nt
            F[ns, j] = F[1, j]
        end
    end
    bc_s = is_per ? :periodic : spline_bc
    return _build_bicubic_field(s_knots, t_knots, F;
                                bc_s=bc_s, bc_t=:natural,
                                mode=mode, stiff_wall=stiff_wall)
end

# Solve polar 2-D harmonic / weighted-Laplace equation in `(S, T) in [0, 1]^2`
# (`r = R0 + S*(R1 - R0)`, `phi = Phi*T`):
#   (1/r) d_r(r w(S) d_r D_r) + (1/r^2) d_phi(w(S) d_phi D_r) = 0
# with `D_r(0, T) = bot_h`, `D_r(1, T) = top_h`, and periodic or Neumann BCs in `T`.
function _solve_harmonic_annulus_field(R0::Float64, R1::Float64, Phi::Float64,
                                       seam::Symbol, phis::Vector{Float64},
                                       top_h::Vector{Float64},
                                       bot_h::Vector{Float64},
                                       spline_bc::Symbol;
                                       nr_h::Int=17, mode::Symbol=:laplace,
                                       stiff_wall::Float64=0.0)
    mode in (:laplace, :weighted_laplace) ||
        throw(ArgumentError("ale_smoothing must be :linear, :laplace, or :weighted_laplace (got :$mode)"))
    nr_h >= 5 || throw(ArgumentError("harmonic ALE nr_h must be >= 5 (got $nr_h)"))
    ns = nr_h
    nt_all = length(phis)
    is_per = seam === :periodic
    nt_unk = is_per ? (nt_all - 1) : nt_all
    s_knots = collect(range(0.0, 1.0; length=ns))
    t_knots = phis ./ Phi
    dR = R1 - R0
    inv_dR2 = 1.0 / (dR * dR)
    inv_Phi2 = 1.0 / (Phi * Phi)
    Ntot = ns * nt_unk
    I_i = Int[]; J_i = Int[]; V_i = Float64[]
    sizehint!(I_i, 5 * Ntot); sizehint!(J_i, 5 * Ntot); sizehint!(V_i, 5 * Ntot)
    rhs = zeros(Float64, Ntot)
    idx(i, j) = (j - 1) * ns + i
    @inbounds for j in 1:nt_unk
        jm = j > 1 ? (j - 1) : (is_per ? nt_unk : 0)
        jp = j < nt_unk ? (j + 1) : (is_per ? 1 : 0)
        dt_m = j > 1 ? (t_knots[j] - t_knots[j - 1]) :
               (is_per ? (t_knots[nt_all] - t_knots[nt_unk]) : 0.0)
        dt_p = j < nt_unk ? (t_knots[j + 1] - t_knots[j]) :
               (is_per ? (t_knots[nt_all] - t_knots[nt_unk]) : 0.0)
        ht_c = (jm > 0 && jp > 0) ? 0.5 * (dt_m + dt_p) :
               (jm == 0 ? 0.5 * dt_p : 0.5 * dt_m)
        for i in 1:ns
            row = idx(i, j)
            if i == 1
                push!(I_i, row); push!(J_i, row); push!(V_i, 1.0)
                rhs[row] = bot_h[j]
            elseif i == ns
                push!(I_i, row); push!(J_i, row); push!(V_i, 1.0)
                rhs[row] = top_h[j]
            else
                Si = s_knots[i]
                ri = R0 + dR * Si
                ds_m = s_knots[i] - s_knots[i - 1]
                ds_p = s_knots[i + 1] - s_knots[i]
                hs_c = 0.5 * (ds_m + ds_p)
                r_m = R0 + dR * 0.5 * (s_knots[i - 1] + Si)
                r_p = R0 + dR * 0.5 * (Si + s_knots[i + 1])
                ws_m = _ale_stiff_weight(0.5 * (s_knots[i - 1] + Si), mode, stiff_wall)
                ws_p = _ale_stiff_weight(0.5 * (Si + s_knots[i + 1]), mode, stiff_wall)
                cs_m = (r_m * ws_m * inv_dR2) / (ri * ds_m * hs_c)
                cs_p = (r_p * ws_p * inv_dR2) / (ri * ds_p * hs_c)

                # Anisotropic radial stiffening: keep angular stiffness
                # unweighted so radial penetration depth grows as `sqrt(w(S)) / m`.
                wt_c = inv_Phi2 / (ri * ri)
                ct_m = jm > 0 ? (wt_c / (dt_m * ht_c)) : 0.0
                ct_p = jp > 0 ? (wt_c / (dt_p * ht_c)) : 0.0

                diag = cs_m + cs_p + ct_m + ct_p
                push!(I_i, row); push!(J_i, row); push!(V_i, diag)
                push!(I_i, row); push!(J_i, idx(i - 1, j)); push!(V_i, -cs_m)
                push!(I_i, row); push!(J_i, idx(i + 1, j)); push!(V_i, -cs_p)
                if jm > 0
                    push!(I_i, row); push!(J_i, idx(i, jm)); push!(V_i, -ct_m)
                end
                if jp > 0
                    push!(I_i, row); push!(J_i, idx(i, jp)); push!(V_i, -ct_p)
                end
            end
        end
    end
    A = sparse(I_i, J_i, V_i, Ntot, Ntot)
    sol = A \ rhs
    F = Matrix{Float64}(undef, ns, nt_all)
    @inbounds for j in 1:nt_unk, i in 1:ns
        F[i, j] = sol[idx(i, j)]
    end
    if is_per
        @inbounds for i in 1:ns
            F[i, nt_all] = F[i, 1]
        end
    end
    bc_t = is_per ? :periodic : spline_bc
    return _build_bicubic_field(s_knots, t_knots, F;
                                bc_s=:natural, bc_t=bc_t,
                                mode=mode, stiff_wall=stiff_wall)
end

# Safeguarded 1-D Newton–bisection (`rtsafe`) inversion of monotone
# `f(z) = base0 + span * z + D(z) = target` on `z in [0, 1]` (zero allocation,
# quadratic Newton convergence in 3–4 steps when smooth and guaranteed
# `< 1e-13` bracketed convergence even across steep weighted-Laplace S-curves,
# `V3-P2-08(a)`).
@noinline function _harmonic_invert_box_T(hf::_HarmonicALEField, S::Float64,
                                        y::Float64, T_guess::Float64)
    d0, _, dT0, _, _, _ = _harmonic_eval(hf, S, 0.0)
    y <= d0 && return (y - d0) / max(1.0 + dT0, 1.0e-12)
    d1, _, dT1, _, _, _ = _harmonic_eval(hf, S, 1.0)
    f1 = 1.0 + d1
    y >= f1 && return 1.0 + (y - f1) / max(1.0 + dT1, 1.0e-12)
    lo = 0.0
    hi = 1.0
    T = (0.0 < T_guess < 1.0) ? T_guess : 0.5
    dT_old = 1.0
    dT_cur = 1.0
    tol_f = 1.0e-14 * max(abs(y), abs(f1 - d0), 1.0)
    tol_z = 4.0 * eps(Float64)
    @inbounds for _ in 1:64
        d, _, dT, _, _, _ = _harmonic_eval(hf, S, T)
        res = (T + d) - y
        abs(res) <= tol_f && return T
        if res < 0.0
            lo = T
        else
            hi = T
        end
        (hi - lo) <= tol_z && return 0.5 * (lo + hi)
        deriv = 1.0 + dT
        if deriv > 1.0e-12
            step = res / deriv
            cand = T - step
            if cand > lo && cand < hi && abs(2.0 * res) <= abs(dT_old * deriv)
                dT_old = dT_cur
                dT_cur = abs(step)
                T_new = cand
            else
                dT_old = dT_cur
                dT_cur = 0.5 * (hi - lo)
                T_new = lo + dT_cur
            end
        else
            dT_old = dT_cur
            dT_cur = 0.5 * (hi - lo)
            T_new = lo + dT_cur
        end
        T_new == T && return T_new
        T = T_new
    end
    return 0.5 * (lo + hi)
end

@noinline function _harmonic_invert_annulus_S(hf::_HarmonicALEField, T::Float64,
                                            R0::Float64, dR::Float64,
                                            r::Float64, S_guess::Float64)
    d0, dS0, _, _, _, _ = _harmonic_eval(hf, 0.0, T)
    r0 = R0 + d0
    r <= r0 && return (r - r0) / max(dR + dS0, 1.0e-12)
    d1, dS1, _, _, _, _ = _harmonic_eval(hf, 1.0, T)
    r1 = R0 + dR + d1
    r >= r1 && return 1.0 + (r - r1) / max(dR + dS1, 1.0e-12)
    lo = 0.0
    hi = 1.0
    S = (0.0 < S_guess < 1.0) ? S_guess : 0.5
    dS_old = 1.0
    dS_cur = 1.0
    tol_f = 1.0e-14 * max(abs(r), abs(r1 - r0), 1.0)
    tol_z = 4.0 * eps(Float64)
    @inbounds for _ in 1:64
        d, dS, _, _, _, _ = _harmonic_eval(hf, S, T)
        res = (R0 + dR * S + d) - r
        abs(res) <= tol_f && return S
        if res < 0.0
            lo = S
        else
            hi = S
        end
        (hi - lo) <= tol_z && return 0.5 * (lo + hi)
        deriv = dR + dS
        if deriv > 1.0e-12
            step = res / deriv
            cand = S - step
            if cand > lo && cand < hi && abs(2.0 * res) <= abs(dS_old * deriv)
                dS_old = dS_cur
                dS_cur = abs(step)
                S_new = cand
            else
                dS_old = dS_cur
                dS_cur = 0.5 * (hi - lo)
                S_new = lo + dS_cur
            end
        else
            dS_old = dS_cur
            dS_cur = 0.5 * (hi - lo)
            S_new = lo + dS_cur
        end
        S_new == S && return S_new
        S = S_new
    end
    return 0.5 * (lo + hi)
end
