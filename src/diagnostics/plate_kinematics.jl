# ---------------------------------------------------------------------------
# 3. Surface Plate-Kinematic Diagnostics (Tackley 2000 Plateness & Mobility)
# ---------------------------------------------------------------------------

"""
    semquad_plate_diagnostics(sq, qt, ux, uz; wall=:top,
                              boundary_threshold=2.0) -> NamedTuple

Compute surface plate-tectonic kinematic diagnostics along `wall` (`:top` or
`:bottom`) on `CartesianBox` or any mapped `AbstractGeometry` (including
`PolarAnnulus` wedges and periodic rings):

- `u_surf_rms`, `u_surf_max`: arc-length RMS and maximum surface speed.
- `vrms`: volume RMS velocity ([`semquad_vrms`](@ref)).
- `mobility`: Tackley (2000) surface mobility `M = u_surf_rms / vrms` (`0.0`
  if `vrms == 0`).
- `plateness_80`: Tackley (2000) plateness `P_80 = 1 - f_80 / 0.8`, where
  `f_80` is the smallest surface length fraction accommodating 80% of the
  integrated surface tangential strain rate `int |du_t / ds| ds` (`0.0` for
  uniform deformation, `-> 1.0` for ideal rigid plates with narrow margins).
- `plateness_l2`: L2 deformation localization
  `1 - (int |du_t/ds| ds)^2 / (L_w * int (du_t/ds)^2 ds)`.
- `peak_convergence`, `trench_location`: maximum `-du_t/ds` and `(x, y, s)`
  coordinate of peak surface convergence.
- `peak_divergence`, `ridge_location`: maximum `+du_t/ds` and `(x, y, s)`
  coordinate of peak surface divergence.
- `trench_count`, `ridge_count`: counts of distinct contiguous surface margins
  exceeding `boundary_threshold * rms(du_t/ds)` (with periodic wrap-around on
  closed rings).
"""
function semquad_plate_diagnostics(sq::SemQuad, qt::Quadtree,
                                   ux::Vector{Float64}, uz::Vector{Float64};
                                   wall::Symbol=:top,
                                   boundary_threshold::Real=2.0)
    wall in (:top, :bottom) ||
        throw(ArgumentError("wall must be :top or :bottom, got :$wall"))
    length(ux) == sq.N && length(uz) == sq.N ||
        throw(ArgumentError("velocity length must match sq.N ($(sq.N))"))
    (isfinite(boundary_threshold) && boundary_threshold > 0.0) ||
        throw(ArgumentError("boundary_threshold must be finite and > 0"))

    g = sq.geom
    n = sq.p + 1
    fd = make_fedata(sq.p, sq.p)
    sideb, sidet = nu_wall_sides(g)
    side = wall === :top ? sidet : sideb
    is_periodic = _geom_periodic(g)

    # Sample `(s_q, x_q, y_q, w_q, u_t, div_t)` at all wall Gauss quadrature points
    sq_pts = Float64[]
    xq_pts = Float64[]
    yq_pts = Float64[]
    wq_pts = Float64[]
    ut_pts = Float64[]
    dt_pts = Float64[]
    umag2_int = 0.0
    umax = 0.0
    wall_len = 0.0

    for lf in sq.leaves
        on_w = if g isa CartesianBox
            wall === :top ? (lf[3] == sq.ny0 * (1 << lf[1]) - 1) : (lf[3] == 0)
        else
            _on_logical_wall(lf, side, sq)
        end
        on_w || continue
        ids = sq.elem[lf]
        if g isa CartesianBox
            hx = leaf_hx(sq, lf[1])
            x0 = lf[2] * hx
            row = wall === :top ? n : 1
            y_w = wall === :top ? 1.0 : 0.0
            for qq in 1:fd.nq
                wq = 0.5 * hx * fd.gl_w[qq]
                xq = x0 + 0.5 * (fd.gl_x[qq] + 1.0) * hx
                uxq = 0.0; uzq = 0.0; dux_dx = 0.0
                @inbounds for i in 1:n
                    gid = ids[(row - 1) * n + i]
                    b = fd.phi_v[i, qq]
                    db = fd.dphi_v[i, qq] * (2.0 / hx)
                    uxq += ux[gid] * b
                    uzq += uz[gid] * b
                    dux_dx += ux[gid] * db
                end
                vmag = hypot(uxq, uzq)
                umag2_int += wq * (uxq * uxq + uzq * uzq)
                umax = max(umax, vmag)
                wall_len += wq
                push!(sq_pts, xq); push!(xq_pts, xq); push!(yq_pts, y_w)
                push!(wq_pts, wq); push!(ut_pts, uxq); push!(dt_pts, dux_dx)
            end
        else
            fm = face_metric(g, sq, lf, side, fd)
            # Compute tangential velocity u_t(q) = u . tau at wall GLL nodes,
            # then differentiate along wall arclength: du_t/ds = (du_t/dxi) / face_jac.
            fm_gll = _mapped_face_metric(g, sq, lf, side, sq.xi)
            ut_gll = Vector{Float64}(undef, n)
            @inbounds for ii in 1:n
                gid = _logical_wall_node(ids, n, side, ii)
                txg, tyg = face_tangent(fm_gll, ii)
                ut_gll[ii] = ux[gid] * txg + uz[gid] * tyg
            end
            for qq in 1:fd.nq
                wq = face_weight(fm, fd, qq)
                jf = face_jacobian(fm, qq)
                xq, yq = face_point(fm, qq)
                uxq = 0.0; uzq = 0.0; utq = 0.0; dut_dxi = 0.0
                @inbounds for ii in 1:n
                    gid = _logical_wall_node(ids, n, side, ii)
                    b = fd.phi_v[ii, qq]
                    db = fd.dphi_v[ii, qq]
                    uxq += ux[gid] * b
                    uzq += uz[gid] * b
                    utq += ut_gll[ii] * b
                    dut_dxi += ut_gll[ii] * db
                end
                mw = measure_weight(g, xq, yq)
                jf_arc = mw > 0.0 ? (jf / mw) : jf
                dut_ds = dut_dxi / jf_arc
                # 3-D spherical surface divergence on AxisymmetricShell (`V3-P2-05`):
                # div_s(u_t e_phi) = du_t/ds + (u_t / R) * dR/ds = du_t/ds + (u_t * t_x) / x,
                # with exact L'Hopital near-pole limit `2 * du_t/ds` as `R = x -> 0`.
                div_t = if g isa AxisymmetricShell
                    if xq > _axisym_pole_tol(g)
                        txq, _ = face_tangent(fm, qq)
                        dut_ds + (utq * txq) / xq
                    else
                        2.0 * dut_ds
                    end
                else
                    dut_ds
                end
                vmag = hypot(uxq, uzq)
                umag2_int += wq * (uxq * uxq + uzq * uzq)
                umax = max(umax, vmag)
                wall_len += wq
                sq_val = if g isa PolarAnnulus || g isa FreeSurfaceAnnulus
                    phi = atan(yq, xq)
                    phi < -1.0e-12 && (phi += 2.0 * pi)
                    (wall === :top ? g.R1 : g.R0) * max(phi, 0.0)
                elseif g isa AxisymmetricShell
                    phi = atan(yq, max(xq, 0.0))
                    (wall === :top ? g.R1 : g.R0) * (phi - g.phi_min)
                else
                    xq
                end
                push!(sq_pts, sq_val); push!(xq_pts, xq); push!(yq_pts, yq)
                push!(wq_pts, wq); push!(ut_pts, utq); push!(dt_pts, div_t)
            end
        end
    end

    # Sort samples monotonically along wall coordinate `s`
    perm = sortperm(sq_pts)
    sq_pts = sq_pts[perm]; xq_pts = xq_pts[perm]; yq_pts = yq_pts[perm]
    wq_pts = wq_pts[perm]; ut_pts = ut_pts[perm]; dt_pts = dt_pts[perm]
    npts = length(sq_pts)

    usrms = wall_len > 0.0 ? sqrt(umag2_int / wall_len) : 0.0
    vrms = semquad_vrms(sq, qt, ux, uz)
    mob = vrms > 0.0 ? usrms / vrms : 0.0

    # Tackley (2000) Plateness P_80 and L2 localization
    abs_dt = abs.(dt_pts)
    tot_def = dot(wq_pts, abs_dt)
    tot_def2 = dot(wq_pts, dt_pts .^ 2)
    p80 = 0.0
    p_l2 = 0.0
    if tot_def > 1.0e-30 && wall_len > 0.0
        ord = sortperm(abs_dt; rev=true)
        target = 0.8 * tot_def
        cum_def = 0.0
        cum_len = 0.0
        for idx in ord
            d_add = wq_pts[idx] * abs_dt[idx]
            if cum_def + d_add >= target
                frac = d_add > 0.0 ? (target - cum_def) / d_add : 0.0
                cum_len += frac * wq_pts[idx]
                break
            end
            cum_def += d_add
            cum_len += wq_pts[idx]
        end
        f80 = clamp(cum_len / wall_len, 0.0, 1.0)
        p80 = 1.0 - f80 / 0.8
        p_l2 = tot_def2 > 0.0 ? clamp(1.0 - (tot_def * tot_def) / (wall_len * tot_def2), 0.0, 1.0) : 0.0
    end

    # Peak convergence (trenches: dt_pts < 0) & peak divergence (ridges: dt_pts > 0)
    idx_tr = argmin(dt_pts)
    idx_ri = argmax(dt_pts)
    peak_conv = max(-dt_pts[idx_tr], 0.0)
    peak_div = max(dt_pts[idx_ri], 0.0)
    trench_loc = (x=xq_pts[idx_tr], y=yq_pts[idx_tr], s=sq_pts[idx_tr])
    ridge_loc = (x=xq_pts[idx_ri], y=yq_pts[idx_ri], s=sq_pts[idx_ri])

    # Count distinct contiguous trench & ridge segments above threshold * rms(div_t)
    div_rms = (wall_len > 0.0 && tot_def2 > 0.0) ? sqrt(tot_def2 / wall_len) : 0.0
    thresh = Float64(boundary_threshold) * div_rms
    function _count_segments(mask::BitVector, periodic::Bool)
        any(mask) || return 0
        all(mask) && return 1
        cnt = 0
        in_seg = false
        for v in mask
            if v && !in_seg
                cnt += 1
                in_seg = true
            elseif !v
                in_seg = false
            end
        end
        if periodic && mask[1] && mask[end] && cnt > 1
            cnt -= 1
        end
        return cnt
    end
    trench_cnt = thresh > 0.0 ? _count_segments(BitVector(dt_pts .< -thresh), is_periodic) : 0
    ridge_cnt = thresh > 0.0 ? _count_segments(BitVector(dt_pts .> thresh), is_periodic) : 0

    return (u_surf_rms=usrms, u_surf_max=umax, vrms=vrms, mobility=mob,
            plateness_80=p80, plateness_l2=p_l2,
            peak_convergence=peak_conv, trench_location=trench_loc,
            peak_divergence=peak_div, ridge_location=ridge_loc,
            trench_count=trench_cnt, ridge_count=ridge_cnt,
            wall_length=wall_len, s=sq_pts, u_t=ut_pts, div_t=dt_pts)
end
