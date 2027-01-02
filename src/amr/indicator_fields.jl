# Field-specific AMR error indicators (composition, DG-SEM, free surface).

# Interior-face gradient jump + cell gradient energy h_K^2 int_K |grad u|^2 dV
# for a continuous field `u` on `sq` (without artificial Dirichlet boundary
# terms on insulating or natural walls).  Zero for constant fields.
function _semquad_interior_field_indicator(sq::SemQuad, qt::Quadtree,
                                           u::Vector{Float64})
    length(u) == sq.N ||
        throw(ArgumentError("field length ($(length(u))) != sq.N ($(sq.N))"))
    g = sq.geom
    n = sq.p + 1
    fd = make_fedata(sq.p, max(sq.p - 1, 1))
    eta = Dict{NTuple{3,Int},Float64}()
    sizehint!(eta, length(sq.leaves))
    for lf in sq.leaves
        eta[lf] = 0.0
    end
    # Interior face normal-derivative jumps
    if g isa CartesianBox
        w = SemQuadJumpWork(n)
        for pf in face_pairs(qt, g)
            L, R, dir = pf.leafL, pf.leafR, pf.dir
            wq, dL, dR = _semquad_subface_derivs!(w, sq, L, R, dir, u)
            J = 0.0
            @inbounds for q in eachindex(wq)
                J += wq[q] * (dL[q] - dR[q])^2
            end
            normal_x = dir === :xplus || dir === :xminus
            hL = normal_x ? leaf_hx(sq, L[1]) : leaf_hy(sq, L[1])
            hR = normal_x ? leaf_hx(sq, R[1]) : leaf_hy(sq, R[1])
            eta[L] += 0.5 * hL * J
            eta[R] += 0.5 * hR * J
        end
    else
        for pf in face_pairs(qt, g)
            L, R, dir = pf.leafL, pf.leafR, pf.dir
            sideR = _flip_dir(dir)
            fm = _mapped_face_metric(g, sq, R, sideR, sq.xi)
            J = 0.0
            @inbounds for q in 1:n
                tq = sq.xi[q]
                xiR, etaR = _wall_ref_point(sideR, tq)
                dR = _mapped_normal_derivative(g, sq, u, R, xiR, etaR,
                                               fm.nx[q], fm.ny[q])
                S, T = global_logical(sq, R, xiR, etaR)
                xiL, etaL = leaf_ref(sq, L, S, T)
                if qt.seam === :periodic && (dir === :yplus || dir === :yminus)
                    nL = leaf_nside_y(sq, L[1])
                    etaL < -1.0 && (etaL += 2.0 * nL)
                    etaL > 1.0 && (etaL -= 2.0 * nL)
                elseif qt.seam === :periodic_x && (dir === :xplus || dir === :xminus)
                    nL = leaf_nside_x(sq, L[1])
                    xiL < -1.0 && (xiL += 2.0 * nL)
                    xiL > 1.0 && (xiL -= 2.0 * nL)
                end
                dL = _mapped_normal_derivative(g, sq, u, L, xiL, etaL,
                                               fm.nx[q], fm.ny[q])
                J += fm.jac[q] * sq.w[q] * (dL - dR)^2
            end
            hL = leaf_normal_size(g, sq, L, dir)
            hR = leaf_normal_size(g, sq, R, sideR)
            eta[L] += 0.5 * hL * J
            eta[R] += 0.5 * hR * J
        end
    end
    # Cell interior gradient energy h_K^2 int_K |grad u|^2 dV
    for lf in sq.leaves
        ids = sq.elem[lf]
        acc = 0.0
        if g isa CartesianBox
            hx = leaf_hx(sq, lf[1]); hy = leaf_hy(sq, lf[1])
            h2 = hx * hy
            for qy in 1:fd.nq, qx in 1:fd.nq
                w = 0.25 * hx * hy * fd.gl_w[qx] * fd.gl_w[qy]
                gx = 0.0; gy = 0.0
                @inbounds for j in 1:n, i in 1:n
                    uk = u[ids[(j - 1) * n + i]]
                    gx += uk * fd.dphi_v[i, qx] * fd.phi_v[j, qy] * (2.0 / hx)
                    gy += uk * fd.phi_v[i, qx] * fd.dphi_v[j, qy] * (2.0 / hy)
                end
                acc += w * (gx * gx + gy * gy)
            end
            eta[lf] += h2 * acc
        else
            lm = leaf_metric(g, sq, lf, fd)
            is_ax = g isa AxisymmetricShell
            area = 0.0
            for qy in 1:fd.nq, qx in 1:fd.nq
                w = quad_measure(lm, fd, qx, qy)
                # `h_K^2` is the 2-D meridional cell area; on AxisymmetricShell
                # `quad_measure` already folds `2*pi*R`, so strip it to avoid
                # squaring the azimuthal factor (`V6-P1-04`).
                area += is_ax ? (w / max(2.0 * pi * lm.xq[(qy - 1) * fd.nq + qx], 1.0e-300)) : w
                gx = 0.0; gy = 0.0
                @inbounds for j in 1:n, i in 1:n
                    uk = u[ids[(j - 1) * n + i]]
                    bgx, bgy = basis_grad(lm, fd, qx, qy, i, j)
                    gx += uk * bgx
                    gy += uk * bgy
                end
                acc += w * (gx * gx + gy * gy)
            end
            eta[lf] += area * acc
        end
    end
    return eta
end

# Accumulate physical DG face-value jump + interior gradient energy for one DGField.
function _accumulate_dg_indicator!(eta::Dict{NTuple{3,Int},Float64},
                                   sq::SemQuad, qt::Quadtree, f)
    g = sq.geom
    n = sq.p + 1
    rule = gll_rule_cached(sq.p)
    fd = make_fedata(sq.p, max(sq.p - 1, 1))
    Lb = Vector{Float64}(undef, n)
    dLb = Vector{Float64}(undef, n)
    # 1. Interior face jumps (h_n / 2) * int_F [C]^2 ds
    fps = face_pairs(qt, g)
    for pf in fps
        L, R, dir = pf.leafL, pf.leafR, pf.dir
        liL = f.leaf_index[L]
        liR = f.leaf_index[R]
        sideR = _flip_dir(dir)
        J = 0.0
        if g isa CartesianBox
            vertical = dir === :xplus || dir === :xminus
            hL = leaf_hy(sq, L[1]); hR = leaf_hy(sq, R[1])
            hxL = leaf_hx(sq, L[1]); hxR = leaf_hx(sq, R[1])
            yL = L[3] * hL; yR = R[3] * hR
            xL = L[2] * hxL; xR = R[2] * hxR
            hw = vertical ? 0.5 * hR : 0.5 * hxR
            iFL = (dir === :xplus || dir === :yplus) ? n : 1
            iFR = (dir === :xplus || dir === :yplus) ? 1 : n
            @inbounds for q in 1:n
                wq = hw * sq.w[q]
                cR = vertical ? f.vals[(q - 1) * n + iFR, liR] :
                                f.vals[(iFR - 1) * n + q, liR]
                pos = vertical ? (yR + 0.5 * (sq.xi[q] + 1.0) * hR) :
                                 (xR + 0.5 * (sq.xi[q] + 1.0) * hxR)
                xiL = vertical ? (2.0 * (pos - yL) / hL - 1.0) :
                                 (2.0 * (pos - xL) / hxL - 1.0)
                lagrange_eval!(Lb, dLb, rule, xiL)
                cL = 0.0
                for a in 1:n
                    val_a = vertical ? f.vals[(a - 1) * n + iFL, liL] :
                                       f.vals[(iFL - 1) * n + a, liL]
                    cL += Lb[a] * val_a
                end
                J += wq * (cL - cR)^2
            end
            h_nL = vertical ? hxL : hL
            h_nR = vertical ? hxR : hR
            eta[L] += 0.5 * h_nL * J
            eta[R] += 0.5 * h_nR * J
        else
            fm = _mapped_face_metric(g, sq, R, sideR, sq.xi)
            Lx = Vector{Float64}(undef, n)
            Ly = Vector{Float64}(undef, n)
            @inbounds for q in 1:n
                tq = sq.xi[q]
                xiR, etaR = _wall_ref_point(sideR, tq)
                # Evaluate DG trace on R at GLL node
                cR = if sideR === :xminus
                    f.vals[(q - 1) * n + 1, liR]
                elseif sideR === :xplus
                    f.vals[(q - 1) * n + n, liR]
                elseif sideR === :yminus
                    f.vals[q, liR]
                else
                    f.vals[(n - 1) * n + q, liR]
                end
                S, T = global_logical(sq, R, xiR, etaR)
                xiL, etaL = leaf_ref(sq, L, S, T)
                if qt.seam === :periodic && (dir === :yplus || dir === :yminus)
                    nL = leaf_nside_y(sq, L[1])
                    etaL < -1.0 && (etaL += 2.0 * nL)
                    etaL > 1.0 && (etaL -= 2.0 * nL)
                elseif qt.seam === :periodic_x && (dir === :xplus || dir === :xminus)
                    nL = leaf_nside_x(sq, L[1])
                    xiL < -1.0 && (xiL += 2.0 * nL)
                    xiL > 1.0 && (xiL -= 2.0 * nL)
                end
                lagrange_eval!(Lx, dLb, rule, xiL)
                lagrange_eval!(Ly, dLb, rule, etaL)
                cL = 0.0
                for j in 1:n
                    lyj = Ly[j]
                    off = (j - 1) * n
                    for i in 1:n
                        cL += f.vals[off + i, liL] * Lx[i] * lyj
                    end
                end
                J += fm.jac[q] * sq.w[q] * (cL - cR)^2
            end
            hL = leaf_normal_size(g, sq, L, dir)
            hR = leaf_normal_size(g, sq, R, sideR)
            eta[L] += 0.5 * hL * J
            eta[R] += 0.5 * hR * J
        end
    end
    # 2. Cell interior gradient energy h_K^2 int_K |grad C|^2 dV
    for lf in sq.leaves
        li = f.leaf_index[lf]
        acc = 0.0
        if g isa CartesianBox
            hx = leaf_hx(sq, lf[1]); hy = leaf_hy(sq, lf[1])
            for qy in 1:fd.nq, qx in 1:fd.nq
                w = 0.25 * hx * hy * fd.gl_w[qx] * fd.gl_w[qy]
                gx = 0.0; gy = 0.0
                @inbounds for j in 1:n, i in 1:n
                    ck = f.vals[(j - 1) * n + i, li]
                    gx += ck * fd.dphi_v[i, qx] * fd.phi_v[j, qy] * (2.0 / hx)
                    gy += ck * fd.phi_v[i, qx] * fd.dphi_v[j, qy] * (2.0 / hy)
                end
                acc += w * (gx * gx + gy * gy)
            end
            eta[lf] += (hx * hy) * acc
        else
            lm = leaf_metric(g, sq, lf, fd)
            is_ax = g isa AxisymmetricShell
            area = 0.0
            for qy in 1:fd.nq, qx in 1:fd.nq
                w = quad_measure(lm, fd, qx, qy)
                area += is_ax ? (w / max(2.0 * pi * lm.xq[(qy - 1) * fd.nq + qx], 1.0e-300)) : w
                gx = 0.0; gy = 0.0
                @inbounds for j in 1:n, i in 1:n
                    ck = f.vals[(j - 1) * n + i, li]
                    bgx, bgy = basis_grad(lm, fd, qx, qy, i, j)
                    gx += ck * bgx
                    gy += ck * bgy
                end
                acc += w * (gx * gx + gy * gy)
            end
            eta[lf] += area * acc
        end
    end
    return eta
end

"""
    semquad_composition_indicator(sq, qt, comp=nothing; dg_fields=nothing)
        -> Dict{NTuple{3,Int},Float64}

Per-leaf AMR error indicator tracking sharp compositional interfaces across
either Eulerian [`DGField`](@ref)s (`dg_fields`: interior face value jumps
`(h/2) int_F [C]^2 ds` plus cell gradient energy `|K| int_K |grad C|^2 dV`) or
continuous nodal compositional field(s) `comp` (`Vector{Float64}` or
`Vector{Vector{Float64}}`: interior normal-gradient jumps plus cell gradient
energy).  Identically zero for spatially uniform compositions.
"""
function semquad_composition_indicator(sq::SemQuad, qt::Quadtree,
                                       comp=nothing; dg_fields=nothing)
    eta = Dict{NTuple{3,Int},Float64}()
    sizehint!(eta, length(sq.leaves))
    for lf in sq.leaves
        eta[lf] = 0.0
    end
    if dg_fields !== nothing
        dlist = dg_fields isa AbstractVector ? dg_fields : (dg_fields,)
        for f in dlist
            _accumulate_dg_indicator!(eta, sq, qt, f)
        end
        return eta
    end
    comp === nothing && return eta
    clist = comp isa AbstractVector{<:Real} ? (Vector{Float64}(comp),) : comp
    for c in clist
        ec = _semquad_interior_field_indicator(sq, qt, Vector{Float64}(c))
        for (lf, v) in ec
            eta[lf] = get(eta, lf, 0.0) + v
        end
    end
    return eta
end

"""
    semquad_free_surface_indicator(sq, qt; geom=sq.geom, top=true, bot=false,
                                   strip=0.1) -> Dict{NTuple{3,Int},Float64}

Per-leaf AMR error indicator prioritising elements near active free surfaces
(`top` and/or `bot`), weighted by local topographic slope and curvature
`1 + (h')^2 + |h''|` on [`FreeSurfaceBox`](@ref) (or proximity decay
`exp(-d / strip)` on static geometries).
"""
function semquad_free_surface_indicator(sq::SemQuad, qt::Quadtree;
                                        geom::AbstractGeometry=sq.geom,
                                        top::Bool=true, bot::Bool=false,
                                        strip::Float64=0.1)
    (isfinite(strip) && strip > 0.0) ||
        throw(ArgumentError("strip must be finite and > 0 (got $strip)"))
    eta = Dict{NTuple{3,Int},Float64}()
    sizehint!(eta, length(sq.leaves))
    for lf in sq.leaves
        eta[lf] = 0.0
    end
    (top || bot) || return eta
    fd = make_fedata(sq.p, max(sq.p - 1, 1))
    is_fs_box = geom isa FreeSurfaceBox
    is_fs_ann = geom isa FreeSurfaceAnnulus
    h_span = _geom_height_span(geom)
    inv_h_span = 1.0 / h_span
    for lf in sq.leaves
        lm = geom isa CartesianBox ? nothing : leaf_metric(geom, sq, lf, fd)
        hx = geom isa CartesianBox ? leaf_hx(sq, lf[1]) : 0.0
        hy = geom isa CartesianBox ? leaf_hy(sq, lf[1]) : 0.0
        x0 = geom isa CartesianBox ? lf[2] * hx : 0.0
        y0 = geom isa CartesianBox ? lf[3] * hy : 0.0
        acc = 0.0
        for qy in 1:fd.nq, qx in 1:fd.nq
            if geom isa CartesianBox
                x = x0 + 0.5 * (fd.gl_x[qx] + 1.0) * hx
                y = y0 + 0.5 * (fd.gl_x[qy] + 1.0) * hy
                w = 0.25 * hx * hy * fd.gl_w[qx] * fd.gl_w[qy]
                h = y
            else
                x, y = quad_point(lm, sq, lf, fd, qx, qy)
                w = quad_measure(lm, fd, qx, qy)
                h = h_span == 1.0 ? height(geom, x, y) : height(geom, x, y) * inv_h_span
            end
            s_val = 0.0
            if top
                d_top = max(1.0 - h, 0.0)
                if d_top <= 5.0 * strip
                    wt = exp(-d_top / strip)
                    if is_fs_box
                        _, dh1, dh2 = _fs_spline_eval(geom.xs, geom.top_h, geom.top_m,
                                                      geom.uniform, geom.inv_dx, x)
                        wt *= (1.0 + dh1 * dh1 + abs(dh2))
                    elseif is_fs_ann
                        phi = _fsa_phi_from_xy(geom, x, y)
                        _, dh1, dh2 = _fs_spline_eval(geom.phis, geom.top_h, geom.top_m,
                                                      geom.uniform, geom.inv_dphi, phi)
                        inv_r = 1.0 / geom.R1
                        wt *= (1.0 + (dh1 * inv_r)^2 + abs(dh2) * inv_r * inv_r)
                    end
                    s_val += wt
                end
            end
            if bot
                d_bot = max(h, 0.0)
                if d_bot <= 5.0 * strip
                    wb = exp(-d_bot / strip)
                    if is_fs_box
                        _, db1, db2 = _fs_spline_eval(geom.xs, geom.bot_h, geom.bot_m,
                                                      geom.uniform, geom.inv_dx, x)
                        wb *= (1.0 + db1 * db1 + abs(db2))
                    elseif is_fs_ann
                        phi = _fsa_phi_from_xy(geom, x, y)
                        _, db1, db2 = _fs_spline_eval(geom.phis, geom.bot_h, geom.bot_m,
                                                      geom.uniform, geom.inv_dphi, phi)
                        inv_r = 1.0 / geom.R0
                        wb *= (1.0 + (db1 * inv_r)^2 + abs(db2) * inv_r * inv_r)
                    end
                    s_val += wb
                end
            end
            acc += w * s_val
        end
        eta[lf] = acc
    end
    return eta
end
