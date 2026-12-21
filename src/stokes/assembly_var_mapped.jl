# ---------------------------------------------------------------------------
# Cut 2: the **mapped** leaf kernel.
#
# This is a separate body, not a reroute of the box one.  The box body above is
# the historical arithmetic character for character (`2.0/hx` folded into the
# gradient, `0.25*hx*hy*gl_w`, Cartesian point map) and it is what keeps the
# nine state-dump hashes; GEOM_DESIGN §4.1/§4.3 forbid routing it through
# `J = diag(hx/2, hy/2)` (F1) or re-associating the weight tree (F3).  The mapped
# body below gets the same three quantities from the geometry metric instead:
#
#   (x, y)    = quad_point(lm, su, lf, fd, qx, qy)      # element_map at the
#                                                        # Gauss point (cached)
#   w         = quad_measure(lm, fd, qx, qy)            # detJ * gl_w * gl_w
#   (gx, gz)  = basis_grad(lm, fd, qx, qy, i, j)        # J^{-T} chain rule
#
# and everything downstream — the viscosity closure, the four stiffness
# accumulations, the deviatoric correction, the elastic/geometric branches, the
# B block, the load — is the same expression tree as the box kernel, which is
# why the two kernels agree to round-off when the mapped metric is fed the box
# map (G268).  `metrics` is the precomputed per-leaf metric vector (built once
# per assembly call, `leaf_metric(g, su, lf, fd)`), so the quadrature loop only
# indexes flat `Vector{Float64}`s (GEOM_DESIGN §2.5: no map evaluation in the
# loop).
#
# Features that are not routed through the metric in cut 2 (the strain-rate
# Jacobian `Kgeo`, the pressure-derivative block `Kp`, the 2b elastic load, the
# density-multiplier finite differences) are **refused** for a mapped geometry in
# `_solve_semquad_stokes_var_core`; they stay box-only until a cut gates them.
# ---------------------------------------------------------------------------
@noinline function _semquad_assemble_block_mapped!(buf::SemQuadAsmBuf, cfg::SemQuadAsmCfg,
                                         metrics::Vector{MappedLeafMetric},
                                         su::SemQuad, sp::Union{SemQuad,SemDGP},
                                         leaves::Vector{NTuple{3,Int}},
                                         lo::Int, hi::Int,
                                         eta_fun::Function, fx::Function,
                                         fz::Function, fd::FEData;
                                         is_axisym::Bool=false)
    hi < lo && return buf
    n = su.p + 1
    q = sp.p
    nv = n * n
    is_dgp = sp isa SemDGP
    npq = _pressure_nloc(sp)
    nu = su.N
    a2 = cfg.a2
    c2 = 2.0 / 3.0
    deviatoric = cfg.deviatoric
    mf_path = cfg.mf_path
    elastic = cfg.elastic
    geo_u = cfg.geo_u
    geo_coef = cfg.geo_coef
    geo_spd_safety = cfg.geo_spd_safety
    dp_u = cfg.dp_u
    dp_pfield = cfg.dp_pfield
    dp_coef = cfg.dp_coef
    IK = buf.IK; JK = buf.JK; VK = buf.VK
    IB = buf.IB; JB = buf.JB; VB = buf.VB
    IG = buf.IG; JG = buf.JG; VG = buf.VG
    IP = buf.IP; JP = buf.JP; VP = buf.VP
    fv = buf.fv
    etaq_buf = buf.etaq
    eqi = 0
    scr = buf.scr
    phi = scr.phi; gx = scr.gx; gz = scr.gz
    Kloc = scr.Kloc; Bloc = scr.Bloc; floc = scr.floc
    Kgloc = scr.Kgloc; Kploc = scr.Kploc
    phir = is_axisym ? Vector{Float64}(undef, nv) : Float64[]
    pvals = is_dgp ? Vector{Float64}(undef, npq) : Float64[]
    for it in lo:hi
        lf = leaves[it]
        lm = metrics[it]
        uids = su.elem[lf]
        pids = sp.elem[lf]
        xc = 0.0; yc = 0.0; inv_sx = 1.0; inv_sy = 1.0
        if is_dgp
            li_p = (sp::SemDGP).leaf_index[lf]
            xc, yc = (sp::SemDGP).centers[li_p]
            sx, sy = (sp::SemDGP).scales[li_p]
            inv_sx = 1.0 / sx; inv_sy = 1.0 / sy
        end
        fill!(Kloc, 0.0); fill!(Bloc, 0.0); fill!(floc, 0.0)
        geo_u === nothing || fill!(Kgloc, 0.0)
        dp_u === nothing || fill!(Kploc, 0.0)
        for qy in 1:fd.nq, qx in 1:fd.nq
            x, y = quad_point(lm, su, lf, fd, qx, qy)
            w = quad_measure(lm, fd, qx, qy)
            etaq = 0.0
            if !mf_path
                etaq = eta_fun(x, y)
                _require_eta!(etaq, x, y)
                isempty(etaq_buf) || (etaq_buf[eqi += 1] = etaq)
            end
            invR = is_axisym ? (1.0 / x) : 0.0
            for j in 1:n, i in 1:n
                k = (j - 1) * n + i
                phi[k] = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                gx[k], gz[k] = basis_grad(lm, fd, qx, qy, i, j)
                is_axisym && (phir[k] = phi[k] * invR)
            end
            fxv = fx(x, y)
            fzv = fz(x, y)
            _require_load!(fxv, "the Stokes body force fx(x, y)", x, y)
            _require_load!(fzv, "the Stokes body force fz(x, y)", x, y)
            for k in 1:nv
                floc[k] += w * fxv * phi[k]
                floc[nv + k] += w * fzv * phi[k]
            end
            if elastic !== nothing
                txx_q = 0.0; tyy_q = 0.0; txy_q = 0.0
                @inbounds for k in 1:nv
                    p_k = phi[k]
                    gk = uids[k]
                    txx_q += elastic[1][gk] * p_k
                    tyy_q += elastic[2][gk] * p_k
                    txy_q += elastic[3][gk] * p_k
                end
                if is_axisym
                    # Deviatoric hoop stress tau_phiphi = -(tau_RR + tau_zz)
                    tpp_q = -(txx_q + tyy_q)
                    @inbounds for k in 1:nv
                        floc[k] -= w * (txx_q * gx[k] + txy_q * gz[k] + tpp_q * phir[k])
                        floc[nv + k] -= w * (tyy_q * gz[k] + txy_q * gx[k])
                    end
                else
                    @inbounds for k in 1:nv
                        floc[k] -= w * (txx_q * gx[k] + txy_q * gz[k])
                        floc[nv + k] -= w * (tyy_q * gz[k] + txy_q * gx[k])
                    end
                end
            end
            if !mf_path
                if is_axisym
                    if deviatoric
                        for l in 1:nv
                            xl = gx[l]; zl = gz[l]; pl = phir[l]
                            @simd for k in 1:nv
                                xk = gx[k]; zk = gz[k]; pk = phir[k]
                                Kloc[k, l] += etaq * (a2 * xk * xl + zk * zl +
                                                      a2 * pk * pl - c2 * (xk * pl + pk * xl)) * w
                                Kloc[k, nv + l] += etaq * (zk * xl - c2 * (xk + pk) * zl) * w
                                Kloc[nv + k, l] += etaq * (xk * zl - c2 * zk * (xl + pl)) * w
                                Kloc[nv + k, nv + l] += etaq * (a2 * zk * zl + xk * xl) * w
                            end
                        end
                    else
                        for l in 1:nv
                            xl = gx[l]; zl = gz[l]; pl = phir[l]
                            @simd for k in 1:nv
                                Kloc[k, l] += etaq * (a2 * gx[k] * xl + gz[k] * zl +
                                                      2.0 * phir[k] * pl) * w
                                Kloc[k, nv + l] += etaq * (gz[k] * xl) * w
                                Kloc[nv + k, l] += etaq * (gx[k] * zl) * w
                                Kloc[nv + k, nv + l] += etaq * (a2 * gz[k] * zl + gx[k] * xl) * w
                            end
                        end
                    end
                elseif deviatoric
                    for l in 1:nv
                        xl = gx[l]; zl = gz[l]
                        @simd for k in 1:nv
                            Kloc[k, l] += etaq * (a2 * gx[k] * xl + gz[k] * zl) * w
                            Kloc[k, nv + l] += etaq * (gz[k] * xl -
                                                       (2.0 / 3.0) * gx[k] * zl) * w
                            Kloc[nv + k, l] += etaq * (gx[k] * zl -
                                                       (2.0 / 3.0) * gz[k] * xl) * w
                            Kloc[nv + k, nv + l] += etaq * (a2 * gz[k] * zl + gx[k] * xl) * w
                        end
                    end
                else
                    for l in 1:nv
                        xl = gx[l]; zl = gz[l]
                        @simd for k in 1:nv
                            Kloc[k, l] += etaq * (a2 * gx[k] * xl + gz[k] * zl) * w
                            Kloc[k, nv + l] += etaq * (gz[k] * xl) * w
                            Kloc[nv + k, l] += etaq * (gx[k] * zl) * w
                            Kloc[nv + k, nv + l] += etaq * (a2 * gz[k] * zl + gx[k] * xl) * w
                        end
                    end
                end
            end
            if geo_u !== nothing
                duxdx = 0.0; duxdy = 0.0; duzdx = 0.0; duzdy = 0.0; ux_q = 0.0
                for k in 1:nv
                    uxk = geo_u[uids[k]]
                    uzk = geo_u[nu + uids[k]]
                    duxdx += uxk * gx[k]
                    duxdy += uxk * gz[k]
                    duzdx += uzk * gx[k]
                    duzdy += uzk * gz[k]
                    is_axisym && (ux_q += uxk * phi[k])
                end
                exd = duxdx; ezd = duzdy
                exz = 0.5 * (duxdy + duzdx)
                ephi = is_axisym ? (ux_q * invR) : 0.0
                edot = sqrt(max(0.5 * (exd * exd + ezd * ezd + ephi * ephi +
                                       2.0 * exz * exz), 0.0))
                deta_q = edot > 0.0 ? geo_coef(x, y, edot) : 0.0
                if deviatoric
                    tr3 = (exd + ezd + ephi) * (1.0 / 3.0)
                    dxd = exd - tr3
                    dzd = ezd - tr3
                    dphi_d = is_axisym ? (ephi - tr3) : 0.0
                else
                    dxd = exd
                    dzd = ezd
                    dphi_d = ephi
                end
                if geo_spd_safety > 0.0 && deta_q != 0.0
                    d_a = is_axisym ?
                          _spd_factor_3d(etaq, deta_q, edot, exd, ezd, ephi, exz,
                                         dxd, dzd, dphi_d, exz; safety=geo_spd_safety) :
                          spd_factor(etaq, deta_q, edot, exd, ezd, exz,
                                     dxd, dzd, exz; safety=geo_spd_safety)
                else
                    d_a = 1.0
                end
                gc = edot > 0.0 ? d_a * deta_q / edot : 0.0
                if gc != 0.0
                    for k in 1:nv
                        Tux_k = dxd * gx[k] + exz * gz[k] + (is_axisym ? dphi_d * phir[k] : 0.0)
                        Tuz_k = dzd * gz[k] + exz * gx[k]
                        for l in 1:nv
                            Dux_l = exd * gx[l] + exz * gz[l] + (is_axisym ? ephi * phir[l] : 0.0)
                            Duz_l = ezd * gz[l] + exz * gx[l]
                            Kgloc[k, l] += gc * Tux_k * Dux_l * w
                            Kgloc[k, nv + l] += gc * Tux_k * Duz_l * w
                            Kgloc[nv + k, l] += gc * Tuz_k * Dux_l * w
                            Kgloc[nv + k, nv + l] += gc * Tuz_k * Duz_l * w
                        end
                    end
                end
            end
            is_dgp && _dgp_basis!(pvals, q, (x - xc) * inv_sx, (y - yc) * inv_sy)
            if dp_u !== nothing
                duxdx = 0.0; duxdy = 0.0; duzdx = 0.0; duzdy = 0.0; ux_q = 0.0
                for k in 1:nv
                    uxk = dp_u[uids[k]]
                    uzk = dp_u[nu + uids[k]]
                    duxdx += uxk * gx[k]
                    duxdy += uxk * gz[k]
                    duzdx += uzk * gx[k]
                    duzdy += uzk * gz[k]
                    is_axisym && (ux_q += uxk * phi[k])
                end
                dp_exd = duxdx; dp_ezd = duzdy
                dp_exz = 0.5 * (duxdy + duzdx)
                dp_ephi = is_axisym ? (ux_q * invR) : 0.0
                dp_edot = sqrt(max(0.5 * (dp_exd * dp_exd + dp_ezd * dp_ezd +
                                          dp_ephi * dp_ephi + 2.0 * dp_exz * dp_exz), 0.0))
                dp_p = 0.0
                if is_dgp
                    @inbounds for lp in 1:npq
                        dp_p += dp_pfield[pids[lp]] * pvals[lp]
                    end
                else
                    for b in 1:(q + 1), a in 1:(q + 1)
                        dp_p += dp_pfield[pids[(b - 1) * (q + 1) + a]] *
                                fd.phi_p[a, qx] * fd.phi_p[b, qy]
                    end
                end
                dp_c = dp_coef(x, y, dp_edot, dp_p)
                if dp_c != 0.0
                    if deviatoric
                        tr3 = (dp_exd + dp_ezd + dp_ephi) * (1.0 / 3.0)
                        dp_dxd = dp_exd - tr3
                        dp_dzd = dp_ezd - tr3
                        dp_dphi = is_axisym ? (dp_ephi - tr3) : 0.0
                    else
                        dp_dxd = dp_exd
                        dp_dzd = dp_ezd
                        dp_dphi = dp_ephi
                    end
                    if is_dgp
                        for lp in 1:npq
                            psp = pvals[lp]
                            for k in 1:nv
                                Kploc[k, lp] += 2.0 * dp_c * psp *
                                                (dp_dxd * gx[k] + dp_exz * gz[k] +
                                                 (is_axisym ? dp_dphi * phir[k] : 0.0)) * w
                                Kploc[nv + k, lp] += 2.0 * dp_c * psp *
                                                     (dp_dzd * gz[k] + dp_exz * gx[k]) * w
                            end
                        end
                    else
                        for b in 1:(q + 1), a in 1:(q + 1)
                            lp = (b - 1) * (q + 1) + a
                            psp = fd.phi_p[a, qx] * fd.phi_p[b, qy]
                            for k in 1:nv
                                Kploc[k, lp] += 2.0 * dp_c * psp *
                                                (dp_dxd * gx[k] + dp_exz * gz[k] +
                                                 (is_axisym ? dp_dphi * phir[k] : 0.0)) * w
                                Kploc[nv + k, lp] += 2.0 * dp_c * psp *
                                                     (dp_dzd * gz[k] + dp_exz * gx[k]) * w
                            end
                        end
                    end
                end
            end
            if is_dgp
                if is_axisym
                    @inbounds for l in 1:npq
                        ps = pvals[l]
                        for k in 1:nv
                            Bloc[l, k] += ps * (gx[k] + phir[k]) * w
                            Bloc[l, nv + k] += ps * gz[k] * w
                        end
                    end
                else
                    @inbounds for l in 1:npq
                        ps = pvals[l]
                        for k in 1:nv
                            Bloc[l, k] += ps * gx[k] * w
                            Bloc[l, nv + k] += ps * gz[k] * w
                        end
                    end
                end
            else
                if is_axisym
                    for b in 1:(q + 1), a in 1:(q + 1)
                        l = (b - 1) * (q + 1) + a
                        ps = fd.phi_p[a, qx] * fd.phi_p[b, qy]
                        for k in 1:nv
                            Bloc[l, k] += ps * (gx[k] + phir[k]) * w
                            Bloc[l, nv + k] += ps * gz[k] * w
                        end
                    end
                else
                    for b in 1:(q + 1), a in 1:(q + 1)
                        l = (b - 1) * (q + 1) + a
                        ps = fd.phi_p[a, qx] * fd.phi_p[b, qy]
                        for k in 1:nv
                            Bloc[l, k] += ps * gx[k] * w
                            Bloc[l, nv + k] += ps * gz[k] * w
                        end
                    end
                end
            end
        end
        for k in 1:nv
            g = uids[k]
            fv[g] += floc[k]
            fv[nu + g] += floc[nv + k]
            mf_path && continue
            for l in 1:nv
                gl = uids[l]
                push!(IK, g); push!(JK, gl); push!(VK, Kloc[k, l])
                push!(IK, nu + g); push!(JK, nu + gl); push!(VK, Kloc[nv + k, nv + l])
                push!(IK, g); push!(JK, nu + gl); push!(VK, Kloc[k, nv + l])
                push!(IK, nu + g); push!(JK, gl); push!(VK, Kloc[nv + k, l])
            end
        end
        if geo_u !== nothing
            for k in 1:nv
                g = uids[k]
                for l in 1:nv
                    gl = uids[l]
                    push!(IG, g); push!(JG, gl); push!(VG, Kgloc[k, l])
                    push!(IG, nu + g); push!(JG, nu + gl); push!(VG, Kgloc[nv + k, nv + l])
                    push!(IG, g); push!(JG, nu + gl); push!(VG, Kgloc[k, nv + l])
                    push!(IG, nu + g); push!(JG, gl); push!(VG, Kgloc[nv + k, l])
                end
            end
        end
        if dp_u !== nothing
            for l in 1:npq
                pg = pids[l]
                for k in 1:nv
                    v1 = Kploc[k, l]
                    v2 = Kploc[nv + k, l]
                    if v1 != 0.0
                        push!(IP, uids[k]); push!(JP, pg); push!(VP, v1)
                    end
                    if v2 != 0.0
                        push!(IP, nu + uids[k]); push!(JP, pg); push!(VP, v2)
                    end
                end
            end
        end
        for l in 1:npq
            pg = pids[l]
            for k in 1:nv
                push!(IB, pg); push!(JB, uids[k]); push!(VB, Bloc[l, k])
                push!(IB, pg); push!(JB, nu + uids[k]); push!(VB, Bloc[l, nv + k])
            end
        end
    end
    return buf
end
