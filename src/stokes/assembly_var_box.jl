# Assemble leaves `lo:hi` into `buf` (the buffers are per block, so this is
# safe to run concurrently on disjoint leaf ranges).
@noinline function _semquad_assemble_block!(buf::SemQuadAsmBuf, cfg::SemQuadAsmCfg,
                                  su::SemQuad, sp::SemQuad,
                                  leaves::Vector{NTuple{3,Int}}, lo::Int, hi::Int,
                                  eta_fun::Function, fx::Function, fz::Function,
                                  fd::FEData, pleaves::Set{NTuple{3,Int}})
    hi < lo && return buf
    n = su.p + 1
    q = sp.p
    nv = n * n
    npq = (q + 1)^2
    nu = su.N
    a2 = cfg.a2
    deviatoric = cfg.deviatoric
    mf_path = cfg.mf_path
    geo_u = cfg.geo_u
    geo_coef = cfg.geo_coef
    geo_spd_safety = cfg.geo_spd_safety
    dp_u = cfg.dp_u
    dp_pfield = cfg.dp_pfield
    dp_coef = cfg.dp_coef
    elastic = cfg.elastic
    IK = buf.IK; JK = buf.JK; VK = buf.VK
    IB = buf.IB; JB = buf.JB; VB = buf.VB
    IG = buf.IG; JG = buf.JG; VG = buf.VG
    IP = buf.IP; JP = buf.JP; VP = buf.VP
    fv = buf.fv
    etaq_buf = buf.etaq
    eqi = 0
    scr = buf.scr
    phi = scr.phi; gx = scr.gx; gz = scr.gz
    Kloc = scr.Kloc; Kgloc = scr.Kgloc; Bloc = scr.Bloc; floc = scr.floc
    Kploc = scr.Kploc
    for it in lo:hi
        lf = leaves[it]
        hx = leaf_hx(su, lf[1]); hy = leaf_hy(su, lf[1])
        x0 = lf[2] * hx; y0 = lf[3] * hy
        uids = su.elem[lf]
        pids = sp.elem[lf]
        fill!(Kloc, 0.0); fill!(Kgloc, 0.0); fill!(Bloc, 0.0); fill!(floc, 0.0)
        if dp_u !== nothing
            fill!(Kploc, 0.0)
        end
        for qy in 1:fd.nq, qx in 1:fd.nq
            x = x0 + 0.5 * (fd.gl_x[qx] + 1.0) * hx
            y = y0 + 0.5 * (fd.gl_x[qy] + 1.0) * hy
            w = 0.25 * hx * hy * fd.gl_w[qx] * fd.gl_w[qy]
            # The viscosity enters the leaf assembly only through `K` and the
            # two Jacobian blocks, all of which are skipped on the matrix-free
            # path (`mf_path`): the operator's own eta field
            # (`semquad_eta_field`) samples the same points.  Evaluating the
            # closure here anyway cost 0.15 s of the F setup at one thread
            # (131 008 calls, measured). `etaq` stays
            # defined so the `K`-forming branches below compile unchanged.
            etaq = 0.0
            if !mf_path
                etaq = eta_fun(x, y)
                # F5/F6 guard: a NaN/Inf or non-positive viscosity is refused
                # here (cold throw path, one branch per quadrature point) instead
                # of silently producing NaN stiffness entries or a wrong field.
                _require_eta!(etaq, x, y)
                isempty(etaq_buf) || (etaq_buf[eqi += 1] = etaq)
            end
            for j in 1:n, i in 1:n
                k = (j - 1) * n + i
                phi[k] = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                gx[k] = fd.dphi_v[i, qx] * fd.phi_v[j, qy] * (2.0 / hx)
                gz[k] = fd.phi_v[i, qx] * fd.dphi_v[j, qy] * (2.0 / hy)
            end
            # Performance (ported from an earlier revision): fx/fz are spatially varying but
            # constant over the element basis loop; evaluating them once per
            # quadrature point instead of 2*nv times cuts the closure calls from
            # 1.4M to 158k on the 8800-leaf tree (measured ~0.5 s -> ~0.05 s).
            # Identical values.
            fxv = fx(x, y)
            fzv = fz(x, y)
            # F5 guard: the assembled body-force load must be finite; name the
            # closure and the point instead of letting NaN reach `fv`.  The
            # coordinates are passed as numbers: an interpolated message string
            # would allocate per quadrature point (measured +3 MB per solve).
            _require_load!(fxv, "the Stokes body force fx(x, y)", x, y)
            _require_load!(fzv, "the Stokes body force fz(x, y)", x, y)
            for k in 1:nv
                floc[k] += w * fxv * phi[k]
                floc[nv + k] += w * fzv * phi[k]
            end
            # 2b step 2: the elastic force term, `-int tau : eps(v)` with the
            # nodal previous-step stress field (`a tau^n`, scaled by the driver).
            # It reuses this quadrature loop and the same velocity basis the
            # stiffness above uses: `tau` is evaluated at the Gauss point with
            # the Q2 interpolation and contracted with the basis gradients,
            #     tau : eps(v) = tau_xx dv_x/dx + tau_yy dv_y/dy
            #                    + tau_xy (dv_x/dy + dv_y/dx),
            # so the x-test row is `-(tau_xx gx_k + tau_xy gz_k)` and the y row
            # `-(tau_yy gz_k + tau_xy gx_k)`.  A uniform stress therefore
            # produces no load (`div tau = 0`: integration by parts makes it a
            # boundary term, and the test functions vanish on the Dirichlet
            # boundary) -- G247 checks that, and the body-force equivalence that
            # fixes the sign.  `elastic === nothing` compiles this out.
            if elastic !== nothing
                txx_q = 0.0; tyy_q = 0.0; txy_q = 0.0
                @inbounds for k in 1:nv
                    p_k = phi[k]
                    txx_q += elastic[1][uids[k]] * p_k
                    tyy_q += elastic[2][uids[k]] * p_k
                    txy_q += elastic[3][uids[k]] * p_k
                end
                @inbounds for k in 1:nv
                    floc[k] -= w * (txx_q * gx[k] + txy_q * gz[k])
                    floc[nv + k] -= w * (tyy_q * gz[k] + txy_q * gx[k])
                end
            end
            # Local stiffness block.  Four independent accumulations over the
            # (k, l) pairs.  The *inner* loop index is `k`, so every
            # `Kloc[...]` store and every `gx[k]`/`gz[k]` load is unit-stride
            # (the transposed order used to store with stride 2*nv and could
            # not vectorise).  The quadrature loop stays outermost, so each
            # entry still accumulates over q in the same order: the result is
            # bitwise identical (G188), and the per-q scalars (`etaq*w`,
            # `a2`-scaled gradients) are re-associated only where the
            # left-to-right expression tree is unchanged.
            if !mf_path
                if deviatoric
                    for l in 1:nv
                        xl = gx[l]; zl = gz[l]
                        @simd for k in 1:nv
                            Kloc[k, l] += etaq * (a2 * gx[k] * xl + gz[k] * zl) * w
                            # full 2 eta eps:eps(v) minus (2/3) eta div(u)div(v);
                            # the off-diagonal correction is a DIFFERENT product
                            # (gx_k gz_l), not a rescaling of gz_k gx_l.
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
                # Geometric (strain-rate) part of the Newton Jacobian:
                #   Kgeo = sum_q w (deta/dedot)/edot  T(q) T(q)'
                # with T the symmetric strain-rate operator acting on the
                # velocity basis.  It is kept separate from Kloc so the
                # residual `fv - K*u0` still uses the true (non-geometric) K.
                duxdx = 0.0; duxdy = 0.0; duzdx = 0.0; duzdy = 0.0
                for k in 1:nv
                    duxdx += geo_u[uids[k]] * gx[k]
                    duxdy += geo_u[uids[k]] * gz[k]
                    duzdx += geo_u[nu + uids[k]] * gx[k]
                    duzdy += geo_u[nu + uids[k]] * gz[k]
                end
                exd = duxdx; ezd = duzdy
                exz = 0.5 * (duxdy + duzdx)
                edot = sqrt(max(0.5 * (exd * exd + ezd * ezd +
                                       2.0 * exz * exz), 0.0))
                deta_q = edot > 0.0 ? geo_coef(x, y, edot) : 0.0
                if deviatoric
                    tr3 = (exd + ezd) * (1.0 / 3.0)
                    dxd = exd - tr3
                    dzd = ezd - tr3
                else
                    dxd = exd
                    dzd = ezd
                end
                # ASPECT `Utilities::compute_spd_factor` (stabilization): with a
                # strongly weakening law (Drucker-Prager plastic branch has
                # deta/dedot = -eta/edot) the geometric term can cancel the
                # viscous modulus and leave the velocity block singular.
                # `geo_spd_safety > 0` scales Kgeo by alpha in (0,1] so that
                # 2 eta + alpha * (deviator) stays SPD; 0 keeps G156's
                # unstabilized operator bit for bit.
                if geo_spd_safety > 0.0 && deta_q != 0.0
                    d_a = spd_factor(etaq, deta_q, edot, exd, ezd, exz,
                                     dxd, dzd, exz; safety=geo_spd_safety)
                else
                    d_a = 1.0
                end
                gc = edot > 0.0 ? d_a * deta_q / edot : 0.0
                if gc != 0.0
                    for k in 1:nv
                        Tux_k = dxd * gx[k] + exz * gz[k]
                        Tuz_k = dzd * gz[k] + exz * gx[k]
                        for l in 1:nv
                            Dux_l = exd * gx[l] + exz * gz[l]
                            Duz_l = ezd * gz[l] + exz * gx[l]
                            Kgloc[k, l] += gc * Tux_k * Dux_l * w
                            Kgloc[k, nv + l] += gc * Tux_k * Duz_l * w
                            Kgloc[nv + k, l] += gc * Tuz_k * Dux_l * w
                            Kgloc[nv + k, nv + l] += gc * Tuz_k * Duz_l * w
                        end
                    end
                end
            end
            if dp_u !== nothing
                # Pressure-derivative block: Kp_{i,a} = int 2 (deta/dp)
                # eps'(u):eps(v_i) phi_a.  The strain rate is the one that
                # enters the viscosity, i.e. of `dp_u` at this quadrature point.
                duxdx = 0.0; duxdy = 0.0; duzdx = 0.0; duzdy = 0.0
                for k in 1:nv
                    duxdx += dp_u[uids[k]] * gx[k]
                    duxdy += dp_u[uids[k]] * gz[k]
                    duzdx += dp_u[nu + uids[k]] * gx[k]
                    duzdy += dp_u[nu + uids[k]] * gz[k]
                end
                dp_exd = duxdx; dp_ezd = duzdy
                dp_exz = 0.5 * (duxdy + duzdx)
                dp_edot = sqrt(max(0.5 * (dp_exd * dp_exd + dp_ezd * dp_ezd +
                                          2.0 * dp_exz * dp_exz), 0.0))
                dp_p = _semquad_eval_at(sp, dp_pfield, x, y, pleaves)
                dp_c = dp_coef(x, y, dp_edot, dp_p)
                if dp_c != 0.0
                    if deviatoric
                        tr3 = (dp_exd + dp_ezd) * (1.0 / 3.0)
                        dp_dxd = dp_exd - tr3
                        dp_dzd = dp_ezd - tr3
                    else
                        dp_dxd = dp_exd
                        dp_dzd = dp_ezd
                    end
                    for b in 1:(q + 1), a in 1:(q + 1)
                        lp = (b - 1) * (q + 1) + a
                        psp = fd.phi_p[a, qx] * fd.phi_p[b, qy]
                        for k in 1:nv
                            Kploc[k, lp] += 2.0 * dp_c * psp *
                                            (dp_dxd * gx[k] + dp_exz * gz[k]) * w
                            Kploc[nv + k, lp] += 2.0 * dp_c * psp *
                                                 (dp_dzd * gz[k] + dp_exz * gx[k]) * w
                        end
                    end
                end
            end
            for b in 1:(q + 1), a in 1:(q + 1)
                l = (b - 1) * (q + 1) + a
                ps = fd.phi_p[a, qx] * fd.phi_p[b, qy]
                for k in 1:nv
                    Bloc[l, k] += ps * gx[k] * w
                    Bloc[l, nv + k] += ps * gz[k] * w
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
                if geo_u !== nothing
                    push!(IG, g); push!(JG, gl); push!(VG, Kgloc[k, l])
                    push!(IG, nu + g); push!(JG, nu + gl); push!(VG, Kgloc[nv + k, nv + l])
                    push!(IG, g); push!(JG, nu + gl); push!(VG, Kgloc[k, nv + l])
                    push!(IG, nu + g); push!(JG, gl); push!(VG, Kgloc[nv + k, l])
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
        if dp_u !== nothing
            for l in 1:npq
                pg = pids[l]
                for k in 1:nv
                    push!(IP, uids[k]); push!(JP, pg); push!(VP, Kploc[k, l])
                    push!(IP, nu + uids[k]); push!(JP, pg)
                    push!(VP, Kploc[nv + k, l])
                end
            end
        end
    end
    return buf
end

# Box + SemDGP (`Q_p / P_{-(p-1)}`) leaf assembly block: keeps the historical
# `sp::SemQuad` method above character-for-character verbatim while using the
# physical-space centered/scaled Legendre basis `P_a(X) P_b(Y)` for `Bloc`/`Kp`.
@noinline function _semquad_assemble_block!(buf::SemQuadAsmBuf, cfg::SemQuadAsmCfg,
                                  su::SemQuad, sp::SemDGP,
                                  leaves::Vector{NTuple{3,Int}}, lo::Int, hi::Int,
                                  eta_fun::Function, fx::Function, fz::Function,
                                  fd::FEData, pleaves::Set{NTuple{3,Int}})
    hi < lo && return buf
    n = su.p + 1
    q = sp.p
    nv = n * n
    npq = sp.nloc
    nu = su.N
    a2 = cfg.a2
    deviatoric = cfg.deviatoric
    mf_path = cfg.mf_path
    geo_u = cfg.geo_u
    geo_coef = cfg.geo_coef
    geo_spd_safety = cfg.geo_spd_safety
    dp_u = cfg.dp_u
    dp_pfield = cfg.dp_pfield
    dp_coef = cfg.dp_coef
    elastic = cfg.elastic
    IK = buf.IK; JK = buf.JK; VK = buf.VK
    IB = buf.IB; JB = buf.JB; VB = buf.VB
    IG = buf.IG; JG = buf.JG; VG = buf.VG
    IP = buf.IP; JP = buf.JP; VP = buf.VP
    fv = buf.fv
    etaq_buf = buf.etaq
    eqi = 0
    scr = buf.scr
    phi = scr.phi; gx = scr.gx; gz = scr.gz
    Kloc = scr.Kloc; Kgloc = scr.Kgloc; Bloc = scr.Bloc; floc = scr.floc
    Kploc = scr.Kploc
    pvals = Vector{Float64}(undef, npq)
    for it in lo:hi
        lf = leaves[it]
        hx = leaf_hx(su, lf[1]); hy = leaf_hy(su, lf[1])
        x0 = lf[2] * hx; y0 = lf[3] * hy
        uids = su.elem[lf]
        pids = sp.elem[lf]
        li_p = sp.leaf_index[lf]
        xc, yc = sp.centers[li_p]
        sx, sy = sp.scales[li_p]
        inv_sx = 1.0 / sx; inv_sy = 1.0 / sy
        fill!(Kloc, 0.0); fill!(Kgloc, 0.0); fill!(Bloc, 0.0); fill!(floc, 0.0)
        dp_u === nothing || fill!(Kploc, 0.0)
        for qy in 1:fd.nq, qx in 1:fd.nq
            x = x0 + 0.5 * (fd.gl_x[qx] + 1.0) * hx
            y = y0 + 0.5 * (fd.gl_x[qy] + 1.0) * hy
            w = 0.25 * hx * hy * fd.gl_w[qx] * fd.gl_w[qy]
            etaq = 0.0
            if !mf_path
                etaq = eta_fun(x, y)
                _require_eta!(etaq, x, y)
                isempty(etaq_buf) || (etaq_buf[eqi += 1] = etaq)
            end
            for j in 1:n, i in 1:n
                k = (j - 1) * n + i
                phi[k] = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                gx[k] = fd.dphi_v[i, qx] * fd.phi_v[j, qy] * (2.0 / hx)
                gz[k] = fd.phi_v[i, qx] * fd.dphi_v[j, qy] * (2.0 / hy)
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
                    txx_q += elastic[1][uids[k]] * p_k
                    tyy_q += elastic[2][uids[k]] * p_k
                    txy_q += elastic[3][uids[k]] * p_k
                end
                @inbounds for k in 1:nv
                    floc[k] -= w * (txx_q * gx[k] + txy_q * gz[k])
                    floc[nv + k] -= w * (tyy_q * gz[k] + txy_q * gx[k])
                end
            end
            if !mf_path
                if deviatoric
                    for l in 1:nv
                        xl = gx[l]; zl = gz[l]
                        @simd for k in 1:nv
                            Kloc[k, l] += etaq * (a2 * gx[k] * xl + gz[k] * zl) * w
                            Kloc[k, nv + l] += etaq * (gz[k] * xl - (2.0 / 3.0) * gx[k] * zl) * w
                            Kloc[nv + k, l] += etaq * (gx[k] * zl - (2.0 / 3.0) * gz[k] * xl) * w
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
                duxdx = 0.0; duxdy = 0.0; duzdx = 0.0; duzdy = 0.0
                for k in 1:nv
                    duxdx += geo_u[uids[k]] * gx[k]
                    duxdy += geo_u[uids[k]] * gz[k]
                    duzdx += geo_u[nu + uids[k]] * gx[k]
                    duzdy += geo_u[nu + uids[k]] * gz[k]
                end
                exd = duxdx; ezd = duzdy
                exz = 0.5 * (duxdy + duzdx)
                edot = sqrt(max(0.5 * (exd * exd + ezd * ezd + 2.0 * exz * exz), 0.0))
                deta_q = edot > 0.0 ? geo_coef(x, y, edot) : 0.0
                if deviatoric
                    tr3 = (exd + ezd) * (1.0 / 3.0)
                    dxd = exd - tr3; dzd = ezd - tr3
                else
                    dxd = exd; dzd = ezd
                end
                d_a = (geo_spd_safety > 0.0 && deta_q != 0.0) ?
                      spd_factor(etaq, deta_q, edot, exd, ezd, exz, dxd, dzd, exz;
                                 safety=geo_spd_safety) : 1.0
                gc = edot > 0.0 ? d_a * deta_q / edot : 0.0
                if gc != 0.0
                    for k in 1:nv
                        Tux_k = dxd * gx[k] + exz * gz[k]
                        Tuz_k = dzd * gz[k] + exz * gx[k]
                        for l in 1:nv
                            Dux_l = exd * gx[l] + exz * gz[l]
                            Duz_l = ezd * gz[l] + exz * gx[l]
                            Kgloc[k, l] += gc * Tux_k * Dux_l * w
                            Kgloc[k, nv + l] += gc * Tux_k * Duz_l * w
                            Kgloc[nv + k, l] += gc * Tuz_k * Dux_l * w
                            Kgloc[nv + k, nv + l] += gc * Tuz_k * Duz_l * w
                        end
                    end
                end
            end
            _dgp_basis!(pvals, q, (x - xc) * inv_sx, (y - yc) * inv_sy)
            if dp_u !== nothing
                duxdx = 0.0; duxdy = 0.0; duzdx = 0.0; duzdy = 0.0
                for k in 1:nv
                    duxdx += dp_u[uids[k]] * gx[k]
                    duxdy += dp_u[uids[k]] * gz[k]
                    duzdx += dp_u[nu + uids[k]] * gx[k]
                    duzdy += dp_u[nu + uids[k]] * gz[k]
                end
                dp_exd = duxdx; dp_ezd = duzdy
                dp_exz = 0.5 * (duxdy + duzdx)
                dp_edot = sqrt(max(0.5 * (dp_exd * dp_exd + dp_ezd * dp_ezd + 2.0 * dp_exz * dp_exz), 0.0))
                dp_p = 0.0
                @inbounds for lp in 1:npq
                    dp_p += dp_pfield[pids[lp]] * pvals[lp]
                end
                dp_c = dp_coef(x, y, dp_edot, dp_p)
                if dp_c != 0.0
                    if deviatoric
                        tr3 = (dp_exd + dp_ezd) * (1.0 / 3.0)
                        dp_dxd = dp_exd - tr3; dp_dzd = dp_ezd - tr3
                    else
                        dp_dxd = dp_exd; dp_dzd = dp_ezd
                    end
                    for lp in 1:npq
                        psp = pvals[lp]
                        for k in 1:nv
                            Kploc[k, lp] += 2.0 * dp_c * psp * (dp_dxd * gx[k] + dp_exz * gz[k]) * w
                            Kploc[nv + k, lp] += 2.0 * dp_c * psp * (dp_dzd * gz[k] + dp_exz * gx[k]) * w
                        end
                    end
                end
            end
            @inbounds for l in 1:npq
                ps = pvals[l]
                for k in 1:nv
                    Bloc[l, k] += ps * gx[k] * w
                    Bloc[l, nv + k] += ps * gz[k] * w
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
                if geo_u !== nothing
                    push!(IG, g); push!(JG, gl); push!(VG, Kgloc[k, l])
                    push!(IG, nu + g); push!(JG, nu + gl); push!(VG, Kgloc[nv + k, nv + l])
                    push!(IG, g); push!(JG, nu + gl); push!(VG, Kgloc[k, nv + l])
                    push!(IG, nu + g); push!(JG, gl); push!(VG, Kgloc[nv + k, l])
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
        if dp_u !== nothing
            for l in 1:npq
                pg = pids[l]
                for k in 1:nv
                    push!(IP, uids[k]); push!(JP, pg); push!(VP, Kploc[k, l])
                    push!(IP, nu + uids[k]); push!(JP, pg); push!(VP, Kploc[nv + k, l])
                end
            end
        end
    end
    return buf
end
