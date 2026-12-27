# ---------------------------------------------------------------------------
# 2. 2-D Gravity & Geoid Anomalies (Cartesian Cosine/Fourier & PolarAnnulus)
# ---------------------------------------------------------------------------

# Integrate a wall-node vector OR closure `h_src` against `cos(k*x)` or
# `(cos, sin)` using high-order 1-D Gauss quadrature on each wall leaf.
function _wall_spectral_project_box(sq::SemQuad, wb,
                                    h_src::Union{Vector{Float64},Function},
                                    k_nd::Float64, is_fourier::Bool,
                                    fd::FEData)
    n = sq.p + 1
    row = wb.side === :yplus ? n : 1
    y_w = wb.side === :yplus ? 1.0 : 0.0
    c_acc = 0.0; s_acc = 0.0
    for lf in wb.wleaves
        hx = leaf_hx(sq, lf[1])
        x0 = lf[2] * hx
        ids = sq.elem[lf]
        for qq in 1:fd.nq
            wq = 0.5 * hx * fd.gl_w[qq]
            xq = x0 + 0.5 * (fd.gl_x[qq] + 1.0) * hx
            hq = if h_src isa Vector{Float64}
                s = 0.0
                @inbounds for i in 1:n
                    s += h_src[wb.loc[ids[(row - 1) * n + i]]] * fd.phi_v[i, qq]
                end
                s
            else
                Float64(h_src(xq, y_w))
            end
            s_val, c_val = sincos(k_nd * xq)
            c_acc += wq * hq * c_val
            is_fourier && (s_acc += wq * hq * s_val)
        end
    end
    norm_f = 2.0 / sq.Lx
    return is_fourier ? ComplexF64(norm_f * c_acc, norm_f * s_acc) :
                        ComplexF64(norm_f * c_acc, 0.0)
end

function _wall_spectral_project_annulus(sq::SemQuad,
                                        g::Union{PolarAnnulus,FreeSurfaceAnnulus},
                                        wb,
                                        h_src::Union{Vector{Float64},Function},
                                        m::Int, fd::FEData)
    n = sq.p + 1
    side = wb.side
    c_acc = 0.0; s_acc = 0.0
    R_wall = side === :xplus ? g.R1 : g.R0
    is_fsa = g isa FreeSurfaceAnnulus
    for lf in wb.wleaves
        ids = sq.elem[lf]
        fm = face_metric(g, sq, lf, side, fd)
        for qq in 1:fd.nq
            xq, yq = face_point(fm, qq)
            # Exact angular measure `dphi`: on `PolarAnnulus`, `ds / R_wall`;
            # on deformed `FreeSurfaceAnnulus`, `ds * |n . e_r| / r`.
            dphi = if is_fsa
                rq = max(hypot(xq, yq), 1.0e-30)
                nxq, nyq = face_normal(fm, qq)
                nr = abs((xq * nxq + yq * nyq) / rq)
                face_weight(fm, fd, qq) * nr / rq
            else
                face_weight(fm, fd, qq) / R_wall
            end
            phiq = atan(yq, xq)
            hq = if h_src isa Vector{Float64}
                s = 0.0
                @inbounds for ii in 1:n
                    gid = _logical_wall_node(ids, n, side, ii)
                    s += h_src[wb.loc[gid]] * fd.phi_v[ii, qq]
                end
                s
            else
                Float64(h_src(xq, yq))
            end
            s_val, c_val = sincos(m * phiq)
            c_acc += dphi * hq * c_val
            s_acc += dphi * hq * s_val
        end
    end
    inv_pi = 1.0 / pi
    return ComplexF64(inv_pi * c_acc, inv_pi * s_acc)
end

"""
    semquad_gravity_geoid(sq, qt, drho;
                          modes=1:12, basis=:auto,
                          h_top=nothing, h_bot=nothing,
                          drho_top=0.0, drho_bot=0.0,
                          G_grav=6.67430e-11, g=9.81, D=1.0) -> NamedTuple

Compute spectral and spatial 2-D gravity (`Delta g`) and geoid (`N = U / g`)
anomalies at the top surface, decomposed into internal buoyancy, top dynamic
topography, and bottom (CMB) dynamic topography contributions, directly on
2:1-balanced AMR quadtrees via exact Gauss leaf quadrature (no FFTW dependency).

Arguments:
- `drho`: internal density anomaly field (`Vector{Float64}` of length `sq.N`,
  or closure `(x, y) -> Float64`, in `kg/m^3` or nondimensional units).
- `modes`: positive integer mode indices `m` (default `1:12`).
- `basis`: `:auto` (selects `:cosine` on `CartesianBox` and `:cylindrical` on
  periodic `PolarAnnulus`), `:cosine` (`k_m = m*pi/(D*Lx)`), `:fourier`
  (`k_m = 2*pi*m/(D*Lx)`), or `:cylindrical` (angular degree `m` on closed
  `PolarAnnulus` ring).
- `h_top`, `h_bot`: optional dynamic topography at top/bottom walls (either a
  `NamedTuple` returned by [`semquad_dynamic_topography`](@ref), a nodal
  `Vector{Float64}` aligned with sorted wall nodes, or a closure `(x, y) -> h`),
  in physical length units consistent with `D`.
- `drho_top`, `drho_bot`: density contrasts at top/bottom boundaries (same
  density units as `drho`; positive for mantle-over-air and core-over-mantle).
- `G_grav`, `g`, `D`: gravitational constant, surface gravity, and physical
  layer depth scale (`D = 1.0` when mesh coordinates are already dimensional).

Returns `(modes, k, U_int, U_top, U_bot, U_total, geoid_m, gravity_m,
admittance, s, x, y, geoid, gravity, geoid_int, geoid_top, geoid_bot, basis)`.
"""
function semquad_gravity_geoid(sq::SemQuad, qt::Quadtree,
                               drho::Union{Vector{Float64},Function};
                               modes::AbstractVector{Int}=1:12,
                               basis::Symbol=:auto,
                               h_top=nothing, h_bot=nothing,
                               drho_top::Real=0.0, drho_bot::Real=0.0,
                               G_grav::Real=_G_GRAV_SI, g::Real=9.81,
                               D::Real=1.0,
                               R_obs::Union{Nothing,Real}=nothing)
    geom = sq.geom
    if drho isa Vector{Float64}
        length(drho) == sq.N ||
            throw(ArgumentError("drho vector length ($(length(drho))) != sq.N ($(sq.N))"))
    end
    all(>(0), modes) ||
        throw(ArgumentError("modes must contain positive integers (>= 1)"))
    (isfinite(G_grav) && G_grav > 0.0 && isfinite(g) && g > 0.0 && isfinite(D) && D > 0.0) ||
        throw(ArgumentError("G_grav, g, D must be finite and > 0"))

    eff_basis = if basis === :auto
        geom isa CartesianBox ? (_geom_periodic_x(geom) ? :fourier : :cosine) :
        ((geom isa PolarAnnulus || geom isa FreeSurfaceAnnulus) ? :cylindrical :
         throw(ArgumentError("semquad_gravity_geoid supports CartesianBox, PolarAnnulus, and FreeSurfaceAnnulus; got $(geometry_name(geom))")))
    else
        basis
    end

    nm = length(modes)
    Gg = Float64(G_grav); gf = Float64(g); Df = Float64(D)
    drt = Float64(drho_top); drb = Float64(drho_bot)
    p = sq.p; n = p + 1
    fd = make_fedata(p, p - 1; nq=max(p + 5, 7))

    wb_top = _wall_boundary_info(sq, :top)
    wb_bot = _wall_boundary_info(sq, :bottom)
    _extract_h(hw, wb) = hw === nothing ? nothing :
                         (hw isa NamedTuple ? Float64.(hw.h) :
                          hw isa Function ? hw :
                          Float64.(hw))
    ht_src = _extract_h(h_top, wb_top)
    hb_src = _extract_h(h_bot, wb_bot)
    (ht_src isa Vector{Float64} && length(ht_src) != length(wb_top.nodes)) &&
        throw(ArgumentError("h_top length ($(length(ht_src))) != top wall node count ($(length(wb_top.nodes)))"))
    (hb_src isa Vector{Float64} && length(hb_src) != length(wb_bot.nodes)) &&
        throw(ArgumentError("h_bot length ($(length(hb_src))) != bottom wall node count ($(length(wb_bot.nodes)))"))

    k_phys = Vector{Float64}(undef, nm)
    U_int = Vector{ComplexF64}(undef, nm)
    U_top = Vector{ComplexF64}(undef, nm)
    U_bot = Vector{ComplexF64}(undef, nm)
    U_tot = Vector{ComplexF64}(undef, nm)
    N_m = Vector{ComplexF64}(undef, nm)
    dg_m = Vector{ComplexF64}(undef, nm)
    adm = Vector{Float64}(undef, nm)

    if geom isa CartesianBox
        eff_basis in (:cosine, :fourier) ||
            throw(ArgumentError("CartesianBox requires basis=:cosine or :fourier, got :$eff_basis"))
        is_f = eff_basis === :fourier
        Lx = sq.Lx
        k_nd_vec = Float64[(is_f ? 2.0 * pi : pi) * m / Lx for m in modes]
        I_acc = zeros(ComplexF64, nm)
        norm_f = 2.0 / Lx
        for lf in sq.leaves
            hx = leaf_hx(sq, lf[1]); hy = leaf_hy(sq, lf[1])
            x0 = lf[2] * hx; y0 = lf[3] * hy
            ids = sq.elem[lf]
            for qy in 1:fd.nq, qx in 1:fd.nq
                w = 0.25 * hx * hy * fd.gl_w[qx] * fd.gl_w[qy]
                xq = x0 + 0.5 * (fd.gl_x[qx] + 1.0) * hx
                yq = y0 + 0.5 * (fd.gl_x[qy] + 1.0) * hy
                drq = if drho isa Vector{Float64}
                    s = 0.0
                    @inbounds for j in 1:n, i in 1:n
                        s += drho[ids[(j - 1) * n + i]] * fd.phi_v[i, qx] * fd.phi_v[j, qy]
                    end
                    s
                else
                    Float64(drho(xq, yq))
                end
                wdr = norm_f * Df * w * drq
                depth_q = 1.0 - yq
                @inbounds for im in 1:nm
                    knd = k_nd_vec[im]
                    att = exp(-knd * depth_q)
                    sv, cv = sincos(knd * xq)
                    I_acc[im] += wdr * att * (is_f ? ComplexF64(cv, sv) : ComplexF64(cv, 0.0))
                end
            end
        end
        for im in 1:nm
            knd = k_nd_vec[im]
            kp = knd / Df
            k_phys[im] = kp
            pref = 2.0 * pi * Gg / kp
            ht_m = (ht_src === nothing || drt == 0.0) ? ComplexF64(0.0, 0.0) :
                   _wall_spectral_project_box(sq, wb_top, ht_src, knd, is_f, fd)
            hb_m = (hb_src === nothing || drb == 0.0) ? ComplexF64(0.0, 0.0) :
                   _wall_spectral_project_box(sq, wb_bot, hb_src, knd, is_f, fd)
            U_int[im] = pref * I_acc[im]
            U_top[im] = pref * drt * ht_m
            U_bot[im] = pref * drb * hb_m * exp(-knd)
            U_tot[im] = U_int[im] + U_top[im] + U_bot[im]
            N_m[im] = U_tot[im] / gf
            dg_m[im] = kp * U_tot[im]
            ht_mag = abs(ht_m)
            adm[im] = ht_mag > 1.0e-30 ?
                      real(dg_m[im] * conj(ht_m)) / (ht_mag * ht_mag) : NaN
        end
        # Reconstruct spatial profiles on top wall nodes
        nw = length(wb_top.nodes)
        geoid_int = zeros(Float64, nw)
        geoid_top = zeros(Float64, nw)
        geoid_bot = zeros(Float64, nw)
        geoid = zeros(Float64, nw)
        gravity = zeros(Float64, nw)
        @inbounds for k in 1:nw
            xk = wb_top.x[k]
            gi = 0.0; gt = 0.0; gb = 0.0; dg = 0.0
            for im in 1:nm
                sv, cv = sincos(k_nd_vec[im] * xk)
                gi += (real(U_int[im]) * cv + imag(U_int[im]) * sv) / gf
                gt += (real(U_top[im]) * cv + imag(U_top[im]) * sv) / gf
                gb += (real(U_bot[im]) * cv + imag(U_bot[im]) * sv) / gf
                dg += real(dg_m[im]) * cv + imag(dg_m[im]) * sv
            end
            geoid_int[k] = gi; geoid_top[k] = gt; geoid_bot[k] = gb
            geoid[k] = gi + gt + gb
            gravity[k] = dg
        end
        return (modes=collect(Int, modes), k=k_phys,
                U_int=U_int, U_top=U_top, U_bot=U_bot, U_total=U_tot,
                geoid_m=N_m, gravity_m=dg_m, admittance=adm,
                s=wb_top.s, x=wb_top.x, y=wb_top.y,
                geoid=geoid, gravity=gravity,
                geoid_int=geoid_int, geoid_top=geoid_top, geoid_bot=geoid_bot,
                basis=eff_basis)
    elseif geom isa PolarAnnulus || geom isa FreeSurfaceAnnulus
        eff_basis === :cylindrical ||
            throw(ArgumentError("$(geometry_name(geom)) requires basis=:cylindrical, got :$eff_basis"))
        _geom_periodic_y(geom) ||
            throw(ArgumentError("$(geometry_name(geom)) cylindrical harmonic geoid requires a closed periodic ring (seam=:periodic, Phi=2*pi)"))
        R0 = geom.R0; R1 = geom.R1
        R_eval = R_obs === nothing ? R1 : Float64(R_obs)
        (isfinite(R_eval) && R_eval > 0.0) ||
            throw(ArgumentError("semquad_gravity_geoid: R_obs must be finite and > 0 (got $R_eval)"))
        # Validate exterior harmonic convergence radius `r_q <= R_eval` across the
        # domain (prevents divergent `(r_q / R1)^m` series on uplifted `FreeSurfaceAnnulus`
        # unless a bounding observation radius `R_obs >= max(r)` is supplied).
        r_max_dom = R1
        if geom isa FreeSurfaceAnnulus
            r_max_dom = max(R1, maximum(R1 .+ geom.top_h))
        end
        if r_max_dom > R_eval + 1.0e-12
            throw(ArgumentError(
                "semquad_gravity_geoid: uplifted FreeSurfaceAnnulus reaches r_max = " *
                "$(r_max_dom) > R_obs = $(R_eval), where the exterior cylindrical harmonic " *
                "expansion (r/R_obs)^m diverges. Pass R_obs >= $(r_max_dom) to evaluate " *
                "the convergent exterior field above the maximum topography."))
        end
        I_acc = zeros(ComplexF64, nm)
        inv_pi = 1.0 / pi
        for lf in sq.leaves
            lm = leaf_metric(geom, sq, lf, fd)
            ids = sq.elem[lf]
            for qy in 1:fd.nq, qx in 1:fd.nq
                w = quad_measure(lm, fd, qx, qy)
                xq, yq = quad_point(lm, sq, lf, fd, qx, qy)
                rq = hypot(xq, yq)
                rq <= R_eval + 1.0e-12 || throw(ArgumentError(
                    "semquad_gravity_geoid: quadrature radius r_q = $rq exceeds R_obs = $R_eval; pass a larger R_obs."))
                phiq = atan(yq, xq)
                drq = if drho isa Vector{Float64}
                    s = 0.0
                    @inbounds for j in 1:n, i in 1:n
                        s += drho[ids[(j - 1) * n + i]] * fd.phi_v[i, qx] * fd.phi_v[j, qy]
                    end
                    s
                else
                    Float64(drho(xq, yq))
                end
                wdr = inv_pi * (Df * Df) * w * drq
                rr = rq / R_eval
                @inbounds for im in 1:nm
                    m = modes[im]
                    att = rr^m
                    sv, cv = sincos(m * phiq)
                    I_acc[im] += wdr * att * ComplexF64(cv, sv)
                end
            end
        end
        for im in 1:nm
            m = modes[im]
            kp = m / (Df * R_eval)
            k_phys[im] = kp
            pref = 2.0 * pi * Gg / m
            ht_m = (ht_src === nothing || drt == 0.0) ? ComplexF64(0.0, 0.0) :
                   _wall_spectral_project_annulus(sq, geom, wb_top, ht_src, m, fd)
            hb_m = (hb_src === nothing || drb == 0.0) ? ComplexF64(0.0, 0.0) :
                   _wall_spectral_project_annulus(sq, geom, wb_bot, hb_src, m, fd)
            U_int[im] = pref * I_acc[im]
            U_top[im] = pref * (Df * R1) * ((R1 / R_eval)^m) * drt * ht_m
            U_bot[im] = pref * (Df * R0) * ((R0 / R_eval)^m) * drb * hb_m
            U_tot[im] = U_int[im] + U_top[im] + U_bot[im]
            N_m[im] = U_tot[im] / gf
            dg_m[im] = kp * U_tot[im]
            ht_mag = abs(ht_m)
            adm[im] = ht_mag > 1.0e-30 ?
                      real(dg_m[im] * conj(ht_m)) / (ht_mag * ht_mag) : NaN
        end
        nw = length(wb_top.nodes)
        geoid_int = zeros(Float64, nw)
        geoid_top = zeros(Float64, nw)
        geoid_bot = zeros(Float64, nw)
        geoid = zeros(Float64, nw)
        gravity = zeros(Float64, nw)
        @inbounds for k in 1:nw
            phik = atan(wb_top.y[k], wb_top.x[k])
            gi = 0.0; gt = 0.0; gb = 0.0; dg = 0.0
            for im in 1:nm
                m = modes[im]
                sv, cv = sincos(m * phik)
                gi += (real(U_int[im]) * cv + imag(U_int[im]) * sv) / gf
                gt += (real(U_top[im]) * cv + imag(U_top[im]) * sv) / gf
                gb += (real(U_bot[im]) * cv + imag(U_bot[im]) * sv) / gf
                dg += real(dg_m[im]) * cv + imag(dg_m[im]) * sv
            end
            geoid_int[k] = gi; geoid_top[k] = gt; geoid_bot[k] = gb
            geoid[k] = gi + gt + gb
            gravity[k] = dg
        end
        return (modes=collect(Int, modes), k=k_phys,
                U_int=U_int, U_top=U_top, U_bot=U_bot, U_total=U_tot,
                geoid_m=N_m, gravity_m=dg_m, admittance=adm,
                s=wb_top.s, x=wb_top.x, y=wb_top.y,
                geoid=geoid, gravity=gravity,
                geoid_int=geoid_int, geoid_top=geoid_top, geoid_bot=geoid_bot,
                basis=eff_basis)
    else
        throw(ArgumentError("semquad_gravity_geoid supports CartesianBox and PolarAnnulus; got $(geometry_name(geom))"))
    end
end
