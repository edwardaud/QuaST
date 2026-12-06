# Geodynamic observables (Stage V3):
#   1. Consistent Boundary Flux (CBF) surface/CMB normal stress & dynamic
#      topography on CartesianBox and mapped geometries (PolarAnnulus, etc.)
#      following Zhong, Gurnis & Hulbert (1993, PEPI 78:1-8).
#   2. 2-D Cartesian (cosine / Fourier) and 2-D PolarAnnulus (cylindrical
#      harmonic) gravity & geoid anomalies + admittance, including exact
#      compensation by surface and CMB dynamic topography, computed directly
#      by Gauss leaf quadrature on 2:1-balanced AMR meshes (zero FFTW deps).
#   3. Surface plate-kinematic diagnostics: surface RMS/max velocity, mobility,
#      Tackley (2000) plateness P_80, L2 localization, and trench/ridge peak
#      convergence/divergence and boundary counts.

# ---------------------------------------------------------------------------
# Internal wall geometry & 1-D boundary mass helpers
# ---------------------------------------------------------------------------

# Collect all boundary leaves on `wall` (`:top` or `:bottom`), their unique
# wall node ids sorted monotonically by boundary coordinate `s` (x on
# CartesianBox; angle phi in [0, Phi) on PolarAnnulus; arc-length along
# generic mapped walls), outward unit normals at each wall node, and the 1-D
# SPD boundary mass matrix `M_w` plus nodal quadrature weights `w_node`.
function _wall_boundary_info(sq::SemQuad, wall::Symbol)
    wall in (:top, :bottom) ||
        throw(ArgumentError("wall must be :top or :bottom, got :$wall"))
    g = sq.geom
    n = sq.p + 1
    fd = make_fedata(sq.p, sq.p)
    sideb, sidet = nu_wall_sides(g)
    side = wall === :top ? sidet : sideb

    # Gather wall leaves and distinct wall nodes
    wleaves = NTuple{3,Int}[]
    node_set = Set{Int}()
    for lf in sq.leaves
        on_w = if g isa CartesianBox
            wall === :top ? (lf[3] == sq.ny0 * (1 << lf[1]) - 1) : (lf[3] == 0)
        else
            _on_logical_wall(lf, side, sq)
        end
        on_w || continue
        push!(wleaves, lf)
        ids = sq.elem[lf]
        if g isa CartesianBox
            row = wall === :top ? n : 1
            for i in 1:n
                push!(node_set, ids[(row - 1) * n + i])
            end
        else
            for ii in 1:n
                push!(node_set, _logical_wall_node(ids, n, side, ii))
            end
        end
    end
    nodes = collect(node_set)
    # Sort wall nodes monotonically along the boundary coordinate
    if g isa CartesianBox
        sort!(nodes; by=gid -> sq.coords[gid][1])
        s_coord = Float64[sq.coords[gid][1] for gid in nodes]
    elseif g isa PolarAnnulus || g isa FreeSurfaceAnnulus
        s_coord_raw = Vector{Float64}(undef, length(nodes))
        for (k, gid) in enumerate(nodes)
            c = sq.coords[gid]
            phi = atan(c[2], c[1])
            phi < -1.0e-12 && (phi += 2.0 * pi)
            abs(phi) < 1.0e-12 && (phi = 0.0)
            s_coord_raw[k] = phi
        end
        perm = sortperm(s_coord_raw)
        nodes = nodes[perm]
        R_wall = wall === :top ? g.R1 : g.R0
        s_coord = R_wall .* s_coord_raw[perm]
    else
        # Generic mapped boundary: sort by logical coordinate along wall
        sort!(nodes; by=gid -> begin
            x, y = sq.coords[gid]
            S, T = element_inverse(g, sq, x, y)
            (side === :yminus || side === :yplus) ? S : T
        end)
        s_coord = zeros(Float64, length(nodes))
        for k in 2:length(nodes)
            x0, y0 = sq.coords[nodes[k - 1]]
            x1, y1 = sq.coords[nodes[k]]
            s_coord[k] = s_coord[k - 1] + hypot(x1 - x0, y1 - y0)
        end
    end

    nw = length(nodes)
    loc = Dict{Int,Int}()
    sizehint!(loc, nw)
    for (k, gid) in enumerate(nodes)
        loc[gid] = k
    end

    # Assemble 1-D boundary mass matrix M_w (nw x nw), exact nodal quadrature
    # weights, and arc-length-weighted outward normals at wall nodes.
    Im = Int[]; Jm = Int[]; Vm = Float64[]
    sizehint!(Im, length(wleaves) * n * n)
    sizehint!(Jm, length(wleaves) * n * n)
    sizehint!(Vm, length(wleaves) * n * n)
    nx_acc = zeros(Float64, nw)
    ny_acc = zeros(Float64, nw)
    w_acc = zeros(Float64, nw)
    wall_len = 0.0

    for lf in wleaves
        ids = sq.elem[lf]
        if g isa CartesianBox
            hx = leaf_hx(sq, lf[1])
            row = wall === :top ? n : 1
            ny_out = wall === :top ? 1.0 : -1.0
            for qq in 1:fd.nq
                wq = 0.5 * hx * fd.gl_w[qq]
                wall_len += wq
                for i in 1:n
                    li = loc[ids[(row - 1) * n + i]]
                    pi = fd.phi_v[i, qq]
                    wpi = wq * pi
                    w_acc[li] += wpi
                    ny_acc[li] += wpi * ny_out
                    for j in 1:n
                        lj = loc[ids[(row - 1) * n + j]]
                        push!(Im, li); push!(Jm, lj); push!(Vm, wpi * fd.phi_v[j, qq])
                    end
                end
            end
        else
            fm = face_metric(g, sq, lf, side, fd)
            for qq in 1:fd.nq
                wq = face_weight(fm, fd, qq)
                nxq, nyq = face_normal(fm, qq)
                wall_len += wq
                for ii in 1:n
                    li = loc[_logical_wall_node(ids, n, side, ii)]
                    pi = fd.phi_v[ii, qq]
                    wpi = wq * pi
                    w_acc[li] += wpi
                    nx_acc[li] += wpi * nxq
                    ny_acc[li] += wpi * nyq
                    for jj in 1:n
                        lj = loc[_logical_wall_node(ids, n, side, jj)]
                        push!(Im, li); push!(Jm, lj); push!(Vm, wpi * fd.phi_v[jj, qq])
                    end
                end
            end
        end
    end

    Mw = sparse(Im, Jm, Vm, nw, nw)
    nx = Vector{Float64}(undef, nw)
    ny = Vector{Float64}(undef, nw)
    if g isa CartesianBox
        fill!(nx, 0.0)
        fill!(ny, wall === :top ? 1.0 : -1.0)
    elseif g isa PolarAnnulus || g isa FreeSurfaceAnnulus
        sgn = wall === :top ? 1.0 : -1.0
        for (k, gid) in enumerate(nodes)
            x, y = sq.coords[gid]
            r = hypot(x, y)
            nx[k] = sgn * x / r
            ny[k] = sgn * y / r
        end
    else
        for k in 1:nw
            mag = hypot(nx_acc[k], ny_acc[k])
            if mag > 0.0
                nx[k] = nx_acc[k] / mag
                ny[k] = ny_acc[k] / mag
            else
                nx[k] = 0.0
                ny[k] = wall === :top ? 1.0 : -1.0
            end
        end
    end
    x_w = Float64[sq.coords[gid][1] for gid in nodes]
    y_w = Float64[sq.coords[gid][2] for gid in nodes]
    return (nodes=nodes, loc=loc, wleaves=wleaves, side=side,
            s=s_coord, x=x_w, y=y_w, nx=nx, ny=ny,
            Mw=Mw, w_node=w_acc, wall_length=wall_len)
end

# Assemble the unreduced Stokes volume load vector `fv` (length `2 * su.N`)
# matching `assemble_semquad_stokes_var` for arbitrary body force `(fx, fz)`
# and optional elastic stress `(txx, tyy, txy)`.
function _assemble_stokes_volume_load(ss::SemStokes, fx::Function, fz::Function;
                                      elastic_stress=nothing)
    su = ss.su
    g = su.geom
    p = su.p
    n = p + 1
    nu = su.N
    fd = make_fedata(p, ss.sp.p)
    fv = zeros(Float64, 2 * nu)
    has_el = elastic_stress !== nothing
    esx = has_el ? elastic_stress[1]::Vector{Float64} : Float64[]
    esy = has_el ? elastic_stress[2]::Vector{Float64} : Float64[]
    esz = has_el ? elastic_stress[3]::Vector{Float64} : Float64[]
    if g isa CartesianBox
        for lf in su.leaves
            hx = leaf_hx(su, lf[1]); hy = leaf_hy(su, lf[1])
            x0 = lf[2] * hx; y0 = lf[3] * hy
            ids = su.elem[lf]
            for qy in 1:fd.nq, qx in 1:fd.nq
                w = 0.25 * hx * hy * fd.gl_w[qx] * fd.gl_w[qy]
                x = x0 + 0.5 * (fd.gl_x[qx] + 1.0) * hx
                y = y0 + 0.5 * (fd.gl_x[qy] + 1.0) * hy
                fxq = Float64(fx(x, y))
                fzq = Float64(fz(x, y))
                sxx = 0.0; syy = 0.0; sxy = 0.0
                if has_el
                    @inbounds for j in 1:n, i in 1:n
                        b = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                        gid = ids[(j - 1) * n + i]
                        sxx += esx[gid] * b
                        syy += esy[gid] * b
                        sxy += esz[gid] * b
                    end
                end
                @inbounds for j in 1:n, i in 1:n
                    gid = ids[(j - 1) * n + i]
                    b = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                    fv[gid] += w * fxq * b
                    fv[nu + gid] += w * fzq * b
                    if has_el
                        gx = fd.dphi_v[i, qx] * fd.phi_v[j, qy] * (2.0 / hx)
                        gz = fd.phi_v[i, qx] * fd.dphi_v[j, qy] * (2.0 / hy)
                        fv[gid] -= w * (sxx * gx + sxy * gz)
                        fv[nu + gid] -= w * (sxy * gx + syy * gz)
                    end
                end
            end
        end
    else
        for lf in su.leaves
            lm = leaf_metric(g, su, lf, fd)
            ids = su.elem[lf]
            for qy in 1:fd.nq, qx in 1:fd.nq
                w = quad_measure(lm, fd, qx, qy)
                x, y = quad_point(lm, su, lf, fd, qx, qy)
                fxq = Float64(fx(x, y))
                fzq = Float64(fz(x, y))
                sxx = 0.0; syy = 0.0; sxy = 0.0
                if has_el
                    @inbounds for j in 1:n, i in 1:n
                        b = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                        gid = ids[(j - 1) * n + i]
                        sxx += esx[gid] * b
                        syy += esy[gid] * b
                        sxy += esz[gid] * b
                    end
                end
                is_axisym_el = g isa AxisymmetricShell
                @inbounds for j in 1:n, i in 1:n
                    gid = ids[(j - 1) * n + i]
                    b = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                    fv[gid] += w * fxq * b
                    fv[nu + gid] += w * fzq * b
                    if has_el
                        gx, gz = basis_grad(lm, fd, qx, qy, i, j)
                        if is_axisym_el
                            fv[gid] -= w * (sxx * gx + sxy * gz - (sxx + syy) * (b / x))
                        else
                            fv[gid] -= w * (sxx * gx + sxy * gz)
                        end
                        fv[nu + gid] -= w * (sxy * gx + syy * gz)
                    end
                end
            end
        end
    end
    return fv
end

# ---------------------------------------------------------------------------
# 1. Consistent Boundary Flux (CBF) Normal Stress & Dynamic Topography
#    (Zhong, Gurnis & Hulbert 1993, PEPI 78:1-8)
# ---------------------------------------------------------------------------

"""
    semquad_cbf_normal_stress(ss, qt, ux, uz, pv, eta_fun, fx, fz;
                              wall=:top, deviatoric=false,
                              compress_block=nothing, elastic_stress=nothing,
                              remove_mean=true) -> NamedTuple
    semquad_cbf_normal_stress(ss, qt, pr, theta, ux, uz, pv, eta_fun;
                              wall=:top, phases=PhaseTransition[],
                              comp_buoy=nothing, elastic_stress=nothing,
                              remove_mean=true) -> NamedTuple

Compute the variationally consistent boundary traction and outward normal
stress `sigma_nn = n . sigma . n` (with compression negative, `sigma = 2 eta
eps - p I`) along `wall` (`:top` or `:bottom`) via the Consistent Boundary Flux
(CBF) method of Zhong, Gurnis & Hulbert (1993) on `CartesianBox` or any mapped
`AbstractGeometry` (including `PolarAnnulus` wedges and periodic rings).

From the unreduced Stokes momentum residual
`r = K * u - (B' - Pcm) * p - f_vol = +int_{dOmega} (sigma . n) phi_i dS`
(evaluated matrix-free via `semquad_kop` / `semquad_apply_K!`), the boundary
traction components `(t_x, t_y)` are recovered by inverting the 1-D SPD wall
mass matrix `M_w` and contracted with the outward unit normal `n`:

    sigma_nn = t_x * n_x + t_y * n_y,     sigma_nt = -t_x * n_y + t_y * n_x.

When `remove_mean = true` (default for closed domains whose pressure is defined
up to an additive constant), the arc-length-weighted boundary mean is removed
from `sigma_nn` and returned in `mean_sigma_nn`.

Returns `(s, x, y, sigma_nn, sigma_nt, nodes, mean_sigma_nn, wall_length,
w_node, nx, ny)`.
"""
function semquad_cbf_normal_stress(ss::SemStokes, qt::Quadtree,
                                   ux::Vector{Float64}, uz::Vector{Float64},
                                   pv::Vector{Float64}, eta_fun::Function,
                                   fx::Function, fz::Function;
                                   wall::Symbol=:top,
                                   deviatoric::Bool=false,
                                   compress_block::Union{Nothing,SparseMatrixCSC{Float64,Int}}=nothing,
                                   elastic_stress=nothing,
                                   mass::Symbol=:consistent,
                                   remove_mean::Bool=true)
    mass in (:consistent, :lumped) ||
        throw(ArgumentError("mass must be :consistent or :lumped, got :$mass"))
    su = ss.su
    sp = ss.sp
    nu = su.N
    length(ux) == nu && length(uz) == nu ||
        throw(ArgumentError("velocity length must match ss.su.N ($nu)"))
    length(pv) == sp.N ||
        throw(ArgumentError("pressure length ($(length(pv))) must match ss.sp.N ($(sp.N))"))

    # Matrix-free K * u (works uniformly on box and mapped geometries)
    ufull = vcat(ux, uz)
    Ku = zeros(Float64, 2 * nu)
    semquad_apply_K!(Ku, ss, qt, eta_fun, ufull; deviatoric=deviatoric)

    B = semquad_stokes_B(ss, qt)
    Btp = B' * pv
    if compress_block !== nothing
        Btp .-= compress_block * pv
    end
    fv = _assemble_stokes_volume_load(ss, fx, fz; elastic_stress=elastic_stress)
    r = Ku .- Btp .- fv

    wb = _wall_boundary_info(su, wall)
    nw = length(wb.nodes)
    rx = Float64[r[gid] for gid in wb.nodes]
    ry = Float64[r[nu + gid] for gid in wb.nodes]
    if mass === :lumped
        tx = rx ./ wb.w_node
        ty = ry ./ wb.w_node
    else
        F_mw = cholesky(Symmetric(Matrix(wb.Mw)))
        tx = F_mw \ rx
        ty = F_mw \ ry
    end

    snn = Vector{Float64}(undef, nw)
    snt = Vector{Float64}(undef, nw)
    @inbounds for k in 1:nw
        nxk = wb.nx[k]; nyk = wb.ny[k]
        snn[k] = tx[k] * nxk + ty[k] * nyk
        snt[k] = -tx[k] * nyk + ty[k] * nxk
    end
    mean_snn = dot(wb.w_node, snn) / wb.wall_length
    if remove_mean
        snn .-= mean_snn
    end
    return (s=wb.s, x=wb.x, y=wb.y, sigma_nn=snn, sigma_nt=snt,
            nodes=wb.nodes, mean_sigma_nn=mean_snn,
            wall_length=wb.wall_length, w_node=wb.w_node,
            nx=wb.nx, ny=wb.ny)
end

function semquad_cbf_normal_stress(ss::SemStokes, qt::Quadtree, pr::Params,
                                   theta::Vector{Float64},
                                   ux::Vector{Float64}, uz::Vector{Float64},
                                   pv::Vector{Float64}, eta_fun::Function;
                                   wall::Symbol=:top,
                                   phases::Vector{PhaseTransition}=PhaseTransition[],
                                   comp_buoy::Union{Nothing,Function}=nothing,
                                   elastic_stress=nothing,
                                   mass::Symbol=:consistent,
                                   remove_mean::Bool=true)
    su = ss.su
    lvs = Set(su.leaves)
    Tfun = (x, y) -> _semquad_eval_at(su, theta, x, y, lvs)
    fx, fz = _semquad_buoyancy_load(pr, su.geom, Tfun, phases;
                                    comp_buoy=comp_buoy)
    Pcm = compress_block_fun(ss, qt, pr)
    return semquad_cbf_normal_stress(ss, qt, ux, uz, pv, eta_fun, fx, fz;
                                     wall=wall, deviatoric=pr.deviatoric,
                                     compress_block=Pcm,
                                     elastic_stress=elastic_stress,
                                     mass=mass,
                                     remove_mean=remove_mean)
end

"""
    semquad_dynamic_topography(ss, qt, pr, theta, ux, uz, pv, eta_fun;
                               wall=:top, drho_g=nothing,
                               scale=nothing, drho_wall=nothing,
                               phases=PhaseTransition[], comp_buoy=nothing,
                               elastic_stress=nothing, remove_mean=true)
        -> NamedTuple

Compute the CBF dynamic topography along `wall` (`:top` or `:bottom`) from the
normal stress returned by [`semquad_cbf_normal_stress`](@ref):

    h_top = -sigma_nn_top / drho_g       (positive upward over rising plumes),
    h_bot = +sigma_nn_bot / drho_g       (positive upward; depressed by slabs).

Denominator `drho_g` selection:
- If `drho_g` is supplied directly (in the same stress/length units as
  `sigma_nn`), uses `drho_g`.
- Else if `scale::MantleScales` is supplied, converts `sigma_nn` to SI `[Pa]`
  and divides by `drho_wall * scale.g` (defaulting `drho_wall` to `scale.rho0`
  on `:top` = air-over-mantle, or `4400.0 kg/m^3` on `:bottom` = core-mantle
  contrast), returning `h` in metres `[m]` (and `h_km = h * 1e-3`).
- Else defaults to `drho_g = pr.Ra` (nondimensional thermal-buoyancy units
  `h_nd = ∓sigma_nn / Ra`, so `h_SI = alpha * dT * D * h_nd` for air-over-mantle).

Returns `(s, x, y, h, h_rms, h_min, h_max, sigma_nn, mean_sigma_nn,
nodes, wall_length, w_node, units)`.
"""
function semquad_dynamic_topography(ss::SemStokes, qt::Quadtree, pr::Params,
                                    theta::Vector{Float64},
                                    ux::Vector{Float64}, uz::Vector{Float64},
                                    pv::Vector{Float64}, eta_fun::Function;
                                    wall::Symbol=:top,
                                    drho_g::Union{Nothing,Real}=nothing,
                                    scale::Union{Nothing,MantleScales}=nothing,
                                    drho_wall::Union{Nothing,Real}=nothing,
                                    phases::Vector{PhaseTransition}=PhaseTransition[],
                                    comp_buoy::Union{Nothing,Function}=nothing,
                                    elastic_stress=nothing,
                                    mass::Symbol=:consistent,
                                    remove_mean::Bool=true)
    cbf = semquad_cbf_normal_stress(ss, qt, pr, theta, ux, uz, pv, eta_fun;
                                    wall=wall, phases=phases,
                                    comp_buoy=comp_buoy,
                                    elastic_stress=elastic_stress,
                                    mass=mass,
                                    remove_mean=remove_mean)
    sgn = wall === :top ? -1.0 : 1.0
    local h::Vector{Float64}, units::Symbol
    if drho_g !== nothing
        dg = Float64(drho_g)
        (isfinite(dg) && dg > 0.0) ||
            throw(ArgumentError("drho_g must be finite and > 0, got $dg"))
        h = (sgn / dg) .* cbf.sigma_nn
        units = :custom
    elseif scale !== nothing
        drho = drho_wall === nothing ? (wall === :top ? scale.rho0 : 4400.0) :
               Float64(drho_wall)
        (isfinite(drho) && drho > 0.0) ||
            throw(ArgumentError("drho_wall must be finite and > 0, got $drho"))
        sig0 = scale.eta0 * scale.kappa / scale.D^2
        h = (sgn * sig0 / (drho * scale.g)) .* cbf.sigma_nn
        units = :m
    else
        pr.Ra > 0.0 ||
            throw(ArgumentError("pr.Ra must be > 0 when drho_g and scale are omitted"))
        h = (sgn / pr.Ra) .* cbf.sigma_nn
        units = :nondim
    end
    h_rms = sqrt(dot(cbf.w_node, h .^ 2) / cbf.wall_length)
    return (s=cbf.s, x=cbf.x, y=cbf.y, h=h, h_rms=h_rms,
            h_min=minimum(h), h_max=maximum(h),
            sigma_nn=cbf.sigma_nn, mean_sigma_nn=cbf.mean_sigma_nn,
            nodes=cbf.nodes, wall_length=cbf.wall_length,
            w_node=cbf.w_node, units=units)
end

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
                               D::Real=1.0)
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
        geom isa CartesianBox ? :cosine :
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
        _geom_periodic(geom) ||
            throw(ArgumentError("$(geometry_name(geom)) cylindrical harmonic geoid requires a closed periodic ring (seam=:periodic, Phi=2*pi)"))
        R0 = geom.R0; R1 = geom.R1
        I_acc = zeros(ComplexF64, nm)
        inv_pi = 1.0 / pi
        for lf in sq.leaves
            lm = leaf_metric(geom, sq, lf, fd)
            ids = sq.elem[lf]
            for qy in 1:fd.nq, qx in 1:fd.nq
                w = quad_measure(lm, fd, qx, qy)
                xq, yq = quad_point(lm, sq, lf, fd, qx, qy)
                rq = hypot(xq, yq)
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
                rr = rq / R1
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
            kp = m / (Df * R1)
            k_phys[im] = kp
            pref = 2.0 * pi * Gg / m
            ht_m = (ht_src === nothing || drt == 0.0) ? ComplexF64(0.0, 0.0) :
                   _wall_spectral_project_annulus(sq, geom, wb_top, ht_src, m, fd)
            hb_m = (hb_src === nothing || drb == 0.0) ? ComplexF64(0.0, 0.0) :
                   _wall_spectral_project_annulus(sq, geom, wb_bot, hb_src, m, fd)
            U_int[im] = pref * I_acc[im]
            U_top[im] = pref * (Df * R1) * drt * ht_m
            U_bot[im] = pref * (Df * R0) * ((R0 / R1)^m) * drb * hb_m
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
                div_t = dut_dxi / jf_arc
                vmag = hypot(uxq, uzq)
                umag2_int += wq * (uxq * uxq + uzq * uzq)
                umax = max(umax, vmag)
                wall_len += wq
                sq_val = if g isa PolarAnnulus
                    phi = atan(yq, xq)
                    phi < 0.0 && (phi += 2.0 * pi)
                    (wall === :top ? g.R1 : g.R0) * phi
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

# ---------------------------------------------------------------------------
# 5. Stage V5: Seismic Velocity & Thermodynamic Table Field Diagnostics
# ---------------------------------------------------------------------------

"""
    semquad_seismic_velocities(sq::SemQuad, pr::Params, theta::Vector{Float64},
                               tbl::ThermoTable, sc::MantleScales;
                               pv=nothing, sp=nothing,
                               Tsurf_K=nothing, Psurf_Pa=0.0,
                               interp=:bilinear, nbins=32)

Evaluate SI temperature `T_K`, hydrostatic (+ optional dynamic) pressure
`P_Pa`, density `rho`, thermal expansivity `alpha`, heat capacity `cp`, and
seismic wavespeeds `(vp, vs)` at every node of `sq` from `tbl` and `sc`.

Also computes 1-D height-binned horizontal/radial mean profiles
`(z_bins, vp_mean, vs_mean)` and percentage seismic velocity anomalies
`dvp_pct = 100 * (vp - vp_ref) / vp_ref`, `dvs_pct = 100 * (vs - vs_ref) / vs_ref`
relative to the 1-D background profile for direct tomography comparison and VTU
export.
"""
function semquad_seismic_velocities(sq::SemQuad, pr::Params,
                                    theta::Vector{Float64},
                                    tbl::ThermoTable, sc::MantleScales;
                                    pv::Union{Nothing,Vector{Float64}}=nothing,
                                    sp::Union{Nothing,SemQuad,SemDGP}=nothing,
                                    Tsurf_K::Union{Nothing,Real}=nothing,
                                    Psurf_Pa::Real=0.0,
                                    interp::Symbol=:bilinear,
                                    nbins::Int=32)
    length(theta) == sq.N ||
        throw(ArgumentError("theta length ($(length(theta))) != sq.N ($(sq.N))"))
    nbins >= 2 || throw(ArgumentError("nbins must be >= 2 (got $nbins)"))
    N = sq.N
    g = sq.geom
    P_scale = sc.rho0 * sc.g * sc.D
    p_dyn_scale = sc.eta0 * sc.kappa / (sc.D * sc.D)
    rs = pr.refstate
    Ts_off = if Tsurf_K !== nothing
        Float64(Tsurf_K)
    elseif rs !== nothing && rs.Tsurf > 0.0
        0.0
    else
        sc.T_surf
    end
    use_dyn_p = pv !== nothing && sp !== nothing
    lvs = use_dyn_p ? Set(sp.leaves) : Set{NTuple{3,Int}}()

    h_vec = Vector{Float64}(undef, N)
    T_K = Vector{Float64}(undef, N)
    P_Pa = Vector{Float64}(undef, N)
    rho = Vector{Float64}(undef, N)
    alpha = Vector{Float64}(undef, N)
    cp = Vector{Float64}(undef, N)
    vp = Vector{Float64}(undef, N)
    vs = Vector{Float64}(undef, N)

    @inbounds for gid in 1:N
        x, y = sq.coords[gid]
        h = g isa CartesianBox ? y : height(g, x, y)
        h_c = clamp(h, 0.0, 1.0)
        h_vec[gid] = h_c
        T_nd = (g isa CartesianBox ? semquad_base_T(pr, h_c) :
                semquad_base_T(pr, g, x, y)) + theta[gid]
        Tk = if rs !== nothing && rs.Tsurf > 0.0 && Tsurf_K === nothing
            T_nd * sc.dT
        else
            Ts_off + T_nd * sc.dT
        end
        P_hyd = rs === nothing ? (1.0 - h_c) * P_scale :
                semquad_P_hydro(rs, h_c) * P_scale
        P_dyn = use_dyn_p ? _semquad_eval_at(sp, pv, x, y, lvs) * p_dyn_scale : 0.0
        Pp = max(Float64(Psurf_Pa) + P_hyd + P_dyn, 0.0)
        T_K[gid] = Tk
        P_Pa[gid] = Pp
        ev = thermo_eval(tbl, Tk, Pp; interp=interp)
        rho[gid] = ev.rho
        alpha[gid] = ev.alpha
        cp[gid] = ev.cp
        vp[gid] = ev.vp
        vs[gid] = ev.vs
    end

    # Compute 1-D depth-binned horizontal/radial averages on `z in [0, 1]`.
    z_bins = collect(range(0.0, 1.0; length=nbins))
    vp_sum = zeros(Float64, nbins)
    vs_sum = zeros(Float64, nbins)
    cnt = zeros(Int, nbins)
    @inbounds for gid in 1:N
        bi = clamp(round(Int, h_vec[gid] * (nbins - 1)) + 1, 1, nbins)
        if isfinite(vp[gid]) && isfinite(vs[gid])
            vp_sum[bi] += vp[gid]
            vs_sum[bi] += vs[gid]
            cnt[bi] += 1
        end
    end
    vp_mean = fill(NaN, nbins)
    vs_mean = fill(NaN, nbins)
    @inbounds for b in 1:nbins
        if cnt[b] > 0
            vp_mean[b] = vp_sum[b] / cnt[b]
            vs_mean[b] = vs_sum[b] / cnt[b]
        end
    end
    # Fill any empty bins by nearest non-empty neighbor so profile is continuous.
    for b in 1:nbins
        if !isfinite(vp_mean[b])
            best = 0; bestd = nbins + 1
            for k in 1:nbins
                if isfinite(vp_mean[k]) && abs(k - b) < bestd
                    best = k; bestd = abs(k - b)
                end
            end
            if best > 0
                vp_mean[b] = vp_mean[best]
                vs_mean[b] = vs_mean[best]
            end
        end
    end

    dvp_pct = fill(NaN, N)
    dvs_pct = fill(NaN, N)
    @inbounds for gid in 1:N
        t = h_vec[gid] * (nbins - 1)
        b0 = clamp(floor(Int, t) + 1, 1, nbins - 1)
        frac = clamp(t - (b0 - 1), 0.0, 1.0)
        vp0 = (1.0 - frac) * vp_mean[b0] + frac * vp_mean[b0 + 1]
        vs0 = (1.0 - frac) * vs_mean[b0] + frac * vs_mean[b0 + 1]
        if isfinite(vp[gid]) && isfinite(vp0) && vp0 > 0.0
            dvp_pct[gid] = 100.0 * (vp[gid] - vp0) / vp0
        end
        if isfinite(vs[gid]) && isfinite(vs0) && vs0 > 0.0
            dvs_pct[gid] = 100.0 * (vs[gid] - vs0) / vs0
        end
    end

    return (T_K=T_K, P_Pa=P_Pa, rho=rho, alpha=alpha, cp=cp,
            vp=vp, vs=vs, dvp_pct=dvp_pct, dvs_pct=dvs_pct,
            z_bins=z_bins, vp_mean=vp_mean, vs_mean=vs_mean)
end

"""
    semquad_seismic_velocities(sq::SemQuad, pr::Params, theta::Vector{Float64},
                               model::MaterialModel, comp_fields=nothing;
                               pv=nothing, sp=nothing, nbins=32)

Multi-lithology [`MaterialModel`](@ref) overload of
[`semquad_seismic_velocities`](@ref) evaluating volume-/mass-averaged SI
thermodynamic properties (`T_K`, `P_Pa`, `rho`, `alpha`, `cp`) and seismic
wavespeeds (`vp`, `vs`, `dvp_pct`, `dvs_pct`) across all per-lithology
[`ThermoTable`](@ref)s in `model` using nodal compositional fields
`comp_fields` (vector of `sq.N`-length vectors, or `nothing` for single-material
models).
"""
function semquad_seismic_velocities(sq::SemQuad, pr::Params,
                                    theta::Vector{Float64},
                                    model::MaterialModel,
                                    comp_fields::Union{Nothing,AbstractVector{<:AbstractVector{Float64}}}=nothing;
                                    pv::Union{Nothing,Vector{Float64}}=nothing,
                                    sp::Union{Nothing,SemQuad,SemDGP}=nothing,
                                    nbins::Int=32)
    _model_has_table(model) ||
        throw(ArgumentError("semquad_seismic_velocities(::MaterialModel) requires ThermoTable(s) on MaterialModel"))
    length(theta) == sq.N ||
        throw(ArgumentError("theta length ($(length(theta))) != sq.N ($(sq.N))"))
    nbins >= 2 || throw(ArgumentError("nbins must be >= 2 (got $nbins)"))
    nmat = length(model.materials)
    if comp_fields === nothing
        nmat == 1 || throw(ArgumentError(
            "semquad_seismic_velocities: MaterialModel has $nmat materials, requiring comp_fields"))
    else
        nc = length(comp_fields)
        (nmat == nc || nmat == nc + 1) || throw(ArgumentError(
            "semquad_seismic_velocities: MaterialModel has $nmat materials, incompatible with $nc comp_fields"))
        for m in 1:nc
            length(comp_fields[m]) == sq.N || throw(ArgumentError(
                "semquad_seismic_velocities: comp_fields[$m] length ($(length(comp_fields[m]))) != sq.N ($(sq.N))"))
        end
    end
    sc = model.scale::MantleScales
    N = sq.N
    g = sq.geom
    p_dyn_scale = sc.eta0 * sc.kappa / (sc.D * sc.D)
    use_dyn_p = pv !== nothing && sp !== nothing
    lvs = use_dyn_p ? Set(sp.leaves) : Set{NTuple{3,Int}}()

    h_vec = Vector{Float64}(undef, N)
    T_K = Vector{Float64}(undef, N)
    P_Pa = Vector{Float64}(undef, N)
    rho = Vector{Float64}(undef, N)
    alpha = Vector{Float64}(undef, N)
    cp = Vector{Float64}(undef, N)
    vp = Vector{Float64}(undef, N)
    vs = Vector{Float64}(undef, N)
    wbuf = Vector{Float64}(undef, nmat)
    cbuf = comp_fields === nothing ? Float64[] : Vector{Float64}(undef, length(comp_fields))

    @inbounds for gid in 1:N
        x, y = sq.coords[gid]
        h = g isa CartesianBox ? y : height(g, x, y)
        h_c = clamp(h, 0.0, 1.0)
        h_vec[gid] = h_c
        T_nd = (g isa CartesianBox ? semquad_base_T(pr, h_c) :
                semquad_base_T(pr, g, x, y)) + theta[gid]
        Tk, Pp_hyd = _mm_thermo_TP(pr, model, T_nd, h_c)
        P_dyn = use_dyn_p ? _semquad_eval_at(sp, pv, x, y, lvs) * p_dyn_scale : 0.0
        Pp = max(Pp_hyd + P_dyn, 0.0)
        T_K[gid] = Tk
        P_Pa[gid] = Pp
        if comp_fields === nothing
            wbuf[1] = 1.0
        else
            for m in eachindex(cbuf)
                cbuf[m] = comp_fields[m][gid]
            end
            material_weights!(wbuf, cbuf, nmat)
        end
        mix = material_mix_thermo(model, wbuf, Tk, Pp)
        rho[gid] = mix.rho
        alpha[gid] = mix.alpha
        cp[gid] = mix.cp
        vp[gid] = mix.vp
        vs[gid] = mix.vs
    end

    z_bins = collect(range(0.0, 1.0; length=nbins))
    vp_sum = zeros(Float64, nbins)
    vs_sum = zeros(Float64, nbins)
    cnt = zeros(Int, nbins)
    @inbounds for gid in 1:N
        bi = clamp(round(Int, h_vec[gid] * (nbins - 1)) + 1, 1, nbins)
        if isfinite(vp[gid]) && isfinite(vs[gid])
            vp_sum[bi] += vp[gid]
            vs_sum[bi] += vs[gid]
            cnt[bi] += 1
        end
    end
    vp_mean = fill(NaN, nbins)
    vs_mean = fill(NaN, nbins)
    @inbounds for b in 1:nbins
        if cnt[b] > 0
            vp_mean[b] = vp_sum[b] / cnt[b]
            vs_mean[b] = vs_sum[b] / cnt[b]
        end
    end
    for b in 1:nbins
        if !isfinite(vp_mean[b])
            best = 0; bestd = nbins + 1
            for k in 1:nbins
                if isfinite(vp_mean[k]) && abs(k - b) < bestd
                    best = k; bestd = abs(k - b)
                end
            end
            if best > 0
                vp_mean[b] = vp_mean[best]
                vs_mean[b] = vs_mean[best]
            end
        end
    end
    dvp_pct = fill(NaN, N)
    dvs_pct = fill(NaN, N)
    @inbounds for gid in 1:N
        t = h_vec[gid] * (nbins - 1)
        b0 = clamp(floor(Int, t) + 1, 1, nbins - 1)
        frac = clamp(t - (b0 - 1), 0.0, 1.0)
        vp0 = (1.0 - frac) * vp_mean[b0] + frac * vp_mean[b0 + 1]
        vs0 = (1.0 - frac) * vs_mean[b0] + frac * vs_mean[b0 + 1]
        if isfinite(vp[gid]) && isfinite(vp0) && vp0 > 0.0
            dvp_pct[gid] = 100.0 * (vp[gid] - vp0) / vp0
        end
        if isfinite(vs[gid]) && isfinite(vs0) && vs0 > 0.0
            dvs_pct[gid] = 100.0 * (vs[gid] - vs0) / vs0
        end
    end
    return (T_K=T_K, P_Pa=P_Pa, rho=rho, alpha=alpha, cp=cp,
            vp=vp, vs=vs, dvp_pct=dvp_pct, dvs_pct=dvs_pct,
            z_bins=z_bins, vp_mean=vp_mean, vs_mean=vs_mean)
end
