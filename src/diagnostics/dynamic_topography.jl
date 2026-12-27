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
    _restrict_hanging_residual_vel!(r, su, qt)

    wb = _wall_boundary_info(su, wall)
    nw = length(wb.nodes)
    rx = Float64[r[gid] for gid in wb.nodes]
    ry = Float64[r[nu + gid] for gid in wb.nodes]
    if mass === :lumped && !(su.geom isa AxisymmetricShell) &&
       all(>(0.0), wb.w_node)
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
            Mw=wb.Mw, nx=wb.nx, ny=wb.ny)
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
    # Exact L^2 surface integral h' * M_w * h == int_Gamma h^2 dS >= 0 (strictly
    # non-negative on AxisymmetricShell at p=3,4 where polar lumped `w_node < 0`).
    h_rms = sqrt(max(dot(h, cbf.Mw * h), 0.0) / cbf.wall_length)
    return (s=cbf.s, x=cbf.x, y=cbf.y, h=h, h_rms=h_rms,
            h_min=minimum(h), h_max=maximum(h),
            sigma_nn=cbf.sigma_nn, mean_sigma_nn=cbf.mean_sigma_nn,
            nodes=cbf.nodes, wall_length=cbf.wall_length,
            w_node=cbf.w_node, units=units)
end
