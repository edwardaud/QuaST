# Driver buoyancy load: `+Ra rho alpha theta grad h` for the box and mapped
# geometries, moved verbatim from run.jl.  The box body is historical and
# bitwise-pinned; the mapped body projects the same scalar on grad h.
# ---------------------------------------------------------------------------
# Stage 0.5b1: the buoyancy load, `+Ra rho alpha theta grad h` (two components)
# ---------------------------------------------------------------------------
#
# The momentum equation the assembled operator solves is
#
#     -div(2 eta eps(u)) + grad p = f,        f = Ra rho alpha theta grad h,
#
# where `grad h` is the "up" direction opposite gravity (`gravity = -grad h`,
# GEOM_DESIGN §2.7): on the box `grad h = (0,1)` and the load is the historical
# vertical `fz = Ra T` (the box body is reproduced here verbatim, so the nine
# state-dump hashes and the box allocation are untouched); on a mapped geometry
# `grad h` is the mapped unit normal of the level sets of `height` and *both*
# Cartesian components are non-zero — for the annulus `grad h = e_r`, so
# `f = Ra theta e_r`, the radially outward buoyancy of the Boussinesq
# perturbation (ANNULUS_REFS §5.1/§5.5: gravity `-e_r`, constant unit magnitude).
#
# The conduction base state is *not* part of `f`: the Boussinesq perturbation
# formulation subtracts it together with the hydrostatic pressure it balances,
# so the solved `p` is the dynamic pressure and `theta = 0` is force-free (the
# hydrostatic balance of the base state is checked in the annulus gate).  The
# phase-transition anomaly is part of the same upward scalar (`−Ra B dGamma`) and
# therefore also follows `grad h`; the mapped `semquad_phase_buoyancy` evaluates
# the phase depth at `h` and the base temperature at the geometry's base state.
#
# `Tfun` is the perturbation `theta` interpolant; `phases` empty skips the phase
# closure entirely (bit-identical to the pre-phase behaviour).
@inline _buoyancy_up_dir(g::AbstractGeometry, x::Float64, y::Float64) =
    grad_height(g, x, y)
@inline _buoyancy_up_dir(::FreeSurfaceBox, x::Float64, y::Float64) = (0.0, 1.0)
@inline function _buoyancy_up_dir(::FreeSurfaceAnnulus, x::Float64, y::Float64)
    inv_r = 1.0 / max(hypot(x, y), 1.0e-30)
    return (x * inv_r, y * inv_r)
end

function _semquad_buoyancy_load(pr::Params, geom::G, Tfun::F,
                                phases::Vector{PhaseTransition};
                                comp_buoy::Union{Nothing,Function}=nothing,
                                buoy_override::Union{Nothing,Function}=nothing) where {G<:AbstractGeometry,F<:Function}
    if buoy_override !== nothing
        bo = buoy_override
        if geom isa CartesianBox
            return ((x, y) -> 0.0, bo)
        end
        g = geom
        fx = (x, y) -> bo(x, y) * _buoyancy_up_dir(g, x, y)[1]
        fz = (x, y) -> bo(x, y) * _buoyancy_up_dir(g, x, y)[2]
        return fx, fz
    end
    rmul = pr.rho_multiplier
    if geom isa CartesianBox
        # Historical box body, verbatim (see `run.jl` before stage 0.5b1): the
        # upward scalar is the buoyancy and the horizontal load is identically
        # zero.
        fz = if pr.refstate === nothing
            rmul === nothing ? ((x, y) -> pr.Ra * Tfun(x, y)) :
                ((x, y) -> pr.Ra * rmul(x, y) * Tfun(x, y))
        else
            rs = pr.refstate
            # Tfun is already the perturbation theta = T - Tad, so the TALA
            # buoyancy rho alpha (T - Tad) is rho alpha theta; subtracting Tad
            # again here would be a double count.
            rmul === nothing ?
                ((x, y) -> pr.Ra * semquad_rho(rs, y) * semquad_alpha(rs, y) *
                           Tfun(x, y)) :
                ((x, y) -> pr.Ra * semquad_rho(rs, y) * semquad_alpha(rs, y) *
                           rmul(x, y) * Tfun(x, y))
        end
        if comp_buoy !== nothing
            fz_th = fz
            cb = comp_buoy
            if pr.refstate === nothing
                fz = rmul === nothing ?
                    ((x, y) -> fz_th(x, y) - pr.Ra * cb(x, y)) :
                    ((x, y) -> fz_th(x, y) - pr.Ra * rmul(x, y) * cb(x, y))
            else
                rs = pr.refstate
                fz = rmul === nothing ?
                    ((x, y) -> fz_th(x, y) - pr.Ra * semquad_rho(rs, y) * cb(x, y)) :
                    ((x, y) -> fz_th(x, y) - pr.Ra * semquad_rho(rs, y) * rmul(x, y) * cb(x, y))
            end
        end
        if !isempty(phases)
            fz_thermal = fz
            fz = (x, y) -> fz_thermal(x, y) +
                           semquad_phase_buoyancy(pr, phases, y, Tfun(x, y))
        end
        return ((x, y) -> 0.0, fz)
    end
    # Mapped geometry: the same upward scalar, projected on `grad h`.
    g = geom
    scalar = if pr.refstate === nothing
        rmul === nothing ? ((x, y) -> pr.Ra * Tfun(x, y)) :
            ((x, y) -> pr.Ra * rmul(x, y) * Tfun(x, y))
    else
        rs = pr.refstate
        rmul === nothing ?
            ((x, y) -> pr.Ra * semquad_rho(rs, height(g, x, y)) *
                       semquad_alpha(rs, height(g, x, y)) * Tfun(x, y)) :
            ((x, y) -> pr.Ra * semquad_rho(rs, height(g, x, y)) *
                       semquad_alpha(rs, height(g, x, y)) * rmul(x, y) *
                       Tfun(x, y))
    end
    if comp_buoy !== nothing
        s_th = scalar
        cb = comp_buoy
        if pr.refstate === nothing
            scalar = rmul === nothing ?
                ((x, y) -> s_th(x, y) - pr.Ra * cb(x, y)) :
                ((x, y) -> s_th(x, y) - pr.Ra * rmul(x, y) * cb(x, y))
        else
            rs = pr.refstate
            scalar = rmul === nothing ?
                ((x, y) -> s_th(x, y) - pr.Ra * semquad_rho(rs, height(g, x, y)) * cb(x, y)) :
                ((x, y) -> s_th(x, y) - pr.Ra * semquad_rho(rs, height(g, x, y)) * rmul(x, y) * cb(x, y))
        end
    end
    if !isempty(phases)
        s_thermal = scalar
        scalar = (x, y) -> s_thermal(x, y) +
                           semquad_phase_buoyancy(pr, phases, g, x, y,
                                                  Tfun(x, y))
    end
    fx = (x, y) -> begin
        gh = _buoyancy_up_dir(g, x, y)
        scalar(x, y) * gh[1]
    end
    fz = (x, y) -> begin
        gh = _buoyancy_up_dir(g, x, y)
        scalar(x, y) * gh[2]
    end
    return fx, fz
end
