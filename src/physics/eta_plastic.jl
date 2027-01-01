# The plastic (Drucker-Prager) branch of the visco-plastic rheology and the
# strain-rate helpers it needs.  The yielding control functions read the card,
# the plastic strain rate and the visco-plastic viscosity combine the yield
# stress with the viscous law, and `semquad_strain_rate_at` is the second
# invariant of the strain-rate tensor the branch is evaluated at.
#
#     tau_y   = min(c cos(phi) + p sin(phi), tau_max)      Drucker-Prager
#     eta_pl  = tau_y / (2 |edot|)
#     eta     = min(eta_visc, eta_pl)                      then eta_min/max clip
#
# `yield_c` and `yield_taumax` are in units of `eta0 kappa / H^2` and `p` is the
# *dynamic* pressure of the Stokes solve (top-mean zero).  The depth-dependent
# cohesion/friction and the strain-weakening factor enter
# through `semquad_yield_stress`.  With zero gradients and `f = 1` every
# expression is the historical one bit for bit.

"""
    yield_active(pr)

True when any Drucker-Prager parameter is set (all defaults are inert).
"""
@inline function yield_active(pr::Params)
    return isfinite(pr.yield_c) || isfinite(pr.yield_taumax) ||
           pr.yield_phi > 0.0 || isfinite(pr.yield_tensile)
end

"""
    weak_active(pr)

True when the strain-weakening field is switched on: a
positive reference plastic strain, a residual weakening factor below one, and an
active Drucker-Prager yield surface (weakening only scales the yield stress).
"""
@inline function weak_active(pr::Params)
    return pr.weak_eps_ref > 0.0 && pr.weak_f < 1.0 && yield_active(pr)
end

"""
    semquad_weak_factor(chi, pr)

The single source of truth for the strain-weakening factor

    f(chi) = 1 - (1 - weak_f)*clamp(chi, 0, 1)   in [weak_f, 1].

`chi` is clamped so a slightly out-of-range transported field cannot make the
yield stress negative or above its unweakened value.  `weak_f = 1` gives
`f == 1` exactly, which is the weakening-off limit.
"""
@inline function semquad_weak_factor(chi::Float64, pr::Params)
    pr.weak_f >= 1.0 && return 1.0
    return 1.0 - (1.0 - pr.weak_f) * clamp(chi, 0.0, 1.0)
end

"""
    semquad_yield_cohesion(y, pr)

Depth-dependent cohesion profile `c(d) = yield_c + yield_c_grad*d` with
`d = 1-y` (depth measured down from the top wall, `y` is the height).
"""
@inline function semquad_yield_cohesion(y::Float64, pr::Params)
    return pr.yield_c + pr.yield_c_grad * (1.0 - y)
end

"""
    semquad_yield_friction(y, pr)

Depth-dependent friction coefficient (the pressure coefficient of the
Drucker-Prager cone) `mu(d) = sin(yield_phi) + yield_mu_grad*d`, `d = 1-y`.
"""
@inline function semquad_yield_friction(y::Float64, pr::Params)
    return sin(pr.yield_phi) + pr.yield_mu_grad * (1.0 - y)
end

# Internal helper returning `(tau_y, branch)` where `branch` is one of
# `:dp`, `:taumax`, `:tensile`, or `:zero`, used by both `semquad_yield_stress`
# and analytic Newton derivatives (`semquad_deta_dp`, `semquad_deta_chi`).
# When `!isfinite(pr.yield_tensile)` (default), arithmetic matches the
# historical Drucker-Prager formula bit for bit.
@inline function _semquad_yield_stress_and_branch(p::Float64, y::Float64,
                                                  chi::Float64, pr::Params)
    tau_raw = semquad_yield_cohesion(y, pr) * cos(pr.yield_phi) +
              p * semquad_yield_friction(y, pr)
    f_w = weak_active(pr) ? semquad_weak_factor(chi, pr) : 1.0
    tau_dp = (weak_active(pr) && isfinite(tau_raw)) ? (tau_raw * f_w) : tau_raw
    if !isfinite(pr.yield_tensile)
        if tau_dp < pr.yield_taumax
            return tau_dp, :dp
        else
            return pr.yield_taumax, :taumax
        end
    end
    # Rankine/Griffith tensile cutoff: sigma_1 = -p + tau_II <= f_w * sigma_T
    # => tau_II <= max(p + f_w * sigma_T, 0).  Guard `isfinite(yield_tensile)`
    # above prevents `0.0 * Inf == NaN` when `f_w == 0.0`.
    tau_tens = p + f_w * pr.yield_tensile
    if tau_tens <= 0.0 || tau_dp <= 0.0
        return 0.0, :zero
    end
    if tau_tens <= tau_dp
        if tau_tens < pr.yield_taumax
            return tau_tens, :tensile
        else
            return pr.yield_taumax, :taumax
        end
    else
        if tau_dp < pr.yield_taumax
            return tau_dp, :dp
        else
            return pr.yield_taumax, :taumax
        end
    end
end

"""
    semquad_yield_stress(p, y, chi, pr)
    semquad_yield_stress(p, y, pr)      # chi = 0, first weakening level
    semquad_yield_stress(p, pr)         # surface value (y = 1), chi = 0

Drucker-Prager yield stress with optional Rankine/Griffith tensile cutoff
(`pr.yield_tensile`):

    tau_y = min( f(chi) * (c(d)*cos(phi) + mu(d)*p),
                 max(p + f(chi)*sigma_T, 0), tau_max ),   d = 1-y,

in the nondimensional stress units of this solver.  When `yield_tensile = Inf`
(the default), the tensile branch is inactive and the arithmetic matches the
historical Drucker-Prager expression bit for bit (negative dynamic pressures
are NOT clamped to zero before multiplying `mu(d)`, so a strongly negative `p`
can produce `tau_y < 0` which `semquad_visco_plastic_eta` then clips to
`eta_min`; set a finite `yield_tensile >= 0` to enforce `tau_y >= 0` with the
Rankine/Griffith cutoff, or use [`MaterialSpec`](@ref) which clamps `max(p, 0)`
when `yield_tensile = Inf`).
"""
@inline function semquad_yield_stress(p::Float64, y::Float64, chi::Float64,
                                      pr::Params)
    return _semquad_yield_stress_and_branch(p, y, chi, pr)[1]
end

@inline semquad_yield_stress(p::Float64, y::Float64, pr::Params) =
    semquad_yield_stress(p, y, 0.0, pr)

@inline semquad_yield_stress(p::Float64, pr::Params) =
    semquad_yield_stress(p, 1.0, 0.0, pr)

"""
    semquad_strain_rate_at(sq, ux, uz, x, y, leaves)

Second invariant of the strain-rate tensor,
`|edot| = sqrt(0.5 (exx^2 + ezz^2 + 2 exz^2))`, at `(x,y)`; this is the
convention used by ASPECT and by `eta_plastic` on the earlier structured-grid layer, so a pure shear flow
`u = (y, 0)` gives `|edot| = 0.5`.
"""
function semquad_strain_rate_at(sq::SemQuad, ux::Vector{Float64},
                                uz::Vector{Float64}, x::Float64, y::Float64,
                                leaves::Set{NTuple{3,Int}})::Float64
    g = sq.geom
    if g isa CartesianBox
        uxx, uxy, uzx, uzz, _ = _semquad_grad2_at(g, sq, ux, uz, x, y, leaves; want_ux=false)
        exz = 0.5 * (uxy + uzx)
        return sqrt(0.5 * (uxx^2 + uzz^2 + 2.0 * exz^2))
    elseif g isa AxisymmetricShell
        uxx, uxy, uzx, uzz, ux_v = _semquad_grad2_at(g, sq, ux, uz, x, y, leaves; want_ux=true)
        exz = 0.5 * (uxy + uzx)
        ephi = x > _axisym_pole_tol(g) ? (ux_v / x) : uxx
        return sqrt(0.5 * (uxx^2 + uzz^2 + ephi^2 + 2.0 * exz^2))
    end
    uxx, uxy, uzx, uzz, _ = _semquad_grad2_at(g, sq, ux, uz, x, y, leaves; want_ux=false)
    exz = 0.5 * (uxy + uzx)
    return sqrt(0.5 * (uxx^2 + uzz^2 + 2.0 * exz^2))
end

"""
    _damper_blend(eta_v, eta_pl, pr)

ASPECT's plastic damper (`use_plastic_damper`, `drucker_prager.cc`):

    eta_pl_damped = (eta_d + eta_pl) / (1 + eta_d / eta_v)

with `eta_d = pr.yield_damper`.  `eta_d = 0` returns `eta_pl` unchanged, so the
historical hard `min(eta_v, eta_pl)` law is bit-identical.  Since
`eta_pl < eta_v` implies `eta_pl_damped < eta_v`, the branch structure is
preserved; the damper only raises the yielded viscosity and, because the
denominator carries `eta_v(T)`, it gives the yielded branch a *temperature*
dependence (which is what regularises the Newton tangent).
"""
@inline function _damper_blend(eta_v::Float64, eta_pl::Float64, pr::Params)
    pr.yield_damper > 0.0 || return eta_pl
    return (pr.yield_damper + eta_pl) / (1.0 + pr.yield_damper / eta_v)
end

# Internal helper returning `(eta, clipped)` for the visco-plastic branch.
# For `eta_law === :composite`, uses the single-clip ASPECT `visco_plastic`
# convention (evaluate unclipped viscous creep `eta_v`, compare `eta_pl < eta_v`,
# apply Perzyna damper if `yield_damper > 0`, clip ONCE to `[eta_min, eta_max]`).
# Non-composite laws keep the historical `eta_at` arithmetic bit for bit.
@inline function _visco_plastic_eta_clipped(T::Float64, y::Float64,
                                            edot::Float64, p::Float64,
                                            chi::Float64, pr::Params;
                                            d_ratio::Float64=1.0)
    if pr.eta_law === :composite
        eta_v = _composite_raw_eta(T, edot, y, pr; d_ratio=d_ratio)
        tau_y = semquad_yield_stress(p, y, chi, pr)
        eta_pl = tau_y / (2.0 * max(edot, pr.yield_eps_min))
        eta_raw = eta_pl < eta_v ? min(eta_v, _damper_blend(eta_v, eta_pl, pr)) : eta_v
        return _clip_eta(eta_raw, pr)
    end
    eta_v = pr.eta_soft > 0.0 ? _eta_raw_at(T, y, pr) : eta_at(T, y, pr)[1]
    tau_y = semquad_yield_stress(p, y, chi, pr)
    eta_pl = tau_y / (2.0 * max(edot, pr.yield_eps_min))
    return _clip_eta(min(eta_v, _damper_blend(eta_v, eta_pl, pr)), pr)
end

"""
    semquad_visco_plastic_eta(T, y, edot, p, chi, pr; d_ratio=1.0)
    semquad_visco_plastic_eta(T, y, edot, p, pr; d_ratio=1.0)     # chi = 0

Viscosity at absolute temperature `T` (height `y`, depth `d = 1-y`) with the
plastic branch: `min(eta_visc, tau_y/(2 edot))`, then the `eta_min/eta_max`
clip.  With `pr.yield_damper > 0` the plastic branch is first blended by
`_damper_blend`.  Supports all viscous laws including `eta_law = :composite`
(with optional grain-size ratio `d_ratio = d / grain_d0`, evaluated under the
single-clip ASPECT `visco_plastic` convention). `chi` is the weakening field;
the 5-argument method is the first weakening level and is bit-identical to the
historical constant-coefficient law when the depth gradients are zero.
"""
function semquad_visco_plastic_eta(T::Float64, y::Float64, edot::Float64,
                                   p::Float64, chi::Float64, pr::Params;
                                   d_ratio::Float64=1.0)
    return _visco_plastic_eta_clipped(T, y, edot, p, chi, pr; d_ratio=d_ratio)[1]
end

semquad_visco_plastic_eta(T::Float64, y::Float64, edot::Float64, p::Float64,
                          pr::Params; d_ratio::Float64=1.0) =
    semquad_visco_plastic_eta(T, y, edot, p, 0.0, pr; d_ratio=d_ratio)

"""
    semquad_plastic_strain_rate(T, y, edot, p, chi, pr; d_ratio=1.0)

The plastic strain rate that drives the weakening field: the second invariant of
the total strain rate `edot` when the plastic branch is active (`eta_pl <
eta_v`, i.e. the material is on the yield surface) and zero otherwise.  This is
the accumulation ASPECT's `visco_plastic` uses for its "plastic strain"
weakening mechanism (`rheology/strain_dependent.cc`,
`fill_reaction_outputs`: `delta_e_ii = edot_ii*dt` when `plastic_yielding`).
The alternative "excess" definition `edot - tau_y/(2 eta_v)` is not used: it
vanishes in the fully yielded limit, where ASPECT still accumulates.
"""
function semquad_plastic_strain_rate(T::Float64, y::Float64, edot::Float64,
                                     p::Float64, chi::Float64, pr::Params;
                                     d_ratio::Float64=1.0)
    yield_active(pr) || return 0.0
    eta_v = pr.eta_law === :composite ?
            _composite_raw_eta(T, edot, y, pr; d_ratio=d_ratio) :
            (pr.eta_soft > 0.0 ? _eta_raw_at(T, y, pr) : eta_at(T, y, pr)[1])
    tau_y = semquad_yield_stress(p, y, chi, pr)
    eta_pl = tau_y / (2.0 * max(edot, pr.yield_eps_min))
    return eta_pl < eta_v ? edot : 0.0
end

semquad_plastic_strain_rate(T::Float64, y::Float64, edot::Float64, p::Float64,
                            pr::Params; d_ratio::Float64=1.0) =
    semquad_plastic_strain_rate(T, y, edot, p, 0.0, pr; d_ratio=d_ratio)

"""
    semquad_plastic_strain_rate_field(sq, sp, qt, pr, theta, ux, uz, pv, chi)

Nodal plastic strain-rate field `eps_pl(x,y)` of the state `(theta, ux, uz, pv,
chi)` on the velocity/theta mesh (`sq`), from [`semquad_plastic_strain_rate`](@ref) at
every node; `sp` is the pressure space of `pv`.  Deprecated in 0.2.x; prefer
evaluating [`semquad_plastic_strain_rate`](@ref) directly at quadrature or query
points as the driver does.
"""
function semquad_plastic_strain_rate_field(sq::SemQuad, sp::Union{SemQuad,SemDGP},
                                           qt::Quadtree, pr::Params,
                                           theta::Vector{Float64},
                                           ux::Vector{Float64},
                                           uz::Vector{Float64},
                                           pv::Vector{Float64},
                                           chi::Vector{Float64})
    leaves = Set(qt.leaves)
    g = sq.geom
    out = zeros(Float64, sq.N)
    for (gid, (x, y)) in enumerate(sq.coords)
        # Box: the historical viscosity row (`Tbar(y,H)`, depth `y`), even with
        # a reference state (frozen box behaviour).
        # Mapped (stage 0.5b1): the geometry's base state and `height(g,x,y)`.
        local h, T
        if g isa CartesianBox
            h = y
            T = semquad_base_T(pr, y) + _semquad_eval_at(sq, theta, x, y, leaves)
        else
            h = height(g, x, y)
            T = semquad_base_T(pr, g, x, y) +
                _semquad_eval_at(sq, theta, x, y, leaves)
        end
        ed = semquad_strain_rate_at(sq, ux, uz, x, y, leaves)
        p = _semquad_eval_at(sp, pv, x, y, leaves) * pr.eta_ref
        c = _semquad_eval_at(sq, chi, x, y, leaves)
        out[gid] = semquad_plastic_strain_rate(T, h, ed, p, c, pr)
    end
    return out
end
