# Stage V4 / W4: Implicit Free-Surface Stabilization Algorithm (FSSA; Kaus et al.
# 2010, PEPI 181:12-23; Rose et al. 2017, PEPI 262:90-100), ALE kinematic
# free-surface update / 2-D mesh velocity operators, surface erosion/deposition
# processes (Roering et al. 1999; Braun & Willett 2013), and water/ice surface
# load models for both `FreeSurfaceBox` and `FreeSurfaceAnnulus`.
#
# Physical free-surface condition on top/outer boundary (outward normal `n`
# pointing upward/outward):
#
#     sigma_dyn . n = -gamma_top * h * n - p_load * n,
#
# and on a movable bottom/inner boundary (outward normal `n` pointing
# downward/inward):
#
#     sigma_dyn . n = +gamma_bot * b * n - p_load_bot * n.
#
# Substituting the implicit kinematic update `h^{n+1} = h^n + theta*dt*(u.n)/|n_r|`
# (exact for arbitrary finite slope on both Cartesian boxes and polar annuli)
# moves the symmetric positive semi-definite boundary stiffness
#
#     K_fs(u, v) = +theta * dt * int_{Gamma_fs} gamma_eff(x, y) * (u.n)(v.n) / |n_r| dS
#
# onto the Stokes LHS, while the explicit surface restoring traction enters the
# normal traction RHS load `wall_tn`.  `K_fs` is strictly symmetric positive
# semi-definite (SPD-compatible with GMG, CG, Cholesky, and Newton-MG),
# eliminates the "drunken sailor" instability for arbitrarily large
# `dt / tau_rlx >> 1`, and vanishes identically for steady tangential flow
# (`u . n = 0`) along sloped topography.

# ---------------------------------------------------------------------------
# 2. Implicit FSSA velocity boundary stiffness (Box & Annulus, scalar/func gamma)
# ---------------------------------------------------------------------------

@inline function _fssa_eval_gamma(gval::Float64, x::Float64, y::Float64)
    return gval
end
@inline function _fssa_eval_gamma(gfun::Function, x::Float64, y::Float64)
    v = Float64(gfun(x, y))
    isfinite(v) && v >= 0.0 ||
        throw(ArgumentError("assemble_semquad_fssa: gamma(x, y) must be finite and >= 0 (got $v at ($x, $y))"))
    return v
end

@inline _fssa_face_point(fm::MappedFaceMetric, ::AbstractGeometry,
                         ::SemQuad, ::NTuple{3,Int}, ::Symbol,
                         ::FEData, q::Int) = face_point(fm, q)
@inline _fssa_face_point(::BoxFaceMetric, g::CartesianBox,
                         su::SemQuad, lf::NTuple{3,Int}, side::Symbol,
                         fd::FEData, q::Int) =
    face_point(leaf_metric(g, su, lf), side, fd, q)

"""
    assemble_semquad_fssa(ss, qt; gamma_top=0.0, gamma_bot=0.0, theta_dt=0.0)
        -> SparseMatrixCSC{Float64,Int}

Assemble the symmetric positive semi-definite implicit Free-Surface
Stabilization Algorithm (FSSA; Kaus et al. 2010; Rose et al. 2017) velocity
boundary matrix on the full unconstrained velocity space (`2*Nu x 2*Nu`):

    K_fs(u, v) = theta_dt * int_{Gamma} gamma(x, y) * (u.n)(v.n) / max(|n_up|, 1e-12) dS,

summed over the top/outer (`:yplus` on boxes, `:xplus` on [`FreeSurfaceAnnulus`](@ref),
with `gamma_top`) and/or bottom/inner (`:yminus` on boxes, `:xminus` on
[`FreeSurfaceAnnulus`](@ref), with `gamma_bot`) domain boundaries.  `gamma_top`
and `gamma_bot` may be non-negative real scalars or closures `(x, y) -> Float64`
(e.g. spatially varying effective buoyancy contrast under [`WaterLoadModel`](@ref)).
Returns an all-zero sparse matrix of size `(2*Nu, 2*Nu)` when `theta_dt == 0`
or both restoring coefficients vanish.
"""
function assemble_semquad_fssa(ss::SemStokes, qt::Quadtree;
                               gamma_top::Union{Real,Function}=0.0,
                               gamma_bot::Union{Real,Function}=0.0,
                               theta_dt::Real=0.0)
    gt = gamma_top isa Function ? gamma_top : Float64(gamma_top)
    gb = gamma_bot isa Function ? gamma_bot : Float64(gamma_bot)
    tdt = Float64(theta_dt)
    if !(gt isa Function)
        isfinite(gt) && gt >= 0.0 ||
            throw(ArgumentError("gamma_top must be finite and >= 0 (got $gt)"))
    end
    if !(gb isa Function)
        isfinite(gb) && gb >= 0.0 ||
            throw(ArgumentError("gamma_bot must be finite and >= 0 (got $gb)"))
    end
    isfinite(tdt) && tdt >= 0.0 ||
        throw(ArgumentError("theta_dt must be finite and >= 0 (got $tdt)"))
    su = ss.su
    nu = su.N
    Nu2 = 2 * nu
    has_top = (gt isa Function) || (gt > 0.0)
    has_bot = (gb isa Function) || (gb > 0.0)
    if tdt == 0.0 || (!has_top && !has_bot)
        return spzeros(Float64, Nu2, Nu2)
    end
    g = su.geom
    is_ann = g isa FreeSurfaceAnnulus || g isa PolarAnnulus || g isa AxisymmetricShell
    n = su.p + 1
    fd = make_fedata(su.p, ss.q)
    phi = fd.phi_v
    nq = fd.nq
    bmask = _semquad_boundary_face_mask(qt, su)
    leaves = su.leaves

    I_idx = Int[]
    J_idx = Int[]
    V_val = Float64[]
    fnodes = Vector{Int}(undef, n)

    bot_slot = is_ann ? 1 : 3
    top_slot = is_ann ? 2 : 4
    bot_side = is_ann ? :xminus : :yminus
    top_side = is_ann ? :xplus : :yplus

    @inbounds for it in eachindex(leaves)
        b = 4 * (it - 1)
        do_bot = has_bot && bmask[b + bot_slot] != 0x00
        do_top = has_top && bmask[b + top_slot] != 0x00
        (do_bot || do_top) || continue
        lf = leaves[it]
        uids = su.elem[lf]
        for pass in 1:2
            if pass == 1
                do_bot || continue
                side = bot_side
                gam_src = gb
                if is_ann
                    for j in 1:n
                        fnodes[j] = uids[(j - 1) * n + 1]
                    end
                else
                    for i in 1:n
                        fnodes[i] = uids[i]
                    end
                end
            else
                do_top || continue
                side = top_side
                gam_src = gt
                if is_ann
                    for j in 1:n
                        fnodes[j] = uids[(j - 1) * n + n]
                    end
                else
                    off = (n - 1) * n
                    for i in 1:n
                        fnodes[i] = uids[off + i]
                    end
                end
            end
            fm = face_metric(g, su, lf, side, fd)
            for q in 1:nq
                xq, yq = _fssa_face_point(fm, g, su, lf, side, fd, q)
                gam = _fssa_eval_gamma(gam_src, xq, yq)
                gam == 0.0 && continue
                wt = face_weight(fm, fd, q)
                nx_, ny_ = face_normal(fm, q)
                n_up = if is_ann
                    r_q = max(hypot(xq, yq), 1.0e-30)
                    (xq * nx_ + yq * ny_) / r_q
                else
                    ny_
                end
                inv_nup = 1.0 / max(abs(n_up), 1.0e-12)
                fac = tdt * gam * wt * inv_nup
                cxx = fac * nx_ * nx_
                cxz = fac * nx_ * ny_
                czz = fac * ny_ * ny_
                for b_i in 1:n
                    gb_id = fnodes[b_i]
                    pb = phi[b_i, q]
                    for a_i in 1:n
                        ga_id = fnodes[a_i]
                        pab = phi[a_i, q] * pb
                        if cxx != 0.0
                            push!(I_idx, ga_id); push!(J_idx, gb_id); push!(V_val, cxx * pab)
                        end
                        if cxz != 0.0
                            push!(I_idx, ga_id); push!(J_idx, nu + gb_id); push!(V_val, cxz * pab)
                            push!(I_idx, nu + ga_id); push!(J_idx, gb_id); push!(V_val, cxz * pab)
                        end
                        if czz != 0.0
                            push!(I_idx, nu + ga_id); push!(J_idx, nu + gb_id); push!(V_val, czz * pab)
                        end
                    end
                end
            end
        end
    end
    Kfs = sparse(I_idx, J_idx, V_val, Nu2, Nu2)
    return SparseMatrixCSC{Float64,Int}(0.5 * (Kfs + sparse(transpose(Kfs))))
end
