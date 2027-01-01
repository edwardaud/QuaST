# The matrix-free tangent-vector product of the per-step Newton.
#
# `_semquad_jvp_ku` evaluates the action of the perturbed velocity stiffness on
# the base velocity at each element's own quadrature points, without the global
# sparse assembly.  It was written for the steady Newton and is the only piece of
# that machinery the time-stepping Newton still needs, so it lives on its own.

# Unified default `d eta / d T` fallback when `deta_T_fun === nothing`, shared
# across forward JVP (`_semquad_jvp_ku`, `_semquad_energy_dissipation_jvp`),
# adjoint JTVP (`_semquad_adj_ku_T`, `_semquad_adj_energy_u_T`), and `:H`
# sensitivity (`_semquad_adj_eta_dH`).
@inline function _semquad_default_deta_T(g::AbstractGeometry, pr::Params,
                                         x::Float64, y::Float64, h::Float64,
                                         thq::Float64)::Float64
    pr.eta_law === :const && return 0.0
    (pr.eta_law === :tosi || pr.eta_law === :composite) &&
        throw(ArgumentError(
            "_semquad_default_deta_T cannot evaluate temperature derivative for " *
            "strain-rate-dependent eta_law=:$(pr.eta_law); make_eta must return a non-nothing deta_T_fun"))
    T = (g isa CartesianBox ? semquad_base_T(pr, y) : semquad_base_T(pr, g, x, y)) + thq
    d = deta_dT_at(T, h, pr)
    pr.eta_multiplier === nothing || (d *= Float64(pr.eta_multiplier(x, y)))
    pr.eta_ref == 1.0 || (d /= pr.eta_ref)
    return d
end

"""
    _semquad_jvp_ku(sq, q, pr, theta, v, u)

Matrix-free `K(deta) * u` for the Newton JVP, with
`deta = (deta/dT) * delta-theta`.

The JVP only needs the action of the perturbed velocity stiffness on the base
velocity, but the historical path built the whole global K/B/constraint system
(`assemble_only=true`) just to use it.  This routine evaluates the temperature
and its perturbation at each element's own quadrature points from the local
nodal values (no tree search), builds the same element stiffness as the
production assembler (`deviatoric=false`, same quadrature), and applies it to
the element-local base velocity.  The cost is O(nleaves * (2*nv)^2) instead of
a global sparse assembly, and it matches the assembled `K * u` to round-off.
"""
function _semquad_jvp_ku(sq::SemQuad, q::Int, pr::Params,
                         theta::Vector{Float64}, v::Vector{Float64},
                         u::Vector{Float64};
                         deta_T_fun::Union{Nothing,Function}=nothing)
    # Cut 3: the box body below is the historical arithmetic; a mapped geometry
    # has its own method (the gradients and the base state go through the map).
    # The `isa` branch keeps the box call static (this is a per-Newton-iteration
    # path, not a per-leaf one, so the branch is not in any hot loop).
    sq.geom isa CartesianBox ||
        return _semquad_jvp_ku_mapped(sq.geom, sq, q, pr, theta, v, u;
                                      deta_T_fun=deta_T_fun)
    N = sq.N
    p = sq.p
    n = p + 1
    nv = n * n
    fd = make_fedata(p, q)
    phi = zeros(Float64, nv)
    gx = zeros(Float64, nv)
    gz = zeros(Float64, nv)
    Kloc = zeros(Float64, 2nv, 2nv)
    uloc = zeros(Float64, 2nv)
    outl = zeros(Float64, 2nv)
    out = zeros(Float64, 2 * N)
    a2 = pr.deviatoric ? (4.0 / 3.0) : 2.0
    c2 = 2.0 / 3.0
    for lf in sq.leaves
        hx = leaf_hx(sq, lf[1]); hy = leaf_hy(sq, lf[1])
        x0 = lf[2] * hx; y0 = lf[3] * hy
        ids = sq.elem[lf]
        fill!(Kloc, 0.0)
        for qy in 1:fd.nq, qx in 1:fd.nq
            y = y0 + 0.5 * (fd.gl_x[qy] + 1.0) * hy
            w = 0.25 * hx * hy * fd.gl_w[qx] * fd.gl_w[qy]
            Tq = 0.0; dTq = 0.0
            for j in 1:n, i in 1:n
                k = (j - 1) * n + i
                phi[k] = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                gx[k] = fd.dphi_v[i, qx] * fd.phi_v[j, qy] * (2.0 / hx)
                gz[k] = fd.phi_v[i, qx] * fd.dphi_v[j, qy] * (2.0 / hy)
                Tq += theta[ids[k]] * phi[k]
                dTq += v[ids[k]] * phi[k]
            end
            x = x0 + 0.5 * (fd.gl_x[qx] + 1.0) * hx
            # `deta_T_fun` overrides the built-in d eta/d T of the temperature
            # laws (the composite/strain-rate-dependent laws need their own
            # derivative, which also has to see the strain rate).
            deta = deta_T_fun === nothing ?
                   _semquad_default_deta_T(sq.geom, pr, x, y, y, Tq) :
                   deta_T_fun(x, y)
            etaq = deta * dTq
            if pr.deviatoric
                for k in 1:nv, l in 1:nv
                    Kloc[k, l] += etaq * (a2 * gx[k] * gx[l] + gz[k] * gz[l]) * w
                    Kloc[nv + k, nv + l] += etaq * (a2 * gz[k] * gz[l] +
                                                    gx[k] * gx[l]) * w
                    Kloc[k, nv + l] += etaq * (gz[k] * gx[l] - c2 * gx[k] * gz[l]) * w
                    Kloc[nv + k, l] += etaq * (gx[k] * gz[l] - c2 * gz[k] * gx[l]) * w
                end
            else
                for k in 1:nv, l in 1:nv
                    Kloc[k, l] += etaq * (a2 * gx[k] * gx[l] + gz[k] * gz[l]) * w
                    Kloc[nv + k, nv + l] += etaq * (a2 * gz[k] * gz[l] +
                                                    gx[k] * gx[l]) * w
                    Kloc[k, nv + l] += etaq * (gz[k] * gx[l]) * w
                    Kloc[nv + k, l] += etaq * (gx[k] * gz[l]) * w
                end
            end
        end
        for k in 1:nv
            uloc[k] = u[ids[k]]
            uloc[nv + k] = u[N + ids[k]]
        end
        mul!(outl, Kloc, uloc)
        for k in 1:nv
            out[ids[k]] += outl[k]
            out[N + ids[k]] += outl[nv + k]
        end
    end
    return out
end

"""
    _semquad_jvp_ku(g, sq, q, pr, theta, v, u; deta_T_fun=nothing)

Mapped method of [`_semquad_jvp_ku`](@ref) (cut 3): the same matrix-free
`K(deta) * u` with the mapped quadrature measure, the chain-rule physical basis
gradients, and the temperature/base state evaluated at the physical height
`h = height(g,x,y)`.  The box body above is unchanged.
"""
function _semquad_jvp_ku_mapped(g::AbstractGeometry, sq::SemQuad, q::Int,
                                pr::Params, theta::Vector{Float64},
                                v::Vector{Float64}, u::Vector{Float64};
                                deta_T_fun::Union{Nothing,Function}=nothing)
    N = sq.N
    p = sq.p
    n = p + 1
    nv = n * n
    fd = make_fedata(p, q)
    phi = zeros(Float64, nv)
    gx = zeros(Float64, nv)
    gz = zeros(Float64, nv)
    Kloc = zeros(Float64, 2nv, 2nv)
    uloc = zeros(Float64, 2nv)
    outl = zeros(Float64, 2nv)
    out = zeros(Float64, 2 * N)
    a2 = pr.deviatoric ? (4.0 / 3.0) : 2.0
    c2 = 2.0 / 3.0
    is_axisym = g isa AxisymmetricShell
    phir = is_axisym ? zeros(Float64, nv) : Float64[]
    for lf in sq.leaves
        ids = sq.elem[lf]
        lm = leaf_metric(g, sq, lf, fd)
        fill!(Kloc, 0.0)
        for qy in 1:fd.nq, qx in 1:fd.nq
            x, y = quad_point(lm, sq, lf, fd, qx, qy)
            w = quad_measure(lm, fd, qx, qy)
            h = height(g, x, y)
            Tq = 0.0; dTq = 0.0
            invR = is_axisym ? (1.0 / x) : 0.0
            for j in 1:n, i in 1:n
                k = (j - 1) * n + i
                phi[k] = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                gx[k], gz[k] = basis_grad(lm, fd, qx, qy, i, j)
                is_axisym && (phir[k] = phi[k] * invR)
                Tq += theta[ids[k]] * phi[k]
                dTq += v[ids[k]] * phi[k]
            end
            # `deta_T_fun` overrides the built-in d eta/d T of the temperature
            # laws; it is a function of the physical point on both paths.
            deta = deta_T_fun === nothing ?
                   _semquad_default_deta_T(g, pr, x, y, h, Tq) :
                   deta_T_fun(x, y)
            etaq = deta * dTq
            if is_axisym
                if pr.deviatoric
                    for k in 1:nv, l in 1:nv
                        Kloc[k, l] += etaq * (a2 * gx[k] * gx[l] + gz[k] * gz[l] +
                                              a2 * phir[k] * phir[l] -
                                              c2 * (gx[k] * phir[l] + phir[k] * gx[l])) * w
                        Kloc[nv + k, nv + l] += etaq * (a2 * gz[k] * gz[l] +
                                                        gx[k] * gx[l]) * w
                        Kloc[k, nv + l] += etaq * (gz[k] * gx[l] -
                                                   c2 * (gx[k] + phir[k]) * gz[l]) * w
                        Kloc[nv + k, l] += etaq * (gx[k] * gz[l] -
                                                   c2 * gz[k] * (gx[l] + phir[l])) * w
                    end
                else
                    for k in 1:nv, l in 1:nv
                        Kloc[k, l] += etaq * (a2 * gx[k] * gx[l] + gz[k] * gz[l] +
                                              2.0 * phir[k] * phir[l]) * w
                        Kloc[nv + k, nv + l] += etaq * (a2 * gz[k] * gz[l] +
                                                        gx[k] * gx[l]) * w
                        Kloc[k, nv + l] += etaq * (gz[k] * gx[l]) * w
                        Kloc[nv + k, l] += etaq * (gx[k] * gz[l]) * w
                    end
                end
            elseif pr.deviatoric
                for k in 1:nv, l in 1:nv
                    Kloc[k, l] += etaq * (a2 * gx[k] * gx[l] + gz[k] * gz[l]) * w
                    Kloc[nv + k, nv + l] += etaq * (a2 * gz[k] * gz[l] +
                                                    gx[k] * gx[l]) * w
                    Kloc[k, nv + l] += etaq * (gz[k] * gx[l] - c2 * gx[k] * gz[l]) * w
                    Kloc[nv + k, l] += etaq * (gx[k] * gz[l] - c2 * gz[k] * gx[l]) * w
                end
            else
                for k in 1:nv, l in 1:nv
                    Kloc[k, l] += etaq * (a2 * gx[k] * gx[l] + gz[k] * gz[l]) * w
                    Kloc[nv + k, nv + l] += etaq * (a2 * gz[k] * gz[l] +
                                                    gx[k] * gx[l]) * w
                    Kloc[k, nv + l] += etaq * (gz[k] * gx[l]) * w
                    Kloc[nv + k, l] += etaq * (gx[k] * gz[l]) * w
                end
            end
        end
        for k in 1:nv
            uloc[k] = u[ids[k]]
            uloc[nv + k] = u[N + ids[k]]
        end
        mul!(outl, Kloc, uloc)
        for k in 1:nv
            out[ids[k]] += outl[k]
            out[N + ids[k]] += outl[nv + k]
        end
    end
    return out
end
