# Gradient-jump error indicator of the continuous quadtree SEM field.
# ---------------------------------------------------------------------------
# Gradient-jump error indicator for the continuous quadtree SEM field.
# The value is continuous, but the normal derivative is not; the jump between
# the coarse and fine one-sided derivatives is the same indicator the DG
# prototype (removed with the classic policy) used, with the coarse side
# interpolated at the fine-side
# quadrature points.  Boundary faces add |du/dn|^2 so the thermal boundary
# layers are marked as well.
# ---------------------------------------------------------------------------

"""
    SemQuadJumpWork(n)

Per-call scratch of the gradient-jump indicator: one buffer per 1-D length `n`.
The face loop reuses it for every coarse/fine sub-face, so the indicator
allocates once per call instead of ~1.6 kB per face pair (the buffers were
`BL`, `wq`, `pos`, `xiL`, `cL`, `cR`, `dL`, `dR` and the two `lagrange_eval`
results; `--track-allocation=user` charged 67.4 MB to `_semquad_subface_derivs`
per 4 AMR cycles on the 10 000-leaf state).
"""
struct SemQuadJumpWork
    Lb::Vector{Float64}     # Lagrange values at the current fine point
    dLb::Vector{Float64}    # their derivatives (unused, `lagrange_eval!` writes them)
    dL::Vector{Float64}     # coarse-side one-sided derivative
    dR::Vector{Float64}     # fine-side one-sided derivative
    wq::Vector{Float64}     # fine-side face weights
    pos::Vector{Float64}    # physical face abscissae
    xiL::Vector{Float64}    # coarse-side reference abscissae
    cL::Vector{Float64}     # coarse-side normal derivative coefficients
    cR::Vector{Float64}     # fine-side normal derivative coefficients
    cB::Vector{Float64}     # boundary-face derivative coefficients
end

function SemQuadJumpWork(n::Int)
    SemQuadJumpWork(zeros(Float64, n), zeros(Float64, n), zeros(Float64, n),
                    zeros(Float64, n), zeros(Float64, n), zeros(Float64, n),
                    zeros(Float64, n), zeros(Float64, n), zeros(Float64, n),
                    zeros(Float64, n))
end

"""
    _semquad_subface_derivs!(w, sq, L, R, dir, u)

Workspace form of [`_semquad_subface_derivs`](@ref): fills `w.wq`, `w.dL` and
`w.dR` and returns them.  Same arithmetic and loop order as the allocating
form (the `BL` matrix is gone: row `q` is consumed as soon as it is evaluated,
exactly as the historical `BL[q, :] .= Lb` + `dL[q] += BL[q,a]*da` sequence).
"""
function _semquad_subface_derivs!(w::SemQuadJumpWork, sq::SemQuad,
                                  L::NTuple{3,Int}, R::NTuple{3,Int},
                                  dir::Symbol, u::Vector{Float64})
    p = sq.p
    n = p + 1
    hL = leaf_hy(sq, L[1]); hR = leaf_hy(sq, R[1])
    hxL = leaf_hx(sq, L[1]); hxR = leaf_hx(sq, R[1])
    xL = L[2] * hxL; yL = L[3] * hL
    xR = R[2] * hxR; yR = R[3] * hR
    rule = gll_rule_cached(p)
    idsL = sq.elem[L]
    idsR = sq.elem[R]
    vertical = dir === :xplus || dir === :xminus
    if vertical
        # x-face: normal derivative d/dx, parametrised by y
        hw = 0.5 * hR
        iFL = dir === :xplus ? n : 1
        iFR = dir === :xplus ? 1 : n
        for q in 1:n
            w.wq[q] = hw * sq.w[q]
            w.pos[q] = yR + 0.5 * (sq.xi[q] + 1.0) * hR
            w.xiL[q] = 2.0 * (w.pos[q] - yL) / hL - 1.0
        end
        hcL = 2.0 / hxL
        hcR = 2.0 / hxR
        for i in 1:n
            w.cL[i] = hcL * sq.D[iFL, i]
            w.cR[i] = hcR * sq.D[iFR, i]
        end
        for q in 1:n
            lagrange_eval!(w.Lb, w.dLb, rule, w.xiL[q])
            dq = 0.0
            for a in 1:n
                da = 0.0
                for i in 1:n
                    da += w.cL[i] * u[idsL[(a - 1) * n + i]]
                end
                dq += w.Lb[a] * da
            end
            w.dL[q] = dq
            dq = 0.0
            for i in 1:n
                dq += w.cR[i] * u[idsR[(q - 1) * n + i]]
            end
            w.dR[q] = dq
        end
    else
        # y-face: normal derivative d/dy, parametrised by x
        hw = 0.5 * hxR
        iFL = dir === :yplus ? n : 1
        iFR = dir === :yplus ? 1 : n
        for q in 1:n
            w.wq[q] = hw * sq.w[q]
            w.pos[q] = xR + 0.5 * (sq.xi[q] + 1.0) * hxR
            w.xiL[q] = 2.0 * (w.pos[q] - xL) / hxL - 1.0
        end
        hcL = 2.0 / hL
        hcR = 2.0 / hR
        for i in 1:n
            w.cL[i] = hcL * sq.D[iFL, i]
            w.cR[i] = hcR * sq.D[iFR, i]
        end
        for q in 1:n
            lagrange_eval!(w.Lb, w.dLb, rule, w.xiL[q])
            dq = 0.0
            for a in 1:n
                da = 0.0
                for i in 1:n
                    da += w.cL[i] * u[idsL[(i - 1) * n + a]]
                end
                dq += w.Lb[a] * da
            end
            w.dL[q] = dq
            dq = 0.0
            for i in 1:n
                dq += w.cR[i] * u[idsR[(i - 1) * n + q]]
            end
            w.dR[q] = dq
        end
    end
    return w.wq, w.dL, w.dR
end

"""One-sided normal-derivative traces of a coarse/fine sub-face at the fine-side
GLL points (SEM version of `dgquad._subface_derivs`)."""
function _semquad_subface_derivs(sq::SemQuad, L::NTuple{3,Int}, R::NTuple{3,Int},
                                 dir::Symbol, u::Vector{Float64})
    return _semquad_subface_derivs!(SemQuadJumpWork(sq.p + 1), sq, L, R, dir, u)
end

"""
    semquad_velocity_jump(sq, qt, ux, uz)

Per-leaf indicator built from the gradient jump of the *velocity*, the sum of the
two components' jumps.  The default `semquad_gradient_jump` on `theta` sees the
thermal boundary layers but not a velocity field that oscillates on the grid
scale while the temperature stays smooth, which is what happens at high Rayleigh
number. This indicator is the same estimator applied to a
field that carries that error.

`sx` and `sz` are the velocity components on the scalar node layout of `sq`
(the Q2 space of the same tree), so no interpolation is needed.
"""
function semquad_velocity_jump(sq::SemQuad, qt::Quadtree,
                               ux::Vector{Float64}, uz::Vector{Float64})
    length(ux) == sq.N || throw(ArgumentError("ux has $(length(ux)) entries, " *
                                              "mesh has $(sq.N) dofs"))
    length(uz) == sq.N || throw(ArgumentError("uz has $(length(uz)) entries, " *
                                              "mesh has $(sq.N) dofs"))
    jx = semquad_gradient_jump(sq, qt, ux)
    jz = semquad_gradient_jump(sq, qt, uz)
    for (lf, v) in jx
        jx[lf] = v + get(jz, lf, 0.0)
    end
    return jx
end
"""
    semquad_combined_jump(sq, qt, theta, ux, uz)

The theta and velocity jump indicators combined so that neither field can
dominate the other by its raw magnitude.

**Rule.**  Each field is divided by the statistic the Dörfler marking actually
consumes -- its total mass over the leaves -- and the two dimensionless shapes
are added:

```text
eta_both = total(jt) * (jt / total(jt) + jv / total(jv))
         = jt + (total(jt) / total(jv)) * jv
```

The second form is what the code evaluates.  It is the same ranking as the pure
`jt/total(jt) + jv/total(jv)` sum because `total(jt) > 0` is a common positive
factor, which changes no threshold and no selected leaf under the mass-based
cut (`refine_frac` is a fraction of the total). Keeping
the factor makes the return value literally the theta indicator in the at-rest
limit instead of a rescaled copy of it.  Either field's absolute units then
cancel: multiplying `theta` by any positive constant scales the whole
combination by a positive constant (the cut is invariant), and multiplying the
velocity by one changes nothing at all because `jv` and `total(jv)` are both
quadratic in `u`.  That is the operational meaning of "neither dominates".

**Limits, both exact.**

- `total(jv) == 0` (the flow is at rest, or its velocity jump is identically
  zero): the velocity term carries no information, and the result is exactly
  `semquad_gradient_jump(sq, qt, theta)`.  This is what lets `:both` run at
  `t = 0` without collapsing the mesh the way a velocity-only indicator does.
- `total(jt) == 0` (a uniform `theta`, no temperature jump): there is no theta
  scale to weight against, so the result is the velocity indicator itself (the
  marking is scale-invariant, so this is the only informative term).

The historical plain sum `jt + jv` is **not** this: at Ra = 1e8 on the developed
2.5 x 1 card the velocity total is 3.19e14 against theta's 6.11, so the sum is
the velocity dictionary to printer precision and `:both` is an alias of
`:velocity` rather than a second indicator.  G234 pins the normalised rule:
exact at-rest equality with `:theta`, equal mass from the two fields, invariance
to rescaling either field, and a selected set that differs from both fields' when
both have signal.
"""
function semquad_combined_jump(sq::SemQuad, qt::Quadtree, theta::Vector{Float64},
                               ux::Vector{Float64}, uz::Vector{Float64})
    jt = semquad_gradient_jump(sq, qt, theta)
    jv = semquad_velocity_jump(sq, qt, ux, uz)
    total_t = 0.0
    for v in values(jt)
        total_t += max(v, 0.0)
    end
    total_v = 0.0
    for v in values(jv)
        total_v += max(v, 0.0)
    end
    # At rest the velocity indicator is identically zero: return the theta
    # dictionary itself (exact equality, no division by zero).
    total_v > 0.0 || return jt
    # No temperature signal: the velocity is the only informative field.  The
    # mass cut is scale-invariant, so returning `jv` changes no selection.
    total_t > 0.0 || return jv
    w = total_t / total_v
    for (lf, v) in jv
        jt[lf] = get(jt, lf, 0.0) + w * v
    end
    return jt
end

"""
    semquad_gradient_jump(sq, qt, u)

Per-leaf indicator `(h/2) * int_face [du.n]^2 ds` summed over interior faces,
plus `(h/2) * int_boundary (du.n)^2 ds` on the domain boundary.  The boundary
term is needed for thermal boundary layers; without it the estimator only sees
interior jumps.

The value is continuous, but the normal derivative is not; the jump between the
coarse and fine one-sided derivatives is the same indicator the DG prototype
used, with the coarse side interpolated at the fine-side quadrature points.

Stage 0 cut 6: a mapped geometry uses the **physical** variant (GEOM_DESIGN
§6.8); the box body below is the box specialisation of the same estimator:

  * the normal derivative is the true physical one-sided `n . grad u`, with
    `n` the outward unit normal of the fine side's face (from the cached
    `MappedFaceMetric`) and `grad u` the chain rule at the same physical point;
  * the face measure is the physical face Jacobian `ds/dq` (not the reference
    length) and the coarse side is evaluated at the fine node's **logical**
    position on the coarse face (`global_logical` + `leaf_ref`), never at a
    rounded physical position (GEOM_DESIGN §2.1 rule 4, §6.8);
  * the `(h/2)` scale is `leaf_normal_size`, the physical normal extent of the
    element ([`leaf_normal_size`](@ref)), which varies with the map — the whole
    point of the physical choice: a logical-gradient estimator would be wrong
    by the local physical cell-size ratio (`test/t_g272_mapped_amr.jl` (c));
  * the boundary term is added on the geometry's physical Dirichlet walls
    (`nu_wall_sides`, `:yminus`/`:yplus` for every stage-0 geometry; the
    annulus will register its circles there).

On the box map this reduces to the box estimator up to floating-point
association (the chain rule with the cached `J^{-1}` instead of the precomputed
`2/h` coefficients, and `2/|grad xi|` instead of `leaf_hx`): measured max
absolute difference 1.7e-18 and max relative difference 1.0e-16 on general
smooth fields (G272 (b) prints it).  The box path itself never takes this body.

**History (2026-11-25).**  Until this date the box body's fine-side y-face
one-sided derivative contracted the wrong nodal index -- `u[idsR[(q-1)*n+i]]`
(the x index of row q) instead of `u[idsR[(i-1)*n+q]]` (the y index of column
q).  The defect is recorded in the indicator audit and the bug ledger; the box
body below now contains the corrected
index and reproduces the corrected estimator.  The nine-hash process dump
(`out_julia/agent/state_dump_run.jl`) does **not** pin this arithmetic -- its
AMR cycle is inert, so its hashes are invariant under the correction; the
independent oracle of `test/t_g278_indicator_oracle.jl` is the pin.
"""
function semquad_gradient_jump(sq::SemQuad, qt::Quadtree, u::Vector{Float64})
    return _semquad_gradient_jump(sq.geom, sq, qt, u)
end

# Box body: the box specialisation of the estimator above (precomputed 2/h
# scalings instead of the mapped chain rule), with the y-face fine-side index
# corrected on 2026-11-25.  G217/G266 carry gate-local copies of this arithmetic
# and G278 is the independent oracle.  The nine-hash process dump does not pin
# the indicator (its AMR cycle is inert).
function _semquad_gradient_jump(::CartesianBox, sq::SemQuad, qt::Quadtree,
                               u::Vector{Float64})
    n = sq.p + 1
    eta = Dict{NTuple{3,Int},Float64}()
    # `Dict` growth is O(#leaves) rehashes; every consumer either looks a leaf
    # up or sorts the entries, so the table capacity has no arithmetic effect.
    sizehint!(eta, length(sq.leaves))
    for lf in sq.leaves
        eta[lf] = 0.0
    end
    w = SemQuadJumpWork(n)
    for pf in face_pairs(qt)
        L, R, dir = pf.leafL, pf.leafR, pf.dir
        wq, dL, dR = _semquad_subface_derivs!(w, sq, L, R, dir, u)
        J = 0.0
        for q in eachindex(wq)
            J += wq[q] * (dL[q] - dR[q])^2
        end
        # the (h/2) scale uses the face-normal element size
        normal_x = dir === :xplus || dir === :xminus
        hL = normal_x ? leaf_hx(sq, L[1]) : leaf_hy(sq, L[1])
        hR = normal_x ? leaf_hx(sq, R[1]) : leaf_hy(sq, R[1])
        eta[L] += 0.5 * hL * J
        eta[R] += 0.5 * hR * J
    end
    # Boundary faces: the one-sided normal derivative is the only trace.
    for lf in sq.leaves
        h = leaf_hy(sq, lf[1])
        hx = leaf_hx(sq, lf[1])
        ids = sq.elem[lf]
        for dir in (:xminus, :xplus, :yminus, :yplus)
            has_no_face_neighbor(qt, lf, dir) || continue
            # Left/right walls are insulating (natural Neumann, dtheta/dx=0);
            # a one-sided x-derivative there is not a physical jump and would
            # keep refining the whole side column forever.  Only top/bottom
            # Dirichlet walls contribute a boundary-jump term.
            (dir === :xminus || dir === :xplus) && continue
            if dir === :xminus || dir === :xplus
                iF = dir === :xminus ? 1 : n
                c = (2.0 / hx) .* sq.D[iF, :]
                for j in 1:n
                    d = 0.0
                    for i in 1:n
                        d += c[i] * u[ids[(j - 1) * n + i]]
                    end
                    wf = 0.5 * h * sq.w[j]
                    eta[lf] += 0.5 * h * wf * d^2
                end
            else
                jF = dir === :yminus ? 1 : n
                hc = 2.0 / h
                for i in 1:n
                    w.cB[i] = hc * sq.D[jF, i]
                end
                for i in 1:n
                    d = 0.0
                    for j in 1:n
                        d += w.cB[j] * u[ids[(j - 1) * n + i]]
                    end
                    wf = 0.5 * hx * sq.w[i]
                    eta[lf] += 0.5 * h * wf * d^2
                end
            end
        end
    end
    return eta
end

# ---------------------------------------------------------------------------
# Mapped body (cut 6): physical normal derivatives and physical face measures.
# ---------------------------------------------------------------------------

# One-sided physical normal derivative of `u` on leaf `lf` at the face point
# `(xi,eta)` with face normal `(nx,ny)`.
@inline function _mapped_normal_derivative(g::AbstractGeometry, sq::SemQuad,
                                          u::Vector{Float64},
                                          lf::NTuple{3,Int}, xi::Float64,
                                          eta::Float64, nx::Float64,
                                          ny::Float64)
    gx, gy = _semquad_grad_ref(g, sq, u, lf, xi, eta)
    return nx * gx + ny * gy
end

function _semquad_gradient_jump(g::AbstractGeometry, sq::SemQuad,
                                qt::Quadtree, u::Vector{Float64})
    n = sq.p + 1
    eta = Dict{NTuple{3,Int},Float64}()
    sizehint!(eta, length(sq.leaves))
    for lf in sq.leaves
        eta[lf] = 0.0
    end
    # Interior sub-faces: the coarse leaf is `leafL`, the fine side `leafR`; the
    # physical normal is taken from the fine side's cached face metric and both
    # one-sided gradients are dotted with the same vector, so the jump is
    # orientation-independent.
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
            # Coarse side: evaluate at the same logical face point, located on
            # the coarse leaf by logical arithmetic only.  Stage 0.5c1: on a
            # ring a cross-seam pair has the fine face one logical period away
            # from the coarse leaf, so the abscissa is wrapped into the coarse
            # leaf (the pair's two faces are the same physical curve).  A
            # bounded tree never takes the branch: its abscissa is already in
            # [-1, 1].
            S, T = global_logical(sq, R, xiR, etaR)
            xiL, etaL = leaf_ref(sq, L, S, T)
            if qt.seam === :periodic && (dir === :yplus || dir === :yminus)
                nL = leaf_nside_y(sq, L[1])
                etaL < -1.0 && (etaL += 2.0 * nL)
                etaL > 1.0 && (etaL -= 2.0 * nL)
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
    # Boundary faces on the physical Dirichlet walls only (the logical sides the
    # geometry's Nusselt pair names; the insulating sides add no physical jump,
    # exactly the box body's "skip the left/right walls").
    for lf in sq.leaves
        for dir in nu_wall_sides(g)
            has_no_face_neighbor(qt, lf, dir) || continue
            fm = _mapped_face_metric(g, sq, lf, dir, sq.xi)
            h = leaf_normal_size(g, sq, lf, dir)
            acc = 0.0
            @inbounds for q in 1:n
                xiq, etaq = _wall_ref_point(dir, sq.xi[q])
                d = _mapped_normal_derivative(g, sq, u, lf, xiq, etaq,
                                              fm.nx[q], fm.ny[q])
                acc += fm.jac[q] * sq.w[q] * d^2
            end
            eta[lf] += 0.5 * h * acc
        end
    end
    return eta
end

# ---------------------------------------------------------------------------
# Stage W1: Physics-aware & composite weighted AMR error indicators
# ---------------------------------------------------------------------------

const _AMR_COMPOSITE_KEYS = (:theta, :velocity, :composition, :plastic,
                             :phase, :free_surface)

function _validate_amr_weights(weights::NamedTuple)
    isempty(weights) &&
        throw(ArgumentError("amr_weights must contain at least one positive component weight"))
    has_pos = false
    for (k, v) in pairs(weights)
        k in _AMR_COMPOSITE_KEYS ||
            throw(ArgumentError("unknown amr_weights key :$k (allowed: $(join(_AMR_COMPOSITE_KEYS, ", ")))"))
        (v isa Real && !(v isa Bool) && isfinite(v) && v >= 0.0) ||
            throw(ArgumentError("amr_weights.$k must be a finite real number >= 0 (got $v)"))
        v > 0.0 && (has_pos = true)
    end
    has_pos ||
        throw(ArgumentError("amr_weights must have at least one strictly positive weight"))
    return nothing
end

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
        for pf in face_pairs(qt)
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
            area = 0.0
            for qy in 1:fd.nq, qx in 1:fd.nq
                w = quad_measure(lm, fd, qx, qy)
                area += w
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
    fps = g isa CartesianBox ? face_pairs(qt) : face_pairs(qt, g)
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
            area = 0.0
            for qy in 1:fd.nq, qx in 1:fd.nq
                w = quad_measure(lm, fd, qx, qy)
                area += w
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
    semquad_plastic_indicator(sq, qt; chi=nothing, edot=nothing,
                              ux=nothing, uz=nothing, pr=nothing,
                              theta=nothing, pv=nothing, sp=nothing,
                              material_model=nothing, comp_fields=nothing)
        -> Dict{NTuple{3,Int},Float64}

Per-leaf AMR error indicator tracking plastic shear-band localization and active
yielding.  Combines:
- interior gradient energy and jumps of accumulated plastic weakening `chi`
  (when provided),
- cell-integrated active plastic strain-rate energy `int_K edot_pl^2 dV` (when
  velocity/pressure/temperature and an active yielding law or `MaterialModel`
  are supplied), or interior gradient energy of the strain-rate invariant `edot`
  otherwise.
"""
function semquad_plastic_indicator(sq::SemQuad, qt::Quadtree;
                                   chi::Union{Nothing,Vector{Float64}}=nothing,
                                   edot::Union{Nothing,Vector{Float64}}=nothing,
                                   ux::Union{Nothing,Vector{Float64}}=nothing,
                                   uz::Union{Nothing,Vector{Float64}}=nothing,
                                   pr=nothing,
                                   theta::Union{Nothing,Vector{Float64}}=nothing,
                                   pv::Union{Nothing,Vector{Float64}}=nothing,
                                   sp::Union{Nothing,SemQuad,SemDGP}=nothing,
                                   material_model=nothing,
                                   comp_fields=nothing)
    eta = Dict{NTuple{3,Int},Float64}()
    sizehint!(eta, length(sq.leaves))
    for lf in sq.leaves
        eta[lf] = 0.0
    end
    if chi !== nothing
        ec = _semquad_interior_field_indicator(sq, qt, chi)
        for (lf, v) in ec
            eta[lf] += v
        end
    end
    has_vel = ux !== nothing && uz !== nothing
    has_mm_y = material_model !== nothing && _model_has_yield(material_model)
    has_pr_y = pr !== nothing && yield_active(pr)
    if (has_mm_y || has_pr_y) && has_vel && theta !== nothing &&
       pv !== nothing && sp !== nothing
        g = sq.geom
        n = sq.p + 1
        fd = make_fedata(sq.p, max(sq.p - 1, 1))
        ed_fld = edot === nothing ? semquad_strain_rate_field(sq, ux, uz) : edot
        lvs = Set(sq.leaves)
        nmat = has_mm_y ? length(material_model.materials) : 0
        wbuf = has_mm_y ? Vector{Float64}(undef, nmat) : Float64[]
        cbuf = (has_mm_y && comp_fields !== nothing) ?
               Vector{Float64}(undef, length(comp_fields)) : Float64[]
        for lf in sq.leaves
            ids = sq.elem[lf]
            lm = g isa CartesianBox ? nothing : leaf_metric(g, sq, lf, fd)
            hx = g isa CartesianBox ? leaf_hx(sq, lf[1]) : 0.0
            hy = g isa CartesianBox ? leaf_hy(sq, lf[1]) : 0.0
            x0 = g isa CartesianBox ? lf[2] * hx : 0.0
            y0 = g isa CartesianBox ? lf[3] * hy : 0.0
            acc = 0.0
            for qy in 1:fd.nq, qx in 1:fd.nq
                if g isa CartesianBox
                    x = x0 + 0.5 * (fd.gl_x[qx] + 1.0) * hx
                    y = y0 + 0.5 * (fd.gl_x[qy] + 1.0) * hy
                    w = 0.25 * hx * hy * fd.gl_w[qx] * fd.gl_w[qy]
                    h = y
                else
                    x, y = quad_point(lm, sq, lf, fd, qx, qy)
                    w = quad_measure(lm, fd, qx, qy)
                    h = height(g, x, y)
                end
                thq = 0.0; edq = 0.0; chq = 0.0
                @inbounds for j in 1:n, i in 1:n
                    k = (j - 1) * n + i
                    ph = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                    gid = ids[k]
                    thq += theta[gid] * ph
                    edq += ed_fld[gid] * ph
                    chi === nothing || (chq += chi[gid] * ph)
                end
                Tq = (g isa CartesianBox ? semquad_base_T(pr, h) :
                      semquad_base_T(pr, g, x, y)) + thq
                pq = _semquad_eval_at(sp, pv, x, y, lvs)
                epl = if has_mm_y
                    if comp_fields === nothing
                        wbuf[1] = 1.0
                    else
                        @inbounds for m in eachindex(cbuf)
                            cbuf[m] = _semquad_eval_at(sq, comp_fields[m], x, y, lvs)
                        end
                        material_weights!(wbuf, cbuf, nmat)
                    end
                    s_pl = 0.0
                    @inbounds for im in 1:nmat
                        wm = wbuf[im]
                        wm == 0.0 && continue
                        s_pl += wm * material_plastic_strain_rate(
                            material_model.materials[im], Tq, h, edq, pq, chq)
                    end
                    s_pl
                else
                    semquad_plastic_strain_rate(Tq, h, edq, pq, chq, pr)
                end
                acc += w * epl * epl
            end
            eta[lf] += acc
        end
    elseif edot !== nothing || has_vel
        ed_fld = edot === nothing ? semquad_strain_rate_field(sq, ux, uz) : edot
        ee = _semquad_interior_field_indicator(sq, qt, ed_fld)
        for (lf, v) in ee
            eta[lf] += v
        end
    end
    return eta
end

"""
    semquad_phase_indicator(sq, qt, pr, theta, phases) -> Dict{NTuple{3,Int},Float64}

Per-leaf AMR error indicator tracking phase-transition fronts by integrating
the dimensionless phase-gradient density
`sum_i (width_i * dGamma_i/dz)^2 = sum_i 0.25 * sech^4(dev_i / width_i)` over
each leaf.  Peaks strictly along Clapeyron-warped phase boundaries (box or
mapped geometries) and vanishes identically when `phases` is empty.
"""
function semquad_phase_indicator(sq::SemQuad, qt::Quadtree, pr::Params,
                                 theta::Vector{Float64},
                                 phases::AbstractVector{PhaseTransition})
    length(theta) == sq.N ||
        throw(ArgumentError("theta length ($(length(theta))) != sq.N ($(sq.N))"))
    eta = Dict{NTuple{3,Int},Float64}()
    sizehint!(eta, length(sq.leaves))
    for lf in sq.leaves
        eta[lf] = 0.0
    end
    isempty(phases) && return eta
    g = sq.geom
    n = sq.p + 1
    fd = make_fedata(sq.p, max(sq.p - 1, 1))
    for lf in sq.leaves
        ids = sq.elem[lf]
        lm = g isa CartesianBox ? nothing : leaf_metric(g, sq, lf, fd)
        hx = g isa CartesianBox ? leaf_hx(sq, lf[1]) : 0.0
        hy = g isa CartesianBox ? leaf_hy(sq, lf[1]) : 0.0
        x0 = g isa CartesianBox ? lf[2] * hx : 0.0
        y0 = g isa CartesianBox ? lf[3] * hy : 0.0
        acc = 0.0
        for qy in 1:fd.nq, qx in 1:fd.nq
            if g isa CartesianBox
                x = x0 + 0.5 * (fd.gl_x[qx] + 1.0) * hx
                y = y0 + 0.5 * (fd.gl_x[qy] + 1.0) * hy
                w = 0.25 * hx * hy * fd.gl_w[qx] * fd.gl_w[qy]
                h = y
            else
                x, y = quad_point(lm, sq, lf, fd, qx, qy)
                w = quad_measure(lm, fd, qx, qy)
                h = height(g, x, y)
            end
            thq = 0.0
            @inbounds for j in 1:n, i in 1:n
                thq += theta[ids[(j - 1) * n + i]] * fd.phi_v[i, qx] * fd.phi_v[j, qy]
            end
            Tq = (g isa CartesianBox ? semquad_base_T(pr, h) :
                  semquad_base_T(pr, g, x, y)) + thq
            pden = 0.0
            @inbounds for pt in phases
                dg = pt.width * phase_dgamma_dz(pt, h, Tq)
                pden += dg * dg
            end
            acc += w * pden
        end
        eta[lf] = acc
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
                h = height(geom, x, y)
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

"""
    semquad_composite_indicator(sq, qt; weights=(theta=1.0,),
                                theta=nothing, ux=nothing, uz=nothing,
                                comp=nothing, dg_fields=nothing, chi=nothing,
                                edot=nothing, pr=nothing, pv=nothing,
                                sp=nothing, phases=PhaseTransition[],
                                material_model=nothing,
                                fs_top=false, fs_bot=false)
        -> Dict{NTuple{3,Int},Float64}

Scale-invariant mass-normalised composite AMR error indicator combining any
weighted subset of:
- `theta` ([`semquad_gradient_jump`](@ref)),
- `velocity` ([`semquad_velocity_jump`](@ref)),
- `composition` ([`semquad_composition_indicator`](@ref)),
- `plastic` ([`semquad_plastic_indicator`](@ref)),
- `phase` ([`semquad_phase_indicator`](@ref)),
- `free_surface` ([`semquad_free_surface_indicator`](@ref)).

Each active component `k` with weight `w_k > 0` is divided by its positive leaf
mass sum `S_k = sum_K max(eta_k[K], 0)` before accumulation (`eta[K] += w_k *
eta_k[K] / S_k`), skipping zero-total components cleanly without division by
zero so no physical field can swamp another by raw unit magnitude.
"""
function semquad_composite_indicator(sq::SemQuad, qt::Quadtree;
                                     weights::NamedTuple=(theta=1.0,),
                                     theta::Union{Nothing,Vector{Float64}}=nothing,
                                     ux::Union{Nothing,Vector{Float64}}=nothing,
                                     uz::Union{Nothing,Vector{Float64}}=nothing,
                                     comp=nothing,
                                     dg_fields=nothing,
                                     chi::Union{Nothing,Vector{Float64}}=nothing,
                                     edot::Union{Nothing,Vector{Float64}}=nothing,
                                     pr=nothing,
                                     pv::Union{Nothing,Vector{Float64}}=nothing,
                                     sp::Union{Nothing,SemQuad,SemDGP}=nothing,
                                     phases::AbstractVector{PhaseTransition}=PhaseTransition[],
                                     material_model=nothing,
                                     fs_top::Bool=false,
                                     fs_bot::Bool=false,
                                     fs_strip::Float64=0.1)
    _validate_amr_weights(weights)
    eta = Dict{NTuple{3,Int},Float64}()
    sizehint!(eta, length(sq.leaves))
    for lf in sq.leaves
        eta[lf] = 0.0
    end
    function _add_norm!(sub::Dict{NTuple{3,Int},Float64}, wk::Float64)
        tot = 0.0
        for v in values(sub)
            tot += max(v, 0.0)
        end
        tot > 0.0 || return
        scale = wk / tot
        for (lf, v) in sub
            v > 0.0 && (eta[lf] = get(eta, lf, 0.0) + scale * v)
        end
    end
    for (k, v) in pairs(weights)
        wk = Float64(v)
        wk > 0.0 || continue
        if k === :theta
            theta === nothing &&
                throw(ArgumentError("semquad_composite_indicator: theta weight > 0 requires theta"))
            _add_norm!(semquad_gradient_jump(sq, qt, theta), wk)
        elseif k === :velocity
            (ux !== nothing && uz !== nothing) ||
                throw(ArgumentError("semquad_composite_indicator: velocity weight > 0 requires ux and uz"))
            _add_norm!(semquad_velocity_jump(sq, qt, ux, uz), wk)
        elseif k === :composition
            (comp !== nothing || dg_fields !== nothing) || continue
            _add_norm!(semquad_composition_indicator(sq, qt, comp; dg_fields=dg_fields), wk)
        elseif k === :plastic
            _add_norm!(semquad_plastic_indicator(sq, qt; chi=chi, edot=edot,
                                                 ux=ux, uz=uz, pr=pr,
                                                 theta=theta, pv=pv, sp=sp,
                                                 material_model=material_model,
                                                 comp_fields=comp), wk)
        elseif k === :phase
            isempty(phases) && continue
            (pr !== nothing && theta !== nothing) ||
                throw(ArgumentError("semquad_composite_indicator: phase weight > 0 with non-empty phases requires pr and theta"))
            _add_norm!(semquad_phase_indicator(sq, qt, pr, theta, phases), wk)
        elseif k === :free_surface
            use_top = fs_top || (!fs_top && !fs_bot)
            _add_norm!(semquad_free_surface_indicator(sq, qt; geom=sq.geom,
                                                      top=use_top, bot=fs_bot,
                                                      strip=fs_strip), wk)
        end
    end
    return eta
end
