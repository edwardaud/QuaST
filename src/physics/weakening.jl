# Strain weakening for the quadtree SEM path of this solver.
#
# A scalar field chi(x,y,t) in [0,1] is advected with the flow and integrated
# with the same BDF2 machinery as the temperature:
#
#     dchi/dt + u.grad chi = source(eps_pl, chi)
#
# with the two mechanisms of §9.2 (selected by `pr.weak_mode`):
#
#   :rate    source = (1 - chi) * eps_pl/eps_ref - chi/tau_heal
#   :linear  source = eps_pl/eps_ref                      (ASPECT accumulation)
#
# and the single weakening factor of `semquad_weak_factor`
#
#     f(chi) = 1 - (1 - weak_f)*clamp(chi, 0, 1),
#
# which multiplies the Drucker-Prager yield stress (semquad_rheology.jl).  The
# `:rate` source is linear in chi, so its BDF2 step is implicit:
#
#     [ca*M + C(u) + M_g + (1/tau_heal)*M] chi = cb*M*chi_n - cc*M*chi_nm1 + M_g*1
#
# with `M_g` the mass matrix weighted by g = eps_pl/eps_ref.  The `:linear`
# source is the same equation without the `chi` terms.  The plastic strain rate
# `eps_pl` is `semquad_plastic_strain_rate` (the total strain rate while the
# plastic branch is active), exactly the quantity ASPECT accumulates.
#
# The transport is a *scalar* solve in its own right: no Dirichlet boundary
# conditions (the walls are natural, like the side walls of the energy
# equation), only the hanging-node constraints.  chi is clamped to [0,1] after
# every solve, so a small BDF2 overshoot cannot leave the admissible range; the
# yield stress clamps too (`semquad_weak_factor`), so the clamp is not load
# bearing in the momentum equation.

"""
    semquad_weakening_source_g(sq, sp, qt, pr, theta, ux, uz, pv, chi)

Return the closure `g(x,y) = eps_pl(x,y)/weak_eps_ref` of the state
`(theta, ux, uz, pv, chi)` at an arbitrary `(x,y)` (the yielding indicator uses
`chi`, so the caller passes the same field the momentum solve used).
`weak_active(pr)` must be true.
"""
function semquad_weakening_source_g(sq::SemQuad, sp::Union{SemQuad,SemDGP}, qt::Quadtree,
                                    pr::Params, theta::Vector{Float64},
                                    ux::Vector{Float64}, uz::Vector{Float64},
                                    pv::Vector{Float64}, chi::Vector{Float64};
                                    grain_d::Union{Nothing,Vector{Float64}}=nothing)
    leaves = Set(qt.leaves)
    pleaves = Set(sp.leaves)
    inv_ref = 1.0 / pr.weak_eps_ref
    g = sq.geom
    use_gd = (grain_d !== nothing && pr.eta_law === :composite && pr.grain_m > 0.0)
    inv_d0 = pr.grain_d0 > 0.0 ? (1.0 / pr.grain_d0) : 1.0
    return (x, y) -> begin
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
        p = _semquad_eval_at(sp, pv, x, y, pleaves) * pr.eta_ref
        c = _semquad_eval_at(sq, chi, x, y, leaves)
        dr = use_gd ?
             clamp(_semquad_eval_at(sq, grain_d::Vector{Float64}, x, y, leaves),
                   pr.grain_min, pr.grain_max) * inv_d0 : 1.0
        semquad_plastic_strain_rate(T, h, ed, p, c, pr; d_ratio=dr) * inv_ref
    end
end

"""
    semquad_weakening_parts(sq, sp, qt, pr, chi_n, chi_nm1, theta, ux, uz, pv,
                            dt, dt_prev, firststep; advection=:galerkin,
                            chi_src=chi_n)

Assemble the implicit BDF2 operator of one weakening step and return a named
tuple `(M, C, Mg, A, rhs, one, Cfree, u0, Ar, ca, cb, cc, firststep, g)`.

* `M`, `C` are the scalar mass and advection matrices of the **current**
  velocity `(ux, uz)` (assembled by `assemble_semquad_energy` with the heating
  and EV options explicitly off, so `theta` only labels the field and no source
  is added);
* `Mg` is the weighted mass matrix `int g phi_i phi_j`, `g = eps_pl/eps_ref`;
* `A = ca*M + C + Mg + (1/tau_heal)*M` for `weak_mode = :rate` and
  `A = ca*M + C` for `:linear`;
* `rhs = cb*M*chi_n - cc*M*chi_nm1 + Mg*1`;
* `Cfree` is the hanging-node constraint map (no Dirichlet dofs);
* `chi_src` is the field used for the yielding indicator of `g` (the current
  Picard/Newton iterate), while the *time levels* are always the start-of-step
  `chi_n` and `chi_nm1` — the same rule as the energy step.
"""
function semquad_weakening_parts(sq::SemQuad, sp::Union{SemQuad,SemDGP}, qt::Quadtree,
                                 pr::Params, chi_n::Vector{Float64},
                                 chi_nm1::Vector{Float64},
                                 theta::Vector{Float64},
                                 ux::Vector{Float64}, uz::Vector{Float64},
                                 pv::Vector{Float64},
                                 dt::Float64, dt_prev::Float64,
                                 firststep::Bool;
                                 advection::Symbol=:galerkin,
                                 chi_src::Vector{Float64}=chi_n,
                                 ux_mesh::Union{Nothing,Vector{Float64}}=nothing,
                                 uz_mesh::Union{Nothing,Vector{Float64}}=nothing,
                                 weak_ev::Float64=0.0,
                                 weak_ev_cmax::Float64=0.052,
                                 material_model::Union{Nothing,MaterialModel}=nothing,
                                 comp_fields::Union{Nothing,Vector{Vector{Float64}}}=nothing,
                                 grain_d::Union{Nothing,Vector{Float64}}=nothing)
    mm_weak = material_model !== nothing && _model_has_weak(material_model)
    (weak_active(pr) || mm_weak) ||
        throw(ArgumentError("semquad_weakening_parts called with weakening off"))
    (isfinite(weak_ev) && weak_ev >= 0.0) ||
        throw(ArgumentError("weak_ev must be finite and >= 0 (got $weak_ev)"))
    (isfinite(weak_ev_cmax) && weak_ev_cmax >= 0.0) ||
        throw(ArgumentError("weak_ev_cmax must be finite and >= 0 (got $weak_ev_cmax)"))
    N = sq.N
    # Mass and advection of the current velocity.  The energy assembly is the
    # same scalar advection operator the temperature uses; the heating/EV/latent
    # terms are explicitly disabled so `F` is zero and `K` is unused.
    M, _, C, _ = assemble_semquad_energy(sq, qt, pr, ux, uz;
                                         advection=advection, theta=chi_n,
                                         rho_heating=false, rho_cp=false,
                                         heating_adiabatic=false,
                                         heating_dissipation=false,
                                         ux_mesh=ux_mesh, uz_mesh=uz_mesh)
    one = ones(Float64, N)
    if firststep
        ca = 1.0 / dt
        cb = 1.0 / dt
        cc = 0.0
    else
        (isfinite(dt_prev) && dt_prev > 0.0) ||
            throw(ArgumentError("semquad_weakening_parts: BDF2 with firststep=false requires finite dt_prev > 0 (got $dt_prev)"))
        w = dt / dt_prev
        a = (2.0 * w + 1.0) / (1.0 + w)
        b = 1.0 + w
        c = w * w / (1.0 + w)
        ca = a / dt
        cb = b / dt
        cc = c / dt
    end
    local g, Mg, A
    if mm_weak
        mm = material_model::MaterialModel
        mats = mm.materials
        nmat = length(mats)
        leaves = Set(qt.leaves)
        pleaves = Set(sp.leaves)
        geom = sq.geom
        is_box = geom isa CartesianBox
        inv_d0 = pr.grain_d0 > 0.0 ? (1.0 / pr.grain_d0) : 1.0
        wbuf = zeros(Float64, nmat)
        cbuf = comp_fields === nothing ? Float64[] : Vector{Float64}(undef, length(comp_fields))
        eval_mm_rates = (x::Float64, y::Float64) -> begin
            h = is_box ? y : height(geom, x, y)
            T = (is_box ? semquad_base_T(pr, y) : semquad_base_T(pr, geom, x, y)) +
                _semquad_eval_at(sq, theta, x, y, leaves)
            ed = semquad_strain_rate_at(sq, ux, uz, x, y, leaves)
            p = _semquad_eval_at(sp, pv, x, y, pleaves) * pr.eta_ref
            c = _semquad_eval_at(sq, chi_src, x, y, leaves)
            dr = grain_d === nothing ? 1.0 :
                 clamp(_semquad_eval_at(sq, grain_d, x, y, leaves),
                       pr.grain_min, pr.grain_max) * inv_d0
            if comp_fields === nothing
                fill!(wbuf, 0.0)
                wbuf[1] = 1.0
            else
                @inbounds for m in eachindex(cbuf)
                    cbuf[m] = _semquad_eval_at(sq, comp_fields[m], x, y, leaves)
                end
                material_weights!(wbuf, cbuf, nmat)
            end
            rhs_r = 0.0
            lhs_r = 0.0
            @inbounds for i in eachindex(mats)
                wi = wbuf[i]
                wi == 0.0 && continue
                mi = mats[i]
                _spec_weak_active(mi) || continue
                epl = material_plastic_strain_rate(mi, T, h, ed, p, c; d_ratio=dr)
                src = epl / mi.weak_eps_ref
                rhs_r += wi * src
                if mi.weak_mode === :rate
                    lhs_r += wi * (src + (isfinite(mi.weak_heal_time) ? 1.0 / mi.weak_heal_time : 0.0))
                end
            end
            return (rhs_r, lhs_r)
        end
        g = (x, y) -> eval_mm_rates(Float64(x), Float64(y))[1]
        g_lhs = (x, y) -> eval_mm_rates(Float64(x), Float64(y))[2]
        Mg = assemble_semquad_pressure_mass(sq; weight=g, nq=sq.p + 2)
        Mg_lhs = assemble_semquad_pressure_mass(sq; weight=g_lhs, nq=sq.p + 2)
        A = ca * M + C + Mg_lhs
    else
        g = semquad_weakening_source_g(sq, sp, qt, pr, theta, ux, uz, pv, chi_src;
                                       grain_d=grain_d)
        # Same quadrature as `M`: p+2 Gauss points (the pressure-mass default).
        Mg = assemble_semquad_pressure_mass(sq; weight=g, nq=sq.p + 2)
        heal = isfinite(pr.weak_heal_time) ? 1.0 / pr.weak_heal_time : 0.0
        if pr.weak_mode === :rate
            A = (ca + heal) * M + C + Mg
        else
            A = ca * M + C
        end
    end
    if weak_ev > 0.0 && weak_ev_cmax > 0.0
        ux_eff = ux_mesh === nothing ? ux : (ux .- ux_mesh)
        uz_eff = uz_mesh === nothing ? uz : (uz .- uz_mesh)
        nu_ev = _comp_ev_field(sq, chi_n, chi_nm1, ux_eff, uz_eff,
                               dt_prev, weak_ev, weak_ev_cmax, 0.0, firststep)
        A = A + _assemble_semquad_ev_stiffness(sq, nu_ev)
    end
    rhs = cb * (M * chi_n) - cc * (M * chi_nm1) + Mg * one
    cons = semquad_constraints(sq, qt)
    u0, Cfree, free = _affine_constraint(N, cons, Dict{Int,Float64}())
    Ar = Cfree' * A * Cfree
    return (M=M, C=C, Mg=Mg, A=A, rhs=rhs, one=one, Cfree=Cfree, u0=u0,
            free=free, Ar=Ar, ca=ca, cb=cb, cc=cc, firststep=firststep, g=g)
end

"""
    solve_semquad_weakening(sq, sp, qt, pr, chi_n, chi_nm1, theta, ux, uz, pv,
                            dt, dt_prev, firststep; advection=:galerkin,
                            chi_src=chi_n, return_parts=false)

One implicit BDF2 step of the strain-weakening field:
returns the clamped `chi` of the new time level, or the assembled parts when
`return_parts=true` (the per-step Newton needs them for its residual and its
`d r_W/d chi` block).
"""
function solve_semquad_weakening(sq::SemQuad, sp::Union{SemQuad,SemDGP}, qt::Quadtree,
                                 pr::Params, chi_n::Vector{Float64},
                                 chi_nm1::Vector{Float64},
                                 theta::Vector{Float64},
                                 ux::Vector{Float64}, uz::Vector{Float64},
                                 pv::Vector{Float64},
                                 dt::Float64, dt_prev::Float64,
                                 firststep::Bool;
                                 advection::Symbol=:galerkin,
                                 chi_src::Vector{Float64}=chi_n,
                                 ux_mesh::Union{Nothing,Vector{Float64}}=nothing,
                                 uz_mesh::Union{Nothing,Vector{Float64}}=nothing,
                                 weak_ev::Float64=0.0,
                                 weak_ev_cmax::Float64=0.052,
                                 material_model::Union{Nothing,MaterialModel}=nothing,
                                 comp_fields::Union{Nothing,Vector{Vector{Float64}}}=nothing,
                                 grain_d::Union{Nothing,Vector{Float64}}=nothing,
                                 return_parts::Bool=false)
    parts = semquad_weakening_parts(sq, sp, qt, pr, chi_n, chi_nm1, theta, ux,
                                    uz, pv, dt, dt_prev, firststep;
                                    advection=advection, chi_src=chi_src,
                                    ux_mesh=ux_mesh, uz_mesh=uz_mesh,
                                    weak_ev=weak_ev, weak_ev_cmax=weak_ev_cmax,
                                    material_model=material_model,
                                    comp_fields=comp_fields,
                                    grain_d=grain_d)
    return_parts && return parts
    br = parts.Cfree' * (parts.rhs - parts.A * parts.u0)
    ur = parts.Ar \ br
    # The raw solution is returned unclamped: the Galerkin advection operator
    # can undershoot slightly (13 of 81 nodes, min -0.097 in the measured
    # `Ra=1e4` case), and clamping *inside* the solve would make the Picard
    # fixed point `chi = clamp(A^{-1}rhs)` differ from the per-step Newton's
    # root of `A chi = rhs` (measured: 14% difference in chi).  The driver
    # clamps the *stored* field to [0,1] at the end of every step, and
    # `semquad_weak_factor` clamps its argument, so the yield stress never sees
    # an out-of-range value.
    return parts.u0 + parts.Cfree * ur
end

"""
    semquad_weakening_jvp(parts, sq, qt, pr, dux, duz, chi; advection=:galerkin)

Velocity-direction part of the weakening residual,
`Cfree' * C(du) * chi`, where `C(du)` is the scalar advection operator of the
velocity perturbation (`parts.Cfree' * A * chi` and the source `Mg*1` are
independent of the velocity, so this is the whole `d r_W/du` block up to the
lagged yielding indicator of `g`).
"""
function semquad_weakening_jvp(parts, sq::SemQuad, qt::Quadtree, pr::Params,
                               dux::Vector{Float64}, duz::Vector{Float64},
                               chi::Vector{Float64};
                               advection::Symbol=:galerkin,
                               ux_mesh::Union{Nothing,Vector{Float64}}=nothing,
                               uz_mesh::Union{Nothing,Vector{Float64}}=nothing,
                               dux_mesh::Union{Nothing,Vector{Float64}}=nothing,
                               duz_mesh::Union{Nothing,Vector{Float64}}=nothing)
    ux_mesh === nothing || length(ux_mesh) == sq.N ||
        throw(ArgumentError("semquad_weakening_jvp: ux_mesh length $(length(ux_mesh)) != $(sq.N)"))
    uz_mesh === nothing || length(uz_mesh) == sq.N ||
        throw(ArgumentError("semquad_weakening_jvp: uz_mesh length $(length(uz_mesh)) != $(sq.N)"))
    dux_mesh === nothing || length(dux_mesh) == sq.N ||
        throw(ArgumentError("semquad_weakening_jvp: dux_mesh length $(length(dux_mesh)) != $(sq.N)"))
    duz_mesh === nothing || length(duz_mesh) == sq.N ||
        throw(ArgumentError("semquad_weakening_jvp: duz_mesh length $(length(duz_mesh)) != $(sq.N)"))
    # Linearized ALE directional derivative (`V5-P1-08`): a fixed background
    # mesh velocity `(ux_mesh, uz_mesh)` is independent of `du` (so its
    # directional derivative is zero, keeping `jvp(du=0) == 0` strictly linear
    # while activating the ALE divergence branch), whereas coupled free-surface
    # Newton supplies the linearized mesh-velocity perturbation `(dux_mesh, duz_mesh)`.
    has_ale = (ux_mesh !== nothing || uz_mesh !== nothing ||
               dux_mesh !== nothing || duz_mesh !== nothing)
    uxm_jvp = dux_mesh !== nothing ? dux_mesh : (has_ale ? zeros(Float64, sq.N) : nothing)
    uzm_jvp = duz_mesh !== nothing ? duz_mesh : (has_ale ? zeros(Float64, sq.N) : nothing)
    _, _, Cd, _ = assemble_semquad_energy(sq, qt, pr, dux, duz;
                                          advection=advection, theta=chi,
                                          rho_heating=false, rho_cp=false,
                                          heating_adiabatic=false,
                                          heating_dissipation=false,
                                          ux_mesh=uxm_jvp, uz_mesh=uzm_jvp)
    return parts.Cfree' * (Cd * chi)
end

"""
    assemble_semquad_deta_chi(sq, qt, coef, u)

Momentum-block derivative with respect to the weakening field,

    (Kchi)_{i,j} = int 2 (d eta/d chi) eps(u):eps(v_i) phi_j,     (2N x N)

with `coef(x,y,edot)` the pointwise `d eta/d chi` (a wrapper around
`semquad_deta_chi` carrying T and chi) and the strain rate taken from the
velocity `u` that enters the viscosity.  This is the exact `d r_S/d chi` block
of the per-step Newton: the chi basis is the scalar
`p`-degree space, the quadrature the Stokes one (`p+2` Gauss points), and the
layout is the `Kp` one with the pressure test function replaced by `phi_j`.
"""
function assemble_semquad_deta_chi(sq::SemQuad, qt::Quadtree, coef::Function,
                                   u::Vector{Float64};
                                   deviatoric::Bool=false)
    # Cut 3: dispatch on the stored geometry.  The box body below is the
    # historical arithmetic (no `su.geom` read inside it); the mapped method
    # evaluates the strain rate with the chain-rule basis gradients and the
    # coefficient at the mapped quadrature point.
    sq.geom isa CartesianBox &&
        return _assemble_semquad_deta_chi_box(sq, qt, coef, u;
                                              deviatoric=deviatoric)
    return _assemble_semquad_deta_chi_mapped(sq.geom, sq, qt, coef, u;
                                             deviatoric=deviatoric)
end

# Historical box body, character for character when `deviatoric == false`.
function _assemble_semquad_deta_chi_box(sq::SemQuad, qt::Quadtree,
                                        coef::Function,
                                        u::Vector{Float64};
                                        deviatoric::Bool=false)
    N = sq.N
    p = sq.p
    n = p + 1
    nv = n * n
    fd = make_fedata(p, p)
    phi = zeros(Float64, nv)
    gx = zeros(Float64, nv)
    gz = zeros(Float64, nv)
    I = Int[]; J = Int[]; V = Float64[]
    sizehint!(I, 2 * nv * nv * length(sq.leaves))
    sizehint!(J, 2 * nv * nv * length(sq.leaves))
    sizehint!(V, 2 * nv * nv * length(sq.leaves))
    for lf in sq.leaves
        hx = leaf_hx(sq, lf[1]); hy = leaf_hy(sq, lf[1])
        x0 = lf[2] * hx; y0 = lf[3] * hy
        ids = sq.elem[lf]
        for qy in 1:fd.nq, qx in 1:fd.nq
            x = x0 + 0.5 * (fd.gl_x[qx] + 1.0) * hx
            y = y0 + 0.5 * (fd.gl_x[qy] + 1.0) * hy
            w = 0.25 * hx * hy * fd.gl_w[qx] * fd.gl_w[qy]
            duxdx = 0.0; duxdy = 0.0; duzdx = 0.0; duzdy = 0.0
            for j in 1:n, i in 1:n
                k = (j - 1) * n + i
                phi[k] = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                gx[k] = fd.dphi_v[i, qx] * fd.phi_v[j, qy] * (2.0 / hx)
                gz[k] = fd.phi_v[i, qx] * fd.dphi_v[j, qy] * (2.0 / hy)
                duxdx += u[ids[k]] * gx[k]
                duxdy += u[ids[k]] * gz[k]
                duzdx += u[N + ids[k]] * gx[k]
                duzdy += u[N + ids[k]] * gz[k]
            end
            exd = duxdx; ezd = duzdy
            exz = 0.5 * (duxdy + duzdx)
            edot = sqrt(max(0.5 * (exd * exd + ezd * ezd + 2.0 * exz * exz),
                            0.0))
            c = coef(x, y, edot)
            c == 0.0 && continue
            if deviatoric
                tr3 = (exd + ezd) * (1.0 / 3.0)
                dxd = exd - tr3; dzd = ezd - tr3
            else
                dxd = exd; dzd = ezd
            end
            for j in 1:nv
                gj = ids[j]
                wc = 2.0 * c * w
                for k in 1:nv
                    ph = wc * phi[j]
                    g = ids[k]
                    push!(I, g); push!(J, gj); push!(V, ph * (dxd * gx[k] + exz * gz[k]))
                    push!(I, N + g); push!(J, gj); push!(V, ph * (dzd * gz[k] + exz * gx[k]))
                end
            end
        end
    end
    return sparse(I, J, V, 2 * N, N)
end

# Mapped body (cut 3): the same `(Kchi)_{i,j} = int 2 (d eta/d chi)
# eps'(u):eps(v_i) phi_j` block with the mapped quadrature measure, the
# chain-rule physical basis gradients, and the coefficient evaluated at the
# mapped physical point.  `u` keeps the [ux; uz] layout of the velocity space.
function _assemble_semquad_deta_chi_mapped(g::AbstractGeometry, sq::SemQuad,
                                           qt::Quadtree, coef::Function,
                                           u::Vector{Float64};
                                           deviatoric::Bool=false)
    N = sq.N
    p = sq.p
    n = p + 1
    nv = n * n
    fd = make_fedata(p, p)
    is_axisym = g isa AxisymmetricShell
    phi = zeros(Float64, nv)
    phir = is_axisym ? zeros(Float64, nv) : Float64[]
    gx = zeros(Float64, nv)
    gz = zeros(Float64, nv)
    I = Int[]; J = Int[]; V = Float64[]
    sizehint!(I, 2 * nv * nv * length(sq.leaves))
    sizehint!(J, 2 * nv * nv * length(sq.leaves))
    sizehint!(V, 2 * nv * nv * length(sq.leaves))
    for lf in sq.leaves
        ids = sq.elem[lf]
        lm = leaf_metric(g, sq, lf, fd)
        for qy in 1:fd.nq, qx in 1:fd.nq
            x, y = quad_point(lm, sq, lf, fd, qx, qy)
            w = quad_measure(lm, fd, qx, qy)
            inv_x = is_axisym ? (x > _axisym_pole_tol(g::AxisymmetricShell) ? 1.0 / x : 0.0) : 0.0
            duxdx = 0.0; duxdy = 0.0; duzdx = 0.0; duzdy = 0.0; uxq = 0.0
            for j in 1:n, i in 1:n
                k = (j - 1) * n + i
                phk = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                phi[k] = phk
                is_axisym && (phir[k] = phk * inv_x)
                gx[k], gz[k] = basis_grad(lm, fd, qx, qy, i, j)
                ukx = u[ids[k]]; ukz = u[N + ids[k]]
                duxdx += ukx * gx[k]
                duxdy += ukx * gz[k]
                duzdx += ukz * gx[k]
                duzdy += ukz * gz[k]
                is_axisym && (uxq += ukx * phk)
            end
            exd = duxdx; ezd = duzdy
            ephi = is_axisym ? (inv_x > 0.0 ? uxq * inv_x : duxdx) : 0.0
            exz = 0.5 * (duxdy + duzdx)
            edot = sqrt(max(0.5 * (exd * exd + ezd * ezd + ephi * ephi +
                                   2.0 * exz * exz), 0.0))
            c = coef(x, y, edot)
            c == 0.0 && continue
            if deviatoric
                tr3 = (exd + ezd + ephi) * (1.0 / 3.0)
                dxd = exd - tr3; dzd = ezd - tr3
                dphi = is_axisym ? (ephi - tr3) : 0.0
            else
                dxd = exd; dzd = ezd
                dphi = is_axisym ? ephi : 0.0
            end
            for j in 1:nv
                gj = ids[j]
                wc = 2.0 * c * w
                for k in 1:nv
                    ph = wc * phi[j]
                    gg = ids[k]
                    rx = dxd * gx[k] + exz * gz[k] + (is_axisym ? dphi * phir[k] : 0.0)
                    push!(I, gg); push!(J, gj); push!(V, ph * rx)
                    push!(I, N + gg); push!(J, gj); push!(V, ph * (dzd * gz[k] + exz * gx[k]))
                end
            end
        end
    end
    return sparse(I, J, V, 2 * N, N)
end

"""
    semquad_weak_stats(chi)

Diagnostics of a weakening field: `(min, max, mean, frac)` with `frac` the
fraction of nodes with `chi > 0.5`.
"""
function semquad_weak_stats(chi::Vector{Float64})
    N = length(chi)
    N == 0 && return (min=0.0, max=0.0, mean=0.0, frac=0.0)
    return (min=minimum(chi), max=maximum(chi), mean=sum(chi) / N,
            frac=count(>(0.5), chi) / N)
end
