# ---------------------------------------------------------------------------
# Particle-borne history evolution (Stage V2): plastic strain & Maxwell stress
# ---------------------------------------------------------------------------

# Zero-allocation physical velocity gradient `(dux_dx, dux_dy, duz_dx, duz_dy)`
# at reference point `(xi, eta)` of leaf `lf`.
@inline function _eval_vel_grad_at_ref!(Lb::Vector{Float64}, dLb::Vector{Float64},
                                        Lc::Vector{Float64}, dLc::Vector{Float64},
                                        rule::GLLRule, g::CartesianBox,
                                        sq::SemQuad, ux::Vector{Float64},
                                        uz::Vector{Float64}, lf::NTuple{3,Int},
                                        xi::Float64, eta::Float64)
    n = sq.p + 1
    lagrange_eval!(Lb, dLb, rule, xi)
    lagrange_eval!(Lc, dLc, rule, eta)
    ids = sq.elem[lf]
    dux_dxi = 0.0; dux_deta = 0.0; duz_dxi = 0.0; duz_deta = 0.0
    @inbounds for j in 1:n
        lcj = Lc[j]; dlcj = dLc[j]
        row = (j - 1) * n
        for i in 1:n
            lbi = Lb[i]; dlbi = dLb[i]
            gid = ids[row + i]
            vx = ux[gid]; vz = uz[gid]
            b_xi = dlbi * lcj
            b_eta = lbi * dlcj
            dux_dxi += vx * b_xi
            dux_deta += vx * b_eta
            duz_dxi += vz * b_xi
            duz_deta += vz * b_eta
        end
    end
    fx = 2.0 / leaf_hx(sq, lf[1])
    fy = 2.0 / leaf_hy(sq, lf[1])
    return (dux_dxi * fx, dux_deta * fy, duz_dxi * fx, duz_deta * fy)
end

@inline function _eval_vel_grad_at_ref!(Lb::Vector{Float64}, dLb::Vector{Float64},
                                        Lc::Vector{Float64}, dLc::Vector{Float64},
                                        rule::GLLRule, g::AbstractGeometry,
                                        sq::SemQuad, ux::Vector{Float64},
                                        uz::Vector{Float64}, lf::NTuple{3,Int},
                                        xi::Float64, eta::Float64)
    n = sq.p + 1
    lagrange_eval!(Lb, dLb, rule, xi)
    lagrange_eval!(Lc, dLc, rule, eta)
    ids = sq.elem[lf]
    dux_dxi = 0.0; dux_deta = 0.0; duz_dxi = 0.0; duz_deta = 0.0
    @inbounds for j in 1:n
        lcj = Lc[j]; dlcj = dLc[j]
        row = (j - 1) * n
        for i in 1:n
            lbi = Lb[i]; dlbi = dLb[i]
            gid = ids[row + i]
            vx = ux[gid]; vz = uz[gid]
            b_xi = dlbi * lcj
            b_eta = lbi * dlcj
            dux_dxi += vx * b_xi
            dux_deta += vx * b_eta
            duz_dxi += vz * b_xi
            duz_deta += vz * b_eta
        end
    end
    invJ = jacobian_inverse(g, sq, lf, xi, eta)
    return (invJ[1] * dux_dxi + invJ[2] * dux_deta,
            invJ[3] * dux_dxi + invJ[4] * dux_deta,
            invJ[1] * duz_dxi + invJ[2] * duz_deta,
            invJ[3] * duz_dxi + invJ[4] * duz_deta)
end

@inline _eval_particle_scalar(f::Real, ::Float64, ::Float64, ::Int) = Float64(f)
@inline _eval_particle_scalar(v::AbstractVector{Float64}, ::Float64, ::Float64, k::Int) = @inbounds v[k]
@inline _eval_particle_scalar(f::Function, x::Float64, y::Float64, ::Int) = Float64(f(x, y))

"""
    advance_tracer_stress!(swarm, sq, ux, uz, dt, eta_eval, G_eval;
                           corotation=:exact, leaves=nothing) -> TracerSwarm

Advance particle-borne deviatoric Maxwell stress `(swarm.txx, swarm.tyy,
swarm.txy)` over one step `dt` by sampling the local physical strain rate and
spin at each particle's location, applying objective Jaumann co-rotation
(`:exact` matrix exponential by default, or `:linear`), and relaxing via
[`maxwell_stress_step`](@ref) with material viscosity `eta_eval` and shear
modulus `G_eval` (each may be a scalar `Real`, a per-particle vector of length
`length(swarm)`, or a closure `(x, y) -> Float64`).

Particles where `G <= 0` are purely viscous and have their elastic stress
reset to zero.  Advecting particles with [`advect_tracers!`](@ref) transports
this stress history with zero Eulerian numerical diffusion.
"""
function advance_tracer_stress!(swarm::TracerSwarm, sq::SemQuad,
                                ux::Vector{Float64}, uz::Vector{Float64},
                                dt::Float64, eta_eval, G_eval;
                                corotation::Symbol=:exact,
                                tau_y_eval=nothing,
                                eta_damper=0.0,
                                leaves::Union{Nothing,Set{NTuple{3,Int}}}=nothing,
                                nthreads::Int=1)
    (swarm.txx !== nothing && swarm.tyy !== nothing && swarm.txy !== nothing) ||
        throw(ArgumentError("advance_tracer_stress!: swarm has no stress history " *
                            "(initialise with init_tracers(...; track_stress=true))"))
    np = length(swarm.x)
    (length(swarm.y) == np && length(swarm.leaf) == np &&
     length(swarm.txx) == np && length(swarm.tyy) == np && length(swarm.txy) == np) ||
        throw(ArgumentError("advance_tracer_stress!: swarm field lengths must match length(swarm) ($np)"))
    corotation in (:linear, :exact) ||
        throw(ArgumentError("corotation must be :linear or :exact, got :$corotation"))
    (isfinite(dt) && dt >= 0.0) ||
        throw(ArgumentError("dt must be finite and >= 0, got $dt"))
    length(ux) == sq.N && length(uz) == sq.N ||
        throw(ArgumentError("velocity length must match sq.N ($(sq.N))"))
    if eta_eval isa AbstractVector
        (firstindex(eta_eval) == 1 && length(eta_eval) == np) ||
            throw(ArgumentError("advance_tracer_stress!: eta_eval length ($(length(eta_eval))) must match length(swarm) ($np)"))
    end
    if G_eval isa AbstractVector
        (firstindex(G_eval) == 1 && length(G_eval) == np) ||
            throw(ArgumentError("advance_tracer_stress!: G_eval length ($(length(G_eval))) must match length(swarm) ($np)"))
    end
    if tau_y_eval isa AbstractVector
        (firstindex(tau_y_eval) == 1 && length(tau_y_eval) == np) ||
            throw(ArgumentError("advance_tracer_stress!: tau_y_eval length ($(length(tau_y_eval))) must match length(swarm) ($np)"))
    end
    if eta_damper isa AbstractVector
        (firstindex(eta_damper) == 1 && length(eta_damper) == np) ||
            throw(ArgumentError("advance_tracer_stress!: eta_damper length ($(length(eta_damper))) must match length(swarm) ($np)"))
    end
    dt == 0.0 && return swarm
    lset = leaves === nothing ? Set(sq.leaves) : leaves
    return _advance_tracer_stress_typed!(swarm, sq.geom, sq, ux, uz, dt,
                                         eta_eval, G_eval, corotation === :exact,
                                         tau_y_eval, eta_damper, lset, nthreads)
end

function _advance_tracer_stress_typed!(swarm::TracerSwarm, g::G, sq::SemQuad,
                                       ux::Vector{Float64}, uz::Vector{Float64},
                                       dt::Float64, eta_eval, G_eval,
                                       use_exact::Bool,
                                       tau_y_eval, eta_damper,
                                       leaves::Set{NTuple{3,Int}},
                                       nthreads::Int=1) where {G<:AbstractGeometry}
    np = length(swarm.x)
    n = sq.p + 1
    rule = gll_rule_cached(sq.p)
    px = swarm.x; py = swarm.y; pleaf = swarm.leaf
    txx = swarm.txx::Vector{Float64}
    tyy = swarm.tyy::Vector{Float64}
    txy = swarm.txy::Vector{Float64}
    _par_for_chunks!(np, nthreads) do _, rng
        Lb = Vector{Float64}(undef, n)
        dLb = Vector{Float64}(undef, n)
        Lc = Vector{Float64}(undef, n)
        dLc = Vector{Float64}(undef, n)
        @inbounds for k in rng
            xk = px[k]; yk = py[k]
            Gk = _eval_particle_scalar(G_eval, xk, yk, k)
            if Gk <= 0.0
                txx[k] = 0.0; tyy[k] = 0.0; txy[k] = 0.0
                continue
            end
            lf, xi, eta = _locate_particle_ref(g, sq, leaves, pleaf[k], xk, yk)
            pleaf[k] = lf
            dux_dx, dux_dy, duz_dx, duz_dy = _eval_vel_grad_at_ref!(
                Lb, dLb, Lc, dLc, rule, g, sq, ux, uz, lf, xi, eta)
            exx = dux_dx
            ezz = duz_dy
            exz = 0.5 * (dux_dy + duz_dx)
            tr = if g isa AxisymmetricShell
                ids = sq.elem[lf]
                uxk = 0.0
                for j in 1:n
                    lcj = Lc[j]
                    row = (j - 1) * n
                    for i in 1:n
                        uxk += ux[ids[row + i]] * Lb[i] * lcj
                    end
                end
                ephi = _axisym_ephi(g, xk, uxk, exx)
                exx + ezz + ephi
            else
                exx + ezz
            end
            wxy = 0.5 * (dux_dy - duz_dx)
            etak = _eval_particle_scalar(eta_eval, xk, yk, k)
            rxx, ryy, rxy = use_exact ?
                maxwell_stress_corotate_exact(txx[k], tyy[k], txy[k], wxy, dt) :
                maxwell_stress_corotate(txx[k], tyy[k], txy[k], wxy, dt)
            if tau_y_eval === nothing
                txx[k] = maxwell_stress_step(rxx, exx - tr / 3.0, dt, etak, Gk)
                tyy[k] = maxwell_stress_step(ryy, ezz - tr / 3.0, dt, etak, Gk)
                txy[k] = maxwell_stress_step(rxy, exz, dt, etak, Gk)
            else
                tyk = _eval_particle_scalar(tau_y_eval, xk, yk, k)
                edk = _eval_particle_scalar(eta_damper, xk, yk, k)
                rm = vep_return_map(exx - tr / 3.0, ezz - tr / 3.0, exz,
                                    rxx, ryy, rxy, etak, Gk, dt, tyk;
                                    eta_damper=edk)
                txx[k] = rm.tau_xx
                tyy[k] = rm.tau_yy
                txy[k] = rm.tau_xy
            end
        end
    end
    return swarm
end

"""
    advance_tracer_plastic_strain!(swarm, sq, sp, ux, uz, pv, theta, pr, dt;
                                   material_model=nothing, leaves=nothing)
        -> TracerSwarm

Advance particle-borne accumulated plastic strain weakening `swarm.chi in [0, 1]`
over one time step `dt` using an unconditionally stable backward-Euler ODE step
at each particle's position:

- When `material_model === nothing`, evaluates [`semquad_plastic_strain_rate`](@ref)
  with `pr` (leaving `swarm.chi` unchanged if `weak_active(pr)` is false).
- When `material_model::MaterialModel` is supplied, evaluates each lithology's
  independent [`material_plastic_strain_rate`](@ref) using the particle's own
  un-diffused compositional vector `swarm.C[:, k]` and volume-fraction-averages
  the weakening production and healing rates.
"""
function advance_tracer_plastic_strain!(swarm::TracerSwarm, sq::SemQuad,
                                        sp::Union{SemQuad,SemDGP}, ux::Vector{Float64},
                                        uz::Vector{Float64}, pv::Vector{Float64},
                                        theta::Vector{Float64}, pr::Params,
                                        dt::Float64;
                                        material_model::Union{Nothing,MaterialModel}=nothing,
                                        leaves::Union{Nothing,Set{NTuple{3,Int}}}=nothing,
                                        nthreads::Int=1)
    swarm.chi !== nothing ||
        throw(ArgumentError("advance_tracer_plastic_strain!: swarm has no chi history " *
                            "(initialise with init_tracers(...; track_chi=true))"))
    (isfinite(dt) && dt >= 0.0) ||
        throw(ArgumentError("dt must be finite and >= 0, got $dt"))
    length(ux) == sq.N && length(uz) == sq.N && length(theta) == sq.N ||
        throw(ArgumentError("velocity and theta lengths must match sq.N ($(sq.N))"))
    length(pv) == sp.N ||
        throw(ArgumentError("pressure length ($(length(pv))) must match sp.N ($(sp.N))"))
    dt == 0.0 && return swarm
    if material_model === nothing && !weak_active(pr)
        return swarm
    end
    if material_model !== nothing && !_model_has_weak(material_model)
        return swarm
    end
    lset = leaves === nothing ? Set(sq.leaves) : leaves
    return _advance_tracer_chi_typed!(swarm, sq.geom, sq, sp, ux, uz, pv, theta,
                                      pr, dt, material_model, lset, nthreads)
end

function _advance_tracer_chi_typed!(swarm::TracerSwarm, g::G, sq::SemQuad,
                                    sp::SP, ux::Vector{Float64},
                                    uz::Vector{Float64}, pv::Vector{Float64},
                                    theta::Vector{Float64}, pr::Params,
                                    dt::Float64,
                                    material_model::Union{Nothing,MaterialModel},
                                    leaves::Set{NTuple{3,Int}},
                                    nthreads::Int=1) where {G<:AbstractGeometry,SP<:Union{SemQuad,SemDGP}}
    np = length(swarm.x)
    n = sq.p + 1
    rule = gll_rule_cached(sq.p)
    is_dgp = sp isa SemDGP
    px = swarm.x; py = swarm.y; pleaf = swarm.leaf
    pchi = swarm.chi::Vector{Float64}
    _par_for_chunks!(np, nthreads) do _, rng
        Lb = Vector{Float64}(undef, n)
        dLb = Vector{Float64}(undef, n)
        Lc = Vector{Float64}(undef, n)
        dLc = Vector{Float64}(undef, n)
        w_u = SemQuadEvalWork(n)
        w_p = is_dgp ? nothing : SemQuadEvalWork(sp.p + 1)
        dgp_vals = is_dgp ? Vector{Float64}(undef, (sp::SemDGP).nloc) : Float64[]
        w_mat = material_model === nothing ? Float64[] :
                Vector{Float64}(undef, length(material_model.materials))
        @inbounds for k in rng
            xk = px[k]; yk = py[k]
            lf, xi, eta = _locate_particle_ref(g, sq, leaves, pleaf[k], xk, yk)
            pleaf[k] = lf
            dux_dx, dux_dy, duz_dx, duz_dy = _eval_vel_grad_at_ref!(
                Lb, dLb, Lc, dLc, rule, g, sq, ux, uz, lf, xi, eta)
            exx = dux_dx
            ezz = duz_dy
            exz = 0.5 * (dux_dy + duz_dx)
            if g isa AxisymmetricShell
                uxk = _semquad_eval_ref!(w_u, sq, ux, xi, eta, lf)
                ephi = _axisym_ephi(g, xk, uxk, dux_dx)
                edot = sqrt(0.5 * (exx * exx + ezz * ezz + ephi * ephi + 2.0 * exz * exz))
            else
                edot = sqrt(0.5 * (exx * exx + ezz * ezz + 2.0 * exz * exz))
            end
            thk = _semquad_eval_ref!(w_u, sq, theta, xi, eta, lf)
            pk = (is_dgp ?
                  _dgp_eval_leaf(sp::SemDGP, pv, (sp::SemDGP).leaf_index[lf], xk, yk, dgp_vals) :
                  _semquad_eval_ref!(w_p::SemQuadEvalWork, sp::SemQuad, pv, xi, eta, lf)) *
                 pr.eta_ref
            Tk = (g isa CartesianBox ? semquad_base_T(pr, yk) : semquad_base_T(pr, g, xk, yk)) + thk
            hk = g isa CartesianBox ? yk : height(g, xk, yk)
            chik = pchi[k]
            P_lin = 0.0
            P_rate = 0.0
            H_rate = 0.0
            if material_model === nothing
                eps_pl = semquad_plastic_strain_rate(Tk, hk, edot, pk, chik, pr)
                src = eps_pl / pr.weak_eps_ref
                if pr.weak_mode === :linear
                    P_lin = src
                else
                    P_rate = src
                    isfinite(pr.weak_heal_time) && (H_rate = 1.0 / pr.weak_heal_time)
                end
            else
                mats = material_model.materials
                material_weights!(w_mat, @view(swarm.C[:, k]), length(mats))
                for i in eachindex(mats)
                    wi = w_mat[i]
                    wi == 0.0 && continue
                    mi = mats[i]
                    _spec_weak_active(mi) || continue
                    eps_pl = material_plastic_strain_rate(mi, Tk, hk, edot, pk, chik)
                    src = eps_pl / mi.weak_eps_ref
                    if mi.weak_mode === :linear
                        P_lin += wi * src
                    else
                        P_rate += wi * src
                        isfinite(mi.weak_heal_time) && (H_rate += wi / mi.weak_heal_time)
                    end
                end
            end
            chi_new = (chik + dt * (P_lin + P_rate)) / (1.0 + dt * (P_rate + H_rate))
            pchi[k] = clamp(chi_new, 0.0, 1.0)
        end
    end
    return swarm
end
