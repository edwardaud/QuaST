# Stage X3 (Campaign V4): Transient two-phase Darcy-Stokes configuration,
# conservative porosity & equilibrium volatile (X_H2O) transport, and the exact
# Barcilon & Richter (1986) / Dannberg & Heister (2016) 1-D solitary porosity
# wave benchmark.
#
# Governing conservation equations (Boussinesq two-phase, Dannberg & Heister 2016):
#   1. Porosity (solid-frame conservative form, zero u_f blowup as phi -> 0):
#        d(phi)/dt + div(phi * (u_s - u_mesh)) = -p_c / xi(phi) + Gamma
#                                                + div((kappa_phi + nu_EV) grad(phi))
#      Since div(phi*u_s) = u_s.grad(phi) + phi*div(u_s) and div(u_s) = -p_c/xi,
#      this is algebraically identical to d(phi)/dt + u_s.grad(phi) = -(1-phi)p_c/xi + Gamma
#      while conserving total porosity mass int(phi dV) to machine precision on
#      closed/periodic domains when Gamma == 0 (because Row 3 enforces int(p_c/xi) = 0).
#   2. Equilibrium volatile (X_H2O) transport with partition coefficient D = X_s / X_f > 0:
#        u_eff_X = (phi * u_f + (1 - phi) * D * u_s) / (phi + (1 - phi) * D)
#        dX/dt + div(X * (u_eff_X - u_mesh)) = div((kappa_X + nu_EV) grad(X))
#   3. Solitary wave exact profile (Barcilon & Richter 1986; n = 3, m = 0):
#        c / w_0 = 2*A + 1,  zeta = (y - y0 - c*t) / delta_c,  f = phi / phi_0 in (1, A],
#        |zeta(f)| = sqrt((2A + 1)/2) * [2*sqrt(A - f) + (2/sqrt(A - 1))*atanh(sqrt((A - f)/(A - 1)))].

"""
    TwoPhaseModel(; mode=:coupled, k0=1.0, n_perm=3.0, eta_f=1.0, eta_s=1.0,
                    xi_fun=nothing, phi_min=0.0, phi_max=0.5,
                    drho_melt=0.0, alpha_melt=0.0,
                    porosity_scheme=:cn, porosity_ev=0.25,
                    porosity_ev_cmax=0.052, porosity_kappa=0.0,
                    porosity_clamp=(0.0, 0.5), porosity_advection=:conservative,
                    melt_heat_advection=true,
                    volatile_D=0.01, volatile_ev=0.5, volatile_kappa=0.0,
                    pc_dirichlet_walls=Symbol[], pf_dirichlet_walls=Symbol[],
                    gamma_fun=nothing, substeps=1)

Configuration for transient coupled two-phase Darcy-Stokes magma migration
inside [`run_semquad_simulation`](@ref) (McKenzie 1984; Dannberg & Heister 2016).

Fields:
- `mode`: `:coupled` (full 3x3 symmetric `(u_s, p_f, p_c)` Darcy-Stokes solve
  via [`solve_semquad_two_phase_stokes`](@ref), supporting both continuous and
  discontinuous `SemDGP` compaction pressure and `linear = :direct | :mg | :auto`)
  or `:split` (standard Stokes followed by [`solve_semquad_darcy_compaction`](@ref)).
- `k0`, `n_perm`, `eta_f`, `eta_s`, `xi_fun`, `phi_min`: permeability
  `K_D(phi) = k0 * phi^n_perm / eta_f` and compaction viscosity `xi(phi)`
  (defaults to `eta_s / max(phi, phi_min)` when `xi_fun === nothing`).
- `drho_melt`: dimensionless melt buoyancy forcing `(rho_s - rho_f) * g * D^3 / (eta0 * kappa)`
  (positive for buoyant melt rising along `-g_hat`).  In dynamic-pressure gauge,
  adds `+drho_melt * phi` upward to momentum and sets Darcy fluid buoyancy to
  `+drho_melt` upward.
- `alpha_melt`: melt viscosity weakening exponent `exp(-alpha_melt * phi)` (`>= 0`).
- `porosity_scheme`: `:cn` (Crank-Nicolson, default), `:bdf2`, or `:be`.
- `porosity_ev`, `porosity_ev_cmax`, `porosity_kappa`, `porosity_clamp`,
  `porosity_advection`: stabilization, diffusion, bounds, and weak advection
  form (`:conservative`, `:galerkin`, or `:skew`) for [`solve_semquad_porosity_step`](@ref).
- `melt_heat_advection`: when `true` (default), advects heat with the two-phase
  volume-averaged velocity `u_heat = (1 - phi) * u_s + phi * u_f`.
- `volatile_D`, `volatile_ev`, `volatile_kappa`: equilibrium melt/solid
  partition coefficient `D = X_s / X_f > 0` and stabilization for optional
  bulk volatile transport (`volatile0`).
- `pc_dirichlet_walls`: optional boundary walls where `p_c = 0` (requires at
  least one `:open` solid wall and `pressure = :continuous`).
- `pf_dirichlet_walls`: optional permeable melt-extraction walls where `p_f = 0`
  (well-posed even on closed solid domains; disjoint from `pc_dirichlet_walls`).
- `gamma_fun`: optional melt generation rate closure `(x, y) -> Float64` or
  `(x, y, t) -> Float64` (added to porosity conservation RHS).
- `substeps`: number of porosity/volatile substeps per outer driver step (`>= 1`).
"""
struct TwoPhaseModel
    mode::Symbol
    k0::Float64
    n_perm::Float64
    eta_f::Float64
    eta_s::Float64
    xi_fun::Union{Nothing,Function}
    phi_min::Float64
    phi_max::Float64
    drho_melt::Float64
    alpha_melt::Float64
    porosity_scheme::Symbol
    porosity_ev::Float64
    porosity_ev_cmax::Float64
    porosity_kappa::Float64
    porosity_clamp::Union{Nothing,Tuple{Float64,Float64}}
    porosity_advection::Symbol
    melt_heat_advection::Bool
    volatile_D::Float64
    volatile_ev::Float64
    volatile_kappa::Float64
    pc_dirichlet_walls::Vector{Symbol}
    gamma_fun::Union{Nothing,Function}
    substeps::Int
    pf_dirichlet_walls::Vector{Symbol}
end

# Legacy 23-argument positional constructor (pf_dirichlet_walls = Symbol[])
TwoPhaseModel(mode::Symbol, k0::Float64, n_perm::Float64, eta_f::Float64,
              eta_s::Float64, xi_fun::Union{Nothing,Function},
              phi_min::Float64, phi_max::Float64, drho_melt::Float64,
              alpha_melt::Float64, porosity_scheme::Symbol,
              porosity_ev::Float64, porosity_ev_cmax::Float64,
              porosity_kappa::Float64,
              porosity_clamp::Union{Nothing,Tuple{Float64,Float64}},
              porosity_advection::Symbol, melt_heat_advection::Bool,
              volatile_D::Float64, volatile_ev::Float64,
              volatile_kappa::Float64, pc_dirichlet_walls::Vector{Symbol},
              gamma_fun::Union{Nothing,Function}, substeps::Int) =
    TwoPhaseModel(mode, k0, n_perm, eta_f, eta_s, xi_fun, phi_min, phi_max,
                  drho_melt, alpha_melt, porosity_scheme, porosity_ev,
                  porosity_ev_cmax, porosity_kappa, porosity_clamp,
                  porosity_advection, melt_heat_advection, volatile_D,
                  volatile_ev, volatile_kappa, pc_dirichlet_walls,
                  gamma_fun, substeps, Symbol[])

function TwoPhaseModel(; mode::Symbol=:coupled,
                       k0::Real=1.0,
                       n_perm::Real=3.0,
                       eta_f::Real=1.0,
                       eta_s::Real=1.0,
                       xi_fun::Union{Nothing,Function}=nothing,
                       phi_min::Real=0.0,
                       phi_max::Real=0.5,
                       drho_melt::Real=0.0,
                       alpha_melt::Real=0.0,
                       porosity_scheme::Symbol=:cn,
                       porosity_ev::Real=0.25,
                       porosity_ev_cmax::Real=0.052,
                       porosity_kappa::Real=0.0,
                       porosity_clamp::Union{Nothing,Tuple{Real,Real}}=(0.0, Float64(phi_max)),
                       porosity_advection::Symbol=:conservative,
                       melt_heat_advection::Bool=true,
                       volatile_D::Real=0.01,
                       volatile_ev::Real=0.5,
                       volatile_kappa::Real=0.0,
                       pc_dirichlet_walls::AbstractVector{Symbol}=Symbol[],
                       pf_dirichlet_walls::AbstractVector{Symbol}=Symbol[],
                       gamma_fun::Union{Nothing,Function}=nothing,
                       substeps::Int=1)
    mode in (:coupled, :split) ||
        throw(ArgumentError("TwoPhaseModel: mode must be :coupled or :split, got :$mode"))
    k0f = Float64(k0); npf = Float64(n_perm)
    eff = Float64(eta_f); esf = Float64(eta_s)
    pmi = Float64(phi_min); pma = Float64(phi_max)
    drf = Float64(drho_melt); amf = Float64(alpha_melt)
    pev = Float64(porosity_ev); pcm = Float64(porosity_ev_cmax); pkp = Float64(porosity_kappa)
    vD = Float64(volatile_D); vev = Float64(volatile_ev); vkp = Float64(volatile_kappa)
    (isfinite(k0f) && k0f >= 0.0) || throw(ArgumentError("TwoPhaseModel: k0 must be finite and >= 0"))
    (isfinite(npf) && npf >= 1.0) || throw(ArgumentError("TwoPhaseModel: n_perm must be finite and >= 1"))
    (isfinite(eff) && eff > 0.0) || throw(ArgumentError("TwoPhaseModel: eta_f must be finite and > 0"))
    (isfinite(esf) && esf > 0.0) || throw(ArgumentError("TwoPhaseModel: eta_s must be finite and > 0"))
    (isfinite(pmi) && pmi >= 0.0) || throw(ArgumentError("TwoPhaseModel: phi_min must be finite and >= 0"))
    (isfinite(pma) && 0.0 < pma <= 1.0) || throw(ArgumentError("TwoPhaseModel: phi_max must be in (0, 1]"))
    isfinite(drf) || throw(ArgumentError("TwoPhaseModel: drho_melt must be finite"))
    (isfinite(amf) && amf >= 0.0) || throw(ArgumentError("TwoPhaseModel: alpha_melt must be finite and >= 0"))
    porosity_scheme in (:cn, :bdf2, :be) ||
        throw(ArgumentError("TwoPhaseModel: porosity_scheme must be :cn, :bdf2, or :be, got :$porosity_scheme"))
    (isfinite(pev) && pev >= 0.0 && isfinite(pcm) && pcm >= 0.0 && isfinite(pkp) && pkp >= 0.0) ||
        throw(ArgumentError("TwoPhaseModel: porosity_ev, porosity_ev_cmax, porosity_kappa must be finite and >= 0"))
    porosity_advection in (:conservative, :galerkin, :skew) ||
        throw(ArgumentError("TwoPhaseModel: porosity_advection must be :conservative, :galerkin, or :skew"))
    (isfinite(vD) && vD > 0.0) || throw(ArgumentError("TwoPhaseModel: volatile_D must be finite and > 0"))
    (isfinite(vev) && vev >= 0.0 && isfinite(vkp) && vkp >= 0.0) ||
        throw(ArgumentError("TwoPhaseModel: volatile_ev and volatile_kappa must be finite and >= 0"))
    substeps >= 1 || throw(ArgumentError("TwoPhaseModel: substeps must be >= 1"))
    pcw = Symbol[w for w in pc_dirichlet_walls]
    pfw = Symbol[w for w in pf_dirichlet_walls]
    if !isempty(pcw) && !isempty(pfw) && !isempty(intersect(pcw, pfw))
        throw(ArgumentError("TwoPhaseModel: pc_dirichlet_walls and pf_dirichlet_walls cannot overlap ($(intersect(pcw, pfw)))"))
    end
    pcl = porosity_clamp === nothing ? nothing :
          (Float64(porosity_clamp[1]), Float64(porosity_clamp[2]))
    if pcl !== nothing
        (isfinite(pcl[1]) && isfinite(pcl[2]) && pcl[1] <= pcl[2]) ||
            throw(ArgumentError("TwoPhaseModel: invalid porosity_clamp $(pcl)"))
    end
    return TwoPhaseModel(mode, k0f, npf, eff, esf, xi_fun, pmi, pma,
                         drf, amf, porosity_scheme, pev, pcm, pkp, pcl,
                         porosity_advection, melt_heat_advection,
                         vD, vev, vkp, pcw, gamma_fun, substeps, pfw)
end

function _two_phase_config_str(tp::TwoPhaseModel)
    cl_s = tp.porosity_clamp === nothing ? "none" :
           string(tp.porosity_clamp[1], ":", tp.porosity_clamp[2])
    s = string("mode=", tp.mode, ",k0=", tp.k0, ",n=", tp.n_perm,
               ",ef=", tp.eta_f, ",es=", tp.eta_s,
               ",xi=", tp.xi_fun === nothing ? "default" : "custom",
               ",pmin=", tp.phi_min, ",pmax=", tp.phi_max,
               ",drho=", tp.drho_melt, ",am=", tp.alpha_melt,
               ",sch=", tp.porosity_scheme, ",adv=", tp.porosity_advection,
               ",pev=", tp.porosity_ev, ",pkp=", tp.porosity_kappa,
               ",pcl=", cl_s, ",mha=", tp.melt_heat_advection,
               ",vD=", tp.volatile_D, ",vev=", tp.volatile_ev,
               ",vkp=", tp.volatile_kappa,
               ",gam=", tp.gamma_fun === nothing ? "none" : "custom",
               ",sub=", tp.substeps)
    isempty(tp.pc_dirichlet_walls) || (s *= ",pcw=" * join(tp.pc_dirichlet_walls, ";"))
    isempty(tp.pf_dirichlet_walls) || (s *= ",pfw=" * join(tp.pf_dirichlet_walls, ";"))
    return s
end

# Helper: assemble scalar M, K(kappa+nu_ev), C(u_rel) and optional source RHS on `sq`.
function _tp_assemble_transport(sq::SemQuad, qt::Quadtree,
                                ux_eff::Vector{Float64}, uz_eff::Vector{Float64},
                                nu_ev::Vector{Float64}, kappa::Float64,
                                advection::Symbol,
                                src_fn::Union{Nothing,Function}=nothing;
                                ux_phys::Union{Nothing,Vector{Float64}}=nothing,
                                uz_phys::Union{Nothing,Vector{Float64}}=nothing,
                                rho_fun::Union{Nothing,Function}=nothing)
    g = sq.geom
    is_axisym = g isa AxisymmetricShell
    has_ale = (ux_phys !== nothing && uz_phys !== nothing)
    adv_div_w = (advection === :skew ? 0.5 : (advection === :conservative ? 1.0 : 0.0))
    ale_div_u = has_ale && adv_div_w != 0.0
    N = sq.N
    n = sq.p + 1
    nv = n * n
    fd = make_fedata(sq.p, max(sq.p - 1, 1))
    IM = Int[]; JM = Int[]; VM = Float64[]
    IK = Int[]; JK = Int[]; VK = Float64[]
    IC = Int[]; JC = Int[]; VC = Float64[]
    rhs_src = src_fn === nothing ? nothing : zeros(Float64, N)
    phi_b = Vector{Float64}(undef, nv)
    gx = Vector{Float64}(undef, nv)
    gz = Vector{Float64}(undef, nv)
    Me = zeros(Float64, nv, nv)
    Ke = zeros(Float64, nv, nv)
    Ce = zeros(Float64, nv, nv)
    se = src_fn === nothing ? Float64[] : zeros(Float64, nv)

    @inbounds for (li, lf) in enumerate(sq.leaves)
        ids = sq.elem[lf]
        lm = leaf_metric(g, sq, lf, fd)
        k_eff = kappa + nu_ev[li]
        for qy in 1:fd.nq, qx in 1:fd.nq
            w = quad_measure(lm, fd, qx, qy)
            uxq = 0.0; uzq = 0.0
            div_u = 0.0; uxp = 0.0; uzp = 0.0
            for j in 1:n, i in 1:n
                k = (j - 1) * n + i
                phi_b[k] = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                gx[k], gz[k] = basis_grad(lm, fd, qx, qy, i, j)
                gid = ids[k]
                uxq += ux_eff[gid] * phi_b[k]
                uzq += uz_eff[gid] * phi_b[k]
                if ale_div_u
                    div_u += (ux_phys::Vector{Float64})[gid] * gx[k] +
                             (uz_phys::Vector{Float64})[gid] * gz[k]
                    if is_axisym || rho_fun !== nothing
                        uxp += (ux_phys::Vector{Float64})[gid] * phi_b[k]
                        uzp += (uz_phys::Vector{Float64})[gid] * phi_b[k]
                    end
                end
            end
            rq = 1.0
            xq_q = 0.0; yq_q = 0.0
            have_pt = false
            if rho_fun !== nothing
                xq_q, yq_q = quad_point(lm, sq, lf, fd, qx, qy)
                have_pt = true
                rq = Float64(rho_fun(xq_q, yq_q))
                if ale_div_u
                    is_axisym && (div_u += uxp / xq_q)
                    drx, dry = _rho_grad_at(rho_fun, g, xq_q, yq_q)
                    div_u += (uxp * drx + uzp * dry) / rq
                end
            elseif ale_div_u && is_axisym
                xq_q, yq_q = quad_point(lm, sq, lf, fd, qx, qy)
                have_pt = true
                div_u += uxp / xq_q
            end
            w_m = w * rq
            cK = w * k_eff
            for l in 1:nv
                pl = phi_b[l]
                xl = gx[l]; zl = gz[l]
                cx = uxq * xl + uzq * zl
                ale_div_u && (cx += adv_div_w * div_u * pl)
                for k in 1:nv
                    pk = phi_b[k]
                    Me[k, l] += w_m * pk * pl
                    Ke[k, l] += cK * (gx[k] * xl + gz[k] * zl)
                    Ce[k, l] += w_m * pk * cx
                end
            end
            if src_fn !== nothing
                if !have_pt
                    xq_q, yq_q = quad_point(lm, sq, lf, fd, qx, qy)
                end
                sv = Float64(src_fn(lf, qx, qy, xq_q, yq_q, phi_b, ids))
                wsv = w_m * sv
                for k in 1:nv
                    se[k] += wsv * phi_b[k]
                end
            end
        end
        for l in 1:nv, k in 1:nv
            vm = Me[k, l]
            vm != 0.0 && (push!(IM, ids[k]); push!(JM, ids[l]); push!(VM, vm))
            vk = Ke[k, l]
            vk != 0.0 && (push!(IK, ids[k]); push!(JK, ids[l]); push!(VK, vk))
            vc = Ce[k, l]
            vc != 0.0 && (push!(IC, ids[k]); push!(JC, ids[l]); push!(VC, vc))
        end
        if src_fn !== nothing
            for k in 1:nv
                rhs_src[ids[k]] += se[k]
            end
            fill!(se, 0.0)
        end
        fill!(Me, 0.0); fill!(Ke, 0.0); fill!(Ce, 0.0)
    end
    M = sparse(IM, JM, VM, N, N)
    K = sparse(IK, JK, VK, N, N)
    Cmat = sparse(IC, JC, VC, N, N)
    if !has_ale
        if advection === :skew || advection === :conservative
            bdy_w = advection === :conservative ? 1.0 : 0.5
            Cmat = advection === :conservative ?
                   SparseMatrixCSC{Float64,Int}(-Cmat') :
                   SparseMatrixCSC{Float64,Int}(0.5 * (Cmat - Cmat'))
            # Exact boundary flux `bdy_w * int_{bdy} rho * phi_k * phi_l * (u . n) dS`
            # completing integration by parts for open/outflow/extraction walls (`V4-P0-09`);
            # identically zero on closed walls (`u . n == 0`), preserving bitwise closed-wall behavior.
            bmask = _semquad_boundary_face_mask(qt, sq)
            IB = Int[]; JB = Int[]; VB = Float64[]
            edge_ids = Vector{Int}(undef, n)
            phi_1d = Vector{Float64}(undef, n)
            @inbounds for (li, lf) in enumerate(sq.leaves)
                b = 4 * (li - 1)
                (bmask[b + 1] | bmask[b + 2] | bmask[b + 3] | bmask[b + 4]) != 0x00 || continue
                ids = sq.elem[lf]
                for s_i in 1:4
                    bmask[b + s_i] != 0x00 || continue
                    side = LOGICAL_SIDES[s_i]
                    for k in 1:n
                        edge_ids[k] = ids[_logical_wall_local_idx(n, side, k)]
                    end
                    for q in 1:fd.nq
                        xf, yf, jraw, nx, ny = _ale_cg_face_point(g, sq, lf, side, fd.gl_x[q])
                        vx = 0.0; vz = 0.0
                        for k in 1:n
                            pk = fd.phi_v[k, q]
                            phi_1d[k] = pk
                            gid = edge_ids[k]
                            vx += ux_eff[gid] * pk
                            vz += uz_eff[gid] * pk
                        end
                        un = vx * nx + vz * ny
                        abs(un) <= 1.0e-16 && continue
                        mw = is_axisym ? (2.0 * pi * xf) : 1.0
                        wq = bdy_w * fd.gl_w[q] * jraw * mw * un
                        if rho_fun !== nothing
                            wq *= Float64(rho_fun(xf, yf))
                        end
                        for l in 1:n
                            gl = edge_ids[l]
                            wpl = wq * phi_1d[l]
                            for k in 1:n
                                push!(IB, edge_ids[k])
                                push!(JB, gl)
                                push!(VB, wpl * phi_1d[k])
                            end
                        end
                    end
                end
            end
            isempty(IB) || (Cmat = Cmat + sparse(IB, JB, VB, N, N))
        end
    end
    return M, K, Cmat, rhs_src
end

# Helper: advance scalar linear system `(M, K, Cmat)` with optional source vector `rhs_src`
# over `:cn`, `:bdf2`, or `:be` with hanging-node conformity.
function _tp_time_step_solve(sq::SemQuad, qt::Quadtree,
                             M::SparseMatrixCSC{Float64,Int},
                             K::SparseMatrixCSC{Float64,Int},
                             Cmat::SparseMatrixCSC{Float64,Int},
                             y_n::Vector{Float64}, y_nm1::Vector{Float64},
                             rhs_src::Union{Nothing,Vector{Float64}},
                             dt::Float64, dt_prev::Float64,
                             firststep::Bool, scheme::Symbol;
                             M_next::SparseMatrixCSC{Float64,Int}=M,
                             M_prev::SparseMatrixCSC{Float64,Int}=M)
    N = sq.N
    cons = semquad_constraints(sq, qt)
    u0, Cfree, _ = _affine_constraint(N, cons, Dict{Int,Float64}())
    L = K + Cmat
    if scheme === :cn
        A = (1.0 / dt) * M_next + 0.5 * L
        rhs = (1.0 / dt) * (M * y_n) - 0.5 * (L * y_n)
    elseif scheme === :be || firststep
        A = (1.0 / dt) * M_next + L
        rhs = (1.0 / dt) * (M * y_n)
    else
        w = dt / dt_prev
        a = (2.0 * w + 1.0) / (1.0 + w)
        b = 1.0 + w
        c = w * w / (1.0 + w)
        A = (a / dt) * M_next + L
        rhs = (b / dt) * (M * y_n) - (c / dt) * (M_prev * y_nm1)
    end
    if rhs_src !== nothing
        rhs .+= rhs_src
    end
    Ar = Cfree' * A * Cfree
    br = Cfree' * (rhs - A * u0)
    return u0 + Cfree * (lu(Ar) \ br)
end

"""
    solve_semquad_porosity_step(sq, qt, phi_n, phi_nm1, ux_s, uz_s, p_c,
                                dt, dt_prev, firststep;
                                sp_pc=nothing, eta_s=1.0, xi_fun=nothing,
                                phi_min=0.0, gamma_src=0.0,
                                scheme=:cn, ev=0.25, ev_cmax=0.052, kappa=0.0,
                                advection=:conservative,
                                clamp_bounds=(0.0, 0.5),
                                ux_mesh=nothing, uz_mesh=nothing) -> Vector{Float64}

Advance the continuous `Q_p` porosity field `phi` over one time step `dt` using
the solid-frame two-phase conservation equation (Dannberg & Heister 2016):

    d(phi)/dt + div(phi * (u_s - u_mesh)) = -p_c / xi(phi) + gamma_src
                                            + div((kappa + nu_EV) grad(phi))

when `advection = :conservative` (conserving total porosity mass `int(phi dV)`
to machine precision on closed/periodic domains when `gamma_src == 0`), or the
algebraically equivalent non-conservative form
`d(phi)/dt + (u_s - u_mesh).grad(phi) = -(1 - phi) * p_c / xi(phi) + gamma_src`
when `advection` is `:galerkin` or `:skew`.

`p_c` may live on `sq` (length `sq.N`) or on the pressure space `sp_pc`
(length `sp_pc.N`, e.g. `ss.sp` from [`solve_semquad_two_phase_stokes`](@ref)).
"""
function solve_semquad_porosity_step(sq::SemQuad, qt::Quadtree,
                                     phi_n::Vector{Float64},
                                     phi_nm1::Vector{Float64},
                                     ux_s::Vector{Float64},
                                     uz_s::Vector{Float64},
                                     p_c::Vector{Float64},
                                     dt::Float64, dt_prev::Float64,
                                     firststep::Bool;
                                     sp_pc::Union{Nothing,SemQuad,SemDGP}=nothing,
                                     eta_s::Real=1.0,
                                     xi_fun::Union{Nothing,Function}=nothing,
                                     phi_min::Real=0.0,
                                     gamma_src::Union{Real,Function,Vector{Float64}}=0.0,
                                     scheme::Symbol=:cn,
                                     ev::Real=0.25,
                                     ev_cmax::Real=0.052,
                                     kappa::Real=0.0,
                                     advection::Symbol=:conservative,
                                     clamp_bounds::Union{Nothing,Tuple{Real,Real}}=(0.0, 0.5),
                                     ux_mesh::Union{Nothing,Vector{Float64}}=nothing,
                                     uz_mesh::Union{Nothing,Vector{Float64}}=nothing,
                                     phi_xi::Union{Nothing,Vector{Float64}}=nothing,
                                     rho_fun::Union{Nothing,Function}=nothing,
                                     sq_next::Union{Nothing,SemQuad}=nothing,
                                     sq_prev::Union{Nothing,SemQuad}=nothing,
                                     sq_u::Union{Nothing,SemQuad}=nothing,
                                     ux_prev::Union{Nothing,Vector{Float64}}=nothing,
                                     uz_prev::Union{Nothing,Vector{Float64}}=nothing)
    N = sq.N
    length(phi_n) == N && length(phi_nm1) == N &&
        length(ux_s) == N && length(uz_s) == N ||
        throw(ArgumentError("solve_semquad_porosity_step: field lengths must match sq.N ($N)"))
    if phi_xi !== nothing && length(phi_xi) != N
        throw(ArgumentError("solve_semquad_porosity_step: phi_xi length ($(length(phi_xi))) != sq.N ($N)"))
    end
    scheme in (:cn, :bdf2, :be) ||
        throw(ArgumentError("scheme must be :cn, :bdf2, or :be, got :$scheme"))
    advection in (:conservative, :galerkin, :skew) ||
        throw(ArgumentError("advection must be :conservative, :galerkin, or :skew"))
    (isfinite(dt) && dt > 0.0) || throw(ArgumentError("dt must be finite and > 0"))
    esf = Float64(eta_s); pmf = Float64(phi_min)
    evf = Float64(ev); cmaxf = Float64(ev_cmax); kapf = Float64(kappa)

    pc_on_sp = sp_pc !== nothing && sp_pc !== sq
    pc_is_dgp = sp_pc isa SemDGP
    if pc_on_sp
        length(p_c) == sp_pc.N ||
            throw(ArgumentError("p_c length ($(length(p_c))) != sp_pc.N ($(sp_pc.N))"))
        if pc_is_dgp
            fd_pc = nothing
            np_loc = 0
            dgp_pc_vals = Vector{Float64}(undef, (sp_pc::SemDGP).nloc)
        else
            fd_pc = make_fedata(sq.p, (sp_pc::SemQuad).p)
            np_loc = (sp_pc::SemQuad).p + 1
            dgp_pc_vals = Float64[]
        end
    else
        length(p_c) == N ||
            throw(ArgumentError("p_c length ($(length(p_c))) != sq.N ($N)"))
        fd_pc = nothing
        np_loc = 0
        dgp_pc_vals = Float64[]
    end
    gam_is_vec = gamma_src isa Vector{Float64}
    gam_is_vec && length(gamma_src) != N &&
        throw(ArgumentError("gamma_src vector length ($(length(gamma_src))) != sq.N ($N)"))

    has_ale = (ux_mesh !== nothing || uz_mesh !== nothing)
    ux_eff = ux_mesh === nothing ? ux_s : (ux_s .- ux_mesh)
    uz_eff = uz_mesh === nothing ? uz_s : (uz_s .- uz_mesh)
    nu_ev = _comp_ev_field(sq, phi_n, phi_nm1, ux_eff, uz_eff, dt_prev,
                           evf, cmaxf, kapf, firststep)
    comp_phi_w = advection === :conservative ? 0.0 : (advection === :skew ? 0.5 : 1.0)

    phi_xi_src = phi_xi === nothing ? phi_n : phi_xi
    src_fn = (lf, qx, qy, xq, yq, phi_b, ids) -> begin
        phiq = 0.0
        @inbounds for k in eachindex(ids)
            phiq += phi_xi_src[ids[k]] * phi_b[k]
        end
        phiq_pos = max(phiq, 0.0)
        pcq = 0.0
        if pc_on_sp
            if pc_is_dgp
                sp_dg = sp_pc::SemDGP
                pcq = _dgp_eval_leaf(sp_dg, p_c, sp_dg.leaf_index[lf], xq, yq, dgp_pc_vals)
            else
                pids = (sp_pc::SemQuad).elem[lf]
                fdp = fd_pc::FEData
                @inbounds for b in 1:np_loc, a in 1:np_loc
                    pcq += p_c[pids[(b - 1) * np_loc + a]] * fdp.phi_p[a, qx] * fdp.phi_p[b, qy]
                end
            end
        else
            @inbounds for k in eachindex(ids)
                pcq += p_c[ids[k]] * phi_b[k]
            end
        end
        ixi = _tp_inv_xi(phiq_pos, esf, xi_fun, xq, yq, pmf)
        gamq = if gam_is_vec
            s = 0.0
            @inbounds for k in eachindex(ids)
                s += (gamma_src::Vector{Float64})[ids[k]] * phi_b[k]
            end
            s
        else
            _tp_eval_scalar(gamma_src, xq, yq)
        end
        comp_term = -(1.0 - comp_phi_w * phiq_pos) * pcq * ixi
        return comp_term + gamq
    end

    use_two_mesh = (sq_next !== nothing && !(sq.geom isa CartesianBox) &&
                    !(sq_next.geom isa CartesianBox))
    if use_two_mesh
        _ale_cg_check_compat(sq, sq_next, "solve_semquad_porosity_step: sq_next")
        use_bdf2_tp = (scheme === :bdf2 && !firststep && sq_prev !== nothing)
        sq_prev_use = use_bdf2_tp ? sq_prev : nothing
        sq_prev_use !== nothing &&
            _ale_cg_check_compat(sq, sq_prev_use, "solve_semquad_porosity_step: sq_prev")
        sq_u_use = sq_u === nothing ? sq : sq_u
        sq_u_use !== sq &&
            _ale_cg_check_compat(sq, sq_u_use, "solve_semquad_porosity_step: sq_u")
        inv_dt = 1.0 / dt
        ux_m = ux_mesh !== nothing ? ux_mesh :
               Float64[(sq_next.coords[i][1] - sq.coords[i][1]) * inv_dt for i in 1:N]
        uz_m = uz_mesh !== nothing ? uz_mesh :
               Float64[(sq_next.coords[i][2] - sq.coords[i][2]) * inv_dt for i in 1:N]
        nu_ev = _comp_ev_field(sq, phi_n, phi_nm1, ux_s .- ux_m, uz_s .- uz_m, dt_prev,
                               evf, cmaxf, kapf, firststep)
        fd = make_fedata(sq.p, max(sq.p - 1, 1))
        # Assemble source RHS on `sq_u_use` (Omega(t^n), where `p_c` and `melt_gamma` live)
        # so closed-domain compaction compatibility `int_{Omega^n} (rho / xi) p_c dV == 0`
        # holds to machine precision even across multi-substep moving meshes (`V3-P1-08`).
        if sq_u_use === sq
            M_cur, K_cur, _, rhs_src = _tp_assemble_transport(sq, qt, ux_s .- ux_m, uz_s .- uz_m,
                                                              nu_ev, kapf, :galerkin, src_fn;
                                                              rho_fun=rho_fun)
        else
            M_cur = _ale_cg_mass_matrix(sq, fd; rho_fun=rho_fun)
            K_cur = _assemble_semquad_ev_stiffness(sq, nu_ev; kappa=kapf)
            _, _, _, rhs_src = _tp_assemble_transport(sq_u_use, qt, ux_s .- ux_m, uz_s .- uz_m,
                                                      nu_ev, kapf, :galerkin, src_fn;
                                                      rho_fun=rho_fun)
        end
        M_next = _ale_cg_mass_matrix(sq_next, fd; rho_fun=rho_fun)
        M_prev = sq_prev_use === nothing ? M_cur :
                 _ale_cg_mass_matrix(sq_prev_use, fd; rho_fun=rho_fun)
        K_next = _assemble_semquad_ev_stiffness(sq_next, nu_ev; kappa=kapf)
        K_eff = scheme === :cn ? (0.5 * (K_cur + K_next)) : K_next
        if use_bdf2_tp
            w_b = dt / dt_prev
            a_bdf = (2.0 * w_b + 1.0) / (1.0 + w_b)
            c_bdf = w_b * w_b / (1.0 + w_b)
        else
            a_bdf = 1.0; c_bdf = 0.0
        end
        Cmat = _ale_cg_advection(sq, sq_next, qt, ux_s, uz_s, dt, advection,
                                 M_next, M_cur;
                                 sq_prev=sq_prev_use, M_prev=M_prev,
                                 sq_u=sq_u_use,
                                 a_bdf=a_bdf, c_bdf=c_bdf,
                                 dt_prev=dt_prev, ux_prev=ux_prev, uz_prev=uz_prev,
                                 rho_fun=rho_fun)
        first_eff = firststep || (scheme === :bdf2 && !use_bdf2_tp)
        phi_new = _tp_time_step_solve(sq_next, qt, M_cur, K_eff, Cmat, phi_n, phi_nm1,
                                      rhs_src, dt, dt_prev, first_eff, scheme;
                                      M_next=M_next, M_prev=M_prev)
        if clamp_bounds !== nothing
            lo = Float64(clamp_bounds[1]); hi = Float64(clamp_bounds[2])
            cons = semquad_constraints(sq_next, qt)
            _enforce_hanging_c0_bounded!(phi_new, sq_next, cons, lo, hi)
        end
        return phi_new
    end

    M, K, Cmat, rhs_src = _tp_assemble_transport(sq, qt, ux_eff, uz_eff,
                                                 nu_ev, kapf, advection, src_fn;
                                                 ux_phys=(has_ale ? ux_s : nothing),
                                                 uz_phys=(has_ale ? uz_s : nothing),
                                                 rho_fun=rho_fun)
    phi_new = _tp_time_step_solve(sq, qt, M, K, Cmat, phi_n, phi_nm1, rhs_src,
                                  dt, dt_prev, firststep, scheme)
    if clamp_bounds !== nothing
        lo = Float64(clamp_bounds[1]); hi = Float64(clamp_bounds[2])
        cons = semquad_constraints(sq, qt)
        _enforce_hanging_c0_bounded!(phi_new, sq, cons, lo, hi)
    end
    return phi_new
end

"""
    solve_semquad_volatile_step(sq, qt, X_n, X_nm1, phi, ux_s, uz_s, ux_f, uz_f,
                                dt, dt_prev, firststep;
                                D_part=0.01, scheme=:bdf2,
                                ev=0.5, ev_cmax=0.052, kappa=0.0,
                                advection=:conservative,
                                clamp_bounds=(0.0, Inf),
                                ux_mesh=nothing, uz_mesh=nothing) -> Vector{Float64}

Advance a bulk equilibrium volatile concentration `X` (e.g. `X_H2O`) in
two-phase flow with solid/melt partition coefficient `D_part = X_s / X_f > 0`:

    u_eff = (phi * u_f + (1 - phi) * D_part * u_s) / (phi + (1 - phi) * D_part),
    dX/dt + div(X * (u_eff - u_mesh)) = div((kappa + nu_EV) grad(X)).

Smoothly reduces to solid advection `u_s` wherever `phi == 0` (no `0/0`
singularity), tracks volume-averaged velocity `phi*u_f + (1-phi)*u_s` at
`D_part = 1`, and tracks rapid buoyant melt transport `u_f` for incompatible
volatiles (`D_part << phi`).
"""
function solve_semquad_volatile_step(sq::SemQuad, qt::Quadtree,
                                     X_n::Vector{Float64},
                                     X_nm1::Vector{Float64},
                                     phi::Vector{Float64},
                                     ux_s::Vector{Float64},
                                     uz_s::Vector{Float64},
                                     ux_f::Vector{Float64},
                                     uz_f::Vector{Float64},
                                     dt::Float64, dt_prev::Float64,
                                     firststep::Bool;
                                     D_part::Real=0.01,
                                     scheme::Symbol=:bdf2,
                                     ev::Real=0.5,
                                     ev_cmax::Real=0.052,
                                     kappa::Real=0.0,
                                     advection::Symbol=:conservative,
                                     clamp_bounds::Union{Nothing,Tuple{Real,Real}}=(0.0, Inf),
                                     ux_mesh::Union{Nothing,Vector{Float64}}=nothing,
                                     uz_mesh::Union{Nothing,Vector{Float64}}=nothing,
                                     rho_fun::Union{Nothing,Function}=nothing,
                                     sq_next::Union{Nothing,SemQuad}=nothing,
                                     sq_prev::Union{Nothing,SemQuad}=nothing,
                                     sq_u::Union{Nothing,SemQuad}=nothing,
                                     ux_prev::Union{Nothing,Vector{Float64}}=nothing,
                                     uz_prev::Union{Nothing,Vector{Float64}}=nothing)
    N = sq.N
    (length(X_n) == N && length(X_nm1) == N && length(phi) == N &&
     length(ux_s) == N && length(uz_s) == N &&
     length(ux_f) == N && length(uz_f) == N) ||
        throw(ArgumentError("solve_semquad_volatile_step: all field lengths must match sq.N ($N)"))
    if ux_mesh !== nothing && length(ux_mesh) != N
        throw(ArgumentError("solve_semquad_volatile_step: ux_mesh length ($(length(ux_mesh))) != sq.N ($N)"))
    end
    if uz_mesh !== nothing && length(uz_mesh) != N
        throw(ArgumentError("solve_semquad_volatile_step: uz_mesh length ($(length(uz_mesh))) != sq.N ($N)"))
    end
    Df = Float64(D_part)
    (isfinite(Df) && Df > 0.0) ||
        throw(ArgumentError("D_part must be finite and > 0, got $D_part"))
    scheme in (:cn, :bdf2, :be) ||
        throw(ArgumentError("scheme must be :cn, :bdf2, or :be, got :$scheme"))
    advection in (:conservative, :galerkin, :skew) ||
        throw(ArgumentError("advection must be :conservative, :galerkin, or :skew"))
    (isfinite(dt) && dt > 0.0) || throw(ArgumentError("dt must be finite and > 0"))

    has_ale = (ux_mesh !== nothing || uz_mesh !== nothing)
    ux_phys = Vector{Float64}(undef, N)
    uz_phys = Vector{Float64}(undef, N)
    ux_eff = Vector{Float64}(undef, N)
    uz_eff = Vector{Float64}(undef, N)
    @inbounds for i in 1:N
        ph = clamp(phi[i], 0.0, 1.0)
        wm = ph
        ws = (1.0 - ph) * Df
        inv_den = 1.0 / (wm + ws)
        vx = (wm * ux_f[i] + ws * ux_s[i]) * inv_den
        vz = (wm * uz_f[i] + ws * uz_s[i]) * inv_den
        ux_phys[i] = vx
        uz_phys[i] = vz
        ux_mesh === nothing || (vx -= ux_mesh[i])
        uz_mesh === nothing || (vz -= uz_mesh[i])
        ux_eff[i] = vx
        uz_eff[i] = vz
    end
    evf = Float64(ev); cmaxf = Float64(ev_cmax); kapf = Float64(kappa)
    if sq_next !== nothing && !(sq.geom isa CartesianBox) && !(sq_next.geom isa CartesianBox)
        _ale_cg_check_compat(sq, sq_next, "solve_semquad_volatile_step: sq_next")
        use_bdf2_v = (scheme === :bdf2 && !firststep && sq_prev !== nothing)
        sq_prev_use = use_bdf2_v ? sq_prev : nothing
        sq_prev_use !== nothing &&
            _ale_cg_check_compat(sq, sq_prev_use, "solve_semquad_volatile_step: sq_prev")
        sq_u_use = sq_u === nothing ? sq : sq_u
        sq_u_use !== sq &&
            _ale_cg_check_compat(sq, sq_u_use, "solve_semquad_volatile_step: sq_u")
        inv_dt = 1.0 / dt
        ux_m = ux_mesh !== nothing ? ux_mesh :
               Float64[(sq_next.coords[i][1] - sq.coords[i][1]) * inv_dt for i in 1:N]
        uz_m = uz_mesh !== nothing ? uz_mesh :
               Float64[(sq_next.coords[i][2] - sq.coords[i][2]) * inv_dt for i in 1:N]
        nu_ev = _comp_ev_field(sq, X_n, X_nm1, ux_phys .- ux_m, uz_phys .- uz_m,
                               dt_prev, evf, cmaxf, kapf, firststep)
        fd = make_fedata(sq.p, max(sq.p - 1, 1))
        M_cur = _ale_cg_mass_matrix(sq, fd; rho_fun=rho_fun)
        M_next = _ale_cg_mass_matrix(sq_next, fd; rho_fun=rho_fun)
        M_prev = sq_prev_use === nothing ? M_cur :
                 _ale_cg_mass_matrix(sq_prev_use, fd; rho_fun=rho_fun)
        K_cur = _assemble_semquad_ev_stiffness(sq, nu_ev; kappa=kapf)
        K_next = _assemble_semquad_ev_stiffness(sq_next, nu_ev; kappa=kapf)
        K_eff = scheme === :cn ? (0.5 * (K_cur + K_next)) : K_next
        if use_bdf2_v
            w_b = dt / dt_prev
            a_bdf = (2.0 * w_b + 1.0) / (1.0 + w_b)
            c_bdf = w_b * w_b / (1.0 + w_b)
        else
            a_bdf = 1.0; c_bdf = 0.0
        end
        Cmat = _ale_cg_advection(sq, sq_next, qt, ux_phys, uz_phys, dt, advection,
                                 M_next, M_cur;
                                 sq_prev=sq_prev_use, M_prev=M_prev,
                                 sq_u=sq_u_use,
                                 a_bdf=a_bdf, c_bdf=c_bdf,
                                 dt_prev=dt_prev, ux_prev=ux_prev, uz_prev=uz_prev,
                                 rho_fun=rho_fun)
        first_eff = firststep || (scheme === :bdf2 && !use_bdf2_v)
        X_new = _tp_time_step_solve(sq_next, qt, M_cur, K_eff, Cmat, X_n, X_nm1,
                                    nothing, dt, dt_prev, first_eff, scheme;
                                    M_next=M_next, M_prev=M_prev)
        if clamp_bounds !== nothing
            lo = Float64(clamp_bounds[1]); hi = Float64(clamp_bounds[2])
            cons = semquad_constraints(sq_next, qt)
            _enforce_hanging_c0_bounded!(X_new, sq_next, cons, lo, hi)
        end
        return X_new
    end
    nu_ev = _comp_ev_field(sq, X_n, X_nm1, ux_eff, uz_eff, dt_prev,
                           evf, cmaxf, kapf, firststep)
    M, K, Cmat, _ = _tp_assemble_transport(sq, qt, ux_eff, uz_eff,
                                           nu_ev, kapf, advection, nothing;
                                           ux_phys=(has_ale ? ux_phys : nothing),
                                           uz_phys=(has_ale ? uz_phys : nothing),
                                           rho_fun=rho_fun)
    X_new = _tp_time_step_solve(sq, qt, M, K, Cmat, X_n, X_nm1, nothing,
                                dt, dt_prev, firststep, scheme)
    if clamp_bounds !== nothing
        lo = Float64(clamp_bounds[1]); hi = Float64(clamp_bounds[2])
        cons = semquad_constraints(sq, qt)
        _enforce_hanging_c0_bounded!(X_new, sq, cons, lo, hi)
    end
    return X_new
end

"""
    solitary_wave_profile(y, t; phi0, A, delta_c, w0, y0=0.5) -> Float64

Exact closed-form 1-D Barcilon & Richter (1986) / Dannberg & Heister (2016)
solitary porosity wave for permeability exponent `n = 3` and constant compaction
viscosity (`m = 0`), propagating upward at exact dimensionless speed
`c = w0 * (2 * A + 1)`:

    |zeta(f)| = sqrt((2A + 1) / 2) *
                [2*sqrt(A - f) + (2 / sqrt(A - 1)) * atanh(sqrt((A - f) / (A - 1)))],

where `f = phi / phi0 in (1, A]` and `zeta = (y - y0 - c * t) / delta_c`.
Inverted to machine precision (`< 1e-14`) by safeguarded Newton-bisection.
"""
function solitary_wave_profile(y::Real, t::Real;
                               phi0::Real, A::Real,
                               delta_c::Real, w0::Real,
                               y0::Real=0.5)
    p0 = Float64(phi0); Af = Float64(A)
    dc = Float64(delta_c); w0f = Float64(w0)
    (isfinite(p0) && p0 > 0.0) || throw(ArgumentError("phi0 must be > 0"))
    (isfinite(Af) && Af > 1.0) || throw(ArgumentError("amplitude ratio A must be > 1"))
    (isfinite(dc) && dc > 0.0) || throw(ArgumentError("delta_c must be > 0"))
    isfinite(w0f) || throw(ArgumentError("w0 must be finite"))

    c_wave = w0f * (2.0 * Af + 1.0)
    z_abs = abs(Float64(y) - Float64(y0) - c_wave * Float64(t)) / dc
    z_abs <= 1.0e-15 && return p0 * Af
    pref = sqrt(0.5 * (2.0 * Af + 1.0))
    am1 = Af - 1.0
    inv_sq = 1.0 / sqrt(am1)
    # Asymptotic tail: |zeta| -> pref * (2*sqrt(am1) + inv_sq * ln(4*am1 / (f - 1)))
    if z_abs > 38.0 * pref * inv_sq
        return p0
    end
    # Exact monotonic function g(f) = |zeta(f)| - z_abs, decreasing on (1, A]
    # Parameterize u = sqrt((A - f) / (A - 1)) in (0, 1):
    #   f = A - (A - 1) * u^2 = 1 + (A - 1) * (1 - u^2)
    #   |zeta(u)| = 2 * pref * (sqrt(A - 1) * u + atanh(u) / sqrt(A - 1))
    # Strictly increasing in u in [0, 1)!
    sq = sqrt(am1)
    target = 0.5 * z_abs / pref
    lo = 0.0
    hi = 1.0 - 1.0e-15
    # Asymptotic initial guess for u in (0, 1)
    u = tanh(clamp(target * sq, 0.0, 18.0))
    u = clamp(u, 1.0e-12, hi)
    for _ in 1:60
        gu = sq * u + atanh(u) * inv_sq - target
        if gu < 0.0
            lo = u
        else
            hi = u
        end
        abs(gu) < 1.0e-14 && break
        dgu = sq + inv_sq / (1.0 - u * u)
        unew = u - gu / dgu
        if !(lo < unew < hi)
            unew = 0.5 * (lo + hi)
        end
        abs(unew - u) < 1.0e-15 && (u = unew; break)
        u = unew
    end
    f_val = 1.0 + am1 * (1.0 - u * u)
    return p0 * f_val
end

# Interpolate pressure vector `pv` from `ss.sp` (`SemQuad` or `SemDGP`) onto the
# velocity/scalar space `ss.su` (used by operator-split two-phase Darcy-Stokes).
function _tp_interp_p_to_su(ss::SemStokes, pv::Vector{Float64};
                            qt::Union{Nothing,Quadtree}=nothing)
    su = ss.su
    sp = ss.sp
    Nu = su.N
    out = zeros(Float64, Nu)
    cnt = zeros(Int, Nu)
    n = su.p + 1
    rule_u = gll_rule_cached(su.p)
    if sp isa SemQuad
        q = sp.p
        nq = q + 1
        rule_p = gll_rule_cached(q)
        P1 = [lagrange_values(rule_p, rule_u.nodes[i]) for i in 1:n]
        @inbounds for lf in su.leaves
            uids = su.elem[lf]
            pids = sp.elem[lf]
            for j in 1:n, i in 1:n
                s = 0.0
                for b in 1:nq, a in 1:nq
                    s += pv[pids[(b - 1) * nq + a]] * P1[i][a] * P1[j][b]
                end
                gid = uids[(j - 1) * n + i]
                out[gid] += s
                cnt[gid] += 1
            end
        end
    else
        sp_dg = sp::SemDGP
        vals = Vector{Float64}(undef, sp_dg.nloc)
        @inbounds for lf in su.leaves
            li = sp_dg.leaf_index[lf]
            uids = su.elem[lf]
            for j in 1:n, i in 1:n
                x, y = element_map(su.geom, su, lf, rule_u.nodes[i], rule_u.nodes[j])
                gid = uids[(j - 1) * n + i]
                out[gid] += _dgp_eval_leaf(sp_dg, pv, li, x, y, vals)
                cnt[gid] += 1
            end
        end
    end
    @inbounds for i in 1:Nu
        cnt[i] > 0 && (out[i] /= cnt[i])
    end
    if qt !== nothing
        cons = semquad_constraints(su, qt)
        for (slave, (masters, weights)) in cons
            s = 0.0
            @inbounds for j in eachindex(masters)
                s += weights[j] * out[masters[j]]
            end
            out[slave] = s
        end
    end
    return out
end
