# Energy-assembly workspace: per-block scratch/buffer/cfg types and the
# deterministic buffer pool.  This file has no kernel; it is included before
# the box/mapped kernels and the public entry.

# Per-block buffers for the energy assembly (S4 stage 1).  `assemble_threads=1`
# is the historical serial path; >1 uses one of these per contiguous leaf block
# and merges the blocks in order (deterministic run to run; the load vector is a
# sum of block sums, everything else is assembled in the same leaf order as the
# serial path).
struct SemQuadEnergyScratch
    phi::Vector{Float64}
    gx::Vector{Float64}
    gz::Vector{Float64}
    Me::Matrix{Float64}
    Ke::Matrix{Float64}
    Ce::Matrix{Float64}
end

struct SemQuadEnergyBuf
    IM::Vector{Int}
    JM::Vector{Int}
    VM::Vector{Float64}
    IK::Vector{Int}
    JK::Vector{Int}
    VK::Vector{Float64}
    IC::Vector{Int}
    JC::Vector{Int}
    VC::Vector{Float64}
    F::Vector{Float64}
    scr::SemQuadEnergyScratch
end

struct SemQuadEnergyCfg
    pr::Params
    ux::Vector{Float64}
    uz::Vector{Float64}
    theta::Union{Nothing,Vector{Float64}}
    # Temperature at which the *latent-heat coefficients* are evaluated.  `nothing`
    # means "the same `theta` as everything else" (the historical behaviour, and
    # what a direct `assemble_semquad_energy(...; theta=...)` call gets).  The
    # time-stepping driver passes the current nonlinear iterate here so that the
    # apparent heat capacity is implicit in `theta` while the `rho_heating` /
    # `rho_cp` / adiabatic-heating densities keep using the start-of-step
    # temperature (bitwise unchanged).
    theta_lat::Union{Nothing,Vector{Float64}}
    rho_heating::Bool
    rho_cp::Bool
    ev::Float64
    ev_cmax::Float64
    ev_alpha::Int
    ev_timestep::Int
    evg::Union{Nothing,SEMEVGlobals}
    theta_prev::Union{Nothing,Vector{Float64}}
    dt::Float64
    ev_field::Union{Nothing,Vector{Float64}}
    ev_out::Union{Nothing,Vector{Float64}}
    heating_adiabatic::Bool
    heating_dissipation::Bool
    eta_fun::Union{Nothing,Function}
    rho_ref::Union{Nothing,Function}
    phases::Vector{PhaseTransition}
    # Multiplier on the radiogenic source `H`, so a heating rate can decay in
    # time without rebuilding the operator: 1.0 is the constant-`H` path.
    heating_scale::Float64
    # Optional spatially/thermally variable conductivity `k_fun` and internal
    # heating `H_fun` (Stage V2); `nothing` keeps the historical kernels verbatim.
    k_fun::Union{Nothing,Function}
    H_fun::Union{Nothing,Function}
    # Optional ALE mesh velocity `(u_mesh_x, u_mesh_z)` on `sq` nodes (Stage V4/W4);
    # `nothing` keeps the Eulerian kernels verbatim.
    uz_mesh::Union{Nothing,Vector{Float64}}
    # Optional 2-D quadrature-point dimensionless `(rho * c_p) / (rho0 * cp0)`
    # and `(rho * alpha) / (rho0 * alpha0)` closures `(x, y, Tq) -> Float64`
    # for multi-lithology `ThermoTable` driving (Stage W1); `nothing` keeps
    # the historical kernels verbatim.
    rho_cp_fun::Union{Nothing,Function}
    alpha_rho_fun::Union{Nothing,Function}
    ux_mesh::Union{Nothing,Vector{Float64}}
    # Optional irreversible dissipation closure `(x, y, duxdx, duxdz, duzdx, duzdz) -> Float64`
    # for exact VEP shear heating (Stage X1); `nothing` keeps the historical viscous
    # dissipation arithmetic bit for bit.
    dissipation_fun::Union{Nothing,Function}
    # Advection form (`:galerkin`, `:skew`, or `:conservative`): on a moving ALE
    # mesh, `:skew`/`:conservative` assemble the volume divergence term using
    # physical velocity `u` only (preserving exact discrete GCL).
    advection::Symbol
    # Continuity mass form (`:anelastic` or `:boussinesq`): when `pr.refstate`
    # is set and `mass_form === :anelastic`, moving-mesh ALE `:skew`/`:conservative`
    # uses `div(rho_bar u) / rho_bar` instead of `div(u)` (V2-P0-08).
    mass_form::Symbol
end

# Legacy 21-, 22-, 24-, 25-, 27-, 28-, 29-, and 30-argument constructors keep existing callers/gates compatible.
SemQuadEnergyCfg(pr, ux, uz, theta, theta_lat, rho_heating, rho_cp, ev,
                 ev_cmax, ev_alpha, ev_timestep, evg, theta_prev, dt,
                 ev_field, ev_out, heating_adiabatic, heating_dissipation,
                 eta_fun, rho_ref, phases) =
    SemQuadEnergyCfg(pr, ux, uz, theta, theta_lat, rho_heating, rho_cp, ev,
                     ev_cmax, ev_alpha, ev_timestep, evg, theta_prev, dt,
                     ev_field, ev_out, heating_adiabatic, heating_dissipation,
                     eta_fun, rho_ref, phases, 1.0, nothing, nothing, nothing,
                     nothing, nothing, nothing, nothing, :galerkin, :anelastic)

SemQuadEnergyCfg(pr, ux, uz, theta, theta_lat, rho_heating, rho_cp, ev,
                 ev_cmax, ev_alpha, ev_timestep, evg, theta_prev, dt,
                 ev_field, ev_out, heating_adiabatic, heating_dissipation,
                 eta_fun, rho_ref, phases, heating_scale) =
    SemQuadEnergyCfg(pr, ux, uz, theta, theta_lat, rho_heating, rho_cp, ev,
                     ev_cmax, ev_alpha, ev_timestep, evg, theta_prev, dt,
                     ev_field, ev_out, heating_adiabatic, heating_dissipation,
                     eta_fun, rho_ref, phases, heating_scale, nothing, nothing,
                     nothing, nothing, nothing, nothing, nothing, :galerkin,
                     :anelastic)

SemQuadEnergyCfg(pr, ux, uz, theta, theta_lat, rho_heating, rho_cp, ev,
                 ev_cmax, ev_alpha, ev_timestep, evg, theta_prev, dt,
                 ev_field, ev_out, heating_adiabatic, heating_dissipation,
                 eta_fun, rho_ref, phases, heating_scale, k_fun, H_fun) =
    SemQuadEnergyCfg(pr, ux, uz, theta, theta_lat, rho_heating, rho_cp, ev,
                     ev_cmax, ev_alpha, ev_timestep, evg, theta_prev, dt,
                     ev_field, ev_out, heating_adiabatic, heating_dissipation,
                     eta_fun, rho_ref, phases, heating_scale, k_fun, H_fun,
                     nothing, nothing, nothing, nothing, nothing, :galerkin,
                     :anelastic)

SemQuadEnergyCfg(pr, ux, uz, theta, theta_lat, rho_heating, rho_cp, ev,
                 ev_cmax, ev_alpha, ev_timestep, evg, theta_prev, dt,
                 ev_field, ev_out, heating_adiabatic, heating_dissipation,
                 eta_fun, rho_ref, phases, heating_scale, k_fun, H_fun, uz_mesh) =
    SemQuadEnergyCfg(pr, ux, uz, theta, theta_lat, rho_heating, rho_cp, ev,
                     ev_cmax, ev_alpha, ev_timestep, evg, theta_prev, dt,
                     ev_field, ev_out, heating_adiabatic, heating_dissipation,
                     eta_fun, rho_ref, phases, heating_scale, k_fun, H_fun,
                     uz_mesh, nothing, nothing, nothing, nothing, :galerkin,
                     :anelastic)

SemQuadEnergyCfg(pr, ux, uz, theta, theta_lat, rho_heating, rho_cp, ev,
                 ev_cmax, ev_alpha, ev_timestep, evg, theta_prev, dt,
                 ev_field, ev_out, heating_adiabatic, heating_dissipation,
                 eta_fun, rho_ref, phases, heating_scale, k_fun, H_fun, uz_mesh,
                 rho_cp_fun, alpha_rho_fun) =
    SemQuadEnergyCfg(pr, ux, uz, theta, theta_lat, rho_heating, rho_cp, ev,
                     ev_cmax, ev_alpha, ev_timestep, evg, theta_prev, dt,
                     ev_field, ev_out, heating_adiabatic, heating_dissipation,
                     eta_fun, rho_ref, phases, heating_scale, k_fun, H_fun,
                     uz_mesh, rho_cp_fun, alpha_rho_fun, nothing, nothing,
                     :galerkin, :anelastic)

SemQuadEnergyCfg(pr, ux, uz, theta, theta_lat, rho_heating, rho_cp, ev,
                 ev_cmax, ev_alpha, ev_timestep, evg, theta_prev, dt,
                 ev_field, ev_out, heating_adiabatic, heating_dissipation,
                 eta_fun, rho_ref, phases, heating_scale, k_fun, H_fun, uz_mesh,
                 rho_cp_fun, alpha_rho_fun, ux_mesh) =
    SemQuadEnergyCfg(pr, ux, uz, theta, theta_lat, rho_heating, rho_cp, ev,
                     ev_cmax, ev_alpha, ev_timestep, evg, theta_prev, dt,
                     ev_field, ev_out, heating_adiabatic, heating_dissipation,
                     eta_fun, rho_ref, phases, heating_scale, k_fun, H_fun,
                     uz_mesh, rho_cp_fun, alpha_rho_fun, ux_mesh, nothing,
                     :galerkin, :anelastic)

SemQuadEnergyCfg(pr, ux, uz, theta, theta_lat, rho_heating, rho_cp, ev,
                 ev_cmax, ev_alpha, ev_timestep, evg, theta_prev, dt,
                 ev_field, ev_out, heating_adiabatic, heating_dissipation,
                 eta_fun, rho_ref, phases, heating_scale, k_fun, H_fun, uz_mesh,
                 rho_cp_fun, alpha_rho_fun, ux_mesh, dissipation_fun) =
    SemQuadEnergyCfg(pr, ux, uz, theta, theta_lat, rho_heating, rho_cp, ev,
                     ev_cmax, ev_alpha, ev_timestep, evg, theta_prev, dt,
                     ev_field, ev_out, heating_adiabatic, heating_dissipation,
                     eta_fun, rho_ref, phases, heating_scale, k_fun, H_fun,
                     uz_mesh, rho_cp_fun, alpha_rho_fun, ux_mesh, dissipation_fun,
                     :galerkin, :anelastic)

SemQuadEnergyCfg(pr, ux, uz, theta, theta_lat, rho_heating, rho_cp, ev,
                 ev_cmax, ev_alpha, ev_timestep, evg, theta_prev, dt,
                 ev_field, ev_out, heating_adiabatic, heating_dissipation,
                 eta_fun, rho_ref, phases, heating_scale, k_fun, H_fun, uz_mesh,
                 rho_cp_fun, alpha_rho_fun, ux_mesh, dissipation_fun, advection) =
    SemQuadEnergyCfg(pr, ux, uz, theta, theta_lat, rho_heating, rho_cp, ev,
                     ev_cmax, ev_alpha, ev_timestep, evg, theta_prev, dt,
                     ev_field, ev_out, heating_adiabatic, heating_dissipation,
                     eta_fun, rho_ref, phases, heating_scale, k_fun, H_fun,
                     uz_mesh, rho_cp_fun, alpha_rho_fun, ux_mesh, dissipation_fun,
                     advection, :anelastic)

# Shared physical gradient helper for density-weighted ALE transport (`V2-P0-08`).
@inline function _rho_grad_at(rho_fun::Function, g::AbstractGeometry,
                              x::Float64, y::Float64)::Tuple{Float64,Float64}
    hd = 1.0e-7
    if g isa CartesianBox
        xc = clamp(x, 0.0, g.Lx); yc = clamp(y, 0.0, 1.0)
        xp = min(xc + hd, g.Lx); xm = max(xc - hd, 0.0)
        yp = min(yc + hd, 1.0); ym = max(yc - hd, 0.0)
        drx = (Float64(rho_fun(xp, yc)) - Float64(rho_fun(xm, yc))) / (xp - xm)
        dry = (Float64(rho_fun(xc, yp)) - Float64(rho_fun(xc, ym))) / (yp - ym)
        return (drx, dry)
    end
    inv_2h = 0.5 / hd
    drx = (Float64(rho_fun(x + hd, y)) - Float64(rho_fun(x - hd, y))) * inv_2h
    dry = (Float64(rho_fun(x, y + hd)) - Float64(rho_fun(x, y - hd))) * inv_2h
    return (drx, dry)
end

function _semquad_energy_buf_alloc(nleaf::Int, nv::Int, N::Int)
    IM = Int[]; JM = Int[]; VM = Float64[]
    sizehint!(IM, nv * nv * nleaf)
    sizehint!(JM, nv * nv * nleaf)
    sizehint!(VM, nv * nv * nleaf)
    IK = Int[]; JK = Int[]; VK = Float64[]
    sizehint!(IK, nv * nv * nleaf)
    sizehint!(JK, nv * nv * nleaf)
    sizehint!(VK, nv * nv * nleaf)
    IC = Int[]; JC = Int[]; VC = Float64[]
    sizehint!(IC, nv * nv * nleaf)
    sizehint!(JC, nv * nv * nleaf)
    sizehint!(VC, nv * nv * nleaf)
    scr = SemQuadEnergyScratch(zeros(Float64, nv), zeros(Float64, nv),
                               zeros(Float64, nv), zeros(Float64, nv, nv),
                               zeros(Float64, nv, nv), zeros(Float64, nv, nv))
    return SemQuadEnergyBuf(IM, JM, VM, IK, JK, VK, IC, JC, VC,
                            zeros(Float64, N), scr)
end

# Pool of energy-assembly buffers, keyed by the local block size `nv` (S4/S15
# workspace rule: the owner creates the scratch once, the loop reuses it).  At
# p=2 and 10 000 leaves one acquisition `sizehint!`s nine arrays to 810 000
# entries = 58.3 MB; without the pool that capacity was allocated and dropped on
# *every* `assemble_semquad_energy` call (~58 MB of garbage per energy step).
# `_SEMQUAD_ENERGY_BUF_USED` is the per-assembly cursor: `assemble_threads > 1`
# hands one buffer to each contiguous block, so the blocks never share scratch.
# Buffers are `empty!`ed and re-`sizehint!`ed on acquisition, so a smaller tree
# reuses the larger capacity and the COO order is the pushing order, as before
# (bitwise identical assembly).  At most four distinct `nv` keys are kept.
const _SEMQUAD_ENERGY_BUF_CACHE = Dict{Int,Vector{SemQuadEnergyBuf}}()
const _SEMQUAD_ENERGY_BUF_USED = Ref(0)

function _semquad_energy_buf(nleaf::Int, nv::Int, N::Int)
    ctx = current_context()
    cache = ctx.energy_buf_cache
    length(cache) > 4 && empty!(cache)
    pool = get!(() -> SemQuadEnergyBuf[], cache, nv)
    idx = ctx.energy_buf_used[] + 1
    if idx > length(pool)
        push!(pool, _semquad_energy_buf_alloc(nleaf, nv, N))
    end
    ctx.energy_buf_used[] = idx
    buf = pool[idx]
    cap = nv * nv * nleaf
    empty!(buf.IM); sizehint!(buf.IM, cap)
    empty!(buf.JM); sizehint!(buf.JM, cap)
    empty!(buf.VM); sizehint!(buf.VM, cap)
    empty!(buf.IK); sizehint!(buf.IK, cap)
    empty!(buf.JK); sizehint!(buf.JK, cap)
    empty!(buf.VK); sizehint!(buf.VK, cap)
    empty!(buf.IC); sizehint!(buf.IC, cap)
    empty!(buf.JC); sizehint!(buf.JC, cap)
    empty!(buf.VC); sizehint!(buf.VC, cap)
    resize!(buf.F, N)
    fill!(buf.F, 0.0)
    return buf
end

