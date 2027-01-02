const _AnnularNuGeom = Union{PolarAnnulus,AxisymmetricShell,FreeSurfaceAnnulus}

@noinline function _w5_cmb_mean_flux(g::AbstractGeometry, pr::Params,
                                     sq::SemQuad, theta::Vector{Float64},
                                     Nub::Float64)::Float64
    if g isa _AnnularNuGeom
        bot_ref = semquad_base_wall_refs(pr, g)[1]
        if isfinite(Nub) && bot_ref > 0.0
            return Nub * bot_ref
        end
        sideb = nu_wall_sides(g)[1]
        kf = pr.k_fun === nothing ? ((x, y) -> 1.0) : pr.k_fun
        sb, wb = _semquad_wall_flux_k(g, sq, theta, sideb, pr, kf)
        return sb / wb
    end
    if !(g isa CartesianBox) && !isfinite(Nub)
        sideb = nu_wall_sides(g)[1]
        kf = pr.k_fun === nothing ? ((x, y) -> 1.0) : pr.k_fun
        sb, wb = _semquad_wall_flux_k(g, sq, theta, sideb, pr, kf)
        return sb / wb
    end
    return Nub
end

# Resolve the nodal porosity field for `KatzMeltingModel.alpha_melt` viscosity
# weakening without indexing `st.comp_fields[0]` when Eulerian Katz melting is
# paired with `TwoPhaseModel` (+ optional `comp_ev_fields`/`dg_fields`), and
# without double-applying melt weakening when `TwoPhaseModel.alpha_melt > 0`
# already weakens viscosity on the same Eulerian `st.porosity` field (`V6-P0-09`).
@inline function _driver_melt_phi_for_eta(cfg::_SimConfig, st::_SimLoopState,
                                          tp_alpha_loc::Float64=0.0)
    cfg.melt_active || return nothing
    (cfg.melt_model::KatzMeltingModel).alpha_melt > 0.0 || return nothing
    if st.melt_idx_phi > 0 && st.comp_fields !== nothing
        return st.comp_fields[st.melt_idx_phi]
    end
    if st.porosity !== nothing && tp_alpha_loc <= 0.0
        return (cfg.maxpic > 1 && st.porosity_iter !== nothing) ?
               (0.5 .* (st.porosity .+ st.porosity_iter)) :
               (st.porosity::Vector{Float64})
    end
    return nothing
end

@noinline function _w5_preview_melting(
        swarm::TracerSwarm, sq::SemQuad, qt::Quadtree, pr::Params,
        cur_g::AbstractGeometry, theta::Vector{Float64}, dt::Float64,
        mm::KatzMeltingModel, sc::MantleScales, X_H2O_def::Float64,
        idx_dep::Int, idx_phi::Int, idx_h2o::Union{Nothing,Int},
        lvs::Set{NTuple{3,Int}}, tracer_projection::Symbol, nthreads::Int)
    np = length(swarm.x)
    F_eq = Vector{Float64}(undef, np)
    is_box = cur_g isa CartesianBox
    nt = _par_thread_count(nthreads, np)
    if nt == 1
        ew_s = SemQuadEvalWork(sq.p + 1)
        @inbounds for k in 1:np
            xk = swarm.x[k]; yk = swarm.y[k]
            lf = swarm.leaf[k]
            thk = (lf in lvs) ? _semquad_eval_at_leaf!(ew_s, sq, theta, xk, yk, lf) :
                  _semquad_eval_at(sq, theta, xk, yk, lvs)
            h = is_box ? yk : height(cur_g, xk, yk)
            Tb = is_box ? semquad_base_T(pr, h) : semquad_base_T(pr, cur_g, xk, yk)
            xh = idx_h2o === nothing ? X_H2O_def : max(swarm.C[idx_h2o, k], 0.0)
            F_eq[k] = nondim_melt_state(mm, sc, pr, Tb + thk, h; X_H2O=xh).F
        end
    else
        _par_for_chunks!(np, nt) do _, rng
            local ew_t = SemQuadEvalWork(sq.p + 1)
            @inbounds for k in rng
                xk = swarm.x[k]; yk = swarm.y[k]
                lf = swarm.leaf[k]
                thk = (lf in lvs) ? _semquad_eval_at_leaf!(ew_t, sq, theta, xk, yk, lf) :
                      _semquad_eval_at(sq, theta, xk, yk, lvs)
                h = is_box ? yk : height(cur_g, xk, yk)
                Tb = is_box ? semquad_base_T(pr, h) : semquad_base_T(pr, cur_g, xk, yk)
                xh = idx_h2o === nothing ? X_H2O_def : max(swarm.C[idx_h2o, k], 0.0)
                F_eq[k] = nondim_melt_state(mm, sc, pr, Tb + thk, h; X_H2O=xh).F
            end
        end
    end
    dF_gen = Vector{Float64}(undef, np)
    any_melt = false
    @inbounds for k in 1:np
        df = max(F_eq[k] - swarm.C[idx_dep, k], 0.0)
        dF_gen[k] = df
        df > 0.0 && (any_melt = true)
    end
    if !any_melt || mm.L_melt <= 0.0 || dt <= 0.0
        return F_eq, nothing
    end
    c_lat = -(mm.L_melt / (sc.cp * sc.dT)) / dt
    H_p = Vector{Float64}(undef, np)
    @inbounds for k in 1:np
        H_p[k] = c_lat * dF_gen[k]
    end
    H_nodal = project_tracer_property_to_semquad(swarm, H_p, sq, qt;
                                                 method=tracer_projection,
                                                 nthreads=nthreads)
    return F_eq, H_nodal
end

# Stage X3: Eulerian Katz (2003) decompression-melting source coupled to
# TwoPhaseModel porosity and volatile (`X_H2O`) fields (no tracers required).
@noinline function _w5_preview_melting_eulerian(
        sq::SemQuad, pr::Params, cur_g::AbstractGeometry,
        theta::Vector{Float64}, depletion::Vector{Float64},
        volatile::Union{Nothing,Vector{Float64}}, dt::Float64,
        mm::KatzMeltingModel, sc::MantleScales, X_H2O_def::Float64)
    N = sq.N
    is_box = cur_g isa CartesianBox
    gamma_nodal = zeros(Float64, N)
    any_melt = false
    inv_dt = dt > 0.0 ? (1.0 / dt) : 0.0
    @inbounds for i in 1:N
        xi, yi = sq.coords[i]
        h = is_box ? yi : height(cur_g, xi, yi)
        Tb = is_box ? semquad_base_T(pr, h) : semquad_base_T(pr, cur_g, xi, yi)
        xh = volatile === nothing ? X_H2O_def : max(volatile[i], 0.0)
        F_eq = nondim_melt_state(mm, sc, pr, Tb + theta[i], h; X_H2O=xh).F
        df = max(F_eq - clamp(depletion[i], 0.0, 1.0), 0.0)
        if df > 0.0 && inv_dt > 0.0
            gamma_nodal[i] = df * inv_dt
            any_melt = true
        end
    end
    if !any_melt
        return nothing, nothing
    end
    H_nodal = if mm.L_melt > 0.0
        c_lat = -(mm.L_melt / (sc.cp * sc.dT))
        Float64[c_lat * gamma_nodal[i] for i in 1:N]
    else
        nothing
    end
    return gamma_nodal, H_nodal
end

@noinline function _w5_commit_melting!(swarm::TracerSwarm,
                                       sq::SemQuad,
                                       F_eq::Vector{Float64},
                                       mm::KatzMeltingModel,
                                       idx_dep::Int, idx_phi::Int)
    dep_v = view(swarm.C, idx_dep, :)
    phi_v = view(swarm.C, idx_phi, :)
    dF_gen, dF_ext = update_melt_depletion!(dep_v, phi_v, F_eq; phi_max=mm.phi_max)
    np = length(F_eq)
    np == 0 && return 0.0, 0.0
    sw_w = swarm.w
    w_tot = 0.0
    s_gen = 0.0
    s_ext = 0.0
    @inbounds for k in 1:np
        wk = sw_w[k]
        w_tot += wk
        s_gen += wk * dF_gen[k]
        s_ext += wk * dF_ext[k]
    end
    if w_tot > 0.0
        inv_w = 1.0 / w_tot
        return s_gen * inv_w, s_ext * inv_w
    end
    inv_n = 1.0 / np
    return sum(dF_gen) * inv_n, sum(dF_ext) * inv_n
end

@noinline function _w5_with_melt_H(pr_t::Params, sq::SemQuad,
                                   H_nodal::Vector{Float64},
                                   lvs::Set{NTuple{3,Int}},
                                   heating_scale::Float64)
    H_orig = pr_t.H_fun
    H_const = pr_t.H * heating_scale
    H_fn = H_orig === nothing ?
           ((x, y) -> H_const + _semquad_eval_at(sq, H_nodal, x, y, lvs)) :
           ((x, y) -> Float64(H_orig(x, y)) + _semquad_eval_at(sq, H_nodal, x, y, lvs))
    return _copy_params(pr_t; H_fun=H_fn)
end

function _eval_mm_weights(sq::SemQuad,
                          comp_fields::Union{Nothing,Vector{Vector{Float64}}},
                          x::Float64, y::Float64,
                          leaves::Set{NTuple{3,Int}}, nmat::Int)
    w = Vector{Float64}(undef, nmat)
    if comp_fields === nothing
        fill!(w, 0.0)
        w[1] = 1.0
        return w
    end
    nc = length(comp_fields)
    cvals = Vector{Float64}(undef, nc)
    @inbounds for m in 1:nc
        cvals[m] = _semquad_eval_at(sq, comp_fields[m], x, y, leaves)
    end
    return material_weights!(w, cvals, nmat)
end

# Stage W1: top-level helpers for 2-D multi-lithology ThermoTable driving and
# initial_refine composite AMR (kept top-level to avoid nested closure / Box
# compile-time blowup inside `_run_semquad_simulation`, V3-BUG-017).
function _make_mm_thermo_buoy(mm_loc::MaterialModel, sq_loc::SemQuad,
                              cf_loc::Union{Nothing,Vector{Vector{Float64}}},
                              nm_loc::Int, pr_loc::Params,
                              cur_g::AbstractGeometry,
                              th_vec::Vector{Float64},
                              lvs::Set{NTuple{3,Int}})
    sc = mm_loc.scale::MantleScales
    rmul = pr_loc.rho_multiplier
    is_box = cur_g isa CartesianBox
    c_buoy = -pr_loc.Ra / (sc.rho0 * sc.alpha * sc.dT)
    c_dth = -pr_loc.Ra / (sc.rho0 * sc.alpha)
    buoy_fn = (x, y) -> begin
        h = is_box ? y : height(cur_g, x, y)
        T_nd = (is_box ? semquad_base_T(pr_loc, h) :
                semquad_base_T(pr_loc, cur_g, x, y)) +
               _semquad_eval_at(sq_loc, th_vec, x, y, lvs)
        Tk, Pp = _mm_thermo_TP(pr_loc, mm_loc, T_nd, h)
        w = _eval_mm_weights(sq_loc, cf_loc, x, y, lvs, nm_loc)
        mix = material_mix_thermo(mm_loc, w, Tk, Pp)
        rho_ref_si = _mm_thermo_ref_rho(pr_loc, is_box ? nothing : cur_g,
                                        mm_loc, x, y, h, Pp)
        val = c_buoy * (mix.rho - rho_ref_si)
        rmul === nothing ? val : val * rmul(x, y)
    end
    dbuoy_fn = (x, y) -> begin
        h = is_box ? y : height(cur_g, x, y)
        T_nd = (is_box ? semquad_base_T(pr_loc, h) :
                semquad_base_T(pr_loc, cur_g, x, y)) +
               _semquad_eval_at(sq_loc, th_vec, x, y, lvs)
        Tk, Pp = _mm_thermo_TP(pr_loc, mm_loc, T_nd, h)
        w = _eval_mm_weights(sq_loc, cf_loc, x, y, lvs, nm_loc)
        mix = material_mix_thermo(mm_loc, w, Tk, Pp)
        val = c_dth * mix.drho_dT
        rmul === nothing ? val : val * rmul(x, y)
    end
    return buoy_fn, dbuoy_fn
end

function _make_mm_thermo_energy(mm_loc::MaterialModel, sq_loc::SemQuad,
                                cf_loc::Union{Nothing,Vector{Vector{Float64}}},
                                nm_loc::Int, pr_loc::Params,
                                cur_g::AbstractGeometry,
                                lvs::Set{NTuple{3,Int}})
    sc = mm_loc.scale::MantleScales
    is_box = cur_g isa CartesianBox
    inv_rcp0 = 1.0 / (sc.rho0 * sc.cp)
    inv_ra0 = 1.0 / (sc.rho0 * sc.alpha)
    rcp_fn = (x, y, Tq) -> begin
        h = is_box ? y : height(cur_g, x, y)
        Tk, Pp = _mm_thermo_TP(pr_loc, mm_loc, Tq, h)
        w = _eval_mm_weights(sq_loc, cf_loc, x, y, lvs, nm_loc)
        material_mix_thermo(mm_loc, w, Tk, Pp).rho_cp * inv_rcp0
    end
    ar_fn = (x, y, Tq) -> begin
        h = is_box ? y : height(cur_g, x, y)
        Tk, Pp = _mm_thermo_TP(pr_loc, mm_loc, Tq, h)
        w = _eval_mm_weights(sq_loc, cf_loc, x, y, lvs, nm_loc)
        mix = material_mix_thermo(mm_loc, w, Tk, Pp)
        (mix.rho * mix.alpha) * inv_ra0
    end
    return rcp_fn, ar_fn
end

@noinline function _step_G_fun(cfg::_SimConfig, st::_SimLoopState,
                               lvs::Set{NTuple{3,Int}})
    cfg.pr.G_fun !== nothing && return cfg.pr.G_fun
    if cfg.has_mm && _model_has_G(cfg.material_model)
        mm_loc = cfg.material_model
        cf_loc = st.comp_fields
        sq_loc = st.sq
        nm_loc = cfg.mm_nmat
        return (x, y) -> material_mix_G(mm_loc,
                                        _eval_mm_weights(sq_loc, cf_loc, x, y,
                                                         lvs, nm_loc))
    end
    return nothing
end

@noinline function _step_pr_with_mm(cfg::_SimConfig, st::_SimLoopState,
                                    pr_t::Params, lvs::Set{NTuple{3,Int}})
    cfg.has_mm || return pr_t
    need_k = pr_t.k_fun === nothing && _model_has_var_k(cfg.material_model)
    need_H = pr_t.H_fun === nothing && _model_has_var_H(cfg.material_model)
    (!need_k && !need_H) && return pr_t
    mm_loc = cfg.material_model
    cf_loc = st.comp_fields
    sq_loc = st.sq
    nm_loc = cfg.mm_nmat
    k_fn = need_k ?
           ((x, y) -> material_mix_k(mm_loc,
                                     _eval_mm_weights(sq_loc, cf_loc, x, y,
                                                      lvs, nm_loc))) :
           pr_t.k_fun
    H_base = pr_t.H
    H_fn = need_H ?
           ((x, y) -> H_base + material_mix_H(mm_loc,
                                              _eval_mm_weights(sq_loc, cf_loc, x, y,
                                                               lvs, nm_loc))) :
           pr_t.H_fun
    return _with_kH_params(pr_t, k_fn, H_fn)
end
