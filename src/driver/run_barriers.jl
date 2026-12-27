# Stage W2: top-level VEP trial-stress return-mapping helpers (kept top-level
# to avoid nested closure compile blowup inside `_run_semquad_simulation`).
function _vep_eta_bounds(pr::Params, mm::Union{Nothing,MaterialModel})
    inv_ref = 1.0 / pr.eta_ref
    if mm !== nothing
        emin = Inf
        emax = -Inf
        for s in mm.materials
            isfinite(s.eta_min) && (emin = min(emin, s.eta_min))
            isfinite(s.eta_max) && (emax = max(emax, s.eta_max))
        end
        lo = isfinite(emin) ? emin * inv_ref :
             (isfinite(pr.eta_min) ? pr.eta_min * inv_ref : -Inf)
        hi = isfinite(emax) ? emax * inv_ref :
             (isfinite(pr.eta_max) ? pr.eta_max * inv_ref : Inf)
        return (lo, hi)
    end
    return (isfinite(pr.eta_min) ? pr.eta_min * inv_ref : -Inf,
            isfinite(pr.eta_max) ? pr.eta_max * inv_ref : Inf)
end

function _vep_yield_at(pr::Params, mm::Union{Nothing,MaterialModel},
                       sq::SemQuad, cf::Union{Nothing,Vector{Vector{Float64}}},
                       nm::Int, lvs::Set{NTuple{3,Int}},
                       x::Float64, y::Float64, h::Float64,
                       pq::Float64, chiv::Float64)
    inv_ref = 1.0 / pr.eta_ref
    pq_law = pq * pr.eta_ref
    if mm !== nothing
        w = _eval_mm_weights(sq, cf, x, y, lvs, nm)
        ty, ed = _material_mix_yield_stress(mm, w, pq_law, h, chiv)
        return (isfinite(ty) ? ty * inv_ref : Inf, ed * inv_ref)
    end
    ty = semquad_yield_stress(pq_law, h, chiv, pr)
    return (isfinite(ty) ? ty * inv_ref : Inf, pr.yield_damper * inv_ref)
end

function _vep_yield_nodes(sq::SemQuad, sp::Union{SemQuad,SemDGP}, pr::Params,
                          cur_geom::AbstractGeometry,
                          pv::Vector{Float64},
                          chi_v::Union{Nothing,Vector{Float64}},
                          mm::Union{Nothing,MaterialModel},
                          cf::Union{Nothing,Vector{Vector{Float64}}},
                          nm::Int, lvs::Set{NTuple{3,Int}})
    N = sq.N
    is_box = cur_geom isa CartesianBox
    ty_nodes = Vector{Float64}(undef, N)
    dm_nodes = Vector{Float64}(undef, N)
    @inbounds for g in 1:N
        x, y = sq.coords[g]
        h = is_box ? y : height(cur_geom, x, y)
        pq = _semquad_eval_at(sp, pv, x, y, lvs)
        cv = chi_v === nothing ? 0.0 : chi_v[g]
        ty, dm = _vep_yield_at(pr, mm, sq, cf, nm, lvs, x, y, h, pq, cv)
        ty_nodes[g] = ty
        dm_nodes[g] = dm
    end
    return ty_nodes, dm_nodes
end

function _vep_pure_viscous_fn(sq::SemQuad, pr::Params,
                              cur_geom::AbstractGeometry,
                              th::Vector{Float64},
                              ux::Vector{Float64}, uz::Vector{Float64},
                              mm::Union{Nothing,MaterialModel},
                              cf::Union{Nothing,Vector{Vector{Float64}}},
                              nm::Int, grain_d::Union{Nothing,Vector{Float64}},
                              comp_eta_active::Bool,
                              log_deta_C_vec::Vector{Float64},
                              lvs::Set{NTuple{3,Int}};
                              melt_model::Union{Nothing,KatzMeltingModel}=nothing,
                              melt_phi::Union{Nothing,Vector{Float64}}=nothing,
                              tp_alpha_melt::Float64=0.0,
                              tp_phi::Union{Nothing,Vector{Float64}}=nothing)
    is_box = cur_geom isa CartesianBox
    mulf = pr.eta_multiplier
    inv_ref = 1.0 / pr.eta_ref
    inv_d0 = 1.0 / pr.grain_d0
    dmin = pr.grain_min; dmax = pr.grain_max
    has_melt = melt_model !== nothing && melt_model.alpha_melt > 0.0 && melt_phi !== nothing
    has_tp_melt = tp_alpha_melt > 0.0 && tp_phi !== nothing
    return (x, y) -> begin
        h = is_box ? y : height(cur_geom, x, y)
        T = (is_box ? semquad_base_T(pr, y) : semquad_base_T(pr, cur_geom, x, y)) +
            _semquad_eval_at(sq, th, x, y, lvs)
        dr = grain_d === nothing ? 1.0 :
             clamp(_semquad_eval_at(sq, grain_d, x, y, lvs), dmin, dmax) * inv_d0
        e = if mm !== nothing
            ed = semquad_strain_rate_at(sq, ux, uz, x, y, lvs)
            w = _eval_mm_weights(sq, cf, x, y, lvs, nm)
            _material_mix_viscous_eta(mm, w, T, h, ed; d_ratio=dr)
        elseif pr.eta_law === :composite
            ed = semquad_strain_rate_at(sq, ux, uz, x, y, lvs)
            eta_composite_at(T, ed, h, pr; d_ratio=dr)[1]
        else
            eta_at(T, h, pr)[1]
        end
        mulf === nothing || (e *= mulf(x, y))
        if comp_eta_active && cf !== nothing
            ex = 0.0
            @inbounds for m in eachindex(log_deta_C_vec)
                log_deta_C_vec[m] == 0.0 && continue
                ex += log_deta_C_vec[m] * clamp(_semquad_eval_at(sq, cf[m], x, y, lvs), 0.0, 1.0)
            end
            e *= exp(ex)
        end
        if has_melt
            e *= eta_melt_factor(melt_model::KatzMeltingModel,
                                 _semquad_eval_at(sq, melt_phi::Vector{Float64}, x, y, lvs))
        end
        if has_tp_melt
            e *= exp(-tp_alpha_melt * clamp(_semquad_eval_at(sq, tp_phi::Vector{Float64}, x, y, lvs), 0.0, 1.0))
        end
        if (comp_eta_active || has_melt || has_tp_melt) &&
           (isfinite(pr.eta_min) || isfinite(pr.eta_max))
            e = clamp(e, pr.eta_min, pr.eta_max)
        end
        e * inv_ref
    end
end

function _vep_flow_closures(sq::SemQuad, sp::Union{SemQuad,SemDGP}, pr::Params,
                            cur_geom::AbstractGeometry,
                            ux::Vector{Float64}, uz::Vector{Float64},
                            pv::Vector{Float64},
                            chi_v::Union{Nothing,Vector{Float64}},
                            txx::Vector{Float64}, tyy::Vector{Float64},
                            txy::Vector{Float64}, dt::Float64,
                            eta_visc_fn::Function, G_val,
                            mm::Union{Nothing,MaterialModel},
                            cf::Union{Nothing,Vector{Vector{Float64}}},
                            nm::Int, lvs::Set{NTuple{3,Int}})
    is_box = cur_geom isa CartesianBox
    emin, emax = _vep_eta_bounds(pr, mm)
    corot = pr.maxwell_corot_load
    use_exact = pr.maxwell_corotation === :exact
    eta_v_nodes = _nodal_eta(eta_visc_fn, sq)
    G_nodes = G_val isa Function ? Float64[G_val(x, y) for (x, y) in sq.coords] : G_val
    ty_nodes, dm_nodes = _vep_yield_nodes(sq, sp, pr, cur_geom, pv, chi_v,
                                          mm, cf, nm, lvs)
    st = vep_nodal_state(sq, ux, uz, txx, tyy, txy, eta_v_nodes, G_nodes, dt,
                         ty_nodes; eta_damper=dm_nodes, eta_min=emin,
                         eta_max=emax, corotate=corot,
                         corotation=pr.maxwell_corotation)
    eta_vep_fn = (x, y) -> begin
        h = is_box ? y : height(cur_geom, x, y)
        ev = eta_visc_fn(x, y)::Float64
        Gq = G_val isa Function ? Float64(G_val(x, y)) : Float64(G_val)
        eh_xx, eh_yy, eh_xy, wxy, _ = _semquad_ehat_spin_at(sq, ux, uz, x, y, lvs)
        t_xx = _semquad_eval_at(sq, txx, x, y, lvs)
        t_yy = _semquad_eval_at(sq, tyy, x, y, lvs)
        t_xy = _semquad_eval_at(sq, txy, x, y, lvs)
        if corot
            t_xx, t_yy, t_xy = use_exact ?
                maxwell_stress_corotate_exact(t_xx, t_yy, t_xy, wxy, dt) :
                maxwell_stress_corotate(t_xx, t_yy, t_xy, wxy, dt)
        end
        pq = _semquad_eval_at(sp, pv, x, y, lvs)
        cv = chi_v === nothing ? 0.0 : _semquad_eval_at(sq, chi_v, x, y, lvs)
        ty, dm = _vep_yield_at(pr, mm, sq, cf, nm, lvs, x, y, h, pq, cv)
        vep_return_map(eh_xx, eh_yy, eh_xy, t_xx, t_yy, t_xy,
                       ev, Gq, dt, ty; eta_damper=dm,
                       eta_min=emin, eta_max=emax).eta_vep
    end
    return eta_vep_fn, (st.el_xx, st.el_yy, st.el_xy)
end

function _vep_newton_factories(sq::SemQuad, sp::Union{SemQuad,SemDGP}, pr::Params,
                               cur_geom::AbstractGeometry,
                               txx::Vector{Float64}, tyy::Vector{Float64},
                               txy::Vector{Float64}, dt::Float64, G_val,
                               mm::Union{Nothing,MaterialModel},
                               cf::Union{Nothing,Vector{Vector{Float64}}},
                               nm::Int, grain_d::Union{Nothing,Vector{Float64}},
                               comp_eta_active::Bool,
                               log_deta_C_vec::Vector{Float64},
                               lvs::Set{NTuple{3,Int}};
                               chi_frozen::Union{Nothing,Vector{Float64}}=nothing,
                               melt_model::Union{Nothing,KatzMeltingModel}=nothing,
                               melt_phi::Union{Nothing,Vector{Float64}}=nothing)
    is_box = cur_geom isa CartesianBox
    emin, emax = _vep_eta_bounds(pr, mm)
    corot = pr.maxwell_corot_load
    use_exact = pr.maxwell_corotation === :exact
    mulf = pr.eta_multiplier
    inv_ref = 1.0 / pr.eta_ref
    inv_d0 = 1.0 / pr.grain_d0
    dmin = pr.grain_min; dmax = pr.grain_max
    has_melt = melt_model !== nothing && melt_model.alpha_melt > 0.0 && melt_phi !== nothing
    has_weak = weak_active(pr) || (mm !== nothing && _model_has_weak(mm))
    has_prev_tau = !(all(iszero, txx) && all(iszero, tyy) && all(iszero, txy))
    N = sq.N
    make_eta = (th, uf, pf, cv) -> begin
        uxv = uf[1:N]; uzv = uf[(N + 1):(2N)]
        pv_use = pf === nothing ? zeros(Float64, sp.N) : pf
        cv_eff = cv === nothing ? chi_frozen : cv
        eta_v = _vep_pure_viscous_fn(sq, pr, cur_geom, th, uxv, uzv,
                                     mm, cf, nm, grain_d,
                                     comp_eta_active, log_deta_C_vec, lvs;
                                     melt_model=melt_model, melt_phi=melt_phi)
        eta_vep, _ = _vep_flow_closures(sq, sp, pr, cur_geom, uxv, uzv,
                                        pv_use, cv_eff, txx, tyy, txy, dt,
                                        eta_v, G_val, mm, cf, nm, lvs)
        # Exact viscous helper matching `_vep_pure_viscous_fn` (including clamp).
        _eval_ev = (x::Float64, y::Float64, h::Float64, Tq::Float64, ed::Float64) -> begin
            dr = grain_d === nothing ? 1.0 :
                 clamp(_semquad_eval_at(sq, grain_d, x, y, lvs), dmin, dmax) * inv_d0
            e = if mm !== nothing
                w = _eval_mm_weights(sq, cf, x, y, lvs, nm)
                _material_mix_viscous_eta(mm, w, Tq, h, ed; d_ratio=dr)
            elseif pr.eta_law === :composite
                eta_composite_at(Tq, ed, h, pr; d_ratio=dr)[1]
            else
                eta_at(Tq, h, pr)[1]
            end
            mulf === nothing || (e *= mulf(x, y))
            if comp_eta_active && cf !== nothing
                ex = 0.0
                @inbounds for m in eachindex(log_deta_C_vec)
                    log_deta_C_vec[m] == 0.0 && continue
                    ex += log_deta_C_vec[m] * clamp(_semquad_eval_at(sq, cf[m], x, y, lvs), 0.0, 1.0)
                end
                e *= exp(ex)
            end
            if has_melt
                e *= eta_melt_factor(melt_model::KatzMeltingModel,
                                     _semquad_eval_at(sq, melt_phi::Vector{Float64}, x, y, lvs))
            end
            if (comp_eta_active || has_melt) && (isfinite(pr.eta_min) || isfinite(pr.eta_max))
                e = clamp(e, pr.eta_min, pr.eta_max)
            end
            e * inv_ref
        end
        _eval_vep_state = (x::Float64, y::Float64, h::Float64) -> begin
            Gq = G_val isa Function ? Float64(G_val(x, y)) : Float64(G_val)
            eh_xx, eh_yy, eh_xy, wxy, _ = _semquad_ehat_spin_at(sq, uxv, uzv, x, y, lvs)
            if has_prev_tau
                t0_xx = _semquad_eval_at(sq, txx, x, y, lvs)
                t0_yy = _semquad_eval_at(sq, tyy, x, y, lvs)
                t0_xy = _semquad_eval_at(sq, txy, x, y, lvs)
                if corot
                    t_xx, t_yy, t_xy = use_exact ?
                        maxwell_stress_corotate_exact(t0_xx, t0_yy, t0_xy, wxy, dt) :
                        maxwell_stress_corotate(t0_xx, t0_yy, t0_xy, wxy, dt)
                else
                    t_xx, t_yy, t_xy = t0_xx, t0_yy, t0_xy
                end
            else
                t0_xx = 0.0; t0_yy = 0.0; t0_xy = 0.0
                t_xx = 0.0; t_yy = 0.0; t_xy = 0.0
            end
            pq = _semquad_eval_at(sp, pv_use, x, y, lvs)
            chiv = cv_eff === nothing ? 0.0 : _semquad_eval_at(sq, cv_eff, x, y, lvs)
            ty, dm = _vep_yield_at(pr, mm, sq, cf, nm, lvs, x, y, h, pq, chiv)
            (Gq, eh_xx, eh_yy, eh_xy, wxy, t0_xx, t0_yy, t0_xy, t_xx, t_yy, t_xy, pq, chiv, ty, dm)
        end
        dT_f = (x, y) -> begin
            xf = Float64(x); yf = Float64(y)
            h = is_box ? yf : height(cur_geom, xf, yf)
            Tq = (is_box ? semquad_base_T(pr, yf) : semquad_base_T(pr, cur_geom, xf, yf)) +
                 _semquad_eval_at(sq, th, xf, yf, lvs)
            ed = (mm !== nothing || pr.eta_law === :composite) ?
                 semquad_strain_rate_at(sq, uxv, uzv, xf, yf, lvs) : 0.0
            hT = 1.0e-6
            ev_p = _eval_ev(xf, yf, h, Tq + hT, ed)
            ev_m = _eval_ev(xf, yf, h, Tq - hT, ed)
            ev_p == ev_m && return 0.0
            Gq, eh_xx, eh_yy, eh_xy, _, _, _, _, t_xx, t_yy, t_xy, _, _, ty, dm =
                _eval_vep_state(xf, yf, h)
            ep = vep_return_map(eh_xx, eh_yy, eh_xy, t_xx, t_yy, t_xy,
                                ev_p, Gq, dt, ty; eta_damper=dm,
                                eta_min=emin, eta_max=emax).eta_vep
            em = vep_return_map(eh_xx, eh_yy, eh_xy, t_xx, t_yy, t_xy,
                                ev_m, Gq, dt, ty; eta_damper=dm,
                                eta_min=emin, eta_max=emax).eta_vep
            (ep - em) / (2.0 * hT)
        end
        deta_eps_fun = (x, y, edot) -> begin
            xf = Float64(x); yf = Float64(y); edf = Float64(edot)
            h = is_box ? yf : height(cur_geom, xf, yf)
            Tq = (is_box ? semquad_base_T(pr, yf) : semquad_base_T(pr, cur_geom, xf, yf)) +
                 _semquad_eval_at(sq, th, xf, yf, lvs)
            Gq, eh_xx, eh_yy, eh_xy, _, _, _, _, t_xx, t_yy, t_xy, _, _, ty, dm =
                _eval_vep_state(xf, yf, h)
            he = max(1.0e-7 * max(edf, 1.0e-6), 1.0e-12)
            e_lo = max(edf - he, 0.0)
            e_hi = edf + he
            e_hi <= e_lo && return 0.0
            ed_cur = semquad_strain_rate_at(sq, uxv, uzv, xf, yf, lvs)
            if ed_cur > 1.0e-30
                s_hi = e_hi / ed_cur
                s_lo = e_lo / ed_cur
                eh_p_xx = eh_xx * s_hi; eh_p_yy = eh_yy * s_hi; eh_p_xy = eh_xy * s_hi
                eh_m_xx = eh_xx * s_lo; eh_m_yy = eh_yy * s_lo; eh_m_xy = eh_xy * s_lo
            else
                eh_p_xx = e_hi; eh_p_yy = -e_hi; eh_p_xy = 0.0
                eh_m_xx = e_lo; eh_m_yy = -e_lo; eh_m_xy = 0.0
            end
            ev_p = _eval_ev(xf, yf, h, Tq, e_hi)
            ev_m = _eval_ev(xf, yf, h, Tq, e_lo)
            ep = vep_return_map(eh_p_xx, eh_p_yy, eh_p_xy, t_xx, t_yy, t_xy,
                                ev_p, Gq, dt, ty; eta_damper=dm,
                                eta_min=emin, eta_max=emax).eta_vep
            em = vep_return_map(eh_m_xx, eh_m_yy, eh_m_xy, t_xx, t_yy, t_xy,
                                ev_m, Gq, dt, ty; eta_damper=dm,
                                eta_min=emin, eta_max=emax).eta_vep
            (ep - em) / (e_hi - e_lo)
        end
        dp_fun = (x, y, edot, pq) -> begin
            xf = Float64(x); yf = Float64(y); pqf = Float64(pq)
            h = is_box ? yf : height(cur_geom, xf, yf)
            ev = Float64(eta_v(xf, yf))
            Gq, eh_xx, eh_yy, eh_xy, _, _, _, _, t_xx, t_yy, t_xy, _, chiv, _, _ =
                _eval_vep_state(xf, yf, h)
            hp = max(1.0e-6 * max(abs(pqf), 1.0), 1.0e-8)
            ty_p, dm_p = _vep_yield_at(pr, mm, sq, cf, nm, lvs, xf, yf, h, pqf + hp, chiv)
            ty_m, dm_m = _vep_yield_at(pr, mm, sq, cf, nm, lvs, xf, yf, h, pqf - hp, chiv)
            ep = vep_return_map(eh_xx, eh_yy, eh_xy, t_xx, t_yy, t_xy,
                                ev, Gq, dt, ty_p; eta_damper=dm_p,
                                eta_min=emin, eta_max=emax).eta_vep
            em = vep_return_map(eh_xx, eh_yy, eh_xy, t_xx, t_yy, t_xy,
                                ev, Gq, dt, ty_m; eta_damper=dm_m,
                                eta_min=emin, eta_max=emax).eta_vep
            (ep - em) / (2.0 * hp)
        end
        dchi_fun = has_weak ? ((x, y, edot) -> begin
            xf = Float64(x); yf = Float64(y)
            h = is_box ? yf : height(cur_geom, xf, yf)
            chiv = cv_eff === nothing ? 0.0 : _semquad_eval_at(sq, cv_eff, xf, yf, lvs)
            (chiv <= 0.0 || chiv >= 1.0) && return 0.0
            hc = 1.0e-5
            c_lo = max(chiv - hc, 0.0)
            c_hi = min(chiv + hc, 1.0)
            c_hi <= c_lo && return 0.0
            ev = Float64(eta_v(xf, yf))
            Gq, eh_xx, eh_yy, eh_xy, _, _, _, _, t_xx, t_yy, t_xy, pq, _, _, _ =
                _eval_vep_state(xf, yf, h)
            ty_p, dm_p = _vep_yield_at(pr, mm, sq, cf, nm, lvs, xf, yf, h, pq, c_hi)
            ty_m, dm_m = _vep_yield_at(pr, mm, sq, cf, nm, lvs, xf, yf, h, pq, c_lo)
            ep = vep_return_map(eh_xx, eh_yy, eh_xy, t_xx, t_yy, t_xy,
                                ev, Gq, dt, ty_p; eta_damper=dm_p,
                                eta_min=emin, eta_max=emax).eta_vep
            em = vep_return_map(eh_xx, eh_yy, eh_xy, t_xx, t_yy, t_xy,
                                ev, Gq, dt, ty_m; eta_damper=dm_m,
                                eta_min=emin, eta_max=emax).eta_vep
            (ep - em) / (c_hi - c_lo)
        end) : nothing
        # Exact non-collinear + spin correction to `d(eta_vep)/du [du]` minus
        # the scalar `deta_eps_fun * ded_sc` term already assembled by `Kgeo`.
        # Uses element-local `(eh_xx, eh_yy, exz, wxy, ed_u, tr_u)` directly so
        # no redundant tree searches occur inside the GMRES matvec loop.
        deta_u_corr_fun = (x::Float64, y::Float64,
                           eh_xx::Float64, eh_yy::Float64, eh_xy::Float64,
                           wxy::Float64, ed_cur::Float64, tr_u::Float64,
                           deh_xx::Float64, deh_yy::Float64, deh_xy::Float64,
                           dwxy::Float64, ded_sc::Float64, tr_du::Float64) -> begin
            dmag = max(abs(deh_xx), abs(deh_yy), abs(deh_xy), abs(dwxy), abs(ded_sc))
            dmag == 0.0 && return 0.0
            # With zero prior stress and divergence-free (u, du), `ehat == eps`
            # and there is neither spin dependence nor non-collinearity with tau^n.
            if !has_prev_tau &&
               abs(tr_u) <= 1.0e-12 * max(ed_cur, 1.0) &&
               abs(tr_du) <= 1.0e-12 * max(dmag, 1.0)
                return 0.0
            end
            h = is_box ? y : height(cur_geom, x, y)
            Tq = (is_box ? semquad_base_T(pr, y) : semquad_base_T(pr, cur_geom, x, y)) +
                 _semquad_eval_at(sq, th, x, y, lvs)
            Gq = G_val isa Function ? Float64(G_val(x, y)) : Float64(G_val)
            if has_prev_tau
                t0_xx = _semquad_eval_at(sq, txx, x, y, lvs)
                t0_yy = _semquad_eval_at(sq, tyy, x, y, lvs)
                t0_xy = _semquad_eval_at(sq, txy, x, y, lvs)
                if corot
                    t_xx, t_yy, t_xy = use_exact ?
                        maxwell_stress_corotate_exact(t0_xx, t0_yy, t0_xy, wxy, dt) :
                        maxwell_stress_corotate(t0_xx, t0_yy, t0_xy, wxy, dt)
                else
                    t_xx, t_yy, t_xy = t0_xx, t0_yy, t0_xy
                end
            else
                t0_xx = 0.0; t0_yy = 0.0; t0_xy = 0.0
                t_xx = 0.0; t_yy = 0.0; t_xy = 0.0
            end
            pq = _semquad_eval_at(sp, pv_use, x, y, lvs)
            chiv = cv_eff === nothing ? 0.0 : _semquad_eval_at(sq, cv_eff, x, y, lvs)
            ty, dm = _vep_yield_at(pr, mm, sq, cf, nm, lvs, x, y, h, pq, chiv)
            h_u = 1.0e-7 * max(ed_cur, 1.0e-3) / dmag
            ed_p = max(ed_cur + h_u * ded_sc, 0.0)
            ed_m = max(ed_cur - h_u * ded_sc, 0.0)
            ev_p = _eval_ev(x, y, h, Tq, ed_p)
            ev_m = _eval_ev(x, y, h, Tq, ed_m)
            if has_prev_tau && corot && dwxy != 0.0
                tp_xx, tp_yy, tp_xy = use_exact ?
                    maxwell_stress_corotate_exact(t0_xx, t0_yy, t0_xy, wxy + h_u * dwxy, dt) :
                    maxwell_stress_corotate(t0_xx, t0_yy, t0_xy, wxy + h_u * dwxy, dt)
                tm_xx, tm_yy, tm_xy = use_exact ?
                    maxwell_stress_corotate_exact(t0_xx, t0_yy, t0_xy, wxy - h_u * dwxy, dt) :
                    maxwell_stress_corotate(t0_xx, t0_yy, t0_xy, wxy - h_u * dwxy, dt)
            else
                tp_xx, tp_yy, tp_xy = t_xx, t_yy, t_xy
                tm_xx, tm_yy, tm_xy = t_xx, t_yy, t_xy
            end
            ep = vep_return_map(eh_xx + h_u * deh_xx, eh_yy + h_u * deh_yy,
                                eh_xy + h_u * deh_xy, tp_xx, tp_yy, tp_xy,
                                ev_p, Gq, dt, ty; eta_damper=dm,
                                eta_min=emin, eta_max=emax).eta_vep
            em = vep_return_map(eh_xx - h_u * deh_xx, eh_yy - h_u * deh_yy,
                                eh_xy - h_u * deh_xy, tm_xx, tm_yy, tm_xy,
                                ev_m, Gq, dt, ty; eta_damper=dm,
                                eta_min=emin, eta_max=emax).eta_vep
            deta_full = (ep - em) / (2.0 * h_u)
            deta_kgeo = 0.0
            if ed_cur > 0.0 && ded_sc != 0.0
                he = max(1.0e-7 * max(ed_cur, 1.0e-6), 1.0e-12)
                e_lo = max(ed_cur - he, 0.0)
                e_hi = ed_cur + he
                if e_hi > e_lo
                    s_hi = e_hi / ed_cur
                    s_lo = e_lo / ed_cur
                    ev_kh = _eval_ev(x, y, h, Tq, e_hi)
                    ev_kl = _eval_ev(x, y, h, Tq, e_lo)
                    ekp = vep_return_map(eh_xx * s_hi, eh_yy * s_hi, eh_xy * s_hi,
                                         t_xx, t_yy, t_xy, ev_kh, Gq, dt, ty;
                                         eta_damper=dm, eta_min=emin, eta_max=emax).eta_vep
                    ekm = vep_return_map(eh_xx * s_lo, eh_yy * s_lo, eh_xy * s_lo,
                                         t_xx, t_yy, t_xy, ev_kl, Gq, dt, ty;
                                         eta_damper=dm, eta_min=emin, eta_max=emax).eta_vep
                    deta_kgeo = ((ekp - ekm) / (e_hi - e_lo)) * ded_sc
                end
            end
            deta_full - deta_kgeo
        end
        return (eta_vep, dT_f, deta_eps_fun, dp_fun, dchi_fun, deta_u_corr_fun)
    end
    make_elastic = has_prev_tau ? ((th, uf, pf, cv) -> begin
        uxv = uf[1:N]; uzv = uf[(N + 1):(2N)]
        pv_use = pf === nothing ? zeros(Float64, sp.N) : pf
        cv_eff = cv === nothing ? chi_frozen : cv
        eta_v = _vep_pure_viscous_fn(sq, pr, cur_geom, th, uxv, uzv,
                                     mm, cf, nm, grain_d,
                                     comp_eta_active, log_deta_C_vec, lvs;
                                     melt_model=melt_model, melt_phi=melt_phi)
        eta_v_nodes = _nodal_eta(eta_v, sq)
        G_nodes = G_val isa Function ? Float64[G_val(x, y) for (x, y) in sq.coords] : G_val
        ty_nodes, dm_nodes = _vep_yield_nodes(sq, sp, pr, cur_geom, pv_use, cv_eff,
                                              mm, cf, nm, lvs)
        st = vep_nodal_state(sq, uxv, uzv, txx, tyy, txy, eta_v_nodes, G_nodes, dt,
                             ty_nodes; eta_damper=dm_nodes, eta_min=emin,
                             eta_max=emax, corotate=corot,
                             corotation=pr.maxwell_corotation)
        return (st.el_xx, st.el_yy, st.el_xy)
    end) : nothing
    return make_eta, make_elastic
end

function _vep_tracer_yield_fn(sq::SemQuad, sp::Union{SemQuad,SemDGP}, pr::Params,
                              cur_geom::AbstractGeometry,
                              pv::Vector{Float64},
                              chi_v::Union{Nothing,Vector{Float64}},
                              mm::Union{Nothing,MaterialModel},
                              cf::Union{Nothing,Vector{Vector{Float64}}},
                              nm::Int, lvs::Set{NTuple{3,Int}})
    is_box = cur_geom isa CartesianBox
    return (x, y) -> begin
        h = is_box ? y : height(cur_geom, x, y)
        pq = _semquad_eval_at(sp, pv, x, y, lvs)
        cv = chi_v === nothing ? 0.0 : _semquad_eval_at(sq, chi_v, x, y, lvs)
        _vep_yield_at(pr, mm, sq, cf, nm, lvs, x, y, h, pq, cv)[1]
    end
end

function _vep_tracer_damper_fn(sq::SemQuad, sp::Union{SemQuad,SemDGP}, pr::Params,
                               cur_geom::AbstractGeometry,
                               pv::Vector{Float64},
                               chi_v::Union{Nothing,Vector{Float64}},
                               mm::Union{Nothing,MaterialModel},
                               cf::Union{Nothing,Vector{Vector{Float64}}},
                               nm::Int, lvs::Set{NTuple{3,Int}})
    mm === nothing && return pr.yield_damper / pr.eta_ref
    is_box = cur_geom isa CartesianBox
    return (x, y) -> begin
        h = is_box ? y : height(cur_geom, x, y)
        pq = _semquad_eval_at(sp, pv, x, y, lvs)
        cv = chi_v === nothing ? 0.0 : _semquad_eval_at(sq, chi_v, x, y, lvs)
        _vep_yield_at(pr, mm, sq, cf, nm, lvs, x, y, h, pq, cv)[2]
    end
end

@noinline _ss_pN(ss::SemStokes)::Int = ss.sp.N

@noinline function _ss_eval_p(ss::SemStokes, pv::Vector{Float64},
                              x::Float64, y::Float64,
                              leaves::Set{NTuple{3,Int}})::Float64
    return _semquad_eval_at(ss.sp, pv, x, y, leaves)
end

@noinline function _ss_eta_at_vel(sq::SemQuad, th::Vector{Float64},
                                  ux::Vector{Float64}, uz::Vector{Float64},
                                  pv::Vector{Float64}, ss::SemStokes,
                                  chi::Union{Nothing,Vector{Float64}},
                                  x::Float64, y::Float64, pr::Params,
                                  leaves::Set{NTuple{3,Int}})::Float64
    return semquad_eta_at(sq, th, ux, uz, pv, ss.sp, chi, x, y, pr, leaves)
end

@noinline function _ss_eta_at_edot(sq::SemQuad, th::Vector{Float64},
                                   edot::Vector{Float64}, pv::Vector{Float64},
                                   ss::SemStokes,
                                   chi::Union{Nothing,Vector{Float64}},
                                   x::Float64, y::Float64, pr::Params,
                                   leaves::Set{NTuple{3,Int}})::Float64
    return semquad_eta_at(sq, th, edot, pv, ss.sp, chi, x, y, pr, leaves)
end

@noinline function _ss_solve_weakening(sq::SemQuad, ss::SemStokes, qt::Quadtree,
                                       pr::Params, chi::Vector{Float64},
                                       chi_prev::Vector{Float64},
                                       theta_new::Vector{Float64},
                                       ux::Vector{Float64}, uz::Vector{Float64},
                                       pv::Vector{Float64},
                                       dt::Float64, dt_prev::Float64,
                                       firststep::Bool;
                                       advection::Symbol=:galerkin,
                                       chi_src::Union{Nothing,Vector{Float64}}=nothing,
                                       ux_mesh::Union{Nothing,Vector{Float64}}=nothing,
                                       uz_mesh::Union{Nothing,Vector{Float64}}=nothing,
                                       weak_ev::Float64=0.0,
                                       weak_ev_cmax::Float64=0.052,
                                       material_model::Union{Nothing,MaterialModel}=nothing,
                                       comp_fields::Union{Nothing,Vector{Vector{Float64}}}=nothing,
                                       grain_d::Union{Nothing,Vector{Float64}}=nothing)
    return solve_semquad_weakening(sq, ss.sp, qt, pr, chi, chi_prev, theta_new,
                                   ux, uz, pv, dt, dt_prev, firststep;
                                   advection=advection, chi_src=chi_src,
                                   ux_mesh=ux_mesh, uz_mesh=uz_mesh,
                                   weak_ev=weak_ev, weak_ev_cmax=weak_ev_cmax,
                                   material_model=material_model,
                                   comp_fields=comp_fields, grain_d=grain_d)
end

@noinline function _ss_advance_tracer_plastic!(swarm::TracerSwarm, sq::SemQuad,
                                               ss::SemStokes,
                                               ux::Vector{Float64},
                                               uz::Vector{Float64},
                                               pv::Vector{Float64},
                                               theta::Vector{Float64},
                                               pr::Params, dt::Float64;
                                               material_model=nothing,
                                               nthreads::Int=1)
    return advance_tracer_plastic_strain!(swarm, sq, ss.sp, ux, uz, pv,
                                          theta, pr, dt;
                                          material_model=material_model,
                                          nthreads=nthreads)
end

@noinline function _ss_vep_yield_nodes(sq::SemQuad, ss::SemStokes, pr::Params,
                                       cur_geom::AbstractGeometry,
                                       pv::Vector{Float64},
                                       chi_v::Union{Nothing,Vector{Float64}},
                                       mm::Union{Nothing,MaterialModel},
                                       cf::Union{Nothing,Vector{Vector{Float64}}},
                                       nm::Int, lvs::Set{NTuple{3,Int}})
    return _vep_yield_nodes(sq, ss.sp, pr, cur_geom, pv, chi_v, mm, cf, nm, lvs)
end

@noinline function _ss_vep_flow_closures(sq::SemQuad, ss::SemStokes, pr::Params,
                                         cur_geom::AbstractGeometry,
                                         ux::Vector{Float64}, uz::Vector{Float64},
                                         pv::Vector{Float64},
                                         chi_v::Union{Nothing,Vector{Float64}},
                                         txx::Vector{Float64}, tyy::Vector{Float64},
                                         txy::Vector{Float64}, dt::Float64,
                                         eta_visc_fn::Function, G_val,
                                         mm::Union{Nothing,MaterialModel},
                                         cf::Union{Nothing,Vector{Vector{Float64}}},
                                         nm::Int, lvs::Set{NTuple{3,Int}})
    return _vep_flow_closures(sq, ss.sp, pr, cur_geom, ux, uz, pv, chi_v,
                              txx, tyy, txy, dt, eta_visc_fn, G_val, mm, cf, nm, lvs)
end

@noinline function _ss_vep_newton_factories(sq::SemQuad, ss::SemStokes, pr::Params,
                                            cur_geom::AbstractGeometry,
                                            txx::Vector{Float64}, tyy::Vector{Float64},
                                            txy::Vector{Float64}, dt::Float64, G_val,
                                            mm::Union{Nothing,MaterialModel},
                                            cf::Union{Nothing,Vector{Vector{Float64}}},
                                            nm::Int, grain_d::Union{Nothing,Vector{Float64}},
                                            comp_eta_active::Bool,
                                            log_deta_C_vec::Vector{Float64},
                                            lvs::Set{NTuple{3,Int}};
                                            chi_frozen::Union{Nothing,Vector{Float64}}=nothing,
                                            melt_model::Union{Nothing,KatzMeltingModel}=nothing,
                                            melt_phi::Union{Nothing,Vector{Float64}}=nothing)
    return _vep_newton_factories(sq, ss.sp, pr, cur_geom, txx, tyy, txy, dt, G_val,
                                 mm, cf, nm, grain_d, comp_eta_active, log_deta_C_vec, lvs;
                                 chi_frozen=chi_frozen, melt_model=melt_model, melt_phi=melt_phi)
end

@noinline function _ss_vep_tracer_yield_fn(sq::SemQuad, ss::SemStokes, pr::Params,
                                           cur_geom::AbstractGeometry,
                                           pv::Vector{Float64},
                                           chi_v::Union{Nothing,Vector{Float64}},
                                           mm::Union{Nothing,MaterialModel},
                                           cf::Union{Nothing,Vector{Vector{Float64}}},
                                           nm::Int, lvs::Set{NTuple{3,Int}})
    return _vep_tracer_yield_fn(sq, ss.sp, pr, cur_geom, pv, chi_v, mm, cf, nm, lvs)
end

@noinline function _ss_vep_tracer_damper_fn(sq::SemQuad, ss::SemStokes, pr::Params,
                                            cur_geom::AbstractGeometry,
                                            pv::Vector{Float64},
                                            chi_v::Union{Nothing,Vector{Float64}},
                                            mm::Union{Nothing,MaterialModel},
                                            cf::Union{Nothing,Vector{Vector{Float64}}},
                                            nm::Int, lvs::Set{NTuple{3,Int}})
    return _vep_tracer_damper_fn(sq, ss.sp, pr, cur_geom, pv, chi_v, mm, cf, nm, lvs)
end

function _make_vep_dissipation_fn(sq::SemQuad, sp::Union{SemQuad,SemDGP},
                                  pr::Params, cur_geom::AbstractGeometry,
                                  pv::Vector{Float64},
                                  chi_v::Union{Nothing,Vector{Float64}},
                                  txx::Vector{Float64}, tyy::Vector{Float64},
                                  txy::Vector{Float64}, dt::Float64,
                                  eta_v_fn::Function, G_val,
                                  vep_rm_active::Bool,
                                  mm::Union{Nothing,MaterialModel},
                                  cf::Union{Nothing,Vector{Vector{Float64}}},
                                  nm::Int, lvs::Set{NTuple{3,Int}})
    is_box = cur_geom isa CartesianBox
    corot = pr.maxwell_corot_load
    use_exact = pr.maxwell_corotation === :exact
    # Snapshot start-of-step stress/state so post-step in-place stress advances
    # (`tau^n -> tau^{n+1}`) never mutate diagnostics (`V2-P0-12`).
    txx_s = copy(txx)
    tyy_s = copy(tyy)
    txy_s = copy(txy)
    pv_s = vep_rm_active ? copy(pv) : pv
    chi_s = (vep_rm_active && chi_v !== nothing) ? copy(chi_v) : chi_v
    function _vep_diss_fn(x::Float64, y::Float64,
                          duxdx::Float64, duxdz::Float64,
                          duzdx::Float64, duzdz::Float64,
                          ephi::Float64=0.0)::Float64
        ev = Float64(eta_v_fn(x, y))
        Gq = G_val isa Function ? Float64(G_val(x, y)) : Float64(G_val)
        tr = duxdx + duzdz + ephi
        eh_xx = duxdx - tr / 3.0
        eh_yy = duzdz - tr / 3.0
        eh_xy = 0.5 * (duxdz + duzdx)
        t_xx = _semquad_eval_at(sq, txx_s, x, y, lvs)
        t_yy = _semquad_eval_at(sq, tyy_s, x, y, lvs)
        t_xy = _semquad_eval_at(sq, txy_s, x, y, lvs)
        if corot
            wxy = 0.5 * (duxdz - duzdx)
            t_xx, t_yy, t_xy = use_exact ?
                maxwell_stress_corotate_exact(t_xx, t_yy, t_xy, wxy, dt) :
                maxwell_stress_corotate(t_xx, t_yy, t_xy, wxy, dt)
        end
        if vep_rm_active
            h = is_box ? y : height(cur_geom, x, y)
            pq = _semquad_eval_at(sp, pv_s, x, y, lvs)
            cv = chi_s === nothing ? 0.0 : _semquad_eval_at(sq, chi_s, x, y, lvs)
            ty, dm = _vep_yield_at(pr, mm, sq, cf, nm, lvs, x, y, h, pq, cv)
            return vep_dissipation(eh_xx, eh_yy, eh_xy, t_xx, t_yy, t_xy,
                                   ev, Gq, dt, ty; eta_damper=dm).phi_irr
        else
            return vep_dissipation(eh_xx, eh_yy, eh_xy, t_xx, t_yy, t_xy,
                                   ev, Gq, dt, Inf).phi_irr
        end
    end
    return _vep_diss_fn
end

@noinline function _ss_make_vep_dissipation_fn(sq::SemQuad, ss::SemStokes,
                                               pr::Params,
                                               cur_geom::AbstractGeometry,
                                               pv::Vector{Float64},
                                               chi_v::Union{Nothing,Vector{Float64}},
                                               txx::Vector{Float64},
                                               tyy::Vector{Float64},
                                               txy::Vector{Float64},
                                               dt::Float64,
                                               eta_v_fn::Function, G_val,
                                               vep_rm_active::Bool,
                                               mm::Union{Nothing,MaterialModel},
                                               cf::Union{Nothing,Vector{Vector{Float64}}},
                                               nm::Int, lvs::Set{NTuple{3,Int}})
    return _make_vep_dissipation_fn(sq, ss.sp, pr, cur_geom, pv, chi_v,
                                    txx, tyy, txy, dt, eta_v_fn, G_val,
                                    vep_rm_active, mm, cf, nm, lvs)
end
