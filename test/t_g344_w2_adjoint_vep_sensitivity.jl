# Campaign W, Stage W2: Adjoint VEP Chain Rules, Maxwell/VEP Sensitivity & Revolve Stepper (G344)
#
# Verifies every defect in Round 4 Audit Compact Fix Pack 2:
#   (a) V4-P0-05: `semquad_maxwell_vep_step_factories` `:return_mapping` `dp_vep_fn` / `dc_vep_fn`
#       propagate `+ v.g_eta_v * dp_m` and `+ v.g_eta_v * dc_m` even when `yield_phi == 0`
#       (`dty_dp == 0`) or `weak_active(pr) == false` (`dc_m !== nothing`).
#   (b) V4-P0-06a: Exact analytical `:eta_field` nodal material-viscosity sensitivity under
#       Maxwell `:split` and VEP `:return_mapping` (with `Di > 0` VEP dissipation, elastic
#       load, and `dPhi_dtau` stress advance), across steady, transient, and Revolve solvers,
#       on both `CartesianBox` and mapped `PolarAnnulus`.
#   (c) V4-P0-06b: Exact `:H` internal-heating sensitivity under Maxwell `:split` and VEP
#       `:return_mapping` WITHOUT `make_eta_for_pr`, matching both `make_eta_for_pr` and
#       centered finite differences on `CartesianBox` and `PolarAnnulus`.
#   (d) V4-P1-12: `solve_semquad_adjoint_revolve` custom `step_forward` under weakening and
#       Maxwell/VEP rejects incompatible signatures/returns with crisp `ArgumentError` and
#       reproduces default Revolve gradients to `< 1e-11` when upgraded.

using Test
using LinearAlgebra
using Printf
using QuaST

@inline function _w2_taylor_check(f::Function, g_dot::Float64;
                                  eps_list=(2.0e-4, 1.0e-4, 5.0e-5),
                                  fd_eps::Float64=1.0e-6)
    f0 = f(0.0)
    g_fd = (f(fd_eps) - f(-fd_eps)) / (2.0 * fd_eps)
    rel_g = abs(g_dot - g_fd) / max(abs(g_fd), abs(g_dot), 1.0e-12)
    r_vals = [abs(f(e) - f0 - e * g_dot) for e in eps_list]
    ords = [log2(r_vals[k] / max(r_vals[k + 1], 1.0e-30)) for k in 1:(length(r_vals) - 1)]
    return (rel_g=rel_g, g_fd=g_fd, ords=ords, r_vals=r_vals)
end

function _w2_make_eta_expT(sq::SemQuad, pr::Params, lvs::Set{NTuple{3,Int}};
                           delta_eta::Union{Nothing,Vector{Float64}}=nothing)
    g = sq.geom
    is_box = g isa CartesianBox
    return (th, uf, pf=nothing, ch=nothing) -> begin
        th_at = (x, y) -> QuaST._semquad_eval_at(sq, th, x, y, lvs)
        de_at = delta_eta === nothing ? nothing :
                ((x, y) -> QuaST._semquad_eval_at(sq, delta_eta, x, y, lvs))
        ef = (x, y) -> begin
            h = is_box ? y : height(g, x, y)
            Tb = is_box ? semquad_base_T(pr, y) : semquad_base_T(pr, g, x, y)
            v = eta_at(Tb + th_at(x, y), h, pr)[1]
            de_at === nothing ? v : (v + de_at(x, y))
        end
        dT = (x, y) -> begin
            h = is_box ? y : height(g, x, y)
            Tb = is_box ? semquad_base_T(pr, y) : semquad_base_T(pr, g, x, y)
            deta_dT_at(Tb + th_at(x, y), h, pr)
        end
        return (ef, dT, nothing)
    end
end

# Pressure- and weakening-dependent viscous base `make_eta_mat` with exact analytical
# `(ef, dT, de, dp, dc)` derivatives:
#   eta_m(T, p, chi) = eta_0 * exp(-b_T * T + b_p * p_eff - b_c * chi)
function _w2_make_eta_mat_pc(sq::SemQuad, sp::Union{SemQuad,SemDGP}, pr::Params,
                             lvs::Set{NTuple{3,Int}}, plvs::Set{NTuple{3,Int}};
                             b_T::Float64=1.5, b_p::Float64=1.5e-4, b_c::Float64=0.45)
    g = sq.geom
    is_box = g isa CartesianBox
    return (th, uf, pf=nothing, ch=nothing) -> begin
        pf_u = pf === nothing ? zeros(Float64, sp.N) : pf
        th_at = (x, y) -> QuaST._semquad_eval_at(sq, th, x, y, lvs)
        p_at = (x, y) -> QuaST._semquad_eval_at(sp, pf_u, x, y, plvs)
        c_at = (x, y) -> ch === nothing ? 0.0 : QuaST._semquad_eval_at(sq, ch, x, y, lvs)
        val = (x, y, pq, cv) -> begin
            Tb = is_box ? semquad_base_T(pr, y) : semquad_base_T(pr, g, x, y)
            T = Tb + th_at(x, y)
            # Soft clamp exponent to keep viscosity bounded & smooth
            exp(clamp(-b_T * (T - 0.5) + b_p * pq - b_c * cv, -4.0, 4.0))
        end
        ef = (x, y) -> val(x, y, p_at(x, y), c_at(x, y))
        dT = (x, y) -> -b_T * ef(x, y)
        dp = (x, y, ed, pq) -> b_p * val(x, y, pq, c_at(x, y))
        dc = (x, y, ed) -> -b_c * ef(x, y)
        return (ef, dT, nothing, dp, dc)
    end
end

function _w2_fwd_traj(ss::SemStokes, qt::Quadtree, pr::Params,
                      th0::Vector{Float64}, dts::Vector{Float64},
                      make_eta::Function;
                      chi0::Union{Nothing,Vector{Float64}}=nothing,
                      txx0::Union{Nothing,Vector{Float64}}=nothing,
                      tyy0::Union{Nothing,Vector{Float64}}=nothing,
                      txy0::Union{Nothing,Vector{Float64}}=nothing,
                      tol::Float64=1.0e-12, maxit::Int=25)
    N = ss.su.N; Np = ss.sp.N
    is_wk = weak_active(pr)
    is_ve = (pr.shear_modulus > 0.0 || pr.G_fun !== nothing)
    th_nm1 = copy(th0); th_n = copy(th0)
    ch_nm1 = is_wk ? copy(chi0 === nothing ? zeros(N) : chi0) : nothing
    ch_n = ch_nm1 === nothing ? nothing : copy(ch_nm1)
    tx_n = is_ve ? copy(txx0 === nothing ? zeros(N) : txx0) : nothing
    ty_n = is_ve ? copy(tyy0 === nothing ? zeros(N) : tyy0) : nothing
    tz_n = is_ve ? copy(txy0 === nothing ? zeros(N) : txy0) : nothing
    ux = zeros(N); uz = zeros(N); pv = zeros(Np)
    lvs = Set(qt.leaves)
    traj = Any[]
    for k in eachindex(dts)
        dt_k = dts[k]
        dt_p = k == 1 ? dt_k : dts[k - 1]
        mv = is_ve ? QuaST.semquad_maxwell_vep_step_factories(
            ss, qt, pr, tx_n, ty_n, tz_n, dt_k, make_eta; leaves=lvs) : nothing
        mk_eff = mv === nothing ? make_eta : mv.make_eta_eff
        r = semquad_step_newton(ss, qt, pr, th_nm1, th_n, ux, uz, pv, mk_eff;
                                dt=dt_k, dt_prev=dt_p, firststep=(k == 1),
                                chi=ch_n, chi_n=ch_n, chi_nm1=ch_nm1,
                                make_elastic=(mv === nothing ? nothing : mv.make_elastic),
                                make_dissipation=(mv === nothing ? nothing : mv.make_dissipation),
                                tol=tol, maxit=maxit, linear=:direct)
        r.converged || error("W2 forward step $k failed (res=$(r.res))")
        ch_out = is_wk ? r.chi : nothing
        tx1 = nothing; ty1 = nothing; tz1 = nothing
        if mv !== nothing
            tx1, ty1, tz1 = mv.advance_stress(r.theta, r.ux, r.uz, r.pv, ch_out)
        end
        push!(traj, (theta=r.theta, ux=r.ux, uz=r.uz, pv=r.pv, dt=dt_k,
                     chi=ch_out, txx=tx1, tyy=ty1, txy=tz1))
        th_nm1 = th_n; th_n = r.theta
        ux = r.ux; uz = r.uz; pv = r.pv
        ch_nm1 = ch_n; ch_n = ch_out
        tx_n = tx1; ty_n = ty1; tz_n = tz1
    end
    return traj
end

@testset "G344 Campaign W Stage W2: Adjoint VEP Chain Rules, Sensitivity & Revolve" begin

    # =========================================================================
    # (a) V4-P0-05: VEP `:return_mapping` dp_vep_fn / dc_vep_fn propagate dp_m / dc_m
    # =========================================================================
    @testset "G344 (a) V4-P0-05 VEP return_mapping with pressure/weakening-dependent eta_m" begin
        qt = Quadtree(0; Lx=1.0, cells_x=3, cells_y=3)
        ss_c = make_semstokes(qt, 2)
        ss_d = make_semstokes(qt, 2; pressure=:discontinuous)
        sq = ss_c.su; N = sq.N; lvs = Set(qt.leaves)
        M = semquad_mass(sq)
        th0 = [0.10 * sinpi(y) * cospi(x) + 0.03 * sinpi(2y) for (x, y) in sq.coords]
        dir_th = [0.05 * sinpi(y) * cospi(2x) for (x, y) in sq.coords]
        for (i, (x, y)) in enumerate(sq.coords)
            (y <= 1.0e-12 || y >= 1.0 - 1.0e-12) && (th0[i] = 0.0; dir_th[i] = 0.0)
        end
        chi0 = [0.25 + 0.08 * sinpi(y) * cospi(x) for (x, y) in sq.coords]
        d_chi = [0.04 * cospi(x) * sinpi(y) + 0.015 for (x, y) in sq.coords]
        txx0 = [0.3 * sinpi(x) * sinpi(y) for (x, y) in sq.coords]
        tyy0 = [-0.3 * sinpi(x) * sinpi(y) for (x, y) in sq.coords]
        txy0 = [0.2 * cospi(x) * sinpi(y) for (x, y) in sq.coords]

        # Test BOTH `yield_phi = 0.0, weak_f = 1.0` (pure von Mises: dty_dp == 0,
        # weak_active == false, so ONLY `v.g_eta_v * dp_m` acts!)
        # AND `yield_phi = 0.25, weak_f = 0.5` (Drucker-Prager + active weakening:
        # both `v.g_tau_y * dty_d{p,chi}` and `v.g_eta_v * d{p,c}_m` act!).
        for (label, ss_use, ra_v, yphi, wk_f, dts) in (
                ("vonMises_pDep", ss_c, 1.5e3, 0.0, 1.0, [0.004]),
                ("DP_weak_pDep", ss_d, 2.5e3, 0.25, 0.5, [0.004, 0.004]))
            sp = ss_use.sp; Np = sp.N; plvs = Set(sp.leaves)
            is_wk = wk_f < 1.0
            pr = Params(; Ra=ra_v, eta_law=:expT, deta_T=1.5, bc=:free,
                        Di=0.1, heating_dissipation=true, heating_adiabatic=false,
                        shear_modulus=60.0, maxwell_corot_load=true,
                        maxwell_corotation=:linear, maxwell_vep=:return_mapping,
                        yield_c=0.35, yield_phi=yphi, yield_taumax=1.0e5,
                        yield_damper=0.1, eta_min=1.0e-3, eta_max=10.0,
                        weak_f=wk_f, weak_eps_ref=2.0, weak_mode=:rate)
            mk = _w2_make_eta_mat_pc(sq, sp, pr, lvs, plvs; b_T=1.5, b_p=1.5e-3, b_c=0.45)
            ch_use = is_wk ? chi0 : nothing
            tr = _w2_fwd_traj(ss_use, qt, pr, th0, dts, mk;
                              chi0=ch_use, txx0=txx0, tyy0=tyy0, txy0=txy0)
            stf = tr[end]

            # Exact `<Jv, w> == <v, J'w>` check on step 1
            st1 = tr[1]
            uf1 = vcat(st1.ux, st1.uz)
            mv1 = QuaST.semquad_maxwell_vep_step_factories(
                ss_use, qt, pr, txx0, tyy0, txy0, dts[1], mk; leaves=lvs)
            ctx1 = QuaST._semquad_step_residual_ctx(
                ss_use, qt, pr, th0, th0, st1.theta, uf1, st1.pv, mv1.make_eta_eff, lvs;
                dt=dts[1], dt_prev=dts[1], firststep=true,
                chi=st1.chi, chi_n=ch_use, chi_nm1=ch_use,
                make_elastic=mv1.make_elastic, make_elastic_adj=mv1.make_elastic_adj,
                make_dissipation=mv1.make_dissipation, make_dissipation_adj=mv1.make_dissipation_adj,
                use_mg=false)
            Mv = QuaST.buoyancy_mass_matrix(sq, pr)
            ntot = ctx1.nf + ctx1.nfp + ctx1.nt + (ctx1.weak ? ctx1.nw : 0)
            v = [sin(1.7 * k) for k in 1:ntot]
            w = [cos(1.1 * k) for k in 1:ntot]
            Jv = QuaST.semquad_step_jvp(ctx1, st1.theta, uf1, v, Mv; N=N, sq=sq, q=ss_use.q, pr=pr)
            Jtw = semquad_adjoint_jtvp(ctx1, st1.theta, uf1, w, Mv; N=N, sq=sq, q=ss_use.q, pr=pr)
            rel_dp = abs(dot(Jv, w) - dot(v, Jtw)) / max(abs(dot(Jv, w)), 1.0e-30)
            @test rel_dp < 1.0e-12

            # Multi-step transient adjoint Taylor O(eps^2) check
            z2N = zeros(2 * N); zP = zeros(Np); zN = zeros(N)
            nsteps = length(dts)
            d_u = [k == nsteps ? vcat(M * stf.ux, M * stf.uz) : z2N for k in 1:nsteps]
            d_p = [zP for _ in 1:nsteps]
            d_th = [k == nsteps ? (M * stf.theta) : zN for k in 1:nsteps]
            d_ch = is_wk ? [k == nsteps ? (M * stf.chi) : zN for k in 1:nsteps] : nothing
            d_tau = [k == nsteps ? (M * stf.txx, M * stf.tyy, M * stf.txy) : nothing for k in 1:nsteps]
            adj = solve_semquad_adjoint_transient(
                ss_use, qt, pr, th0, tr, mk, d_u, d_p, d_th;
                chi0=ch_use, dPhi_dchi_list=d_ch,
                txx0=txx0, tyy0=tyy0, txy0=txy0, dPhi_dtau_list=d_tau,
                linear=:direct, tol=1.0e-12)
            obj(th_in, ch_in) = begin
                t = _w2_fwd_traj(ss_use, qt, pr, th_in, dts, mk;
                                 chi0=ch_in, txx0=txx0, tyy0=tyy0, txy0=txy0)
                sf = t[end]
                val = 0.5 * (dot(sf.ux, M * sf.ux) + dot(sf.uz, M * sf.uz) +
                             dot(sf.theta, M * sf.theta) +
                             dot(sf.txx, M * sf.txx) + dot(sf.tyy, M * sf.tyy) + dot(sf.txy, M * sf.txy))
                is_wk && (val += 0.5 * dot(sf.chi, M * sf.chi))
                val
            end
            # Note: evaluate Taylor sweep along `-dir_th` for DP_weak_pDep so finite
            # `eps` stays on the smooth side of a nearby `tau_trial == tau_y` kink.
            sgn_d = is_wk ? -1.0 : 1.0
            tc_th = _w2_taylor_check(e -> obj(th0 .+ (sgn_d * e) .* dir_th, ch_use),
                                     sgn_d * dot(adj.grad_theta0, dir_th);
                                     eps_list=(1.0e-4, 5.0e-5, 2.5e-5), fd_eps=1.0e-6)
            @test tc_th.rel_g < 1.0e-6
            @test all(o -> o > 1.9, tc_th.ords)
            if is_wk
                tc_ch = _w2_taylor_check(e -> obj(th0, chi0 .+ e .* d_chi),
                                         dot(adj.grad_chi0, d_chi);
                                         eps_list=(1.0e-4, 5.0e-5, 2.5e-5), fd_eps=1.0e-6)
                @test tc_ch.rel_g < 1.0e-6
                @test all(o -> o > 1.9, tc_ch.ords)
            end
            @printf("G344(a) %s: rel_dp=%.2e rel_th=%.2e ords=%s\n",
                    label, rel_dp, tc_th.rel_g, string(round.(tc_th.ords; digits=2)))
        end
    end

    # =========================================================================
    # (b) V4-P0-06a: Exact `:eta_field` under Maxwell `:split` & VEP `:return_mapping`
    #     (transient, Revolve, steady; CartesianBox & PolarAnnulus)
    # =========================================================================
    @testset "G344 (b) V4-P0-06a :eta_field under Maxwell & VEP (box & PolarAnnulus)" begin
        # 1. CartesianBox: Maxwell `:split` (Q_2/Q_1) & VEP `:return_mapping` (SemDGP)
        qt = Quadtree(0; Lx=1.0, cells_x=3, cells_y=3)
        ss_c = make_semstokes(qt, 2)
        ss_d = make_semstokes(qt, 2; pressure=:discontinuous)
        sq = ss_c.su; N = sq.N; lvs = Set(qt.leaves)
        M = semquad_mass(sq)
        th0 = [0.10 * sinpi(y) * cospi(x) for (x, y) in sq.coords]
        for (i, (x, y)) in enumerate(sq.coords)
            (y <= 1.0e-12 || y >= 1.0 - 1.0e-12) && (th0[i] = 0.0)
        end
        txx0 = [2.5 * sinpi(x) * sinpi(y) for (x, y) in sq.coords]
        tyy0 = [-2.5 * sinpi(x) * sinpi(y) for (x, y) in sq.coords]
        txy0 = [1.8 * cospi(x) * sinpi(y) for (x, y) in sq.coords]
        d_eta = [0.12 * cospi(x) * sinpi(y) + 0.05 * sinpi(2x) * sinpi(y) + 0.03 for (x, y) in sq.coords]
        dts = [0.004, 0.004]

        for (label, ss, ra_v, vep_mode, tx_s, corot, yphi) in (
                ("Maxwell_split", ss_c, 1.5e3, :split, 0.8, :exact, 0.0),
                ("VEP_return_map", ss_d, 2.5e3, :return_mapping, 0.12, :linear, 0.25))
            Np = ss.sp.N
            pr = Params(; Ra=ra_v, eta_law=:expT, deta_T=2.0, bc=:free,
                        Di=0.1, heating_dissipation=true, heating_adiabatic=false,
                        shear_modulus=60.0, maxwell_corot_load=true,
                        maxwell_corotation=corot, maxwell_vep=vep_mode,
                        yield_c=0.35, yield_phi=yphi, yield_taumax=1.0e5,
                        yield_damper=0.1, eta_min=1.0e-3, eta_max=10.0)
            mk0 = _w2_make_eta_expT(sq, pr, lvs)
            tx0 = tx_s .* txx0; ty0 = tx_s .* tyy0; tz0 = tx_s .* txy0
            tr = _w2_fwd_traj(ss, qt, pr, th0, dts, mk0; txx0=tx0, tyy0=ty0, txy0=tz0)
            stf = tr[end]
            z2N = zeros(2 * N); zP = zeros(Np); zN = zeros(N)
            d_u = [z2N, vcat(M * stf.ux, M * stf.uz)]
            d_p = [zP, zP]
            d_th = [zN, M * stf.theta]
            d_tau = [nothing, (M * stf.txx, M * stf.tyy, M * stf.txy)]

            adj = solve_semquad_adjoint_transient(
                ss, qt, pr, th0, tr, mk0, d_u, d_p, d_th;
                txx0=tx0, tyy0=ty0, txy0=tz0, dPhi_dtau_list=d_tau,
                linear=:direct, tol=1.0e-12)
            g_eta_tr = semquad_sensitivity_gradient(
                ss, qt, pr, tr, adj.adjoints, mk0, :eta_field;
                theta0=th0, txx0=tx0, tyy0=ty0, txy0=tz0)

            rev = solve_semquad_adjoint_revolve(
                ss, qt, pr, th0, dts, mk0,
                (n, st) -> (n == 2 ? vcat(M * st.ux, M * st.uz) : z2N, zP,
                            n == 2 ? (M * st.theta) : zN,
                            n == 2 ? (M * st.txx, M * st.tyy, M * st.txy) : nothing);
                snaps=2, sens_params=[:eta_field], txx0=tx0, tyy0=ty0, txy0=tz0,
                tol=1.0e-12, newton_tol=1.0e-12)
            @test norm(g_eta_tr - rev.sens[:eta_field]) / max(norm(g_eta_tr), 1.0e-12) < 1.0e-11

            obj_eta(eps_v) = begin
                mk_e = _w2_make_eta_expT(sq, pr, lvs; delta_eta=(eps_v .* d_eta))
                t = _w2_fwd_traj(ss, qt, pr, th0, dts, mk_e; txx0=tx0, tyy0=ty0, txy0=tz0)
                sf = t[end]
                0.5 * (dot(sf.ux, M * sf.ux) + dot(sf.uz, M * sf.uz) +
                       dot(sf.theta, M * sf.theta) +
                       dot(sf.txx, M * sf.txx) + dot(sf.tyy, M * sf.tyy) + dot(sf.txy, M * sf.txy))
            end
            tc = _w2_taylor_check(obj_eta, dot(g_eta_tr, d_eta))
            @test tc.rel_g < 1.0e-6
            @test all(o -> o > 1.9, tc.ords)

            # Single-step steady adjoint `:eta_field` parity (including `dPhi_dtau` -> `mu_tau`!)
            st1 = tr[1]
            dPhi_tau1 = (M * st1.txx, M * st1.tyy, M * st1.txy)
            adj_st = solve_semquad_adjoint_steady(
                ss, qt, pr, st1.theta, st1.ux, st1.uz, st1.pv, mk0,
                vcat(M * st1.ux, M * st1.uz), zP, M * st1.theta;
                dt=dts[1], theta_n=th0, theta_nm1=th0, firststep=true,
                txx_n=tx0, tyy_n=ty0, txy_n=tz0, dPhi_dtau=dPhi_tau1,
                linear=:direct, tol=1.0e-12)
            g_eta_st = semquad_sensitivity_gradient(
                ss, qt, pr, st1, adj_st, mk0, :eta_field;
                theta0=th0, txx0=tx0, tyy0=ty0, txy0=tz0)
            obj_st1(eps_v) = begin
                mk_e = _w2_make_eta_expT(sq, pr, lvs; delta_eta=(eps_v .* d_eta))
                sf = _w2_fwd_traj(ss, qt, pr, th0, [dts[1]], mk_e; txx0=tx0, tyy0=ty0, txy0=tz0)[1]
                0.5 * (dot(sf.ux, M * sf.ux) + dot(sf.uz, M * sf.uz) +
                       dot(sf.theta, M * sf.theta) +
                       dot(sf.txx, M * sf.txx) + dot(sf.tyy, M * sf.tyy) + dot(sf.txy, M * sf.txy))
            end
            tc_st = _w2_taylor_check(obj_st1, dot(g_eta_st, d_eta))
            @test tc_st.rel_g < 1.0e-6
            @test all(o -> o > 1.9, tc_st.ords)
            @printf("G344(b) %s box: rel_tr=%.2e rel_st=%.2e\n", label, tc.rel_g, tc_st.rel_g)
        end

        # 2. Mapped PolarAnnulus Maxwell `:split` `:eta_field`
        g_pa = PolarAnnulus(1.22, 2.22, pi / 2)
        qt_pa = Quadtree(0; Lx=1.0, cells_x=2, cells_y=2)
        ss_pa = make_semstokes(qt_pa, 2; geom=g_pa)
        sq_pa = ss_pa.su; Npa = sq_pa.N; Nppa = ss_pa.sp.N; lvs_pa = Set(qt_pa.leaves)
        M_pa = semquad_mass(sq_pa)
        pr_pa = Params(; Ra=1.5e3, eta_law=:expT, deta_T=2.0, bc=:free,
                       Di=0.15, heating_dissipation=true, heating_adiabatic=false,
                       shear_modulus=60.0, maxwell_corot_load=true,
                       maxwell_corotation=:exact, maxwell_vep=:split)
        mk_pa = _w2_make_eta_expT(sq_pa, pr_pa, lvs_pa)
        th0_pa = [0.08 * sinpi(height(g_pa, x, y)) * cos(2 * atan(y, x)) for (x, y) in sq_pa.coords]
        for (i, (x, y)) in enumerate(sq_pa.coords)
            h = height(g_pa, x, y)
            (h <= 1.0e-12 || h >= 1.0 - 1.0e-12) && (th0_pa[i] = 0.0)
        end
        tx0_pa = [1.5 * sinpi(height(g_pa, x, y)) * sin(2 * atan(y, x)) for (x, y) in sq_pa.coords]
        ty0_pa = -copy(tx0_pa)
        tz0_pa = [1.0 * sinpi(height(g_pa, x, y)) * cos(2 * atan(y, x)) for (x, y) in sq_pa.coords]
        d_eta_pa = [0.08 * cos(2 * atan(y, x)) * sinpi(height(g_pa, x, y)) + 0.04 for (x, y) in sq_pa.coords]
        dts_pa = [0.005, 0.005]
        z2pa = zeros(2 * Npa); zPpa = zeros(Nppa); zNpa = zeros(Npa)
        rev_pa = solve_semquad_adjoint_revolve(
            ss_pa, qt_pa, pr_pa, th0_pa, dts_pa, mk_pa,
            (n, st) -> (z2pa, zPpa, n == 2 ? (M_pa * st.theta) : zNpa,
                        n == 2 ? (M_pa * st.txx, M_pa * st.tyy, M_pa * st.txy) : nothing);
            snaps=2, sens_params=[:eta_field],
            txx0=tx0_pa, tyy0=ty0_pa, txy0=tz0_pa, tol=1.0e-12, newton_tol=1.0e-12)
        obj_pa_eta(eps_v) = begin
            mk_e = _w2_make_eta_expT(sq_pa, pr_pa, lvs_pa; delta_eta=(eps_v .* d_eta_pa))
            sf = _w2_fwd_traj(ss_pa, qt_pa, pr_pa, th0_pa, dts_pa, mk_e;
                              txx0=tx0_pa, tyy0=ty0_pa, txy0=tz0_pa)[end]
            0.5 * (dot(sf.theta, M_pa * sf.theta) +
                   dot(sf.txx, M_pa * sf.txx) + dot(sf.tyy, M_pa * sf.tyy) + dot(sf.txy, M_pa * sf.txy))
        end
        tc_pa = _w2_taylor_check(obj_pa_eta, dot(rev_pa.sens[:eta_field], d_eta_pa))
        @test tc_pa.rel_g < 1.0e-6
        @test all(o -> o > 1.9, tc_pa.ords)
        @printf("G344(b) PolarAnnulus Maxwell :eta_field: rel=%.2e\n", tc_pa.rel_g)
    end

    # =========================================================================
    # (c) V4-P0-06b: `:H` sensitivity under Maxwell/VEP WITHOUT `make_eta_for_pr`
    # =========================================================================
    @testset "G344 (c) V4-P0-06b :H sensitivity under Maxwell/VEP without make_eta_for_pr" begin
        qt = Quadtree(0; Lx=1.0, cells_x=3, cells_y=3)
        ss_c = make_semstokes(qt, 2)
        ss_d = make_semstokes(qt, 2; pressure=:discontinuous)
        sq = ss_c.su; N = sq.N; lvs = Set(qt.leaves)
        M = semquad_mass(sq)
        th0 = [0.10 * sinpi(y) * cospi(x) for (x, y) in sq.coords]
        for (i, (x, y)) in enumerate(sq.coords)
            (y <= 1.0e-12 || y >= 1.0 - 1.0e-12) && (th0[i] = 0.0)
        end
        txx0 = [1.5 * sinpi(x) * sinpi(y) for (x, y) in sq.coords]
        tyy0 = [-1.5 * sinpi(x) * sinpi(y) for (x, y) in sq.coords]
        txy0 = [1.0 * cospi(x) * sinpi(y) for (x, y) in sq.coords]
        dts = [0.004, 0.004]
        z2N = zeros(2 * N); zN = zeros(N)

        for (label, ss, ra_v, H_v, vep_mode, di_val, tx_s, corot, yphi, dts_c) in (
                ("Maxwell_Di0", ss_c, 1.5e3, 2.0, :split, 0.0, 0.8, :exact, 0.0, [0.004, 0.004]),
                ("Maxwell_Di015", ss_c, 1.5e3, 2.0, :split, 0.15, 0.8, :exact, 0.0, [0.004, 0.004]),
                ("VEP_Di01", ss_d, 2.5e3, 2.0, :return_mapping, 0.1, 0.2, :linear, 0.25, [0.004]))
            Np = ss.sp.N; zP = zeros(Np)
            nsteps_c = length(dts_c)
            pr = Params(; Ra=ra_v, H=H_v, eta_law=:expT, deta_T=2.0, bc=:free,
                        Di=di_val, heating_dissipation=(di_val > 0.0), heating_adiabatic=false,
                        shear_modulus=60.0, maxwell_corot_load=true,
                        maxwell_corotation=corot, maxwell_vep=vep_mode,
                        yield_c=0.35, yield_phi=yphi, yield_taumax=1.0e5,
                        yield_damper=0.1, eta_min=1.0e-3, eta_max=10.0)
            mk0 = _w2_make_eta_expT(sq, pr, lvs)
            mk_for_pr = p2 -> _w2_make_eta_expT(sq, p2, lvs)
            tx0 = tx_s .* txx0; ty0 = tx_s .* tyy0; tz0 = tx_s .* txy0
            tr = _w2_fwd_traj(ss, qt, pr, th0, dts_c, mk0; txx0=tx0, tyy0=ty0, txy0=tz0)
            stf = tr[end]
            d_u = [z2N for _ in 1:nsteps_c]; d_p = [zP for _ in 1:nsteps_c]
            d_th = [k == nsteps_c ? (M * stf.theta) : zN for k in 1:nsteps_c]
            d_tau = [k == nsteps_c ? (M * stf.txx, M * stf.tyy, M * stf.txy) : nothing for k in 1:nsteps_c]
            adj = solve_semquad_adjoint_transient(
                ss, qt, pr, th0, tr, mk0, d_u, d_p, d_th;
                txx0=tx0, tyy0=ty0, txy0=tz0, dPhi_dtau_list=d_tau,
                linear=:direct, tol=1.0e-12)
            # Without `make_eta_for_pr` (automatic Tbar shift) vs with `make_eta_for_pr`
            gH_auto = semquad_sensitivity_gradient(
                ss, qt, pr, tr, adj.adjoints, mk0, :H;
                theta0=th0, txx0=tx0, tyy0=ty0, txy0=tz0)
            gH_explicit = semquad_sensitivity_gradient(
                ss, qt, pr, tr, adj.adjoints, mk0, :H;
                theta0=th0, txx0=tx0, tyy0=ty0, txy0=tz0, make_eta_for_pr=mk_for_pr)
            rev_auto = solve_semquad_adjoint_revolve(
                ss, qt, pr, th0, dts_c, mk0,
                (n, st) -> (z2N, zP, n == nsteps_c ? (M * st.theta) : zN,
                            n == nsteps_c ? (M * st.txx, M * st.tyy, M * st.txy) : nothing);
                snaps=2, sens_params=[:H], txx0=tx0, tyy0=ty0, txy0=tz0,
                tol=1.0e-12, newton_tol=1.0e-12)
            @test abs(gH_auto - gH_explicit) / max(abs(gH_explicit), 1.0e-12) < 1.0e-8
            @test abs(gH_auto - rev_auto.sens[:H]) / max(abs(gH_auto), 1.0e-12) < 1.0e-11

            eps_H = 1.0e-4
            obj_H(dH) = begin
                p2 = QuaST._copy_params(pr; H=pr.H + dH)
                sf = _w2_fwd_traj(ss, qt, p2, th0, dts_c, mk_for_pr(p2);
                                  txx0=tx0, tyy0=ty0, txy0=tz0)[end]
                0.5 * (dot(sf.theta, M * sf.theta) +
                       dot(sf.txx, M * sf.txx) + dot(sf.tyy, M * sf.tyy) + dot(sf.txy, M * sf.txy))
            end
            gH_fd = (obj_H(eps_H) - obj_H(-eps_H)) / (2.0 * eps_H)
            rel_fd = abs(gH_auto - gH_fd) / max(abs(gH_fd), 1.0e-12)
            @test rel_fd < 1.0e-6
            @printf("G344(c) %s :H (no make_eta_for_pr): auto=%.6e fd=%.6e rel=%.2e\n",
                    label, gH_auto, gH_fd, rel_fd)
        end

        # Mapped PolarAnnulus `:H` without `make_eta_for_pr` under Maxwell
        g_pa = PolarAnnulus(1.22, 2.22, pi / 2)
        qt_pa = Quadtree(0; Lx=1.0, cells_x=2, cells_y=2)
        ss_pa = make_semstokes(qt_pa, 2; geom=g_pa)
        sq_pa = ss_pa.su; Npa = sq_pa.N; Nppa = ss_pa.sp.N; lvs_pa = Set(qt_pa.leaves)
        M_pa = semquad_mass(sq_pa)
        pr_pa = Params(; Ra=1.5e3, H=1.8, eta_law=:expT, deta_T=2.5, bc=:free,
                       Di=0.15, heating_dissipation=true, heating_adiabatic=false,
                       shear_modulus=60.0, maxwell_corot_load=true,
                       maxwell_corotation=:exact, maxwell_vep=:split)
        mk_pa = _w2_make_eta_expT(sq_pa, pr_pa, lvs_pa)
        mk_pa_pr = p2 -> _w2_make_eta_expT(sq_pa, p2, lvs_pa)
        th0_pa = [0.08 * sinpi(height(g_pa, x, y)) * cos(2 * atan(y, x)) for (x, y) in sq_pa.coords]
        for (i, (x, y)) in enumerate(sq_pa.coords)
            h = height(g_pa, x, y)
            (h <= 1.0e-12 || h >= 1.0 - 1.0e-12) && (th0_pa[i] = 0.0)
        end
        tx0_pa = [1.0 * sinpi(height(g_pa, x, y)) * sin(2 * atan(y, x)) for (x, y) in sq_pa.coords]
        ty0_pa = -copy(tx0_pa)
        tz0_pa = [0.8 * sinpi(height(g_pa, x, y)) * cos(2 * atan(y, x)) for (x, y) in sq_pa.coords]
        dts_pa = [0.005, 0.005]
        z2pa = zeros(2 * Npa); zPpa = zeros(Nppa); zNpa = zeros(Npa)
        rev_pa_H = solve_semquad_adjoint_revolve(
            ss_pa, qt_pa, pr_pa, th0_pa, dts_pa, mk_pa,
            (n, st) -> (z2pa, zPpa, n == 2 ? (M_pa * st.theta) : zNpa,
                        n == 2 ? (M_pa * st.txx, M_pa * st.tyy, M_pa * st.txy) : nothing);
            snaps=2, sens_params=[:H],
            txx0=tx0_pa, tyy0=ty0_pa, txy0=tz0_pa, tol=1.0e-12, newton_tol=1.0e-12)
        eps_H = 1.0e-4
        obj_pa_H(dH) = begin
            p2 = QuaST._copy_params(pr_pa; H=pr_pa.H + dH)
            sf = _w2_fwd_traj(ss_pa, qt_pa, p2, th0_pa, dts_pa, mk_pa_pr(p2);
                              txx0=tx0_pa, tyy0=ty0_pa, txy0=tz0_pa)[end]
            0.5 * (dot(sf.theta, M_pa * sf.theta) +
                   dot(sf.txx, M_pa * sf.txx) + dot(sf.tyy, M_pa * sf.tyy) + dot(sf.txy, M_pa * sf.txy))
        end
        gH_pa_fd = (obj_pa_H(eps_H) - obj_pa_H(-eps_H)) / (2.0 * eps_H)
        rel_pa_H = abs(rev_pa_H.sens[:H] - gH_pa_fd) / max(abs(gH_pa_fd), 1.0e-12)
        @test rel_pa_H < 1.0e-5
        @printf("G344(c) PolarAnnulus Maxwell :H: auto=%.6e fd=%.6e rel=%.2e\n",
                rev_pa_H.sens[:H], gH_pa_fd, rel_pa_H)
    end

    # =========================================================================
    # (d) V4-P1-12: `solve_semquad_adjoint_revolve` custom `step_forward`
    #     under weakening & Maxwell/VEP
    # =========================================================================
    @testset "G344 (d) V4-P1-12 Revolve custom step_forward under weakening & Maxwell" begin
        qt = Quadtree(0; Lx=1.0, cells_x=3, cells_y=3)
        ss = make_semstokes(qt, 2; pressure=:discontinuous)
        sq = ss.su; N = sq.N; Np = ss.sp.N; lvs = Set(qt.leaves)
        M = semquad_mass(sq)
        th0 = [0.10 * sinpi(y) * cospi(x) for (x, y) in sq.coords]
        for (i, (x, y)) in enumerate(sq.coords)
            (y <= 1.0e-12 || y >= 1.0 - 1.0e-12) && (th0[i] = 0.0)
        end
        chi0 = [0.2 + 0.1 * sinpi(y) * cospi(x) for (x, y) in sq.coords]
        tx0 = [0.3 * sinpi(x) * sinpi(y) for (x, y) in sq.coords]
        ty0 = -copy(tx0)
        tz0 = [0.2 * cospi(x) * sinpi(y) for (x, y) in sq.coords]
        dts = [0.004, 0.004]
        z2N = zeros(2 * N); zP = zeros(Np); zN = zeros(N)

        pr_wm = Params(; Ra=2.5e3, eta_law=:expT, deta_T=2.0, bc=:free,
                       Di=0.1, heating_dissipation=true, heating_adiabatic=false,
                       shear_modulus=60.0, maxwell_corot_load=true,
                       maxwell_corotation=:linear, maxwell_vep=:return_mapping,
                       yield_c=0.35, yield_phi=0.25, yield_taumax=1.0e5,
                       yield_damper=0.1, eta_min=1.0e-3, eta_max=10.0,
                       weak_f=0.5, weak_eps_ref=2.0, weak_mode=:rate)
        mk = _w2_make_eta_expT(sq, pr_wm, lvs)
        dphi_cb = (n, st) -> (z2N, zP,
                              n == 2 ? (M * st.theta) : zN,
                              n == 2 ? (M * st.chi) : zN,
                              n == 2 ? (M * st.txx, M * st.tyy, M * st.txy) : nothing)

        # 1. Legacy 8-arg callback without chi/tau kwargs -> crisp ArgumentError (not FieldError!)
        legacy_stepper = (k, th_nm1, th_n, dtn, dtp, uxg, uzg, pvg) ->
            (theta=th_n, ux=uxg, uz=uzg, pv=pvg)
        @test_throws ArgumentError solve_semquad_adjoint_revolve(
            ss, qt, pr_wm, th0, dts, mk, dphi_cb;
            snaps=2, step_forward=legacy_stepper,
            chi0=chi0, txx0=tx0, tyy0=ty0, txy0=tz0)

        # 2. Callback accepting kwargs but omitting required return fields -> crisp ArgumentError
        bad_ret_stepper = (k, th_nm1, th_n, dtn, dtp, uxg, uzg, pvg;
                           chi_nm1=nothing, chi_n=nothing, txx_n=nothing, tyy_n=nothing, txy_n=nothing) ->
            (theta=th_n, ux=uxg, uz=uzg, pv=pvg)
        @test_throws ArgumentError solve_semquad_adjoint_revolve(
            ss, qt, pr_wm, th0, dts, mk, dphi_cb;
            snaps=2, step_forward=bad_ret_stepper,
            chi0=chi0, txx0=tx0, tyy0=ty0, txy0=tz0)

        # 3. Upgraded custom callback matches default Revolve gradients to < 1e-11
        custom_calls = Ref(0)
        good_stepper = (k, th_nm1, th_n, dtn, dtp, uxg, uzg, pvg;
                        chi_nm1=nothing, chi_n=nothing, txx_n=nothing, tyy_n=nothing, txy_n=nothing) -> begin
            custom_calls[] += 1
            mv = QuaST.semquad_maxwell_vep_step_factories(ss, qt, pr_wm, txx_n, tyy_n, txy_n, dtn, mk; leaves=lvs)
            r = semquad_step_newton(ss, qt, pr_wm, th_nm1, th_n, uxg, uzg, pvg, mv.make_eta_eff;
                                    dt=dtn, dt_prev=dtp, firststep=(k == 1),
                                    chi=chi_n, chi_n=chi_n, chi_nm1=chi_nm1,
                                    make_elastic=mv.make_elastic, make_dissipation=mv.make_dissipation,
                                    tol=1.0e-12, maxit=20, linear=:direct)
            r.converged || error("custom step $k failed")
            tx1, ty1, tz1 = mv.advance_stress(r.theta, r.ux, r.uz, r.pv, r.chi)
            (theta=r.theta, ux=r.ux, uz=r.uz, pv=r.pv, chi=r.chi, txx=tx1, tyy=ty1, txy=tz1)
        end
        rev_def = solve_semquad_adjoint_revolve(
            ss, qt, pr_wm, th0, dts, mk, dphi_cb;
            snaps=2, chi0=chi0, txx0=tx0, tyy0=ty0, txy0=tz0, tol=1.0e-12, newton_tol=1.0e-12)
        rev_cus = solve_semquad_adjoint_revolve(
            ss, qt, pr_wm, th0, dts, mk, dphi_cb;
            snaps=2, step_forward=good_stepper,
            chi0=chi0, txx0=tx0, tyy0=ty0, txy0=tz0, tol=1.0e-12, newton_tol=1.0e-12)
        @test custom_calls[] >= 2
        @test norm(rev_def.grad_theta0 - rev_cus.grad_theta0) / norm(rev_def.grad_theta0) < 1.0e-11
        @test norm(rev_def.grad_chi0 - rev_cus.grad_chi0) / norm(rev_def.grad_chi0) < 1.0e-11
        @test norm(rev_def.grad_tau0.txx - rev_cus.grad_tau0.txx) / norm(rev_def.grad_tau0.txx) < 1.0e-11
        @printf("G344(d) Revolve custom step_forward: calls=%d rel_th=%.2e rel_ch=%.2e\n",
                custom_calls[],
                norm(rev_def.grad_theta0 - rev_cus.grad_theta0) / norm(rev_def.grad_theta0),
                norm(rev_def.grad_chi0 - rev_cus.grad_chi0) / norm(rev_def.grad_chi0))
    end
end
