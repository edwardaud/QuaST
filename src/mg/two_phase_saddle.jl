# Matrix-free geometric multigrid saddle solver for coupled 3-field two-phase
# Darcy-Stokes compaction flow (`Stage V3-B`, Dannberg & Heister 2016 §3.1-3.3):
#
#     [ Kred    Bt_f       Bt_c    ] [ uhat  ]   [ fr    ]
#     [ Bs_f   -A_D_ff     0       ] [ pfhat ] = [ rhs_f ]
#     [ Bs_c    0         -M_xi_cc ] [ pchat ]   [ rhs_c ]
#
# Preconditioned on the right by the block-lower triangular operator
#
#     P_L = [ K_hat    0      ]
#           [ B_s     -S_hat  ],
#
# where `K_hat^{-1}` is QuaST's matrix-free `SemQuadMG` (0 sparse `K`
# assemblies) and `S_hat` is the coupled 2x2 SPD pressure Schur approximation
#
#     S_hat = [ A_D_ff + M_{w,ff}   M_{w,fc}        ]
#             [ M_{w,cf}            M_xi_cc + M_{w,cc} ],
#     w(x, y) = rho_bar(x, y) / (a2 * eta(x, y)),
#     a2 = 4/3 (deviatoric=true) or 2 (deviatoric=false).
#
# For every 1-D compaction wavenumber `k`, `S_hat(k)` matches the exact Schur
# complement identically across all compaction lengths `delta_c`, porosities
# `phi`, viscosities `eta`, and mesh sizes `h`.

"""
    semquad_mg_two_phase_saddle_solve(Kred, Bs_f, Bt_f, Bs_c, Bt_c,
                                      A_D_ff, M_xi_cc, F_Shat, b, mg; ...)
        -> (sol, nit, relres, cgiters)

Right-preconditioned restarted FGMRES solve of the symmetric 3-block coupled
two-phase Darcy-Stokes system using `SemQuadMG` on the velocity block and the
coupled 2x2 SPD Schur factor `F_Shat` on `(p_f, p_c)`.
"""
function semquad_mg_two_phase_saddle_solve(
        Kred,
        Bs_f::SparseMatrixCSC{Float64,Int},
        Bt_f::SparseMatrixCSC{Float64,Int},
        Bs_c::SparseMatrixCSC{Float64,Int},
        Bt_c::SparseMatrixCSC{Float64,Int},
        A_D_ff::SparseMatrixCSC{Float64,Int},
        M_xi_cc::SparseMatrixCSC{Float64,Int},
        F_Shat,
        b::Vector{Float64},
        mg::SemQuadMG;
        tol::Float64=1.0e-10, maxit::Int=500, restart::Int=100,
        vel_solver::Symbol=:vcycle, vel_tol::Float64=1.0e-1,
        vel_maxit::Int=10,
        applyK::Union{Nothing,Function}=nothing,
        work::Union{Nothing,FGMRESWork}=nothing,
        stagnation::Float64=0.0)
    vel_solver in (:cg, :vcycle, :gmres) ||
        throw(ArgumentError("MG velocity solver must be :cg, :vcycle, or :gmres"))
    nf = size(Bs_f, 2)
    nff = size(Bs_f, 1)
    nfc = size(Bs_c, 1)
    nfp_tot = nff + nfc
    nftot = nf + nfp_tot
    length(b) == nftot || throw(ArgumentError(
        "MG two-phase saddle RHS has $(length(b)) entries, expected $nftot"))
    nf == size(mg.geo.Cus[end], 2) || throw(ArgumentError(
        "two-phase velocity block has $nf rows but MG fine level has $(size(mg.geo.Cus[end], 2)) rows"))
    Kred === nothing && applyK === nothing &&
        throw(ArgumentError("semquad_mg_two_phase_saddle_solve needs Kred or applyK"))
    applyK! = applyK === nothing ? (out, v) -> mul!(out, Kred, v) : applyK
    cgiters = Ref(0)

    wA = zeros(Float64, nftot)
    wP = zeros(Float64, nftot)
    zc = zeros(Float64, nf)
    ku = zeros(Float64, nf)
    vu = zeros(Float64, nf)
    s1 = zeros(Float64, nf)
    vf = zeros(Float64, nff)
    vc = zeros(Float64, nfc)
    rf_tmp = zeros(Float64, nff)
    rc_tmp = zeros(Float64, nfc)
    rp_all = zeros(Float64, nfp_tot)
    zp_all = zeros(Float64, nfp_tot)
    cgwork = vel_solver === :cg ? SemQuadCGWork(nf) : nothing
    gmreswork = vel_solver === :gmres ? SemQuadGMRESWork(nf, max(vel_maxit, 1)) : nothing

    function applyA(v::Vector{Float64})
        copyto!(vu, 1, v, 1, nf)
        copyto!(vf, 1, v, nf + 1, nff)
        copyto!(vc, 1, v, nf + nff + 1, nfc)
        applyK!(ku, vu)
        copyto!(wA, 1, ku, 1, nf)
        if nff > 0
            mul!(s1, Bt_f, vf)
            @inbounds @simd for i in 1:nf
                wA[i] += s1[i]
            end
        end
        if nfc > 0
            mul!(s1, Bt_c, vc)
            @inbounds @simd for i in 1:nf
                wA[i] += s1[i]
            end
        end
        if nff > 0
            mul!(rf_tmp, Bs_f, vu)
            mul!(rf_tmp, A_D_ff, vf, -1.0, 1.0)
            copyto!(wA, nf + 1, rf_tmp, 1, nff)
        end
        if nfc > 0
            mul!(rc_tmp, Bs_c, vu)
            mul!(rc_tmp, M_xi_cc, vc, -1.0, 1.0)
            copyto!(wA, nf + nff + 1, rc_tmp, 1, nfc)
        end
        return wA
    end

    function precond(v::Vector{Float64})
        copyto!(vu, 1, v, 1, nf)
        if vel_solver === :cg
            _, nc, _ = semquad_mg_cg(applyK!, vu, mg; tol=vel_tol,
                                     maxit=vel_maxit, work=cgwork::SemQuadCGWork)
            cgiters[] += nc
            copyto!(zc, (cgwork::SemQuadCGWork).z)
        elseif vel_solver === :gmres
            _, ng, _ = semquad_mg_gmres(applyK!, vu, mg; tol=vel_tol,
                                        maxit=vel_maxit, work=gmreswork::SemQuadGMRESWork)
            cgiters[] += ng
            copyto!(zc, (gmreswork::SemQuadGMRESWork).z)
        else
            semquad_mg_apply!(zc, mg, vu)
        end
        copyto!(wP, 1, zc, 1, nf)
        if nff > 0
            mul!(rf_tmp, Bs_f, zc)
            @inbounds @simd for i in 1:nff
                rp_all[i] = rf_tmp[i] - v[nf + i]
            end
        end
        if nfc > 0
            mul!(rc_tmp, Bs_c, zc)
            @inbounds @simd for i in 1:nfc
                rp_all[nff + i] = rc_tmp[i] - v[nf + nff + i]
            end
        end
        if nfp_tot > 0
            ldiv!(zp_all, F_Shat, rp_all)
            copyto!(wP, nf + 1, zp_all, 1, nfp_tot)
        end
        return wP
    end

    wk = work === nothing ? _semquad_fgmres_work(nftot, min(restart, maxit)) : work
    sol, relres, nit = fgmres_restarted(applyA, b; precond=precond, tol=tol,
                                        maxit=maxit, restart=restart,
                                        work=wk, stagnation=stagnation)
    return sol, nit, relres, cgiters[]
end

# Build the coupled 2x2 SPD pressure Schur factor and velocity `SemQuadMG`
# hierarchy for `solve_semquad_two_phase_stokes(...; linear=:mg)`.
@noinline function _solve_two_phase_stokes_mg(
        ss::SemStokes, qt::Quadtree,
        sp_f::SemQuad, sp_c::Union{SemQuad,SemDGP},
        eta_fun::Function, rho_ala::Union{Nothing,Function},
        sys,
        Cpf::SparseMatrixCSC{Float64,Int}, Cpc::SparseMatrixCSC{Float64,Int},
        Bs_f::SparseMatrixCSC{Float64,Int}, Bt_f::SparseMatrixCSC{Float64,Int},
        Bs_c::SparseMatrixCSC{Float64,Int}, Bt_c::SparseMatrixCSC{Float64,Int},
        A_D::SparseMatrixCSC{Float64,Int}, M_xi::SparseMatrixCSC{Float64,Int},
        A_D_ff::SparseMatrixCSC{Float64,Int}, M_xi_cc::SparseMatrixCSC{Float64,Int},
        fr::Vector{Float64}, rhs_f::Vector{Float64}, rhs_c::Vector{Float64},
        bc::Symbol, wall_bc::NTuple{4,Symbol}, deviatoric::Bool,
        mo::_TwoPhaseMGOpts)
    nf = size(sys.Cu, 2)
    nff = size(Cpf, 2)
    nfc = size(Cpc, 2)
    mf_path = (mo.operator === :matrixfree)
    a2 = deviatoric ? (4.0 / 3.0) : 2.0
    inv_a2 = 1.0 / a2
    w_schur = rho_ala === nothing ?
        ((x, y) -> inv_a2 / max(Float64(eta_fun(x, y)), 1.0e-30)) :
        ((x, y) -> Float64(rho_ala(x, y)) * inv_a2 / max(Float64(eta_fun(x, y)), 1.0e-30))

    if sp_c isa SemDGP
        Mw_f = assemble_semquad_pressure_mass(sp_f; weight=w_schur)
        Mw_c = assemble_semquad_pressure_mass(sp_c; weight=w_schur)
        Mw_fc = _assemble_tp_cross_mass(sp_f, sp_c; weight=w_schur)
        S11 = SparseMatrixCSC{Float64,Int}(sparse(Cpf' * (A_D + Mw_f) * Cpf))
        S12 = SparseMatrixCSC{Float64,Int}(sparse(Cpf' * Mw_fc * Cpc))
        S22 = SparseMatrixCSC{Float64,Int}(sparse(Cpc' * (M_xi + Mw_c) * Cpc))
    else
        Mw = assemble_semquad_pressure_mass(sp_f; weight=w_schur)
        S11 = SparseMatrixCSC{Float64,Int}(sparse(Cpf' * (A_D + Mw) * Cpf))
        S12 = SparseMatrixCSC{Float64,Int}(sparse(Cpf' * Mw * Cpc))
        S22 = SparseMatrixCSC{Float64,Int}(sparse(Cpc' * (M_xi + Mw) * Cpc))
    end
    S21 = SparseMatrixCSC{Float64,Int}(sparse(transpose(S12)))
    Shat = [S11 S12; S21 S22]
    F_Shat = if size(Shat, 1) > 0
        Fc = cholesky(Symmetric(Shat); check=false)
        if issuccess(Fc)
            Fc
        else
            dmax_s = maximum(abs, diag(Shat)) + 1.0
            Fc2 = cholesky(Symmetric(Shat + (1.0e-12 * dmax_s) * I); check=false)
            issuccess(Fc2) ? Fc2 : lu(Shat + (1.0e-12 * dmax_s) * I)
        end
    else
        nothing
    end

    uniform = length(unique(lf[1] for lf in qt.leaves)) == 1
    smoother = _semquad_resolve_mg_smoother(
        mo.smoother, ss.su.geom, ss.p, mf_path ? sys.mfetav : nothing, eta_fun, ss.su)
    coarse = mo.coarse === :auto ? (uniform ? :rediscretize : :galerkin) : mo.coarse
    mf_path && (coarse = :rediscretize)
    cfac = mo.coarsen_factor === nothing ? (mf_path ? 1.5 : 1.0) : Float64(mo.coarsen_factor)
    mg = make_semquad_mg(ss, qt, ss.p, bc, deviatoric, eta_fun, sys.Kred;
                         wall_bc=wall_bc,
                         cycles=mo.cycles, smoother=smoother,
                         coarse_operator=coarse, operator=mo.operator,
                         coarsen_layers=mo.coarsen_layers,
                         coarsen_factor=cfac,
                         coarse_direct_max=mo.coarse_direct_max,
                         smoothing=mo.smoothing, pre=mo.pre,
                         post=mo.post, omega=mo.omega,
                         mg_threads=mo.threads, mg_diag=mo.diag,
                         fine_Cu=sys.Cu, fine_free=sys.free,
                         fine_mfop=mf_path ? sys.mfop : nothing,
                         fine_mfeta=mf_path ? sys.mfetav : nothing,
                         K_extra_red=sys.K_extra_red,
                         allow_x_gauge=sys.allow_x_gauge,
                         allow_rot_gauge=sys.allow_rot_gauge,
                         allow_y_free=sys.allow_y_free,
                         allow_all_open=sys.allow_all_open)

    b3 = vcat(fr, rhs_f, rhs_c)
    sol3, nit, _, cgiters = semquad_mg_two_phase_saddle_solve(
        sys.Kred, Bs_f, Bt_f, Bs_c, Bt_c, A_D_ff, M_xi_cc, F_Shat, b3, mg;
        tol=mo.tol, maxit=mo.maxit, restart=mo.restart,
        vel_solver=mo.vel_solver, vel_tol=mo.vel_tol,
        vel_maxit=mo.vel_maxit, applyK=sys.mfapplyK)

    uhat = sol3[1:nf]
    pfhat = sol3[(nf + 1):(nf + nff)]
    pchat = sol3[(nf + nff + 1):(nf + nff + nfc)]

    r1 = if mf_path
        ku = zeros(Float64, nf)
        sys.mfapplyK(ku, uhat)
        ku .+ Bt_f * pfhat .+ Bt_c * pchat .- fr
    else
        sys.Kred * uhat + Bt_f * pfhat + Bt_c * pchat - fr
    end
    r2 = Bs_f * uhat - A_D_ff * pfhat - rhs_f
    r3 = Bs_c * uhat - M_xi_cc * pchat - rhs_c
    rden = max(norm(fr), norm(rhs_f), norm(rhs_c), 1.0)
    rvel = norm(r1) / rden
    rdiv = hypot(norm(r2), norm(r3)) / rden
    relres = max(rvel, rdiv)
    return uhat, pfhat, pchat, relres, rvel, rdiv, nit, cgiters
end
