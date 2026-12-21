# Campaign R, Stage R5 (G325): Upgraded Spiegelman (2016) brick convergence &
# regularization (P1-07), AxisymmetricShell Val(2)..Val(8) & curved :free MG
# level-invariant rotation pin / tangential prolongation (P1-14), P2 engineering
# cleanup (P2-01, P2-04, P2-05, P2-06, P2-07 matrix-free Kgeo'/Kp' adjoints),
# and cross-stage orthogonal Cartesian-product regression matrix (P2-09).

using Test
using LinearAlgebra
using SparseArrays
using QuaST

module _G325BenchMod
    using QuaST
    using LinearAlgebra
    include(joinpath(@__DIR__, "..", "examples", "benchmark_modern.jl"))
end

# Custom 8th/9th AbstractGeometry subtype to verify P2-05 `@max_methods 12`
# keeps union-splitting type-stable and 0 B on warm mapped operators.
struct _G325ScaleBox <: AbstractGeometry
    Lx::Float64
    Ly::Float64
end
QuaST.logical_map(g::_G325ScaleBox, S::Float64, T::Float64) = (g.Lx * S, g.Ly * T)
QuaST.element_inverse(g::_G325ScaleBox, lay, x::Float64, y::Float64) = (x / g.Lx, y / g.Ly)
QuaST.element_jacobian(g::_G325ScaleBox, lay, lf::NTuple{3,Int}, xi::Float64, eta::Float64) = begin
    l = lf[1]
    a = g.Lx * (1.0 / QuaST.leaf_nside_x(lay, l)) * 0.5
    d = g.Ly * (1.0 / QuaST.leaf_nside_y(lay, l)) * 0.5
    ((a, 0.0, 0.0, d), a * d)
end
QuaST.element_hessian(::_G325ScaleBox, lay, lf::NTuple{3,Int}, xi::Float64, eta::Float64) =
    (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
QuaST.height(g::_G325ScaleBox, x::Float64, y::Float64) = y / g.Ly
QuaST.depth(g::_G325ScaleBox, x::Float64, y::Float64) = 1.0 - y / g.Ly
QuaST.grad_height(g::_G325ScaleBox, x::Float64, y::Float64) = (0.0, 1.0 / g.Ly)
QuaST.height_laplacian(::_G325ScaleBox, x::Float64, y::Float64) = 0.0
QuaST.gravity(::_G325ScaleBox, x::Float64, y::Float64) = (0.0, -1.0)
QuaST.gravity_magnitude(::_G325ScaleBox, x::Float64, y::Float64) = 1.0
QuaST.boundaries(::_G325ScaleBox) = QuaST.boundaries(CartesianBox(1.0))
QuaST.geometry_name(::_G325ScaleBox) = :_G325ScaleBox
QuaST.geometry_identity(g::_G325ScaleBox) = "_G325ScaleBox($(g.Lx),$(g.Ly))"
QuaST.geometry_stamp(g::_G325ScaleBox) = hash((:_G325ScaleBox, g.Lx, g.Ly))

function _g325_alloc_raw(op, etav, v, work, out)
    QuaST._semquad_apply_K_raw!(out, op, etav, v, work)
    return @allocated QuaST._semquad_apply_K_raw!(out, op, etav, v, work)
end

@testset "G325 Campaign R Stage R5: benchmarks, cleanup & orthogonal matrix" begin
    # -----------------------------------------------------------------------
    # (a) P1-07: Spiegelman (2016) brick upgraded convergence & regularization
    # -----------------------------------------------------------------------
    @testset "G325 (a) P1-07 Spiegelman 2016 extension phi=30 convergence & AMR" begin
        # 1. 48x12 extension phi=30 with physical viscoplastic damper (1e21 Pa s)
        #    and consistent-tangent Newton converges with true Stokes residual
        #    and lands squarely in the Arthur-Coulomb dip-angle window.
        r_48 = _G325BenchMod.run_spiegelman2016_brick(
            cells_x=48, cells_y=12, phi_deg=30.0, mode=:extension,
            yield_damper_Pa_s=1.0e21, solver=:newton, maxiter=40, tol=1.0e-4)
        @test r_48.converged
        @test r_48.stokes_res < 1.0e-4
        @test r_48.du < 1.0e-2
        @test isfinite(r_48.theta_deg)
        @test 48.0 <= r_48.theta_deg <= 62.0
        @test r_48.loc_ratio > 8.0
        @test r_48.yield_damper_Pa_s == 1.0e21
        @test r_48.solver === :newton

        # 2. Type-II Anderson acceleration on 24x6 damped extension brick
        r_aa = _G325BenchMod.run_spiegelman2016_brick(
            cells_x=24, cells_y=6, phi_deg=30.0, mode=:extension,
            yield_damper_Pa_s=1.0e21, solver=:anderson, maxiter=120, tol=1.0e-4)
        @test r_aa.converged
        @test r_aa.stokes_res < 1.0e-4
        @test isfinite(r_aa.theta_deg)
        @test r_aa.loc_ratio > 8.0
        @test r_aa.solver === :anderson

        # 3. 2:1 AMR central refinement + Rankine/Griffith tensile cutoff (10 MPa)
        r_amr = _G325BenchMod.run_spiegelman2016_brick(
            cells_x=24, cells_y=6, phi_deg=30.0, mode=:extension,
            tensile_MPa=10.0, yield_damper_Pa_s=1.0e21, refine_center=1,
            solver=:newton, maxiter=40, tol=1.0e-4)
        @test r_amr.leaves > 24 * 6
        @test r_amr.converged
        @test r_amr.stokes_res < 1.0e-4
        # With core ASPECT/Perzyna damper 1e21 Pa s + 10 MPa Rankine cutoff
        # (Stage S2 V2-P1-08: exact `semquad_visco_plastic_eta` instead of the
        # softer 0.5x harmonic onset blend), tension stays bounded well above
        # the undamped/uncutoff ~-50 MPa peak (measured -27.45 MPa vs -22.2 MPa
        # for harmonic).
        @test r_amr.p_min_MPa >= -30.0
        @test r_amr.loc_ratio > 8.0
    end

    # -----------------------------------------------------------------------
    # (b) P1-14: AxisymmetricShell Val(2..8) + curved :free MG pin & transfer
    # -----------------------------------------------------------------------
    @testset "G325 (b) P1-14 AxisymmetricShell Val(n) & curved :free MG" begin
        # 1. AxisymmetricShell p=2,3,4 matrix-free K matches sparse K to < 1e-12
        #    and warm apply allocates 0 B at p=3 and p=4 (static Val(n) dispatch).
        g_ax = AxisymmetricShell(1.22, 2.22)
        qt_ax = Quadtree(1; cells_x=2, cells_y=4)
        eta_ax = (x, y) -> 1.0 + 3.0 * height(g_ax, x, y)
        z2 = (x, y) -> 0.0
        for p in (2, 3, 4), dev in (false, true)
            ss_ax = make_semstokes(qt_ax, p; geom=g_ax)
            asm = solve_semquad_stokes_var(ss_ax, qt_ax, eta_ax, z2, z2, z2, z2;
                                           bc=:free, deviatoric=dev,
                                           linear=:direct, assemble_only=true)
            op = semquad_kop(ss_ax, qt_ax; deviatoric=dev)
            etav = QuaST.semquad_eta_lanes(op, semquad_eta_field(op, eta_ax))
            work = SemQuadKWork(op)
            v = [sin(0.3 * i) for i in 1:(2 * ss_ax.su.N)]
            out_mf = zeros(Float64, length(v))
            QuaST._semquad_apply_K_raw!(out_mf, op, etav, v, work)
            ref = asm.K * v
            @test norm(out_mf .- ref) / max(norm(ref), 1.0e-30) < 1.0e-12
            if p >= 3 && !dev
                a = _g325_alloc_raw(op, etav, v, work, out_mf)
                @test a == 0
            end
        end

        # 2. Level-invariant `:rotation` gauge pin across MG levels on deformed
        #    periodic FreeSurfaceAnnulus (`:free` CMB + `:open` corrugated top)
        #    and circular PolarAnnulus (`:free` both walls): zero pin jump.
        g_fa = FreeSurfaceAnnulus(; R0=1.22, R1=2.22, Phi=2 * pi, nphi=33,
                                  seam=:periodic,
                                  top_fun=phi -> 0.05 * cos(3 * phi - 0.7))
        qt_fa = Quadtree(2; cells_x=1, cells_y=4, seam=:periodic)
        for lf in collect(qt_fa.leaves)
            refine!(qt_fa, lf)
        end
        refine!(qt_fa, (1, 0, 1))
        balance!(qt_fa)
        hier_fa = QuaST._mg_hierarchy_trees(qt_fa)
        @test length(hier_fa) >= 2
        pin_coords = NTuple{2,Float64}[]
        pin_is_y = Bool[]
        for qk in hier_fa
            ssk = make_semstokes(qk, 2; geom=g_fa)
            asmk = solve_semquad_stokes_var(ssk, qk, (x, y) -> 1.0, z2, z2, z2, z2;
                                            bc=:free, wall_bc=(:free, :open, :same, :same),
                                            linear=:direct, assemble_only=true)
            @test asmk.gauge === :rotation
            gd = asmk.gauge_dof
            nu_k = ssk.su.N
            nid = gd <= nu_k ? gd : gd - nu_k
            push!(pin_coords, ssk.su.coords[nid])
            push!(pin_is_y, gd > nu_k)
        end
        for k in 2:length(pin_coords)
            @test hypot(pin_coords[k][1] - pin_coords[1][1],
                        pin_coords[k][2] - pin_coords[1][2]) < 1.0e-13
            @test pin_is_y[k] == pin_is_y[1]
        end

        # 3. Orthogonal tangential MG prolongation on curved `:free` walls:
        #    exact MG-vs-direct solve on 2-fold symmetric AMR PolarAnnulus ring
        #    (both curved inner/outer `:free` walls + `:rotation` gauge).
        g_fam = PolarAnnulus(1.22, 2.22, 2 * pi; seam=:periodic)
        qt_fam = Quadtree(2; cells_x=1, cells_y=8, seam=:periodic)
        for lf in collect(qt_fam.leaves)
            refine!(qt_fam, lf)
        end
        refine!(qt_fam, (1, 0, 1))
        refine!(qt_fam, (1, 0, 14))
        balance!(qt_fam)
        ss_fa = make_semstokes(qt_fam, 2; geom=g_fam)
        fx_fa = (x, y) -> begin
            r = hypot(x, y); phi = atan(y, x)
            sinpi(height(g_fam, x, y)) * cos(2 * phi) * (x / r)
        end
        fz_fa = (x, y) -> begin
            r = hypot(x, y); phi = atan(y, x)
            sinpi(height(g_fam, x, y)) * cos(2 * phi) * (y / r)
        end
        ud, pd = solve_semquad_stokes_var(ss_fa, qt_fam, (x, y) -> 1.0 + height(g_fam, x, y),
                                          fx_fa, fz_fa, z2, z2;
                                          bc=:free, linear=:direct)
        um, pm = solve_semquad_stokes_var(ss_fa, qt_fam, (x, y) -> 1.0 + height(g_fam, x, y),
                                          fx_fa, fz_fa, z2, z2;
                                          bc=:free, linear=:mg, mg_operator=:matrixfree,
                                          mg_tol=1.0e-10)
        @test norm(um .- ud) / max(norm(ud), 1.0e-30) < 1.0e-7
        @test norm(pm .- pd) / max(norm(pd), 1.0e-30) < 1.0e-6
    end

    # -----------------------------------------------------------------------
    # (c) P2-01, P2-04, P2-05, P2-06, P2-07: Cleanup & matrix-free adjoint
    # -----------------------------------------------------------------------
    @testset "G325 (c) P2-01/04/05/06/07 cleanup & MF Kgeo'/Kp' adjoints" begin
        # P2-01: linear=:direct Newton emits no MG thread warning
        qt_s = Quadtree(0; Lx=1.0, cells_x=2, cells_y=2)
        ss_s = make_semstokes(qt_s, 2)
        sq_s = ss_s.su; N_s = sq_s.N
        pr_s = Params(; Ra=1.0e3, eta_law=:const)
        th_s = [0.05 * sinpi(y) * cospi(x) for (x, y) in sq_s.coords]
        mk_s = (th, uf, pf=nothing) -> ((x, y) -> 1.0, (x, y) -> 0.0, nothing)
        r_s = @test_logs min_level=Base.CoreLogging.Warn semquad_step_newton(
            ss_s, qt_s, pr_s, th_s, th_s, zeros(N_s), zeros(N_s), zeros(ss_s.sp.N), mk_s;
            dt=0.01, dt_prev=0.01, firststep=true, linear=:direct, tol=1.0e-10)
        @test r_s.converged

        # P2-04: Documented negative-pressure & zero-yield contracts
        pr_inf = Params(; Ra=1.0, eta_law=:const, eta_const=10.0, eta_min=0.05,
                        yield_c=0.5, yield_phi=deg2rad(30.0), yield_tensile=Inf)
        pr_ten = Params(; Ra=1.0, eta_law=:const, eta_const=10.0, eta_min=0.05,
                        yield_c=0.5, yield_phi=deg2rad(30.0), yield_tensile=0.2)
        spec_inf = MaterialSpec(; name="m", eta_law=:const, eta_const=10.0, eta_min=0.05,
                                yield_c=0.5, yield_phi=deg2rad(30.0), yield_tensile=Inf)
        @test semquad_yield_stress(-2.0, 1.0, pr_inf) < 0.0
        @test semquad_visco_plastic_eta(0.5, 1.0, 1.0, -2.0, pr_inf) == 0.05
        @test semquad_yield_stress(-2.0, 1.0, pr_ten) == 0.0
        @test QuaST._spec_yield_stress(-2.0, 1.0, 0.0, spec_inf) ≈ 0.5 * cos(deg2rad(30.0))
        rm0 = vep_return_map(0.3, -0.3, 0.2, 0.1, -0.1, 0.05, 10.0, 5.0, 0.1, 0.0;
                             eta_damper=0.0, eta_min=0.05, eta_max=100.0)
        @test rm0.tau_xx == 0.0 && rm0.tau_yy == 0.0 && rm0.tau_xy == 0.0
        @test rm0.eta_vep == 0.05

        # P2-05: @max_methods 12 keeps 8th/9th geometry type-stable and 0 B
        g9 = _G325ScaleBox(1.5, 0.8)
        @test (@inferred geometry_stamp(g9)) isa UInt64
        @test (@inferred height(g9, 0.5, 0.4)) == 0.5
        ss9 = make_semstokes(qt_s, 2; geom=g9)
        op9 = semquad_kop(ss9, qt_s)
        ev9 = QuaST.semquad_eta_lanes(op9, semquad_eta_field(op9, (x, y) -> 1.0))
        wk9 = SemQuadKWork(op9)
        v9 = ones(Float64, 2 * ss9.su.N)
        o9 = zeros(Float64, 2 * ss9.su.N)
        @test _g325_alloc_raw(op9, ev9, v9, wk9, o9) == 0

        # P2-06: Deep 14-level chain resolution (> old cap 8) & cycle ArgumentError
        cons_deep = Dict{Int,Tuple{Vector{Int},Vector{Float64}}}()
        for k in 1:14
            cons_deep[k] = ([k + 1], [0.9])
        end
        res_deep = QuaST.resolve_constraints(deepcopy(cons_deep))
        @test res_deep[1][1] == [15]
        @test isapprox(res_deep[1][2][1], 0.9^14; rtol=1.0e-13)
        u0_d, C_d, free_d = QuaST._affine_constraint(15, cons_deep, Dict(15 => 2.0),
                                                     Dict(14 => 1.0))
        @test isempty(free_d)
        @test isapprox(u0_d[1], 0.9^13 * (1.0 + 0.9 * 2.0); rtol=1.0e-13)
        cons_cyc = Dict(1 => ([2], [0.5]), 2 => ([1], [0.5]))
        @test_throws ArgumentError QuaST.resolve_constraints(deepcopy(cons_cyc))
        @test_throws ArgumentError QuaST._affine_constraint(3, cons_cyc, Dict{Int,Float64}())

        # P2-07: Matrix-free semquad_adjoint_jtvp (use_mg=true, Kred===nothing)
        #        exercising BOTH semquad_apply_Kgeo_transpose! (deviatoric=true)
        #        AND _semquad_apply_Kp_red_transpose! on SemDGP!
        g_mf = PolarAnnulus(1.22, 2.22, pi / 2; seam=:wall)
        qt_mf = Quadtree(0; cells_x=2, cells_y=3)
        ss_mf = make_semstokes(qt_mf, 2; geom=g_mf, pressure=:discontinuous)
        sq_mf = ss_mf.su; N_mf = sq_mf.N; lvs_mf = Set(qt_mf.leaves)
        pr_mf = Params(; Ra=1.0e3, eta_law=:expT, deta_T=2.5, bc=:free,
                       deviatoric=true, yield_c=0.15, yield_phi=0.35,
                       yield_damper=0.05, eta_min=1.0e-3,
                       Di=0.3, heating_dissipation=true)
        mk_mf = (th, uf, pf=nothing) -> begin
            uxv = uf[1:N_mf]; uzv = uf[(N_mf + 1):(2 * N_mf)]
            p_at(x, y) = pf === nothing ? 0.0 : QuaST._semquad_eval_at(ss_mf.sp, pf, x, y, lvs_mf)
            T_at(x, y) = semquad_base_T(pr_mf, g_mf, x, y) + QuaST._semquad_eval_at(sq_mf, th, x, y, lvs_mf)
            ed_at(x, y) = semquad_strain_rate_at(sq_mf, uxv, uzv, x, y, lvs_mf)
            ef(x, y) = semquad_visco_plastic_eta(T_at(x, y), height(g_mf, x, y), ed_at(x, y), p_at(x, y), 0.0, pr_mf)
            dTf(x, y) = semquad_dp_deta_T(T_at(x, y), height(g_mf, x, y), ed_at(x, y), p_at(x, y), 0.0, pr_mf)
            def(x, y, ed) = semquad_deta_dp_eps(T_at(x, y), height(g_mf, x, y), ed, p_at(x, y), 0.0, pr_mf)
            dpf(x, y, ed, pq) = semquad_deta_dp(T_at(x, y), height(g_mf, x, y), ed, pq, 0.0, pr_mf)
            return (ef, dTf, def, dpf)
        end
        th_mf = [0.15 * sinpi(height(g_mf, x, y)) * cos(2 * atan(y, x)) for (x, y) in sq_mf.coords]
        uf_mf = [2.5 * sin(x) * cos(y) for _ in 1:2 for (x, y) in sq_mf.coords]
        pf_mf = [0.4 + 0.1 * sin(i) for i in 1:ss_mf.sp.N]
        ctx_mf = QuaST._semquad_step_residual_ctx(
            ss_mf, qt_mf, pr_mf, th_mf, th_mf, th_mf, uf_mf, pf_mf, mk_mf, lvs_mf;
            dt=0.01, dt_prev=0.01, firststep=true, latent_scheme=:lagged, use_mg=true)
        @test ctx_mf.sys.Kred === nothing
        @test ctx_mf.geo_data !== nothing && ctx_mf.geo_data.has_geo
        @test ctx_mf.kp_data !== nothing && ctx_mf.kp_data.has_kp
        ntot_mf = ctx_mf.nf + ctx_mf.nfp + ctx_mf.nt
        vr = [sin(0.7 * i) for i in 1:ntot_mf]
        wr = [cos(1.1 * i) for i in 1:ntot_mf]
        Mx_mf, Mz_mf = QuaST._semquad_mapped_buoyancy_masses(sq_mf, pr_mf)
        applyKtan_fwd = (out, x) -> semquad_apply_Ktan_red!(
            out, ctx_mf.sys.mfop, ctx_mf.sys.Cu, ctx_mf.sys.mfetav,
            ctx_mf.geo_data, x, ctx_mf.sys.mfwork; scale=1.0)
        applyKp_fwd = (out, xp) -> QuaST._semquad_apply_Kp_red!(
            out, ctx_mf.sys.mfop, ctx_mf.sys.Cu, ctx_mf.sys.Cp,
            ctx_mf.kp_data, xp)
        Jv_mf = QuaST.semquad_step_jvp(
            ctx_mf, th_mf, uf_mf, vr, Mz_mf;
            N=N_mf, sq=sq_mf, q=ss_mf.q, pr=pr_mf, Mv_x=Mx_mf,
            applyKtan=applyKtan_fwd, applyKp=applyKp_fwd)
        JTw_mf = semquad_adjoint_jtvp(
            ctx_mf, th_mf, uf_mf, wr, Mz_mf;
            N=N_mf, sq=sq_mf, q=ss_mf.q, pr=pr_mf, Mv_x=Mx_mf)
        d1 = dot(Jv_mf, wr); d2 = dot(vr, JTw_mf)
        @test abs(d1 - d2) / max(abs(d1), abs(d2), 1.0e-30) < 1.0e-13
    end

    # -----------------------------------------------------------------------
    # (d) P2-09: Cross-stage orthogonal Cartesian-product regression matrix
    # -----------------------------------------------------------------------
    @testset "G325 (d) P2-09 cross-stage orthogonal regression matrix (Cells A-F)" begin
        z2 = (x, y) -> 0.0

        # Cell A: AxisymmetricShell x 2:1 AMR x SemDGP(p=3) x 1e6 jump x Vanka MG
        g_a = AxisymmetricShell(1.22, 2.22)
        qt_a = Quadtree(2; cells_x=2, cells_y=4)
        refine!(qt_a, (0, 0, 1)); refine!(qt_a, (0, 1, 2)); balance!(qt_a)
        ss_a = make_semstokes(qt_a, 3; geom=g_a, pressure=:discontinuous)
        eta_a = (x, y) -> height(g_a, x, y) > 0.55 ? 1.0e6 : 1.0
        fx_a = (x, y) -> begin r = hypot(x, y); 100.0 * sinpi(height(g_a, x, y)) * (x / r) end
        fz_a = (x, y) -> begin r = hypot(x, y); 100.0 * sinpi(height(g_a, x, y)) * (y / r) end
        ud_a, pd_a = solve_semquad_stokes_var(ss_a, qt_a, eta_a, fx_a, fz_a, z2, z2;
                                              bc=:free, linear=:direct)
        um_a, pm_a = solve_semquad_stokes_var(ss_a, qt_a, eta_a, fx_a, fz_a, z2, z2;
                                              bc=:free, linear=:mg, mg_operator=:matrixfree,
                                              mg_smoother=:vanka, mg_pressure_precond=:bfbt,
                                              mg_tol=1.0e-8, mg_maxit=250)
        @test norm(um_a .- ud_a) / max(norm(ud_a), 1.0e-30) < 1.0e-5
        @test norm(pm_a .- pd_a) / max(norm(pd_a), 1.0e-30) < 1.0e-4

        # Cell B: FreeSurfaceBox(periodic_x) x 2:1 AMR x implicit FSSA x MG x ALE CG/DG GCL
        qt_b = Quadtree(2; Lx=1.0, cells_x=4, cells_y=4, seam=:periodic_x)
        refine!(qt_b, (0, 1, 3)); balance!(qt_b)
        g_b0 = FreeSurfaceBox(; Lx=1.0, nx=9, seam=:periodic_x,
                              top_fun=x -> 0.03 * cos(2 * pi * x))
        g_b1 = FreeSurfaceBox(; Lx=1.0, nx=9, seam=:periodic_x,
                              top_fun=x -> 0.05 * cos(2 * pi * x) + 0.01)
        ss_b = make_semstokes(qt_b, 2; geom=g_b0)
        K_fssa = assemble_semquad_fssa(ss_b, qt_b; gamma_top=20.0)
        fz_b = (x, y) -> 10.0 * sinpi(y) * cos(2 * pi * x)
        ud_b, pd_b = solve_semquad_stokes_var(ss_b, qt_b, (x, y) -> 1.0, z2, fz_b, z2, z2;
                                              bc=:free, wall_bc=(:free, :free, :free, :open),
                                              K_extra=K_fssa, linear=:direct)
        um_b, pm_b = solve_semquad_stokes_var(ss_b, qt_b, (x, y) -> 1.0, z2, fz_b, z2, z2;
                                              bc=:free, wall_bc=(:free, :free, :free, :open),
                                              K_extra=K_fssa, linear=:mg, mg_operator=:matrixfree,
                                              mg_tol=1.0e-9)
        @test norm(um_b .- ud_b) / max(norm(ud_b), 1.0e-30) < 1.0e-6
        sq_b0 = ss_b.su; sq_b1 = make_semquad(qt_b, 2; geom=g_b1)
        N_b = sq_b0.N
        uz_mb = [(sq_b1.coords[i][2] - sq_b0.coords[i][2]) / 0.05 for i in 1:N_b]
        c_b1 = solve_semquad_composition_ev(sq_b0, qt_b, fill(0.6, N_b), fill(0.6, N_b),
                                            zeros(N_b), zeros(N_b), 0.05, 0.05, true;
                                            ev=0.0, kappa=0.0, advection=:skew,
                                            clamp_bounds=nothing,
                                            ux_mesh=zeros(N_b), uz_mesh=uz_mb)
        @test maximum(abs.(c_b1 .- 0.6)) < 1.0e-13
        dg_b = init_dg_field(sq_b0, (x, y) -> 0.5 + 0.3 * cos(2 * pi * x) * sinpi(y);
                             bounds=(0.0, 1.0))
        m_b0 = dg_mass(dg_b, sq_b0)
        advance_dg_field!(dg_b, sq_b0, qt_b, zeros(N_b), zeros(N_b), 0.05;
                          limit=true, closed_walls=true, sq_new=sq_b1)
        m_b1 = dg_mass(dg_b, sq_b1)
        @test abs(m_b1 - m_b0) / max(abs(m_b0), 1.0e-30) < 1.0e-13

        # Cell C: AxisymmetricShell x dynamic AMR x DG/EV x exact entrainment
        sq_c = make_semquad(qt_a, 2; geom=g_a)
        dg_c = init_dg_field(sq_c, (x, y) -> 1.0; project=true, bounds=(0.0, 1.0))
        @test maximum(abs.(dg_c.vals .- 1.0)) < 1.0e-13
        c_ev = solve_semquad_composition_ev(sq_c, qt_a, ones(sq_c.N), ones(sq_c.N),
                                            zeros(sq_c.N), zeros(sq_c.N), 0.01, 0.01, true;
                                            ev=0.2, kappa=0.0, advection=:galerkin,
                                            clamp_bounds=nothing)
        @test maximum(abs.(c_ev .- 1.0)) < 1.0e-13
        ent_c = semquad_entrainment(sq_c, qt_a, ones(sq_c.N); y_above=0.5, layer_height=0.5)
        r_mid = 0.5 * (g_a.R0 + g_a.R1)
        ent_exact = (g_a.R1^3 - r_mid^3) / (r_mid^3 - g_a.R0^3)
        @test abs(ent_c - ent_exact) / ent_exact < 1.0e-5
        ent_full = semquad_entrainment(sq_c, qt_a, ones(sq_c.N); y_above=0.0, layer_height=1.0)
        @test abs(ent_full - 1.0) < 1.0e-5

        # Cell D: Box p=3 SemDGP x DP+yield_tensile x Newton-MG (Vanka)
        qt_d = Quadtree(0; Lx=1.0, cells_x=3, cells_y=3)
        ss_d = make_semstokes(qt_d, 3; pressure=:discontinuous)
        sq_d = ss_d.su; N_d = sq_d.N; lvs_d = Set(qt_d.leaves)
        pr_d = Params(; Ra=1.5e3, eta_law=:expT, deta_T=4.0, bc=:free,
                      yield_c=15.0, yield_phi=0.30, yield_tensile=20.0,
                      yield_damper=0.20, eta_min=1.0e-2, eta_max=100.0,
                      eta_soft=0.01)
        mk_d = (th, uf, pf=nothing) -> begin
            uxv = uf[1:N_d]; uzv = uf[(N_d + 1):(2 * N_d)]
            p_at(x, y) = pf === nothing ? 0.0 : QuaST._semquad_eval_at(ss_d.sp, pf, x, y, lvs_d)
            T_at(x, y) = Tbar(y, pr_d.H) + QuaST._semquad_eval_at(sq_d, th, x, y, lvs_d)
            ed_at(x, y) = semquad_strain_rate_at(sq_d, uxv, uzv, x, y, lvs_d)
            ef(x, y) = semquad_visco_plastic_eta(T_at(x, y), y, ed_at(x, y), p_at(x, y), 0.0, pr_d)
            dTf(x, y) = semquad_dp_deta_T(T_at(x, y), y, ed_at(x, y), p_at(x, y), 0.0, pr_d)
            def(x, y, ed) = semquad_deta_dp_eps(T_at(x, y), y, ed, p_at(x, y), 0.0, pr_d)
            dpf(x, y, ed, pq) = semquad_deta_dp(T_at(x, y), y, ed, pq, 0.0, pr_d)
            return (ef, dTf, def, dpf)
        end
        th_d = [0.1 * sinpi(y) * cospi(x) for (x, y) in sq_d.coords]
        rn_d = semquad_step_newton(ss_d, qt_d, pr_d, th_d, th_d,
                                   zeros(N_d), zeros(N_d), zeros(ss_d.sp.N), mk_d;
                                   dt=0.005, dt_prev=0.005, firststep=true,
                                   linear=:mg, mg_smoother=:vanka, mg_tol=1.0e-8,
                                   tol=1.0e-6, maxit=20)
        @test rn_d.converged
        rn_dir = semquad_step_newton(ss_d, qt_d, pr_d, th_d, th_d,
                                     zeros(N_d), zeros(N_d), zeros(ss_d.sp.N), mk_d;
                                     dt=0.005, dt_prev=0.005, firststep=true,
                                     linear=:direct, tol=1.0e-8, maxit=20)
        @test rn_dir.converged
        @test norm(rn_d.theta .- rn_dir.theta) / max(norm(rn_dir.theta), 1.0e-12) < 1.0e-5

        # Cell E: FreeSurfaceAnnulus x SemDGP(p=3) x TALA + adiabatic x Revolve O(eps^2)
        g_e = FreeSurfaceAnnulus(; R0=1.22, R1=2.22, Phi=pi / 2, nphi=13,
                                 seam=:wall, top_fun=phi -> 0.02 * cos(2 * phi))
        qt_e = Quadtree(0; cells_x=2, cells_y=2)
        ss_e = make_semstokes(qt_e, 3; geom=g_e, pressure=:discontinuous)
        sq_e = ss_e.su; N_e = sq_e.N; lvs_e = Set(qt_e.leaves)
        M_e = semquad_mass(sq_e)
        rs_e = SemRefState(; Tsurf=0.1, alpha=1.0, cp=1.0, g=1.0, rho0=1.0,
                           eos=:murnaghan, K0=3.0, K0prime=4.0)
        pr_e = Params(; Ra=1.0e3, eta_law=:expT, deta_T=2.0, bc=:free,
                      Di=0.35, heating_adiabatic=true, heating_dissipation=true,
                      refstate=rs_e, rho_ref_weight=true)
        mk_e = (th, uf, pf=nothing) -> (
            (x, y) -> eta_at(semquad_base_T(pr_e, g_e, x, y) +
                             QuaST._semquad_eval_at(sq_e, th, x, y, lvs_e),
                             height(g_e, x, y), pr_e)[1],
            (x, y) -> deta_dT_at(semquad_base_T(pr_e, g_e, x, y) +
                                 QuaST._semquad_eval_at(sq_e, th, x, y, lvs_e),
                                 height(g_e, x, y), pr_e),
            nothing)
        th0_e = [0.08 * sinpi(height(g_e, x, y)) * cos(2 * atan(y, x)) for (x, y) in sq_e.coords]
        dir_e = [sinpi(height(g_e, x, y)) * sin(2 * atan(y, x)) for (x, y) in sq_e.coords]
        dts_e = [0.004, 0.005]
        z_ue = zeros(2 * N_e); z_pe = zeros(ss_e.sp.N); z_te = zeros(N_e)
        rev_e = solve_semquad_adjoint_revolve(
            ss_e, qt_e, pr_e, th0_e, dts_e, mk_e,
            (n, st) -> (z_ue, z_pe, n == 2 ? (M_e * st.theta) : z_te);
            snaps=2, mass_form=:boussinesq, tol=1.0e-12)
        function _fwd_e(eps)
            tp = th0_e .+ eps .* dir_e; tc = copy(tp)
            ux = zeros(N_e); uz = zeros(N_e); pv = zeros(ss_e.sp.N)
            for (n, dtn) in enumerate(dts_e)
                r = semquad_step_newton(ss_e, qt_e, pr_e, tp, tc, ux, uz, pv, mk_e;
                                        dt=dtn, dt_prev=(n == 1 ? dtn : dts_e[n - 1]),
                                        firststep=(n == 1), mass_form=:boussinesq,
                                        tol=1.0e-12, maxit=20, linear=:direct)
                @assert r.converged
                tp = tc; tc = copy(r.theta)
                ux = copy(r.ux); uz = copy(r.uz); pv = copy(r.pv)
            end
            return 0.5 * dot(tc, M_e * tc)
        end
        gd_e = dot(rev_e.grad_theta0, dir_e)
        f0_e = _fwd_e(0.0)
        e1 = abs(_fwd_e(1.0e-4) - f0_e - 1.0e-4 * gd_e)
        e2 = abs(_fwd_e(5.0e-5) - f0_e - 5.0e-5 * gd_e)
        fd_e = (_fwd_e(5.0e-5) - _fwd_e(-5.0e-5)) / 1.0e-4
        @test abs(gd_e - fd_e) / max(abs(fd_e), 1.0e-12) < 1.0e-6
        @test log2(e1 / e2) > 1.9

        # Cell F: Dynamic AMR x PIC history (chi + Maxwell tau) x MaterialModel x
        #         VEP return mapping x Newton vs Picard consistency
        m_bg = MaterialSpec(; name="mantle", eta_law=:expT, deta_T=5.0,
                            eta_min=0.05, eta_max=50.0, yield_c=2.0, yield_phi=0.2,
                            yield_damper=0.05, weak_f=0.5, weak_eps_ref=1.0,
                            shear_modulus=20.0, k=1.0, H=0.0, B=0.0)
        m_cr = MaterialSpec(; name="crust", eta_law=:expT, deta_T=5.0,
                            eta_min=0.05, eta_max=50.0, yield_c=1.0, yield_phi=0.25,
                            yield_damper=0.05, weak_f=0.5, weak_eps_ref=1.0,
                            shear_modulus=15.0, k=1.0, H=0.2, B=0.1)
        mm_f = MaterialModel([m_bg, m_cr])
        pr_f = Params(; Ra=1.0e3, eta_law=:const, eta_min=0.05, eta_max=50.0,
                      shear_modulus=20.0, maxwell_vep=:return_mapping, bc=:free)
        ic_f(x, y) = 0.08 * sinpi(y) * cospi(x)
        comp_f(x, y) = y > 0.7 ? 1.0 : 0.0
        qt_f1 = Quadtree(2; Lx=1.0, cells_x=4, cells_y=4)
        qt_f2 = Quadtree(2; Lx=1.0, cells_x=4, cells_y=4)
        sq_f1 = make_semquad(qt_f1, 2)
        sq_f2 = make_semquad(qt_f2, 2)
        tr_f1 = init_tracers(sq_f1, comp_f; per_leaf=9, track_chi=true, track_stress=true)
        tr_f2 = init_tracers(sq_f2, comp_f; per_leaf=9, track_chi=true, track_stress=true)
        fill!(tr_f1.txx, 0.25); fill!(tr_f2.txx, 0.25)
        fill!(tr_f1.chi, 0.15); fill!(tr_f2.chi, 0.15)
        th0_f1 = [ic_f(x, y) for (x, y) in sq_f1.coords]
        th0_f2 = copy(th0_f1)
        res_p = run_semquad_simulation(
            qt_f1, pr_f, th0_f1; p=2, tstop=6.0e-3, maxsteps=3, dt0=2.0e-3, cfl=0.0,
            tracers=tr_f1, material_model=mm_f,
            tracer_history_weak=true, tracer_history_stress=true,
            tracer_min_per_leaf=4, tracer_max_per_leaf=16,
            amr_every=1, max_level=2, refine_frac=0.25,
            pic_mode=:picard, maxpic=12, pic_tol=1.0e-6, linear=:direct)
        res_n = run_semquad_simulation(
            qt_f2, pr_f, th0_f2; p=2, tstop=6.0e-3, maxsteps=3, dt0=2.0e-3, cfl=0.0,
            tracers=tr_f2, material_model=mm_f,
            tracer_history_weak=true, tracer_history_stress=true,
            tracer_min_per_leaf=4, tracer_max_per_leaf=16,
            amr_every=1, max_level=2, refine_frac=0.25,
            pic_mode=:newton, newton_maxit=10, maxpic=12, pic_tol=1.0e-6, linear=:direct)
        @test all(isfinite, res_p.theta) && all(isfinite, res_n.theta)
        @test all(isfinite, res_p.ux) && all(isfinite, res_n.ux)
        @test minimum(res_p.tracers.chi) > 0.0
        @test minimum(res_n.tracers.chi) > 0.0
        @test abs(res_p.history[end][4] - res_n.history[end][4]) /
              max(abs(res_p.history[end][4]), 1.0e-12) < 5.0e-2
    end
end
