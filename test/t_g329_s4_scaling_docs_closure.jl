# G329: Campaign S Stage S4 — Vanka parallelism/spectral scaling & curved :auto
# routing (V2-P1-02, V2-P2-01), hot-loop allocation diet & padded ParRegion
# (V2-P1-03), solver routing/override preservation & Kgeo/Kp threading (V2-P1-06),
# two-phase periodic gauge & Darcy CG (V2-P2-05), PIC/SemDGP/grain cleanups
# (V2-P1-17, V2-P2-06), and documented inversion contract (V2-P2-08).
using Test, QuaST, LinearAlgebra, SparseArrays, Random

function _g329_uniform(L::Int; cx::Int=1, cy::Int=1,
                       Lx::Float64=Float64(cx) / Float64(cy),
                       seam::Symbol=:none)
    qt = Quadtree(L; Lx=Lx, cells_x=cx, cells_y=cy, seam=seam)
    for _ in 1:L, lf in collect(qt.leaves)
        refine!(qt, lf)
    end
    balance!(qt)
    return qt
end

@testset "G329 Campaign S Stage S4: scaling, Vanka, routing & docs closure" begin
    z2 = (x, y) -> 0.0
    one2 = (x, y) -> 1.0

    # ========================================================================
    # (a) V2-P1-02 & V2-P2-01: Vanka pure-Julia Cholesky, :sparse+:vanka
    #     threading, omega > 0.733 spectral bound, and :auto curved routing
    # ========================================================================
    @testset "(a) Vanka Cholesky, spectral safety & :auto curved routing" begin
        # 1. Pure-Julia _vanka_chol_ldiv! vs LAPACK ldiv! across patch sizes
        rng = MersenneTwister(3291)
        for m in (6, 18, 32, 50)
            M = randn(rng, m, m)
            Ap = M' * M + 0.5 * I
            F = cholesky(Symmetric(Ap))
            rhs = randn(rng, m)
            x_ref = ldiv!(F, copy(rhs))
            x_new = QuaST._vanka_chol_ldiv!(F, copy(rhs))
            @test norm(x_new - x_ref) / max(norm(x_ref), 1.0) < 1.0e-13
        end

        # 2. :sparse + :vanka keeps requested threads, while :sparse + :jacobi stays 1 (G190)
        qt_b = _g329_uniform(3)
        ss_b = make_semstokes(qt_b, 2)
        asm_b = solve_semquad_stokes_var(ss_b, qt_b, one2, z2,
                                         (x, y) -> sinpi(x) * sinpi(y),
                                         z2, z2; bc=:free, assemble_only=true)
        mg_sv = QuaST.make_semquad_mg(ss_b, qt_b, 2, :free, false, one2,
                                      asm_b.Kred; operator=:sparse,
                                      smoother=:vanka, mg_threads=4)
        mg_sj = QuaST.make_semquad_mg(ss_b, qt_b, 2, :free, false, one2,
                                      asm_b.Kred; operator=:sparse,
                                      smoother=:jacobi, mg_threads=4)
        expected_nt = min(4, Threads.nthreads())
        @test mg_sv.threads == expected_nt
        @test mg_sj.threads == 1
        @test isempty(mg_sj.par) && isempty(mg_sj.Pts)

        # 3. High omega (0.85, 0.95): single-sweep spectral radius < 1.0 & V-cycle SPD
        nf_b = size(asm_b.Kred, 1)
        for om in (0.85, 0.95)
            mg_om = QuaST.make_semquad_mg(ss_b, qt_b, 2, :free, false, one2,
                                          asm_b.Kred; operator=:sparse,
                                          smoother=:vanka, omega=om,
                                          smoothing=:uniform, mg_threads=1)
            vl = mg_om.vanka[end]
            # Power-estimate single-sweep rho(scale * B_0 * A)
            eff_w = min(1.5 * om, 1.0)
            scale = eff_w / (1.10 * max(vl.lam_max, 1.0))
            v = randn(rng, nf_b); v ./= norm(v)
            Av = similar(v); Bv = similar(v)
            ray = 0.0
            for _ in 1:25
                mul!(Av, asm_b.Kred, v)
                QuaST._semquad_vanka_raw_apply!(Bv, Av, vl, 1, nothing)
                ray = scale * dot(Av, Bv) / dot(v, Av)
                v .= Bv ./ norm(Bv)
            end
            @test ray < 1.0
            # Symmetrized V-cycle stays strictly SPD
            for _ in 1:5
                r = randn(rng, nf_b)
                z = QuaST.semquad_mg_apply(mg_om, r)
                @test dot(r, z) > 0.0
            end
        end

        # 4. _semquad_resolve_mg_smoother policy
        eta_hc = (x, y) -> (hypot(x - 0.5, y - 0.5) < 0.2 ? 1.0e5 : 1.0)
        @test QuaST._semquad_resolve_mg_smoother(:auto, ss_b.su.geom, 2, nothing, one2, ss_b.su) === :jacobi
        @test QuaST._semquad_resolve_mg_smoother(:auto, ss_b.su.geom, 4, nothing, eta_hc, ss_b.su) === :jacobi
        @test QuaST._semquad_resolve_mg_smoother(:vanka, ss_b.su.geom, 2, nothing, one2, ss_b.su) === :vanka

        qt_a2 = _g329_uniform(3; cx=1, cy=4, seam=:periodic)
        g_ann = PolarAnnulus(1.22, 2.22, 2pi; seam=:periodic)
        ss_a2 = make_semstokes(qt_a2, 2; geom=g_ann)
        eta_ann_hi = (x, y) -> 1.0 + (1.0e5 - 1.0) * 0.5 * (1.0 - tanh((hypot(x - 1.72, y) - 0.18) / 0.06))
        @test QuaST._semquad_resolve_mg_smoother(:auto, g_ann, 2, nothing, one2, ss_a2.su) === :jacobi
        @test QuaST._semquad_resolve_mg_smoother(:auto, g_ann, 4, nothing, one2, ss_a2.su) === :vanka
        @test QuaST._semquad_resolve_mg_smoother(:auto, g_ann, 2, nothing, eta_ann_hi, ss_a2.su) === :vanka

        # 5. Curved PolarAnnulus p=4 :auto converges cleanly via auto-selected Vanka
        qt_a4 = _g329_uniform(2; cx=1, cy=4, seam=:periodic)
        ss_a4 = make_semstokes(qt_a4, 4; geom=g_ann)
        eta_6 = (x, y) -> 1.0 + 5.0 * (hypot(x, y) - 1.22)
        fx_a = (x, y) -> begin
            r = max(hypot(x, y), 1.0e-12); th = atan(y, x)
            sin(2 * th) * sinpi(r - 1.22) * (x / r)
        end
        fy_a = (x, y) -> begin
            r = max(hypot(x, y), 1.0e-12); th = atan(y, x)
            sin(2 * th) * sinpi(r - 1.22) * (y / r)
        end
        u_a4_mg, p_a4_mg = solve_semquad_stokes_var(
            ss_a4, qt_a4, eta_6, fx_a, fy_a, z2, z2;
            bc=:free, linear=:mg, mg_operator=:matrixfree,
            mg_smoother=:auto, mg_vel_solver=:cg, mg_tol=1.0e-8, mg_maxit=80,
            mg_threads=min(4, Threads.nthreads()))
        @test LAST_SEMSTOKES_RESIDUAL[] < 1.0e-7
        @test LAST_SEMSTOKES_SCHUR_ITERS[] < 50
        u_a4_d, _ = solve_semquad_stokes_var(
            ss_a4, qt_a4, eta_6, fx_a, fy_a, z2, z2; bc=:free, linear=:direct)
        @test norm(u_a4_mg - u_a4_d) / norm(u_a4_d) < 1.0e-6

        # 6. Curved PolarAnnulus p=2 1e5 sinker :auto converges cleanly via auto-selected Vanka
        u_hi_mg, _ = solve_semquad_stokes_var(
            ss_a2, qt_a2, eta_ann_hi, fx_a, fy_a, z2, z2;
            bc=:free, linear=:mg, mg_operator=:matrixfree,
            mg_smoother=:auto, mg_vel_solver=:vcycle, mg_tol=1.0e-8, mg_maxit=120,
            mg_threads=min(4, Threads.nthreads()))
        @test LAST_SEMSTOKES_RESIDUAL[] < 1.0e-7
        u_hi_d, _ = solve_semquad_stokes_var(
            ss_a2, qt_a2, eta_ann_hi, fx_a, fy_a, z2, z2; bc=:free, linear=:direct)
        @test norm(u_hi_mg - u_hi_d) / norm(u_hi_d) < 1.0e-5
    end

    # ========================================================================
    # (b) V2-P1-03: Zero-alloc semquad_mg_apply!, low-alloc saddle hot loop,
    #     threaded semquad_eta_field bitwise parity & default threshold
    # ========================================================================
    @testset "(b) Allocation diet, bitwise apply! & eta_field threading" begin
        @test QuaST.SEMQUAD_MG_SERIAL_DOFS[] == 4096

        qt = _g329_uniform(4)
        ss = make_semstokes(qt, 2)
        eta_v = (x, y) -> 1.0 + 4.0 * x * y
        for sm in (:jacobi, :vanka), cyc in (1, 2)
            mg = QuaST.make_semquad_mg(ss, qt, 2, :free, false, eta_v, nothing;
                                       operator=:matrixfree, smoother=sm,
                                       cycles=cyc, mg_threads=1)
            nf = mg.geo.nfs[end]
            b = [sin(0.1 * i) for i in 1:nf]
            z_alloc = QuaST.semquad_mg_apply(mg, b)
            z_inp = zeros(Float64, nf)
            QuaST.semquad_mg_apply!(z_inp, mg, b)
            @test reinterpret(UInt64, z_inp) == reinterpret(UInt64, z_alloc)
            # Warm zero-allocation check (1-thread V-cycle allocates 0 bytes!)
            bytes_vc = @allocated QuaST.semquad_mg_apply!(z_inp, mg, b)
            @test bytes_vc == 0
        end

        # Threaded semquad_eta_field bitwise identical to serial
        op = QuaST.semquad_kop(ss, qt)
        e1 = QuaST.semquad_eta_field(op, eta_v; nthreads=1)
        e4 = QuaST.semquad_eta_field(op, eta_v; nthreads=4)
        @test reinterpret(UInt64, e1) == reinterpret(UInt64, e4)

        # Warm semquad_mg_saddle_solve with preallocated work stays ultra-low-alloc
        asm = solve_semquad_stokes_var(ss, qt, one2, z2,
                                       (x, y) -> sinpi(x) * sinpi(y), z2, z2;
                                       bc=:free, assemble_only=true)
        mg1 = QuaST.make_semquad_mg(ss, qt, 2, :free, false, one2, nothing;
                                    operator=:matrixfree, smoother=:jacobi,
                                    mg_threads=1)
        Fp, pscale = QuaST.semquad_mg_pressure_precond(ss, asm.Cu, asm.Cp, asm.Bs,
                                                       asm.Bt, nothing, one2;
                                                       mode=:mass)
        rhs = vcat(asm.fr, asm.gr)
        wk = QuaST.FGMRESWork(length(rhs), 50)
        for vs in (:vcycle, :cg)
            sol0, nit0, rel0, _ = QuaST.semquad_mg_saddle_solve(
                asm.Kred, asm.Bs, asm.Bt, Fp, pscale, rhs, mg1;
                tol=1.0e-10, maxit=50, restart=50, vel_solver=vs, work=wk)
            @test rel0 < 1.0e-10
            GC.gc()
            alloc_sad = @allocated QuaST.semquad_mg_saddle_solve(
                asm.Kred, asm.Bs, asm.Bt, Fp, pscale, rhs, mg1;
                tol=1.0e-10, maxit=50, restart=50, vel_solver=vs, work=wk)
            # Pre-S4 allocated ~5-15 MB here; post-S4 is well under 512 KB
            @test alloc_sad < 512_000
        end
    end

    # ========================================================================
    # (c) V2-P1-06: Stale auto choice in Newton, explicit kwarg preservation,
    #     Kgeo/Kp threading bitwise parity, and nonsymmetric CG guard
    # ========================================================================
    @testset "(c) Solver routing, explicit overrides & Kgeo/Kp threading" begin
        # 1. Explicit mg_operator=:sparse and mg_threads=1 preserved under linear=:auto
        qt5 = _g329_uniform(5)
        ss5 = make_semstokes(qt5, 2)
        fz5 = (x, y) -> sinpi(x) * sinpi(y)
        k_before = QuaST.SEMSTOKES_K_ASSEMBLIES[]
        u_sp, _ = solve_semquad_stokes_var(ss5, qt5, one2, z2, fz5, z2, z2;
                                           bc=:free, linear=:auto,
                                           mg_operator=:sparse, mg_threads=1,
                                           mg_tol=1.0e-8)
        ch = LAST_SEMSTOKES_AUTO_CHOICE[]
        @test ch.choice === :mg
        @test ch.mg_threads == 1
        @test QuaST.SEMSTOKES_K_ASSEMBLIES[] > k_before  # :sparse was honored!
        @test LAST_SEMSTOKES_RESIDUAL[] < 1.0e-7

        # 2. step_newton linear=:auto does NOT inherit poisoned last_auto_choice
        qt4 = _g329_uniform(4)
        ss4 = make_semstokes(qt4, 2)
        sq4 = ss4.su
        pr4 = Params(Ra=1.0e3, H=0.0, eta_law=:expT, deta_T=2.0, bc=:free)
        th0 = [0.05 * cospi(x) * sinpi(y) for (x, y) in sq4.coords]
        make_eta4(th, uf, pf=nothing) = begin
            ef = (x, y) -> eta_at(Tbar(y, pr4.H) + semquad_eval(sq4, th, x, y), y, pr4)[1]
            dT = (x, y) -> deta_dT_at(Tbar(y, pr4.H) + semquad_eval(sq4, th, x, y), y, pr4)
            (ef, dT, nothing)
        end
        dofs4 = 2 * sq4.N + ss4.sp.N
        @test semquad_choose_linear(dofs4, 2.0) === :mg
        # Poison last_auto_choice with identical saddle_dofs -> :direct
        QuaST.current_context().last_auto_choice[] = (
            choice=:direct, effective=:direct, reason="poison",
            saddle_dofs=dofs4, contrast=1.0e6, samples=1, sample_ms=0.0, mg_threads=0)
        k0 = QuaST.SEMSTOKES_K_ASSEMBLIES[]
        st_auto = semquad_step_newton(ss4, qt4, pr4, th0, th0,
                                      zeros(sq4.N), zeros(sq4.N),
                                      zeros(ss4.sp.N), make_eta4;
                                      dt=1.0e-3, dt_prev=1.0e-3, firststep=true,
                                      linear=:auto, tol=1.0e-8)
        @test st_auto.converged
        # Matrix-free MG Newton should NOT assemble global sparse K on smooth contrast=2
        @test QuaST.SEMSTOKES_K_ASSEMBLIES[] == k0

        # 3. Kgeo & Kp threaded bitwise parity on 64-leaf mesh (SemQuad & SemDGP)
        qt_k = _g329_uniform(3) # 64 leaves >= 64 threshold
        for pmode in (:continuous, :discontinuous)
            ss_k = make_semstokes(qt_k, 2; pressure=pmode)
            op_k = QuaST.semquad_kop(ss_k, qt_k; deviatoric=true)
            asm_k = solve_semquad_stokes_var(ss_k, qt_k, one2, z2, fz5, z2, z2;
                                             bc=:free, deviatoric=true,
                                             assemble_only=true)
            rng = MersenneTwister(3292)
            u_state = randn(rng, 2 * ss_k.su.N)
            p_state = randn(rng, ss_k.sp.N)
            etav = QuaST.semquad_eta_lanes(op_k, QuaST.semquad_eta_field(op_k, one2))
            geo_d = QuaST.semquad_kgeo_data(
                op_k, u_state, (x, y, ed) -> -0.3 / max(ed, 1.0e-3);
                etav=etav, geo_spd_safety=0.5)
            kp_d = QuaST._semquad_kp_data(
                op_k, ss_k.sp, u_state, p_state,
                (x, y, ed, pq) -> 0.2 / max(ed, 1.0e-3))
            wk_k = QuaST.SemQuadKWork(op_k)
            par_k = QuaST.SemQuadKPar(op_k, min(4, Threads.nthreads()))
            vu = randn(rng, size(asm_k.Cu, 2))
            vp = randn(rng, size(asm_k.Cp, 2))

            o1 = zeros(Float64, length(vu)); o4 = zeros(Float64, length(vu))
            QuaST.semquad_apply_Ktan_red!(o1, op_k, asm_k.Cu, etav, geo_d, vu, wk_k; par=nothing)
            QuaST.semquad_apply_Ktan_red!(o4, op_k, asm_k.Cu, etav, geo_d, vu, wk_k; par=par_k)
            @test reinterpret(UInt64, o1) == reinterpret(UInt64, o4)

            t1 = zeros(Float64, length(vu)); t4 = zeros(Float64, length(vu))
            QuaST._semquad_apply_Ktan_red_transpose!(t1, op_k, asm_k.Cu, etav, geo_d, vu, wk_k; par=nothing)
            QuaST._semquad_apply_Ktan_red_transpose!(t4, op_k, asm_k.Cu, etav, geo_d, vu, wk_k; par=par_k)
            @test reinterpret(UInt64, t1) == reinterpret(UInt64, t4)

            k1 = zeros(Float64, length(vu)); k4 = zeros(Float64, length(vu))
            QuaST._semquad_apply_Kp_red!(k1, op_k, asm_k.Cu, asm_k.Cp, kp_d, vp; nthreads=1)
            QuaST._semquad_apply_Kp_red!(k4, op_k, asm_k.Cu, asm_k.Cp, kp_d, vp; nthreads=4)
            @test reinterpret(UInt64, k1) == reinterpret(UInt64, k4)
        end

        # 4. Nonsymmetric K + Kgeo (deviatoric=true) with linear=:mg & mg_vel_solver=:cg throws
        ss_g = make_semstokes(_g329_uniform(2), 2)
        @test_throws ArgumentError solve_semquad_stokes_var(
            ss_g, _g329_uniform(2), one2, z2, fz5, z2, z2;
            bc=:free, deviatoric=true, linear=:mg, mg_vel_solver=:cg,
            geo_u=ones(2 * ss_g.su.N), geo_coef=(x, y, ed) -> -0.1)
    end

    # ========================================================================
    # (d) V2-P2-05: Two-phase :x_translation gauge & Darcy CG solver
    # ========================================================================
    @testset "(d) Two-phase periodic :x_translation gauge & Darcy CG" begin
        qt_p = _g329_uniform(2; cx=2, cy=1, Lx=2.0, seam=:periodic_x)
        g_p = CartesianBox(2.0; seam=:periodic_x)
        ss_p = make_semstokes(qt_p, 2; geom=g_p)
        fz_p = (x, y) -> sin(pi * x) * sin(pi * y)

        # Both phi == 0 and phi > 0 must project out :x_translation gauge
        tp0 = solve_semquad_two_phase_stokes(
            ss_p, qt_p, one2, z2, fz_p, 0.0; bc=:free, deviatoric=true)
        M_p = semquad_mass(ss_p.su)
        @test abs(sum(M_p * tp0.ux_s)) < 1.0e-11
        @test tp0.residual < 1.0e-11

        phi_p = (x, y) -> 0.04 * (1.0 + 0.5 * cos(pi * x))
        tp1 = solve_semquad_two_phase_stokes(
            ss_p, qt_p, one2, z2, fz_p, phi_p; bc=:free, deviatoric=true,
            k0=1.0, n_perm=3.0, eta_f=0.1, eta_s=1.0, rho_f_gy=-1.0)
        @test abs(sum(M_p * tp1.ux_s)) < 1.0e-11
        @test tp1.residual < 1.0e-11

        # Darcy compaction :cg matches :direct
        qt_d = _g329_uniform(2)
        sq_d = make_semquad(qt_d, 2)
        ux_d = zeros(sq_d.N); uz_d = zeros(sq_d.N)
        ps_d = [cospi(x) * sinpi(y) for (x, y) in sq_d.coords]
        phi_d = (x, y) -> 0.02 + 0.03 * exp(-((x - 0.5)^2 + (y - 0.5)^2) / 0.05)
        r_dir = solve_semquad_darcy_compaction(
            sq_d, qt_d, ux_d, uz_d, ps_d, phi_d;
            k0=1.0, n_perm=3.0, eta_f=0.05, eta_s=1.0, rho_f_gy=-2.0,
            darcy_solver=:direct)
        r_cg = solve_semquad_darcy_compaction(
            sq_d, qt_d, ux_d, uz_d, ps_d, phi_d;
            k0=1.0, n_perm=3.0, eta_f=0.05, eta_s=1.0, rho_f_gy=-2.0,
            darcy_solver=:cg, darcy_tol=1.0e-12)
        @test norm(r_cg.p_c - r_dir.p_c) / max(norm(r_dir.p_c), 1.0) < 1.0e-9
        @test norm(r_cg.ux_f - r_dir.ux_f) / max(norm(r_dir.ux_f), 1.0) < 1.0e-9
        @test norm(r_cg.uz_f - r_dir.uz_f) / max(norm(r_dir.uz_f), 1.0) < 1.0e-9
        @test_throws ArgumentError solve_semquad_darcy_compaction(
            sq_d, qt_d, ux_d, uz_d, ps_d, phi_d; darcy_solver=:bogus)
    end

    # ========================================================================
    # (e) V2-P1-17 & V2-P2-06: Zero-weight PIC symmetry, zero-alloc SemDGP q=3,
    #     grain eta_ref scaling & MaterialSpec grain activation
    # ========================================================================
    @testset "(e) PIC symmetry, SemDGP q=3 zero-alloc & grain fixes" begin
        # 1. Symmetric multi-leaf average on zero-weight shared node
        qt2 = Quadtree(1; Lx=2.0, cells_x=2, cells_y=1)
        sq2 = make_semquad(qt2, 2)
        # Put one tracer strictly at x=0.1 (left leaf interior, C=0) and one at x=1.9
        # (right leaf interior, C=1) -> shared interface x=1.0 nodes get 0 bilinear weight
        sw = TracerSwarm([0.1, 1.9], [0.5, 0.5], reshape([0.0, 1.0], 1, 2),
                         [sq2.leaves[1], sq2.leaves[2]], ["c"])
        c_proj = project_tracers_to_semquad(sw, sq2, qt2; field=1,
                                            method=:lumped, fallback=0.25)
        # Interface nodes at x == 1.0 must average left(0.0) & right(1.0) -> exact 0.5
        iface_ids = [i for (i, (x, y)) in enumerate(sq2.coords) if abs(x - 1.0) < 1.0e-12]
        @test !isempty(iface_ids)
        for gid in iface_ids
            @test isapprox(c_proj[gid], 0.5; atol=1.0e-14)
        end

        # 2. _dgp_basis! for q=3 allocates 0 bytes & matches exact Legendre products
        vals = Vector{Float64}(undef, 10)
        X = 0.37; Y = -0.61
        QuaST._dgp_basis!(vals, 3, X, Y) # warmup
        @test (@allocated QuaST._dgp_basis!(vals, 3, X, Y)) == 0
        p2x = 0.5 * (3 * X^2 - 1); p2y = 0.5 * (3 * Y^2 - 1)
        p3x = 0.5 * X * (5 * X^2 - 3); p3y = 0.5 * Y * (5 * Y^2 - 3)
        ref = [1.0, X, Y, p2x, X * Y, p2y, p3x, p2x * Y, X * p2y, p3y]
        @test maximum(abs, vals .- ref) < 1.0e-15

        # 3. grain_dislocation_work respects pr.eta_ref
        qt_g = _g329_uniform(1)
        sq_g = make_semquad(qt_g, 2)
        ux_g = [y for (x, y) in sq_g.coords]
        uz_g = zeros(sq_g.N)
        th_g = zeros(sq_g.N)
        dg_g = ones(sq_g.N)
        pr_g1 = Params(Ra=1.0, H=0.0, eta_law=:expT, deta_T=1.0, eta_ref=1.0,
                       grain_m=2.0, grain_recryst=1.0)
        pr_g10 = Params(Ra=1.0, H=0.0, eta_law=:expT, deta_T=1.0, eta_ref=10.0,
                        grain_m=2.0, grain_recryst=1.0)
        w1 = QuaST.grain_dislocation_work(sq_g, pr_g1, th_g, ux_g, uz_g, dg_g)
        w10 = QuaST.grain_dislocation_work(sq_g, pr_g10, th_g, ux_g, uz_g, dg_g)
        @test maximum(abs, w1 .- 10.0 .* w10) < 1.0e-13 * maximum(abs, w1)

        # 4. MaterialSpec with grain_m > 0 activates grain_on in run_semquad_simulation
        m1 = MaterialSpec(; name="bg", eta_law=:composite, eta_T0=0.5,
                          comp_Ad=1.0, comp_Ed=0.0,
                          comp_As=0.0, comp_Es=0.0, grain_m=3.0)
        m2 = MaterialSpec(; name="c1", eta_law=:const, eta_const=2.0)
        mm = MaterialModel([m1, m2])
        pr_mm = Params(Ra=10.0, H=0.0, eta_law=:expT, deta_T=1.0, bc=:free)
        @test !QuaST.grain_active(pr_mm)
        dg0 = init_dg_field(sq_g, (x, y) -> x < 0.5 ? 1.0 : 0.0; name="c1")
        res_mm = run_semquad_simulation(qt_g, pr_mm, zeros(sq_g.N); p=2,
                                        tstop=Inf, maxsteps=1, dt0=1.0e-3,
                                        dtmax=1.0e-3, linear=:direct,
                                        material_model=mm, dg_fields=[dg0])
        @test res_mm.grain_size !== nothing
        @test length(res_mm.grain_size) == sq_g.N
    end

    # ========================================================================
    # (f) V2-P2-08: Documented invert_semquad_parameters snippet runs cleanly
    # ========================================================================
    @testset "(f) Documented invert_semquad_parameters example runs" begin
        qt_i = Quadtree(2; Lx=1.0, cells_x=4, cells_y=4)
        ss_i = make_semstokes(qt_i, 2)
        sq_i = ss_i.su
        pr_true = Params(Ra=5.0e2, H=0.0, eta_law=:expT, deta_T=5.0, bc=:free)
        pr_init = Params(Ra=4.0e2, H=0.0, eta_law=:expT, deta_T=5.0, bc=:free)
        dts = fill(2.0e-3, 3)
        make_eta_for_pr(pr_loc) = (th, ufull, pfull=nothing) -> begin
            ef = (x, y) -> eta_at(Tbar(y, pr_loc.H) + semquad_eval(sq_i, th, x, y), y, pr_loc)[1]
            dT = (x, y) -> deta_dT_at(Tbar(y, pr_loc.H) + semquad_eval(sq_i, th, x, y), y, pr_loc)
            (ef, dT, nothing)
        end
        th_true = [0.05 * cospi(x) * sinpi(y) for (x, y) in sq_i.coords]
        fwd = solve_semquad_adjoint_revolve(
            ss_i, qt_i, pr_true, th_true, dts, make_eta_for_pr(pr_true),
            (n, st) -> (zeros(2 * sq_i.N), zeros(ss_i.sp.N), zeros(sq_i.N));
            snaps=2)
        th_obs = fwd.final_state.theta
        target_fn(n, st) = n == length(dts) ?
            (0.5 * sum(abs2, st.theta .- th_obs), zeros(2 * sq_i.N),
             zeros(ss_i.sp.N), st.theta .- th_obs) :
            (0.0, zeros(2 * sq_i.N), zeros(ss_i.sp.N), zeros(sq_i.N))
        inv_p = invert_semquad_parameters(ss_i, qt_i, pr_init, th_true, dts,
                                          make_eta_for_pr(pr_init),
                                          target_fn, [:Ra];
                                          make_eta_for_pr=make_eta_for_pr,
                                          snaps=2, maxiter=6, gtol=1.0e-10)
        @test isfinite(inv_p.objective)
        @test abs(inv_p.values[:Ra] - 5.0e2) < abs(4.0e2 - 5.0e2)
    end
end
