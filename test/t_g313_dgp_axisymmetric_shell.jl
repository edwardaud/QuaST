# G313: Stage W3 — Locally conservative discontinuous pressure elements
# Q_p / P_{-(p-1)} (`SemDGP`, Arnold-Boffi-Falk 2002 / ASPECT FE_DGP) and
# 2-D Axisymmetric Spherical Shell (`AxisymmetricShell`, 3-D revolution measure
# 2*pi*R, hoop strain rate u_R/R, exact 3-D spherical 1/r base state).
using Test, QuaST, LinearAlgebra, SparseArrays

function _g313_uniform_tree(L::Int; cells_x::Int=1, cells_y::Int=1,
                            Lx::Float64=cells_x / cells_y, maxlevel::Int=max(L, 4))
    qt = Quadtree(maxlevel; Lx=Lx, cells_x=cells_x, cells_y=cells_y)
    for _ in 1:L
        for lf in collect(qt.leaves)
            refine!(qt, lf)
        end
    end
    balance!(qt)
    return qt
end

function _g313_amr_box()
    qt = _g313_uniform_tree(2; maxlevel=5)
    for lf in collect(qt.leaves)
        hx = 1.0 / (1 << lf[1])
        hy = 1.0 / (1 << lf[1])
        xc = (lf[2] + 0.5) * hx
        yc = (lf[3] + 0.5) * hy
        if xc < 0.5 && yc < 0.5
            refine!(qt, lf)
        end
    end
    balance!(qt)
    return qt
end

# Compute L2 velocity error and zero-mean L2 pressure error on any geometry
# using Gauss quadrature (matching exact geometry measure).
function _g313_l2_errors(ss::SemStokes, u::Vector{Float64}, pv::Vector{Float64},
                         uex::Function, vex::Function, pex::Function)
    su = ss.su; sp = ss.sp; g = su.geom
    nu = su.N; n = su.p + 1
    fd = make_fedata(su.p, sp.p)
    is_box = g isa CartesianBox
    is_dgp = sp isa SemDGP
    pvals = is_dgp ? Vector{Float64}(undef, sp.nloc) : Float64[]
    q1 = sp.p + 1
    eu2 = 0.0; u2 = 0.0
    pdiff_int = 0.0; vol = 0.0
    # Pass 1: velocity error + mean pressure shift
    for lf in su.leaves
        uids = su.elem[lf]; pids = sp.elem[lf]
        lm = is_box ? nothing : leaf_metric(g, su, lf, fd)
        hx = is_box ? QuaST.leaf_hx(su, lf[1]) : 0.0
        hy = is_box ? QuaST.leaf_hy(su, lf[1]) : 0.0
        x0 = is_box ? lf[2] * hx : 0.0
        y0 = is_box ? lf[3] * hy : 0.0
        xc = 0.0; yc = 0.0; inv_sx = 1.0; inv_sy = 1.0
        if is_dgp
            li = sp.leaf_index[lf]
            xc, yc = sp.centers[li]; sx, sy = sp.scales[li]
            inv_sx = 1.0 / sx; inv_sy = 1.0 / sy
        end
        for qy in 1:fd.nq, qx in 1:fd.nq
            x, y, w = if is_box
                (x0 + 0.5 * (fd.gl_x[qx] + 1.0) * hx,
                 y0 + 0.5 * (fd.gl_x[qy] + 1.0) * hy,
                 0.25 * hx * hy * fd.gl_w[qx] * fd.gl_w[qy])
            else
                xp, yp = quad_point(lm::MappedLeafMetric, su, lf, fd, qx, qy)
                (xp, yp, QuaST.quad_measure(lm::MappedLeafMetric, fd, qx, qy))
            end
            uxh = 0.0; uzh = 0.0
            for j in 1:n, i in 1:n
                b = fd.phi_v[i, qx] * fd.phi_v[j, qy]
                gid = uids[(j - 1) * n + i]
                uxh += u[gid] * b
                uzh += u[nu + gid] * b
            end
            ux_e = uex(x, y); uz_e = vex(x, y)
            eu2 += w * ((uxh - ux_e)^2 + (uzh - uz_e)^2)
            u2 += w * (ux_e^2 + uz_e^2)
            ph = 0.0
            if is_dgp
                QuaST._dgp_basis!(pvals, sp.p, (x - xc) * inv_sx, (y - yc) * inv_sy)
                for m in 1:sp.nloc
                    ph += pv[pids[m]] * pvals[m]
                end
            else
                for b in 1:q1, a in 1:q1
                    ph += pv[pids[(b - 1) * q1 + a]] * fd.phi_p[a, qx] * fd.phi_p[b, qy]
                end
            end
            pdiff_int += w * (ph - pex(x, y))
            vol += w
        end
    end
    pshift = pdiff_int / vol
    ep2 = 0.0; p2 = 0.0
    pmean_ex = 0.0
    for lf in su.leaves
        pids = sp.elem[lf]
        lm = is_box ? nothing : leaf_metric(g, su, lf, fd)
        hx = is_box ? QuaST.leaf_hx(su, lf[1]) : 0.0
        hy = is_box ? QuaST.leaf_hy(su, lf[1]) : 0.0
        x0 = is_box ? lf[2] * hx : 0.0
        y0 = is_box ? lf[3] * hy : 0.0
        xc = 0.0; yc = 0.0; inv_sx = 1.0; inv_sy = 1.0
        if is_dgp
            li = sp.leaf_index[lf]
            xc, yc = sp.centers[li]; sx, sy = sp.scales[li]
            inv_sx = 1.0 / sx; inv_sy = 1.0 / sy
        end
        for qy in 1:fd.nq, qx in 1:fd.nq
            x, y, w = if is_box
                (x0 + 0.5 * (fd.gl_x[qx] + 1.0) * hx,
                 y0 + 0.5 * (fd.gl_x[qy] + 1.0) * hy,
                 0.25 * hx * hy * fd.gl_w[qx] * fd.gl_w[qy])
            else
                xp, yp = quad_point(lm::MappedLeafMetric, su, lf, fd, qx, qy)
                (xp, yp, QuaST.quad_measure(lm::MappedLeafMetric, fd, qx, qy))
            end
            ph = 0.0
            if is_dgp
                QuaST._dgp_basis!(pvals, sp.p, (x - xc) * inv_sx, (y - yc) * inv_sy)
                for m in 1:sp.nloc
                    ph += pv[pids[m]] * pvals[m]
                end
            else
                for b in 1:q1, a in 1:q1
                    ph += pv[pids[(b - 1) * q1 + a]] * fd.phi_p[a, qx] * fd.phi_p[b, qy]
                end
            end
            pe = pex(x, y)
            ep2 += w * (ph - pshift - pe)^2
            p2 += w * pe^2
        end
    end
    return (vel_err=sqrt(eu2), vel_rel=sqrt(eu2 / max(u2, 1.0e-30)),
            pres_err=sqrt(ep2), pres_rel=sqrt(ep2 / max(p2, 1.0e-30)))
end

@testset "G313 Stage W3: SemDGP (Q_p/P_{-(p-1)}) & AxisymmetricShell" begin
    # ========================================================================
    # W3.1: SemDGP basis, block-diagonal mass, exact local conservation
    # ========================================================================
    @testset "W3.1 SemDGP basis, constraints & exact local mass conservation" begin
        qt_amr = _g313_amr_box()
        for q in 0:3
            sp = make_semdgp(qt_amr, q)
            @test sp.nloc == ((q + 1) * (q + 2)) ÷ 2
            @test sp.N == length(qt_amr.leaves) * sp.nloc
            @test isempty(semquad_constraints(sp, qt_amr))
            Mp = assemble_semquad_pressure_mass(sp)
            @test size(Mp) == (sp.N, sp.N)
            # Constant mode 1 on every leaf integrates to total domain area 1.0
            c1 = zeros(Float64, sp.N)
            for li in 1:length(sp.leaves)
                c1[(li - 1) * sp.nloc + 1] = 1.0
            end
            @test isapprox(dot(c1, Mp * c1), 1.0; atol=1e-13)
            # On CartesianBox with constant weight, centered/scaled Legendre
            # polynomials are mutually L2-orthogonal -> Mp is diagonal!
            @test norm(Mp - Diagonal(diag(Mp)), Inf) < 1e-14
        end
        sp1 = make_semdgp(qt_amr, 1)
        @test_throws ArgumentError QuaST.assemble_semquad_pressure_stiffness(sp1)
        @test_throws ArgumentError make_semdgp(qt_amr, -1)
        @test_throws ArgumentError make_semstokes(qt_amr, 2; pressure=:bogus)

        # Polynomial exactness on 2:1 AMR hanging-node box (Q_2 / P_{-1}):
        # u = (2xy, -y^2), p = x - 2y + 0.5 -> div u = 0, -div(2 eps(u)) + grad p = (1, 0)
        ss_dgp = make_semstokes(qt_amr, 2; pressure=:discontinuous)
        @test ss_dgp.sp isa SemDGP
        @test ss_dgp.sp.nloc == 3
        uex(x, y) = 2.0 * x * y
        vex(x, y) = -y * y
        pex(x, y) = x - 2.0 * y + 0.5
        eta1(x, y) = 1.0
        fx(x, y) = 1.0
        fz(x, y) = 0.0
        u_d, p_d, _, _, _ = solve_semquad_stokes_var(
            ss_dgp, qt_amr, eta1, fx, fz, uex, vex; bc=:rigid, linear=:direct)
        errs = _g313_l2_errors(ss_dgp, u_d, p_d, uex, vex, pex)
        @test errs.vel_err < 1e-12
        @test errs.pres_err < 1e-12
        lc = semquad_local_mass_conservation(ss_dgp, u_d)
        @test lc.max_abs < 1e-13
        @test lc.l2 < 1e-13

        # Sharp 1e4 density-jump interface on 2:1 AMR mesh:
        # Compare Q_2/Q_1 vs Q_2/P_{-1} local elementwise divergence!
        ss_cg = make_semstokes(qt_amr, 2; pressure=:continuous)
        fz_jump(x, y) = y < 0.5 ? 1.0e4 * (1.0 + 0.2 * sinpi(x)) : 0.0
        z2(x, y) = 0.0
        u_cg, _, _, _, _ = solve_semquad_stokes_var(
            ss_cg, qt_amr, eta1, z2, fz_jump, z2, z2; bc=:free, linear=:direct)
        u_dg, p_dg, _, _, _ = solve_semquad_stokes_var(
            ss_dgp, qt_amr, eta1, z2, fz_jump, z2, z2; bc=:free, linear=:direct)
        lc_cg = semquad_local_mass_conservation(ss_cg, u_cg)
        lc_dg = semquad_local_mass_conservation(ss_dgp, u_dg)
        @test lc_dg.max_abs < 1e-10
        @test lc_cg.max_abs > 1e-3
        @test lc_dg.max_abs < 1e-6 * lc_cg.max_abs

        # SemDGP VTK export works cleanly
        tmp_vtu = tempname() * ".vtu"
        export_vtu(tmp_vtu, ss_dgp.su; fields=Dict("ux" => u_dg[1:ss_dgp.su.N]),
                   p_field=p_dg, sp=ss_dgp.sp)
        @test isfile(tmp_vtu) && filesize(tmp_vtu) > 100
        rm(tmp_vtu; force=true)
    end

    # ========================================================================
    # W3.2: Arnold-Boffi-Falk (2002) optimal convergence on curved geometries
    # ========================================================================
    @testset "W3.2 SemDGP optimal convergence on CurvedBox & PolarAnnulus" begin
        eta1(x, y) = 1.0

        # (a) CurvedBox: psi = sin(pi x) sin(pi y) has exact zero boundary flux
        uex_c(x, y) = pi * sinpi(x) * cospi(y)
        vex_c(x, y) = -pi * cospi(x) * sinpi(y)
        pex_c(x, y) = cospi(x) * sinpi(y)
        fx_c(x, y) = 2.0 * pi^2 * uex_c(x, y) - pi * sinpi(x) * sinpi(y)
        fz_c(x, y) = 2.0 * pi^2 * vex_c(x, y) + pi * cospi(x) * cospi(y)

        g_cb = CurvedBox(0.12, 1.0)
        verrs = Float64[]; perrs = Float64[]
        for L in 1:3
            qt = _g313_uniform_tree(L; maxlevel=4)
            ss = make_semstokes(qt, 2; geom=g_cb, pressure=:discontinuous)
            u, pv, _, _, _ = solve_semquad_stokes_var(
                ss, qt, eta1, fx_c, fz_c, uex_c, vex_c; bc=:rigid, linear=:direct)
            e = _g313_l2_errors(ss, u, pv, uex_c, vex_c, pex_c)
            push!(verrs, e.vel_err); push!(perrs, e.pres_err)
            lc = semquad_local_mass_conservation(ss, u)
            @test lc.max_abs < 1e-12
        end
        @test log2(verrs[2] / verrs[3]) > 2.85
        @test log2(perrs[2] / perrs[3]) > 1.85

        # (b) PolarAnnulus(R0, R1, pi/2): exact swirling degree-5 flow
        #     u = (-y, x) * (r^2 - R0^2) * (R1^2 - r^2), p = x^2 - y^2 + 0.5 x y
        #     div u == 0, u == 0 on r=R0/R1, exact zero discrete net flux on phi=0, pi/2!
        R0a = 1.22; R1a = 2.22; ssum = R0a^2 + R1a^2; sprod = R0a^2 * R1a^2
        Fsw(s) = (s - R0a^2) * (R1a^2 - s)
        uex_a(x, y) = -y * Fsw(x^2 + y^2)
        vex_a(x, y) = x * Fsw(x^2 + y^2)
        pex_a(x, y) = x^2 - y^2 + 0.5 * x * y
        fx_a(x, y) = y * (8.0 * ssum - 24.0 * (x^2 + y^2)) + 2.0 * x + 0.5 * y
        fz_a(x, y) = -x * (8.0 * ssum - 24.0 * (x^2 + y^2)) - 2.0 * y + 0.5 * x

        g_pa = PolarAnnulus(R0a, R1a, 0.5 * pi)
        verrs_a = Float64[]; perrs_a = Float64[]
        for L in 1:3
            qt = _g313_uniform_tree(L; maxlevel=4)
            ss = make_semstokes(qt, 2; geom=g_pa, pressure=:discontinuous)
            u, pv, _, _, _ = solve_semquad_stokes_var(
                ss, qt, eta1, fx_a, fz_a, uex_a, vex_a; bc=:rigid, linear=:direct)
            e = _g313_l2_errors(ss, u, pv, uex_a, vex_a, pex_a)
            push!(verrs_a, e.vel_err); push!(perrs_a, e.pres_err)
            lc = semquad_local_mass_conservation(ss, u)
            @test maximum(abs, lc.leaf_divs[2:end]) < 1e-12
            @test abs(lc.leaf_divs[1] - lc.sum_div) < 1e-12
            @test lc.max_abs < 1e-10
        end
        @test log2(verrs_a[2] / verrs_a[3]) > 2.85
        @test log2(perrs_a[2] / perrs_a[3]) > 1.85
    end

    # ========================================================================
    # W3.3: SemDGP with MG preconditioners, Newton, AMR & checkpointing
    # ========================================================================
    @testset "W3.3 SemDGP MG preconditioners, Newton, AMR & checkpoint restart" begin
        qt = _g313_amr_box()
        ss = make_semstokes(qt, 2; pressure=:discontinuous)
        eta_var(x, y) = exp(log(1000.0) * (1.0 - y) * (0.5 + 0.5 * cospi(x)))
        z2(x, y) = 0.0
        fz(x, y) = 1.0e3 * sinpi(y) * cospi(x)

        u_dir, p_dir, _, _, _ = solve_semquad_stokes_var(
            ss, qt, eta_var, z2, fz, z2, z2; bc=:free, linear=:direct)

        # Refuse :stiffness and :pcd on SemDGP
        @test_throws ArgumentError solve_semquad_stokes_var(
            ss, qt, eta_var, z2, fz, z2, z2; bc=:free, linear=:mg,
            mg_pressure_mode=:stiffness)
        @test_throws ArgumentError solve_semquad_stokes_var(
            ss, qt, eta_var, z2, fz, z2, z2; bc=:free, linear=:mg,
            mg_pressure_precond=:pcd)

        # :scaled_mass, :bfbt, and :auto all match :direct and conserve mass locally
        for pre in (:scaled_mass, :bfbt, :auto)
            u_mg, p_mg, _, _, _ = solve_semquad_stokes_var(
                ss, qt, eta_var, z2, fz, z2, z2; bc=:free, linear=:mg,
                mg_operator=:matrixfree, mg_pressure_precond=pre, mg_tol=1e-10)
            @test norm(u_mg - u_dir) / norm(u_dir) < 1e-7
            @test semquad_local_mass_conservation(ss, u_mg).max_abs < 1e-9
        end

        # Full driver run with pressure=:discontinuous + Newton + AMR + checkpoint
        qt_r = _g313_uniform_tree(2; maxlevel=4)
        pr = Params(Ra=1.0e4, deta_T=10.0, eta_law=:expT, bc=:free)
        sq0 = make_semquad(qt_r, 2)
        th0 = [0.05 * cospi(x) * sinpi(y) for (x, y) in sq0.coords]
        ckpt = tempname() * ".h5"
        try
            res_d = run_semquad_simulation(
                deepcopy(qt_r), pr, copy(th0);
                p=2, pressure=:discontinuous, tstop=2.0e-3, dt0=5.0e-4,
                maxsteps=3, linear=:direct, maxpic=6, pic_tol=1e-6,
                pic_mode=:newton, amr_every=2, refine_frac=0.25,
                checkpoint_path=ckpt, checkpoint_every=3)
            @test res_d.ss.sp isa SemDGP
            @test semquad_local_mass_conservation(res_d.ss, res_d.ux, res_d.uz).max_abs < 1e-10
            @test isfile(ckpt)

            # Newton-MG parity with SemDGP
            res_mg = run_semquad_simulation(
                deepcopy(qt_r), pr, copy(th0);
                p=2, pressure=:discontinuous, tstop=2.0e-3, dt0=5.0e-4,
                maxsteps=3, linear=:mg, mg_tol=1e-9, maxpic=6, pic_tol=1e-6,
                pic_mode=:newton, amr_every=2, refine_frac=0.25)
            @test isapprox(res_mg.history[end][3], res_d.history[end][3]; rtol=1e-5)
            @test semquad_local_mass_conservation(res_mg.ss, res_mg.ux, res_mg.uz).max_abs < 1e-7

            # Restart with matching pressure=:discontinuous succeeds; mismatch refuses
            res_cont = run_semquad_simulation(
                deepcopy(qt_r), pr, copy(th0);
                p=2, pressure=:discontinuous, tstop=3.0e-3, dt0=5.0e-4,
                maxsteps=4, linear=:direct, maxpic=6, pic_tol=1e-6,
                pic_mode=:newton, amr_every=2, refine_frac=0.25,
                restart_from=ckpt)
            @test res_cont.ss.sp isa SemDGP
            @test_throws ArgumentError run_semquad_simulation(
                deepcopy(qt_r), pr, copy(th0);
                p=2, pressure=:continuous, tstop=3.0e-3, dt0=5.0e-4,
                maxsteps=4, linear=:direct, maxpic=6, pic_tol=1e-6,
                pic_mode=:newton, amr_every=2, refine_frac=0.25,
                restart_from=ckpt)
        finally
            rm(ckpt; force=true)
        end

        # SemDGP L2 transfer across AMR preserves integral of linear pressure
        qt_f = _g313_uniform_tree(2; maxlevel=4)
        sp_c = make_semdgp(qt_f, 1)
        pv_c = Float64[1.5 * sp_c.centers[li][1] - 0.7 * sp_c.centers[li][2] + 2.0
                       for li in 1:length(sp_c.leaves) for m in 1:sp_c.nloc]
        # Set exact linear function p(x,y) = 2.0 + 1.5*x - 0.7*y in Legendre coords
        for li in 1:length(sp_c.leaves)
            xc, yc = sp_c.centers[li]; sx, sy = sp_c.scales[li]
            b = (li - 1) * sp_c.nloc
            pv_c[b + 1] = 2.0 + 1.5 * xc - 0.7 * yc
            pv_c[b + 2] = 1.5 * sx
            pv_c[b + 3] = -0.7 * sy
        end
        qt_ref = deepcopy(qt_f)
        refine!(qt_ref, first(sort(collect(qt_ref.leaves))))
        balance!(qt_ref)
        sp_f = make_semdgp(qt_ref, 1)
        pv_f = transfer_semquad(sp_c, pv_c, sp_f)
        @test isapprox(semquad_eval(sp_f, pv_f, 0.37, 0.61), 2.0 + 1.5 * 0.37 - 0.7 * 0.61; atol=1e-13)
    end

    # ========================================================================
    # W3.4: AxisymmetricShell geometry, 3-D volume/area & Laplacian
    # ========================================================================
    @testset "W3.4 AxisymmetricShell exact 3-D measures, Laplacian & conduction" begin
        R0 = 1.22; R1 = 2.22
        g_full = AxisymmetricShell(R0, R1)
        @test geometry_name(g_full) === :AxisymmetricShell
        @test geometry_stamp(g_full) != geometry_stamp(PolarAnnulus(R0, R1, pi))
        @test occursin("AxisymmetricShell", geometry_identity(g_full))
        bnds = boundaries(g_full)
        @test bnds[1].tag === :inner && bnds[2].tag === :outer
        @test bnds[3].kind === :symmetry && bnds[3].tag === :south_axis
        @test bnds[4].kind === :symmetry && bnds[4].tag === :north_axis
        @test nu_wall_sides(g_full) === (:xminus, :xplus)

        # Validation guards
        @test_throws ArgumentError AxisymmetricShell(0.0, 1.0)
        @test_throws ArgumentError AxisymmetricShell(2.0, 1.0)
        @test_throws ArgumentError AxisymmetricShell(1.0, 2.0; phi_min=0.3, phi_max=0.1)
        @test_throws ArgumentError AxisymmetricShell(1.0, 2.0; phi_min=-2.0, phi_max=0.5)

        qt = _g313_uniform_tree(2; cells_x=2, cells_y=4, maxlevel=4)
        sq = make_semquad(qt, 2; geom=g_full)
        fd = make_fedata(2, 1)
        vol_exact = (4.0 / 3.0) * pi * (R1^3 - R0^3)
        a0_exact = 4.0 * pi * R0^2
        a1_exact = 4.0 * pi * R1^2
        @test isapprox(total_measure(g_full, sq, fd), vol_exact; rtol=1e-6)
        @test isapprox(boundary_measure(g_full, sq, :xminus), a0_exact; rtol=1e-6)
        @test isapprox(boundary_measure(g_full, sq, :xplus), a1_exact; rtol=1e-6)
        # 3-D core-to-mantle surface area ratio f^2 = (R0/R1)^2
        @test isapprox(boundary_measure(g_full, sq, :xminus) /
                       boundary_measure(g_full, sq, :xplus), (R0 / R1)^2; rtol=1e-6)
        # Polar symmetry axes are 1-D lines with zero 3-D area
        @test boundary_measure(g_full, sq, :yminus) == 0.0
        @test boundary_measure(g_full, sq, :yplus) == 0.0

        # Partial latitude zone exact volume & area
        g_zone = AxisymmetricShell(R0, R1; phi_min=-pi / 3, phi_max=pi / 4)
        bz = boundaries(g_zone)
        @test bz[3].kind === :wall && bz[4].kind === :wall
        sq_z = make_semquad(qt, 2; geom=g_zone)
        sdiff = sin(pi / 4) - sin(-pi / 3)
        @test isapprox(total_measure(g_zone, sq_z, fd),
                       (2.0 / 3.0) * pi * (R1^3 - R0^3) * sdiff; rtol=1e-6)
        @test isapprox(boundary_measure(g_zone, sq_z, :xplus),
                       2.0 * pi * R1^2 * sdiff; rtol=1e-6)

        # 3-D cylindrical/spherical Laplacian via map_curvature:
        # lap_{3D}(r^2) = 6 (NOT 4!), lap_{3D}(1/r) = 0 (converges with h-refinement)
        err_invr_levels = Float64[]
        for Llap in (1, 2)
            sq4 = make_semquad(_g313_uniform_tree(Llap; cells_x=2, cells_y=4), 4; geom=g_full)
            fd4 = make_fedata(4, 3)
            rule4 = QuaST.gll_rule_cached(4)
            d2tab4 = [lagrange_d2(rule4, fd4.gl_x[k])[3] for k in 1:fd4.nq]
            f_r2 = Float64[x^2 + y^2 for (x, y) in sq4.coords]
            f_invr = Float64[1.0 / hypot(x, y) for (x, y) in sq4.coords]
            max_err_r2 = 0.0; max_err_invr = 0.0
            n4 = 5
            for lf in sq4.leaves
                ids = sq4.elem[lf]
                mc = QuaST.map_curvature(g_full, sq4, lf, fd4)
                for qy in 1:fd4.nq, qx in 1:fd4.nq
                    lr2 = 0.0; linvr = 0.0
                    for j in 1:n4, i in 1:n4
                        lp = QuaST.lap_phi(mc, fd4, d2tab4, qx, qy, i, j)
                        gid = ids[(j - 1) * n4 + i]
                        lr2 += f_r2[gid] * lp
                        linvr += f_invr[gid] * lp
                    end
                    max_err_r2 = max(max_err_r2, abs(lr2 - 6.0))
                    max_err_invr = max(max_err_invr, abs(linvr))
                end
            end
            @test max_err_r2 < 1e-4
            push!(err_invr_levels, max_err_invr)
        end
        @test err_invr_levels[1] < 5e-3
        @test err_invr_levels[2] < 5e-4
        @test err_invr_levels[1] / err_invr_levels[2] > 6.0

        # Exact 3-D spherical 1/r conduction fixed point (H = 0 and H = 1.5)
        for Hval in (0.0, 1.5)
            pr_c = Params(Ra=0.0, H=Hval, bc=:free)
            th0 = zeros(Float64, sq.N)
            ux0 = zeros(Float64, sq.N)
            th1 = solve_semquad_energy(sq, qt, pr_c, th0, th0, ux0, ux0, 1.0e-2, 1.0e-2, true)
            @test maximum(abs, th1) < 1e-12
            nut, nub = semquad_nu_walls(sq, qt, th1, pr_c)
            @test isapprox(nut, 1.0; atol=1e-10)
            @test isapprox(nub, 1.0; atol=1e-10)
            nut_c, nub_c = semquad_nu_cbf(sq, qt, pr_c, th1, ux0, ux0)
            @test isapprox(nut_c, 1.0; atol=1e-10)
            @test isapprox(nub_c, 1.0; atol=1e-10)
            # Verify 3-D spherical conductive heat flux balance:
            # A_1 * (-dTbar/dr(R1)) - A_0 * (-dTbar/dr(R0)) == H * V_shell
            bref, tref = QuaST.semquad_base_wall_refs(pr_c, g_full)
            @test isapprox(a1_exact * tref - a0_exact * bref, Hval * vol_exact; atol=1e-11)
        end
    end

    # ========================================================================
    # W3.5: Axisymmetric 3-D Stokes MMS (nonzero hoop term u_R/R), MF/MG parity,
    #       and AxisymmetricShell + SemDGP orthogonality
    # ========================================================================
    @testset "W3.5 AxisymmetricShell 3-D Stokes MMS, MF/MG parity & SemDGP" begin
        R0 = 1.22; R1 = 2.22
        g_ax = AxisymmetricShell(R0, R1)
        # Exact 3-D incompressible axisymmetric flow with nonzero hoop strain
        # rate (eps_RR != eps_phiphi, div_{3D} u == 0) and odd-in-z normal flux
        # so the discrete boundary flux vanishes to machine precision on every mesh:
        #   Psi(R, z) = 0.25 R^4 z^2 - 0.5 R^2 z^4
        #   u_R = -0.5 R^3 z + 2 R z^3,  u_z = R^2 z^2 - z^4,  p = R^2 - z^2
        #   -div(2 eps(u)) + grad p = (-8 R z + 2 R, -2 R^2 + 8 z^2 - 2 z)
        uex(x, y) = -0.5 * x^3 * y + 2.0 * x * y^3
        vex(x, y) = x^2 * y^2 - y^4
        pex(x, y) = x^2 - y^2
        fx(x, y) = -8.0 * x * y + 2.0 * x
        fz(x, y) = -2.0 * x^2 + 8.0 * y^2 - 2.0 * y
        eta1(x, y) = 1.0

        # Matrix-free K (scalar, blocked, threaded) & diagonal exactness vs sparse K
        # for BOTH deviatoric=false and deviatoric=true on non-divergence-free v!
        qt_chk = _g313_uniform_tree(1; cells_x=2, cells_y=4, maxlevel=4)
        ss_chk = make_semstokes(qt_chk, 2; geom=g_ax)
        eta_v(x, y) = 1.0 + 0.4 * (x / R1) + 0.3 * (y / R1)^2
        vtest = Float64[0.3 * sin(i) + 0.1 * cos(2i) for i in 1:(2 * ss_chk.su.N)]
        for dev in (false, true)
            sys = solve_semquad_stokes_var(
                ss_chk, qt_chk, eta_v, fx, fz, uex, vex;
                bc=:rigid, deviatoric=dev, assemble_only=true)
            op = semquad_kop(ss_chk, qt_chk; deviatoric=dev)
            @test op isa SemQuadKOpMapped && op.axisym
            etav = semquad_eta_field(op, eta_v)
            work = SemQuadKWork(op)
            y_sp = sys.K * vtest
            y_sc = zeros(Float64, length(vtest))
            y_bl = zeros(Float64, length(vtest))
            QuaST._semquad_apply_K_raw!(y_sc, op, etav, vtest, work; blk=0)
            QuaST._semquad_apply_K_raw!(y_bl, op, etav, vtest, work; blk=32)
            @test norm(y_sc - y_sp) / norm(y_sp) < 1e-13
            @test norm(y_bl - y_sp) / norm(y_sp) < 1e-13
            # Exact reduced diagonal parity
            d_mf = QuaST._semquad_diag_reduced(op, sys.Cu, etav)
            d_sp = diag(sys.Kred)
            @test norm(d_mf - d_sp) / norm(d_sp) < 1e-13
            # Matrix-free Kgeo parity vs sparse Kgeo
            gcoef(x, y, ed) = -0.25 / (1.0 + ed)
            sys_g = solve_semquad_stokes_var(
                ss_chk, qt_chk, eta_v, fx, fz, uex, vex;
                bc=:rigid, deviatoric=dev, geo_u=vtest, geo_coef=gcoef,
                geo_spd_safety=0.9, assemble_only=true)
            kgd = semquad_kgeo_data(op, vtest, gcoef; etav=etav, geo_spd_safety=0.9)
            wtest = Float64[cos(0.7 * i) for i in 1:(2 * ss_chk.su.N)]
            yg_mf = zeros(Float64, length(wtest))
            semquad_apply_Kgeo!(yg_mf, op, kgd, wtest)
            yg_sp = sys_g.Kgeo * wtest
            @test norm(yg_mf - yg_sp) / norm(yg_sp) < 1e-13
        end

        # Optimal convergence on AxisymmetricShell for BOTH Q_2/Q_1 and Q_2/P_{-1}
        for pmode in (:continuous, :discontinuous)
            verrs = Float64[]; perrs = Float64[]
            for L in 0:2
                qt = _g313_uniform_tree(L; cells_x=2, cells_y=4, maxlevel=4)
                ss = make_semstokes(qt, 2; geom=g_ax, pressure=pmode)
                u, pv, _, _, _ = solve_semquad_stokes_var(
                    ss, qt, eta1, fx, fz, uex, vex;
                    bc=:rigid, deviatoric=(pmode === :discontinuous), linear=:direct)
                e = _g313_l2_errors(ss, u, pv, uex, vex, pex)
                push!(verrs, e.vel_err); push!(perrs, e.pres_err)
                if pmode === :discontinuous
                    lc_ax = semquad_local_mass_conservation(ss, u)
                    @test maximum(abs, lc_ax.leaf_divs[2:end]) < 1e-12
                    @test abs(lc_ax.leaf_divs[1] - lc_ax.sum_div) < 1e-12
                    L == 2 && (@test lc_ax.max_abs < 1e-12)
                end
            end
            @test log2(verrs[2] / verrs[3]) > 2.8
            @test log2(perrs[2] / perrs[3]) > 1.85
        end

        # Direct vs matrix-free MG parity on AxisymmetricShell + SemDGP
        qt_mg = _g313_uniform_tree(1; cells_x=2, cells_y=4, maxlevel=4)
        ss_mg = make_semstokes(qt_mg, 2; geom=g_ax, pressure=:discontinuous)
        u_dir, p_dir, _, _, _ = solve_semquad_stokes_var(
            ss_mg, qt_mg, eta_v, fx, fz, uex, vex; bc=:rigid, deviatoric=true, linear=:direct)
        u_mg, p_mg, _, _, _ = solve_semquad_stokes_var(
            ss_mg, qt_mg, eta_v, fx, fz, uex, vex; bc=:rigid, deviatoric=true,
            linear=:mg, mg_operator=:matrixfree, mg_tol=1e-10)
        @test norm(u_mg - u_dir) / norm(u_dir) < 1e-7
        lc_mg = semquad_local_mass_conservation(ss_mg, u_mg)
        @test maximum(abs, lc_mg.leaf_divs[2:end]) < 1e-7
        @test abs(lc_mg.leaf_divs[1] - lc_mg.sum_div) < 1e-7

        # Buoyant axisymmetric convection: mechanical work-dissipation balance
        # Ra * W == U with free-slip inner/outer walls & polar symmetry axes!
        pr_ax = Params(Ra=1.0e4, deta_T=10.0, eta_law=:expT, bc=:free, deviatoric=true)
        sq_ax = make_semquad(qt_mg, 2; geom=g_ax)
        th_ax = [0.05 * sinpi(hypot(x, y) - R0) * (3.0 * (y / hypot(x, y))^2 - 1.0)
                 for (x, y) in sq_ax.coords]
        res_ax = run_semquad_simulation(
            deepcopy(qt_mg), pr_ax, copy(th_ax);
            geom=:axisymmetric_shell, annulus_R0=R0, annulus_R1=R1,
            p=2, pressure=:discontinuous, tstop=2.0e-3, dt0=5.0e-4,
            maxsteps=3, linear=:direct, maxpic=6, pic_tol=1e-6,
            pic_mode=:newton)
        @test res_ax.ss.su.geom isa AxisymmetricShell
        @test res_ax.ss.sp isa SemDGP
        # On curved free-slip spherical shells, every unpinned leaf satisfies
        # int_K div(u_h) dV = 0 to machine precision, while pinned leaf 1 absorbs
        # exactly the global O(h^3) curved-boundary nodal free-slip flux sum_div.
        lc_res = semquad_local_mass_conservation(res_ax.ss, res_ax.ux, res_ax.uz)
        @test maximum(abs, lc_res.leaf_divs[2:end]) < 1e-10
        @test abs(lc_res.leaf_divs[1] - lc_res.sum_div) < 1e-10
        @test isfinite(res_ax.history[end][3]) && isfinite(res_ax.history[end][5])
        @test res_ax.history[end][5] > 0.0
        # Verify Ra * W == U on final axisymmetric state
        lvs_ax = Set(res_ax.ss.su.leaves)
        eta_ax = (x, y) -> semquad_eta_at(res_ax.ss.su, res_ax.theta, x, y, pr_ax, lvs_ax)
        W_ax, U_ax = semquad_work_dissipation(
            res_ax.ss.su, qt_mg, pr_ax, res_ax.theta, res_ax.ux, res_ax.uz, eta_ax)
        @test U_ax > 0.0
        @test isapprox(pr_ax.Ra * W_ax, U_ax; rtol=2e-2)

        # TOML parameter card round-trip for AxisymmetricShell + pressure="discontinuous"
        tmp_toml = tempname() * ".toml"
        try
            save_toml_card(tmp_toml, pr_ax; geom=g_ax,
                           mesh=(p=2, pressure=:discontinuous, maxlevel=4,
                                 cells_x=2, cells_y=4, uniform_level=1))
            card = load_toml_card(tmp_toml)
            @test card.geom isa AxisymmetricShell
            @test card.geom.R0 == R0 && card.geom.R1 == R1
            @test card.geom.phi_min == -0.5 * pi && card.geom.phi_max == 0.5 * pi
            @test card.mesh.pressure === :discontinuous
            msh = make_card_mesh(card)
            @test msh.sq.geom isa AxisymmetricShell
        finally
            rm(tmp_toml; force=true)
        end
    end

    # ========================================================================
    # W3.6: Inference (@max_methods 8) & zero-alloc warm mapped apply preserved
    # ========================================================================
    @testset "W3.6 Type stability (@inferred) & zero-alloc warm mapped apply" begin
        qt_b = _g313_uniform_tree(1; maxlevel=3)
        sq_b = make_semquad(qt_b, 2)
        pr_b = Params(Ra=1.0e4, bc=:free)
        th_b = zeros(Float64, sq_b.N)
        u_b = zeros(Float64, sq_b.N)
        eta1(x, y) = 1.0
        W_b, U_b = @inferred semquad_work_dissipation(sq_b, qt_b, pr_b, th_b, u_b, u_b, eta1)
        @test W_b == 0.0 && U_b == 0.0

        # Warm mapped matrix-free apply stays 0 B on PolarAnnulus AND AxisymmetricShell
        for g_m in (PolarAnnulus(1.22, 2.22, 0.5 * pi), AxisymmetricShell(1.22, 2.22))
            qt_m = _g313_uniform_tree(1; cells_x=2, cells_y=2, maxlevel=3)
            ss_m = make_semstokes(qt_m, 2; geom=g_m)
            op_m = semquad_kop(ss_m, qt_m)
            ev_m = semquad_eta_field(op_m, eta1)
            wk_m = SemQuadKWork(op_m)
            v_m = ones(Float64, 2 * op_m.N)
            out_m = zeros(Float64, 2 * op_m.N)
            semquad_apply_K!(out_m, ss_m, qt_m, ev_m, v_m; work=wk_m)
            allocs = @allocated semquad_apply_K!(out_m, ss_m, qt_m, ev_m, v_m; work=wk_m)
            @test allocs == 0
        end
    end
end
