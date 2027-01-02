# Campaign Y, Stage Y3: All 12 Round-6 P2 Fixes — Contracts, Robustness,
# Diagnostics & Docs Consistency (G351)
#
# Verifies every confirmed P2 defect from `docs/dev/orthogonal_depth_audit_v6.md`:
#   (a) V6-P2-01..02, 04..05:
#       - V6-P2-01: `transfer_semquad(:l2)` coarsening with `old.p < new.p`
#         integrates `phi_old * phi_new` exactly (`p=1 -> 5` reproduces P1 to < 1e-12).
#       - V6-P2-02: Thick-shell `depth` on `PolarAnnulus` / `AxisymmetricShell`
#         returns `R1 - r` (`0.0` at outer surface `r = R1`, `R1 - R0` at `r = R0`).
#       - V6-P2-04: `assemble_semquad_poisson` / `solve_semquad_poisson` explicitly
#         reject non-bounded / mapped geometries with `ArgumentError`.
#       - V6-P2-05: Anisotropic `face_pairs(qt)` reports `hxB` on horizontal faces
#         and `hyB` on vertical faces; `semquad_amr_passes!` honors `top_wall_level`
#         even when `eta` is identically zero.
#   (b) V6-P2-03, 06..07:
#       - V6-P2-03: `FluvialPelagicProcess` converges stiff `n_sp = 0.5 < 1`
#         implicit stream-power equation to `< 1e-12` relative residual.
#       - V6-P2-06: `solve_semquad_stokes` / `semstokes_eval` explicitly reject
#         `SemDGP` with `ArgumentError` (no raw `BoundsError`).
#       - V6-P2-07: BDF2 solvers (`maxwell_advect`, `composition_ev`, `porosity`,
#         `volatile`, `weakening`, `energy`) reject `firststep=false` with
#         non-positive or non-finite `dt_prev` via `ArgumentError`.
#   (c) V6-P2-08..09:
#       - V6-P2-08: Atomic checkpoint save preserves existing `.h5` on invalid
#         payload; load rejects negative leaves, mismatched `fs_prev_*`, and
#         orphaned `comp_ev_prev`; `scripts/quast.jl export` handles partial stress.
#       - V6-P2-09: Chained comparisons in `parse_math_expr` evaluate in O(N) time
#         with zero allocations (eliminating O(2^d) blowup at `d = 25`).
#   (d) V6-P2-10..12:
#       - V6-P2-10: `semquad_heat_budget.u_grad_theta` integrates `u . grad(theta)`
#         (0.0 when `theta == 0`, not `u . grad(T)`).
#       - V6-P2-11: `examples/nusselt_audit.jl` `wall_flux_gauss` differentiates
#         along wall-normal `y` (exact `-pi` for `sinpi(y)` on top wall).
#       - V6-P2-12: `docs/{en,zh}/reference-config.md` `eta_custom` consistency.

using Test
using LinearAlgebra
using HDF5
using QuaST

@testset "G351 Campaign Y Stage Y3: All 12 Round-6 P2 Fixes" begin

    # =========================================================================
    # (a) V6-P2-01, V6-P2-02, V6-P2-04, V6-P2-05
    # =========================================================================
    @testset "G351 (a) V6-P2-01, 02, 04, 05 transfer, depth, Poisson & anisotropic AMR" begin
        # V6-P2-01: :l2 coarsening with old.p=1 -> new.p=5 reproduces linear P1 to < 1e-12
        qt_fine = Quadtree(2; Lx=1.0, cells_x=2, cells_y=2)
        for lf in collect(qt_fine.leaves)
            refine!(qt_fine, lf)
        end
        qt_coarse = Quadtree(2; Lx=1.0, cells_x=2, cells_y=2)
        sq_old = QuaST._make_semquad_space(qt_fine, 1)
        sq_new = make_semquad(qt_coarse, 5)
        f_lin = (x, y) -> 2.0 * x + 3.0 * y + 1.0
        u_old = [f_lin(x, y) for (x, y) in sq_old.coords]
        u_new = transfer_semquad(sq_old, u_old, sq_new; mode=:l2, qt_new=qt_coarse)
        u_ref = [f_lin(x, y) for (x, y) in sq_new.coords]
        @test maximum(abs, u_new .- u_ref) < 1.0e-12
        # Mapped AffineBox parity for p=1 -> p=5
        g_aff = AffineBox((1.1, 0.2, 0.1, 0.9), (0.0, 0.0), 1.0)
        sq_old_m = QuaST._make_semquad_space(qt_fine, 1; geom=g_aff)
        sq_new_m = make_semquad(qt_coarse, 5; geom=g_aff)
        u_old_m = [f_lin(x, y) for (x, y) in sq_old_m.coords]
        u_new_m = transfer_semquad(sq_old_m, u_old_m, sq_new_m; mode=:l2, qt_new=qt_coarse)
        u_ref_m = [f_lin(x, y) for (x, y) in sq_new_m.coords]
        @test maximum(abs, u_new_m .- u_ref_m) < 1.0e-12

        # V6-P2-02: Thick-shell depth on PolarAnnulus & AxisymmetricShell
        g_pa = PolarAnnulus(1.0, 3.0, 0.5 * pi)
        g_ax = AxisymmetricShell(1.0, 3.0)
        @test abs(depth(g_pa, 3.0, 0.0)) < 1.0e-14
        @test abs(depth(g_pa, 1.0, 0.0) - 2.0) < 1.0e-14
        @test abs(depth(g_pa, 2.0, 0.0) + height(g_pa, 2.0, 0.0) - 2.0) < 1.0e-14
        @test abs(depth(g_ax, 3.0, 0.0)) < 1.0e-14
        @test abs(depth(g_ax, 1.0, 0.0) - 2.0) < 1.0e-14
        @test abs(depth(g_ax, 2.0, 0.0) + height(g_ax, 2.0, 0.0) - 2.0) < 1.0e-14

        # V6-P2-04: assemble/solve_semquad_poisson explicitly rejects mapped/periodic geometries
        qt_p = Quadtree(0; Lx=1.0, cells_x=2, cells_y=2)
        sq_pa = make_semquad(qt_p, 2; geom=PolarAnnulus(1.22, 2.22, 0.5 * pi))
        @test_throws ArgumentError assemble_semquad_poisson(sq_pa, qt_p, (x, y) -> 0.0, (x, y) -> x)
        @test_throws ArgumentError solve_semquad_poisson(sq_pa, qt_p, (x, y) -> 0.0, (x, y) -> x)
        qt_per = Quadtree(0; Lx=1.0, cells_x=2, cells_y=2, seam=:periodic_x)
        sq_per = make_semquad(qt_per, 2)
        @test_throws ArgumentError solve_semquad_poisson(sq_per, qt_per, (x, y) -> 0.0, (x, y) -> 0.0)

        # V6-P2-05a: Anisotropic face_pairs(qt) lengths (hx=1.5 on y-faces, hy=0.5 on x-faces)
        qt_an = Quadtree(1; Lx=3.0)
        refine!(qt_an, (0, 0, 0))
        fps_an = face_pairs(qt_an)
        @test length(fps_an) == 4
        for fp in fps_an
            if fp.dir === :xplus || fp.dir === :xminus
                @test abs(fp.len - 0.5) < 1.0e-14
            else
                @test abs(fp.len - 1.5) < 1.0e-14
            end
        end

        # V6-P2-05b: Zero-eta field still forces top_wall_level refinement in semquad_amr_passes!
        qt_tw = Quadtree(3; Lx=1.0, cells_x=2, cells_y=2)
        ss_tw = make_semstokes(qt_tw, 2)
        th_lin = [y for (x, y) in ss_tw.su.coords]  # exact linear => gradient-jump eta == 0
        pr_tw = Params(Ra=1.0e3, H=0.0, bc=:free)
        semquad_amr_passes!(ss_tw, qt_tw, th_lin, th_lin;
                            passes=6, refine_frac=0.5, coarsen_frac=0.0,
                            max_level=3, top_wall_level=3, top_wall_frac=0.1,
                            zero_walls=false, pr=pr_tw)
        top_lvs = [lf[1] for lf in qt_tw.leaves if lf[3] == qt_tw.ny0 * (1 << lf[1]) - 1]
        @test minimum(top_lvs) == 3
    end

    # =========================================================================
    # (b) V6-P2-03, V6-P2-06, V6-P2-07
    # =========================================================================
    @testset "G351 (b) V6-P2-03, 06, 07 FluvialPelagic, solve_const SemDGP & BDF2 dt_prev" begin
        # V6-P2-03: FluvialPelagicProcess stiff n_sp = 0.5 < 1 exact implicit residual < 1e-12
        xs_fp = collect(range(0.0, 1.0; length=11))
        h0_fp = [0.5 * sinpi(x) for x in xs_fp]
        sp_fp = FluvialPelagicProcess(K_sp=1.0e4, m_sp=0.5, n_sp=0.5,
                                      kappa_subaerial=0.0, kappa_marine=0.0,
                                      S_pelagic=0.0, y_sea=0.0)
        dt_fp = 1.0
        h1_fp = QuaST._apply_surface_process(sp_fp, xs_fp, h0_fp, dt_fp)
        @test all(isfinite, h1_fp)
        # Recompute discrete receiver & drainage area on h0_fp to check exact implicit residual
        m_fp = length(xs_fp)
        w_fp = zeros(Float64, m_fp)
        for i in 1:m_fp
            w_fp[i] = i == 1 ? 0.5 * (xs_fp[2] - xs_fp[1]) :
                      (i == m_fp ? 0.5 * (xs_fp[m_fp] - xs_fp[m_fp - 1]) :
                                   0.5 * (xs_fp[i + 1] - xs_fp[i - 1]))
        end
        rec = zeros(Int, m_fp); ds_rec = zeros(Float64, m_fp)
        for i in 1:m_fp
            best_s = 0.0; best_nb = 0; best_ds = 0.0
            if i > 1
                sl = (h0_fp[i] - h0_fp[i - 1]) / (xs_fp[i] - xs_fp[i - 1])
                sl > best_s && (best_s = sl; best_nb = i - 1; best_ds = xs_fp[i] - xs_fp[i - 1])
            end
            if i < m_fp
                sr = (h0_fp[i] - h0_fp[i + 1]) / (xs_fp[i + 1] - xs_fp[i])
                sr > best_s && (best_s = sr; best_nb = i + 1; best_ds = xs_fp[i + 1] - xs_fp[i])
            end
            rec[i] = best_nb; ds_rec[i] = best_ds
        end
        ord_d = sortperm(h0_fp; rev=true)
        A_fp = copy(w_fp)
        for i in ord_d
            rec[i] > 0 && (A_fp[rec[i]] += A_fp[i])
        end
        max_rel_fp = 0.0
        for idx in m_fp:-1:1
            i = ord_d[idx]
            r = rec[i]
            (r == 0 || h0_fp[i] <= 0.0) && continue
            hb = max(h1_fp[r], 0.0)
            h0_fp[i] <= hb && continue
            C_i = dt_fp * sp_fp.K_sp * (A_fp[i]^sp_fp.m_sp) / (ds_rec[i]^sp_fp.n_sp)
            d_i = h1_fp[i] - hb
            d0_i = h0_fp[i] - hb
            rel_i = abs(d_i + C_i * d_i^sp_fp.n_sp - d0_i) / max(1.0, d0_i)
            max_rel_fp = max(max_rel_fp, rel_i)
        end
        @test max_rel_fp < 1.0e-12

        # V6-P2-06: solve_semquad_stokes & semstokes_eval explicitly reject SemDGP
        qt_dgp = Quadtree(0; Lx=1.0, cells_x=2, cells_y=2)
        ss_dgp = make_semstokes(qt_dgp, 2; pressure=:discontinuous)
        z2 = (x, y) -> 0.0
        @test_throws ArgumentError solve_semquad_stokes(ss_dgp, qt_dgp, z2, z2, z2, z2)
        @test_throws ArgumentError semstokes_eval(ss_dgp, zeros(2 * ss_dgp.su.N), zeros(ss_dgp.sp.N), 0.5, 0.5)

        # V6-P2-07: BDF2 solvers reject firststep=false with dt_prev <= 0 or NaN
        qt_b = Quadtree(0; Lx=1.0, cells_x=2, cells_y=2)
        ss_b = make_semstokes(qt_b, 2)
        sq_b = ss_b.su
        Nb = sq_b.N
        v1 = fill(0.2, Nb); v0 = zeros(Nb); pv0 = zeros(ss_b.sp.N)
        pr_b = Params(Ra=1.0e3, H=0.0, bc=:free, eta_min=1.0e-3,
                      yield_c=0.5, weak_f=0.5, weak_eps_ref=1.0)
        for bad_dtp in (0.0, -0.01, NaN)
            @test_throws ArgumentError solve_semquad_maxwell_advect(
                sq_b, qt_b, v1, v1, v1, v0, v0, 0.01;
                txx_nm1=v1, tyy_nm1=v1, txy_nm1=v1,
                dt_prev=bad_dtp, firststep=false, scheme=:bdf2)
            @test_throws ArgumentError solve_semquad_composition_ev(
                sq_b, qt_b, v1, v1, v0, v0, 0.01, bad_dtp, false)
            @test_throws ArgumentError solve_semquad_porosity_step(
                sq_b, qt_b, v1, v1, v0, v0, v0, 0.01, bad_dtp, false; scheme=:bdf2)
            @test_throws ArgumentError solve_semquad_volatile_step(
                sq_b, qt_b, v1, v1, v1, v0, v0, v0, v0, 0.01, bad_dtp, false; scheme=:bdf2)
            @test_throws ArgumentError semquad_weakening_parts(
                sq_b, ss_b.sp, qt_b, pr_b, v1, v1, v0, v0, v0, pv0, 0.01, bad_dtp, false)
            @test_throws ArgumentError solve_semquad_energy(
                sq_b, qt_b, pr_b, v1, v1, v0, v0, 0.01, bad_dtp, false)
        end
    end

    # =========================================================================
    # (c) V6-P2-08 & V6-P2-09
    # =========================================================================
    @testset "G351 (c) V6-P2-08 checkpoint safety/CLI & V6-P2-09 linear chained MathExpr" begin
        # V6-P2-08: Atomic save, strict load guards & partial stress CLI export
        mktempdir() do td
            qt_c = Quadtree(0; Lx=1.0, cells_x=2, cells_y=2)
            ss_c = make_semstokes(qt_c, 2)
            sq_c = ss_c.su
            Nc = sq_c.N; Npc = ss_c.sp.N
            ck = joinpath(td, "valid.h5")
            th_c = [0.1 * sinpi(x) * sinpi(y) for (x, y) in sq_c.coords]
            save_semquad_state(ck, qt_c, th_c, th_c, zeros(Nc), zeros(Nc), zeros(Npc);
                               t=0.5, dt=0.01, dt_prev=0.01, step=5, p=2)
            # Failed overwrite with bad comp_ev must NOT truncate/corrupt `ck`
            @test_throws ArgumentError save_semquad_state(
                ck, qt_c, th_c, th_c, zeros(Nc), zeros(Nc), zeros(Npc);
                t=0.6, dt=0.01, dt_prev=0.01, step=6, p=2,
                comp_ev=[zeros(Nc + 3)])
            # Failed overwrite with mismatched comp_ev_prev count must throw & preserve `ck`
            @test_throws ArgumentError save_semquad_state(
                ck, qt_c, th_c, th_c, zeros(Nc), zeros(Nc), zeros(Npc);
                t=0.6, dt=0.01, dt_prev=0.01, step=6, p=2,
                comp_ev=[zeros(Nc)], comp_ev_prev=[zeros(Nc), zeros(Nc)])
            # Original checkpoint must still load cleanly with t == 0.5, step == 5
            ld_ok = load_semquad_state(ck)
            @test ld_ok.t == 0.5 && ld_ok.step == 5
            @test maximum(abs, ld_ok.theta .- th_c) == 0.0

            # Negative leaf entry rejected by load_semquad_state
            ck_neg = joinpath(td, "neg_leaf.h5")
            cp(ck, ck_neg; force=true)
            h5open(ck_neg, "r+") do f
                L = read(f["leaves"])
                L[1, 1] = Int32(-1)
                HDF5.delete_object(f, "leaves")
                f["leaves"] = L
            end
            @test_throws ArgumentError load_semquad_state(ck_neg)

            # Mismatched fs_prev_top_h length rejected by load_semquad_state (not silently dropped)
            ck_fs = joinpath(td, "bad_fs_prev.h5")
            g_fs = FreeSurfaceBox(1.0, collect(range(0.0, 1.0; length=9)), zeros(9))
            save_semquad_state(ck_fs, qt_c, th_c, th_c, zeros(Nc), zeros(Nc), zeros(Npc);
                               t=0.5, dt=0.01, dt_prev=0.01, step=5, p=2,
                               free_surface=g_fs)
            h5open(ck_fs, "r+") do f
                f["fs_prev_top_h"] = zeros(5) # wrong length != 9
            end
            @test_throws ArgumentError load_semquad_state(ck_fs)

            # Orphaned comp_ev_prev rejected by load_semquad_state
            ck_evp = joinpath(td, "orphan_evp.h5")
            cp(ck, ck_evp; force=true)
            h5open(ck_evp, "r+") do f
                f["comp_ev_prev"] = zeros(Nc, 1)
            end
            @test_throws ArgumentError load_semquad_state(ck_evp)

            # CLI quast.jl export handles partial Maxwell stress (txx only) without crashing
            ck_part = joinpath(td, "partial_stress.h5")
            save_semquad_state(ck_part, qt_c, th_c, th_c, zeros(Nc), zeros(Nc), zeros(Npc);
                               t=0.5, dt=0.01, dt_prev=0.01, step=5, p=2,
                               txx=fill(1.5, Nc))
            vtu_out = joinpath(td, "partial_out.vtu")
            mod_cli = Module()
            Base.include(mod_cli, joinpath(@__DIR__, "..", "scripts", "quast.jl"))
            Base.invokelatest(() -> getglobal(mod_cli, :_cmd_export)([ck_part, vtu_out]))
            @test isfile(vtu_out) && filesize(vtu_out) > 100
        end

        # V6-P2-09: Linear O(N) chained comparisons (no O(2^d) blowup at d = 25)
        e_simple = parse_math_expr("0 < x < 1")
        @test e_simple(0.5, 0.0) == 1.0
        @test e_simple(0.0, 0.0) == 0.0
        @test e_simple(1.5, 0.0) == 0.0
        e_multi = parse_math_expr("0 <= x <= 0.5 <= y <= 1")
        @test e_multi(0.25, 0.75) == 1.0
        @test e_multi(0.6, 0.75) == 0.0
        # Deeply nested chained comparison d = 25 (previously 2^25 = 3.3e7 evaluations -> seconds)
        s_deep = "0 < x < 1"
        for _ in 1:24
            s_deep = "-1 < (" * s_deep * ") < 2"
        end
        e_deep = parse_math_expr(s_deep)
        @test e_deep(0.5, 0.0) == 1.0
        @test e_deep(2.0, 0.0) == 1.0 # inner is 0.0, -1 < 0.0 < 2 is 1.0
        t0_ns = time_ns()
        acc_d = 0.0
        for _ in 1:100
            acc_d += e_deep(0.5, 0.0)
        end
        dt_ms = (time_ns() - t0_ns) / 1.0e6
        @test acc_d == 100.0
        @test dt_ms < 50.0 # 100 evals take < 0.1 ms (vs ~60 000 ms before fix)
        alloc_e = @allocated e_deep(0.5, 0.0)
        @test alloc_e == 0
    end

    # =========================================================================
    # (d) V6-P2-10, V6-P2-11, V6-P2-12
    # =========================================================================
    @testset "G351 (d) V6-P2-10 u_grad_theta, V6-P2-11 wall_flux_gauss & V6-P2-12 docs" begin
        # V6-P2-10: heat_budget.u_grad_theta integrates u . grad(theta), so theta == 0 -> 0.0
        qt_h = Quadtree(0; Lx=1.0, cells_x=3, cells_y=3)
        sq_h = make_semquad(qt_h, 2)
        pr_h = Params(Ra=1.0e3, H=0.0, bc=:free, latent_L=0.2)
        ph_h = [PhaseTransition(0.5, 0.5, 0.05, 0.0, 0.0, 0.2)]
        ux_h = zeros(sq_h.N)
        uz_h = ones(sq_h.N)
        th_zero = zeros(sq_h.N)
        bud_z = semquad_heat_budget(sq_h, qt_h, pr_h, th_zero;
                                    phases=ph_h, ux=ux_h, uz=uz_h)
        @test abs(bud_z.u_grad_theta) < 1.0e-14
        @test abs(bud_z.base_adv - (-1.0)) < 1.0e-13
        # Non-zero theta = 0.2 * y -> u . grad(theta) = 0.2 on unit square
        th_y = [0.2 * y for (x, y) in sq_h.coords]
        bud_y = semquad_heat_budget(sq_h, qt_h, pr_h, th_y;
                                    phases=ph_h, ux=ux_h, uz=uz_h)
        @test abs(bud_y.u_grad_theta - 0.2) < 1.0e-13
        # Mapped AffineBox parity
        g_h = AffineBox((1.0, 0.0, 0.0, 1.0), (0.0, 0.0), 1.0)
        sq_hm = make_semquad(qt_h, 2; geom=g_h)
        bud_zm = semquad_heat_budget(sq_hm, qt_h, pr_h, th_zero;
                                     phases=ph_h, ux=ux_h, uz=uz_h)
        @test abs(bud_zm.u_grad_theta) < 1.0e-14
        bud_ym = semquad_heat_budget(sq_hm, qt_h, pr_h, th_y;
                                     phases=ph_h, ux=ux_h, uz=uz_h)
        @test abs(bud_ym.u_grad_theta - 0.2) < 1.0e-13

        # V6-P2-11: examples/nusselt_audit.jl wall_flux_gauss differentiates along wall-normal y
        mod_na = Module()
        Core.eval(mod_na, :(include(p) = Base.include($mod_na, p)))
        Base.include(mod_na, joinpath(@__DIR__, "..", "examples", "nusselt_audit.jl"))
        qt_na = Quadtree(0; Lx=1.0, cells_x=4, cells_y=4)
        sq_na = make_semquad(qt_na, 2)
        th_na_lin = [y for (x, y) in sq_na.coords]
        @test isapprox(Base.invokelatest(() -> getglobal(mod_na, :wall_flux_gauss)(sq_na, th_na_lin, :top)), 1.0; atol=1.0e-13)
        @test isapprox(Base.invokelatest(() -> getglobal(mod_na, :wall_flux_gauss)(sq_na, th_na_lin, :bottom)), 1.0; atol=1.0e-13)
        th_na_quad = [y * (1.0 - y) for (x, y) in sq_na.coords]
        @test isapprox(Base.invokelatest(() -> getglobal(mod_na, :wall_flux_gauss)(sq_na, th_na_quad, :top)), -1.0; atol=1.0e-13)
        @test isapprox(Base.invokelatest(() -> getglobal(mod_na, :wall_flux_gauss)(sq_na, th_na_quad, :bottom)), 1.0; atol=1.0e-13)
        sq_na4 = make_semquad(qt_na, 4)
        th_na_p4 = [y^4 - y for (x, y) in sq_na4.coords]
        @test isapprox(Base.invokelatest(() -> getglobal(mod_na, :wall_flux_gauss)(sq_na4, th_na_p4, :top)), 3.0; atol=1.0e-12)
        @test isapprox(Base.invokelatest(() -> getglobal(mod_na, :wall_flux_gauss)(sq_na4, th_na_p4, :bottom)), -1.0; atol=1.0e-12)
        th_na_sin = [sinpi(y) for (x, y) in sq_na4.coords]
        @test isapprox(Base.invokelatest(() -> getglobal(mod_na, :wall_flux_gauss)(sq_na4, th_na_sin, :top)), -pi; rtol=5.0e-4)
        @test isapprox(Base.invokelatest(() -> getglobal(mod_na, :wall_flux_gauss)(sq_na4, th_na_sin, :bottom)), pi; rtol=5.0e-4)

        # V6-P2-12: reference-config.md (en & zh) eta_custom matches discrete adjoint support
        en_rc = read(joinpath(@__DIR__, "..", "docs", "en", "reference-config.md"), String)
        zh_rc = read(joinpath(@__DIR__, "..", "docs", "zh", "reference-config.md"), String)
        @test !occursin("| `eta_custom`, `supg`, `div_penalty` |", en_rc)
        @test occursin("`eta_custom`", en_rc) && occursin("discrete adjoint", en_rc)
        @test !occursin("| `eta_custom`\u3001`supg`\u3001`div_penalty` |", zh_rc)
        @test occursin("`eta_custom`", zh_rc) && occursin("\u79bb\u6563\u4f34\u968f", zh_rc)
    end
end
