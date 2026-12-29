# Gate G342: Campaign V Stage V5 — Mapped `:schur_cg`/`:lagged`, Height/Lateral
# Mapped AMR Policies, and CPU Hot-Path Optimization & Workspace Isolation
#
# Verifies all three Stage V5 deliverables end to end:
#   (a) Mapped `linear = :schur_cg` and `:lagged` exact parity (< 1e-8) against
#       `:direct` across `AffineBox`, `CurvedBox` (continuous `SemQuad` &
#       discontinuous `SemDGP`), `PolarAnnulus` (`:periodic` `:rotation` gauge &
#       `:wall` sector), `FreeSurfaceBox` (closed & `:periodic_x` `:x_translation`
#       gauge), `FreeSurfaceAnnulus`, and `AxisymmetricShell`, plus ALA `:lagged`
#       `nonsym_tag` cache-key isolation and preserved mathematical refusals.
#   (b) Generalized height/lateral AMR policies (`top_wall_level`, `hotspot_weight`,
#       `hotspot_min_level`, `hotspot_mode=:anomaly`, `hotspot_zmin`,
#       `zero_side_eta`) on `AffineBox` (rotation/translation invariance vs
#       `CartesianBox`), `CurvedBox`, `PolarAnnulus` (`:periodic` no-op, `:wall`
#       arc-length strip, 1-cell-thick level-0 annulus touching both walls),
#       `FreeSurfaceBox`, `FreeSurfaceAnnulus`, and `AxisymmetricShell`, plus
#       preserved `symmetry=:x` refusal.
#   (c) CPU hot-path optimization (`V3-P2-10` CPU subset): 0-alloc stack-tuple
#       point eval/grad/strain-rate (`p=2,3,4`), deterministic 0-ULP multi-thread
#       parity (`assemble_threads=1` vs `>1`) for `solve_semquad_composition_ev`
#       (ALE `:conservative`/`:galerkin`/`:skew`, `kappa=0` & `kappa>0`, non-ALE
#       AMR) and two-mesh ALE `solve_semquad_energy` (`:conservative`), solve-local
#       `_AdjKuTable`/`_AdjEnergyUTable`/`_semquad_adjoint_jtvp_ws!` exact parity
#       (< 1e-13), `solve_semquad_adjoint_steady`/`revolve` (`linear=:mg`, 1t vs
#       multi-thread, nonsymmetric `pressure_cache_adj` isolation), and concurrent
#       `with_solver_context` isolation + `reset_solver_context!` cleanup.

using Test
using LinearAlgebra
using SparseArrays
using QuaST

function _g342_uniform_tree(lev::Int; maxlevel::Int=lev,
                            Lx::Union{Nothing,Float64}=nothing, cells_x::Int=1,
                            cells_y::Int=1, seam::Symbol=:none)
    Lx_use = Lx === nothing ? (cells_x / cells_y) : Lx
    qt = Quadtree(max(lev, maxlevel); Lx=Lx_use, cells_x=cells_x,
                  cells_y=cells_y, seam=seam)
    for _ in 1:lev
        for lf in collect(qt.leaves)
            refine!(qt, lf)
        end
    end
    return qt
end

function _g342_make_eta_expT(sq::SemQuad, pr::Params, lvs::Set{NTuple{3,Int}})
    g = sq.geom
    is_box = g isa CartesianBox
    return (th, uf, pf=nothing, ch=nothing) -> begin
        T_at = (x, y) -> (is_box ? semquad_base_T(pr, y) : semquad_base_T(pr, g, x, y)) +
                         QuaST._semquad_eval_at(sq, th, x, y, lvs)
        ef = (x, y) -> begin
            h = is_box ? y : height(g, x, y)
            eta_at(T_at(x, y), h, pr)[1]
        end
        dTf = (x, y) -> begin
            h = is_box ? y : height(g, x, y)
            deta_dT_at(T_at(x, y), h, pr)
        end
        return (ef, dTf, nothing)
    end
end

@testset "G342 Campaign V Stage V5: mapped solvers, height AMR & CPU hot-path optimization" begin

    # -----------------------------------------------------------------------
    # (a) Mapped linear = :schur_cg and :lagged across all mapped geometries
    # -----------------------------------------------------------------------
    @testset "G342 (a) Mapped :schur_cg & :lagged parity, ALA cache key & refusals" begin
        z0 = (x, y) -> 0.0
        eta_v = (x, y) -> 1.0 + 0.4 * sin(x) * cos(y)
        fx_f = (x, y) -> 0.5 * sin(2.0 * x) * cos(y)
        fz_f = (x, y) -> -0.7 * cos(x) * sin(2.0 * y)

        # (a.1) AffineBox (rotated + translated, rigid & free)
        ang = 0.35
        c_a, s_a = cos(ang), sin(ang)
        g_aff = AffineBox((c_a, -s_a, s_a, c_a), (0.2, -0.15), 1.0)
        qt_aff = _g342_uniform_tree(2)
        ss_aff = make_semstokes(qt_aff, 2; geom=g_aff)
        for bc_m in (:rigid, :free)
            u_d, p_d = solve_semquad_stokes_var(ss_aff, qt_aff, eta_v, fx_f, fz_f, z0, z0;
                                                bc=bc_m, linear=:direct)
            for lin in (:schur_cg, :lagged)
                u_l, p_l = solve_semquad_stokes_var(ss_aff, qt_aff, eta_v, fx_f, fz_f, z0, z0;
                                                    bc=bc_m, linear=lin)
                @test all(isfinite, u_l) && all(isfinite, p_l)
                @test norm(u_l - u_d) / max(norm(u_d), 1.0e-12) < 1.0e-8
                @test norm(p_l - p_d) / max(norm(p_d), 1.0e-12) < 1.0e-7
            end
        end

        # (a.2) CurvedBox: continuous SemQuad AND discontinuous SemDGP
        g_cur = CurvedBox(0.12, 1.0)
        qt_cur = _g342_uniform_tree(2)
        for pmode in (:continuous, :discontinuous)
            ss_c = make_semstokes(qt_cur, 2; geom=g_cur, pressure=pmode)
            u_d, p_d = solve_semquad_stokes_var(ss_c, qt_cur, eta_v, fx_f, fz_f, z0, z0;
                                                bc=:rigid, linear=:direct)
            for lin in (:schur_cg, :lagged)
                u_l, p_l = solve_semquad_stokes_var(ss_c, qt_cur, eta_v, fx_f, fz_f, z0, z0;
                                                    bc=:rigid, linear=lin)
                @test all(isfinite, u_l) && all(isfinite, p_l)
                @test norm(u_l - u_d) / max(norm(u_d), 1.0e-12) < 1.0e-8
                @test norm(p_l - p_d) / max(norm(p_d), 1.0e-12) < 1.0e-7
            end
        end

        # (a.3) PolarAnnulus: periodic ring (:free + :rotation gauge) & sector (:wall, :rigid)
        R0, R1 = 1.22, 2.22
        g_ring = PolarAnnulus(R0, R1, 2.0 * pi; seam=:periodic)
        qt_ring = _g342_uniform_tree(1; cells_x=2, cells_y=4, seam=:periodic)
        ss_ring = make_semstokes(qt_ring, 2; geom=g_ring)
        # Strictly radial buoyancy load (zero net torque -> valid for :rotation gauge)
        fx_rad = (x, y) -> begin
            r = hypot(x, y)
            s = (r - R0) * (R1 - r) * (1.0 + 0.3 * (x / r))
            s * (x / r)
        end
        fz_rad = (x, y) -> begin
            r = hypot(x, y)
            s = (r - R0) * (R1 - r) * (1.0 + 0.3 * (x / r))
            s * (y / r)
        end
        u_rd, p_rd = solve_semquad_stokes_var(ss_ring, qt_ring, eta_v, fx_rad, fz_rad, z0, z0;
                                              bc=:free, linear=:direct)
        for lin in (:schur_cg, :lagged)
            u_rl, p_rl = solve_semquad_stokes_var(ss_ring, qt_ring, eta_v, fx_rad, fz_rad, z0, z0;
                                                  bc=:free, linear=lin)
            @test all(isfinite, u_rl) && all(isfinite, p_rl)
            @test norm(u_rl - u_rd) / max(norm(u_rd), 1.0e-12) < 1.0e-7
            @test norm(p_rl - p_rd) / max(norm(p_rd), 1.0e-12) < 1.0e-6
        end

        g_sec = PolarAnnulus(R0, R1, pi / 2; seam=:wall)
        qt_sec = _g342_uniform_tree(2; seam=:none)
        ss_sec = make_semstokes(qt_sec, 2; geom=g_sec)
        u_sd, p_sd = solve_semquad_stokes_var(ss_sec, qt_sec, eta_v, fx_rad, fz_rad, z0, z0;
                                              bc=:rigid, linear=:direct)
        for lin in (:schur_cg, :lagged)
            u_sl, p_sl = solve_semquad_stokes_var(ss_sec, qt_sec, eta_v, fx_rad, fz_rad, z0, z0;
                                                  bc=:rigid, linear=lin)
            @test norm(u_sl - u_sd) / max(norm(u_sd), 1.0e-12) < 1.0e-7
            @test norm(p_sl - p_sd) / max(norm(p_sd), 1.0e-12) < 1.0e-6
        end

        # (a.4) FreeSurfaceBox: closed (:rigid) & :periodic_x (:free + :x_translation gauge)
        xs_fs = collect(range(0.0, 1.0, length=9))
        top_fs = [0.02 * sinpi(2.0 * x) for x in xs_fs]
        g_fs = FreeSurfaceBox(1.0, xs_fs, top_fs)
        qt_fs = _g342_uniform_tree(2)
        ss_fs = make_semstokes(qt_fs, 2; geom=g_fs)
        u_fd, p_fd = solve_semquad_stokes_var(ss_fs, qt_fs, eta_v, fx_f, fz_f, z0, z0;
                                              bc=:rigid, linear=:direct)
        for lin in (:schur_cg, :lagged)
            u_fl, p_fl = solve_semquad_stokes_var(ss_fs, qt_fs, eta_v, fx_f, fz_f, z0, z0;
                                                  bc=:rigid, linear=lin)
            @test norm(u_fl - u_fd) / max(norm(u_fd), 1.0e-12) < 1.0e-8
            @test norm(p_fl - p_fd) / max(norm(p_fd), 1.0e-12) < 1.0e-7
        end

        xs_fsp = collect(range(0.0, 2.0, length=9))
        top_fsp = [0.02 * sinpi(x) for x in xs_fsp]
        g_fsp = FreeSurfaceBox(2.0, xs_fsp, top_fsp; seam=:periodic_x)
        qt_fsp = _g342_uniform_tree(1; cells_x=2, cells_y=1, seam=:periodic_x)
        ss_fsp = make_semstokes(qt_fsp, 2; geom=g_fsp)
        # Pure vertical buoyancy load (zero net horizontal force for :x_translation gauge)
        u_fpd, p_fpd = solve_semquad_stokes_var(ss_fsp, qt_fsp, eta_v, z0, fz_f, z0, z0;
                                                bc=:free, linear=:direct)
        for lin in (:schur_cg, :lagged)
            u_fpl, p_fpl = solve_semquad_stokes_var(ss_fsp, qt_fsp, eta_v, z0, fz_f, z0, z0;
                                                    bc=:free, linear=lin)
            @test norm(u_fpl - u_fpd) / max(norm(u_fpd), 1.0e-12) < 1.0e-7
            @test norm(p_fpl - p_fpd) / max(norm(p_fpd), 1.0e-12) < 1.0e-6
        end

        # (a.5) FreeSurfaceAnnulus (deformed ring, rigid) & AxisymmetricShell (SemQuad + SemDGP)
        g_fsa = FreeSurfaceAnnulus(; R0=R0, R1=R1, Phi=2.0 * pi, nphi=17, seam=:periodic,
                                   top_fun=phi -> 0.02 * cos(2.0 * phi))
        ss_fsa = make_semstokes(qt_ring, 2; geom=g_fsa)
        u_fad, p_fad = solve_semquad_stokes_var(ss_fsa, qt_ring, eta_v, fx_rad, fz_rad, z0, z0;
                                                bc=:rigid, linear=:direct)
        for lin in (:schur_cg, :lagged)
            u_fal, p_fal = solve_semquad_stokes_var(ss_fsa, qt_ring, eta_v, fx_rad, fz_rad, z0, z0;
                                                    bc=:rigid, linear=lin)
            @test norm(u_fal - u_fad) / max(norm(u_fad), 1.0e-12) < 1.0e-7
            @test norm(p_fal - p_fad) / max(norm(p_fad), 1.0e-12) < 1.0e-6
        end

        g_axi = AxisymmetricShell(R0, R1; phi_min=-pi / 3, phi_max=pi / 3)
        qt_axi = _g342_uniform_tree(2)
        for pmode in (:continuous, :discontinuous)
            ss_ax = make_semstokes(qt_axi, 2; geom=g_axi, pressure=pmode)
            u_ad, p_ad = solve_semquad_stokes_var(ss_ax, qt_axi, eta_v, fx_rad, fz_rad, z0, z0;
                                                  bc=:free, linear=:direct)
            for lin in (:schur_cg, :lagged)
                u_al, p_al = solve_semquad_stokes_var(ss_ax, qt_axi, eta_v, fx_rad, fz_rad, z0, z0;
                                                      bc=:free, linear=lin)
                @test norm(u_al - u_ad) / max(norm(u_ad), 1.0e-12) < 1.0e-7
                @test norm(p_al - p_ad) / max(norm(p_ad), 1.0e-12) < 1.0e-6
            end
        end

        # (a.6) ALA nonsym_tag cache-key isolation for :lagged (Boussinesq -> ALA back-to-back)
        ss_c2 = make_semstokes(qt_cur, 2; geom=g_cur)
        rho_fn = y -> exp(0.6 * (1.0 - y))
        drho_fn = y -> -0.6 * exp(0.6 * (1.0 - y))
        u_b_lag, _ = solve_semquad_stokes_var(ss_c2, qt_cur, eta_v, fx_f, fz_f, z0, z0;
                                              bc=:rigid, linear=:lagged, mass_form=:boussinesq)
        u_a_dir, p_a_dir = solve_semquad_stokes_var(ss_c2, qt_cur, eta_v, fx_f, fz_f, z0, z0;
                                                    bc=:rigid, linear=:direct, mass_form=:anelastic,
                                                    mass_rho=rho_fn, mass_drho=drho_fn)
        u_a_lag, p_a_lag = solve_semquad_stokes_var(ss_c2, qt_cur, eta_v, fx_f, fz_f, z0, z0;
                                                    bc=:rigid, linear=:lagged, mass_form=:anelastic,
                                                    mass_rho=rho_fn, mass_drho=drho_fn)
        @test norm(u_a_dir - u_b_lag) / max(norm(u_a_dir), 1.0e-12) > 1.0e-2
        @test norm(u_a_lag - u_a_dir) / max(norm(u_a_dir), 1.0e-12) < 1.0e-8
        @test norm(p_a_lag - p_a_dir) / max(norm(p_a_dir), 1.0e-12) < 1.0e-7

        # (a.7) Driver end-to-end 1-step parity on PolarAnnulus (:periodic) & AxisymmetricShell
        pr_ring = Params(Ra=1.0e3, H=0.0, bc=:free, eta_law=:expT, deta_T=1.0)
        th_ring0 = [0.05 * sin(2.0 * atan(y, x)) * sinpi(clamp(hypot(x, y) - R0, 0.0, 1.0))
                    for (x, y) in ss_ring.su.coords]
        rd_ring = run_semquad_simulation(deepcopy(qt_ring), pr_ring, copy(th_ring0);
                                         geom=g_ring, p=2, tstop=1.0e-3, dt0=1.0e-3, dtmax=1.0e-3,
                                         maxsteps=1, linear=:direct, verbose=false)
        for lin in (:schur_cg, :lagged)
            rl_ring = run_semquad_simulation(deepcopy(qt_ring), pr_ring, copy(th_ring0);
                                             geom=g_ring, p=2, tstop=1.0e-3, dt0=1.0e-3, dtmax=1.0e-3,
                                             maxsteps=1, linear=lin, verbose=false)
            @test norm(rl_ring.theta - rd_ring.theta) / max(norm(rd_ring.theta), 1.0e-12) < 1.0e-7
            @test norm(rl_ring.ux - rd_ring.ux) / max(norm(rd_ring.ux), 1.0e-12) < 1.0e-7
        end

        # (a.8) Preserved mathematical refusals
        for lin in (:schur_cg, :lagged)
            @test_throws ArgumentError solve_semquad_stokes_var(
                ss_c2, qt_cur, eta_v, fx_f, fz_f, z0, z0;
                bc=:free, wall_bc=(:same, :same, :same, :open), linear=lin)
        end
        @test_throws ArgumentError solve_semquad_stokes_var(
            ss_c2, qt_cur, eta_v, fx_f, fz_f, z0, z0;
            bc=:rigid, linear=:schur_cg, mass_form=:anelastic,
            mass_rho=rho_fn, mass_drho=drho_fn)
        @test_throws ArgumentError solve_semquad_stokes_var(
            ss_c2, qt_cur, eta_v, fx_f, fz_f, z0, z0;
            bc=:rigid, linear=:mg, schur_precond=:none)
        tp = TwoPhaseModel(; mode=:coupled)
        pr_tp = Params(Ra=1.0e3, H=0.0, bc=:free, eta_law=:expT, deta_T=1.0)
        th_c0 = zeros(ss_c2.su.N)
        for lin in (:schur_cg, :lagged)
            @test_throws ArgumentError run_semquad_simulation(
                deepcopy(qt_cur), pr_tp, copy(th_c0); geom=g_cur, p=2, maxsteps=1,
                two_phase=tp, porosity0=fill(0.01, ss_c2.su.N), linear=lin, verbose=false)
        end
    end

    # -----------------------------------------------------------------------
    # (b) Generalized height & lateral AMR policies on mapped geometries
    # -----------------------------------------------------------------------
    @testset "G342 (b) Mapped top_wall_level, hotspot_* & zero_side_eta AMR policies" begin
        # (b.1) Exact rotation/translation invariance: CartesianBox vs rotated/shifted AffineBox
        ang = 0.6
        ca, sa = cos(ang), sin(ang)
        g_box = CartesianBox(1.0)
        g_aff = AffineBox((ca, -sa, sa, ca), (0.7, -0.4), 1.0)
        # Field with steep top-wall gradient, lateral wall spike, and upper-interior hot anomaly
        f_phys = (s, t) -> 0.4 * exp(-((s - 0.5)^2 + (t - 0.72)^2) / 0.015) +
                           0.3 * exp(-((s - 0.02)^2 + (t - 0.35)^2) / 0.005) +
                           0.25 * exp(-((1.0 - t) / 0.08)^2) * sinpi(s)
        qt_b = _g342_uniform_tree(2; maxlevel=3)
        qt_a = _g342_uniform_tree(2; maxlevel=3)
        ss_b = make_semstokes(qt_b, 2; geom=g_box)
        ss_a = make_semstokes(qt_a, 2; geom=g_aff)
        th_b = [f_phys(x, y) for (x, y) in ss_b.su.coords]
        th_a = [begin
            dx = x - 0.7; dy = y + 0.4
            s = ca * dx + sa * dy
            t = -sa * dx + ca * dy
            f_phys(s, t)
        end for (x, y) in ss_a.su.coords]
        _, th_b2, _ = semquad_amr_passes!(ss_b, qt_b, copy(th_b), copy(th_b);
                                          refine_frac=0.2, coarsen_frac=0.0, max_level=3,
                                          top_wall_level=3, top_wall_frac=0.5,
                                          hotspot_weight=2.0, hotspot_min_level=3,
                                          hotspot_mode=:anomaly, hotspot_zmin=0.45,
                                          zero_side_eta=true, side_strip=0.15)
        _, th_a2, _ = semquad_amr_passes!(ss_a, qt_a, copy(th_a), copy(th_a);
                                          refine_frac=0.2, coarsen_frac=0.0, max_level=3,
                                          top_wall_level=3, top_wall_frac=0.5,
                                          hotspot_weight=2.0, hotspot_min_level=3,
                                          hotspot_mode=:anomaly, hotspot_zmin=0.45,
                                          zero_side_eta=true, side_strip=0.15)
        @test Set(qt_a.leaves) == Set(qt_b.leaves)
        @test length(qt_a.leaves) > 16
        @test all(isfinite, th_a2) && all(isfinite, th_b2)

        # (b.2) CurvedBox: zero_side_eta suppresses pure lateral spike, top_wall_level refines top wall
        g_cur = CurvedBox(0.1, 1.0)
        qt_c1 = _g342_uniform_tree(2; maxlevel=3)
        ss_c1 = make_semstokes(qt_c1, 2; geom=g_cur)
        # Side-only spike near x = 0.04, plus gentle top bump near x = 0.5
        th_side = [exp(-((x - 0.04)^2 + (y - 0.5)^2) / 0.004) +
                   0.05 * exp(-((x - 0.5)^2 + (y - 0.5)^2) / 0.08)
                   for (x, y) in ss_c1.su.coords]
        qt_c2 = deepcopy(qt_c1)
        ss_c2 = make_semstokes(qt_c2, 2; geom=g_cur)
        semquad_amr_passes!(ss_c1, qt_c1, copy(th_side), copy(th_side);
                            refine_frac=0.15, max_level=3, zero_side_eta=false)
        semquad_amr_passes!(ss_c2, qt_c2, copy(th_side), copy(th_side);
                            refine_frac=0.15, max_level=3, zero_side_eta=true, side_strip=0.26)
        # Without zero_side_eta the left-most strip (ix == 0) refines to level 3;
        # with zero_side_eta=true the left strip leaves stay strictly below level 3.
        left_max_no = maximum(lf[1] for lf in qt_c1.leaves if lf[2] == 0)
        left_max_yes = maximum(lf[1] for lf in qt_c2.leaves if lf[2] == 0)
        @test left_max_no == 3
        @test left_max_yes == 2

        # (b.3) PolarAnnulus :periodic 1-cell-thick level-0 annulus (every leaf touches BOTH R0 & R1!)
        R0, R1 = 1.22, 2.22
        g_ring = PolarAnnulus(R0, R1, 2.0 * pi; seam=:periodic)
        qt_r0 = Quadtree(2; Lx=0.25, cells_x=1, cells_y=4, seam=:periodic)
        ss_r0 = make_semstokes(qt_r0, 2; geom=g_ring)
        # Strong outer-wall (r=R1) gradient only at phi ~ pi/4
        th_r0 = [begin
            r = hypot(x, y); phi = mod(atan(y, x), 2.0 * pi)
            exp(-((r - R1) / 0.15)^2) * exp(-((phi - pi / 4) / 0.4)^2)
        end for (x, y) in ss_r0.su.coords]
        # zero_side_eta=true must be a clean no-op on a closed periodic ring
        qt_r0_copy = deepcopy(qt_r0)
        ss_r0_copy = make_semstokes(qt_r0_copy, 2; geom=g_ring)
        semquad_amr_passes!(ss_r0, qt_r0, copy(th_r0), copy(th_r0);
                            refine_frac=0.25, max_level=2,
                            top_wall_level=1, top_wall_frac=0.5,
                            zero_side_eta=false)
        semquad_amr_passes!(ss_r0_copy, qt_r0_copy, copy(th_r0), copy(th_r0);
                            refine_frac=0.25, max_level=2,
                            top_wall_level=1, top_wall_frac=0.5,
                            zero_side_eta=true, side_strip=0.25)
        @test Set(qt_r0.leaves) == Set(qt_r0_copy.leaves)
        @test maximum(lf[1] for lf in qt_r0.leaves) >= 1

        # (b.4) PolarAnnulus :wall sector (physical arc-length lateral strip) + hotspot_mode=:anomaly
        g_sec = PolarAnnulus(R0, R1, pi / 2; seam=:wall)
        qt_s1 = _g342_uniform_tree(2; maxlevel=3, seam=:none)
        ss_s1 = make_semstokes(qt_s1, 2; geom=g_sec)
        # Spike near lateral wall phi = 0 (y = 0)
        th_sec = [begin
            r = hypot(x, y); phi = atan(y, x)
            exp(-((r - 1.72)^2 + (phi - 0.05)^2) / 0.005) +
            0.05 * exp(-((r - 1.85)^2 + (phi - pi / 4)^2) / 0.06)
        end for (x, y) in ss_s1.su.coords]
        qt_s2 = deepcopy(qt_s1)
        ss_s2 = make_semstokes(qt_s2, 2; geom=g_sec)
        semquad_amr_passes!(ss_s1, qt_s1, copy(th_sec), copy(th_sec);
                            refine_frac=0.15, max_level=3, zero_side_eta=false)
        semquad_amr_passes!(ss_s2, qt_s2, copy(th_sec), copy(th_sec);
                            refine_frac=0.15, max_level=3, zero_side_eta=true, side_strip=0.6)
        # Lateral wall on PolarAnnulus is logical yminus (iy == 0)
        lat_max_no = maximum(lf[1] for lf in qt_s1.leaves if lf[3] == 0)
        lat_max_yes = maximum(lf[1] for lf in qt_s2.leaves if lf[3] == 0)
        @test lat_max_no == 3
        @test lat_max_yes == 2

        # (b.5) FreeSurfaceBox, FreeSurfaceAnnulus & AxisymmetricShell driver end-to-end
        xs_f = collect(range(0.0, 1.0, length=9))
        g_fsb = FreeSurfaceBox(1.0, xs_f, [0.015 * sinpi(2.0 * x) for x in xs_f])
        g_fsa = FreeSurfaceAnnulus(; R0=R0, R1=R1, Phi=2.0 * pi, nphi=17, seam=:periodic,
                                   top_fun=phi -> 0.015 * cos(2.0 * phi))
        g_axi = AxisymmetricShell(R0, R1; phi_min=-pi / 3, phi_max=pi / 3)
        pr_amr = Params(Ra=1.0e3, H=0.0, bc=:free, eta_law=:expT, deta_T=1.0)
        for (tag, geom_i, qt_i) in (
                (:fsb, g_fsb, _g342_uniform_tree(2; maxlevel=3)),
                (:fsa, g_fsa, _g342_uniform_tree(1; maxlevel=3, cells_x=2, cells_y=4, seam=:periodic)),
                (:axi, g_axi, _g342_uniform_tree(2; maxlevel=3)))
            sq_i = make_semquad(qt_i, 2; geom=geom_i)
            th_i = [begin
                h = clamp(height(geom_i, x, y), 0.0, 1.0)
                0.2 * sinpi(h) * exp(-((h - 0.75) / 0.12)^2) * (1.0 + 0.3 * cos(x))
            end for (x, y) in sq_i.coords]
            r_amr = run_semquad_simulation(
                deepcopy(qt_i), pr_amr, th_i; geom=geom_i, p=2,
                tstop=1.0e-3, dt0=1.0e-3, dtmax=1.0e-3, maxsteps=1,
                amr_every=1, refine_frac=0.2, max_level=3,
                top_wall_level=2, hotspot_weight=1.5, hotspot_min_level=2,
                hotspot_mode=:anomaly, hotspot_zmin=0.4, zero_side_eta=true,
                fs_top=false, linear=:direct, verbose=false)
            @test all(isfinite, r_amr.theta) && all(isfinite, r_amr.ux)
            @test length(r_amr.qt.leaves) >= length(qt_i.leaves)
        end

        # (b.6) Preserved refusal: symmetry = :x on mapped geometry
        qt_sym = _g342_uniform_tree(2)
        sq_sym = make_semquad(qt_sym, 2; geom=g_cur)
        @test_throws ArgumentError run_semquad_simulation(
            qt_sym, pr_amr, zeros(sq_sym.N); geom=g_cur, p=2, maxsteps=1,
            amr_every=1, symmetry=:x, verbose=false)
    end

    # -----------------------------------------------------------------------
    # (c) CPU hot-path optimization: 0-alloc eval, S6 0-ULP parallel, S7 MG
    #     adjoint workspace & concurrent SolverContext isolation
    # -----------------------------------------------------------------------
    @testset "G342 (c) 0-alloc eval, S6 parallel 0-ULP, S7 AdjMG workspace & Context" begin
        nt_test = min(4, max(2, Threads.nthreads()))

        # (c.1) Zero-allocation stack-tuple point eval/grad/strain-rate for p = 2, 3, 4
        for p_ord in (2, 3, 4)
            qt_e = _g342_uniform_tree(2)
            sq_e = make_semquad(qt_e, p_ord)
            lvs_e = Set(qt_e.leaves)
            th_e = [0.3 * x^2 + 0.5 * y^2 - 0.2 * x * y for (x, y) in sq_e.coords]
            ux_e = [0.4 * x + 0.2 * y^2 for (x, y) in sq_e.coords]
            uz_e = [-0.4 * y + 0.1 * x^2 for (x, y) in sq_e.coords]
            # Warmup + value accuracy + 0-byte allocation check
            v0 = QuaST._semquad_eval_at(sq_e, th_e, 0.37, 0.61, lvs_e)
            gx0, gy0 = QuaST._semquad_grad_at(sq_e, th_e, 0.37, 0.61, lvs_e)
            ed0 = semquad_strain_rate_at(sq_e, ux_e, uz_e, 0.37, 0.61, lvs_e)
            @test abs(v0 - (0.3 * 0.37^2 + 0.5 * 0.61^2 - 0.2 * 0.37 * 0.61)) < 1.0e-13
            @test abs(gx0 - (0.6 * 0.37 - 0.2 * 0.61)) < 1.0e-13
            @test abs(gy0 - (1.0 * 0.61 - 0.2 * 0.37)) < 1.0e-13
            exx_ex = 0.4; ezz_ex = -0.4; exz_ex = 0.5 * (0.4 * 0.61 + 0.2 * 0.37)
            ed_ex = sqrt(0.5 * (exx_ex^2 + ezz_ex^2 + 2.0 * exz_ex^2))
            @test abs(ed0 - ed_ex) < 1.0e-13
            @test (@allocated QuaST._semquad_eval_at(sq_e, th_e, 0.37, 0.61, lvs_e)) == 0
            @test (@allocated QuaST._semquad_grad_at(sq_e, th_e, 0.37, 0.61, lvs_e)) == 0
            @test (@allocated semquad_strain_rate_at(sq_e, ux_e, uz_e, 0.37, 0.61, lvs_e)) == 0
        end

        # (c.2) S6 parallel 0-ULP determinism & conservation: composition_ev + ALE energy
        qt_s6 = _g342_uniform_tree(3)
        xs_s6 = collect(range(0.0, 1.0, length=9))
        g_prev = FreeSurfaceBox(1.0, xs_s6, [0.008 * sinpi(2.0 * x) for x in xs_s6])
        g0 = FreeSurfaceBox(1.0, xs_s6, [0.010 * sinpi(2.0 * x) for x in xs_s6])
        g1 = FreeSurfaceBox(1.0, xs_s6, [0.012 * sinpi(2.0 * x) for x in xs_s6])
        sq_p = make_semquad(qt_s6, 2; geom=g_prev)
        sq0 = make_semquad(qt_s6, 2; geom=g0)
        sq1 = make_semquad(qt_s6, 2; geom=g1)
        ux_s6 = [0.4 * sinpi(x) * cospi(y) for (x, y) in sq0.coords]
        uz_s6 = [-0.4 * cospi(x) * sinpi(y) for (x, y) in sq0.coords]
        C_n = [0.5 + 0.4 * tanh((y - 0.5) / 0.12) for (x, y) in sq0.coords]
        C_nm1 = copy(C_n)
        dt_s6 = 1.0e-3

        for adv in (:conservative, :galerkin, :skew), kap in (0.0, 1.0e-3)
            c1, ev1 = solve_semquad_composition_ev(
                sq0, qt_s6, C_n, C_nm1, ux_s6, uz_s6, dt_s6, dt_s6, false;
                advection=adv, ev=0.5, kappa=kap, clamp_bounds=nothing,
                sq_next=sq1, sq_prev=sq_p, ux_prev=ux_s6, uz_prev=uz_s6,
                assemble_threads=1)
            cn, evn = solve_semquad_composition_ev(
                sq0, qt_s6, C_n, C_nm1, ux_s6, uz_s6, dt_s6, dt_s6, false;
                advection=adv, ev=0.5, kappa=kap, clamp_bounds=nothing,
                sq_next=sq1, sq_prev=sq_p, ux_prev=ux_s6, uz_prev=uz_s6,
                assemble_threads=nt_test)
            @test reinterpret(UInt64, c1) == reinterpret(UInt64, cn)
            @test reinterpret(UInt64, ev1) == reinterpret(UInt64, evn)
        end

        # Constant-field GCL preservation & global mass conservation on ALE :conservative
        C_one = ones(sq0.N)
        c_gcl, _ = solve_semquad_composition_ev(
            sq0, qt_s6, C_one, C_one, zeros(sq0.N), zeros(sq0.N), dt_s6, dt_s6, false;
            advection=:conservative, ev=0.5, kappa=0.0, clamp_bounds=nothing,
            sq_next=sq1, sq_prev=sq_p, ux_prev=zeros(sq0.N), uz_prev=zeros(sq0.N),
            assemble_threads=nt_test)
        @test maximum(abs, c_gcl .- 1.0) < 1.0e-13

        # Non-ALE 2:1 AMR composition_ev bitwise parity (1t vs nt)
        qt_amr = _g342_uniform_tree(2; maxlevel=3)
        refine!(qt_amr, (2, 0, 0)); refine!(qt_amr, (2, 1, 1)); balance!(qt_amr)
        sq_amr = make_semquad(qt_amr, 2; geom=CurvedBox(0.08, 1.0))
        ux_a = [0.3 * sinpi(x) * cospi(y) for (x, y) in sq_amr.coords]
        uz_a = [-0.3 * cospi(x) * sinpi(y) for (x, y) in sq_amr.coords]
        Ca_n = [0.5 + 0.3 * sinpi(x) * cospi(y) for (x, y) in sq_amr.coords]
        ca1, eva1 = solve_semquad_composition_ev(
            sq_amr, qt_amr, Ca_n, Ca_n, ux_a, uz_a, dt_s6, dt_s6, true;
            advection=:conservative, ev=0.5, kappa=1.0e-3, clamp_bounds=nothing,
            assemble_threads=1)
        can, evan = solve_semquad_composition_ev(
            sq_amr, qt_amr, Ca_n, Ca_n, ux_a, uz_a, dt_s6, dt_s6, true;
            advection=:conservative, ev=0.5, kappa=1.0e-3, clamp_bounds=nothing,
            assemble_threads=nt_test)
        @test reinterpret(UInt64, ca1) == reinterpret(UInt64, can)
        @test reinterpret(UInt64, eva1) == reinterpret(UInt64, evan)

        # Two-mesh ALE conservative energy: 1t vs nt parity & constant-total-T GCL
        pr_e = Params(Ra=1.0e4, H=0.0, bc=:free, eta_law=:const)
        th_s6 = [0.1 * sinpi(x) * sinpi(y) for (x, y) in sq0.coords]
        th_e1 = solve_semquad_energy(
            sq0, qt_s6, pr_e, th_s6, 0.9 .* th_s6, ux_s6, uz_s6, dt_s6, dt_s6, false;
            advection=:conservative, ev=0.5, sq_next=sq1, sq_prev=sq_p,
            ux_prev=ux_s6, uz_prev=uz_s6, assemble_threads=1)
        th_en = solve_semquad_energy(
            sq0, qt_s6, pr_e, th_s6, 0.9 .* th_s6, ux_s6, uz_s6, dt_s6, dt_s6, false;
            advection=:conservative, ev=0.5, sq_next=sq1, sq_prev=sq_p,
            ux_prev=ux_s6, uz_prev=uz_s6, assemble_threads=nt_test)
        @test norm(th_en - th_e1) / max(norm(th_e1), 1.0e-12) < 1.0e-13
        # Explicit constant-total-T GCL assertion (`T = T_const = 0.5` everywhere; `V4-P2-06`):
        pr_gcl = Params(Ra=1.0e4, H=0.0, bc=:free, eta_law=:const,
                        Twall_top=0.5, Twall_bot=0.5)
        T_const = 0.5
        th_gcl_n = [T_const - semquad_base_T(pr_gcl, sq0.geom, x, y) for (x, y) in sq0.coords]
        th_gcl_nm1 = [T_const - semquad_base_T(pr_gcl, sq_p.geom, x, y) for (x, y) in sq_p.coords]
        th_gcl_out = solve_semquad_energy(
            sq0, qt_s6, pr_gcl, th_gcl_nm1, th_gcl_n, zeros(sq0.N), zeros(sq0.N),
            dt_s6, dt_s6, false;
            advection=:conservative, ev=0.0, sq_next=sq1, sq_prev=sq_p,
            ux_prev=zeros(sq0.N), uz_prev=zeros(sq0.N), assemble_threads=nt_test)
        T_gcl_out = [th_gcl_out[i] + semquad_base_T(pr_gcl, sq1.geom, sq1.coords[i][1], sq1.coords[i][2])
                     for i in 1:sq1.N]
        @test maximum(abs, T_gcl_out .- T_const) < 1.0e-12

        # (c.3) S7 _AdjointSolveWorkspace (_AdjKuTable/_AdjEnergyUTable) exact parity vs direct jtvp
        for (geom_a, qt_a) in (
                (CartesianBox(1.0), _g342_uniform_tree(2)),
                (PolarAnnulus(1.22, 2.22, pi / 2; seam=:wall), _g342_uniform_tree(2)),
                (AxisymmetricShell(1.22, 2.22; phi_min=-pi / 3, phi_max=pi / 3), _g342_uniform_tree(2)))
            ss_a = make_semstokes(qt_a, 2; geom=geom_a)
            sq_a = ss_a.su; Na = sq_a.N
            lvs_a = Set(qt_a.leaves)
            pr_a = Params(Ra=1.5e3, H=0.2, bc=:free, eta_law=:expT, deta_T=10.0, deviatoric=true)
            mk_a = _g342_make_eta_expT(sq_a, pr_a, lvs_a)
            th_a = [0.06 * sinpi(height(geom_a, x, y)) * cos(x) for (x, y) in sq_a.coords]
            r_a = semquad_step_newton(ss_a, qt_a, pr_a, th_a, th_a, zeros(Na), zeros(Na),
                                      zeros(ss_a.sp.N), mk_a; dt=5.0e-3, dt_prev=5.0e-3,
                                      firststep=true, linear=:direct, tol=1.0e-11, maxit=15)
            @test r_a.converged
            Mv_x_a, Mv_a = geom_a isa CartesianBox ?
                (nothing, buoyancy_mass_matrix(sq_a, pr_a)) :
                QuaST._semquad_mapped_buoyancy_masses(sq_a, pr_a)
            for adv in (:galerkin, :skew, :conservative)
                ctx_d, uf_d = QuaST._semquad_adjoint_step_ctx(
                    ss_a, qt_a, pr_a, th_a, th_a, r_a.theta, r_a.ux, r_a.uz, r_a.pv,
                    mk_a, lvs_a; dt=5.0e-3, dt_prev=5.0e-3, firststep=true,
                    advection=adv, use_mg=false)
                ws_a = QuaST._build_adjoint_workspace(ctx_d, ss_a, pr_a, r_a.theta, uf_d,
                                                      nothing, nothing, nt_test)
                ntot_a = ctx_d.nf + ctx_d.nfp + ctx_d.nt
                x_probe = [sin(0.7 * i) for i in 1:ntot_a]
                y_ref = QuaST.semquad_adjoint_jtvp(
                    ctx_d, r_a.theta, uf_d, x_probe, Mv_a;
                    N=Na, sq=sq_a, q=ss_a.q, pr=pr_a, Mv_x=Mv_x_a, steady_thn=false)
                KredT_apply = (out, v) -> mul!(out, transpose(ctx_d.sys.Kred), v)
                y_ws = copy(QuaST._semquad_adjoint_jtvp_ws!(
                    ws_a, ctx_d, r_a.theta, uf_d, x_probe, Mv_a;
                    N=Na, sq=sq_a, q=ss_a.q, pr=pr_a, applyKtan_T=KredT_apply,
                    Mv_x=Mv_x_a, steady_thn=false))
                @test norm(y_ws - y_ref) / max(norm(y_ref), 1.0e-12) < 1.0e-13
            end
        end

        # (c.4) S7 AdjMG steady + Revolve: 1t vs nt parity, zero sparse K, & TALA pressure_cache_adj
        qt_mg = _g342_uniform_tree(3)
        ss_mg = make_semstokes(qt_mg, 2)
        sq_mg = ss_mg.su; Nmg = sq_mg.N
        lvs_mg = Set(qt_mg.leaves)
        pr_mg = Params(Ra=2.0e3, H=0.0, bc=:free, eta_law=:expT, deta_T=10.0)
        mk_mg = _g342_make_eta_expT(sq_mg, pr_mg, lvs_mg)
        th_mg0 = [0.05 * cospi(x) * sinpi(y) for (x, y) in sq_mg.coords]
        r_mg = semquad_step_newton(ss_mg, qt_mg, pr_mg, th_mg0, th_mg0, zeros(Nmg), zeros(Nmg),
                                   zeros(ss_mg.sp.N), mk_mg; dt=2.0e-3, dt_prev=2.0e-3,
                                   firststep=true, linear=:mg, mg_threads=nt_test,
                                   assemble_threads=nt_test, tol=1.0e-11, maxit=12)
        @test r_mg.converged
        du_mg = zeros(2 * Nmg); dp_mg = zeros(ss_mg.sp.N); dth_mg = copy(r_mg.theta)
        adj_dir = solve_semquad_adjoint_steady(
            ss_mg, qt_mg, pr_mg, r_mg.theta, r_mg.ux, r_mg.uz, r_mg.pv, mk_mg,
            du_mg, dp_mg, dth_mg; theta_n=th_mg0, theta_nm1=th_mg0,
            dt=2.0e-3, dt_prev=2.0e-3, firststep=true, linear=:direct, tol=1.0e-11)
        adj_mg1 = solve_semquad_adjoint_steady(
            ss_mg, qt_mg, pr_mg, r_mg.theta, r_mg.ux, r_mg.uz, r_mg.pv, mk_mg,
            du_mg, dp_mg, dth_mg; theta_n=th_mg0, theta_nm1=th_mg0,
            dt=2.0e-3, dt_prev=2.0e-3, firststep=true, linear=:mg,
            mg_threads=1, assemble_threads=1, tol=1.0e-11)
        adj_mgn = solve_semquad_adjoint_steady(
            ss_mg, qt_mg, pr_mg, r_mg.theta, r_mg.ux, r_mg.uz, r_mg.pv, mk_mg,
            du_mg, dp_mg, dth_mg; theta_n=th_mg0, theta_nm1=th_mg0,
            dt=2.0e-3, dt_prev=2.0e-3, firststep=true, linear=:mg,
            mg_threads=nt_test, assemble_threads=nt_test, tol=1.0e-11)
        @test adj_mgn.ctx.sys.K === nothing && adj_mgn.ctx.sys.Kred === nothing
        @test norm(adj_mg1.lambda - adj_dir.lambda) / max(norm(adj_dir.lambda), 1.0e-12) < 1.0e-9
        @test norm(adj_mgn.lambda - adj_dir.lambda) / max(norm(adj_dir.lambda), 1.0e-12) < 1.0e-9
        @test norm(adj_mgn.lambda - adj_mg1.lambda) / max(norm(adj_mg1.lambda), 1.0e-12) < 1.0e-9

        # Revolve 3-step MG adjoint parity (1t vs nt vs direct)
        dts_r = fill(2.0e-3, 3)
        dPhi_r = (n, st) -> n == 3 ? (zeros(2 * Nmg), zeros(ss_mg.sp.N), st.theta) :
                                     (zeros(2 * Nmg), zeros(ss_mg.sp.N), zeros(Nmg))
        rev_dir = solve_semquad_adjoint_revolve(
            ss_mg, qt_mg, pr_mg, th_mg0, dts_r, mk_mg, dPhi_r;
            snaps=2, linear=:direct, tol=1.0e-10, newton_tol=1.0e-11)
        rev_mgn = solve_semquad_adjoint_revolve(
            ss_mg, qt_mg, pr_mg, th_mg0, dts_r, mk_mg, dPhi_r;
            snaps=2, linear=:mg, mg_threads=nt_test, assemble_threads=nt_test,
            tol=1.0e-10, newton_tol=1.0e-11)
        @test rev_mgn.max_rel < 1.0e-9
        @test norm(rev_mgn.grad_theta0 - rev_dir.grad_theta0) /
              max(norm(rev_dir.grad_theta0), 1.0e-12) < 1.0e-8

        # (c.5) Nonsymmetric ALA pressure_cache vs pressure_cache_adj isolation + reset_solver_context!
        ctx_iso = SolverContext()
        with_solver_context(ctx_iso) do
            rs_ala = SemRefState(Tsurf=0.09, alpha=0.4, cp=1.0, g=1.0, rho0=1.0)
            pr_ala = Params(Ra=1.5e3, H=0.0, Di=0.4, bc=:free, eta_law=:expT, deta_T=5.0,
                            refstate=rs_ala, compress_p=true, compress_gamma=1.0, deviatoric=true)
            mk_ala = _g342_make_eta_expT(sq_mg, pr_ala, lvs_mg)
            r_ala = semquad_step_newton(ss_mg, qt_mg, pr_ala, th_mg0, th_mg0, zeros(Nmg),
                                        zeros(Nmg), zeros(ss_mg.sp.N), mk_ala;
                                        dt=2.0e-3, dt_prev=2.0e-3, firststep=true,
                                        linear=:mg, mg_threads=1, tol=1.0e-10, maxit=12)
            @test r_ala.converged
            @test ctx_iso.pressure_cache[] !== nothing
            fwd_key = ctx_iso.pressure_cache[].key
            adj_ala = solve_semquad_adjoint_steady(
                ss_mg, qt_mg, pr_ala, r_ala.theta, r_ala.ux, r_ala.uz, r_ala.pv, mk_ala,
                du_mg, dp_mg, copy(r_ala.theta); theta_n=th_mg0, theta_nm1=th_mg0,
                dt=2.0e-3, dt_prev=2.0e-3, firststep=true, linear=:mg, tol=1.0e-10)
            @test adj_ala.rel < 1.0e-9
            # Forward cache was NOT overwritten by nonsymmetric adjoint transpose cache
            @test ctx_iso.pressure_cache[].key == fwd_key
            @test ctx_iso.pressure_cache_adj[] !== nothing
            @test ctx_iso.pressure_cache_adj[].key != fwd_key
            @test ctx_iso.fgmres_outer_work[] !== nothing
            @test !ctx_iso.fgmres_outer_work[].in_use[]
            @test ctx_iso.saddle_work[] !== nothing
            @test !ctx_iso.saddle_work[].in_use
            reset_solver_context!(ctx_iso)
            @test ctx_iso.pressure_cache[] === nothing
            @test ctx_iso.pressure_cache_adj[] === nothing
            @test ctx_iso.fgmres_outer_work[] === nothing
            @test ctx_iso.saddle_work[] === nothing
        end

        # (c.6) Concurrent Threads.@spawn isolation of new SolverContext workspace slots
        ctx1 = SolverContext()
        ctx2 = SolverContext()
        t1 = Threads.@spawn with_solver_context(ctx1) do
            solve_semquad_adjoint_steady(
                ss_mg, qt_mg, pr_mg, r_mg.theta, r_mg.ux, r_mg.uz, r_mg.pv, mk_mg,
                du_mg, dp_mg, dth_mg; theta_n=th_mg0, theta_nm1=th_mg0,
                dt=2.0e-3, dt_prev=2.0e-3, firststep=true, linear=:mg,
                mg_threads=1, assemble_threads=1, tol=1.0e-11)
        end
        t2 = Threads.@spawn with_solver_context(ctx2) do
            solve_semquad_adjoint_steady(
                ss_mg, qt_mg, pr_mg, r_mg.theta, r_mg.ux, r_mg.uz, r_mg.pv, mk_mg,
                du_mg, dp_mg, 2.0 .* dth_mg; theta_n=th_mg0, theta_nm1=th_mg0,
                dt=2.0e-3, dt_prev=2.0e-3, firststep=true, linear=:mg,
                mg_threads=1, assemble_threads=1, tol=1.0e-11)
        end
        res1 = fetch(t1)
        res2 = fetch(t2)
        @test norm(res1.lambda - adj_mg1.lambda) / max(norm(adj_mg1.lambda), 1.0e-12) < 1.0e-11
        @test norm(res2.lambda - 2.0 .* adj_mg1.lambda) / max(norm(2.0 .* adj_mg1.lambda), 1.0e-12) < 1.0e-11
        @test ctx1.fgmres_outer_work[] !== ctx2.fgmres_outer_work[]
        @test ctx1.saddle_work[] !== ctx2.saddle_work[]
        @test !ctx1.fgmres_outer_work[].in_use[] && !ctx2.fgmres_outer_work[].in_use[]
        @test !ctx1.saddle_work[].in_use && !ctx2.saddle_work[].in_use

        # Exception safety: `in_use` flags must reset even if applyA throws
        wk_err = QuaST.FGMRESWork(4, 2)
        @test_throws ErrorException QuaST.fgmres_restarted(v -> error("boom"), ones(4);
                                                           maxit=2, restart=2, work=wk_err)
        @test !wk_err.in_use[]
    end
end
