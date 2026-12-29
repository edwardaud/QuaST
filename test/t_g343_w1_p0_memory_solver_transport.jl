# Stage W1 (Campaign W): P0 Memory Safety, Solver Guards & Transport Fixes (G343)
#
# Verifies all 7 Stage W1 P0 fixes from Round 4 audit (`orthogonal_depth_audit_v4.md`):
#   (a) `V4-P0-01`: `transfer_semquad(...; mode=:nodal)` with `old.p > new.p`
#       (box & `CurvedBox`) allocates `SemQuadEvalWork(old.p + 1)` — zero OOB;
#   (b) `V4-P0-02`: `transfer_semquad(...; mode=:l2, zero_walls=true)` on
#       non-unit-thickness shells (`PolarAnnulus(1,3)`, `AxisymmetricShell(1,3)`)
#       normalizes height by `_amr_height_span(g)` and preserves interior nodes;
#   (c) `V4-P0-03`: `linear=:schur_cg` explicitly rejects TALA `compress_block`
#       (`mass_form=:boussinesq`) instead of returning a silent 10.4% wrong velocity;
#   (d) `V4-P0-04`: `solve_semquad_composition_ev` / `_comp_ev_field` with `ev=0.0`
#       truly disables entropy viscosity (`nu_ev == 0`) instead of injecting `nu_max`;
#   (e) `V4-P0-07`: nested `fgmres_restarted` never corrupts a shared `FGMRESWork`
#       across restart cycles, and degenerate/lucky breakdown (`den == 0`) returns
#       cleanly without `SingularException`;
#   (f) `V4-P0-08`: Spiegelman 2016 `examples/benchmark_modern.jl` Newton-MG unpacks
#       `(sol, nit, rel_lin, _)` correctly so Newton-MG matches `:direct`;
#   (g) `V4-P0-09`: `solve_semquad_porosity_step` / `solve_semquad_volatile_step`
#       under `advection=:conservative` (and `:skew`) includes the boundary flux
#       integral so uniform fields are preserved to machine precision on open/outflow
#       walls while closed walls remain strictly mass-conserving.

using Test
using LinearAlgebra
using SparseArrays
using QuaST

@testset "G343 Stage W1: P0 Memory, Solver Guards & Transport Fixes" begin

    # (a) V4-P0-01: nodal transfer with old.p > new.p (box & curved)
    @testset "G343 (a) V4-P0-01 transfer_semquad nodal p-coarsening" begin
        qt = Quadtree(1; Lx=1.0, cells_x=2, cells_y=2)
        refine!(qt, (0, 0, 0)); balance!(qt)
        for geom in (CartesianBox(1.0), CurvedBox(0.05, 1.0))
            sq3 = make_semquad(qt, 3; geom=geom)
            sq2 = make_semquad(qt, 2; geom=geom)
            # Verify exact nodal evaluation against source interpolant (including CurvedBox)
            f_smooth(x, y) = 1.0 + 0.7 * x - 0.4 * y + 0.3 * x * y
            u3 = [f_smooth(x, y) for (x, y) in sq3.coords]
            u2 = transfer_semquad(sq3, u3, sq2; mode=:nodal)
            u2_ref = geom isa CartesianBox ?
                     [f_smooth(x, y) for (x, y) in sq2.coords] :
                     [QuaST._semquad_eval_at(sq3, u3, x, y, Set(sq3.leaves)) for (x, y) in sq2.coords]
            @test maximum(abs.(u2 .- u2_ref)) < 1.0e-12
            # Also p=4 -> p=2
            sq4 = make_semquad(qt, 4; geom=geom)
            u4 = [f_smooth(x, y) for (x, y) in sq4.coords]
            u2b = transfer_semquad(sq4, u4, sq2; mode=:nodal)
            u2b_ref = geom isa CartesianBox ?
                      [f_smooth(x, y) for (x, y) in sq2.coords] :
                      [QuaST._semquad_eval_at(sq4, u4, x, y, Set(sq4.leaves)) for (x, y) in sq2.coords]
            @test maximum(abs.(u2b .- u2b_ref)) < 1.0e-12
        end
    end

    # (b) V4-P0-02: L2 transfer zero_walls=true on non-unit-thickness shells
    @testset "G343 (b) V4-P0-02 transfer_semquad L2 non-unit-thickness shells" begin
        for (g, qt_base) in (
            (PolarAnnulus(1.0, 3.0, pi / 2; seam=:wall), Quadtree(1; Lx=1.0, cells_x=2, cells_y=2)),
            (AxisymmetricShell(1.0, 3.0; phi_min=-pi / 3, phi_max=pi / 3), Quadtree(1; Lx=1.0, cells_x=2, cells_y=2)),
        )
            # Uniform & AMR meshes (covers both unconstrained and hanging-constrained branches)
            for do_amr in (false, true)
                qt = deepcopy(qt_base)
                if do_amr
                    refine!(qt, (0, 0, 0)); balance!(qt)
                end
                sq = make_semquad(qt, 2; geom=g)
                h_span = g.R1 - g.R0
                # Choose an exact C^0 hanging-constrained field (identical on master/slave)
                u_in = [sinpi(height(g, x, y) / h_span) for (x, y) in sq.coords]
                cons_b = semquad_constraints(sq, qt; geom=g)
                if !isempty(cons_b)
                    _, C_b, _ = QuaST._affine_constraint(sq.N, cons_b, Dict{Int,Float64}())
                    # Project onto conforming subspace so L2 transfer is exact identity
                    u_in = C_b * u_in[setdiff(1:sq.N, collect(keys(cons_b)))]
                end
                u_out = transfer_semquad(sq, u_in, sq; mode=:l2, zero_walls=true, qt_new=qt)
                interior = [i for (i, (x, y)) in enumerate(sq.coords)
                            if 1.0e-10 * h_span < height(g, x, y) < h_span * (1.0 - 1.0e-10)]
                walls = [i for (i, (x, y)) in enumerate(sq.coords)
                         if height(g, x, y) <= 1.0e-10 * h_span || height(g, x, y) >= h_span * (1.0 - 1.0e-10)]
                @test !isempty(interior) && !isempty(walls)
                @test maximum(abs.(u_out[walls])) == 0.0
                # Interior nodes (including those with height >= 1.0!) must match input
                @test maximum(abs.(u_out[interior] .- u_in[interior])) < 1.0e-11
                @test count(i -> u_out[i] == 0.0, interior) == 0
            end
        end
    end

    # (c) V4-P0-03: linear=:schur_cg rejects compress_block (TALA boussinesq & anelastic)
    @testset "G343 (c) V4-P0-03 schur_cg rejects TALA compress_block" begin
        qt = Quadtree(1; Lx=1.0, cells_x=2, cells_y=2)
        g = CurvedBox(0.05, 1.0)
        ss = make_semstokes(qt, 2; geom=g)
        ref = SemRefState(Tsurf=0.091)
        pr_c = Params(Di=0.5, compress_p=true, compress_gamma=1.0, refstate=ref)
        Pcm = QuaST.compress_block_fun(ss, qt, pr_c)
        eta_f(x, y) = 1.0
        fx(x, y) = 0.0
        fz(x, y) = 100.0 * sinpi(height(g, x, y)) * cospi(x)
        zfn(x, y) = 0.0
        @test_throws ArgumentError solve_semquad_stokes_var(
            ss, qt, eta_f, fx, fz, zfn, zfn;
            bc=:free, linear=:schur_cg, mass_form=:boussinesq, compress_block=Pcm)
        # Direct & MG both succeed and agree closely
        u_d, _, _, _, _ = solve_semquad_stokes_var(
            ss, qt, eta_f, fx, fz, zfn, zfn;
            bc=:free, linear=:direct, mass_form=:boussinesq, compress_block=Pcm)
        u_m, _, _, _, _ = solve_semquad_stokes_var(
            ss, qt, eta_f, fx, fz, zfn, zfn;
            bc=:free, linear=:mg, mg_tol=1.0e-10, mass_form=:boussinesq, compress_block=Pcm)
        @test norm(u_m - u_d) / max(norm(u_d), 1.0e-30) < 1.0e-8
    end

    # (d) V4-P0-04: composition_ev with ev=0.0 truly disables artificial viscosity
    @testset "G343 (d) V4-P0-04 composition_ev ev=0.0 disables EV" begin
        qt = Quadtree(2; Lx=1.0, cells_x=2, cells_y=2)
        for lf in collect(qt.leaves); refine!(qt, lf); end
        sq = make_semquad(qt, 2)
        C_n = [y < 0.5 ? 1.0 : 0.0 for (x, y) in sq.coords]
        C_nm1 = copy(C_n)
        ux = [sinpi(x) * cospi(y) for (x, y) in sq.coords]
        uz = [-cospi(x) * sinpi(y) for (x, y) in sq.coords]
        nu_zero_1 = QuaST._comp_ev_field(sq, C_n, C_nm1, ux, uz, 0.01, 0.0, 0.052, 0.0, true)
        nu_zero_2 = QuaST._comp_ev_field(sq, C_n, C_nm1, ux, uz, 0.01, 0.0, 0.052, 0.0, false)
        nu_pos = QuaST._comp_ev_field(sq, C_n, C_nm1, ux, uz, 0.01, 0.5, 0.052, 0.0, false)
        @test maximum(nu_zero_1) == 0.0
        @test maximum(nu_zero_2) == 0.0
        @test maximum(nu_pos) > 1.0e-3
        # Full solve with ev=0.0 & kappa=0.0 matches ev=0.0 & ev_cmax=0.0 bit-for-bit
        c_def = solve_semquad_composition_ev(sq, qt, C_n, C_nm1, ux, uz, 0.005, 0.005, false;
                                             ev=0.0, kappa=0.0, clamp_bounds=nothing)
        c_both0 = solve_semquad_composition_ev(sq, qt, C_n, C_nm1, ux, uz, 0.005, 0.005, false;
                                               ev=0.0, ev_cmax=0.0, kappa=0.0, clamp_bounds=nothing)
        @test c_def == c_both0
    end

    # (e) V4-P0-07: nested fgmres_restarted workspace safety & degenerate breakdown
    @testset "G343 (e) V4-P0-07 nested FGMRESWork & breakdown safety" begin
        n = 24
        A = spdiagm(-1 => fill(-0.3, n - 1), 0 => Float64[2.0 + 0.1 * i for i in 1:n],
                    1 => fill(-0.2, n - 1))
        b = [sin(1.3 * i) + 0.2 * cos(0.7 * i) for i in 1:n]
        # Allocate a workspace smaller than outer restart (m_w=3 < restart=5) so outer
        # falls into reuse_w=false on cycle 1 and hits m==3 on cycle 2:
        wk = QuaST.FGMRESWork(n, 3)
        precond_nested(v) = begin
            z, _, _ = QuaST.fgmres_restarted(x -> A * x, v; tol=1.0e-2, maxit=3, restart=3, work=wk)
            return z
        end
        x_clean, rel_clean, _ = QuaST.fgmres_restarted(x -> A * x, b;
            precond=precond_nested, tol=1.0e-12, maxit=8, restart=5)
        x_wk, rel_wk, _ = QuaST.fgmres_restarted(x -> A * x, b;
            precond=precond_nested, tol=1.0e-12, maxit=8, restart=5, work=wk)
        @test !wk.in_use[]
        @test norm(x_wk - x_clean) < 1.0e-13
        @test abs(rel_wk - rel_clean) < 1.0e-13

        # Degenerate / lucky breakdown (`den == 0` when A * z_k = 0 after step 1)
        A_deg = zeros(Float64, 4, 4)
        A_deg[1, 1] = 2.0
        b_deg = [1.0, 0.5, 0.0, 0.0]
        x_deg, rel_deg, nit_deg = QuaST.fgmres_restarted(x -> A_deg * x, b_deg;
            tol=1.0e-12, maxit=6, restart=4)
        @test all(isfinite, x_deg)
        @test abs(x_deg[1] - 0.5) < 1.0e-13
        @test nit_deg >= 1
    end

    # (f) V4-P0-08: benchmark_modern.jl Spiegelman Newton-MG tuple unpack check
    @testset "G343 (f) V4-P0-08 Spiegelman Newton-MG unpack consistency" begin
        src = read(joinpath(@__DIR__, "..", "examples", "benchmark_modern.jl"), String)
        @test occursin("sol, _, rel_lin, _ = QuaST.semquad_mg_saddle_solve(", src)
        @test !occursin("sol, rel_lin, _, _ = QuaST.semquad_mg_saddle_solve(", src)
    end

    # (g) V4-P0-09: two-phase :conservative & :skew boundary outflow flux
    @testset "G343 (g) V4-P0-09 two-phase conservative open-outflow flux" begin
        qt = Quadtree(2; Lx=1.0, cells_x=2, cells_y=2)
        for lf in collect(qt.leaves); refine!(qt, lf); end
        for geom in (CartesianBox(1.0), CurvedBox(0.04, 1.0))
            sq = make_semquad(qt, 2; geom=geom)
            N = sq.N
            phi0 = fill(0.1, N)
            ux_open = zeros(N)
            uz_open = ones(N) # uniform open outflow uz = +1 across top/bottom walls
            for adv in (:conservative, :skew, :galerkin)
                phi1 = solve_semquad_porosity_step(
                    sq, qt, phi0, phi0, ux_open, uz_open, zeros(N),
                    0.02, 0.02, true;
                    advection=adv, scheme=:cn, ev=0.0, kappa=0.0, clamp_bounds=nothing)
                @test maximum(abs.(phi1 .- 0.1)) < 1.0e-13
            end
            # Closed-wall recirculating flow: exact global mass conservation for :conservative
            ux_cl = [sinpi(x) * cospi(height(geom, x, y)) for (x, y) in sq.coords]
            uz_cl = [-cospi(x) * sinpi(height(geom, x, y)) for (x, y) in sq.coords]
            if geom isa CartesianBox
                phi_c0 = [0.05 + 0.05 * exp(-((x - 0.5)^2 + (y - 0.5)^2) / 0.04) for (x, y) in sq.coords]
                M = semquad_mass(sq)
                m0 = sum(M * phi_c0)
                phi_c1 = solve_semquad_porosity_step(
                    sq, qt, phi_c0, phi_c0, ux_cl, uz_cl, zeros(N),
                    0.01, 0.01, true;
                    advection=:conservative, scheme=:cn, ev=0.0, kappa=0.0, clamp_bounds=nothing)
                m1 = sum(M * phi_c1)
                @test abs(m1 - m0) / m0 < 1.0e-13
            end
        end
        # Also verify volatile step under open outflow
        sq_b = make_semquad(qt, 2)
        Nb = sq_b.N
        c0 = fill(0.25, Nb)
        c1 = solve_semquad_volatile_step(
            sq_b, qt, c0, c0, fill(0.05, Nb), zeros(Nb), ones(Nb), zeros(Nb), ones(Nb),
            0.02, 0.02, true;
            advection=:conservative, scheme=:cn, ev=0.0, kappa=0.0, clamp_bounds=nothing)
        @test maximum(abs.(c1 .- 0.25)) < 1.0e-13
    end
end
