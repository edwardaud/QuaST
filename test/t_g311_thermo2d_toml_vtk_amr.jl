# Gate G311 — Stage W1: 2-D multi-lithology ThermoTable driving, V2-V5 TOML
# parameter cards (+ V3-BUG-009 fix), VTK/VTP/DG/geodynamic export (+ V3-BUG-010
# fix), and composite weighted AMR indicators.

using Test
using LinearAlgebra
using Base64
using QuaST

function _g311_decode_vtk_bin(b64::AbstractString, ::Type{T}) where {T}
    raw = base64decode(strip(b64))
    nb = ltoh(reinterpret(UInt32, raw[1:4])[1])
    @assert nb == length(raw) - 4 "VTK binary header mismatch: $nb vs $(length(raw) - 4)"
    return collect(ltoh.(reinterpret(T, raw[5:end])))
end

function _g311_extract_arr(xml::AbstractString, name::AbstractString)
    pat = Regex("<DataArray[^>]*Name=\"$(name)\"[^>]*>(.*?)</DataArray>", "s")
    m = match(pat, xml)
    m === nothing && error("DataArray Name=\"$name\" not found in XML")
    return m.captures[1]
end

@testset "G311: Stage W1 — 2-D ThermoTable, TOML V2-V5, VTK/VTP/DG, Composite AMR" begin
    # =========================================================================
    # (a) 2-D multi-lithology ThermoTable driving + Newton parity + guards
    # =========================================================================
    @testset "(a) 2-D multi-lithology ThermoTable driving & Newton parity" begin
        sc = MantleScales(D=1.0e6, rho0=3300.0, g=10.0, alpha=3.0e-5,
                          cp=1200.0, kappa=1.0e-6, dT=1000.0, T_surf=300.0,
                          eta0=1.0e21)
        Ra_sc = rayleigh_number(sc)
        T_grid = collect(range(200.0, 2600.0; length=25))
        P_grid = collect(range(0.0, 6.0e10; length=21))

        # Linear-EOS tables for exact Boussinesq thermochemical parity check:
        #   rho1(T, P) = rho0 * (1 - alpha0 * (T - T_surf))
        #   rho2(T, P) = rho1(T, P) + rho0 * alpha0 * dT * B_comp
        B_comp = 0.6
        drho_C = sc.rho0 * sc.alpha * sc.dT * B_comp
        tbl1 = thermo_table_from_functions(
            T_grid, P_grid;
            rho_fun=(T, P) -> sc.rho0 * (1.0 - sc.alpha * (T - sc.T_surf)),
            alpha_fun=(T, P) -> sc.alpha,
            cp_fun=(T, P) -> sc.cp,
            vp_fun=(T, P) -> 8000.0 - 0.3 * (T - 300.0) + 2.0e-8 * P,
            vs_fun=(T, P) -> 4500.0 - 0.2 * (T - 300.0) + 1.0e-8 * P,
            name="mantle_lin")
        tbl2 = thermo_table_from_functions(
            T_grid, P_grid;
            rho_fun=(T, P) -> sc.rho0 * (1.0 - sc.alpha * (T - sc.T_surf)) + drho_C,
            alpha_fun=(T, P) -> sc.alpha,
            cp_fun=(T, P) -> 1.25 * sc.cp,
            vp_fun=(T, P) -> 8400.0 - 0.3 * (T - 300.0) + 2.0e-8 * P,
            vs_fun=(T, P) -> 4700.0 - 0.2 * (T - 300.0) + 1.0e-8 * P,
            name="basalt_lin")
        tbl_nov = thermo_table_from_functions(
            T_grid, P_grid;
            rho_fun=(T, P) -> sc.rho0 * (1.0 - sc.alpha * (T - sc.T_surf)),
            alpha_fun=(T, P) -> sc.alpha,
            cp_fun=(T, P) -> sc.cp,
            name="no_seismic")

        s1 = MaterialSpec(name="mantle", eta_law=:const, eta_const=1.0, table=tbl1)
        s2 = MaterialSpec(name="basalt", eta_law=:const, eta_const=1.0, table=tbl2)
        mm_mix = MaterialModel([s1, s2]; scale=sc, table_interp=:bicubic)

        # 1. Exact mixing rules of `material_mix_thermo`
        w = [0.7, 0.3]
        Tk_q, Pp_q = 1000.0, 1.5e10
        e1 = thermo_eval(tbl1, Tk_q, Pp_q; interp=:bicubic)
        e2 = thermo_eval(tbl2, Tk_q, Pp_q; interp=:bicubic)
        mx = material_mix_thermo(mm_mix, w, Tk_q, Pp_q)
        @test isapprox(mx.rho, 0.7 * e1.rho + 0.3 * e2.rho; rtol=1e-13)
        @test isapprox(mx.rho_cp, 0.7 * e1.rho * e1.cp + 0.3 * e2.rho * e2.cp; rtol=1e-13)
        @test isapprox(mx.cp, mx.rho_cp / mx.rho; rtol=1e-13)
        @test isapprox(mx.drho_dT, -sc.rho0 * sc.alpha; rtol=1e-10)
        @test isapprox(mx.alpha_eff, -mx.drho_dT / mx.rho; rtol=1e-13)
        @test isapprox(mx.vp, 0.7 * e1.vp + 0.3 * e2.vp; rtol=1e-13)
        @test isapprox(mx.vs, 0.7 * e1.vs + 0.3 * e2.vs; rtol=1e-13)

        # NaN seismic propagation when a lithology omits vp/vs
        mm_nov = MaterialModel([s1, MaterialSpec(name="nov", table=tbl_nov)]; scale=sc)
        mx_nov = material_mix_thermo(mm_nov, [0.5, 0.5], Tk_q, Pp_q)
        @test isnan(mx_nov.vp) && isnan(mx_nov.vs) && isfinite(mx_nov.rho)

        # 2. Exact parity with linear Boussinesq thermochemical convection:
        #    use constant volumetric heat capacity `rho * cp = rho0 * cp0` so
        #    the energy equation matches Boussinesq `rho*cp = 1` identically,
        #    and compare both (i) against MaterialModel(B=B_comp) on sharp DG
        #    composition (same clamped volume fractions) and (ii) against raw
        #    Params(comp_B=B_comp) on smooth composition (no Q2 overshoot).
        rho1_lin(T, P) = sc.rho0 * (1.0 - sc.alpha * (T - sc.T_surf))
        rho2_lin(T, P) = rho1_lin(T, P) + drho_C
        tbl1_eq = thermo_table_from_functions(
            T_grid, P_grid;
            rho_fun=rho1_lin,
            alpha_fun=(T, P) -> sc.alpha,
            cp_fun=(T, P) -> sc.rho0 * sc.cp / rho1_lin(T, P),
            name="mantle_eqrcp")
        tbl2_eq = thermo_table_from_functions(
            T_grid, P_grid;
            rho_fun=rho2_lin,
            alpha_fun=(T, P) -> sc.alpha,
            cp_fun=(T, P) -> sc.rho0 * sc.cp / rho2_lin(T, P),
            name="basalt_eqrcp")
        mm_eq = MaterialModel([
            MaterialSpec(name="mantle", eta_law=:expT, deta_T=10.0, table=tbl1_eq),
            MaterialSpec(name="basalt", eta_law=:expT, deta_T=10.0, table=tbl2_eq),
        ]; scale=sc, table_interp=:bicubic)
        mm_lin_ref = MaterialModel([
            MaterialSpec(name="mantle", eta_law=:expT, deta_T=10.0, B=0.0),
            MaterialSpec(name="basalt", eta_law=:expT, deta_T=10.0, B=B_comp),
        ])

        qt = Quadtree(2; cells_x=2, cells_y=2)
        for lf in collect(qt.leaves)
            refine!(qt, lf)
        end
        sq = make_semquad(qt, 2)
        th0 = [0.05 * cos(pi * x) * sin(pi * y) for (x, y) in sq.coords]
        dg0 = init_dg_field(sq, (x, y) -> y < 0.35 ? 1.0 : 0.0; name="basalt", bounds=(0.0, 1.0))

        # Shared driver kwarg shape avoids redundant kwcall recompilations
        pr_tbl = Params(Ra=1.0e4, eta_law=:expT, deta_T=10.0, bc=:free)
        r_tbl = run_semquad_simulation(deepcopy(qt), pr_tbl, copy(th0);
                                       tstop=2e-4, dt0=1e-4, maxsteps=2,
                                       maxpic=1, pic_tol=1e-9, pic_mode=:picard,
                                       linear=:direct, mg_tol=1e-9,
                                       material_model=mm_eq,
                                       dg_fields=deepcopy(dg0))
        r_lin = run_semquad_simulation(deepcopy(qt), pr_tbl, copy(th0);
                                       tstop=2e-4, dt0=1e-4, maxsteps=2,
                                       maxpic=1, pic_tol=1e-9, pic_mode=:picard,
                                       linear=:direct, mg_tol=1e-9,
                                       material_model=mm_lin_ref,
                                       dg_fields=deepcopy(dg0))
        @test maximum(abs.(r_tbl.theta .- r_lin.theta)) / max(maximum(abs.(r_lin.theta)), 1e-12) < 1e-11
        @test maximum(abs.(r_tbl.ux .- r_lin.ux)) / max(maximum(abs.(r_lin.ux)), 1e-11) < 1e-11
        @test maximum(abs.(r_tbl.uz .- r_lin.uz)) / max(maximum(abs.(r_lin.uz)), 1e-11) < 1e-11
        # Also verify non-constant rho*cp genuinely changes thermal evolution
        r_varcp = run_semquad_simulation(deepcopy(qt), pr_tbl, copy(th0);
                                         tstop=2e-4, dt0=1e-4, maxsteps=2,
                                         maxpic=1, pic_tol=1e-9, pic_mode=:picard,
                                         linear=:direct, mg_tol=1e-9,
                                         material_model=mm_mix,
                                         dg_fields=deepcopy(dg0))
        @test norm(r_varcp.theta .- r_tbl.theta) / norm(r_tbl.theta) > 1e-3

        # 3. Compressible SemRefState(eos=:table) hydrostatic equilibrium & Maxwell latent heat
        # Build a table with a smooth exothermic phase transition around P = 1.5e10 Pa
        gamma_cl = 3.0e6 # Pa/K (positive Clapeyron slope -> exothermic)
        drho_ph = 200.0
        P0_ph = 1.5e10
        T0_ph = 1200.0
        w_ph = 2.0e9
        tbl_ph = thermo_table_from_functions(
            T_grid, P_grid;
            rho_fun=(T, P) -> begin
                s_ph = 0.5 * (1.0 + tanh((P - (P0_ph + gamma_cl * (T - T0_ph))) / w_ph))
                sc.rho0 * (1.0 - sc.alpha * (T - sc.T_surf) + 5.0e-12 * P) + drho_ph * s_ph
            end,
            alpha_fun=(T, P) -> sc.alpha,
            cp_fun=(T, P) -> sc.cp,
            vp_fun=(T, P) -> 8200.0,
            vs_fun=(T, P) -> 4600.0,
            name="mantle_phase")
        rs_ph = SemRefState(eos=:table, table=tbl_ph, scale=sc, Tsurf_K=300.0,
                            nz=257, table_interp=:bicubic)
        mm_ph_nolat = MaterialModel([MaterialSpec(name="m", eta_law=:const, table=tbl_ph)];
                                    scale=sc, table_interp=:bicubic, table_latent=false)
        mm_ph_lat = MaterialModel([MaterialSpec(name="m", eta_law=:const, table=tbl_ph)];
                                  scale=sc, table_interp=:bicubic, table_latent=true)

        # At the phase transition, exothermic gamma > 0 makes drho/dT MORE negative -> alpha_eff > alpha_tab
        mx_lat = material_mix_thermo(mm_ph_lat, [1.0], T0_ph, P0_ph)
        @test mx_lat.alpha_eff > mx_lat.alpha_tab * 1.5
        @test mx_lat.alpha == mx_lat.alpha_eff

        # Hydrostatic equilibrium at theta = 0: exact (< 1e-10) for smooth EOS
        # table and < 1e-4 even across the sharp tanh phase transition
        rs_sm = SemRefState(eos=:table, table=tbl1, scale=sc, Tsurf_K=300.0,
                            nz=129, table_interp=:bicubic)
        mm_sm = MaterialModel([MaterialSpec(name="m", eta_law=:const, table=tbl1)];
                              scale=sc, table_interp=:bicubic)
        pr_hyd_sm = Params(Ra=1.0e4, Di=dissipation_number(sc), eta_law=:const,
                           bc=:free, refstate=rs_sm, rho_ref_weight=true,
                           heating_adiabatic=true,
                           Twall_top=semquad_Tad(rs_sm, 1.0),
                           Twall_bot=semquad_Tad(rs_sm, 0.0))
        r_hyd_sm = run_semquad_simulation(deepcopy(qt), pr_hyd_sm, zeros(sq.N);
                                          tstop=1e-4, dt0=1e-4, maxsteps=1,
                                          maxpic=1, pic_tol=1e-9, pic_mode=:picard,
                                          linear=:direct, mg_tol=1e-9,
                                          material_model=mm_sm, dg_fields=nothing)
        @test semquad_vrms(r_hyd_sm.ss.su, r_hyd_sm.qt, r_hyd_sm.ux, r_hyd_sm.uz) < 1e-9

        pr_hyd = Params(Ra=1.0e4, Di=dissipation_number(sc), eta_law=:const,
                        bc=:free, refstate=rs_ph, rho_ref_weight=true,
                        heating_adiabatic=true,
                        Twall_top=semquad_Tad(rs_ph, 1.0),
                        Twall_bot=semquad_Tad(rs_ph, 0.0))
        r_hyd = run_semquad_simulation(deepcopy(qt), pr_hyd, zeros(sq.N);
                                       tstop=1e-4, dt0=1e-4, maxsteps=1,
                                       maxpic=1, pic_tol=1e-9, pic_mode=:picard,
                                       linear=:direct, mg_tol=1e-9,
                                       material_model=mm_ph_nolat, dg_fields=nothing)
        @test semquad_vrms(r_hyd.ss.su, r_hyd.qt, r_hyd.ux, r_hyd.uz) < 1e-4

        # Mapped PolarAnnulus with 2-D ThermoTable + table_latent effect
        g_ann = PolarAnnulus(1.22, 2.22, 0.5 * pi; seam=:wall)
        qt_ann = Quadtree(2; cells_x=2, cells_y=2)
        sq_ann = make_semquad(qt_ann, 2; geom=g_ann)
        th_ann = [0.1 * sin(pi * height(g_ann, x, y)) * cos(2 * atan(y, x)) for (x, y) in sq_ann.coords]
        r_a0 = run_semquad_simulation(deepcopy(qt_ann), pr_hyd, copy(th_ann);
                                      geom=g_ann, tstop=2e-4, dt0=1e-4, maxsteps=2,
                                      linear=:direct, material_model=mm_ph_nolat)
        r_a1 = run_semquad_simulation(deepcopy(qt_ann), pr_hyd, copy(th_ann);
                                      geom=g_ann, tstop=2e-4, dt0=1e-4, maxsteps=2,
                                      linear=:direct, material_model=mm_ph_lat)
        @test all(isfinite, r_a0.theta) && all(isfinite, r_a1.theta)
        @test norm(r_a1.theta .- r_a0.theta) > 1e-6 # Maxwell latent heat visibly alters T evolution

        # 4. Newton (direct & MG) parity with Picard under 2-D ThermoTable MaterialModel
        pr_nw = Params(Ra=1.0e4, eta_law=:expT, deta_T=20.0, bc=:free)
        mm_nw = MaterialModel([
            MaterialSpec(name="mantle", eta_law=:expT, deta_T=20.0, table=tbl1),
            MaterialSpec(name="basalt", eta_law=:expT, deta_T=20.0, table=tbl2),
        ]; scale=sc, table_interp=:bicubic)
        r_pic = run_semquad_simulation(deepcopy(qt), pr_nw, copy(th0);
                                       tstop=1e-4, dt0=1e-4, maxsteps=1,
                                       maxpic=25, pic_tol=1e-9, pic_mode=:picard,
                                       linear=:direct, mg_tol=1e-9,
                                       material_model=mm_nw,
                                       dg_fields=deepcopy(dg0))
        r_nwd = run_semquad_simulation(deepcopy(qt), pr_nw, copy(th0);
                                       tstop=1e-4, dt0=1e-4, maxsteps=1,
                                       maxpic=10, pic_tol=1e-9, pic_mode=:newton,
                                       linear=:direct, mg_tol=1e-9,
                                       material_model=mm_nw,
                                       dg_fields=deepcopy(dg0))
        r_nwm = run_semquad_simulation(deepcopy(qt), pr_nw, copy(th0);
                                       tstop=1e-4, dt0=1e-4, maxsteps=1,
                                       maxpic=10, pic_tol=1e-8, pic_mode=:newton,
                                       linear=:mg, mg_tol=1e-9,
                                       material_model=mm_nw,
                                       dg_fields=deepcopy(dg0))
        @test norm(r_nwd.theta .- r_pic.theta) / norm(r_pic.theta) < 1e-7
        @test norm(r_nwd.ux .- r_pic.ux) / max(norm(r_pic.ux), 1e-12) < 1e-7
        @test norm(r_nwm.theta .- r_nwd.theta) / norm(r_nwd.theta) < 1e-6

        # 5. Multi-lithology `semquad_seismic_velocities` overload
        seis_mm = semquad_seismic_velocities(r_tbl.ss.su, pr_tbl, r_tbl.theta,
                                             mm_mix, r_tbl.comp; pv=r_tbl.pv, sp=r_tbl.ss.sp)
        @test length(seis_mm.vp) == r_tbl.ss.su.N
        @test all(isfinite, seis_mm.vp) && all(isfinite, seis_mm.vs)
        @test all(isfinite, seis_mm.dvp_pct) && all(isfinite, seis_mm.dvs_pct)
        # Verify basalt-rich bottom has higher vp than mantle-rich top
        @test maximum(seis_mm.vp) > minimum(seis_mm.vp) + 100.0

        # 6. Double-counting & constructor guards
        @test_throws ArgumentError MaterialModel([s1, MaterialSpec(name="notab")]; scale=sc)
        @test_throws ArgumentError MaterialModel([s1]) # missing scale
        pt_bad = PhaseTransition(0.5, 0.05, 0.05, 0.5, 200.0, 0.5, -0.05)
        @test_throws ArgumentError run_semquad_simulation(
            deepcopy(qt), pr_tbl, copy(th0); tstop=1e-4, dt0=1e-4, maxsteps=1,
            material_model=mm_eq, dg_fields=deepcopy(dg0), phases=[pt_bad])
        @test_throws ArgumentError run_semquad_simulation(
            deepcopy(qt), Params(Ra=Ra_sc, eta_law=:expT, deta_T=10.0, comp_B=0.5),
            copy(th0); tstop=1e-4, dt0=1e-4, maxsteps=1,
            material_model=mm_eq, dg_fields=deepcopy(dg0))
        mm_badB = MaterialModel([
            MaterialSpec(name="m", table=tbl1),
            MaterialSpec(name="b", B=0.5, table=tbl2),
        ]; scale=sc)
        @test_throws ArgumentError run_semquad_simulation(
            deepcopy(qt), pr_tbl, copy(th0); tstop=1e-4, dt0=1e-4, maxsteps=1,
            material_model=mm_badB, dg_fields=deepcopy(dg0))
    end

    # =========================================================================
    # (b) TOML V2-V5 full coverage + V3-BUG-009 (pic_reject::Bool) fix
    # =========================================================================
    @testset "(b) TOML V2-V5 full coverage & V3-BUG-009 pic_reject fix" begin
        mktempdir() do dir
            # Write two BurnMan/CSV lookup tables on disk (relative path test)
            t1_path = joinpath(dir, "mantle.csv")
            t2_path = joinpath(dir, "crust.csv")
            open(t1_path, "w") do io
                println(io, "T(K),P(GPa),rho,alpha,cp,vp(km/s),vs(km/s)")
                for P in (0.0, 15.0, 30.0), T in (300.0, 1300.0, 2300.0)
                    rho = 3300.0 * (1.0 - 3e-5 * (T - 300.0) + 5e-3 * P)
                    println(io, "$T,$P,$rho,3.0e-5,1200.0,8.1,4.5")
                end
            end
            open(t2_path, "w") do io
                println(io, "T(K),P(GPa),rho,alpha,cp,vp(km/s),vs(km/s)")
                for P in (0.0, 15.0, 30.0), T in (300.0, 1300.0, 2300.0)
                    rho = 3450.0 * (1.0 - 3e-5 * (T - 300.0) + 5e-3 * P)
                    println(io, "$T,$P,$rho,2.8e-5,1150.0,8.4,4.7")
                end
            end

            card_path = joinpath(dir, "full_v3_card.toml")
            card_str = """
            [meta]
            name = "w1_full_v2_v5_card"
            description = "Exercises scales, FreeSurfaceBox, eos=table, MaterialModel, tracers history, DG, comp_ev, composite AMR, and pic_reject::Bool"
            schema_version = 1

            [geometry]
            type = "FreeSurfaceBox"
            Lx = 2.0
            xs = [0.0, 0.5, 1.0, 1.5, 2.0]
            top_h = [0.01, 0.0, -0.01, 0.0, 0.01]
            bot_h = [0.0, 0.0, 0.0, 0.0, 0.0]
            spline_bc = "clamped"

            [mesh]
            p = 2
            maxlevel = 3
            cells_x = 2
            cells_y = 1
            uniform_level = 1

            [scales]
            D = 1.0e6
            rho0 = 3300.0
            g = 9.81
            alpha = 3.0e-5
            cp = 1200.0
            k = 3.96
            dT = 1500.0
            T_surf = 300.0
            eta0 = 1.0e21

            [refstate]
            eos = "table"
            table_path = "mantle.csv"
            table_format = "csv"
            Tsurf_K = 300.0
            Psurf_Pa = 0.0
            table_interp = "bicubic"
            nz = 33

            [physics]
            Ra = 1.0e4
            bc = "free"
            wall_bc = ["free", "free", "free", "open"]
            Di = 0.24525
            heating_adiabatic = true
            rho_ref_weight = true

            [rheology]
            eta_law = "expT"
            deta_T = 10.0

            [material_model]
            eta_averaging = "geometric"
            k_averaging = "harmonic"
            G_averaging = "harmonic"
            table_interp = "bilinear"
            table_Psurf_Pa = 0.0
            table_latent = true

            [[materials]]
            name = "mantle"
            eta_law = "expT"
            deta_T = 10.0
            k = 1.0
            H = 0.0
            table_path = "mantle.csv"
            table_format = "csv"

            [[materials]]
            name = "crust"
            eta_law = "expT"
            deta_T = 10.0
            eta_min = 0.01
            yield_c = 50.0
            yield_phi = 0.2
            weak_f = 0.5
            weak_eps_ref = 0.1
            shear_modulus = 100.0
            k = 0.8
            H = 0.5
            table_path = "crust.csv"
            table_format = "csv"

            [free_surface]
            fs_theta = 0.8
            fs_gamma_top = 1.0e3
            fs_gamma_bot = 0.0
            fs_kappa_surf = 1.0e-4
            fs_top = true
            fs_bot = false
            fs_scheme = "kinematic"

            [driver]
            dt0 = 1.0e-4
            tstop = 2.0e-4
            maxsteps = 1
            linear = "direct"
            pic_mode = "picard"
            pic_reject = true
            pic_reject_max = 3
            pic_diag = true
            newton_maxit = 12
            mg_smoothing = "taper"
            steady_vrms = true
            corotation_guard = false

            [amr]
            amr_every = 1
            amr_indicator = "composite"
            refine_frac = 0.25
            coarsen_frac = 0.05
            max_level = 3
            [amr.amr_weights]
            theta = 1.0
            composition = 2.0
            free_surface = 0.5

            [tracers]
            per_leaf = 9
            placement = "regular"
            seed = 7
            names = ["crust"]
            track_chi = true
            track_stress = true
            chi0 = 0.05
            tracer_history_weak = true
            tracer_history_stress = true

            [dg_fields]
            names = ["crust"]
            bounds = [0.0, 1.0]
            dg_cfl = 0.4
            dg_limit = true

            [comp_ev]
            comp_ev_c = 0.5
            comp_ev_cmax = 0.052
            comp_kappa = 1.0e-4
            comp_ev_clamp = [0.0, 1.0]
            """
            write(card_path, card_str)

            c1 = load_toml_card(card_path)
            @test c1.geom isa FreeSurfaceBox
            @test c1.geom.Lx == 2.0
            @test c1.geom.top_h == [0.01, 0.0, -0.01, 0.0, 0.01]
            @test c1.scales isa MantleScales
            @test c1.scales.D == 1.0e6
            @test c1.params.refstate !== nothing && c1.params.refstate.prof.eos === :table
            @test c1.material_model isa MaterialModel
            @test length(c1.material_model.materials) == 2
            @test c1.material_model.table_latent === true
            @test c1.material_model.materials[2].table !== nothing
            # V3-BUG-009 regression pin: pic_reject MUST be Bool!
            @test c1.driver.pic_reject === true
            @test c1.driver.fs_theta == 0.8
            @test c1.driver.fs_gamma_top == 1.0e3
            @test c1.driver.amr_indicator === :composite
            @test c1.driver.amr_weights == (composition=2.0, free_surface=0.5, theta=1.0)
            @test c1.driver.tracer_history_weak === true
            @test c1.driver.dg_cfl == 0.4
            @test c1.driver.comp_ev_clamp == (0.0, 1.0)
            @test c1.tracers.track_chi === true
            @test c1.tracers.chi0 == 0.05
            @test c1.dg_fields.bounds == (0.0, 1.0)

            # Save -> reload round-trip preserves every field identically
            rt_path = joinpath(dir, "roundtrip.toml")
            save_toml_card(rt_path, c1)
            c2 = load_toml_card(rt_path)
            @test c2.geom.stamp == c1.geom.stamp
            @test c2.scales.D == c1.scales.D && isapprox(c2.scales.kappa, c1.scales.kappa; rtol=1e-12)
            @test c2.params.refstate.prof.eos === :table
            @test isapprox(semquad_rho(c2.params.refstate, 0.4),
                           semquad_rho(c1.params.refstate, 0.4); rtol=1e-13)
            @test length(c2.material_model.materials) == 2
            @test c2.material_model.table_latent === true
            @test c2.driver.pic_reject === true
            @test c2.driver.amr_weights == c1.driver.amr_weights
            @test c2.driver.fs_gamma_top == c1.driver.fs_gamma_top

            # Execute mesh construction directly from the loaded FreeSurfaceBox card
            cm = make_card_mesh(c2)
            @test cm.sq.geom isa FreeSurfaceBox
            @test length(cm.qt.leaves) == 8

            # Strict schema validation guards
            @test_throws ArgumentError parse_toml_card("[bogus]\nx = 1\n")
            @test_throws ArgumentError parse_toml_card("[scales]\nbad = 1.0\n")
            @test_throws ArgumentError parse_toml_card("[material_model]\neta_averaging = \"harmonic\"\n")
            @test_throws ArgumentError parse_toml_card("[refstate]\neos = \"table\"\ntable_path = \"x.csv\"\n")
            @test_throws ArgumentError parse_toml_card("[amr]\namr_indicator = \"composite\"\n[amr.amr_weights]\nbogus = 1.0\n")
            @test_throws ArgumentError parse_toml_card("[amr]\namr_indicator = \"composite\"\n[amr.amr_weights]\ntheta = -1.0\n")
            @test_throws ArgumentError parse_toml_card("[geometry]\ntype = \"FreeSurfaceBox\"\nR0 = 1.22\n")
        end
    end

    # =========================================================================
    # (c) VTK/VTP/DG/Geodynamic Export & V3-BUG-010 Fix
    # =========================================================================
    @testset "(c) VTK/VTP/DG/Geodynamic Export & V3-BUG-010 NaN-safe seismic export" begin
        mktempdir() do dir
            # 1. Discontinuous `export_vtu_dg` on 2:1 AMR CartesianBox & periodic PolarAnnulus
            qt = Quadtree(3; cells_x=2, cells_y=2)
            refine!(qt, (0, 0, 0))
            balance!(qt)
            ss = make_semstokes(qt, 2)
            sq, sp = ss.su, ss.sp
            # Sharp discontinuous step along x = 0.5 (exact element interface!
            # L2 projection evaluates Gauss interior points strictly inside each leaf)
            dg = init_dg_field(sq, (x, y) -> x < 0.5 ? 0.0 : 1.0; name="slab", project=true)
            theta = [sin(pi * x) * sin(pi * y) for (x, y) in sq.coords]
            ux = [y for (_, y) in sq.coords]
            uz = [-x for (x, _) in sq.coords]
            pv = [x - y for (x, y) in sp.coords]

            vtu_dg_bin = joinpath(dir, "dg_bin.vtu")
            vtu_dg_asc = joinpath(dir, "dg_asc.vtu")
            export_vtu_dg(vtu_dg_bin, sq, dg; fields=(theta=theta,), vectors=(u=(ux, uz),),
                          p_field=pv, sp=sp, mode=:biquadratic, encoding=:binary)
            export_vtu_dg(vtu_dg_asc, sq, dg; fields=(theta=theta,),
                          mode=:subquad, encoding=:ascii)
            xml_dg = read(vtu_dg_bin, String)
            nleaves = length(sq.leaves)
            ndg = nleaves * (sq.p + 1)^2
            @test occursin("NumberOfPoints=\"$ndg\" NumberOfCells=\"$nleaves\"", xml_dg)
            slab_dec = _g311_decode_vtk_bin(_g311_extract_arr(xml_dg, "slab"), Float64)
            pts_dec = reshape(_g311_decode_vtk_bin(_g311_extract_arr(xml_dg, "Points"), Float64), 3, ndg)
            # Verify sharp jump preserved on duplicated nodes at x = 0.5: both ~0.0 and ~1.0 coexist!
            on_seam = [i for i in 1:ndg if abs(pts_dec[1, i] - 0.5) < 1e-12]
            @test !isempty(on_seam)
            @test abs(minimum(slab_dec[on_seam])) < 1e-13 &&
                  abs(maximum(slab_dec[on_seam]) - 1.0) < 1e-13
            @test occursin("NumberOfPoints=\"$ndg\" NumberOfCells=\"$(4 * nleaves)\"",
                           read(vtu_dg_asc, String))

            # Periodic PolarAnnulus DG export
            g_ring = PolarAnnulus(1.22, 2.22, 2.0 * pi; seam=:periodic)
            qt_ring = Quadtree(2; cells_x=1, cells_y=4, seam=:periodic)
            sq_ring = make_semquad(qt_ring, 2; geom=g_ring)
            dg_ring = init_dg_field(sq_ring, (x, y) -> y >= 0.0 ? 1.0 : 0.0; name="hemi", project=false)
            vtu_ring_dg = joinpath(dir, "ring_dg.vtu")
            export_vtu_dg(vtu_ring_dg, sq_ring, dg_ring)
            @test occursin("Name=\"hemi\"", read(vtu_ring_dg, String))

            # 2. `export_vtp_tracers` & `export_vtu_tracers` with particle history (chi, txx, tyy, txy, tau_II)
            sw = init_tracers(sq, (x, y) -> y < 0.5 ? 1.0 : 0.0;
                              per_leaf=4, names=["crust"],
                              track_chi=true, track_stress=true, chi0=0.25)
            for i in eachindex(sw.x)
                sw.chi[i] = 0.1 + 0.2 * sw.x[i]
                sw.txx[i] = 3.0
                sw.tyy[i] = -1.0
                sw.txy[i] = 2.0
            end
            tau_exp = sqrt(3.0^2 + (-1.0)^2 + 3.0 * (-1.0) + 2.0^2) # sqrt(11)
            vtp_tr = joinpath(dir, "tracers.vtp")
            vtu_tr = joinpath(dir, "tracers.vtu")
            export_vtp_tracers(vtp_tr, sw)
            export_vtu_tracers(vtu_tr, sw)
            xml_vtp = read(vtp_tr, String)
            xml_vtu = read(vtu_tr, String)
            @test occursin("<VTKFile type=\"PolyData\"", xml_vtp)
            @test occursin("NumberOfVerts=\"$(length(sw))\"", xml_vtp)
            @test occursin("<Verts>", xml_vtp)
            for xml_t in (xml_vtp, xml_vtu)
                chi_dec = _g311_decode_vtk_bin(_g311_extract_arr(xml_t, "chi"), Float64)
                tau_dec = _g311_decode_vtk_bin(_g311_extract_arr(xml_t, "tau_II"), Float64)
                @test maximum(abs.(chi_dec .- sw.chi)) == 0.0
                @test maximum(abs.(tau_dec .- tau_exp)) < 1e-14
            end
            # Without history allocated, `export_vtu_tracers` omits history arrays (G301 compat)
            sw_nohist = init_tracers(sq, (x, y) -> 1.0; per_leaf=4)
            vtu_nh = joinpath(dir, "tracers_nh.vtu")
            export_vtu_tracers(vtu_nh, sw_nohist)
            @test !occursin("Name=\"chi\"", read(vtu_nh, String))
            @test !occursin("Name=\"tau_II\"", read(vtu_nh, String))

            # 3. `geodynamic_export_fields` & `export_vtu_geodynamics` (V3-BUG-010)
            sc = MantleScales()
            Tg = [300.0, 1500.0, 3000.0]; Pg = [0.0, 5e10, 1.4e11]
            tbl_no_v = thermo_table_from_functions(
                Tg, Pg; rho_fun=(T, P) -> 3300.0, alpha_fun=(T, P) -> 3e-5,
                cp_fun=(T, P) -> 1250.0)
            tbl_with_v = thermo_table_from_functions(
                Tg, Pg; rho_fun=(T, P) -> 3300.0, alpha_fun=(T, P) -> 3e-5,
                cp_fun=(T, P) -> 1250.0, vp_fun=(T, P) -> 8500.0, vs_fun=(T, P) -> 4800.0)
            pr_g = Params(Ra=1e4)
            s_nov = semquad_seismic_velocities(sq, pr_g, theta, tbl_no_v, sc)
            s_wth = semquad_seismic_velocities(sq, pr_g, theta, tbl_with_v, sc)
            f_nov = geodynamic_export_fields(s_nov)
            f_wth = geodynamic_export_fields(s_wth)
            @test haskey(f_nov, "rho") && !haskey(f_nov, "vp") && !haskey(f_nov, "vs")
            @test haskey(f_wth, "vp") && haskey(f_wth, "vs") && haskey(f_wth, "dvp_pct")
            vtu_geo_nov = joinpath(dir, "geo_nov.vtu")
            vtu_geo_wth = joinpath(dir, "geo_wth.vtu")
            export_vtu_geodynamics(vtu_geo_nov, sq; seismic=s_nov, fields=(theta=theta,))
            export_vtu_geodynamics(vtu_geo_wth, sq; seismic=s_wth, fields=(theta=theta,))
            @test occursin("Name=\"rho\"", read(vtu_geo_nov, String))
            @test !occursin("Name=\"vp\"", read(vtu_geo_nov, String))
            @test occursin("Name=\"vp\"", read(vtu_geo_wth, String))

            # 4. `export_vtp_surface` (FreeSurfaceBox open + PolarAnnulus closed + explicit topo)
            g_fs = FreeSurfaceBox(; Lx=2.0, nx=17, top_fun=x -> 0.02 * cos(pi * x))
            qt_fs = Quadtree(2; Lx=2.0, cells_x=2, cells_y=1)
            sq_fs = make_semquad(qt_fs, 2; geom=g_fs)
            vtp_fs = joinpath(dir, "surf_fs.vtp")
            export_vtp_surface(vtp_fs, sq_fs, :top;
                               fields=(h_top=[fs_top_elevation(g_fs, x) for (x, _) in sq_fs.coords],))
            xml_fs = read(vtp_fs, String)
            @test occursin("<VTKFile type=\"PolyData\"", xml_fs)
            @test occursin("<Lines>", xml_fs)
            @test occursin("NumberOfPoints=\"5\" NumberOfVerts=\"0\" NumberOfLines=\"4\"", xml_fs)

            vtp_ring_s = joinpath(dir, "surf_ring.vtp")
            export_vtp_surface(vtp_ring_s, sq_ring, :top;
                               fields=(T=[x for (x, _) in sq_ring.coords],))
            xml_rs = read(vtp_ring_s, String)
            # Closed ring has NumberOfLines == NumberOfPoints (wraps last -> 0)
            m_pts = match(r"NumberOfPoints=\"(\d+)\".*NumberOfLines=\"(\d+)\"", xml_rs)
            @test m_pts !== nothing && m_pts.captures[1] == m_pts.captures[2]
            conn_rs = _g311_decode_vtk_bin(_g311_extract_arr(xml_rs, "connectivity"), Int32)
            @test conn_rs[end] == Int32(0)
        end
    end

    # =========================================================================
    # (d) Composite weighted AMR indicators (`:composite` + `amr_weights`)
    # =========================================================================
    @testset "(d) Composite weighted AMR indicators & driver/checkpoint integration" begin
        qt = Quadtree(3; cells_x=4, cells_y=4)
        ss = make_semstokes(qt, 2)
        sq, sp = ss.su, ss.sp

        # 1. Composition indicator: zero on constant, sharp peak on y = 0.5 interface
        c_const = fill(0.4, sq.N)
        eta_cc = semquad_composition_indicator(sq, qt, c_const)
        @test maximum(values(eta_cc)) < 1e-24

        # On an 8-row grid, interface leaves near y = 0.5 are strictly separated
        # from top/bottom wall rows (no shared face jump leakage into wall rows)
        qt8 = Quadtree(3; cells_x=2, cells_y=8)
        sq8 = make_semquad(qt8, 2)
        c_step = [0.5 * (1.0 + tanh((y - 0.5) / 0.06)) for (x, y) in sq8.coords]
        eta_cs = semquad_composition_indicator(sq8, qt8, c_step)
        mid8 = [lf for lf in sq8.leaves if lf[3] in (3, 4)]
        wall8 = [lf for lf in sq8.leaves if lf[3] in (0, 7)]
        @test minimum(eta_cs[lf] for lf in mid8) > 20.0 * maximum(eta_cs[lf] for lf in wall8)
        mid_leaves = [lf for lf in sq.leaves if 0.25 <= (lf[3] + 0.5) * QuaST.leaf_hy(sq, lf[1]) <= 0.75]
        edge_leaves = [lf for lf in sq.leaves if lf ∉ mid_leaves]

        # DG composition indicator on step interface at x = 0.5
        dg_step = init_dg_field(sq, (x, y) -> x < 0.5 ? 0.0 : 1.0; name="c", project=false)
        eta_dg = semquad_composition_indicator(sq, qt; dg_fields=dg_step)
        seam_lvs = [lf for lf in sq.leaves if lf[2] in (1, 2)]
        far_lvs = [lf for lf in sq.leaves if lf[2] in (0, 3)]
        @test minimum(eta_dg[lf] for lf in seam_lvs) > 0.0
        @test maximum(eta_dg[lf] for lf in far_lvs) < 1e-24

        # 2. Phase indicator: peaks along z = 0.5 transition on box & PolarAnnulus
        pr_ph = Params(Ra=1e4)
        th_zero = zeros(sq.N)
        pt = PhaseTransition(0.5, 0.04, 0.0, 0.5, 200.0, 0.5)
        eta_ph = semquad_phase_indicator(sq, qt, pr_ph, th_zero, [pt])
        @test minimum(eta_ph[lf] for lf in mid_leaves) > 10.0 * maximum(eta_ph[lf] for lf in edge_leaves)
        @test maximum(values(semquad_phase_indicator(sq, qt, pr_ph, th_zero, PhaseTransition[]))) == 0.0

        # 3. Plastic indicator: peaks on localized weakening shear band
        chi_band = [exp(-((x - 0.5) / 0.08)^2) for (x, _) in sq.coords]
        eta_pl = semquad_plastic_indicator(sq, qt; chi=chi_band)
        @test minimum(eta_pl[lf] for lf in seam_lvs) > 5.0 * maximum(eta_pl[lf] for lf in far_lvs)

        # 4. Free-surface indicator: peaks near deformed top flexure
        g_fs = FreeSurfaceBox(; Lx=1.0, nx=17, top_fun=x -> 0.03 * exp(-((x - 0.5) / 0.12)^2))
        sq_fs = make_semquad(qt, 2; geom=g_fs)
        eta_fs = semquad_free_surface_indicator(sq_fs, qt; geom=g_fs, top=true, bot=false, strip=0.1)
        top_center = [lf for lf in qt.leaves if lf[3] == 3 && lf[2] in (1, 2)]
        bot_lvs = [lf for lf in qt.leaves if lf[3] == 0]
        @test minimum(eta_fs[lf] for lf in top_center) > 100.0 * maximum(eta_fs[lf] for lf in bot_lvs)

        # 5. Composite scale-invariance & equivalence to `semquad_combined_jump`
        th_s = [0.2 * cos(pi * x) * sin(pi * y) for (x, y) in sq.coords]
        ux_s = [sin(pi * x) * cos(pi * y) for (x, y) in sq.coords]
        uz_s = [-cos(pi * x) * sin(pi * y) for (x, y) in sq.coords]
        e_c1 = semquad_composite_indicator(sq, qt; weights=(theta=1.0, velocity=1.0),
                                           theta=th_s, ux=ux_s, uz=uz_s)
        e_c2 = semquad_composite_indicator(sq, qt; weights=(theta=1.0, velocity=1.0),
                                           theta=th_s .* 1e4, ux=ux_s .* 1e-3, uz=uz_s .* 1e-3)
        for lf in sq.leaves
            @test isapprox(e_c1[lf], e_c2[lf]; rtol=1e-12)
        end
        # Matches normalized `semquad_combined_jump` up to a positive global scalar
        e_both = semquad_combined_jump(sq, qt, th_s, ux_s, uz_s)
        tot_b = sum(values(e_both))
        tot_c = sum(values(e_c1))
        for lf in sq.leaves
            @test isapprox(e_c1[lf] / tot_c, e_both[lf] / tot_b; rtol=1e-12)
        end
        # Zero-total component skipped cleanly (no NaN)
        e_zero = semquad_composite_indicator(sq, qt; weights=(theta=1.0, velocity=2.0),
                                             theta=th_s, ux=zeros(sq.N), uz=zeros(sq.N))
        @test all(isfinite, values(e_zero)) && sum(values(e_zero)) > 0.0

        # 6. End-to-end driver run + HDF5 checkpoint/restart guard with `amr_weights`
        mktempdir() do dir
            ckpt = joinpath(dir, "comp_amr.h5")
            qt_run = Quadtree(3; cells_x=2, cells_y=2)
            sq_run = make_semquad(qt_run, 2)
            th_run = [0.05 * cos(pi * x) * sin(pi * y) for (x, y) in sq_run.coords]
            dg_run = init_dg_field(sq_run, (x, y) -> y < 0.4 ? 1.0 : 0.0; name="dense")
            pr_run = Params(Ra=1e4, eta_law=:expT, deta_T=5.0, comp_B=0.5)
            r1 = run_semquad_simulation(deepcopy(qt_run), pr_run, copy(th_run);
                                        tstop=2e-4, dt0=1e-4, maxsteps=2,
                                        linear=:direct, dg_fields=deepcopy(dg_run),
                                        amr_every=1, amr_indicator=:composite,
                                        amr_weights=(theta=1.0, composition=3.0),
                                        refine_frac=0.4, max_level=3,
                                        checkpoint_path=ckpt, checkpoint_every=1)
            @test length(r1.qt.leaves) > 4
            @test isfile(ckpt)
            # Same amr_weights resumes cleanly
            r2 = run_semquad_simulation(deepcopy(qt_run), pr_run, copy(th_run);
                                        tstop=3e-4, dt0=1e-4, maxsteps=3,
                                        linear=:direct,
                                        amr_every=1, amr_indicator=:composite,
                                        amr_weights=(theta=1.0, composition=3.0),
                                        refine_frac=0.4, max_level=3,
                                        restart_from=ckpt)
            @test r2.steps == 3
            # Mismatched amr_weights is refused by restart guard
            @test_throws ArgumentError run_semquad_simulation(
                deepcopy(qt_run), pr_run, copy(th_run);
                tstop=3e-4, dt0=1e-4, maxsteps=3,
                linear=:direct,
                amr_every=1, amr_indicator=:composite,
                amr_weights=(theta=1.0, composition=1.0),
                refine_frac=0.4, max_level=3,
                restart_from=ckpt)
        end
    end
end
