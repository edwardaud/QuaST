# G318: Stage X3 (Campaign V4) -- Transient two-phase Darcy-Stokes magma
# migration inside `run_semquad_simulation`, conservative porosity & equilibrium
# volatile (`X_H2O`) transport, melt heat advection, closed Katz (2003) melting
# feedback, Barcilon & Richter (1986) / Dannberg & Heister (2016) solitary
# porosity wave benchmark, AMR transfer, and HDF5 checkpoint/restart parity.

using Test, QuaST, LinearAlgebra

@testset "G318 Stage X3 transient two-phase Darcy-Stokes, porosity & volatile transport" begin
    # -----------------------------------------------------------------------
    # (a) Parameter validation guards & exact solitary-wave analytical ODE
    # -----------------------------------------------------------------------
    @testset "G318 (a) validation guards & solitary-wave analytical ODE" begin
        @test_throws ArgumentError TwoPhaseModel(mode=:invalid)
        @test_throws ArgumentError TwoPhaseModel(k0=-1.0)
        @test_throws ArgumentError TwoPhaseModel(n_perm=0.5)
        @test_throws ArgumentError TwoPhaseModel(eta_f=0.0)
        @test_throws ArgumentError TwoPhaseModel(eta_s=-1.0)
        @test_throws ArgumentError TwoPhaseModel(phi_max=0.0)
        @test_throws ArgumentError TwoPhaseModel(alpha_melt=-0.1)
        @test_throws ArgumentError TwoPhaseModel(porosity_scheme=:rk4)
        @test_throws ArgumentError TwoPhaseModel(porosity_advection=:upwind)
        @test_throws ArgumentError TwoPhaseModel(volatile_D=0.0)
        @test_throws ArgumentError TwoPhaseModel(substeps=0)
        @test_throws ArgumentError solitary_wave_profile(0.5, 0.0; phi0=0.0, A=2.0, delta_c=0.04, w0=1.0)
        @test_throws ArgumentError solitary_wave_profile(0.5, 0.0; phi0=1e-3, A=1.0, delta_c=0.04, w0=1.0)
        @test_throws ArgumentError solitary_wave_profile(0.5, 0.0; phi0=1e-3, A=2.0, delta_c=0.0, w0=1.0)

        # Exact closed-form Barcilon-Richter (1986) ODE verification to < 1e-9
        A = 2.0; phi0 = 1.0e-3; dc = 0.04; w0 = 1.0; y0 = 0.35
        @test solitary_wave_profile(y0, 0.0; phi0=phi0, A=A, delta_c=dc, w0=w0, y0=y0) == A * phi0
        @test solitary_wave_profile(y0 + 5.0 * 0.05, 0.05; phi0=phi0, A=A, delta_c=dc, w0=w0, y0=y0) == A * phi0
        h_fd = 1.0e-7
        max_ode = 0.0
        for y in range(0.15, 0.55; length=41)
            abs(y - y0) < 1.0e-4 && continue
            f  = solitary_wave_profile(y, 0.0; phi0=phi0, A=A, delta_c=dc, w0=w0, y0=y0) / phi0
            fp = solitary_wave_profile(y + h_fd, 0.0; phi0=phi0, A=A, delta_c=dc, w0=w0, y0=y0) / phi0
            fm = solitary_wave_profile(y - h_fd, 0.0; phi0=phi0, A=A, delta_c=dc, w0=w0, y0=y0) / phi0
            df_dz = ((fp - fm) / (2.0 * h_fd)) * dc
            rhs = (2.0 / (2.0 * A + 1.0)) * (A - f) * (f - 1.0)^2 / (f * f)
            max_ode = max(max_ode, abs(df_dz^2 - rhs))
        end
        @test max_ode < 1.0e-9

        # Driver guards
        qt_g = Quadtree(2; Lx=1.0, cells_x=2, cells_y=2)
        sq_g = make_semquad(qt_g, 2)
        pr_g = Params(; Ra=1e3, H=0.0, eta_law=:const, eta_const=1.0)
        @test_throws ArgumentError run_semquad_simulation(deepcopy(qt_g), pr_g, zeros(sq_g.N);
                                                          tstop=1e-3, dt0=1e-3, maxsteps=1,
                                                          porosity0=zeros(sq_g.N))
        @test_throws ArgumentError run_semquad_simulation(deepcopy(qt_g), pr_g, zeros(sq_g.N);
                                                          tstop=1e-3, dt0=1e-3, maxsteps=1,
                                                          volatile0=zeros(sq_g.N))
        @test_throws ArgumentError run_semquad_simulation(deepcopy(qt_g), pr_g, zeros(sq_g.N);
                                                          tstop=1e-3, dt0=1e-3, maxsteps=1,
                                                          pressure=:discontinuous,
                                                          two_phase=TwoPhaseModel(mode=:coupled,
                                                                                  pc_dirichlet_walls=[:top]))
        @test_throws ArgumentError run_semquad_simulation(deepcopy(qt_g), pr_g, zeros(sq_g.N);
                                                          tstop=1e-3, dt0=1e-3, maxsteps=1,
                                                          pic_mode=:newton,
                                                          two_phase=TwoPhaseModel(mode=:coupled))
        @test_throws ArgumentError run_semquad_simulation(deepcopy(qt_g), pr_g, zeros(sq_g.N);
                                                          tstop=1e-3, dt0=1e-3, maxsteps=1,
                                                          two_phase=TwoPhaseModel(),
                                                          porosity0=zeros(sq_g.N + 1))
    end

    # -----------------------------------------------------------------------
    # (b) Lock-free phi == 0 exact reduction to single-phase driver
    # -----------------------------------------------------------------------
    @testset "G318 (b) lock-free phi == 0 reduction (coupled & split)" begin
        qt = Quadtree(2; Lx=1.0, cells_x=4, cells_y=4)
        sq = make_semquad(qt, 2)
        pr = Params(; Ra=1.0e4, H=0.0, eta_law=:expT, deta_T=10.0, deviatoric=true)
        th0 = [0.1 * sin(pi * y) * cos(pi * x) for (x, y) in sq.coords]

        r_ref = run_semquad_simulation(deepcopy(qt), pr, copy(th0);
                                       tstop=2e-3, dt0=1e-3, maxsteps=2, linear=:direct)
        @test r_ref.porosity === nothing
        @test r_ref.volatile === nothing
        @test r_ref.ux_f === nothing

        tp_c = TwoPhaseModel(; mode=:coupled, k0=50.0, n_perm=3.0, drho_melt=100.0, alpha_melt=20.0)
        r_c0 = run_semquad_simulation(deepcopy(qt), pr, copy(th0);
                                      tstop=2e-3, dt0=1e-3, maxsteps=2, linear=:direct,
                                      two_phase=tp_c, porosity0=zeros(sq.N))
        @test maximum(abs, r_c0.theta .- r_ref.theta) < 1.0e-11
        @test maximum(abs, r_c0.ux .- r_ref.ux) < 1.0e-11
        @test maximum(abs, r_c0.uz .- r_ref.uz) < 1.0e-11
        @test maximum(abs, r_c0.porosity) == 0.0
        @test maximum(abs, r_c0.p_c) == 0.0
        @test r_c0.ux_f == r_c0.ux && r_c0.uz_f == r_c0.uz

        tp_s = TwoPhaseModel(; mode=:split, k0=50.0, n_perm=3.0, drho_melt=100.0, alpha_melt=20.0)
        r_s0 = run_semquad_simulation(deepcopy(qt), pr, copy(th0);
                                      tstop=2e-3, dt0=1e-3, maxsteps=2, linear=:direct,
                                      two_phase=tp_s, porosity0=zeros(sq.N))
        @test maximum(abs, r_s0.theta .- r_ref.theta) < 1.0e-13
        @test maximum(abs, r_s0.ux .- r_ref.ux) < 1.0e-13
        @test maximum(abs, r_s0.porosity) == 0.0
        @test maximum(abs, r_s0.p_c) == 0.0
    end

    # -----------------------------------------------------------------------
    # (c) Barcilon & Richter (1986) / Dannberg & Heister (2016) 1-D Solitary
    #     Porosity Wave (exact speed c = w0 * (2A + 1), amplitude & mass)
    # -----------------------------------------------------------------------
    @testset "G318 (c) Dannberg & Heister (2016) solitary porosity wave" begin
        A = 2.0; phi0 = 1.0e-3; dc = 0.04; y0 = 0.35
        eta_s = 1.0; xi0 = 2.0
        KD0 = (dc * dc) / (xi0 + (4.0 / 3.0) * eta_s)
        k0 = KD0 / (phi0^3)
        drho_melt = 1.0 / (k0 * phi0^2)        # exact w0 = 1.0 -> c_exact = 2A + 1 = 5.0
        c_exact = 2.0 * A + 1.0

        qt = Quadtree(2; Lx=1.0 / 16.0, cells_x=2, cells_y=32, seam=:periodic_x)
        g = CartesianBox(1.0 / 16.0; seam=:periodic_x)
        sq = make_semquad(qt, 2; geom=g)
        phi_init = [solitary_wave_profile(y, 0.0; phi0=phi0, A=A, delta_c=dc, w0=1.0, y0=y0)
                    for (_, y) in sq.coords]
        pr = Params(; Ra=0.0, H=0.0, eta_law=:const, eta_const=eta_s,
                    Twall_top=0.0, Twall_bot=1.0, deviatoric=true, bc=:free)
        tp = TwoPhaseModel(; mode=:coupled, k0=k0, n_perm=3.0, eta_f=1.0, eta_s=eta_s,
                           xi_fun=(x, y, ph) -> xi0, drho_melt=drho_melt,
                           porosity_scheme=:cn, porosity_ev=0.0, porosity_kappa=0.0,
                           porosity_clamp=nothing, porosity_advection=:conservative,
                           melt_heat_advection=false)

        res = run_semquad_simulation(deepcopy(qt), pr, zeros(sq.N);
                                     geom=g, tstop=0.05, dt0=0.0025, maxsteps=20,
                                     two_phase=tp, porosity0=phi_init,
                                     maxpic=6, pic_tol=1.0e-7, pic_relax=1.0,
                                     linear=:direct)
        phi_end = res.porosity
        M = semquad_mass(sq)
        ones_v = ones(sq.N)
        mass0 = dot(ones_v, M * phi_init)
        mass1 = dot(ones_v, M * phi_end)
        # Exact discrete porosity mass conservation to machine precision!
        @test abs(mass1 - mass0) / mass0 < 1.0e-12

        lvs = Set(sq.leaves)
        ys_g = collect(range(0.15, 0.85; length=701))
        ph_g = [QuaST._semquad_eval_at(sq, phi_end, 0.5 / 16.0, ys, lvs) for ys in ys_g]
        ipk = argmax(ph_g)
        y_peak = ys_g[ipk]
        c_meas = (y_peak - y0) / res.t
        l2_err = sqrt(sum((ph_g[k] - solitary_wave_profile(ys_g[k], res.t; phi0=phi0, A=A, delta_c=dc, w0=1.0, y0=y0))^2
                          for k in eachindex(ys_g)) /
                      sum((solitary_wave_profile(ys_g[k], res.t; phi0=phi0, A=A, delta_c=dc, w0=1.0, y0=y0) - phi0)^2
                          for k in eachindex(ys_g)))
        # Wave speed within 4% of c_exact = 5.0, amplitude within 2%, profile L2 < 6%
        @test abs(c_meas - c_exact) / c_exact < 0.04
        @test abs(ph_g[ipk] - A * phi0) / (A * phi0) < 0.02
        @test l2_err < 0.06
        # Small compaction-induced advection of linear Tbar stays tiny (< 1e-3) and Ra=0 decouples flow
        @test maximum(abs, res.theta) < 1.0e-3
    end

    # -----------------------------------------------------------------------
    # (d) Melt buoyancy, viscosity weakening, melt heat advection & split+MG/DGP
    # -----------------------------------------------------------------------
    @testset "G318 (d) melt buoyancy, weakening, heat advection & split mode" begin
        qt = Quadtree(2; Lx=1.0, cells_x=4, cells_y=4)
        sq = make_semquad(qt, 2)
        pr = Params(; Ra=1.0e3, H=0.0, eta_law=:const, eta_const=1.0,
                    Twall_top=0.0, Twall_bot=1.0, deviatoric=true, bc=:free)
        phi_blob = [0.04 * exp(-25.0 * ((x - 0.5)^2 + (y - 0.35)^2)) for (x, y) in sq.coords]
        th0 = [0.1 * sin(pi * y) * cos(pi * x) for (x, y) in sq.coords]

        # Rising buoyant melt advects heat upward when melt_heat_advection = true
        tp_mha = TwoPhaseModel(; mode=:coupled, k0=500.0, n_perm=2.0, eta_f=1.0, eta_s=1.0,
                               drho_melt=500.0, alpha_melt=0.0,
                               porosity_scheme=:cn, melt_heat_advection=true)
        tp_nomha = TwoPhaseModel(; mode=:coupled, k0=500.0, n_perm=2.0, eta_f=1.0, eta_s=1.0,
                                 drho_melt=500.0, alpha_melt=0.0,
                                 porosity_scheme=:cn, melt_heat_advection=false)
        tp_weak = TwoPhaseModel(; mode=:coupled, k0=500.0, n_perm=2.0, eta_f=1.0, eta_s=1.0,
                                drho_melt=500.0, alpha_melt=25.0,
                                porosity_scheme=:cn, melt_heat_advection=true)

        r_mha = run_semquad_simulation(deepcopy(qt), pr, copy(th0);
                                       tstop=4e-3, dt0=1e-3, maxsteps=4,
                                       two_phase=tp_mha, porosity0=copy(phi_blob), linear=:direct)
        r_nomha = run_semquad_simulation(deepcopy(qt), pr, copy(th0);
                                         tstop=4e-3, dt0=1e-3, maxsteps=4,
                                         two_phase=tp_nomha, porosity0=copy(phi_blob), linear=:direct)
        r_weak = run_semquad_simulation(deepcopy(qt), pr, copy(th0);
                                        tstop=4e-3, dt0=1e-3, maxsteps=4,
                                        two_phase=tp_weak, porosity0=copy(phi_blob), linear=:direct)

        # Upward melt segregation faster than solid matrix
        @test maximum(r_mha.uz_f) > maximum(r_mha.uz) + 1.0
        # Melt heat advection carries hot deeper rock upward -> higher mean temperature
        @test sum(r_mha.theta) > sum(r_nomha.theta) + 1.0e-4
        # Melt viscosity weakening increases solid convective vigor
        @test r_weak.history[end][5] > r_mha.history[end][5]

        # Operator-split mode works with discontinuous pressure (:discontinuous)!
        tp_sp = TwoPhaseModel(; mode=:split, k0=500.0, n_perm=2.0, drho_melt=500.0)
        r_sp_dgp = run_semquad_simulation(deepcopy(qt), pr, copy(th0);
                                          tstop=2e-3, dt0=1e-3, maxsteps=2,
                                          pressure=:discontinuous, two_phase=tp_sp,
                                          porosity0=copy(phi_blob), linear=:direct)
        @test all(isfinite, r_sp_dgp.porosity) && all(isfinite, r_sp_dgp.uz_f)
        @test maximum(r_sp_dgp.uz_f) > maximum(r_sp_dgp.uz)
    end

    # -----------------------------------------------------------------------
    # (e) Equilibrium volatile (X_H2O) partitioning & mass conservation
    # -----------------------------------------------------------------------
    @testset "G318 (e) equilibrium volatile transport across D regimes" begin
        qt = Quadtree(2; Lx=1.0, cells_x=4, cells_y=4)
        sq = make_semquad(qt, 2)
        M = semquad_mass(sq)
        ones_v = ones(sq.N)
        ys = [c[2] for c in sq.coords]
        X0 = [0.2 * exp(-30.0 * ((x - 0.5)^2 + (y - 0.3)^2)) for (x, y) in sq.coords]
        phi_unif = fill(0.05, sq.N)
        ux_s = zeros(sq.N)
        uz_s = fill(0.0, sq.N)
        ux_f = zeros(sq.N)
        uz_f = [10.0 * sin(pi * y) for (_, y) in sq.coords] # zero normal flux at y=0,1

        # 1. Dry limit (phi == 0): reduces exactly to solid velocity (no 0/0 NaN)
        X_dry = solve_semquad_volatile_step(sq, qt, X0, X0, zeros(sq.N),
                                            ux_s, uz_s, ux_f, uz_f,
                                            0.005, 0.005, true;
                                            D_part=0.01, scheme=:cn, ev=0.0,
                                            advection=:conservative, clamp_bounds=nothing)
        @test all(isfinite, X_dry)
        @test maximum(abs, X_dry .- X0) < 1.0e-13

        # 2. Incompatible volatile (D = 0.01) rises MUCH faster than unit D = 1.0
        X_inc = copy(X0); Xp_inc = copy(X0)
        X_uni = copy(X0); Xp_uni = copy(X0)
        for step in 1:6
            Xn_i = solve_semquad_volatile_step(sq, qt, X_inc, Xp_inc, phi_unif,
                                               ux_s, uz_s, ux_f, uz_f,
                                               0.005, 0.005, step == 1;
                                               D_part=0.01, scheme=:cn, ev=0.1,
                                               advection=:conservative, clamp_bounds=nothing)
            Xp_inc = X_inc; X_inc = Xn_i
            Xn_u = solve_semquad_volatile_step(sq, qt, X_uni, Xp_uni, phi_unif,
                                               ux_s, uz_s, ux_f, uz_f,
                                               0.005, 0.005, step == 1;
                                               D_part=1.0, scheme=:cn, ev=0.1,
                                               advection=:conservative, clamp_bounds=nothing)
            Xp_uni = X_uni; X_uni = Xn_u
        end
        m0 = dot(ones_v, M * X0)
        m_inc = dot(ones_v, M * X_inc)
        m_uni = dot(ones_v, M * X_uni)
        @test abs(m_inc - m0) / m0 < 1.0e-12
        @test abs(m_uni - m0) / m0 < 1.0e-12
        yc0   = dot(ys, M * X0) / m0
        yc_u  = dot(ys, M * X_uni) / m_uni
        yc_i  = dot(ys, M * X_inc) / m_inc
        @test yc_i > yc_u + 0.08
        @test yc_u > yc0 + 0.005
    end

    # -----------------------------------------------------------------------
    # (f) Closed Eulerian Katz (2003) melting + TwoPhaseModel + volatile loop
    # -----------------------------------------------------------------------
    @testset "G318 (f) closed Katz melting + TwoPhaseModel + hydrous volatile loop" begin
        qt = Quadtree(2; Lx=1.0, cells_x=4, cells_y=4)
        sq = make_semquad(qt, 2)
        sc = MantleScales(D=300.0e3, rho0=3300.0, g=9.81, alpha=3e-5, dT=1500.0,
                          T_surf=273.0, cp=1250.0, kappa=1e-6, eta0=1e21)
        pr = Params(; Ra=1.0e4, H=0.0, eta_law=:const, eta_const=1.0,
                    Twall_top=0.0, Twall_bot=1.0, deviatoric=true, bc=:free)
        # Warm upper-mantle plume crossing Katz solidus
        th0 = [0.65 * sin(pi * y) * exp(-12.0 * (x - 0.5)^2) for (x, y) in sq.coords]
        km_lat = KatzMeltingModel(phi_max=0.2, L_melt=6.0e5, alpha_melt=0.0)
        km_nolat = KatzMeltingModel(phi_max=0.2, L_melt=0.0, alpha_melt=0.0)
        tp_m = TwoPhaseModel(; mode=:coupled, k0=200.0, n_perm=3.0, drho_melt=200.0,
                             volatile_D=0.01)

        r_dry = run_semquad_simulation(deepcopy(qt), pr, copy(th0);
                                       tstop=2e-3, dt0=1e-3, maxsteps=2, linear=:direct,
                                       two_phase=tp_m, porosity0=zeros(sq.N),
                                       volatile0=zeros(sq.N),
                                       melting_model=km_lat, melting_scales=sc)
        r_nolat = run_semquad_simulation(deepcopy(qt), pr, copy(th0);
                                         tstop=2e-3, dt0=1e-3, maxsteps=2, linear=:direct,
                                         two_phase=tp_m, porosity0=zeros(sq.N),
                                         volatile0=zeros(sq.N),
                                         melting_model=km_nolat, melting_scales=sc)
        r_wet = run_semquad_simulation(deepcopy(qt), pr, copy(th0);
                                       tstop=2e-3, dt0=1e-3, maxsteps=2, linear=:direct,
                                       two_phase=tp_m, porosity0=zeros(sq.N),
                                       volatile0=fill(0.15, sq.N),
                                       melting_model=km_lat, melting_scales=sc)
        # Katz melting generates porosity inside the warm plume, latent heat cools,
        # and hydrous volatile0 lowers solidus to generate MORE melt than dry!
        @test maximum(r_dry.porosity) > 0.01
        @test sum(r_dry.theta) < sum(r_nolat.theta)
        @test maximum(r_wet.porosity) > maximum(r_dry.porosity) + 0.005
    end

    # -----------------------------------------------------------------------
    # (g) 2:1 AMR transfer + HDF5 checkpoint / restart parity
    # -----------------------------------------------------------------------
    @testset "G318 (g) AMR transfer & HDF5 checkpoint/restart parity" begin
        qt = Quadtree(3; Lx=1.0, cells_x=4, cells_y=4)
        sq = make_semquad(qt, 2)
        pr = Params(; Ra=1.0e3, H=0.0, eta_law=:const, eta_const=1.0,
                    Twall_top=0.0, Twall_bot=1.0, deviatoric=true, bc=:free)
        th0 = [0.2 * sin(pi * y) * cos(pi * x) for (x, y) in sq.coords]
        phi0_v = [0.03 * exp(-20.0 * ((x - 0.5)^2 + (y - 0.4)^2)) for (x, y) in sq.coords]
        vol0_v = [0.10 * exp(-20.0 * ((x - 0.5)^2 + (y - 0.4)^2)) for (x, y) in sq.coords]
        tp = TwoPhaseModel(; mode=:coupled, k0=200.0, n_perm=2.0, drho_melt=200.0, volatile_D=0.02)

        # AMR transfer smoke + bounds preservation
        r_amr = run_semquad_simulation(deepcopy(qt), pr, copy(th0);
                                       tstop=2e-3, dt0=1e-3, maxsteps=2,
                                       amr_every=1, refine_frac=0.25, max_level=3,
                                       two_phase=tp, porosity0=copy(phi0_v),
                                       volatile0=copy(vol0_v), linear=:direct)
        @test length(r_amr.qt.leaves) > length(qt.leaves)
        @test length(r_amr.porosity) == r_amr.ss.su.N
        @test length(r_amr.volatile) == r_amr.ss.su.N
        @test all(isfinite, r_amr.porosity) && minimum(r_amr.porosity) >= 0.0
        @test all(isfinite, r_amr.volatile) && minimum(r_amr.volatile) >= 0.0

        # HDF5 checkpoint / restart exact parity (4 steps uninterrupted vs 2 + 2)
        r_full = run_semquad_simulation(deepcopy(qt), pr, copy(th0);
                                        tstop=4e-3, dt0=1e-3, maxsteps=4,
                                        two_phase=tp, porosity0=copy(phi0_v),
                                        volatile0=copy(vol0_v), linear=:direct)
        ck = tempname() * ".h5"
        try
            r_half = run_semquad_simulation(deepcopy(qt), pr, copy(th0);
                                            tstop=2e-3, dt0=1e-3, maxsteps=2,
                                            two_phase=tp, porosity0=copy(phi0_v),
                                            volatile0=copy(vol0_v), linear=:direct,
                                            checkpoint_path=ck)
            ck_st = load_semquad_state(ck)
            @test ck_st.porosity == r_half.porosity
            @test ck_st.volatile == r_half.volatile

            r_res = run_semquad_simulation(deepcopy(qt), pr, copy(th0);
                                           tstop=4e-3, dt0=1e-3, maxsteps=4,
                                           two_phase=tp, porosity0=copy(phi0_v),
                                           volatile0=copy(vol0_v), linear=:direct,
                                           restart_from=ck)
            @test maximum(abs, r_res.theta .- r_full.theta) < 1.0e-12
            @test maximum(abs, r_res.porosity .- r_full.porosity) < 1.0e-12
            @test maximum(abs, r_res.volatile .- r_full.volatile) < 1.0e-12
            @test maximum(abs, r_res.uz_f .- r_full.uz_f) < 1.0e-12

            # Changing two_phase physics on restart must be refused by default
            tp_diff = TwoPhaseModel(; mode=:coupled, k0=400.0, n_perm=2.0, drho_melt=200.0, volatile_D=0.02)
            @test_throws ArgumentError run_semquad_simulation(
                deepcopy(qt), pr, copy(th0);
                tstop=4e-3, dt0=1e-3, maxsteps=4,
                two_phase=tp_diff, porosity0=copy(phi0_v),
                volatile0=copy(vol0_v), linear=:direct,
                restart_from=ck)
        finally
            isfile(ck) && rm(ck)
        end
    end
end
