# G252: the physics revision -- a *behaviour* version of the physics, not a
# parameter value.
#
# `run_config` records the values of a run's parameters, so the restart guard
# can refuse a restart that changes one of them.  It cannot see a change of what
# those values *mean*: `958af5e` projected the Maxwell stress update onto the
# deviatoric strain rate and `8c27a02` added the co-rotational term, and neither
# touched a single parameter value.  A checkpoint written before them with
# `shear_modulus > 0` carries a stress history produced by the older update;
# resuming it silently would continue that history under different physics.
#
# `PHYSICS_REVISION` (`src/physics/revision.jl`, with structured metadata in
# `PHYSICS_REVISION_LOG`) is the single source of truth.  This gate pins:
#
#   (a) the revision constant, its structured dated log (`PHYSICS_REVISION_LOG`,
#       covering every revision 1:PHYSICS_REVISION with commits 958af5e and
#       8c27a02), and live recording of `physics_revision` by `_run_config`;
#   (a2) the **Revision-2 behavioural golden contract**: direct runtime
#       verification of the four Maxwell components (`_advance_maxwell_stress!`
#       on a non-divergence-free nonzero-spin field with explicit mutation checks
#       killing Revision-1 raw/non-corotational update, `tr/3 -> tr/2` trace
#       projection errors, and flipped co-rotation sign; `maxwell_force_stress`;
#       and `_ve_soften_eta_factory`) — catching real physics changes across any
#       source file without breaking on benign comments or docstrings;
#   (b) a fresh checkpoint carries `physics_revision = PHYSICS_REVISION`, and a
#       restart within the same revision is bit-identical to the uninterrupted
#       run (theta/ux/uz/pv/history *and* the Maxwell stress history);
#   (c) a checkpoint whose stored revision is edited to another value is
#       refused, and the message names both revisions and says the physics
#       changed between them.  Non-vacuity control: the *same edited file* with
#       the revision restored resumes successfully and bit-identically, so the
#       refusal comes from the revision and not from a corrupted file.  A
#       non-numeric revision is refused too, with the raw value in the message;
#   (d) a checkpoint with the key deleted (the format of every file written
#       before the marker existed) is *resumed with a warning*: a value cannot
#       be refused when it is absent, the affected state (a Maxwell stress
#       history) is named in the warning, and the resumed trajectory is still
#       bit-identical to the uninterrupted one -- for a file that carries a
#       stress history and for one that does not (G = 0), whose warning says it
#       is unaffected.
using Test, QuaST, Logging, Printf

@testset "G252 physics revision" begin
    # ---- (a) the single source of truth & live _run_config -----------------
    @test PHYSICS_REVISION isa Integer
    @test PHYSICS_REVISION >= 2       # revision 1 is the pre-958af5e state
    log_entries = QuaST.PHYSICS_REVISION_LOG
    @test [e.revision for e in log_entries] == collect(1:Int(PHYSICS_REVISION))
    for e in log_entries
        @test occursin(r"^\d{4}-\d{2}-\d{2}$", e.date)
        @test !isempty(e.commits)
        @test !isempty(strip(e.summary))
    end
    rev2 = log_entries[2]
    @test "958af5e" in rev2.commits && "8c27a02" in rev2.commits
    @test rev2.date == "2026-11-21"

    # Live `_run_config` contract: `physics_revision` is recorded with the
    # active constant (no source-text regex).
    qt_rc = Quadtree(2)
    rc_live = QuaST._run_config(Params(shear_modulus=1.0e3);
        amr_every=0, refine_frac=0.2, coarsen_frac=0.05, amr_passes=1,
        max_leaves=100, max_level=2, wall_min_level=0, wall_strip=0.1,
        symmetry=:none, transfer_mode=:nodal, amr_hysteresis=1,
        amr_coarsen_gate=true, amr_cap_aware=false, amr_indicator=:theta,
        hotspot_weight=0.0, hotspot_frac=0.5, hotspot_min_level=0,
        hotspot_mode=:theta, hotspot_zmin=0.0, zero_side_eta=false,
        side_strip=0.05, top_wall_level=0, top_wall_frac=0.5,
        advection=:skew, ev=0.0, ev_cmax=0.052, ev_alpha=2, maxpic=1,
        pic_tol=1.0e-6, pic_relax=1.0, pic_mode=:picard, pic_reject=false,
        cfl=0.0, dtmax=1.0e-4, dtmin=1.0e-30, mass_form=:boussinesq,
        stokes_scaling=:none, latent_scheme=:implicit,
        phases=PhaseTransition[], weak_chi0=0.0, geom=CartesianBox(qt_rc))
    @test rc_live["physics_revision"] == PHYSICS_REVISION

    # ---- (a2) Revision-2 behavioural golden contract (mutation-verified) ---
    # Pin the exact Revision-2 equations at runtime on a non-divergence-free,
    # nonzero-spin field so both Revision-2 changes (3-D deviatoric projection
    # `ehat = eps - (tr/3) I` and Jaumann co-rotation `dt (W tau - tau W)`) are
    # load-bearing and any regression in any Maxwell source file fails loudly.
    qt_m = Quadtree(2)
    for _ in 1:2, lf in collect(qt_m.leaves)
        refine!(qt_m, lf)
    end
    balance!(qt_m)
    ss_m = make_semstokes(qt_m, 2)
    sq_m = ss_m.su
    # Smooth field with BOTH nonzero divergence (du_x/dx + du_z/dz != 0) AND
    # nonzero vorticity/spin (W = 0.5*(du_x/dz - du_z/dx) != 0).
    ux_m = [0.7 * x^2 + 1.3 * y - 0.4 * x * y for (x, y) in sq_m.coords]
    uz_m = [0.5 * y^2 - 0.9 * x + 0.6 * x * y for (x, y) in sq_m.coords]
    eta_m = [1.0 + 0.8 * x + 0.5 * y for (x, y) in sq_m.coords]
    txx0 = [0.4 * cospi(x) + 0.2 * y for (x, y) in sq_m.coords]
    tyy0 = [-0.3 * sinpi(y) + 0.1 * x for (x, y) in sq_m.coords]
    txy0 = [0.25 * (x - y) + 0.15 for (x, y) in sq_m.coords]
    dt_m = 2.5e-2
    G_m = 40.0

    # Expected Revision-2 result from the defining formulas
    ec_m = QuaST.semquad_strain_rate_components(sq_m, ux_m, uz_m)
    W_m = semquad_spin_component(sq_m, ux_m, uz_m)
    # Non-vacuity of the fixture: nonzero trace AND nonzero spin
    tr_m = ec_m.exx .+ ec_m.ezz
    @test maximum(abs, tr_m) > 1.0
    @test maximum(abs, W_m) > 0.5

    # Independent closed-form Revision-2 equations (does NOT call library
    # `maxwell_stress_corotate` or `maxwell_stress_step`, so a defect inside
    # either kernel is caught rather than cancelling tautologically):
    #   R(tau) = tau + dt * (W tau - tau W)
    #   ehat   = eps - (tr(eps)/3) I
    #   tau'   = (R(tau) + 2 G dt ehat) / (1 + G dt / eta)
    ref_xx = similar(txx0); ref_yy = similar(tyy0); ref_xy = similar(txy0)
    mut_r1_xx = similar(txx0); mut_r1_yy = similar(tyy0); mut_r1_xy = similar(txy0)
    mut_tr2_xx = similar(txx0); mut_tr2_yy = similar(tyy0)
    mut_flipW_xx = similar(txx0); mut_flipW_yy = similar(tyy0); mut_flipW_xy = similar(txy0)
    for g in eachindex(eta_m)
        exx = ec_m.exx[g]; ezz = ec_m.ezz[g]; exz = ec_m.exz[g]
        tr = exx + ezz
        w = W_m[g]
        denom = 1.0 + G_m * dt_m / eta_m[g]
        # Exact matrix commutator W*T - T*W with W = [0 w; -w 0]
        Tmat = [txx0[g] txy0[g]; txy0[g] tyy0[g]]
        Wmat = [0.0 w; -w 0.0]
        Rmat = Tmat .+ dt_m .* (Wmat * Tmat .- Tmat * Wmat)
        ref_xx[g] = (Rmat[1, 1] + 2.0 * G_m * dt_m * (exx - tr / 3.0)) / denom
        ref_yy[g] = (Rmat[2, 2] + 2.0 * G_m * dt_m * (ezz - tr / 3.0)) / denom
        ref_xy[g] = (Rmat[1, 2] + 2.0 * G_m * dt_m * exz) / denom
        # Mutant 1: Revision-1 update (raw strain rate, no co-rotation)
        mut_r1_xx[g] = (txx0[g] + 2.0 * G_m * dt_m * exx) / denom
        mut_r1_yy[g] = (tyy0[g] + 2.0 * G_m * dt_m * ezz) / denom
        mut_r1_xy[g] = (txy0[g] + 2.0 * G_m * dt_m * exz) / denom
        # Mutant 2: 2-D trace projection (`tr / 2.0` instead of 3-D `tr / 3.0`)
        mut_tr2_xx[g] = (Rmat[1, 1] + 2.0 * G_m * dt_m * (exx - tr / 2.0)) / denom
        mut_tr2_yy[g] = (Rmat[2, 2] + 2.0 * G_m * dt_m * (ezz - tr / 2.0)) / denom
        # Mutant 3: flipped co-rotation sign (`-W`)
        Fmat = Tmat .- dt_m .* (Wmat * Tmat .- Tmat * Wmat)
        mut_flipW_xx[g] = (Fmat[1, 1] + 2.0 * G_m * dt_m * (exx - tr / 3.0)) / denom
        mut_flipW_yy[g] = (Fmat[2, 2] + 2.0 * G_m * dt_m * (ezz - tr / 3.0)) / denom
        mut_flipW_xy[g] = (Fmat[1, 2] + 2.0 * G_m * dt_m * exz) / denom
    end

    txx_got = copy(txx0); tyy_got = copy(tyy0); txy_got = copy(txy0)
    QuaST._advance_maxwell_stress!(txx_got, tyy_got, txy_got, sq_m, ux_m, uz_m,
                                   dt_m, eta_m, G_m)
    @test txx_got ≈ ref_xx rtol = 1.0e-14
    @test tyy_got ≈ ref_yy rtol = 1.0e-14
    @test txy_got ≈ ref_xy rtol = 1.0e-14
    # Mutation discrimination: all three wrong physics variants diverge sharply
    @test maximum(abs, txx_got .- mut_r1_xx) > 1.0e-1
    @test maximum(abs, txy_got .- mut_r1_xy) > 1.0e-2
    @test maximum(abs, txx_got .- mut_tr2_xx) > 1.0e-1
    @test maximum(abs, tyy_got .- mut_tr2_yy) > 1.0e-1
    @test maximum(abs, txx_got .- mut_flipW_xx) > 1.0e-2
    @test maximum(abs, txy_got .- mut_flipW_xy) > 1.0e-2

    # Lagged elastic force contract (`a = eta/(eta + G dt)`, no co-rotation)
    fx, fy, fxy = maxwell_force_stress(txx0, tyy0, txy0, eta_m, dt_m, G_m)
    a_exp = [e / (e + G_m * dt_m) for e in eta_m]
    @test fx ≈ a_exp .* txx0 rtol = 1.0e-14
    @test fy ≈ a_exp .* tyy0 rtol = 1.0e-14
    @test fxy ≈ a_exp .* txy0 rtol = 1.0e-14

    # Newton effective-viscosity softening contract (`eta_eff = 1/(1/eta + 1/(G dt))`
    # and chain rule `(eta_eff/eta)^2`)
    raw_mk = ((x, y) -> 2.0 + x, (x, y) -> -3.0, (x, y, ed) -> 0.5 * ed)
    soft_mk = QuaST._ve_soften_eta_factory(raw_mk, G_m, dt_m)
    e0 = raw_mk[1](0.3, 0.7)
    ee_exp = 1.0 / (1.0 / e0 + 1.0 / (G_m * dt_m))
    @test soft_mk[1](0.3, 0.7) ≈ ee_exp rtol = 1.0e-14
    @test soft_mk[2](0.3, 0.7) ≈ (ee_exp / e0)^2 * (-3.0) rtol = 1.0e-14
    @test soft_mk[3](0.3, 0.7, 4.0) ≈ (ee_exp / e0)^2 * 2.0 rtol = 1.0e-14
    @test QuaST._ve_soften_eta_factory(raw_mk, 0.0, dt_m) === raw_mk
    @printf("G252 (a2): Revision-%d behavioural golden contract verified (3/3 physics mutants discriminated)\n",
            PHYSICS_REVISION)

    # A tree that is not one leaf (HANDOVER section 8); 16 leaves.
    function g252_tree(nref::Int=2)
        qt = Quadtree(2)
        for _ in 1:nref, lf in collect(qt.leaves)
            refine!(qt, lf)
        end
        balance!(qt)
        return qt
    end
    function g252_ic(ss)
        th = [0.05 * sinpi(y) * cospi(2.0 * x) for (x, y) in ss.su.coords]
        for (i, (x, y)) in enumerate(ss.su.coords)
            (y <= 1.0e-12 || y >= 1.0 - 1.0e-12) && (th[i] = 0.0)
        end
        return th
    end
    # `deta_T = 1` makes :expT exactly eta = 1, so the material viscosity the
    # stress update samples is the known constant 1 (the card of G246/G251).
    g252_pr(; G) = Params(; Ra=1.0e4, H=0.0, eta_law=:expT, deta_T=1.0,
                          shear_modulus=G)
    function g252_run(pr; nsteps::Int, kw...)
        qt = g252_tree()
        ss = make_semstokes(qt, 2)
        th0 = g252_ic(ss)
        run_semquad_simulation(qt, pr, th0; p=2, maxsteps=nsteps, tstop=1.0,
                               dt0=1.0e-4, dtmax=1.0e-4, dtmin=1.0e-30,
                               cfl=0.0, linear=:direct, ev=0.0, maxpic=1, kw...)
    end
    # Write a copy of a checkpoint with its stored config edited.  The state is
    # passed through verbatim, so the copy differs from the original only in the
    # config keys the caller changes: this is what lets the edited file be a
    # valid checkpoint for the non-vacuity control.
    function g252_revise(src::String, dst::String, edit::Function)
        s = load_semquad_state(src)
        cfg = copy(s.config)
        edit(cfg)
        save_semquad_state(dst, s.qt, s.theta, s.theta_prev, s.ux, s.uz, s.pv;
                           t=s.t, dt=s.dt, dt_prev=s.dt_prev, step=s.step,
                           p=s.p, config=cfg, ev=s.ev, weak=s.weak,
                           weak_prev=s.weak_prev, txx=s.txx, tyy=s.tyy,
                           txy=s.txy, cooldown=s.cooldown,
                           velocity_stale=s.velocity_stale)
        return dst
    end
    # Bit-identical comparison of everything a resume must reproduce.  History
    # is compared separately because a restarted run returns only its own rows.
    function g252_fields_equal(a, b)
        return a.theta == b.theta && a.ux == b.ux && a.uz == b.uz &&
               a.pv == b.pv && a.t == b.t && a.steps == b.steps &&
               a.txx == b.txx && a.tyy == b.tyy && a.txy == b.txy
    end

    mktempdir() do dir
        # ---- (b) a fresh checkpoint, same-revision restart ----------------
        prG = g252_pr(G=1.0e3)
        ck = joinpath(dir, "g252_rev2.h5")
        ra = g252_run(prG; nsteps=3, checkpoint_path=ck, checkpoint_every=3)
        @test ra.steps == 3
        ld = load_semquad_state(ck)
        @test haskey(ld.config, "physics_revision")
        @test ld.config["physics_revision"] == string(Float64(PHYSICS_REVISION))
        # the file carries the stress history this revision produced, so the
        # key-less warning below has something to talk about
        @test ld.txx !== nothing && ld.tyy !== nothing && ld.txy !== nothing
        @test maximum(abs, ld.txx) > 0.0

        # `rc` is the uninterrupted trajectory; `rb` resumes from step 3 at the
        # same physics revision.  Everything must be bitwise equal.
        rc = g252_run(prG; nsteps=6)
        rb = g252_run(prG; nsteps=6, restart_from=ck)
        @test g252_fields_equal(rb, rc)
        @test length(rb.history) == 3 && rb.history == rc.history[4:6]
        @test Set(rb.qt.leaves) == Set(rc.qt.leaves)

        # ---- (c) an edited revision is refused ---------------------------
        ck_v1 = joinpath(dir, "g252_rev1.h5")
        g252_revise(ck, ck_v1, cfg -> (cfg["physics_revision"] = "1.0"))
        @test load_semquad_state(ck_v1).config["physics_revision"] == "1.0"
        @test load_semquad_state(ck_v1).theta == ld.theta   # state untouched
        err = try
            g252_run(prG; nsteps=6, restart_from=ck_v1)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        msg = err === nothing ? "" : sprint(showerror, err)
        @test occursin("physics revision 1", msg)
        @test occursin("physics revision $(PHYSICS_REVISION)", msg)
        @test occursin("the physics changed between", msg)
        @test occursin("Refusing the restart", msg)
        @printf("G252 mismatch message:\n%s\n", msg)

        # the non-vacuity control: restore the revision on the *same* file and
        # it resumes exactly like the original, so the refusal above was the
        # revision and not a malformed file
        ck_v1_fixed = joinpath(dir, "g252_rev1_fixed.h5")
        g252_revise(ck_v1, ck_v1_fixed,
                    cfg -> (cfg["physics_revision"] =
                                string(Float64(PHYSICS_REVISION))))
        rfix = g252_run(prG; nsteps=6, restart_from=ck_v1_fixed)
        @test g252_fields_equal(rfix, rc)
        @test rfix.history == rc.history[4:6]

        # a revision that is not a number is refused too, naming the raw value
        ck_bad = joinpath(dir, "g252_rev_unknowable.h5")
        g252_revise(ck, ck_bad, cfg -> (cfg["physics_revision"] = "two"))
        err2 = try
            g252_run(prG; nsteps=6, restart_from=ck_bad)
            nothing
        catch e
            e
        end
        @test err2 isa ArgumentError
        msg2 = err2 === nothing ? "" : sprint(showerror, err2)
        @test occursin("two", msg2) && occursin("revision $(PHYSICS_REVISION)",
                                                msg2)

        # ---- (d) a key-less checkpoint: warn, then resume identically ----
        ck_old = joinpath(dir, "g252_nokey.h5")
        g252_revise(ck, ck_old, cfg -> delete!(cfg, "physics_revision"))
        @test !haskey(load_semquad_state(ck_old).config, "physics_revision")
        @test load_semquad_state(ck_old).txx !== nothing   # stress history kept
        logs, rw = Test.collect_test_logs(min_level=Logging.Warn) do
            g252_run(prG; nsteps=6, restart_from=ck_old)
        end
        warns = [l for l in logs if l.level == Logging.Warn &&
                                    occursin("predates physics revision", l.message)]
        @test length(warns) == 1
        warn_txt = isempty(warns) ? "" : warns[1].message
        @test occursin("carries a Maxwell stress history", warn_txt)
        @test occursin("no `physics_revision` key", warn_txt)
        @printf("G252 key-less (G > 0) warning:\n%s\n", warn_txt)
        # the warning is the only effect: the resumed trajectory is bitwise the
        # uninterrupted one
        @test g252_fields_equal(rw, rc)
        @test rw.history == rc.history[4:6]

        # ---- (e) G = 0: no stress history, the warning says so ----------
        pr0 = g252_pr(G=0.0)
        ck0 = joinpath(dir, "g252_g0.h5")
        g252_run(pr0; nsteps=1, checkpoint_path=ck0, checkpoint_every=1)
        ld0 = load_semquad_state(ck0)
        @test haskey(ld0.config, "physics_revision")
        @test ld0.txx === nothing && ld0.tyy === nothing && ld0.txy === nothing
        ck0_old = joinpath(dir, "g252_g0_nokey.h5")
        g252_revise(ck0, ck0_old, cfg -> delete!(cfg, "physics_revision"))
        logs0, r0 = Test.collect_test_logs(min_level=Logging.Warn) do
            g252_run(pr0; nsteps=1, restart_from=ck0_old)
        end
        warns0 = [l for l in logs0 if l.level == Logging.Warn &&
                                      occursin("predates physics revision", l.message)]
        @test length(warns0) == 1
        warn0_txt = isempty(warns0) ? "" : warns0[1].message
        @test occursin("carries no Maxwell stress history", warn0_txt)
        @printf("G252 key-less (G = 0) warning:\n%s\n", warn0_txt)
        # a G = 0 resume with `maxsteps` equal to the stored step runs no step
        # but must return the loaded state (the warning path does not alter it)
        @test r0.steps == 1 && r0.theta == ld0.theta
    end
end
