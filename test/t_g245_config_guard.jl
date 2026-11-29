# G245: runtime schema & behavioural contract for `_run_config` and
# `_restart_guard` (viscoelasticity, per-wall tuples, Params exhaustiveness,
# legacy missing-key tolerance, obsolete-key skipping, and mismatch refusals).
#
# Replaces the historical source-text `occursin(..., restart_guard.jl)` checks
# with direct runtime introspection and live `_restart_guard` calls.

using Test, QuaST

function _g245_run_config(pr::Params, qt::Quadtree;
                          phases::Vector{PhaseTransition}=PhaseTransition[],
                          stokes_scaling::Symbol=:none)
    return QuaST._run_config(pr;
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
        stokes_scaling=stokes_scaling, latent_scheme=:implicit,
        phases=phases, weak_chi0=0.0, geom=CartesianBox(qt))
end

@testset "G245 run_config schema and restart guard behaviour" begin
    qt = Quadtree(2)
    ss = make_semstokes(qt, 2)
    n = ss.su.N

    # ---- 1. Direct runtime `_run_config` recording of viscoelasticity & per-wall fields
    f1 = (x, y) -> 1.0
    f2 = (x, y) -> 2.0
    pr = Params(shear_modulus=1.5e3,
                wall_bc=(:rigid, :free, :free, :open),
                wall_u=(f1, nothing, nothing, nothing),
                wall_un=(nothing, f2, nothing, nothing),
                wall_t=(nothing, nothing, f1, nothing),
                wall_tn=(nothing, nothing, nothing, f2),
                eta_ref=3.5)
    rc = _g245_run_config(pr, qt)
    @test rc["shear_modulus"] == 1.5e3
    @test rc["wall_bc"] == "rigid,free,free,open"
    @test rc["wall_u"] == "custom,none,none,none"
    @test rc["wall_un"] == "none,custom,none,none"
    @test rc["wall_t"] == "none,none,custom,none"
    @test rc["wall_tn"] == "none,none,none,custom"
    @test rc["eta_ref"] == 3.5
    @test rc["physics_revision"] == PHYSICS_REVISION

    # Marker helper & canonical config_value_string contract
    mk(t) = QuaST._wall_value_marker(t)
    @test mk((nothing, nothing, nothing, nothing)) == "none,none,none,none"
    @test mk((nothing, nothing, nothing, f1)) == "none,none,none,custom"
    @test mk((f1, nothing, nothing, nothing)) == "custom,none,none,none"
    @test QuaST.config_value_string(mk((nothing, nothing, nothing, nothing))) ==
          "none,none,none,none"
    @test QuaST.config_value_string(mk((nothing, nothing, nothing, f1))) !=
          QuaST.config_value_string(mk((nothing, nothing, nothing, nothing)))

    # ---- 2. Params schema exhaustiveness against _RESTART_PHYSICS_KEYS & _run_config
    # Every field of `Params` must be recorded in `_RESTART_PHYSICS_KEYS` (and
    # emitted by `_run_config` for the relevant law/card), except `:tosi` which
    # expands into `tosi_*` keys (verified below).  Adding a new `Params` field
    # without wiring it into `_run_config` / `_RESTART_PHYSICS_KEYS` fails here.
    pr_comp = Params(eta_law=:composite, comp_Ad=1.0, comp_As=1.0,
                     comp_Ed=1.0, comp_Es=1.0, eta_T0=0.5)
    pr_tosi = Params(eta_law=:tosi, tosi=TosiLaw())
    rc_comp = _g245_run_config(pr_comp, qt)
    rc_tosi = _g245_run_config(pr_tosi, qt)
    rc_all_keys = union(Set(keys(rc_comp)), Set(keys(rc_tosi)))
    phys_keys = Set(QuaST._RESTART_PHYSICS_KEYS)

    for fname in fieldnames(Params)
        if fname === :tosi
            for tf in fieldnames(TosiLaw)
                k = "tosi_" * string(tf)
                @test k in phys_keys
                @test haskey(rc_tosi, k)
            end
        else
            k = string(fname)
            @test k in phys_keys
            @test k in rc_all_keys
        end
    end

    # ---- 3. Live `_restart_guard` behaviour: legacy missing keys, obsolete
    #         checkpoint keys, and mismatch refusals for every guarded key
    mktempdir() do dir
        th = zeros(Float64, n)
        z = zeros(Float64, n)
        zp = zeros(Float64, ss.sp.N)

        # (3a) Legacy checkpoint omitting newer keys (`shear_modulus`, `wall_bc`,
        #      `wall_u`, `wall_un`, `wall_t`, `wall_tn`, `eta_ref`) is tolerated
        #      even when the live run sets non-default values (this actually
        #      tests the iterating-over-`restart.config` legacy guarantee).
        ck_legacy = joinpath(dir, "legacy_missing.h5")
        cfg_leg = copy(rc)
        for k in ("shear_modulus", "wall_bc", "wall_u", "wall_un",
                  "wall_t", "wall_tn", "eta_ref")
            delete!(cfg_leg, k)
        end
        save_semquad_state(ck_legacy, qt, th, th, z, z, zp;
                           t=0.01, dt=1e-4, dt_prev=1e-4, step=1, p=2,
                           config=cfg_leg)
        g_leg = QuaST._restart_guard(qt, 2, copy(th), rc, ck_legacy)
        @test !g_leg.physics_changed
        @test g_leg.restart.step == 1

        # (3b) Checkpoint carrying an obsolete/removed key not present in live
        #      `run_config` is skipped (`haskey(run_config, k) || continue`).
        ck_obs = joinpath(dir, "obsolete_key.h5")
        cfg_obs = copy(rc)
        cfg_obs["retired_legacy_knob"] = "classic"
        save_semquad_state(ck_obs, qt, th, th, z, z, zp;
                           t=0.01, dt=1e-4, dt_prev=1e-4, step=1, p=2,
                           config=cfg_obs)
        g_obs = QuaST._restart_guard(qt, 2, copy(th), rc, ck_obs)
        @test !g_obs.physics_changed

        # (3c) Mismatch refusal: when a guarded key IS stored in the checkpoint
        #      and differs from the live run, `_restart_guard` refuses loudly
        #      and names that exact key.
        ck_base = joinpath(dir, "base.h5")
        rc_base = _g245_run_config(Params(), qt)
        save_semquad_state(ck_base, qt, th, th, z, z, zp;
                           t=0.01, dt=1e-4, dt_prev=1e-4, step=1, p=2,
                           config=rc_base)
        for (key, pr_diff) in (
            ("shear_modulus", Params(shear_modulus=10.0)),
            ("wall_bc", Params(wall_bc=(:rigid, :free, :free, :free))),
            ("wall_u", Params(bc=:rigid, wall_u=(f1, nothing, nothing, nothing))),
            ("wall_un", Params(wall_un=(f1, nothing, nothing, nothing))),
            ("wall_t", Params(wall_t=(f1, nothing, nothing, nothing))),
            ("wall_tn", Params(wall_bc=(:free, :free, :free, :open),
                               wall_tn=(nothing, nothing, nothing, f1))),
            ("eta_ref", Params(eta_ref=2.0)),
        )
            rc_diff = _g245_run_config(pr_diff, qt)
            err = try
                QuaST._restart_guard(qt, 2, copy(th), rc_diff, ck_base)
                nothing
            catch e
                e
            end
            @test err isa ArgumentError
            msg = err isa ArgumentError ? sprint(showerror, err) : ""
            @test occursin("restart configuration mismatch", msg)
            @test occursin("$key: checkpoint=", msg)
        end
    end
end
