"""
    _restart_guard(qt, p, theta0, run_config, restart_from;
                   restart_physics::Symbol = :refuse)

Apply the `restart_from` checkpoint to a run that is about to start.  With an
empty `restart_from` this is a no-op and `restart === nothing`.  Otherwise it
loads the file and validates it before any space is built: the stored physics
revision must equal `PHYSICS_REVISION` (a file without the key is resumed with
a warning that names the stress history it carries), the stored `run_config`
must match the live one key by key (`stokes_scaling` absent means `none`), and
the loaded `theta` must be finite.  Returns `(restart, qt, p, theta0,
physics_changed)` -- the loaded checkpoint, the mesh, polynomial degree and
perturbation to resume from, and whether the physics parameters differed, or
the arguments unchanged when there is no restart.

`restart_physics` is the protocol for a checkpoint written with *other physics
parameter values* (`_RESTART_PHYSICS_KEYS`): `:refuse` (the default) raises an
`ArgumentError` that lists every differing key with its checkpoint and current
value and names the `:allow` opt-in; `:allow` warns once with the same list and
reports `physics_changed = true`, so the driver can reset the first resumed
time step.  Numerics/trajectory settings, the geometry and the physics revision
are refused in either mode -- they are not values an intentional physics
continuation may override.
"""
function _restart_guard(qt::Quadtree, p::Int, theta0::Vector{Float64},
                        run_config::AbstractDict, restart_from::String;
                        restart_physics::Symbol = :refuse)
    restart_physics in (:refuse, :allow) ||
        throw(ArgumentError("restart_physics must be :refuse or :allow (got " *
                            ":$restart_physics): :refuse (the default) stops a " *
                            "restart whose physics differs from the checkpoint, " *
                            ":allow continues it deliberately with one warning " *
                            "and a reset first time step."))
    # Optional exact restart: replace the mesh, p and initial state with the
    # checkpoint contents before any space is built.  tstop/maxsteps remain
    # absolute, so they must be larger than the values stored in the file.
    physics_mism = String[]
    restart = isempty(restart_from) ? nothing : load_semquad_state(restart_from)
    if restart !== nothing
        # ------------------------------------------------------------------
        # Physics revision.  `run_config` compares *values*, and the two commits
        # that made the Maxwell stress update deviatoric (958af5e) and
        # co-rotational (8c27a02) changed the behaviour of unchanged parameter
        # values: a checkpoint from before them carries a stress history
        # produced by a different update.  `PHYSICS_REVISION`
        # (`src/physics/revision.jl`, which holds the dated changelog) is the
        # marker for such changes, so a stored revision that differs from it
        # refuses the restart.  This check is deliberately independent of
        # `shear_modulus`: the revision is a property of the *physics code*, not
        # of one switch, and a state written by another revision is not a state
        # this one is known to continue.
        stored_rev = get(restart.config, "physics_revision", nothing)
        if stored_rev === nothing
            # Every checkpoint written before this key existed lands here.  A
            # refusal would invalidate all of them, including the files whose
            # physics cannot be affected (`shear_modulus = 0` carries no stress
            # history at all, and neither does a file without the stress
            # datasets), and there is nothing to migrate against: the HDF5 state
            # has no marker for "already checked under this revision".  So warn
            # -- naming whether *this* file carries a stress history, which is
            # the state the revision change affects -- and resume.  The warning
            # is what makes the continuation non-silent; G252 pins its text,
            # that the resumed trajectory is bit-identical to the
            # uninterrupted one, and the refusal below.
            # "Carries a stress history" would be wrong for a malformed file
            # that has only one or two of the datasets: that is not a history a
            # run can continue, it is a partial state the stress init below
            # refuses (when this run is viscoelastic at all).  Say which case
            # the file is in, so the warning and the real error agree.  With
            # `shear_modulus = 0` nothing reads the datasets, so a partial file
            # is merely ignored -- the wording stays conditional.
            has_all = restart.txx !== nothing && restart.tyy !== nothing &&
                      restart.txy !== nothing
            has_any = restart.txx !== nothing || restart.tyy !== nothing ||
                      restart.txy !== nothing
            effect = has_all ?
                "It carries a Maxwell stress history (txx/tyy/txy) that was " *
                "advanced by the older update; resuming continues that history " *
                "under the current update." :
                has_any ?
                "It carries only part of a Maxwell stress state (some but not " *
                "all of txx/tyy/txy), which is a malformed checkpoint rather " *
                "than a stress history; a viscoelastic restart refuses it " *
                "instead of resuming an unknown state." :
                "It carries no Maxwell stress history, so there is no stored " *
                "stress state for the revision change to affect."
            @warn "checkpoint $(restart_from) predates physics revision " *
                  "tracking: it has no `physics_revision` key.  The current " *
                  "physics is revision $(PHYSICS_REVISION) (the Maxwell stress " *
                  "update became deviatoric in 958af5e and co-rotational in " *
                  "8c27a02).  $(effect)  Resuming under revision " *
                  "$(PHYSICS_REVISION)."
        else
            stored_num = tryparse(Float64, stored_rev)
            if stored_num === nothing || stored_num != Float64(PHYSICS_REVISION)
                shown = stored_num === nothing ? stored_rev :
                        (isinteger(stored_num) ? string(Int(stored_num)) :
                         string(stored_num))
                throw(ArgumentError("checkpoint $restart_from was written " *
                    "under physics revision $shown, but this code is physics " *
                    "revision $(PHYSICS_REVISION): the physics changed between " *
                    "revision $shown and revision $(PHYSICS_REVISION) (the " *
                    "Maxwell stress update was made deviatoric in 958af5e and " *
                    "co-rotational in 8c27a02), so the stored state -- in " *
                    "particular a Maxwell stress history -- is not compatible " *
                    "with the update that would continue it.  Refusing the " *
                    "restart: resume from a checkpoint written by physics " *
                    "revision $(PHYSICS_REVISION), or replay the run from the " *
                    "beginning."))
            end
        end
        # Physics mismatches are collected separately: they may be continued
        # deliberately with `restart_physics = :allow` (G291), while every other
        # key difference is a hard refusal.  The mode only exists for keys
        # *both* sides record; a key an older checkpoint does not carry is still
        # skipped (`haskey(run_config, k) || continue`), which is the historical
        # silent behaviour for every file written before the key existed.
        if !isempty(restart.config)
            mism = String[]
            for (k, v) in restart.config
                haskey(run_config, k) || continue
                # The revision has its own comparison and message above; the
                # generic value loop must not also reject a non-canonical
                # spelling of the same number (e.g. "2" against "2.0").
                k == "physics_revision" && continue
                s = config_value_string(run_config[k])
                s == v && continue
                if _restart_physics_key(k)
                    push!(physics_mism, "$k: checkpoint=$v, current=$s")
                else
                    push!(mism, "$k: checkpoint=$v, current=$s")
                end
            end
            # `stokes_scaling` postdates the old checkpoints.  A file without
            # the key was written by a solver that only had the historical
            # `:none` path, so "absent" means `none` -- not "skip the check":
            # the equilibration changes the answer of a failing solve, so a
            # resume must not switch it on silently.
            if !haskey(restart.config, "stokes_scaling")
                cur = config_value_string(get(run_config, "stokes_scaling",
                                              "none"))
                cur == "none" ||
                    push!(mism, "stokes_scaling: checkpoint=none (key absent), " *
                                "current=$cur")
            end
            # The geometry key postdates the old checkpoints, which were all
            # written by the box (stage 0's only production geometry).  Absent
            # therefore means `CartesianBox`; a mapped geometry must not resume
            # a box state silently, so it is a mismatch rather than a skip.
            # Numerics/trajectory settings and the geometry are refused in both
            # `restart_physics` modes: the protocol only covers parameter values
            # of the physics, not a different discrete setup or another physical
            # domain.
            if !isempty(mism)
                shown_mism = (restart_physics === :refuse && !isempty(physics_mism)) ?
                             vcat(mism, physics_mism) : mism
                throw(ArgumentError("restart configuration mismatch in " *
                                    "$(restart_from):\n  " * join(shown_mism, "\n  ")))
            end
        end
        # Older checkpoints (including empty-config raw `save_semquad_state`
        # files, `V5-P2-13`) predate discontinuous pressure (`SemDGP`) and were
        # written with `pressure = :continuous`; absent therefore means
        # `continuous` and must refuse a `:discontinuous` resume.
        if !haskey(restart.config, "pressure")
            cur = config_value_string(get(run_config, "pressure",
                                          "continuous"))
            cur == "continuous" ||
                throw(ArgumentError("restart configuration mismatch in " *
                    "$(restart_from):\n  pressure: checkpoint=continuous " *
                    "(key absent), current=$cur"))
        end
        # A physics-parameter difference: decide with the explicit protocol.
        # `:refuse` (the default) asks the user to state that the continuation
        # is intentional; `:allow` warns once and proceeds.  The driver then
        # resets the first resumed time step to `dt0` (a checkpoint's dt was
        # CFL-limited for the checkpoint's flow; carrying it into stronger
        # physics is the inherited-dt blow-up G291 pins), keeping the BDF2
        # history otherwise.
        if !isempty(physics_mism)
            if restart_physics === :refuse
                throw(ArgumentError("restart configuration mismatch in " *
                    "$(restart_from):\n  " *
                    join(physics_mism, "\n  ") *
                    "\n\nThe differing keys are physics parameter values, not " *
                    "numerics or trajectory settings: the stored state (theta, " *
                    "theta_prev, velocity, pressure, Maxwell stress) was " *
                    "produced by the checkpoint's physics, so continuing it " *
                    "under the current physics changes the equations of the " *
                    "run.  Refusing the restart: pass restart_physics=:allow " *
                    "to continue anyway -- the driver then warns once with " *
                    "this list, resets the first resumed time step to dt0 (the " *
                    "CFL ramp restarts safely) and keeps the BDF2 history -- " *
                    "or replay the run from the beginning with the current " *
                    "physics."))
            else
                @warn "restart $(restart_from) continues a stored state with " *
                      "changed physics (restart_physics=:allow); the checkpoint " *
                      "was written with other parameter values:\n  " *
                      join(physics_mism, "\n  ") *
                      "\nThe state is continued under the current physics; the " *
                      "first resumed time step is reset to dt0 so the CFL ramp " *
                      "restarts from a safe step, and the BDF2 history " *
                      "(theta_prev) is otherwise kept."
            end
        end
        # The geometry record is new with stage 0 cut 1 and the check above only
        # sees files that carry *some* config.  A file without the key (including
        # one whose whole config string is empty, which the old writer could
        # produce from a raw `save_semquad_state` call) was written by the box,
        # so an absent record may be resumed as the box but never as a mapped
        # geometry.
        if !haskey(restart.config, "geometry")
            cur = config_value_string(get(run_config, "geometry", "CartesianBox"))
            startswith(cur, "CartesianBox(") ||
                throw(ArgumentError("restart configuration mismatch in " *
                    "$(restart_from):\n  geometry: checkpoint=CartesianBox " *
                    "(key absent), current=$cur"))
        end
        # The other direction (AUDIT_BUGS R5): the checkpoint records a geometry
        # but the live config does not.  The generic value loop above only
        # rejects keys *both* sides know (`haskey(run_config, k) || continue`),
        # and the branch just above only covers a checkpoint *without* the key,
        # so a checkpointed mapped state used to resume silently as a box when a
        # direct `_restart_guard` caller built a config without the key.  The
        # driver's `_run_config` always sets it, hence latent, but the guard's
        # contract is "a resumed run cannot silently continue with a different
        # setup": geometry is exactly that kind of setup, so compare (refuse)
        # rather than skip.
        if haskey(restart.config, "geometry") && !haskey(run_config, "geometry")
            throw(ArgumentError("restart configuration mismatch in " *
                "$(restart_from):\n  geometry: " *
                "checkpoint=$(restart.config["geometry"]), current=(not " *
                "recorded: the live run_config has no geometry key).  The " *
                "checkpoint was written on a recorded geometry but this run " *
                "does not state which geometry it continues, so the resume " *
                "cannot be shown to be the same physical problem.  Rebuild the " *
                "live config with its geometry (the driver's `_run_config` " *
                "sets `geometry` from the run geometry), or resume in a run " *
                "configured for $(restart.config["geometry"])."))
        end
        qt = restart.qt
        p = restart.p
        theta0 = restart.theta
        all(isfinite, theta0) ||
            throw(ArgumentError("checkpoint $(restart_from) has non-finite theta"))
    end
    return (restart = restart, qt = qt, p = p, theta0 = theta0,
            physics_changed = !isempty(physics_mism))
end
