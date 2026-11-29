# G297 — HDF5 checkpoint format/schema versioning, legacy v1 compatibility,
# future-version refusal, structural validation, and reserved-attribute guards.
using Test, QuaST, HDF5

@testset "G297 checkpoint schema versioning" begin
    # Helper: small uniform 2-level box state
    function make_state(; p::Int=2)
        qt = Quadtree(4; cells_x=2, cells_y=1, Lx=2.0)
        for _ in 1:2, lf in collect(qt.leaves)
            refine!(qt, lf)
        end
        balance!(qt)
        ss = make_semstokes(qt, p)
        sq = ss.su
        th = [0.05 * sinpi(x / qt.Lx) * sinpi(y) for (x, y) in sq.coords]
        thp = 0.9 .* th
        ux = [0.02 * cospi(x / qt.Lx) * sinpi(y) for (x, y) in sq.coords]
        uz = [-0.02 * sinpi(x / qt.Lx) * cospi(y) for (x, y) in sq.coords]
        pv = zeros(Float64, ss.sp.N)
        return qt, ss, th, thp, ux, uz, pv
    end

    function catch_arg_error(f)
        try
            f()
            return nothing
        catch e
            return e
        end
    end

    # ---- (a) v2 round-trip, root attributes, config isolation --------------
    @testset "v2 schema round-trip" begin
        @test CHECKPOINT_FORMAT_VERSION == 2
        qt, ss, th, thp, ux, uz, pv = make_state()
        mktempdir() do dir
            path = joinpath(dir, "v2.h5")
            cool = AmrCooldown(Dict((2, 0, 0) => 2), Dict((2, 1, 0) => 1), 3)
            save_semquad_state(path, qt, th, thp, ux, uz, pv;
                               t=0.125, dt=1.0e-4, dt_prev=0.9e-4, step=12, p=2,
                               cooldown=cool, velocity_stale=true)
            h5open(path, "r") do f
                attrs = HDF5.attrs(f)
                @test haskey(attrs, "format_version")
                @test attrs["format_version"] isa Int64
                @test Int(attrs["format_version"]) == CHECKPOINT_FORMAT_VERSION
                @test haskey(attrs, "quast_version")
                @test attrs["quast_version"] == string(Base.pkgversion(QuaST))
                @test !haskey(attrs, "config")
                # Every root attribute written without `meta` must be listed in
                # `CHECKPOINT_RESERVED_ATTRS` (single source of truth for callers
                # such as `examples/nu_cbf_compare.jl`).
                for k in keys(attrs)
                    @test k in QuaST.CHECKPOINT_RESERVED_ATTRS
                end
                # External watchdog_case.sh HDF5 contract: root names and shapes
                @test Int(attrs["step"]) == 12
                @test size(f["theta"]) == (length(th),)
                @test size(f["leaves"]) == (3, length(qt.leaves))
            end
            ld = load_semquad_state(path)
            @test ld.format_version == CHECKPOINT_FORMAT_VERSION
            @test isempty(ld.config)
            @test ld.theta == th && ld.theta_prev == thp
            @test ld.ux == ux && ld.uz == uz && ld.pv == pv
            @test ld.step == 12 && ld.p == 2 && ld.t == 0.125
            @test ld.cooldown.cycle == 3 && ld.velocity_stale
        end
    end

    # ---- (b) legacy unversioned v1 loading and bitwise restart -------------
    @testset "legacy v1 compatibility & bitwise restart" begin
        mktempdir() do dir
            # (b1) Hand-crafted minimal pre-versioning v1 HDF5 (no format_version,
            # no quast_version, no nx0/ny0/Lx/seam/ev/cooldown/config)
            qt, ss, th, thp, ux, uz, pv = make_state()
            leaves = sort(collect(qt.leaves))
            L = Matrix{Int32}(undef, 3, length(leaves))
            for (k, lf) in enumerate(leaves)
                L[1, k] = Int32(lf[1]); L[2, k] = Int32(lf[2]); L[3, k] = Int32(lf[3])
            end
            v1_min = joinpath(dir, "v1_minimal.h5")
            h5open(v1_min, "w") do f
                f["leaves"] = L
                f["theta"] = th
                f["theta_prev"] = thp
                f["ux"] = ux
                f["uz"] = uz
                f["pv"] = pv
                HDF5.attrs(f)["t"] = 0.01
                HDF5.attrs(f)["dt"] = 1.0e-5
                HDF5.attrs(f)["dt_prev"] = 1.0e-5
                HDF5.attrs(f)["step"] = 4
                HDF5.attrs(f)["p"] = 2
            end
            ld_min = load_semquad_state(v1_min)
            @test ld_min.format_version == 1
            @test ld_min.qt.nx0 == 2 && ld_min.qt.ny0 == 1 && ld_min.qt.Lx ≈ 2.0
            @test ld_min.qt.seam == :none
            @test ld_min.qt.maxlevel == 2
            @test isempty(ld_min.config)
            @test ld_min.ev === nothing && ld_min.txx === nothing
            @test ld_min.cooldown.cycle == 0 && !ld_min.velocity_stale

            # (b2) Valid alternative integer widths for format_version (1, Int32(2), UInt8(2))
            for (tag, val, expected) in (("v1_int64", Int64(1), 1),
                                         ("v2_int32", Int32(2), 2),
                                         ("v2_uint8", UInt8(2), 2))
                pv_file = joinpath(dir, "ok_$(tag).h5")
                cp(v1_min, pv_file; force=true)
                h5open(pv_file, "r+") do f
                    HDF5.attrs(f)["format_version"] = val
                end
                @test load_semquad_state(pv_file).format_version == expected
            end

            # (b3) Real driver v2 checkpoint stripped of format_version/quast_version
            # loads as v1 and resumes bit-identically to the v2 checkpoint and to
            # the uninterrupted trajectory.
            pr = Params(Ra=1.0e5, H=0.0, eta_law=:expTz,
                        eta_b=log(16.0), eta_c=log(4.0), bc=:free)
            dt = 2.0e-5
            run_it(; nsteps, ckpt="", restart="") = run_semquad_simulation(
                restart == "" ? deepcopy(qt) : Quadtree(2; cells_x=2, cells_y=1, Lx=2.0), pr,
                restart == "" ? copy(th) : Float64[];
                p=2, tstop=nsteps * dt, dt0=dt, dtmax=dt, dtmin=1.0e-12,
                maxsteps=nsteps, amr_every=2, symmetry=:none,
                ev=0.0, advection=:skew, linear=:direct, maxpic=1,
                pic_tol=1.0e-6, verbose=false,
                checkpoint_path=ckpt, checkpoint_every=1,
                restart_from=restart)

            straight = run_it(; nsteps=6)
            ck_v2 = joinpath(dir, "run_v2.h5")
            run_it(; nsteps=3, ckpt=ck_v2)
            @test load_semquad_state(ck_v2).format_version == 2

            ck_v1 = joinpath(dir, "run_v1.h5")
            cp(ck_v2, ck_v1; force=true)
            h5open(ck_v1, "r+") do f
                HDF5.delete_attribute(f, "format_version")
                HDF5.delete_attribute(f, "quast_version")
            end
            @test load_semquad_state(ck_v1).format_version == 1

            res_v2 = run_it(; nsteps=6, restart=ck_v2)
            res_v1 = run_it(; nsteps=6, restart=ck_v1)
            @test reinterpret(UInt64, res_v2.theta) == reinterpret(UInt64, straight.theta)
            @test reinterpret(UInt64, res_v1.theta) == reinterpret(UInt64, straight.theta)
            @test reinterpret(UInt64, res_v1.ux) == reinterpret(UInt64, straight.ux)
            @test reinterpret(UInt64, res_v1.uz) == reinterpret(UInt64, straight.uz)
            @test reinterpret(UInt64, res_v1.pv) == reinterpret(UInt64, straight.pv)
            @test res_v1.qt.leaves == straight.qt.leaves
        end
    end

    # ---- (c) unsupported future and invalid format_version refused ---------
    @testset "future and invalid format_version refusal" begin
        qt, ss, th, thp, ux, uz, pv = make_state()
        mktempdir() do dir
            base = joinpath(dir, "base.h5")
            save_semquad_state(base, qt, th, thp, ux, uz, pv;
                               t=0.0, dt=1.0e-4, dt_prev=1.0e-4, step=1, p=2)

            for (tag, bad_ver) in (("next", Int64(CHECKPOINT_FORMAT_VERSION + 1)),
                                   ("far", Int64(999)),
                                   ("u64max", typemax(UInt64)))
                pbad = joinpath(dir, "case_$(tag).h5")
                cp(base, pbad; force=true)
                h5open(pbad, "r+") do f
                    HDF5.delete_attribute(f, "format_version")
                    HDF5.attrs(f)["format_version"] = bad_ver
                end
                err = catch_arg_error(() -> load_semquad_state(pbad))
                @test err isa ArgumentError
                msg = sprint(showerror, err)
                @test occursin("unsupported format_version = $(bad_ver)", msg)
            end

            for (tag, bad_val) in (("zero", Int64(0)), ("neg", Int64(-3)),
                                   ("str", "2"), ("float_frac", 2.5),
                                   ("float_exact", 2.0), ("bool", true),
                                   ("arr", Int64[2]))
                pbad = joinpath(dir, "case_$(tag).h5")
                cp(base, pbad; force=true)
                h5open(pbad, "r+") do f
                    HDF5.delete_attribute(f, "format_version")
                    HDF5.attrs(f)["format_version"] = bad_val
                end
                err = catch_arg_error(() -> load_semquad_state(pbad))
                @test err isa ArgumentError
                @test occursin("invalid format_version", sprint(showerror, err))
            end
        end
    end

    # ---- (d) required datasets/attributes and shape/type validation --------
    @testset "structural validation on save and load" begin
        qt, ss, th, thp, ux, uz, pv = make_state()
        mktempdir() do dir
            base = joinpath(dir, "base.h5")
            save_semquad_state(base, qt, th, thp, ux, uz, pv;
                               t=0.0, dt=1.0e-4, dt_prev=1.0e-4, step=1, p=2)

            # Save-side guards with exact error-clause checks
            e_empty_th = catch_arg_error(() -> save_semquad_state(
                joinpath(dir, "s1.h5"), qt, Float64[], thp, ux, uz, pv;
                t=0.0, dt=1.0e-4, dt_prev=1.0e-4, step=1, p=2))
            @test e_empty_th isa ArgumentError && occursin("empty theta", sprint(showerror, e_empty_th))

            e_thp = catch_arg_error(() -> save_semquad_state(
                joinpath(dir, "s2.h5"), qt, th, thp[1:end-1], ux, uz, pv;
                t=0.0, dt=1.0e-4, dt_prev=1.0e-4, step=1, p=2))
            @test e_thp isa ArgumentError && occursin("theta_prev field has", sprint(showerror, e_thp))

            e_ux = catch_arg_error(() -> save_semquad_state(
                joinpath(dir, "s3.h5"), qt, th, thp, ux[1:end-1], uz, pv;
                t=0.0, dt=1.0e-4, dt_prev=1.0e-4, step=1, p=2))
            @test e_ux isa ArgumentError && occursin("ux field has", sprint(showerror, e_ux))

            e_uz = catch_arg_error(() -> save_semquad_state(
                joinpath(dir, "s4.h5"), qt, th, thp, ux, uz[1:end-1], pv;
                t=0.0, dt=1.0e-4, dt_prev=1.0e-4, step=1, p=2))
            @test e_uz isa ArgumentError && occursin("uz field has", sprint(showerror, e_uz))

            e_pv = catch_arg_error(() -> save_semquad_state(
                joinpath(dir, "s5.h5"), qt, th, thp, ux, uz, Float64[];
                t=0.0, dt=1.0e-4, dt_prev=1.0e-4, step=1, p=2))
            @test e_pv isa ArgumentError && occursin("empty pressure", sprint(showerror, e_pv))

            e_p = catch_arg_error(() -> save_semquad_state(
                joinpath(dir, "s6.h5"), qt, th, thp, ux, uz, pv;
                t=0.0, dt=1.0e-4, dt_prev=1.0e-4, step=1, p=0))
            @test e_p isa ArgumentError && occursin("polynomial order p", sprint(showerror, e_p))

            # Load-side missing required datasets (neutral filenames + exact error clauses)
            for (i, ds) in enumerate(("leaves", "theta", "theta_prev", "ux", "uz", "pv"))
                pbad = joinpath(dir, "miss_ds_$(i).h5")
                cp(base, pbad; force=true)
                h5open(pbad, "r+") do f
                    HDF5.delete_object(f, ds)
                end
                err = catch_arg_error(() -> load_semquad_state(pbad))
                @test err isa ArgumentError
                msg = sprint(showerror, err)
                expected = ds == "leaves" ? "has no `leaves` dataset" :
                                            "missing required dataset `$ds`"
                @test occursin(expected, msg)
            end

            # Load-side missing required attributes (neutral filenames + exact error clauses)
            for (i, attr) in enumerate(("t", "dt", "dt_prev", "step", "p"))
                pbad = joinpath(dir, "miss_at_$(i).h5")
                cp(base, pbad; force=true)
                h5open(pbad, "r+") do f
                    HDF5.delete_attribute(f, attr)
                end
                err = catch_arg_error(() -> load_semquad_state(pbad))
                @test err isa ArgumentError
                @test occursin("missing required attribute `$attr`", sprint(showerror, err))
            end

            # Load-side malformed `leaves`: 2 rows, 1-D vector, empty 3x0, float matrix, group
            for (i, writer) in enumerate((
                f -> (f["leaves"] = zeros(Int32, 2, 4)),
                f -> (f["leaves"] = Int32[1, 2, 3]),
                f -> (f["leaves"] = zeros(Int32, 3, 0)),
                f -> (f["leaves"] = zeros(Float64, 3, 4)),
                f -> (create_group(f, "leaves")),
            ))
                pbad = joinpath(dir, "bad_leaves_$(i).h5")
                cp(base, pbad; force=true)
                h5open(pbad, "r+") do f
                    HDF5.delete_object(f, "leaves")
                    writer(f)
                end
                @test catch_arg_error(() -> load_semquad_state(pbad)) isa ArgumentError
            end

            # Load-side mismatched/empty/wrong-rank/group field datasets
            for (i, (ds, writer)) in enumerate((
                ("theta", f -> (f["theta"] = Float64[])),
                ("theta", f -> (f["theta"] = zeros(Float64, 2, length(th)))),
                ("theta", f -> (create_group(f, "theta"))),
                ("theta_prev", f -> (f["theta_prev"] = zeros(Float64, length(th) - 1))),
                ("ux", f -> (f["ux"] = zeros(Float64, length(th) - 1))),
                ("uz", f -> (f["uz"] = zeros(Float64, length(th) - 1))),
                ("pv", f -> (f["pv"] = Float64[])),
                ("ev", f -> (f["ev"] = zeros(Float64, 2, length(qt.leaves)))),
            ))
                pbad = joinpath(dir, "bad_field_$(i).h5")
                cp(base, pbad; force=true)
                h5open(pbad, "r+") do f
                    haskey(f, ds) && HDF5.delete_object(f, ds)
                    writer(f)
                end
                @test catch_arg_error(() -> load_semquad_state(pbad)) isa ArgumentError
            end

            # Load-side invalid attribute types/values (Bool, String, Float, Array, p<=0)
            for (i, (attr, val)) in enumerate((
                ("p", Int64(0)),
                ("p", true),
                ("p", "2"),
                ("p", 2.5),
                ("p", Int64[2]),
                ("step", true),
                ("step", typemax(UInt64)),
                ("t", true),
                ("t", "0.1"),
                ("t", Float64[0.1]),
                ("maxlevel", "4"),
                ("config", Int64(42)),
                ("velocity_stale", "1"),
            ))
                pbad = joinpath(dir, "bad_attr_$(i).h5")
                cp(base, pbad; force=true)
                h5open(pbad, "r+") do f
                    haskey(HDF5.attrs(f), attr) && HDF5.delete_attribute(f, attr)
                    HDF5.attrs(f)[attr] = val
                end
                @test catch_arg_error(() -> load_semquad_state(pbad)) isa ArgumentError
            end
        end
    end

    # ---- (e) meta collision & reserved-attribute protection ----------------
    @testset "meta collision protection" begin
        qt, ss, th, thp, ux, uz, pv = make_state()
        mktempdir() do dir
            # Explicitly spoofing format_version in meta (String or Symbol key) is refused
            for key in ("format_version", :format_version)
                err = catch_arg_error(() -> save_semquad_state(
                    joinpath(dir, "spoof_$(key).h5"), qt, th, thp, ux, uz, pv;
                    t=0.0, dt=1.0e-4, dt_prev=1.0e-4, step=1, p=2,
                    meta=Dict(key => 1)))
                @test err isa ArgumentError
                @test occursin("format_version", sprint(showerror, err))
            end

            # Benign or conflicting reserved keys cannot overwrite authoritative
            # attributes (nor inject optional reserved attributes when absent),
            # while custom provenance keys survive.
            pmeta = joinpath(dir, "meta_guard.h5")
            save_semquad_state(pmeta, qt, th, thp, ux, uz, pv;
                               t=0.5, dt=1.0e-4, dt_prev=1.0e-4, step=7, p=2,
                               cooldown=nothing, velocity_stale=false,
                               meta=Dict("case" => "g297",
                                         "p" => 999,
                                         "step" => -1,
                                         "cooldown_cycle" => 99,
                                         "velocity_stale" => 1,
                                         "config" => "amr_every=999",
                                         "quast_version" => "0.0.0-spoof"))
            ld = load_semquad_state(pmeta)
            @test ld.format_version == CHECKPOINT_FORMAT_VERSION
            @test ld.p == 2
            @test ld.step == 7
            @test ld.cooldown.cycle == 0
            @test !ld.velocity_stale
            @test isempty(ld.config)
            h5open(pmeta, "r") do f
                @test !haskey(HDF5.attrs(f), "cooldown_cycle")
                @test !haskey(HDF5.attrs(f), "velocity_stale")
                @test HDF5.attrs(f)["case"] == "g297"
                @test HDF5.attrs(f)["quast_version"] == string(Base.pkgversion(QuaST))
            end
        end
    end
end
