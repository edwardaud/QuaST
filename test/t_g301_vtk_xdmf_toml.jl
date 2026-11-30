# Gate G301 (Stage U3): Standard VTU / PVD / HDF5+XDMF visualisation export
# and declarative stdlib TOML parameter cards.
#
# Verifies:
#   (a) VTU :biquadratic (VTK_BIQUADRATIC_QUAD type 28) on a 2:1-balanced AMR
#       box: exact binary base64+UInt32 decoding, exact 9-node CCW corner/edge/
#       center geometry, exact leaf-local Q_{p-1} -> Q_p pressure interpolation,
#       3-component vectors, CellData leaf_level + per-leaf fields, and exact
#       agreement between :binary and :ascii encodings.
#   (b) VTU :subquad (VTK_QUAD type 9) at p = 2 and p = 3: exact p*p sub-cell
#       subdivision, positive CCW area on every sub-quad, mode=:auto selection,
#       and refusal of mode=:biquadratic for p != 2.
#   (c) Curved PolarAnnulus periodic ring (R0=1.22, R1=2.22, Phi=2pi) VTU
#       export + export_vtu_tracers (VTK_VERTEX type 1, multi-field) +
#       export_pvd time series: positive Jacobian orientation, closed seam
#       sharing, bit-exact particle field decoding.
#   (d) HDF5 + XDMF (export_xdmf & export_xdmf_series) across an AMR mesh
#       change: exact C-order / Julia-transposed shapes, Quadrilateral_9 /
#       Quadrilateral topology tags, and temporal collection across meshes of
#       different sizes.
#   (e) Declarative TOML cards (parse_toml_card, load_toml_card, save_toml_card,
#       make_card_mesh): complex box card (composite rheology + Murnaghan EOS +
#       phases + driver + AMR + tracers + Inf/-Inf) round-trip + live simulation
#       run; PolarAnnulus periodic card & TosiLaw card round-trips; strict
#       rejection of unknown sections/keys, mismatched geometry keys, unsupported
#       schema_version, and unsaved closures unless ignore_closures=true.

using Test
using Base64
using HDF5
using QuaST

# Decode a VTK inline base64 binary DataArray body with 4-byte UInt32 header.
function _g301_decode_vtk_binary(b64::AbstractString, ::Type{T}) where {T}
    raw = base64decode(strip(b64))
    @assert length(raw) >= 4
    nbytes = ltoh(reinterpret(UInt32, raw[1:4])[1])
    @assert Int(nbytes) == length(raw) - 4
    @assert Int(nbytes) % sizeof(T) == 0
    vals = reinterpret(T, raw[5:end])
    return T[ltoh(v) for v in vals]
end

# Extract the text inside <DataArray ... Name="name" ...>TEXT</DataArray>.
function _g301_extract_array_body(xml::AbstractString, name::AbstractString)
    pat = Regex("<DataArray[^>]*Name=\"$(name)\"[^>]*>(.*?)</DataArray>", "s")
    m = match(pat, xml)
    @assert m !== nothing "DataArray Name=\"$name\" not found"
    return strip(m.captures[1])
end

# Signed area of a quad given 4 (x, y) corner tuples.
function _g301_quad_signed_area(p1, p2, p3, p4)
    return 0.5 * ((p1[1] * p2[2] - p2[1] * p1[2]) +
                  (p2[1] * p3[2] - p3[1] * p2[2]) +
                  (p3[1] * p4[2] - p4[1] * p3[2]) +
                  (p4[1] * p1[2] - p1[1] * p4[2]))
end

@testset "G301: VTU / PVD / HDF5+XDMF export and TOML parameter cards (Stage U3)" begin
    mktempdir() do tmp
        # ------------------------------------------------------------------
        # (a) VTU :biquadratic on 2:1-balanced AMR box (binary & ascii)
        # ------------------------------------------------------------------
        @testset "(a) VTU biquadratic on 2:1 AMR box" begin
            qt = Quadtree(4; Lx=1.5)
            for lf in collect(qt.leaves)
                refine!(qt, lf)
            end
            refine!(qt, (1, 0, 0))
            refine!(qt, (2, 0, 0))
            balance!(qt)
            ss = make_semstokes(qt, 2)
            sq, sp = ss.su, ss.sp
            @test sq.p == 2 && sp.p == 1

            theta = [sin(pi * x / 1.5) * sin(pi * y) for (x, y) in sq.coords]
            ux = [x^2 - 0.5 * y for (x, y) in sq.coords]
            uz = [-2.0 * x * y + 0.3 for (x, y) in sq.coords]
            # Exact Q_1 linear pressure: interpolation onto Q_2 nodes must be exact
            pv = [2.0 * x - 3.0 * y + 1.25 for (x, y) in sp.coords]
            p_exact_su = [2.0 * x - 3.0 * y + 1.25 for (x, y) in sq.coords]
            ev_leaf = [1e-4 * (i + 0.5) for i in 1:length(sq.leaves)]

            vtu_bin = joinpath(tmp, "amr_biquad_bin.vtu")
            vtu_asc = joinpath(tmp, "amr_biquad_asc.vtu")
            export_vtu(vtu_bin, sq;
                       fields=Dict("theta" => theta),
                       vectors=Dict("u" => (ux, uz)),
                       cell_fields=Dict("ev" => ev_leaf),
                       p_field=pv, sp=sp, mode=:auto, encoding=:binary)
            export_vtu(vtu_asc, sq;
                       fields=Dict("theta" => theta),
                       vectors=Dict("u" => (ux, uz)),
                       cell_fields=Dict("ev" => ev_leaf),
                       p_field=pv, sp=sp, mode=:biquadratic, encoding=:ascii)

            @test isfile(vtu_bin) && isfile(vtu_asc)
            xml_bin = read(vtu_bin, String)
            xml_asc = read(vtu_asc, String)
            @test occursin("NumberOfPoints=\"$(sq.N)\" NumberOfCells=\"$(length(sq.leaves))\"", xml_bin)
            @test occursin("NumberOfPoints=\"$(sq.N)\" NumberOfCells=\"$(length(sq.leaves))\"", xml_asc)

            # Binary decode exact bit-level checks
            pts_dec = _g301_decode_vtk_binary(_g301_extract_array_body(xml_bin, "Points"), Float64)
            @test length(pts_dec) == 3 * sq.N
            pts_mat = reshape(pts_dec, 3, sq.N)
            @test all(i -> pts_mat[1, i] == sq.coords[i][1] &&
                           pts_mat[2, i] == sq.coords[i][2] &&
                           pts_mat[3, i] == 0.0, 1:sq.N)

            conn_dec = _g301_decode_vtk_binary(_g301_extract_array_body(xml_bin, "connectivity"), Int32)
            offs_dec = _g301_decode_vtk_binary(_g301_extract_array_body(xml_bin, "offsets"), Int32)
            types_dec = _g301_decode_vtk_binary(_g301_extract_array_body(xml_bin, "types"), UInt8)
            nc = length(sq.leaves)
            @test length(conn_dec) == 9 * nc
            @test offs_dec == Int32[9 * c for c in 1:nc]
            @test all(==(UInt8(28)), types_dec)

            # Verify VTK_BIQUADRATIC_QUAD topology: 4 CCW corners, 4 midpoints, 1 center
            conn_mat = reshape(conn_dec, 9, nc)
            for c in 1:nc
                idx = Int.(conn_mat[:, c]) .+ 1
                p0, p1, p2, p3 = sq.coords[idx[1]], sq.coords[idx[2]], sq.coords[idx[3]], sq.coords[idx[4]]
                m01, m12, m23, m30, ctr = sq.coords[idx[5]], sq.coords[idx[6]], sq.coords[idx[7]], sq.coords[idx[8]], sq.coords[idx[9]]
                @test _g301_quad_signed_area(p0, p1, p2, p3) > 0.0
                @test isapprox(m01[1], 0.5 * (p0[1] + p1[1]); atol=1e-14)
                @test isapprox(m01[2], 0.5 * (p0[2] + p1[2]); atol=1e-14)
                @test isapprox(m12[1], 0.5 * (p1[1] + p2[1]); atol=1e-14)
                @test isapprox(m23[1], 0.5 * (p2[1] + p3[1]); atol=1e-14)
                @test isapprox(m30[2], 0.5 * (p3[2] + p0[2]); atol=1e-14)
                @test isapprox(ctr[1], 0.25 * (p0[1] + p1[1] + p2[1] + p3[1]); atol=1e-14)
                @test isapprox(ctr[2], 0.25 * (p0[2] + p1[2] + p2[2] + p3[2]); atol=1e-14)
            end

            th_dec = _g301_decode_vtk_binary(_g301_extract_array_body(xml_bin, "theta"), Float64)
            p_dec = _g301_decode_vtk_binary(_g301_extract_array_body(xml_bin, "p"), Float64)
            u_dec = _g301_decode_vtk_binary(_g301_extract_array_body(xml_bin, "u"), Float64)
            lvl_dec = _g301_decode_vtk_binary(_g301_extract_array_body(xml_bin, "leaf_level"), Int32)
            ev_dec = _g301_decode_vtk_binary(_g301_extract_array_body(xml_bin, "ev"), Float64)
            @test reinterpret(UInt64, th_dec) == reinterpret(UInt64, theta)
            @test maximum(abs.(p_dec .- p_exact_su)) < 1e-13
            u_mat = reshape(u_dec, 3, sq.N)
            @test reinterpret(UInt64, vec(u_mat[1, :])) == reinterpret(UInt64, ux)
            @test reinterpret(UInt64, vec(u_mat[2, :])) == reinterpret(UInt64, uz)
            @test all(==(0.0), u_mat[3, :])
            @test lvl_dec == Int32[lf[1] for lf in sq.leaves]
            @test reinterpret(UInt64, ev_dec) == reinterpret(UInt64, ev_leaf)

            # ASCII matches binary
            th_asc = parse.(Float64, split(_g301_extract_array_body(xml_asc, "theta")))
            @test maximum(abs.(th_asc .- theta)) < 1e-14
            conn_asc = parse.(Int32, split(_g301_extract_array_body(xml_asc, "connectivity")))
            @test conn_asc == conn_dec

            # Error guards
            @test_throws ArgumentError export_vtu(vtu_bin, sq; fields=Dict("bad" => zeros(sq.N + 1)))
            @test_throws ArgumentError export_vtu(vtu_bin, sq; fields=Dict("nan" => fill(NaN, sq.N)))
            @test_throws ArgumentError export_vtu(vtu_bin, sq; p_field=pv) # missing sp
            @test_throws ArgumentError export_vtu(vtu_bin, sq; sp=sp)      # missing p_field
            @test_throws ArgumentError export_vtu(vtu_bin, sq; encoding=:bogus)
            @test_throws ArgumentError export_vtu(vtu_bin, sq; mode=:bogus)
        end

        # ------------------------------------------------------------------
        # (b) VTU :subquad at p = 2 and p = 3
        # ------------------------------------------------------------------
        @testset "(b) VTU subquad at p=2 and p=3" begin
            qt = Quadtree(2; cells_x=2, cells_y=2)
            sq2 = make_semquad(qt, 2)
            sq3 = make_semquad(qt, 3)

            vtu2 = joinpath(tmp, "sub_p2.vtu")
            vtu3 = joinpath(tmp, "sub_p3.vtu")
            export_vtu(vtu2, sq2; mode=:subquad, fields=(T = [y for (_, y) in sq2.coords],))
            export_vtu(vtu3, sq3; mode=:auto, fields=(T = [y for (_, y) in sq3.coords],))
            @test_throws ArgumentError export_vtu(vtu3, sq3; mode=:biquadratic)

            for (path, sq) in ((vtu2, sq2), (vtu3, sq3))
                xml = read(path, String)
                nc_exp = length(sq.leaves) * sq.p * sq.p
                @test occursin("NumberOfPoints=\"$(sq.N)\" NumberOfCells=\"$nc_exp\"", xml)
                types_dec = _g301_decode_vtk_binary(_g301_extract_array_body(xml, "types"), UInt8)
                @test all(==(UInt8(9)), types_dec)
                conn_dec = _g301_decode_vtk_binary(_g301_extract_array_body(xml, "connectivity"), Int32)
                conn_mat = reshape(conn_dec, 4, nc_exp)
                for c in 1:nc_exp
                    idx = Int.(conn_mat[:, c]) .+ 1
                    @test _g301_quad_signed_area(sq.coords[idx[1]], sq.coords[idx[2]],
                                                 sq.coords[idx[3]], sq.coords[idx[4]]) > 0.0
                end
            end
        end

        # ------------------------------------------------------------------
        # (c) PolarAnnulus periodic ring VTU + TracerSwarm VTU + PVD
        # ------------------------------------------------------------------
        @testset "(c) PolarAnnulus ring VTU, tracers VTU, and PVD" begin
            g = PolarAnnulus(1.22, 2.22, 2.0 * pi; seam=:periodic)
            qt = Quadtree(2; cells_x=1, cells_y=4, seam=:periodic)
            for lf in collect(qt.leaves)
                refine!(qt, lf)
            end
            sq = make_semquad(qt, 2; geom=g)
            th = [sin(atan(y, x)) for (x, y) in sq.coords]
            vtu_ring = joinpath(tmp, "ring_0001.vtu")
            export_vtu(vtu_ring, sq; fields=(theta=th,), mode=:auto)
            xml_r = read(vtu_ring, String)
            conn_r = reshape(_g301_decode_vtk_binary(_g301_extract_array_body(xml_r, "connectivity"), Int32),
                             9, length(sq.leaves))
            # Every curved biquadratic quad has positive corner orientation
            for c in 1:length(sq.leaves)
                idx = Int.(conn_r[:, c]) .+ 1
                @test _g301_quad_signed_area(sq.coords[idx[1]], sq.coords[idx[2]],
                                             sq.coords[idx[3]], sq.coords[idx[4]]) > 0.0
            end
            # Periodic ring closure: every node index lies in 1:sq.N and seam nodes are shared
            @test minimum(conn_r) == 0 && maximum(conn_r) == sq.N - 1
            @test sq.N < 9 * length(sq.leaves)

            # TracerSwarm VTU export (multi-field)
            sw = init_tracers(sq, (x, y) -> (hypot(x, y) < 1.72 ? 1.0 : 0.0,
                                             atan(y, x) >= 0 ? 1.0 : 0.0);
                              per_leaf=9, nfields=2, names=["dense", "hemi"])
            vtu_tr = joinpath(tmp, "ring_tracers_0001.vtu")
            export_vtu_tracers(vtu_tr, sw)
            xml_tr = read(vtu_tr, String)
            np = length(sw.x)
            @test occursin("NumberOfPoints=\"$np\" NumberOfCells=\"$np\"", xml_tr)
            types_tr = _g301_decode_vtk_binary(_g301_extract_array_body(xml_tr, "types"), UInt8)
            @test all(==(UInt8(1)), types_tr)
            c1_dec = _g301_decode_vtk_binary(_g301_extract_array_body(xml_tr, "dense"), Float64)
            c2_dec = _g301_decode_vtk_binary(_g301_extract_array_body(xml_tr, "hemi"), Float64)
            @test reinterpret(UInt64, c1_dec) == reinterpret(UInt64, vec(sw.C[1, :]))
            @test reinterpret(UInt64, c2_dec) == reinterpret(UInt64, vec(sw.C[2, :]))

            # PVD collection
            pvd_path = joinpath(tmp, "ring.pvd")
            export_pvd(pvd_path, [(0.0, "ring_0000.vtu"), (0.0125, "ring_0001.vtu")])
            pvd_xml = read(pvd_path, String)
            @test occursin("<VTKFile type=\"Collection\"", pvd_xml)
            @test occursin("timestep=\"0.0\"", pvd_xml)
            @test occursin("file=\"ring_0001.vtu\"", pvd_xml)
            @test_throws ArgumentError export_pvd(pvd_path, [(NaN, "a.vtu")])
            @test_throws ArgumentError export_pvd(pvd_path, [(0.0, "")])
        end

        # ------------------------------------------------------------------
        # (d) HDF5 + XDMF & temporal series across an AMR mesh change
        # ------------------------------------------------------------------
        @testset "(d) HDF5+XDMF single step and AMR temporal series" begin
            qt1 = Quadtree(3)
            for lf in collect(qt1.leaves)
                refine!(qt1, lf)
            end
            ss1 = make_semstokes(qt1, 2)
            sq1, sp1 = ss1.su, ss1.sp

            h5_1 = joinpath(tmp, "snap_001.h5")
            xmf_1 = joinpath(tmp, "snap_001.xdmf")
            export_xdmf(h5_1, xmf_1, sq1;
                        fields=(theta = [x + y for (x, y) in sq1.coords],),
                        vectors=(u = ([y for (_, y) in sq1.coords], [-x for (x, _) in sq1.coords]),),
                        p_field=[x - y for (x, y) in sp1.coords], sp=sp1,
                        t=0.01)

            # Refine locally -> AMR step 2 with different mesh size
            qt2 = deepcopy(qt1)
            refine!(qt2, (1, 0, 0))
            balance!(qt2)
            ss2 = make_semstokes(qt2, 2)
            sq2, sp2 = ss2.su, ss2.sp
            @test sq2.N > sq1.N && length(sq2.leaves) > length(sq1.leaves)

            h5_2 = joinpath(tmp, "snap_002.h5")
            xmf_2 = joinpath(tmp, "snap_002.xdmf")
            export_xdmf(h5_2, xmf_2, sq2;
                        fields=(theta = [x + y for (x, y) in sq2.coords],),
                        vectors=(u = ([y for (_, y) in sq2.coords], [-x for (x, _) in sq2.coords]),),
                        p_field=[x - y for (x, y) in sp2.coords], sp=sp2,
                        t=0.025)

            # Verify HDF5 storage shapes (Julia column-major -> C-order in HDF5)
            h5open(h5_1, "r") do f
                @test read_attribute(f, "t") == 0.01
                @test read_attribute(f, "topology") == "Quadrilateral_9"
                @test size(read(f["mesh/points"])) == (3, sq1.N)
                @test size(read(f["mesh/connectivity"])) == (9, length(sq1.leaves))
                @test size(read(f["point_data/u"])) == (3, sq1.N)
                @test length(read(f["point_data/theta"])) == sq1.N
                @test length(read(f["point_data/p"])) == sq1.N
                @test length(read(f["cell_data/leaf_level"])) == length(sq1.leaves)
            end
            xmf1_txt = read(xmf_1, String)
            @test occursin("TopologyType=\"Quadrilateral_9\" NumberOfElements=\"$(length(sq1.leaves))\"", xmf1_txt)
            @test occursin("Dimensions=\"$(sq1.N) 3\"", xmf1_txt)
            @test occursin("snap_001.h5:/mesh/points", xmf1_txt)
            @test occursin("snap_001.h5:/point_data/p", xmf1_txt)

            # Temporal series combining both AMR meshes
            series_xmf = joinpath(tmp, "series.xdmf")
            export_xdmf_series(series_xmf, [h5_1, h5_2])
            s_txt = read(series_xmf, String)
            @test occursin("CollectionType=\"Temporal\"", s_txt)
            @test occursin("<Time Value=\"0.01\"/>", s_txt)
            @test occursin("<Time Value=\"0.025\"/>", s_txt)
            @test occursin("snap_001.h5:/mesh/connectivity", s_txt)
            @test occursin("snap_002.h5:/mesh/connectivity", s_txt)
            @test occursin("NumberOfElements=\"$(length(sq1.leaves))\"", s_txt)
            @test occursin("NumberOfElements=\"$(length(sq2.leaves))\"", s_txt)
        end

        # ------------------------------------------------------------------
        # (e) Declarative TOML parameter cards & strict validation
        # ------------------------------------------------------------------
        @testset "(e) TOML parameter cards: parse, round-trip, run & guards" begin
            card_toml = """
            [meta]
            name = "u3_composite_eos_test"
            description = "Full-featured box card with Murnaghan EOS, phases, AMR, and tracers"
            schema_version = 1

            [geometry]
            type = "CartesianBox"
            Lx = 1.0

            [mesh]
            p = 2
            maxlevel = 3
            cells_x = 1
            cells_y = 1
            uniform_level = 2

            [physics]
            Ra = 1.0e4
            H = 0.0
            bc = "free"
            wall_bc = ["free", "free", "free", "free"]
            Twall_top = 0.091
            Twall_bot = 1.091
            Di = 0.25
            heating_adiabatic = true
            heating_dissipation = true
            rho_ref_weight = true
            compress_p = true
            compress_gamma = 1.0
            latent_mode = "per_phase"
            maxwell_corotation = "exact"
            comp_B = 0.5
            deta_C = 2.0

            [rheology]
            eta_law = "expT"
            deta_T = 10.0
            eta_min = 1.0e-3
            eta_max = 1.0e3
            yield_c = inf
            yield_taumax = inf
            eta_ref = 1.0

            [refstate]
            Tsurf = 0.091
            alpha = 0.25
            cp = 1.0
            g = 1.0
            rho0 = 1.0
            eos = "murnaghan"
            nz = 65
            K0 = 2.0
            K0prime = 4.0

            [[phases]]
            z0 = 0.87
            width = 0.025
            slope = 0.032
            Tref = 0.5
            drho = 180.0
            B = 1.8182
            latent = -0.059

            [[phases]]
            z0 = 0.78
            width = 0.025
            slope = -0.032
            Tref = 0.5
            drho = 300.0
            B = 3.0303
            latent = 0.130

            [driver]
            dt0 = 1.0e-4
            maxsteps = 2
            linear = "direct"
            mass_form = "anelastic"
            cfl = 0.5
            verbose = false

            [amr]
            amr_every = 0
            max_leaves = 256

            [tracers]
            per_leaf = 9
            placement = "regular"
            seed = 17
            names = ["C1"]
            tracer_scheme = "rk2"
            tracer_projection = "lumped"
            tracer_clamp = [0.0, 1.0]
            """

            c1 = parse_toml_card(card_toml)
            @test c1.meta.name == "u3_composite_eos_test"
            @test c1.geom == CartesianBox(1.0)
            @test c1.params.Ra == 1.0e4
            @test c1.params.deta_T == 10.0
            @test c1.params.yield_c == Inf
            @test c1.params.maxwell_corotation === :exact
            @test c1.params.comp_B == 0.5 && c1.params.deta_C == 2.0
            @test c1.params.refstate !== nothing && c1.params.refstate.prof.eos === :murnaghan
            @test length(c1.phases) == 2 && c1.phases[1].latent == -0.059
            @test c1.driver.mass_form === :anelastic && c1.driver.amr_every == 0
            @test c1.driver.tracer_clamp == (0.0, 1.0)
            @test c1.tracers.per_leaf == 9 && c1.tracers.names == ["C1"]

            # Save -> load round-trip
            toml_path = joinpath(tmp, "roundtrip.toml")
            save_toml_card(toml_path, c1)
            c2 = load_toml_card(toml_path)
            @test c2.geom == c1.geom
            @test c2.mesh == c1.mesh
            @test c2.phases == c1.phases
            @test c2.params.Ra == c1.params.Ra
            @test c2.params.yield_c == c1.params.yield_c
            @test c2.params.maxwell_corotation == c1.params.maxwell_corotation
            @test c2.params.comp_B == c1.params.comp_B && c2.params.deta_C == c1.params.deta_C
            @test c2.params.refstate.prof.eos == c1.params.refstate.prof.eos
            @test c2.params.refstate.prof.K0 == c1.params.refstate.prof.K0
            @test c2.driver == c1.driver
            @test c2.tracers == c1.tracers

            # Drive a live simulation directly from the parsed TOML card!
            msh = make_card_mesh(c2)
            @test length(msh.qt.leaves) == 16
            th0 = [c2.params.Twall_bot - semquad_base_T(c2.params, y) +
                   (c2.params.Twall_top - c2.params.Twall_bot) * y for (_, y) in msh.sq.coords]
            sw0 = init_tracers(msh.sq, (x, y) -> y < 0.3 ? 1.0 : 0.0;
                               per_leaf=c2.tracers.per_leaf,
                               placement=c2.tracers.placement,
                               seed=c2.tracers.seed,
                               names=c2.tracers.names)
            res = run_semquad_simulation(msh.qt, c2.params, th0;
                                         p=c2.mesh.p, geom=c2.geom,
                                         phases=c2.phases, tracers=sw0,
                                         c2.driver...)
            @test size(res.history, 1) == 2
            @test all(isfinite, res.theta) && all(isfinite, res.ux)

            # PolarAnnulus periodic card + TosiLaw card round-trips
            ann_toml = """
            [geometry]
            type = "PolarAnnulus"
            R0 = 1.22
            R1 = 2.22
            Phi = 6.283185307179586
            seam = "periodic"

            [mesh]
            p = 2
            maxlevel = 2
            cells_x = 1
            cells_y = 4
            uniform_level = 0
            seam = "periodic"

            [rheology]
            eta_law = "tosi"

            [tosi]
            etaT = 1.0e5
            etaZ = 10.0
            eta_star = 1.0e-3
            sigma_y = 4.0
            z_is_depth = true
            """
            ca1 = parse_toml_card(ann_toml)
            @test ca1.geom isa PolarAnnulus && ca1.geom.seam === :periodic
            @test ca1.params.tosi isa TosiLaw && ca1.params.tosi.sigma_y == 4.0
            ann_path = joinpath(tmp, "ann_tosi.toml")
            save_toml_card(ann_path, ca1)
            ca2 = load_toml_card(ann_path)
            @test ca2.geom == ca1.geom
            @test ca2.params.tosi == ca1.params.tosi
            msh_a = make_card_mesh(ca2)
            @test msh_a.qt.seam === :periodic

            # Strict validation & refusal guards
            @test_throws ArgumentError parse_toml_card("[bogus_section]\nx = 1\n")
            @test_throws ArgumentError parse_toml_card("[physics]\nRaa = 1e4\n")
            @test_throws ArgumentError parse_toml_card("[driver]\nunknown_kw = 1\n")
            @test_throws ArgumentError parse_toml_card("[geometry]\ntype = \"CartesianBox\"\nR0 = 1.22\n")
            @test_throws ArgumentError parse_toml_card("[meta]\nschema_version = 99\n")

            # Closure refusal in save_toml_card
            pr_cl = Params(eta_law=:expT, deta_T=1.0, eta_multiplier=(x, y) -> 1.0)
            cl_path = joinpath(tmp, "closure.toml")
            @test_throws ArgumentError save_toml_card(cl_path, pr_cl)
            save_toml_card(cl_path, pr_cl; ignore_closures=true)
            @test isfile(cl_path)
        end
    end
end
