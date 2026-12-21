# Split the leaves into `nt` contiguous blocks, assemble them (in parallel when
# Julia has more than one thread) and merge the block buffers in block order.
# `nt == 1` is the historical serial path: one buffer over all leaves, returned
# as-is (no copy, no re-ordering).
"""
    _semquad_assemble_blocks(nt, cfg, su, sp, eta_fun, fx, fz, fd, pleaves)

Assemble the Stokes leaf blocks and merge them.  This entry point dispatches on
the geometry the space carries (`su.geom`) and forwards a **concrete** geometry
to the geometry-typed method below (GEOM_DESIGN §2.5: one dispatch at the
entry, no `sq.geom` read inside a kernel loop).  The box method is the
historical body, character for character; the mapped method precomputes the
leaf metrics and runs `_semquad_assemble_block_mapped!`.
"""
@noinline function _semquad_assemble_blocks(nt::Int, cfg::SemQuadAsmCfg,
                                  su::SemQuad, sp::Union{SemQuad,SemDGP},
                                  eta_fun::Function, fx::Function, fz::Function,
                                  fd::FEData, pleaves::Set{NTuple{3,Int}})
    return _semquad_assemble_blocks(su.geom, nt, cfg, su, sp, eta_fun, fx, fz,
                                    fd, pleaves)
end

# Historical box body, verbatim (`su.geom` is a CartesianBox; the geometry
# argument is not read by any arithmetic in this method).
@noinline function _semquad_assemble_blocks(::CartesianBox, nt::Int, cfg::SemQuadAsmCfg,
                                  su::SemQuad, sp::Union{SemQuad,SemDGP},
                                  eta_fun::Function, fx::Function, fz::Function,
                                  fd::FEData, pleaves::Set{NTuple{3,Int}},
                                  record_eta::Bool=false)
    nleaf = length(su.leaves)
    n = su.p + 1
    nv = n * n
    npq = _pressure_nloc(sp)
    Nu2 = 2 * su.N
    has_K = !cfg.mf_path
    has_geo = cfg.geo_u !== nothing
    has_dp = cfg.dp_u !== nothing
    has_eta = record_eta && has_K
    if nt <= 1
        buf = _semquad_asm_buf(nleaf, nv, npq, Nu2; has_K=has_K,
                               has_geo=has_geo, has_dp=has_dp,
                               nq=fd.nq, has_eta=has_eta)
        _semquad_assemble_block!(buf, cfg, su, sp, su.leaves, 1, nleaf,
                                 eta_fun, fx, fz, fd, pleaves)
        return (IK=buf.IK, JK=buf.JK, VK=buf.VK,
                IB=buf.IB, JB=buf.JB, VB=buf.VB,
                IG=buf.IG, JG=buf.JG, VG=buf.VG,
                IP=buf.IP, JP=buf.JP, VP=buf.VP,
                fv=buf.fv, etaq=buf.etaq)
    end
    bufs = Vector{SemQuadAsmBuf}(undef, nt)
    los = Vector{Int}(undef, nt)
    his = Vector{Int}(undef, nt)
    base, rem = divrem(nleaf, nt)
    off = 1
    for t in 1:nt
        cnt = base + (t <= rem ? 1 : 0)
        los[t] = off
        his[t] = off + cnt - 1
        off += cnt
        bufs[t] = _semquad_asm_buf(cnt, nv, npq, Nu2; has_K=has_K,
                                   has_geo=has_geo, has_dp=has_dp,
                                   nq=fd.nq, has_eta=has_eta)
    end
    ctx = current_context()
    Threads.@threads for t in 1:nt
        _with_ctx_if_custom(ctx) do
            _semquad_assemble_block!(bufs[t], cfg, su, sp, su.leaves, los[t],
                                     his[t], eta_fun, fx, fz, fd, pleaves)
        end
    end
    fv = zeros(Float64, Nu2)
    for t in 1:nt
        fv .+= bufs[t].fv
    end
    IK = has_K ? _semquad_concat_blocks([b.IK for b in bufs]) : Int[]
    JK = has_K ? _semquad_concat_blocks([b.JK for b in bufs]) : Int[]
    VK = has_K ? _semquad_concat_blocks([b.VK for b in bufs]) : Float64[]
    IB = _semquad_concat_blocks([b.IB for b in bufs])
    JB = _semquad_concat_blocks([b.JB for b in bufs])
    VB = _semquad_concat_blocks([b.VB for b in bufs])
    IG = has_geo ? _semquad_concat_blocks([b.IG for b in bufs]) : Int[]
    JG = has_geo ? _semquad_concat_blocks([b.JG for b in bufs]) : Int[]
    VG = has_geo ? _semquad_concat_blocks([b.VG for b in bufs]) : Float64[]
    IP = has_dp ? _semquad_concat_blocks([b.IP for b in bufs]) : Int[]
    JP = has_dp ? _semquad_concat_blocks([b.JP for b in bufs]) : Int[]
    VP = has_dp ? _semquad_concat_blocks([b.VP for b in bufs]) : Float64[]
    etaq = has_eta ? _semquad_concat_blocks([b.etaq for b in bufs]) : Float64[]
    return (IK=IK, JK=JK, VK=VK, IB=IB, JB=JB, VB=VB,
            IG=IG, JG=JG, VG=VG, IP=IP, JP=JP, VP=VP, fv=fv, etaq=etaq)
end

# Mapped body of the block assembler: the leaf metric is built once per leaf
# (serial, cold) and the leaf blocks only read it, so no map evaluation happens
# in the quadrature loops.  `Kgeo`/`Kp`/`elastic` are box-only in cut 2 and are
# refused before the assembly (see `_solve_semquad_stokes_var_core`), so the
# buffers for them are not created here.
@noinline function _semquad_assemble_blocks(g::AbstractGeometry, nt::Int,
                                  cfg::SemQuadAsmCfg,
                                  su::SemQuad, sp::Union{SemQuad,SemDGP},
                                  eta_fun::Function, fx::Function, fz::Function,
                                  fd::FEData, pleaves::Set{NTuple{3,Int}},
                                  record_eta::Bool=false)
    nleaf = length(su.leaves)
    n = su.p + 1
    nv = n * n
    npq = _pressure_nloc(sp)
    Nu2 = 2 * su.N
    has_K = !cfg.mf_path
    has_geo = cfg.geo_u !== nothing
    has_dp = cfg.dp_u !== nothing
    has_eta = record_eta && has_K
    is_axisym = g isa AxisymmetricShell
    table = _geom_cache(g, su, fd)
    lmvec = @atomic :acquire table.lm
    lmvec === nothing && (lmvec = _ensure_leaf_metrics!(table))
    metrics = if table.leaves == su.leaves
        lmvec::Vector{MappedLeafMetric}
    else
        MappedLeafMetric[lmvec[table.index[lf]] for lf in su.leaves]
    end
    if nt <= 1
        buf = _semquad_asm_buf(nleaf, nv, npq, Nu2; has_K=has_K,
                               has_geo=has_geo, has_dp=has_dp,
                               nq=fd.nq, has_eta=has_eta)
        _semquad_assemble_block_mapped!(buf, cfg, metrics, su, sp, su.leaves,
                                        1, nleaf, eta_fun, fx, fz, fd;
                                        is_axisym=is_axisym)
        return (IK=buf.IK, JK=buf.JK, VK=buf.VK,
                IB=buf.IB, JB=buf.JB, VB=buf.VB,
                IG=buf.IG, JG=buf.JG, VG=buf.VG,
                IP=buf.IP, JP=buf.JP, VP=buf.VP,
                fv=buf.fv, etaq=buf.etaq)
    end
    bufs = Vector{SemQuadAsmBuf}(undef, nt)
    los = Vector{Int}(undef, nt)
    his = Vector{Int}(undef, nt)
    base, rem = divrem(nleaf, nt)
    off = 1
    for t in 1:nt
        cnt = base + (t <= rem ? 1 : 0)
        los[t] = off
        his[t] = off + cnt - 1
        off += cnt
        bufs[t] = _semquad_asm_buf(cnt, nv, npq, Nu2; has_K=has_K,
                                   has_geo=has_geo, has_dp=has_dp,
                                   nq=fd.nq, has_eta=has_eta)
    end
    ctx = current_context()
    Threads.@threads for t in 1:nt
        _with_ctx_if_custom(ctx) do
            _semquad_assemble_block_mapped!(bufs[t], cfg, metrics, su, sp, su.leaves,
                                            los[t], his[t], eta_fun, fx, fz, fd;
                                            is_axisym=is_axisym)
        end
    end
    fv = zeros(Float64, Nu2)
    for t in 1:nt
        fv .+= bufs[t].fv
    end
    IK = has_K ? _semquad_concat_blocks([b.IK for b in bufs]) : Int[]
    JK = has_K ? _semquad_concat_blocks([b.JK for b in bufs]) : Int[]
    VK = has_K ? _semquad_concat_blocks([b.VK for b in bufs]) : Float64[]
    IB = _semquad_concat_blocks([b.IB for b in bufs])
    JB = _semquad_concat_blocks([b.JB for b in bufs])
    VB = _semquad_concat_blocks([b.VB for b in bufs])
    IG = has_geo ? _semquad_concat_blocks([b.IG for b in bufs]) : Int[]
    JG = has_geo ? _semquad_concat_blocks([b.JG for b in bufs]) : Int[]
    VG = has_geo ? _semquad_concat_blocks([b.VG for b in bufs]) : Float64[]
    IP = has_dp ? _semquad_concat_blocks([b.IP for b in bufs]) : Int[]
    JP = has_dp ? _semquad_concat_blocks([b.JP for b in bufs]) : Int[]
    VP = has_dp ? _semquad_concat_blocks([b.VP for b in bufs]) : Float64[]
    etaq = has_eta ? _semquad_concat_blocks([b.etaq for b in bufs]) : Float64[]
    return (IK=IK, JK=JK, VK=VK, IB=IB, JB=JB, VB=VB,
            IG=IG, JG=JG, VG=VG, IP=IP, JP=JP, VP=VP, fv=fv, etaq=etaq)
end

