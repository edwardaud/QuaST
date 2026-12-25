# Thermochemical composition fields via Lagrangian Particle-in-Cell (PIC)
# tracer particles on 2:1-balanced adaptive quadtrees (CartesianBox, AffineBox,
# CurvedBox, PolarAnnulus wedges and periodic rings).
#
# Reference formulations:
#   - van Keken et al. (1997, JGR 102:22477-22495): thermochemical Rayleigh-
#     Taylor benchmark and entrainment diagnostics.
#   - Tackley & King (2003, G3 4(4):1031): tracer-ratio and PIC methods for
#     thermochemical mantle convection.
#   - ASPECT (`source/particle/`): RK2/RK4 advection in physical coordinates
#     with per-particle cell hints, periodic seam wrapping, bounded
#     particle-to-grid projection, and AMR relocation / population control.

"""
    TracerSwarm

Lagrangian Particle-in-Cell (PIC) tracer swarm carrying `nfields >= 1`
compositional fields and optional particle-borne history variables on a QuaST
quadtree mesh (`CartesianBox` or any mapped `AbstractGeometry`, including
periodic `PolarAnnulus` rings).

Fields:
- `x::Vector{Float64}`, `y::Vector{Float64}`: physical particle coordinates.
- `C::Matrix{Float64}`: `nfields x nparticles` compositional values (column `k`
  holds all fields of particle `k`).
- `leaf::Vector{NTuple{3,Int}}`: cached owner leaf hint `(level, ix, iy)` for
  `O(1)` lookup during velocity evaluation and projection.
- `names::Vector{String}`: field names (length `nfields`).
- `chi::Union{Nothing,Vector{Float64}}`: optional particle-borne accumulated
  plastic strain weakening in `[0, 1]` (`nothing` unless enabled).
- `txx, tyy, txy::Union{Nothing,Vector{Float64}}`: optional particle-borne
  deviatoric Maxwell elastic stress components (`nothing` unless enabled).
- `w::Vector{Float64}`: strictly positive particle volume/area weights (sum
  over each leaf equals `leaf_measure(geom, sq, lf)` when seeded by
  [`init_tracers`](@ref); defaults to `ones(np)` when omitted).
"""
mutable struct TracerSwarm
    x::Vector{Float64}
    y::Vector{Float64}
    C::Matrix{Float64}
    leaf::Vector{NTuple{3,Int}}
    names::Vector{String}
    chi::Union{Nothing,Vector{Float64}}
    txx::Union{Nothing,Vector{Float64}}
    tyy::Union{Nothing,Vector{Float64}}
    txy::Union{Nothing,Vector{Float64}}
    w::Vector{Float64}
    function TracerSwarm(x::Vector{Float64}, y::Vector{Float64},
                         C::Matrix{Float64}, leaf::Vector{NTuple{3,Int}},
                         names::Vector{String},
                         chi::Union{Nothing,Vector{Float64}}=nothing,
                         txx::Union{Nothing,Vector{Float64}}=nothing,
                         tyy::Union{Nothing,Vector{Float64}}=nothing,
                         txy::Union{Nothing,Vector{Float64}}=nothing,
                         w::Union{Nothing,Vector{Float64}}=nothing)
        np = length(x)
        length(y) == np ||
            throw(ArgumentError("TracerSwarm: length(y) ($(length(y))) != length(x) ($np)"))
        size(C, 2) == np ||
            throw(ArgumentError("TracerSwarm: size(C, 2) ($(size(C, 2))) != length(x) ($np)"))
        size(C, 1) >= 1 ||
            throw(ArgumentError("TracerSwarm: must carry at least 1 compositional field"))
        length(leaf) == np ||
            throw(ArgumentError("TracerSwarm: length(leaf) ($(length(leaf))) != length(x) ($np)"))
        length(names) == size(C, 1) ||
            throw(ArgumentError("TracerSwarm: length(names) ($(length(names))) != nfields ($(size(C, 1)))"))
        if chi !== nothing && length(chi) != np
            throw(ArgumentError("TracerSwarm: length(chi) ($(length(chi))) != length(x) ($np)"))
        end
        has_any_tau = txx !== nothing || tyy !== nothing || txy !== nothing
        if has_any_tau
            (txx !== nothing && tyy !== nothing && txy !== nothing) ||
                throw(ArgumentError("TracerSwarm: txx, tyy, txy must all be provided or all be nothing"))
            (length(txx) == np && length(tyy) == np && length(txy) == np) ||
                throw(ArgumentError("TracerSwarm: stress history lengths must match length(x) ($np)"))
        end
        w_vec = if w === nothing
            ones(Float64, np)
        else
            length(w) == np ||
                throw(ArgumentError("TracerSwarm: length(w) ($(length(w))) != length(x) ($np)"))
            @inbounds for k in 1:np
                (isfinite(w[k]) && w[k] > 0.0) ||
                    throw(ArgumentError("TracerSwarm: particle weight w[$k] = $(w[k]) must be finite and > 0"))
            end
            w
        end
        return new(x, y, C, leaf, names, chi, txx, tyy, txy, w_vec)
    end
end

Base.length(s::TracerSwarm) = length(s.x)
Base.copy(s::TracerSwarm) = TracerSwarm(
    copy(s.x), copy(s.y), copy(s.C), copy(s.leaf), copy(s.names),
    s.chi === nothing ? nothing : copy(s.chi),
    s.txx === nothing ? nothing : copy(s.txx),
    s.tyy === nothing ? nothing : copy(s.tyy),
    s.txy === nothing ? nothing : copy(s.txy),
    copy(s.w))

# Compute a clean (nx, ny) sub-grid factorization of `per_leaf` for stratified
# particle seeding inside each reference square [-1, 1]^2.
function _tracer_subgrid_dims(per_leaf::Int)
    per_leaf >= 1 || throw(ArgumentError("per_leaf must be >= 1, got $per_leaf"))
    nx = isqrt(per_leaf)
    while nx > 1 && per_leaf % nx != 0
        nx -= 1
    end
    ny = div(per_leaf, nx)
    return (nx, ny)
end

# Write one scalar or tuple/vector return value of `init_fun(x, y)` into column
# `k` of `C` with explicit bounds/finiteness validation.
@inline function _store_particle_comp!(C::Matrix{Float64}, k::Int, val,
                                       nfields::Int)
    if nfields == 1 && val isa Real
        v = Float64(val)
        isfinite(v) || throw(ArgumentError("init_fun returned non-finite value $v"))
        @inbounds C[1, k] = v
        return
    end
    length(val) == nfields ||
        throw(ArgumentError("init_fun returned $(length(val)) values, expected nfields=$nfields"))
    @inbounds for m in 1:nfields
        v = Float64(val[m])
        isfinite(v) || throw(ArgumentError("init_fun returned non-finite value $v for field $m"))
        C[m, k] = v
    end
    return
end

"""
    init_tracers(sq, init_fun; per_leaf=16, nfields=1, names=nothing,
                 placement=:jittered, seed=42, track_chi=false,
                 track_stress=false, chi0=0.0) -> TracerSwarm

Seed a [`TracerSwarm`](@ref) over all leaves of `sq` (box or mapped geometry).

Each leaf receives `per_leaf` particles placed on a stratified sub-grid in
reference coordinates `[-1, 1]^2` (`placement = :regular` for sub-cell centres,
or `:jittered` for deterministic seeded jitter using `Random.Xoshiro(seed)`).
`init_fun(x, y)` returns a scalar `Real` when `nfields == 1`, or an indexable
collection of length `nfields` when `nfields > 1`.

Setting `track_chi = true` allocates particle-borne plastic strain weakening
initialised to `chi0 in [0, 1]`; `track_stress = true` allocates particle-borne
deviatoric Maxwell stress arrays `(txx, tyy, txy)` initialised to zero.
"""
function init_tracers(sq::SemQuad, init_fun::Function;
                      per_leaf::Int=16, nfields::Int=1,
                      names::Union{Nothing,Vector{String}}=nothing,
                      placement::Symbol=:jittered, seed::Int=42,
                      track_chi::Bool=false, track_stress::Bool=false,
                      chi0::Real=0.0)
    nfields >= 1 || throw(ArgumentError("nfields must be >= 1, got $nfields"))
    placement in (:jittered, :regular) ||
        throw(ArgumentError("placement must be :jittered or :regular, got :$placement"))
    (isfinite(chi0) && 0.0 <= chi0 <= 1.0) ||
        throw(ArgumentError("chi0 must be in [0, 1], got $chi0"))
    fnames = names === nothing ? ["C$i" for i in 1:nfields] : copy(names)
    length(fnames) == nfields ||
        throw(ArgumentError("length(names) ($(length(fnames))) must match nfields ($nfields)"))
    nx, ny = _tracer_subgrid_dims(per_leaf)
    nleaf = length(sq.leaves)
    np = nleaf * per_leaf
    px = Vector{Float64}(undef, np)
    py = Vector{Float64}(undef, np)
    pC = Matrix{Float64}(undef, nfields, np)
    pleaf = Vector{NTuple{3,Int}}(undef, np)
    pw = Vector{Float64}(undef, np)
    rng = Random.Xoshiro(seed)
    g = sq.geom
    const_jac = (g isa CartesianBox || g isa AffineBox)
    dxi = 2.0 / nx
    deta = 2.0 / ny
    hxi = 0.5 * dxi
    heta = 0.5 * deta
    g2 = 1.0 / sqrt(3.0)
    idx = 0
    for lf in sq.leaves
        lmeas = leaf_measure(g, sq, lf)
        idx0 = idx + 1
        wsum_leaf = 0.0
        for j in 1:ny, i in 1:nx
            idx += 1
            xic = -1.0 + (i - 0.5) * dxi
            etac = -1.0 + (j - 0.5) * deta
            xi = xic
            eta = etac
            if placement === :jittered
                xi += (rand(rng) - 0.5) * 0.8 * dxi
                eta += (rand(rng) - 0.5) * 0.8 * deta
            end
            x, y = element_map(g, sq, lf, xi, eta)
            wsub = if const_jac
                lmeas / per_leaf
            else
                # 2x2 Gauss-Legendre sub-cell physical measure (includes 2*pi*R on AxisymmetricShell)
                s = 0.0
                for sb in (-g2, g2), sa in (-g2, g2)
                    xiq = xic + sa * hxi
                    etaq = etac + sb * heta
                    xq, yq = element_map(g, sq, lf, xiq, etaq)
                    _, detJ = element_jacobian(g, sq, lf, xiq, etaq)
                    s += abs(detJ) * measure_weight(g, xq, yq)
                end
                s * hxi * heta
            end
            @inbounds begin
                px[idx] = x
                py[idx] = y
                pleaf[idx] = lf
                pw[idx] = wsub
            end
            wsum_leaf += wsub
            _store_particle_comp!(pC, idx, init_fun(x, y), nfields)
        end
        if !const_jac && wsum_leaf > 0.0 && lmeas > 0.0
            sc = lmeas / wsum_leaf
            @inbounds for k in idx0:idx
                pw[k] *= sc
            end
        elseif !(wsum_leaf > 0.0)
            wdef = lmeas > 0.0 ? (lmeas / per_leaf) : 1.0
            @inbounds for k in idx0:idx
                pw[k] = wdef
            end
        end
    end
    pchi = track_chi ? fill(Float64(chi0), np) : nothing
    ptxx = track_stress ? zeros(Float64, np) : nothing
    ptyy = track_stress ? zeros(Float64, np) : nothing
    ptxy = track_stress ? zeros(Float64, np) : nothing
    return TracerSwarm(px, py, pC, pleaf, fnames, pchi, ptxx, ptyy, ptxy, pw)
end
