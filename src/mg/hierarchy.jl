# Scalable Stokes solve on a quadtree forest: geometric multigrid for the
# velocity block + a pressure Schur block, used as a right preconditioner for
# GMRES on the reduced saddle system.
#
# The hierarchy is built by *coarsening the tree*, not by assuming a uniform
# grid: repeatedly merge every 2x2 quartet of same-level siblings, balance, and
# repeat.  Each coarse level keeps the same base cells and box, so every coarse
# leaf is a union of fine leaves.  Per level:
#   * A_k = C_k' K_k C_k from the production assembler (`assemble_only`), with
#     `C_k` the hanging-node + Dirichlet affine constraint of that tree;
#   * P_k = (fine free rows of the nodal interpolation) * C_{k-1}; a coarse
#     field evaluated on the fine tree lies in the fine constrained space by
#     construction (coarse leaves are unions of fine leaves), so selecting the
#     fine free rows is exact;
#   * V-cycle with 2+2 damped Jacobi (omega=2/3) and a Cholesky coarse solve.
#
# On a uniform 5x2 forest, p=2, eta=1, this gives a level-independent V-cycle
# factor of 0.33 and 55 GMRES iterations for the saddle (93k -> 371k dofs,
# 7.4 -> 21.5 s).  The non-uniform path is validated on wall-refined 2b trees
# in G153; it uses the same `P = free rows * Pnodal * C_coarse` construction as
# deal.II's global-coarsening multigrid (see out_julia/agent/RESEARCH...).
#
# The saddle is solved by right-preconditioned GMRES with a block-triangular
# preconditioner: MG velocity solve + pressure Schur solve (1/eta-weighted mass
# for low contrast, LSC commutator above 1000x, selected automatically).

const SEMQUAD_MG_CACHE = Dict{Any,Any}()

const _SEMQUAD_MG_NO_THREADS_WARNED = Ref(false)
const _SEMQUAD_MG_CLAMP_WARNED = Ref(false)

# Resolve the requested `mg_threads` against the actual Julia thread pool: 1 is
# the serial (bitwise, historical) path, a request larger than the pool falls
# back to the pool size and a single-threaded process warns once and stays
# serial. Same policy as `_semquad_asm_thread_count`.
function _semquad_mg_thread_count(mg_threads::Int)
    mg_threads >= 1 || throw(ArgumentError("mg_threads must be >= 1"))
    mg_threads == 1 && return 1
    nproc = Threads.nthreads()
    ctx = current_context()
    if nproc == 1
        if !ctx.mg_no_threads_warned[]
            ctx.mg_no_threads_warned[] = true
            @warn "mg_threads=$(mg_threads) requested, but Julia was started " *
                  "with 1 thread; falling back to the serial V-cycle. Start " *
                  "Julia with --threads=N (or JULIA_NUM_THREADS=N) for the " *
                  "threaded leaf-local V-cycle." maxlog=1
        end
        return 1
    end
    nt = min(mg_threads, nproc)
    if nt < mg_threads && !ctx.mg_clamp_warned[]
        ctx.mg_clamp_warned[] = true
        @warn "mg_threads=$(mg_threads) exceeds Threads.nthreads()=$(nproc); " *
              "using $nt leaf blocks" maxlog=1
    end
    return nt
end

"""
    LAST_SEMSTOKES_MG_PROFILE

Diagnostic `Ref{Tuple{Symbol,Float64}}` storing the resolved V-cycle smoothing
schedule `(schedule, omega)` of the most recently built multigrid hierarchy
(`schedule` is `:uniform` or `:taper` after `:auto` resolution; `(:none, NaN)`
before the first build).  Read-only diagnostic out-parameter (not thread-safe
across concurrent solves).
"""
const LAST_SEMSTOKES_MG_PROFILE = Ref{Tuple{Symbol,Float64}}((:none, NaN))

struct SemQuadMGGeom
    p::Int
    L::Int
    Lx::Float64
    nx0::Int
    ny0::Int
    bc::Symbol
    deviatoric::Bool
    geom::AbstractGeometry                      # the geometry every level lives on
    qts::Vector{Quadtree}                       # coarsest first, fine last
    sss::Vector{SemStokes}
    Cus::Vector{SparseMatrixCSC{Float64,Int}}   # full -> free per level
    Cuts::Vector{SparseMatrixCSC{Float64,Int}}  # transpose of Cus (free -> full)
    Ps::Vector{SparseMatrixCSC{Float64,Int}}    # reduced prolongation k -> k+1
    nfs::Vector{Int}
    free_rows::Vector{Vector{Int}}              # full rows that are free
    coarse_direct::Bool                         # coarsest level solved by a direct factorisation
end

"""
    SemQuadMG

One multigrid hierarchy.  `operator` selects how every level applies its
velocity operator:

* `:sparse` -- the rediscretised/Galerkin sparse `A[k]` (historical path, the
  default, bit-identical to before S3);
* `:matrixfree` -- `semquad_apply_Kred!` on the level's leaf-local operator
  (`mfops[k]`, `mfetas[k]`, `mfwork[k]`).  `A` is then **empty**: no velocity
  operator matrix exists anywhere in the hierarchy (MF-3).

`sc[k]`/`sr[k]` are per-level scratch vectors (residual and smoother residual)
so a V-cycle does not allocate on the large levels.

`threads`/`par` are the S5-2 threaded-V-cycle state: `threads == 1` is the
historical serial path (bitwise), `threads = n > 1` gives every level a
`SemQuadKPar` with `n` fixed contiguous leaf blocks.  The leaf-local work of the
matrix-free apply, the damped-Jacobi sweeps and the residual evaluation is then
spread over the Julia thread pool, but the scatter-adds stay in the serial
leaf order, so a threaded V-cycle is **bitwise identical** to the serial one
(G190).
"""
struct SemQuadMG
    geo::SemQuadMGGeom
    A::Vector{SparseMatrixCSC{Float64,Int}}
    D::Vector{Vector{Float64}}
    cA::Any
    cycles::Int
    pre::Vector{Int}
    post::Vector{Int}
    omega::Float64
    smoother::Symbol
    LF::Vector{Any}
    UF::Vector{Any}
    operator::Symbol
    mfops::Vector{AnySemQuadKOp}
    mfetas::Vector{SemQuadEtaLane}
    mfwork::Vector{Any}
    sc::Vector{Vector{Float64}}
    sr::Vector{Vector{Float64}}
    sy::Vector{Vector{Float64}}
    threads::Int
    par::Vector{Any}                 # SemQuadKPar per level (empty when threads == 1)
    Pts::Vector{Any}                 # transposed Ps per level (empty when threads == 1)
    rcs::Vector{Vector{Float64}}     # restriction output per level
    ecs::Vector{Vector{Float64}}     # coarse error per level
    pys::Vector{Vector{Float64}}     # prolongation output per level
    Kextra::Vector{SparseMatrixCSC{Float64,Int}}  # optional symmetric PSD extra operator (e.g. FSSA) per level for matrix-free path
    vanka::Vector{Any}               # optional SemQuadVankaLevel per level (empty unless smoother === :vanka)
    regions::Vector{SemQuadParRegion} # preallocated per-level worker regions (empty for legacy constructors)
    z_tmp::Vector{Float64}           # reusable multi-cycle fine correction scratch
    r_tmp::Vector{Float64}           # reusable multi-cycle fine residual scratch
end

# Legacy 24-, 25-, and 26-argument constructors keep direct callers/gates compatible.
SemQuadMG(geo, A, D, cA, cycles, pre, post, omega, smoother, LF, UF, operator,
          mfops, mfetas, mfwork, sc, sr, sy, threads, par, Pts, rcs, ecs, pys) =
    SemQuadMG(geo, A, D, cA, cycles, pre, post, omega, smoother, LF, UF,
              operator, mfops, mfetas, mfwork, sc, sr, sy, threads, par, Pts,
              rcs, ecs, pys, SparseMatrixCSC{Float64,Int}[], Any[],
              SemQuadParRegion[], zeros(Float64, geo.nfs[end]),
              zeros(Float64, geo.nfs[end]))
SemQuadMG(geo, A, D, cA, cycles, pre, post, omega, smoother, LF, UF, operator,
          mfops, mfetas, mfwork, sc, sr, sy, threads, par, Pts, rcs, ecs, pys,
          Kextra) =
    SemQuadMG(geo, A, D, cA, cycles, pre, post, omega, smoother, LF, UF,
              operator, mfops, mfetas, mfwork, sc, sr, sy, threads, par, Pts,
              rcs, ecs, pys, Kextra, Any[], SemQuadParRegion[],
              zeros(Float64, geo.nfs[end]), zeros(Float64, geo.nfs[end]))
SemQuadMG(geo, A, D, cA, cycles, pre, post, omega, smoother, LF, UF, operator,
          mfops, mfetas, mfwork, sc, sr, sy, threads, par, Pts, rcs, ecs, pys,
          Kextra, vanka) =
    SemQuadMG(geo, A, D, cA, cycles, pre, post, omega, smoother, LF, UF,
              operator, mfops, mfetas, mfwork, sc, sr, sy, threads, par, Pts,
              rcs, ecs, pys, Kextra, vanka, SemQuadParRegion[],
              zeros(Float64, geo.nfs[end]), zeros(Float64, geo.nfs[end]))

"""
    _mg_sweeps(v, nlev, what)

Normalise a pre/post smoothing specification to a `nlev`-vector: an `Int` means
the same number of sweeps on every level, a vector is read **coarse-first**
(`v[1]` is the coarsest level, `v[end]` the fine one, i.e. hierarchy order) and
must have one entry per level.
"""
function _mg_sweeps(v::Union{Integer,AbstractVector{<:Integer}}, nlev::Int,
                    what::AbstractString)
    if v isa Integer
        v >= 0 || throw(ArgumentError("MG $what sweeps must be >= 0"))
        return fill(Int(v), nlev)
    end
    length(v) == nlev ||
        throw(ArgumentError("MG $what sweeps has $(length(v)) entries, " *
                            "expected $nlev (one per level, coarse first)"))
    all(x -> x >= 0, v) ||
        throw(ArgumentError("MG $what sweeps must be >= 0"))
    return Int.(v)
end

"""
    _mg_smoothing_schedule(schedule, nlev, pre, post)

Per-level smoothing-sweep vectors of `make_semquad_mg`, **coarse first**
(`[1]` is the coarsest level, `[end]` the fine one).

* `:uniform` -- `pre` and `post` sweeps on every level (the historical V-cycle);
* `:taper` -- `1, 2, 2, 4, 4, 8, 8, ...` sweeps from the fine level down.  A
  smoothing sweep on the next coarser level costs ~1/1.7-4 of the finer one, so
  this spends the smoothing budget where it is cheapest.
"""
function _mg_smoothing_schedule(schedule::Symbol, nlev::Int, pre::Int,
                                post::Int)
    if schedule === :uniform
        return fill(pre, nlev), fill(post, nlev)
    elseif schedule === :taper
        # position from the fine level: k = 1 (fine) .. nlev (coarsest)
        v = Int[min(1 << (k ÷ 2), 8) for k in 1:nlev]
        return reverse(v), reverse(v)
    end
    throw(ArgumentError("MG smoothing schedule must be :uniform or :taper"))
end

"""
    _mg_smoothing_profile(smoothing, geo, omega) -> (schedule, omega, heavy)

Resolve `smoothing`/`omega` for the hierarchy `geo`.

`:auto` (the default) keeps the textbook uniform 2+2 schedule unless the
hierarchy is **top-heavy**, i.e. its finest coarsening step keeps more than half
of the fine-level dofs.  What a top-heavy hierarchy wants depends on the
polynomial degree: at p=2 (the production P1 tree) one extra uniform sweep is
the measured winner (uniform 3+3: 65 outer iterations against 84 for 2+2 and 90
for the taper), while at p>=4 an apply is 4-16x more expensive and the measured
front-loaded `:taper` schedule (8,8,... on the cheap levels) stays.  The
6-level F tree is not top-heavy at either p and keeps 2+2.  `raise` reports the
p=2/auto decision so `make_semquad_mg` can raise the default sweep count to 3
without overriding an explicit `pre`/`post`.

`omega=nothing` picks the damping that goes with the resolved schedule: 2/3 for
`:uniform`, 0.55 for `:taper`.
"""
function _mg_smoothing_profile(smoothing::Symbol, geo::SemQuadMGGeom,
                               omega::Union{Nothing,Float64})
    heavy = false
    raise = false
    sched = if smoothing === :auto
        nlev = length(geo.nfs)
        heavy = nlev >= 3 && geo.nfs[end - 1] > 0.5 * geo.nfs[end]
        if heavy && geo.p <= 2
            # p=2: the top-heavy production P1 hierarchy is cheapest with one
            # extra uniform sweep (65 iterations against 90 for the taper).
            raise = true
            :uniform
        elseif heavy
            # p>=4: one apply is 4-16x more expensive, so the measured
            # front-loaded taper (8,8,... on the cheap levels) stays.
            :taper
        else
            :uniform
        end
    else
        smoothing
    end
    om = omega === nothing ? (sched === :taper ? 0.55 : 2.0 / 3.0) : omega
    0.0 < om < 1.0 ||
        throw(ArgumentError("MG Jacobi damping omega must be in (0,1)"))
    return sched, om, raise
end
