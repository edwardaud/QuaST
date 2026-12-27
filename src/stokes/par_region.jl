# Shared fork/join parallel region (`SemQuadParRegion`), chunk range helpers,
# and row/transpose SpMV chunk kernels for matrix-free MG & Stokes applies.

@inline function _semquad_td_lo(n::Int, nc::Int, b::Int)
    return ((b - 1) * n) ÷ nc + 1
end
@inline function _semquad_td_hi(n::Int, nc::Int, b::Int)
    return (b * n) ÷ nc
end

"""
    SEMQUAD_MG_FORKS, SEMQUAD_MG_FORK_TASKS

Diagnostics for the threaded matrix-free path: `SEMQUAD_MG_FORKS` counts
fork/join regions (each one is a `@sync` + `@spawn` set, i.e. one task-creation
event) and `SEMQUAD_MG_FORK_TASKS` the worker tasks those regions created.  Both
stay 0 in a serial run.  A `Ref{Int}` increment is a few ns and does not
allocate, so the counters do not move the timings they are used to explain
(G223 pins the fork count of the consolidated path against the per-call one).
"""
const SEMQUAD_MG_FORKS = Ref(0)
const SEMQUAD_MG_FORK_TASKS = Ref(0)

"""
    _semquad_td_run!(f, nt, nchunks)

Run `f(c)` for `c in 1:nchunks` on **at most `nt`** worker tasks that pull the
chunk index from a shared counter, so the work is dynamically balanced over the
`nt` workers but never spread over the rest of the Julia pool.  `nt <= 1` runs
the chunks in order on the calling task (same values, no scheduling).
"""
function _semquad_td_run!(f::F, nt::Int, nchunks::Int) where {F}
    if nt <= 1 || nchunks <= 1
        for c in 1:nchunks
            f(c)
        end
        return nothing
    end
    ctx = current_context()
    ctx.mg_forks[] += 1
    ctx.mg_fork_tasks[] += nt
    counter = Threads.Atomic{Int}(0)
    Threads.@sync for _ in 1:nt
        Threads.@spawn _with_ctx_if_custom(ctx) do
            while true
                c = Threads.atomic_add!(counter, 1) + 1
                c > nchunks && break
                f(c)
            end
        end
    end
    return nothing
end


const SEMQUAD_MG_CHUNKS_PER_THREAD = 4


# ===========================================================================
# S6: one fork/join per level per sweep (`SemQuadParRegion`)
#
# `_semquad_td_run!` above forks and joins **per call**: `@sync` + `nt`
# `@spawn`s + one atomic hand-out cost 6-9 us regardless of the work.  On the
# levels above `SEMQUAD_MG_SERIAL_DOFS` a 6-level V-cycle still makes ~15 such
# calls (applies, Jacobi updates, subtracts, transfers) and pays that overhead
# for every one of them.
#
# A `SemQuadParRegion` keeps `nt-1` worker tasks alive for the *whole sequence*
# of parallel phases of one level block (one fork/join per region instead of one
# per call).  The calling task is worker 1: it publishes a phase, runs its own
# share of the chunks and then waits for the other workers to finish.  Between
# phases it runs the serial parts of the level (the sparse `Cu` products, the
# scatter) while the workers wait for the next phase.  The protocol is
#
#     coordinator (worker 1)              worker w = 2..nt
#     ----------------------              -----------------
#     publish(job, nc): job, nc, chunk=0, pub += 1
#     run chunks (dynamic hand-out)       wait pub > last (yield)
#     wait arrive == nt-1                 last = pub
#     arrive = 0                          run chunks (dynamic hand-out)
#                                         arrive += 1
#
# so a phase costs one atomic publish + one barrier instead of a task-creation
# region, and the chunk->worker assignment stays dynamic.  Which worker runs
# which chunk never changes an arithmetic result: every chunk of a phase writes
# only its own entries (or, for the apply, its own leaf columns, which are
# scattered serially in leaf order afterwards), and the *phase order* is exactly
# the call order of the per-call path.  The consolidated path is therefore
# bitwise identical to the per-call one (G223).
#
# `SEMQUAD_MG_PHASES` counts the phases executed (a diagnostic next to
# `SEMQUAD_MG_FORKS`).
const SEMQUAD_MG_PHASES = Ref(0)

"""
    SemQuadParRegion

Persistent worker set of the S6 consolidation; see the comment block above.
"""
mutable struct SemQuadParRegion
    nt::Int                      # workers, including the calling task (worker 1)
    _pad0::NTuple{7,Int}         # cache-line padding to prevent false sharing
    pub::Threads.Atomic{Int}     # phases published so far
    _pad1::NTuple{7,Int}
    arrive::Threads.Atomic{Int}  # workers that finished the current phase
    _pad2::NTuple{7,Int}
    stop::Threads.Atomic{Int}    # region over: the workers return
    _pad3::NTuple{7,Int}
    job::Base.RefValue{Any}      # current phase body, `f(c, w)`
    nc::Threads.Atomic{Int}      # chunks of the current phase
    _pad4::NTuple{7,Int}
    chunk::Threads.Atomic{Int}   # dynamic hand-out of the current phase
    _pad5::NTuple{7,Int}
    @atomic err::Any             # first exception a worker caught (re-thrown)
end

const _PAR_REGION_PAD = (0, 0, 0, 0, 0, 0, 0)

function SemQuadParRegion(nt::Int)
    return SemQuadParRegion(nt, _PAR_REGION_PAD,
                            Threads.Atomic{Int}(0), _PAR_REGION_PAD,
                            Threads.Atomic{Int}(0), _PAR_REGION_PAD,
                            Threads.Atomic{Int}(0), _PAR_REGION_PAD,
                            Ref{Any}(nothing),
                            Threads.Atomic{Int}(0), _PAR_REGION_PAD,
                            Threads.Atomic{Int}(0), _PAR_REGION_PAD,
                            nothing)
end

"""Chunk loop of one phase on worker `w` (a function barrier for `f`)."""
@inline function _semquad_phase_chunks!(f::F, r::SemQuadParRegion, nc::Int,
                                        w::Int) where {F}
    while true
        c = Threads.atomic_add!(r.chunk, 1) + 1
        c > nc && break
        f(c, w)
    end
    return nothing
end

"""Worker loop of a region: run every published phase, then return on `stop`."""
function _semquad_region_worker!(r::SemQuadParRegion, w::Int)
    last = 0
    # Spin briefly with CPU pause when every worker can hold its own OS thread;
    # when oversubscribed (including 1-thread unit tests like G223/G224),
    # yield immediately so co-scheduled workers make progress with zero waste.
    spin_max = (Threads.nthreads() >= r.nt && Threads.nthreads() > 1) ? 256 : 0
    while true
        spins = 0
        while (p = r.pub[]) == last
            r.stop[] != 0 && return nothing
            if spins < spin_max
                ccall(:jl_cpu_pause, Cvoid, ())
                spins += 1
            else
                yield()
            end
        end
        last = p
        # `pub` is incremented after `job`/`nc`/`chunk` are written (seq_cst),
        # so the phase data below is the one published with `last`.
        try
            _semquad_phase_chunks!(r.job[], r, r.nc[], w)
        catch err
            # Never leave the coordinator waiting for an arrival that will not
            # happen: record the first failure and still arrive.  The
            # coordinator re-throws it after the phase (G223 exercises this by
            # construction: a wrong worker/scratch pairing throws instead of
            # hanging).
            @atomicreplace r.err nothing => err
        end
        Threads.atomic_add!(r.arrive, 1)
    end
end

"""Run `body()` as worker 1 of `r`, with the region's workers alive."""
function _semquad_region_run!(body::F, r::SemQuadParRegion) where {F}
    if r.nt <= 1
        body()
        err1 = @atomic r.err
        err1 === nothing || throw(err1)
        return nothing
    end
    r.pub[] = 0                       # workers start with no phase seen
    r.arrive[] = 0
    r.stop[] = 0
    @atomic r.err = nothing
    ctx = current_context()
    ctx.mg_forks[] += 1
    ctx.mg_fork_tasks[] += r.nt - 1
    Threads.@sync begin
        for w in 2:r.nt
            Threads.@spawn _with_ctx_if_custom(ctx) do
                _semquad_region_worker!(r, w)
            end
        end
        try
            body()
        finally
            r.stop[] = 1
        end
    end
    r.job[] = nothing                 # do not keep the last phase's vectors alive
    err_end = @atomic r.err
    err_end === nothing || throw(err_end)
    return nothing
end

"""Publish `f(c, w)` over `nc` chunks as the next phase of `r` and run it."""
function _semquad_phase!(r::SemQuadParRegion, f::F, nc::Int) where {F}
    nc <= 0 && return nothing
    if nc == 1
        f(1, 1)
        return nothing
    end
    current_context().mg_phases[] += 1
    r.job[] = f
    r.nc[] = nc
    r.chunk[] = 0
    Threads.atomic_add!(r.pub, 1)
    try
        _semquad_phase_chunks!(f, r, nc, 1)
    catch err
        @atomicreplace r.err nothing => err
    end
    spin_max = (Threads.nthreads() >= r.nt && Threads.nthreads() > 1) ? 256 : 0
    spins = 0
    while r.arrive[] != r.nt - 1
        if spins < spin_max
            ccall(:jl_cpu_pause, Cvoid, ())
            spins += 1
        else
            yield()
        end
    end
    r.arrive[] = 0
    err_ph = @atomic r.err
    err_ph === nothing || throw(err_ph)
    return nothing
end

"""Number of chunks a vector op of length `n` uses on `nt` workers."""
@inline function _semquad_td_nchunks(n::Int, nt::Int)
    return clamp(SEMQUAD_MG_CHUNKS_PER_THREAD * nt, 1, n)
end


"""
    _semquad_spmv_row_chunk!(y, At, x, lo, hi)

`y[lo:hi]` of `y = A * x`, `A` given by its transposed CSC: row `i` is a dot
product over column `i` of `At`, accumulated in increasing column order of `A`
with the same `muladd`s as sparse `mul!` and starting from `0.0`.  Sparse `mul!`
starts every output entry from zero (`_rmul_or_fill!`), so assigning the
accumulated value is bitwise: the `1.0` `muladd` reproduces `mul!`'s
`tmp + C[i]` (the accumulator cannot be `-0.0` when it starts at `+0.0`).
"""
@inline function _semquad_spmv_row_chunk!(y::Vector{Float64},
                                          At::SparseMatrixCSC{Float64,Int},
                                          x::AbstractVector{Float64},
                                          lo::Int, hi::Int)
    @inbounds for i in lo:hi
        tmp = 0.0
        for k in nzrange(At, i)
            tmp = muladd(At.nzval[k], x[At.rowval[k]], tmp)
        end
        y[i] = muladd(tmp, 1.0, 0.0)
    end
    return nothing
end

"""
    _semquad_spmv_at_chunk!(y, A, x, lo, hi)

`y[lo:hi]` of `y = A' * x`: output entry `j` is the dot product over column `j`
of `A` in `nzrange` order, the same arithmetic as the `_At_or_Ac_mul_B!` kernel
`mul!` uses.  No fill is needed because every output entry is assigned.
"""
@inline function _semquad_spmv_at_chunk!(y::Vector{Float64},
                                         A::SparseMatrixCSC{Float64,Int},
                                         x::AbstractVector{Float64},
                                         lo::Int, hi::Int)
    @inbounds for j in lo:hi
        tmp = 0.0
        for k in nzrange(A, j)
            tmp = muladd(A.nzval[k], x[A.rowval[k]], tmp)
        end
        y[j] = muladd(tmp, 1.0, 0.0)
    end
    return nothing
end

"""
    _semquad_spmv_region!(y, At, x, nt, region)

`y .= A * x` split over the workers of an already open region, with `A` given by
its transposed CSC `At` (so each output row is one column dot product of `At`).
Rows are independent and `_semquad_spmv_row_chunk!` is the `mul!` arithmetic, so
the result is bitwise the sparse `mul!` (G224).  Every output entry is assigned,
so the phase needs no `fill!` first.
"""
function _semquad_spmv_region!(y::Vector{Float64},
                               At::SparseMatrixCSC{Float64,Int},
                               x::AbstractVector{Float64}, nt::Int,
                               region::SemQuadParRegion)
    n = length(y)
    nc = _semquad_td_nchunks(n, nt)
    _semquad_phase!(region,
                    (c, w) -> _semquad_spmv_row_chunk!(y, At, x,
                                                       _semquad_td_lo(n, nc, c),
                                                       _semquad_td_hi(n, nc, c)),
                    nc)
    return y
end

"""
    _semquad_spmv_at_region!(y, A, x, nt, region)

`y .= A' * x` split over the workers of an already open region: output entry `j`
is the dot product over column `j` of `A`, the `_At_or_Ac_mul_B!` arithmetic of
sparse `mul!` (G224).  Every output entry is assigned, so the phase needs no
`fill!` first.
"""
function _semquad_spmv_at_region!(y::Vector{Float64},
                                  A::SparseMatrixCSC{Float64,Int},
                                  x::AbstractVector{Float64}, nt::Int,
                                  region::SemQuadParRegion)
    n = length(y)
    nc = _semquad_td_nchunks(n, nt)
    _semquad_phase!(region,
                    (c, w) -> _semquad_spmv_at_chunk!(y, A, x,
                                                      _semquad_td_lo(n, nc, c),
                                                      _semquad_td_hi(n, nc, c)),
                    nc)
    return y
end
