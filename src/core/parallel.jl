# Threading utilities shared by the leaf-blocked assembly loops (S4 stage 1).
# ---------------------------------------------------------------------------
# S4 stage 1: helpers shared by the threaded leaf assembly loops (Stokes in
# `stokes/assembly_var.jl` and energy here).  The threaded paths split the leaves into
# fixed contiguous blocks and concatenate the per-block COO buffers in block
# order, which keeps them deterministic run to run.
# ---------------------------------------------------------------------------

# Concatenate per-block buffers in block order (single allocation per array).
function _semquad_concat_blocks(parts::Vector{<:AbstractVector})
    T = eltype(parts[1])
    n = 0
    for p in parts
        n += length(p)
    end
    out = Vector{T}(undef, n)
    off = 1
    for p in parts
        m = length(p)
        copyto!(out, off, p, 1, m)
        off += m
    end
    return out
end

const _SEMQUAD_ASM_NO_THREADS_WARNED = Ref(false)
const _SEMQUAD_ASM_CLAMP_WARNED = Ref(false)

# Resolve the requested `assemble_threads` against the actual number of Julia
# threads.  1 stays 1 (the serial, bit-identical path); a request larger than
# the pool falls back to the pool size and a single-threaded process warns once
# and stays serial.
function _semquad_asm_thread_count(assemble_threads::Int)
    assemble_threads >= 1 ||
        throw(ArgumentError("assemble_threads must be >= 1"))
    assemble_threads == 1 && return 1
    nproc = Threads.nthreads()
    ctx = current_context()
    if nproc == 1
        if !ctx.asm_no_threads_warned[]
            ctx.asm_no_threads_warned[] = true
            @warn "assemble_threads=$(assemble_threads) requested, but Julia " *
                  "was started with 1 thread; falling back to serial assembly. " *
                  "Start Julia with --threads=N (or JULIA_NUM_THREADS=N) for " *
                  "leaf-level parallel assembly." maxlog=1
        end
        return 1
    end
    nt = min(assemble_threads, nproc)
    if nt < assemble_threads && !ctx.asm_clamp_warned[]
        ctx.asm_clamp_warned[] = true
        @warn "assemble_threads=$(assemble_threads) exceeds " *
              "Threads.nthreads()=$(nproc); using $nt blocks" maxlog=1
    end
    return nt
end

# ---------------------------------------------------------------------------
# Stage W5.3: Shared deterministic shared-memory partitioning utilities.
# All helpers resolve `nthreads` against `Threads.nthreads()`, preserve the
# exact serial path at `nt == 1`, and propagate the caller's `SolverContext`
# (`_with_ctx_if_custom`, G300) into every worker task.
# ---------------------------------------------------------------------------

@inline function _par_thread_count(nthreads::Int, nwork::Int)
    nthreads >= 1 || throw(ArgumentError("nthreads must be >= 1, got $nthreads"))
    (nthreads == 1 || nwork <= 1) && return 1
    nt = min(nthreads, Threads.nthreads(), nwork)
    return nt <= 1 ? 1 : nt
end

"""
    _par_chunks(n::Int, nt::Int) -> Vector{UnitRange{Int}}

Partition `1:n` into `nt` contiguous deterministic index ranges differing in
length by at most 1.
"""
function _par_chunks(n::Int, nt::Int)
    k = max(1, min(nt, max(n, 1)))
    out = Vector{UnitRange{Int}}(undef, k)
    base, rem = divrem(n, k)
    off = 1
    @inbounds for b in 1:k
        cnt = base + (b <= rem ? 1 : 0)
        out[b] = off:(off + cnt - 1)
        off += cnt
    end
    return out
end

"""
    _par_for_chunks!(f, n::Int, nthreads::Int)

Execute `f(b::Int, rng::UnitRange{Int})` across deterministic contiguous chunks
of `1:n` using up to `nthreads` Julia threads, wrapping every worker in
`_with_ctx_if_custom(ctx)` (`G300`).  When the effective thread count is `1`,
calls `f(1, 1:n)` directly on the caller's thread with zero task overhead.
"""
function _par_for_chunks!(f, n::Int, nthreads::Int)
    n <= 0 && return nothing
    nt = _par_thread_count(nthreads, n)
    if nt <= 1
        f(1, 1:n)
        return nothing
    end
    chunks = _par_chunks(n, nt)
    ctx = current_context()
    # Composable dynamic task fan-out (`V3-P2-08(b)`): avoids `Threads.@threads :static`
    # nesting/threadpool restrictions while running identical deterministic chunk
    # partitions `(b, chunks[b])` with chunk 1 inline on the caller task.
    Threads.@sync begin
        for b in 2:nt
            let b = b, rng = chunks[b]
                Threads.@spawn _with_ctx_if_custom(ctx) do
                    f(b, rng)
                end
            end
        end
        f(1, chunks[1])
    end
    return nothing
end


