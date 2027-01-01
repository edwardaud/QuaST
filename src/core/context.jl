# Reentrant per-solve context (`SolverContext`) isolating all 59 mutable
# process-level caches, scratch pools, runtime tuning switches, one-shot
# warning flags, and diagnostic out-parameter Refs.
#
# Design invariants:
#   1. Zero-overhead default path: `DEFAULT_CONTEXT` aliases the exact existing
#      module-level Refs/Dicts/structs (`===`) so 100% of historical callers,
#      Tier-4 Ref observers, cache inspection functions, and bitwise anchors
#      remain completely unchanged and bit-identical.
#   2. Fast-path lookup: `_ACTIVE_CUSTOM_CONTEXTS[] == 0` short-circuits
#      `current_context()` directly to `DEFAULT_CONTEXT` with a single atomic
#      load (no `task_local_storage()` hash lookup when no custom context is
#      active).
#   3. Full concurrent isolation: `with_solver_context(ctx) do ... end` binds a
#      private `SolverContext` to the current Julia Task (and internal
#      `Threads.@threads` assembly/BFBT blocks propagate `ctx` to worker tasks),
#      eliminating every inter-task and intra-solve race across concurrent
#      `Threads.@spawn` parameter sweeps.

"""
    SolverContext(; mg_level_cache, mg_serial_dofs, mg_region,
                    mg_region_transfer, mg_region_cu, mg_eta_lanes)

Isolated, reentrant execution context owning private copies of all QuaST
mutable caches, scratch workspaces, tuning switches, one-shot warning flags,
and diagnostic out-parameter `Ref`s.

Use [`with_solver_context`](@ref) (or pass `context = SolverContext()` to
[`run_semquad_simulation`](@ref)) to run independent simulations concurrently
across `Threads.@spawn` tasks without cache races or diagnostic
cross-contamination.  Outside [`with_solver_context`](@ref),
[`current_context`](@ref) returns `QuaST.DEFAULT_CONTEXT`, which aliases the
historical module-level `Ref`s and caches for 100% backward compatibility.

Call [`reset_solver_context!`](@ref) to clear cached tables and reset counters
between runs reusing the same context.
"""
mutable struct SolverContext
    # --- (A) Caches & reusable scratch pools (11 + 2 locks) -----------------
    geom_cache::Dict{GeometryCacheKey,GeometryCacheEntry}
    geom_cache_last::_AtomicCacheLast
    geom_lock::ReentrantLock
    logical_face_pair_cache::Dict{Any,Vector{FacePair}}
    logical_face_lock::ReentrantLock
    local_balance::LocalBalance
    mg_cache::Dict{Any,Any}
    pressure_cache::Base.RefValue{Union{Nothing,SemQuadPressureCache}}
    pressure_cache_adj::Base.RefValue{Union{Nothing,SemQuadPressureCache}}
    energy_buf_cache::Dict{Int,Vector{SemQuadEnergyBuf}}
    energy_buf_used::Base.RefValue{Int}
    stale_saddle::Base.RefValue{Union{Nothing,StaleSaddle}}
    kop_cache::Dict{Any,AnySemQuadKOp}
    fgmres_work::Base.RefValue{Any}
    fgmres_outer_work::Base.RefValue{Any}
    saddle_work::Base.RefValue{Any}

    # --- (B) Runtime tuning switches (6) ------------------------------------
    mg_level_cache::Base.RefValue{Bool}
    mg_serial_dofs::Base.RefValue{Int}
    mg_region::Base.RefValue{Bool}
    mg_region_transfer::Base.RefValue{Bool}
    mg_region_cu::Base.RefValue{Bool}
    mg_eta_lanes::Base.RefValue{Bool}

    # --- (C) One-shot warning flags (5) -------------------------------------
    asm_no_threads_warned::Base.RefValue{Bool}
    asm_clamp_warned::Base.RefValue{Bool}
    mg_no_threads_warned::Base.RefValue{Bool}
    mg_clamp_warned::Base.RefValue{Bool}
    auto_serial_warned::Base.RefValue{Bool}

    # --- (D) Diagnostic out-parameters, counters & stats (37) ---------------
    last_amr_stats::typeof(LAST_AMR_STATS)
    last_budget_pass::typeof(LAST_BUDGET_PASS)
    last_amr_balanced::typeof(LAST_AMR_BALANCED)
    last_mirror_close::typeof(LAST_MIRROR_CLOSE)
    step_profile::Base.RefValue{Any}
    pic_diag::Base.RefValue{Any}
    eta_clamp::Threads.Atomic{Int}
    eta_calls::Threads.Atomic{Int}
    last_mg_profile::Base.RefValue{Tuple{Symbol,Float64}}
    mg_level_stats::SemQuadMGLevelStats
    pressure_builds::Base.RefValue{Int}
    pressure_reuses::Base.RefValue{Int}
    last_pressure_reused::Base.RefValue{Bool}
    last_pressure_jump::Base.RefValue{Float64}
    last_pressure_mode::Base.RefValue{Symbol}
    mg_phases::Base.RefValue{Int}
    last_lagged_iters::Base.RefValue{Int}
    last_lagged_refactor::Base.RefValue{Bool}
    lagged_refactors::Base.RefValue{Int}
    mg_forks::Base.RefValue{Int}
    mg_fork_tasks::Base.RefValue{Int}
    last_auto_choice::typeof(LAST_SEMSTOKES_AUTO_CHOICE)
    last_auto_fallback::typeof(LAST_AUTO_FALLBACK)
    # 14 stokes/state.jl Refs
    last_residual::Base.RefValue{Float64}
    last_schur_iters::Base.RefValue{Int}
    last_vel_cg_iters::Base.RefValue{Int}
    last_regularized::Base.RefValue{Bool}
    last_pressure_gauge::Base.RefValue{Any}
    last_rotation_gauge::Base.RefValue{Any}
    last_rotation_shift::Base.RefValue{Float64}
    last_resid_split::typeof(LAST_SEMSTOKES_RESID_SPLIT)
    last_shift::Base.RefValue{Float64}
    last_refine_iters::Base.RefValue{Int}
    last_ladder::Base.RefValue{Any}
    last_ladder_phase::Base.RefValue{Any}
    last_scaled::Base.RefValue{Int}
    k_assemblies::Base.RefValue{Int}
end

# Construct a brand-new, fully isolated SolverContext (zero aliasing with
# DEFAULT_CONTEXT).  Tuning switches default to the current global values.
function SolverContext(;
                       mg_level_cache::Bool=SEMQUAD_MG_LEVEL_CACHE[],
                       mg_serial_dofs::Int=SEMQUAD_MG_SERIAL_DOFS[],
                       mg_region::Bool=SEMQUAD_MG_REGION[],
                       mg_region_transfer::Bool=SEMQUAD_MG_REGION_TRANSFER[],
                       mg_region_cu::Bool=SEMQUAD_MG_REGION_CU[],
                       mg_eta_lanes::Bool=SEMQUAD_MG_ETA_LANES[])
    return SolverContext(
        # (A) Caches & scratch pools
        Dict{GeometryCacheKey,GeometryCacheEntry}(),
        _AtomicCacheLast(nothing),
        ReentrantLock(),
        Dict{Any,Vector{FacePair}}(),
        ReentrantLock(),
        LocalBalance(),
        Dict{Any,Any}(),
        Ref{Union{Nothing,SemQuadPressureCache}}(nothing),
        Ref{Union{Nothing,SemQuadPressureCache}}(nothing),
        Dict{Int,Vector{SemQuadEnergyBuf}}(),
        Ref(0),
        Ref{Union{Nothing,StaleSaddle}}(nothing),
        Dict{Any,AnySemQuadKOp}(),
        Ref{Any}(nothing),
        Ref{Any}(nothing),
        Ref{Any}(nothing),
        # (B) Tuning switches
        Ref(mg_level_cache),
        Ref(mg_serial_dofs),
        Ref(mg_region),
        Ref(mg_region_transfer),
        Ref(mg_region_cu),
        Ref(mg_eta_lanes),
        # (C) One-shot warning flags
        Ref(false),
        Ref(false),
        Ref(false),
        Ref(false),
        Ref(false),
        # (D) Diagnostics & counters
        Ref(_RUN_DIAGNOSTICS_INITIAL.amr_stats),
        Ref((merged=0, scans=0, guard=0, reached=true, capped=false,
             splits=0, tests=0, local_capped=false, entry_21=true,
             unsplittable=0)),
        Ref(_RUN_DIAGNOSTICS_INITIAL.amr_balanced),
        Ref((refined=0, ok=true, rounds=0, capped=false)),
        Ref{Any}(nothing),
        Ref{Any}(nothing),
        Threads.Atomic{Int}(0),
        Threads.Atomic{Int}(0),
        Ref{Tuple{Symbol,Float64}}((:none, NaN)),
        SemQuadMGLevelStats(0, 0, 0, 0, Int[], Int[], 0.0, 0.0),
        Ref(0),
        Ref(0),
        Ref(false),
        Ref(0.0),
        Ref(:none),
        Ref(0),
        Ref(0),
        Ref(false),
        Ref(0),
        Ref(0),
        Ref(0),
        Ref(_SEMSTOKES_AUTO_CHOICE_NONE),
        Ref((count=0, last_reason="")),
        Ref(0.0),
        Ref(0),
        Ref(0),
        Ref(false),
        Ref{Any}(nothing),
        Ref{Any}(:none),
        Ref(0.0),
        Ref((vel=0.0, div=0.0)),
        Ref(0.0),
        Ref(0),
        Ref{Any}(nothing),
        Ref{Any}(nothing),
        Ref(0),
        Ref(0),
    )
end

# The process-default context: aliases every existing module-level singleton
# and Tier-4 diagnostic Ref so single-threaded callers observe zero change.
const DEFAULT_CONTEXT = SolverContext(
    SEMQUAD_GEOM_CACHE,
    SEMQUAD_GEOM_CACHE_LAST,
    ReentrantLock(),
    LOGICAL_FACE_PAIR_CACHE,
    ReentrantLock(),
    LOCAL_BALANCE,
    SEMQUAD_MG_CACHE,
    SEMQUAD_PRESSURE_CACHE,
    SEMQUAD_PRESSURE_CACHE_ADJ,
    _SEMQUAD_ENERGY_BUF_CACHE,
    _SEMQUAD_ENERGY_BUF_USED,
    STALE_SADDLE,
    SEMQUAD_KOP_CACHE,
    SEMQUAD_FGMRES_WORK,
    SEMQUAD_FGMRES_OUTER_WORK,
    SEMQUAD_SADDLE_WORK,
    SEMQUAD_MG_LEVEL_CACHE,
    SEMQUAD_MG_SERIAL_DOFS,
    SEMQUAD_MG_REGION,
    SEMQUAD_MG_REGION_TRANSFER,
    SEMQUAD_MG_REGION_CU,
    SEMQUAD_MG_ETA_LANES,
    _SEMQUAD_ASM_NO_THREADS_WARNED,
    _SEMQUAD_ASM_CLAMP_WARNED,
    _SEMQUAD_MG_NO_THREADS_WARNED,
    _SEMQUAD_MG_CLAMP_WARNED,
    _SEMQUAD_AUTO_SERIAL_WARNED,
    LAST_AMR_STATS,
    LAST_BUDGET_PASS,
    LAST_AMR_BALANCED,
    LAST_MIRROR_CLOSE,
    SEMQUAD_STEP_PROFILE,
    SEMQUAD_PIC_DIAG,
    _SEMQUAD_ETA_CLAMP,
    _SEMQUAD_ETA_CALLS,
    LAST_SEMSTOKES_MG_PROFILE,
    SEMQUAD_MG_LEVEL_STATS,
    SEMSTOKES_PRESSURE_BUILDS,
    SEMSTOKES_PRESSURE_REUSES,
    LAST_SEMSTOKES_PRESSURE_REUSED,
    LAST_SEMSTOKES_PRESSURE_JUMP,
    LAST_SEMSTOKES_PRESSURE_MODE,
    SEMQUAD_MG_PHASES,
    LAST_SEMSTOKES_LAGGED_ITERS,
    LAST_SEMSTOKES_LAGGED_REFACTOR,
    SEMSTOKES_LAGGED_REFACTORS,
    SEMQUAD_MG_FORKS,
    SEMQUAD_MG_FORK_TASKS,
    LAST_SEMSTOKES_AUTO_CHOICE,
    LAST_AUTO_FALLBACK,
    LAST_SEMSTOKES_RESIDUAL,
    LAST_SEMSTOKES_SCHUR_ITERS,
    LAST_SEMSTOKES_VEL_CG_ITERS,
    LAST_SEMSTOKES_REGULARIZED,
    LAST_SEMSTOKES_PRESSURE_GAUGE,
    LAST_SEMSTOKES_ROTATION_GAUGE,
    LAST_SEMSTOKES_ROTATION_SHIFT,
    LAST_SEMSTOKES_RESID_SPLIT,
    LAST_SEMSTOKES_SHIFT,
    LAST_SEMSTOKES_REFINE_ITERS,
    LAST_SEMSTOKES_LADDER,
    LAST_SEMSTOKES_LADDER_PHASE,
    LAST_SEMSTOKES_SCALED,
    SEMSTOKES_K_ASSEMBLIES,
)

const _ACTIVE_CUSTOM_CONTEXTS = Threads.Atomic{Int}(0)
const _SOLVER_CONTEXT_KEY = :quast_solver_context

"""
    current_context() -> SolverContext

Return the [`SolverContext`](@ref) bound to the current Julia task (via
[`with_solver_context`](@ref)), or `QuaST.DEFAULT_CONTEXT` when no custom
context is active.
"""
@inline function current_context()::SolverContext
    _ACTIVE_CUSTOM_CONTEXTS[] == 0 && return DEFAULT_CONTEXT
    return get(task_local_storage(), _SOLVER_CONTEXT_KEY, DEFAULT_CONTEXT)::SolverContext
end

"""
    with_solver_context(f, ctx::SolverContext=SolverContext())

Execute `f()` with `ctx` bound as the active [`SolverContext`](@ref) for the
current task (restoring any outer context on return or exception).  Nested
calls and concurrent `Threads.@spawn` tasks each maintain their own isolated
caches, scratch buffers, and diagnostic `Ref`s.
"""
function with_solver_context(f::F, ctx::SolverContext=SolverContext()) where {F}
    tls = task_local_storage()
    prev = get(tls, _SOLVER_CONTEXT_KEY, nothing)
    Threads.atomic_add!(_ACTIVE_CUSTOM_CONTEXTS, 1)
    tls[_SOLVER_CONTEXT_KEY] = ctx
    try
        return f()
    finally
        if prev === nothing
            delete!(tls, _SOLVER_CONTEXT_KEY)
        else
            tls[_SOLVER_CONTEXT_KEY] = prev
        end
        Threads.atomic_sub!(_ACTIVE_CUSTOM_CONTEXTS, 1)
    end
end

# Propagate a custom context into worker blocks of intra-solve `Threads.@threads`
# loops with zero overhead on the default single-context path.
@inline function _with_ctx_if_custom(f::F, ctx::SolverContext) where {F}
    ctx === DEFAULT_CONTEXT && return f()
    return with_solver_context(f, ctx)
end

"""
    reset_solver_context!(ctx::SolverContext=current_context()) -> ctx

Clear all cached geometry, face-pair, multigrid, pressure, energy-buffer,
lagged-saddle, matrix-free `KOp`, and FGMRES workspaces owned by `ctx`, and
reset its cumulative counters and diagnostic stats to their initial values.
"""
function reset_solver_context!(ctx::SolverContext=current_context())
    lock(ctx.geom_lock) do
        empty!(ctx.geom_cache)
        ctx.geom_cache_last[] = nothing
    end
    lock(ctx.logical_face_lock) do
        empty!(ctx.logical_face_pair_cache)
    end
    empty!(ctx.mg_cache)
    ctx.pressure_cache[] = nothing
    ctx.pressure_cache_adj[] = nothing
    empty!(ctx.energy_buf_cache)
    ctx.energy_buf_used[] = 0
    ctx.stale_saddle[] = nothing
    empty!(ctx.kop_cache)
    ctx.fgmres_work[] = nothing
    ctx.fgmres_outer_work[] = nothing
    ctx.saddle_work[] = nothing
    lb = ctx.local_balance
    empty!(lb.queue)
    fill!(lb.queued, false)
    lb.head = 1
    empty!(lb.nbs)
    empty!(lb.parents)
    lb.ntests = 0
    lb.nsplits = 0
    lb.unsplittable = 0
    lb.capped = false

    # Reset one-shot warning flags and AMR diagnostic Refs (`V5-P2-13`)
    ctx.asm_no_threads_warned[] = false
    ctx.asm_clamp_warned[] = false
    ctx.mg_no_threads_warned[] = false
    ctx.mg_clamp_warned[] = false
    ctx.auto_serial_warned[] = false
    ctx.last_amr_stats[] = _RUN_DIAGNOSTICS_INITIAL.amr_stats
    ctx.last_budget_pass[] = (merged=0, scans=0, guard=0, reached=true,
                              capped=false, splits=0, tests=0,
                              local_capped=false, entry_21=true,
                              unsplittable=0)
    ctx.last_amr_balanced[] = _RUN_DIAGNOSTICS_INITIAL.amr_balanced
    ctx.last_mirror_close[] = (refined=0, ok=true, rounds=0, capped=false)

    ctx.step_profile[] = nothing
    ctx.pic_diag[] = nothing
    ctx.eta_clamp[] = 0
    ctx.eta_calls[] = 0
    ctx.last_mg_profile[] = (:none, NaN)
    s = ctx.mg_level_stats
    s.builds = 0
    s.hits = 0
    s.misses = 0
    s.prolongations = 0
    empty!(s.last_rebuilt)
    empty!(s.last_reused)
    s.last_build_s = 0.0
    s.total_build_s = 0.0
    ctx.pressure_builds[] = 0
    ctx.pressure_reuses[] = 0
    ctx.last_pressure_reused[] = false
    ctx.last_pressure_jump[] = 0.0
    ctx.last_pressure_mode[] = :none
    ctx.mg_phases[] = 0
    ctx.last_lagged_iters[] = 0
    ctx.last_lagged_refactor[] = false
    ctx.lagged_refactors[] = 0
    ctx.mg_forks[] = 0
    ctx.mg_fork_tasks[] = 0
    ctx.last_auto_choice[] = _SEMSTOKES_AUTO_CHOICE_NONE
    ctx.last_auto_fallback[] = (count=0, last_reason="")
    ctx.last_residual[] = 0.0
    ctx.last_schur_iters[] = 0
    ctx.last_vel_cg_iters[] = 0
    ctx.last_regularized[] = false
    ctx.last_pressure_gauge[] = nothing
    ctx.last_rotation_gauge[] = :none
    ctx.last_rotation_shift[] = 0.0
    ctx.last_resid_split[] = (vel=0.0, div=0.0)
    ctx.last_shift[] = 0.0
    ctx.last_refine_iters[] = 0
    ctx.last_ladder[] = nothing
    ctx.last_ladder_phase[] = nothing
    ctx.last_scaled[] = 0
    ctx.k_assemblies[] = 0
    return ctx
end
