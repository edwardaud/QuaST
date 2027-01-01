"""
    SemQuadPressureCache

Cached pressure-block approximate inverse of the `linear=:mg` saddle solve
(S3 stage A).  The three-factor w-BFBT costs ~1.1 s to build on the 1024-leaf
blob tree, but it depends only on the tree, the pressure space and the viscosity
field: the tree changes every few AMR cycles and `eta` moves a fraction of a
percent per step.  The outer solver is *flexible* GMRES, so a slightly stale
`Shat^{-1}` is a perfectly valid preconditioner -- exactly the S2 stale-factor
idea (`StaleSaddle`) applied to the pressure block instead of the whole saddle.

`eta` is the sampled viscosity vector the factors were built from; a rebuild is
triggered when `max|eta_new/eta_old - 1|` exceeds the caller's threshold.
"""
mutable struct SemQuadPressureCache
    key::UInt64              # tree + geometry fingerprint (`_saddle_key`)
    mode::Symbol             # resolved mode (:mass, :bfbt, :lsc, :stiffness)
    pscale::Float64
    weight::Symbol
    dweight::Symbol          # BFBT weight construction (:leaf, :exact, :matrix)
    bfbt_s1::Symbol          # BFBT S1 choice (:chol, :mass)
    bfbt_s2::Symbol          # BFBT S2 choice (:free, :matrix)
    mf_path::Bool            # whether S2 uses matrix-free applyK
    s1solve::Symbol          # BFBT inner solve (:chol, :level, :cg_diag, :cg_ichol)
    s1tol::Float64           # its relative tolerance (CG kinds)
    s1maxit::Int             # its max iteration budget (CG kinds)
    deviatoric::Bool         # whether K uses deviatoric 4/3 factor
    kred_tag::UInt64         # structural hash of K_extra/Kgeo when precond uses Kred
    s1minwork::Int           # level-schedule minwork (active only for :level)
    s1chunk::Int             # level-schedule chunk (active only for :level)
    s1nthreads::Int          # level-schedule threads (active only for :level)
    auto_mode::Bool          # true when cached mode came from mode === :auto
    eta::Vector{Float64}     # eta sample the factors were built from
    Fp::Any                  # (kind=:bfbt, F1, S1solve, S2) or a Cholesky factorisation
    builds::Int
end

# Structural fingerprint for nonsymmetric / SemDGP saddle operators in the
# pressure-preconditioner cache key (returns `UInt64(0)` on standard symmetric
# Boussinesq box/annulus solves with zero allocations).  `K_extra` and `Kgeo`
# are tracked separately via `_pressure_kred_tag` so `bfbt_s2=:free` (whose
# cached `F1 = chol(Bs D^{-1} Bt)` depends only on `M_u(sqrt(eta))`) is not
# thrashed by per-CFL-step FSSA updates.
function _pressure_nonsym_tag(Bc, Bm, compress_block, sp)::UInt64
    if Bc === Bm && compress_block === nothing && !(sp isa SemDGP)
        return UInt64(0)
    end
    h_bc = Bc !== Bm ? _sparse_fingerprint(Bc) : UInt64(0)
    h_cb = compress_block !== nothing ? _sparse_fingerprint(compress_block) : UInt64(0)
    return hash((Bc !== Bm, compress_block !== nothing, sp isa SemDGP, h_bc, h_cb))
end

# Backward-compatible 5-arg shim (ignores `K_extra`, which belongs to `_pressure_kred_tag`).
_pressure_nonsym_tag(Bc, Bm, compress_block, _K_extra, sp)::UInt64 =
    _pressure_nonsym_tag(Bc, Bm, compress_block, sp)

# Structural fingerprint of additive Kred perturbations (`K_extra`, `Kgeo`) for
# preconditioners that directly factor/store `Kred` (`:lsc` and `bfbt_s2=:matrix`).
function _pressure_kred_tag(K_extra, Kgeo)::UInt64
    if K_extra === nothing && Kgeo === nothing
        return UInt64(0)
    end
    h_ke = K_extra !== nothing ? _sparse_fingerprint(K_extra) : UInt64(0)
    h_kg = Kgeo !== nothing ? _sparse_fingerprint(Kgeo) : UInt64(0)
    return hash((K_extra !== nothing, h_ke, Kgeo !== nothing, h_kg))
end

"""
    SEMQUAD_PRESSURE_CACHE

Process-global `Ref` holding the cached pressure-block approximate inverse
(`SemQuadPressureCache`) reused across `linear=:mg` Stokes solves while
the mesh/geometry key matches and relative viscosity drift stays within the
caller's `mg_pressure_eta_tol` (`nothing` when empty).  Not thread-safe across
concurrent solves.
"""
const SEMQUAD_PRESSURE_CACHE = Ref{Union{Nothing,SemQuadPressureCache}}(nothing)
const SEMQUAD_PRESSURE_CACHE_ADJ = Ref{Union{Nothing,SemQuadPressureCache}}(nothing)

"""
    SEMQUAD_PRESSURE_DEFAULT_ETA_TOL

Default relative viscosity-drift threshold (`1.0`) for reusing cached pressure
preconditioner factors across `linear=:mg` solves (`Inf` rebuilds only on a
tree or geometry change; safe only for smoothly evolving viscosity).
"""
const SEMQUAD_PRESSURE_DEFAULT_ETA_TOL = 1.0

"""
    SEMSTOKES_PRESSURE_BUILDS

Cumulative counter `Ref{Int}` of pressure-preconditioner factor builds in this
process.  Process-global diagnostic counter (not thread-safe across concurrent
solves).
"""
const SEMSTOKES_PRESSURE_BUILDS = Ref(0)

"""
    SEMSTOKES_PRESSURE_REUSES

Cumulative counter `Ref{Int}` of cached pressure-preconditioner reuses in this
process.  Process-global diagnostic counter (not thread-safe across concurrent
solves).
"""
const SEMSTOKES_PRESSURE_REUSES = Ref(0)

"""
    LAST_SEMSTOKES_PRESSURE_REUSED

Diagnostic `Ref{Bool}` recording whether the most recent `linear=:mg` Stokes
solve reused the cached pressure-block factors (`true`) or rebuilt them
(`false`).  Read-only diagnostic out-parameter (not thread-safe across
concurrent solves).
"""
const LAST_SEMSTOKES_PRESSURE_REUSED = Ref(false)

"""
    LAST_SEMSTOKES_PRESSURE_JUMP

Diagnostic `Ref{Float64}` storing the measured maximum relative viscosity drift
`max|eta_new/eta_old - 1|` compared against `mg_pressure_eta_tol` on the most
recent `linear=:mg` pressure-cache check.  Read-only diagnostic out-parameter
(not thread-safe across concurrent solves).
"""
const LAST_SEMSTOKES_PRESSURE_JUMP = Ref(0.0)

"""
    LAST_SEMSTOKES_PRESSURE_MODE

Diagnostic `Ref{Symbol}` recording the resolved pressure-preconditioner mode of
the most recent `linear=:mg` Stokes solve (`:mass`, `:stiffness`, `:lsc`,
`:bfbt`, `:bfbt_m1`, `:pcd`, or `:none`).  Read-only diagnostic out-parameter
(not thread-safe across concurrent solves).
"""
const LAST_SEMSTOKES_PRESSURE_MODE = Ref(:none)

"""
    _semquad_pressure_precond_mode(pre, weight) -> (mode, weight)

Resolve the public `mg_pressure_precond` keyword (`:bfbt`, `:mass`,
`:scaled_mass`, `:pcd`, `:lsc`) into the internal `(mode, weight)` pair of the
factor builder:

| `mg_pressure_precond` | internal mode | weight |
|---|---|---|
| `:bfbt` | `:bfbt` | (unused) |
| `:mass` | `:mass` | `:none` (unweighted `M_p`) |
| `:scaled_mass` | `:mass` | `mg_pressure_weight` (`:inv_eta` by default) |
| `:pcd` | `:pcd` | (unused) |
| `:lsc` | `:lsc` | (unused) |

`:mass` is the *unweighted* pressure mass matrix on purpose: it is the variant
the spectral-equivalence theory names, and keeping it distinct from
`:scaled_mass` makes the two measurable side by side.
"""
function _semquad_pressure_precond_mode(pre::Symbol, weight::Symbol)
    pre === :bfbt && return (:bfbt, weight)
    pre === :lsc && return (:lsc, weight)
    pre === :pcd && return (:pcd, weight)
    pre === :mass && return (:mass, :none)
    pre === :scaled_mass && return (:mass, weight)
    throw(ArgumentError("mg_pressure_precond must be :auto, :bfbt, :mass, " *
                        ":scaled_mass, :pcd or :lsc"))
end

"""
    _semquad_eta_sample(su, eta_fun; nsamples=256)

Viscosity sampled on a fixed, evenly strided set of velocity nodes (`<= 256`
samples, the same set the `:auto` pressure-mode decision uses).  Used as the
change metric of the pressure-cache: the sample is deterministic for a given
tree, so `max|eta_new/eta_old - 1|` measures how much the viscosity field moved
between two Stokes solves.
"""
function _semquad_eta_sample(su::SemQuad, eta_fun::Function; nsamples::Int=0)
    N = su.N
    stride = nsamples <= 0 ? 1 : max(1, N ÷ nsamples)
    vals = Vector{Float64}(undef, length(1:stride:N))
    i = 0
    @inbounds for g in 1:stride:N
        e = eta_fun(su.coords[g]...)
        e > 0.0 || throw(ArgumentError("eta_fun returned $e <= 0"))
        vals[i += 1] = e
    end
    return vals
end

"""Number of velocity nodes `_semquad_eta_sample` visits on a space of `N` nodes."""
_semquad_eta_sample_count(N::Integer; nsamples::Int=0) =
    nsamples <= 0 ? Int(N) : length(1:max(1, Int(N) ÷ nsamples):Int(N))

# Bounded O(1) (<= 257 evaluations, zero-allocation) nodal viscosity extrema
# probe used only in the borderline [50, 100] GL contrast band when no warm
# cache hit applies; always includes endpoints `1` and `N`.
function _semquad_eta_extrema_bounded(su::SemQuad, eta_fun::Function;
                                      nsamples::Int=256)
    N = su.N
    stride = max(1, N ÷ nsamples)
    emin = Inf
    emax = 0.0
    last_g = 0
    @inbounds for g in 1:stride:N
        e = Float64(eta_fun(su.coords[g]...))
        e > 0.0 || throw(ArgumentError("eta_fun returned $e <= 0"))
        e < emin && (emin = e)
        e > emax && (emax = e)
        last_g = g
    end
    if last_g != N
        e = Float64(eta_fun(su.coords[N]...))
        e > 0.0 || throw(ArgumentError("eta_fun returned $e <= 0"))
        e < emin && (emin = e)
        e > emax && (emax = e)
    end
    return emin, emax
end


"""
    semquad_mg_pressure_precond(ss, Cu, Cp, Bs, Bt, Kred, eta_fun; mode=:auto,
                                scale=0.0, weight=:inv_eta, key=nothing,
                                eta_tol=SEMQUAD_PRESSURE_DEFAULT_ETA_TOL,
                                cache=true)

Pressure-block approximate inverse for the `linear=:mg` saddle solve (and the
MG-accelerated Newton).  Returns `(Fp, pscale)`:

* `mode=:auto` picks `:mass` for viscosity contrast <= 100 and the three-factor
  w-BFBT for stronger contrast (sampled on <= 256 velocity nodes);
* `:mass` / `:stiffness` build `Cp' M Cp` with the `weight`-scaled pressure
  mass/stiffness; `:lsc` uses `Bs diag(Kred)^{-1} Bt`; `:pcd` builds the
  pressure convection-diffusion factors `A_p^{-1} F_p M_p^{-1}` (see
  `_semquad_build_pressure_precond`);
* `:bfbt` builds `S1 = Bs D^{-1} Bt`, `S2 = Bs D^{-1} Kred D^{-1} Bt` with
  `D = diag(Cu' M_u(sqrt(eta)) Cu)` (the *restricted* diagonal, not the lumped
  row sums; `bfbt_d` selects the construction -- see
  [`_semquad_bfbt_diag`](@ref)) and `F1 = chol(S1)`.  `bfbt_d=:auto` resolves
  to the exact leaf-local `:exact` weight; `:leaf` (lumped) and `:matrix`
  (sparse reference) stay selectable for the A/B and the gate.

`Fp` is either a `NamedTuple` `(kind=:bfbt, F1, S1solve, S2=...)` or
`(kind=:mass, F=...)`; `pscale` is the block scaling used by the caller.

**The `S1` inner solve.**  `bfbt_s1_solve` selects how the two `F1` solves of the
w-BFBT apply are carried out (see `src/mg/s1solve.jl`):

| value | the solve | measured |
|---|---|---|
| `:chol` (default) | `ldiv!(x, F1, b)`, the exact CHOLMOD solve | 0.42-0.46 ms per solve on `F` |
| `:level` | the same factor, level-scheduled parallel substitutions | 0.43x of `:chol`: no level can pay for a barrier on this factor |
| `:cg_diag` / `:cg_ichol` | CG to `bfbt_s1_tol` with the diagonal / an IC(0) | 51-75 CG iterations per solve, 17-22 ms: 40x `:chol` |

The default is the exact solve; the alternatives are measured but none of them
ships.
`bfbt_s1_tol` / `bfbt_s1_maxit` configure the CG kinds, and
`bfbt_s1_minwork` / `bfbt_s1_chunk` the level schedule.  The pressure cache is
keyed on the resolved kind and tolerance, so switching them rebuilds.

**Caching (S3 stage A).**  When `key` is given (the tree/geometry fingerprint
from `_saddle_key`) and `cache=true`, the factors are reused as long as the key,
the resolved mode, the scaling and the weight match and the sampled viscosity
has moved by at most `eta_tol` (relative, max norm).  Otherwise they are
rebuilt.  `key=nothing` disables the cache, which keeps the Newton path (one
factorisation per nonlinear solve) bit-identical to before.

`eta_tol` semantics (S5-1 retune):

| `eta_tol` | rebuilds when |
|---|---|
| `1e-12` | the sampled viscosity changes at all (the pre-cache behaviour) |
| `1.0` (default) | the tree fingerprint changes, or any sampled `eta` moves by >100% (a phase change / yield onset inside one tree block) |
| `Inf` | **only** when the tree fingerprint changes; eta drift is always accepted |

The outer FGMRES is flexible, so a stale `Shat^{-1}` is a valid preconditioner;
§13.3 measured the outer iteration count to be flat (39.7 at `1e-12`, 39.9 at
`Inf`) because BFBT's mass is set by the geometry and `eta` only enters through
`D = diag(M_u(sqrt(eta)))`.  `Inf` is therefore *available* but **not the
default**: it is only for smoothly evolving viscosity (no phase change, no yield
onset) -- otherwise the factors can go stale by orders of magnitude and the
outer iteration count must be re-measured.
"""
function semquad_mg_pressure_precond(ss::SemStokes, Cu, Cp, Bs, Bt, Kred,
                                     eta_fun::Function;
                                     mode::Symbol=:auto, scale::Float64=0.0,
                                     weight::Symbol=:inv_eta,
                                     key::Union{Nothing,UInt64}=nothing,
                                     eta_tol::Float64=SEMQUAD_PRESSURE_DEFAULT_ETA_TOL,
                                     cache::Bool=true,
                                     bfbt_d::Symbol=:leaf,
                                     bfbt_s2::Symbol=:free,
                                     bfbt_s1::Symbol=:chol,
                                     bfbt_s1_solve::Symbol=:chol,
                                     bfbt_s1_tol::Float64=1.0e-2,
                                     bfbt_s1_maxit::Int=50,
                                     bfbt_s1_minwork::Int=0,
                                     bfbt_s1_chunk::Int=0,
                                     nthreads::Int=1,
                                     applyK::Union{Nothing,Function}=nothing,
                                     etav=nothing,
                                     deviatoric::Bool=false,
                                     kred_tag::UInt64=UInt64(0),
                                     resolved_wall_bc::Union{Nothing,NTuple{4,Symbol}}=nothing,
                                     cache_ref::Union{Nothing,Base.RefValue{Union{Nothing,SemQuadPressureCache}}}=nothing)
    bfbt_d === :auto && (bfbt_d = :exact)
    bfbt_d in (:leaf, :exact, :matrix) ||
        throw(ArgumentError("bfbt_d must be :auto, :leaf, :exact or :matrix"))
    bfbt_s1_solve in (:chol, :level, :cg_diag, :cg_ichol) ||
        throw(ArgumentError("bfbt_s1_solve must be :chol, :level, :cg_diag or " *
                            ":cg_ichol"))
    ctx = current_context()
    ctx.last_pressure_reused[] = false
    ctx.last_pressure_jump[] = 0.0
    use_cache = cache && key !== nothing
    mf_path = applyK !== nothing
    # Reuse already-sampled quadrature viscosities when available (zero extra
    # closure evaluations, full-domain coverage catching <1% localized blobs).
    esamp = if use_cache || mode === :auto
        if etav !== nothing
            etav isa SemQuadEtaLane ? etav.scalar : Vector{Float64}(etav)
        else
            _semquad_eta_sample(ss.su, eta_fun)
        end
    else
        Float64[]
    end
    cref = cache_ref === nothing ? ctx.pressure_cache : cache_ref
    st = cref[]
    is_level_s1 = (bfbt_s1 === :chol && bfbt_s1_solve === :level)
    eff_s1minwork = is_level_s1 ? bfbt_s1_minwork : 0
    eff_s1chunk = is_level_s1 ? bfbt_s1_chunk : 0
    eff_s1nt = is_level_s1 ? nthreads : 1
    pmode = mode
    if pmode === :auto
        emin, emax = extrema(esamp)
        ratio = emax / emin
        if ratio > 100.0
            pmode = :bfbt
        elseif etav === nothing || ratio < 50.0
            pmode = :mass
        else
            # Borderline [50, 100] GL band: check for a warm cache hit first
            # (zero extra `eta_fun` calls!) before folding in bounded nodal
            # extrema to catch wall-peaked 100x profiles (e.g. G152/G153).
            reused_mode = :none
            if use_cache && st !== nothing && st.auto_mode &&
               st.key == key && st.deviatoric == deviatoric &&
               st.weight === weight && st.dweight === bfbt_d &&
               st.bfbt_s1 === bfbt_s1 && st.bfbt_s2 === bfbt_s2 &&
               st.mf_path == mf_path && st.s1solve === bfbt_s1_solve &&
               st.s1tol == bfbt_s1_tol && st.s1maxit == bfbt_s1_maxit &&
               st.s1minwork == eff_s1minwork && st.s1chunk == eff_s1chunk &&
               st.s1nthreads == eff_s1nt && length(st.eta) == length(esamp)
                jump0 = 0.0
                @inbounds for i in eachindex(esamp)
                    jump0 = max(jump0, abs(esamp[i] / st.eta[i] - 1.0))
                end
                if jump0 == 0.0 || (jump0 <= eta_tol && st.mode === :bfbt)
                    reused_mode = st.mode
                end
            end
            if reused_mode !== :none
                pmode = reused_mode
            else
                en_min, en_max = _semquad_eta_extrema_bounded(ss.su, eta_fun)
                emin = min(emin, en_min)
                emax = max(emax, en_max)
                pmode = (emax / emin > 100.0) ? :bfbt : :mass
            end
        end
    end
    pscale = scale == 0.0 ? (pmode === :lsc ? 0.1 : pmode === :bfbt ? 0.4 : 1.0) :
             scale
    uses_kred = (pmode === :lsc) ||
                (pmode === :bfbt && bfbt_s2 === :matrix && Kred !== nothing)
    eff_kred_tag = uses_kred ? kred_tag : UInt64(0)
    if use_cache && st !== nothing && st.key == key && st.mode === pmode &&
       st.weight === weight && st.dweight === bfbt_d && st.bfbt_s1 === bfbt_s1 &&
       st.bfbt_s2 === bfbt_s2 && st.mf_path == mf_path && st.pscale == pscale &&
       st.s1solve === bfbt_s1_solve && st.s1tol == bfbt_s1_tol &&
       st.s1maxit == bfbt_s1_maxit && st.deviatoric == deviatoric &&
       st.kred_tag == eff_kred_tag && st.s1minwork == eff_s1minwork &&
       st.s1chunk == eff_s1chunk && st.s1nthreads == eff_s1nt &&
       length(st.eta) == length(esamp)
        jump = 0.0
        @inbounds for i in eachindex(esamp)
            jump = max(jump, abs(esamp[i] / st.eta[i] - 1.0))
        end
        ctx.last_pressure_jump[] = jump
        if jump <= eta_tol
            ctx.pressure_reuses[] += 1
            ctx.last_pressure_reused[] = true
            Fp = st.Fp
            # Rebind current `applyK` or sparse `Kred` when S2 is matrix-free so
            # a cached preconditioner never holds a stale velocity operator alive.
            if Fp isa NamedTuple && haskey(Fp, :S2) && Fp.S2 === nothing
                if applyK !== nothing
                    Fp = merge(Fp, (applyK=applyK, Kred=nothing))
                elseif Kred !== nothing
                    Fp = merge(Fp, (applyK=nothing, Kred=Kred))
                end
            end
            ctx.last_pressure_mode[] =
                Fp isa NamedTuple ? Fp.kind : st.mode
            return Fp, st.pscale
        end
    end
    Fp, pscale = _semquad_build_pressure_precond(ss, Cu, Cp, Bs, Bt, Kred,
                                                 eta_fun, pmode, pscale, weight;
                                                 bfbt_d=bfbt_d, bfbt_s2=bfbt_s2,
                                                 bfbt_s1=bfbt_s1,
                                                 bfbt_s1_solve=bfbt_s1_solve,
                                                 bfbt_s1_tol=bfbt_s1_tol,
                                                 bfbt_s1_maxit=bfbt_s1_maxit,
                                                 bfbt_s1_minwork=bfbt_s1_minwork,
                                                 bfbt_s1_chunk=bfbt_s1_chunk,
                                                 nthreads=nthreads,
                                                 applyK=applyK,
                                                 resolved_wall_bc=resolved_wall_bc)
    if use_cache
        n = st === nothing ? 1 : st.builds + 1
        # Strip transient `applyK`/`Kred` closures from cached matrix-free BFBT
        # tuples so old workspaces are eligible for GC between time steps.
        Fp_store = (Fp isa NamedTuple && haskey(Fp, :S2) && Fp.S2 === nothing) ?
                   merge(Fp, (applyK=nothing, Kred=nothing)) : Fp
        cref[] = SemQuadPressureCache(key, pmode, pscale,
                                                    weight, bfbt_d, bfbt_s1,
                                                    bfbt_s2, mf_path,
                                                    bfbt_s1_solve, bfbt_s1_tol,
                                                    bfbt_s1_maxit, deviatoric,
                                                    eff_kred_tag, eff_s1minwork,
                                                    eff_s1chunk, eff_s1nt,
                                                    mode === :auto, copy(esamp),
                                                    Fp_store, n)
    end
    ctx.pressure_builds[] += 1
    ctx.last_pressure_mode[] = Fp isa NamedTuple ? Fp.kind : pmode
    return Fp, pscale
end

"""
    _semquad_build_pressure_precond(ss, Cu, Cp, Bs, Bt, Kred, eta_fun, pmode,
                                    pscale, weight)

Build the pressure-block approximate inverse selected by the resolved `pmode`:
the uncached body of `semquad_mg_pressure_precond`.
"""
# Open-boundary homogeneous Dirichlet BC on the pressure Laplacian for `:pcd`
# and `:stiffness` (Elman–Silvester–Wathen §9.2.2; `V5-P1-13`): when an open
# traction boundary removes the single-DOF pressure pin from `Cp`, the pure
# Neumann Laplacian `Cp' * Ap * Cp` is singular (`Ap * 1 == 0`).  Pinning the
# open-wall pressure DOFs symmetrically restores strict SPD invertibility with
# exact physical scaling.
function _semquad_open_pressure_dofs(sp::SemQuad,
                                     resolved_wall_bc::NTuple{4,Symbol})
    g = sp.geom
    bs = boundaries(g)
    n = sp.p + 1
    mask = falses(sp.N)
    any_open = false
    for wi in 1:4
        (bs[wi].kind === :wall && resolved_wall_bc[wi] === :open) || continue
        side = bs[wi].side
        for lf in sp.leaves
            _on_logical_wall(lf, side, sp) || continue
            ids = sp.elem[lf]
            @inbounds for ii in 1:n
                mask[_logical_wall_node(ids, n, side, ii)] = true
                any_open = true
            end
        end
    end
    return any_open ? mask : nothing
end

function _apply_open_pressure_dirichlet!(A::SparseMatrixCSC{Float64,Int},
                                         sp::SemQuad,
                                         Cp::SparseMatrixCSC{Float64,Int},
                                         resolved_wall_bc::Union{Nothing,NTuple{4,Symbol}})::Bool
    resolved_wall_bc === nothing && return false
    mask = _semquad_open_pressure_dofs(sp, resolved_wall_bc)
    mask === nothing && return false
    nred = size(Cp, 2)
    is_open = falses(nred)
    c_rows = rowvals(Cp)
    c_vals = nonzeros(Cp)
    any_red = false
    @inbounds for j in 1:nred
        for idx in nzrange(Cp, j)
            if c_vals[idx] != 0.0 && mask[c_rows[idx]]
                is_open[j] = true
                any_red = true
                break
            end
        end
    end
    any_red || return false
    a_rows = rowvals(A)
    a_vals = nonzeros(A)
    @inbounds for j in 1:nred
        oj = is_open[j]
        for idx in nzrange(A, j)
            r = a_rows[idx]
            if r == j
                if oj && a_vals[idx] <= 0.0
                    a_vals[idx] = 1.0
                end
            elseif oj || is_open[r]
                a_vals[idx] = 0.0
            end
        end
    end
    dropzeros!(A)
    return true
end

function _pin_pressure_laplacian_dof!(A::SparseMatrixCSC{Float64,Int}, k::Int)
    nred = size(A, 2)
    (1 <= k <= nred) || return A
    a_rows = rowvals(A)
    a_vals = nonzeros(A)
    @inbounds for j in 1:nred
        for idx in nzrange(A, j)
            r = a_rows[idx]
            if r == j
                if j == k && a_vals[idx] <= 0.0
                    a_vals[idx] = 1.0
                end
            elseif r == k || j == k
                a_vals[idx] = 0.0
            end
        end
    end
    dropzeros!(A)
    return A
end

function _semquad_build_pressure_precond(ss::SemStokes, Cu, Cp, Bs, Bt, Kred,
                                         eta_fun::Function, pmode::Symbol,
                                         pscale::Float64, weight::Symbol;
                                         bfbt_d::Symbol=:leaf,
                                         bfbt_s2::Symbol=:free,
                                         bfbt_s1::Symbol=:chol,
                                         bfbt_s1_solve::Symbol=:chol,
                                         bfbt_s1_tol::Float64=1.0e-2,
                                         bfbt_s1_maxit::Int=50,
                                         bfbt_s1_minwork::Int=0,
                                         bfbt_s1_chunk::Int=0,
                                         nthreads::Int=1,
                                         applyK::Union{Nothing,Function}=nothing,
                                         resolved_wall_bc::Union{Nothing,NTuple{4,Symbol}}=nothing)
    su = ss.su
    sp = ss.sp
    if sp isa SemDGP && (pmode === :stiffness || pmode === :pcd)
        throw(ArgumentError("SemDGP discontinuous pressure (P_{-(p-1)}) has no H^1 " *
                            "pressure stiffness matrix; use :mass, :scaled_mass, :bfbt, " *
                            ":lsc, or :auto instead of :$pmode."))
    end
    # The Schur complement S = B K^{-1} B' scales like 1/eta, so the pressure
    # block of the block-triangular preconditioner uses the *weighted* mass
    # matrix int q_i q_j / eta, not the unweighted mass (which is only
    # spectrally equivalent for constant viscosity).  `:lsc` uses the
    # least-squares commutator B diag(K)^{-1} B' and `:stiffness` the weighted
    # pressure Laplacian; both are diagnostic options.
    pweight = (x, y) -> begin
        e = eta_fun(x, y)
        e > 0.0 || throw(ArgumentError("eta_fun returned $e <= 0"))
        weight === :eta ? e : weight === :none ? 1.0 : 1.0 / e
    end
    if pmode === :pcd
        # Pressure convection-diffusion (PCD, Elman-Silvester-Wathen ch. 9):
        #   Shat^{-1} = A_p^{-1} F_p M_p^{-1},   F_p = A_p + C_p,
        # with A_p the pressure-space version of the momentum operator's
        # Laplacian (here -div(eta grad q), Neumann on the whole boundary, made
        # definite by the caller's pinned pressure dof `Cp`), M_p the
        # *unweighted* pressure mass matrix, and C_p the pressure convection
        # operator built from the advecting velocity.
        #
        # The Stokes momentum equation of this code has **no advection term**
        # (infinite-Prandtl convection), so C_p = 0 and F_p = A_p identically;
        # the three factors then collapse to M_p^{-1} in exact arithmetic and
        # the iteration count equals that of `mg_pressure_precond=:mass`.  The
        # mode is kept (and wired) because the measurement is the point: on the
        # 1024-leaf blob tree it costs 2.7x more per apply than `:mass` for the
        # same outer iteration count.
        Ap = assemble_semquad_pressure_stiffness(sp;
                                                 weight=(x, y) -> eta_fun(x, y))
        Mp = assemble_semquad_pressure_mass(sp)
        Ared = Cp' * Ap * Cp
        Ared = 0.5 * (Ared + sparse(transpose(Ared)))
        _apply_open_pressure_dirichlet!(Ared, sp, Cp, resolved_wall_bc)
        Mred = Cp' * Mp * Cp
        Mred = 0.5 * (Mred + sparse(transpose(Mred)))
        FA = cholesky(Symmetric(Ared); check=false)
        if !issuccess(FA) && resolved_wall_bc === nothing && size(Ared, 1) > 0
            # Direct unpinned caller without `resolved_wall_bc`: pin one DOF to
            # eliminate the pure-Neumann constant nullspace cleanly (`V5-P1-13`).
            _pin_pressure_laplacian_dof!(Ared, 1)
            FA = cholesky(Symmetric(Ared); check=false)
        end
        issuccess(FA) ||
            throw(ArgumentError("PCD pressure Laplacian factorisation failed"))
        FM = cholesky(Symmetric(Mred))
        issuccess(FM) || throw(ArgumentError("PCD pressure mass is not SPD"))
        # `FF` is the *matrix* F_p = A_p + C_p (C_p = 0): the middle factor is a
        # matvec, only the two outer ones are triangular solves.
        return (kind=:pcd, FA=FA, FF=Ared, FM=FM), pscale
    end
    if pmode === :bfbt
        # Three-factor w-BFBT (Rudi-Stadler-Ghattas 2017):
        #   D = diag(M_u(sqrt(eta))),
        #   Shat^{-1} = S1^{-1} S2 S1^{-1},
        #   S1 = B D^{-1} B',  S2 = B D^{-1} K D^{-1} B'.
        wfun = (x, y) -> sqrt(max(eta_fun(x, y), 1.0e-300))
        d = _semquad_bfbt_diag(su, Cu, eta_fun, wfun; how=bfbt_d)
        Dinvv = 1.0 ./ d
        Dinv = spdiagm(0 => Dinvv)
        S1_raw = Bs * Dinv * Bt
        S1 = 0.5 * (S1_raw + sparse(transpose(S1_raw)))
        dS1 = maximum(abs, diag(S1))
        S1 = S1 + (1.0e-14 * max(dS1, 1.0)) * I
        # `S2 = Bs D^{-1} Kred D^{-1} Bt` (327 nnz/row, 0.42 s to form on the
        # 1024-leaf tree) or its matrix-free application
        # `Bs (D^{-1} (Kred (D^{-1} (Bt r))))`, which costs the same per apply
        # (3.0 vs 3.1 ms) and no build time.  Forming it needs a sparse `Kred`;
        # on the fully matrix-free path (stage C) only the apply exists.
        s2_form = !(bfbt_s2 === :free || Kred === nothing)
        S2 = s2_form ?
             begin
                 S2m = Bs * Dinv * Kred * Dinv * Bt
                 0.5 * (S2m + sparse(transpose(S2m)))
             end : nothing
        # When S2 is applied matrix-free, keep whichever velocity operator the
        # caller can provide: the leaf-local apply of the fully matrix-free path
        # (stage C), or else the sparse `Kred`.
        s2Kred = (S2 === nothing && applyK === nothing) ? Kred : nothing
        s2apply = S2 === nothing ? applyK : nothing
        if bfbt_s1 === :mass
            # (b2) spectral equivalence: S1 = B D^{-1} B' is spectrally
            # equivalent to the 1/eta-weighted pressure mass matrix, so its
            # inverse can be replaced by the (much cheaper) mass inverse.
            Mfull = assemble_semquad_pressure_mass(sp; weight=pweight)
            Mred = Cp' * Mfull * Cp
            Mred = 0.5 * (Mred + sparse(transpose(Mred)))
            F1 = cholesky(Symmetric(Mred))
            issuccess(F1) || throw(ArgumentError("BFBT S1 (mass) is not SPD"))
            return (kind=:bfbt_m1, F1=F1, S2=S2, Dinvv=Dinvv, Bs=Bs, Bt=Bt,
                    Kred=s2Kred, applyK=s2apply), pscale
        end
        if bfbt_s1_solve === :cg_diag || bfbt_s1_solve === :cg_ichol
            # Iterative S1 inner solves do not need a full sparse Cholesky!
            F1 = nothing
            S1i = try
                _semquad_s1_inner(bfbt_s1_solve, F1, S1, nthreads; tol=bfbt_s1_tol,
                                  maxit=bfbt_s1_maxit, minwork=bfbt_s1_minwork,
                                  chunkwork=bfbt_s1_chunk)
            catch err
                err isa ArgumentError || rethrow()
                @warn "BFBT S1 iterative setup (:$bfbt_s1_solve) failed; falling back to sparse LU on S1" exception=err maxlog=1
                dS1r = maximum(abs, diag(S1_raw))
                F1 = lu(S1_raw + (1.0e-14 * max(dS1r, 1.0)) * I)
                s2_form && (S2 = Bs * Dinv * Kred * Dinv * Bt)
                SemQuadS1Chol(F1)
            end
            return (kind=:bfbt, F1=F1, S1solve=S1i, S2=S2, Dinvv=Dinvv, Bs=Bs, Bt=Bt,
                    Kred=s2Kred, applyK=s2apply), pscale
        end
        F1 = cholesky(Symmetric(S1); check=false)
        use_nonsym_lu = false
        if !issuccess(F1)
            # Non-symmetric anelastic/compressible saddle (Bs != Bt'): factor
            # `S1_raw = Bs * Dinv * Bt` directly with sparse LU so `S1^{-1} S2 S1^{-1}`
            # preserves exact rho-scaling and `compress_p` coupling.
            dS1r = maximum(abs, diag(S1_raw))
            S1_ns = S1_raw + (1.0e-14 * max(dS1r, 1.0)) * I
            F1_lu = lu(S1_ns; check=false)
            if issuccess(F1_lu)
                F1 = F1_lu
                use_nonsym_lu = true
                s2_form && (S2 = Bs * Dinv * Kred * Dinv * Bt)
            else
                @warn "BFBT nonsymmetric S1 LU failed; falling back to SPD Bs*D^{-1}*Bs'" maxlog=1
                S1 = Bs * Dinv * sparse(transpose(Bs))
                S1 = 0.5 * (S1 + sparse(transpose(S1)))
                dS1 = maximum(abs, diag(S1))
                S1 = S1 + (1.0e-14 * max(dS1, 1.0)) * I
                F1 = cholesky(Symmetric(S1); check=false)
            end
        end
        issuccess(F1) || throw(ArgumentError("BFBT S1 is not SPD or invertible"))
        if use_nonsym_lu
            if bfbt_s1_solve === :level
                @warn "bfbt_s1_solve=:level requires Cholesky; using direct LU on nonsymmetric S1" maxlog=1
            end
            S1i = SemQuadS1Chol(F1)
        else
            S1i = _semquad_s1_inner(bfbt_s1_solve, F1, S1, nthreads; tol=bfbt_s1_tol,
                                    maxit=bfbt_s1_maxit, minwork=bfbt_s1_minwork,
                                    chunkwork=bfbt_s1_chunk)
        end
        return (kind=:bfbt, F1=F1, S1solve=S1i, S2=S2, Dinvv=Dinvv, Bs=Bs, Bt=Bt,
                Kred=s2Kred, applyK=s2apply), pscale
    end
    Mfull = pmode === :mass ?
            assemble_semquad_pressure_mass(sp; weight=pweight) :
            pmode === :stiffness ?
            assemble_semquad_pressure_stiffness(sp; weight=pweight) :
            nothing
    Mred = if Mfull === nothing
        Kred === nothing &&
            throw(ArgumentError("mg_pressure_precond=:lsc (and " *
                                "mg_pressure_mode=:lsc) needs `diag(Kred)`, i.e. " *
                                "the assembled velocity operator; use " *
                                "mg_operator=:sparse with :lsc"))
        dK = max.(diag(Kred), 1.0e-14 * maximum(abs, diag(Kred)))
        DinvK = spdiagm(0 => 1.0 ./ dK)
        Bs * DinvK * Bt
    else
        Cp' * Mfull * Cp
    end
    Mred = 0.5 * (Mred + sparse(transpose(Mred)))
    if pmode === :stiffness
        _apply_open_pressure_dirichlet!(Mred, sp, Cp, resolved_wall_bc)
    end
    F = cholesky(Symmetric(Mred); check=false)
    if !issuccess(F) && pmode === :stiffness && resolved_wall_bc === nothing &&
       size(Mred, 1) > 0
        _pin_pressure_laplacian_dof!(Mred, 1)
        F = cholesky(Symmetric(Mred); check=false)
    end
    issuccess(F) || throw(ArgumentError("pressure Schur preconditioner is not SPD"))
    return F, pscale
end

# --- pressure-block / S1 applies used by the saddle solve -------------------
# The block-triangular right-preconditioner's pressure and S1 applications
# (moved verbatim from mg/saddle.jl; the saddle solve calls them at runtime).
"""
    _semquad_pressure_block!(wP, rp, rp2, s1, s2, Fp, pscale, nf)

Apply the pressure block of the block-triangular preconditioner to `rp` and
write `-pscale * Shat^{-1} rp` into `wP[(nf+1):end]`.

* `Fp isa NamedTuple` (`kind=:bfbt` or `:bfbt_m1`) is the three-factor form
  `Shat^{-1} = S1^{-1} S2 S1^{-1}`: one `F1` solve, then `S2` either as the
  precomputed sparse matrix or matrix-free as
  `Bs D^{-1} Kred D^{-1} Bt` (`Fp.S2 === nothing`), then a second `F1` solve;
* `kind=:pcd` is the pressure convection-diffusion form
  `Shat^{-1} = A_p^{-1} F_p M_p^{-1}` (three factors, `F_p = A_p` here because
  Stokes has no advection term);
* anything else is a plain Cholesky factorisation (`:mass`, `:stiffness`,
  `:lsc`).

All scratch is caller-provided, so the outer FGMRES stays allocation-free on the
large levels.
"""
@inline function _semquad_pressure_block!(wP::Vector{Float64},
                                          rp::Vector{Float64},
                                          rp2::Vector{Float64},
                                          s1::Vector{Float64},
                                          s2::Vector{Float64}, Fp, pscale::Float64,
                                          nf::Int)
    if Fp isa NamedTuple && Fp.kind === :pcd
        # PCD: Shat^{-1} = A_p^{-1} F_p M_p^{-1} (F_p = A_p for Stokes, see
        # `_semquad_build_pressure_precond`).  `rp` is consumed before it is
        # overwritten, so no length-`nfp` scratch is needed beyond `rp2`.
        ldiv!(rp2, Fp.FM, rp)
        mul!(rp, Fp.FF, rp2)
        ldiv!(rp2, Fp.FA, rp)
        @. wP[(nf + 1):end] = -pscale * rp2
    elseif Fp isa NamedTuple
        _semquad_s1_apply!(rp2, Fp, rp)
        if Fp.S2 === nothing
            # S2 matrix-free: Bs (D^{-1} (Kred (D^{-1} (Bt r))))
            mul!(s1, Fp.Bt, rp2)
            dinv = Fp.Dinvv
            @. s1 *= dinv
            if Fp.Kred === nothing
                Fp.applyK(s2, s1)
            else
                mul!(s2, Fp.Kred, s1)
            end
            @. s2 *= dinv
            mul!(rp, Fp.Bs, s2)
        else
            mul!(rp, Fp.S2, rp2)
        end
        _semquad_s1_apply!(rp2, Fp, rp)
        @. wP[(nf + 1):end] = -pscale * rp2
    else
        ldiv!(rp2, Fp, rp)
        @. wP[(nf + 1):end] = -pscale * rp2
    end
    return wP
end

"""
    _semquad_s1_apply!(x, Fp, b)

Apply the `S1^{-1}` factor of the w-BFBT block: the exact CHOLMOD solve when the
block carries no inner-solve object (the `:bfbt_m1` mass variant and any cached
block built before the object existed), otherwise the object's scheme.
"""
@inline function _semquad_s1_apply!(x::Vector{Float64}, Fp, b::Vector{Float64})
    S1i = haskey(Fp, :S1solve) ? Fp.S1solve : nothing
    if S1i === nothing
        ldiv!(x, Fp.F1, b)
    else
        _semquad_s1_solve!(x, S1i, b)
    end
    return x
end
