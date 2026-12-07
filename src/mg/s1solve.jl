# ===========================================================================
# The inner solve of the w-BFBT `S1` block
#
# The w-BFBT pressure block applies `Shat^{-1} = S1^{-1} S2 S1^{-1}` and does
# that twice per outer iteration: two solves with
# `F1 = cholesky(Symmetric(S1))`.  `S1` is the SPD reduced operator
# `S1 = Bs diag(1/D) Bt` (7 424 x 7 424 on state `F`), factored once per tree.
#
# This file holds the inner solve as a first-class object so that the exact
# CHOLMOD solve, a level-scheduled parallel solve over the same factor, and an
# approximate iterative solve can be swapped and measured:
#
#   SemQuadS1Chol   -- `ldiv!(x, F1, b)`: the exact solve.  Bitwise identical
#                      to the shipped `x .= F1 \ b` (same CHOLMOD call, without
#                      the 240 KB allocation `\` pays per call).
#   SemQuadS1Level  -- the same factor, applied by two topological
#                      level-scheduled triangular solves: one row's arithmetic
#                      is unchanged (it sums its nonzeros in storage order, as
#                      the serial reference does), so the result is bitwise
#                      identical to the serial level-scheduled solve and
#                      independent of the thread count.
#   SemQuadS1CG     -- CG to `tol` preconditioned by the diagonal or by an
#                      incomplete Cholesky (IC(0)) of `S1`.
# ===========================================================================

# ---------------------------------------------------------------------------
# :chol -- the exact factor solve
# ---------------------------------------------------------------------------
"""
    SemQuadS1Chol(F1)

The exact inner solve: `F1 = cholesky(Symmetric(S1))` from CHOLMOD, applied with
`ldiv!` (the same call as `F1 \\ b`, without allocating the result).
"""
struct SemQuadS1Chol
    F1::Any
end

_semquad_s1_solve!(x::Vector{Float64}, S::SemQuadS1Chol,
                   b::Vector{Float64}) = ldiv!(x, S.F1, b)

_semquad_s1_iters(::SemQuadS1Chol) = 0


# ---------------------------------------------------------------------------
# building a scheme by name
# ---------------------------------------------------------------------------
"""
    _semquad_s1_inner(kind, F1, S1s, nthreads; tol, maxit, minwork, chunkwork)

Resolve the `bfbt_s1_solve` name to the inner-solve object.  `:chol` and
`:mass` keep the exact CHOLMOD solve; `:level` uses the level schedule; the
`:cg_*` names use CG.
"""
function _semquad_s1_inner(kind::Symbol, F1, S1s::SparseMatrixCSC{Float64,Int},
                           nthreads::Int; tol::Float64=1.0e-2, maxit::Int=50,
                           minwork::Int=0, chunkwork::Int=0)
    kind === :chol && return SemQuadS1Chol(F1)
    kind === :level &&
        return SemQuadS1Level(F1, S1s; nthreads=nthreads, minwork=minwork,
                              chunkwork=chunkwork)
    kind === :cg_diag &&
        return SemQuadS1CG(S1s; precond=:diag, tol=tol, maxit=maxit)
    kind === :cg_ichol &&
        return SemQuadS1CG(S1s; precond=:ichol, tol=tol, maxit=maxit)
    throw(ArgumentError("unknown bfbt_s1_solve=$kind " *
                        "(expected :chol, :level, :cg_diag, :cg_ichol)"))
end
