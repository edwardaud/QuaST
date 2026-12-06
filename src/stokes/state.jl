# Quadtree Taylor-Hood Stokes (stage A-AMR, step 2).
#
# Velocity Q_p and pressure Q_{p-1} on the quadtree leaves, with the same
# hanging-node constraints as the scalar Poisson (semquad.jl).  The element
# matrices are the constant-viscosity (eta = 1) stress form
#   2 eps(u):eps(v) - p div(v) - q div(u) = f.v,
# assembled on the reference square (the h factors cancel in the stiffness and
# enter the divergence as h/2), with velocity Dirichlet values imposed through
# an affine constraint u = u0 + C u_free (u0 carries the boundary values and the
# fixed part of any hanging constraint).  One pressure dof is pinned to fix the
# constant null space.
#
# Gate: the polynomial field u = (2xy, -y^2), p = 0 is divergence free and
# satisfies -div(2 eps(u)) = (0, 2), so with f = (0, 2) and Q_2/Q_1 the discrete
# solution must reproduce it exactly on any (mixed) quadtree.

"""
    SemStokes

Paired spectral-element Stokes spaces on a [`Quadtree`](@ref): velocity/
temperature polynomial degree `p`, pressure degree `q = p - 1`, velocity
scalar space `su::SemQuad`, and pressure space `sp` (either continuous
`Q_{p-1}` [`SemQuad`](@ref) or locally conservative discontinuous `P_{-(p-1)}`
[`SemDGP`](@ref)).  Construct via [`make_semstokes`](@ref).
"""
struct SemStokes
    p::Int
    q::Int
    su::SemQuad
    sp::Union{SemQuad,SemDGP}
end

@inline _pressure_kind(ss::SemStokes) = ss.sp isa SemDGP ? :discontinuous : :continuous

"""
    LAST_SEMSTOKES_RESIDUAL

Diagnostic `Ref{Float64}` storing the relative reduced-saddle residual of the
most recent quadtree Stokes solve (max of momentum and continuity block
residuals).  Read-only diagnostic out-parameter (not thread-safe across
concurrent solves).
"""
const LAST_SEMSTOKES_RESIDUAL = Ref(0.0)

"""
    LAST_SEMSTOKES_SCHUR_ITERS

Diagnostic `Ref{Int}` storing the outer Krylov / Schur-CG iteration count of
the most recent quadtree Stokes solve (`0` for a direct solve).  Read-only
diagnostic out-parameter (not thread-safe across concurrent solves).
"""
const LAST_SEMSTOKES_SCHUR_ITERS = Ref(0)

"""
    LAST_SEMSTOKES_VEL_CG_ITERS

Diagnostic `Ref{Int}` storing the number of inner velocity-block CG iterations
spent by the most recent `linear=:mg` Stokes solve (`0` for every other path).
Read-only diagnostic out-parameter (not thread-safe across concurrent solves).
"""
const LAST_SEMSTOKES_VEL_CG_ITERS = Ref(0)

"""
    LAST_SEMSTOKES_REGULARIZED

Diagnostic `Ref{Bool}` set to `true` when the direct Stokes path retried with a
relative diagonal shift (e.g. `1e-12`) after an unstable unshifted LU solve.
Read-only diagnostic out-parameter (not thread-safe across concurrent solves).
"""
const LAST_SEMSTOKES_REGULARIZED = Ref(false)

"""
    LAST_SEMSTOKES_PRESSURE_GAUGE

Diagnostic `Ref{Any}` recording the pressure gauge of the most recent
variable-viscosity Stokes solve: `:pin` when one nodal pressure DOF was pinned
to zero (all walls closed), `:none` when an `:open` wall fixed the pressure
gauge naturally, or `nothing` before the first solve.  Read-only diagnostic
out-parameter (not thread-safe across concurrent solves).
"""
const LAST_SEMSTOKES_PRESSURE_GAUGE = Ref{Any}(nothing)

"""
    LAST_SEMSTOKES_ROTATION_GAUGE

Diagnostic `Ref{Any}` recording the velocity null-space gauge of the most
recent variable-viscosity Stokes solve: `:none` when boundary conditions exclude
all rigid-body modes, or `:rotation` when a free-slip curved/annular boundary
admitted solid-body rotation and the solution was projected to zero net angular
momentum.  Read-only diagnostic out-parameter (not thread-safe across concurrent
solves).
"""
const LAST_SEMSTOKES_ROTATION_GAUGE = Ref{Any}(:none)

"""
    LAST_SEMSTOKES_ROTATION_SHIFT

Diagnostic `Ref{Float64}` storing the angular velocity `omega` removed by the
zero-net-angular-momentum projection of the most recent solve (`0.0` when
[`LAST_SEMSTOKES_ROTATION_GAUGE`](@ref) is `:none`; satisfies
`u_before = u_after + omega * (-y, x)`).  Read-only diagnostic out-parameter
(not thread-safe across concurrent solves).
"""
const LAST_SEMSTOKES_ROTATION_SHIFT = Ref(0.0)

# --- the direct path's shift ladder -------------

"""
    LAST_SEMSTOKES_RESID_SPLIT

Diagnostic `Ref` storing the separate momentum (`vel`) and continuity (`div`)
relative residuals of the reduced saddle system from the most recent Stokes
solve as `(vel=..., div=...)`; [`LAST_SEMSTOKES_RESIDUAL`](@ref) is their max.
Read-only diagnostic out-parameter (not thread-safe across concurrent solves).
"""
const LAST_SEMSTOKES_RESID_SPLIT = Ref((vel=0.0, div=0.0))

"""
    LAST_SEMSTOKES_SHIFT

Diagnostic `Ref{Float64}` storing the relative diagonal shift of the direct
factorisation behind the most recent solution (`0.0` for unshifted LU, or the
shift ladder rung).  Reset on every solve.  Read-only diagnostic out-parameter
(not thread-safe across concurrent solves).
"""
const LAST_SEMSTOKES_SHIFT = Ref(0.0)

"""
    LAST_SEMSTOKES_REFINE_ITERS

Diagnostic `Ref{Int}` storing the number of iterative-refinement GMRES steps
applied after the direct shift ladder missed (`0` when none were needed).
Read-only diagnostic out-parameter (not thread-safe across concurrent solves).
"""
const LAST_SEMSTOKES_REFINE_ITERS = Ref(0)

"""
    LAST_SEMSTOKES_LADDER

Diagnostic `Ref{Any}` storing the sequence of `(shift, residual)` rungs tried
by the most recent direct solve, or `nothing` when the unshifted solve was
healthy.  Read-only diagnostic out-parameter (not thread-safe across concurrent
solves).
"""
const LAST_SEMSTOKES_LADDER = Ref{Any}(nothing)

"""
    LAST_SEMSTOKES_LADDER_PHASE

Diagnostic `Ref{Any}` recording which phase of the direct solver produced the
most recent answer: `:healthy`, `:equilibrated`, `:tiny`, `:ladder`, `:refine`,
`:fallback`, `:fail`, or `nothing` when the last solve did not use the direct
path.  Read-only diagnostic out-parameter (not thread-safe across concurrent
solves).
"""
const LAST_SEMSTOKES_LADDER_PHASE = Ref{Any}(nothing)

"""
    LAST_SEMSTOKES_SCALED

Cumulative counter `Ref{Int}` of direct solves answered by the symmetric
equilibration path (`stokes_scaling = :equilibrated`).  Not reset per solve;
assign `LAST_SEMSTOKES_SCALED[] = 0` to restart.  Process-global diagnostic
counter (not thread-safe across concurrent solves).
"""
const LAST_SEMSTOKES_SCALED = Ref(0)

"""
    SEMSTOKES_K_ASSEMBLIES

Cumulative counter `Ref{Int}` of full `2N x 2N` sparse velocity stiffness
matrices `K` assembled in this process.  Remains unchanged on the matrix-free
multigrid path (`linear=:mg, mg_operator=:matrixfree`) and `assemble_only=:mg`.
Process-global diagnostic counter (not thread-safe across concurrent solves).
"""
const SEMSTOKES_K_ASSEMBLIES = Ref(0)

