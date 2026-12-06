# core

The numerical substrate: GLL nodes and Gauss–Legendre quadrature, the reference
element, the 2:1-balanced quadtree, the geometry/mapping layer, the continuous
`Q_p` space with exact hanging-node constraints, point evaluation, inter-mesh
transfer and the threading helpers. `poisson.jl` is a verification-only SIPG
operator, not part of the mantle solve; viscosity, buoyancy, Stokes assembly and
AMR policy live in the other folders.

## Files

| File | Lines | Responsibility |
|---|---:|---|
| `ale_harmonic.jl` | 521 | Harmonic and anisotropic weighted-Laplace internal mesh smoothing (`ale_smoothing = :harmonic | :weighted_laplace`) for deforming ALE free-surface geometries. |
| `constraints.jl` | 218 | Hanging-node constraint matrix `C` and the affine-constraint builder (`_affine_constraint`, with fixed dofs and offsets) shared by the solves and the energy/weakening steps. |
| `context.jl` | 368 | Reentrant `SolverContext`, `DEFAULT_CONTEXT`, `with_solver_context`, `current_context`, and `reset_solver_context!` isolating all mutable caches, workspaces, and diagnostic counters for concurrent multi-threaded runs. |
| `eval.jl` | 310 | Point evaluation of a quadtree SEM field (leaf search) and the reference-space evaluate/gradient primitives, with a reusable Lagrange workspace. |
| `fe.jl` | 58 | `FEData`: GLL nodes for the nodal basis, Gauss–Legendre points for quadrature, and the 1-D Lagrange tables at those points. |
| `geometry_axisymmetric_shell.jl` | 213 | `AxisymmetricShell`: 2-D axisymmetric spherical shell geometry with exact $2\pi r$ cylindrical metric, spherical radial base profile, and polar-axis regularity. |
| `geometry_free_surface.jl` | 590 | `FreeSurfaceBox`: 2-D ALE free-surface box with $C^2$ cubic-spline top/bottom elevation, surface processes (`LinearDiffusionSurface`, `RoeringNonlinearSurface`, `StreamPowerSurface`), `WaterLoadModel`, and `advance_free_surface`. |
| `geometry_free_surface_annulus.jl` | 504 | `FreeSurfaceAnnulus`: 2-D annular ALE free-surface wedge/periodic ring with radial $C^2$ spline elevation, harmonic smoothing, and `ale_mesh_velocity`. |
| `geometry_map.jl` | 312 | Global logical coordinates, the point map/inverse/Jacobian and leaf location (`global_logical`, `leaf_ref`, `locate_leaf*`, `logical_map`, `element_*`). |
| `geometry_measures.jl` | 490 | Physical height/depth/gradient/Laplacian/gravity, the physical leaf and boundary measures and normal sizes, and the wall-node helpers. |
| `geometry_metrics.jl` | 992 | Leaf and face metrics, the quadrature-loop accessors, map curvature, and the metric cache (`SEMQUAD_GEOM_CACHE`) keyed by `geometry_stamp`. |
| `geometry_polar_annulus.jl` | 413 | `PolarAnnulus`: the annular map, its inverse/Jacobian/Hessian, radial height and gravity, circle boundaries, and canonical identity. |
| `geometry_topology.jl` | 161 | The logical boundary registry (`LogicalBoundary`, `boundaries`), perimeters, and the tree/geometry seam check `check_seam_compat`. |
| `geometry_types.jl` | 190 | `AbstractGeometry`, the `CartesianBox`/`AffineBox`/`CurvedBox` types and their canonical identity (`geometry_identity`, `geometry_name`). |
| `gll.jl` | 299 | GLL nodes and weights, the Legendre recurrence, the barycentric Lagrange basis and derivatives, and the Gauss–Legendre rule. |
| `guards.jl` | 124 | Named, allocation-free finite/positive input guards for the assembly and driver entry points. |
| `parallel.jl` | 116 | Deterministic single-node thread-count resolution (`_par_thread_count`, `_par_for_chunks!`) and per-block buffer concatenation for threaded leaf/particle loops. |
| `poisson.jl` | 111 | Verification-only SIPG/Nitsche Poisson assembler and its constrained solve. |
| `quadtree.jl` | 782 | The leaf type and split/merge primitives, neighbour and face-pair queries with their caches, and the wall-graded builder. |
| `quadtree_balance.jl` | 502 | The 2:1 balancer `balance!`, the local `LocalBalance` worklist, and the x-mirror closure (`mirror_close!`, `LAST_MIRROR_CLOSE`). |
| `quadtree_table.jl` | 349 | Maintenance and queries of the flat face table that answers the quadtree topology requests. |
| `semquad.jl` | 240 | `SemQuad`: the continuous `Q_p` space and its constructor, the mass matrix and the velocity-mass assembly. |
| `transfer.jl` | 217 | Nodal restriction and L2 projection between quadtree SEM meshes, box and mapped. |
| `wall_strip.jl` | 77 | Physical wall-strip predicates (`_amr_wall_leaf`, `_amr_center_height`, `_amr_in_wall_strip`) used by the AMR wall policy, box and mapped. |

## Notes

- The geometry group is split by responsibility, not by geometry type:
  `geometry_types`, `geometry_map`, `geometry_metrics`, `geometry_measures`,
  `geometry_topology`, `geometry_polar_annulus`. Every mapped method is a second
  body beside a byte-verbatim `CartesianBox` body; the box arithmetic is pinned
  by the nine-hash state dump, so change both bodies together.
- The three quadtree files are one object: the tree type and primitives, the
  flat face table, and the 2:1/mirror policy. Calls among them are cyclic by
  design; review them together.
- A new geometry type needs `geometry_identity`/`geometry_stamp`, the
  map/inverse/Jacobian/Hessian methods and a boundary registry. The
  `@max_methods 4` block at the end of `geometry_polar_annulus.jl` is a compiler
  budget for the one-method-per-subtype accessors and must stay last.
- `make_semquad` builds the velocity/temperature space and requires `p >= 2`;
  the `Q_{p-1}` pressure space comes from the internal `_make_semquad_space`
  that `make_semstokes` calls (see [stokes/README.md](../stokes/README.md)).
- Where to change: quadrature in `gll.jl`/`fe.jl`; topology in
  `quadtree.jl`/`quadtree_table.jl`; balancing in `quadtree_balance.jl`; maps in
  `geometry_map.jl`; metrics and their cache in `geometry_metrics.jl`; physical
  measures, height and gravity in `geometry_measures.jl`; boundary sides and
  seams in `geometry_topology.jl`; the space or constraints in
  `semquad.jl`/`constraints.jl`.
