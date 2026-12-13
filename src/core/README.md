# core

The numerical substrate: GLL nodes and Gauss–Legendre quadrature, the reference
element, the 2:1-balanced quadtree, the geometry/mapping layer and ALE mesh
smoothing, the continuous `Q_p` (`SemQuad`) and discontinuous `P_{-(p-1)}`
(`SemDGP`) spaces with exact hanging-node constraints, point evaluation,
inter-mesh transfer, nodal strain-rate/spin reconstructions, `SolverContext`,
and deterministic threading helpers. `poisson.jl` is a verification-only SIPG
operator, not part of the mantle solve; viscosity, buoyancy, Stokes assembly
and AMR policy live in the other folders.

## Files

| File | Lines | Responsibility |
|---|---:|---|
| `ale_harmonic.jl` | 444 | Harmonic and anisotropic weighted-Laplace internal mesh smoothing (`ale_smoothing = :harmonic \| :weighted_laplace`) for deforming ALE free-surface geometries, including `:periodic_x` wrapping. |
| `ale_spline.jl` | 243 | Unified 1-D natural and periodic $C^2$ cubic splines shared by `FreeSurfaceBox`, `FreeSurfaceAnnulus`, and harmonic mesh smoothing. |
| `constraints.jl` | 222 | Hanging-node constraint matrix `C` and the affine-constraint builder (`_affine_constraint`, with fixed dofs and offsets) shared by the solves and the energy/weakening steps. |
| `context.jl` | 368 | Reentrant `SolverContext`, `DEFAULT_CONTEXT`, `with_solver_context`, `current_context`, and `reset_solver_context!` isolating all mutable caches, workspaces, and diagnostic counters for concurrent multi-threaded runs. |
| `eval.jl` | 310 | Point evaluation of a quadtree SEM field (leaf search) and the reference-space evaluate/gradient primitives, with a reusable Lagrange workspace. |
| `fe.jl` | 58 | `FEData`: GLL nodes for the nodal basis, Gauss–Legendre points for quadrature, and the 1-D Lagrange tables at those points. |
| `geometry_axisymmetric_shell.jl` | 213 | `AxisymmetricShell`: 2-D axisymmetric spherical shell geometry with exact $2\pi r$ cylindrical metric, spherical radial base profile, and polar-axis regularity. |
| `geometry_cache.jl` | 350 | Geometry-keyed metric/face/curvature cache (`SEMQUAD_GEOM_CACHE`), lookup/fill helpers, and stamp eviction (`evict_geometry_cache!`). |
| `geometry_curvature.jl` | 213 | Map curvature and second-derivative tensors for curved/annular/axisymmetric geometries. |
| `geometry_face_metrics.jl` | 216 | Boundary and interior face metric tables (tangents, outward normals, line Jacobians) at Gauss–Legendre points. |
| `geometry_free_surface.jl` | 501 | `FreeSurfaceBox`: 2-D ALE free-surface box (closed or `:periodic_x`) with $C^2$ cubic-spline top/bottom elevation, vertical/harmonic map, inverse, Jacobian, and Hessian. |
| `geometry_free_surface_annulus.jl` | 504 | `FreeSurfaceAnnulus`: 2-D annular ALE free-surface wedge/periodic ring with radial $C^2$ spline elevation, harmonic smoothing, and geometry accessors. |
| `geometry_map.jl` | 314 | Global logical coordinates, the point map/inverse/Jacobian and leaf location (`global_logical`, `leaf_ref`, `locate_leaf*`, `logical_map`, `element_*`). |
| `geometry_max_methods.jl` | 44 | Compiler inference budget (`Base.Experimental.@max_methods 7`) for the one-method-per-subtype geometry API accessors. |
| `geometry_measures.jl` | 490 | Physical height/depth/gradient/Laplacian/gravity, the physical leaf and boundary measures and normal sizes, and the wall-node helpers. |
| `geometry_metrics.jl` | 214 | Leaf-volume metric tables and quadrature-loop Jacobian/detJ accessors. |
| `geometry_polar_annulus.jl` | 369 | `PolarAnnulus`: the annular map, its inverse/Jacobian/Hessian, radial height and gravity, circle boundaries, and canonical identity. |
| `geometry_topology.jl` | 159 | The logical boundary registry (`LogicalBoundary`, `boundaries`), perimeters, and the tree/geometry seam check `check_seam_compat`. |
| `geometry_types.jl` | 197 | `AbstractGeometry`, the `CartesianBox` (closed or `:periodic_x`), `AffineBox`, and `CurvedBox` types and their canonical identity (`geometry_identity`, `geometry_name`). |
| `gll.jl` | 299 | GLL nodes and weights, the Legendre recurrence, the barycentric Lagrange basis and derivatives, and the Gauss–Legendre rule. |
| `guards.jl` | 125 | Named, allocation-free finite/positive input guards for the assembly and driver entry points. |
| `parallel.jl` | 116 | Deterministic single-node thread-count resolution (`_par_thread_count`, `_par_for_chunks!`) and per-block buffer concatenation for threaded leaf/particle loops. |
| `poisson.jl` | 111 | Verification-only SIPG/Nitsche Poisson assembler and its constrained solve. |
| `quadtree.jl` | 457 | The leaf type, tree constructor (closed, `:periodic_x`, or `:periodic_theta`), leaf coordinates/sizes, and split/merge primitives. |
| `quadtree_balance.jl` | 283 | The global 2:1 balancer `balance!` and the x-mirror closure (`mirror_close!`, `LAST_MIRROR_CLOSE`). |
| `quadtree_faces.jl` | 250 | Neighbor queries (including periodic wrap seams), boundary checks, face-pair queries, and their caches. |
| `quadtree_local_balance.jl` | 218 | Incremental `LocalBalance` worklist for localized 2:1 balancing during adaptive cycles. |
| `quadtree_table.jl` | 355 | Maintenance and queries of the flat face table that answers the quadtree topology requests. |
| `semdgp.jl` | 294 | `SemDGP`: element-local Legendre modal discontinuous pressure space `P_{-(p-1)}` (`make_semdgp`, point evaluation, local-mass accessors). |
| `semquad.jl` | 243 | `SemQuad`: the continuous `Q_p` space and its constructor, the mass matrix and the velocity-mass assembly. |
| `strain_rate.jl` | 260 | Nodal and pointwise strain-rate components/second invariant and spin component from the SEM velocity, box, mapped, and axisymmetric. |
| `transfer.jl` | 218 | Nodal restriction and L2 projection between quadtree SEM meshes, box and mapped. |
| `wall_strip.jl` | 172 | Physical wall-strip predicates (`_amr_wall_leaf`, `_amr_center_height`, `_amr_in_wall_strip`) and wall-graded tree builders (`wall_graded_tree*`). |

## Notes

- The geometry group is split by responsibility, not by geometry type:
  `geometry_types`, `geometry_map`, `geometry_metrics`, `geometry_face_metrics`,
  `geometry_curvature`, `geometry_cache`, `geometry_measures`, `geometry_topology`,
  plus the concrete curved/ALE geometries. Every mapped method is a second body
  beside a byte-verbatim `CartesianBox` body; the box arithmetic is pinned by
  the nine-hash state dump, so change both bodies together.
- The quadtree files (`quadtree.jl`, `quadtree_table.jl`, `quadtree_faces.jl`,
  `quadtree_balance.jl`, `quadtree_local_balance.jl`) form one object whose
  calls are cyclic by design; review them together.
- A new geometry type needs `geometry_identity`/`geometry_stamp`, the
  map/inverse/Jacobian/Hessian methods, a boundary registry, and an updated
  budget in `geometry_max_methods.jl` (included after all geometry types).
- `make_semquad` builds the velocity/temperature space and requires `p >= 2`;
  the `Q_{p-1}` continuous pressure space comes from `_make_semquad_space` and
  the `P_{-(p-1)}` discontinuous pressure space from `make_semdgp` (`semdgp.jl`).
- Where to change: quadrature in `gll.jl`/`fe.jl`; topology in
  `quadtree.jl`/`quadtree_table.jl`/`quadtree_faces.jl`; balancing in
  `quadtree_balance.jl`/`quadtree_local_balance.jl`; maps in `geometry_map.jl`;
  metrics/curvature/cache in `geometry_metrics.jl`/`geometry_face_metrics.jl`/
  `geometry_curvature.jl`/`geometry_cache.jl`; ALE splines/smoothing in
  `ale_spline.jl`/`ale_harmonic.jl`; spaces or constraints in
  `semquad.jl`/`semdgp.jl`/`constraints.jl`.
