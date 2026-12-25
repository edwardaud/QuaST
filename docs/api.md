# Public API Reference

This page is generated deterministically from the live `QuaST` module and
docstrings by `julia --project=. scripts/check_api.jl --write` and verified by
`scripts/check_api.jl` and gate `G298`. Do not hand-edit this file.

## Stability tiers and compatibility

All 434 historical exports remain exported across the `0.2.x` line
so no existing caller breaks. Exports are partitioned into five explicit
stability tiers in `QuaST.API_TIERS`, and 7 non-exported
qualified-access bindings are listed in `QuaST.PUBLIC_QUALIFIED_SYMBOLS` and
marked `public` on Julia 1.11+ (constructed dynamically via `Expr(:public, ...)`
so `Project.toml` stays parse-compatible with Julia 1.10 with zero extra
dependencies). Any binding outside `QuaST.API_TIERS` and
`QuaST.PUBLIC_QUALIFIED_SYMBOLS` is internal and may change without notice.

See [CONTRIBUTING.md](../CONTRIBUTING.md#versioning-and-deprecation) for the
semantic-versioning and 1-minor-release deprecation rules, and
[CHANGELOG.md](../CHANGELOG.md) for recorded deprecations and replacements.

| Surface | Access | Count | Stability contract |
|---|---|---:|---|
| `:core` (Tier 1: Core) | `export` | 100 | Stable in 0.2.x; breaking changes require a minor release and `CHANGELOG.md` entry. |
| `:geometry_physics` (Tier 2: Geometry and physics) | `export` | 213 | Stable in 0.2.x; geometry dispatch interface and physical constitutive closures. |
| `:advanced` (Tier 3: Advanced) | `export` | 76 | Supported for library extensions and verification; lower-level assembly, KOp, AMR and cache helpers. |
| `:diagnostics_state` (Tier 4: Diagnostics and state) | `export` | 38 | Constants, caches and process-global diagnostic `Ref`s (read-only after calls; not thread-safe across concurrent solves). |
| `:legacy_deprecated` (Tier 5: Legacy and deprecated) | `export` | 7 | Kept exported across 0.2.x for backward compatibility; deprecated names follow a 1-minor-release removal window. |
| Qualified `public` | `QuaST.<name>` | 7 | Documented qualified API (`Base.ispublic` on Julia 1.11+); not brought into scope by `using QuaST`. |

## Deprecated in 0.2.x

These symbols remain exported across `0.2.x` and are scheduled for removal
after at least one minor release:

| Deprecated symbol | Replacement | Reason |
|---|---|---|
| `eta_of_T` | `eta_at(T, z, pr)` | Temperature-only legacy helper; `eta_at` handles all depth-dependent laws. |
| `semstokes_eval` | `semquad_eval` on `ss.su` and `ss.sp` | Box-only legacy evaluator; `semquad_eval` supports both boxes and mapped geometries. |
| `semquad_plastic_strain_rate_field` | `semquad_plastic_strain_rate` | Unused nodal wrapper; evaluate the pointwise rate directly at quadrature/query points. |
| `LAST_SEMSTOKES_LAGGED_REFACTOR` | `SEMSTOKES_LAGGED_REFACTORS` | Unused boolean `Ref`; track the cumulative refactor counter across calls instead. |

## Qualified public API (`QuaST.<name>`)

| Symbol | Kind | Summary |
|---|---|---|
| `QuaST.API_TIERS` | constant | Named tuple partitioning every exported symbol of `QuaST` into five stability tiers (`:core`, `:geometry_physics`, `:advanced`, `:diagnostics_state`, `:legacy_deprecated`). |
| `QuaST.CHECKPOINT_RESERVED_ATTRS` | constant | Tuple of HDF5 root attribute names reserved by the QuaST checkpoint container schema (`format_version`, `quast_version`, state scalars, tree layout metadata, `cooldown_cycle`,… |
| `QuaST.LAST_AMR_STATS` | state / Ref | Diagnostic `Ref` recording leaf counts from the most recent `semquad_amr_passes!` call as `(refined, coarsened, merged, leaves)`. |
| `QuaST.PHYSICS_REVISION_LOG` | constant | Structured, dated record of every physics behaviour revision `1:PHYSICS_REVISION`. |
| `QuaST.PUBLIC_QUALIFIED_SYMBOLS` | constant | Tuple of non-exported `QuaST` bindings that are part of the documented public qualified API (`QuaST.<name>`). |
| `QuaST.check_seam_compat` | function | Refuse a tree/geometry pair whose seam topologies disagree (`:none`, `:periodic` in logical `T` for closed rings, or `:periodic_x` in logical `S` for horizontally periodic boxes). |
| `QuaST.quad_measure` | function | The fully weighted quadrature volume measure `\|det J\| * gl_w[qx] * gl_w[qy]` — the single quantity a volume quadrature loop sums. |

## Tier 1: Core (`:core`, 100 exports)

Stable in 0.2.x; breaking changes require a minor release and `CHANGELOG.md` entry.

| Symbol | Kind | Summary |
|---|---|---|
| `AbstractMathExpr` | type | Abstract supertype for compiled, safe TOML mathematical expressions (`MathExpr2` and `MathExpr3`) produced by `parse_math_expr`. |
| `AmrCooldown` | type | Hysteresis state of `amr_cycle_balanced!`: two cooldown dicts, `no_refine` (leaves produced by a merge; not refined again for a few cycles) and `no_coarsen` (leaves produced by a… |
| `CHECKPOINT_FORMAT_VERSION` | constant | Integer schema version of the HDF5 checkpoint container written by `save_semquad_state` and read by `load_semquad_state`. |
| `MathExpr2` | type | Compiled safe 2-argument mathematical expression callable as `f(x, y)::Float64` (with `z` accepted as an alias for `y` in the source string). Construct via `parse_math_expr`. |
| `MathExpr3` | type | Compiled safe 3-argument time-dependent mathematical expression callable as `f(x, y, t)::Float64` (with `z` accepted as an alias for `y` in the source string). |
| `Params` | type | Viscosity laws and their parameter semantics (the two families do not share a meaning; mixing them up silently changes the viscosity by orders of magnitude): |
| `PhaseTransition` | type | Depth-based phase transition following ASPECT's `PhaseFunction`: |
| `PostprocessConfig` | type | Declarative postprocessing schedule for `make_postprocess_callback`, `run_toml_card`, and the `[postprocess]` TOML section. |
| `Quadtree` | type | `cells_x × cells_y` base cells over `[0,Lx]×[0,1]`, `Lx` defaulting to `cells_x/cells_y`. |
| `SemDGP` | type | Locally conservative discontinuous pressure space `P_{-(p-1)}` on a `Quadtree` (Arnold–Boffi–Falk 2002 / ASPECT `FE_DGP`). |
| `SemQuad` | type | Continuous `Q_p` spectral-element scalar space defined on the leaves of a `Quadtree`. |
| `SemQuadCoupledVanka` | type | Pre-factored coupled `(u_K, p_K)` element-patch Vanka saddle smoother constructed by `make_semquad_vanka` and applied by `semquad_vanka_smooth!`. |
| `SemRefProfile` | type | Integrated 1-D self-consistent adiabatic equation-of-state (EOS) reference profile on `z in [0, 1]` (`eos = :adams_williamson` or `:murnaghan`), storing cubic-Hermite nodal… |
| `SemRefState` | type | Adiabatic reference state for the quadtree SEM path: |
| `SemStokes` | type | Paired spectral-element Stokes spaces on a `Quadtree`: velocity/ temperature polynomial degree `p`, pressure degree `q = p - 1`, velocity scalar space `su::SemQuad`, and pressure… |
| `SolverContext` | type | Isolated, reentrant execution context owning private copies of all QuaST mutable caches, scratch workspaces, tuning switches, one-shot warning flags, and diagnostic out-parameter… |
| `TOML_CARD_SCHEMA_VERSION` | constant | Current schema version integer (`1`) for QuaST declarative TOML parameter cards read and written by `parse_toml_card`, `load_toml_card`, and `save_toml_card`. |
| `TosiLaw` | type | Tosi et al. (2015) viscoplastic law (their equations 6-8), in absolute units, together with the reference viscosity used to make it nondimensional: |
| `TwoPhaseModel` | type | Configuration for transient coupled two-phase Darcy-Stokes magma migration inside `run_semquad_simulation` (McKenzie 1984; Dannberg & Heister 2016). |
| `amr_cycle_balanced!` | function | One AMR cycle of the balanced policy, the only adaptive policy. |
| `balance!` | function | Refine leaves until every face neighbor differs by at most one level. |
| `coarsen!` | function | Merge four siblings into their parent. Returns false if they are not all leaves. |
| `current_context` | function | Return the `SolverContext` bound to the current Julia task (via `with_solver_context`), or `QuaST.DEFAULT_CONTEXT` when no custom context is active. |
| `export_pvd` | function | Write a ParaView Collection (`.pvd`) XML file referencing a sequence of `(timestep, filepath)` tuples (for `.vtu` mesh or tracer time series). |
| `export_vtp_surface` | function | Write a 1-D VTK XML PolyData (`.vtp`) `<Lines>` boundary profile for surface geodynamic diagnostics (CBF dynamic topography, gravity/geoid anomalies, free-surface elevation, or… |
| `export_vtp_tracers` | function | Write a native VTK XML PolyData (`.vtp`) point cloud (`<Verts>`) for `swarm`, including all compositional fields `swarm.names`, optional `"leaf_level"`, and (when… |
| `export_vtu` | function | Write a standard VTK XML UnstructuredGrid (`.vtu`) file for the spectral-element space `sq` (box or mapped geometry, including curved `PolarAnnulus` rings and 2:1-balanced AMR… |
| `export_vtu_dg` | function | Write a discontinuous per-leaf VTK XML UnstructuredGrid (`.vtu`) preserving exact inter-element jumps of one or more `DGField`s (`dg` may be a single `DGField` or a vector of… |
| `export_vtu_geodynamics` | function | Convenience wrapper around `export_vtu` that merges NaN-filtered thermodynamic and seismic fields from `geodynamic_export_fields` (e.g. `semquad_seismic_velocities(...)`) with… |
| `export_vtu_tracers` | function | Write a VTK XML UnstructuredGrid (`.vtu`) point cloud (`VTK_VERTEX`, cell type `1`) containing all particles of `swarm`, their `(x, y, 0.0)` positions, every compositional field… |
| `export_xdmf` | function | Write paired HDF5 heavy data (`h5_path`) and XDMF v2.0 XML light metadata (`xdmf_path`) for `sq` at simulation time `t`. |
| `export_xdmf_series` | function | Write a single XDMF v2.0 temporal-collection file (`CollectionType="Temporal"`) referencing a sequence of HDF5 snapshots written by `export_xdmf`. |
| `geodynamic_export_fields` | function | Convert the diagnostic result of `semquad_seismic_velocities` into a VTK-ready dictionary of finite nodal scalar arrays (`T_K`, `P_Pa`, `rho`, `alpha`, `cp`, plus `vp`, `vs`,… |
| `invert_semquad_initial_condition` | function | PDE-constrained discrete-adjoint inversion recovering the initial temperature perturbation `theta0` (respecting all Dirichlet and hanging-node constraints) that minimizes: |
| `invert_semquad_parameters` | function | PDE-constrained scalar parameter inversion recovering a subset of physical parameters `params_list` (subset of `[:Ra, :H, :Twall_bot]`) via exact discrete adjoint gradients… |
| `lbfgs_minimize` | function | Zero-dependency limited-memory BFGS minimizer (Nocedal & Wright 2006, Algorithm 7.4) with strong Wolfe line search (Algorithms 3.5-3.6) and optional SPD initial-Hessian… |
| `load_semquad_state` | function | Read a checkpoint written by `save_semquad_state` and rebuild the quadtree from its leaf list. |
| `load_toml_card` | function | Read a TOML parameter card file from `path` and parse it via `parse_toml_card`, resolving any relative `table_path` entries against `dirname(abspath(path))`. |
| `make_card_mesh` | function | Construct the initial `Quadtree` (uniformly refined to `card.mesh.uniform_level` and checked for seam compatibility with `card.geom`) and `SemQuad` space described by a parsed… |
| `make_postprocess_callback` | function | Create a stateful declarative postprocessor `(callback, finalize)` driven by `cfg::PostprocessConfig`. |
| `make_semdgp` | function | Construct the locally conservative discontinuous pressure space `P_{-q}` on the leaves of `qt` and geometry `geom` (`q >= 0`; typically `q = p - 1` for the `Q_p / P_{-(p-1)}`… |
| `make_semquad` | function | Build the continuous Q_p space on the quadtree leaves. The node coordinates are the geometry map applied to the reference nodes: |
| `make_semquad_vanka` | function | Build coupled `(u_K, p_K)` element-patch Vanka local saddle LU factorizations on every leaf of `ss` (`SemQuad` or `SemDGP` pressure). |
| `make_semstokes` | function | Velocity `Q_p` and pressure spaces on the same tree and geometry: |
| `parse_math_expr` | function | Compile a safe, zero-dependency mathematical expression string into a callable `MathExpr2` (`(x, y) -> Float64`) or `MathExpr3` (`(x, y, t) -> Float64`) without invoking… |
| `parse_toml_card` | function | Parse and strictly validate a QuaST TOML parameter card string (using Julia's standard-library `TOML` parser). |
| `refine!` | function | Split one leaf into four children. Returns false at `maxlevel`. |
| `refine_wall_to_min!` | function | Refine leaves whose centers lie within `strip` of the bottom/top walls until they reach at least `min_level`, then balance. |
| `reset_solver_context!` | function | Clear all cached geometry, face-pair, multigrid, pressure, energy-buffer, lagged-saddle, matrix-free `KOp`, and FGMRES workspaces owned by `ctx`, and reset its cumulative… |
| `revolve_actions` | function | Generate the optimal Griewank & Walther (2000) binomial checkpointing schedule for reversing `Nsteps >= 1` time steps using at most `snaps >= 1` checkpoint slots. |
| `revolve_beta` | function | Binomial checkpoint capacity `beta(snaps, reps) = binomial(snaps + reps, reps)` (Griewank & Walther 2000), the maximum number of time steps that can be reversed using `snaps`… |
| `run_semquad_simulation` | function | Run the 2-D Boussinesq convection loop on a quadtree. `theta0` is the perturbation on the conductive base `Tbar` and must vanish on the top/bottom walls (the energy solve imposes… |
| `run_toml_card` | function | Load (or accept a parsed) TOML parameter card, construct its mesh, initial conditions (`[initial_condition]`), optional physics models (`[core_cooling]`, `[melting]`,… |
| `save_semquad_state` | function | Write a schema-versioned (`format_version = CHECKPOINT_FORMAT_VERSION`) HDF5 checkpoint of the quadtree SEM state. |
| `save_toml_card` | function | Serialize a QuaST parameter card to a deterministic TOML v1.0 file that round-trips cleanly through `load_toml_card`. |
| `semquad_amr_passes!` | function | Run `passes` consecutive AMR cycles on the same time level. |
| `semquad_base_advection_integral` | function | Volume integral `int u_z dTbar/dz`. |
| `semquad_cbf_normal_stress` | function | Compute the variationally consistent boundary traction and outward normal stress `sigma_nn = n . sigma . n` (with compression negative, `sigma = 2 eta eps - p I`) along `wall`… |
| `semquad_cbf_theta_flux` | function | Wall flux of the perturbation temperature, `int_wall dtheta/dn ds` (n is the outward normal), from the residual of the energy operator assembled with the same options as the run… |
| `semquad_depth_profile` | function | Compute quadrature-weighted horizontal/radial depth profiles of one or more nodal fields binned into `nz` uniform layers spanning the physical height coordinate `h =`… |
| `semquad_dynamic_topography` | function | Compute the CBF dynamic topography along `wall` (`:top` or `:bottom`) from the normal stress returned by `semquad_cbf_normal_stress`: |
| `semquad_enforce_leaf_budget!` | function | Enforce a hard leaf budget by merging the lowest-error complete sibling quartets until the tree has at most `max_leaves` leaves (or no mergeable quartet is left), re-balancing… |
| `semquad_eval` | function | Evaluate a quadtree SEM field at (x,y). |
| `semquad_exact_residual` | function | The exact residual of the quoted pointwise Nusselt pair against the scheme's own discrete identity (eq. `(ID1)`): |
| `semquad_gravity_geoid` | function | Compute spectral and spatial 2-D gravity (`Delta g`) and geoid (`N = U / g`) anomalies at the top surface, decomposed into internal buoyancy, top dynamic topography, and bottom… |
| `semquad_heat_budget` | function | Volume integrals of the terms of the latent-heat energy budget, on the same quadrature the energy assembly uses (Gauss for the volumes, the wall GLL rule of `semquad_nu_walls`… |
| `semquad_level_stats` | function | Leaf-level histogram plus the finest level in the wall strips (`y <= strip` or `y >= 1-strip`) and in the interior. |
| `semquad_local_mass_conservation` | function | Compute the element-local divergence integral `d_K = int_K div(u_h) dV` on every leaf `K` of `ss.su` (in `ss.su.leaves` order), using the geometry's exact volume measure and… |
| `semquad_max_divergence` | function | Maximum pointwise `\|div u\|` at the GLL nodes of the quadtree. |
| `semquad_mean_T` | function | Volume mean of the full temperature T = Tbar + theta (Gauss quadrature). |
| `semquad_nu_cbf` | function | Wall Nusselt numbers from the consistent boundary flux, in the same normalisation as `semquad_nu_walls` (which is `base_ref - pointwise gradient`). |
| `semquad_nu_energy` | function | Energy Nusselt number `1 + H/2 + <u·grad h θ>` — the volume-mean convective heat-flux functional in Nusselt units, with `u_z` on the box and `upward_velocity(g,x,y,ux,uz) =`… |
| `semquad_nu_walls` | function | Wall Nusselt numbers from the one-sided GLL derivative at the top/bottom leaves, integrated over x: |
| `semquad_plate_diagnostics` | function | Compute surface plate-tectonic kinematic diagnostics along `wall` (`:top` or `:bottom`) on `CartesianBox` or any mapped `AbstractGeometry` (including `PolarAnnulus` wedges and… |
| `semquad_seismic_velocities` | function | Evaluate SI temperature `T_K`, hydrostatic (+ optional dynamic) pressure `P_Pa`, density `rho`, thermal expansivity `alpha`, heat capacity `cp`, and seismic wavespeeds `(vp, vs)`… |
| `semquad_sensitivity_gradient` | function | Compute the exact discrete total derivative `dPhi/dm = dPhi_partial/dm - sum_n lambda_n' * (dR_n/dm)` from solved forward `states` and reverse `adjoints` (a single state/adjoint… |
| `semquad_strain_rate_at` | function | Second invariant of the strain-rate tensor, `\|edot\| = sqrt(0.5 (exx^2 + ezz^2 + 2 exz^2))`, at `(x,y)`; this is the convention used by ASPECT and by `eta_plastic` on the… |
| `semquad_strain_rate_field` | function | Nodal second invariant of the strain-rate tensor, `sqrt(0.5(exx^2+ezz^2+2exz^2))`, computed element-locally with each element's own derivative matrix. |
| `semquad_surface_velocity` | function | RMS and maximum of the velocity magnitude along a horizontal wall, integrated with the wall-adjacent GLL rule (the same one `semquad_nu_walls` uses): |
| `semquad_theta2_divu_integral` | function | Volume integral `int theta^2 div u`. |
| `semquad_vanka_smooth!` | function | Perform `sweeps` multiplicative Gauss-Seidel coupled `(u_K, p_K)` element-patch Vanka sweeps on the reduced saddle system `[Kred Bt; Bs 0] [u; p] = [fu; fp]` with relaxation… |
| `semquad_vep_energy_partition` | function | Volume-averaged mechanical power partition for a visco-elasto-plastic (VEP) step on `CartesianBox` or any mapped geometry, integrating `vep_dissipation` over all Gauss quadrature… |
| `semquad_vrms` | function | Volume RMS velocity on the quadtree (Gauss quadrature, same as `vrms`). |
| `semquad_work_dissipation` | function | Volume integrals of the buoyancy work and the viscous dissipation, |
| `solitary_wave_profile` | function | Exact closed-form 1-D Barcilon & Richter (1986) / Dannberg & Heister (2016) solitary porosity wave for permeability exponent `n = 3` and constant compaction viscosity (`m = 0`),… |
| `solve_semquad_adjoint_revolve` | function | Memory-optimal reverse-mode discrete adjoint solver over `Nsteps = length(dts)` BDF2 time steps using Griewank & Walther (2000) binomial Revolve checkpointing with at most… |
| `solve_semquad_adjoint_steady` | function | Solve the discrete coupled adjoint linear system `J' * lambda = dPhi_dx` at state `(theta, ux, uz, pv)` using upper block-triangular preconditioned Krylov iteration (mirroring… |
| `solve_semquad_adjoint_transient` | function | Reverse-mode checkpointed discrete adjoint solver over a forward transient trajectory `trajectory = [(theta=..., ux=..., uz=..., pv=..., dt=...), ...]` of length `Nsteps` (step 1… |
| `solve_semquad_darcy_compaction` | function | Operator-split SPD Darcy–compaction elliptic solver on the conforming `Q_p` quadtree space `sq` (McKenzie 1984; Dannberg & Heister 2016): |
| `solve_semquad_energy` | function | One implicit BDF2 (or backward-Euler) step of |
| `solve_semquad_porosity_step` | function | Advance the continuous `Q_p` porosity field `phi` over one time step `dt` using the solid-frame two-phase conservation equation (Dannberg & Heister 2016): |
| `solve_semquad_stokes_anderson` | function | Solve a steady nonlinear variable-viscosity Stokes problem where the viscosity closure depends on `(u, p)` (`make_eta(u, p) -> eta_fun(x, y)`) using Walker & Ni (2011)… |
| `solve_semquad_stokes_var` | function | Variable-viscosity quadtree Taylor-Hood Stokes solve. The weak form is |
| `solve_semquad_two_phase_stokes` | function | Coupled 2-D three-field `(u_s, p_t, p_c)` Taylor–Hood Darcy–Stokes compaction solver (McKenzie 1984; Dannberg & Heister 2016) on a continuous-pressure `SemStokes` space (`ss.sp`… |
| `solve_semquad_volatile_step` | function | Advance a bulk equilibrium volatile concentration `X` (e.g. `X_H2O`) in two-phase flow with solid/melt partition coefficient `D_part = X_s / X_f > 0`: |
| `transfer_semquad` | function | Move a continuous quadtree SEM field from mesh `old` onto mesh `new`. |
| `wall_graded_tree` | function | Uniform tree at `base`, then geometric wall refinement: a leaf at distance `d` from the nearest wall is refined while its level is below `min(wall_level, base +`… |
| `with_solver_context` | function | Execute `f()` with `ctx` bound as the active `SolverContext` for the current task (restoring any outer context on return or exception). |
| `write_depth_profile_csv` | function | Write a horizontal/radial depth profile produced by `semquad_depth_profile` to a deterministic comma-separated table at `path`. Returns `String(path)`. |
| `write_history_csv` | function | Write the step-by-step time-series history returned by `run_semquad_simulation` (`res.history`, either `Vector{Vector{Float64}}` or a `nsteps x ncols` matrix) with column headers… |

## Tier 2: Geometry and physics (`:geometry_physics`, 213 exports)

Stable in 0.2.x; geometry dispatch interface and physical constitutive closures.

| Symbol | Kind | Summary |
|---|---|---|
| `AbstractGeometry` | type | A global map from the logical rectangle `[0,Lx] x [0,1]` to the physical domain, plus its derived metrics and boundary classification. |
| `AbstractSurfaceProcess` | type | Abstract supertype for 1-D surface erosion/deposition models coupled into `advance_free_surface` and `run_semquad_simulation` via `surface_process` / `fs_surface_process`. |
| `AffineBox` | type | Stage-0 validation geometry: the box under a general affine map |
| `AxisymmetricShell` | type | 2-D axisymmetric spherical shell geometry in meridian coordinates `(x, y) = (R, z) = (r cos phi, r sin phi)` with radius `r in [R0, R1]` and latitude `phi in [phi_min, phi_max]`… |
| `BoxFaceMetric` | type | The box face metric: `half` is the historical face factor `0.5*hy` on an x-face / `0.5*hx` on a y-face (GEOM_DESIGN E8), and `(nx,ny)`/`(tx,ty)` are the outward unit normal and… |
| `BoxLeafMetric` | type | The box metric: the seven scalars every box kernel reads, built once per leaf and constant across the leaf. `ihx = 2.0/hx`, `ihy = 2.0/hy` (the literal reciprocals the code forms… |
| `CartesianBox` | type | Production geometry: the axis-aligned box `[0,Lx] x [0,1]` under the identity map `(x,y) = (Lx*S, T)`. |
| `CompositeIsoState` | type | Diagnostics of one `comp_rule = :isostress` quadrature-point solve, returned by `composite_isostress_state`: |
| `CoreCoolingModel` | type | 1-D parameterized planetary core cooling model coupling the bottom CMB Dirichlet temperature `T_cmb(t)` to the mantle CMB heat flux `q_cmb(t)`: |
| `CurvedBox` | type | Stage-0 validation geometry: a smooth non-affine map with an analytic inverse and one curved side, |
| `DGField` | type | Locally conservative Discontinuous Galerkin (`Q_p` GLL nodal) compositional field living on the leaves of a 2:1-balanced quadtree (`CartesianBox`, `CurvedBox`, `PolarAnnulus`… |
| `FluvialPelagicProcess` | type | Coupled subaerial fluvial incision + marine pelagic sedimentation and diffusion surface process model (Whipple & Tucker 1999; Braun & Willett 2013): |
| `FreeSurfaceAnnulus` | type | Production annular ALE free-surface geometry (`FreeSurfaceAnnulus <: AbstractGeometry`): a smoothly deformed 2-D polar annulus (bounded wedge `seam = :wall` or closed periodic… |
| `FreeSurfaceBox` | type | Production ALE free-surface geometry: a smoothly deformed box mapping the logical rectangle `[0, 1]^2` onto |
| `K_to_nd` | function | Convert absolute temperature `[K]` to nondimensional temperature `(T_K - T_surf) / dT`. |
| `KatzMeltingModel` | type | Hydrous/anhydrous mantle peridotite partial melting parameterization following Katz, Spiegelman & Langmuir (2003, Table 2). |
| `LogicalBoundary` | type | One logical side of the domain and its physical meaning: `side` is the logical side (`:xminus`, `:xplus`, `:yminus`, `:yplus`), `kind` its physical type (`:wall`, `:periodic`,… |
| `MPa_to_nd` | function | Convert stress/pressure/modulus in `[MPa]` to nondimensional stress units. |
| `MantleScales` | type | Physical SI reference scale set for converting between QuaST's nondimensional variables and SI / geodynamic units. |
| `MappedFaceMetric` | type | The mapped face metric: arrays over the `nq` face quadrature points, one entry per point: the face Jacobian `ds/dq`, the outward unit normal `(nx,ny)`, the positive tangent… |
| `MappedLeafMetric` | type | The mapped metric: flat leaf-major arrays over the `nq x nq` quadrature points, built once per `(geometry, leaf, p, nq)` and only read in the kernel loops. `jinv[1..4]` are the… |
| `MaterialModel` | type | Multi-lithology composite material model coupling a vector of `MaterialSpec` entries to compositional fields (from a `TracerSwarm` or Eulerian composition fields). |
| `MaterialSpec` | type | Independent physical and rheological specification for a single rock lithology or compositional unit (e.g. background mantle, oceanic crust, continental lithosphere, LLSVP pile). |
| `Myr_to_nd` | function | Convert time in `[Myr]` to nondimensional thermal-diffusion time. |
| `NonlinearHillslopeProcess` | type | Critical-slope nonlinear hillslope diffusion model (Roering, Kirchner & Dietrich 1999, *Water Resour. Res.* 35:853–870): |
| `Pa_s_to_nd` | function | Convert viscosity in `[Pa s]` to nondimensional viscosity. |
| `PolarAnnulus` | type | Stage 0.5a geometry: the 2-D polar annulus `R0 <= r <= R1`, `0 <= phi <= Φ`, a wedge of the plane with an inner and an outer circular wall and (for the wedge) two radial seam… |
| `Tbar` | function | 1-D Cartesian steady conductive base temperature profile `(1 - z) + (H / 2) * z * (1 - z)` for internal heating rate `H` on `z in [0, 1]`. |
| `ThermoTable` | type | Immutable 2-D `(T, P)` thermodynamic property lookup table in SI units (`T` in K, `P` in Pa, `rho` in kg/m^3, `alpha` in 1/K, `cp` in J/(kg K), `vp`/`vs` in m/s), loaded from… |
| `TracerSwarm` | type | Lagrangian Particle-in-Cell (PIC) tracer swarm carrying `nfields >= 1` compositional fields and optional particle-borne history variables on a QuaST quadtree mesh (`CartesianBox`… |
| `WaterLoadModel` | type | Hydrostatic ocean/water-column loading model on a free surface (Crameri et al. 2012; Rose et al. 2017): wherever surface elevation `h < y_sea`, the water column of depth `y_sea -`… |
| `advance_core_temperature` | function | Advance the nondimensional CMB temperature `T_cmb` over time step `dt` from time `t` to `t + dt` using a second-order midpoint / trapezoidal RK2 integrator on `C_core_eff(T)`… |
| `advance_dg_field!` | function | Advance the discontinuous Galerkin compositional field `dg` in place over time step `dt` using 3rd-order Shu–Osher SSP-RK3 with automatic CFL substepping (`dt_sub <= cfl * h_min`… |
| `advance_free_surface` | function | Advance the free-surface elevation profile(s) of `g` over time step `dt` by solving the 1-D kinematic free-surface equation along the top/outer (`top = true`) and/or bottom/inner… |
| `advance_tracer_plastic_strain!` | function | Advance particle-borne accumulated plastic strain weakening `swarm.chi in [0, 1]` over one time step `dt` using an unconditionally stable backward-Euler ODE step at each… |
| `advance_tracer_stress!` | function | Advance particle-borne deviatoric Maxwell stress `(swarm.txx, swarm.tyy, swarm.txy)` over one step `dt` by sampling the local physical strain rate and spin at each particle's… |
| `advect_tracers!` | function | Advect all particles of `swarm` in physical coordinates `(x, y)` through the velocity field `(ux, uz)` on `sq` over time step `dt` using midpoint RK2 (`scheme = :rk2`, default)… |
| `ale_mesh_velocity` | function | Compute the 2-D ALE mesh velocity `(u_mesh_x, u_mesh_z) = (x_new - x_old, y_new - y_old) / dt` at every global node of `sq` (built on `g_old`) as a free-surface geometry… |
| `ale_mesh_velocity_z` | function | Compute the vertical ALE mesh velocity `u_mesh_z = (y_new - y_old) / dt` at every global node of `sq` (built on `g_old`) as the free-surface geometry deforms from `g_old` to… |
| `basis_grad` | function | Physical gradient of the tensor-product basis function `(i,j)` at the quadrature point `(qx,qy)`. |
| `boundaries` | function | The logical boundary registry, in `(:xminus, :xplus, :yminus, :yplus)` order. |
| `boundary_measure` | function | Physical length of one logical boundary side, integrated with the GLL wall rule the box wall bodies use (E8). |
| `cm_yr_to_nd` | function | Convert velocity in `[cm/yr]` to nondimensional velocity. |
| `composite_Tnd` | function | Nondimensional absolute temperature used by the `:composite` Arrhenius exponents: `T + eta_T0`, optionally floored at `comp_Tcut` (`0` = no floor). `T` is the code's… |
| `composite_inv_eta` | function | The two inverse viscosities of the `:composite` law evaluated at the total strain rate, i.e. the `comp_rule = :isostrain` combination: |
| `composite_isostress_state` | function | Solve the isostress partition of the creep mechanisms at one quadrature point -- ASPECT's `diffusion_dislocation` law (plus optional Peierls low-T exponential creep when… |
| `control_tracer_population!` | function | Enforce per-leaf particle count bounds `[min_per_leaf, max_per_leaf]` on `sq` (typically called after AMR refinement or coarsening). |
| `core_heat_capacity` | function | Effective nondimensional core heat capacity `C_core_eff(T_cmb) = C_core + C_ic(T_cmb)`, including inner-core latent and gravitational heat capacity when `T_cmb < T_ic_start`. |
| `core_radiogenic_heating` | function | Nondimensional core radiogenic heat production `Q_rad(t) = Q_rad0 * 2^(-t / half_life)`. |
| `dTbar` | function | Vertical derivative `dTbar/dz = -1 + (H / 2) * (1 - 2z)` of `Tbar`. |
| `depth` | function | Physical nondimensional depth `1 - height(g, x, y)` measured downward from the top/outer boundary. |
| `deta_composite_at` | function | Analytic derivatives of `:composite`, in the same nondimensional units as `eta_composite_at`. The two combination rules have different derivatives. |
| `deta_dT_at` | function | Derivative `d eta / d T` of the temperature-dependent viscosity laws, used by the analytic tangent-linear Newton map (`driver/step_newton.jl`) and discrete adjoint. |
| `dg_entrainment` | function | Compute the van Keken et al. (1997) entrainment diagnostic directly on a `DGField`: the fraction of total compositional mass residing above physical height `y_above` (i.e.… |
| `dg_limit_bounds!` | function | Apply the Zhang & Shu (2010, JCP 229:3091–3120) positivity/bound-preserving scaling limiter to every leaf of `dg`: |
| `dg_mass` | function | Compute the exact integrated total mass `int_Omega C dV` (or density-weighted mass `int_Omega rho(x, y) C dV` when `rho_fun !== nothing`) of `dg` on `sq`. |
| `dg_to_semquad` | function | Project a discontinuous `DGField` onto continuous `SemQuad` nodal values via lumped GLL mass averaging (preserving the global integral `sum_i M_i C_i` on conforming meshes). |
| `dissipation_number` | function | Dissipation number `Di = alpha * g * D / cp`. |
| `element_inverse` | function | The inverse map. The 5-argument form is the leaf-reference one the point evaluation/transfer use (the caller knows the leaf); the 4-argument form is the global logical one used… |
| `element_jacobian` | function | The element Jacobian `J = (x_xi, x_eta, y_xi, y_eta)` of the map from the leaf reference square and its determinant. |
| `element_map` | function | Physical coordinates of the leaf reference point `(xi,eta)` in leaf `lf`. |
| `eta_at` | function | Viscosity at temperature `T` and height `z` (z = 0 bottom, 1 top). |
| `eta_composite_at` | function | Effective viscosity of the `:composite` law at temperature `T`, strain-rate invariant `edot = sqrt(0.5 edot:edot)` and height `z` (0 bottom, 1 top). |
| `eta_melt_factor` | function | Exponential melt-weakening viscosity prefactor `exp(-alpha_melt * clamp(phi, 0, phi_cap))` (Hirth & Kohlstedt 2003). Returns `1.0` identically when `phi <= 0` or `alpha_melt == 0`. |
| `eta_ref_namedtuple` | function | Return `(rho=sc.rho0, g=sc.g, alpha=sc.alpha, dT=sc.dT, d=sc.D, kappa=sc.kappa)` for direct use with `run_semquad_simulation(...; eta_ref_scale=...)`. |
| `face_jacobian` | function | Arc-length Jacobian `ds/dq` of a leaf face at face quadrature point `q` (constant `h/2` on a `BoxFaceMetric`). |
| `face_metric` | function | Face metric of `side in (:xminus, :xplus, :yminus, :yplus)` for one leaf. |
| `face_normal` | function | Unit outward normal `(n_x, n_y)` of a leaf face at face quadrature point `q`. |
| `face_point` | function | Physical face quadrature point. |
| `face_tangent` | function | Unit tangent `(t_x, t_y)` of a leaf face at face quadrature point `q`. |
| `face_weight` | function | Face quadrature weight `ds/dq * gl_w[q]`. The box method `half*gl_w[q]` is the historical `0.5*h*gl_w[q]` (GEOM_DESIGN E8) with `half = 0.5*h` stored. |
| `fs_bot_elevation` | function | Evaluate the bottom free-surface elevation perturbation `b(x)` (relative to `y = 0`) at horizontal coordinate `x in [0, g.Lx]`. |
| `fs_mean_elevation` | function | Exact mean elevation `(1 / Lx) * int_0^{Lx} h(x) dx` of the top (`side = :top`) or bottom (`side = :bottom`) free-surface spline. |
| `fs_top_elevation` | function | Evaluate the top free-surface elevation perturbation `h(x)` (relative to `y = 1`) at horizontal coordinate `x in [0, g.Lx]`. |
| `geometry_identity` | function | The canonical identity of a geometry: its kind and every shape parameter, in a fixed order, formatted so that equal geometries give equal strings and a different geometry cannot… |
| `geometry_name` | function | Return the canonical symbolic kind name of geometry `g` (e.g. `:CartesianBox`, `:AffineBox`, `:CurvedBox`, `:PolarAnnulus`). |
| `geometry_stamp` | function | Deterministic 64-bit stamp of the geometry's canonical identity: a type tag and the raw bit pattern of every shape parameter. |
| `global_logical` | function | Global logical position in `[0,1]^2` of the leaf reference point `(xi,eta)` of leaf `lf = (level, ix, iy)`. `lay` is the `Quadtree` (or a `SemQuad`, which carries the same layout… |
| `grad_height` | function | Physical spatial gradient `(dh/dx, dh/dy)` of `height` at `(x, y)`. |
| `grain_active` | function | Return `true` when microphysical grain-size evolution or grain-size-dependent diffusion creep is enabled on `pr` (`grain_m > 0 \|\| grain_k > 0 \|\| grain_recryst > 0`). |
| `grain_dislocation_work` | function | Compute the nodal dislocation-creep mechanical work rate `Psi_disl = 2 * tau_II * edot_disl` (paleowattmeter driving term) on `sq`. |
| `grain_equilibrium_size` | function | Steady-state paleowattmeter equilibrium (piezometer) grain size (Austin & Evans 2007; Rozel et al. 2011): |
| `grain_growth_rate` | function | Arrhenius normal grain-growth rate constant `G_g(T, z) = grain_k * exp(-(grain_E + grain_V * (1 - z)) / T_nd)` with `T_nd = max(composite_Tnd(T, pr), 1e-12)`. |
| `grain_size_react_step` | function | Advance the local grain-size reaction ODE |
| `gravity` | function | Unit inward gravitational direction vector at `(x, y)` (`(0, -1)` on a box, `-e_r` on `PolarAnnulus`). |
| `gravity_magnitude` | function | Nondimensional gravitational acceleration magnitude `\|g\|` at `(x, y)`. |
| `height` | function | Physical vertical/radial height coordinate `h(x, y)` in `[0, 1]` used by depth-dependent physics closures (`y` on `CartesianBox`, `r - R0` on `PolarAnnulus`). |
| `height_laplacian` | function | Physical Laplacian `div(grad height)` at `(x, y)` (`0.0` on a box, `1/r` on a 2-D `PolarAnnulus`). |
| `init_dg_field` | function | Initialize a discontinuous Galerkin `DGField` on `sq`. |
| `init_tracers` | function | Seed a `TracerSwarm` over all leaves of `sq` (box or mapped geometry). |
| `jacobian_inverse` | function | `J^{-T}` of `element_jacobian`, in row-major component order `(xi_x, eta_x, xi_y, eta_y)`. |
| `katz_liquidus` | function | Peridotite full liquidus temperature `[°C]` at pressure `P_GPa` `[GPa]` (Katz et al. 2003, Eq. 10; optional `X_H2O` `[wt%]` evaluates hydrous depression at `F = 1`). |
| `katz_liquidus_lherz` | function | Lherzolite liquidus temperature `[°C]` at pressure `P_GPa` `[GPa]` (Katz et al. 2003, Eq. 5; optional `X_H2O` `[wt%]` applies hydrous depression at `F = 0`). |
| `katz_melt_derivatives` | function | Return equilibrium melt fraction `F` and its partial derivatives `dF/dT` `[1/°C]` and `dF/dP` `[1/GPa]` at `(T_C, P_GPa, X_H2O)`. |
| `katz_melt_fraction` | function | Equilibrium peridotite melt fraction `F in [0, 1]` at temperature `T_C` `[°C]`, pressure `P_GPa` `[GPa]`, and bulk water content `X_H2O` `[wt%]` (Katz et al. 2003). |
| `katz_solidus` | function | Peridotite solidus temperature `[°C]` at pressure `P_GPa` `[GPa]` and bulk water content `X_H2O` `[wt%]` (Katz et al. 2003, Eqs. 4 & 16–18). |
| `km_to_nd` | function | Convert length/depth/topography in `[km]` to nondimensional length units. |
| `latent_scale_namedtuple` | function | Return `(rho_ref=sc.rho0, cp=sc.cp, dT=sc.dT, g=sc.g, d=sc.D, T_surface=sc.T_surf/sc.dT)` for direct use with `per_phase_latent`. |
| `leaf_measure` | function | Physical 2-D measure of one leaf. |
| `leaf_metric` | function | The mapped leaf metric of a non-box geometry at the `fd.nq x fd.nq` quadrature points (the map, Jacobian and inverse are evaluated once per point; the kernels only index the… |
| `leaf_min_size` | function | Physical element size for the CFL/hmin path (GEOM_DESIGN E15). |
| `leaf_normal_size` | function | Physical extent of one leaf along the outward normal of the logical face `side` — the `h` of the `(h/2) * int [du/dn]^2 ds` AMR indicator and of every other face-normal length… |
| `leaf_ref` | function | Leaf reference coordinates of the global logical point `(S,T)` known to lie in leaf `lf`; the inverse of `global_logical`. |
| `leaf_vertical_size` | function | Physical extent of one leaf along the height direction (max `height` minus min `height` over the leaf corners: for a linear `h` that is the projection of the element onto `grad`… |
| `load_perplex_table` | function | Parse a Perple_X `werami` 13-line ASCII `.tab` lookup table into a SI `ThermoTable`. |
| `load_thermo_table` | function | Load a 2-D `(T, P)` mineral-physics thermodynamic lookup table from disk into a SI `ThermoTable`. |
| `locate_leaf` | function | The leaf containing the physical point `(x,y)`. |
| `locate_leaf_logical` | function | Locate the leaf containing the global logical point `(S,T)` by an O(maxlevel) index descent from the level-0 base cells. `leaves` is the set of leaf keys (passed in to avoid… |
| `logical_map` | function | The global map from the global logical coordinate `(S,T) in [0,1] x [0,1]` to physical coordinates. `S`/`T` are the normalised logical coordinates `element_map` builds from the… |
| `mGal_to_si` | function | Convert gravity anomaly in `[mGal]` to SI `[m/s^2]`. |
| `mW_m2_to_nd` | function | Convert heat flux in `[mW/m^2]` to nondimensional heat-flux units. |
| `mantle_scale_summary` | function | Return all derived characteristic scales of `sc`: `(Ra, Di, t0_s, t0_Myr, u0_m_s, u0_cm_yr, edot0_s, sigma0_Pa, sigma0_MPa, q0_W_m2, q0_mW_m2, H0_W_kg, T0_nd)`. |
| `material_average` | function | Combine positive (or general, for `:arithmetic`) property values `vals` with non-negative normalised `weights` using `:arithmetic`, `:harmonic`, or `:geometric` averaging. |
| `material_eta` | function | Evaluate the full visco-plastic effective viscosity of a single `MaterialSpec` at temperature `T`, nondimensional height `h` (depth `1 - h`), strain-rate second invariant `edot`,… |
| `material_mix_B` | function | Evaluate the averaged compositional buoyancy ratio `B` across `model`. |
| `material_mix_G` | function | Evaluate the averaged Maxwell shear modulus `G` across `model`. |
| `material_mix_H` | function | Evaluate the averaged radiogenic internal heating rate `H` across `model`. |
| `material_mix_eta` | function | Evaluate the averaged visco-plastic viscosity across all lithologies in `model` for volume fractions `weights`. |
| `material_mix_k` | function | Evaluate the averaged thermal conductivity `k` across `model` for volume fractions `weights`. |
| `material_mix_thermo` | function | Evaluate volume-/mass-averaged SI thermodynamic properties across all lithology `ThermoTable`s in `model` at temperature `T_K` [K] and pressure `P_Pa` [Pa] for volume fractions… |
| `material_plastic_strain_rate` | function | Return the plastic strain rate (`edot` when on the yield surface, `0.0` otherwise) for a single `MaterialSpec`. |
| `material_weights` | function | Allocating variant of `material_weights!` returning a fresh vector of normalised lithology volume fractions of length `nmat`. |
| `material_weights!` | function | Compute normalised non-negative lithology volume fractions from compositional values `C_vals` (length `nC`) for `nmat` materials (`nmat == nC + 1` with background `materials[1]`,… |
| `maxwell_force_stress` | function | The previous step's deviatoric stress as the momentum equation sees it (2b step 2), i.e. the elastic force term `div(tau)` of ASPECT's viscoelastic formulation. |
| `maxwell_stress_corotate` | function | The objective (co-rotational, Jaumann) part of the Maxwell stress update: the in-plane components of `tau + dt*(W tau - tau W)` for the deviatoric stress `tau = [txx txy; txy`… |
| `maxwell_stress_corotate_exact` | function | Exact 2-D matrix-exponential Jaumann co-rotation `exp(dt W) tau exp(-dt W)` of the symmetric in-plane stress tensor `tau = [txx txy; txy tyy]` under spin `W = [0 wxy; -wxy 0]`. |
| `maxwell_stress_exact` | function | The continuous solution of the same equation from rest, |
| `maxwell_stress_exact_corotational` | function | The continuous solution from rest of the objective Maxwell equation |
| `maxwell_stress_step` | function | One backward-Euler step of the Maxwell relaxation |
| `measure_weight` | function | Optional positive physical weight multiplying `det J` and every face Jacobian (GEOM_DESIGN §2.3): `1.0` on every plane geometry, so the kernels ignore it in cut 1. |
| `minimum_leaf_height` | function | Minimum `leaf_vertical_size` over the tree: the history `hmin` of `driver/diagnostics_row.jl`. |
| `minimum_leaf_size` | function | Minimum `leaf_min_size` over the tree: the CFL `hmin` of `driver/run.jl`. |
| `nd_to_K` | function | Convert nondimensional temperature `T_nd` to absolute Kelvin `[K]` (`T_surf + dT * T_nd`). |
| `nd_to_MPa` | function | Convert nondimensional stress/pressure/modulus `sig_nd` to megapascals `[MPa]`. |
| `nd_to_Myr` | function | Convert nondimensional time `t_nd` to millions of years `[Myr]`. |
| `nd_to_Pa_s` | function | Convert nondimensional viscosity `eta_nd` to `[Pa s]`. |
| `nd_to_cm_yr` | function | Convert nondimensional velocity `u_nd` to `[cm/yr]`. |
| `nd_to_km` | function | Convert nondimensional length/depth/topography `z_nd` to kilometres `[km]`. |
| `nd_to_mW_m2` | function | Convert nondimensional heat flux `q_nd` (e.g. Nusselt number) to `[mW/m^2]`. |
| `nondim_melt_state` | function | Map nondimensional QuaST temperature `T_nd` and height `h in [0, 1]` to SI `(T_C, P_GPa)` via `sc` (and `pr.refstate` hydrostatic pressure when present) and evaluate the Katz… |
| `nu_wall_sides` | function | The two logical sides whose wall heat flux defines the Nusselt pair, ordered `(bottom/hot, top/cold)`. |
| `params_from_si` | function | Construct a validated nondimensional `Params` from SI physical inputs using `sc::MantleScales`: |
| `peierls_active` | function | Return `true` when Peierls low-temperature exponential creep is enabled on `pr` (`pr.eta_law === :composite && pr.peierls_A > 0.0`). |
| `peierls_eta_at` | function | Unclipped Peierls effective viscosity `eta_P = tau / (2 * ed)` obtained by inverting `peierls_strain_rate(tau, T, z, pr) == max(edot, comp_eps_min)` in log-stress space with… |
| `peierls_strain_rate` | function | Peierls low-temperature exponential creep strain rate (Mei et al. 2010; Kameyama et al. 1999; ASPECT `peierls_creep` exact formulation): |
| `per_phase_latent` | function | A copy of `phases` in which every `latent` coefficient is filled in from `phase_latent_coefficient`, evaluated at each transition's own reference temperature `semquad_base_T(pr,`… |
| `perimeter` | function | Analytic perimeter `2*(Lx + 1)` of the box (GEOM_DESIGN E12). The box path must return the historical expression. |
| `phase_d2gamma_dT2` | function | `d^2 Gamma / dT^2` (analytic), the second derivative the apparent-heat-capacity Newton tangent needs (`Gamma_T` is `phase_dgamma_dT`): |
| `phase_d2gamma_dzdT` | function | `d^2 Gamma / (dz dT)` (analytic) = `d(Gamma_z)/dT`, needed by the latent source tangent (`Gamma_z` is `phase_dgamma_dz`): |
| `phase_dgamma_dT` | function | `dGamma/dT` (analytic). |
| `phase_dgamma_dz` | function | `dGamma/dz` (analytic). |
| `phase_gamma` | function | Phase fraction `Gamma` in [0,1]. |
| `phase_latent_coefficient` | function | The latent-heat coefficient of one transition in the nondimensional units of the energy equation, from ASPECT's entropy change of a phase transition… |
| `project_tracer_property_to_semquad` | function | Project an arbitrary per-particle scalar vector `values` (length `length(swarm)`) onto the `SemQuad` nodal space `sq` with hanging-node conformity enforced on `qt`. |
| `project_tracers_to_leaves` | function | Compute the arithmetic cell average (Tackley & King 2003 tracer-ratio average) of compositional field `field` on every leaf of `sq`. Leaves with zero particles receive `fallback`. |
| `project_tracers_to_semquad` | function | Project compositional field `field` of `swarm` onto the `SemQuad` nodal space `sq` with hanging-node conformity enforced on `qt`. Delegates to `project_tracer_property_to_semquad`. |
| `quad_point` | function | Physical quadrature point. The box method is the historical point map (GEOM_DESIGN E3); the mapped method returns the precomputed array entry. |
| `quad_weight` | function | Volume weight of quadrature point `(qx,qy)`: `det J` for a mapped metric, the stored `wfac` for a box metric (which the caller multiplies by the rule weights), i.e. the… |
| `rayleigh_number` | function | Thermal Rayleigh number `Ra = rho0 * g * alpha * dT * D^3 / (kappa * eta0)`. |
| `relocate_tracers!` | function | Re-assign every particle's cached owner leaf `swarm.leaf` on `sq` (required after AMR refinement/coarsening or after loading a checkpoint). |
| `semquad_P_hydro` | function | Dimensionless hydrostatic reference pressure at height `z in [0, 1]` (zero at the top boundary `z = 1`, increasing downward in units of `rho0 * g * D` for `eos = :table` and… |
| `semquad_Tad` | function | Adiabatic temperature at height `z` (0 = bottom, 1 = top). |
| `semquad_alpha` | function | Reference thermal expansivity `alpha(z)` at height `z in [0, 1]`. |
| `semquad_base_T` | function | Base-state temperature used where the full T is needed (adiabatic heating). |
| `semquad_base_gradient` | function | Base-state vertical derivative used by the energy assembly. |
| `semquad_base_laplacian` | function | Laplacian of the base temperature. |
| `semquad_cp` | function | Reference specific heat capacity `c_p(z)` at height `z in [0, 1]`. |
| `semquad_dTad_dz` | function | Adiabatic gradient dTad/dz at height `z` (negative: temperature drops upward). |
| `semquad_deta_chi` | function | Derivative of the visco-plastic viscosity with respect to the weakening field, |
| `semquad_deta_dp` | function | Pressure derivative of the visco-plastic viscosity, `deta/dp`. |
| `semquad_deta_dp_eps` | function | Strain-rate derivative of the visco-plastic viscosity, `d eta / d edot`. |
| `semquad_deta_tosi` | function | Analytic derivatives of the Tosi viscosity with respect to the strain-rate invariant `eps_II = sqrt(0.5 edot:edot)` and temperature, in the same nondimensional units as… |
| `semquad_dp_deta_T` | function | Temperature derivative of the visco-plastic viscosity, `d eta / d T`: the viscous branch's `deta_dT_at` when the viscous branch wins, zero in the plastic branch (the yield stress… |
| `semquad_drho_dz` | function | `drho/dz` of the reference state (EOS: from the integrated equation of state). |
| `semquad_entrainment` | function | Entrainment diagnostic of a compositional field `C_field` (van Keken et al. 1997; Tackley & King 2003): |
| `semquad_eta_at` | function | Viscosity at `(x,y)` used by the quadtree convection loop: |
| `semquad_eta_tosi` | function | Tosi viscoplastic viscosity at absolute temperature `T`, strain-rate invariant `eps_II = sqrt(0.5 edot:edot)` and height `y`. |
| `semquad_latent_active` | function | `true` when the energy equation must carry the latent-heat terms: a non-empty `phases` list and a non-zero coefficient (`latent_L` in `:global` mode, at least one per-phase… |
| `semquad_latent_coeff` | function | The latent coefficient actually applied to transition `pt`: `pr.latent_L` in `latent_mode = :global` (bitwise the historical value) or `pt.latent` in `:per_phase`. |
| `semquad_latent_coefficients` | function | `semquad_latent_coeff` for the whole list, materialised once per assembly (the quadrature loop then indexes a `Vector{Float64}` instead of testing a `Symbol` per quadrature point). |
| `semquad_phase_buoyancy` | function | Upward body force (already multiplied by `Ra`) from the phase anomalies at height `y` and perturbation temperature `theta`. Zero for an empty `phases`. |
| `semquad_plastic_strain_rate` | function | The plastic strain rate that drives the weakening field: the second invariant of the total strain rate `edot` when the plastic branch is active (`eta_pl < eta_v`, i.e. the… |
| `semquad_rho` | function | Reference density `rho(z)` at height `z in [0, 1]` from the integrated EOS profile (if present), user `rho_fun`, or constant `rs.rho0`. |
| `semquad_spin_component` | function | Nodal off-diagonal component of the spin (the antisymmetric part of the velocity gradient) on the scalar layout of `sq`: |
| `semquad_visco_plastic_eta` | function | Viscosity at absolute temperature `T` (height `y`, depth `d = 1-y`) with the plastic branch: `min(eta_visc, tau_y/(2 edot))`, then the `eta_min/eta_max` clip. |
| `semquad_weak_factor` | function | The single source of truth for the strain-weakening factor |
| `semquad_weak_stats` | function | Diagnostics of a weakening field: `(min, max, mean, frac)` with `frac` the fraction of nodes with `chi > 0.5`. |
| `semquad_weakening_jvp` | function | Velocity-direction part of the weakening residual, `Cfree' * C(du) * chi`, where `C(du)` is the scalar advection operator of the velocity perturbation (`parts.Cfree' * A * chi`… |
| `semquad_weakening_parts` | function | Assemble the implicit BDF2 operator of one weakening step and return a named tuple `(M, C, Mg, A, rhs, one, Cfree, u0, Ar, ca, cb, cc, firststep, g)`. |
| `semquad_weakening_source_g` | function | Return the closure `g(x,y) = eps_pl(x,y)/weak_eps_ref` of the state `(theta, ux, uz, pv, chi)` at an arbitrary `(x,y)` (the yielding indicator uses `chi`, so the caller passes… |
| `semquad_yield_cohesion` | function | Depth-dependent cohesion profile `c(d) = yield_c + yield_c_grad*d` with `d = 1-y` (depth measured down from the top wall, `y` is the height). |
| `semquad_yield_friction` | function | Depth-dependent friction coefficient (the pressure coefficient of the Drucker-Prager cone) `mu(d) = sin(yield_phi) + yield_mu_grad*d`, `d = 1-y`. |
| `semquad_yield_stress` | function | Drucker-Prager yield stress with optional Rankine/Griffith tensile cutoff (`pr.yield_tensile`): |
| `si_to_mGal` | function | Convert SI gravity anomaly `[m/s^2]` to milligals `[mGal]` (`1 mGal = 1e-5 m/s^2`). |
| `solve_semquad_composition_ev` | function | Advance a continuous `SemQuad` compositional field `C` over one implicit BDF2 (or backward-Euler when `firststep = true`) step solving |
| `solve_semquad_grain_size` | function | Advance the nodal microphysical grain-size field `d` over one time step `dt` using positivity-preserving Strang splitting: |
| `solve_semquad_maxwell_advect` | function | Advance the three nodal deviatoric Maxwell stress components `(txx, tyy, txy)` over one Eulerian advection step of size `dt` on `CartesianBox` (bounded or horizontally periodic)… |
| `solve_semquad_weakening` | function | One implicit BDF2 step of the strain-weakening field: returns the clamped `chi` of the new time level, or the assembled parts when `return_parts=true` (the per-step Newton needs… |
| `spd_factor` | function | Port of ASPECT `Utilities::compute_spd_factor`: returns alpha in (0,1] that scales the geometric Jacobian term so the effective viscous modulus stays SPD. |
| `thermo_eval` | function | Evaluate thermodynamic properties and density partial derivatives at SI temperature `T` (K) and pressure `P` (Pa) from `tbl`. |
| `thermo_table_from_functions` | function | Construct a `ThermoTable` by sampling analytical SI closures `f(T_K, P_Pa)` on grids `T_grid` (K) and `P_grid` (Pa). |
| `total_measure` | function | Physical measure of the whole domain (area in 2-D). |
| `transfer_dg_field` | function | Transfer a `DGField` from `(sq_old)` to an adapted mesh `(sq_new, qt_new)` with exact local and global mass conservation and exact `Q_p` polynomial reproduction: |
| `update_melt_depletion!` | function | Irreversible batch/threshold-extraction melting update: |
| `upward_velocity` | function | The velocity component along the physical height gradient `u . grad h` — the generalisation of the Cartesian `u_z` used by every directional physics term (base-state advection,… |
| `vep_dissipation` | function | Compute the exact local thermodynamic energy partition of one visco-elasto-plastic (VEP) return-mapping step (Thielmann & Kaus 2012; Kaus & Podladchikov 2006; Gerya 2019),… |
| `vep_nodal_state` | function | Evaluate `vep_return_map` at every node of `sq` from the velocity `(ux, uz)`, previous deviatoric stress `(txx, tyy, txy)`, purely viscous nodal viscosity `eta_v`, shear modulus… |
| `vep_return_map` | function | True Visco-Elasto-Plastic (VEP) radial return mapping (Moresi et al. 2003; Gerya & Yuen 2007) onto the yield surface `\|\|tau\|\|_II <= tau_y` with optional Perzyna viscoplastic… |
| `vep_stress_invariant` | function | Exact 3-D plane-strain second invariant of a traceless deviatoric stress tensor with in-plane components `(txx, tyy, txy)` and implied out-of-plane component `tzz = -(txx + tyy)`: |
| `vep_trial_stress` | function | Compute the viscoelastic trial deviatoric stress `tau_tr = 2 * eta_ve * ehat + a_ve * tau` for a single material point with purely viscous viscosity `eta_v > 0`, shear modulus `G`… |
| `weak_active` | function | True when the strain-weakening field is switched on: a positive reference plastic strain, a residual weakening factor below one, and an active Drucker-Prager yield surface… |
| `weak_zone_factor` | function | Multiplier on the viscosity for a straight weak zone between the points `a` and `b`, the cheap stand-in for a plate boundary: material within `halfwidth` of the segment keeps… |
| `yield_active` | function | True when any Drucker-Prager parameter is set (all defaults are inert). |

## Tier 3: Advanced (`:advanced`, 76 exports)

Supported for library extensions and verification; lower-level assembly, KOp, AMR and cache helpers.

| Symbol | Kind | Summary |
|---|---|---|
| `AbstractSemQuadKOp` | type | Supertype of the leaf-local matrix-free velocity operators: |
| `AndersonState` | type | Mutable state for Walker & Ni (2011) QR-orthogonalized Type-II Anderson acceleration of a fixed-point map `x_{k+1} = g(x_k)`. |
| `FEData` | type | Precomputed 1-D reference-element tables on `[-1, 1]` for a `Q_p` / `Q_q` Taylor–Hood element pair: the velocity and pressure GLL rules (`gll_v`, `gll_p`), `nq`-point… |
| `GLLRule` | type | 1-D Gauss–Lobatto–Legendre (GLL) nodal rule of polynomial degree `p` (`p + 1` nodes on `[-1, 1]`), storing `p`, the sorted `nodes`, quadrature `weights`, and barycentric… |
| `LocalBalance` | type | Reusable work-queue state of `rebalance_local!`: the FIFO of leaf ids (parallel to `QuadFaceTable.ids`), a `queued` bit per live id, a reusable neighbour buffer, the parents of… |
| `SemQuadKGeoData` | type | Precomputed per-quadrature-point data for the matrix-free strain-rate Jacobian `K_geo` on either `SemQuadKOp` or `SemQuadKOpMapped`: |
| `SemQuadKOp` | type | Leaf-local geometry and 1-D basis data for the matrix-free velocity stiffness. `ids[:, lf]` are the velocity-node ids of leaf `lf` in the assembler's `(j-1)*n + i` order,… |
| `SemQuadKOpMapped` | type | Leaf-local data of the mapped matrix-free velocity stiffness (cut 5). |
| `SemQuadKWork` | type | Preallocated scratch for `semquad_apply_K!`; one per operator, reused by every smoother sweep so the apply does not allocate. |
| `anderson_reset!` | function | Clear the stored secant history and best-residual tracker of `st` while keeping its configuration (`m`, `beta`, `droptol`, `max_gamma`, `safeguard`) and cumulative diagnostic… |
| `anderson_update!` | function | Compute the next iterate from current iterate `xk` and fixed-point evaluation `gk = g(xk)` using Walker & Ni (2011) QR-orthogonalized Type-II Anderson acceleration. |
| `assemble_semquad_energy` | function | Assemble `M` (mass), `K` (diffusion), `C` (advection of theta) and `F` (base state `-u_z dTbar/dz`) on the quadtree. `ux,uz` live on the same Q_p quadtree space as theta;… |
| `assemble_semquad_energy_latent_jvp` | function | Directional derivative of the latent-heat part of `assemble_semquad_energy` in the temperature direction `dtheta`, at the temperature `theta` (the apparent heat capacity is `1 +`… |
| `assemble_semquad_fssa` | function | Assemble the symmetric positive semi-definite implicit Free-Surface Stabilization Algorithm (FSSA; Kaus et al. 2010; Rose et al. 2017) velocity boundary matrix on the full… |
| `assemble_semquad_pressure_mass` | function | Sparse pressure mass matrix `M_ij = int weight(x,y) q_i q_j` on the quadtree pressure space. |
| `assemble_semquad_velocity_mass` | function | Assemble the `2N x 2N` block-diagonal vector velocity mass matrix `diag(M, M)` from the scalar mass matrix `semquad_mass` on `sq`. |
| `barycentric_weights` | function | Compute the barycentric Lagrange interpolation weights `w_i = 1 / prod_{j != i} (x[i] - x[j])` for the distinct 1-D nodes `x`. |
| `blend_field` | function | Convex blend `(1-relax) prev + relax new`; `relax == 1` returns `new` exactly (so the default path stays bit-identical), `relax == 0` keeps `prev`. |
| `buoyancy_mass_matrix` | function | Pressure mass matrix of the theta-derivative of the buoyancy load `theta_buoyancy_load`, i.e. `int c(x, y) phi_i phi_j` with `c = rho_multiplier(x, y)`. |
| `compress_block_fun` | function | Compressibility block rho_ad Di gamma p (entered into the upward momentum with a plus sign; see `semquad_stokes_Pcm`), or nothing when the switch is off. |
| `empty_semquad_geometry_cache!` | function | Forget every cached metric/curvature/face table. |
| `evict_geometry_cache!` | function | Evict every cached geometry metric/curvature/face table, matrix-free `KOp`, and multigrid hierarchy entry whose geometry stamp equals `stamp` from `ctx`. |
| `face_pairs` | function | Interior sub-faces of the balanced tree, each listed once. |
| `face_pairs_logical` | function | Return the cached interior face-pair list of `qt` computed purely from logical quadtree neighbour indices (supporting periodic seams and mapped geometries without testing… |
| `gauss_legendre` | function | Gauss-Legendre nodes and weights on [-1,1] via the Golub-Welsch algorithm. |
| `gll_rule` | function | GLL rule of degree p (p+1 nodes on [-1,1]). |
| `lagrange_d2` | function | Lagrange basis values, first and second derivatives at an arbitrary point. Uses the barycentric formula, which is stable for the GLL basis. |
| `lagrange_d2!` | function | Out-parameter form of `lagrange_d2`; same arithmetic and order, so it is bitwise equal to the allocating form when the buffers start at zero. |
| `lagrange_eval` | function | Lagrange basis values and derivatives at an arbitrary point x in [-1,1]. |
| `lagrange_eval!` | function | Out-parameter form of `lagrange_eval`: fills `L` (basis values) and `dL` (first derivatives) at `x` from the barycentric formula. |
| `lagrange_values` | function | Lagrange basis values at `x` without the first derivatives. |
| `lagrange_values!` | function | Out-parameter form of `lagrange_values`: fills `L` and returns it. |
| `leaf_box` | function | Physical `(x0, y0, hx, hy)` of a leaf. |
| `legendre_with_derivs` | function | Return P_p(x), P'_p(x), P''_p(x) by the three-term recurrence. |
| `make_fedata` | function | Construct reference-element `FEData` for polynomial degrees `p >= 2` (velocity/temperature) and `q >= 1` (pressure) using `nq`-point Gauss–Legendre quadrature (defaults to `nq =`… |
| `mass_drho_fun` | function | Vertical reference-density derivative `y -> drho/dz` for the anelastic mass constraint when `pr.refstate` carries an integrated EOS `SemRefProfile` (using the exact ODE… |
| `mass_rho_fun` | function | Density function for the TALA mass constraint, or nothing for div(u) = 0. |
| `max_face_level_jump` | function | Check the 2:1 condition on every face; returns the worst level difference. |
| `mirror_close!` | function | Repair pass for the `symmetry=:x` invariant. |
| `mirror_defect` | function | Number of leaves whose x-mirror partner is not a leaf of the tree. |
| `neighbors` | function | All leaves touching the given face of `leaf` (one, two, or more when the neighbor is refined; a coarser leaf covers the whole face), in increasing coordinate along the face. |
| `picard_adapt_relax` | function | Adaptive under-relaxation for the Picard fixed point. `relax` is the weight of the newest iterate. |
| `picard_diverging` | function | True when the Picard change has grown by more than `factor` for `window` consecutive iterations, i.e. the fixed-point iteration is diverging rather than stalling. `changes` is… |
| `rebalance_local!` | function | 2:1-rebalance `qt` locally, starting from the leaves in `seeds` (and their face neighbours): split every leaf that faces a neighbour two levels finer, enqueueing the new children… |
| `refine_where!` | function | Refine every leaf for which `pred(level, ix, iy)` is true, iterating until no leaf qualifies (the predicate is re-evaluated on the new children). |
| `reset_semquad_mg_level_stats!` | function | Reset the per-level cache counters (`SEMQUAD_MG_LEVEL_STATS`). |
| `semquad_adjoint_jtvp` | function | Exact matrix-free transpose Jacobian-vector product `J' * lambda` corresponding to `semquad_step_jvp` at the nonlinear state that produced `ctx`, with `lambda = [lu; lp; lth]` in… |
| `semquad_apply_K!` | function | Matrix-free `out .= K(eta) * v` for the unconstrained quadtree velocity stiffness on `qt` (the operator `solve_semquad_stokes_var` assembles), with `v` the full `2*N` velocity… |
| `semquad_apply_Kgeo!` | function | Apply the unconstrained matrix-free strain-rate Jacobian `scale * K_geo * v` on either `SemQuadKOp` (box) or `SemQuadKOpMapped` (mapped geometry). |
| `semquad_apply_Kgeo_transpose!` | function | Apply the exact matrix-free transpose `scale * K_geo' * v` (identical to `K_geo * v` when `op.deviatoric == false`, and swapping the deviatoric projection between trial and test… |
| `semquad_apply_Kred!` | function | Constrained apply `out .= Cu' * K * (Cu * v)` on the reduced (free-dof) velocity space, i.e. exactly `Kred * v` without ever forming `Kred = Cu' * K * Cu`. `Cu` is the velocity… |
| `semquad_apply_Ktan_red!` | function | Apply the constrained reduced Newton velocity tangent operator `out .= Cu' * (K(etav) + scale * K_geo) * (Cu * v)` completely matrix-free. |
| `semquad_choose_linear` | function | Production path selector behind `linear=:auto` (S6). `saddle_dofs` is the total number of velocity + pressure unknowns (`2*Nu + Np`, the convention of the measured table in the… |
| `semquad_combined_jump` | function | The theta and velocity jump indicators combined so that neither field can dominate the other by its raw magnitude. |
| `semquad_composite_indicator` | function | Scale-invariant mass-normalised composite AMR error indicator combining any weighted subset of: |
| `semquad_composition_indicator` | function | Per-leaf AMR error indicator tracking sharp compositional interfaces across either Eulerian `DGField`s (`dg_fields`: interior face value jumps `(h/2) int_F [C]^2 ds` plus cell… |
| `semquad_constraints` | function | Hanging-node constraints of the space `sq` on tree `qt`. The box body is the historical one; a mapped geometry uses the logical method below. |
| `semquad_eta_contrast` | function | Viscosity contrast `max(eta)/min(eta)` of the actual eta field the solve uses, sampled on a fixed `(npoints+1)^2` grid (default 32 intervals -> 33x33 = 1 089 points) mapped onto… |
| `semquad_eta_field` | function | Viscosity sampled once at every leaf/quadrature point of `op`. |
| `semquad_ev_field` | function | Elementwise entropy-viscosity field (one value per leaf, in `sq.leaves` order) exactly as the steady operator of the energy step computes it: `theta_prev = theta` and `dt_ratio =`… |
| `semquad_free_surface_indicator` | function | Per-leaf AMR error indicator prioritising elements near active free surfaces (`top` and/or `bot`), weighted by local topographic slope and curvature `1 + (h')^2 + \|h''\|` on… |
| `semquad_geometry_cache_stats` | function | Diagnostics for the gates/docs: the number of live entries, how many of them have the leaf-metric / curvature / face tables built, and the total cached leaf records. |
| `semquad_gradient_jump` | function | Per-leaf indicator `(h/2) * int_face [du.n]^2 ds` summed over interior faces, plus `(h/2) * int_boundary (du.n)^2 ds` on the domain boundary. |
| `semquad_kgeo_data` | function | Precompute the matrix-free strain-rate tangent data `SemQuadKGeoData` from the base velocity `u` (length `2 * op.N`) and strain-rate derivative closure `geo_coef(x, y, edot)`. |
| `semquad_kop` | function | Build (or fetch from cache) the leaf-local data of the matrix-free `K`. |
| `semquad_mass` | function | Global SEM mass matrix on `sq`, assembled with a `p+2` quadrature rule. |
| `semquad_mg_level_cache_bytes` | function | Approximate bytes held by the per-level cache (`Base.summarysize` of the cached level objects, including their trees, spaces, `Cu` and transfers). |
| `semquad_mg_level_cache_stats` | function | Snapshot of the per-level cache for the docs/probes: cumulative `builds`, `hits`, `misses` and `prolongations`, the level indices rebuilt/reused in the last build, the number of… |
| `semquad_phase_indicator` | function | Per-leaf AMR error indicator tracking phase-transition fronts by integrating the dimensionless phase-gradient density `sum_i (width_i * dGamma_i/dz)^2 = sum_i 0.25 * sech^4(dev_i`… |
| `semquad_plastic_indicator` | function | Per-leaf AMR error indicator tracking plastic shear-band localization and active yielding. Combines: |
| `semquad_step_newton` | function | Damped Newton-Krylov solve of the nonlinear system of one time step of the quadtree driver (not a steady-state solve): the root of `(r_S, r_C, r_E)` above, i.e. exactly the fixed… |
| `semquad_stokes_B` | function | Quadrature-assembled divergence matrix on the quadtree, |
| `semquad_stokes_Pcm` | function | Pressure-velocity block of the TALA/ALA compressibility term. In ASPECT the pressure dependence enters the *density* (code.cc:93-94), |
| `semquad_velocity_jump` | function | Per-leaf indicator built from the gradient jump of the *velocity*, the sum of the two components' jumps. |
| `theta_buoyancy_load` | function | Thermal-buoyancy load of the Boussinesq momentum equation for a temperature perturbation whose evaluator is `th_at(x, y)`, with the density hook `Params.rho_multiplier` applied: |
| `total_area` | function | The logical E13 box-tree measure `sum leaf_hx*leaf_hy` over the leaf set — the historical normaliser of every box diagnostics body (with the box height fixed at 1, the area… |

## Tier 4: Diagnostics and state (`:diagnostics_state`, 38 exports)

Constants, caches and process-global diagnostic `Ref`s (read-only after calls; not thread-safe across concurrent solves).

| Symbol | Kind | Summary |
|---|---|---|
| `COMP_ISO_MAXIT` | constant | Iteration cap of the `comp_rule = :isostress` scalar solve (Newton with a bisection safeguard). |
| `COMP_ISO_TOL` | constant | Absolute tolerance of the `comp_rule = :isostress` scalar solve, applied to the dimensionless residual `g(x) = k x + x^n - 1`. |
| `LAST_AMR_BALANCED` | state / Ref | Diagnostics of the last `amr_cycle_balanced!` cycle (named tuple): `(refined, coarsened, exchanged, n, want, eligible, dropped, tau_r, tau_c, tau_h, deadband, budget_limited,`… |
| `LAST_AUTO_FALLBACK` | state / Ref | Diagnostic `Ref` tracking `linear=:auto` safety-net fallbacks from `:mg` to `:direct` as `(count::Int, last_reason::String)`. |
| `LAST_BUDGET_PASS` | state / Ref | Diagnostics of the last `semquad_enforce_leaf_budget!` call: `(merged, scans, guard, reached, capped, splits, tests, local_capped, entry_21, unsplittable)`. `scans` is the number… |
| `LAST_MIRROR_CLOSE` | state / Ref | Diagnostics of the last `mirror_close!` pass: `(refined, ok, rounds, capped)`. `ok` is the invariant (`mirror_defect == 0`), `rounds` the number of passes the repair needed, and… |
| `LAST_SEMSTOKES_AUTO_CHOICE` | state / Ref | Diagnostic `Ref` recording the most recent `linear=:auto` solver selection as a `NamedTuple` `(choice, effective, reason, saddle_dofs, contrast, samples, sample_ms, mg_threads)`… |
| `LAST_SEMSTOKES_LADDER` | state / Ref | Diagnostic `Ref{Any}` storing the sequence of `(shift, residual)` rungs tried by the most recent direct solve, or `nothing` when the unshifted solve was healthy. |
| `LAST_SEMSTOKES_LADDER_PHASE` | state / Ref | Diagnostic `Ref{Any}` recording which phase of the direct solver produced the most recent answer: `:healthy`, `:equilibrated`, `:tiny`, `:ladder`, `:refine`, `:fallback`,… |
| `LAST_SEMSTOKES_LAGGED_ITERS` | state / Ref | Diagnostic `Ref{Int}` storing the iterative-refinement iteration count of the most recent `linear=:lagged` Stokes solve. |
| `LAST_SEMSTOKES_MG_PROFILE` | state / Ref | Diagnostic `Ref{Tuple{Symbol,Float64}}` storing the resolved V-cycle smoothing schedule `(schedule, omega)` of the most recently built multigrid hierarchy (`schedule` is… |
| `LAST_SEMSTOKES_PRESSURE_GAUGE` | state / Ref | Diagnostic `Ref{Any}` recording the pressure gauge of the most recent variable-viscosity Stokes solve: `:pin` when one nodal pressure DOF was pinned to zero (all walls closed),… |
| `LAST_SEMSTOKES_PRESSURE_JUMP` | state / Ref | Diagnostic `Ref{Float64}` storing the measured maximum relative viscosity drift `max\|eta_new/eta_old - 1\|` compared against `mg_pressure_eta_tol` on the most recent… |
| `LAST_SEMSTOKES_PRESSURE_MODE` | state / Ref | Diagnostic `Ref{Symbol}` recording the resolved pressure-preconditioner mode of the most recent `linear=:mg` Stokes solve (`:mass`, `:stiffness`, `:lsc`, `:bfbt`, `:bfbt_m1`,… |
| `LAST_SEMSTOKES_PRESSURE_REUSED` | state / Ref | Diagnostic `Ref{Bool}` recording whether the most recent `linear=:mg` Stokes solve reused the cached pressure-block factors (`true`) or rebuilt them (`false`). |
| `LAST_SEMSTOKES_REFINE_ITERS` | state / Ref | Diagnostic `Ref{Int}` storing the number of iterative-refinement GMRES steps applied after the direct shift ladder missed (`0` when none were needed). |
| `LAST_SEMSTOKES_REGULARIZED` | state / Ref | Diagnostic `Ref{Bool}` set to `true` when the direct Stokes path retried with a relative diagonal shift (e.g. `1e-12`) after an unstable unshifted LU solve. |
| `LAST_SEMSTOKES_RESIDUAL` | state / Ref | Diagnostic `Ref{Float64}` storing the relative reduced-saddle residual of the most recent quadtree Stokes solve (max of momentum and continuity block residuals). |
| `LAST_SEMSTOKES_RESID_SPLIT` | state / Ref | Diagnostic `Ref` storing the separate momentum (`vel`) and continuity (`div`) relative residuals of the reduced saddle system from the most recent Stokes solve as `(vel=...,`… |
| `LAST_SEMSTOKES_ROTATION_GAUGE` | state / Ref | Diagnostic `Ref{Any}` recording the velocity null-space gauge of the most recent variable-viscosity Stokes solve: `:none` when boundary conditions exclude all rigid-body modes,… |
| `LAST_SEMSTOKES_ROTATION_SHIFT` | state / Ref | Diagnostic `Ref{Float64}` storing the angular velocity `omega` removed by the zero-net-angular-momentum projection of the most recent solve (`0.0` when… |
| `LAST_SEMSTOKES_SCALED` | state / Ref | Cumulative counter `Ref{Int}` of direct solves answered by the symmetric equilibration path (`stokes_scaling = :equilibrated`). |
| `LAST_SEMSTOKES_SCHUR_ITERS` | state / Ref | Diagnostic `Ref{Int}` storing the outer Krylov / Schur-CG iteration count of the most recent quadtree Stokes solve (`0` for a direct solve). |
| `LAST_SEMSTOKES_SHIFT` | state / Ref | Diagnostic `Ref{Float64}` storing the relative diagonal shift of the direct factorisation behind the most recent solution (`0.0` for unshifted LU, or the shift ladder rung). |
| `LAST_SEMSTOKES_VEL_CG_ITERS` | state / Ref | Diagnostic `Ref{Int}` storing the number of inner velocity-block CG iterations spent by the most recent `linear=:mg` Stokes solve (`0` for every other path). |
| `LOCAL_BALANCE` | state / Ref | Default work-queue state of `rebalance_local!` (one per process, reused by every pass: the vectors only grow to the largest tree seen). |
| `MAXWELL_COROTATION_BOUND` | constant | The bound on the per-step rotation `2 \|W\| min(dt, tau_M)` at which the linearised co-rotational term `1 + dt ad_W` is considered valid: `0.1`. |
| `PHYSICS_REVISION` | constant | Integer behaviour version of the physical equations (currently `2`), stored in every checkpoint's `config` under `"physics_revision"` and checked by the restart guard. |
| `SEMQUAD_MG_LEVEL_CACHE` | state / Ref | Boolean switch `Ref{Bool}` (default `true`) enabling reuse of topology-only coarse multigrid levels across AMR cycles. |
| `SEMQUAD_MG_LEVEL_STATS` | state / Ref | Process-global singleton `SemQuadMGLevelStats` instance recording cumulative multigrid level-cache builds, hits, misses, prolongations, and timing across calls. |
| `SEMQUAD_PIC_DIAG` | state / Ref | Diagnostic `Ref{Any}` populated by `run_semquad_simulation(...; pic_diag=true)` with per-step nonlinear-solve `NamedTuple`s `(step, mode, iters, changes, rejects, relax,`… |
| `SEMQUAD_PRESSURE_CACHE` | state / Ref | Process-global `Ref` holding the cached pressure-block approximate inverse (`SemQuadPressureCache`) reused across `linear=:mg` Stokes solves while the mesh/geometry key matches… |
| `SEMQUAD_PRESSURE_DEFAULT_ETA_TOL` | constant | Default relative viscosity-drift threshold (`1.0`) for reusing cached pressure preconditioner factors across `linear=:mg` solves (`Inf` rebuilds only on a tree or geometry… |
| `SEMQUAD_STEP_PROFILE` | state / Ref | Diagnostic `Ref{Any}` populated by `run_semquad_simulation(...; profile_steps=true)` with a `Vector` of per-step wall-clock `NamedTuple`s `(step, t, leaves, N, stokes, work,`… |
| `SEMSTOKES_K_ASSEMBLIES` | state / Ref | Cumulative counter `Ref{Int}` of full `2N x 2N` sparse velocity stiffness matrices `K` assembled in this process. |
| `SEMSTOKES_LAGGED_REFACTORS` | state / Ref | Cumulative counter `Ref{Int}` of sparse LU refactorisations performed by the `linear=:lagged` stale-factor cache in this process. |
| `SEMSTOKES_PRESSURE_BUILDS` | state / Ref | Cumulative counter `Ref{Int}` of pressure-preconditioner factor builds in this process. Process-global diagnostic counter (not thread-safe across concurrent solves). |
| `SEMSTOKES_PRESSURE_REUSES` | state / Ref | Cumulative counter `Ref{Int}` of cached pressure-preconditioner reuses in this process. Process-global diagnostic counter (not thread-safe across concurrent solves). |

## Tier 5: Legacy and deprecated (`:legacy_deprecated`, 7 exports)

Kept exported across 0.2.x for backward compatibility; deprecated names follow a 1-minor-release removal window.

| Symbol | Kind | Summary |
|---|---|---|
| `LAST_SEMSTOKES_LAGGED_REFACTOR` | state / Ref | Diagnostic `Ref{Bool}` recording whether the most recent `linear=:lagged` Stokes solve refactored the cached LU matrix. |
| `assemble_semquad_poisson` | function | Assemble the SIPG/Nitsche Poisson operator on the quadtree SEM mesh. |
| `eta_of_T` | function | Return temperature-only viscosity `eta(T)` and whether a clamp bound clipped it. |
| `semquad_plastic_strain_rate_field` | function | Nodal plastic strain-rate field `eps_pl(x,y)` of the state `(theta, ux, uz, pv, chi)` on the velocity/theta mesh (`sq`), from `semquad_plastic_strain_rate` at every node; `sp` is… |
| `semstokes_eval` | function | Legacy box-only point evaluator for a Taylor–Hood velocity/pressure pair at `(x, y)`. |
| `solve_semquad_poisson` | function | Solve the constrained system (C' A C u = C' b) and return `(u, cons)`. |
| `solve_semquad_stokes` | function | Assemble and solve the constant-viscosity quadtree Stokes system. |
