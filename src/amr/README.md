# amr

The gradient-jump error indicator and the balanced adaptivity policy. A pass
marks leaves from the SEM field, refines, then runs the balanced cycle:
coarsening gate/plan, hard leaf budget, wall rule and 2:1 balance, with the
carried fields transferred. The quadtree itself is in `core/`; this layer
assembles no operator, and the in-loop entry point `_amr_step!` lives in
`driver/`.

## Files

| File | Lines | Responsibility |
|---|---:|---|
| `amr_pass.jl` | 408 | `semquad_amr_passes!`: one adaptive pass (indicator, Dörfler marking, coarsening/wall rule/balance, transfer) and the `LAST_AMR_STATS` record. |
| `budget.jl` | 261 | `semquad_enforce_leaf_budget!`: merges legal low-error quartets down to `max_leaves` and records `LAST_BUDGET_PASS`. |
| `cap_fallback.jl` | 123 | Opt-in max-level Dörfler fallback: a pure marking transform for when the marked prefix sits entirely at the level cap. |
| `coarsen_gate.jl` | 89 | The 2:1-aware merge gate (`_coarsening_allowed`, `_merge_allowed`). |
| `coarsen_plan.jl` | 257 | Quartet geometry and the coarsening plan, including the live-gated funding merge. |
| `cooldown.jl` | 58 | `AmrCooldown`, the hysteresis state of the balanced cycle, and its aging. |
| `cycle.jl` | 543 | `amr_cycle_balanced!`: thresholds, plan execution, budget exchange and the wall rule; writes `LAST_AMR_BALANCED`. |
| `indicator.jl` | 1077 | Gradient-jump indicators (`:theta`, `:velocity`, `:both`) and weighted multi-field `:composite` AMR indicator (`semquad_composite_indicator`: composition, viscosity, strain-rate, phase-boundary, free-surface), box and mapped. |
| `leaf_ops.jl` | 76 | The pair-strict refine/coarsen primitives the cycle and the budget pass build on. |
| `wall_refine.jl` | 79 | `refine_wall_to_min!`: refines wall-strip leaves to a minimum level before a run. |

## Notes

- `cycle.jl` is the only adaptive policy the driver runs. `coarsen_gate.jl` and
  `coarsen_plan.jl` are two halves of one merge rule and call each other; a
  change to merge legality belongs in both.
- The cap-aware fallback is opt-in (`amr_cap_aware`) and never mutates the tree:
  it only replaces the marking when the standard candidate set is empty. Keep it
  a pure transform.
- `indicator.jl` and the wall-strip predicates (`core/wall_strip.jl`) have box
  and mapped bodies; the box bodies are the historical arithmetic. The indicator
  is the only discretization file in this folder.
- Include order: `leaf_ops.jl` and `budget.jl` precede the physics laws, the
  policy files follow them, and `wall_refine.jl`/`amr_pass.jl` come after
  `stokes/` because the pass names `SemStokes`.
- Where to change: marking policy in `cycle.jl`; coarsening legality in
  `coarsen_gate.jl`/`coarsen_plan.jl`; the error estimator in `indicator.jl`; the
  leaf limit in `budget.jl`; the wall rule in `wall_refine.jl` together with
  `core/wall_strip.jl`.
