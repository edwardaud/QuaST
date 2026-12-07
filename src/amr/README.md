# amr

The gradient-jump and weighted `:composite` error indicators and the balanced
adaptivity policy. A pass marks leaves from the SEM fields, refines, then runs
the balanced cycle: coarsening gate/plan, hard leaf budget, wall rule and 2:1
balance, with carried fields transferred. The quadtree itself is in `core/`;
this layer assembles no operator, and the in-loop entry point `_amr_step!`
lives in `driver/`.

## Files

| File | Lines | Responsibility |
|---|---:|---|
| `amr_pass.jl` | 408 | `semquad_amr_passes!`: one adaptive pass (indicator, Dörfler marking, coarsening/wall rule/balance, transfer) and `LAST_AMR_STATS`. |
| `budget.jl` | 261 | `semquad_enforce_leaf_budget!`: merges legal low-error quartets down to `max_leaves` and records `LAST_BUDGET_PASS`. |
| `cap_fallback.jl` | 123 | Opt-in max-level Dörfler fallback: pure marking transform when the marked prefix sits entirely at the level cap. |
| `coarsen_gate.jl` | 89 | 2:1-aware merge gate (`_coarsening_allowed`, `_merge_allowed`). |
| `coarsen_plan.jl` | 257 | Quartet geometry and coarsening plan, including live-gated funding merges. |
| `cooldown.jl` | 58 | `AmrCooldown`, hysteresis state of the balanced cycle, and aging. |
| `cycle.jl` | 543 | `amr_cycle_balanced!`: thresholds, plan execution, budget exchange and wall rule; writes `LAST_AMR_BALANCED`. |
| `indicator.jl` | 437 | Pure SEM gradient-jump indicators (`:theta`, `:velocity`, `:both`), box and mapped. |
| `indicator_composite.jl` | 295 | Weighted multi-physics `:composite` AMR indicator (`semquad_composite_indicator`) and weight validator. |
| `indicator_fields.jl` | 348 | Physics-field indicators for composition, viscosity contrast, strain rate, phase boundaries, and free surfaces. |
| `leaf_ops.jl` | 76 | Pair-strict refine/coarsen primitives used by the cycle and budget pass. |
| `wall_refine.jl` | 79 | `refine_wall_to_min!`: refines wall-strip leaves to a minimum level before a run. |

## Notes

- `cycle.jl` is the only adaptive policy the driver runs. `coarsen_gate.jl` and
  `coarsen_plan.jl` are two halves of one merge rule and call each other; a
  change to merge legality belongs in both.
- The cap-aware fallback is opt-in (`amr_cap_aware`) and never mutates the tree:
  it only replaces the marking when the standard candidate set is empty. Keep it
  a pure transform.
- `indicator.jl` and `core/wall_strip.jl` have box and mapped bodies; the box
  bodies are the historical arithmetic. `indicator_fields.jl` and
  `indicator_composite.jl` sit in the late AMR hooks block after `physics/` so
  pure `amr/` never pulls physics types upward.
- Where to change: marking policy in `cycle.jl`; coarsening legality in
  `coarsen_gate.jl`/`coarsen_plan.jl`; pure SEM estimators in `indicator.jl`;
  multi-physics weights/field indicators in `indicator_fields.jl`/
  `indicator_composite.jl`; leaf limit in `budget.jl`; wall rule in
  `wall_refine.jl` together with `core/wall_strip.jl`.
