# --- inference budget for the geometry API (stage 0.5a finding) -------------
#
# `SemQuad.geom` is deliberately non-parametric (cut 1: the struct is NOT
# parametric and the field is `AbstractGeometry`), so a cold call site that only
# knows the abstract type asks inference to resolve a generic function that now
# has one method per concrete subtype.  Julia's default `max_methods = 3` makes
# inference give up (return `Any`) as soon as a *fourth* concrete geometry
# exists.  The box path's arithmetic does not change, but its inference does,
# and two existing pins saw exactly that when `PolarAnnulus` was added:
#
#   * `_semquad_kop_key` (`stokes/kop.jl`) calls `geometry_stamp(sq.geom)`; with
#     `Any` the 9-field key tuple is heap-allocated, so the warm public mapped
#     apply allocates 128 B (G271 (c) measured exactly 128; the baseline is 0);
#   * `semquad_work_dissipation` (`diagnostics/global.jl`) takes
#     `g = sq.geom` and its mapped fallback calls `height(g, x, y)`; with `Any`
#     the box branch's merged return type widens to `Tuple{Any, Float64}` and
#     the `@inferred` pin fails (G188).
#
# The fix is a compiler *budget*, not a code path: raise `max_methods` to 4 for
# the geometry API functions whose method count is one-per-subtype.  This is
# `Base.Experimental.@max_methods` (a documented inference setting; it changes
# no body, no dispatch result and no allocation on a concrete call).  With the
# budget at 4, `_semquad_kop_key` infers `Tuple{..., UInt64}` and the warm
# mapped public apply is 0 B again, and `semquad_work_dissipation`'s box
# inference is `Tuple{Float64, Float64}` again; G188/G271 pass exactly as on the
# cut-6 tree.  A fifth production geometry would raise these to 5.
# Stage W4 raised the budget to 7 for the seven built-in geometries; Stage R5
# (P2-05) raises it to 12 so benchmark and user-defined `AbstractGeometry`
# subtypes (e.g. `_WedgeTrapezoid` and custom manifolds) stay union-split and
# type-stable without overflowing into dynamic dispatch.
Base.Experimental.@max_methods 12 function logical_map end
Base.Experimental.@max_methods 12 function element_inverse end
Base.Experimental.@max_methods 12 function element_jacobian end
Base.Experimental.@max_methods 12 function element_hessian end
Base.Experimental.@max_methods 12 function height end
Base.Experimental.@max_methods 12 function depth end
Base.Experimental.@max_methods 12 function grad_height end
Base.Experimental.@max_methods 12 function height_laplacian end
Base.Experimental.@max_methods 12 function gravity end
Base.Experimental.@max_methods 12 function gravity_magnitude end
Base.Experimental.@max_methods 12 function boundaries end
Base.Experimental.@max_methods 12 function geometry_name end
Base.Experimental.@max_methods 12 function geometry_identity end
Base.Experimental.@max_methods 12 function geometry_stamp end
