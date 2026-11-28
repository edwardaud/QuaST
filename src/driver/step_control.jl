# Driver step-control arithmetic: the steady-state criterion.  Kept free of
# run state so its strict comparisons can be tested directly (G277/G114);
# moved verbatim from run.jl.
"""
    semquad_steady_step(change_t, dnu, dvr, nu, vr, tol; include_vrms=false) -> Bool

One step of the driver's steady-state criterion, as arithmetic that can be
tested without a run (gate G277).  A step is *settled* when all of

    change_t  < tol                          (relative theta change of the step)
    |dnu|     < tol * max(1, |Nu|)           (absolute Nu change per step)
    |dvr|     < tol * max(1, |Vrms|)         (absolute Vrms change per step,
                                              only when `include_vrms`)

hold.  The driver counts consecutive settled steps after `t > tmin` and stops
after `steady_window` of them; this is the criterion every run through
`run_semquad_simulation(...; steady_tol=..., steady_window=...)` uses, with
`include_vrms = false` by default (the historical behaviour, bit for bit:
`dvr` is ignored and every pre-0.5c2 card is unchanged).  The annulus
benchmark card sets `steady_vrms = true`, so its stop condition is the one the
validation page states: **both Nu_T and V_RMS stop moving, per step, for a
window of steps**.

The `max(1, |·|)` normalisation is the historical one: for a quantity of order
one it is a relative test, and for one that decays to zero it stays an absolute
test instead of dividing by zero.  The comparisons are strict (`<`).
"""
function semquad_steady_step(change_t::Float64, dnu::Float64, dvr::Float64,
                             nu::Float64, vr::Float64, tol::Float64;
                             include_vrms::Bool=false)
    change_t < tol || return false
    dnu < tol * max(1.0, abs(nu)) || return false
    include_vrms || return true
    return dvr < tol * max(1.0, abs(vr))
end
