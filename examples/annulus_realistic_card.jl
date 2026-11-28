# Card and physics helpers for annulus_realistic_demo.jl: the ring geometry
# constants, the composite-rheology Params and phase transitions, the seed and
# the eta-ref measurement.  `main` stays in the thin entry script.
using QuaST, Printf

# Reuse the annulus harness's uniform-ring tree builder, level-range helper and
# frame writer (its `main` is guarded by PROGRAM_FILE, so including is inert).
include(joinpath(@__DIR__, "annulus_benchmark.jl"))

# ------------------------------------------------------------------- card ----
const R0 = ANN_R0                       # 1.22
const R1 = ANN_R1                       # 2.22
const PHI = ANN_PHI                     # 2 pi
const D = R1 - R0                       # the gap d = 1
const RA = 1.0e5
const HHEAT = 10.0
const COMP_AD = 1.6240183119e5
const COMP_AS = 2.6796419238e-1
const COMP_ED = 12.0
const COMP_ES = 17.0
const COMP_N = 3.0
const ETA_T0 = 0.5
const COMP_EPS_MIN = 1.0e-12
const ETA_MIN = 1.0e-4
const ETA_MAX = 1.0e4
const ETA_REF = 1.0
const SLOPE410 = 0.032
const SLOPE660 = -0.032
const WIDTH_PT = 0.025
const B410 = 180.0 / (3300.0 * 3.0e-5 * 1000.0)
const B660 = 300.0 / (3300.0 * 3.0e-5 * 1000.0)
const LATENT_L = 0.11
const LATENT_SCALE = (rho_ref=3300.0, cp=1000.0, dT=1000.0, g=9.81, d=2.9e6,
                      T_surface=0.5)
const SCALE_SET = (rho=3300.0, g=9.81, alpha=3.0e-5, dT=1000.0, d=2.9e6,
                   kappa=1.0e-6)
# AMR card (the original box card's production settings)
const AMR_EVERY = 5
# The box card's 0.2 Dörfler fraction; `ANN_REAL_REFINE_FRAC` is an experiment
# knob and the actual value is recorded in the card meta.
const REFINE_FRAC = parse(Float64, get(ENV, "ANN_REAL_REFINE_FRAC", "0.2"))
0.0 < REFINE_FRAC <= 1.0 ||
    error("ANN_REAL_REFINE_FRAC must be in (0, 1] (got $REFINE_FRAC)")
const COARSEN_FRAC = 0.05
const MAXLEAVES = parse(Int, get(ENV, "ANN_REAL_MAXLEAVES", "10000"))
const MAXLEV = 7
const WALL_MIN = 5
const WALL_STRIP = 0.1
const AMR_HYST = 1
const AMR_GATE = true
# Max-level refinement fallback: the production default for this card after
# the theta/0.2 acceptance run removed the 28-frame plateau.  The solver-level
# keyword stays opt-in (default false) so historical checkpoints/runs are
# unchanged; set ANN_REAL_CAP_AWARE=0 to reproduce the old theta/0.2 stall.
const CAP_AWARE = lowercase(get(ENV, "ANN_REAL_CAP_AWARE", "true")) in
                  ("1", "true", "yes", "on")
const SYMMETRY = :none
# The box card's indicator is :theta.  `ANN_REAL_INDICATOR=both|velocity`
# switches it for experiments; the actual value is printed and recorded in the
# card meta, so a rendered sidecar cannot claim the default when it was not.
const AMR_IND = Symbol(get(ENV, "ANN_REAL_INDICATOR", "theta"))
AMR_IND in (:theta, :velocity, :both) ||
    error("ANN_REAL_INDICATOR must be theta, velocity or both (got $AMR_IND)")
# time-step card
const CFL = 0.5
const DT0 = 1.0e-6
const DTMAX = 5.0e-5
const DTMIN = 1.0e-9
const EV = 0.11
const EV_CMAX = 0.052
const EV_ALPHA = 2
const NG = 80                             # angular cells of the 640-leaf tree
const NX = 8                              # radial cells at level 3

const OUT = get(ENV, "ANN_REAL_OUT",
                normpath(joinpath(@__DIR__, "..", "out_julia",
                                  "annulus_realistic", "quast_pilot")))
const STEPS = parse(Int, get(ENV, "ANN_REAL_STEPS", "200"))
const TSTOP = parse(Float64, get(ENV, "ANN_REAL_TSTOP", "1e-5"))
const FRAME_STRIDE = parse(Int, get(ENV, "ANN_REAL_FRAME", "5"))
const REPORT = parse(Int, get(ENV, "ANN_REAL_REPORT", "25"))
const LINEAR = Symbol(get(ENV, "ANN_REAL_LINEAR", "mg"))
const MG_THREADS = parse(Int, get(ENV, "ANN_REAL_MG_THREADS", "8"))
# Solver-side probe knobs.  The card's box arms ran `stokes_tol = 1e-3` as a
# failure guard (the direct path solves to ~1e-9, so the guard is never active
# there); the ring's matrix-free MG path stalls at a true residual just above it
# (measured in the pilot), so the MG probe needs an explicit, reported value.
const STOKES_TOL = parse(Float64, get(ENV, "ANN_REAL_STOKES_TOL", "1.0e-3"))
const MG_TOL = parse(Float64, get(ENV, "ANN_REAL_MG_TOL", "1.0e-8"))
# Production safety net: the full clip is O(5-7 h), so the run writes an HDF5
# checkpoint every `ANN_REAL_CHECKPOINT_EVERY` steps (and at the end) and can be
# resumed with `ANN_REAL_RESTART=<file>`: the driver restores the tree, theta,
# theta_prev, t, dt, step and pressure, the frame stream continues its numbering
# (the writer appends) and frames already written before the resume step are not
# rewritten.  Empty values keep the historical no-checkpoint pilot path.
const CHECKPOINT = get(ENV, "ANN_REAL_CHECKPOINT", "")
const CHECKPOINT_EVERY = parse(Int, get(ENV, "ANN_REAL_CHECKPOINT_EVERY", "100"))
const RESTART = get(ENV, "ANN_REAL_RESTART", "")

# --------------------------------------------------------------- physics ----
"""
    realistic_phases(pr0, g) -> (ring_phases, box_phases)

The two transitions of the card, with the per-phase latent coefficient evaluated
on the **annular** base state for the pair the run uses, and the box card's
`per_phase_latent` pair returned beside it for the record.
"""
function realistic_phases(pr0::Params, g::PolarAnnulus)
    ph = [PhaseTransition(0.87, WIDTH_PT, SLOPE410, 0.5, 180.0, B410),
          PhaseTransition(0.78, WIDTH_PT, SLOPE660, 0.5, 300.0, B660)]
    box = per_phase_latent(pr0, deepcopy(ph); LATENT_SCALE...)
    ring = [PhaseTransition(pt.z0, pt.width, pt.slope, pt.Tref, pt.drho, pt.B,
                            phase_latent_coefficient(pt,
                                semquad_base_T(pr0, g, R0 + pt.z0, 0.0) +
                                LATENT_SCALE.T_surface;
                                rho_ref=LATENT_SCALE.rho_ref,
                                cp=LATENT_SCALE.cp,
                                dT=LATENT_SCALE.dT,
                                g=LATENT_SCALE.g,
                                d=LATENT_SCALE.d))
            for pt in box]
    return ring, box
end

function realistic_params()
    return Params(Ra=RA, H=HHEAT,
                  eta_law=:composite, comp_rule=:isostress,
                  comp_Ad=COMP_AD, comp_As=COMP_AS,
                  comp_Ed=COMP_ED, comp_Es=COMP_ES,
                  comp_Vd=0.0, comp_Vs=0.0, comp_n=COMP_N,
                  comp_Tcut=0.0, comp_eps_min=COMP_EPS_MIN,
                  eta_T0=ETA_T0, eta_min=ETA_MIN, eta_max=ETA_MAX,
                  eta_ref=ETA_REF,
                  bc=:free,
                  latent_L=LATENT_L, latent_mode=:per_phase,
                  yield_c=Inf, yield_phi=0.0, yield_taumax=Inf,
                  yield_c_grad=0.0, yield_mu_grad=0.0,
                  weak_f=1.0, weak_eps_ref=0.0,
                  rho_heating=false, rho_cp=false, Di=0.0,
                  heating_adiabatic=false, heating_dissipation=false,
                  refstate=nothing, deviatoric=false)
end

"""The card's seed: a unit-total-temperature perturbation on the annular
H-inclusive conductive base; it vanishes on both circles."""
function seed(x, y)
    r = hypot(x, y)
    h = (r - R0) / D
    phi = atan(y, x)
    return 0.05 * sinpi(h) * cos(2.0 * phi) +
           0.02 * sinpi(2.0 * h) * cos(4.0 * phi)
end

"""Volume-weighted interior-band mean of eta/eta_ref (the guide's section 1.9
convention) on the final state, through the same closure the flow solve used."""
function eta_ref_stats(ss, qt, theta, ux, uz, pr, g)
    sq = ss.su
    leaves = Set(qt.leaves)
    eta_fun = (x, y) -> begin
        T = semquad_base_T(pr, g, x, y) +
            QuaST._semquad_eval_at(sq, theta, x, y, leaves)
        ed = semquad_strain_rate_at(sq, ux, uz, x, y, leaves)
        eta_composite_at(T, ed, height(g, x, y), pr)[1] / pr.eta_ref
    end
    return QuaST._eta_ref_field_stats(sq, qt, eta_fun, pr)
end
