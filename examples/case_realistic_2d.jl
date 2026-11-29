#!/usr/bin/env julia
# =============================================================================
# case_realistic_2d.jl — "realistic 2-D mantle convection", statistical case,
# round 1 (no yielding, no strain weakening).  Parameter card + run.
#
#   julia --project=. examples/case_realistic_2d.jl <mode> [args]
#
#   modes
#     smoke             10 steps, one frame            (sanity, ~2 min)
#     short             `SHORT_STEPS` (=150) steps      (stability check)
#     spinup            production spin-up WITH AMR, 10^4-step feasibility run
#     freeze <ckpt>     restart that checkpoint with the mesh frozen
#                       (amr_every = 0) and run the statistics phase
#     wallrefine <ckpt> restart that checkpoint under the wall-refinement rule
#                       CASE_WALLMIN / CASE_WALLSTRIP: the seed copy gets the
#                       wall strips refined and the leaf budget redistributed
#                       (see the wall_checkpoint docstring, §14)
#     symseed <ckpt>    write a copy of that checkpoint whose stored `symmetry`
#                       is `CASE_SYMMETRY`, so a switch of the x-mirror rule can
#                       be resumed (the restart guard compares `symmetry`; the
#                       state is copied verbatim, only that one string changes)
#
#   environment
#     CASE_OUT   output root            (default out_julia/case_realistic)
#     CASE_STEPS step budget            (spinup default 10000; freeze 20000)
#     CASE_FRAME stride in steps        (0 = the mode default)
#     CASE_HYST                         hysteresis cooldown of the balanced AMR
#                                       cycle, in AMR cycles (default 1).
#                                       The balanced policy (forward coarsening +
#                                       budget exchange + hysteresis) is the
#                                       only adaptive policy.
#     CASE_AMR_GATE                     1 (default) = the 2:1 `coarsening_allowed`
#                                       pre-check of the balanced policy;
#                                       0 turns it off
#     CASE_COARSEN                      AMR coarsening fraction: 0.05 (default,
#                                       the balanced policy's production value;
#                                       the historical A/B pair used 0.005)
#     CASE_LINEAR linear solver         (default auto; resolves to MG at the
#                                       production size, see the LIN_SOLVE
#                                       comment below)
#     CASE_WALLMIN / CASE_WALLSTRIP     force the top/bottom wall strips to at
#                                       least this level (default 5 / 0.1, the
#                                       production wall rule; CASE_WALLMIN=0
#                                       turns it off)
#     CASE_WALL_BC                      per-wall velocity condition, four
#                                       `same|free|rigid|open` entries in the
#                                       order (xminus, xplus, yminus, yplus);
#                                       empty means all `same`, i.e. follow `bc`
#                                       (`:free` on this card), the historical
#                                       free-slip behaviour.  `open` leaves both
#                                       velocity components free (the natural
#                                       traction condition applies; optional data
#                                       in CASE_WALL_T / CASE_WALL_TN) and makes
#                                       the pressure gauge derived (no nodal pin)
#     CASE_WALL_UN                      per-wall normal velocity, four comma-
#                                       separated constant entries like
#                                       CASE_WALL_BC (an empty entry keeps the
#                                       historical zero for that wall); empty
#                                       overall = the historical card.  The
#                                       normal component is Dirichlet on every
#                                       wall, so the four values must have zero
#                                       net outward flux on this box (for
#                                       constants b - a + Lx*(d - c) = 0, the
#                                       x-walls being 1 high and the y-walls Lx
#                                       wide) or the solver refuses the tuple
#                                       (G258)
#     CASE_WALL_T                       per-wall tangential traction, four
#                                       comma-separated constant entries like
#                                       CASE_WALL_UN (an empty entry = zero
#                                       traction on that wall); empty overall =
#                                       the historical card.  The value is the
#                                       *total* Cauchy traction's tangential
#                                       component in the positive coordinate
#                                       direction (t_z on an x-wall, t_x on a
#                                       y-wall -- not an outward-normal
#                                       component); on an axis-aligned wall it
#                                       is the exact 2*eta*eps(u).n shear.  Only
#                                       meaningful on a wall that is `:free` or
#                                       `:open` (free tangential component); a
#                                       `:rigid` wall's tangential velocity is
#                                       Dirichlet and the tuple is refused
#                                       (G259)
#     CASE_WALL_TN                      per-wall *normal* traction, four comma-
#                                       separated constant entries like
#                                       CASE_WALL_UN (an empty entry = zero
#                                       traction).  The value is the total
#                                       Cauchy traction's normal component in the
#                                       positive coordinate direction (t_x on an
#                                       x-wall, t_z on a y-wall); because the
#                                       traction uses the OUTWARD normal, a
#                                       pressure p0 on an open boundary is -p0 on
#                                       the top wall and +p0 on the bottom.  Only
#                                       meaningful on an `:open` wall, and it
#                                       makes the pressure gauge derived
#                                       (stage 3, G261/G262/G263)
#     CASE_SYMMETRY                     x-mirror closure of the AMR passes:
#                                       `none` (default, the production card:
#                                       the pair-strict mirror rule off, the
#                                       field is not mirror-symmetric) or `x` (the
#                                       historical card and the E arm).  The
#                                       value is part of `run_config` and is
#                                       compared on restart, so an `x` resume of
#                                       the current default needs
#                                       CASE_SYMMETRY=x (or a `symseed` copy).
#     CASE_EXTDIAG                     1 = append the exact energy-identity
#                                       residual `resid_A` (R/A, docs/
#                                       NUSSELT_AUDIT.md §3.2) to history.csv.
#                                       Default 0: the 18-column layout (plus
#                                       closure_nolatent when latent heat is on)
#                                       is unchanged byte for byte.  Because the
#                                       column count changes, CASE_EXTDIAG=1 is
#                                       accepted only in a new CASE_OUT
#                                       directory (checked in main()).
#     CASE_STOKES_SCALING               solver-side equilibration of the direct
#                                       saddle: `none` (default, the historical
#                                       path bit for bit) or `equilibrated`
#                                       (engages only on a solve whose unscaled
#                                       unshifted
#                                       answer fails its health check).  It is
#                                       part of `run_config` and compared on
#                                       restart: a checkpoint without the key
#                                       predates the option and is read as
#                                       `none`, so switching it on for such a
#                                       checkpoint is refused.
#     CASE_COMP_ED / CASE_COMP_ES       the composite law's two activation
#                                       energies E_d/(R dT), E_s/(R dT).  Unset
#                                       keeps the card's literals 12.0 / 17.0
#                                       bit for bit; setting them (together with
#                                       CASE_COMP_AD / CASE_COMP_AS) runs the
#                                       mantle-contrast variant that
#                                       examples/calib_realistic_2d.jl derives
#                                       from the card's own temperature range.
#                                       See the comment at `COMP_ED`.
#     CASE_SHEAR_MODULUS                Maxwell viscoelasticity: the nondimensional
#                                       shear modulus G.  Unset/empty (the
#                                       default) or 0 is OFF and leaves every
#                                       number bit-identical; a positive value
#                                       turns on the stress history and the
#                                       effective-viscosity cap
#                                       `eta_eff = 1/(1/eta + 1/(G*dt))`.
#                                       WARNING: that cap changes the physical
#                                       regime, see the knob's comment below and
#                                       the guide's viscoelasticity section.
#     CASE_ETA_REF                      the Rayleigh-number reference viscosity in
#                                       the units the composite law returns
#                                       (default 1.0, the calibrated card).  `Ra`
#                                       is defined as `rho g alpha dT d^3/(kappa
#                                       eta_ref)` and the flow solve uses
#                                       `eta/eta_ref`; the calibration makes
#                                       `eta = 1` at (T=0.5, z=0.5, edot_ref), so
#                                       the card's own convention is exactly 1.0.
#                                       A *rescaled* law must be paired with the
#                                       same `CASE_ETA_REF`, otherwise `Ra` keeps
#                                       its value while the physical Rayleigh
#                                       number moves (see the knob's comment).
#                                       `CASE_ETA_REF != 1` makes the driver print
#                                       its convention report at run start and at
#                                       the end of the run (field range, interior
#                                       Rayleigh number, eta_0 in Pa s).
#
# Everything this file writes lives under CASE_OUT:
#     run.log (created by the shell redirect), history.csv (at exit),
#     spinup.h5 / frozen.h5 (checkpoints), frames/frame_%05d_T.bin,
#     frames/frame_%05d_mesh.csv, frames/frame_meta.csv
#
# =============================================================================
# PARAMETER CARD  (all numbers are literals: the run does not depend on
# calib_realistic_2d.jl, which is the derivation of the two prefactors)
# -----------------------------------------------------------------------------
# Geometry / BCs
#   box 2.5 x 1 (5 x 2 base cells, square leaves), four free-slip walls,
#   T_top = 0, T_bot = 1, internal heating H = 10.0  (internal-heating number,
#   i.e. the source of the nondimensional theta equation in this code:
#   Tbar(z) = (1-z) + H/2 z(1-z), lap(Tbar) = -H, so H is the volumetric
#   heating and the conductive base state carries it exactly).
# Rheology  eta_law = :composite, comp_rule = :isostress (ASPECT's partition),
#   comp_n = 3, eta_T0 = 0.5, comp_Ed = 12, comp_Es = 17, comp_Vd = comp_Vs = 0,
#   comp_eps_min = 1e-12, eta in [1e-4, 1e6].
#   Prefactors calibrated (calib_realistic_2d.jl) at
#   z = 0.5, edot_ref = 1.65e3 (the RMS strain rate of the constant-viscosity
#   precursor of this case) so that
#       (i)  eta(T=0.5, z=0.5, edot_ref) = 1
#       (ii) eta(T=0.1)/eta(T=0.9) at z=0.5, edot_ref = 1e4
#   -> comp_Ad = 1.6240183119e5, comp_As = 2.6796419238e-1
#   The [0.1, 0.9] window is *not* the range the field occupies: the base state
#   with H = 10 reaches T = max_z Tbar = (H+2)^2/(8H) = 1.8, and a developed
#   field spans T in [0, 1.647].  Calibrated over
#   that real range the card's realised contrast at the calibration rate is
#   1.96e6 against the mantle range 1e3-1e5, so a reader can take the card for
#   a mantle-like one when it is not.  `calib_realistic_2d.jl` now reports that contrast and
#   derives a variant that targets it: for the default target 1e4 over
#   [0, 1.8] it solves comp_Ed = 6.973731528, comp_Es = 9.879452998,
#   comp_Ad = 1.0658847774e3, comp_As = 2.4961576276e-2; that variant's
#   realised field contrast is 5.9e4 (in the mantle range).  The defaults stay
#   the ASPECT-validated card; the variant is run from the environment with
#   CASE_COMP_ED / CASE_COMP_ES / CASE_COMP_AD / CASE_COMP_AS (the calibration
#   prints the exact command line).
# Viscoelasticity  off (shear_modulus = 0): no stress history and no
#   effective-viscosity change, bit for bit.  `CASE_SHEAR_MODULUS` (a positive
#   nondimensional G) turns the Maxwell terms on; see the warning at the knob:
#   `G dt` caps eta from above, so a G > 0 card runs a *different, softer*
#   problem, not the same problem plus memory.
# Rayleigh-number reference viscosity  eta_ref = 1.0 (CASE_ETA_REF): Ra is
#   defined as rho g alpha dT d^3/(kappa eta_ref) and the flow solve uses
#   eta/eta_ref wherever the law's viscosity enters.  The calibration's value
#   condition makes eta = 1 at (T = 0.5, z = 0.5, edot_ref), so the law's own
#   reference is 1 and the card's Ra = 1e5 is defined with eta_ref = 1, i.e. the
#   physical viscosity at the calibration point.  This is the convention the
#   calibration (`examples/calib_realistic_2d.jl`) declares; a rescaling of the
#   prefactors must be paired with the same rescaling of eta_ref (a law
#   multiplied by c needs eta_ref = c), otherwise Ra keeps its value while the
#   physical Rayleigh number moves.  The card passes its dimensional scale set to
#   the driver, so `CASE_ETA_REF != 1` also prints eta_0 = rho g alpha dT d^3/
#   (Ra kappa) in Pa s.
# Phase transitions (410 / 660 km equivalents, depth = 1-y)
#   y0 = 0.87 : width 0.025, Clapeyron slope +0.032 (dz/dT), drho = +180,
#               B = drho/(rho0 alpha0 dT) = 1.818
#   y0 = 0.78 : width 0.025, Clapeyron slope -0.032,           drho = +300,
#               B = 3.030
#   latent heat latent_L = L/(cp dT) = 0.11 (from L = T (dP/dT) (drho/rho^2):
#   0.094 for the 410, 0.131 for the 660; the code has a single L).
# Numerics
#   Ra = 1e5 (CASE_RA overrides), p = 2, max_level = 7 (leaf 1/256),
#   max_leaves = 10000, dt0/dtmax/dtmin = 1e-6/5e-5/1e-9 (CASE_DT* override),
#   comp_Ad/comp_As = 1.6240183119e5 / 2.6796419238e-1, comp_Ed/comp_Es = 12/17
#   (CASE_COMP_* override; the *energies* knob runs the calibration's
#   mantle-contrast variant, see the rheology paragraph above),
#   eta_min/eta_max = 1e-4 / 1e4 (CASE_ETA_MIN/MAX override),
#   amr_every = 5, refine_frac = 0.2,
#   amr_coarsen_gate = true, amr_hysteresis = 1,
#   coarsen_frac = 0.05, symmetry = :none
#   (the balanced policy's production set, i.e. the G card; the balanced AMR
#   policy is the only one since the classic policy was removed),
#   advection = :skew, ev = 0.11 / ev_cmax = 0.052, cfl = 0.5,
#   pic_mode = :picard, maxpic = 1, linear = :auto, stokes_tol = 1e-3,
#   mg_tol = 1e-8,
#   wall_min_level = 5, wall_strip = 0.1 (the production wall rule; the AMR
#   otherwise never refines the top wall, it sat at level 3/4
#   (h = 1/16..1/32) while the interior is L5/6, and the pointwise Nu_top there
#   differs from the wall-refined value by 1.2 % while the consistent boundary
#   flux differs by 9.6 %.  CASE_WALLMIN=0 turns it off).
#   eta in [1e-4, 1e4]: the calibration needs eta(0.5)=1 with a 1e4 drop over
#   [0.1,0.9], so the cold lid would be eta ~ 2.2e3 at T=0 and eta_max = 1e6
#   produced a 1.6e8 contrast, at which the *direct* reduced-saddle residual is
#   round-off-limited at 4.1e-4 (measured, probe0.jl).  With eta_max = 1e4 the
#   measured contrast is 1.0e7 and the residual 8.5e-10, so 1e4 is used and
#   stokes_tol = 1e-3 only guards against a genuine failure.
#   p=2/max_level=7 is used rather than p=4/max_level=6, and the anelastic/EOS
#   reference state of the brief is NOT expressible together with internal
#   heating in this driver.
# No yielding (yield_c / yield_taumax = Inf, yield_phi = 0) and no strain
# weakening (weak_eps_ref = 0): round 2 adds them.
# =============================================================================

using QuaST, Printf, LinearAlgebra

# ------------------------------------------------------------------ card ----
# Fixed card constants (non-environment literals).
const PORD         = 2
const HHEAT        = 10.0
const COMP_N       = 3.0
const ETA_T0       = 0.5
const COMP_EPS_MIN = 1.0e-12
# The dimensional scale set of the card (the ASPECT scale set): passed to the
# driver only so the eta_ref report can print the physical reference viscosity.
# It changes no number.
const SCALE_SET    = (rho=3300.0, g=9.81, alpha=3.0e-5, dT=1000.0, d=2.9e6,
                      kappa=1.0e-6)
const SLOPE410     = 0.032
const SLOPE660     = -0.032
const WIDTH_PT     = 0.025
const B410         = 180.0 / (3300.0 * 3.0e-5 * 1000.0)   # 1.818
const B660         = 300.0 / (3300.0 * 3.0e-5 * 1000.0)   # 3.030
const LATENT_L     = 0.11
const LATENT_SCALE = (rho_ref=3300.0, cp=1000.0, dT=1000.0, g=9.81, d=2.9e6,
                      T_surface=0.5)   # ASPECT scale set
const NG           = 256        # frame grid (x and y)
const AMR_EVERY    = 5
# Stokes acceptance gate of the driver: `run_semquad_simulation` forwards it as
# both `auto_fallback_tol` (the auto-MG safety net) and `stokes_accept_tol` (the
# direct shift ladder), and fails the step above it.
const STOKES_TOL   = 1.0e-3
# The MG outer tolerance, passed explicitly so a future change of the library
# `mg_tol` default cannot silently over-solve the card (that default is
# deliberately unchanged).  It is `stokes_tol/1e5` = 1e-8: five orders below
# the gate, and the measured movement against the 1e-10 solve is <=2.7e-8, well
# inside the documented MG accuracy class (|du|/|u| <= 2.1e-6, gauge-removed
# |dp|/|p| <= 8.8e-7).
const MG_TOL       = 1.0e-8
const FRAME_STRIDE = 5

function _parse_wall_floats(env::AbstractDict, key::AbstractString)
    raw = strip(String(get(env, key, "")))
    if isempty(raw)
        vals = (nothing, nothing, nothing, nothing)
    else
        parts = Tuple(strip(v) for v in split(raw, ','))
        length(parts) == 4 ||
            throw(ArgumentError("$key needs four comma-separated entries " *
                                "(xminus,xplus,yminus,yplus), got \"$raw\""))
        vals = ntuple(4) do i
            p = parts[i]
            if isempty(p)
                nothing
            else
                v = parse(Float64, p)
                # `parse` accepts NaN/Inf; a wall value must be finite
                isfinite(v) ||
                    throw(ArgumentError("$key entry $i must be finite, got \"$p\""))
                v
            end
        end
    end
    fns = ntuple(i -> vals[i] === nothing ? nothing : ((x, y) -> vals[i]), 4)
    return vals, fns
end

"""
    card_config(env=ENV) -> NamedTuple

Parse and validate every `CASE_*` environment knob of the realistic 2-D card
into one immutable configuration tuple.  Pure and side-effect free so tests and
callers can build arbitrary card configurations in process without mutating
`ENV`.

Notes on key knobs:
- `CASE_SHEAR_MODULUS`: empty/0 disables Maxwell viscoelasticity (bit-identical
  to the non-viscoelastic card).  WARNING: a positive `G` caps effective
  viscosity via `eta_eff = 1/(1/eta + 1/(G*dt))` — at a developed production
  state with `G*dt = 1.485`, effective contrast dropped to ~`5e2` vs material
  `3.3e6`; the stress history is a tensor state, not free-surface topography;
  always inspect the driver's regime report.
- `CASE_COMP_ED`/`CASE_COMP_ES`: default to `12.0`/`17.0` (ASPECT 530/375
  kJ/mol pair); override with `examples/calib_realistic_2d.jl` values for the
  mantle-contrast variant.
- `CASE_ETA_REF`: Rayleigh-number reference viscosity (`default 1.0`, matching
  the calibration's `eta = 1` value condition); must be finite and positive.
- `CASE_WALL_BC`/`CASE_WALL_UN`/`CASE_WALL_T`/`CASE_WALL_TN`: four-entry
  per-wall tuples in `(xminus, xplus, yminus, yplus)` order.
"""
function card_config(env::AbstractDict=ENV)
    Lx = parse(Float64, String(get(env, "CASE_LX", "2.5")))
    cx = parse(Int, String(get(env, "CASE_CX", "5")))
    cy = parse(Int, String(get(env, "CASE_CY", "2")))
    max_level = parse(Int, String(get(env, "CASE_MAXLEV", "7")))
    max_leaves = parse(Int, String(get(env, "CASE_MAXLEAVES", "10000")))
    dt0 = parse(Float64, String(get(env, "CASE_DT0", "1.0e-6")))
    dtmax = parse(Float64, String(get(env, "CASE_DTMAX", "5.0e-5")))
    dtmin = parse(Float64, String(get(env, "CASE_DTMIN", "1.0e-9")))
    Ra = parse(Float64, String(get(env, "CASE_RA", "1.0e5")))
    comp_Ad = parse(Float64, String(get(env, "CASE_COMP_AD", "1.6240183119e5")))
    comp_As = parse(Float64, String(get(env, "CASE_COMP_AS", "2.6796419238e-1")))
    comp_Ed = parse(Float64, String(get(env, "CASE_COMP_ED", "12.0")))
    comp_Es = parse(Float64, String(get(env, "CASE_COMP_ES", "17.0")))
    eta_min = parse(Float64, String(get(env, "CASE_ETA_MIN", "1.0e-4")))
    eta_max = parse(Float64, String(get(env, "CASE_ETA_MAX", "1.0e4")))

    raw_G = strip(String(get(env, "CASE_SHEAR_MODULUS", "")))
    shear_modulus = if isempty(raw_G)
        0.0
    else
        G = parse(Float64, raw_G)
        (isfinite(G) && G >= 0.0) ||
            throw(ArgumentError("CASE_SHEAR_MODULUS must be finite and >= 0 " *
                                "(0 or empty disables viscoelasticity), got \"$raw_G\""))
        G
    end

    raw_er = strip(String(get(env, "CASE_ETA_REF", "1.0")))
    eta_ref = parse(Float64, raw_er)
    (isfinite(eta_ref) && eta_ref > 0.0) ||
        throw(ArgumentError("CASE_ETA_REF must be finite and > 0 (it is the " *
                            "viscosity Ra is defined with, in the units the " *
                            "material law returns), got \"$raw_er\""))

    latent_mode = Symbol(String(get(env, "CASE_LATENT", "per_phase")))
    coarsen_frac = parse(Float64, String(get(env, "CASE_COARSEN", "0.05")))
    ev = parse(Float64, String(get(env, "CASE_EV", "0.11")))
    wall_min_level = parse(Int, String(get(env, "CASE_WALLMIN", "5")))
    wall_strip = parse(Float64, String(get(env, "CASE_WALLSTRIP", "0.1")))
    amr_hysteresis = parse(Int, String(get(env, "CASE_HYST", "1")))
    amr_indicator = Symbol(String(get(env, "CASE_INDICATOR", "theta")))

    raw_wbc = strip(String(get(env, "CASE_WALL_BC", "")))
    wall_bc = if isempty(raw_wbc)
        (:same, :same, :same, :same)
    else
        parts = Tuple(Symbol(strip(v)) for v in split(raw_wbc, ','))
        length(parts) == 4 ||
            throw(ArgumentError("CASE_WALL_BC needs four comma-separated entries " *
                                "(xminus,xplus,yminus,yplus), got \"$raw_wbc\""))
        all(w -> w in (:same, :free, :rigid, :open), parts) ||
            throw(ArgumentError("CASE_WALL_BC entries must be same, free, rigid " *
                                "or open, got \"$raw_wbc\""))
        parts
    end
    wall_un_values, wall_un = _parse_wall_floats(env, "CASE_WALL_UN")
    wall_t_values, wall_t = _parse_wall_floats(env, "CASE_WALL_T")
    wall_tn_values, wall_tn = _parse_wall_floats(env, "CASE_WALL_TN")

    symmetry = Symbol(String(get(env, "CASE_SYMMETRY", "none")))
    symmetry in (:none, :x) ||
        throw(ArgumentError("CASE_SYMMETRY must be none or x, got $symmetry"))
    amr_gate = parse(Int, String(get(env, "CASE_AMR_GATE", "1")))
    amr_gate in (0, 1) ||
        throw(ArgumentError("CASE_AMR_GATE must be 0 or 1, got $amr_gate"))
    extdiag = lowercase(strip(String(get(env, "CASE_EXTDIAG", "0")))) in
              ("1", "true", "yes", "on")
    linear = Symbol(String(get(env, "CASE_LINEAR", "auto")))
    stokes_scaling = Symbol(String(get(env, "CASE_STOKES_SCALING", "none")))
    stokes_scaling in (:none, :equilibrated) ||
        throw(ArgumentError("CASE_STOKES_SCALING must be none or equilibrated, " *
                            "got $stokes_scaling"))

    out = String(get(env, "CASE_OUT",
                     normpath(joinpath(@__DIR__, "..", "out_julia",
                                       "case_realistic"))))
    steps = parse(Int, String(get(env, "CASE_STEPS", "0")))
    frame_every = parse(Int, String(get(env, "CASE_FRAME", "0")))

    return (
        Lx=Lx, cx=cx, cy=cy, p=PORD, H=HHEAT,
        max_level=max_level, max_leaves=max_leaves,
        dt0=dt0, dtmax=dtmax, dtmin=dtmin,
        Ra=Ra, comp_Ad=comp_Ad, comp_As=comp_As,
        comp_Ed=comp_Ed, comp_Es=comp_Es,
        comp_n=COMP_N, eta_T0=ETA_T0, comp_eps_min=COMP_EPS_MIN,
        eta_min=eta_min, eta_max=eta_max,
        shear_modulus=shear_modulus, eta_ref=eta_ref,
        scale_set=SCALE_SET,
        latent_L=LATENT_L, latent_mode=latent_mode,
        ng=NG, amr_every=AMR_EVERY, coarsen_frac=coarsen_frac, ev=ev,
        wall_min_level=wall_min_level, wall_strip=wall_strip,
        amr_hysteresis=amr_hysteresis, amr_indicator=amr_indicator,
        wall_bc=wall_bc,
        wall_un_values=wall_un_values, wall_un=wall_un,
        wall_t_values=wall_t_values, wall_t=wall_t,
        wall_tn_values=wall_tn_values, wall_tn=wall_tn,
        symmetry=symmetry, amr_gate=amr_gate, extdiag=extdiag,
        linear=linear, stokes_tol=STOKES_TOL, mg_tol=MG_TOL,
        stokes_scaling=stokes_scaling, frame_stride=FRAME_STRIDE,
        out=out, steps=steps, frame_every=frame_every,
    )
end

# --------------------------------------------------------------- geometry ----
function make_initial_tree(cfg=card_config())
    qt = Quadtree(cfg.max_level; Lx=cfg.Lx, cells_x=cfg.cx, cells_y=cfg.cy)
    for _ in 1:3, lf in collect(qt.leaves)       # uniform level 3 = 640 leaves
        refine!(qt, lf)
    end
    balance!(qt)
    return qt
end

function phases(cfg=card_config())
    ph = [PhaseTransition(0.87, WIDTH_PT, SLOPE410, 0.5, 180.0, B410),
          PhaseTransition(0.78, WIDTH_PT, SLOPE660, 0.5, 300.0, B660)]
    # `per_phase`: fill `latent` from the slope/drho of each transition at its
    # own reference temperature.  `global` leaves the
    # coefficients unset; `Params.latent_mode` then selects `latent_L`.
    return cfg.latent_mode === :per_phase ?
           per_phase_latent(Params(Ra=cfg.Ra, H=cfg.H), ph; LATENT_SCALE...) : ph
end

function make_params(cfg=card_config())
    return Params(Ra=cfg.Ra, H=cfg.H,
                  eta_law=:composite, comp_rule=:isostress,
                  comp_Ad=cfg.comp_Ad, comp_As=cfg.comp_As,
                  comp_Ed=cfg.comp_Ed, comp_Es=cfg.comp_Es,
                  comp_Vd=0.0, comp_Vs=0.0, comp_n=cfg.comp_n,
                  comp_Tcut=0.0, comp_eps_min=cfg.comp_eps_min,
                  eta_T0=cfg.eta_T0, eta_min=cfg.eta_min, eta_max=cfg.eta_max,
                  # the Rayleigh-number reference viscosity (CASE_ETA_REF):
                  # 1.0 declares the calibration's convention and is inert
                  eta_ref=cfg.eta_ref,
                  bc=:free, wall_bc=cfg.wall_bc, wall_un=cfg.wall_un,
                  wall_t=cfg.wall_t, wall_tn=cfg.wall_tn,
                  latent_L=cfg.latent_L, latent_mode=cfg.latent_mode,
                  # the viscoelastic knob: 0.0 (the empty default) leaves every
                  # viscoelastic term off and the card bit-identical; a positive
                  # value changes the effective viscosity, see `card_config`.
                  shear_modulus=cfg.shear_modulus,
                  # everything below is the round-1 "off" default, written out
                  # so the card is explicit:
                  yield_c=Inf, yield_phi=0.0, yield_taumax=Inf,
                  yield_c_grad=0.0, yield_mu_grad=0.0,
                  weak_f=1.0, weak_eps_ref=0.0,
                  rho_heating=false, rho_cp=false, Di=0.0,
                  heating_adiabatic=false, heating_dissipation=false,
                  refstate=nothing, deviatoric=false)
end

# theta = T - Tbar must vanish on the top/bottom walls (Tbar(0)=1, Tbar(1)=0)
# and be x-symmetric about Lx/2 (symmetry=:x).
seed(x, y, Lx::Float64=2.5) = 0.05 * sinpi(y) * cospi(2.0 * x / Lx) +
                              0.02 * sinpi(2.0 * y) * cospi(4.0 * x / Lx)

# ------------------------------------------------------------ frame writer ----
mutable struct FrameWriter
    dir::String
    meta::IO
    ng::Int
    xs::Vector{Float64}
    ys::Vector{Float64}
    t0::Float64
    nframe::Int
    nu::Bool
end

function FrameWriter(root::String; ng::Int=NG, Lx::Float64=2.5)
    dir = joinpath(root, "frames")
    mkpath(dir)
    metapath = joinpath(dir, "frame_meta.csv")
    fresh = !isfile(metapath) || filesize(metapath) == 0
    io = open(metapath, "a")
    if fresh
        println(io, "frame,step,t,dt,N,leaves,nlev,Tmin,Tmax,Tmean," *
                    "Nu_top,Nu_bot,Vrms,umax,eta_min,eta_max,eta_clip_frac," *
                    "wall_s,ng")
    end
    xs = collect(range(0.0, Lx; length=ng))
    ys = collect(range(0.0, 1.0; length=ng))
    return FrameWriter(dir, io, ng, xs, ys, time(), 0, true)
end

function write_frame!(fw::FrameWriter, st, pr)
    s = st.sq
    L = Set(s.leaves)
    ng = fw.ng
    T = Matrix{Float64}(undef, ng, ng)
    for j in 1:ng, i in 1:ng
        T[j, i] = Tbar(fw.ys[j], pr.H) +
                  QuaST._semquad_eval_at(s, st.theta, fw.xs[i], fw.ys[j], L)
    end
    fn = @sprintf("frame_%05d_T.bin", st.step)
    open(joinpath(fw.dir, fn), "w") do io
        # x varies fastest -> numpy reshape(ng,ng) is A[z,x]; imshow(origin=lower)
        write(io, vec(permutedims(T)))
    end
    open(joinpath(fw.dir, @sprintf("frame_%05d_mesh.csv", st.step)), "w") do io
        for lf in sort(collect(st.qt.leaves))
            h = st.qt.Lx / (st.qt.nx0 * 2.0^lf[1])   # square leaves: Lx/Cx = 1/Cy
            @printf(io, "%d,%.17g,%.17g,%.17g\n", lf[1], lf[2] * h, lf[3] * h, h)
        end
    end
    # diagnostics on the same state the frame shows (cheap: one O(N) sweep each)
    Nut, Nub = semquad_nu_walls(s, st.qt, st.theta, pr)
    Vr = semquad_vrms(s, st.qt, st.ux, st.uz)
    Tmean = semquad_mean_T(s, st.qt, st.theta, pr)
    # viscosity census at the velocity nodes (the "is eta clamped everywhere"
    # health check of the brief).  The values are divided by `pr.eta_ref`, i.e.
    # they are the normalised viscosity the flow solve uses (G257): with the
    # default eta_ref = 1.0 this is bit-identical to the raw law census.
    ed = semquad_strain_rate_field(s, st.ux, st.uz)
    emin = Inf; emax = -Inf; nclip = 0
    # log10(eta) per velocity node, kept for the renderer: the viscosity field is
    # the one thing in this case that the temperature does not show
    logeta = Vector{Float32}(undef, length(ed))
    for g in eachindex(ed)
        y = s.coords[g][2]
        Tn = Tbar(y, pr.H) + st.theta[g]
        v, cl = eta_composite_at(Tn, ed[g], y, pr)
        v /= pr.eta_ref
        logeta[g] = Float32(log10(v))
        emin = min(emin, v); emax = max(emax, v)
        nclip += cl ? 1 : 0
    end
    open(joinpath(fw.dir, @sprintf("frame_%05d_eta.bin", st.step)), "w") do io
        write(io, logeta)
    end
    open(joinpath(fw.dir, @sprintf("frame_%05d_speed.bin", st.step)), "w") do io
        speed = Vector{Float32}(undef, length(ed))
        for g in eachindex(ed)
            speed[g] = Float32(hypot(st.ux[g], st.uz[g]))
        end
        write(io, speed)
    end
    open(joinpath(fw.dir, @sprintf("frame_%05d_nodes.bin", st.step)), "w") do io
        nodes = Vector{Float32}(undef, 2 * length(ed))
        for g in eachindex(ed)
            nodes[2 * g - 1] = Float32(s.coords[g][1])
            nodes[2 * g] = Float32(s.coords[g][2])
        end
        write(io, nodes)
    end
    nlev = length(unique(lf[1] for lf in s.leaves))
    umax = maximum(hypot.(st.ux, st.uz))
    @printf(fw.meta, "%d,%d,%.9e,%.6e,%d,%d,%d,%.6e,%.6e,%.6e,%.9e,%.9e,%.9e,%.6e,%.6e,%.6e,%.6f,%.3f,%d\n", fw.nframe, st.step, st.t, st.dt, s.N, length(s.leaves), nlev, minimum(T), maximum(T), Tmean, Nut, Nub, Vr, umax, emin, emax, nclip / length(ed), time() - fw.t0, ng)
    flush(fw.meta)
    fw.nframe += 1
    return nothing
end

"""Format the 4-line `[case]` run header printed at the start of `run_case`."""
function format_card_header(cfg, mode::AbstractString, amr_every::Int,
                            maxsteps::Int, ph)
    io = IOBuffer()
    @printf(io, "[case] mode=%s Ra=%.1e H=%.1f p=%d max_level=%d max_leaves=%d amr_every=%d steps=%d coarsen=%.4g linear=%s stokes_tol=%.1e mg_tol=%.1e wall_min=%d wall_strip=%.4g ev=%.3g hyst=%d symmetry=%s gate=%d stokes_scaling=%s indicator=%s wall_bc=%s eta_ref=%.6g shear_modulus=%.3g wall_un=%s wall_t=%s wall_tn=%s\n",
            mode, cfg.Ra, cfg.H, cfg.p, cfg.max_level, cfg.max_leaves, amr_every,
            maxsteps, cfg.coarsen_frac, cfg.linear, cfg.stokes_tol, cfg.mg_tol,
            cfg.wall_min_level, cfg.wall_strip, cfg.ev, cfg.amr_hysteresis,
            cfg.symmetry, cfg.amr_gate, cfg.stokes_scaling, cfg.amr_indicator,
            join(string.(cfg.wall_bc), ","), cfg.eta_ref, cfg.shear_modulus,
            join((v === nothing ? "-" : string(v) for v in cfg.wall_un_values), ","),
            join((v === nothing ? "-" : string(v) for v in cfg.wall_t_values), ","),
            join((v === nothing ? "-" : string(v) for v in cfg.wall_tn_values), ","))
    @printf(io, "[case] comp_Ad=%.10e comp_As=%.10e Ed=%.6f Es=%.6f n=%.1f T0=%.2f eta in [%.0e,%.0e]\n",
            cfg.comp_Ad, cfg.comp_As, cfg.comp_Ed, cfg.comp_Es, cfg.comp_n,
            cfg.eta_T0, cfg.eta_min, cfg.eta_max)
    @printf(io, "[case] phases: z0=0.87 w=%.3f slope=%+.3f B=%.4f | z0=0.78 w=%.3f slope=%+.3f B=%.4f | latent_L=%.3f latent_mode=%s\n",
            WIDTH_PT, SLOPE410, B410, WIDTH_PT, SLOPE660, B660,
            cfg.latent_L, cfg.latent_mode)
    @printf(io, "[case] latent coefficients: 410 %s 660 %s (negative = heats a downwelling)\n",
            ph[1].latent === nothing ? "unset" : @sprintf("%+.6f", ph[1].latent),
            ph[2].latent === nothing ? "unset" : @sprintf("%+.6f", ph[2].latent))
    return String(take!(io))
end

"""Build the exact keyword argument tuple passed to `run_semquad_simulation`."""
function driver_kwargs(cfg=card_config(); restart_from::String="",
                       amr_every::Int=cfg.amr_every, maxsteps::Int=10000,
                       checkpoint::String="", phases_list=phases(cfg),
                       callback=nothing, meta=Dict{String,Any}(),
                       verbose::Bool=true)
    return (
        p=cfg.p, tstop=Inf, maxsteps=maxsteps,
        dt0=cfg.dt0, dtmax=cfg.dtmax, dtmin=cfg.dtmin,
        cfl=0.5, dt_growth=1.05,
        maxpic=1, pic_tol=1.0e-6, pic_mode=:picard,
        amr_every=amr_every,
        refine_frac=0.2, coarsen_frac=cfg.coarsen_frac,
        max_leaves=cfg.max_leaves, max_level=cfg.max_level,
        symmetry=cfg.symmetry,
        wall_min_level=cfg.wall_min_level, wall_strip=cfg.wall_strip,
        amr_hysteresis=cfg.amr_hysteresis, amr_indicator=cfg.amr_indicator,
        amr_coarsen_gate=cfg.amr_gate == 1,
        transfer_mode=:nodal,
        advection=:skew, ev=cfg.ev, ev_cmax=0.052, ev_alpha=2,
        linear=cfg.linear, stokes_tol=cfg.stokes_tol, mg_tol=cfg.mg_tol,
        stokes_scaling=cfg.stokes_scaling,
        mass_form=:boussinesq, phases=phases_list, latent_scheme=:implicit,
        # the card's dimensional scale set: only the eta_ref report reads it
        eta_ref_scale=cfg.scale_set,
        callback=callback, verbose=verbose, profile_steps=false,
        restart_from=restart_from, checkpoint_path=checkpoint,
        checkpoint_every=200, checkpoint_meta=meta, extdiag=cfg.extdiag,
    )
end

# ------------------------------------------------------------------ driver ----
function run_case(mode::String; cfg=card_config(), restart_from::String="",
                  amr_every::Int=cfg.amr_every, maxsteps::Int=10000,
                  checkpoint::String="")
    pr = make_params(cfg)
    ph = phases(cfg)
    qt = make_initial_tree(cfg)
    ss = make_semstokes(qt, cfg.p)
    theta0 = [seed(x, y, cfg.Lx) for (x, y) in ss.su.coords]
    if !isempty(restart_from)
        # theta comes from the checkpoint; run_semquad_simulation replaces it.
        theta0 = zeros(ss.su.N)
    end
    fw = FrameWriter(cfg.out; ng=cfg.ng, Lx=cfg.Lx)
    stride = cfg.frame_every > 0 ? cfg.frame_every : cfg.frame_stride
    cb = function (st)
        # `amr_every` zeroes ux/uz right before the callback, so a frame written
        # on an AMR step would carry a zero velocity in its Nu/Vrms columns:
        # offset the cadence by one step past every AMR cycle.
        st.step % stride == 1 && write_frame!(fw, st, pr)
        if st.step % 100 == 0
            @printf("  [case] step=%d t=%.4e leaves=%d N=%d auto_fallbacks=%d\n",
                    st.step, st.t, length(st.qt.leaves), st.sq.N,
                    LAST_AUTO_FALLBACK[].count)
            flush(stdout)
        end
    end
    meta = Dict{String,Any}(
        "case" => "realistic_2d_round1", "Ra" => cfg.Ra, "H" => cfg.H,
        "comp_Ad" => cfg.comp_Ad, "comp_As" => cfg.comp_As,
        "comp_Ed" => cfg.comp_Ed, "comp_Es" => cfg.comp_Es,
        "comp_n" => cfg.comp_n, "eta_T0" => cfg.eta_T0,
        "eta_min" => cfg.eta_min, "eta_max" => cfg.eta_max,
        "eta_ref" => cfg.eta_ref, "latent_L" => cfg.latent_L,
        "latent_mode" => string(cfg.latent_mode),
        "latent410" => ph[1].latent, "latent660" => ph[2].latent,
        "B410" => B410, "B660" => B660, "p" => cfg.p,
        "max_level" => cfg.max_level, "max_leaves" => cfg.max_leaves,
        "mode" => mode, "linear" => string(cfg.linear),
        "wall_min_level" => cfg.wall_min_level, "wall_strip" => cfg.wall_strip,
        "amr_policy" => "balanced", "amr_hysteresis" => cfg.amr_hysteresis,
        "amr_coarsen_gate" => cfg.amr_gate,
        "edot_ref" => 1.65e3, "cfl" => 0.5)
    # Only an opt-in run records it, so the checkpoints of the default card stay
    # byte-identical (the key is diagnostic, not part of the restart guard).
    cfg.extdiag && (meta["extdiag"] = true)
    print(format_card_header(cfg, mode, amr_every, maxsteps, ph))
    flush(stdout)
    kw = driver_kwargs(cfg; restart_from=restart_from, amr_every=amr_every,
                       maxsteps=maxsteps, checkpoint=checkpoint,
                       phases_list=ph, callback=cb, meta=meta, verbose=true)
    t0 = time()
    res = run_semquad_simulation(qt, pr, theta0; kw...)
    wall = time() - t0
    # A resume whose `maxsteps` does not exceed the checkpoint's step number
    # runs zero steps and `res.history` is empty; the final-frame and final-
    # summary paths below index `res.history[end]`, which used to throw a
    # BoundsError.  Fail informatively instead (and write nothing, so the
    # checkpoint/frame stream is untouched).
    if isempty(res.history)
        close(fw.meta)
        @printf("[case] DONE mode=%s steps=%d (no steps were run: maxsteps=%d <= checkpoint step); nothing written\n",
                mode, res.steps, maxsteps)
        return res
    end
    # final frame + history dump
    write_frame!(fw, (step=res.steps, t=res.t, dt=res.history[end][2],
                      theta=res.theta, ux=res.ux, uz=res.uz, sq=res.ss.su,
                      qt=res.qt), pr)
    close(fw.meta)
    # Column 13 `closure` is the **historical** formula, not a flux error: by
    # `(DEC)` it equals `-dH/dt` plus three
    # bookkeeping terms at a transient state and does not close for any Nu
    # definition.  Column 19 `closure_nolatent` is
    # its latent-free form.  The opt-in `resid_A` (CASE_EXTDIAG=1) is the exact
    # residual of the quoted pointwise pair against the scheme's identity
    # (`(ID1)`, NUSSELT_AUDIT §2.3/§3.2).  The extra columns are named by the
    # driver (`res.history_extra`), so the header cannot disagree with the row
    # layout: the default run writes exactly 18 columns and its bitwise hash is
    # unchanged, a latent run adds `closure_nolatent` (19), and
    # `CASE_EXTDIAG=1` adds `resid_A`.
    extra = res.history_extra
    ncol = isempty(res.history) ? 18 + length(extra) : length(res.history[1])
    ncol == 18 + length(extra) ||
        error("history row has $ncol columns but the driver named " *
              "$(18 + length(extra)) appended columns; the layout changed " *
              "under the writer")
    open(joinpath(cfg.out, "history.csv"), "w") do io
        print(io, "t,dt,Nu_top,Nu_bot,Vrms,meanT,N,leaves,div_max,hmin,umax,cfl,closure,usrms_surf,umax_surf,W,U,balance")
        isempty(extra) || print(io, ",", join(extra, ","))
        println(io)
        for r in res.history
            isempty(r) && continue
            @printf(io, "%.9e,%.6e,%.9e,%.9e,%.9e,%.9e,%d,%d,%.6e,%.6e,%.6e,%.6e,%.6e,%.6e,%.6e,%.9e,%.9e,%.6e", r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10], r[11], r[12], r[13], r[14], r[15], r[16], r[17], r[18])
            for k in 19:ncol
                @printf(io, ",%.9e", r[k])
            end
            println(io)
        end
    end
    # `res.steps` is the absolute step number, so a resumed run must not divide
    # the wall time by it (a 200-step resume of step 18800 would print
    # 0.06 s/step); `res.history` holds one row per step *actually run*.
    nrun = max(length(res.history), 1)
    @printf("[case] DONE mode=%s steps=%d t=%.6e wall=%.1f s (%.3f s/step) linear=%s scaled=%d auto_fallbacks=%d\n",
            mode, res.steps, res.t, wall, wall / nrun, cfg.linear,
            LAST_SEMSTOKES_SCALED[], LAST_AUTO_FALLBACK[].count)
    last = res.history[end]
    @printf("[case] final: Nu_top=%.6f Nu_bot=%.6f Vrms=%.6e meanT=%.6f closure=%.3e leaves=%d N=%d\n",
            last[3], last[4], last[5], last[6], last[13], last[8], last[7])
    return res
end

# ------------------------------------------------------------------- freeze ----
"""Rewrite a checkpoint's `amr_every` to 0 so it can be restarted frozen.

`amr_every` is part of the driver's `run_config` (it changes the trajectory) and
is compared on restart, so a frozen restart needs the stored value to be 0 as
well.  Only that one string is changed; the state (tree/theta/ux/uz/pv/dt/t/
step, and the optional `:balanced` cooldown) is copied verbatim.  No solver code
is touched — this uses the public `load_semquad_state` / `save_semquad_state`
API."""
function freeze_checkpoint(src::String, dst::String)
    st = load_semquad_state(src)
    cfg = copy(st.config)
    cfg["amr_every"] = "0.0"
    save_semquad_state(dst, st.qt, st.theta, st.theta_prev, st.ux, st.uz, st.pv;
                       t=st.t, dt=st.dt, dt_prev=st.dt_prev, step=st.step,
                       p=st.p, config=cfg, meta=Dict("frozen_from" => src),
                       cooldown=st.cooldown,
                       velocity_stale=st.velocity_stale)
    @printf("[case] froze %s -> %s (leaves=%d t=%.6e step=%d)\n", src, dst,
            length(st.qt.leaves), st.t, st.step)
    return dst
end

# ------------------------------------------------------- wall-refinement seed ----
"""Build a wall-refined seed checkpoint from `src`, at the card's leaf budget.

Two things have to be done here, both with the public API only:

1. **The restart guard.**  `wall_min_level`/`wall_strip` are `run_config` keys
   and are compared on restart, so a checkpoint written with the walls
   unrefined cannot be resumed with `CASE_WALLMIN > 0`:

       restart configuration mismatch ...: wall_min_level: checkpoint=0.0, current=5.0

   The guard is not bypassed: the seed carries the new values (only those two
   strings are rewritten) and the source is never touched.
2. **The leaf budget.**  At `max_leaves = 8192` a wall refinement on the B2 tree
   is a no-op, measured: `refine_wall_to_min!` takes 8188 -> 9682 leaves, then
   the driver's hard budget pass merges the new wall children straight back
   (their indicator is zero, and only the *pre-existing* wall leaves are in its
   `protect` set) -> 8314 leaves, top row back at level 3/4.  That is the
   budget's lowest-error merge rule acting on the refinement it was supposed to
   keep, not a wall-criterion error.  Since `src` is not touched here, the
   seed does the redistribution explicitly instead: refine the wall strips, put
   every leaf of the strip (the new children included) in the protect set, and
   merge the lowest-error **interior** quartets back down to `max_leaves`.  The
   card's budget is then respected exactly and every AMR cycle that follows
   protects the (already refined) wall strip.

The state (tree, theta, theta_prev, ux, uz, pv, t, dt, dt_prev, step, p) is
transferred to the new tree; dt, t and the step are copied verbatim.  Nothing
in `src` is touched."""
function wall_checkpoint(src::String; cfg=card_config(),
                         wall_min_level::Int=cfg.wall_min_level,
                         wall_strip::Float64=cfg.wall_strip,
                         max_leaves::Int=cfg.max_leaves,
                         ev::Float64=cfg.ev)
    wall_min_level >= 0 ||
        throw(ArgumentError("CASE_WALLMIN must be >= 0, got $wall_min_level"))
    0.0 < wall_strip < 0.5 ||
        throw(ArgumentError("CASE_WALLSTRIP must be in (0, 0.5), got $wall_strip"))
    st = load_semquad_state(src)
    cdict = copy(st.config)
    old_min = get(cdict, "wall_min_level", "unset")
    old_strip = get(cdict, "wall_strip", "unset")
    old_cap = get(cdict, "max_leaves", "unset")
    cdict["wall_min_level"] = string(Float64(wall_min_level))
    cdict["wall_strip"] = string(Float64(wall_strip))
    # the leaf budget is part of run_config and the restart guard compares it;
    # a wall-refined seed that is meant for a larger budget must say so, or the
    # resume is refused with "max_leaves: checkpoint=8192.0, current=10000.0"
    cdict["max_leaves"] = string(Float64(max_leaves))
    # `ev` likewise: the restart guard compares it, and an EV sensitivity test
    # must be able to start from a checkpoint written with another value
    old_ev = get(cdict, "ev", "unset")
    cdict["ev"] = string(Float64(ev))
    # `symmetry` is a `run_config` key too (the guard must not let a resume switch
    # the x-mirror rule silently), and a wall seed prepared for a
    # `CASE_SYMMETRY=none` run has to carry that value.  Rewriting the string is
    # the only thing that changes; the tree work below then follows `cfg.symmetry`
    # (no mirror repairs when the mirror rule is off).
    old_sym = get(cdict, "symmetry", "unset")
    cdict["symmetry"] = string(cfg.symmetry)
    qt = st.qt
    ss_old = make_semstokes(qt, st.p)
    leaves0 = length(qt.leaves)
    # the gradient-jump indicator of the *current* tree: the interior quartets
    # that get merged are the lowest-error ones, exactly the budget's rule
    eta = semquad_gradient_jump(ss_old.su, qt, st.theta)
    nref = refine_wall_to_min!(qt, wall_min_level; geom=CartesianBox(qt), strip=wall_strip,
                               symmetry=cfg.symmetry)
    leaves_wall = length(qt.leaves)
    # The source checkpoint is not mirror-closed (120 non-mirrored leaves at
    # step 6130, §15), so close it here: otherwise the x-mirror invariant is
    # inherited by every following cycle and the "symmetric mesh" claim stays
    # false for the whole run.  `mirror_close!` only refines, and the paired
    # budget merge below is what pays for it.  Under `CASE_SYMMETRY=none` there
    # is no invariant to repair and the pass is skipped.
    defect0 = mirror_defect(qt)
    closed, closed_ok = cfg.symmetry === :x ? mirror_close!(qt; max_level=cfg.max_level) :
                                              (0, true)
    defect1 = mirror_defect(qt)
    closed_ok || @warn "wall seed: mirror_close! could not close the tree " *
                       "(max_level=$(cfg.max_level)): $defect1 non-mirrored leaves"
    rows = wall_rows(qt)
    leaves1 = length(qt.leaves)
    # protect every leaf of the wall strip, the new children included
    protect = Set{NTuple{3,Int}}()
    for lf in qt.leaves
        h = 1.0 / (qt.ny0 * (1 << lf[1]))        # = leaf_hy(qt, lf[1])
        zc = (lf[3] + 0.5) * h
        if lf[3] == 0 || lf[3] == qt.ny0 * (1 << lf[1]) - 1 ||
           zc <= wall_strip || zc >= 1.0 - wall_strip
            push!(protect, lf)
        end
    end
    merged, budget_ok = semquad_enforce_leaf_budget!(qt, copy(eta);
                            max_leaves=max_leaves, protect=protect,
                            symmetry=cfg.symmetry)
    budget_ok || @warn "wall seed: leaf budget not reachable: " *
                       "$(length(qt.leaves)) leaves > max_leaves=$max_leaves"
    # transfer the state onto the new tree (theta/velocity on the scalar space,
    # the pressure on its own space; dt/t/step are copied verbatim)
    ss = make_semstokes(qt, st.p)
    theta = transfer_semquad(ss_old.su, st.theta, ss.su; mode=:nodal,
                             zero_walls=true, qt_new=qt)
    theta_prev = transfer_semquad(ss_old.su, st.theta_prev, ss.su; mode=:nodal,
                                  zero_walls=true, qt_new=qt)
    ux = transfer_semquad(ss_old.su, st.ux, ss.su; mode=:nodal,
                          zero_walls=false, qt_new=qt)
    uz = transfer_semquad(ss_old.su, st.uz, ss.su; mode=:nodal,
                          zero_walls=false, qt_new=qt)
    pv = transfer_semquad(ss_old.sp, st.pv, ss.sp; mode=:nodal,
                          zero_walls=false, qt_new=qt)
    dst = joinpath(cfg.out, "seed",
                   @sprintf("wall_min%d_strip%g_from_step%06d.h5",
                            wall_min_level, wall_strip, st.step))
    mkpath(dirname(dst))
    # The `:balanced` cooldown is deliberately not copied: its keys refer to the
    # source leaf set, and this seed changes the tree (wall refinement, mirror
    # closure and budget merges).  The new branch starts with an empty cooldown,
    # exactly like a fresh run; a source checkpoint without cooldown data would
    # load an empty one anyway.
    save_semquad_state(dst, qt, theta, theta_prev, ux, uz, pv;
                       t=st.t, dt=st.dt, dt_prev=st.dt_prev, step=st.step,
                       p=st.p, config=cdict,
                       meta=Dict("wall_retuned_from" => src,
                                 "wall_seed_refined" => nref,
                                 "wall_seed_merged" => merged))
    @printf("[case] wall seed: %s (step %d) -> %s\n", src, st.step, dst)
    @printf("[case] wall seed: wall_min_level %s -> %.1f, wall_strip %s -> %.4g, max_leaves %s -> %d, ev %s -> %.3g, symmetry %s -> %s (config keys rewritten: these five)\n",
            old_min, Float64(wall_min_level), old_strip, wall_strip, old_cap,
            max_leaves, old_ev, ev, old_sym, cfg.symmetry)
    @printf("[case] wall seed: %d -> %d leaves by the wall rule (refined %d), %d mirror repairs (nonmirrored %d -> %d) -> %d leaves, then %d interior quartets merged -> %d leaves (budget %d, reached=%s, nonmirrored=%d)\n",
            leaves0, leaves_wall, nref, closed, defect0, defect1, leaves1,
            merged, length(qt.leaves), max_leaves, budget_ok,
            mirror_defect(qt))
    @printf("[case] wall seed: bottom row %s | top row %s\n", rows.bottom, rows.top)
    return dst
end

"""Level census of the bottom/top wall rows, e.g. `L5=160` (for the log)."""
function wall_rows(qt::Quadtree)
    top = [lf[1] for lf in qt.leaves if lf[3] == qt.ny0 * (1 << lf[1]) - 1]
    bot = [lf[1] for lf in qt.leaves if lf[3] == 0]
    pk(v) = isempty(v) ? "-" :
            join(["L$(l)=$(count(==(l), v))" for l in sort(unique(v))], " ")
    return (bottom=pk(bot), top=pk(top))
end

# ------------------------------------------------------- symmetry seed ----
"""Copy a checkpoint with its stored `symmetry` rewritten to `cfg.symmetry`.

`symmetry` is part of the driver's `run_config` and is compared on restart (the
guard exists so a resume cannot silently change the AMR/mirror rule), so a
`CASE_SYMMETRY=none` run cannot start from a checkpoint written with `:x`:

    restart configuration mismatch ...: symmetry: checkpoint=x, current=none

The guard is not bypassed here either: the seed carries the new string and the
source is never touched.  Unlike `wall_checkpoint` **nothing else is changed** --
the tree, theta/theta_prev, ux/uz, pv, t, dt, dt_prev, step and maxlevel are
copied verbatim, and so is the optional `:balanced` AMR cooldown (the tree is
unchanged, so its leaf keys remain valid).  A :x tree resumed as `:none` still
has `mirror_defect == 0`; it simply stops being *repaired*, and from the first
cycle on only the actual field decides the leaf set."""
function symmetry_checkpoint(src::String, dst::String; cfg=card_config())
    st = load_semquad_state(src)
    cdict = copy(st.config)
    old = get(cdict, "symmetry", "unset")
    old == string(cfg.symmetry) && @warn "symmetry seed: the checkpoint already " *
                                         "says symmetry=$old, the copy is a no-op"
    cdict["symmetry"] = string(cfg.symmetry)
    mkpath(dirname(dst))
    save_semquad_state(dst, st.qt, st.theta, st.theta_prev, st.ux, st.uz, st.pv;
                       t=st.t, dt=st.dt, dt_prev=st.dt_prev, step=st.step,
                       p=st.p, config=cdict, ev=st.ev,
                       cooldown=st.cooldown,
                       velocity_stale=st.velocity_stale,
                       meta=Dict("symmetry_retuned_from" => src,
                                 "symmetry_from" => old))
    @printf("[case] symmetry seed: %s (step %d, %d leaves, mirror_defect=%d) -> %s (symmetry %s -> %s)\n",
            src, st.step, length(st.qt.leaves), mirror_defect(st.qt), dst,
            old, cfg.symmetry)
    return dst
end

# --------------------------------------------------------------------- main ----
function main(args=ARGS; env::AbstractDict=ENV)
    cfg = card_config(env)
    mode = length(args) >= 1 ? args[1] : "short"
    if cfg.extdiag
        # The extra `resid_A` column changes history.csv's layout, and every
        # reader of an existing directory (watchdog, live_render, the analysis
        # snippets) indexes columns by name.  A
        # mid-run layout change would make the new rows silently disagree with
        # the old ones, so the opt-in is only accepted in a *new* output
        # directory.
        for marker in ("history.csv", "spinup.h5", "frozen.h5", "resume.h5",
                       "short.h5", "frames")
            p = joinpath(cfg.out, marker)
            ispath(p) && error("CASE_EXTDIAG=1 appends a history.csv column " *
                               "and is only allowed in a new CASE_OUT " *
                               "directory; $p already exists")
        end
    end
    mkpath(cfg.out)
    if mode == "smoke"
        run_case("smoke"; cfg=cfg, maxsteps=cfg.steps > 0 ? cfg.steps : 10)
    elseif mode == "short"
        run_case("short"; cfg=cfg, maxsteps=cfg.steps > 0 ? cfg.steps : 150,
                 checkpoint=joinpath(cfg.out, "short.h5"))
    elseif mode == "spinup"
        run_case("spinup"; cfg=cfg, maxsteps=cfg.steps > 0 ? cfg.steps : 10000,
                 checkpoint=joinpath(cfg.out, "spinup.h5"))
    elseif mode == "freeze"
        src = length(args) >= 2 ? args[2] : joinpath(cfg.out, "spinup.h5")
        dst = joinpath(cfg.out, "frozen.h5")
        freeze_checkpoint(src, dst)
        run_case("freeze"; cfg=cfg, restart_from=dst, amr_every=0,
                 maxsteps=cfg.steps > 0 ? cfg.steps : 20000,
                 checkpoint=joinpath(cfg.out, "frozen.h5"))
    elseif mode == "wallrefine"
        # Resume a checkpoint under a *changed* wall-refinement rule: the seed
        # copy carries the new wall keys, the rest of the configuration is the
        # checkpoint's, so the restart guard still checks everything else.
        src = length(args) >= 2 ? args[2] : joinpath(cfg.out, "spinup.h5")
        sd = wall_checkpoint(src; cfg=cfg)
        run_case("wallrefine"; cfg=cfg, restart_from=sd, amr_every=cfg.amr_every,
                 maxsteps=cfg.steps > 0 ? cfg.steps : 2000,
                 checkpoint=joinpath(cfg.out, "resume.h5"))
    elseif mode == "resume"
        # continue any checkpoint with the spin-up settings (AMR on)
        src = length(args) >= 2 ? args[2] : joinpath(cfg.out, "spinup.h5")
        run_case("resume"; cfg=cfg, restart_from=src, amr_every=cfg.amr_every,
                 maxsteps=cfg.steps > 0 ? cfg.steps : 2000,
                 checkpoint=joinpath(cfg.out, "resume.h5"))
    elseif mode == "symseed"
        # Prepare a `CASE_SYMMETRY` switch only: one config string is rewritten,
        # the state is copied verbatim.  Resume the printed seed with
        # `CASE_SYMMETRY` set to the same value.
        src = length(args) >= 2 ? args[2] : joinpath(cfg.out, "spinup.h5")
        symmetry_checkpoint(src,
            joinpath(cfg.out, "seed", "symmetry_$(cfg.symmetry)_from_" * basename(src));
            cfg=cfg)
    else
        error("unknown mode `$mode`; use smoke|short|spinup|freeze|wallrefine|resume|symseed")
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
