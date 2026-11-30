# External Published Literature Benchmarks for QuaST (Stage U4):
#   1. King et al. (2010, GJI 180:73-87): 2-D Cartesian compressible convection
#      (TALA & ALA, Ra = 1e4, Di = 0.25 / 0.5, Tsurf = 0.091, Adams-Williamson).
#   2. Davies et al. (2022, GMD 15:5127-5166) Case 2.3 (BA_Ra103_vv_FS):
#      2-D cylindrical annulus variable-viscosity free-slip convection
#      (R0 = 1.22, R1 = 2.22, Phi = 2pi, Ra = 1e3, eta(T) = 1000^(-T)).
#   3. van Keken et al. (1997, JGR 102:22477-22495) Cases 1a & 1b:
#      Thermochemical Rayleigh-Taylor instability (Lx = 0.9142, rigid top/bot,
#      free-slip sides, viscosity ratio 1 and 10, PIC tracers).
#
# Run from the repository root:
#   julia --project=. --threads=4 examples/benchmark_external.jl [king|davies|vankeken|all]

using QuaST
using Printf
using LinearAlgebra

function _uniform_box_tree(level::Int; Lx::Float64=1.0)
    qt = Quadtree(level; Lx=Lx)
    for _ in 1:level
        for lf in collect(qt.leaves)
            refine!(qt, lf)
        end
    end
    balance!(qt)
    return qt
end

"""
    run_king2010(; mode=:tala, Ra=1.0e4, Di=0.25, level=4, p=2,
                 dt0=1.0e-3, dtmax=2.0e-2, cfl=1.0, tstop=2.0,
                 maxsteps=600, steady_tol=1.0e-6, steady_window=10,
                 tmin=0.15, linear=:direct, verbose=false)

Run the King et al. (2010, GJI 180:73-87) 2-D Cartesian compressible convection
benchmark (`1 x 1` free-slip box, `Tsurf = 0.091`, `Twall_bot = 1.091`,
Adams-Williamson EOS with Gruneisen gamma = 1, `alpha = cp = rho0 = 1`,
`g = Di` so `Lambda = Di`, `Tad(z) = Tsurf * exp(Di * (1 - z))`, and
`rho(z) = exp(Di * (1 - z))`).

- `mode = :tala`: Truncated Anelastic Liquid Approximation (`div(rho u) = 0`,
  `deviatoric = true`, `compress_p = false` — omits dynamic-pressure buoyancy).
- `mode = :ala`: Anelastic Liquid Approximation (`div(rho u) = 0`,
  `deviatoric = true`, `compress_p = true`, `compress_gamma = 1.0`).
"""
function run_king2010(; mode::Symbol=:tala, Ra::Float64=1.0e4, Di::Float64=0.25,
                      level::Int=4, p::Int=2,
                      dt0::Float64=1.0e-3, dtmax::Float64=2.0e-2,
                      cfl::Float64=1.0, tstop::Float64=2.0,
                      maxsteps::Int=600, steady_tol::Float64=1.0e-6,
                      steady_window::Int=10, tmin::Float64=0.15,
                      linear::Symbol=:direct, verbose::Bool=false)
    mode in (:tala, :ala) ||
        throw(ArgumentError("mode must be :tala or :ala (got :$mode)"))
    Tsurf = 0.091
    qt = _uniform_box_tree(level; Lx=1.0)
    sq = make_semquad(qt, p)
    rs = SemRefState(Tsurf=Tsurf, alpha=1.0, cp=1.0, g=Di, rho0=1.0,
                     eos=:adams_williamson, nz=129)
    is_ala = mode === :ala
    pr = Params(Ra=Ra, H=0.0, eta_law=:expT, deta_T=1.0, bc=:free,
                refstate=rs, Di=Di,
                heating_adiabatic=true, heating_dissipation=true,
                rho_ref_weight=true,
                compress_p=is_ala, compress_gamma=1.0,
                deviatoric=true,
                Twall_top=Tsurf, Twall_bot=1.0 + Tsurf)
    # Initial condition: conductive linear profile + single-cell cosine mode
    # minus the adiabatic reference state (matches wall boundary targets).
    th0 = [begin
        T_init = Tsurf + (1.0 - y) + 0.1 * sin(pi * y) * cos(pi * x)
        T_init - semquad_base_T(pr, y)
    end for (x, y) in sq.coords]
    res = run_semquad_simulation(qt, pr, th0;
                                 p=p, dt0=dt0, dtmax=dtmax, cfl=cfl,
                                 tstop=tstop, maxsteps=maxsteps,
                                 advection=:galerkin, ev=0.0,
                                 linear=linear,
                                 mass_form=:anelastic,
                                 nu_cbf=true,
                                 steady_tol=steady_tol,
                                 steady_window=steady_window,
                                 steady_vrms=true, tmin=tmin,
                                 verbose=verbose)
    last_row = res.history[end]
    # History columns (src/driver/diagnostics_row.jl):
    #   [1]=t, [2]=dt, [3]=Nu_top, [4]=Nu_bot, [5]=Vrms, [6]=Tmean, ...,
    #   [16]=W, [17]=U, [18]=bal, [19]=Nu_top_cbf, [20]=Nu_bot_cbf
    Nu_top = last_row[3]
    Nu_bot = last_row[4]
    Vrms = last_row[5]
    Tmean = last_row[6]
    Nu_top_cbf = last_row[end - 1]
    Nu_bot_cbf = last_row[end]
    W, U = semquad_work_dissipation(res.ss.su, res.qt, pr, res.theta,
                                    res.ux, res.uz, (x, y) -> 1.0)
    return (mode=mode, Ra=Ra, Di=Di, level=level, leaves=length(res.qt.leaves),
            steps=res.steps, t=res.t,
            Nu_top=Nu_top, Nu_bot=Nu_bot,
            Nu_top_cbf=Nu_top_cbf, Nu_bot_cbf=Nu_bot_cbf,
            Vrms=Vrms, Tmean=Tmean, Tmean_shifted=Tmean - Tsurf,
            W=W, U=U, work_bal=abs(Ra * W - U) / max(abs(U), 1e-30),
            nu_diff=abs(Nu_top_cbf - Nu_bot_cbf) / max(abs(Nu_top_cbf), 1e-30),
            res=res)
end

"""
    run_davies_case23(; nx=16, ny=192, p=2, dt0=1.0e3, dtmax=1.0e3,
                      cfl=0.0, tstop=1.0e8, maxsteps=20,
                      maxpic=200, pic_relax=0.4, pic_tol=1.0e-7,
                      steady_tol=1.0e-6, steady_window=3, tmin=0.0,
                      annulus_ic=:firedrake, linear=:auto,
                      mg_threads=min(4, Threads.nthreads()), verbose=false)

Run Davies et al. (2022, GMD 15:5127-5166) Case 2.3 (`BA_Ra103_vv_FS`):
2-D cylindrical annulus (`R0 = 1.22, R1 = 2.22, Phi = 2pi`, periodic seam,
free-slip walls), `Ra = 1e3`, `eta(T) = 1000^(-T)`, `H = 0`, using the
documented damped steady-relaxation mode (`cfl = 0`, large `dt0`,
`pic_relax = 0.4`) so the coupled steady Stokes/energy fixed point is solved
directly without thousands of CFL-limited transient steps.
Published ASPECT ref-7 steady reference (1536 x 128): `Nu_T = 5.102`,
`Nu_B = 5.121`, `Vrms = 79.632`, `<T> = 0.582`.
"""
function run_davies_case23(; nx::Int=16, ny::Int=192, p::Int=2,
                           dt0::Float64=1.0e3, dtmax::Float64=1.0e3,
                           cfl::Float64=0.0, tstop::Float64=1.0e8,
                           maxsteps::Int=20, maxpic::Int=200,
                           pic_relax::Float64=0.4, pic_tol::Float64=1.0e-7,
                           steady_tol::Float64=1.0e-6,
                           steady_window::Int=3, tmin::Float64=0.0,
                           annulus_ic::Symbol=:firedrake,
                           linear::Symbol=:auto,
                           mg_threads::Int=min(4, Threads.nthreads()),
                           verbose::Bool=false)
    ispow2(nx) || throw(ArgumentError("nx must be a power of 2 (got $nx)"))
    ny % nx == 0 || throw(ArgumentError("ny must be a multiple of nx (got $nx x $ny)"))
    lvl = trailing_zeros(nx)
    cells_y = div(ny, nx)
    g = PolarAnnulus(1.22, 2.22, 2.0 * pi; seam=:periodic)
    qt = Quadtree(lvl; cells_x=1, cells_y=cells_y, seam=:periodic)
    for _ in 1:lvl
        for lf in collect(qt.leaves)
            refine!(qt, lf)
        end
    end
    balance!(qt)
    sq = make_semquad(qt, p; geom=g)
    pr = Params(Ra=1.0e3, H=0.0, eta_law=:expT, deta_T=1000.0, bc=:free)
    th0 = zeros(Float64, sq.N)
    res = run_semquad_simulation(qt, pr, th0;
                                 p=p, geom=g, annulus_ic=annulus_ic,
                                 dt0=dt0, dtmax=dtmax, cfl=cfl,
                                 tstop=tstop, maxsteps=maxsteps,
                                 maxpic=maxpic, pic_relax=pic_relax,
                                 pic_tol=pic_tol,
                                 advection=:galerkin, ev=0.0,
                                 linear=linear, mg_threads=mg_threads,
                                 nu_cbf=true,
                                 steady_tol=steady_tol,
                                 steady_window=steady_window,
                                 steady_vrms=true, tmin=tmin,
                                 verbose=verbose)
    last_row = res.history[end]
    Nu_top = last_row[3]
    Nu_bot = last_row[4]
    Vrms = last_row[5]
    Tmean = last_row[6]
    Nu_top_cbf = last_row[end - 1]
    Nu_bot_cbf = last_row[end]
    return (nx=nx, ny=ny, leaves=length(res.qt.leaves),
            steps=res.steps, t=res.t,
            Nu_top=Nu_top, Nu_bot=Nu_bot,
            Nu_top_cbf=Nu_top_cbf, Nu_bot_cbf=Nu_bot_cbf,
            Vrms=Vrms, Tmean=Tmean,
            nu_diff=abs(Nu_top_cbf - Nu_bot_cbf) / max(abs(Nu_top_cbf), 1e-30),
            res=res)
end

"""
    run_vankeken1997(; case=:case1a, level=4, p=2, per_leaf=25,
                     tstop=350.0, dt0=2.0, dtmax=5.0, cfl=0.5,
                     maxsteps=400, tracer_scheme=:rk2,
                     tracer_projection=:lumped, linear=:direct, verbose=false)

Run the van Keken et al. (1997, JGR 102:22477-22495) thermochemical
Rayleigh-Taylor instability benchmark on `[0, 0.9142] x [0, 1]` with rigid
top/bottom walls, free-slip sides, and initial interface
`y_i(x) = 0.2 + 0.02 * cos(pi * x / 0.9142)`:

- `case = :case1a`: isoviscous (`eta_b / eta_t = 1`, `deta_C = 1.0`).
  Published consensus first peak: `Vrms_peak ~ 0.00309` at `t_peak ~ 208-213`.
- `case = :case1b`: light bottom layer 10x weaker (`eta_b / eta_t = 0.1`,
  `deta_C = 0.1` for `C = 1` in the light bottom layer).
"""
function run_vankeken1997(; case::Symbol=:case1a, level::Int=4, p::Int=2,
                          per_leaf::Int=25, tstop::Float64=350.0,
                          dt0::Float64=2.0, dtmax::Float64=5.0,
                          cfl::Float64=0.5, maxsteps::Int=400,
                          tracer_scheme::Symbol=:rk2,
                          tracer_projection::Symbol=:lumped,
                          linear::Symbol=:direct, verbose::Bool=false)
    case in (:case1a, :case1b) ||
        throw(ArgumentError("case must be :case1a or :case1b (got :$case)"))
    Lx = 0.9142
    qt = _uniform_box_tree(level; Lx=Lx)
    sq = make_semquad(qt, p)
    # C = 1 in the buoyant (light) bottom layer y < y_i(x), C = 0 in the dense
    # upper layer.  With Ra = 1.0 and comp_B = -1.0, buoyancy is
    #   f_y = -Ra * comp_B * C = +C  (upward on the light bottom layer).
    # For Case 1b (bottom layer 10x weaker), deta_C = 0.1 gives
    #   eta(C=1) = 0.1,  eta(C=0) = 1.0.
    deta_C = case === :case1a ? 1.0 : 0.1
    # Pure isothermal Rayleigh-Taylor: Twall_bot = Twall_top = 0 and
    # theta0 = -Tbar(y) = -(1 - y) so total temperature T = Tbar + theta = 0
    # identically for all time (the remaining -Ra*(1-y)*e_y is purely
    # hydrostatic and produces zero velocity).
    pr = Params(Ra=1.0, H=0.0, eta_law=:expT, deta_T=1.0,
                Twall_bot=0.0, Twall_top=0.0,
                bc=:free, wall_bc=(:free, :free, :rigid, :rigid),
                comp_B=-1.0, deta_C=deta_C)
    th0 = [-semquad_base_T(pr, y) for (x, y) in sq.coords]
    y_iface(x) = 0.2 + 0.02 * cos(pi * x / Lx)
    sw = init_tracers(sq, (x, y) -> y < y_iface(x) ? 1.0 : 0.0;
                      per_leaf=per_leaf, placement=:regular, names=["light"])

    res = run_semquad_simulation(qt, pr, th0;
                                 p=p, dt0=dt0, dtmax=dtmax, cfl=cfl,
                                 tstop=tstop, maxsteps=maxsteps,
                                 linear=linear, tracers=sw,
                                 tracer_scheme=tracer_scheme,
                                 tracer_projection=tracer_projection,
                                 tracer_clamp=(0.0, 1.0),
                                 verbose=verbose)
    ts = [row[1] for row in res.history]
    vrms_hist = [row[5] for row in res.history]
    entr_end = semquad_entrainment(res.ss.su, res.qt, res.comp[1]; y_above=0.2)
    # Locate first local peak of Vrms
    ipk = argmax(vrms_hist)
    for k in 2:(length(vrms_hist) - 1)
        if vrms_hist[k] > vrms_hist[k - 1] && vrms_hist[k] >= vrms_hist[k + 1] &&
           vrms_hist[k] > 0.5 * maximum(vrms_hist)
            ipk = k
            break
        end
    end
    return (case=case, level=level, leaves=length(res.qt.leaves),
            nparticles=length(res.tracers.x), steps=res.steps, t_end=res.t,
            t_peak=ts[ipk], vrms_peak=vrms_hist[ipk],
            entr_end=entr_end,
            ts=ts, vrms=vrms_hist, res=res)
end

function main(args=ARGS)
    which = isempty(args) ? "all" : lowercase(args[1])
    if which in ("king", "all")
        println("=== King et al. (2010) 2-D Compressible Convection (Ra=1e4) ===")
        flush(stdout)
        for mode in (:tala, :ala), Di in (0.25, 0.5)
            r = run_king2010(mode=mode, Ra=1.0e4, Di=Di, level=4)
            @printf("  %-4s Di=%.2f L=%d (%d leaves, %d steps, t=%.3f): Nu_pt=(%.5f,%.5f) Nu_cbf=(%.5f,%.5f) Vrms=%.4f <T>=%.5f (<T>-Ts=%.5f) nu_diff=%.2e work_bal=%.2e\n",
                    String(mode), Di, r.level, r.leaves, r.steps, r.t,
                    r.Nu_top, r.Nu_bot, r.Nu_top_cbf, r.Nu_bot_cbf,
                    r.Vrms, r.Tmean, r.Tmean_shifted,
                    r.nu_diff, r.work_bal)
            flush(stdout)
        end
    end
    if which in ("davies", "all")
        println("=== Davies et al. (2022) Case 2.3 (BA_Ra103_vv_FS, eta=1000^-T) ===")
        flush(stdout)
        for (nx, ny) in ((8, 96), (16, 192))
            r = run_davies_case23(nx=nx, ny=ny)
            @printf("  %dx%d (%d leaves, %d steps, t=%.3f): Nu_pt=(%.5f,%.5f) Nu_cbf=(%.5f,%.5f) Vrms=%.4f <T>=%.5f nu_diff=%.2e\n",
                    nx, ny, r.leaves, r.steps, r.t,
                    r.Nu_top, r.Nu_bot, r.Nu_top_cbf, r.Nu_bot_cbf,
                    r.Vrms, r.Tmean, r.nu_diff)
            flush(stdout)
        end
    end
    if which in ("vankeken", "all")
        println("=== van Keken et al. (1997) Rayleigh-Taylor Cases 1a & 1b ===")
        flush(stdout)
        for (cs, ts) in ((:case1a, 260.0), (:case1b, 120.0))
            r = run_vankeken1997(case=cs, level=5, per_leaf=25, tstop=ts,
                                 dt0=2.0, dtmax=4.0,
                                 tracer_projection=:cell_average)
            @printf("  %-6s L=%d (%d leaves, %d pts, %d steps, t_end=%.1f): t_peak=%.2f Vrms_peak=%.6f entr(t_end)=%.4f\n",
                    String(cs), r.level, r.leaves, r.nparticles, r.steps, r.t_end,
                    r.t_peak, r.vrms_peak, r.entr_end)
            flush(stdout)
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
