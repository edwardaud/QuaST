# Stage X2 (Campaign V4): Five Modern Community Geodynamics Benchmarks
#
# Standalone driver and library for five standard community benchmarks:
#   1. Hager & O'Connell (1981) / Richards & Hager (1984):
#      2-D Cartesian dynamic topography & geoid response kernels (isoviscous
#      and 30x layered viscosity jump) on horizontally periodic CartesianBox
#      vs exact 4x4 Stokes propagator-matrix oracle.
#   2. Crameri et al. (2012, GJI 189:38-54) Case 2:
#      Rising buoyant plume beneath a 100 km viscous lithosphere using true ALE
#      FreeSurfaceBox + implicit FSSA + Lagrangian tracers (resolution & FSSA
#      ladder).
#   3. Schmeling et al. (2008, PEPI 171:198-223) Case 1:
#      Spontaneous free subduction of a 100 km dense viscous slab with true ALE
#      FreeSurfaceBox (slab tip sinking trajectory, trench subsidence, and
#      harmonic vs arithmetic viscosity averaging).
#   4. Spiegelman, May & Wilson (2016, G3 17:2291-2310) / Kaus (2010):
#      Viscoplastic brick shear-band benchmark (conjugate shear-band dip angle
#      vs Coulomb/Arthur envelope, friction-angle shift, and Rankine/Griffith
#      tensile cutoff in extension).
#   5. van Keken et al. (2008, PEPI 171:187-197) Cases 1a & 2a:
#      Subduction zone thermal structure (T_{11,11}, ||T_slab||, ||T_wedge||)
#      for kinematic Batchelor corner flow (Case 1a) and coupled olivine
#      diffusion-creep wedge flow (Case 2a) on corner-refined 2:1 AMR meshes.
#
# Run from the repository root:
#   julia --project=. --threads=4 examples/benchmark_modern.jl [all|hager|crameri|schmeling|brick|vankeken]

using QuaST
using LinearAlgebra
using SparseArrays
using Printf

# Exact error function erf(x) via QuaST's Gauss-Legendre quadrature (zero deps, ~1e-15).
function _modern_erf(x::Float64)
    x == 0.0 && return 0.0
    s = x < 0.0 ? -1.0 : 1.0
    ax = abs(x)
    ax > 6.5 && return s
    gx, gw = gauss_legendre(24)
    acc = 0.0
    half = 0.5 * ax
    @inbounds for k in eachindex(gx)
        t = half * (gx[k] + 1.0)
        acc += gw[k] * exp(-t * t)
    end
    return s * (2.0 / sqrt(pi)) * half * acc
end

# ---------------------------------------------------------------------------
# 1. Hager & O'Connell (1981) / Richards & Hager (1984) Response Kernels
# ---------------------------------------------------------------------------

# Exact 4x4 propagator matrix exp(A * dy) for 2-D Cartesian Stokes mode k
# with state vector [W, U, S_yy, S_xy] where
#   u_y = W(y) cos(kx), u_x = U(y) sin(kx),
#   sigma_yy = S_yy(y) cos(kx), sigma_xy = S_xy(y) sin(kx).
# Satisfies d/dy(W S_yy + U S_xy) = S_xy^2/eta + 4*eta*k^2*U^2 >= 0.
function _stokes_prop_layer(k::Float64, eta::Float64, dy::Float64)
    A = Float64[
        0.0          -k              0.0   0.0;
        k             0.0            0.0   1.0 / eta;
        0.0           0.0            0.0  -k;
        0.0   4.0 * eta * k * k      k     0.0
    ]
    return exp(A * dy)
end

# Exact propagator-matrix Green's function for a unit delta-sheet downward load
# f_z(x, y) = -delta(y - y0) cos(k x) (positive mass anomaly drho > 0 at height y0)
# in a 2-layer free-slip channel y in [0, 1] with eta = eta_ratio for y <= z_jump
# and eta = 1.0 for y > z_jump.
# Returns (K_top, K_bot, G_geoid) where:
#   K_top = -S_yy(1)  (negative for dense load => surface subsidence h_top < 0),
#   K_bot = +S_yy(0)  (negative for dense load => CMB depression h_bot < 0),
#   G_geoid = exp(-k*(1 - y0)) + K_top + K_bot * exp(-k)
# (normalized to direct uncompensated top geoid = 1 at y0 = 1).
function hager_propagator_delta(k::Float64, y0::Float64;
                                eta_ratio::Float64=1.0, z_jump::Float64=0.5)
    # Propagator from y_a to y_b across piecewise-constant viscosity layers.
    function _prop(ya::Float64, yb::Float64)
        P = Matrix{Float64}(I, 4, 4)
        yb <= ya && return P
        if ya < z_jump && yb > z_jump
            P = _stokes_prop_layer(k, eta_ratio, z_jump - ya)
            P = _stokes_prop_layer(k, 1.0, yb - z_jump) * P
        elseif yb <= z_jump
            P = _stokes_prop_layer(k, eta_ratio, yb - ya)
        else
            P = _stokes_prop_layer(k, 1.0, yb - ya)
        end
        return P
    end
    # Free-slip at y=0: W(0)=0, S_xy(0)=0 => v(0) = [0, U0, Syy0, 0]'.
    # Jump at y=y0 for f_z = -delta(y - y0): dS_yy/dy = -k S_xy - f_z =>
    #   S_yy(y0+) - S_yy(y0-) = +1.0 (downward load increases compressive stress below!).
    # Therefore v(1) = P(0 -> 1) v(0) + P(y0 -> 1) * [0, 0, +1, 0]'.
    P01 = _prop(0.0, 1.0)
    Py1 = _prop(y0, 1.0)
    jump = Py1[:, 3]
    # Free-slip at y=1: W(1) = 0 (row 1), S_xy(1) = 0 (row 4).
    M = Float64[P01[1, 2] P01[1, 3];
                P01[4, 2] P01[4, 3]]
    u_bot = M \ (-Float64[jump[1], jump[4]])
    v0 = Float64[0.0, u_bot[1], u_bot[2], 0.0]
    v1 = P01 * v0 + jump
    # Dynamic topography kernels (in units of surface mass density load Sigma = 1):
    #   h_top * drho_top * g = -sigma_yy(1) => K_top = -v1[3]
    #   h_bot * drho_bot * g = +sigma_yy(0) => K_bot = +v0[3]
    K_top = -v1[3]
    K_bot = v0[3]
    G_geoid = exp(-k * (1.0 - y0)) + K_top + K_bot * exp(-k)
    return (K_top=K_top, K_bot=K_bot, G_geoid=G_geoid)
end

# Integrate the exact propagator kernel against a vertical load profile g(y) on [0, 1]
# with unit integral using high-order composite Gauss-Legendre quadrature.
function hager_propagator_profile(k::Float64, g_y::Function;
                                  eta_ratio::Float64=1.0, z_jump::Float64=0.5,
                                  nseg::Int=16, nq::Int=12)
    gx, gw = gauss_legendre(nq)
    Kt = 0.0; Kb = 0.0; Gg = 0.0; norm_g = 0.0
    # Split intervals cleanly at z_jump so quadrature never straddles the viscosity jump
    cuts = (0.0 < z_jump < 1.0) ? (0.0, z_jump, 1.0) : (0.0, 1.0)
    for ic in 1:(length(cuts) - 1)
        a = cuts[ic]; b = cuts[ic + 1]
        h = (b - a) / nseg
        for s in 1:nseg
            ya = a + (s - 1) * h
            for q in 1:nq
                yq = ya + 0.5 * (gx[q] + 1.0) * h
                wq = 0.5 * h * gw[q]
                gv = g_y(yq)
                norm_g += wq * gv
                r = hager_propagator_delta(k, yq; eta_ratio=eta_ratio, z_jump=z_jump)
                Kt += wq * gv * r.K_top
                Kb += wq * gv * r.K_bot
                Gg += wq * gv * r.G_geoid
            end
        end
    end
    return (K_top=Kt / norm_g, K_bot=Kb / norm_g, G_geoid=Gg / norm_g)
end

"""
    run_hager_oconnell1981(; modes=[1, 2, 4], y0=0.5, sigma=0.05,
                             eta_ratio=1.0, z_jump=0.5, Lx=2.0,
                             cells_x=24, cells_y=12, p=2, linear=:direct)

Validate QuaST dynamic topography (`semquad_cbf_normal_stress`) and geoid
anomalies (`semquad_gravity_geoid`) on a horizontally periodic `CartesianBox`
against the exact 2-D Cartesian Hager & O'Connell (1981) / Richards & Hager
(1984) 4x4 propagator-matrix response kernels, for both isoviscous (`eta_ratio=1`)
and layered (`eta_ratio=30`) viscosity structures.
"""
function run_hager_oconnell1981(; modes::AbstractVector{Int}=[1, 2, 4],
                                y0::Real=0.5, sigma::Real=0.05,
                                eta_ratio::Real=1.0, z_jump::Real=0.5,
                                Lx::Real=2.0, cells_x::Int=24, cells_y::Int=12,
                                p::Int=2, linear::Symbol=:direct)
    (cells_x >= 4 && cells_y >= 4) ||
        throw(ArgumentError("cells_x and cells_y must be >= 4"))
    (0.1 <= y0 <= 0.9) ||
        throw(ArgumentError("y0 must lie in [0.1, 0.9]"))
    (eta_ratio > 0.0 && isfinite(eta_ratio)) ||
        throw(ArgumentError("eta_ratio must be finite and > 0"))

    Lxf = Float64(Lx); y0f = Float64(y0); sigf = Float64(sigma)
    er = Float64(eta_ratio); zj = Float64(z_jump)
    qt = Quadtree(2; Lx=Lxf, cells_x=cells_x, cells_y=cells_y, seam=:periodic_x)
    g = CartesianBox(Lxf; seam=:periodic_x)
    ss = make_semstokes(qt, p; geom=g)
    sq = ss.su
    N = sq.N

    # Normalize vertical Gaussian sheet so int_0^1 g_y(y) dy == 1
    gx_n, gw_n = gauss_legendre(48)
    raw_g(y) = exp(-0.5 * ((y - y0f) / sigf)^2)
    g_int = sum(0.5 * gw_n[k] * raw_g(0.5 * (gx_n[k] + 1.0)) for k in eachindex(gx_n))
    g_y(y) = raw_g(y) / g_int

    eta_fun = (x, y) -> (y <= zj ? er : 1.0)
    z2 = (x, y) -> 0.0

    rows = NamedTuple[]
    max_rel_Kt = 0.0
    max_rel_Kb = 0.0
    max_err_G = 0.0
    for m in modes
        k = 2.0 * pi * m / Lxf
        # Positive mass anomaly drho(x,y) = cos(k*x) * g_y(y) exerts downward body force fz = -drho
        drho_fn = (x, y) -> cos(k * x) * g_y(y)
        fz_fn = (x, y) -> -drho_fn(x, y)

        u, pv, _, _, _ = solve_semquad_stokes_var(
            ss, qt, eta_fun, z2, fz_fn, z2, z2;
            bc=:free, linear=linear)
        ux = u[1:N]; uz = u[(N + 1):(2 * N)]

        cbf_t = semquad_cbf_normal_stress(ss, qt, ux, uz, pv, eta_fun, z2, fz_fn;
                                          wall=:top, remove_mean=true)
        cbf_b = semquad_cbf_normal_stress(ss, qt, ux, uz, pv, eta_fun, z2, fz_fn;
                                          wall=:bottom, remove_mean=true)
        # Dynamic topography with unit drho*g = 1: h_top = -sigma_nn_top, h_bot = +sigma_nn_bot
        h_top = -cbf_t.sigma_nn
        h_bot = +cbf_b.sigma_nn

        # Extract exact Fourier cosine amplitudes via semquad_gravity_geoid (unit G, g, D, drho=1)
        gg = semquad_gravity_geoid(sq, qt, drho_fn;
                                   modes=[m], basis=:auto,
                                   h_top=h_top, h_bot=h_bot,
                                   drho_top=1.0, drho_bot=1.0,
                                   G_grav=1.0 / (2.0 * pi), g=1.0, D=1.0)
        # In semquad_gravity_geoid with G_grav = 1/(2pi), g = 1, D = 1:
        #   U_int = (1/k) * int drho * exp(-k*(1-y)) * (2/Lx) cos(kx) dA
        #   U_top = (1/k) * h_top_m
        #   U_bot = (1/k) * h_bot_m * exp(-k)
        # Multiply by k to obtain the dimensionless kernels (K_top, K_bot, G_geoid)!
        Kt_num = k * real(gg.U_top[1])
        Kb_num = k * real(gg.U_bot[1]) * exp(k)
        G_num = k * real(gg.U_total[1])

        ref = hager_propagator_profile(k, g_y; eta_ratio=er, z_jump=zj)
        rKt = abs(Kt_num - ref.K_top) / max(abs(ref.K_top), 1.0e-12)
        rKb = abs(Kb_num - ref.K_bot) / max(abs(ref.K_bot), 1.0e-12)
        eG = abs(G_num - ref.G_geoid)
        max_rel_Kt = max(max_rel_Kt, rKt)
        max_rel_Kb = max(max_rel_Kb, rKb)
        max_err_G = max(max_err_G, eG)
        push!(rows, (mode=m, k=k, K_top=Kt_num, K_top_ref=ref.K_top, rel_Kt=rKt,
                     K_bot=Kb_num, K_bot_ref=ref.K_bot, rel_Kb=rKb,
                     G_geoid=G_num, G_ref=ref.G_geoid, err_G=eG))
    end
    return (rows=rows, max_rel_Kt=max_rel_Kt, max_rel_Kb=max_rel_Kb,
            max_err_G=max_err_G, eta_ratio=er, z_jump=zj, y0=y0f,
            leaves=length(qt.leaves), N=N)
end

# ---------------------------------------------------------------------------
# 2. Crameri et al. (2012, GJI 189:38-54) Case 2: Rising Plume Free Surface
# ---------------------------------------------------------------------------

"""
    run_crameri2012_case2(; cells_x=28, cells_y=7, refine_top=1,
                            dt_Myr=0.5, tstop_Myr=20.0, fs_theta=1.0,
                            per_leaf=25, linear=:direct)

Run Crameri et al. (2012) Case 2 (2800 km x 700 km box, 100 km viscous
lithosphere `1e23 Pa s`, mantle `1e21 Pa s`, rising buoyant plume `r = 50 km`,
`Delta rho = -100 kg/m^3`, `eta_p = 1e20 Pa s`, no-slip bottom, free-slip sides)
with true ALE `FreeSurfaceBox` and implicit FSSA stabilization.

The default `28 x 7` base mesh aligns element boundaries exactly to the 100 km
lithosphere base (`y = 6/7`), and `refine_top = 1` refines the top 200 km and
plume zone to 50 km cells (25 km Q2 node spacing).  Returns initial CBF dynamic
topography `h_cbf0_m`, peak ALE surface uplift `h_peak_m` (with time
`t_peak_Myr`), final surface uplift `h_end_m`, and time series `(t_Myr, h_max_m)`.
"""
function run_crameri2012_case2(; cells_x::Int=28, cells_y::Int=7,
                               refine_top::Int=1,
                               dt_Myr::Real=0.5, tstop_Myr::Real=20.0,
                               fs_theta::Real=1.0, per_leaf::Int=25,
                               linear::Symbol=:direct)
    (cells_x >= 4 && cells_y >= 2) ||
        throw(ArgumentError("cells_x >= 4 and cells_y >= 2 required"))
    dt_Myr > 0 && tstop_Myr >= dt_Myr ||
        throw(ArgumentError("dt_Myr > 0 and tstop_Myr >= dt_Myr required"))

    D = 700.0e3
    Lx = 4.0                           # 2800 km / 700 km
    rho_m = 3300.0
    drho_p = 100.0                     # rho_m - rho_p = 100 kg/m^3 (buoyant)
    g_acc = 10.0                       # Crameri et al. (2012) Table 1
    eta0 = 1.0e21
    kappa = 1.0e-6
    t0_s = D * D / kappa
    Myr_s = 1.0e6 * 365.25 * 86400.0
    dt_nd = Float64(dt_Myr) * Myr_s / t0_s
    tstop_nd = Float64(tstop_Myr) * Myr_s / t0_s
    nsteps = max(1, round(Int, tstop_nd / dt_nd))

    # Dimensionless restoring coefficient gamma_top = rho_m * g * D^3 / (eta0 * kappa)
    # and plume buoyancy B_plume = -drho_p * g * D^3 / (eta0 * kappa) (with Ra = 1)
    gamma_top = rho_m * g_acc * D^3 / (eta0 * kappa)
    B_plume = -drho_p * g_acc * D^3 / (eta0 * kappa)

    qt = Quadtree(max(2, refine_top + 1); Lx=Lx, cells_x=cells_x, cells_y=cells_y)
    for _ in 1:refine_top
        for lf in collect(qt.leaves)
            hy = QuaST.leaf_hy(qt, lf[1])
            y_hi = (lf[3] + 1) * hy
            if y_hi >= 5.0 / 7.0 - 1.0e-9
                refine!(qt, lf)
            end
        end
        balance!(qt)
    end
    g_fs = FreeSurfaceBox(qt; nx=max(4 * cells_x + 1, 65), spline_bc=:clamped)
    sq0 = make_semquad(qt, 2; geom=g_fs)
    ss0 = make_semstokes(qt, 2; geom=g_fs)

    # Material model: 1 = ambient mantle (eta=1, B=0), 2 = lithosphere (eta=100, B=0),
    # 3 = buoyant plume (eta=0.1, B=B_plume)
    m_mantle = MaterialSpec(; name="mantle", eta_law=:const, eta_const=1.0, B=0.0)
    m_lith = MaterialSpec(; name="lithosphere", eta_law=:const, eta_const=100.0, B=0.0)
    m_plume = MaterialSpec(; name="plume", eta_law=:const, eta_const=0.1, B=B_plume)
    mm = MaterialModel([m_mantle, m_lith, m_plume]; eta_averaging=:geometric)

    # 2 compositional fields on tracers: field 1 = lithosphere (y >= 6/7),
    # field 2 = circular plume centered at (x=2.0, y=4/7), r = 1/14
    y_lith = 6.0 / 7.0
    xc_p = 2.0; yc_p = 4.0 / 7.0; r_p = 1.0 / 14.0
    is_lith(x, y) = y >= y_lith ? 1.0 : 0.0
    is_plume(x, y) = hypot(x - xc_p, y - yc_p) <= r_p ? 1.0 : 0.0
    sw = init_tracers(sq0, (x, y) -> (is_lith(x, y), is_plume(x, y));
                      nfields=2, names=["lith", "plume"],
                      per_leaf=per_leaf, seed=42)

    pr = Params(; Ra=1.0, H=0.0, eta_law=:const, eta_const=1.0,
                Twall_top=0.0, Twall_bot=0.0,
                bc=:free, wall_bc=(:free, :free, :rigid, :open))

    # Instantaneous t = 0 CBF dynamic topography on flat box (free-slip top for CBF)
    c_lith0 = project_tracers_to_semquad(sw, sq0, qt; field=1, method=:cell_average, clamp_bounds=(0.0, 1.0))
    c_plume0 = project_tracers_to_semquad(sw, sq0, qt; field=2, method=:cell_average, clamp_bounds=(0.0, 1.0))
    lvs0 = Set(sq0.leaves)
    eta0_fn = (x, y) -> begin
        w1 = clamp(QuaST._semquad_eval_at(sq0, c_lith0, x, y, lvs0), 0.0, 1.0)
        w2 = clamp(QuaST._semquad_eval_at(sq0, c_plume0, x, y, lvs0), 0.0, 1.0)
        w0 = max(1.0 - w1 - w2, 0.0)
        s = w0 + w1 + w2
        material_mix_eta(mm, Float64[w0 / s, w1 / s, w2 / s], 0.0, y, 0.0, 0.0, 0.0)
    end
    fz0_fn = (x, y) -> -B_plume * clamp(QuaST._semquad_eval_at(sq0, c_plume0, x, y, lvs0), 0.0, 1.0)
    z2 = (x, y) -> 0.0
    u_cbf, p_cbf, _, _, _ = solve_semquad_stokes_var(
        ss0, qt, eta0_fn, z2, fz0_fn, z2, z2;
        bc=:free, wall_bc=(:free, :free, :rigid, :free), linear=linear)
    cbf_t = semquad_cbf_normal_stress(ss0, qt, u_cbf[1:sq0.N], u_cbf[(sq0.N + 1):end],
                                      p_cbf, eta0_fn, z2, fz0_fn;
                                      wall=:top, remove_mean=true)
    h_cbf0_m = maximum(-cbf_t.sigma_nn) / gamma_top * D

    # Transient ALE free-surface evolution with FSSA
    t_hist = Float64[0.0]
    h_hist = Float64[0.0]
    cb = st -> begin
        g_cur = st.sq.geom::FreeSurfaceBox
        push!(t_hist, st.t * t0_s / Myr_s)
        push!(h_hist, maximum(g_cur.top_h) * D)
    end
    res = run_semquad_simulation(deepcopy(qt), pr, zeros(sq0.N);
                                 geom=g_fs, tstop=tstop_nd + 0.1 * dt_nd,
                                 dt0=dt_nd, dtmax=dt_nd, maxsteps=nsteps,
                                 fs_top=true, fs_theta=Float64(fs_theta),
                                 fs_gamma_top=gamma_top,
                                 tracers=sw, material_model=mm,
                                 tracer_projection=:cell_average,
                                 tracer_clamp=(0.0, 1.0),
                                 maxpic=1, linear=linear, callback=cb)
    ipk = argmax(h_hist)
    return (h_cbf0_m=h_cbf0_m, h_peak_m=h_hist[ipk], t_peak_Myr=t_hist[ipk],
            h_end_m=h_hist[end],
            h_min_end_m=minimum(res.geom.top_h) * D,
            t_Myr=t_hist, h_max_m=h_hist,
            leaves=length(qt.leaves), N=sq0.N, steps=res.steps)
end

# ---------------------------------------------------------------------------
# 3. Schmeling et al. (2008, PEPI 171:198-223) Case 1: Free Subduction
# ---------------------------------------------------------------------------

"""
    run_schmeling2008(; cells_x=30, cells_y=7, dt_Myr=1.0, tstop_Myr=15.0,
                        eta_averaging=:harmonic, per_leaf=16, linear=:direct)

Run Schmeling et al. (2008) spontaneous free subduction on a 3000 km x 700 km
true ALE `FreeSurfaceBox` (dense 100 km slab `rho=3300 kg/m^3, eta=1e23 Pa s`
with pre-bent tip to 200 km depth sinking into `rho=3200 kg/m^3, eta=1e21 Pa s`
mantle).

Tracks slab tip depth `z_tip_km(t)`, sinking velocity `v_sink_cm_yr`, and
spontaneous trench depression `h_trench_m < 0`.
"""
function run_schmeling2008(; cells_x::Int=30, cells_y::Int=7,
                           dt_Myr::Real=1.0, tstop_Myr::Real=15.0,
                           eta_averaging::Symbol=:harmonic,
                           per_leaf::Int=16, linear::Symbol=:direct)
    (cells_x >= 6 && cells_y >= 2) ||
        throw(ArgumentError("cells_x >= 6 and cells_y >= 2 required"))
    eta_averaging in (:harmonic, :geometric, :arithmetic) ||
        throw(ArgumentError("eta_averaging must be :harmonic, :geometric, or :arithmetic"))

    D = 700.0e3
    Lx = 3000.0e3 / D                  # 30/7 ~ 4.2857
    rho_m = 3200.0
    drho_s = 100.0                     # dense slab (+100 kg/m^3)
    g_acc = 9.81
    eta0 = 1.0e21
    kappa = 1.0e-6
    t0_s = D * D / kappa
    Myr_s = 1.0e6 * 365.25 * 86400.0
    dt_nd = Float64(dt_Myr) * Myr_s / t0_s
    tstop_nd = Float64(tstop_Myr) * Myr_s / t0_s
    nsteps = max(1, round(Int, tstop_nd / dt_nd))

    gamma_top = rho_m * g_acc * D^3 / (eta0 * kappa)
    B_slab = +drho_s * g_acc * D^3 / (eta0 * kappa)

    qt = Quadtree(2; Lx=Lx, cells_x=cells_x, cells_y=cells_y)
    g_fs = FreeSurfaceBox(qt; nx=max(4 * cells_x + 1, 65), spline_bc=:clamped)
    sq0 = make_semquad(qt, 2; geom=g_fs)

    m_mantle = MaterialSpec(; name="mantle", eta_law=:const, eta_const=1.0, B=0.0)
    m_slab = MaterialSpec(; name="slab", eta_law=:const, eta_const=100.0, B=B_slab)
    mm = MaterialModel([m_mantle, m_slab]; eta_averaging=eta_averaging)

    # Slab geometry: horizontal plate x in [1000, 2000] km, depth [0, 100] km
    # plus pre-bent tip x in [1000, 1100] km, depth [100, 200] km
    x1 = 1000.0e3 / D; x2 = 2000.0e3 / D; xtip = 1100.0e3 / D
    y_plate = 1.0 - 100.0e3 / D
    y_tip0 = 1.0 - 200.0e3 / D
    is_slab(x, y) = ((x1 <= x <= x2 && y >= y_plate) ||
                     (x1 <= x <= xtip && y >= y_tip0 && y <= y_plate)) ? 1.0 : 0.0
    sw = init_tracers(sq0, is_slab; names=["slab"], per_leaf=per_leaf, seed=42)

    # Helper to compute slab tip depth (99th-percentile depth of slab tracers)
    function _slab_tip_km(swarm::TracerSwarm)
        ds = Float64[]
        @inbounds for k in eachindex(swarm.x)
            if swarm.C[1, k] > 0.5
                push!(ds, (1.0 - swarm.y[k]) * D * 1.0e-3)
            end
        end
        isempty(ds) && return NaN
        sort!(ds)
        idx = clamp(round(Int, 0.99 * length(ds)), 1, length(ds))
        return ds[idx]
    end
    z_tip0 = _slab_tip_km(sw)

    pr = Params(; Ra=1.0, H=0.0, eta_law=:const, eta_const=1.0,
                Twall_top=0.0, Twall_bot=0.0,
                bc=:free, wall_bc=(:free, :free, :free, :open))

    res = run_semquad_simulation(deepcopy(qt), pr, zeros(sq0.N);
                                 geom=g_fs, tstop=tstop_nd + 0.1 * dt_nd,
                                 dt0=dt_nd, dtmax=dt_nd, maxsteps=nsteps,
                                 fs_top=true, fs_theta=1.0,
                                 fs_gamma_top=gamma_top,
                                 tracers=sw, material_model=mm,
                                 tracer_projection=:cell_average,
                                 tracer_clamp=(0.0, 1.0),
                                 maxpic=1, linear=linear)
    z_tip_end = _slab_tip_km(res.tracers)
    t_end_Myr = res.t * t0_s / Myr_s
    # Average sinking speed in cm/yr (1 km / Myr = 0.1 cm/yr)
    v_sink_cm_yr = 0.1 * (z_tip_end - z_tip0) / max(t_end_Myr, 1.0e-12)
    h_trench_m = minimum(res.geom.top_h) * D
    h_peak_m = maximum(res.geom.top_h) * D
    return (z_tip0_km=z_tip0, z_tip_end_km=z_tip_end,
            dz_km=z_tip_end - z_tip0, v_sink_cm_yr=v_sink_cm_yr,
            h_trench_m=h_trench_m, h_peak_m=h_peak_m,
            t_Myr=t_end_Myr, eta_averaging=eta_averaging,
            leaves=length(qt.leaves), N=sq0.N, steps=res.steps)
end

# ---------------------------------------------------------------------------
# 4. Spiegelman et al. (2016) / Kaus (2010): Viscoplastic Brick Shear Bands
# ---------------------------------------------------------------------------

"""
    run_spiegelman2016_brick(; cells_x=24, cells_y=6, phi_deg=30.0,
                               cohesion_MPa=40.0, tensile_MPa=Inf,
                               mode=:compression, maxiter=100, tol=1e-4,
                               linear=:direct)

Run the 40 km x 10 km viscoplastic brick shear-band benchmark (Spiegelman,
May & Wilson 2016; Kaus 2010) with Drucker-Prager plasticity (`yield_c`,
`yield_phi`), optional Rankine/Griffith tensile cutoff (`yield_tensile`),
lithostatic gravity (`rho = 2700 kg/m^3`), stress-free top (`:open`), free-slip
bottom, prescribed horizontal compression/extension (`wall_un`), and a central
weak bottom notch that nucleates conjugate shear bands.

Returns `(theta_deg, theta_coulomb_deg, theta_arthur_deg, loc_ratio,
p_min_MPa, p_max_MPa, max_tau_top_MPa, max_tau_all_MPa, iters, converged,
du, stokes_res, leaves, N, mode, phi_deg, tensile_MPa, yield_damper_Pa_s,
solver)`.

Optional Stage R5 controls (all backward compatible with default values):
- `yield_damper_Pa_s = 0.0`: physical Perzyna viscoplastic damper (Pa s,
  e.g. `1.0e21`) regularizing the shear-band width against mesh collapse as
  `h -> 0` (Duretz et al. 2018; Spiegelman et al. 2016).
- `refine_center = 0`: number of 2:1 AMR passes refining the central shear-band
  zone `x in [1, 3], y in [0, 1]`.
- `solver = :picard`: nonlinear solver (`:picard`, `:anderson` Walker–Ni QR
  Type-II acceleration in scaled `(u, p)` space via
  [`solve_semquad_stokes_anderson`](@ref), or `:newton` quadrature-point
  consistent tangent with Fraters et al. 2019 SPD stabilization, continuation,
  and residual backtracking on both `:direct` and matrix-free `:mg`).
- `viscoplastic_blend = :auto`: `:perzyna` uses QuaST's core ASPECT/Perzyna
  [`semquad_visco_plastic_eta`](@ref) (selected by default whenever
  `yield_damper_Pa_s > 0`); `:harmonic` uses Spiegelman, May & Wilson (2016)
  Eq. (5) harmonic blending `1 / (1/eta_bg + 1/eta_pl)` (selected by default
  when `yield_damper_Pa_s == 0`).
"""
function run_spiegelman2016_brick(; cells_x::Int=24, cells_y::Int=6,
                                  phi_deg::Real=30.0, cohesion_MPa::Real=40.0,
                                  tensile_MPa::Real=Inf,
                                  mode::Symbol=:compression,
                                  maxiter::Int=100, tol::Real=1.0e-4,
                                  linear::Symbol=:direct,
                                  yield_damper_Pa_s::Real=0.0,
                                  refine_center::Int=0,
                                  solver::Symbol=:picard,
                                  viscoplastic_blend::Symbol=:auto)
    mode in (:compression, :extension) ||
        throw(ArgumentError("mode must be :compression or :extension, got :$mode"))
    solver in (:picard, :anderson, :newton) ||
        throw(ArgumentError("solver must be :picard, :anderson, or :newton, got :$solver"))
    viscoplastic_blend in (:auto, :perzyna, :harmonic) ||
        throw(ArgumentError("viscoplastic_blend must be :auto, :perzyna, or :harmonic, got :$viscoplastic_blend"))
    use_perzyna = viscoplastic_blend === :perzyna ||
                  (viscoplastic_blend === :auto && Float64(yield_damper_Pa_s) > 0.0)
    (cells_x >= 8 && cells_y >= 2) ||
        throw(ArgumentError("cells_x >= 8 and cells_y >= 2 required"))
    (isfinite(yield_damper_Pa_s) && yield_damper_Pa_s >= 0.0) ||
        throw(ArgumentError("yield_damper_Pa_s must be finite and >= 0"))
    refine_center >= 0 ||
        throw(ArgumentError("refine_center must be >= 0"))

    D = 10.0e3
    Lx = 4.0                           # 40 km / 10 km
    rho_c = 2700.0
    g_acc = 9.81
    eta_ref_SI = 1.0e22                # reference viscosity scale
    kappa = 1.0e-6
    sig0 = eta_ref_SI * kappa / (D * D)    # stress scale [Pa] = 1e8 Pa = 100 MPa

    # Background viscosity 1e24 Pa s (= 100), weak notch & floor 1e20 Pa s (= 0.01)
    eta_bg = 100.0
    eta_min = 0.01
    eta_max = 100.0
    damper_nd = Float64(yield_damper_Pa_s) / eta_ref_SI
    # Prescribed horizontal velocity 2.5e-11 m/s -> background strain rate 1.25e-15 s^-1
    # (Spiegelman, May & Wilson 2016 Table 1; background viscous stress 2.5 GPa >> yield)
    U_nd = 0.25
    # wall_un on CartesianBox is global u_x (+x direction):
    # compression => left wall moves right (+U_nd), right wall moves left (-U_nd).
    un_left = (x, y) -> (mode === :compression ? +U_nd : -U_nd)
    un_right = (x, y) -> (mode === :compression ? -U_nd : +U_nd)

    # Lithostatic gravity body force: f_z = -rho_c * g * D / sig0 = -2.6487 (265 MPa at base)
    fz_lith = -rho_c * g_acc * D / sig0

    c_nd = Float64(cohesion_MPa) * 1.0e6 / sig0
    phi_rad = deg2rad(Float64(phi_deg))
    tens_nd = isfinite(tensile_MPa) ? (Float64(tensile_MPa) * 1.0e6 / sig0) : Inf

    qt = Quadtree(max(2, refine_center + 1); Lx=Lx, cells_x=cells_x, cells_y=cells_y)
    for _ in 1:refine_center
        for lf in collect(qt.leaves)
            hx = QuaST.leaf_hx(qt, lf[1]); hy = QuaST.leaf_hy(qt, lf[1])
            xc = (lf[2] + 0.5) * hx; yc = (lf[3] + 0.5) * hy
            if 1.0 <= xc <= 3.0 && 0.0 <= yc <= 1.0
                refine!(qt, lf)
            end
        end
        balance!(qt)
    end
    ss = make_semstokes(qt, 2)
    sq = ss.su
    N = sq.N
    lvs = Set(sq.leaves)

    # Weak bottom-center notch: x in [1.75, 2.25] (17.5-22.5 km), y in [0, 0.2] (0-2 km)
    in_notch(x, y) = (abs(x - 2.0) <= 0.25 && y <= 0.20)

    pr = Params(; Ra=1.0, eta_law=:const, eta_const=eta_bg,
                eta_min=eta_min, eta_max=eta_max,
                yield_c=c_nd, yield_phi=phi_rad, yield_tensile=tens_nd,
                yield_eps_min=1.0e-5, yield_damper=damper_nd,
                bc=:free, wall_bc=(:free, :free, :free, :open),
                wall_un=(un_left, un_right, nothing, nothing))

    z2 = (x, y) -> 0.0
    fz_fn = (x, y) -> fz_lith

    @inline function _brick_eta_val(xi::Float64, yi::Float64, ed::Float64, pq::Float64)
        in_notch(xi, yi) && return eta_min
        if use_perzyna
            return semquad_visco_plastic_eta(0.0, yi, ed, pq, 0.0, pr)
        end
        tau_y = max(semquad_yield_stress(pq, yi, pr), 1.0e-6)
        eta_pl = tau_y / (2.0 * max(ed, pr.yield_eps_min)) + damper_nd
        return clamp(1.0 / (1.0 / eta_bg + 1.0 / eta_pl), eta_min, eta_max)
    end

    function _brick_target_nodal!(eta_tgt::Vector{Float64},
                                  uv::Vector{Float64}, pvv::Vector{Float64})
        ed_v = semquad_strain_rate_field(sq, uv[1:N], uv[(N + 1):end])
        @inbounds for i in 1:N
            xi, yi = sq.coords[i]
            if in_notch(xi, yi)
                eta_tgt[i] = eta_min
            else
                pq = QuaST._semquad_eval_at(ss.sp, pvv, xi, yi, lvs)
                eta_tgt[i] = _brick_eta_val(xi, yi, ed_v[i], pq)
            end
        end
        return eta_tgt
    end

    use_mg_brick = (linear === :mg) ||
                   (linear === :auto &&
                    semquad_choose_linear(2 * N + ss.sp.N, eta_max / eta_min) === :mg)

    function _brick_stokes_res(eta_fn_eval::Function,
                               uv::Vector{Float64}, pvv::Vector{Float64})
        return QuaST._semquad_stokes_nonlinear_residual(
            ss, qt, eta_fn_eval, z2, fz_fn, z2, z2, uv, pvv;
            bc=pr.bc, wall_bc=pr.wall_bc, wall_un=pr.wall_un,
            deviatoric=true, linear=(use_mg_brick ? :mg : :direct)).res
    end

    eta_nodal = Float64[in_notch(sq.coords[i][1], sq.coords[i][2]) ? eta_min : 1.0
                        for i in 1:N]
    eta_tgt = copy(eta_nodal)
    u = zeros(Float64, 2 * N)
    pv = zeros(Float64, ss.sp.N)
    converged = false
    iters = 0
    du = 1.0
    stokes_res = 1.0
    eta_solve_fn = (x, y) -> eta_bg

    if solver === :anderson
        # Delegate to core Walker & Ni (2011) QR Type-II Anderson solver with
        # fixed pressure scale `ps`, verified final iterate, and zero sparse `K`
        # assemblies on `linear=:mg`.
        make_eta_aa = (uv, pvv) -> begin
            uxv = uv[1:N]; uzv = uv[(N + 1):end]
            (x, y) -> _brick_eta_val(x, y,
                semquad_strain_rate_at(sq, uxv, uzv, x, y, lvs),
                QuaST._semquad_eval_at(ss.sp, pvv, x, y, lvs))
        end
        aa_res = solve_semquad_stokes_anderson(
            ss, qt, make_eta_aa, z2, fz_fn, z2, z2;
            eta0=(x, y) -> in_notch(x, y) ? eta_min : 1.0,
            maxiter=maxiter, tol=tol, m=5, beta=0.5, linear=linear,
            bc=pr.bc, wall_bc=pr.wall_bc, wall_un=pr.wall_un, deviatoric=true)
        u = aa_res.u
        pv = aa_res.pv
        converged = aa_res.converged
        iters = aa_res.iters
        du = aa_res.du
        stokes_res = aa_res.stokes_res
        eta_solve_fn = make_eta_aa(u, pv)
        _brick_target_nodal!(eta_nodal, u, pv)
    elseif solver === :newton
        # Warm-up with 4 damped Picard sweeps, then quadrature-point consistent
        # Newton (K + s * K_geo_spd + K_p) with continuation & Armijo residual
        # backtracking on both `:direct` and matrix-free `:mg`.
        nw = min(4, maxiter)
        for it in 1:nw
            iters = it
            eta_fn = (x, y) -> clamp(QuaST._semquad_eval_at(sq, eta_nodal, x, y, lvs), eta_min, eta_max)
            u_new, pv_new, _, _, _ = solve_semquad_stokes_var(
                ss, qt, eta_fn, z2, fz_fn, z2, z2;
                bc=pr.bc, wall_bc=pr.wall_bc, wall_un=pr.wall_un,
                deviatoric=true, linear=linear)
            du = norm(u_new .- u) / max(norm(u_new), 1.0e-30)
            u = u_new; pv = pv_new
            _brick_target_nodal!(eta_tgt, u, pv)
            @inbounds for i in 1:N
                eta_nodal[i] = exp(0.6 * log(eta_nodal[i]) + 0.4 * log(eta_tgt[i]))
            end
        end
        function _qp_eval_closures(uv::Vector{Float64}, pvv::Vector{Float64})
            uxv = uv[1:N]; uzv = uv[(N + 1):end]
            ef(x, y) = _brick_eta_val(x, y,
                semquad_strain_rate_at(sq, uxv, uzv, x, y, lvs),
                QuaST._semquad_eval_at(ss.sp, pvv, x, y, lvs))
            def(x, y, ed) = begin
                in_notch(x, y) && return 0.0
                pq = QuaST._semquad_eval_at(ss.sp, pvv, x, y, lvs)
                if use_perzyna
                    return semquad_deta_dp_eps(0.0, y, ed, pq, 0.0, pr)
                end
                ed <= pr.yield_eps_min && return 0.0
                tau_y = max(semquad_yield_stress(pq, y, pr), 1.0e-6)
                eta_pl = tau_y / (2.0 * ed) + damper_nd
                eta_raw = 1.0 / (1.0 / eta_bg + 1.0 / eta_pl)
                (eta_raw <= eta_min || eta_raw >= eta_max) && return 0.0
                return -(eta_raw / eta_pl)^2 * (tau_y / (2.0 * ed * ed))
            end
            dpf(x, y, ed, pq) = begin
                in_notch(x, y) && return 0.0
                if use_perzyna
                    return semquad_deta_dp(0.0, y, ed, pq, 0.0, pr)
                end
                tau_y, br = QuaST._semquad_yield_stress_and_branch(pq, y, 0.0, pr)
                (tau_y <= 1.0e-6 || (br !== :dp && br !== :tensile)) && return 0.0
                dtau_dp = br === :tensile ? 1.0 : sin(phi_rad)
                dtau_dp == 0.0 && return 0.0
                ed_eff = max(ed, pr.yield_eps_min)
                eta_pl = tau_y / (2.0 * ed_eff) + damper_nd
                eta_raw = 1.0 / (1.0 / eta_bg + 1.0 / eta_pl)
                (eta_raw <= eta_min || eta_raw >= eta_max) && return 0.0
                return (eta_raw / eta_pl)^2 * (dtau_dp / (2.0 * ed_eff))
            end
            return ef, def, dpf
        end
        ef_cur, def_cur, dpf_cur = _qp_eval_closures(u, pv)
        stokes_res = _brick_stokes_res(ef_cur, u, pv)
        ew_eta = 1.0e-2
        for it in (nw + 1):maxiter
            iters = it
            accepted = false
            best_res = stokes_res
            best_u = u; best_pv = pv
            if use_mg_brick
                sys = solve_semquad_stokes_var(
                    ss, qt, ef_cur, z2, fz_fn, z2, z2;
                    bc=pr.bc, wall_bc=pr.wall_bc, wall_un=pr.wall_un,
                    deviatoric=true, linear=:mg, mg_operator=:matrixfree,
                    assemble_only=:mg)
                nf = size(sys.Cu, 2); nfp = size(sys.Cp, 2)
                Ku_full = zeros(Float64, 2 * N)
                if sys.mfpar !== nothing
                    QuaST._semquad_apply_K_raw_threaded!(Ku_full, sys.mfop, sys.mfetav, u, sys.mfpar)
                else
                    QuaST._semquad_apply_K_raw!(Ku_full, sys.mfop, sys.mfetav, u, sys.mfwork)
                end
                rS = sys.Cu' * (sys.fv .- Ku_full .+ sys.Bm' * pv)
                rC = sys.Cp' * (sys.Bc * u)
                rden = max(norm(sys.fr), norm(sys.gr), 1.0)
                stokes_res = max(norm(rS), norm(rC)) / rden
                if stokes_res < tol
                    converged = true
                    break
                end
                geo_data = semquad_kgeo_data(sys.mfop, u, def_cur;
                                             etav=sys.mfetav, geo_spd_safety=0.90)
                kp_data = QuaST._semquad_kp_data(sys.mfop, ss.sp, u, pv, dpf_cur)
                mg_hier = QuaST.make_semquad_mg(
                    ss, qt, ss.p, pr.bc, true, ef_cur, nothing;
                    wall_bc=pr.wall_bc, smoother=:jacobi,
                    coarse_operator=:rediscretize, operator=:matrixfree,
                    fine_Cu=sys.Cu, fine_free=sys.free,
                    fine_mfop=sys.mfop, fine_mfeta=sys.mfetav,
                    allow_x_gauge=sys.allow_x_gauge,
                    allow_rot_gauge=sys.allow_rot_gauge,
                    allow_y_free=sys.allow_y_free)
                nonsym_tag = QuaST._pressure_nonsym_tag(sys.Bc, sys.Bm, nothing, ss.sp)
                Fp_mg, pscale_mg = QuaST.semquad_mg_pressure_precond(
                    ss, sys.Cu, sys.Cp, sys.Bs, sys.Bt, nothing, ef_cur;
                    key=QuaST._saddle_key(qt, sq.geom, ss.p, pr.bc, nf, nfp;
                                          wall_bc=pr.wall_bc,
                                          nonsym_tag=nonsym_tag,
                                          deviatoric=true),
                    eta_tol=0.25, bfbt_d=:exact,
                    applyK=sys.mfapplyK, etav=sys.mfetav, deviatoric=true)
                applyKp_fn = kp_data.has_kp ?
                    ((out_u, vp) -> QuaST._semquad_apply_Kp_red!(
                        out_u, sys.mfop, sys.Cu, sys.Cp, kp_data, vp; zero_out=true)) :
                    nothing
                rhs_sad = vcat(rS, rC)
                ew_tol = clamp(ew_eta, min(1.0e-6, 0.1 * Float64(tol)), 0.1)
                s_list = (geo_data.has_geo || kp_data.has_kp) ? (1.0, 0.5, 0.25, 0.0) : (0.0,)
                for s in s_list
                    s_val = s
                    applyK_tan = (out_u, vu) -> semquad_apply_Ktan_red!(
                        out_u, sys.mfop, sys.Cu, sys.mfetav, geo_data, vu,
                        sys.mfwork; scale=s_val, par=sys.mfpar)
                    applyKp_s = (kp_data.has_kp && s_val != 0.0) ?
                        ((out_u, vp) -> begin
                            QuaST._semquad_apply_Kp_red!(
                                out_u, sys.mfop, sys.Cu, sys.Cp, kp_data, vp; zero_out=true)
                            s_val != 1.0 && rmul!(out_u, s_val)
                            out_u
                        end) : nothing
                    sol, rel_lin, _, _ = QuaST.semquad_mg_saddle_solve(
                        nothing, sys.Bs, sys.Bt, Fp_mg, pscale_mg, rhs_sad,
                        mg_hier; tol=ew_tol, maxit=150, restart=50,
                        vel_solver=:vcycle, applyK=applyK_tan,
                        precond_applyK=sys.mfapplyK, applyKp=applyKp_s,
                        stagnation=1.2)
                    (!all(isfinite, sol) || rel_lin > max(0.25, 5.0 * ew_tol)) && continue
                    du_f = sys.Cu * sol[1:nf]
                    dp_f = sys.Cp * sol[(nf + 1):(nf + nfp)]
                    alpha = 1.0
                    s_acc = false
                    for _ in 1:8
                        ut = u .+ alpha .* du_f
                        pt = pv .+ alpha .* dp_f
                        eft, _, _ = _qp_eval_closures(ut, pt)
                        rt = _brick_stokes_res(eft, ut, pt)
                        if rt < (1.0 - 1.0e-4 * alpha) * stokes_res
                            s_acc = true
                            if !accepted || rt < best_res
                                best_res = rt; best_u = ut; best_pv = pt
                                ew_eta = clamp(0.9 * (rt / max(stokes_res, 1.0e-30))^2,
                                               min(1.0e-6, 0.1 * Float64(tol)), 0.1)
                                accepted = true
                            end
                            break
                        end
                        alpha *= 0.5
                    end
                    s_acc && (s == 0.0 || alpha >= 0.25 || best_res <= 0.5 * stokes_res) && break
                end
            else
                sys = solve_semquad_stokes_var(
                    ss, qt, ef_cur, z2, fz_fn, z2, z2;
                    bc=pr.bc, wall_bc=pr.wall_bc, wall_un=pr.wall_un,
                    deviatoric=true, linear=:direct, assemble_only=true,
                    geo_u=u, geo_coef=def_cur, geo_spd_safety=0.90,
                    dp_u=u, dp_pfield=pv, dp_coef=dpf_cur)
                nf = size(sys.Cu, 2); nfp = size(sys.Cp, 2)
                rS = sys.Cu' * (sys.fv .- sys.K * u .+ sys.Bm' * pv)
                rC = sys.Cp' * (sys.Bc * u)
                rden = max(norm(sys.fr), norm(sys.gr), 1.0)
                stokes_res = max(norm(rS), norm(rC)) / rden
                if stokes_res < tol
                    converged = true
                    break
                end
                rhs_sad = vcat(rS, rC)
                s_list = (sys.Kgeo !== nothing || sys.Kp_red !== nothing) ? (1.0, 0.5, 0.25, 0.0) : (0.0,)
                for s in s_list
                    Kred_s = (s == 1.0 || sys.Kgeo === nothing) ? sys.Kred :
                             (sys.Cu' * (sys.K + s * sys.Kgeo) * sys.Cu)
                    Kp_s = (sys.Kp_red === nothing || s == 0.0) ? nothing :
                           (s == 1.0 ? sys.Kp_red : (s * sys.Kp_red))
                    sad = QuaST._semquad_step_saddle(Kred_s, sys.Bt, sys.Bs;
                                                     b=rhs_sad, Kp=Kp_s)
                    sol = sad.solve(rhs_sad)
                    all(isfinite, sol) || continue
                    du_f = sys.Cu * sol[1:nf]
                    dp_f = sys.Cp * sol[(nf + 1):(nf + nfp)]
                    alpha = 1.0
                    s_acc = false
                    for _ in 1:8
                        ut = u .+ alpha .* du_f
                        pt = pv .+ alpha .* dp_f
                        eft, _, _ = _qp_eval_closures(ut, pt)
                        rt = _brick_stokes_res(eft, ut, pt)
                        if rt < (1.0 - 1.0e-4 * alpha) * stokes_res
                            s_acc = true
                            if !accepted || rt < best_res
                                best_res = rt; best_u = ut; best_pv = pt
                                accepted = true
                            end
                            break
                        end
                        alpha *= 0.5
                    end
                    s_acc && (s == 0.0 || alpha >= 0.25 || best_res <= 0.5 * stokes_res) && break
                end
            end
            if !accepted
                # Fallback damped Picard step at quadrature-point viscosity
                u_p, pv_p, _, _, _ = solve_semquad_stokes_var(
                    ss, qt, ef_cur, z2, fz_fn, z2, z2;
                    bc=pr.bc, wall_bc=pr.wall_bc, wall_un=pr.wall_un,
                    deviatoric=true, linear=linear)
                best_u = 0.5 .* u .+ 0.5 .* u_p
                best_pv = 0.5 .* pv .+ 0.5 .* pv_p
                eft, _, _ = _qp_eval_closures(best_u, best_pv)
                best_res = _brick_stokes_res(eft, best_u, best_pv)
            end
            du = norm(best_u .- u) / max(norm(best_u), 1.0e-30)
            u = best_u; pv = best_pv
            stokes_res = best_res
            ef_cur, def_cur, dpf_cur = _qp_eval_closures(u, pv)
            if stokes_res < tol
                converged = true
                break
            end
        end
        eta_solve_fn = ef_cur
        _brick_target_nodal!(eta_nodal, u, pv)
    else
        # `:picard` (historical 0.6/0.4 log-damped Picard on nodal viscosity)
        eta_nodal_used = copy(eta_nodal)
        for it in 1:maxiter
            iters = it
            copyto!(eta_nodal_used, eta_nodal)
            eta_fn = (x, y) -> clamp(QuaST._semquad_eval_at(sq, eta_nodal_used, x, y, lvs), eta_min, eta_max)
            u_new, pv_new, _, _, _ = solve_semquad_stokes_var(
                ss, qt, eta_fn, z2, fz_fn, z2, z2;
                bc=pr.bc, wall_bc=pr.wall_bc, wall_un=pr.wall_un,
                deviatoric=true, linear=linear)
            du = norm(u_new .- u) / max(norm(u_new), 1.0e-30)
            u = u_new; pv = pv_new
            _brick_target_nodal!(eta_tgt, u, pv)
            if (du < tol && it > 3) || it == maxiter
                eta_tgt_fn = (x, y) -> clamp(QuaST._semquad_eval_at(sq, eta_tgt, x, y, lvs), eta_min, eta_max)
                stokes_res = _brick_stokes_res(eta_tgt_fn, u, pv)
                if stokes_res < tol && du < tol && it > 3
                    converged = true
                    break
                end
            end
            @inbounds for i in 1:N
                xi, yi = sq.coords[i]
                eta_nodal[i] = in_notch(xi, yi) ? eta_min :
                               exp(0.6 * log(eta_nodal[i]) + 0.4 * log(eta_tgt[i]))
            end
        end
        eta_solve_fn = (x, y) -> clamp(QuaST._semquad_eval_at(sq, eta_nodal_used, x, y, lvs), eta_min, eta_max)
    end

    ed_final = semquad_strain_rate_field(sq, u[1:N], u[(N + 1):end])
    # Compute localization ratio outside notch
    ed_bg_vals = Float64[ed_final[i] for i in 1:N if !in_notch(sq.coords[i][1], sq.coords[i][2])]
    sort!(ed_bg_vals)
    med_ed = ed_bg_vals[max(1, div(length(ed_bg_vals), 2))]
    loc_ratio = maximum(ed_bg_vals) / max(med_ed, 1.0e-30)

    # Measure shear-band dip angle from right-flank ridge of peak strain rate
    # across vertical slices y in [0.25, 0.85] on x in [2.05, 3.90]
    ys_s = collect(range(0.25, 0.85; length=13))
    xs_peak = Float64[]
    ys_peak = Float64[]
    xs_grid = collect(range(2.05, 3.90; length=100))
    for ys in ys_s
        best_e = -1.0; best_x = NaN
        for xs in xs_grid
            ev = QuaST._semquad_eval_at(sq, ed_final, xs, ys, lvs)
            if ev > best_e
                best_e = ev; best_x = xs
            end
        end
        if best_e > 1.5 * med_ed
            push!(xs_peak, best_x)
            push!(ys_peak, ys)
        end
    end
    # Linear regression y = a + m * x -> dip angle theta = atan(m) in degrees
    theta_deg = NaN
    if length(xs_peak) >= 4
        xm = sum(xs_peak) / length(xs_peak)
        ym = sum(ys_peak) / length(ys_peak)
        num = sum((xs_peak[k] - xm) * (ys_peak[k] - ym) for k in eachindex(xs_peak))
        den = sum((xs_peak[k] - xm)^2 for k in eachindex(xs_peak))
        if den > 1.0e-12
            theta_deg = rad2deg(atan(num / den))
        end
    end
    theta_coulomb = mode === :compression ? (45.0 - 0.5 * Float64(phi_deg)) :
                                            (45.0 + 0.5 * Float64(phi_deg))
    theta_arthur = mode === :compression ? (45.0 - 0.25 * Float64(phi_deg)) :
                                           (45.0 + 0.25 * Float64(phi_deg))

    p_min_MPa = minimum(pv) * sig0 * 1.0e-6
    p_max_MPa = maximum(pv) * sig0 * 1.0e-6
    max_tau_top_MPa = 0.0
    max_tau_all_MPa = 0.0
    @inbounds for i in 1:N
        xi, yi = sq.coords[i]
        in_notch(xi, yi) && continue
        tau_MPa = 2.0 * eta_nodal[i] * ed_final[i] * sig0 * 1.0e-6
        max_tau_all_MPa = max(max_tau_all_MPa, tau_MPa)
        yi >= 0.8 && (max_tau_top_MPa = max(max_tau_top_MPa, tau_MPa))
    end
    # Non-tautological Stokes quadrature-point stress & yield overstress using
    # the actual viscosity closure `eta_solve_fn` that assembled the final solve
    # (`V2-P2-06`).
    fd_qp = QuaST.make_fedata(sq.p, ss.q)
    nq_qp = fd_qp.nq
    n_qp = sq.p + 1
    q1_qp = ss.q + 1
    max_tau_qp_top_MPa = 0.0
    max_tau_qp_all_MPa = 0.0
    max_overstress_qp_MPa = 0.0
    max_overstress_qp_top_MPa = 0.0
    @inbounds for lf in sq.leaves
        ids = sq.elem[lf]
        pids = ss.sp.elem[lf]
        hx = QuaST.leaf_hx(sq, lf[1]); hy = QuaST.leaf_hy(sq, lf[1])
        x0 = lf[2] * hx; y0 = lf[3] * hy
        ihx = 2.0 / hx; ihy = 2.0 / hy
        for qy in 1:nq_qp, qx in 1:nq_qp
            xq = x0 + 0.5 * (fd_qp.gl_x[qx] + 1.0) * hx
            yq = y0 + 0.5 * (fd_qp.gl_x[qy] + 1.0) * hy
            in_notch(xq, yq) && continue
            ux_xi = 0.0; ux_et = 0.0; uz_xi = 0.0; uz_et = 0.0
            for j in 1:n_qp
                py = fd_qp.phi_v[j, qy]; dy = fd_qp.dphi_v[j, qy]
                row = (j - 1) * n_qp
                for i in 1:n_qp
                    gid = ids[row + i]
                    px = fd_qp.phi_v[i, qx]; dx = fd_qp.dphi_v[i, qx]
                    uxk = u[gid]; uzk = u[N + gid]
                    ux_xi += uxk * dx * py
                    ux_et += uxk * px * dy
                    uz_xi += uzk * dx * py
                    uz_et += uzk * px * dy
                end
            end
            uxx = ux_xi * ihx; uxy = ux_et * ihy
            uzx = uz_xi * ihx; uzz = uz_et * ihy
            tr3 = (uxx + uzz) * (1.0 / 3.0)
            exx_d = uxx - tr3; ezz_d = uzz - tr3; eph_d = -tr3
            exz = 0.5 * (uxy + uzx)
            ed_q = sqrt(max(0.5 * (exx_d * exx_d + ezz_d * ezz_d +
                                   eph_d * eph_d + 2.0 * exz * exz), 0.0))
            pq = 0.0
            for b in 1:q1_qp
                pb = fd_qp.phi_p[b, qy]
                rowp = (b - 1) * q1_qp
                for a in 1:q1_qp
                    pq += pv[pids[rowp + a]] * (fd_qp.phi_p[a, qx] * pb)
                end
            end
            eta_q = Float64(eta_solve_fn(xq, yq))
            tau_qp = 2.0 * eta_q * ed_q * sig0 * 1.0e-6
            tau_y_qp = max(semquad_yield_stress(pq, yq, pr), 0.0) * sig0 * 1.0e-6
            ov_qp = max(tau_qp - tau_y_qp, 0.0)
            max_tau_qp_all_MPa = max(max_tau_qp_all_MPa, tau_qp)
            max_overstress_qp_MPa = max(max_overstress_qp_MPa, ov_qp)
            if yq >= 0.8
                max_tau_qp_top_MPa = max(max_tau_qp_top_MPa, tau_qp)
                max_overstress_qp_top_MPa = max(max_overstress_qp_top_MPa, ov_qp)
            end
        end
    end
    return (theta_deg=theta_deg, theta_coulomb_deg=theta_coulomb,
            theta_arthur_deg=theta_arthur, loc_ratio=loc_ratio,
            p_min_MPa=p_min_MPa, p_max_MPa=p_max_MPa,
            max_tau_top_MPa=max_tau_top_MPa, max_tau_all_MPa=max_tau_all_MPa,
            max_tau_qp_top_MPa=max_tau_qp_top_MPa,
            max_tau_qp_all_MPa=max_tau_qp_all_MPa,
            max_overstress_qp_MPa=max_overstress_qp_MPa,
            max_overstress_qp_top_MPa=max_overstress_qp_top_MPa,
            iters=iters, converged=converged, du=du, stokes_res=stokes_res,
            leaves=length(qt.leaves), N=N,
            mode=mode, phi_deg=Float64(phi_deg), tensile_MPa=Float64(tensile_MPa),
            yield_damper_Pa_s=Float64(yield_damper_Pa_s), solver=solver)
end

# ---------------------------------------------------------------------------
# 5. van Keken et al. (2008, PEPI 171:187-197): Subduction Thermal Structure
# ---------------------------------------------------------------------------

# Exact Batchelor (1967) isoviscous corner-flow velocity for van Keken (2008)
# in QuaST dimensionless coordinates (x in [0, 1.1], y in [0, 1], depth z = 1 - y).
# Returns dimensionless velocity `(ux, uy)` scaled by `kappa / D` (so slab speed = Pe).
function _vankeken2008_batchelor_vel(x::Float64, y::Float64, Pe::Float64)
    z = 1.0 - y
    z_plate = 50.0 / 600.0
    # Overriding rigid plate: z <= 50 km
    if z <= z_plate && x > z
        return 0.0, 0.0
    end
    # 45-degree subducting slab: z >= x
    if z >= x - 1.0e-12
        vs = Pe / sqrt(2.0)
        return vs, -vs
    end
    # Mantle wedge: z > 50 km and z < x
    xp = x - z_plate
    zp = z - z_plate
    r = hypot(xp, zp)
    r < 1.0e-12 && return 0.0, 0.0
    th = atan(zp, xp)                  # in (0, pi/4)
    ths = 0.25 * pi
    denom = ths * ths - sin(ths)^2
    C = (ths * cos(ths) - sin(ths)) / denom
    D = -(ths * sin(ths)) / denom
    # psi / (r * Pe) = f(th) = C*th*sin(th) + D*(th*cos(th) - sin(th))
    # u_r = Pe * f'(th), u_th = -Pe * f(th)
    s, c = sincos(th)
    f_val = C * th * s + D * (th * c - s)
    df_val = C * (s + th * c) - D * th * s
    ur = Pe * df_val
    uth = -Pe * f_val
    ux = ur * c - uth * s
    uz_down = ur * s + uth * c
    return ux, -uz_down
end

# Solve steady advection-diffusion `(K + C(u)) T = 0` with van Keken (2008)
# Dirichlet BCs on top (`T = 0`), left trench inflow (50 Myr half-space cooling),
# and right plate/inflow (`T = 1300 * z/50km` for z <= 50 km, `T = 1300` where ux < 0).
function _vankeken2008_solve_temp(sq::SemQuad, qt::Quadtree,
                                  ux::Vector{Float64}, uy::Vector{Float64})
    N = sq.N
    T_mantle = 1300.0
    D_m = 600.0e3
    kappa = 3.0 / (3300.0 * 1250.0)    # 7.2727e-7 m^2/s (van Keken 2008 Table 1)
    t_50 = 50.0e6 * 365.25 * 86400.0
    len_hs = 2.0 * sqrt(kappa * t_50)  # half-space cooling thermal length [m]
    z_plate = 50.0 / 600.0
    Lx = sq.Lx

    pr_e = Params(; Ra=1.0, H=0.0, Twall_top=0.0, Twall_bot=0.0)
    _, K, C, _ = assemble_semquad_energy(sq, qt, pr_e, ux, uy;
                                         advection=:galerkin,
                                         rho_heating=false, rho_cp=false,
                                         heating_adiabatic=false,
                                         heating_dissipation=false)
    A = K + C
    cons = semquad_constraints(sq, qt)
    fixed = Dict{Int,Float64}()
    @inbounds for gid in 1:N
        x, y = sq.coords[gid]
        z = 1.0 - y
        if y >= 1.0 - 1.0e-12
            fixed[gid] = 0.0
        elseif x <= 1.0e-12
            fixed[gid] = T_mantle * _modern_erf((z * D_m) / len_hs)
        elseif x >= Lx - 1.0e-12
            if z <= z_plate + 1.0e-12
                fixed[gid] = T_mantle * clamp(z / z_plate, 0.0, 1.0)
            elseif ux[gid] < -1.0e-8
                fixed[gid] = T_mantle
            end
        end
    end
    u0, Cfree, _ = QuaST._affine_constraint(N, cons, fixed)
    Ar = Cfree' * A * Cfree
    br = Cfree' * (-A * u0)
    return u0 + Cfree * (lu(Ar) \ br)
end

# Compute van Keken et al. (2008) Table 2/3 benchmark metrics:
#   T_11_11: temperature [deg C] at (X=60 km, Z=60 km)
#   T_slab:  RMS temperature along 45-deg slab interface (Z = 0:6:210 km, 36 pts)
#   T_wedge: RMS temperature in corner wedge triangle (54 <= X <= 120 km, 54 <= Z <= X, 6 km grid, 78 pts)
function _vankeken2008_metrics(sq::SemQuad, T::Vector{Float64})
    lvs = Set(sq.leaves)
    eval_km(X_km, Z_km) = QuaST._semquad_eval_at(sq, T, X_km / 600.0, 1.0 - Z_km / 600.0, lvs)
    T11 = eval_km(60.0, 60.0)
    s_slab = 0.0; n_slab = 0
    for k in 0:35
        zk = 6.0 * k
        tk = eval_km(zk, zk)
        s_slab += tk * tk
        n_slab += 1
    end
    T_slab = sqrt(s_slab / n_slab)
    s_w = 0.0; n_w = 0
    for ix in 9:20
        xk = 6.0 * ix
        for iz in 9:ix
            zk = 6.0 * iz
            tw = eval_km(xk, zk)
            s_w += tw * tw
            n_w += 1
        end
    end
    T_wedge = sqrt(s_w / n_w)
    return (T11_11=T11, T_slab=T_slab, T_wedge=T_wedge)
end

# Exact body-fitted trapezoid geometry for the van Keken et al. (2008) mantle
# wedge `Omega_wedge = { (x, z) : z in [50 km, 600 km], x in [z, 660 km] }`.
# Eliminates Cartesian staircase locking at the 45-deg slab interface and 50 km
# overriding plate base while exercising QuaST's mapped `AbstractGeometry` Stokes
# solver (`:rigid` + `:open` + `wall_u`).
struct _WedgeTrapezoid <: QuaST.AbstractGeometry
    Lx::Float64
    y_top::Float64
end

QuaST.geometry_name(::_WedgeTrapezoid) = :WedgeTrapezoid
QuaST.geometry_identity(g::_WedgeTrapezoid) = "WedgeTrapezoid(Lx=$(g.Lx),y_top=$(g.y_top))"
QuaST.geometry_stamp(g::_WedgeTrapezoid) = UInt64(hash((UInt8(99), g.Lx, g.y_top)))
@inline function QuaST.logical_map(g::_WedgeTrapezoid, S::Float64, T::Float64)
    y = g.y_top * T
    xl = 1.0 - y
    return (xl + S * (g.Lx - xl), y)
end
@inline function QuaST.element_inverse(g::_WedgeTrapezoid, lay, x::Float64, y::Float64)
    T = y / g.y_top
    xl = 1.0 - y
    S = (x - xl) / (g.Lx - xl)
    return (S, T)
end
@inline function QuaST.element_jacobian(g::_WedgeTrapezoid, lay, lf::NTuple{3,Int},
                                        xi::Float64, eta::Float64)
    S, T = QuaST.global_logical(lay, lf, xi, eta)
    l = lf[1]
    dS = 0.5 / QuaST.leaf_nside_x(lay, l)
    dT = 0.5 / QuaST.leaf_nside_y(lay, l)
    y = g.y_top * T
    a = (g.Lx - (1.0 - y)) * dS
    b = -g.y_top * (1.0 - S) * dT
    c = 0.0
    d = g.y_top * dT
    return ((a, b, c, d), a * d - b * c)
end
QuaST.boundaries(::_WedgeTrapezoid) = (
    QuaST.LogicalBoundary(:xminus, :wall, :left),
    QuaST.LogicalBoundary(:xplus, :wall, :right),
    QuaST.LogicalBoundary(:yminus, :wall, :bottom),
    QuaST.LogicalBoundary(:yplus, :wall, :top))
@inline QuaST.height(::_WedgeTrapezoid, x::Float64, y::Float64) = y

"""
    run_vankeken2008(; case=:case1a, cells_x=11, cells_y=10,
                       refine_corner=4, refine_wedge=6,
                       maxpic=20, tol=1e-3, linear=:direct)

Run the van Keken et al. (2008, PEPI 171:187-197) subduction zone thermal
structure benchmark (`660 km x 600 km`):
- `:case1a`: exact Batchelor (1967) isoviscous corner flow in the wedge + steady
  advection-diffusion energy solve on a corner-refined 2:1 AMR thermal mesh
  (published consensus: `T_{11,11} = 388.2 C`, `||T_slab|| = 503.7 C`,
  `||T_wedge|| = 854.3 C`).
- `:case1a_stokes`: body-fitted mapped `_WedgeTrapezoid` isoviscous Stokes solve
  coupled to the thermal mesh (cross-checks mapped wedge Stokes against
  analytical Batchelor flow).
- `:case2a`: coupled nonlinear olivine diffusion creep in the body-fitted mantle
  wedge (`eta_eff = (1/eta_diff + 1/1e26)^(-1)`, `A_d = 1.32043e9 Pa s`,
  `E = 335 kJ/mol`, published consensus: `T_{11,11} = 580.7 C`,
  `||T_slab|| = 607.1 C`, `||T_wedge|| = 1003.2 C`).
"""
function run_vankeken2008(; case::Symbol=:case1a,
                          cells_x::Int=11, cells_y::Int=10,
                          refine_corner::Int=4, refine_wedge::Int=6,
                          maxpic::Int=20, tol::Real=1.0e-3,
                          linear::Symbol=:direct)
    case in (:case1a, :case1a_stokes, :case2a) ||
        throw(ArgumentError("case must be :case1a, :case1a_stokes, or :case2a, got :$case"))

    D_m = 600.0e3
    Lx = 1.1                           # 660 km / 600 km
    z_plate = 50.0 / 600.0
    y_top = 1.0 - z_plate
    kappa = 3.0 / (3300.0 * 1250.0)    # 7.2727e-7 m^2/s
    v_slab_ms = 0.05 / (365.25 * 86400.0)
    Pe = v_slab_ms * D_m / kappa       # ~1307.13
    vs = Pe / sqrt(2.0)

    qt_T = Quadtree(max(4, refine_corner + 1); Lx=Lx, cells_x=cells_x, cells_y=cells_y)
    for rpass in 1:refine_corner
        rad = rpass == 1 ? 0.35 : (rpass == 2 ? 0.16 : (rpass == 3 ? 0.07 : 0.035))
        for lf in collect(qt_T.leaves)
            hx = QuaST.leaf_hx(qt_T, lf[1]); hy = QuaST.leaf_hy(qt_T, lf[1])
            xc = (lf[2] + 0.5) * hx
            yc = (lf[3] + 0.5) * hy
            zc = 1.0 - yc
            dist_slab = abs(zc - xc) / sqrt(2.0)
            if (xc <= 0.45 && zc <= 0.45 && dist_slab <= rad) ||
               hypot(xc - z_plate, zc - z_plate) <= 0.24 * 0.5^(rpass - 1)
                refine!(qt_T, lf)
            end
        end
        balance!(qt_T)
    end
    sq_T = make_semquad(qt_T, 2)
    N_T = sq_T.N
    lvs_T = Set(sq_T.leaves)

    if case === :case1a
        ux = Vector{Float64}(undef, N_T)
        uy = Vector{Float64}(undef, N_T)
        @inbounds for i in 1:N_T
            ux[i], uy[i] = _vankeken2008_batchelor_vel(sq_T.coords[i][1], sq_T.coords[i][2], Pe)
        end
        T = _vankeken2008_solve_temp(sq_T, qt_T, ux, uy)
        m = _vankeken2008_metrics(sq_T, T)
        return (case=case, T11_11=m.T11_11, T_slab=m.T_slab, T_wedge=m.T_wedge,
                iters=1, leaves=length(qt_T.leaves), wedge_leaves=0, N=N_T)
    end

    # Body-fitted trapezoid wedge Stokes mesh refined into the 50 km corner (S=0, T=1)
    gw = _WedgeTrapezoid(Lx, y_top)
    qt_w = Quadtree(max(4, refine_wedge); Lx=1.0, cells_x=4, cells_y=4)
    for rpass in 1:refine_wedge
        r_cut = 0.70 * 0.5^(rpass - 1)
        for lf in collect(qt_w.leaves)
            S_c, T_c = QuaST.global_logical(qt_w, lf, 0.0, 0.0)
            if (rpass <= 2 && (S_c <= 0.35 / rpass || T_c >= 1.0 - 0.35 / rpass)) ||
               hypot(S_c, 1.0 - T_c) <= r_cut
                refine!(qt_w, lf)
            end
        end
        balance!(qt_w)
    end
    ss_w = make_semstokes(qt_w, 2; geom=gw)
    sq_w = ss_w.su
    Nw = sq_w.N
    lvs_w = Set(sq_w.leaves)
    z2 = (x, y) -> 0.0

    function _wedge_to_full_vel(ux_w::Vector{Float64}, uy_w::Vector{Float64})
        ux = Vector{Float64}(undef, N_T)
        uy = Vector{Float64}(undef, N_T)
        @inbounds for i in 1:N_T
            xi, yi = sq_T.coords[i]
            zi = 1.0 - yi
            if zi <= z_plate + 1.0e-12 && xi > zi + 1.0e-12
                ux[i] = 0.0; uy[i] = 0.0
            elseif zi >= xi - 1.0e-12
                ux[i] = vs; uy[i] = -vs
            else
                ux[i] = QuaST._semquad_eval_at(sq_w, ux_w, xi, yi, lvs_w)
                uy[i] = QuaST._semquad_eval_at(sq_w, uy_w, xi, yi, lvs_w)
            end
        end
        return ux, uy
    end

    # Isoviscous wedge Stokes solve (positive logical tangent on xminus points up-left,
    # so down-dip slab speed is wall_u = -Pe)
    u_iso, _, _, _, _ = solve_semquad_stokes_var(
        ss_w, qt_w, (x, y) -> 1.0, z2, z2, z2, z2;
        bc=:free, wall_bc=(:rigid, :open, :open, :rigid),
        wall_u=((x, y) -> -Pe, nothing, nothing, (x, y) -> 0.0),
        wall_un=(z2, nothing, nothing, z2),
        linear=linear)
    ux, uy = _wedge_to_full_vel(u_iso[1:Nw], u_iso[(Nw + 1):end])
    T = _vankeken2008_solve_temp(sq_T, qt_T, ux, uy)
    iters = 1

    if case === :case2a
        A_d = 1.32043e9                # van Keken (2008) Table 1 [Pa s]
        E_R = 335.0e3 / 8.3145         # E / R [K]
        eta0_ref = 1.0e21
        eta_max_SI = 1.0e26            # van Keken (2008) Eq. (5) cap
        for it in 1:maxpic
            iters = it
            T_cur = copy(T)
            eta_w = (x, y) -> begin
                Tq = clamp(QuaST._semquad_eval_at(sq_T, T_cur, x, y, lvs_T), 0.0, 1400.0)
                TK = Tq + 273.0
                e_diff = A_d * exp(min(E_R / TK, 100.0))
                e_eff = 1.0 / (1.0 / e_diff + 1.0 / eta_max_SI)
                clamp(e_eff / eta0_ref, 1.0e-3, 1.0e5)
            end
            u_w, _, _, _, _ = solve_semquad_stokes_var(
                ss_w, qt_w, eta_w, z2, z2, z2, z2;
                bc=:free, wall_bc=(:rigid, :open, :open, :rigid),
                wall_u=((x, y) -> -Pe, nothing, nothing, (x, y) -> 0.0),
                wall_un=(z2, nothing, nothing, z2),
                linear=linear)
            ux_n, uy_n = _wedge_to_full_vel(u_w[1:Nw], u_w[(Nw + 1):end])
            T_n = _vankeken2008_solve_temp(sq_T, qt_T, ux_n, uy_n)
            dT = norm(T_n .- T) / max(norm(T_n), 1.0)
            T .= 0.5 .* T .+ 0.5 .* T_n
            dT < tol && break
        end
    end
    m = _vankeken2008_metrics(sq_T, T)
    return (case=case, T11_11=m.T11_11, T_slab=m.T_slab, T_wedge=m.T_wedge,
            iters=iters, leaves=length(qt_T.leaves), wedge_leaves=length(qt_w.leaves), N=N_T)
end

# ---------------------------------------------------------------------------
# CLI runner when invoked directly
# ---------------------------------------------------------------------------
function _run_modern_cli(args::Vector{String})
    which = isempty(args) ? "all" : lowercase(args[1])
    if which in ("all", "hager")
        println("=== 1. Hager & O'Connell (1981) / Richards & Hager (1984) Kernels ==="); flush(stdout)
        for er in (1.0, 30.0)
            r = run_hager_oconnell1981(; eta_ratio=er)
            @printf("  eta_ratio=%4.1f (leaves=%d N=%d): max_rel_Kt=%.3e max_rel_Kb=%.3e max_err_G=%.3e\n",
                    er, r.leaves, r.N, r.max_rel_Kt, r.max_rel_Kb, r.max_err_G)
            for row in r.rows
                @printf("    m=%d k=%.3f  Kt=%.5f (ref %.5f)  Kb=%.5f (ref %.5f)  G=%+.5f (ref %+.5f)\n",
                        row.mode, row.k, row.K_top, row.K_top_ref,
                        row.K_bot, row.K_bot_ref, row.G_geoid, row.G_ref)
            end
            flush(stdout)
        end
    end
    if which in ("all", "crameri")
        println("=== 2. Crameri et al. (2012) Case 2: Rising Plume Free-Surface Ladder ==="); flush(stdout)
        for (cx, cy, rt, dtM) in ((28, 7, 0, 0.5), (28, 7, 1, 0.5), (28, 7, 1, 1.0))
            r = run_crameri2012_case2(; cells_x=cx, cells_y=cy, refine_top=rt,
                                      dt_Myr=dtM, tstop_Myr=20.0)
            @printf("  %dx%d rt=%d dt=%.1f Myr (leaves=%d N=%d): h_cbf0=%.1f m  h_peak=%.1f m (t=%.1f Myr)  h_end=%.1f m\n",
                    cx, cy, rt, dtM, r.leaves, r.N, r.h_cbf0_m, r.h_peak_m, r.t_peak_Myr, r.h_end_m)
            flush(stdout)
        end
    end
    if which in ("all", "schmeling")
        println("=== 3. Schmeling et al. (2008) Case 1: Free Subduction ==="); flush(stdout)
        for avg in (:harmonic, :geometric, :arithmetic)
            r = run_schmeling2008(; eta_averaging=avg, dt_Myr=1.0, tstop_Myr=15.0)
            @printf("  avg=%-10s (leaves=%d N=%d): z_tip %.1f -> %.1f km (v=%.2f cm/yr)  h_trench=%.1f m\n",
                    String(avg), r.leaves, r.N, r.z_tip0_km, r.z_tip_end_km,
                    r.v_sink_cm_yr, r.h_trench_m)
            flush(stdout)
        end
    end
    if which in ("all", "brick")
        println("=== 4. Spiegelman et al. (2016) / Kaus (2010): Viscoplastic Brick ==="); flush(stdout)
        for (mode, phi, tens) in ((:compression, 0.0, Inf), (:compression, 30.0, Inf),
                                  (:extension, 0.0, Inf), (:extension, 30.0, Inf),
                                  (:extension, 30.0, 10.0))
            r = run_spiegelman2016_brick(; mode=mode, phi_deg=phi, tensile_MPa=tens)
            @printf("  %-11s phi=%4.1f tens=%5s: theta=%.2f deg (C %.1f / A %.1f) loc=%.2f p_min=%+.1f MPa top_tau=%.1f MPa (it=%d)\n",
                    String(mode), phi, isfinite(tens) ? string(tens) : "Inf",
                    r.theta_deg, r.theta_coulomb_deg, r.theta_arthur_deg,
                    r.loc_ratio, r.p_min_MPa, r.max_tau_top_MPa, r.iters)
            flush(stdout)
        end
    end
    if which in ("all", "vankeken")
        println("=== 5. van Keken et al. (2008): Subduction Thermal Structure ==="); flush(stdout)
        for c in (:case1a, :case1a_stokes, :case2a)
            r = run_vankeken2008(; case=c)
            @printf("  %-13s (leaves=%d wleaves=%d N=%d it=%d): T11,11=%.2f C  T_slab=%.2f C  T_wedge=%.2f C\n",
                    String(c), r.leaves, r.wedge_leaves, r.N, r.iters,
                    r.T11_11, r.T_slab, r.T_wedge)
            flush(stdout)
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    _run_modern_cli(ARGS)
end
