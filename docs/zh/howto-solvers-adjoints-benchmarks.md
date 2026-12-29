<p align="right"><a href="../en/howto-solvers-adjoints-benchmarks.md">English</a> · <a href="../zh/howto-solvers-adjoints-benchmarks.md">中文</a></p>

# 求解器加速、伴随反演、地球物理诊断与基准对比指南

- **文档类型：** 操作指南（How-to）
- **适用读者：** 希望使用无矩阵 Newton–MG 加速强非线性算例、计算离散伴随灵敏度梯度、提取地球物理可观测量，或复现 ASPECT 与外部文献基准对比的使用者。
- **前置条件：** 熟悉[核心工作流操作指南](howto-essentials.md)；所有代码均在仓库根目录以 `julia --project=. --threads=4` 运行。
- **阅读后你将获得：** Newton–MG、稳态/瞬态伴随梯度、动力地形/大地水准面/板块性/地震波速诊断以及跨软件对比的最小可运行模板与预期输出。

---

## 使用无矩阵 Newton–MG 加速强非线性耦合求解

将非线性模式切至 `pic_mode = :newton`，搭配多线程无矩阵几何多重网格（`linear = :mg`、`mg_threads = 4`），并通过 `pic_diag = true` 检查每步迭代次数：

```julia
using QuaST, Printf

qt = Quadtree(3; Lx=1.0, cells_x=2, cells_y=2)
for _ in 1:2, lf in collect(qt.leaves); refine!(qt, lf); end
balance!(qt)
sq = make_semquad(qt, 2)

pr = Params(Ra=1.0e4, eta_law=:expT, deta_T=100.0, bc=:free)
th0 = [0.05 * cospi(x) * sinpi(y) for (x, y) in sq.coords]

res = run_semquad_simulation(qt, pr, th0; p=2, tstop=Inf, maxsteps=4,
                             dt0=1.0e-3, dtmax=1.0e-3,
                             pic_mode=:newton, pic_tol=1.0e-8,
                             linear=:mg, mg_threads=4, pic_diag=true)
iters = [d.iters for d in current_context().pic_diag[]]
@printf("steps=%d newton_iters=%s Nu_top=%.6f Vrms=%.6f\n",
        res.steps, string(iters), res.history[end][3], res.history[end][5])
```

**预期输出：**

```text
steps=4 newton_iters=[1, 1, 5, 5] Nu_top=4.887661 Vrms=327.185267
```

**调优参数：**
- 常用控制项包括 `newton_maxit`（默认 `15`）、`newton_krylov`（`80`）、`newton_ls`（`8`）和 `newton_geo_safety`（`0.0`，强位错/屈服线搜索停滞时可略微调大、取小正值）。
- `pic_mode = :newton` 已完整支持 `PolarAnnulus`、`AxisymmetricShell`、逐壁面 `:open`/`:rigid` 边界、TALA/ALA 可压缩项、`SemDGP` 及 ALE 自由表面（Newton–FSSA）。
- 关于 Picard、Newton–MG 与直接法的适用边界见[数值架构与求解器取舍说明](explanation-architecture-solvers.md#线性与非线性求解器的权衡)。

### 在 `1e6` 尖锐黏度跳变上启用重叠 Vanka 块光滑子

当强黏度夹杂（`10^6`）或大变形 ALE 网格导致默认对角 Jacobi 光滑子停滞时，在 `run_semquad_simulation`、`solve_semquad_stokes_var` 或 `QuaST.make_semquad_mg` 中指定 `mg_smoother = :vanka`（曲边映射几何上 `mg_smoother = :auto` 已会在 `p >= 4` 或反差 `>= 1e3` 时自动切换 `:vanka`）：

```julia
using QuaST, Printf

qt = Quadtree(2; Lx=1.0, cells_x=4, cells_y=4)
for lf in collect(qt.leaves); refine!(qt, lf); end
balance!(qt)
ss = make_semstokes(qt, 2)
N = ss.su.N

eta_sink(x, y) = (hypot(x - 0.5, y - 0.5) < 0.2) ? 1.0e6 : 1.0
fz_sink(x, y)  = (hypot(x - 0.5, y - 0.5) < 0.2) ? -10.0 : 0.0
z0(x, y) = 0.0

u, pv = solve_semquad_stokes_var(ss, qt, eta_sink, z0, fz_sink, z0, z0;
                                 bc=:free, linear=:mg, mg_smoother=:vanka,
                                 mg_tol=1.0e-9, mg_threads=4)
@printf("vanka_iters=%d vanka_res=%.2e max_u=%.6e\n",
        LAST_SEMSTOKES_SCHUR_ITERS[], LAST_SEMSTOKES_RESIDUAL[],
        maximum(hypot.(u[1:N], u[N+1:2N])))
```

**预期输出：**

```text
vanka_iters=57 vanka_res=1.25e-10 max_u=3.608436e-02
```

如需在 `SemQuad` 或 `SemDGP` 空间上单独构造耦合 `(u_K, p_K)` 鞍点块光滑子，调用 `make_semquad_vanka` 与 `semquad_vanka_smooth!`。

---

## 求解离散伴随方程并提取参数灵敏度梯度

先用 `pic_mode = :newton` 得到收敛前向状态，再将目标泛函 $\Phi(\mathbf u, p, \theta)$ 的偏导传入 `solve_semquad_adjoint_steady`，最后调用 `semquad_sensitivity_gradient` 一次获得精确离散梯度（支持 `:Ra`、`:H`、`:Twall_bot` 与全节点黏度场 `:eta_field`）：

```julia
using QuaST, Printf

qt = Quadtree(2; Lx=1.0, cells_x=4, cells_y=4)
ss = make_semstokes(qt, 2)
sq = ss.su
pr = Params(Ra=1.0e3, H=0.0, eta_law=:expT, deta_T=10.0, bc=:free)
th0 = [0.05 * cospi(x) * sinpi(y) for (x, y) in sq.coords]

fwd = run_semquad_simulation(qt, pr, th0; p=2, tstop=Inf, maxsteps=1,
                             dt0=1.0e-3, dtmax=1.0e-3, pic_mode=:newton,
                             pic_tol=1.0e-12, linear=:direct)

N = sq.N
make_eta(th, ufull, pfull=nothing) = begin
    eta_f = (x, y) -> eta_at(Tbar(y, pr.H) + semquad_eval(sq, th, x, y), y, pr)[1]
    dT_f  = (x, y) -> deta_dT_at(Tbar(y, pr.H) + semquad_eval(sq, th, x, y), y, pr)
    (eta_f, dT_f, nothing)
end

# 目标泛函：Phi = sum(theta.^2)，故 dPhi/dtheta = 2 * theta
dPhi_du = zeros(2 * N)
dPhi_dp = zeros(ss.sp.N)
dPhi_dtheta = 2.0 .* fwd.theta

adj = solve_semquad_adjoint_steady(ss, qt, pr, fwd.theta, fwd.ux, fwd.uz,
                                   fwd.pv, make_eta, dPhi_du, dPhi_dp,
                                   dPhi_dtheta; dt=1.0e-3, theta_n=th0,
                                   theta_nm1=th0, firststep=true)

st_nt = (theta=fwd.theta, ux=fwd.ux, uz=fwd.uz, pv=fwd.pv,
         dt=1.0e-3, dt_prev=1.0e-3, firststep=true, theta_n=th0, theta_nm1=th0)
g_Ra = semquad_sensitivity_gradient(ss, qt, pr, st_nt, adj, make_eta, :Ra)
@printf("adj_rel=%.2e dPhi_dRa=%.6e\n", adj.rel, g_Ra)
```

**预期输出：**

```text
adj_rel=3.19e-12 dPhi_dRa=7.893940e-06
```

**扩展至多步瞬态伴随与反演：**
- 将前向轨迹列表传入 `solve_semquad_adjoint_transient` 可做全时程存储瞬态伴随；针对长时程与内存受限问题，改用 Griewank & Walther (2000) Revolve 二项检查点伴随（`solve_semquad_adjoint_revolve`）并搭配 Sobolev 预条件 L-BFGS（`invert_semquad_initial_condition`、`invert_semquad_parameters`）：

```julia
using QuaST, Printf

qt = Quadtree(2; Lx=1.0, cells_x=4, cells_y=4)
ss = make_semstokes(qt, 2)
sq = ss.su
pr = Params(Ra=5.0e2, H=0.0, eta_law=:expT, deta_T=5.0, bc=:free)
dts = fill(2.0e-3, 4)

make_eta(th, ufull, pfull=nothing) = begin
    ef = (x, y) -> eta_at(Tbar(y, pr.H) + semquad_eval(sq, th, x, y), y, pr)[1]
    dT = (x, y) -> deta_dT_at(Tbar(y, pr.H) + semquad_eval(sq, th, x, y), y, pr)
    (ef, dT, nothing)
end

th_true = [0.05 * cospi(x) * sinpi(y) for (x, y) in sq.coords]
fwd = solve_semquad_adjoint_revolve(
    ss, qt, pr, th_true, dts, make_eta,
    (n, st) -> (zeros(2 * sq.N), zeros(ss.sp.N),
                n == 4 ? 2.0 .* st.theta : zeros(sq.N));
    snaps=2, sens_params=[:Ra])
th_obs = fwd.final_state.theta

inv = invert_semquad_initial_condition(ss, qt, pr, th_obs, dts, make_eta;
                                       theta_init=0.5 .* th_true,
                                       reg_h1=1.0e-5, snaps=2, maxiter=5)
@printf("revolve_slots=%d recomp=%d dPhi_dRa=%.6e inv_iters=%d misfit=%.3e\n",
        fwd.schedule_stats.max_slots_used, fwd.schedule_stats.recomputations,
        fwd.sens[:Ra], inv.iters, inv.misfit)
```

**预期输出：**

```text
revolve_slots=2 recomp=3 dPhi_dRa=4.635515e-05 inv_iters=4 misfit=2.529e-11
```

若反演标量控制参数（`:Ra`、`:H`、`:Twall_bot`），需传入逐时间步目标回调 `target_fn(n, st)`（返回 `(phi_n, dPhi_du, dPhi_dp, dPhi_dtheta)`）及关键字参数 `make_eta_for_pr`（对温敏黏度反演 `:H` 时必填）：

```julia
pr_guess = Params(Ra=4.0e2, H=0.0, eta_law=:expT, deta_T=5.0, bc=:free)
target_fn(n, st) = n == length(dts) ?
    (0.5 * sum(abs2, st.theta .- th_obs), zeros(2 * sq.N), zeros(ss.sp.N), st.theta .- th_obs) :
    (0.0, zeros(2 * sq.N), zeros(ss.sp.N), zeros(sq.N))
inv_p = invert_semquad_parameters(ss, qt, pr_guess, th_true, dts, make_eta,
                                  target_fn, [:Ra];
                                  make_eta_for_pr=pr_loc -> make_eta,
                                  snaps=2, maxiter=6, gtol=1.0e-10)
```

在 `solve_semquad_adjoint_steady`、`solve_semquad_adjoint_transient`、`solve_semquad_adjoint_revolve`、`invert_semquad_initial_condition` 或 `invert_semquad_parameters` 中传入 `linear = :mg`（或 `linear = :auto`），即可全程无矩阵运行速度块伴随求解与反演（零稀疏 `K` 组装，兼容 `:vanka` 光滑子、非对称 `K + Kgeo'` 内层 `:gmres` 及行 2 `Kp'` 转置）。伴随入口同样支持 `advection = :skew | :conservative`、`H_half_life`、时变 `(x, y, t)` 闭包（`t_eval` / `t0`）、隐式潜热（`latent_scheme = :implicit`）、熵黏度（`ev > 0`）、四块应变弱化（`weak_active(pr)`）、Maxwell `:split` 与 VEP `:return_mapping`（含不可逆耗散与 `SemDGP`）、冻结场组分/晶粒（需显式返回 `deta_T_fun`）与 `make_buoy_for_pr`。动网格 ALE 与 `weak_ev > 0` 仍由 `_validate_adjoint_physics` 显式拒绝，详见[配置参数参考](reference-config.md#参数校验与显式拒绝清单)。

---

## 提取动力地形、重力/大地水准面、板块性与地震波速

配合 `MantleScales` 与 `ThermoTable`，直接将任意无量纲状态换算为国际单位制的地球物理可观测量：

```julia
using QuaST, Printf

sc = MantleScales(D=2.89e6, dT=2500.0, rho0=3300.0, alpha=3.0e-5,
                  cp=1250.0, kappa=1.0e-6, eta0=1.0e21, g=9.81, T_surf=300.0)
qt = Quadtree(2; Lx=1.0, cells_x=2, cells_y=2)
for _ in 1:2, lf in collect(qt.leaves); refine!(qt, lf); end
balance!(qt)
pr = Params(Ra=1.0e4, H=0.0, eta_law=:expT, deta_T=10.0, bc=:free)
ss = make_semstokes(qt, 2)
th0 = [0.05 * cospi(x) * sinpi(y) for (x, y) in ss.su.coords]

res = run_semquad_simulation(qt, pr, th0; p=2, tstop=Inf, maxsteps=5,
                             dt0=1.0e-4, dtmax=1.0e-4, linear=:direct)

eta_f = (x, y) -> eta_at(Tbar(y, pr.H) + semquad_eval(res.ss.su, res.theta, x, y), y, pr)[1]

# 1. Zhong (1993) 一致边界通量法动力地形 [m]
topo = semquad_dynamic_topography(res.ss, res.qt, pr, res.theta,
                                  res.ux, res.uz, res.pv, eta_f;
                                  wall=:top, scale=sc)

# 2. 二维谱空间重力与大地水准面异常 [m]
drho = [-sc.rho0 * sc.alpha * sc.dT * res.theta[i] for i in 1:res.ss.su.N]
gg = semquad_gravity_geoid(res.ss.su, res.qt, drho;
                           modes=1:4, h_top=topo, drho_top=sc.rho0, D=sc.D)

# 3. Tackley (2000) 地表板块性诊断
pl = semquad_plate_diagnostics(res.ss.su, res.qt, res.ux, res.uz; wall=:top)

# 4. 地震波速与横向波速异常（% dVp、% dVs）
tbl = thermo_table_from_functions(
    range(250.0, 4500.0, length=25), range(0.0, 1.4e11, length=25);
    rho_fun=(T, P) -> 3300.0, alpha_fun=(T, P) -> 3.0e-5, cp_fun=(T, P) -> 1250.0,
    vp_fun=(T, P) -> 8000.0 - 0.5 * (T - 1600.0),
    vs_fun=(T, P) -> 4500.0 - 0.35 * (T - 1600.0), name="demo")
seis = semquad_seismic_velocities(res.ss.su, pr, res.theta, tbl, sc;
                                  pv=res.pv, sp=res.ss.sp)

geoid_rms = sqrt(sum(abs2, gg.geoid) / length(gg.geoid))
@printf("topo_rms_m=%.2f geoid_rms_m=%.4f plateness80=%.4f dvs_max_pct=%.3f\n",
        topo.h_rms, geoid_rms, pl.plateness_80, maximum(abs, seis.dvs_pct))
```

**预期输出：**

```text
topo_rms_m=0.68 geoid_rms_m=224.6718 plateness80=0.2610 dvs_max_pct=1.926
```

- 在 `PolarAnnulus` 或 `FreeSurfaceAnnulus` 上，`semquad_gravity_geoid` 自动切换为柱谐波基（`basis = :cylindrical`）。
- 多岩性模型可直接传入 `MaterialModel` 计算混合地震波速：`semquad_seismic_velocities(sq, pr, theta, material_model, comp_fields; pv=..., sp=...)`。

---

## 运行外部文献基准与 ASPECT 同状态比对

### 外部发表文献基准（`King 2010`、`Davies 2.3`、`van Keken 1997`）

在命令行按模块或全量运行：

```bash
julia --project=. --threads=4 examples/benchmark_external.jl king
julia --project=. --threads=4 examples/benchmark_external.jl davies
julia --project=. --threads=4 examples/benchmark_external.jl vankeken
```

**预期核对值：** `king` 输出 `ala Di=0.25 ... Nu_cbf=(4.41488,4.41422) ... Vrms=39.9572`；`davies` 输出 `16x192 ... Nu_cbf=(5.11494,5.10788) Vrms=79.3139`；`vankeken` 输出 `case1a L=5 ... t_peak=218.75 Vrms_peak=0.003122`。完整表格见[内置示例与基准脚本参考](examples.md#外部文献基准套件examplesbenchmark_externaljl)及[验证证据与适用范围](validation.md#外部发表文献基准king-2010davies-23van-keken-1997)。

### 现代社区地球动力学基准（`Hager 1981`、`Crameri 2012`、`Schmeling 2008`、`Spiegelman 2016`、`van Keken 2008`）

按单项或全量运行五套现代基准（4 线程全套约 230 秒）：

```bash
julia --project=. --threads=4 examples/benchmark_modern.jl hager
julia --project=. --threads=4 examples/benchmark_modern.jl crameri
julia --project=. --threads=4 examples/benchmark_modern.jl all
```

**预期核对值：** `hager` 复现 30 倍分层大地水准面长波正异常变号（`G(m=1) = +0.12586`，`max_err_G = 1.13e-4`）；`crameri` 在 `dt = 0.5 Myr` 下顶托峰值 `h_peak = 615.3 m`；`vankeken` Case 2a 地幔楔范数 `||T_wedge|| = 1003.23 C`。完整表格见[内置示例与基准脚本参考](examples.md#现代地球动力学社区基准套件examplesbenchmark_modernjl)及[验证证据与适用范围](validation.md#现代地球动力学社区基准hager-1981crameri-2012schmeling-2008spiegelman-2016van-keken-2008)。

### 校验流变映射并导入 ASPECT 状态

与 ASPECT 2.5.0-pre 执行同场壁面通量与算子核对：

```bash
# 1. 核对 :composite 流变与 ASPECT 扩散-位错模型的量纲映射（约 3 秒）
julia --project=. examples/validate_aspect_mapping.jl

# 2. 将提取的 ASPECT Q2 HDF5 状态转为 QuaST HDF5 检查点
julia --project=. examples/import_aspect_state.jl --state <asp_state.h5> --template <template_ckpt.h5> --out <out_ckpt.h5>
julia --project=. examples/import_annulus_aspect_state.jl --state <asp_ann_state.h5> --template <template_ckpt.h5> --out <out_ckpt.h5>
```

**第 1 步预期输出：**

```text
180 points: worst relative difference = 3.523e-06 at (T=0.10, edot=1.0e-04, z=0.00)
```

第 2 步生成的检查点可直接传给 `run_semquad_simulation(...; restart_from=<out_ckpt.h5>)`；在 ASPECT 真实方盒状态（`t_nd = 9.586e-4`）上，`Nu_top` 误差为 `0.000%`、`Nu_bot` 为 `+0.003%`。各脚本顶部注释注明了由 `aspect_runs/realistic/extract_aspect_state.py` 与 `aspect_runs/davies_et_al/extract_annulus_state.py` 生成的 HDF5 字段格式。
