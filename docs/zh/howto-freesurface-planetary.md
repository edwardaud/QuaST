<p align="right"><a href="../en/howto-freesurface-planetary.md">English</a> · <a href="../zh/howto-freesurface-planetary.md">中文</a></p>

# 自由表面、轴对称球壳与行星物理指南

- **文档类型：** 操作指南（How-to）
- **适用读者：** 需要模拟真实 ALE 地形演化与冰川均衡调整（GIA）载荷、二维轴对称球壳及局部守恒不连续压力、Katz (2003) 橄榄岩部分熔融、一维地核冷却或两相 Darcy–Stokes 压实流动的研究者。
- **前置条件：** 熟悉[核心工作流操作指南](howto-essentials.md)；所有示例在仓库根目录用 `julia --project=. --threads=4` 执行。
- **阅读后你将获得：** `FreeSurfaceBox`、`FreeSurfaceAnnulus`、`AxisymmetricShell` + `SemDGP`、部分熔融耦合地核冷却以及两相压实求解器的最小可运行模板与预期输出。

---

## 在方盒上启用 ALE 自由表面、FSSA、地表过程与水载荷

将顶壁设为 `:open`（`wall_bc = (:free, :free, :rigid, :open)`），开启隐式 FSSA 稳定化（`fs_top = true`、`fs_theta = 1.0`、`fs_gamma_top > 0`），并叠加加权 Laplace 内部网格光滑、临界坡度非线性坡面扩散（`NonlinearHillslopeProcess`）与水体载荷（`WaterLoadModel`）：

```julia
using QuaST, Printf

qt = Quadtree(2; Lx=1.0, cells_x=4, cells_y=4)
g0 = FreeSurfaceBox(; Lx=1.0, nx=17, top_fun=x -> 0.02 * cospi(x),
                    ale_smoothing=:weighted_laplace, ale_stiff_wall=2.0)
pr = Params(Ra=0.0, eta_law=:expT, deta_T=1.0,
            bc=:free, wall_bc=(:free, :free, :rigid, :open))
ss = make_semstokes(qt, 2; geom=g0)

res = run_semquad_simulation(qt, pr, zeros(ss.su.N); geom=g0, p=2,
                             tstop=Inf, maxsteps=5, dt0=0.1, dtmax=0.1,
                             fs_top=true, fs_theta=1.0, fs_gamma_top=10.0,
                             fs_surface_process=NonlinearHillslopeProcess(0.01, 1.0),
                             fs_load_top=WaterLoadModel(3.0; y_sea=0.0),
                             linear=:direct)
h_init = maximum(abs, g0.top_h)
h_end = maximum(abs, res.geom.top_h)
@printf("h_init=%.6f h_end=%.6f decay_ratio=%.4f\n", h_init, h_end, h_end / h_init)
```

**预期输出：**

```text
h_init=0.020000 h_end=0.010973 decay_ratio=0.5486
```

**常用扩展：**
- 若需水平周期变形自由表面（如周期洋中脊或羽流盒），在 `Quadtree` 与 `FreeSurfaceBox` 上同步指定 `seam = :periodic_x`。
- 需要耦合陆上河流下切与海洋远洋沉积时，替换为 `FluvialPelagicProcess(K_sp=..., y_sea=0.0, S_pelagic=...)`。
- 模拟冰盖消融等时变地表载荷（GIA）时，可向 `fs_load_top` 传入闭包 `(x, t) -> load_traction`。
- `pic_mode = :newton` 已完整支持变形自由表面的 Newton–FSSA 切线耦合。

---

## 在闭合圆环上驱动 ALE 自由表面与调和网格光滑

在 `FreeSurfaceAnnulus` 中，1 号壁为内圆（`R0`），2 号壁为外圆（`R1`）。将外圆设为 `:open`（`wall_bc = (:free, :open, :same, :same)`）并开启调和网格光滑（`ale_smoothing = :laplace`）：

```julia
using QuaST, Printf

qt = Quadtree(1; Lx=2.0 / 16.0, cells_x=2, cells_y=16, seam=:periodic)
for lf in collect(qt.leaves); refine!(qt, lf); end
balance!(qt)

g0 = FreeSurfaceAnnulus(; R0=1.22, R1=2.22, Phi=2.0 * pi, nphi=33,
                        seam=:periodic, top_fun=phi -> 0.01 * cos(2.0 * phi),
                        ale_smoothing=:laplace)
pr = Params(Ra=0.0, eta_law=:expT, deta_T=1.0,
            bc=:free, wall_bc=(:free, :open, :same, :same))
ss = make_semstokes(qt, 2; geom=g0)

res = run_semquad_simulation(qt, pr, zeros(ss.su.N); geom=g0, p=2,
                             tstop=Inf, maxsteps=4, dt0=0.05, dtmax=0.05,
                             fs_top=true, fs_theta=1.0, fs_gamma_top=10.0,
                             linear=:direct)
@printf("ann_h_init=%.6f ann_h_end=%.6f\n",
        maximum(abs, g0.top_h), maximum(abs, res.geom.top_h))
```

**预期输出：**

```text
ann_h_init=0.010000 ann_h_end=0.005483
```

---

## 在二维轴对称球壳上使用局部守恒不连续压力（`SemDGP`）

将精确柱坐标球壳 `AxisymmetricShell`（含 $2\pi r\_c$ 体积权与环向应变 $u\_r / r\_c$ ）与 `pressure = :discontinuous`（`Q_p / P_{-(p-1)}`）结合，使每个非钉扎单元达到机器精度的局部质量守恒：

```julia
using QuaST, Printf

qt = Quadtree(2; Lx=4.0 / 8.0, cells_x=4, cells_y=8)
g = AxisymmetricShell(1.22, 2.22; phi_min=-0.4 * pi, phi_max=0.4 * pi)
pr = Params(Ra=1.0e4, H=0.0, eta_law=:expT, deta_T=1.0, bc=:free)
ss = make_semstokes(qt, 2; geom=g, pressure=:discontinuous)
th0 = [0.02 * sinpi(height(g, x, y)) * cos(2.0 * atan(y, x)) for (x, y) in ss.su.coords]

res = run_semquad_simulation(qt, pr, th0; geom=g, p=2,
                             pressure=:discontinuous, tstop=Inf, maxsteps=5,
                             dt0=1.0e-4, dtmax=1.0e-4, linear=:direct)
lmc = semquad_local_mass_conservation(res.ss, res.ux, res.uz)
@printf("steps=%d Vrms=%.6f unpinned_max_div=%.3e pinned_err=%.3e\n",
        res.steps, res.history[end][5],
        maximum(abs, lmc.leaf_divs[2:end]),
        abs(lmc.leaf_divs[1] - lmc.sum_div))
```

**预期输出：**

```text
steps=5 Vrms=2.834705 unpinned_max_div=7.991e-14 pinned_err=2.555e-14
```

所有非钉扎叶单元的离散质量守恒残差均达 `1e-14` 量级，1 号钉扎单元精确吸收曲壁自由滑移产生的全局 $O(h^3)$ 边界通量 `lmc.sum_div`。`SemDGP` 同样支持无矩阵 `linear = :mg`（默认黏度加权压力对角预条件）与 `pic_mode = :newton`。

---

## 耦合 Katz (2003) 橄榄岩部分熔融与一维地核冷却

启用部分熔融时需绑定 `MantleScales`，并让示踪粒子携带 `"depletion"` 与 `"porosity"` 两个通道（`nfields = 2`）；同时传入 `CoreCoolingModel` 即可按底壁热通量自洽演化核幔边界温度 `res.T_cmb`：

```julia
using QuaST, Printf

sc = MantleScales(D=2.89e6, dT=2500.0, rho0=3300.0, alpha=3.0e-5,
                  cp=1250.0, kappa=1.0e-6, eta0=1.0e21, g=9.81, T_surf=300.0)
mm_melt = KatzMeltingModel(phi_max=0.02, alpha_melt=25.0)
cc = CoreCoolingModel(; C_core=0.3, T_cmb0=1.0)

qt = Quadtree(2; Lx=1.0, cells_x=4, cells_y=4)
sq = make_semquad(qt, 2)
pr = Params(Ra=1.0e4, H=0.0, eta_law=:expT, deta_T=10.0, bc=:free)
th0 = [0.15 * sinpi(y) * cospi(x) for (x, y) in sq.coords]
swarm = init_tracers(sq, (x, y) -> (0.0, 0.0);
                     nfields=2, names=["depletion", "porosity"],
                     per_leaf=9, seed=11)

res = run_semquad_simulation(qt, pr, th0; p=2, tstop=Inf, maxsteps=4,
                             dt0=5.0e-4, dtmax=5.0e-4, linear=:direct,
                             tracers=swarm, melting_model=mm_melt,
                             melting_scales=sc, core_cooling=cc)
@printf("steps=%d T_cmb=%.6f melt_extracted=%.6e\n",
        res.steps, res.T_cmb, res.melt_extracted)
```

**预期输出：**

```text
steps=4 T_cmb=0.968868 melt_extracted=6.874395e-01
```

**配置提示：**
- `CoreCoolingModel` 要求底部热边界为等温（`bot_thermal = :fixed`）；亦可按有量纲地核物性构造：`CoreCoolingModel(sc; R_c=3.48e6, rho_c=10900.0, c_pc=840.0, T_cmb0_K=...)`。
- 设置 `melting_X_H2O > 0` 可自动计入含水固相线下降效应。

---

## 求解两相 Darcy–Stokes 压实流动

在连续压力空间（`pressure = :continuous`， $Q\_p / Q\_{p-1} / Q\_{p-1}$ ）或局部守恒不连续压实压力空间（`pressure = :discontinuous`， $Q\_p / Q\_{p-1}(p\_f) / P\_{-(p-1)}(p\_c)$ ）上调用 `solve_semquad_two_phase_stokes`，以 `linear = :direct`、无矩阵 GMG + 2×2 Schur FGMRES `:mg` 或 `:auto` 求解对称无闭锁三场 $(\mathbf u\_s, p\_f, p\_c)$ McKenzie (1984) / Dannberg–Heister (2016) 压实系统，直接获得固相基质速度、压实压力及岩浆迁移速度 $(\mathbf u\_f)$ ：

```julia
using QuaST, Printf

qt = Quadtree(2; Lx=1.0, cells_x=4, cells_y=4)
ss = make_semstokes(qt, 2)
phi_fn(x, y) = 0.05 * exp(-((x - 0.5)^2 + (y - 0.5)^2) / 0.04)

tp = solve_semquad_two_phase_stokes(ss, qt, (x, y) -> 1.0,
                                    (x, y) -> 0.0, (x, y) -> 10.0 * phi_fn(x, y),
                                    phi_fn; k0=1.0, n_perm=3.0, eta_f=1.0e-2,
                                    eta_s=1.0, rho_f_gy=-5.0, deviatoric=true)
@printf("max_us=%.6e max_pc=%.6e max_uf=%.6e\n",
        maximum(hypot.(tp.ux_s, tp.uz_s)), maximum(abs, tp.p_c),
        maximum(hypot.(tp.ux_f, tp.uz_f)))
```

**预期输出：**

```text
max_us=4.990480e-03 max_pc=1.393578e+00 max_uf=1.914711e-01
```

在孔隙度 $\phi = 0$ 的区域，压实压力自动无闭锁归零（ $p\_c = 0$ ），严格退化为标准不可压 Taylor–Hood Stokes 解。

### 在瞬态驱动器中耦合两相岩浆迁移（`TwoPhaseModel`）

若需在 `run_semquad_simulation` 中同步演化孔隙度 $\phi$ 与平衡总挥发分 $X\_{\mathrm{H\_2O}}$ （采用固相参考系守恒输运并计入熔体热平流），传入 `two_phase = TwoPhaseModel(...)`、`porosity0` 与 `volatile0`：

```julia
using QuaST, Printf

qt = Quadtree(2; Lx=1.0, cells_x=4, cells_y=4)
sq = make_semquad(qt, 2)
pr = Params(Ra=1.0e3, H=0.0, eta_law=:expT, deta_T=1.0, bc=:free, deviatoric=true)
th0 = [0.02 * cospi(x) * sinpi(y) for (x, y) in sq.coords]
phi0 = [0.02 + 0.03 * exp(-((x - 0.5)^2 + (y - 0.4)^2) / 0.04) for (x, y) in sq.coords]
vol0 = [0.002 for _ in sq.coords]
tpm = TwoPhaseModel(; mode=:coupled, k0=1.0, n_perm=3.0, eta_f=1.0, eta_s=1.0,
                    drho_melt=5.0, melt_heat_advection=true, volatile_D=0.05)

res = run_semquad_simulation(qt, pr, th0; p=2, tstop=Inf, maxsteps=4,
                             dt0=5.0e-4, dtmax=5.0e-4, linear=:direct,
                             two_phase=tpm, porosity0=phi0, volatile0=vol0)
M = semquad_mass(res.ss.su)
m0 = sum(M * phi0); m1 = sum(M * res.porosity)
@printf("steps=%d max_phi=%.6f max_uf=%.6e mass_rel=%.2e\n",
        res.steps, maximum(res.porosity), maximum(hypot.(res.ux_f, res.uz_f)),
        abs(m1 - m0) / m0)
```

**预期输出：**

```text
steps=4 max_phi=0.049491 max_uf=5.134764e-01 mass_rel=0.00e+00
```

`mode = :coupled` 与 `mode = :split` 现已均完整支持 `linear = :direct`、零稀疏 `K` 无矩阵 `:mg` 与 `:auto`，支持 `pic_mode = :picard` / `:anderson`、连续或局部守恒不连续压力空间，以及在封闭固相域上直接启用渗透熔体排泄边界 `pf_dirichlet_walls = [:top]`；亦可与 `melting_model = KatzMeltingModel(...)` 及 `melting_scales` 联用，无需示踪粒子即闭合欧拉部分熔融反馈。
