<p align="right"><a href="../en/howto-lithosphere-composition.md">English</a> · <a href="../zh/howto-lithosphere-composition.md">中文</a></p>

# 岩石圈、化学组分与高级流变指南

- **文档类型：** 操作指南（How-to）
- **适用读者：** 开展热–化学地幔储库、洋陆岩石圈演化、Perple_X/BurnMan 相平衡查表、Peierls 低温塑性、黏弹塑性（VEP）返回映射或晶粒尺寸损伤模拟的研究者。
- **前置条件：** 熟悉[核心工作流操作指南](howto-essentials.md)；所有代码在仓库根目录以 `julia --project=. --threads=4` 执行。
- **阅读后你将获得：** 三类化学组分输运、多岩性二维 `ThermoTable` 驱动及高级岩石圈流变耦合的最小可运行模板与预期输出。

---

## 使用 PIC、DG-SEM 或 CG-EV 输运化学组分

QuaST 提供三种互斥的组分输运接口（`tracers`、`dg_fields`、`comp_ev_fields`）。以下脚本在同一高密度高黏底边界层（`comp_B = 0.5`、`deta_C = 5.0`）上依次运行三套方案：

```julia
using QuaST, Printf

qt = Quadtree(3; Lx=1.0, cells_x=2, cells_y=2)
for _ in 1:2, lf in collect(qt.leaves); refine!(qt, lf); end
balance!(qt)
sq = make_semquad(qt, 2)

pr = Params(Ra=1.0e4, eta_law=:expT, deta_T=1.0, bc=:free, comp_B=0.5, deta_C=5.0)
th0 = [0.02 * cospi(x) * sinpi(y) for (x, y) in sq.coords]
ic_c(x, y) = y < 0.3 + 0.05 * cospi(x) ? 1.0 : 0.0

# 1. 拉格朗日 PIC 示踪粒子（RK2 + 多线程）
swarm = init_tracers(sq, ic_c; per_leaf=16, seed=7)
r_pic = run_semquad_simulation(qt, pr, th0; p=2, tstop=Inf, maxsteps=5,
                               dt0=1.0e-4, dtmax=1.0e-4, linear=:direct,
                               tracers=swarm, tracer_scheme=:rk2,
                               tracer_threads=2)

# 2. 欧拉 DG-SEM + Zhang-Shu 保界限制器
dg0 = init_dg_field(sq, ic_c; name="crust", bounds=(0.0, 1.0), project=true)
r_dg = run_semquad_simulation(qt, pr, th0; p=2, tstop=Inf, maxsteps=5,
                              dt0=1.0e-4, dtmax=1.0e-4, linear=:direct,
                              dg_fields=dg0, dg_threads=2)

# 3. 欧拉 CG + 熵黏度稳定化
c0_ev = [ic_c(x, y) for (x, y) in sq.coords]
r_ev = run_semquad_simulation(qt, pr, th0; p=2, tstop=Inf, maxsteps=5,
                              dt0=1.0e-4, dtmax=1.0e-4, linear=:direct,
                              comp_ev_fields=[c0_ev])

mass_rel = abs(dg_mass(r_dg.dg_fields[1], r_dg.ss.su) - dg_mass(dg0, sq)) / dg_mass(dg0, sq)
@printf("PIC_Vrms=%.6f DG_Vrms=%.6f EV_Vrms=%.6f DG_mass_rel=%.2e\n",
        r_pic.history[end][5], r_dg.history[end][5], r_ev.history[end][5], mass_rel)
```

**预期输出：**

```text
PIC_Vrms=1.564127 DG_Vrms=1.257075 EV_Vrms=1.501688 DG_mass_rel=0.00e+00
```

**使用提示：**
- 若需让示踪粒子在 AMR 网格变换间直接携带累积塑性应变（`chi`）与偏应力历史（`txx`/`tyy`/`txy`），初始化时传入 `track_chi = true, track_stress = true`，并在驱动器开启 `tracer_history_weak = true, tracer_history_stress = true`。
- 三类方法的数值扩散与保真度权衡见[数值架构与求解器取舍说明](explanation-architecture-solvers.md#三种化学组分方法的定位)。

---

## 用二维 `ThermoTable` 驱动多岩性浮力与物性

为 `MaterialModel` 中的每个 `MaterialSpec` 绑定二维 `ThermoTable`（实际研究中可用 `load_perplex_table(path)` 或 `load_thermo_table(path; format=:auto|:perplex|:hefesto|:csv)` 从文件读取，本例由解析函数构造），并传入 `MantleScales` 完成 SI 与无量纲换算：

```julia
using QuaST, Printf

sc = MantleScales(D=2.89e6, dT=2500.0, rho0=3300.0, alpha=3.0e-5,
                  cp=1250.0, kappa=1.0e-6, eta0=1.0e21, g=9.81, T_surf=300.0)

tbl_m = thermo_table_from_functions(
    range(250.0, 4500.0, length=25), range(0.0, 1.4e11, length=25);
    rho_fun=(T, P) -> 3300.0 * (1.0 - 3.0e-5 * (T - 1600.0) + 1.0e-11 * P),
    alpha_fun=(T, P) -> 3.0e-5, cp_fun=(T, P) -> 1250.0,
    vp_fun=(T, P) -> 8000.0 + 3.0e-8 * P - 0.5 * (T - 1600.0),
    vs_fun=(T, P) -> 4500.0 + 1.5e-8 * P - 0.35 * (T - 1600.0),
    name="pyrolite")

tbl_c = thermo_table_from_functions(
    range(250.0, 4500.0, length=25), range(0.0, 1.4e11, length=25);
    rho_fun=(T, P) -> 3450.0 * (1.0 - 2.8e-5 * (T - 1600.0) + 1.0e-11 * P),
    alpha_fun=(T, P) -> 2.8e-5, cp_fun=(T, P) -> 1200.0,
    vp_fun=(T, P) -> 8200.0 + 3.0e-8 * P - 0.5 * (T - 1600.0),
    vs_fun=(T, P) -> 4600.0 + 1.5e-8 * P - 0.35 * (T - 1600.0),
    name="basalt")

mm = MaterialModel([
    MaterialSpec(name="mantle", eta_law=:expT, deta_T=10.0, k=1.0, H=0.0, table=tbl_m),
    MaterialSpec(name="crust",  eta_law=:expT, deta_T=10.0, k=0.8, H=2.0, table=tbl_c),
]; eta_averaging=:geometric, scale=sc)

qt = Quadtree(2; Lx=1.0, cells_x=2, cells_y=2)
for _ in 1:2, lf in collect(qt.leaves); refine!(qt, lf); end
balance!(qt)
sq = make_semquad(qt, 2)

pr = Params(Ra=rayleigh_number(sc), eta_law=:expT, deta_T=10.0, bc=:free)
th0 = [0.02 * cospi(x) * sinpi(y) for (x, y) in sq.coords]
dg_c = init_dg_field(sq, (x, y) -> y < 0.25 ? 1.0 : 0.0; name="basalt", project=true)

res = run_semquad_simulation(qt, pr, th0; p=2, tstop=Inf, maxsteps=4,
                             dt0=1.0e-6, dtmax=1.0e-6, linear=:direct,
                             dg_fields=dg_c, material_model=mm)
@printf("Ra_SI=%.3e steps=%d Vrms=%.6e meanT=%.6f\n",
        rayleigh_number(sc), res.steps, res.history[end][5], res.history[end][6])
```

**预期输出：**

```text
Ra_SI=5.861e+07 steps=4 Vrms=5.934511e+05 meanT=0.502699
```

**配置硬约束：**
- 启用 `ThermoTable` 查表驱动时，`MaterialModel` 内**每一种** `MaterialSpec` 都必须提供 `table`，且必须绑定 `scale::MantleScales`。
- 禁止将 `ThermoTable` 浮力与显式 `phases`、`latent_L`、`MaterialSpec.B` 或 `Params.comp_B` 混用（防止重复计算相变与组分浮力）。
- 单岩性场景下如需空间/温变热导率、产热或剪切模量，直接在 `Params` 上传入 `k_fun`、`H_fun` 或 `G_fun` 闭包即可。

---

## 开启 VEP 试应力返回映射、Peierls 蠕变与晶粒演化

下面分别演示两类高级岩石圈流变配置：（1）带精确矩阵指数共转的 VEP 试应力返回映射；（2）扩散 + 位错 + Peierls 指数蠕变耦合古瓦特计（paleowattmeter）晶粒尺寸损伤：

```julia
using QuaST, Printf

qt = Quadtree(2; Lx=1.0, cells_x=2, cells_y=2)
for _ in 1:2, lf in collect(qt.leaves); refine!(qt, lf); end
balance!(qt)
sq = make_semquad(qt, 2)
th0 = [0.05 * cospi(x) * sinpi(y) for (x, y) in sq.coords]

# 1. 黏弹塑性（VEP）试应力返回映射 + 精确共转
pr_vep = Params(Ra=1.0e4, eta_law=:expT, deta_T=100.0, eta_min=1.0e-3,
                eta_max=1.0e2, bc=:free,
                shear_modulus=1.0e3, maxwell_corotation=:exact,
                maxwell_vep=:return_mapping, maxwell_corot_load=true,
                yield_c=2.0, yield_phi=0.0, yield_taumax=5.0)
r_vep = run_semquad_simulation(qt, pr_vep, th0; p=2, tstop=Inf, maxsteps=4,
                               dt0=1.0e-4, dtmax=1.0e-4, linear=:direct,
                               regime_report=false, corotation_guard=false)

# 2. 复合流变 + Peierls 低温蠕变 + 古瓦特计晶粒尺寸演化
pr_pg = Params(Ra=1.0e4, eta_law=:composite, eta_T0=0.5,
               comp_Ad=1.0, comp_Ed=4.0, comp_As=0.5, comp_Es=6.0, comp_n=3.0,
               peierls_A=10.0, peierls_E=8.0, peierls_sigma=5.0,
               peierls_p=0.5, peierls_q=1.0, peierls_n=2.0,
               grain_m=2.0, grain_p=3.0, grain_k=1.0, grain_E=4.0,
               grain_recryst=1.0e-2, grain_d0=1.0, grain_min=0.1, grain_max=10.0,
               eta_min=1.0e-3, eta_max=1.0e3, bc=:free)
r_pg = run_semquad_simulation(qt, pr_pg, th0; p=2, tstop=Inf, maxsteps=4,
                              dt0=1.0e-4, dtmax=1.0e-4, linear=:direct)

@printf("VEP_max_tau=%.6e PG_Vrms=%.6f grain_min=%.6f grain_max=%.6f\n",
        maximum(hypot.(r_vep.txx, r_vep.txy)), r_pg.history[end][5],
        minimum(r_pg.grain_size), maximum(r_pg.grain_size))
```

**预期输出：**

```text
VEP_max_tau=2.235578e+00 PG_Vrms=76.811988 grain_min=0.999437 grain_max=1.000009
```

**说明：**
- 开启 `maxwell_corot_load = true` 可确保上一步弹性记忆载荷与 `maxwell_corotation = :exact` 同步客观旋转。
- 如需叠加塑性应变弱化（`weak_f < 1.0`、`weak_eps_ref > 0.0`），请将其配置在启用 Drucker–Prager 屈服的 `:expT`/`:arrhenius` 参数卡（如上方 `pr_vep`）上，或通过 `MaterialSpec`/`MaterialModel` 组合 `:composite` + 屈服 + 弱化（独立 `Params` 拒绝直接将 `:composite` 与 Drucker–Prager 屈服混用；公式见[控制方程参考](reference-equations.md#流变学塑性屈服黏弹塑性与晶粒损伤)）。开启 `weak_ev > 0` 可用熵黏度稳定尖锐弱化带。

---

## 启用拉伸屈服截断、欧拉应力对流与 VEP 耗散分解

通过 `yield_tensile` 限制浅表非物理拉应力，用 `maxwell_advection = :cn`（配可选熵黏度 `maxwell_ev`）在欧拉网格上输运 Maxwell 应力，并用 `semquad_vep_energy_partition` 核对不可逆耗散与可逆弹性储能速率的精确分解：

```julia
using QuaST, Printf

qt = Quadtree(2; Lx=1.0, cells_x=4, cells_y=4)
sq = make_semquad(qt, 2)
pr = Params(Ra=1.0e4, eta_law=:expT, deta_T=100.0, eta_min=1.0e-3,
            eta_max=1.0e2, bc=:free,
            shear_modulus=1.0e3, maxwell_corotation=:exact,
            maxwell_vep=:return_mapping, maxwell_corot_load=true,
            yield_c=2.0, yield_phi=0.5, yield_tensile=1.0, yield_taumax=5.0,
            Di=0.2, heating_dissipation=true)
th0 = [0.05 * cospi(x) * sinpi(y) for (x, y) in sq.coords]

res = run_semquad_simulation(qt, pr, th0; p=2, tstop=Inf, maxsteps=4,
                             dt0=1.0e-4, dtmax=1.0e-4, linear=:direct,
                             maxwell_advection=:cn, maxwell_ev=0.25,
                             regime_report=false, corotation_guard=false)
eta_v(x, y) = eta_at(Tbar(y, pr.H) + semquad_eval(res.ss.su, res.theta, x, y), y, pr)[1]
part = semquad_vep_energy_partition(res.ss.su, res.qt, pr, res.ux, res.uz,
                                    res.txx, res.tyy, res.txy, eta_v,
                                    pr.shear_modulus, 1.0e-4; tau_y_fun=5.0)
@printf("steps=%d Phi_irr=%.6e dW_el=%.6e balance=%.2e\n",
        res.steps, part.Phi_irr, part.dW_el, part.balance)
```

**预期输出：**

```text
steps=4 Phi_irr=2.306020e+06 dW_el=2.431264e+02 balance=0.00e+00
```

在 `heating_dissipation = true` 且黏弹性开启时，能量方程严格按不可逆耗散 `Phi_irr = Phi_visc + Phi_pl` 生热，不将可逆弹性功率 `dW_el` 误计为热源。
