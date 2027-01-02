<p align="right"><a href="../en/reference-config.md">English</a> · <a href="../zh/reference-config.md">中文</a></p>

# 配置参数、文件格式与输出参考

- **文档类型：** 参考手册（Reference）
- **适用读者：** 需要精确查询 `Params` 字段、`run_semquad_simulation` 关键字、边界约定、TOML/HDF5 格式规范、输出列及 `CASE_*` 环境变量的使用者。
- **前置条件：** 了解 Julia 关键字参数基本语法。
- **阅读后你将获得：** QuaST 0.2.0 所有配置入口、参数校验拒绝清单与输出数据结构的速查字典。

---

## `Params` 参数卡字段

所有字段均通过关键字参数传入 `Params(...)`。各项物理公式见[控制方程与物理公式参考](reference-equations.md)。

### 浮力、热源与参考态

| 字段 | 默认值 | 说明 |
|---|---|---|
| `Ra`、`H` | `1e4`、`0.0` | 瑞利数（以 `eta_ref` 定义）与无量纲体积内热率。 |
| `H_half_life` | `Inf` | 放射性衰变半衰期（无量纲时间，`Inf` 表示恒定内热）。 |
| `H_fun`、`k_fun`、`G_fun` | `nothing` | 可选空/温/时变闭包：`H(x,y[,t])`、`k(x,y[,T])`、`G(x,y)`。 |
| `Di`、`heating_adiabatic`、`heating_dissipation` | `0.0`、`false`、`false` | 耗散数及绝热生热、黏性剪切生热开关。 |
| `refstate` | `nothing` | 绝热参考态 `SemRefState(...)`（`:analytic`、`:adams_williamson`、`:murnaghan`、`:table`）。 |
| `rho_heating`、`rho_cp`、`rho_ref_weight` | `false`、`false`、`false` | 密度加权内热与能量质量/对流矩阵加权开关。 |
| `compress_p`、`compress_gamma`、`deviatoric` | `false`、`1.0`、`false` | 非弹性压力可压缩项开关、系数及三维偏应变率投影开关。 |
| `latent_L`、`latent_mode` | `0.0`、`:global` | 历史统一潜热系数或物理带符号的 `:per_phase` 逐相变潜热模式。 |
| `comp_B`、`deta_C` | `0.0`、`1.0` | 单组分浮力比及黏度倍率因子（`deta_C^C`）。 |

### 流变、屈服、黏弹塑性与晶粒尺寸

| 字段 | 默认值 | 说明 |
|---|---|---|
| `eta_law` | `:const` | `:expT`、`:expTz`、`:arrhenius`、`:composite`、`:tosi`（未启用 `material_model` 或 ALE 自由表面时，`run_semquad_simulation` 拒绝 `:const`，等黏度请用 `:expT, deta_T = 1.0`）。 |
| `deta_T`、`eta_b`、`eta_c`、`eta_E`、`eta_T0`、`eta_const` | `1.0`、`0`、`0`、`0`、`0`、`1.0` | 指数型、Arrhenius 及常黏度定律参数。 |
| `comp_Ad`、`comp_Ed`、`comp_Vd`、`comp_As`、`comp_Es`、`comp_Vs` | 均为 `0.0` | `:composite` 扩散蠕变与位错蠕变前因子、活化能与活化体积。 |
| `comp_n`、`comp_Tcut`、`comp_eps_min`、`comp_rule` | `3.0`、`0.0`、`1e-12`、`:isostress` | 位错应力指数、温度/应变率下限，`:isostress`（等应力）或 `:isostrain`（调和平均）。 |
| `peierls_A`、`peierls_E`、`peierls_V`、`peierls_sigma`、`peierls_p`、`peierls_q`、`peierls_n` | `0.0`、`0.0`、`0.0`、`1.0`、`0.5`、`1.0`、`2.0` | `:composite` 内嵌 Peierls 低温指数蠕变参数（`peierls_A > 0` 启用）。 |
| `tosi` | `nothing` | `eta_law = :tosi` 所需的 `TosiLaw(...)` 对象。 |
| `eta_min`、`eta_max`、`eta_soft`、`eta_ref` | `-Inf`、`Inf`、`0.0`、`1.0` | 绝对黏度上下限（先于 `/ eta_ref` 截断）、平滑截断宽度及参考黏度。 |
| `eta_multiplier`、`rho_multiplier` | `nothing` | 乘法修饰闭包 `(x, y)` 或 `(x, y, t)`（用于薄弱带、黏性空气层等）。 |
| `yield_c`、`yield_phi`、`yield_taumax`、`yield_c_grad`、`yield_mu_grad`、`yield_tensile` | `Inf`、`0.0`、`Inf`、`0.0`、`0.0`、`Inf` | 深度相关 Drucker–Prager 屈服面及 Rankine/Griffith 拉伸截断（`MaterialSpec` 同样支持）。 |
| `yield_eps_min`、`yield_damper` | `1e-30`、`0.0` | 塑性分支应变率下限与黏性阻尼器。 |
| `weak_f`、`weak_eps_ref`、`weak_heal_time`、`weak_mode` | `1.0`、`0.0`、`Inf`、`:rate` | 应变弱化残余系数、参考塑性应变、愈合时间及累积模式（`:rate` / `:linear`）。 |
| `shear_modulus`、`maxwell_corotation`、`maxwell_vep`、`maxwell_corot_load` | `0.0`、`:linear`、`:split`、`false` | 剪切模量 `G`、`:linear`/`:exact` 共转、`:split`/`:return_mapping` VEP、弹性载荷共转开关。 |
| `grain_m`、`grain_p`、`grain_k`、`grain_E`、`grain_V`、`grain_recryst`、`grain_min`、`grain_max`、`grain_d0` | `0`、`3`、`0`、`0`、`0`、`0`、`1e-3`、`1e2`、`1.0` | 古瓦特计（paleowattmeter）晶粒尺寸演化与扩散蠕变敏感指数 `(d / d0)^m`。 |
| `eta_custom` | `nothing` | 自定义黏度闭包 `(x, y, T, ed, p)`，由离散伴随（`eta_law = :custom`）读取；前向 `Params` 黏度分派路径不直接读取。 |
| `supg`、`div_penalty` | `0.0`、`0.0` | 保留占位字段，当前求解路径不读取。 |

### `Params` 边界条件约定

四壁面顺序固定为 `(xminus, xplus, yminus, yplus)`。在 `PolarAnnulus`、`FreeSurfaceAnnulus` 与 `AxisymmetricShell` 上，1 号为内圆（`R0`），2 号为外圆（`R1`），3–4 号为角向边界（闭合环为周期缝）。

| 字段 | 默认值 | 适用壁面与含义 |
|---|---|---|
| `bc` | `:free` | 全局速度边界类型：`:free`（自由滑移）或 `:rigid`（刚性无滑移）。 |
| `wall_bc` | `(:same, :same, :same, :same)` | 逐壁面覆盖：`:same`、`:free`、`:rigid` 或 `:open`（自由牵引开放边界）。 |
| `wall_u` | 4×`nothing` | 切向速度 `(x,y[,t])`，仅用于 `:rigid` 壁面。 |
| `wall_un` | 4×`nothing` | 法向速度 `(x,y[,t])`，用于 `:free` 或 `:rigid`（直角盒取坐标正向，映射几何取外法向 `u . n`）。 |
| `wall_t` | 4×`nothing` | 总 Cauchy 牵引力切向分量 `(x,y[,t])`，用于 `:free` 或 `:open` 壁面。 |
| `wall_tn` | 4×`nothing` | 总 Cauchy 牵引力法向分量 `(x,y[,t])`，仅用于 `:open` 壁面（施加动压 `p0` 时顶/右壁取 `-p0`，底/左壁取 `+p0`）。 |
| `top_thermal`、`bot_thermal` | `:fixed`、`:fixed` | 顶/外与底/内热边界：`:fixed`（定温）、`:flux`（定热流）或 `:robin`（Robin 对流换热）。 |
| `Twall_top`、`Twall_bot` | `0.0`、`1.0` | 定温值或 Robin 参考温度。 |
| `qwall_top`、`qwall_bot`、`robin_alpha_top`、`robin_alpha_bot` | 均为 `0.0` | 外法向热流 `-dT/dn` 与 Robin 传热系数（非负）。 |
| `side_thermal`、`Twall_left`、`Twall_right` | `:insulating`、`0.0`、`0.0` | 侧壁热边界（`:insulating` 绝热或 `:fixed` 定温；闭合周期环拒绝 `:fixed`）。 |

**角点优先级：** 按 `(xminus, xplus, yminus, yplus)` 依次写入，后写覆盖先写，因此刚性顶/底盖板自动拥有角点水平速度。

**压力、刚体旋转与平移规范：** 仅当所有物理壁面均非 `:open` 时钉扎一个压力自由度（`LAST_SEMSTOKES_PRESSURE_GAUGE[] == :pin`）；出现任意 `:open` 物理壁面时自动移除压力钉扎（`:none`）。闭合自由滑移圆环自动启用刚体旋转规范（`LAST_SEMSTOKES_ROTATION_GAUGE[] == :rotation`，拒绝净力矩非零载荷）；水平周期直角盒（`seam = :periodic_x`）在顶底均为自由滑移或开放壁面时自动启用水平平移规范（`LAST_SEMSTOKES_ROTATION_GAUGE[] == :x_translation`，拒绝净水平力非零载荷）。

---

## `run_semquad_simulation` 驱动关键字

### 几何、有限元空间与时间步进

| 关键字 | 默认值 | 说明 |
|---|---|---|
| `p`、`pressure` | `2`、`:continuous` | 速度阶数 `Q_p`（`p >= 2`）；压力空间 `:continuous`（`Q_{p-1}`）或 `:discontinuous`（`SemDGP` `P_{-(p-1)}`）。 |
| `geom` | `CartesianBox(qt)` | 传入 `AbstractGeometry` 实例，或快捷符号 `:annulus`、`:axisymmetric_shell`。 |
| `annulus_R0`、`annulus_R1`、`annulus_Phi`、`annulus_seam` | `1.22`、`2.22`、`pi/2`、`:wall` | `geom = :annulus` 的构造参数（须满足 `R1 - R0 == 1`）。 |
| `axisym_phi_min`、`axisym_phi_max` | `-pi/2`、`pi/2` | `geom = :axisymmetric_shell` 的纬度范围。 |
| `annulus_ic`、`theta_ic` | `:none`、`nothing` | 圆环基准初值（`:firedrake`/`:aspect`）或初始加密后重采样的解析扰动闭包 `(x, y)`。 |
| `maxsteps`、`tstop`、`dt0`、`dtmax`、`dtmin`、`dt_growth` | `10000`、`1e-3`、`1e-4`、`Inf`、`1e-14`、`1.05` | 绝对步数上限、终止时刻（`Inf` 表示仅按步数停）、初/上下限步长与增长倍率。 |
| `cfl`、`cfl_tol` | `0.0`、`Inf` | 自适应 CFL 系数（`0` 为定步长）及壁面 CFL 熔断阈值。 |
| `steady_tol`、`steady_window`、`tmin`、`steady_vrms` | `Inf`、`5`、`0.0`、`false` | 稳态判停阈值、连续窗口步数、最早判停时刻及是否纳入 `Vrms` 判据。 |
| `tavg_start` | `Inf` | 统计时间平均（写入返回值 `res.avg`）的起始时刻。 |

### 非线性迭代、线性求解器、能量离散与多线程

| 关键字 | 默认值 | 说明 |
|---|---|---|
| `pic_mode`、`maxpic`、`pic_tol`、`pic_relax`、`anderson_m` | `:picard`、`1`、`1e-6`、`1.0`、`5` | `:picard` 迭代、`:anderson`（Walker–Ni QR II 型加速）或 `:newton` 阻尼无矩阵牛顿-Krylov（含 Newton–FSSA）。 |
| `pic_adapt`、`pic_relax_min`、`pic_eta_relax`、`pic_u_relax`、`pic_div_window`、`pic_div_factor` | `false`、`0.05`、`1.0`、`1.0`、`0`、`10.0` | Picard 自适应松弛、黏度/速度欠松弛与发散检测。 |
| `pic_reject`、`pic_reject_clamp`、`pic_reject_res`、`pic_reject_max`、`pic_diag` | `false`、`0.25`、`10.0`、`4`、`false` | 试探步回退机制及非线性诊断记录（写入 `current_context().pic_diag[]`）。 |
| `newton_maxit`、`newton_krylov`、`newton_restart`、`newton_ls`、`newton_geo_safety` | `15`、`80`、`30`、`8`、`0.0` | 阻尼牛顿-Krylov 最大步数、FGMRES 步数/重启、线搜索与几何切线 SPD 安全系数。 |
| `linear`、`stokes_tol`、`stokes_scaling` | `:auto`、`Inf`、`:none` | `:auto`、`:direct`、`:mg`（`:schur_cg`/`:lagged` 支持方盒与映射几何的封闭边界，不含 `:open` 壁面）；残差熔断；`:equilibrated` 直接法平衡缩放。 |
| `mg_operator`、`mg_vel_solver`、`mg_smoother`、`mg_smoothing`、`mg_omega`、`mg_pressure_eta_tol`、`mg_tol` | `:matrixfree`、`:vcycle`、`:auto`、`:auto`、`nothing`、`1.0`、`1e-10` | 多重网格算子、速度块求解器、光滑子、压力预处理重建阈值与外层容差。`mg_vel_solver` 支持 `:vcycle \| :cg \| :gmres`（`:gmres` 用于非对称 `K + Kgeo` / `K + Kgeo'` 速度块；伴随入口另支持 `:auto`）。`mg_smoother` 支持 `:auto \| :jacobi \| :sgs \| :vanka`（`:auto` 在方盒及低对比映射网格上选 `:jacobi`，在曲边映射网格 `p >= 4` 或黏度反差 `>= 1e3` 时自动切换 `:vanka`）；独立耦合 `(u_K, p_K)` 鞍点块光滑通过 `make_semquad_vanka` / `semquad_vanka_smooth!` 调用。 |
| `mg_threads`、`assemble_threads`、`tracer_threads`、`dg_threads` | 均为 `1` | 确定性单机多线程数（`:auto` 自动将 `mg_threads` 设为 `min(8, Threads.nthreads())`）。 |
| `context` | `nothing` | 传入独立 `SolverContext()` 以支持单进程 `Threads.@spawn` 无竞争并发扫描。 |
| `advection`、`ev`、`ev_cmax`、`ev_alpha`、`mass_form` | `:galerkin`、`0.0`、`0.052`、`2`、`:anelastic` | 能量对流格式（`:galerkin`/`:skew`/`:conservative`）、熵黏度及质量方程形式。 |

### 自适应网格、物理模块、诊断与检查点

| 关键字 | 默认值 | 说明 |
|---|---|---|
| `amr_every`、`amr_passes`、`refine_frac`、`coarsen_frac` | `0`、`1`、`0.2`、`0.0` | 平衡 AMR 触发间隔、单次轮数及 Dörfler 加密/粗化比例。 |
| `amr_indicator`、`amr_weights` | `:theta`、`nothing` | `:theta`、`:velocity`、`:both` 或多场加权 `:composite`（支持 `theta`、`velocity`、`composition`、`plastic`、`phase`、`free_surface` 权重）。 |
| `max_level`、`max_leaves`、`wall_min_level`、`wall_strip` | 无上限、无上限、`0`、`0.1` | 最大层数、叶单元数硬上限及壁面带最小加密层级。 |
| `amr_hysteresis`、`amr_coarsen_gate`、`amr_cap_aware`、`symmetry`、`transfer_mode`、`initial_refine` | `1`、`true`、`false`、`:none`、`:nodal`、`0` | 冷却周期、2:1 粗化门控、可选封顶推进兜底、方盒 `:x` 镜像、场传递模式与初值加密轮数。 |
| `phases`、`latent_scheme`、`weak_chi0`、`weak_ev`、`weak_ev_cmax` | `[]`、`:implicit`、`0.0`、`0.0`、`0.052` | 相变列表、潜热评估方式、初始损伤值及应变弱化 CG 输运求解器的熵黏度稳定化参数（与能量、组分 EV、Maxwell 应力、晶粒尺寸及两相孔隙度/挥发分共同构成全部 6 个 CG 输运求解器，均支持开放边界守恒/反对称通量及双网格 ALE）。 |
| `maxwell_advection`、`maxwell_ev`、`maxwell_ev_cmax`、`maxwell_kappa` | `:none`、`0.5`、`0.052`、`0.0` | 算子分裂欧拉 Maxwell 应力对流（`:none`、`:cn`、`:be`、`:bdf2`）及可选熵黏度与各向同性扩散系数（当 `shear_modulus == 0` 且未提供 `G_fun` 时为空操作）。 |
| `material_model` | `nothing` | 多岩性 `MaterialModel`（支持二维 `ThermoTable`、变 `k`/`H`/`G` 与分岩性屈服）。 |
| `tracers`、`tracer_scheme`、`tracer_projection`、`tracer_clamp`、`tracer_min_per_leaf`、`tracer_max_per_leaf`、`tracer_substeps`、`comp_B_fields`、`deta_C_fields`、`tracer_history_weak`、`tracer_history_stress` | `nothing`、`:rk2`、`:lumped`、`nothing`、`0`、`0`、`1`、`nothing`、`nothing`、`false`、`false` | 拉格朗日 PIC 示踪粒子及粒子历史变量控制。 |
| `dg_fields`、`dg_cfl`、`dg_limit`、`comp_ev_fields`、`comp_ev_c`、`comp_ev_cmax`、`comp_kappa`、`comp_ev_clamp` | `nothing`、`0.5`、`true`、`nothing`、`0.5`、`0.052`、`0.0`、`(0,1)` | 欧拉 DG-SEM 或 CG-EV 组分输运（与 `tracers` 三选一互斥）。 |
| `fs_top`、`fs_bot`、`fs_theta`、`fs_gamma_top`、`fs_gamma_bot`、`fs_kappa_surf`、`fs_scheme`、`fs_load_top`、`fs_load_bot`、`fs_surface_process`、`fs_ale_smoothing`、`fs_ale_stiff_wall` | `true`、`false`、`1.0`、`0.0`、`0.0`、`0.0`、`:kinematic`、`nothing`×5 | ALE 自由表面 FSSA、地表侵蚀沉积、水/冰载荷及调和网格光滑。 |
| `grain_d0_field`、`grain_adv_scheme`、`grain_ev`、`grain_kappa` | `nothing`、`:cn`、`0.5`、`0.0` | 晶粒尺寸初值场及对流扩散控制（`grain_adv_scheme` 支持 `:cn`、`:be` 与 `:bdf2`）。 |
| `melting_model`、`melting_scales`、`melting_X_H2O`、`core_cooling` | `nothing`、`nothing`、`0.0`、`nothing` | Katz (2003) 熔融（可驱动粒子 `"depletion"`/`"porosity"` 通道，或直接耦合至欧拉 `two_phase`）与一维地核冷却。 |
| `two_phase`、`porosity0`、`volatile0` | `nothing`、`nothing`、`nothing` | 瞬态耦合两相 Darcy–Stokes 配置 `TwoPhaseModel`（`:coupled` 或 `:split`）、初始孔隙度场/闭包及可选总挥发分（`X_H2O`）场。 |
| `nu_cbf`、`extdiag`、`nu_undefined`、`corotation_guard`、`regime_report`、`eta_ref_scale`、`profile_steps`、`callback`、`verbose` | `false`、`false`、`:refuse`、`true`、`true`、`nothing`、`false`、`nothing`、`false` | 扩展历史列、无定义 Nu 处理（`:refuse`/`:nan`）、黏弹/参考黏度报告、计时、回调。 |
| `restart_from`、`restart_physics`、`checkpoint_path`、`checkpoint_every`、`checkpoint_meta` | `""`、`:refuse`、`""`、`0`、空 | HDF5 检查点读写及物性变更续算策略（`:refuse` 或 `:allow`）。 |

---

## 参数校验与显式拒绝清单

遇到不合法或会产生静默失效的组合，QuaST 会在启动阶段直接抛出 `ArgumentError`：

- **边界条件：** 全局 `bc = :open`；全部物理壁面均为 `:open`（封闭盒四壁、周期域两物理壁）；封闭盒两 x 壁或两 y 壁同时 `:open`（除非显式设置 `allow_open_pair = true` 并启用双自由面 FSSA 稳定化 `fs_gamma_top > 0 || fs_gamma_bot > 0`）；在 `:free`/`:open` 上设置 `wall_u`；在 `:open` 上设置 `wall_un`；在 `:rigid` 上设置 `wall_t`；在 `:free`/`:rigid` 上设置 `wall_tn`；在周期缝上设置非 `nothing` 的壁面闭包；全封闭域法向速度净通量非零；`:x_translation` 规范下净水平体积力非零；任意 `:open` 壁面或 TALA/ALA 压缩块配合 `:schur_cg`/`:lagged`；两相 `pc_dirichlet_walls`/`pf_dirichlet_walls` 指向周期缝、极轴对称边界或同壁面别名重叠。
- **几何约束：** `PolarAnnulus`/`FreeSurfaceAnnulus`/`AxisymmetricShell` 的 `R1 - R0 != 1`；树与几何 `seam` 不一致；闭合周期环或 `:periodic_x` 盒设置 `side_thermal = :fixed`；映射几何开启 `symmetry = :x`；自由表面活动壁面未设为 `:open`；双自由面（`fs_top = true, fs_bot = true`）缺少正 FSSA 稳定化；`semquad_gravity_geoid` 传入非正观测半径 `R_obs <= 0`（抬升 `FreeSurfaceAnnulus` 在默认 `R_obs = R1` 及任意 `R_obs > 0` 下均由精确内/外分层柱谐波多极格林函数处理）。
- **物理与组分：** 同时启用 `tracers`、`dg_fields`、`comp_ev_fields` 中任意两项；含 `ThermoTable` 的 `MaterialModel` 叠加显式 `phases`/`latent_L`/`MaterialSpec.B`/`comp_B`；`eta_law = :tosi` 叠加 Drucker–Prager 屈服或 `maxpic > 1`（独立 `Params` 上的 `eta_law = :composite` 只要提供有限 `eta_min` 即直接支持 Drucker–Prager/拉伸截断屈服、应变弱化、Peierls 蠕变与晶粒演化）；`melting_model` 缺少 `melting_scales`（或在未启用 `two_phase` 时缺少粒子 `"depletion"`/`"porosity"` 通道）；`two_phase` 搭配 `pic_mode = :newton`（现已同时支持 `:picard` 与 `:anderson`）、`pc_dirichlet_walls` 与 `pf_dirichlet_walls` 重叠，或 `TwoPhaseModel(mode = :coupled)` 搭配 `linear in (:schur_cg, :lagged)`（现已完整支持 `:direct`、零稀疏 `K` 的无矩阵 GMG + 2×2 Schur FGMRES `:mg` 与 `:auto`）、`pressure = :discontinuous` 下指定非空 `pc_dirichlet_walls`（局部守恒混合空间 $Q\_p / Q\_{p-1}(p\_f) / P\_{-(p-1)}(p\_c)$ 配合 `pf_dirichlet_walls` 已直接支持），或在无 `:open` 壁面的全封闭域上指定非空 `pc_dirichlet_walls`（封闭固相域上的渗透熔体排泄边界请使用 `pf_dirichlet_walls`；同时支持 Boussinesq 与可压缩非弹性 `mass_form = :anelastic` ALA）；`tracer_history_stress = true` 搭配 `maxwell_advection != :none`（无剪切模量时 `maxwell_advection != :none` 为空操作）；`MaterialSpec` 传入非正 `eta_min`（非 `-Inf`）、非正 `eta_max`/`eta_const` 或 `eta_min > eta_max`；`semquad_gravity_geoid` 传入重复 `modes`；`core_cooling` 搭配非 `:fixed` 底边界；`SemDGP` 搭配 `mg_pressure_mode = :stiffness` 或 `mg_pressure_precond = :pcd`；`linear = :mg` 搭配 `dp_u != nothing` 或非对称 `deviatoric = true` + `geo_u != nothing` + `mg_vel_solver = :cg`（请改用 `mg_vel_solver = :gmres` 或 `:vcycle`）。
- **离散伴随与反演：** `_validate_adjoint_physics` 显式拒绝动网格 ALE 自由表面演进、`weak_ev > 0` 以及未配对 `make_elastic_adj` / `make_dissipation_adj` 的裸 `make_elastic` / `dissipation_fun` 回调。现已完整支持 `advection = :galerkin | :skew | :conservative`、放射性衰变（`H_half_life`）、显含时间 `(x, y, t)` 闭包（`wall_*` 与 `eta_custom`）、平滑黏度下限（`eta_soft > 0`）、隐式潜热（`latent_scheme = :lagged | :implicit`）、熵黏度（`ev > 0`，`ev_alpha = 1 | 2`）、四块应变弱化（`weak_active(pr)`）、Maxwell 黏弹性（`:split`）与 VEP 返回映射（`:return_mapping`，含不可逆耗散与 `SemDGP`）、冻结场组分（`comp_B != 0`、`deta_C != 1`）与晶粒（`grain_m > 0`）、配合 `make_buoy_for_pr` 的自定义浮力、Revolve 检查点瞬态伴随与 L-BFGS 初场/参数反演，以及 `linear = :direct | :mg | :auto`（零稀疏 `K` 组装的无矩阵 MG 转置鞍点求解）。以下不自洽组合仍显式抛出 `ArgumentError`：非等黏度下开启 `deta_C != 1` 或 `grain_m > 0` 却未返回 `deta_T_fun`；开启应变弱化或黏弹性却缺失 `trajectory.chi` 或 `txx/tyy/txy`；开启 `make_buoy` 反演或计算 `:Ra`/`:H` 敏感度却缺少 `make_buoy_for_pr`；对温敏黏度反演 `:H` 却缺少 `make_eta_for_pr`；以及 `linear = :mg` 搭配 `mg_smoother = :sgs` 或在非对称 `K + Kgeo'` 上强制指定 `mg_vel_solver = :cg`。
- **续算守卫：** 数值/AMR/几何/`physics_revision` 任一不匹配直接拒绝；物理参数值不同时默认拒绝，仅在显式指定 `restart_physics = :allow` 时告警并以 `dt0` 重置首步步长继续。

---

## 返回结构与输出文件规范

### `run_semquad_simulation` 返回字段

`theta`、`t`、`steps`、`history`、`history_extra`、`qt`、`ss`、`ux`、`uz`、`pv`、`avg`、`weak`、`chi`、`chi_prev`、`txx`、`tyy`、`txy`、`cooldown`、`tracers`、`comp`、`geom`、`dg_fields`、`grain_size`、`T_cmb`、`T_cmb_history`、`melt_extracted`、`porosity`、`volatile`、`ux_f`、`uz_f`、`p_c`、`p_f`。

### `history.csv` 列定义

前 18 列固定顺序：
`1: t`、`2: dt`、`3: Nu_top`、`4: Nu_bot`、`5: Vrms`、`6: meanT`、`7: N`、`8: leaves`、`9: div_max`、`10: hmin`、`11: umax`、`12: cfl`、`13: closure`、`14: usrms_surf`、`15: umax_surf`、`16: W`、`17: U`、`18: balance`。

可选追加列（按 `res.history_extra` 顺序）：
`closure_nolatent`（开启潜热）、`Nu_cbf_top`、`Nu_cbf_bot`（`nu_cbf = true`）、`resid_A`（`extdiag = true`）。

### 方盒算例帧文件格式（`examples/case_realistic_2d.jl`）

| 文件路径 | 格式说明 |
|---|---|
| `frames/frame_NNNNN_T.bin` | `256 x 256` 小端 `Float64` 全温度场（`x` 方向变化最快，Python 中 `np.fromfile(...).reshape(256, 256)` 配合 `origin="lower"` 绘图）。 |
| `frames/frame_NNNNN_mesh.csv` | 每行一个叶子单元：`level,x0,y0,h`（17 位有效数字）。 |
| `frames/frame_NNNNN_{eta,speed}.bin` | 速度节点上的 `Float32` `log10(eta/eta_ref)` 与速度幅值。 |
| `frames/frame_NNNNN_nodes.bin` | 交错排列的 `(x, y)` `Float32` 速度节点坐标。 |
| `frames/frame_meta.csv` | 每帧一行标量汇总：`frame,step,t,dt,N,leaves,nlev,Tmin,Tmax,Tmean,Nu_top,Nu_bot,Vrms,umax,eta_min,eta_max,eta_clip_frac,wall_s,ng`。 |

### HDF5 检查点格式（`CHECKPOINT_FORMAT_VERSION = 2`）

- **必选数据集：** `leaves`（`3 x nleaves` `Int32`）、`theta`、`theta_prev`、`ux`、`uz`、`pv`。
- **按需可选数据集：** `txx`/`tyy`/`txy`、`txx_prev`/`tyy_prev`/`txy_prev`、`ev`、`weak`/`weak_prev`、`cooldown_no_refine`/`cooldown_no_coarsen`、`tracer_x`/`tracer_y`/`tracer_w`/`tracer_C`/`tracer_names`（及 `tracer_chi`、`tracer_txx`/`tyy`/`txy`）、`fs_xs`/`fs_top_h`/`fs_bot_h`（及用于三网格 BDF2 ALE 精确续算的 `fs_prev_top_h`/`fs_prev_bot_h` 与 `ux_prev_ale`/`uz_prev_ale`）、`dg_vals`/`dg_names`/`dg_bounds`、`comp_ev`/`comp_ev_prev`、`grain_size`/`grain_size_prev`、`porosity`/`porosity_prev`、`volatile`/`volatile_prev`、`melt_depletion`/`melt_depletion_prev`。
- **根属性：** `format_version`（`2`）、`quast_version`、`t`、`dt`、`dt_prev`、`step`、`p`、`maxlevel`、`nx0`、`ny0`、`Lx`、`seam`、`cooldown_cycle`、`velocity_stale`、`config`（逐行 `key=value`，含 `physics_revision = 2` 与 `geometry`），以及可选 `fs_*`、`T_cmb`、`q_cmb_prev`、`melt_extracted` 与用户 `meta`。无 `format_version` 的历史 v1 检查点自动按 v1 兼容读取。

### TOML 参数卡结构（`TOML_CARD_SCHEMA_VERSION = 1`）

`parse_toml_card` / `load_toml_card` / `save_toml_card` / `run_toml_card` 采用白名单严格校验，共支持 22 个顶层节：
`[meta]`、`[geometry]`、`[mesh]`、`[scales]`、`[physics]`、`[rheology]`、`[tosi]`、`[refstate]`、`[[phases]]`、`[material_model]`、`[[materials]]`、`[free_surface]`、`[driver]`、`[amr]`、`[tracers]`、`[dg_fields]`、`[comp_ev]`、`[initial_condition]`、`[core_cooling]`、`[melting]`、`[two_phase]`、`[postprocess]`（晶粒演化参数位于 `[rheology]` 与 `[driver]` 内）。

- **安全编译数学表达式（`parse_math_expr`）：** `[physics]` 支持对 `eta_multiplier`、`rho_multiplier`、`k_fun`、`H_fun`、`G_fun` 及四元壁面数组 `wall_u`、`wall_un`、`wall_t`、`wall_tn`（空串或 `"none"` 表示 `nothing`）直接书写数学表达式；`[initial_condition]` 支持 `theta_expr`、`T_expr`、`porosity_expr`、`volatile_expr`、`grain_d0_expr` 及数组 `tracer_exprs`、`dg_exprs`、`comp_ev_exprs`。表达式由递归下降编译器转为零分配线程安全字节码（`MathExpr2` / `MathExpr3`），全程不调用 `Meta.parse` 或 `eval`。支持变量 `x`、`y`（含时三参钩子含 `t`；`k_fun` 与 `G_fun` 接受空间 `(x, y)` 表达式）；常量 `pi`、`e`、`inf`；算符 `+`、`-`、`*`、`/`、`^`、比较（含链式比较如 `0.2 < x < 0.8`）/逻辑算符与三元 `?:`；函数 `sin`、`cos`、`tan`、`asin`、`acos`、`atan`、`atan2`、`sinh`、`cosh`、`tanh`、`exp`、`log`、`log10`、`sqrt`、`cbrt`、`abs`、`sign`、`floor`、`ceil`、`erf`、`erfc`、`heaviside`、`min`、`max`、`pow`、`mod`、`step`、`hypot`、`clamp`、`smoothstep`、`ifelse`。`save_toml_card` 可无损保留原始表达式字符串。
- **声明式后处理（`[postprocess]` / `PostprocessConfig`）：** 可配置 `output_dir`、`vtu_every`、`vtu_mode`、`vtu_encoding`、`xdmf_every`、`pvd`、`csv_history`、`depth_profile_every`、`depth_profile_nz`、`geodynamics_every` 与 `write_final`，经 `make_postprocess_callback` 自动挂载为时间步回调（`run_toml_card` 自动调用）；径向/深度积分剖面也可直接调用 `semquad_depth_profile` 并以 `write_depth_profile_csv` / `write_history_csv` 导出。
- **统一命令行入口（`scripts/quast.jl`）：** 提供 `run <card.toml>`（支持 `--out`、`--maxsteps`、`--tstop`、`--verbose`、`--quiet`）、`validate <card.toml>`、`inspect <checkpoint.h5 | card.toml>` 及 `export <checkpoint.h5> <out.vtu | out.xdmf>`（支持 `--card`、`--mode`、`--ascii`；检查点含 `dg_fields` 或 `tracers` 时自动伴随写出 `<stem>_dg.vtu` 与 `<stem>_tracers.vtp`）。

### `examples/case_realistic_2d.jl` 环境变量

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `CASE_OUT` | `out_julia/case_realistic` | 输出根目录（每次运行务必指定新的绝对路径）。 |
| `CASE_STEPS`、`CASE_FRAME` | 按模式默认、`5` | 绝对步数上限与写帧间隔。 |
| `CASE_LX`、`CASE_CX`、`CASE_CY` | `2.5`、`5`、`2` | 盒宽与基础单元数（保持 `LX/CX = 1/CY` 获得方形叶单元）。 |
| `CASE_MAXLEV`、`CASE_MAXLEAVES` | `7`、`10000` | 最大加密层数与叶单元数硬上限。 |
| `CASE_DT0`、`CASE_DTMAX`、`CASE_DTMIN` | `1e-6`、`5e-5`、`1e-9` | 自适应时间步长边界。 |
| `CASE_RA`、`CASE_ETA_REF`、`CASE_SHEAR_MODULUS` | `1e5`、`1.0`、关闭 | 瑞利数、参考黏度与弹性剪切模量 `G`。 |
| `CASE_COMP_AD`、`CASE_COMP_AS`、`CASE_COMP_ED`、`CASE_COMP_ES` | `1.6240183119e5`、`2.6796419238e-1`、`12`、`17` | 复合蠕变参数。 |
| `CASE_ETA_MIN`、`CASE_ETA_MAX`、`CASE_LATENT`、`CASE_EV` | `1e-4`、`1e4`、`per_phase`、`0.11` | 黏度上下限、潜热模式与熵黏度系数。 |
| `CASE_COARSEN`、`CASE_HYST`、`CASE_AMR_GATE`、`CASE_INDICATOR`、`CASE_SYMMETRY`、`CASE_WALLMIN`、`CASE_WALLSTRIP` | `0.05`、`1`、`1`、`theta`、`none`、`5`、`0.1` | 平衡 AMR 策略参数。 |
| `CASE_LINEAR`、`CASE_STOKES_SCALING`、`CASE_EXTDIAG` | `auto`、`none`、`0` | 线性求解器、直接法缩放与精确残差扩展列。 |
| `CASE_WALL_BC`、`CASE_WALL_UN`、`CASE_WALL_T`、`CASE_WALL_TN` | 空 | 逗号分隔的四壁面覆盖设置。 |

---

## 延伸阅读

- [控制方程与物理公式参考](reference-equations.md) — 查阅各字段对应的完整数学定义。
- [公开 API 参考](../api.md) — 按稳定性分级浏览全部导出与限定公开符号。
- [核心工作流操作指南](howto-essentials.md) — 通过最小可运行示例快速配置上述参数。
