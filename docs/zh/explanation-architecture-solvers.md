<p align="right"><a href="../en/explanation-architecture-solvers.md">English</a> · <a href="../zh/explanation-architecture-solvers.md">中文</a></p>

# 数值架构与求解器取舍说明

- **文档类型：** 原理阐释（Explanation）
- **适用读者：** 希望理解 QuaST 数值设计动机，并在单元配对、AMR 策略、线性/非线性求解器及组分/自由表面方案之间做出合理取舍的研究者。
- **前置条件：** 具备有限元方法、Stokes 鞍点系统及地幔对流数值模拟的基本概念。
- **阅读后你将获得：** 理解 QuaST 各项核心算法“为什么这样设计”，明确不同选项在精度、稳定性与计算开销之间的权衡。

---

## 连续压力与不连续压力的取舍

QuaST 在 Gauss–Legendre–Lobatto（GLL）张量积单元上提供两种满足 inf-sup 稳定条件的速度–压力配对，均采用逐方向 $p + 2$ 点 Gauss–Legendre 精确积分且不做质量集总：

- **Taylor–Hood `Q_p / Q_{p-1}`（默认，`pressure = :continuous`）：** 压力自由度在单元边上连续共享。它使压力未知量最少，与几何多重网格层次及无矩阵 Newton–Krylov 求解器天然契合，在光滑热浮力场下具有最优收敛阶。
- **局部守恒 `Q_p / P_{-(p-1)}`（`pressure = :discontinuous`，`SemDGP`）：** 压力采用单元局部 Legendre 模态，单元间不连续。由于常函数 `1` 位于每个叶单元的检验空间内，离散散度在**每一个单独单元上**均满足机器精度级别的局部质量守恒（约 `1e-15`）。

**如何取舍：** 温度场较光滑或需要尽量压缩压力自由度数时，保持默认 `:continuous`。当化学组分密度跳变或相变界面极陡导致 `Q_p / Q_{p-1}` 出现压力震荡或跨界面局部质量泄漏时，切换至 `:discontinuous`。`SemDGP` 已完整支持 `:direct`、无矩阵 `:mg`（采用默认黏度加权压力质量预条件；仅拒绝 `mg_pressure_mode = :stiffness` 与 `mg_pressure_precond = :pcd`）以及 `pic_mode = :newton`。主要代价是压力未知量增多（`p = 2` 时每叶单元独享 3 个不连续压力模态，高于连续空间约 1 个共享节点）。此外，在带单点压力钉扎的曲壁自由滑移域上，所有非钉扎单元均精确满足 $\int\_K \nabla\cdot\mathbf u\_h\,\mathrm dV = 0$ ，仅被钉扎的 1 号叶单元吸收全局 $O(h^3)$ 曲壁法向通量残差。

---

## 2:1 平衡 AMR 与容量感知防冻结机制

QuaST 使用 2:1 平衡四叉树网格，任意相邻叶单元的加密级别差不超过 1。粗细界面上的悬挂节点通过粗边多项式精确插值在代数层面消去，既保证全局 $C^0$ 协调性，又不改变各单元内部积分格式。

自适应模块围绕三个地幔动力学痛点设计：

1. **为什么要设壁面加密条带。** 体积平均量（如 `V_rms`）在较粗网格上就能收敛，而壁面努塞尔数取决于极薄热边界层内的单侧温度梯度。若只按内部梯度跳变加密，壁面往往分辨率不足；通过 `wall_strip` 与 `wall_min_level` 强制保障壁面条带分辨率，可以避免在流动平缓的内部浪费单元（实测收敛效果见[验证证据与适用范围](validation.md#稳态与周期基准)）。
2. **为什么要引入加权 `:composite` 指示子。** 仅凭温度梯度跳变无法捕捉黏塑性岩石圈中的剪切局部化带、相变界面或自由表面陡坡，也容易漏掉温差不大的化学组分界面。`:composite` 将 `theta`、`velocity`、`composition`、`plastic`、`phase` 和 `free_surface` 的归一化信号按权重叠加，一次平衡周期即可同步追踪热、力、化及地表多场特征。
3. **为什么要设容量感知最高级降级回退。** 当网格单元数逼近 `max_leaves` 上限时，细网格处的 2:1 平衡级联可能让所有最高级加密候选都超出预算，导致网格在热羽流移动后“锁死不再演化”。开启 `amr_cap_aware = true` 后，本周期会临时下调允许加密的最高级别，把有限预算让给仍在移动的粗网格羽流区域，同时严格不突破 `max_leaves`。为保证历史检查点可复现，库默认关闭该选项，圆环真实演示算例中显式启用。

---

## 线性与非线性求解器的权衡

### 稀疏直接法（移位阶梯）与无矩阵几何多重网格

每个 Stokes 步的鞍点方程可在两条求解路径间切换：

- **稀疏直接法（`linear = :direct`）：** 显式组装稀疏鞍点矩阵并以 UMFPACK 分解（可选对称 Ruiz 平衡缩放 `stokes_scaling = :equilibrated`）。若无移位分解直接失效，先尝试微小移位（`1e-14`、`1e-13`），再按标准移位阶梯（`1e-12`、`1e-10`、`1e-8`）逐级稳定化，直至真实鞍点残差满足容差。直接法对高黏度反差（`10^6` 以上）几乎不敏感，支持 `SemDGP` 与耦合两相压实方程，在中小规模网格（`< 2 000` 鞍点自由度）上耗时极短；但随规模增长呈超线性开销且为单线程执行。
- **无矩阵几何多重网格（`linear = :mg`）：** 采用外层柔性 GMRES（FGMRES）配块三角预条件子：速度块通过四叉树几何 V-cycle（无矩阵算子作用 + 阻尼 Jacobi 或重叠速度块 Vanka 光滑子，最多调用 `min(8, Threads.nthreads())` 线程；`mg_operator = :sparse` 时另支持 `:sgs`）近似求逆，压力块配 BFBT / 黏度加权 Schur 补求解。当 `deviatoric = true` 产生非对称 `K + Kgeo`（前向）或 `K + Kgeo'`（伴随）速度块时，内层使用零分配右预条件 GMRES（`mg_vel_solver = :gmres`）。内存开销随叶单元数线性增长，可在单台工作站上求解百万级自由度。

在 10 000 单元真实方盒（8 线程）上，热运行 `:mg` 单次 Stokes 求解耗时 `1.36 s`（峰值内存 `1.3 GB`），直接法为 `3.37 s`（`2.4 GB`）。`linear = :auto` 规则据此设定：鞍点自由度 ≥ 20 000（任意黏度反差）或自由度 ≥ 2 000 且反差 ≤ 100 时自动启用 `:mg`，其余回落 `:direct`。

### 逐点 Jacobi 与重叠/耦合 Vanka 块光滑子

对角 Jacobi 光滑子在光滑黏度场下高效省内存，但当粗网格块内出现 `10^6` 量级尖锐黏度夹杂，或大振幅 ALE 变形拉长单元纵横比时，逐点光滑因子会迅速恶化。

- **重叠速度块 Vanka 光滑子（`mg_smoother = :vanka`，已接入 `run_semquad_simulation`、TOML 参数卡、`solve_semquad_stokes_var` 与 `QuaST.make_semquad_mg`）：** 在每个叶单元片上精确分解缩减刚度块 $A\_K$ ，并以纯 Julia 列主序三角回代组合为无权 SPD 加性 Schwarz 光滑子（`B_0 = sum_K R_K' A_K^{-1} R_K`）。每层通过 `16–32` 步确定性幂迭代标定真实谱半径 $\lambda\_{\max}(B\_0 A)$ ，按 `min(1.5 * omega, 1.0) / (1.10 * lam_max)` 缩放，既避免 2:1 AMR 网格上的过度欠松弛，又严格保持对称正定性，可直接嵌入内层 CG（`mg_vel_solver = :cg`）及稀疏/无矩阵多重网格。
- **独立耦合 `(u_K, p_K)` 鞍点 Vanka 光滑子（`make_semquad_vanka` / `semquad_vanka_smooth!`）：** 在单个局部块上同步求解速度与压力未知量，兼容连续 Taylor–Hood 与不连续 `SemDGP` 空间（独立于 `SemQuadMG`），用于直接消除局部强耦合散度误差。

默认 `mg_smoother = :auto` 在 `CartesianBox` 及光滑低阶映射网格上保持 `:jacobi` 以节省构造开销；在曲边映射网格 `p >= 4` 或黏度反差 `>= 1e3` 时自动切换至 `:vanka`。在含 `10^6` 尖锐夹杂或大变形 ALE 的方盒问题上可直接显式指定 `mg_smoother = :vanka`。

### Picard、Anderson 加速与无矩阵 Newton–Krylov

位错蠕变、Peierls 蠕变与 Drucker–Prager 屈服引入强应变率非线性，使常规迭代面临收敛瓶颈：

- **Picard 迭代（`pic_mode = :picard`）：** 用上一步速度冻结有效黏度，每步速度块保持对称正定、单步开销低；但仅具线性收敛率，在陡峭屈服带附近常出现震荡或停滞，需要降松弛（`pic_relax < 1`）。
- **Walker–Ni QR Anderson 加速（`pic_mode = :anderson` / `solve_semquad_stokes_anderson`）：** 在定标 `(u, p)` 空间内对 Picard 不动点迭代做带保护的 QR II 型 Anderson 混合（`anderson_m`），全程保持速度块对称正定并原生兼容无矩阵 `:mg`。
- **无矩阵 Newton–Krylov + GMG（`pic_mode = :newton`）：** 在切线算子中纳入黏度对速度的方向导数。高应力指数下原始切线可能丧失正定性，QuaST 通过 SPD 切线正则化将局部导数投影到对称正定锥内，结合 Eisenstat–Walker 非精确 Krylov 容差与 Armijo 回溯线搜索保证全局稳健性。整套切线算子无矩阵作用并复用同一 GMG 预条件层次，已完整支持方盒、圆环、逐壁面 `:open`/`:rigid` 边界、TALA/ALA 可压缩项及 ALE 自由表面（Newton–FSSA）。

线性或弱非线性算例及稳态松弛基准用 Picard 即可；强塑性屈服且切线非光滑的问题优先用 `:anderson`；光滑强非线性蠕变与热–力耦合问题切换 `:newton` 可获得二次收敛。

### 单机多线程扩展与内存边界

QuaST 聚焦单节点共享内存并行（不包含 MPI）。确定性多线程覆盖无矩阵 MG V-cycle（`mg_threads`）、稀疏组装（`assemble_threads`）、PIC 示踪粒子推进（`tracer_threads`）与 DG-SEM 输运（`dg_threads`）；批量参数扫描可为每个 Julia 并发任务传入独立 `SolverContext()` 避免共享状态竞争。由于不跨节点分布，单机物理内存决定了最高网格上限（圆环约 `63–69 kB/叶`，128×1536 占 13.7 GB，而 512×2048 需 66–72 GB）。

### Revolve 二项检查点与 Sobolev 预条件 L-BFGS 反演

全时程存储瞬态伴随（`solve_semquad_adjoint_transient`）将每一步前向状态保存在内存中，空间复杂度随步数线性增长 $O(N\_{\mathrm{steps}})$ 。针对长时程对流轨迹，`solve_semquad_adjoint_revolve` 实现 Griewank & Walther (2000) 最优二项检查点调度（`revolve_beta`、`revolve_actions`）：仅保留 $s$ 个 BDF2 马尔可夫检查点（含 `theta`、`theta_prev`、`theta_prev2`），将内存降至 $O(\log N\_{\mathrm{steps}})$ 并最小化前向重算段数，梯度精度与全存储完全一致（`< 1e-10`）。传入 `linear = :mg`（或 `:auto`）可在前向牛顿、反向转置鞍点（基于精确无矩阵 `Ktan'` 与行 2 `Kp'` 算子的 FGMRES）、敏感度评估与 L-BFGS 反演全流程中彻底消除稀疏速度矩阵组装。

在初始温度场 $\theta\_0$ 反演（`invert_semquad_initial_condition`）中，若直接在欧氏节点坐标下运行 L-BFGS，高阶 `Q_p` GLL 单元角点、边点与内点之间高达 `1:4:16` 的质量权重差异会让原始节点梯度严重病态、迭代过早停滞。引入 Hilbert 空间 Riesz/Sobolev 预条件子 $H\_0 = (M\_{\mathrm{red}} + \alpha\_1 K\_{H^1})^{-1}$ 与尺度不变缩放因子后，L-BFGS 可恢复网格无关的快速收敛。

---

## 参考黏度、黏弹性与反差坍缩效应

### 为什么 `eta_ref` 锚定的是 `Ra` 而非对流内部

QuaST 中瑞利数 `Ra` 由参考黏度 `eta_ref` 定义，Stokes 求解时始终将本构黏度除以 `eta_ref`。将本构黏度律与 `eta_ref` 同步乘以同一常数不会改变物理流场（舍入级不变性验证见[验证证据与适用范围](validation.md#黏弹性eta_ref-与自动化门控体系)）。在强温压依赖复合流变下，高温对流内部黏度可比标定点低数个量级，导致名义 `Ra` 远低于真实对流强度；因此分析与论文报告时务必同时给出充分发展后的内部瑞利数 `Ra_interior`。

### Maxwell 黏弹性如何改变线性系统条件数

启用有限剪切模量 `G` 后，有效黏度满足 $\eta\_{\mathrm{eff}} = \eta / (1 + \eta / (G\,\Delta t))$ 。在低温高黏岩石圈内，当 $\eta \gg G\,\Delta t$ 时，有效黏度不再攀升至 `eta_max`，而是被弹性上限 $G\,\Delta t$ 截断。在充分发展的真实方盒算例上（`G * dt = 1.485`），这一弹性截断将系统有效黏度反差从 `3.3e6` 压降至约 `5e2`，使单步求解开销下降约三分之一。

使用黏弹性时需关注两项物理保真度选择：

- **客观共转与欧拉应力对流：** `:linear` 仅在单步刚体转角 $|\omega|\,\Delta t$ 较小时准确（驱动器通过 `corotation_guard` 实时监测）；存在大转角变形时应改用 `:exact` 矩阵指数精确旋转。若未启用示踪粒子且高应力区随流场快速平移，可开启算子分裂欧拉应力对流（`maxwell_advection = :cn | :be`），在保持偏应力无迹对称的同时将历史应力随流输运。
- **黏弹塑性耦合、拉伸截断与能量分解：** 默认 `:split` 将黏性屈服与弹性更新分步处理；开启 `maxwell_vep = :return_mapping` 后先计算弹性试应力再径向回映至屈服面，并可通过 Rankine/Griffith 拉伸截断（`yield_tensile`）抑制裂谷或海沟浅表非物理拉应力。在 `heating_dissipation = true` 下，能量方程严格采用不可逆耗散 $\Phi\_{\mathrm{irr}} = \Phi\_{\mathrm{visc}} + \Phi\_{\mathrm{pl}}$ （`vep_dissipation`、`semquad_vep_energy_partition`），剔除可逆弹性能储能速率 $\dot W\_{\mathrm{el}}$ ，避免弹性加载虚假加热岩石圈。

---

## 组分输运与自由表面的方案比较

### 三种化学组分方法的定位

| 方法 | 核心优势 | 主要取舍 |
|---|---|---|
| **拉格朗日 PIC 示踪粒子（`tracers`）** | 数值扩散几乎为零；携带物理体积权重 $w\_p$ ，支持严格守恒的 AMR 增删与无偏 2:1 AMR 投影；天然携带随质点演化的历史变量（累积塑性应变、应力、熔融亏损、孔隙度）。 | 投影到粗网格时存在粒子采样噪声；极强剪切区仍需合理设定粒子数上下限。 |
| **欧拉 DG-SEM（`dg_fields`）** | 严格机器精度质量守恒；结合 Zhang–Shu 保正/保界限制器、Piola ALE GCL 通量分裂与面邻域局部 BFS 守恒重分配，多线程扩展稳定。 | 极长翻转周期下界面略微平滑，无法记录拉格朗日点历史变量。 |
| **欧拉 CG-EV（`comp_ev_fields`）** | 复用现有 `Q_p` 网格、BDF2 能量框架与双网格守恒 ALE 质量算子，几乎不增加内存占用。 | 跨陡峭组分界面的数值耗散大于 PIC 与 DG-SEM。 |

### 黏性空气层与隐式 FSSA 自由表面

用低黏度“黏性空气层（sticky-air）”近似自由表面会在地表引入 `10^3–10^5` 的尖锐黏度跳变，拖慢 Krylov 迭代并浪费边界网格。QuaST 的 ALE 自由表面几何（`FreeSurfaceBox`、`FreeSurfaceAnnulus`）直接移动网格顶边界，彻底免除黏性空气层。

显式推进自由表面在地幔时间步长下会触发经典的“醉汉水手（drunken-sailor）”数值晃荡失稳；QuaST 将 Kaus (2010) / Rose et al. (2017) 的隐式 FSSA 稳定化项直接写入 Stokes 双线性形式（`fs_theta`、`fs_gamma_top`），从而允许大时间步长稳定积分。面对造山带、海沟等大振幅地形变形，启用调和或加权 Laplace 内部网格光滑（`ale_smoothing = :laplace` / `:weighted_laplace`）可将地表位移平滑过渡到内部网格，避免近表单元翻转。

### 瞬态两相 Darcy–Stokes（`:coupled` 与 `:split`）

将熔体渗流接入瞬态驱动器 `TwoPhaseModel` 时有两个经典数值难题：当 $\phi \to 0$ 时流体速度 $\mathbf u\_f = \mathbf u\_s - (K\_D/\phi)(\nabla p\_f - \rho\_f\mathbf g)$ 存在 $1/\phi$ 奇异性，且强压实耦合要求压力分解一致。QuaST 在固相参考系下采用守恒孔隙度方程，以有限压实源项 $-p\_c / \xi(\phi)$ 取代直接显式散度 $\nabla\cdot(\phi\mathbf u\_f)$ ，从根源消除低孔隙度奇异并将总孔隙度质量（ALA 下为 $\int\bar\rho\phi\,\mathrm dV$ ）守恒精度维持在机器精度（约 `1e-12–1e-15`）。需要精确求解高孔隙度压实孤波或强耦合岩浆通道时选 `mode = :coupled`：采用对称三场 `(u_s, p_f, p_c)` 变分形式，同时支持 Boussinesq 与可压缩非弹性 ALA 连续方程，兼容稀疏直接法 `:direct`、零稀疏 `K` 的无矩阵 GMG + 2×2 Schur FGMRES（`linear = :mg` / `:auto`）、封闭固相域可渗熔体边界（`pf_dirichlet_walls`）及混合局部守恒压实元 $Q\_p / Q\_{p-1}(p\_f) / P\_{-(p-1)}(p\_c)$ ；若偏好算子分裂 Darcy 步，选 `mode = :split`（`solve_semquad_darcy_compaction` 支持 `darcy_solver = :direct | :cg`）。瞬态 `two_phase` 驱动同时支持 `pic_mode = :picard` 与 Walker–Ni QR `:anderson`。

---

## 为什么存在三种努塞尔数定义

QuaST 实现了三套离散壁面热通量（公式见[控制方程与物理公式参考](reference-equations.md#努塞尔数口径与能量守恒闭环)）：

1. **A 类——GLL 单侧壁面梯度（`Nu_top`、`Nu_bot`）：** 离散温度多项式在壁面上的精确导数。具二阶收敛性，且对固定场做局部壁面加密时保持不变；当热边界层内至少包含 2–4 层壁面单元时，这是默认应报告的数值。
2. **B 类——稳态一致边界通量（CBF，`semquad_nu_cbf`）：** 将稳态对流–扩散算子弱残差在壁面自由度上求和。其网格阶为一阶，与 A 类相差 $-\frac{h}{3}\,\theta''\_{\mathrm{wall}}$ 。因为该定义通过弱形式积分反映热通量平衡，在壁面网格较粗时往往比逐点求导更接近收敛真值（16×192 圆环与 ASPECT 同网格对比即体现这一差异）。
3. **C 类——瞬态 BDF2 一致边界通量：** 在 B 类基础上计入 BDF2 时间导数项，与 ASPECT 的 `heat flux statistics` 完全同口径，适用于在求解器精度内严格闭合离散能量收支方程。

当壁面热边界层充分分辨后，三类定义相互收敛一致（Blankenbach 2b 实测对比见[验证证据与适用范围](validation.md#稳态与周期基准)）。发表结果时，建议将 `Nu_top`/`Nu_bot` 与壁面单元高度 `h_wall` 及边界层厚度 `delta_T` 一并报告，以客观呈现分辨率状态。
