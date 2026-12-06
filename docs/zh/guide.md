<p align="right"><a href="../en/guide.md">English</a> · <a href="../zh/guide.md">中文</a></p>

# 用户指南：二维地幔对流求解器

这是参考页：讲清默认算例 `examples/case_realistic_2d.jl` 求解的物理问题、边界条件、空间与时间离散、自适应策略、线性求解器、全部参数、输出格式、重启规则，以及线程与内存表现。要按步骤操作见[快速开始](quickstart.md)；要跑现成的算例见[算例](examples.md)；每个数字的验证依据与适用范围见[验证](validation.md)。

默认算例是 `2.5 × 1` 的不可压流体盒，四壁自由滑移，顶部温度 0、底部温度 1，内部加热 `H = 10`，名义 Rayleigh 数 `Ra = 1e5`；扩散与位错两种蠕变同时生效，含两个相变并带逐相变潜热，屈服与应变弱化关闭，`p = 2`，四叉树最大层级 7、叶数上限 10000。本文档描述 QuaST 0.2.0。

## 范围与记号

### 两种几何

求解器支持两类二维区域。第一类是**笛卡尔盒**：默认盒子是 `[0, 2.5] × [0, 1]`，由 `5 × 2` 个正方形基础单元在四叉树上细分得到，`x` 是水平方向，`y` 是竖直方向，`y = 0` 在底、`y = 1` 在顶，深度即 `1-y`。第二类是**二维极坐标圆环**：半径 `R0 = 1.22`、`R1 = 2.22`，间隙 `R1 - R0 = 1` 是长度的无量纲单位，高度 `h = r - R0` 落在 `[0, 1]` 内；默认是四分之一楔形（`annulus_Phi = 0.5*pi`，`annulus_seam = :wall`），已发表的闭合圆环基准用 `annulus_Phi = 2*pi` 与 `annulus_seam = :periodic`。周期接缝是拓扑而不是壁面：闭合环必须用 `Quadtree(...; seam = :periodic)` 建树，树与几何不匹配会被驱动拒绝；楔形或切口环的两条径向切割是绝热的对称切割。圆环的两圆面是仅有的壁面，内圆取 `T = 1`、外圆取 `T = 0`，重力沿径向指向内圆。

`AffineBox` 与 `CurvedBox` 是验证映射内核用的解析几何，不是给用户算例的几何，但可以像任何 `AbstractGeometry` 一样传给驱动。

### 无量纲化与记号

所有方程和输出都是无量纲的。长度以盒高（盒子）或间隙（圆环）为单位，温度以顶底温差为单位，时间以 `d^2/kappa` 为单位，其中 `d` 是长度单位、`kappa` 是热扩散率；黏度以材料定律返回值再除以参考黏度 `eta_ref` 为单位。Rayleigh 数的定义是

$$
\mathrm{Ra} = \frac{\rho g\alpha\Delta T d^3}{\kappa\,\eta_{\mathrm{ref}}},
$$

内部加热 `H` 的定义使得传导基态恰好吸收这份加热。文档中的 `z` 与 `y` 都指高度（0 在底、1 在顶），代码注释里的 `z` 也是高度；深度统一写成 `1-y` 或 `1-h`。逐壁量按 `(xminus, xplus, yminus, yplus)` 的顺序给出，即四个方向依次为 `x = 0`、`x = Lx`、`y = 0`、`y = 1`。

输出中以 Pa s 或 K 为单位的物理量只出现在 `eta_ref` 报告里，且要求参数卡提供尺度组；其余一律无量纲。

### 能力边界

本页描述实现里实际存在的方程与配置，不描述计划中的功能。这个求解器有意不覆盖的内容——三维、球壳、自由表面、熔体、分布式内存等——其唯一清单在[验证](validation.md#适用范围与限制)的「这个求解器不能做什么」一节，其他页面都指向那里。

## 控制方程

### 动量、连续性与能量

默认算例求解无量纲 Boussinesq 方程组，动量与连续性方程为

$$
-\nabla\cdot\left(2\eta\,\boldsymbol\varepsilon(\mathbf u)\right) + \nabla p = \mathbf f,
\qquad
\nabla\cdot\mathbf u = 0,
$$

能量方程按相对传导基态的温度异常 `theta = T - Tbar` 写出，基态项被移走：

$$
\frac{\partial\theta}{\partial t} + \mathbf u\cdot\nabla\theta
= \nabla^2\theta - u_y\,\frac{\mathrm d\bar T}{\mathrm dy}.
$$

体力只有竖直分量，热浮力之外还有逐相变的浮力贡献：

$$
\mathbf f = \left(0,\ \mathrm{Ra}\,\theta - \mathrm{Ra}\sum_i B_i\left[\Gamma_i(y,T)-\Gamma_i(y,\bar T)\right]\right).
$$

| 符号 | 含义 |
|---|---|
| `u = (ux, uz)` | 速度，`x` 与 `y` 分量。 |
| `p` | 动压力；不含基态。 |
| `eta` | 黏度。 |
| `eps(u)` | 应变率张量 `(grad u + grad u^T)/2`。 |
| `theta` | 温度异常 `T - Tbar`。 |
| `Tbar` | 传导基态。 |
| `Gamma_i` | 第 `i` 个相变的相分数。 |
| `B_i` | 该相变的浮力数；致密相取正，因此多余的相分数把物质往下压。 |
| `Ra` | Rayleigh 数。 |
| `f` | 体力，只有竖直分量。 |

`Ra = 1e5` 是热浮力的系数；黏度以 `eta_ref` 为单位。材料定律在盒内跨越多个数量级，内部的实际 Rayleigh 数远高于名义值，见本章「参考黏度与 Rayleigh 数」。

### 基态、内部加热与 Nusselt 数

`H` 是能量方程里的体积内部加热。参数卡演化的对象是相对传导剖面的温度异常，而那个剖面正好带走这份加热：

$$
\bar T(y) = (1-y) + \frac H2\,y(1-y),
\qquad
\frac{\mathrm d\bar T}{\mathrm dy} = -1 + \frac H2(1-2y),
\qquad
\nabla^2\bar T = -H.
$$

取 `H = 10` 时，`Tbar(0.5) = 1.75`，基态的体平均是 `0.5 + H/12 = 1.3333`，顶壁与底壁的传导梯度分别是 −6 和 +4。两个 Nusselt 数以这两个梯度为基准：

$$
\mathrm{Nu}_{top} = 1 + \frac H2 - \left\langle\frac{\partial\theta}{\partial y}\right\rangle_{top},
\qquad
\mathrm{Nu}_{bot} = 1 - \frac H2 - \left\langle\frac{\partial\theta}{\partial y}\right\rangle_{bot},
$$

其中尖括号表示沿壁面平均，导数取壁面单侧值。纯传导时两者分别是 6 和 −4；进入稳态对流后应满足 `Nu_top - Nu_bot = H`。`history.csv` 的 `closure` 列把这一平衡在瞬态状态下重新算一遍（有潜热时再加潜热项），它不是热流误差，读法见本章「输出」。

圆环上的 Nusselt 数用逐壁的点式对与对数归一化：

$$
\mathrm{Nu}_{wall} = \frac{R_{wall}\,|\ln f|\,\langle-\partial T/\partial r\rangle}{\Delta T},
\qquad
f = R_0/R_1,
$$

其中 `Nu_T` 是外壁、`Nu_B` 是内壁。逐壁对要求含 `H` 的基态通量在两个圆面上都朝外；对本环，这等价于 `H < H_crit`，

$$
H_{\mathrm{crit}} = \frac{4}{(R_1^2-R_0^2)-2R_0^2\ln(R_1/R_0)} \approx 2.4127.
$$

在 `H_crit` 处内壁参考通量恰好为零，超过它这一对按构造没有定义。默认 `nu_undefined = :refuse` 会让运行直接拒绝；`nu_undefined = :nan` 是诊断用途的选项：两列 Nu 历史值变成 `NaN`、运行开始时警告一次、稳态判据无法触发，状态与其余列仍然有效。`examples/annulus_realistic_demo.jl` 的 `H = 10` 用 `:nan`，因为它不使用 Nusselt 诊断。

### 流变

参数卡通过 `eta_law` 选择黏度定律。驱动接受五种：`:expT`（纯温度）、`:expTz`（温度与深度联合）、`:arrhenius`、`:tosi`（自带塑性分支）与 `:composite`（扩散–位错复合）；`:const` 只存在于库层的 `Params`，需要常黏度时用 `deta_T = 1` 的 `:expT`。前三种的公式分别是

$$
\eta = \exp\left(-\ln(\texttt{deta\_T})\,T\right),
\qquad
\eta = \exp\left(-\texttt{eta\_b}\,T + \texttt{eta\_c}\,(1-y)\right),
$$

$$
\eta = \exp\left[E\left(\frac{1}{T+T_0}-\frac{1}{1+T_0}\right)\right],
$$

最后一种里 `E` 与 `T_0` 对应 `eta_E` 与 `eta_T0`。真实算例用 `:composite` 与 `comp_rule = :isostress`，即 ASPECT 采用的等应力分配：给定温度、高度与应变率不变量，两条蠕变分支的逆黏度是

$$
\eta_{\mathrm{diff}}^{-1} = A_d\exp\left(-\frac{E_d+V_d(1-y)}{T_{nd}}\right),
\qquad
\eta_{\mathrm{disl}}^{-1} = A_s\exp\left(-\frac{E_s+V_s(1-y)}{n\,T_{nd}}\right)\dot\varepsilon^{\frac{n-1}{n}},
$$

其中 `T_nd = T + T0` 是以温差为单位的绝对温度，参数卡取 `eta_T0 = 0.5`。等应力要求两条机制承受同一应力、应变率相加，等效黏度由标量方程解出：

$$
k\,x + x^n = 1,
\qquad
k = \frac{\eta_{\mathrm{disl}}}{\eta_{\mathrm{diff}}},
\qquad
\eta = x\,\eta_{\mathrm{disl}}.
$$

`k > 0` 时方程有唯一根；`k -> 0` 退化为纯位错，`k -> Inf` 退化为纯扩散。参数卡取 `comp_Ad = 1.6240183119e5`、`comp_As = 2.6796419238e-1`、`comp_Ed = 12`、`comp_Es = 17`、`comp_n = 3`、`comp_eps_min = 1e-12`，并把黏度截断在 `[1e-4, 1e4]`；实测黏度对比约 `1e7`。两个前因子由 `y = 0.5` 处的两个条件定出：`eta(0.5, 0.5, edot_ref) = 1` 定整体尺度，`eta(T=0.1)/eta(T=0.9) = 1e4` 定两种机制的比例，参考应变率 `edot_ref = 1.65e3` 来自同一算例的常黏度前驱。`:isostrain` 是旧结果的调和平均组合，与 `:isostress` 只在两种机制同时参与时不同，参数卡不再使用它。

屈服是可选的 Drucker–Prager 分支：`tau_y = min(f(chi)*(c(d)*cos(phi) + mu(d)*p), tau_max)`，塑性黏度 `eta_pl = tau_y/(2*edot)`，实际黏度取黏性与塑性两者的较小值再截断；应变弱化用标量场 `chi`（取值在 `[0, 1]` 内）缩放屈服应力。默认算例把屈服与弱化都关闭（`yield_c = Inf`、`yield_taumax = Inf`、`yield_phi = 0`、`weak_eps_ref = 0`、`weak_f = 1`），相关参数见本章「参数参考」。`:tosi` 自带塑性分支，因此拒绝 `yield_*` 参数；`:composite` 也拒绝 Drucker–Prager 屈服面，需要屈服时用 `:tosi` 或把屈服单独叠加。

### 参考黏度与 Rayleigh 数

`eta_ref` 是 Rayleigh 数定义所用的参考黏度，默认值 `1.0`，单位是材料定律返回值的单位。流场求解凡出现定律黏度的位置都使用 `eta/eta_ref`，包括弱区乘子与黏弹有效黏度闭合，因此

$$
\mathrm{Ra} = \frac{\rho g\alpha\Delta T d^3}{\kappa\,\eta_{\mathrm{ref}}}
$$

描述的是标定点，而不是盒内任一点。真实算例的标定使 `y = 0.5`、`T = 0.5`、`edot_ref` 处 `eta = 1`，所以默认 `eta_ref = 1` 就是它一直隐含使用的约定。

只有把被缩放的定律和同样的 `eta_ref` 配对，这个约定才自洽。把 `comp_Ad` 与 `comp_As` 同乘 `1/c`，定律返回的每个黏度都乘 c；此时取 `eta_ref = c` 流动不变，而取 `eta_ref = 1` 时同一个 `Ra` 描述的是另一个物理 Rayleigh 数。`eta_min` 与 `eta_max` 是绝对量：它们以定律的单位给出，并在归一化之前施加，所以定律乘 c 时上下限也要乘 c。

`eta_ref` 不等于 1 时，驱动会在第一次流动求解和运行结束时各报告一次：`Ra`、`eta_ref`、归一化场 `eta/eta_ref` 的范围与对比度、`eta_interior`（在 `0.25 <= y <= 0.75` 的内部条带内对 `eta/eta_ref` 取算术体平均，两侧壁层排除）、`Ra_interior = Ra/eta_interior`，以及参数卡提供尺度组时以 Pa s 计的 `eta_0`。`pic_mode = :picard` 与 `pic_mode = :newton` 均一致应用 `eta_ref`（G257、G304）。

生产参数卡的材料定律在盒内跨越多个数量级，所以它的内部 Rayleigh 数比名义值高两到三个数量级；引用 `Ra = 1e5` 时应同时说明它是标定点的值，并给出运行报告或同约定下的 `Ra_interior`。

### 相变与潜热

记 `y` 为高度（0 在底、1 在顶），第 `i` 个相变的相分数是

$$
\Gamma_i(y,T) = \frac12\left[
1 + \tanh\left(
\frac{(z_{0,i}-y) - \mathrm{slope}_i\,(T-T_{\mathrm{ref},i})}{w_i}
\right)
\right],
$$

其中 `z0` 是参考高度，`w` 是相变宽度（以高度计），`slope = dz/dT` 是 Clapeyron 斜率，`Tref` 是参考温度。斜率为正时，热上涌把相变界面往下推；斜率为负时往上推。

| 相变 | `z0` | `w` | `slope` | `Tref` | `drho`（kg/m³） | `B` |
|---|---|---|---|---|---|---|
| 410 | 0.87 | 0.025 | +0.032 | 0.5 | 180 | 1.8182 |
| 660 | 0.78 | 0.025 | −0.032 | 0.5 | 300 | 3.0303 |

浮力数按 `B = drho/(rho0*alpha0*dT)` 计算，其中 `rho0 = 3300` kg/m³、`alpha0 = 3e-5` 1/K、`dT = 1000` K。上涌物质在 410 处获得浮力、在 660 处失去浮力，对应放热相变与吸热相变。

潜热按 ASPECT 的熵变公式由每个相变推出：

$$
L_i = -\frac{T_{nd}\,\Delta S_{A,i}}{c_p},
\qquad
\Delta S_{A,i} = \frac{\gamma_i\,\Delta\rho_i}{\rho_0^2},
\qquad
\gamma_i = \frac{\mathrm{slope}_i\,\rho_0 g d}{\Delta T},
$$

其中 `cp = 1000` J/(kg K)、`d = 2.9e6` m、`T_nd` 是相变深度处的绝对温度（以温差为单位，再加表面偏移 0.5）。两个系数分别是 410 的 `-0.059364` 与 660 的 `+0.130596`：负号给下沉流加热，正号给下沉流降温。能量方程把潜热写成表观热容因子与移流源项：

$$
C_{\mathrm{lat}} = 1+\sum_i L_i\frac{\partial\Gamma_i}{\partial T},
\qquad
|C_{\mathrm{lat}}-1| \le 0.64\sum_i|L_i| = 0.122,
$$

所以 `C_lat` 始终落在 `[0.88, 1.12]` 内；若装配时算出的因子会变成负数，代码直接报错，因为那等于让能量方程在时间上反向推进。

`CASE_LATENT=global` 是历史兼容模式：两个相变共用一个 `latent_L = 0.11`，只用于回放早期运行；这个值在 410 处符号是错的，不是可用的物理选项。圆环演示卡按环的径向基态计算逐相变系数，得到的值与盒子卡相差约 5%（环上 410 与 660 分别为 `-0.056345` 与 `+0.123822`），因为它用的是环自己的基态温度。

### 初始条件

默认算例的初值是叠加在传导基态上的温度异常：

$$
\theta_0(x,y) = 0.05\sin(\pi y)\cos\left(\frac{2\pi x}{L_x}\right) + 0.02\sin(2\pi y)\cos\left(\frac{4\pi x}{L_x}\right).
$$

它在顶壁与底壁为零，这是温度异常必须满足的条件，分布关于 `x = Lx/2` 对称。整个过程没有随机数：初值、参数卡与步数决定每次运行都可重复。圆环基准卡用 `annulus_ic = :firedrake`（Davies 等 2022 的 Eq. 41）或 `:aspect`（ASPECT 的角向扰动）选择已发表的初值。

### 黏弹性

Maxwell 黏弹性默认关闭。`Params.shear_modulus` 是无量纲弹性剪切模量 `G`，参数卡通过 `CASE_SHEAR_MODULUS` 暴露它；空值或 0 表示关闭，所有黏弹项都不存在，结果与纯黏性版本逐位相同。取正值时模型携带偏应力历史，并把流场求解看到的黏度换成有效黏度（忽略共转项的写法）：

$$
\eta_{\mathrm{eff}} = \frac{1}{1/\eta+1/(G\,\Delta t)},
\qquad
\tau^{n+1} = \frac{\tau^{n} + 2G\,\Delta t\,\hat{\boldsymbol\varepsilon}^{\,n+1}}{1+\Delta t/\tau_{\mathrm M}},
\qquad
\tau_{\mathrm M} = \eta/G,
$$

其中 `dt` 是该步实际走过的步长。上一步的应力以滞后载荷 `div(a*tau^n)` 进入动量方程，`a = eta/(eta + G*dt)`；正是这一项让平衡后的黏弹流动回到材料黏度对应的流动。

两个极限构成全部行为。`G*dt >> eta` 是快速松弛区，应力在一步内松弛，`eta_eff ~ eta`，记忆不可见。`G*dt << eta` 是弹性区，有效黏度被 `G*dt` 从上方封顶，最初几步应力按 `2*G*dt*e_hat` 增长。

**这个封顶改变物理区域。** 凡是远大于 `G*dt` 的黏度都被压向 `G*dt`，材料对比度中较硬的一端被削掉。实测的一轮成熟生产状态（第 20 000 步，`G*dt = 1.485`）把材料黏度对比度 `3.3e6` 压到有效约 `5e2`，同一原因下那一轮便宜了 33%。所以黏弹卡是一个**更软、也不同**的问题，它的诊断量不是它 `G = 0` 孪生卡的那一套；只要 `shear_modulus > 0`，驱动会在第一个推进应力的步和运行结束时报告材料与有效黏度的范围、对比度和该步的 `G*dt/eta`，并说明由此产生的对比度塌缩。

**代价与适用范围。** 黏弹机制本身很便宜：生产卡上实测约占一步的 1%，检查点因三个应力场精确增加到基准的约 1.55 倍。默认线性化共转 `maxwell_corotation = :linear`（`1 + dt*W`）只在 `2*|W|*min(dt, tauM)` 很小时有效，`MAXWELL_COROTATION_BOUND = 0.1` 把「很小」量化；驱动在第一个越界的步警告一次，但运行继续——这是精度带，不是稳定性限制。若需大转角精确共转，可选 `maxwell_corotation = :exact`（`maxwell_stress_corotate_exact` 精确 2×2 矩阵指数，任意转角下保持迹与 Frobenius 范数至机器精度）。应力更新使用该步实际走过的 `dt`，在变步长序列上具有一阶一致性，因此没有固定弹性步长选项。应力历史是网格上的张量状态，不是自由表面，也不是地形：本代码没有运动的上边界，黏弹卡不是地形观测量。

### 热-化学组分与 PIC 示踪粒子

拉格朗日粒子-网格（PIC）示踪粒子模块（`TracerSwarm`，由 `init_tracers` 初始化）支持在 `CartesianBox`、`AffineBox`、`CurvedBox` 与 `PolarAnnulus`（含 `:wall` 楔形与自动处理角向周期接缝的 `:periodic` 闭合圆环）上携带一个或多个组分场 `C_k`（通常取值 `[0, 1]`）。向 `run_semquad_simulation` 传入 `tracers = swarm` 即可开启化学浮力与组分黏度耦合：

$$
\mathbf f_{\mathrm{comp}} = -\mathrm{Ra}\sum_k B_k\,C_k\,\nabla h,
\qquad
\eta_{\mathrm{eff}} = \eta\,\prod_k \left(\Delta\eta_{C,k}\right)^{C_k},
$$

单组分卡使用 `Params.comp_B` 与 `Params.deta_C`（默认 `0.0` 与 `1.0`，`tracers === nothing` 时与既有路径逐位一致）；多组分卡可传 `comp_B_fields` 与 `deta_C_fields` 向量。每步由 `advect_tracers!` 推进粒子（`tracer_scheme = :rk2 | :rk4`、可选 `tracer_substeps`），经 `project_tracers_to_semquad` 投影至 GLL 标量网格（`tracer_projection = :lumped | :cell_average`，严格非负单位分解权重并施加悬挂节点 `C^0` 约束，零过冲/下冲），在 AMR 后通过 `relocate_tracers!` 与 `control_tracer_population!` 自动重定位并控制每叶粒子数（`tracer_min_per_leaf`、`tracer_max_per_leaf`），并按只增不破的方式写入 HDF5 检查点（`tracer_x`、`tracer_y`、`tracer_C`、`tracer_names`）实现逐位一致续算。`semquad_entrainment` 计算致密层抬升超过 `z_cut` 的卷吸份额（van Keken 等 1997；Tackley & King 2003）。

### 其他热与质量形式

其余物理开关默认都关闭，默认算例也不启用：

- `mass_form = :boussinesq`（库默认 `:anelastic`）：质量守恒形式。滞弹性质量形式与参考态、绝热加热等一起使用。
- `refstate`：绝热参考态（EOS 剖面或绝热梯度）；`nothing` 表示只用传导基态。同时支持盒子与映射几何（含 `PolarAnnulus` 楔形与闭合圆环）。
- `Di`、`heating_adiabatic`、`heating_dissipation`：耗散数与绝热加热、耗散加热开关；`Di = 0` 时两项都不产生源项。
- `rho_heating`、`rho_cp`：按 `rho = 1-T` 加权的能量源与质量项。
- `side_thermal`：侧壁的热条件，`:insulating`（默认）或 `:fixed`（两侧壁固定为 `Twall_left`、`Twall_right`；圆环楔形 `seam = :wall` 上可用，闭合周期环 `seam = :periodic` 上因接缝为内部拓扑而非壁面而拒绝）。
- `H_half_life`：放射性生热按 `H*2^(-t/H_half_life)` 衰减，`Inf` 保持恒定；衰减源只能用 Picard 时间推进。
- `eta_multiplier`、`rho_multiplier`：在定律黏度与密度上乘一个位置函数 `(x, y)` 或时变函数 `(x, y, t)`，是弱区与轻密度顶层（sticky air）的钩子；两者均同时支持盒子与映射几何。
- `deviatoric`：应力与剪切加热是否用偏量应变率。

这些字段的默认值、参数卡取值与相互约束见本章「参数参考」。

## 边界条件

边界条件由两层数据描述：`bc` 给全局默认壁型，`wall_bc` 按 `(xminus, xplus, yminus, yplus)` 逐壁覆盖；四组逐壁数据 `wall_u`、`wall_un`、`wall_t`、`wall_tn` 分别给切向速度、法向速度、切向牵引与法向牵引。本节是这些语义的唯一参考，其他章节只引用。

### 四种壁型

| 壁型 | 法向分量 | 切向分量 |
|---|---|---|
| `:free` | Dirichlet，默认零 | 自由，自然条件为零切向牵引 |
| `:rigid` | Dirichlet，默认零 | Dirichlet，默认零，可由 `wall_u` 给定 |
| `:open` | 自由 | 自由 |
| `:same` | 跟随 `bc` | 跟随 `bc` |

`bc` 只接受 `:free` 与 `:rigid`，默认 `:free`；`:open` 只能逐壁给出。逐壁条件只作用于计算域的外边界，内部叶面不受影响。

### 四组逐壁数据

库接口接受仅依赖位置的 `(x, y) -> Float64` 或含时间参数的 `(x, y, t) -> Float64` 闭包（`run_semquad_simulation` 在步末物理时刻 `t + dt` 求值，`solve_semquad_stokes_var` 通过关键字 `t` 求值；二元闭包原样透传、零额外开销，与既有路径逐位一致）；`eta_multiplier` 与 `rho_multiplier` 同样支持 `(x, y)` 或 `(x, y, t)`。参数卡只接受每面壁一个常量（空项表示 `nothing`，即沿用默认）。取值为 `nothing` 时：速度数据沿用全局闭合，牵引数据表示零牵引。参数卡只暴露后三组：`CASE_WALL_UN`、`CASE_WALL_T`、`CASE_WALL_TN`；`wall_u` 只能从库接口给出。

| 数据 | 物理含义 | 允许的壁 | 约定 |
|---|---|---|---|
| `wall_u` | 切向速度 | 仅 `:rigid` | 全局分量，沿正坐标方向：竖直壁上为 `u_y`，水平壁上为 `u_x`。 |
| `wall_un` | 法向速度 | `:free`、`:rigid` | 全局分量，沿正坐标方向：竖直壁上为 `u_x`，水平壁上为 `u_y`；不是外法向通量。 |
| `wall_t` | 总 Cauchy 牵引的切向分量 | `:free`、`:open` | 全局分量，沿正坐标方向：竖直壁上为 `t_y`，水平壁上为 `t_x`。 |
| `wall_tn` | 总 Cauchy 牵引的法向分量 | 仅 `:open` | 全局分量，沿正坐标方向：竖直壁上为 `t_x`，水平壁上为 `t_y`。 |

对顶/外壁与底/内壁的**热边界**，`Params.top_thermal` 与 `Params.bot_thermal` 可选 `:fixed`（固定温度 `T = Twall_*`，默认）、`:flux`（给定外法向热通量 `-dT/dn = qwall_*`，流出为正、流入为负；有限 `dt` 的瞬态双 Neumann 问题由质量阵保证适定，稳态双 Neumann 则拒绝）或 `:robin`（`-dT/dn = robin_alpha_* * (T - Twall_*) + qwall_*`，`robin_alpha_* >= 0`）。`:flux` 与 `:robin` 同时支持笛卡尔盒与映射几何（含 `PolarAnnulus`），在 AMR 传场中自动保留自由壁面节点值，并完整接入 `semquad_nu_cbf`、`pic_mode = :newton`、续算守护与 TOML 参数卡。

### 牵引是总 Cauchy 应力

对动量方程分部积分，边界项以正号落在右端：

$$
\int_\Omega 2\eta\,\boldsymbol\varepsilon(\mathbf u):\boldsymbol\varepsilon(\mathbf v)\,\mathrm dV
-\int_\Omega p\,\nabla\cdot\mathbf v\,\mathrm dV
= \int_\Omega \mathbf f\cdot\mathbf v\,\mathrm dV
+\int_{\partial\Omega}\mathbf t\cdot\mathbf v\,\mathrm dS,
\qquad
\mathbf t = \boldsymbol\sigma\cdot\mathbf n,
$$

其中 `sigma` 是总 Cauchy 应力，`n` 是外法向。`wall_t` 与 `wall_tn` 就是上式中的 `t` 的两个分量，作为边界载荷加到**未约化**的载荷向量上，再由约束矩阵投影到容许检验空间；它们是自由侧的数据项，不是 Dirichlet 值。在轴对齐壁上，切向分量不含压力：`x` 壁上是 `t_y = sigma_xy`，`y` 壁上是 `t_x = sigma_xy`，所以 `wall_t` 就是 `2*eta*eps(u)*n` 的切向分量，在常黏度下与 `eta` 无关。法向分量携带压力，`wall_tn` 因此是确定压力水平的数据项；因为 `t` 用外法向，给定压力 `p0` 时，顶壁与 `xplus` 取 `-p0`，底壁与 `xminus` 取 `+p0`。严格说 `wall_tn` 固定的是总法向牵引；压力恰为 `p0` 还需要法向黏性项为零。`wall_tn` 给的是求解器无量纲压力单位下的**动态**压力牵引，不是岩石静压：求解器的 `p` 不含基态，给一个静水压等于把整根水柱当成牵引加载。

### 压力基准

节点压力钉值只在**没有** `:open` 壁时施加。四壁都保留 Dirichlet 法向分量时，常数压力位于约化梯度的零空间内，被丢掉的那一行连续性方程是其余行的线性组合，钉一个压力自由度因此是精确的。有 `:open` 壁时，常数压力不在这个零空间里：存在法向迹非零的边界检验函数，此时钉一个压力自由度等于把一条连续性方程换成 `p_a = 0`，那是另一个问题。所以求解器不钉值，压力水平由 `wall_tn` 数据决定，并把决定记录在 `LAST_SEMSTOKES_PRESSURE_GAUGE` 中（`:pin` 或 `:none`）。不钉值的求解在 `linear = :direct`、`:mg` 与 `:auto` 上验证过；`:schur_cg` 与 `:lagged` 依赖闭边界的规范，在开壁配置上被拒绝。

在闭合圆环的自由滑移壁上，只有节点法向速度是 Dirichlet 条件，常值压力只在近似意义下属于约化梯度的零空间，节点钉值起的是正则化作用；实测表明它在这个离散上是精确的规范，丢掉的那条连续性方程行小到速度尺度的 `1e-17` 量级。

### 角点归属

四个方向按 `(xminus, xplus, yminus, yplus)` 的顺序写入，后写的壁覆盖先写的壁，所以角点分量有确定的归属：`u_x` 在 `x` 壁不是 `:open` 时取它的法向值，若该角点的 `y` 壁是 `:rigid`，`y` 壁后写的切向 `wall_u` 覆盖它；`u_y` 在该角点的 `y` 壁不是 `:open` 时归 `y` 壁的法向值，`y` 壁是 `:open` 时不写，`x` 壁（若为 `:rigid`）的切向值保留。`:open` 壁不写任何分量。后果之一是：刚性顶壁或底壁占有其两个角点的 `u_x`，侧壁的入流数据在角点被它覆盖。

### 被拒绝的配置

下列配置在构造 `Params` 时即被拒绝；直接调用 `solve_semquad_stokes_var` 时求解器重复同样的检查，因此库调用也绕不过去。

| 配置 | 拒绝原因 |
|---|---|
| 全局 `bc = :open` | 默认壁型只接受 `:free` 或 `:rigid`；`:open` 只能逐壁给出。 |
| 四面全 `:open` | 纯牵引问题：速度只确定到刚体运动，离散鞍点奇异，压力不被边界确定。 |
| 两面 `x` 壁或两面 `y` 壁全 `:open` | 留下一个刚性平移；求解器用 Dirichlet 自由度上刚体模态的秩测试确认并报错。 |
| `wall_u` 给在解析为 `:free` 或 `:open` 的壁 | 该壁切向分量自由或没有 Dirichlet 分量，值会被静默忽略。 |
| `wall_un` 给在 `:open` 壁 | 法向速度在那里是未知量。 |
| `wall_t` 给在 `:rigid` 壁 | 切向分量是 Dirichlet 条件，载荷会被约束矩阵丢掉。 |
| `wall_tn` 给在 `:free` 或 `:rigid` 壁 | 法向分量是 Dirichlet 条件，载荷会被丢掉。 |
| 无 `:open` 壁时法向速度的净外通量不为零 | 四壁法向都是 Dirichlet 时，离散连续性方程只在净通量为零时相容；阈值是 `1e-12*max(umax*P, 1)`，绝对下限是必需的。 |
| 有 `:open` 壁时使用 `:schur_cg` 或 `:lagged` | 这两条路径假设闭边界的压力规范。 |
| `pic_mode = :newton` 且任一逐壁字段非默认 | 每步 Newton 路径只用 `bc` 解 Stokes，逐壁数据会被忽略。 |

有 `:open` 壁时净通量检查被跳过：开壁的自由法向速度按构造吸收不平衡量。

### 弯曲壁与映射几何

圆环的壁是弯曲的，逐壁数据在 `(n, tau)` 壁坐标系里解释：`wall_un` 与 `wall_u` 分别是法向与切向速度，`wall_tn` 与 `wall_t` 分别是法向与切向牵引；`:free`、`:rigid`、`:open` 三种壁型在弯曲壁上都有实现。闭合环的接缝不是壁面，`wall_bc`、`wall_u`、`wall_un` 等四元组里的 `yminus` 与 `yplus` 两项在闭合环上不起作用；楔形（`seam = :wall`）支持 `side_thermal = :fixed`，闭合周期环拒绝 `side_thermal = :fixed`。参考态（`refstate`/EOS）、Maxwell 黏弹应力历史、`rho_multiplier`、`nu_cbf`、`extdiag` 与无矩阵 Newton–MG（`pic_mode = :newton`）均已打通映射几何与圆环；映射几何上仍保留的限制（`:schur_cg`/`:lagged`、`symmetry = :x`、笛卡尔 y 方向的 AMR 策略）清单与理由见本章「限制与故障排查」。

## 离散

### 网格与空间

网格是 2:1 平衡四叉树。每个叶用 `(level, ix, iy)` 标记，相邻叶最多相差一级；加密把一个叶拆成四个，粗化把四个兄弟合回一个。默认算例把 `5 × 2` 个基础单元各均匀细分三次，得到均匀 level 3、共 640 个叶；`max_level = 7` 对应最细叶高 `1/(2*2^7) = 1/256`。

空间离散是 Taylor–Hood 元：速度取 `Q_p`，压力取 `Q_{p-1}`，默认 `p = 2`，即 `Q_2` 速度与 `Q_1` 压力。节点是参考正方形上的 Gauss–Legendre–Lobatto 点，单元基函数是这些节点上的 Lagrange 基，速度每方向 `p+1` 个节点、压力每方向 `p` 个。单元矩阵用 Gauss–Legendre 求积，每方向取 `p+2` 个点，这是过积分，能精确积分 `Q_p` 的质量矩阵与刚度矩阵。代码不做质量集中：质量矩阵按完整求积组装成一致矩阵，而不是对角阵。`p >= 2` 在空间构造时强制。

装配用到的叶度量、面法向、体积权重、`height`、重力与壁面参考量都来自几何层（`src/core/geometry_*.jl`）。盒子路径保持历史算术逐位不变；映射路径用解析 Jacobian、逆映射与面度量，几何身份（类型与全部形状参数）写入检查点配置，换一个几何续算会被拒绝。

### 悬挂节点与约束

粗叶面上存在细节点，即悬挂节点。它的取值由粗面 GLL 插值给出的迹决定，写成稀疏约束矩阵 `C`，自由行上是单位阵。系统按 `C^T*A*C` 组装并求解，其中 `A` 是未加约束的组装矩阵；这样对称性得以保留，对线性约束是精确的。边界值走同一个仿射映射；压力基准按上一节「边界条件」的规则处理。

### 时间推进

流场是准静态的：每步先用当前温度与流变解一次 Stokes 鞍点，再推进能量方程。能量方程用变步长 BDF2，第一步退化为后向 Euler：

$$
\frac{a}{\Delta t}\theta^{n+1}+\mathbf u\cdot\nabla\theta^{n+1}-\nabla^2\theta^{n+1}
= \frac{b}{\Delta t}\theta^{n}-\frac{c}{\Delta t}\theta^{n-1},
$$

$$
w = \frac{\Delta t}{\Delta t_{\mathrm{prev}}},
\qquad
a = \frac{2w+1}{1+w},
\qquad
b = 1+w,
\qquad
c = \frac{w^2}{1+w},
$$

第一步取 `a = b = 1/dt`、`c = 0`。参数卡取 `maxpic = 1`，即黏度滞后一步：一步之内唯一的流动求解使用步初温度，因此该步在黏度耦合上只有一阶精度，但结果完全确定。`maxpic > 1` 时步内做 Picard 迭代（`pic_tol` 判收敛、`pic_relax` 欠松弛、`pic_reject` 在贴限或残差变大时拒绝试步、`pic_adapt` 自适应松弛）；`pic_mode = :newton` 换成耦合残差上的阻尼 Newton–Krylov 求解并在失败时回退 Picard，现已支持 `linear = :direct`、`:mg`（无矩阵 `Kgeo`/`Kp` 切线 + 每步重建一次的 SPD Picard 多重网格与 Schur 预条件 + Eisenstat–Walker Choice 2 FGMRES，Fraters 等 2019；门禁 G304）与 `:auto`，并同时覆盖笛卡尔盒与映射几何（含 `PolarAnnulus`）以及 `eta_ref`、`eta_multiplier`、`rho_multiplier`、组分浮力与 `:flux`/`:robin` 热边界；仍拒绝参考态、可压缩动量项、`nu_cbf` 与非默认逐壁速度/牵引数据。

步长按 CFL 规则从当前速度与网格更新：

$$
\Delta t = \mathrm{CFL}\,\frac{h_{\min}}{|\mathbf u|_{\max}},
$$

其中 `h_min` 是最小叶高、`|u|_max` 是最大速度模。每步最多放大 5%、最多缩小 5%，除非触发硬 CFL 截断；步长限制在 `[dtmin, dtmax]` 内，第一步从 `dt0` 出发并立即切到 CFL 允许值。参数卡取 `cfl = 0.5`、`dt0 = 1e-6`、`dtmax = 5e-5`、`dtmin = 1e-9`。

### 熵黏性

振荡通过逐单元熵黏性压制，黏性项加到能量算子上，每个叶一个值：

$$
\nu_e = \frac{c_{ev}\,h_e^2 R}{\sigma},
\qquad
\nu_{\max} = c_{\max}|\mathbf u|\,h_e,
\qquad
\nu = \min(\nu_{\max},\nu_e),
$$

其中 `R` 是单元内 `theta` 方程残差的最大绝对值（`ev_alpha = 2` 时再乘以 `|T - <T>|`），`h_e = sqrt(2)*h` 是长度尺度，`sigma` 是熵残差的全局散布：对 `(T - <T>)^2` 在网格上取 `max(e_max - e_avg, e_avg - e_min)`，`|u|` 是单元内最大速度模，`c_ev`、`c_max` 对应参数 `ev`、`ev_cmax`。参数卡取 `ev = 0.11`、`ev_cmax = 0.052`、`ev_alpha = 2`，能量方程的对流形式取 `advection = :skew`。顶壁与底壁行上的熵黏性为零；最初两步以及任何变差为零时取 `nu = nu_max`。熵黏性场写入检查点，因为没有它就无法重建上一步的能量算子。

### 几何与映射的实现边界

盒子的几何、装配、诊断与检查点算术保持历史实现逐位不变；映射几何走另一套内核，两者由同一组接口分派。验证几何 `AffineBox` 与 `CurvedBox` 用制造解把映射后的 Stokes、能量、诊断、多重网格与 AMR 都钉到解析阶或舍入误差。参考态（`refstate`/EOS）、Maxwell 黏弹应力历史（含 `:exact` 精确矩阵指数共转）、`rho_multiplier`、`nu_cbf`、`extdiag`、无矩阵 Newton–MG（`pic_mode = :newton`）以及楔形 `side_thermal = :fixed` 均已打通映射几何；仍保留的映射几何限制在装配前拒绝：`:schur_cg`/`:lagged`、`symmetry = :x`、闭合环上的 `side_thermal = :fixed`，以及笛卡尔 y 方向的 AMR 策略。具体理由见本章「限制与故障排查」。

## 自适应网格

自适应在固定的叶数预算下做：标记、加密、粗化、场传递与壁面规则构成一个平衡周期，`amr_every` 步执行一次。

### 指示子

默认的加密指示子是温度异常的梯度在内部面上的跳变：

$$
I_K = \frac h2\sum_{F\subset\partial K}\int_F [\![\nabla\theta\cdot\mathbf n]\!]^2\,\mathrm ds,
$$

其中 `I_K` 是叶 `K` 的指示子，`h` 是叶高，`n` 是面法向，双方括号表示跨面跳变。左右两侧壁绝热，对指示子没有贡献；顶壁与底壁额外加一个单侧法向导数项，让热边界层得到分辨。

`amr_indicator` 选择指示子作用在哪个场上：`:theta`（默认）是上面这个温度异常场，`:velocity` 把同样的估计分别作用在两个速度分量上再相加，`:both` 把两个指示子各自按自己的总量归一化后相加：

$$
j_{\mathrm{both}} = j_\theta + \frac{\sum_K j_{\theta,K}}{\sum_K j_{v,K}}\,j_{v,K}.
$$

这样两个场都不会主导加密；静止时速度为零，`:both` 精确退化为 `:theta`。一组在成熟二维状态上的实测对比（10000 叶、同样的步长、参照解为 40000 叶的 `:theta` 解）显示：`:theta` 的 `Nu_bot` 相对误差是 1.10e-4、`:velocity` 是 1.01e-5，而体积平均温度分别是 1.75e-4 与 1.15e-4；精确壁面通量残差 `resid_A/Nu_top` 则是 `:theta` 更小（约 7e-4% 对 5e-3%）。差别来自细叶的位置：`:theta` 把 85% 的细叶放在壁面条带，`:velocity` 只放 3.6%，转而加密内部。所以选择取决于观测量，而不是给两种指示子排名；这个比较只覆盖一个状态、一个 Rayleigh 数和 43 步，没有理由时保持默认。

### 平衡策略

标记采用 Dörfler 策略：`refine_frac = 0.2` 指需要分辨的指示子总量占比，加密多少单元由指示子场自己决定。平衡周期还包含以下机制：

| 机制 | 参数 | 作用 |
|---|---|---|
| 粗化 | `coarsen_frac = 0.05` | Dörfler 份额从下方给出粗化阈值，同时每个周期释放的叶数上限是 `round(coarsen_frac*n)`。 |
| 配额交换 | `max_leaves = 10000` | 合并误差最小的合格四兄弟，腾出叶数给要加密的地方；`max_level = 7` 限制最深层级。 |
| 2:1 校验 | `amr_coarsen_gate = true` | 拒绝会导致一步之后又得撤销的合并；它同时是平衡策略的稳定机制。 |
| 迟滞 | `amr_hysteresis = 1` | 刚合并过的四兄弟不马上再拆开。 |
| 死区 | 固定为 0.5 | 粗化阈值取 `tau_h = min(tau_c, 0.5*tau_r)`。 |
| 壁面规则 | `wall_min_level = 5`、`wall_strip = 0.1` | 顶底壁条带内以及壁面行至少保持 level 5，之后再执行叶数上限。 |
| 场传递 | `transfer_mode = :nodal` | 网格变化时用节点插值搬运温度、速度、应力等场；`:l2` 是另一种投影传递。 |

`amr_passes` 控制每个周期里指示子、加密与场传递的轮数，默认 1。`symmetry = :x` 是给对称基准用的镜像闭合；默认算例取 `:none`。`initial_refine > 0` 在第一步之前对初值跑若干轮自适应。壁面规则存在的原因：单靠指示子时顶壁停留在 level 3 或 4，而内部已经到 level 5 或 6；这时逐点 `Nu_top` 与壁面加密后的值相差 1.2%，一致边界通量相差 9.6%。

**标准标记在最高层会停住。** Dörfler 标记定义在全体叶上；当预算或 `max_level` 使被标记的前缀全部落在最高层时，可加密的候选集为空，这一周期不会加密任何叶，网格可以连续许多周期完全不变。圆环演示卡在 `theta`/0.2、30 000 叶的旧设置上就出现过 28 帧逐字节相同的网格。这个现象是标准标记的性质，不是收敛：标准 Dörfler 没有「最高层回退」这一步。

### 最高层回退（opt-in）

求解器为此提供一个**可选**的回退，关键字是 `amr_cap_aware`。它只在标准标记完全停住时介入：当标准候选集为空、且标准 Dörfler 前缀全部位于 `max_level` 时，保持标记数量不变，用误差最高的可加密、未冷却叶一对一替换被截断的前缀（有效阈值取最低被标记误差，目标取被标记误差之和），随后门禁、配额交换和加密都使用这组有效标记。它要求 `amr_coarsen_gate = true`，并且记录在 `run_config` 里，所以续算不能悄悄打开或关闭它。

**它是推进用的回退，不是标准 Dörfler 性质。** deal.II、ASPECT 等成熟代码在最高层的做法是照常标记再截断，接受停滞；本实现选择在这种周期替换前缀，是为了让被 `max_level` 卡住的网格继续自适应。库默认关闭（`amr_cap_aware = false`），默认路径与历史轨迹逐位一致；所有随仓库发布的基准与盒子生产卡都不启用它。

圆环演示卡把回退作为自己这张卡的生产默认：`examples/annulus_realistic_demo.jl` 的 `theta` 指示子与 `refine_frac = 0.2` 是脚本默认值，生产命令再显式给 30 000 叶预算，`ANN_REAL_CAP_AWARE` 默认为真（可用 `ANN_REAL_CAP_AWARE=0` 关掉）。全窗口生产运行在 833 步到 `t = 1.200909e-4`、29 872 叶，43 个周期触发回退，图上那 28 帧冻结消失，除最后一对重复帧外没有连续相同的网格；这些数字记录在仓库的变更记录与伴生 JSON 里。**求解器关键字的默认值仍是 `false`**：演示卡打开它，不等于库默认打开它。

### 运行中的记录

`verbose = true` 时每个自适应周期打印一行 `AMR:`（节点数、叶数、最大面层级差、加密/粗化/合并计数）和一行 `balanced:`（粗化门禁与配额统计）；只有回退真正触发时才多打印一行 `cap-aware fallback:`。`frames/frame_meta.csv` 的 `leaves` 与 `nlev` 列是运行中途观察网格是否撞到叶数上限或层级上限的最直接方式。

## 线性求解器

每个时间步的 Stokes 鞍点由 `linear` 选择路径。两条生产路径是稀疏直接分解与无矩阵几何多重网格，`linear = :auto` 按鞍点规模和黏度对比在两者之间选择。`:schur_cg` 与 `:lagged` 是更早的路径，仍可选择，但不在映射几何与开壁组合的支持范围内。

### 直接路径

直接路径求解消去约束与边界值之后的约化鞍点：

$$
K_{\mathrm{red}}\,\mathbf u + B^{\mathsf T}p = \mathbf f,
\qquad
B_s\,\mathbf u = 0,
$$

`K_red` 是约化速度矩阵，`B^T` 是梯度、`B_s` 是散度，2×2 块结构中的压力-压力零块就是鞍点结构的来源。分解用 UMFPACK，并检查真正的约化残差。壁面加密后的自由滑移四叉树会让无平移分解失稳，因此这条路径采用平移阶梯：相对对角平移依次取 1e-12、1e-10、1e-8；若没有一级满足接受容差，就以最好的那级为预条件，对无平移算子做若干步 GMRES 迭代精化。另有两级更小的平移 1e-14 与 1e-13：当无平移分解已经完全丢掉解时先试这两级，阶梯与精化都失败、该步即将中止前再作为最后手段试一次。`stokes_scaling = :equilibrated` 先尝试对称平衡 `S -> D*S*D`，把接近零的压力模态抬到舍入误差之上，只在本来会进入阶梯的那些求解上生效。直接路径是唯一逐位可复现的路径，且 UMFPACK 是串行的。

### 多重网格路径

多重网格路径用 flexible GMRES 配块三角预条件：速度块用几何 V 循环，逐层按约 1.5 倍的尺度粗化，采用阻尼 Jacobi 光滑，各层算子由叶局部的无矩阵 apply 构建；压力 Schur 补用三因子 w-BFBT 近似（`S1^{-1} S2 S1^{-1}`，低对比度时退回质量矩阵逆）。FGMRES 每 100 次重启、总上限 500 次，按真正的约化鞍点残差对 `mg_tol` 判断收敛。参数卡显式传 `mg_tol = 1e-8`，比它的 `stokes_tol = 1e-3` 低五个数量级；库默认是 1e-10。`mg_threads` 控制 V 循环的线程数，库默认 1；`linear = :auto` 选中多重网格时会强制 `mg_operator = :matrixfree` 并把 `mg_threads` 设为 `min(8, Threads.nthreads())`。

### auto 规则

`linear = :auto` 在组装之前根据当前鞍点的两个属性决定路径：鞍点自由度 `N = 2*Nu + Np`（速度与压力未知量总数），以及本次求解实际使用的黏度场的对比度（在固定的 `33 × 33` 网格上采样 `max(eta)/min(eta)`）。

| 条件 | 选择 |
|---|---|
| `N >= 20 000` | 多重网格，无论黏度对比多大。 |
| 黏度对比不超过 100，且 `N >= 2 000` | 多重网格。 |
| 其余情况 | 直接路径；它也是逐位路径，所以平局归它。 |

选中多重网格后，如果这次求解超过 `stokes_tol` 或抛出异常，同一次求解会改走直接路径并记入 `LAST_AUTO_FALLBACK`，运行继续；计数打在每步日志与 `DONE` 行的 `auto_fallbacks` 里。显式指定 `linear = :mg` 没有这层保护，失败就是失败。默认算例的两个生产状态都超过 20 000 个鞍点自由度，所以新运行都解析到多重网格。

### 复现性

逐位复现需要显式固定 `linear = :direct`，并保持相同的提交、Julia 版本、BLAS 与线程数。`auto` 解析到直接路径时与显式直接路径逐位相同，但 `auto` 也可能解析到多重网格；多重网格的线程化 V 循环与其串行版本逐位相同，但整个多重网格解与直接解只在残差容差内一致（映射几何上实测相对差约 1e-9）。时间推进本身没有随机性，自适应与场传递也是确定性的，所以同一配置在同一环境下可重复；换机器、换 BLAS 或换线程数则不保证。

## 参数参考

本节是查表用的参考：参数卡环境变量、驱动关键字、参数卡物理字段与运行模式各一张表。完整签名与逐参数语义在 `run_semquad_simulation` 的 docstring（`src/driver/api.jl`）和 `Params` 的字段注释（`src/physics/params_types.jl`）里。

### 参数卡环境变量

下表由 `examples/case_realistic_2d.jl` 读取。第二列是参数卡默认值；逐壁边界条件的四个变量只列默认值，语义见上一章「边界条件」。

| 变量 | 默认值 | 作用 |
|---|---|---|
| `CASE_OUT` | `out_julia/case_realistic` | 输出根目录，运行产生的全部文件都在它下面。 |
| `CASE_STEPS` | 0 | 步数上限，与绝对步号比较；取 0 表示用模式默认值。 |
| `CASE_FRAME` | 0 | 帧间隔（步）；取 0 表示 5。 |
| `CASE_LX`、`CASE_CX`、`CASE_CY` | 2.5、5、2 | 盒宽与两个方向的基础单元数；必须保持 `CASE_LX/CASE_CX = 1/CASE_CY`，否则叶不再是正方形。 |
| `CASE_MAXLEV` | 7 | 四叉树最大层级。 |
| `CASE_MAXLEAVES` | 10 000 | 叶数硬上限，每个自适应周期之后执行。 |
| `CASE_RA` | `1e5` | Rayleigh 数。 |
| `CASE_DT0`、`CASE_DTMAX`、`CASE_DTMIN` | `1e-6`、`5e-5`、`1e-9` | 初始步长与步长上下界。 |
| `CASE_ETA_MIN`、`CASE_ETA_MAX` | `1e-4`、`1e4` | 黏度的绝对上下界，以定律单位给出，在 `eta_ref` 归一化之前施加。 |
| `CASE_ETA_REF` | 1.0 | Rayleigh 数定义所用的参考黏度。 |
| `CASE_COMP_AD`、`CASE_COMP_AS` | 参数卡字面量 | 复合律两个分支的前因子；换 `Ra` 时按 `Ra/Ra_new` 缩放。 |
| `CASE_COMP_ED`、`CASE_COMP_ES` | 12.0、17.0 | 两个分支的活化能；与一对系数一起改时是另一张材料卡。 |
| `CASE_SHEAR_MODULUS` | 空（=0，关闭） | Maxwell 剪切模量 `G`。 |
| `CASE_LATENT` | `per_phase` | 潜热模式：逐相变，或历史兼容的 `global`。 |
| `CASE_COARSEN` | 0.05 | 粗化配额，见上一章「自适应网格」。 |
| `CASE_WALLMIN`、`CASE_WALLSTRIP` | 5、0.1 | 壁面条带的最小层级与宽度；`CASE_WALLMIN=0` 关闭壁面规则。 |
| `CASE_AMR_GATE` | 1 | 2:1 粗化预检开关（0/1）。 |
| `CASE_HYST` | 1 | 迟滞长度，以自适应周期计。 |
| `CASE_SYMMETRY` | `none` | 自适应各轮的 `x` 镜像闭合（`none` 或 `x`）。 |
| `CASE_INDICATOR` | `theta` | 加密指示子作用的场（`theta`、`velocity`、`both`）。 |
| `CASE_LINEAR` | `auto` | 线性求解器（`auto`、`direct`、`mg`、`schur_cg`、`lagged`）。 |
| `CASE_STOKES_SCALING` | `none` | 直接鞍点的平衡开关（`none`、`equilibrated`）。 |
| `CASE_EV` | 0.11 | 熵黏性系数。 |
| `CASE_WALL_BC` | 空（全部 `same`） | 逐壁速度条件，四元组。 |
| `CASE_WALL_UN`、`CASE_WALL_T`、`CASE_WALL_TN` | 空（全部 `nothing`） | 逐壁法向速度、切向牵引、法向牵引，常量四元组。 |
| `CASE_EXTDIAG` | 0 | 追加精确能量恒等式残差 `resid_A` 列；因为改变列数，只接受全新的输出目录。 |

`H` 是参数卡里的字面常量 `HHEAT = 10`，`p`、`amr_every`、`stokes_tol`、`mg_tol` 等也在脚本里固定，没有环境变量。

### 驱动关键字

“默认”列是库的默认值，“参数卡”列是 `examples/case_realistic_2d.jl` 传入的值。

| 关键字 | 默认 | 参数卡 | 作用 |
|---|---|---|---|
| `geom` | `CartesianBox(qt)` | 盒子 | 几何；`:annulus` 用后面的形状关键字构造圆环，也可以直接传 `AbstractGeometry`。 |
| `annulus_R0`、`annulus_R1` | 1.22、2.22 | 不用 | 内、外半径；要求间隙为 1。 |
| `annulus_Phi`、`annulus_seam` | `0.5*pi`、`:wall` | 不用 | 角向范围与接缝类型；闭合环用 `2*pi` 与 `:periodic`。 |
| `annulus_ic` | `:none` | 不用 | 圆环初值：`:none`、`:firedrake`、`:aspect`。 |
| `p` | 2 | 2 | 多项式阶：速度 `Q_p`、压力 `Q_{p-1}`。 |
| `maxsteps`、`tstop` | 10000、`1e-3` | 模式值、`Inf` | 停止的绝对步号与时间。 |
| `dt0`、`dtmax`、`dtmin`、`dt_growth` | `1e-4`、`Inf`、`1e-14`、1.05 | `1e-6`、`5e-5`、`1e-9`、1.05 | 步长及其上下界、增长因子。 |
| `cfl` | 0 | 0.5 | 步长更新所用 CFL 数；取 0 表示把 `dt` 冻结在 `dt0`。 |
| `amr_every` | 0 | 5 | 两次自适应之间的步数；取 0 冻结网格。 |
| `amr_passes` | 1 | 默认 | 每个自适应周期里指示子、加密与场传递的轮数。 |
| `initial_refine`、`theta_ic` | 0、`nothing` | 0、`nothing` | 第一步之前在初值上做的自适应轮数，以及加密后重新采样的解析初值。 |
| `refine_frac`、`coarsen_frac` | 0.2、0.0 | 0.2、0.05 | Dörfler 标记份额与粗化配额。 |
| `max_leaves`、`max_level` | 无上限 | 10000、7 | 叶数上限与深度上限。 |
| `wall_min_level`、`wall_strip` | 0、0.1 | 5、0.1 | 壁面规则；`wall_min_level = 0` 关闭。 |
| `symmetry`、`transfer_mode` | `:none`、`:nodal` | `:none`、`:nodal` | 镜像闭合与场传递方式。 |
| `amr_hysteresis`、`amr_coarsen_gate` | 1、true | 1、true | 迟滞长度与 2:1 粗化预检。 |
| `amr_cap_aware` | false | false（未传） | opt-in 的最高层回退，见「自适应网格」。 |
| `amr_indicator` | `:theta` | `:theta` | 指示子作用的场。 |
| `hotspot_weight`、`hotspot_frac`、`hotspot_min_level`、`hotspot_mode`、`hotspot_zmin` | 0、0.5、0、`:theta`、0 | 关闭 | 热点加密规则。 |
| `top_wall_level`、`top_wall_frac` | 0、0.5 | 关闭 | 顶壁加密规则。 |
| `zero_side_eta`、`side_strip` | false、0.05 | 默认 | 侧墙条带的黏度清零。 |
| `advection` | `:galerkin` | `:skew` | 能量方程的对流离散形式。 |
| `ev`、`ev_cmax`、`ev_alpha` | 0、0.052、2 | 0.11、0.052、2 | 熵黏性；`ev = 0` 关闭。 |
| `maxpic`、`pic_tol`、`pic_relax`、`pic_mode` | 1、`1e-6`、1.0、`:picard` | 相同 | 步内非线性迭代，见「离散」。 |
| `pic_reject`、`pic_reject_clamp`、`pic_reject_res`、`pic_reject_max` | false、0.25、10、4 | 默认 | 拒绝一次 Picard 试步并用减半的松弛重做。 |
| `pic_adapt`、`pic_relax_min`、`pic_eta_relax`、`pic_u_relax` | false、0.05、1.0、1.0 | 默认 | Picard 松弛自适应、应变率平均与速度欠松弛。 |
| `pic_div_window`、`pic_div_factor` | 0、10 | 默认 | Picard 循环的散度检测器。 |
| `newton_maxit`、`newton_krylov`、`newton_restart`、`newton_ls`、`newton_geo_safety` | 15、80、30、8、0 | 默认 | Newton 控制项；`pic_mode = :picard` 时不起作用。 |
| `linear` | `:auto` | `:auto` | 线性求解器，见上一章。 |
| `stokes_tol` | `Inf` | `1e-3` | 真正残差超过它就中止该步；也是 `auto` 回退与直接路径的接受容差。 |
| `stokes_scaling` | `:none` | `:none` | 直接鞍点的平衡开关。 |
| `schur_maxiter`、`schur_precond` | 200、`:mass` | 默认 | `:schur_cg` 的迭代上限与预条件。 |
| `mg_tol`、`mg_threads` | `1e-10`、1 | `1e-8`、1（`auto` 选中多重网格时取 `min(8, nthreads)`） | 多重网格的外层容差与线程数。 |
| `mg_operator`、`mg_vel_solver` | `:matrixfree`、`:vcycle` | 相同 | 多重网格的几何形式与速度求解器。 |
| `mg_smoothing`、`mg_omega` | `:auto`、`nothing` | 默认 | V 循环的光滑调度与阻尼因子。 |
| `mg_pressure_eta_tol` | 1.0 | 默认 | 压力块缓存的重建阈值。 |
| `mass_form` | `:anelastic` | `:boussinesq` | 质量守恒形式。 |
| `phases`、`latent_scheme` | `[]`、`:implicit` | 两个相变、`:implicit` | 相变与潜热耦合；`maxpic = 1` 时两种格式结果相同。 |
| `weak_chi0` | 0 | 0 | 初始应变弱化场；只有设置了弱化参数时才起作用。 |
| `nu_cbf`、`extdiag` | false、false | false、`CASE_EXTDIAG` | 一致边界通量的 Nusselt 对，以及 `resid_A` 历史列。 |
| `nu_undefined` | `:refuse` | `:refuse`（盒子卡不传） | 圆环上逐壁 Nu 对按构造无定义时的处理：拒绝，或填 `NaN`。 |
| `corotation_guard`、`regime_report` | true、true | 默认 | Maxwell 共转适用范围与黏度区域报告；`shear_modulus = 0` 时不采样、不打印。 |
| `eta_ref_scale` | `nothing` | 参数卡的尺度组 | `eta_ref` 报告所用的尺度组，给出后打印以 Pa s 计的 `eta_0`。 |
| `restart_from`、`restart_physics` | `""`、`:refuse` | 取决于模式 | 从哪个检查点重启，以及物理参数变化时的续算协议。 |
| `checkpoint_path`、`checkpoint_every` | `""`、0 | 模式路径、200 | 检查点的写入位置与间隔。 |
| `checkpoint_meta`、`callback`、`verbose`、`profile_steps` | 空、`nothing`、false、false | 参数卡元数据、帧写入器、true、false | 检查点元数据、步钩子、逐步输出、逐步计时。 |
| `pic_diag` | false | false | Picard 诊断输出。 |
| `tavg_start`、`steady_tol`、`steady_window`、`steady_vrms`、`tmin` | `Inf`、`Inf`、5、false、0 | 默认 | 时间平均窗口与稳态停止判据；圆环基准卡把 `steady_vrms` 设为 true。 |
| `cfl_tol` | `Inf` | `Inf` | 壁面 CFL 中止保护。 |

`run_semquad_simulation` 返回 `theta`、`t`、`steps`、`history`、`history_extra`、`qt`、`ss`、`ux`、`uz`、`pv`、`avg`、`weak`、`chi`、`chi_prev`，以及 Maxwell 应力历史的 `txx`、`tyy`、`txy`（`shear_modulus = 0` 时为 `nothing`）。`history` 每实际跑一步记一行；`history_extra` 命名固定 18 列之后追加的列。

### 参数卡物理字段

`make_params()` 显式设置下列字段，其余 `Params` 字段保持库默认。表中列出参数卡取值与含义；物理背景见本章「控制方程」。

| 字段 | 参数卡取值 | 含义 |
|---|---|---|
| `comp_Tcut` | 0（关闭） | 复合律绝对温度的下限。 |
| `yield_c`、`yield_taumax`、`yield_phi` | `Inf`、`Inf`、0 | 关闭 Drucker–Prager 屈服。 |
| `yield_c_grad`、`yield_mu_grad` | 0、0 | 关闭屈服面的深度依赖。 |
| `weak_f`、`weak_eps_ref` | 1、0 | 关闭应变弱化。 |
| `rho_heating`、`rho_cp` | false、false | 关闭密度加权加热与质量项。 |
| `side_thermal`、`Twall_left`、`Twall_right` | `:insulating`、0、0 | 侧壁绝热；`:fixed` 时两侧壁固定为给定物理温度。 |
| `Twall_top`、`Twall_bot` | 0、1 | 顶壁与底壁温度；温度异常在顶壁取 `Twall_top - Tbar(1)`。 |
| `H_half_life` | `Inf` | 放射性生热保持恒定。 |
| `Di`、`heating_adiabatic`、`heating_dissipation` | 0、false、false | 关闭耗散加热与绝热加热。 |
| `refstate`、`deviatoric` | `nothing`、false | 不使用参考态，不做偏量投影。 |
| `bc`、`wall_bc`、`wall_un`、`wall_t`、`wall_tn` | `:free`；逐壁字段来自 `CASE_WALL_*` | 四壁自由滑移，逐壁覆盖见「边界条件」。 |
| `latent_mode`、`latent_L` | `:per_phase`、0.11 | 逐相变潜热；`latent_L` 只在 `:global` 模式使用。 |
| `shear_modulus`、`maxwell_corotation` | 0（关闭）、`:linear` | Maxwell 剪切模量 `G` 及共转积分模式（`:linear` 一阶线性化或 `:exact` 精确 2×2 矩阵指数）。 |
| `eta_law`、`comp_rule` | `:composite`、`:isostress` | 扩散–位错复合流变与等应力组合。 |
| `comp_Ad`、`comp_As`、`comp_Ed`、`comp_Es`、`comp_n`、`eta_T0`、`comp_eps_min` | 见「流变」 | 复合律参数。 |
| `eta_min`、`eta_max` | `1e-4`、`1e4` | 黏度绝对上下界。 |
| `eta_ref` | 1.0 | Rayleigh 数参考黏度。 |

`:composite` 拒绝 Drucker–Prager 屈服面；`:tosi` 自带塑性分支，因此拒绝 `yield_*`；`:arrhenius` 与 `:composite` 要求 `eta_T0 > 0`，且 `:expT` 要求 `deta_T > 0`。

### 运行模式

| 模式 | 默认步数 | 作用 |
|---|---|---|
| `smoke` | 10 | 完整参数卡跑十步，检查整条链路；不写检查点。 |
| `short` | 150 | 稳定性检查，写 `short.h5`。 |
| `spinup` | 10 000 | 打开自适应的生产预积分，写 `spinup.h5`。 |
| `freeze <ckpt>` | 20 000 | 把检查点的 `amr_every` 改写为 0，在冻结网格上继续，写 `frozen.h5`。 |
| `wallrefine <ckpt>` | 2 000 | 换一套壁面参数并加密壁面条带后续算，写 `resume.h5`。 |
| `resume <ckpt>` | 2 000 | 带自适应续算，写 `resume.h5`。 |
| `symseed <ckpt>` | 不跑 | 复制检查点，只改写 `CASE_SYMMETRY` 一个字符串，供下一段续算。 |

步数上限由 `CASE_STEPS` 覆盖。种子模式只复制检查点并改写下一阶段要变的那条配置字符串，源检查点不会被修改。

## 输出

所有文件都写在 `CASE_OUT` 下。目录由程序创建；只有要用 shell 重定向把日志写进该目录时，才需要它事先存在。

### 标准输出与日志

`run.log` 不是程序创建的文件，而是 stdout 与 stderr 的 shell 重定向。内容包括四行头部、每步一行 `step` 记录和一行 `Picard` 迭代信息（`verbose = true` 时）、每个自适应周期的 AMR 记录、每 100 步一行参数卡回调的进度，以及最后两行：

```text
[case] DONE mode=spinup steps=2000 t=<t> wall=<s> s (<s> s/step) linear=auto scaled=0 auto_fallbacks=0
[case] final: Nu_top=<v> Nu_bot=<v> Vrms=<v> meanT=<v> closure=<v> leaves=<n> N=<n>
```

`DONE` 行里的 `scaled` 是直接鞍点平衡生效的次数，`auto_fallbacks` 是 `:auto` 改走直接路径的次数。stdout 是块缓冲的，回调每 100 步刷新一次，所以重定向出来的日志最多滞后 100 步；错误写 stderr，不缓冲，会立即出现在日志里。

### history.csv

运行返回时一次写出，每实际跑一步一行；运行期间这个文件不存在。表头固定 18 列，有潜热的运行再追加 `closure_nolatent`，`nu_cbf` 与 `extdiag` 还会各自追加列：

```text
t,dt,Nu_top,Nu_bot,Vrms,meanT,N,leaves,div_max,hmin,umax,cfl,closure,usrms_surf,umax_surf,W,U,balance
```

| 列 | 含义 |
|---|---|
| `t`、`dt` | 步末的无量纲时间与刚走过的步长。 |
| `Nu_top`、`Nu_bot` | 壁面 Nusselt 数，定义见「控制方程」。 |
| `Vrms` | 速度模的体积均方根。 |
| `meanT` | 完整温度 `Tbar + theta` 的体积平均。 |
| `N`、`leaves` | 标量空间节点数与四叉树叶数。 |
| `div_max` | GLL 节点上速度散度的最大逐点绝对值。 |
| `hmin`、`umax` | 最小叶高与最大速度模。 |
| `cfl` | 该步的 `umax*dt/hmin`。 |
| `closure` | 在瞬态状态下评估的稳态通量平衡残差，读作焓的变化率加记账项，不是热流误差；有潜热时再含潜热项。 |
| `usrms_surf`、`umax_surf` | 顶壁上速度模的均方根与最大值。 |
| `W`、`U` | 浮力功与黏性耗散的体积平均，`W = <rho*T*u_y>`、`U = <2*eta*eps:eps>`。 |
| `balance` | `(Ra*W - U)/max(abs(Ra*W), abs(U))`，力学平衡的相对残差。 |
| `closure_nolatent` | 去掉潜热项后的 `closure`；只有相变潜热生效时才存在这一列。 |

`CASE_EXTDIAG=1` 会追加 `resid_A`：所引用的逐点 Nusselt 数与格式能量恒等式之间的精确残差，按单位面积计，对时间步的一致边界通量为零、对逐点族为 `O(h)`。`nu_cbf = true` 会追加一致边界通量的一对 Nusselt 数 `Nu_cbf_top` 与 `Nu_cbf_bot`。两项可以同时打开；在默认卡上把这两项都打开时，追加列依次是 `closure_nolatent`、`Nu_cbf_top`、`Nu_cbf_bot`、`resid_A`。

### 帧文件

每 `CASE_FRAME` 步存一帧，并错开每个自适应周期的第一步：自适应那一轮会把速度清零，如果在自适应步上写帧，得到的是零速度和没有意义的 Nusselt 数。最后一帧总会补上。

| 文件 | 内容 |
|---|---|
| `frames/frame_NNNNN_T.bin` | 完整温度 `Tbar + theta`，256 × 256 网格，小端 Float64，512 KB。 |
| `frames/frame_NNNNN_mesh.csv` | 每个叶一行，按叶序排列，列为 `level, x0, y0, h`，17 位有效数字。 |
| `frames/frame_NNNNN_eta.bin` | 每个速度节点一个单精度值，为 `log10(eta/eta_ref)`，供渲染器使用。 |
| `frames/frame_NNNNN_speed.bin` | 每个速度节点一个单精度速度模。 |
| `frames/frame_NNNNN_nodes.bin` | 每个速度节点两个单精度值，先 `x` 后 `y`。 |
| `frames/frame_meta.csv` | 追加式元数据，每帧一行。 |

`T.bin` 的 `x` 变化最快、然后 `y`；在 numpy 里是 `np.fromfile(path).reshape(256, 256)`，`A[j, i]` 是 `(x_i, y_j)` 处的值，画图时用 `origin="lower"`。`frame_meta.csv` 的列是

```text
frame,step,t,dt,N,leaves,nlev,Tmin,Tmax,Tmean,Nu_top,Nu_bot,Vrms,umax,eta_min,eta_max,eta_clip_frac,wall_s,ng
```

其中 `nlev` 是不同层级的个数，`eta_min`、`eta_max` 与 `eta_clip_frac` 是归一化黏度场的范围与贴限速度节点比例，`wall_s` 是写帧器构造至今的秒数。

### 检查点文件

单个 HDF5 文件，每 `checkpoint_every` 步写一次，结束时再写一次，始终写到同一路径（`$CASE_OUT/spinup.h5`、`frozen.h5`、`resume.h5` 等）。内容见下一章「重启与 checkpoint」。

### ParaView 可视化导出（VTU / PVD / HDF5+XDMF）与 TOML 参数卡

求解器内置面向 ParaView、VisIt 与 PyVista 的标准格式导出（同时支持盒子、2:1 平衡 AMR 网格与弯曲周期 `PolarAnnulus` 圆环）以及声明式 TOML 参数卡（基于 Julia 标准库 `TOML` 与 `Base64`，零新增第三方依赖）：

- `export_vtu(path, sq; fields, vectors, cell_fields, p_field, sp, mode=:auto, encoding=:binary)`、`export_vtp(path, swarm)`、`export_vtu_dg(path, dg, sq)` 与 `export_vtu_tracers(path, swarm)`：写出标准 VTK XML `.vtu`（支持 `Q_p`、`SemDGP` 与 DG-SEM 场）及 `.vtp` 粒子云文件。
- `export_pvd(path, entries)`：写出 ParaView `.pvd` 时间序列索引。
- `export_xdmf(h5_path, xdmf_path, sq; ...)` 与 `export_xdmf_series(xdmf_path, snapshots)`：写出 C 序布局 `(N, 3)` / `(ncells, k)` 的 HDF5 重数据与 XDMF v2.0（`Quadrilateral_9`/`Quadrilateral`）轻量 XML，支持跨 AMR 网格变化的时间序列。
- `parse_toml_card`、`load_toml_card`、`save_toml_card` 与 `make_card_mesh`：提供严格校验的声明式 TOML 参数卡（`TOML_CARD_SCHEMA_VERSION = 1`），覆盖 `[meta]`、`[geometry]`（含 `AxisymmetricShell`、`FreeSurfaceBox`、`FreeSurfaceAnnulus`）、`[mesh]`（含 `pressure = "discontinuous"`）、`[scales]`、`[physics]`、`[rheology]`（含 Peierls、VEP、晶粒尺寸）、`[tosi]`、`[refstate]`、`[[phases]]`、`[material_model]`、`[[materials]]`、`[free_surface]`、`[driver]`（含 `assemble_threads`/`tracer_threads`/`dg_threads`）、`[amr]`（含 `amr_indicator = "composite"` / `amr_weights`）、`[tracers]`、`[dg_fields]` 与 `[comp_ev]`，未知键直接报错并支持往返序列化。

## 重启与 checkpoint

### 检查点内容

检查点保存把轨迹接下去所需的全部状态：

| 内容 | 形状 |
|---|---|
| `leaves` | `3 × nleaves` Int32：每个叶的 level、ix、iy，已排序。 |
| `theta`、`theta_prev` | 标量节点上的两个 BDF2 温度层。 |
| `ux`、`uz`、`pv` | 速度与压力。 |
| `ev` | 可选，每个叶一个熵黏性值。 |
| `weak`、`weak_prev` | 可选，两个层的应变弱化场。 |
| `txx`、`tyy`、`txy` | 可选，三个 Maxwell 偏应力分量；`shear_modulus = 0` 时不存在。 |
| `cooldown_no_refine`、`cooldown_no_coarsen` | 可选，平衡循环的迟滞状态。 |
| `tracer_x`、`tracer_y`、`tracer_C`、`tracer_names`（及可选 `tracer_chi`、`tracer_txx`/`tracer_tyy`/`tracer_txy`） | 可选，拉格朗日 PIC 示踪粒子坐标、组分矩阵、名称及粒子携带塑性应变/Maxwell 应力历史；`tracers !== nothing` 时写出。 |
| `fs_xs`、`fs_top_h`、`fs_bot_h` | 可选，ALE 自由表面（`FreeSurfaceBox`/`FreeSurfaceAnnulus`）样条节点与顶/底面高程。 |
| `dg_vals`、`dg_names`、`dg_bounds` / `comp_ev`、`comp_ev_prev` | 可选，欧拉 DG-SEM 或 CG-EV 组分场。 |
| `grain_size`、`grain_size_prev` | 可选，两个 BDF2 层的古瓦特计晶粒尺寸场。 |
| 属性 | `format_version`、`quast_version`、`t`、`dt`、`dt_prev`、`step`、`p`、`maxlevel`、`nx0`、`ny0`、`Lx`、`seam`、`cooldown_cycle`、`velocity_stale`、`fs_*`、`T_cmb`、`q_cmb_prev`、`melt_extracted`、自由格式元数据，以及 `config`：影响轨迹的设置，写成按换行分隔的 `key=value` 字符串。 |

`velocity_stale` 标记最后一步是自适应步的收尾检查点：里面存的速度只是诊断性重解，重启时会被清零。`restart_from` 会在第一步之前用检查点内容替换网格、`p` 和初始状态；`checkpoint_path` 让续算写到自己的文件；`maxsteps` 与 `tstop` 始终按绝对量解释。

**容器格式版本与迁移策略。** `CHECKPOINT_FORMAT_VERSION`（当前为 `2`，以 HDF5 根属性 `format_version` 写出，并附带信息性的 `quast_version` 属性）用于给磁盘 HDF5 容器结构做版本标记，与写在 `config` 中标识物理方程语义的 `physics_revision` 相互独立。未携带 `format_version` 的历史检查点会被 `load_semquad_state` 透明识别为版本 `1` 并保持逐位一致续算，返回值中的 `format_version` 字段记录实际读出的版本号。格式演进采用只增不破原则；若遇到更高未知版本（`format_version > CHECKPOINT_FORMAT_VERSION`）、非法版本号或缺失必需数据集/属性的文件，读取器会直接抛出 `ArgumentError` 拒绝，而不会静默误读。

### 配置守卫

驱动把检查点里的 `config` 与本次调用的设置逐键比较，只要有一项不同就拒绝启动，并在错误信息里逐行列出 `键: checkpoint=..., current=...`。错误样例与处理步骤见[快速开始](quickstart.md#出问题时)。

参与比较的是会影响轨迹的那些键：

- **数值与轨迹**：自适应节奏、各轮设置、份额、叶数上限、层级上限、壁面规则、热点与顶壁规则、对称、传递模式、迟滞与粗化门禁、`cap_aware`；对流形式、熵黏性；`maxpic`、`pic_tol`、`pic_relax`、`pic_mode`、`pic_reject`；`cfl`、`dtmax`、`dtmin`；`mass_form`、`deviatoric`；`stokes_scaling`；`latent_scheme`；`geometry`。
- **物理参数值**：`Ra`、`H`、加热与参考态开关、流变定律及其全部参数、黏度上下界、`eta_ref`、边界条件与逐壁数据标记、壁温与侧壁热条件、屈服与弱化参数、`shear_modulus`、相变列表与潜热、参考态参数。

`run_config` 里没有的求解器设置不参与比较，可以在续算时更换：`linear`、`stokes_tol`、`mg_tol`、`mg_threads`、`schur_*`、`dt0`、`dt_growth`、`initial_refine`、检查点节奏、`verbose`、`callback`。网格与 `p` 从文件恢复，迟滞状态也随之恢复。

比较以检查点里的键为准迭代，所以比检查点更晚出现的键不参与比较。`stokes_scaling` 有明确默认值：缺这个键的文件按 `none` 读取，给这类轨迹打开该选项会被拒绝；`geometry` 缺键的文件按盒子读取，映射几何不能续一个没有几何记录的盒子状态。

### 物理参数的续算协议

数值或轨迹设置不同永远拒绝；**物理参数值**不同是另一类：默认 `restart_physics = :refuse` 拒绝并列出每个不同的键，因为检查点里的状态是由检查点的方程产生的，换方程续算等于换了问题。要显式继续，传 `restart_physics = :allow`：驱动警告一次并列出差异，然后把第一个续算步的 `dt` 重置为 `dt0`（检查点的 `dt` 是按旧流动的 CFL 定的，继承到更强的物理里会失稳），其余 BDF2 历史保留。这个协议不覆盖数值设置、几何与物理版本，那三类在任何模式下都拒绝。参数卡的模式没有暴露这个关键字，需要从库调用或自己写脚本续算。

### 种子模式

检查点里某条配置字符串确实需要改时，用种子模式复制检查点并只改写冲突的字符串：`freeze` 只把 `amr_every` 改成 0；`symseed` 只改写 `symmetry`；`wallrefine` 改写 `wall_min_level`、`wall_strip`、`max_leaves`、`ev`、`symmetry` 五个键，并真的把壁面条带加密到新层级、把叶数预算重新分配。源检查点始终不被修改；种子写好后用打印出的路径续算，续算时把 `CASE_SYMMETRY` 等值设成与种子一致。

### 物理版本标记

`physics_revision` 是物理代码的属性，而不是某个参数的取值：驱动一律拒绝在另一个 revision 下写出的检查点；没有这个标记的旧文件会在警告后续算，警告里说明该文件是否带有 Maxwell 应力历史——这是版本变更唯一可能影响的状态。

## 线程与内存

### 线程

用 `--threads=N` 启动 Julia。单节点多线程可加速无矩阵 V 循环（`mg_threads`，`linear = :auto` 自动设为 `min(8, Threads.nthreads())`）、无矩阵 `Kgeo`/`Kgeo'` 与能量/黏度装配（`assemble_threads`）、PIC 示踪粒子平流/定位/历史更新/投影（`tracer_threads`）以及 DG-SEM 平流（`dg_threads`），且均与串行运行保持确定性逐位一致（门禁 `G315`）。直接分解在任何情况下都是串行的 UMFPACK，显式指定 `linear = :mg` 时 `mg_threads` 保持为 1，单线程时 `auto` 会警告一次并串行运行。

实测线程收益：八线程下完整求解相对单线程的加速是 1.30 到 1.42 倍，V 循环本身是 1.77 到 2.05 倍；差值来自外迭代中串行的部分。需要逐位可复现时固定用 `linear = :direct`，并保持相同的线程数。

**并发参数扫描（`SolverContext`）。** 若要在同一 Julia 进程内用 `Threads.@spawn` 并发运行多个独立算例（如跨 Rayleigh 数或流变参数的批量扫描），为每个任务创建独立的 `SolverContext()`：向 `run_semquad_simulation` 传入 `context = SolverContext()`，或用 `with_solver_context(ctx) do ... end` 包裹底层求解调用。全部 59 项内部缓存、工作区与诊断计数器均按上下文隔离（`current_context()`、`reset_solver_context!`），并发任务不共享可变全局状态，且结果与串行运行逐位一致；未启用自定义上下文时直接走 `DEFAULT_CONTEXT` 零开销快路径。

### 内存

生产状态下（10 000 叶上限）的实测进程峰值常驻内存：八线程多重网格路径约 1.3 GB，直接分解约 2.4 GB；两者都包含 Julia 运行时和已加载的状态。默认运行应预留 2 GB 空闲内存，固定直接路径时预留 3 GB。多重网格路径除了更省内存，在默认卡上也是更快的路径（同一次 A/B 中 500 步的干净步时约 2.8 s 对 4.4 s；这里的「干净」指不写帧，带帧与自适应的整段平均更高）。

### 磁盘

磁盘几乎全被帧吃掉。一个检查点约 2 MB（生产规模的 10 000 叶状态），`history.csv` 每步一行，日志很小；两千步按默认节奏写 401 帧，帧文件总量随树规模和层级分布变化，是长时间运行前要预算的主要部分。

## 限制与故障排查

### 方法本身的限制

能力边界（三维、三维球壳、分布式 MPI 等）的唯一清单在[验证](validation.md#适用范围与限制)的「这个求解器不能做什么」一节。本节只讲这套离散与实现自身的数值限制，每条只给结论和归属章节：

- **基准证据对应固定网格。** 收敛阶梯与跨代码对照用的是固定非自适应树；自适应改变的是分辨率分布，没有对基准答案做过已发表的敏感性研究。引用自适应结果时先做一次分辨率检查。
- **名义 Ra 不是内部 Ra。** 材料黏度跨越多个数量级，`Ra = 1e5` 描述标定点，引用时必须带上 `Ra_interior` 或同约定说明（见「控制方程」）。
- **`closure` 不是热流误差。** 它是瞬态下的稳态平衡残差，读法见「输出」。
- **最高层回退不是标准 Dörfler。** 它是 opt-in 的推进回退，默认关闭；打开后的轨迹与默认轨迹不同（见「自适应网格」）。
- **黏弹卡是另一个问题。** `G > 0` 会压低有效黏度对比，不要拿它和 `G = 0` 孪生卡的诊断量直接比（见「控制方程」）。
- **圆环的 Nu 对不是处处有定义。** `H` 超过 `H_crit` 时逐壁对按构造无定义，只能拒绝或填 `NaN`（见「控制方程」）。
- **弯曲壁的压力钉是正则化。** 在圆环自由滑移壁上，节点钉值的精确性是实测的（丢掉的那条连续性方程小到舍入量级），不是先验的规范。
- **映射几何仍保留少数配置限制。** 参考态（`refstate`/EOS）、Maxwell 黏弹应力历史（含 `:exact` 精确矩阵指数共转）、`rho_multiplier`、`nu_cbf`、`extdiag`、无矩阵 Newton–MG（`pic_mode = :newton`）、`:flux`/`:robin` 热边界与楔形 `side_thermal = :fixed` 已打通映射几何；驱动仍会在装配前拒绝 `:schur_cg`/`:lagged`、`symmetry = :x`、闭合环上的 `side_thermal = :fixed` 以及笛卡尔 y 方向的 AMR 策略（`top_wall_level`、热点规则、`zero_side_eta`）；圆环还要求间隙为 1。
- **部分物理只做过代码验证、没有独立数据对照。** 带潜热的相变、屈服与应变弱化、弯曲壁的刚性与开壁条件、内部加热，以及自适应对基准答案的影响，都由解析解与自洽恒等式覆盖，而不是由已发表参考值覆盖（可压缩滞弹性 TALA/ALA 参考态已由 King 等 2010 基准对照 G303 覆盖）；清单见[验证](validation.md#适用范围与限制)。

### 故障排查

| 现象 | 解释与处理 |
|---|---|
| Julia 抛 `OutOfMemoryError`，或进程被 OOM killer 结束 | 见[快速开始](quickstart.md#出问题时)「内存不够」。网格键属于重启配置，缩小预算要新开运行。 |
| `restart configuration mismatch` | 检查点与当前设置的配置键不同；把冲突键设回检查点里的值，或读回配置，或使用种子模式。见[快速开始](quickstart.md#出问题时)与本章「重启与 checkpoint」。 |
| `Stokes residual ... exceeds stokes_tol` | 该步的鞍点残差没达标；改 `CASE_LINEAR=direct`、加 `CASE_STOKES_SCALING=equilibrated`，仍不行就换更小的预算新开运行。见[快速开始](quickstart.md#出问题时)。 |
| `DONE ... (no steps were run: maxsteps=... <= checkpoint step)` | `CASE_STEPS` 是绝对步号，设得比检查点步号小或相等；把它调大。 |
| `auto_fallbacks` 上升 | 不是故障：`:auto` 把个别多重网格求解改走直接路径，运行继续。 |
| 显式 `linear = :mg` 失败 | 显式路径没有自动回退，失败就是失败；改用 `:auto` 或 `:direct`。 |
| 网格停在最高层不动 | 先排除叶数上限、层级上限、壁面规则与 `freeze`；都排除后，标准 Dörfler 在最高层停住属于已知现象，可使用 opt-in 的 `amr_cap_aware`（见「自适应网格」）。 |
| 圆环上逐壁 Nu 对报错 | `H` 超过 `H_crit`（本环约 2.4127），逐壁对无定义；降低 `H`，或在不需要该诊断的演示里用 `nu_undefined = :nan`。 |
| 映射几何卡在装配前报错 | 该配置不被支持（见本节上面的清单）；按报错换回支持的配置。 |
| `pic_mode = :newton` 报错 | Newton 已全正交支持 `linear = :direct`/`:mg`/`:auto`、映射几何（含 `PolarAnnulus`/`AxisymmetricShell`/ALE Newton–FSSA）、不连续压力 `SemDGP`、逐壁/`:open` 与时变闭包、TALA/ALA 参考态、`compress_p`、三维 `deviatoric`、`H_half_life`、`nu_cbf`、`eta_ref`、`eta_multiplier` 与 `:flux`/`:robin` 热边界；仅拒绝 `linear = :schur_cg`/`:lagged`。 |
| `eta_law = :tosi` 且 `maxpic > 1` 报错 | Tosi 律要求 `maxpic = 1`（滞后黏度），否则步内迭代会发散。 |
| 壁面 CFL 中止 | `cfl_tol` 触发：`umax*dt/hmin` 超过上限；调小 `dtmax` 或 `cfl`。 |

### 引用结果之前

引用一个数字时，至少同时给出提交、Julia 版本与线程数；逐位可复现还要求 BLAS 相同并固定 `linear = :direct`。引用基准对照时给出对应论文和分辨率，引用收敛偏差时同时给出该级自身的 GCI 或不确定度区间。结论是否成立取决于观测量：速度与平均温度是大尺度量，壁面 Nusselt 数依赖边界层分辨率。最后，收敛是必要条件，不是验证本身；在新区间引用数字之前，对那个量做一次分辨率检查。

## 下一步

- 可运行的算例、命令与核对数字见[算例](examples.md)。
- 每个数字的验证依据、不确定度与已知限制见[验证](validation.md)。
- 第一次运行之后要做某个具体改动，见[常见问题](faq.md)。
- 自动门禁套件的记录与运行方法见 [test/README.md](../../test/README.md)；稳定度分层的公开接口索引见[公开 API 参考](../api.md)；代码布局与文件职责见[架构页](../architecture.md)。
- 全部文档的索引见[文档地图](../README.md)。
