<p align="right"><a href="../en/reference-equations.md">English</a> · <a href="../zh/reference-equations.md">中文</a></p>

# 控制方程与物理公式参考

- **文档类型：** 参考手册（Reference）
- **适用读者：** 需要核对 QuaST 0.2.0 实际求解的偏微分方程、符号约定、本构关系和诊断定义的科研人员与开发者。
- **前置条件：** 具备连续介质力学与地幔对流无量纲化基础。
- **阅读后你将获得：** QuaST 各物理模块与诊断量的完整数学定义，便于与文献或其它代码（如 ASPECT）逐项核对。

---

## 无量纲化与符号约定

QuaST 内部全部采用无量纲方程，特征尺度由层厚 $d$ 、边界温差 $\Delta T$ 、热扩散率 $\kappa$ 与参考黏度 $\eta\_{\mathrm{ref}}$ 决定。如需在无量纲参数与国际单位制（SI）或地球动力学常用单位（`Myr`、`cm/yr`、`MPa`、`Pa s`）之间双向换算，使用 `MantleScales` 与 `params_from_si`。

| 物理量 | 特征尺度 | 代码对应字段 / 变量 |
|---|---|---|
| 长度 | $d$ （方盒高度或圆环/球壳厚度 $R\_1 - R\_0$ ） | `x`、`y`、`h = height(g, x, y)` |
| 温度 | $\Delta T$ | `T = Tbar + theta`、`theta` |
| 时间 | $d^2 / \kappa$ | `t`、`dt` |
| 速度 | $\kappa / d$ | `ux`、`uz` |
| 应变率 | $\kappa / d^2$ | $\boldsymbol\varepsilon(\mathbf u) = (\nabla\mathbf u + \nabla\mathbf u^{\mathsf T})/2$ ，第二不变量 $\dot\varepsilon\_{\mathrm{II}} = \sqrt{\frac{1}{2}\boldsymbol\varepsilon:\boldsymbol\varepsilon}$ |
| 黏度 | $\eta\_{\mathrm{ref}}$ | `eta / eta_ref` |
| 动压力与偏应力 | $\eta\_{\mathrm{ref}}\kappa / d^2$ | `pv`、`txx`、`tyy`、`txy` |
| 瑞利数 | $\mathrm{Ra} = \rho\_0 g \alpha\_0 \Delta T d^3 / (\kappa \eta\_{\mathrm{ref}})$ | `Params.Ra` |
| 耗散数 | $\mathrm{Di} = \alpha\_0 g d / c\_p$ | `Params.Di` |

---

## 动量与连续性方程（Stokes）

地幔流动处于无限普朗特数准静态极限，不含惯性项。在直角盒 `CartesianBox` 及映射二维几何（`PolarAnnulus`、`FreeSurfaceBox`、`FreeSurfaceAnnulus`）上，动量与质量守恒方程为：

$$
-\nabla\cdot\left(2\eta_{\mathrm{eff}}\,\boldsymbol\varepsilon'(\mathbf u)\right) + \nabla p = \mathbf f + \nabla\cdot(a\,\boldsymbol\tau^{n})
$$

$$
\nabla\cdot(\bar\rho\,\mathbf u) = 0
$$

- **三维偏应变率投影（`Params.deviatoric`）：** 默认 `false`（Boussinesq）取 $\boldsymbol\varepsilon' = \boldsymbol\varepsilon$ ；设为 `true`（可压缩非弹性近似）取 $\boldsymbol\varepsilon' = \boldsymbol\varepsilon - \frac{1}{3}(\nabla\cdot\mathbf u)\mathbf I$ 。
- **质量守恒形式（`mass_form`）：** `:boussinesq`（`refstate === nothing` 时的默认值，或 TALA 模式）取 $\bar\rho = 1$ ；`:anelastic`（配合 `refstate` 的 ALA 模式）在弱形式中完整组装 $\int q\,(\bar\rho\,\nabla\cdot\mathbf u + \mathbf u\cdot\nabla\bar\rho)\,\mathrm dV = 0$ （开启 `rho_multiplier` 时同步乘入密度）。
- **非弹性压力可压缩项（`Params.compress_p = true`）：** 在向上体积力中附加 $-\bar\rho\,\mathrm{Di}\,\gamma\,p\,\nabla h$ ，其中 $\gamma = \texttt{compress\_gamma}$ 。
- **水平周期直角区域（`seam = :periodic_x`）：** 支持 `CartesianBox` 与 `FreeSurfaceBox`。左右边界首尾相连；当顶底两壁均为 `:free`（或 `:open`）时，求解器启用 `:x_translation` 速度规范消除水平刚体平移零空间 $(1, 0)$ ，并拒绝净水平体积力非零的不相容载荷。
- **二维轴对称球壳（`AxisymmetricShell`）：** 采用精确柱坐标 $(r\_c, z\_c)$ 、体积元 $2\pi r\_c\,\mathrm dA$ 、环向应变率 $\varepsilon\_{\phi\phi} = u\_r / r\_c$ 及散度 $\nabla\cdot\mathbf u = \partial u\_r/\partial r\_c + u\_r/r\_c + \partial u\_z/\partial z\_c$ 。

### 浮力项

向上单位方向记为 $\nabla h$ （直角盒为 $\hat{\mathbf e}\_y$ ，圆环与轴对称球壳为径向 $\hat{\mathbf e}\_r$ ）：

$$
\mathbf f = \mathrm{Ra}\,\Bigl[\bar\rho\bar\alpha\,\theta - \sum_i B_i\bigl(\Gamma_i(h, T) - \Gamma_i(h, \bar T)\bigr) - \sum_k B_k\,C_k\Bigr]\,\nabla h
$$

- 当 `MaterialModel` 绑定二维 `ThermoTable` 时，每个积分点直接由查表密度计算浮力标量 $-\mathrm{Ra}\,(\rho(T, P, \mathbf w) - \bar\rho(h)) / (\rho\_0\alpha\_0\Delta T)$ 。
- `Params.rho_multiplier` 仅缩放热浮力与质量方程中的密度，不缩放相变异常密度。

---

## 传导背景态与能量方程

能量方程直接求解温度扰动 $\theta = T - \bar T$ ，采用变步长二阶后向差分 BDF2（第 0 步退化为隐式后向欧拉）。记步长比 $w = \Delta t / \Delta t\_{\mathrm{prev}}$ ：

$$
a = \frac{2w + 1}{1 + w}, \qquad b = 1 + w, \qquad c = \frac{w^2}{1 + w}
$$

$$
\bar\rho c_p^{\mathrm{eff}}\left(\frac{a\theta^{n+1} - b\theta^n + c\theta^{n-1}}{\Delta t} + (\mathbf u - \mathbf u_{\mathrm{mesh}})\cdot\nabla\theta^{n+1}\right) - \nabla\cdot\bigl((k + \nu_{\mathrm{ev}})\nabla\theta^{n+1}\bigr) = -\bar\rho c_p^{\mathrm{eff}}\,(\mathbf u - \mathbf u_{\mathrm{mesh}})\cdot\nabla\bar T + \mathcal S
$$

- **ALE 网格速度（ $\mathbf u\_{\mathrm{mesh}}$ ）：** 静态几何下为零；在 `FreeSurfaceBox` 与 `FreeSurfaceAnnulus` 上由 `ale_mesh_velocity` 给出。
- **可选能量源项（ $\mathcal S$ ）：**
  - 放射性衰变（`H_half_life`）：热源按 $2^{-(t+\Delta t)/t\_{1/2}}$ 衰减，背景态 $\bar T$ 维持初始 $H$ 保持扰动定义精确。
  - 密度加权内热（`rho_heating`）：附加 $-T\,H$ 修正项。
  - 绝热加热（`Di > 0` 且 `heating_adiabatic`）：附加 $-\mathrm{Di}\,\bar\rho\bar\alpha\,T\,u\_h$ 。
  - 黏性 / VEP 不可逆耗散生热（`Di > 0` 且 `heating_dissipation`）：附加 $(\mathrm{Di}/\mathrm{Ra})\,\Phi\_{\mathrm{irr}}$ 。纯黏性或黏塑性流动下 $\Phi\_{\mathrm{irr}} = 2\eta\,\boldsymbol\varepsilon':\boldsymbol\varepsilon'$ ；开启 Maxwell/VEP 时取 $\Phi\_{\mathrm{visc}} + \Phi\_{\mathrm{pl}}$ ，自动扣除可逆弹性能变化率 $\dot W\_{\mathrm{el}}$ 。
  - 熔体热平流（`two_phase` 且 `melt_heat_advection = true`）：能量对流项中的速度替换为体积加权两相速度 $\mathbf u\_{\mathrm{heat}} = (1 - \phi)\mathbf u\_s + \phi\mathbf u\_f$ 。
  - 相变潜热（`phases`、`latent_mode`）：时间导数与对流项乘入视热容系数 $1 + \sum\_i \lambda\_i\,\partial\Gamma\_i/\partial T$ ，右端附加 $-\sum\_i \lambda\_i\,(\partial\Gamma\_i/\partial h)\,u\_h$ 。
  - 熵黏度稳定项（ $\nu\_{\mathrm{ev}}$ ）：逐单元常数 $\nu\_e = \min(c\_{\mathrm{ev}} h\_e^2 R\_e / \sigma,\ c\_{\max}|\mathbf u| h\_e)$ ，其中 $h\_e = \sqrt{2}\,h$ ，Dirichlet 边界行上置零。

### 传导背景温度剖面

| 几何类型 | 背景温度剖面 $\bar T$ | 壁面努塞尔数临界内热 $H$ |
|---|---|---|
| `CartesianBox` | $\bar T(y) = (1 - y) + \frac{H}{2}\,y(1 - y)$ | 无临界限制 |
| `PolarAnnulus`、`FreeSurfaceAnnulus`（ $R\_1 - R\_0 = 1$ ） | $\bar T(r) = \left(1 - \frac{H(R\_1^2 - R\_0^2)}{4}\right)\frac{\ln(R\_1/r)}{\ln(R\_1/R\_0)} + \frac{H}{4}(R\_1^2 - r^2)$ | $H\_{\mathrm{crit}} = \frac{4}{(R\_1^2 - R\_0^2) - 2 R\_0^2 \ln(R\_1/R\_0)} \approx 2.4127$ （对应 $1.22 / 2.22$ ） |
| `AxisymmetricShell`（ $R\_1 - R\_0 = 1$ ） | 球对称稳态传导方程 $r^{-2}\frac{\mathrm d}{\mathrm dr}(r^2\bar T') = -H$ 满足 $\bar T(R\_0)=1$ 、 $\bar T(R\_1)=0$ 的解析解 | 高内热下内壁传导梯度变号 |

---

## 流变学、塑性屈服、黏弹塑性与晶粒损伤

### 黏性蠕变本构（`Params.eta_law`）

所有本构先截断在 `[eta_min, eta_max]`（或通过 `eta_soft > 0` 平滑截断），再依次乘以 `eta_multiplier`、组分黏度因子 $\prod\_k \Delta\eta\_{C,k}^{C\_k}$ 与熔融弱化因子 $\exp(-\alpha\_{\mathrm{melt}}\phi)$ ，最后除以 `eta_ref` 进入动量方程。

| `eta_law` | 本构公式（ $z$ 为高度，深度 $d = 1 - z$ ） |
|---|---|
| `:expT` | $\eta = \exp(-\ln(\Delta\eta\_T)\,T)$ （`deta_T = 1` 即等黏度） |
| `:expTz` | $\eta = \exp(-b\,T + c\,d)$ （`eta_b = b`，`eta_c = c`） |
| `:arrhenius` | $\eta = \exp\bigl(E\,[1/(T + T\_0) - 1/(1 + T\_0)]\bigr)$ |
| `:tosi` | Tosi et al. (2015) 黏塑性本构，通过 `TosiLaw` 传入绝对参数 |
| `:composite` | 扩散蠕变 + 位错蠕变（可选叠加 Peierls 蠕变与晶粒尺寸因子 $(d\_g / d\_0)^m$ ） |

在 `:composite` 模式下，记 $T\_{\mathrm{nd}} = \max(T + T\_0,\ T\_{\mathrm{cut}})$ ：

$$
\eta_{\mathrm{diff}}^{-1} = A_d \left(\frac{d_g}{d_0}\right)^{-m} \exp\left(-\frac{E_d + V_d\,d}{T_{\mathrm{nd}}}\right),
\qquad
\eta_{\mathrm{disl}}^{-1} = A_s \exp\left(-\frac{E_s + V_s\,d}{n\,T_{\mathrm{nd}}}\right)\dot\varepsilon_{\mathrm{II}}^{(n-1)/n}
$$

当 `peierls_A > 0` 时，启用低温高应力 Peierls 指数蠕变分支（Mei et al. 2010 / Kameyama et al. 1999）：

$$
\dot\varepsilon_P(\tau) = A_P \left(\frac{\tau}{\sigma_P}\right)^{n_P} \exp\left(-\frac{E_P + V_P\,d}{T_{\mathrm{nd}}}\left(1 - \min\bigl(\tau/\sigma_P, 1\bigr)^{p_P}\right)^{q_P}\right)
$$

默认组合规则 `comp_rule = :isostress` 令各活跃机制承受同一偏应力 $\tau$ 、分应变率叠加 $\dot\varepsilon\_{\mathrm{diff}} + \dot\varepsilon\_{\mathrm{disl}} + \dot\varepsilon\_P = \dot\varepsilon\_{\mathrm{II}}$ ，牛顿-二分混合求解精度为 `COMP_ISO_TOL = 1e-15` ；`:isostrain` 则按总应变率取调和平均。

### Drucker–Prager 塑性屈服、拉伸截断与应变弱化

$$
\tau_{\mathrm{DP}} = f(\chi)\bigl[(c_0 + c_{\mathrm{grad}}\,d)\cos\phi + (\sin\phi + \mu_{\mathrm{grad}}\,d)\,p\bigr],
\qquad
f(\chi) = 1 - (1 - f_{\mathrm{weak}})\,\chi
$$

当在 `Params` 或 `MaterialSpec` 上指定有限抗拉强度 `yield_tensile`（ $\sigma\_T < \infty$ ）时，叠加 Rankine/Griffith 拉伸屈服截断 $\sigma\_1 = -p + \tau\_{\mathrm{II}} \le f(\chi)\sigma\_T$ ：

$$
\tau_y = \min\Bigl(\tau_{\mathrm{DP}},\ \max\bigl(p + f(\chi)\,\sigma_T,\ 0\bigr),\ \tau_{\max}\Bigr)
$$

未正则化的塑性黏度为 $\eta\_{\mathrm{pl}} = \tau\_y / (2\max(\dot\varepsilon\_{\mathrm{II}}, \dot\varepsilon\_{\min}))$ 。当设置黏塑性阻尼器 `yield_damper`（ $\eta\_d > 0$ ）时，QuaST 采用 ASPECT 的调和 Perzyna 混合 $\eta\_{\mathrm{pl,damped}} = (\eta\_d + \eta\_{\mathrm{pl}}) / (1 + \eta\_d / \eta\_v)$ 并取 $\eta\_{\mathrm{eff}} = \min(\eta\_v, \eta\_{\mathrm{pl,damped}})$ （ $\eta\_d = 0$ 时精确退化为 $\min(\eta\_v, \eta\_{\mathrm{pl}})$ ）。负压口径约定：独立 `Params` 在 $\tau\_{\mathrm{DP}}$ 中保留带符号压力 $p$ （便于拉张区配合 `yield_tensile` 计算拉伸屈服，最终 $\tau\_y$ 截断为非负）；`MaterialSpec` 在未设置有限 `yield_tensile` 时将摩擦项中的压力截断为 $\max(p, 0)$ ，设置有限 `yield_tensile` 后则使用带符号 $p$ 。累积塑性损伤场 $\chi \in [0, 1]$ 采用独立 BDF2 对流-产生-愈合方程推进（`weak_mode = :rate | :linear`，愈合时标 `weak_heal_time`），并支持熵黏度稳定化（`weak_ev`、`weak_ev_cmax`）。

### Maxwell 黏弹性、欧拉应力对流与真 VEP 返回映射

设剪切模量为 $G$ （`shear_modulus` 或 `G_fun`），Maxwell 松弛时间 $\tau\_M = \eta / G$ ：

$$
\eta_{\mathrm{ve}} = \frac{1}{1/\eta + 1/(G\,\Delta t)},
\qquad
a = \frac{\eta}{\eta + G\,\Delta t},
\qquad
\boldsymbol\tau^{n+1} = \frac{\mathcal R(\tilde{\boldsymbol\tau}^n) + 2 G\,\Delta t\,\hat{\boldsymbol\varepsilon}^{\,n+1}}{1 + \Delta t / \tau_M}
$$

- **欧拉应力对流（`maxwell_advection = :cn | :be | :bdf2`）：** 在逐点客观共转与本构更新之前，由 `solve_semquad_maxwell_advect` 按 $\partial\boldsymbol\tau/\partial t + (\mathbf u - \mathbf u\_{\mathrm{mesh}})\cdot\nabla\boldsymbol\tau = \nabla\cdot((\kappa\_\tau + \nu\_{\mathrm{ev}})\nabla\boldsymbol\tau)$ 对流推进 $(\tau\_{xx}, \tau\_{yy}, \tau\_{xy})$ 得到 $\tilde{\boldsymbol\tau}^n$ ，同时严格保持偏应力无迹对称性。在 `AxisymmetricShell` 上，扩散算子包含精确柱坐标张量拉普拉斯曲率耦合项与极轴对称壁面边界条件 $\tau\_{Rz}(0, z) = 0$ 。默认 `:none` 时 $\tilde{\boldsymbol\tau}^n = \boldsymbol\tau^n$ 。
- **客观共转算子 $\mathcal R(\tilde{\boldsymbol\tau}^n)$ ：** `maxwell_corotation = :linear` 使用一阶线性 Jaumann 旋转 $1 + \Delta t\,\mathrm{ad}\_{\mathbf W}$ （有效带宽 $2|\mathbf W|\min(\Delta t, \tau\_M) \le 0.1$ ）；`:exact` 使用精确二维矩阵指数 `maxwell_stress_corotate_exact` ，任意转角下均严格保持应力迹与范数。
- **真黏弹塑性返回映射（`maxwell_vep = :return_mapping`）：** 先构造黏弹性试应力 $\boldsymbol\tau\_{\mathrm{tr}} = 2\eta\_{\mathrm{ve}}\hat{\boldsymbol\varepsilon} + a\,\mathcal R(\tilde{\boldsymbol\tau}^n)$ ；当 $|\boldsymbol\tau\_{\mathrm{tr}}|\_{\mathrm{II}} > \tau\_y$ 时沿径向拉回至屈服面 $\tau\_y$ （可附加黏性阻尼器 $\eta\_d$ ），并输出一致切线黏度与残余弹性载荷。
- **VEP 精确耗散分解（`vep_dissipation`、`semquad_vep_energy_partition`）：** 将机械功功率 $P\_{\mathrm{mech}} = \boldsymbol\tau^{n+1} : \hat{\boldsymbol\varepsilon}$ 严格分解为不可逆耗散 $\Phi\_{\mathrm{irr}} = \Phi\_{\mathrm{visc}} + \Phi\_{\mathrm{pl}} = (\tau\_{\mathrm{II}}^{n+1})^2 / \eta\_v + 2\tau\_{\mathrm{II}}^{n+1}\dot\varepsilon\_{\mathrm{pl}}$ 与可逆弹性能储能速率 $\dot W\_{\mathrm{el}} = \boldsymbol\tau^{n+1} : (\boldsymbol\tau^{n+1} - \mathcal R(\tilde{\boldsymbol\tau}^n)) / (2 G\,\Delta t)$ ，恒满足 $P\_{\mathrm{mech}} = \Phi\_{\mathrm{irr}} + \dot W\_{\mathrm{el}}$ 。

### 古瓦特计（paleowattmeter）晶粒尺寸演化与损伤

当 `grain_m`、`grain_k` 或 `grain_recryst` 非零时启用（Austin & Evans 2007；Bercovici & Ricard 2012；Rozel et al. 2011）：

$$
\frac{\mathrm D d_g}{\mathrm Dt} = \frac{k_g}{p_g\,d_g^{p_g - 1}}\exp\left(-\frac{E_g + V_g\,d}{T_{\mathrm{nd}}}\right) - \gamma_{\mathrm{recryst}}\,\Psi_{\mathrm{disl}}\,d_g^2
$$

方程在 $\ln d\_g$ 空间用保正性 Strang 分裂（反应步 + 对流输运步 `grain_adv_scheme = :cn | :be | :bdf2`，其中 `:bdf2` 在每个 Strang 步内采用自启动二阶 L-稳定 TR-BDF2 格式）求解，并限幅在 `[grain_min, grain_max]`。

---

## 相变、部分熔融、两相流与地核冷却

### 相变函数与潜热系数

$$
\Gamma_i(h, T) = \frac{1}{2}\left[1 + \tanh\left(\frac{(z_{0,i} - h) - s_i\,(T - T_{\mathrm{ref},i})}{w_i}\right)\right]
$$

$$
\gamma_i = \frac{s_i\,\rho_0\,g\,d}{\Delta T},
\qquad
\Delta S_{A,i} = \frac{\gamma_i\,\Delta\rho_i}{\rho_0^2},
\qquad
\lambda_i = -\frac{T_{\mathrm{abs},i}\,\Delta S_{A,i}}{c_p}
$$

在 `latent_mode = :per_phase` 下，每个相变界面采用各自带符号的 $\lambda\_i$ （正 Clapeyron 斜率在俯冲下沉流中放热，负斜率吸热）。

### Katz (2003) 橄榄岩部分熔融

平衡熔融分数 $F\_{\mathrm{eq}}(T, P, X\_{\mathrm{H\_2O}})$ 按 Katz et al. (2003) 干/湿固相线、二辉橄榄岩液相线及单斜辉石耗尽曲线参数化计算。在示踪粒子上，不可逆新增熔融 $\Delta F = \max(F\_{\mathrm{eq}} - F\_{\mathrm{dep}}, 0)$ 更新亏损度 $F\_{\mathrm{dep}}$ ，滞留孔隙度截断在 `phi_max` 并将超额熔体即时抽取，同时在能量方程中扣除潜热冷却 $-(L\_{\mathrm{melt}} / (c\_p\Delta T))\,\Delta F / \Delta t$ 并按 $\exp(-\alpha\_{\mathrm{melt}}\phi)$ 弱化黏度。

### 两相 Darcy–Stokes 压实流动

采用无闭锁对称三场 McKenzie (1984) / Dannberg & Heister (2016) 离散形式，未知量为固相速度 $\mathbf u\_s$ 、流体压力 $p\_f$ 与压实压力 $p\_c = -\xi(\phi)\nabla\cdot\mathbf u\_s$ （总压力 $p\_t = p\_f + p\_c$ ，默认体积/压实黏度 $\xi(\phi) = \eta\_s / \phi$ ；支持 $Q\_p / Q\_{p-1}(p\_f) / Q\_{p-1}(p\_c)$ 及局部守恒混合空间 $Q\_p / Q\_{p-1}(p\_f) / P\_{-(p-1)}(p\_c)$ ）：

$$
-\nabla\cdot\left(2\eta\,\boldsymbol\varepsilon'(\mathbf u_s)\right) + \nabla p_f + \nabla p_c = \mathbf f,
\qquad
-\nabla\cdot\mathbf u_s - \nabla\cdot\!\left(\frac{k_0\,\phi^{n_{\mathrm{perm}}}}{\eta_f}(\nabla p_f - \rho_f\mathbf g)\right) = \Gamma_{\mathrm{src}},
\qquad
-\nabla\cdot\mathbf u_s - \frac{p_c}{\xi(\phi)} = 0
$$

在无熔体区（ $\phi = 0$ ）严格退化为标准不可压缩 Taylor–Hood Stokes 方程（ $p\_c = 0$ ）。启用可压缩非弹性近似（ALA，`refstate` 配 `mass_form = :anelastic`）时，Darcy 刚度、压实质量、连续方程及固相系孔隙度输运统一乘入参考密度权重 $\bar\rho(h)$ ，在封闭域内精确守恒 $\int\bar\rho\,\phi\,\mathrm dV$ 。

在瞬态驱动器 `run_semquad_simulation` 中启用 `two_phase = TwoPhaseModel(...)` 时，孔隙度 $\phi$ 与可选的平衡总挥发分 $X$ 均在固相参考系下采用守恒形式推进，避免 $\phi \to 0$ 时流体速度 $1/\phi$ 奇异：

$$
\frac{\partial\phi}{\partial t} + \nabla\cdot\bigl(\phi(\mathbf u_s - \mathbf u_{\mathrm{mesh}})\bigr) = -\frac{p_c}{\xi(\phi)} + \Gamma_{\mathrm{src}} + \nabla\cdot\bigl((\kappa_\phi + \nu_{\mathrm{ev}})\nabla\phi\bigr)
$$

$$
\mathbf u_{\mathrm{eff},X} = \frac{\phi\,\mathbf u_f + (1 - \phi)\,D\,\mathbf u_s}{\phi + (1 - \phi)\,D},
\qquad
\frac{\partial X}{\partial t} + \nabla\cdot\bigl(X(\mathbf u_{\mathrm{eff},X} - \mathbf u_{\mathrm{mesh}})\bigr) = \nabla\cdot\bigl((\kappa_X + \nu_{\mathrm{ev}})\nabla X\bigr)
$$

其中 $D = X\_s / X\_f > 0$ （`volatile_D`）为固/熔分配系数。若同时配置 `melting_model = KatzMeltingModel(...)` 且未启用示踪粒子，欧拉网格上的平衡部分熔融增量直接耦合进 $\Gamma\_{\mathrm{src}}$ 与熔融潜热冷却。一维 Barcilon & Richter (1986) 孔隙度孤波解析解（ $n = 3$ 、 $m = 0$ 、幅值 $A = \phi\_{\max}/\phi\_0$ 、波速 $c / w\_0 = 2A + 1$ ）由 `solitary_wave_profile` 给出。

### 一维参数化地核冷却

`CoreCoolingModel` 根据核幔边界平均热流 $q\_{\mathrm{cmb}}$ 更新无量纲核幔边界温度 $T\_{\mathrm{cmb}}$ ：

$$
C_{\mathrm{eff}}(T_{\mathrm{cmb}})\,\frac{\mathrm dT_{\mathrm{cmb}}}{\mathrm dt} = -\,\texttt{geom\_factor}\cdot q_{\mathrm{cmb}} + Q_{\mathrm{rad0}}\,2^{-t/t_{1/2}}
$$

有效热容 $C\_{\mathrm{eff}}(T\_{\mathrm{cmb}})$ 合并地核显热容（`C_core`）与内核结晶潜热/重力释放项（`C_ic_scale`、`T_ic_start`、`ic_power`），地核内热 `Q_rad0` 按半衰期 `half_life` 指数衰减。

---

## ALE 自由表面、隐式 FSSA 与地表过程

在 `FreeSurfaceBox` 与 `FreeSurfaceAnnulus` 上，顶/底自由表面高程 $h\_s$ 按运动学方程及地表侵蚀沉积项 $\mathcal P(h\_s)$ 演化：

$$
\frac{\partial h_s}{\partial t} + u_t\,\frac{\partial h_s}{\partial s} = u_n + \mathcal P(h_s)
$$

- **隐式 FSSA 稳定化（Kaus et al. 2010；Rose et al. 2017）：** 向 Stokes 速度刚度块 `K_extra` 叠加对称半正定边界双线性项 $\theta\_{\mathrm{fs}}\,\Delta t\,\gamma\_{\mathrm{fs}} \int\_{\Gamma\_s} (\mathbf u\cdot\mathbf n)(\mathbf v\cdot\mathbf n)\,\mathrm dS$ （含有限坡度修正）。
- **地表过程（`AbstractSurfaceProcess` 与线性扩散）：** 内置线性坡面扩散（`fs_kappa_surf`， $\kappa\_s\nabla\_s^2 h\_s$ ）、非线性临界坡度扩散 `NonlinearHillslopeProcess`（Roering et al. 1999，临界坡度 $S\_c$ ）以及河流下切与远洋沉积耦合模型 `FluvialPelagicProcess`（Braun & Willett 2013， $-K\_{\mathrm{sp}} A^{m\_{\mathrm{sp}}} |\nabla h\_s|^{n\_{\mathrm{sp}}}$ ）。
- **水体 / 冰川载荷（`WaterLoadModel`）：** 在开放自由表面施加法向恢复载荷 $-\gamma\_w \max(y\_{\mathrm{sea}} - h\_s, 0)\,\mathbf n$ 或自定义 `(x, t)` 载荷闭包。
- **ALE 守恒输运（Donea et al. 2004；Formaggia & Nobile 2004）：** 全部 CG 输运求解器（`energy`、`composition_ev`、`two_phase_transient`、`maxwell_advect`、`grain_size_transport`）均采用双网格守恒质量算子 $M(t^{n+1})y^{n+1} - M(t^n)y^n$ （BDF2 自动使用三网格并将 `fs_prev_*` 写入检查点）以严格满足离散 GCL 与全局守恒；欧拉 DG-SEM（`dg_ale.jl`）将 $\Omega^n$ 上的 Piola 流体通量与两点 $\tau$-GL 网格通量分离，并配合面邻域局部 BFS 守恒限制器保界；拉格朗日 PIC 示踪粒子携带物理体积权重 $w\_p$ 并支持质量守恒的 AMR 增删配对。

---

## 诊断量与离散伴随定义

### 努塞尔数口径与能量守恒闭环

| 口径 | 定义 | 输出位置 |
|---|---|---|
| **A 类（壁面单侧梯度，默认）** | 直角盒： $\mathrm{Nu}\_{\mathrm{top}} = 1 + \frac{H}{2} - \langle\partial\theta/\partial y\rangle\_{\mathrm{top}}$ ， $\mathrm{Nu}\_{\mathrm{bot}} = 1 - \frac{H}{2} - \langle\partial\theta/\partial y\rangle\_{\mathrm{bot}}$ 。映射几何： $\langle -\partial T/\partial n \rangle\_{\mathrm{wall}} / (-\mathrm d\bar T/\mathrm dh)\_{\mathrm{wall}}$ 。 | `history.csv` 第 3、4 列 |
| **B 类（稳态一致边界通量 CBF）** | 稳态能量算子在壁面自由度上的残差之和（`semquad_nu_cbf`）。 | 可选列 `Nu_cbf_top`、`Nu_cbf_bot`（`nu_cbf = true`） |
| **C 类（瞬态 CBF）** | 完整 BDF2 能量算子残差之和（与 ASPECT `heat flux statistics` 同口径）。 | 离散守恒审计脚本（`examples/nusselt_audit.jl`） |

无内热稳态满足 $\mathrm{Nu}\_{\mathrm{top}} = \mathrm{Nu}\_{\mathrm{bot}}$ ，有内热稳态满足 $\mathrm{Nu}\_{\mathrm{top}} - \mathrm{Nu}\_{\mathrm{bot}} = H$ 。机械功与黏性耗散满足 $\mathrm{Ra}\,W = U$ ，其中 $W = \frac{1}{A}\int f\_h u\_h\,\mathrm dV$ ， $U = \frac{1}{A}\int 2\eta\,\boldsymbol\varepsilon':\boldsymbol\varepsilon'\,\mathrm dV$ 。

### 地球动力学观测量

- **CBF 动力地形（`semquad_dynamic_topography`）：** 依据 Zhong, Gurnis & Hulbert (1993) 一致边界通量法提取壁面法向应力 $\sigma\_{nn}$ ，按 $h\_{\mathrm{dyn}} = \mp \sigma\_{nn} / (\Delta\rho\,g)$ 换算地形起伏。
- **重力与大地水准面（`semquad_gravity_geoid`）：** 在直角余弦/傅里叶或柱谐波基下合并内部密度异常与顶底地形贡献得到位势 $U\_k$ ，进而计算大地水准面 $N = U / g$ 、自由空气重力异常 $\delta g$ 与导纳 $Z\_k = \delta g\_k / h\_k$ 。
- **板块运动学诊断（`semquad_plate_diagnostics`）：** 计算 Tackley (2000) 板块性 $P\_{80} = 1 - f\_{80}/0.8$ 、 $L^2$ 局部化指标（`plateness_l2`）、活动度 $M = u\_{\mathrm{rms,surf}} / V\_{\mathrm{rms}}$ ，并由表面切向散度（方盒/圆环为 $\partial u\_t/\partial s$ ，`AxisymmetricShell` 轴对称球壳为球面散度 $\frac{1}{r\cos\phi}\frac{\partial}{\partial\phi}(u\_\phi\cos\phi)$ ）自动识别俯冲海沟与洋中脊位置。

### 离散 Stokes–能量伴随与偏微分方程约束反演

对标量目标泛函 $\Phi(\mathbf x, m)$ 及耦合离散残差 $\mathbf R(\mathbf x, m) = \mathbf 0$ （状态量 $\mathbf x = (\mathbf u, p, \theta)$ ）：

$$
\left(\frac{\partial\mathbf R}{\partial\mathbf x}\right)^{\mathsf T}\boldsymbol\lambda = \left(\frac{\partial\Phi}{\partial\mathbf x}\right)^{\mathsf T},
\qquad
\frac{\mathrm d\Phi}{\mathrm dm} = \frac{\partial\Phi}{\partial m} - \sum_n \boldsymbol\lambda_n^{\mathsf T}\frac{\partial\mathbf R_n}{\partial m}
$$

代码提供稳态伴随（`solve_semquad_adjoint_steady`）、全时程存储 BDF2 瞬态伴随（`solve_semquad_adjoint_transient`）以及内存有界的 Griewank & Walther (2000) Revolve 二项检查点伴随（`revolve_beta`、`revolve_actions`、`solve_semquad_adjoint_revolve`，以 $s$ 个检查点槽和重算阶 $r$ 覆盖至多 $\beta(s, r) = \binom{s + r}{s}$ 个时间步），核心梯度装配由 `semquad_adjoint_jtvp` 与 `semquad_sensitivity_gradient` 完成。全部伴随与反演入口均支持稀疏直接法（`linear = :direct`）与零稀疏 `K` 组装的无矩阵几何多重网格（`linear = :mg` / `:auto`，采用精确无矩阵 `Ktan'` 与第二行 `Kp'` 转置算子），并覆盖 `:galerkin`/`:skew`/`:conservative` 对流、`H_half_life`、时变 `(x, y, t)` 闭包、平滑黏度下限（`eta_soft > 0`）、隐式潜热（`latent_scheme = :implicit`）、熵黏度（`ev > 0`）、四块应变弱化（`weak_active(pr)`）、Maxwell `:split` 与 VEP `:return_mapping`（含精确 `:eta_field`/`:H` 敏感度与 `SemDGP`）、冻结场组分/晶粒以及 `make_buoy_for_pr`。

初值反演（`invert_semquad_initial_condition`）在终端 $L^2$ 观测拟合误差上叠加 Tikhonov $L^2$ 与 Sobolev $H^1$ 正则项，并由内置两循环 L-BFGS（`lbfgs_minimize`）配合 Riesz 预条件子 $(M\_{\mathrm{red}} + \alpha\_1 K\_{H^1})^{-1}$ 极小化：

$$
\mathcal J(\theta_0) = \frac{1}{2}\bigl(\theta(T) - \theta_{\mathrm{obs}}\bigr)^{\mathsf T} M \bigl(\theta(T) - \theta_{\mathrm{obs}}\bigr) + \frac{\alpha_0}{2}\,\theta_0^{\mathsf T} M \theta_0 + \frac{\alpha_1}{2}\,\theta_0^{\mathsf T} K_{H^1}\theta_0
$$

参数反演（`invert_semquad_parameters`）针对任意标量控制参数子集（如 `:Ra`、`:H`、`:Twall_bot`）极小化终端拟合误差 $\frac{1}{2}(\theta(T) - \theta\_{\mathrm{obs}})^{\mathsf T} M (\theta(T) - \theta\_{\mathrm{obs}})$ 。

---

## 延伸阅读

- [配置参数、文件格式与输出参考](reference-config.md) — 查阅全部 `Params` 字段、驱动关键字、TOML/HDF5 结构与参数校验拒绝规则。
- [数值架构与求解器取舍说明](explanation-architecture-solvers.md) — 理解单元配对、多重网格、AMR 策略与黏弹反差坍缩背后的原因。
- [验证证据与适用范围](validation.md) — 查阅已发表基准误差、不确定度与明确不支持的功能边界。
