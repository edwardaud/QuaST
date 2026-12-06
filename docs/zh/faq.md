<p align="right"><a href="../en/faq.md">English</a> · <a href="../zh/faq.md">中文</a></p>

# 常见问题

这些问题大多出现在第一次运行之后。每个答案只给结论、必要的代码和出处；公式、默认值与完整说明都在指向的页面里，不在这里重复。

## 怎么改 Rayleigh 数和内部加热？

库调用里传 `Params(Ra=..., H=...)`：`Ra` 是 Rayleigh 数，`H` 是能量方程的体积内部加热，传导基态会把它吸收掉。真实算例卡用环境变量 `CASE_RA` 改 `Ra`；`H` 是脚本里的字面常量 `HHEAT`（默认 10），没有对应的环境变量。若在另一个 `Ra` 下保持有量纲的材料常数不变，`comp_Ad` 与 `comp_As` 要按 `Ra / Ra_new` 一起缩放。`Ra` 与 `H` 都是检查点配置里的物理键，续算时改动会被默认拒绝：开新运行，或使用 `restart_physics = :allow` 续算协议。定义与基态的推导见指南「控制方程」一节。

## 为什么底壁 Nusselt 数是负的？

符号来自含内部加热的传导基态：`H = 10` 时基态的底壁梯度为正，纯传导的底壁 Nusselt 数是 −4，负值是这个算例的正常状态，不是错误。定义与传导值见指南「控制方程」一节。引用底壁通量时要连同时间窗口一起给出，因为与 ASPECT 的底壁之差会随时间窗口变号，数据见[验证](validation.md#跨代码对照)。

## 怎么加一个相变？

先构造 `PhaseTransition(z0, width, slope, Tref, drho, B)`，把需要的相变放进向量，再用 `phases=ph` 传给 `run_semquad_simulation`。`z0` 是以高度计的参考位置（0 在底、1 在顶），`slope` 是 Clapeyron 斜率 `dz/dT`，浮力数 `B` 的定义见指南「控制方程」一节。潜热用 `latent_mode=:per_phase` 打开，系数由 `per_phase_latent(pr, ph; rho_ref=..., cp=..., dT=..., g=..., d=..., T_surface=...)` 按各相变自己的参考温度填入；`src/physics/phase.jl` 的说明还写明它与 ASPECT 的符号约定差一个负号。`examples/case_realistic_2d.jl` 的 `phases()` 里已经有一对配好的 410 与 660，可以直接抄。

## 怎么换流变定律？

在 `Params` 上指定 `eta_law`；驱动接受 `:expT`、`:expTz`、`:arrhenius`、`:tosi` 与 `:composite` 五种，`:const` 只存在于 `Params`，常黏度用 `deta_T = 1` 的 `:expT` 表示。各定律的公式、参数字段与复合律的等应力规则见指南「控制方程」一节。`Params.eta_custom` 会被保存，但当前驱动的求解路径不读它：要自定义黏度场，直接调用 `solve_semquad_stokes_var(ss, qt, eta_fun, fx, fz, uDx, uDz; ...)`，或者改用会被驱动读取的乘性修正 `eta_multiplier`。真实算例的复合参数卡在 `examples/case_realistic_2d.jl` 的 `make_params()` 里。

## eta_ref 是什么，什么时候要改？

`eta_ref` 是 Rayleigh 数定义所用的参考黏度，默认值 `1.0`，单位是材料定律返回值的单位；流场求解凡出现定律黏度的地方都除以它，所以 `Ra = rho*g*alpha*dT*d^3/(kappa*eta_ref)`。真实算例保持默认即可：它的标定就是按 `Ra = 1e5` 与 `eta_ref = 1` 定义的。要改的情况是自己整体缩放了材料律：定律乘以 c 时同一个物理问题需要 `eta_ref = c`，`eta_min` 与 `eta_max` 也要乘 c，因为上下限是定律单位下的绝对量。`eta_ref` 不等于 1 时驱动会报告归一化场、`eta_interior`、`Ra_interior` 和（若给了尺度组）以 Pa s 计的 `eta_0`；`pic_mode = :picard` 与 `pic_mode = :newton` 均一致应用 `eta_ref`。约定、报告内容与名义 `Ra` 和内部 Rayleigh 数的区别见指南「控制方程」一节。

## 怎么设开边界出流？压力基准会怎么变？

在 `wall_bc` 里把出口壁设成 `:open`，用 `wall_tn` 给出出口的法向牵引（动压力），需要时再用 `wall_t` 给出切向牵引；入口壁保持 `:rigid`，用 `wall_un` 给法向速度、`wall_u` 给切向速度。开壁没有 Dirichlet 分量，所以配置必须至少保留一面 x 壁和一面 y 壁的法向 Dirichlet 条件，否则会被 `Params` 拒绝；有开壁时 `:schur_cg` 与 `:lagged` 也会被拒绝。压力钉随之消失：常数压力不再位于约化梯度的零空间，求解器不钉压力自由度，压力水平由 `wall_tn` 决定，`LAST_SEMSTOKES_PRESSURE_GAUGE` 报 `:none`。`wall_tn` 用的是总 Cauchy 牵引的**动态**压力分量而不是岩石静压，符号随外法向：顶壁取 `-p0`、底壁取 `+p0`。参数语义与所有被拒绝的配置见指南「边界条件」一节，完整配方见[算例](examples.md)的区域通道一节。

## 能算三维或球壳吗？

不支持三维，但已支持二维轴对称球壳（`AxisymmetricShell`，精确柱坐标度量 $2\pi r$ 与环向应变 $u\_x/r$ ，门禁 `G313`）。网格是二维四叉树，速度只有两个分量，生产几何包括二维笛卡尔盒、二维极坐标圆环（闭合周期环或楔形）、二维轴对称球壳以及变形二维 ALE 自由表面（`FreeSurfaceBox` / `FreeSurfaceAnnulus`，支持隐式 FSSA、调和光滑、地表过程、水/GIA 载荷与全 Newton–FSSA，门禁 `G309`、`G314`）；同时已支持局部守恒不连续压力 `SemDGP`、多岩性 `MaterialModel`、二维 `ThermoTable`、PIC/DG-SEM/CG-EV 组分场、Katz (2003) 部分熔融、无锁两相 Darcy–Stokes 压实、一维地核冷却与离散伴随求解（`G310`–`G315`）。真正三维与分布式内存并行不在实现范围内；能力边界的完整清单只在[验证](validation.md#适用范围与限制)的「这个求解器不能做什么」一节，其他页面都指向它。

## 为什么黏弹运行可能比它的 shear_modulus = 0 孪生运行更便宜？

因为 `G` 改变的是问题本身，而不只是增加开销：有效黏度按 `eta_eff = 1/(1/eta + 1/(G*dt))` 被 `G*dt` 从上方封顶，材料里远高于它的黏度被压平，Stokes 求解看到的对比度可以小几个数量级。实测的一轮成熟状态把材料对比度 3.3e6 压到有效约 5e2，同一原因下那一轮便宜了 33%——省下的是求解难度，不是这个机制的运行成本。黏弹卡因此是一个更软、也不同的问题，它的诊断量不是 `G = 0` 孪生卡的那一套；应力历史是网格上的张量状态，不是自由表面或地形。模型、区域报告与代价见指南「控制方程」一节。

## 网格为什么不再加密了？

先看 `frames/frame_meta.csv`：`leaves` 列是否顶到 `CASE_MAXLEAVES`、`nlev` 列是否顶到 `CASE_MAXLEV`，就知道撞的是哪个上限；两个都没到，再查 `CASE_WALLMIN` 与 `CASE_WALLSTRIP` 规定的壁面条带。`freeze` 模式本来就把 `amr_every` 设为 0，不加密。还有一种不是上限造成的情况：标准 Dörfler 标记的候选集可能因为被标记的叶全部位于 `max_level` 而为空，网格就停在最高层不再动；求解器为此提供**可选**的最高层回退 `amr_cap_aware`（库默认 `false`，要求 `amr_coarsen_gate = true`），它只是让这些周期继续推进，不是标准 Dörfler 性质，机制与实测见指南「自适应网格」一节。

## 输出数字是有量纲的吗？

内部求解采用无量纲变量：长度以盒高或圆环间隙为单位，温度以温差为单位，时间以 `d^2/kappa` 为单位，黏度以材料律单位再除以 `eta_ref`。如需在 SI / 地球动力学单位（`Myr`、`cm/yr`、`K`、`MPa`、`mW/m^2`、`km`、`Pa s`、`mGal`）与无量纲变量间双向换算或由实验室蠕变参数直接构造 `Params`，请使用 `MantleScales`（`src/physics/scales.jl`，门禁 `G308`）与 `params_from_si`。`eta_ref_scale` 也会让 `eta_ref` 报告以 Pa s 打印物理参考黏度。定义见指南「范围与记号」与「输出」两节。

## 为什么我的数字和算例页不一样？

算例页的数字是在记录环境下用八线程、Julia 1.12 实测的；不同机器、BLAS、线程数和自适应路径都会改变轨迹，所以普通运行只在容差意义上可复现，不是逐位一致。逐位复现要求同一次提交、同样的 Julia 与 BLAS、同样的线程数，并且显式固定 `linear = :direct`；`auto` 可能选到多重网格，而同一物理问题的多重网格解与直接解只在各自的残差容差内一致。比较时确认步号、参数卡和 `CASE_LINEAR` 相同，并注意冒烟测试不是结果；基准检查的容差性质见[验证](validation.md#自动测试与-provenance)。如果差异远超出容差，先按[快速开始](quickstart.md#出问题时)的「出问题时」一节检查配置守卫和 Stokes 残差。

## 怎么用 Python 读 history 和帧文件？

`history.csv` 是普通 CSV（表头加每步一行），用 `numpy.loadtxt` 或 `pandas.read_csv` 直接读，列名与含义见指南「输出」一节。`frames/frame_NNNNN_T.bin` 是 256 × 256 的小端 Float64，按 `x` 最快、然后 `y` 存储，`np.fromfile(path).reshape(256, 256)` 得到 `A[j, i]` 对应坐标 `(x_i, y_j)`，画图时用 `origin="lower"`。`frame_NNNNN_mesh.csv` 每叶一行，列是 `level, x0, y0, h`；`eta.bin` 与 `speed.bin` 每个速度节点一个 Float32，`nodes.bin` 每个节点两个 Float32（先 `x` 后 `y`）。`frame_meta.csv` 的列与 `ng` 的含义见指南「输出」一节。

## 怎么和 ASPECT 对照？

用 `aspect_runs/realistic/` 里的配置和 `realistic_composite` 插件跑 ASPECT 2.5.0-pre；tracked 圆环图的 ASPECT 侧在 `aspect_runs/annulus_realistic_demo/`；要对照同一个状态，用 `examples/import_aspect_state.jl` 把 ASPECT 检查点导入成 QuaST 检查点，再让两个代码从同一状态推进。先比 `Nu_top`，因为盒子的总热损是最尖锐的共同量；底壁通量要连同时间窗口一起引用，它会在早期瞬态变号。设置、窗口与实测差异见[验证](validation.md#跨代码对照)，那里也写明了哪些对照只是同组状态的一致检查、不是独立验证。

## 为什么区域算例不能和已发表模型直接比？

`examples/subduction_2d.jl` 是运动学热模型，`Ra = 0`，热浮力与相变浮力都关闭，相变只通过潜热起作用。它没有倾斜的俯冲板片界面、没有自由表面、没有组分场，也没有自洽的板片拖曳，对应的是平板块极限的 Couette–Poiseuille 流动，因此不能与楔形地幔流的发表数字直接比较。算例本身的检查标准与实测值见[算例](examples.md)的区域俯冲型算例一节，缺失物理的清单见[验证](validation.md#适用范围与限制)。

## 能在集群上跑，或者用 MPI 吗？

不能。代码只有共享内存线程，没有 MPI、分布式内存或 GPU 后端，一次运行是一个 Julia 进程，多节点并行不在实现范围内。直接分解是串行的 UMFPACK，`linear = :auto` 选中的无矩阵 V 循环最多用八个线程，所以单节点上给足内存比堆核更有效。生产 10 000 叶状态在多重网格路径上峰值常驻约 1.3 GB、直接路径约 2.4 GB，更大的问题先算内存；数据见指南「线程与内存」一节。

## 怎么运行测试套件？

全量套件用 `julia --project=. --threads=8 test/runtests.jl` 跑；单个门禁用 `julia --project=. test/run_gates.jl test/t_g<编号>_<名字>.jl`。`runtests.jl` 把每个门禁文件恰好包含一次，记录里的 `broken` 项是显式的 `@test_skip` 环境门禁（G209、G214），等待仓库不提供的依赖检查点，不是失败。全量运行在八线程上要半小时以上；完整总数、环境与两条 `broken` 的说明只记录在 [test/README.md](../../test/README.md)，本页不重复。CI 的门禁工作流是手动触发的，不随每次推送运行。

## 怎么报告 bug 或参与修改？

按 [CONTRIBUTING.md](../../CONTRIBUTING.md) 的说明提交：报告 bug 时给出 Julia 版本与线程数、完整的命令行、脚本或门禁文件及其模式、最后几行日志，以及所有偏离默认值的 `CASE_*` 旋钮；仓库的 issue 模板 `.github/ISSUE_TEMPLATE/bug_report.yml` 要的也是这些字段。改代码之前先读同一页的开发约定：时间对比必须在同一会话内做 A/B，声称不改变算术的改动必须逐位复现既有哈希，一次提交只带一个路径。安全问题的报告路径见 [SECURITY.md](../../SECURITY.md)，它同时说明数值精度和故意超大的运行不属于安全议题。

## 怎么引用 QuaST？

软件的元数据在 [`CITATION.cff`](../../CITATION.cff)：版本 **0.2.0**、MIT 许可、仓库地址，作者以 GitHub 别名 `edwardaud` 记录。`v0.2.0` 标签已经存在，但**还没有归档版本，也没有 DOI**；[可用性页](../paper/availability.md)里的 `<ZENODO-DOI>` 与 `<CONCEPT-DOI>` 都是占位符，正式发表前必须换成可解析的 DOI。引用时给出你克隆的仓库地址与提交，再按所用算例加引原始论文：Blankenbach 等（1989）用于 2b，Tosi 等（2015）用于 Case 1 与 5a，Davies 等（2022）用于二维圆环，跨代码对照用 ASPECT 的文献。引用任何具体数字时一并说明提交、Julia 版本和线程数：逐位可复现依赖这三者，而基准容差不依赖。

**下一步：** 全部文档的索引见[中文文档](README.md)。
