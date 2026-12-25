# QuaST

<p align="center">
  <b>基于 Julia 的二维谱元地幔对流求解器</b><br>
  2:1 平衡四叉树自适应网格 · 无矩阵几何多重网格与 Newton–Krylov · 单机多线程并行
</p>

<p align="right"><a href="README.md">English</a></p>

QuaST 面向二维热–化学地幔对流与岩石圈动力学模拟，求解不可压 Boussinesq 或可压缩非弹性（TALA/ALA）Stokes–能量耦合方程，并支持兼容可压缩非弹性近似的瞬态耦合两相 Darcy–Stokes 岩浆迁移。软件基于一套统一的 Gauss–Legendre–Lobatto 谱元离散（支持连续 `Q_p / Q_{p-1}` Taylor–Hood 与局部守恒不连续压力 `Q_p / P_{-(p-1)}` 单元、BDF2 能量及双网格守恒 ALE 输运），统一覆盖封闭及水平周期直角盒、二维极坐标圆环、二维轴对称球壳以及带隐式 FSSA 稳定化的 ALE 自由表面几何。

非线性求解支持 Picard、Walker–Ni QR Anderson 加速（`solve_semquad_stokes_anderson`）以及无矩阵 Newton–Krylov + 几何多重网格（含 Jacobi、SGS 与重叠速度块 Vanka 光滑子，非对称 `K + Kgeo` 切线支持内层 GMRES-MG；独立耦合 `(u, p)` 鞍点 Vanka 可通过 `make_semquad_vanka` 调用）。`linear = :auto` 按鞍点自由度规模与黏度反差自动在稀疏直接法和无矩阵多重网格之间切换；稳态、瞬态、Revolve 检查点离散伴随与 L-BFGS 反演同样支持稀疏直接法与零稀疏 `K` 组装的无矩阵 MG 求解。工作流既可编写 Julia 脚本，也可通过 `scripts/quast.jl` 直接运行内嵌编译数学表达式的 TOML 参数卡。

![QuaST 与 ASPECT 运行同一真实方盒算例对比](docs/assets/quast_vs_aspect_realistic.gif)

*QuaST（上）与 ASPECT（下）从完全相同初场出发模拟 2.5×1 真实地幔方盒：温度场、相对水平均值的温度异常、对数黏度及自适应网格层级。*

![闭合二维圆环上的真实地幔算例](docs/assets/quast_vs_aspect_annulus_demo.gif)

*将相同复合流变与双相变模型部署于闭合二维圆环（`theta`/0.2 搭配容量感知 AMR）。完整参数卡与逐帧溯源见 [quast_vs_aspect_annulus_demo.json](docs/assets/quast_vs_aspect_annulus_demo.json)。*

---

## 安装与首次运行

需 Julia 1.10 及以上版本（基准记录使用 1.12），外部依赖仅有由 `Manifest.toml` 锁定的 `HDF5.jl`：

```bash
git clone git@github.com:edwardaud/QuaST.git && cd QuaST
julia --project=. -e 'using Pkg; Pkg.instantiate()'
CASE_OUT=/tmp/quast_smoke julia --project=. --threads=8 examples/case_realistic_2d.jl smoke
```

冒烟测试推进 10 个自适应时间步（冷启动含 JIT 编译约 2 分钟，热运行约 48 秒），结束时输出：

```text
[case] final: Nu_top=5.999881 Nu_bot=-4.029590 Vrms=6.808435e+03 meanT=1.333328 closure=-8.794e-04 leaves=2644 N=11233
```

---

## 按使用目标进入文档

| 你想完成什么 | 推荐入口 | 文档类型 |
|---|---|---|
| 从零跑通第一个算例并导出 ParaView VTU 文件 | [快速上手教程](docs/zh/quickstart.md) | 入门教程 |
| 配置圆环、周期盒、自定义边界、AMR、检查点、TOML/CLI 与并发扫描 | [核心工作流操作指南](docs/zh/howto-essentials.md) | 操作指南 |
| 模拟化学组分（PIC / DG / EV）、`ThermoTable`、Peierls、VEP 拉伸截断或晶粒演化 | [岩石圈、组分与高级流变指南](docs/zh/howto-lithosphere-composition.md) | 操作指南 |
| 使用 ALE 自由表面、轴对称球壳、`SemDGP`、部分熔融、瞬态两相流或地核冷却 | [自由表面、球壳与行星物理指南](docs/zh/howto-freesurface-planetary.md) | 操作指南 |
| 调优 Newton–MG / Vanka、运行 Revolve 伴随与 L-BFGS 反演、提取观测量或跑基准 | [求解器、伴随、诊断与基准指南](docs/zh/howto-solvers-adjoints-benchmarks.md) | 操作指南 |
| 核对控制方程、符号约定、本构公式与诊断量定义 | [控制方程与物理公式参考](docs/zh/reference-equations.md) | 参考手册 |
| 查阅 `Params`、驱动关键字、拒绝清单、HDF5/TOML 格式与输出列 | [配置参数、文件格式与输出参考](docs/zh/reference-config.md) | 参考手册 |
| 查找内置脚本命令、模式、耗时与预期核对值 | [内置示例与基准脚本参考](docs/zh/examples.md) | 参考手册 |
| 理解离散配对、AMR 机制、线性/非线性求解器权衡与内存边界 | [数值架构与求解器取舍说明](docs/zh/explanation-architecture-solvers.md) | 原理阐释 |
| 评估收敛阶、GCI 不确定度、ASPECT 对比与能力适用边界 | [验证证据与适用范围](docs/zh/validation.md) | 原理阐释 |

完整导航（含 [API 文档](docs/api.md) 与贡献者[代码架构说明](docs/architecture.md)）见 [docs/README.md](docs/README.md)。

---

## 核心验证摘要

| 基准 / 校验项 | 实测结果 | 详细证据 |
|---|---|---|
| Blankenbach et al. (1989) 1a（5 级） | `Nu` 较文献 `4.884409` 偏 **+0.08%**（自身 GCI `0.083%`） | [稳态基准](docs/zh/validation.md#稳态与周期基准) |
| Davies et al. (2022) 二维圆环（128×1536） | `Nu_T` 较 ASPECT `9.548` 偏 **+0.20%**（位于 `0.462%` GCI 内） | [二维圆环](docs/zh/validation.md#二维圆环对流基准) |
| 导入 ASPECT 真实算例同态对比 | `Nu_top` 差 **0.000%**，`Nu_bot` 差 **+0.003%** | [跨软件对比](docs/zh/validation.md#跨软件对比与外部文献基准) |
| 边界条件解析解检验（Couette / Poiseuille / 区域） | Couette 速度 **7.6e-15**、Poiseuille **9.9e-15**、区域 **13/13** | [边界校验](docs/zh/validation.md#边界条件解析校验) |

外部与现代社区基准（King 2010 TALA/ALA、Davies 2.3、van Keken 1997 & 2008、Hager 1981、Crameri 2012、Schmeling 2008、Spiegelman 2016）及明确不涵盖范围（无三维、无 MPI）见[验证证据与适用范围](docs/zh/validation.md#适用范围与已知边界)；自动化测试总计见 [test/README.md](test/README.md)。

---

## 版本与开源协议

- **版本：** `0.2.0`（已创建 `v0.2.0` 标签，尚未在 Zenodo 归档或生成 DOI，[docs/paper/availability.md](docs/paper/availability.md) 中 DOI 为占位符）。
- **协议：** QuaST 源码采用 MIT 协议（[LICENSE](LICENSE)）；`examples/data/` 与 `benchmarks/results/` 下的基准数据及溯源档案采用 CC0-1.0；`aspect_runs/` 下的 ASPECT 插件遵循 GPL-2.0-or-later。
