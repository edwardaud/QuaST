# QuaST

<p align="center">
  <b>二维地幔对流的谱元法求解器</b><br>
  自适应四叉树 · 无矩阵多重网格 Stokes 求解
</p>

<p align="right"><a href="README.md">English</a></p>

QuaST 用于求解二维笛卡尔盒子、二维极坐标圆环（楔形或闭合周期环）、二维轴对称
球壳（`AxisymmetricShell`）或变形任意拉格朗日–欧拉（ALE）自由表面
（`FreeSurfaceBox` / `FreeSurfaceAnnulus`，支持 Kaus 2010 / Rose et al. 2017
隐式 FSSA 稳定化、调和/加权 Laplace 网格光滑、地表过程与水/冰载荷）上的不可压
Boussinesq 或滞弹性（TALA/ALA）Stokes–能量方程。速度与压力采用
Gauss–Legendre–Lobatto 节点上的 Taylor–Hood `Q_p / Q_{p-1}` 或局部守恒不连续压力
`Q_p / P_{-(p-1)}`（`SemDGP`）单元；网格是 2:1 平衡四叉树；温度采用 BDF2 推进。
非线性步支持 Picard 迭代或全正交无矩阵 Newton–Krylov + GMG（`pic_mode = :newton`，
含 Newton–FSSA）；鞍点可用稀疏直接分解或矩阵无关几何多重网格求解，`linear = :auto`
会根据鞍点规模和黏度对比自动选择。全部几何共用同一套离散，几何/映射层把映射度量
带入装配、诊断、离散伴随求解与带容器版本控制的 HDF5 checkpoint。

![QuaST 与 ASPECT 运行同一个真实算例](docs/assets/quast_vs_aspect_realistic.gif)

*真实 2.5 × 1 地幔算例：上排 QuaST、下排 ASPECT，从同一初值出发；四列分别
为温度、相对水平平均的温度异常、对数黏度、按细化层级着色的网格。*

![闭合二维圆环上的真实地幔算例](docs/assets/quast_vs_aspect_annulus_demo.gif)

*同一套物理在闭合圆环、完整活跃窗口上的结果，两套代码各自使用自适应网格。
这是圆环演示的生产设置（`theta`/0.2 + cap-aware AMR），不是精度对比；
算例卡与逐帧 provenance 见 [JSON sidecar](docs/assets/quast_vs_aspect_annulus_demo.json)，
证据讨论见[验证页](docs/zh/validation.md)。*

## 概览

- **物理**：Boussinesq 与可压缩滞弹性（TALA/ALA）方程、复合扩散–位错–Peierls 蠕变、
  随深度变化的 Drucker–Prager 屈服、应变弱化、真黏弹塑（VEP）试应力返回映射、
  古瓦特计晶粒尺寸演化与损伤、多岩性 `MaterialModel` 混合、空间/热变物性
  `k`/`H`/`G`、含潜热相变、共转 Maxwell 黏弹性、Katz (2003) 橄榄岩部分熔融、
  无锁 McKenzie (1984)/Dannberg–Heister (2016) 两相 Darcy–Stokes 压实、
  一维地核冷却（`CoreCoolingModel`）、拉格朗日 PIC 示踪粒子（含粒子携带塑性应变
  与应力历史）或高分辨率欧拉 DG-SEM / CG-EV 组分场，以及二维积分点多岩性
  Perple_X / HeFESTo / BurnMan `ThermoTable` 状态方程。
- **几何与边界**：二维笛卡尔盒、二维极坐标圆环（楔形或闭合周期环）、二维轴对称球壳
  （`AxisymmetricShell`）及变形 ALE 自由表面（`FreeSurfaceBox` /
  `FreeSurfaceAnnulus` + 隐式 FSSA、调和光滑、地表过程与水/GIA 载荷）；连续
  `Q_{p-1}` 或局部守恒不连续 `P_{-(p-1)}`（`SemDGP`）压力；逐壁自由滑移、无滑移
  或开口边界，支持时变 `(x, y, t)` 闭包与 Neumann/Robin 热边界。
- **求解器与自适应**：矩阵无关几何多重网格（`linear = :auto` / `:mg`）、全正交
  无矩阵 Newton–Krylov + GMG（`pic_mode = :newton`，含 Newton–FSSA）、稳态与
  瞬态离散 Stokes–能量伴随求解、梯度跳变与加权 `:composite` 组合 AMR 指示子、
  确定性单机多线程加速、可重入并发 `SolverContext`、VTU/VTP/PVD/HDF5+XDMF 导出、
  TOML 参数卡以及带容器版本控制的 HDF5 checkpoint 逐位重启。
- **地球动力学诊断与算例**：Zhong (1993) CBF 动态地形、二维笛卡尔/柱面重力与大地水准面
  异常、Tackley (2000) 板块性诊断、地震波速（`Vp`/`Vs`）异常、`MantleScales` SI
  物理单位换算，以及真实 2.5 × 1 生产卡、Blankenbach、King (2010)、Davies (2022)、
  van Keken (1997)、Crameri (2012) 与区域通道/俯冲算例。

QuaST 有意不覆盖的内容见[验证页](docs/zh/validation.md#适用范围与限制)的 Scope 一节。

## 安装与第一个结果

```bash
git clone git@github.com:edwardaud/QuaST.git && cd QuaST
julia --project=. -e 'using Pkg; Pkg.instantiate()'
CASE_OUT=/tmp/quast_smoke julia --project=. examples/case_realistic_2d.jl smoke
```

第三条命令运行真实算例卡的前十步：第 5、10 步会自适应网格，结果写入
`CASE_OUT` 下的 `history.csv` 与 `frames/`，最后打印
`[case] DONE mode=smoke steps=10`。每次运行都应显式设置 `CASE_OUT`，否则
结果会写入仓库的 `out_julia/`。首次运行约两分钟，主要是编译时间。

记录检查所用版本为 Julia 1.12；`Project.toml` 允许 1.10 及以上。smoke 只是
冒烟测试，不是结果；输出文件、最先要改的设置和常见故障见
[快速开始](docs/zh/quickstart.md)。

## 验证

| 检查 | 结果 | 说明 |
|---|---|---|
| Blankenbach et al. (1989) case 1a，level 5 | `Nu` 相对发表值 4.884409 为 **+0.08%**（自身 GCI 0.083%） | [验证](docs/zh/validation.md#稳态基准) |
| 二维圆环，ASPECT 类 128 × 1536 分辨率 | `Nu_T` 相对 ASPECT 9.548 为 **+0.20%**，位于本次运行自身 0.462% GCI 之内 | [验证](docs/zh/validation.md#二维圆环) |
| 从 ASPECT 导入状态后两套代码推进 | `Nu_bot` **+0.003%** | [验证](docs/zh/validation.md#跨代码对照) |
| 边界条件对精确解 | traction Couette `u` **7.6e-15**、`p` **2.6e-12**；Poiseuille `u` **9.9e-15**；区域检查 13/13 | [验证](docs/zh/validation.md#边界条件) |

收敛数据、三种 Nusselt 约定、黏弹性检查和证据边界都在
[验证页](docs/zh/validation.md)。自动门禁套件只在
[test/README.md](test/README.md) 记录一次。

## 文档

[文档地图](docs/README.md)列出全部页面和阅读顺序。首次使用依次读
[快速开始](docs/zh/quickstart.md)、[算例](docs/zh/examples.md)，再按需查阅
[用户指南](docs/zh/guide.md)。证据在[验证页](docs/zh/validation.md)，常见改动
在[常见问题](docs/zh/faq.md)，代码布局在[架构页](docs/architecture.md)。

## 发布与许可

软件包采用 MIT 许可，见 [LICENSE](LICENSE)。当前版本为 **0.2.0**。`v0.2.0`
标签已存在，但**尚未产生归档版本和 DOI**；
[docs/paper/availability.md](docs/paper/availability.md) 中的
`<ZENODO-DOI>`/`<CONCEPT-DOI>` 是占位符。该页还记录基准 provenance、数据许可
（CC0-1.0）以及 ASPECT 插件的 GPL-2.0-or-later 许可。

**下一步：**[快速开始](docs/zh/quickstart.md) · [文档地图](docs/README.md)
