<p align="right"><a href="../en/examples.md">English</a> · <a href="../zh/examples.md">中文</a></p>

# 算例

本页是仓库附带的可运行算例清单：表中的每一行是一个算例，给出完整命令、八线程实测墙钟和用来核对的数；各节补充参数卡、额外命令与 caveat。命令都在仓库根目录的 POSIX shell 里执行；每个数字的验证依据、不确定度与适用范围见[验证](validation.md)，本页不重复。第一次使用先实例化工程（只跑一次）：

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

## 约定

墙钟是八线程墙钟，不是 CPU 时间；直接求解器在进程内串行，所以直接路径用不上另外七个线程。全新 Julia 进程里第一次调用驱动主要花在编译上（约 70 s），除特别注明外，表中的时间不含这次编译。

输出目录用 `CASE_OUT`（生产算例卡与区域算例）或 `ANN_REAL_OUT`（圆环真实算例卡）指定，blob 回归用 `BLOB_OUT`；`benchmark_cases.jl` 只在设了 `CASE_CKPT_DIR` 时写检查点。每次运行用一个独立目录：写进已有旧运行的目录会覆盖 `history.csv`、覆盖同名帧并向 `frame_meta.csv` 追加行，`CASE_OUT` 用绝对路径最稳妥。

| 算例 | 命令 | 八线程墙钟 | 核对点 |
|---|---|---|---|
| 生产算例卡，冒烟 | `CASE_OUT=out_julia/demo_smoke julia --project=. --threads=8 examples/case_realistic_2d.jl smoke` | 首次约 2 分钟；预热后 47.6 s | `Nu_top = 5.999881` |
| 圆环上的真实算例卡 | `ANN_REAL_OUT=out_julia/annulus_realistic/quast_theta_cap30 ANN_REAL_STEPS=60000 ANN_REAL_TSTOP=1.2e-4 ANN_REAL_FRAME=5 ANN_REAL_MAXLEAVES=30000 ANN_REAL_LINEAR=direct ANN_REAL_CHECKPOINT=out_julia/annulus_realistic/quast_theta_cap30.h5 ANN_REAL_CHECKPOINT_EVERY=100 julia --project=. --threads=8 examples/annulus_realistic_demo.jl` | 约 6.6 h（833 步） | `ANNULUS_REALISTIC_RESULT` 里 `steps=833`、`leaves_final=29872` |
| Blankenbach 2b（稳态） | `julia --project=. --threads=8 examples/benchmark_cases.jl 2b 3 0.2` | 20 530 s（约 5.7 h） | `Nu_top = 7.248805`，上下壁相差 0.03% |
| 二维圆环基准，`Ra = 1e5` | `ANN_CFL=0 ANN_DT0=1e3 ANN_MAXPIC=25 ANN_PIC_RELAX=0.5 ANN_TMIN=0 ANN_WINDOW=3 ANN_TSTOP=1e12 ANN_CKPT_DIR=out_julia/ann_ckpt julia --project=. --threads=8 examples/annulus_benchmark.jl 32x384` | 驱动 193 s，端到端约 4 分钟 | `steady=1` 且 `Nu_T = 9.89994` |
| blob 回归 | `BLOB_OUT=out_julia/blob julia --project=. --threads=8 examples/run_blob_kelly_1024.jl` | 141 s；含启动约 2.5 分钟 | `Tmax25 = 1.264329738` |
| 区域通道 | `julia --project=. --threads=8 examples/channel_flow_2d.jl` | 仿真 0.04 s；首次约 1 分钟（编译） | `err_u = 1.832e-14` |
| 区域俯冲型算例 | `julia --project=. --threads=8 examples/subduction_2d.jl validate` | 15 s | 13 项检查全部 PASS |
| 程序化调用 | `julia --project=. --threads=8 build_and_run.jl` | 首次约 84 s | `Nu_top = Nu_bot = 1.000783`（先把「以编程方式运行」的代码存成该文件） |

## 生产算例卡

`examples/case_realistic_2d.jl` 是 2.5 × 1 盒子上的生产算例：`Ra = 1e5`、`H = 10`，等应力复合流变，`z = 0.87` 与 `0.78` 两个相变并带逐相变潜热，四叉树 `p = 2`、`max_level = 7`、10 000 叶预算、每 5 步一次自适应，默认四壁自由滑移。初值、默认边界条件与全部开关见[用户指南](guide.md#控制方程)；边界条件的逐壁语义见[用户指南](guide.md#边界条件)。

七种模式都由 `CASE_STEPS` 设定步数上限，按绝对步号比较：`smoke` 10、`short` 150、`spinup` 10 000、`freeze` 20 000、`resume` 2 000、`wallrefine` 2 000、`symseed` 不跑步。表里的冒烟一行就是十步测试；预积分、冻结与续算的命令和文件约定归[快速开始](quickstart.md#停止与续跑)。

冒烟首次约两分钟，主要是 Julia 编译和第一次 Stokes 求解；本机预热后 47.6 s。收尾必须是 `[case] DONE mode=smoke steps=10` 加上下面这行：

```text
[case] final: Nu_top=5.999881 Nu_bot=-4.029590 Vrms=6.808435e+03 meanT=1.333328 closure=-8.794e-04 leaves=2644 N=11233
```

顶壁通量与传导值的相对误差是 2e-5；底壁比它的传导值低 0.74%，因为底边界层还在形成。冒烟不写检查点：输出目录里只有 `history.csv`（表头加 10 行）、`frames/` 下第 1、6、10 步各一帧，以及 3 行的 `frame_meta.csv`；文件格式见[用户指南](guide.md#输出)。

Maxwell 黏弹性默认关闭，最快看到它的方式是给冒烟加上 `CASE_SHEAR_MODULUS`：

```bash
CASE_OUT=out_julia/demo_ve CASE_STEPS=10 CASE_SHEAR_MODULUS=3.55e6 julia --project=. --threads=8 examples/case_realistic_2d.jl smoke
```

$G$ 是无量纲的，以参数卡的参考黏度与时间单位为单位；这次运行的头部行包含 `eta_ref=1 shear_modulus=3.55e+06`，后面是逐壁字段，`shear_modulus > 0` 时驱动额外打印两次 Maxwell 区域报告，模型、报告与代价见[用户指南](guide.md#控制方程)。

## 圆环上的真实算例卡

`examples/annulus_realistic_demo.jl` 把生产算例卡的物理搬到闭合圆环上：`PolarAnnulus(1.22, 2.22, 2π; seam=:periodic)`，间隙 `d = 1`；两圆自由滑移，内圆 `T = 1`、外圆 `T = 0`；`H = 10`、标定点的名义 `Ra = 1e5`，等应力复合流变，两个相变带逐相变潜热，`ev = 0.11`，无屈服与应变弱化；初值取环形基态加 `0.05 sin(πh) cos(2φ) + 0.02 sin(2πh) cos(4φ)`。ASPECT 对应侧在 `aspect_runs/annulus_realistic_demo/`，对比图见[这个 GIF](../assets/quast_vs_aspect_annulus_demo.gif)。

`H = 10` 时内圆基态传导通量为 −4.3058，逐壁 Nusselt 对按构造无定义；这张卡因此用 `nu_undefined = :nan` 运行：两列 Nu 历史是 NaN，驱动警告一次，状态与轨迹不受影响（默认是拒绝，G294 固定两种模式）。所以图与结果用 `V_rms`、平均 `T` 与 `T_max` 描述，不用 Nusselt 对。

这张卡的生产设置是 theta 指示子、`refine_frac = 0.2`、`coarsen_frac = 0.05`、30 000 叶预算、`max_level = 7`、壁面规则 5/0.1、无对称；cap-aware 最高层回退在这张 example 的生产默认里打开（`ANN_REAL_CAP_AWARE=0` 可关），但求解器关键字 `amr_cap_aware` 本身仍是 opt-in、库默认 `false`（见[用户指南](guide.md#自适应网格)）。生产命令用直接求解器，每 100 步写一个检查点，即表中圆环真实算例卡一行。

跟踪的这次运行从 640 叶的 level-3 环出发，在 `t_nd = 7.8009e-5` 处从检查点续跑，总计 833 步到 `t_nd = 1.200909e-4`：最终 29 872 叶（峰值 29 998，低于 30 000 预算）、43 次回退周期、实测 `Ra_interior = 3.501e7`，八线程约 6.6 h。帧流用 `profile = :state`；用 `ANN_REAL_RESTART` 续跑时帧流追加，不重写已有帧。卡片、逐帧数字与 provenance 在[伴生 JSON](../assets/quast_vs_aspect_annulus_demo.json)，变更记录见 [CHANGELOG](../../CHANGELOG.md) 的 `[Unreleased]`。

这是一张卡在两套代码上的演示，不是精度对照：两边各自用不同的积分器与步长序列、各自的自适应网格；ASPECT 侧设置见 [aspect_runs/annulus_realistic_demo/README.md](../../aspect_runs/annulus_realistic_demo/README.md)。回退是推进用的回退，不是标准 Dörfler 性质。

## Blankenbach 基准

2b 基准是 2.5 × 1 盒子，四壁自由滑移，`Ra = 1e4`，没有内部加热，黏度服从温度与深度的联合指数律：

$$
\eta = \exp(-bT + c(1-z)),
\qquad
b = \ln 16384,
\qquad
c = \ln 64,
$$

其中 $T$ 是温度， $z$ 是高度； $b$ 与 $c$ 的数值分别是 9.70406 与 4.15888。参考值是 Blankenbach 等（1989）表 9 的 `Nu = 6.9299`、`Vrms = 171.755`；脚本把它们打印在自己的结果旁边。

`examples/benchmark_cases.jl` 是推荐入口，从 ASPECT 自带的温度场起步——那份初值已经接近稳态，所以只需几千步而不是几万步。参数依次是 `算例 层级 tstop`，2b 的命令就是表中一行。level 3 把 5 × 2 基础网格细分三次，得到 40 × 16 个方格叶、640 叶，`p = 2`；`:auto` 在这个规模上解析为直接路径（规则见[用户指南](guide.md#线性求解器)）。实测 5 492 步、墙钟 20 530 s（约 5.7 h），跑完打印

```text
[2b] steps=5492 t=2.0001e-01 wall=20530 s  Nu_top=7.248805 Nu_bot=7.250974 Vrms=170.213063  leaves=640
[2b] reference Nu=6.929900 (4.60%)  Vrms=171.755000 (-0.90%)
```

两个壁面热流相差 0.03%，上下壁相等是无内热稳态的验收标准；两行末尾的 +4.60% 与 −0.90% 就是相对参考值的偏差。逐级收敛记录见[验证](validation.md#稳态基准)。

`Nu` 取的是边界层里的单侧梯度，均匀加密把算力摊在无关紧要的内部；壁面规则是解决之处，用参数卡的两个旋钮打开：

```bash
CASE_WALLMIN=5 CASE_INITREF=1 julia --project=. --threads=8 examples/benchmark_cases.jl 2b 4 0.2
```

`CASE_WALLMIN` 设置壁面条带内与壁面行的最小层级，`CASE_INITREF=1` 在初值上先做一轮自适应；两者都是 `benchmark_cases.jl` 的旋钮。壁面规则带来的实测变化（均匀 level 4 停在 +5.31%、壁面加密后 +0.90%、三种 `Nu` 定义的散布）见[验证](validation.md#稳态基准)。同一个入口还跑 1a、1b、1c、2a 与 Tosi 的 Case 1、5a。

## 二维圆环基准

`examples/annulus_benchmark.jl` 是 Davies 等（2022）与 ASPECT 文档的二维圆柱壳对流基准：等黏度 Boussinesq，`Ra = 1e5`，两圆面自由滑移，`R0 = 1.22`、`R1 = 2.22`（间隙是长度单位），无内部加热，论文 Eq. 41 初值，闭合周期圆环。[验证](validation.md#二维圆环)给出发表值、容差与分辨率记录，本节是命令。

已发表分辨率是 `128x1536`（ASPECT 级）与 `512x2048`（Firedrake 级），本机最大能跑前者（后者按实测每叶内存需要约 66–72 GB）。稳态用基准脚本文档化的松弛模式达到：取很大的固定步长，时间导数可忽略，于是每次能量求解都是稳态对流–扩散问题，步序列成为耦合稳态的阻尼 Picard 迭代。`32x384` 这一级实测驱动墙钟 193 s（连同启动与编译约四分钟），命令见表中二维圆环基准一行。要核对的是最后两行，结果行与它相对发表值的偏差：

```text
ANNULUS_RESULT L5 nx=32 ny=384 ... steps=6 ... NuT=9.899941 NuB=9.943853 Vrms=193.25842 meanT=0.382464 ... steady=1 ...
ANNULUS_DEV NuT_vs_aspect=3.6860% ... Vrms_vs_aspect=-0.0582% ... dNu_rel=-0.4426%
```

`steady=1` 表示写明的停止判据触发（相对 `theta`、`Nu_T` 与 `V_RMS` 的变化连续三步低于 `1e-6`）；要对照的数是 `Nu_T = 9.89994`、`Nu_B = 9.94385`、`V_RMS = 193.258`、`<T> = 0.382464`。再往上是 `64x768`（实测驱动墙钟 424 s）与 `128x1536`（1 391 s、峰值内存 13.7 GB、`Nu_T = 9.56743`，相对 ASPECT +0.20%）；被中断的运行会从 `out_julia/ann_ckpt/` 续跑，重跑同一条命令即可。不加 `ANN_*` 设置时脚本走时间精确的 `CFL = 1` 模式，那是物理瞬态，在这个分辨率下需要数千步；脚本头部文档化了每个旋钮与稳态判据。`demo` 令牌跑的是更早的等黏度演示，不是基准。

## blob 回归

blob 是 `Ra = 1e8` 的自适应路径回归。盒子 1 × 1，四壁自由滑移，内部加热 `H = 5`，黏度用与 2b 相同的双指数律，初值是传导基态叠一个高斯：

$$
\theta_0(x,z) = 0.12\exp\left[-\left(\frac{x-0.5}{0.12}\right)^2-\left(\frac{z-0.35}{0.10}\right)^2\right]\sin(\pi z),
$$

其中 $\theta\_0$ 是初始温度异常， $x$ 、 $z$ 是水平与竖直坐标。

脚本用 `p = 4`、直接求解器、每 5 步一次 Kelly 自适应、1 024 叶硬上限、最大层级 6，每 `4e-10` 存一帧到 `t = 1e-8`，帧网格 256 × 256。启动时只有输出目录里全是它自己的输出，它才会清空该目录；换路径请设 `BLOB_OUT`。本机八线程跑完 126 步用 141.3 s（含 Julia 启动约 2.5 分钟），停在 898 叶、25 帧。最后一行是

```text
FINAL frames=25 end_theta_sha256=a4fb8248558a5c8fb7c776a7d3364a981374f27533528ce56ea105542b8cdeda end_u_sha256=1cfcb5c63a476ed2e9a62e9700917ae718bc3165d9a485a9d54609a4844b0b51 Tmax25=1.264329738
```

`end_theta_sha256` 是逐位校验，`Tmax25` 是拿来比对的标量；摘要只在固定的 Julia、BLAS 和线程栈上逐位成立，`Tmax25` 则是平台容差内的检查。这个默认运行与 ASPECT 同一帧结果的对照、以及“经典分支的 2.87% 场级差没有在当前分支重测”的说明见[验证](validation.md#跨代码对照)。命令见表中 blob 回归一行。

## 区域通道

`examples/channel_flow_2d.jl` 是三种逐壁机制的组合演示：平面通道的上游壁给定入流法向速度，下游壁是带精确总牵引的 `:open` 壁，上下壁无滑移。三种壁型的语义见[用户指南](guide.md#边界条件)；本节是把三者组合成区域入流/出流问题的配方。

通道参数卡按 `(xminus, xplus, yminus, yplus)` 的顺序：

- 上游 x 壁：`:rigid`，`wall_un` 取入流剖面的法向速度 $u\_x(y)$ ，`wall_u` 是切向速度（纯法向入流时为零）。
- 下游 x 壁：`:open`，`wall_tn = -p_out`（出流的动压力），`wall_t` 是剪切牵引 $\eta\,\mathrm du\_x/\mathrm dy$ 。
- 顶壁与底壁：`:rigid` 或 `:free`；自由滑移时也可显式给 `wall_un = 0`。

入流壁必须是 `:rigid`：`:free` 壁的切向牵引为零，撑不住带剪切剖面在入口处的剪切；把同样的法向速度给在 `:free` 壁上得到的是另一个流动，实测为中心速度的 5.6%。三个相容条件让这个组合适定：质量由连续性固定，开壁的自由法向速度吸收不平衡量；压力水平由 `wall_tn` 的动压力（不是岩石静压）确定；至少一面 x 壁和一面 y 壁保留 Dirichlet 法向分量。

高度 $H$ 、长度 $L$ 、压力梯度 $G$ 、常黏度 $\eta$ 的通道，精确解是平面 Poiseuille： $u\_x = G y (H-y)/(2\eta)$ ，出流处外法向为 $+e\_x$ 的总牵引是 `wall_tn = -p_out`、`wall_t = G(H/2 - y)`。Q2 速度与 Q1 压力精确包含这个解，牵引的面求积对多项式数据也是精确的，所以量到的是线性求解的误差。演示脚本的命令见表，输出是

```text
[channel] steps=1 leaves=128 err_u=1.832e-14 err_uz=3.289e-14 err_p=4.567e-13 max|u|=0.250000
```

通道是 2 × 1，常黏度，由压力梯度驱动，`G = 2`，`p_out = 2`；`err_u` 是最大剖面误差除以中心速度 `GH^2/(8η) = 0.25`，`err_uz` 用同一尺度，`err_p` 是绝对误差。驱动编译好之后运行本身只要 0.04 s；全新进程约 1 分钟，几乎全是首次编译。若省略出流切向牵引（`wall_t = nothing`），开壁就是自由滑移出口，Poiseuille 剖面不再是精确解：这个差有界且局域，平面通道上是中心速度的 18%，其应变能是推导尺度的 2.4%。

## 区域俯冲

`examples/subduction_2d.jl` 是区域通道配方的生产用法。2 × 1 盒子（2 000 × 1 000 km）里，热软流圈从远场壁 `x = 0` 流入，在仰冲板块下方穿过，从海沟侧的开出流壁 `x = 2` 流出；冷表面随物质向海沟运动长出板块冷却边界层。这是运动学热模型：`Ra = 0`，热浮力与相变浮力都关闭，两个相变只通过潜热起作用。

```bash
julia --project=. --threads=8 examples/subduction_2d.jl validate
julia --project=. --threads=8 examples/subduction_2d.jl rheology
julia --project=. --threads=8 examples/subduction_2d.jl phases
julia --project=. --threads=8 examples/subduction_2d.jl full
julia --project=. --threads=8 examples/subduction_2d.jl converge
```

- `validate`：等黏度解析阶段，uniform level 3（512 叶），`linear = :direct`，15 s；13 项检查全部 PASS（速度 1.4e-14、压力 1.3e-12、净通量 9.0e-16）。
- `rheology`：`deta_T = 1e3` 的温度依赖黏度，240 步，积分到板块冷却状态，409 s；`Nu_top = 31.383`、`Nu_bot = 0.212`、`max|u| = 1.600e3 = U_p`、`delta(0.8) = 0.0522`（半空间 0.0519）、`delta(1.6) = 0.0739`（0.0734），表面异常通量 24.28 / 16.55 对 25.25 / 17.87。
- `phases`：加入 410 km 与 660 km 两个相变及其潜热，240 步，463 s；潜热系数 −0.051193 与 +0.105288。
- `full`：扩散-位错复合流变，写帧并带 `nu_cbf` / `extdiag` 额外列，154 s；`Nu_top = 31.374`、`Nu_bot = 0.283`、7 帧。
- `converge`：手动分辨率序列，149 s（60 步；含首次编译 220 s）；完整的 200 步序列是手动运行。

表里的墙钟是模式自身的计时，首次调用驱动还要加约 70 s 编译。检查分类是明确的：精确类（解析阶段的场、壁面通量与 `deta_T = 1` 延拓，1e-10 相对）是线性求解的舍入；守恒类是逐壁质量通量与净通量为零的恒等式；渐近类是相对半空间解的板块冷却剖面（温度与边界层厚度容差 10%、表面热流 15%）。开盒热收支与潜热焓恒等式只作为诊断量报告，不作为验收判据：侧壁的固定温度是 Dirichlet 反力，而库的一致性边界通量只实现上/下壁。出流切向牵引默认是 `CASE_WALL_T=rate`（参考通道的剪切率乘以远场黏度）；`CASE_WALL_T=stress` 在 10^3 反差下会困住一层 `max|u|` 约 1.7e5 的出流剪切层，所以不是默认。

本算例没有倾斜俯冲板片界面、没有自由表面、没有组分场，`Ra = 0` 使它只是运动学热模型；它对应平板块极限的 Couette–Poiseuille 流动，因此不能与楔形地幔流的发表数字直接比较（见[常见问题](faq.md)）。

## 以编程方式运行

`run_semquad_simulation` 接收一棵树、一张 `Params` 参数卡和一个初始温度异常。把下面这段存成 `build_and_run.jl`，它是完整的，每步打印一行历史。

```julia
using QuaST, Printf

qt = Quadtree(3; Lx=1.0, cells_x=2, cells_y=2)   # 2*2*4^3 = 256 叶
for _ in 1:3, lf in collect(qt.leaves)
    refine!(qt, lf)
end
balance!(qt)

pr = Params(Ra=1.0e4, H=0.0, eta_law=:expT, deta_T=1.0,
            Twall_top=0.0, Twall_bot=1.0, bc=:free)

ss = make_semstokes(qt, 2)
theta0 = [0.01 * cospi(x) * sinpi(y) for (x, y) in ss.su.coords]

res = run_semquad_simulation(qt, pr, theta0; p=2, tstop=Inf, maxsteps=20,
                             dt0=1.0e-4, dtmax=1.0e-4, cfl=0.0,
                             linear=:direct, verbose=false)
@printf("steps=%d t=%.6e leaves=%d N=%d\n",
        res.steps, res.t, length(res.qt.leaves), res.ss.su.N)
for (i, row) in enumerate(res.history)
    @printf("%3d %12.5e %10.5f %10.5f %10.5f\n", i, row[1], row[3], row[4], row[5])
end
@printf("last row: Nu_top=%.6f Nu_bot=%.6f Vrms=%.6f\n",
        res.history[end][3], res.history[end][4], res.history[end][5])
```

```bash
julia --project=. --threads=8 build_and_run.jl
```

首次约 84 s，几乎全是驱动第一次调用时的编译。历史每行是 `[t, dt, Nu_top, Nu_bot, Vrms, meanT, N, leaves, ...]`，所以 `row[3]`、`row[4]` 是壁面 Nusselt 数，`row[5]` 是 `Vrms`。输出以

```text
steps=20 t=2.000000e-03 leaves=256 N=1089
last row: Nu_top=1.000783 Nu_bot=1.000783 Vrms=2.762497
```

这两行收尾。最严格的检查是对称性：流场关于中轴反射对称，`Nu_top` 与 `Nu_bot` 必须打印出同一个数；差超过 `1e-6` 就说明 Stokes 或能量求解被干扰了。相对传导值 1 的 0.000783 偏移是 `t = 2e-3` 时的物理瞬态，不是求解误差；换一套 BLAS 重跑，`Nu` 与 `Vrms` 应在 `1e-5` 内一致。

## 数字在哪里核对

每节的命令都打印用来核对的数。这些数字是在记录环境（Julia 1.12、八线程）里实测的，普通运行只在容差意义上可复现：不同机器、BLAS、线程数与自适应路径都会改变轨迹，逐位复现的条件见[常见问题](faq.md)。基准数字的溯源记录在 [benchmarks/results/](../../benchmarks/results/README.md)：一个数一条记录，写明命令、输入卡与 SHA-256、分辨率、环境与日志 SHA-256；全量门禁记录只在 [test/README.md](../../test/README.md)；验证依据、不确定度与已知限制在[验证](validation.md)。发布元数据、许可与 DOI 的占位符状态见[可用性页](../paper/availability.md)。

## 下一步

- 每个数字的验证依据、不确定度与适用范围见[验证](validation.md)。
- 物理、边界条件、离散、自适应网格与全部参数见[用户指南](guide.md)；第一次运行之后要做某个具体改动，见[常见问题](faq.md)。
