<p align="right"><a href="../en/README.md">English</a> · <a href="../zh/README.md">中文</a></p>

# QuaST 中文文档导航

本套文档严格按**用户意图**与 **Diátaxis 四分法**组织：基础高频流程前置，进阶专题按研究方向拆分为独立操作分册，概念原理解析与参数查阅彼此独立，方便按需直达。

---

## 从零上手（入门教程）

- [快速上手教程](quickstart.md) — 安装 QuaST，跑通内置真实算例冒烟测试，编写第一段 Julia 模拟脚本并导出 ParaView `.vtu` 文件。

---

## 解决具体任务（操作指南分册）

日常使用先读**核心工作流**，再按课题方向翻阅对应专题分册：

1. **核心工作流（日常高频场景）：** [核心工作流操作指南](howto-essentials.md) — 极坐标圆环与 `:periodic_x` 水平周期盒、逐壁面 `:open`/`:rigid` 与 `:robin`/`:flux` 热边界、组合 AMR、HDF5 检查点续算、内嵌安全数学表达式的 TOML 参数卡、声明式后处理与 `scripts/quast.jl` 命令行、并发 `SolverContext` 扫描、ParaView 导出及常见故障排查。
2. **专题分册一——岩石圈、组分与高级流变：** [岩石圈、化学组分与高级流变指南](howto-lithosphere-composition.md) — PIC 示踪粒子 / DG-SEM / CG-EV 三类组分输运、多岩性 `MaterialModel` + 二维 `ThermoTable` + `MantleScales` SI 换算、Peierls 蠕变、带 Rankine 拉伸截断与欧拉应力对流的严格 VEP 返回映射与精确耗散、以及晶粒尺寸演化损伤。
3. **专题分册二——自由表面、球壳与行星物理：** [自由表面、轴对称球壳与行星物理指南](howto-freesurface-planetary.md) — `FreeSurfaceBox`（封闭或 `:periodic_x`）+ 隐式 FSSA + 地表过程与水/冰载荷、`FreeSurfaceAnnulus` + 调和网格光滑、`AxisymmetricShell` + 不连续压力 `SemDGP`、Katz (2003) 熔融 + 一维地核冷却、稳态与瞬态耦合两相 Darcy–Stokes 流动及孔隙度/挥发分输运。
4. **专题分册三——求解器调优、伴随反演与地球物理诊断：** [求解器加速、伴随反演、地球物理诊断与基准对比指南](howto-solvers-adjoints-benchmarks.md) — 无矩阵 Newton–Krylov + GMG 与 Vanka 块光滑子、稳态/瞬态/Revolve 离散伴随与 Hilbert 空间 L-BFGS 反演、动力地形/重力/大地水准面/板块性/地震波速诊断，以及 ASPECT、外部与现代社区基准比对。

---

## 精确查阅（参考手册）

- [控制方程与物理公式参考](reference-equations.md) — 完整偏微分方程、正负号约定、流变/熔融/两相/地核冷却/ALE 公式、诊断与伴随方程定义。
- [配置参数、文件格式与输出参考](reference-config.md) — 全部 `Params` 字段、`run_semquad_simulation` 关键字、参数拒绝清单、返回结构、`history.csv`、帧文件、HDF5 v2、TOML v1 及 `CASE_*` 环境变量。
- [内置示例与基准脚本参考](examples.md) — `examples/` 下全部脚本的命令、模式、耗时与核对指标。
- [Julia API 参考](../api.md) — 自动生成的公开导出符号与文档字符串索引（英文）。

---

## 理解原理与证据（原理阐释）

- [数值架构与求解器取舍说明](explanation-architecture-solvers.md) — 连续与不连续压力对比、平衡 AMR 与防冻结机制、直接法 vs 无矩阵多重网格与 Vanka 块光滑子、Picard vs Newton–MG、Revolve 检查点与 Sobolev L-BFGS 预条件、`eta_ref` 与黏弹反差坍缩、瞬态两相模式及三类努塞尔数的差异。
- [验证证据与适用范围](validation.md) — Blankenbach、Tosi、二维圆环、King (2010)、Davies 2.3、van Keken (1997 & 2008)、Hager (1981)、Crameri (2012)、Schmeling (2008)、Spiegelman (2016) 与孤波基准表、GCI 不确定度、ASPECT 对比分析、黏弹校验与明确能力边界。
