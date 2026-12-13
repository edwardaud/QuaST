# QuaST Documentation

QuaST documentation is organized by **user intent** and strict **Diátaxis document types**. Every user-facing page serves one clear role — Tutorial, How-to, Reference, or Explanation — in both English and independently authored Chinese.

- **English portal:** [docs/en/README.md](en/README.md)
- **中文总入口：** [docs/zh/README.md](zh/README.md)

---

## Start by intent

| Goal | English | 中文 | Type |
|---|---|---|---|
| Install QuaST and finish a first verified run + ParaView VTU | [Quickstart tutorial](en/quickstart.md) | [快速上手教程](zh/quickstart.md) | Tutorial |
| Run daily box/annulus/periodic workflows, BCs, AMR, checkpoints, TOML/CLI, sweeps | [Essential workflows](en/howto-essentials.md) | [核心工作流操作指南](zh/howto-essentials.md) | How-to |
| Model composition (PIC / DG / EV), `ThermoTable`, Peierls, VEP + tensile cutoff, grain size | [Lithosphere, composition & rheology](en/howto-lithosphere-composition.md) | [岩石圈、组分与高级流变指南](zh/howto-lithosphere-composition.md) | How-to |
| Model ALE free surfaces, axisymmetric shells, `SemDGP`, melting, transient two-phase flow, core cooling | [Free surfaces, shells & planetary physics](en/howto-freesurface-planetary.md) | [自由表面、球壳与行星物理指南](zh/howto-freesurface-planetary.md) | How-to |
| Tune Newton–MG / Vanka, run Revolve adjoints & L-BFGS inversion, diagnose observables, run benchmarks | [Solvers, adjoints, diagnostics & benchmarks](en/howto-solvers-adjoints-benchmarks.md) | [求解器、伴随、诊断与基准指南](zh/howto-solvers-adjoints-benchmarks.md) | How-to |
| Check exact PDEs, signs, constitutive laws, and diagnostic formulas | [Governing equations](en/reference-equations.md) | [控制方程与物理公式参考](zh/reference-equations.md) | Reference |
| Look up `Params`, driver keywords, refusals, HDF5/TOML schemas, outputs | [Configuration, schemas & outputs](en/reference-config.md) | [配置参数、文件格式与输出参考](zh/reference-config.md) | Reference |
| Find CLI commands, modes, wall clocks, and reference numbers for `examples/` | [Shipped examples](en/examples.md) | [内置示例与基准脚本参考](zh/examples.md) | Reference |
| Understand discretization choices, AMR policy, solver trade-offs, and memory limits | [Numerical design & trade-offs](en/explanation-architecture-solvers.md) | [数值架构与求解器取舍说明](zh/explanation-architecture-solvers.md) | Explanation |
| Evaluate benchmark ladders, GCI uncertainty, ASPECT comparisons, and scope limits | [Validation evidence & scope](en/validation.md) | [验证证据与适用范围](zh/validation.md) | Explanation |

---

## Developer and archive documents

| Document | Purpose |
|---|---|
| [API reference](api.md) | Auto-generated index of all exported Julia symbols and docstrings (updated via `scripts/check_api.jl --write`). |
| [Code architecture](architecture.md) | Six-layer module layout, file ownership across `src/`, and include-order rules for contributors. |
| [Paper availability & citations](paper/availability.md) | Data/code availability templates, licences, and archive status for manuscripts. |
| [Benchmark provenance](../benchmarks/results/README.md) | Immutable per-number run records (CC0-1.0) with commands, card SHA-256s, and logs. |
| [Automated test suite](../test/README.md) | Canonical gate-file count and recorded assertion totals. |
