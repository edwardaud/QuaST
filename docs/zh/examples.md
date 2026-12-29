<p align="right"><a href="../en/examples.md">English</a> · <a href="../zh/examples.md">中文</a></p>

# 内置示例与基准脚本参考

- **文档类型：** 参考手册（Reference）
- **适用读者：** 需要直接查阅 `examples/` 下全部可执行脚本的命令行参数、运行模式、环境变量、耗时与核对指标的使用者。
- **前置条件：** 已在仓库根目录执行过一次 `julia --project=. -e 'using Pkg; Pkg.instantiate()'`。
- **阅读后你将获得：** QuaST 0.2.0 随库附带的所有生产算例、基准脚本与校验工具的完整速查目录。

---

## 运行约定

- 所有命令均在仓库根目录的 POSIX Shell 中执行。
- 每次运行建议单独指定输出目录：方盒与区域算例用 `CASE_OUT`，圆环真实算例用 `ANN_REAL_OUT`，热羽流回归用 `BLOB_OUT`。不指定时默认写入 `out_julia/`（已列入 `.gitignore`）。
- 耗时均测自 Julia 1.12、8 线程、25 GB 内存环境。新进程首次调用 `run_semquad_simulation` 包含约 60–70 s 的 JIT 编译时间（表中标为“冷启动”），同进程后续调用不含编译开销（“热运行”）。直接法求解器为单线程稀疏分解。
- 全部参数含义查[配置参数、文件格式与输出参考](reference-config.md)；各基准的收敛阶、GCI 不确定度与跨软件对比分析见[验证证据与适用范围](validation.md)。

---

## 核心算例速查表

| 算例 | 启动命令 | 8 线程挂钟耗时 | 关键核对值 |
|---|---|---|---|
| 真实方盒冒烟测试 | `CASE_OUT=out_julia/demo_smoke julia --project=. --threads=8 examples/case_realistic_2d.jl smoke` | 冷启动 ~2 min；热运行 47.6 s | `Nu_top = 5.999881`，`leaves = 2644` |
| 圆环真实算例 | `ANN_REAL_OUT=out_julia/annulus_realistic/quast_theta_cap30 ANN_REAL_STEPS=60000 ANN_REAL_TSTOP=1.2e-4 ANN_REAL_FRAME=5 ANN_REAL_MAXLEAVES=30000 ANN_REAL_LINEAR=direct ANN_REAL_CHECKPOINT=out_julia/annulus_realistic/quast_theta_cap30.h5 ANN_REAL_CHECKPOINT_EVERY=100 julia --project=. --threads=8 examples/annulus_realistic_demo.jl` | 6.6 h | `ANNULUS_REALISTIC_RESULT`，`steps=833`，`leaves_final=29872` |
| Blankenbach 2b（3 级） | `julia --project=. --threads=8 examples/benchmark_cases.jl 2b 3 0.2` | 20 530 s（~5.7 h） | `Nu_top = 7.248805`，顶底 `Nu` 相差 ≤ 0.03% |
| 二维圆环基准（32×384） | `ANN_CFL=0 ANN_DT0=1e3 ANN_MAXPIC=25 ANN_PIC_RELAX=0.5 ANN_TMIN=0 ANN_WINDOW=3 ANN_TSTOP=1e12 ANN_CKPT_DIR=out_julia/ann_ckpt julia --project=. --threads=8 examples/annulus_benchmark.jl 32x384` | 求解器 193 s；端到端 ~4 min | `steady=1`，`Nu_T = 9.89994` |
| 外部文献基准（King / Davies 2.3 / van Keken） | `julia --project=. --threads=4 examples/benchmark_external.jl king`（可选 `davies`、`vankeken`、`all`） | 单组 ~1–4 min | King ALA `Di=0.25`：`Nu_cbf = 4.4149`，`Vrms = 39.957` |
| 现代社区基准（Hager / Crameri / Schmeling / Spiegelman / van Keken 2008） | `julia --project=. --threads=4 examples/benchmark_modern.jl all`（可选 `hager`、`crameri`、`schmeling`、`spiegelman`、`vankeken`） | 4 线程全套 ~230 s | Hager `G(m=1, 30x) = +0.12586`；Crameri `h_peak = 615.3 m`；van Keken 2a `||T_wedge|| = 1003.23 C` |
| 自适应热羽流回归 | `julia --project=. --threads=8 examples/run_blob_kelly_1024.jl` | 99 s；含启动 ~2 min | `Tmax25 = 1.257959253` 及两组 SHA-256 |
| 区域槽流（Poiseuille） | `julia --project=. --threads=8 examples/channel_flow_2d.jl` | 求解 0.04 s；冷启动 ~1 min | `err_u = 1.832e-14`，`err_p = 4.567e-13` |
| 区域俯冲（`validate`） | `julia --project=. --threads=8 examples/subduction_2d.jl validate` | 热运行 15 s | 13 / 13 项解析校验全部通过 |

---

## 生产方盒算例（`examples/case_realistic_2d.jl`）

- **物理与网格：** 2.5×1 直角盒，`H = 10`，复合流变标定点名义 `Ra = 1e5`，复合等应力流变，410 km 与 660 km 双相变及逐相变潜热；`p = 2` 平衡四叉树每 5 步自适应，单元上限 10 000。
- **支持模式：** `smoke`、`short`、`spinup`、`freeze`、`wallrefine`、`resume`、`symseed`。全部 `CASE_*` 环境变量见[配置参数、文件格式与输出参考](reference-config.md#examplescase_realistic_2djl-环境变量)。
- **冒烟模式预期输出：**

```text
[case] final: Nu_top=5.999881 Nu_bot=-4.029590 Vrms=6.808435e+03 meanT=1.333328 closure=-8.794e-04 leaves=2644 N=11233
```

- **开启 Maxwell 黏弹性的冒烟变体：**

```bash
CASE_OUT=out_julia/demo_ve CASE_STEPS=10 CASE_SHEAR_MODULUS=3.55e6 \
  julia --project=. --threads=8 examples/case_realistic_2d.jl smoke
```

启动头信息会打印 `eta_ref=1 shear_modulus=3.55e+06`，并在首个应力步与结束时各输出一次 Maxwell 力学区间报告。

- **长时间运行与续算：** `spinup` 每 200 步写检查点；`freeze <ckpt.h5>` 冻结网格（`amr_every = 0`）继续积分；`resume <ckpt.h5>` 保持自适应继续积分。续算请更换新的 `CASE_OUT`，且 `CASE_STEPS` 为绝对步数上限。

---

## 圆环真实算例（`examples/annulus_realistic_demo.jl`）

- **物理与网格：** 将方盒生产卡的复合流变与双相变迁移到闭合周期圆环（`R0 = 1.22`、`R1 = 2.22`，层厚 `d = 1`，自由滑移），参数与辅助函数位于 `examples/annulus_realistic_card.jl`。
- **自适应策略：** 每 5 步执行一次平衡 AMR，指示子为 `theta`，`refine_frac = 0.2`，壁面 0.1 宽度条带最低 5 级，`max_level = 7`，上限 30 000 单元，并默认启用**容量感知最高级降级回退**（库级默认关闭，仅该算例脚本开启）。
- **实测结果（8 线程）：** 共推进 833 步至 `t_nd = 1.200909e-4`，终态 29 872 单元（峰值 29 998），触发 43 次降级回退，内部实际瑞利数 `Ra_interior = 3.501e7`，耗时 6.6 h。每 100 步保存检查点，可通过 `ANN_REAL_RESTART` 断点续算。
- **壁面通量说明：** 圆环内加入 `H = 10` 后，传导径向背景通量在内圆处变号，`Nu_T` 与 `Nu_B` 数学上无定义。脚本显式传入 `nu_undefined = :nan`，打印一次提示并关闭稳态判据，以 `V_rms`、平均温度及最高温度作为诊断量。逐帧元数据记录于 [quast_vs_aspect_annulus_demo.json](../assets/quast_vs_aspect_annulus_demo.json)。

---

## Blankenbach 与 Tosi 基准（`examples/benchmark_cases.jl`）

- **调用格式：** `julia --project=. --threads=8 examples/benchmark_cases.jl <case> <level> <tstop>`
- **内置算例标识：** `1a`、`1b`、`1c`、`2a`、`2b`、`tosi1`、`tosi5a`。
- **可选环境变量：** `CASE_WALLMIN`（壁面条带及壁面单元最低加密级）、`CASE_INITREF=1`（对初场先做一次自适应加密）、`CASE_CKPT_DIR`（设置后写入检查点）。
- **带壁面加密的 2b 命令示例：**

```bash
CASE_WALLMIN=5 CASE_INITREF=1 julia --project=. --threads=8 examples/benchmark_cases.jl 2b 4 0.2
```

- **3 级 2b 预期结束行：**

```text
[2b] steps=5492 t=2.0001e-01 wall=20530 s  Nu_top=7.248805 Nu_bot=7.250974 Vrms=170.213063  leaves=640
```

---

## 二维圆环对流基准（`examples/annulus_benchmark.jl`）

- **算例设置：** 等黏度 Boussinesq 对流，`Ra = 1e5`，`R0 = 1.22`、`R1 = 2.22`，自由滑移闭合周期环，采用 Davies et al. (2022) Eq. 41 初场。
- **可选分辨率：** `16x192`、`32x384`、`64x768`、`128x1536`；另附 `demo` 模式（早期等黏度动画脚本，非基准测试）。
- **稳态松弛环境变量：** `ANN_CFL=0`、`ANN_DT0=1e3`、`ANN_MAXPIC=25`、`ANN_PIC_RELAX=0.5`、`ANN_TMIN=0`、`ANN_WINDOW=3`、`ANN_TSTOP=1e12`、`ANN_CKPT_DIR`（中断后用相同命令即可自动续算）。不传 `ANN_*` 变量则进入 `CFL = 1` 瞬态时间推进。
- **32×384 预期输出：**

```text
ANNULUS_RESULT L5 nx=32 ny=384 ... steps=6 ... NuT=9.899941 NuB=9.943853 Vrms=193.25842 meanT=0.382464 ... steady=1 ...
ANNULUS_DEV NuT_vs_aspect=3.6860% ... Vrms_vs_aspect=-0.0582% ... dNu_rel=-0.4426%
```

---

## 外部文献基准套件（`examples/benchmark_external.jl`）

- **调用格式：** `julia --project=. --threads=4 examples/benchmark_external.jl [king|davies|vankeken|all]`
- **子套件与预期结果：**

| 参数 | 对应文献基准 | 分辨率与数值方法 | 预期核对值 |
|---|---|---|---|
| `king` | King et al. (2010) 可压缩对流（`Ra = 1e4`，`Di = 0.25, 0.50`，TALA 与 ALA） | 16×16（`L4`），CBF | ALA `Di = 0.25`：`Nu_cbf = 4.4149`、`Vrms = 39.957`；TALA `Di = 0.25`：`4.4248` / `40.048`；ALA `Di = 0.50`：`3.8227` / `35.938` |
| `davies` | Davies et al. (2022) Case 2.3（`Ra = 1e3`， $\eta = 1000^{-T}$ ） | 8×96 与 16×192，阻尼稳态松弛，CBF | 16×192：`Nu_T = 5.1149`、`Nu_B = 5.1079`、`Vrms = 79.314`、`<T> = 0.5793` |
| `vankeken` | van Keken et al. (1997) Rayleigh–Taylor 1a & 1b（`Lx = 0.9142`，PIC 示踪粒子） | 32×32（`L5`，脚本默认）/ 16×16（`L4`），每单元 25 粒子 | 1a（`L5`，`deta_C = 1`）：`Vrms_peak = 0.003122`（`t_peak = 218.8`）；1b（`deta_C = 0.1`）：`L4` 为 `0.009579`（`t_peak = 77.0`），`L5` `:lumped` 为 `0.008964`（`t_peak = 74.0`） |

---

## 现代地球动力学社区基准套件（`examples/benchmark_modern.jl`）

- **调用格式：** `julia --project=. --threads=4 examples/benchmark_modern.jl [hager|crameri|schmeling|spiegelman|vankeken|all]`
- **全套实测耗时：** 4 线程 229.8 s（Julia 1.12.7，含冷启动 JIT）；完整结果档案见 [quast-modern-benchmarks_x2.md](../../benchmarks/results/quast-modern-benchmarks_x2.md)，由门禁 `G317` 自动断言。

| 参数 | 对应文献基准 | 分辨率与数值方法 | 预期核对值 |
|---|---|---|---|
| `hager` | Hager & O'Connell (1981) / Richards & Hager (1984) 地形与大地水准面响应核 | `24×12` `:periodic_x` 方盒（`Q2/Q1`），波数 `m = 1, 2, 4` | 等黏度 `max_err_G = 7.95e-5`；30 倍分层 `G(m=1) = +0.12586`（解析 `+0.12597`）、`G(m=2) = +0.02230`、`G(m=4) = -0.00199` |
| `crameri` | Crameri et al. (2012) Case 2 地幔羽流顶托（`0–20 Myr`） | `28×7` + 顶壁加密（448 单元），ALE `FreeSurfaceBox` + FSSA + 每单元 25 粒子 | `dt = 0.5 Myr` 时 `h_peak = 615.3 m`（`15 Myr`）；`dt = 1.0 Myr` 时 `603.7 m`（差异 `-1.9%`，FSSA 稳定） |
| `schmeling` | Schmeling et al. (2008) Case 1 自发自由俯冲（`0–15 Myr`） | `30×7`（210 单元），ALE `FreeSurfaceBox` + FSSA + PIC 粒子 | 15 Myr 板片尖端深度 `z_tip`：`:harmonic` `580.7 km`、`:geometric` `264.8 km`、`:arithmetic` `215.2 km`；海沟深度 `-6.64` 至 `-4.42 km` |
| `spiegelman` | Spiegelman et al. (2016) / Kaus (2010) 黏塑性剪切带（`40×10 km`） | `24×6`（144 单元），顶壁 `:open`，`:harmonic`/`:perzyna` 黏塑性 + Rankine 拉伸截断；支持 `solver = :picard \| :anderson \| :newton`、`yield_damper_Pa_s`、`refine_center` 及 `:direct`/`:mg` | 挤压 `phi=0/30` 倾角 `44.55 / 33.23 deg`；拉张 `phi=30` 加 `yield_tensile=10 MPa`：`p_min = -10.3 MPa`，顶壁最大应力下降 `31%` |
| `vankeken` | van Keken et al. (2008) Cases 1a & 2a 俯冲带热结构 | `1 469` 单元 AMR 温度网格 + `160` 贴体地幔楔 Stokes 网格 | Case 1a Stokes：`371.6 / 498.8 / 857.5 C`；Case 2a 橄榄石扩散蠕变：`544.6 / 597.5 / 1003.2 C`（地幔楔范数偏差 `+0.003%`） |

---

## 统一 TOML 与检查点命令行工具（`scripts/quast.jl`）

| 子命令 | 启动命令 | 作用 |
|---|---|---|
| `validate` | `julia --project=. scripts/quast.jl validate card.toml` | 校验 TOML 字段白名单、编译数学表达式、构造网格并打印几何与自由度摘要。 |
| `run` | `julia --project=. --threads=4 scripts/quast.jl run card.toml --out out_julia/run1` | 调用 `run_toml_card` 一键运行参数卡并自动挂载 `[initial_condition]` 与 `[postprocess]` 回调（支持 `--maxsteps`、`--tstop`、`--verbose`、`--quiet`）。 |
| `inspect` | `julia --project=. scripts/quast.jl inspect state.h5` | 查看 HDF5 检查点格式版本、时刻/步数、自由度、启用物理场及配置记录（也接受 `.toml`）。 |
| `export` | `julia --project=. scripts/quast.jl export state.h5 out.vtu --mode biquadratic` | 将 HDF5 检查点直接导出为 VTU 或 HDF5+XDMF（支持 `--card`、`--mode`、`--ascii`）。 |

---

## 自适应热羽流回归（`examples/run_blob_kelly_1024.jl`）

- **算例设置：** 1×1 自由滑移盒，`Ra = 1e8`，`H = 5`，温深双指数黏度，高斯热异常初场，`p = 4` 直接法，每 5 步自适应，`max_level = 6`，`max_leaves = 1024`，每 `4e-10` 输出一帧 `256×256` 栅格直至 `t = 1e-8`（共 25 帧）。
- **输出控制：** 通过 `BLOB_OUT` 指定目录（若目录内仅含既有热羽流输出，启动前会自动清理）。
- **预期结果（126 步，终态 550 单元，`N = 9461`）：**

```text
FINAL frames=25 end_theta_sha256=bfa166c1e41743f5322bd1c808830b7dda359d9206c311084b0f78318976f754 end_u_sha256=159b196c0a2e53eeec2de9c184368e992544dafd4cc4edee455ea2d700a810ee Tmax25=1.257959253
```

两组 SHA-256 绑定于固定 Julia 1.12 / BLAS / 线程栈；跨平台核对以标量 `Tmax25` 为准。

---

## 区域槽流与俯冲脚本（`channel_flow_2d.jl`、`subduction_2d.jl`）

### `examples/channel_flow_2d.jl`

- **算例设置：** 2×1 等黏度平面 Poiseuille 槽流（`G = 2`，`p_out = 2`）：左壁 `:rigid` 给定入口法向速度，上下壁无滑移，右壁 `:open` 给定精确法向与切向总牵引力。`Q2/Q1` 单元精确包含解析解。
- **预期输出：**

```text
[channel] steps=1 leaves=128 err_u=1.832e-14 err_uz=3.289e-14 err_p=4.567e-13 max|u|=0.250000
```

### `examples/subduction_2d.jl`

- **算例设置：** 2×1 运动学热模型（`Ra = 0`，左壁入口与顶壁板块速度给定，右壁 `:open` 施加远场剪切牵引力 `CASE_WALL_T=rate`）。各模式在 `$CASE_OUT/<mode>/`（默认 `out_julia/regional_channel`）写出 `checks.csv` 与 `history.csv`。
- **物理前提：** 不含倾斜俯冲板片界面与自由表面，且 `Ra = 0` 下速度完全由壁面驱动，不可与含热浮力的动力学俯冲基准直接比对数值。
- **模式一览：**

| 模式 | 命令 | 8 线程热运行耗时 | 核对结果 |
|---|---|---|---|
| `validate` | `julia --project=. --threads=8 examples/subduction_2d.jl validate` | 15 s | 13 / 13 项解析校验通过 |
| `rheology` | `julia --project=. --threads=8 examples/subduction_2d.jl rheology` | 409 s | `Nu_top = 31.383`，`Nu_bot = 0.212`，`delta(0.8) = 0.0522` |
| `phases` | `julia --project=. --threads=8 examples/subduction_2d.jl phases` | 463 s | 潜热系数 `-0.051193` 与 `+0.105288` |
| `full` | `julia --project=. --threads=8 examples/subduction_2d.jl full` | 154 s | `Nu_top = 31.374`，`Nu_bot = 0.283`，7 帧输出 |
| `converge` | `julia --project=. --threads=8 examples/subduction_2d.jl converge` | 149 s（`CASE_STEPS=60`） | 均匀 3/4 级网格与生产树对比 |

---

## 标定、导入与审计辅助脚本

| 脚本 | 用途 |
|---|---|
| `examples/calib_realistic_2d.jl` | 推导 `case_realistic_2d.jl` 中复合流变前因子的标定值。 |
| `examples/import_aspect_state.jl` | 将 ASPECT 方盒状态导入为 QuaST HDF5 检查点，用于同状态对比。 |
| `examples/import_annulus_aspect_state.jl` | 将 ASPECT 闭合圆环状态导入为 QuaST HDF5 检查点。 |
| `examples/validate_aspect_mapping.jl` | 校验 `:composite` 定律与 ASPECT 扩散–位错模型的量纲对应关系。 |
| `examples/nusselt_audit.jl` | 基于离散能量守恒对比三种壁面努塞尔数定义。 |
| `examples/nusselt_wall_functional_test.jl` | 在单壁面单元上验证逐点梯度与 CBF 泛函的代数关系。 |
| `examples/nu_cbf_compare.jl` | 真实算例上逐点通量与 CBF 通量对比的历史溯源脚本。 |
| `examples/amr_coarsen_gate_probe.jl` | 探测平衡 AMR 策略中粗化门控的触发行为。 |
| `examples/verify100_case.sh`、`verify100_compare.jl`、`verify100_ic_check.jl` | `:direct`、`:mg`、`:auto` 三路一致性批量比对工具。 |
| `examples/data/` | 纳入版本控制的 Blankenbach 初始场数据（CC0-1.0）。 |
