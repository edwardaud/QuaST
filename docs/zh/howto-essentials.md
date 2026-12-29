<p align="right"><a href="../en/howto-essentials.md">English</a> · <a href="../zh/howto-essentials.md">中文</a></p>

# 核心工作流操作指南

- **文档类型：** 操作指南（How-to）
- **适用读者：** 已完成[快速上手教程](quickstart.md)，准备在日常研究中配置圆环网格、自定义边界、自适应加密、断点续算、TOML 参数卡、多线程批量扫描及 ParaView 导出的使用者。
- **前置条件：** 已通过 `Pkg.instantiate()` 初始化环境；下列 Julia 代码均在仓库根目录用 `julia --project=. --threads=4` 运行。
- **阅读后你将获得：** 覆盖日常核心工作流的最小可运行代码模板、预期输出及常见报错的快速排查表。

---

## 在闭合二维极坐标圆环上运行对流

创建 `Quadtree` 时需保持基础网格单元为正方形（`Lx = cells_x / cells_y`），并在树与 `PolarAnnulus` 上同步声明 `seam = :periodic`：

```julia
using QuaST, Printf

qt = Quadtree(2; Lx=2.0 / 24.0, cells_x=2, cells_y=24, seam=:periodic)
for _ in 1:2, lf in collect(qt.leaves); refine!(qt, lf); end
balance!(qt)

g = PolarAnnulus(1.22, 2.22, 2.0 * pi; seam=:periodic)
pr = Params(Ra=1.0e4, H=0.0, eta_law=:expT, deta_T=1.0, bc=:free)
ss = make_semstokes(qt, 2; geom=g)

res = run_semquad_simulation(qt, pr, zeros(ss.su.N); geom=g,
                             annulus_ic=:firedrake, p=2,
                             tstop=Inf, maxsteps=5, dt0=1.0e-4, dtmax=1.0e-4,
                             cfl=0.0, linear=:auto)
r = res.history[end]
@printf("steps=%d leaves=%d Nu_T=%.6f Nu_B=%.6f Vrms=%.6f\n",
        res.steps, length(res.qt.leaves), r[3], r[4], r[5])
```

**预期输出：**

```text
steps=5 leaves=768 Nu_T=1.322297 Nu_B=0.739827 Vrms=4.244236
```

**常见调整：**
- 若只需扇形圆环（而非整环），将 `Phi` 改为如 `pi / 2`，`PolarAnnulus` 设 `seam = :wall`，`Quadtree` 设 `seam = :none`（默认值）。
- 若需要水平周期直角盒（`x` 方向首尾相连，顶底保留物理壁面），构造 `Quadtree(2; Lx=1.0, cells_x=4, cells_y=4, seam=:periodic_x)` 并配对 `CartesianBox(1.0; seam=:periodic_x)`。
- `R1 - R0` 必须严格等于 `1.0`（无量纲厚度基准）。
- 圆环开启较强内热导致内壁背景热通量变号时，传入 `nu_undefined = :nan`（详见[配置参考拒绝清单](reference-config.md#参数校验与显式拒绝清单)）。

---

## 配置逐壁面开放/刚性速度与 Robin/热流边界

四壁顺序固定为 `(xminus, xplus, yminus, yplus)`。速度与牵引力闭包均支持静态 `(x, y)` 或时变 `(x, y, t)`。只要存在至少一面 `:open` 边界，求解器自动取消压力单点钉扎（`LAST_SEMSTOKES_PRESSURE_GAUGE[] == :none`），压力基准由 `wall_tn` 确定：

```julia
using QuaST, Printf

qt = Quadtree(2; Lx=2.0, cells_x=4, cells_y=2)
for _ in 1:2, lf in collect(qt.leaves); refine!(qt, lf); end
balance!(qt)

pr = Params(Ra=1.0e4, eta_law=:expT, deta_T=10.0, bc=:rigid,
            wall_bc=(:rigid, :open, :rigid, :free),
            wall_un=((x, y, t) -> 1.0 + 0.1 * sin(t), nothing, nothing, nothing),
            wall_tn=(nothing, (x, y) -> 0.0, nothing, nothing),
            top_thermal=:robin, robin_alpha_top=2.0, Twall_top=0.0,
            bot_thermal=:flux, qwall_bot=-1.0)
ss = make_semstokes(qt, 2)

res = run_semquad_simulation(qt, pr, zeros(ss.su.N); p=2,
                             tstop=Inf, maxsteps=5, dt0=1.0e-4, dtmax=1.0e-4,
                             linear=:direct)
@printf("steps=%d meanT=%.6f Vrms=%.6f gauge=%s\n",
        res.steps, res.history[end][6], res.history[end][5],
        LAST_SEMSTOKES_PRESSURE_GAUGE[])
```

**预期输出：**

```text
steps=5 meanT=0.500505 Vrms=1.030603 gauge=none
```

**注意事项：**
- 携带剪切剖面的入流边界必须设为 `:rigid`（而非 `:free`）；在 `:open` 边界施加动压 `p0` 时，`xplus`/`yplus` 传 `-p0`，`xminus`/`yminus` 传 `+p0`。
- 完整壁面正负号规则与合法组合查[配置参数参考](reference-config.md#params-边界条件约定)。

---

## 启用组合 AMR 并通过 HDF5 检查点断点续算

使用 `amr_indicator = :composite` 组合多场归一化指示子（支持 `theta`、`velocity`、`composition`、`plastic`、`phase`、`free_surface`），保存 v2 HDF5 检查点后从磁盘无损续算：

```julia
using QuaST, Printf

qt = Quadtree(4; Lx=1.0, cells_x=2, cells_y=2)
for _ in 1:2, lf in collect(qt.leaves); refine!(qt, lf); end
balance!(qt)

pr = Params(Ra=1.0e5, eta_law=:expT, deta_T=100.0, bc=:free)
ss = make_semstokes(qt, 2)
th0 = [0.05 * cospi(x) * sinpi(y) for (x, y) in ss.su.coords]
ckpt = "/tmp/quast_ess_ckpt.h5"

r1 = run_semquad_simulation(qt, pr, th0; p=2, tstop=Inf, maxsteps=4,
                            dt0=5.0e-5, dtmax=5.0e-5, amr_every=2,
                            amr_indicator=:composite,
                            amr_weights=(theta=1.0, velocity=0.5, plastic=0.25),
                            refine_frac=0.2, coarsen_frac=0.05,
                            max_level=4, max_leaves=256,
                            checkpoint_path=ckpt, linear=:direct)

r2 = run_semquad_simulation(qt, pr, th0; p=2, tstop=Inf, maxsteps=8,
                            dt0=5.0e-5, dtmax=5.0e-5, amr_every=2,
                            amr_indicator=:composite,
                            amr_weights=(theta=1.0, velocity=0.5, plastic=0.25),
                            refine_frac=0.2, coarsen_frac=0.05,
                            max_level=4, max_leaves=256,
                            restart_from=ckpt, linear=:direct)
@printf("leg1_step=%d leg1_leaves=%d leg2_step=%d leg2_leaves=%d Nu_top=%.6f\n",
        r1.steps, length(r1.qt.leaves), r2.steps, length(r2.qt.leaves),
        r2.history[end][3])
```

**预期输出：**

```text
leg1_step=4 leg1_leaves=73 leg2_step=8 leg2_leaves=94 Nu_top=4.296022
```

**续算要点：**
- `maxsteps` 是**绝对步数目标**（第二段从第 4 步续跑到第 8 步，共再走 4 步）。
- 生产方盒脚本若需在初始演化后冻结网格，可更换新 `CASE_OUT` 执行 `examples/case_realistic_2d.jl freeze <spinup.h5>`（见[内置示例参考](examples.md#生产方盒算例examplescase_realistic_2djl)）。
- 若续算时有意切换物理参数（例如补开 `shear_modulus > 0`），显式传入 `restart_physics = :allow`；数值格式、几何与 AMR 配置不一致则始终拒绝。
- 大规模算例接近 `max_leaves` 时若网格停滞，开启 `amr_cap_aware = true` 可在不超预算的前提下保持低层级继续跟踪羽流。

---

## 读写 TOML 参数卡并执行多线程并发参数扫描

将模型保存为声明式 TOML 参数卡（`schema_version = 1`），通过 `make_card_mesh` 还原网格，并为每个并发任务分配独立 `SolverContext()` 实现单机无竞争并发扫描：

```julia
using QuaST, Printf

pr = Params(Ra=1.0e4, eta_law=:expT, deta_T=10.0, bc=:free)
card_path = "/tmp/quast_card.toml"
save_toml_card(card_path, pr;
               geom=CartesianBox(1.0),
               meta=(name="demo_box", description="Unit box sweep"),
               mesh=(p=2, maxlevel=2, cells_x=2, cells_y=2, uniform_level=2),
               driver=(maxsteps=5, dt0=1.0e-4, linear=:direct))

card = load_toml_card(card_path)
qt_c, sq_c = make_card_mesh(card)

Ras = (1.0e4, 2.0e4, 5.0e4)
tasks = map(Ras) do Ra_val
    Threads.@spawn begin
        ctx = SolverContext()
        qt_i = Quadtree(2; Lx=1.0, cells_x=2, cells_y=2)
        for _ in 1:2, lf in collect(qt_i.leaves); refine!(qt_i, lf); end
        balance!(qt_i)
        sq_i = make_semquad(qt_i, 2)
        th0_i = [0.02 * cospi(x) * sinpi(y) for (x, y) in sq_i.coords]
        pr_i = Params(Ra=Ra_val, eta_law=:expT, deta_T=10.0, bc=:free)
        res = run_semquad_simulation(qt_i, pr_i, th0_i; p=2,
                                     tstop=Inf, maxsteps=5, dt0=1.0e-4,
                                     dtmax=1.0e-4, linear=:direct,
                                     context=ctx)
        (Ra=Ra_val, Vrms=res.history[end][5])
    end
end
out = fetch.(tasks)
@printf("toml_leaves=%d sweep=%s\n", length(qt_c.leaves),
        join([@sprintf("Ra=%.0e:Vrms=%.4f", o.Ra, o.Vrms) for o in out], " | "))
```

**预期输出：**

```text
toml_leaves=64 sweep=Ra=1e+04:Vrms=12.9323 | Ra=2e+04:Vrms=32.9805 | Ra=5e+04:Vrms=153.1654
```

并发调用 `Threads.@spawn` 时务必为每个任务创建独立 `SolverContext()`，隔离多重网格缓存、几何度量缓存及内部计数器。

---

## 用内嵌数学表达式的 TOML 卡、深度剖面与统一 CLI 一键运行

TOML 参数卡可在 `[physics]` 与 `[initial_condition]` 中直接书写安全编译数学表达式（全程无 `Meta.parse` / `eval`），并通过 `[postprocess]` 声明周期性输出，再由 `run_toml_card` 一键完成网格构建、模拟与落盘：

```julia
using QuaST, Printf

toml_str = """
[meta]
name = "expr_post_demo"
schema_version = 1

[geometry]
type = "CartesianBox"
Lx = 1.0
seam = "periodic_x"

[mesh]
p = 2
maxlevel = 2
cells_x = 4
cells_y = 4
seam = "periodic_x"

[physics]
Ra = 1.0e4
eta_multiplier = "1.0 + 0.25 * sin(pi * y)"
bc = "free"

[rheology]
eta_law = "expT"
deta_T = 10.0

[initial_condition]
theta_expr = "0.05 * cos(2 * pi * x) * sin(pi * y)"

[driver]
maxsteps = 4
tstop = inf
dt0 = 1.0e-4
dtmax = 1.0e-4
linear = "direct"

[postprocess]
output_dir = "/tmp/quast_toml_pp"
vtu_every = 2
pvd = true
csv_history = true
depth_profile_every = 2
depth_profile_nz = 8
"""

card = parse_toml_card(toml_str)
res = run_toml_card(card; verbose=false).result
prof = semquad_depth_profile(res.ss.su, res.qt,
                             (theta=res.theta, speed=(res.ux, res.uz)); nz=8)
@printf("steps=%d Nu_top=%.6f Vrms=%.6f mid_theta=%.6f pvd=%s\n",
        res.steps, res.history[end][3], res.history[end][5],
        prof.stats["theta"].mean[4], string(isfile("/tmp/quast_toml_pp/solution.pvd")))
```

**预期输出：**

```text
steps=4 Nu_top=1.002705 Vrms=13.475688 mid_theta=0.000085 pvd=true
```

**直接通过统一命令行工具运行（`scripts/quast.jl`）：**

```bash
julia --project=. scripts/quast.jl validate card.toml
julia --project=. --threads=4 scripts/quast.jl run card.toml --out out_julia/run1
julia --project=. scripts/quast.jl inspect out_julia/run1/ckpt.h5
julia --project=. scripts/quast.jl export out_julia/run1/ckpt.h5 out_julia/run1/final.vtu
```

全部允许的表达式函数与 `[postprocess]` 键名见[配置参考](reference-config.md#toml-参数卡结构toml_card_schema_version--1)。

---

## 导出 ParaView 时间序列（VTU、PVD、VTP 与 HDF5+XDMF）

单帧导出用 `export_vtu`，瞬态时间序列索引用 `export_pvd`，示踪粒子点云用 `export_vtp_tracers`，大算例紧凑二进制归档用 `export_xdmf`（同时写出 `.h5` 与 `.xdmf` 文件）：

```julia
using QuaST, Printf

qt = Quadtree(2; Lx=1.0, cells_x=2, cells_y=2)
for _ in 1:2, lf in collect(qt.leaves); refine!(qt, lf); end
balance!(qt)
sq = make_semquad(qt, 2)
pr = Params(Ra=1.0e4, H=0.0, eta_law=:expT, deta_T=1.0, bc=:free)
th0 = [0.02 * cospi(x) * sinpi(y) for (x, y) in sq.coords]
swarm = init_tracers(sq, (x, y) -> y < 0.3 ? 1.0 : 0.0; per_leaf=9, seed=3)

res = run_semquad_simulation(qt, pr, th0; p=2, tstop=Inf, maxsteps=2,
                             dt0=1.0e-4, dtmax=1.0e-4, linear=:direct,
                             tracers=swarm)

out = "/tmp/quast_paraview_demo"
mkpath(out)
vtu = export_vtu("$out/step_0002.vtu", res.ss.su;
                 fields=Dict("theta" => res.theta),
                 vectors=Dict("velocity" => (res.ux, res.uz)),
                 p_field=res.pv, sp=res.ss.sp)
pvd = export_pvd("$out/series.pvd", [(res.t, "step_0002.vtu")])
vtp = export_vtp_tracers("$out/tracers_0002.vtp", res.tracers)
xdmf = export_xdmf("$out/step_0002.h5", "$out/step_0002.xdmf", res.ss.su;
                   fields=Dict("theta" => res.theta),
                   vectors=Dict("velocity" => (res.ux, res.uz)),
                   p_field=res.pv, sp=res.ss.sp, t=res.t)

@printf("vtu=%dB pvd=%dB vtp=%dB h5=%dB xdmf=%dB\n",
        filesize(vtu), filesize(pvd), filesize(vtp),
        filesize(xdmf.h5), filesize(xdmf.xdmf))
```

**预期输出：**

```text
vtu=29601B pvd=221B vtp=34641B h5=26176B xdmf=1406B
```

生成的 `series.pvd`、`tracers_0002.vtp` 或 `step_0002.xdmf` 可直接拖入 ParaView；多步 AMR 时间序列可把已保存的 `.h5` 列表传给 `export_xdmf_series` 组装。

---

## 常见运行报错与快速恢复

| 报错或现象 | 原因 | 立即处理方式 |
|---|---|---|
| `ArgumentError: Lx=... is inconsistent with cells_x/cells_y` | `Quadtree` 基础网格单元非正方形。 | 构造 `Quadtree` 时显式令 `Lx = cells_x / cells_y`。 |
| `restart_from` 抛出 `ArgumentError` | 检查点与当前数值/AMR/几何或物理参数不一致。 | 保持数值、AMR、几何一致；有意改物理参数时加 `restart_physics = :allow`；禁止对 `freeze` 检查点运行 `resume`。 |
| `STOKES-FAIL` 或 Picard 收敛极慢 | 强黏度反差或陡峭屈服带导致不动点迭代停滞。 | 切换 `pic_mode = :newton`，或降低 `pic_relax`（如 `0.5`）并开 `pic_adapt = true`、缩小 `dtmax`。 |
| 大网格被系统 OOM 终止 | 内存按约 63–69 kB/叶增长，`:direct` 还会增加稀疏分解内存。 | 改用 `linear = :mg`（或 `:auto`），下调 `max_leaves` 或减少线程数。 |
| `ArgumentError: Nu is undefined` | 圆环内热导致内壁传导背景热通量变号。 | 传入 `nu_undefined = :nan`，改用 `V_rms`、平均温度与最高温度作诊断。 |
| `corotation_guard` 告警或中止 | 单步刚体转角 $|\omega|\,\Delta t$ 超出线性共转有效范围。 | 改用 `maxwell_corotation = :exact`，或减小 `cfl` / `dtmax`。 |
