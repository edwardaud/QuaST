<p align="right"><a href="../en/quickstart.md">English</a> · <a href="../zh/quickstart.md">中文</a></p>

# 快速上手教程：跑通你的第一个地幔对流算例

- **文档类型：** 入门教程（Tutorial）
- **适用读者：** 首次接触 QuaST，希望从零安装环境、跑通验证算例并导出 ParaView 可视化文件的新用户。
- **前置条件：** 已安装 Julia 1.10 及以上版本（推荐 1.12）、Git，并在 POSIX Shell（Linux、macOS 或 Windows WSL）中操作。
- **阅读后你将获得：** 完成 QuaST 环境配置，成功运行内置真实方盒冒烟测试，亲手编写并运行一段约 30 行 Julia 模拟脚本，核对顶底对称性，并生成可直接用 ParaView 打开的 `.vtu` 结果文件。

---

## 第一步：获取代码并初始化环境

克隆仓库并安装由 `Manifest.toml` 锁定的唯一外部依赖（`HDF5.jl`）：

```bash
git clone git@github.com:edwardaud/QuaST.git
cd QuaST
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

这一步仅需执行一次，完成后本地环境即准备就绪。

---

## 第二步：运行内置真实算例冒烟测试

将输出目录指向临时路径，推进 10 步内置 2.5×1 复合流变地幔算例：

```bash
CASE_OUT=/tmp/quast_smoke julia --project=. --threads=8 examples/case_realistic_2d.jl smoke
```

建议每次运行都显式设置独立的 `CASE_OUT`，避免结果堆积在仓库默认的 `out_julia/` 目录下。新进程首次运行耗时约 2 分钟（绝大部分为一次性 JIT 编译）；同进程再次调用则不到 1 分钟。

### 预期输出

终端末尾会打印两行汇总信息：

```text
[case] DONE mode=smoke steps=10
[case] final: Nu_top=5.999881 Nu_bot=-4.029590 Vrms=6.808435e+03 meanT=1.333328 closure=-8.794e-04 leaves=2644 N=11233
```

重点核对三项数字：

- `leaves=2644` 说明平衡自适应网格已在第 5 步和第 10 步正常加密。
- `Nu_top=5.999881` 与传导解析参考值 `6.0` 的相对偏差仅为 `2e-5`。
- `closure=-8.794e-04` 表明离散能量收支闭合良好。

查看输出目录内容：

```bash
ls /tmp/quast_smoke
ls /tmp/quast_smoke/frames
```

你会看到记录每步标量演化的 `history.csv`，以及保存温度/黏度/速度快照、网格表和 `frame_meta.csv` 的 `frames/` 目录。

---

## 第三步：编写并运行第一段 Julia 模拟脚本

接下来，直接通过 Julia API 搭建一个单位方盒对流模型并导出 `.vtu` 文件。在仓库根目录新建 `first_run.jl`：

```julia
using QuaST, Printf

# 1. 构建 1 x 1 四叉树，全局均匀加密 3 次（共 256 个叶单元）
qt = Quadtree(3; Lx=1.0, cells_x=2, cells_y=2)
for _ in 1:3, lf in collect(qt.leaves)
    refine!(qt, lf)
end
balance!(qt)

# 2. 定义等黏度 Boussinesq 方盒（Ra = 1e4，四壁自由滑移）
pr = Params(Ra=1.0e4, H=0.0, eta_law=:expT, deta_T=1.0,
            Twall_top=0.0, Twall_bot=1.0, bc=:free)

# 3. 构造在上下壁面为零的小幅余弦热扰动初场
ss = make_semstokes(qt, 2)
theta0 = [0.01 * cospi(x) * sinpi(y) for (x, y) in ss.su.coords]

# 4. 固定步长 dt = 1e-4 推进 20 步
res = run_semquad_simulation(qt, pr, theta0; p=2, tstop=Inf, maxsteps=20,
                             dt0=1.0e-4, dtmax=1.0e-4, cfl=0.0,
                             linear=:direct)

# 5. 将温度异常、速度矢量与压力导出为 ParaView VTU 文件
mkpath("/tmp/quast_first")
vtu_path = export_vtu("/tmp/quast_first/box_step20.vtu", res.ss.su;
                      fields=Dict("theta" => res.theta),
                      vectors=Dict("velocity" => (res.ux, res.uz)),
                      p_field=res.pv, sp=res.ss.sp)

r = res.history[end]
@printf("steps=%d t=%.6e leaves=%d N=%d Nu_top=%.6f Nu_bot=%.6f Vrms=%.6f vtu=%s\n",
        res.steps, res.t, length(res.qt.leaves), res.ss.su.N,
        r[3], r[4], r[5], basename(vtu_path))
```

执行脚本：

```bash
julia --project=. --threads=4 first_run.jl
```

### 预期输出

```text
steps=20 t=2.000000e-03 leaves=256 N=1089 Nu_top=1.000783 Nu_bot=1.000783 Vrms=2.762497 vtu=box_step20.vtu
```

结果核对要点：

- `Nu_top` 与 `Nu_bot` 均为 `1.000783`。等黏度对称扰动下顶底热通量必须严格对称，这证明 Stokes 与能量求解保持精确对称、无数值偏斜。
- `Vrms=2.762497` 说明热浮力已驱动对流从传导稳态开始发展。
- `/tmp/quast_first/box_step20.vtu` 可直接拖入 ParaView 查看标量场 `theta`、压力 `p` 及速度矢量 `velocity`。

---

## 下一步阅读

- **掌握日常核心工作流**（圆环几何、自定义边界、自适应网格、检查点续算、TOML 参数卡、多线程批量扫描）：[核心工作流操作指南](howto-essentials.md)。
- **按研究专题查阅进阶指南：**
  - [岩石圈、化学组分与高级流变指南](howto-lithosphere-composition.md)
  - [自由表面、轴对称球壳与行星物理指南](howto-freesurface-planetary.md)
  - [求解器加速、伴随反演、地球物理诊断与基准对比指南](howto-solvers-adjoints-benchmarks.md)
- **查阅完整参数字典与输出格式：** [配置参数、文件格式与输出参考](reference-config.md)。
