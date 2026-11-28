<p align="right"><a href="../en/quickstart.md">English</a> · <a href="../zh/quickstart.md">中文</a></p>

# 快速开始

从装依赖到第一次正式运行：跑十步冒烟测试，读懂输出，再跑一段两千步的预积分，中途停下后从检查点接着算。默认算例是 `examples/case_realistic_2d.jl`；它求解的物理问题、全部参数和输出格式见[用户指南](guide.md)，各算例要核对的数字见[算例](examples.md)。命令都在仓库根目录执行。

## 安装

记录检查所用的 Julia 版本是 1.12；`Project.toml` 的兼容范围是 1.10 及以上，所以 1.10、1.11、1.12 都能解析。先确认版本，再实例化工程、编译一次：

```bash
cd /path/to/QuaST
julia --version
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. -e 'using QuaST; println("ok")'
```

`--project=.` 让后面的命令都使用当前目录的工程。`Pkg.instantiate()` 按 `Manifest.toml` 装好固定版本的依赖，并下载 HDF5 的二进制构件。最后一条命令把包预编译好并打印 `ok`，说明环境可用；每个新的 Julia 进程仍要做一次驱动层的 JIT，但不会再有首次安装时的完整编译。首次安装预留五到十分钟和不到 2 GB 磁盘：Julia 本体约 1 GB，`~/.julia` 下的包与预编译缓存约 0.5 GB。

## smoke 测试

```bash
CASE_OUT=/tmp/quast_smoke julia --project=. --threads=8 examples/case_realistic_2d.jl smoke
```

首次运行约两分钟，时间主要花在编译和第一次 Stokes 求解上；之后再跑仍要为新的进程做 JIT，本机八线程实测约 48 秒（见[算例](examples.md)）。`smoke` 从参数卡自带的初值走十步，在第 5、10 步各做一轮自适应，在第 1、6 步各写一帧，结束时补写第 10 步的帧，收尾打印 `[case] DONE mode=smoke steps=10`。

冒烟不写检查点，所以输出目录里只有：

```text
/tmp/quast_smoke/history.csv             表头加 10 行，运行结束时才写
/tmp/quast_smoke/frames/                 第 1、6、10 步的帧文件
/tmp/quast_smoke/frames/frame_meta.csv   表头加 3 行
```

`wc -l /tmp/quast_smoke/history.csv` 应打印 11，`ls /tmp/quast_smoke/frames/*_T.bin | wc -l` 应打印 3。冒烟只证明整条链路能跑通，本身不是结果；十步之内两个 Nusselt 数都还停在传导值附近，要核对的数在[算例](examples.md)的真实算例一节。

## 运行输出

每次运行先打印四行头部：本次设置、复合流变的标定参数、两个相变、逐相变潜热系数。随后每一步打印一行 `step` 记录和一行 `Picard` 迭代信息，每个自适应周期打印一段 AMR 记录，最后打印 `DONE` 与 `final` 两行。冒烟的输出长这样（数字随步数变化，行的格式不变）：

```text
[case] mode=smoke Ra=1.0e+05 H=10.0 p=2 max_level=7 max_leaves=10000 amr_every=5 steps=10 ...
[case] comp_Ad=... comp_As=... Ed=12.0 Es=17.0 n=3.0 T0=0.50 eta in [1e-04,1e+04]
[case] phases: z0=0.87 w=0.025 slope=+0.032 B=1.8182 | z0=0.78 ... latent_mode=per_phase
[case] latent coefficients: 410 -0.059364 660 +0.130596 (negative = heats a downwelling)
  step    1 t=... dt=... Nu=.../... Vrms=... N=... leaves=... closure=...
    Picard it=1 change=...
    AMR: N=... leaves=... maxjump=... refined=... coarsened=... merged=...
      balanced: gate_refused=... extended=... recirc=... post=... tau_h=... eligible=...
[case] DONE mode=smoke steps=10 t=... wall=... s (... s/step) linear=auto scaled=0 auto_fallbacks=0
[case] final: Nu_top=... Nu_bot=... Vrms=... meanT=... closure=... leaves=... N=...
```

`step` 行的 `Nu` 是顶壁与底壁的 Nusselt 数，`N` 是标量空间的节点数，`leaves` 是四叉树叶数，`closure` 是瞬态下的焓收支残差，读法见[用户指南](guide.md#输出)。`Picard` 行是步内 Picard 迭代的收敛信息；本卡 `maxpic = 1`，所以每步只有一条。`AMR` 行给出这一轮的加密、粗化和合并计数；`balanced` 行是平衡策略的门禁与配额统计，更详细的含义以及偶尔出现的 `cap-aware fallback` 行见[用户指南](guide.md#自适应网格)。

步数较多的运行每 100 步还会打印一行参数卡回调的进度：

```text
  [case] step=<n> t=<t> leaves=<leaves> N=<nodes> auto_fallbacks=<count>
```

回调会主动刷新 stdout，所以重定向出来的日志最多滞后 100 步。`auto_fallbacks` 是 `linear=:auto` 把一次多重网格求解改走直接路径的次数：每次回退只是多做一次直接求解，运行照常继续，计数上升不是故障。

`history.csv` 只在运行返回时写一次，运行期间不存在；帧文件每写一帧就刷新，因此 `frames/frame_meta.csv` 是运行中途唯一能实时看的表。两者的列含义见[用户指南](guide.md#输出)。

## 第一次真实运行

用默认参数卡跑两千步预积分，开八个线程：

```bash
mkdir -p "$HOME/quast/run1"
CASE_OUT="$HOME/quast/run1" CASE_STEPS=2000 \
  julia --project=. --threads=8 examples/case_realistic_2d.jl spinup \
  > "$HOME/quast/run1/run.log" 2>&1
```

`mkdir` 要放在前面：shell 打开 `run.log` 时目录必须已经存在；程序自己也会调 `mkpath(CASE_OUT)`，但那已经晚了一步。`spinup` 打开自适应，每 200 步写一个检查点到 `$CASE_OUT/spinup.h5`，退出时再写一个；帧每 5 步一张（错开自适应周期），末尾补一张，两千步共 401 帧。

八线程下这段预积分通常要一个半到两个半小时，具体取决于机器和 `CASE_LINEAR`。磁盘占用以帧文件为主，外加约 2 MB 的检查点、每步一行的 `history.csv` 和日志。

`run.log` 是运行时的窗口：里面有逐步的 `step` 与 `Picard` 行、每 5 步的 AMR 记录和每 100 步一行的进度。`frames/frame_meta.csv` 每存一帧刷新一次，适合看叶数、层级和黏度贴限比例的变化；`history.csv` 要等运行结束才出现。

**`CASE_OUT` 一定要设，而且用绝对路径。** 默认值是仓库内的 `out_julia/case_realistic`，那里可能残留着更早一次运行的文件：写进去会覆盖 `history.csv`、覆盖步号相同的帧、并向 `frame_meta.csv` 追加行。每次运行用一个独立目录，冒烟和测试用临时路径。

## 停止与续跑

按 Ctrl-C 或直接杀掉进程。最多丢 199 步，也就是最后一次检查点之后的步数。帧和检查点已经落盘，但被中断那一段的 `history.csv` 不会写出。

```bash
CASE_OUT="$HOME/quast/run1" CASE_STEPS=4000 \
  julia --project=. --threads=8 examples/case_realistic_2d.jl resume \
  "$HOME/quast/run1/spinup.h5" >> "$HOME/quast/run1/run.log" 2>&1
```

有三点要注意：

- `CASE_STEPS` 是绝对步号，不是增量。若它不大于检查点里的步号，程序一步也不跑，打印 `[case] DONE mode=resume steps=... (no steps were run: maxsteps=... <= checkpoint step); nothing written` 后退出。
- `resume` 把结果写到 `$CASE_OUT/resume.h5`。所以下一次续算要么显式指定这个路径，要么又回到旧的 `spinup.h5`。不带参数时它读 `$CASE_OUT/spinup.h5`。
- 续算要求当前设置与检查点一致。常规续算不必再设任何变量；影响轨迹的键（AMR、壁面规则、对称、物理参数等）如果之前改过，这次必须设成同样的值，否则被配置守卫拒绝。`CASE_LINEAR`、步长初值、检查点节奏这类求解器设置不在比较之列，可以更换。比较范围、物理参数的续算协议和三种种子模式见[用户指南](guide.md#重启与-checkpoint)；被拒绝时的处理见本页「出问题时」。

对冻结网格的检查点用 `resume` 会被拒绝，因为该模式传的是 `amr_every = 5`；那一支要用 `freeze` 接着跑 `frozen.h5`。

## 最先改的三项

| 旋钮 | 默认值 | 作用 |
|---|---|---|
| `CASE_OUT` | `out_julia/case_realistic` | 输出根目录。每次调用都给，用绝对路径，一次运行一个目录。 |
| `CASE_STEPS` | 0（按模式取默认） | 步数上限，按绝对步号比较。模式默认值是 smoke 10、short 150、spinup 10000、freeze 20000、resume 与 wallrefine 2000；取 0 表示用模式自己的值。 |
| `CASE_LINEAR` | `auto` | 线性求解器。`auto` 按鞍点规模和黏度对比选多重网格或直接分解（规则见[指南](guide.md#线性求解器)）；`direct` 是逐位可复现的那条路，更慢也更占内存；`mg` 强制无矩阵多重网格，且只有调用方显式给 `mg_threads` 时才多线程，参数卡没有给，所以 `mg` 在本卡上是串行的。 |

参数卡还接受 `CASE_RA`、`CASE_INDICATOR`、`CASE_EV`、`CASE_ETA_REF` 和逐壁的 `CASE_WALL_BC`、`CASE_WALL_UN`、`CASE_WALL_T`、`CASE_WALL_TN`；这些默认值都不改变首次运行的预期。全部变量与默认值见[用户指南](guide.md#参数参考)。

## 出问题时

### 内存不够

现象是 Julia 抛 `ERROR: OutOfMemoryError()` 并附栈回溯，或者进程直接消失、`run.log` 断在半截。WSL 下的 OOM killer 会用退出码 137 结束进程，不留下任何消息。

优先保留 `CASE_LINEAR=auto`，或改用 `CASE_LINEAR=mg`，后者在这个规模上只占直接分解一半左右的内存。也可以调低上限，例如 `CASE_MAXLEAVES=5000` 或 `CASE_MAXLEV=6`；启动前先看一下 `free -g`，WSL 虚拟机的内存上限在 Windows 侧的 `.wslconfig` 里调。网格相关的键属于重启配置，所以缩小预算只能新开一次运行，不能接着续算。实测峰值见[用户指南](guide.md#线程与内存)。

### 重启被配置守卫拒绝

驱动会把检查点里的设置与当前运行逐键比对，只要有一项不同就拒绝继续，错误信息会给出文件名和每个不一致的键：

```text
ERROR: ArgumentError: restart configuration mismatch in /home/you/quast/run1/spinup.h5:
  symmetry: checkpoint=none, current=x
  wall_min_level: checkpoint=0.0, current=5.0
```

值是该设置的规范字符串：浮点写成 `5.0`，符号写成 `x` 或 `none`。把冲突的键按检查点里的值重设一遍，或者把存下的配置读回来：

```bash
julia --project=. -e 'using QuaST; st = load_semquad_state(ARGS[1]);
  for k in sort!(collect(keys(st.config))); println(k, "=", st.config[k]); end' \
  "$HOME/quast/run1/spinup.h5"
```

确实要改某一项，就用种子模式：它们复制检查点，只改写那一个字符串，源文件不会被改动。`freeze` 把 `amr_every` 设为 0 冻结网格，`wallrefine` 换一套壁面参数，`symseed` 换一个新的 `CASE_SYMMETRY`。物理参数值不一样属于另一类续算，需要显式的续算协议，见[用户指南](guide.md#重启与-checkpoint)。

### Stokes 残差没达标

运行会向 stderr 打两行，然后中止这一步：

```text
[case] STOKES-FAIL step=<n> res=<r> (vel=<rv> div=<rd>) stokes_tol=1.0e-03 shift=<s> refine=<k> leaves=<nl> N=<N> saddle=<nd> eta=[<lo>,<hi>] eta_clip=<pct>%
ERROR: Stokes residual <r> exceeds stokes_tol=0.001 at step <n>; the solve auto-selected mg; pass linear=:direct explicitly to force the direct shift ladder (the direct shift ladder and its refinement already ran)
```

`vel` 与 `div` 把残差拆成动量块和连续性块；`eta=[lo,hi]` 与 `eta_clip` 说明黏度有没有贴住上下限。

- 设 `CASE_LINEAR=direct`。直接路径会走对角平移阶梯并做迭代精化，是能把困难步救回来的那条路。
- 再加 `CASE_STOKES_SCALING=equilibrated`，它对直接鞍点做平衡，只在本来就会失败的求解上生效，对多重网格路径没有作用。
- 直接法也过不去，说明这个分辨率下的状态本身就难：换小一点的预算新开一段运行，不要接着续这个检查点。

运行已经中止，所以检查点最多旧 200 步；改好旋钮后从它重启。万一提示「零步」，说明 `CASE_STEPS` 设小了。

## 下一步

- 可运行的算例、每个的命令和用来核对的数见[算例](examples.md)。
- 物理、边界条件、离散、自适应网格、线性求解器和全部参数见[用户指南](guide.md)。
- 第一次运行之后要做某个具体改动，见[常见问题](faq.md)。
- 每个数字的验证依据、适用范围和已知限制见[验证](validation.md)。
- 自动门禁套件的记录与全量运行方法见[test/README.md](../../test/README.md)，代码布局见[架构页](../architecture.md)，全部文档的索引见[文档地图](../README.md)。
