<p align="right"><a href="../en/quickstart.md">English</a> · <a href="../zh/quickstart.md">中文</a></p>

# Quick start

This page takes you from a clean checkout to a running mantle-convection case, and through the failures a first run meets. The commands assume a POSIX shell (Linux, macOS or WSL) and run from the repository root. The case throughout is the realistic 2.5 x 1 card built by `examples/case_realistic_2d.jl`; the [guide](guide.md) carries the equations, the discretisation and every parameter, and [examples](examples.md) carries the other shipped cases and the numbers to check.

The current release is QuaST 0.2.0. The recorded runs use Julia 1.12; `Project.toml` admits Julia 1.10 and later.

## Install

```bash
git clone git@github.com:edwardaud/QuaST.git
cd QuaST
julia --version                      # 1.12.x is what the recorded runs use
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. -e 'using QuaST; println("ok")'
```

`--project=.` points every later command at the project in this directory. `Pkg.instantiate()` installs the package versions pinned by `Manifest.toml` and downloads the HDF5 binaries. The last command precompiles the solver once and prints `ok`; after that, calls return immediately.

Set aside five to ten minutes and under 2 GB of disk. Julia itself is about 1 GB, and the depot in `~/.julia`, which holds the packages and the precompile cache, is about 0.5 GB.

## Smoke test

```bash
CASE_OUT=/tmp/quast_smoke julia --project=. --threads=8 examples/case_realistic_2d.jl smoke
```

The first run takes about two minutes, almost all of it compilation and the first Stokes solve; once the package and driver are preheated, the same ten-step run takes about 48 seconds on eight threads (the measurement is recorded on the [examples](examples.md) page). `smoke` advances ten steps from the card's initial condition, adapts the mesh after steps 5 and 10, and writes frames at steps 1, 6 and 10. It writes no checkpoint.

Expect four header lines (starting `[case] mode=...`, `[case] comp_...`, `[case] phases: ...` and `[case] latent coefficients: ...`), then a step record and a Picard line per step, then the two AMR records at each mesh cycle, then two closing lines:

```text
[case] DONE mode=smoke steps=10 t=... wall=... s (... s/step) linear=auto scaled=0 auto_fallbacks=0
[case] final: Nu_top=... Nu_bot=... Vrms=... meanT=... closure=... leaves=... N=...
```

The numbers move with the step count and the mesh; the shape of the lines does not. [Examples](examples.md) gives the value to check for this exact run, and the [guide](guide.md#output) defines every quantity in the records.

## What a run writes

Everything a run produces lives under `CASE_OUT`; the card creates the directory. The smoke test leaves only the history and the frames:

| Path | What it is | When it is written |
|---|---|---|
| `history.csv` | One row per step actually run, with the columns of [guide §Output](guide.md#output); 19 columns for this card | once, when the run returns |
| `frames/frame_NNNNN_T.bin` | Full temperature on a 256 x 256 grid, little-endian Float64, 512 KB | each frame |
| `frames/frame_NNNNN_mesh.csv` | One line per leaf: `level,x0,y0,h` | each frame |
| `frames/frame_NNNNN_eta.bin` | `log10` of the viscosity the flow solve uses (the law divided by `eta_ref`) at the velocity nodes, Float32 | each frame |
| `frames/frame_NNNNN_speed.bin` | Velocity magnitude at the velocity nodes, Float32 | each frame |
| `frames/frame_NNNNN_nodes.bin` | Coordinates of the velocity nodes, `x` then `y` per node, Float32 | each frame |
| `frames/frame_meta.csv` | One row per frame with the per-frame scalars: `frame,step,t,dt,N,leaves,nlev,Tmin,Tmax,Tmean,Nu_top,Nu_bot,Vrms,umax,eta_min,eta_max,eta_clip_frac,wall_s,ng` | appended and flushed after every frame |
| `*.h5` | An HDF5 checkpoint of the full state, about 2 MB at the production state | only in the modes that pass `checkpoint` (`short`, `spinup`, `freeze`, `wallrefine`, `resume`) |

Two details are worth knowing before you write a reader. Frames are written when `step % stride == 1` — one step past each AMR cycle, because the AMR pass zeroes the velocity — and once at the end; the default stride is 5. In NumPy the temperature grid is `np.fromfile(path).reshape(256, 256)`, with `x` varying fastest and `T[j, i]` the value at `(x_i, y_j)`, so a plot uses `origin="lower"`. `history.csv` does not exist while the run is in progress: it is written once at exit, so a killed run keeps its frames, `frame_meta.csv` and checkpoints but not the history file.

## First real run

A two-thousand-step spin-up with the production card, on eight threads:

```bash
mkdir -p "$HOME/quast/run1"
CASE_OUT="$HOME/quast/run1" CASE_STEPS=2000 \
  julia --project=. --threads=8 examples/case_realistic_2d.jl spinup \
  > "$HOME/quast/run1/run.log" 2>&1
```

The `mkdir` comes first. The shell opens `run.log` before the program gets a chance to create `CASE_OUT`; the program does call `mkpath(CASE_OUT)`, but that comes too late for the redirect. `spinup` writes a checkpoint every 200 steps and one at the end, both to `$CASE_OUT/spinup.h5`, plus a frame every 5 steps (401 frames for 2 000 steps, including the final one).

Plan on 1.5 to 2.5 hours on eight threads once the process is warm. `CASE_LINEAR=auto`, the default, resolves each solve from the current saddle size and viscosity contrast: the early steps are still below the 20 000-dof threshold and run on the direct path, and from the point where the saddle crosses it every solve takes the matrix-free multigrid path. [Guide §Linear solvers](guide.md#linear-solvers) gives the rule and [§Threads and memory](guide.md#threads-and-memory) the measured split. Frames dominate the disk use: a frame is five files, and their size follows the tree.

`run.log` is your live view, with a step record and a Picard line per step and a progress line every 100 steps:

```text
  step <n> t=<t> dt=<dt> Nu=<Nu_top>/<Nu_bot> Vrms=<Vrms> N=<nodes> leaves=<leaves> closure=<closure>
    Picard it=<i> change=<c>
    AMR: N=<nodes> leaves=<leaves> maxjump=<j> refined=<r> coarsened=<c> merged=<m>
  [case] step=<n> t=<t> leaves=<leaves> N=<nodes> auto_fallbacks=<count>
```

The callback flushes stdout, so a redirected log lags by at most 100 steps. **A rising `auto_fallbacks` count is not a failure**: each event redoes one Stokes solve on the direct path and the run continues. `frames/frame_meta.csv` is the second live view, flushed after every frame; `history.csv` is the post-run record.

## Stop and resume

Press Ctrl-C, or kill the process. You lose at most the steps since the last checkpoint, and the card checkpoints every 200.

```bash
CASE_OUT="$HOME/quast/run1" CASE_STEPS=4000 \
  julia --project=. --threads=8 examples/case_realistic_2d.jl resume \
  "$HOME/quast/run1/spinup.h5" >> "$HOME/quast/run1/run.log" 2>&1
```

Three things to know:

- `CASE_STEPS` is an absolute step number, not an increment. If it does not exceed the checkpoint's step, the driver runs nothing, prints `[case] DONE mode=resume steps=... (no steps were run: maxsteps=... <= checkpoint step); nothing written`, and exits.
- `resume` writes to `$CASE_OUT/resume.h5`, so the next resume either names that path or starts again from the older `spinup.h5`. With no argument it reads `$CASE_OUT/spinup.h5`.
- A resume inherits the settings stored in the checkpoint. A plain run needs no extra variables, but a run that changed a restart key must repeat the same value or the configuration guard refuses it. [Guide §Restart and checkpoints](guide.md#restart-and-checkpoints) lists what is compared, what a seed mode rewrites, and the `restart_physics=:allow` protocol for an intentional physics change.

**Always set `CASE_OUT`, and give it an absolute path.** Without it, the card writes into `out_julia/case_realistic` inside the repository, which may still hold files from an earlier spin-up: `history.csv` is overwritten, frames with the same step numbers are overwritten, and `frame_meta.csv` gains rows from the new run, so a merged frame stream silently mixes two runs. Use one directory per run, and a scratch path for every smoke test and continuation. The same trap applies to `CASE_EXTDIAG=1`, which adds a history column and is accepted only in a directory with no existing output.

## First three changes

| Knob | What to do |
|---|---|
| `CASE_OUT` | Set it on every call, make it absolute, and use one directory per run. Everything the run produces lives under it. |
| `CASE_STEPS` | The run stops at this absolute step number, so on a resume it is the step to stop at, not the number of steps to add. The mode defaults are in [guide §Parameters](guide.md#parameters). |
| `CASE_LINEAR` | Leave it at `auto` unless you have a reason. `direct` is the bitwise-reproducible path and is slower; an explicit `mg` forces matrix-free multigrid and stays serial unless the caller sets `mg_threads` (the card does not expose it). [Guide §Linear solvers](guide.md#linear-solvers) gives both paths and the selection rule. |

The [guide §Parameters](guide.md#parameters) tables list the other `CASE_*` variables, every keyword of `run_semquad_simulation` and every field of `Params`. The card also reads four per-wall boundary knobs, `CASE_WALL_BC`, `CASE_WALL_UN`, `CASE_WALL_T` and `CASE_WALL_TN`; every one is empty by default, which is the free-slip closed box this page runs. [Guide §Boundary conditions](guide.md#boundary-conditions) is their reference.

## When something goes wrong

### Out of memory

Julia throws `ERROR: OutOfMemoryError()` with a stack trace, or the process simply disappears and `run.log` stops in the middle of a step. Under WSL the OOM killer ends it with exit code 137 and no message at all.

At the 10 000-leaf cap the multigrid path needs about half the memory of the direct factorisation; [guide §Threads and memory](guide.md#threads-and-memory) gives the measured peaks and the memory plan. Stay on `CASE_LINEAR=auto`, or switch to `CASE_LINEAR=mg`. You can also lower the cap with `CASE_MAXLEAVES=5000` or `CASE_MAXLEV=6`, but both are restart configuration keys, so a smaller cap means a new run rather than a resume. Check `free -g` before launching; WSL gives the virtual machine its own memory limit, raised in `.wslconfig` on the Windows side.

### A restart refused by the configuration guard

The driver compares the settings stored in the checkpoint against the settings of the live run, key by key, and refuses to continue on any difference. The message names the file and every key that disagrees, with the stored value next to the live one; [guide §Restart and checkpoints](guide.md#restart-and-checkpoints) shows its shape and the protocols.

Repeat every setting the checkpoint was written with, or read them back:

```bash
julia --project=. -e 'using HDF5; h5open(ARGS[1]) do f; println(HDF5.attrs(f)["config"]); end' \
  "$HOME/quast/run1/spinup.h5"
```

If you really do mean to change one key, use a seed mode. Each one copies the checkpoint and rewrites exactly the conflicting strings: `freeze` rewrites only `amr_every`, `wallrefine` rewrites `wall_min_level`, `wall_strip`, `max_leaves`, `ev` and `symmetry`, and `symseed` rewrites only `symmetry`; the source checkpoint is never touched. A physics *value* is a separate case: `restart_physics=:allow` warns once and resets the first resumed step to `dt0`, and every other change is refused in both modes.

### A Stokes residual that misses the tolerance

The run prints two lines to stderr and aborts the step:

```text
[case] STOKES-FAIL step=<n> res=<r> (vel=<rv> div=<rd>) stokes_tol=1.0e-03 shift=<s> refine=<k> leaves=<nl> N=<N> saddle=<nd> eta=[<lo>,<hi>] eta_clip=<pct>%
ERROR: Stokes residual <r> exceeds stokes_tol=0.001 at step <n>; ...
```

`vel` and `div` split the residual into its momentum and continuity parts, and `eta=[lo,hi]` with `eta_clip` tells you whether the viscosity sat against its bounds.

- Set `CASE_LINEAR=direct`. The direct path walks a diagonal-shift ladder and finishes with iterative refinement, and it is the path that recovers hard steps.
- Add `CASE_STOKES_SCALING=equilibrated`. It equilibrates the direct saddle and engages only on solves that would otherwise fail; it does nothing for the multigrid path.
- If a direct solve still misses, the state really is hard at this resolution. Start a new run with a smaller cap instead of resuming this checkpoint.

The run aborted, so the checkpoint is up to 200 steps old. Restart from it with the corrected knobs, or accept the zero-step message if `CASE_STEPS` is too small.

### It looks stuck on the first run

The first command of a new Julia session spends about two minutes compiling the solver before the first `[case]` line appears, and a step record can lag the header while the precompile cache is cold. Do not kill it. A second run in the same depot finishes the same smoke test in seconds; if nothing has been printed after five minutes, check that the command ran from the repository root with `--project=.`, and see whether `run.log` (when you redirect) is still growing.

## Next

[Examples](examples.md) — the other shipped cases, each with its command and the number to check. [Guide](guide.md) — the model, the methods and every knob. [FAQ](faq.md) — the questions after the first run. [Validation](validation.md) — the measured evidence behind the defaults.
