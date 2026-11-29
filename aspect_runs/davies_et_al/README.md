# davies_et_al

## Purpose

The annulus sibling of `../realistic/extract_aspect_state.py`: one script that
turns an ASPECT visualization frame of the Davies et al. (2022) case-2.2 card
into an HDF5 state file for `examples/import_annulus_aspect_state.jl`, so both
codes can start from the same ASPECT state. ASPECT writes each Q2 cell as a
2 x 2 block of bilinear sub-quads on the cell's nine Q2 nodes; the extractor
recovers those nine nodal values exactly, rebuilds the structured polar node
grid, checks that every VTU point lands on it and that the seam is
single-valued, and reports the family-A wall Nusselt pair and
`V_rms`/mean `T` of the recovered field.

For the case-2.2 refinement-4 mesh (192 tangential x 16 radial = 3 072 cells)
the recovered grid is 33 x 384 = 12 672 nodes, the node cloud of QuaST's
16 x 192 Q2-Q1-Q2 ring, so the import is a node transfer rather than an
interpolation.

## How to run

Run from the repository root; all inputs and the output are arguments:

```text
python aspect_runs/davies_et_al/extract_annulus_state.py \
    --list --vtu <ASPECT output dir>
python aspect_runs/davies_et_al/extract_annulus_state.py \
    --vtu <ASPECT output dir> --frame 41 \
    --stats <raw ASPECT statistics file> \
    --out out_julia/annulus_import/asp_t3_state.h5 --cross-check
```

`--vtu` takes an ASPECT output directory or one VTU piece, `--frame` selects the
frame, and `--r0`/`--r1` default to the benchmark radii `1.22`/`2.22`.
`--cross-check` imports `class AspectSource` of `scripts/annulus_video.py` and
verifies that the renderer's unique point cloud and this extractor's recovered
values agree bit for bit on the frame.

## What it produces

One HDF5 file per frame with the datasets `/r`, `/phi`, `/T`, `/ux` and `/uy`
and the attributes `R0`, `R1`, `cells_r`, `cells_t`, `t`, `frame`,
`source_vtu_sha256`, the measured recovery residuals, duplicate spread and seam
derivative jump, the family-A `field_nu_top`/`field_nu_bot`/`field_vrms`/
`field_meanT` diagnostics and, with `--stats`, the matched ASPECT statistics
row. The file is the input of `examples/import_annulus_aspect_state.jl`.

## Provenance

The input frames and statistics are untracked run outputs of the pinned ASPECT
image. The import and the same-state comparison it feeds are recorded in
[aspc-davies-case22_annulus-import-same-state.md](../../benchmarks/results/aspc-davies-case22_annulus-import-same-state.md).
The script is original work under the repository's MIT licence.

## Notes

The extractor deliberately duplicates the VTU reading of the frozen
`scripts/annulus_video.py` renderer instead of refactoring it; `--cross-check`
is the pin that the two readers cannot drift apart.
