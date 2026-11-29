# Initial-condition data

This directory tracks the five Blankenbach et al. (1989) initial-temperature
fields, one per published case, as ASPECT `ascii data` files:

```text
initial_temperature_case1a.txt   32 x 32   unit box
initial_temperature_case1b.txt   64 x 64   unit box
initial_temperature_case1c.txt   32 x 32   unit box
initial_temperature_case2a.txt   16 x 16   unit box
initial_temperature_case2b.txt   40 x 16   2.5 x 1 box
```

Each file has the `# POINTS: nx nz` header, a `# x y T` comment line, then one
`x y T` sample per line; the values are the nondimensional initial temperature
on the case's box. `examples/benchmark_cases.jl` reads all five as the starting
fields of cases 1a, 1b, 1c, 2a and 2b, and the 2b field is also read by the
gates `test/t_g150_regression_snapshot.jl` and `test/t_g159_mg_bfbt_2b.jl`.
Keep the layout: the readers skip `#` comments, take the first three
whitespace-separated columns, and rebuild the grid from the coordinates. No
other data file is tracked here; run outputs belong under `out_julia/`, which
git ignores.

## Licence and provenance

The five fields are released under **CC0 1.0 Universal** (SPDX: `CC0-1.0`); the
full text is in [`LICENSE`](LICENSE). They are small machine-generated numeric
fields that encode published benchmark initial conditions and carry no creative
expression, so CC0 gives the least friction: no attribution obligation and no
licence-compatibility question beside the MIT code. The scientific credit stays
with the citation of Blankenbach et al. (1989), which
`examples/benchmark_cases.jl` prints and
[the validation page](../../docs/en/validation.md#steady-benchmarks) repeats.
The rest of the repository is MIT; the ASPECT plugins are GPL-2.0-or-later and
the benchmark provenance records are CC0-1.0, as [NOTICE](../../NOTICE) records.
