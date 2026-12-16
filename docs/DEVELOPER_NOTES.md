# PLUTO Proto — Developer Notes

## Parity with Bifrost Proto

Names, aliases, units, unit labels, LaTeX symbols, color presets, file names and response tables must match Bifrost Proto. `tests/test_bifrost_parity.py` writes the same fields in both formats and compares the two packages; it is skipped if `bifrost-proto` is not installed. Differences that are intended:

- `b`, `u` and `e` are at cell centers. In Bifrost they are at faces or edges. PLUTO only stores the staggered magnetic field, so `j` and `curlb` are the only derived quantities on edges.
- `modj` and `modcurlb` average the squares of the edge components. Bifrost interpolates the components to centers first.
- `units="code"` replaces `units="bifrost"`.
- Every axis can be stretched, so `uniform` and the images resample any of them.
- Recipes registered by the user receive one argument, because evaluation runs in blocks.

## Numerical methods

- Derivatives use three points of the actual mesh, one-sided at nonperiodic boundaries. Cuts and blocks use their true neighbours. Derivatives along inactive axes are zero.
- On edges, `j` and `curlb` are differences between the two cells that share the edge. Their discrete divergence vanishes to rounding. The outer edges of a nonperiodic axis repeat the nearest interior difference.
- Quantities that combine `j` with `b` or `u`, such as `lf_*` and `theta_jb`, use the centered current. On a uniform mesh it equals the mean of the four edges.
- `divb` is the finite-volume divergence of the staggered field, subtracted in double precision.
- Recipes compute in `float64`. Results are converted to `float32` at the end unless `dtype` says otherwise.
- LOS integrals accumulate in `float64` with the length of each cell inside `bounds`.
- Synthetic emissivity is `ne * nh * response`, with bilinear interpolation in `log T` and `log ne`.

## Blocks and memory

`Selection.chunks()` divides a request into blocks small enough for 32 `float64` work arrays within `memory_mib`. A block can carry a stride, so sparse selections skip the cells in between.

`Evaluation` reuses intermediates within a block through `Memo`, limited to a quarter of the budget, and releases them before the next block. `dd.cache()` keeps them between calls instead. Shared arrays are read-only: recipes must not modify what `value()` or `curl()` return. Stored fields are memory maps and are never copied into the memo.

`derivative()` reads the block once with its neighbours, so a derived operand is not evaluated again for each point of the stencil.

## Tests and benchmark

```bash
ruff check .
ruff format --check .
python -m pytest -q
python benchmarks/run.py /path/to/output --config /path/to/pluto-proto.toml --snap 7
```

The reader was validated with a 640³ ISWAT snapshot against an independent decoder, and with a small PLUTO output against PyPLUTO. The synthetic AIA maps were compared with SciPy's bilinear interpolation.
