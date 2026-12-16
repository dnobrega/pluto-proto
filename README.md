# PLUTO Proto

A Python toolkit for reading, analyzing, and visualizing Cartesian PLUTO MHD simulations.

PLUTO Proto provides efficient access to native and derived variables, physical unit conversions, synthetic solar observations, 2D plots, and MP4 animations, following the philosophy of [Bifrost Proto](https://github.com/dnobrega/bifrost-proto)

**Author:** 
- Daniel Nóbrega-Siverio (Université Paris-Saclay, CEA, AIM; Rosseland Centre for Solar Physics, University of Oslo).

**Contributors:**

- Claude Opus 5.5 (Anthropic), AI assistant: code review, bug fixes, testing,
  packaging and documentation.
- ChatGPT (OpenAI), AI assistant: algorithm development, numerical optimization,
  code review and documentation.

## License and citation

PLUTO Proto is released under the **[BSD 3-Clause License](LICENSE)**.

If you use PLUTO Proto in scientific research, please cite the repository. Citation information is available in [`CITATION.cff`](CITATION.cff).

## Installation

Install directly from GitHub:

```bash
pip install git+https://github.com/dnobrega/pluto-proto.git
```

This also installs NumPy, Numba, Matplotlib and tqdm. Movies need FFmpeg with `libx264`, which is installed separately.

Or clone the repository for development:

```bash
git clone https://github.com/dnobrega/pluto-proto.git
cd pluto-proto
pip install -e ".[test]"
```

## Quick start

### Read simulation data

```python
from pluto_proto import PlutoData

# Run directory or its output directory, here the current one.
# Elsewhere: PlutoData(fdir="/path/to/simulation")
dd = PlutoData()
snap = dd.snaps[0]  # First available snapshot

# Coordinates in Mm
xx = dd.get_x()
yy = dd.get_y()
zz = dd.get_z()

# Read physical quantities
tg = dd.get_var("tg", snap)  # Full 3D cube (nx, ny, nz) [float32]
tg = dd.get_var("tg", snap, dtype="float64")  # Full 3D cube (nx, ny, nz) [float64]
rho = dd.get_var("rho", snap, units="code", dtype="native")  # Stored field, not copied
bz = dd.get_var(
    "b_z", snap, x=slice(2, 12), y=slice(0, 10), z=2, method="linear"
)  # 2D subdomain
```

`dd.snaps` lists IDs with complete output by file size. `dd.announced_snaps` lists IDs advertised by the descriptor. An actively written, preallocated file can reach its final length before its contents are ready. Analyze finalized output directories or snapshots that the run has published atomically. The reader accepts `.dbl` and `.flt`, both byte orders and both PLUTO binary layouts. When both descriptors exist, `.dbl` is preferred. Pass `format="flt"` to choose single-precision output.

## Run metadata

Physical coordinates and derived quantities use the run's unit scales and EOS. Place a `pluto-proto.toml` beside your run configuration or pass its path as `config=`. Use `config="examples/iswat.toml"` for ISWAT 007 when running from this repository. That profile uses the fully ionized H/He approximation for `ne` and `nh`.

```toml
eos = "ideal"
mu = 0.60
gamma = 1.6666666666666667
hydrogen_fraction = 0.74
helium_fraction = 0.26
periodic = [false, false, false]

[units]
length = 1.0e8     # cm
density = 1.0e-7   # g/cm^3
velocity = 1.0e6   # cm/s

[storage_units]
dbl = "code"
flt = "code"       # Set "cgs" if PLUTO wrote this stream in CGS.
```

The constructor can infer literal unit macros and `EOS` from a local `definitions.h` and paired periodic boundaries from a local `pluto.ini`. Expressions such as `(CONST_mp*1.e9)` and macros defined with several values are ignored, so set those scales in the TOML file. When you open `output/` directly, these three files are also looked up in the run directory above it. It accepts a `RunConfig` object as an alternative to TOML. `units="code"` exposes normalized quantities. Index selections need no coordinate conversion. Physical selections use the independent `coord_units` argument, with `solar` (Mm) by default. `get_var` accepts `x/y/z` in physical coordinates and `ix/iy/iz` in zero-based indices. A scalar removes the selected axis. Physical slices include both limits, as in Bifrost Proto, and select native samples, optionally with a positive stride. A slice without samples raises an error. For scalar or vector physical coordinates, `method="linear"` interpolates between adjacent samples and extends the nearest sample to the grid edge. With `units="code"`, `tg` remains in kelvin and `ne`/`nh` remain in cm⁻³.

## Precision and topology

The coordinate accessors and `get_grid()` accept the same physical and index selectors as `get_var()`. Coordinates returned by default are in Mm. `coord_units` controls the units of physical selectors and `units` controls the returned coordinates.

```python
x, y, z = dd.get_grid(x=slice(-20, 20), iy=0, iz=slice(None, None, 2))
dz_center = dd.get_dz1d(iz=slice(0, 10))
dz_cell = dd.get_dz1d(cell_width=True)
```

`get_dx1d()`, `get_dy1d()`, and `get_dz1d()` give local center spacings. Use `cell_width=True` for face-to-face widths. `get_dx()`, `get_dy()`, and `get_dz()` return the arithmetic means of the selected spacings or widths.

- Materialized `get_var()` outputs default to `float32`. `dtype="float64"` requests a double-precision result. `dtype="native"` returns a read-only basic view of a stored field in its storage units. `out=` accepts a writable destination of the selected shape and dtype, including mapped `.npy` arrays.
- `b_x`, `b_y`, `b_z` refer to centers. `b_x_face`, `b_y_face`, `b_z_face` retain the corresponding `N+1` face axis. `centered=True` averages the two bounding native faces when the requested field lives on faces. `get_xf()`, `get_yf()`, and `get_zf()` return actual cell edges.
- `divb` is the finite-volume divergence of the native CT face field. `divb_center`, `divu`, `curlb_x/y/z` and `modcurlu` use pointwise differences on the actual mesh. Near a nonperiodic physical boundary, the diagnostic uses a unilateral stencil. Internal cuts and tiles keep their true neighbours. CT subtracts the original face values in double precision before casting the result.
- The static mesh keeps three spatial axes, using singleton axes for inactive dimensions. In 2D runs, `plot()` and `movie()` use the only plane when no cut is given. Spatial derivatives along inactive axes are zero. Curvilinear geometries and AMR need their own mesh operators.

### Uniform samples

Any of the three axes of a PLUTO mesh can be stretched. `uniform=` interpolates the selected region linearly to the same number of evenly spaced samples, and the coordinate accessors take the same argument.

```python
tg = dd.get_var("tg", snap, uniform=True)  # All three axes
x, y, z = dd.get_grid(uniform=True)
cut = dd.get_var("b_z", snap, y=4.0, z=slice(0, 20), uniform="z")  # Only Z
dz = dd.get_dz(z=slice(0, 20), uniform=True)
```

`uniform` accepts `True` or the axes to resample, such as `"z"` or `"xz"`. `uniform_z=True` is equivalent to `uniform="z"`, so Bifrost Proto scripts run unchanged. Each axis becomes uniform with its own spacing, so `dx`, `dy` and `dz` can still differ. Derived quantities are evaluated on the native mesh before interpolating. Linear interpolation does not conserve volume integrals and loses detail where cells are smaller than the new spacing, so use native samples for budgets. `integrate_los()` always does.

### Your own variables

`register_variable()` gives units, a label and aliases to a field that PLUTO wrote, or defines a new quantity with a recipe. Registered names work in `get_var()`, plots, movies and LOS integrals, and last as long as `dd`.

```python
dd.register_variable(
    "heating", storage_name="q1", unit_type="energy_rate_density"
)  # A user output of PLUTO


@dd.register_variable("losses", unit_type="energy_rate_density", units="cgs")
def losses(f):
    return 1e-22 * f("ne") * f("nh")


dd.plot("losses", snap, z=2.0)
```

A recipe receives its inputs and returns its result in `units`, which is `"code"` by default. `f("b_x")` reads any quantity at cell centers, `f.derivative("b_x", "z")` differentiates it on the native mesh and `f.coordinate("z")` returns the coordinate. Recipes run on tiles, so they must work element by element. `register_vector()` registers three stored components. `dd.get_unit_type("tg")` shows the category of an existing variable.

Registering an official name changes where its values come from, also for the quantities derived from it. For example, a recipe for `ne` with partial ionization is used in the EUV and X-ray synthesis, and recipes for `e_x`, `e_y` and `e_z` provide the total electric field of `sp_z` and `eparb`. A stored field always has priority over a recipe.

## EUV and X-ray synthesis and plots

PLUTO Proto includes the **seven SDO/AIA EUV channels, Solar Orbiter/EUI HRI 174 Å, and nine Hinode/XRT filters** from Bifrost Proto 0.1.47. The tables load automatically and `dd.response_info("aia193")` returns the calibration metadata. The [instrument response resources](src/pluto_proto/resources/instrument_responses/) describe the table format. The [third-party notices](THIRD_PARTY_NOTICES.md) document the sources and attribution.

Local emissivity is `ne * nH * response` in DN cm⁻¹ s⁻¹ pix⁻¹. LOS integration gives DN s⁻¹ pix⁻¹. An existing `response_dir` setting can still override the bundled calibration.

Plots and movies use Bifrost Proto's unit typography, with ordinary spaces between upright symbols and MathText superscripts. In `units="solar"`, speeds use km s⁻¹, accelerations use km s⁻², and lengths use Mm. LOS integrals in `units="solar"`, the default, run over cm as in Bifrost Proto, so `b_z` gives G cm and `u_z` gives km s⁻¹ cm. For custom figures and tables, use `dd.get_units("uz", latex=True)` or `dd.info("uz", latex=True)["units"]`. For a LOS-integrated label, use `dd.get_units("aia193", latex=True, integrated=True)`. The default `get_units()` output is plain text.

The synthesis uses Bifrost Proto's mask by default: cells below the surface (`z < 0`) or cooler than 10⁴ K contribute zero. If the surface is elsewhere in your run, change the limits with these top-level keys in `pluto-proto.toml`, before any TOML sections. Set either key to `false` to disable it.

```toml
response_height_min = 0.0          # Mm in the simulation's Z coordinate
response_temperature_min = 1.0e4  # K
```

The height limit applies to cell centers and is ignored in runs without an active Z dimension. The mask applies to local emissivity before sampling and to LOS projections in X, Y, and Z. LOS bounds can independently clip the integration path.

```python
maps = dd.integrate_los(["aia94", "aia171", "aia193"], snap, los="x")
hot = dd.integrate_los("aia193", snap, los="z", bounds=(3, 80))
fig, ax, image = dd.plot("aia193", snap, los="z", cmap="inferno")
```

LOS integration uses native cell widths and `float64` accumulation. Physical clipping uses the intersection length with each cell. Instrument maps are returned in DN/s/pix. The `auto` engine uses a parallel kernel for larger instrument calculations. `engine="numpy"` selects the independent array implementation. Set `NUMBA_NUM_THREADS` according to the allocated cores. See [PLAN_PLUTO_PROTO.md](PLAN_PLUTO_PROTO.md) for design and validation milestones.

## Bifrost-style figures and movies

`plot()` uses the same variable-specific colormaps and default ranges as Bifrost Proto, including different scales for local emissivities and integrated instrument maps. For example, `tg` uses `turbo` with a logarithmic 10³–2 × 10⁶ K range, `b_z` uses `Greys_r` with a −500–500 G range, and `u_z` uses `bwr_r` with a −10–10 km/s range. Override `cmap`, `norm`, `vmin`, or `vmax` to change the display. `get_plot_preset(var)` exposes the default palette name and a fresh norm. Colorbars default to the top, and the titles show the selected plane and snapshot time.

```python
dd.plot(
    "tg",
    snap,
    z=2.0,
    x=slice(-30, 30),
    contours={"var": "b_z", "levels": [-100, 100], "colors": "white"},
)
dd.movie("tg", dd.snaps, z=2.0, fps=12)
dd.movie("aia171", dd.snaps, los="x", z=slice(0, 60), fps=12)
dd.movie("b_z", snap, scan="z", z=slice(0, 20), every=4)
```

Figures use `imshow`, as in Bifrost Proto. Stretched axes are interpolated linearly onto the same number of evenly spaced samples, for both the image and its contours. LOS integrals are computed on the native cells and interpolated afterwards. Pixel centers keep their coordinates and the limits extend half a pixel beyond the first and last centers, as in Bifrost Proto, so on stretched axes they can differ slightly from the outer faces of the mesh. Where cells are much smaller than the average spacing, the image has less detail than the mesh. Use `get_var()` with `get_xf()`, `get_yf()` and `get_zf()` to draw native cells. A physical slice along the LOS clips the integration path, while slices on the other axes select the displayed region. LOS projections always use bounded tiles. Movies require FFmpeg with `libx264` and are saved under `movies/` in the output directory by default. A movie fixes the normalization after the first frame, reuses the same figure and streams frames directly to FFmpeg. Use `output=` for a custom path and `overwrite=True` to replace an existing MP4. `plot(..., png=True)` saves a PNG under `plots/`. Default file names follow Bifrost Proto and include the plane, its position and any selected region, as in `tg_0007_XY_z=2.00_x=1.00-5.00.png`.

Spatial scans along X and Y read and evaluate the selected volume in native Z slabs, then reuse the results when encoding. Small scans fit in memory. Larger scans use a temporary `float32` file in the system temporary directory (or `TMPDIR`), sized at four bytes per selected cell, and clean it up when encoding finishes. A single `tqdm` bar shows the progress in notebooks and terminals. It switches from counting prepared slabs to counting encoded frames when applicable. Pass `progress=False` to silence it. `movie()` returns the path to the completed MP4.

## Bifrost quantity compatibility

The catalogue recognizes the 248 canonical names and 49 historical aliases in Bifrost Proto 0.1.47. Its names are the canonical ones. `eint`, `divb_ct`, `jxb_x/y/z`, `vort_x/y/z` and `vorticity` are aliases of `e`, `divb`, `lf_x/y/z`, `curlu_x/y/z` and `modcurlu`. `variables("velocity divergence")` searches names, aliases, descriptions and unit categories, and a query equal to a name or alias returns only that variable. Pass `include_aliases=True` to include aliases in the returned list. `info("absdivu")` reports the description, aliases, mesh location, unit category (`inverse_time`), plain units (`s^-1`) and whether a native field is used. Use `latex=True` for MathText superscripts.

| Family | PLUTO source |
| --- | --- |
| Momentum, energies, Mach numbers, velocity projections, field angles, pressure gradients and force terms | Cell-centred calculations on the native mesh. `divb` uses the actual CT faces. |
| `e_ideal_*`, `sp_ideal_*`, `sp_ideal_emerg_z`, `sp_ideal_shear_z` | The ideal contribution is reconstructed from velocity and magnetic field. `sp_*` is the total flux and raises an error unless the total electric field is exported. |
| `eparb`, `eperpb`, `keparb`, `taurec3d`, `taudif3d` | Export the full electric field as `e_x`, `e_y`, `e_z` or `ex`, `ey`, `ez` in the configured storage units. |
| `tg_eos`, `pg_eos`, `gamma1`, `cs_gamma`, `hpg_hydro` | The configured ideal EOS supplies the thermodynamic values. `hpg_hydro` also requires the gravity magnitude as `gravity` in cm/s². |
| `qjoule`, `qvisc`, `qthin`, `qspitz`, `qrad`, `qgenrad`, non-equilibrium populations, opacities and `tau500` | Use matching native output fields. Per-mass rates and timescales use these sources where available. |

The plotting presets and labels are adapted from Bifrost Proto. The SunPy notice for the instrument palettes is included in `SUNPY_LICENSE.txt`.

## Validation and benchmarks

```bash
ruff check .
ruff format --check .
python -m pytest -q
NUMBA_NUM_THREADS=8 python benchmarks/run.py /path/to/ISWAT/native \
  --config /path/to/pluto-proto.toml --snap 7 --full \
  --aia aia94 aia131 aia171 aia193 aia211 aia335
```

Local validation used the 12 s ISWAT snapshot 007 with a nonuniform `640³` grid and a 23.08 GB `.dbl` file. The temperature cube agreed with an independent binary decoder at 2,048 sampled cells after rounding both results to `float32`. The full native CT residual had an RMS of `5.53 × 10⁻¹¹ G/Mm` and a maximum absolute value of `1.91 × 10⁻⁷ G/Mm`. The residual between the volume integral of the divergence and the net outward flux was `1.82 × 10⁻¹²` in code flux units. A separate `4 × 4 × 640` PLUTO output matched PyPLUTO for `rho`, `prs`, `Bx1`, and `vx3` and for the three coordinate axes.

The AIA check compared 17 rays per channel and axis with SciPy's bilinear interpolator under the same table, abundance and path-length assumptions. EUI HRI 174 and XRT Be-thin were also checked using their calibration tables from Bifrost Proto, a physically clipped LOS, and agreement between the NumPy and Numba engines.

| Workload at `640³` | Output | Peak traced allocation above retained output |
| --- | ---: | ---: |
| `get_var("tg", 7)` | 1,000 MiB | 14.9 MiB |
| `get_var("divb", 7)` | 1,000 MiB | 18.9 MiB |
| Six-channel AIA LOS-Z | 18.75 MiB | 56.6 MiB |

The six-channel AIA memory measurement used the full ISWAT cube. The table uses Python/NumPy allocation tracing after warming the AIA kernel. Mapped file pages, JIT compilation and native allocations outside the tracer are accounted for separately.

On the same Mac ARM and snapshot, with warmed file pages and eight Numba threads, the patch changed the following measurements. The stride of four applies to each of the three axes.

| Operation | Original | Revised | Original → revised auxiliary memory |
| --- | ---: | ---: | ---: |
| `tg`, stride 4 | 1.43 s | 0.075 s | 16.9 → 18.6 MiB |
| `divu`, stride 4 | 5.32 s | 0.204 s | 35.6 → 39.2 MiB |
| `modb`, `640 × 640 × 40`, `float64` output | 0.092 s | 0.065 s | 12.5 → 19.6 MiB |
| Six-channel AIA LOS-Z | 1.93 s | 2.23 s | 206.6 → 56.6 MiB |

The benchmark script reports process RSS and page faults alongside timing, and reports the first call separately from repeat calls.


## Acknowledgements

This research has been supported by the European Research Council through the
Synergy Grant number 810218 ("The Whole Sun", ERC-2018-SyG); by the Centre
National d'Etudes Spatiales (CNES) Solar Orbiter project; by the Research
Council of Norway through its Centres of Excellence scheme, project number
262622.
