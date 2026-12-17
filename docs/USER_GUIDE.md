# PLUTO Proto — User Guide

For a shorter introduction, start with the [README](../README.md). For numerical methods and memory use, see the [developer notes](DEVELOPER_NOTES.md).

## 1. Open a simulation

```python
from pluto_proto import PlutoData

dd = PlutoData("/path/to/simulation")  # Run directory or its output directory
print(dd.snaps)  # Snapshots with complete files
```

The reader accepts `.dbl` and `.flt` files with either byte order and one or several files per snapshot. If both formats exist it uses `.dbl`; choose the other with `format="flt"`. `dd.announced_snaps` also lists snapshots whose files are missing or incomplete. Files are checked by size, so do not read a snapshot while PLUTO is still writing it.

The mesh must be Cartesian and static. Its three axes can be stretched, and 1D and 2D runs have one cell along the inactive axes.

## 2. Run configuration

Units, the equation of state and the composition come from `pluto-proto.toml`, in the run directory or passed as `config=`. You can also pass a `RunConfig` object. [`examples/iswat.toml`](../examples/iswat.toml) is a complete example.

```toml
eos = "ideal"
mu = 0.60
gamma = 1.6666666666666667
hydrogen_fraction = 0.74
helium_fraction = 0.26
periodic = [false, false, false]
gravity = 2.74e4   # cm/s^2, only for hpg_hydro

[units]
length = 1.0e8     # cm
density = 1.0e-7   # g/cm^3
velocity = 1.0e6   # cm/s

[storage_units]
dbl = "code"
flt = "code"       # "cgs" if PLUTO wrote these files in CGS
```

Values missing from the file are taken from `definitions.h` and `pluto.ini` when possible. Expressions such as `(CONST_mp*1.e9)` are not evaluated, so set those scales in the TOML file.

## 3. Coordinates, selections and units

```python
tg = dd.get_var("tg", snap)  # Full cube (nx, ny, nz)
bz = dd.get_var("b_z", snap, x=slice(2, 12), z=2, method="linear")
rho = dd.get_var("rho", snap, iz=slice(0, 20), units="code", dtype="native")
x, y, z = dd.get_grid(x=slice(2, 12), iz=slice(0, 20))
```

- `x`, `y`, `z` select physical coordinates, in Mm unless you change `coord_units`. `ix`, `iy`, `iz` select indices. A scalar removes the axis.
- Physical slices include both limits and return native samples. A slice without samples raises an error.
- `method="linear"` interpolates at scalar or listed coordinates. The default is the nearest sample.
- `units` accepts `"solar"` (default), `"cgs"`, `"si"` and `"code"`. With `"code"`, `tg` stays in K and `ne` and `nh` in cm⁻³.
- `dtype` is `"float32"` by default. `"float64"` gives double precision and `"native"` a read-only view of a stored field. `out=` writes into an existing array.

`get_dx1d()`, `get_dy1d()` and `get_dz1d()` return the spacing between centers, or the cell widths with `cell_width=True`. `get_dx()`, `get_dy()` and `get_dz()` return their mean. `get_xf()`, `get_yf()` and `get_zf()` return the cell edges.

`b_x`, `b_y` and `b_z` refer to cell centers. `b_x_face`, `b_y_face` and `b_z_face` are the staggered fields, with one more sample along their axis.

`j_x`, `j_y`, `j_z` and `curlb_*` are on cell edges if the run stores `Bx1s`, `Bx2s` and `Bx3s`, as in Bifrost Proto. They have one more sample along the other two axes, and current sheets keep their width and peak. Without those fields they are at centers. `dd.get_location("j_x")` says where a variable is and `dd.get_grid(location="xedge")` returns its coordinates.

`centered=True` moves any variable to cell centers, for example to combine it with `tg` or `u_x`:

```python
jz = dd.get_var("j_z", snap, centered=True)  # Same shape as tg
```

`modj` and `modcurlb` are always at centers. They average the squares of the edge values, so `modj**2` integrates to the same total as the edges. `j_*` at centers does not: in a sheet one cell wide it has half the peak.

### Uniform samples

```python
tg = dd.get_var("tg", snap, uniform=True)  # All three axes
cut = dd.get_var("b_z", snap, y=4, z=slice(0, 20), uniform="z")  # Only Z
x, y, z = dd.get_grid(uniform=True)
```

`uniform` interpolates linearly to the same number of evenly spaced samples. It accepts `True` or the axes, such as `"z"` or `"xz"`, and each axis keeps its own spacing. `uniform_z=True` is the Bifrost Proto name for `uniform="z"`. Derived quantities are evaluated on the native mesh first. Interpolation does not conserve integrals, so use native samples for budgets.

## 4. Variables

```python
print(dd.variables("pressure"))  # Search names, aliases and descriptions
print(dd.info("b_z", snap))  # Description, units, source and availability
print(dd.get_units("u_z", latex=True))  # Label for your own figures
```

PLUTO Proto knows the variable names and aliases of Bifrost Proto. Some of them need data that PLUTO does not always write:

| Variables | Requirement |
| --- | --- |
| `divb` | Staggered fields `Bx1s`, `Bx2s`, `Bx3s`. `divb_center` uses centered fields. |
| `sp_*`, `eparb`, `eperpb`, `keparb`, `taurec3d`, `taudif3d` | Total electric field, exported as `ex`, `ey`, `ez` or registered as below. `sp_ideal_*` and `e_ideal_*` only need velocity and magnetic field. |
| `tg`, `cs`, `e`, `ne`, `nh` | Ideal EOS and fully ionized H and He, unless exported or registered. |
| `qjoule`, `qvisc`, `qthin`, `qspitz`, `qrad`, `qgenrad`, `tau500`, opacities and non-equilibrium populations | Exported by the run. |

### Assumptions

PLUTO Proto issues a `PlutoWarning`, once per `PlutoData` object, when one of these assumptions may not hold for the data you request:

- **Full ionization.** `tg`, `ne`, `nh` and the quantities derived from them, synthetic observations included, use a constant `mu` with fully ionized H and He. The warning appears if the selection has cells below 2×10⁴ K, as in the photosphere and the chromosphere. Runs with another EOS should export these fields, or you can register recipes for them.
- **Vertical along Z.** `hpg_grad`, the horizontal magnitudes such as `b_h`, `sp_ideal_emerg_z`, `sp_ideal_shear_z` and the height limit of synthetic observations take Z as the vertical. In 1D and 2D runs Z is inactive.

To hide them once you have checked them:

```python
import warnings

from pluto_proto import PlutoWarning

warnings.filterwarnings("ignore", category=PlutoWarning)
```

### Your own variables

`register_variable()` gives units, a label and aliases to a field that PLUTO wrote, or defines a new quantity with a recipe. The registration lasts as long as `dd` and works in plots, movies and LOS integrals.

```python
# A user output of PLUTO
dd.register_variable("heating", storage_name="q1", unit_type="energy_rate_density")


# A recipe
@dd.register_variable("losses", unit_type="energy_rate_density", units="cgs")
def losses(f):
    return 1e-22 * f("ne") * f("nh")


dd.plot("losses", snap, z=2)
```

- `f("b_x")` reads any variable at cell centers, `f.derivative("b_x", "z")` differentiates it on the native mesh and `f.coordinate("z")` returns the coordinate.
- Inputs and result use `units`, which is `"code"` by default.
- Recipes run on blocks of the mesh, so they must work element by element.
- `dd.get_unit_type("tg")` shows the category of an existing variable. `register_vector()` registers three stored components.

Registering an official name also changes the quantities derived from it. For example, a recipe for `ne` with partial ionization is used in the synthetic observations. If the run stores the field itself, the stored field has priority over the recipe.

## 5. Plots and movies

```python
dd.plot(
    "tg",
    snap,
    z=2,
    x=slice(0, 12),
    contours={"var": "b_z", "levels": [-100, 100], "colors": "white"},
)
dd.movie("tg", dd.snaps, z=2, fps=12)
dd.movie("b_z", snap, scan="z", z=slice(0, 20), every=4)
```

A plot needs one fixed coordinate, except in 2D runs. Variables are drawn where they are on the mesh, unless you pass `centered=True`. Slices on the other axes crop the image. Colormaps and ranges are those of Bifrost Proto; change them with `cmap`, `norm`, `vmin` and `vmax`, or get them with `dd.get_plot_preset("tg")`. `plot()` returns the figure, the axes and the image.

Stretched axes are interpolated as with `uniform=True`, so the image loses detail where cells are smaller than the mean spacing. Its limits extend half a pixel beyond the first and last centers, as in Bifrost Proto, and can differ slightly from the edges of the mesh.

`png=True` saves the figure under `plots/`, with a name such as `tg_0007_XY_z=2.00_x=0.00-12.00.png`. `png="name.png"` chooses the name. Movies are saved under `movies/`, or where `output=` says, with the color scale of the first frame. Existing files are kept unless `overwrite=True`. Scans along X or Y of large runs use a temporary file in `TMPDIR`. `progress=False` hides the progress bar.

## 6. Synthetic observations and LOS integrals

```python
maps = dd.integrate_los(["aia94", "aia171", "aia193"], snap, los="x")
hot = dd.integrate_los("aia193", snap, los="z", bounds=(3, 20))
dd.plot("aia193", snap, los="z")
dd.movie("aia171", dd.snaps, los="x", z=slice(0, 20))
```

Channels cover seven SDO/AIA filters, Solar Orbiter/EUI HRI 174 Å and nine Hinode/XRT filters, with the response tables of Bifrost Proto. Local emissivity is in DN cm⁻¹ s⁻¹ pix⁻¹ and integrated intensity in DN s⁻¹ pix⁻¹. `dd.response_info("aia193")` describes the calibration, and `response_dir` in the TOML file selects your own tables.

Integrals use the native cell widths. `bounds` limits the path, in Mm. With `units="solar"` the path is in cm, as in Bifrost Proto, so `b_z` gives G cm. `dd.get_units("b_z", integrated=True)` returns the label.

Cells below `z = 0` or cooler than 10⁴ K do not emit. To change these limits, add these keys at the top of `pluto-proto.toml`, or set them to `false` to remove them:

```toml
response_height_min = 0.0         # Mm
response_temperature_min = 1.0e4  # K
```

## 7. Large simulations

Variables are evaluated in blocks, so derived cubes need little memory besides the result. `PlutoData(..., memory_mib=256)` sets the working memory. Cuts and small regions only read the data they need.

```python
# Reuse intermediate results in several calls on the same region
with dd.cache():
    beta = dd.get_var("beta", snap, z=2)
    theta = dd.get_var("theta_jb", snap, z=2)
```

Large synthetic maps use Numba in parallel. Set `NUMBA_NUM_THREADS` to the cores you have been assigned.
