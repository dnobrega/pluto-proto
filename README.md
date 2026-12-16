# PLUTO Proto

**A Python toolkit for reading, analyzing, and visualizing Cartesian PLUTO MHD simulations.**

PLUTO Proto provides efficient access to native and derived variables, physical unit conversions, synthetic solar observations, 2D plots, and MP4 animations. It shares variable names, units and figure styles with [Bifrost Proto](https://github.com/dnobrega/bifrost-proto).

**Author:**
- Daniel Nóbrega-Siverio (Université Paris-Saclay, CEA, AIM; Rosseland Centre for Solar Physics, University of Oslo).

**Contributors:**

- Claude Opus 5.5 (Anthropic), AI assistant: alignment of units, names and figures
  with Bifrost Proto, uniform resampling, user-registered variables, reuse of
  intermediate results, bug fixes, testing and documentation.
- ChatGPT (OpenAI), AI assistant: algorithm development, numerical optimization,
  code review and documentation.

## License and citation

PLUTO Proto is released under the **[BSD 3-Clause License](LICENSE)**.

If you use PLUTO Proto in scientific research, please cite the repository. Citation information is available in [`CITATION.cff`](CITATION.cff). Third-party attribution and licensing details are in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## Installation

Install directly from GitHub:

```bash
pip install git+https://github.com/dnobrega/pluto-proto.git
```

Or clone the repository for development:

```bash
git clone https://github.com/dnobrega/pluto-proto.git
cd pluto-proto
pip install -e ".[test]"
```

## Quick start

### Set the units of your run

Place a `pluto-proto.toml` file in the run directory with the PLUTO unit scales in CGS and the equation of state:

```toml
eos = "ideal"
mu = 0.60
gamma = 1.6666666666666667
hydrogen_fraction = 0.74
helium_fraction = 0.26

[units]
length = 1.0e8     # cm
density = 1.0e-7   # g/cm^3
velocity = 1.0e6   # cm/s
```

### Read simulation data

```python
from pluto_proto import PlutoData

dd = PlutoData("/path/to/simulation")
snap = dd.snaps[0]  # First available snapshot

# Coordinates in Mm
xx = dd.get_x()
yy = dd.get_y()
zz = dd.get_z()

# Read physical quantities
tg = dd.get_var("tg", snap)  # Full 3D cube
bz = dd.get_var("b_z", snap, x=slice(2, 12), y=slice(0, 10), z=2)  # 2D subdomain
uz = dd.get_var("u_z", snap, x=25.5, units="cgs")  # YZ plane
ti = dd.get_var("tg", snap, y=2, uniform=True)  # Evenly spaced samples
```

Spatial coordinates use Mm. By default, variables are returned in **`solar` units**; `code`, `cgs`, and `si` are also supported.

### Find variables and inspect units

```python
# Get variable information and physical units
print(dd.info("b_z"))
print("----")
print(dd.get_units("j_x"))

# List registered variables
print(dd.variables())
print("----")

# Search names, aliases, and descriptions (e.g., pressure)
print(dd.variables("pressure"))
```

### Plot simulation quantities

```python
# Default colormap and normalization
dd.plot("tg", snap, z=2)

# Overlay a |B| = 100 G contour and save the PNG
dd.plot(
    "tg",
    snap,
    z=1.5,
    contours={
        "var": "modb",
        "levels": [1e2],
        "colors": "white",
        "linewidths": 0.7,
    },
    png=True,
    overwrite=True,
)
```

With `png=True`, plots are saved under `plots/` in the output directory. `overwrite=True` allows replacing an existing PNG. 2D runs need no cut: `dd.plot("tg", snap)`.

### Synthetic EUV and X-ray observations

Synthetic channels are available for SDO/AIA, Solar Orbiter/EUI, and Hinode/XRT.

```python
from matplotlib.colors import LogNorm

# Local emissivity on an XZ slice; automatically scale positive values
dd.plot("aia193", snap, y=2, norm=LogNorm(clip=True))

# LOS-integrated intensity, with the default color scale
dd.plot("aia193", snap, los="z")
```

As in Bifrost Proto, plasma below `z = 0` or cooler than 10⁴ K does not emit. The [user guide](docs/USER_GUIDE.md#6-synthetic-observations-and-los-integrals) explains how to change these limits.

### Create movies

```python
# Temporal evolution at a fixed height
dd.movie("tg", dd.snaps, z=2)

# Spatial scan along X in a single snapshot (successive YZ slices)
dd.movie("tg", snap, scan="x", every=2)
```

Movies use consistent color scales and are saved under `movies/` in the output directory by default. MP4 encoding requires FFmpeg with `libx264`.

## Documentation

See the [user guide](docs/USER_GUIDE.md) for run configuration, selections, your own variables, LOS integrals and the full list of options, and the [developer notes](docs/DEVELOPER_NOTES.md) for numerical methods, memory use and tests.

## Acknowledgements

This research has been supported by the European Research Council through the
Synergy Grant number 810218 ("The Whole Sun", ERC-2018-SyG); by the Centre
National d'Etudes Spatiales (CNES) Solar Orbiter project; by the Research
Council of Norway through its Centres of Excellence scheme, project number
262622.
