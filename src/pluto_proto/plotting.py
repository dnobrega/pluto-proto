"""Plot native-grid slices without remeshing."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

from .mesh import AXES
from .registry import canonical


def plot(
    data,
    var,
    snap,
    *,
    los=None,
    x=None,
    y=None,
    z=None,
    ix=None,
    iy=None,
    iz=None,
    method="nearest",
    units=None,
    coord_units="solar",
    bounds=None,
    ax=None,
    png=False,
    overwrite=False,
    engine="auto",
    **image_options,
):
    import matplotlib.pyplot as plt

    snapshot = data._snapshot(snap)
    snap = snapshot.number
    normal = [
        i
        for i, selectors in enumerate(zip((x, y, z), (ix, iy, iz)))
        if any(s is not None for s in selectors)
    ]
    if los is None:
        if len(normal) != 1 or bounds is not None:
            raise ValueError("Select one scalar cut with x/y/z or ix/iy/iz")
        units = "solar" if units is None else units
        axis = normal[0]
        values = data.get_var(
            var,
            snap,
            x=x,
            y=y,
            z=z,
            ix=ix,
            iy=iy,
            iz=iz,
            units=units,
            coord_units=coord_units,
            method=method,
            centered=True,
        )
        label = data.get_units(var, snap=snap, units=units)
    else:
        if normal or los not in ("x", "y", "z"):
            raise ValueError(
                "A LOS projection requires one axis and accepts bounds for its path"
            )
        units = "cgs" if units is None else units
        axis = AXES.index(los)
        if bounds is not None:
            bounds = tuple(map(float, bounds))
        values = data.integrate_los(
            var,
            snap,
            los=los,
            bounds=bounds,
            units=units,
            coord_units=coord_units,
            centered=True,
            engine=engine,
        )
        length = data.get_units(var, snap=snap, units=units)
        label = (
            "DN/s/pix"
            if data._spec(canonical(var, snapshot.blocks), snapshot).unit
            == "emissivity"
            else f"({length}) × {_length_label(units)}"
        )
    if values.ndim != 2:
        raise ValueError("Select a scalar coordinate or index for a 2D plot")
    if ax is None:
        fig, ax = plt.subplots(layout="constrained")
    else:
        fig = ax.figure
    horizontal, vertical = (i for i in range(3) if i != axis)
    edges = [
        data._coordinate(i, faces=True, units=coord_units)
        for i in (horizontal, vertical)
    ]
    image = ax.pcolormesh(*edges, values.T, shading="flat", **image_options)
    unit = _length_label(coord_units)
    ax.set(
        xlabel=f"{AXES[horizontal]} [{unit}]",
        ylabel=f"{AXES[vertical]} [{unit}]",
        aspect="equal",
    )
    fig.colorbar(image, ax=ax, label=label)
    if png:
        if png is True:
            cut_value = (x, y, z)[axis]
            index_value = (ix, iy, iz)[axis]
            path_limits = "" if bounds is None else "_{:g}to{:g}".format(*bounds)
            cut = (
                f"los-{los}{path_limits}"
                if los is not None
                else f"{AXES[axis]}-{cut_value:g}"
                if cut_value is not None
                else f"i{AXES[axis]}-{index_value}"
            )
            safe_var = data.info(var, snap, units=units)["name"]
            path = data.folder / "plots" / f"{safe_var}_{snap:04d}_{cut}.png"
        else:
            path = data.folder / Path(png)
        _save_png(fig, path, overwrite)
    return fig, ax, image


def _length_label(units):
    from .units import unit_label

    return unit_label("length", units)


def _save_png(fig, path, overwrite):
    """Publish a complete file, with the permissions of any other new file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(path)
    with TemporaryDirectory(prefix=".pluto-plot-", dir=path.parent) as directory:
        scratch = Path(directory) / path.name
        fig.savefig(scratch, dpi=300, format="png")
        if overwrite:
            scratch.replace(path)
        else:
            os.link(scratch, path)
