"""Bifrost-style cuts and projections, drawn with imshow on uniform axes."""

from dataclasses import dataclass
from difflib import get_close_matches
from inspect import signature
from pathlib import Path

import numpy as np

from .mesh import AXES
from .plot_naming import megametres, plane_label, publish
from .selection import Samples
from .units import unit_label


@dataclass(frozen=True)
class Plane:
    values: np.ndarray
    extent: tuple
    centers: tuple
    axis: int
    coordinate: float | None
    bounds: tuple | None
    name: str
    units: str
    spec: object
    snapshot: object


def _selectors(x, y, z, ix, iy, iz, los):
    physical, indexed = [x, y, z], [ix, iy, iz]
    fixed = []
    for i, (coord, index) in enumerate(zip(physical, indexed)):
        if coord is not None and index is not None:
            raise ValueError(f"Specify either {AXES[i]} or i{AXES[i]}")
        value = coord if coord is not None else index
        if value is not None and not isinstance(value, slice):
            if np.ndim(value) != 0:
                raise ValueError("Plot selectors must be scalars or contiguous slices")
            fixed.append(i)
    if los is None:
        if len(fixed) != 1:
            raise ValueError("Select one scalar cut with x/y/z or ix/iy/iz")
        axis = fixed[0]
    else:
        if fixed or los not in ("x", "y", "z"):
            raise ValueError(
                "A LOS projection requires one axis and accepts only slice selectors"
            )
        axis = AXES.index(los)
    return axis, physical, indexed


def _region(selection, axis):
    region = []
    for i, samples in enumerate(selection.axes):
        if i == axis:
            continue
        key = samples.view_key()
        if key is None or samples.lower.size == 0 or (key.step or 1) != 1:
            raise ValueError("Each displayed axis needs a contiguous, nonempty region")
        region.append(key)
    return tuple(region)


def _projection_bounds(data, axis, physical, indexed, bounds, coord_units):
    coord, index = physical[axis], indexed[axis]
    if bounds is not None:
        if coord is not None or index is not None:
            raise ValueError("Use either bounds or a slice along the LOS")
        return tuple(map(float, bounds))
    if coord is None and index is None:
        return None
    faces = data._coordinate(axis, faces=True, units=coord_units)
    if coord is not None:
        if coord.step not in (None, 1):
            raise ValueError("A LOS interval cannot have a stride")
        return (
            faces[0] if coord.start is None else float(coord.start),
            faces[-1] if coord.stop is None else float(coord.stop),
        )
    start, stop, step = index.indices(faces.size - 1)
    if step != 1 or stop <= start:
        raise ValueError("Select a contiguous, nonempty range of LOS cells")
    return faces[start], faces[stop]


def check_options(caller, options, *functions):
    """Reject misspelled options before reading data, suggesting the closest one."""
    from matplotlib.artist import ArtistInspector
    from matplotlib.axes import Axes
    from matplotlib.image import AxesImage

    known = {
        name
        for function in (*functions, Axes.imshow)
        for name in signature(function).parameters
        if not name.startswith("_")
    }
    known.update(ArtistInspector(AxesImage).get_setters())
    for name in options:
        if name not in known and not name.startswith("_"):
            close = get_close_matches(name, known, n=1)
            hint = f"; did you mean {close[0]!r}?" if close else ""
            raise TypeError(f"{caller}() got an unexpected option {name!r}{hint}")


def default_cut(data, physical, indexed, los, coord_units):
    """Select the only plane of a 2D run when no cut was requested.

    A slice along the inactive axis must contain that plane.
    """
    physical, indexed = list(physical), list(indexed)
    single = [i for i, count in enumerate(data.shape) if count == 1]
    if (
        los is None
        and len(single) == 1
        and all(
            value is None or isinstance(value, slice) for value in physical + indexed
        )
    ):
        axis = single[0]
        selection = data._selection("center", physical, indexed, "nearest", coord_units)
        if not selection.full_shape[axis]:
            raise ValueError(
                f"{indexed[axis]!r} does not select the only {AXES[axis].upper()} plane"
            )
        physical[axis], indexed[axis] = None, 0
    return physical, indexed


def _uniform_plane(values, centers):
    """Resample both displayed axes as ``get_var(..., uniform=True)`` does."""
    uniform = []
    for axis, old in enumerate(centers):
        samples, new = Samples(np.arange(old.size), False).uniform(old)
        mapped = samples.apply(values[..., None], axis, slice(0, None), slice(None))[
            ..., 0
        ]
        values = mapped.astype(values.dtype, copy=False)
        uniform.append(new)
    return values, tuple(uniform)


def read_plane(
    data,
    var,
    snap,
    *,
    x=None,
    y=None,
    z=None,
    ix=None,
    iy=None,
    iz=None,
    los=None,
    bounds=None,
    coord_units="solar",
    units=None,
    centered=None,
    method="nearest",
    engine="auto",
    _preloaded=None,
):
    snapshot = data._snapshot(snap)
    name = data._canonical(var, snapshot)
    spec = data._spec(name, snapshot)
    if units is not None:
        units = units.lower()
    else:
        units = (
            data.config.storage_units.get(snapshot.format, "code")
            if spec.unit is None
            else "solar"
        )
    axis, physical, indexed = _selectors(x, y, z, ix, iy, iz, los)
    location = "center" if centered or los is not None else spec.location
    transverse = tuple(i for i in range(3) if i != axis)
    if los is not None:
        bounds = _projection_bounds(data, axis, physical, indexed, bounds, coord_units)
        physical[axis] = indexed[axis] = None
    elif bounds is not None:
        raise ValueError("bounds requires a LOS projection")
    selection = data._selection(location, physical, indexed, method, coord_units)
    region = _region(selection, axis)
    samples = data.get_grid(location=location, units=coord_units)
    coordinate = None
    if los is None:
        if _preloaded is None:
            selectors = dict(
                zip(("x", "y", "z", "ix", "iy", "iz"), (*physical, *indexed))
            )
            values = data.get_var(
                var,
                snapshot.number,
                **selectors,
                units=units,
                coord_units=coord_units,
                method=method,
                centered=centered,
            )
        else:
            values = _preloaded
        cut = selection.axes[axis]
        if cut.upper is None:
            coordinate = samples[axis][cut.lower[0]]
        else:
            w = cut.weight[0]
            coordinate = (1 - w) * samples[axis][cut.lower[0]] + w * samples[axis][
                cut.upper[0]
            ]
    else:
        values = data.integrate_los(
            var,
            snapshot.number,
            los=los,
            bounds=bounds,
            units=units,
            coord_units=coord_units,
            centered=centered is None or centered,
            engine=engine,
            region=region,
        )
    shape = tuple(part.stop - part.start for part in region)
    if values.shape != shape:
        raise ValueError(f"Expected a 2-D plot of shape {shape}, got {values.shape}")
    mesh_edges = data.get_grid(units=coord_units)
    centers = tuple(samples[i][part] for i, part in zip(transverse, region))
    values, centers = _uniform_plane(values, centers)
    extent = []
    staggered = data.mesh.staggered(location)
    for i, part, positions in zip(transverse, region, centers):
        if positions.size > 1:
            half = 0.5 * (positions[1] - positions[0])
            extent.extend((positions[0] - half, positions[-1] + half))
            continue
        # A single sample has no spacing, so draw the width of its cell.
        faces = data._coordinate(i, faces=True, units=coord_units)
        if i in staggered:
            faces = np.r_[faces[0], mesh_edges[i], faces[-1]]
        extent.extend((faces[part.start], faces[part.stop]))
    return Plane(
        values,
        tuple(extent),
        centers,
        axis,
        coordinate,
        bounds,
        name,
        units,
        spec,
        snapshot,
    )


def set_titles(ax, data, plane, coord_units):
    direction = AXES[plane.axis].upper()
    position = (
        ""
        if plane.axis >= data.mesh.dimensions  # The plane of a 2D run.
        else f"LOS={direction}"
        if plane.coordinate is None
        else f"{direction}={plane.coordinate:.2f} {unit_label('length', coord_units)}"
    )
    scales = data.config.units
    if scales.length is None or scales.velocity is None:
        time = f"t={plane.snapshot.time:g} code"
    else:
        seconds = plane.snapshot.time * scales.convert("time", "code", "solar")
        time = f"t={seconds / 60:.2f} min"
    return ax.set_title(position, loc="left"), ax.set_title(time, loc="right")


def overlay(ax, data, contours, snap, background, **read_options):
    """Draw contours, centered by default if the image of ``background`` is."""
    if not isinstance(contours, dict) or not isinstance(contours.get("var"), str):
        raise TypeError("contours must be a mapping with a 'var' name")
    options = dict(contours)
    var = options.pop("var")
    centered = read_options.get("centered") or (
        data.get_location(background, snap) == "center"
    )
    read_options["centered"] = options.pop("centered", centered)
    read_options["units"] = options.pop("units", read_options.get("units"))
    plane = read_plane(data, var, snap, **read_options)
    return ax.contour(*plane.centers, plane.values.T, **options)


def plot(
    data,
    var,
    snap=None,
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
    aspect="equal",
    cbar=True,
    cbar_position="top",
    figsize=None,
    title=True,
    minor_ticks=True,
    contours=None,
    centered=None,
    png=False,
    dpi=300,
    overwrite=False,
    engine="auto",
    los_stream=False,
    low_memory=None,
    _preloaded=None,
    **image_options,
):
    """Draw a cut or a LOS integral with the Bifrost Proto display presets.

    A cut needs one fixed coordinate, such as ``z=2`` or ``iz=10``, except in 2D runs,
    which have a single plane. Slices on the other axes crop the image. ``los="z"``
    draws the integral along an axis instead, limited to ``bounds``.

    Variables are drawn where they are located on the mesh. ``centered=True`` moves
    face and edge variables to cell centers. ``contours`` is a mapping with the
    ``var`` to overlay and options of ``Axes.contour``. Options that are not listed go
    to ``Axes.imshow``, such as ``cmap``, ``norm``, ``vmin`` and ``vmax``.

    Return the figure, the axes and the image.

    Stretched axes are interpolated to uniform spacing and shown with ``imshow``.
    LOS integrals use the native cells and are interpolated afterwards.

    ``png=True`` saves a descriptive name under ``plots/``. A bare filename goes to
    the same directory, and other relative paths start at the output directory.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.ticker import AutoMinorLocator

    from .labels import latex_varname, reference_name
    from .plot_defaults import resolve_style

    check_options("plot", image_options, plot)
    if los is None and los_stream:
        raise ValueError("los_stream requires a LOS projection")
    if los is not None and contours is not None:
        raise ValueError("Contours require a cut")
    if cbar and cbar_position not in ("top", "bottom", "left", "right"):
        raise ValueError("cbar_position must be top, bottom, left or right")
    (x, y, z), (ix, iy, iz) = default_cut(
        data, (x, y, z), (ix, iy, iz), los, coord_units
    )
    read_options = {
        "los": los,
        "x": x,
        "y": y,
        "z": z,
        "ix": ix,
        "iy": iy,
        "iz": iz,
        "method": method,
        "units": units,
        "coord_units": coord_units,
        "bounds": bounds,
        "centered": centered,
        "engine": engine,
    }
    if png:
        # Reject a bad destination before reading or drawing anything.
        if (
            not isinstance(dpi, (int, np.integer))
            or isinstance(dpi, (bool, np.bool_))
            or dpi < 1
        ):
            raise ValueError("dpi must be a positive integer")
        snapshot = data._snapshot(snap)
        axis, physical, indexed = _selectors(x, y, z, ix, iy, iz, los)
        mode = plane_label(
            axis,
            los,
            bounds,
            physical,
            indexed,
            megametres(data, coord_units),
            axis < data.mesh.dimensions,
        )
        path = _png_path(data, var, snapshot, png, mode)
        if path.exists() and not overwrite:
            raise FileExistsError(f"{path} already exists; set overwrite=True")
    plane = read_plane(data, var, snap, **read_options, _preloaded=_preloaded)
    resolve_style(
        data, plane.name, plane.spec, plane.values, plane.units, los, image_options
    )
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    horizontal, vertical = (i for i in range(3) if i != plane.axis)
    label = latex_varname(reference_name(plane.name))
    unit = data.get_units(
        var,
        snap=plane.snapshot.number,
        units=plane.units,
        latex=True,
        integrated=los is not None,
    )
    if los is not None:
        label = rf"$\int {label[1:-1]}\,\mathrm{{d}}{los}$"
    image = ax.imshow(
        plane.values.T,
        origin="lower",
        extent=plane.extent,
        aspect=aspect,
        **image_options,
    )
    low, high = image.get_clim()
    if isinstance(image.norm, LogNorm) and 0.0 < high - low < 1e-9 * high:
        # Matplotlib cannot draw the colorbar of a range at rounding level.
        image.set_clim(0.9 * low, 1.1 * high)
    length = unit_label("length", coord_units)
    ax.set(
        xlabel=f"{AXES[horizontal]} ({length})",
        ylabel=f"{AXES[vertical]} ({length})",
    )
    if minor_ticks:
        ax.xaxis.set_minor_locator(AutoMinorLocator())
        ax.yaxis.set_minor_locator(AutoMinorLocator())
        ax.tick_params(which="both", direction="out")
    if title:
        set_titles(ax, data, plane, coord_units)
    if contours is not None:
        ax._pluto_contours = overlay(
            ax, data, contours, plane.snapshot.number, var, **read_options
        )
    if cbar:
        label = label if not unit else f"{label} ({unit})"
        _add_colorbar(fig, ax, image, label, cbar_position)
    if png:
        with publish(path, overwrite) as scratch:
            fig.savefig(scratch, dpi=dpi, format="png", bbox_inches="tight")
    return fig, ax, image


def _add_colorbar(fig, ax, image, label, position):
    if fig.get_constrained_layout():
        return fig.colorbar(
            image,
            ax=ax,
            label=label,
            location=position,
            fraction=0.05,
            pad=0.02,
            aspect=30,
        )

    from mpl_toolkits.axes_grid1 import make_axes_locatable

    horizontal = position in ("top", "bottom")
    divider = make_axes_locatable(ax)
    cax = divider.append_axes(position, size="3.5%", pad=0.55 if horizontal else 0.12)
    bar = fig.colorbar(
        image,
        cax=cax,
        label=label,
        orientation="horizontal" if horizontal else "vertical",
    )
    axis = cax.xaxis if horizontal else cax.yaxis
    axis.set_ticks_position(position)
    axis.set_label_position(position)
    return bar


def _png_path(data, name, snapshot, png, mode):
    """Resolve a PNG path under the output directory, as in Bifrost Proto."""
    directory = data.folder / "plots"
    if png is True:
        return directory / f"{name}_{snapshot.number:04d}_{mode}.png"
    if not isinstance(png, (str, Path)):
        raise TypeError("png must be False, True or a .png filename")
    path = Path(png).expanduser()
    if path.suffix.lower() != ".png":
        raise ValueError("png must specify a .png filename")
    return (directory if path.parent == Path(".") else data.folder) / path
