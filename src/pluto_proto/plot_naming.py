"""File names and publication shared by figures and movies.

Names follow Bifrost Proto: ``tg_0007_XY_z=2.00_x=1.00-5.00.png``.
"""

import shutil
from contextlib import contextmanager
from math import isfinite
from pathlib import Path
from uuid import uuid4

from .mesh import AXES

PLANES = ("YZ", "XZ", "XY")


def coordinate_label(value):
    """Format a coordinate in Mm to two decimals, without a negative zero."""
    value = float(value)
    if not isfinite(value):
        raise ValueError("Filename coordinates must be finite")
    return f"{0.0 if round(value, 2) == 0 else value:.2f}"


def megametres(data, coord_units):
    """Return the factor that converts selector coordinates to the Mm of file names."""
    if coord_units.lower() == "solar":
        return 1.0
    try:
        return data.config.units.convert("length", coord_units, "solar")
    except ValueError:
        if coord_units.lower() != "code":
            raise
        return 1.0  # A run without a length scale only has code coordinates.


def region_suffix(axis, physical, indexed, scale=1.0):
    """Describe the selected slices, leaving out ``axis`` and complete axes."""
    fragments = []
    for i, direction in enumerate(AXES):
        if i == axis:
            continue
        for key, section, label in (
            (direction, physical[i], lambda value: coordinate_label(value * scale)),
            ("i" + direction, indexed[i], str),
        ):
            if not isinstance(section, slice) or (
                section.start is None and section.stop is None
            ):
                continue
            start = "min" if section.start is None else label(section.start)
            stop = "max" if section.stop is None else label(section.stop)
            fragments.append(f"_{key}={start}-{stop}")
    return "".join(fragments)


def plane_label(axis, los, bounds, physical, indexed, scale=1.0, active=True):
    """Describe a cut or LOS projection, such as ``XY_z=2.00`` or ``YZ_los=x``.

    The only plane of a 2D run has no position, because its axis is not ``active``.
    """
    physical, indexed = list(physical), list(indexed)
    if los is not None:
        if bounds is not None:
            physical[axis] = slice(*bounds)
        return f"{PLANES[axis]}_los={los}" + region_suffix(
            None, physical, indexed, scale
        )
    if not active:
        return PLANES[axis] + region_suffix(axis, physical, indexed, scale)
    if physical[axis] is not None:
        mode = f"{AXES[axis]}={coordinate_label(physical[axis] * scale)}"
    else:
        mode = f"i{AXES[axis]}={indexed[axis]}"
    return f"{PLANES[axis]}_{mode}" + region_suffix(axis, physical, indexed, scale)


@contextmanager
def publish(path, overwrite):
    """Yield a temporary sibling of ``path`` and publish it once it is complete.

    Without ``overwrite`` an existing file is never replaced. Hard links do this
    atomically. File systems without them (exFAT, SMB, some parallel ones) get an
    exclusive copy. If publication fails, the complete temporary file is kept.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(path)
    scratch = path.with_name(f".pluto-{uuid4().hex}{path.suffix}")
    try:
        yield scratch
    except BaseException:
        scratch.unlink(missing_ok=True)
        raise
    try:
        if overwrite:
            scratch.replace(path)
            return
        try:
            path.hardlink_to(scratch)
        except FileExistsError:
            raise
        except OSError:
            _copy_exclusive(scratch, path)
    except BaseException as error:
        error.add_note(f"The complete file was kept as {scratch}")
        raise
    scratch.unlink(missing_ok=True)


def _copy_exclusive(source, destination):
    with source.open("rb") as complete, destination.open("xb") as output:
        try:
            shutil.copyfileobj(complete, output, length=2**20)
        except BaseException:
            Path(destination).unlink(missing_ok=True)
            raise
