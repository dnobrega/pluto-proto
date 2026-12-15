"""Stage X/Y scans in native Z slabs before reading individual movie frames."""

import errno
import shutil
from contextlib import contextmanager
from tempfile import TemporaryFile, gettempdir

import numpy as np

from ._progress import progress_items
from .mesh import AXES
from .plotting import _region
from .registry import canonical


def _scan_region(data, var, snap, axis, selectors, options):
    snapshot = data._snapshot(snap)
    spec = data._spec(canonical(var, snapshot.blocks), snapshot)
    centered = options.get("centered", True)
    selection = data._selection(
        "center" if centered else spec.location,
        tuple(selectors.get(k) for k in AXES),
        tuple(selectors.get("i" + k) for k in AXES),
        options.get("method", "nearest"),
        options.get("coord_units", "solar"),
    )
    units = options.get("units")
    if units is None:
        units = (
            "solar"
            if spec.unit is not None
            else data.config.storage_units.get(snapshot.format, "code")
        )
    return _region(selection, axis), units, centered


@contextmanager
def prepare_scan(data, var, snap, axis, frames, selectors, options, *, progress):
    """Return a frame reader using RAM for small scans and scratch space for large ones."""
    # Z cuts are already contiguous in PLUTO's X-fastest layout.
    if axis == 2 or len(frames) < 2:
        yield None
        return
    (horizontal, vertical), units, centered = _scan_region(
        data, var, snap, axis, selectors, options
    )
    width = horizontal.stop - horizontal.start
    height = vertical.stop - vertical.start
    count = len(frames)
    dtype = np.dtype("f4")
    bytes_per_plane = width * height * dtype.itemsize
    bytes_per_level = count * width * dtype.itemsize
    budget = data._memory // 8
    if bytes_per_level > budget:
        yield None
        return

    first, last = sorted((frames[0], frames[-1]))
    stride = abs(frames.step)
    block_height = max(1, budget // bytes_per_level)
    selectors = {
        "i" + AXES[axis]: slice(first, last + 1, stride),
        "i" + AXES[1 - axis]: horizontal,
    }

    def populate(write):
        levels = range(vertical.start, vertical.stop, block_height)
        with progress_items(
            levels,
            enabled=progress,
            total=len(levels),
            desc=f"Preparing {var} scan",
            unit="slab",
        ) as slabs:
            for start in slabs:
                stop = min(start + block_height, vertical.stop)
                values = data.get_var(
                    var,
                    snap,
                    **selectors,
                    iz=slice(start, stop),
                    units=units,
                    centered=centered,
                )
                # On disk each frame is a contiguous YX array, ready for Matplotlib.
                write(
                    start - vertical.start, np.moveaxis(values, axis, 0).swapaxes(1, 2)
                )

    size = count * bytes_per_plane
    if size <= budget:
        planes = np.empty((count, height, width), dtype=dtype)

        def write_memory(start, slab):
            planes[:, start : start + slab.shape[1], :] = slab

        populate(write_memory)
        yield lambda frame: planes[(frame - first) // stride]
        return

    if shutil.disk_usage(gettempdir()).free < size:
        yield None
        return

    with TemporaryFile() as scratch:

        def write_disk(start, slab):
            for i, frame in enumerate(np.ascontiguousarray(slab)):
                scratch.seek(i * bytes_per_plane + start * width * dtype.itemsize)
                scratch.write(frame)

        try:
            scratch.truncate(size)
            populate(write_disk)
            scratch.flush()
        except OSError as error:
            if error.errno not in {errno.ENOSPC, errno.EDQUOT}:
                raise
            scratch.close()
            yield None
            return

        def read_disk(frame):
            scratch.seek((frame - first) // stride * bytes_per_plane)
            return np.fromfile(scratch, dtype=dtype, count=height * width).reshape(
                height, width
            )

        yield read_disk
