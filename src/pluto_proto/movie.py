"""Encode time series or spatial scans without keeping previous frames."""

import shutil
import subprocess
from contextlib import nullcontext, suppress
from itertools import pairwise
from math import isfinite
from operator import index
from pathlib import Path
from tempfile import TemporaryFile

import numpy as np

from ._progress import movie_progress
from .mesh import AXES
from .plot_naming import (
    PLANES,
    coordinate_label,
    megametres,
    plane_label,
    publish,
    region_suffix,
)
from .plotting import (
    _selectors,
    check_options,
    default_cut,
    overlay,
    plot,
    read_plane,
    set_titles,
)
from .scan import prepare_scan
from .selection import physical_range


def _temporal_frames(data, snapshots):
    sequence = data.snaps if snapshots is None else snapshots
    try:
        sequence = tuple(index(snap) for snap in sequence)
    except TypeError:
        raise ValueError(
            "Temporal movies require an iterable of snapshot indices"
        ) from None
    if not sequence or any(b <= a for a, b in pairwise(sequence)):
        raise ValueError("Snapshot indices must be nonempty and strictly increasing")
    for snap in sequence:
        data._snapshot(snap)
    return sequence


def _scan_frames(data, var, snap, scan, every, options):
    if scan not in ("x", "y", "z"):
        raise ValueError("scan must be 'x', 'y' or 'z'")
    snapshot = data._snapshot(index(snap))
    name = data._canonical(var, snapshot)
    spec = data._spec(name, snapshot)
    coord_units = options.get("coord_units", "solar")
    grid = data.get_grid(
        location="center" if options.get("centered") else spec.location,
        units=coord_units,
    )
    axis = AXES.index(scan)
    if axis >= data.mesh.dimensions:
        raise ValueError(f"Cannot scan along inactive {scan} dimension")
    physical, indexed = options.pop(scan), options.pop("i" + scan)
    if physical is not None and indexed is not None:
        raise ValueError("Choose a physical or index range for scan positions")
    for selector in (physical, indexed):
        if selector is not None and not isinstance(selector, slice):
            raise ValueError("Scan axes accept a slice or None")
    positions = grid[axis]
    if physical is not None:
        if physical.step not in (None, 1):
            raise ValueError("Use every= to set the stride of a physical scan")
        start, stop = physical_range(positions, physical)
        selected = range(start, stop)
    else:
        selected = range(positions.size)[indexed or slice(None)]
    selected = selected[::every]
    if not selected:
        raise ValueError("Scan selects no positions")
    return selected, positions


def _destination(folder, name, output, output_dir):
    directory = folder / (
        "movies" if output_dir is None else Path(output_dir).expanduser()
    )
    if output is None:
        path = directory / name
    else:
        filename = Path(output).expanduser()
        base = (
            folder if output_dir is None and filename.parent != Path(".") else directory
        )
        path = base / filename
    if path.suffix.lower() != ".mp4":
        raise ValueError("Movie output must end in .mp4")
    return path


def _write_movie(
    fig,
    ax,
    image,
    first_contour,
    frames,
    path,
    *,
    ffmpeg,
    fps,
    crf,
    preset,
    dpi,
    progress,
    total,
    overwrite,
):
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    fig.set_dpi(dpi)
    canvas = FigureCanvasAgg(fig)
    titles = (ax._left_title, ax._right_title)
    moving = (image, *ax.spines.values(), *titles)
    for artist in moving:
        artist.set_animated(True)
    contour = first_contour
    if contour is not None:
        contour.set_animated(True)
    canvas.draw()
    background = canvas.copy_from_bbox(fig.bbox)
    width, height = canvas.get_width_height()
    with publish(path, overwrite) as scratch, TemporaryFile() as errors:
        command = [
            ffmpeg,
            "-nostdin",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgba",
            "-video_size",
            f"{width}x{height}",
            "-framerate",
            str(fps),
            "-i",
            "pipe:0",
            "-c:v",
            "libx264",
            "-preset",
            preset,
            "-crf",
            str(crf),
            "-pix_fmt",
            "yuv420p",
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            str(scratch),
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE, stderr=errors) as encoder:
            broken_pipe = None
            try:
                updates = (
                    frames
                    if progress is None
                    else progress(
                        frames,
                        total=total,
                        desc=f"Encoding {path.name}",
                        unit="frame",
                    )
                )
                for i, update in enumerate(updates):
                    if i:
                        if contour is not None:
                            contour.remove()
                        contour = update()
                        if contour is not None:
                            contour.set_animated(True)
                    canvas.restore_region(background)
                    ax.draw_artist(image)
                    if contour is not None:
                        ax.draw_artist(contour)
                    for artist in moving[1:]:
                        ax.draw_artist(artist)
                    encoder.stdin.write(canvas.buffer_rgba())
                encoder.stdin.close()
            except BrokenPipeError as error:
                broken_pipe = error
                with suppress(BrokenPipeError):
                    encoder.stdin.close()
            except BaseException:
                encoder.kill()
                raise
            if encoder.wait() or broken_pipe is not None:
                errors.seek(0)
                message = errors.read().decode(errors="replace").strip()
                raise RuntimeError(
                    f"FFmpeg failed to encode {path.name}: {message}"
                ) from broken_pipe


def movie(
    data,
    var,
    snapshots=None,
    *,
    x=None,
    y=None,
    z=None,
    ix=None,
    iy=None,
    iz=None,
    scan=None,
    every=1,
    los=None,
    bounds=None,
    fps=24,
    dpi=144,
    output=None,
    output_dir=None,
    overwrite=False,
    crf=18,
    preset="medium",
    progress=True,
    contours=None,
    **options,
):
    """Write an MP4 of a cut in time, a spatial scan or a LOS integral.

    ``snapshots`` is a sequence of snapshot numbers, by default all of them, or a
    single one with ``scan``. Cuts, ``los``, ``bounds`` and ``contours`` work as in
    ``plot()``, which also takes the remaining options, such as ``units`` or ``cmap``.

    ``scan="z"`` moves the cut along an axis, every ``every`` samples. The file goes
    to ``movies/`` with a descriptive name, unless ``output`` or ``output_dir`` are
    given. The color scale is that of the first frame. Return the path of the file.
    """
    import matplotlib.pyplot as plt

    check_options("movie", options, movie, plot)
    if scan is not None and los is not None:
        raise ValueError("scan and los cannot be combined")
    if los is not None and contours is not None:
        raise ValueError("Contours require a cut")
    if bounds is not None:
        bounds = tuple(map(float, bounds))
    if not isfinite(fps) or fps <= 0 or index(dpi) <= 0 or not 0 <= index(crf) <= 51:
        raise ValueError("Expected positive fps and dpi and a crf between 0 and 51")
    every = index(every)
    if every < 1 or (scan is None and every != 1):
        raise ValueError("every must be a positive scan stride")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("FFmpeg with libx264 is required to create MP4 movies")
    coord_units = options.get("coord_units", "solar")
    if scan is None:
        (x, y, z), (ix, iy, iz) = default_cut(
            data, (x, y, z), (ix, iy, iz), los, coord_units
        )
    selectors = {"x": x, "y": y, "z": z, "ix": ix, "iy": iy, "iz": iz}
    scale = megametres(data, coord_units)
    read_options = {
        key: options[key]
        for key in ("method", "units", "coord_units", "centered", "engine")
        if key in options
    }
    read_options.update(los=los, bounds=bounds)
    if scan is None:
        sequence = _temporal_frames(data, snapshots)
        axis, physical, indexed = _selectors(x, y, z, ix, iy, iz, los)
        initial = sequence[0]
        steps = np.diff(sequence)
        label = f"{sequence[0]:04d}_{sequence[-1]:04d}"
        if np.all(steps == steps[:1]):
            # A single frame has no cadence; Bifrost Proto writes 0001.
            label += f"_{steps[0] if steps.size else 1:04d}"
        mode = plane_label(
            axis, los, bounds, physical, indexed, scale, axis < data.mesh.dimensions
        )

        def select(frame):
            return frame, selectors

    else:
        initial = index(snapshots)
        sequence, scan_positions = _scan_frames(
            data, var, initial, scan, every, selectors | options
        )
        selectors.pop(scan)
        selectors.pop("i" + scan)
        axis = AXES.index(scan)
        label = f"{initial:04d}"
        first, last = (
            coordinate_label(scan_positions[i] * scale)
            for i in (sequence[0], sequence[-1])
        )
        region = region_suffix(axis, (x, y, z), (ix, iy, iz), scale)
        mode = f"{PLANES[axis]}_scan-{scan}={first}-{last}_every={every:04d}{region}"

        def select(frame):
            return initial, {**selectors, "i" + scan: frame}

    snapshot = data._snapshot(initial)
    name = data._canonical(var, snapshot)
    data._spec(name, snapshot)
    path = _destination(data.folder, f"{var}_{label}_{mode}.mp4", output, output_dir)
    if path.exists() and not overwrite:
        raise FileExistsError(path)
    with (
        movie_progress(progress) as track,
        (
            nullcontext()
            if scan is None
            else prepare_scan(
                data,
                var,
                initial,
                axis,
                sequence,
                selectors,
                read_options,
                progress=track,
            )
        ) as read_frame,
    ):
        first_frame = sequence[0]
        first_snap, first_selectors = select(first_frame)
        fig, ax, image = data.plot(
            var,
            first_snap,
            **first_selectors,
            **options,
            los=los,
            bounds=bounds,
            contours=contours,
            _preloaded=None if read_frame is None else read_frame(first_frame).T,
        )
        try:

            def updates():
                for frame in sequence:
                    snap, positions = select(frame)

                    def update(frame=frame, snap=snap, positions=positions):
                        plane = read_plane(
                            data,
                            var,
                            snap,
                            **positions,
                            **read_options,
                            _preloaded=(
                                None if read_frame is None else read_frame(frame).T
                            ),
                        )
                        image.set_data(plane.values.T)
                        if options.get("title", True):
                            set_titles(ax, data, plane, coord_units)
                        if contours is not None:
                            return overlay(
                                ax,
                                data,
                                contours,
                                snap,
                                var,
                                **positions,
                                **read_options,
                            )
                        return None

                    yield update

            _write_movie(
                fig,
                ax,
                image,
                getattr(ax, "_pluto_contours", None),
                updates(),
                path,
                ffmpeg=ffmpeg,
                fps=fps,
                crf=crf,
                preset=preset,
                dpi=dpi,
                progress=track,
                total=len(sequence),
                overwrite=overwrite,
            )
        finally:
            plt.close(fig)
    return path
