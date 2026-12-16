"""Encode time series or spatial scans without keeping previous frames."""

import os
import shutil
import subprocess
from contextlib import nullcontext, suppress
from functools import partial
from itertools import pairwise
from math import isfinite
from operator import index
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile

import numpy as np

from ._progress import movie_progress
from .mesh import AXES
from .plotting import _selectors, overlay, plane_suffix, read_plane, set_titles
from .registry import canonical
from .scan import prepare_scan
from .units import unit_label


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
    name = canonical(var, snapshot.blocks)
    spec = data._spec(name, snapshot)
    coord_units = options.get("coord_units", "solar")
    grid = data.get_grid(
        location="center" if options.get("centered", True) else spec.location,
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
        start = (
            0 if physical.start is None else np.searchsorted(positions, physical.start)
        )
        stop = (
            positions.size
            if physical.stop is None
            else np.searchsorted(positions, physical.stop)
        )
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


def _movie_artist(ax, mesh, options):
    # Keep QuadMesh for explicit mesh-specific styling such as cell edges.
    if options.keys() - {
        "aspect",
        "bounds",
        "cbar",
        "cbar_position",
        "centered",
        "cmap",
        "coord_units",
        "engine",
        "figsize",
        "los_stream",
        "low_memory",
        "method",
        "minor_ticks",
        "norm",
        "title",
        "units",
        "vmax",
        "vmin",
    }:
        return mesh, mesh.set_array

    from matplotlib.image import PcolorImage

    coordinates = mesh.get_coordinates()
    x, y = coordinates[0, :, 0], coordinates[:, 0, 1]
    image = PcolorImage(
        ax,
        x,
        y,
        mesh.get_array().reshape(y.size - 1, x.size - 1),
        cmap=mesh.cmap,
        norm=mesh.norm,
        zorder=mesh.get_zorder(),
    )
    ax.add_image(image)
    mesh.remove()
    return image, partial(image.set_data, x, y)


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
    path.parent.mkdir(parents=True, exist_ok=True)
    with (
        TemporaryDirectory(prefix=".pluto-movie-", dir=path.parent) as directory,
        TemporaryFile() as errors,
    ):
        scratch = Path(directory) / path.name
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
        if overwrite:
            scratch.replace(path)
        else:
            os.link(scratch, path)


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
    """Stream a slice, spatial scan or LOS sequence to an H.264 MP4 file."""
    import matplotlib.pyplot as plt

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
    selectors = {"x": x, "y": y, "z": z, "ix": ix, "iy": iy, "iz": iz}
    coord_units = options.get("coord_units", "solar")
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
        if steps.size and np.all(steps == steps[0]):
            label += f"_{steps[0]:04d}"
        mode = plane_suffix(axis, los, bounds, physical, indexed)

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
        mode = f"scan-{scan}={scan_positions[sequence[0]]:.2f}-{scan_positions[sequence[-1]]:.2f}_every={every:04d}"

        def select(frame):
            return initial, {**selectors, "i" + scan: frame}

    plane_label = ("YZ", "XZ", "XY")[axis]
    snapshot = data._snapshot(initial)
    name = canonical(var, snapshot.blocks)
    data._spec(name, snapshot)
    path = _destination(
        data.folder, f"{name}_{label}_{plane_label}_{mode}.mp4", output, output_dir
    )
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
            image, set_frame = _movie_artist(ax, image, options)

            def updates():
                for frame in sequence:
                    snap, positions = select(frame)

                    def update(frame=frame, snap=snap, positions=positions):
                        if read_frame is None:
                            plane = read_plane(
                                data, var, snap, **positions, **read_options
                            )
                            set_frame(plane.values.T)
                            if options.get("title", True):
                                set_titles(ax, data, plane, coord_units)
                        else:
                            set_frame(read_frame(frame))
                            if options.get("title", True):
                                ax._left_title.set_text(
                                    f"{scan.upper()}={scan_positions[frame]:.2f} {unit_label('length', coord_units)}"
                                )
                        if contours is not None:
                            return overlay(
                                ax, data, contours, snap, **positions, **read_options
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
