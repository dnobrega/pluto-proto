"""Finite-volume CT and finite differences on Cartesian meshes."""

from itertools import pairwise

import numpy as np

from .selection import box_shape


def face_box(box, axis, high=False):
    part = box[axis]
    shift = int(high)
    return (
        box[:axis]
        + (slice(part.start + shift, part.stop + shift, part.step),)
        + box[axis + 1 :]
    )


def normal_vector(values, axis):
    shape = [1, 1, 1]
    shape[axis] = -1
    return values.reshape(shape)


def divergence_ct(maps, mesh, box):
    """Use stored face values so cancellation is limited by the native precision."""
    result = np.empty(box_shape(box), dtype=np.float64, order="F")
    work = np.empty_like(result) if mesh.dimensions > 1 else result
    for axis in range(mesh.dimensions):
        face = maps.field(f"bx{axis + 1}s")
        destination = result if axis == 0 else work
        np.subtract(
            face[face_box(box, axis, high=True)],
            face[box],
            dtype=np.float64,
            out=destination,
        )
        np.divide(
            destination,
            normal_vector(mesh.widths[axis][box[axis]], axis),
            out=destination,
        )
        if axis:
            np.add(result, destination, out=result)
    return result


def derivative_stencil(centers, period=None):
    """Three-point pointwise derivatives, with unilateral physical boundaries."""
    n = centers.size
    nodes = np.arange(n, dtype=np.intp)
    # Two Cartesian cell centers on a periodic axis are half a period apart.
    # Both stencil neighbours are the same sample and their weights cancel.
    if n == 1 or (n == 2 and period is not None):
        return nodes[:, None], np.zeros((1, 1), dtype=np.float64)
    if n == 2:
        indices = np.broadcast_to(np.array([0, 1]), (2, 2))
        weights = np.broadcast_to(
            np.array([-1.0, 1.0]) / (centers[1] - centers[0]), (2, 2)
        )
        return indices, weights
    if period is None:
        start = np.clip(nodes - 1, 0, n - 3)
        indices = start[:, None] + np.arange(3)
        distance = centers[indices] - centers[:, None]
    else:
        positions = nodes[:, None] + np.arange(-1, 2)
        cycles, indices = np.divmod(positions, n)
        distance = centers[indices] - centers[:, None] + cycles * period

    weights = np.empty_like(distance)
    for j in range(3):
        first, second = distance[:, (j + 1) % 3], distance[:, (j + 2) % 3]
        weights[:, j] = -(first + second) / (
            (distance[:, j] - first) * (distance[:, j] - second)
        )
    return indices, weights


def face_stencil(centers, period=None):
    """Difference between the two cells that share each face of an axis.

    The outer faces of a nonperiodic axis repeat the nearest interior difference.
    """
    n = centers.size
    if n == 1:
        return np.zeros((2, 2), dtype=np.intp), np.zeros(2)
    upper = np.arange(n + 1, dtype=np.intp)
    if period is None:
        upper = upper.clip(1, n - 1)
        distance = centers[upper] - centers[upper - 1]
    else:
        upper %= n
        distance = centers[upper] - centers[upper - 1]
        distance[upper == 0] += period
    return np.stack(((upper - 1) % n, upper), axis=1), 1.0 / distance


def _runs(source, step):
    """Group indices in evenly spaced runs, as (start, stop, slice) entries."""
    breaks = np.flatnonzero(np.diff(source) != step) + 1
    for start, stop in pairwise((0, *breaks.tolist(), source.size)):
        yield start, stop, slice(int(source[start]), int(source[stop - 1]) + 1, step)


def face_derivative(read, box, axis, stencil):
    """Differentiate cell values across the faces selected by ``box`` on ``axis``."""
    indices, weights = (part[box[axis]] for part in stencil)
    result = np.empty(box_shape(box), dtype=np.float64, order="F")
    step = box[axis].step or 1
    for column, update in ((1, np.copyto), (0, np.ndarray.__isub__)):
        for start, stop, part in _runs(indices[:, column], step):
            local = (slice(None),) * axis + (slice(start, stop),)
            update(result[local], read(box[:axis] + (part,) + box[axis + 1 :]))
    result *= normal_vector(weights, axis)
    return result


def derivative(read, box, axis, stencil):
    indices, weights = stencil
    result = np.zeros(box_shape(box), dtype=np.float64, order="F")
    if indices.shape[1] == 1:
        return result
    local_indices = indices[box[axis]]
    local_weights = weights[box[axis]]
    origin, step = box[axis].start, box[axis].step or 1
    low, high = int(local_indices.min()), int(local_indices.max()) + 1
    if step == 1 and high - low <= local_indices.shape[0] + 2:
        # Evaluate the box once with its neighbours, instead of once per column.
        padded = read(box[:axis] + (slice(low, high),) + box[axis + 1 :])

        def read(roi):
            part = slice(roi[axis].start - low, roi[axis].stop - low)
            return padded[(slice(None),) * axis + (part,)]

    center = read(box)
    for column in range(indices.shape[1]):
        source = local_indices[:, column]
        # A periodic stencil can cross the file seam. Group evenly spaced runs
        # instead of reading the entire axis for a small ROI at that boundary.
        for start, stop, part in _runs(source, step):
            if source[start] == origin + start * step:
                continue  # The sample itself: its difference from the center is zero.
            target = box[:axis] + (part,) + box[axis + 1 :]
            local = (slice(None),) * axis + (slice(start, stop),)
            values = np.subtract(read(target), center[local], dtype=np.float64)
            np.multiply(
                values,
                normal_vector(local_weights[start:stop, column], axis),
                out=values,
            )
            result[local] += values
    return result
