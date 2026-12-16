"""Orthogonal sampling and memory-bounded rectangular tiles."""

from dataclasses import dataclass
from functools import cached_property
from math import prod
from operator import index

import numpy as np


def copy_scaled(source, destination, factor):
    if factor == 1.0:
        np.copyto(destination, source, casting="same_kind")
    else:
        np.multiply(source, np.float64(factor), out=destination)


def _basic(indices):
    if not indices.size:
        return slice(0, 0)
    if indices.size == 1:
        return slice(int(indices[0]), int(indices[0]) + 1)
    delta = np.diff(indices)
    step = int(delta[0])
    if step == 0 or np.any(delta != step):
        return None
    stop = int(indices[-1]) + step
    return slice(int(indices[0]), None if step < 0 and stop < 0 else stop, step)


def _indices(selector, count):
    if selector is None or isinstance(selector, slice):
        return np.arange(count, dtype=np.intp)[selector or slice(None)], False
    values = np.asarray(selector)
    if values.ndim > 1 or (values.size and not np.issubdtype(values.dtype, np.integer)):
        raise TypeError(
            "Index selectors must be integers, slices or one-dimensional integer lists"
        )
    if values.size and (
        np.any(values >= count)
        or (np.issubdtype(values.dtype, np.signedinteger) and np.any(values < -count))
    ):
        raise IndexError("index outside the selected field's mesh")
    values = np.atleast_1d(values).astype(np.intp, copy=False)
    values = np.where(values < 0, values + count, values)
    return values, np.asarray(selector).ndim == 0


def physical_range(positions, section):
    """Return the index range of the samples in a closed interval, as in Bifrost."""
    low = positions[0] if section.start is None else section.start
    high = positions[-1] if section.stop is None else section.stop
    if np.isnan(low) or np.isnan(high):
        raise ValueError(f"Physical slice {section!r} has a NaN limit")
    if high < low:
        low, high = high, low
    start = int(np.searchsorted(positions, low, side="left"))
    stop = int(np.searchsorted(positions, high, side="right"))
    if start >= stop:
        raise ValueError(
            f"Physical slice {section!r} selects no grid points within "
            f"[{positions[0]:g}, {positions[-1]:g}]"
        )
    return start, stop


def uniform_axes(uniform, uniform_z=False):
    """Return which axes to resample, from True, "xz" or ("x", "z")."""
    if uniform is True or uniform is False or uniform is None:
        names = "xyz" if uniform else ""
    else:
        names = tuple(uniform)
    if any(name not in ("x", "y", "z") for name in names):
        raise ValueError("uniform must be a boolean or name axes, such as 'z' or 'xz'")
    return "x" in names, "y" in names, "z" in names or bool(uniform_z)


@dataclass(frozen=True)
class Samples:
    lower: np.ndarray
    scalar: bool
    upper: np.ndarray | None = None
    weight: np.ndarray | None = None

    @classmethod
    def build(cls, physical, indexed, positions, edges, method, to_code, from_code):
        if physical is not None and indexed is not None:
            raise ValueError(
                "Specify either physical coordinates or indices for each axis"
            )
        if physical is None:
            return cls(*_indices(indexed, positions.size))
        if isinstance(physical, slice):
            # Compare in the units used by get_x() to avoid a round trip at the limits.
            displayed = positions if from_code == 1.0 else positions * from_code
            start, stop = physical_range(displayed, physical)
            step = 1 if physical.step is None else index(physical.step)
            if step < 1:
                raise ValueError(
                    "A physical slice step must be a positive index stride"
                )
            return cls(np.arange(start, stop, step, dtype=np.intp), False)

        edge_error = (
            8.0 * np.finfo(np.float64).eps * max(abs(edges[0]), abs(edges[-1]), 1.0)
        )
        coords = np.asarray(physical, dtype=np.float64) * to_code
        scalar = coords.ndim == 0
        coords = np.atleast_1d(coords)
        if coords.ndim != 1 or not np.all(np.isfinite(coords)):
            raise ValueError(
                "Physical selectors must be finite scalars or one-dimensional arrays"
            )
        if np.any(coords < edges[0] - edge_error) or np.any(
            coords > edges[-1] + edge_error
        ):
            raise ValueError(
                f"Physical coordinate {physical!r} outside the grid edges "
                f"[{edges[0] / to_code:g}, {edges[-1] / to_code:g}]"
            )
        right = np.searchsorted(positions, coords).clip(0, positions.size - 1)
        left = (right - 1).clip(0)
        left = np.where(coords >= positions[-1], positions.size - 1, left)
        if method == "nearest":
            best = np.where(
                coords - positions[left] <= positions[right] - coords, left, right
            )
            return cls(best, scalar)
        width = positions[right] - positions[left]
        weight = np.divide(
            coords - positions[left], width, out=np.zeros_like(coords), where=width != 0
        )
        weight = weight.clip(0.0, 1.0)
        left = np.where(weight == 1.0, right, left)
        right = np.where(weight == 0.0, left, right)
        if np.array_equal(left, right):
            return cls(left, scalar)
        return cls(left, scalar, right, weight)

    def uniform(self, positions):
        """Interpolate to as many evenly spaced samples between the same end points.

        Return the new samples and their coordinates. An axis that is already
        uniform keeps its native samples.
        """
        if self.upper is not None or self.lower.size < 2:
            if self.upper is not None and not self.scalar:
                raise ValueError("uniform requires a slice or a complete axis")
            return self, positions[self.lower]
        old = positions[self.lower]
        new = np.linspace(old[0], old[-1], old.size)
        spacing = np.diff(old)
        sign = 1.0 if old[-1] > old[0] else -1.0
        if not np.all(sign * spacing > 0.0):
            raise ValueError("uniform requires monotonic samples")
        tolerance = 1e-3 * abs(new[1] - new[0])
        if np.allclose(old, new, rtol=0.0, atol=tolerance):
            return self, new
        right = np.searchsorted(sign * old, sign * new, side="right")
        right = right.clip(1, old.size - 1)
        left = right - 1
        weight = ((new - old[left]) / (old[right] - old[left])).clip(0.0, 1.0)
        left = np.where(weight == 1.0, right, left)
        right = np.where(weight == 0.0, left, right)
        return Samples(self.lower[left], False, self.lower[right], weight), new

    def view_key(self):
        return None if self.upper is not None else _basic(self.lower)

    def bounds(self, chunk):
        """Return the slice with the needed cells, skipping regular gaps between them."""
        cells = self.lower[chunk]
        if self.upper is not None:
            cells = np.concatenate((cells, self.upper[chunk]))
        start = int(cells.min())
        # Distant neighbours would otherwise require every cell between them.
        step = int(np.gcd.reduce(cells - start)) or 1
        return slice(start, int(cells.max()) + 1, step)

    def apply(self, array, axis, box, chunk):
        """Interpolate an array evaluated on ``box``, as returned by ``bounds``."""
        left = (self.lower[chunk] - box.start) // (box.step or 1)
        key = _basic(left)
        if key is not None:
            roi = [slice(None)] * 3
            roi[axis] = key
            cropped = array[tuple(roi)]
        else:
            cropped = np.take(array, left, axis=axis)
        if self.upper is None:
            return cropped
        right = (self.upper[chunk] - box.start) // (box.step or 1)
        if np.array_equal(left, right):
            return cropped
        weight_shape = [1, 1, 1]
        weight_shape[axis] = left.size
        weights = self.weight[chunk].reshape(weight_shape)
        right_values = np.take(array, right, axis=axis)
        with np.errstate(invalid="ignore"):
            result = cropped * (1.0 - weights) + right_values * weights
        # An exact sample should retain its value even if a neighbour is NaN.
        return np.where(
            left.reshape(weight_shape) == right.reshape(weight_shape), cropped, result
        )


def box_shape(box):
    return tuple(len(range(part.start, part.stop, part.step or 1)) for part in box)


def tiles(shape, max_cells):
    """Keep X contiguous, then fill Y and Z within the working set."""
    nx, ny, nz = shape
    if not prod(shape):
        return
    tx = min(nx, max_cells)
    ty = min(ny, max(1, max_cells // tx))
    tz = min(nz, max(1, max_cells // (tx * ty)))
    for z in range(0, nz, tz):
        for y in range(0, ny, ty):
            for x in range(0, nx, tx):
                yield (
                    slice(x, min(x + tx, nx)),
                    slice(y, min(y + ty, ny)),
                    slice(z, min(z + tz, nz)),
                )


@dataclass(frozen=True)
class Selection:
    axes: tuple[Samples, Samples, Samples]

    @property
    def full_shape(self):
        return tuple(samples.lower.size for samples in self.axes)

    @property
    def squeeze(self):
        return tuple(i for i, samples in enumerate(self.axes) if samples.scalar)

    @property
    def shape(self):
        return tuple(n for i, n in enumerate(self.full_shape) if i not in self.squeeze)

    @cached_property
    def view_key(self):
        keys = tuple(samples.view_key() for samples in self.axes)
        return keys if all(key is not None for key in keys) else None

    @property
    def _strided(self):
        """Evenly spaced increasing samples can be evaluated without their neighbours."""
        return self.view_key is not None and all(
            (key.step or 1) > 0 for key in self.view_key
        )

    def chunks(self, max_cells):
        """Yield output tiles with the mesh box to evaluate, which can carry a stride."""
        for tile in tiles(self.full_shape, max_cells):
            if self._strided:
                yield (
                    tile,
                    tuple(
                        slice(
                            key.start + part.start * step,
                            key.start + (part.stop - 1) * step + 1,
                            step,
                        )
                        for key, part in zip(self.view_key, tile)
                        for step in (key.step or 1,)
                    ),
                )
            else:
                yield from self._fit(tile, max_cells)

    def _fit(self, tile, max_cells):
        bounds = tuple(axis.bounds(chunk) for axis, chunk in zip(self.axes, tile))
        if prod(box_shape(bounds)) <= max_cells or prod(box_shape(tile)) == 1:
            yield tile, bounds
            return
        axis = max(
            (i for i in range(3) if tile[i].stop - tile[i].start > 1),
            key=lambda i: bounds[i].stop - bounds[i].start,
        )
        start, stop = tile[axis].start, tile[axis].stop
        middle = (start + stop) // 2
        for chunk in (slice(start, middle), slice(middle, stop)):
            yield from self._fit(tile[:axis] + (chunk,) + tile[axis + 1 :], max_cells)

    def sample(self, values, tile, bounds):
        if self._strided:
            return values
        for axis, (samples, chunk, full) in enumerate(zip(self.axes, tile, bounds)):
            values = samples.apply(values, axis, full, chunk)
        return values
