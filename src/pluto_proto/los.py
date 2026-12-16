"""Native-grid LOS integration and optically thin instrument synthesis."""

import json
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

import numpy as np

from .diagnostics import Evaluation
from .mesh import AXES
from .selection import box_shape, tiles
from .units import integration_factor


@dataclass(frozen=True)
class Response:
    logne: np.ndarray
    logt: np.ndarray
    table: np.ndarray
    fill: float
    metadata: dict


def response(data, name):
    if not data._is_response(name):
        raise ValueError(f"Unknown response {name!r}")
    if name not in data._responses:
        root = (
            Path(data.config.response_dir)
            if data.config.response_dir is not None
            else files(__package__) / "resources" / "instrument_responses"
        )
        folder = root / name
        arrays = []
        for item in ("logne", "logt", "table"):
            with (folder / f"{item}.npy").open("rb") as source:
                arrays.append(
                    np.asarray(np.load(source, allow_pickle=False), dtype=np.float64)
                )
        logne, logt, table = arrays
        for axis in (logne, logt):
            if (
                axis.ndim != 1
                or axis.size < 2
                or not np.all(np.isfinite(axis))
                or not np.all(np.diff(axis) > 0.0)
            ):
                raise ValueError(
                    f"{folder}: response axes must be finite and strictly increasing"
                )
        if table.shape != (logne.size, logt.size) or not np.all(np.isfinite(table)):
            raise ValueError(
                f"{folder}: expected a finite response table indexed by (logne, logt)"
            )
        meta = folder / "metadata.json"
        metadata = (
            json.loads(meta.read_text(encoding="utf-8")) if meta.is_file() else {}
        )
        fill = float(metadata.get("fill_value", 0.0))
        if not np.isfinite(fill):
            raise ValueError(f"{folder}: response fill_value must be finite")
        metadata["interpolation"] = "bilinear on the stored log10(ne) and log10(T) axes"
        data._responses[name] = Response(logne, logt, table, fill, metadata)
    return data._responses[name]


def _interpolation(logne, logt, temperature, ne, nh, minimum):
    valid = (
        np.isfinite(temperature)
        & np.isfinite(ne)
        & np.isfinite(nh)
        & (temperature > 0.0)
        & (temperature >= minimum)
        & (ne > 0.0)
        & (nh > 0.0)
    )
    le, lt = np.full(temperature.shape, logne[0]), np.full(temperature.shape, logt[0])
    np.log10(ne, dtype=np.float64, out=le, where=valid)
    np.log10(temperature, dtype=np.float64, out=lt, where=valid)
    outside = (lt < logt[0]) | (lt > logt[-1]) | (le < logne[0]) | (le > logne[-1])
    np.clip(le, logne[0], logne[-1], out=le)
    np.clip(lt, logt[0], logt[-1], out=lt)
    e = np.minimum(np.searchsorted(logne, le, side="right") - 1, logne.size - 2)
    t = np.minimum(np.searchsorted(logt, lt, side="right") - 1, logt.size - 2)
    f = (le - logne[e]) / (logne[e + 1] - logne[e])
    g = (lt - logt[t]) / (logt[t + 1] - logt[t])
    measure = np.zeros(temperature.shape, dtype=np.float64)
    np.multiply(ne, nh, dtype=np.float64, out=measure, where=valid)
    return e, t, f, g, outside & valid, measure


def _emission(table, fill, interpolation):
    e, t, f, g, outside, measure = interpolation
    low = (1.0 - g) * table[e, t] + g * table[e, t + 1]
    high = (1.0 - g) * table[e + 1, t] + g * table[e + 1, t + 1]
    np.multiply(low, 1.0 - f, out=low)
    low += f * high
    low[outside] = fill
    low *= measure
    return low


def emissivity(data, name, ctx, box):
    table = response(data, name)
    z = box[2]
    first = data._response_z_start
    masked = None
    if z.start < first:
        step = z.step or 1
        skip = (first - z.start + step - 1) // step
        masked = np.zeros(box_shape(box), dtype=np.float64, order="F")
        if skip >= masked.shape[2]:
            return masked
        box = (*box[:2], slice(z.start + skip * step, z.stop, z.step))
    interpolation = _interpolation(
        table.logne,
        table.logt,
        ctx.value("tg", box),
        ctx.value("ne", box),
        ctx.value("nh", box),
        data.config.response_temperature_min or 0.0,
    )
    values = _emission(table.table, table.fill, interpolation)
    if masked is None:
        return values
    masked[:, :, skip:] = values
    return masked


def _same_grid(left, right):
    return np.array_equal(left.logne, right.logne) and np.array_equal(
        left.logt, right.logt
    )


def _response_groups(entries):
    groups = []
    for idx, table in entries:
        for group in groups:
            if _same_grid(group[0][1], table):
                group.append((idx, table))
                break
        else:
            groups.append([(idx, table)])
    return groups


def _bounds(data, axis, interval, coord_units):
    edges = data.mesh.faces[axis]
    if interval is None:
        return data.mesh.widths[axis]
    low, high = map(float, interval)
    if not np.isfinite(low) or not np.isfinite(high) or low >= high:
        raise ValueError("LOS bounds must be finite and increasing")
    factor = data.config.units.convert("length", coord_units, "code")
    return np.maximum(
        0.0, np.minimum(edges[1:], high * factor) - np.maximum(edges[:-1], low * factor)
    )


def integrate_los(
    data,
    var,
    snap=None,
    *,
    los="z",
    bounds=None,
    coord_units="solar",
    units="solar",
    dtype="float64",
    centered=False,
    engine="auto",
    region=None,
):
    """Integrate one or several variables along an axis, with the native cell widths.

    ``var`` is a name, which returns a map, or a list of names, which returns a
    mapping of maps. ``bounds`` limits the path and ``region`` crops the map with two
    index slices.

    With ``units="solar"`` the path length is in cm, so ``b_z`` gives G cm and
    ``u_z`` gives km s^-1 cm. ``get_units(var, integrated=True)`` has the label.
    """
    if los not in ("x", "y", "z"):
        raise ValueError("los must be 'x', 'y' or 'z'")
    axis = AXES.index(los)
    if axis >= data.mesh.dimensions:
        raise ValueError(f"LOS along inactive {los.upper()} dimension is undefined")
    if engine not in ("auto", "numpy", "numba"):
        raise ValueError("engine must be 'auto', 'numpy' or 'numba'")
    units = units.lower()
    out_dtype = np.dtype(dtype)
    if out_dtype not in (np.dtype("f4"), np.dtype("f8")):
        raise ValueError("dtype must be float32 or float64")

    snapshot = data._snapshot(snap)
    ctx = Evaluation(data, snapshot)
    single = isinstance(var, str)
    variables = [var] if single else list(var)
    if not variables or len(variables) != len(set(variables)):
        raise ValueError("Provide one or more distinct variables")
    axes = tuple(i for i in range(3) if i != axis)
    transverse = (slice(None),) * 2 if region is None else tuple(region)
    if len(transverse) != 2 or any(not isinstance(part, slice) for part in transverse):
        raise ValueError("region must contain two transverse index slices")
    starts = [0, 0, 0]
    shape = list(data.shape)
    for i, part in zip(axes, transverse):
        start, stop, step = part.indices(shape[i])
        if step != 1 or stop <= start:
            raise ValueError("region slices must be contiguous and nonempty")
        starts[i], shape[i] = start, stop - start
    plane = tuple(shape[i] for i in axes)
    widths = _bounds(data, axis, bounds, coord_units)
    active = np.flatnonzero(widths > 0.0)
    ordinary, instruments = [], []
    for i, requested in enumerate(variables):
        name = data._canonical(requested, snapshot)
        spec = data._spec(name, snapshot)
        face = spec.location.endswith("face")
        if face and not centered:
            raise ValueError(f"Use centered=True to integrate the face field {name!r}")
        if spec.unit == "emissivity":
            data.config.units.convert(
                "emissivity", "cgs", units
            )  # Validate the unit system.
            instruments.append((i, response(data, name)))
        else:
            raw = None if face else ctx.raw(spec.raw)
            source = ctx.storage if raw is not None else "code"
            factor = data.config.units.convert(spec.unit, source, units)
            factor *= integration_factor(spec.unit, units)
            ordinary.append((i, name, raw, spec.location, factor))

    # Separate maps stay contiguous and do not keep the other channels in memory.
    accum = [np.zeros(plane, dtype=np.float64, order="F") for _ in variables]
    if active.size:
        starts[axis] = int(active[0])
        shape[axis] = int(active[-1]) + 1 - starts[axis]
        groups = _response_groups(instruments)
        response_z_start = data._response_z_start if groups else 0
        parallel = _parallel_integrator(engine, int(np.prod(shape))) if groups else None
        # Share thermodynamics and interpolation geometry among response channels.
        packed = [
            (
                tuple(i for i, _ in group),
                group[0][1],
                np.stack([r.table for _, r in group]),
                np.array([r.fill for _, r in group]),
                (
                    np.zeros((len(group), *plane), dtype=np.float64, order="F")
                    if parallel is not None
                    else None
                ),
            )
            for group in groups
        ]
        budget = max(1, data._memory // 256)
        weighted = (
            widths
            * data.config.units.convert(
                "length", "code", "cgs" if units == "solar" else units
            )
            if ordinary
            else None
        )
        cm = (
            widths * data.config.units.convert("length", "code", "cgs")
            if groups
            else None
        )
        equation = ("ijk,i->jk", "ijk,j->ik", "ijk,k->ij")[axis]
        for tile in tiles(shape, budget):
            ctx.start_tile()
            box = tuple(
                slice(part.start + start, part.stop + start)
                for part, start in zip(tile, starts)
            )
            image = tuple(tile[i] for i in axes)
            for i, name, raw, location, factor in ordinary:
                if raw is not None:
                    local = ctx.maps.field(raw)[box]
                else:
                    local = ctx.centered(name, location, box)
                accum[i][image] += factor * np.einsum(
                    equation, local, weighted[box[axis]], dtype=np.float64
                )
            if not groups or box[2].stop <= response_z_start:
                continue
            if box[2].start < response_z_start:
                if axis != 2:
                    # In X/Y projections Z is the second axis of the image.
                    offset = response_z_start - box[2].start
                    image = (image[0], slice(image[1].start + offset, image[1].stop))
                box = (*box[:2], slice(response_z_start, box[2].stop))
            temperature, ne, nh = (ctx.value(q, box) for q in ("tg", "ne", "nh"))
            minimum = data.config.response_temperature_min or 0.0
            for ids, grid, tables, fills, group_values in packed:
                if parallel is None:
                    interpolation = _interpolation(
                        grid.logne, grid.logt, temperature, ne, nh, minimum
                    )
                    for j, i in enumerate(ids):
                        local = _emission(tables[j], fills[j], interpolation)
                        accum[i][image] += np.einsum(
                            equation, local, cm[box[axis]], dtype=np.float64
                        )
                else:
                    # Numba needs native byte order, even for stored thermodynamic fields.
                    cols = (
                        np.moveaxis(np.asarray(values, dtype=np.float64), axis, -1)
                        for values in (temperature, ne, nh)
                    )
                    parallel(
                        *cols,
                        cm[box[axis]],
                        grid.logne,
                        grid.logt,
                        tables,
                        fills,
                        minimum,
                        group_values[(slice(None),) + image],
                    )
        for ids, _, _, _, group_values in packed:
            if group_values is not None:
                for j, i in enumerate(ids):
                    np.copyto(accum[i], group_values[j])
    result = {
        name: accum[i].astype(out_dtype, copy=False) for i, name in enumerate(variables)
    }
    return result[variables[0]] if single else result


def _parallel_integrator(engine, ncells):
    if engine == "numpy" or (engine == "auto" and ncells < 262_144):
        return None
    try:
        from ._los_kernel import integrate
    except ImportError:
        if engine == "numba":
            raise ImportError(
                "engine='numba' requires a working Numba installation"
            ) from None
        return None
    return integrate
