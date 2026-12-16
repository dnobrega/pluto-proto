"""Quantities that a user registers on one PlutoData instance."""

import numpy as np

from .mesh import AXES, location_axis
from .operators import derivative, normal_vector
from .selection import box_shape


class Fields:
    """Inputs of a registered recipe, read on the tile being evaluated.

    ``f("b_x")`` returns any registered or stored quantity at cell centers,
    ``f.derivative("b_x", "z")`` its derivative on the native mesh and
    ``f.coordinate("z")`` the matching coordinate, shaped to broadcast. They all
    use the unit system chosen at registration.
    """

    def __init__(self, ctx, box, units):
        self._ctx, self._box, self._units = ctx, box, units
        self.config = ctx.config

    def __call__(self, name):
        return self._read(name, self._box)

    def derivative(self, name, axis):
        i = AXES.index(axis)
        ctx = self._ctx
        if i >= ctx.data.mesh.dimensions:
            return np.zeros(box_shape(self._box))
        stencil = ctx.data._stencils[i]
        result = derivative(lambda box: self._read(name, box), self._box, i, stencil)
        return result / self.config.units.convert("length", "code", self._units)

    def coordinate(self, axis):
        i = AXES.index(axis)
        values = self._ctx.data.mesh.centers[i][self._box[i]]
        scale = self.config.units.convert("length", "code", self._units)
        return normal_vector(values * scale, i)

    def _read(self, name, box):
        ctx, data = self._ctx, self._ctx.data
        field = data._canonical(name, ctx.snapshot)
        spec = data._spec(field, ctx.snapshot)
        normal = location_axis(spec.location)
        raw = ctx.raw(spec.raw)
        if spec.unit is None and raw is not None:
            if ctx.storage != self._units:
                raise ValueError(
                    f"The units of {name!r} are unknown; give it a unit_type with "
                    "register_variable"
                )
            return np.asarray(ctx.maps.field(raw)[box], dtype=np.float64)
        if normal is not None:
            values = ctx.center_faces(normal, box)
        elif raw is None and data._is_response(field):
            values = data._local_response(field, ctx, box)
        else:
            values = ctx.value(field, box)
        scale = self.config.units.convert(spec.unit, "code", self._units)
        return np.multiply(values, scale, dtype=np.float64)


def evaluate(ctx, name, spec, box):
    """Run a registered recipe and return its tile in code units."""
    if name in ctx.running:
        raise ValueError(f"The recipe of {name!r} depends on {name!r} itself")
    ctx.running.add(name)
    try:
        result = spec.getter(Fields(ctx, box, spec.units))
    finally:
        ctx.running.discard(name)
    result = np.asarray(result, dtype=np.float64)
    try:
        result = np.broadcast_to(result, box_shape(box))
    except ValueError:
        raise ValueError(
            f"The recipe of {name!r} returned shape {result.shape}, expected "
            f"{box_shape(box)}; use elementwise operations and f.derivative()"
        ) from None
    if spec.units == "code":
        return result
    return result * ctx.config.units.convert(spec.unit, spec.units, "code")
