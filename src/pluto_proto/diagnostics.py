"""Evaluate one tile of a snapshot in PLUTO code units."""

from itertools import product

import numpy as np

from .custom import evaluate
from .io.binary import SnapshotMaps
from .memo import Memo
from .mesh import AXES, location_axis
from .mhd import MHD_RECIPES, VERTICAL_RECIPES, total_poynting
from .notices import IONIZED_TEMPERATURE
from .operators import derivative, divergence_ct, face_box, face_derivative
from .registry import ABSOLUTE_SOURCES, QUANTITIES, canonical
from .selection import box_shape
from .units import ATOMIC_MASS, BOLTZMANN


class Evaluation:
    def __init__(self, data, snapshot):
        self.data = data
        self.config = data.config
        self.snapshot = snapshot
        self.maps = SnapshotMaps(snapshot)
        self.storage = data.config.storage_units.get(snapshot.format, "code")
        self.running = set()  # Registered recipes being evaluated.
        # Without dd.cache(), intermediates only last for the current tile.
        self._memo = data._shared_memo or Memo(data._memory // 4)

    def start_tile(self):
        """Release the intermediates of the previous tile."""
        if self._memo is not self.data._shared_memo:
            self._memo.clear()

    def reuse(self, key, box, compute):
        """Compute an array once per box."""
        limits = tuple((part.start, part.stop, part.step or 1) for part in box)
        return self._memo.get((self.snapshot.number, key, limits), compute)

    def spec(self, name):
        """Return the session registration of a quantity, or the official one."""
        return self.data._registered.get(name) or QUANTITIES[name]

    def provided(self, name):
        """Whether a field is stored or has a recipe registered by the user."""
        spec = self.spec(name)
        return self.raw(spec.raw) is not None or spec.getter is not None

    def raw(self, candidates):
        for name in candidates:
            if name in self.snapshot.blocks:
                return name
        return None

    def source(self, name, box):
        """Return a quantity with the unit system of its values.

        Stored fields are returned as they are, without converting them.
        """
        raw = self.raw(self.spec(name).raw)
        if raw is not None:
            return self.maps.field(raw)[box], self.storage
        return self.value(name, box), "code"

    def value(self, name, box):
        """Evaluate a quantity in code units, at cell centers unless it is a face field."""
        spec = self.spec(name)
        raw = self.raw(spec.raw)
        if raw is not None:
            normal = location_axis(self.snapshot.blocks[raw].location)
            if normal is not None and not name.endswith("_face"):
                # The user registered a center quantity from a face field.
                return self.center_faces(normal, box)
            source = self.maps.field(raw)[box]
            scale = self.config.units.convert(spec.unit, self.storage, "code")
            return (
                source if scale == 1.0 else np.multiply(source, scale, dtype=np.float64)
            )
        return self.reuse(name, box, lambda: self._compute(name, spec, box))

    def centered(self, name, location, box):
        """Evaluate a quantity at cell centers, wherever it is located."""
        if location.endswith("face"):
            return self.center_faces(location_axis(location), box)
        return self.value(name, box)

    def native(self, name, location, box):
        """Evaluate a derived quantity where it is located on the mesh."""
        if not location.endswith("edge"):
            return self.value(name, box)
        values = self.edge_curl(AXES.index(name[-1]), box)
        return np.abs(values) if name in ABSOLUTE_SOURCES else values

    def _compute(self, name, spec, box):
        if spec.getter is not None:
            return evaluate(self, name, spec, box)
        if spec.stored_only:
            raise KeyError(
                f"{name!r} requires an explicitly exported field in snapshot {self.snapshot.number}"
            )
        if name in ABSOLUTE_SOURCES:
            return np.abs(self.value(canonical(ABSOLUTE_SOURCES[name]), box))
        if name in MHD_RECIPES:
            if name in VERTICAL_RECIPES:
                self.data._notify_vertical(f"{name!r}")
            return MHD_RECIPES[name][2](self, box)
        if name == "tg":
            return self.temperature(box)
        if name in ("ne", "nh"):
            return self.number_density(name, box)
        if name in ("modu", "modb"):
            return self.magnitude(name[-1], box)
        if name in ("e", "cs", "va", "beta"):
            return self.thermodynamic(name, box)
        if name == "divb":
            for axis in range(self.data.mesh.dimensions):
                if f"bx{axis + 1}s" not in self.snapshot.blocks:
                    raise ValueError(
                        f"divb requires native CT faces along {AXES[axis].upper()}"
                    )
            result = divergence_ct(self.maps, self.data.mesh, box)
            scale = self.config.units.convert("magnetic", self.storage, "code")
            np.multiply(result, scale, out=result)
            return result
        if name in ("divb_center", "divu"):
            return self.divergence("u" if name == "divu" else "b", box)
        if name == "modcurlu":
            return self.magnitude("curlu", box)
        if name.startswith(("curlu_", "curlb_", "j_")):
            return self.curl(
                "u" if name.startswith("curlu_") else "b", AXES.index(name[-1]), box
            )
        if name.startswith("sp_"):
            axis = AXES.index(name[-1])
            for i in {0, 1, 2} - {axis}:
                if not self.provided(f"e_{AXES[i]}"):
                    raise KeyError(
                        f"{name!r} requires the total electric field 'e_{AXES[i]}' in "
                        f"snapshot {self.snapshot.number}; use 'sp_ideal_{AXES[axis]}' "
                        "for the ideal-MHD flux"
                    )
            return total_poynting(self, box, axis)
        if name.startswith("lf_"):
            return self.mhd_vector(name, box)
        if name.startswith("b_") and not name.endswith("_face"):
            normal = AXES.index(name[-1])
            if f"bx{normal + 1}s" in self.snapshot.blocks:
                return self.center_faces(normal, box)
        raise KeyError(f"{name!r} is unavailable in snapshot {self.snapshot.number}")

    def center_faces(self, axis, box):
        lower = self.value(f"b_{AXES[axis]}_face", box)
        upper = self.value(f"b_{AXES[axis]}_face", face_box(box, axis, high=True))
        result = np.add(lower, upper, dtype=np.float64)
        np.multiply(result, 0.5, out=result)
        return result

    def temperature(self, box):
        self.config.require_ideal("mu")
        if not self.provided("r") or not self.provided("pg"):
            raise KeyError(
                "Gas temperature requires rho and prs or a stored temperature"
            )
        rho, rho_units = self.source("r", box)
        pressure, pressure_units = self.source("pg", box)
        factor = self.config.mu * ATOMIC_MASS / BOLTZMANN
        if rho_units == pressure_units == "code":
            factor *= self.config.units._need("velocity") ** 2
        else:
            factor *= self.config.units.convert("pressure", pressure_units, "cgs")
            factor /= self.config.units.convert("density", rho_units, "cgs")
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            result = np.divide(pressure, rho, dtype=np.float64)
            np.multiply(result, factor, out=result)
        result[(rho <= 0.0) | (pressure <= 0.0) | ~np.isfinite(result)] = np.nan
        self._check_ionization(lambda: result)
        return result

    def _check_ionization(self, temperature):
        """Warn once if a tile has cells too cold for the assumed full ionization."""
        if not self.data._pending("ionization"):
            return
        try:
            cold = np.any(temperature() < IONIZED_TEMPERATURE)
        except (KeyError, ValueError):
            cold = True  # Without a temperature there is no evidence that it holds.
        if cold:
            self.data._notify(
                "ionization",
                "PLUTO Proto assumes fully ionized H and He with a constant mu, which "
                f"may not hold below {IONIZED_TEMPERATURE:g} K. This affects 'tg', "
                "'ne', 'nh' and the quantities derived from them. If the run has "
                "another EOS, export these fields or use register_variable()",
            )

    def number_density(self, name, box):
        ne, nh = self.config.ionized_factors()
        if not self.provided("r"):
            raise KeyError("Number densities require rho or stored ne/nh")
        self._check_ionization(lambda: self.value("tg", box))
        density, units = self.source("r", box)
        factor = self.config.units.convert("density", units, "cgs")
        factor *= ne if name == "ne" else nh
        return np.multiply(density, factor, dtype=np.float64)

    def _component_available(self, field, axis):
        return self.provided(f"{field}_{AXES[axis]}") or (
            field == "b" and f"bx{axis + 1}s" in self.snapshot.blocks
        )

    def _component(self, field, axis, box):
        if axis >= self.data.mesh.dimensions and not self._component_available(
            field, axis
        ):
            return 0.0
        return self.value(f"{field}_{AXES[axis]}", box)

    def _magnitude_components(self, field, box):
        for axis in range(3):
            yield (
                self.value(f"curlu_{AXES[axis]}", box)
                if field == "curlu"
                else self._component(field, axis, box)
            )

    def magnitude(self, field, box):
        result = np.zeros(box_shape(box), dtype=np.float64, order="F")
        work = np.empty_like(result)
        try:
            with np.errstate(over="raise", under="raise"):
                for values in self._magnitude_components(field, box):
                    np.square(values, dtype=np.float64, out=work)
                    np.add(result, work, out=result)
            if np.all(np.isfinite(result)):
                return np.sqrt(result, out=result)
        except FloatingPointError:
            pass
        # hypot is scaled and preserves the original behavior for inf and NaN.
        result.fill(0.0)
        for values in self._magnitude_components(field, box):
            np.hypot(result, values, out=result)
        return result

    def thermodynamic(self, name, box):
        if name in ("e", "cs"):
            self.config.require_ideal("gamma")
            pressure = self.value("pg", box)
            if name == "e":
                return np.divide(pressure, self.config.gamma - 1.0, dtype=np.float64)
            raw_density = self.value("r", box)
            with np.errstate(divide="ignore", invalid="ignore"):
                result = np.divide(pressure, raw_density, dtype=np.float64)
                result *= self.config.gamma
                np.sqrt(result, out=result)
            return np.where((raw_density > 0) & (pressure >= 0), result, np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            field = self.value("modb", box)
            if name == "beta":
                ratio = np.divide(self.value("pg", box), field, dtype=np.float64)
                ratio /= field
                ratio *= 2.0
                return ratio
            density = self.value("r", box)
            return np.where(
                density > 0, field / np.sqrt(density, dtype=np.float64), np.nan
            )

    def partial(self, field, component, axis, box):
        if axis >= self.data.mesh.dimensions or (
            component >= self.data.mesh.dimensions
            and not self._component_available(field, component)
        ):
            return np.zeros(box_shape(box), dtype=np.float64, order="F")
        name = f"{field}_{AXES[component]}"
        return derivative(
            lambda roi: self.value(name, roi), box, axis, self.data._stencils[axis]
        )

    def divergence(self, field, box):
        result = self.partial(field, 0, 0, box)
        for axis in range(1, self.data.mesh.dimensions):
            result += self.partial(field, axis, axis, box)
        return result

    def curl(self, field, component, box):
        """Return a curl component that recipes share, so it cannot be modified."""
        return self.reuse(
            ("curl", field, component), box, lambda: self._curl(field, component, box)
        )

    def _curl(self, field, component, box):
        j, k = (component + 1) % 3, (component + 2) % 3
        first = self.partial(field, k, j, box)
        first -= self.partial(field, j, k, box)
        return first

    def edge_curl(self, component, box):
        """Return a component of curl B on cell edges, from the CT face fields.

        Each derivative is the difference between the two cells that share the edge,
        so a current sheet keeps its width and its peak.
        """
        result = np.zeros(box_shape(box), dtype=np.float64, order="F")
        j, k = (component + 1) % 3, (component + 2) % 3
        dimensions = self.data.mesh.dimensions
        for field, axis, add in ((k, j, np.add), (j, k, np.subtract)):
            if axis >= dimensions:
                continue
            # The field along an inactive axis has no faces: it is already on the edge.
            name = f"b_{AXES[field]}" + ("_face" if field < dimensions else "")
            if field >= dimensions and not self._component_available("b", field):
                continue
            part = face_derivative(
                lambda roi, name=name: self.value(name, roi),
                box,
                axis,
                self.data._face_stencils[axis],
            )
            add(result, part, out=result)
        return result

    def curl_b_magnitude(self, vector, box):
        """Return |curl B| or |J| at cell centers.

        Components on edges contribute the mean of their squares. The mean of the
        components would halve the dissipation of a sheet that is one cell wide.
        """
        result = np.zeros(box_shape(box), dtype=np.float64, order="F")
        for axis, direction in enumerate(AXES):
            name = f"{vector}_{direction}"
            location = self.data._spec(name, self.snapshot).location
            if not location.endswith("edge"):
                np.hypot(result, self.value(name, box), out=result)
                continue
            staggered = self.data.mesh.staggered(location)
            contiguous = all((box[i].step or 1) == 1 for i in staggered)
            if contiguous:
                # Evaluate the edges of the tile once, not once per corner.
                padded = tuple(
                    slice(part.start, part.stop + 1) if i in staggered else part
                    for i, part in enumerate(box)
                )
                edges = self.edge_curl(axis, padded)
            square = np.zeros_like(result)
            for shifts in product((0, 1), repeat=len(staggered)):
                shift = dict(zip(staggered, shifts))
                if contiguous:
                    corner = edges[
                        tuple(
                            slice(shift[i], shift[i] + n) if i in shift else slice(None)
                            for i, n in enumerate(result.shape)
                        )
                    ]
                else:
                    roi = box
                    for i, high in shift.items():
                        roi = face_box(roi, i, high=high)
                    corner = self.edge_curl(axis, roi)
                square += np.square(corner)
            square /= 2 ** len(staggered)
            np.hypot(result, np.sqrt(square, out=square), out=result)
        return result

    def mhd_vector(self, name, box):
        axis = AXES.index(name[-1])
        if name.startswith("lf_"):
            j, k = (axis + 1) % 3, (axis + 2) % 3
            result = self.curl("b", j, box) * self._component("b", k, box)
            result -= self.curl("b", k, box) * self._component("b", j, box)
            return result
        field = np.asarray(self._component("b", axis, box), dtype=np.float64)
        flow = np.asarray(self._component("u", axis, box), dtype=np.float64)
        result = np.zeros(box_shape(box), dtype=np.float64, order="F")
        for i in range(3):
            if i != axis:
                neighbor = self._component("b", i, box)
                result += neighbor * (
                    neighbor * flow - field * self._component("u", i, box)
                )
        return result
