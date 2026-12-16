"""Public reader and analysis API."""

import re
from functools import cached_property
from operator import index
from pathlib import Path

import numpy as np

from .diagnostics import Evaluation
from .io.binary import BinaryIndex
from .mesh import AXES, CartesianMesh, location_axis
from .operators import derivative_stencil
from .registry import (
    INSTRUMENTS,
    QUANTITIES,
    Quantity,
    UnknownVariableError,
    aliases,
    canonical,
)
from .selection import Samples, Selection, copy_scaled
from .units import RunConfig, unit_label, unit_type

_RESPONSE = re.compile(r"aia\d{2,3}|eui\d{3}|xrt_[a-z]+")


class PlutoData:
    """Read and analyze a static Cartesian PLUTO run.

    ``folder`` is the run directory or its output directory. ``fdir`` is the
    equivalent Bifrost Proto name.
    """

    def __init__(
        self, folder=None, *, fdir=None, format=None, config=None, memory_mib=256
    ):
        if folder is not None and fdir is not None:
            raise ValueError("Specify either folder or fdir")
        root = (
            Path(folder if folder is not None else fdir or ".").expanduser().resolve()
        )
        if format not in (None, "dbl", "flt"):
            raise ValueError("format must be 'dbl' or 'flt'")
        formats = (format,) if format else ("dbl", "flt")
        for candidate in (root, root / "output"):
            if not (candidate / "grid.out").is_file():
                continue
            detected = next(
                (ext for ext in formats if (candidate / f"{ext}.out").is_file()), None
            )
            if detected is not None:
                break
        else:
            names = " or ".join(f"{ext}.out" for ext in formats)
            raise FileNotFoundError(
                f"{root}: expected grid.out and {names} here or in output/"
            )
        if not np.isfinite(memory_mib) or memory_mib <= 0:
            raise ValueError("memory_mib must be finite and positive")
        self.folder = candidate
        self.format = detected
        self.config = RunConfig.load(root, config)
        self.mesh = CartesianMesh.read(self.folder / "grid.out")
        self._binary = BinaryIndex(self.folder, self.format, self.mesh)
        self._memory = int(memory_mib * 2**20)
        self._responses = {}

    @property
    def fdir(self):
        """Output directory, under its Bifrost Proto name."""
        return self.folder

    @property
    def shape(self):
        return self.mesh.shape

    @property
    def announced_snaps(self):
        """Snapshot IDs present in complete descriptor rows."""
        return sorted(self._binary.records())

    @property
    def snaps(self):
        """Snapshot IDs with all referenced files present at the expected sizes."""
        return sorted(
            key
            for key, record in self._binary.records().items()
            if record.unavailable() is None
        )

    def _snapshot(self, snap):
        if snap is None:
            available = self.snaps
            if not available:
                raise FileNotFoundError(
                    f"{self.folder}: no complete {self.format} snapshots"
                )
            snap = available[-1]
        try:
            number = index(snap)
        except TypeError:
            raise TypeError("snap must be an integer snapshot ID") from None
        record = self._binary.records().get(number)
        if record is None:
            raise KeyError(
                f"Snapshot {number} is absent from {self._binary.descriptor.name}"
            )
        status = record.unavailable()
        if status is not None:
            raise OSError(f"Snapshot {number} is incomplete: {status}")
        return record

    def _coordinate(self, axis, *, faces, units):
        scale = self.config.units.convert("length", "code", units)
        values = (self.mesh.faces if faces else self.mesh.centers)[axis]
        return values * scale  # Always a new array, so callers can modify it.

    def _axis_values(
        self,
        axis,
        physical,
        indexed,
        *,
        faces=False,
        units="solar",
        coord_units="solar",
        method="nearest",
        spacing=False,
        cell_width=False,
    ):
        if method not in ("nearest", "linear"):
            raise ValueError("method must be 'nearest' or 'linear'")
        edges = self.mesh.faces[axis]
        positions = edges if faces else self.mesh.centers[axis]
        values = positions
        if spacing:
            values = (
                self.mesh.widths[axis]
                if cell_width
                else np.gradient(positions)
                if positions.size > 1
                else np.zeros_like(positions)
            )
        if physical is not None or indexed is not None:
            to_code = from_code = 1.0
            if physical is not None:
                to_code = self.config.units.convert("length", coord_units, "code")
                from_code = self.config.units.convert("length", "code", coord_units)
            samples = Samples.build(
                physical, indexed, positions, edges, method, to_code, from_code
            )
            result = values[samples.lower]
            if samples.upper is not None:
                result += samples.weight * (values[samples.upper] - result)
            values = result[0] if samples.scalar else result
        return values * self.config.units.convert("length", "code", units)

    def get_x(self, *, x=None, ix=None, **options):
        return self._axis_values(0, x, ix, **options)

    def get_y(self, *, y=None, iy=None, **options):
        return self._axis_values(1, y, iy, **options)

    def get_z(self, *, z=None, iz=None, **options):
        return self._axis_values(2, z, iz, **options)

    def get_xf(self, *, x=None, ix=None, **options):
        return self._axis_values(0, x, ix, faces=True, **options)

    def get_yf(self, *, y=None, iy=None, **options):
        return self._axis_values(1, y, iy, faces=True, **options)

    def get_zf(self, *, z=None, iz=None, **options):
        return self._axis_values(2, z, iz, faces=True, **options)

    def get_grid(
        self,
        *,
        location="center",
        units="solar",
        coord_units="solar",
        method="nearest",
        x=None,
        y=None,
        z=None,
        ix=None,
        iy=None,
        iz=None,
    ):
        """Return the three coordinate axes using get_var-style selectors."""
        normal = location_axis(location)
        return tuple(
            self._axis_values(
                i,
                physical,
                indexed,
                faces=i == normal,
                units=units,
                coord_units=coord_units,
                method=method,
            )
            for i, (physical, indexed) in enumerate(zip((x, y, z), (ix, iy, iz)))
        )

    def get_dx1d(self, *, x=None, ix=None, cell_width=False, **options):
        return self._axis_values(
            0, x, ix, spacing=True, cell_width=cell_width, **options
        )

    def get_dy1d(self, *, y=None, iy=None, cell_width=False, **options):
        return self._axis_values(
            1, y, iy, spacing=True, cell_width=cell_width, **options
        )

    def get_dz1d(self, *, z=None, iz=None, cell_width=False, **options):
        return self._axis_values(
            2, z, iz, spacing=True, cell_width=cell_width, **options
        )

    def get_dx(self, **options):
        return float(np.mean(self.get_dx1d(**options)))

    def get_dy(self, **options):
        return float(np.mean(self.get_dy1d(**options)))

    def get_dz(self, **options):
        return float(np.mean(self.get_dz1d(**options)))

    def get_t(self, snap, *, units="solar"):
        return self._snapshot(snap).time * self.config.units.convert(
            "time", "code", units
        )

    def _spec(self, name, snapshot):
        spec = QUANTITIES.get(name)
        if spec is not None:
            return spec
        if name in snapshot.blocks:
            return Quantity(
                "Native PLUTO output field",
                None,
                snapshot.blocks[name].location,
                (name,),
            )
        if self._is_response(name):
            return Quantity(f"Local {name.upper()} emissivity", "emissivity")
        raise UnknownVariableError(
            f"Unknown variable {name!r} for snapshot {snapshot.number}"
        )

    def variables(self, query=None, *, snap=None, include_aliases=False):
        """List registered recipes and output fields, optionally matching a search string.

        A query equal to a name or alias returns only that variable.
        """
        snapshot = self._snapshot(snap)
        names = (
            set(QUANTITIES)
            | set(INSTRUMENTS)
            | {canonical(name, snapshot.blocks) for name in snapshot.blocks}
        )
        if include_aliases:
            names.update(aliases())
        if self.config.response_dir is not None:
            names.update(
                p.name
                for p in Path(self.config.response_dir).glob("*")
                if p.is_dir() and self._is_response(p.name)
            )
        if query is None:
            return sorted(names)
        query = query.strip().lower()
        if not query:
            return sorted(names)
        target = canonical(query, snapshot.blocks)
        if target in names:
            return [target]
        names_by_target = {}
        for alias in aliases():
            target = canonical(alias, snapshot.blocks)
            if target != alias:
                names_by_target.setdefault(target, []).append(alias)
        matches = []
        for name in names:
            target = canonical(name, snapshot.blocks)
            spec = self._spec(target, snapshot)
            terms = (
                name,
                spec.description,
                unit_type(spec.unit) or "",
                *names_by_target.get(target, ()),
            )
            if any(query in term.lower() for term in terms):
                matches.append(name)
        return sorted(matches)

    def get_location(self, var, snap=None):
        snapshot = self._snapshot(snap)
        return self._spec(canonical(var, snapshot.blocks), snapshot).location

    def get_unit_type(self, var, snap=None):
        """Return the registered unit category, or None for an unregistered field."""
        snapshot = self._snapshot(snap)
        return unit_type(self._spec(canonical(var, snapshot.blocks), snapshot).unit)

    def get_units(
        self, var, *, snap=None, units="solar", latex=False, integrated=False
    ):
        """Return a plain or LaTeX unit label for a field or its LOS integral."""
        snapshot = self._snapshot(snap)
        units = units.lower()
        spec = self._spec(canonical(var, snapshot.blocks), snapshot)
        if spec.unit is None:
            storage = self.config.storage_units.get(snapshot.format, "code")
            if units != storage:
                raise ValueError(
                    f"The units of {var!r} are unknown; use units={storage!r}"
                )
        return unit_label(spec.unit, units, latex=latex, integrated=integrated)

    def _available(self, name, spec, snapshot):
        """Evaluate one cell, so missing fields and run metadata are detected."""
        ctx = Evaluation(self, snapshot)
        box = tuple(slice(n - 1, n) for n in self.mesh.location_shape(spec.location))
        try:
            if name in QUANTITIES:
                ctx.value(name, box)
            elif ctx.raw(spec.raw) is None:
                self._local_response(name, ctx, box)
        except (KeyError, ValueError, FileNotFoundError):
            return False
        return True

    def info(self, var, snap=None, *, units=None, latex=False):
        """Describe a variable and whether the snapshot and metadata provide it.

        ``source`` is the native field name, ``computed`` for a recipe,
        ``missing_response_table`` or ``unavailable``.
        """
        snapshot = self._snapshot(snap)
        name = canonical(var, snapshot.blocks)
        spec = self._spec(name, snapshot)
        raw = next(
            (snapshot.blocks[key] for key in spec.raw if key in snapshot.blocks), None
        )
        available = self._available(name, spec, snapshot)
        source = (
            raw.name if raw is not None else "computed" if available else "unavailable"
        )
        if units is None:
            units = (
                self.config.storage_units.get(snapshot.format, "code")
                if spec.unit is None
                else "solar"
            )
        if raw is None and available and name in ("b_x", "b_y", "b_z"):
            face = snapshot.blocks.get(f"bx{AXES.index(name[-1]) + 1}s")
            if face is not None:
                source = f"centered from {face.name}"
        response = {}
        if raw is None and self._is_response(name):
            try:
                response["response_metadata"] = self.response_info(name)
            except FileNotFoundError:
                source = "missing_response_table"
            response["response_table_available"] = bool(response)
        return {
            "name": name,
            "aliases": sorted(
                alias
                for alias in aliases()
                if alias != name and canonical(alias, snapshot.blocks) == name
            ),
            "description": spec.description,
            "location": spec.location,
            "unit_type": unit_type(spec.unit),
            "snapshot": snapshot.number,
            "available": available,
            "shape": self.mesh.location_shape(spec.location),
            "source": source,
            "units": self.get_units(
                name, snap=snapshot.number, units=units, latex=latex
            ),
            "storage_dtype": raw.dtype.str if raw is not None else None,
            "calculation_dtype": "float64"
            if raw is None and not spec.stored_only
            else None,
            "default_dtype": "float32",
            **response,
        }

    @cached_property
    def _stencils(self):
        return tuple(
            derivative_stencil(
                self.mesh.centers[i],
                self.mesh.faces[i][-1] - self.mesh.faces[i][0]
                if self.config.periodic[i]
                else None,
            )
            for i in range(3)
        )

    def _selection(self, location, physical, indexes, method, coord_units):
        if method not in ("nearest", "linear"):
            raise ValueError("method must be 'nearest' or 'linear'")
        scale = (
            self.config.units.convert("length", coord_units, "code")
            if any(coord is not None for coord in physical)
            else 1.0
        )
        displayed_scale = (
            self.config.units.convert("length", "code", coord_units)
            if any(isinstance(coord, slice) for coord in physical)
            else 1.0
        )
        grid = self.mesh.coordinates(location)
        return Selection(
            tuple(
                Samples.build(p, i, a, e, method, scale, displayed_scale)
                for p, i, a, e in zip(physical, indexes, grid, self.mesh.faces)
            )
        )

    def get_var(
        self,
        var,
        snap=None,
        *,
        x=None,
        y=None,
        z=None,
        ix=None,
        iy=None,
        iz=None,
        units="solar",
        coord_units="solar",
        dtype="float32",
        method="nearest",
        centered=None,
        center=None,
        out=None,
    ):
        """Read a field, cut or ROI in (x, y, z) order. Scalars remove their axes.

        Physical slices include both limits, as in Bifrost Proto.
        """
        snapshot = self._snapshot(snap)
        units = units.lower()
        if center is not None:
            if centered is not None and centered != center:
                raise ValueError("center and centered must agree")
            centered = center
        field = canonical(var, snapshot.blocks)
        spec = self._spec(field, snapshot)
        normal = location_axis(spec.location) if centered else None
        location = spec.location if normal is None else "center"
        selection = self._selection(
            location, (x, y, z), (ix, iy, iz), method, coord_units
        )
        ctx = Evaluation(self, snapshot)
        raw = ctx.raw(spec.raw) if normal is None else None
        view_key = selection.view_key
        source_units = ctx.storage if raw is not None else "code"

        if dtype == "native":
            if (
                raw is None
                or out is not None
                or units != source_units
                or view_key is None
            ):
                raise ValueError(
                    "dtype='native' requires a stored field, storage units and a basic selection"
                )
            view = ctx.maps.field(raw)[view_key]
            return view.squeeze(axis=selection.squeeze) if selection.squeeze else view

        output_dtype = np.dtype(dtype)
        if output_dtype not in (np.dtype("f4"), np.dtype("f8")):
            raise ValueError("dtype must be float32, float64 or native")
        if out is None:
            destination = np.empty(selection.shape, dtype=output_dtype, order="F")
        else:
            if (
                not isinstance(out, np.ndarray)
                or out.shape != selection.shape
                or out.dtype != output_dtype
                or not out.flags.writeable
            ):
                raise ValueError(
                    f"out must be a writable {output_dtype} array of shape {selection.shape}"
                )
            destination = out
        expanded = np.expand_dims(destination, axis=selection.squeeze)
        factor = self.config.units.convert(spec.unit, source_units, units)

        if raw is not None and view_key is not None:
            copy_scaled(ctx.maps.field(raw)[view_key], expanded, factor)
        else:
            for tile, box in selection.chunks(max(1, self._memory // 256)):
                if raw is not None:
                    values = ctx.maps.field(raw)[box]
                elif normal is not None:
                    values = ctx.center_faces(normal, box)
                elif self._is_response(field):
                    values = self._local_response(field, ctx, box)
                else:
                    values = ctx.value(field, box)
                values = selection.sample(values, tile, box)
                copy_scaled(values, expanded[tile], factor)
        return destination[()] if out is None and destination.ndim == 0 else destination

    @staticmethod
    def _is_response(name):
        return _RESPONSE.fullmatch(name) is not None

    @cached_property
    def _response_z_start(self):
        minimum = self.config.response_height_min
        if minimum is None or self.mesh.dimensions < 3:
            return 0
        # The sign of z needs no length scale, so the default works without one.
        z = self.get_z() if minimum else self.mesh.centers[2]
        return int(np.searchsorted(z, minimum))

    def _local_response(self, field, ctx, box):
        from .los import emissivity

        return emissivity(self, field, ctx, box)

    def response_info(self, var):
        """Return the provenance recorded with an instrument response table."""
        from .los import response

        return response(self, canonical(var)).metadata.copy()

    def integrate_los(self, var, snap=None, **options):
        """Integrate centered fields along a native Cartesian axis."""
        from .los import integrate_los

        return integrate_los(self, var, snap, **options)

    def plot(self, var, snap=None, **options):
        """Plot a cell-centered native cut or integrated image."""
        from .plotting import plot

        return plot(self, var, snap, **options)

    def get_var_name(self, var, *, latex=False, snap=None):
        """Get a canonical variable name or its Bifrost-style MathText label."""
        snapshot = self._snapshot(snap)
        name = canonical(var, snapshot.blocks)
        if not latex:
            return name
        from .labels import latex_varname, reference_name

        return latex_varname(reference_name(name))

    def get_plot_preset(self, var, *, snap=None, units="solar", los=None):
        """Return the default colormap name and a fresh normalization instance."""
        from .plot_defaults import get_plot_preset

        snapshot = self._snapshot(snap)
        name = canonical(var, snapshot.blocks)
        return get_plot_preset(
            self, name, self._spec(name, snapshot), units=units, los=los
        )

    def movie(self, var, snapshots=None, **options):
        """Stream a temporal or spatial MP4 from the same cuts as plot()."""
        from .movie import movie

        return movie(self, var, snapshots, **options)
