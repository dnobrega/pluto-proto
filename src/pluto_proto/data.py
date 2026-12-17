"""Public reader and analysis API."""

import re
from contextlib import contextmanager
from dataclasses import replace
from functools import cached_property, wraps
from inspect import Signature, signature
from operator import index
from pathlib import Path

import numpy as np

from .diagnostics import Evaluation
from .io.binary import BinaryIndex, Snapshot
from .los import emissivity, integrate_los, response
from .memo import Memo
from .mesh import AXES, CartesianMesh, location_axis
from .movie import movie
from .notices import warn
from .operators import derivative_stencil, face_stencil
from .plotting import plot
from .registry import (
    INSTRUMENTS,
    QUANTITIES,
    Quantity,
    UnknownVariableError,
    aliases,
    canonical,
)
from .selection import Samples, Selection, copy_scaled, uniform_axes
from .units import RunConfig, unit_kind, unit_label
from .units import unit_type as unit_category

_CURRENT = re.compile(r"(abs)?(j|curlb)_[xyz]")
_RESPONSE = re.compile(r"aia\d{2,3}|eui\d{3}|xrt_[a-z]+")


def _method(function):
    """Turn a function of the run into a method with its signature and docstring."""
    first, *others = signature(function).parameters.values()

    @wraps(function)
    def method(self, *args, **options):
        return function(self, *args, **options)

    method.__signature__ = Signature(
        [first.replace(name="self")]
        + [option for option in others if not option.name.startswith("_")]
    )
    return method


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
        self._registered, self._registered_aliases = {}, {}
        self._shared_memo = None
        self._notified, self._quiet = set(), False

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

    def _pending(self, topic):
        """Whether a warning can still be issued. Each one is given once per run."""
        return not self._quiet and topic not in self._notified

    def _notify(self, topic, message):
        if self._pending(topic):
            self._notified.add(topic)
            warn(message)

    def _notify_vertical(self, subject):
        if self.mesh.dimensions < 3:
            self._notify(
                f"vertical {subject}",
                f"{subject} takes Z as the vertical direction, but Z is inactive in "
                f"this {self.mesh.dimensions}D run. If gravity is along another axis, "
                "define your own quantity with register_variable()",
            )

    def _metadata_snapshot(self, snap):
        """Return a snapshot to describe variables, empty if the run has none yet."""
        if snap is None and not self.snaps:
            return Snapshot(None, None, None, None, self.format, {}, {})
        return self._snapshot(snap)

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
        uniform=False,
        uniform_z=False,
    ):
        if method not in ("nearest", "linear"):
            raise ValueError("method must be 'nearest' or 'linear'")
        positions = self.mesh.faces[axis] if faces else self.mesh.centers[axis]
        if uniform_axes(uniform, uniform_z)[axis]:
            if cell_width:
                raise ValueError("cell_width describes native cells, not uniform ones")
            samples = self._samples(
                axis, physical, indexed, positions, method, coord_units
            )
            if not samples.scalar:
                values = samples.uniform(positions)[1]
                if spacing:
                    values = (
                        np.gradient(values)
                        if values.size > 1
                        else np.zeros_like(values)
                    )
                return values * self.config.units.convert("length", "code", units)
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
            samples = self._samples(
                axis, physical, indexed, positions, method, coord_units
            )
            result = values[samples.lower]
            if samples.upper is not None:
                result += samples.weight * (values[samples.upper] - result)
            values = result[0] if samples.scalar else result
        return values * self.config.units.convert("length", "code", units)

    def _samples(self, axis, physical, indexed, positions, method, coord_units):
        to_code = from_code = 1.0
        if physical is not None:
            to_code = self.config.units.convert("length", coord_units, "code")
            from_code = self.config.units.convert("length", "code", coord_units)
        edges = self.mesh.faces[axis]
        return Samples.build(
            physical, indexed, positions, edges, method, to_code, from_code
        )

    def get_x(self, *, x=None, ix=None, **options):
        """Return the X coordinate of the cell centers, in Mm by default.

        ``x`` and ``ix`` select samples as in ``get_var()``, which shares the
        options ``units``, ``coord_units``, ``method`` and ``uniform``.
        """
        return self._axis_values(0, x, ix, **options)

    def get_y(self, *, y=None, iy=None, **options):
        """Return the Y coordinate of the cell centers, in Mm by default.

        ``y`` and ``iy`` select samples as in ``get_var()``, which shares the
        options ``units``, ``coord_units``, ``method`` and ``uniform``.
        """
        return self._axis_values(1, y, iy, **options)

    def get_z(self, *, z=None, iz=None, **options):
        """Return the Z coordinate of the cell centers, in Mm by default.

        ``z`` and ``iz`` select samples as in ``get_var()``, which shares the
        options ``units``, ``coord_units``, ``method`` and ``uniform``.
        """
        return self._axis_values(2, z, iz, **options)

    def get_xf(self, *, x=None, ix=None, **options):
        """Return the X coordinate of the cell faces. See ``get_x()``."""
        return self._axis_values(0, x, ix, faces=True, **options)

    def get_yf(self, *, y=None, iy=None, **options):
        """Return the Y coordinate of the cell faces. See ``get_y()``."""
        return self._axis_values(1, y, iy, faces=True, **options)

    def get_zf(self, *, z=None, iz=None, **options):
        """Return the Z coordinate of the cell faces. See ``get_z()``."""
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
        uniform=False,
        uniform_z=False,
    ):
        """Return the three coordinate axes using get_var-style selectors.

        ``uniform`` gives the coordinates of ``get_var(..., uniform=...)``.
        """
        staggered = self.mesh.staggered(location)
        return tuple(
            self._axis_values(
                i,
                physical,
                indexed,
                faces=i in staggered,
                units=units,
                coord_units=coord_units,
                method=method,
                uniform=uniform,
                uniform_z=uniform_z,
            )
            for i, (physical, indexed) in enumerate(zip((x, y, z), (ix, iy, iz)))
        )

    def get_dx1d(self, *, x=None, ix=None, cell_width=False, **options):
        """Return the spacing between cell centers along X, in Mm by default.

        ``cell_width=True`` returns the width of the cells. See ``get_x()``.
        """
        return self._axis_values(
            0, x, ix, spacing=True, cell_width=cell_width, **options
        )

    def get_dy1d(self, *, y=None, iy=None, cell_width=False, **options):
        """Return the spacing between cell centers along Y, in Mm by default.

        ``cell_width=True`` returns the width of the cells. See ``get_y()``.
        """
        return self._axis_values(
            1, y, iy, spacing=True, cell_width=cell_width, **options
        )

    def get_dz1d(self, *, z=None, iz=None, cell_width=False, **options):
        """Return the spacing between cell centers along Z, in Mm by default.

        ``cell_width=True`` returns the width of the cells. See ``get_z()``.
        """
        return self._axis_values(
            2, z, iz, spacing=True, cell_width=cell_width, **options
        )

    def get_dx(self, **options):
        """Return the mean of ``get_dx1d()``."""
        return float(np.mean(self.get_dx1d(**options)))

    def get_dy(self, **options):
        """Return the mean of ``get_dy1d()``."""
        return float(np.mean(self.get_dy1d(**options)))

    def get_dz(self, **options):
        """Return the mean of ``get_dz1d()``."""
        return float(np.mean(self.get_dz1d(**options)))

    def get_t(self, snap, *, units="solar"):
        """Return the time of a snapshot, in seconds by default."""
        return self._snapshot(snap).time * self.config.units.convert(
            "time", "code", units
        )

    def register_variable(
        self,
        name,
        *,
        unit_type=None,
        location=None,
        component=None,
        storage_name=None,
        description=None,
        aliases=(),
        units="code",
    ):
        """Register a quantity on this instance, from a stored field or a recipe.

        Parameters
        ----------
        name : str
            New name, or an official one to change where its values come from.
            Quantities derived from it then use the new values.
        unit_type : str, optional
            Category such as ``"pressure"``, as returned by ``get_unit_type()``.
        location : str, optional
            Mesh location of a stored field. The default is that of the file.
        component : str, optional
            Accepted for Bifrost Proto. PLUTO fields need no change of orientation.
        storage_name : str, optional
            Name of the stored PLUTO field, if it is not ``name``.
        units : {"code", "cgs", "si", "solar"}
            Units in which a recipe receives its inputs and returns its result.

        Use it as a decorator to add a recipe. A stored field has priority::

            dd.register_variable("heating", storage_name="q1",
                                 unit_type="energy_rate_density")

            @dd.register_variable("losses", unit_type="energy_rate_density", units="cgs")
            def losses(f):
                return 1e-22 * f("ne") * f("nh")

        The recipe runs on tiles, so it must work element by element. Use
        ``f.derivative("b_x", "z")`` for derivatives and ``f.coordinate("z")`` for
        coordinates. Registering a name again replaces its previous registration.
        """
        del component
        name = name.strip().lower()
        name = self._registered_aliases.get(name) or canonical(name)
        if not name or self._is_response(name):
            raise ValueError(f"{name!r} is not a valid name for a registered variable")
        official = QUANTITIES.get(name)
        units = units.lower()
        if units not in ("code", "cgs", "si", "solar"):
            raise ValueError(f"Unknown unit system {units!r}")
        if location is not None:
            location_axis(location)  # Validate the name.
        kind = official.unit if official else None
        if unit_type is not None:
            kind = unit_kind(unit_type)
            if official and kind != official.unit:
                raise ValueError(
                    f"The unit_type of {name!r} must be {unit_category(official.unit)!r}"
                )
        if kind is None and units != "code":
            raise ValueError("A recipe needs a unit_type unless units='code'")
        if storage_name is not None or official is None:
            raw, stored_only = ((storage_name or name).lower(),), True
        else:
            raw, stored_only = official.raw, official.stored_only
        if description is None:
            description = (
                official.description if official else f"Registered variable {name}."
            )
        if location is None and official and storage_name is None:
            location = official.location
        spec = Quantity(
            description, kind, location, raw, stored_only=stored_only, units=units
        )
        new_aliases = {}
        for alias in (aliases,) if isinstance(aliases, str) else aliases:
            alias = alias.strip().lower()
            target = self._registered_aliases.get(alias) or canonical(alias)
            if target != name and (
                target != alias or target in QUANTITIES or target in self._registered
            ):
                raise ValueError(f"Alias {alias!r} already names {target!r}")
            new_aliases[alias] = name
        self._registered[name] = spec
        if self._shared_memo is not None:
            self._shared_memo.clear()
        self._registered_aliases = {
            alias: target
            for alias, target in self._registered_aliases.items()
            if target != name
        } | new_aliases

        def decorator(getter):
            if spec.location not in (None, "center"):
                raise ValueError("Recipes are evaluated at cell centers")
            if self._shared_memo is not None:
                self._shared_memo.clear()
            self._registered[name] = replace(
                spec, getter=getter, stored_only=False, location="center"
            )
            return getter

        return decorator

    def register_vector(
        self,
        names,
        *,
        unit_type,
        locations=(None, None, None),
        storage_names=None,
        aliases=None,
        description=None,
        descriptions=None,
    ):
        """Register three stored components and return their names.

        ``names`` is a stem, as in ``"v"`` for ``v_x``, ``v_y`` and ``v_z``, or the
        three names. The remaining arguments take one entry per component.
        """
        if isinstance(names, str):
            names = tuple(f"{names}_{axis}" for axis in AXES)
        if descriptions is None:
            descriptions = (
                (None,) * 3
                if description is None
                else tuple(
                    f"{axis.upper()} component of {description[0].lower()}"
                    f"{description[1:].rstrip('.')}."
                    for axis in AXES
                )
            )
        entries = (
            tuple(names),
            tuple(locations),
            tuple(storage_names or (None,) * 3),
            tuple(aliases or ((),) * 3),
            tuple(descriptions),
        )
        if any(len(entry) != 3 for entry in entries):
            raise ValueError("register_vector expects one entry per component")
        for name, location, storage_name, alias, text in zip(*entries):
            self.register_variable(
                name,
                unit_type=unit_type,
                location=location,
                storage_name=storage_name,
                aliases=alias,
                description=text,
            )
        return entries[0]

    def _canonical(self, name, snapshot):
        """Resolve a name, giving priority to the quantities of this instance."""
        name = name.lower()
        name = self._registered_aliases.get(name, name)
        return name if name in self._registered else canonical(name, snapshot.blocks)

    def _aliases(self):
        return aliases() | self._registered_aliases.keys()

    def _spec(self, name, snapshot):
        spec = self._registered.get(name)
        if spec is not None and spec.location is None:
            # An unspecified location is that of the stored field.
            stored = (
                snapshot.blocks[key] for key in spec.raw if key in snapshot.blocks
            )
            block = next(stored, None)
            spec = replace(spec, location="center" if block is None else block.location)
        if spec is None:
            spec = QUANTITIES.get(name)
            if spec is not None and self._on_edges(name, spec, snapshot):
                spec = replace(spec, location=f"{name[-1]}edge")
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

    def _on_edges(self, name, spec, snapshot):
        """Whether the faces give this component of J or curl B on cell edges."""
        if not _CURRENT.fullmatch(name) or any(
            key in snapshot.blocks for key in spec.raw
        ):
            return False
        source = name.removeprefix("abs")
        if source != name and (
            source in self._registered
            or any(key in snapshot.blocks for key in QUANTITIES[source].raw)
        ):
            return False
        transverse = [
            i for i in range(self.mesh.dimensions) if i != AXES.index(name[-1])
        ]
        return bool(transverse) and all(
            f"bx{i + 1}s" in snapshot.blocks
            and not {f"b_{AXES[i]}", f"b_{AXES[i]}_face"} & self._registered.keys()
            for i in transverse
        )

    def variables(self, query=None, *, snap=None, include_aliases=False):
        """List registered recipes and output fields, optionally matching a search string.

        A query equal to a name or alias returns only that variable.
        """
        snapshot = self._metadata_snapshot(snap)
        names = (
            set(QUANTITIES)
            | set(self._registered)
            | set(INSTRUMENTS)
            | {self._canonical(name, snapshot) for name in snapshot.blocks}
        )
        if include_aliases:
            names.update(self._aliases())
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
        target = self._canonical(query, snapshot)
        if target in names:
            return [target]
        names_by_target = {}
        for alias in self._aliases():
            target = self._canonical(alias, snapshot)
            if target != alias:
                names_by_target.setdefault(target, []).append(alias)
        matches = []
        for name in names:
            target = self._canonical(name, snapshot)
            spec = self._spec(target, snapshot)
            terms = (
                name,
                spec.description,
                unit_category(spec.unit) or "",
                *names_by_target.get(target, ()),
            )
            if any(query in term.lower() for term in terms):
                matches.append(name)
        return sorted(matches)

    def get_location(self, var, snap=None):
        """Return where a variable is located: ``center``, ``xface``, ``xedge``..."""
        snapshot = self._metadata_snapshot(snap)
        return self._spec(self._canonical(var, snapshot), snapshot).location

    def get_unit_type(self, var, snap=None):
        """Return the registered unit category, or None for an unregistered field."""
        snapshot = self._metadata_snapshot(snap)
        return unit_category(self._spec(self._canonical(var, snapshot), snapshot).unit)

    def get_units(
        self, var, *, snap=None, units="solar", latex=False, integrated=False
    ):
        """Return a plain or LaTeX unit label for a field or its LOS integral."""
        snapshot = self._metadata_snapshot(snap)
        units = units.lower()
        spec = self._spec(self._canonical(var, snapshot), snapshot)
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
        quiet, self._quiet = self._quiet, True  # Nothing is returned to the user.
        try:
            if name in QUANTITIES or name in self._registered:
                ctx.native(name, spec.location, box)
            elif ctx.raw(spec.raw) is None:
                self._local_response(name, ctx, box)
        except (KeyError, ValueError, FileNotFoundError):
            return False
        finally:
            self._quiet = quiet
        return True

    def info(self, var, snap=None, *, units=None, latex=False):
        """Describe a variable and whether the snapshot and metadata provide it.

        ``source`` is the native field name, ``computed`` for a recipe,
        ``missing_response_table`` or ``unavailable``. Without complete snapshots,
        ``available`` and ``source`` are None.
        """
        snapshot = self._metadata_snapshot(snap)
        name = self._canonical(var, snapshot)
        spec = self._spec(name, snapshot)
        raw = next(
            (snapshot.blocks[key] for key in spec.raw if key in snapshot.blocks), None
        )
        if snapshot.number is None:
            available = source = None
        else:
            available = self._available(name, spec, snapshot)
            source = (
                raw.name
                if raw is not None
                else "computed"
                if available
                else "unavailable"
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
                for alias in self._aliases()
                if alias != name and self._canonical(alias, snapshot) == name
            ),
            "description": spec.description,
            "location": spec.location,
            "unit_type": unit_category(spec.unit),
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

    def _axis_stencils(self, build):
        periods = (faces[-1] - faces[0] for faces in self.mesh.faces)
        return tuple(
            build(centers, period if periodic else None)
            for centers, period, periodic in zip(
                self.mesh.centers, periods, self.config.periodic
            )
        )

    @cached_property
    def _stencils(self):
        return self._axis_stencils(derivative_stencil)

    @cached_property
    def _face_stencils(self):
        return self._axis_stencils(face_stencil)

    def _selection(
        self,
        location,
        physical,
        indexes,
        method,
        coord_units,
        uniform=(False, False, False),
    ):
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
        samples = (
            Samples.build(p, i, a, e, method, scale, displayed_scale)
            for p, i, a, e in zip(physical, indexes, grid, self.mesh.faces)
        )
        return Selection(
            tuple(
                axis.uniform(positions)[0] if resample else axis
                for axis, positions, resample in zip(samples, grid, uniform)
            )
        )

    @contextmanager
    def cache(self, *, memory_mib=None):
        """Reuse the intermediates of several calls on the same region.

        The arrays are released at the end of the block. They take up to
        ``memory_mib``, by default the working memory of the instance, so this suits
        cuts and small regions::

            with dd.cache():
                beta = dd.get_var("beta", snap, z=2)
                theta = dd.get_var("theta_jb", snap, z=2)
        """
        limit = self._memory if memory_mib is None else memory_mib * 2**20
        if not np.isfinite(limit) or limit <= 0:
            raise ValueError("memory_mib must be finite and positive")
        previous, self._shared_memo = self._shared_memo, Memo(limit)
        try:
            yield self
        finally:
            self._shared_memo = previous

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
        uniform=False,
        uniform_z=False,
    ):
        """Read a field, cut or ROI in (x, y, z) order. Scalars remove their axes.

        Physical slices include both limits, as in Bifrost Proto.

        ``uniform`` interpolates the result linearly to evenly spaced samples, as
        many as selected, on every axis (``True``) or on those named (``"xz"``).
        ``get_grid()`` and ``get_x()`` take the same argument for the coordinates.
        ``uniform_z=True`` is the Bifrost Proto name for ``uniform="z"``. Derived
        quantities are always evaluated on the native mesh first.
        """
        snapshot = self._snapshot(snap)
        units = units.lower()
        if center is not None:
            if centered is not None and centered != center:
                raise ValueError("center and centered must agree")
            centered = center
        field = self._canonical(var, snapshot)
        spec = self._spec(field, snapshot)
        location = "center" if centered else spec.location
        moved = location != spec.location
        selection = self._selection(
            location,
            (x, y, z),
            (ix, iy, iz),
            method,
            coord_units,
            uniform_axes(uniform, uniform_z),
        )
        ctx = Evaluation(self, snapshot)
        raw = None if moved else ctx.raw(spec.raw)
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
                ctx.start_tile()
                if raw is not None:
                    values = ctx.maps.field(raw)[box]
                elif moved:
                    values = ctx.centered(field, spec.location, box)
                elif self._is_response(field):
                    values = self._local_response(field, ctx, box)
                else:
                    values = ctx.native(field, location, box)
                values = selection.sample(values, tile, box)
                copy_scaled(values, expanded[tile], factor)
        return destination[()] if out is None and destination.ndim == 0 else destination

    @staticmethod
    def _is_response(name):
        return _RESPONSE.fullmatch(name) is not None

    @property
    def _response_z_start(self):
        minimum = self.config.response_height_min
        if minimum is None:
            return 0
        if self.mesh.dimensions < 3:
            self._notify(
                "response height",
                "response_height_min is measured along Z, which is inactive in this "
                f"{self.mesh.dimensions}D run, so plasma at any height can emit. Set "
                "response_height_min = false to accept it",
            )
            return 0
        # The sign of z needs no length scale, so the default works without one.
        z = self.get_z() if minimum else self.mesh.centers[2]
        return int(np.searchsorted(z, minimum))

    def _local_response(self, field, ctx, box):
        return emissivity(self, field, ctx, box)

    def response_info(self, var):
        """Return the provenance recorded with an instrument response table."""
        return response(self, canonical(var)).metadata.copy()

    integrate_los = _method(integrate_los)
    plot = _method(plot)
    movie = _method(movie)

    def get_var_name(self, var, *, latex=False, snap=None):
        """Get a canonical variable name or its Bifrost-style MathText label."""
        snapshot = self._metadata_snapshot(snap)
        name = self._canonical(var, snapshot)
        if not latex:
            return name
        from .labels import latex_varname, reference_name

        return latex_varname(reference_name(name))

    def get_plot_preset(self, var, *, snap=None, units="solar", los=None):
        """Return the default colormap name and a fresh normalization instance."""
        from .plot_defaults import get_plot_preset

        snapshot = self._metadata_snapshot(snap)
        name = self._canonical(var, snapshot)
        return get_plot_preset(
            self, name, self._spec(name, snapshot), units=units, los=los
        )
