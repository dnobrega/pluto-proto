"""PLUTO .dbl/.flt descriptors and read-only Fortran-order maps."""

import re
from dataclasses import dataclass
from math import isfinite, prod
from pathlib import Path

import numpy as np

from ..mesh import AXES

_FACE = re.compile(r"bx([123])s", re.IGNORECASE)
_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.+-]*\Z")


@dataclass(frozen=True)
class Block:
    name: str
    path: Path
    offset: int
    shape: tuple
    dtype: np.dtype
    location: str

    @property
    def nbytes(self):
        return prod(self.shape) * self.dtype.itemsize


@dataclass(frozen=True)
class Snapshot:
    number: int
    time: float
    dt: float
    step: int
    format: str
    blocks: dict
    sizes: dict

    def unavailable(self):
        for path, size in self.sizes.items():
            try:
                actual = path.stat().st_size
            except FileNotFoundError:
                return f"missing {path.name}"
            if actual != size:
                return f"{path.name} has {actual} bytes, expected {size}"
        return None


class BinaryIndex:
    def __init__(self, folder, format, mesh):
        self.folder = folder
        self.format = format
        self.mesh = mesh
        self.descriptor = folder / f"{format}.out"
        self._stamp = None
        self._records = {}

    def records(self):
        stat = self.descriptor.stat()
        stamp = stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns
        if stamp == self._stamp:
            return self._records

        records = {}
        with self.descriptor.open(encoding="ascii") as descriptor:
            for line_number, line in enumerate(descriptor, 1):
                if not line.endswith("\n"):
                    break  # A producer may still be writing this row.
                if not line.partition("#")[0].strip():
                    continue
                try:
                    record = self._parse(line.partition("#")[0].split())
                    previous = records.get(record.number)
                    if previous is not None and previous != record:
                        raise ValueError(
                            f"conflicting rows for snapshot {record.number}"
                        )
                    records[record.number] = record
                except ValueError as error:
                    raise ValueError(
                        f"{self.descriptor}:{line_number}: {error}"
                    ) from error
        self._records, self._stamp = records, stamp
        return records

    def _parse(self, columns):
        if len(columns) < 7:
            raise ValueError("expected a PLUTO snapshot row with at least one field")
        number, time, dt, step, layout, endian, *names = columns
        number, time, dt, step = int(number), float(time), float(dt), int(step)
        if number < 0 or step < 0 or not isfinite(time) or not isfinite(dt) or dt < 0:
            raise ValueError("invalid snapshot number, times or step")
        if layout not in ("single_file", "multiple_files") or endian not in (
            "little",
            "big",
        ):
            raise ValueError(
                f"unsupported binary layout or byte order: {layout} {endian}"
            )

        dtype = np.dtype(
            ("<" if endian == "little" else ">")
            + ("f8" if self.format == "dbl" else "f4")
        )
        blocks, sizes = {}, {}
        for name in names:
            key = name.lower()
            if _NAME.fullmatch(name) is None or key in blocks:
                raise ValueError(f"invalid or repeated field {name!r}")
            face = _FACE.fullmatch(name)
            normal = int(face[1]) - 1 if face else None
            if normal is not None and normal >= self.mesh.dimensions:
                raise ValueError(
                    f"face field {name!r} belongs to an inactive dimension"
                )
            location = "center" if normal is None else AXES[normal] + "face"
            prefix = "data" if layout == "single_file" else name
            path = self.folder / f"{prefix}.{number:04d}.{self.format}"
            block = Block(
                name,
                path,
                sizes.get(path, 0),
                self.mesh.location_shape(location),
                dtype,
                location,
            )
            blocks[key] = block
            sizes[path] = block.offset + block.nbytes
        return Snapshot(number, time, dt, step, self.format, blocks, sizes)


class SnapshotMaps:
    """Keep one mapping per field used during a single public operation."""

    def __init__(self, snapshot):
        self.snapshot = snapshot
        self._maps = {}

    def field(self, name):
        if name not in self._maps:
            block = self.snapshot.blocks[name]
            with block.path.open("rb") as file:
                mapped = np.memmap(
                    file,
                    mode="r",
                    offset=block.offset,
                    shape=block.shape,
                    dtype=block.dtype,
                    order="F",
                )
            self._maps[name] = mapped
        return self._maps[name]
