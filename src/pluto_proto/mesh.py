"""Static Cartesian PLUTO meshes in code coordinates."""

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

AXES = "xyz"
_STAGGERED = {
    "center": (),
    "xface": (0,),
    "yface": (1,),
    "zface": (2,),
    "xedge": (1, 2),
    "yedge": (0, 2),
    "zedge": (0, 1),
}


def location_axis(location):
    if location == "center":
        return None
    if location in ("xface", "yface", "zface"):
        return AXES.index(location[0])
    raise ValueError(f"Unknown mesh location {location!r}")


@dataclass(frozen=True)
class CartesianMesh:
    faces: tuple
    centers: tuple
    widths: tuple
    dimensions: int

    @classmethod
    def read(cls, filename):
        path = Path(filename)
        source = path.read_text(encoding="ascii")
        geometry = re.search(
            r"^\s*#\s*GEOMETRY\s*:\s*(\w+)", source, re.MULTILINE | re.IGNORECASE
        )
        dimensions = re.search(
            r"^\s*#\s*DIMENSIONS\s*:\s*(\d+)", source, re.MULTILINE | re.IGNORECASE
        )
        if geometry is None or dimensions is None:
            raise ValueError(
                f"{path}: expected GEOMETRY and DIMENSIONS in the grid header"
            )
        if geometry[1].upper() != "CARTESIAN":
            raise NotImplementedError(f"{path}: {geometry[1]} geometry is unsupported")
        ndim = int(dimensions[1])
        if ndim not in (1, 2, 3):
            raise ValueError(f"{path}: invalid DIMENSIONS {ndim}")

        lines = iter(
            line.split()
            for line in source.splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
        all_faces, all_centers, all_widths = [], [], []
        for axis in AXES:
            try:
                (count,) = next(lines)
                n = int(count)
                if n < 1:
                    raise ValueError("a grid axis must have at least one cell")
                bounds = np.empty((n, 2), dtype=np.float64)
                for index in range(n):
                    number, left, right = next(lines)
                    if int(number) != index + 1:
                        raise ValueError(f"expected cell {index + 1}, got {number}")
                    bounds[index] = float(left), float(right)
            except (StopIteration, ValueError) as error:
                raise ValueError(
                    f"{path}: invalid {axis} grid block: {error}"
                ) from error

            active = AXES.index(axis) < ndim
            width = bounds[:, 1] - bounds[:, 0]
            if (
                not np.all(np.isfinite(bounds))
                or np.any(width < 0)
                or (active and np.any(width == 0))
            ):
                raise ValueError(f"{path}: invalid widths along {axis}")
            if not active and n != 1:
                raise ValueError(f"{path}: inactive {axis} axis has {n} cells")
            if n > 1:
                tolerance = 5e-12 * np.maximum.reduce(
                    (
                        np.abs(bounds[:-1, 1]),
                        np.abs(bounds[1:, 0]),
                        np.minimum(width[:-1], width[1:]),
                    )
                )
                if np.any(np.abs(bounds[:-1, 1] - bounds[1:, 0]) > tolerance):
                    raise ValueError(
                        f"{path}: grid cells along {axis} do not share edges"
                    )
            faces = np.r_[bounds[:, 0], bounds[-1, 1]]
            widths = np.diff(faces)
            if active and np.any(widths <= 0):
                raise ValueError(f"{path}: nonmonotone edges along {axis}")
            centers = faces[:-1] + widths * 0.5
            for entries, field in (
                (all_faces, faces),
                (all_centers, centers),
                (all_widths, widths),
            ):
                field.flags.writeable = False
                entries.append(field)

        if next(lines, None) is not None:
            raise ValueError(f"{path}: unexpected data after third grid block")
        return cls(tuple(all_faces), tuple(all_centers), tuple(all_widths), ndim)

    @property
    def shape(self):
        return tuple(axis.size for axis in self.centers)

    def staggered(self, location):
        """Return the axes sampled at cell faces. Edges ignore inactive axes."""
        if location not in _STAGGERED:
            raise ValueError(f"Unknown mesh location {location!r}")
        return tuple(
            i
            for i in _STAGGERED[location]
            if i < self.dimensions or location.endswith("face")
        )

    def coordinates(self, location):
        staggered = self.staggered(location)
        return tuple(
            self.faces[i] if i in staggered else self.centers[i] for i in range(3)
        )

    def location_shape(self, location):
        return tuple(axis.size for axis in self.coordinates(location))
