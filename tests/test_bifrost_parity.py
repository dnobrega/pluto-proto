"""Compare PLUTO Proto with Bifrost Proto on the same analytic run.

Skipped unless bifrost-proto is installed:
pip install git+https://github.com/dnobrega/bifrost-proto.git
"""

import shutil
from pathlib import Path

import numpy as np
import pytest

from pluto_proto import PlutoData, PlutoUnits, RunConfig
from pluto_proto.registry import INSTRUMENTS, QUANTITIES, canonical
from pluto_proto.units import ATOMIC_MASS, BOLTZMANN, PROTON_MASS

pytest.importorskip("bifrost_proto")
plt = pytest.importorskip("matplotlib.pyplot")

from bifrost_proto import BifrostData, UnknownVariableError
from bifrost_proto.labels import latex_varname
from bifrost_proto.plot_defaults import PLOT_PRESETS

plt.switch_backend("Agg")
GAMMA, MU, SIZE = 5.0 / 3.0, 0.6, 10.0
NX, NY, NZ = 24, 20, 28
HEATING = ("qjoule", "qvisc", "qthin", "qspitz", "qrad", "qgenrad")


def fields(snap):
    """Smooth fields, periodic in x and y, as functions of physical x, y, z (Mm)."""
    k, a = 2.0 * np.pi / SIZE, 0.1 * snap
    sin, cos = np.sin, np.cos
    return {
        "rho": lambda x, y, z: (
            2e-8 * (1 + 0.2 * sin(k * x + a) * cos(k * y)) * np.exp(-z / 6)
        ),
        "prs": lambda x, y, z: (
            3e-8 * (1 + 0.1 * cos(k * x) * sin(k * y + a)) * 90 * np.exp(-z / 5)
        ),
        "vx1": lambda x, y, z: 1.5 * sin(k * y + a) * cos(0.3 * z),
        "vx2": lambda x, y, z: cos(k * x) * cos(0.25 * z) + 0.3,
        "vx3": lambda x, y, z: 0.8 * sin(k * x) * cos(k * y) * cos(0.2 * z) + 0.1,
        "Bx1": lambda x, y, z: 2e-4 * (cos(k * y) * np.exp(-0.1 * z) + 0.2),
        "Bx2": lambda x, y, z: 2e-4 * sin(k * x) * np.exp(-0.1 * z),
        "Bx3": lambda x, y, z: 2e-4 * (0.5 * sin(k * x) * cos(k * y) + 1.0),
        "ex": lambda x, y, z: 3e-4 * sin(k * y) * cos(0.2 * z),
        "ey": lambda x, y, z: 2e-4 * cos(k * x) * cos(0.2 * z),
        "ez": lambda x, y, z: 1e-4 * (sin(k * x) * sin(k * y) + 2.0),
        **{
            name: lambda x, y, z, i=i: 1e-9 * (i + 2 + sin(k * x) * cos(k * y))
            for i, name in enumerate(HEATING)
        },
    }


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Write the same run in both native formats, with Z stretched."""
    root = tmp_path_factory.mktemp("parity")
    bifrost, pluto = root / "bifrost", root / "pluto"
    bifrost.mkdir()
    pluto.mkdir()
    dx, dy = SIZE / NX, SIZE / NY
    s = np.linspace(0.0, 1.0, NZ + 1)
    z_edges = -1.0 + 10.0 * np.expm1(s) / np.expm1(1.0)
    z = 0.5 * (z_edges[1:] + z_edges[:-1])
    x, y_native = (np.arange(NX) + 0.5) * dx, (np.arange(NY) + 0.5) * dy
    # Bifrost stores Y and Z reversed, with vector components along them negated.
    z_native, z_faces = -z[::-1], -z_edges[::-1][:-1]
    x_faces, y_faces = x - 0.5 * dx, y_native - 0.5 * dy
    mesh = []
    for centers, faces in ((x, x_faces), (y_native, y_faces), (z_native, z_faces)):
        mesh.append(str(centers.size))
        for values in (centers, faces, *(np.ones_like(centers),) * 2):
            mesh.append(" ".join(f"{value:.9g}" for value in values))
    (bifrost / "mesh.mesh").write_text("\n".join(mesh) + "\n")
    (bifrost / "tabparam.in").write_text(
        "cel=' H He'\nabund='12.0 10.9436'\naweight='1.0073 4.003'\n"
    )
    # Bifrost measures Y from its last native center.
    y_edges = y_native[-1] - np.append(y_faces[::-1] + dy, y_faces[0])
    grid = ["# DIMENSIONS: 3", "# GEOMETRY: CARTESIAN"]
    for edges in (np.arange(NX + 1) * dx, y_edges, z_edges):
        grid.append(str(edges.size - 1))
        grid += [
            f"{i + 1} {edges[i]:.16e} {edges[i + 1]:.16e}"
            for i in range(edges.size - 1)
        ]
    (pluto / "grid.out").write_text("\n".join(grid) + "\n")

    descriptor = []
    for snap in (1, 2, 3):
        functions = fields(snap)

        def native(name, *axes, functions=functions):
            cx, cy, cz = np.meshgrid(*axes, indexing="ij")
            return np.broadcast_to(functions[name](cx, -cy, -cz), cx.shape)

        def physical(name, *axes, functions=functions):
            cx, cy, cz = np.meshgrid(*axes, indexing="ij")
            shifted = cy - y_native[-1]
            return np.broadcast_to(functions[name](cx, shifted, cz), cx.shape)

        center = x, y_native, z_native
        sides = (
            (x_faces, y_native, z_native),
            (x, y_faces, z_native),
            (x, y_native, z_faces),
        )
        edges = (
            (x, y_faces, z_faces),
            (x_faces, y_native, z_faces),
            (x_faces, y_faces, z_native),
        )
        rho, pressure = native("rho", *center), native("prs", *center)
        signs = 1.0, -1.0, -1.0
        blocks = {
            "snap": [
                rho,
                *(
                    sign * native(f"vx{i}", *axes) * native("rho", *axes)
                    for i, (sign, axes) in enumerate(zip(signs, sides), 1)
                ),
                pressure / (GAMMA - 1.0),
                *(
                    sign * native(f"Bx{i}", *axes)
                    for i, (sign, axes) in enumerate(zip(signs, sides), 1)
                ),
            ],
            "aux": [
                pressure,
                pressure / rho * MU * ATOMIC_MASS / BOLTZMANN * 1e12,
                rho * 1e-7 * (0.74 + 0.13) / PROTON_MASS,
                *(
                    sign * native(f"e{axis}", *axes)
                    for axis, sign, axes in zip("xyz", signs, edges)
                ),
                *(native(name, *center) for name in HEATING),
            ],
        }
        for kind, arrays in blocks.items():
            (bifrost / f"run_{snap:03d}.{kind}").write_bytes(
                b"".join(a.astype("<f4").tobytes(order="F") for a in arrays)
            )
        time = 0.6 * snap + 0.12
        (bifrost / f"run_{snap:03d}.idl").write_text(
            f"mx={NX}\nmy={NY}\nmz={NZ}\ndx={dx}\ndy={dy}\ndz=0.3\n"
            "do_mhd=1\ndo_hion=0\ndo_helium=0\n"
            f"aux=' p tg ne ex ey ez {' '.join(HEATING)}'\n"
            "meshfile='mesh.mesh'\ntabinputfile='tabparam.in'\nsnapname='run'\n"
            f"u_l=1e8\nu_t=1e2\nu_r=1e-7\ngamma={GAMMA}\ngrav=-2.74\ntsnap={time}\n"
            "periodic_x=1\nperiodic_y=1\nperiodic_z=0\n"
        )
        y = y_native[-1] - y_native[::-1]
        stored = {name: physical(name, x, y, z) for name in functions}
        for name, axes in (
            ("Bx1", (np.arange(NX + 1) * dx, y, z)),
            ("Bx2", (x, y_edges, z)),
            ("Bx3", (x, y, z_edges)),
        ):
            stored[name + "s"] = physical(name, *axes)
        descriptor.append(
            f"{snap} {time} 1e-3 {snap} single_file little {' '.join(stored)}"
        )
        (pluto / f"data.{snap:04d}.dbl").write_bytes(
            b"".join(a.astype("<f8").tobytes(order="F") for a in stored.values())
        )
    (pluto / "dbl.out").write_text("\n".join(descriptor) + "\n")
    config = RunConfig(
        units=PlutoUnits(1e8, 1e-7, 1e6),
        eos="ideal",
        mu=MU,
        gamma=GAMMA,
        hydrogen_fraction=0.74,
        helium_fraction=0.26,
        periodic=(True, True, False),
        gravity=2.74e4,
    )
    return BifrostData("run", fdir=bifrost), PlutoData(pluto, config=config)


def test_names_units_labels_and_presets(runs):
    bifrost, pluto = runs
    names = bifrost.variables()
    assert set(names) <= QUANTITIES.keys() | set(INSTRUMENTS)
    for alias in bifrost.registry.aliases:
        assert canonical(alias) == bifrost.registry.resolve(alias)
        assert pluto.variables(alias) == bifrost.variables(alias)
    for name in names:
        assert pluto.get_var_name(name) == name
        assert pluto.get_var_name(name, latex=True) == latex_varname(name)
        assert pluto.get_unit_type(name) == bifrost.get_unit_type(name)
        assert pluto.variables(name) == bifrost.variables(name) == [name]
        for units in ("solar", "cgs", "si", "CGS"):
            for latex in (False, True):
                assert pluto.get_units(
                    name, units=units, latex=latex
                ) == bifrost.get_units(name, units=units, latex=latex)
        assert pluto.get_plot_preset(name)[0] == (
            PLOT_PRESETS[name][-1] if name in PLOT_PRESETS else None
        )


def test_values(runs):
    """Agreement is limited by the stencils: second order here, sixth in Bifrost.

    The quantities that nest two derivatives differ the most on this coarse mesh.
    """
    bifrost, pluto = runs
    # div(B) vanishes analytically, so both packages return only truncation errors.
    skipped = {"divb", "absdivb", "ldivb"}
    nested = {"keparb", "taurec3d", "taudif3d"}
    compared = 0
    for name in bifrost.variables():
        try:
            reference = bifrost.get_var(name, 1, centered=True)
        except (KeyError, ValueError, OSError):
            continue  # Needs an EOS table or fields that this run does not have.
        if name in skipped or not pluto.info(name, 1)["available"]:
            continue
        interior = np.s_[:, :, 4:-4]
        expected = np.asarray(reference[interior], dtype=np.float64)
        actual = pluto.get_var(name, 1, dtype="float64", centered=True)[interior]
        error = np.abs(actual - expected)
        valid = np.isfinite(error)
        scale = np.median(np.abs(expected[valid]))
        tolerance = 0.1 if name in nested else 0.04
        assert np.median(error[valid]) <= tolerance * scale, name
        compared += 1
    assert compared > 200


def test_current_on_edges(runs):
    """J and curl B are on the same edges, and PLUTO also has the first Y and Z ones."""
    bifrost, pluto = runs
    for name in ("j_x", "j_y", "j_z", "curlb_z", "absj_x"):
        location = bifrost.get_location(name)
        assert pluto.get_location(name) == location
        indices = []
        grids = (data.get_grid(location=location) for data in runs)
        for expected, actual in zip(*grids):
            nearest = np.abs(actual[:, None] - expected).argmin(axis=0)
            np.testing.assert_allclose(actual[nearest], expected, atol=1e-5)
            indices.append(nearest)
        interior = np.s_[2:-2, 2:-2, 4:-4]
        expected = bifrost.get_var(name, 1)[interior]
        error = np.abs(pluto.get_var(name, 1)[np.ix_(*indices)][interior] - expected)
        assert np.median(error) < 0.02 * np.median(np.abs(expected)), name


def describe(result):
    fig, ax, image = result
    description = {
        "axes": (ax.get_xlabel(), ax.get_ylabel()),
        "titles": (ax.get_title(loc="left"), ax.get_title(loc="right")),
        "colorbar": fig.axes[1].get_xlabel(),
        "artist": type(image),
        "cmap": image.get_cmap().name,
        "norm": type(image.norm),
        "size": tuple(fig.get_size_inches()),
    }
    extent, values = image.get_extent(), np.asarray(image.get_array(), dtype=float)
    plt.close(fig)
    return description, extent, values


@pytest.mark.parametrize(
    "selection",
    [
        {"z": 2.0},
        {"y": 4.1},
        {"x": 3.0, "z": slice(1, 6)},
        {"los": "z"},
        {"los": "x"},
    ],
    ids=str,
)
@pytest.mark.parametrize("units", [None, "cgs", "si"])
def test_figures(runs, selection, units):
    options = dict(selection) if units is None else {**selection, "units": units}
    for name in ("tg", "r", "pg", "beta", "modj", "theta_jb", "ek", "lcurlb", "aia193"):
        (expected, extent, reference), (actual, same_extent, values) = (
            describe(data.plot(name, 1, **options)) for data in runs
        )
        assert actual == expected
        np.testing.assert_allclose(same_extent, extent, atol=1e-5)
        assert values.shape == reference.shape
        error = np.median(np.abs(values - reference))
        assert error <= 0.04 * np.median(np.abs(reference)) + 1e-30, name


def test_file_names(runs):
    """Default names and a bare filename resolve to the same relative paths."""
    region = {"x": slice(1, 5)}
    for name, options in (
        ("tg", {"z": 2}),
        ("divb", {"z": 2.0, **region}),
        ("lf_z", {"y": 4, "z": slice(None, 6)}),
        ("bz", {"z": 0.004}),
        ("tg", {"los": "z"}),
        ("tg", {"los": "x", **region, "y": slice(2, 5)}),
        ("tg", {"z": 2, "png": "map.png"}),
        ("tg", {"z": 2, "png": "figures/map.png"}),
    ):
        for data in runs:
            data.plot(name, 1, **{"png": True, "dpi": 40, **options})
    plt.close("all")
    if shutil.which("ffmpeg"):
        for snapshots, options in (
            ([1, 2, 3], {"z": 2}),
            ([1, 3], {"z": 2, **region}),
            ([2], {"los": "y"}),
            (1, {"scan": "z", "every": 9}),
            (1, {"scan": "z", "every": 9, **region}),
            (1, {"scan": "x", "every": 9, "z": slice(0, 5)}),
        ):
            for data in runs:
                data.movie("tg", snapshots, **options, dpi=40, progress=False)
    expected, actual = (
        sorted(
            path.relative_to(data.fdir).as_posix()
            for suffix in ("png", "mp4")
            for path in Path(data.fdir).rglob(f"*.{suffix}")
        )
        for data in runs
    )
    assert actual == expected and len(actual) >= 8


def test_uniform_z(runs):
    for options in (
        {},
        {"y": 4.1},
        {"x": 3.0, "y": 2.0, "z": slice(1, 6)},
        {"iz": slice(2, 25, 3)},
    ):
        expected, actual = (
            data.get_var("tg", 1, uniform_z=True, **options) for data in runs
        )
        np.testing.assert_allclose(actual, expected, rtol=2e-5)
    region = {"z": slice(1, 6), "uniform_z": True}
    for method in ("get_z", "get_zf", "get_dz1d", "get_dz"):
        expected, actual = (getattr(data, method)(**region) for data in runs)
        np.testing.assert_allclose(actual, expected, rtol=1e-5)
    for expected, actual in zip(*(data.get_grid(**region) for data in runs)):
        np.testing.assert_allclose(actual, expected, atol=2e-6)


def test_registered_stored_field(runs):
    """The same call registers a stored field in both packages."""
    results = []
    for data in runs:
        data.register_variable(
            "heating",
            storage_name="qjoule",
            location="center",
            unit_type="energy_rate_density",
            description="Heating.",
            aliases=("qh",),
        )
        info = data.info("qh", 1)
        keys = ("name", "aliases", "description", "location", "unit_type", "units")
        results.append([info[key] for key in (*keys, "available")])
        fig, *_ = data.plot("heating", 1, z=2.0)
        results[-1].append(fig.axes[1].get_xlabel())
        plt.close(fig)
    assert results[0] == results[1]
    expected, actual = (data.get_var("heating", 1) for data in runs)
    np.testing.assert_allclose(actual, expected, rtol=1e-6)


def test_physical_selection(runs):
    for limits in ((3, 7), (None, 5), (11, None), (9, 4)):
        shapes = []
        for data in runs:
            # Limits on a sample are included. The two meshes differ by rounding.
            x = data.get_x()
            section = slice(*(None if i is None else float(x[i]) for i in limits))
            shapes.append(data.get_var("tg", 1, x=section).shape)
        assert shapes[0] == shapes[1]
    for data in runs:
        for selector in (99.0, slice(3.0, 3.01)):
            with pytest.raises(ValueError):
                data.get_var("tg", 1, x=selector)


def test_errors_have_the_same_type(runs):
    from pluto_proto import UnknownVariableError as PlutoUnknownVariableError

    with pytest.raises(UnknownVariableError):
        runs[0].get_var("nope", 1)
    with pytest.raises(PlutoUnknownVariableError):
        runs[1].get_var("nope", 1)
    assert issubclass(PlutoUnknownVariableError, ValueError)
