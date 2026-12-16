import json
import shutil
import stat
from dataclasses import replace
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

from pluto_proto import PlutoData, PlutoUnits, RunConfig
from pluto_proto.registry import INSTRUMENTS
from pluto_proto.units import ATOMIC_MASS, BOLTZMANN, PROTON_MASS

EDGES = tuple(
    np.array(axis)
    for axis in ((-2.0, -1.6, 0.0, 2.0, 4.0), (0.0, 1.0, 1.5, 5.0), (0.0, 0.3, 5.0))
)
CONFIG = RunConfig(
    units=PlutoUnits(length=1e8, density=1e-14, velocity=1e6),
    eos="ideal",
    mu=0.60,
    gamma=5.0 / 3.0,
    hydrogen_fraction=0.74,
    helium_fraction=0.26,
)
KELVIN = CONFIG.mu * ATOMIC_MASS / BOLTZMANN * CONFIG.units.velocity**2


def write_grid(path, edges, dimensions):
    grid = [f"# DIMENSIONS: {dimensions}", "# GEOMETRY: CARTESIAN"]
    for axis in edges:
        grid.append(str(len(axis) - 1))
        grid.extend(
            f"{i} {a:.16e} {b:.16e}" for i, (a, b) in enumerate(pairwise(axis), 1)
        )
    (path / "grid.out").write_text("\n".join(grid) + "\n")


def write_snapshot(
    path, fields, *, snapshot=7, fmt="dbl", endian="little", layout="single_file"
):
    dtype = ("<" if endian == "little" else ">") + ("f8" if fmt == "dbl" else "f4")
    with (path / f"{fmt}.out").open("a") as descriptor:
        descriptor.write(
            f"{snapshot} 0.12 2e-7 209824 {layout} {endian} " + " ".join(fields) + "\n"
        )
    payloads = {
        name: np.asarray(data, dtype=dtype).ravel(order="F").tobytes()
        for name, data in fields.items()
    }
    if layout == "single_file":
        (path / f"data.{snapshot:04d}.{fmt}").write_bytes(b"".join(payloads.values()))
    else:
        for name, payload in payloads.items():
            (path / f"{name}.{snapshot:04d}.{fmt}").write_bytes(payload)


def rectangular_fields(edges=EDGES):
    centers = tuple((axis[1:] + axis[:-1]) * 0.5 for axis in edges)
    shape = tuple(p.size for p in centers)
    x, y, z = np.meshgrid(*centers, indexing="ij")
    rho = 1.0 + 0.03 * x + 0.08 * y + 0.02 * z
    temp = 1e6 + x * 1e4 + y * 4e4 + z * 2e3
    # Put staggered fields between centered fields to check all offsets.
    fields = {
        "Bx2s": np.broadcast_to(
            3.0 * z[:, :1, :] - edges[1][None, :, None],
            (shape[0], shape[1] + 1, shape[2]),
        ),
        "rho": rho,
        "Bx1": x + 2.0 * y,
        "vx1": x + 2.0 * y,
        "Bx1s": edges[0][:, None, None] + 2.0 * y[:1, :, :],
        "prs": rho * temp / KELVIN,
        "Bx3": 4.0 * x,
        "vx2": 3.0 * z - y,
        "Bx3s": np.broadcast_to(4.0 * x[:, :, :1], (shape[0], shape[1], shape[2] + 1)),
        "vx3": 4.0 * x,
        "Bx2": 3.0 * z - y,
        "tr1": 100.0 * x + 10.0 * y + z,
    }
    return fields, centers, temp


@pytest.mark.parametrize(
    "fmt,endian,layout",
    [
        ("dbl", "little", "single_file"),
        ("dbl", "big", "multiple_files"),
        ("flt", "big", "single_file"),
        ("flt", "little", "multiple_files"),
    ],
)
def test_native_reader(tmp_path, fmt, endian, layout):
    fields, centers, temperature = rectangular_fields()
    if fmt == "flt":
        fields = {k: v for k, v in fields.items() if k not in ("Bx1s", "Bx2s", "Bx3s")}
    write_grid(tmp_path, EDGES, 3)
    write_snapshot(tmp_path, fields, fmt=fmt, endian=endian, layout=layout)
    dd = PlutoData(tmp_path, config=CONFIG)
    assert dd.snaps == [7]
    assert dd.get_t(7) == 12.0
    np.testing.assert_array_equal(dd.get_x(), centers[0])
    np.testing.assert_array_equal(dd.get_yf(), EDGES[1])
    rho = dd.get_var(
        "rho", 7, units="code", ix=slice(None, None, -1), iy=1, dtype="native"
    )
    assert not rho.flags.writeable
    assert rho.dtype.itemsize == (8 if fmt == "dbl" else 4)
    np.testing.assert_array_equal(rho, fields["rho"][::-1, 1, :].astype(rho.dtype))
    values = dd.get_var("tg", 7, ix=[3, 0, 3], iy=1)
    assert values.dtype == np.float32
    np.testing.assert_allclose(values, temperature[[3, 0, 3], 1, :], rtol=2e-7)
    cube = dd.get_var("tr1", 7, units="code", ix=[1, 3], iy=[2, 0], iz=[1, 0])
    np.testing.assert_allclose(cube, fields["tr1"][np.ix_([1, 3], [2, 0], [1, 0])])
    out = np.empty((1, 1), dtype=np.float64)
    returned = dd.get_var(
        "tg", 7, ix=slice(0, 1), iy=1, iz=slice(0, 1), dtype="float64", out=out
    )
    assert returned is out
    np.testing.assert_allclose(out, temperature[:1, 1, :1], rtol=2e-7)
    assert dd.info("rho", 7)["source"] == "rho"
    if fmt == "dbl":
        np.testing.assert_allclose(
            dd.get_var("Bx1s", 7, units="code"), fields["Bx1s"], rtol=1e-7
        )
        np.testing.assert_allclose(
            dd.get_var("Bx1s", 7, units="code", centered=True), fields["Bx1"], rtol=1e-7
        )


def test_incomplete_files_and_descriptor_refresh(tmp_path):
    write_grid(tmp_path, EDGES, 3)
    fields, _, _ = rectangular_fields()
    write_snapshot(tmp_path, fields, snapshot=3)
    (tmp_path / "data.0003.dbl").write_bytes(b"bad")
    write_snapshot(tmp_path, fields, snapshot=7)
    dd = PlutoData(tmp_path, config=CONFIG)
    assert dd.snaps == [7]
    assert dd.announced_snaps == [3, 7]
    with pytest.raises(OSError, match="incomplete"):
        dd.get_var("r", 3, units="code")
    with (tmp_path / "dbl.out").open("a") as out:
        out.write("8 0.2")
    assert dd.announced_snaps == [3, 7]
    with (tmp_path / "dbl.out").open("a") as out:
        out.write(" 0.01 999 single_file little rho\n")
    assert dd.announced_snaps == [3, 7, 8]
    assert dd.snaps == [7]
    with (tmp_path / "dbl.out").open("a") as out:
        out.write("7 0.25 0.01 999 single_file little rho\n")
    with pytest.raises(ValueError, match="conflicting rows"):
        _ = dd.snaps


def test_static_mesh_derivatives_and_faces(tmp_path):
    fields, centers, _ = rectangular_fields()
    # Deliberately omit the centered copy to exercise the face reconstruction.
    del fields["Bx1"]
    write_grid(tmp_path, EDGES, 3)
    write_snapshot(tmp_path, fields)
    data = PlutoData(tmp_path, config=CONFIG, memory_mib=0.001)
    np.testing.assert_allclose(data.get_var("divb", 7, units="code"), 0.0, atol=3e-15)
    np.testing.assert_allclose(
        data.get_var("divb_center", 7, units="code"), 0.0, atol=1e-14
    )
    np.testing.assert_allclose(data.get_var("divu", 7, units="code"), 0.0, atol=1e-14)
    for axis, expected in zip("xyz", (-3.0, -4.0, -2.0)):
        np.testing.assert_allclose(
            data.get_var(f"curlb_{axis}", 7, units="code"), expected
        )
        np.testing.assert_allclose(
            data.get_var(f"vort_{axis}", 7, units="code"), expected
        )
    vorticity = data.get_var(
        "vorticity", 7, ix=0, iy=[2, 0], z=1.0, method="linear", units="code"
    )
    assert vorticity.shape == (2,)
    np.testing.assert_allclose(vorticity, np.sqrt(29.0))
    assert data.info("b_x", 7)["source"] == "centered from Bx1s"
    np.testing.assert_allclose(
        data.get_var("tg", 7, x=1.0, y=1.1, z=2.0, method="linear"),
        1e6 + 1e4 + 1.1 * 4e4 + 2.0 * 2e3,
    )
    np.testing.assert_allclose(
        data.get_var("tg", 7, x=centers[0][0], iy=0, iz=0),
        data.get_var("tg", 7, ix=0, iy=0, iz=0),
    )


def test_one_dimensional_periodic_halo(tmp_path):
    nodes = np.linspace(0.0, 2.0 * np.pi, 65)
    nodes += 0.1 * np.sin(nodes)
    edges = nodes, np.array([0.0, 0.0]), np.array([0.0, 0.0])
    centers = (nodes[1:] + nodes[:-1]) * 0.5
    field = np.sin(centers)[:, None, None]
    write_grid(tmp_path, edges, 1)
    write_snapshot(tmp_path, {"vx1": field, "Bx1s": (np.ones(65) * 2.0)[:, None, None]})
    dd = PlutoData(
        tmp_path,
        config=replace(CONFIG, periodic=(True, False, False)),
        memory_mib=0.001,
    )
    full = dd.get_var("divu", 7, units="code")
    np.testing.assert_allclose(full[:, 0, 0], np.cos(centers), atol=0.003)
    np.testing.assert_array_equal(
        dd.get_var("divu", 7, ix=[63, 0], units="code"), full[[63, 0]]
    )
    np.testing.assert_array_equal(
        dd.get_var("divb_ct", 7, units="code"), np.zeros_like(full)
    )


def test_ct_casts_after_subtracting_native_faces(tmp_path):
    fields, _, _ = rectangular_fields()
    for name in ("Bx1s", "Bx2s", "Bx3s"):
        fields[name] = 1e6 + 0.1 * fields[name]
    write_grid(tmp_path, EDGES, 3)
    write_snapshot(tmp_path, fields)
    data = PlutoData(tmp_path, config=CONFIG)
    double = data.get_var("divb_ct", 7, dtype="float64", units="code")
    visual = data.get_var("divb_ct", 7, units="code")
    assert visual.dtype == np.float32
    np.testing.assert_array_equal(visual, double.astype(np.float32))
    assert np.max(np.abs(double)) < 1e-9
    rounded = np.zeros_like(double)
    for axis, name in enumerate(("Bx1s", "Bx2s", "Bx3s")):
        shape = [1, 1, 1]
        shape[axis] = -1
        rounded += np.diff(fields[name].astype(np.float32), axis=axis) / np.diff(
            EDGES[axis]
        ).reshape(shape)
    assert np.max(np.abs(rounded)) > 1e-3


def test_cgs_storage_and_missing_units(tmp_path):
    edges = (EDGES[0], EDGES[1], np.array([0.0, 0.0]))
    write_grid(tmp_path, edges, 2)
    rho = np.full((4, 3, 1), 2e-14)
    temperature = 1.3e6
    pressure = rho * temperature * BOLTZMANN / (0.6 * ATOMIC_MASS)
    write_snapshot(tmp_path, {"rho": rho, "prs": pressure}, fmt="flt")
    dd = PlutoData(
        tmp_path, config=RunConfig(eos="ideal", mu=0.6, storage_units={"flt": "cgs"})
    )
    np.testing.assert_allclose(dd.get_var("tg", 7), temperature)
    np.testing.assert_allclose(dd.get_var("rho", 7, units="si"), rho * 1e3)
    with pytest.raises(ValueError, match="Missing CGS unit scale"):
        dd.get_x()
    with pytest.raises(ValueError, match="requires native CT faces"):
        dd.get_var("divb_ct", 7, units="code")


def aia_tables(path):
    logne, logt = np.array([7.5, 9.5, 12.5]), np.array([4.0, 5.0, 6.3, 8.0])
    for name, value in (("aia94", 2.0e-25), ("aia193", 3.0e-25)):
        folder = path / name
        folder.mkdir(parents=True)
        np.save(folder / "logne.npy", logne)
        np.save(folder / "logt.npy", logt)
        np.save(folder / "table.npy", np.full((logne.size, logt.size), value))
        (folder / "metadata.json").write_text(json.dumps({"fill_value": 0.0}))


@pytest.mark.parametrize("axis", range(3))
def test_los_intersection_and_responses(tmp_path, axis):
    fields, _, _ = rectangular_fields()
    write_grid(tmp_path, EDGES, 3)
    write_snapshot(tmp_path, fields)
    tables = tmp_path / "responses"
    aia_tables(tables)
    dd = PlutoData(
        tmp_path, config=replace(CONFIG, response_dir=tables), memory_mib=0.006
    )
    los = "xyz"[axis]
    low, high = EDGES[axis][0] + 0.1, EDGES[axis][-1] - 0.2
    widths = np.maximum(
        0.0, np.minimum(EDGES[axis][1:], high) - np.maximum(EDGES[axis][:-1], low)
    )
    args = {"los": los, "bounds": (low, high), "engine": "numpy"}
    column = np.tensordot(
        fields["rho"] * CONFIG.units.density, widths * 1e8, axes=(axis, 0)
    )
    np.testing.assert_allclose(dd.integrate_los("rho", 7, **args), column, rtol=1e-14)
    rho_cgs = fields["rho"] * CONFIG.units.density
    reference = np.tensordot(
        (rho_cgs / PROTON_MASS) ** 2 * 0.87 * 0.74, widths * 1e8, axes=(axis, 0)
    )
    emission = dd.integrate_los(["aia94", "aia193"], 7, **args)
    for name, value in (("aia94", 2e-25), ("aia193", 3e-25)):
        np.testing.assert_allclose(emission[name], reference * value, rtol=1e-14)
    assert "aia94" in dd.variables()
    assert dd.response_info("aia94")["fill_value"] == 0.0
    if axis == 1:
        pytest.importorskip("numba")
        args["engine"] = "numba"
        np.testing.assert_allclose(
            dd.integrate_los("aia94", 7, **args), reference * 2e-25, rtol=1e-14
        )


def test_bundled_instrument_responses(tmp_path):
    write_grid(tmp_path, EDGES, 3)
    write_snapshot(tmp_path, rectangular_fields()[0])
    dd = PlutoData(tmp_path, config=CONFIG)
    assert set(INSTRUMENTS) <= set(dd.variables())
    for channel in INSTRUMENTS:
        metadata = dd.response_info(channel)
        assert metadata["name"] == channel
        assert len(metadata["source_sha256"]) == 64
        emissivity = dd.get_var(channel, 7, iz=0)
        assert emissivity.dtype == np.float32
        assert np.all(np.isfinite(emissivity))
        assert emissivity.max() > 0.0


def test_coordinate_selectors_and_nonuniform_spacing(tmp_path):
    fields, centers, _ = rectangular_fields()
    write_grid(tmp_path, EDGES, 3)
    write_snapshot(tmp_path, fields)
    dd = PlutoData(tmp_path, config=CONFIG)
    x, y, z = dd.get_grid(ix=[2, 0], y=0.875, iz=slice(None, None, -1), method="linear")
    np.testing.assert_array_equal(x, centers[0][[2, 0]])
    assert y == 0.875
    np.testing.assert_array_equal(z, centers[2][::-1])
    assert dd.get_x(x=1.0e8, coord_units="cgs", units="cgs") == 1.0e8
    np.testing.assert_array_equal(dd.get_zf(iz=[-1, 0]), EDGES[2][[-1, 0]])
    for axis, name in enumerate("xyz"):
        local = getattr(dd, f"get_d{name}1d")
        mean = getattr(dd, f"get_d{name}")
        np.testing.assert_allclose(local(), np.gradient(centers[axis]))
        np.testing.assert_array_equal(local(cell_width=True), np.diff(EDGES[axis]))
        assert mean(cell_width=True) == np.mean(np.diff(EDGES[axis]))
    with pytest.raises(ValueError, match="either physical coordinates or indices"):
        dd.get_x(x=0.0, ix=0)
    np.testing.assert_array_equal(
        dd.get_var("bx1s", 7, center=True), dd.get_var("bx1s", 7, centered=True)
    )
    with pytest.raises(ValueError, match="must agree"):
        dd.get_var("bx1s", 7, center=True, centered=False)


@pytest.mark.parametrize("engine", ["numpy", "numba"])
def test_response_height_mask(tmp_path, engine):
    if engine == "numba":
        pytest.importorskip("numba")
    z_edges = np.array([-3.0, -1.0, -0.5, 0.5, 1.0, 3.0, 4.0])
    edges = (*EDGES[:2], z_edges)
    write_grid(tmp_path, edges, 3)
    write_snapshot(tmp_path, rectangular_fields(edges)[0])
    tables = tmp_path / "responses"
    aia_tables(tables)
    config = replace(
        CONFIG, units=replace(CONFIG.units, length=2e8), response_dir=tables
    )
    unmasked = PlutoData(tmp_path, config=replace(config, response_height_min=None))
    surface = PlutoData(tmp_path, config=config)  # Cells below z = 0 by default.
    local = surface.get_var("aia193", 7, units="cgs", dtype="f8")
    expected = unmasked.get_var("aia193", 7, units="cgs", dtype="f8")
    expected[:, :, surface.get_z() < 0.0] = 0.0
    np.testing.assert_array_equal(local, expected)
    dd = PlutoData(
        tmp_path, config=replace(config, response_height_min=1.5), memory_mib=0.006
    )
    assert dd.get_z()[3] == 1.5
    names = ("aia94", "aia193", "rho")
    fields = {
        name: unmasked.get_var(name, 7, units="cgs", dtype="f8") for name in names
    }
    for name in names[:2]:
        fields[name][:, :, :3] = 0.0
        np.testing.assert_array_equal(
            dd.get_var(name, 7, dtype="f8", iz=slice(None, None, 2)),
            fields[name][:, :, ::2],
        )
        np.testing.assert_array_equal(dd.get_var(name, 7, iz=2), 0.0)
        np.testing.assert_allclose(dd.get_var(name, 7, iz=3), fields[name][:, :, 3])

    region = (slice(1, None), slice(1, None))
    for axis, los in enumerate("xyz"):
        low, high = (edges[axis][0] + 0.1) * 2, (edges[axis][-1] - 0.2) * 2
        widths = np.maximum(
            0.0,
            np.minimum(edges[axis][1:], high / 2)
            - np.maximum(edges[axis][:-1], low / 2),
        )
        actual = dd.integrate_los(
            names, 7, los=los, bounds=(low, high), region=region, engine=engine
        )
        for name in names:
            expected = np.tensordot(fields[name], widths * 2e8, axes=(axis, 0))
            np.testing.assert_allclose(actual[name], expected[region], rtol=1e-13)


def test_plot_interpolates_stretched_axes_for_imshow(tmp_path):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.image import AxesImage

    fields, centers, _ = rectangular_fields()
    write_grid(tmp_path, EDGES, 3)
    write_snapshot(tmp_path, fields)
    dd = PlutoData(tmp_path, config=CONFIG)
    # rho is linear in x and y, so interpolation must reproduce it exactly.
    fig, _, image = dd.plot("rho", 7, iz=0, units="code", png=True)
    x, y = (np.linspace(axis[0], axis[-1], axis.size) for axis in centers[:2])
    half_x, half_y = (x[1] - x[0]) / 2, (y[1] - y[0]) / 2
    try:
        assert isinstance(image, AxesImage)
        expected = 1.0 + 0.03 * x[:, None] + 0.08 * y + 0.02 * centers[2][0]
        np.testing.assert_allclose(image.get_array(), expected.T, rtol=1e-6)
        np.testing.assert_allclose(
            image.get_extent(),
            (x[0] - half_x, x[-1] + half_x, y[0] - half_y, y[-1] + half_y),
        )
        assert (tmp_path / "plots" / "rho_0007_XY_iz=0.png").is_file()
    finally:
        plt.close(fig)


def test_output_folder_uses_run_metadata(tmp_path):
    output = tmp_path / "output"
    output.mkdir()
    write_grid(output, EDGES, 3)
    write_snapshot(output, rectangular_fields()[0])
    # Latin-1 comments are common in older problem directories.
    (tmp_path / "definitions.h").write_bytes(
        """/* versi\xf3n */
#define  EOS            IDEAL
#define  UNIT_LENGTH    1.e8   /* cm */
#define  UNIT_DENSITY   (1.e-14)
#define  UNIT_VELOCITY  1.e6   // cm/s
""".encode("latin-1")
    )
    (tmp_path / "pluto.ini").write_text(
        "[Boundary]\nX1-beg periodic\nX1-end periodic\n"
    )
    for folder in (tmp_path, output):
        dd = PlutoData(folder)
        assert dd.config.units == CONFIG.units
        assert dd.config.eos == "ideal"
        assert dd.config.periodic == (True, False, False)


@pytest.mark.parametrize(
    "source",
    [
        "#define UNIT_LENGTH (1.e8 * 2.5)",
        "#define UNIT_LENGTH 1.e8 * 2.5",
        "#define UNIT_LENGTH (CONST_mp*1.e9)",
        "/*\n#define UNIT_LENGTH 1.e8\n*/",
        "#if HIGH\n#define UNIT_LENGTH 1.e8\n#else\n#define UNIT_LENGTH 1.e9\n#endif",
    ],
)
def test_ambiguous_unit_macros_are_not_guessed(tmp_path, source):
    (tmp_path / "definitions.h").write_text(source + "\n")
    assert RunConfig.load(tmp_path, None).units.length is None


def test_synthesis_mask_defaults_and_opt_out(tmp_path):
    default = RunConfig.load(tmp_path, None)
    assert default.response_temperature_min == 1e4
    assert default.response_height_min == 0.0
    (tmp_path / "pluto-proto.toml").write_text(
        "response_temperature_min = false\nresponse_height_min = false\n"
    )
    disabled = RunConfig.load(tmp_path, None)
    assert disabled.response_temperature_min is None
    assert disabled.response_height_min is None


@pytest.mark.parametrize("length", [7e7, 2.5e8, 6.96e10])
def test_physical_slices_survive_the_unit_round_trip(tmp_path, length):
    edges = np.linspace(0.0, 6.4, 65), np.array([0.0, 1.0]), np.array([0.0, 1.0])
    write_grid(tmp_path, edges, 1)
    write_snapshot(tmp_path, {"rho": np.arange(64.0)[:, None, None]})
    dd = PlutoData(
        tmp_path, config=replace(CONFIG, units=PlutoUnits(length, 1e-14, 1e6))
    )
    x = dd.get_x()
    for i in range(60):
        rho = dd.get_var("rho", 7, x=slice(x[i], x[i + 3]), iy=0, iz=0, units="code")
        np.testing.assert_array_equal(rho, [i, i + 1, i + 2, i + 3])
        after = np.nextafter(x[i], np.inf)
        partial = dd.get_var(
            "rho", 7, x=slice(after, x[i + 3]), iy=0, iz=0, units="code"
        )
        np.testing.assert_array_equal(partial, [i + 1, i + 2, i + 3])
    for section in (slice(3.01, 3.02), slice(99.0, 100.0)):
        with pytest.raises(ValueError, match="selects no grid points"):
            dd.get_x(x=section, coord_units="code")
    reversed_limits = dd.get_x(x=slice(5.0, 3.0), coord_units="code")
    np.testing.assert_array_equal(
        reversed_limits, dd.get_x(x=slice(3.0, 5.0), coord_units="code")
    )
    with pytest.raises(ValueError, match="outside the grid edges"):
        dd.get_x(x=99.0, coord_units="code")


def test_strided_cuts_match_the_full_cube(tmp_path):
    rng = np.random.default_rng(3)
    edges = tuple(np.r_[0.0, np.cumsum(rng.uniform(0.2, 1.0, n))] for n in (9, 8, 7))
    fields = {
        name: rng.uniform(0.5, 2.0, (9, 8, 7))
        for name in ("rho", "prs", "vx1", "vx2", "vx3", "Bx1", "Bx2", "Bx3")
    }
    for axis, name in enumerate(("Bx1s", "Bx2s", "Bx3s")):
        fields[name] = rng.uniform(
            -1.0, 1.0, tuple(n + (i == axis) for i, n in enumerate((9, 8, 7)))
        )
    write_grid(tmp_path, edges, 3)
    write_snapshot(tmp_path, fields)
    cut = slice(1, None, 3), slice(None, None, 2), slice(None, None, -2)
    for periodic in (False, True):
        dd = PlutoData(
            tmp_path, config=replace(CONFIG, periodic=(periodic,) * 3), memory_mib=0.005
        )
        for name in ("tg", "va", "divb_ct", "divu", "vorticity", "jxb_y"):
            full = dd.get_var(name, 7, dtype="float64")
            for iz in (cut[2], slice(2, None, 2)):
                part = dd.get_var(name, 7, ix=cut[0], iy=cut[1], iz=iz, dtype="float64")
                np.testing.assert_allclose(
                    part, full[cut[0], cut[1], iz], rtol=1e-13, atol=1e-20
                )
        face = dd.get_var(
            "b_y_face", 7, centered=True, iy=slice(1, None, 3), dtype="float64"
        )
        np.testing.assert_array_equal(
            face, dd.get_var("b_y_face", 7, centered=True, dtype="float64")[:, 1::3]
        )


def test_two_periodic_cells_have_no_gradient(tmp_path):
    write_grid(
        tmp_path,
        (np.array([0.0, 0.3, 1.0]), np.array([0.0, 1.0]), np.array([0.0, 1.0])),
        1,
    )
    write_snapshot(tmp_path, {"vx1": np.array([1.0, 3.0])[:, None, None]})
    dd = PlutoData(tmp_path, config=replace(CONFIG, periodic=(True, False, False)))
    np.testing.assert_array_equal(dd.get_var("divu", 7), 0.0)


@pytest.mark.parametrize("fmt", ["dbl", "flt"])
def test_numba_reads_big_endian_stored_temperature(tmp_path, fmt):
    pytest.importorskip("numba")
    fields, _, temperature = rectangular_fields()
    write_grid(tmp_path, EDGES, 3)
    write_snapshot(
        tmp_path,
        {
            "rho": fields["rho"],
            "tg": temperature,
            "ne": fields["rho"] * 1e9,
            "nh": fields["rho"] * 0.8e9,
        },
        fmt=fmt,
        endian="big",
    )
    root = tmp_path / "responses"
    aia_tables(root)
    table_path = root / "aia193" / "table.npy"
    table = np.load(table_path)
    np.save(table_path, table * np.arange(1, table.size + 1).reshape(table.shape))
    dd = PlutoData(
        tmp_path, config=replace(CONFIG, response_dir=tmp_path / "responses")
    )
    expected = dd.integrate_los("aia193", 7, engine="numpy")
    assert expected.min() > 0.0
    np.testing.assert_allclose(
        dd.integrate_los("aia193", 7, engine="numba"), expected, rtol=1e-12
    )


def test_maps_info_and_coordinates_are_independent(tmp_path):
    write_grid(tmp_path, EDGES, 3)
    write_snapshot(tmp_path, rectangular_fields()[0])
    dd = PlutoData(tmp_path, config=CONFIG)
    maps = dd.integrate_los(["rho", "prs"], 7)
    assert all(
        image.flags.f_contiguous and image.base is None for image in maps.values()
    )
    assert dd.info("tr1", 7)["units"] == "code"
    with pytest.raises(ValueError, match="units of 'tr1' are unknown"):
        dd.info("tr1", 7, units="solar")
    dd.get_x()[:] = 0.0
    np.testing.assert_array_equal(dd.get_xf(), EDGES[0])
    assert dd.get_x()[0] != 0.0


def test_bifrost_style_metadata_and_keyword_search(tmp_path):
    write_grid(tmp_path, EDGES, 3)
    write_snapshot(tmp_path, rectangular_fields()[0])
    dd = PlutoData(tmp_path, config=CONFIG)
    info = dd.info("absdivu")
    assert info["description"] == "Absolute value of divu. Velocity divergence, div(u)."
    assert info["aliases"] == []
    assert info["unit_type"] == dd.get_unit_type("absdivu") == "inverse_time"
    assert info["units"] == "s^-1"
    assert dd.info("absdivu", latex=True)["units"] == "s$^{-1}$"
    assert "absdivu" in dd.variables("  VELOCITY DIVERGENCE ")
    assert "absdivu" in dd.variables("inverse_time")
    assert "modj" in dd.variables("electric current density")
    assert "tauqspitz" in dd.variables("Spitzer thermal conduction")
    assert "taurec3d" in dd.variables("reconnection time")
    assert "b_x" in dd.variables("bx1")
    assert "bx1" in dd.info("b_x")["aliases"]
    assert dd.info("aia193")["unit_type"] == "instrument_emissivity"


def test_png_names_and_permissions(tmp_path):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    write_grid(tmp_path, EDGES, 3)
    write_snapshot(tmp_path, rectangular_fields()[0])
    dd = PlutoData(tmp_path, config=CONFIG)
    try:
        dd.plot("rho", 7, los="z", png=True)
        dd.plot("rho", 7, los="z", bounds=(0.0, 1.0), png=True)
        with pytest.raises(FileExistsError):
            dd.plot("rho", 7, los="z", png=True)
        dd.plot("rho", 7, los="z", png=True, overwrite=True)
    finally:
        plt.close("all")
    files = sorted((tmp_path / "plots").iterdir())
    assert [file.name for file in files] == [
        "rho_0007_XY_los=z.png",
        "rho_0007_XY_los=z_z=0.00-1.00.png",
    ]
    reference = tmp_path / "reference"
    reference.touch()
    modes = {stat.S_IMODE(file.stat().st_mode) for file in (*files, reference)}
    assert len(modes) == 1


def test_png_target_appears_only_after_save_completes(tmp_path):
    from pluto_proto.plot_naming import publish

    destination = tmp_path / "map.png"

    with (
        pytest.raises(FileExistsError) as caught,
        publish(destination, overwrite=False) as scratch,
    ):
        assert not destination.exists()
        scratch.write_bytes(b"complete plot")
        destination.write_bytes(b"concurrent plot")
    # Neither file is lost, and the error says where the new one is.
    assert destination.read_bytes() == b"concurrent plot"
    assert scratch.read_bytes() == b"complete plot"
    assert str(scratch) in caught.value.__notes__[0]


def test_files_are_published_without_hard_links(tmp_path, monkeypatch):
    from pluto_proto.plot_naming import publish

    def unsupported(self, target):
        raise OSError(95, "Operation not supported")

    monkeypatch.setattr(Path, "hardlink_to", unsupported)
    destination = tmp_path / "plots" / "map.png"
    with publish(destination, overwrite=False) as scratch:
        scratch.write_bytes(b"first")
    assert destination.read_bytes() == b"first"
    with pytest.raises(FileExistsError), publish(destination, overwrite=False):
        pass
    with publish(destination, overwrite=True) as scratch:
        scratch.write_bytes(b"second")
    assert destination.read_bytes() == b"second"
    with pytest.raises(RuntimeError), publish(tmp_path / "x.png", overwrite=False) as s:
        s.write_bytes(b"partial")
        raise RuntimeError
    assert [p for p in tmp_path.rglob("*") if p.is_file()] == [destination]


def test_png_destination_is_checked_before_reading(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib").use("Agg")
    from matplotlib import pyplot as plt

    write_grid(tmp_path, EDGES, 3)
    write_snapshot(tmp_path, rectangular_fields()[0])
    dd = PlutoData(fdir=tmp_path, config=CONFIG)
    assert dd.fdir == dd.folder
    dd.plot("tg", 7, iz=0, png="map.png")
    plt.close("all")
    assert (tmp_path / "plots" / "map.png").is_file()
    monkeypatch.setattr(dd, "get_var", None)
    for png, error in (
        ("map.png", FileExistsError),
        ("map.pdf", ValueError),
        (1, TypeError),
    ):
        with pytest.raises(error):
            dd.plot("tg", 7, iz=0, png=png)
    assert not plt.get_fignums()


def test_bifrost_names_and_other_instruments(tmp_path):
    write_grid(tmp_path, EDGES, 3)
    write_snapshot(tmp_path, rectangular_fields()[0])
    tables = tmp_path / "responses"
    aia_tables(tables)
    for name in ("eui174", "xrt_bethin"):
        shutil.copytree(tables / "aia193", tables / name)
    (tables / "README.md").touch()
    dd = PlutoData(tmp_path, config=replace(CONFIG, response_dir=tables))
    for bifrost, pluto in (
        ("e", "eint"),
        ("modcurlu", "vorticity"),
        ("curlu_x", "vort_x"),
        ("lf_y", "jxb_y"),
        ("abslf_y", "absjxb_y"),
        ("absdivb", "absdivb_ct"),
    ):
        assert dd.get_var_name(pluto) == bifrost
        assert dd.variables(pluto) == [bifrost]
        np.testing.assert_array_equal(dd.get_var(bifrost, 7), dd.get_var(pluto, 7))
    assert {"aia94", "aia193", "eui174", "xrt_bethin"} <= set(dd.variables())
    maps = dd.integrate_los(["aia193", "eui174", "xrt_bethin"], 7)
    np.testing.assert_array_equal(maps["eui174"], maps["aia193"])
    np.testing.assert_array_equal(maps["xrt_bethin"], maps["aia193"])


def test_compatibility_names_do_not_hide_native_fields(tmp_path):
    write_grid(tmp_path, EDGES, 3)
    fields, _, _ = rectangular_fields()
    fields.update(e=fields["tr1"], xrt_bethin=fields["tr1"] + 2)
    write_snapshot(tmp_path, fields)
    dd = PlutoData(tmp_path, config=replace(CONFIG, response_dir=tmp_path / "absent"))
    assert {"e", "xrt_bethin"} <= set(dd.variables())
    np.testing.assert_allclose(dd.get_var("e", 7, units="code"), fields["e"])
    native = dd.get_var("xrt_bethin", 7, dtype="native", units="code")
    np.testing.assert_array_equal(native, fields["xrt_bethin"])
    column = np.tensordot(native, np.diff(EDGES[2]), axes=(2, 0))
    np.testing.assert_allclose(dd.integrate_los("xrt_bethin", 7, units="code"), column)


def test_magnetic_magnitude_preserves_double_precision_range(tmp_path):
    edges = (EDGES[0], np.array([0.0, 1.0]), np.array([0.0, 1.0]))
    write_grid(tmp_path, edges, 1)
    x = np.array([1e200, 1e-200, np.inf, np.nan])[:, None, None]
    y = np.array([2e200, 2e-200, np.nan, 0.0])[:, None, None]
    pg = np.array([1e300, 1e-300, 1.0, 1.0])[:, None, None]
    write_snapshot(tmp_path, {"Bx1": x, "Bx2": y, "prs": pg})
    dd = PlutoData(tmp_path, config=CONFIG)
    np.testing.assert_array_equal(
        dd.get_var("modb", 7, units="code", dtype="float64"), np.hypot(x, y)
    )
    beta = dd.get_var("beta", 7, ix=slice(2), units="code", dtype="float64")
    np.testing.assert_allclose(beta[:, 0, 0], [4e-101, 4e99], rtol=1e-14, atol=0.0)
