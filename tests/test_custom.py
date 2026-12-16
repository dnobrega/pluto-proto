"""Uniform resampling, registered variables and 2D runs."""

import shutil
from collections import Counter
from contextlib import nullcontext
from dataclasses import replace
from math import prod

import numpy as np
import pytest
from matplotlib.colors import LogNorm
from test_pluto import CONFIG, write_grid, write_snapshot

from pluto_proto import PlutoData
from pluto_proto.diagnostics import Evaluation
from pluto_proto.memo import Memo
from pluto_proto.selection import Samples, Selection, box_shape

STRETCHED = tuple(
    np.r_[start, start + np.cumsum(np.geomspace(0.2, 1.0, n))]
    for start, n in ((-2.0, 9), (0.0, 8), (0.5, 7))
)


def make_run(path, edges=STRETCHED, dimensions=3, extra=(), **options):
    """Write linear fields, which linear interpolation and derivatives recover."""
    centers = tuple(0.5 * (axis[1:] + axis[:-1]) for axis in edges)
    x, y, z = np.meshgrid(*centers, indexing="ij")
    fields = {
        "rho": 2.0 + 0.1 * x + 0.2 * y + 0.3 * z,
        "prs": 5.0 + 0.2 * x - 0.1 * y + 0.1 * z,
        "vx1": 1.0 + y,
        "vx2": z - x,
        "vx3": 0.5 * x,
        "Bx1": 1.0 + 2.0 * z,
        "Bx2": 2.0 - x,
        "Bx3": 3.0 + y,
        "tr1": x + 2.0 * y + 3.0 * z,
        **dict(extra),
    }
    write_grid(path, edges, dimensions)
    write_snapshot(path, fields)
    return PlutoData(path, config=replace(CONFIG, **options)), fields


@pytest.mark.parametrize("memory_mib", [0.002, 64])
def test_uniform_resampling_of_any_axis(tmp_path, memory_mib):
    dd, _ = make_run(tmp_path)
    dd._memory = int(memory_mib * 2**20)

    def rho(x, y, z):
        return 2.0 + 0.1 * x[:, None, None] + 0.2 * y[:, None] + 0.3 * z

    options = {"units": "code", "dtype": "float64"}
    native = dd.get_grid(units="code")
    for uniform, changed in (
        (True, "xyz"),
        ("z", "z"),
        ("xz", "xz"),
        (("y",), "y"),
        (False, ""),
    ):
        grid = dd.get_grid(units="code", uniform=uniform)
        for axis, old, new in zip("xyz", native, grid):
            expected = np.linspace(old[0], old[-1], old.size)
            np.testing.assert_allclose(new, expected if axis in changed else old)
            accessor = getattr(dd, f"get_{axis}")
            np.testing.assert_array_equal(accessor(units="code", uniform=uniform), new)
        values = dd.get_var("rho", 7, uniform=uniform, **options)
        np.testing.assert_allclose(values, rho(*grid), rtol=1e-13)
    # Regions, strides and reversed selections keep their own end points.
    region = {"x": slice(-1.5, 1.0), "iy": slice(None, None, -1), "iz": slice(0, 7, 2)}
    grid = dd.get_grid(units="code", uniform=True, **region)
    assert grid[1][0] > grid[1][-1]
    values = dd.get_var("rho", 7, uniform=True, **region, **options)
    np.testing.assert_allclose(values, rho(*grid), rtol=1e-13)
    spacing = dd.get_dx1d(x=region["x"], units="code", uniform=True)
    np.testing.assert_allclose(spacing, grid[0][1] - grid[0][0])
    assert np.ptp(dd.get_dx1d(x=region["x"])) > 0.0


def test_uniform_of_faces_and_invalid_requests(tmp_path):
    edges = STRETCHED
    y, z = (0.5 * (axis[1:] + axis[:-1]) for axis in edges[1:])
    face = edges[0][:, None, None] + y[:, None] * np.ones_like(z)
    dd, _ = make_run(tmp_path, extra=[("Bx1s", face)])
    values = dd.get_var("b_x_face", 7, units="code", dtype="float64", uniform="x")
    x = dd.get_xf(units="code", uniform=True)
    np.testing.assert_allclose(x, np.linspace(edges[0][0], edges[0][-1], x.size))
    np.testing.assert_allclose(values, x[:, None, None] + y[:, None] * np.ones_like(z))
    for error, options in (
        ("name axes", {"uniform": "xw"}),
        ("slice or a complete axis", {"x": [-1.0, 0.1], "method": "linear"}),
        ("monotonic", {"ix": [0, 3, 1]}),
    ):
        with pytest.raises(ValueError, match=error):
            dd.get_var("rho", 7, **{"uniform": True, **options})
    with pytest.raises(ValueError, match="cell_width"):
        dd.get_dx1d(cell_width=True, uniform=True)


def test_figures_show_the_uniform_samples(tmp_path):
    plt = pytest.importorskip("matplotlib.pyplot")
    plt.switch_backend("Agg")
    dd, _ = make_run(tmp_path)
    for name in ("tg", "va", "tr1"):
        units = "code" if name == "tr1" else "solar"
        fig, _, image = dd.plot(name, 7, y=1.0, units=units)
        expected = dd.get_var(name, 7, y=1.0, units=units, uniform=True)
        np.testing.assert_allclose(image.get_array(), expected.T, rtol=1e-6)
        plt.close(fig)


def test_registered_stored_fields(tmp_path):
    dd, fields = make_run(tmp_path)
    with pytest.raises(ValueError, match="unregistered"):
        dd.get_var("tr1", 7)
    dd.register_variable(
        "heating", storage_name="tr1", unit_type="energy_rate_density", aliases="qh"
    )
    scale = CONFIG.units.convert("energy_rate_density", "code", "solar")
    values = dd.get_var("QH", 7, dtype="float64")
    np.testing.assert_allclose(values, fields["tr1"] * scale)
    info = dd.info("qh", 7)
    assert (info["name"], info["source"], info["available"]) == ("heating", "tr1", True)
    assert info["aliases"] == ["qh"] and info["units"] == "erg cm^-3 s^-1"
    assert "heating" in dd.variables() and dd.variables("qh") == ["heating"]
    assert dd.get_units("heating", integrated=True) == "erg cm^-2 s^-1"
    assert dd.register_vector(
        "w", storage_names=("vx1", "vx2", "vx3"), unit_type="velocity"
    ) == ("w_x", "w_y", "w_z")
    np.testing.assert_array_equal(dd.get_var("w_y", 7), dd.get_var("u_y", 7))

    # Registrations belong to one instance.
    other = PlutoData(tmp_path, config=CONFIG)
    assert "heating" not in other.variables()
    dd.register_variable("absent", unit_type="length")
    assert not dd.info("absent", 7)["available"]
    with pytest.raises(KeyError, match="requires an explicitly exported field"):
        dd.get_var("absent", 7)
    for error, name, options in (
        ("Unknown unit_type", "new", {"unit_type": "speeed"}),
        ("already names 'tg'", "new", {"aliases": ("temperature",)}),
        ("already names 'heating'", "new", {"aliases": ("qh",)}),
        ("needs a unit_type", "new", {"units": "cgs"}),
        ("not a valid name", "aia193", {}),
    ):
        with pytest.raises(ValueError, match=error):
            dd.register_variable(name, **options)
    assert "new" not in dd.variables()
    with pytest.raises(ValueError, match="must be 'temperature'"):
        dd.register_variable("tg", unit_type="pressure")

    # A new registration replaces the old one, without falling back to its field.
    dd.register_variable("heating", storage_name="missing", unit_type="pressure")
    assert not dd.info("heating", 7)["available"]
    with pytest.raises(ValueError, match="Unknown variable"):
        dd.get_var("qh", 7)
    dd.register_variable("tg", storage_name="tr1")
    np.testing.assert_allclose(dd.get_var("tg", 7, dtype="float64"), fields["tr1"])


@pytest.mark.parametrize("memory_mib", [0.002, 64])
def test_registered_recipes(tmp_path, memory_mib):
    dd, fields = make_run(tmp_path)
    dd._memory = int(memory_mib * 2**20)

    @dd.register_variable("losses", unit_type="energy_rate_density", units="cgs")
    def losses(f):
        return 1e-22 * f("ne") * f("nh")

    ne, nh = (dd.get_var(name, 7, dtype="float64") for name in ("ne", "nh"))
    for units, factor in (("cgs", 1.0), ("si", 0.1)):
        values = dd.get_var("losses", 7, units=units, dtype="float64")
        np.testing.assert_allclose(values, 1e-22 * ne * nh * factor)
    assert losses.__name__ == "losses" and dd.info("losses", 7)["source"] == "computed"

    @dd.register_variable("slope", unit_type="magnetic_gradient", units="solar")
    def slope(f):
        return f.derivative("b_x", "z") + 0.0 * f.coordinate("z")

    gauss = CONFIG.units.convert("magnetic", "code", "cgs")
    np.testing.assert_allclose(dd.get_var("slope", 7), 2.0 * gauss, rtol=1e-6)
    cut = dd.get_var("slope", 7, iy=2, iz=slice(None, None, 2))
    np.testing.assert_allclose(cut, 2.0 * gauss, rtol=1e-6)

    # Recipes can use unregistered stored fields and other recipes.
    @dd.register_variable("combined")
    def combined(f):
        return f("tr1") * f("losses") + f.coordinate("x")

    code = dd.get_var("losses", 7, units="code", dtype="float64")
    x = dd.get_x(units="code")[:, None, None]
    np.testing.assert_allclose(
        dd.get_var("combined", 7, units="code", dtype="float64"),
        fields["tr1"] * code + x,
    )
    dd.register_variable("wrong")(lambda f: f("rho").sum(axis=0)[:-1])
    with pytest.raises(ValueError, match="element"):
        dd.get_var("wrong", 7, units="code")
    dd.register_variable("loop")(lambda f: 2.0 * f("loop"))
    with pytest.raises(ValueError, match="itself"):
        dd.get_var("loop", 7, units="code")
    with pytest.raises(ValueError, match="cell centers"):
        dd.register_variable("side", location="xface")(losses)


def test_recipes_replace_official_quantities(tmp_path):
    dd, _ = make_run(tmp_path, response_temperature_min=None)
    before = dd.integrate_los("aia193", 7, engine="numpy")
    assert before.max() > 0.0
    with pytest.raises(KeyError, match="total electric field"):
        dd.get_var("sp_z", 7)

    @dd.register_variable("ne")
    def electrons(f):
        return 0.5 * 0.87 / 0.74 * f("nh")

    half = dd.get_var("ne", 7, dtype="float64")
    reference = PlutoData(tmp_path, config=dd.config)
    np.testing.assert_allclose(half, 0.5 * reference.get_var("ne", 7, dtype="float64"))
    assert np.all(dd.integrate_los("aia193", 7, engine="numpy") < before)
    assert dd.info("ne")["units"] == "cm^-3"

    # With E = -u x B the total flux is the ideal one.
    for axis in "xyz":
        dd.register_variable(f"e_{axis}")(lambda f, axis=axis: f(f"e_ideal_{axis}"))
    for axis in "xyz":
        np.testing.assert_allclose(
            dd.get_var(f"sp_{axis}", 7, dtype="float64"),
            reference.get_var(f"sp_ideal_{axis}", 7, dtype="float64"),
            rtol=1e-10,
            atol=1e-6,
        )


@pytest.mark.parametrize("storage", ["code", "cgs"])
@pytest.mark.parametrize("name,field", [("pg", "prs"), ("r", "rho")])
def test_registered_fields_reach_every_derived_quantity(tmp_path, storage, name, field):
    """Registering a stored field equals writing it as the official one."""
    _, fields = make_run(tmp_path)
    changed = fields[field] * (1.5 + 0.5 * np.sin(fields["tr1"]))
    options = {"storage_units": {"dbl": storage}}
    registered, expected = tmp_path / "registered", tmp_path / "expected"
    registered.mkdir()
    expected.mkdir()
    dd, _ = make_run(registered, extra=[("user", changed)], **options)
    reference, _ = make_run(expected, extra=[(field, changed)], **options)
    dd.register_variable(name, storage_name="user")
    compared = 0
    for variable in reference.variables():
        try:
            values = reference.get_var(variable, 7, dtype="float64", centered=True)
        except (KeyError, ValueError, FileNotFoundError):
            continue
        np.testing.assert_allclose(
            dd.get_var(variable, 7, dtype="float64", centered=True),
            values,
            rtol=1e-12,
            err_msg=variable,
        )
        compared += 1
    assert compared > 100
    np.testing.assert_allclose(
        dd.integrate_los("aia193", 7), reference.integrate_los("aia193", 7)
    )

    # A recipe does the same where the pressure or density is not stored.
    recipe = tmp_path / "recipe"
    recipe.mkdir()
    absent = {key: value for key, value in fields.items() if key != field}
    write_grid(recipe, STRETCHED, 3)
    write_snapshot(recipe, {**absent, "user": changed})
    dd = PlutoData(recipe, config=reference.config)
    with pytest.raises(KeyError):
        dd.get_var("tg", 7)
    dd.register_variable(
        "copy", storage_name="user", unit_type=reference.get_unit_type(name)
    )
    dd.register_variable(name)(lambda f: f("copy"))
    for variable in ("tg", "cs"):
        np.testing.assert_allclose(
            dd.get_var(variable, 7, dtype="float64"),
            reference.get_var(variable, 7, dtype="float64"),
            rtol=1e-12,
        )


def test_center_quantity_registered_from_faces(tmp_path):
    """Derived quantities use the average of the faces, not the faces."""
    edges = STRETCHED
    y, z = (0.5 * (axis[1:] + axis[:-1]) for axis in edges[1:])
    face = 3.0 * np.sin(2.0 * edges[0])[:, None, None] + y[:, None] * np.ones_like(z)
    center = 0.5 * (face[1:] + face[:-1])
    (tmp_path / "wrong").mkdir()
    (tmp_path / "right").mkdir()
    dd, _ = make_run(tmp_path / "wrong", extra=[("Bx1s", face), ("Bx1", 0.0 * center)])
    reference, _ = make_run(tmp_path / "right", extra=[("Bx1s", face), ("Bx1", center)])
    dd.register_variable("b_x", storage_name="Bx1s")
    np.testing.assert_allclose(dd.get_var("b_x", 7), dd.get_var("b_x_face", 7))
    for variable in reference.variables():
        try:
            values = reference.get_var(variable, 7, dtype="float64", centered=True)
        except (KeyError, ValueError, FileNotFoundError):
            continue
        np.testing.assert_allclose(
            dd.get_var(variable, 7, dtype="float64", centered=True),
            values,
            rtol=1e-10,
            atol=1e-10 * np.nanmax(np.abs(values)),
            err_msg=variable,
        )


def test_sparse_uniform_samples_read_only_their_neighbours(tmp_path):
    positions = np.cumsum(np.geomspace(1.0, 2.0, 640))
    limit = 2**20
    for indices, blocks in (
        (np.array([0, 1, 639]), 8),
        (np.arange(0, 640, 64), 1),
        (np.arange(639, -1, -71), 1),
    ):
        samples = Samples(indices, False).uniform(positions)[0]
        assert samples.upper is not None
        boxes = [box for _, box in Selection((samples,) * 3).chunks(limit)]
        assert len(boxes) <= blocks
        assert max(prod(box_shape(box)) for box in boxes) <= limit

    # Strided boxes give the same values, also for recipes with derivatives.
    dd, _ = make_run(tmp_path)
    selections = {"ix": [0, 1, 8], "iy": slice(None, None, 3), "iz": [6, 4, 0]}
    for variable in ("tg", "j_x", "theta_jb", "lf_z"):
        native = dd.get_var(variable, 7, dtype="float64", **selections)
        for axis, (key, old) in enumerate(
            zip(selections, dd.get_grid(**selections, units="code"))
        ):
            native = np.apply_along_axis(
                lambda line, old=old: np.interp(
                    np.linspace(old[0], old[-1], old.size) * np.sign(old[-1] - old[0]),
                    old * np.sign(old[-1] - old[0]),
                    line,
                ),
                axis,
                native,
            )
        for memory in (256, 2048, 2**26):
            dd._memory = memory
            np.testing.assert_allclose(
                dd.get_var(variable, 7, dtype="float64", uniform=True, **selections),
                native,
                rtol=1e-10,
                atol=1e-10 * np.abs(native).max(),
            )


def test_nan_limits_are_rejected(tmp_path):
    dd, _ = make_run(tmp_path)
    for section in (slice(None, np.nan), slice(np.nan, None), slice(np.nan, 1.0)):
        for call in (dd.get_x, lambda x: dd.get_var("rho", 7, x=x)):
            with pytest.raises(ValueError, match="NaN"):
                call(x=section)
    assert dd.get_x(x=slice(-np.inf, np.inf)).size == dd.shape[0]


def electric_run(path, **options):
    """Add the total electric field required by the eparb family."""
    x, y, z = np.indices([axis.size - 1 for axis in STRETCHED], dtype=np.float64)
    electric = {"ex": np.sin(x + y * z), "ey": 0.1 * x * y, "ez": np.cos(x - z)}
    return make_run(path, extra=electric.items(), **options)[0]


def test_intermediates_are_computed_once_per_block(tmp_path, monkeypatch):
    dd = electric_run(tmp_path)
    counts = Counter()
    compute = Evaluation._compute

    def counted(self, name, spec, box):
        counts[name] += 1
        return compute(self, name, spec, box)

    monkeypatch.setattr(Evaluation, "_compute", counted)
    for variable in ("theta_jb", "uperpb", "taurec3d", "modlf"):
        counts.clear()
        dd.get_var(variable, 7)
        assert set(counts.values()) == {1}, variable

    # A context shares them between calls and forgets them afterwards.
    with dd.cache():
        first = dd.get_var("theta_jb", 7, iz=3)
        counts.clear()
        np.testing.assert_array_equal(dd.get_var("theta_jb", 7, iz=3), first)
        dd.get_var("bhat_x", 7, iz=3)
        assert not counts
        dd.register_variable("ne")(lambda f: 2.0 * f("nh"))
        ne, nh = (dd.get_var(name, 7, iz=3) for name in ("ne", "nh"))
        np.testing.assert_allclose(ne, 2.0 * nh)
    dd.get_var("modj", 7, iz=3)
    assert counts["modj"] == 1
    with pytest.raises(ValueError, match="positive"), dd.cache(memory_mib=0):
        pass


def test_results_do_not_depend_on_the_blocks_or_the_cache(tmp_path):
    dd = electric_run(tmp_path, periodic=(True, False, False))
    names = [name for name in dd.variables() if dd.info(name, 7)["available"]]
    assert len(names) > 150
    options = {"units": "code", "dtype": "float64"}
    expected = {name: dd.get_var(name, 7, **options) for name in names}
    for memory, shared in ((2**12, False), (2**15, False), (2**15, True)):
        dd._memory = memory
        with dd.cache() if shared else nullcontext():
            for name in names:
                np.testing.assert_allclose(
                    dd.get_var(name, 7, **options),
                    expected[name],
                    rtol=1e-12,
                    atol=1e-12,
                    err_msg=name,
                )


def test_memo_stays_within_its_limit():
    memo = Memo(100)
    for key in range(5):
        assert not memo.get(key, lambda: np.zeros(5)).flags.writeable
    assert list(memo._arrays) == [3, 4] and memo._bytes == 80
    memo.get("large", lambda: np.zeros(50))
    assert list(memo._arrays) == [3, 4]


def test_metadata_without_snapshots(tmp_path):
    dd, _ = make_run(tmp_path)
    expected = dd.variables("pressure")
    units = dd.get_units("b_z")
    for path in (*tmp_path.glob("*.dbl"),):
        path.unlink()
    assert dd.snaps == []
    assert dd.variables("pressure") == expected and dd.get_units("b_z") == units
    assert dd.get_var_name("temperature") == "tg"
    assert dd.get_location("b_x_face") == "xface"
    assert dd.get_unit_type("tg") == "temperature"
    info = dd.info("tg")
    assert info["available"] is info["source"] is info["snapshot"] is None
    with pytest.raises(FileNotFoundError):
        dd.get_var("tg")


def test_labels_and_signs_of_limiting_cases(tmp_path):
    plt = pytest.importorskip("matplotlib.pyplot")
    plt.switch_backend("Agg")
    shape = tuple(axis.size - 1 for axis in STRETCHED)
    dd, _ = make_run(tmp_path, extra=[("prs", np.ones(shape))])
    assert np.all(dd.get_var("hpg_grad", 7) == np.inf)
    assert dd.get_units("b_z", units="code", integrated=True) == "code"
    assert dd.get_units("tg", units="code", integrated=True) == "K code"

    # A logarithmic colorbar of a map that is constant except for rounding.
    dd.register_variable("flat", unit_type="length")(
        lambda f: 1.0 + 1e-15 * (f.coordinate("x") > 0.0)
    )
    fig, _, image = dd.plot("flat", 7, los="z", norm=LogNorm())
    fig.canvas.draw()
    assert image.norm.vmin < image.norm.vmax
    plt.close(fig)


def test_two_dimensional_runs_need_no_cut(tmp_path):
    plt = pytest.importorskip("matplotlib.pyplot")
    plt.switch_backend("Agg")
    dd, _ = make_run(tmp_path, (*STRETCHED[:2], np.array([0.0, 1.0])), 2)
    _, ax, image = dd.plot("tg", 7, png=True, dpi=40)
    expected = dd.get_var("tg", 7, iz=0, uniform=True)
    np.testing.assert_allclose(image.get_array(), expected.T, rtol=1e-6)
    assert ax.get_title(loc="left") == "" and ax.get_title(loc="right")
    dd.plot("tg", 7, x=slice(-1, 1), contours={"var": "rho"}, png=True, dpi=40)
    assert sorted(path.name for path in (tmp_path / "plots").iterdir()) == [
        "tg_0007_XY.png",
        "tg_0007_XY_x=-1.00-1.00.png",
    ]
    plt.close("all")
    # A slice along the inactive axis is only valid if it contains the plane.
    dd.plot("tg", 7, z=slice(0, 1))
    dd.plot("tg", 7, iz=slice(None))
    plt.close("all")
    for options in ({"z": slice(50, 60)}, {"iz": slice(5, 9)}):
        with pytest.raises(ValueError, match="select"):
            dd.plot("tg", 7, **options)
        if shutil.which("ffmpeg"):
            with pytest.raises(ValueError, match="select"):
                dd.movie("tg", [7], progress=False, **options)
    if shutil.which("ffmpeg"):
        path = dd.movie("tg", [7], progress=False, dpi=40)
        assert path.name == "tg_0007_0007_0001_XY.mp4"
    cube = tmp_path / "cube"
    cube.mkdir()
    with pytest.raises(ValueError, match="Select one scalar cut"):
        make_run(cube)[0].plot("tg", 7)
