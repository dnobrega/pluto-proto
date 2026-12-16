"""Electric current on cell edges from the CT face fields."""

import inspect

import numpy as np
import pytest
from test_custom import STRETCHED, make_run

from pluto_proto import PlutoData

UNIFORM = (np.arange(13.0), np.arange(11.0), np.arange(9.0))
CODE = {"units": "code", "dtype": "float64"}


def sample(function, *axes):
    return np.broadcast_to(
        function(*np.meshgrid(*axes, indexing="ij")), [axis.size for axis in axes]
    ).astype(np.float64)


def magnetic_run(path, field, edges, dimensions=3, stored=None, **options):
    """Write faces sampled from ``field`` and their average at the centers."""
    centers = [0.5 * (axis[1:] + axis[:-1]) for axis in edges]
    extra = {}
    for i, component in enumerate(field):
        if i >= dimensions:
            extra[f"Bx{i + 1}"] = sample(component, *centers)
            continue
        axes = [edges[k] if k == i else centers[k] for k in range(3)]
        face = sample(component, *axes)
        extra[f"Bx{i + 1}"] = 0.5 * (
            np.delete(face, 0, axis=i) + np.delete(face, -1, axis=i)
        )
        if stored is None or i in stored:
            extra[f"Bx{i + 1}s"] = face
    path.mkdir(exist_ok=True)
    return make_run(path, edges, dimensions, extra=extra.items(), **options)[0]


WAVES = (
    lambda x, y, z: np.sin(y + 2 * z) + 0.1 * x,
    lambda x, y, z: np.cos(x * z) + 0.3 * y,
    lambda x, y, z: np.sin(x) * np.cos(y) - 0.4 * z,
)


def test_linear_field_gives_the_exact_current(tmp_path):
    field = (
        lambda x, y, z: 2 * y - 3 * z,
        lambda x, y, z: 5 * z + x,
        lambda x, y, z: 7 * x - 4 * y,
    )
    dd = magnetic_run(tmp_path, field, STRETCHED)
    n = np.array(dd.shape)
    for axis, value in (("x", -4 - 5), ("y", -3 - 7), ("z", 1 - 2)):
        for name in (f"j_{axis}", f"curlb_{axis}"):
            assert dd.get_location(name) == f"{axis}edge"
            current = dd.get_var(name, 7, **CODE)
            staggered = np.array([k != axis for k in "xyz"])
            assert current.shape == tuple(n + staggered) == dd.info(name, 7)["shape"]
            np.testing.assert_allclose(current, value, rtol=1e-11)
            centered = dd.get_var(name, 7, centered=True, **CODE)
            assert centered.shape == dd.shape
            np.testing.assert_allclose(centered, value, rtol=1e-11)
        np.testing.assert_allclose(dd.get_var(f"absj_{axis}", 7, **CODE), abs(value))
        grid = dd.get_grid(location=f"{axis}edge")
        assert tuple(part.size for part in grid) == current.shape
    modulus = np.sqrt(81 + 100 + 1)
    np.testing.assert_allclose(dd.get_var("modj", 7, **CODE), modulus, rtol=1e-11)


def test_discrete_divergence_of_the_current_vanishes(tmp_path):
    dd = magnetic_run(tmp_path, WAVES, STRETCHED)
    total = 0.0
    for i, axis in enumerate("xyz"):
        current = dd.get_var(f"curlb_{axis}", 7, **CODE)
        centers = dd.mesh.centers[i]
        part = np.diff(current, axis=i) / np.diff(centers).reshape(
            [-1 if k == i else 1 for k in range(3)]
        )
        total = (
            total
            + part[tuple(slice(None) if k == i else slice(1, -1) for k in range(3))]
        )
    assert np.abs(total).max() < 1e-10 * np.abs(current).max()


def test_sheet_one_cell_wide_keeps_its_peak_and_dissipation(tmp_path):
    zero = lambda x, y, z: 0.0 * x
    field = (zero, lambda x, y, z: np.where(x < 6, -1.0, 1.0), zero)
    dd = magnetic_run(tmp_path, field, UNIFORM)
    edges = dd.get_var("j_z", 7, iy=5, iz=4, **CODE)
    assert edges.max() == 2.0 and np.count_nonzero(edges) == 1
    assert dd.get_var("j_z", 7, iy=5, iz=4, centered=True, **CODE).max() == 1.0
    modulus = dd.get_var("modj", 7, iy=5, iz=4, **CODE)
    np.testing.assert_allclose(modulus.max(), np.sqrt(2.0))
    np.testing.assert_allclose(np.sum(modulus**2), np.sum(edges**2))
    # The angle uses the components at the center, where J is along Z and B along Y.
    np.testing.assert_allclose(dd.get_var("theta_jb", 7, ix=6, iy=5, iz=4), 90.0)


def test_centered_current_is_the_mean_of_the_edges(tmp_path):
    dd = magnetic_run(tmp_path, WAVES, UNIFORM)
    inner = np.s_[1:-1, 1:-1, 1:-1]
    for i, axis in enumerate("xyz"):
        mean = dd.get_var(f"j_{axis}", 7, **CODE)
        for k in {0, 1, 2} - {i}:
            mean = 0.5 * (np.delete(mean, 0, axis=k) + np.delete(mean, -1, axis=k))
        centered = dd.get_var(f"j_{axis}", 7, centered=True, **CODE)
        np.testing.assert_allclose(centered[inner], mean[inner], atol=1e-13)


@pytest.mark.parametrize("periodic", [(False,) * 3, (True, True, False)])
def test_current_does_not_depend_on_blocks_or_selections(tmp_path, periodic):
    dd = magnetic_run(tmp_path, WAVES, STRETCHED, periodic=periodic)
    names = ("j_x", "j_y", "j_z", "absj_y", "modj", "modcurlb", "lcurlb")
    full = {name: dd.get_var(name, 7, **CODE) for name in names}
    if periodic[0]:
        np.testing.assert_allclose(full["j_z"][0], full["j_z"][-1], atol=1e-13)
    for memory in (256, 4096, 2**26):
        dd._memory = memory
        for name, expected in full.items():
            np.testing.assert_allclose(
                dd.get_var(name, 7, **CODE), expected, rtol=1e-12, atol=1e-13
            )
            for key in (np.s_[::2, 1::3, ::-1], np.s_[0, :, 2:5], np.s_[-1, ::4, -1]):
                options = dict(zip(("ix", "iy", "iz"), key))
                np.testing.assert_allclose(
                    dd.get_var(name, 7, **options, **CODE),
                    expected[key],
                    rtol=1e-12,
                    atol=1e-13,
                )


@pytest.mark.parametrize("dimensions", [1, 2])
def test_inactive_axes_are_not_staggered(tmp_path, dimensions):
    single = np.array([0.0, 1.0])
    edges = (STRETCHED[0], STRETCHED[1] if dimensions == 2 else single, single)
    active = dimensions == 2
    field = (
        lambda x, y, z: 2.0 * y * active,
        lambda x, y, z: 3.0 * x,
        lambda x, y, z: 5.0 * x + 7.0 * y * active,
    )
    dd = magnetic_run(tmp_path, field, edges, dimensions)
    nx, ny, _ = dd.shape
    shapes = {
        2: {"j_x": (nx, ny + 1, 1), "j_y": (nx + 1, ny, 1), "j_z": (nx + 1, ny + 1, 1)},
        1: {"j_x": (nx, 1, 1), "j_y": (nx + 1, 1, 1), "j_z": (nx + 1, 1, 1)},
    }[dimensions]
    values = {"j_x": 7.0 * active, "j_y": -5.0, "j_z": 3.0 - 2.0 * active}
    for name, shape in shapes.items():
        current = dd.get_var(name, 7, **CODE)
        assert current.shape == shape, name
        np.testing.assert_allclose(current, values[name], rtol=1e-11, atol=1e-11)
    modulus = np.sqrt(sum(value**2 for value in values.values()))
    np.testing.assert_allclose(dd.get_var("modj", 7, **CODE), modulus, rtol=1e-11)


def test_current_falls_back_to_the_centers(tmp_path):
    complete = magnetic_run(tmp_path / "complete", WAVES, STRETCHED)
    partial = magnetic_run(tmp_path / "partial", WAVES, STRETCHED, stored=(0, 1))
    assert partial.get_location("j_z") == "zedge"
    for name in ("j_x", "j_y"):
        assert partial.get_location(name) == "center"
        np.testing.assert_array_equal(
            partial.get_var(name, 7), complete.get_var(name, 7, centered=True)
        )
    assert partial.get_var("modj", 7).shape == partial.shape

    # A registered field also replaces the faces.
    complete.register_variable("b_y", unit_type="magnetic_field")(
        lambda f: 0.0 * f("b_x")
    )
    assert complete.get_location("j_x") == complete.get_location("absj_z") == "center"
    assert complete.get_location("j_y") == "yedge"
    expected = complete.get_var("modcurlb", 7, **CODE)
    complete.register_variable("twice")(lambda f: 2.0 * f("modcurlb") + 0.0 * f("j_y"))
    np.testing.assert_allclose(complete.get_var("twice", 7, **CODE), 2.0 * expected)


def test_figures_and_integrals_of_the_current(tmp_path):
    plt = pytest.importorskip("matplotlib.pyplot")
    plt.switch_backend("Agg")
    dd = magnetic_run(tmp_path, WAVES, UNIFORM)
    nx, ny, _ = dd.shape
    for options, shape in (({}, (ny + 1, nx + 1)), ({"centered": True}, (ny, nx))):
        fig, _, image = dd.plot("j_z", 7, iz=3, contours={"var": "b_z"}, **options)
        assert image.get_array().shape == shape
        plt.close(fig)
    scale = dd.get_x()[0]
    fig, _, image = dd.plot("j_z", 7, iz=3)
    np.testing.assert_allclose(image.get_extent()[0], -scale, rtol=1e-6)
    plt.close(fig)
    total = dd.integrate_los("j_z", 7, los="z", units="code")
    centered = dd.get_var("j_z", 7, centered=True, **CODE)
    np.testing.assert_allclose(total, centered.sum(axis=2), atol=1e-12)
    fig, _, image = dd.plot("j_z", 7, los="z")
    assert image.get_array().shape == (ny, nx)
    plt.close(fig)


def test_misspelled_options_are_reported(tmp_path):
    pytest.importorskip("matplotlib")
    dd = magnetic_run(tmp_path, WAVES, UNIFORM)
    for call in (
        lambda: dd.plot("tg", 7, iz=3, unit="cgs"),
        lambda: dd.movie("tg", [7], iz=3, unit="cgs"),
    ):
        with pytest.raises(TypeError, match="'unit'; did you mean 'units'"):
            call()


def test_public_methods_are_documented():
    for name, method in inspect.getmembers(PlutoData, callable):
        if not name.startswith("_"):
            assert inspect.getdoc(method), name
    parameters = inspect.signature(PlutoData.plot).parameters
    assert list(parameters)[:3] == ["self", "var", "snap"]
    assert "units" in parameters and "_preloaded" not in parameters
