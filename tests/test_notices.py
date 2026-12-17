"""Warnings about assumptions that the data may not satisfy."""

import warnings
from pathlib import Path

import numpy as np
import pytest
from test_custom import STRETCHED, make_run

from pluto_proto import PlutoData, PlutoWarning

SHAPE = tuple(axis.size - 1 for axis in STRETCHED)
PLANE = (*STRETCHED[:2], np.array([0.0, 1.0]))


def caught(call):
    """Return the messages of the warnings that a call issues."""
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        call()
    records = [record for record in records if record.category is PlutoWarning]
    assert all(Path(record.filename) == Path(__file__) for record in records)
    return [str(record.message) for record in records]


def layered_run(path, cold=True, **options):
    """Make a 10⁶ K run, with a 6000 K layer in the first two Z planes."""
    dd, _ = make_run(path, extra=[("rho", np.ones(SHAPE)), ("prs", np.ones(SHAPE))])
    pressure = np.full(SHAPE, 1e6 / dd.get_var("tg", 7, dtype="float64")[0, 0, 0])
    if cold:
        pressure[:, :, :2] *= 6e-3
    extra = [("rho", np.ones(SHAPE)), ("prs", pressure)]
    return make_run(path, extra=extra, **options)[0]


@pytest.mark.parametrize("name", ["tg", "ne", "nh", "mach_s", "aia193"])
def test_cold_cells_warn_once(tmp_path, name):
    dd = layered_run(tmp_path)
    assert not caught(lambda: dd.info(name, 7))
    if name == "mach_s":  # The sound speed only needs gamma.
        assert not caught(lambda: dd.get_var(name, 7))
        return
    assert not caught(lambda: dd.get_var(name, 7, iz=slice(2, None)))
    (message,) = caught(lambda: dd.get_var(name, 7))
    assert "fully ionized" in message and "20000 K" in message
    assert not caught(lambda: dd.get_var("tg", 7))
    # Another object starts again.
    assert caught(lambda: PlutoData(tmp_path, config=dd.config).plot(name, 7, iz=0))


def test_ionization_warning_depends_on_where_the_values_come_from(tmp_path):
    for folder in ("hot", "cold", "other"):
        (tmp_path / folder).mkdir()
    hot = layered_run(tmp_path / "hot", cold=False)
    assert not caught(lambda: [hot.get_var(name, 7) for name in ("tg", "ne", "aia171")])

    # Recipes replace the assumption.
    dd = layered_run(tmp_path / "cold")
    dd.register_variable("ne")(lambda f: 0.1 * f("r"))
    assert not caught(lambda: dd.get_var("ne", 7))
    assert caught(lambda: dd.get_var("tg", 7))

    # Without a temperature the assumption cannot be checked.
    other = layered_run(tmp_path / "other", cold=False, eos="pvte_law")
    assert caught(lambda: other.get_var("ne", 7))


def test_vertical_quantities_warn_in_2d_runs(tmp_path):
    for folder in ("plane", "cube"):
        (tmp_path / folder).mkdir()
    plane, _ = make_run(tmp_path / "plane", PLANE, 2)
    cube, _ = make_run(tmp_path / "cube")
    plane.get_var("tg", 7)
    cube.get_var("tg", 7)
    for name in ("b_h", "hpg_grad", "sp_ideal_emerg_z"):
        assert not caught(lambda name=name: cube.get_var(name, 7))
        assert not caught(lambda name=name: plane.info(name, 7))
        (message,) = caught(lambda name=name: plane.get_var(name, 7))
        assert f"'{name}' takes Z" in message and "2D run" in message
        assert not caught(lambda name=name: plane.get_var(name, 7))
    assert not caught(lambda: plane.get_var("modb", 7))
    (message,) = caught(lambda: plane.integrate_los("aia193", 7, los="y"))
    assert "response_height_min" in message
    accepted, _ = make_run(tmp_path / "plane", PLANE, 2, response_height_min=None)
    accepted.get_var("tg", 7)
    assert not caught(lambda: accepted.get_var("aia193", 7))
