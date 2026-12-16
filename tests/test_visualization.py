import json
import shutil
import subprocess
from dataclasses import replace

import numpy as np
import pytest
from test_pluto import (
    CONFIG,
    EDGES,
    aia_tables,
    rectangular_fields,
    write_grid,
    write_snapshot,
)

from pluto_proto import PlutoData


def test_bifrost_style_and_native_roi(tmp_path):
    pytest.importorskip("matplotlib")
    from matplotlib import pyplot as plt
    from matplotlib.colors import LogNorm

    fields, _, temperature = rectangular_fields()
    write_grid(tmp_path, EDGES, 3)
    write_snapshot(tmp_path, fields)
    dd = PlutoData(tmp_path, config=CONFIG)
    cmap, norm = dd.get_plot_preset("tg")
    assert cmap == "turbo" and type(norm) is LogNorm
    assert (norm.vmin, norm.vmax) == (1000.0, 2e6)
    cmap, norm = dd.get_plot_preset("uz", units="cgs")
    assert cmap == "bwr_r"
    np.testing.assert_allclose((norm.vmin, norm.vmax), (-1e6, 1e6))
    fig, ax, image = dd.plot(
        "tg",
        7,
        x=slice(-1, 2),
        iy=slice(1, 3),
        iz=0,
        contours={"var": "rho", "levels": [1.15], "colors": "black"},
    )
    fig.canvas.draw()
    assert image.get_cmap().name == "turbo"
    assert ax.get_title(loc="right") == "t=0.20 min"
    assert fig.axes[1].get_position().y0 >= ax.get_position().y1
    np.testing.assert_allclose(
        fig.axes[1].get_position().width, ax.get_position().width
    )
    np.testing.assert_array_equal(
        image.get_array(), temperature[1:3, 1:3, 0].astype("f4").T
    )
    # The extent keeps the selected centers, with half a pixel on each side.
    np.testing.assert_allclose(image.get_extent(), (-1.7, 1.9, 0.25, 4.25))
    assert ax._pluto_contours is not None
    plt.close(fig)

    fig, _, image = dd.plot("tg", 7, iz=0, cbar=False, cmap="magma", vmin=1e5, vmax=1e7)
    assert len(fig.axes) == 1 and image.get_cmap().name == "magma"
    assert type(image.norm) is LogNorm and image.get_clim() == (1e5, 1e7)
    plt.close(fig)

    native = PlutoData(tmp_path)
    fig, _, image = native.plot("rho", 7, iz=0, units="code", coord_units="code")
    assert isinstance(image.norm, LogNorm)
    np.testing.assert_allclose(
        image.get_clim(), [fields["rho"][:, :, 0].min(), fields["rho"][:, :, 0].max()]
    )
    plt.close(fig)


def test_bifrost_los_style_matches_its_cropped_integration(tmp_path):
    pytest.importorskip("matplotlib")
    from matplotlib import pyplot as plt
    from matplotlib.colors import LogNorm

    fields, _, _ = rectangular_fields()
    write_grid(tmp_path, EDGES, 3)
    write_snapshot(tmp_path, fields)
    tables = tmp_path / "responses"
    aia_tables(tables)
    dd = PlutoData(tmp_path, config=replace(CONFIG, response_dir=tables))
    expected = dd.integrate_los("aia193", 7, bounds=(0.2, 4.0))[1:3, 1:3]
    fig, _, image = dd.plot(
        "aia193", 7, los="z", z=slice(0.2, 4.0), x=slice(-1, 2), iy=slice(1, 3)
    )
    assert image.get_cmap().name == "aia193"
    assert isinstance(image.norm, LogNorm) and image.get_clim() == (1.0, 2e4)
    np.testing.assert_allclose(image.get_array(), expected.T)
    fig.canvas.draw()
    plt.close(fig)


def test_publication_units_in_metadata_and_colorbars(tmp_path):
    pytest.importorskip("matplotlib")
    from matplotlib import pyplot as plt

    fields, _, _ = rectangular_fields()
    write_grid(tmp_path, EDGES, 3)
    write_snapshot(tmp_path, fields)
    dd = PlutoData(tmp_path, config=CONFIG)
    assert dd.get_unit_type("uz") == "velocity"
    assert dd.get_units("uz") == "km s^-1"
    speed = "km s$^{-1}$"
    acceleration = "km s$^{-2}$"
    local = "DN cm$^{-1}$ s$^{-1}$ pix$^{-1}$"
    los = "DN s$^{-1}$ pix$^{-1}$"
    assert dd.info("uz", latex=True)["units"] == speed
    assert dd.get_units("aia193", latex=True) == local
    assert dd.get_units("aia193", latex=True, integrated=True) == los
    assert (
        dd.get_units("rho", latex=True, integrated=True, units="cgs") == "g cm$^{-2}$"
    )
    # Solar LOS integrals run over cm, with the labels of Bifrost Proto.
    for var, unit, to_cgs in (
        ("b_z", "G cm", 1.0),
        ("rho", "g cm^-2", 1.0),
        ("uz", "km s^-1 cm", 1e5),
        ("lfor_x", "km s^-2 cm", 1e5),
        ("curlb_z", "G", 1.0),
        ("lcurlb", "cm^2", 1.0),
        ("beta", "cm", 1.0),
        ("theta_jb", "deg cm", np.pi / 180.0),
    ):
        assert dd.get_units(var, integrated=True) == unit
        np.testing.assert_allclose(
            dd.integrate_los(var, 7) * to_cgs,
            dd.integrate_los(var, 7, units="cgs"),
        )
    for var in ("gradpgor_x", "lfor_x"):
        assert dd.get_units(var, latex=True) == acceleration
        assert dd.get_units(var, latex=True, units="cgs") == "cm s$^{-2}$"
        assert dd.get_units(var, latex=True, units="si") == "m s$^{-2}$"
        solar = dd.get_var(var, 7, units="solar", dtype="float64")
        cgs = dd.get_var(var, 7, units="cgs", dtype="float64")
        assert np.any(cgs)
        np.testing.assert_allclose(solar, cgs / 1e5)
        _, norm = dd.get_plot_preset(var, units="cgs")
        np.testing.assert_allclose(
            (norm.vmin, norm.vmax, norm.linthresh), (-2e7, 2e7, 1e6)
        )
    for var, selectors, units in (
        ("va", {"iz": 0}, speed),
        ("gradpgor_x", {"iz": 0}, acceleration),
        ("aia193", {"iz": 0}, local),
        ("aia193", {"los": "z"}, los),
        ("uz", {"los": "z"}, speed + " cm"),
    ):
        fig, _, _ = dd.plot(var, 7, **selectors)
        try:
            assert fig.axes[1].get_xlabel().endswith(f"({units})")
            fig.canvas.draw()
        finally:
            plt.close(fig)


def test_bifrost_mhd_quantities_and_optional_native_fields(tmp_path):
    write_grid(tmp_path, EDGES, 3)
    shape = (4, 3, 2)
    fields = {
        name: np.full(shape, value)
        for name, value in {
            "rho": 2.0,
            "prs": 4.0,
            "Bx1": 2.0,
            "Bx2": 0.0,
            "Bx3": 0.0,
            "vx1": 1.0,
            "vx2": 3.0,
            "vx3": 4.0,
            "qrad": -1.0,
        }.items()
    }
    write_snapshot(tmp_path, fields)
    write_snapshot(
        tmp_path,
        fields
        | {
            name: np.full(shape, value)
            for name, value in (("ex", 1.0), ("ey", 2.0), ("ez", 3.0))
        },
        snapshot=8,
    )
    dd = PlutoData(tmp_path, config=CONFIG)

    def value(name, snap=7):
        return dd.get_var(name, snap, ix=0, iy=0, iz=0, units="code", dtype="float64")

    for name, expected in {
        "px": 2.0,
        "u_h": np.sqrt(10.0),
        "uparb": 1.0,
        "uperpb": 5.0,
        "pb": 2.0,
        "pt": 6.0,
        "eb": 2.0,
        "ek": 26.0,
        "e_ideal_y": -8.0,
        "sp_ideal_z": 16.0,
        "sp_ideal_emerg_z": 16.0,
        "sp_ideal_shear_z": 0.0,
        "qrador": -0.5,
        "absqrad": 1.0,
        "tauqrad": 6.0,
    }.items():
        np.testing.assert_allclose(value(name), expected)
    np.testing.assert_allclose(value("eparb", 8), 1.0)
    # The stored ex is the registered e_x, so it keeps its units and label.
    assert dd.get_var_name("ex", snap=8) == "e_x"
    assert dd.get_units("ex", snap=8) == "statV cm^-1"
    np.testing.assert_array_equal(dd.get_var("ex", 8), dd.get_var("e_x", 8))
    np.testing.assert_allclose(value("sp_z", 8), -4.0)
    np.testing.assert_allclose(value("sp_ideal_z", 8), 16.0)
    np.testing.assert_allclose(value("eperpb", 8), np.sqrt(13.0))
    assert np.isinf(value("taurec3d", 8))
    for name in ("hionne", "eparb", "sp_z", "divb"):
        info = dd.info(name, 7)
        assert (info["available"], info["source"]) == (False, "unavailable")
    assert dd.info("eparb", 8)["available"] and dd.info("va", 7)["source"] == "computed"
    instrument = dd.info("aia193", 7)
    assert instrument["available"] and instrument["response_table_available"]
    assert instrument["response_metadata"] == dd.response_info("aia193")
    assert dd.get_units("va", units="CGS") == "cm s^-1"
    np.testing.assert_array_equal(
        dd.get_var("va", 7, units="CGS"), dd.get_var("va", 7, units="cgs")
    )
    with pytest.raises(ValueError, match="Unknown variable 'nope'"):
        dd.get_var("nope", 7)
    with pytest.raises(KeyError, match="requires an explicitly exported field"):
        value("eparb")
    for name in ("sp_z", "sp_h", "modsp", "abssp_z"):
        with pytest.raises(KeyError, match="use 'sp_ideal_"):
            value(name)
    assert {"tau500", "ldivb", "abspx", "xrt_bethin"} <= set(
        dd.variables(include_aliases=True)
    )
    assert dd.get_var_name("rho", latex=True) == r"$\rho$"


def test_movie_encodes_temporal_los_and_scan(tmp_path):
    pytest.importorskip("matplotlib")
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg and FFprobe are required for an encoding test")
    fields, _, _ = rectangular_fields()
    write_grid(tmp_path, EDGES, 3)
    write_snapshot(tmp_path, fields)
    write_snapshot(tmp_path, fields | {"rho": fields["rho"] * 1.05}, snapshot=9)
    dd = PlutoData(tmp_path, config=CONFIG)
    options = {"progress": False, "dpi": 50, "figsize": (3, 3), "fps": 5, "cbar": False}
    first = dd.movie(
        "rho",
        [7, 9],
        z=0.15,
        x=slice(-1, 4),
        contours={"var": "rho", "levels": [1.1]},
        **options,
    )
    second = dd.movie("tg", 7, scan="z", output="scan.mp4", **options)
    third = dd.movie("rho", [7, 9], los="x", z=slice(0, 4), output="los.mp4", **options)
    assert first.name == "rho_0007_0009_0002_XY_z=0.15_x=-1.00-4.00.mp4"
    # Scans of different regions must not share a file name.
    scans = [
        dd.movie("tg", 7, scan="z", **region, **options)
        for region in ({}, {"x": slice(-1, 4)}, {"ix": slice(1, 3)})
    ]
    assert [path.name for path in scans] == [
        "tg_0007_XY_scan-z=0.15-2.65_every=0001.mp4",
        "tg_0007_XY_scan-z=0.15-2.65_every=0001_x=-1.00-4.00.mp4",
        "tg_0007_XY_scan-z=0.15-2.65_every=0001_ix=1-3.mp4",
    ]
    for path in (first, second, third):
        assert path.parent == tmp_path.resolve() / "movies"
        video = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_frames",
                "-show_entries",
                "stream=codec_name,nb_read_frames",
                "-of",
                "json",
                str(path),
            ]
        )
        assert json.loads(video)["streams"][0] == {
            "codec_name": "h264",
            "nb_read_frames": "2",
        }
    with pytest.raises(FileExistsError):
        dd.movie("tg", 7, scan="z", output="scan.mp4", **options)


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("memory_mib", [0.005, 1.0])
def test_staged_scans_match_native_cuts(tmp_path, axis, memory_mib):
    from pluto_proto.scan import prepare_scan

    edges = tuple(np.r_[0.0, np.cumsum(np.linspace(0.25, 1.0, n))] for n in (11, 10, 9))
    fields, centers, _ = rectangular_fields(edges)
    write_grid(tmp_path, edges, 3)
    write_snapshot(tmp_path, fields)
    dd = PlutoData(tmp_path, config=CONFIG, memory_mib=memory_mib)
    other = "yx"[axis]
    first, last = centers[1 - axis][[1, 9]]
    selections = {other: slice(first, last), "iz": slice(2, 8)}
    frames = range(9, 0, -2)
    with prepare_scan(dd, "va", 7, axis, frames, selections, {}) as read:
        assert read is not None
        for frame in frames:
            expected = dd.get_var("va", 7, **selections, **{"i" + "xy"[axis]: frame}).T
            np.testing.assert_array_equal(read(frame), expected)


def test_scan_movie_reports_total_progress(tmp_path, capsys, monkeypatch):
    pytest.importorskip("matplotlib")
    tqdm_auto = pytest.importorskip("tqdm.auto")
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg and FFprobe are required for an encoding test")
    fields, _, _ = rectangular_fields()
    write_grid(tmp_path, EDGES, 3)
    write_snapshot(tmp_path, fields)
    dd = PlutoData(tmp_path, config=CONFIG)
    reads = []
    get_var = dd.get_var

    def track_read(var, snap, **options):
        reads.append(options["ix"])
        return get_var(var, snap, **options)

    monkeypatch.setattr(dd, "get_var", track_read)
    bars = []
    tqdm = tqdm_auto.tqdm

    def track_bar(*args, **kwargs):
        bar = tqdm(*args, **kwargs)
        bars.append(bar)
        return bar

    monkeypatch.setattr(tqdm_auto, "tqdm", track_bar)
    output = dd.movie("va", 7, scan="x", every=2, figsize=(3, 3), dpi=50, cbar=False)
    assert reads == [slice(0, 3, 2)]
    assert len(bars) == 1
    assert bars[0].unit == "frame" and bars[0].n == bars[0].total == 2
    progress = capsys.readouterr().err
    assert "Preparing va scan" in progress
    assert "Encoding" in progress and "2/2" in progress
    frames = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=nb_read_frames",
            "-of",
            "csv=p=0",
            str(output),
        ]
    )
    assert frames.strip() == b"2"
