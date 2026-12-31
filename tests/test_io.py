from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from ndv._io import Channel, ImageFile, imread
from ndv._io._core import (
    PlaneArray,
    SeriesError,
    check_series,
    color_to_cmap,
    normalize_color,
    ome_int_color,
    pick_level,
    to_um,
)
from ndv.models import ArrayDisplayModel
from ndv.models._resolve import resolve

if TYPE_CHECKING:
    from collections.abc import Callable

    from _pytest.fixtures import FixtureRequest

tifffile = pytest.importorskip("tifffile")  # (skips all of this without `io` extra)

import imagecodecs  # noqa: E402
import mrc  # noqa: E402
import nd2  # noqa: E402
import tensorstore as ts  # noqa: E402
import yaozarrs  # noqa: E402
from yaozarrs import DimSpec, v05, write  # noqa: E402

import ndv  # noqa: E402
from ndv._cli import main  # noqa: E402
from ndv._io import _bioformats, _dispatch  # noqa: E402
from ndv._io._zarr import _chunk_depth  # noqa: E402


def _read_all(img: ImageFile) -> np.ndarray:
    return img.isel({})


# ------------------------------ PlaneArray ------------------------------


def _plane_array(ref: np.ndarray, n_lead: int) -> tuple[PlaneArray, list]:
    reads: list[tuple[int, ...]] = []

    def read_frame(idx: tuple[int, ...]) -> np.ndarray:
        reads.append(idx)
        return ref[idx]

    return PlaneArray(ref.shape, ref.dtype, n_lead, read_frame), reads


KEYS: list[Any] = [
    (),
    0,
    -1,
    (1, 2),
    (slice(None), 1),
    (slice(1, None, 2), slice(None), 3),
    (Ellipsis, 2),
    (0, Ellipsis, slice(2, 5)),
    (slice(0, 1), slice(0, 1), slice(0, 1), slice(0, 1)),
    (slice(2, 2),),  # empty
    (np.int64(1), slice(None, None, -1)),
]


@pytest.mark.parametrize("key", KEYS)
@pytest.mark.parametrize("n_lead", [0, 1, 2])
def test_plane_array_matches_numpy(key: Any, n_lead: int) -> None:
    ref = np.arange(3 * 4 * 5 * 6, dtype=np.uint16).reshape(3, 4, 5, 6)
    arr, _ = _plane_array(ref, n_lead)
    expected = ref[key]
    result = arr[key]
    assert result.shape == expected.shape
    np.testing.assert_array_equal(result, expected)


def test_plane_array_reads_only_needed_frames() -> None:
    ref = np.zeros((3, 4, 5, 6), dtype=np.uint8)
    arr, reads = _plane_array(ref, 2)
    arr[1, 2:4]
    assert reads == [(1, 2), (1, 3)]
    assert arr.nbytes == ref.nbytes
    assert np.asarray(arr).shape == ref.shape


def test_plane_array_index_errors() -> None:
    arr, _ = _plane_array(np.zeros((2, 3, 4)), 1)
    with pytest.raises(IndexError):
        arr[2]
    with pytest.raises(IndexError):
        arr[0, 0, 0, 0]


# ------------------------------ helpers ------------------------------


@pytest.mark.parametrize(
    "color, expected",
    [
        ("#00FF5B", "#00ff5b"),
        ("FF0000", "#ff0000"),
        ("#FFFF4500", "#ff4500"),  # Zeiss ARGB
        ("#fff", "#ffffff"),
        ((0, 0, 255), "#0000ff"),
        ((0, 0, 0), None),
        ("nonsense", None),
        (None, None),
    ],
)
def test_normalize_color(color: Any, expected: str | None) -> None:
    assert normalize_color(color) == expected


def test_color_conversions() -> None:
    assert ome_int_color(-16776961) == "#ff0000"  # OME signed RGBA int
    assert ome_int_color(16711935) == "#00ff00"
    assert color_to_cmap("#00ff00") == "green"
    assert color_to_cmap("#ffffff") == "gray"
    assert color_to_cmap(None) is None
    cm = color_to_cmap("#ff8800")
    assert cm.name == "#ff8800"
    assert cm.color_stops[-1].color.hex.lower() == "#ff8800"


def test_to_um() -> None:
    assert to_um(1e-6, "m") == pytest.approx(1)
    assert to_um(500, "nanometer") == pytest.approx(0.5)
    assert to_um(0.2, "µm") == 0.2
    assert to_um(0.2) == 0.2
    assert to_um(None, "m") is None
    assert to_um(0, "m") is None
    assert to_um(float("nan")) is None


def test_pick_level() -> None:
    shapes = [(40000, 40000), (10000, 10000), (2500, 2500)]
    assert pick_level(shapes, None) == (1, 3)
    assert pick_level(shapes, 0) == (0, 3)
    assert pick_level(shapes, -1) == (2, 3)
    assert pick_level([(20000, 20000)], None) == (0, 1)  # nothing fits: smallest
    with pytest.raises(IndexError):
        pick_level(shapes, 3)


# ------------------------------ ImageFile ------------------------------


def test_image_file_display_kwargs() -> None:
    data = np.zeros((2, 3, 5, 16, 16), dtype=np.uint16)
    channels = [
        Channel("DAPI", "#0000ff", clims=(10, 100)),
        Channel("GFP", "#00ff5b"),
        Channel("TL", "#ffffff", visible=False),
    ]
    img = ImageFile(
        data,
        "TCZYX",
        scales={"X": 0.1, "Y": 0.1, "Z": 0.5},
        channels=channels,
        initial_index={"T": 1, "Z": 99},  # out-of-range Z is ignored
    )
    kw: dict = dict(img.display_kwargs())
    assert kw["channel_axis"] == "C"
    assert kw["channel_mode"] == "composite"
    assert kw["visible_axes"] == ("Y", "X")
    assert kw["current_index"] == {"Z": 2, "T": 1}
    assert kw["luts"][0] == {"cmap": "blue", "clims": (10, 100)}
    assert kw["luts"][2] == {"cmap": "gray", "visible": False}
    assert list(img.coords["C"]) == ["DAPI", "GFP", "TL"]

    model = ArrayDisplayModel(**kw)
    assert model.luts[0].clims.get_limits(np.zeros(1)) == (10, 100)
    resolved = resolve(model, img)
    assert resolved.channel_axis == 1
    assert resolved.visible_axes == (3, 4)
    assert resolved.visible_scales == pytest.approx((0.1, 0.1))
    assert img.channel_names(1) == {0: "DAPI", 1: "GFP", 2: "TL"}


def test_image_file_rgb_and_many_channels() -> None:
    rgb = ImageFile(np.zeros((4, 8, 8, 3), np.uint8), "ZYXS")
    kw: dict = dict(rgb.display_kwargs())
    assert kw["channel_axis"] == "S"
    assert kw["channel_mode"] == "rgba"
    assert kw["visible_axes"] == ("Y", "X")
    assert resolve(ArrayDisplayModel(**kw), rgb).visible_axes == (1, 2)

    many = ImageFile(np.zeros((12, 8, 8), np.uint8), "CYX")
    assert many.display_kwargs().get("channel_mode") == "color"
    single = ImageFile(np.zeros((8, 8), np.uint8), "YX")
    assert single.display_kwargs() == {"visible_axes": ("Y", "X")}


def test_image_file_validation_and_info() -> None:
    with pytest.raises(ValueError, match="don't match"):
        ImageFile(np.zeros((2, 8, 8)), "YX")
    # channel metadata that doesn't match the data is dropped
    img = ImageFile(np.zeros((2, 8, 8), np.uint16), "CYX", channels=[Channel("a")])
    assert img.channels == ()
    assert isinstance(img.coords["C"], range)
    img = ImageFile(
        np.zeros((2, 8, 8), np.uint16),
        "CYX",
        path="/some/file.tif",
        reader="tifffile",
        series=1,
        series_count=3,
    )
    assert img.summary_info() == (
        "file.tif [tifffile, series 1/3] (C:2, Y:8, X:8), uint16, 256B"
    )


def test_image_file_close() -> None:
    class Handle:
        closed = False

        def close(self) -> None:
            self.closed = True

    handle = Handle()
    img = ImageFile(np.zeros((8, 8)), "YX", handle=handle)
    img.close()
    assert handle.closed


# ------------------------------ TIFF ------------------------------

OME_META = {
    "axes": "TCZYX",
    "PhysicalSizeX": 0.1,
    "PhysicalSizeY": 0.1,
    "PhysicalSizeZ": 500,
    "PhysicalSizeZUnit": "nm",
    "Channel": {"Name": ["DAPI", "GFP"], "Color": [0x0000FFFF, 0x00FF00FF]},
}


@pytest.fixture
def tczyx() -> np.ndarray:
    return np.random.default_rng(0).integers(0, 4000, (2, 2, 3, 32, 48), np.uint16)


@pytest.mark.parametrize("compression", [None, "zlib"])
def test_ome_tiff(tmp_path: Path, tczyx: np.ndarray, compression: str | None) -> None:
    path = tmp_path / "test.ome.tif"
    tifffile.imwrite(path, tczyx, ome=True, metadata=OME_META, compression=compression)
    img = imread(path)
    assert img.reader == "tifffile"
    # uncompressed -> memmap, compressed -> read pages on demand
    assert isinstance(img.data, np.memmap if compression is None else PlaneArray)
    assert img.dims == tuple("TCZYX")
    assert img.scales == pytest.approx({"X": 0.1, "Y": 0.1, "Z": 0.5})
    assert [(c.name, c.color) for c in img.channels] == [
        ("DAPI", "#0000ff"),
        ("GFP", "#00ff00"),
    ]
    np.testing.assert_array_equal(_read_all(img), tczyx)
    np.testing.assert_array_equal(img.isel({0: 1, 2: 2}), tczyx[1, :, 2])
    img.close()


def test_imagej_tiff(tmp_path: Path) -> None:
    data = np.random.default_rng(0).integers(0, 255, (3, 2, 16, 16), np.uint8)
    luts = [np.zeros((3, 256), np.uint8) for _ in range(2)]
    luts[0][0] = np.arange(256)  # red
    luts[1][1] = np.arange(256)  # green
    path = tmp_path / "ij.tif"
    tifffile.imwrite(
        path,
        data,
        imagej=True,
        resolution=(1 / 0.25, 1 / 0.25),
        metadata={
            "axes": "ZCYX",
            "spacing": 2.0,
            "unit": "um",
            "LUTs": luts,
            "Ranges": (0, 100, 10, 200),
        },
    )
    img = imread(path)
    assert img.dims == tuple("ZCYX")
    assert img.scales == pytest.approx({"X": 0.25, "Y": 0.25, "Z": 2.0})
    assert [c.color for c in img.channels] == ["#ff0000", "#00ff00"]
    assert [c.clims for c in img.channels] == [(0, 100), (10, 200)]
    np.testing.assert_array_equal(_read_all(img), data)


def test_tiff_pyramid_and_series(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    base = rng.integers(0, 255, (64, 64), np.uint8)
    path = tmp_path / "pyramid.ome.tif"
    with tifffile.TiffWriter(path, ome=True) as tw:
        meta = {"axes": "YX", "PhysicalSizeX": 0.5, "PhysicalSizeY": 0.5}
        tw.write(base, subifds=1, tile=(16, 16), metadata=meta)
        tw.write(base[::2, ::2], subfiletype=1, tile=(16, 16))
        tw.write(rng.integers(0, 255, (8, 8), np.uint8), metadata={"axes": "YX"})

    img = imread(path, level=1)
    assert img.level == 1 and img.level_count == 2 and img.series_count == 2
    assert img.sizes() == {"Y": 32, "X": 32}
    assert img.scales == pytest.approx({"X": 1.0, "Y": 1.0})
    np.testing.assert_array_equal(_read_all(img), base[::2, ::2])
    assert imread(path).level == 0  # auto picks full res when it fits
    assert imread(path, series=1).sizes() == {"Y": 8, "X": 8}
    with pytest.raises(IndexError, match="series"):
        imread(path, series=2)
    with pytest.raises(IndexError, match="level"):
        imread(path, level=2)


def test_big_endian_tiff(tmp_path: Path) -> None:
    data = np.arange(2 * 16 * 16, dtype=np.uint16).reshape(2, 16, 16)
    tifffile.imwrite(tmp_path / "be.tif", data, imagej=True, byteorder=">")
    img = imread(tmp_path / "be.tif")
    assert isinstance(img.data, np.memmap)
    assert img.dtype == np.dtype("uint16") and img.dtype.isnative
    out = _read_all(img)
    assert out.dtype.isnative
    np.testing.assert_array_equal(out, data)


def test_rgb_tiff(tmp_path: Path) -> None:
    data = np.random.default_rng(0).integers(0, 255, (16, 16, 3), np.uint8)
    tifffile.imwrite(tmp_path / "rgb.tif", data, photometric="rgb")
    img = imread(tmp_path / "rgb.tif")
    assert img.dims == ("Y", "X", "S")
    assert img.display_kwargs().get("channel_mode") == "rgba"


# ------------------------------ zarr ------------------------------


def test_ome_zarr(tmp_path: Path) -> None:
    dims = [
        DimSpec(name="c"),
        DimSpec(name="z", scale=0.5, unit="micrometer"),
        DimSpec(name="y", scale=100, unit="nanometer"),
        DimSpec(name="x", scale=100, unit="nanometer"),
    ]
    ms = v05.Multiscale.from_dims(dims, n_levels=2)
    omero = v05.Omero(
        channels=[
            v05.OmeroChannel(
                color="FF0000",
                label="a",
                window=v05.OmeroWindow(start=5, end=50, min=0, max=255),
            ),
            v05.OmeroChannel(
                color="00FF00",
                label="b",
                active=False,
                window=v05.OmeroWindow(start=0, end=255, min=0, max=255),
            ),
        ],
        rdefs=v05.OmeroRenderingDefs(defaultZ=1),
    )
    data = np.random.default_rng(0).integers(0, 255, (2, 4, 32, 32), np.uint8)
    path = tmp_path / "img.ome.zarr"
    write.v05.write_image(
        path, v05.Image(multiscales=[ms], omero=omero), [data, data[:, :, ::2, ::2]]
    )
    assert yaozarrs.open_group(str(path)).ome_metadata() is not None

    img = imread(path)
    assert img.reader == "ome-zarr"
    assert img.dims == tuple("CZYX")
    assert img.level_count == 2
    assert img.scales == pytest.approx({"Z": 0.5, "Y": 0.1, "X": 0.1})
    assert [c.name for c in img.channels] == ["a", "b"]
    assert img.channels[0].clims == (5, 50)
    assert img.channels[1].visible is False
    assert img.display_kwargs().get("current_index") == {"Z": 1}
    np.testing.assert_array_equal(_read_all(img), data)
    np.testing.assert_array_equal(img.isel({0: 1, 1: 2}), data[1, 2])

    low = imread(path, level=1)
    assert low.sizes()["X"] == 16
    assert low.scales["X"] == pytest.approx(0.2)


def _write_ome_zarr(path: Path, zarr_format: int, ome: dict) -> np.ndarray:
    """Write a 2-level CZYX image with `ome` metadata, without any validation."""
    data = np.arange(2 * 3 * 16 * 20, dtype="uint16").reshape(2, 3, 16, 20)
    driver = "zarr3" if zarr_format == 3 else "zarr"
    for level in range(2):
        arr = data[..., :: 2**level, :: 2**level]
        kvstore = {"driver": "file", "path": str(path / str(level))}
        spec = {"driver": driver, "kvstore": kvstore}
        ts.open(
            spec, create=True, dtype=arr.dtype.name, shape=arr.shape
        ).result().write(arr).result()
    _write_group(path, zarr_format, ome)
    return data


def _write_group(path: Path, zarr_format: int, ome: dict) -> None:
    path.mkdir(parents=True, exist_ok=True)
    if zarr_format == 3:
        meta = {"zarr_format": 3, "node_type": "group", "attributes": {"ome": ome}}
        (path / "zarr.json").write_text(json.dumps(meta))
    else:
        (path / ".zgroup").write_text('{"zarr_format": 2}')
        (path / ".zattrs").write_text(json.dumps(ome))


def _ome_attrs(version: str | None = "0.5") -> dict:
    axes: list = [{"name": "c", "type": "channel"}]
    axes += [{"name": x, "type": "space", "unit": "micrometer"} for x in "zyx"]
    datasets = [
        {
            "path": str(i),
            "coordinateTransformations": [
                {"type": "scale", "scale": [1, 2, 0.5 * 2**i, 0.5 * 2**i]}
            ],
        }
        for i in range(2)
    ]
    window = {"min": 0, "max": 65535, "start": 5, "end": 50}
    channels = [
        {"label": x, "color": color, "active": True, "window": window}
        for x, color in (("a", "00FF00"), ("b", "FF0000"))
    ]
    ome: dict = {
        "multiscales": [{"axes": axes, "datasets": datasets}],
        "omero": {"channels": channels},
    }
    if version == "0.5":
        ome["version"] = version
    elif version:
        ome["multiscales"][0]["version"] = version
    return ome


SCALES = {"Z": 2, "Y": 0.5, "X": 0.5}


@pytest.mark.parametrize(
    "defect",
    ["no-version", "version", "axis-type", "axes", "scale", "omero", "no-omero-keys"],
)
def test_not_quite_valid_ome_zarr(
    tmp_path: Path, defect: str, caplog: pytest.LogCaptureFixture
) -> None:
    """Whatever is usable is used: only the invalid part is lost."""
    ome = _ome_attrs()
    ms, channels = ome["multiscales"][0], ome["omero"]["channels"]
    scales, first = SCALES, Channel("a", "#00ff00", (5, 50))
    if defect == "no-version":
        del ome["version"]
    elif defect == "version":
        ome["version"] = "0.99"
    elif defect == "axis-type":
        for ax in ms["axes"]:
            del ax["type"]
    elif defect == "axes":
        del ms["axes"]
    elif defect == "scale":
        del ms["datasets"][0]["coordinateTransformations"]
        scales = {}
    elif defect == "omero":
        channels[0].update(label=1, color="nope", window={"start": 0})
        first = Channel("1")
    elif defect == "no-omero-keys":
        channels[0] = {"window": None}
        first = Channel()

    data = _write_ome_zarr(tmp_path / "x.zarr", 3, ome)
    img = imread(tmp_path / "x.zarr", level=0)
    assert (img.reader, img.dims) == ("ome-zarr", ("C", "Z", "Y", "X"))
    np.testing.assert_array_equal(_read_all(img), data)
    assert img.scales == scales
    assert img.channels == (first, Channel("b", "#ff0000", (5, 50)))
    assert caplog.text.count("Invalid OME-Zarr metadata") == 1


@pytest.mark.parametrize("version", ["0.1", "0.3"])
def test_old_ome_zarr(tmp_path: Path, version: str) -> None:
    ome = _ome_attrs(version)
    ms = ome["multiscales"][0]
    del ms["axes"]
    if version == "0.3":
        ms["axes"] = list("czyx")
    ms["datasets"] = [{"path": "0"}, {"path": "1"}]
    data = _write_ome_zarr(tmp_path / "x.zarr", 2, ome)
    img = imread(tmp_path / "x.zarr", level=0)
    assert img.dims == ("C", "Z", "Y", "X")
    np.testing.assert_array_equal(_read_all(img), data)

    # ... also in a plate, with a well that's missing
    plate = tmp_path / "plate.zarr"
    wells = [{"path": "A/1"}, {"path": "A/2"}]
    _write_group(plate, 2, {"plate": {"version": version, "wells": wells}})
    _write_group(plate / "A", 2, {})
    well = {"version": version, "images": [{"path": "0"}]}
    _write_group(plate / "A" / "2", 2, {"well": well})
    _write_ome_zarr(plate / "A" / "2" / "0", 2, ome)
    img = imread(plate, level=0)
    assert (img.series_count, img.dims) == (1, ("C", "Z", "Y", "X"))
    np.testing.assert_array_equal(_read_all(img), data)


def test_ome_zarr_missing_levels(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "x.zarr"
    data = _write_ome_zarr(path, 3, _ome_attrs())
    shutil.rmtree(path / "0")
    img = imread(path)
    np.testing.assert_array_equal(_read_all(img), data[..., ::2, ::2])
    assert (img.level_count, img.scales) == (1, {"Z": 2, "Y": 1, "X": 1})
    assert "Missing resolution levels" in caplog.text

    shutil.rmtree(path / "1")
    with pytest.raises(ValueError, match="no image data found"):
        imread(path)


def test_plain_zarr_arrays(tmp_path: Path) -> None:
    root = tmp_path / "plain.zarr"
    root.mkdir()
    (root / "zarr.json").write_text('{"zarr_format": 3, "node_type": "group"}')
    data = np.arange(2 * 8 * 8, dtype=np.uint16).reshape(2, 8, 8)
    for name in ("a", "b"):
        store = ts.open(
            {
                "driver": "zarr3",
                "kvstore": {"driver": "file", "path": str(root / name)},
                "metadata": {"dimension_names": ["z", "y", "x"]},
            },
            create=True,
            dtype=ts.uint16,
            shape=data.shape,
        ).result()
        store.write(data).result()

    img = imread(root, series=1)
    assert img.series_count == 2
    assert img.dims == ("Z", "Y", "X")
    np.testing.assert_array_equal(_read_all(img), data)
    # pointing directly at an array also works
    np.testing.assert_array_equal(_read_all(imread(root / "a")), data)


# ------------------------------ simple ------------------------------


def test_numpy_files(tmp_path: Path) -> None:
    data = np.arange(3 * 8 * 8).reshape(3, 8, 8)
    np.save(tmp_path / "a.npy", data)
    img = imread(tmp_path / "a.npy")
    assert isinstance(img.data, np.memmap)
    assert img.dims == ("dim_0", "Y", "X")
    np.testing.assert_array_equal(_read_all(img), data)

    np.savez(tmp_path / "b.npz", x=data, y=data[0])
    img = imread(tmp_path / "b.npz", series=1)
    assert img.series_count == 2
    np.testing.assert_array_equal(_read_all(img), data[0])


def test_png(tmp_path: Path) -> None:
    data = np.random.default_rng(0).integers(0, 255, (16, 16, 3), np.uint8)
    imagecodecs.imwrite(tmp_path / "a.png", data)
    img = imread(tmp_path / "a.png")
    assert img.reader == "imagecodecs"
    assert img.dims == ("Y", "X", "S")
    np.testing.assert_array_equal(_read_all(img), data)


# ------------------------------ dispatch ------------------------------


def test_imread_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(FileNotFoundError):
        imread(tmp_path / "missing.tif")
    with pytest.raises(ValueError, match="Unknown reader"):
        imread(tmp_path, reader="nope")
    with pytest.raises(ValueError, match="only OME-Zarr is supported for URLs"):
        imread("http://127.0.0.1:9/file.tif")  # (nothing listens on port 9)

    bad = tmp_path / "bad.tif"
    bad.write_bytes(b"not a tiff")
    # make Bio-Formats unavailable so we get a clean error with an install hint
    monkeypatch.setitem(
        _dispatch.READERS,
        "bioformats",
        ("ndv._io._bioformats", "read", "not_a_real_package"),
    )
    with pytest.raises(ValueError, match=r"tifffile: .*\n.*bioformats: ImportError"):
        imread(bad)


def test_imread_falls_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bad = tmp_path / "bad.tif"
    bad.write_bytes(b"not a tiff")
    fake = ImageFile(np.zeros((4, 4)), "YX", reader="fake")
    monkeypatch.setattr(_dispatch, "_load_reader", _fake_loader({"bioformats": fake}))
    assert imread(bad).reader == "fake"


def _fake_loader(results: dict[str, ImageFile]) -> Callable:
    real = _dispatch._load_reader

    def load(name: str) -> Callable:
        if name in results:
            return lambda *a, **k: results[name]
        return real(name)  # type: ignore[no-any-return]

    return load


# ------------------------------ CLI ------------------------------


def test_cli_info(
    tmp_path: Path, tczyx: np.ndarray, capsys: pytest.CaptureFixture
) -> None:
    path = tmp_path / "test.ome.tif"
    tifffile.imwrite(path, tczyx, ome=True, metadata=OME_META)
    main([str(path), "--info"])
    out = capsys.readouterr().out  # (--info goes to stdout, so it can be piped)
    assert "test.ome.tif [tifffile] (T:2, C:2, Z:3, Y:32, X:48), uint16" in out
    assert "pixel size (µm): X=0.1, Y=0.1, Z=0.5" in out
    assert "channel 1: GFP #00ff00" in out

    with pytest.raises(SystemExit, match="FileNotFoundError"):
        main([str(tmp_path / "missing.tif")])


def test_cli_shows_viewer(
    tmp_path: Path, tczyx: np.ndarray, monkeypatch: pytest.MonkeyPatch
) -> None:
    shown: dict = {}
    monkeypatch.setattr(ndv, "imshow", lambda data, **kw: shown.update(kw, data=data))
    path = tmp_path / "test.ome.tif"
    tifffile.imwrite(path, tczyx, ome=True, metadata=OME_META)
    main([str(path)])
    assert isinstance(shown.pop("data"), ImageFile)
    assert shown["channel_mode"] == "composite"
    assert shown["luts"] == {0: {"cmap": "blue"}, 1: {"cmap": "green"}}


# ------------------------- edge cases (from review) -------------------------


def _resolves(img: ImageFile) -> None:
    resolve(ArrayDisplayModel(**img.display_kwargs()), img)


def test_unique_dims(tmp_path: Path) -> None:
    # tifffile calls unknown axes 'Q', so plain 4D arrays come back as 'QQYX'
    data = np.arange(2 * 5 * 8 * 8, dtype=np.uint16).reshape(2, 5, 8, 8)
    tifffile.imwrite(tmp_path / "plain.tif", data)
    img = imread(tmp_path / "plain.tif")
    assert img.dims == ("dim_0", "dim_1", "Y", "X")
    assert img.isel({0: 1, 1: 4}).shape == (8, 8)
    _resolves(img)


def test_zarr_null_dims_and_root_arrays(tmp_path: Path) -> None:
    data = np.arange(2 * 3 * 4 * 5, dtype=np.uint16).reshape(2, 3, 4, 5)
    for name, driver, extra in [
        ("null_dims.zarr", "zarr3", {"dimension_names": [None, None, "y", "x"]}),
        ("v3_root.zarr", "zarr3", {"dimension_names": ["t", "c", "y", "x"]}),
        ("v2_root", "zarr", {}),  # (no .zarr suffix, no dimension names)
    ]:
        spec = {
            "driver": driver,
            "kvstore": {"driver": "file", "path": str(tmp_path / name)},
            "metadata": {"shape": data.shape, **extra},
        }
        if driver == "zarr3":
            spec["metadata"]["data_type"] = "uint16"
        else:
            spec["metadata"]["dtype"] = "<u2"
        ts.open(spec, create=True).result().write(data).result()
        img = imread(tmp_path / name)
        assert img.reader == "zarr"
        np.testing.assert_array_equal(_read_all(img), data)
        _resolves(img)
    assert imread(tmp_path / "null_dims.zarr").dims == ("dim_0", "dim_1", "Y", "X")
    assert imread(tmp_path / "v3_root.zarr").dims == ("T", "C", "Y", "X")


def _ome_image(i: int, name: str, nz: int, fname: str, uid: str, px: float) -> str:
    return (
        f'<Image ID="Image:{i}" Name="{name}"><Pixels ID="Pixels:{i}" '
        f'DimensionOrder="XYZCT" Type="uint16" SizeX="16" SizeY="8" SizeZ="{nz}" '
        f'SizeC="1" SizeT="1" PhysicalSizeX="{px}" PhysicalSizeY="{px}">'
        f'<Channel ID="Channel:{i}:0" Name="{name}_ch" SamplesPerPixel="1"/>'
        f'<TiffData IFD="0" PlaneCount="{nz}"><UUID FileName="{fname}">{uid}</UUID>'
        "</TiffData></Pixels></Image>"
    )


def _ome_xml(uid: str, *images: str) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?><OME xmlns='
        f'"http://www.openmicroscopy.org/Schemas/OME/2016-06" UUID="{uid}">'
        + "".join(images)
        + "</OME>"
    )


def _write_ome(path: Path, data: np.ndarray, xml: str) -> None:
    with tifffile.TiffWriter(path) as tw:
        for i, plane in enumerate(data):
            tw.write(plane, description=xml if i == 0 else None, metadata=None)


def test_multifile_ome_tiff(tmp_path: Path) -> None:
    ua, ub, uc = "urn:uuid:a", "urn:uuid:b", "urn:uuid:c"
    a = np.full((3, 8, 16), 100, np.uint16)
    b = np.stack([np.full((8, 16), 7, np.uint16), np.full((8, 16), 9, np.uint16)])
    images = (
        _ome_image(0, "A", 3, "a.ome.tif", ua, 0.5),
        _ome_image(1, "B", 2, "b.ome.tif", ub, 1.5),
    )
    _write_ome(tmp_path / "a.ome.tif", a, _ome_xml(ua, *images))
    _write_ome(tmp_path / "b.ome.tif", b, _ome_xml(ub, *images))
    # series 1 lives in b.ome.tif (it used to be memory-mapped from a.ome.tif)
    img = imread(tmp_path / "a.ome.tif", series=1)
    assert img.scales["X"] == 1.5
    np.testing.assert_array_equal(_read_all(img), b)

    # by default, show the image that is stored in the file that was opened
    img = imread(tmp_path / "b.ome.tif")
    assert (img.series, img.series_count) == (1, 2)
    np.testing.assert_array_equal(_read_all(img), b)
    np.testing.assert_array_equal(_read_all(imread(tmp_path / "a.ome.tif")), a)
    np.testing.assert_array_equal(
        _read_all(imread(tmp_path / "b.ome.tif", series=0)), a
    )

    # an image whose file is missing is skipped by tifffile: metadata must come
    # from the right <Image>
    missing = _ome_image(0, "gone", 1, "gone.ome.tif", "urn:uuid:x", 9.0)
    present = _ome_image(1, "here", 3, "c.ome.tif", uc, 0.25)
    _write_ome(tmp_path / "c.ome.tif", a, _ome_xml(uc, missing, present))
    img = imread(tmp_path / "c.ome.tif")
    assert img.scales["X"] == 0.25


def test_bioformats_opens_series_in_file() -> None:
    def image(*files: str | None) -> SimpleNamespace:
        blocks = [
            SimpleNamespace(uuid=f and SimpleNamespace(file_name=f)) for f in files
        ]
        return SimpleNamespace(pixels=SimpleNamespace(tiff_data_blocks=blocks))

    images = [image("a.tif"), image("b.tif", "c.tif"), image(None)]
    bf = MagicMock(ome_metadata=SimpleNamespace(images=images))
    bf.__len__.return_value = 3
    names = ("a.tif", "b.tif", "c.tif", "other")
    assert [_bioformats._own_series(bf, n) for n in names] == [0, 1, 1, 0]


@pytest.mark.parametrize(
    "dtype, clims, expected",
    [
        ("uint16", (0, 65535), None),
        ("uint16", (0, 4095), (0, 4095)),
        ("int16", (-32768, 32767), None),
        ("uint8", (0, 255), (0, 255)),
        ("float32", (0, 65535), (0, 65535)),
    ],
)
def test_full_range_clims_are_ignored(
    dtype: str, clims: tuple, expected: tuple | None
) -> None:
    channels = [Channel("a", clims=clims), Channel("b", clims=(1, 5))]
    img = ImageFile(np.zeros((2, 4, 4), dtype), "CYX", channels=channels)
    assert [c.clims for c in img.channels] == [expected, (1, 5)]


def test_binary_only_ome_tiff(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?><OME xmlns='
        '"http://www.openmicroscopy.org/Schemas/OME/2016-06" UUID="urn:uuid:1">'
        '<BinaryOnly MetadataFile="x.companion.ome" UUID="urn:uuid:2"/></OME>'
    )
    path = tmp_path / "binonly.ome.tif"
    tifffile.imwrite(path, np.zeros((8, 8), np.uint8), description=xml, metadata=None)
    monkeypatch.setitem(
        _dispatch.READERS,
        "bioformats",
        ("ndv._io._bioformats", "read", "not_a_real_package"),
    )
    with pytest.raises(ValueError, match="BinaryOnly"):  # -> falls back to BF
        imread(path)


def test_planar_rgb_tiff(tmp_path: Path) -> None:
    rgb = np.random.default_rng(0).integers(0, 255, (3, 8, 16), dtype=np.uint8)
    tifffile.imwrite(tmp_path / "planar.tif", rgb, photometric="rgb")
    img = imread(tmp_path / "planar.tif")
    assert img.dims == ("S", "Y", "X")
    kw = img.display_kwargs()
    assert kw.get("channel_axis") == "S" and kw.get("channel_mode") == "rgba"
    _resolves(img)


def test_tiff_resolution_in_cm(tmp_path: Path) -> None:
    tifffile.imwrite(
        tmp_path / "res.tif",
        np.zeros((8, 8), np.uint16),
        resolution=(50000, 50000),
        resolutionunit="CENTIMETER",
    )
    assert imread(tmp_path / "res.tif").scales == pytest.approx({"X": 0.2, "Y": 0.2})
    # inches are usually just "72 dpi", not a pixel size
    tifffile.imwrite(
        tmp_path / "dpi.tif", np.zeros((8, 8), np.uint16), resolution=(72, 72)
    )
    assert imread(tmp_path / "dpi.tif").scales == {}


def test_gray_alpha_png(tmp_path: Path) -> None:
    la = np.zeros((10, 12, 2), np.uint8)
    imagecodecs.imwrite(tmp_path / "la.png", la)
    assert imread(tmp_path / "la.png").dims == ("Y", "X", "S")


def test_numpy_edge_cases(tmp_path: Path) -> None:
    np.save(tmp_path / "line.npy", np.arange(5))
    img = imread(tmp_path / "line.npy")
    assert img.dims == ("Y", "X") and img.data.shape == (1, 5)
    np.savez(tmp_path / "empty.npz")
    with pytest.raises(ValueError, match=r"empty \.npz"):
        imread(tmp_path / "empty.npz")
    np.save(tmp_path / "complex.npy", np.zeros((4, 4), np.complex64))
    with pytest.raises(ValueError, match="can't display data of type complex64"):
        imread(tmp_path / "complex.npy")
    # --level on a file without pyramid levels is an error, not silently ignored
    with pytest.raises(SeriesError, match="level 1 out of range"):
        imread(tmp_path / "line.npy", level=1)


def test_same_color_channels_use_defaults() -> None:
    white = [Channel("a", "#ffffff"), Channel("b", "#ffffff")]
    img = ImageFile(np.zeros((2, 4, 4)), "CYX", channels=white)
    assert [c.color for c in img.channels] == [None, None]
    assert [c.name for c in img.channels] == ["a", "b"]
    assert "luts" not in img.display_kwargs()


def test_series_errors() -> None:
    with pytest.raises(SeriesError):
        check_series(3, 2)
    with pytest.raises(ValueError, match="no images"):  # (so other readers are tried)
        check_series(0, 0)


def test_pick_level_byte_budget() -> None:
    shapes = [(16000, 16000), (8000, 8000), (4000, 4000)]
    assert pick_level(shapes, None)[0] == 0
    # 6 uint16 channels shown at once: 16000² would be ~3 GB
    assert pick_level(shapes, None, px_bytes=12)[0] == 1
    # chunks that are 128 planes thick: every plane read pulls in 128 planes
    assert pick_level(shapes, None, px_bytes=[128] * 3)[0] == 2
    assert pick_level(shapes, None, max_bytes=2**26)[0] == 1  # (remote budget)


def test_chunk_depth() -> None:
    dims = ["T", "C", "Z", "Y", "X"]
    v2 = SimpleNamespace(chunks=[1, 2, 64, 64, 64])
    arr = SimpleNamespace(metadata=v2, shape=(5, 2, 100, 512, 512))
    assert _chunk_depth(dims, arr) == 64
    grid = {"name": "regular", "configuration": {"chunk_shape": [2, 1, 16, 256, 256]}}
    shard = {
        "name": "sharding_indexed",
        "configuration": {"chunk_shape": [1, 1, 8, 32, 32]},
    }
    v3 = SimpleNamespace(chunks=None, chunk_grid=grid, codecs=[])
    assert _chunk_depth(dims, SimpleNamespace(metadata=v3, shape=arr.shape)) == 32
    v3.codecs = [shard]  # (reads go by the inner chunks of a shard)
    assert _chunk_depth(dims, SimpleNamespace(metadata=v3, shape=arr.shape)) == 8


# --------------------- real files from other formats ---------------------

# small sample files used by the bffile test-suite
SAMPLE_URL = "https://pub-2ac5a4b342a7472da9d44847263e1a56.r2.dev/"


@pytest.fixture
def sample(
    request: FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> Callable[[str], Path]:
    if (pytest_cache := getattr(request.config, "cache", None)) is not None:
        cache = Path(pytest_cache.mkdir("ndv-io-samples"))
    else:
        cache = tmp_path_factory.mktemp("ndv-io-samples")

    def fetch(name: str) -> Path:
        dest = cache / name
        if not dest.exists():
            try:
                # (in a subprocess: urllib leaks an ssl socket ResourceWarning)
                script = (
                    "import sys, urllib.request as u\n"
                    "h = {'User-Agent': 'ndv-tests'}\n"
                    "req = u.Request(sys.argv[1], headers=h)\n"
                    "with u.urlopen(req) as r, open(sys.argv[2], 'wb') as f:\n"
                    "    f.write(r.read())"
                )
                cmd = [sys.executable, "-c", script, SAMPLE_URL + name, str(dest)]
                subprocess.run(cmd, check=True, capture_output=True, timeout=120)
            except Exception as e:  # pragma: no cover
                pytest.skip(f"could not download {name}: {e}")
        return dest

    return fetch


def test_nd2(sample: Callable[[str], Path]) -> None:
    img = imread(sample("ND2_dims_p4z5t3c2y32x32.nd2"))
    assert img.reader == "nd2"
    assert img.sizes() == {"T": 3, "P": 4, "Z": 5, "C": 2, "Y": 32, "X": 32}
    assert img.scales == pytest.approx(
        {"X": 0.652452, "Y": 0.652452, "Z": 1.0}, rel=1e-4
    )
    assert [c.name for c in img.channels] == ["Widefield Green", "Widefield Red"]
    assert [c.color for c in img.channels] == ["#5bff00", "#ff5500"]
    assert img.isel({0: 2, 1: 3, 2: 4}).shape == (2, 32, 32)

    with nd2.ND2File(img.path) as f:
        np.testing.assert_array_equal(_read_all(img), f.asarray())

    rgb = imread(sample("ND2_dims_rgb.nd2"))
    assert rgb.dims[-1] == "S"
    assert rgb.display_kwargs().get("channel_mode") == "rgba"


def test_czi(sample: Callable[[str], Path]) -> None:
    czifile = pytest.importorskip("czifile")
    path = sample("s_3_t_1_c_3_z_5.czi")
    img = imread(path, series=2)
    assert img.reader == "czifile"
    assert img.series_count == 3
    assert img.dims == tuple("CZYX")
    assert img.scales == pytest.approx({"X": 1.08333, "Y": 1.08333, "Z": 1.0}, rel=1e-4)
    assert [(c.name, c.color) for c in img.channels] == [
        ("EGFP", "#00ff5b"),
        ("TaRFP", "#ff4500"),
        ("Bright", "#ffffff"),
    ]
    with czifile.CziFile(path) as czi:
        expected = czi.scenes[list(czi.scenes)[2]].asarray()
    np.testing.assert_array_equal(_read_all(img), expected)

    rgb = imread(sample("RGB-8bit.czi"))
    assert rgb.dims == ("Y", "X", "S")


def test_lif(sample: Callable[[str], Path]) -> None:
    liffile = pytest.importorskip("liffile")
    path = sample("s_1_t_4_c_2_z_1.lif")
    img = imread(path)
    assert img.reader == "liffile"
    assert img.dims == tuple("TCYX")
    assert img.scales["X"] == pytest.approx(0.339149, rel=1e-4)
    assert [c.color for c in img.channels] == ["#ffffff", "#00ff00"]
    assert [c.name for c in img.channels] == ["Gray--TL-PH--EMP_BF", "Green--FLUO--GFP"]
    assert img.significant_bits == 12
    with liffile.LifFile(path) as lif:
        np.testing.assert_array_equal(_read_all(img), lif.images[0].asarray())

    # duplicate descriptive names fall back to liffile's unique ones
    with patch("ndv._io._lif._channel_names", return_value={"Gray": "X", "Green": "X"}):
        assert [c.name for c in imread(path).channels] == ["Ch0", "Ch1"]

    mosaic = imread(sample("XYS.lif"))
    assert mosaic.sizes() == {"M": 4, "Y": 1200, "X": 1600}
    assert mosaic.scales["X"] == pytest.approx(1.023809, rel=1e-4)
    assert not mosaic.channels
    with liffile.LifFile(mosaic.path) as lif:
        np.testing.assert_array_equal(_read_all(mosaic), lif.images[0].asarray())


def test_dv(sample: Callable[[str], Path]) -> None:
    path = sample("toxo.dv")
    img = imread(path)
    assert img.reader == "mrc"
    assert img.sizes() == {"C": 2, "T": 1, "Z": 17, "Y": 128, "X": 128}
    assert img.scales == pytest.approx({"X": 0.13262, "Y": 0.13262, "Z": 0.3}, rel=1e-4)
    assert [c.name for c in img.channels] == ["525 nm", "632 nm"]
    assert img.display_kwargs().get("current_index") == {"Z": 8}
    with mrc.DVFile(path) as f:  # rows are stored bottom-up
        expected = f.asarray(squeeze=False)[..., ::-1, :]
        np.testing.assert_array_equal(_read_all(img), expected)


@pytest.mark.skipif(
    not os.getenv("NDV_TEST_BIOFORMATS"),
    reason="needs Java; set NDV_TEST_BIOFORMATS=1 to run",
)
def test_bioformats(sample: Callable[[str], Path]) -> None:
    pytest.importorskip("bffile")
    img = imread(sample("toxo.dv"), reader="bioformats")
    assert img.reader == "bioformats"
    assert img.sizes() == {"T": 1, "C": 2, "Z": 17, "Y": 128, "X": 128}
    assert img.scales == pytest.approx({"X": 0.13262, "Y": 0.13262, "Z": 0.3}, rel=1e-4)
    assert img.isel({1: 1, 2: 3}).shape == (1, 128, 128)
    # same orientation as the native (mrc) reader
    dv = imread(sample("toxo.dv"))
    np.testing.assert_array_equal(img.isel({1: 1, 2: 3})[0], dv.isel({0: 1, 2: 3})[0])
    assert [c.color for c in img.channels] == [None, None]  # file sets no Color
    # forcing bioformats on a format that has a native reader
    via_bf = imread(sample("ND2_dims_p4z5t3c2y32x32.nd2"), reader="bioformats")
    assert via_bf.series_count == 4
