"""TIFF-based formats (OME-TIFF, ImageJ, SVS, LSM, ...) via tifffile."""

from __future__ import annotations

import logging
import math
import re
import weakref
import xml.etree.ElementTree as ET
from typing import TYPE_CHECKING, Any

import numpy as np

from ndv._io._core import (
    Channel,
    ImageFile,
    PlaneArray,
    _close_quietly,
    check_series,
    normalize_color,
    ome_int_color,
    pick_level,
    pixel_bytes,
    to_um,
)

if TYPE_CHECKING:
    from pathlib import Path

    import tifffile

logger = logging.getLogger("ndv.io")


def read(
    path: Path, *, series: int | None = None, level: int | None = None
) -> ImageFile:
    import tifffile

    tf = tifffile.TiffFile(path)
    try:
        if tf.is_ome and "<BinaryOnly" in (tf.ome_metadata or ""):
            # the real metadata is in a companion file that tifffile can't use
            raise ValueError("BinaryOnly OME-TIFF (metadata in a companion file)")
        if series is None:
            series = _own_series(tf)
        series = check_series(series, len(tf.series))
        s = tf.series[series]
        yx = [_yx_shape(lvl) for lvl in s.levels]
        px_bytes = pixel_bytes(s.axes, s.shape, s.dtype)
        level, n_levels = pick_level(yx, level, px_bytes)
        lvl = s.levels[level]
        dims = tuple(lvl.axes)
        meta = _metadata(tf, series)
        if level:  # metadata describes full resolution
            for ax, base, cur in zip("YX", yx[0], yx[level], strict=True):
                if ax in meta["scales"]:
                    meta["scales"][ax] *= base / cur
        data = _lazy_data(tf, lvl)
    except Exception:
        tf.close()
        raise

    return ImageFile(
        data,
        dims,
        **meta,
        path=path,
        reader="tifffile",
        series=series,
        series_count=len(tf.series),
        level=level,
        level_count=n_levels,
        handle=tf,
    )


def _own_series(tf: tifffile.TiffFile) -> int:
    """Return the first series with data in this file (of a multi-file OME-TIFF)."""
    if tf.is_ome and len(tf.series) > 1:
        for i, s in enumerate(tf.series):
            if any(p is not None and p.parent is tf for p in s.pages):
                return i
    return 0


def _yx_shape(s: tifffile.TiffPageSeries) -> tuple[int, int]:
    sizes = dict(zip(s.axes, s.shape, strict=False))
    return sizes.get("Y", 1), sizes.get("X", 1)


def _lazy_data(tf: tifffile.TiffFile, s: tifffile.TiffPageSeries) -> Any:
    # uncompressed & contiguous: memory-map it (free to open, OS does the caching)
    if s.dataoffset is not None:
        owner = s.keyframe.parent  # (may be another file of a multi-file OME-TIFF)
        dtype = np.dtype(owner.byteorder + s.dtype.char)
        return np.memmap(owner.filehandle.path, dtype, "r", s.dataoffset, s.shape)

    # one TIFF page per plane: read pages on demand
    pages = s.pages
    page_shape = s.keyframe.shape
    n_lead = len(s.shape) - len(page_shape)
    lead = s.shape[:n_lead]
    if n_lead >= 0 and s.shape[n_lead:] == page_shape and math.prod(lead) == len(pages):

        def read_frame(idx: tuple[int, ...]) -> np.ndarray:
            page = pages[int(np.ravel_multi_index(idx, lead)) if idx else 0]
            if page is None:  # missing page (e.g. incomplete OME-TIFF)
                return np.zeros(page_shape, s.dtype)
            fh = page.parent.filehandle
            if fh.closed:  # other files of a multi-file OME-TIFF: keep them open
                fh.open()
                weakref.finalize(tf, _close_quietly, fh.close)
            return np.asarray(page.asarray())

        return PlaneArray(s.shape, s.dtype, n_lead, read_frame)

    logger.info("Unusual TIFF layout (%s); reading all data into memory.", s.axes)
    return s.asarray()


def _metadata(tf: tifffile.TiffFile, series: int) -> dict:
    meta: dict[str, Any] = {"scales": {}, "channels": ()}
    try:
        if tf.is_ome and tf.ome_metadata:
            _ome_metadata(
                tf.ome_metadata, series, tf.series[series].name, len(tf.series), meta
            )
        elif tf.is_imagej and tf.imagej_metadata:
            _imagej_metadata(tf, tf.imagej_metadata, meta)
        elif tf.is_lsm and tf.lsm_metadata:
            lsm = tf.lsm_metadata
            for ax in "XYZ":
                if (um := to_um(lsm.get(f"VoxelSize{ax}"), "m")) is not None:
                    meta["scales"][ax] = um
        elif tf.is_svs:
            desc = tf.pages.first.description
            m = re.search(r"MPP\s*=\s*([\d.]+)", desc)
            if m and series == 0:  # (not the thumbnail, label, or macro images)
                meta["scales"]["X"] = meta["scales"]["Y"] = float(m.group(1))
        elif tf.is_metaseries:
            info = (tf.metaseries_metadata or {}).get("PlaneInfo", {})
            if info.get("spatial-calibration-state"):
                unit = info.get("spatial-calibration-units", "um")
                for ax in "XY":
                    size = info.get(f"spatial-calibration-{ax.lower()}")
                    if (um := to_um(size, unit)) is not None:
                        meta["scales"][ax] = um
        if "X" not in meta["scales"]:
            # generic resolution tags, if in centimeters (inches are usually just
            # a default "72 dpi" rather than a real pixel size)
            kf = tf.series[series].keyframe
            xres, yres = kf.resolution
            if int(kf.resolutionunit) == 3 and xres > 0 and yres > 0:
                meta["scales"]["X"] = 1e4 / xres
                meta["scales"]["Y"] = 1e4 / yres
    except Exception as e:  # pragma: no cover
        logger.warning("Failed to parse TIFF metadata: %s", e)
    return meta


def _ome_metadata(xml: str, series: int, name: str, n_series: int, meta: dict) -> None:
    root = ET.fromstring(xml)
    ns = root.tag[: root.tag.index("}") + 1] if root.tag.startswith("{") else ""
    images = root.findall(f"{ns}Image")
    # tifffile skips images it can't read, so series index != image index
    if len(images) == n_series:
        image = images[series]
    else:  # match by (unique) name, otherwise don't guess
        named = [im for im in images if im.get("Name") == name]
        if not name or len(named) != 1:
            return
        image = named[0]
    if (pix := image.find(f"{ns}Pixels")) is None:
        return
    for ax in "XYZ":
        size = pix.get(f"PhysicalSize{ax}")
        if (um := to_um(size, pix.get(f"PhysicalSize{ax}Unit", "µm"))) is not None:
            meta["scales"][ax] = um
    if bits := pix.get("SignificantBits"):
        meta["significant_bits"] = int(bits)
    meta["channels"] = [
        Channel(
            name=ch.get("Name") or None,
            color=ome_int_color(c) if (c := ch.get("Color")) is not None else None,
        )
        for ch in pix.findall(f"{ns}Channel")
    ]


def _imagej_metadata(tf: tifffile.TiffFile, ij: dict, meta: dict) -> None:
    unit = ij.get("unit", "").replace("\\u00B5", "µ")
    if unit in ("micron", "um", "µm", "nm", "mm"):
        if (spacing := to_um(ij.get("spacing"), unit)) is not None:
            meta["scales"]["Z"] = spacing
        xres, yres = tf.pages.first.get_resolution()
        if xres and yres:
            meta["scales"]["X"] = to_um(1 / xres, unit)
            meta["scales"]["Y"] = to_um(1 / yres, unit)
    luts = ij.get("LUTs") or []
    ranges = ij.get("Ranges") or ()
    nc = int(ij.get("channels", 1))
    if luts or ranges:
        channels = []
        for i in range(nc):
            color = normalize_color(tuple(luts[i][:, -1])) if i < len(luts) else None
            clims = None
            if len(ranges) >= 2 * nc:
                clims = (float(ranges[2 * i]), float(ranges[2 * i + 1]))
            channels.append(Channel(color=color, clims=clims))
        meta["channels"] = channels
