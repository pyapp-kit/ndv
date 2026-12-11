"""TIFF-based formats (OME-TIFF, ImageJ, SVS, LSM, ...) via tifffile."""

from __future__ import annotations

import logging
import math
import re
import xml.etree.ElementTree as ET
from typing import TYPE_CHECKING, Any

import numpy as np

from ndv._io._core import (
    Channel,
    ImageFile,
    PlaneArray,
    check_series,
    normalize_color,
    ome_int_color,
    pick_level,
    to_um,
)

if TYPE_CHECKING:
    from pathlib import Path

    import tifffile

logger = logging.getLogger("ndv.io")


def read(path: Path, *, series: int = 0, level: int | None = None) -> ImageFile:
    import tifffile

    tf = tifffile.TiffFile(path)
    try:
        series = check_series(series, len(tf.series))
        s = tf.series[series]
        yx = [_yx_shape(lvl) for lvl in s.levels]
        level, n_levels = pick_level(yx, level)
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


def _yx_shape(s: tifffile.TiffPageSeries) -> tuple[int, int]:
    sizes = dict(zip(s.axes, s.shape, strict=False))
    return sizes.get("Y", 1), sizes.get("X", 1)


def _lazy_data(tf: tifffile.TiffFile, s: tifffile.TiffPageSeries) -> Any:
    # uncompressed & contiguous: memory-map it (free to open, OS does the caching)
    if s.dataoffset is not None:
        dtype = np.dtype(tf.byteorder + s.dtype.char)
        return np.memmap(tf.filehandle.path, dtype, "r", s.dataoffset, s.shape)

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
            return np.asarray(page.asarray())

        return PlaneArray(s.shape, s.dtype, n_lead, read_frame)

    logger.info("Unusual TIFF layout (%s); reading all data into memory.", s.axes)
    return s.asarray()


def _metadata(tf: tifffile.TiffFile, series: int) -> dict:
    meta: dict[str, Any] = {"scales": {}, "channels": ()}
    try:
        if tf.is_ome and tf.ome_metadata:
            _ome_metadata(tf.ome_metadata, series, meta)
        elif tf.is_imagej and tf.imagej_metadata:
            _imagej_metadata(tf, tf.imagej_metadata, meta)
        elif tf.is_lsm and tf.lsm_metadata:
            lsm = tf.lsm_metadata
            for ax in "XYZ":
                if (um := to_um(lsm.get(f"VoxelSize{ax}"), "m")) is not None:
                    meta["scales"][ax] = um
        elif tf.is_svs:
            desc = tf.pages.first.description
            if m := re.search(r"MPP\s*=\s*([\d.]+)", desc):
                meta["scales"]["X"] = meta["scales"]["Y"] = float(m.group(1))
    except Exception as e:  # pragma: no cover
        logger.warning("Failed to parse TIFF metadata: %s", e)
    return meta


def _ome_metadata(xml: str, series: int, meta: dict) -> None:
    root = ET.fromstring(xml)
    ns = root.tag[: root.tag.index("}") + 1] if root.tag.startswith("{") else ""
    images = root.findall(f"{ns}Image")
    if series >= len(images) or (pix := images[series].find(f"{ns}Pixels")) is None:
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
