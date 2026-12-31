"""Zeiss CZI files via czifile."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ndv._io._core import (
    Channel,
    ImageFile,
    PlaneArray,
    check_series,
    normalize_color,
    pick_level,
    pixel_bytes,
    to_um,
)

if TYPE_CHECKING:
    from pathlib import Path


_FRAME_DIMS = ("Y", "X", "S")


def read(
    path: Path, *, series: int | None = None, level: int | None = None
) -> ImageFile:
    import czifile

    czi = czifile.CziFile(path)
    try:
        scene_ids = list(czi.scenes.keys())
        if scene_ids:
            series = check_series(series, len(scene_ids))
            base = czi.scenes[scene_ids[series]]
        else:
            series = check_series(series, 1)
            base = czi.scenes()
        yx = [(lvl.sizes.get("Y", 1), lvl.sizes.get("X", 1)) for lvl in base.levels]
        full = base.levels[0]
        level, n_levels = pick_level(
            yx, level, pixel_bytes(full.dims, full.shape, full.dtype)
        )
        img = base.levels[level]

        dims = img.dims
        lead_dims = tuple(d for d in dims if d not in _FRAME_DIMS)
        if dims[len(lead_dims) :] != tuple(d for d in dims if d in _FRAME_DIMS):
            raise ValueError(f"Unexpected CZI dimension order: {dims}")

        def read_frame(idx: tuple[int, ...]) -> np.ndarray:
            return np.asarray(img(**dict(zip(lead_dims, idx, strict=True))).asarray())

        data = PlaneArray(img.shape, img.dtype, len(lead_dims), read_frame)

        # NOTE: czifile reports the full-resolution pixel size for every level
        scales = {
            d: um
            for d, s in base.coord_scales.items()
            if d in "XYZ" and (um := to_um(s, "m"))
        }
        for ax, full, cur in zip("YX", yx[0], yx[level], strict=True):
            if scales.get(ax):
                scales[ax] *= full / cur
        channels = [
            Channel(name=name, color=normalize_color(info.get("Color")))
            for name, info in img.channels.items()
        ]
    except Exception:
        czi.close()
        raise

    return ImageFile(
        data,
        dims,
        scales=scales,
        channels=channels if "C" in dims else (),
        path=path,
        reader="czifile",
        series=series,
        series_count=max(len(scene_ids), 1),
        level=level,
        level_count=n_levels,
        handle=czi,
    )
