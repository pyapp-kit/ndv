"""Fallback for everything else: Bio-Formats (Java) via bffile."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ndv._io._core import (
    Channel,
    ImageFile,
    check_series,
    normalize_color,
    pick_level,
    pixel_bytes,
    to_um,
)

if TYPE_CHECKING:
    from pathlib import Path


def read(path: Path, *, series: int = 0, level: int | None = None) -> ImageFile:
    from bffile import BioFile

    bf = BioFile(path).open()
    try:
        series = check_series(series, len(bf))
        n_res = bf.core_metadata(series).resolution_count
        yx = [
            (cm.shape.y, cm.shape.x)
            for cm in (bf.core_metadata(series, r) for r in range(n_res))
        ]
        full = bf.as_array(series)
        px_bytes = pixel_bytes(full.dims, full.shape, full.dtype)
        level, n_levels = pick_level(yx, level, px_bytes)
        arr = bf.as_array(series, resolution=level)

        scales: dict[str, float] = {}
        channels: list[Channel] = []
        bits = bf.core_metadata(series).bits_per_pixel or None
        if series < len(images := bf.ome_metadata.images):
            pix = images[series].pixels
            for ax in "XYZ":
                size = getattr(pix, f"physical_size_{ax.lower()}")
                unit = getattr(pix, f"physical_size_{ax.lower()}_unit", None)
                if (um := to_um(size, unit)) is not None:
                    scales[ax] = um
            # (ome_types fills in white when the file sets no Color)
            channels = [
                Channel(
                    name=ch.name,
                    color=normalize_color(ch.color)
                    if "color" in ch.model_fields_set
                    else None,
                )
                for ch in pix.channels
            ]
            bits = pix.significant_bits or bits
        for ax, full, cur in zip("YX", yx[0], yx[level], strict=True):
            if ax in scales:
                scales[ax] *= full / cur
    except Exception:
        bf.close()
        raise

    return ImageFile(
        arr,
        arr.dims,
        scales=scales,
        channels=channels,
        significant_bits=bits,
        path=path,
        reader="bioformats",
        series=series,
        series_count=len(bf),
        level=level,
        level_count=n_levels,
        handle=bf,
    )
