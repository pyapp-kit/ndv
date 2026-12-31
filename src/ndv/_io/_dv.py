"""DeltaVision (.dv) files via mrc."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ndv._io._core import Channel, ImageFile, check_series, to_um

if TYPE_CHECKING:
    from pathlib import Path


def read(
    path: Path, *, series: int | None = None, level: int | None = None
) -> ImageFile:
    import mrc

    check_series(series, 1)
    dv = mrc.DVFile(path)
    try:
        hdr = dv.hdr
        scales = {
            ax: um
            for ax, size in zip("XYZ", dv.voxel_size, strict=True)
            if (um := to_um(size, "um"))
        }
        # emission wavelength (nm) of each channel, 0 if unset
        waves = (hdr.wave1, hdr.wave2, hdr.wave3, hdr.wave4, hdr.wave5)
        channels = [
            Channel(name=f"{w} nm" if w > 0 else None)
            for w in waves[: dv.sizes.get("C", 1)]
        ]
        # memory-mapped; rows are stored bottom-up (flipped, like Bio-Formats does)
        data = dv.data[..., ::-1, :]
    except Exception:
        dv.close()
        raise

    return ImageFile(
        data,
        tuple(dv.axes),
        scales=scales,
        channels=channels,
        path=path,
        reader="mrc",
        handle=dv,
    )
