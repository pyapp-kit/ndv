"""Nikon ND2 files via the nd2 library."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ndv._io._core import Channel, ImageFile, PlaneArray, check_series, normalize_color

if TYPE_CHECKING:
    from pathlib import Path

_FRAME_DIMS = {"C", "Y", "X", "S"}


def read(
    path: Path, *, series: int | None = None, level: int | None = None
) -> ImageFile:
    # nd2 positions (P) are kept as a dimension, rather than as separate series
    import nd2

    f = nd2.ND2File(path)
    try:
        check_series(series, 1)
        sizes = dict(f.sizes)
        dims = tuple(sizes)
        shape = tuple(sizes.values())
        lead = tuple(n for d, n in sizes.items() if d not in _FRAME_DIMS)
        n_frames = f.attributes.sequenceCount
        frame_shape = shape[len(lead) :]

        def read_frame(idx: tuple[int, ...]) -> np.ndarray:
            i = int(np.ravel_multi_index(idx, lead)) if idx else 0
            if i >= n_frames:  # acquisition was stopped early
                return np.zeros(frame_shape, f.dtype)
            return np.asarray(f.read_frame(i))

        data = PlaneArray(shape, f.dtype, len(lead), read_frame)

        vs = f.voxel_size()
        channels = [
            Channel(name=ch.channel.name, color=_channel_color(ch.channel))
            for ch in (f.metadata.channels or [])
        ]
    except Exception:
        f.close()
        raise

    return ImageFile(
        data,
        dims,
        scales={"X": vs.x, "Y": vs.y, "Z": vs.z},
        channels=channels if not f.is_rgb else (),
        significant_bits=f.attributes.bitsPerComponentSignificant,
        path=path,
        reader="nd2",
        handle=f,
    )


def _channel_color(ch: object) -> str | None:
    if (color := getattr(ch, "color", None)) is not None:
        return normalize_color(color)
    # older nd2 versions: colorRGB(A) is a 0xAABBGGRR integer
    if (v := getattr(ch, "colorRGB", None)) is not None:
        return normalize_color((v & 0xFF, (v >> 8) & 0xFF, (v >> 16) & 0xFF))
    return None
