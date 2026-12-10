"""Leica LIF/LOF/XLEF files via liffile."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ndv.io._core import Channel, ImageFile, PlaneArray, check_series, to_um

if TYPE_CHECKING:
    from pathlib import Path


_LUT_COLORS = {
    "gray": "#ffffff",
    "grey": "#ffffff",
    "red": "#ff0000",
    "green": "#00ff00",
    "blue": "#0000ff",
    "cyan": "#00ffff",
    "magenta": "#ff00ff",
    "yellow": "#ffff00",
}


def read(path: Path, *, series: int = 0, level: int | None = None) -> ImageFile:
    import liffile

    lif = liffile.LifFile(path)
    try:
        series = check_series(series, len(lif.images))
        img = lif.images[series]
        dims = img.dims
        n_lead = len(dims) - len(img.frames.frame_dims)
        frames = img.frames

        def read_frame(idx: tuple[int, ...]) -> np.ndarray:
            return np.asarray(frames[idx] if idx else frames[()])

        data = PlaneArray(img.shape, img.dtype, n_lead, read_frame)

        coords = img.coords
        scales = {}
        for ax in "XYZ":
            if ax in coords and len(c := coords[ax]) > 1:
                scales[ax] = to_um(abs(float(c[1] - c[0])), "m")
        names = [str(x) for x in coords.get("C", [])]
        channels = []
        bits = None
        for i, el in enumerate(img.xml_element.iter("ChannelDescription")):
            lut = el.get("LUTName", "").lower()
            name = names[i] if i < len(names) else None
            channels.append(Channel(name=name, color=_LUT_COLORS.get(lut)))
            bits = bits or int(el.get("Resolution", 0)) or None
    except Exception:
        lif.close()
        raise

    return ImageFile(
        data,
        dims,
        scales={k: v for k, v in scales.items() if v},
        channels=channels if "C" in dims else (),
        significant_bits=bits,
        path=path,
        reader="liffile",
        series=series,
        series_count=len(lif.images),
        handle=lif,
    )
