"""Leica LIF/LOF/XLEF files via liffile."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ndv._io._core import Channel, ImageFile, PlaneArray, check_series, to_um

if TYPE_CHECKING:
    from pathlib import Path
    from xml.etree import ElementTree as ET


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


def _channel_names(xml: ET.Element) -> dict[str, str]:
    """Map LUT name -> descriptive channel name for widefield images.

    Same convention as bioio-lif: 'LUT--ContrastingMethod--FluoCube'.
    """
    names: dict[str, str] = {}
    for el in xml.iter("WideFieldChannelInfo"):
        if lut := el.get("LUT"):
            keys = ("LUT", "ContrastingMethodName", "FluoCubeName")
            names.setdefault(lut, "--".join(el.get(k, "") for k in keys))
    return names


def read(
    path: Path, *, series: int | None = None, level: int | None = None
) -> ImageFile:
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
        descs = list(img.xml_element.iter("ChannelDescription"))
        luts = [el.get("LUTName", "") for el in descs]
        wf_names = _channel_names(img.xml_element)
        names = [wf_names.get(lut, lut) for lut in luts]
        if not all(names) or len(set(names)) < len(names):  # need unique names
            names = [str(x) for x in coords.get("C", [])]
        channels = [
            Channel(
                name=names[i] if i < len(names) else None,
                color=_LUT_COLORS.get(lut.lower()),
            )
            for i, lut in enumerate(luts)
        ]
        bits = (
            next((int(r) for el in descs if (r := el.get("Resolution"))), None) or None
        )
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
