"""Small formats that need no metadata: numpy files and common 2D images."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ndv._io._core import ImageFile, check_series

if TYPE_CHECKING:
    from pathlib import Path


def read_numpy(
    path: Path, *, series: int | None = None, level: int | None = None
) -> ImageFile:
    if path.suffix.lower() == ".npz":
        with np.load(path) as npz:
            if not npz.files:
                raise ValueError("empty .npz file")
            series = check_series(series, len(npz.files))
            data, n_series = npz[npz.files[series]], len(npz.files)
    else:
        series = check_series(series, 1)
        data, n_series = np.load(path, mmap_mode="r"), 1
    return _wrap(data, path, "numpy", series, n_series)


def read_image(
    path: Path, *, series: int | None = None, level: int | None = None
) -> ImageFile:
    import imagecodecs

    check_series(series, 1)
    return _wrap(imagecodecs.imread(path), path, "imagecodecs")


def _wrap(
    data: np.ndarray, path: Path, reader: str, series: int = 0, n_series: int = 1
) -> ImageFile:
    if data.ndim == 0:
        raise ValueError("can't display a scalar")
    if data.ndim == 1:
        data = data[np.newaxis]  # show as a single row
    if data.ndim >= 3 and data.shape[-1] in (3, 4):
        dims = (*(f"dim_{i}" for i in range(data.ndim - 3)), "Y", "X", "S")
    elif reader == "imagecodecs" and data.ndim == 3 and data.shape[-1] == 2:
        dims = ("Y", "X", "S")  # gray + alpha
    else:
        dims = (*(f"dim_{i}" for i in range(data.ndim - 2)), "Y", "X")
    return ImageFile(
        data, dims, path=path, reader=reader, series=series, series_count=n_series
    )
