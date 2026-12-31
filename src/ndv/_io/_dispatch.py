"""Pick a reader for a path and fall back to Bio-Formats when needed."""

from __future__ import annotations

import importlib
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING

from ndv._io._core import SeriesError

if TYPE_CHECKING:
    from collections.abc import Callable

    from ndv._io._core import ImageFile

    Reader = Callable[..., ImageFile]

logger = logging.getLogger("ndv.io")

# name -> (module, function, required package)
READERS: dict[str, tuple[str, str, str]] = {
    "ome-zarr": ("ndv._io._zarr", "read", "yaozarrs"),
    "tifffile": ("ndv._io._tiff", "read", "tifffile"),
    "nd2": ("ndv._io._nd2", "read", "nd2"),
    "czifile": ("ndv._io._czi", "read", "czifile"),
    "liffile": ("ndv._io._lif", "read", "liffile"),
    "mrc": ("ndv._io._dv", "read", "mrc"),
    "numpy": ("ndv._io._simple", "read_numpy", "numpy"),
    "imagecodecs": ("ndv._io._simple", "read_image", "imagecodecs"),
    "bioformats": ("ndv._io._bioformats", "read", "bffile"),
}
_SUFFIXES: dict[str, str] = {
    **dict.fromkeys(
        (".tif", ".tiff", ".btf", ".tf2", ".tf8", ".lsm", ".stk", ".svs", ".ndpi"),
        "tifffile",
    ),
    **dict.fromkeys((".scn", ".qptiff", ".bif", ".ptif", ".ptiff"), "tifffile"),
    ".nd2": "nd2",
    ".czi": "czifile",
    **dict.fromkeys((".lif", ".lof", ".xlif", ".xlef", ".xlcf"), "liffile"),
    ".dv": "mrc",
    **dict.fromkeys((".npy", ".npz"), "numpy"),
    **dict.fromkeys((".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp"), "imagecodecs"),
    **dict.fromkeys((".jxl", ".jp2", ".avif"), "imagecodecs"),
}
_INSTALL_HINT = "Install file reading support with: pip install 'ndv[io]'"


def imread(
    path: str | os.PathLike,
    *,
    series: int | None = None,
    level: int | None = None,
    reader: str | None = None,
) -> ImageFile:
    """Lazily open a microscopy image file (or OME-Zarr store/URL) for viewing.

    Native python readers are used for common formats (TIFF/OME-TIFF, ND2, CZI,
    LIF, OME-Zarr, ...); anything else goes to Bio-Formats (via `bffile`).
    No pixel data is read until it is requested.

    Parameters
    ----------
    path : str | os.PathLike
        Path to a file, a zarr directory, or a URL to an (OME-)Zarr store.
    series : int | None
        Which series/scene/position (for files with more than one).  By default, the
        first one stored in `path` itself (for datasets split over many files).
    level : int | None
        Pyramid level (0 = full resolution).  By default, the highest resolution level
        whose planes are at most 16384 pixels per side is used.
    reader : str | None
        Force a specific reader (one of `ndv._io.READERS`).

    Returns
    -------
    ImageFile
        A `DataWrapper` that can be passed to `ndv.imshow` or `ArrayViewer`.  Use
        `ImageFile.display_kwargs()` to get channel colors, contrast limits, etc.
    """
    uri = os.fspath(path)
    is_url = "://" in uri
    if not is_url:
        uri = str(Path(uri).expanduser())
        if not os.path.exists(uri):
            raise FileNotFoundError(uri)

    if reader is not None:
        if reader not in READERS:
            raise ValueError(f"Unknown reader {reader!r}. Choose from {list(READERS)}")
        candidates = [reader]
    else:
        candidates = _candidates(uri, is_url)

    errors: dict[str, Exception] = {}
    for name in candidates:
        try:
            func = _load_reader(name)
            img = func(
                uri if name == "ome-zarr" else Path(uri), series=series, level=level
            )
        except SeriesError:
            raise  # bad series/level: don't try other readers
        except Exception as e:
            logger.debug("Reader %r failed on %s", name, uri, exc_info=True)
            errors[name] = e
            continue
        if level is not None and not -img.level_count <= level < img.level_count:
            img.close()
            n = img.level_count
            raise SeriesError(f"level {level} out of range: file has {n} level(s)")
        if failed := {
            k: v for k, v in errors.items() if not isinstance(v, ImportError)
        }:
            msg = ", ".join(f"{k} ({_short(v)})" for k, v in failed.items())
            logger.warning("Opened %s with %s after: %s", uri, name, msg)
        elif errors:  # an optional reader isn't installed (e.g. python too old)
            logger.debug(
                "Opened %s with %s (%s not installed)", uri, name, ", ".join(errors)
            )
        return img

    raise ValueError(_error_message(uri, errors))


def _candidates(uri: str, is_url: bool) -> list[str]:
    from ndv._io._zarr import is_zarr

    if is_url or is_zarr(uri):  # (only zarr is supported for URLs)
        return ["ome-zarr"]
    suffix = Path(uri).suffix.lower()
    names = [_SUFFIXES[suffix]] if suffix in _SUFFIXES else []
    if suffix not in (".npy", ".npz"):
        names.append("bioformats")
    return names


def _load_reader(name: str) -> Reader:
    module, func, package = READERS[name]
    try:
        importlib.import_module(package.replace("-", "_"))
    except ImportError as e:
        raise ImportError(f"{package!r} is not installed") from e
    return getattr(importlib.import_module(module), func)  # type: ignore[no-any-return]


def _short(err: Exception) -> str:
    """First line of an error (some libraries put long dumps in messages)."""
    line = (str(err).strip().splitlines() or [""])[0]
    return f"{type(err).__name__}: {line[:200]}"


def _error_message(uri: str, errors: dict[str, Exception]) -> str:
    lines = [f"Could not read {uri}."]
    if "://" in uri:
        lines[0] += " (only OME-Zarr is supported for URLs)"
    for name, err in errors.items():
        lines.append(f"  {name}: {_short(err)}")
    if errors and all(isinstance(e, ImportError) for e in errors.values()):
        lines.append(_INSTALL_HINT)
    return "\n".join(lines)
