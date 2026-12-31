"""Shared building blocks for the file readers in `ndv._io`."""

from __future__ import annotations

import contextlib
import dataclasses
import math
import sys
import threading
import weakref
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ndv.models._data_wrapper import DataWrapper, _human_readable_size

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable, Mapping, Sequence
    from typing import TypeGuard

    from ndv.models._array_display_model import ArrayDisplayModelKwargs

# Pyramid levels whose planes are larger than this (in Y or X) are skipped when
# picking a level automatically (ndv currently loads whole planes).
MAX_AUTO_PLANE_SIZE = 16384
# ... and that needs at most this many bytes for the planes shown at once
MAX_AUTO_PLANE_BYTES = 2**30
# (much less for remote stores, where every byte is a download)
MAX_REMOTE_PLANE_BYTES = 2**26
# Above this many channels, show one channel at a time ("color" mode) by default.
MAX_COMPOSITE_CHANNELS = 8

_NAMED_COLORS = {
    "#ff0000": "red",
    "#00ff00": "green",
    "#0000ff": "blue",
    "#00ffff": "cyan",
    "#ff00ff": "magenta",
    "#ffff00": "yellow",
    "#ffffff": "gray",
}

_UNIT_TO_UM = {
    "m": 1e6,
    "meter": 1e6,
    "cm": 1e4,
    "centimeter": 1e4,
    "mm": 1e3,
    "millimeter": 1e3,
    "um": 1.0,
    "µm": 1.0,
    "μm": 1.0,
    "micron": 1.0,
    "micrometer": 1.0,
    "nm": 1e-3,
    "nanometer": 1e-3,
    "pm": 1e-6,
    "picometer": 1e-6,
    "a": 1e-4,
    "å": 1e-4,
    "angstrom": 1e-4,
}


@dataclass(frozen=True)
class Channel:
    """Display metadata for one channel (an index along the `C` axis)."""

    name: str | None = None
    color: str | None = None  # '#rrggbb'
    clims: tuple[float, float] | None = None
    visible: bool = True


class PlaneArray:
    """Lazy array that reads whole frames on demand with `read_frame(index)`.

    The first `n_lead` axes enumerate frames; the remaining axes are the frame
    itself.  Supports integer/slice/Ellipsis indexing, which is all ndv needs.
    """

    def __init__(
        self,
        shape: tuple[int, ...],
        dtype: Any,
        n_lead: int,
        read_frame: Callable[[tuple[int, ...]], np.ndarray],
    ) -> None:
        self.shape = tuple(int(s) for s in shape)
        self.dtype: np.dtype = np.dtype(dtype)
        self._n_lead = n_lead
        self._read_frame = read_frame
        # most file handles aren't safe to share across ndv's reader threads
        self._lock = threading.Lock()

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def nbytes(self) -> int:
        return int(math.prod(self.shape)) * self.dtype.itemsize

    def __array__(self, dtype: Any = None, copy: bool | None = None) -> np.ndarray:
        return np.asarray(self[...], dtype=dtype)

    def __getitem__(self, key: Any) -> np.ndarray:
        key = _normalize_key(key, self.shape)
        lead_key, frame_key = key[: self._n_lead], key[self._n_lead :]
        lead_shape = self.shape[: self._n_lead]
        ranges = [
            range(*k.indices(n)) if isinstance(k, slice) else (k,)
            for k, n in zip(lead_key, lead_shape, strict=True)
        ]
        out_lead = tuple(
            len(r) for r, k in zip(ranges, lead_key, strict=True) if type(k) is slice
        )
        if math.prod(len(r) for r in ranges) == 0:
            frame_out = np.empty(self.shape[self._n_lead :], self.dtype)[frame_key]
            return np.empty(out_lead + frame_out.shape, self.dtype)

        frames = []
        with self._lock:
            for idx in product(*ranges):
                frames.append(np.asarray(self._read_frame(idx))[frame_key])
        out = np.stack(frames) if len(frames) > 1 else frames[0][np.newaxis]
        return out.reshape(out_lead + out.shape[1:])

    def __repr__(self) -> str:
        return f"PlaneArray(shape={self.shape}, dtype={self.dtype})"


def _normalize_key(key: Any, shape: tuple[int, ...]) -> tuple[int | slice, ...]:
    if not isinstance(key, tuple):
        key = (key,)
    if any(k is Ellipsis for k in key):
        i = next(i for i, k in enumerate(key) if k is Ellipsis)
        fill = (slice(None),) * (len(shape) - len(key) + 1)
        key = key[:i] + fill + key[i + 1 :]
    key = key + (slice(None),) * (len(shape) - len(key))
    if len(key) > len(shape):
        raise IndexError(f"too many indices for array of shape {shape}")
    out: list[int | slice] = []
    for k, n in zip(key, shape, strict=True):
        if isinstance(k, slice):
            out.append(k)
        else:
            i = int(k)
            if not -n <= i < n:
                raise IndexError(f"index {i} out of bounds for axis with size {n}")
            out.append(i % n)
    return tuple(out)


class ImageFile(DataWrapper[Any]):
    """A lazily-read image from a file, with the metadata ndv cares about.

    Returned by `imread`.  Dimension names are normalized to
    `T`, `C`, `Z`, `Y`, `X` (and `S` for RGB samples) where known; spatial
    coordinates are in micrometers.
    """

    def __init__(
        self,
        data: Any,
        dims: Sequence[str | None],
        *,
        scales: Mapping[str, float] | None = None,
        channels: Sequence[Channel] = (),
        significant_bits: int | None = None,
        initial_index: Mapping[str, int] | None = None,
        path: str | Path = "",
        reader: str = "",
        series: int = 0,
        series_count: int = 1,
        level: int = 0,
        level_count: int = 1,
        handle: Any = None,
    ) -> None:
        # dims must be unique strings: rename missing and repeated ones (e.g.
        # tifffile's 'Q' for unknown axes, or null zarr dimension_names)
        given = ["" if d is None else str(d) for d in dims]
        self._dims = tuple(
            d if d and given.count(d) == 1 else f"dim_{i}" for i, d in enumerate(given)
        )
        if len(self._dims) != len(data.shape):
            raise ValueError(f"dims {self._dims} don't match shape {data.shape}")
        dt = np.dtype(getattr(data.dtype, "numpy_dtype", data.dtype))
        if dt.kind not in "biuf":
            raise ValueError(f"can't display data of type {dt}")
        self._sizes: dict[Hashable, int] = dict(
            zip(self._dims, (int(s) for s in data.shape), strict=True)
        )
        # physical pixel sizes (µm) for X, Y, Z
        self.scales = {
            k: float(v) for k, v in (scales or {}).items() if k in self._sizes
        }
        self._coords: dict[Hashable, Any] = {}
        for dim, size in self._sizes.items():
            if dim in self.scales:
                self._coords[dim] = np.arange(size) * self.scales[dim]
            else:
                self._coords[dim] = range(size)
        if channels and len(channels) != self._sizes.get("C", 1):
            channels = ()  # metadata doesn't match the data, don't trust it
        if len(channels) > 1 and len({ch.color for ch in channels}) == 1:
            # e.g. every channel white: use ndv's default colors instead
            channels = [dataclasses.replace(ch, color=None) for ch in channels]
        if dt.kind in "iu" and dt.itemsize > 1:
            # the full range of the dtype is a common placeholder rather than a real
            # setting, and most data would look black with it: autoscale instead.
            # (but it's fine for 8-bit data, e.g. RGB images stored as channels)
            info = np.iinfo(dt)
            channels = [
                dataclasses.replace(ch, clims=None)
                if ch.clims and ch.clims[0] <= info.min and ch.clims[1] >= info.max
                else ch
                for ch in channels
            ]
        self.channels: tuple[Channel, ...] = tuple(channels)
        names = [ch.name for ch in self.channels]
        if isinstance(self._coords.get("C"), range) and names and all(names):
            self._coords["C"] = names
        self._significant_bits = significant_bits
        self._initial_index = dict(initial_index or {})
        self.path = str(path)
        self.reader = reader
        self.series = series
        self.series_count = series_count
        self.level = level
        self.level_count = level_count
        self._handle = handle  # keep file handles alive as long as the data
        if (close := getattr(handle, "close", None)) is not None:
            self._finalizer = weakref.finalize(self, _close_quietly, close)
        super().__init__(data)

    @classmethod
    def supports(cls, obj: Any) -> TypeGuard[Any]:
        return False  # only ever constructed explicitly

    @property
    def dims(self) -> tuple[Hashable, ...]:
        return self._dims

    @property
    def coords(self) -> Mapping[Hashable, Sequence]:
        return self._coords

    def sizes(self) -> Mapping[Hashable, int]:
        return self._sizes

    @property
    def dtype(self) -> np.dtype:
        dt = self._data.dtype
        dtype: np.dtype = np.dtype(getattr(dt, "numpy_dtype", dt))  # tensorstore
        return dtype.newbyteorder("=")

    @property
    def significant_bits(self) -> int | None:
        return self._significant_bits

    def _asarray(self, data: Any) -> np.ndarray:
        if (ts := sys.modules.get("tensorstore")) and isinstance(data, ts.TensorStore):
            data = data.read().result()
        arr = np.asarray(data)
        if not arr.dtype.isnative:  # e.g. memory-mapped big-endian (ImageJ) TIFFs
            arr = arr.astype(arr.dtype.newbyteorder("="))
        return arr

    def summary_info(self) -> str:
        info = Path(self.path).name or "image"
        extras = [self.reader] if self.reader else []
        if self.series_count > 1:
            extras.append(f"series {self.series}/{self.series_count}")
        if self.level_count > 1:
            extras.append(f"level {self.level}/{self.level_count}")
        if extras:
            info += f" [{', '.join(extras)}]"
        size_str = ", ".join(f"{k}:{v}" for k, v in self._sizes.items())
        nbytes = math.prod(self._sizes.values()) * self.dtype.itemsize
        return f"{info} ({size_str}), {self.dtype}, {_human_readable_size(nbytes)}"

    def close(self) -> None:
        """Close the underlying file handle, if any."""
        if hasattr(self, "_finalizer"):
            self._finalizer()

    def display_kwargs(self) -> ArrayDisplayModelKwargs:
        """Return `ArrayDisplayModel` kwargs that display this image sensibly."""
        sizes = self._sizes
        kw: dict[str, Any] = {}
        if "Y" in sizes and "X" in sizes:
            kw["visible_axes"] = ("Y", "X")
        if sizes.get("S", 1) in (3, 4):
            kw["channel_axis"] = "S"
            kw["channel_mode"] = "rgba"
        elif (nc := sizes.get("C", 1)) > 1:
            kw["channel_axis"] = "C"
            kw["channel_mode"] = (
                "composite" if nc <= MAX_COMPOSITE_CHANNELS else "color"
            )
            luts: dict[int, dict[str, Any]] = {}
            for i, ch in enumerate(self.channels):
                lut: dict[str, Any] = {}
                if (cm := color_to_cmap(ch.color)) is not None:
                    lut["cmap"] = cm
                if ch.clims is not None:
                    lut["clims"] = ch.clims
                if not ch.visible:
                    lut["visible"] = False
                if lut:
                    luts[i] = lut
            if luts:
                kw["luts"] = luts

        index = {}
        if (nz := sizes.get("Z", 1)) > 1:
            index["Z"] = nz // 2  # middle of a stack is usually more useful
        for dim, val in self._initial_index.items():
            if dim in sizes and 0 <= val < sizes[dim]:
                index[dim] = val
        if index:
            kw["current_index"] = index
        return kw  # type: ignore[return-value]


# ------------------------------ helpers ------------------------------


def _close_quietly(close: Callable[[], Any]) -> None:
    # (at interpreter exit, a library may already be torn down, e.g. the JVM)
    with contextlib.suppress(Exception):
        close()


def to_um(value: Any, unit: Any = None) -> float | None:
    """Convert a physical length to micrometers (unknown units are left as-is)."""
    if value is None:
        return None
    val = float(value)
    if not math.isfinite(val) or val <= 0:
        return None
    if unit is None:
        return val
    name = str(getattr(unit, "value", unit)).strip().lower()
    return val * _UNIT_TO_UM.get(name, 1.0)


def normalize_color(color: Any) -> str | None:
    """Return `color` as '#rrggbb' (or None for missing/black colors).

    Accepts '#rrggbb', 'rrggbb', '#aarrggbb' (Zeiss), (r, g, b[, a]) tuples of
    ints, and color objects with `r, g, b` attributes or `as_rgb_tuple()`.
    """
    if color is None:
        return None
    rgb: tuple[int, int, int] | None = None
    if isinstance(color, str):
        h = color.strip().lstrip("#")
        if len(h) == 8:  # ARGB
            h = h[2:]
        if len(h) == 3:
            h = "".join(c * 2 for c in h)
        if len(h) != 6:
            return None
        try:
            rgb = (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
        except ValueError:
            return None
    elif isinstance(color, (tuple, list)) and len(color) >= 3:
        rgb = (int(color[0]), int(color[1]), int(color[2]))
    elif all(hasattr(color, x) for x in ("r", "g", "b")):
        rgb = (int(color.r), int(color.g), int(color.b))
    elif hasattr(color, "as_rgb_tuple"):  # ome_types Color
        rgb = tuple(color.as_rgb_tuple(alpha=False))[:3]
    if rgb is None or rgb == (0, 0, 0):
        return None
    return "#{:02x}{:02x}{:02x}".format(*rgb)


def color_to_cmap(color: str | None) -> Any:
    """Return a black->color `cmap.Colormap` (or a named one) for '#rrggbb'."""
    if color is None:
        return None
    if named := _NAMED_COLORS.get(color):
        return named
    from cmap import Colormap

    return Colormap(["black", color], name=color)


def ome_int_color(value: int | str) -> str | None:
    """Convert an OME-XML signed 32-bit RGBA integer to '#rrggbb'."""
    v = int(value) & 0xFFFFFFFF
    return normalize_color(((v >> 24) & 0xFF, (v >> 16) & 0xFF, (v >> 8) & 0xFF))


class SeriesError(IndexError):
    """The requested series or pyramid level doesn't exist."""


def pixel_bytes(dims: Sequence[str], shape: Sequence[int], dtype: Any) -> int:
    """Bytes per (Y, X) pixel for everything displayed at once (channels, RGB)."""
    sizes = dict(zip(dims, shape, strict=False))
    nc = sizes.get("C", 1)
    shown = nc if nc <= MAX_COMPOSITE_CHANNELS else 1
    return int(np.dtype(dtype).itemsize) * shown * sizes.get("S", 1)


def pick_level(
    plane_shapes: Sequence[tuple[int, int]],
    level: int | None,
    px_bytes: int | Sequence[int] = 1,
    max_bytes: int = MAX_AUTO_PLANE_BYTES,
) -> tuple[int, int]:
    """Return `(level, n_levels)`, choosing a level automatically if None.

    The automatic choice is the highest resolution level whose (Y, X) planes fit
    within `MAX_AUTO_PLANE_SIZE` and `max_bytes`.  `px_bytes` is the number of
    bytes read per displayed pixel (for all levels, or one value per level).
    """
    n = len(plane_shapes)
    if level is None:
        per_level = [px_bytes] * n if isinstance(px_bytes, int) else px_bytes
        sizes = zip(plane_shapes, per_level, strict=True)
        for i, ((y, x), nbytes) in enumerate(sizes):
            if max(y, x) <= MAX_AUTO_PLANE_SIZE and y * x * nbytes <= max_bytes:
                return i, n
        return n - 1, n
    if not -n <= level < n:
        raise SeriesError(f"level {level} out of range: file has {n} level(s)")
    return level % n, n


def check_series(series: int | None, count: int) -> int:
    if count == 0:
        raise ValueError("no images found in file")
    if series is None:
        return 0
    if not -count <= series < count:
        raise SeriesError(f"series {series} out of range: file has {count} series")
    return series % count
