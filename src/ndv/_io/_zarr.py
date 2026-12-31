"""OME-Zarr (v0.4-v0.6) and plain zarr arrays via yaozarrs + tensorstore."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from ndv._io._core import (
    MAX_AUTO_PLANE_BYTES,
    MAX_REMOTE_PLANE_BYTES,
    Channel,
    ImageFile,
    check_series,
    normalize_color,
    pick_level,
    pixel_bytes,
    to_um,
)

if TYPE_CHECKING:
    from yaozarrs import ZarrGroup

logger = logging.getLogger("ndv.io")

_ZARR_KEYS = ("zarr.json", ".zattrs", ".zgroup", ".zarray")


def is_zarr(path: str) -> bool:
    if path.rstrip("/").endswith(".zarr"):
        return True
    p = Path(path)
    return p.is_dir() and any((p / k).exists() for k in _ZARR_KEYS)


def read(
    path: str, *, series: int | None = None, level: int | None = None
) -> ImageFile:
    import yaozarrs

    try:
        root = yaozarrs.open_group(path)
    except ValueError:  # a plain array (possibly at the root of the store)
        root, nodes = None, [_open_array(path)]
    else:
        nodes = _series_nodes(root)

    if not nodes:
        raise ValueError(f"No images found in zarr store {path}")
    series = check_series(series, len(nodes))
    node = nodes[series]
    if isinstance(node, str):  # only open the series we show
        node = _get(root, node)
        if node is None:
            raise ValueError(f"Missing image {nodes[series]!r} in zarr store {path}")
    dims: list[str | None]
    if isinstance(node, tuple):  # (tensorstore, dims) from _open_array
        store, dims = node
        kwargs: dict[str, Any] = {"reader": "zarr"}
    elif type(node).__name__ == "ZarrArray":
        dims = node.dimension_names or [None] * node.ndim
        kwargs = {"reader": "zarr"}
        store = _to_tensorstore(node)
        dims = [_dim_name(d) for d in dims]
    else:
        store, image_dims, kwargs = _read_image(node, level)
        dims = list(image_dims)

    return ImageFile(
        store, dims, path=path, series=series, series_count=len(nodes), **kwargs
    )


def _to_tensorstore(arr: Any) -> Any:
    """Open a yaozarrs array with tensorstore (anonymously first, for S3)."""
    store_path = str(arr.store_path or "")
    if store_path.startswith("s3://"):
        import tensorstore as ts

        # (much faster than searching for credentials, and enough for public data)
        kvstore = ts.KvStore.Spec(store_path.rstrip("/") + "/").to_json()
        kvstore["aws_credentials"] = {"type": "anonymous"}
        driver = "zarr3" if arr.zarr_format == 3 else "zarr"
        try:
            return ts.open({"driver": driver, "kvstore": kvstore}, read=True).result()
        except Exception:
            pass  # private bucket: use the default credentials
    return arr.to_tensorstore()


def _chunk_depth(dims: list[str], arr: Any) -> int:
    """Number of planes read along with each displayed plane (chunk thickness)."""
    md = arr.metadata
    chunks = getattr(md, "chunks", None)  # zarr v2
    if chunks is None:  # zarr v3: inner chunks of a shard, or the regular grid
        codecs = getattr(md, "codecs", None) or []
        sharding = [c for c in codecs if _get_key(c, "name") == "sharding_indexed"]
        conf = _get_key(sharding[0] if sharding else md.chunk_grid, "configuration")
        chunks = _get_key(conf or {}, "chunk_shape")
    if not chunks or len(chunks) != len(dims):
        return 1
    depth = 1
    for dim, chunk, size in zip(dims, chunks, arr.shape, strict=True):
        if dim not in ("Y", "X", "C", "S"):  # (C/S are counted in pixel_bytes)
            depth *= max(1, min(int(chunk), int(size)))
    return depth


def _get_key(obj: Any, key: str) -> Any:
    return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)


def _open_array(path: str) -> tuple[Any, list[str | None]]:
    import tensorstore as ts

    kvstore = path if "://" in path else {"driver": "file", "path": path}
    errors = []
    for driver in ("zarr3", "zarr"):
        try:
            arr = ts.open({"driver": driver, "kvstore": kvstore}, read=True).result()
        except Exception as e:
            errors.append(e)
            continue
        names = [d.label or None for d in arr.domain]
        return arr, [_dim_name(n) if n else None for n in names]
    raise ValueError(f"Not a zarr group or array: {path} ({errors[-1]})")


def _ome_metadata(group: ZarrGroup) -> Any:
    """Return OME metadata, or the raw metadata if it isn't strictly valid.

    Raw metadata has the same attributes as the yaozarrs models, but any may be missing.
    """
    error = "unknown version"
    try:
        if (meta := group.ome_metadata()) is not None:
            return meta
    except ValueError as e:  # (includes pydantic.ValidationError)
        error = " ".join(str(e).split())[:200]
    raw = group.attrs.get("ome", group.attrs)
    if not any(raw.get(key) for key in ("multiscales", "plate", "well")):
        return None
    meta = json.loads(json.dumps(dict(raw)), object_hook=lambda d: SimpleNamespace(**d))
    meta.error = error
    return meta


def _read_image(group: ZarrGroup, level: int | None) -> tuple[Any, list[str], dict]:
    image = _ome_metadata(group)
    if error := getattr(image, "error", None):
        logger.warning("Invalid OME-Zarr metadata, using what we can: %s", error)
    ms = image.multiscales[0]

    group.prefetch_children([ds.path for ds in ms.datasets])  # (in parallel)
    found = [(ds, _get(group, ds.path)) for ds in ms.datasets]
    if missing := [ds.path for ds, arr in found if arr is None]:
        logger.warning("Missing resolution levels in OME-Zarr image: %s", missing)
    datasets = [ds for ds, arr in found if arr is not None]
    arrays = [arr for _, arr in found if arr is not None]
    if not arrays:
        raise ValueError("no image data found (only metadata)")

    if hasattr(ms, "coordinateSystems"):
        axes = ms.coordinateSystems[-1].axes
    else:
        axes = getattr(ms, "axes", None) or ()
    if len(axes) != (ndim := arrays[0].ndim):  # (v0.1 and v0.2 had no axes)
        axes = "tczyx"[-ndim:] if ndim <= 5 else [None] * ndim
    dims = [_dim_name(ax) or f"dim_{i}" for i, ax in enumerate(axes)]
    yx = [_yx(dims, a.shape) for a in arrays]
    # bytes actually read per displayed pixel, including whole chunks along Z etc.
    px_bytes = [
        pixel_bytes(dims, a.shape, a.dtype) * _chunk_depth(dims, a) for a in arrays
    ]
    remote = "://" in str(group.store_path) and not str(group.store_path).startswith(
        "file:"
    )
    max_bytes = MAX_REMOTE_PLANE_BYTES if remote else MAX_AUTO_PLANE_BYTES
    level, n_levels = pick_level(yx, level, px_bytes, max_bytes)
    store = _to_tensorstore(arrays[level])

    scales: dict[str, float] = {}
    transforms = getattr(datasets[level], "coordinateTransformations", None)
    if scale := _find_scale(transforms):
        for dim, ax, s in zip(dims, axes, scale, strict=False):
            unit = getattr(ax, "unit", None) or "micrometer"
            if dim in "XYZ" and (um := to_um(s, unit)):
                scales[dim] = um

    channels: list[Channel] = []
    initial_index: dict[str, int] = {}
    if omero := getattr(image, "omero", None):
        for ch in getattr(omero, "channels", None) or []:
            label = getattr(ch, "label", None)
            channels.append(
                Channel(
                    name=None if label is None else str(label),
                    color=normalize_color(getattr(ch, "color", None)),
                    clims=_clims(getattr(ch, "window", None)),
                    visible=getattr(ch, "active", None) is not False,
                )
            )
        rdefs = getattr(omero, "rdefs", None)
        for dim in "ZT":
            if isinstance(val := getattr(rdefs, f"default{dim}", None), int):
                initial_index[dim] = val

    kwargs = {
        "scales": scales,
        "channels": channels,
        "initial_index": initial_index,
        "reader": "ome-zarr",
        "level": level,
        "level_count": n_levels,
    }
    return store, dims, kwargs


def _clims(window: Any) -> tuple[float, float] | None:
    start, end = getattr(window, "start", None), getattr(window, "end", None)
    if isinstance(start, (int, float)) and isinstance(end, (int, float)):
        return (start, end) if end > start else None
    return None


def _series_nodes(root: ZarrGroup) -> list[Any]:
    """Return the image groups (or arrays) that count as "series" in `root`."""
    import yaozarrs

    meta = _ome_metadata(root)
    if hasattr(meta, "multiscales"):  # a single image
        return [root]
    kind = type(meta).__name__
    if isinstance(meta, SimpleNamespace):
        kind = "Plate" if hasattr(meta, "plate") else "Well"
    paths: list[str] = []
    if kind in ("Bf2Raw", "Plate"):
        try:
            paths = yaozarrs.bioformats2raw_series(root)
        except ValueError:
            pass
    if not paths and kind == "Plate":
        well_paths = [well.path for well in meta.plate.wells]
        root.prefetch_children(well_paths)  # (fetches remote metadata in parallel)
        for wpath in well_paths:
            if (well := _get(root, wpath)) is not None:
                images = _ome_metadata(well).well.images
                paths.extend(f"{wpath}/{im.path}" for im in images)
    elif kind == "Well":
        paths = [im.path for im in meta.well.images]
    elif meta is None:  # not OME: look for child images, then child arrays
        children = [_get(root, name) for name in _local_children(root)]
        images = [
            c
            for c in children
            if type(c).__name__ == "ZarrGroup"
            and hasattr(_ome_metadata(c), "multiscales")
        ]
        arrays = [c for c in children if type(c).__name__ == "ZarrArray"]
        return images or arrays
    elif not paths:
        raise ValueError(f"Don't know how to display OME-Zarr {kind!r} groups.")
    return paths


def _get(group: ZarrGroup, path: str) -> Any:
    if (node := group.get(path)) is not None:
        return node
    node = group  # some yaozarrs versions only resolve one level at a time
    for part in path.strip("/").split("/"):
        node = node.get(part) if node is not None else None
    return node


def _local_children(group: ZarrGroup) -> list[str]:
    root = Path(str(getattr(group, "store_path", "")).removeprefix("file://"))
    return sorted(c.name for c in root.iterdir() if c.is_dir()) if root.is_dir() else []


def _dim_name(ax: Any) -> str | None:
    if ax is None:
        return None
    name = str(getattr(ax, "name", ax))
    if getattr(ax, "type", None) == "channel" or name.lower() in ("c", "channel"):
        return "C"
    return name.upper() if len(name) == 1 else name


def _yx(dims: list[str], shape: tuple[int, ...]) -> tuple[int, int]:
    sizes = dict(zip(dims, shape, strict=False))
    return sizes.get("Y", 1), sizes.get("X", 1)


def _find_scale(transforms: Any) -> list[float] | None:
    for t in transforms or ():
        if (scale := getattr(t, "scale", None)) is not None:
            return list(scale)
        if nested := _find_scale(getattr(t, "transformations", None)):
            return nested
    return None
