"""OME-Zarr (v0.4-v0.6) and plain zarr arrays via yaozarrs + tensorstore."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from ndv._io._core import (
    Channel,
    ImageFile,
    check_series,
    normalize_color,
    pick_level,
    to_um,
)

if TYPE_CHECKING:
    from yaozarrs import ZarrGroup

_ZARR_KEYS = ("zarr.json", ".zattrs", ".zgroup", ".zarray")


def is_zarr(path: str) -> bool:
    if path.rstrip("/").endswith(".zarr"):
        return True
    p = Path(path)
    return p.is_dir() and any((p / k).exists() for k in _ZARR_KEYS)


def read(path: str, *, series: int = 0, level: int | None = None) -> ImageFile:
    import yaozarrs

    try:
        root = yaozarrs.open_group(path)
    except ValueError:  # maybe the path is an array: open it from its parent
        parent, _, name = path.rstrip("/").rpartition("/")
        nodes = [yaozarrs.open_group(parent).get(name)]
    else:
        nodes = _series_nodes(root)

    if not nodes or any(n is None for n in nodes):
        raise ValueError(f"No images found in zarr store {path}")
    series = check_series(series, len(nodes))
    node = nodes[series]
    if type(node).__name__ == "ZarrArray":
        dims = node.dimension_names or [f"dim_{i}" for i in range(node.ndim)]
        kwargs: dict[str, Any] = {"reader": "zarr"}
        store = node.to_tensorstore()
        dims = [_dim_name(d) for d in dims]
    else:
        store, dims, kwargs = _read_image(node, level)

    return ImageFile(
        store, dims, path=path, series=series, series_count=len(nodes), **kwargs
    )


def _read_image(group: ZarrGroup, level: int | None) -> tuple[Any, list[str], dict]:
    image = group.ome_metadata()
    ms = image.multiscales[0]
    axes = ms.axes if hasattr(ms, "axes") else ms.coordinateSystems[-1].axes
    dims = [_dim_name(ax) for ax in axes]

    arrays = [_get(group, ds.path) for ds in ms.datasets]
    yx = [_yx(dims, a.shape) for a in arrays]
    level, n_levels = pick_level(yx, level)
    store = arrays[level].to_tensorstore()

    scales: dict[str, float] = {}
    if scale := _find_scale(ms.datasets[level].coordinateTransformations):
        for dim, ax, s in zip(dims, axes, scale, strict=False):
            if dim in "XYZ" and (um := to_um(s, ax.unit or "micrometer")):
                scales[dim] = um

    channels: list[Channel] = []
    initial_index: dict[str, int] = {}
    if omero := getattr(image, "omero", None):
        for ch in omero.channels or []:
            win = ch.window
            clims = (win.start, win.end) if win and win.end > win.start else None
            channels.append(
                Channel(
                    name=ch.label,
                    color=normalize_color(ch.color),
                    clims=clims,
                    visible=ch.active is not False,
                )
            )
        if rdefs := omero.rdefs:
            for dim, val in (("Z", rdefs.defaultZ), ("T", rdefs.defaultT)):
                if val is not None:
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


def _series_nodes(root: ZarrGroup) -> list[Any]:
    """Return the image groups (or arrays) that count as "series" in `root`."""
    import yaozarrs

    meta = root.ome_metadata()
    if hasattr(meta, "multiscales"):  # a single image
        return [root]
    kind = type(meta).__name__
    paths: list[str] = []
    if kind in ("Bf2Raw", "Plate"):
        try:
            paths = yaozarrs.bioformats2raw_series(root)
        except ValueError:
            pass
    if not paths and kind == "Plate":
        for well in meta.plate.wells:
            wmeta = _get(root, well.path).ome_metadata()
            paths.extend(f"{well.path}/{im.path}" for im in wmeta.well.images)
    elif kind == "Well":
        paths = [im.path for im in meta.well.images]
    elif meta is None:  # not OME: look for child images, then child arrays
        children = [_get(root, name) for name in _local_children(root)]
        images = [
            c
            for c in children
            if type(c).__name__ == "ZarrGroup"
            and hasattr(c.ome_metadata(), "multiscales")
        ]
        arrays = [c for c in children if type(c).__name__ == "ZarrArray"]
        return images or arrays
    elif not paths:
        raise ValueError(f"Don't know how to display OME-Zarr {kind!r} groups.")
    return [_get(root, p) for p in paths]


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


def _dim_name(ax: Any) -> str:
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
