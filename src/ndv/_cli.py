"""`ndv` command line program: view (almost) any microscopy file."""

from __future__ import annotations

import argparse
import logging
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ndv._io import ImageFile


class _StderrHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        print(
            f"{record.name} {record.levelname}: {record.getMessage()}", file=sys.stderr
        )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    from ndv._io import READERS

    parser = argparse.ArgumentParser(
        prog="ndv",
        description="View a microscopy image file or (OME-)Zarr store/URL with ndv.",
    )
    parser.add_argument("path", help="file, zarr directory, or OME-Zarr URL")
    parser.add_argument(
        "-s",
        "--series",
        type=int,
        default=None,
        help="series/scene to show (default: the first one in the file)",
    )
    parser.add_argument(
        "-l",
        "--level",
        type=int,
        default=None,
        help="pyramid level, 0 = full resolution (default: auto)",
    )
    parser.add_argument("--reader", choices=list(READERS), help="force a reader")
    parser.add_argument(
        "--info", action="store_true", help="print image info and exit (no GUI)"
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    return parser.parse_args(argv)


def _describe(img: ImageFile) -> str:
    lines = [img.summary_info()]
    if img.scales:
        scale_str = ", ".join(f"{k}={v:.4g}" for k, v in img.scales.items())
        lines.append(f"  pixel size (µm): {scale_str}")
    for i, ch in enumerate(img.channels):
        lines.append(f"  channel {i}: {ch.name or '-'} {ch.color or ''}".rstrip())
    if img.series_count > 1:
        lines.append(
            f"  showing series {img.series} of {img.series_count} (use --series N)"
        )
    if img.level_count > 1:
        lines.append(
            f"  showing level {img.level} of {img.level_count} (use --level N)"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    """Run the command-line program."""
    args = _parse_args(argv)
    logger = logging.getLogger("ndv")
    logger.setLevel(logging.DEBUG if args.verbose else logging.INFO)
    if not any(isinstance(h, _StderrHandler) for h in logger.handlers):
        logger.addHandler(_StderrHandler())
    from ndv._io import imread

    try:
        img = imread(
            args.path, series=args.series, level=args.level, reader=args.reader
        )
    except (FileNotFoundError, ValueError, IndexError, ImportError) as e:
        if args.verbose:
            raise
        sys.exit(f"ndv: {type(e).__name__}: {e}")

    if args.info:
        print(_describe(img))
        img.close()
        return
    print(_describe(img), file=sys.stderr)

    from ndv import imshow

    try:
        imshow(img, **img.display_kwargs())
    except RuntimeError as e:
        if "Could not find an appropriate" not in str(e) or args.verbose:
            raise
        sys.exit(f"ndv: {e}\n\nInstall a GUI with: pip install 'ndv[qt,io]'")


if __name__ == "__main__":
    main()
