"""Opinionated, lazy reading of microscopy files for viewing in ndv.

Requires the `io` extra: `pip install 'ndv[io]'`.

```python
import ndv

img = ndv.io.imread("path/to/file.nd2")
ndv.imshow(img, **img.display_kwargs())
```
"""

from __future__ import annotations

from ndv.io._core import Channel, ImageFile
from ndv.io._dispatch import READERS, imread

__all__ = ["READERS", "Channel", "ImageFile", "imread"]
