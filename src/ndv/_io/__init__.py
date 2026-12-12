"""Opinionated, lazy reading of microscopy files for viewing in ndv.

Requires the `io` extra: `pip install 'ndv[io]'`.

```python
import ndv

img = ndv._io.imread("path/to/file.nd2")
ndv.imshow(img, **img.display_kwargs())
```
"""

from __future__ import annotations

from ndv._io._core import Channel, ImageFile
from ndv._io._dispatch import READERS, imread

__all__ = ["READERS", "Channel", "ImageFile", "imread"]
