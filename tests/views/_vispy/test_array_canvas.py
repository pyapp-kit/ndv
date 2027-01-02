from __future__ import annotations

from typing import Literal, cast

import numpy as np
import pytest

from ndv.models._viewer_model import ArrayViewerModel
from ndv.views._vispy._array_canvas import VispyArrayCanvas


@pytest.mark.usefixtures("any_app")
def test_zoom_center() -> None:
    """Zoom should keep the center point fixed in world space."""
    canvas = VispyArrayCanvas(ArrayViewerModel())
    canvas.set_ndim(2)
    canvas.add_image(np.random.rand(100, 100).astype(np.float32))
    canvas.set_range()

    cam = canvas._camera
    initial_rect = cam.rect

    # Zoom in at a specific world point
    center = (30.0, 70.0)
    canvas.zoom(factor=0.5, center=center)

    # Camera rect should have changed (smaller = zoomed in)
    new_rect = cam.rect
    assert new_rect.width < initial_rect.width

    # The center point should still be inside the rect
    assert new_rect.left <= center[0] <= new_rect.right
    assert new_rect.bottom <= center[1] <= new_rect.top

    # Zoom back out by the inverse factor
    canvas.zoom(factor=2.0, center=center)

    # Should return approximately to initial state
    restored_rect = cam.rect
    assert restored_rect.width == pytest.approx(initial_rect.width)
    assert restored_rect.height == pytest.approx(initial_rect.height)
    assert restored_rect.left == pytest.approx(initial_rect.left)
    assert restored_rect.bottom == pytest.approx(initial_rect.bottom)

    canvas.close()


@pytest.mark.usefixtures("any_app")
@pytest.mark.parametrize("ndim", [2, 3])
def test_bool_data(ndim: int) -> None:
    """Textures don't support bool data, so it must be cast."""
    canvas = VispyArrayCanvas(ArrayViewerModel())
    canvas.set_ndim(cast("Literal[2, 3]", ndim))
    data = np.arange(8**ndim).reshape((8,) * ndim) % 2 == 0
    handle = canvas.add_image(data) if ndim == 2 else canvas.add_volume(data)
    assert handle.data().dtype == np.uint8
    np.testing.assert_array_equal(handle.data(), data)
    handle.set_data(~data)
    np.testing.assert_array_equal(handle.data(), ~data)
    canvas.close()


@pytest.mark.usefixtures("any_app")
@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("fill_value", [0, 1])
def test_constant_array_clims_visible(ndim: int, fill_value: int) -> None:
    """Constant arrays (np.zeros, np.ones) should widen equal clims to stay visible."""
    import cmap

    canvas = VispyArrayCanvas(ArrayViewerModel())
    canvas.set_ndim(cast("Literal[2, 3]", ndim))
    shape = (10, 10) if ndim == 2 else (4, 10, 10)
    data = np.full(shape, fill_value, dtype=np.uint8)
    handle = canvas.add_image(data) if ndim == 2 else canvas.add_volume(data)
    handle.set_colormap(cmap.Colormap("gray"))

    val = float(fill_value)
    handle.set_clims((val, val))
    cmin, cmax = handle.clims()
    assert cmin < cmax
    assert (cmin, cmax) == pytest.approx((val - 0.5, val + 0.5))

    if ndim == 2:
        canvas.set_range(margin=0)
        rendered = canvas._canvas.render()
        h, w = rendered.shape[:2]
        center_rgb = rendered[h // 2, w // 2, :3]
        assert np.all(center_rgb > 0)

    # Non-equal clims should be preserved unchanged
    handle.set_clims((0.0, 10.0))
    assert handle.clims() == (0.0, 10.0)

    canvas.close()
