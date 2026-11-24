from base64 import b64decode
from io import BytesIO
from unittest.mock import Mock

import numpy as np
import torch
from PIL import Image

from gaussian_splatting.visualization.inference_viewer import (
    _frame_html,
    _frame_image,
    camera_from_view,
)


def test_viewer_camera_converts_pose_fov_and_source_size() -> None:
    """Convert a rotated camera-to-world pose to renderer coordinates."""
    camera = camera_from_view(
        Mock(
            image_width=1600,
            image_height=800,
            fov=torch.pi / 2,
            wxyz=(0.0, 0.0, 1.0, 0.0),
            position=(2.0, 3.0, 4.0),
        ),
        max_size=640,
        image_size=(1600, 800),
    )
    assert (camera.width, camera.height) == (640, 320)
    torch.testing.assert_close(camera.focal_length, torch.tensor([160.0, 160.0]))
    torch.testing.assert_close(camera.principal_point, torch.tensor([320.0, 160.0]))
    torch.testing.assert_close(camera.camera_center, torch.tensor([2.0, 3.0, 4.0]))
    point = camera.transform_world_points_to_camera(torch.tensor([[2.0, 3.0, 3.0]]))
    torch.testing.assert_close(point, torch.tensor([[0.0, 0.0, 1.0]]))


def test_viewer_renders_requested_size_even_if_window_is_smaller() -> None:
    camera = camera_from_view(
        Mock(
            image_width=400,
            image_height=800,
            fov=torch.pi / 2,
            wxyz=(1.0, 0.0, 0.0, 0.0),
            position=(0.0, 0.0, 0.0),
        ),
        max_size=1200,
        image_size=(1600, 800),
    )

    assert (camera.width, camera.height) == (1200, 600)


def test_viewer_frame_preserves_pixels_and_intrinsic_dimensions() -> None:
    pixels = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
    html = _frame_image(pixels)
    encoded = html.split("data:image/png;base64,", 1)[1].split('"', 1)[0]
    with Image.open(BytesIO(b64decode(encoded))) as image:
        np.testing.assert_array_equal(np.asarray(image), pixels)

    assert 'width="3" height="2"' in html
    assert "image-rendering:pixelated" in html


def test_viewer_draws_previous_frame_beneath_current_frame() -> None:
    previous = _frame_image(np.zeros((2, 3, 3), dtype=np.uint8))
    current = _frame_image(np.full((2, 3, 3), 255, dtype=np.uint8))
    html = _frame_html(current, previous)
    assert html.index(previous) < html.index(current)
    assert "background:#181818" in html
