from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np
import pytest
import torch

from gaussian_splatting.visualization.frame_server import FrameServer
from gaussian_splatting.visualization.inference_viewer import (
    _frame_html,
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
    """Serve the most recent RGB frame without changing its bytes."""
    pixels = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)[:, ::-1]
    server = FrameServer()
    try:
        token, url = server.connect()
        server.publish(token, np.zeros_like(pixels))
        server.publish(token, pixels)
        with urlopen(url, timeout=2) as response:
            assert response.headers.get_content_type() == "text/html"
            assert b"<canvas " in response.read()
        with urlopen(f"{url}frame?1", timeout=2) as response:
            assert response.headers.get_content_type() == "application/octet-stream"
            assert response.headers["X-Frame-Sequence"] == "2"
            assert response.headers["X-Frame-Width"] == "3"
            assert response.headers["X-Frame-Height"] == "2"
            assert response.read() == pixels.tobytes()
        server.disconnect(token)
        with pytest.raises(HTTPError) as error:
            urlopen(f"{url}frame?2", timeout=2)
        assert error.value.code == 404
    finally:
        server.stop()


def test_viewer_frame_request_waits_for_new_pixels() -> None:
    """Return a newly published frame to a browser waiting for an update."""
    server = FrameServer()
    try:
        token, url = server.connect()
        with ThreadPoolExecutor(max_workers=1) as pool:
            response = pool.submit(urlopen, f"{url}frame?", timeout=2)
            server.publish(token, np.array([[[20, 40, 60]]], dtype=np.uint8))
            with response.result(timeout=2) as frame:
                assert frame.read() == bytes([20, 40, 60])
    finally:
        server.stop()


def test_viewer_canvas_overlay_preserves_input_and_size() -> None:
    """Keep the canvas at its native size and let input reach Viser."""
    html = _frame_html("/stream/", 3, 2)
    assert '<iframe src="/stream/"' in html
    assert 'width="3" height="2"' in html
    assert "pointer-events:none" in html
