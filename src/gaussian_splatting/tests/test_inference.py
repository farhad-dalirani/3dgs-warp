from unittest.mock import Mock

import torch

from gaussian_splatting.visualization.inference_viewer import camera_from_view


def test_viewer_camera_converts_pose_fov_and_viewport_size() -> None:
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
    )
    assert (camera.width, camera.height) == (640, 320)
    torch.testing.assert_close(camera.focal_length, torch.tensor([160.0, 160.0]))
    torch.testing.assert_close(camera.principal_point, torch.tensor([320.0, 160.0]))
    torch.testing.assert_close(camera.camera_center, torch.tensor([2.0, 3.0, 4.0]))
    point = camera.transform_world_points_to_camera(torch.tensor([[2.0, 3.0, 3.0]]))
    torch.testing.assert_close(point, torch.tensor([[0.0, 0.0, 1.0]]))
