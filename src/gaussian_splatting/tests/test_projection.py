import pytest
import torch

from gaussian_splatting.data import Camera


def make_camera(
    rotation: torch.Tensor | None = None,
    translation: torch.Tensor | None = None,
) -> Camera:
    return Camera(
        width=640,
        height=480,
        fx=100.0,
        fy=200.0,
        cx=10.0,
        cy=20.0,
        rotation=torch.eye(3) if rotation is None else rotation,
        translation=torch.zeros(3) if translation is None else translation,
    )


def test_intrinsic_matrix_contains_camera_parameters() -> None:
    camera = make_camera()

    expected = torch.tensor([[100.0, 0.0, 10.0], [0.0, 200.0, 20.0], [0.0, 0.0, 1.0]])

    torch.testing.assert_close(camera.intrinsic_matrix, expected)


def test_project_known_world_points_to_pixels_and_depths() -> None:
    camera = make_camera(translation=torch.tensor([1.0, -2.0, 3.0]))
    points = torch.tensor(
        [
            [0.0, 0.0, 2.0],
            [-1.0, 2.0, 1.0],
            [-1.0, 2.0, -4.0],
        ]
    )

    pixels, depths = camera.project(points)

    expected_pixels = torch.tensor([[30.0, -60.0], [10.0, 20.0], [10.0, 20.0]])
    expected_depths = torch.tensor([5.0, 4.0, -1.0])
    torch.testing.assert_close(pixels, expected_pixels)
    torch.testing.assert_close(depths, expected_depths)


def test_camera_to_world_is_inverse_of_world_to_camera() -> None:
    rotation = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    camera = make_camera(
        rotation=rotation,
        translation=torch.tensor([2.0, -3.0, 4.0]),
    )

    identity = camera.camera_to_world @ camera.world_to_camera
    center_homogeneous = torch.cat([camera.camera_center, torch.ones(1)])
    center_in_camera = camera.world_to_camera @ center_homogeneous

    torch.testing.assert_close(identity, torch.eye(4))
    torch.testing.assert_close(center_in_camera, torch.tensor([0.0, 0.0, 0.0, 1.0]))


def test_projection_matrix_matches_project_method() -> None:
    camera = make_camera(translation=torch.tensor([0.5, -0.5, 1.0]))
    point = torch.tensor([[1.0, 2.0, 4.0]])

    pixels, _ = camera.project(point)
    homogeneous_point = torch.cat([point[0], torch.ones(1)])
    projected = camera.projection_matrix @ homogeneous_point
    matrix_pixels = projected[:2] / projected[2]

    torch.testing.assert_close(matrix_pixels, pixels[0])


def test_project_rejects_invalid_shape() -> None:
    camera = make_camera()

    with pytest.raises(ValueError, match="Expected points shape"):
        camera.project(torch.zeros(3))


def test_project_rejects_mismatched_dtype() -> None:
    camera = make_camera()

    with pytest.raises(ValueError, match="same dtype"):
        camera.project(torch.zeros((1, 3), dtype=torch.float64))
