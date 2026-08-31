import pytest
import torch

from gaussian_splatting.data import Camera
from gaussian_splatting.utils.geometry import (
    compute_camera_to_pixel_jacobian,
    project_camera_points_to_pixels,
    transform_world_points_to_camera,
)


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


def test_camera_exposes_intrinsic_parameter_tensors() -> None:
    camera = make_camera().to(dtype=torch.float64)

    torch.testing.assert_close(
        camera.focal_length,
        torch.tensor([100.0, 200.0], dtype=torch.float64),
    )
    torch.testing.assert_close(
        camera.principal_point,
        torch.tensor([10.0, 20.0], dtype=torch.float64),
    )
    assert camera.focal_length.device == camera.rotation.device
    assert camera.principal_point.device == camera.rotation.device


def test_camera_tile_grid_size_includes_partial_boundary_tiles() -> None:
    camera = make_camera()

    assert camera.tile_grid_size(16) == (40, 30)
    assert camera.tile_grid_size(128) == (5, 4)


@pytest.mark.parametrize("tile_size", [0, -1])
def test_camera_tile_grid_size_rejects_non_positive_size(tile_size: int) -> None:
    with pytest.raises(ValueError, match="tile_size"):
        make_camera().tile_grid_size(tile_size)


@pytest.mark.parametrize("tile_size", [16.0, True])
def test_camera_tile_grid_size_rejects_non_integer_size(tile_size: object) -> None:
    with pytest.raises(TypeError, match="tile_size"):
        make_camera().tile_grid_size(tile_size)  # type: ignore[arg-type]


def test_camera_exposes_field_of_view_tensors() -> None:
    camera = make_camera().to(dtype=torch.float64)

    expected_tan_half_fov = torch.tensor([3.2, 1.2], dtype=torch.float64)
    expected_fov = 2.0 * torch.atan(expected_tan_half_fov)

    torch.testing.assert_close(camera.tan_half_fov, expected_tan_half_fov)
    torch.testing.assert_close(camera.fov, expected_fov)
    assert camera.tan_half_fov.device == camera.rotation.device
    assert camera.fov.device == camera.rotation.device


def test_project_known_world_points_to_pixels_and_depths() -> None:
    camera = make_camera(translation=torch.tensor([1.0, -2.0, 3.0]))
    points = torch.tensor(
        [
            [0.0, 0.0, 2.0],
            [-1.0, 2.0, 1.0],
            [-1.0, 2.0, -4.0],
        ]
    )

    pixels, depths = camera.project_world_points_to_pixels(points)

    expected_pixels = torch.tensor([[30.0, -60.0], [10.0, 20.0], [10.0, 20.0]])
    expected_depths = torch.tensor([5.0, 4.0, -1.0])
    torch.testing.assert_close(pixels, expected_pixels)
    torch.testing.assert_close(depths, expected_depths)


def test_camera_exposes_each_projection_stage() -> None:
    camera = make_camera(translation=torch.tensor([1.0, -2.0, 3.0]))
    world_points = torch.tensor([[0.0, 0.0, 2.0], [-1.0, 2.0, 1.0]])

    camera_points = camera.transform_world_points_to_camera(world_points)
    staged_pixels, staged_depths = camera.project_camera_points_to_pixels(camera_points)
    direct_pixels, direct_depths = camera.project_world_points_to_pixels(world_points)

    expected_camera_points = torch.tensor([[1.0, -2.0, 5.0], [0.0, 0.0, 4.0]])
    torch.testing.assert_close(camera_points, expected_camera_points)
    torch.testing.assert_close(staged_pixels, direct_pixels)
    torch.testing.assert_close(staged_depths, direct_depths)


def test_camera_transforms_world_points_to_camera_space() -> None:
    rotation = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    camera = make_camera(
        rotation=rotation,
        translation=torch.tensor([1.0, -2.0, 3.0]),
    )
    world_points = torch.tensor([[1.0, 2.0, 3.0], [-2.0, 1.0, 4.0]])

    camera_points = camera.transform_world_points_to_camera(world_points)

    expected = torch.tensor([[-1.0, -1.0, 6.0], [0.0, -4.0, 7.0]])
    torch.testing.assert_close(camera_points, expected)


def test_transform_world_points_to_camera() -> None:
    points = torch.tensor([[1.0, 2.0, 3.0], [-2.0, 1.0, 4.0]])
    rotation = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    translation = torch.tensor([1.0, -2.0, 3.0])

    camera_points = transform_world_points_to_camera(
        points,
        rotation,
        translation,
    )

    expected = torch.tensor([[-1.0, -1.0, 6.0], [0.0, -4.0, 7.0]])
    torch.testing.assert_close(camera_points, expected)


def test_project_camera_points_to_pixels_and_depths() -> None:
    camera_points = torch.tensor([[1.0, -2.0, 5.0], [0.0, 0.0, 4.0], [1.0, 2.0, -1.0]])
    focal_length = torch.tensor([100.0, 200.0])
    principal_point = torch.tensor([10.0, 20.0])

    pixels, depths = project_camera_points_to_pixels(
        camera_points,
        focal_length,
        principal_point,
    )

    expected_pixels = torch.tensor([[30.0, -60.0], [10.0, 20.0], [-90.0, -380.0]])
    expected_depths = torch.tensor([5.0, 4.0, -1.0])
    torch.testing.assert_close(pixels, expected_pixels)
    torch.testing.assert_close(depths, expected_depths)


def test_camera_projection_jacobian_has_expected_shape_and_values() -> None:
    points = torch.tensor([[2.0, 3.0, 4.0], [-1.0, 2.0, 5.0]])
    focal_length = torch.tensor([100.0, 200.0])

    jacobian = compute_camera_to_pixel_jacobian(points, focal_length)

    expected = torch.tensor(
        [
            [[25.0, 0.0, -12.5], [0.0, 50.0, -37.5]],
            [[20.0, 0.0, 4.0], [0.0, 40.0, -16.0]],
        ]
    )
    assert jacobian.shape == (2, 2, 3)
    torch.testing.assert_close(jacobian, expected)


def test_camera_projection_jacobian_matches_autograd() -> None:
    point = torch.tensor([2.0, -3.0, 4.0], dtype=torch.float64)
    focal_length = torch.tensor([100.0, 200.0], dtype=torch.float64)
    principal_point = torch.tensor([10.0, 20.0], dtype=torch.float64)

    def project(single_point: torch.Tensor) -> torch.Tensor:
        pixels, _ = project_camera_points_to_pixels(
            single_point.unsqueeze(0),
            focal_length,
            principal_point,
        )
        return pixels.squeeze(0)

    autograd_jacobian = torch.autograd.functional.jacobian(project, point)
    analytic_jacobian = compute_camera_to_pixel_jacobian(
        point.unsqueeze(0),
        focal_length,
    ).squeeze(0)

    torch.testing.assert_close(analytic_jacobian, autograd_jacobian)


@pytest.mark.parametrize(
    ("points", "focal_length", "message"),
    [
        (torch.zeros(3), torch.ones(2), "Expected points_c shape"),
        (torch.zeros((1, 3)), torch.ones(3), "Expected focal_length shape"),
    ],
)
def test_camera_projection_jacobian_rejects_invalid_shapes(
    points: torch.Tensor,
    focal_length: torch.Tensor,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        compute_camera_to_pixel_jacobian(points, focal_length)


@pytest.mark.parametrize(
    ("points", "rotation", "translation", "message"),
    [
        (torch.zeros(3), torch.eye(3), torch.zeros(3), "Expected points_w shape"),
        (
            torch.zeros((1, 3)),
            torch.eye(4),
            torch.zeros(3),
            "Expected rotation shape",
        ),
        (
            torch.zeros((1, 3)),
            torch.eye(3),
            torch.zeros(4),
            "Expected translation shape",
        ),
    ],
)
def test_world_to_camera_transform_rejects_invalid_shapes(
    points: torch.Tensor,
    rotation: torch.Tensor,
    translation: torch.Tensor,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        transform_world_points_to_camera(points, rotation, translation)


@pytest.mark.parametrize(
    ("points", "focal_length", "principal_point", "message"),
    [
        (
            torch.zeros(3),
            torch.ones(2),
            torch.zeros(2),
            "Expected points_c shape",
        ),
        (
            torch.zeros((1, 3)),
            torch.ones(3),
            torch.zeros(2),
            "Expected focal_length shape",
        ),
        (
            torch.zeros((1, 3)),
            torch.ones(2),
            torch.zeros(3),
            "Expected principal_point shape",
        ),
    ],
)
def test_camera_to_pixel_projection_rejects_invalid_shapes(
    points: torch.Tensor,
    focal_length: torch.Tensor,
    principal_point: torch.Tensor,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        project_camera_points_to_pixels(points, focal_length, principal_point)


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


def test_projection_matrix_matches_world_to_pixel_method() -> None:
    camera = make_camera(translation=torch.tensor([0.5, -0.5, 1.0]))
    point = torch.tensor([[1.0, 2.0, 4.0]])

    pixels, _ = camera.project_world_points_to_pixels(point)
    homogeneous_point = torch.cat([point[0], torch.ones(1)])
    projected = camera.projection_matrix @ homogeneous_point
    matrix_pixels = projected[:2] / projected[2]

    torch.testing.assert_close(matrix_pixels, pixels[0])


def test_world_to_pixel_projection_rejects_invalid_shape() -> None:
    camera = make_camera()

    with pytest.raises(ValueError, match="Expected points_w shape"):
        camera.project_world_points_to_pixels(torch.zeros(3))


def test_world_to_pixel_projection_rejects_mismatched_dtype() -> None:
    camera = make_camera()

    with pytest.raises(ValueError, match="same dtype"):
        camera.project_world_points_to_pixels(torch.zeros((1, 3), dtype=torch.float64))
