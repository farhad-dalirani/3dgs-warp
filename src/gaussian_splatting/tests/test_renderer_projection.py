import pytest
import torch

from gaussian_splatting.renderer.projections import project_covariance_to_2d


def test_projects_covariance_with_perspective_depth_coupling() -> None:
    covariance_3d_w = torch.tensor(
        [[[4.0, 1.0, 2.0], [1.0, 9.0, 3.0], [2.0, 3.0, 16.0]]]
    )
    points_c = torch.tensor([[2.0, 1.0, 4.0]])

    covariance_2d = project_covariance_to_2d(
        covariance_3d_w=covariance_3d_w,
        points_c=points_c,
        rotation_wc=torch.eye(3),
        focal_length=torch.tensor([8.0, 12.0]),
    )

    # J = [[2, 0, -1], [0, 3, -0.75]] at this camera-space point.
    expected = torch.tensor([[[24.0, 6.0], [6.0, 76.5]]])
    assert covariance_2d.shape == (1, 2, 2)
    torch.testing.assert_close(covariance_2d, expected)


def test_rotates_world_covariance_into_camera_frame() -> None:
    covariance_3d_w = torch.diag(torch.tensor([1.0, 4.0, 9.0])).unsqueeze(0)
    rotation_wc = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])

    covariance_2d = project_covariance_to_2d(
        covariance_3d_w=covariance_3d_w,
        points_c=torch.tensor([[0.0, 0.0, 2.0]]),
        rotation_wc=rotation_wc,
        focal_length=torch.tensor([2.0, 2.0]),
    )

    torch.testing.assert_close(
        covariance_2d, torch.diag(torch.tensor([4.0, 1.0])).unsqueeze(0)
    )


@pytest.mark.parametrize(
    ("covariance_3d_w", "points_c", "rotation_wc", "focal_length", "message"),
    [
        (
            torch.eye(3),
            torch.zeros((1, 3)),
            torch.eye(3),
            torch.ones(2),
            "covariance_3d_w shape",
        ),
        (
            torch.eye(3).unsqueeze(0),
            torch.zeros(3),
            torch.eye(3),
            torch.ones(2),
            "points_c shape",
        ),
        (
            torch.eye(3).repeat(2, 1, 1),
            torch.zeros((1, 3)),
            torch.eye(3),
            torch.ones(2),
            "same batch size",
        ),
        (
            torch.eye(3).unsqueeze(0),
            torch.zeros((1, 3)),
            torch.eye(4),
            torch.ones(2),
            "rotation_wc shape",
        ),
        (
            torch.eye(3).unsqueeze(0),
            torch.zeros((1, 3)),
            torch.eye(3),
            torch.ones(3),
            "focal_length shape",
        ),
    ],
)
def test_rejects_invalid_shapes(
    covariance_3d_w: torch.Tensor,
    points_c: torch.Tensor,
    rotation_wc: torch.Tensor,
    focal_length: torch.Tensor,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        project_covariance_to_2d(
            covariance_3d_w,
            points_c,
            rotation_wc,
            focal_length,
        )


def test_rejects_mismatched_dtypes() -> None:
    with pytest.raises(ValueError, match="same device and dtype"):
        project_covariance_to_2d(
            torch.eye(3, dtype=torch.float64).unsqueeze(0),
            torch.zeros((1, 3)),
            torch.eye(3, dtype=torch.float64),
            torch.ones(2, dtype=torch.float64),
        )


def test_rejects_integer_inputs() -> None:
    with pytest.raises(TypeError, match="floating-point dtype"):
        project_covariance_to_2d(
            torch.eye(3, dtype=torch.int64).unsqueeze(0),
            torch.zeros((1, 3), dtype=torch.int64),
            torch.eye(3, dtype=torch.int64),
            torch.ones(2, dtype=torch.int64),
        )
