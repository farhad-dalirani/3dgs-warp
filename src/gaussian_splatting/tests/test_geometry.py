import pytest
import torch

from gaussian_splatting.utils import quaternion_to_rotation_matrix


def test_identity_quaternion_returns_identity_matrix() -> None:
    rotation = quaternion_to_rotation_matrix(torch.tensor([1.0, 0.0, 0.0, 0.0]))

    torch.testing.assert_close(rotation, torch.eye(3))


def test_quaternion_rotates_ninety_degrees_around_z() -> None:
    half_angle = torch.tensor(torch.pi / 4)
    quaternion = torch.stack(
        [half_angle.cos(), torch.tensor(0.0), torch.tensor(0.0), half_angle.sin()]
    )

    rotation = quaternion_to_rotation_matrix(quaternion)

    expected = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    torch.testing.assert_close(rotation, expected, atol=1e-6, rtol=1e-6)


def test_batched_quaternions_preserve_batch_dimensions_and_normalize() -> None:
    quaternions = torch.tensor(
        [
            [[2.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0]],
            [[0.0, 0.0, 3.0, 0.0], [0.0, 0.0, 0.0, 4.0]],
        ],
        dtype=torch.float64,
    )

    rotations = quaternion_to_rotation_matrix(quaternions)

    assert rotations.shape == (2, 2, 3, 3)
    assert rotations.dtype == torch.float64
    identity = rotations @ rotations.mT
    torch.testing.assert_close(
        identity, torch.eye(3, dtype=torch.float64).expand_as(identity)
    )


def test_quaternion_conversion_is_differentiable() -> None:
    quaternion = torch.tensor([1.0, 0.1, -0.2, 0.3], requires_grad=True)

    quaternion_to_rotation_matrix(quaternion).sum().backward()

    assert quaternion.grad is not None
    assert torch.isfinite(quaternion.grad).all()


def test_rejects_invalid_shape() -> None:
    with pytest.raises(ValueError, match=r"\(\.\.\., 4\)"):
        quaternion_to_rotation_matrix(torch.zeros((2, 3)))


def test_rejects_zero_quaternion_in_batch() -> None:
    quaternions = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]])

    with pytest.raises(ValueError, match="zero quaternion"):
        quaternion_to_rotation_matrix(quaternions)
