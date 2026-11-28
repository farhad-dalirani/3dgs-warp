import pytest
import torch

from gaussian_splatting.model.covariance import (
    build_covariance,
    build_covariance_from_parameters,
)


def test_isotropic_covariance_is_rotation_invariant() -> None:
    scales = torch.tensor([2.0, 2.0, 2.0])
    qvec = torch.tensor([0.5, 0.5, 0.5, 0.5])

    covariance = build_covariance(scales, qvec)

    torch.testing.assert_close(covariance, 4.0 * torch.eye(3))


def test_identity_rotation_squares_axis_scales() -> None:
    scales = torch.tensor([2.0, 3.0, 4.0])
    qvec = torch.tensor([1.0, 0.0, 0.0, 0.0])

    covariance = build_covariance(scales, qvec)

    torch.testing.assert_close(covariance, torch.diag(torch.tensor([4.0, 9.0, 16.0])))


def test_rotation_moves_anisotropic_covariance_axes() -> None:
    half_angle = torch.tensor(torch.pi / 4)
    qvec = torch.stack(
        [half_angle.cos(), torch.tensor(0.0), torch.tensor(0.0), half_angle.sin()]
    )
    scales = torch.tensor([2.0, 3.0, 4.0])

    covariance = build_covariance(scales, qvec)

    expected = torch.diag(torch.tensor([9.0, 4.0, 16.0]))
    torch.testing.assert_close(covariance, expected, atol=1e-6, rtol=1e-6)


def test_covariance_supports_multiple_batch_dimensions() -> None:
    scales = torch.tensor(
        [
            [[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]],
            [[3.0, 4.0, 5.0], [4.0, 5.0, 6.0]],
        ],
        dtype=torch.float64,
    )
    qvec = torch.zeros((2, 2, 4), dtype=torch.float64)
    qvec[..., 0] = 1.0

    covariance = build_covariance(scales, qvec)

    assert covariance.shape == (2, 2, 3, 3)
    assert covariance.dtype == torch.float64
    torch.testing.assert_close(covariance, torch.diag_embed(scales.square()))


def test_parameter_builder_exponentiates_log_scales() -> None:
    scales = torch.tensor([[0.5, 2.0, 4.0], [1.0, 3.0, 5.0]])
    qvec = torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]])

    covariance = build_covariance_from_parameters(scales.log(), qvec)

    torch.testing.assert_close(covariance, torch.diag_embed(scales.square()))


def test_parameter_builder_is_differentiable() -> None:
    log_scales = torch.tensor([0.1, -0.2, 0.3], requires_grad=True)
    qvec = torch.tensor([1.0, 0.1, -0.2, 0.3], requires_grad=True)

    covariance = build_covariance_from_parameters(log_scales, qvec)
    covariance.square().sum().backward()

    assert log_scales.grad is not None
    assert qvec.grad is not None
    assert torch.isfinite(log_scales.grad).all()
    assert torch.isfinite(qvec.grad).all()


def test_rejects_mismatched_batch_dimensions() -> None:
    with pytest.raises(ValueError, match="matching batch dimensions"):
        build_covariance(torch.ones((2, 3)), torch.ones((3, 4)))


def test_rejects_mismatched_dtypes() -> None:
    with pytest.raises(ValueError, match="same device and dtype"):
        build_covariance(
            torch.ones(3, dtype=torch.float32),
            torch.ones(4, dtype=torch.float64),
        )


@pytest.mark.parametrize(
    ("scales", "qvec", "message"),
    [
        (torch.ones(2), torch.ones(4), "Expected scales shape"),
        (torch.ones(3), torch.ones(3), "Expected quaternion shape"),
        (torch.ones(3, dtype=torch.int64), torch.ones(4), "Scales must"),
        (torch.ones(3), torch.ones(4, dtype=torch.int64), "Quaternions must"),
    ],
)
def test_rejects_invalid_inputs(
    scales: torch.Tensor,
    qvec: torch.Tensor,
    message: str,
) -> None:
    with pytest.raises((TypeError, ValueError), match=message):
        build_covariance(scales, qvec)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fused_covariance_matches_torch_forward_and_backward() -> None:
    """Compare CUDA covariance values and both input gradients with PyTorch."""
    rng = torch.Generator(device="cuda").manual_seed(42)
    log_scales = torch.randn((128, 3), device="cuda", generator=rng).requires_grad_()
    qvec = torch.randn((128, 4), device="cuda", generator=rng).requires_grad_()
    upstream = torch.randn((128, 3, 3), device="cuda", generator=rng)

    expected = build_covariance_from_parameters(log_scales, qvec)
    actual = build_covariance_from_parameters(log_scales, qvec, validate_values=False)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)

    expected_grads = torch.autograd.grad(expected, (log_scales, qvec), upstream)
    actual_grads = torch.autograd.grad(actual, (log_scales, qvec), upstream)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad, atol=3e-4, rtol=3e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("rows", [[], [7, 1, 4, 1]])
def test_indexed_covariance_matches_dense_selection(rows: list[int]) -> None:
    """Compare selected outputs and full parameter gradients with dense gathering."""
    rng = torch.Generator(device="cuda").manual_seed(42)
    logs = torch.randn((8, 3), device="cuda", generator=rng).requires_grad_()
    rotations = torch.randn((8, 4), device="cuda", generator=rng).requires_grad_()
    indices = torch.tensor(rows, dtype=torch.int64, device="cuda")
    dense = build_covariance_from_parameters(logs, rotations, validate_values=False)
    actual = build_covariance_from_parameters(
        logs, rotations, validate_values=False, gaussian_indices=indices
    )
    expected = dense[indices]
    upstream = torch.randn(actual.shape, device="cuda", generator=rng)

    torch.testing.assert_close(actual, expected)
    actual_grad = torch.autograd.grad(actual, (logs, rotations), upstream)
    expected_grad = torch.autograd.grad(expected, (logs, rotations), upstream)
    for indexed, full in zip(actual_grad, expected_grad, strict=True):
        torch.testing.assert_close(indexed, full, atol=2e-5, rtol=2e-5)
