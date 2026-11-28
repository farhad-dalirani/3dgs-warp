"""Test Warp spherical-harmonic color evaluation."""

import pytest
import torch
from torch.nn.functional import normalize

from gaussian_splatting.model.spherical_harmonics import (
    evaluate_indexed_sh_colors,
    evaluate_sh_colors,
    initialize_sh_coefficients,
)

DEVICES = (
    "cpu",
    pytest.param(
        "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
    ),
)


def _reference_colors(
    coefficients: torch.Tensor, directions: torch.Tensor, degree: int
) -> torch.Tensor:
    """Evaluate the Graphdeco basis with PyTorch for comparison."""
    x, y, z = normalize(directions, dim=1).unbind(dim=1)
    xx, yy, zz = x.square(), y.square(), z.square()
    basis = torch.stack(
        (
            torch.full_like(x, 0.28209479177387814),
            -0.4886025119029199 * y,
            0.4886025119029199 * z,
            -0.4886025119029199 * x,
            1.0925484305920792 * x * y,
            -1.0925484305920792 * y * z,
            0.31539156525252005 * (2 * zz - xx - yy),
            -1.0925484305920792 * x * z,
            0.5462742152960396 * (xx - yy),
            -0.5900435899266435 * y * (3 * xx - yy),
            2.890611442640554 * x * y * z,
            -0.4570457994644658 * y * (4 * zz - xx - yy),
            0.3731763325901154 * z * (2 * zz - 3 * xx - 3 * yy),
            -0.4570457994644658 * x * (4 * zz - xx - yy),
            1.445305721320277 * z * (xx - yy),
            -0.5900435899266435 * x * (xx - 3 * yy),
        ),
        dim=1,
    )
    count = (degree + 1) ** 2
    return ((basis[:, :count, None] * coefficients[:, :count]).sum(1) + 0.5).clamp_min(
        0.0
    )


@pytest.mark.parametrize("device", DEVICES)
def test_initialize_rgb_round_trip(device: str) -> None:
    """Recover the input RGB before any directional coefficients are trained."""
    rgb = torch.tensor([[0.0, 0.2, 1.0], [0.1, 0.5, 0.9]], device=device)
    directions = torch.tensor([[1.0, 2.0, 3.0], [-2.0, 1.0, 1.0]], device=device)
    coefficients = initialize_sh_coefficients(rgb)

    assert coefficients.shape == (2, 16, 3)
    assert torch.count_nonzero(coefficients[:, 1:]) == 0
    for degree in range(4):
        torch.testing.assert_close(
            evaluate_sh_colors(coefficients, directions, degree), rgb
        )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("degree", range(4))
def test_colors_and_gradients_match_graphdeco(degree: int, device: str) -> None:
    """Match forward values and gradients at each active degree."""
    generator = torch.Generator().manual_seed(17)
    coefficients = (
        torch.randn((6, 3, 16), generator=generator).to(device).transpose(1, 2)
    ).requires_grad_()
    directions = (
        torch.randn((3, 6), generator=generator).to(device).T
    ).requires_grad_()
    weights = torch.randn((6, 3), generator=generator).to(device)

    actual = evaluate_sh_colors(coefficients, directions, degree)
    expected = _reference_colors(coefficients, directions, degree)
    torch.testing.assert_close(actual, expected)
    actual_grads = torch.autograd.grad(actual, (coefficients, directions), weights)
    expected_grads = torch.autograd.grad(expected, (coefficients, directions), weights)
    torch.testing.assert_close(actual_grads, expected_grads)
    assert torch.count_nonzero(actual_grads[0][:, (degree + 1) ** 2 :]) == 0


def test_color_clamps_only_negative_channels() -> None:
    """Preserve positive values above one and clip negative values."""
    coefficients = torch.zeros((1, 4, 3))
    coefficients[0, 3] = torch.tensor([2.0, 0.0, -2.0])
    directions = torch.tensor([[2.0, 0.0, 0.0]])
    torch.testing.assert_close(
        evaluate_sh_colors(coefficients, directions, degree=0),
        torch.full((1, 3), 0.5),
    )
    colors = evaluate_sh_colors(coefficients, directions, degree=1)
    assert colors[0, 0] == 0.0
    assert colors[0, 2] > 1.0


def test_empty_inputs_support_backward() -> None:
    """Return empty colors and gradients for an empty batch."""
    rgb = torch.empty((0, 3), requires_grad=True)
    directions = torch.empty_like(rgb, requires_grad=True)
    colors = evaluate_sh_colors(initialize_sh_coefficients(rgb), directions, degree=3)
    assert colors.shape == rgb.shape
    for gradient in torch.autograd.grad(colors.sum(), (rgb, directions)):
        assert gradient.shape == rgb.shape


def test_active_degree_requires_available_coefficients() -> None:
    """Reject degrees above the coefficient capacity."""
    rgb = torch.zeros((1, 3))
    coefficients = initialize_sh_coefficients(rgb, max_degree=1)
    with pytest.raises(ValueError, match="K >= 9"):
        evaluate_sh_colors(coefficients, rgb, degree=2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "degree, rows", [(1, [5, 2, 5]), (2, [5, 2]), (3, [5, 2]), (3, [])]
)
def test_indexed_sh_matches_gathered_colors_and_gradients(degree, rows) -> None:
    """Compare indexed Warp reads and gradients with explicit PyTorch gathers."""
    rng = torch.Generator(device="cuda").manual_seed(42)
    dc = torch.randn(8, 1, 3, device="cuda", generator=rng).requires_grad_()
    higher = torch.randn(8, 15, 3, device="cuda", generator=rng).requires_grad_()
    directions = torch.randn(
        len(rows), 3, device="cuda", generator=rng
    ).requires_grad_()
    indices = torch.tensor(rows, device="cuda", dtype=torch.int64)
    expected = evaluate_sh_colors(
        torch.cat((dc[indices], higher[indices]), dim=1), directions, degree
    )
    actual = evaluate_indexed_sh_colors(dc, higher, indices, directions, degree)
    torch.testing.assert_close(actual, expected)
    upstream = torch.randn(actual.shape, device="cuda", generator=rng)
    inputs = dc, higher, directions
    expected_grads = torch.autograd.grad(expected, inputs, upstream)
    actual_grads = torch.autograd.grad(actual, inputs, upstream)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=2e-5, atol=2e-5)
