import torch

from gaussian_splatting.renderer.alpha_blending import gaussian_falloff_2d


def test_gaussian_falloff_2d_evaluates_power_and_exponential() -> None:
    pixels = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 2.0]])

    power, weight = gaussian_falloff_2d(
        pixels_xy=pixels,
        mean_px=torch.tensor([0.0, 0.0]),
        conic=torch.tensor([1.0, 0.0, 1.0]),
    )

    expected_power = torch.tensor([0.0, -0.5, -2.0])
    torch.testing.assert_close(power, expected_power)
    torch.testing.assert_close(weight, torch.exp(expected_power))


def test_gaussian_falloff_2d_includes_cross_term() -> None:
    power, _ = gaussian_falloff_2d(
        pixels_xy=torch.tensor([[1.0, 2.0]]),
        mean_px=torch.tensor([0.0, 0.0]),
        conic=torch.tensor([2.0, 0.5, 3.0]),
    )

    torch.testing.assert_close(power, torch.tensor([-8.0]))
