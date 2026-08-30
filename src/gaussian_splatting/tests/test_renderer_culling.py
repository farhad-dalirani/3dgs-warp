import pytest
import torch

from gaussian_splatting.config import RendererConfig
from gaussian_splatting.renderer.culling import Culling
from gaussian_splatting.renderer.factory import create_culling


def test_indices_beyond_near_plane_returns_surviving_indices() -> None:
    means_c = torch.tensor(
        [
            [0.0, 0.0, -1.0],
            [0.0, 0.0, 0.2],
            [1.0, 2.0, 0.21],
            [3.0, 4.0, 2.0],
        ]
    )

    surviving_indices = Culling(near_camera_threshold=0.2).indices_beyond_near_plane(
        means_c
    )

    torch.testing.assert_close(surviving_indices, torch.tensor([2, 3]))


def test_indices_beyond_near_plane_uses_renderer_config_threshold() -> None:
    culling = create_culling(RendererConfig(near_camera_threshold=1.0))
    means_c = torch.tensor([[0.0, 0.0, 0.9], [0.0, 0.0, 1.1]])

    surviving_indices = culling.indices_beyond_near_plane(means_c)

    torch.testing.assert_close(surviving_indices, torch.tensor([1]))


@pytest.mark.parametrize("shape", [(3,), (2, 2), (1, 3, 1)])
def test_indices_beyond_near_plane_rejects_invalid_shape(
    shape: tuple[int, ...],
) -> None:
    with pytest.raises(ValueError, match="means_c shape"):
        Culling(near_camera_threshold=0.2).indices_beyond_near_plane(torch.zeros(shape))


def test_indices_beyond_near_plane_rejects_integer_input() -> None:
    with pytest.raises(TypeError, match="floating-point dtype"):
        Culling(near_camera_threshold=0.2).indices_beyond_near_plane(
            torch.zeros((1, 3), dtype=torch.int64)
        )


def test_indices_beyond_near_plane_rejects_non_finite_input() -> None:
    with pytest.raises(ValueError, match="finite values"):
        Culling(near_camera_threshold=0.2).indices_beyond_near_plane(
            torch.tensor([[0.0, 0.0, torch.nan]])
        )


@pytest.mark.parametrize("threshold", [0.0, -0.1, float("inf"), float("nan")])
def test_renderer_config_rejects_invalid_near_threshold(threshold: float) -> None:
    with pytest.raises(ValueError, match="near_camera_threshold"):
        RendererConfig(near_camera_threshold=threshold)


@pytest.mark.parametrize("threshold", [0.0, -0.1, float("inf"), float("nan")])
def test_culling_rejects_invalid_near_threshold(threshold: float) -> None:
    with pytest.raises(ValueError, match="near_camera_threshold"):
        Culling(near_camera_threshold=threshold)


def test_create_culling_uses_default_renderer_config() -> None:
    culling = create_culling()

    assert culling.near_camera_threshold == RendererConfig().near_camera_threshold


def test_renderer_config_exposes_projection_stability_controls() -> None:
    config = RendererConfig()

    assert config.guard_band_factor == 1.3
    assert config.minimum_variance_px == 0.3


@pytest.mark.parametrize("factor", [0.0, -0.1, float("inf"), float("nan")])
def test_renderer_config_rejects_invalid_guard_band_factor(factor: float) -> None:
    with pytest.raises(ValueError, match="guard_band_factor"):
        RendererConfig(guard_band_factor=factor)


@pytest.mark.parametrize("variance", [-0.1, float("inf"), float("nan")])
def test_renderer_config_rejects_invalid_minimum_variance(variance: float) -> None:
    with pytest.raises(ValueError, match="minimum_variance_px"):
        RendererConfig(minimum_variance_px=variance)
