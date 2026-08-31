import torch

from gaussian_splatting.config import RendererConfig
from gaussian_splatting.renderer.alignment import select_aligned, select_aligned_list
from gaussian_splatting.renderer.culling import Culling
from gaussian_splatting.renderer.factory import create_renderer
from gaussian_splatting.renderer.renderer import Renderer


def test_select_aligned_filters_matching_rows_from_all_tensors() -> None:
    indices, values = select_aligned(
        torch.tensor([True, False, True]),
        torch.tensor([2, 5, 9]),
        torch.tensor([[20.0], [50.0], [90.0]]),
    )

    torch.testing.assert_close(indices, torch.tensor([2, 9]))
    torch.testing.assert_close(values, torch.tensor([[20.0], [90.0]]))


def test_select_aligned_list_filters_matching_entries() -> None:
    values = [torch.tensor([2]), torch.tensor([5]), torch.tensor([9])]

    selected = select_aligned_list(torch.tensor([True, False, True]), values)

    assert len(selected) == 2
    torch.testing.assert_close(selected[0], torch.tensor([2]))
    torch.testing.assert_close(selected[1], torch.tensor([9]))


def test_renderer_accepts_culling_component() -> None:
    culling = Culling(near_camera_threshold=0.75, determinant_epsilon=1e-6)

    renderer = Renderer(
        culling=culling,
        guard_band_factor=1.3,
        minimum_variance_px=0.3,
        tile_size=16,
    )

    assert renderer.culling is culling


def test_create_renderer_builds_culling_from_config() -> None:
    config = RendererConfig(
        near_camera_threshold=0.75,
        guard_band_factor=1.5,
        minimum_variance_px=0.4,
        determinant_epsilon=1e-6,
        tile_size=8,
    )

    renderer = create_renderer(config)

    assert renderer.culling.near_camera_threshold == 0.75
    assert renderer.culling.determinant_epsilon == 1e-6
    assert renderer.guard_band_factor == 1.5
    assert renderer.minimum_variance_px == 0.4
    assert renderer.tile_size == 8


def test_create_renderer_uses_default_config() -> None:
    renderer = create_renderer()
    config = RendererConfig()

    assert renderer.culling.near_camera_threshold == config.near_camera_threshold
    assert renderer.culling.determinant_epsilon == config.determinant_epsilon
    assert renderer.guard_band_factor == config.guard_band_factor
    assert renderer.minimum_variance_px == config.minimum_variance_px
    assert renderer.tile_size == config.tile_size
