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
        minimum_alpha=0.01,
        maximum_alpha=0.9,
        minimum_transmittance=0.001,
        gaussian_chunk_size=7,
        pixel_batch_size=32,
    )

    renderer = create_renderer(config)

    assert renderer.culling.near_camera_threshold == 0.75
    assert renderer.culling.determinant_epsilon == 1e-6
    assert renderer.guard_band_factor == 1.5
    assert renderer.minimum_variance_px == 0.4
    assert renderer.tile_size == 8
    assert renderer.minimum_alpha == 0.01
    assert renderer.maximum_alpha == 0.9
    assert renderer.minimum_transmittance == 0.001
    assert renderer.gaussian_chunk_size == 7
    assert renderer.pixel_batch_size == 32


def test_create_renderer_uses_default_config() -> None:
    renderer = create_renderer()
    config = RendererConfig()

    assert renderer.culling.near_camera_threshold == config.near_camera_threshold
    assert renderer.culling.determinant_epsilon == config.determinant_epsilon
    assert renderer.guard_band_factor == config.guard_band_factor
    assert renderer.minimum_variance_px == config.minimum_variance_px
    assert renderer.tile_size == config.tile_size
    assert renderer.minimum_alpha == config.minimum_alpha
    assert renderer.maximum_alpha == config.maximum_alpha
    assert renderer.minimum_transmittance == config.minimum_transmittance


def test_rasterizer_blends_one_gaussian_on_black_background() -> None:
    renderer = create_renderer(RendererConfig(tile_size=2))

    image = renderer.rasterizer(
        image_width=2,
        image_height=2,
        tile_ranges=torch.tensor([[0, 1]]),
        sorted_means_px=torch.tensor([[0.0, 0.0]]),
        sorted_covariances_px=torch.eye(2).unsqueeze(0),
        sorted_colors=torch.tensor([[1.0, 0.0, 0.0]]),
        sorted_opacities=torch.tensor([[0.5]]),
    )

    assert image.shape == (3, 2, 2)
    torch.testing.assert_close(image[:, 0, 0], torch.tensor([0.5, 0.0, 0.0]))


def test_rasterizer_leaves_empty_tiles_black() -> None:
    renderer = create_renderer(RendererConfig(tile_size=2))

    image = renderer.rasterizer(
        image_width=2,
        image_height=2,
        tile_ranges=torch.tensor([[0, 0]]),
        sorted_means_px=torch.empty((0, 2)),
        sorted_covariances_px=torch.empty((0, 2, 2)),
        sorted_colors=torch.empty((0, 3)),
        sorted_opacities=torch.empty((0, 1)),
    )

    torch.testing.assert_close(image, torch.zeros((3, 2, 2)))


def test_rasterizer_does_not_blend_contribution_that_saturates_pixel() -> None:
    renderer = create_renderer(RendererConfig(tile_size=1, maximum_alpha=0.995))

    image = renderer.rasterizer(
        image_width=1,
        image_height=1,
        tile_ranges=torch.tensor([[0, 2]]),
        sorted_means_px=torch.tensor([[0.0, 0.0], [0.0, 0.0]]),
        sorted_covariances_px=torch.eye(2).repeat(2, 1, 1),
        sorted_colors=torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        sorted_opacities=torch.ones((2, 1)),
    )

    torch.testing.assert_close(
        image[:, 0, 0],
        torch.tensor([0.995, 0.0, 0.0]),
    )


def test_trusted_render_utilities_do_not_read_device_scalars(monkeypatch) -> None:
    from gaussian_splatting.model.covariance import build_covariance_from_parameters
    from gaussian_splatting.renderer.footprints import invert_covariances_2d
    from gaussian_splatting.renderer.projections import (
        project_gaussian_covariances_camera_to_pixels,
    )
    from gaussian_splatting.renderer.sorting import (
        sort_gaussians_by_tile_and_depth,
        tile_ranges_from_sorted_ids,
    )

    def calculate(validate_values):
        covariance = build_covariance_from_parameters(
            torch.zeros((2, 3)),
            torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(2, 1),
            validate_values=validate_values,
        )
        means = torch.tensor([[0.0, 0.0, 2.0], [1.0, 0.0, 3.0]])
        selected = create_renderer().culling.indices_beyond_near_plane(
            means, validate_values=validate_values
        )
        projected = project_gaussian_covariances_camera_to_pixels(
            covariance,
            means,
            torch.ones(2),
            torch.ones(2),
            validate_values=validate_values,
        )
        conics = invert_covariances_2d(projected, validate_values=validate_values)
        pairs = torch.tensor([[1, 0], [0, 1], [0, 0]])
        order = sort_gaussians_by_tile_and_depth(
            pairs, selected, means[:, 2], validate_values=validate_values
        )
        ranges = tile_ranges_from_sorted_ids(
            pairs[order, 0].contiguous(), 3, validate_values=validate_values
        )
        return covariance, conics, order, ranges

    expected = calculate(True)

    def reject_scalar_read(*args, **kwargs):
        raise AssertionError("Render utility attempted to read a tensor into Python")

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "item", reject_scalar_read)
        patch.setattr(torch.Tensor, "__bool__", reject_scalar_read)
        actual = calculate(False)
    for result, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(result, reference)
