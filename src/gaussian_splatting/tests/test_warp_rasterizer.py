"""Compare the actual Warp kernel against the readable PyTorch reference."""

import pytest
import torch
import warp as wp

from gaussian_splatting.config import RendererConfig
from gaussian_splatting.renderer.alpha_blending import gaussian_falloff_2d
from gaussian_splatting.renderer.factory import create_renderer
from gaussian_splatting.renderer.footprints import invert_covariances_2d
from gaussian_splatting.renderer.rasterizer_kernels import rasterize_warp
from gaussian_splatting.utils.tiles import tile_id_to_pixel_coordinates


@pytest.mark.parametrize("tile_size,count", [(1, 2), (2, 0), (4, 259), (17, 3)])
@pytest.mark.parametrize("batch_sizes", [(32, 256), (7, 32)])
@pytest.mark.parametrize(
    "device,cpu_blocks",
    [
        ("cpu", False),
        ("cpu", True),
        pytest.param(
            "cuda",
            False,
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA unavailable"
            ),
        ),
    ],
)
def test_warp_matches_reference(
    tile_size, count, batch_sizes, device, cpu_blocks, monkeypatch
):
    monkeypatch.setattr(wp.config, "enable_cpu_blocks", cpu_blocks)
    monkeypatch.setattr(
        wp.config, "kernel_cache_dir", "/tmp/gaussian-splatting-warp-cache"
    )
    renderer = create_renderer(RendererConfig(tile_size=tile_size, maximum_alpha=0.995))
    width, height = tile_size + 1, tile_size + 2
    cols = (width + tile_size - 1) // tile_size
    rows = (height + tile_size - 1) // tile_size
    generator = torch.Generator().manual_seed(42)
    means = torch.rand((count, 2), generator=generator).to(device) * tile_size
    covariances = torch.tensor([[2.0, 0.3], [0.3, 1.0]], device=device).repeat(
        count, 1, 1
    )
    colors = torch.rand((count, 3), generator=generator).to(device)
    opacities = torch.full((count, 1), 0.05, device=device)
    if count == 2:
        means.zero_()
        opacities.fill_(1.0)
    # One populated tile, then empty tiles: a partial final chunk must not
    # accidentally process rows outside the current tile's interval.
    ranges = torch.zeros((rows * cols, 2), dtype=torch.int64, device=device)
    ranges[0, 1] = count
    if count > 256:
        ranges[0, 1] = 257
        ranges[1] = torch.tensor([257, count], device=device)
    expected = reference_rasterizer(
        renderer,
        width,
        height,
        ranges.cpu(),
        means.cpu(),
        covariances.cpu(),
        colors.cpu(),
        opacities.cpu(),
    )
    actual = rasterize_warp(
        width,
        height,
        tile_size,
        ranges,
        means,
        invert_covariances_2d(covariances),
        colors,
        opacities,
        renderer.minimum_alpha,
        renderer.maximum_alpha,
        renderer.minimum_transmittance,
        gaussian_chunk_size=batch_sizes[0],
        pixel_batch_size=batch_sizes[1],
    )
    torch.testing.assert_close(actual.cpu(), expected, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA unavailable"
            ),
        ),
    ],
)
@pytest.mark.parametrize(
    "maximum_alpha,minimum_transmittance", [(0.8, 0.08), (1.0, 0.0)]
)
@pytest.mark.parametrize("shared_attributes", [False, True])
def test_warp_backward_matches_reference(
    device, maximum_alpha, minimum_transmittance, shared_attributes, monkeypatch
):
    monkeypatch.setattr(
        wp.config, "kernel_cache_dir", "/tmp/gaussian-splatting-warp-cache"
    )
    renderer = create_renderer(
        RendererConfig(
            tile_size=2,
            minimum_alpha=0.05,
            maximum_alpha=maximum_alpha,
            minimum_transmittance=minimum_transmittance,
            gaussian_chunk_size=3,
        )
    )
    means = torch.tensor(
        [[0.3, 0.1], [0.2, 0.5], [0.0, 0.0], [0.2, 0.3], [0.1, 0.2]],
        device=device,
    )
    covariances = torch.tensor([[2.0, 0.3], [0.3, 1.0]], device=device).repeat(5, 1, 1)
    colors = torch.linspace(0.1, 0.9, 15, device=device).reshape(5, 3)
    opacities = torch.tensor([[0.6], [0.01], [1.0], [0.75], [0.4]], device=device)
    inputs = tuple(t.requires_grad_() for t in (means, covariances, colors, opacities))
    if shared_attributes:
        ids = torch.tensor([0, 1, 2, 3, 4, 4, 0], device=device)
        ranges = torch.tensor([[0, 5], [5, 7]], device=device)
        actual = renderer.rasterizer(3, 2, ranges, *inputs, overlap_ids=ids.int())
        expected = reference_rasterizer(
            renderer, 3, 2, ranges, *(attribute[ids] for attribute in inputs)
        )
    else:
        ranges = torch.tensor([[0, 5], [5, 5]], device=device)
        actual = renderer.rasterizer(3, 2, ranges, *inputs)
        expected = reference_rasterizer(renderer, 3, 2, ranges, *inputs)
    grad_canvas = (
        torch.linspace(-0.5, 0.5, 18, device=device).reshape(2, 3, 3).permute(2, 0, 1)
    )

    actual_grads = torch.autograd.grad(actual, inputs, grad_canvas)
    expected_grads = torch.autograd.grad(expected, inputs, grad_canvas)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(actual_grads, expected_grads, rtol=5e-5, atol=2e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_tile_early_exit_preserves_forward_and_backward_state() -> None:
    renderer = create_renderer(
        RendererConfig(tile_size=2, gaussian_chunk_size=1, minimum_transmittance=0.1)
    )
    device = "cuda"
    ranges = torch.tensor([[0, 4]], device=device)
    inputs = (
        torch.zeros((4, 2), device=device, requires_grad=True),
        torch.eye(2, device=device).repeat(4, 1, 1).requires_grad_(),
        torch.full((4, 3), 0.5, device=device, requires_grad=True),
        torch.full((4, 1), 0.7, device=device, requires_grad=True),
    )

    actual = renderer.rasterizer(1, 1, ranges, *inputs)
    expected = reference_rasterizer(renderer, 1, 1, ranges, *inputs)
    actual_grads = torch.autograd.grad(actual.sum(), inputs)
    expected_grads = torch.autograd.grad(expected.sum(), inputs)

    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_grads, expected_grads)


def reference_rasterizer(
    self,
    image_width,
    image_height,
    tile_ranges,
    sorted_means_px,
    sorted_covariances_px,
    sorted_colors,
    sorted_opacities,
):
    """Independent test oracle for the Warp compositing rules."""
    sorted_conics = invert_covariances_2d(sorted_covariances_px)
    # A zero-initialized canvas implements a fixed black background.
    canvas = sorted_means_px.new_zeros(
        size=(3, image_height, image_width),
    )
    num_tiles = tile_ranges.shape[0]

    for tile_id in range(num_tiles):
        # Select this tile's front-to-back Gaussian interval. Empty tiles
        # retain their zero-valued background pixels.
        start = tile_ranges[tile_id, 0].item()
        end = tile_ranges[tile_id, 1].item()
        if start == end:
            continue

        # Evaluate all pixels in the tile as one small tensor batch. Edge
        # tiles are automatically clipped to the image dimensions.
        pixels_xy = tile_id_to_pixel_coordinates(
            tile_id=tile_id,
            image_width=image_width,
            image_height=image_height,
            tile_size=self.tile_size,
            device=sorted_means_px.device,
        ).to(dtype=sorted_means_px.dtype)
        pixel_count = pixels_xy.shape[0]

        # Accumulate premultiplied color and remaining visibility for each
        # pixel independently. Inactive pixels have saturated and no longer
        # inspect farther Gaussians.
        tile_colors = sorted_colors.new_zeros((pixel_count, 3))
        transmittance = sorted_opacities.new_ones((pixel_count,))
        active = torch.ones(
            (pixel_count,),
            dtype=torch.bool,
            device=sorted_means_px.device,
        )

        for gaussian_index in range(start, end):
            # Evaluate the current Gaussian footprint at every tile pixel.
            power, gaussian_weight = gaussian_falloff_2d(
                pixels_xy=pixels_xy,
                mean_px=sorted_means_px[gaussian_index],
                conic=sorted_conics[gaussian_index],
            )
            opacity = sorted_opacities[gaussian_index].squeeze()
            alpha = torch.clamp_max(
                opacity * gaussian_weight,
                self.maximum_alpha,
            )

            # Match the reference acceptance rules: ignore invalid
            # positive powers, negligible alpha, and already-finished
            # pixels.
            eligible = active & (power <= 0.0) & (alpha >= self.minimum_alpha)

            # The reference rasterizer tests the candidate transmittance
            # before blending. A contribution that crosses the saturation
            # threshold terminates that pixel but is not added to its color.
            candidate_transmittance = transmittance * (1.0 - alpha)
            saturates = eligible & (
                candidate_transmittance < self.minimum_transmittance
            )
            contributes = eligible & ~saturates
            effective_alpha = torch.where(contributes, alpha, 0.0)

            # Front-to-back compositing: C += T * alpha * color.
            tile_colors = (
                tile_colors
                + (transmittance * effective_alpha).unsqueeze(1)
                * sorted_colors[gaussian_index]
            )
            transmittance = torch.where(
                contributes,
                candidate_transmittance,
                transmittance,
            )

            # Pixels that saturated above no longer process farther splats.
            active = active & ~saturates
            if not torch.any(active).item():
                break

        # Scatter this tile's pixel batch back into the channel-first image.
        pixel_x, pixel_y = pixels_xy.to(dtype=torch.int64).unbind(dim=1)
        canvas[:, pixel_y, pixel_x] = tile_colors.mT

    return canvas
