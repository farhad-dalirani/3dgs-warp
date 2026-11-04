"""Compare the actual Warp kernel against the readable PyTorch reference."""

import pytest
import torch
import warp as wp

from gaussian_splatting.config import RendererConfig
from gaussian_splatting.renderer.factory import create_renderer
from gaussian_splatting.renderer.footprints import invert_covariances_2d
from gaussian_splatting.renderer.kernels import rasterize_warp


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
    expected = renderer.rasterizer(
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
