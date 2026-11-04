"""Cooperative, forward-only Warp rasterization of tile-sorted Gaussians."""

from functools import lru_cache

import torch
import warp as wp

from gaussian_splatting.config import RendererConfig


@wp.func
def gaussian_falloff_2d_wp(
    pixel_xy: wp.vec2,
    mean_px: wp.vec2,
    conic: wp.vec3,
):
    """Return power and exp(power) for one pixel and a projected Gaussian.

    conic packs the inverse 2D covariance as (A, B, C), representing
    [[A, B], [B, C]]. Opacity and alpha thresholds belong to compositing.
    """
    delta = pixel_xy - mean_px
    dx = delta[0]
    dy = delta[1]
    power = -0.5 * (conic[0] * dx * dx + 2.0 * conic[1] * dx * dy + conic[2] * dy * dy)
    return power, wp.exp(power)


@wp.func
def pixel_coordinates_wp(
    index: int, pixel_base: int, tile_i: int, tile_j: int, tile_size: int
):
    local = pixel_base + index
    return wp.vec2(
        float(tile_j * tile_size + local % tile_size),
        float(tile_i * tile_size + local // tile_size),
    )


@wp.func
def gaussian_power_alpha_wp(
    pixel_xy: wp.vec2,
    mean_x: float,
    mean_y: float,
    a: float,
    b: float,
    c: float,
    opacity: float,
    maximum_alpha: float,
):
    """One pixel–Gaussian pair; tile_map evaluates the whole pair grid."""
    power, weight = gaussian_falloff_2d_wp(
        pixel_xy, wp.vec2(mean_x, mean_y), wp.vec3(a, b, c)
    )
    return wp.vec2(power, wp.min(maximum_alpha, opacity * weight))


@lru_cache(maxsize=None)
def get_rasterizer_kernel(gaussian_chunk_size: int, pixel_batch_size: int):
    """Cache a compiled kernel specialization for each pair of batch sizes."""
    gaussian_chunk_size = wp.constant(gaussian_chunk_size)
    pixel_batch_size = wp.constant(pixel_batch_size)

    @wp.kernel(enable_backward=False)
    def rasterizer_wp(
        canvas: wp.array3d[wp.float32],
        image_width: int,
        image_height: int,
        tile_size: int,
        num_tile_col: int,
        tile_ranges: wp.array2d[wp.int64],
        sorted_means_px: wp.array2d[wp.float32],
        sorted_conics: wp.array2d[wp.float32],
        sorted_colors: wp.array2d[wp.float32],
        sorted_opacities: wp.array2d[wp.float32],
        minimum_alpha: float,
        maximum_alpha: float,
        minimum_transmittance: float,
    ):
        tile_i, tile_j, lane = wp.tid()
        tile_id = tile_i * num_tile_col + tile_j
        start = int(tile_ranges[tile_id, 0])
        end = int(tile_ranges[tile_id, 1])

        # Uniform loops keep all lanes participating in every cooperative operation.
        # Striding also supports tiles larger or smaller than the launch block.
        for pixel_base in range(0, tile_size * tile_size, wp.block_dim()):
            pixel_local = pixel_base + lane
            y = tile_i * tile_size + pixel_local // tile_size
            x = tile_j * tile_size + pixel_local % tile_size
            active = (
                pixel_local < tile_size * tile_size
                and y < image_height
                and x < image_width
            )
            transmittance = float(1.0)
            color = wp.vec3(0.0)
            batch_start = start
            while batch_start < end:
                # Pixels vary down rows; Gaussians vary across columns. Every
                # tile_map operand has shape (pixel_batch_size, gaussian_chunk_size).
                pixels = wp.tile_map(
                    pixel_coordinates_wp,
                    wp.tile_arange(pixel_batch_size, dtype=int),
                    pixel_base,
                    tile_i,
                    tile_j,
                    tile_size,
                )
                pixel_pairs = wp.tile_broadcast(
                    wp.tile_reshape(pixels, shape=(pixel_batch_size, 1)),
                    shape=(pixel_batch_size, gaussian_chunk_size),
                )
                mean_x_column = wp.tile_load(
                    sorted_means_px,
                    shape=(gaussian_chunk_size, 1),
                    offset=(batch_start, 0),
                )
                mean_x_pairs = wp.tile_broadcast(
                    wp.tile_transpose(mean_x_column),
                    shape=(pixel_batch_size, gaussian_chunk_size),
                )
                mean_y_column = wp.tile_load(
                    sorted_means_px,
                    shape=(gaussian_chunk_size, 1),
                    offset=(batch_start, 1),
                )
                mean_y_pairs = wp.tile_broadcast(
                    wp.tile_transpose(mean_y_column),
                    shape=(pixel_batch_size, gaussian_chunk_size),
                )
                a_column = wp.tile_load(
                    sorted_conics,
                    shape=(gaussian_chunk_size, 1),
                    offset=(batch_start, 0),
                )
                a_pairs = wp.tile_broadcast(
                    wp.tile_transpose(a_column),
                    shape=(pixel_batch_size, gaussian_chunk_size),
                )
                b_column = wp.tile_load(
                    sorted_conics,
                    shape=(gaussian_chunk_size, 1),
                    offset=(batch_start, 1),
                )
                b_pairs = wp.tile_broadcast(
                    wp.tile_transpose(b_column),
                    shape=(pixel_batch_size, gaussian_chunk_size),
                )
                c_column = wp.tile_load(
                    sorted_conics,
                    shape=(gaussian_chunk_size, 1),
                    offset=(batch_start, 2),
                )
                c_pairs = wp.tile_broadcast(
                    wp.tile_transpose(c_column),
                    shape=(pixel_batch_size, gaussian_chunk_size),
                )
                opacity_column = wp.tile_load(
                    sorted_opacities,
                    shape=(gaussian_chunk_size, 1),
                    offset=(batch_start, 0),
                )
                opacity_pairs = wp.tile_broadcast(
                    wp.tile_transpose(opacity_column),
                    shape=(pixel_batch_size, gaussian_chunk_size),
                )
                # The expensive exponential is evaluated for the complete batch
                # before the ordered compositing loop below.
                evaluations = wp.tile_map(
                    gaussian_power_alpha_wp,
                    pixel_pairs,
                    mean_x_pairs,
                    mean_y_pairs,
                    a_pairs,
                    b_pairs,
                    c_pairs,
                    opacity_pairs,
                    maximum_alpha,
                )
                colors = wp.tile_load(
                    sorted_colors,
                    shape=(gaussian_chunk_size, 3),
                    offset=(batch_start, 0),
                    storage="shared",
                )
                count = wp.min(gaussian_chunk_size, end - batch_start)
                for g in range(count):
                    # Extract uniformly so inactive lanes still participate.
                    evaluation = wp.tile_extract(evaluations, lane, g)
                    rgb = wp.vec3(
                        wp.tile_extract(colors, g, 0),
                        wp.tile_extract(colors, g, 1),
                        wp.tile_extract(colors, g, 2),
                    )
                    if active:
                        power = evaluation[0]
                        alpha = evaluation[1]
                        if power <= 0.0 and alpha >= minimum_alpha:
                            candidate = transmittance * (1.0 - alpha)
                            if candidate < minimum_transmittance:
                                active = False
                            else:
                                color = color + transmittance * alpha * rgb
                                transmittance = candidate
                batch_start = batch_start + gaussian_chunk_size
            if (
                pixel_local < tile_size * tile_size
                and y < image_height
                and x < image_width
            ):
                canvas[0, y, x] = color[0]
                canvas[1, y, x] = color[1]
                canvas[2, y, x] = color[2]

    return rasterizer_wp


def rasterize_warp(
    image_width: int,
    image_height: int,
    tile_size: int,
    tile_ranges: torch.Tensor,
    sorted_means_px: torch.Tensor,
    sorted_conics: torch.Tensor,
    sorted_colors: torch.Tensor,
    sorted_opacities: torch.Tensor,
    minimum_alpha: float,
    maximum_alpha: float,
    minimum_transmittance: float,
    gaussian_chunk_size: int = RendererConfig.gaussian_chunk_size,
    pixel_batch_size: int = RendererConfig.pixel_batch_size,
) -> torch.Tensor:
    """Rasterize float32 tensors without a PyTorch autograd connection.

    Inputs must share a device and use the duplicated, front-to-back tile order.
    CUDA launches use PyTorch's current stream so producers and consumers stay
    ordered without a device-wide synchronization.
    """
    # Validate launch settings even when this wrapper is called directly.
    RendererConfig(
        gaussian_chunk_size=gaussian_chunk_size, pixel_batch_size=pixel_batch_size
    )
    attributes = (sorted_means_px, sorted_conics, sorted_colors, sorted_opacities)
    if any(t.dtype != torch.float32 for t in attributes):
        raise TypeError("Warp rasterization requires float32 attributes")
    if any(t.device != sorted_means_px.device for t in (*attributes, tile_ranges)):
        raise ValueError("Warp rasterization inputs must share a device")
    if torch.is_grad_enabled() and any(t.requires_grad for t in attributes):
        raise ValueError(
            "Warp rasterization is forward-only; "
            "use the PyTorch rasterizer for gradients"
        )
    if image_width <= 0 or image_height <= 0 or tile_size <= 0:
        raise ValueError("Image dimensions and tile_size must be positive")
    rows = (image_height + tile_size - 1) // tile_size
    cols = (image_width + tile_size - 1) // tile_size
    count = sorted_means_px.shape[0]
    for tensor, shape in zip(
        attributes, ((count, 2), (count, 3), (count, 3), (count, 1)), strict=True
    ):
        if tuple(tensor.shape) != shape:
            raise ValueError(
                f"Expected attribute shape {shape}, got {tuple(tensor.shape)}"
            )
    if tile_ranges.dtype != torch.int64 or tile_ranges.shape != (rows * cols, 2):
        raise ValueError("tile_ranges must be int64 with shape (number of tiles, 2)")
    canvas = sorted_means_px.new_zeros((3, image_height, image_width))
    wp.init()
    arrays = [
        wp.from_torch(t.contiguous(), requires_grad=False)
        for t in (tile_ranges, *attributes)
    ]
    stream = None
    if canvas.is_cuda:
        stream = wp.stream_from_torch(torch.cuda.current_stream(canvas.device))
    wp.launch_tiled(
        get_rasterizer_kernel(gaussian_chunk_size, pixel_batch_size),
        dim=(rows, cols),
        inputs=[
            wp.from_torch(canvas),
            image_width,
            image_height,
            tile_size,
            cols,
            *arrays,
            minimum_alpha,
            maximum_alpha,
            minimum_transmittance,
        ],
        block_dim=int(pixel_batch_size),
        device=wp.device_from_torch(canvas.device),
        stream=stream,
    )
    return canvas
