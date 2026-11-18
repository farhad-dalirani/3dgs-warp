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
    """Evaluate the 2D Gaussian falloff at one pixel.

    Args:
        pixel_xy: Pixel coordinates as an (x, y) vector.
        mean_px: Projected Gaussian center as an (x, y) vector.
        conic: Packed inverse covariance (A, B, C), representing
            [[A, B], [B, C]].

    Returns:
        Tuple of the quadratic exponent and its exponential. Opacity and
        alpha thresholds are applied separately during compositing.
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
    """Convert a pixel batch index to global image coordinates.

    Args:
        index: Pixel index within the current batch.
        pixel_base: First flattened pixel index within the image tile.
        tile_i: Image tile row index.
        tile_j: Image tile column index.
        tile_size: Width and height of an image tile in pixels.

    Returns:
        A vec2 containing global (x, y) pixel coordinates. Coordinates may
        exceed image bounds; the caller must mask inactive pixels.
    """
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
    """Evaluate the exponent and clamped alpha for a pixel–Gaussian pair.

    Args:
        pixel_xy: Global (x, y) pixel coordinates.
        mean_x: Projected Gaussian center's x coordinate.
        mean_y: Projected Gaussian center's y coordinate.
        a: Inverse covariance coefficient for dx squared.
        b: Inverse covariance coefficient for the dx * dy cross term.
        c: Inverse covariance coefficient for dy squared.
        opacity: Activated Gaussian opacity.
        maximum_alpha: Upper bound applied to opacity times falloff.

    Returns:
        A vec2 containing (power, alpha). The caller checks positive powers
        and the minimum alpha threshold before blending.
    """
    power, weight = gaussian_falloff_2d_wp(
        pixel_xy, wp.vec2(mean_x, mean_y), wp.vec3(a, b, c)
    )
    return wp.vec2(power, wp.min(maximum_alpha, opacity * weight))


@wp.func
def copy_scalar_wp(value: float):
    """Return a scalar unchanged for tile materialization.

    Args:
        value: Scalar element supplied by tile_map.

    Returns:
        The same scalar. Mapping this identity over a tile produces owning
        storage for values previously represented by a broadcast view.
    """
    return value


@wp.func
def copy_pixel_wp(value: wp.vec2):
    """Return a pixel vector unchanged for tile materialization.

    Args:
        value: Pixel (x, y) vector supplied by tile_map.

    Returns:
        The same vec2. Mapping this identity over a tile materializes its
        elements while preserving the vector element type.
    """
    return value


@lru_cache(maxsize=None)
def get_rasterizer_kernel(gaussian_chunk_size: int, pixel_batch_size: int):
    """Get a cached Warp kernel specialized for the requested batch sizes.

    Args:
        gaussian_chunk_size: Positive number of Gaussians per batch, used
            as a compile-time tile dimension.
        pixel_batch_size: Positive number of pixels per batch and CUDA
            threads per block, used as a compile-time tile dimension.

    Returns:
        A forward-only Warp kernel with helpers specialized for these sizes.
        Warp compiles and loads the kernel on first use for a device.

    Note:
        Callers must supply valid launch sizes. The rasterize_warp wrapper
        validates these settings before requesting a specialization.
    """
    gaussian_chunk_size = wp.constant(gaussian_chunk_size)
    pixel_batch_size = wp.constant(pixel_batch_size)

    @wp.func
    def load_gaussian_attribute_pairs_wp(
        attributes: wp.array2d[wp.float32], batch_start: int, column: int
    ):
        """Load one attribute column and broadcast it across a pixel batch.

        Args:
            attributes: Float32 array with shape (M, K), where M counts sorted
                Gaussian–tile overlaps and K counts attribute components.
            batch_start: First Gaussian overlap row to load.
            column: Attribute component index within [0, K).

        Returns:
            An owning float32 tile with shape (pixel_batch_size,
            gaussian_chunk_size). Each row repeats the same Gaussian attributes.
            Source rows past the array bounds load as zero.

        Note:
            Every thread in the block must participate in this cooperative call.
            The caller must ignore rows beyond the current tile's Gaussian range.
        """
        values = wp.tile_load(
            attributes,
            shape=(gaussian_chunk_size, 1),
            offset=(batch_start, column),
        )
        pairs = wp.tile_broadcast(
            wp.tile_transpose(values),
            shape=(pixel_batch_size, gaussian_chunk_size),
        )
        # Return owning storage rather than a view of a function-local tile.
        return wp.tile_map(copy_scalar_wp, pairs)

    @wp.func
    def make_pixel_pairs_wp(pixel_base: int, tile_i: int, tile_j: int, tile_size: int):
        """Broadcast pixel coordinates across a Gaussian batch.

        Args:
            pixel_base: First flattened pixel index within the image tile.
            tile_i: Image tile row index.
            tile_j: Image tile column index.
            tile_size: Width and height of an image tile in pixels.

        Returns:
            An owning tile with shape (pixel_batch_size, gaussian_chunk_size)
            and vec2 elements. Each row repeats one pixel's (x, y) coordinates;
            vector components do not add tile dimensions.

        Note:
            Every thread in the block must participate. Image-boundary and
            partial-batch masking are handled by the caller.
        """
        pixels = wp.tile_map(
            pixel_coordinates_wp,
            wp.tile_arange(pixel_batch_size, dtype=int),
            pixel_base,
            tile_i,
            tile_j,
            tile_size,
        )
        pairs = wp.tile_broadcast(
            wp.tile_reshape(pixels, shape=(pixel_batch_size, 1)),
            shape=(pixel_batch_size, gaussian_chunk_size),
        )
        # Broadcast/reshape are views; materialize before leaving this function.
        return wp.tile_map(copy_pixel_wp, pairs)

    @wp.kernel(enable_backward=False)
    def rasterizer_wp(
        canvas: wp.array3d[wp.float32],
        final_transmittance: wp.array2d[wp.float32],
        last_contributor: wp.array2d[wp.int32],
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
        """Composite tile-sorted Gaussians onto an RGB canvas in place.

        Args:
            canvas: Writable float32 RGB array with shape (3, H, W).
            final_transmittance: Per-pixel remaining transmittance, or an empty array.
            last_contributor: Per-pixel 1-based position in the tile range of
                the last blended Gaussian, with 0 for no contribution.
            image_width: Output width W in pixels.
            image_height: Output height H in pixels.
            tile_size: Width and height of a square image tile in pixels.
            num_tile_col: Number of image tile columns, including edge tiles.
            tile_ranges: Int64 array with shape (T, 2), containing half-open
                [start, end) ranges into the sorted Gaussian overlap arrays.
            sorted_means_px: Float32 projected centers with shape (M, 2).
            sorted_conics: Float32 inverse covariance coefficients (A, B, C)
                with shape (M, 3).
            sorted_colors: Float32 RGB colors with shape (M, 3).
            sorted_opacities: Float32 activated opacities with shape (M, 1).
            minimum_alpha: Smallest alpha accepted for blending.
            maximum_alpha: Upper bound on per-Gaussian alpha.
            minimum_transmittance: Stop a pixel before adding a contribution
                that would reduce its transmittance below this threshold.

        Note:
            Writes canvas in place and returns no value. Launch a tiled grid
            of (tile_rows, tile_columns) with pixel_batch_size threads per CUDA
            block. Each block handles one image tile. Attribute rows must be
            duplicated per overlap and sorted front to back within each tile.
            Falloff evaluation is batched; compositing preserves depth order.
            Inactive lanes still participate in all cooperative tile operations.
            Backward computation is disabled.
        """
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
            last_position = int(0)
            color = wp.vec3(0.0)
            # Pixel positions are unchanged across Gaussian batches.
            pixel_pairs = make_pixel_pairs_wp(pixel_base, tile_i, tile_j, tile_size)
            batch_start = start
            while batch_start < end:
                # Rows are pixels; columns are Gaussians in depth order.
                mean_x_pairs = load_gaussian_attribute_pairs_wp(
                    sorted_means_px, batch_start, 0
                )
                mean_y_pairs = load_gaussian_attribute_pairs_wp(
                    sorted_means_px, batch_start, 1
                )
                a_pairs = load_gaussian_attribute_pairs_wp(
                    sorted_conics, batch_start, 0
                )
                b_pairs = load_gaussian_attribute_pairs_wp(
                    sorted_conics, batch_start, 1
                )
                c_pairs = load_gaussian_attribute_pairs_wp(
                    sorted_conics, batch_start, 2
                )
                opacity_pairs = load_gaussian_attribute_pairs_wp(
                    sorted_opacities, batch_start, 0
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
                                last_position = batch_start - start + g + 1
                batch_start = batch_start + gaussian_chunk_size
            if (
                pixel_local < tile_size * tile_size
                and y < image_height
                and x < image_width
            ):
                canvas[0, y, x] = color[0]
                canvas[1, y, x] = color[1]
                canvas[2, y, x] = color[2]
                if final_transmittance.shape[0] != 0:
                    final_transmittance[y, x] = transmittance
                    last_contributor[y, x] = last_position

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
    *,
    backward_buffers: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Rasterize tile-sorted PyTorch tensors with the forward-only Warp kernel.

    Args:
        image_width: Positive output image width W in pixels.
        image_height: Positive output image height H in pixels.
        tile_size: Positive width and height of each square image tile.
        tile_ranges: Int64 tensor with shape (T, 2) containing half-open
            [start, end) overlap ranges for all image tiles.
        sorted_means_px: Float32 projected centers with shape (M, 2).
        sorted_conics: Float32 packed inverse covariances (A, B, C) with
            shape (M, 3).
        sorted_colors: Float32 RGB colors with shape (M, 3).
        sorted_opacities: Float32 activated opacities with shape (M, 1).
        minimum_alpha: Smallest alpha accepted for blending.
        maximum_alpha: Upper bound on per-Gaussian alpha.
        minimum_transmittance: Pixel traversal stops before a contribution
            would reduce transmittance below this threshold.
        gaussian_chunk_size: Compile-time number of Gaussians per batch.
        pixel_batch_size: Compile-time pixels per batch and CUDA block size.
        backward_buffers: Optional writable contiguous (H, W) tensors on the
            input device for float32 final transmittance and int32 last
            contributor position, respectively.

    Returns:
        Black-background RGB tensor with shape (3, H, W) on the input device,
        with dtype float32 and no PyTorch autograd connection.

    Raises:
        TypeError: If attribute dtypes or batch-size types are unsupported.
        ValueError: If devices, tensor shapes, image dimensions, or batch
            sizes are incompatible, or enabled autograd requires gradients.

    Note:
        All inputs must share a device. Attribute rows must be duplicated
        per Gaussian–tile overlap and ordered front to back within each tile.
        Range values and attribute contents are assumed valid. CUDA launches
        use PyTorch's current stream without a device-wide synchronization.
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
            "use torch.no_grad() for forward rendering"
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

    if backward_buffers is None:
        final_transmittance = canvas.new_empty((0, 0))
        last_contributor = canvas.new_empty((0, 0), dtype=torch.int32)
    else:
        final_transmittance, last_contributor = backward_buffers
        for buffer, dtype in (
            (final_transmittance, torch.float32),
            (last_contributor, torch.int32),
        ):
            if (
                buffer.shape != (image_height, image_width)
                or buffer.device != canvas.device
                or buffer.dtype != dtype
                or not buffer.is_contiguous()
            ):
                raise ValueError("Invalid Warp rasterizer backward buffer")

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
            wp.from_torch(final_transmittance, requires_grad=False),
            wp.from_torch(last_contributor, requires_grad=False),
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
