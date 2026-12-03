from functools import lru_cache

import torch
import warp as wp

from gaussian_splatting.config import RendererConfig
from gaussian_splatting.utils.warp_stream import warp_stream_for_tensor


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


@wp.func_native(
    """
    #if defined(__CUDA_ARCH__)
        return __syncthreads_or(active);
    #else
        return true;
    #endif
    """
)
def _tile_has_active_pixels(active: bool) -> bool:
    """Vote across CUDA lanes; keep the existing traversal on CPU."""
    ...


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
        attributes: wp.array2d[wp.float32], indices: wp.tile[wp.int32], column: int
    ):
        """Load one attribute column and broadcast it across a pixel batch.

        Args:
            attributes: Float32 array with one row per Gaussian.
            indices: Gaussian rows for the current batch.
            column: Attribute component index within [0, K).

        Returns:
            An owning float32 tile with shape (pixel_batch_size,
            gaussian_chunk_size). Each row repeats the same Gaussian attributes.
            Source rows past the array bounds load as zero.

        Note:
            Every thread in the block must participate in this cooperative call.
            The caller must ignore rows beyond the current tile's Gaussian range.
        """
        values = wp.tile_load_indexed(
            attributes,
            indices=indices,
            shape=(gaussian_chunk_size, 1),
            offset=(0, column),
            axis=0,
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
        overlap_ids: wp.array[wp.int32],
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
            final_transmittance: Writable float32 array with shape (H, W) for
                remaining transmittance, or shape (0, 0) to skip both buffers.
            last_contributor: Writable int32 array with the same shape as
                final_transmittance. Stores the 1-based position in the tile
                range of the last blended Gaussian, with 0 for no contribution.
            image_width: Output width W in pixels.
            image_height: Output height H in pixels.
            tile_size: Width and height of a square image tile in pixels.
            num_tile_col: Number of image tile columns, including edge tiles.
            tile_ranges: Int64 array with shape (T, 2), containing half-open
                [start, end) ranges into overlap_ids.
            overlap_ids: Int32 mapping from sorted overlaps to Gaussian rows.
            sorted_means_px: Float32 projected centers with shape (N, 2).
            sorted_conics: Float32 inverse covariance coefficients (A, B, C)
                with shape (N, 3).
            sorted_colors: Float32 RGB colors with shape (N, 3).
            sorted_opacities: Float32 activated opacities with shape (N, 1).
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
                indices = wp.tile_load(
                    overlap_ids, shape=(gaussian_chunk_size,), offset=(batch_start,)
                )
                # Rows are pixels; columns are Gaussians in depth order.
                mean_x_pairs = load_gaussian_attribute_pairs_wp(
                    sorted_means_px, indices, 0
                )
                mean_y_pairs = load_gaussian_attribute_pairs_wp(
                    sorted_means_px, indices, 1
                )
                a_pairs = load_gaussian_attribute_pairs_wp(sorted_conics, indices, 0)
                b_pairs = load_gaussian_attribute_pairs_wp(sorted_conics, indices, 1)
                c_pairs = load_gaussian_attribute_pairs_wp(sorted_conics, indices, 2)
                opacity_pairs = load_gaussian_attribute_pairs_wp(
                    sorted_opacities, indices, 0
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
                colors = wp.tile_load_indexed(
                    sorted_colors,
                    indices=indices,
                    shape=(gaussian_chunk_size, 3),
                    axis=0,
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
                # All lanes reach the vote before any later cooperative loads.
                if batch_start < end and not _tile_has_active_pixels(active):
                    break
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
    overlap_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Rasterize tile-sorted PyTorch tensors with the forward-only Warp kernel.

    Args:
        image_width: Positive output image width W in pixels.
        image_height: Positive output image height H in pixels.
        tile_size: Positive width and height of each square image tile.
        tile_ranges: Int64 tensor with shape (T, 2) containing half-open
            [start, end) overlap ranges for all image tiles.
        sorted_means_px: Float32 projected centers with shape (N, 2).
        sorted_conics: Float32 packed inverse covariances (A, B, C) with
            shape (N, 3).
        sorted_colors: Float32 RGB colors with shape (N, 3).
        sorted_opacities: Float32 activated opacities with shape (N, 1).
        minimum_alpha: Smallest alpha accepted for blending.
        maximum_alpha: Upper bound on per-Gaussian alpha.
        minimum_transmittance: Pixel traversal stops before a contribution
            would reduce transmittance below this threshold.
        gaussian_chunk_size: Compile-time number of Gaussians per batch.
        pixel_batch_size: Compile-time pixels per batch and CUDA block size.
        overlap_ids: Optional int32 mapping from sorted overlaps to Gaussian
            attribute rows. Defaults to an identity mapping.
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
    if overlap_ids is None:
        overlap_ids = torch.arange(
            count, device=sorted_means_px.device, dtype=torch.int32
        )
    if (
        overlap_ids.ndim != 1
        or overlap_ids.dtype != torch.int32
        or overlap_ids.device != sorted_means_px.device
    ):
        raise ValueError(
            "overlap_ids must be a 1D int32 tensor on the attribute device"
        )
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
        for t in (tile_ranges, overlap_ids, *attributes)
    ]
    stream = warp_stream_for_tensor(canvas)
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


@wp.kernel(enable_backward=False)
def rasterizer_backward_wp(
    grad_canvas: wp.array3d[wp.float32],
    tile_ranges: wp.array2d[wp.int64],
    overlap_ids: wp.array[wp.int32],
    means: wp.array2d[wp.float32],
    conics: wp.array2d[wp.float32],
    colors: wp.array2d[wp.float32],
    opacities: wp.array2d[wp.float32],
    final_transmittance: wp.array2d[wp.float32],
    last_contributor: wp.array2d[wp.int32],
    tile_size: int,
    tile_cols: int,
    tile_major: bool,
    minimum_alpha: float,
    maximum_alpha: float,
    grad_means: wp.array2d[wp.float32],
    grad_conics: wp.array2d[wp.float32],
    grad_colors: wp.array2d[wp.float32],
    grad_opacities: wp.array2d[wp.float32],
):
    """Traverse each pixel's contributing Gaussians in reverse.

    Args:
        grad_canvas: Float32 upstream RGB gradient with shape (3, H, W).
        tile_ranges: Int64 array with shape (T, 2) of half-open sorted overlap
            ranges for the T image tiles.
        overlap_ids: Int32 mapping from sorted overlaps to Gaussian rows.
        means: Float32 projected centers with shape (N, 2) for N Gaussians.
        conics: Float32 packed inverse covariance coefficients (A, B, C) with
            shape (N, 3).
        colors: Float32 RGB colors with shape (N, 3).
        opacities: Float32 activated opacities with shape (N, 1).
        final_transmittance: Float32 remaining transmittance from the forward
            pass, with shape (H, W).
        last_contributor: Int32 array with shape (H, W) of 1-based positions
            within each pixel's tile range, with 0 for no contribution.
        tile_size: Width and height of each square image tile in pixels.
        tile_cols: Number of tile columns, including any partial edge tile.
        tile_major: Interpret launch coordinates as (tile ID, pixel in tile)
            on CUDA. On CPU, launch coordinates are (image row, image column).
        minimum_alpha: Smallest alpha accepted during the forward pass.
        maximum_alpha: Upper bound applied to alpha during the forward pass.
        grad_means: Zero-initialized float32 output shaped like means.
        grad_conics: Zero-initialized float32 output shaped like conics.
        grad_colors: Zero-initialized float32 output shaped like colors.
        grad_opacities: Zero-initialized float32 output shaped like opacities.

    Note:
        Each thread handles one pixel. CUDA groups pixels from the same tile
        together so nearby threads traverse the same Gaussian list. Threads
        atomically accumulate into the gradient buffers by Gaussian row.
    """
    row, column = wp.tid()
    if tile_major:
        tile = row
        y = (tile // tile_cols) * tile_size + column // tile_size
        x = (tile % tile_cols) * tile_size + column % tile_size
        if y >= grad_canvas.shape[1] or x >= grad_canvas.shape[2]:
            return
    else:
        y = row
        x = column
        tile = (y // tile_size) * tile_cols + x // tile_size
    count = last_contributor[y, x]
    if count == 0:
        return
    start = int(tile_ranges[tile, 0])
    end = start + count
    pixel = wp.vec2(float(x), float(y))
    grad_rgb = wp.vec3(grad_canvas[0, y, x], grad_canvas[1, y, x], grad_canvas[2, y, x])
    transmittance = final_transmittance[y, x]

    # With a zero cutoff, a fully opaque splat or underflow can make the
    # saved transmittance zero. Replay up to that row to recover its incoming T.
    zero_row = int(-1)
    before_zero = float(1.0)
    if transmittance == 0.0:
        for row in range(start, end):
            gaussian_id = overlap_ids[row]
            evaluation = gaussian_power_alpha_wp(
                pixel,
                means[gaussian_id, 0],
                means[gaussian_id, 1],
                conics[gaussian_id, 0],
                conics[gaussian_id, 1],
                conics[gaussian_id, 2],
                opacities[gaussian_id, 0],
                maximum_alpha,
            )
            if evaluation[0] <= 0.0 and evaluation[1] >= minimum_alpha:
                next_transmittance = before_zero * (1.0 - evaluation[1])
                if next_transmittance == 0.0:
                    zero_row = row
                    break
                before_zero = next_transmittance

    behind = wp.vec3(0.0)
    for row in range(end - 1, start - 1, -1):
        gaussian_id = overlap_ids[row]
        mean = wp.vec2(means[gaussian_id, 0], means[gaussian_id, 1])
        conic = wp.vec3(
            conics[gaussian_id, 0], conics[gaussian_id, 1], conics[gaussian_id, 2]
        )
        power, weight = gaussian_falloff_2d_wp(pixel, mean, conic)
        raw_alpha = opacities[gaussian_id, 0] * weight
        alpha = wp.min(maximum_alpha, raw_alpha)
        if power <= 0.0 and alpha >= minimum_alpha:
            remaining = 1.0 - alpha
            if row == zero_row:
                transmittance = before_zero
            elif row < zero_row or zero_row == -1:
                transmittance = transmittance / remaining

            rgb = wp.vec3(
                colors[gaussian_id, 0], colors[gaussian_id, 1], colors[gaussian_id, 2]
            )
            color_scale = transmittance * alpha
            for channel in range(3):
                wp.atomic_add(
                    grad_colors, gaussian_id, channel, color_scale * grad_rgb[channel]
                )

            # Match torch.clamp_max: saturated alpha has zero derivative above
            # the cap, and passes the incoming derivative at equality.
            if raw_alpha <= maximum_alpha:
                grad_alpha = transmittance * wp.dot(grad_rgb, rgb - behind)
                wp.atomic_add(grad_opacities, gaussian_id, 0, grad_alpha * weight)
                grad_power = grad_alpha * raw_alpha
                delta = pixel - mean
                dx = delta[0]
                dy = delta[1]
                wp.atomic_add(
                    grad_means,
                    gaussian_id,
                    0,
                    grad_power * (conic[0] * dx + conic[1] * dy),
                )
                wp.atomic_add(
                    grad_means,
                    gaussian_id,
                    1,
                    grad_power * (conic[1] * dx + conic[2] * dy),
                )
                wp.atomic_add(grad_conics, gaussian_id, 0, -0.5 * grad_power * dx * dx)
                wp.atomic_add(grad_conics, gaussian_id, 1, -grad_power * dx * dy)
                wp.atomic_add(grad_conics, gaussian_id, 2, -0.5 * grad_power * dy * dy)

            behind = alpha * rgb + remaining * behind


# One CUDA warp per backward block, with one pixel per lane.
_BACKWARD_GROUP_SIZE = wp.constant(32)
_PixelGradients = wp.types.vector(length=9, dtype=wp.float32)


@wp.kernel(enable_backward=False)
def _rasterizer_backward_tiled_wp(
    grad_canvas: wp.array3d[wp.float32],
    tile_ranges: wp.array2d[wp.int64],
    overlap_ids: wp.array[wp.int32],
    means: wp.array2d[wp.float32],
    conics: wp.array2d[wp.float32],
    colors: wp.array2d[wp.float32],
    opacities: wp.array2d[wp.float32],
    final_transmittance: wp.array2d[wp.float32],
    last_contributor: wp.array2d[wp.int32],
    tile_size: int,
    tile_cols: int,
    minimum_alpha: float,
    maximum_alpha: float,
    grad_means: wp.array2d[wp.float32],
    grad_conics: wp.array2d[wp.float32],
    grad_colors: wp.array2d[wp.float32],
    grad_opacities: wp.array2d[wp.float32],
):
    """Accumulate rasterizer gradients cooperatively on CUDA.

    Each block handles a group of up to 32 pixels from one image tile.
    The lanes use `wp.tile_max` to find the group's last contributing
    overlap, then traverse the same Gaussian list in reverse. Lanes
    outside the image or beyond their own last contribution supply zero
    and participate in every reduction. For each Gaussian, `wp.tile_sum`
    combines the pixel gradients and lane zero atomically adds the sums
    to the output buffers.
    """
    tile, group, lane = wp.tid()
    pixel_index = group * _BACKWARD_GROUP_SIZE + lane
    y = (tile // tile_cols) * tile_size + pixel_index // tile_size
    x = (tile % tile_cols) * tile_size + pixel_index % tile_size
    count = int(0)
    grad_rgb = wp.vec3(0.0)
    transmittance = float(1.0)
    if (
        pixel_index < tile_size * tile_size
        and y < grad_canvas.shape[1]
        and x < grad_canvas.shape[2]
    ):
        count = last_contributor[y, x]
        grad_rgb = wp.vec3(
            grad_canvas[0, y, x], grad_canvas[1, y, x], grad_canvas[2, y, x]
        )
        transmittance = final_transmittance[y, x]
    start = int(tile_ranges[tile, 0])
    end = start + count
    tile_end = start + wp.tile_max(wp.tile(count))[0]
    pixel = wp.vec2(float(x), float(y))

    # With a zero cutoff, a fully opaque splat or underflow can make the
    # saved transmittance zero. Replay up to that row to recover its incoming T.
    zero_row = int(-1)
    before_zero = float(1.0)
    if transmittance == 0.0:
        for row in range(start, end):
            gaussian_id = overlap_ids[row]
            evaluation = gaussian_power_alpha_wp(
                pixel,
                means[gaussian_id, 0],
                means[gaussian_id, 1],
                conics[gaussian_id, 0],
                conics[gaussian_id, 1],
                conics[gaussian_id, 2],
                opacities[gaussian_id, 0],
                maximum_alpha,
            )
            if evaluation[0] <= 0.0 and evaluation[1] >= minimum_alpha:
                next_transmittance = before_zero * (1.0 - evaluation[1])
                if next_transmittance == 0.0:
                    zero_row = row
                    break
                before_zero = next_transmittance

    behind = wp.vec3(0.0)
    for row in range(tile_end - 1, start - 1, -1):
        contributions = _PixelGradients()
        gaussian_id = overlap_ids[row]
        mean = wp.vec2(means[gaussian_id, 0], means[gaussian_id, 1])
        conic = wp.vec3(
            conics[gaussian_id, 0], conics[gaussian_id, 1], conics[gaussian_id, 2]
        )
        power, weight = gaussian_falloff_2d_wp(pixel, mean, conic)
        raw_alpha = opacities[gaussian_id, 0] * weight
        alpha = wp.min(maximum_alpha, raw_alpha)
        if row < end and power <= 0.0 and alpha >= minimum_alpha:
            remaining = 1.0 - alpha
            if row == zero_row:
                transmittance = before_zero
            elif row < zero_row or zero_row == -1:
                transmittance = transmittance / remaining

            rgb = wp.vec3(
                colors[gaussian_id, 0], colors[gaussian_id, 1], colors[gaussian_id, 2]
            )
            color_scale = transmittance * alpha
            for channel in range(3):
                contributions[channel] = color_scale * grad_rgb[channel]

            if raw_alpha <= maximum_alpha:
                grad_alpha = transmittance * wp.dot(grad_rgb, rgb - behind)
                grad_power = grad_alpha * raw_alpha
                delta = pixel - mean
                dx = delta[0]
                dy = delta[1]
                contributions[3] = grad_alpha * weight
                contributions[4] = grad_power * (conic[0] * dx + conic[1] * dy)
                contributions[5] = grad_power * (conic[1] * dx + conic[2] * dy)
                contributions[6] = -0.5 * grad_power * dx * dx
                contributions[7] = -grad_power * dx * dy
                contributions[8] = -0.5 * grad_power * dy * dy

            behind = alpha * rgb + remaining * behind

        reduced = wp.tile_sum(wp.tile(contributions, preserve_type=True))[0]
        if lane == 0:
            for channel in range(3):
                if reduced[channel] != 0.0:
                    wp.atomic_add(grad_colors, gaussian_id, channel, reduced[channel])
                if reduced[6 + channel] != 0.0:
                    wp.atomic_add(
                        grad_conics, gaussian_id, channel, reduced[6 + channel]
                    )
            for axis in range(2):
                if reduced[4 + axis] != 0.0:
                    wp.atomic_add(grad_means, gaussian_id, axis, reduced[4 + axis])
            if reduced[3] != 0.0:
                wp.atomic_add(grad_opacities, gaussian_id, 0, reduced[3])


def rasterize_warp_backward(
    grad_canvas: torch.Tensor,
    tile_ranges: torch.Tensor,
    means: torch.Tensor,
    conics: torch.Tensor,
    colors: torch.Tensor,
    opacities: torch.Tensor,
    final_transmittance: torch.Tensor,
    last_contributor: torch.Tensor,
    tile_size: int,
    minimum_alpha: float,
    maximum_alpha: float,
    overlap_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Launch the Warp kernel for first-order rasterization gradients.

    Args:
        grad_canvas: Float32 upstream RGB gradient with shape (3, H, W).
        tile_ranges: Int64 tensor with shape (T, 2) of half-open sorted overlap
            ranges for the T image tiles.
        overlap_ids: Optional int32 mapping from sorted overlaps to Gaussian
            attribute rows. Defaults to an identity mapping.
        means: Float32 projected centers with shape (N, 2) for N Gaussians.
        conics: Float32 packed inverse covariance coefficients (A, B, C) with
            shape (N, 3).
        colors: Float32 RGB colors with shape (N, 3).
        opacities: Float32 activated opacities with shape (N, 1).
        final_transmittance: Float32 remaining transmittance from the forward
            pass, with shape (H, W).
        last_contributor: Int32 tensor with shape (H, W) of 1-based positions
            within each pixel's tile range, with 0 for no contribution.
        tile_size: Width and height of each square image tile in pixels.
        minimum_alpha: Smallest alpha accepted during the forward pass.
        maximum_alpha: Upper bound applied to alpha during the forward pass.

    Returns:
        A tuple of float32 gradients for means, conics, colors, and opacities,
        in that order. Each gradient has the shape and device of its input.

    Note:
        All inputs must share a device and correspond to the same forward
        pass. CUDA launches use PyTorch's current stream.
    """
    grad_means = means.new_zeros(means.shape)
    grad_conics = conics.new_zeros(conics.shape)
    grad_colors = colors.new_zeros(colors.shape)
    grad_opacities = opacities.new_zeros(opacities.shape)
    gradients = grad_means, grad_conics, grad_colors, grad_opacities
    height, width = final_transmittance.shape
    tile_cols = (width + tile_size - 1) // tile_size
    if overlap_ids is None:
        overlap_ids = torch.arange(
            means.shape[0], device=means.device, dtype=torch.int32
        )
    tensors = (
        grad_canvas,
        tile_ranges,
        overlap_ids,
        means,
        conics,
        colors,
        opacities,
        final_transmittance,
        last_contributor,
    )
    inputs = [wp.from_torch(t.contiguous(), requires_grad=False) for t in tensors]
    outputs = [wp.from_torch(t, requires_grad=False) for t in gradients]
    stream = warp_stream_for_tensor(means)
    device = wp.device_from_torch(means.device)
    if means.is_cuda:
        tile_rows = (height + tile_size - 1) // tile_size
        groups = (tile_size**2 + _BACKWARD_GROUP_SIZE - 1) // _BACKWARD_GROUP_SIZE
        wp.launch_tiled(
            _rasterizer_backward_tiled_wp,
            dim=(tile_rows * tile_cols, groups),
            inputs=[*inputs, tile_size, tile_cols, minimum_alpha, maximum_alpha],
            outputs=outputs,
            block_dim=_BACKWARD_GROUP_SIZE,
            device=device,
            stream=stream,
        )
    else:
        wp.launch(
            rasterizer_backward_wp,
            dim=(height, width),
            inputs=[*inputs, tile_size, tile_cols, False, minimum_alpha, maximum_alpha],
            outputs=outputs,
            device=device,
            stream=stream,
        )
    return gradients
