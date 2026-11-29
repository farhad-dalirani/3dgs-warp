from dataclasses import dataclass

import torch
import warp as wp

from gaussian_splatting.renderer.footprints import (
    splat_bounding_boxes,
    three_sigma_splat_radii_2d,
)
from gaussian_splatting.utils.tiles import tile_grid_size
from gaussian_splatting.utils.warp_stream import warp_stream_for_tensor


@dataclass(frozen=True)
class TileCoverage:
    """Flat device tensors for ragged Gaussian–tile overlaps.

    coordinates: (M, 2) row-major (x, y) tile coordinates.
    splat_indices: (M,) local Gaussian row associated with each overlap.
    counts: (N,) number of overlaps per Gaussian, including zero for off-screen.
    """

    coordinates: torch.Tensor
    splat_indices: torch.Tensor
    counts: torch.Tensor


def splat_tile_coordinates(
    bounding_boxes: torch.Tensor,
    image_width: int,
    image_height: int,
    tile_size: int = 16,
    *,
    valid_splats: torch.Tensor | None = None,
) -> TileCoverage:
    """Find the image tiles overlapped by each splat bounding box.

    Bounding boxes are clipped to the image's tile grid. Tiles are enumerated
    in row-major order, with coordinates stored as (tile_x, tile_y). A
    splat whose bounding box is completely outside the image contributes an
    zero overlap count. All output tensors stay on the input device; no
    Python lists or device-to-host copies are used.

    Args:
        bounding_boxes: Pixel-space bounding-box corners with shape
            (N, 4, 2).
        image_width: Image width in pixels.
        image_height: Image height in pixels.
        tile_size: Width and height of each square tile in pixels.
        valid_splats: Optional boolean mask of shape (N,). False rows have
            zero tile overlaps and retain their original row indices.

    Returns:
        Flat TileCoverage tensors on the same device as bounding_boxes.
        Overlaps are grouped by Gaussian, then ordered by tile row and column.

    Raises:
        TypeError: If an image dimension or tile_size is not an integer.
        ValueError: If bounding_boxes has an invalid shape, or an image
            dimension or tile_size is not positive.
    """
    if bounding_boxes.ndim != 3 or bounding_boxes.shape[1:] != (4, 2):
        raise ValueError(
            "Expected bounding_boxes shape (N, 4, 2), received "
            f"{tuple(bounding_boxes.shape)}"
        )

    tile_count_x, tile_count_y = tile_grid_size(image_width, image_height, tile_size)
    tile_min = torch.floor(bounding_boxes.amin(dim=1) / tile_size).to(torch.int64)
    tile_max = torch.floor(bounding_boxes.amax(dim=1) / tile_size).to(torch.int64)

    minimum_bounds = tile_min.clamp_min(0)
    maximum_bounds = torch.stack(
        (
            tile_max[:, 0].clamp_max(tile_count_x - 1),
            tile_max[:, 1].clamp_max(tile_count_y - 1),
        ),
        dim=1,
    )
    extents = (maximum_bounds - minimum_bounds + 1).clamp_min(0)
    counts = extents[:, 0] * extents[:, 1]
    if valid_splats is not None:
        if (
            valid_splats.shape != counts.shape
            or valid_splats.dtype != torch.bool
            or valid_splats.device != counts.device
        ):
            raise ValueError("valid_splats must be a boolean mask on the same device")
        counts.masked_fill_(~valid_splats, 0)

    splat_ids = torch.repeat_interleave(
        torch.arange(counts.shape[0], device=bounding_boxes.device), counts
    )
    overlap_count = splat_ids.shape[0]
    starts = counts.cumsum(dim=0) - counts
    local_indices = (
        torch.arange(overlap_count, device=bounding_boxes.device) - starts[splat_ids]
    )
    widths = extents[splat_ids, 0]
    # Empty splats have no repeated IDs, so widths contains no zero divisors.
    tile_x = minimum_bounds[splat_ids, 0] + local_indices % widths
    tile_y = minimum_bounds[splat_ids, 1] + local_indices // widths
    coordinates = torch.stack((tile_x, tile_y), dim=1)
    return TileCoverage(coordinates, splat_ids, counts)


def prepare_splat_tile_coverage(
    means_px: torch.Tensor,
    largest_eigenvalues: torch.Tensor,
    image_width: int,
    image_height: int,
    tile_size: int = 16,
    *,
    valid_splats: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, TileCoverage]:
    """Prepare the screen-space footprint and tile coverage of each splat.

    Args:
        means_px: Pixel-space Gaussian centers with shape (N, 2).
        largest_eigenvalues: Largest eigenvalue of each projected covariance,
            with shape (N,). Each value is the variance along the splat's
            major axis.
        image_width: Image width in pixels.
        image_height: Image height in pixels.
        tile_size: Width and height of each square tile in pixels.
        valid_splats: Optional boolean mask of shape (N,). False rows have
            zero tile overlaps and retain their original row indices.

    Returns:
        A tuple containing the integer-valued three-sigma radii with shape
        (N,), bounding-box corners with shape (N, 4, 2), and a
        TileCoverage containing flat coordinates, splat indices, and counts.

    Raises:
        TypeError: If an image dimension or tile_size is not an integer.
        ValueError: If an input has an invalid shape or incompatible batch
            size, tensor device, or tensor dtype; or if an image dimension or
            tile_size is not positive.
    """
    three_sigma_radii = three_sigma_splat_radii_2d(largest_eigenvalues)
    bounding_boxes = splat_bounding_boxes(means_px, three_sigma_radii)
    covered_tiles = splat_tile_coordinates(
        bounding_boxes=bounding_boxes,
        image_width=image_width,
        image_height=image_height,
        tile_size=tile_size,
        valid_splats=valid_splats,
    )
    return three_sigma_radii, bounding_boxes, covered_tiles


@wp.func
def _tile_conic_distance(a: float, b: float, c: float, x: float, y: float) -> float:
    """Evaluate the squared Mahalanobis distance in pixel space.

    Args:
        a: Horizontal diagonal entry of the inverse covariance.
        b: Off-diagonal entry of the symmetric inverse covariance.
        c: Vertical diagonal entry of the inverse covariance.
        x: Horizontal offset from the projected Gaussian center in pixels.
        y: Vertical offset from the projected Gaussian center in pixels.

    Returns:
        The quadratic form a*x² + 2*b*x*y + c*y². The Gaussian falloff is
        exp(-0.5 * distance).
    """
    return a * x * x + 2.0 * b * x * y + c * y * y


@wp.func
def _tile_reaches_alpha_cutoff(
    mean: wp.vec2,
    conic: wp.vec3,
    opacity: float,
    tile_x: int,
    tile_y: int,
    width: int,
    height: int,
    tile_size: int,
    cutoff: float,
) -> bool:
    """Decide whether a Gaussian could reach the alpha cutoff in a tile.

    For positive-definite conics, the peak is at the Gaussian center if it
    lies in the tile. Otherwise, the minimum quadratic distance occurs
    along an edge of the rectangle enclosing the tile's pixel centers.
    A float32 roundoff margin makes the estimated peak conservative.

    Args:
        mean: Projected Gaussian center in (x, y) pixel coordinates.
        conic: Packed inverse covariance entries (a, b, c).
        opacity: Activated Gaussian opacity.
        tile_x: Tile column in the image grid.
        tile_y: Tile row in the image grid.
        width: Image width in pixels.
        height: Image height in pixels.
        tile_size: Tile edge length in pixels.
        cutoff: Alpha threshold with the caller's safety margin applied.

    Returns:
        True if the overlap should be kept for per-pixel evaluation.
    """
    if opacity < cutoff:
        return False

    x = tile_x * tile_size
    y = tile_y * tile_size
    lo_x = float(x) - mean[0]
    hi_x = float(wp.min(x + tile_size - 1, width - 1)) - mean[0]
    lo_y = float(y) - mean[1]
    hi_y = float(wp.min(y + tile_size - 1, height - 1)) - mean[1]
    if lo_x <= 0.0 and hi_x >= 0.0 and lo_y <= 0.0 and hi_y >= 0.0:
        return True

    a, b, c = conic[0], conic[1], conic[2]
    if a <= 0.0 or c <= 0.0 or a * c <= b * b:
        return True

    left = _tile_conic_distance(a, b, c, lo_x, wp.clamp(-b * lo_x / c, lo_y, hi_y))
    right = _tile_conic_distance(a, b, c, hi_x, wp.clamp(-b * hi_x / c, lo_y, hi_y))
    top = _tile_conic_distance(a, b, c, wp.clamp(-b * lo_y / a, lo_x, hi_x), lo_y)
    bottom = _tile_conic_distance(a, b, c, wp.clamp(-b * hi_y / a, lo_x, hi_x), hi_y)
    distance = wp.min(wp.min(left, right), wp.min(top, bottom))
    max_x = wp.max(wp.abs(lo_x), wp.abs(hi_x))
    max_y = wp.max(wp.abs(lo_y), wp.abs(hi_y))
    # Account for cancellation in the float32 conic evaluation near the cutoff.
    roundoff = 1.0e-4 * _tile_conic_distance(a, wp.abs(b), c, max_x, max_y)
    if wp.isfinite(distance) and wp.isfinite(roundoff):
        peak = opacity * wp.exp(-0.5 * wp.max(0.0, distance - roundoff))
        return not (peak < cutoff)
    return True


@wp.kernel(enable_backward=False)
def _tile_passes_alpha_cutoff_wp(
    means: wp.array(dtype=wp.vec2),
    conics: wp.array(dtype=wp.vec3),
    opacities: wp.array(dtype=wp.float32),
    tiles: wp.array(dtype=wp.int64),
    projected_rows: wp.array(dtype=wp.int64),
    width: int,
    height: int,
    tile_size: int,
    tile_cols: int,
    cutoff: float,
    keep: wp.array(dtype=wp.bool),
):
    """Mark overlaps whose peak alpha can reach the rasterizer cutoff.

    Each thread checks one overlap. For a positive-definite conic, the
    strongest point is the Gaussian center if it lies inside the tile.
    Otherwise, each edge has a one-dimensional quadratic whose minimum is
    clamped to the edge segment. The smallest distance across the four edges
    gives an upper bound on alpha at the tile's discrete pixel centers.
    A roundoff margin makes the distance estimate smaller before evaluating
    the falloff.

    Args:
        means: Float32 (x, y) pixel centers, one vec2 per Gaussian.
        conics: Float32 inverse covariances packed as (a, b, c), one vec3
            per Gaussian.
        opacities: Activated float32 opacity per Gaussian.
        tiles: Int64 row-major tile ID per candidate overlap.
        projected_rows: Int64 Gaussian row per candidate overlap.
        width: Image width in pixels.
        height: Image height in pixels.
        tile_size: Square tile edge in pixels.
        tile_cols: Number of tile columns, including the partial edge column.
        cutoff: Alpha threshold reduced by the caller's safety margin.
        keep: Writable boolean array with one entry per overlap. False marks
            an overlap that can be discarded before sorting.
    """
    index = wp.tid()
    row = projected_rows[index]
    tile = int(tiles[index])
    keep[index] = _tile_reaches_alpha_cutoff(
        means[row],
        conics[row],
        opacities[row],
        tile % tile_cols,
        tile // tile_cols,
        width,
        height,
        tile_size,
        cutoff,
    )


def alpha_relevant_tile_overlaps_cuda(
    means: torch.Tensor,
    conics: torch.Tensor,
    opacities: torch.Tensor,
    tile_ids: torch.Tensor,
    projected_rows: torch.Tensor,
    image_width: int,
    image_height: int,
    tile_size: int,
    minimum_alpha: float,
) -> torch.Tensor:
    """Return a CUDA boolean mask for overlaps that can contribute to a pixel.

    Launch one thread per candidate overlap on the current PyTorch CUDA
    stream. The test uses the actual pixel bounds of partial edge tiles and
    lowers the cutoff slightly to allow for float32 rounding.

    Args:
        means: Float32 projected centers with shape (N, 2), in (x, y) order.
        conics: Float32 packed inverse covariances with shape (N, 3), in
            (a, b, c) order.
        opacities: Activated float32 opacities with shape (N,) or (N, 1).
        tile_ids: Int64 row-major tile IDs with shape (M,).
        projected_rows: Int64 Gaussian row indices with shape (M,), aligned
            with tile_ids.
        image_width: Image width in pixels.
        image_height: Image height in pixels.
        tile_size: Square tile edge in pixels.
        minimum_alpha: Alpha cutoff used by the rasterizer.

    Returns:
        Boolean CUDA tensor of shape (M,). True keeps the overlap for
        sorting and per-pixel evaluation.

    Note:
        Input tensors must be on the same CUDA device. The mask is used
        for tile binning and carries no gradients.
    """
    keep = torch.empty_like(tile_ids, dtype=torch.bool)
    if tile_ids.numel() == 0:
        return keep
    tile_cols, _ = tile_grid_size(image_width, image_height, tile_size)
    wp.init()
    wp.launch(
        _tile_passes_alpha_cutoff_wp,
        dim=tile_ids.numel(),
        inputs=[
            wp.from_torch(means, dtype=wp.vec2, requires_grad=False),
            wp.from_torch(conics, dtype=wp.vec3, requires_grad=False),
            wp.from_torch(opacities.reshape(-1), requires_grad=False),
            wp.from_torch(tile_ids, requires_grad=False),
            wp.from_torch(projected_rows, requires_grad=False),
            image_width,
            image_height,
            tile_size,
            tile_cols,
            minimum_alpha * 0.999,
        ],
        outputs=[wp.from_torch(keep, requires_grad=False)],
        device=wp.device_from_torch(means.device),
        stream=warp_stream_for_tensor(means),
        record_tape=False,
    )
    return keep


@wp.kernel(enable_backward=False)
def _count_tile_overlaps_wp(
    means: wp.array2d[wp.float32],
    radii: wp.array[wp.float32],
    valid: wp.array[wp.bool],
    cols: int,
    rows: int,
    tile_size: int,
    rectangles: wp.array2d[wp.int32],
    counts: wp.array[wp.int64],
):
    """Count tile overlaps for one projected Gaussian per thread.

    Args:
        means: Float32 pixel centers with shape (N, 2).
        radii: Float32 three-sigma radii in pixels with shape (N,).
        valid: Boolean covariance validity mask with shape (N,).
        cols: Number of tile columns in the image grid.
        rows: Number of tile rows in the image grid.
        tile_size: Square tile edge in pixels.
        rectangles: Writable int32 tensor of shape (N, 4) storing inclusive
            (left, top, right, bottom) tile bounds. Only rows with overlaps
            are written.
        counts: Writable int64 tensor of shape (N,). Invalid and fully
            off-screen Gaussians receive a zero count.
    """
    index = wp.tid()
    counts[index] = wp.int64(0)
    if not valid[index]:
        return
    x = means[index, 0]
    y = means[index, 1]
    radius = radii[index]
    size = float(tile_size)
    left = int(wp.clamp(wp.floor((x - radius) / size), 0.0, float(cols)))
    right = int(wp.clamp(wp.floor((x + radius) / size), -1.0, float(cols - 1)))
    top = int(wp.clamp(wp.floor((y - radius) / size), 0.0, float(rows)))
    bottom = int(wp.clamp(wp.floor((y + radius) / size), -1.0, float(rows - 1)))
    if left <= right and top <= bottom:
        rectangles[index, 0] = left
        rectangles[index, 1] = top
        rectangles[index, 2] = right
        rectangles[index, 3] = bottom
        counts[index] = wp.int64(right - left + 1) * wp.int64(bottom - top + 1)


@wp.kernel(enable_backward=False)
def _write_tile_keys_wp(
    rectangles: wp.array2d[wp.int32],
    offsets: wp.array[wp.int64],
    counts: wp.array[wp.int64],
    depth_bits: wp.array[wp.int32],
    cols: int,
    keys: wp.array[wp.int64],
    projected_rows: wp.array[wp.int64],
):
    """Write packed keys and projected row IDs for each Gaussian's overlaps.

    Each thread writes its Gaussian's contiguous span in row-major tile
    order. The high 32 bits of each key encode the tile ID and the low
    32 bits encode the positive float32 camera depth.

    Args:
        rectangles: Inclusive int32 tile bounds with shape (N, 4).
        offsets: Inclusive prefix sum of overlap counts, int64 of shape (N,).
        counts: Per-Gaussian overlap counts, int64 of shape (N,).
        depth_bits: Camera depths reinterpreted as int32, with shape (N,).
        cols: Number of tile columns, used to linearize tile coordinates.
        keys: Writable int64 tensor of shape (M,) for packed tile/depth keys.
        projected_rows: Writable int64 tensor of shape (M,) for the projected
            Gaussian row corresponding to each key.
    """
    index = wp.tid()
    count = counts[index]
    if count == wp.int64(0):
        return
    offset = offsets[index] - count
    depth = wp.int64(depth_bits[index]) & wp.int64(0xFFFFFFFF)
    for y in range(rectangles[index, 1], rectangles[index, 3] + 1):
        for x in range(rectangles[index, 0], rectangles[index, 2] + 1):
            tile_id = wp.int64(y * cols + x)
            keys[offset] = (tile_id << wp.int64(32)) | depth
            projected_rows[offset] = wp.int64(index)
            offset += wp.int64(1)


def build_tile_keys_cuda(
    means: torch.Tensor,
    radii: torch.Tensor,
    depths: torch.Tensor,
    valid: torch.Tensor,
    tile_count_x: int,
    tile_count_y: int,
    tile_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Emit sort keys and projected row IDs for aligned CUDA inference tensors.

    Count overlaps, then use an inclusive prefix sum to place each Gaussian's
    output. The final offset is read on the host to allocate exact-size
    buffers. Both Warp kernels run on the current PyTorch CUDA stream.

    Args:
        means: Float32 pixel centers with shape (N, 2).
        radii: Float32 three-sigma radii in pixels with shape (N,).
        depths: Positive float32 camera-space depths with shape (N,).
        valid: Boolean covariance validity mask with shape (N,).
        tile_count_x: Number of tile columns in the image grid.
        tile_count_y: Number of tile rows in the image grid.
        tile_size: Square tile edge in pixels.

    Returns:
        A pair of int64 tensors of shape (M,) containing packed tile/depth
        keys and projected Gaussian row IDs. Entries follow the PyTorch
        coverage order: Gaussian row first, then row-major tile order.
        Invalid and fully off-screen Gaussians produce no entries.

    Note:
        The caller supplies aligned tensors on the same CUDA device and a
        tile grid whose linear IDs fit in 31 bits. This path is forward-only.
    """
    count = means.shape[0]
    if count == 0:
        empty = means.new_empty((0,), dtype=torch.int64)
        return empty, empty

    wp.init()
    device = wp.device_from_torch(means.device)
    stream = warp_stream_for_tensor(means)
    rectangles = means.new_empty((count, 4), dtype=torch.int32)
    counts = means.new_empty((count,), dtype=torch.int64)
    warp_rectangles = wp.from_torch(rectangles, requires_grad=False)
    warp_counts = wp.from_torch(counts, requires_grad=False)
    wp.launch(
        _count_tile_overlaps_wp,
        dim=count,
        inputs=[
            wp.from_torch(means, requires_grad=False),
            wp.from_torch(radii, requires_grad=False),
            wp.from_torch(valid, requires_grad=False),
            tile_count_x,
            tile_count_y,
            tile_size,
        ],
        outputs=[warp_rectangles, warp_counts],
        device=device,
        stream=stream,
    )

    offsets = counts.cumsum(0)
    # Read the final offset once to allocate the exact overlap buffer size.
    overlap_count = int(offsets[-1].item())
    keys = means.new_empty((overlap_count,), dtype=torch.int64)
    projected_rows = torch.empty_like(keys)
    if overlap_count:
        wp.launch(
            _write_tile_keys_wp,
            dim=count,
            inputs=[
                warp_rectangles,
                wp.from_torch(offsets),
                warp_counts,
                wp.from_torch(depths.view(torch.int32), requires_grad=False),
                tile_count_x,
            ],
            outputs=[wp.from_torch(keys), wp.from_torch(projected_rows)],
            device=device,
            stream=stream,
        )
    return keys, projected_rows


@wp.kernel(enable_backward=False)
def _mark_filtered_overlaps_wp(
    rectangles: wp.array2d[wp.int32],
    candidate_offsets: wp.array[wp.int64],
    candidate_counts: wp.array[wp.int64],
    means: wp.array(dtype=wp.vec2),
    conics: wp.array(dtype=wp.vec3),
    opacities: wp.array(dtype=wp.float32),
    width: int,
    height: int,
    tile_size: int,
    cutoff: float,
    keep: wp.array(dtype=wp.bool),
    survivor_counts: wp.array(dtype=wp.int64),
):
    """Record each cutoff decision once and count survivors per Gaussian.

    One thread visits its Gaussian's rectangular coverage in row-major
    tile order. Its mask span starts at candidate_offsets[row] minus
    candidate_counts[row].

    Args:
        rectangles: Inclusive (left, top, right, bottom) tile bounds.
        candidate_offsets: Inclusive prefix sum of unfiltered overlap counts.
        candidate_counts: Unfiltered overlap count for each projected row.
        means: One projected pixel center per row.
        conics: One packed inverse covariance per row.
        opacities: One activated opacity per row.
        width: Image width in pixels.
        height: Image height in pixels.
        tile_size: Tile edge length in pixels.
        cutoff: Alpha threshold with the caller's safety margin applied.
        keep: Writable boolean array with one entry per candidate overlap.
        survivor_counts: Writable int64 count of accepted overlaps per row.
    """
    row = wp.tid()
    candidate_count = candidate_counts[row]
    count = wp.int64(0)
    if candidate_count != wp.int64(0):
        position = candidate_offsets[row] - candidate_count
        mean = means[row]
        conic = conics[row]
        opacity = opacities[row]
        for y in range(rectangles[row, 1], rectangles[row, 3] + 1):
            for x in range(rectangles[row, 0], rectangles[row, 2] + 1):
                passed = _tile_reaches_alpha_cutoff(
                    mean, conic, opacity, x, y, width, height, tile_size, cutoff
                )
                keep[position] = passed
                count += wp.int64(passed)
                position += wp.int64(1)
    survivor_counts[row] = count


@wp.kernel(enable_backward=False)
def _emit_filtered_tile_keys_wp(
    rectangles: wp.array2d[wp.int32],
    candidate_offsets: wp.array[wp.int64],
    candidate_counts: wp.array[wp.int64],
    keep: wp.array(dtype=wp.bool),
    survivor_offsets: wp.array[wp.int64],
    survivor_counts: wp.array[wp.int64],
    depth_bits: wp.array[wp.int32],
    tile_cols: int,
    keys: wp.array[wp.int64],
    projected_rows: wp.array[wp.int64],
):
    """Write surviving tile keys and Gaussian rows in candidate order.

    The saved mask determines which entries are written. Each thread
    starts at survivor_offsets[row] minus survivor_counts[row], so the
    writes occupy exactly the span reserved by the counting pass.

    Args:
        rectangles: Inclusive (left, top, right, bottom) tile bounds.
        candidate_offsets: Inclusive prefix sum of unfiltered overlap counts.
        candidate_counts: Unfiltered overlap count for each projected row.
        keep: Saved cutoff decision for each candidate overlap.
        survivor_offsets: Inclusive prefix sum of accepted overlap counts.
        survivor_counts: Accepted overlap count for each projected row.
        depth_bits: Positive float32 camera depths reinterpreted as int32.
        tile_cols: Number of columns in the tile grid.
        keys: Writable int64 array with tile ID above the 32 depth bits.
        projected_rows: Writable int64 array of projected Gaussian row IDs.
    """
    row = wp.tid()
    count = survivor_counts[row]
    if count == wp.int64(0):
        return
    position = candidate_offsets[row] - candidate_counts[row]
    output = survivor_offsets[row] - count
    depth = wp.int64(depth_bits[row]) & wp.int64(0xFFFFFFFF)
    for y in range(rectangles[row, 1], rectangles[row, 3] + 1):
        for x in range(rectangles[row, 0], rectangles[row, 2] + 1):
            if keep[position]:
                tile_id = wp.int64(y * tile_cols + x)
                keys[output] = (tile_id << wp.int64(32)) | depth
                projected_rows[output] = wp.int64(row)
                output += wp.int64(1)
            position += wp.int64(1)


@torch.no_grad()
def build_filtered_tile_keys_cuda(
    means: torch.Tensor,
    radii: torch.Tensor,
    depths: torch.Tensor,
    valid: torch.Tensor,
    conics: torch.Tensor,
    opacities: torch.Tensor,
    width: int,
    height: int,
    tile_size: int,
    minimum_alpha: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Emit packed keys only for CUDA tile overlaps that pass the cutoff.

    Build rectangular bounds, then evaluate the cutoff once per candidate.
    Counting and writing share a byte-sized mask even for large footprints.
    Both prefix sums are read at their final offset to allocate exact-size
    buffers. Warp launches use the current PyTorch CUDA stream.

    Args:
        means: Float32 projected centers with shape (N, 2).
        radii: Float32 three-sigma radii with shape (N,).
        depths: Positive float32 camera depths with shape (N,).
        valid: Bool covariance validity mask with shape (N,).
        conics: Float32 packed inverse covariances with shape (N, 3).
        opacities: Activated float32 opacities with shape (N,) or (N, 1).
        width: Image width in pixels.
        height: Image height in pixels.
        tile_size: Tile edge length in pixels.
        minimum_alpha: Rasterizer cutoff, reduced slightly for roundoff.

    Returns:
        Packed int64 tile/depth keys and int64 projected row IDs in
        Gaussian and row-major tile order, followed by the unfiltered
        rectangular overlap counts used by densification.
    """
    count = means.shape[0]
    if count == 0:
        empty = means.new_empty(0, dtype=torch.int64)
        return empty, empty, empty
    cols, rows = tile_grid_size(width, height, tile_size)
    wp.init()
    stream = warp_stream_for_tensor(means)
    device = wp.device_from_torch(means.device)
    rectangles = means.new_empty((count, 4), dtype=torch.int32)
    candidate_counts = means.new_empty(count, dtype=torch.int64)
    rect_array = wp.from_torch(rectangles, requires_grad=False)
    count_array = wp.from_torch(candidate_counts, requires_grad=False)
    wp.launch(
        _count_tile_overlaps_wp,
        dim=count,
        inputs=[
            wp.from_torch(means, requires_grad=False),
            wp.from_torch(radii, requires_grad=False),
            wp.from_torch(valid, requires_grad=False),
            cols,
            rows,
            tile_size,
        ],
        outputs=[rect_array, count_array],
        device=device,
        stream=stream,
        record_tape=False,
    )
    candidate_offsets = candidate_counts.cumsum(0)
    candidate_total = int(candidate_offsets[-1].item())
    if not candidate_total:
        empty = means.new_empty(0, dtype=torch.int64)
        return empty, empty, candidate_counts
    candidate_offset_array = wp.from_torch(candidate_offsets, requires_grad=False)
    keep = means.new_empty(candidate_total, dtype=torch.bool)
    survivor_counts = torch.empty_like(candidate_counts)
    keep_array = wp.from_torch(keep, requires_grad=False)
    survivor_count_array = wp.from_torch(survivor_counts, requires_grad=False)
    wp.launch(
        _mark_filtered_overlaps_wp,
        dim=count,
        inputs=[
            rect_array,
            candidate_offset_array,
            count_array,
            wp.from_torch(means, dtype=wp.vec2, requires_grad=False),
            wp.from_torch(conics, dtype=wp.vec3, requires_grad=False),
            wp.from_torch(opacities.reshape(-1), requires_grad=False),
            width,
            height,
            tile_size,
            minimum_alpha * 0.999,
        ],
        outputs=[keep_array, survivor_count_array],
        device=device,
        stream=stream,
        record_tape=False,
    )
    survivor_offsets = survivor_counts.cumsum(0)
    keys = means.new_empty(int(survivor_offsets[-1].item()), dtype=torch.int64)
    projected_rows = torch.empty_like(keys)
    if keys.numel():
        wp.launch(
            _emit_filtered_tile_keys_wp,
            dim=count,
            inputs=[
                rect_array,
                candidate_offset_array,
                count_array,
                keep_array,
                wp.from_torch(survivor_offsets, requires_grad=False),
                survivor_count_array,
                wp.from_torch(
                    depths.contiguous().view(torch.int32), requires_grad=False
                ),
                cols,
            ],
            outputs=[
                wp.from_torch(keys, requires_grad=False),
                wp.from_torch(projected_rows, requires_grad=False),
            ],
            device=device,
            stream=stream,
            record_tape=False,
        )
    return keys, projected_rows, candidate_counts


def gaussian_indices_by_tile(
    gaussian_indices: torch.Tensor,
    tile_coordinates_by_splat: list[torch.Tensor],
    tile_count_x: int,
    tile_count_y: int,
) -> list[torch.Tensor]:
    """Group global Gaussian IDs by row-major linear image-tile ID.

    Each Gaussian ID is inserted once into every tile covered by its splat.
    The output list position is the linear tile ID
    tile_y * tile_count_x + tile_x. Empty tiles are retained as empty
    tensors so list positions always correspond directly to tile IDs.

    Args:
        gaussian_indices: Global Gaussian IDs with shape (N,) and dtype
            torch.int64.
        tile_coordinates_by_splat: One (K, 2) integer tensor per Gaussian,
            containing its covered (tile_x, tile_y) coordinates. K may
            differ between Gaussians and may be zero.
        tile_count_x: Number of tile columns in the image.
        tile_count_y: Number of tile rows in the image.

    Returns:
        A list of tile_count_x * tile_count_y tensors. Entry tile_id
        contains the global IDs of all Gaussians overlapping that tile. Every
        tensor has dtype torch.int64 and uses the same device as
        gaussian_indices.

    Raises:
        TypeError: If IDs or coordinates do not have dtype torch.int64,
            the coordinate collection is not a list of tensors, or a tile
            count is not an integer.
        ValueError: If an input has an invalid shape or batch size, a tile
            count is not positive, devices differ, or a coordinate lies
            outside the tile grid.
    """
    pairs = tile_gaussian_pairs_from_coordinates(
        gaussian_indices=gaussian_indices,
        tile_coordinates_by_splat=tile_coordinates_by_splat,
        tile_count_x=tile_count_x,
        tile_count_y=tile_count_y,
    )
    tile_count = tile_count_x * tile_count_y
    if pairs.shape[0] == 0:
        return [gaussian_indices.new_empty((0,)) for _ in range(tile_count)]

    order = torch.argsort(pairs[:, 0], stable=True)
    sorted_pairs = pairs[order]
    counts = torch.bincount(sorted_pairs[:, 0], minlength=tile_count)
    return list(torch.split(sorted_pairs[:, 1], counts.cpu().tolist()))


def tile_gaussian_pairs_from_coordinates(
    gaussian_indices: torch.Tensor,
    tile_coordinates_by_splat: list[torch.Tensor],
    tile_count_x: int,
    tile_count_y: int,
) -> torch.Tensor:
    """Create flat (tile_id, global_gaussian_id) overlap pairs.

    Tile IDs and duplicated Gaussian IDs are calculated in batches. This avoids
    scalar coordinate conversion, per-overlap .item() calls, and Python
    list construction in the renderer's performance-sensitive path.

    Args:
        gaussian_indices: Global Gaussian IDs with shape (N,) and dtype
            torch.int64.
        tile_coordinates_by_splat: One (K, 2) integer tensor per Gaussian,
            containing covered (tile_x, tile_y) coordinates.
        tile_count_x: Number of tile columns in the image.
        tile_count_y: Number of tile rows in the image.

    Returns:
        An integer tensor with shape (M, 2), where M is the number of
        Gaussian-tile overlaps. Columns contain tile IDs and global Gaussian
        IDs. Rows initially follow Gaussian order and may be sorted later.

    Raises:
        TypeError: If IDs or coordinates do not have dtype torch.int64,
            the coordinate collection is invalid, or tile counts are not
            integers.
        ValueError: If shapes, batch sizes, devices, tile counts, or tile
            coordinates are invalid.
    """
    if gaussian_indices.dtype != torch.int64:
        raise TypeError("gaussian_indices must have dtype torch.int64")
    if gaussian_indices.ndim != 1:
        raise ValueError(
            "Expected gaussian_indices shape (N,), received "
            f"{tuple(gaussian_indices.shape)}"
        )
    if not isinstance(tile_coordinates_by_splat, list):
        raise TypeError("tile_coordinates_by_splat must be a list of tensors")
    if len(tile_coordinates_by_splat) != gaussian_indices.shape[0]:
        raise ValueError(
            "Indices and tile-coordinate tensors must have the same batch size; "
            f"received {gaussian_indices.shape[0]} and "
            f"{len(tile_coordinates_by_splat)}"
        )
    if type(tile_count_x) is not int or type(tile_count_y) is not int:
        raise TypeError("tile_count_x and tile_count_y must be integers")
    if tile_count_x <= 0 or tile_count_y <= 0:
        raise ValueError("tile_count_x and tile_count_y must be greater than zero")

    for tile_coordinates in tile_coordinates_by_splat:
        if not isinstance(tile_coordinates, torch.Tensor):
            raise TypeError("tile_coordinates_by_splat must be a list of tensors")
        if tile_coordinates.dtype != torch.int64:
            raise TypeError("tile-coordinate tensors must have dtype torch.int64")
        if tile_coordinates.ndim != 2 or tile_coordinates.shape[1] != 2:
            raise ValueError(
                "Expected each tile-coordinate tensor to have shape (K, 2), "
                f"received {tuple(tile_coordinates.shape)}"
            )
        if tile_coordinates.device != gaussian_indices.device:
            raise ValueError(
                "Gaussian indices and tile-coordinate tensors must use the same device"
            )

    if not tile_coordinates_by_splat:
        return gaussian_indices.new_empty((0, 2))

    counts = torch.tensor(
        [coordinates.shape[0] for coordinates in tile_coordinates_by_splat],
        dtype=torch.int64,
        device=gaussian_indices.device,
    )
    coordinates = torch.cat(tile_coordinates_by_splat, dim=0)
    if coordinates.shape[0] == 0:
        return gaussian_indices.new_empty((0, 2))

    tile_x, tile_y = coordinates.unbind(dim=1)
    if (
        torch.any(tile_x < 0).item()
        or torch.any(tile_x >= tile_count_x).item()
        or torch.any(tile_y < 0).item()
        or torch.any(tile_y >= tile_count_y).item()
    ):
        raise ValueError("A tile coordinate lies outside the tile grid")

    tile_ids = tile_y * tile_count_x + tile_x
    duplicated_gaussian_ids = torch.repeat_interleave(gaussian_indices, counts)
    return torch.stack((tile_ids, duplicated_gaussian_ids), dim=1)


def tile_gaussian_pairs(
    gaussian_indices_per_tile: list[torch.Tensor],
) -> torch.Tensor:
    """Flatten per-tile Gaussian IDs into contiguous (tile_id, gaussian_id) pairs.

    The input list index is interpreted as the row-major tile ID. Each Gaussian
    is duplicated once for every tile it overlaps, matching the duplication
    stage of tile-based Gaussian rasterization. Rows remain grouped by tile and
    preserve the Gaussian ordering within each input tensor, making them ready
    for subsequent depth-key construction and sorting.

    Empty tiles contribute no rows but do not change the IDs of later tiles. If
    every tile is empty, the result has shape (0, 2). An empty input list
    also returns shape (0, 2) on the CPU because no source device exists.

    Args:
        gaussian_indices_per_tile: One one-dimensional torch.int64 tensor
            per tile. List position t is tile ID t, and the tensor
            contains the global IDs of Gaussians overlapping that tile.

    Returns:
        A contiguous torch.int64 tensor with shape (M, 2), where M
        is the total number of Gaussian-tile overlaps. Column zero contains
        tile IDs and column one contains global Gaussian IDs. The result uses
        the same device as the input tensors when the list is non-empty.

    Raises:
        TypeError: If the input is not a list of torch.int64 tensors.
        ValueError: If a tensor is not one-dimensional or input tensors use
            different devices.
    """
    if not isinstance(gaussian_indices_per_tile, list):
        raise TypeError("gaussian_indices_per_tile must be a list of tensors")
    if not gaussian_indices_per_tile:
        return torch.empty((0, 2), dtype=torch.int64)

    device = gaussian_indices_per_tile[0].device
    for gaussian_indices in gaussian_indices_per_tile:
        if not isinstance(gaussian_indices, torch.Tensor):
            raise TypeError("gaussian_indices_per_tile must be a list of tensors")
        if gaussian_indices.dtype != torch.int64:
            raise TypeError("Gaussian-index tensors must have dtype torch.int64")
        if gaussian_indices.ndim != 1:
            raise ValueError(
                "Expected each Gaussian-index tensor to have shape (N,), "
                f"received {tuple(gaussian_indices.shape)}"
            )
        if gaussian_indices.device != device:
            raise ValueError("Gaussian-index tensors must use the same device")

    counts = torch.tensor(
        [indices.numel() for indices in gaussian_indices_per_tile],
        dtype=torch.int64,
        device=device,
    )
    tile_ids = torch.repeat_interleave(
        torch.arange(len(gaussian_indices_per_tile), device=device),
        counts,
    )
    gaussian_ids = torch.cat(gaussian_indices_per_tile)
    return torch.stack((tile_ids, gaussian_ids), dim=1)
