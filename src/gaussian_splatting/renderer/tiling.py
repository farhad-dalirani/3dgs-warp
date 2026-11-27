from dataclasses import dataclass

import torch

from gaussian_splatting.renderer.footprints import (
    splat_bounding_boxes,
    three_sigma_splat_radii_2d,
)
from gaussian_splatting.utils.tiles import tile_grid_size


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
