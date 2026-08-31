import torch

from gaussian_splatting.renderer.footprints import (
    splat_bounding_boxes,
    three_sigma_splat_radii_2d,
)
from gaussian_splatting.utils.tiles import tile_coordinates_to_id, tile_grid_size


def splat_tile_coordinates(
    bounding_boxes: torch.Tensor,
    image_width: int,
    image_height: int,
    tile_size: int = 16,
) -> list[torch.Tensor]:
    """Return the image tiles overlapped by each splat bounding box."""
    if bounding_boxes.ndim != 3 or bounding_boxes.shape[1:] != (4, 2):
        raise ValueError(
            "Expected bounding_boxes shape (N, 4, 2), received "
            f"{tuple(bounding_boxes.shape)}"
        )

    tile_count_x, tile_count_y = tile_grid_size(image_width, image_height, tile_size)
    tile_min = torch.floor(bounding_boxes.amin(dim=1) / tile_size).to(torch.int64)
    tile_max = torch.floor(bounding_boxes.amax(dim=1) / tile_size).to(torch.int64)

    covered_tiles = []
    for minimum, maximum in zip(tile_min, tile_max, strict=True):
        min_x = max(minimum[0].item(), 0)
        min_y = max(minimum[1].item(), 0)
        max_x = min(maximum[0].item(), tile_count_x - 1)
        max_y = min(maximum[1].item(), tile_count_y - 1)

        if min_x > max_x or min_y > max_y:
            covered_tiles.append(
                torch.empty((0, 2), dtype=torch.int64, device=bounding_boxes.device)
            )
            continue

        tile_y, tile_x = torch.meshgrid(
            torch.arange(min_y, max_y + 1, device=bounding_boxes.device),
            torch.arange(min_x, max_x + 1, device=bounding_boxes.device),
            indexing="ij",
        )
        covered_tiles.append(torch.stack((tile_x.flatten(), tile_y.flatten()), dim=1))

    return covered_tiles


def prepare_splat_tile_coverage(
    means_px: torch.Tensor,
    largest_eigenvalues: torch.Tensor,
    image_width: int,
    image_height: int,
    tile_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    """Calculate three-sigma radii, bounding boxes, and covered image tiles."""
    three_sigma_radii = three_sigma_splat_radii_2d(largest_eigenvalues)
    bounding_boxes = splat_bounding_boxes(means_px, three_sigma_radii)
    covered_tiles = splat_tile_coordinates(
        bounding_boxes=bounding_boxes,
        image_width=image_width,
        image_height=image_height,
        tile_size=tile_size,
    )
    return three_sigma_radii, bounding_boxes, covered_tiles


def gaussian_indices_by_tile(
    gaussian_indices: torch.Tensor,
    tile_coordinates_by_splat: list[torch.Tensor],
    tile_count_x: int,
    tile_count_y: int,
) -> list[torch.Tensor]:
    """Group Gaussian indices by row-major linear image-tile ID."""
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

    indices_by_tile: list[list[int]] = [[] for _ in range(tile_count_x * tile_count_y)]
    for gaussian_index, tile_coordinates in zip(
        gaussian_indices, tile_coordinates_by_splat, strict=True
    ):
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

        for tile_x, tile_y in tile_coordinates:
            x = tile_x.item()
            y = tile_y.item()
            if x < 0 or x >= tile_count_x or y < 0 or y >= tile_count_y:
                raise ValueError(
                    f"Tile coordinate ({x}, {y}) lies outside the tile grid"
                )
            tile_id = tile_coordinates_to_id(x, y, tile_count_x, tile_count_y)
            indices_by_tile[tile_id].append(gaussian_index.item())

    return [gaussian_indices.new_tensor(indices) for indices in indices_by_tile]


def tile_gaussian_pairs(
    gaussian_indices_per_tile: list[torch.Tensor],
) -> torch.Tensor:
    """Flatten per-tile Gaussian IDs into contiguous ``(tile_id, gaussian_id)`` pairs.

    The input list index is interpreted as the row-major tile ID. The returned
    rows remain grouped by tile, which makes them suitable for the paper's
    subsequent depth-key construction and sorting stage.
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
