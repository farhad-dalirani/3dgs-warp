import pytest
import torch
import warp as wp

from gaussian_splatting.renderer.footprints import splat_bounding_boxes
from gaussian_splatting.renderer.sorting import pack_tile_depth_keys
from gaussian_splatting.renderer.tiling import (
    _tile_reaches_alpha_cutoff,
    build_filtered_tile_keys_cuda,
    splat_tile_coordinates,
)
from gaussian_splatting.utils.tiles import (
    tile_coordinates_to_id,
    tile_grid_size,
    tile_id_to_coordinates,
    tile_id_to_pixel_coordinates,
)
from gaussian_splatting.utils.warp_stream import warp_stream_for_tensor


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


def _alpha_relevant_tile_overlaps_cuda(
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


def test_tile_grid_size_includes_partial_boundary_tiles() -> None:
    assert tile_grid_size(640, 480, 16) == (40, 30)
    assert tile_grid_size(640, 480, 128) == (5, 4)


@pytest.mark.parametrize(
    ("image_width", "image_height", "tile_size"),
    [(0, 480, 16), (640, 0, 16), (640, 480, 0)],
)
def test_tile_grid_size_rejects_non_positive_dimensions(
    image_width: int, image_height: int, tile_size: int
) -> None:
    with pytest.raises(ValueError, match="greater than zero"):
        tile_grid_size(image_width, image_height, tile_size)


@pytest.mark.parametrize("tile_size", [16.0, True])
def test_tile_grid_size_rejects_non_integer_size(tile_size: object) -> None:
    with pytest.raises(TypeError, match="must be integers"):
        tile_grid_size(640, 480, tile_size)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("tile_x", "tile_y", "tile_id"),
    [(0, 0, 0), (1, 0, 1), (0, 1, 3), (2, 1, 5)],
)
def test_tile_coordinates_and_ids_are_row_major(
    tile_x: int, tile_y: int, tile_id: int
) -> None:
    assert tile_coordinates_to_id(tile_x, tile_y, 3, 2) == tile_id
    assert tile_id_to_coordinates(tile_id, 3, 2) == (tile_x, tile_y)


@pytest.mark.parametrize("tile_x,tile_y", [(-1, 0), (3, 0), (0, -1), (0, 2)])
def test_tile_coordinates_to_id_rejects_out_of_bounds_coordinates(
    tile_x: int, tile_y: int
) -> None:
    with pytest.raises(ValueError, match="outside the tile grid"):
        tile_coordinates_to_id(tile_x, tile_y, 3, 2)


@pytest.mark.parametrize("tile_id", [-1, 6])
def test_tile_id_to_coordinates_rejects_out_of_bounds_id(tile_id: int) -> None:
    with pytest.raises(ValueError, match="outside the tile grid"):
        tile_id_to_coordinates(tile_id, 3, 2)


def test_tile_id_to_pixel_coordinates_returns_pixels_in_row_major_order() -> None:
    pixels = tile_id_to_pixel_coordinates(
        tile_id=1,
        image_width=6,
        image_height=4,
        tile_size=2,
    )

    torch.testing.assert_close(
        pixels,
        torch.tensor([[2, 0], [3, 0], [2, 1], [3, 1]]),
    )


def test_tile_id_to_pixel_coordinates_clips_partial_boundary_tile() -> None:
    pixels = tile_id_to_pixel_coordinates(
        tile_id=3,
        image_width=5,
        image_height=3,
        tile_size=2,
    )

    torch.testing.assert_close(pixels, torch.tensor([[0, 2], [1, 2]]))


def test_tile_id_to_pixel_coordinates_rejects_out_of_bounds_id() -> None:
    with pytest.raises(ValueError, match="outside the tile grid"):
        tile_id_to_pixel_coordinates(
            tile_id=6,
            image_width=5,
            image_height=3,
            tile_size=2,
        )


@pytest.mark.parametrize("tile_count_x,tile_count_y", [(0, 2), (3, 0)])
def test_tile_helpers_reject_non_positive_grid_dimensions(
    tile_count_x: int, tile_count_y: int
) -> None:
    with pytest.raises(ValueError, match="greater than zero"):
        tile_coordinates_to_id(0, 0, tile_count_x, tile_count_y)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_alpha_tile_cutoff_keeps_contributing_overlaps() -> None:
    """Check rotated conics, partial tiles, and opacity at the cutoff."""
    means = torch.tensor(
        [[4.0, 3.0], [0.0, 0.0], [4.0, 3.0], [0.0, 0.0]], device="cuda"
    )
    conics = torch.tensor([[1.0, 0.9, 1.0]] * 3 + [[1.0, 0.0, 1.0]], device="cuda")
    cutoff = 0.125
    opacities = torch.tensor([0.5, 0.5, cutoff / 2, cutoff], device="cuda")
    # A diagonal off-center contribution reaches tile 0, the center lies
    # in tile 1, and tile 3 is a single pixel remote from the center.
    tile_ids = torch.tensor([0, 1, 3, 1, 0], device="cuda")
    rows = torch.tensor([0, 0, 1, 2, 3], device="cuda")

    keep = _alpha_relevant_tile_overlaps_cuda(
        means, conics, opacities, tile_ids, rows, 5, 5, 4, cutoff
    )

    assert keep.tolist() == [True, True, False, False, True]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_filtered_tile_keys_reuse_cutoff_for_large_rectangles() -> None:
    """Check exact keys and coverage for large, faint, and invalid footprints."""
    width, height, tile_size = 65, 63, 8
    means = torch.tensor([[32.0, 32.0], [64.0, 62.0], [18.0, 18.0]], device="cuda")
    conics = torch.tensor([[0.025, 0.01, 0.03]] * 3, device="cuda")
    radii = torch.tensor([40.0, 40.0, 4.0], device="cuda")
    opacities = torch.tensor([0.5, 0.001, 0.9], device="cuda")
    depths = torch.tensor([2.0, 1.0, 3.0], device="cuda")
    valid = torch.tensor([True, True, False], device="cuda")
    cutoff = 1 / 255
    candidate = splat_tile_coordinates(
        splat_bounding_boxes(means, radii),
        width,
        height,
        tile_size,
        valid_splats=valid,
    )
    x, y = candidate.coordinates.unbind(dim=1)
    columns, _ = tile_grid_size(width, height, tile_size)
    tiles = y * columns + x
    keep = _alpha_relevant_tile_overlaps_cuda(
        means,
        conics,
        opacities,
        tiles,
        candidate.splat_indices,
        width,
        height,
        tile_size,
        cutoff,
    )
    keys, rows, coverage = build_filtered_tile_keys_cuda(
        means, radii, depths, valid, conics, opacities, width, height, tile_size, cutoff
    )

    expected_rows = candidate.splat_indices[keep]
    torch.testing.assert_close(
        keys, pack_tile_depth_keys(tiles[keep], expected_rows, depths)
    )
    torch.testing.assert_close(rows, expected_rows)
    torch.testing.assert_close(coverage, candidate.counts)
    assert coverage[0].item() > 32
    assert 0 < keys.numel() < coverage[0].item()
