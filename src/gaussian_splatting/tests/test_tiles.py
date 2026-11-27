import pytest
import torch

from gaussian_splatting.renderer.tiling import alpha_relevant_tile_overlaps_cuda
from gaussian_splatting.utils.tiles import (
    tile_coordinates_to_id,
    tile_grid_size,
    tile_id_to_coordinates,
    tile_id_to_pixel_coordinates,
)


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

    keep = alpha_relevant_tile_overlaps_cuda(
        means, conics, opacities, tile_ids, rows, 5, 5, 4, cutoff
    )

    assert keep.tolist() == [True, True, False, False, True]
