import torch


def tile_grid_size(
    image_width: int,
    image_height: int,
    tile_size: int,
) -> tuple[int, int]:
    """Return the tile columns and rows needed to cover an image.

    Partial tiles along the right and bottom image boundaries are included.

    Args:
        image_width: Image width in pixels.
        image_height: Image height in pixels.
        tile_size: Width and height of each square tile in pixels.

    Returns:
        ``(tile_count_x, tile_count_y)``.

    Raises:
        TypeError: If an argument is not an integer.
        ValueError: If an argument is not positive.
    """
    dimensions = {
        "image_width": image_width,
        "image_height": image_height,
        "tile_size": tile_size,
    }
    if any(type(value) is not int for value in dimensions.values()):
        raise TypeError("image_width, image_height, and tile_size must be integers")
    for name, value in dimensions.items():
        if value <= 0:
            raise ValueError(f"{name} must be greater than zero")

    tile_count_x = (image_width + tile_size - 1) // tile_size
    tile_count_y = (image_height + tile_size - 1) // tile_size
    return tile_count_x, tile_count_y


def tile_coordinates_to_id(
    tile_x: int,
    tile_y: int,
    tile_count_x: int,
    tile_count_y: int,
) -> int:
    """Convert tile coordinates to a row-major linear tile ID.

    Args:
        tile_x: Zero-based tile column.
        tile_y: Zero-based tile row.
        tile_count_x: Number of tile columns in the grid.
        tile_count_y: Number of tile rows in the grid.

    Returns:
        The row-major tile ID ``tile_y * tile_count_x + tile_x``.

    Raises:
        TypeError: If an argument is not an integer.
        ValueError: If the grid dimensions are not positive or the coordinates
            lie outside the grid.
    """
    _validate_tile_grid(tile_count_x, tile_count_y)
    if type(tile_x) is not int or type(tile_y) is not int:
        raise TypeError("tile_x and tile_y must be integers")
    if tile_x < 0 or tile_x >= tile_count_x or tile_y < 0 or tile_y >= tile_count_y:
        raise ValueError(
            f"Tile coordinate ({tile_x}, {tile_y}) lies outside the tile grid"
        )

    return tile_y * tile_count_x + tile_x


def tile_id_to_coordinates(
    tile_id: int,
    tile_count_x: int,
    tile_count_y: int,
) -> tuple[int, int]:
    """Convert a row-major linear tile ID to ``(tile_x, tile_y)``.

    Args:
        tile_id: Zero-based linear tile ID.
        tile_count_x: Number of tile columns in the grid.
        tile_count_y: Number of tile rows in the grid.

    Returns:
        The corresponding ``(tile_x, tile_y)`` coordinates.

    Raises:
        TypeError: If an argument is not an integer.
        ValueError: If the grid dimensions are not positive or ``tile_id`` lies
            outside the grid.
    """
    _validate_tile_grid(tile_count_x, tile_count_y)
    if type(tile_id) is not int:
        raise TypeError("tile_id must be an integer")
    if tile_id < 0 or tile_id >= tile_count_x * tile_count_y:
        raise ValueError(f"Tile ID {tile_id} lies outside the tile grid")

    tile_y, tile_x = divmod(tile_id, tile_count_x)
    return tile_x, tile_y


def tile_id_to_pixel_coordinates(
    tile_id: int,
    image_width: int,
    image_height: int,
    tile_size: int,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Return all image-pixel coordinates contained in a tile.

    Pixels are enumerated in row-major order and stored as ``(pixel_x,
    pixel_y)``. Tiles on the right and bottom image boundaries are clipped to
    the image, so they may contain fewer than ``tile_size**2`` pixels.

    Args:
        tile_id: Row-major linear tile ID.
        image_width: Image width in pixels.
        image_height: Image height in pixels.
        tile_size: Width and height of each square tile in pixels.
        device: Optional device for the returned tensor. Defaults to CPU.

    Returns:
        A ``torch.int64`` tensor with shape ``(P, 2)``, where ``P`` is the
        number of image pixels in the tile. Column zero contains pixel x
        coordinates and column one contains pixel y coordinates.

    Raises:
        TypeError: If ``tile_id``, an image dimension, or ``tile_size`` is not
            an integer.
        ValueError: If an image dimension or ``tile_size`` is not positive, or
            ``tile_id`` lies outside the image's tile grid.
    """
    tile_count_x, tile_count_y = tile_grid_size(
        image_width=image_width,
        image_height=image_height,
        tile_size=tile_size,
    )
    tile_x, tile_y = tile_id_to_coordinates(
        tile_id=tile_id,
        tile_count_x=tile_count_x,
        tile_count_y=tile_count_y,
    )

    pixel_x_start = tile_x * tile_size
    pixel_y_start = tile_y * tile_size
    pixel_x_end = min(pixel_x_start + tile_size, image_width)
    pixel_y_end = min(pixel_y_start + tile_size, image_height)

    pixel_y, pixel_x = torch.meshgrid(
        torch.arange(pixel_y_start, pixel_y_end, device=device),
        torch.arange(pixel_x_start, pixel_x_end, device=device),
        indexing="ij",
    )
    return torch.stack((pixel_x.flatten(), pixel_y.flatten()), dim=1)


def _validate_tile_grid(tile_count_x: int, tile_count_y: int) -> None:
    if type(tile_count_x) is not int or type(tile_count_y) is not int:
        raise TypeError("tile_count_x and tile_count_y must be integers")
    if tile_count_x <= 0 or tile_count_y <= 0:
        raise ValueError("tile_count_x and tile_count_y must be greater than zero")
