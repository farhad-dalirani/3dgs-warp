from random import Random

import torch

from gaussian_splatting.data.camera import Camera


class CropTileSampler:
    """Cycle through tile-aligned image regions in a shuffled per-view order."""

    def __init__(self, grid: int, seed: int) -> None:
        """Set the number of regions per image axis and seed the shuffle."""
        self.grid = grid
        self.random = Random(seed)
        self.pending: dict[tuple[int, int, int], list[tuple[int, int, int, int]]] = {}

    def choose(
        self, camera: Camera, image_id: int, tile_size: int
    ) -> tuple[tuple[int, int, int, int], torch.Tensor]:
        """Return an expanded pixel rectangle and the tile mask for its loss."""
        cols, rows = camera.tile_grid_size(tile_size)
        key = image_id, cols, rows
        regions = self.pending.setdefault(key, [])
        if not regions:
            nx, ny = min(self.grid, cols), min(self.grid, rows)
            regions.extend(
                (
                    x * cols // nx,
                    y * rows // ny,
                    (x + 1) * cols // nx,
                    (y + 1) * rows // ny,
                )
                for y in range(ny)
                for x in range(nx)
            )
            self.random.shuffle(regions)
        left, top, right, bottom = regions.pop()
        halo = (5 + tile_size - 1) // tile_size
        x0, y0 = max(0, left - halo), max(0, top - halo)
        x1, y1 = min(cols, right + halo), min(rows, bottom + halo)
        region = (
            x0 * tile_size,
            y0 * tile_size,
            min(camera.width, x1 * tile_size),
            min(camera.height, y1 * tile_size),
        )
        core = torch.zeros((y1 - y0, x1 - x0), dtype=torch.bool)
        core[top - y0 : bottom - y0, left - x0 : right - x0] = True
        return region, core
