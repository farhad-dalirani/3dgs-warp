import torch

from gaussian_splatting.data.camera import Camera
from gaussian_splatting.model.gaussian_splatting_model import GaussianSplattingModel
from gaussian_splatting.renderer.alignment import select_aligned, select_aligned_list
from gaussian_splatting.renderer.culling import Culling
from gaussian_splatting.renderer.footprints import largest_eigenvalues_2d
from gaussian_splatting.renderer.projections import (
    project_gaussian_covariances_camera_to_pixels,
    project_gaussian_means_camera_to_pixels,
    transform_gaussian_covariances_world_to_camera,
    transform_gaussian_means_world_to_camera,
)
from gaussian_splatting.renderer.sorting import (
    sort_gaussians_by_tile_and_depth,
    tile_ranges_from_sorted_ids,
)
from gaussian_splatting.renderer.tiling import (
    prepare_splat_tile_coverage,
    tile_gaussian_pairs_from_coordinates,
)


class Renderer:
    """Render Gaussian models using shared projection and culling controls."""

    def __init__(
        self,
        culling: Culling,
        guard_band_factor: float,
        minimum_variance_px: float,
        tile_size: int,
    ) -> None:
        """Create a renderer from its rendering components.

        Args:
            culling: Operations used to reject Gaussians that cannot contribute
                to the rendered image.
            guard_band_factor: Field-of-view guard-band multiplier used when
                projecting Gaussian covariances.
            minimum_variance_px: Isotropic pixel-space variance added to each
                projected covariance.
            tile_size: Width and height of each square rasterization tile in
                pixels.
        """
        self.culling = culling
        self.guard_band_factor = guard_band_factor
        self.minimum_variance_px = minimum_variance_px
        self.tile_size = tile_size

    def render(
        self,
        camera: Camera,
        gaussian_model: GaussianSplattingModel,
    ):

        all_means_w = gaussian_model.means_w
        all_covariances_w = gaussian_model.covariances_w

        # Transform Gaussians into camera coordinates.
        all_means_c = transform_gaussian_means_world_to_camera(
            means_w=all_means_w,
            camera=camera,
        )

        # Retain original IDs while filtering the aligned camera-space tensors.
        global_gaussian_indices = self.culling.indices_beyond_near_plane(
            means_c=all_means_c
        )
        visible_covariances_w = all_covariances_w[global_gaussian_indices]

        visible_means_c = all_means_c[global_gaussian_indices]
        visible_covariances_c = transform_gaussian_covariances_world_to_camera(
            covariances_w=visible_covariances_w,
            rotation_wc=camera.rotation,
        )

        # Project the surviving Gaussians into image space.
        visible_means_px, visible_depths_c = project_gaussian_means_camera_to_pixels(
            means_c=visible_means_c,
            camera=camera,
        )
        visible_covariances_px = project_gaussian_covariances_camera_to_pixels(
            covariances_c=visible_covariances_c,
            means_c=visible_means_c,
            focal_lengths_px=camera.focal_length,
            tan_half_fov=camera.tan_half_fov,
            guard_band_factor=self.guard_band_factor,
            minimum_variance_px=self.minimum_variance_px,
        )

        # Remove singular covariances while keeping all projected rows aligned.
        valid_covariance_mask = self.culling.invertible_covariance_mask(
            visible_covariances_px
        )
        (
            global_gaussian_indices,
            visible_means_px,
            visible_depths_c,
            visible_covariances_px,
        ) = select_aligned(
            valid_covariance_mask,
            global_gaussian_indices,
            visible_means_px,
            visible_depths_c,
            visible_covariances_px,
        )

        # Calculate each splat's screen bounds and covered image tiles.
        largest_eigenvalues = largest_eigenvalues_2d(visible_covariances_px)
        three_sigma_radii, bounding_boxes, covered_tiles = prepare_splat_tile_coverage(
            means_px=visible_means_px,
            largest_eigenvalues=largest_eigenvalues,
            image_width=camera.width,
            image_height=camera.height,
            tile_size=self.tile_size,
        )

        # Remove off-screen splats while preserving all row alignment.
        tile_coverage_mask = self.culling.tile_coverage_mask(
            gaussian_indices=global_gaussian_indices,
            tile_coordinates_by_splat=covered_tiles,
        )
        (
            global_gaussian_indices,
            visible_means_px,
            visible_depths_c,
            visible_covariances_px,
            three_sigma_radii,
            bounding_boxes,
        ) = select_aligned(
            tile_coverage_mask,
            global_gaussian_indices,
            visible_means_px,
            visible_depths_c,
            visible_covariances_px,
            three_sigma_radii,
            bounding_boxes,
        )
        covered_tiles = select_aligned_list(tile_coverage_mask, covered_tiles)

        # Duplicate global Gaussian IDs for their covered tiles in flat tensors.
        tile_count_x, tile_count_y = camera.tile_grid_size(self.tile_size)
        _tile_gaussian_pairs = tile_gaussian_pairs_from_coordinates(
            gaussian_indices=global_gaussian_indices,
            tile_coordinates_by_splat=covered_tiles,
            tile_count_x=tile_count_x,
            tile_count_y=tile_count_y,
        )

        # Group pairs by tile and order each tile's Gaussians front to back.
        _sort_order = sort_gaussians_by_tile_and_depth(
            tile_gaussian_pairs=_tile_gaussian_pairs,
            gaussian_indices=global_gaussian_indices,
            depths_c=visible_depths_c,
        )
        _sorted_tile_gaussian_pairs = _tile_gaussian_pairs[_sort_order]
        _sorted_tile_ids, _sorted_gaussian_indices = _sorted_tile_gaussian_pairs.unbind(
            dim=1
        )

        # Store each tile's half-open range into the sorted Gaussian-ID array.
        _tile_ranges = tile_ranges_from_sorted_ids(
            sorted_tile_ids=_sorted_tile_ids,
            tile_count=tile_count_x * tile_count_y,
        )

        # Gather projected centers in the same duplicated, front-to-back order.
        _sorted_visible_indices = torch.searchsorted(
            global_gaussian_indices,
            _sorted_gaussian_indices.contiguous(),
        )
        _sorted_means_px = visible_means_px[_sorted_visible_indices]
