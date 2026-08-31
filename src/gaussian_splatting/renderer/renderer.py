import torch

from gaussian_splatting.data.camera import Camera
from gaussian_splatting.model.gaussian_splatting_model import GaussianSplattingModel
from gaussian_splatting.renderer.culling import Culling
from gaussian_splatting.renderer.projections import (
    gaussian_indices_by_tile,
    largest_eigenvalues_2d,
    prepare_splat_tile_coverage,
    project_gaussian_covariances_camera_to_pixels,
    project_gaussian_means_camera_to_pixels,
    transform_gaussian_covariances_world_to_camera,
    transform_gaussian_means_world_to_camera,
)


def select_aligned(
    mask: torch.Tensor,
    *tensors: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Select matching rows from tensors aligned along their first dimension."""
    return tuple(tensor[mask] for tensor in tensors)


def select_aligned_list(
    mask: torch.Tensor,
    values: list[torch.Tensor],
) -> list[torch.Tensor]:
    """Select entries from a list aligned with a one-dimensional mask."""
    selected = []
    for value, keep in zip(values, mask, strict=True):
        if keep.item():
            selected.append(value)
    return selected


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

        # Group global Gaussian IDs by row-major linear tile ID.
        tile_count_x, tile_count_y = camera.tile_grid_size(self.tile_size)
        _gaussian_indices_per_tile = gaussian_indices_by_tile(
            gaussian_indices=global_gaussian_indices,
            tile_coordinates_by_splat=covered_tiles,
            tile_count_x=tile_count_x,
            tile_count_y=tile_count_y,
        )
