from dataclasses import dataclass

import torch

from gaussian_splatting.data.camera import Camera
from gaussian_splatting.model.gaussian_splatting_model import GaussianSplattingModel
from gaussian_splatting.renderer.alignment import select_aligned
from gaussian_splatting.renderer.culling import Culling
from gaussian_splatting.renderer.footprints import (
    invert_covariances_2d,
    largest_eigenvalues_2d,
)
from gaussian_splatting.renderer.projections import (
    project_gaussian_covariances_camera_to_pixels,
    project_gaussian_means_camera_to_pixels,
    transform_gaussian_covariances_world_to_camera,
    transform_gaussian_means_world_to_camera,
)
from gaussian_splatting.renderer.rasterizer import RasterizerFunction
from gaussian_splatting.renderer.sorting import (
    sort_gaussians_by_tile_and_depth,
    tile_ranges_from_sorted_ids,
)
from gaussian_splatting.renderer.tiling import (
    prepare_splat_tile_coverage,
)


@dataclass(frozen=True)
class ScreenSpaceStats:
    """Projected means and footprints for Gaussians with tile coverage."""

    means_px: torch.Tensor
    visible_rows: torch.Tensor
    gaussian_ids: torch.Tensor
    radii_px: torch.Tensor


class Renderer:
    """Render Gaussian models using shared projection and culling controls."""

    def __init__(
        self,
        culling: Culling,
        guard_band_factor: float,
        minimum_variance_px: float,
        tile_size: int,
        minimum_alpha: float = 1.0 / 255.0,
        maximum_alpha: float = 0.99,
        minimum_transmittance: float = 1e-4,
        gaussian_chunk_size: int = 32,
        pixel_batch_size: int = 16 * 16,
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
            gaussian_chunk_size: Gaussians evaluated per Warp batch.
            pixel_batch_size: Pixels per Warp batch and CUDA block threads.
            minimum_alpha: Smallest alpha contribution retained during
                rasterization.
            maximum_alpha: Largest alpha contribution used during
                rasterization.
            minimum_transmittance: Pixel traversal stops before a contribution
                that would reduce transmittance below this value.
        """
        self.culling = culling
        self.guard_band_factor = guard_band_factor
        self.minimum_variance_px = minimum_variance_px
        self.tile_size = tile_size
        self.gaussian_chunk_size = gaussian_chunk_size
        self.pixel_batch_size = pixel_batch_size
        self.minimum_alpha = minimum_alpha
        self.maximum_alpha = maximum_alpha
        self.minimum_transmittance = minimum_transmittance

    def render(
        self,
        camera: Camera,
        gaussian_model: GaussianSplattingModel,
    ) -> torch.Tensor:
        """Project, bin, sort, and rasterize a Gaussian scene for one camera.

        Gaussians are culled against the near plane, projected into pixel
        space, rejected when their covariance or tile coverage is invalid,
        duplicated once per covered tile, and sorted front-to-back within each
        tile before rasterization.

        Args:
            camera: Camera defining the output dimensions, intrinsics, and
                world-to-camera pose. Its tensors must use the model's device
                and dtype.
            gaussian_model: Gaussian scene supplying geometry, spherical
                harmonics for view-dependent colors, and activated opacities.

        Returns:
            Black-background RGB image with shape
            (3, camera.height, camera.width) on the model's device and with
            the model's floating-point dtype.

        Raises:
            TypeError: If an intermediate tensor has an unsupported dtype.
            ValueError: If camera/model metadata or intermediate shapes are
                incompatible. CUDA rendering assumes finite model parameters
                and skips synchronizing tensor-value checks.
        """
        image, _ = self._render(camera, gaussian_model, collect_stats=False)
        return image

    def render_with_stats(
        self, camera: Camera, gaussian_model: GaussianSplattingModel
    ) -> tuple[torch.Tensor, ScreenSpaceStats]:
        """Render RGB and retain projected-mean gradients for density control."""
        image, stats = self._render(camera, gaussian_model, collect_stats=True)
        assert stats is not None
        return image, stats

    def _render(
        self,
        camera: Camera,
        gaussian_model: GaussianSplattingModel,
        *,
        collect_stats: bool,
    ) -> tuple[torch.Tensor, ScreenSpaceStats | None]:
        """Share the rendering pipeline with and without training statistics."""
        all_means_w = gaussian_model.means_w
        # CUDA intermediates are produced by the renderer itself. Skip value
        # checks that read device scalars; direct utility calls stay validated.
        validate_values = not all_means_w.is_cuda
        all_covariances_w = gaussian_model.compute_covariances_w(
            validate_values=validate_values
        )

        # Transform Gaussians into camera coordinates.
        all_means_c = transform_gaussian_means_world_to_camera(
            means_w=all_means_w,
            camera=camera,
        )

        # Retain original IDs while filtering the aligned camera-space tensors.
        global_gaussian_indices = self.culling.indices_beyond_near_plane(
            means_c=all_means_c, validate_values=validate_values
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
            validate_values=validate_values,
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
        radii_px, _, covered_tiles = prepare_splat_tile_coverage(
            means_px=visible_means_px,
            largest_eigenvalues=largest_eigenvalues,
            image_width=camera.width,
            image_height=camera.height,
            tile_size=self.tile_size,
        )

        # Off-screen splats have zero overlaps and never enter the pair array.
        # Keep projected rows aligned and build pairs directly from device data.
        tile_count_x, tile_count_y = camera.tile_grid_size(self.tile_size)
        tile_x, tile_y = covered_tiles.coordinates.unbind(dim=1)
        tile_ids = tile_y * tile_count_x + tile_x
        _tile_gaussian_pairs = torch.stack(
            (tile_ids, global_gaussian_indices[covered_tiles.splat_indices]), dim=1
        )

        # Group pairs by tile and order each tile's Gaussians front to back.
        _sort_order = sort_gaussians_by_tile_and_depth(
            tile_gaussian_pairs=_tile_gaussian_pairs,
            gaussian_indices=global_gaussian_indices,
            depths_c=visible_depths_c,
            validate_values=validate_values,
        )
        _sorted_tile_gaussian_pairs = _tile_gaussian_pairs[_sort_order]
        _sorted_tile_ids, _sorted_gaussian_indices = _sorted_tile_gaussian_pairs.unbind(
            dim=1
        )

        # Store each tile's half-open range into the sorted Gaussian-ID array.
        _tile_ranges = tile_ranges_from_sorted_ids(
            sorted_tile_ids=_sorted_tile_ids,
            tile_count=tile_count_x * tile_count_y,
            validate_values=validate_values,
        )

        # Evaluate colors once per Gaussian with tile coverage, then expand
        # them to the same front-to-back order as the projected attributes.
        contributing_rows, overlap_color_rows = torch.unique_consecutive(
            covered_tiles.splat_indices, return_inverse=True
        )
        contributing_ids = global_gaussian_indices[contributing_rows]
        view_directions_w = all_means_w[contributing_ids] - camera.camera_center
        contributing_colors = gaussian_model.evaluate_colors(
            view_directions_w,
            gaussian_indices=contributing_ids,
            validate_values=validate_values,
        )
        _sorted_visible_indices = covered_tiles.splat_indices[_sort_order]
        _sorted_means_px = visible_means_px[_sorted_visible_indices]
        _sorted_covariances_px = visible_covariances_px[_sorted_visible_indices]
        _sorted_colors = contributing_colors[overlap_color_rows[_sort_order]]
        _sorted_opacities = gaussian_model.opacities[_sorted_gaussian_indices]

        stats = None
        if collect_stats:
            if visible_means_px.requires_grad:
                visible_means_px.retain_grad()
            stats = ScreenSpaceStats(
                visible_means_px,
                contributing_rows,
                contributing_ids,
                radii_px.detach()[contributing_rows],
            )

        image = self.rasterizer(
            image_width=camera.width,
            image_height=camera.height,
            tile_ranges=_tile_ranges,
            sorted_means_px=_sorted_means_px,
            sorted_covariances_px=_sorted_covariances_px,
            sorted_colors=_sorted_colors,
            sorted_opacities=_sorted_opacities,
        )
        return image, stats

    def rasterizer(
        self,
        image_width: int,
        image_height: int,
        tile_ranges: torch.Tensor,
        sorted_means_px: torch.Tensor,
        sorted_covariances_px: torch.Tensor,
        sorted_colors: torch.Tensor,
        sorted_opacities: torch.Tensor,
    ) -> torch.Tensor:
        """Composite tile-sorted projected Gaussians onto a black RGB canvas.

        Every input row represents one Gaussian-tile overlap. Rows must be
        grouped by tile and ordered from nearest to farthest inside each tile.
        tile_ranges[t] supplies the half-open [start, end) interval for
        tile t; empty tiles use start == end.

        For each tile, all pixels are evaluated together while Gaussians are
        traversed sequentially. The rasterizer evaluates the packed conic,
        multiplies its exponential falloff by opacity, clamps alpha to
        maximum_alpha, skips contributions below minimum_alpha, and
        composites front-to-back. Pixel traversal stops when transmittance is
        below minimum_transmittance.

        Args:
            image_width: Output image width in pixels.
            image_height: Output image height in pixels.
            tile_ranges: Half-open ranges into all sorted attribute tensors,
                with shape (T, 2) and dtype torch.int64. T must
                equal the number of image tiles for self.tile_size.
            sorted_means_px: Duplicated projected centers with shape (M, 2).
            sorted_covariances_px: Duplicated invertible projected covariances
                with shape (M, 2, 2).
            sorted_colors: Duplicated RGB colors with shape (M, 3).
            sorted_opacities: Duplicated activated opacities with shape
                (M, 1).

        Returns:
            Black-background RGB image with shape
            (3, image_height, image_width). The result uses the device and
            dtype of sorted_means_px.

        Note:
            Uses the Warp rasterizer on CPU and CUDA with float32 attributes.
            Supports first-order PyTorch gradients for the Gaussian attributes.
        """
        # Convert each projected covariance once. The resulting packed conics
        # are aligned with every other duplicated, tile-sorted attribute.
        sorted_conics = invert_covariances_2d(
            covariances_px=sorted_covariances_px,
            validate_values=not sorted_covariances_px.is_cuda,
        )

        return RasterizerFunction.apply(
            image_width,
            image_height,
            self.tile_size,
            tile_ranges,
            sorted_means_px,
            sorted_conics,
            sorted_colors,
            sorted_opacities,
            self.minimum_alpha,
            self.maximum_alpha,
            self.minimum_transmittance,
            self.gaussian_chunk_size,
            self.pixel_batch_size,
        )
