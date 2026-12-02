from dataclasses import dataclass

import torch

from gaussian_splatting.data.camera import Camera
from gaussian_splatting.model.gaussian_splatting_model import GaussianSplattingModel
from gaussian_splatting.renderer.alignment import select_aligned
from gaussian_splatting.renderer.culling import Culling
from gaussian_splatting.renderer.footprints import (
    invert_covariances_2d,
    largest_eigenvalues_2d,
    three_sigma_splat_radii_2d,
)
from gaussian_splatting.renderer.projections import (
    ProjectSelectedGaussians,
    ProjectWorldCovariances,
    project_cached_covariances_cuda,
    project_gaussian_covariances_camera_to_pixels,
    project_gaussian_means_camera_to_pixels,
    transform_gaussian_covariances_world_to_camera,
    transform_gaussian_means_world_to_camera,
)
from gaussian_splatting.renderer.rasterizer import RasterizerFunction
from gaussian_splatting.renderer.sorting import (
    pack_tile_depth_keys,
    sort_tile_depth_keys,
    tile_ranges_from_sorted_ids,
)
from gaussian_splatting.renderer.tiling import (
    build_filtered_tile_keys_cuda,
    build_tile_keys_cuda,
    prepare_splat_tile_coverage,
)


@dataclass(frozen=True)
class ScreenSpaceStats:
    """Projected means, radii, and row indices for a training render.

    The density-control rows index the projected tensors and their
    corresponding model rows. Contributing IDs index the model rows with
    surviving tile entries used by rasterization.
    """

    means_px: torch.Tensor
    visible_rows: torch.Tensor
    gaussian_ids: torch.Tensor
    radii_px: torch.Tensor
    contributing_ids: torch.Tensor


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
        *,
        world_covariances: torch.Tensor | None = None,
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

            world_covariances: Optional precomputed (N, 3, 3) covariance for a
                fixed inference model. For training, omit this argument.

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
        image, _, _ = self._render(
            camera,
            gaussian_model,
            collect_stats=False,
            world_covariances=world_covariances,
        )
        return image

    def render_with_stats(
        self, camera: Camera, gaussian_model: GaussianSplattingModel
    ) -> tuple[torch.Tensor, ScreenSpaceStats]:
        """Render RGB and retain projected-mean gradients for density control."""
        image, stats, _ = self._render(camera, gaussian_model, collect_stats=True)
        assert stats is not None
        return image, stats

    def render_with_visibility(
        self, camera: Camera, gaussian_model: GaussianSplattingModel
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Render RGB and return the model rows used by rasterization.

        Args:
            camera: Camera defining the view and image dimensions.
            gaussian_model: Model whose rows are projected and rasterized.

        Returns:
            The rendered RGB tensor and a one-dimensional int64 tensor of
            unique model row IDs with surviving tile entries. The IDs live on
            the model device and can be empty.
        """
        image, _, contributing_ids = self._render(
            camera, gaussian_model, collect_stats=False
        )
        return image, contributing_ids

    def render_tile_region(
        self,
        camera: Camera,
        gaussian_model: GaussianSplattingModel,
        region: tuple[int, int, int, int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Render a tile-aligned rectangle using the original projection.

        Args:
            camera: Full-image camera, including its projection guard band.
            gaussian_model: Gaussian model to rasterize.
            region: Tile-aligned left, top, right, and bottom pixel bounds.
                Right and bottom are exclusive and may end at the image edge.

        Returns:
            Regional RGB tensor and the unique contributing model row IDs.
        """
        left, top, right, bottom = region
        tile = self.tile_size
        if not (
            0 <= left < right <= camera.width
            and 0 <= top < bottom <= camera.height
            and left % tile == 0
            and top % tile == 0
            and (right == camera.width or right % tile == 0)
            and (bottom == camera.height or bottom % tile == 0)
        ):
            raise ValueError("Render region must follow the image tile boundaries")
        image, _, ids = self._render(
            camera, gaussian_model, collect_stats=False, region=region
        )
        return image, ids

    def _render(
        self,
        camera: Camera,
        gaussian_model: GaussianSplattingModel,
        *,
        collect_stats: bool,
        world_covariances: torch.Tensor | None = None,
        region: tuple[int, int, int, int] | None = None,
    ) -> tuple[torch.Tensor, ScreenSpaceStats | None, torch.Tensor]:
        """Share the rendering pipeline with and without training statistics."""
        all_means_w = gaussian_model.means_w
        # CUDA intermediates are produced by the renderer itself. Skip value
        # checks that read device scalars; direct utility calls stay validated.
        validate_values = not all_means_w.is_cuda
        use_cached_covariances = world_covariances is not None

        # Transform Gaussians into camera coordinates.
        all_means_c = transform_gaussian_means_world_to_camera(
            means_w=all_means_w,
            camera=camera,
        )

        # Retain original IDs while filtering the aligned camera-space tensors.
        global_gaussian_indices = self.culling.indices_beyond_near_plane(
            means_c=all_means_c, validate_values=validate_values
        )
        grad_enabled = torch.is_grad_enabled()
        use_fused_projection = (
            all_means_w.is_cuda
            and all_means_w.dtype == torch.float32
            and (
                (grad_enabled and not camera.rotation.requires_grad)
                or (use_cached_covariances and not grad_enabled)
            )
        )
        if use_fused_projection and grad_enabled and not use_cached_covariances:
            (
                visible_covariances_px,
                visible_means_px,
                visible_depths_c,
            ) = ProjectSelectedGaussians.apply(
                gaussian_model.log_scales,
                gaussian_model.quaternions,
                global_gaussian_indices,
                all_means_c,
                camera.rotation,
                camera.focal_length,
                camera.principal_point,
                camera.tan_half_fov,
                self.guard_band_factor,
                self.minimum_variance_px,
            )
        else:
            visible_means_c = all_means_c[global_gaussian_indices]
            # Project the surviving Gaussians into image space.
            visible_means_px, visible_depths_c = (
                project_gaussian_means_camera_to_pixels(
                    means_c=visible_means_c,
                    camera=camera,
                )
            )
            if world_covariances is None and all_means_w.is_cuda and grad_enabled:
                visible_covariances_w = gaussian_model.compute_covariances_w(
                    validate_values=False,
                    gaussian_indices=global_gaussian_indices,
                )
            else:
                if world_covariances is None:
                    world_covariances = gaussian_model.compute_covariances_w(
                        validate_values=validate_values
                    )
                visible_covariances_w = world_covariances[global_gaussian_indices]

            if use_fused_projection:
                project = (
                    ProjectWorldCovariances.apply
                    if grad_enabled
                    else project_cached_covariances_cuda
                )
                visible_covariances_px = project(
                    visible_covariances_w,
                    visible_means_c,
                    camera.rotation,
                    camera.focal_length,
                    camera.tan_half_fov,
                    self.guard_band_factor,
                    self.minimum_variance_px,
                )
            else:
                if use_cached_covariances:
                    projection_covariances = visible_covariances_w
                    projection_rotation = camera.rotation
                else:
                    projection_covariances = (
                        transform_gaussian_covariances_world_to_camera(
                            covariances_w=visible_covariances_w,
                            rotation_wc=camera.rotation,
                        )
                    )
                    projection_rotation = None
                visible_covariances_px = project_gaussian_covariances_camera_to_pixels(
                    covariances_c=projection_covariances,
                    means_c=visible_means_c,
                    focal_lengths_px=camera.focal_length,
                    tan_half_fov=camera.tan_half_fov,
                    guard_band_factor=self.guard_band_factor,
                    minimum_variance_px=self.minimum_variance_px,
                    validate_values=validate_values,
                    rotation_wc=projection_rotation,
                )

        valid_splats = self.culling.invertible_covariance_mask(visible_covariances_px)
        training_path = collect_stats or grad_enabled
        if training_path and not visible_means_px.is_cuda:
            # Keep discarded rows out of the training graph and screen statistics.
            (
                global_gaussian_indices,
                visible_means_px,
                visible_depths_c,
                visible_covariances_px,
            ) = select_aligned(
                valid_splats,
                global_gaussian_indices,
                visible_means_px,
                visible_depths_c,
                visible_covariances_px,
            )
            valid_splats = None

        image_width, image_height = camera.width, camera.height
        if region is not None:
            left, top, right, bottom = region
            image_width, image_height = right - left, bottom - top
            visible_means_px = visible_means_px - visible_means_px.new_tensor(
                (left, top)
            )

        # Calculate each splat's screen bounds and covered image tiles.
        largest_eigenvalues = largest_eigenvalues_2d(visible_covariances_px)
        tile_count_x = (image_width + self.tile_size - 1) // self.tile_size
        tile_count_y = (image_height + self.tile_size - 1) // self.tile_size
        stats_rows = None
        opacities = gaussian_model.opacities
        if visible_means_px.is_cuda and self.minimum_alpha > 0.0:
            radii_px = three_sigma_splat_radii_2d(largest_eigenvalues)
            with torch.no_grad():
                keys, projected_rows, coverage_counts = build_filtered_tile_keys_cuda(
                    visible_means_px,
                    radii_px,
                    visible_depths_c,
                    valid_splats,
                    invert_covariances_2d(
                        visible_covariances_px, validate_values=False
                    ),
                    opacities[global_gaussian_indices],
                    image_width,
                    image_height,
                    self.tile_size,
                    self.minimum_alpha,
                )
            if collect_stats:
                stats_rows = coverage_counts.nonzero(as_tuple=True)[0]
        elif not training_path and visible_means_px.is_cuda:
            radii_px = three_sigma_splat_radii_2d(largest_eigenvalues)
            keys, projected_rows = build_tile_keys_cuda(
                visible_means_px,
                radii_px,
                visible_depths_c,
                valid_splats,
                tile_count_x,
                tile_count_y,
                self.tile_size,
            )
        else:
            radii_px, _, covered_tiles = prepare_splat_tile_coverage(
                means_px=visible_means_px,
                largest_eigenvalues=largest_eigenvalues,
                image_width=image_width,
                image_height=image_height,
                tile_size=self.tile_size,
                valid_splats=valid_splats,
            )
            tile_x, tile_y = covered_tiles.coordinates.unbind(dim=1)
            tile_ids = tile_y * tile_count_x + tile_x
            projected_rows = covered_tiles.splat_indices
            keys = pack_tile_depth_keys(tile_ids, projected_rows, visible_depths_c)

        _sort_order, _sorted_tile_ids = sort_tile_depth_keys(
            keys, tile_count_x * tile_count_y
        )

        # Store each tile's half-open range into the sorted Gaussian-ID array.
        _tile_ranges = tile_ranges_from_sorted_ids(
            sorted_tile_ids=_sorted_tile_ids,
            tile_count=tile_count_x * tile_count_y,
            validate_values=validate_values,
        )

        # Compact to one attribute row per Gaussian with tile coverage.
        contributing_rows, overlap_rows = torch.unique_consecutive(
            projected_rows, return_inverse=True
        )
        contributing_ids = global_gaussian_indices[contributing_rows]
        view_directions_w = all_means_w[contributing_ids] - camera.camera_center
        contributing_colors = gaussian_model.evaluate_colors(
            view_directions_w,
            gaussian_indices=contributing_ids,
            validate_values=validate_values,
        )
        stats = None
        if collect_stats:
            if visible_means_px.requires_grad:
                visible_means_px.retain_grad()
            if stats_rows is None:
                stats_rows = contributing_rows
            stats = ScreenSpaceStats(
                visible_means_px,
                stats_rows,
                global_gaussian_indices[stats_rows],
                radii_px.detach()[stats_rows],
                contributing_ids,
            )

        image = self.rasterizer(
            image_width=image_width,
            image_height=image_height,
            tile_ranges=_tile_ranges,
            sorted_means_px=visible_means_px[contributing_rows],
            sorted_covariances_px=visible_covariances_px[contributing_rows],
            sorted_colors=contributing_colors,
            sorted_opacities=opacities[contributing_ids],
            overlap_ids=overlap_rows[_sort_order].to(torch.int32),
        )
        return image, stats, contributing_ids

    def rasterizer(
        self,
        image_width: int,
        image_height: int,
        tile_ranges: torch.Tensor,
        sorted_means_px: torch.Tensor,
        sorted_covariances_px: torch.Tensor,
        sorted_colors: torch.Tensor,
        sorted_opacities: torch.Tensor,
        *,
        overlap_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Composite tile-sorted projected Gaussians onto a black RGB canvas.

        Overlaps must be grouped by tile and ordered from nearest to farthest
        inside each tile. The optional overlap IDs map them to attribute rows.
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
            tile_ranges: Half-open ranges into the sorted overlaps,
                with shape (T, 2) and dtype torch.int64. T must
                equal the number of image tiles for self.tile_size.
            sorted_means_px: Projected centers with shape (N, 2).
            sorted_covariances_px: Invertible projected covariances with
                shape (N, 2, 2).
            sorted_colors: RGB colors with shape (N, 3).
            sorted_opacities: Activated opacities with shape (N, 1).
            overlap_ids: Optional int32 mapping from sorted overlaps to Gaussian
                attribute rows. Defaults to one row per overlap.

        Returns:
            Black-background RGB image with shape
            (3, image_height, image_width). The result uses the device and
            dtype of sorted_means_px.

        Note:
            Uses the Warp rasterizer on CPU and CUDA with float32 attributes.
            Supports first-order PyTorch gradients for the Gaussian attributes.
        """
        # Invert each attribute row once, before the Warp tile lookups.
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
            overlap_ids,
        )
