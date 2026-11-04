import torch

from gaussian_splatting.data.camera import Camera
from gaussian_splatting.model.gaussian_splatting_model import GaussianSplattingModel
from gaussian_splatting.renderer.alignment import select_aligned, select_aligned_list
from gaussian_splatting.renderer.alpha_blending import gaussian_falloff_2d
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
from gaussian_splatting.renderer.sorting import (
    sort_gaussians_by_tile_and_depth,
    tile_ranges_from_sorted_ids,
)
from gaussian_splatting.renderer.tiling import (
    prepare_splat_tile_coverage,
    tile_gaussian_pairs_from_coordinates,
)
from gaussian_splatting.utils.tiles import tile_id_to_pixel_coordinates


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
            gaussian_model: Gaussian scene supplying geometry, RGB colors, and
                activated opacities.

        Returns:
            Black-background RGB image with shape
            ``(3, camera.height, camera.width)`` on the model's device and with
            the model's floating-point dtype.

        Raises:
            TypeError: If an intermediate tensor has an unsupported dtype.
            ValueError: If camera/model tensors or an intermediate shape are
                incompatible, non-finite, or otherwise invalid.
        """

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
        _sorted_covariances_px = visible_covariances_px[_sorted_visible_indices]
        _sorted_colors = gaussian_model.evaluate_base_colors()[_sorted_gaussian_indices]
        _sorted_opacities = gaussian_model.opacities[_sorted_gaussian_indices]

        return self.rasterizer(
            image_width=camera.width,
            image_height=camera.height,
            tile_ranges=_tile_ranges,
            sorted_means_px=_sorted_means_px,
            sorted_covariances_px=_sorted_covariances_px,
            sorted_colors=_sorted_colors,
            sorted_opacities=_sorted_opacities,
        )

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
        ``tile_ranges[t]`` supplies the half-open ``[start, end)`` interval for
        tile ``t``; empty tiles use ``start == end``.

        For each tile, all pixels are evaluated together while Gaussians are
        traversed sequentially. The rasterizer evaluates the packed conic,
        multiplies its exponential falloff by opacity, clamps alpha to
        ``maximum_alpha``, skips contributions below ``minimum_alpha``, and
        composites front-to-back. Pixel traversal stops when transmittance is
        below ``minimum_transmittance``.

        Args:
            image_width: Output image width in pixels.
            image_height: Output image height in pixels.
            tile_ranges: Half-open ranges into all sorted attribute tensors,
                with shape ``(T, 2)`` and dtype ``torch.int64``. ``T`` must
                equal the number of image tiles for ``self.tile_size``.
            sorted_means_px: Duplicated projected centers with shape ``(M, 2)``.
            sorted_covariances_px: Duplicated invertible projected covariances
                with shape ``(M, 2, 2)``.
            sorted_colors: Duplicated RGB colors with shape ``(M, 3)``.
            sorted_opacities: Duplicated activated opacities with shape
                ``(M, 1)``.

        Returns:
            Black-background RGB image with shape
            ``(3, image_height, image_width)``. The result uses the device and
            dtype of ``sorted_means_px``.

        Note:
            Float32 CUDA inference uses the cooperative Warp rasterizer.
            CPU, other dtypes, and calls requiring PyTorch gradients use the
            readable PyTorch correctness implementation below.
        """
        # Convert each projected covariance once. The resulting packed conics
        # are aligned with every other duplicated, tile-sorted attribute.
        sorted_conics = invert_covariances_2d(covariances_px=sorted_covariances_px)

        # Preserve the differentiable reference path for training and non-float32
        # inputs. Warp supplies the fused CUDA forward pass for inference.
        attributes = (sorted_means_px, sorted_conics, sorted_colors, sorted_opacities)
        if (
            sorted_means_px.is_cuda
            and all(t.dtype == torch.float32 for t in attributes)
            and not (
                torch.is_grad_enabled() and any(t.requires_grad for t in attributes)
            )
        ):
            from gaussian_splatting.renderer.kernels import rasterize_warp

            return rasterize_warp(
                image_width,
                image_height,
                self.tile_size,
                tile_ranges,
                *attributes,
                self.minimum_alpha,
                self.maximum_alpha,
                self.minimum_transmittance,
                gaussian_chunk_size=self.gaussian_chunk_size,
                pixel_batch_size=self.pixel_batch_size,
            )

        # A zero-initialized canvas implements a fixed black background.
        canvas = sorted_means_px.new_zeros(
            size=(3, image_height, image_width),
        )
        num_tiles = tile_ranges.shape[0]

        for tile_id in range(num_tiles):
            # Select this tile's front-to-back Gaussian interval. Empty tiles
            # retain their zero-valued background pixels.
            start = tile_ranges[tile_id, 0].item()
            end = tile_ranges[tile_id, 1].item()
            if start == end:
                continue

            # Evaluate all pixels in the tile as one small tensor batch. Edge
            # tiles are automatically clipped to the image dimensions.
            pixels_xy = tile_id_to_pixel_coordinates(
                tile_id=tile_id,
                image_width=image_width,
                image_height=image_height,
                tile_size=self.tile_size,
                device=sorted_means_px.device,
            ).to(dtype=sorted_means_px.dtype)
            pixel_count = pixels_xy.shape[0]

            # Accumulate premultiplied color and remaining visibility for each
            # pixel independently. Inactive pixels have saturated and no longer
            # inspect farther Gaussians.
            tile_colors = sorted_colors.new_zeros((pixel_count, 3))
            transmittance = sorted_opacities.new_ones((pixel_count,))
            active = torch.ones(
                (pixel_count,),
                dtype=torch.bool,
                device=sorted_means_px.device,
            )

            for gaussian_index in range(start, end):
                # Evaluate the current Gaussian footprint at every tile pixel.
                power, gaussian_weight = gaussian_falloff_2d(
                    pixels_xy=pixels_xy,
                    mean_px=sorted_means_px[gaussian_index],
                    conic=sorted_conics[gaussian_index],
                )
                opacity = sorted_opacities[gaussian_index].squeeze()
                alpha = torch.clamp_max(
                    opacity * gaussian_weight,
                    self.maximum_alpha,
                )

                # Match the reference acceptance rules: ignore invalid
                # positive powers, negligible alpha, and already-finished
                # pixels.
                eligible = active & (power <= 0.0) & (alpha >= self.minimum_alpha)

                # The reference rasterizer tests the candidate transmittance
                # before blending. A contribution that crosses the saturation
                # threshold terminates that pixel but is not added to its color.
                candidate_transmittance = transmittance * (1.0 - alpha)
                saturates = eligible & (
                    candidate_transmittance < self.minimum_transmittance
                )
                contributes = eligible & ~saturates
                effective_alpha = torch.where(contributes, alpha, 0.0)

                # Front-to-back compositing: C += T * alpha * color.
                tile_colors = (
                    tile_colors
                    + (transmittance * effective_alpha).unsqueeze(1)
                    * sorted_colors[gaussian_index]
                )
                transmittance = torch.where(
                    contributes,
                    candidate_transmittance,
                    transmittance,
                )

                # Pixels that saturated above no longer process farther splats.
                active = active & ~saturates
                if not torch.any(active).item():
                    break

            # Scatter this tile's pixel batch back into the channel-first image.
            pixel_x, pixel_y = pixels_xy.to(dtype=torch.int64).unbind(dim=1)
            canvas[:, pixel_y, pixel_x] = tile_colors.mT

        return canvas
