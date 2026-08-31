import math

import torch

from gaussian_splatting.data.camera import Camera
from gaussian_splatting.utils.tiles import tile_coordinates_to_id


def transform_gaussian_covariances_world_to_camera(
    covariances_w: torch.Tensor,
    rotation_wc: torch.Tensor,
) -> torch.Tensor:
    """Rotate world-space Gaussian covariances into camera space.

    Args:
        covariances_w: World-space covariance matrices with shape ``(N, 3, 3)``.
        rotation_wc: World-to-camera rotation matrix with shape ``(3, 3)``.

    Returns:
        Camera-space covariance matrices with shape ``(N, 3, 3)``.

    Raises:
        TypeError: If an input is not a floating-point tensor.
        ValueError: If an input has an unexpected shape or the inputs do not
            share a device and dtype.
    """
    if not torch.is_floating_point(covariances_w) or not torch.is_floating_point(
        rotation_wc
    ):
        raise TypeError("Projection inputs must have a floating-point dtype")
    if covariances_w.ndim != 3 or covariances_w.shape[1:] != (3, 3):
        raise ValueError(
            "Expected covariances_w shape (N, 3, 3), received "
            f"{tuple(covariances_w.shape)}"
        )
    if rotation_wc.shape != (3, 3):
        raise ValueError(
            f"Expected rotation_wc shape (3, 3), received {tuple(rotation_wc.shape)}"
        )
    if (
        rotation_wc.device != covariances_w.device
        or rotation_wc.dtype != covariances_w.dtype
    ):
        raise ValueError("All inputs must use the same device and dtype")

    return rotation_wc @ covariances_w @ rotation_wc.mT


def project_gaussian_covariances_camera_to_pixels(
    covariances_c: torch.Tensor,
    means_c: torch.Tensor,
    focal_lengths_px: torch.Tensor,
    tan_half_fov: torch.Tensor,
    guard_band_factor: float = 1.3,
    minimum_variance_px: float = 0.3,
) -> torch.Tensor:
    """Project camera-space Gaussian covariances into pixel space.

    This follows the official rasterizer's EWA covariance projection. The
    perspective ratios used by the Jacobian are clamped to a guard band around
    the camera field of view, limiting extreme covariance growth for far
    off-screen Gaussians. An isotropic variance is then added in pixel space to
    ensure a minimum footprint.

    Gaussians must be near-plane culled before calling this function because
    the perspective Jacobian divides by camera-space depth.

    Args:
        covariances_c: Camera-space covariance matrices with shape
            ``(N, 3, 3)``.
        means_c: Camera-space Gaussian centers with shape ``(N, 3)``.
        focal_lengths_px: Focal lengths ``(fx, fy)`` in pixels with shape
            ``(2,)``.
        tan_half_fov: Tangents of the horizontal and vertical half fields of
            view with shape ``(2,)``.
        guard_band_factor: Multiplier applied to ``tan_half_fov``. The official
            implementation uses ``1.3``.
        minimum_variance_px: Isotropic variance added to the two pixel-space
            covariance diagonal entries. The official implementation uses
            ``0.3``.

    Returns:
        Pixel-space covariance matrices with shape ``(N, 2, 2)``.

    Raises:
        TypeError: If a tensor input is not floating point.
        ValueError: If an input has an invalid shape, tensor inputs do not
            share a device and dtype, a depth is non-positive, or a scalar
            control is invalid.
    """
    inputs = (covariances_c, means_c, focal_lengths_px, tan_half_fov)
    if any(not torch.is_floating_point(value) for value in inputs):
        raise TypeError("Projection inputs must have a floating-point dtype")
    if covariances_c.ndim != 3 or covariances_c.shape[1:] != (3, 3):
        raise ValueError(
            "Expected covariances_c shape (N, 3, 3), received "
            f"{tuple(covariances_c.shape)}"
        )
    if means_c.ndim != 2 or means_c.shape[1] != 3:
        raise ValueError(
            f"Expected means_c shape (N, 3), received {tuple(means_c.shape)}"
        )
    if covariances_c.shape[0] != means_c.shape[0]:
        raise ValueError(
            "Covariances and means must have the same batch size; received "
            f"{covariances_c.shape[0]} and {means_c.shape[0]}"
        )
    if focal_lengths_px.shape != (2,):
        raise ValueError(
            "Expected focal_lengths_px shape (2,), received "
            f"{tuple(focal_lengths_px.shape)}"
        )
    if tan_half_fov.shape != (2,):
        raise ValueError(
            f"Expected tan_half_fov shape (2,), received {tuple(tan_half_fov.shape)}"
        )
    if any(
        value.device != covariances_c.device or value.dtype != covariances_c.dtype
        for value in (means_c, focal_lengths_px, tan_half_fov)
    ):
        raise ValueError("All inputs must use the same device and dtype")
    if not torch.all(means_c[:, 2] > 0):
        raise ValueError("means_c depths must be positive after near-plane culling")
    if not math.isfinite(guard_band_factor) or guard_band_factor <= 0.0:
        raise ValueError("guard_band_factor must be greater than zero")
    if not math.isfinite(minimum_variance_px) or minimum_variance_px < 0.0:
        raise ValueError("minimum_variance_px must be non-negative")

    fx, fy = focal_lengths_px
    tan_fovx, tan_fovy = tan_half_fov

    x = means_c[:, 0]
    y = means_c[:, 1]
    z = means_c[:, 2]

    lim_x = guard_band_factor * tan_fovx
    lim_y = guard_band_factor * tan_fovy

    x_over_z = x / z
    y_over_z = y / z

    x_over_z_clamped = x_over_z.clamp(-lim_x, lim_x)
    y_over_z_clamped = y_over_z.clamp(-lim_y, lim_y)

    # The clamped coordinates are used only for constructing the Jacobian.
    x_for_j = x_over_z_clamped * z
    y_for_j = y_over_z_clamped * z

    J = torch.zeros(
        (means_c.shape[0], 2, 3),
        device=means_c.device,
        dtype=means_c.dtype,
    )

    J[:, 0, 0] = fx / z
    J[:, 0, 2] = -(fx * x_for_j) / (z * z)

    J[:, 1, 1] = fy / z
    J[:, 1, 2] = -(fy * y_for_j) / (z * z)

    covariances_px = J @ covariances_c @ J.mT
    identity_px = torch.eye(2, dtype=means_c.dtype, device=means_c.device)
    covariances_px = covariances_px + minimum_variance_px * identity_px

    return covariances_px


def project_gaussian_covariances_world_to_pixels(
    covariances_w: torch.Tensor,
    means_c: torch.Tensor,
    rotation_wc: torch.Tensor,
    focal_lengths_px: torch.Tensor,
    tan_half_fov: torch.Tensor,
    guard_band_factor: float = 1.3,
    minimum_variance_px: float = 0.3,
) -> torch.Tensor:
    """Transform and project world-space Gaussian covariances into pixels.

    The covariances are first rotated into the camera frame and then mapped
    through the guarded local Jacobian of pinhole projection. Finally, the
    configured minimum isotropic pixel variance is added.

    Args:
        covariances_w: World-space covariance matrices with shape ``(N, 3, 3)``.
        means_c: Camera-space Gaussian centers with shape ``(N, 3)``. Each
            center determines the projection Jacobian for the corresponding
            covariance.
        rotation_wc: World-to-camera rotation matrix with shape ``(3, 3)``.
        focal_lengths_px: Focal lengths ``(fx, fy)`` in pixels with shape
            ``(2,)``.
        tan_half_fov: Tangents of the horizontal and vertical half fields of
            view with shape ``(2,)``.
        guard_band_factor: Field-of-view guard-band multiplier.
        minimum_variance_px: Isotropic variance added in pixel space.

    Returns:
        Pixel-space covariance matrices with shape ``(N, 2, 2)``.

    Raises:
        TypeError: If the inputs are not floating-point tensors.
        ValueError: If an input has an unexpected shape, the covariance and
            point batch sizes differ, or the inputs do not share a device and
            dtype.
    """
    covariances_c = transform_gaussian_covariances_world_to_camera(
        covariances_w=covariances_w,
        rotation_wc=rotation_wc,
    )
    return project_gaussian_covariances_camera_to_pixels(
        covariances_c=covariances_c,
        means_c=means_c,
        focal_lengths_px=focal_lengths_px,
        tan_half_fov=tan_half_fov,
        guard_band_factor=guard_band_factor,
        minimum_variance_px=minimum_variance_px,
    )


def transform_gaussian_means_world_to_camera(
    means_w: torch.Tensor,
    camera: Camera,
) -> torch.Tensor:
    """Express world-space Gaussian means in a camera coordinate frame.

    Args:
        means_w: World-space Gaussian centers with shape ``(N, 3)``.
        camera: Camera providing the world-to-camera pose.

    Returns:
        Camera-space Gaussian centers ``means_c`` with shape ``(N, 3)``. The
        final coordinate is signed camera depth.

    Raises:
        ValueError: If ``means_w`` has an invalid shape or does not share the
            camera's device and dtype.
    """
    if means_w.ndim != 2 or means_w.shape[1] != 3:
        raise ValueError(
            f"Expected means_w shape (N, 3), received {tuple(means_w.shape)}"
        )

    return camera.transform_world_points_to_camera(points_w=means_w)


def project_gaussian_means_camera_to_pixels(
    means_c: torch.Tensor,
    camera: Camera,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project camera-space Gaussian means into pixel coordinates.

    Args:
        means_c: Camera-space Gaussian centers with shape ``(N, 3)``.
        camera: Camera providing the pinhole intrinsics.

    Returns:
        A tuple containing pixel-space Gaussian centers ``means_px`` with
        shape ``(N, 2)`` and signed camera depths ``depths_c`` with shape
        ``(N,)``.

    Raises:
        ValueError: If ``means_c`` does not have shape ``(N, 3)``.
    """
    if means_c.ndim != 2 or means_c.shape[1] != 3:
        raise ValueError(
            f"Expected means_c shape (N, 3), received {tuple(means_c.shape)}"
        )

    return camera.project_camera_points_to_pixels(points_c=means_c)


def project_gaussian_means_world_to_pixels(
    means_w: torch.Tensor,
    camera: Camera,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Transform and project world-space Gaussian means into one camera.

    Args:
        means_w: World-space Gaussian centers with shape ``(N, 3)``.
        camera: Camera providing the world-to-camera pose and pinhole
            intrinsics.

    Returns:
        A tuple containing camera-space centers ``means_c`` with shape
        ``(N, 3)``, pixel-space centers ``means_px`` with shape ``(N, 2)``,
        and signed camera depths ``depths_c`` with shape ``(N,)``.

    Raises:
        ValueError: If ``means_w`` has an invalid shape or does not share the
            camera's device and dtype.
    """
    means_c = transform_gaussian_means_world_to_camera(
        means_w=means_w,
        camera=camera,
    )
    means_px, depths_c = project_gaussian_means_camera_to_pixels(
        means_c=means_c,
        camera=camera,
    )
    return means_c, means_px, depths_c


def largest_eigenvalues_2d(covariances_px: torch.Tensor) -> torch.Tensor:
    """Return the largest eigenvalue of each pixel-space covariance matrix.

    Args:
        covariances_px: Symmetric 2D covariance matrices with shape
            ``(..., 2, 2)``.

    Returns:
        The largest eigenvalue of each covariance matrix, with shape ``(...)``.
        Each value represents the variance along the corresponding Gaussian's
        major axis. Its three-standard-deviation radius is
        ``3 * sqrt(eigenvalue)``.

    Raises:
        ValueError: If the final two dimensions of ``covariances_px`` are not
            ``(2, 2)``.
    """
    if covariances_px.ndim < 2 or covariances_px.shape[-2:] != (2, 2):
        raise ValueError(
            "Expected covariances_px shape (..., 2, 2), received "
            f"{tuple(covariances_px.shape)}"
        )

    return torch.linalg.eigvalsh(covariances_px)[..., -1]


def three_sigma_splat_radii_2d(largest_eigenvalue: torch.Tensor) -> torch.Tensor:
    """Calculate integer three-standard-deviation radii for 2D splats.

    Args:
        largest_eigenvalue: Largest eigenvalue of each 2D covariance matrix,
            with shape ``(N,)``. These values are the variances along the
            splats' major axes.

    Returns:
        Splat radii in pixels with shape ``(N,)``. Each radius is rounded up
        so the rasterization bounds contain the full three-standard-deviation
        extent.

    Raises:
        ValueError: If ``largest_eigenvalue`` does not have shape ``(N,)``.
    """
    if largest_eigenvalue.ndim != 1:
        raise ValueError(
            "Expected largest_eigenvalue shape (N,), received "
            f"{tuple(largest_eigenvalue.shape)}"
        )

    return torch.ceil(3.0 * torch.sqrt(largest_eigenvalue))


def splat_bounding_boxes(
    means_px: torch.Tensor,
    splat_radii: torch.Tensor,
) -> torch.Tensor:
    """Return the four corners of each 2D splat's square bounding box.

    Args:
        means_px: Pixel-space splat centers with shape ``(N, 2)``.
        splat_radii: Bounding radii in pixels with shape ``(N,)``.

    Returns:
        Bounding-box corners with shape ``(N, 4, 2)``, ordered as top-left,
        top-right, bottom-left, and bottom-right.

    Raises:
        ValueError: If an input has an invalid shape, the batch sizes differ,
            or the inputs do not share a device and dtype.
    """
    if means_px.ndim != 2 or means_px.shape[1] != 2:
        raise ValueError(
            f"Expected means_px shape (N, 2), received {tuple(means_px.shape)}"
        )
    if splat_radii.ndim != 1:
        raise ValueError(
            f"Expected splat_radii shape (N,), received {tuple(splat_radii.shape)}"
        )
    if means_px.shape[0] != splat_radii.shape[0]:
        raise ValueError(
            "Means and radii must have the same batch size; received "
            f"{means_px.shape[0]} and {splat_radii.shape[0]}"
        )
    if means_px.device != splat_radii.device or means_px.dtype != splat_radii.dtype:
        raise ValueError("means_px and splat_radii must use the same device and dtype")

    corner_directions = means_px.new_tensor(
        [[-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0], [1.0, 1.0]]
    )
    return means_px[:, None, :] + splat_radii[:, None, None] * corner_directions


def splat_tile_coordinates(
    bounding_boxes: torch.Tensor,
    image_width: int,
    image_height: int,
    tile_size: int = 16,
) -> list[torch.Tensor]:
    """Return the image tiles overlapped by each splat bounding box.

    Args:
        bounding_boxes: Splat bounding-box corners with shape ``(N, 4, 2)``.
        image_width: Image width in pixels.
        image_height: Image height in pixels.
        tile_size: Width and height of each square tile in pixels.

    Returns:
        A list containing one integer tensor per splat. Each tensor has shape
        ``(K, 2)`` and stores covered ``(tile_x, tile_y)`` coordinates. ``K``
        may differ between splats; a completely off-screen splat produces an
        empty tensor with shape ``(0, 2)``.

    Raises:
        TypeError: If an image dimension or ``tile_size`` is not an integer.
        ValueError: If ``bounding_boxes`` does not have shape ``(N, 4, 2)`` or
            an image dimension or ``tile_size`` is not positive.
    """
    if bounding_boxes.ndim != 3 or bounding_boxes.shape[1:] != (4, 2):
        raise ValueError(
            "Expected bounding_boxes shape (N, 4, 2), received "
            f"{tuple(bounding_boxes.shape)}"
        )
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
    """Calculate splat radii, bounding boxes, and covered image tiles.

    This composes :func:`three_sigma_splat_radii_2d`,
    :func:`splat_bounding_boxes`, and :func:`splat_tile_coordinates` into the
    tile-coverage stage used before rasterization.

    Args:
        means_px: Pixel-space splat centers with shape ``(N, 2)``.
        largest_eigenvalues: Largest eigenvalue of each projected 2D
            covariance matrix, with shape ``(N,)``.
        image_width: Image width in pixels.
        image_height: Image height in pixels.
        tile_size: Width and height of each square tile in pixels.

    Returns:
        A tuple containing:

        - Integer three-standard-deviation radii with shape ``(N,)``.
        - Bounding-box corners with shape ``(N, 4, 2)``.
        - One ``(K, 2)`` covered-tile coordinate tensor per splat.

    Raises:
        TypeError: If an image dimension or ``tile_size`` is not an integer.
        ValueError: If an input has an invalid shape or value, the splat batch
            sizes differ, or tensor inputs do not share a device and dtype.
    """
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
    """Group Gaussian indices by linear image-tile ID.

    Two-dimensional tile coordinates are converted to row-major tile IDs with
    ``tile_id = tile_y * tile_count_x + tile_x``. Consequently, the returned
    list index is the tile ID and its tensor contains the Gaussians overlapping
    that tile.

    Args:
        gaussian_indices: Original Gaussian indices with shape ``(N,)`` and
            dtype ``torch.int64``.
        tile_coordinates_by_splat: One ``(K, 2)`` integer tensor per Gaussian,
            containing covered ``(tile_x, tile_y)`` coordinates.
        tile_count_x: Number of tile columns in the image.
        tile_count_y: Number of tile rows in the image.

    Returns:
        A list of ``tile_count_x * tile_count_y`` tensors. Entry ``tile_id``
        contains the Gaussian indices covering that tile and has shape ``(M,)``.
        A tile with no overlapping Gaussians has shape ``(0,)``.

    Raises:
        TypeError: If indices or tile coordinates are not ``torch.int64``, the
            tile collection is not a list of tensors, or a tile count is not an
            integer.
        ValueError: If an input shape or batch size is invalid, a tile count is
            not positive, tensor devices differ, or a coordinate lies outside
            the tile grid.
    """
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
