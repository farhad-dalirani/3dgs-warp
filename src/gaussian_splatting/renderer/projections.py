import torch

from gaussian_splatting.data.camera import Camera
from gaussian_splatting.utils.geometry import compute_camera_to_pixel_jacobian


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
) -> torch.Tensor:
    """Project camera-space Gaussian covariances into pixel space.

    Args:
        covariances_c: Camera-space covariance matrices with shape
            ``(N, 3, 3)``.
        means_c: Camera-space Gaussian centers with shape ``(N, 3)``. Each
            center determines the local projection Jacobian.
        focal_lengths_px: Focal lengths ``(fx, fy)`` in pixels with shape
            ``(2,)``.

    Returns:
        Pixel-space covariance matrices with shape ``(N, 2, 2)``.

    Raises:
        TypeError: If an input is not a floating-point tensor.
        ValueError: If an input has an unexpected shape, the covariance and
            mean batch sizes differ, or the inputs do not share a device and
            dtype.
    """
    inputs = (covariances_c, means_c, focal_lengths_px)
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
    if any(
        value.device != covariances_c.device or value.dtype != covariances_c.dtype
        for value in (means_c, focal_lengths_px)
    ):
        raise ValueError("All inputs must use the same device and dtype")

    jacobian = compute_camera_to_pixel_jacobian(
        points_c=means_c,
        focal_length=focal_lengths_px,
    )
    return jacobian @ covariances_c @ jacobian.mT


def project_gaussian_covariances_world_to_pixels(
    covariances_w: torch.Tensor,
    means_c: torch.Tensor,
    rotation_wc: torch.Tensor,
    focal_lengths_px: torch.Tensor,
) -> torch.Tensor:
    """Transform and project world-space Gaussian covariances into pixels.

    The covariances are first rotated into the camera frame and then mapped
    through the local Jacobian of pinhole projection:
    ``covariances_px = J R_wc covariances_w R_wc.T J.T``.

    Args:
        covariances_w: World-space covariance matrices with shape ``(N, 3, 3)``.
        means_c: Camera-space Gaussian centers with shape ``(N, 3)``. Each
            center determines the projection Jacobian for the corresponding
            covariance.
        rotation_wc: World-to-camera rotation matrix with shape ``(3, 3)``.
        focal_lengths_px: Focal lengths ``(fx, fy)`` in pixels with shape
            ``(2,)``.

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
