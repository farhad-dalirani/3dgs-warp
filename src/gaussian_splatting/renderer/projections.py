import torch

from gaussian_splatting.data.camera import Camera
from gaussian_splatting.utils.geometry import compute_camera_to_pixel_jacobian


def project_covariance_to_2d(
    covariance_3d_w: torch.Tensor,
    points_c: torch.Tensor,
    rotation_wc: torch.Tensor,
    focal_length: torch.Tensor,
) -> torch.Tensor:
    """Project world-space 3D covariances into pixel space.

    The covariances are first rotated into the camera frame and then mapped
    through the local Jacobian of pinhole projection:
    ``covariance_2d = J R_wc covariance_3d_w R_wc.T J.T``.

    Args:
        covariance_3d_w: World-space covariance matrices with shape
            ``(N, 3, 3)``.
        points_c: Camera-space Gaussian centers with shape ``(N, 3)``. Each
            center determines the projection Jacobian for the corresponding
            covariance.
        rotation_wc: World-to-camera rotation matrix with shape ``(3, 3)``.
        focal_length: Focal lengths ``(fx, fy)`` in pixels with shape ``(2,)``.

    Returns:
        Pixel-space covariance matrices with shape ``(N, 2, 2)``.

    Raises:
        TypeError: If the inputs are not floating-point tensors.
        ValueError: If an input has an unexpected shape, the covariance and
            point batch sizes differ, or the inputs do not share a device and
            dtype.
    """
    if not torch.is_floating_point(covariance_3d_w):
        raise TypeError("Projection inputs must have a floating-point dtype")
    if covariance_3d_w.ndim != 3 or covariance_3d_w.shape[1:] != (3, 3):
        raise ValueError(
            "Expected covariance_3d_w shape (N, 3, 3), received "
            f"{tuple(covariance_3d_w.shape)}"
        )
    if points_c.ndim != 2 or points_c.shape[1] != 3:
        raise ValueError(
            f"Expected points_c shape (N, 3), received {tuple(points_c.shape)}"
        )
    if covariance_3d_w.shape[0] != points_c.shape[0]:
        raise ValueError(
            "Covariances and points must have the same batch size; received "
            f"{covariance_3d_w.shape[0]} and {points_c.shape[0]}"
        )
    if rotation_wc.shape != (3, 3):
        raise ValueError(
            f"Expected rotation_wc shape (3, 3), received {tuple(rotation_wc.shape)}"
        )
    if focal_length.shape != (2,):
        raise ValueError(
            f"Expected focal_length shape (2,), received {tuple(focal_length.shape)}"
        )

    inputs = (points_c, rotation_wc, focal_length)
    if any(not torch.is_floating_point(value) for value in inputs):
        raise TypeError("Projection inputs must have a floating-point dtype")
    if any(
        value.device != covariance_3d_w.device or value.dtype != covariance_3d_w.dtype
        for value in inputs
    ):
        raise ValueError("All inputs must use the same device and dtype")

    covariance_3d_c = rotation_wc @ covariance_3d_w @ rotation_wc.mT

    jacobian = compute_camera_to_pixel_jacobian(
        points_c=points_c,
        focal_length=focal_length,
    )

    return jacobian @ covariance_3d_c @ jacobian.mT


def transform_gaussian_means_to_camera(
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


def project_gaussian_means_to_pixels(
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


def project_gaussian_means(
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
    means_c = transform_gaussian_means_to_camera(
        means_w=means_w,
        camera=camera,
    )
    means_px, depths_c = project_gaussian_means_to_pixels(
        means_c=means_c,
        camera=camera,
    )
    return means_c, means_px, depths_c
