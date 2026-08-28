import torch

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
