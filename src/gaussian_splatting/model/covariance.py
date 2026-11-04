import torch

from gaussian_splatting.utils.geometry import quaternion_to_rotation_matrix


def build_covariance(
    scales: torch.Tensor,
    qvec: torch.Tensor,
    *,
    validate_values: bool = True,
) -> torch.Tensor:
    """Build 3D covariance matrices from scales and quaternions.

    Args:
        validate_values: Check tensor values, requiring CUDA synchronization.
            Set False only for trusted inputs; shape and dtype checks remain.
        scales: Axis scales with shape ``(..., 3)``.
        qvec: Quaternions with shape ``(..., 4)`` in
            ``(qw, qx, qy, qz)`` order.

    Returns:
        Covariance matrices with shape ``(..., 3, 3)``.
    """
    if not torch.is_floating_point(scales):
        raise TypeError("Scales must have a floating-point dtype")
    if scales.ndim == 0 or scales.shape[-1] != 3:
        raise ValueError(
            f"Expected scales shape (..., 3), received {tuple(scales.shape)}"
        )

    if not torch.is_floating_point(qvec):
        raise TypeError("Quaternions must have a floating-point dtype")
    if qvec.ndim == 0 or qvec.shape[-1] != 4:
        raise ValueError(
            f"Expected quaternion shape (..., 4), received {tuple(qvec.shape)}"
        )

    if scales.shape[:-1] != qvec.shape[:-1]:
        raise ValueError(
            "Scales and quaternions must have matching batch dimensions; "
            f"received {tuple(scales.shape)} and {tuple(qvec.shape)}"
        )

    if scales.device != qvec.device or scales.dtype != qvec.dtype:
        raise ValueError("Scales and quaternions must use the same device and dtype")

    rotation = quaternion_to_rotation_matrix(qvec, validate_values=validate_values)

    # L = R @ diag(scales), implemented by scaling columns of R.
    transform = rotation * scales.unsqueeze(-2)

    # Covariance = L L.T = R diag(scales ^ 2) R.T
    return transform @ transform.mT


def build_covariance_from_parameters(
    log_scales: torch.Tensor,
    qvec: torch.Tensor,
    *,
    validate_values: bool = True,
) -> torch.Tensor:
    """Build covariance from unconstrained logarithmic scale parameters.

    Gaussian scales are optimized in log space so they can take any real
    value while their activated geometric scales remain strictly positive.

    Args:
        validate_values: Check tensor values, requiring CUDA synchronization.
            Set False only for trusted inputs; shape and dtype checks remain.
        log_scales: Unconstrained logarithmic axis scales with shape
            ``(..., 3)``.
        qvec: Quaternions with shape ``(..., 4)`` in
            ``(qw, qx, qy, qz)`` order.

    Returns:
        Covariance matrices with shape ``(..., 3, 3)``.
    """
    scales = torch.exp(log_scales)
    return build_covariance(scales=scales, qvec=qvec, validate_values=validate_values)
