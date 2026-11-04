import torch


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

    variance_x = covariances_px[..., 0, 0]
    variance_y = covariances_px[..., 1, 1]
    covariance_xy = covariances_px[..., 0, 1]

    # Closed form for a symmetric 2x2 matrix. Besides requiring fewer
    # operations
    eigenvalue_gap = torch.hypot(
        variance_x - variance_y,
        2.0 * covariance_xy,
    )
    return 0.5 * (variance_x + variance_y + eigenvalue_gap)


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


def invert_covariances_2d(
    covariances_px: torch.Tensor,
    *,
    validate_values: bool = True,
) -> torch.Tensor:
    """Convert symmetric pixel-space covariances into packed conics.

    Args:
        validate_values: Check tensor values, requiring CUDA synchronization.
            Set False only for trusted inputs; shape and dtype checks remain.
        covariances_px: Invertible symmetric covariance matrices with shape
            ``(N, 2, 2)``.

    Returns:
        Packed inverse-covariance coefficients with shape ``(N, 3)``. Each row
        contains ``(A, B, C)`` representing the conic matrix
        ``[[A, B], [B, C]]``.

    Raises:
        TypeError: If ``covariances_px`` is not floating point.
        ValueError: If the input shape is invalid or a covariance has a
            non-finite or zero determinant.
    """
    if not torch.is_floating_point(covariances_px):
        raise TypeError("covariances_px must have a floating-point dtype")
    if covariances_px.ndim != 3 or covariances_px.shape[1:] != (2, 2):
        raise ValueError(
            "Expected covariances_px shape (N, 2, 2), received "
            f"{tuple(covariances_px.shape)}"
        )

    variance_x = covariances_px[:, 0, 0]
    covariance_xy = covariances_px[:, 0, 1]
    variance_y = covariances_px[:, 1, 1]
    determinant = variance_x * variance_y - covariance_xy.square()
    if (
        validate_values
        and torch.any(~torch.isfinite(determinant) | (determinant == 0)).item()
    ):
        raise ValueError("Covariance determinants must be finite and nonzero")

    inverse_determinant = determinant.reciprocal()
    return torch.stack(
        (
            variance_y * inverse_determinant,
            -covariance_xy * inverse_determinant,
            variance_x * inverse_determinant,
        ),
        dim=1,
    )
