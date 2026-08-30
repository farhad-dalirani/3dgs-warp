import math

import torch


class Culling:
    """Select Gaussians that can safely continue through rendering."""

    def __init__(
        self,
        near_camera_threshold: float,
        determinant_epsilon: float,
    ) -> None:
        """Create culling operations with a near-camera threshold.

        Args:
            near_camera_threshold: Minimum accepted positive camera-space depth.
            determinant_epsilon: Smallest accepted projected covariance
                determinant.

        Raises:
            ValueError: If ``near_camera_threshold`` is not finite and positive.
        """
        if not math.isfinite(near_camera_threshold):
            raise ValueError("near_camera_threshold must be finite")
        if near_camera_threshold <= 0.0:
            raise ValueError("near_camera_threshold must be greater than zero")
        if not math.isfinite(determinant_epsilon):
            raise ValueError("determinant_epsilon must be finite")
        if determinant_epsilon < 0.0:
            raise ValueError("determinant_epsilon must be non-negative")
        self.near_camera_threshold = near_camera_threshold
        self.determinant_epsilon = determinant_epsilon

    def indices_beyond_near_plane(self, means_c: torch.Tensor) -> torch.Tensor:
        """Return indices of Gaussians beyond the camera near plane.

        A Gaussian survives when its signed camera-space depth is strictly
        greater than ``near_camera_threshold``. Points at the threshold,
        behind the camera, or too close to it are excluded before perspective
        division.

        Args:
            means_c: Camera-space Gaussian centers ``(x, y, z)`` with shape
                ``(N, 3)``.

        Returns:
            Indices of surviving Gaussians with shape ``(M,)`` and dtype
            ``torch.int64``, in their original order.

        Raises:
            TypeError: If ``means_c`` is not a floating-point tensor.
            ValueError: If ``means_c`` does not have shape ``(N, 3)`` or
                contains a non-finite value.
        """
        if not torch.is_floating_point(means_c):
            raise TypeError("means_c must have a floating-point dtype")
        if means_c.ndim != 2 or means_c.shape[1] != 3:
            raise ValueError(
                f"Expected means_c shape (N, 3), received {tuple(means_c.shape)}"
            )
        if not torch.isfinite(means_c).all():
            raise ValueError("means_c must contain only finite values")

        depths_c = means_c[:, 2]
        return torch.where(depths_c > self.near_camera_threshold)[0]

    def indices_with_invertible_covariances(
        self,
        gaussian_indices: torch.Tensor,
        covariances_px: torch.Tensor,
    ) -> torch.Tensor:
        """Return original indices whose projected covariances are invertible.

        Args:
            gaussian_indices: Indices into the original, unfiltered Gaussian
                batch, with shape ``(N,)`` and dtype ``torch.int64``. Entry
                ``gaussian_indices[i]`` identifies the Gaussian represented by
                ``covariances_px[i]``. This can be the output of an earlier
                culling stage such as ``indices_beyond_near_plane``.
            covariances_px: Pixel-space covariance matrices corresponding
                one-to-one with ``gaussian_indices``, with shape ``(N, 2, 2)``.
        Returns:
            The subset of ``gaussian_indices`` with finite determinants strictly
            greater than the configured ``determinant_epsilon``, preserving
            input order.

        Raises:
            TypeError: If indices are not ``torch.int64`` or covariances are not
                floating point.
            ValueError: If input shapes, batch sizes, or devices do not match.
        """
        if gaussian_indices.dtype != torch.int64:
            raise TypeError("gaussian_indices must have dtype torch.int64")
        if not torch.is_floating_point(covariances_px):
            raise TypeError("covariances_px must have a floating-point dtype")
        if gaussian_indices.ndim != 1:
            raise ValueError(
                "Expected gaussian_indices shape (N,), received "
                f"{tuple(gaussian_indices.shape)}"
            )
        if covariances_px.ndim != 3 or covariances_px.shape[1:] != (2, 2):
            raise ValueError(
                "Expected covariances_px shape (N, 2, 2), received "
                f"{tuple(covariances_px.shape)}"
            )
        if gaussian_indices.shape[0] != covariances_px.shape[0]:
            raise ValueError(
                "Indices and covariances must have the same batch size; received "
                f"{gaussian_indices.shape[0]} and {covariances_px.shape[0]}"
            )
        if gaussian_indices.device != covariances_px.device:
            raise ValueError("Indices and covariances must use the same device")
        determinants = (
            covariances_px[:, 0, 0] * covariances_px[:, 1, 1]
            - covariances_px[:, 0, 1] * covariances_px[:, 1, 0]
        )
        valid = torch.isfinite(determinants) & (determinants > self.determinant_epsilon)
        return gaussian_indices[valid]
