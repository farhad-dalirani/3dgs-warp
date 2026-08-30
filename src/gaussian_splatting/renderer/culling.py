import math

import torch


class Culling:
    """Select Gaussians that can safely continue through rendering."""

    def __init__(self, near_camera_threshold: float) -> None:
        """Create culling operations with a near-camera threshold.

        Args:
            near_camera_threshold: Minimum accepted positive camera-space depth.

        Raises:
            ValueError: If ``near_camera_threshold`` is not finite and positive.
        """
        if not math.isfinite(near_camera_threshold):
            raise ValueError("near_camera_threshold must be finite")
        if near_camera_threshold <= 0.0:
            raise ValueError("near_camera_threshold must be greater than zero")
        self.near_camera_threshold = near_camera_threshold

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
