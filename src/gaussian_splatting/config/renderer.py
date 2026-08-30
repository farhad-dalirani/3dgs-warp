import math
from dataclasses import dataclass


@dataclass(frozen=True)
class RendererConfig:
    """Controls shared by Gaussian renderer implementations.

    Attributes:
        near_camera_threshold: Minimum accepted positive camera-space depth.
            Gaussians at or below this depth are culled before projection.
        guard_band_factor: Multiplier applied to the tangent of each camera
            half field of view when clamping the covariance Jacobian.
        minimum_variance_px: Isotropic variance added to projected covariance
            diagonals to guarantee a minimum pixel-space footprint.
        determinant_epsilon: Smallest accepted projected covariance
            determinant before conic inversion.
    """

    near_camera_threshold: float = 0.2
    guard_band_factor: float = 1.3
    minimum_variance_px: float = 0.3
    determinant_epsilon: float = 1e-8

    def __post_init__(self) -> None:
        if not math.isfinite(self.near_camera_threshold):
            raise ValueError("near_camera_threshold must be finite")
        if self.near_camera_threshold <= 0.0:
            raise ValueError("near_camera_threshold must be greater than zero")
        if not math.isfinite(self.guard_band_factor):
            raise ValueError("guard_band_factor must be finite")
        if self.guard_band_factor <= 0.0:
            raise ValueError("guard_band_factor must be greater than zero")
        if not math.isfinite(self.minimum_variance_px):
            raise ValueError("minimum_variance_px must be finite")
        if self.minimum_variance_px < 0.0:
            raise ValueError("minimum_variance_px must be non-negative")
        if not math.isfinite(self.determinant_epsilon):
            raise ValueError("determinant_epsilon must be finite")
        if self.determinant_epsilon < 0.0:
            raise ValueError("determinant_epsilon must be non-negative")
