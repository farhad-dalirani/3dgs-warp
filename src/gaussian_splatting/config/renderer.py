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
        tile_size: Width and height of each square rasterization tile in pixels.
        gaussian_chunk_size: Gaussians evaluated per Warp batch.
        pixel_batch_size: Pixels per Warp batch and threads per CUDA block.
        cache_world_covariance: Reuse world-space covariance across inference views.
        minimum_alpha: Smallest alpha contribution retained during
            rasterization. Smaller contributions are skipped.
        maximum_alpha: Largest alpha contribution used during rasterization.
            Larger contributions are clamped to this value.
        minimum_transmittance: Pixel traversal stops before a contribution
            that would reduce transmittance below this value.
    """

    near_camera_threshold: float = 0.2
    guard_band_factor: float = 1.3
    minimum_variance_px: float = 0.3
    determinant_epsilon: float = 1e-8
    tile_size: int = 16
    minimum_alpha: float = 1.0 / 255.0
    maximum_alpha: float = 0.99
    minimum_transmittance: float = 1e-4
    gaussian_chunk_size: int = 32
    pixel_batch_size: int = 16 * 16
    cache_world_covariance: bool = True

    def __post_init__(self) -> None:
        for name in ("gaussian_chunk_size", "pixel_batch_size"):
            value = getattr(self, name)
            if type(value) is not int:
                raise TypeError(f"{name} must be an integer")
            if value <= 0:
                raise ValueError(f"{name} must be greater than zero")
        if self.pixel_batch_size > 1024:
            raise ValueError("pixel_batch_size must not exceed 1024 threads")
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
        if type(self.tile_size) is not int:
            raise TypeError("tile_size must be an integer")
        if self.tile_size <= 0:
            raise ValueError("tile_size must be greater than zero")
        if not math.isfinite(self.minimum_alpha):
            raise ValueError("minimum_alpha must be finite")
        if not 0.0 <= self.minimum_alpha <= 1.0:
            raise ValueError("minimum_alpha must be in the range [0, 1]")
        if not math.isfinite(self.maximum_alpha):
            raise ValueError("maximum_alpha must be finite")
        if not 0.0 <= self.maximum_alpha <= 1.0:
            raise ValueError("maximum_alpha must be in the range [0, 1]")
        if self.minimum_alpha > self.maximum_alpha:
            raise ValueError("minimum_alpha must not exceed maximum_alpha")
        if not math.isfinite(self.minimum_transmittance):
            raise ValueError("minimum_transmittance must be finite")
        if not 0.0 <= self.minimum_transmittance <= 1.0:
            raise ValueError("minimum_transmittance must be in the range [0, 1]")
