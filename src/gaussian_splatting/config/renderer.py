import math
from dataclasses import dataclass


@dataclass(frozen=True)
class RendererConfig:
    """Controls shared by Gaussian renderer implementations.

    Attributes:
        near_camera_threshold: Minimum accepted positive camera-space depth.
            Gaussians at or below this depth are culled before projection.
    """

    near_camera_threshold: float = 0.2

    def __post_init__(self) -> None:
        if not math.isfinite(self.near_camera_threshold):
            raise ValueError("near_camera_threshold must be finite")
        if self.near_camera_threshold <= 0.0:
            raise ValueError("near_camera_threshold must be greater than zero")
