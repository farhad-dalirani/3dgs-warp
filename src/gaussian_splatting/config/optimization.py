import math
from dataclasses import dataclass


@dataclass(frozen=True)
class OptimizationConfig:
    """
    Adam optimizer settings
    """

    position_lr_init: float = 0.00016
    position_lr_final: float = 0.0000016
    position_lr_max_steps: int = 30_000
    sh_dc_lr: float = 0.0025
    sh_rest_lr: float = 0.000125
    opacity_lr: float = 0.05
    scaling_lr: float = 0.005
    rotation_lr: float = 0.001
    adam_epsilon: float = 1e-15
    scene_extent_multiplier: float = 1.1

    def __post_init__(self) -> None:
        """Validate the learning rates and schedule."""
        for name in (
            "position_lr_init",
            "position_lr_final",
            "sh_dc_lr",
            "sh_rest_lr",
            "opacity_lr",
            "scaling_lr",
            "rotation_lr",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if (self.position_lr_init == 0.0) != (self.position_lr_final == 0.0):
            raise ValueError("Position learning rates must both be positive or zero")
        if (
            type(self.position_lr_max_steps) is not int
            or self.position_lr_max_steps <= 0
        ):
            raise ValueError("position_lr_max_steps must be a positive integer")
        for name in ("adam_epsilon", "scene_extent_multiplier"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
