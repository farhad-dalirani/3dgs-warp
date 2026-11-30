import math
from dataclasses import dataclass


@dataclass(frozen=True)
class OptimizationConfig:
    """Adam and adaptive density control settings."""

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
    adaptive_density: bool = True
    densify_from_iter: int = 500
    densify_until_iter: int = 15_000
    densification_interval: int = 100
    densify_grad_threshold: float = 0.0002
    percent_dense: float = 0.01
    opacity_reset_interval: int = 3_000
    screen_space_pruning: bool = True
    selective_adam: bool = False
    selective_adam_from_iter: int | None = None

    def __post_init__(self) -> None:
        """Validate the optimizer and density schedules."""
        start = self.selective_adam_from_iter
        if start is not None:
            if type(start) is not int or start < 1:
                raise ValueError("Selective Adam start must be a positive integer")
            if self.selective_adam:
                raise ValueError("Choose either immediate or scheduled Selective Adam")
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
        for name in (
            "position_lr_max_steps",
            "densify_until_iter",
            "densification_interval",
            "opacity_reset_interval",
        ):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.densify_from_iter) is not int or not (
            0 <= self.densify_from_iter < self.densify_until_iter
        ):
            raise ValueError("densify_from_iter must be in [0, densify_until_iter)")
        for name in (
            "adam_epsilon",
            "scene_extent_multiplier",
            "densify_grad_threshold",
            "percent_dense",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
