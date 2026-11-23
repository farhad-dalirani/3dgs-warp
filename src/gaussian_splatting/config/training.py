from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TrainingConfig:
    """Settings for fixed-count Gaussian splatting training.

    Each completed warm-up milestone doubles the training resolution until
    images reach the requested base resolution.
    """

    iterations: int = 30_000
    seed: int = 0
    lambda_dssim: float = 0.2
    sh_degree_interval: int = 1_000
    image_downscale: int = 1
    resolution_warmup_steps: tuple[int, ...] = (250, 500)
    output_path: Path = Path("outputs/training/model.pt")
    log_interval: int = 10
    show_progress: bool = True

    def __post_init__(self) -> None:
        """Validate the training schedule and loss weight."""
        for name in (
            "iterations",
            "sh_degree_interval",
            "image_downscale",
            "log_interval",
        ):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not 0.0 <= self.lambda_dssim <= 1.0:
            raise ValueError("lambda_dssim must be in [0, 1]")
        previous_step = 0
        for step in self.resolution_warmup_steps:
            if type(step) is not int or step <= previous_step:
                raise ValueError("resolution_warmup_steps must increase from zero")
            previous_step = step
