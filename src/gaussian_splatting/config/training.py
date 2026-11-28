from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TrainingConfig:
    """Settings for Gaussian splatting training.

    Each completed warm-up milestone doubles the training resolution until
    images reach the requested base resolution. With prefetch_gpu enabled,
    CUDA training prepares and uploads one training image ahead.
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
    save_interval: int | None = 1_000
    tensorboard: bool = True
    tensorboard_log_dir: Path | None = None
    eval_interval: int = 1_000
    prefetch_gpu: bool = True

    @property
    def tensorboard_root(self) -> Path:
        """Return the directory containing the TensorBoard event runs."""
        if self.tensorboard_log_dir is not None:
            return self.tensorboard_log_dir
        return self.output_path.parent / "tensorboard"

    def __post_init__(self) -> None:
        """Validate the training schedule and loss weight."""
        for name in (
            "iterations",
            "sh_degree_interval",
            "image_downscale",
            "log_interval",
            "eval_interval",
        ):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.save_interval is not None and (
            type(self.save_interval) is not int or self.save_interval <= 0
        ):
            raise ValueError("save_interval must be a positive integer or None")
        if not 0.0 <= self.lambda_dssim <= 1.0:
            raise ValueError("lambda_dssim must be in [0, 1]")
        previous_step = 0
        for step in self.resolution_warmup_steps:
            if type(step) is not int or step <= previous_step:
                raise ValueError("resolution_warmup_steps must increase from zero")
            previous_step = step
