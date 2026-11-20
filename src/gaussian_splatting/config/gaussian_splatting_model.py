from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class GaussianSplattingModelConfig:
    """Configuration for Gaussian model parameter initialization."""

    initial_opacity: float = 0.1
    device: str = "auto"
    max_sh_degree: int = 3

    def __post_init__(self) -> None:
        if not 0.0 < self.initial_opacity < 1.0:
            raise ValueError("initial_opacity must be between 0 and 1")
        if self.device != "auto":
            try:
                torch.device(self.device)
            except RuntimeError as error:
                raise ValueError(f"Invalid model device: {self.device}") from error
