import torch

from gaussian_splatting.config import GaussianSplattingModelConfig
from gaussian_splatting.model.gaussian_splatting_model import GaussianSplattingModel


def create_gaussian_splatting_model(
    initial_pointcloud: tuple[torch.Tensor, torch.Tensor],
    config: GaussianSplattingModelConfig | None = None,
) -> GaussianSplattingModel:
    """Create a Gaussian model on the device selected by configuration.

    The point cloud is moved before model construction so nearest-neighbor
    scale initialization runs on the selected device.

    Args:
        initial_pointcloud: CPU or CUDA XYZ positions and normalized RGB colors,
            each with shape (N, 3).
        config: Model initialization and device configuration. Defaults to
            GaussianSplattingModelConfig().

    Returns:
        Initialized Gaussian model on the resolved device.

    Raises:
        RuntimeError: If a CUDA device is requested but CUDA is unavailable.
    """
    config = config or GaussianSplattingModelConfig()
    device = _resolve_device(config.device)
    xyz, colors = initial_pointcloud
    pointcloud_on_device = xyz.to(device), colors.to(device)
    return GaussianSplattingModel(
        initial_pointcloud=pointcloud_on_device,
        initial_opacity=config.initial_opacity,
        max_sh_degree=config.max_sh_degree,
    )


def _resolve_device(configured_device: str) -> torch.device:
    """Resolve auto or an explicit configured PyTorch device."""
    if configured_device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    device = torch.device(configured_device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested for the model but is unavailable")
    return device
