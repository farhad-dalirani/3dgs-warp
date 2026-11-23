"""Render trained Gaussian models as display-ready RGB images."""

import numpy as np
import torch

from gaussian_splatting.data.camera import Camera
from gaussian_splatting.model import GaussianSplattingModel
from gaussian_splatting.renderer.renderer import Renderer


@torch.no_grad()
def render_rgb(
    model: GaussianSplattingModel, renderer: Renderer, camera: Camera
) -> np.ndarray:
    """Render a camera as a CPU array of RGB bytes.

    Args:
        model: Trained model on its rendering device.
        renderer: Renderer used to synthesize the image.
        camera: Pinhole camera specifying the pose and image grid.

    Returns:
        RGB array with shape (height, width, 3) and dtype uint8.
    """
    view = camera.to(device=model.device, dtype=model.dtype)
    image = renderer.render(view, model)
    return (
        image.clamp(0, 1)
        .mul(255)
        .round()
        .to(torch.uint8)
        .permute(1, 2, 0)
        .contiguous()
        .cpu()
        .numpy()
    )
