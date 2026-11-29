"""Evaluate the training model on held-out COLMAP views."""

from collections.abc import Callable

import torch

from gaussian_splatting.config import TrainingConfig
from gaussian_splatting.data import ColmapDataset
from gaussian_splatting.model import GaussianSplattingModel
from gaussian_splatting.renderer.renderer import Renderer
from gaussian_splatting.training.losses import reconstruction_loss_and_ssim
from gaussian_splatting.training.samples import resize_sample


@torch.no_grad()
def evaluate_test_views(
    dataset: ColmapDataset,
    model: GaussianSplattingModel,
    renderer: Renderer,
    config: TrainingConfig,
    should_stop: Callable[[], bool] | None,
) -> tuple[float, float, float] | None:
    """Average reconstruction loss, PSNR, and SSIM at the fixed base resolution.

    Render in evaluation mode with gradients disabled. Return the model to
    training mode when evaluation finishes or stops early.

    Args:
        dataset: Scene with a nonempty held-out split.
        model: Model at the end of the latest training update.
        renderer: Renderer used for training and evaluation.
        config: Base image downscale and D-SSIM weight.
        should_stop: Optional check before starting each held-out view.

    Returns:
        Mean per-view reconstruction loss, PSNR in dB, and SSIM, or None
        if evaluation was interrupted.
    """
    loss_sum = model.means.new_zeros(())
    psnr_sum = torch.zeros_like(loss_sum)
    ssim_sum = torch.zeros_like(loss_sum)
    model.eval()
    try:
        for image_id in dataset.test_image_ids:
            if should_stop is not None and should_stop():
                return None
            sample = resize_sample(
                dataset.get_by_image_id(image_id), config.image_downscale
            ).to(device=model.device, dtype=model.dtype)
            prediction = renderer.render(sample.camera, model)
            loss, ssim = reconstruction_loss_and_ssim(
                sample.pixels.unsqueeze(0), prediction.unsqueeze(0), config.lambda_dssim
            )
            loss_sum += loss
            ssim_sum += ssim
            mse = (prediction - sample.pixels).square().mean()
            psnr_sum += -10.0 * mse.clamp_min(1e-12).log10()
    finally:
        model.train()
    count = len(dataset.test_image_ids)
    return loss_sum.item() / count, psnr_sum.item() / count, ssim_sum.item() / count
