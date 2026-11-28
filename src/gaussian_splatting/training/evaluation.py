"""Evaluate the training model on held-out COLMAP views."""

from collections.abc import Callable

import torch

from gaussian_splatting.config import TrainingConfig
from gaussian_splatting.data import ColmapDataset
from gaussian_splatting.model import GaussianSplattingModel
from gaussian_splatting.renderer.renderer import Renderer
from gaussian_splatting.training.losses import l1_dssim_loss
from gaussian_splatting.training.samples import resize_sample


@torch.no_grad()
def evaluate_test_views(
    dataset: ColmapDataset,
    model: GaussianSplattingModel,
    renderer: Renderer,
    config: TrainingConfig,
    should_stop: Callable[[], bool] | None,
) -> tuple[float, float] | None:
    """Average reconstruction loss and PSNR at the fixed base resolution.

    Render in evaluation mode with gradients disabled. Return the model to
    training mode when evaluation finishes or stops early.

    Args:
        dataset: Scene with a nonempty held-out split.
        model: Model at the end of the latest training update.
        renderer: Renderer used for training and evaluation.
        config: Base image downscale and D-SSIM weight.
        should_stop: Optional check before starting each held-out view.

    Returns:
        Mean per-view reconstruction loss and PSNR in dB, or None if
        evaluation was interrupted.
    """
    loss_sum = model.means.new_zeros(())
    psnr_sum = torch.zeros_like(loss_sum)
    model.eval()
    try:
        for image_id in dataset.test_image_ids:
            if should_stop is not None and should_stop():
                return None
            sample = resize_sample(
                dataset.get_by_image_id(image_id), config.image_downscale
            ).to(device=model.device, dtype=model.dtype)
            prediction = renderer.render(sample.camera, model)
            loss_sum += l1_dssim_loss(sample.pixels, prediction, config.lambda_dssim)
            mse = (prediction - sample.pixels).square().mean()
            psnr_sum += -10.0 * mse.clamp_min(1e-12).log10()
    finally:
        model.train()
    count = len(dataset.test_image_ids)
    return loss_sum.item() / count, psnr_sum.item() / count
