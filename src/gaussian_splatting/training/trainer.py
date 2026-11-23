from bisect import bisect_right
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import replace
from tempfile import mkdtemp

import torch
from torch.nn.functional import interpolate
from tqdm import tqdm

from gaussian_splatting.config import OptimizationConfig, TrainingConfig
from gaussian_splatting.data import ColmapDataset, DatasetSample
from gaussian_splatting.model import GaussianSplattingModel
from gaussian_splatting.renderer.renderer import Renderer
from gaussian_splatting.training.densification import (
    DensityStatistics,
    densify_and_prune,
)
from gaussian_splatting.training.losses import l1_dssim_loss
from gaussian_splatting.training.optimization import (
    compute_scene_extent,
    create_optimizer,
    position_learning_rate,
)
from gaussian_splatting.training.optimizer_state import reset_opacity


def train(
    dataset: ColmapDataset,
    model: GaussianSplattingModel,
    renderer: Renderer,
    config: TrainingConfig,
    optimization_config: OptimizationConfig,
    *,
    should_stop: Callable[[], bool] | None = None,
    on_iteration_end: Callable[[int], None] | None = None,
) -> int:
    """Fit the model in place using one shuffled training view per iteration.

    Args:
        dataset: COLMAP scene providing cameras and target images.
        model: Initialized Gaussian parameters to optimize.
        renderer: Differentiable renderer for the training views.
        config: Iteration, image resolution, loss, and logging settings.
        optimization_config: Adam, position learning-rate, and density settings.
        should_stop: Optional check for a request to stop between updates.
        on_iteration_end: Optional callback after each full training update.

    Returns:
        Number of completed training iterations.

    Raises:
        ValueError: If the training split is empty.
    """
    image_ids = dataset.train_image_ids
    if not image_ids:
        raise ValueError("Training requires at least one registered training view")

    model.train()
    scene_extent = compute_scene_extent(
        dataset, optimization_config.scene_extent_multiplier
    )
    optimizer = create_optimizer(model, optimization_config, scene_extent)
    position_group = next(
        group for group in optimizer.param_groups if group["name"] == "means"
    )
    generator = torch.Generator(device="cpu").manual_seed(config.seed)
    view_queue: list[int] = []
    density_stats = None
    if optimization_config.adaptive_density:
        density_stats = DensityStatistics(model)
        split_generator = torch.Generator(device=model.device).manual_seed(config.seed)

    completed_steps = 0
    with ExitStack() as stack:
        writer = None
        if config.tensorboard:
            from torch.utils.tensorboard import SummaryWriter

            log_root = config.tensorboard_root
            log_root.mkdir(parents=True, exist_ok=True)
            run_dir = mkdtemp(prefix="run-", dir=log_root)
            writer = stack.enter_context(SummaryWriter(run_dir, flush_secs=10))
        progress = stack.enter_context(
            tqdm(
                range(1, config.iterations + 1),
                desc="Training",
                unit="step",
                disable=not config.show_progress,
            )
        )
        for iteration in progress:
            if should_stop is not None and should_stop():
                break
            if not view_queue:
                view_queue = torch.randperm(
                    len(image_ids), generator=generator, device="cpu"
                ).tolist()

            completed_stages = bisect_right(
                config.resolution_warmup_steps, iteration - 1
            )
            remaining_stages = len(config.resolution_warmup_steps) - completed_stages
            downscale = config.image_downscale * 2**remaining_stages
            sample = _resize_sample(
                dataset.get_by_image_id(image_ids[view_queue.pop()]), downscale
            ).to(device=model.device, dtype=model.dtype)

            position_group["lr"] = position_learning_rate(
                optimization_config, iteration, scene_extent
            )
            model.set_active_sh_degree(
                min(iteration // config.sh_degree_interval, model.max_sh_degree)
            )
            optimizer.zero_grad(set_to_none=True)
            if iteration == optimization_config.densify_until_iter:
                density_stats = None
            if density_stats is None:
                prediction = renderer.render(sample.camera, model)
            else:
                prediction, screen_stats = renderer.render_with_stats(
                    sample.camera, model
                )
            loss = l1_dssim_loss(sample.pixels, prediction, config.lambda_dssim)
            loss.backward()

            if density_stats is not None:
                density_stats.accumulate(screen_stats, sample.camera)
                del screen_stats

            # Finish the update while gradients still refer to the old rows.
            optimizer.step()
            if density_stats is not None:
                if (
                    iteration > optimization_config.densify_from_iter
                    and iteration % optimization_config.densification_interval == 0
                ):
                    densify_and_prune(
                        model,
                        optimizer,
                        density_stats,
                        optimization_config,
                        scene_extent,
                        iteration,
                        split_generator,
                    )
                    density_stats = DensityStatistics(model)
                if iteration % optimization_config.opacity_reset_interval == 0:
                    reset_opacity(model, optimizer)

            completed_steps = iteration
            if on_iteration_end is not None:
                on_iteration_end(iteration)

            stopping = should_stop is not None and should_stop()
            final = iteration == config.iterations
            if (config.show_progress or writer is not None) and (
                iteration % config.log_interval == 0 or final or stopping
            ):
                loss_value = loss.item()
                if config.show_progress:
                    progress.set_postfix(loss=f"{loss_value:.6f}")
                if writer is not None:
                    writer.add_scalar("train/loss", loss_value, iteration)
                    for group in optimizer.param_groups:
                        writer.add_scalar(
                            f"learning_rate/{group['name']}", group["lr"], iteration
                        )
                    writer.add_scalar("model/gaussians", model.num_gaussians, iteration)
                    writer.add_scalar(
                        "model/sh_degree", model.active_sh_degree, iteration
                    )
                    writer.add_scalar("train/image_downscale", downscale, iteration)
            if stopping:
                break

            if writer is not None and dataset.test_image_ids and (
                iteration % config.eval_interval == 0 or final
            ):
                metrics = _evaluate_test_views(
                    dataset, model, renderer, config, should_stop
                )
                if metrics is not None:
                    test_loss, psnr = metrics
                    writer.add_scalar("test/loss", test_loss, iteration)
                    writer.add_scalar("test/psnr", psnr, iteration)

    optimizer.zero_grad(set_to_none=True)
    return completed_steps


@torch.no_grad()
def _evaluate_test_views(
    dataset: ColmapDataset,
    model: GaussianSplattingModel,
    renderer: Renderer,
    config: TrainingConfig,
    should_stop: Callable[[], bool] | None,
) -> tuple[float, float] | None:
    """Average reconstruction loss and PSNR at the fixed base resolution.

    Args:
        dataset: Scene with a nonempty held-out split.
        model: Model at the end of the latest training update.
        renderer: Renderer used for training and evaluation.
        config: Base image downscale and D-SSIM weight.
        should_stop: Optional check before starting each held-out view.

    Returns:
        Mean per-view loss and PSNR, or None if evaluation was interrupted.
    """
    loss_sum = model.means.new_zeros(())
    psnr_sum = torch.zeros_like(loss_sum)
    model.eval()
    try:
        for image_id in dataset.test_image_ids:
            if should_stop is not None and should_stop():
                return None
            sample = _resize_sample(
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


def _resize_sample(sample: DatasetSample, downscale: int) -> DatasetSample:
    """Resize a target image and match its COLMAP intrinsics to the new grid."""
    height, width = sample.pixels.shape[-2:]
    new_height = max(1, round(height / downscale))
    new_width = max(1, round(width / downscale))
    pixels = sample.pixels
    if (new_height, new_width) != (height, width):
        pixels = interpolate(
            pixels.unsqueeze(0),
            size=(new_height, new_width),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        ).squeeze(0)

    camera = sample.camera
    scale_x = new_width / camera.width
    scale_y = new_height / camera.height
    resized_camera = replace(
        camera,
        width=new_width,
        height=new_height,
        fx=camera.fx * scale_x,
        fy=camera.fy * scale_y,
        cx=camera.cx * scale_x,
        cy=camera.cy * scale_y,
    )
    return replace(sample, pixels=pixels, camera=resized_camera)
