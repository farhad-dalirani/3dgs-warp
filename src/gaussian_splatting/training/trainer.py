from collections.abc import Callable
from contextlib import ExitStack, closing
from tempfile import mkdtemp

import torch
from tqdm import tqdm

from gaussian_splatting.config import OptimizationConfig, TrainingConfig
from gaussian_splatting.data import ColmapDataset
from gaussian_splatting.model import GaussianSplattingModel
from gaussian_splatting.renderer.renderer import Renderer
from gaussian_splatting.training.densification import (
    DensityStatistics,
    densify_and_prune,
)
from gaussian_splatting.training.evaluation import evaluate_test_views
from gaussian_splatting.training.losses import l1_dssim_loss, selected_tile_loss
from gaussian_splatting.training.optimization import (
    compute_scene_extent,
    create_optimizer,
    position_learning_rate,
)
from gaussian_splatting.training.optimizer_state import reset_opacity
from gaussian_splatting.training.samples import training_samples
from gaussian_splatting.training.selective_adam import SelectiveAdam
from gaussian_splatting.training.tile_sampling import CropTileSampler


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
    if not dataset.train_image_ids:
        raise ValueError("Training requires at least one registered training view")

    model.train()
    scene_extent = compute_scene_extent(
        dataset, optimization_config.scene_extent_multiplier
    )
    optimizer = create_optimizer(model, optimization_config, scene_extent)
    selective_adam = isinstance(optimizer, SelectiveAdam)
    position_group = next(
        group for group in optimizer.param_groups if group["name"] == "means"
    )
    density_stats = None
    if optimization_config.adaptive_density:
        density_stats = DensityStatistics(model)
        split_generator = torch.Generator(device=model.device).manual_seed(config.seed)

    crop_start = optimization_config.densify_until_iter
    crop_sampler = None
    polish_start = config.iterations + 1
    if config.crop_polish_steps is not None:
        polish_start -= config.crop_polish_steps
        if crop_start < polish_start:
            crop_sampler = CropTileSampler(grid=2, seed=config.seed)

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
        samples = stack.enter_context(
            closing(training_samples(dataset, config, model.device, model.dtype))
        )

        for iteration in progress:
            if should_stop is not None and should_stop():
                break
            sample, downscale = next(samples)

            if iteration == optimization_config.selective_adam_from_iter:
                optimizer = SelectiveAdam.from_adam(optimizer)
                selective_adam = True
                position_group = next(
                    group
                    for group in optimizer.param_groups
                    if group["name"] == "means"
                )

            position_group["lr"] = position_learning_rate(
                optimization_config, iteration, scene_extent
            )
            model.set_active_sh_degree(
                min(iteration // config.sh_degree_interval, model.max_sh_degree)
            )
            optimizer.zero_grad(set_to_none=True)
            if crop_sampler is not None and iteration == polish_start:
                optimizer.state.clear()
            if iteration == optimization_config.densify_until_iter:
                density_stats = None
            visible_ids = None
            target = sample.pixels
            core = None
            if density_stats is not None:
                prediction, screen_stats = renderer.render_with_stats(
                    sample.camera, model
                )
                if selective_adam:
                    visible_ids = screen_stats.contributing_ids
            elif (
                crop_sampler is not None
                and crop_start <= iteration < polish_start
                and (iteration - crop_start + 1) % 10 != 0
            ):
                region, core = crop_sampler.choose(
                    sample.camera, sample.image_id, renderer.tile_size
                )
                prediction, contributing_ids = renderer.render_tile_region(
                    sample.camera, model, region
                )
                if selective_adam:
                    visible_ids = contributing_ids
                del contributing_ids
                left, top, right, bottom = region
                target = target[:, top:bottom, left:right].contiguous()
            elif selective_adam:
                prediction, visible_ids = renderer.render_with_visibility(
                    sample.camera, model
                )
            else:
                prediction = renderer.render(sample.camera, model)
            if core is None:
                loss = l1_dssim_loss(target, prediction, config.lambda_dssim)
            else:
                loss = selected_tile_loss(
                    target,
                    prediction,
                    core.to(model.device),
                    renderer.tile_size,
                    config.lambda_dssim,
                )
            loss.backward()

            if density_stats is not None:
                density_stats.accumulate(screen_stats, sample.camera)
                del screen_stats

            # Finish the update while gradients still refer to the old rows.
            if visible_ids is None:
                optimizer.step()
            else:
                optimizer.step(visible_ids=visible_ids)
                del visible_ids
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

            if (
                writer is not None
                and dataset.test_image_ids
                and (iteration % config.eval_interval == 0 or final)
            ):
                metrics = evaluate_test_views(
                    dataset, model, renderer, config, should_stop
                )
                if metrics is not None:
                    test_loss, psnr, ssim = metrics
                    writer.add_scalar("test/loss", test_loss, iteration)
                    writer.add_scalar("test/psnr", psnr, iteration)
                    writer.add_scalar("test/ssim", ssim, iteration)

    optimizer.zero_grad(set_to_none=True)
    return completed_steps
