from bisect import bisect_right
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from tempfile import mkdtemp

import torch
from torch.nn.functional import interpolate
from tqdm import tqdm

from gaussian_splatting.config import OptimizationConfig, TrainingConfig
from gaussian_splatting.data import ColmapDataset, DatasetSample
from gaussian_splatting.data.images import downscaled_image_size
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
    device, dtype = model.device, model.dtype

    def next_view(iteration: int) -> tuple[int, int]:
        """Select the next shuffled image and its scheduled downscale."""
        nonlocal view_queue
        if not view_queue:
            view_queue = torch.randperm(
                len(image_ids), generator=generator, device="cpu"
            ).tolist()
        completed_stages = bisect_right(config.resolution_warmup_steps, iteration - 1)
        remaining_stages = len(config.resolution_warmup_steps) - completed_stages
        return image_ids[view_queue.pop()], config.image_downscale * 2**remaining_stages

    def load_sample(image_id: int, downscale: int) -> DatasetSample:
        """Load a training image and match its camera to the target resolution."""
        return _resize_sample(dataset.get_by_image_id(image_id), downscale)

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
        worker = None
        transfer_stream = None
        if config.prefetch_gpu and device.type == "cuda":
            worker = stack.enter_context(ThreadPoolExecutor(max_workers=1))
            transfer_stream = torch.cuda.Stream(device=device)
        pending = None

        for iteration in progress:
            if should_stop is not None and should_stop():
                break

            if pending is None:
                image_id, downscale = next_view(iteration)
                sample = load_sample(image_id, downscale)
            else:
                future, downscale = pending
                sample, ready = future.result()
                stream = torch.cuda.current_stream(device)
                stream.wait_event(ready)
                # The image was allocated on the transfer stream and is read here.
                sample.pixels.record_stream(stream)
            sample = sample.to(device=device, dtype=dtype)

            if (
                worker is not None
                and transfer_stream is not None
                and iteration < config.iterations
            ):
                next_id, next_downscale = next_view(iteration + 1)
                pending = (
                    worker.submit(
                        _upload_training_image,
                        load_sample,
                        next_id,
                        next_downscale,
                        transfer_stream,
                        device,
                        dtype,
                    ),
                    next_downscale,
                )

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


def _upload_training_image(
    load_sample: Callable[[int, int], DatasetSample],
    image_id: int,
    downscale: int,
    stream: torch.cuda.Stream,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[DatasetSample, torch.cuda.Event]:
    """Load, pin, and queue one image for upload on the transfer stream.

    Return the sample with its image on the GPU and an event that the
    training stream waits on before using the pixels. The camera stays on
    the CPU until the training loop moves it to the model device.
    """
    sample = load_sample(image_id, downscale)
    pinned = sample.pixels.pin_memory()
    with torch.cuda.stream(stream):
        pixels = pinned.to(device=device, dtype=dtype, non_blocking=True)
        ready = stream.record_event()
    return replace(sample, pixels=pixels), ready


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
    new_width, new_height = downscaled_image_size(width, height, downscale)
    pixels = sample.pixels
    if (new_height, new_width) != (height, width):
        pixels = interpolate(
            pixels.unsqueeze(0),
            size=(new_height, new_width),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        ).squeeze(0)

    return replace(
        sample, pixels=pixels, camera=sample.camera.resized(new_width, new_height)
    )
