"""Prepare shuffled training views and transfer their images to the model device."""

from bisect import bisect_right
from collections.abc import Generator, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import torch
from torch.nn.functional import interpolate

from gaussian_splatting.config import TrainingConfig
from gaussian_splatting.data import ColmapDataset, DatasetSample
from gaussian_splatting.data.images import downscaled_image_size


def training_samples(
    dataset: ColmapDataset,
    config: TrainingConfig,
    device: torch.device,
    dtype: torch.dtype,
) -> Generator[tuple[DatasetSample, int], None, None]:
    """Yield each training sample and its scheduled image downscale.

    With CUDA prefetch enabled, the first view loads synchronously. A single
    worker prepares and uploads the next view while the caller trains on
    the current one. Close the generator when training stops early so the
    worker is joined. CPU training and CUDA training with prefetch disabled
    load each view synchronously.

    Args:
        dataset: COLMAP scene with at least one training view.
        config: Step count, shuffle seed, resolution schedule, and prefetch setting.
        device: Device for the yielded image and camera tensors.
        dtype: Floating-point dtype for the yielded image and camera tensors.

    Yields:
        A prepared sample and its integer downscale relative to the source image.
    """
    views = _training_views(dataset, config)
    if not config.prefetch_gpu or device.type != "cuda":
        for image_id, downscale in views:
            sample = resize_sample(dataset.get_by_image_id(image_id), downscale)
            yield sample.to(device=device, dtype=dtype), downscale
        return

    transfer_stream = torch.cuda.Stream(device=device)
    with ThreadPoolExecutor(max_workers=1) as worker:
        future = None
        view = next(views, None)
        while view is not None:
            image_id, downscale = view
            if future is None:
                sample = resize_sample(dataset.get_by_image_id(image_id), downscale)
            else:
                sample, ready = future.result()
                stream = torch.cuda.current_stream(device)
                stream.wait_event(ready)
                # The image was allocated on the transfer stream and is read here.
                sample.pixels.record_stream(stream)
            sample = sample.to(device=device, dtype=dtype)

            view = next(views, None)
            if view is not None:
                future = worker.submit(
                    _upload_training_image,
                    dataset,
                    *view,
                    transfer_stream,
                    device,
                    dtype,
                )
            yield sample, downscale


def _training_views(
    dataset: ColmapDataset, config: TrainingConfig
) -> Iterator[tuple[int, int]]:
    """Yield one scheduled view per training update.

    Each pass visits the training split in a fresh permutation from the
    seeded CPU generator. Downscale starts at the warm-up resolution and
    drops by a factor of two after each completed warm-up milestone.

    Args:
        dataset: Scene with a nonempty training split.
        config: Number of updates, shuffle seed, and resolution schedule.

    Yields:
        A COLMAP image ID and the integer downscale for its update.
    """
    image_ids = dataset.train_image_ids
    generator = torch.Generator(device="cpu").manual_seed(config.seed)
    view_queue: list[int] = []
    for iteration in range(config.iterations):
        if not view_queue:
            view_queue = torch.randperm(
                len(image_ids), generator=generator, device="cpu"
            ).tolist()
        completed_stages = bisect_right(config.resolution_warmup_steps, iteration)
        remaining_stages = len(config.resolution_warmup_steps) - completed_stages
        yield image_ids[view_queue.pop()], config.image_downscale * 2**remaining_stages


def _upload_training_image(
    dataset: ColmapDataset,
    image_id: int,
    downscale: int,
    stream: torch.cuda.Stream,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[DatasetSample, torch.cuda.Event]:
    """Load, pin, and queue one image for upload on the transfer stream.

    Args:
        dataset: Scene that supplies the image and camera.
        image_id: COLMAP ID of the view to prepare.
        downscale: Integer divisor for the source image dimensions.
        stream: CUDA stream on which to queue the copy.
        device: Destination CUDA device, shared with the transfer stream.
        dtype: Destination floating-point dtype for the pixels.

    Returns:
        The sample with GPU pixels and a CPU camera, plus the event recorded
        after the copy. The consumer waits on the event and records its
        stream on the pixel tensor before using it.
    """
    sample = resize_sample(dataset.get_by_image_id(image_id), downscale)
    pinned = sample.pixels.pin_memory()
    with torch.cuda.stream(stream):
        pixels = pinned.to(device=device, dtype=dtype, non_blocking=True)
        ready = stream.record_event()
    return replace(sample, pixels=pixels), ready


def resize_sample(sample: DatasetSample, downscale: int) -> DatasetSample:
    """Resize the image and camera intrinsics to the same pixel grid.

    Args:
        sample: Source image and its COLMAP camera.
        downscale: Positive integer divisor for the source image dimensions.

    Returns:
        A sample with updated camera intrinsics and pixels resized by
        antialiased bilinear interpolation when the dimensions change.
    """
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
