import math

import torch

from gaussian_splatting.config import OptimizationConfig
from gaussian_splatting.data import ColmapDataset
from gaussian_splatting.model import GaussianSplattingModel
from gaussian_splatting.training.selective_adam import SelectiveAdam


def compute_scene_extent(dataset: ColmapDataset, multiplier: float) -> float:
    """Compute the padded radius of the training camera centers.

    The radius is the largest distance from a training camera center to
    the mean of all training camera centers.

    Args:
        dataset: COLMAP dataset with at least one training camera.
        multiplier: Positive factor applied to the radius.

    Returns:
        Padded radius in scene units. A zero radius yields 1.0 so that
        position learning can still update the Gaussian means.
    """
    centers = torch.stack(
        [
            dataset.get_camera(image_id).camera_center
            for image_id in dataset.train_image_ids
        ]
    )
    centered = centers - centers.mean(dim=0)
    radius = torch.linalg.vector_norm(centered, dim=1).max().item()
    return multiplier * radius if radius > 0.0 else 1.0


def position_learning_rate(
    config: OptimizationConfig, iteration: int, scene_extent: float
) -> float:
    """Compute the scene-scaled learning rate for Gaussian positions.

    The schedule interpolates between the initial and final rates in log
    space and holds the final rate after the configured number of steps.

    Args:
        config: Optimizer settings with the schedule endpoints and duration.
        iteration: Training step. Step 0 corresponds to the initial rate.
        scene_extent: Multiplicative scale for the position learning rate.

    Returns:
        Scheduled position learning rate multiplied by the scene extent,
        or 0.0 when both configured rates are zero.
    """
    if config.position_lr_init == 0.0:
        return 0.0
    fraction = min(iteration / config.position_lr_max_steps, 1.0)
    log_rate = (1.0 - fraction) * math.log(
        config.position_lr_init
    ) + fraction * math.log(config.position_lr_final)
    return scene_extent * math.exp(log_rate)


def create_optimizer(
    model: GaussianSplattingModel, config: OptimizationConfig, scene_extent: float
) -> torch.optim.Adam:
    """Create an Adam optimizer with six named Gaussian parameter groups.

    The means group starts at the initial position learning rate scaled by
    the scene extent. The spherical harmonics DC and higher-order groups,
    opacity logits, log scales, and quaternions use their configured rates.
    CUDA models use fused Adam by default. Selective Adam is opt-in.

    Args:
        model: Gaussian splatting model whose parameters will be optimized.
        config: Optimizer settings with group learning rates and Adam epsilon.
        scene_extent: Multiplicative scale for the initial position rate.

    Returns:
        Adam optimizer configured with the model's parameter groups.
    """
    parameter_groups = (
        ("means", model.means, config.position_lr_init * scene_extent),
        ("sh_dc", model.sh_dc, config.sh_dc_lr),
        ("sh_rest", model.sh_rest, config.sh_rest_lr),
        ("opacity_logits", model.opacity_logits, config.opacity_lr),
        ("log_scales", model.log_scales, config.scaling_lr),
        ("quaternions", model.quaternions, config.rotation_lr),
    )
    optimizer_type = SelectiveAdam if config.selective_adam else torch.optim.Adam
    return optimizer_type(
        [
            {"name": name, "params": [parameter], "lr": rate}
            for name, parameter, rate in parameter_groups
        ],
        eps=config.adam_epsilon,
        fused=True
        if model.device.type == "cuda" and not config.selective_adam
        else None,
    )
